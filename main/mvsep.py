from __future__ import annotations

import argparse
import contextlib
import gc
import math
import os
import random
import re
import signal
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

USE_TRITON_KERNELS: bool = TRITON_AVAILABLE

STEMS = ("vocals", "other")
AUDIO_EXTENSIONS = (".wav", ".flac")
VALIDATION_METRIC = "mean_full_track_sdr_v1"
CHECKPOINT_FORMAT_VERSION = 1
RUNTIME_CONFIG_FIELDS = frozenset({"use_checkpoint", "dropout", "drop_path"})


@dataclass
class ModelConfig:
    sample_rate: int = 44_100
    n_fft: int = 4096
    hop_length: int = 512
    win_length: int = 2048
    audio_channels: int = 2
    num_stems: int = len(STEMS)
    num_bands: int = 124
    dim: int = 256
    depth: int = 14
    num_heads: int = 8
    ffn_mult: float = 3.0
    patch_size: int = 1
    dropout: float = 0.0
    drop_path: float = 0.08
    use_checkpoint: bool = True
    architecture: str = "mel124_sub_roformer"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.n_fft <= 0 or self.n_fft % 2 != 0:
            raise ValueError("n_fft must be a positive even integer.")
        if not 0 < self.win_length <= self.n_fft:
            raise ValueError("win_length must be in the range [1, n_fft].")
        if not 0 < self.hop_length < self.win_length:
            raise ValueError(
                "hop_length must be in the range [1, win_length - 1] for strict Hann-window NOLA invertibility."
            )
        if self.audio_channels != 2:
            raise ValueError("This trainer currently requires stereo audio_channels=2.")
        if self.num_stems != len(STEMS):
            raise ValueError(
                f"num_stems must match STEMS ({len(STEMS)}), got {self.num_stems}."
            )
        if self.dim <= 0 or self.depth <= 0:
            raise ValueError("dim and depth must be positive.")
        if self.num_heads <= 0 or self.dim % self.num_heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})."
            )
        head_dim = self.dim // self.num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE.")
        if self.ffn_mult <= 0.0:
            raise ValueError("ffn_mult must be positive.")
        if self.patch_size != 1:
            raise ValueError("This architecture is fixed at patch_size=1 (unpatched).")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not 0.0 <= self.drop_path < 1.0:
            raise ValueError("drop_path must be in [0, 1).")
        if self.num_bands != 124:
            raise ValueError("This architecture is intentionally fixed at 124 bands.")
        if self.architecture != "mel124_sub_roformer":
            raise ValueError(f"Unsupported architecture {self.architecture!r}.")
        bands = build_mel_bands(self.sample_rate, self.n_fft, self.num_bands)
        freq_bins = self.n_fft // 2 + 1
        bin_coverage = torch.zeros(freq_bins, dtype=torch.long)
        for start, end, _weights in bands:
            bin_coverage[start:end] += 1
        max_exclusive = max(
            int((bin_coverage[start:end] == 1).sum().item())
            for start, end, _weights in bands
        )
        min_full_rank_dim = max_exclusive * self.audio_channels * 2
        if self.dim < min_full_rank_dim:
            raise ValueError(
                f"dim ({self.dim}) is below the full-rank minimum ({min_full_rank_dim}) "
                f"needed to represent {max_exclusive} exclusive bins without an information bottleneck."
            )


@dataclass
class LossConfig:
    waveform_weight: float = 1.0
    sdr_weight: float = 0.0
    main_stft_weight: float = 0.80
    mrstft_weight: float = 0.60
    midside_weight: float = 0.15
    silence_weight: float = 0.0
    mask_silence_weight: float = 0.0
    silence_margin: float = 1.5
    silence_floor_db: float = -65.0
    silence_active_db: float = -54.0


def seed_everything(seed: int) -> None:
    seed = int(seed) % (2**31 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def training_worker_init(worker_id: int) -> None:
    seed_worker(worker_id)
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    dataset = info.dataset
    if hasattr(dataset, "segment_samples") and hasattr(dataset, "sample_rate"):
        _stereo_pink_noise(dataset.segment_samples, dataset.sample_rate)


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        key = key.replace("_orig_mod.", "").replace("._orig_mod", "")
        cleaned[key] = value
    return cleaned


def model_configs_compatible(
    saved_config: dict | None,
    current_config: ModelConfig,
) -> bool:
    if not isinstance(saved_config, dict):
        return False
    current = asdict(current_config)
    for key, current_value in current.items():
        if key in RUNTIME_CONFIG_FIELDS:
            continue
        if saved_config.get(key) != current_value:
            return False
    return True


@dataclass(frozen=True)
class StateLoadReport:
    matched: int
    incoming: int
    expected: int
    skipped: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def is_exact(self) -> bool:
        return (
            self.matched == self.expected
            and self.incoming == self.expected
            and not self.skipped
            and not self.missing
        )


def load_matching_state_dict(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> StateLoadReport:
    current = module.state_dict()
    incoming = clean_state_dict(state_dict)
    matched: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for key, value in incoming.items():
        if key in current and current[key].shape == value.shape:
            matched[key] = value
        else:
            skipped.append(key)
    missing = [key for key in current if key not in matched]
    module.load_state_dict(matched, strict=False)
    return StateLoadReport(
        matched=len(matched),
        incoming=len(incoming),
        expected=len(current),
        skipped=tuple(skipped),
        missing=tuple(missing),
    )


def db_to_gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


BAND_WIDTH_BUCKETS = (8, 16, 24, 32, 48, 64, 96, 128)


def _select_bucket_width(width: int) -> int:
    for bucket in BAND_WIDTH_BUCKETS:
        if width <= bucket:
            return bucket
    return width


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_bands(
    sample_rate: int,
    n_fft: int,
    num_bands: int,
) -> list[tuple[int, int, torch.Tensor]]:
    """Build overlapping triangular Mel-spaced bands from DC to Nyquist whose
    weights form an exact partition of unity (sum_b w[b, f] == 1 for every bin f).
    Every band spans >= 2 bins so stereo coherence cues are never 1-bin degenerate.
    """
    freq_bins = n_fft // 2 + 1
    if num_bands <= 0:
        raise ValueError("num_bands must be positive.")
    if num_bands > freq_bins:
        raise ValueError(
            f"Cannot create {num_bands} non-empty bands from {freq_bins} bins."
        )

    nyquist = sample_rate / 2.0
    mel_points = torch.linspace(
        _hz_to_mel(0.0), _hz_to_mel(nyquist), num_bands + 2, dtype=torch.float64
    )
    bin_points = torch.tensor(
        [_mel_to_hz(float(m)) * n_fft / sample_rate for m in mel_points],
        dtype=torch.float64,
    )
    freqs = torch.arange(freq_bins, dtype=torch.float64)
    weights = torch.zeros(num_bands, freq_bins, dtype=torch.float64)

    for b in range(num_bands):
        left = float(bin_points[b])
        center = float(bin_points[b + 1])
        right = float(bin_points[b + 2])
        if right - left < 2.0:
            left = max(0.0, center - 1.5)
            right = min(float(freq_bins - 1), center + 1.5)
        if b == 0:
            w = torch.where(
                freqs <= center,
                torch.ones_like(freqs),
                ((right - freqs) / max(right - center, 1e-6)).clamp(0.0, 1.0),
            )
        elif b == num_bands - 1:
            w = torch.where(
                freqs >= center,
                torch.ones_like(freqs),
                ((freqs - left) / max(center - left, 1e-6)).clamp(0.0, 1.0),
            )
        else:
            up = (freqs - left) / max(center - left, 1e-6)
            down = (right - freqs) / max(right - center, 1e-6)
            w = torch.minimum(up, down).clamp(0.0, 1.0)
        if int((w > 0).sum()) < 2:
            c_idx = max(0, min(freq_bins - 2, int(round(center))))
            w[c_idx] = max(float(w[c_idx]), 0.5)
            w[c_idx + 1] = max(float(w[c_idx + 1]), 0.5)
        weights[b] = w

    col_sum = weights.sum(dim=0, keepdim=True)
    if not bool((col_sum > 0).all()):
        raise RuntimeError("Mel band construction left uncovered frequency bins.")
    weights = weights / col_sum

    bands: list[tuple[int, int, torch.Tensor]] = []
    for b in range(num_bands):
        nz = torch.nonzero(weights[b] > 0, as_tuple=False).squeeze(-1)
        start = int(nz[0].item())
        end = int(nz[-1].item()) + 1
        bands.append((start, end, weights[b, start:end].float()))
    return bands


def make_stft(
    audio: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: torch.Tensor,
) -> torch.Tensor:
    original_shape = audio.shape[:-1]
    audio_flat = audio.reshape(-1, audio.shape[-1]).float()
    spec = torch.stft(
        audio_flat,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window.float(),
        center=True,
        return_complex=True,
    )
    return spec.reshape(*original_shape, spec.shape[-2], spec.shape[-1])


def make_istft(
    spec: torch.Tensor,
    length: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: torch.Tensor,
) -> torch.Tensor:
    original_shape = spec.shape[:-2]
    spec_flat = spec.reshape(-1, spec.shape[-2], spec.shape[-1]).to(torch.complex64)
    audio = torch.istft(
        spec_flat,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window.float(),
        center=True,
        length=length,
    )
    return audio.reshape(*original_shape, length)


# =============================================================================
# Custom Fused Triton Kernels (enabled by default on CUDA when Triton is available)
# =============================================================================


def _triton_enabled(tensor: torch.Tensor) -> bool:
    return (
        USE_TRITON_KERNELS
        and TRITON_AVAILABLE
        and tensor.is_cuda
        and not torch.compiler.is_compiling()
    )


def _autocast_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _rms_norm_eps(
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    eps: float | None,
) -> float:
    if eps is not None:
        return float(eps)
    return float(torch.finfo(torch.promote_types(x_dtype, w_dtype)).eps)


def _flatten_row_strides(
    x: torch.Tensor,
) -> tuple[torch.Tensor, int, int, int, int]:
    """Return `(x_ref, B, L, stride_b, stride_l)` so row `r = b * L + l` starts at
    `b * stride_b + l * stride_l` with unit stride along the last dim `D`.
    Preserves zero-copy views on 3D permuted tensors like `[B*bands, frames, dim]`."""
    d = x.shape[-1]
    if x.is_contiguous():
        return x, x.numel() // d, 1, d, 0
    if x.ndim == 3 and x.stride(2) == 1:
        return x, x.shape[0], x.shape[1], x.stride(0), x.stride(1)
    if x.ndim == 2 and x.stride(1) == 1:
        return x, x.shape[0], 1, x.stride(0), 0
    xc = x.contiguous()
    return xc, xc.numel() // d, 1, d, 0


if TRITON_AVAILABLE:

    # -------------------------------------------------------------------------
    # 1. Fused RMSNorm & Fused Residual-Add + RMSNorm (native strided read,
    #    direct autocast compute-dtype output, persistent zero-atomic dw bwd)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_rms_norm_fwd_kernel(
        X_PTR,
        W_PTR,
        Y_PTR,
        RSTD_PTR,
        stride_xb,
        stride_xl,
        L_X,
        D,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // L_X
        l = row % L_X
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        x = tl.load(X_PTR + b * stride_xb + l * stride_xl + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        w = tl.load(W_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) * (1.0 / D)
        rstd = tl.math.rsqrt(mean_sq + EPS)
        y = (x * rstd) * w

        tl.store(Y_PTR + row * D + offs, y.to(Y_PTR.dtype.element_ty), mask=mask)
        tl.store(RSTD_PTR + row, rstd)

    @triton.jit
    def _triton_rms_norm_bwd_kernel(
        X_PTR,
        W_PTR,
        RSTD_PTR,
        DY_PTR,
        DX_IN_PTR,
        DX_PTR,
        DW_PART_PTR,
        stride_xb,
        stride_xl,
        L_X,
        N,
        D,
        NUM_PROGS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_DX_IN: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        w = tl.load(W_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for row in range(pid, N, NUM_PROGS):
            b = row // L_X
            l = row % L_X
            x = tl.load(
                X_PTR + b * stride_xb + l * stride_xl + offs, mask=mask, other=0.0
            ).to(tl.float32)
            dy = tl.load(DY_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_PTR + row)

            x_hat = x * rstd
            dw_acc += dy * x_hat
            dy_w = dy * w
            dot = tl.sum(dy_w * x_hat, axis=0) * (1.0 / D)
            dx = (dy_w - x_hat * dot) * rstd
            if HAS_DX_IN:
                dx += tl.load(DX_IN_PTR + row * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
            tl.store(DX_PTR + row * D + offs, dx.to(DX_PTR.dtype.element_ty), mask=mask)

        tl.store(DW_PART_PTR + pid * D + offs, dw_acc, mask=mask)

    @triton.jit
    def _triton_add_rms_norm_fwd_kernel(
        X_PTR,
        DELTA_PTR,
        W_PTR,
        X_OUT_PTR,
        Y_PTR,
        RSTD_PTR,
        KEEP_PTR,
        KEEP_SCALAR,
        stride_xb,
        stride_xl,
        L_X,
        ROWS_PER_BATCH,
        D,
        EPS: tl.constexpr,
        KEEP_MODE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // L_X
        l = row % L_X
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        x = tl.load(X_PTR + b * stride_xb + l * stride_xl + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        delta = tl.load(DELTA_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        x_mid = x + delta
        if KEEP_MODE == 0:
            x_out = x_mid
        elif KEEP_MODE == 1:
            x_out = x + delta * KEEP_SCALAR
        else:
            b_idx = row // ROWS_PER_BATCH
            keep = tl.load(KEEP_PTR + b_idx).to(tl.float32)
            x_out = x + delta * keep
        tl.store(
            X_OUT_PTR + row * D + offs, x_out.to(X_OUT_PTR.dtype.element_ty), mask=mask
        )

        w = tl.load(W_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x_mid * x_mid, axis=0) * (1.0 / D)
        rstd = tl.math.rsqrt(mean_sq + EPS)
        y = (x_mid * rstd) * w

        tl.store(Y_PTR + row * D + offs, y.to(Y_PTR.dtype.element_ty), mask=mask)
        tl.store(RSTD_PTR + row, rstd)

    @triton.jit
    def _triton_add_rms_norm_bwd_kernel(
        X_OUT_PTR,
        DELTA_PTR,
        W_PTR,
        RSTD_PTR,
        DY_PTR,
        DX_OUT_PTR,
        DX_PTR,
        D_DELTA_PTR,
        DW_PART_PTR,
        KEEP_PTR,
        KEEP_SCALAR,
        stride_db,
        stride_dl,
        L_D,
        ROWS_PER_BATCH,
        N,
        D,
        NUM_PROGS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_DX_OUT: tl.constexpr,
        KEEP_MODE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        w = tl.load(W_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for row in range(pid, N, NUM_PROGS):
            x_out = tl.load(X_OUT_PTR + row * D + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            if KEEP_MODE == 0:
                x_mid = x_out
                keep = 1.0
            elif KEEP_MODE == 1:
                delta = tl.load(DELTA_PTR + row * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                keep = KEEP_SCALAR
                x_mid = x_out + delta * (1.0 - keep)
            else:
                delta = tl.load(DELTA_PTR + row * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                b_idx = row // ROWS_PER_BATCH
                keep = tl.load(KEEP_PTR + b_idx).to(tl.float32)
                x_mid = x_out + delta * (1.0 - keep)

            dy = tl.load(DY_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_PTR + row)

            x_hat = x_mid * rstd
            dw_acc += dy * x_hat
            dy_w = dy * w
            dot = tl.sum(dy_w * x_hat, axis=0) * (1.0 / D)
            d_norm = (dy_w - x_hat * dot) * rstd

            if HAS_DX_OUT:
                bd = row // L_D
                ld = row % L_D
                dx_o = tl.load(
                    DX_OUT_PTR + bd * stride_db + ld * stride_dl + offs,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                dx_pass = d_norm + dx_o
                if KEEP_MODE == 0:
                    d_delta = dx_pass
                else:
                    d_delta = d_norm + dx_o * keep
            else:
                dx_pass = d_norm
                d_delta = d_norm

            tl.store(
                DX_PTR + row * D + offs, dx_pass.to(DX_PTR.dtype.element_ty), mask=mask
            )
            tl.store(
                D_DELTA_PTR + row * D + offs,
                d_delta.to(D_DELTA_PTR.dtype.element_ty),
                mask=mask,
            )

        tl.store(DW_PART_PTR + pid * D + offs, dw_acc, mask=mask)

    class _TritonRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            out_dtype: torch.dtype,
        ) -> torch.Tensor:
            x_ref, b_k, l_k, stride_b, stride_l = _flatten_row_strides(x)
            d = x.shape[-1]
            n = b_k * l_k
            y = torch.empty(x.shape, device=x.device, dtype=out_dtype)
            rstd = torch.empty((n,), device=x.device, dtype=torch.float32)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 256 else (4 if block_d <= 1024 else 8)
            _triton_rms_norm_fwd_kernel[(n,)](
                x_ref,
                weight,
                y,
                rstd,
                stride_b,
                stride_l,
                l_k,
                d,
                EPS=eps,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(x_ref, weight, rstd)
            ctx.meta = (x.shape, x.dtype, b_k, l_k, stride_b, stride_l, d, block_d)
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            x_ref, weight, rstd = ctx.saved_tensors
            x_shape, x_dtype, b_k, l_k, stride_b, stride_l, d, block_d = ctx.meta
            dy_c = dy.contiguous()
            n = b_k * l_k
            dx = torch.empty(x_shape, device=dy.device, dtype=x_dtype)
            num_progs = min(n, 512)
            dw_part = torch.empty((num_progs, d), device=dy.device, dtype=torch.float32)
            num_warps = 4 if block_d <= 1024 else 8
            _triton_rms_norm_bwd_kernel[(num_progs,)](
                x_ref,
                weight,
                rstd,
                dy_c,
                x_ref,
                dx,
                dw_part,
                stride_b,
                stride_l,
                l_k,
                n,
                d,
                NUM_PROGS=num_progs,
                BLOCK_D=block_d,
                HAS_DX_IN=False,
                num_warps=num_warps,
            )
            dw = dw_part.sum(dim=0).to(dtype=weight.dtype)
            return dx, dw, None, None

    class _TritonPassRMSNormFn(torch.autograd.Function):
        """RMSNorm that also forwards a zero-copy residual pass-through `x_pass`
        so backward fuses `dx_pass + d_rmsnorm` into one kernel with zero `aten::add_`."""

        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            out_dtype: torch.dtype,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x_ref, b_k, l_k, stride_b, stride_l = _flatten_row_strides(x)
            d = x.shape[-1]
            n = b_k * l_k
            y = torch.empty(x.shape, device=x.device, dtype=out_dtype)
            rstd = torch.empty((n,), device=x.device, dtype=torch.float32)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 256 else (4 if block_d <= 1024 else 8)
            _triton_rms_norm_fwd_kernel[(n,)](
                x_ref,
                weight,
                y,
                rstd,
                stride_b,
                stride_l,
                l_k,
                d,
                EPS=eps,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(x_ref, weight, rstd)
            ctx.meta = (x.shape, x.dtype, b_k, l_k, stride_b, stride_l, d, block_d)
            return x.view_as(x), y

        @staticmethod
        def backward(ctx, dx_pass: torch.Tensor | None, dy: torch.Tensor | None):
            if dy is None:
                return dx_pass, None, None, None
            x_ref, weight, rstd = ctx.saved_tensors
            x_shape, x_dtype, b_k, l_k, stride_b, stride_l, d, block_d = ctx.meta
            dy_c = dy.contiguous()
            has_dx_in = dx_pass is not None
            dx_in_c = dx_pass.contiguous() if has_dx_in else x_ref
            n = b_k * l_k
            dx = torch.empty(x_shape, device=dy.device, dtype=x_dtype)
            num_progs = min(n, 512)
            dw_part = torch.empty((num_progs, d), device=dy.device, dtype=torch.float32)
            num_warps = 4 if block_d <= 1024 else 8
            _triton_rms_norm_bwd_kernel[(num_progs,)](
                x_ref,
                weight,
                rstd,
                dy_c,
                dx_in_c,
                dx,
                dw_part,
                stride_b,
                stride_l,
                l_k,
                n,
                d,
                NUM_PROGS=num_progs,
                BLOCK_D=block_d,
                HAS_DX_IN=has_dx_in,
                num_warps=num_warps,
            )
            dw = dw_part.sum(dim=0).to(dtype=weight.dtype)
            return dx, dw, None, None

    class _TritonAddRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            delta: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            out_dtype: torch.dtype,
            keep: torch.Tensor | float | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x_ref, b_k, l_k, stride_b, stride_l = _flatten_row_strides(x)
            delta_c = delta.contiguous()
            d = x.shape[-1]
            n = b_k * l_k
            x_out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            y = torch.empty(x.shape, device=x.device, dtype=out_dtype)
            rstd = torch.empty((n,), device=x.device, dtype=torch.float32)
            if keep is None:
                keep_mode = 0
                keep_t = rstd
                keep_s = 1.0
                rows_per_batch = n
            elif isinstance(keep, torch.Tensor):
                keep_mode = 2
                keep_t = keep.reshape(-1).contiguous()
                keep_s = 1.0
                rows_per_batch = n // keep_t.shape[0]
            else:
                keep_mode = 1
                keep_t = rstd
                keep_s = float(keep)
                rows_per_batch = n
            block_d = triton.next_power_of_2(d)
            num_warps = 4 if block_d <= 1024 else 8
            _triton_add_rms_norm_fwd_kernel[(n,)](
                x_ref,
                delta_c,
                weight,
                x_out,
                y,
                rstd,
                keep_t,
                keep_s,
                stride_b,
                stride_l,
                l_k,
                rows_per_batch,
                d,
                EPS=eps,
                KEEP_MODE=keep_mode,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            if keep_mode == 0:
                ctx.save_for_backward(x_out, weight, rstd)
            elif keep_mode == 1:
                ctx.save_for_backward(x_out, delta_c, weight, rstd)
            else:
                ctx.save_for_backward(x_out, delta_c, weight, rstd, keep_t)
            ctx.meta = (
                x.shape,
                x.dtype,
                delta.dtype,
                n,
                d,
                block_d,
                keep_mode,
                keep_s,
                rows_per_batch,
            )
            return x_out, y

        @staticmethod
        def backward(ctx, dx_out: torch.Tensor | None, dy: torch.Tensor | None):
            (
                x_shape,
                x_dtype,
                delta_dtype,
                n,
                d,
                block_d,
                keep_mode,
                keep_s,
                rows_per_batch,
            ) = ctx.meta
            if keep_mode == 0:
                x_out, weight, rstd = ctx.saved_tensors
                delta_c = x_out
                keep_t = rstd
            elif keep_mode == 1:
                x_out, delta_c, weight, rstd = ctx.saved_tensors
                keep_t = rstd
            else:
                x_out, delta_c, weight, rstd, keep_t = ctx.saved_tensors
            if dy is None:
                if dx_out is None:
                    return None, None, None, None, None, None
                if keep_mode == 0:
                    d_delta = dx_out.to(dtype=delta_dtype)
                elif keep_mode == 1:
                    d_delta = (dx_out * keep_s).to(dtype=delta_dtype)
                else:
                    bsz = keep_t.shape[0]
                    d_delta = (
                        dx_out.reshape(bsz, -1, d) * keep_t.view(bsz, 1, 1)
                    ).reshape(x_shape).to(dtype=delta_dtype)
                return dx_out, d_delta, None, None, None, None

            dy_c = dy.contiguous()
            has_dx_out = dx_out is not None
            if has_dx_out:
                dx_out_ref, _bd, ld, stride_db, stride_dl = _flatten_row_strides(dx_out)
            else:
                dx_out_ref, ld, stride_db, stride_dl = x_out, 1, d, d
            dx = torch.empty(x_shape, device=dy.device, dtype=x_dtype)
            d_delta = torch.empty(x_shape, device=dy.device, dtype=delta_dtype)
            num_progs = min(n, 512)
            dw_part = torch.empty((num_progs, d), device=dy.device, dtype=torch.float32)
            num_warps = 4 if block_d <= 1024 else 8
            _triton_add_rms_norm_bwd_kernel[(num_progs,)](
                x_out,
                delta_c,
                weight,
                rstd,
                dy_c,
                dx_out_ref,
                dx,
                d_delta,
                dw_part,
                keep_t,
                keep_s,
                stride_db,
                stride_dl,
                ld,
                rows_per_batch,
                n,
                d,
                NUM_PROGS=num_progs,
                BLOCK_D=block_d,
                HAS_DX_OUT=has_dx_out,
                KEEP_MODE=keep_mode,
                num_warps=num_warps,
            )
            dw = dw_part.sum(dim=0).to(dtype=weight.dtype)
            return dx, d_delta, dw, None, None, None

    # -------------------------------------------------------------------------
    # 2. Mega-Fused QK-RMSNorm + RoPE + FlashAttention + SigmoidGate (bf16/fp16)
    #    + Split Fused QKVGPrep & AttnTransposeGate (fp32 / dropout / fallback)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_mega_attn_fwd_kernel(
        QKVG,
        QW,
        KW,
        COS,
        SIN,
        KEY_MASK,
        OUT,
        RAW_O,
        LSE,
        stride_qb,
        stride_ql,
        stride_ob,
        stride_ol,
        stride_mb,
        stride_ml,
        B,
        L,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EPS: tl.constexpr,
        SM_SCALE: tl.constexpr,
        HAS_MASK: tl.constexpr,
        SAVE_BWD: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        D = H * HEAD_DIM
        base_b = b * stride_qb
        h_off = h * HEAD_DIM

        offs_h = tl.arange(0, HALF_DIM)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < L

        qw1 = tl.load(QW + offs_h).to(tl.float32)
        qw2 = tl.load(QW + HALF_DIM + offs_h).to(tl.float32)
        kw1 = tl.load(KW + offs_h).to(tl.float32)
        kw2 = tl.load(KW + HALF_DIM + offs_h).to(tl.float32)

        q_base = QKVG + base_b + offs_m[:, None] * stride_ql + h_off
        q1_raw = tl.load(q_base + offs_h[None, :], mask=mask_m[:, None], other=0.0).to(
            tl.float32
        )
        q2_raw = tl.load(
            q_base + HALF_DIM + offs_h[None, :], mask=mask_m[:, None], other=0.0
        ).to(tl.float32)
        q_rstd = tl.math.rsqrt(
            (tl.sum(q1_raw * q1_raw + q2_raw * q2_raw, axis=1) * (1.0 / HEAD_DIM))[
                :, None
            ]
            + EPS
        )
        q1_n = q1_raw * q_rstd * qw1
        q2_n = q2_raw * q_rstd * qw2
        cs_m = offs_m[:, None] * HALF_DIM + offs_h[None, :]
        cos_m = tl.load(COS + cs_m, mask=mask_m[:, None], other=1.0).to(tl.float32)
        sin_m = tl.load(SIN + cs_m, mask=mask_m[:, None], other=0.0).to(tl.float32)
        q1_rot = (q1_n * cos_m - q2_n * sin_m).to(QKVG.dtype.element_ty)
        q2_rot = (q2_n * cos_m + q1_n * sin_m).to(QKVG.dtype.element_ty)

        inv_ln2 = 1.4426950408889634
        qk_scale = SM_SCALE * inv_ln2

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, L, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L

            k_base = QKVG + base_b + offs_n[:, None] * stride_ql + D + h_off
            k1_raw = tl.load(
                k_base + offs_h[None, :], mask=mask_n[:, None], other=0.0
            ).to(tl.float32)
            k2_raw = tl.load(
                k_base + HALF_DIM + offs_h[None, :], mask=mask_n[:, None], other=0.0
            ).to(tl.float32)
            k_rstd = tl.math.rsqrt(
                (tl.sum(k1_raw * k1_raw + k2_raw * k2_raw, axis=1) * (1.0 / HEAD_DIM))[
                    :, None
                ]
                + EPS
            )
            k1_n = k1_raw * k_rstd * kw1
            k2_n = k2_raw * k_rstd * kw2
            cs_n = offs_n[:, None] * HALF_DIM + offs_h[None, :]
            cos_n = tl.load(COS + cs_n, mask=mask_n[:, None], other=1.0).to(tl.float32)
            sin_n = tl.load(SIN + cs_n, mask=mask_n[:, None], other=0.0).to(tl.float32)
            k1_rot = (k1_n * cos_n - k2_n * sin_n).to(QKVG.dtype.element_ty)
            k2_rot = (k2_n * cos_n + k1_n * sin_n).to(QKVG.dtype.element_ty)

            s = tl.dot(q1_rot, tl.trans(k1_rot), out_dtype=tl.float32)
            s = tl.dot(q2_rot, tl.trans(k2_rot), acc=s, out_dtype=tl.float32)
            if HAS_MASK:
                km = (
                    tl.load(
                        KEY_MASK + b * stride_mb + offs_n * stride_ml,
                        mask=mask_n,
                        other=0,
                    )
                    != 0
                )
                valid_k = mask_n & km
            else:
                valid_k = mask_n
            s = tl.where(valid_k[None, :], s * qk_scale, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(s, axis=1))
            has_any = m_ij > float("-inf")
            m_ij_safe = tl.where(has_any, m_ij, 0.0)
            p = tl.where(
                valid_k[None, :] & has_any[:, None],
                tl.math.exp2(s - m_ij_safe[:, None]),
                0.0,
            )
            alpha = tl.where(m_i > float("-inf"), tl.math.exp2(m_i - m_ij_safe), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(
                QKVG
                + base_b
                + offs_n[:, None] * stride_ql
                + 2 * D
                + h_off
                + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(QKVG.dtype.element_ty), v, acc=acc, out_dtype=tl.float32)
            m_i = m_ij

        has_valid = (m_i > float("-inf")) & (l_i > 0.0)
        l_safe = tl.where(has_valid, l_i, 1.0)
        o = tl.where(has_valid[:, None], acc * (1.0 / l_safe[:, None]), 0.0)
        out_ptrs = (
            b * stride_ob + offs_m[:, None] * stride_ol + h_off + offs_d[None, :]
        )

        if SAVE_BWD:
            lse_i = tl.where(has_valid, m_i + tl.math.log2(l_safe), 0.0)
            tl.store(
                RAW_O + out_ptrs, o.to(RAW_O.dtype.element_ty), mask=mask_m[:, None]
            )
            tl.store(LSE + pid_bh * L + offs_m, lse_i, mask=mask_m)

        gate = tl.load(
            QKVG
            + base_b
            + offs_m[:, None] * stride_ql
            + 3 * D
            + h_off
            + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        gated = (o * tl.sigmoid(gate)).to(OUT.dtype.element_ty)
        tl.store(OUT + out_ptrs, gated, mask=mask_m[:, None])

    @triton.jit
    def _triton_mega_attn_bwd_dq_kernel(
        QKVG,
        QW,
        KW,
        COS,
        SIN,
        KEY_MASK,
        RAW_O,
        LSE,
        D_OUT,
        D_QKVG,
        DELTA,
        DO_BUF,
        QROT_BUF,
        DQW_PART,
        stride_qb,
        stride_ql,
        stride_ob,
        stride_ol,
        stride_dqb,
        stride_dql,
        stride_mb,
        stride_ml,
        B,
        L,
        NUM_PROGS: tl.constexpr,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EPS: tl.constexpr,
        SM_SCALE: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_m = tl.cdiv(L, BLOCK_M)
        total = B * H * num_m
        D = H * HEAD_DIM

        offs_h = tl.arange(0, HALF_DIM)
        offs_d = tl.arange(0, HEAD_DIM)
        qw1 = tl.load(QW + offs_h).to(tl.float32)
        qw2 = tl.load(QW + HALF_DIM + offs_h).to(tl.float32)
        kw1 = tl.load(KW + offs_h).to(tl.float32)
        kw2 = tl.load(KW + HALF_DIM + offs_h).to(tl.float32)
        dqw1_acc = tl.zeros([HALF_DIM], dtype=tl.float32)
        dqw2_acc = tl.zeros([HALF_DIM], dtype=tl.float32)

        inv_ln2 = 1.4426950408889634
        qk_scale = SM_SCALE * inv_ln2

        for task in range(pid, total, NUM_PROGS):
            pid_m = task % num_m
            pid_bh = task // num_m
            b = pid_bh // H
            h = pid_bh % H
            base_b = b * stride_qb
            h_off = h * HEAD_DIM

            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < L

            out_off = (
                b * stride_ob + offs_m[:, None] * stride_ol + h_off + offs_d[None, :]
            )
            o_f = tl.load(RAW_O + out_off, mask=mask_m[:, None], other=0.0).to(
                tl.float32
            )
            d_gated = tl.load(D_OUT + out_off, mask=mask_m[:, None], other=0.0).to(
                tl.float32
            )
            gate = tl.load(
                QKVG
                + base_b
                + offs_m[:, None] * stride_ql
                + 3 * D
                + h_off
                + offs_d[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            sig = tl.sigmoid(gate)
            d_gate = d_gated * o_f * sig * (1.0 - sig)
            do_f = d_gated * sig
            delta_m = tl.sum(do_f * o_f, axis=1)
            tl.store(
                D_QKVG
                + b * stride_dqb
                + offs_m[:, None] * stride_dql
                + 3 * D
                + h_off
                + offs_d[None, :],
                d_gate.to(D_QKVG.dtype.element_ty),
                mask=mask_m[:, None],
            )
            tl.store(DELTA + pid_bh * L + offs_m, delta_m, mask=mask_m)
            do_cast = do_f.to(QKVG.dtype.element_ty)
            bhl_base = pid_bh * L * HEAD_DIM + offs_m[:, None] * HEAD_DIM
            tl.store(DO_BUF + bhl_base + offs_d[None, :], do_cast, mask=mask_m[:, None])

            q_base = QKVG + base_b + offs_m[:, None] * stride_ql + h_off
            q1_raw = tl.load(
                q_base + offs_h[None, :], mask=mask_m[:, None], other=0.0
            ).to(tl.float32)
            q2_raw = tl.load(
                q_base + HALF_DIM + offs_h[None, :], mask=mask_m[:, None], other=0.0
            ).to(tl.float32)
            q_rstd = tl.math.rsqrt(
                (tl.sum(q1_raw * q1_raw + q2_raw * q2_raw, axis=1) * (1.0 / HEAD_DIM))[
                    :, None
                ]
                + EPS
            )
            q1_norm = q1_raw * q_rstd
            q2_norm = q2_raw * q_rstd
            cs_m = offs_m[:, None] * HALF_DIM + offs_h[None, :]
            cos_m = tl.load(COS + cs_m, mask=mask_m[:, None], other=1.0).to(tl.float32)
            sin_m = tl.load(SIN + cs_m, mask=mask_m[:, None], other=0.0).to(tl.float32)
            q1_rot = ((q1_norm * qw1) * cos_m - (q2_norm * qw2) * sin_m).to(
                QKVG.dtype.element_ty
            )
            q2_rot = ((q2_norm * qw2) * cos_m + (q1_norm * qw1) * sin_m).to(
                QKVG.dtype.element_ty
            )
            tl.store(QROT_BUF + bhl_base + offs_h[None, :], q1_rot, mask=mask_m[:, None])
            tl.store(
                QROT_BUF + bhl_base + HALF_DIM + offs_h[None, :],
                q2_rot,
                mask=mask_m[:, None],
            )
            lse_m = tl.load(LSE + pid_bh * L + offs_m, mask=mask_m, other=0.0)

            dq1_rot = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.float32)
            dq2_rot = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.float32)

            for start_n in range(0, L, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < L
                k_base = QKVG + base_b + offs_n[:, None] * stride_ql + D + h_off
                k1_raw = tl.load(
                    k_base + offs_h[None, :], mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                k2_raw = tl.load(
                    k_base + HALF_DIM + offs_h[None, :], mask=mask_n[:, None], other=0.0
                ).to(tl.float32)
                k_rstd = tl.math.rsqrt(
                    (
                        tl.sum(k1_raw * k1_raw + k2_raw * k2_raw, axis=1)
                        * (1.0 / HEAD_DIM)
                    )[:, None]
                    + EPS
                )
                cs_n = offs_n[:, None] * HALF_DIM + offs_h[None, :]
                cos_n = tl.load(COS + cs_n, mask=mask_n[:, None], other=1.0).to(
                    tl.float32
                )
                sin_n = tl.load(SIN + cs_n, mask=mask_n[:, None], other=0.0).to(
                    tl.float32
                )
                k1_rot = (
                    (k1_raw * k_rstd * kw1) * cos_n - (k2_raw * k_rstd * kw2) * sin_n
                ).to(QKVG.dtype.element_ty)
                k2_rot = (
                    (k2_raw * k_rstd * kw2) * cos_n + (k1_raw * k_rstd * kw1) * sin_n
                ).to(QKVG.dtype.element_ty)

                s = tl.dot(q1_rot, tl.trans(k1_rot), out_dtype=tl.float32)
                s = tl.dot(q2_rot, tl.trans(k2_rot), acc=s, out_dtype=tl.float32)
                if HAS_MASK:
                    km = (
                        tl.load(
                            KEY_MASK + b * stride_mb + offs_n * stride_ml,
                            mask=mask_n,
                            other=0,
                        )
                        != 0
                    )
                    valid_k = mask_n & km
                else:
                    valid_k = mask_n
                p = tl.where(
                    valid_k[None, :] & mask_m[:, None],
                    tl.math.exp2(s * qk_scale - lse_m[:, None]),
                    0.0,
                )

                v = tl.load(
                    QKVG
                    + base_b
                    + offs_n[:, None] * stride_ql
                    + 2 * D
                    + h_off
                    + offs_d[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                )
                dp = tl.dot(do_cast, tl.trans(v), out_dtype=tl.float32)
                ds = (p * (dp - delta_m[:, None]) * SM_SCALE).to(QKVG.dtype.element_ty)

                dq1_rot = tl.dot(ds, k1_rot, acc=dq1_rot, out_dtype=tl.float32)
                dq2_rot = tl.dot(ds, k2_rot, acc=dq2_rot, out_dtype=tl.float32)

            dq1_w = dq1_rot * cos_m + dq2_rot * sin_m
            dq2_w = dq2_rot * cos_m - dq1_rot * sin_m
            dqw1_acc += tl.sum(tl.where(mask_m[:, None], dq1_w * q1_norm, 0.0), axis=0)
            dqw2_acc += tl.sum(tl.where(mask_m[:, None], dq2_w * q2_norm, 0.0), axis=0)
            dq1_n = dq1_w * qw1
            dq2_n = dq2_w * qw2
            q_dot = (
                tl.sum(dq1_n * q1_norm + dq2_n * q2_norm, axis=1) * (1.0 / HEAD_DIM)
            )[:, None]
            dq_base = D_QKVG + b * stride_dqb + offs_m[:, None] * stride_dql + h_off
            tl.store(
                dq_base + offs_h[None, :],
                ((dq1_n - q1_norm * q_dot) * q_rstd).to(D_QKVG.dtype.element_ty),
                mask=mask_m[:, None],
            )
            tl.store(
                dq_base + HALF_DIM + offs_h[None, :],
                ((dq2_n - q2_norm * q_dot) * q_rstd).to(D_QKVG.dtype.element_ty),
                mask=mask_m[:, None],
            )

        tl.store(DQW_PART + pid * HEAD_DIM + offs_h, dqw1_acc)
        tl.store(DQW_PART + pid * HEAD_DIM + HALF_DIM + offs_h, dqw2_acc)

    @triton.jit
    def _triton_mega_attn_bwd_dkv_kernel(
        QKVG,
        KW,
        COS,
        SIN,
        KEY_MASK,
        LSE,
        DO_BUF,
        QROT_BUF,
        DELTA,
        D_QKVG,
        DKW_PART,
        stride_qb,
        stride_ql,
        stride_dqb,
        stride_dql,
        stride_mb,
        stride_ml,
        B,
        L,
        NUM_PROGS: tl.constexpr,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EPS: tl.constexpr,
        SM_SCALE: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n = tl.cdiv(L, BLOCK_N)
        total = B * H * num_n
        D = H * HEAD_DIM

        offs_h = tl.arange(0, HALF_DIM)
        offs_d = tl.arange(0, HEAD_DIM)
        kw1 = tl.load(KW + offs_h).to(tl.float32)
        kw2 = tl.load(KW + HALF_DIM + offs_h).to(tl.float32)
        dkw1_acc = tl.zeros([HALF_DIM], dtype=tl.float32)
        dkw2_acc = tl.zeros([HALF_DIM], dtype=tl.float32)

        inv_ln2 = 1.4426950408889634
        qk_scale = SM_SCALE * inv_ln2

        for task in range(pid, total, NUM_PROGS):
            pid_n = task % num_n
            pid_bh = task // num_n
            b = pid_bh // H
            h = pid_bh % H
            base_b = b * stride_qb
            h_off = h * HEAD_DIM

            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L

            k_base = QKVG + base_b + offs_n[:, None] * stride_ql + D + h_off
            k1_raw = tl.load(
                k_base + offs_h[None, :], mask=mask_n[:, None], other=0.0
            ).to(tl.float32)
            k2_raw = tl.load(
                k_base + HALF_DIM + offs_h[None, :], mask=mask_n[:, None], other=0.0
            ).to(tl.float32)
            k_rstd = tl.math.rsqrt(
                (tl.sum(k1_raw * k1_raw + k2_raw * k2_raw, axis=1) * (1.0 / HEAD_DIM))[
                    :, None
                ]
                + EPS
            )
            k1_norm = k1_raw * k_rstd
            k2_norm = k2_raw * k_rstd
            cs_n = offs_n[:, None] * HALF_DIM + offs_h[None, :]
            cos_n = tl.load(COS + cs_n, mask=mask_n[:, None], other=1.0).to(tl.float32)
            sin_n = tl.load(SIN + cs_n, mask=mask_n[:, None], other=0.0).to(tl.float32)
            k1_rot = ((k1_norm * kw1) * cos_n - (k2_norm * kw2) * sin_n).to(
                QKVG.dtype.element_ty
            )
            k2_rot = ((k2_norm * kw2) * cos_n + (k1_norm * kw1) * sin_n).to(
                QKVG.dtype.element_ty
            )
            v = tl.load(
                QKVG
                + base_b
                + offs_n[:, None] * stride_ql
                + 2 * D
                + h_off
                + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )

            if HAS_MASK:
                km = (
                    tl.load(
                        KEY_MASK + b * stride_mb + offs_n * stride_ml,
                        mask=mask_n,
                        other=0,
                    )
                    != 0
                )
                valid_k = mask_n & km
            else:
                valid_k = mask_n

            dk1_rot = tl.zeros([BLOCK_N, HALF_DIM], dtype=tl.float32)
            dk2_rot = tl.zeros([BLOCK_N, HALF_DIM], dtype=tl.float32)
            dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

            bhl_head = pid_bh * L * HEAD_DIM
            for start_m in range(0, L, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < L
                bhl_m = bhl_head + offs_m[:, None] * HEAD_DIM

                q1_rot = tl.load(
                    QROT_BUF + bhl_m + offs_h[None, :], mask=mask_m[:, None], other=0.0
                )
                q2_rot = tl.load(
                    QROT_BUF + bhl_m + HALF_DIM + offs_h[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                )

                s = tl.dot(q1_rot, tl.trans(k1_rot), out_dtype=tl.float32)
                s = tl.dot(q2_rot, tl.trans(k2_rot), acc=s, out_dtype=tl.float32)
                lse_m = tl.load(LSE + pid_bh * L + offs_m, mask=mask_m, other=0.0)
                p = tl.where(
                    valid_k[None, :] & mask_m[:, None],
                    tl.math.exp2(s * qk_scale - lse_m[:, None]),
                    0.0,
                )

                do_cast = tl.load(
                    DO_BUF + bhl_m + offs_d[None, :], mask=mask_m[:, None], other=0.0
                )

                dv_acc = tl.dot(
                    tl.trans(p.to(QKVG.dtype.element_ty)),
                    do_cast,
                    acc=dv_acc,
                    out_dtype=tl.float32,
                )

                dp = tl.dot(do_cast, tl.trans(v), out_dtype=tl.float32)
                delta_m = tl.load(DELTA + pid_bh * L + offs_m, mask=mask_m, other=0.0)
                ds_t = tl.trans(
                    (p * (dp - delta_m[:, None]) * SM_SCALE).to(QKVG.dtype.element_ty)
                )

                dk1_rot = tl.dot(ds_t, q1_rot, acc=dk1_rot, out_dtype=tl.float32)
                dk2_rot = tl.dot(ds_t, q2_rot, acc=dk2_rot, out_dtype=tl.float32)

            dk1_w = dk1_rot * cos_n + dk2_rot * sin_n
            dk2_w = dk2_rot * cos_n - dk1_rot * sin_n
            dkw1_acc += tl.sum(tl.where(mask_n[:, None], dk1_w * k1_norm, 0.0), axis=0)
            dkw2_acc += tl.sum(tl.where(mask_n[:, None], dk2_w * k2_norm, 0.0), axis=0)
            dk1_n = dk1_w * kw1
            dk2_n = dk2_w * kw2
            k_dot = (
                tl.sum(dk1_n * k1_norm + dk2_n * k2_norm, axis=1) * (1.0 / HEAD_DIM)
            )[:, None]
            dk_base = D_QKVG + b * stride_dqb + offs_n[:, None] * stride_dql + D + h_off
            tl.store(
                dk_base + offs_h[None, :],
                ((dk1_n - k1_norm * k_dot) * k_rstd).to(D_QKVG.dtype.element_ty),
                mask=mask_n[:, None],
            )
            tl.store(
                dk_base + HALF_DIM + offs_h[None, :],
                ((dk2_n - k2_norm * k_dot) * k_rstd).to(D_QKVG.dtype.element_ty),
                mask=mask_n[:, None],
            )
            tl.store(
                D_QKVG
                + b * stride_dqb
                + offs_n[:, None] * stride_dql
                + 2 * D
                + h_off
                + offs_d[None, :],
                dv_acc.to(D_QKVG.dtype.element_ty),
                mask=mask_n[:, None],
            )

        tl.store(DKW_PART + pid * HEAD_DIM + offs_h, dkw1_acc)
        tl.store(DKW_PART + pid * HEAD_DIM + HALF_DIM + offs_h, dkw2_acc)

    class _TritonMegaGatedRoPEAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            qkvg: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            key_mask: torch.Tensor | None,
            num_heads: int,
            eps: float,
        ) -> torch.Tensor:
            qkvg_c = qkvg.contiguous()
            b, l, four_d = qkvg_c.shape
            dim = four_d // 4
            head_dim = dim // num_heads
            half_dim = head_dim // 2
            out = torch.empty((b, l, dim), device=qkvg.device, dtype=qkvg_c.dtype)
            save_bwd = qkvg.requires_grad or qw.requires_grad or kw.requires_grad
            raw_o = (
                torch.empty_like(out)
                if save_bwd
                else torch.empty(1, device=qkvg.device, dtype=qkvg_c.dtype)
            )
            lse = (
                torch.empty((b, num_heads, l), device=qkvg.device, dtype=torch.float32)
                if save_bwd
                else torch.empty(1, device=qkvg.device, dtype=torch.float32)
            )
            has_mask = key_mask is not None
            km_c = (
                key_mask.to(device=qkvg.device, dtype=torch.bool).contiguous()
                if has_mask
                else torch.empty(1, device=qkvg.device, dtype=torch.bool)
            )
            bm = 128 if head_dim <= 32 else 64
            bn = 64
            grid = (b * num_heads, triton.cdiv(l, bm))
            _triton_mega_attn_fwd_kernel[grid](
                qkvg_c,
                qw,
                kw,
                cos,
                sin,
                km_c,
                out,
                raw_o,
                lse,
                qkvg_c.stride(0),
                qkvg_c.stride(1),
                out.stride(0),
                out.stride(1),
                km_c.stride(0) if has_mask else 0,
                km_c.stride(1) if has_mask else 0,
                b,
                l,
                H=num_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=half_dim,
                BLOCK_M=bm,
                BLOCK_N=bn,
                EPS=eps,
                SM_SCALE=1.0 / math.sqrt(head_dim),
                HAS_MASK=has_mask,
                SAVE_BWD=save_bwd,
                num_warps=4,
                num_stages=2,
            )
            ctx.save_for_backward(qkvg_c, qw, kw, cos, sin, km_c, raw_o, lse)
            ctx.meta = (b, l, num_heads, head_dim, half_dim, eps, has_mask)
            return out

        @staticmethod
        def backward(ctx, d_out: torch.Tensor):
            qkvg_c, qw, kw, cos, sin, km_c, raw_o, lse = ctx.saved_tensors
            b, l, num_heads, head_dim, half_dim, eps, has_mask = ctx.meta
            d_out_c = d_out.contiguous()
            dqkvg = torch.empty_like(qkvg_c)
            delta = torch.empty(
                (b, num_heads, l), device=qkvg_c.device, dtype=torch.float32
            )
            do_buf = torch.empty(
                (b, num_heads, l, head_dim), device=qkvg_c.device, dtype=qkvg_c.dtype
            )
            qrot_buf = torch.empty_like(do_buf)
            bm = 64 if head_dim <= 32 else 32
            bn = 64 if head_dim <= 32 else 32
            num_m = triton.cdiv(l, bm)
            num_n = triton.cdiv(l, bn)
            np_q = min(b * num_heads * num_m, 256)
            np_kv = min(b * num_heads * num_n, 256)
            dqw_part = torch.empty(
                (np_q, head_dim), device=qkvg_c.device, dtype=torch.float32
            )
            dkw_part = torch.empty(
                (np_kv, head_dim), device=qkvg_c.device, dtype=torch.float32
            )
            sm_scale = 1.0 / math.sqrt(head_dim)
            _triton_mega_attn_bwd_dq_kernel[(np_q,)](
                qkvg_c,
                qw,
                kw,
                cos,
                sin,
                km_c,
                raw_o,
                lse,
                d_out_c,
                dqkvg,
                delta,
                do_buf,
                qrot_buf,
                dqw_part,
                qkvg_c.stride(0),
                qkvg_c.stride(1),
                d_out_c.stride(0),
                d_out_c.stride(1),
                dqkvg.stride(0),
                dqkvg.stride(1),
                km_c.stride(0) if has_mask else 0,
                km_c.stride(1) if has_mask else 0,
                b,
                l,
                NUM_PROGS=np_q,
                H=num_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=half_dim,
                BLOCK_M=bm,
                BLOCK_N=bn,
                EPS=eps,
                SM_SCALE=sm_scale,
                HAS_MASK=has_mask,
                num_warps=4,
                num_stages=3,
            )
            _triton_mega_attn_bwd_dkv_kernel[(np_kv,)](
                qkvg_c,
                kw,
                cos,
                sin,
                km_c,
                lse,
                do_buf,
                qrot_buf,
                delta,
                dqkvg,
                dkw_part,
                qkvg_c.stride(0),
                qkvg_c.stride(1),
                dqkvg.stride(0),
                dqkvg.stride(1),
                km_c.stride(0) if has_mask else 0,
                km_c.stride(1) if has_mask else 0,
                b,
                l,
                NUM_PROGS=np_kv,
                H=num_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=half_dim,
                BLOCK_M=bm,
                BLOCK_N=bn,
                EPS=eps,
                SM_SCALE=sm_scale,
                HAS_MASK=has_mask,
                num_warps=4,
                num_stages=3,
            )
            dqw = dqw_part.sum(dim=0).to(dtype=qw.dtype)
            dkw = dkw_part.sum(dim=0).to(dtype=kw.dtype)
            return dqkvg, dqw, dkw, None, None, None, None, None

    # Split Fused QKVGPrep + AttnTransposeGate (used in fp32, dropout > 0, or general head_dim)
    @triton.jit
    def _triton_qkvg_prep_fwd_kernel(
        QKVG,
        QW,
        KW,
        COS,
        SIN,
        Q_OUT,
        K_OUT,
        V_OUT,
        G_OUT,
        Q_RSTD,
        K_RSTD,
        stride_qb,
        stride_ql,
        stride_ob,
        stride_oh,
        stride_ol,
        stride_gb,
        stride_gl,
        B,
        L,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_L: tl.constexpr,
        EPS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_l = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        D = H * HEAD_DIM
        h_off = h * HEAD_DIM

        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_h = tl.arange(0, BLOCK_HALF)
        mask_h = offs_h < HALF_DIM
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM
        mask_lh = mask_l[:, None] & mask_h[None, :]
        mask_ld = mask_l[:, None] & mask_d[None, :]

        qw1 = tl.load(QW + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        qw2 = tl.load(QW + HALF_DIM + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        kw1 = tl.load(KW + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        kw2 = tl.load(KW + HALF_DIM + offs_h, mask=mask_h, other=0.0).to(tl.float32)

        cs_ptrs = offs_l[:, None] * HALF_DIM + offs_h[None, :]
        cos = tl.load(COS + cs_ptrs, mask=mask_lh, other=1.0).to(tl.float32)
        sin = tl.load(SIN + cs_ptrs, mask=mask_lh, other=0.0).to(tl.float32)

        in_row = QKVG + b * stride_qb + offs_l[:, None] * stride_ql + h_off
        out_off = b * stride_ob + h * stride_oh + offs_l[:, None] * stride_ol

        q1 = tl.load(in_row + offs_h[None, :], mask=mask_lh, other=0.0).to(tl.float32)
        q2 = tl.load(in_row + HALF_DIM + offs_h[None, :], mask=mask_lh, other=0.0).to(
            tl.float32
        )
        q_rstd = tl.math.rsqrt(
            (tl.sum(q1 * q1 + q2 * q2, axis=1) * (1.0 / HEAD_DIM)) + EPS
        )
        q1n = q1 * q_rstd[:, None] * qw1
        q2n = q2 * q_rstd[:, None] * qw2
        tl.store(
            Q_OUT + out_off + offs_h[None, :],
            (q1n * cos - q2n * sin).to(Q_OUT.dtype.element_ty),
            mask=mask_lh,
        )
        tl.store(
            Q_OUT + out_off + HALF_DIM + offs_h[None, :],
            (q2n * cos + q1n * sin).to(Q_OUT.dtype.element_ty),
            mask=mask_lh,
        )
        tl.store(Q_RSTD + pid_bh * L + offs_l, q_rstd, mask=mask_l)

        k_row = in_row + D
        k1 = tl.load(k_row + offs_h[None, :], mask=mask_lh, other=0.0).to(tl.float32)
        k2 = tl.load(k_row + HALF_DIM + offs_h[None, :], mask=mask_lh, other=0.0).to(
            tl.float32
        )
        k_rstd = tl.math.rsqrt(
            (tl.sum(k1 * k1 + k2 * k2, axis=1) * (1.0 / HEAD_DIM)) + EPS
        )
        k1n = k1 * k_rstd[:, None] * kw1
        k2n = k2 * k_rstd[:, None] * kw2
        tl.store(
            K_OUT + out_off + offs_h[None, :],
            (k1n * cos - k2n * sin).to(K_OUT.dtype.element_ty),
            mask=mask_lh,
        )
        tl.store(
            K_OUT + out_off + HALF_DIM + offs_h[None, :],
            (k2n * cos + k1n * sin).to(K_OUT.dtype.element_ty),
            mask=mask_lh,
        )
        tl.store(K_RSTD + pid_bh * L + offs_l, k_rstd, mask=mask_l)

        v = tl.load(in_row + 2 * D + offs_d[None, :], mask=mask_ld, other=0.0)
        tl.store(V_OUT + out_off + offs_d[None, :], v, mask=mask_ld)

        g = tl.load(in_row + 3 * D + offs_d[None, :], mask=mask_ld, other=0.0)
        tl.store(
            G_OUT + b * stride_gb + offs_l[:, None] * stride_gl + h_off + offs_d[None, :],
            g,
            mask=mask_ld,
        )

    @triton.jit
    def _triton_qkvg_prep_bwd_kernel(
        QKVG,
        QW,
        KW,
        COS,
        SIN,
        Q_RSTD,
        K_RSTD,
        DQ,
        DK,
        DV,
        DG,
        D_QKVG,
        DQW_PART,
        DKW_PART,
        stride_qb,
        stride_ql,
        stride_ob,
        stride_oh,
        stride_ol,
        stride_gb,
        stride_gl,
        B,
        L,
        NUM_PROGS: tl.constexpr,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_l = tl.cdiv(L, BLOCK_L)
        total = B * H * num_l
        D = H * HEAD_DIM

        offs_h = tl.arange(0, BLOCK_HALF)
        mask_h = offs_h < HALF_DIM
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM

        qw1 = tl.load(QW + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        qw2 = tl.load(QW + HALF_DIM + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        kw1 = tl.load(KW + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        kw2 = tl.load(KW + HALF_DIM + offs_h, mask=mask_h, other=0.0).to(tl.float32)

        dqw1_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        dqw2_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        dkw1_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        dkw2_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)

        for task in range(pid, total, NUM_PROGS):
            pid_l = task % num_l
            pid_bh = task // num_l
            b = pid_bh // H
            h = pid_bh % H
            h_off = h * HEAD_DIM

            offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
            mask_l = offs_l < L
            mask_lh = mask_l[:, None] & mask_h[None, :]
            mask_ld = mask_l[:, None] & mask_d[None, :]

            cs_ptrs = offs_l[:, None] * HALF_DIM + offs_h[None, :]
            cos = tl.load(COS + cs_ptrs, mask=mask_lh, other=1.0).to(tl.float32)
            sin = tl.load(SIN + cs_ptrs, mask=mask_lh, other=0.0).to(tl.float32)

            in_off = b * stride_qb + offs_l[:, None] * stride_ql + h_off
            bh_off = b * stride_ob + h * stride_oh + offs_l[:, None] * stride_ol

            dq1_r = tl.load(DQ + bh_off + offs_h[None, :], mask=mask_lh, other=0.0).to(
                tl.float32
            )
            dq2_r = tl.load(
                DQ + bh_off + HALF_DIM + offs_h[None, :], mask=mask_lh, other=0.0
            ).to(tl.float32)
            dq1_w = dq1_r * cos + dq2_r * sin
            dq2_w = dq2_r * cos - dq1_r * sin
            q1 = tl.load(QKVG + in_off + offs_h[None, :], mask=mask_lh, other=0.0).to(
                tl.float32
            )
            q2 = tl.load(
                QKVG + in_off + HALF_DIM + offs_h[None, :], mask=mask_lh, other=0.0
            ).to(tl.float32)
            q_rstd = tl.load(Q_RSTD + pid_bh * L + offs_l, mask=mask_l, other=0.0)[
                :, None
            ]
            q1n = q1 * q_rstd
            q2n = q2 * q_rstd
            dqw1_acc += tl.sum(tl.where(mask_lh, dq1_w * q1n, 0.0), axis=0)
            dqw2_acc += tl.sum(tl.where(mask_lh, dq2_w * q2n, 0.0), axis=0)
            dq1n = dq1_w * qw1
            dq2n = dq2_w * qw2
            qdot = (tl.sum(dq1n * q1n + dq2n * q2n, axis=1) * (1.0 / HEAD_DIM))[:, None]
            tl.store(
                D_QKVG + in_off + offs_h[None, :],
                ((dq1n - q1n * qdot) * q_rstd).to(D_QKVG.dtype.element_ty),
                mask=mask_lh,
            )
            tl.store(
                D_QKVG + in_off + HALF_DIM + offs_h[None, :],
                ((dq2n - q2n * qdot) * q_rstd).to(D_QKVG.dtype.element_ty),
                mask=mask_lh,
            )

            dk1_r = tl.load(DK + bh_off + offs_h[None, :], mask=mask_lh, other=0.0).to(
                tl.float32
            )
            dk2_r = tl.load(
                DK + bh_off + HALF_DIM + offs_h[None, :], mask=mask_lh, other=0.0
            ).to(tl.float32)
            dk1_w = dk1_r * cos + dk2_r * sin
            dk2_w = dk2_r * cos - dk1_r * sin
            k1 = tl.load(
                QKVG + in_off + D + offs_h[None, :], mask=mask_lh, other=0.0
            ).to(tl.float32)
            k2 = tl.load(
                QKVG + in_off + D + HALF_DIM + offs_h[None, :], mask=mask_lh, other=0.0
            ).to(tl.float32)
            k_rstd = tl.load(K_RSTD + pid_bh * L + offs_l, mask=mask_l, other=0.0)[
                :, None
            ]
            k1n = k1 * k_rstd
            k2n = k2 * k_rstd
            dkw1_acc += tl.sum(tl.where(mask_lh, dk1_w * k1n, 0.0), axis=0)
            dkw2_acc += tl.sum(tl.where(mask_lh, dk2_w * k2n, 0.0), axis=0)
            dk1n = dk1_w * kw1
            dk2n = dk2_w * kw2
            kdot = (tl.sum(dk1n * k1n + dk2n * k2n, axis=1) * (1.0 / HEAD_DIM))[:, None]
            tl.store(
                D_QKVG + in_off + D + offs_h[None, :],
                ((dk1n - k1n * kdot) * k_rstd).to(D_QKVG.dtype.element_ty),
                mask=mask_lh,
            )
            tl.store(
                D_QKVG + in_off + D + HALF_DIM + offs_h[None, :],
                ((dk2n - k2n * kdot) * k_rstd).to(D_QKVG.dtype.element_ty),
                mask=mask_lh,
            )

            dv = tl.load(DV + bh_off + offs_d[None, :], mask=mask_ld, other=0.0)
            tl.store(D_QKVG + in_off + 2 * D + offs_d[None, :], dv, mask=mask_ld)
            dg = tl.load(
                DG + b * stride_gb + offs_l[:, None] * stride_gl + h_off + offs_d[None, :],
                mask=mask_ld,
                other=0.0,
            )
            tl.store(D_QKVG + in_off + 3 * D + offs_d[None, :], dg, mask=mask_ld)

        tl.store(DQW_PART + pid * HEAD_DIM + offs_h, dqw1_acc, mask=mask_h)
        tl.store(DQW_PART + pid * HEAD_DIM + HALF_DIM + offs_h, dqw2_acc, mask=mask_h)
        tl.store(DKW_PART + pid * HEAD_DIM + offs_h, dkw1_acc, mask=mask_h)
        tl.store(DKW_PART + pid * HEAD_DIM + HALF_DIM + offs_h, dkw2_acc, mask=mask_h)

    class _TritonQKVGPrepFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            qkvg: torch.Tensor,
            qw: torch.Tensor,
            kw: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            num_heads: int,
            eps: float,
            out_dtype: torch.dtype,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            qkvg_c = qkvg.contiguous()
            b, l, four_d = qkvg_c.shape
            dim = four_d // 4
            head_dim = dim // num_heads
            half_dim = head_dim // 2
            block_half = triton.next_power_of_2(half_dim)
            block_d = triton.next_power_of_2(head_dim)
            block_l = 32
            q_out = torch.empty(
                (b, num_heads, l, head_dim), device=qkvg.device, dtype=out_dtype
            )
            k_out = torch.empty_like(q_out)
            v_out = torch.empty_like(q_out)
            g_out = torch.empty((b, l, dim), device=qkvg.device, dtype=qkvg_c.dtype)
            q_rstd = torch.empty(
                (b, num_heads, l), device=qkvg.device, dtype=torch.float32
            )
            k_rstd = torch.empty_like(q_rstd)
            grid = (b * num_heads, triton.cdiv(l, block_l))
            _triton_qkvg_prep_fwd_kernel[grid](
                qkvg_c,
                qw,
                kw,
                cos,
                sin,
                q_out,
                k_out,
                v_out,
                g_out,
                q_rstd,
                k_rstd,
                qkvg_c.stride(0),
                qkvg_c.stride(1),
                q_out.stride(0),
                q_out.stride(1),
                q_out.stride(2),
                g_out.stride(0),
                g_out.stride(1),
                b,
                l,
                H=num_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=half_dim,
                BLOCK_HALF=block_half,
                BLOCK_D=block_d,
                BLOCK_L=block_l,
                EPS=eps,
                num_warps=2 if block_d <= 32 else 4,
            )
            ctx.save_for_backward(qkvg_c, qw, kw, cos, sin, q_rstd, k_rstd)
            ctx.meta = (b, l, num_heads, head_dim, half_dim, block_half, block_d, block_l)
            return q_out, k_out, v_out, g_out

        @staticmethod
        def backward(ctx, dq, dk, dv, dg):
            qkvg_c, qw, kw, cos, sin, q_rstd, k_rstd = ctx.saved_tensors
            b, l, num_heads, head_dim, half_dim, block_half, block_d, block_l = ctx.meta
            dq_c = dq.contiguous()
            dk_c = dk.contiguous()
            dv_c = dv.contiguous()
            dg_c = dg.contiguous()
            dqkvg = torch.empty_like(qkvg_c)
            num_l = triton.cdiv(l, block_l)
            num_progs = min(b * num_heads * num_l, 256)
            dqw_part = torch.empty(
                (num_progs, head_dim), device=qkvg_c.device, dtype=torch.float32
            )
            dkw_part = torch.empty_like(dqw_part)
            _triton_qkvg_prep_bwd_kernel[(num_progs,)](
                qkvg_c,
                qw,
                kw,
                cos,
                sin,
                q_rstd,
                k_rstd,
                dq_c,
                dk_c,
                dv_c,
                dg_c,
                dqkvg,
                dqw_part,
                dkw_part,
                qkvg_c.stride(0),
                qkvg_c.stride(1),
                dq_c.stride(0),
                dq_c.stride(1),
                dq_c.stride(2),
                dg_c.stride(0),
                dg_c.stride(1),
                b,
                l,
                NUM_PROGS=num_progs,
                H=num_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=half_dim,
                BLOCK_HALF=block_half,
                BLOCK_D=block_d,
                BLOCK_L=block_l,
                num_warps=4,
            )
            dqw = dqw_part.sum(dim=0).to(dtype=qw.dtype)
            dkw = dkw_part.sum(dim=0).to(dtype=kw.dtype)
            return dqkvg, dqw, dkw, None, None, None, None, None

    @triton.jit
    def _triton_attn_transpose_gate_fwd_kernel(
        ATTN,
        GATE,
        OUT,
        stride_ab,
        stride_ah,
        stride_al,
        stride_gb,
        stride_gl,
        B,
        L,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_l = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        h_off = h * HEAD_DIM

        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM
        mask = mask_l[:, None] & mask_d[None, :]

        a = tl.load(
            ATTN + b * stride_ab + h * stride_ah + offs_l[:, None] * stride_al + offs_d[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        g_off = b * stride_gb + offs_l[:, None] * stride_gl + h_off + offs_d[None, :]
        g = tl.load(GATE + g_off, mask=mask, other=0.0).to(tl.float32)
        out = (a * tl.sigmoid(g)).to(OUT.dtype.element_ty)
        tl.store(OUT + g_off, out, mask=mask)

    @triton.jit
    def _triton_attn_transpose_gate_bwd_kernel(
        D_OUT,
        ATTN,
        GATE,
        D_ATTN,
        D_GATE,
        stride_ab,
        stride_ah,
        stride_al,
        stride_gb,
        stride_gl,
        B,
        L,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_l = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        h_off = h * HEAD_DIM

        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM
        mask = mask_l[:, None] & mask_d[None, :]

        a_off = b * stride_ab + h * stride_ah + offs_l[:, None] * stride_al + offs_d[None, :]
        g_off = b * stride_gb + offs_l[:, None] * stride_gl + h_off + offs_d[None, :]
        do = tl.load(D_OUT + g_off, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(ATTN + a_off, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(GATE + g_off, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        da = (do * sig).to(D_ATTN.dtype.element_ty)
        dg = (do * a * sig * (1.0 - sig)).to(D_GATE.dtype.element_ty)
        tl.store(D_ATTN + a_off, da, mask=mask)
        tl.store(D_GATE + g_off, dg, mask=mask)

    class _TritonAttnTransposeGateFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            attn_c = attn.contiguous()
            gate_c = gate.contiguous()
            b, h, l, head_dim = attn_c.shape
            block_d = triton.next_power_of_2(head_dim)
            block_l = 32
            out = torch.empty_like(gate_c)
            grid = (b * h, triton.cdiv(l, block_l))
            _triton_attn_transpose_gate_fwd_kernel[grid](
                attn_c,
                gate_c,
                out,
                attn_c.stride(0),
                attn_c.stride(1),
                attn_c.stride(2),
                gate_c.stride(0),
                gate_c.stride(1),
                b,
                l,
                H=h,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
                BLOCK_L=block_l,
                num_warps=2 if block_d <= 32 else 4,
            )
            ctx.save_for_backward(attn_c, gate_c)
            ctx.meta = (b, h, l, head_dim, block_d, block_l)
            return out

        @staticmethod
        def backward(ctx, d_out: torch.Tensor):
            attn_c, gate_c = ctx.saved_tensors
            b, h, l, head_dim, block_d, block_l = ctx.meta
            d_out_c = d_out.contiguous()
            d_attn = torch.empty_like(attn_c)
            d_gate = torch.empty_like(gate_c)
            grid = (b * h, triton.cdiv(l, block_l))
            _triton_attn_transpose_gate_bwd_kernel[grid](
                d_out_c,
                attn_c,
                gate_c,
                d_attn,
                d_gate,
                attn_c.stride(0),
                attn_c.stride(1),
                attn_c.stride(2),
                gate_c.stride(0),
                gate_c.stride(1),
                b,
                l,
                H=h,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
                BLOCK_L=block_l,
                num_warps=2 if block_d <= 32 else 4,
            )
            return d_attn, d_gate

    # -------------------------------------------------------------------------
    # 3. Fused SwiGLU & Exact-erf GEGLU (chunked [..., 2*H] -> [..., H])
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_gated_act_fwd_kernel(
        X_PTR,
        Y_PTR,
        N,
        H: tl.constexpr,
        IS_GELU: tl.constexpr,
        BM: tl.constexpr,
        BH: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_h = pid_h * BH + tl.arange(0, BH)
        mask = (offs_m[:, None] < N) & (offs_h[None, :] < H)
        base = offs_m[:, None] * (2 * H) + offs_h[None, :]

        g = tl.load(X_PTR + base, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(X_PTR + base + H, mask=mask, other=0.0).to(tl.float32)
        if IS_GELU:
            act = g * (0.5 * (1.0 + tl.math.erf(g * 0.7071067811865475244)))
        else:
            act = g * tl.sigmoid(g)
        out = (act * v).to(Y_PTR.dtype.element_ty)
        tl.store(Y_PTR + offs_m[:, None] * H + offs_h[None, :], out, mask=mask)

    @triton.jit
    def _triton_gated_act_bwd_kernel(
        X_PTR,
        DY_PTR,
        DX_PTR,
        N,
        H: tl.constexpr,
        IS_GELU: tl.constexpr,
        BM: tl.constexpr,
        BH: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_h = pid_h * BH + tl.arange(0, BH)
        mask = (offs_m[:, None] < N) & (offs_h[None, :] < H)
        base = offs_m[:, None] * (2 * H) + offs_h[None, :]

        g = tl.load(X_PTR + base, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(X_PTR + base + H, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_PTR + offs_m[:, None] * H + offs_h[None, :], mask=mask, other=0.0).to(
            tl.float32
        )

        if IS_GELU:
            cdf = 0.5 * (1.0 + tl.math.erf(g * 0.7071067811865475244))
            pdf = 0.39894228040143267794 * tl.math.exp(-0.5 * g * g)
            d_v = dy * (g * cdf)
            d_g = dy * v * (cdf + g * pdf)
        else:
            sig = tl.sigmoid(g)
            silu = g * sig
            d_v = dy * silu
            d_g = dy * v * sig * (1.0 + g * (1.0 - sig))

        tl.store(DX_PTR + base, d_g.to(DX_PTR.dtype.element_ty), mask=mask)
        tl.store(DX_PTR + base + H, d_v.to(DX_PTR.dtype.element_ty), mask=mask)

    class _TritonGatedActFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, is_gelu: bool) -> torch.Tensor:
            x_c = x.contiguous()
            h = x_c.shape[-1] // 2
            n = x_c.numel() // (2 * h)
            y = torch.empty((*x_c.shape[:-1], h), device=x.device, dtype=x_c.dtype)
            bm = 8
            bh = min(128, triton.next_power_of_2(h))
            grid = (triton.cdiv(n, bm), triton.cdiv(h, bh))
            _triton_gated_act_fwd_kernel[grid](
                x_c, y, n, H=h, IS_GELU=is_gelu, BM=bm, BH=bh, num_warps=4
            )
            ctx.save_for_backward(x_c)
            ctx.meta = (n, h, is_gelu)
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            (x_c,) = ctx.saved_tensors
            n, h, is_gelu = ctx.meta
            dy_c = dy.contiguous()
            dx = torch.empty_like(x_c)
            if h <= 1024:
                bm = 1
                bh = triton.next_power_of_2(h)
            else:
                bm = 4
                bh = 256
            grid = (triton.cdiv(n, bm), triton.cdiv(h, bh))
            _triton_gated_act_bwd_kernel[grid](
                x_c, dy_c, dx, n, H=h, IS_GELU=is_gelu, BM=bm, BH=bh, num_warps=4
            )
            return dx, None

    # -------------------------------------------------------------------------
    # 4. Fused Mixed-Dtype Residual Add, Fused FFN-Residual+DropPath, &
    #    Fused DropPath Residual Merge (native strided read/write, zero copy)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_scaled_add_fwd_kernel(
        X_PTR,
        DELTA_PTR,
        Y_PTR,
        KEEP_PTR,
        KEEP_SCALAR,
        stride_xb,
        stride_xl,
        L_X,
        ROWS_PER_BATCH,
        D,
        KEEP_MODE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        bx = row // L_X
        lx = row % L_X
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        x = tl.load(X_PTR + bx * stride_xb + lx * stride_xl + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        dl = tl.load(DELTA_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        if KEEP_MODE == 0:
            y = x + dl
        elif KEEP_MODE == 1:
            y = x + dl * KEEP_SCALAR
        else:
            b_idx = row // ROWS_PER_BATCH
            keep = tl.load(KEEP_PTR + b_idx).to(tl.float32)
            y = x + dl * keep
        tl.store(Y_PTR + row * D + offs, y.to(Y_PTR.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_scale_cast_bwd_kernel(
        DY_PTR,
        DDELTA_PTR,
        KEEP_PTR,
        KEEP_SCALAR,
        stride_yb,
        stride_yl,
        L_Y,
        ROWS_PER_BATCH,
        D,
        KEEP_MODE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        by = row // L_Y
        ly = row % L_Y
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        dy = tl.load(
            DY_PTR + by * stride_yb + ly * stride_yl + offs, mask=mask, other=0.0
        ).to(tl.float32)
        if KEEP_MODE == 0:
            out = dy
        elif KEEP_MODE == 1:
            out = dy * KEEP_SCALAR
        else:
            b_idx = row // ROWS_PER_BATCH
            keep = tl.load(KEEP_PTR + b_idx).to(tl.float32)
            out = dy * keep
        tl.store(
            DDELTA_PTR + row * D + offs, out.to(DDELTA_PTR.dtype.element_ty), mask=mask
        )

    class _TritonScaledAddFn(torch.autograd.Function):
        """Fused `x + delta * keep` for linear-chain residual blocks.
        Saves zero tensors when `keep` is None or scalar float (preserving
        `checkpoint(use_reentrant=False)` early-exit), and in backward passes
        `dx = dy` with zero copy while computing `d_delta` in one strided kernel.
        """

        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            delta: torch.Tensor,
            keep: torch.Tensor | float | None,
        ) -> torch.Tensor:
            x_ref, bx, lx, stride_xb, stride_xl = _flatten_row_strides(x)
            dl_c = delta.contiguous()
            d = x.shape[-1]
            n = bx * lx
            y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            if keep is None:
                keep_mode = 0
                keep_t = dl_c
                keep_s = 1.0
                rows_per_batch = n
            elif isinstance(keep, torch.Tensor):
                keep_mode = 2
                keep_t = keep.reshape(-1).contiguous()
                keep_s = 1.0
                rows_per_batch = n // keep_t.shape[0]
            else:
                keep_mode = 1
                keep_t = dl_c
                keep_s = float(keep)
                rows_per_batch = n
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 256 else (4 if block_d <= 1024 else 8)
            _triton_scaled_add_fwd_kernel[(n,)](
                x_ref,
                dl_c,
                y,
                keep_t,
                keep_s,
                stride_xb,
                stride_xl,
                lx,
                rows_per_batch,
                d,
                KEEP_MODE=keep_mode,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            if keep_mode == 2:
                ctx.save_for_backward(keep_t)
            ctx.meta = (
                x.shape,
                delta.dtype,
                n,
                d,
                rows_per_batch,
                keep_mode,
                keep_s,
                block_d,
                num_warps,
            )
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            (
                shape,
                dl_dtype,
                n,
                d,
                rows_per_batch,
                keep_mode,
                keep_s,
                block_d,
                num_warps,
            ) = ctx.meta
            if keep_mode == 0 and dy.dtype == dl_dtype and dy.is_contiguous():
                return dy, dy, None
            keep_t = ctx.saved_tensors[0] if keep_mode == 2 else dy
            dy_ref, _by, ly, stride_yb, stride_yl = _flatten_row_strides(dy)
            d_delta = torch.empty(shape, device=dy.device, dtype=dl_dtype)
            _triton_scale_cast_bwd_kernel[(n,)](
                dy_ref,
                d_delta,
                keep_t,
                keep_s,
                stride_yb,
                stride_yl,
                ly,
                rows_per_batch,
                d,
                KEEP_MODE=keep_mode,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            return dy, d_delta, None

    @triton.jit
    def _triton_mixed_add_fwd_kernel(
        X_PTR,
        DELTA_PTR,
        OUT_PTR,
        stride_xb,
        stride_xl,
        L_X,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // L_X
        l = row % L_X
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_PTR + b * stride_xb + l * stride_xl + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        d = tl.load(DELTA_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT_PTR + row * D + offs, (x + d).to(OUT_PTR.dtype.element_ty), mask=mask)

    class _TritonMixedAddFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
            x_ref, b_k, l_k, stride_b, stride_l = _flatten_row_strides(x)
            delta_c = delta.contiguous()
            d = x.shape[-1]
            n = b_k * l_k
            out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 256 else 4
            _triton_mixed_add_fwd_kernel[(n,)](
                x_ref,
                delta_c,
                out,
                stride_b,
                stride_l,
                l_k,
                d,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.delta_dtype = delta.dtype
            return out

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            d_delta = dy if dy.dtype == ctx.delta_dtype else dy.to(dtype=ctx.delta_dtype)
            return dy, d_delta

    @triton.jit
    def _triton_drop_path_fwd_kernel(
        H_PTR,
        OUT_PTR,
        Y_PTR,
        KEEP_PTR,
        KEEP_SCALAR,
        B,
        F_LEN,
        N_BANDS,
        D,
        PERMUTE_OUT: tl.constexpr,
        IS_TENSOR_KEEP: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        n = row % N_BANDS
        bf = row // N_BANDS
        f = bf % F_LEN
        b = bf // F_LEN
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        h = tl.load(H_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        if PERMUTE_OUT:
            out_row = (b * N_BANDS + n) * F_LEN + f
        else:
            out_row = row
        o = tl.load(OUT_PTR + out_row * D + offs, mask=mask, other=0.0).to(tl.float32)
        keep = (
            tl.load(KEEP_PTR + b).to(tl.float32) if IS_TENSOR_KEEP else KEEP_SCALAR
        )
        y = h + (o - h) * keep
        tl.store(Y_PTR + row * D + offs, y.to(Y_PTR.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_drop_path_bwd_kernel(
        DY_PTR,
        DH_PTR,
        DOUT_PTR,
        KEEP_PTR,
        KEEP_SCALAR,
        B,
        F_LEN,
        N_BANDS,
        D,
        PERMUTE_OUT: tl.constexpr,
        IS_TENSOR_KEEP: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        n = row % N_BANDS
        bf = row // N_BANDS
        f = bf % F_LEN
        b = bf // F_LEN
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        dy = tl.load(DY_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        keep = (
            tl.load(KEEP_PTR + b).to(tl.float32) if IS_TENSOR_KEEP else KEEP_SCALAR
        )
        dh = dy * (1.0 - keep)
        do = dy * keep
        tl.store(DH_PTR + row * D + offs, dh.to(DH_PTR.dtype.element_ty), mask=mask)
        if PERMUTE_OUT:
            out_row = (b * N_BANDS + n) * F_LEN + f
        else:
            out_row = row
        tl.store(
            DOUT_PTR + out_row * D + offs, do.to(DOUT_PTR.dtype.element_ty), mask=mask
        )

    class _TritonDropPathMergeFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            h: torch.Tensor,
            out: torch.Tensor,
            keep: torch.Tensor | float,
            permute_out: bool,
        ) -> torch.Tensor:
            h_c = h.contiguous()
            out_c = out.contiguous()
            b, f_len, n_bands, d = h_c.shape
            n_rows = b * f_len * n_bands
            y = torch.empty_like(h_c)
            is_tensor = isinstance(keep, torch.Tensor)
            keep_t = (
                keep.reshape(b).contiguous()
                if is_tensor
                else torch.empty(1, device=h.device, dtype=torch.float32)
            )
            keep_s = 0.0 if is_tensor else float(keep)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 256 else 4
            _triton_drop_path_fwd_kernel[(n_rows,)](
                h_c,
                out_c,
                y,
                keep_t,
                keep_s,
                b,
                f_len,
                n_bands,
                d,
                PERMUTE_OUT=permute_out,
                IS_TENSOR_KEEP=is_tensor,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(keep_t)
            ctx.meta = (
                out_c.shape,
                h_c.dtype,
                out_c.dtype,
                b,
                f_len,
                n_bands,
                d,
                permute_out,
                is_tensor,
                keep_s,
                block_d,
                num_warps,
            )
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            (keep_t,) = ctx.saved_tensors
            (
                out_shape,
                h_dtype,
                out_dtype,
                b,
                f_len,
                n_bands,
                d,
                permute_out,
                is_tensor,
                keep_s,
                block_d,
                num_warps,
            ) = ctx.meta
            dy_c = dy.contiguous()
            n_rows = b * f_len * n_bands
            dh = torch.empty((b, f_len, n_bands, d), device=dy.device, dtype=h_dtype)
            d_out = torch.empty(out_shape, device=dy.device, dtype=out_dtype)
            _triton_drop_path_bwd_kernel[(n_rows,)](
                dy_c,
                dh,
                d_out,
                keep_t,
                keep_s,
                b,
                f_len,
                n_bands,
                d,
                PERMUTE_OUT=permute_out,
                IS_TENSOR_KEEP=is_tensor,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            return dh, d_out, None, None

    # -------------------------------------------------------------------------
    # 5. Fused Channel-Last Depthwise Conv1d (K=3/5/7, native strided input,
    #    optional frame_mask, optional SiLU, optional unmasked residual add)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_dwconv1d_cl_fwd_kernel(
        X_PTR,
        W_PTR,
        B_PTR,
        MASK_PTR,
        Y_PTR,
        PRE_PTR,
        stride_xb,
        stride_xl,
        stride_mb,
        stride_ml,
        B,
        L,
        D,
        K: tl.constexpr,
        PAD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_MASK: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        RESIDUAL: tl.constexpr,
        SAVE_PRE: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_l = tl.program_id(1)
        pid_d = tl.program_id(2)

        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        mask_ld = mask_l[:, None] & mask_d[None, :]

        acc = tl.broadcast_to(
            tl.load(B_PTR + offs_d, mask=mask_d, other=0.0).to(tl.float32)[None, :],
            [BLOCK_L, BLOCK_D],
        )
        base_x = X_PTR + pid_b * stride_xb
        for k in tl.static_range(K):
            pos = offs_l + (k - PAD)
            in_bounds = (pos >= 0) & (pos < L)
            xv = tl.load(
                base_x + pos[:, None] * stride_xl + offs_d[None, :],
                mask=in_bounds[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                mv = tl.load(
                    MASK_PTR + pid_b * stride_mb + pos * stride_ml,
                    mask=in_bounds,
                    other=0.0,
                ).to(tl.float32)
                xv = xv * mv[:, None]
            wk = tl.load(W_PTR + offs_d * K + k, mask=mask_d, other=0.0).to(tl.float32)
            acc += xv * wk[None, :]

        out_off = (pid_b * L + offs_l[:, None]) * D + offs_d[None, :]
        if SAVE_PRE:
            tl.store(PRE_PTR + out_off, acc, mask=mask_ld)
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        if RESIDUAL:
            x0 = tl.load(
                base_x + offs_l[:, None] * stride_xl + offs_d[None, :],
                mask=mask_ld,
                other=0.0,
            ).to(tl.float32)
            acc = acc + x0
        tl.store(Y_PTR + out_off, acc.to(Y_PTR.dtype.element_ty), mask=mask_ld)

    @triton.jit
    def _triton_dwconv1d_cl_bwd_kernel(
        X_PTR,
        W_PTR,
        MASK_PTR,
        PRE_PTR,
        DY_PTR,
        DX_PTR,
        DW_PART_PTR,
        DB_PART_PTR,
        stride_xb,
        stride_xl,
        stride_mb,
        stride_ml,
        B,
        L,
        D,
        K: tl.constexpr,
        PAD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_MASK: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        RESIDUAL: tl.constexpr,
        N_SLOTS: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_l = tl.program_id(1)
        pid_d = tl.program_id(2)

        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        mask_ld = mask_l[:, None] & mask_d[None, :]

        base_x = X_PTR + pid_b * stride_xb
        out_off = (pid_b * L + offs_l[:, None]) * D + offs_d[None, :]
        dy_cur = tl.load(DY_PTR + out_off, mask=mask_ld, other=0.0).to(tl.float32)
        if APPLY_SILU:
            pre_cur = tl.load(PRE_PTR + out_off, mask=mask_ld, other=0.0)
            sig_c = tl.sigmoid(pre_cur)
            dpre_cur = dy_cur * sig_c * (1.0 + pre_cur * (1.0 - sig_c))
        else:
            dpre_cur = dy_cur

        # Accumulate db & dw into striped slot (zero high-contention atomics)
        slot = (pid_b * tl.num_programs(1) + pid_l) % N_SLOTS
        db_tile = tl.sum(tl.where(mask_ld, dpre_cur, 0.0), axis=0)
        tl.atomic_add(DB_PART_PTR + slot * D + offs_d, db_tile, mask=mask_d)

        dx_acc = tl.zeros([BLOCK_L, BLOCK_D], dtype=tl.float32)
        for k in tl.static_range(K):
            # dw[d, k] += sum_t dpre[t, d] * x_masked[t + k - PAD, d]
            pos_x = offs_l + (k - PAD)
            in_x = (pos_x >= 0) & (pos_x < L)
            xv = tl.load(
                base_x + pos_x[:, None] * stride_xl + offs_d[None, :],
                mask=in_x[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                mv_x = tl.load(
                    MASK_PTR + pid_b * stride_mb + pos_x * stride_ml,
                    mask=in_x,
                    other=0.0,
                ).to(tl.float32)
                xv = xv * mv_x[:, None]
            dw_k = tl.sum(tl.where(mask_ld, dpre_cur * xv, 0.0), axis=0)
            tl.atomic_add(
                DW_PART_PTR + (slot * K + k) * D + offs_d, dw_k, mask=mask_d
            )

            # dx_masked[u, d] += w[d, k] * dpre[u - k + PAD, d]
            pos_y = offs_l + (PAD - k)
            in_y = (pos_y >= 0) & (pos_y < L)
            y_off = (pid_b * L + pos_y[:, None]) * D + offs_d[None, :]
            dy_s = tl.load(
                DY_PTR + y_off, mask=in_y[:, None] & mask_d[None, :], other=0.0
            ).to(tl.float32)
            if APPLY_SILU:
                pre_s = tl.load(
                    PRE_PTR + y_off, mask=in_y[:, None] & mask_d[None, :], other=0.0
                )
                sig_s = tl.sigmoid(pre_s)
                dpre_s = dy_s * sig_s * (1.0 + pre_s * (1.0 - sig_s))
            else:
                dpre_s = dy_s
            wk = tl.load(W_PTR + offs_d * K + k, mask=mask_d, other=0.0).to(tl.float32)
            dx_acc += dpre_s * wk[None, :]

        if HAS_MASK:
            mv_u = tl.load(
                MASK_PTR + pid_b * stride_mb + offs_l * stride_ml,
                mask=mask_l,
                other=0.0,
            ).to(tl.float32)
            dx_acc = dx_acc * mv_u[:, None]
        if RESIDUAL:
            dx_acc = dx_acc + dy_cur
        tl.store(DX_PTR + out_off, dx_acc.to(DX_PTR.dtype.element_ty), mask=mask_ld)

    class _TritonDWConv1dCLFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor,
            frame_mask: torch.Tensor | None,
            apply_silu: bool,
            residual: bool,
            out_dtype: torch.dtype,
        ) -> torch.Tensor:
            # x: [B, L, D] with stride(-1) == 1 (possibly strided along B, L!)
            x_ref = x if x.stride(-1) == 1 else x.contiguous()
            b, l, d = x_ref.shape
            k = weight.shape[-1]
            pad = k // 2
            w_c = weight.reshape(d, k).contiguous()
            b_c = bias.contiguous()
            has_mask = frame_mask is not None
            mask_c = (
                frame_mask.to(device=x.device, dtype=torch.float32).contiguous()
                if has_mask
                else torch.empty(1, device=x.device, dtype=torch.float32)
            )
            y = torch.empty((b, l, d), device=x.device, dtype=out_dtype)
            save_pre = apply_silu and (
                x.requires_grad or weight.requires_grad or bias.requires_grad
            )
            pre = (
                torch.empty((b, l, d), device=x.device, dtype=torch.float32)
                if save_pre
                else torch.empty(1, device=x.device, dtype=torch.float32)
            )
            block_l = 32
            block_d = min(64, triton.next_power_of_2(d))
            grid = (b, triton.cdiv(l, block_l), triton.cdiv(d, block_d))
            _triton_dwconv1d_cl_fwd_kernel[grid](
                x_ref,
                w_c,
                b_c,
                mask_c,
                y,
                pre,
                x_ref.stride(0),
                x_ref.stride(1),
                mask_c.stride(0) if has_mask else 0,
                mask_c.stride(1) if has_mask else 0,
                b,
                l,
                d,
                K=k,
                PAD=pad,
                BLOCK_L=block_l,
                BLOCK_D=block_d,
                HAS_MASK=has_mask,
                APPLY_SILU=apply_silu,
                RESIDUAL=residual,
                SAVE_PRE=save_pre,
                num_warps=4,
            )
            ctx.save_for_backward(x_ref, w_c, mask_c, pre)
            ctx.meta = (
                x.dtype,
                weight.shape,
                weight.dtype,
                bias.dtype,
                b,
                l,
                d,
                k,
                pad,
                block_l,
                block_d,
                has_mask,
                apply_silu,
                residual,
            )
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            x_ref, w_c, mask_c, pre = ctx.saved_tensors
            (
                x_dtype,
                w_shape,
                w_dtype,
                b_dtype,
                b,
                l,
                d,
                k,
                pad,
                block_l,
                block_d,
                has_mask,
                apply_silu,
                residual,
            ) = ctx.meta
            dy_c = dy.contiguous()
            dx = torch.empty((b, l, d), device=dy.device, dtype=x_dtype)
            n_slots = 64
            dw_part = torch.zeros((n_slots, k, d), device=dy.device, dtype=torch.float32)
            db_part = torch.zeros((n_slots, d), device=dy.device, dtype=torch.float32)
            grid = (b, triton.cdiv(l, block_l), triton.cdiv(d, block_d))
            _triton_dwconv1d_cl_bwd_kernel[grid](
                x_ref,
                w_c,
                mask_c,
                pre,
                dy_c,
                dx,
                dw_part,
                db_part,
                x_ref.stride(0),
                x_ref.stride(1),
                mask_c.stride(0) if has_mask else 0,
                mask_c.stride(1) if has_mask else 0,
                b,
                l,
                d,
                K=k,
                PAD=pad,
                BLOCK_L=block_l,
                BLOCK_D=block_d,
                HAS_MASK=has_mask,
                APPLY_SILU=apply_silu,
                RESIDUAL=residual,
                N_SLOTS=n_slots,
                num_warps=4,
            )
            dw = dw_part.sum(dim=0).transpose(0, 1).reshape(w_shape).to(dtype=w_dtype)
            db = db_part.sum(dim=0).to(dtype=b_dtype)
            return dx, dw, db, None, None, None, None

    # -------------------------------------------------------------------------
    # 6. Fused SwiGLU + Global Response Normalization (GRN) for ConvNeXtV2
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_swiglu_grn_p1_kernel(
        GV_PTR,
        MASK_PTR,
        M_DENOM_PTR,
        S_PTR,
        GX_PTR,
        stride_mb,
        stride_ml,
        L,
        C,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile_c = tl.program_id(1)
        offs_c = tile_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        sum_sq = tl.zeros([BLOCK_C], dtype=tl.float32)
        gv_base = GV_PTR + b * L * (2 * C)
        s_base = S_PTR + b * L * C

        for start_l in range(0, L, BLOCK_L):
            offs_l = start_l + tl.arange(0, BLOCK_L)
            mask_l = offs_l < L
            mask_lc = mask_l[:, None] & mask_c[None, :]

            row_gv = offs_l[:, None] * (2 * C) + offs_c[None, :]
            g = tl.load(gv_base + row_gv, mask=mask_lc, other=0.0).to(tl.float32)
            v = tl.load(gv_base + row_gv + C, mask=mask_lc, other=0.0).to(tl.float32)
            s = (g * tl.sigmoid(g)) * v
            s_cast = s.to(S_PTR.dtype.element_ty)
            tl.store(
                s_base + offs_l[:, None] * C + offs_c[None, :], s_cast, mask=mask_lc
            )
            s_f = s_cast.to(tl.float32)
            sq = s_f * s_f
            if HAS_MASK:
                mv = tl.load(
                    MASK_PTR + b * stride_mb + offs_l * stride_ml,
                    mask=mask_l,
                    other=0.0,
                ).to(tl.float32)
                sq = sq * mv[:, None]
            sum_sq += tl.sum(tl.where(mask_lc, sq, 0.0), axis=0)

        denom = tl.load(M_DENOM_PTR + b) if HAS_MASK else tl.full([], L, tl.float32)
        gx = tl.math.sqrt(sum_sq / denom + 1e-6)
        tl.store(GX_PTR + b * C + offs_c, gx, mask=mask_c)

    @triton.jit
    def _triton_swiglu_grn_p2_kernel(
        S_PTR,
        NX_PTR,
        GAMMA_PTR,
        BETA_PTR,
        Y_PTR,
        L,
        C,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile_l = tl.program_id(1)
        tile_c = tl.program_id(2)
        offs_l = tile_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_c = tile_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        mask_lc = mask_l[:, None] & mask_c[None, :]

        nx = tl.load(NX_PTR + b * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        gamma = tl.load(GAMMA_PTR + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        beta = tl.load(BETA_PTR + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        scale = 1.0 + gamma * nx

        off = (b * L + offs_l[:, None]) * C + offs_c[None, :]
        s = tl.load(S_PTR + off, mask=mask_lc, other=0.0).to(tl.float32)
        y = s * scale[None, :] + beta[None, :]
        tl.store(Y_PTR + off, y.to(Y_PTR.dtype.element_ty), mask=mask_lc)

    @triton.jit
    def _triton_swiglu_grn_bwd_p1_kernel(
        S_PTR,
        DY_PTR,
        DBETA_B_PTR,
        DOT_DYS_PTR,
        L,
        C,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile_c = tl.program_id(1)
        offs_c = tile_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        dbeta = tl.zeros([BLOCK_C], dtype=tl.float32)
        dot_dys = tl.zeros([BLOCK_C], dtype=tl.float32)
        base = b * L * C

        for start_l in range(0, L, BLOCK_L):
            offs_l = start_l + tl.arange(0, BLOCK_L)
            mask_l = offs_l < L
            mask_lc = mask_l[:, None] & mask_c[None, :]
            off = base + offs_l[:, None] * C + offs_c[None, :]
            s = tl.load(S_PTR + off, mask=mask_lc, other=0.0).to(tl.float32)
            dy = tl.load(DY_PTR + off, mask=mask_lc, other=0.0).to(tl.float32)
            dbeta += tl.sum(tl.where(mask_lc, dy, 0.0), axis=0)
            dot_dys += tl.sum(tl.where(mask_lc, dy * s, 0.0), axis=0)

        tl.store(DBETA_B_PTR + b * C + offs_c, dbeta, mask=mask_c)
        tl.store(DOT_DYS_PTR + b * C + offs_c, dot_dys, mask=mask_c)

    @triton.jit
    def _triton_swiglu_grn_bwd_p2_kernel(
        GV_PTR,
        S_PTR,
        DY_PTR,
        SCALE_PTR,
        COEFF_PTR,
        MASK_PTR,
        DGV_PTR,
        stride_mb,
        stride_ml,
        L,
        C,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile_l = tl.program_id(1)
        tile_c = tl.program_id(2)
        offs_l = tile_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_c = tile_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        mask_lc = mask_l[:, None] & mask_c[None, :]

        scale = tl.load(SCALE_PTR + b * C + offs_c, mask=mask_c, other=0.0)
        coeff = tl.load(COEFF_PTR + b * C + offs_c, mask=mask_c, other=0.0)

        s_off = (b * L + offs_l[:, None]) * C + offs_c[None, :]
        dy = tl.load(DY_PTR + s_off, mask=mask_lc, other=0.0).to(tl.float32)
        s = tl.load(S_PTR + s_off, mask=mask_lc, other=0.0).to(tl.float32)
        ds = dy * scale[None, :]
        if HAS_MASK:
            mv = tl.load(
                MASK_PTR + b * stride_mb + offs_l * stride_ml, mask=mask_l, other=0.0
            ).to(tl.float32)
            ds += (mv[:, None] * coeff[None, :]) * s
        else:
            ds += coeff[None, :] * s

        gv_off = (b * L + offs_l[:, None]) * (2 * C) + offs_c[None, :]
        g = tl.load(GV_PTR + gv_off, mask=mask_lc, other=0.0).to(tl.float32)
        v = tl.load(GV_PTR + gv_off + C, mask=mask_lc, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        d_v = ds * silu
        d_g = ds * v * sig * (1.0 + g * (1.0 - sig))

        tl.store(DGV_PTR + gv_off, d_g.to(DGV_PTR.dtype.element_ty), mask=mask_lc)
        tl.store(DGV_PTR + gv_off + C, d_v.to(DGV_PTR.dtype.element_ty), mask=mask_lc)

    class _TritonSwiGLUGRNFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            gate_val: torch.Tensor,
            gamma: torch.Tensor,
            beta: torch.Tensor,
            frame_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            gv_c = gate_val.contiguous()
            b, l, two_c = gv_c.shape
            c = two_c // 2
            has_mask = frame_mask is not None
            if has_mask:
                mask_c = frame_mask.to(
                    device=gv_c.device, dtype=torch.float32
                ).contiguous()
                m_denom = mask_c.sum(dim=1).clamp_min(1.0)
            else:
                mask_c = torch.empty(1, device=gv_c.device, dtype=torch.float32)
                m_denom = torch.empty(1, device=gv_c.device, dtype=torch.float32)

            s = torch.empty((b, l, c), device=gv_c.device, dtype=gv_c.dtype)
            gx = torch.empty((b, c), device=gv_c.device, dtype=torch.float32)
            block_l = 32
            block_c = min(64, triton.next_power_of_2(c))
            _triton_swiglu_grn_p1_kernel[(b, triton.cdiv(c, block_c))](
                gv_c,
                mask_c,
                m_denom,
                s,
                gx,
                mask_c.stride(0) if has_mask else 0,
                mask_c.stride(1) if has_mask else 0,
                l,
                c,
                BLOCK_L=block_l,
                BLOCK_C=block_c,
                HAS_MASK=has_mask,
                num_warps=4,
            )
            gx_denom = gx.mean(dim=-1, keepdim=True) + 1e-6
            nx = gx / gx_denom
            y = torch.empty_like(s)
            _triton_swiglu_grn_p2_kernel[
                (b, triton.cdiv(l, block_l), triton.cdiv(c, block_c))
            ](
                s,
                nx,
                gamma,
                beta,
                y,
                l,
                c,
                BLOCK_L=block_l,
                BLOCK_C=block_c,
                num_warps=4,
            )
            ctx.save_for_backward(gv_c, s, gx, nx, gx_denom, gamma, mask_c, m_denom)
            ctx.meta = (b, l, c, block_l, block_c, has_mask, beta.dtype)
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            gv_c, s, gx, nx, gx_denom, gamma, mask_c, m_denom = ctx.saved_tensors
            b, l, c, block_l, block_c, has_mask, beta_dtype = ctx.meta
            dy_c = dy.contiguous()
            dbeta_b = torch.empty((b, c), device=dy.device, dtype=torch.float32)
            dot_dys = torch.empty((b, c), device=dy.device, dtype=torch.float32)
            _triton_swiglu_grn_bwd_p1_kernel[(b, triton.cdiv(c, block_c))](
                s,
                dy_c,
                dbeta_b,
                dot_dys,
                l,
                c,
                BLOCK_L=block_l,
                BLOCK_C=block_c,
                num_warps=4,
            )
            d_beta = dbeta_b.sum(dim=0).to(dtype=beta_dtype)
            d_gamma = (dot_dys * nx).sum(dim=0).to(dtype=gamma.dtype)

            gamma_f = gamma.float().unsqueeze(0)
            d_nx = gamma_f * dot_dys
            d_gx = (d_nx - (d_nx * nx).mean(dim=-1, keepdim=True)) / gx_denom
            denom_l = m_denom.unsqueeze(-1) if has_mask else float(l)
            coeff = (d_gx / (denom_l * gx)).contiguous()
            scale = (1.0 + gamma_f * nx).contiguous()

            dgv = torch.empty_like(gv_c)
            _triton_swiglu_grn_bwd_p2_kernel[
                (b, triton.cdiv(l, block_l), triton.cdiv(c, block_c))
            ](
                gv_c,
                s,
                dy_c,
                scale,
                coeff,
                mask_c,
                dgv,
                mask_c.stride(0) if has_mask else 0,
                mask_c.stride(1) if has_mask else 0,
                l,
                c,
                BLOCK_L=block_l,
                BLOCK_C=block_c,
                HAS_MASK=has_mask,
                num_warps=4,
            )
            return dgv, d_gamma, d_beta, None

    # -------------------------------------------------------------------------
    # 7. Fused Orthogonal Discrepancy RMSNorm + Concat (+ Direct Autocast Cast)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_ortho_rmsnorm_cat_fwd_kernel(
        XS_PTR,
        YC_PTR,
        WS_PTR,
        WC_PTR,
        OUT_PTR,
        RSTD_S_PTR,
        RSTD_C_PTR,
        RAW_NORM_C_PTR,
        DOT_SC_PTR,
        D,
        EPS_NORM: tl.constexpr,
        EPS_L2: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        xs = tl.load(XS_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        yc = tl.load(YC_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        ws = tl.load(WS_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        wc = tl.load(WC_PTR + offs, mask=mask, other=0.0).to(tl.float32)

        rstd_s = tl.math.rsqrt(tl.sum(xs * xs, axis=0) * (1.0 / D) + EPS_NORM)
        rstd_c = tl.math.rsqrt(tl.sum(yc * yc, axis=0) * (1.0 / D) + EPS_NORM)
        s = (xs * rstd_s) * ws
        c = (yc * rstd_c) * wc

        raw_norm_c = tl.math.sqrt(tl.sum(c * c, axis=0))
        denom_c = tl.maximum(raw_norm_c, EPS_L2)
        c_dir = c / denom_c
        dot_sc = tl.sum(s * c_dir, axis=0)
        s_ortho = s - dot_sc * c_dir

        out_base = OUT_PTR + row * (2 * D)
        tl.store(out_base + offs, s_ortho.to(OUT_PTR.dtype.element_ty), mask=mask)
        tl.store(out_base + D + offs, c.to(OUT_PTR.dtype.element_ty), mask=mask)
        tl.store(RSTD_S_PTR + row, rstd_s)
        tl.store(RSTD_C_PTR + row, rstd_c)
        tl.store(RAW_NORM_C_PTR + row, raw_norm_c)
        tl.store(DOT_SC_PTR + row, dot_sc)

    @triton.jit
    def _triton_ortho_rmsnorm_cat_bwd_kernel(
        XS_PTR,
        YC_PTR,
        WS_PTR,
        WC_PTR,
        RSTD_S_PTR,
        RSTD_C_PTR,
        RAW_NORM_C_PTR,
        DOT_SC_PTR,
        DOUT_PTR,
        DXS_PTR,
        DYC_PTR,
        DWS_PART_PTR,
        DWC_PART_PTR,
        N,
        D,
        EPS_L2: tl.constexpr,
        NUM_PROGS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        ws = tl.load(WS_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        wc = tl.load(WC_PTR + offs, mask=mask, other=0.0).to(tl.float32)
        dws_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dwc_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for row in range(pid, N, NUM_PROGS):
            xs = tl.load(XS_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            yc = tl.load(YC_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd_s = tl.load(RSTD_S_PTR + row)
            rstd_c = tl.load(RSTD_C_PTR + row)
            raw_norm_c = tl.load(RAW_NORM_C_PTR + row)
            dot_sc = tl.load(DOT_SC_PTR + row)

            s_hat = xs * rstd_s
            c_hat = yc * rstd_c
            s = s_hat * ws
            c = c_hat * wc

            denom_c = tl.maximum(raw_norm_c, EPS_L2)
            inv_denom = 1.0 / denom_c
            c_dir = c * inv_denom

            do_base = DOUT_PTR + row * (2 * D)
            d_so = tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
            d_c_cat = tl.load(do_base + D + offs, mask=mask, other=0.0).to(tl.float32)

            alpha = tl.sum(d_so * c_dir, axis=0)
            d_s = d_so - alpha * c_dir
            d_c_dir = -(dot_sc * d_so + alpha * s)

            # Backward through F.normalize(c, eps=EPS_L2)
            dot_dc = tl.sum(d_c_dir * c_dir, axis=0)
            d_c_from_dir = tl.where(
                raw_norm_c > EPS_L2,
                (d_c_dir - dot_dc * c_dir) * inv_denom,
                d_c_dir * inv_denom,
            )
            d_c = d_c_cat + d_c_from_dir

            # RMSNorm backwards
            dws_acc += d_s * s_hat
            dwc_acc += d_c * c_hat

            ds_w = d_s * ws
            dot_s = tl.sum(ds_w * s_hat, axis=0) * (1.0 / D)
            dxs = (ds_w - s_hat * dot_s) * rstd_s

            dc_w = d_c * wc
            dot_c = tl.sum(dc_w * c_hat, axis=0) * (1.0 / D)
            dyc = (dc_w - c_hat * dot_c) * rstd_c

            tl.store(DXS_PTR + row * D + offs, dxs.to(DXS_PTR.dtype.element_ty), mask=mask)
            tl.store(DYC_PTR + row * D + offs, dyc.to(DYC_PTR.dtype.element_ty), mask=mask)

        tl.store(DWS_PART_PTR + pid * D + offs, dws_acc, mask=mask)
        tl.store(DWC_PART_PTR + pid * D + offs, dwc_acc, mask=mask)

    class _TritonOrthoRMSNormCatFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x_skip: torch.Tensor,
            y_coarse: torch.Tensor,
            w_skip: torch.Tensor,
            w_coarse: torch.Tensor,
            eps_norm: float,
            out_dtype: torch.dtype,
        ) -> torch.Tensor:
            xs_c = x_skip.contiguous()
            yc_c = y_coarse.contiguous()
            d = xs_c.shape[-1]
            n = xs_c.numel() // d
            out = torch.empty((*xs_c.shape[:-1], 2 * d), device=xs_c.device, dtype=out_dtype)
            rstd_s = torch.empty((n,), device=xs_c.device, dtype=torch.float32)
            rstd_c = torch.empty((n,), device=xs_c.device, dtype=torch.float32)
            raw_norm_c = torch.empty((n,), device=xs_c.device, dtype=torch.float32)
            dot_sc = torch.empty((n,), device=xs_c.device, dtype=torch.float32)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 256 else 4
            _triton_ortho_rmsnorm_cat_fwd_kernel[(n,)](
                xs_c,
                yc_c,
                w_skip,
                w_coarse,
                out,
                rstd_s,
                rstd_c,
                raw_norm_c,
                dot_sc,
                d,
                EPS_NORM=eps_norm,
                EPS_L2=1e-6,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(
                xs_c, yc_c, w_skip, w_coarse, rstd_s, rstd_c, raw_norm_c, dot_sc
            )
            ctx.meta = (xs_c.shape, xs_c.dtype, yc_c.dtype, n, d, block_d)
            return out

        @staticmethod
        def backward(ctx, d_out: torch.Tensor):
            xs_c, yc_c, w_skip, w_coarse, rstd_s, rstd_c, raw_norm_c, dot_sc = (
                ctx.saved_tensors
            )
            shape, xs_dtype, yc_dtype, n, d, block_d = ctx.meta
            d_out_c = d_out.contiguous()
            dxs = torch.empty(shape, device=d_out.device, dtype=xs_dtype)
            dyc = torch.empty(shape, device=d_out.device, dtype=yc_dtype)
            num_progs = min(n, 512)
            dws_part = torch.empty((num_progs, d), device=d_out.device, dtype=torch.float32)
            dwc_part = torch.empty((num_progs, d), device=d_out.device, dtype=torch.float32)
            _triton_ortho_rmsnorm_cat_bwd_kernel[(num_progs,)](
                xs_c,
                yc_c,
                w_skip,
                w_coarse,
                rstd_s,
                rstd_c,
                raw_norm_c,
                dot_sc,
                d_out_c,
                dxs,
                dyc,
                dws_part,
                dwc_part,
                n,
                d,
                EPS_L2=1e-6,
                NUM_PROGS=num_progs,
                BLOCK_D=block_d,
                num_warps=4,
            )
            dws = dws_part.sum(dim=0).to(dtype=w_skip.dtype)
            dwc = dwc_part.sum(dim=0).to(dtype=w_coarse.dtype)
            return dxs, dyc, dws, dwc, None, None

    # -------------------------------------------------------------------------
    # 8. Fused BandSplit Kernels (Chunk Norm + Permute + Frame Power,
    #    BandInputGroup Spatial Cues & Features, Bias+SiLU, Cue FiLM Gate)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_chunk_peak_kernel(
        RI_PTR,
        MASK_PTR,
        PEAK_PART_PTR,
        B,
        F_BINS,
        T_FRAMES,
        NUM_TILES_PER_B,
        HAS_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        total = 2 * F_BINS * T_FRAMES * 2
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        m = offs < total
        vals = tl.abs(tl.load(RI_PTR + b * total + offs, mask=m, other=0.0).to(tl.float32))
        if HAS_MASK:
            t_idx = (offs // 2) % T_FRAMES
            mv = tl.load(MASK_PTR + b * T_FRAMES + t_idx, mask=m, other=0.0).to(tl.float32)
            vals = vals * mv
        p = tl.max(vals, axis=0)
        tl.store(PEAK_PART_PTR + b * NUM_TILES_PER_B + tile, p)

    @triton.jit
    def _triton_chunk_rms_kernel(
        RI_PTR,
        MASK_PTR,
        PEAK_PTR,
        SUM_SQ_PTR,
        B,
        F_BINS,
        T_FRAMES,
        HAS_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        total = 2 * F_BINS * T_FRAMES * 2
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        m = offs < total
        peak = tl.load(PEAK_PTR + b)
        safe_peak = tl.maximum(peak, 1e-38)
        ri = tl.load(RI_PTR + b * total + offs, mask=m, other=0.0).to(tl.float32)
        scaled = tl.where(peak > 0.0, ri / safe_peak, 0.0)
        sq = scaled * scaled
        if HAS_MASK:
            t_idx = (offs // 2) % T_FRAMES
            mv = tl.load(MASK_PTR + b * T_FRAMES + t_idx, mask=m, other=0.0).to(tl.float32)
            sq = sq * mv
        s = tl.sum(tl.where(m, sq, 0.0).to(tl.float64), axis=0)
        tl.atomic_add(SUM_SQ_PTR + b, s)

    @triton.jit
    def _triton_chunk_norm_permute_kernel(
        RI_PTR,
        PEAK_PTR,
        REL_RMS_PTR,
        OUT_PTR,
        FRAME_POW_PTR,
        B,
        F_BINS,
        T_FRAMES,
        BLOCK_F: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        # Input:  [B, 2, F, T, 2]
        # Output: [B, T, F, 2, 2] + frame_power [B, T] (fp64 accumulated)
        b = tl.program_id(0)
        pid_f = tl.program_id(1)
        pid_t = tl.program_id(2)

        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_f = offs_f < F_BINS
        mask_t = offs_t < T_FRAMES
        mask_ft = mask_f[:, None] & mask_t[None, :]

        peak = tl.load(PEAK_PTR + b)
        rel_rms = tl.load(REL_RMS_PTR + b)
        safe_peak = tl.maximum(peak, 1e-38)
        safe_rms = tl.maximum(rel_rms, 1e-30)
        valid_scale = (peak > 0.0) & (rel_rms > 0.0)

        in_base = RI_PTR + b * (2 * F_BINS * T_FRAMES * 2)
        ch_stride = F_BINS * T_FRAMES * 2
        ft_in = (offs_f[:, None] * T_FRAMES + offs_t[None, :]) * 2

        lr = tl.load(in_base + ft_in, mask=mask_ft, other=0.0).to(tl.float32)
        li = tl.load(in_base + ft_in + 1, mask=mask_ft, other=0.0).to(tl.float32)
        rr = tl.load(in_base + ch_stride + ft_in, mask=mask_ft, other=0.0).to(tl.float32)
        ri = tl.load(in_base + ch_stride + ft_in + 1, mask=mask_ft, other=0.0).to(tl.float32)

        # Exact two-step LAPACK scaling (never multiplies peak * rel_rms in fp32)
        lr = tl.where(valid_scale, (lr / safe_peak) / safe_rms, 0.0)
        li = tl.where(valid_scale, (li / safe_peak) / safe_rms, 0.0)
        rr = tl.where(valid_scale, (rr / safe_peak) / safe_rms, 0.0)
        ri = tl.where(valid_scale, (ri / safe_peak) / safe_rms, 0.0)

        # Store transposed [B, T, F, 2, 2]
        out_base = OUT_PTR + b * (T_FRAMES * F_BINS * 4)
        tf_out = (offs_t[:, None] * F_BINS + offs_f[None, :]) * 4
        mask_tf = mask_t[:, None] & mask_f[None, :]
        tl.store(out_base + tf_out + 0, tl.trans(lr), mask=mask_tf)
        tl.store(out_base + tf_out + 1, tl.trans(li), mask=mask_tf)
        tl.store(out_base + tf_out + 2, tl.trans(rr), mask=mask_tf)
        tl.store(out_base + tf_out + 3, tl.trans(ri), mask=mask_tf)

        # Accumulate per-frame sum of squares across F in fp64
        sq_f = lr * lr + li * li + rr * rr + ri * ri
        frame_sq = tl.sum(tl.where(mask_ft, sq_f, 0.0).to(tl.float64), axis=0)
        tl.atomic_add(FRAME_POW_PTR + b * T_FRAMES + offs_t, frame_sq, mask=mask_t)

    def _triton_chunk_norm_and_frame_power(
        real_imag: torch.Tensor,
        frame_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ri_c = real_imag.float().contiguous()
        b, _c, f_bins, t_frames, _ri = ri_c.shape
        total = 2 * f_bins * t_frames * 2
        block = 1024
        num_tiles = triton.cdiv(total, block)
        has_mask = frame_mask is not None
        mask_c = (
            frame_mask.to(device=ri_c.device, dtype=torch.float32).contiguous()
            if has_mask
            else torch.empty(1, device=ri_c.device, dtype=torch.float32)
        )
        peak_part = torch.empty((b, num_tiles), device=ri_c.device, dtype=torch.float32)
        _triton_chunk_peak_kernel[(b, num_tiles)](
            ri_c,
            mask_c,
            peak_part,
            b,
            f_bins,
            t_frames,
            num_tiles,
            HAS_MASK=has_mask,
            BLOCK=block,
            num_warps=4,
        )
        peak = peak_part.amax(dim=1)
        sum_sq = torch.zeros((b,), device=ri_c.device, dtype=torch.float64)
        _triton_chunk_rms_kernel[(b, num_tiles)](
            ri_c,
            mask_c,
            peak,
            sum_sq,
            b,
            f_bins,
            t_frames,
            HAS_MASK=has_mask,
            BLOCK=block,
            num_warps=4,
        )
        if has_mask:
            denom = (mask_c.sum(dim=1).double() * float(f_bins * 4)).clamp_min(1.0)
        else:
            denom = float(t_frames * f_bins * 4)
        rel_rms = (sum_sq / denom).sqrt().float()

        out = torch.empty((b, t_frames, f_bins, 2, 2), device=ri_c.device, dtype=torch.float32)
        frame_sq = torch.zeros((b, t_frames), device=ri_c.device, dtype=torch.float64)
        block_f, block_t = 32, 32
        _triton_chunk_norm_permute_kernel[
            (b, triton.cdiv(f_bins, block_f), triton.cdiv(t_frames, block_t))
        ](
            ri_c,
            peak,
            rel_rms,
            out,
            frame_sq,
            b,
            f_bins,
            t_frames,
            BLOCK_F=block_f,
            BLOCK_T=block_t,
            num_warps=4,
        )
        frame_power = (frame_sq / float(f_bins * 4)).float().unsqueeze(-1)
        return out, frame_power

    @triton.jit
    def _triton_band_input_fwd_kernel(
        RI_PTR,
        FIDX_PTR,
        BMASK_PTR,
        INVB_PTR,
        GAMMA_PTR,
        FEAT_NBT_PTR,
        MSQ_PTR,
        SPATIAL_PTR,
        INVRMS_PTR,
        BT,
        F_BINS,
        N_G,
        W: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        bt = tl.program_id(0)
        n = tl.program_id(1)
        offs_w = tl.arange(0, BLOCK_W)
        mask_w = offs_w < W

        f_idx = tl.load(FIDX_PTR + n * W + offs_w, mask=mask_w, other=0)
        bm = tl.load(BMASK_PTR + n * W + offs_w, mask=mask_w, other=0.0).to(tl.float32)
        inv_b = tl.load(INVB_PTR + n).to(tl.float32)

        ri_off = (bt * F_BINS + f_idx) * 4
        lr = tl.load(RI_PTR + ri_off + 0, mask=mask_w, other=0.0).to(tl.float32) * bm
        li = tl.load(RI_PTR + ri_off + 1, mask=mask_w, other=0.0).to(tl.float32) * bm
        rr = tl.load(RI_PTR + ri_off + 2, mask=mask_w, other=0.0).to(tl.float32) * bm
        ri = tl.load(RI_PTR + ri_off + 3, mask=mask_w, other=0.0).to(tl.float32) * bm

        left_pow = tl.sum(lr * lr + li * li, axis=0)
        right_pow = tl.sum(rr * rr + ri * ri, axis=0)
        cross_r = tl.sum(lr * rr + li * ri, axis=0)
        cross_i = tl.sum(li * rr - lr * ri, axis=0)

        total_pow = left_pow + right_pow
        mid_pow = (0.25 * inv_b) * tl.maximum(total_pow + 2.0 * cross_r, 0.0)
        side_pow = (0.25 * inv_b) * tl.maximum(total_pow - 2.0 * cross_r, 0.0)
        ms_log_ratio = tl.minimum(
            tl.maximum(0.5 * tl.math.log((mid_pow + 1e-14) / (side_pow + 1e-14)), -14.0),
            14.0,
        )
        coh_denom = (
            tl.math.sqrt(tl.maximum(left_pow, 0.0))
            * tl.math.sqrt(tl.maximum(right_pow, 0.0))
            + 1e-14
        )
        coh_real = tl.minimum(tl.maximum(cross_r / coh_denom, -1.0), 1.0)
        coh_imag = tl.minimum(tl.maximum(cross_i / coh_denom, -1.0), 1.0)

        mean_sq = (0.25 * inv_b) * total_pow
        inv_rms = tl.math.rsqrt(mean_sq + 1e-14)

        tl.store(MSQ_PTR + bt * N_G + n, mean_sq)
        tl.store(INVRMS_PTR + bt * N_G + n, inv_rms)
        sp_base = (bt * N_G + n) * 3
        tl.store(SPATIAL_PTR + sp_base + 0, ms_log_ratio)
        tl.store(SPATIAL_PTR + sp_base + 1, coh_real)
        tl.store(SPATIAL_PTR + sp_base + 2, coh_imag)

        fw = W * 4
        g_base = GAMMA_PTR + n * fw
        f_base = FEAT_NBT_PTR + (n * BT + bt) * fw
        g0 = tl.load(g_base + offs_w * 4 + 0, mask=mask_w, other=0.0).to(tl.float32)
        g1 = tl.load(g_base + offs_w * 4 + 1, mask=mask_w, other=0.0).to(tl.float32)
        g2 = tl.load(g_base + offs_w * 4 + 2, mask=mask_w, other=0.0).to(tl.float32)
        g3 = tl.load(g_base + offs_w * 4 + 3, mask=mask_w, other=0.0).to(tl.float32)

        tl.store(f_base + offs_w * 4 + 0, lr * inv_rms * g0, mask=mask_w)
        tl.store(f_base + offs_w * 4 + 1, li * inv_rms * g1, mask=mask_w)
        tl.store(f_base + offs_w * 4 + 2, rr * inv_rms * g2, mask=mask_w)
        tl.store(f_base + offs_w * 4 + 3, ri * inv_rms * g3, mask=mask_w)

    @triton.jit
    def _triton_band_input_bwd_gamma_kernel(
        RI_PTR,
        FIDX_PTR,
        BMASK_PTR,
        INVRMS_PTR,
        DFEAT_NBT_PTR,
        DGAMMA_PTR,
        BT,
        F_BINS,
        N_G,
        W: tl.constexpr,
        BLOCK_BT: tl.constexpr,
    ):
        n = tl.program_id(0)
        w = tl.program_id(1)
        f_idx = tl.load(FIDX_PTR + n * W + w)
        bm = tl.load(BMASK_PTR + n * W + w).to(tl.float32)
        fw = W * 4

        acc0 = tl.zeros([], dtype=tl.float32)
        acc1 = tl.zeros([], dtype=tl.float32)
        acc2 = tl.zeros([], dtype=tl.float32)
        acc3 = tl.zeros([], dtype=tl.float32)

        if bm != 0.0:
            df_base = DFEAT_NBT_PTR + n * BT * fw + w * 4
            for start_bt in range(0, BT, BLOCK_BT):
                offs_bt = start_bt + tl.arange(0, BLOCK_BT)
                m = offs_bt < BT
                inv_rms = tl.load(INVRMS_PTR + offs_bt * N_G + n, mask=m, other=0.0)
                scale = bm * inv_rms
                ri_off = (offs_bt * F_BINS + f_idx) * 4
                df_off = offs_bt * fw

                lr = tl.load(RI_PTR + ri_off + 0, mask=m, other=0.0).to(tl.float32)
                li = tl.load(RI_PTR + ri_off + 1, mask=m, other=0.0).to(tl.float32)
                rr = tl.load(RI_PTR + ri_off + 2, mask=m, other=0.0).to(tl.float32)
                ri = tl.load(RI_PTR + ri_off + 3, mask=m, other=0.0).to(tl.float32)

                df0 = tl.load(df_base + df_off + 0, mask=m, other=0.0).to(tl.float32)
                df1 = tl.load(df_base + df_off + 1, mask=m, other=0.0).to(tl.float32)
                df2 = tl.load(df_base + df_off + 2, mask=m, other=0.0).to(tl.float32)
                df3 = tl.load(df_base + df_off + 3, mask=m, other=0.0).to(tl.float32)

                acc0 += tl.sum(df0 * lr * scale, axis=0)
                acc1 += tl.sum(df1 * li * scale, axis=0)
                acc2 += tl.sum(df2 * rr * scale, axis=0)
                acc3 += tl.sum(df3 * ri * scale, axis=0)

        dg_base = DGAMMA_PTR + n * fw + w * 4
        tl.store(dg_base + 0, acc0)
        tl.store(dg_base + 1, acc1)
        tl.store(dg_base + 2, acc2)
        tl.store(dg_base + 3, acc3)

    class _TritonBandInputFeaturesFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            real_imag: torch.Tensor,
            freq_indices: torch.Tensor,
            bin_mask: torch.Tensor,
            inv_bins: torch.Tensor,
            gamma: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ri_c = real_imag.float().contiguous()
            b, t, f_bins = ri_c.shape[0], ri_c.shape[1], ri_c.shape[2]
            bt = b * t
            n_g, w = freq_indices.shape
            fw = w * 4
            feat_nbt = torch.empty((n_g, bt, fw), device=ri_c.device, dtype=torch.float32)
            msq = torch.empty((b, t, n_g), device=ri_c.device, dtype=torch.float32)
            spatial = torch.empty((b, t, n_g, 3), device=ri_c.device, dtype=torch.float32)
            inv_rms = torch.empty((bt, n_g), device=ri_c.device, dtype=torch.float32)
            block_w = triton.next_power_of_2(w)
            _triton_band_input_fwd_kernel[(bt, n_g)](
                ri_c,
                freq_indices,
                bin_mask,
                inv_bins,
                gamma.float(),
                feat_nbt,
                msq,
                spatial,
                inv_rms,
                bt,
                f_bins,
                n_g,
                W=w,
                BLOCK_W=block_w,
                num_warps=2 if block_w <= 64 else 4,
            )
            ctx.save_for_backward(ri_c, freq_indices, bin_mask, inv_rms)
            ctx.meta = (bt, f_bins, n_g, w, gamma.dtype)
            return feat_nbt, msq, spatial

        @staticmethod
        def backward(ctx, d_feat_nbt, _d_msq, _d_spatial):
            ri_c, freq_indices, bin_mask, inv_rms = ctx.saved_tensors
            bt, f_bins, n_g, w, gamma_dtype = ctx.meta
            df_c = d_feat_nbt.float().contiguous()
            d_gamma = torch.empty((n_g, w * 4), device=df_c.device, dtype=torch.float32)
            _triton_band_input_bwd_gamma_kernel[(n_g, w)](
                ri_c,
                freq_indices,
                bin_mask,
                inv_rms,
                df_c,
                d_gamma,
                bt,
                f_bins,
                n_g,
                W=w,
                BLOCK_BT=64,
                num_warps=2,
            )
            return None, None, None, None, d_gamma.to(dtype=gamma_dtype)

    @triton.jit
    def _triton_nbt_bias_act_fwd_kernel(
        X_NBT_PTR,
        BIAS_PTR,
        Y_BTN_PTR,
        BT,
        N_G,
        D,
        APPLY_SILU: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0)
        n = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_NBT_PTR + (n * BT + bt) * D + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(BIAS_PTR + n * D + offs, mask=mask, other=0.0).to(tl.float32)
        v = x + b
        if APPLY_SILU:
            v = v * tl.sigmoid(v)
        tl.store(Y_BTN_PTR + (bt * N_G + n) * D + offs, v.to(Y_BTN_PTR.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_nbt_bias_act_bwd_kernel(
        X_NBT_PTR,
        BIAS_PTR,
        DY_BTN_PTR,
        DX_NBT_PTR,
        DB_PTR,
        BT,
        N_G,
        D,
        APPLY_SILU: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0)
        tile_d = tl.program_id(1)
        offs_d = tile_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        b_val = tl.load(BIAS_PTR + n * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        db_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for start_bt in range(0, BT, BLOCK_BT):
            offs_bt = start_bt + tl.arange(0, BLOCK_BT)
            mask_bt = offs_bt < BT
            mask_bd = mask_bt[:, None] & mask_d[None, :]
            dy = tl.load(
                DY_BTN_PTR + (offs_bt[:, None] * N_G + n) * D + offs_d[None, :],
                mask=mask_bd,
                other=0.0,
            ).to(tl.float32)
            if APPLY_SILU:
                x = tl.load(
                    X_NBT_PTR + (n * BT + offs_bt[:, None]) * D + offs_d[None, :],
                    mask=mask_bd,
                    other=0.0,
                ).to(tl.float32)
                v = x + b_val[None, :]
                sig = tl.sigmoid(v)
                dx = dy * sig * (1.0 + v * (1.0 - sig))
            else:
                dx = dy
            db_acc += tl.sum(tl.where(mask_bd, dx, 0.0), axis=0)
            tl.store(
                DX_NBT_PTR + (n * BT + offs_bt[:, None]) * D + offs_d[None, :],
                dx.to(DX_NBT_PTR.dtype.element_ty),
                mask=mask_bd,
            )

        tl.store(DB_PTR + n * D + offs_d, db_acc.to(DB_PTR.dtype.element_ty), mask=mask_d)

    class _TritonNBTBiasActFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x_nbt: torch.Tensor,
            bias: torch.Tensor,
            b: int,
            t: int,
            apply_silu: bool,
        ) -> torch.Tensor:
            x_c = x_nbt.contiguous()
            bias_c = bias.contiguous()
            n_g, bt, d = x_c.shape
            y = torch.empty((b, t, n_g, d), device=x_c.device, dtype=x_c.dtype)
            block_d = triton.next_power_of_2(d)
            _triton_nbt_bias_act_fwd_kernel[(bt, n_g)](
                x_c,
                bias_c,
                y,
                bt,
                n_g,
                d,
                APPLY_SILU=apply_silu,
                BLOCK_D=block_d,
                num_warps=2 if block_d <= 256 else 4,
            )
            ctx.save_for_backward(x_c if apply_silu else torch.empty(1, device=x_c.device), bias_c)
            ctx.meta = (n_g, bt, d, apply_silu, x_c.dtype, bias.dtype)
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            x_c, bias_c = ctx.saved_tensors
            n_g, bt, d, apply_silu, x_dtype, b_dtype = ctx.meta
            dy_c = dy.contiguous()
            dx_nbt = torch.empty((n_g, bt, d), device=dy.device, dtype=x_dtype)
            db = torch.empty((n_g, d), device=dy.device, dtype=b_dtype)
            block_d = min(64, triton.next_power_of_2(d))
            _triton_nbt_bias_act_bwd_kernel[(n_g, triton.cdiv(d, block_d))](
                x_c,
                bias_c,
                dy_c,
                dx_nbt,
                db,
                bt,
                n_g,
                d,
                APPLY_SILU=apply_silu,
                BLOCK_BT=32,
                BLOCK_D=block_d,
                num_warps=4,
            )
            return dx_nbt, db, None, None, None

    @triton.jit
    def _triton_cue_film_fwd_kernel(
        OUT_PTR,
        CUE_PTR,
        META_PTR,
        Y_PTR,
        N_BANDS,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        n = row % N_BANDS
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        o = tl.load(OUT_PTR + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        c_base = CUE_PTR + row * (2 * D)
        sc = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(c_base + D + offs, mask=mask, other=0.0).to(tl.float32)
        mt = tl.load(META_PTR + n * D + offs, mask=mask, other=0.0).to(tl.float32)
        y = o * tl.sigmoid(sc) + sh + mt
        tl.store(Y_PTR + row * D + offs, y, mask=mask)

    @triton.jit
    def _triton_cue_film_bwd_kernel(
        OUT_PTR,
        CUE_PTR,
        DY_PTR,
        DOUT_PTR,
        DCUE_PTR,
        DMETA_PTR,
        BT,
        N_BANDS,
        D,
        BLOCK_BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0)
        tile_d = tl.program_id(1)
        offs_d = tile_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        dmeta_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for start_bt in range(0, BT, BLOCK_BT):
            offs_bt = start_bt + tl.arange(0, BLOCK_BT)
            mask_bt = offs_bt < BT
            mask_bd = mask_bt[:, None] & mask_d[None, :]
            rows = offs_bt * N_BANDS + n

            o = tl.load(OUT_PTR + rows[:, None] * D + offs_d[None, :], mask=mask_bd, other=0.0).to(tl.float32)
            dy = tl.load(DY_PTR + rows[:, None] * D + offs_d[None, :], mask=mask_bd, other=0.0).to(tl.float32)
            sc = tl.load(CUE_PTR + rows[:, None] * (2 * D) + offs_d[None, :], mask=mask_bd, other=0.0).to(tl.float32)
            sig = tl.sigmoid(sc)
            do = dy * sig
            dsc = dy * o * sig * (1.0 - sig)
            dmeta_acc += tl.sum(tl.where(mask_bd, dy, 0.0), axis=0)

            tl.store(DOUT_PTR + rows[:, None] * D + offs_d[None, :], do, mask=mask_bd)
            tl.store(DCUE_PTR + rows[:, None] * (2 * D) + offs_d[None, :], dsc, mask=mask_bd)
            tl.store(DCUE_PTR + rows[:, None] * (2 * D) + D + offs_d[None, :], dy, mask=mask_bd)

        tl.store(DMETA_PTR + n * D + offs_d, dmeta_acc, mask=mask_d)

    class _TritonCueFiLMFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            output: torch.Tensor,
            cue_proj: torch.Tensor,
            metadata_tokens: torch.Tensor,
        ) -> torch.Tensor:
            out_c = output.float().contiguous()
            cue_c = cue_proj.float().contiguous()
            meta_c = metadata_tokens.float().contiguous()
            b, t, n_bands, d = out_c.shape
            y = torch.empty_like(out_c)
            block_d = triton.next_power_of_2(d)
            _triton_cue_film_fwd_kernel[(b * t * n_bands,)](
                out_c,
                cue_c,
                meta_c,
                y,
                n_bands,
                d,
                BLOCK_D=block_d,
                num_warps=2 if block_d <= 256 else 4,
            )
            ctx.save_for_backward(out_c, cue_c)
            ctx.meta = (b, t, n_bands, d, metadata_tokens.shape)
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            out_c, cue_c = ctx.saved_tensors
            b, t, n_bands, d, meta_shape = ctx.meta
            dy_c = dy.float().contiguous()
            d_out = torch.empty_like(out_c)
            d_cue = torch.empty_like(cue_c)
            d_meta = torch.empty((n_bands, d), device=dy.device, dtype=torch.float32)
            block_d = min(64, triton.next_power_of_2(d))
            _triton_cue_film_bwd_kernel[(n_bands, triton.cdiv(d, block_d))](
                out_c,
                cue_c,
                dy_c,
                d_out,
                d_cue,
                d_meta,
                b * t,
                n_bands,
                d,
                BLOCK_BT=32,
                BLOCK_D=block_d,
                num_warps=4,
            )
            return d_out, d_cue, d_meta.reshape(meta_shape)

    # -------------------------------------------------------------------------
    # 9. Fused MaskHead & BandMaskGroup Kernels (Residual+SiLU, Overlap-Add
    #    Bias+Weight+Scatter, Fused 5-tap Seam DW+SiLU+PW+Residual+Permute)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_residual_silu_fwd_kernel(
        H_PTR,
        X_PTR,
        Y_PTR,
        N_ELEM,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_ELEM
        h = tl.load(H_PTR + offs, mask=m, other=0.0).to(tl.float32)
        x = tl.load(X_PTR + offs, mask=m, other=0.0).to(tl.float32)
        y = h + x * tl.sigmoid(x)
        tl.store(Y_PTR + offs, y.to(Y_PTR.dtype.element_ty), mask=m)

    @triton.jit
    def _triton_residual_silu_bwd_kernel(
        X_PTR,
        DY_PTR,
        DX_PTR,
        N_ELEM,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_ELEM
        x = tl.load(X_PTR + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(DY_PTR + offs, mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(x)
        dx = dy * sig * (1.0 + x * (1.0 - sig))
        tl.store(DX_PTR + offs, dx.to(DX_PTR.dtype.element_ty), mask=m)

    class _TritonResidualSiLUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            h_c = h.contiguous()
            x_c = x.contiguous()
            y = torch.empty_like(h_c)
            n = h_c.numel()
            block = 1024
            _triton_residual_silu_fwd_kernel[(triton.cdiv(n, block),)](
                h_c, x_c, y, n, BLOCK=block, num_warps=4
            )
            ctx.save_for_backward(x_c)
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            (x_c,) = ctx.saved_tensors
            dy_c = dy.contiguous()
            dx = torch.empty_like(x_c)
            n = x_c.numel()
            block = 1024
            _triton_residual_silu_bwd_kernel[(triton.cdiv(n, block),)](
                x_c, dy_c, dx, n, BLOCK=block, num_warps=4
            )
            return dy_c, dx

    @triton.jit
    def _triton_mask_scatter_fwd_kernel(
        RAW_NBT_PTR,
        BIAS_PTR,
        FIDX_PTR,
        BWEIGHT_PTR,
        OUT_PTR,
        T_FRAMES,
        F_BINS,
        N_G,
        W: tl.constexpr,
        TOTAL_C: tl.constexpr,
    ):
        # RAW_NBT: [N_G, B*T, W * TOTAL_C * 2], OUT: [B, TOTAL_C, T, F, 2]
        bt = tl.program_id(0)
        n = tl.program_id(1)
        b = bt // T_FRAMES
        t = bt % T_FRAMES
        q_dim = W * TOTAL_C * 2
        raw_base = RAW_NBT_PTR + (n * tl.num_programs(0) + bt) * q_dim
        bias_base = BIAS_PTR + n * q_dim
        out_bt_base = OUT_PTR + b * (TOTAL_C * T_FRAMES * F_BINS * 2) + t * (F_BINS * 2)
        c_stride = T_FRAMES * F_BINS * 2

        offs_c = tl.arange(0, 16)
        mask_c = offs_c < (TOTAL_C * 2)
        ch_idx = offs_c // 2
        ri_idx = offs_c % 2

        for w in range(0, W):
            bw = tl.load(BWEIGHT_PTR + n * W + w).to(tl.float32)
            if bw != 0.0:
                f_idx = tl.load(FIDX_PTR + n * W + w)
                q_off = w * (TOTAL_C * 2) + offs_c
                rv = tl.load(raw_base + q_off, mask=mask_c, other=0.0).to(tl.float32)
                bv = tl.load(bias_base + q_off, mask=mask_c, other=0.0).to(tl.float32)
                val = (rv + bv) * bw
                out_ptrs = out_bt_base + ch_idx * c_stride + f_idx * 2 + ri_idx
                tl.atomic_add(out_ptrs, val, mask=mask_c)

    @triton.jit
    def _triton_mask_gather_bwd_kernel(
        DOUT_PTR,
        FIDX_PTR,
        BWEIGHT_PTR,
        DRAW_NBT_PTR,
        DBIAS_PTR,
        BT,
        T_FRAMES,
        F_BINS,
        N_G,
        W: tl.constexpr,
        TOTAL_C: tl.constexpr,
        BLOCK_BT: tl.constexpr,
    ):
        # One CTA per (n, w) loops over BT -> ZERO atomics for d_bias!
        n = tl.program_id(0)
        w = tl.program_id(1)
        bw = tl.load(BWEIGHT_PTR + n * W + w).to(tl.float32)
        f_idx = tl.load(FIDX_PTR + n * W + w)
        q_dim = W * TOTAL_C * 2
        c2 = TOTAL_C * 2
        c_stride = T_FRAMES * F_BINS * 2
        b_stride = TOTAL_C * c_stride

        offs_c = tl.arange(0, 16)
        mask_c = offs_c < c2
        ch_idx = offs_c // 2
        ri_idx = offs_c % 2
        db_acc = tl.zeros([16], dtype=tl.float32)

        for start_bt in range(0, BT, BLOCK_BT):
            offs_bt = start_bt + tl.arange(0, BLOCK_BT)
            mask_bt = offs_bt < BT
            mask_bc = mask_bt[:, None] & mask_c[None, :]
            if bw != 0.0:
                b_i = offs_bt // T_FRAMES
                t_i = offs_bt % T_FRAMES
                do_ptrs = (
                    DOUT_PTR
                    + b_i[:, None] * b_stride
                    + ch_idx[None, :] * c_stride
                    + t_i[:, None] * (F_BINS * 2)
                    + f_idx * 2
                    + ri_idx[None, :]
                )
                val = tl.load(do_ptrs, mask=mask_bc, other=0.0).to(tl.float32) * bw
            else:
                val = tl.zeros([BLOCK_BT, 16], dtype=tl.float32)
            db_acc += tl.sum(tl.where(mask_bc, val, 0.0), axis=0)
            dr_ptrs = (
                DRAW_NBT_PTR
                + (n * BT + offs_bt[:, None]) * q_dim
                + w * c2
                + offs_c[None, :]
            )
            tl.store(dr_ptrs, val, mask=mask_bc)

        tl.store(DBIAS_PTR + n * q_dim + w * c2 + offs_c, db_acc, mask=mask_c)

    class _TritonMaskOverlapAddFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            b: int,
            t: int,
            f_bins: int,
            total_c: int,
            freq_indices_list: tuple[torch.Tensor, ...],
            bin_weights_list: tuple[torch.Tensor, ...],
            *raw_and_biases: torch.Tensor,
        ) -> torch.Tensor:
            num_groups = len(freq_indices_list)
            output = torch.zeros(
                (b, total_c, t, f_bins, 2),
                device=raw_and_biases[0].device,
                dtype=torch.float32,
            )
            bt = b * t
            for g in range(num_groups):
                raw_nbt = raw_and_biases[2 * g].float().contiguous()
                bias = raw_and_biases[2 * g + 1].float().contiguous()
                fidx = freq_indices_list[g]
                bw = bin_weights_list[g]
                n_g, w = fidx.shape
                _triton_mask_scatter_fwd_kernel[(bt, n_g)](
                    raw_nbt,
                    bias,
                    fidx,
                    bw,
                    output,
                    t,
                    f_bins,
                    n_g,
                    W=w,
                    TOTAL_C=total_c,
                    num_warps=2,
                )
            ctx.meta = (b, t, f_bins, total_c, num_groups, freq_indices_list, bin_weights_list)
            return output

        @staticmethod
        def backward(ctx, d_output: torch.Tensor):
            b, t, f_bins, total_c, num_groups, freq_indices_list, bin_weights_list = (
                ctx.meta
            )
            do_c = d_output.float().contiguous()
            bt = b * t
            grads: list[torch.Tensor] = []
            for g in range(num_groups):
                fidx = freq_indices_list[g]
                bw = bin_weights_list[g]
                n_g, w = fidx.shape
                q_dim = w * total_c * 2
                d_raw = torch.empty((n_g, bt, q_dim), device=do_c.device, dtype=torch.float32)
                d_bias = torch.empty((n_g, q_dim), device=do_c.device, dtype=torch.float32)
                _triton_mask_gather_bwd_kernel[(n_g, w)](
                    do_c,
                    fidx,
                    bw,
                    d_raw,
                    d_bias,
                    bt,
                    t,
                    f_bins,
                    n_g,
                    W=w,
                    TOTAL_C=total_c,
                    BLOCK_BT=32,
                    num_warps=2,
                )
                grads.append(d_raw)
                grads.append(d_bias)
            return (None, None, None, None, None, None, *grads)

    @triton.jit
    def _triton_seam_refine_fwd_kernel(
        PART_PTR,
        DWW_PTR,
        DWB_PTR,
        PWW_PTR,
        PWB_PTR,
        OUT_PTR,
        PRE_PTR,
        T_FRAMES,
        F_BINS,
        C_CH: tl.constexpr,
        ADD_DIAG_BIAS: tl.constexpr,
        SAVE_PRE: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        # PART: [B, C_CH//2, T, F, 2] -> OUT: [B, C_CH//2, F, T, 2]
        # Equivalent to: flat = part.permute(0,2,1,4,3).reshape(B*T, C_CH, F)
        #                flat = flat + pw(silu(dw(flat)))
        #                out  = flat.reshape(B, T, C_CH//2, 2, F).permute(0,2,4,1,3) [+ mask_bias]
        bt = tl.program_id(0)
        pid_f = tl.program_id(1)
        b = bt // T_FRAMES
        t = bt % T_FRAMES
        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        mask_f = offs_f < F_BINS

        c_cplx: tl.constexpr = C_CH // 2
        part_base = PART_PTR + b * (c_cplx * T_FRAMES * F_BINS * 2) + t * (F_BINS * 2)
        part_c_stride = T_FRAMES * F_BINS * 2

        offs_c = tl.arange(0, C_CH)
        cc_idx = offs_c // 2
        ri_idx = offs_c % 2

        # 5-tap depthwise conv across F
        acc = tl.broadcast_to(tl.load(DWB_PTR + offs_c)[:, None], [C_CH, BLOCK_F])
        for k in tl.static_range(5):
            pos = offs_f + (k - 2)
            in_f = (pos >= 0) & (pos < F_BINS)
            ptrs = (
                part_base
                + cc_idx[:, None] * part_c_stride
                + pos[None, :] * 2
                + ri_idx[:, None]
            )
            xv = tl.load(ptrs, mask=in_f[None, :], other=0.0)
            wk = tl.load(DWW_PTR + offs_c * 5 + k)
            acc += xv * wk[:, None]

        if SAVE_PRE:
            tl.store(
                PRE_PTR + (bt * C_CH + offs_c[:, None]) * F_BINS + offs_f[None, :],
                acc,
                mask=mask_f[None, :],
            )
        act = acc * tl.sigmoid(acc)

        # Exact IEEE fp32 C_CH x C_CH pointwise conv (C_CH in {4, 8})
        out_val = tl.broadcast_to(tl.load(PWB_PTR + offs_c)[:, None], [C_CH, BLOCK_F])
        for ci in tl.static_range(C_CH):
            pw_col = tl.load(PWW_PTR + offs_c * C_CH + ci)
            act_row = tl.sum(tl.where((offs_c == ci)[:, None], act, 0.0), axis=0)
            out_val += pw_col[:, None] * act_row[None, :]

        # Add residual x (at k=2 -> pos=offs_f)
        x_cur = tl.load(
            part_base
            + cc_idx[:, None] * part_c_stride
            + offs_f[None, :] * 2
            + ri_idx[:, None],
            mask=mask_f[None, :],
            other=0.0,
        )
        out_val += x_cur

        if ADD_DIAG_BIAS:
            diag = (offs_c == 0) | (offs_c == 6)
            out_val += tl.where(diag[:, None], 0.5, 0.0)

        # Store directly in final [B, c_cplx, F, T, 2] layout
        out_base = OUT_PTR + b * (c_cplx * F_BINS * T_FRAMES * 2) + t * 2
        out_c_stride = F_BINS * T_FRAMES * 2
        out_ptrs = (
            out_base
            + cc_idx[:, None] * out_c_stride
            + offs_f[None, :] * (T_FRAMES * 2)
            + ri_idx[:, None]
        )
        tl.store(out_ptrs, out_val, mask=mask_f[None, :])

    @triton.jit
    def _triton_seam_refine_bwd_p1_kernel(
        DOUT_PTR,
        PRE_PTR,
        PWW_PTR,
        DACT_PTR,
        DPWW_PART_PTR,
        DPWB_PART_PTR,
        T_FRAMES,
        F_BINS,
        C_CH: tl.constexpr,
        BLOCK_F: tl.constexpr,
        N_SLOTS: tl.constexpr,
    ):
        bt = tl.program_id(0)
        pid_f = tl.program_id(1)
        b = bt // T_FRAMES
        t = bt % T_FRAMES
        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        mask_f = offs_f < F_BINS

        c_cplx: tl.constexpr = C_CH // 2
        offs_c = tl.arange(0, C_CH)
        cc_idx = offs_c // 2
        ri_idx = offs_c % 2

        out_base = DOUT_PTR + b * (c_cplx * F_BINS * T_FRAMES * 2) + t * 2
        out_c_stride = F_BINS * T_FRAMES * 2
        dy = tl.load(
            out_base
            + cc_idx[:, None] * out_c_stride
            + offs_f[None, :] * (T_FRAMES * 2)
            + ri_idx[:, None],
            mask=mask_f[None, :],
            other=0.0,
        )
        pre = tl.load(
            PRE_PTR + (bt * C_CH + offs_c[:, None]) * F_BINS + offs_f[None, :],
            mask=mask_f[None, :],
            other=0.0,
        )
        sig = tl.sigmoid(pre)
        act = pre * sig

        slot = (bt * tl.num_programs(1) + pid_f) % N_SLOTS
        dpwb_tile = tl.sum(tl.where(mask_f[None, :], dy, 0.0), axis=1)
        tl.atomic_add(DPWB_PART_PTR + slot * C_CH + offs_c, dpwb_tile)

        # d_pw_w[co, ci] += sum_f dy[co, f] * act[ci, f]; d_act[ci, f] = sum_co pw_w[co, ci] * dy[co, f]
        d_act = tl.zeros([C_CH, BLOCK_F], dtype=tl.float32)
        for ci in tl.static_range(C_CH):
            act_ci = tl.sum(tl.where((offs_c == ci)[:, None], act, 0.0), axis=0)
            dpw_col = tl.sum(tl.where(mask_f[None, :], dy * act_ci[None, :], 0.0), axis=1)
            tl.atomic_add(
                DPWW_PART_PTR + (slot * C_CH + offs_c) * C_CH + ci, dpw_col
            )
            pw_col = tl.load(PWW_PTR + offs_c * C_CH + ci)
            d_act_ci = tl.sum(dy * pw_col[:, None], axis=0)
            d_act = tl.where((offs_c == ci)[:, None], d_act_ci[None, :], d_act)

        d_pre = d_act * sig * (1.0 + pre * (1.0 - sig))
        tl.store(
            DACT_PTR + (bt * C_CH + offs_c[:, None]) * F_BINS + offs_f[None, :],
            d_pre,
            mask=mask_f[None, :],
        )

    @triton.jit
    def _triton_seam_refine_bwd_p2_kernel(
        PART_PTR,
        DOUT_PTR,
        DPRE_PTR,
        DWW_PTR,
        DPART_PTR,
        DDWW_PART_PTR,
        DDWB_PART_PTR,
        T_FRAMES,
        F_BINS,
        C_CH: tl.constexpr,
        BLOCK_F: tl.constexpr,
        N_SLOTS: tl.constexpr,
    ):
        bt = tl.program_id(0)
        pid_f = tl.program_id(1)
        b = bt // T_FRAMES
        t = bt % T_FRAMES
        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        mask_f = offs_f < F_BINS

        c_cplx: tl.constexpr = C_CH // 2
        offs_c = tl.arange(0, C_CH)
        cc_idx = offs_c // 2
        ri_idx = offs_c % 2

        part_base = PART_PTR + b * (c_cplx * T_FRAMES * F_BINS * 2) + t * (F_BINS * 2)
        dpart_base = DPART_PTR + b * (c_cplx * T_FRAMES * F_BINS * 2) + t * (F_BINS * 2)
        part_c_stride = T_FRAMES * F_BINS * 2

        dpre_cur = tl.load(
            DPRE_PTR + (bt * C_CH + offs_c[:, None]) * F_BINS + offs_f[None, :],
            mask=mask_f[None, :],
            other=0.0,
        )
        slot = (bt * tl.num_programs(1) + pid_f) % N_SLOTS
        tl.atomic_add(
            DDWB_PART_PTR + slot * C_CH + offs_c,
            tl.sum(tl.where(mask_f[None, :], dpre_cur, 0.0), axis=1),
        )

        # Residual gradient from DOUT
        out_base = DOUT_PTR + b * (c_cplx * F_BINS * T_FRAMES * 2) + t * 2
        out_c_stride = F_BINS * T_FRAMES * 2
        dx_acc = tl.load(
            out_base
            + cc_idx[:, None] * out_c_stride
            + offs_f[None, :] * (T_FRAMES * 2)
            + ri_idx[:, None],
            mask=mask_f[None, :],
            other=0.0,
        )

        for k in tl.static_range(5):
            # dw_w[c, k] += sum_f dpre[c, f] * x[c, f + k - 2]
            pos_x = offs_f + (k - 2)
            in_x = (pos_x >= 0) & (pos_x < F_BINS)
            xv = tl.load(
                part_base
                + cc_idx[:, None] * part_c_stride
                + pos_x[None, :] * 2
                + ri_idx[:, None],
                mask=in_x[None, :],
                other=0.0,
            )
            dw_k = tl.sum(tl.where(mask_f[None, :], dpre_cur * xv, 0.0), axis=1)
            tl.atomic_add(DDWW_PART_PTR + (slot * C_CH + offs_c) * 5 + k, dw_k)

            # dx[c, u] += dw_w[c, k] * dpre[c, u + 2 - k]
            pos_y = offs_f + (2 - k)
            in_y = (pos_y >= 0) & (pos_y < F_BINS)
            dpre_s = tl.load(
                DPRE_PTR + (bt * C_CH + offs_c[:, None]) * F_BINS + pos_y[None, :],
                mask=in_y[None, :],
                other=0.0,
            )
            wk = tl.load(DWW_PTR + offs_c * 5 + k)
            dx_acc += dpre_s * wk[:, None]

        tl.store(
            dpart_base
            + cc_idx[:, None] * part_c_stride
            + offs_f[None, :] * 2
            + ri_idx[:, None],
            dx_acc,
            mask=mask_f[None, :],
        )

    class _TritonSeamRefineFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            part: torch.Tensor,
            dw_w: torch.Tensor,
            dw_b: torch.Tensor,
            pw_w: torch.Tensor,
            pw_b: torch.Tensor,
            add_diag_bias: bool,
        ) -> torch.Tensor:
            part_c = part.float().contiguous()
            b, c_cplx, t, f_bins, _ = part_c.shape
            c_ch = c_cplx * 2
            dww_c = dw_w.float().reshape(c_ch, 5).contiguous()
            dwb_c = dw_b.float().contiguous()
            pww_c = pw_w.float().reshape(c_ch, c_ch).contiguous()
            pwb_c = pw_b.float().contiguous()
            out = torch.empty((b, c_cplx, f_bins, t, 2), device=part_c.device, dtype=torch.float32)
            save_pre = (
                part.requires_grad
                or dw_w.requires_grad
                or dw_b.requires_grad
                or pw_w.requires_grad
                or pw_b.requires_grad
            )
            pre = (
                torch.empty((b * t, c_ch, f_bins), device=part_c.device, dtype=torch.float32)
                if save_pre
                else torch.empty(1, device=part_c.device, dtype=torch.float32)
            )
            block_f = 128
            _triton_seam_refine_fwd_kernel[(b * t, triton.cdiv(f_bins, block_f))](
                part_c,
                dww_c,
                dwb_c,
                pww_c,
                pwb_c,
                out,
                pre,
                t,
                f_bins,
                C_CH=c_ch,
                ADD_DIAG_BIAS=add_diag_bias,
                SAVE_PRE=save_pre,
                BLOCK_F=block_f,
                num_warps=4,
            )
            ctx.save_for_backward(part_c, dww_c, pww_c, pre)
            ctx.meta = (b, c_cplx, c_ch, t, f_bins, block_f, dw_w.shape, pw_w.shape)
            return out

        @staticmethod
        def backward(ctx, d_out: torch.Tensor):
            part_c, dww_c, pww_c, pre = ctx.saved_tensors
            b, c_cplx, c_ch, t, f_bins, block_f, dww_shape, pww_shape = ctx.meta
            do_c = d_out.float().contiguous()
            n_slots = 64
            d_pre = torch.empty_like(pre)
            dpww_part = torch.zeros((n_slots, c_ch, c_ch), device=do_c.device, dtype=torch.float32)
            dpwb_part = torch.zeros((n_slots, c_ch), device=do_c.device, dtype=torch.float32)
            grid = (b * t, triton.cdiv(f_bins, block_f))
            _triton_seam_refine_bwd_p1_kernel[grid](
                do_c,
                pre,
                pww_c,
                d_pre,
                dpww_part,
                dpwb_part,
                t,
                f_bins,
                C_CH=c_ch,
                BLOCK_F=block_f,
                N_SLOTS=n_slots,
                num_warps=4,
            )
            d_part = torch.empty_like(part_c)
            ddww_part = torch.zeros((n_slots, c_ch, 5), device=do_c.device, dtype=torch.float32)
            ddwb_part = torch.zeros((n_slots, c_ch), device=do_c.device, dtype=torch.float32)
            _triton_seam_refine_bwd_p2_kernel[grid](
                part_c,
                do_c,
                d_pre,
                dww_c,
                d_part,
                ddww_part,
                ddwb_part,
                t,
                f_bins,
                C_CH=c_ch,
                BLOCK_F=block_f,
                N_SLOTS=n_slots,
                num_warps=4,
            )
            return (
                d_part,
                ddww_part.sum(dim=0).reshape(dww_shape),
                ddwb_part.sum(dim=0),
                dpww_part.sum(dim=0).reshape(pww_shape),
                dpwb_part.sum(dim=0),
                None,
            )

    # -------------------------------------------------------------------------
    # 10. Fused StemSeparator.estimate_specs (Frame Peak/RMS + 2x2 Complex
    #     Mask-Mix + Residual + Hermitian Symmetry + Deadzone + Other Stem)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_frame_rms_kernel(
        MIX_RI_PTR,
        RMS_PTR,
        F_BINS,
        T_FRAMES,
        BLOCK_F: tl.constexpr,
    ):
        # MIX_RI: [B, 2, F, T, 2] -> RMS: [B, T]
        bt = tl.program_id(0)
        b = bt // T_FRAMES
        t = bt % T_FRAMES
        base = MIX_RI_PTR + b * (2 * F_BINS * T_FRAMES * 2) + t * 2
        ch_stride = F_BINS * T_FRAMES * 2

        peak = tl.zeros([], dtype=tl.float32)
        for start_f in range(0, F_BINS, BLOCK_F):
            offs_f = start_f + tl.arange(0, BLOCK_F)
            mf = offs_f < F_BINS
            f_off = offs_f * (T_FRAMES * 2)
            r0 = tl.abs(tl.load(base + f_off, mask=mf, other=0.0))
            i0 = tl.abs(tl.load(base + f_off + 1, mask=mf, other=0.0))
            r1 = tl.abs(tl.load(base + ch_stride + f_off, mask=mf, other=0.0))
            i1 = tl.abs(tl.load(base + ch_stride + f_off + 1, mask=mf, other=0.0))
            p_blk = tl.max(tl.maximum(tl.maximum(r0, i0), tl.maximum(r1, i1)), axis=0)
            peak = tl.maximum(peak, p_blk)

        safe_peak = tl.maximum(peak, 1e-38).to(tl.float32)
        sum_sq = tl.zeros([], dtype=tl.float32)
        if peak > 0.0:
            for start_f in range(0, F_BINS, BLOCK_F):
                offs_f = start_f + tl.arange(0, BLOCK_F)
                mf = offs_f < F_BINS
                f_off = offs_f * (T_FRAMES * 2)
                r0 = (tl.load(base + f_off, mask=mf, other=0.0) / safe_peak).to(tl.float32)
                i0 = (tl.load(base + f_off + 1, mask=mf, other=0.0) / safe_peak).to(tl.float32)
                r1 = (tl.load(base + ch_stride + f_off, mask=mf, other=0.0) / safe_peak).to(tl.float32)
                i1 = (tl.load(base + ch_stride + f_off + 1, mask=mf, other=0.0) / safe_peak).to(tl.float32)
                sum_sq += tl.sum(r0 * r0 + i0 * i0 + r1 * r1 + i1 * i1, axis=0)
        rms = peak * tl.math.sqrt(sum_sq / (2.0 * F_BINS))
        tl.store(RMS_PTR + bt, rms)

    @triton.jit
    def _triton_estimate_specs_fwd_kernel(
        MIX_RI_PTR,
        MASK_RI_PTR,
        RES_RI_PTR,
        RMS_PTR,
        EST_RI_PTR,
        F_BINS,
        T_FRAMES,
        DEADZONE,
        USE_DEADZONE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        # MIX_RI:  [B, 2, F, T, 2]
        # MASK_RI: [B, 2, 2, F, T, 2]
        # RES_RI:  [B, 2, F, T, 2]
        # EST_RI:  [B, 2, 2, F, T, 2] (stem 0 = vocal, stem 1 = other)
        bf = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = bf // F_BINS
        f = bf % F_BINS
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mt = offs_t < T_FRAMES

        ft_stride = F_BINS * T_FRAMES * 2
        row_off = f * (T_FRAMES * 2) + offs_t * 2
        is_real_bin = (f == 0) | (f == F_BINS - 1)

        mix_base = MIX_RI_PTR + b * (2 * ft_stride) + row_off
        x0r = tl.load(mix_base + 0, mask=mt, other=0.0)
        x0i = tl.load(mix_base + 1, mask=mt, other=0.0)
        x1r = tl.load(mix_base + ft_stride + 0, mask=mt, other=0.0)
        x1i = tl.load(mix_base + ft_stride + 1, mask=mt, other=0.0)

        m_base = MASK_RI_PTR + b * (4 * ft_stride) + row_off
        m00r = tl.load(m_base + 0 * ft_stride + 0, mask=mt, other=0.0)
        m00i = tl.load(m_base + 0 * ft_stride + 1, mask=mt, other=0.0)
        m01r = tl.load(m_base + 1 * ft_stride + 0, mask=mt, other=0.0)
        m01i = tl.load(m_base + 1 * ft_stride + 1, mask=mt, other=0.0)
        m10r = tl.load(m_base + 2 * ft_stride + 0, mask=mt, other=0.0)
        m10i = tl.load(m_base + 2 * ft_stride + 1, mask=mt, other=0.0)
        m11r = tl.load(m_base + 3 * ft_stride + 0, mask=mt, other=0.0)
        m11i = tl.load(m_base + 3 * ft_stride + 1, mask=mt, other=0.0)

        r_base = RES_RI_PTR + b * (2 * ft_stride) + row_off
        r0r = tl.load(r_base + 0, mask=mt, other=0.0)
        r0i = tl.load(r_base + 1, mask=mt, other=0.0)
        r1r = tl.load(r_base + ft_stride + 0, mask=mt, other=0.0)
        r1i = tl.load(r_base + ft_stride + 1, mask=mt, other=0.0)
        rms = tl.load(RMS_PTR + b * T_FRAMES + offs_t, mask=mt, other=0.0)

        v0r = (m00r * x0r - m00i * x0i) + (m01r * x1r - m01i * x1i) + r0r * rms
        v0i = (m00r * x0i + m00i * x0r) + (m01r * x1i + m01i * x1r) + r0i * rms
        v1r = (m10r * x0r - m10i * x0i) + (m11r * x1r - m11i * x1i) + r1r * rms
        v1i = (m10r * x0i + m10i * x0r) + (m11r * x1i + m11i * x1r) + r1i * rms

        if is_real_bin:
            v0i = tl.zeros([BLOCK_T], dtype=tl.float32)
            v1i = tl.zeros([BLOCK_T], dtype=tl.float32)

        if USE_DEADZONE:
            mag0 = tl.maximum(tl.math.sqrt(v0r * v0r + v0i * v0i), 1e-8)
            mix0 = tl.math.sqrt(x0r * x0r + x0i * x0i)
            g0 = tl.minimum(tl.maximum(mag0 - DEADZONE * mix0, 0.0) / mag0, 1.0)
            v0r *= g0
            v0i *= g0
            mag1 = tl.maximum(tl.math.sqrt(v1r * v1r + v1i * v1i), 1e-8)
            mix1 = tl.math.sqrt(x1r * x1r + x1i * x1i)
            g1 = tl.minimum(tl.maximum(mag1 - DEADZONE * mix1, 0.0) / mag1, 1.0)
            v1r *= g1
            v1i *= g1

        e_base = EST_RI_PTR + b * (4 * ft_stride) + row_off
        tl.store(e_base + 0 * ft_stride + 0, v0r, mask=mt)
        tl.store(e_base + 0 * ft_stride + 1, v0i, mask=mt)
        tl.store(e_base + 1 * ft_stride + 0, v1r, mask=mt)
        tl.store(e_base + 1 * ft_stride + 1, v1i, mask=mt)
        tl.store(e_base + 2 * ft_stride + 0, x0r - v0r, mask=mt)
        tl.store(e_base + 2 * ft_stride + 1, x0i - v0i, mask=mt)
        tl.store(e_base + 3 * ft_stride + 0, x1r - v1r, mask=mt)
        tl.store(e_base + 3 * ft_stride + 1, x1i - v1i, mask=mt)

    @triton.jit
    def _triton_estimate_specs_bwd_kernel(
        MIX_RI_PTR,
        RMS_PTR,
        DEST_RI_PTR,
        DMASK_RI_PTR,
        DRES_RI_PTR,
        F_BINS,
        T_FRAMES,
        BLOCK_T: tl.constexpr,
    ):
        bf = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = bf // F_BINS
        f = bf % F_BINS
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mt = offs_t < T_FRAMES

        ft_stride = F_BINS * T_FRAMES * 2
        row_off = f * (T_FRAMES * 2) + offs_t * 2
        is_real_bin = (f == 0) | (f == F_BINS - 1)

        e_base = DEST_RI_PTR + b * (4 * ft_stride) + row_off
        g0r = tl.load(e_base + 0 * ft_stride + 0, mask=mt, other=0.0) - tl.load(
            e_base + 2 * ft_stride + 0, mask=mt, other=0.0
        )
        g0i = tl.load(e_base + 0 * ft_stride + 1, mask=mt, other=0.0) - tl.load(
            e_base + 2 * ft_stride + 1, mask=mt, other=0.0
        )
        g1r = tl.load(e_base + 1 * ft_stride + 0, mask=mt, other=0.0) - tl.load(
            e_base + 3 * ft_stride + 0, mask=mt, other=0.0
        )
        g1i = tl.load(e_base + 1 * ft_stride + 1, mask=mt, other=0.0) - tl.load(
            e_base + 3 * ft_stride + 1, mask=mt, other=0.0
        )
        if is_real_bin:
            g0i = tl.zeros([BLOCK_T], dtype=tl.float32)
            g1i = tl.zeros([BLOCK_T], dtype=tl.float32)

        mix_base = MIX_RI_PTR + b * (2 * ft_stride) + row_off
        x0r = tl.load(mix_base + 0, mask=mt, other=0.0)
        x0i = tl.load(mix_base + 1, mask=mt, other=0.0)
        x1r = tl.load(mix_base + ft_stride + 0, mask=mt, other=0.0)
        x1i = tl.load(mix_base + ft_stride + 1, mask=mt, other=0.0)
        rms = tl.load(RMS_PTR + b * T_FRAMES + offs_t, mask=mt, other=0.0)

        # d_mask[co, ci] = g[co] * conj(x[ci])
        dm_base = DMASK_RI_PTR + b * (4 * ft_stride) + row_off
        tl.store(dm_base + 0 * ft_stride + 0, g0r * x0r + g0i * x0i, mask=mt)
        tl.store(dm_base + 0 * ft_stride + 1, g0i * x0r - g0r * x0i, mask=mt)
        tl.store(dm_base + 1 * ft_stride + 0, g0r * x1r + g0i * x1i, mask=mt)
        tl.store(dm_base + 1 * ft_stride + 1, g0i * x1r - g0r * x1i, mask=mt)
        tl.store(dm_base + 2 * ft_stride + 0, g1r * x0r + g1i * x0i, mask=mt)
        tl.store(dm_base + 2 * ft_stride + 1, g1i * x0r - g1r * x0i, mask=mt)
        tl.store(dm_base + 3 * ft_stride + 0, g1r * x1r + g1i * x1i, mask=mt)
        tl.store(dm_base + 3 * ft_stride + 1, g1i * x1r - g1r * x1i, mask=mt)

        dr_base = DRES_RI_PTR + b * (2 * ft_stride) + row_off
        tl.store(dr_base + 0, g0r * rms, mask=mt)
        tl.store(dr_base + 1, g0i * rms, mask=mt)
        tl.store(dr_base + ft_stride + 0, g1r * rms, mask=mt)
        tl.store(dr_base + ft_stride + 1, g1i * rms, mask=mt)

    class _TritonEstimateSpecsFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            vocal_mask_ri: torch.Tensor,
            vocal_res_ri: torch.Tensor,
            mix_ri: torch.Tensor,
            mask_deadzone: float,
        ) -> torch.Tensor:
            mask_c = vocal_mask_ri.float().contiguous()
            res_c = vocal_res_ri.float().contiguous()
            mix_c = mix_ri.float().contiguous()
            b, _c, f_bins, t_frames, _ = mix_c.shape
            frame_rms = torch.empty((b, t_frames), device=mix_c.device, dtype=torch.float32)
            _triton_frame_rms_kernel[(b * t_frames,)](
                mix_c, frame_rms, f_bins, t_frames, BLOCK_F=256, num_warps=4
            )
            est_ri = torch.empty(
                (b, 2, 2, f_bins, t_frames, 2), device=mix_c.device, dtype=torch.float32
            )
            block_t = 128
            _triton_estimate_specs_fwd_kernel[(b * f_bins, triton.cdiv(t_frames, block_t))](
                mix_c,
                mask_c,
                res_c,
                frame_rms,
                est_ri,
                f_bins,
                t_frames,
                float(mask_deadzone),
                USE_DEADZONE=mask_deadzone > 0.0,
                BLOCK_T=block_t,
                num_warps=4,
            )
            ctx.save_for_backward(mix_c, frame_rms)
            ctx.meta = (b, f_bins, t_frames, block_t)
            return est_ri

        @staticmethod
        def backward(ctx, d_est_ri: torch.Tensor):
            mix_c, frame_rms = ctx.saved_tensors
            b, f_bins, t_frames, block_t = ctx.meta
            de_c = d_est_ri.float().contiguous()
            d_mask = torch.empty(
                (b, 2, 2, f_bins, t_frames, 2), device=de_c.device, dtype=torch.float32
            )
            d_res = torch.empty(
                (b, 2, f_bins, t_frames, 2), device=de_c.device, dtype=torch.float32
            )
            _triton_estimate_specs_bwd_kernel[(b * f_bins, triton.cdiv(t_frames, block_t))](
                mix_c,
                frame_rms,
                de_c,
                d_mask,
                d_res,
                f_bins,
                t_frames,
                BLOCK_T=block_t,
                num_warps=4,
            )
            return d_mask, d_res, None, None

    # -------------------------------------------------------------------------
    # 11. Fused Loss Kernels: Mixture-Weighted Complex STFT MSE (6x/step),
    #     Wave + Mid/Side MSE, and Multi-Tensor Fused Triton Prodigy Optimizer
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_stft_mse_p1_kernel(
        MIX_RI_PTR,
        MIX_POW_PTR,
        MID_POW_PTR,
        SIDE_POW_PTR,
        F_BINS,
        T_FRAMES,
        COMPUTE_MS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        ft = F_BINS * T_FRAMES
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        m = offs < ft
        f_idx = offs // T_FRAMES
        pw = tl.where((f_idx == 0) | (f_idx == F_BINS - 1), 0.5, 1.0)

        base = MIX_RI_PTR + b * (2 * ft * 2)
        lr = tl.load(base + offs * 2 + 0, mask=m, other=0.0)
        li = tl.load(base + offs * 2 + 1, mask=m, other=0.0)
        rr = tl.load(base + ft * 2 + offs * 2 + 0, mask=m, other=0.0)
        ri = tl.load(base + ft * 2 + offs * 2 + 1, mask=m, other=0.0)

        mp = (lr * lr + li * li + rr * rr + ri * ri) * pw
        tl.atomic_add(MIX_POW_PTR + b, tl.sum(tl.where(m, mp, 0.0).to(tl.float64), axis=0))

        if COMPUTE_MS:
            mr = 0.5 * (lr + rr)
            mi = 0.5 * (li + ri)
            sr = 0.5 * (lr - rr)
            si = 0.5 * (li - ri)
            tl.atomic_add(
                MID_POW_PTR + b,
                tl.sum(tl.where(m, (mr * mr + mi * mi) * pw, 0.0).to(tl.float64), axis=0),
            )
            tl.atomic_add(
                SIDE_POW_PTR + b,
                tl.sum(tl.where(m, (sr * sr + si * si) * pw, 0.0).to(tl.float64), axis=0),
            )

    @triton.jit
    def _triton_stft_mse_p2_kernel(
        PRED_RI_PTR,
        TARG_RI_PTR,
        MIX_RI_PTR,
        MIX_POW_PTR,
        W_MIX_NORM_PTR,
        UNIF_NUM_PTR,
        PRECOND_NUM_PTR,
        MS_MID_NUM_PTR,
        MS_SIDE_NUM_PTR,
        S_STEMS,
        F_BINS,
        T_FRAMES,
        EXP_M1,
        COMPUTE_MS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        ft = F_BINS * T_FRAMES
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        m = offs < ft
        f_idx = offs // T_FRAMES
        pw = tl.where((f_idx == 0) | (f_idx == F_BINS - 1), 0.5, 1.0)

        mix_power = tl.load(MIX_POW_PTR + b)
        rel_floor = 1e-4 * mix_power

        m_base = MIX_RI_PTR + b * (2 * ft * 2)
        mlr = tl.load(m_base + offs * 2 + 0, mask=m, other=0.0)
        mli = tl.load(m_base + offs * 2 + 1, mask=m, other=0.0)
        mrr = tl.load(m_base + ft * 2 + offs * 2 + 0, mask=m, other=0.0)
        mri = tl.load(m_base + ft * 2 + offs * 2 + 1, mask=m, other=0.0)

        mix_sq_sum = mlr * mlr + mli * mli + mrr * mrr + mri * mri
        bin_pow = 0.5 * mix_sq_sum
        bin_w = tl.math.exp(EXP_M1 * tl.math.log(bin_pow + rel_floor))
        tl.atomic_add(
            W_MIX_NORM_PTR + b,
            tl.sum(tl.where(m, bin_w * mix_sq_sum * pw, 0.0).to(tl.float64), axis=0),
        )

        unif_acc = tl.zeros([], dtype=tl.float64)
        prec_acc = tl.zeros([], dtype=tl.float64)
        mid_acc = tl.zeros([], dtype=tl.float64)
        side_acc = tl.zeros([], dtype=tl.float64)

        stem_stride = 2 * ft * 2
        b_base = b * S_STEMS * stem_stride
        for s in range(0, S_STEMS):
            sb = b_base + s * stem_stride
            dlr = tl.load(PRED_RI_PTR + sb + offs * 2 + 0, mask=m, other=0.0) - tl.load(
                TARG_RI_PTR + sb + offs * 2 + 0, mask=m, other=0.0
            )
            dli = tl.load(PRED_RI_PTR + sb + offs * 2 + 1, mask=m, other=0.0) - tl.load(
                TARG_RI_PTR + sb + offs * 2 + 1, mask=m, other=0.0
            )
            drr = tl.load(
                PRED_RI_PTR + sb + ft * 2 + offs * 2 + 0, mask=m, other=0.0
            ) - tl.load(TARG_RI_PTR + sb + ft * 2 + offs * 2 + 0, mask=m, other=0.0)
            dri = tl.load(
                PRED_RI_PTR + sb + ft * 2 + offs * 2 + 1, mask=m, other=0.0
            ) - tl.load(TARG_RI_PTR + sb + ft * 2 + offs * 2 + 1, mask=m, other=0.0)

            dsq = (dlr * dlr + dli * dli + drr * drr + dri * dri) * pw
            unif_acc += tl.sum(tl.where(m, dsq, 0.0).to(tl.float64), axis=0)
            prec_acc += tl.sum(tl.where(m, bin_w * dsq, 0.0).to(tl.float64), axis=0)
            if COMPUTE_MS:
                dmr = 0.5 * (dlr + drr)
                dmi = 0.5 * (dli + dri)
                dsr = 0.5 * (dlr - drr)
                dsi = 0.5 * (dli - dri)
                mid_acc += tl.sum(
                    tl.where(m, (dmr * dmr + dmi * dmi) * pw, 0.0).to(tl.float64), axis=0
                )
                side_acc += tl.sum(
                    tl.where(m, (dsr * dsr + dsi * dsi) * pw, 0.0).to(tl.float64), axis=0
                )

        tl.atomic_add(UNIF_NUM_PTR + b, unif_acc)
        tl.atomic_add(PRECOND_NUM_PTR + b, prec_acc)
        if COMPUTE_MS:
            tl.atomic_add(MS_MID_NUM_PTR + b, mid_acc)
            tl.atomic_add(MS_SIDE_NUM_PTR + b, side_acc)

    @triton.jit
    def _triton_stft_mse_bwd_kernel(
        PRED_RI_PTR,
        TARG_RI_PTR,
        MIX_RI_PTR,
        MIX_POW_PTR,
        W_MIX_NORM_PTR,
        MID_DENOM_PTR,
        SIDE_DENOM_PTR,
        DPRED_RI_PTR,
        GRAD_OUT_PTR,
        B,
        S_STEMS,
        F_BINS,
        T_FRAMES,
        EXP_M1,
        W_UNIF,
        W_PRECOND,
        W_MS,
        COMPUTE_MS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        ft = F_BINS * T_FRAMES
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        m = offs < ft
        f_idx = offs // T_FRAMES
        pw = tl.where((f_idx == 0) | (f_idx == F_BINS - 1), 0.5, 1.0)
        grad_out = tl.load(GRAD_OUT_PTR).to(tl.float32)

        mix_power = tl.load(MIX_POW_PTR + b)
        w_mix_norm = tl.load(W_MIX_NORM_PTR + b)
        rel_floor = 1e-4 * mix_power

        m_base = MIX_RI_PTR + b * (2 * ft * 2)
        mlr = tl.load(m_base + offs * 2 + 0, mask=m, other=0.0)
        mli = tl.load(m_base + offs * 2 + 1, mask=m, other=0.0)
        mrr = tl.load(m_base + ft * 2 + offs * 2 + 0, mask=m, other=0.0)
        mri = tl.load(m_base + ft * 2 + offs * 2 + 1, mask=m, other=0.0)
        bin_pow = 0.5 * (mlr * mlr + mli * mli + mrr * mrr + mri * mri)
        bin_w = tl.math.exp(EXP_M1 * tl.math.log(bin_pow + rel_floor))

        inv_bs2ft = 1.0 / (B * S_STEMS * 2.0 * ft)
        inv_bsft = 1.0 / (B * S_STEMS * ft)
        c_up = (
            grad_out
            * pw
            * (2.0 * W_UNIF * inv_bs2ft / mix_power + 2.0 * W_PRECOND * inv_bs2ft * bin_w / w_mix_norm)
        )
        if COMPUTE_MS:
            mid_d = tl.load(MID_DENOM_PTR + b)
            side_d = tl.load(SIDE_DENOM_PTR + b)
            c_m = grad_out * pw * (0.5 * W_MS * inv_bsft / mid_d)
            c_s = grad_out * pw * (0.5 * W_MS * inv_bsft / side_d)

        stem_stride = 2 * ft * 2
        b_base = b * S_STEMS * stem_stride
        for s in range(0, S_STEMS):
            sb = b_base + s * stem_stride
            dlr = tl.load(PRED_RI_PTR + sb + offs * 2 + 0, mask=m, other=0.0) - tl.load(
                TARG_RI_PTR + sb + offs * 2 + 0, mask=m, other=0.0
            )
            dli = tl.load(PRED_RI_PTR + sb + offs * 2 + 1, mask=m, other=0.0) - tl.load(
                TARG_RI_PTR + sb + offs * 2 + 1, mask=m, other=0.0
            )
            drr = tl.load(
                PRED_RI_PTR + sb + ft * 2 + offs * 2 + 0, mask=m, other=0.0
            ) - tl.load(TARG_RI_PTR + sb + ft * 2 + offs * 2 + 0, mask=m, other=0.0)
            dri = tl.load(
                PRED_RI_PTR + sb + ft * 2 + offs * 2 + 1, mask=m, other=0.0
            ) - tl.load(TARG_RI_PTR + sb + ft * 2 + offs * 2 + 1, mask=m, other=0.0)

            glr = c_up * dlr
            gli = c_up * dli
            grr = c_up * drr
            gri = c_up * dri
            if COMPUTE_MS:
                dmr = 0.5 * (dlr + drr)
                dmi = 0.5 * (dli + dri)
                dsr = 0.5 * (dlr - drr)
                dsi = 0.5 * (dli - dri)
                glr += c_m * dmr + c_s * dsr
                gli += c_m * dmi + c_s * dsi
                grr += c_m * dmr - c_s * dsr
                gri += c_m * dmi - c_s * dsi

            tl.store(DPRED_RI_PTR + sb + offs * 2 + 0, glr, mask=m)
            tl.store(DPRED_RI_PTR + sb + offs * 2 + 1, gli, mask=m)
            tl.store(DPRED_RI_PTR + sb + ft * 2 + offs * 2 + 0, grr, mask=m)
            tl.store(DPRED_RI_PTR + sb + ft * 2 + offs * 2 + 1, gri, mask=m)

    class _TritonMixtureWeightedComplexSTFTMSEFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            pred_spec: torch.Tensor,
            target_spec: torch.Tensor,
            mixture_spec: torch.Tensor,
            compress_exp: float,
            w_precond: float,
            w_ms: float,
        ) -> torch.Tensor:
            pred_ri = torch.view_as_real(pred_spec.to(torch.complex64).contiguous())
            targ_ri = torch.view_as_real(target_spec.to(torch.complex64).contiguous())
            mix_ri = torch.view_as_real(mixture_spec.detach().to(torch.complex64).contiguous())
            b, s_stems, _c, f_bins, t_frames, _ = pred_ri.shape
            ft = f_bins * t_frames
            block = 512
            num_tiles = triton.cdiv(ft, block)
            compute_ms = w_ms > 0.0

            mix_pow_acc = torch.zeros((b,), device=pred_ri.device, dtype=torch.float64)
            mid_pow_acc = torch.zeros((b,), device=pred_ri.device, dtype=torch.float64)
            side_pow_acc = torch.zeros((b,), device=pred_ri.device, dtype=torch.float64)
            _triton_stft_mse_p1_kernel[(b, num_tiles)](
                mix_ri,
                mix_pow_acc,
                mid_pow_acc,
                side_pow_acc,
                f_bins,
                t_frames,
                COMPUTE_MS=compute_ms,
                BLOCK=block,
                num_warps=4,
            )
            mix_power = (mix_pow_acc / float(2 * ft)).float().clamp_min(1e-24)
            mid_denom = (
                torch.maximum((mid_pow_acc / float(ft)).float(), 0.05 * mix_power).clamp_min(1e-24)
                if compute_ms
                else torch.ones((b,), device=pred_ri.device, dtype=torch.float32)
            )
            side_denom = (
                torch.maximum((side_pow_acc / float(ft)).float(), 0.05 * mix_power).clamp_min(1e-24)
                if compute_ms
                else torch.ones((b,), device=pred_ri.device, dtype=torch.float32)
            )

            w_mix_acc = torch.zeros((b,), device=pred_ri.device, dtype=torch.float64)
            unif_acc = torch.zeros((b,), device=pred_ri.device, dtype=torch.float64)
            prec_acc = torch.zeros((b,), device=pred_ri.device, dtype=torch.float64)
            ms_mid_acc = torch.zeros((b,), device=pred_ri.device, dtype=torch.float64)
            ms_side_acc = torch.zeros((b,), device=pred_ri.device, dtype=torch.float64)
            exp_m1 = float(compress_exp - 1.0)
            _triton_stft_mse_p2_kernel[(b, num_tiles)](
                pred_ri,
                targ_ri,
                mix_ri,
                mix_power,
                w_mix_acc,
                unif_acc,
                prec_acc,
                ms_mid_acc,
                ms_side_acc,
                s_stems,
                f_bins,
                t_frames,
                exp_m1,
                COMPUTE_MS=compute_ms,
                BLOCK=block,
                num_warps=4,
            )
            w_mix_norm = (w_mix_acc / float(2 * ft)).float().clamp_min(1e-24)
            unif_mse = ((unif_acc / float(s_stems * 2 * ft)).float() / mix_power).mean()
            precond_mse = ((prec_acc / float(s_stems * 2 * ft)).float() / w_mix_norm).mean()
            if compute_ms:
                w_unif = 1.0 - w_precond - w_ms
                ms_mid_mse = ((ms_mid_acc / float(s_stems * ft)).float() / mid_denom).mean()
                ms_side_mse = ((ms_side_acc / float(s_stems * ft)).float() / side_denom).mean()
                loss = w_unif * unif_mse + w_precond * precond_mse + w_ms * 0.5 * (ms_mid_mse + ms_side_mse)
            else:
                w_unif = 1.0 - w_precond
                loss = w_unif * unif_mse + w_precond * precond_mse

            ctx.save_for_backward(
                pred_ri, targ_ri, mix_ri, mix_power, w_mix_norm, mid_denom, side_denom
            )
            ctx.meta = (b, s_stems, f_bins, t_frames, block, exp_m1, w_unif, w_precond, w_ms, compute_ms)
            return loss

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            pred_ri, targ_ri, mix_ri, mix_power, w_mix_norm, mid_denom, side_denom = (
                ctx.saved_tensors
            )
            b, s_stems, f_bins, t_frames, block, exp_m1, w_unif, w_precond, w_ms, compute_ms = (
                ctx.meta
            )
            dpred_ri = torch.empty_like(pred_ri)
            ft = f_bins * t_frames
            grad_out_t = grad_out.float().contiguous()
            _triton_stft_mse_bwd_kernel[(b, triton.cdiv(ft, block))](
                pred_ri,
                targ_ri,
                mix_ri,
                mix_power,
                w_mix_norm,
                mid_denom,
                side_denom,
                dpred_ri,
                grad_out_t,
                b,
                s_stems,
                f_bins,
                t_frames,
                exp_m1,
                w_unif,
                w_precond,
                w_ms,
                COMPUTE_MS=compute_ms,
                BLOCK=block,
                num_warps=4,
            )
            return torch.view_as_complex(dpred_ri), None, None, None, None, None

    @triton.jit
    def _triton_wave_midside_fwd_kernel(
        PRED_PTR,
        TARG_PTR,
        WAVE_ACC_PTR,
        MID_ACC_PTR,
        SIDE_ACC_PTR,
        S_STEMS,
        N_SAMPLES,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_SAMPLES

        w_acc = tl.zeros([], dtype=tl.float64)
        m_acc = tl.zeros([], dtype=tl.float64)
        s_acc = tl.zeros([], dtype=tl.float64)
        stem_stride = 2 * N_SAMPLES
        b_base = b * S_STEMS * stem_stride
        for s in range(0, S_STEMS):
            sb = b_base + s * stem_stride
            dl = tl.load(PRED_PTR + sb + offs, mask=m, other=0.0) - tl.load(
                TARG_PTR + sb + offs, mask=m, other=0.0
            )
            dr = tl.load(PRED_PTR + sb + N_SAMPLES + offs, mask=m, other=0.0) - tl.load(
                TARG_PTR + sb + N_SAMPLES + offs, mask=m, other=0.0
            )
            w_acc += tl.sum(tl.where(m, dl * dl + dr * dr, 0.0).to(tl.float64), axis=0)
            dm = 0.5 * (dl + dr)
            ds = 0.5 * (dl - dr)
            m_acc += tl.sum(tl.where(m, dm * dm, 0.0).to(tl.float64), axis=0)
            s_acc += tl.sum(tl.where(m, ds * ds, 0.0).to(tl.float64), axis=0)
        tl.atomic_add(WAVE_ACC_PTR + b, w_acc)
        tl.atomic_add(MID_ACC_PTR + b, m_acc)
        tl.atomic_add(SIDE_ACC_PTR + b, s_acc)

    @triton.jit
    def _triton_wave_midside_bwd_kernel(
        PRED_PTR,
        TARG_PTR,
        MIX_POW_PTR,
        MID_ANC_PTR,
        SIDE_ANC_PTR,
        DPRED_PTR,
        G_WAVE_PTR,
        G_MS_PTR,
        B,
        S_STEMS,
        N_SAMPLES,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_SAMPLES

        mp = tl.load(MIX_POW_PTR + b)
        ma = tl.load(MID_ANC_PTR + b)
        sa = tl.load(SIDE_ANC_PTR + b)
        g_wave = tl.load(G_WAVE_PTR).to(tl.float32)
        g_ms = tl.load(G_MS_PTR).to(tl.float32)
        cw = (2.0 * g_wave) / (B * S_STEMS * 2.0 * N_SAMPLES * mp)
        cm = (0.5 * g_ms) / (B * S_STEMS * N_SAMPLES * ma)
        cs = (0.5 * g_ms) / (B * S_STEMS * N_SAMPLES * sa)

        stem_stride = 2 * N_SAMPLES
        b_base = b * S_STEMS * stem_stride
        for s in range(0, S_STEMS):
            sb = b_base + s * stem_stride
            dl = tl.load(PRED_PTR + sb + offs, mask=m, other=0.0) - tl.load(
                TARG_PTR + sb + offs, mask=m, other=0.0
            )
            dr = tl.load(PRED_PTR + sb + N_SAMPLES + offs, mask=m, other=0.0) - tl.load(
                TARG_PTR + sb + N_SAMPLES + offs, mask=m, other=0.0
            )
            dm = 0.5 * (dl + dr)
            ds = 0.5 * (dl - dr)
            tl.store(DPRED_PTR + sb + offs, cw * dl + cm * dm + cs * ds, mask=m)
            tl.store(DPRED_PTR + sb + N_SAMPLES + offs, cw * dr + cm * dm - cs * ds, mask=m)

    class _TritonWaveMidSideMSEFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            pred_audio: torch.Tensor,
            target_audio: torch.Tensor,
            mix_power: torch.Tensor,
            mid_anchor: torch.Tensor,
            side_anchor: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            pred_c = pred_audio.float().contiguous()
            targ_c = target_audio.float().contiguous()
            b, s_stems, _c, n_samples = pred_c.shape
            mp = mix_power.float().detach().clamp_min(1e-24).contiguous()
            ma = mid_anchor.float().detach().clamp_min(1e-24).contiguous()
            sa = side_anchor.float().detach().clamp_min(1e-24).contiguous()

            wave_acc = torch.zeros((b,), device=pred_c.device, dtype=torch.float64)
            mid_acc = torch.zeros((b,), device=pred_c.device, dtype=torch.float64)
            side_acc = torch.zeros((b,), device=pred_c.device, dtype=torch.float64)
            block = 1024
            _triton_wave_midside_fwd_kernel[(b, triton.cdiv(n_samples, block))](
                pred_c, targ_c, wave_acc, mid_acc, side_acc, s_stems, n_samples, BLOCK=block, num_warps=4
            )
            wave_loss = ((wave_acc / float(s_stems * 2 * n_samples)).float() / mp).mean()
            mid_mse = ((mid_acc / float(s_stems * n_samples)).float() / ma).mean()
            side_mse = ((side_acc / float(s_stems * n_samples)).float() / sa).mean()
            midside_loss = 0.5 * (mid_mse + side_mse)
            ctx.save_for_backward(pred_c, targ_c, mp, ma, sa)
            ctx.meta = (b, s_stems, n_samples, block)
            return wave_loss, midside_loss

        @staticmethod
        def backward(ctx, g_wave: torch.Tensor, g_ms: torch.Tensor):
            pred_c, targ_c, mp, ma, sa = ctx.saved_tensors
            b, s_stems, n_samples, block = ctx.meta
            dpred = torch.empty_like(pred_c)
            gw_t = (
                g_wave.float().contiguous()
                if g_wave is not None
                else pred_c.new_zeros(())
            )
            gms_t = (
                g_ms.float().contiguous()
                if g_ms is not None
                else pred_c.new_zeros(())
            )
            _triton_wave_midside_bwd_kernel[(b, triton.cdiv(n_samples, block))](
                pred_c, targ_c, mp, ma, sa, dpred, gw_t, gms_t, b, s_stems, n_samples, BLOCK=block, num_warps=4
            )
            return dpred, None, None, None, None

    # -------------------------------------------------------------------------
    # Multi-Tensor Fused Triton Prodigy Optimizer Kernels (2 launches total!)
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_prodigy_pass1_kernel(
        P_PTRS,
        G_PTRS,
        M_PTRS,
        V_PTRS,
        S_PTRS,
        P0_PTRS,
        N_ELEMS,
        P0_IS_ZERO,
        DECAYS,
        LR_ACTIVE,
        CHUNK_TIDX,
        CHUNK_OFF,
        STATS_PTR,
        BETA1,
        BETA2,
        BETA3,
        D_OLD,
        D_ALPHA_M,
        D_ALPHA_V,
        S_ALPHA,
        DECOUPLE: tl.constexpr,
        USE_BETA1: tl.constexpr,
        SLICE_P: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        cid = tl.program_id(0)
        t_idx = tl.load(CHUNK_TIDX + cid)
        off = tl.load(CHUNK_OFF + cid)
        n = tl.load(N_ELEMS + t_idx)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        p_ptr = tl.load(P_PTRS + t_idx).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(G_PTRS + t_idx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_PTRS + t_idx).to(tl.pointer_type(tl.float32))
        s_ptr = tl.load(S_PTRS + t_idx).to(tl.pointer_type(tl.float32))

        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)

        decay = tl.load(DECAYS + t_idx)
        if not DECOUPLE:
            if decay != 0.0:
                g = g + decay * p
                tl.store(g_ptr + offs, g, mask=mask)

        active = tl.load(LR_ACTIVE + t_idx) != 0
        if active:
            if USE_BETA1:
                m_ptr = tl.load(M_PTRS + t_idx).to(tl.pointer_type(tl.float32))
                m_val = tl.load(m_ptr + offs, mask=mask, other=0.0)
                m_val = m_val * BETA1 + g * D_ALPHA_M
                tl.store(m_ptr + offs, m_val, mask=mask)

            v_val = tl.load(v_ptr + offs, mask=mask, other=0.0)
            v_val = v_val * BETA2 + (g * g) * D_ALPHA_V
            tl.store(v_ptr + offs, v_val, mask=mask)

            p0_zero = tl.load(P0_IS_ZERO + t_idx) != 0
            if SLICE_P == 1:
                if p0_zero:
                    p0 = tl.zeros([BLOCK], dtype=tl.float32)
                else:
                    p0_ptr = tl.load(P0_PTRS + t_idx).to(tl.pointer_type(tl.float32))
                    p0 = tl.load(p0_ptr + offs, mask=mask, other=0.0)
                dot_blk = tl.sum(tl.where(mask, g * (p0 - p), 0.0).to(tl.float64), axis=0)
                s_val = tl.load(s_ptr + offs, mask=mask, other=0.0)
                s_val = s_val * BETA3 + g * S_ALPHA
                tl.store(s_ptr + offs, s_val, mask=mask)
                abs_blk = tl.sum(tl.where(mask, tl.abs(s_val), 0.0).to(tl.float64), axis=0)
            else:
                smask = mask & ((offs % SLICE_P) == 0)
                s_offs = offs // SLICE_P
                if p0_zero:
                    p0 = tl.zeros([BLOCK], dtype=tl.float32)
                else:
                    p0_ptr = tl.load(P0_PTRS + t_idx).to(tl.pointer_type(tl.float32))
                    p0 = tl.load(p0_ptr + s_offs, mask=smask, other=0.0)
                dot_blk = tl.sum(tl.where(smask, g * (p0 - p), 0.0).to(tl.float64), axis=0)
                s_val = tl.load(s_ptr + s_offs, mask=smask, other=0.0)
                s_val = s_val * BETA3 + g * S_ALPHA
                tl.store(s_ptr + s_offs, s_val, mask=smask)
                abs_blk = tl.sum(tl.where(smask, tl.abs(s_val), 0.0).to(tl.float64), axis=0)

            tl.atomic_add(STATS_PTR + 0, dot_blk)
            tl.atomic_add(STATS_PTR + 1, abs_blk)

    @triton.jit
    def _triton_prodigy_pass2_kernel(
        P_PTRS,
        G_PTRS,
        M_PTRS,
        V_PTRS,
        N_ELEMS,
        DECAYS,
        EPS_ARR,
        CHUNK_TIDX,
        CHUNK_OFF,
        D_NEW,
        DLR,
        DECOUPLE: tl.constexpr,
        USE_BETA1: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        cid = tl.program_id(0)
        t_idx = tl.load(CHUNK_TIDX + cid)
        off = tl.load(CHUNK_OFF + cid)
        n = tl.load(N_ELEMS + t_idx)
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n

        p_ptr = tl.load(P_PTRS + t_idx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_PTRS + t_idx).to(tl.pointer_type(tl.float32))
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        eps = tl.load(EPS_ARR + t_idx)
        denom = tl.math.sqrt(v) + D_NEW * eps

        if DECOUPLE:
            decay = tl.load(DECAYS + t_idx)
            if decay != 0.0:
                p = p + p * (-decay * DLR)

        if USE_BETA1:
            m_ptr = tl.load(M_PTRS + t_idx).to(tl.pointer_type(tl.float32))
            m_val = tl.load(m_ptr + offs, mask=mask, other=0.0)
            p = p - DLR * (m_val / denom)
        else:
            g_ptr = tl.load(G_PTRS + t_idx).to(tl.pointer_type(tl.float32))
            g_val = tl.load(g_ptr + offs, mask=mask, other=0.0)
            p = p - (DLR * D_NEW) * (g_val / denom)

        tl.store(p_ptr + offs, p, mask=mask)


# High-level dispatch wrappers (Triton when enabled on CUDA, exact PyTorch fallback otherwise)
def triton_rms_norm(
    x: torch.Tensor,
    norm: nn.RMSNorm,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_dtype = out_dtype if out_dtype is not None else torch.promote_types(x.dtype, norm.weight.dtype)
    if _triton_enabled(x) and x.shape[-1] <= 4096:
        eps = _rms_norm_eps(x.dtype, norm.weight.dtype, norm.eps)
        return _TritonRMSNormFn.apply(x, norm.weight, eps, target_dtype)
    y = norm(x)
    return y.to(dtype=target_dtype) if out_dtype is not None and y.dtype != target_dtype else y


def triton_pass_rms_norm(
    x: torch.Tensor,
    norm: nn.RMSNorm,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_dtype = out_dtype if out_dtype is not None else torch.promote_types(x.dtype, norm.weight.dtype)
    if _triton_enabled(x) and x.shape[-1] <= 4096:
        eps = _rms_norm_eps(x.dtype, norm.weight.dtype, norm.eps)
        return _TritonPassRMSNormFn.apply(x, norm.weight, eps, target_dtype)
    y = norm(x)
    if out_dtype is not None and y.dtype != target_dtype:
        y = y.to(dtype=target_dtype)
    return x, y


def triton_add_rms_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    norm: nn.RMSNorm,
    out_dtype: torch.dtype | None = None,
    keep: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_dtype = out_dtype if out_dtype is not None else torch.promote_types(x.dtype, norm.weight.dtype)
    if _triton_enabled(x) and x.shape[-1] <= 4096:
        eps = _rms_norm_eps(x.dtype, norm.weight.dtype, norm.eps)
        return _TritonAddRMSNormFn.apply(x, delta, norm.weight, eps, target_dtype, keep)
    x_mid = x + delta
    y = norm(x_mid)
    if out_dtype is not None and y.dtype != target_dtype:
        y = y.to(dtype=target_dtype)
    if keep is None:
        return x_mid, y
    if isinstance(keep, torch.Tensor):
        keep_b = keep.reshape(-1, 1, 1, 1)
        b_sz = keep_b.shape[0]
        x4 = x.reshape(b_sz, -1, x.shape[-2], x.shape[-1])
        d4 = delta.reshape_as(x4)
        return (x4 + d4 * keep_b).reshape_as(x_mid), y
    return x + delta * keep, y


def triton_swiglu(x: torch.Tensor) -> torch.Tensor:
    if _triton_enabled(x):
        return _TritonGatedActFn.apply(x, False)
    gate, val = x.chunk(2, dim=-1)
    return F.silu(gate) * val


def triton_geglu(x: torch.Tensor) -> torch.Tensor:
    if _triton_enabled(x):
        return _TritonGatedActFn.apply(x, True)
    gate, val = x.chunk(2, dim=-1)
    return F.gelu(gate) * val


def triton_mixed_add(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    if _triton_enabled(x) and x.shape[-1] <= 4096:
        return _TritonMixedAddFn.apply(x, delta)
    return x + delta


def triton_scaled_add(
    x: torch.Tensor,
    delta: torch.Tensor,
    keep: torch.Tensor | float | None = None,
) -> torch.Tensor:
    if _triton_enabled(x) and x.shape[-1] <= 4096:
        return _TritonScaledAddFn.apply(x, delta, keep)
    if keep is None:
        return x + delta
    if isinstance(keep, torch.Tensor):
        keep_b = keep.reshape(-1, 1, 1, 1)
        b_sz = keep_b.shape[0]
        x4 = x.reshape(b_sz, -1, x.shape[-2], x.shape[-1])
        d4 = delta.reshape_as(x4)
        return (x4 + d4 * keep_b).reshape_as(x)
    return x + delta * keep


def triton_drop_path_merge(
    h: torch.Tensor,
    out: torch.Tensor,
    keep: torch.Tensor | float,
    permute_out: bool = False,
) -> torch.Tensor:
    if _triton_enabled(h) and h.shape[-1] <= 4096:
        return _TritonDropPathMergeFn.apply(h, out, keep, permute_out)
    if permute_out:
        out = out.permute(0, 2, 1, 3)
    return h + (out - h) * keep


def triton_dwconv1d_cl(
    x: torch.Tensor,
    conv: nn.Conv1d,
    frame_mask: torch.Tensor | None = None,
    apply_silu: bool = False,
    residual: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_dtype = out_dtype if out_dtype is not None else x.dtype
    if (
        _triton_enabled(x)
        and conv.groups == conv.in_channels == conv.out_channels
        and conv.stride == (1,)
        and conv.dilation == (1,)
        and conv.bias is not None
        and conv.kernel_size[0] % 2 == 1
        and conv.padding[0] == conv.kernel_size[0] // 2
    ):
        return _TritonDWConv1dCLFn.apply(
            x, conv.weight, conv.bias, frame_mask, apply_silu, residual, target_dtype
        )
    conv_in = x * frame_mask.to(dtype=x.dtype).unsqueeze(-1) if frame_mask is not None else x
    h = conv(conv_in.transpose(1, 2)).transpose(1, 2)
    if apply_silu:
        h = F.silu(h)
    if residual:
        h = x + h
    return h


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10_000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}.")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("_cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0), persistent=False)

    def _get_cos_sin(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not torch.compiler.is_compiling()
            and self._cached_len >= seq_len
            and self._cos_cached.device == device
            and self._cos_cached.dtype == dtype
        ):
            return (
                self._cos_cached[:, :, :seq_len, :],
                self._sin_cached[:, :, :seq_len, :],
            )
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(
            positions, self.inv_freq.to(device=device, dtype=torch.float32)
        )
        cos = freqs.cos().to(dtype=dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype=dtype)[None, None, :, :]
        if not torch.compiler.is_compiling():
            self._cos_cached = cos
            self._sin_cached = sin
            self._cached_len = seq_len
        return cos, sin

    def _get_cos_sin_2d(
        self,
        seq_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self._get_cos_sin(seq_len, device, torch.float32)
        return cos[0, 0].contiguous(), sin[0, 0].contiguous()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Standard RoPE rotation R_i on q, k of shape [B, H, L, head_dim]
        cos, sin = self._get_cos_sin(q.shape[2], q.device, q.dtype)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q_rot = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
        k_rot = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)
        return q_rot, k_rot


class GatedRoPEBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        ffn_mult: float = 3.0,
        rope_base: float = 10_000.0,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout
        ffn_hidden = max(64, int(round(dim * ffn_mult / 64.0)) * 64)

        self.attn_norm = nn.RMSNorm(dim)
        self.qkvg_proj = nn.Linear(dim, dim * 4, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, base=rope_base)
        self.attn_out = nn.Linear(dim, dim, bias=False)

        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn_in = nn.Linear(dim, ffn_hidden * 2, bias=False)
        self.ffn_out = nn.Linear(ffn_hidden, dim, bias=False)

        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._init_weights(residual_scale)

    def _init_weights(self, residual_scale: float) -> None:
        in_std = 1.0 / math.sqrt(self.dim)
        for proj in (self.qkvg_proj, self.ffn_in):
            nn.init.normal_(proj.weight, std=in_std)
        nn.init.normal_(self.attn_out.weight, std=in_std * residual_scale)
        ffn_out_std = (1.0 / math.sqrt(self.ffn_out.in_features)) * residual_scale
        nn.init.normal_(self.ffn_out.weight, std=ffn_out_std)

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor | None = None,
        drop_keep: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """`key_mask`: optional `[batch_eff, seq_len]` (1 = real token). Padded tokens are
        excluded as attention keys; their own outputs are unspecified."""
        batch_eff, seq_len, dim = x.shape

        if _triton_enabled(x) and dim <= 4096:
            compute_dtype = _autocast_compute_dtype(x)
            x_pass, h = triton_pass_rms_norm(x, self.attn_norm, out_dtype=compute_dtype)
            qkvg = self.qkvg_proj(h)
            cos_2d, sin_2d = self.rope._get_cos_sin_2d(seq_len, qkvg.device)
            attn_p = self.dropout if self.training else 0.0
            qk_eps = _rms_norm_eps(qkvg.dtype, self.q_norm.weight.dtype, self.q_norm.eps)

            if (
                attn_p == 0.0
                and qkvg.dtype in (torch.bfloat16, torch.float16)
                and self.head_dim in (32, 64)
            ):
                attn = _TritonMegaGatedRoPEAttnFn.apply(
                    qkvg,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos_2d,
                    sin_2d,
                    key_mask,
                    self.num_heads,
                    qk_eps,
                )
            else:
                q, k, v, attn_gate = _TritonQKVGPrepFn.apply(
                    qkvg,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos_2d,
                    sin_2d,
                    self.num_heads,
                    qk_eps,
                    compute_dtype,
                )
                attn_mask = (
                    key_mask.to(dtype=torch.bool)[:, None, None, :]
                    if key_mask is not None
                    else None
                )
                attn_raw = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    dropout_p=attn_p,
                )
                attn = _TritonAttnTransposeGateFn.apply(attn_raw, attn_gate)

            attn_delta = self.drop(self.attn_out(attn))
            x_kept, h = triton_add_rms_norm(
                x_pass,
                attn_delta,
                self.ffn_norm,
                out_dtype=compute_dtype,
                keep=drop_keep,
            )
            ffn = triton_swiglu(self.ffn_in(h))
            ffn_delta = self.drop(self.ffn_out(self.drop(ffn)))
            return triton_scaled_add(x_kept, ffn_delta, drop_keep)

        x_orig = x if drop_keep is not None else None
        h = self.attn_norm(x)
        q, k, v, attn_gate = self.qkvg_proj(h).chunk(4, dim=-1)
        q = self.q_norm(
            q.reshape(batch_eff, seq_len, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            k.reshape(batch_eff, seq_len, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        v = v.reshape(batch_eff, seq_len, self.num_heads, self.head_dim).transpose(
            1, 2
        )
        q, k = self.rope(q, k)

        attn_p = self.dropout if self.training else 0.0
        attn_mask = None
        if key_mask is not None:
            attn_mask = key_mask.to(dtype=torch.bool)[:, None, None, :]
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=attn_p,
        )
        attn = attn.transpose(1, 2).reshape(batch_eff, seq_len, dim)
        attn = attn * torch.sigmoid(attn_gate)
        x = x + self.drop(self.attn_out(attn))

        h = self.ffn_norm(x)
        ffn_gate, ffn_val = self.ffn_in(h).chunk(2, dim=-1)
        ffn = F.silu(ffn_gate) * ffn_val
        x = x + self.drop(self.ffn_out(self.drop(ffn)))
        if x_orig is not None:
            if isinstance(drop_keep, torch.Tensor) and drop_keep.ndim > x.ndim:
                bsz = drop_keep.shape[0]
                keep_v = drop_keep.reshape(bsz, 1, 1, 1)
                x = (
                    x_orig.reshape(bsz, -1, seq_len, dim)
                    + (x - x_orig).reshape(bsz, -1, seq_len, dim) * keep_v
                ).reshape_as(x)
            else:
                x = x_orig + (x - x_orig) * drop_keep
        return x


class ConvNeXtV2TemporalMixer(nn.Module):
    """SubRoFormer ConvNeXt-V2-style local temporal mixer with RMSNorm, SwiGLU gating,
    and Global Response Normalization (GRN) applied per subband at the fine frame rate.
    Expects [B * bands, frames, dim].
    """

    def __init__(
        self,
        dim: int,
        ffn_mult: float = 2.0,
        kernel_size: int = 7,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        hidden_dim = max(64, int(round(dim * ffn_mult / 64.0)) * 64)
        self.dwconv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.norm = nn.RMSNorm(dim)
        self.pw_in = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.grn_gamma = nn.Parameter(torch.zeros(hidden_dim))
        self.grn_beta = nn.Parameter(torch.zeros(hidden_dim))
        self.pw_out = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.zeros_(self.dwconv.bias)
        nn.init.normal_(self.pw_in.weight, std=1.0 / math.sqrt(dim))
        nn.init.normal_(
            self.pw_out.weight,
            std=(1.0 / math.sqrt(hidden_dim)) * residual_scale,
        )

    def forward(
        self,
        x: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`frame_mask`: optional `[B * bands, frames]` (1 = real frame). Padded frames
        are zeroed before the depthwise conv (so they act like zero padding for the
        real frames next to them) and excluded from the GRN time statistic."""
        if _triton_enabled(x) and x.shape[-1] <= 4096:
            compute_dtype = _autocast_compute_dtype(x)
            h = triton_dwconv1d_cl(
                x,
                self.dwconv,
                frame_mask=frame_mask,
                apply_silu=False,
                residual=False,
                out_dtype=compute_dtype,
            )
            h = triton_rms_norm(h, self.norm, out_dtype=compute_dtype)
            gv = self.pw_in(h)
            h = _TritonSwiGLUGRNFn.apply(
                gv, self.grn_gamma, self.grn_beta, frame_mask
            )
            delta = self.drop(self.pw_out(self.drop(h)))
            return triton_mixed_add(x, delta)

        conv_in = x
        if frame_mask is not None:
            conv_in = x * frame_mask.to(dtype=x.dtype).unsqueeze(-1)
        h = self.dwconv(conv_in.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        gate, val = self.pw_in(h).chunk(2, dim=-1)
        h = F.silu(gate) * val
        if frame_mask is None:
            gx = h.float().square().mean(dim=1, keepdim=True).add(1e-6).sqrt()
        else:
            m = frame_mask.float().unsqueeze(-1)
            gx = (
                (h.float().square() * m).sum(dim=1, keepdim=True)
                / m.sum(dim=1, keepdim=True).clamp_min(1.0)
            ).add(1e-6).sqrt()
        nx = (gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)).to(dtype=h.dtype)
        h = h + self.grn_gamma.to(dtype=h.dtype) * (h * nx) + self.grn_beta.to(
            dtype=h.dtype
        )
        return x + self.drop(self.pw_out(self.drop(h)))


class FineRateBoundaryBlock(nn.Module):
    """SubRoFormer fine-rate boundary block (PreBlock / PostBlock, Section IV-A.1 & IV-A.4):
    ConvNeXt-V2 temporal mixer with RMSNorm + SwiGLU gating -> fine-rate temporal
    RoPE Transformer layer -> fine-rate subband RoPE Transformer layer.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        ffn_mult: float = 3.0,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.temporal_mixer = ConvNeXtV2TemporalMixer(
            dim=dim,
            ffn_mult=min(2.0, ffn_mult),
            kernel_size=7,
            dropout=dropout,
            residual_scale=residual_scale,
        )
        self.time_layer = GatedRoPEBlock(
            dim=dim,
            num_heads=num_heads,
            ffn_mult=ffn_mult,
            rope_base=10_000.0,
            dropout=dropout,
            residual_scale=residual_scale,
        )
        self.freq_layer = GatedRoPEBlock(
            dim=dim,
            num_heads=num_heads,
            ffn_mult=ffn_mult,
            rope_base=1_000.0,
            dropout=dropout,
            residual_scale=residual_scale,
        )
        self._compiled = False

    def compile_layers(self, mode: str = "default") -> None:
        self.temporal_mixer.compile(mode=mode, dynamic=False)
        self.time_layer.compile(mode=mode, dynamic=False)
        self.freq_layer.compile(mode=mode, dynamic=False)
        self._compiled = True

    @staticmethod
    def _run_unit(
        module: nn.Module,
        x: torch.Tensor,
        use_checkpoint: bool,
        mask: torch.Tensor | None = None,
        drop_keep: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        # Only pass optional args when present so compiled graphs stay clean.
        if drop_keep is not None:
            args: tuple = (x, mask, drop_keep)
        elif mask is not None:
            args = (x, mask)
        else:
            args = (x,)
        if not use_checkpoint:
            return module(*args)
        return checkpoint(module, *args, use_reentrant=False)

    def forward(
        self,
        x: torch.Tensor,
        should_checkpoint: bool = False,
        keep_t: torch.Tensor | float | None = None,
        keep_f: torch.Tensor | float | None = None,
        t_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`t_mask`: optional `[B * bands, frames]` (1 = real frame)."""
        batch, frames, bands, dim = x.shape
        fuse_dp = _triton_enabled(x) and not self._compiled and dim <= 4096
        t_in = x.permute(0, 2, 1, 3).reshape(batch * bands, frames, dim)
        t_mixed = self._run_unit(
            self.temporal_mixer, t_in, should_checkpoint, t_mask
        )
        x_mixed = t_mixed.reshape(batch, bands, frames, dim).permute(0, 2, 1, 3)

        if keep_t is not None and isinstance(keep_t, float) and keep_t == 0.0:
            x = x_mixed
        elif fuse_dp:
            t_out = self._run_unit(
                self.time_layer, t_mixed, should_checkpoint, t_mask, keep_t
            )
            x = t_out.reshape(batch, bands, frames, dim).permute(0, 2, 1, 3)
        else:
            t_out = self._run_unit(self.time_layer, t_mixed, should_checkpoint, t_mask)
            t_out = t_out.reshape(batch, bands, frames, dim).permute(0, 2, 1, 3)
            x = t_out if keep_t is None else x_mixed + (t_out - x_mixed) * keep_t

        if keep_f is not None and isinstance(keep_f, float) and keep_f == 0.0:
            return x
        f_in = x.reshape(batch * frames, bands, dim)
        if fuse_dp:
            f_out = self._run_unit(
                self.freq_layer, f_in, should_checkpoint, None, keep_f
            )
            return f_out.reshape(batch, frames, bands, dim)
        f_out = self._run_unit(self.freq_layer, f_in, should_checkpoint)
        f_out = f_out.reshape(batch, frames, bands, dim)
        return f_out if keep_f is None else x + (f_out - x) * keep_f


class GEGLUFusion(nn.Module):
    """Orthogonal Discrepancy GEGLU Gated Residual Fusion Module:
    Projects normalized fine-rate skip features X' onto the subspace orthogonal
    to the normalized axial representation Y' in fp32 before gated fusion:
        S = RMSNorm(X'),  C = RMSNorm(Y')
        S_ortho = S - <S, C_hat> C_hat
        Y = Concat(S_ortho, C)
        Y_fuse = Y' + W_o(GELU(W_g Y) * W_v Y)
    Preserves the |sin(theta)| discrepancy magnitude while stripping components
    already captured by Y', so PostBlock focuses on unexplained fine-rate features.
    """

    def __init__(
        self,
        dim: int,
        ffn_mult: float = 2.0,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        hidden_dim = max(64, int(round(dim * ffn_mult / 64.0)) * 64)
        self.skip_norm = nn.RMSNorm(dim)
        self.coarse_norm = nn.RMSNorm(dim)
        self.wgv = nn.Linear(dim * 2, hidden_dim * 2, bias=False)
        self.wo = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.normal_(self.wgv.weight, std=1.0 / math.sqrt(dim * 2))
        nn.init.normal_(
            self.wo.weight,
            std=(1.0 / math.sqrt(hidden_dim)) * residual_scale,
        )

    def forward(
        self,
        x_skip: torch.Tensor,
        y_coarse: torch.Tensor,
    ) -> torch.Tensor:
        if _triton_enabled(x_skip) and x_skip.shape[-1] <= 4096:
            compute_dtype = _autocast_compute_dtype(x_skip)
            eps_norm = _rms_norm_eps(
                x_skip.dtype, self.skip_norm.weight.dtype, self.skip_norm.eps
            )
            y_cat = _TritonOrthoRMSNormCatFn.apply(
                x_skip,
                y_coarse,
                self.skip_norm.weight,
                self.coarse_norm.weight,
                eps_norm,
                compute_dtype,
            )
            gated = triton_geglu(self.wgv(y_cat))
            delta = self.drop(self.wo(self.drop(gated)))
            return triton_mixed_add(y_coarse, delta)

        s_f = self.skip_norm(x_skip).float()
        c = self.coarse_norm(y_coarse)
        c_dir = F.normalize(c.float(), dim=-1, eps=1e-6)
        s_ortho = (
            s_f - (s_f * c_dir).sum(dim=-1, keepdim=True) * c_dir
        ).to(dtype=c.dtype)
        y_cat = torch.cat((s_ortho, c), dim=-1)
        wg, wv = self.wgv(y_cat).chunk(2, dim=-1)
        gated = F.gelu(wg) * wv
        return y_coarse + self.drop(self.wo(self.drop(gated)))


class DualPathEncoder(nn.Module):
    """Residual SubRoFormer Separator Backbone (unpatched fine-rate axial stack):
    1. Fine-rate PreBlock (ConvNeXt-V2 temporal mixer + fine-rate time & subband RoPE blocks)
       producing fine-rate skip representation X'.
    2. Stacked fine-rate axial RoFormer blocks alternating subband-axis B_l and
       temporal-axis T_l attention (Eq. 15: H^(l) = T_l(B_l(H^(l-1)))).
    3. GEGLUFusion (Eq. 16) combining axial context Y' and fine-rate skip X'.
    4. Fine-rate PostBlock symmetric to PreBlock + terminal RMSNorm.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.depth = config.depth
        self.drop_path = config.drop_path
        total_axial_pairs = config.depth + 2
        res_scale = 1.0 / math.sqrt(2.0 * total_axial_pairs)

        self.pre_block = FineRateBoundaryBlock(
            dim=config.dim,
            num_heads=config.num_heads,
            ffn_mult=config.ffn_mult,
            dropout=config.dropout,
            residual_scale=res_scale,
        )

        # Central fine-rate axial RoFormer blocks: H^(l) = T_l(B_l(H^(l-1)))
        self.freq_layers = nn.ModuleList(
            GatedRoPEBlock(
                dim=config.dim,
                num_heads=config.num_heads,
                ffn_mult=config.ffn_mult,
                rope_base=1_000.0,
                dropout=config.dropout,
                residual_scale=res_scale,
            )
            for _ in range(config.depth)
        )
        self.time_layers = nn.ModuleList(
            GatedRoPEBlock(
                dim=config.dim,
                num_heads=config.num_heads,
                ffn_mult=config.ffn_mult,
                rope_base=10_000.0,
                dropout=config.dropout,
                residual_scale=res_scale,
            )
            for _ in range(config.depth)
        )

        self.geglu_fusion = GEGLUFusion(
            dim=config.dim,
            ffn_mult=min(2.0, config.ffn_mult),
            dropout=config.dropout,
            residual_scale=res_scale,
        )
        self.post_block = FineRateBoundaryBlock(
            dim=config.dim,
            num_heads=config.num_heads,
            ffn_mult=config.ffn_mult,
            dropout=config.dropout,
            residual_scale=res_scale,
        )
        self.output_norm = nn.RMSNorm(config.dim)
        self.use_checkpoint = config.use_checkpoint
        self._compiled = False

    def compile_layers(self, mode: str = "default") -> None:
        self.pre_block.compile_layers(mode=mode)
        for unit in (*self.freq_layers, *self.time_layers):
            unit.compile(mode=mode, dynamic=False)
        self.geglu_fusion.compile(mode=mode, dynamic=False)
        self.post_block.compile_layers(mode=mode)
        self._compiled = True

    @staticmethod
    def _run_module(
        module: nn.Module,
        x: torch.Tensor,
        use_checkpoint: bool,
        mask: torch.Tensor | None = None,
        drop_keep: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        if drop_keep is not None:
            args: tuple = (x, mask, drop_keep)
        elif mask is not None:
            args = (x, mask)
        else:
            args = (x,)
        if not use_checkpoint:
            return module(*args)
        return checkpoint(module, *args, use_reentrant=False)

    def _drop_keep_mask(
        self,
        batch: int,
        drop_prob: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | float | None:
        if not self.training or drop_prob <= 0.0:
            return None
        keep_prob = 1.0 - drop_prob
        if batch == 1 and not torch.compiler.is_compiling():
            return 0.0 if random.random() < drop_prob else (1.0 / keep_prob)
        mask_cpu = torch.rand(batch, 1, 1, 1) < keep_prob
        if not torch.compiler.is_compiling():
            if not bool(mask_cpu.any()):
                return 0.0
            if bool(mask_cpu.all()):
                return 1.0 / keep_prob
        mask = mask_cpu.to(device=device, dtype=dtype, non_blocking=True)
        return mask / keep_prob

    def forward(
        self,
        x: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`frame_mask`: optional `[B, frames]` (1 = real frame). Padded frames are
        excluded from time attention keys and from the boundary blocks' temporal
        conv / GRN statistics. Outputs at padded frames are unspecified."""
        batch, frames, bands, dim = x.shape
        t_mask = None
        if frame_mask is not None:
            if frame_mask.shape != (batch, frames):
                raise ValueError(
                    f"frame_mask must be [B, T] = {(batch, frames)}, "
                    f"got {tuple(frame_mask.shape)}."
                )
            t_mask = (
                frame_mask.to(device=x.device, dtype=torch.bool)[:, None, :]
                .expand(batch, bands, frames)
                .reshape(batch * bands, frames)
            )
        # Keep the residual stream in fp32 even under bf16/fp16 autocast so
        # fine-grained multi-layer refinements never suffer low-bit swamping
        # while Linear/Conv/SDPA layers still run in fast autocast compute dtype.
        x = x.float()
        should_checkpoint = (
            self.use_checkpoint and torch.is_grad_enabled() and x.requires_grad
        )
        total_blocks = max(1, 2 * (self.depth + 2) - 1)

        # 1. Fine-rate PreBlock -> retains fine-rate skip representation X'
        keep_pre_t = self._drop_keep_mask(
            batch, 0.0, x.device, x.dtype
        )
        keep_pre_f = self._drop_keep_mask(
            batch, self.drop_path * 1.0 / total_blocks, x.device, x.dtype
        )
        x_fine_skip = self.pre_block(
            x,
            should_checkpoint=should_checkpoint,
            keep_t=keep_pre_t,
            keep_f=keep_pre_f,
            t_mask=t_mask,
        )

        # 2. Unpatched fine-rate axial RoFormer stack: H^(l) = T_l(B_l(H^(l-1)))
        h = x_fine_skip
        fuse_dp = _triton_enabled(h) and not self._compiled and dim <= 4096
        for layer_idx, (freq_layer, time_layer) in enumerate(
            zip(self.freq_layers, self.time_layers)
        ):
            block_offset = 2 * (layer_idx + 1)
            p_freq = self.drop_path * block_offset / total_blocks
            keep_f = self._drop_keep_mask(batch, p_freq, h.device, h.dtype)
            if not (isinstance(keep_f, float) and keep_f == 0.0):
                freq_in = h.reshape(batch * frames, bands, dim)
                if fuse_dp:
                    h = self._run_module(
                        freq_layer, freq_in, should_checkpoint, None, keep_f
                    ).reshape(batch, frames, bands, dim)
                else:
                    freq_out = self._run_module(
                        freq_layer, freq_in, should_checkpoint
                    ).reshape(batch, frames, bands, dim)
                    h = freq_out if keep_f is None else h + (freq_out - h) * keep_f

            p_time = self.drop_path * (block_offset + 1) / total_blocks
            keep_t = self._drop_keep_mask(batch, p_time, h.device, h.dtype)
            if not (isinstance(keep_t, float) and keep_t == 0.0):
                time_in = h.permute(0, 2, 1, 3).reshape(
                    batch * bands, frames, dim
                )
                if fuse_dp:
                    h = (
                        self._run_module(
                            time_layer, time_in, should_checkpoint, t_mask, keep_t
                        )
                        .reshape(batch, bands, frames, dim)
                        .permute(0, 2, 1, 3)
                    )
                else:
                    time_out = (
                        self._run_module(
                            time_layer, time_in, should_checkpoint, t_mask
                        )
                        .reshape(batch, bands, frames, dim)
                        .permute(0, 2, 1, 3)
                    )
                    h = time_out if keep_t is None else h + (time_out - h) * keep_t

        # 3. GEGLU Gated Residual Fusion (Eq. 16)
        if should_checkpoint:
            y_fused = checkpoint(
                self.geglu_fusion,
                x_fine_skip,
                h,
                use_reentrant=False,
            )
        else:
            y_fused = self.geglu_fusion(x_fine_skip, h)

        # 4. Fine-rate PostBlock + terminal RMSNorm
        post_offset = 2 * (self.depth + 1)
        keep_post_t = self._drop_keep_mask(
            batch,
            self.drop_path * post_offset / total_blocks,
            y_fused.device,
            y_fused.dtype,
        )
        keep_post_f = self._drop_keep_mask(
            batch,
            self.drop_path * (post_offset + 1) / total_blocks,
            y_fused.device,
            y_fused.dtype,
        )
        u = self.post_block(
            y_fused,
            should_checkpoint=should_checkpoint,
            keep_t=keep_post_t,
            keep_f=keep_post_f,
            t_mask=t_mask,
        )
        return triton_rms_norm(u, self.output_norm)


class BandInputGroup(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[tuple[int, int, torch.Tensor]],
        band_ids: Sequence[int],
        bucket_width: int,
    ):
        super().__init__()
        self.bucket_width = bucket_width
        self.feature_width = bucket_width * config.audio_channels * 2
        self.num_group_bands = len(band_ids)

        self.register_buffer(
            "band_ids", torch.tensor(band_ids, dtype=torch.long), persistent=False
        )
        freq_indices = torch.zeros(
            self.num_group_bands, bucket_width, dtype=torch.long
        )
        bin_mask = torch.zeros(
            self.num_group_bands, bucket_width, dtype=torch.float32
        )
        inv_bins = torch.empty(self.num_group_bands, dtype=torch.float32)

        for local_index, band_id in enumerate(band_ids):
            start, end, _weights = bands[band_id]
            width = end - start
            if width <= 0 or width > bucket_width:
                raise ValueError(
                    f"Band {band_id} width {width} does not fit bucket width {bucket_width}."
                )
            freq_indices[local_index, :width] = torch.arange(
                start, end, dtype=torch.long
            )
            bin_mask[local_index, :width] = 1.0
            inv_bins[local_index] = 1.0 / float(width)

        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.register_buffer("bin_mask", bin_mask, persistent=False)
        self.register_buffer("inv_bins", inv_bins, persistent=False)

        self.gamma = nn.Parameter(
            torch.ones(self.num_group_bands, self.feature_width)
        )
        self.weight = nn.Parameter(
            torch.empty(self.num_group_bands, self.feature_width, config.dim)
        )
        self.bias = nn.Parameter(
            torch.zeros(self.num_group_bands, config.dim)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = math.sqrt(6.0 / (self.feature_width + self.weight.shape[-1]))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.ones_(self.gamma)
        nn.init.zeros_(self.bias)

    def forward(
        self,
        real_imag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if _triton_enabled(real_imag) and not real_imag.requires_grad:
            batch, frames = real_imag.shape[0], real_imag.shape[1]
            feat_nbt, mean_square, spatial_cues = _TritonBandInputFeaturesFn.apply(
                real_imag,
                self.freq_indices,
                self.bin_mask,
                self.inv_bins,
                self.gamma,
            )
            with torch.amp.autocast(device_type="cuda", enabled=False):
                tokens_nbt = torch.bmm(feat_nbt.float(), self.weight.float())
                tokens = _TritonNBTBiasActFn.apply(
                    tokens_nbt, self.bias.float(), batch, frames, False
                )
            return tokens, mean_square, spatial_cues

        # Compute normalization and quadratic stereo spatial cues in fp32
        mask = self.bin_mask[None, None, :, :, None, None]
        gathered = real_imag[:, :, self.freq_indices].float() * mask

        # Quadratic stereo spatial features per (B, T, band): Mid/Side ratio & L/R coherence
        left_r = gathered[..., 0, 0]
        left_i = gathered[..., 0, 1]
        right_r = gathered[..., 1, 0]
        right_i = gathered[..., 1, 1]

        inv_bins = self.inv_bins[None, None, :]
        left_pow = (left_r.square() + left_i.square()).sum(dim=-1)
        right_pow = (right_r.square() + right_i.square()).sum(dim=-1)
        cross_r = (left_r * right_r + left_i * right_i).sum(dim=-1)
        cross_i = (left_i * right_r - left_r * right_i).sum(dim=-1)

        total_pow = left_pow + right_pow
        mid_pow = (0.25 * inv_bins) * (total_pow + 2.0 * cross_r).clamp_min(0.0)
        side_pow = (0.25 * inv_bins) * (total_pow - 2.0 * cross_r).clamp_min(0.0)
        ms_log_ratio = (0.5 * torch.log((mid_pow + 1e-14) / (side_pow + 1e-14))).clamp(
            -14.0, 14.0
        )

        # Avoid left_pow * right_pow fp32 underflow on quiet bands by taking sqrt first.
        coh_denom = (
            left_pow.clamp_min(0.0).sqrt() * right_pow.clamp_min(0.0).sqrt() + 1e-14
        )
        coh_real = (cross_r / coh_denom).clamp(-1.0, 1.0)
        coh_imag = (cross_i / coh_denom).clamp(-1.0, 1.0)
        spatial_cues = torch.stack((ms_log_ratio, coh_real, coh_imag), dim=-1)

        features = gathered.reshape(
            gathered.shape[0],
            gathered.shape[1],
            self.num_group_bands,
            self.feature_width,
        )
        mean_square = ((0.25 * inv_bins) * total_pow).unsqueeze(-1)
        features = features * torch.rsqrt(mean_square + 1e-14)
        features = features * self.gamma[None, None].float()

        # Keep the token projection in fp32 so the residual stream enters the
        # encoder without bf16 quantization loss.
        device_type = features.device.type
        no_autocast = (
            torch.amp.autocast(device_type=device_type, enabled=False)
            if device_type == "cuda"
            else contextlib.nullcontext()
        )
        with no_autocast:
            tokens = torch.einsum(
                "btni,nid->btnd", features.float(), self.weight.float()
            ) + self.bias.float()
        return tokens, mean_square.squeeze(-1), spatial_cues


class BandSplit(nn.Module):
    SPATIAL_ENERGY_DIM = 5
    LOCAL_ANCHOR_FRAMES = 173  # ~2.0s @ hop=512, sr=44.1kHz (sliding-window consistent)

    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[tuple[int, int, torch.Tensor]],
    ):
        super().__init__()
        self.dim = config.dim
        self.num_bands = len(bands)
        grouped_ids: dict[int, list[int]] = {}
        for band_id, (start, end, _weights) in enumerate(bands):
            bucket_width = _select_bucket_width(end - start)
            grouped_ids.setdefault(bucket_width, []).append(band_id)

        self.groups = nn.ModuleList(
            BandInputGroup(config, bands, ids, bucket_width)
            for bucket_width, ids in sorted(grouped_ids.items())
        )

        freq_bins = config.n_fft // 2 + 1
        metadata = []
        for start, end, weights in bands:
            bins = torch.arange(start, end, dtype=torch.float32)
            center = float((bins * weights).sum() / weights.sum().clamp_min(1e-8))
            width = end - start
            center_hz = center * config.sample_rate / config.n_fft
            width_hz = width * config.sample_rate / config.n_fft
            metadata.append(
                (
                    math.log1p(center_hz) / math.log1p(config.sample_rate / 2),
                    math.log1p(width_hz) / math.log1p(config.sample_rate / 2),
                    start / max(1, freq_bins - 1),
                    (end - 1) / max(1, freq_bins - 1),
                )
            )
        self.register_buffer(
            "band_metadata",
            torch.tensor(metadata, dtype=torch.float32),
            persistent=False,
        )
        self.metadata_proj = nn.Sequential(
            nn.Linear(4, config.dim),
            nn.SiLU(),
            nn.Linear(config.dim, config.dim, bias=False),
        )
        nn.init.normal_(self.metadata_proj[-1].weight, std=0.01)

        cue_hidden = 32
        self.cue_fc1_w = nn.Parameter(
            torch.empty(self.num_bands, self.SPATIAL_ENERGY_DIM, cue_hidden)
        )
        self.cue_fc1_b = nn.Parameter(torch.zeros(self.num_bands, cue_hidden))
        self.cue_fc2_w = nn.Parameter(
            torch.empty(self.num_bands, cue_hidden, config.dim * 2)
        )
        self.cue_fc2_b = nn.Parameter(torch.zeros(self.num_bands, config.dim * 2))
        nn.init.normal_(self.cue_fc1_w, std=1.0 / math.sqrt(self.SPATIAL_ENERGY_DIM))
        nn.init.normal_(self.cue_fc2_w, std=0.02)
        with torch.no_grad():
            self.cue_fc2_b[:, : config.dim].fill_(1.0)

    def _local_temporal_anchor(
        self,
        frame_log_rms: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`frame_mask` ([B, T], 1 = real frame): padded frames get zero weight and are
        ignored by the chunk peak, so they cannot shift any real frame's anchor."""
        frames = frame_log_rms.shape[1]
        valid = None
        if frame_mask is not None:
            valid = frame_mask.to(dtype=frame_log_rms.dtype).reshape(
                frame_log_rms.shape[0], frames, 1
            )
        win = min(self.LOCAL_ANCHOR_FRAMES, frames)
        if win % 2 == 0:
            win = max(1, win - 1)
        if valid is None:
            peak_log_rms = frame_log_rms.amax(dim=1, keepdim=True)
        else:
            peak_log_rms = frame_log_rms.masked_fill(valid == 0, -1e4).amax(
                dim=1, keepdim=True
            )
        active_floor = peak_log_rms - 4.0
        clamped_log_rms = torch.maximum(frame_log_rms, active_floor)
        active_weight = (
            ((frame_log_rms - active_floor) / 1.5).clamp(0.0, 1.0) + 1e-3
        )
        if valid is not None:
            active_weight = active_weight * valid
        if win <= 1:
            return (clamped_log_rms * active_weight).sum(
                dim=1, keepdim=True
            ) / active_weight.sum(dim=1, keepdim=True).clamp_min(1e-6)
        half = win // 2
        val_pad = F.pad(
            (clamped_log_rms * active_weight).transpose(1, 2),
            (half, half),
            mode="constant",
            value=0.0,
        )
        w_pad = F.pad(
            active_weight.transpose(1, 2),
            (half, half),
            mode="constant",
            value=0.0,
        )
        num = F.avg_pool1d(val_pad, kernel_size=win, stride=1)
        den = F.avg_pool1d(w_pad, kernel_size=win, stride=1).clamp_min(1e-6)
        return (num / den).transpose(1, 2)

    def forward_real(
        self,
        real_imag: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        use_triton = _triton_enabled(real_imag) and not real_imag.requires_grad
        if use_triton:
            real_imag, frame_power = _triton_chunk_norm_and_frame_power(
                real_imag, frame_mask
            )
            batch, frames = real_imag.shape[0], real_imag.shape[1]
        else:
            # Normalize each chunk to exact unit RMS (respecting frame_mask) using
            # LAPACK-style peak pre-scaling so squaring never underflows or overflows
            # across the entire float32 dynamic range, giving exact global gain equivariance.
            ri_f = real_imag.float().permute(0, 3, 2, 1, 4)
            batch, frames = ri_f.shape[0], ri_f.shape[1]
            if frame_mask is not None:
                valid = frame_mask.to(device=ri_f.device, dtype=torch.float32).reshape(
                    batch, frames, 1, 1, 1
                )
                ri_valid = ri_f * valid
                peak = ri_valid.abs().amax(dim=(1, 2, 3, 4), keepdim=True)
                ri_scaled = torch.where(
                    peak > 0.0,
                    ri_f / peak.clamp_min(1e-38),
                    torch.zeros_like(ri_f),
                )
                denom = (
                    valid.sum(dim=1, keepdim=True)
                    * float(ri_f.shape[2] * ri_f.shape[3] * ri_f.shape[4])
                ).clamp_min(1.0)
                rel_rms = (
                    (ri_scaled.square() * valid)
                    .sum(dim=(1, 2, 3, 4), keepdim=True)
                    .div(denom)
                    .sqrt()
                )
            else:
                peak = ri_f.abs().amax(dim=(1, 2, 3, 4), keepdim=True)
                ri_scaled = torch.where(
                    peak > 0.0,
                    ri_f / peak.clamp_min(1e-38),
                    torch.zeros_like(ri_f),
                )
                rel_rms = ri_scaled.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
            real_imag = torch.where(
                rel_rms > 0.0,
                ri_scaled / rel_rms.clamp_min(1e-30),
                torch.zeros_like(ri_scaled),
            )
            frame_power = real_imag.square().mean(dim=(2, 3, 4)).unsqueeze(-1)

        first_tokens, first_power, first_spatial = self.groups[0](real_imag)
        output = first_tokens.new_zeros(batch, frames, self.num_bands, self.dim)
        band_power = first_power.new_zeros(batch, frames, self.num_bands)
        spatial_all = first_spatial.new_zeros(batch, frames, self.num_bands, 3)

        output.index_copy_(2, self.groups[0].band_ids, first_tokens)
        band_power.index_copy_(2, self.groups[0].band_ids, first_power)
        spatial_all.index_copy_(2, self.groups[0].band_ids, first_spatial)

        for group in self.groups[1:]:
            group_tokens, group_power, group_spatial = group(real_imag)
            output.index_copy_(
                2, group.band_ids, group_tokens.to(dtype=output.dtype)
            )
            band_power.index_copy_(2, group.band_ids, group_power)
            spatial_all.index_copy_(2, group.band_ids, group_spatial)

        log_rms = 0.5 * torch.log(band_power + 1e-14)
        frame_log_rms = 0.5 * torch.log(frame_power + 1e-14)
        spectral_relative = (log_rms - frame_log_rms).clamp(-16.0, 16.0)
        local_anchor = self._local_temporal_anchor(frame_log_rms, frame_mask)
        temporal_relative = (frame_log_rms - local_anchor).clamp(-16.0, 16.0)

        cue_features = torch.cat(
            (
                spectral_relative.unsqueeze(-1),
                temporal_relative.expand_as(log_rms).unsqueeze(-1),
                spatial_all,
            ),
            dim=-1,
        )
        device_type = output.device.type
        no_autocast = (
            torch.amp.autocast(device_type=device_type, enabled=False)
            if device_type == "cuda"
            else contextlib.nullcontext()
        )
        with no_autocast:
            if _triton_enabled(output):
                cue_nbt = (
                    cue_features.float()
                    .reshape(batch * frames, self.num_bands, self.SPATIAL_ENERGY_DIM)
                    .transpose(0, 1)
                    .contiguous()
                )
                cue_h_nbt = torch.bmm(cue_nbt, self.cue_fc1_w.float())
                cue_h = _TritonNBTBiasActFn.apply(
                    cue_h_nbt, self.cue_fc1_b.float(), batch, frames, True
                )
                cue_p_nbt = torch.bmm(
                    cue_h.reshape(batch * frames, self.num_bands, -1)
                    .transpose(0, 1)
                    .contiguous(),
                    self.cue_fc2_w.float(),
                )
                cue_proj = _TritonNBTBiasActFn.apply(
                    cue_p_nbt, self.cue_fc2_b.float(), batch, frames, False
                )
                metadata_tokens = self.metadata_proj(
                    self.band_metadata.to(device=output.device, dtype=torch.float32)
                )
                return _TritonCueFiLMFn.apply(output.float(), cue_proj, metadata_tokens)

            cue_hidden = F.silu(
                torch.einsum("btne,neh->btnh", cue_features.float(), self.cue_fc1_w.float())
                + self.cue_fc1_b[None, None].float()
            )
            cue_proj = (
                torch.einsum("btnh,nhd->btnd", cue_hidden, self.cue_fc2_w.float())
                + self.cue_fc2_b[None, None].float()
            )
            metadata_tokens = self.metadata_proj(
                self.band_metadata.to(device=output.device, dtype=torch.float32)
            )[None, None]
        cue_scale, cue_shift = cue_proj.chunk(2, dim=-1)
        cue_gate = torch.sigmoid(cue_scale)
        return output.float() * cue_gate + cue_shift + metadata_tokens


class BandMaskGroup(nn.Module):
    """Full-rank fp32 per-band MLP with temporal depthwise conv producing both
    2x2 complex stereo STFT masks and a zero-initialized complex residual branch
    for overlapping Mel-band overlap-add reconstruction.
    """

    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[tuple[int, int, torch.Tensor]],
        band_ids: Sequence[int],
        bucket_width: int,
    ):
        super().__init__()
        self.audio_channels = config.audio_channels
        self.matrix_channels = self.audio_channels * self.audio_channels
        self.total_complex_channels = self.matrix_channels + self.audio_channels
        self.bucket_width = bucket_width
        feature_width = bucket_width * self.total_complex_channels * 2
        self.num_group_bands = len(band_ids)

        self.register_buffer(
            "band_ids", torch.tensor(band_ids, dtype=torch.long), persistent=False
        )
        freq_indices = torch.zeros(
            self.num_group_bands, bucket_width, dtype=torch.long
        )
        bin_weights = torch.zeros(
            self.num_group_bands, bucket_width, dtype=torch.float32
        )
        for local_index, band_id in enumerate(band_ids):
            start, end, weights = bands[band_id]
            width = end - start
            if width <= 0 or width > bucket_width:
                raise ValueError(
                    f"Band {band_id} width {width} does not fit bucket width {bucket_width}."
                )
            freq_indices[local_index, :width] = torch.arange(
                start, end, dtype=torch.long
            )
            bin_weights[local_index, :width] = weights

        self.register_buffer(
            "flat_freq_indices", freq_indices.reshape(-1), persistent=False
        )
        self.register_buffer(
            "flat_bin_weights", bin_weights.reshape(-1), persistent=False
        )

        hidden_dim = config.dim
        self.norm1 = nn.RMSNorm(config.dim)
        self.fc1_weight = nn.Parameter(
            torch.empty(self.num_group_bands, config.dim, hidden_dim)
        )
        self.fc1_bias = nn.Parameter(
            torch.zeros(self.num_group_bands, hidden_dim)
        )

        # Group-shared temporal conv + second MLP layer for local phase continuity
        self.temporal_dwconv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim
        )
        self.norm2 = nn.RMSNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Full-rank fp32 output projection (no lossy low-rank bottleneck)
        self.output_weight = nn.Parameter(
            torch.empty(self.num_group_bands, hidden_dim, feature_width)
        )
        self.output_bias = nn.Parameter(
            torch.zeros(self.num_group_bands, feature_width)
        )

        nn.init.normal_(self.fc1_weight, std=1.0 / math.sqrt(config.dim))
        nn.init.zeros_(self.temporal_dwconv.bias)
        nn.init.normal_(self.fc2.weight, std=1.0 / math.sqrt(hidden_dim))
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.output_weight, std=0.25 / math.sqrt(hidden_dim))
        # Zero-initialize the complex residual channels so step-0 starts as pure complex masking
        with torch.no_grad():
            out_view = self.output_weight.view(
                self.num_group_bands,
                hidden_dim,
                self.bucket_width,
                self.total_complex_channels,
                2,
            )
            out_view[:, :, :, self.matrix_channels :, :].zero_()

    def forward_raw_nbt(
        self,
        x_f: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Triton-fused fp32 forward returning pre-bias `[N_group, B*T, feature_width]`
        for direct fused bias+weight+overlap-add scatter in MaskHead."""
        batch, frames, num_bands, dim = x_f.shape
        h = triton_rms_norm(x_f, self.norm1, out_dtype=torch.float32)
        h_nbt = h.reshape(batch * frames, num_bands, dim).transpose(0, 1).contiguous()
        fc1_nbt = torch.bmm(h_nbt, self.fc1_weight.float())
        h = _TritonNBTBiasActFn.apply(fc1_nbt, self.fc1_bias.float(), batch, frames, True)

        # Temporal depthwise conv (K=3) + residual in channel-last [B*N, T, H] layout
        h_bnt = h.permute(0, 2, 1, 3).reshape(batch * num_bands, frames, h.shape[-1])
        t_mask = (
            frame_mask[:, None, :].expand(batch, num_bands, frames).reshape(batch * num_bands, frames)
            if frame_mask is not None
            else None
        )
        h_t = triton_dwconv1d_cl(
            h_bnt,
            self.temporal_dwconv,
            frame_mask=t_mask,
            apply_silu=False,
            residual=True,
            out_dtype=torch.float32,
        )
        h = h_t.reshape(batch, num_bands, frames, h.shape[-1]).permute(0, 2, 1, 3)
        h_norm2 = triton_rms_norm(h, self.norm2, out_dtype=torch.float32)
        h = _TritonResidualSiLUFn.apply(h, self.fc2(h_norm2))
        h_out_nbt = (
            h.reshape(batch * frames, num_bands, h.shape[-1]).transpose(0, 1).contiguous()
        )
        return torch.bmm(h_out_nbt, self.output_weight.float())

    def forward(
        self,
        x: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, frames, num_bands, _ = x.shape
        # Run the entire mask/residual decoder in fp32 to avoid bf16 -48 dB mantissa floor
        device_type = x.device.type
        no_autocast = (
            torch.amp.autocast(device_type=device_type, enabled=False)
            if device_type == "cuda"
            else contextlib.nullcontext()
        )
        with no_autocast:
            x_f = x.float()
            if _triton_enabled(x_f):
                raw_nbt = self.forward_raw_nbt(x_f, frame_mask)
                raw = _TritonNBTBiasActFn.apply(
                    raw_nbt, self.output_bias.float(), batch, frames, False
                )
            else:
                h = self.norm1(x_f)
                h = F.silu(
                    torch.einsum("btnd,ndh->btnh", h, self.fc1_weight.float())
                    + self.fc1_bias[None, None].float()
                )

                conv_in = h
                if frame_mask is not None:
                    conv_in = h * frame_mask.float().reshape(batch, frames, 1, 1)
                h_t = conv_in.permute(0, 2, 3, 1).reshape(
                    batch * num_bands, h.shape[-1], frames
                )
                h_t = self.temporal_dwconv(h_t).reshape(
                    batch, num_bands, h.shape[-1], frames
                )
                h = h + h_t.permute(0, 3, 1, 2)
                h = h + F.silu(self.fc2(self.norm2(h)))

                raw = (
                    torch.einsum("btnh,nhq->btnq", h, self.output_weight.float())
                    + self.output_bias[None, None].float()
                )

        raw = raw.reshape(
            batch,
            frames,
            self.num_group_bands,
            self.bucket_width,
            self.total_complex_channels,
            2,
        )
        # -> [B, total_complex_channels, T, N_group * bucket_width, 2]
        source = raw.permute(0, 4, 1, 2, 3, 5).reshape(
            batch,
            self.total_complex_channels,
            frames,
            self.num_group_bands * self.bucket_width,
            2,
        )
        weighted_source = source * self.flat_bin_weights[None, None, None, :, None]
        return weighted_source, self.flat_freq_indices


class MaskHead(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[tuple[int, int, torch.Tensor]],
    ):
        super().__init__()
        self.dim = config.dim
        self.num_bands = len(bands)
        self.audio_channels = config.audio_channels
        self.matrix_channels = self.audio_channels * self.audio_channels
        self.total_complex_channels = self.matrix_channels + self.audio_channels
        self.freq_bins = config.n_fft // 2 + 1
        self.mask_channels = self.matrix_channels * 2
        self.res_channels = self.audio_channels * 2

        self.band_context_norm = nn.RMSNorm(config.dim)
        self.band_context_dw = nn.Conv1d(
            config.dim, config.dim, kernel_size=5, padding=2, groups=config.dim
        )
        self.band_context_pw = nn.Linear(config.dim, config.dim, bias=False)
        nn.init.zeros_(self.band_context_dw.bias)
        nn.init.zeros_(self.band_context_pw.weight)

        grouped_ids: dict[int, list[int]] = {}
        for band_id, (start, end, _weights) in enumerate(bands):
            bucket_width = _select_bucket_width(end - start)
            grouped_ids.setdefault(bucket_width, []).append(band_id)
        self.groups = nn.ModuleList(
            BandMaskGroup(config, bands, ids, bucket_width)
            for bucket_width, ids in sorted(grouped_ids.items())
        )

        self.seam_dw = nn.Conv1d(
            self.mask_channels,
            self.mask_channels,
            kernel_size=5,
            padding=2,
            groups=self.mask_channels,
        )
        self.seam_pw = nn.Conv1d(
            self.mask_channels, self.mask_channels, kernel_size=1
        )
        nn.init.zeros_(self.seam_dw.bias)
        nn.init.zeros_(self.seam_pw.weight)
        nn.init.zeros_(self.seam_pw.bias)

        self.res_seam_dw = nn.Conv1d(
            self.res_channels,
            self.res_channels,
            kernel_size=5,
            padding=2,
            groups=self.res_channels,
        )
        self.res_seam_pw = nn.Conv1d(
            self.res_channels, self.res_channels, kernel_size=1
        )
        nn.init.zeros_(self.res_seam_dw.bias)
        nn.init.zeros_(self.res_seam_pw.weight)
        nn.init.zeros_(self.res_seam_pw.bias)

        weight_sum = torch.zeros(self.freq_bins, dtype=torch.float32)
        for start, end, weights in bands:
            weight_sum[start:end] += weights
        if not torch.allclose(weight_sum, torch.ones_like(weight_sum), atol=1e-4):
            raise ValueError("Overlapping Mel band weights must sum to 1 at every bin.")

        mask_bias = torch.zeros(
            1,
            self.audio_channels,
            self.audio_channels,
            1,
            1,
            2,
            dtype=torch.float32,
        )
        for ch in range(self.audio_channels):
            mask_bias[:, ch, ch, :, :, 0] = 0.5
        self.register_buffer("mask_bias", mask_bias, persistent=False)

    def forward_real(
        self,
        x: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, frames = x.shape[0], x.shape[1]
        device_type = x.device.type
        no_autocast = (
            torch.amp.autocast(device_type=device_type, enabled=False)
            if device_type == "cuda"
            else contextlib.nullcontext()
        )
        with no_autocast:
            x_f = x.float()
            if _triton_enabled(x_f):
                ctx = triton_rms_norm(
                    x_f, self.band_context_norm, out_dtype=torch.float32
                ).reshape(batch * frames, self.num_bands, self.dim)
                ctx = triton_dwconv1d_cl(
                    ctx,
                    self.band_context_dw,
                    frame_mask=None,
                    apply_silu=True,
                    residual=False,
                    out_dtype=torch.float32,
                )
                x_f = triton_mixed_add(
                    x_f,
                    self.band_context_pw(ctx).reshape(
                        batch, frames, self.num_bands, self.dim
                    ),
                )

                freq_indices_list = tuple(
                    g.flat_freq_indices.view(g.num_group_bands, g.bucket_width)
                    for g in self.groups
                )
                bin_weights_list = tuple(
                    g.flat_bin_weights.view(g.num_group_bands, g.bucket_width)
                    for g in self.groups
                )
                raw_and_biases: list[torch.Tensor] = []
                for group in self.groups:
                    group_x = x_f.index_select(2, group.band_ids)
                    raw_and_biases.append(group.forward_raw_nbt(group_x, frame_mask))
                    raw_and_biases.append(group.output_bias.float())

                output = _TritonMaskOverlapAddFn.apply(
                    batch,
                    frames,
                    self.freq_bins,
                    self.total_complex_channels,
                    freq_indices_list,
                    bin_weights_list,
                    *raw_and_biases,
                )
                mask_part = output[:, : self.matrix_channels]
                res_part = output[:, self.matrix_channels :]

                refined_mask = _TritonSeamRefineFn.apply(
                    mask_part,
                    self.seam_dw.weight,
                    self.seam_dw.bias,
                    self.seam_pw.weight,
                    self.seam_pw.bias,
                    True,
                ).reshape(
                    batch,
                    self.audio_channels,
                    self.audio_channels,
                    self.freq_bins,
                    frames,
                    2,
                )
                refined_res = _TritonSeamRefineFn.apply(
                    res_part,
                    self.res_seam_dw.weight,
                    self.res_seam_dw.bias,
                    self.res_seam_pw.weight,
                    self.res_seam_pw.bias,
                    False,
                )
                return refined_mask, refined_res

            ctx = self.band_context_norm(x_f).reshape(
                batch * frames, self.num_bands, self.dim
            )
            ctx = F.silu(self.band_context_dw(ctx.transpose(1, 2))).transpose(1, 2)
            x_f = x_f + self.band_context_pw(ctx).reshape(
                batch, frames, self.num_bands, self.dim
            )

            output = x_f.new_zeros(
                batch,
                self.total_complex_channels,
                frames,
                self.freq_bins,
                2,
                dtype=torch.float32,
            )
            for group in self.groups:
                group_x = x_f.index_select(2, group.band_ids)
                weighted_source, flat_indices = group(group_x, frame_mask)
                output.index_add_(3, flat_indices, weighted_source.float())

            mask_part = output[:, : self.matrix_channels]
            res_part = output[:, self.matrix_channels :]

            flat_m = mask_part.permute(0, 2, 1, 4, 3).reshape(
                batch * frames, self.mask_channels, self.freq_bins
            )
            flat_m = flat_m + self.seam_pw(F.silu(self.seam_dw(flat_m)))
            refined_mask = (
                flat_m.reshape(
                    batch,
                    frames,
                    self.audio_channels,
                    self.audio_channels,
                    2,
                    self.freq_bins,
                )
                .permute(0, 2, 3, 5, 1, 4)
                .contiguous()
                + self.mask_bias
            )

            flat_r = res_part.permute(0, 2, 1, 4, 3).reshape(
                batch * frames, self.res_channels, self.freq_bins
            )
            flat_r = flat_r + self.res_seam_pw(F.silu(self.res_seam_dw(flat_r)))
            refined_res = (
                flat_r.reshape(
                    batch,
                    frames,
                    self.audio_channels,
                    2,
                    self.freq_bins,
                )
                .permute(0, 2, 4, 1, 3)
                .contiguous()
            )
            return refined_mask, refined_res


class StemSeparator(nn.Module):
    """124-Band Overlapping Mel Residual SubRoFormer Complex-Mask + Residual Separator."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        bands = build_mel_bands(config.sample_rate, config.n_fft, config.num_bands)
        self.band_split = BandSplit(config, bands)
        self.encoder = DualPathEncoder(config)
        self.mask_head = MaskHead(config, bands)
        freq_bins = config.n_fft // 2 + 1
        imag_mask = torch.ones(1, 1, 1, freq_bins, 1, dtype=torch.float32)
        imag_mask[..., 0, :] = 0.0
        imag_mask[..., -1, :] = 0.0
        self.register_buffer("_hermitian_imag_mask", imag_mask, persistent=False)

    def forward_masks_real(
        self,
        mixture_real_imag: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.band_split.forward_real(mixture_real_imag, frame_mask)
        if tokens.shape[2] != self.config.num_bands:
            raise ValueError(
                f"Expected {self.config.num_bands} band tokens, got {tokens.shape[2]}."
            )
        tokens = self.encoder(tokens, frame_mask=frame_mask)
        return self.mask_head.forward_real(tokens, frame_mask)

    def forward(
        self,
        mixture_spec: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (vocal_mask, vocal_res):
        - vocal_mask: 2x2 complex stereo vocal mask [B, C_out, C_in, F, T]
        - vocal_res:  normalized complex stereo vocal residual [B, C_out, F, T]
        """
        mixture_spec_c64 = mixture_spec.to(torch.complex64)
        mixture_real_imag = torch.view_as_real(mixture_spec_c64)
        vocal_mask_ri, vocal_res_ri = self.forward_masks_real(
            mixture_real_imag, frame_mask
        )
        return torch.view_as_complex(vocal_mask_ri), torch.view_as_complex(
            vocal_res_ri
        )

    def estimate_specs(
        self,
        mixture_spec: torch.Tensor,
        mask_deadzone: float = 0.0,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mixture_c64 = mixture_spec.to(torch.complex64)
        if _triton_enabled(mixture_c64) and not (
            mask_deadzone > 0.0 and torch.is_grad_enabled()
        ):
            mix_ri = torch.view_as_real(mixture_c64)
            vocal_mask_ri, vocal_res_ri = self.forward_masks_real(
                mix_ri, frame_mask=frame_mask
            )
            est_ri = _TritonEstimateSpecsFn.apply(
                vocal_mask_ri, vocal_res_ri, mix_ri, float(mask_deadzone)
            )
            return torch.view_as_complex(est_ri)

        vocal_mask, vocal_res = self(mixture_c64, frame_mask=frame_mask)
        # Exact per-frame mixture RMS via peak pre-scaling (strictly 1-homogeneous,
        # underflow/overflow-free across full float32 range, exact 0.0 on silent
        # frames, while allowing exact recovery at destructive-cancellation bins).
        frame_peak = torch.maximum(
            mixture_c64.real.abs(), mixture_c64.imag.abs()
        ).amax(dim=(1, 2), keepdim=True)
        safe_peak = frame_peak.clamp_min(1e-38)
        scaled_r = torch.where(
            frame_peak > 0.0,
            mixture_c64.real / safe_peak,
            torch.zeros_like(mixture_c64.real),
        )
        scaled_i = torch.where(
            frame_peak > 0.0,
            mixture_c64.imag / safe_peak,
            torch.zeros_like(mixture_c64.imag),
        )
        frame_rms = frame_peak * (
            (scaled_r.square() + scaled_i.square()).mean(dim=(1, 2), keepdim=True).sqrt()
        )
        masked_vocal = (vocal_mask * mixture_c64.unsqueeze(1)).sum(dim=2)
        raw_vocal_est = (masked_vocal + vocal_res * frame_rms).unsqueeze(1)
        # Enforce real-signal Hermitian symmetry: DC and Nyquist bins are purely real.
        raw_vocal_est = torch.complex(
            raw_vocal_est.real,
            raw_vocal_est.imag * self._hermitian_imag_mask,
        )
        mix_ref = mixture_c64[:, None]
        if mask_deadzone > 0.0:
            mix_mag = mix_ref.abs()
            est_mag = raw_vocal_est.abs().clamp_min(1e-8)
            thresh = mask_deadzone * mix_mag
            gain = ((est_mag - thresh).clamp_min(0.0) / est_mag).clamp_max(1.0)
            vocal_est = raw_vocal_est * gain
        else:
            vocal_est = raw_vocal_est

        other_est = mix_ref - vocal_est
        return torch.cat((vocal_est, other_est), dim=1)


def _parseval_bin_weights(freq_bins: int, device: torch.device | None = None) -> torch.Tensor:
    """One-sided rFFT Parseval weights: 0.5 at DC and Nyquist, 1.0 on interior bins."""
    weights = torch.ones(1, 1, 1, freq_bins, 1, dtype=torch.float32, device=device)
    weights[..., 0, :] = 0.5
    if freq_bins > 1:
        weights[..., -1, :] = 0.5
    return weights


def _mixture_weighted_complex_stft_mse(
    pred_spec: torch.Tensor,
    target_spec: torch.Tensor,
    mixture_spec: torch.Tensor,
    parseval_weights: torch.Tensor | None = None,
    compress_exp: float = 0.6,
    w_precond: float = 0.30,
    w_ms: float = 0.15,
) -> torch.Tensor:
    """Strictly proper, globally gain-invariant linear complex STFT MSE whose
    weights and normalizers depend exclusively on the observed mixture X.
    Combines:
    1. Parseval-exact uniform complex MSE (exact time-domain energy match),
    2. Mixture-weighted quiet/high-frequency complex MSE (high-frequency
       conditioning without target compression / Jensen shrinkage bias), and
    3. Mixture-anchored Mid/Side linear complex MSE.
    Unique Bayes-optimal minimizer: E[S | X] (exact full-track SDR optimum).
    """
    if (
        _triton_enabled(pred_spec)
        and pred_spec.ndim == 5
        and pred_spec.shape[2] == 2
        and pred_spec.shape[-2] > 1
    ):
        return _TritonMixtureWeightedComplexSTFTMSEFn.apply(
            pred_spec,
            target_spec,
            mixture_spec,
            float(compress_exp),
            float(w_precond),
            float(w_ms),
        )

    freq_bins = pred_spec.shape[-2]
    p_w = (
        parseval_weights
        if parseval_weights is not None
        else _parseval_bin_weights(freq_bins, device=pred_spec.device)
    )
    p_w_mix = p_w.squeeze(1)  # [1, 1, F, 1]

    mix_sq = (mixture_spec.real.square() + mixture_spec.imag.square()).detach()
    mix_power = (mix_sq * p_w_mix).mean(dim=(1, 2, 3)).clamp_min(1e-24)

    diff_c = pred_spec - target_spec
    diff_sq = diff_c.real.square() + diff_c.imag.square()

    # 1. Parseval-exact uniform complex MSE anchored purely to observed mixture power
    unif_mse = ((diff_sq * p_w).mean(dim=(1, 2, 3, 4)) / mix_power).mean()

    # 2. Mixture-weighted quiet/high-frequency complex MSE (strictly sigma(X)-measurable)
    bin_pow = mix_sq.mean(dim=1, keepdim=True)  # [B, 1, F, T]
    rel_floor = 1e-4 * mix_power.view(-1, 1, 1, 1)
    bin_weight = (bin_pow + rel_floor).pow(compress_exp - 1.0)
    w_mix_norm = (bin_weight * mix_sq * p_w_mix).mean(dim=(1, 2, 3)).clamp_min(1e-24)
    precond_mse = (
        (bin_weight.unsqueeze(1) * diff_sq * p_w).mean(dim=(1, 2, 3, 4)) / w_mix_norm
    ).mean()

    # 3. Mixture-anchored Mid/Side linear complex MSE
    if pred_spec.ndim == 5 and pred_spec.shape[2] == 2 and w_ms > 0.0:
        w_unif = 1.0 - w_precond - w_ms
        diff_mid = 0.5 * (diff_c[:, :, 0] + diff_c[:, :, 1])
        diff_side = 0.5 * (diff_c[:, :, 0] - diff_c[:, :, 1])
        mix_mid = (0.5 * (mixture_spec[:, 0] + mixture_spec[:, 1])).detach()
        mix_side = (0.5 * (mixture_spec[:, 0] - mixture_spec[:, 1])).detach()
        p_w_ms = p_w[:, :, 0]  # [1, 1, F, 1]
        mix_mid_pow = (
            (mix_mid.real.square() + mix_mid.imag.square()) * p_w_ms[:, 0]
        ).mean(dim=(1, 2))
        mix_side_pow = (
            (mix_side.real.square() + mix_side.imag.square()) * p_w_ms[:, 0]
        ).mean(dim=(1, 2))
        mid_denom = torch.maximum(mix_mid_pow, 0.05 * mix_power).clamp_min(1e-24)
        side_denom = torch.maximum(mix_side_pow, 0.05 * mix_power).clamp_min(1e-24)
        ms_mid_mse = (
            ((diff_mid.real.square() + diff_mid.imag.square()) * p_w_ms).mean(
                dim=(1, 2, 3)
            )
            / mid_denom
        ).mean()
        ms_side_mse = (
            ((diff_side.real.square() + diff_side.imag.square()) * p_w_ms).mean(
                dim=(1, 2, 3)
            )
            / side_denom
        ).mean()
        ms_mse = 0.5 * (ms_mid_mse + ms_side_mse)
        return w_unif * unif_mse + w_precond * precond_mse + w_ms * ms_mse

    w_unif = 1.0 - w_precond
    return w_unif * unif_mse + w_precond * precond_mse


class MultiResolutionSTFTLoss(nn.Module):
    """Strictly proper multi-resolution linear complex STFT MSE normalized
    exclusively by the observed mixture at every resolution.
    """

    def __init__(
        self,
        resolutions: Sequence[tuple[int, int, int]] = (
            (4096, 1024, 4096),
            (2048, 512, 2048),
            (1024, 256, 1024),
            (512, 128, 512),
            (256, 64, 256),
        ),
        compress_exp: float = 0.6,
    ):
        super().__init__()
        self.resolutions = tuple(resolutions)
        self.compress_exp = compress_exp
        for index, (n_fft, _hop, win_length) in enumerate(self.resolutions):
            window = torch.hann_window(win_length)
            self.register_buffer(f"window_{index}", window, persistent=False)
            self.register_buffer(
                f"parseval_{index}",
                _parseval_bin_weights(n_fft // 2 + 1),
                persistent=False,
            )

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mixture: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mixture is None:
            mixture = target.sum(dim=1)
        lead_shape = prediction.shape[:-1] if prediction.ndim >= 2 else (1,)
        mix_lead_shape = mixture.shape[:-1] if mixture.ndim >= 2 else (1,)
        pred_flat = prediction.reshape(-1, prediction.shape[-1]).float()
        target_flat = target.reshape(-1, target.shape[-1]).float()
        mix_flat = mixture.reshape(-1, mixture.shape[-1]).float().detach()
        n_stem_rows = pred_flat.shape[0]
        all_flat = torch.cat((pred_flat, target_flat, mix_flat), dim=0)
        total = pred_flat.new_tensor(0.0)

        for index, (n_fft, hop_length, win_length) in enumerate(self.resolutions):
            window = getattr(self, f"window_{index}")
            parseval_w = getattr(self, f"parseval_{index}")
            win_norm = (0.5 * window.square().sum()).sqrt().clamp_min(1e-8)
            all_spec = (
                torch.stft(
                    all_flat,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    center=True,
                    return_complex=True,
                )
                / win_norm
            )
            spec_f, spec_t = all_spec.shape[-2], all_spec.shape[-1]
            pred_spec_b = all_spec[:n_stem_rows].reshape(*lead_shape, spec_f, spec_t)
            target_spec_b = all_spec[n_stem_rows : 2 * n_stem_rows].reshape(
                *lead_shape, spec_f, spec_t
            )
            mix_spec_b = all_spec[2 * n_stem_rows :].reshape(
                *mix_lead_shape, spec_f, spec_t
            )

            total = total + _mixture_weighted_complex_stft_mse(
                pred_spec_b,
                target_spec_b,
                mix_spec_b,
                parseval_weights=parseval_w,
                compress_exp=self.compress_exp,
            )

        return total / len(self.resolutions)


def mixture_normalized_wave_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mixture_power: torch.Tensor,
) -> torch.Tensor:
    """Strictly proper, globally gain-invariant squared-error loss normalized
    exclusively by observed mixture power (never target power).
    Its unique Bayes-optimal minimizer is the exact conditional mean E[s | x],
    which uniquely maximizes full-track SDR.
    """
    diff = prediction.float() - target.float()
    reduce_dims = tuple(range(1, diff.ndim))
    mse = diff.square().mean(dim=reduce_dims)
    denom = mixture_power.float().detach().clamp_min(1e-24)
    return (mse / denom).mean()


def tamed_sdr_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    rel_error_floor: float = 1e-14,
) -> torch.Tensor:
    """Optional uncapped log-SDR auxiliary loss (disabled by default since
    per-segment log-SDR is concave/mode-seeking rather than Bayes-optimal for
    full-track SDR). Uses a 1e-14 relative floor with no tanh ceiling so
    gradients do not stall at high SDR if explicitly enabled.
    """
    pred_f = prediction.float()
    targ_f = target.float()
    error_power = (pred_f - targ_f).square().mean(dim=(-2, -1))
    target_power = targ_f.square().mean(dim=(-2, -1))

    if target_power.ndim > 1:
        ref_power = target_power.amax(dim=-1, keepdim=True)
    else:
        ref_power = target_power

    valid = (target_power > 1e-12) & (target_power > 5e-3 * ref_power)
    if not valid.any():
        return pred_f.new_tensor(0.0)

    anchor_power = torch.maximum(target_power, 0.10 * ref_power)
    floored_error = error_power + rel_error_floor * anchor_power + 1e-18
    ratio_db = 10.0 * torch.log10((target_power + 1e-18) / floored_error)
    valid_f = valid.to(pred_f.dtype)
    if ratio_db.ndim > 1:
        per_item = -(ratio_db * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
        return per_item.mean()
    return -ratio_db[valid].mean()


def mid_side(audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mid = (audio[..., 0, :] + audio[..., 1, :]) * 0.5
    side = (audio[..., 0, :] - audio[..., 1, :]) * 0.5
    return mid, side


SILENCE_FRAME = 1024


def _frame_mean(values: torch.Tensor, frame: int) -> torch.Tensor:
    pad = (-values.shape[-1]) % frame
    if pad:
        values = F.pad(values, (0, pad))
    return values.reshape(*values.shape[:-1], -1, frame).mean(dim=-1)


def _stem_frame_power(audio: torch.Tensor, frame: int = SILENCE_FRAME) -> torch.Tensor:
    """Mean power per frame of a [B, C, T] stem, averaged over channels."""
    return _frame_mean(audio.float().square().mean(dim=-2), frame)


def vocal_silence_weight(
    target_vocal_power: torch.Tensor,
    mixture_power: torch.Tensor,
    floor_db: float = -65.0,
    active_db: float = -54.0,
) -> torch.Tensor:
    """Weight ~1 only where the target vocal is genuinely silent, and 0 on active
    or quiet vocals (breaths, whispers, reverb tails).
    """
    relative_db = 10.0 * torch.log10(
        (target_vocal_power + 1e-12) / (mixture_power + 1e-12)
    )
    span = max(active_db - floor_db, 1e-6)
    ramp = ((relative_db - floor_db) / span).clamp(0.0, 1.0)
    weight = 1.0 - ramp
    peak_power = mixture_power.amax(dim=-1, keepdim=True).clamp_min(1e-12)
    audible = mixture_power > 1e-4 * peak_power
    return weight * audible.to(weight.dtype)


def silence_residue_loss(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    weight: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    excess = (predicted - margin * reference).clamp_min(0.0)
    weight = weight.expand_as(excess)
    if excess.ndim > 1:
        reduce_dims = tuple(range(1, excess.ndim))
        total_weight = weight.sum(dim=reduce_dims).clamp_min(1e-6)
        per_item = (excess * weight).sum(dim=reduce_dims) / total_weight
        return per_item.mean()
    total_weight = weight.sum().clamp_min(1e-6)
    return (excess * weight).sum() / total_weight


class SeparationLoss(nn.Module):
    def __init__(self, model_config: ModelConfig, loss_config: LossConfig):
        super().__init__()
        self.model_config = model_config
        self.loss_config = loss_config
        self.mrstft = MultiResolutionSTFTLoss()
        self.activity_threshold = 1e-4
        window = torch.hann_window(model_config.win_length)
        self.register_buffer("window", window, persistent=False)
        self.register_buffer(
            "main_parseval",
            _parseval_bin_weights(model_config.n_fft // 2 + 1),
            persistent=False,
        )

    def compute_from_estimates(
        self,
        estimates: torch.Tensor,
        mixture_spec: torch.Tensor,
        target_audio: torch.Tensor,
        mixture_audio: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Always compute losses in full fp32 precision for exact phase/SDR gradients
        estimates = estimates.to(torch.complex64)
        mixture_spec = mixture_spec.to(torch.complex64)
        target_audio = target_audio.float()
        if mixture_audio is not None:
            mixture_audio = mixture_audio.float()

        cfg = self.loss_config
        mixture_stem = (
            mixture_audio if mixture_audio is not None else target_audio.sum(dim=1)
        )
        mix_power = mixture_stem.square().mean(dim=(-2, -1)).detach()

        pred_audio = make_istft(
            estimates,
            length=target_audio.shape[-1],
            n_fft=self.model_config.n_fft,
            hop_length=self.model_config.hop_length,
            win_length=self.model_config.win_length,
            window=self.window,
        )
        vocal_target_spec = make_stft(
            target_audio[:, 0],
            n_fft=self.model_config.n_fft,
            hop_length=self.model_config.hop_length,
            win_length=self.model_config.win_length,
            window=self.window,
        )
        target_specs = torch.stack(
            (vocal_target_spec, mixture_spec - vocal_target_spec), dim=1
        )

        mix_mid, mix_side = mid_side(mixture_stem)
        mid_anchor = torch.maximum(
            mix_mid.square().mean(dim=-1), 0.05 * mix_power
        ).detach()
        side_anchor = torch.maximum(
            mix_side.square().mean(dim=-1), 0.05 * mix_power
        ).detach()

        if _triton_enabled(pred_audio) and pred_audio.ndim == 4 and pred_audio.shape[2] == 2:
            wave_loss, midside_loss = _TritonWaveMidSideMSEFn.apply(
                pred_audio, target_audio, mix_power, mid_anchor, side_anchor
            )
        else:
            wave_loss = mixture_normalized_wave_mse(pred_audio, target_audio, mix_power)
            pred_mid, pred_side = mid_side(pred_audio)
            true_mid, true_side = mid_side(target_audio)
            midside_loss = 0.5 * (
                mixture_normalized_wave_mse(pred_mid, true_mid, mid_anchor)
                + mixture_normalized_wave_mse(pred_side, true_side, side_anchor)
            )
        mrstft_loss = self.mrstft(pred_audio, target_audio, mixture_stem)

        win_norm = (0.5 * self.window.square().sum()).sqrt().clamp_min(1e-8)
        est_normed = estimates / win_norm
        targ_normed = target_specs / win_norm
        mix_normed = mixture_spec / win_norm
        main_stft_loss = _mixture_weighted_complex_stft_mse(
            est_normed,
            targ_normed,
            mix_normed,
            parseval_weights=self.main_parseval,
            compress_exp=0.6,
        )

        sdr_loss = (
            tamed_sdr_loss(pred_audio, target_audio)
            if cfg.sdr_weight > 0.0
            else pred_audio.new_tensor(0.0)
        )

        need_silence_grad = cfg.silence_weight > 0.0 or cfg.mask_silence_weight > 0.0
        silence_ctx = contextlib.nullcontext() if need_silence_grad else torch.no_grad()
        with silence_ctx:
            raw_silence_weight = vocal_silence_weight(
                _stem_frame_power(target_audio[:, 0]),
                _stem_frame_power(mixture_stem),
                cfg.silence_floor_db,
                cfg.silence_active_db,
            )
            # Erode silence mask by 1 frame (23 ms) at vocal boundaries so STFT
            # window overlap into adjacent vocal attacks/releases is never penalized.
            if raw_silence_weight.shape[-1] >= 3:
                silence_frame_weight = -F.max_pool1d(
                    -raw_silence_weight.unsqueeze(1),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ).squeeze(1)
            else:
                silence_frame_weight = raw_silence_weight

            sample_weight = torch.repeat_interleave(
                silence_frame_weight, SILENCE_FRAME, dim=-1
            )[..., : pred_audio.shape[-1]]
            wave_silence_scale = (
                mixture_stem.abs()
                .mean(dim=(-2, -1), keepdim=True)
                .squeeze(-1)
                .clamp_min(1e-3)
                .detach()
            )
            silence_wave = silence_residue_loss(
                pred_audio[:, 0].abs().mean(dim=1) / wave_silence_scale,
                target_audio[:, 0].abs().mean(dim=1) / wave_silence_scale,
                sample_weight,
                cfg.silence_margin,
            )

            pred_vocal_mag = estimates[:, 0].abs().mean(dim=1)
            true_vocal_mag = target_specs[:, 0].abs().mean(dim=1)
            spec_silence_scale = (
                mixture_spec.abs()
                .mean(dim=(1, 2, 3), keepdim=True)
                .squeeze(1)
                .clamp_min(1e-4)
                .detach()
            )
            mask_frame_weight = F.interpolate(
                silence_frame_weight.unsqueeze(1),
                size=pred_vocal_mag.shape[-1],
                mode="nearest",
            ).squeeze(1)
            silence_mask = silence_residue_loss(
                pred_vocal_mag / spec_silence_scale,
                true_vocal_mag / spec_silence_scale,
                mask_frame_weight[..., None, :],
                cfg.silence_margin,
            )

        total = (
            cfg.waveform_weight * wave_loss
            + cfg.main_stft_weight * main_stft_loss
            + cfg.mrstft_weight * mrstft_loss
            + cfg.midside_weight * midside_loss
        )
        if cfg.sdr_weight > 0.0:
            total = total + cfg.sdr_weight * sdr_loss
        if cfg.silence_weight > 0.0:
            total = total + cfg.silence_weight * silence_wave
        if cfg.mask_silence_weight > 0.0:
            total = total + cfg.mask_silence_weight * silence_mask

        with torch.no_grad():
            pred_vocal_rms = pred_audio[:, 0].square().mean(dim=(-2, -1)).sqrt()
            true_vocal_rms = target_audio[:, 0].square().mean(dim=(-2, -1)).sqrt()
            active_segments = true_vocal_rms >= self.activity_threshold
            ratio_db = 20.0 * torch.log10(
                (pred_vocal_rms + 1e-8) / (true_vocal_rms + 1e-8)
            )
            active_f = active_segments.to(dtype=ratio_db.dtype)
            active_count = active_f.sum()
            vocal_level_db = torch.where(
                active_count > 0.0,
                (ratio_db * active_f).sum() / active_count.clamp_min(1.0),
                pred_audio.new_tensor(0.0),
            )
            vocal_mask_mag = (
                estimates[:, 0].abs().sum(dim=(1, 2, 3))
                / mixture_spec.abs().sum(dim=(1, 2, 3)).clamp_min(1e-6)
            ).mean()

        metrics = {
            "wave": wave_loss.detach(),
            "main_stft": main_stft_loss.detach(),
            "mrstft": mrstft_loss.detach(),
            "silence_wave": silence_wave.detach(),
            "silence_mask": silence_mask.detach(),
            "vocal_level_db": vocal_level_db.detach(),
            "vocal_mask_mag": vocal_mask_mag.detach(),
        }
        return total, metrics


@dataclass(frozen=True)
class AudioInfo:
    path: str
    frames: int
    sample_rate: int

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate


def find_optional_audio_file(directory: str, stem: str) -> str | None:
    by_lower_name = {name.lower(): name for name in os.listdir(directory)}
    for extension in AUDIO_EXTENSIONS:
        candidate = f"{stem}{extension}"
        actual = by_lower_name.get(candidate.lower())
        if actual is not None:
            return os.path.join(directory, actual)
    return None


def resolve_target_paths(directory: str) -> dict[str, tuple[str, ...]] | None:
    vocals = find_optional_audio_file(directory, "vocals")
    if vocals is None:
        return None

    bass = find_optional_audio_file(directory, "bass")
    drums = find_optional_audio_file(directory, "drums")
    other = find_optional_audio_file(directory, "other")
    if bass is not None and drums is not None and other is not None:
        accompaniment = (bass, drums, other)
    elif bass is not None or drums is not None:
        return None
    else:
        accompaniment_path = (
            find_optional_audio_file(directory, "instrumental")
            or find_optional_audio_file(directory, "accompaniment")
            or other
        )
        if accompaniment_path is None:
            return None
        accompaniment = (accompaniment_path,)
    return {"vocals": (vocals,), "other": accompaniment}


def fft_convolve(signal_tensor: torch.Tensor, impulse: torch.Tensor) -> torch.Tensor:
    total = signal_tensor.shape[-1] + impulse.shape[-1] - 1
    fft_size = 1 << (total - 1).bit_length()
    signal_spec = torch.fft.rfft(signal_tensor, fft_size, dim=-1)
    impulse_spec = torch.fft.rfft(impulse.to(signal_tensor.dtype), fft_size, dim=-1)
    convolved = torch.fft.irfft(signal_spec * impulse_spec, fft_size, dim=-1)
    return convolved[..., : signal_tensor.shape[-1]]


def make_reverb_impulse(sample_rate: int, max_length: int) -> torch.Tensor:
    length = min(int(random.uniform(0.25, 1.1) * sample_rate), max_length)
    pre_delay = int(random.uniform(0.0, 0.04) * sample_rate)
    tail = max(1, length - pre_delay)
    time = torch.arange(tail, dtype=torch.float32)
    tau = random.uniform(0.07, 0.28) * sample_rate
    # Independent L/R tails so the wet reverb is true stereo (decorrelated
    # reflections, coh_real near 0) instead of a mono tail (coh_real == 1.0)
    # that would distort BandInputGroup's M/S + coherence spatial cues.
    impulse = torch.randn(2, tail, dtype=torch.float32) * torch.exp(-time / tau)
    if pre_delay > 0:
        impulse = torch.cat(
            (torch.zeros(2, pre_delay, dtype=torch.float32), impulse), dim=-1
        )
    n = impulse.shape[-1]
    freqs = torch.fft.rfftfreq(n, 1.0 / sample_rate).clamp_min(1.0)
    hp_cutoff = random.uniform(180.0, 340.0)
    lp_cutoff = random.uniform(3_500.0, 8_000.0)
    hp_response = 1.0 / (1.0 + (hp_cutoff / freqs).square())
    lp_response = (1.0 + (freqs / lp_cutoff) ** 2).rsqrt()
    response = hp_response * lp_response
    response[0] = 0.0
    impulse = torch.fft.irfft(
        torch.fft.rfft(impulse, n, dim=-1) * response, n, dim=-1
    )
    norm = impulse.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    return impulse / norm


def apply_reverb(audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
    impulse = make_reverb_impulse(sample_rate, audio.shape[-1])
    wet = fft_convolve(audio, impulse)
    mix = random.uniform(0.06, 0.18)
    return (1.0 - mix) * audio + mix * wet


def pitch_shift_plan(
    semitones: float,
    target_samples: int,
) -> tuple[int, int, int]:
    """Compute rational resampling factors (orig_freq, new_freq) and pre-load sample
    count so pitched-up crops read enough real forward audio without reflect-padding.
    """
    if abs(semitones) < 0.08:
        return 64, 64, target_samples
    grid = 64
    orig_freq = grid
    new_freq = max(16, int(round(grid * (2.0 ** (-semitones / 12.0)))))
    if new_freq == orig_freq:
        return orig_freq, orig_freq, target_samples
    if new_freq < orig_freq:
        needed = int(math.ceil(target_samples * orig_freq / new_freq)) + 64
    else:
        needed = target_samples
    return orig_freq, new_freq, needed


def apply_rational_pitch_shift(
    audio: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    target_samples: int,
) -> torch.Tensor:
    """Bandlimited Kaiser-windowed sinc varispeed pitch shift with zero time-reversal."""
    if orig_freq != new_freq:
        lead_shape = audio.shape[:-1]
        flat = audio.reshape(-1, audio.shape[-1])
        shifted = torchaudio.functional.resample(
            flat,
            orig_freq=orig_freq,
            new_freq=new_freq,
            lowpass_filter_width=24,
        )
        audio = shifted.reshape(*lead_shape, -1)

    if audio.shape[-1] >= target_samples:
        return audio[..., :target_samples].contiguous()

    pad = target_samples - audio.shape[-1]
    fade_len = min(512, audio.shape[-1] // 8)
    if fade_len > 1:
        phase = torch.linspace(
            0.0, math.pi, fade_len, device=audio.device, dtype=audio.dtype
        )
        ramp = 0.5 * (1.0 + torch.cos(phase))
        audio = audio.clone()
        audio[..., -fade_len:] *= ramp
    return F.pad(audio, (0, pad))


def random_spectral_eq(
    audio: torch.Tensor,
    sample_rate: int,
) -> torch.Tensor:
    """Symmetric zero-phase parametric EQ (low-shelf, bell, high-shelf) without
    any asymmetric vocal high-pass cutoff that would bias <100 Hz fundamentals.
    """
    orig_n = audio.shape[-1]
    if orig_n < 64:
        return audio
    pad = min(2048, orig_n - 1)
    padded = (
        F.pad(audio.unsqueeze(0), (pad, pad), mode="reflect").squeeze(0)
        if pad > 0
        else audio
    )
    n = padded.shape[-1]
    freqs = torch.fft.rfftfreq(n, 1.0 / sample_rate).clamp_min(1.0)
    log_f = torch.log(freqs)
    response = torch.ones_like(freqs)

    def bell(center_hz: float, q: float, gain_db: float) -> None:
        nonlocal response
        sigma = math.log(2.0) / max(q, 0.25)
        response = response * (
            10.0
            ** (
                (gain_db / 20.0)
                * torch.exp(-0.5 * ((log_f - math.log(center_hz)) / sigma) ** 2)
            )
        )

    def high_shelf(center_hz: float, width_decades: float, gain_db: float) -> None:
        nonlocal response
        response = response * (
            10.0
            ** (
                (gain_db / 20.0)
                * 0.5
                * (
                    1.0
                    + torch.tanh(
                        (log_f - math.log(center_hz))
                        / (math.log(10.0) * width_decades)
                    )
                )
            )
        )

    def low_shelf(center_hz: float, width_decades: float, gain_db: float) -> None:
        nonlocal response
        response = response * (
            10.0
            ** (
                (gain_db / 20.0)
                * 0.5
                * (
                    1.0
                    - torch.tanh(
                        (log_f - math.log(center_hz))
                        / (math.log(10.0) * width_decades)
                    )
                )
            )
        )

    for _ in range(random.randint(1, 3)):
        choice = random.random()
        if choice < 0.45:
            bell(
                random.uniform(180.0, 7_500.0),
                random.uniform(0.7, 2.5),
                random.uniform(-3.5, 3.5),
            )
        elif choice < 0.75:
            high_shelf(
                random.uniform(3_500.0, 10_000.0),
                random.uniform(0.5, 1.1),
                random.uniform(-3.5, 3.5),
            )
        else:
            low_shelf(
                random.uniform(70.0, 260.0),
                random.uniform(0.5, 1.0),
                random.uniform(-3.0, 3.0),
            )

    spec = torch.fft.rfft(padded, n, dim=-1)
    filtered_spec = spec * response.to(spec.dtype)
    mid_mask = (freqs >= 200.0) & (freqs <= 8_000.0)
    if mid_mask.any():
        orig_mid = spec[..., mid_mask].abs().square().mean().sqrt().clamp_min(1e-8)
        filt_mid = (
            filtered_spec[..., mid_mask].abs().square().mean().sqrt().clamp_min(1e-8)
        )
        gain = float((orig_mid / filt_mid).clamp(0.75, 1.30))
    else:
        gain = 1.0
    filtered = torch.fft.irfft(filtered_spec, n, dim=-1)
    if pad > 0:
        filtered = filtered[..., pad : pad + orig_n].contiguous()
    return filtered * gain


_PINK_NOISE_CACHE: dict[int, torch.Tensor] = {}  # sample_rate -> [2, needed] stereo


def _pink_noise_buffer(sample_rate: int, needed: int) -> torch.Tensor:
    """Cached [2, needed] stereo pink-noise buffer with independent L/R."""
    buffer = _PINK_NOISE_CACHE.get(sample_rate)
    if buffer is None or buffer.shape[-1] < needed:
        total = needed
        freqs = torch.fft.rfftfreq(total, 1.0 / sample_rate).clamp_min(1.0)
        amp = 1.0 / freqs.sqrt()
        channels: list[torch.Tensor] = []
        for _ in range(2):
            spec = torch.complex(
                torch.randn(total // 2 + 1, dtype=torch.float32),
                torch.randn(total // 2 + 1, dtype=torch.float32),
            )
            spec = spec * amp
            spec[0] = 0.0
            channel = torch.fft.irfft(spec, total)
            channels.append(channel)
        buffer = torch.stack(channels, dim=0)
        buffer = buffer / buffer.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        _PINK_NOISE_CACHE.clear()
        _PINK_NOISE_CACHE[sample_rate] = buffer
    return buffer


def _stereo_pink_noise(length: int, sample_rate: int) -> torch.Tensor:
    """Single [2, length] slice; L/R rows are independent so they can never
    overlap like two independent 1D slices drawn from one shared buffer."""
    if length <= 0:
        return torch.zeros(2, 0)
    needed = max(2**20, 4 * length)
    buffer = _pink_noise_buffer(sample_rate, needed)
    offset = random.randint(0, buffer.shape[-1] - length)
    return buffer[:, offset : offset + length].clone()


def add_noise_floor(audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
    length = audio.shape[-1]
    level_db = random.uniform(-68.0, -50.0)
    level = 10.0 ** (level_db / 20.0) * audio.square().mean().sqrt().clamp_min(1e-8)
    stereo_noise = _stereo_pink_noise(length, sample_rate).to(
        device=audio.device, dtype=audio.dtype
    )
    return audio + level * stereo_noise


def apply_saturation(audio: torch.Tensor) -> torch.Tensor:
    drive = random.uniform(1.08, 1.35)
    mix = random.uniform(0.15, 0.50)
    wet = torch.tanh(drive * audio) / math.tanh(drive)
    return mix * wet + (1.0 - mix) * audio


def _frame_rms(audio: torch.Tensor, frame: int = 512) -> torch.Tensor:
    power = audio.square().mean(dim=0)
    n = power.shape[-1]
    pad = (-n) % frame
    if pad:
        power = F.pad(power, (0, pad))
    return power.reshape(-1, frame).mean(dim=1).sqrt().clamp_min(1e-8)


def apply_bus_compression(targets: torch.Tensor, frame: int = 512) -> torch.Tensor:
    """Shared time-varying master-bus gain compression preserving exact mixture
    additivity: compress(vocal) + compress(other) == compress(vocal + other).
    Uses asymmetric attack/release smoothing to prevent frame-rate gain chatter.
    """
    mixture = targets.sum(dim=0)
    env = _frame_rms(mixture, frame)
    env_db = 20.0 * torch.log10(env)
    threshold_db = random.uniform(-28.0, -15.0)
    ratio = random.uniform(1.5, 3.5)
    mix = random.uniform(0.25, 0.65)
    gain_db = torch.clamp((threshold_db - env_db) * (1.0 - 1.0 / ratio), max=0.0)
    alpha_attack = random.uniform(0.20, 0.50)
    alpha_release = random.uniform(0.78, 0.94)
    one_minus_attack = 1.0 - alpha_attack
    one_minus_release = 1.0 - alpha_release
    gain_list = gain_db.tolist()
    acc = gain_list[0]
    for i in range(len(gain_list)):
        target_g = gain_list[i]
        if target_g < acc:
            acc = alpha_attack * acc + one_minus_attack * target_g
        else:
            acc = alpha_release * acc + one_minus_release * target_g
        gain_list[i] = acc
    smoothed = torch.tensor(gain_list, dtype=gain_db.dtype, device=gain_db.device)
    gain = torch.pow(10.0, (mix * smoothed) / 20.0)
    gain_full = F.interpolate(
        gain.view(1, 1, -1),
        size=mixture.shape[-1],
        mode="linear",
        align_corners=False,
    ).view(-1)
    return targets * gain_full.view(1, 1, -1)


class StemDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        sample_rate: int = 44_100,
        segment_samples: int = 352_800,
        virtual_size: int = 50_000,
        remix_probability: float = 0.75,
        min_activity_rms: float = 1e-4,
    ):
        self.sample_rate = sample_rate
        self.segment_samples = segment_samples
        self.segment_seconds = segment_samples / sample_rate
        self.virtual_size = virtual_size
        self.remix_probability = remix_probability
        self.min_activity_rms = min_activity_rms
        self.tracks: list[dict[str, tuple[AudioInfo, ...]]] = []
        self.track_cum_weights: list[float] = []
        self.multistem_other_tracks: list[dict[str, tuple[AudioInfo, ...]]] = []

        track_dirs = [
            os.path.join(root_dir, name)
            for name in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, name))
        ]
        print("Scanning track metadata...")
        running_weight = 0.0
        for track_dir in tqdm(track_dirs, desc="Caching tracks"):
            resolved = resolve_target_paths(track_dir)
            if resolved is None:
                continue
            track: dict[str, tuple[AudioInfo, ...]] = {}
            for stem, paths in resolved.items():
                infos = tuple(sf.info(path) for path in paths)
                track[stem] = tuple(
                    AudioInfo(path, info.frames, info.samplerate)
                    for path, info in zip(paths, infos)
                )
            self.tracks.append(track)
            common_duration = min(
                self._target_duration(track[stem]) for stem in STEMS
            )
            running_weight += max(common_duration, self.segment_seconds) ** 0.75
            self.track_cum_weights.append(running_weight)
            if len(track["other"]) > 1:
                self.multistem_other_tracks.append(track)

        if not self.tracks:
            raise RuntimeError(f"No complete {STEMS} tracks found under {root_dir!r}.")
        print(f"Cached {len(self.tracks)} complete tracks")

    def __len__(self) -> int:
        return self.virtual_size

    def _choose_track(self) -> dict[str, tuple[AudioInfo, ...]]:
        return random.choices(
            self.tracks, cum_weights=self.track_cum_weights, k=1
        )[0]

    def _load_segment(
        self,
        info: AudioInfo,
        start_seconds: float,
        num_samples: int | None = None,
    ) -> torch.Tensor:
        desired_samples = (
            self.segment_samples if num_samples is None else num_samples
        )
        desired_seconds = desired_samples / self.sample_rate
        source_start = int(round(start_seconds * info.sample_rate))
        source_frames = int(math.ceil(desired_seconds * info.sample_rate))
        source_start = max(0, min(source_start, max(0, info.frames - 1)))
        audio_np, source_sr = sf.read(
            info.path,
            start=source_start,
            frames=source_frames,
            dtype="float32",
            always_2d=True,
        )
        audio = torch.from_numpy(audio_np.T)
        audio = torch.nan_to_num(audio)
        if audio.shape[0] == 1:
            audio = audio.repeat(2, 1)
        elif audio.shape[0] > 2:
            audio = audio[:2]

        if source_sr != self.sample_rate:
            audio = torchaudio.functional.resample(audio, source_sr, self.sample_rate)

        if audio.shape[-1] < desired_samples:
            audio = F.pad(audio, (0, desired_samples - audio.shape[-1]))
        else:
            audio = audio[..., :desired_samples]
        return audio.contiguous()

    def _load_target(
        self,
        infos: Sequence[AudioInfo],
        start_seconds: float,
        num_samples: int | None = None,
        jitter_components: bool = False,
    ) -> torch.Tensor:
        components = [
            self._load_segment(info, start_seconds, num_samples=num_samples)
            for info in infos
        ]
        if jitter_components and len(components) > 1:
            components = [
                comp * db_to_gain(random.uniform(-2.5, 2.5))
                for comp in components
            ]
        return torch.stack(components).sum(dim=0)

    @staticmethod
    def _target_duration(infos: Sequence[AudioInfo]) -> float:
        return min(info.duration for info in infos)

    def _random_start(
        self,
        infos: Sequence[AudioInfo],
        needed_seconds: float | None = None,
    ) -> float:
        span = self.segment_seconds if needed_seconds is None else needed_seconds
        duration = self._target_duration(infos)
        return random.uniform(0.0, max(0.0, duration - span))

    def _sample_active_vocal(self, semitones: float) -> torch.Tensor:
        orig_f, new_f, needed_samples = pitch_shift_plan(
            semitones, self.segment_samples
        )
        needed_sec = needed_samples / self.sample_rate
        vocal_crop: torch.Tensor | None = None
        for _ in range(4):
            v_track = self._choose_track()
            v_infos = v_track["vocals"]
            raw = self._load_target(
                v_infos,
                self._random_start(v_infos, needed_sec),
                num_samples=needed_samples,
            )
            vocal_crop = apply_rational_pitch_shift(
                raw, orig_f, new_f, self.segment_samples
            )
            if vocal_crop.square().mean().sqrt() >= self.min_activity_rms:
                break
        assert vocal_crop is not None
        return vocal_crop

    def _sample_targets(self) -> torch.Tensor:
        pitch_prob = 0.35

        if random.random() < self.remix_probability:
            # Shared varispeed factor for all remix stems: independent
            # downward shifts would move each stem's Nyquist shelf by a
            # different amount (down to ~19.6 kHz at -2 semitones), leaving a
            # top-band region containing energy from only the non-downshifted
            # stem that the model could exploit as a brickwall cue. Sharing one
            # shift keeps all stems Nyquist-aligned like real test mixtures.
            remix_shift = (
                random.uniform(-2.0, 2.0) if random.random() < pitch_prob else 0.0
            )
            v_shift = remix_shift
            vocal_crop = self._sample_active_vocal(v_shift)

            # Multi-vocal harmony / backing-vocal simulation so overlapping voices
            # are retained in vocals rather than leaked into accompaniment
            if random.random() < 0.15:
                h_shift = remix_shift
                harmony = self._sample_active_vocal(h_shift)
                lead_rms = float(vocal_crop.square().mean().sqrt())
                harm_rms = float(harmony.square().mean().sqrt())
                rel_gain = db_to_gain(random.uniform(-12.0, -3.5))
                if harm_rms > 1e-5 and lead_rms > 1e-5:
                    rel_gain = min(rel_gain, (lead_rms / harm_rms) * rel_gain)
                h_pan = random.uniform(-0.35, 0.35)
                harmony = torch.stack(
                    (
                        harmony[0] * math.sqrt(1.0 - h_pan),
                        harmony[1] * math.sqrt(1.0 + h_pan),
                    ),
                    dim=0,
                )
                vocal_crop = vocal_crop + rel_gain * harmony

            o_shift = remix_shift
            orig_f, new_f, needed_samples = pitch_shift_plan(
                o_shift, self.segment_samples
            )
            needed_sec = needed_samples / self.sample_rate
            o_track = self._choose_track()
            o_infos = o_track["other"]

            if len(o_infos) > 1 and len(self.multistem_other_tracks) > 1 and random.random() < 0.6:
                parts: list[torch.Tensor] = []
                for comp_idx in range(len(o_infos)):
                    donor = random.choice(self.multistem_other_tracks)
                    donor_infos = donor["other"]
                    info = donor_infos[min(comp_idx, len(donor_infos) - 1)]
                    comp = self._load_segment(
                        info,
                        self._random_start((info,), needed_sec),
                        num_samples=needed_samples,
                    )
                    parts.append(comp * db_to_gain(random.uniform(-2.5, 2.5)))
                raw_other = torch.stack(parts).sum(dim=0)
            else:
                raw_other = self._load_target(
                    o_infos,
                    self._random_start(o_infos, needed_sec),
                    num_samples=needed_samples,
                    jitter_components=True,
                )
            other_crop = apply_rational_pitch_shift(
                raw_other, orig_f, new_f, self.segment_samples
            )
            return torch.stack((vocal_crop, other_crop))

        shared_shift = (
            random.uniform(-2.0, 2.0) if random.random() < pitch_prob else 0.0
        )
        orig_f, new_f, needed_samples = pitch_shift_plan(
            shared_shift, self.segment_samples
        )
        needed_sec = needed_samples / self.sample_rate

        targets_pair: torch.Tensor | None = None
        for _ in range(3):
            track = self._choose_track()
            common_duration = min(
                self._target_duration(track[stem]) for stem in STEMS
            )
            start = random.uniform(
                0.0, max(0.0, common_duration - needed_sec)
            )
            jitter_coherent_other = random.random() < 0.5
            raw_pair = torch.stack(
                [
                    self._load_target(
                        track[stem],
                        start,
                        num_samples=needed_samples,
                        jitter_components=(
                            stem == "other" and jitter_coherent_other
                        ),
                    )
                    for stem in STEMS
                ]
            )
            targets_pair = apply_rational_pitch_shift(
                raw_pair, orig_f, new_f, self.segment_samples
            )
            if targets_pair.sum(dim=0).square().mean().sqrt() >= self.min_activity_rms:
                break
        assert targets_pair is not None
        return targets_pair

    @staticmethod
    def _augment(
        targets: torch.Tensor,
        sample_rate: int,
    ) -> torch.Tensor:
        gains_db = torch.empty(targets.shape[0]).uniform_(-6.0, 4.0)
        gains = torch.pow(10.0, gains_db / 20.0).view(-1, 1, 1)
        targets = targets * gains

        for stem_index in range(targets.shape[0]):
            if random.random() < 0.5:
                targets[stem_index] = -targets[stem_index]
            width = (
                random.uniform(0.35, 1.35)
                if stem_index == 0
                else random.uniform(0.70, 1.30)
            )
            mid = (targets[stem_index, 0] + targets[stem_index, 1]) * 0.5
            side = (targets[stem_index, 0] - targets[stem_index, 1]) * 0.5 * width
            # Subtle stereo pan jitter on individual stems before summing to mixture
            pan = random.uniform(-0.12, 0.12)
            left_gain = math.sqrt(1.0 - pan)
            right_gain = math.sqrt(1.0 + pan)
            targets[stem_index, 0] = (mid + side) * left_gain
            targets[stem_index, 1] = (mid - side) * right_gain

        if random.random() < 0.5:
            targets = targets.flip(dims=(1,))

        # Clean, unmodified low-end preservation: NO unconditional vocal high-pass!
        # EQ/saturation run BEFORE the silence-dropout punch so circular
        # rfft/irfft ringing can't wrap across the segment boundary into the
        # dropout, and reverb runs AFTER so room tails ring naturally into it.
        vocal = targets[0]
        if random.random() < 0.20:
            vocal = random_spectral_eq(vocal, sample_rate)
        if random.random() < 0.10:
            vocal = apply_saturation(vocal)
        other_rms = targets[1].square().mean().sqrt()
        if random.random() < 0.03 and other_rms > 2e-3:
            vocal = torch.zeros_like(vocal)
        elif random.random() < 0.14:
            vocal = vocal.clone()
            samples = vocal.shape[-1]
            for _ in range(random.randint(1, 2)):
                span = random.randint(max(64, samples // 40), max(65, samples // 3))
                start = random.randint(0, max(0, samples - span))
                end = min(samples, start + span)
                ramp = min(1024, max(0, (end - start) // 8))
                envelope = vocal.new_ones(samples)
                envelope[start:end] = 0.0
                if ramp > 1:
                    fade = torch.linspace(1.0, 0.0, ramp, device=vocal.device)
                    left = max(0, start - ramp)
                    if left < start:
                        envelope[left:start] = torch.minimum(
                            envelope[left:start], fade[-(start - left) :]
                        )
                    right = min(samples, end + ramp)
                    if end < right:
                        envelope[end:right] = torch.minimum(
                            envelope[end:right], fade[: right - end].flip(0)
                        )
                vocal.mul_(envelope)

        if random.random() < 0.10:
            vocal = apply_reverb(vocal, sample_rate)
        targets[0] = vocal

        other = targets[1]
        if random.random() < 0.20:
            other = random_spectral_eq(other, sample_rate)
        if random.random() < 0.10:
            other = apply_saturation(other)
        if random.random() < 0.10:
            other = apply_reverb(other, sample_rate)
        if random.random() < 0.08:
            other = add_noise_floor(other, sample_rate)
        targets[1] = other

        if random.random() < 0.16:
            targets = apply_bus_compression(targets)

        # Simulate track-start or full-mix stop where both vocals and instrumental
        # start immediately together from digital silence.
        if random.random() < 0.08:
            samples = targets.shape[-1]
            intro_silence = random.randint(
                max(2048, samples // 32), max(2049, samples // 5)
            )
            ramp = min(256, intro_silence)
            targets = targets.clone()
            targets[..., :intro_silence] = 0.0
            if ramp > 1 and intro_silence + ramp <= samples:
                fade_in = torch.linspace(
                    0.0, 1.0, ramp, device=targets.device, dtype=targets.dtype
                )
                targets[..., intro_silence : intro_silence + ramp] *= fade_in

        global_gain = db_to_gain(random.uniform(-4.0, 3.0))
        targets = targets * global_gain
        peak = targets.sum(dim=0).abs().amax()
        if peak > 1.0:
            targets = targets * (0.98 / peak)
        return targets

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        last_error: Exception | None = None
        for _attempt in range(20):
            try:
                targets = self._augment(
                    self._sample_targets(), self.sample_rate
                )
                mixture = targets.sum(dim=0)
                if mixture.square().mean().sqrt() < self.min_activity_rms:
                    continue
                return mixture, targets
            except Exception as error:
                last_error = error
        raise RuntimeError(f"Unable to load a valid training example: {last_error}")


class WeightedDataset(Dataset):
    def __init__(
        self,
        datasets: Sequence[Dataset],
        weights: Sequence[float],
    ):
        if not datasets:
            raise ValueError("WeightedDataset needs at least one source dataset.")
        if len(datasets) != len(weights):
            raise ValueError(
                f"Got {len(datasets)} datasets but {len(weights)} weights."
            )
        if any(weight <= 0.0 for weight in weights):
            raise ValueError("WeightedDataset weights must be positive.")
        self.datasets = list(datasets)
        total = float(sum(weights))
        self.probabilities = [float(weight) / total for weight in weights]
        first = self.datasets[0]
        self.sample_rate = first.sample_rate
        self.segment_samples = first.segment_samples

    def __len__(self) -> int:
        return sum(len(dataset) for dataset in self.datasets)

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        choice = random.choices(
            range(len(self.datasets)), weights=self.probabilities, k=1
        )[0]
        dataset = self.datasets[choice]
        return dataset[random.randrange(len(dataset))]


def parse_weighted_dirs(args: argparse.Namespace) -> list[tuple[str, float]]:
    if args.data_dir:
        return [(args.data_dir, 1.0)]
    dirs = [part.strip() for part in args.data_dirs.split(",") if part.strip()]
    raw_weights = [
        part.strip() for part in args.data_weights.split(",") if part.strip()
    ]
    if len(dirs) != len(raw_weights):
        raise ValueError(
            f"Got {len(dirs)} --data_dirs entries but {len(raw_weights)} "
            "--data_weights entries; the counts must match."
        )
    try:
        weights = [float(text) for text in raw_weights]
    except ValueError:
        raise ValueError(
            "--data_weights must be comma-separated numbers, got "
            f"{args.data_weights!r}."
        ) from None
    if any(weight <= 0.0 for weight in weights):
        raise ValueError("--data_weights entries must be positive.")
    return list(zip(dirs, weights))


def build_training_dataset(
    args: argparse.Namespace,
    config: ModelConfig,
) -> Dataset:
    sources = parse_weighted_dirs(args)
    stem_datasets = [
        StemDataset(
            root_dir=root_dir,
            sample_rate=config.sample_rate,
            segment_samples=args.segment_samples,
            virtual_size=args.dataset_size,
            remix_probability=args.remix_probability,
        )
        for root_dir, _weight in sources
    ]
    if len(stem_datasets) == 1:
        print(f"Training from data directory: {sources[0][0]}")
        return stem_datasets[0]
    total_weight = sum(weight for _root_dir, weight in sources)
    summary = ", ".join(
        f"{root_dir} (weight {weight:g}, "
        f"{weight / total_weight * 100.0:.1f}% of samples)"
        for root_dir, weight in sources
    )
    print(f"Training from weighted data sources: {summary}")
    return WeightedDataset(
        stem_datasets,
        [weight for _root_dir, weight in sources],
    )


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9995):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1).")
        self.model = model
        self.decay = decay
        self.updates = 0
        self.shadow = {
            name: parameter.detach().float().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self) -> None:
        self.updates += 1
        warm_decay = (1.0 + self.updates) / (10.0 + self.updates)
        decay = min(self.decay, warm_decay)
        trainable = [
            (self.shadow[name], parameter.detach().float())
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        if trainable:
            shadow_tensors, parameter_tensors = zip(*trainable)
            torch._foreach_lerp_(shadow_tensors, parameter_tensors, 1.0 - decay)

    @torch.no_grad()
    def apply_shadow(self) -> None:
        if self.backup:
            raise RuntimeError("EMA shadow weights are already applied.")
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                self.backup[name] = parameter.detach().clone()
                parameter.copy_(self.shadow[name].to(dtype=parameter.dtype))

    @torch.no_grad()
    def restore(self) -> None:
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad and name in self.backup:
                parameter.copy_(self.backup[name])
        self.backup = {}

    @contextlib.contextmanager
    def average_parameters(self):
        self.apply_shadow()
        try:
            yield
        finally:
            self.restore()

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        updates: int = 0,
    ) -> StateLoadReport:
        report = load_matching_state_dict(_EMAStateView(self.shadow), state_dict)
        self.updates = max(0, int(updates))
        return report


class _EMAStateView(nn.Module):
    def __init__(self, shadow: dict[str, torch.Tensor]):
        super().__init__()
        self.shadow = shadow

    def state_dict(self, *args, **kwargs):
        del args, kwargs
        return self.shadow.copy()

    def load_state_dict(self, state_dict, strict=False):
        del strict
        for name, value in state_dict.items():
            self.shadow[name].copy_(value.float())
        return None


NO_DECAY_KEYWORDS = ("bias", "norm", "gamma", "gate", "grn")


def split_decay_parameters(
    model: nn.Module,
    weight_decay: float,
) -> list[dict]:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        if (
            param.ndim < 2
            or lower.endswith("_b")
            or any(token in lower for token in NO_DECAY_KEYWORDS)
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def _make_fused_prodigy_class():
    from prodigyopt import Prodigy

    class FusedProdigy(Prodigy):
        """Drop-in multi-tensor Triton-fused Prodigy optimizer.
        Replaces ~6,000 per-parameter kernel launches and ~1,080 GPU-CPU syncs
        with 2 fused Triton kernel launches and 1 single 16-byte sync per step,
        while remaining mathematically and checkpoint-format identical to Prodigy.
        """

        checkpoint_class_name = "Prodigy"

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._triton_static_key: tuple | None = None
            self._triton_static_cache: tuple | None = None

        @torch.no_grad()
        def step(self, closure=None):
            if not (USE_TRITON_KERNELS and TRITON_AVAILABLE):
                return super().step(closure)

            group0 = self.param_groups[0]
            if group0.get("fsdp_in_use", False):
                return super().step(closure)

            # Collect active params & check CUDA fp32 eligibility
            beta1, beta2 = group0["betas"]
            slice_p = group0["slice_p"]
            safeguard_warmup = group0["safeguard_warmup"]
            d0 = group0["d0"]
            lr = max(g["lr"] for g in self.param_groups)

            active_items: list[tuple[torch.Tensor, torch.Tensor, dict, dict]] = []
            device: torch.device | None = None
            for group in self.param_groups:
                if (
                    group["slice_p"] != slice_p
                    or group["safeguard_warmup"] != safeguard_warmup
                    or group["d0"] != d0
                    or group["betas"] != (beta1, beta2)
                ):
                    return super().step(closure)
                group_lr = group["lr"]
                if group_lr not in (lr, 0.0):
                    return super().step(closure)
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if (
                        hasattr(p, "_fsdp_flattened")
                        or not p.is_cuda
                        or p.dtype != torch.float32
                        or p.grad.dtype != torch.float32
                        or not p.is_contiguous()
                    ):
                        return super().step(closure)
                    if device is None:
                        device = p.device
                    elif p.device != device:
                        return super().step(closure)
                    grad = p.grad.data
                    if not grad.is_contiguous():
                        grad = grad.contiguous()
                        p.grad.data = grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["s"] = torch.zeros_like(p.data.flatten()[::slice_p]).detach()
                        if p.any():
                            state["p0"] = p.flatten()[::slice_p].detach().clone()
                        else:
                            state["p0"] = torch.tensor(0, device=p.device, dtype=p.dtype)
                        if beta1 > 0:
                            state["exp_avg"] = torch.zeros_like(p.data).detach()
                        state["exp_avg_sq"] = torch.zeros_like(p.data).detach()
                    active_items.append((p, grad, state, group))

            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            if not active_items or device is None:
                return loss

            use_bias_correction = group0["use_bias_correction"]
            beta3 = group0["beta3"]
            if beta3 is None:
                beta3 = math.sqrt(beta2)
            k = group0["k"]
            d = group0["d"]
            d_max = group0["d_max"]
            d_coef = group0["d_coef"]
            if use_bias_correction:
                bias_correction = ((1.0 - beta2 ** (k + 1)) ** 0.5) / (
                    1.0 - beta1 ** (k + 1)
                )
            else:
                bias_correction = 1.0
            dlr = d * lr * bias_correction
            growth_rate = group0["growth_rate"]
            decouple = group0["decouple"]
            d_numerator = group0["d_numerator"] * beta3

            block_size = 2048
            static_key = tuple(
                (
                    p.data_ptr(),
                    state["exp_avg"].data_ptr() if beta1 > 0 else 0,
                    state["exp_avg_sq"].data_ptr(),
                    state["s"].data_ptr(),
                    state["p0"].data_ptr(),
                    state["p0"].ndim == 0,
                    p.numel(),
                )
                for p, _g, state, _grp in active_items
            )
            if self._triton_static_key != static_key:
                p_ptrs = torch.tensor(
                    [it[0] for it in static_key], device=device, dtype=torch.int64
                )
                m_ptrs = torch.tensor(
                    [it[1] for it in static_key], device=device, dtype=torch.int64
                )
                v_ptrs = torch.tensor(
                    [it[2] for it in static_key], device=device, dtype=torch.int64
                )
                s_ptrs = torch.tensor(
                    [it[3] for it in static_key], device=device, dtype=torch.int64
                )
                p0_ptrs = torch.tensor(
                    [it[4] for it in static_key], device=device, dtype=torch.int64
                )
                p0_is_zero = torch.tensor(
                    [1 if it[5] else 0 for it in static_key],
                    device=device,
                    dtype=torch.int32,
                )
                n_elems = torch.tensor(
                    [it[6] for it in static_key], device=device, dtype=torch.int32
                )
                chunk_tidx_list: list[int] = []
                chunk_off_list: list[int] = []
                for idx, it in enumerate(static_key):
                    n_e = it[6]
                    for off in range(0, n_e, block_size):
                        chunk_tidx_list.append(idx)
                        chunk_off_list.append(off)
                chunk_tidx = torch.tensor(
                    chunk_tidx_list, device=device, dtype=torch.int32
                )
                chunk_off = torch.tensor(
                    chunk_off_list, device=device, dtype=torch.int32
                )
                stats_buf = torch.zeros((2,), device=device, dtype=torch.float64)
                n_tensors = len(static_key)
                g_ptrs_cpu = torch.empty((n_tensors,), dtype=torch.int64, pin_memory=True)
                g_ptrs_gpu = torch.empty((n_tensors,), device=device, dtype=torch.int64)
                decays_cpu = torch.empty((n_tensors,), dtype=torch.float32, pin_memory=True)
                decays_gpu = torch.empty((n_tensors,), device=device, dtype=torch.float32)
                eps_cpu = torch.empty((n_tensors,), dtype=torch.float32, pin_memory=True)
                eps_gpu = torch.empty((n_tensors,), device=device, dtype=torch.float32)
                lr_act_cpu = torch.empty((n_tensors,), dtype=torch.int32, pin_memory=True)
                lr_act_gpu = torch.empty((n_tensors,), device=device, dtype=torch.int32)
                self._triton_static_key = static_key
                self._triton_sched_key = None
                self._triton_static_cache = (
                    p_ptrs,
                    m_ptrs,
                    v_ptrs,
                    s_ptrs,
                    p0_ptrs,
                    p0_is_zero,
                    n_elems,
                    chunk_tidx,
                    chunk_off,
                    stats_buf,
                    g_ptrs_cpu,
                    g_ptrs_gpu,
                    decays_cpu,
                    decays_gpu,
                    eps_cpu,
                    eps_gpu,
                    lr_act_cpu,
                    lr_act_gpu,
                )

            (
                p_ptrs,
                m_ptrs,
                v_ptrs,
                s_ptrs,
                p0_ptrs,
                p0_is_zero,
                n_elems,
                chunk_tidx,
                chunk_off,
                stats_buf,
                g_ptrs_cpu,
                g_ptrs_gpu,
                decays_cpu,
                decays_gpu,
                eps_cpu,
                eps_gpu,
                lr_act_cpu,
                lr_act_gpu,
            ) = self._triton_static_cache
            g_ptrs_cpu.copy_(
                torch.tensor(
                    [g.data_ptr() for _p, g, _s, _grp in active_items],
                    dtype=torch.int64,
                )
            )
            g_ptrs_gpu.copy_(g_ptrs_cpu, non_blocking=True)

            sched_key = tuple(
                (float(g["weight_decay"]), float(g["eps"]), g["lr"] > 0.0)
                for g in self.param_groups
            )
            if self._triton_sched_key != sched_key:
                decays_cpu.copy_(
                    torch.tensor(
                        [float(grp["weight_decay"]) for _p, _g, _s, grp in active_items],
                        dtype=torch.float32,
                    )
                )
                eps_cpu.copy_(
                    torch.tensor(
                        [float(grp["eps"]) for _p, _g, _s, grp in active_items],
                        dtype=torch.float32,
                    )
                )
                lr_act_cpu.copy_(
                    torch.tensor(
                        [1 if grp["lr"] > 0.0 else 0 for _p, _g, _s, grp in active_items],
                        dtype=torch.int32,
                    )
                )
                decays_gpu.copy_(decays_cpu, non_blocking=True)
                eps_gpu.copy_(eps_cpu, non_blocking=True)
                lr_act_gpu.copy_(lr_act_cpu, non_blocking=True)
                self._triton_sched_key = sched_key
            g_ptrs = g_ptrs_gpu
            decays = decays_gpu
            eps_arr = eps_gpu
            lr_active = lr_act_gpu

            stats_buf.zero_()
            num_chunks = chunk_tidx.shape[0]
            s_alpha = (d / d0) * d if safeguard_warmup else (d / d0) * dlr
            _triton_prodigy_pass1_kernel[(num_chunks,)](
                p_ptrs,
                g_ptrs,
                m_ptrs,
                v_ptrs,
                s_ptrs,
                p0_ptrs,
                n_elems,
                p0_is_zero,
                decays,
                lr_active,
                chunk_tidx,
                chunk_off,
                stats_buf,
                float(beta1),
                float(beta2),
                float(beta3),
                float(d),
                float(d * (1.0 - beta1)),
                float(d * d * (1.0 - beta2)),
                float(s_alpha),
                DECOUPLE=bool(decouple),
                USE_BETA1=bool(beta1 > 0.0),
                SLICE_P=int(slice_p),
                BLOCK=block_size,
                num_warps=4,
            )

            dot_total, d_denom = stats_buf.tolist()
            if d_denom == 0.0:
                return loss

            d_hat = d
            global_d_numerator = d_numerator
            global_d_denom = d_denom
            if lr > 0.0:
                delta_numerator = (d / d0) * dlr * dot_total
                global_d_numerator = d_numerator + delta_numerator
                d_hat = d_coef * global_d_numerator / global_d_denom
                if d == d0:
                    d = max(d, d_hat)
                d_max = max(d_max, d_hat)
                d = min(d_max, d * growth_rate)

            for group in self.param_groups:
                group["d_numerator"] = global_d_numerator
                group["d_denom"] = global_d_denom
                group["d"] = d
                group["d_max"] = d_max
                group["d_hat"] = d_hat
                group["k"] = k + 1
            for _p, _g, state, _grp in active_items:
                state["step"] += 1

            _triton_prodigy_pass2_kernel[(num_chunks,)](
                p_ptrs,
                g_ptrs,
                m_ptrs,
                v_ptrs,
                n_elems,
                decays,
                eps_arr,
                chunk_tidx,
                chunk_off,
                float(d),
                float(dlr),
                DECOUPLE=bool(decouple),
                USE_BETA1=bool(beta1 > 0.0),
                BLOCK=block_size,
                num_warps=4,
            )
            return loss

    return FusedProdigy


def build_optimizer(
    model: nn.Module,
    weight_decay: float,
    slice_p: int,
    eps: float = 1e-12,
) -> torch.optim.Optimizer:
    param_groups = split_decay_parameters(model, weight_decay)
    if USE_TRITON_KERNELS and TRITON_AVAILABLE:
        opt_cls = _make_fused_prodigy_class()
    else:
        from prodigyopt import Prodigy as opt_cls
    return opt_cls(
        param_groups,
        lr=1.0,
        betas=(0.9, 0.98),
        eps=eps,
        weight_decay=weight_decay,
        slice_p=slice_p,
    )


def training_schedule_scale(
    step: int,
    max_steps: int,
    lr_decay_start: int = 50_000,
    lr_decay_horizon: int = 200_000,
) -> float:
    """Smooth schedule multiplier in (0, 1] that decays LR, weight decay,
    drop_path, and dropout toward 0 so Prodigy converges to the exact
    unregularized, eval-identical optimum instead of stalling in a noise ball:
    - Finite runs (max_steps > 0): cosine decay 1 -> 0 over [0, max_steps].
    - Open-ended runs (max_steps == 0): plateau until lr_decay_start, then
      Robbins-Monro convergent power decay (1 + (t - t0)/H)^(-0.75).
    """
    if max_steps > 0:
        progress = min(max(step, 0), max_steps) / float(max_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    if step <= lr_decay_start:
        return 1.0
    return (
        1.0 + (step - lr_decay_start) / float(max(1, lr_decay_horizon))
    ) ** (-0.75)


def apply_training_schedule(
    model: StemSeparator,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    step: int,
) -> float:
    scale = training_schedule_scale(
        step,
        args.max_steps,
        args.lr_decay_start,
        args.lr_decay_horizon,
    )
    for group in optimizer.param_groups:
        group["lr"] = scale
        group["eps"] = 1e-12
    if len(optimizer.param_groups) >= 2:
        optimizer.param_groups[0]["weight_decay"] = args.weight_decay * scale
        optimizer.param_groups[1]["weight_decay"] = 0.0
    elif optimizer.param_groups:
        optimizer.param_groups[0]["weight_decay"] = args.weight_decay * scale
    model.encoder.drop_path = args.drop_path * scale
    if args.dropout > 0.0:
        eff_dropout = args.dropout * scale
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.p = eff_dropout
            elif isinstance(module, GatedRoPEBlock):
                module.dropout = eff_dropout
    return scale


def peek_checkpoint_step(checkpoint_path: str | None) -> int:
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        return 0
    match = re.search(r"step_(\d+)", Path(checkpoint_path).name)
    if match:
        return int(match.group(1))
    try:
        data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        try:
            return int(data.get("step", 0))
        finally:
            del data
    except Exception:
        return 0


def find_latest_checkpoint(folder: str = "ckpts") -> str | None:
    paths = list(Path(folder).glob("checkpoint_step_*.pt"))
    if not paths:
        return None

    def step(path: Path) -> int:
        match = re.search(r"step_(\d+)", path.name)
        return int(match.group(1)) if match else 0

    return str(max(paths, key=step))


def find_latest_compatible_checkpoint(
    config: ModelConfig,
    folder: str = "ckpts",
) -> str | None:
    paths = list(Path(folder).glob("checkpoint_step_*.pt"))

    def step(path: Path) -> int:
        match = re.search(r"step_(\d+)", path.name)
        return int(match.group(1)) if match else 0

    for path in sorted(paths, key=step, reverse=True):
        try:
            checkpoint_data = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:
            print(f"Ignoring unreadable checkpoint {path}: {error}")
            continue
        try:
            if (
                checkpoint_data.get("checkpoint_format_version", 0)
                >= CHECKPOINT_FORMAT_VERSION
                and model_configs_compatible(checkpoint_data.get("model_config"), config)
            ):
                return str(path)
        finally:
            del checkpoint_data
            gc.collect()
    return None


def checkpoint_sdr_from_path(path: str | Path) -> float | None:
    match = re.search(r"sdr_(-?\d+(?:\.\d+)?)\.pt$", Path(path).name)
    return float(match.group(1)) if match else None


def find_best_checkpoint(
    folder: str = "best_ckpts",
    config: ModelConfig | None = None,
    validation_metric: str | None = None,
) -> str | None:
    scored: list[tuple[float, Path]] = []
    for path in Path(folder).glob("*.pt"):
        score = checkpoint_sdr_from_path(path)
        if score is None:
            continue
        if config is not None or validation_metric is not None:
            try:
                checkpoint_data = torch.load(
                    path, map_location="cpu", weights_only=False
                )
            except Exception as error:
                print(f"Ignoring unreadable best checkpoint {path}: {error}")
                continue
            try:
                if config is not None and (
                    checkpoint_data.get("checkpoint_format_version", 0)
                    < CHECKPOINT_FORMAT_VERSION
                    or not model_configs_compatible(
                        checkpoint_data.get("model_config"), config
                    )
                ):
                    continue
                if (
                    validation_metric is not None
                    and checkpoint_data.get("validation_metric") != validation_metric
                ):
                    continue
            finally:
                del checkpoint_data
                gc.collect()
        scored.append((score, path))
    return str(max(scored, key=lambda item: item[0])[1]) if scored else None


def save_checkpoint(
    path: str,
    model: StemSeparator,
    ema: EMA,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_sdr: float,
    avg_loss: float,
    extra_metrics: dict | None = None,
) -> None:
    payload = {
        "step": step,
        "model_state_dict": clean_state_dict(model.state_dict()),
        "ema_state_dict": clean_state_dict(ema.state_dict()),
        "ema_updates": ema.updates,
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_class": getattr(
            optimizer, "checkpoint_class_name", optimizer.__class__.__name__
        ),
        "scaler_state_dict": scaler.state_dict(),
        "best_sdr": best_sdr,
        "validation_metric": VALIDATION_METRIC,
        "avg_loss": avg_loss,
        "stems": STEMS,
        "model_config": asdict(model.config),
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
    }
    if extra_metrics:
        payload.update(extra_metrics)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def prune_old_checkpoints(
    folder: str,
    keep: int = 3,
    config: ModelConfig | None = None,
    by_sdr: bool = False,
) -> None:
    if keep <= 0:
        return
    paths: list[Path] = []
    for path in Path(folder).glob("*.pt"):
        if config is not None:
            try:
                checkpoint_data = torch.load(
                    path, map_location="cpu", weights_only=False
                )
            except Exception:
                continue
            try:
                if (
                    checkpoint_data.get("checkpoint_format_version", 0)
                    < CHECKPOINT_FORMAT_VERSION
                    or not model_configs_compatible(
                        checkpoint_data.get("model_config"), config
                    )
                ):
                    continue
            finally:
                del checkpoint_data
                gc.collect()
        paths.append(path)

    def sort_key(path: Path) -> tuple[float, int, float]:
        match = re.search(r"step_(\d+)", path.name)
        step_num = int(match.group(1)) if match else 0
        mtime = path.stat().st_mtime
        if by_sdr:
            sdr = checkpoint_sdr_from_path(path)
            return (sdr if sdr is not None else -float("inf"), step_num, mtime)
        return (0.0, step_num, mtime)

    paths.sort(key=sort_key)
    if len(paths) > keep:
        for path in paths[:-keep]:
            path.unlink(missing_ok=True)


def crossfade_window(
    length: int,
    overlap: int,
    fade_in: bool,
    fade_out: bool,
    device: torch.device,
    dtype: torch.dtype,
    fade_in_length: int | None = None,
    fade_out_length: int | None = None,
) -> torch.Tensor:
    window = torch.ones(length, device=device, dtype=dtype)
    in_len = min(overlap if fade_in_length is None else fade_in_length, length)
    out_len = min(overlap if fade_out_length is None else fade_out_length, length)
    if fade_in and in_len > 0:
        if in_len == 1:
            window[0] *= 0.5
        else:
            phase = torch.linspace(0.0, math.pi / 2.0, in_len, device=device, dtype=dtype)
            window[:in_len] *= torch.sin(phase).square()
    if fade_out and out_len > 0:
        if out_len == 1:
            window[-1] *= 0.5
        else:
            phase = torch.linspace(0.0, math.pi / 2.0, out_len, device=device, dtype=dtype)
            window[-out_len:] *= torch.sin(phase).square().flip(0)
    return window


def chunk_starts(total_length: int, chunk_size: int, overlap: int) -> list[int]:
    if total_length <= chunk_size:
        return [0]
    max_step = chunk_size - overlap
    if max_step <= 0:
        raise ValueError("Overlap must be smaller than chunk size.")
    # Distribute starts evenly from 0 to (total_length - chunk_size) so every
    # chunk on a full track has length == chunk_size (100% real audio, zero
    # backwards reflect-padding on the final chunk) with overlap >= `overlap`.
    span = total_length - chunk_size
    num_intervals = int(math.ceil(span / max_step))
    return [
        int(round(index * span / num_intervals))
        for index in range(num_intervals + 1)
    ]


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.inference_mode()
def separate_tensor(
    model: StemSeparator,
    mixture: torch.Tensor,
    chunk_size: int,
    overlap: int,
    device: torch.device,
    precision: str = "fp32",
    show_progress: bool = False,
    mask_deadzone: float = 0.0,
) -> list[torch.Tensor]:
    if mixture.ndim != 2:
        raise ValueError("Mixture must be [channels, samples].")
    if mixture.shape[0] == 1:
        mixture = mixture.repeat(2, 1)
    if mixture.shape[0] != model.config.audio_channels:
        raise ValueError(
            f"Expected {model.config.audio_channels} channels, got {mixture.shape[0]}."
        )

    mixture = mixture.to(device=device, dtype=torch.float32)
    orig_length = mixture.shape[-1]
    if orig_length == 0:
        return [
            mixture.new_zeros(model.config.audio_channels, 0)
            for _ in range(model.config.num_stems)
        ]

    # Trim only exact leading/trailing digital silence (== 0.0) while keeping a
    # full STFT window of zero guard margin so quiet fade-ins/outros at ANY
    # non-zero amplitude are never truncated or misassigned.
    active_mask = mixture.abs().amax(dim=0) > 0.0
    if not active_mask.any():
        return [
            mixture.new_zeros(model.config.audio_channels, orig_length)
            for _ in range(model.config.num_stems)
        ]

    active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
    guard = model.config.win_length
    trim_start = max(0, int(active_indices[0].item()) - guard)
    trim_end = min(orig_length, int(active_indices[-1].item()) + 1 + guard)

    active_mix = mixture[:, trim_start:trim_end]
    total_length = active_mix.shape[-1]
    starts = chunk_starts(total_length, chunk_size, overlap)
    active_output = torch.zeros(
        model.config.num_stems,
        model.config.audio_channels,
        total_length,
        device=device,
        dtype=torch.float32,
    )
    weight_sum = torch.zeros(total_length, device=device, dtype=torch.float32)
    stft_window = torch.hann_window(model.config.win_length, device=device)
    min_stft_len = model.config.n_fft // 2 + 1

    indices: Iterable[int] = range(len(starts))
    if show_progress:
        indices = tqdm(indices, total=len(starts), desc="Separating", leave=False)

    for chunk_idx in indices:
        start = starts[chunk_idx]
        usable = min(chunk_size, total_length - start)
        chunk = active_mix[:, start : start + usable]
        chunk_len = usable
        if usable < min_stft_len:
            # torch.stft(center=True) reflect-pads by n_fft // 2, requiring
            # length >= n_fft // 2 + 1. Pad minimally and evaluate all frames
            # unmasked so no unspecified masked frames leak into iSTFT overlap-add.
            pad = min_stft_len - usable
            if usable > 1:
                reflect = min(pad, usable - 1)
                chunk = F.pad(chunk.unsqueeze(0), (0, reflect), mode="reflect").squeeze(0)
                if reflect < pad:
                    chunk = F.pad(chunk, (0, pad - reflect))
            else:
                chunk = F.pad(chunk, (0, pad))
            chunk_len = min_stft_len

        spec = make_stft(
            chunk.unsqueeze(0),
            n_fft=model.config.n_fft,
            hop_length=model.config.hop_length,
            win_length=model.config.win_length,
            window=stft_window,
        )
        with autocast_context(device, precision):
            estimated_specs = model.estimate_specs(
                spec, mask_deadzone=mask_deadzone, frame_mask=None
            )

        estimated = make_istft(
            estimated_specs,
            length=chunk_len,
            n_fft=model.config.n_fft,
            hop_length=model.config.hop_length,
            win_length=model.config.win_length,
            window=stft_window,
        ).squeeze(0)

        is_first = chunk_idx == 0
        is_last = chunk_idx == len(starts) - 1
        fade_in_len = (
            (starts[chunk_idx - 1] + chunk_size) - start
            if not is_first
            else overlap
        )
        fade_out_len = (
            (start + usable) - starts[chunk_idx + 1]
            if not is_last
            else overlap
        )
        window = crossfade_window(
            usable,
            overlap,
            fade_in=not is_first,
            fade_out=not is_last,
            device=device,
            dtype=estimated.dtype,
            fade_in_length=fade_in_len,
            fade_out_length=fade_out_len,
        )
        active_output[..., start : start + usable] += estimated[..., :usable] * window
        weight_sum[start : start + usable] += window

    active_output = active_output / weight_sum.clamp_min(1e-8)
    if mask_deadzone <= 0.0:
        residual = active_mix - active_output.sum(dim=0)
        active_output[1] = active_output[1] + residual

    if trim_start == 0 and trim_end == orig_length:
        output = active_output
    else:
        output = torch.zeros(
            model.config.num_stems,
            model.config.audio_channels,
            orig_length,
            device=device,
            dtype=torch.float32,
        )
        output[..., trim_start:trim_end] = active_output
    return [output[index] for index in range(model.config.num_stems)]


def calculate_track_sdr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    accumulation_samples: int,
    activity_threshold: float = 1e-4,
) -> float | None:
    signal_power = torch.zeros((), device=target.device, dtype=torch.float64)
    error_power = torch.zeros((), device=target.device, dtype=torch.float64)
    for start in range(0, target.shape[-1], accumulation_samples):
        end = min(start + accumulation_samples, target.shape[-1])
        target_block = target[..., start:end].double()
        prediction_block = prediction[..., start:end].double()
        signal_power += target_block.square().sum()
        error_power += (prediction_block - target_block).square().sum()

    target_rms = (signal_power / target.numel()).sqrt()
    if target_rms < activity_threshold:
        return None
    score = float(
        10.0 * torch.log10((signal_power + 1e-30) / (error_power + 1e-30))
    )
    return score if math.isfinite(score) else None


@torch.inference_mode()
def calculate_vocal_residue_db(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mixture: torch.Tensor,
    frame: int = SILENCE_FRAME,
    active_db: float = -45.0,
) -> float | None:
    pred_power = _stem_frame_power(prediction, frame)
    target_power = _stem_frame_power(target, frame)
    mixture_power = _stem_frame_power(mixture, frame)
    weight = vocal_silence_weight(
        target_power, mixture_power, floor_db=-65.0, active_db=active_db
    )
    total_weight = weight.sum()
    if float(total_weight) <= 0.0:
        return None
    ratio_db = 10.0 * torch.log10(
        (pred_power + 1e-10) / (mixture_power + 1e-10)
    ).clamp_min(-120.0)
    return float((ratio_db * weight).sum() / total_weight)


@torch.inference_mode()
def calculate_other_spill_db(
    prediction: torch.Tensor,
    target: torch.Tensor,
    vocal: torch.Tensor,
    mixture: torch.Tensor,
    frame: int = SILENCE_FRAME,
    active_db: float = -25.0,
) -> float | None:
    mixture_power = _stem_frame_power(mixture, frame)
    audible = (
        mixture_power > 1e-4 * mixture_power.amax().clamp_min(1e-12)
    ).to(mixture_power.dtype)
    active = (
        1.0
        - vocal_silence_weight(
            _stem_frame_power(vocal, frame),
            mixture_power,
            floor_db=-60.0,
            active_db=active_db,
        )
    ) * audible
    total_weight = active.sum()
    if float(total_weight) <= 0.0:
        return None
    excess = (
        _stem_frame_power(prediction, frame) - _stem_frame_power(target, frame)
    ).clamp_min(0.0)
    ratio = (excess * active).sum() / ((mixture_power * active).sum() + 1e-10)
    return float(10.0 * torch.log10(ratio.clamp_min(1e-10)))


@torch.inference_mode()
def validate(
    model: StemSeparator,
    test_dir: str,
    device: torch.device,
    chunk_size: int,
    overlap: int,
    precision: str,
    mask_deadzone: float = 0.0,
) -> tuple[
    list[float], float | None, float | None, float | None, float | None
]:
    model.eval()
    track_dirs = (
        [
            os.path.join(test_dir, name)
            for name in sorted(os.listdir(test_dir))
            if os.path.isdir(os.path.join(test_dir, name))
        ]
        if os.path.isdir(test_dir)
        else []
    )
    if not track_dirs:
        print(f"No validation tracks found under {test_dir!r}.")
        return [0.0 for _ in STEMS], None, None, None, None

    per_stem_track_scores: list[list[float]] = [[] for _ in STEMS]
    residue_scores: list[float] = []
    target_residue_scores: list[float] = []
    spill_scores: list[float] = []
    valid_tracks = 0
    progress = tqdm(track_dirs, desc="Validating", leave=False)

    for track_dir in progress:
        try:
            resolved = resolve_target_paths(track_dir)
            if resolved is None:
                raise FileNotFoundError(
                    "Track does not contain a complete two-stem or MUSDB target set."
                )
            targets: list[torch.Tensor] = []
            for stem in STEMS:
                components: list[torch.Tensor] = []
                for path in resolved[stem]:
                    audio_np, sample_rate = sf.read(
                        path,
                        dtype="float32",
                        always_2d=True,
                    )
                    audio = torch.nan_to_num(torch.from_numpy(audio_np.T))
                    if audio.shape[0] == 1:
                        audio = audio.repeat(2, 1)
                    audio = audio[:2]
                    if sample_rate != model.config.sample_rate:
                        audio = torchaudio.functional.resample(
                            audio, sample_rate, model.config.sample_rate
                        )
                    components.append(audio)
                component_length = min(audio.shape[-1] for audio in components)
                targets.append(
                    torch.stack(
                        [audio[..., :component_length] for audio in components]
                    ).sum(dim=0)
                )

            length = min(target.shape[-1] for target in targets)
            targets = [target[..., :length].to(device) for target in targets]
            mixture = torch.stack(targets).sum(dim=0)
            predictions = separate_tensor(
                model,
                mixture,
                chunk_size=chunk_size,
                overlap=overlap,
                device=device,
                precision=precision,
                show_progress=False,
                mask_deadzone=mask_deadzone,
            )
            scores = [
                calculate_track_sdr(
                    pred,
                    target,
                    accumulation_samples=chunk_size,
                )
                for pred, target in zip(predictions, targets)
            ]
            residue = calculate_vocal_residue_db(
                predictions[0], targets[0], mixture
            )
            target_residue = calculate_vocal_residue_db(
                targets[0], targets[0], mixture
            )
            spill = calculate_other_spill_db(
                predictions[1], targets[1], targets[0], mixture
            )
            if residue is not None:
                residue_scores.append(residue)
            if target_residue is not None:
                target_residue_scores.append(target_residue)
            if spill is not None:
                spill_scores.append(spill)
            for index, score in enumerate(scores):
                if score is not None:
                    per_stem_track_scores[index].append(score)
            valid_tracks += 1
            leak_text = f" | leak: {residue:.1f} dB" if residue is not None else ""
            if spill is not None:
                leak_text += f" | spill: {spill:.1f} dB"
            progress.set_postfix_str(
                " | ".join(
                    f"{stem}: {score:.3f}" if score is not None else f"{stem}: inactive"
                    for stem, score in zip(STEMS, scores)
                )
                + leak_text
            )
            del predictions, mixture, targets
        except Exception as error:
            print(f"\nSkipping {track_dir}: {error}")

    if valid_tracks == 0 or not any(per_stem_track_scores):
        return [0.0 for _ in STEMS], None, None, None, None
    means = [
        sum(scores) / len(scores) if scores else float("nan")
        for scores in per_stem_track_scores
    ]
    all_scores = [
        score
        for scores in per_stem_track_scores
        for score in scores
        if math.isfinite(score)
    ]
    combined = sum(all_scores) / len(all_scores) if all_scores else None
    residue_mean = (
        sum(residue_scores) / len(residue_scores) if residue_scores else None
    )
    target_residue_mean = (
        sum(target_residue_scores) / len(target_residue_scores)
        if target_residue_scores
        else None
    )
    spill_mean = sum(spill_scores) / len(spill_scores) if spill_scores else None
    return means, combined, residue_mean, target_residue_mean, spill_mean


def train(
    model: StemSeparator,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_module: SeparationLoss,
    device: torch.device,
    args: argparse.Namespace,
    checkpoint_path: str | None,
) -> None:
    model.to(device)
    loss_module.to(device)
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda" and args.precision == "fp16",
    )
    step = 0
    best_sdr = -float("inf")
    avg_loss = 0.0
    checkpoint_data: dict | None = None

    if checkpoint_path:
        checkpoint_data = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        saved_config = checkpoint_data.get("model_config")
        if not model_configs_compatible(saved_config, model.config):
            raise RuntimeError(
                "Checkpoint architecture mismatch: saved model_config does not "
                "match current ModelConfig."
            )
        model_state = checkpoint_data.get("model_state_dict", checkpoint_data)
        report = load_matching_state_dict(model, model_state)
        if not report.is_exact:
            raise RuntimeError(
                "Checkpoint does not exactly match the model: "
                f"matched {report.matched}/{report.expected} tensors, "
                f"{len(report.skipped)} incoming tensors incompatible, "
                f"{len(report.missing)} required tensors missing."
            )
        print(f"Loaded all {report.matched} model tensors from {checkpoint_path}.")

    ema = EMA(model, decay=args.ema_decay)

    if checkpoint_data is not None:
        if "ema_state_dict" in checkpoint_data:
            ema_report = ema.load_state_dict(
                checkpoint_data["ema_state_dict"],
                updates=int(checkpoint_data.get("ema_updates", 0)),
            )
            if not ema_report.is_exact:
                raise RuntimeError(
                    "Exact model checkpoint has an incomplete EMA state: "
                    f"{ema_report.matched}/{ema_report.expected} tensors matched."
                )
            print(f"Loaded complete EMA state at update {ema.updates}.")

        step = int(checkpoint_data.get("step", 0))
        best_sdr = float(checkpoint_data.get("best_sdr", best_sdr))
        avg_loss = float(checkpoint_data.get("avg_loss", 0.0))

        expected_opt_class = getattr(
            optimizer, "checkpoint_class_name", optimizer.__class__.__name__
        )
        if args.reset_optimizer:
            print(
                f"Loaded exact weights; --reset_optimizer starts a fresh "
                f"{expected_opt_class} while keeping EMA and step={step}."
            )
        else:
            saved_optimizer_class = checkpoint_data.get("optimizer_class")
            compatible_opt_classes = {expected_opt_class}
            if expected_opt_class == "Prodigy":
                compatible_opt_classes.add("FusedProdigy")
            if saved_optimizer_class not in compatible_opt_classes:
                raise RuntimeError(
                    f"Checkpoint optimizer is {saved_optimizer_class!r}, expected "
                    f"{expected_opt_class!r}. Pass --reset_optimizer to switch optimizers."
                )
            if "optimizer_state_dict" not in checkpoint_data:
                raise RuntimeError("Continuation checkpoint has no optimizer state.")
            optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])
            apply_training_schedule(model, optimizer, args, step)

        saved_scaler_state = checkpoint_data.get("scaler_state_dict")
        if scaler.is_enabled() and saved_scaler_state:
            scaler.load_state_dict(saved_scaler_state)
        del checkpoint_data
        checkpoint_data = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        best_checkpoint = find_best_checkpoint(
            "best_ckpts",
            model.config,
            validation_metric=VALIDATION_METRIC,
        )
        best_checkpoint_sdr = (
            checkpoint_sdr_from_path(best_checkpoint)
            if best_checkpoint is not None
            else None
        )
        if best_checkpoint_sdr is not None and best_checkpoint_sdr > best_sdr:
            best_sdr = best_checkpoint_sdr
            print(
                f"Recovered newer best SDR {best_sdr:.4f} dB from {best_checkpoint}."
            )
        optimizer_status = "Fresh" if args.reset_optimizer else "Resuming"
        resume_scale = apply_training_schedule(model, optimizer, args, step)
        print(
            f"{optimizer_status} {optimizer.__class__.__name__} at step {step} "
            f"(schedule={resume_scale:.4f}, weight_decay={args.weight_decay * resume_scale:.2e}, "
            f"drop_path={args.drop_path * resume_scale:.4f}, grad_accum={args.grad_accumulation})."
        )

    if args.compile:
        model.encoder.compile_layers(mode="default")
        print(
            f"Compiled SubRoFormer PreBlock, {len(model.encoder.time_layers) + len(model.encoder.freq_layers)} "
            "fine-rate (unpatched) Gated-RoPE axial blocks, GEGLUFusion, and PostBlock."
        )

    stft_window = loss_module.window
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(
        initial=step,
        total=args.max_steps if args.max_steps > 0 else None,
        dynamic_ncols=True,
        disable=None,
        mininterval=0.5,
        bar_format="{desc} | {n_fmt} steps [{elapsed}, {rate_fmt}{postfix}]",
    )
    data_iterator = iter(dataloader)
    stop_requested = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        progress.write(
            "Stop requested; finishing the current optimizer step and saving. "
            "Press Ctrl+C again to force an immediate exit."
        )

    previous_sigint_handler = signal.signal(signal.SIGINT, request_stop)

    while not stop_requested:
        if args.max_steps > 0 and step >= args.max_steps:
            progress.write(f"Reached --max_steps={args.max_steps}; finishing training.")
            break

        apply_training_schedule(model, optimizer, args, step)
        model.train()
        accumulated_loss_tensor = torch.zeros((), device=device)
        latest_metrics: dict[str, torch.Tensor] = {}
        completed_accumulation = True

        for _micro_step in range(args.grad_accumulation):
            try:
                mixture_audio, target_audio = next(data_iterator)
            except StopIteration:
                data_iterator = iter(dataloader)
                mixture_audio, target_audio = next(data_iterator)

            mixture_audio = mixture_audio.to(device, non_blocking=True)
            target_audio = target_audio.to(device, non_blocking=True)
            mixture_spec = make_stft(
                mixture_audio,
                n_fft=model.config.n_fft,
                hop_length=model.config.hop_length,
                win_length=model.config.win_length,
                window=stft_window,
            )

            with autocast_context(device, args.precision):
                estimates = model.estimate_specs(
                    mixture_spec, mask_deadzone=0.0
                )
            loss, latest_metrics = loss_module.compute_from_estimates(
                estimates,
                mixture_spec,
                target_audio,
                mixture_audio,
            )
            scaled_loss = loss / args.grad_accumulation

            if not torch.isfinite(loss):
                print(f"Non-finite loss at step {step}; discarding gradients.")
                optimizer.zero_grad(set_to_none=True)
                accumulated_loss_tensor.zero_()
                completed_accumulation = False
                break

            scaler.scale(scaled_loss).backward()
            accumulated_loss_tensor.add_(loss.detach())
            del estimates, loss, scaled_loss

        if not completed_accumulation:
            continue

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip, error_if_nonfinite=False
        )
        if not torch.isfinite(grad_norm):
            print(f"Non-finite gradient norm at step {step}; skipping optimizer step.")
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        ema.update()

        step += 1
        accumulated_loss = float(
            accumulated_loss_tensor.div_(args.grad_accumulation)
        )
        avg_loss = (
            accumulated_loss
            if step == 1
            else 0.995 * avg_loss + 0.005 * accumulated_loss
        )
        current_lr = (
            optimizer.param_groups[0].get("d", 1.0) * optimizer.param_groups[0]["lr"]
        )
        progress.set_description(
            f"Step {step} | loss {accumulated_loss:.4f} | avg {avg_loss:.4f} "
            f"| lr {current_lr:.2e} | grad {float(grad_norm):.2f} "
            f"| best {best_sdr:.4f}",
            refresh=False,
        )
        if latest_metrics:
            (
                wave,
                main_stft,
                mrstft,
                vocal_db,
                mask_mag,
                residue_wave,
                residue_mask,
            ) = torch.stack(
                (
                    latest_metrics["wave"],
                    latest_metrics["main_stft"],
                    latest_metrics["mrstft"],
                    latest_metrics["vocal_level_db"],
                    latest_metrics["vocal_mask_mag"],
                    latest_metrics["silence_wave"],
                    latest_metrics["silence_mask"],
                )
            ).float().cpu().tolist()
            progress.set_postfix(
                wave=f"{wave:.3f}",
                stft=f"{main_stft:.3f}",
                mr=f"{mrstft:.3f}",
                vdb=f"{vocal_db:+.1f}",
                vmask=f"{mask_mag:.3f}",
                sil=f"{residue_wave:.3f}/{residue_mask:.3f}",
                refresh=False,
            )
        progress.update(1)

        if step % args.checkpoint_steps == 0:
            regular_path = f"ckpts/checkpoint_step_{step}.pt"
            save_checkpoint(
                regular_path,
                model,
                ema,
                optimizer,
                scaler,
                step,
                best_sdr,
                avg_loss,
            )
            prune_old_checkpoints("ckpts", keep=3, config=model.config)

            with ema.average_parameters():
                compiler_context = (
                    torch.compiler.set_stance("force_eager")
                    if args.compile and hasattr(torch.compiler, "set_stance")
                    else contextlib.nullcontext()
                )
                with compiler_context:
                    (
                        stem_scores,
                        combined_sdr,
                        vocal_residue_db,
                        target_residue_db,
                        other_spill_db,
                    ) = validate(
                        model,
                        args.test_dir,
                        device,
                        chunk_size=args.segment_samples,
                        overlap=args.inference_overlap,
                        precision="fp32",
                        mask_deadzone=0.0,
                    )

            previous_best = best_sdr
            improved = combined_sdr is not None and combined_sdr > previous_best
            if combined_sdr is None:
                print("\nValidation produced no valid tracks; best SDR was not changed.")
            else:
                score_text = ", ".join(
                    f"{stem}: {score:.4f} dB"
                    for stem, score in zip(STEMS, stem_scores)
                )
                residue_text = (
                    f", vocal residue: {vocal_residue_db:.1f} dB"
                    if vocal_residue_db is not None
                    else ""
                )
                if target_residue_db is not None:
                    residue_text += f" (target {target_residue_db:.1f} dB)"
                if other_spill_db is not None:
                    residue_text += f", instrumental spill: {other_spill_db:.1f} dB"
                print(
                    f"\nValidation step {step} "
                    f"(EMA, mean full-track SDR): "
                    f"{score_text}, combined: {combined_sdr:.4f} dB"
                    f"{residue_text}"
                )
                if improved:
                    best_sdr = combined_sdr

            if improved:
                save_checkpoint(
                    regular_path,
                    model,
                    ema,
                    optimizer,
                    scaler,
                    step,
                    best_sdr,
                    avg_loss,
                )

            if improved and combined_sdr is not None:
                best_path = (
                    f"best_ckpts/checkpoint_step_{step}_sdr_{combined_sdr:.4f}.pt"
                )
                save_checkpoint(
                    best_path,
                    model,
                    ema,
                    optimizer,
                    scaler,
                    step,
                    best_sdr,
                    avg_loss,
                    extra_metrics={
                        "vocal_residue_db": vocal_residue_db,
                        "target_residue_db": target_residue_db,
                        "other_spill_db": other_spill_db,
                        "mask_deadzone": args.mask_deadzone,
                    },
                )
                prune_old_checkpoints(
                    "best_ckpts", keep=2, config=model.config, by_sdr=True
                )
                print(f"New best checkpoint: {best_path}\n")
            elif combined_sdr is not None:
                print(f"Best combined SDR remains {best_sdr:.4f} dB.\n")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    progress.close()
    signal.signal(signal.SIGINT, previous_sigint_handler)
    try:
        if "data_iterator" in locals() and hasattr(data_iterator, "_shutdown_workers"):
            data_iterator._shutdown_workers()
    except Exception:
        pass
    try:
        del data_iterator
    except Exception:
        pass
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if step > 0:
        stopped_path = f"ckpts/checkpoint_step_{step}.pt"
        save_checkpoint(
            stopped_path,
            model,
            ema,
            optimizer,
            scaler,
            step,
            best_sdr,
            avg_loss,
        )
        prune_old_checkpoints("ckpts", keep=3, config=model.config)
        print(f"Training stopped cleanly; checkpoint saved to {stopped_path}.")


def model_config_from_args(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        win_length=args.win_length,
        audio_channels=2,
        num_stems=len(STEMS),
        num_bands=124,
        dim=args.model_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        ffn_mult=args.ffn_mult,
        patch_size=1,
        dropout=args.dropout,
        drop_path=args.drop_path,
        use_checkpoint=args.ckpt,
    )


def inspect_checkpoint_config(
    checkpoint_path: str,
    fallback: ModelConfig,
) -> ModelConfig:
    checkpoint_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    try:
        saved_stems = tuple(checkpoint_data.get("stems", STEMS))
        if saved_stems != STEMS:
            raise ValueError(
                f"Checkpoint stems {saved_stems} do not match this script's STEMS {STEMS}."
            )
        config_data = checkpoint_data.get("model_config")
        if not config_data:
            return fallback
        valid_fields = ModelConfig.__dataclass_fields__.keys()
        filtered = {
            key: value for key, value in config_data.items() if key in valid_fields
        }
        return ModelConfig(**filtered)
    finally:
        del checkpoint_data
        gc.collect()


def load_inference_weights(
    model: StemSeparator,
    checkpoint_path: str,
) -> None:
    checkpoint_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    try:
        state = checkpoint_data.get("ema_state_dict") or checkpoint_data.get(
            "model_state_dict"
        )
        if state is None:
            state = checkpoint_data
        report = load_matching_state_dict(model, state)
        if not report.is_exact:
            raise RuntimeError(
                "Checkpoint architecture mismatch: "
                f"loaded {report.matched}/{report.expected} required tensors; "
                f"{len(report.skipped)} incoming tensors were incompatible and "
                f"{len(report.missing)} required tensors were missing."
            )
        print(f"Loaded EMA/model weights from {checkpoint_path}.")
    finally:
        del checkpoint_data
        gc.collect()


def read_input_audio(path: str, sample_rate: int) -> torch.Tensor:
    audio_np, source_sr = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio_np.T)
    audio = torch.nan_to_num(audio)
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2]
    if source_sr != sample_rate:
        audio = torchaudio.functional.resample(audio, source_sr, sample_rate)
    return audio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="124-band Residual SubRoFormer MVSEP Separator"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--infer", action="store_true")

    parser.add_argument("--data_dirs", type=str, default="train1,train2")
    parser.add_argument("--data_weights", type=str, default="1,1")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--test_dir", type=str, default="test")
    parser.add_argument("--input_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--reset_optimizer", action="store_true")
    parser.add_argument("--fresh", action="store_true")

    parser.add_argument("--sample_rate", type=int, default=44_100)
    parser.add_argument("--n_fft", type=int, default=4096)
    parser.add_argument("--hop_length", type=int, default=512)
    parser.add_argument("--win_length", type=int, default=2048)
    parser.add_argument("--segment_seconds", type=float, default=8)
    parser.add_argument(
        "--inference_overlap_seconds",
        type=float,
        default=None,
        help="Inference/validation overlap in seconds (default: 0.30 * --segment_seconds).",
    )
    parser.add_argument("--model_dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument(
        "--num_heads",
        type=int,
        default=None,
        help="Attention heads (default: model_dim // 32 for 32-d FlashAttention heads).",
    )
    parser.add_argument("--ffn_mult", type=float, default=3.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--drop_path", type=float, default=0.08)
    parser.add_argument(
        "--ckpt", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--triton",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use custom fused Triton CUDA kernels by default (disable with --no-triton).",
    )
    parser.add_argument("--compile", action="store_true")

    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Total optimizer steps (0 = infinite/open-ended with Robbins-Monro decay).",
    )
    parser.add_argument(
        "--lr_decay_start",
        type=int,
        default=50_000,
        help="Step where Robbins-Monro decay starts when --max_steps=0.",
    )
    parser.add_argument(
        "--lr_decay_horizon",
        type=int,
        default=200_000,
        help="Decay horizon scale H for (1 + (step - start)/H)^(-0.75) when --max_steps=0.",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accumulation", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--dataset_size", type=int, default=50_000)
    parser.add_argument("--remix_probability", type=float, default=0.75)
    parser.add_argument("--checkpoint_steps", type=int, default=8_000)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--slice_p", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--ema_decay", type=float, default=0.9996)
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp16", "fp32"),
        default=None,
        help="Compute precision (default: bf16 with fp32 residual stream for --train, IEEE fp32 for --infer).",
    )
    parser.add_argument(
        "--mask_deadzone",
        type=float,
        default=0.0,
        help=(
            "Optional inference soft-threshold on estimated vocal magnitude relative "
            "to mixture. Default 0.0 avoids active-bin shrinkage and preserves max SDR."
        ),
    )
    parser.add_argument("--silence_weight", type=float, default=0.0)
    parser.add_argument("--mask_silence_weight", type=float, default=0.0)
    parser.add_argument("--silence_margin", type=float, default=1.5)
    parser.add_argument("--silence_floor_db", type=float, default=-65.0)
    parser.add_argument("--silence_active_db", type=float, default=-54.0)
    parser.add_argument("--sdr_weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def validate_runtime_args(args: argparse.Namespace) -> None:
    if args.precision is None:
        args.precision = "fp32" if args.infer else "bf16"
    if args.num_heads is None:
        args.num_heads = (
            max(1, args.model_dim // 32) if args.model_dim % 32 == 0 else 8
        )
    positive_integer_fields = (
        "batch_size",
        "grad_accumulation",
        "dataset_size",
        "checkpoint_steps",
        "num_heads",
        "lr_decay_horizon",
    )
    for field in positive_integer_fields:
        if getattr(args, field) <= 0:
            raise ValueError(f"--{field} must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num_workers cannot be negative.")
    if args.max_steps < 0:
        raise ValueError("--max_steps cannot be negative.")
    if args.lr_decay_start < 0:
        raise ValueError("--lr_decay_start cannot be negative.")
    if not 0.0 <= args.drop_path < 1.0:
        raise ValueError("--drop_path must be in [0, 1).")
    if args.ffn_mult <= 0.0:
        raise ValueError("--ffn_mult must be positive.")
    if args.grad_clip <= 0.0:
        raise ValueError("--grad_clip must be positive.")
    if args.weight_decay < 0.0:
        raise ValueError("--weight_decay cannot be negative.")
    if args.slice_p <= 0:
        raise ValueError("--slice_p must be positive.")
    if not 0.0 <= args.remix_probability <= 1.0:
        raise ValueError("--remix_probability must be in [0, 1].")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema_decay must be in [0, 1).")
    if args.segment_seconds <= 0.0:
        raise ValueError("--segment_seconds must be positive.")
    if args.inference_overlap_seconds is None:
        args.inference_overlap_seconds = 0.30 * args.segment_seconds
    if args.inference_overlap_seconds < 0.0:
        raise ValueError("--inference_overlap_seconds cannot be negative.")
    if args.dataset_size < args.batch_size:
        raise ValueError("--dataset_size must be at least --batch_size.")
    if args.mask_deadzone < 0.0 or args.mask_deadzone >= 1.0:
        raise ValueError("--mask_deadzone must be in [0, 1).")
    if args.silence_weight < 0.0 or args.mask_silence_weight < 0.0:
        raise ValueError("Silence loss weights cannot be negative.")
    if args.sdr_weight < 0.0:
        raise ValueError("--sdr_weight cannot be negative.")
    if args.silence_floor_db >= args.silence_active_db:
        raise ValueError(
            "--silence_floor_db must be below --silence_active_db."
        )


def main() -> None:
    global USE_TRITON_KERNELS
    args = build_parser().parse_args()
    validate_runtime_args(args)
    USE_TRITON_KERNELS = bool(args.triton and TRITON_AVAILABLE)
    os.makedirs("ckpts", exist_ok=True)
    os.makedirs("best_ckpts", exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Enforce true 23-bit IEEE fp32 (disable 10-bit TF32 truncation) so
        # fp32 layers (BandSplit, MaskHead, residual stream, and --precision fp32)
        # never suffer a ~60-64 dB mantissa floor.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    args.segment_samples = int(round(args.segment_seconds * args.sample_rate))
    args.inference_overlap = int(
        round(args.inference_overlap_seconds * args.sample_rate)
    )
    if args.segment_samples < args.win_length:
        raise ValueError(
            "Training/inference segments must contain at least one full STFT window."
        )
    if args.inference_overlap >= args.segment_samples:
        raise ValueError("Inference overlap must be smaller than the segment length.")

    config = model_config_from_args(args)
    checkpoint_path = args.checkpoint_path
    if checkpoint_path is None:
        if args.train and not args.fresh:
            checkpoint_path = find_latest_compatible_checkpoint(config, "ckpts")
            if checkpoint_path is None and find_latest_checkpoint("ckpts") is not None:
                print(
                    f"No compatible v{CHECKPOINT_FORMAT_VERSION} auto-resume checkpoint "
                    "was found in ckpts/. Starting fresh run of the new architecture."
                )
            elif checkpoint_path is not None:
                print(
                    f"Auto-resuming training from {checkpoint_path}. "
                    "Use --fresh to start a new run instead."
                )
        elif args.infer:
            checkpoint_path = (
                find_latest_compatible_checkpoint(config, "ckpts")
                if args.latest
                else find_best_checkpoint("best_ckpts", config)
            )

    # Offset RNG seed by resumed step so auto-resumed runs never replay step-0 data
    resume_step = peek_checkpoint_step(checkpoint_path) if args.train else 0
    effective_seed = (args.seed + resume_step * 100_003) % (2**31 - 1)
    seed_everything(effective_seed)

    if args.infer and checkpoint_path:
        config = inspect_checkpoint_config(checkpoint_path, config)
        args.segment_samples = int(round(args.segment_seconds * config.sample_rate))
        args.inference_overlap = int(
            round(args.inference_overlap_seconds * config.sample_rate)
        )
        if args.segment_samples < config.win_length:
            raise ValueError(
                "Inference segment must contain at least one checkpoint STFT window."
            )
        if args.inference_overlap >= args.segment_samples:
            raise ValueError("Inference overlap must be smaller than segment length.")

    if device.type == "cuda" and args.precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            print("CUDA device lacks BF16 support; falling back to FP16.")
            args.precision = "fp16"

    model = StemSeparator(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    encoder_count = sum(
        parameter.numel() for parameter in model.encoder.parameters()
    )
    mask_count = sum(
        parameter.numel() for parameter in model.mask_head.parameters()
    )
    print(
        f"124-band Residual SubRoFormer (1 pre + {config.depth}x axial[unpatched] + 1 post) "
        f"parameters: {parameter_count / 1e6:.2f}M (encoder: {encoder_count / 1e6:.2f}M, "
        f"mask head: {mask_count / 1e6:.2f}M) | triton_fused={'on' if USE_TRITON_KERNELS and device.type == 'cuda' else 'off'}"
    )

    if args.train:
        if checkpoint_path:
            print(f"Checkpoint selected: {checkpoint_path} (RNG seed offset by step {resume_step})")
        dataset = build_training_dataset(args, config)
        generator = torch.Generator()
        generator.manual_seed(effective_seed)
        use_pin_memory = device.type == "cuda"
        use_persistent = args.num_workers > 0
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=use_pin_memory,
            persistent_workers=use_persistent,
            prefetch_factor=2 if args.num_workers > 0 else None,
            worker_init_fn=training_worker_init,
            generator=generator,
            drop_last=True,
        )
        optimizer = build_optimizer(
            model,
            weight_decay=args.weight_decay,
            slice_p=args.slice_p,
        )
        loss_module = SeparationLoss(
            config,
            LossConfig(
                sdr_weight=args.sdr_weight,
                silence_weight=args.silence_weight,
                mask_silence_weight=args.mask_silence_weight,
                silence_margin=args.silence_margin,
                silence_floor_db=args.silence_floor_db,
                silence_active_db=args.silence_active_db,
            ),
        )
        train(
            model,
            dataloader,
            optimizer,
            loss_module,
            device,
            args,
            checkpoint_path,
        )
        return

    if not args.input_file:
        raise ValueError("--input_file is required for inference.")
    if not checkpoint_path:
        raise FileNotFoundError("No checkpoint was supplied or found.")

    load_inference_weights(model, checkpoint_path)
    model.to(device).eval()
    if args.compile:
        model.encoder.compile_layers(mode="default")
    mixture = read_input_audio(args.input_file, config.sample_rate)
    predictions = separate_tensor(
        model,
        mixture,
        chunk_size=args.segment_samples,
        overlap=args.inference_overlap,
        device=device,
        precision=args.precision,
        show_progress=True,
        mask_deadzone=args.mask_deadzone,
    )
    input_prefix = Path(args.input_file).stem
    for stem, prediction in zip(STEMS, predictions):
        output_path = os.path.join(args.output_dir, f"{input_prefix}_{stem}.wav")
        sf.write(
            output_path,
            prediction.cpu().numpy().T,
            config.sample_rate,
            subtype="FLOAT",
        )
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()