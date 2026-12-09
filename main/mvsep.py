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
    ) -> torch.Tensor:
        """`key_mask`: optional `[batch_eff, seq_len]` (1 = real token). Padded tokens are
        excluded as attention keys; their own outputs are unspecified."""
        batch_eff, seq_len, dim = x.shape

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

    def compile_layers(self, mode: str = "default") -> None:
        self.temporal_mixer.compile(mode=mode, dynamic=False)
        self.time_layer.compile(mode=mode, dynamic=False)
        self.freq_layer.compile(mode=mode, dynamic=False)

    @staticmethod
    def _run_unit(
        module: nn.Module,
        x: torch.Tensor,
        use_checkpoint: bool,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Only pass the mask when there is one, so the unmasked (training) call
        # signature and compiled graphs are unchanged.
        args = (x,) if mask is None else (x, mask)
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
        t_in = x.permute(0, 2, 1, 3).reshape(batch * bands, frames, dim)
        t_mixed = self._run_unit(
            self.temporal_mixer, t_in, should_checkpoint, t_mask
        )
        x_mixed = t_mixed.reshape(batch, bands, frames, dim).permute(0, 2, 1, 3)

        if keep_t is not None and isinstance(keep_t, float) and keep_t == 0.0:
            x = x_mixed
        else:
            t_out = self._run_unit(self.time_layer, t_mixed, should_checkpoint, t_mask)
            t_out = t_out.reshape(batch, bands, frames, dim).permute(0, 2, 1, 3)
            x = t_out if keep_t is None else x_mixed + (t_out - x_mixed) * keep_t

        if keep_f is not None and isinstance(keep_f, float) and keep_f == 0.0:
            return x
        f_in = x.reshape(batch * frames, bands, dim)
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

    def compile_layers(self, mode: str = "default") -> None:
        self.pre_block.compile_layers(mode=mode)
        for unit in (*self.freq_layers, *self.time_layers):
            unit.compile(mode=mode, dynamic=False)
        self.geglu_fusion.compile(mode=mode, dynamic=False)
        self.post_block.compile_layers(mode=mode)

    @staticmethod
    def _run_module(
        module: nn.Module,
        x: torch.Tensor,
        use_checkpoint: bool,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        args = (x,) if mask is None else (x, mask)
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
        for layer_idx, (freq_layer, time_layer) in enumerate(
            zip(self.freq_layers, self.time_layers)
        ):
            block_offset = 2 * (layer_idx + 1)
            p_freq = self.drop_path * block_offset / total_blocks
            keep_f = self._drop_keep_mask(batch, p_freq, h.device, h.dtype)
            if not (isinstance(keep_f, float) and keep_f == 0.0):
                freq_in = h.reshape(batch * frames, bands, dim)
                freq_out = self._run_module(
                    freq_layer, freq_in, should_checkpoint
                )
                freq_out = freq_out.reshape(batch, frames, bands, dim)
                h = freq_out if keep_f is None else h + (freq_out - h) * keep_f

            p_time = self.drop_path * (block_offset + 1) / total_blocks
            keep_t = self._drop_keep_mask(batch, p_time, h.device, h.dtype)
            if not (isinstance(keep_t, float) and keep_t == 0.0):
                time_in = h.permute(0, 2, 1, 3).reshape(
                    batch * bands, frames, dim
                )
                time_out = self._run_module(
                    time_layer, time_in, should_checkpoint, t_mask
                )
                time_out = time_out.reshape(
                    batch, bands, frames, dim
                ).permute(0, 2, 1, 3)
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
        return self.output_norm(u)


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
        # Compute exact frame power directly from un-overlapped normalized spectrogram bins
        frame_power = real_imag.square().mean(dim=(2, 3, 4)).unsqueeze(-1)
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

        wave_loss = mixture_normalized_wave_mse(pred_audio, target_audio, mix_power)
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

        mix_mid, mix_side = mid_side(mixture_stem)
        mid_anchor = torch.maximum(
            mix_mid.square().mean(dim=-1), 0.05 * mix_power
        ).detach()
        side_anchor = torch.maximum(
            mix_side.square().mean(dim=-1), 0.05 * mix_power
        ).detach()
        pred_mid, pred_side = mid_side(pred_audio)
        true_mid, true_side = mid_side(target_audio)
        midside_loss = 0.5 * (
            mixture_normalized_wave_mse(pred_mid, true_mid, mid_anchor)
            + mixture_normalized_wave_mse(pred_side, true_side, side_anchor)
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
            if active_segments.any():
                vocal_level_db = (
                    20.0
                    * torch.log10(
                        (pred_vocal_rms[active_segments] + 1e-8)
                        / (true_vocal_rms[active_segments] + 1e-8)
                    )
                ).mean()
            else:
                vocal_level_db = pred_audio.new_tensor(0.0)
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


def build_optimizer(
    model: nn.Module,
    weight_decay: float,
    slice_p: int,
    eps: float = 1e-12,
) -> torch.optim.Optimizer:
    from prodigyopt import Prodigy

    param_groups = split_decay_parameters(model, weight_decay)
    return Prodigy(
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
        "optimizer_class": optimizer.__class__.__name__,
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

        expected_opt_class = optimizer.__class__.__name__
        if args.reset_optimizer:
            print(
                f"Loaded exact weights; --reset_optimizer starts a fresh "
                f"{expected_opt_class} while keeping EMA and step={step}."
            )
        else:
            saved_optimizer_class = checkpoint_data.get("optimizer_class")
            if saved_optimizer_class != expected_opt_class:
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
    args = build_parser().parse_args()
    validate_runtime_args(args)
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
        f"mask head: {mask_count / 1e6:.2f}M)"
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