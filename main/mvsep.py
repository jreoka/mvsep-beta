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
CHECKPOINT_FORMAT_VERSION = 3
RUNTIME_CONFIG_FIELDS = frozenset(
    {
        "use_checkpoint",
        "dropout",
        "drop_path",
        "sfc_chunk_rows",
        "pupum2d_repo",
        "pupum2d_subdir",
        "pupum2d_dir",
        "pupum2d_branch",
        "pupum2d_device",
    }
)

# Exact 3-band complementary zero-phase crossover specs at 44.1 kHz
# (n_fft, hop_length, active_bin_start, active_bin_end, num_bands)
SUBBAND_SPECS: tuple[tuple[str, int, int, int, int, int], ...] = (
    ("low", 4096, 512, 0, 65, 48),       # 0..689 Hz  (df=10.8 Hz, hop=11.6 ms)
    ("mid", 2048, 256, 16, 216, 112),    # 345..4630 Hz (df=21.5 Hz, hop=5.8 ms)
    ("high", 512, 128, 36, 257, 96),     # 3101..22050 Hz (df=86.1 Hz, hop=2.9 ms)
)
CROSSOVER_LOW = (400.0, 600.0)       # smooth raised-cosine transition (Hz)
CROSSOVER_HIGH = (3500.0, 4500.0)    # smooth raised-cosine transition (Hz)


@dataclass
class ModelConfig:
    sample_rate: int = 44_100
    n_fft: int = 2048          # primary STFT used for loss
    hop_length: int = 441
    win_length: int = 2048
    audio_channels: int = 2
    num_stems: int = len(STEMS)
    dim: int = 384
    entry_depth: int = 2       # fine-rate entry axial stages
    bottleneck_depth: int = 4  # coarse-rate (4x temporal compression) axial stages
    exit_depth: int = 2        # fine-rate exit axial stages
    coarse_factor: int = 4     # temporal downsampling ratio in bottleneck
    num_heads: int = 8
    ffn_mult: float = 4.0
    dropout: float = 0.0
    drop_path: float = 0.0
    use_checkpoint: bool = True
    sfc_dim: int = 160
    sfc_heads: int = 8
    sfc_ffn_mult: float = 4.0
    sfc_chunk_rows: int = 256
    cdf_f: int = 3             # stereo 2x2 complex deep filter freq taps (odd)
    cdf_t: int = 3             # stereo 2x2 complex deep filter time taps (odd)
    memory_tokens: int = 16    # global song/chunk timbre memory prototypes
    # Default frozen foundation conditioning: PupuM2D-Huge from Hugging Face
    use_pupum2d: bool = True
    pupum2d_repo: str = "spellbrush/PupuM2D"
    pupum2d_subdir: str = "pupum2dV2_25hz_huge"
    pupum2d_dir: str = "pretrained/PupuM2D"
    pupum2d_branch: str = "student"
    pupum2d_pool_channels: int = 128
    pupum2d_device: str = ""
    cond_in_dim: int = 1024    # 8 freq bands * 128 pooled channels for PupuM2D-Huge
    cond_num_layers: int = 33  # patch_embed + 32 transformer blocks for PupuM2D-Huge
    architecture: str = "harmonic_subband_conformer_cdf"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.audio_channels != 2:
            raise ValueError("This model requires stereo audio_channels=2.")
        if self.num_stems != len(STEMS):
            raise ValueError(f"num_stems must match STEMS ({len(STEMS)}).")
        if self.dim <= 0 or self.dim % self.num_heads != 0:
            raise ValueError("dim must be positive and divisible by num_heads.")
        if (self.dim // self.num_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE.")
        if self.entry_depth < 0 or self.bottleneck_depth <= 0 or self.exit_depth < 0:
            raise ValueError("Invalid stage depths.")
        if self.coarse_factor not in (2, 4, 8):
            raise ValueError("coarse_factor must be 2, 4, or 8.")
        if self.sfc_dim <= 0 or self.sfc_dim % self.sfc_heads != 0:
            raise ValueError("sfc_dim must be positive and divisible by sfc_heads.")
        if self.cdf_f <= 0 or self.cdf_f % 2 == 0 or self.cdf_t <= 0 or self.cdf_t % 2 == 0:
            raise ValueError("cdf_f and cdf_t must be positive odd integers.")
        if self.architecture != "harmonic_subband_conformer_cdf":
            raise ValueError(f"Unsupported architecture {self.architecture!r}.")

    @property
    def total_bands(self) -> int:
        return sum(spec[5] for spec in SUBBAND_SPECS)

    @property
    def total_stages(self) -> int:
        return self.entry_depth + self.bottleneck_depth + self.exit_depth


@dataclass
class LossConfig:
    waveform_weight: float = 1.0
    sdr_weight: float = 0.20
    main_stft_weight: float = 0.80
    mrstft_weight: float = 0.60
    midside_weight: float = 0.15
    silence_weight: float = 0.025
    mask_silence_weight: float = 0.025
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


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k.replace("_orig_mod.", "").replace("._orig_mod", ""): v
        for k, v in state_dict.items()
    }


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
# 1. Exact Complementary Variable-Rate Multi-Resolution Complex Filterbank
# =============================================================================

def _raised_cosine_ramp(freqs: torch.Tensor, f0: float, f1: float) -> torch.Tensor:
    t = ((freqs - f0) / max(f1 - f0, 1e-6)).clamp(0.0, 1.0)
    return 0.5 * (1.0 - torch.cos(math.pi * t))


class MultiSubbandBank(nn.Module):
    """Exact amplitude-complementary zero-phase 3-band filterbank:
        H_low(f) + H_mid(f) + H_high(f) == 1.0 identically at every FFT bin.
    Analyzes each band at its optimal time-frequency resolution:
        low  (0..689 Hz):     n_fft=4096, hop=512 (df=10.8 Hz, hop=11.6 ms) -> 65 active bins
        mid  (345..4630 Hz):  n_fft=2048, hop=256 (df=21.5 Hz, hop=5.8 ms)  -> 200 active bins
        high (3101..22050 Hz):n_fft=512,  hop=128 (df=86.1 Hz, hop=2.9 ms)  -> 221 active bins
    Reconstruction sums the 3 band iSTFTs directly (>73 dB worst-case crossover SNR).
    """

    def __init__(self, sample_rate: int = 44_100):
        super().__init__()
        self.sample_rate = sample_rate
        self.specs = SUBBAND_SPECS
        self.base_hop = self.specs[0][2]  # 512
        for name, n_fft, _hop, _b0, _b1, _k in self.specs:
            self.register_buffer(
                f"win_{name}", torch.hann_window(n_fft, dtype=torch.float32), persistent=False
            )
        self._filter_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_crossover(
        self, length: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (length, device)
        cached = self._filter_cache.get(key)
        if cached is not None:
            return cached
        freqs = torch.fft.rfftfreq(length, 1.0 / float(self.sample_rate)).to(device=device)
        h_low = 1.0 - _raised_cosine_ramp(freqs, CROSSOVER_LOW[0], CROSSOVER_LOW[1])
        h_high = _raised_cosine_ramp(freqs, CROSSOVER_HIGH[0], CROSSOVER_HIGH[1])
        h_mid = (1.0 - h_low - h_high).clamp_min(0.0)
        # Re-normalize defensively for exact float32 partition of unity
        total = (h_low + h_mid + h_high).clamp_min(1e-12)
        filters = (h_low / total, h_mid / total, h_high / total)
        if len(self._filter_cache) > 8:
            self._filter_cache.clear()
        self._filter_cache[key] = filters
        return filters

    def analyze(
        self, audio: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], int, int]:
        """audio: [B, C, L] -> (active_specs dict of [B, C, F_b, T_b] complex64, orig_len, pad_len)."""
        orig_len = audio.shape[-1]
        pad_rem = (-orig_len) % self.base_hop
        pad_len = orig_len + pad_rem
        audio_f = F.pad(audio.float(), (0, pad_rem)) if pad_rem > 0 else audio.float()

        edge = min(2048, max(0, pad_len - 1))
        if edge > 0:
            ext_audio = F.pad(audio_f, (edge, edge), mode="reflect")
            ext_len = pad_len + 2 * edge
        else:
            ext_audio = audio_f
            ext_len = pad_len

        h_low, h_mid, h_high = self._get_crossover(ext_len, audio_f.device)
        spec_full = torch.fft.rfft(ext_audio, n=ext_len, dim=-1)
        end = edge + pad_len
        band_waves = (
            torch.fft.irfft(spec_full * h_low, n=ext_len, dim=-1)[..., edge:end],
            torch.fft.irfft(spec_full * h_mid, n=ext_len, dim=-1)[..., edge:end],
            torch.fft.irfft(spec_full * h_high, n=ext_len, dim=-1)[..., edge:end],
        )

        active_specs: dict[str, torch.Tensor] = {}
        for (name, n_fft, hop, b0, b1, _k), wave_b in zip(self.specs, band_waves):
            win = getattr(self, f"win_{name}")
            full_stft = make_stft(wave_b, n_fft, hop, n_fft, win)  # [B, C, F_full, T_b]
            active_specs[name] = full_stft[..., b0:b1, :].contiguous()
        return active_specs, orig_len, pad_len

    def synthesize(
        self,
        active_specs: dict[str, torch.Tensor],
        orig_len: int,
        pad_len: int,
    ) -> torch.Tensor:
        """Reconstruct waveform from active subband complex specs.
        Supports both [B, C, F_b, T_b] and [B, S, C, F_b, T_b].
        """
        out_audio: torch.Tensor | None = None
        for name, n_fft, hop, b0, b1, _k in self.specs:
            act = active_specs[name].to(torch.complex64)
            freq_bins = n_fft // 2 + 1
            full_shape = list(act.shape)
            full_shape[-2] = freq_bins
            full_spec = act.new_zeros(full_shape)
            full_spec[..., b0:b1, :] = act
            win = getattr(self, f"win_{name}")
            wave_b = make_istft(full_spec, pad_len, n_fft, hop, n_fft, win)
            out_audio = wave_b if out_audio is None else (out_audio + wave_b)
        assert out_audio is not None
        return out_audio[..., :orig_len]


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def build_subband_mel_geometry(
    sample_rate: int,
    n_fft: int,
    b0: int,
    b1: int,
    num_bands: int,
    num_heads: int,
    min_bias: float = -12.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (pos_bias [H, num_bands, F_active], center_hz [num_bands])."""
    freq_bins = b1 - b0
    bin_hz = (torch.arange(b0, b1, dtype=torch.float32)) * (sample_rate / float(n_fft))
    bin_mel = _hz_to_mel(bin_hz)
    mel_min = float(bin_mel[0])
    mel_max = float(bin_mel[-1])
    centers_mel = torch.linspace(mel_min, mel_max, num_bands, dtype=torch.float32)
    centers_hz = _mel_to_hz(centers_mel).clamp_min(10.0)
    step = (mel_max - mel_min) / float(max(1, num_bands - 1))

    nearest_idx = torch.searchsorted(bin_mel, centers_mel).clamp(1, max(1, freq_bins - 1))
    local_bin_gap = (bin_mel[nearest_idx] - bin_mel[nearest_idx - 1]).clamp_min(1e-3)
    head_scales = (
        torch.tensor([1.0])
        if num_heads == 1
        else torch.linspace(0.55, 1.45, num_heads, dtype=torch.float32)
    )
    base_sigma = torch.maximum(torch.full_like(local_bin_gap, step), 0.75 * local_bin_gap)
    sigma = head_scales[:, None, None] * base_sigma[None, :, None]
    diff = bin_mel[None, None, :] - centers_mel[None, :, None]
    bias = (-0.5 * (diff / sigma.clamp_min(1e-3)).square()).clamp_min(min_bias).contiguous()
    return bias, centers_hz


# =============================================================================
# 2. Rotary Embeddings: Standard Time RoPE + Continuous Log-Frequency RoPE
# =============================================================================

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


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
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not torch.compiler.is_compiling()
            and self._cached_len >= seq_len
            and self._cos_cached.device == device
            and self._cos_cached.dtype == dtype
        ):
            return self._cos_cached[:, :seq_len], self._sin_cached[:, :seq_len]
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=dtype)[None, :, None, :]
        sin = emb.sin().to(dtype=dtype)[None, :, None, :]
        if not torch.compiler.is_compiling():
            self._cos_cached = cos
            self._sin_cached = sin
            self._cached_len = seq_len
        return cos, sin

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self._get_cos_sin(q.shape[1], q.device, q.dtype)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class LogFreqRotaryEmbedding(nn.Module):
    """Continuous Log-Frequency RoPE for exact pitch-shift / harmonic-interval equivariance:
    positions are octave coordinates u_k = log2(max(f_k, 20 Hz) / 20 Hz), so dot products
    depend purely on u_j - u_i = log2(f_j / f_i) regardless of fundamental pitch height.
    """

    def __init__(
        self,
        head_dim: int,
        band_center_hz: torch.Tensor,
        f_ref: float = 20.0,
        min_omega: float = 0.4,   # ~15.7-octave period
        max_omega: float = 32.0,  # ~0.196-octave (~2.3 semitone) period; alias-free across mid/high bands
    ):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"LogFreqRoPE requires even head_dim, got {head_dim}.")
        octaves = torch.log2(band_center_hz.float().clamp_min(f_ref) / f_ref)
        omegas = torch.logspace(
            math.log10(min_omega), math.log10(max_omega), head_dim // 2, dtype=torch.float32
        )
        angles = torch.outer(octaves, omegas)
        emb = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos_tab", emb.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin_tab", emb.sin()[None, :, None, :], persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos_tab.to(device=q.device, dtype=q.dtype)
        sin = self.sin_tab.to(device=q.device, dtype=q.dtype)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


# =============================================================================
# 3. Core Conformer-LogFreqRoPE Block, Timbre Memory & Two-Rate Backbone
# =============================================================================

def _swiglu_hidden_dim(dim: int, ffn_mult: float) -> int:
    return max(64, int(round(dim * ffn_mult * (2.0 / 3.0) / 64.0)) * 64)


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_mult: float = 4.0,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        hidden = _swiglu_hidden_dim(dim, ffn_mult)
        self.w_in = nn.Linear(dim, hidden * 2, bias=False)
        self.w_out = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        nn.init.normal_(self.w_in.weight, std=1.0 / math.sqrt(dim))
        nn.init.normal_(self.w_out.weight, std=(1.0 / math.sqrt(hidden)) * residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(self.drop(F.silu(gate) * val))


class ConformerBlock(nn.Module):
    """Axial Conformer block with gated depthwise k=7 conv, QK-RMSNorm + RoPE / LogFreqRoPE,
    FlashAttention-2, and SwiGLU FFN.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        ffn_mult: float = 4.0,
        rope: nn.Module | None = None,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

        self.conv_norm = nn.RMSNorm(dim)
        self.conv_in = nn.Linear(dim, dim * 2, bias=False)
        self.dw_conv7 = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.conv_mid_norm = nn.RMSNorm(dim)
        self.conv_out = nn.Linear(dim, dim, bias=False)

        self.attn_norm = nn.RMSNorm(dim)
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.rope = rope if rope is not None else RotaryEmbedding(self.head_dim)
        self.attn_out = nn.Linear(dim, dim, bias=False)

        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, ffn_mult=ffn_mult, dropout=dropout, residual_scale=residual_scale)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        in_std = 1.0 / math.sqrt(dim)
        nn.init.normal_(self.conv_in.weight, std=in_std)
        nn.init.zeros_(self.dw_conv7.bias)
        nn.init.normal_(self.conv_out.weight, std=in_std * residual_scale)
        nn.init.normal_(self.qkv_proj.weight, std=in_std)
        nn.init.normal_(self.attn_out.weight, std=in_std * residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_eff, seq_len, dim = x.shape

        h = self.conv_norm(x)
        u, gate_c = self.conv_in(h).chunk(2, dim=-1)
        u_t = (u * torch.sigmoid(gate_c)).transpose(1, 2)
        conv_feat = F.silu(self.conv_mid_norm(self.dw_conv7(u_t).transpose(1, 2))).to(dtype=u.dtype)
        x = x + self.drop(self.conv_out(conv_feat))

        h = self.attn_norm(x)
        q, k, v = self.qkv_proj(h).chunk(3, dim=-1)
        q = self.q_norm(q.reshape(batch_eff, seq_len, self.num_heads, self.head_dim))
        k = self.k_norm(k.reshape(batch_eff, seq_len, self.num_heads, self.head_dim))
        v = v.reshape(batch_eff, seq_len, self.num_heads, self.head_dim)
        q, k = self.rope(q, k)
        q = q.to(dtype=v.dtype)
        k = k.to(dtype=v.dtype)

        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=self.dropout if (self.dropout > 0.0 and self.training) else 0.0,
        )
        attn = attn.transpose(1, 2).reshape(batch_eff, seq_len, dim)
        x = x + self.drop(self.attn_out(attn))
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x


class TimbreMemoryModule(nn.Module):
    """Extracts M global song/chunk timbre & stereo-placement prototypes from the entire
    coarse sequence and injects them back via zero-initialized gated cross-attention.
    Lets dense chorus frames lock onto clean verse vocal identity templates.
    """

    def __init__(self, dim: int, num_heads: int = 8, num_prototypes: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.prototypes = nn.Parameter(torch.randn(1, num_prototypes, dim) * 0.02)
        self.sum_proj = nn.Linear(dim * 2, dim, bias=False)
        self.norm_p = nn.RMSNorm(dim)
        self.norm_s = nn.RMSNorm(dim)
        self.q_pool = nn.Linear(dim, dim, bias=False)
        self.kv_pool = nn.Linear(dim, dim * 2, bias=False)
        self.out_pool = nn.Linear(dim, dim, bias=False)

        self.norm_x = nn.RMSNorm(dim)
        self.norm_m = nn.RMSNorm(dim)
        self.q_inj = nn.Linear(dim, dim, bias=False)
        self.kv_inj = nn.Linear(dim, dim * 2, bias=False)
        self.out_inj = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(dim))

    def _mha(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        q_proj: nn.Linear,
        kv_proj: nn.Linear,
        o_proj: nn.Linear,
    ) -> torch.Tensor:
        b, lq, d = q_in.shape
        lk = kv_in.shape[1]
        q = q_proj(q_in).reshape(b, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = kv_proj(kv_in).chunk(2, dim=-1)
        k = k.reshape(b, lk, self.num_heads, self.head_dim).transpose(1, 2).to(q.dtype)
        v = v.reshape(b, lk, self.num_heads, self.head_dim).transpose(1, 2).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v)
        return o_proj(out.transpose(1, 2).reshape(b, lq, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T_c, K, D]
        b, t_c, k_bands, dim = x.shape
        mean_tok = x.mean(dim=2)
        max_tok = x.amax(dim=2)
        summary = self.sum_proj(torch.cat((mean_tok, max_tok), dim=-1))  # [B, T_c, D]

        p = self.prototypes.expand(b, -1, -1).to(dtype=summary.dtype, device=summary.device)
        mem = p + self._mha(
            self.norm_p(p), self.norm_s(summary), self.q_pool, self.kv_pool, self.out_pool
        )  # [B, M, D]

        # Broadcast memory back to every (t, k) token with zero-init tanh gate
        flat_x = x.reshape(b, t_c * k_bands, dim)
        inj = self._mha(
            self.norm_x(flat_x), self.norm_m(mem), self.q_inj, self.kv_inj, self.out_inj
        )
        gate = torch.tanh(self.gate).to(dtype=flat_x.dtype, device=flat_x.device)
        return (flat_x + inj * gate).reshape(b, t_c, k_bands, dim)


def align_features_to_timestamps(
    features: torch.Tensor,
    src_times: torch.Tensor,
    dst_times: torch.Tensor,
) -> torch.Tensor:
    """Linearly interpolate [B, T_src, C] from physical timestamps src_times [T_src]
    onto dst_times [T_dst] (clamping at endpoints). Matches Stem Fission's exact
    frame-center alignment between PupuM2D (25 Hz) and fine/coarse separator grids.
    """
    t_src = features.shape[1]
    if t_src == 1:
        return features.expand(-1, dst_times.shape[0], -1)
    src_t = src_times.to(device=features.device, dtype=torch.float32)
    dst_t = dst_times.to(device=features.device, dtype=torch.float32)
    idx_hi = torch.searchsorted(src_t, dst_t).clamp(1, t_src - 1)
    idx_lo = idx_hi - 1
    t_lo = src_t[idx_lo]
    t_hi = src_t[idx_hi]
    alpha = ((dst_t - t_lo) / (t_hi - t_lo).clamp_min(1e-8)).clamp(0.0, 1.0)
    alpha = alpha.to(dtype=features.dtype)[None, :, None]
    f_lo = features.index_select(1, idx_lo)
    f_hi = features.index_select(1, idx_hi)
    return f_lo + alpha * (f_hi - f_lo)


class CondAdapter(nn.Module):
    """Zero-initialized gated adapter injecting frozen frequency-aware PupuM2D-Huge
    features (Flamingo/ControlNet style; exact identity at init).
    """

    def __init__(self, ssl_in_dim: int, num_layers: int, dim: int, hidden: int = 512):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers, ssl_in_dim))
        self.fc1 = nn.Linear(ssl_in_dim, hidden, bias=False)
        self.dw_conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        ssl_states: torch.Tensor,
        target_frames: int,
        src_times: torch.Tensor,
        dst_hop_sec: float,
        dst_offset_sec: float = 0.0,
    ) -> torch.Tensor:
        # ssl_states: [B, L, T_ssl, C_ssl]
        w = torch.softmax(self.layer_weights.float(), dim=0).to(dtype=ssl_states.dtype)
        fused = torch.einsum("bltc,lc->btc", ssl_states, w)  # [B, T_ssl, C_ssl]
        dst_times = (
            torch.arange(target_frames, device=fused.device, dtype=torch.float32)
            * float(dst_hop_sec)
            + float(dst_offset_sec)
        )
        fused = align_features_to_timestamps(fused, src_times, dst_times)
        h = self.fc1(fused)
        h = F.silu(self.dw_conv(h.transpose(1, 2)).transpose(1, 2))
        out = self.fc2(h) * torch.tanh(self.gate).to(dtype=h.dtype, device=h.device)
        return out.unsqueeze(2)  # [B, T, 1, D] broadcast over bands


class TwoRateHarmonicBackbone(nn.Module):
    """Fine-rate entry -> 4x temporally compressed bottleneck w/ Timbre Memory -> fine-rate exit.
    Uses standard RoPE on time and continuous LogFreqRotaryEmbedding on frequency.
    """

    def __init__(self, config: ModelConfig, band_center_hz: torch.Tensor):
        super().__init__()
        self.dim = config.dim
        self.drop_path = config.drop_path
        self.use_checkpoint = config.use_checkpoint
        self.coarse_factor = config.coarse_factor
        self.total_stages = config.total_stages
        self.fine_hop_sec = float(SUBBAND_SPECS[0][2]) / float(config.sample_rate)
        self.coarse_hop_sec = self.fine_hop_sec * float(config.coarse_factor)
        self.coarse_offset_sec = 0.5 * float(config.coarse_factor - 1) * self.fine_hop_sec
        res_scale = 1.0 / math.sqrt(2.0 * max(1, self.total_stages))
        head_dim = config.dim // config.num_heads

        def make_stage() -> tuple[ConformerBlock, ConformerBlock]:
            t_blk = ConformerBlock(
                dim=config.dim,
                num_heads=config.num_heads,
                ffn_mult=config.ffn_mult,
                rope=RotaryEmbedding(head_dim, base=10_000.0),
                dropout=config.dropout,
                residual_scale=res_scale,
            )
            f_blk = ConformerBlock(
                dim=config.dim,
                num_heads=config.num_heads,
                ffn_mult=config.ffn_mult,
                rope=LogFreqRotaryEmbedding(head_dim, band_center_hz),
                dropout=config.dropout,
                residual_scale=res_scale,
            )
            return t_blk, f_blk

        self.entry_time = nn.ModuleList()
        self.entry_freq = nn.ModuleList()
        for _ in range(config.entry_depth):
            t_b, f_b = make_stage()
            self.entry_time.append(t_b)
            self.entry_freq.append(f_b)

        self.time_down = nn.Conv1d(
            config.dim, config.dim, kernel_size=config.coarse_factor, stride=config.coarse_factor
        )
        self.time_up = nn.ConvTranspose1d(
            config.dim, config.dim, kernel_size=config.coarse_factor, stride=config.coarse_factor
        )
        self.skip_gate = nn.Parameter(torch.full((config.dim,), 0.5))

        self.bottle_time = nn.ModuleList()
        self.bottle_freq = nn.ModuleList()
        for _ in range(config.bottleneck_depth):
            t_b, f_b = make_stage()
            self.bottle_time.append(t_b)
            self.bottle_freq.append(f_b)

        self.timbre_memory = (
            TimbreMemoryModule(config.dim, config.num_heads, config.memory_tokens)
            if config.memory_tokens > 0
            else None
        )

        self.exit_time = nn.ModuleList()
        self.exit_freq = nn.ModuleList()
        for _ in range(config.exit_depth):
            t_b, f_b = make_stage()
            self.exit_time.append(t_b)
            self.exit_freq.append(f_b)

        self.output_norm = nn.RMSNorm(config.dim)

        # Frozen PupuM2D-Huge conditioning adapters
        self.use_ssl = bool(config.use_pupum2d)
        if self.use_ssl:
            num_adapters = 1 + self.total_stages
            self.ssl_adapters = nn.ModuleList(
                CondAdapter(config.cond_in_dim, config.cond_num_layers, config.dim)
                for _ in range(num_adapters)
            )
        else:
            self.ssl_adapters = None

    def compile_layers(self, mode: str = "default") -> None:
        # All 16 ConformerBlocks share one forward code object across 4 fixed shapes
        # (fine/coarse x time/freq), two RoPE types, and train/checkpoint/eval grad modes.
        dynamo_cfg = torch._dynamo.config
        if hasattr(dynamo_cfg, "recompile_limit"):
            dynamo_cfg.recompile_limit = max(dynamo_cfg.recompile_limit, 32)
        elif hasattr(dynamo_cfg, "cache_size_limit"):
            dynamo_cfg.cache_size_limit = max(dynamo_cfg.cache_size_limit, 32)
        for grp in (
            self.entry_time, self.entry_freq,
            self.bottle_time, self.bottle_freq,
            self.exit_time, self.exit_freq,
        ):
            for unit in grp:
                unit.compile(mode=mode, dynamic=False)

    @staticmethod
    def _run_module(module: nn.Module, x: torch.Tensor, use_ckpt: bool) -> torch.Tensor:
        return checkpoint(module, x, use_reentrant=False) if use_ckpt else module(x)

    def _run_stage(
        self,
        x: torch.Tensor,
        t_layer: nn.Module,
        f_layer: nn.Module,
        stage_idx: int,
        should_ckpt: bool,
    ) -> torch.Tensor:
        b, t, k, d = x.shape
        total_blocks = max(1, 2 * self.total_stages - 1)
        p_t = self.drop_path * (2 * stage_idx) / total_blocks
        p_f = self.drop_path * (2 * stage_idx + 1) / total_blocks

        t_in = x.permute(0, 2, 1, 3).reshape(b * k, t, d)
        t_out = self._run_module(t_layer, t_in, should_ckpt).reshape(b, k, t, d).permute(0, 2, 1, 3)
        if self.training and p_t > 0.0:
            keep = (torch.rand(b, 1, 1, 1, device=x.device) < (1.0 - p_t)).to(x.dtype) / (1.0 - p_t)
            x = x + (t_out - x) * keep
        else:
            x = t_out

        f_in = x.reshape(b * t, k, d)
        f_out = self._run_module(f_layer, f_in, should_ckpt).reshape(b, t, k, d)
        if self.training and p_f > 0.0:
            keep = (torch.rand(b, 1, 1, 1, device=x.device) < (1.0 - p_f)).to(x.dtype) / (1.0 - p_f)
            x = x + (f_out - x) * keep
        else:
            x = f_out
        return x

    def forward(
        self,
        x: torch.Tensor,
        ssl_states: torch.Tensor | None = None,
        ssl_times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t_fine, k, d = x.shape
        should_ckpt = self.use_checkpoint and torch.is_grad_enabled() and x.requires_grad
        adapter_idx = 0
        stage_idx = 0

        if self.ssl_adapters is not None and ssl_states is not None:
            x = x + self.ssl_adapters[adapter_idx](ssl_states, x.shape[1], ssl_times, self.fine_hop_sec)
        adapter_idx += 1

        # 1. Fine-rate entry stages
        for t_l, f_l in zip(self.entry_time, self.entry_freq):
            x = self._run_stage(x, t_l, f_l, stage_idx, should_ckpt)
            if self.ssl_adapters is not None and ssl_states is not None:
                x = x + self.ssl_adapters[adapter_idx](ssl_states, x.shape[1], ssl_times, self.fine_hop_sec)
            stage_idx += 1
            adapter_idx += 1

        fine_skip = x

        # 2. Temporal downsample -> coarse-rate bottleneck
        cf = self.coarse_factor
        pad_t = (-t_fine) % cf
        x_flat = x.permute(0, 2, 3, 1).reshape(b * k, d, t_fine)
        if pad_t > 0:
            x_flat = F.pad(x_flat, (0, pad_t), mode="replicate")
        x_coarse = self.time_down(x_flat)  # [B*K, D, T_c]
        t_coarse = x_coarse.shape[-1]
        x = x_coarse.reshape(b, k, d, t_coarse).permute(0, 3, 1, 2).contiguous()

        for b_idx, (t_l, f_l) in enumerate(zip(self.bottle_time, self.bottle_freq)):
            x = self._run_stage(x, t_l, f_l, stage_idx, should_ckpt)
            if self.timbre_memory is not None and b_idx == len(self.bottle_time) // 2 - 1:
                x = self.timbre_memory(x)
            if self.ssl_adapters is not None and ssl_states is not None:
                x = x + self.ssl_adapters[adapter_idx](
                    ssl_states, x.shape[1], ssl_times, self.coarse_hop_sec, self.coarse_offset_sec
                )
            stage_idx += 1
            adapter_idx += 1

        # 3. Upsample back to fine rate + residual skip
        x_up = self.time_up(x.permute(0, 2, 3, 1).reshape(b * k, d, t_coarse))[..., :t_fine]
        x_up = x_up.reshape(b, k, d, t_fine).permute(0, 3, 1, 2).contiguous()
        x = x_up + fine_skip * self.skip_gate.to(dtype=x_up.dtype, device=x_up.device)

        # 4. Fine-rate exit stages
        for t_l, f_l in zip(self.exit_time, self.exit_freq):
            x = self._run_stage(x, t_l, f_l, stage_idx, should_ckpt)
            if self.ssl_adapters is not None and ssl_states is not None:
                x = x + self.ssl_adapters[adapter_idx](ssl_states, x.shape[1], ssl_times, self.fine_hop_sec)
            stage_idx += 1
            adapter_idx += 1

        return self.output_norm(x)


# =============================================================================
# 4. Multi-Subband SFC-CA Encoder + Stereo 2x2 Complex Deep Filter Decoder
# =============================================================================

class SFCCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        pos_bias_init: torch.Tensor,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout
        self.q_norm_in = nn.RMSNorm(dim)
        self.kv_norm_in = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.pos_bias = nn.Parameter(pos_bias_init.clone())
        std = 1.0 / math.sqrt(dim)
        nn.init.normal_(self.q_proj.weight, std=std)
        nn.init.normal_(self.kv_proj.weight, std=std)
        nn.init.normal_(self.out_proj.weight, std=std)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        r, q_len, dim = query.shape
        kv_len = context.shape[1]
        q = self.q_proj(self.q_norm_in(query))
        k, v = self.kv_proj(self.kv_norm_in(context)).chunk(2, dim=-1)
        v = v.reshape(r, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q.reshape(r, q_len, self.num_heads, self.head_dim)).transpose(1, 2).to(v.dtype)
        k = self.k_norm(k.reshape(r, kv_len, self.num_heads, self.head_dim)).transpose(1, 2).to(v.dtype)
        bias = self.pos_bias.to(device=v.device, dtype=v.dtype).unsqueeze(0)
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out_proj(attn.transpose(1, 2).reshape(r, q_len, dim))


def _local_subband_rms(
    spec_ri: torch.Tensor,
    anchor_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # spec_ri: [B, C=2, F, T, 2]
    ri_f = spec_ri.float()
    lr_pow = ri_f.square().sum(dim=-1)  # [B, 2, F, T]
    frame_pow = lr_pow.mean(dim=(1, 2), keepdim=True)  # [B, 1, 1, T]
    win = min(anchor_frames, frame_pow.shape[-1])
    if win % 2 == 0:
        win = max(1, win - 1)
    if win > 1:
        half = win // 2
        local_pow = F.avg_pool1d(
            F.pad(frame_pow.squeeze(1), (half, half), mode="reflect"),
            kernel_size=win,
            stride=1,
        ).unsqueeze(1)
    else:
        local_pow = frame_pow
    local_rms = local_pow.clamp_min(1e-8).sqrt().clamp_min(1e-4).detach()
    return local_rms, lr_pow


class SingleSubbandSFCEncoder(nn.Module):
    """Per-subband spatial-complex conv stem + SFC-CA compression + sub-frame packing
    down to the shared backbone rate T_low (preserving all fine-rate phase frames!).
    """

    def __init__(
        self,
        config: ModelConfig,
        hop: int,
        b0: int,
        b1: int,
        num_bands: int,
        pack_factor: int,
        pos_bias_init: torch.Tensor,
    ):
        super().__init__()
        self.freq_bins = b1 - b0
        self.num_bands = num_bands
        self.sfc_dim = config.sfc_dim
        self.pack_factor = pack_factor
        self.chunk_rows = config.sfc_chunk_rows
        self.use_checkpoint = config.use_checkpoint
        self.anchor_frames = max(1, int(round(2.0 * config.sample_rate / hop)))

        # Input channels: L_r, L_i, R_r, R_i (4) + log_mag_L, log_mag_R (2) + M/S log ratio (1) + IPD cos/sin (2) = 9
        self.conv_stem = nn.Sequential(
            nn.Conv2d(9, config.sfc_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(config.sfc_dim, config.sfc_dim, kernel_size=3, padding=1),
        )
        self.stem_norm = nn.RMSNorm(config.sfc_dim)
        self.bin_pos = nn.Parameter(torch.zeros(1, 1, self.freq_bins, config.sfc_dim))
        self.band_queries = nn.Parameter(torch.randn(1, num_bands, config.sfc_dim) * 0.02)
        self.cross_attn = SFCCrossAttention(
            config.sfc_dim, config.sfc_heads, pos_bias_init, dropout=config.dropout
        )
        self.ffn_norm = nn.RMSNorm(config.sfc_dim)
        self.ffn = SwiGLUFFN(config.sfc_dim, ffn_mult=config.sfc_ffn_mult, dropout=config.dropout)
        self.out_norm = nn.RMSNorm(config.sfc_dim)
        self.pack_proj = nn.Linear(config.sfc_dim * pack_factor, config.dim, bias=False)
        nn.init.normal_(self.pack_proj.weight, std=1.0 / math.sqrt(config.sfc_dim * pack_factor))

    def _encode_chunk(self, stem_chunk: torch.Tensor, band_q: torch.Tensor) -> torch.Tensor:
        q = band_q.expand(stem_chunk.shape[0], -1, -1)
        h = q + self.cross_attn(q, stem_chunk)
        h = h + self.ffn(self.ffn_norm(h))
        return self.out_norm(h)

    def forward(
        self,
        spec_c64: torch.Tensor,
        target_t_low: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # spec_c64: [B, 2, F_b, T_b]
        spec_ri = torch.view_as_real(spec_c64)  # [B, 2, F_b, T_b, 2]
        b, _, f_b, t_b, _ = spec_ri.shape
        norm_rms, lr_pow = _local_subband_rms(spec_ri, self.anchor_frames)
        norm_pow = norm_rms.square().clamp_min(1e-8)

        ri_f = spec_ri.float()
        ri_norm = (ri_f / norm_rms.unsqueeze(-1)).clamp(-100.0, 100.0)
        ri_flat = ri_norm.permute(0, 1, 4, 2, 3).reshape(b, 4, f_b, t_b)
        rel_log_mag = (0.5 * torch.log(lr_pow / norm_pow + 1e-6)).clamp(-10.0, 6.0) / 6.0

        # Explicit stereo spatial features: gain-invariant M/S log-power ratio + IPD
        # (computed from norm_rms-normalized STFT so eps floors scale with local loudness)
        lr_r, lr_i = ri_norm[:, 0, ..., 0], ri_norm[:, 0, ..., 1]
        rr_r, rr_i = ri_norm[:, 1, ..., 0], ri_norm[:, 1, ..., 1]
        mid_p = 0.25 * ((lr_r + rr_r).square() + (lr_i + rr_i).square())
        side_p = 0.25 * ((lr_r - rr_r).square() + (lr_i - rr_i).square())
        ms_ratio = (0.5 * torch.log((mid_p + 1e-7) / (side_p + 1e-7))).clamp(-8.0, 8.0) / 8.0
        cross_r = lr_r * rr_r + lr_i * rr_i
        cross_i = lr_i * rr_r - lr_r * rr_i
        norm_pow_l = lr_r.square() + lr_i.square()
        norm_pow_r = rr_r.square() + rr_i.square()
        cross_den = (norm_pow_l * norm_pow_r).clamp_min(0.0).sqrt() + 1e-7
        ipd_cos = (cross_r / cross_den).clamp(-1.0, 1.0)
        ipd_sin = (cross_i / cross_den).clamp(-1.0, 1.0)

        conv_in = torch.cat(
            (ri_flat, rel_log_mag, ms_ratio.unsqueeze(1), ipd_cos.unsqueeze(1), ipd_sin.unsqueeze(1)),
            dim=1,
        )
        conv_out = self.conv_stem(conv_in)
        stem = (
            self.stem_norm(conv_out.permute(0, 3, 2, 1)).to(dtype=conv_out.dtype)
            + self.bin_pos.to(device=conv_out.device, dtype=conv_out.dtype)
        )  # [B, T_b, F_b, sfc_dim]

        flat_stem = stem.reshape(b * t_b, f_b, self.sfc_dim)
        band_q = self.band_queries.to(dtype=flat_stem.dtype, device=flat_stem.device)
        should_ckpt = self.use_checkpoint and torch.is_grad_enabled() and flat_stem.requires_grad

        outs: list[torch.Tensor] = []
        for start in range(0, flat_stem.shape[0], self.chunk_rows):
            chunk = flat_stem[start : start + self.chunk_rows]
            outs.append(
                checkpoint(self._encode_chunk, chunk, band_q, use_reentrant=False)
                if should_ckpt
                else self._encode_chunk(chunk, band_q)
            )
        tokens_fine = torch.cat(outs, dim=0).reshape(b, t_b, self.num_bands, self.sfc_dim)

        # Pack pack_factor sub-frames cleanly into T_low without losing fine-rate information
        pf = self.pack_factor
        needed = target_t_low * pf
        if t_b < needed:
            pad_f = needed - t_b
            tokens_fine = F.pad(
                tokens_fine.permute(0, 2, 3, 1).reshape(b * self.num_bands, self.sfc_dim, t_b),
                (0, pad_f),
                mode="replicate",
            ).reshape(b, self.num_bands, self.sfc_dim, needed).permute(0, 3, 1, 2)
        elif t_b > needed:
            tokens_fine = tokens_fine[:, :needed]

        tokens_packed = tokens_fine.reshape(b, target_t_low, pf, self.num_bands, self.sfc_dim)
        tokens_packed = tokens_packed.permute(0, 1, 3, 2, 4).reshape(
            b, target_t_low, self.num_bands, pf * self.sfc_dim
        )
        tokens_low = self.pack_proj(tokens_packed)  # [B, T_low, num_bands, dim]
        return tokens_low, stem


def apply_stereo_cdf(
    input_spec: torch.Tensor,
    coeffs: torch.Tensor,
    cdf_f: int,
    cdf_t: int,
) -> torch.Tensor:
    """Apply predicted 2x2 stereo complex deep filter (cDF) per stem in fp32 complex64.
    input_spec: [B, 2, F, T] complex64
    coeffs:     [B, S, F, T, cdf_f*cdf_t, 4, 2] float32  (4 = [LL, LR, RL, RR], 2 = [re, im])
    returns:    [B, S, 2, F, T] complex64
    """
    b, _, f_b, t_b = input_spec.shape
    num_stems = coeffs.shape[1]
    pf = cdf_f // 2
    pt = cdf_t // 2
    # Pad complex input once: [B, 2, F + 2*pf, T + 2*pt]
    x_pad = F.pad(input_spec.to(torch.complex64), (pt, pt, pf, pf))
    xl_pad = x_pad[:, 0]  # [B, Fp, Tp]
    xr_pad = x_pad[:, 1]

    out_l = input_spec.new_zeros((b, num_stems, f_b, t_b), dtype=torch.complex64)
    out_r = input_spec.new_zeros((b, num_stems, f_b, t_b), dtype=torch.complex64)

    tap_idx = 0
    for df in range(cdf_f):
        for dt in range(cdf_t):
            sl = xl_pad[:, df : df + f_b, dt : dt + t_b].unsqueeze(1)  # [B, 1, F, T]
            sr = xr_pad[:, df : df + f_b, dt : dt + t_b].unsqueeze(1)
            h_tap = torch.view_as_complex(coeffs[..., tap_idx, :, :].float().contiguous())  # [B, S, F, T, 4]
            out_l = out_l + h_tap[..., 0] * sl + h_tap[..., 1] * sr
            out_r = out_r + h_tap[..., 2] * sl + h_tap[..., 3] * sr
            tap_idx += 1

    return torch.stack((out_l, out_r), dim=2)


class SingleSubbandCDFDecoder(nn.Module):
    """Unpacks backbone tokens back to native subband rate T_b, cross-attends per-bin
    fine-rate stem features over refined bands, and outputs a 2x2 stereo complex deep
    filter (cDF) per stem. Center tap initialized to identity 0.5*I for vocals (and
    split evenly for auxiliary stems), off-taps initialized to 0.
    """

    def __init__(
        self,
        config: ModelConfig,
        b0: int,
        b1: int,
        num_bands: int,
        pack_factor: int,
        dec_pos_bias_init: torch.Tensor,
    ):
        super().__init__()
        self.freq_bins = b1 - b0
        self.num_bands = num_bands
        self.sfc_dim = config.sfc_dim
        self.pack_factor = pack_factor
        self.chunk_rows = config.sfc_chunk_rows
        self.use_checkpoint = config.use_checkpoint
        self.cdf_f = config.cdf_f
        self.cdf_t = config.cdf_t
        self.num_stems = config.num_stems
        self.num_taps = config.cdf_f * config.cdf_t

        self.unpack_proj = nn.Linear(config.dim, config.sfc_dim * pack_factor, bias=False)
        nn.init.normal_(self.unpack_proj.weight, std=1.0 / math.sqrt(config.dim))

        self.bin_queries = nn.Parameter(
            torch.randn(1, self.freq_bins, config.sfc_dim) * 0.02
        )
        self.cross_attn = SFCCrossAttention(
            config.sfc_dim, config.sfc_heads, dec_pos_bias_init, dropout=config.dropout
        )
        self.ffn_norm = nn.RMSNorm(config.sfc_dim)
        self.ffn = SwiGLUFFN(config.sfc_dim, ffn_mult=config.sfc_ffn_mult, dropout=config.dropout)
        self.out_norm = nn.RMSNorm(config.sfc_dim)

        out_dim = self.num_stems * self.num_taps * 4 * 2
        self.cdf_out = nn.Linear(config.sfc_dim, out_dim, bias=True)
        nn.init.normal_(self.cdf_out.weight, std=0.01)
        with torch.no_grad():
            bias = self.cdf_out.bias.view(self.num_stems, self.num_taps, 4, 2)
            bias.zero_()
            center_tap = (self.cdf_f // 2) * self.cdf_t + (self.cdf_t // 2)
            init_gain = 1.0 / float(self.num_stems)
            # Center tap identity: LL = init_gain + 0j, RR = init_gain + 0j
            bias[:, center_tap, 0, 0] = init_gain
            bias[:, center_tap, 3, 0] = init_gain

    def _decode_chunk(
        self,
        stem_chunk: torch.Tensor,
        band_chunk: torch.Tensor,
        bin_q: torch.Tensor,
    ) -> torch.Tensor:
        q = stem_chunk + bin_q
        h = q + self.cross_attn(q, band_chunk)
        h = h + self.ffn(self.ffn_norm(h))
        return self.cdf_out(self.out_norm(h))

    def forward(
        self,
        band_tokens_low: torch.Tensor,
        stem_feats: torch.Tensor,
        input_subband_spec: torch.Tensor,
    ) -> torch.Tensor:
        # band_tokens_low: [B, T_low, K_b, D], stem_feats: [B, T_b, F_b, sfc_dim]
        b, t_low, k_b, _ = band_tokens_low.shape
        t_b = stem_feats.shape[1]
        pf = self.pack_factor

        unpacked = self.unpack_proj(band_tokens_low)  # [B, T_low, K_b, pf*sfc_dim]
        unpacked = unpacked.reshape(b, t_low, k_b, pf, self.sfc_dim)
        unpacked = unpacked.permute(0, 1, 3, 2, 4).reshape(b, t_low * pf, k_b, self.sfc_dim)
        band_fine = unpacked[:, :t_b].contiguous()

        flat_bands = band_fine.reshape(b * t_b, k_b, self.sfc_dim)
        flat_stem = stem_feats.reshape(b * t_b, self.freq_bins, self.sfc_dim)
        bin_q = self.bin_queries.to(dtype=flat_stem.dtype, device=flat_stem.device)
        should_ckpt = (
            self.use_checkpoint
            and torch.is_grad_enabled()
            and (flat_bands.requires_grad or flat_stem.requires_grad)
        )

        outs: list[torch.Tensor] = []
        for start in range(0, flat_stem.shape[0], self.chunk_rows):
            s_c = flat_stem[start : start + self.chunk_rows]
            b_c = flat_bands[start : start + self.chunk_rows]
            outs.append(
                checkpoint(self._decode_chunk, s_c, b_c, bin_q, use_reentrant=False)
                if should_ckpt
                else self._decode_chunk(s_c, b_c, bin_q)
            )
        raw = torch.cat(outs, dim=0)
        if should_ckpt:
            def _run_cdf(spec_in: torch.Tensor, raw_in: torch.Tensor) -> torch.Tensor:
                c = (
                    raw_in.reshape(b, t_b, self.freq_bins, self.num_stems, self.num_taps, 4, 2)
                    .permute(0, 3, 2, 1, 4, 5, 6)
                )
                return apply_stereo_cdf(spec_in, c, self.cdf_f, self.cdf_t)

            return checkpoint(_run_cdf, input_subband_spec, raw, use_reentrant=False)
        coeffs = (
            raw.reshape(b, t_b, self.freq_bins, self.num_stems, self.num_taps, 4, 2)
            .permute(0, 3, 2, 1, 4, 5, 6)
        )
        return apply_stereo_cdf(input_subband_spec, coeffs, self.cdf_f, self.cdf_t)


# =============================================================================
# 5. Frozen PupuM2D-Huge Foundation Encoder (Auto-Download from Hugging Face)
# =============================================================================

PUPUM2D_DEFAULT_REPO = "spellbrush/PupuM2D"
PUPUM2D_DEFAULT_SUBDIR = "pupum2dV2_25hz_huge"
PUPUM2D_DEFAULT_CKPT_REL = (
    "pupum2dV2_25hz_huge/checkpoint/step-0500000_loss-0.236214/model.safetensors"
)
PUPUM2D_MEAN = -4.09
PUPUM2D_STD = 2.02


def _find_local_pupum2d(base_dir: str) -> tuple[str | None, str | None]:
    p = Path(base_dir)
    if p.is_file() and p.suffix == ".safetensors":
        args_cand = p.parent / "args.json"
        if not args_cand.is_file():
            args_cand = p.parent.parent / "args.json"
        if not args_cand.is_file():
            args_cand = p.parent.parent.parent / "args.json"
        return str(p), (str(args_cand) if args_cand.is_file() else None)
    if not p.is_dir():
        return None, None
    args_files = sorted(p.rglob("args.json"))
    ckpt_files = sorted(p.rglob("*.safetensors"), key=lambda x: x.stat().st_mtime, reverse=True)
    return (
        str(ckpt_files[0]) if ckpt_files else None,
        str(args_files[0]) if args_files else None,
    )


def resolve_pupum2d_files(
    repo_id: str = PUPUM2D_DEFAULT_REPO,
    subdir: str = PUPUM2D_DEFAULT_SUBDIR,
    local_dir: str = "pretrained/PupuM2D",
) -> tuple[str, str | None]:
    """Locate PupuM2D weights locally or automatically download from Hugging Face."""
    local_subdir = Path(local_dir) / subdir
    ckpt_path, args_path = _find_local_pupum2d(str(local_subdir))
    if ckpt_path is not None and args_path is not None:
        return ckpt_path, args_path
    # Also check directly if local_dir itself already points to the folder or file
    ckpt_direct, args_direct = _find_local_pupum2d(local_dir)
    if ckpt_direct is not None and (args_direct is not None or Path(local_dir).is_file()):
        return ckpt_direct, args_direct

    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to auto-download PupuM2D-Huge. "
            "Install with: pip install huggingface_hub safetensors timm>=1.0"
        ) from exc

    os.makedirs(local_dir, exist_ok=True)
    target_files = [f"{subdir}/args.json", PUPUM2D_DEFAULT_CKPT_REL]
    if subdir != PUPUM2D_DEFAULT_SUBDIR:
        target_files = []

    downloaded: dict[str, str] = {}
    if target_files:
        try:
            print(f"Downloading PupuM2D-Huge from Hugging Face ({repo_id}) into {local_dir}...")
            for rel in target_files:
                downloaded[Path(rel).name] = hf_hub_download(
                    repo_id=repo_id, filename=rel, local_dir=local_dir
                )
        except Exception as err:
            print(f"Direct HF path lookup fell back to repo listing ({err}).")
            downloaded.clear()

    if "model.safetensors" not in downloaded:
        print(f"Listing files in {repo_id} to locate {subdir}...")
        all_files = list_repo_files(repo_id=repo_id)
        sub_l = subdir.lower()
        args_cands = [f for f in all_files if f.lower().endswith("/args.json") and sub_l in f.lower()]
        ckpt_cands = sorted(
            [f for f in all_files if f.lower().endswith(".safetensors") and sub_l in f.lower()]
        )
        if not ckpt_cands:
            raise FileNotFoundError(
                f"Could not find any .safetensors matching {subdir!r} in Hugging Face repo {repo_id!r}."
            )
        chosen_ckpt = ckpt_cands[-1]
        downloaded["model.safetensors"] = hf_hub_download(
            repo_id=repo_id, filename=chosen_ckpt, local_dir=local_dir
        )
        if args_cands:
            downloaded["args.json"] = hf_hub_download(
                repo_id=repo_id, filename=args_cands[0], local_dir=local_dir
            )

    return downloaded["model.safetensors"], downloaded.get("args.json")


def _extract_pupum2d_branch_state(
    raw_sd: dict[str, torch.Tensor],
    branch: str = "student",
) -> dict[str, torch.Tensor]:
    """Filter PupuM2D checkpoint to student (context) or teacher (EMA target) encoder
    and strip branch prefixes cleanly.
    """
    if branch == "teacher":
        prefixes = ("target_encoder.", "teacher.", "ema_encoder.", "encoder.", "backbone.")
    else:
        prefixes = ("context_encoder.", "student.", "encoder.", "backbone.")

    for pref in prefixes:
        matched = {k[len(pref):]: v for k, v in raw_sd.items() if k.startswith(pref)}
        if matched and any("blocks." in k or "layers." in k for k in matched):
            # Drop trailing predictor keys if nested inside same prefix
            out = {k: v for k, v in matched.items() if not k.startswith("predictor.")}
            # Include shared top-level patch_embed.* weights (PupuM2D stores them outside student./teacher.)
            for k, v in raw_sd.items():
                if k.startswith("patch_embed.") and k not in out:
                    out[k] = v
            return out

    # Fallback: bare ViT keys (strip module. if present)
    cleaned = {k.replace("module.", "", 1): v for k, v in raw_sd.items()}
    return {
        k: v for k, v in cleaned.items()
        if not k.startswith(("predictor.", "target_encoder.", "decoder."))
    }


class _PupuM2DPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: tuple[int, int],
        embed_dim: int,
        use_norm: bool = False,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm_layer = nn.LayerNorm(embed_dim, eps=norm_eps) if use_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, T, F] -> time-major tokens [B, T_p, F_p, D]
        out = self.proj(x).permute(0, 2, 3, 1).contiguous()  # [B, T_p, F_p, D]
        return self.norm_layer(out)


class PupuM2DFeatureExtractor(nn.Module):
    """Frozen frequency-aware PupuM2D encoder matching Stem Fission (arXiv:2612.27694):
    - 44.1 kHz stereo -> mono -> 24 kHz -> 1024 FFT / 240 hop / 128 mels (0..12 kHz)
    - log(clamp_min(1e-5)), normalized with mean=-4.09, std=2.02
    - 4x16 patches -> 25 Hz x 8 freq bands (time-major)
    - All depth+1 (33 for Huge) hidden states, channel-pooled (1280 -> 128),
      concatenated across 8 bands (1024 ch), non-affine LayerNorm
    - Runs outside separator state_dict()/EMA/optimizer in bf16 on CUDA
    """

    def __init__(
        self,
        source_sr: int = 44_100,
        embed_dim: int = 1280,
        depth: int = 32,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        n_mels: int = 128,
        patch_size: tuple[int, int] = (4, 16),
        sample_rate_in: int = 24_000,
        n_fft: int = 1024,
        hop_length: int = 240,
        f_min: float = 0.0,
        f_max: float = 12_000.0,
        pool_channels: int = 128,
        qk_norm: bool = False,
        swiglu_mlp: bool = True,
        patch_norm: bool = False,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.source_sr = source_sr
        self.target_sr = sample_rate_in
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.patch_t, self.patch_f = patch_size
        self.freq_bands = n_mels // self.patch_f
        self.embed_dim = embed_dim
        self.depth = depth
        self.pool_channels = pool_channels
        if embed_dim % pool_channels != 0:
            raise ValueError(
                f"PupuM2D embed_dim ({embed_dim}) must be divisible by pool_channels ({pool_channels})."
            )
        self.pool_group = embed_dim // pool_channels

        self.resampler = (
            torchaudio.transforms.Resample(source_sr, sample_rate_in)
            if source_sr != sample_rate_in
            else nn.Identity()
        )
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate_in,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            center=True,
            power=2.0,
        )

        try:
            from timm.layers import create_rope_embed
            from timm.models.eva import EvaBlock
        except ImportError as exc:
            raise ImportError(
                "timm>=1.0 is required for PupuM2D-Huge (EvaBlock + RoPE). "
                "Install with: pip install 'timm>=1.0' safetensors huggingface_hub"
            ) from exc

        self.patch_embed = _PupuM2DPatchEmbed(
            patch_size, embed_dim, use_norm=patch_norm, norm_eps=norm_eps
        )
        self.num_heads = num_heads
        self._create_rope_embed = create_rope_embed
        self._rope_cache: dict[tuple[int, int, torch.device], torch.Tensor | tuple] = {}

        import inspect
        from functools import partial
        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        eva_sig = inspect.signature(EvaBlock.__init__).parameters
        extra_blk_kw: dict = {}
        if "attn_type" in eva_sig:
            extra_blk_kw["attn_type"] = "rope"
        if "num_prefix_tokens" in eva_sig:
            extra_blk_kw["num_prefix_tokens"] = 0
        self.blocks = nn.ModuleList(
            EvaBlock(
                dim=embed_dim,
                num_heads=num_heads,
                qkv_bias=True,
                qk_norm=qk_norm,
                mlp_ratio=mlp_ratio,
                swiglu_mlp=swiglu_mlp,
                norm_layer=norm_layer,
                proj_drop=0.0,
                attn_drop=0.0,
                drop_path=0.0,
                **extra_blk_kw,
            )
            for _ in range(depth)
        )
        for blk in self.blocks:
            if hasattr(blk, "attn") and hasattr(blk.attn, "num_prefix_tokens"):
                blk.attn.num_prefix_tokens = 0
        self.encoder_dtype = torch.float32

    def _get_rope(self, t_p: int, f_p: int, device: torch.device):
        key = (t_p, f_p, device)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        rope_mod = self._create_rope_embed(
            rope_type="cat",
            dim=self.embed_dim,
            num_heads=self.num_heads,
            feat_shape=(t_p, f_p),
            in_pixels=False,
            temperature=10_000.0,
        )
        rope_val = (
            rope_mod.to(device=device).get_embed()
            if hasattr(rope_mod, "get_embed")
            else rope_mod.to(device=device)
        )
        if len(self._rope_cache) > 8:
            self._rope_cache.clear()
        self._rope_cache[key] = rope_val
        return rope_val

    def _pool_state(self, h: torch.Tensor, b: int, t_p: int) -> torch.Tensor:
        # h: [B, T_p * F_p, D] -> [B, T_p, F_p * pool_channels] (non-affine LayerNorm)
        s = h.reshape(b, t_p, self.freq_bands, self.pool_channels, self.pool_group).mean(dim=-1)
        s = s.reshape(b, t_p, self.freq_bands * self.pool_channels).float()
        return F.layer_norm(s, (s.shape[-1],))

    @torch.compiler.disable
    @torch.no_grad()
    def extract_hidden_states(
        self, stereo_audio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """stereo_audio: [B, 2, L] @ 44.1 kHz
        returns (states [B, depth+1, T_p, 8*pool_channels], patch_times_sec [T_p]).
        """
        enc_dev = self.patch_embed.proj.weight.device
        mono = stereo_audio.float().mean(dim=1).to(enc_dev)
        mono_24k = self.resampler(mono)
        # Keep mel extraction strictly in fp32
        with torch.amp.autocast(device_type=enc_dev.type, enabled=False) if enc_dev.type in ("cuda", "cpu") else contextlib.nullcontext():
            mel = self.mel_spec(mono_24k.float())  # [B, 128, T_mel]
            log_mel = torch.log(mel.clamp_min(1e-5))
            log_mel = (log_mel - PUPUM2D_MEAN) / PUPUM2D_STD

        x = log_mel.transpose(1, 2)  # [B, T_mel, 128]
        pad_t = (-x.shape[1]) % self.patch_t
        if pad_t > 0:
            x = F.pad(x, (0, 0, 0, pad_t), mode="replicate")
        x = x.unsqueeze(1).to(dtype=self.encoder_dtype)  # [B, 1, T_pad, 128]

        b = x.shape[0]
        tokens_2d = self.patch_embed(x)  # [B, T_p, F_p=8, D]
        t_p, f_p = tokens_2d.shape[1], tokens_2d.shape[2]
        h = tokens_2d.reshape(b, t_p * f_p, self.embed_dim)
        rope = self._get_rope(t_p, f_p, enc_dev)

        states = [self._pool_state(h, b, t_p)]
        for blk in self.blocks:
            h = blk(h, rope=rope)
            states.append(self._pool_state(h, b, t_p))

        stacked = torch.stack(states, dim=1)  # [B, depth+1, T_p, 8*pool_channels]
        patch_times = (
            torch.arange(t_p, device=enc_dev, dtype=torch.float32) * self.patch_t
            + 0.5 * (self.patch_t - 1)
        ) * (float(self.hop_length) / float(self.target_sr))
        return stacked, patch_times


def _load_json_lenient(path: str) -> dict:
    """Parse JSON or JSONC (handles UTF-8 BOM, // or /* */ comments, and trailing commas)."""
    import json
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = f.read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(
            r'("(?:\\.|[^"\\])*")|//[^\r\n]*|/\*.*?\*/',
            lambda m: m.group(1) if m.group(1) is not None else "",
            raw,
            flags=re.DOTALL,
        )
        cleaned = re.sub(
            r'("(?:\\.|[^"\\])*")|,\s*(?=[}\]])',
            lambda m: m.group(1) if m.group(1) is not None else "",
            cleaned,
        )
        return json.loads(cleaned)


def load_frozen_pupum2d(
    config: ModelConfig,
    default_device: torch.device,
) -> PupuM2DFeatureExtractor:
    """Download (if missing), instantiate, load, and freeze PupuM2D-Huge from Hugging Face."""
    try:
        from safetensors.torch import load_file as safe_load_file
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to load PupuM2D-Huge. "
            "Install with: pip install safetensors huggingface_hub 'timm>=1.0'"
        ) from exc

    ckpt_path, args_path = resolve_pupum2d_files(
        repo_id=config.pupum2d_repo,
        subdir=config.pupum2d_subdir,
        local_dir=config.pupum2d_dir,
    )
    meta: dict = {}
    if args_path and os.path.isfile(args_path):
        meta = _load_json_lenient(args_path)

    raw_sd = safe_load_file(ckpt_path, device="cpu")
    sd = _extract_pupum2d_branch_state(raw_sd, branch=config.pupum2d_branch)

    # Infer architecture safely from args.json (flat or nested) with Table I Huge defaults
    model_meta = meta
    for sub_k in ("model", "model_args", "encoder", "config"):
        if isinstance(meta.get(sub_k), dict):
            model_meta = {**meta, **meta[sub_k]}
            break

    embed_dim = int(model_meta.get("embed_dim", model_meta.get("dim", 1280)))
    depth = int(model_meta.get("depth", model_meta.get("num_layers", 32)))
    num_heads = int(model_meta.get("num_heads", model_meta.get("heads", 16)))
    n_mels = int(model_meta.get("n_mels", model_meta.get("num_mels", 128)))
    ps_raw = model_meta.get("patch_size", [4, 16])
    patch_size = (int(ps_raw[0]), int(ps_raw[1])) if isinstance(ps_raw, (list, tuple)) else (4, 16)
    if "mlp_dim" in model_meta:
        mlp_ratio = float(model_meta["mlp_dim"]) / float(embed_dim)
    else:
        mlp_ratio = float(model_meta.get("mlp_ratio", 4.0))

    fc1_w0 = sd.get("blocks.0.mlp.fc1.weight")
    fc2_w0 = sd.get("blocks.0.mlp.fc2.weight")
    if fc2_w0 is not None and fc2_w0.ndim == 2:
        mlp_ratio = float(fc2_w0.shape[1]) / float(embed_dim)

    # Infer qk_norm and fused/split SwiGLU from actual checkpoint keys & shapes
    # (released args.json sets qk_norm=true without weights, and timm GluMlp fuses fc1 to 2*hidden!)
    has_qk_norm = any(("q_norm" in k or "k_norm" in k) for k in sd.keys())
    has_swiglu = any(("fc1_g" in k or "w12" in k or "gate_proj" in k) for k in sd.keys())
    if (
        not has_swiglu
        and fc1_w0 is not None
        and fc2_w0 is not None
        and fc1_w0.shape[0] == 2 * fc2_w0.shape[1]
    ):
        has_swiglu = True

    has_patch_norm = any("patch_embed.norm_layer." in k for k in sd.keys())

    target_dev = torch.device(config.pupum2d_device) if config.pupum2d_device else default_device
    extractor = PupuM2DFeatureExtractor(
        source_sr=config.sample_rate,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        n_mels=n_mels,
        patch_size=patch_size,
        pool_channels=config.pupum2d_pool_channels,
        qk_norm=has_qk_norm,
        swiglu_mlp=has_swiglu,
        patch_norm=has_patch_norm,
    )

    # Remap common patch_embed key variants cleanly if needed
    remapped: dict[str, torch.Tensor] = {}
    target_keys = extractor.state_dict()
    pw_shape = target_keys["patch_embed.proj.weight"].shape
    pw_aliases = (
        "patch_embed.proj.weight",
        "patch_embed.weight",
        "patch_embed.conv.weight",
        "patch_embed.fc.weight",
        "patch_embed.linear.weight",
        "patch_proj.weight",
        "stem.proj.weight",
        "in_proj.weight",
    )
    pb_aliases = tuple(a.replace(".weight", ".bias") for a in pw_aliases)

    for k, v in sd.items():
        if k in pw_aliases:
            if tuple(v.shape) == tuple(pw_shape):
                remapped["patch_embed.proj.weight"] = v
            elif v.ndim == 2 and tuple(v.shape) == (pw_shape[0], pw_shape[1] * pw_shape[2] * pw_shape[3]):
                remapped["patch_embed.proj.weight"] = v.reshape(pw_shape)
            else:
                remapped[k] = v
        elif k in pb_aliases and tuple(v.shape) == tuple(target_keys["patch_embed.proj.bias"].shape):
            remapped["patch_embed.proj.bias"] = v
        else:
            remapped[k] = v

    incompat = extractor.load_state_dict(remapped, strict=False)
    loaded_n = len(target_keys) - len(incompat.missing_keys)
    # Ignore resampler / mel_spec buffers in warning count
    missing_learnable = [
        k for k in incompat.missing_keys if not k.startswith(("resampler.", "mel_spec."))
    ]
    print(
        f"Loaded frozen PupuM2D ({config.pupum2d_subdir}, branch={config.pupum2d_branch}, "
        f"qk_norm={has_qk_norm}, swiglu={has_swiglu}, patch_norm={has_patch_norm}) from {ckpt_path}: "
        f"matched {loaded_n}/{len(target_keys)} tensors"
    )
    if missing_learnable:
        unexp = [(k, tuple(remapped[k].shape)) for k in incompat.unexpected_keys if k in remapped]
        raw_non_blk = [
            (k, tuple(v.shape))
            for k, v in raw_sd.items()
            if "blocks." not in k and "layers." not in k
        ][:20]
        raise RuntimeError(
            f"PupuM2D key mismatch: {len(missing_learnable)} learnable tensors missing "
            f"({missing_learnable[:6]}). Unexpected keys in branch: {unexp[:20]}. "
            f"Non-block keys in raw checkpoint: {raw_non_blk}."
        )

    actual_in_dim = extractor.freq_bands * extractor.pool_channels
    actual_layers = extractor.depth + 1
    if actual_in_dim != config.cond_in_dim or actual_layers != config.cond_num_layers:
        raise ValueError(
            f"PupuM2D feature shape mismatch: loaded encoder outputs {actual_layers} layers x {actual_in_dim} ch "
            f"(depth={extractor.depth}, freq_bands={extractor.freq_bands}, pool_channels={extractor.pool_channels}), "
            f"but ModelConfig expects {config.cond_num_layers} layers x {config.cond_in_dim} ch."
        )

    use_bf16 = target_dev.type == "cuda" and torch.cuda.is_bf16_supported()
    enc_dtype = torch.bfloat16 if use_bf16 else torch.float32
    extractor.encoder_dtype = enc_dtype
    extractor.patch_embed.to(device=target_dev, dtype=enc_dtype)
    extractor.blocks.to(device=target_dev, dtype=enc_dtype)
    extractor.resampler.to(device=target_dev, dtype=torch.float32)
    extractor.mel_spec.to(device=target_dev, dtype=torch.float32)
    extractor.eval().requires_grad_(False)
    return extractor


# =============================================================================
# 7. Complete HarmonicSubbandSeparator (Putting Everything Together)
# =============================================================================

class HarmonicSubbandSeparator(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.bank = MultiSubbandBank(sample_rate=config.sample_rate)

        self.subband_encoders = nn.ModuleDict()
        self.subband_decoders = nn.ModuleDict()
        self.band_slices: list[tuple[str, int, int]] = []
        center_hz_list: list[torch.Tensor] = []
        cursor = 0
        for name, n_fft, hop, b0, b1, num_bands in SUBBAND_SPECS:
            pack_factor = self.bank.base_hop // hop  # low=1, mid=2, high=4
            bias_init, centers_hz = build_subband_mel_geometry(
                config.sample_rate, n_fft, b0, b1, num_bands, config.sfc_heads
            )
            self.subband_encoders[name] = SingleSubbandSFCEncoder(
                config, hop, b0, b1, num_bands, pack_factor, bias_init
            )
            self.subband_decoders[name] = SingleSubbandCDFDecoder(
                config, b0, b1, num_bands, pack_factor, bias_init.transpose(-1, -2).contiguous()
            )
            self.band_slices.append((name, cursor, cursor + num_bands))
            center_hz_list.append(centers_hz)
            cursor += num_bands

        band_center_hz = torch.cat(center_hz_list, dim=0)  # [256]
        self.encoder = TwoRateHarmonicBackbone(config, band_center_hz)

        # Frozen foundation encoder lives outside state_dict()/EMA/optimizer
        self._ssl_encoder: nn.Module | None = None

    def attach_ssl_encoder(self, ssl_encoder: nn.Module | None) -> None:
        object.__setattr__(self, "_ssl_encoder", ssl_encoder)

    def _encode_subbands(
        self,
        specs: dict[str, torch.Tensor],
        target_t_low: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        tok_parts: list[torch.Tensor] = []
        stems: dict[str, torch.Tensor] = {}
        for name, _n_fft, _hop, _b0, _b1, _k in SUBBAND_SPECS:
            tok_b, stem_b = self.subband_encoders[name](specs[name], target_t_low)
            tok_parts.append(tok_b)
            stems[name] = stem_b
        return torch.cat(tok_parts, dim=2), stems

    def estimate_audio(self, mixture_audio: torch.Tensor) -> torch.Tensor:
        """Returns estimated stems [B, 2, 2, L]."""
        mix_specs, orig_len, pad_len = self.bank.analyze(mixture_audio)
        t_low = mix_specs["low"].shape[-1]

        ssl_states: torch.Tensor | None = None
        ssl_times: torch.Tensor | None = None
        if self._ssl_encoder is not None and self.encoder.use_ssl:
            with torch.no_grad():
                ssl_states, ssl_times = self._ssl_encoder.extract_hidden_states(mixture_audio)
            ssl_times = ssl_times.to(device=mixture_audio.device, dtype=torch.float32)
            ssl_dtype = (
                torch.get_autocast_dtype("cuda")
                if (mixture_audio.is_cuda and torch.is_autocast_enabled("cuda"))
                else torch.float32
            )
            ssl_states = ssl_states.to(device=mixture_audio.device, dtype=ssl_dtype)

        tokens, stem_feats = self._encode_subbands(mix_specs, t_low)
        encoded = self.encoder(tokens, ssl_states=ssl_states, ssl_times=ssl_times)

        vocal_subbands: dict[str, torch.Tensor] = {}
        for name, k0, k1 in self.band_slices:
            est_b = self.subband_decoders[name](
                encoded[:, :, k0:k1, :], stem_feats[name], mix_specs[name]
            )  # [B, 2, 2, F_b, T_b]
            mix_b = mix_specs[name]  # [B, 2, F_b, T_b]
            # Symmetric 2-stem subband mixture-consistency projection for vocals:
            # v_proj = 0.5 * (mix + v_raw - o_raw); synthesize only vocals and
            # derive other in the time domain to skip redundant stem-1 iSTFT work.
            vocal_subbands[name] = 0.5 * (mix_b + est_b[:, 0] - est_b[:, 1])

        v_est = self.bank.synthesize(vocal_subbands, orig_len, pad_len)
        o_est = mixture_audio.float() - v_est
        return torch.stack((v_est, o_est), dim=1)


def power_compress_complex(
    spec: torch.Tensor,
    exp: float = 0.6,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Smooth, phase-preserving power-law complex compression S * (|S|^2 + eps)^((exp-1)/2).
    Preserves Bayes-optimal Wiener phase shrinkage on uncertain bins while still
    providing clean phase-sensitive gradients to quiet mid/high harmonics.
    """
    power = spec.real.square() + spec.imag.square() + eps
    return spec * power.pow(0.5 * (exp - 1.0))


class MultiResolutionSTFTLoss(nn.Module):
    """Phase-consistent multi-resolution complex RMSE + power-compressed complex STFT loss."""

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
        for index, (_n_fft, _hop, win_length) in enumerate(self.resolutions):
            window = torch.hann_window(win_length)
            self.register_buffer(f"window_{index}", window, persistent=False)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        w_l1 = 0.12
        w_comp = 0.18
        w_rmse = 1.0 - w_l1 - w_comp

        batch = prediction.shape[0] if prediction.ndim >= 2 else 1
        pred_flat = prediction.reshape(-1, prediction.shape[-1]).float()
        target_flat = target.reshape(-1, target.shape[-1]).float()
        both_flat = torch.cat((pred_flat, target_flat), dim=0)
        total = pred_flat.new_tensor(0.0)

        for index, (n_fft, hop_length, win_length) in enumerate(self.resolutions):
            window = getattr(self, f"window_{index}")
            win_norm = (0.5 * window.sum()).clamp_min(1.0)
            both_spec = torch.stft(
                both_flat,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=True,
                return_complex=True,
            ) / win_norm
            pred_spec, target_spec = both_spec.chunk(2, dim=0)
            spec_f, spec_t = pred_spec.shape[-2], pred_spec.shape[-1]
            pred_spec_b = pred_spec.reshape(batch, -1, spec_f, spec_t)
            target_spec_b = target_spec.reshape(batch, -1, spec_f, spec_t)
            target_mag_b = target_spec_b.abs()

            # 1. Dominant Parseval/SDR-exact mixture-anchored complex RMSE (+ L1)
            diff_c = pred_spec_b - target_spec_b
            diff_sq = diff_c.real.square() + diff_c.imag.square()
            complex_scale = target_mag_b.mean(dim=(1, 2, 3)).detach().clamp_min(1e-3)
            complex_rmse = (
                diff_sq.mean(dim=(1, 2, 3)).add(1e-10).sqrt() / complex_scale
            ).mean()
            complex_l1 = (
                (diff_sq + 1e-12).sqrt().mean(dim=(1, 2, 3)) / complex_scale
            ).mean()

            # 2. Phase-preserving power-compressed complex RMSE (no phase-blind mag penalty)
            pred_comp = power_compress_complex(pred_spec_b, self.compress_exp)
            targ_comp = power_compress_complex(target_spec_b, self.compress_exp)
            comp_diff = pred_comp - targ_comp
            comp_sq = comp_diff.real.square() + comp_diff.imag.square()
            comp_scale = (
                (target_mag_b + 1e-5)
                .pow(self.compress_exp)
                .mean(dim=(1, 2, 3))
                .detach()
                .clamp_min(1e-3)
            )
            comp_complex_rmse = (
                comp_sq.mean(dim=(1, 2, 3)).add(1e-10).sqrt() / comp_scale
            ).mean()

            total = (
                total
                + w_rmse * complex_rmse
                + w_l1 * complex_l1
                + w_comp * comp_complex_rmse
            )

        return total / len(self.resolutions)


def loudness_anchored_wave_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    external_anchor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dominant conditional-mean RMSE (Bayes-optimal for full-track SDR) plus
    L1 transient guidance, anchored to stereo mixture energy.
    """
    w_l1 = 0.15
    w_rmse = 1.0 - w_l1

    pred_f = prediction.float()
    targ_f = target.float()
    diff = pred_f - targ_f
    l1_err = diff.abs().mean(dim=-1)
    rmse_err = diff.square().mean(dim=-1).add(1e-10).sqrt()

    targ_rms = targ_f.square().mean(dim=-1).add(1e-10).sqrt()
    if external_anchor is not None:
        shape = (external_anchor.shape[0],) + (1,) * (targ_rms.ndim - 1)
        mix_anchor = external_anchor.reshape(shape)
    elif targ_rms.ndim > 1:
        reduce_dims = tuple(range(1, targ_rms.ndim))
        mix_anchor = targ_rms.amax(dim=reduce_dims, keepdim=True)
    else:
        mix_anchor = targ_rms
    # Hybrid anchor: 50% track-relative, 50% soft-floored global scale (0.04)
    soft_anchor = (
        0.5 * mix_anchor
        + 0.5 * torch.maximum(mix_anchor, mix_anchor.new_tensor(0.04))
    ).clamp_min(1e-3)
    stem_denom = torch.maximum(targ_rms, 0.25 * soft_anchor)

    return (w_rmse * (rmse_err / soft_anchor) + w_l1 * (l1_err / stem_denom)).mean()


def tamed_sdr_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    saturation_db: float = 28.0,
    rel_error_floor: float = 5e-4,
) -> torch.Tensor:
    """Scale-dependent SDR loss with mixture-anchored error floor so quiet-vocal
    crops cannot explode 1/||e||^2 gradients or starve loud, high-leverage choruses.
    """
    pred_f = prediction.float()
    targ_f = target.float()
    error_power = (pred_f - targ_f).square().mean(dim=(-2, -1))
    target_power = targ_f.square().mean(dim=(-2, -1))

    if target_power.ndim > 1:
        ref_power = target_power.amax(dim=-1, keepdim=True)
    else:
        ref_power = target_power

    # Only score stems that genuinely contain active audio in this segment
    valid = (target_power > 1e-6) & (target_power > 5e-3 * ref_power)
    if not valid.any():
        return pred_f.new_tensor(0.0)

    anchor_power = torch.maximum(target_power, 0.10 * ref_power)
    floored_error = error_power + rel_error_floor * anchor_power + 1e-8
    ratio_db = 10.0 * torch.log10((target_power + 1e-8) / floored_error)
    ratio_db = saturation_db * torch.tanh(ratio_db / saturation_db)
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
        window = torch.hann_window(model_config.win_length)
        self.register_buffer("window", window, persistent=False)

    def compute_from_estimates(
        self,
        estimates: torch.Tensor,
        mixture_spec: torch.Tensor,
        target_audio: torch.Tensor,
        mixture_audio: torch.Tensor,
        pred_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Always compute losses in full fp32 precision for exact phase/SDR gradients
        estimates = estimates.to(torch.complex64)
        mixture_spec = mixture_spec.to(torch.complex64)
        target_audio = target_audio.float()
        mixture_audio = mixture_audio.float()
        pred_audio = pred_audio.float()
        target_specs = make_stft(
            target_audio,
            n_fft=self.model_config.n_fft,
            hop_length=self.model_config.hop_length,
            win_length=self.model_config.win_length,
            window=self.window,
        )

        wave_loss = loudness_anchored_wave_loss(pred_audio, target_audio)
        mrstft_loss = self.mrstft(pred_audio, target_audio)

        win_norm = (0.5 * self.window.sum()).clamp_min(1.0)
        est_normed = estimates / win_norm
        targ_normed = target_specs / win_norm
        target_mag = targ_normed.abs()

        item_dims = tuple(range(1, target_mag.ndim))
        spec_scale = target_mag.mean(dim=item_dims).detach().clamp_min(1e-3)
        diff_c = est_normed - targ_normed
        diff_sq = diff_c.real.square() + diff_c.imag.square()
        main_rmse = (
            diff_sq.mean(dim=item_dims).add(1e-10).sqrt() / spec_scale
        ).mean()
        main_l1 = (
            (diff_sq + 1e-12).sqrt().mean(dim=item_dims) / spec_scale
        ).mean()

        est_comp = power_compress_complex(est_normed, exp=0.6)
        targ_comp = power_compress_complex(targ_normed, exp=0.6)
        comp_diff = est_comp - targ_comp
        comp_sq = comp_diff.real.square() + comp_diff.imag.square()
        comp_scale = (
            (target_mag + 1e-5)
            .pow(0.6)
            .mean(dim=item_dims)
            .detach()
            .clamp_min(1e-3)
        )
        main_comp_complex = (
            comp_sq.mean(dim=item_dims).add(1e-10).sqrt() / comp_scale
        ).mean()

        w_l1 = 0.12
        w_comp = 0.18
        w_rmse = 1.0 - w_l1 - w_comp
        main_stft_loss = (
            w_rmse * main_rmse + w_l1 * main_l1 + w_comp * main_comp_complex
        )

        sdr_loss = tamed_sdr_loss(pred_audio, target_audio)
        stereo_anchor = (
            target_audio.square()
            .mean(dim=-1)
            .add(1e-10)
            .sqrt()
            .amax(dim=(1, 2))
            .detach()
        )
        pred_mid, pred_side = mid_side(pred_audio)
        true_mid, true_side = mid_side(target_audio)
        midside_loss = 0.5 * (
            loudness_anchored_wave_loss(
                pred_mid, true_mid, external_anchor=stereo_anchor
            )
            + loudness_anchored_wave_loss(
                pred_side, true_side, external_anchor=stereo_anchor
            )
        )

        cfg = self.loss_config
        mixture_stem = mixture_audio
        silence_frame_weight = vocal_silence_weight(
            _stem_frame_power(target_audio[:, 0]),
            _stem_frame_power(mixture_stem),
            cfg.silence_floor_db,
            cfg.silence_active_db,
        )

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

        # Mixture-normalized spectral vocal residue during vocal-silent frames:
        # algebraically equivalent to energy-weighted mask residue (|M|*|X|/E[|X|] = |V_est|/E[|X|]),
        # free of 1/|X_c| division spikes on hard-panned stereo or multi-tap deep filters.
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
            + cfg.sdr_weight * sdr_loss
            + cfg.midside_weight * midside_loss
            + cfg.silence_weight * silence_wave
            + cfg.mask_silence_weight * silence_mask
        )

        metrics = {
            "wave": wave_loss.detach(),
            "mrstft": mrstft_loss.detach(),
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
    convolved = torch.fft.irfft(
        signal_spec * impulse_spec.unsqueeze(0), fft_size, dim=-1
    )
    return convolved[..., : signal_tensor.shape[-1]]


def make_reverb_impulse(sample_rate: int, max_length: int) -> torch.Tensor:
    length = min(int(random.uniform(0.25, 1.1) * sample_rate), max_length)
    pre_delay = int(random.uniform(0.0, 0.04) * sample_rate)
    tail = max(1, length - pre_delay)
    time = torch.arange(tail, dtype=torch.float32)
    tau = random.uniform(0.07, 0.28) * sample_rate
    impulse = torch.randn(tail, dtype=torch.float32) * torch.exp(-time / tau)
    if pre_delay > 0:
        impulse = torch.cat((torch.zeros(pre_delay, dtype=torch.float32), impulse))
    n = impulse.shape[-1]
    freqs = torch.fft.rfftfreq(n, 1.0 / sample_rate).clamp_min(1.0)
    hp_cutoff = random.uniform(180.0, 340.0)
    lp_cutoff = random.uniform(3_500.0, 8_000.0)
    hp_response = 1.0 / (1.0 + (hp_cutoff / freqs).square())
    lp_response = (1.0 + (freqs / lp_cutoff) ** 2).rsqrt()
    response = hp_response * lp_response
    response[0] = 0.0
    impulse = torch.fft.irfft(torch.fft.rfft(impulse, n) * response, n)
    return impulse / impulse.square().sum().sqrt().clamp_min(1e-8)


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
    n = audio.shape[-1]
    if n < 64:
        return audio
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

    spec = torch.fft.rfft(audio, n, dim=-1)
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
    return filtered * gain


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
    """
    mixture = targets.sum(dim=0)
    env = _frame_rms(mixture, frame)
    env_db = 20.0 * torch.log10(env)
    threshold_db = random.uniform(-28.0, -15.0)
    ratio = random.uniform(1.5, 3.5)
    mix = random.uniform(0.25, 0.65)
    gain_db = -torch.clamp(env_db - threshold_db, min=0.0) * (1.0 - 1.0 / ratio)
    alpha = random.uniform(0.35, 0.65)
    one_minus_alpha = 1.0 - alpha
    gain_list = gain_db.tolist()
    acc = gain_list[0]
    for i in range(len(gain_list)):
        acc = alpha * acc + one_minus_alpha * gain_list[i]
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
    """Loads stereo 2-stem (vocals + instrumental/other, or sums bass+drums+other).
    Returns (mixture [2, L], targets [2, 2, L]) with remix and augmentations active from step 0.
    """

    def __init__(
        self,
        root_dir: str,
        sample_rate: int = 44_100,
        segment_samples: int = 352_800,
        virtual_size: int = 50_000,
        remix_probability: float = 0.5,
        min_activity_rms: float = 1e-4,
    ):
        self.root_dir = root_dir
        self.sample_rate = sample_rate
        self.segment_samples = segment_samples
        self.segment_seconds = segment_samples / sample_rate
        self.virtual_size = virtual_size
        self.remix_probability = remix_probability
        self.min_activity_rms = min_activity_rms
        self.tracks: list[dict[str, tuple[AudioInfo, ...]]] = []
        self.track_cum_weights: list[float] = []

        track_dirs = [
            os.path.join(root_dir, name)
            for name in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, name))
        ]
        print(f"Scanning track metadata in {root_dir}...")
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
            common_duration = min(self._target_duration(track[s]) for s in STEMS)
            running_weight += max(common_duration, self.segment_seconds) ** 0.75
            self.track_cum_weights.append(running_weight)

        if not self.tracks:
            raise RuntimeError(f"No complete {STEMS} tracks found under {root_dir!r}.")
        print(f"Cached {len(self.tracks)} tracks")

    def __len__(self) -> int:
        return self.virtual_size

    def _choose_track(self) -> dict[str, tuple[AudioInfo, ...]]:
        return random.choices(self.tracks, cum_weights=self.track_cum_weights, k=1)[0]

    def _load_segment(
        self, info: AudioInfo, start_seconds: float, num_samples: int | None = None
    ) -> torch.Tensor:
        desired = self.segment_samples if num_samples is None else num_samples
        desired_sec = desired / self.sample_rate
        source_start = max(0, min(int(round(start_seconds * info.sample_rate)), max(0, info.frames - 1)))
        source_frames = int(math.ceil(desired_sec * info.sample_rate))
        audio_np, source_sr = sf.read(
            info.path, start=source_start, frames=source_frames, dtype="float32", always_2d=True
        )
        audio = torch.nan_to_num(torch.from_numpy(audio_np.T))
        if audio.shape[0] == 1:
            audio = audio.repeat(2, 1)
        elif audio.shape[0] > 2:
            audio = audio[:2]
        if source_sr != self.sample_rate:
            audio = torchaudio.functional.resample(audio, source_sr, self.sample_rate)
        if audio.shape[-1] < desired:
            audio = F.pad(audio, (0, desired - audio.shape[-1]))
        return audio[..., :desired].contiguous()

    @staticmethod
    def _target_duration(infos: Sequence[AudioInfo]) -> float:
        return min(info.duration for info in infos)

    def _random_start(self, infos: Sequence[AudioInfo], needed_sec: float) -> float:
        return random.uniform(0.0, max(0.0, self._target_duration(infos) - needed_sec))

    def _load_stem(self, infos: Sequence[AudioInfo], start_sec: float, ns: int, of: int, nf: int) -> torch.Tensor:
        parts = [
            apply_rational_pitch_shift(self._load_segment(info, start_sec, ns), of, nf, self.segment_samples)
            for info in infos
        ]
        return parts[0] if len(parts) == 1 else torch.stack(parts, dim=0).sum(dim=0)

    def _sample_one(self) -> torch.Tensor:
        pitch_prob = 0.35
        if random.random() < self.remix_probability:
            v_shift = random.uniform(-2.0, 2.0) if random.random() < pitch_prob else 0.0
            of, nf, ns = pitch_shift_plan(v_shift, self.segment_samples)
            vt = self._choose_track()
            v = self._load_stem(vt["vocals"], self._random_start(vt["vocals"], ns / self.sample_rate), ns, of, nf)

            o_shift = random.uniform(-2.0, 2.0) if random.random() < pitch_prob else 0.0
            of2, nf2, ns2 = pitch_shift_plan(o_shift, self.segment_samples)
            ot = self._choose_track()
            o = self._load_stem(ot["other"], self._random_start(ot["other"], ns2 / self.sample_rate), ns2, of2, nf2)
            return torch.stack((v, o), dim=0)

        # Authentic paired track
        sh = random.uniform(-2.0, 2.0) if random.random() < pitch_prob else 0.0
        of, nf, ns = pitch_shift_plan(sh, self.segment_samples)
        ns_sec = ns / self.sample_rate
        tr = self._choose_track()
        common_dur = min(self._target_duration(tr[s]) for s in STEMS)
        start = random.uniform(0.0, max(0.0, common_dur - ns_sec))
        v = self._load_stem(tr["vocals"], start, ns, of, nf)
        o = self._load_stem(tr["other"], start, ns, of, nf)
        return torch.stack((v, o), dim=0)

    def _augment_pair(self, t2: torch.Tensor) -> torch.Tensor:
        stems2 = t2.clone()
        for i in range(2):
            g = db_to_gain(random.uniform(-6.0, 4.0))
            sign = -1.0 if random.random() < 0.5 else 1.0
            stems2[i] = stems2[i] * (g * sign)
        if random.random() < 0.5:
            stems2 = stems2.flip(dims=(1,))
        if random.random() < 0.20:
            stems2[0] = random_spectral_eq(stems2[0], self.sample_rate)
        if random.random() < 0.20:
            stems2[1] = random_spectral_eq(stems2[1], self.sample_rate)
        if random.random() < 0.10:
            stems2[0] = apply_reverb(stems2[0], self.sample_rate)
        if random.random() < 0.10:
            stems2[1] = apply_reverb(stems2[1], self.sample_rate)
        if random.random() < 0.16:
            stems2 = apply_bus_compression(stems2)
        global_gain = db_to_gain(random.uniform(-4.0, 3.0))
        stems2 = stems2 * global_gain
        peak = stems2.sum(dim=0).abs().amax()
        if peak > 1.0:
            stems2 = stems2 * (0.98 / peak)
        return stems2

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        last_error: Exception | None = None
        for _ in range(20):
            try:
                t2 = self._augment_pair(self._sample_one())
                mix = t2.sum(dim=0)
                if mix.square().mean().sqrt() < self.min_activity_rms:
                    continue
                return mix, t2
            except Exception as err:
                last_error = err
        raise RuntimeError(f"Unable to load valid training sample: {last_error}")


class WeightedDataset(Dataset):
    def __init__(self, datasets: Sequence[Dataset], weights: Sequence[float]):
        self.datasets = list(datasets)
        total = float(sum(weights))
        self.probabilities = [float(w) / total for w in weights]
        self.sample_rate = self.datasets[0].sample_rate
        self.segment_samples = self.datasets[0].segment_samples

    def __len__(self) -> int:
        return sum(len(ds) for ds in self.datasets)

    def __getitem__(self, _: int):
        ds = random.choices(self.datasets, weights=self.probabilities, k=1)[0]
        return ds[random.randrange(len(ds))]


def parse_weighted_dirs(args: argparse.Namespace) -> list[tuple[str, float]]:
    if args.data_dir:
        return [(args.data_dir, 1.0)]
    dirs = [p.strip() for p in args.data_dirs.split(",") if p.strip()]
    ws = [float(p.strip()) for p in args.data_weights.split(",") if p.strip()]
    if len(dirs) != len(ws) or any(w <= 0 for w in ws):
        raise ValueError("Invalid --data_dirs / --data_weights.")
    return list(zip(dirs, ws))


def build_training_dataset(args: argparse.Namespace, config: ModelConfig) -> Dataset:
    sources = parse_weighted_dirs(args)
    dsets = [
        StemDataset(d, config.sample_rate, args.segment_samples, args.dataset_size, args.remix_probability)
        for d, _w in sources
    ]
    return dsets[0] if len(dsets) == 1 else WeightedDataset(dsets, [w for _d, w in sources])


def make_training_dataloader(dataset: Dataset, args: argparse.Namespace, device: torch.device, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(int(seed) % (2**31 - 1))
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=True,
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


NO_DECAY_KEYWORDS = (
    "bias",
    "norm",
    "gamma",
    "gate",
    "queries",
    "bin_pos",
    "pos_bias",
    "layer_weights",
    "prototypes",
)


def _is_no_decay_param(name: str, param: nn.Parameter) -> bool:
    lower = name.lower()
    return (
        param.ndim < 2
        or lower.endswith("_b")
        or any(tok in lower for tok in NO_DECAY_KEYWORDS)
    )


def _is_muon_param(name: str, param: nn.Parameter) -> bool:
    if param.ndim != 2:
        return False
    lower = name.lower()
    return not any(
        skip in lower
        for skip in (
            "cdf_out",
            "queries",
            "bin_pos",
            "pos_bias",
            "prototypes",
            "norm",
            "ssl_adapters",
        )
    )


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization for Muon (Keller Jordan)."""
    assert grad.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.bfloat16() if (grad.is_cuda and torch.cuda.is_bf16_supported()) else grad.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.mT
    return x


class MuonAdamW(torch.optim.Optimizer):
    """Single optimizer combining Muon (for 2-D hidden matrices) and decoupled AdamW
    (for embeddings, convs, positional biases, norms, biases, and output heads).
    Fully compatible with GradScaler, clip_grad_norm_, and standard state_dict I/O.
    """

    def __init__(
        self,
        params: Sequence[dict],
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        momentum: float = 0.95,
        ns_steps: int = 5,
        adamw_betas: tuple[float, float] = (0.9, 0.98),
        adamw_eps: float = 1e-8,
        muon_rms_scale: float = 0.2,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            muon_rms_scale=muon_rms_scale,
            use_muon=False,
            has_decay=True,
            lr_scale=1.0,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            use_muon = group["use_muon"]

            if use_muon:
                momentum = group["momentum"]
                ns_steps = group["ns_steps"]
                rms_scale = group["muon_rms_scale"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    u = g.add(buf, alpha=momentum)
                    ortho = zeropower_via_newtonschulz5(u, steps=ns_steps)
                    scale = rms_scale * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho.to(dtype=p.dtype), alpha=-lr * scale)
            else:
                beta1, beta2 = group["adamw_betas"]
                eps = group["adamw_eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    step_num = int(state["step"])
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_num
                    bc2 = 1.0 - beta2**step_num
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg.to(dtype=p.dtype), denom.to(dtype=p.dtype), value=-step_size)

        return loss


def split_decay_parameters(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if _is_no_decay_param(name, p) else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay, "has_decay": True, "lr_scale": 1.0},
        {"params": no_decay, "weight_decay": 0.0, "has_decay": False, "lr_scale": 1.0},
    ]


def split_muon_parameters(model: nn.Module, weight_decay: float, adamw_lr_scale: float = 0.5) -> list[dict]:
    m_p, a_d, a_n = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_muon_param(name, p):
            m_p.append(p)
        elif _is_no_decay_param(name, p):
            a_n.append(p)
        else:
            a_d.append(p)
    groups = []
    if m_p:
        groups.append({"params": m_p, "weight_decay": weight_decay, "use_muon": True, "has_decay": True, "lr_scale": 1.0})
    if a_d:
        groups.append({"params": a_d, "weight_decay": weight_decay, "use_muon": False, "has_decay": True, "lr_scale": adamw_lr_scale})
    if a_n:
        groups.append({"params": a_n, "weight_decay": 0.0, "use_muon": False, "has_decay": False, "lr_scale": adamw_lr_scale})
    return groups


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    fused: bool = False,
    adamw_lr_scale: float = 0.5,
) -> torch.optim.Optimizer:
    if optimizer_name == "muon":
        groups = split_muon_parameters(model, weight_decay, adamw_lr_scale)
        n_m = sum(p.numel() for g in groups if g["use_muon"] for p in g["params"])
        n_a = sum(p.numel() for g in groups if not g["use_muon"] for p in g["params"])
        print(f"Optimizer: MuonAdamW (Muon: {n_m/1e6:.2f}M @ {lr:.2e}, AdamW: {n_a/1e6:.2f}M @ {lr*adamw_lr_scale:.2e})")
        return MuonAdamW(groups, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(split_decay_parameters(model, weight_decay), lr=lr, betas=(0.9, 0.98), fused=fused)


def compute_scheduled_lr(
    step: int, warmup_start_step: int, max_steps: int, base_lr: float, min_lr: float, warmup_steps: int
) -> float:
    elapsed = max(0, step - warmup_start_step)
    if warmup_steps > 0 and elapsed < warmup_steps:
        return base_lr * float(elapsed + 1) / float(warmup_steps)
    decay_start = warmup_start_step + warmup_steps
    if max_steps > 0 and max_steps > decay_start:
        prog = min(1.0, max(0.0, float(step - decay_start) / float(max_steps - decay_start)))
        return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr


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
    model: HarmonicSubbandSeparator,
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
) -> torch.Tensor:
    window = torch.ones(length, device=device, dtype=dtype)
    fade_length = min(overlap, length)
    if fade_length <= 0:
        return window
    phase = torch.linspace(0.0, math.pi / 2.0, fade_length, device=device, dtype=dtype)
    fade = torch.sin(phase).square()
    if fade_in:
        window[:fade_length] *= fade
    if fade_out:
        window[-fade_length:] *= fade.flip(0)
    return window


def chunk_starts(total_length: int, chunk_size: int, overlap: int) -> list[int]:
    if total_length <= chunk_size:
        return [0]
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("Overlap must be smaller than chunk size.")
    starts = list(range(0, total_length - chunk_size + 1, step))
    final_start = total_length - chunk_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def separate_tensor(
    model: HarmonicSubbandSeparator,
    mixture: torch.Tensor,
    chunk_size: int,
    overlap: int,
    device: torch.device,
    precision: str = "bf16",
    show_progress: bool = False,
) -> list[torch.Tensor]:
    mixture = mixture.to(device=device, dtype=torch.float32)
    if mixture.shape[0] == 1:
        mixture = mixture.repeat(2, 1)
    orig_length = mixture.shape[-1]
    edge_pad = min(overlap // 2, orig_length - 1) if orig_length > chunk_size and overlap > 0 else 0
    padded_mix = F.pad(mixture.unsqueeze(0), (edge_pad, edge_pad), mode="reflect").squeeze(0) if edge_pad > 0 else mixture
    total_length = padded_mix.shape[-1]
    starts = chunk_starts(total_length, chunk_size, overlap)
    out_stems = len(STEMS)
    output = torch.zeros(out_stems, 2, total_length, device=device, dtype=torch.float32)
    weight_sum = torch.zeros(total_length, device=device, dtype=torch.float32)

    iterator: Iterable[int] = tqdm(starts, desc="Separating", leave=False) if show_progress else starts
    for start in iterator:
        usable = min(chunk_size, total_length - start)
        chunk = padded_mix[:, start : start + usable]
        if usable < chunk_size:
            pad = chunk_size - usable
            ref = min(pad, max(0, usable - 1))
            if ref > 0:
                chunk = F.pad(chunk.unsqueeze(0), (0, ref), mode="reflect").squeeze(0)
            if ref < pad:
                chunk = F.pad(chunk, (0, pad - ref))
        with autocast_context(device, precision):
            est = model.estimate_audio(chunk.unsqueeze(0)).squeeze(0)
        win = crossfade_window(chunk_size, overlap, start != 0, start + chunk_size < total_length, device, est.dtype)[:usable]
        output[..., start : start + usable] += est[..., :usable] * win
        weight_sum[start : start + usable] += win

    output = output / weight_sum.clamp_min(1e-8)
    if edge_pad > 0:
        output = output[..., edge_pad : edge_pad + orig_length]
    output[1] = output[1] + (mixture - output.sum(dim=0))
    return [output[i] for i in range(out_stems)]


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
        10.0 * torch.log10((signal_power + 1e-12) / (error_power + 1e-12))
    )
    return score if math.isfinite(score) else None


@torch.no_grad()
def validate(
    model: HarmonicSubbandSeparator,
    test_dir: str,
    device: torch.device,
    chunk_size: int,
    overlap: int,
    precision: str,
) -> tuple[list[float], float | None]:
    model.eval()
    track_dirs = [os.path.join(test_dir, n) for n in sorted(os.listdir(test_dir)) if os.path.isdir(os.path.join(test_dir, n))] if os.path.isdir(test_dir) else []
    if not track_dirs:
        return [0.0 for _ in STEMS], None
    per_stem_scores: list[list[float]] = [[] for _ in STEMS]
    val_bar = tqdm(track_dirs, desc="Validating", leave=False, dynamic_ncols=True)
    for track_dir in val_bar:
        track_name = os.path.basename(track_dir)
        try:
            resolved = resolve_target_paths(track_dir)
            if resolved is None:
                continue
            targets = []
            for stem in STEMS:
                comps = []
                for path in resolved[stem]:
                    arr, sr = sf.read(path, dtype="float32", always_2d=True)
                    a = torch.nan_to_num(torch.from_numpy(arr.T))
                    a = a.repeat(2, 1) if a.shape[0] == 1 else a[:2]
                    if sr != model.config.sample_rate:
                        a = torchaudio.functional.resample(a, sr, model.config.sample_rate)
                    comps.append(a)
                cl = min(c.shape[-1] for c in comps)
                targets.append(torch.stack([c[..., :cl] for c in comps]).sum(dim=0))
            length = min(t.shape[-1] for t in targets)
            targets = [t[..., :length].to(device) for t in targets]
            mix = torch.stack(targets).sum(dim=0)
            preds = separate_tensor(model, mix, chunk_size, overlap, device, precision, False)
            track_postfix: dict[str, str] = {}
            track_finite: list[float] = []
            for idx, (stem, p, t) in enumerate(zip(STEMS, preds, targets)):
                sc = calculate_track_sdr(p, t, chunk_size)
                if sc is not None:
                    per_stem_scores[idx].append(sc)
                    track_postfix[stem] = f"{sc:.2f}"
                    if math.isfinite(sc):
                        track_finite.append(sc)
                else:
                    track_postfix[stem] = "n/a"
            if track_finite:
                track_postfix["avg"] = f"{sum(track_finite) / len(track_finite):.2f}"
            val_bar.set_postfix(song=track_name, **track_postfix)
        except Exception as err:
            tqdm.write(f"Skipping {track_dir}: {err}")
    means = [sum(s)/len(s) if s else float("nan") for s in per_stem_scores]
    flat = [x for s in per_stem_scores for x in s if math.isfinite(x)]
    return means, sum(flat)/len(flat) if flat else None


def compute_wave_loss(
    est_waves: torch.Tensor,
    targets_2stem: torch.Tensor,
    mix_audio: torch.Tensor,
    loss_module: SeparationLoss,
    stft_window: torch.Tensor,
    model_config: ModelConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # est_waves: [B, 2, 2, L] (other is already derived as mix - vocals in estimate_audio)
    mix_spec = make_stft(mix_audio, model_config.n_fft, model_config.hop_length, model_config.win_length, stft_window)
    est_2_audio = est_waves.float()
    est_2_spec = make_stft(est_2_audio, model_config.n_fft, model_config.hop_length, model_config.win_length, stft_window)
    return loss_module.compute_from_estimates(
        est_2_spec, mix_spec, targets_2stem, mix_audio, pred_audio=est_2_audio
    )


def train(
    model: HarmonicSubbandSeparator,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_module: SeparationLoss,
    device: torch.device,
    args: argparse.Namespace,
    checkpoint_path: str | None,
) -> None:
    model.to(device)
    loss_module.to(device)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and args.precision == "fp16")

    step = 0
    best_sdr = -float("inf")
    avg_loss = 0.0
    ckpt_data = None
    if checkpoint_path:
        ckpt_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not model_configs_compatible(ckpt_data.get("model_config"), model.config):
            raise RuntimeError("Checkpoint model_config mismatch.")
        report = load_matching_state_dict(model, ckpt_data.get("model_state_dict", ckpt_data))
        if not report.is_exact:
            raise RuntimeError(f"Checkpoint mismatch: {report.matched}/{report.expected}, missing={report.missing[:4]}")
        print(f"Loaded {report.matched} model tensors from {checkpoint_path}.")

    ema = EMA(model, decay=args.ema_decay)
    if ckpt_data is not None:
        if "ema_state_dict" in ckpt_data:
            ema.load_state_dict(ckpt_data["ema_state_dict"], updates=int(ckpt_data.get("ema_updates", 0)))
        step = int(ckpt_data.get("step", 0))
        best_sdr = float(ckpt_data.get("best_sdr", best_sdr))
        avg_loss = float(ckpt_data.get("avg_loss", 0.0))
        if not args.reset_optimizer and ckpt_data.get("optimizer_class") == optimizer.__class__.__name__:
            optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
            for g in optimizer.param_groups:
                g["lr"] = args.lr * g.get("lr_scale", 1.0)
                if "has_decay" in g:
                    g["weight_decay"] = args.weight_decay if g["has_decay"] else 0.0
        if scaler.is_enabled() and ckpt_data.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt_data["scaler_state_dict"])
        del ckpt_data
        gc.collect()

    if args.compile:
        model.encoder.compile_layers(mode="default")
        print(f"Compiled {2 * model.config.total_stages} Conformer+LogFreqRoPE blocks.")

    warmup_start = step if (checkpoint_path is None or args.reset_optimizer) else 0
    stft_window = torch.hann_window(model.config.win_length, device=device)
    data_iter = iter(dataloader)
    stop_requested = False

    def req_stop(_s, _f):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        os.write(
            2,
            b"\nCtrl+C received. Finishing current step and saving checkpoint (Ctrl+C again to force quit)...\n",
        )

    prev_sig = signal.signal(signal.SIGINT, req_stop)
    progress = tqdm(initial=step, total=args.max_steps if args.max_steps > 0 else None, dynamic_ncols=True)

    while not stop_requested:
        if args.max_steps > 0 and step >= args.max_steps:
            break

        model.train()
        optimizer.zero_grad(set_to_none=True)
        acc_loss = torch.zeros((), device=device)
        latest_m: dict[str, torch.Tensor] = {}
        step_invalid = False

        for _ in range(args.grad_accumulation):
            try:
                mix_a, t2 = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                mix_a, t2 = next(data_iter)
            mix_a = mix_a.to(device, non_blocking=True)
            t2 = t2.to(device, non_blocking=True)

            with autocast_context(device, args.precision):
                est_waves = model.estimate_audio(mix_a)
            loss, latest_m = compute_wave_loss(est_waves, t2, mix_a, loss_module, stft_window, model.config)

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                step_invalid = True
                break
            scaler.scale(loss / args.grad_accumulation).backward()
            acc_loss.add_(loss.detach())

        if step_invalid:
            scaler.update()
            continue

        scaler.unscale_(optimizer)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=False)
        if not torch.isfinite(gn):
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue

        lr_horizon = args.max_steps if args.max_steps > 0 else getattr(args, "lr_decay_steps", 0)
        cur_lr = compute_scheduled_lr(step, warmup_start, lr_horizon, args.lr, args.min_lr, args.warmup_steps)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr * g.get("lr_scale", 1.0)
        scaler.step(optimizer)
        scaler.update()
        ema.update()
        step += 1
        lv = float(acc_loss / args.grad_accumulation)
        avg_loss = lv if step == 1 else 0.995 * avg_loss + 0.005 * lv
        progress.set_description(f"Step {step} | loss {lv:.4f} | avg {avg_loss:.4f} | lr {cur_lr:.2e} | best {best_sdr:.4f}", refresh=False)
        if latest_m:
            progress.set_postfix(
                wave=f"{float(latest_m.get('wave', 0.0)):.3f}",
                mr=f"{float(latest_m.get('mrstft', 0.0)):.3f}",
                refresh=False,
            )
        progress.update(1)

        if step % args.checkpoint_steps == 0:
            reg = f"ckpts/checkpoint_step_{step}.pt"
            save_checkpoint(reg, model, ema, optimizer, scaler, step, best_sdr, avg_loss)
            prune_old_checkpoints("ckpts", keep=3, config=model.config)
            with ema.average_parameters():
                scores, comb = validate(
                    model, args.test_dir, device, args.segment_samples, args.inference_overlap, args.precision
                )
            if comb is not None:
                print(f"\nVal step {step}: vocals={scores[0]:.4f}, other={scores[1]:.4f}, combined={comb:.4f} dB")
                if comb > best_sdr:
                    best_sdr = comb
                    best_p = f"best_ckpts/checkpoint_step_{step}_sdr_{comb:.4f}.pt"
                    save_checkpoint(best_p, model, ema, optimizer, scaler, step, best_sdr, avg_loss)
                    prune_old_checkpoints("best_ckpts", keep=2, config=model.config, by_sdr=True)
                    print(f"New best: {best_p}")

    progress.close()
    signal.signal(signal.SIGINT, prev_sig)
    if step > 0:
        ckpt_out = f"ckpts/checkpoint_step_{step}.pt"
        if stop_requested:
            print(f"Interrupted at step {step}. Saving checkpoint to {ckpt_out}...")
        else:
            print(f"Saving checkpoint to {ckpt_out}...")
        save_checkpoint(ckpt_out, model, ema, optimizer, scaler, step, best_sdr, avg_loss)
        prune_old_checkpoints("ckpts", keep=3, config=model.config)
        print(f"Saved checkpoint: {ckpt_out}")
    elif stop_requested:
        print("Interrupted at step 0; no checkpoint saved.")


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
    p = argparse.ArgumentParser(
        description="Harmonic Multi-Rate Subband Conformer + LogFreqRoPE + 2x2 Stereo cDF + PupuM2D-Huge"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--infer", action="store_true")

    p.add_argument("--data_dirs", type=str, default="train1,train2")
    p.add_argument("--data_weights", type=str, default="1,1")
    p.add_argument("--data_dir", type=str, default=None)

    p.add_argument(
        "--use_pupum2d",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-download and condition on frozen PupuM2D-Huge from Hugging Face for training and inference.",
    )
    p.add_argument("--pupum2d_repo", type=str, default=PUPUM2D_DEFAULT_REPO)
    p.add_argument("--pupum2d_subdir", type=str, default=PUPUM2D_DEFAULT_SUBDIR)
    p.add_argument("--pupum2d_dir", type=str, default="pretrained/PupuM2D")
    p.add_argument("--pupum2d_branch", choices=("student", "teacher"), default="student")
    p.add_argument("--pupum2d_pool_channels", type=int, default=128)
    p.add_argument("--pupum2d_device", type=str, default="", help="Optional separate device for frozen PupuM2D (e.g. cuda:1).")

    p.add_argument("--test_dir", type=str, default="test")
    p.add_argument("--input_file", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="outputs")
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--latest", action="store_true")
    p.add_argument("--reset_optimizer", action="store_true")
    p.add_argument("--fresh", action="store_true")

    p.add_argument("--sample_rate", type=int, default=44_100)
    p.add_argument("--segment_seconds", type=float, default=6.0)
    p.add_argument("--inference_overlap_seconds", type=float, default=None)

    p.add_argument("--model_dim", type=int, default=384)
    p.add_argument("--entry_depth", type=int, default=2)
    p.add_argument("--bottleneck_depth", type=int, default=4)
    p.add_argument("--exit_depth", type=int, default=2)
    p.add_argument("--coarse_factor", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--ffn_mult", type=float, default=4.0)
    p.add_argument("--sfc_dim", type=int, default=160)
    p.add_argument("--sfc_heads", type=int, default=8)
    p.add_argument("--sfc_chunk_rows", type=int, default=256)
    p.add_argument("--cdf_f", type=int, default=3)
    p.add_argument("--cdf_t", type=int, default=3)
    p.add_argument("--memory_tokens", type=int, default=16)

    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--drop_path", type=float, default=0.0)
    p.add_argument("--ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true")

    p.add_argument("--max_steps", type=int, default=0, help="0 = no step cap (train forever until Ctrl-C).")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accumulation", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--dataset_size", type=int, default=50_000)
    p.add_argument("--remix_probability", type=float, default=0.5)
    p.add_argument("--checkpoint_steps", type=int, default=8_000)

    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--lr_decay_steps", type=int, default=200_000, help="Cosine decay horizon when --max_steps 0 (holds at min_lr after; 0 = constant LR).")
    p.add_argument("--adamw_lr_scale", type=float, default=0.5)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9995)
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--seed", type=int, default=1337)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.inference_overlap_seconds is None:
        args.inference_overlap_seconds = 0.75 * args.segment_seconds
    args.segment_samples = int(round(args.segment_seconds * args.sample_rate))
    args.inference_overlap = int(round(args.inference_overlap_seconds * args.sample_rate))
    os.makedirs("ckpts", exist_ok=True)
    os.makedirs("best_ckpts", exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    config = ModelConfig(
        sample_rate=args.sample_rate,
        dim=args.model_dim,
        entry_depth=args.entry_depth,
        bottleneck_depth=args.bottleneck_depth,
        exit_depth=args.exit_depth,
        coarse_factor=args.coarse_factor,
        num_heads=args.num_heads,
        ffn_mult=args.ffn_mult,
        dropout=args.dropout,
        drop_path=args.drop_path,
        use_checkpoint=args.ckpt,
        sfc_dim=args.sfc_dim,
        sfc_heads=args.sfc_heads,
        sfc_chunk_rows=args.sfc_chunk_rows,
        cdf_f=args.cdf_f,
        cdf_t=args.cdf_t,
        memory_tokens=args.memory_tokens,
        use_pupum2d=bool(args.use_pupum2d),
        pupum2d_repo=args.pupum2d_repo,
        pupum2d_subdir=args.pupum2d_subdir,
        pupum2d_dir=args.pupum2d_dir,
        pupum2d_branch=args.pupum2d_branch,
        pupum2d_pool_channels=args.pupum2d_pool_channels,
        pupum2d_device=args.pupum2d_device,
        cond_in_dim=8 * args.pupum2d_pool_channels,
        cond_num_layers=33,
    )

    ckpt_path = args.checkpoint_path
    if ckpt_path is None:
        if args.train and not args.fresh:
            ckpt_path = find_latest_compatible_checkpoint(config, "ckpts")
        elif args.infer:
            ckpt_path = find_latest_compatible_checkpoint(config, "ckpts") if args.latest else find_best_checkpoint("best_ckpts", config)

    preloaded_ckpt = None
    if args.infer:
        if not args.input_file or not ckpt_path:
            raise ValueError("--input_file and a valid checkpoint are required for --infer.")
        preloaded_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_cfg = preloaded_ckpt.get("model_config") if isinstance(preloaded_ckpt, dict) else None
        if isinstance(saved_cfg, dict) and args.checkpoint_path is not None:
            merged = asdict(config)
            for k, v in saved_cfg.items():
                if k in merged and k not in RUNTIME_CONFIG_FIELDS:
                    merged[k] = v
            config = ModelConfig(**merged)

    resume_step = peek_checkpoint_step(ckpt_path) if args.train else 0
    eff_seed = (args.seed + resume_step * 100_003) % (2**31 - 1)
    seed_everything(eff_seed)

    model = HarmonicSubbandSeparator(config)
    if config.use_pupum2d:
        model.attach_ssl_encoder(load_frozen_pupum2d(config, device))
        cond_label = f"frozen PupuM2D({config.pupum2d_subdir}, branch={config.pupum2d_branch})"
    else:
        cond_label = "none"

    n_tot = sum(p.numel() for p in model.parameters())
    n_adapt = (
        sum(p.numel() for p in model.encoder.ssl_adapters.parameters())
        if model.encoder.ssl_adapters is not None
        else 0
    )
    print(
        f"Harmonic Subband Conformer ({config.total_bands} bands, {config.cdf_f}x{config.cdf_t} 2x2 cDF, "
        f"{config.entry_depth}+{config.bottleneck_depth}+{config.exit_depth} two-rate stages, "
        f"cond={cond_label}): "
        f"{n_tot/1e6:.2f}M trainable params (separator {(n_tot-n_adapt)/1e6:.2f}M + adapters {n_adapt/1e6:.2f}M; "
        f"frozen encoder excluded from checkpoints/EMA/optimizer)"
    )

    if args.train:
        dataset = build_training_dataset(args, config)
        loader = make_training_dataloader(dataset, args, device, eff_seed)
        model.to(device)
        opt = build_optimizer(model, args.optimizer, args.lr, args.weight_decay, device.type == "cuda", args.adamw_lr_scale)
        loss_mod = SeparationLoss(config, LossConfig())
        train(model, loader, opt, loss_mod, device, args, ckpt_path)
        return

    ckpt = preloaded_ckpt
    if "model_state_dict" in ckpt:
        load_matching_state_dict(model, ckpt["model_state_dict"])
        if "ema_state_dict" in ckpt:
            load_matching_state_dict(model, ckpt["ema_state_dict"])
    else:
        load_matching_state_dict(model, ckpt.get("ema_state_dict") or ckpt)
    model.to(device).eval()
    mix = read_input_audio(args.input_file, config.sample_rate)
    preds = separate_tensor(
        model, mix, args.segment_samples, args.inference_overlap, device, args.precision, True
    )
    prefix = Path(args.input_file).stem
    for s_name, audio in zip(STEMS, preds):
        out_p = os.path.join(args.output_dir, f"{prefix}_{s_name}.wav")
        sf.write(out_p, audio.cpu().numpy().T, config.sample_rate, subtype="FLOAT")
        print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
