from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import re
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from prodigyopt import Prodigy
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
AUDIO_CHANNELS = 2
NUM_BANDS = 124


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.replace("_orig_mod.", "").replace("._orig_mod", ""): v for k, v in state_dict.items()}


def build_bands(n_fft: int, num_bands: int) -> list[tuple[int, int]]:
    freq_bins = n_fft // 2 + 1
    return [((b * freq_bins) // num_bands, ((b + 1) * freq_bins) // num_bands) for b in range(num_bands)]


def make_stft(audio: torch.Tensor, n_fft: int, hop_length: int, win_length: int, window: torch.Tensor) -> torch.Tensor:
    lead = audio.shape[:-1]
    spec = torch.stft(
        audio.reshape(-1, audio.shape[-1]).float(),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window.float(),
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    return spec.reshape(*lead, spec.shape[-2], spec.shape[-1])


def make_istft(spec: torch.Tensor, length: int, n_fft: int, hop_length: int, win_length: int, window: torch.Tensor) -> torch.Tensor:
    lead = spec.shape[:-2]
    audio = torch.istft(
        spec.reshape(-1, spec.shape[-2], spec.shape[-1]).to(torch.complex64),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window.float(),
        center=True,
        length=length,
    )
    return audio.reshape(*lead, length)


def rope_cos_sin(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv_freq)
    return angles.cos()[None, None], angles.sin()[None, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * val)


class RoPETransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_norm = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(b, s, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, d)
        x = x + self.out_proj(attn)
        return x + self.ffn(self.ffn_norm(x))


class DualPathEncoder(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        dim = config["dim"]
        depth = config["depth"]
        num_heads = config["num_heads"]
        self.depth = depth
        self.drop_path = config["drop_path"]
        self.use_checkpoint = config["use_checkpoint"]
        self.head_dim = dim // num_heads
        ffn_dim = max(64, ((int(dim * config["ffn_mult"]) + 63) // 64) * 64)
        self.freq_layers = nn.ModuleList(
            RoPETransformerBlock(dim, num_heads, ffn_dim) for _ in range(depth)
        )
        self.time_layers = nn.ModuleList(
            RoPETransformerBlock(dim, num_heads, ffn_dim) for _ in range(depth)
        )
        self.output_norm = nn.RMSNorm(dim)

    def compile_layers(self, mode: str = "default") -> None:
        for unit in (*self.freq_layers, *self.time_layers):
            unit.compile(mode=mode, dynamic=False)

    def _run(self, module: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, use_ckpt: bool) -> torch.Tensor:
        return checkpoint(module, x, cos, sin, use_reentrant=False) if use_ckpt else module(x, cos, sin)

    def _drop_scale(self, batch: int, prob: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if not self.training or prob <= 0.0:
            return None
        keep = 1.0 - prob
        return (torch.rand(batch, 1, 1, 1, device=device) < keep).to(dtype) / keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, bands, dim = x.shape
        h = x.float()
        use_ckpt = self.use_checkpoint and torch.is_grad_enabled() and h.requires_grad
        freq_cos, freq_sin = rope_cos_sin(bands, self.head_dim, h.device)
        time_cos, time_sin = rope_cos_sin(frames, self.head_dim, h.device)
        total_blocks = max(1, 2 * self.depth - 1)
        for i, (freq_layer, time_layer) in enumerate(zip(self.freq_layers, self.time_layers)):
            keep_f = self._drop_scale(batch, self.drop_path * (2 * i) / total_blocks, h.device, h.dtype)
            freq_out = self._run(freq_layer, h.reshape(batch * frames, bands, dim), freq_cos, freq_sin, use_ckpt).reshape(batch, frames, bands, dim)
            h = freq_out if keep_f is None else h + (freq_out - h) * keep_f

            keep_t = self._drop_scale(batch, self.drop_path * (2 * i + 1) / total_blocks, h.device, h.dtype)
            time_in = h.permute(0, 2, 1, 3).reshape(batch * bands, frames, dim)
            time_out = self._run(time_layer, time_in, time_cos, time_sin, use_ckpt).reshape(batch, bands, frames, dim).permute(0, 2, 1, 3)
            h = time_out if keep_t is None else h + (time_out - h) * keep_t
        return self.output_norm(h)


class BandInputGroup(nn.Module):
    def __init__(self, dim: int, bands: Sequence[tuple[int, int]], band_ids: Sequence[int], band_width: int):
        super().__init__()
        self.band_width = band_width
        self.feature_width = band_width * AUDIO_CHANNELS * 2
        self.num_group_bands = len(band_ids)
        self.register_buffer("band_ids", torch.tensor(band_ids, dtype=torch.long), persistent=False)
        freq_indices = torch.stack([torch.arange(*bands[bid], dtype=torch.long) for bid in band_ids])
        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.gamma = nn.Parameter(torch.ones(self.num_group_bands, self.feature_width))
        self.weight = nn.Parameter(torch.empty(self.num_group_bands, self.feature_width, dim))
        self.bias = nn.Parameter(torch.zeros(self.num_group_bands, dim))
        bound = math.sqrt(6.0 / (self.feature_width + dim))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, real_imag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gathered = real_imag[:, :, self.freq_indices].float()
        lr, li, rr, ri = gathered[..., 0, 0], gathered[..., 0, 1], gathered[..., 1, 0], gathered[..., 1, 1]
        inv_bins = 1.0 / float(self.band_width)
        left_pow = (lr.square() + li.square()).sum(dim=-1)
        right_pow = (rr.square() + ri.square()).sum(dim=-1)
        cross_r = (lr * rr + li * ri).sum(dim=-1)
        cross_i = (li * rr - lr * ri).sum(dim=-1)
        total_pow = left_pow + right_pow
        mid_pow = (0.25 * inv_bins) * (total_pow + 2.0 * cross_r).clamp_min(0.0)
        side_pow = (0.25 * inv_bins) * (total_pow - 2.0 * cross_r).clamp_min(0.0)
        ms_log_ratio = (0.5 * torch.log((mid_pow + 1e-14) / (side_pow + 1e-14))).clamp(-14.0, 14.0)
        coh_denom = left_pow.clamp_min(0.0).sqrt() * right_pow.clamp_min(0.0).sqrt() + 1e-14
        spatial_cues = torch.stack((ms_log_ratio, (cross_r / coh_denom).clamp(-1.0, 1.0), (cross_i / coh_denom).clamp(-1.0, 1.0)), dim=-1)

        features = gathered.reshape(gathered.shape[0], gathered.shape[1], self.num_group_bands, self.feature_width)
        mean_square = ((0.25 * inv_bins) * total_pow).unsqueeze(-1)
        features = features * torch.rsqrt(mean_square + 1e-14) * self.gamma[None, None].float()
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            tokens = torch.einsum("btni,nid->btnd", features, self.weight.float()) + self.bias.float()
        return tokens, mean_square.squeeze(-1), spatial_cues


class BandSplit(nn.Module):
    def __init__(self, config: dict, bands: Sequence[tuple[int, int]]):
        super().__init__()
        dim = config["dim"]
        n_fft = config["n_fft"]
        sample_rate = config["sample_rate"]
        self.dim = dim
        self.num_bands = len(bands)
        grouped: dict[int, list[int]] = {}
        for bid, (s, e) in enumerate(bands):
            grouped.setdefault(e - s, []).append(bid)
        self.groups = nn.ModuleList(BandInputGroup(dim, bands, ids, w) for w, ids in sorted(grouped.items()))

        freq_bins = n_fft // 2 + 1
        nyq = math.log1p(sample_rate / 2)
        metadata = [
            (
                math.log1p(0.5 * (s + e - 1) * sample_rate / n_fft) / nyq,
                math.log1p((e - s) * sample_rate / n_fft) / nyq,
                s / max(1, freq_bins - 1),
                (e - 1) / max(1, freq_bins - 1),
            )
            for s, e in bands
        ]
        self.register_buffer("band_metadata", torch.tensor(metadata, dtype=torch.float32), persistent=False)
        self.metadata_proj = nn.Sequential(nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, dim, bias=False))
        nn.init.normal_(self.metadata_proj[-1].weight, std=0.01)

        cue_hidden = 32
        self.cue_fc1_w = nn.Parameter(torch.empty(self.num_bands, 5, cue_hidden))
        self.cue_fc1_b = nn.Parameter(torch.zeros(self.num_bands, cue_hidden))
        self.cue_fc2_w = nn.Parameter(torch.empty(self.num_bands, cue_hidden, dim * 2))
        self.cue_fc2_b = nn.Parameter(torch.zeros(self.num_bands, dim * 2))
        nn.init.normal_(self.cue_fc1_w, std=1.0 / math.sqrt(5))
        nn.init.normal_(self.cue_fc2_w, std=0.02)
        with torch.no_grad():
            self.cue_fc2_b[:, :dim].fill_(1.0)

    def forward_real(self, real_imag: torch.Tensor) -> torch.Tensor:
        ri_f = real_imag.float().permute(0, 3, 2, 1, 4)
        batch, frames = ri_f.shape[:2]
        peak = ri_f.abs().amax(dim=(1, 2, 3, 4), keepdim=True)
        ri_scaled = torch.where(peak > 0.0, ri_f / peak.clamp_min(1e-38), torch.zeros_like(ri_f))
        rel_rms = ri_scaled.square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
        real_imag = torch.where(rel_rms > 0.0, ri_scaled / rel_rms.clamp_min(1e-30), torch.zeros_like(ri_scaled))
        frame_power = real_imag.square().mean(dim=(2, 3, 4)).unsqueeze(-1)

        output = real_imag.new_zeros(batch, frames, self.num_bands, self.dim)
        band_power = real_imag.new_zeros(batch, frames, self.num_bands)
        spatial_all = real_imag.new_zeros(batch, frames, self.num_bands, 3)
        for group in self.groups:
            gtok, gpow, gsp = group(real_imag)
            output.index_copy_(2, group.band_ids, gtok)
            band_power.index_copy_(2, group.band_ids, gpow)
            spatial_all.index_copy_(2, group.band_ids, gsp)

        log_rms = 0.5 * torch.log(band_power + 1e-14)
        frame_log_rms = 0.5 * torch.log(frame_power + 1e-14)
        spectral_rel = (log_rms - frame_log_rms).clamp(-16.0, 16.0)
        temporal_rel = frame_log_rms.clamp(-16.0, 16.0)
        cue_features = torch.cat((spectral_rel.unsqueeze(-1), temporal_rel.expand_as(log_rms).unsqueeze(-1), spatial_all), dim=-1)

        with torch.amp.autocast(device_type=output.device.type, enabled=False):
            cue_h = F.silu(torch.einsum("btne,neh->btnh", cue_features, self.cue_fc1_w.float()) + self.cue_fc1_b[None, None].float())
            cue_proj = torch.einsum("btnh,nhd->btnd", cue_h, self.cue_fc2_w.float()) + self.cue_fc2_b[None, None].float()
            meta = self.metadata_proj(self.band_metadata.to(output.device))[None, None]
        cue_scale, cue_shift = cue_proj.chunk(2, dim=-1)
        return output * torch.sigmoid(cue_scale) + cue_shift + meta


class BandMaskGroup(nn.Module):
    def __init__(self, dim: int, bands: Sequence[tuple[int, int]], band_ids: Sequence[int], band_width: int):
        super().__init__()
        self.matrix_channels = AUDIO_CHANNELS * AUDIO_CHANNELS
        self.total_complex_channels = self.matrix_channels + AUDIO_CHANNELS
        self.band_width = band_width
        self.num_group_bands = len(band_ids)
        feature_width = band_width * self.total_complex_channels * 2
        self.register_buffer("band_ids", torch.tensor(band_ids, dtype=torch.long), persistent=False)
        flat_indices = torch.stack([torch.arange(*bands[bid], dtype=torch.long) for bid in band_ids]).reshape(-1)
        self.register_buffer("flat_freq_indices", flat_indices, persistent=False)

        hidden_dim = max(dim, band_width * AUDIO_CHANNELS * 2)
        self.norm1 = nn.RMSNorm(dim)
        self.fc1_weight = nn.Parameter(torch.empty(self.num_group_bands, dim, hidden_dim))
        self.fc1_bias = nn.Parameter(torch.zeros(self.num_group_bands, hidden_dim))
        self.output_weight = nn.Parameter(torch.empty(self.num_group_bands, hidden_dim, feature_width))
        self.output_bias = nn.Parameter(torch.zeros(self.num_group_bands, feature_width))
        nn.init.normal_(self.fc1_weight, std=1.0 / math.sqrt(dim))
        nn.init.normal_(self.output_weight, std=0.25 / math.sqrt(hidden_dim))
        with torch.no_grad():
            self.output_weight.view(self.num_group_bands, hidden_dim, band_width, self.total_complex_channels, 2)[:, :, :, self.matrix_channels :, :].zero_()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, frames = x.shape[:2]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.norm1(x.float())
            h = F.silu(torch.einsum("btnd,ndh->btnh", h, self.fc1_weight.float()) + self.fc1_bias[None, None].float())
            raw = torch.einsum("btnh,nhq->btnq", h, self.output_weight.float()) + self.output_bias[None, None].float()
        raw = raw.reshape(batch, frames, self.num_group_bands, self.band_width, self.total_complex_channels, 2)
        source = raw.permute(0, 4, 2, 3, 1, 5).reshape(batch, self.total_complex_channels, self.num_group_bands * self.band_width, frames, 2)
        return source, self.flat_freq_indices


class MaskHead(nn.Module):
    def __init__(self, config: dict, bands: Sequence[tuple[int, int]]):
        super().__init__()
        self.matrix_channels = AUDIO_CHANNELS * AUDIO_CHANNELS
        self.total_complex_channels = self.matrix_channels + AUDIO_CHANNELS
        self.freq_bins = config["n_fft"] // 2 + 1
        grouped: dict[int, list[int]] = {}
        for bid, (s, e) in enumerate(bands):
            grouped.setdefault(e - s, []).append(bid)
        self.groups = nn.ModuleList(BandMaskGroup(config["dim"], bands, ids, w) for w, ids in sorted(grouped.items()))

    def forward_real(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, frames = x.shape[:2]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            output = x_f.new_zeros(batch, self.total_complex_channels, self.freq_bins, frames, 2)
            for group in self.groups:
                source, flat_indices = group(x_f.index_select(2, group.band_ids))
                output.index_copy_(2, flat_indices, source)
            output[:, 0, :, :, 0] += 0.5
            output[:, 3, :, :, 0] += 0.5
            mask = output[:, : self.matrix_channels].reshape(batch, AUDIO_CHANNELS, AUDIO_CHANNELS, self.freq_bins, frames, 2)
            return mask, output[:, self.matrix_channels :]


class StemSeparator(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        bands = build_bands(config["n_fft"], NUM_BANDS)
        self.band_split = BandSplit(config, bands)
        self.encoder = DualPathEncoder(config)
        self.mask_head = MaskHead(config, bands)
        imag_mask = torch.ones(1, 1, 1, config["n_fft"] // 2 + 1, 1, dtype=torch.float32)
        imag_mask[..., 0, :] = 0.0
        imag_mask[..., -1, :] = 0.0
        self.register_buffer("_hermitian_imag_mask", imag_mask, persistent=False)

    def forward(self, mixture_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.encoder(self.band_split.forward_real(torch.view_as_real(mixture_spec.to(torch.complex64))))
        mask_ri, res_ri = self.mask_head.forward_real(tokens)
        return torch.view_as_complex(mask_ri), torch.view_as_complex(res_ri)

    def estimate_specs(self, mixture_spec: torch.Tensor) -> torch.Tensor:
        mix = mixture_spec.to(torch.complex64)
        vocal_mask, vocal_res = self(mix)
        frame_peak = torch.maximum(mix.real.abs(), mix.imag.abs()).amax(dim=(1, 2), keepdim=True)
        safe_peak = frame_peak.clamp_min(1e-38)
        sr = torch.where(frame_peak > 0.0, mix.real / safe_peak, torch.zeros_like(mix.real))
        si = torch.where(frame_peak > 0.0, mix.imag / safe_peak, torch.zeros_like(mix.imag))
        frame_rms = frame_peak * (sr.square() + si.square()).mean(dim=(1, 2), keepdim=True).sqrt()
        vocal_est = ((vocal_mask * mix.unsqueeze(1)).sum(dim=2) + vocal_res * frame_rms).unsqueeze(1)
        vocal_est = torch.complex(vocal_est.real, vocal_est.imag * self._hermitian_imag_mask)
        mix_ref = mix[:, None]
        return torch.cat((vocal_est, mix_ref - vocal_est), dim=1)


def _parseval_bin_weights(freq_bins: int) -> torch.Tensor:
    w = torch.ones(1, 1, 1, freq_bins, 1, dtype=torch.float32)
    w[..., 0, :] = 0.5
    w[..., -1, :] = 0.5
    return w


def _mixture_weighted_complex_stft_mse(
    pred_spec: torch.Tensor,
    target_spec: torch.Tensor,
    mixture_spec: torch.Tensor,
    parseval_w: torch.Tensor,
    w_ms: float = 0.10,
) -> torch.Tensor:
    p_w_mix = parseval_w.squeeze(1)
    mix_sq = (mixture_spec.real.square() + mixture_spec.imag.square()).detach()
    mix_power = (mix_sq * p_w_mix).mean(dim=(1, 2, 3)).clamp_min(1e-24)
    diff_c = pred_spec - target_spec
    diff_sq = diff_c.real.square() + diff_c.imag.square()

    unif_mse = ((diff_sq * parseval_w).mean(dim=(1, 2, 3, 4)) / mix_power).mean()
    diff_mid = 0.5 * (diff_c[:, :, 0] + diff_c[:, :, 1])
    diff_side = 0.5 * (diff_c[:, :, 0] - diff_c[:, :, 1])
    mix_mid = (0.5 * (mixture_spec[:, 0] + mixture_spec[:, 1])).detach()
    mix_side = (0.5 * (mixture_spec[:, 0] - mixture_spec[:, 1])).detach()
    p_w_ms = parseval_w[:, :, 0]
    mid_denom = torch.maximum(((mix_mid.real.square() + mix_mid.imag.square()) * p_w_ms[:, 0]).mean(dim=(1, 2)), 0.05 * mix_power).clamp_min(1e-24)
    side_denom = torch.maximum(((mix_side.real.square() + mix_side.imag.square()) * p_w_ms[:, 0]).mean(dim=(1, 2)), 0.05 * mix_power).clamp_min(1e-24)
    ms_mse = 0.5 * (
        (((diff_mid.real.square() + diff_mid.imag.square()) * p_w_ms).mean(dim=(1, 2, 3)) / mid_denom).mean()
        + (((diff_side.real.square() + diff_side.imag.square()) * p_w_ms).mean(dim=(1, 2, 3)) / side_denom).mean()
    )
    return (1.0 - w_ms) * unif_mse + w_ms * ms_mse


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
        self,
        resolutions: Sequence[tuple[int, int, int]] = (
            (4096, 1024, 4096),
            (2048, 512, 2048),
            (1024, 256, 1024),
            (512, 128, 512),
            (256, 64, 256),
        ),
    ):
        super().__init__()
        self.resolutions = tuple(resolutions)
        for i, (n_fft, _hop, win_length) in enumerate(self.resolutions):
            self.register_buffer(f"window_{i}", torch.hann_window(win_length), persistent=False)
            self.register_buffer(f"parseval_{i}", _parseval_bin_weights(n_fft // 2 + 1), persistent=False)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, mixture: torch.Tensor) -> torch.Tensor:
        pred_flat = prediction.reshape(-1, prediction.shape[-1]).float()
        targ_flat = target.reshape(-1, target.shape[-1]).float()
        mix_flat = mixture.reshape(-1, mixture.shape[-1]).float().detach()
        n = pred_flat.shape[0]
        all_flat = torch.cat((pred_flat, targ_flat, mix_flat), dim=0)
        total = pred_flat.new_tensor(0.0)
        for i, (n_fft, hop_length, win_length) in enumerate(self.resolutions):
            win = getattr(self, f"window_{i}")
            pw = getattr(self, f"parseval_{i}")
            win_norm = (0.5 * win.square().sum()).sqrt().clamp_min(1e-8)
            all_spec = torch.stft(all_flat, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=win, center=True, pad_mode="constant", return_complex=True) / win_norm
            f, t = all_spec.shape[-2:]
            total = total + _mixture_weighted_complex_stft_mse(
                all_spec[:n].reshape(*prediction.shape[:-1], f, t),
                all_spec[n : 2 * n].reshape(*target.shape[:-1], f, t),
                all_spec[2 * n :].reshape(*mixture.shape[:-1], f, t),
                pw,
            )
        return total / len(self.resolutions)


def mixture_normalized_wave_mse(prediction: torch.Tensor, target: torch.Tensor, mixture_power: torch.Tensor) -> torch.Tensor:
    diff = prediction.float() - target.float()
    mse = diff.square().mean(dim=tuple(range(1, diff.ndim)))
    return (mse / mixture_power.float().detach().clamp_min(1e-24)).mean()


def mid_side(audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (audio[..., 0, :] + audio[..., 1, :]) * 0.5, (audio[..., 0, :] - audio[..., 1, :]) * 0.5


class SeparationLoss(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.mrstft = MultiResolutionSTFTLoss()
        self.register_buffer("window", torch.hann_window(config["win_length"]), persistent=False)
        self.register_buffer("main_parseval", _parseval_bin_weights(config["n_fft"] // 2 + 1), persistent=False)

    def compute_from_estimates(
        self,
        estimates: torch.Tensor,
        mixture_spec: torch.Tensor,
        target_audio: torch.Tensor,
        mixture_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        estimates = estimates.to(torch.complex64)
        mixture_spec = mixture_spec.to(torch.complex64)
        target_audio = target_audio.float()
        mixture_audio = mixture_audio.float()
        mix_power = mixture_audio.square().mean(dim=(-2, -1)).detach()

        pred_audio = make_istft(estimates, target_audio.shape[-1], self.config["n_fft"], self.config["hop_length"], self.config["win_length"], self.window)
        vocal_target_spec = make_stft(target_audio[:, 0], self.config["n_fft"], self.config["hop_length"], self.config["win_length"], self.window)
        target_specs = torch.stack((vocal_target_spec, mixture_spec - vocal_target_spec), dim=1)

        mix_mid, mix_side = mid_side(mixture_audio)
        mid_anchor = torch.maximum(mix_mid.square().mean(dim=-1), 0.05 * mix_power).detach()
        side_anchor = torch.maximum(mix_side.square().mean(dim=-1), 0.05 * mix_power).detach()

        wave_loss = mixture_normalized_wave_mse(pred_audio, target_audio, mix_power)
        pred_mid, pred_side = mid_side(pred_audio)
        true_mid, true_side = mid_side(target_audio)
        midside_loss = 0.5 * (
            mixture_normalized_wave_mse(pred_mid, true_mid, mid_anchor)
            + mixture_normalized_wave_mse(pred_side, true_side, side_anchor)
        )
        mrstft_loss = self.mrstft(pred_audio, target_audio, mixture_audio)

        win_norm = (0.5 * self.window.square().sum()).sqrt().clamp_min(1e-8)
        main_stft_loss = _mixture_weighted_complex_stft_mse(
            estimates / win_norm, target_specs / win_norm, mixture_spec / win_norm, self.main_parseval
        )
        total = wave_loss + 0.50 * main_stft_loss + 0.50 * mrstft_loss + 0.10 * midside_loss
        return total, {"wave": wave_loss.detach(), "stft": main_stft_loss.detach(), "mr": mrstft_loss.detach()}


@dataclass(frozen=True)
class AudioInfo:
    path: str
    frames: int
    sample_rate: int

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate


def find_optional_audio_file(directory: str, stem: str) -> str | None:
    by_lower = {name.lower(): name for name in os.listdir(directory)}
    for ext in AUDIO_EXTENSIONS:
        actual = by_lower.get(f"{stem}{ext}")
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
    if bass and drums and other:
        return {"vocals": (vocals,), "other": (bass, drums, other)}
    if bass or drums:
        return None
    acc = find_optional_audio_file(directory, "instrumental") or find_optional_audio_file(directory, "accompaniment") or other
    return {"vocals": (vocals,), "other": (acc,)} if acc else None


def load_stereo(path: str, sample_rate: int, start: int = 0, frames: int = -1) -> torch.Tensor:
    audio_np, sr = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    audio = torch.nan_to_num(torch.from_numpy(audio_np.T))
    audio = audio.repeat(2, 1) if audio.shape[0] == 1 else audio[:2]
    return torchaudio.functional.resample(audio, sr, sample_rate) if sr != sample_rate else audio


class StemDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        sample_rate: int = 44_100,
        segment_samples: int = 352_800,
        virtual_size: int = 50_000,
        remix_probability: float = 0.5,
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

        track_dirs = [os.path.join(root_dir, n) for n in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, n))]
        running = 0.0
        for track_dir in tqdm(track_dirs, desc="Caching tracks"):
            resolved = resolve_target_paths(track_dir)
            if resolved is None:
                continue
            track = {
                stem: tuple(AudioInfo(p, sf.info(p).frames, sf.info(p).samplerate) for p in paths)
                for stem, paths in resolved.items()
            }
            self.tracks.append(track)
            dur = min(min(i.duration for i in track[s]) for s in STEMS)
            running += max(dur, self.segment_seconds) ** 0.75
            self.track_cum_weights.append(running)
            if len(track["other"]) > 1:
                self.multistem_other_tracks.append(track)
        if not self.tracks:
            raise RuntimeError(f"No complete {STEMS} tracks found under {root_dir!r}.")

    def __len__(self) -> int:
        return self.virtual_size

    def _choose_track(self) -> dict[str, tuple[AudioInfo, ...]]:
        return random.choices(self.tracks, cum_weights=self.track_cum_weights, k=1)[0]

    def _load_segment(self, info: AudioInfo, start_seconds: float) -> torch.Tensor:
        src_start = max(0, min(int(round(start_seconds * info.sample_rate)), max(0, info.frames - 1)))
        src_frames = int(math.ceil(self.segment_seconds * info.sample_rate))
        audio = load_stereo(info.path, self.sample_rate, start=src_start, frames=src_frames)
        if audio.shape[-1] < self.segment_samples:
            audio = F.pad(audio, (0, self.segment_samples - audio.shape[-1]))
        return audio[..., : self.segment_samples].contiguous()

    def _load_target(self, infos: Sequence[AudioInfo], start_seconds: float) -> torch.Tensor:
        return torch.stack([self._load_segment(info, start_seconds) for info in infos]).sum(dim=0)

    def _random_start(self, infos: Sequence[AudioInfo]) -> float:
        return random.uniform(0.0, max(0.0, min(i.duration for i in infos) - self.segment_seconds))

    def _sample_targets(self) -> torch.Tensor:
        if random.random() < self.remix_probability:
            for _ in range(4):
                v_infos = self._choose_track()["vocals"]
                vocal_crop = self._load_target(v_infos, self._random_start(v_infos))
                if vocal_crop.square().mean().sqrt() >= self.min_activity_rms:
                    break
            o_infos = self._choose_track()["other"]
            if len(o_infos) > 1 and len(self.multistem_other_tracks) > 1 and random.random() < 0.6:
                parts = []
                for idx in range(len(o_infos)):
                    d_infos = random.choice(self.multistem_other_tracks)["other"]
                    info = d_infos[min(idx, len(d_infos) - 1)]
                    parts.append(self._load_segment(info, self._random_start((info,))))
                other_crop = torch.stack(parts).sum(dim=0)
            else:
                other_crop = self._load_target(o_infos, self._random_start(o_infos))
            return torch.stack((vocal_crop, other_crop))

        for _ in range(3):
            track = self._choose_track()
            dur = min(min(i.duration for i in track[s]) for s in STEMS)
            start = random.uniform(0.0, max(0.0, dur - self.segment_seconds))
            pair = torch.stack([self._load_target(track[s], start) for s in STEMS])
            if pair.sum(dim=0).square().mean().sqrt() >= self.min_activity_rms:
                break
        return pair

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        for _ in range(20):
            targets = self._sample_targets()
            mixture = targets.sum(dim=0)
            if mixture.square().mean().sqrt() >= self.min_activity_rms:
                return mixture, targets
        return mixture, targets


class WeightedDataset(Dataset):
    def __init__(self, datasets: Sequence[Dataset], weights: Sequence[float]):
        self.datasets = list(datasets)
        total = float(sum(weights))
        self.probabilities = [float(w) / total for w in weights]

    def __len__(self) -> int:
        return sum(len(d) for d in self.datasets)

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        ds = random.choices(self.datasets, weights=self.probabilities, k=1)[0]
        return ds[random.randrange(len(ds))]


def build_training_dataset(args: argparse.Namespace) -> Dataset:
    if args.data_dir:
        sources = [(args.data_dir, 1.0)]
    else:
        dirs = [p.strip() for p in args.data_dirs.split(",") if p.strip()]
        weights = [float(p.strip()) for p in args.data_weights.split(",") if p.strip()]
        sources = list(zip(dirs, weights))
    datasets = [
        StemDataset(root, args.sample_rate, args.segment_samples, args.dataset_size, args.remix_probability)
        for root, _ in sources
    ]
    return datasets[0] if len(datasets) == 1 else WeightedDataset(datasets, [w for _, w in sources])


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9996):
        self.model = model
        self.decay = decay
        self.updates = 0
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self) -> None:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        pairs = [(self.shadow[n], p.detach().float()) for n, p in self.model.named_parameters() if p.requires_grad]
        shadow_t, param_t = zip(*pairs)
        torch._foreach_lerp_(shadow_t, param_t, 1.0 - decay)

    @contextlib.contextmanager
    def average_parameters(self):
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    self.backup[n] = p.detach().clone()
                    p.copy_(self.shadow[n].to(dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in self.model.named_parameters():
                    if p.requires_grad and n in self.backup:
                        p.copy_(self.backup[n])
            self.backup = {}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], updates: int = 0) -> None:
        cleaned = clean_state_dict(state_dict)
        for n, t in self.shadow.items():
            t.copy_(cleaned[n].float())
        self.updates = max(0, int(updates))


def _step_from_name(path: Path) -> int:
    m = re.search(r"step_(\d+)", path.name)
    return int(m.group(1)) if m else 0


def _sdr_from_name(path: Path) -> float:
    m = re.search(r"sdr_(-?\d+(?:\.\d+)?)\.pt$", path.name)
    return float(m.group(1)) if m else -float("inf")


def find_latest_checkpoint(folder: str = "ckpts") -> str | None:
    paths = list(Path(folder).glob("checkpoint_step_*.pt"))
    return str(max(paths, key=_step_from_name)) if paths else None


def find_best_checkpoint(folder: str = "best_ckpts") -> str | None:
    paths = list(Path(folder).glob("*.pt"))
    return str(max(paths, key=_sdr_from_name)) if paths else None


def save_checkpoint(
    path: str,
    model: StemSeparator,
    ema: EMA,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_sdr: float,
    avg_loss: float,
) -> None:
    payload = {
        "step": step,
        "model_state_dict": clean_state_dict(model.state_dict()),
        "ema_state_dict": clean_state_dict(ema.shadow),
        "ema_updates": ema.updates,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_sdr": best_sdr,
        "avg_loss": avg_loss,
        "stems": STEMS,
        "model_config": model.config,
    }
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst)


def prune_old_checkpoints(folder: str, keep: int = 3, by_sdr: bool = False) -> None:
    paths = list(Path(folder).glob("*.pt"))
    paths.sort(key=lambda p: (_sdr_from_name(p) if by_sdr else 0.0, _step_from_name(p)))
    for p in paths[:-keep]:
        p.unlink(missing_ok=True)


def crossfade_window(length: int, fade_in: int, fade_out: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    window = torch.ones(length, device=device, dtype=dtype)
    if fade_in > 0:
        window[:fade_in] *= torch.sin(torch.linspace(0.0, math.pi / 2.0, fade_in, device=device, dtype=dtype)).square()
    if fade_out > 0:
        window[-fade_out:] *= torch.sin(torch.linspace(0.0, math.pi / 2.0, fade_out, device=device, dtype=dtype)).square().flip(0)
    return window


def chunk_starts(total_length: int, chunk_size: int, overlap: int) -> list[int]:
    if total_length <= chunk_size:
        return [0]
    span = total_length - chunk_size
    n = int(math.ceil(span / (chunk_size - overlap)))
    return [int(round(i * span / n)) for i in range(n + 1)]


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


@torch.inference_mode()
def separate_tensor(
    model: StemSeparator,
    mixture: torch.Tensor,
    chunk_size: int,
    overlap: int,
    device: torch.device,
    precision: str = "fp32",
    show_progress: bool = False,
) -> list[torch.Tensor]:
    mixture = (mixture.repeat(2, 1) if mixture.shape[0] == 1 else mixture[:2]).to(device=device, dtype=torch.float32)
    orig_length = mixture.shape[-1]
    pad = model.config["n_fft"] // 2
    padded = F.pad(mixture, (pad, pad))
    total_length = padded.shape[-1]
    starts = chunk_starts(total_length, chunk_size, overlap)
    output = torch.zeros(len(STEMS), AUDIO_CHANNELS, total_length, device=device, dtype=torch.float32)
    weight_sum = torch.zeros(total_length, device=device, dtype=torch.float32)
    stft_window = torch.hann_window(model.config["win_length"], device=device)

    indices = tqdm(range(len(starts)), total=len(starts), desc="Separating", leave=False) if show_progress else range(len(starts))
    for i in indices:
        start = starts[i]
        usable = min(chunk_size, total_length - start)
        chunk = padded[:, start : start + usable]
        if usable < chunk_size:
            chunk = F.pad(chunk, (0, chunk_size - usable))
        spec = make_stft(chunk.unsqueeze(0), model.config["n_fft"], model.config["hop_length"], model.config["win_length"], stft_window)
        with autocast_context(device, precision):
            est_specs = model.estimate_specs(spec)
        est = make_istft(est_specs, chunk_size, model.config["n_fft"], model.config["hop_length"], model.config["win_length"], stft_window).squeeze(0)

        fade_in = min((starts[i - 1] + chunk_size) - start, usable) if i > 0 else 0
        fade_out = min((start + usable) - starts[i + 1], usable) if i < len(starts) - 1 else 0
        win = crossfade_window(usable, fade_in, fade_out, device, est.dtype)
        output[..., start : start + usable] += est[..., :usable] * win
        weight_sum[start : start + usable] += win

    output = (output / weight_sum.clamp_min(1e-8))[..., pad : pad + orig_length]
    output[1] = output[1] + (mixture - output.sum(dim=0))
    return [output[i] for i in range(len(STEMS))]


def calculate_track_sdr(prediction: torch.Tensor, target: torch.Tensor, activity_threshold: float = 1e-4) -> float | None:
    t = target.double()
    signal_power = t.square().sum()
    if (signal_power / t.numel()).sqrt() < activity_threshold:
        return None
    error_power = (prediction.double() - t).square().sum()
    score = float(10.0 * torch.log10((signal_power + 1e-30) / (error_power + 1e-30)))
    return score if math.isfinite(score) else None


@torch.inference_mode()
def validate(
    model: StemSeparator,
    test_dir: str,
    device: torch.device,
    chunk_size: int,
    overlap: int,
) -> tuple[list[float], float | None]:
    model.eval()
    track_dirs = [os.path.join(test_dir, n) for n in sorted(os.listdir(test_dir)) if os.path.isdir(os.path.join(test_dir, n))] if os.path.isdir(test_dir) else []
    per_stem: list[list[float]] = [[] for _ in STEMS]
    for track_dir in tqdm(track_dirs, desc="Validating", leave=False):
        resolved = resolve_target_paths(track_dir)
        if resolved is None:
            continue
        targets = []
        for stem in STEMS:
            comps = [load_stereo(p, model.config["sample_rate"]) for p in resolved[stem]]
            min_len = min(c.shape[-1] for c in comps)
            targets.append(torch.stack([c[..., :min_len] for c in comps]).sum(dim=0))
        length = min(t.shape[-1] for t in targets)
        targets = [t[..., :length].to(device) for t in targets]
        mixture = torch.stack(targets).sum(dim=0)
        preds = separate_tensor(model, mixture, chunk_size, overlap, device, precision="fp32")
        for idx, (p, t) in enumerate(zip(preds, targets)):
            score = calculate_track_sdr(p, t)
            if score is not None:
                per_stem[idx].append(score)
    means = [sum(s) / len(s) if s else float("nan") for s in per_stem]
    all_scores = [x for s in per_stem for x in s]
    return means, (sum(all_scores) / len(all_scores) if all_scores else None)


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
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and args.precision == "fp16")
    step, best_sdr, avg_loss = 0, -float("inf"), 0.0
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path else None
    if ckpt is not None:
        model.load_state_dict(clean_state_dict(ckpt.get("model_state_dict", ckpt)))
    ema = EMA(model, decay=args.ema_decay)
    if ckpt is not None:
        if "ema_state_dict" in ckpt:
            ema.load_state_dict(ckpt["ema_state_dict"], int(ckpt.get("ema_updates", 0)))
        step = int(ckpt.get("step", 0))
        best_sdr = float(ckpt.get("best_sdr", best_sdr))
        avg_loss = float(ckpt.get("avg_loss", 0.0))
        if not args.reset_optimizer and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler.is_enabled() and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        print(f"Resumed from {checkpoint_path} at step {step}")

    if args.compile:
        model.encoder.compile_layers(mode="default")

    stft_window = loss_module.window
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(
        initial=step,
        total=args.max_steps or None,
        dynamic_ncols=True,
        mininterval=0.5,
        bar_format="{desc} | {n_fmt} steps [{elapsed}, {rate_fmt}{postfix}]",
    )
    data_iter = iter(dataloader)
    stop_requested = False

    def request_stop(_sig: int, _frame: object) -> None:
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True

    prev_handler = signal.signal(signal.SIGINT, request_stop)
    while not stop_requested and (args.max_steps == 0 or step < args.max_steps):
        model.train()
        acc_loss = torch.zeros((), device=device)
        metrics: dict[str, torch.Tensor] = {}
        ok = True

        for _ in range(args.grad_accumulation):
            try:
                mixture_audio, target_audio = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                mixture_audio, target_audio = next(data_iter)
            mixture_audio = mixture_audio.to(device, non_blocking=True)
            target_audio = target_audio.to(device, non_blocking=True)
            mixture_spec = make_stft(mixture_audio, model.config["n_fft"], model.config["hop_length"], model.config["win_length"], stft_window)

            with autocast_context(device, args.precision):
                estimates = model.estimate_specs(mixture_spec)
            loss, metrics = loss_module.compute_from_estimates(estimates, mixture_spec, target_audio, mixture_audio)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                ok = False
                break
            scaler.scale(loss / args.grad_accumulation).backward()
            acc_loss.add_(loss.detach())

        if not ok:
            continue

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=False)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        ema.update()

        step += 1
        step_loss = float(acc_loss.div_(args.grad_accumulation))
        avg_loss = step_loss if step == 1 else 0.995 * avg_loss + 0.005 * step_loss
        lr = optimizer.param_groups[0].get("d", 1.0) * optimizer.param_groups[0]["lr"]
        progress.set_description(f"Step {step} | loss {step_loss:.4f} | avg {avg_loss:.4f} | lr {lr:.2e} | grad {float(grad_norm):.2f} | best {best_sdr:.4f}", refresh=False)
        progress.set_postfix({k: f"{float(v):.3f}" for k, v in metrics.items()}, refresh=False)
        progress.update(1)

        if step % args.checkpoint_steps == 0:
            step_path = f"ckpts/checkpoint_step_{step}.pt"
            save_checkpoint(step_path, model, ema, optimizer, scaler, step, best_sdr, avg_loss)
            prune_old_checkpoints("ckpts", keep=3)
            with ema.average_parameters():
                ctx = torch.compiler.set_stance("force_eager") if args.compile and hasattr(torch.compiler, "set_stance") else contextlib.nullcontext()
                with ctx:
                    stem_scores, combined = validate(model, args.test_dir, device, args.segment_samples, args.inference_overlap)
            if combined is not None:
                scores_str = ", ".join(f"{s}: {v:.4f} dB" for s, v in zip(STEMS, stem_scores))
                print(f"\nVal step {step}: {scores_str}, combined: {combined:.4f} dB")
                if combined > best_sdr:
                    best_sdr = combined
                    save_checkpoint(step_path, model, ema, optimizer, scaler, step, best_sdr, avg_loss)
                    best_path = f"best_ckpts/checkpoint_step_{step}_sdr_{combined:.4f}.pt"
                    save_checkpoint(best_path, model, ema, optimizer, scaler, step, best_sdr, avg_loss)
                    prune_old_checkpoints("best_ckpts", keep=2, by_sdr=True)
                    print(f"New best: {best_path}\n")

    progress.close()
    signal.signal(signal.SIGINT, prev_handler)
    if step > 0:
        save_checkpoint(f"ckpts/checkpoint_step_{step}.pt", model, ema, optimizer, scaler, step, best_sdr, avg_loss)
        prune_old_checkpoints("ckpts", keep=3)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="124-band RoPE Transformer MVSEP Separator")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--infer", action="store_true")

    p.add_argument("--data_dirs", type=str, default="train1,train2")
    p.add_argument("--data_weights", type=str, default="1,1")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--test_dir", type=str, default="test")
    p.add_argument("--input_file", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="outputs")
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--latest", action="store_true")
    p.add_argument("--reset_optimizer", action="store_true")
    p.add_argument("--fresh", action="store_true")

    p.add_argument("--sample_rate", type=int, default=44_100)
    p.add_argument("--n_fft", type=int, default=2048)
    p.add_argument("--hop_length", type=int, default=512)
    p.add_argument("--win_length", type=int, default=2048)
    p.add_argument("--segment_seconds", type=float, default=8.0)
    p.add_argument("--inference_overlap_seconds", type=float, default=None)
    p.add_argument("--model_dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=14)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--ffn_mult", type=float, default=8.0 / 3.0)
    p.add_argument("--drop_path", type=float, default=0.0)
    p.add_argument("--ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true")

    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accumulation", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--dataset_size", type=int, default=50_000)
    p.add_argument("--remix_probability", type=float, default=0.5)
    p.add_argument("--checkpoint_steps", type=int, default=8_000)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9996)
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="fp32")
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.inference_overlap_seconds = args.inference_overlap_seconds if args.inference_overlap_seconds is not None else 0.30 * args.segment_seconds
    os.makedirs("ckpts", exist_ok=True)
    os.makedirs("best_ckpts", exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    args.segment_samples = int(round(args.segment_seconds * args.sample_rate))
    args.inference_overlap = int(round(args.inference_overlap_seconds * args.sample_rate))
    config = {
        "sample_rate": args.sample_rate,
        "n_fft": args.n_fft,
        "hop_length": args.hop_length,
        "win_length": args.win_length,
        "segment_samples": args.segment_samples,
        "dim": args.model_dim,
        "depth": args.depth,
        "num_heads": args.num_heads,
        "ffn_mult": args.ffn_mult,
        "drop_path": args.drop_path,
        "use_checkpoint": args.ckpt,
        "architecture": "bs124_rope_transformer",
    }

    ckpt_path = args.checkpoint_path
    if ckpt_path is None:
        ckpt_path = (find_latest_checkpoint("ckpts") if not args.fresh else None) if args.train else (find_latest_checkpoint("ckpts") if args.latest else find_best_checkpoint("best_ckpts"))

    if args.infer and ckpt_path:
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("model_config")
        if saved:
            config.update({k: saved[k] for k in config if k in saved})
            args.segment_samples = config["segment_samples"]
            args.inference_overlap = min(int(round(args.inference_overlap_seconds * config["sample_rate"])), args.segment_samples - 1)

    model = StemSeparator(config)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    if args.train:
        dataset = build_training_dataset(args)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
            prefetch_factor=2 if args.num_workers > 0 else None,
            drop_last=True,
        )
        optimizer = Prodigy(model.parameters(), lr=1.0)
        train(model, dataloader, optimizer, SeparationLoss(config), device, args, ckpt_path)
        return

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(clean_state_dict(ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt))
    model.to(device).eval()
    if args.compile:
        model.encoder.compile_layers(mode="default")
    mixture = load_stereo(args.input_file, config["sample_rate"])
    preds = separate_tensor(model, mixture, args.segment_samples, args.inference_overlap, device, args.precision, show_progress=True)
    prefix = Path(args.input_file).stem
    for stem, pred in zip(STEMS, preds):
        out = os.path.join(args.output_dir, f"{prefix}_{stem}.wav")
        sf.write(out, pred.cpu().numpy().T, config["sample_rate"], subtype="FLOAT")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()