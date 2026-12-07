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
from typing import Sequence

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

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_USE_TRITON_KERNELS = _HAS_TRITON

STEMS = ("vocals", "other")
AUDIO_EXTENSIONS = (".wav", ".flac")
VALIDATION_METRIC = "mean_full_track_sdr_v1"
CHECKPOINT_FORMAT_VERSION = 1
RUNTIME_CONFIG_FIELDS = frozenset({"use_checkpoint", "dropout", "drop_path"})


# ---------------------------------------------------------------------------
# Fused Triton kernel for QK-RMSNorm + RoPE + BHSD transpose (CUDA)
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _qkv_qknorm_rope_fwd_kernel(
        qkv_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        stride_qkv_t,
        stride_cos_s,
        stride_sin_s,
        stride_o_b,
        stride_o_h,
        stride_o_s,
        stride_r_b,
        stride_r_h,
        stride_r_s,
        N_TOKENS,
        S,
        D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)

        t_idx = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_idx < N_TOKENS
        b_idx = (t_idx // S).to(tl.int64)
        s_idx = (t_idx % S).to(tl.int64)
        t_i64 = t_idx.to(tl.int64)

        d_idx = tl.arange(0, BLOCK_HALF)
        d_mask = d_idx < HALF
        mask_2d = t_mask[:, None] & d_mask[None, :]

        cos = tl.load(
            cos_ptr + s_idx[:, None] * stride_cos_s + d_idx[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + s_idx[:, None] * stride_sin_s + d_idx[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)

        h_off = pid_h * HEAD_DIM
        q_base = qkv_ptr + t_i64[:, None] * stride_qkv_t + h_off
        q1 = tl.load(q_base + d_idx[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        q2 = tl.load(q_base + HALF + d_idx[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        wq1 = tl.load(wq_ptr + d_idx, mask=d_mask, other=0.0).to(tl.float32)
        wq2 = tl.load(wq_ptr + HALF + d_idx, mask=d_mask, other=0.0).to(tl.float32)

        var_q = (tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) / HEAD_DIM
        rstd_q = 1.0 / tl.sqrt(var_q + EPS)
        qn1 = q1 * rstd_q[:, None] * wq1[None, :]
        qn2 = q2 * rstd_q[:, None] * wq2[None, :]
        q_rot1 = qn1 * cos - qn2 * sin
        q_rot2 = qn2 * cos + qn1 * sin

        out_off = (
            b_idx[:, None] * stride_o_b
            + pid_h.to(tl.int64) * stride_o_h
            + s_idx[:, None] * stride_o_s
        )
        tl.store(q_out_ptr + out_off + d_idx[None, :], q_rot1, mask=mask_2d)
        tl.store(q_out_ptr + out_off + HALF + d_idx[None, :], q_rot2, mask=mask_2d)

        rstd_off = (
            b_idx * stride_r_b
            + pid_h.to(tl.int64) * stride_r_h
            + s_idx * stride_r_s
        )
        tl.store(q_rstd_ptr + rstd_off, rstd_q, mask=t_mask)

        k_base = q_base + D
        k1 = tl.load(k_base + d_idx[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        k2 = tl.load(k_base + HALF + d_idx[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        wk1 = tl.load(wk_ptr + d_idx, mask=d_mask, other=0.0).to(tl.float32)
        wk2 = tl.load(wk_ptr + HALF + d_idx, mask=d_mask, other=0.0).to(tl.float32)

        var_k = (tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) / HEAD_DIM
        rstd_k = 1.0 / tl.sqrt(var_k + EPS)
        kn1 = k1 * rstd_k[:, None] * wk1[None, :]
        kn2 = k2 * rstd_k[:, None] * wk2[None, :]
        k_rot1 = kn1 * cos - kn2 * sin
        k_rot2 = kn2 * cos + kn1 * sin

        tl.store(k_out_ptr + out_off + d_idx[None, :], k_rot1, mask=mask_2d)
        tl.store(k_out_ptr + out_off + HALF + d_idx[None, :], k_rot2, mask=mask_2d)
        tl.store(k_rstd_ptr + rstd_off, rstd_k, mask=t_mask)

        v_base = q_base + 2 * D
        v1 = tl.load(v_base + d_idx[None, :], mask=mask_2d, other=0.0)
        v2 = tl.load(v_base + HALF + d_idx[None, :], mask=mask_2d, other=0.0)
        tl.store(v_out_ptr + out_off + d_idx[None, :], v1, mask=mask_2d)
        tl.store(v_out_ptr + out_off + HALF + d_idx[None, :], v2, mask=mask_2d)

    @triton.jit
    def _qkv_qknorm_rope_bwd_kernel(
        dq_out_ptr,
        dk_out_ptr,
        dv_out_ptr,
        qkv_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        dqkv_ptr,
        partial_dwq_ptr,
        partial_dwk_ptr,
        stride_qkv_t,
        stride_dqkv_t,
        stride_cos_s,
        stride_sin_s,
        stride_o_b,
        stride_o_h,
        stride_o_s,
        stride_r_b,
        stride_r_h,
        stride_r_s,
        stride_p_t,
        stride_p_h,
        N_TOKENS,
        S,
        D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)

        t_idx = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_idx < N_TOKENS
        b_idx = (t_idx // S).to(tl.int64)
        s_idx = (t_idx % S).to(tl.int64)
        t_i64 = t_idx.to(tl.int64)

        d_idx = tl.arange(0, BLOCK_HALF)
        d_mask = d_idx < HALF
        mask_2d = t_mask[:, None] & d_mask[None, :]

        cos = tl.load(
            cos_ptr + s_idx[:, None] * stride_cos_s + d_idx[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + s_idx[:, None] * stride_sin_s + d_idx[None, :],
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)

        out_off = (
            b_idx[:, None] * stride_o_b
            + pid_h.to(tl.int64) * stride_o_h
            + s_idx[:, None] * stride_o_s
        )
        rstd_off = (
            b_idx * stride_r_b
            + pid_h.to(tl.int64) * stride_r_h
            + s_idx * stride_r_s
        )
        h_off = pid_h * HEAD_DIM
        q_base = qkv_ptr + t_i64[:, None] * stride_qkv_t + h_off
        dq_base = dqkv_ptr + t_i64[:, None] * stride_dqkv_t + h_off
        p_off = pid_t.to(tl.int64) * stride_p_t + pid_h.to(tl.int64) * stride_p_h

        dq1 = tl.load(dq_out_ptr + out_off + d_idx[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        dq2 = tl.load(
            dq_out_ptr + out_off + HALF + d_idx[None, :], mask=mask_2d, other=0.0
        ).to(tl.float32)
        dqn1 = dq1 * cos + dq2 * sin
        dqn2 = dq2 * cos - dq1 * sin

        q1 = tl.load(q_base + d_idx[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        q2 = tl.load(q_base + HALF + d_idx[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        rstd_q = tl.load(q_rstd_ptr + rstd_off, mask=t_mask, other=0.0).to(tl.float32)
        wq1 = tl.load(wq_ptr + d_idx, mask=d_mask, other=0.0).to(tl.float32)
        wq2 = tl.load(wq_ptr + HALF + d_idx, mask=d_mask, other=0.0).to(tl.float32)

        q_hat1 = q1 * rstd_q[:, None]
        q_hat2 = q2 * rstd_q[:, None]
        dwq1 = tl.sum(tl.where(mask_2d, dqn1 * q_hat1, 0.0), axis=0)
        dwq2 = tl.sum(tl.where(mask_2d, dqn2 * q_hat2, 0.0), axis=0)
        tl.store(partial_dwq_ptr + p_off + d_idx, dwq1, mask=d_mask)
        tl.store(partial_dwq_ptr + p_off + HALF + d_idx, dwq2, mask=d_mask)

        uq1 = dqn1 * wq1[None, :]
        uq2 = dqn2 * wq2[None, :]
        dot_q = (tl.sum(uq1 * q_hat1, axis=1) + tl.sum(uq2 * q_hat2, axis=1)) / HEAD_DIM
        dq_in1 = rstd_q[:, None] * (uq1 - q_hat1 * dot_q[:, None])
        dq_in2 = rstd_q[:, None] * (uq2 - q_hat2 * dot_q[:, None])
        tl.store(dq_base + d_idx[None, :], dq_in1, mask=mask_2d)
        tl.store(dq_base + HALF + d_idx[None, :], dq_in2, mask=mask_2d)

        dk1 = tl.load(dk_out_ptr + out_off + d_idx[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        dk2 = tl.load(
            dk_out_ptr + out_off + HALF + d_idx[None, :], mask=mask_2d, other=0.0
        ).to(tl.float32)
        dkn1 = dk1 * cos + dk2 * sin
        dkn2 = dk2 * cos - dk1 * sin

        k_base = q_base + D
        dk_base = dq_base + D
        k1 = tl.load(k_base + d_idx[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        k2 = tl.load(k_base + HALF + d_idx[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        rstd_k = tl.load(k_rstd_ptr + rstd_off, mask=t_mask, other=0.0).to(tl.float32)
        wk1 = tl.load(wk_ptr + d_idx, mask=d_mask, other=0.0).to(tl.float32)
        wk2 = tl.load(wk_ptr + HALF + d_idx, mask=d_mask, other=0.0).to(tl.float32)

        k_hat1 = k1 * rstd_k[:, None]
        k_hat2 = k2 * rstd_k[:, None]
        dwk1 = tl.sum(tl.where(mask_2d, dkn1 * k_hat1, 0.0), axis=0)
        dwk2 = tl.sum(tl.where(mask_2d, dkn2 * k_hat2, 0.0), axis=0)
        tl.store(partial_dwk_ptr + p_off + d_idx, dwk1, mask=d_mask)
        tl.store(partial_dwk_ptr + p_off + HALF + d_idx, dwk2, mask=d_mask)

        uk1 = dkn1 * wk1[None, :]
        uk2 = dkn2 * wk2[None, :]
        dot_k = (tl.sum(uk1 * k_hat1, axis=1) + tl.sum(uk2 * k_hat2, axis=1)) / HEAD_DIM
        dk_in1 = rstd_k[:, None] * (uk1 - k_hat1 * dot_k[:, None])
        dk_in2 = rstd_k[:, None] * (uk2 - k_hat2 * dot_k[:, None])
        tl.store(dk_base + d_idx[None, :], dk_in1, mask=mask_2d)
        tl.store(dk_base + HALF + d_idx[None, :], dk_in2, mask=mask_2d)

        dv_base = dq_base + 2 * D
        dv1 = tl.load(dv_out_ptr + out_off + d_idx[None, :], mask=mask_2d, other=0.0)
        dv2 = tl.load(
            dv_out_ptr + out_off + HALF + d_idx[None, :], mask=mask_2d, other=0.0
        )
        tl.store(dv_base + d_idx[None, :], dv1, mask=mask_2d)
        tl.store(dv_base + HALF + d_idx[None, :], dv2, mask=mask_2d)

    @torch.library.custom_op("mvsep::triton_qkv_qknorm_rope", mutates_args=())
    def _triton_qkv_qknorm_rope_op(
        qkv: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        num_heads: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len, three_d = qkv.shape
        dim = three_d // 3
        head_dim = dim // num_heads
        half = head_dim // 2
        q_out = torch.empty(
            (batch, num_heads, seq_len, head_dim), device=qkv.device, dtype=qkv.dtype
        )
        k_out = torch.empty_like(q_out)
        v_out = torch.empty_like(q_out)
        q_rstd = torch.empty(
            (batch, num_heads, seq_len), device=qkv.device, dtype=torch.float32
        )
        k_rstd = torch.empty_like(q_rstd)

        cos_2d = cos.reshape(seq_len, half).contiguous()
        sin_2d = sin.reshape(seq_len, half).contiguous()
        wq_c = wq.contiguous()
        wk_c = wk.contiguous()
        if qkv.stride(-1) != 1:
            qkv = qkv.contiguous()
        qkv_2d = qkv.reshape(batch * seq_len, three_d)
        n_tokens = batch * seq_len
        block_t = 128
        block_half = triton.next_power_of_2(half)
        grid = (triton.cdiv(n_tokens, block_t), num_heads)
        _qkv_qknorm_rope_fwd_kernel[grid](
            qkv_2d,
            wq_c,
            wk_c,
            cos_2d,
            sin_2d,
            q_out,
            k_out,
            v_out,
            q_rstd,
            k_rstd,
            qkv_2d.stride(0),
            cos_2d.stride(0),
            sin_2d.stride(0),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            q_rstd.stride(0),
            q_rstd.stride(1),
            q_rstd.stride(2),
            n_tokens,
            seq_len,
            D=dim,
            HEAD_DIM=head_dim,
            HALF=half,
            EPS=eps,
            BLOCK_T=block_t,
            BLOCK_HALF=block_half,
            num_warps=4,
            num_stages=2,
        )
        return q_out, k_out, v_out, q_rstd, k_rstd

    @_triton_qkv_qknorm_rope_op.register_fake
    def _(
        qkv: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        num_heads: int,
        eps: float,
    ):
        del wq, wk, cos, sin, eps
        batch, seq_len, three_d = qkv.shape
        head_dim = (three_d // 3) // num_heads
        q_out = qkv.new_empty((batch, num_heads, seq_len, head_dim))
        k_out = qkv.new_empty((batch, num_heads, seq_len, head_dim))
        v_out = qkv.new_empty((batch, num_heads, seq_len, head_dim))
        q_rstd = qkv.new_empty((batch, num_heads, seq_len), dtype=torch.float32)
        k_rstd = qkv.new_empty((batch, num_heads, seq_len), dtype=torch.float32)
        return q_out, k_out, v_out, q_rstd, k_rstd

    @torch.library.custom_op("mvsep::triton_qkv_qknorm_rope_bwd", mutates_args=())
    def _triton_qkv_qknorm_rope_bwd_op(
        dq_out: torch.Tensor,
        dk_out: torch.Tensor,
        dv_out: torch.Tensor,
        qkv: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_rstd: torch.Tensor,
        k_rstd: torch.Tensor,
        num_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len, three_d = qkv.shape
        dim = three_d // 3
        head_dim = dim // num_heads
        half = head_dim // 2

        dq_c = dq_out.contiguous()
        dk_c = dk_out.contiguous()
        dv_c = dv_out.contiguous()
        cos_2d = cos.reshape(seq_len, half).contiguous()
        sin_2d = sin.reshape(seq_len, half).contiguous()
        wq_c = wq.contiguous()
        wk_c = wk.contiguous()
        if qkv.stride(-1) != 1:
            qkv = qkv.contiguous()
        qkv_2d = qkv.reshape(batch * seq_len, three_d)

        n_tokens = batch * seq_len
        block_t = 128
        grid_t = triton.cdiv(n_tokens, block_t)
        dqkv = torch.empty((batch, seq_len, three_d), device=qkv.device, dtype=qkv.dtype)
        dqkv_2d = dqkv.reshape(batch * seq_len, three_d)
        partial_dwq = torch.empty(
            (grid_t, num_heads, head_dim), device=qkv.device, dtype=torch.float32
        )
        partial_dwk = torch.empty_like(partial_dwq)

        block_half = triton.next_power_of_2(half)
        grid = (grid_t, num_heads)
        _qkv_qknorm_rope_bwd_kernel[grid](
            dq_c,
            dk_c,
            dv_c,
            qkv_2d,
            wq_c,
            wk_c,
            cos_2d,
            sin_2d,
            q_rstd,
            k_rstd,
            dqkv_2d,
            partial_dwq,
            partial_dwk,
            qkv_2d.stride(0),
            dqkv_2d.stride(0),
            cos_2d.stride(0),
            sin_2d.stride(0),
            dq_c.stride(0),
            dq_c.stride(1),
            dq_c.stride(2),
            q_rstd.stride(0),
            q_rstd.stride(1),
            q_rstd.stride(2),
            partial_dwq.stride(0),
            partial_dwq.stride(1),
            n_tokens,
            seq_len,
            D=dim,
            HEAD_DIM=head_dim,
            HALF=half,
            BLOCK_T=block_t,
            BLOCK_HALF=block_half,
            num_warps=4,
            num_stages=2,
        )
        dwq = partial_dwq.sum(dim=(0, 1)).to(dtype=wq.dtype)
        dwk = partial_dwk.sum(dim=(0, 1)).to(dtype=wk.dtype)
        return dqkv, dwq, dwk

    @_triton_qkv_qknorm_rope_bwd_op.register_fake
    def _(
        dq_out: torch.Tensor,
        dk_out: torch.Tensor,
        dv_out: torch.Tensor,
        qkv: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_rstd: torch.Tensor,
        k_rstd: torch.Tensor,
        num_heads: int,
    ):
        del dq_out, dk_out, dv_out, cos, sin, q_rstd, k_rstd, num_heads
        return (
            torch.empty_like(qkv),
            torch.empty_like(wq),
            torch.empty_like(wk),
        )

    def _qkv_qknorm_rope_setup_context(ctx, inputs, output):
        qkv, wq, wk, cos, sin, num_heads, _eps = inputs
        _q_out, _k_out, _v_out, q_rstd, k_rstd = output
        ctx.save_for_backward(qkv, wq, wk, cos, sin, q_rstd, k_rstd)
        ctx.num_heads = num_heads

    def _qkv_qknorm_rope_backward(ctx, dq_out, dk_out, dv_out, _dq_rstd, _dk_rstd):
        qkv, wq, wk, cos, sin, q_rstd, k_rstd = ctx.saved_tensors
        dqkv, dwq, dwk = _triton_qkv_qknorm_rope_bwd_op(
            dq_out,
            dk_out,
            dv_out,
            qkv,
            wq,
            wk,
            cos,
            sin,
            q_rstd,
            k_rstd,
            ctx.num_heads,
        )
        return dqkv, dwq, dwk, None, None, None, None

    _triton_qkv_qknorm_rope_op.register_autograd(
        _qkv_qknorm_rope_backward,
        setup_context=_qkv_qknorm_rope_setup_context,
    )


@dataclass
class ModelConfig:
    sample_rate: int = 44_100
    n_fft: int = 2048
    hop_length: int = 441
    win_length: int = 2048
    audio_channels: int = 2
    num_stems: int = len(STEMS)
    num_bands: int = 124
    dim: int = 256
    depth: int = 14
    num_heads: int = 8
    ffn_mult: float = 3.0
    dropout: float = 0.0
    drop_path: float = 0.02
    use_checkpoint: bool = True
    architecture: str = "bs124_roformer"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.n_fft != 2048:
            raise ValueError(f"This architecture requires n_fft=2048, got {self.n_fft}.")
        if not 0 < self.win_length <= self.n_fft:
            raise ValueError("win_length must be in the range [1, n_fft].")
        if not 0 < self.hop_length <= self.win_length:
            raise ValueError("hop_length must be in the range [1, win_length].")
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
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not 0.0 <= self.drop_path < 1.0:
            raise ValueError("drop_path must be in [0, 1).")
        if self.num_bands != 124:
            raise ValueError(
                f"This architecture requires num_bands=124, got {self.num_bands}."
            )
        if self.architecture != "bs124_roformer":
            raise ValueError(f"Unsupported architecture {self.architecture!r}.")


@dataclass
class LossConfig:
    waveform_weight: float = 1.0
    mrstft_weight: float = 1.0


@dataclass(frozen=True)
class BandSpec:
    start: int
    end: int

    @property
    def width(self) -> int:
        return self.end - self.start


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


def db_to_gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


def build_bands(
    n_fft: int,
    num_bands: int = 124,
) -> list[BandSpec]:
    """Constructs `num_bands` contiguous, non-overlapping piecewise-linear
    subbands partitioning all `n_fft // 2 + 1` STFT bins (BS-RoFormer style).

    For the default n_fft=2048 (1025 bins @ 44.1 kHz, 21.53 Hz/bin):
      - 0.00 -  1.03 kHz (bins   0.. 48): 24 bands x  2 bins ( 43 Hz)
      - 1.03 -  2.58 kHz (bins  48..120): 24 bands x  3 bins ( 65 Hz)
      - 2.58 -  4.65 kHz (bins 120..216): 24 bands x  4 bins ( 86 Hz)
      - 4.65 -  7.75 kHz (bins 216..360): 24 bands x  6 bins (129 Hz)
      - 7.75 - 12.92 kHz (bins 360..600): 16 bands x 15 bins (323 Hz)
      - 12.92 - 18.09 kHz (bins 600..840):  8 bands x 30 bins (646 Hz)
      - 18.09 - 22.05 kHz (bins 840..1025): 4 bands x 46/46/46/47 bins
    """
    freq_bins = n_fft // 2 + 1
    if freq_bins != 1025 or num_bands != 124:
        raise ValueError(
            f"124-band BandSplit requires n_fft=2048 (1025 bins) and num_bands=124, "
            f"got n_fft={n_fft} ({freq_bins} bins), num_bands={num_bands}."
        )

    widths = (
        [2] * 24
        + [3] * 24
        + [4] * 24
        + [6] * 24
        + [15] * 16
        + [30] * 8
        + [46, 46, 46, 47]
    )

    bands: list[BandSpec] = []
    cursor = 0
    for w in widths:
        bands.append(BandSpec(start=cursor, end=cursor + w))
        cursor += w

    if cursor != freq_bins or len(bands) != num_bands:
        raise RuntimeError(
            f"Band split mismatch: covered {cursor}/{freq_bins} bins across {len(bands)} bands."
        )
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

    def get_cos_sin(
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
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if cos is None or sin is None:
            cos, sin = self.get_cos_sin(q.shape[2], q.device, q.dtype)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q_rot = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
        k_rot = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)
        return q_rot, k_rot


class RoPEBlock(nn.Module):
    """Standard Pre-RMSNorm RoPE Transformer block: QK-RMSNorm SDPA + SwiGLU FFN."""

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
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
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
        nn.init.normal_(self.qkv_proj.weight, std=in_std)
        nn.init.normal_(self.ffn_in.weight, std=in_std)
        nn.init.normal_(self.attn_out.weight, std=in_std * residual_scale)
        nn.init.normal_(
            self.ffn_out.weight,
            std=(1.0 / math.sqrt(self.ffn_out.in_features)) * residual_scale,
        )

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_eff, seq_len, dim = x.shape

        h = self.attn_norm(x)
        qkv = self.qkv_proj(h)
        if rope_cos is None or rope_sin is None:
            rope_cos, rope_sin = self.rope.get_cos_sin(seq_len, qkv.device, qkv.dtype)

        use_triton = (
            _USE_TRITON_KERNELS
            and _HAS_TRITON
            and qkv.is_cuda
            and self.head_dim <= 256
        )
        if use_triton:
            eps = (
                float(self.q_norm.eps)
                if self.q_norm.eps is not None
                else float(torch.finfo(qkv.dtype).eps)
            )
            q, k, v, _, _ = _triton_qkv_qknorm_rope_op(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                rope_cos,
                rope_sin,
                self.num_heads,
                eps,
            )
        else:
            q, k, v = qkv.chunk(3, dim=-1)
            q = self.q_norm(
                q.reshape(batch_eff, seq_len, self.num_heads, self.head_dim)
            ).transpose(1, 2)
            k = self.k_norm(
                k.reshape(batch_eff, seq_len, self.num_heads, self.head_dim)
            ).transpose(1, 2)
            v = v.reshape(batch_eff, seq_len, self.num_heads, self.head_dim).transpose(
                1, 2
            )
            q, k = self.rope(q, k, rope_cos, rope_sin)

        attn_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_p)
        attn = attn.transpose(1, 2).reshape(batch_eff, seq_len, dim)
        x = x + self.drop(self.attn_out(attn))

        h = self.ffn_norm(x)
        ffn_gate, ffn_val = self.ffn_in(h).chunk(2, dim=-1)
        ffn = F.silu(ffn_gate) * ffn_val
        x = x + self.drop(self.ffn_out(self.drop(ffn)))
        return x


class RoFormerEncoder(nn.Module):
    """Axial RoPE Transformer: alternates subband-axis and temporal-axis RoPEBlock layers."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.depth = config.depth
        self.drop_path = config.drop_path
        res_scale = 1.0 / math.sqrt(2.0 * config.depth)

        self.freq_layers = nn.ModuleList(
            RoPEBlock(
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
            RoPEBlock(
                dim=config.dim,
                num_heads=config.num_heads,
                ffn_mult=config.ffn_mult,
                rope_base=10_000.0,
                dropout=config.dropout,
                residual_scale=res_scale,
            )
            for _ in range(config.depth)
        )
        self.output_norm = nn.RMSNorm(config.dim)
        self.use_checkpoint = config.use_checkpoint

    def compile_layers(self, mode: str = "default") -> None:
        for unit in (*self.freq_layers, *self.time_layers):
            unit.compile(mode=mode, dynamic=False)

    @staticmethod
    def _run_module(
        module: nn.Module,
        x: torch.Tensor,
        use_checkpoint: bool,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not use_checkpoint:
            return module(x, rope_cos, rope_sin)
        return checkpoint(module, x, rope_cos, rope_sin, use_reentrant=False)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, bands, dim = x.shape
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))

        should_checkpoint = (
            self.use_checkpoint and torch.is_grad_enabled() and x.requires_grad
        )
        total_blocks = max(1, 2 * self.depth)

        freq_cos, freq_sin = self.freq_layers[0].rope.get_cos_sin(
            bands, x.device, x.dtype
        )
        time_cos, time_sin = self.time_layers[0].rope.get_cos_sin(
            frames, x.device, x.dtype
        )

        h = x
        for layer_idx, (freq_layer, time_layer) in enumerate(
            zip(self.freq_layers, self.time_layers)
        ):
            p_freq = self.drop_path * (2 * layer_idx) / total_blocks
            keep_f = self._drop_keep_mask(batch, p_freq, h.device, h.dtype)
            if not (isinstance(keep_f, float) and keep_f == 0.0):
                freq_in = h.reshape(batch * frames, bands, dim)
                freq_out = self._run_module(
                    freq_layer, freq_in, should_checkpoint, freq_cos, freq_sin
                )
                freq_out = freq_out.reshape(batch, frames, bands, dim)
                h = freq_out if keep_f is None else h + (freq_out - h) * keep_f

            p_time = self.drop_path * (2 * layer_idx + 1) / total_blocks
            keep_t = self._drop_keep_mask(batch, p_time, h.device, h.dtype)
            if not (isinstance(keep_t, float) and keep_t == 0.0):
                time_in = h.transpose(1, 2).reshape(batch * bands, frames, dim)
                time_out = self._run_module(
                    time_layer, time_in, should_checkpoint, time_cos, time_sin
                )
                time_out = (
                    time_out.reshape(batch, bands, frames, dim)
                    .transpose(1, 2)
                    .contiguous()
                )
                h = time_out if keep_t is None else h + (time_out - h) * keep_t

        return self.output_norm(h)


class BandInputGroup(nn.Module):
    """Batched per-band linear projection for non-overlapping bands of equal width."""

    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[BandSpec],
        band_ids: Sequence[int],
        width: int,
    ):
        super().__init__()
        self.width = width
        self.feature_width = width * config.audio_channels * 2
        self.num_group_bands = len(band_ids)

        self.register_buffer(
            "band_ids", torch.tensor(band_ids, dtype=torch.long), persistent=False
        )
        freq_indices = torch.stack(
            [
                torch.arange(bands[band_id].start, bands[band_id].end, dtype=torch.long)
                for band_id in band_ids
            ],
            dim=0,
        )
        self.register_buffer("freq_indices", freq_indices, persistent=False)

        self.gamma = nn.Parameter(
            torch.ones(self.num_group_bands, self.feature_width)
        )
        self.weight = nn.Parameter(
            torch.empty(self.num_group_bands, self.feature_width, config.dim)
        )
        self.bias = nn.Parameter(torch.zeros(self.num_group_bands, config.dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = math.sqrt(6.0 / (self.feature_width + self.weight.shape[-1]))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.ones_(self.gamma)
        nn.init.zeros_(self.bias)

    def forward(self, real_imag: torch.Tensor) -> torch.Tensor:
        # real_imag: [B, T, F, C, 2] (already clip-RMS normalized & power-compressed)
        batch, frames = real_imag.shape[0], real_imag.shape[1]
        features = real_imag[:, :, self.freq_indices].reshape(
            batch, frames, self.num_group_bands, self.feature_width
        )
        features = features * self.gamma[None, None].float()

        feat_n = features.permute(2, 0, 1, 3).reshape(
            self.num_group_bands, batch * frames, self.feature_width
        )
        device_type = features.device.type
        no_autocast = (
            torch.amp.autocast(device_type=device_type, enabled=False)
            if device_type == "cuda"
            else contextlib.nullcontext()
        )
        with no_autocast:
            tokens_n = torch.bmm(feat_n.float(), self.weight.float()) + self.bias[
                :, None, :
            ].float()
        tokens = tokens_n.reshape(self.num_group_bands, batch, frames, -1).permute(
            1, 2, 0, 3
        )
        if torch.is_autocast_enabled(tokens.device.type):
            tokens = tokens.to(torch.get_autocast_dtype(tokens.device.type))
        return tokens


class BandSplit(nn.Module):
    """Non-overlapping piecewise-linear 124-band input projection (BS-RoFormer style)."""

    def __init__(self, config: ModelConfig, bands: Sequence[BandSpec]):
        super().__init__()
        self.dim = config.dim
        self.num_bands = len(bands)

        grouped_ids: dict[int, list[int]] = {}
        for band_id, spec in enumerate(bands):
            grouped_ids.setdefault(spec.width, []).append(band_id)

        self.groups = nn.ModuleList(
            BandInputGroup(config, bands, ids, width)
            for width, ids in sorted(grouped_ids.items())
        )

    def forward_real(self, real_imag: torch.Tensor) -> torch.Tensor:
        # real_imag: [B, C, F, T, 2] -> [B, T, F, C, 2]
        real_imag = real_imag.permute(0, 3, 2, 1, 4).float()
        clip_rms_inv = torch.rsqrt(
            real_imag.square().mean(dim=(1, 2, 3, 4), keepdim=True) + 1e-7
        )
        real_imag = real_imag * clip_rms_inv
        bin_pow = real_imag[..., 0].square() + real_imag[..., 1].square()
        real_imag = real_imag * (bin_pow + 1e-8).pow(-0.25)[..., None]
        batch, frames = real_imag.shape[0], real_imag.shape[1]

        first_tokens = self.groups[0](real_imag)
        output = first_tokens.new_zeros(batch, frames, self.num_bands, self.dim)
        output.index_copy_(2, self.groups[0].band_ids, first_tokens)
        for group in self.groups[1:]:
            group_tokens = group(real_imag)
            output.index_copy_(2, group.band_ids, group_tokens.to(dtype=output.dtype))
        return output


class BandMaskGroup(nn.Module):
    """Batched per-band SwiGLU MLP predicting a 2x2 complex stereo mask for equal-width bands."""

    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[BandSpec],
        band_ids: Sequence[int],
        width: int,
    ):
        super().__init__()
        self.audio_channels = config.audio_channels
        self.matrix_channels = self.audio_channels * self.audio_channels
        self.width = width
        feature_width = width * self.matrix_channels * 2
        self.num_group_bands = len(band_ids)

        self.register_buffer(
            "band_ids", torch.tensor(band_ids, dtype=torch.long), persistent=False
        )
        freq_indices = torch.stack(
            [
                torch.arange(bands[band_id].start, bands[band_id].end, dtype=torch.long)
                for band_id in band_ids
            ],
            dim=0,
        )
        self.register_buffer(
            "flat_freq_indices", freq_indices.reshape(-1), persistent=False
        )

        hidden_dim = min(config.dim, 128)
        self.norm1 = nn.RMSNorm(config.dim)
        self.fc1_weight = nn.Parameter(
            torch.empty(self.num_group_bands, config.dim, hidden_dim * 2)
        )
        self.fc1_bias = nn.Parameter(
            torch.zeros(self.num_group_bands, hidden_dim * 2)
        )
        self.output_weight = nn.Parameter(
            torch.empty(self.num_group_bands, hidden_dim, feature_width)
        )
        self.output_bias = nn.Parameter(
            torch.zeros(self.num_group_bands, feature_width)
        )
        nn.init.normal_(self.fc1_weight, std=1.0 / math.sqrt(config.dim))
        nn.init.normal_(self.output_weight, std=0.25 / math.sqrt(hidden_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, frames, _, dim = x.shape
        h_n = (
            self.norm1(x)
            .permute(2, 0, 1, 3)
            .reshape(self.num_group_bands, batch * frames, dim)
        )
        h_proj = torch.bmm(h_n, self.fc1_weight.to(dtype=h_n.dtype))
        h_gate, h_val = (
            h_proj + self.fc1_bias[:, None, :].to(dtype=h_proj.dtype)
        ).chunk(2, dim=-1)
        h_n = F.silu(h_gate) * h_val

        device_type = h_n.device.type
        no_autocast = (
            torch.amp.autocast(device_type=device_type, enabled=False)
            if device_type == "cuda"
            else contextlib.nullcontext()
        )
        with no_autocast:
            raw = (
                torch.bmm(h_n.float(), self.output_weight.float())
                + self.output_bias[:, None, :].float()
            )

        # [B, C_out, C_in, N_group * W, T, 2]
        raw = raw.reshape(
            self.num_group_bands,
            batch,
            frames,
            self.width,
            self.audio_channels,
            self.audio_channels,
            2,
        )
        source = raw.permute(1, 4, 5, 0, 3, 2, 6).reshape(
            batch,
            self.audio_channels,
            self.audio_channels,
            self.num_group_bands * self.width,
            frames,
            2,
        )
        return source, self.flat_freq_indices


class BandMaskHead(nn.Module):
    """Non-overlapping 124-band 2x2 complex stereo mask head."""

    def __init__(self, config: ModelConfig, bands: Sequence[BandSpec]):
        super().__init__()
        self.audio_channels = config.audio_channels
        self.freq_bins = config.n_fft // 2 + 1

        grouped_ids: dict[int, list[int]] = {}
        for band_id, spec in enumerate(bands):
            grouped_ids.setdefault(spec.width, []).append(band_id)

        self.groups = nn.ModuleList(
            BandMaskGroup(config, bands, ids, width)
            for width, ids in sorted(grouped_ids.items())
        )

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

    def forward_real(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames = x.shape[0], x.shape[1]
        mask_ri = x.new_zeros(
            batch,
            self.audio_channels,
            self.audio_channels,
            self.freq_bins,
            frames,
            2,
            dtype=torch.float32,
        )
        for group in self.groups:
            group_x = x.index_select(2, group.band_ids)
            source, flat_indices = group(group_x)
            mask_ri.index_copy_(3, flat_indices, source)
        return mask_ri + self.mask_bias


class StemSeparator(nn.Module):
    """124-Band BandSplit RoPE Transformer Separator (BS-RoFormer) with 2x2 complex
    stereo masking and exact mixture consistency (`other = mix - vocals`).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        bands = build_bands(config.n_fft, config.num_bands)
        self.band_split = BandSplit(config, bands)
        self.encoder = RoFormerEncoder(config)
        self.mask_head = BandMaskHead(config, bands)

    def compile_modules(self, mode: str = "default") -> None:
        self.encoder.compile_layers(mode=mode)

    def forward_masks_real(self, mixture_real_imag: torch.Tensor) -> torch.Tensor:
        tokens = self.band_split.forward_real(mixture_real_imag)
        if tokens.shape[2] != self.config.num_bands:
            raise ValueError(
                f"Expected {self.config.num_bands} band tokens, got {tokens.shape[2]}."
            )
        tokens = self.encoder(tokens)
        return self.mask_head.forward_real(tokens)

    def forward(self, mixture_spec: torch.Tensor) -> torch.Tensor:
        """Returns 2x2 complex stereo mask for vocals: [B, C_out, C_in, F, T]."""
        mixture_spec_c64 = mixture_spec.to(torch.complex64)
        mixture_real_imag = torch.view_as_real(mixture_spec_c64)
        masks_ri = self.forward_masks_real(mixture_real_imag)
        return torch.view_as_complex(masks_ri)

    def estimate_specs(self, mixture_spec: torch.Tensor) -> torch.Tensor:
        mixture_c64 = mixture_spec.to(torch.complex64)
        vocal_mask = self(mixture_c64)  # [B, C_out, C_in, F, T]
        c_max = 3.0
        mask_abs_sq = vocal_mask.real.square() + vocal_mask.imag.square()
        vocal_mask = vocal_mask * (c_max * torch.rsqrt(c_max * c_max + mask_abs_sq))

        vocal_est = (vocal_mask * mixture_c64[:, None]).sum(dim=2)
        other_est = mixture_c64 - vocal_est
        return torch.stack((vocal_est, other_est), dim=1)


class MultiResolutionSTFTLoss(nn.Module):
    """Post-iSTFT multi-resolution complex L1 STFT loss across 5 dyadic scales."""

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
        self._inv_win_norms: list[float] = []
        for index, (_n_fft, _hop, win_length) in enumerate(self.resolutions):
            window = torch.hann_window(win_length)
            self.register_buffer(f"window_{index}", window, persistent=False)
            win_norm = float((0.5 * window.square().sum()).sqrt().clamp_min(1e-8).item())
            self._inv_win_norms.append(1.0 / win_norm)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        pred_flat = prediction.reshape(-1, prediction.shape[-1]).float()
        target_flat = target.reshape(-1, target.shape[-1]).float()
        total = pred_flat.new_tensor(0.0)

        for index, (n_fft, hop_length, win_length) in enumerate(self.resolutions):
            window = getattr(self, f"window_{index}")
            inv_win_norm = self._inv_win_norms[index]
            pred_spec = (
                torch.stft(
                    pred_flat,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    center=True,
                    return_complex=True,
                )
                * inv_win_norm
            )
            with torch.no_grad():
                target_spec = (
                    torch.stft(
                        target_flat,
                        n_fft=n_fft,
                        hop_length=hop_length,
                        win_length=win_length,
                        window=window,
                        center=True,
                        return_complex=True,
                    )
                    * inv_win_norm
                )
            diff = pred_spec - target_spec
            total = total + (diff.real.square() + diff.imag.square() + 1e-12).sqrt().mean()

        return total / len(self.resolutions)


class SeparationLoss(nn.Module):
    """Post-iSTFT waveform L1 + multi-resolution complex L1 STFT loss."""

    def __init__(self, model_config: ModelConfig, loss_config: LossConfig):
        super().__init__()
        self.model_config = model_config
        self.loss_config = loss_config
        self.mrstft = MultiResolutionSTFTLoss()
        self.activity_threshold = 1e-4
        window = torch.hann_window(model_config.win_length)
        self.register_buffer("window", window, persistent=False)

    def compute_from_estimates(
        self,
        estimates: torch.Tensor,
        mixture_spec: torch.Tensor,
        target_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        estimates = estimates.to(torch.complex64)
        mixture_spec = mixture_spec.to(torch.complex64)
        target_audio = target_audio.float()

        pred_audio = make_istft(
            estimates,
            length=target_audio.shape[-1],
            n_fft=self.model_config.n_fft,
            hop_length=self.model_config.hop_length,
            win_length=self.model_config.win_length,
            window=self.window,
        )

        wave_loss = F.l1_loss(pred_audio, target_audio)
        mrstft_loss = self.mrstft(pred_audio, target_audio)

        cfg = self.loss_config
        total = cfg.waveform_weight * wave_loss + cfg.mrstft_weight * mrstft_loss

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
            "mrstft": mrstft_loss.detach(),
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


def pitch_shift_plan(
    semitones: float,
    target_samples: int,
) -> tuple[int, int, int]:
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


class StemDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        sample_rate: int = 44_100,
        segment_samples: int = 352_800,
        virtual_size: int = 50_000,
        remix_probability: float = 0.55,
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
            remix_shift = (
                random.uniform(-2.0, 2.0) if random.random() < pitch_prob else 0.0
            )
            vocal_crop = self._sample_active_vocal(remix_shift)

            if random.random() < 0.15:
                harmony = self._sample_active_vocal(remix_shift)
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

            orig_f, new_f, needed_samples = pitch_shift_plan(
                remix_shift, self.segment_samples
            )
            needed_sec = needed_samples / self.sample_rate
            o_track = self._choose_track()
            o_infos = o_track["other"]

            if (
                len(o_infos) > 1
                and len(self.multistem_other_tracks) > 1
                and random.random() < 0.6
            ):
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
            start = random.uniform(0.0, max(0.0, common_duration - needed_sec))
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
    def _augment(targets: torch.Tensor) -> torch.Tensor:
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
            pan = random.uniform(-0.12, 0.12)
            left_gain = math.sqrt(1.0 - pan)
            right_gain = math.sqrt(1.0 + pan)
            targets[stem_index, 0] = (mid + side) * left_gain
            targets[stem_index, 1] = (mid - side) * right_gain

        if random.random() < 0.5:
            targets = targets.flip(dims=(1,))
        if random.random() < 0.05:
            targets = targets.mean(dim=1, keepdim=True).expand_as(targets).clone()

        vocal = targets[0]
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
        targets[0] = vocal

        vocal_rms = targets[0].square().mean().sqrt()
        if random.random() < 0.025 and vocal_rms > 2e-3:
            targets[1] = torch.zeros_like(targets[1])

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
                targets = self._augment(self._sample_targets())
                if random.random() < 0.12:
                    targets_2 = self._augment(self._sample_targets())
                    alpha = random.uniform(0.35, 0.65)
                    targets = alpha * targets + (1.0 - alpha) * targets_2
                    peak = targets.sum(dim=0).abs().amax()
                    if peak > 1.0:
                        targets = targets * (0.98 / peak)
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
    def __init__(self, model: nn.Module, decay: float = 0.9996):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1).")
        self.model = model
        self.decay = decay
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {}
        shadow_list: list[torch.Tensor] = []
        param_list: list[torch.Tensor] = []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                s = parameter.detach().float().clone()
                self.shadow[name] = s
                shadow_list.append(s)
                param_list.append(parameter)
        self._shadow_tensors = tuple(shadow_list)
        self._param_tensors = tuple(param_list)
        self._all_fp32 = all(p.dtype == torch.float32 for p in self._param_tensors)
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self) -> None:
        self.updates += 1
        warm_decay = (1.0 + self.updates) / (10.0 + self.updates)
        decay = min(self.decay, warm_decay)
        if not self._shadow_tensors:
            return
        if self._all_fp32:
            torch._foreach_lerp_(
                self._shadow_tensors, self._param_tensors, 1.0 - decay
            )
        else:
            param_fp32 = tuple(p.detach().float() for p in self._param_tensors)
            torch._foreach_lerp_(self._shadow_tensors, param_fp32, 1.0 - decay)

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

    @torch.no_grad()
    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        updates: int = 0,
    ) -> None:
        incoming = clean_state_dict(state_dict)
        if set(incoming.keys()) != set(self.shadow.keys()):
            raise RuntimeError(
                f"EMA state keys mismatch: got {len(incoming)}, expected {len(self.shadow)}."
            )
        for name, target in self.shadow.items():
            value = incoming[name]
            if value.shape != target.shape:
                raise RuntimeError(
                    f"EMA tensor {name!r} shape mismatch: got {tuple(value.shape)}, "
                    f"expected {tuple(target.shape)}."
                )
            target.copy_(value.to(device=target.device, dtype=target.dtype))
        self.updates = max(0, int(updates))


NO_DECAY_KEYWORDS = ("bias", "norm", "gamma")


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
) -> torch.optim.Optimizer:
    from prodigyopt import Prodigy

    param_groups = split_decay_parameters(model, weight_decay)
    return Prodigy(
        param_groups,
        lr=1.0,
        betas=(0.9, 0.98),
        weight_decay=weight_decay,
        slice_p=slice_p,
    )


def cosine_lr_multiplier(step: int, max_steps: int, min_mult: float = 0.01) -> float:
    if max_steps <= 0:
        return 1.0
    progress = min(max(step / float(max_steps), 0.0), 1.0)
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * progress))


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
        phase = torch.linspace(0.0, math.pi / 2.0, in_len, device=device, dtype=dtype)
        window[:in_len] *= torch.sin(phase).square()
    if fade_out and out_len > 0:
        phase = torch.linspace(0.0, math.pi / 2.0, out_len, device=device, dtype=dtype)
        window[-out_len:] *= torch.sin(phase).square().flip(0)
    return window


def chunk_starts(total_length: int, chunk_size: int, overlap: int) -> list[int]:
    if total_length <= chunk_size:
        return [0]
    max_step = chunk_size - overlap
    if max_step <= 0:
        raise ValueError("Overlap must be smaller than chunk size.")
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
    precision: str = "bf16",
    show_progress: bool = False,
    infer_batch_size: int = 1,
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
    active_mask = mixture.abs().amax(dim=0) > 1e-5
    if active_mask.any():
        active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        guard = model.config.win_length
        trim_start = max(0, int(active_indices[0].item()) - guard)
        trim_end = min(orig_length, int(active_indices[-1].item()) + 1 + guard)
    else:
        trim_start = 0
        trim_end = orig_length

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

    infer_batch_size = max(1, int(infer_batch_size))
    full_indices: list[int] = []
    padded_indices: list[int] = []
    for idx, start in enumerate(starts):
        if min(chunk_size, total_length - start) == chunk_size:
            full_indices.append(idx)
        else:
            padded_indices.append(idx)

    batches: list[list[int]] = [
        full_indices[i : i + infer_batch_size]
        for i in range(0, len(full_indices), infer_batch_size)
    ]
    for idx in padded_indices:
        batches.append([idx])

    progress_bar = (
        tqdm(total=len(starts), desc="Separating", leave=False)
        if show_progress
        else None
    )

    for batch_chunk_ids in batches:
        chunks: list[torch.Tensor] = []
        usables: list[int] = []
        for chunk_idx in batch_chunk_ids:
            start = starts[chunk_idx]
            usable = min(chunk_size, total_length - start)
            usables.append(usable)
            chunk = active_mix[:, start : start + usable]
            if usable < chunk_size:
                pad = chunk_size - usable
                if usable > 1:
                    reflect = min(pad, usable - 1)
                    chunk = F.pad(
                        chunk.unsqueeze(0), (0, reflect), mode="reflect"
                    ).squeeze(0)
                    if reflect < pad:
                        chunk = F.pad(chunk, (0, pad - reflect))
                else:
                    chunk = F.pad(chunk, (0, pad))
            chunks.append(chunk)

        batch_audio = torch.stack(chunks, dim=0)
        spec = make_stft(
            batch_audio,
            n_fft=model.config.n_fft,
            hop_length=model.config.hop_length,
            win_length=model.config.win_length,
            window=stft_window,
        )
        with autocast_context(device, precision):
            estimated_specs = model.estimate_specs(spec)

        estimated_batch = make_istft(
            estimated_specs,
            length=chunk_size,
            n_fft=model.config.n_fft,
            hop_length=model.config.hop_length,
            win_length=model.config.win_length,
            window=stft_window,
        )

        for local_i, chunk_idx in enumerate(batch_chunk_ids):
            start = starts[chunk_idx]
            usable = usables[local_i]
            estimated = estimated_batch[local_i]
            is_first = chunk_idx == 0
            is_last = chunk_idx == len(starts) - 1
            fade_in_len = (
                (starts[chunk_idx - 1] + chunk_size) - start if not is_first else overlap
            )
            fade_out_len = (
                (start + usable) - starts[chunk_idx + 1] if not is_last else overlap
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

        if progress_bar is not None:
            progress_bar.update(len(batch_chunk_ids))

    if progress_bar is not None:
        progress_bar.close()

    active_output = active_output / weight_sum.clamp_min(1e-8)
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
        if trim_start > 0:
            output[1, :, :trim_start] = mixture[:, :trim_start]
        if trim_end < orig_length:
            output[1, :, trim_end:] = mixture[:, trim_end:]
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
        10.0 * torch.log10((signal_power + 1e-12) / (error_power + 1e-12))
    )
    return score if math.isfinite(score) else None


@torch.inference_mode()
def validate(
    model: StemSeparator,
    test_dir: str,
    device: torch.device,
    chunk_size: int,
    overlap: int,
    precision: str,
    infer_batch_size: int = 1,
) -> tuple[list[float], float | None]:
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
        return [0.0 for _ in STEMS], None

    per_stem_track_scores: list[list[float]] = [[] for _ in STEMS]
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
                infer_batch_size=infer_batch_size,
            )
            scores = [
                calculate_track_sdr(
                    pred,
                    target,
                    accumulation_samples=chunk_size,
                )
                for pred, target in zip(predictions, targets)
            ]
            for index, score in enumerate(scores):
                if score is not None:
                    per_stem_track_scores[index].append(score)
            valid_tracks += 1
            progress.set_postfix_str(
                " | ".join(
                    f"{stem}: {score:.3f}" if score is not None else f"{stem}: inactive"
                    for stem, score in zip(STEMS, scores)
                )
            )
            del predictions, mixture, targets
        except Exception as error:
            print(f"\nSkipping {track_dir}: {error}")

    if valid_tracks == 0 or not any(per_stem_track_scores):
        return [0.0 for _ in STEMS], None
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
    return means, combined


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
        model_state = checkpoint_data["model_state_dict"]
        model.load_state_dict(clean_state_dict(model_state), strict=True)
        print(f"Loaded model weights from {checkpoint_path}.")

    ema = EMA(model, decay=args.ema_decay)

    if checkpoint_data is not None:
        if "ema_state_dict" in checkpoint_data:
            ema.load_state_dict(
                checkpoint_data["ema_state_dict"],
                updates=int(checkpoint_data.get("ema_updates", 0)),
            )
            print(f"Loaded EMA state at update {ema.updates}.")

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
            if len(optimizer.param_groups) >= 2:
                optimizer.param_groups[0]["weight_decay"] = args.weight_decay
                optimizer.param_groups[1]["weight_decay"] = 0.0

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
        print(
            f"{optimizer_status} {optimizer.__class__.__name__} at step {step} "
            f"(weight_decay={args.weight_decay:.2e}, grad_accum={args.grad_accumulation})."
        )

    if args.compile:
        model.compile_modules(mode="default")
        print(
            f"Compiled {len(model.encoder.time_layers) + len(model.encoder.freq_layers)} "
            "RoPE axial blocks."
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

        if args.max_steps > 0 and args.cosine_anneal:
            lr_mult = cosine_lr_multiplier(step, args.max_steps, min_mult=0.01)
            for group in optimizer.param_groups:
                group["lr"] = lr_mult

        model.train()
        accumulated_loss_tensor = torch.zeros((), device=device)
        latest_metrics: dict[str, torch.Tensor] = {}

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
                estimates = model.estimate_specs(mixture_spec)
            loss, latest_metrics = loss_module.compute_from_estimates(
                estimates,
                mixture_spec,
                target_audio,
            )
            scaled_loss = loss / args.grad_accumulation
            scaler.scale(scaled_loss).backward()
            accumulated_loss_tensor.add_(loss.detach())
            del estimates, loss, scaled_loss

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip, error_if_nonfinite=False
        )

        accumulated_loss_tensor.div_(args.grad_accumulation)
        if latest_metrics:
            stats_cpu = (
                torch.stack(
                    (
                        accumulated_loss_tensor.float(),
                        grad_norm.float(),
                        latest_metrics["wave"].float(),
                        latest_metrics["mrstft"].float(),
                        latest_metrics["vocal_level_db"].float(),
                        latest_metrics["vocal_mask_mag"].float(),
                    )
                )
                .cpu()
                .tolist()
            )
            accumulated_loss = stats_cpu[0]
            grad_norm_val = stats_cpu[1]
        else:
            stats_cpu = (
                torch.stack(
                    (accumulated_loss_tensor.float(), grad_norm.float())
                )
                .cpu()
                .tolist()
            )
            accumulated_loss, grad_norm_val = stats_cpu[0], stats_cpu[1]

        if not (math.isfinite(accumulated_loss) and math.isfinite(grad_norm_val)):
            print(
                f"Non-finite loss/grad at step {step} "
                f"(loss={accumulated_loss}, grad={grad_norm_val}); skipping step."
            )
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        ema.update()

        step += 1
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
            f"| lr {current_lr:.2e} | grad {grad_norm_val:.2f} "
            f"| best {best_sdr:.4f}",
            refresh=False,
        )
        if latest_metrics:
            wave, mrstft, vocal_db, mask_mag = stats_cpu[2:]
            progress.set_postfix(
                wave=f"{wave:.3f}",
                mr=f"{mrstft:.3f}",
                vdb=f"{vocal_db:+.1f}",
                vmask=f"{mask_mag:.3f}",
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
                stem_scores, combined_sdr = validate(
                    model,
                    args.test_dir,
                    device,
                    chunk_size=args.segment_samples,
                    overlap=args.inference_overlap,
                    precision=args.precision,
                    infer_batch_size=args.infer_batch_size,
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
                print(
                    f"\nValidation step {step} "
                    f"(EMA, mean full-track SDR): "
                    f"{score_text}, combined: {combined_sdr:.4f} dB"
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
        num_bands=args.num_bands,
        dim=args.model_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        ffn_mult=args.ffn_mult,
        dropout=args.dropout,
        drop_path=args.drop_path,
        use_checkpoint=args.ckpt,
    )


def inspect_checkpoint_config(checkpoint_path: str) -> ModelConfig:
    checkpoint_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    try:
        saved_stems = tuple(checkpoint_data.get("stems", ()))
        if saved_stems != STEMS:
            raise ValueError(
                f"Checkpoint stems {saved_stems} do not match this script's STEMS {STEMS}."
            )
        config_data = checkpoint_data.get("model_config")
        if not isinstance(config_data, dict):
            raise ValueError(f"Checkpoint {checkpoint_path!r} is missing 'model_config'.")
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
            raise ValueError(
                f"Checkpoint {checkpoint_path!r} is missing 'ema_state_dict' and 'model_state_dict'."
            )
        model.load_state_dict(clean_state_dict(state), strict=True)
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
        description="124-Band BandSplit RoPE Transformer (BS-RoFormer) MVSEP Separator"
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
    parser.add_argument("--n_fft", type=int, default=2048)
    parser.add_argument("--hop_length", type=int, default=441)
    parser.add_argument("--win_length", type=int, default=2048)
    parser.add_argument("--num_bands", type=int, default=124)
    parser.add_argument("--segment_seconds", type=float, default=8)
    parser.add_argument(
        "--inference_overlap_seconds",
        type=float,
        default=None,
        help="Inference/validation overlap in seconds (default: 0.50 * --segment_seconds).",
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
    parser.add_argument("--drop_path", type=float, default=0.02)
    parser.add_argument("--ckpt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--triton",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use fused Triton CUDA kernel for QK-RMSNorm+RoPE when Triton is installed.",
    )
    parser.add_argument(
        "--infer_batch_size",
        type=int,
        default=1,
        help="Number of full chunks to batch together during inference/validation.",
    )

    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Total optimizer steps (0 = infinite/open-ended).",
    )
    parser.add_argument(
        "--cosine_anneal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cosine-anneal Prodigy LR multiplier down to 0.01 when --max_steps > 0.",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accumulation", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--dataset_size", type=int, default=50_000)
    parser.add_argument("--remix_probability", type=float, default=0.55)
    parser.add_argument("--checkpoint_steps", type=int, default=8_000)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--slice_p", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--ema_decay", type=float, default=0.9996)
    parser.add_argument(
        "--precision", choices=("bf16", "fp16", "fp32"), default="bf16"
    )
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def validate_runtime_args(args: argparse.Namespace) -> None:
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
        "num_bands",
        "infer_batch_size",
    )
    for field in positive_integer_fields:
        if getattr(args, field) <= 0:
            raise ValueError(f"--{field} must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num_workers cannot be negative.")
    if args.max_steps < 0:
        raise ValueError("--max_steps cannot be negative.")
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
        args.inference_overlap_seconds = 0.50 * args.segment_seconds
    if args.inference_overlap_seconds < 0.0:
        raise ValueError("--inference_overlap_seconds cannot be negative.")
    if args.dataset_size < args.batch_size:
        raise ValueError("--dataset_size must be at least --batch_size.")


def main() -> None:
    global _USE_TRITON_KERNELS
    args = build_parser().parse_args()
    validate_runtime_args(args)
    os.makedirs("ckpts", exist_ok=True)
    os.makedirs("best_ckpts", exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _USE_TRITON_KERNELS = bool(args.triton and _HAS_TRITON and device.type == "cuda")
    if _USE_TRITON_KERNELS:
        print("Fused Triton CUDA kernel enabled (QK-RMSNorm+RoPE).")
    elif args.triton and device.type == "cuda" and not _HAS_TRITON:
        print("Triton not installed; using optimized PyTorch kernels.")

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

    resume_step = peek_checkpoint_step(checkpoint_path) if args.train else 0
    effective_seed = (args.seed + resume_step * 100_003) % (2**31 - 1)
    seed_everything(effective_seed)

    if args.infer and checkpoint_path:
        config = inspect_checkpoint_config(checkpoint_path)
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
    split_count = sum(
        parameter.numel() for parameter in model.band_split.parameters()
    )
    print(
        f"{config.num_bands}-band BandSplit RoPE Transformer "
        f"({config.depth}x axial @ dim={config.dim}) parameters: "
        f"{parameter_count / 1e6:.2f}M (split: {split_count / 1e6:.2f}M, "
        f"encoder: {encoder_count / 1e6:.2f}M, mask head: {mask_count / 1e6:.2f}M)"
    )

    if args.train:
        if checkpoint_path:
            print(
                f"Checkpoint selected: {checkpoint_path} "
                f"(RNG seed offset by step {resume_step})"
            )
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
            worker_init_fn=seed_worker,
            generator=generator,
            drop_last=True,
        )
        optimizer = build_optimizer(
            model,
            weight_decay=args.weight_decay,
            slice_p=args.slice_p,
        )
        loss_module = SeparationLoss(config, LossConfig())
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
        model.compile_modules(mode="default")
    mixture = read_input_audio(args.input_file, config.sample_rate)
    predictions = separate_tensor(
        model,
        mixture,
        chunk_size=args.segment_samples,
        overlap=args.inference_overlap,
        device=device,
        precision=args.precision,
        show_progress=True,
        infer_batch_size=args.infer_batch_size,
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