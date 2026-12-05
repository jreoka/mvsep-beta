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

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_USE_TRITON_KERNELS = _HAS_TRITON

STEMS = ("vocals", "other")
AUDIO_EXTENSIONS = (".wav", ".flac")
VALIDATION_METRIC = "mean_full_track_sdr_v1"
CHECKPOINT_FORMAT_VERSION = 9
RUNTIME_CONFIG_FIELDS = frozenset({"use_checkpoint", "dropout", "drop_path"})
WIDTH_BUCKET_BOUNDS = (4, 6, 8, 12, 16, 24, 36, 56, 96)


# ---------------------------------------------------------------------------
# Fused Triton kernels (CUDA, zero-graph-break torch.compile custom ops)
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

        # --- Q backward (zero-atomic partial weight grad) ---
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

        # --- K backward (zero-atomic partial weight grad) ---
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

        # --- V backward (direct transpose copy) ---
        dv_base = dq_base + 2 * D
        dv1 = tl.load(dv_out_ptr + out_off + d_idx[None, :], mask=mask_2d, other=0.0)
        dv2 = tl.load(
            dv_out_ptr + out_off + HALF + d_idx[None, :], mask=mask_2d, other=0.0
        )
        tl.store(dv_base + d_idx[None, :], dv1, mask=mask_2d)
        tl.store(dv_base + HALF + d_idx[None, :], dv2, mask=mask_2d)

    @triton.jit
    def _bhsd_sigmoid_gate_fwd_kernel(
        attn_ptr,
        gate_ptr,
        out_ptr,
        stride_a_b,
        stride_a_h,
        stride_a_s,
        stride_g_b,
        stride_g_s,
        stride_o_b,
        stride_o_s,
        N_TOKENS,
        S,
        HEAD_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)

        t_idx = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_idx < N_TOKENS
        b_idx = (t_idx // S).to(tl.int64)
        s_idx = (t_idx % S).to(tl.int64)

        d_idx = tl.arange(0, BLOCK_D)
        d_mask = d_idx < HEAD_DIM
        mask_2d = t_mask[:, None] & d_mask[None, :]

        a_off = (
            b_idx[:, None] * stride_a_b
            + pid_h.to(tl.int64) * stride_a_h
            + s_idx[:, None] * stride_a_s
            + d_idx[None, :]
        )
        h_off = pid_h * HEAD_DIM + d_idx[None, :]
        g_off = b_idx[:, None] * stride_g_b + s_idx[:, None] * stride_g_s + h_off
        o_off = b_idx[:, None] * stride_o_b + s_idx[:, None] * stride_o_s + h_off

        a = tl.load(attn_ptr + a_off, mask=mask_2d, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + g_off, mask=mask_2d, other=0.0).to(tl.float32)
        tl.store(out_ptr + o_off, a * tl.sigmoid(g), mask=mask_2d)

    @triton.jit
    def _bhsd_sigmoid_gate_bwd_kernel(
        dout_ptr,
        attn_ptr,
        gate_ptr,
        dattn_ptr,
        dgate_ptr,
        stride_o_b,
        stride_o_s,
        stride_a_b,
        stride_a_h,
        stride_a_s,
        stride_g_b,
        stride_g_s,
        stride_dg_b,
        stride_dg_s,
        N_TOKENS,
        S,
        HEAD_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)

        t_idx = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_idx < N_TOKENS
        b_idx = (t_idx // S).to(tl.int64)
        s_idx = (t_idx % S).to(tl.int64)

        d_idx = tl.arange(0, BLOCK_D)
        d_mask = d_idx < HEAD_DIM
        mask_2d = t_mask[:, None] & d_mask[None, :]

        a_off = (
            b_idx[:, None] * stride_a_b
            + pid_h.to(tl.int64) * stride_a_h
            + s_idx[:, None] * stride_a_s
            + d_idx[None, :]
        )
        h_off = pid_h * HEAD_DIM + d_idx[None, :]
        o_off = b_idx[:, None] * stride_o_b + s_idx[:, None] * stride_o_s + h_off
        g_off = b_idx[:, None] * stride_g_b + s_idx[:, None] * stride_g_s + h_off
        dg_off = b_idx[:, None] * stride_dg_b + s_idx[:, None] * stride_dg_s + h_off

        dout = tl.load(dout_ptr + o_off, mask=mask_2d, other=0.0).to(tl.float32)
        a = tl.load(attn_ptr + a_off, mask=mask_2d, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + g_off, mask=mask_2d, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        tl.store(dattn_ptr + a_off, dout * sig, mask=mask_2d)
        tl.store(dgate_ptr + dg_off, dout * a * sig * (1.0 - sig), mask=mask_2d)

    @triton.jit
    def _dwconv_swiglu_fwd_kernel(
        gv_ptr,
        w_ptr,
        b_ptr,
        km_ptr,
        out_ptr,
        stride_gv_b,
        stride_gv_s,
        stride_w_c,
        stride_w_k,
        stride_km_b,
        stride_km_s,
        stride_o_b,
        stride_o_s,
        S,
        H,
        K: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass sliding-register-window channels-last depthwise Conv1d + SwiGLU.
        Reads every element of `gv` exactly once (zero K-fold redundant loads).
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)

        c_idx = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_idx < H
        c_i64 = c_idx.to(tl.int64)

        gv_batch = gv_ptr + pid_b * stride_gv_b
        out_batch = out_ptr + pid_b * stride_o_b
        km_batch = km_ptr + pid_b * stride_km_b
        gv_s_stride = tl.full((), stride_gv_s, tl.int64)
        o_s_stride = tl.full((), stride_o_s, tl.int64)
        km_s_stride = tl.full((), stride_km_s, tl.int64)

        bias = tl.load(b_ptr + c_idx, mask=c_mask, other=0.0).to(tl.float32)

        if K == 3:
            w0 = tl.load(w_ptr + c_i64 * stride_w_c + 0 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + c_i64 * stride_w_c + 1 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + c_i64 * stride_w_c + 2 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)

            g_prev = tl.zeros((BLOCK_C,), dtype=tl.float32)
            g_curr = tl.load(gv_batch + c_idx, mask=(0 < S) & c_mask, other=0.0).to(tl.float32)
            if HAS_MASK:
                m0 = tl.load(km_batch, mask=(0 < S), other=0.0).to(tl.float32)
                g_curr = g_curr * m0

            for s in range(0, S):
                s_next = s + 1
                next_ok = s_next < S
                g_next = tl.load(
                    gv_batch + s_next * gv_s_stride + c_idx,
                    mask=next_ok & c_mask,
                    other=0.0,
                ).to(tl.float32)
                if HAS_MASK:
                    m_next = tl.load(km_batch + s_next * km_s_stride, mask=next_ok, other=0.0).to(tl.float32)
                    g_next = g_next * m_next

                c_out = g_prev * w0 + g_curr * w1 + g_next * w2 + bias
                v_val = tl.load(
                    gv_batch + s * gv_s_stride + H + c_idx, mask=c_mask, other=0.0
                ).to(tl.float32)
                tl.store(
                    out_batch + s * o_s_stride + c_idx,
                    c_out * tl.sigmoid(c_out) * v_val,
                    mask=c_mask,
                )
                g_prev = g_curr
                g_curr = g_next
        else:
            w0 = tl.load(w_ptr + c_i64 * stride_w_c + 0 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + c_i64 * stride_w_c + 1 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + c_i64 * stride_w_c + 2 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w3 = tl.load(w_ptr + c_i64 * stride_w_c + 3 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w4 = tl.load(w_ptr + c_i64 * stride_w_c + 4 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)

            g_m2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            g_m1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            g_0 = tl.load(gv_batch + c_idx, mask=(0 < S) & c_mask, other=0.0).to(tl.float32)
            g_p1 = tl.load(
                gv_batch + gv_s_stride + c_idx, mask=(1 < S) & c_mask, other=0.0
            ).to(tl.float32)
            if HAS_MASK:
                m0 = tl.load(km_batch, mask=(0 < S), other=0.0).to(tl.float32)
                m1 = tl.load(km_batch + km_s_stride, mask=(1 < S), other=0.0).to(tl.float32)
                g_0 = g_0 * m0
                g_p1 = g_p1 * m1

            for s in range(0, S):
                s_p2 = s + 2
                p2_ok = s_p2 < S
                g_p2 = tl.load(
                    gv_batch + s_p2 * gv_s_stride + c_idx,
                    mask=p2_ok & c_mask,
                    other=0.0,
                ).to(tl.float32)
                if HAS_MASK:
                    m_p2 = tl.load(km_batch + s_p2 * km_s_stride, mask=p2_ok, other=0.0).to(tl.float32)
                    g_p2 = g_p2 * m_p2

                c_out = g_m2 * w0 + g_m1 * w1 + g_0 * w2 + g_p1 * w3 + g_p2 * w4 + bias
                v_val = tl.load(
                    gv_batch + s * gv_s_stride + H + c_idx, mask=c_mask, other=0.0
                ).to(tl.float32)
                tl.store(
                    out_batch + s * o_s_stride + c_idx,
                    c_out * tl.sigmoid(c_out) * v_val,
                    mask=c_mask,
                )
                g_m2 = g_m1
                g_m1 = g_0
                g_0 = g_p1
                g_p1 = g_p2

    @triton.jit
    def _dwconv_swiglu_bwd_kernel(
        dout_ptr,
        gv_ptr,
        w_ptr,
        b_ptr,
        km_ptr,
        dgv_ptr,
        dw_ptr,
        db_ptr,
        stride_o_b,
        stride_o_s,
        stride_gv_b,
        stride_gv_s,
        stride_w_c,
        stride_w_k,
        stride_dw_c,
        stride_dw_k,
        stride_km_b,
        stride_km_s,
        S,
        H,
        K: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass sliding-register-window backward for channels-last depthwise Conv1d + SwiGLU.
        Zero intermediate `dc_buf` allocation, 1x read/write per element, and 1 atomic per (b, c_block).
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)

        c_idx = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_idx < H
        c_i64 = c_idx.to(tl.int64)

        gv_batch = gv_ptr + pid_b * stride_gv_b
        dgv_batch = dgv_ptr + pid_b * stride_gv_b
        dout_batch = dout_ptr + pid_b * stride_o_b
        km_batch = km_ptr + pid_b * stride_km_b
        gv_s_stride = tl.full((), stride_gv_s, tl.int64)
        o_s_stride = tl.full((), stride_o_s, tl.int64)
        km_s_stride = tl.full((), stride_km_s, tl.int64)

        bias = tl.load(b_ptr + c_idx, mask=c_mask, other=0.0).to(tl.float32)
        acc_db = tl.zeros((BLOCK_C,), dtype=tl.float32)

        if K == 3:
            w0 = tl.load(w_ptr + c_i64 * stride_w_c + 0 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + c_i64 * stride_w_c + 1 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + c_i64 * stride_w_c + 2 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            acc_dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            acc_dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            acc_dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

            g_prev = tl.zeros((BLOCK_C,), dtype=tl.float32)
            g_curr = tl.load(gv_batch + c_idx, mask=(0 < S) & c_mask, other=0.0).to(tl.float32)
            m_curr = tl.load(km_batch, mask=(0 < S), other=0.0).to(tl.float32) if HAS_MASK else 1.0
            if HAS_MASK:
                g_curr = g_curr * m_curr

            dc_prev = tl.zeros((BLOCK_C,), dtype=tl.float32)
            dc_curr = tl.zeros((BLOCK_C,), dtype=tl.float32)
            m_prev_out = 0.0

            for s in range(0, S):
                s_next = s + 1
                next_ok = s_next < S
                g_next = tl.load(
                    gv_batch + s_next * gv_s_stride + c_idx,
                    mask=next_ok & c_mask,
                    other=0.0,
                ).to(tl.float32)
                m_next = (
                    tl.load(km_batch + s_next * km_s_stride, mask=next_ok, other=0.0).to(tl.float32)
                    if HAS_MASK
                    else 1.0
                )
                if HAS_MASK:
                    g_next = g_next * m_next

                c_out = g_prev * w0 + g_curr * w1 + g_next * w2 + bias
                sig = tl.sigmoid(c_out)
                silu_c = c_out * sig

                v_val = tl.load(
                    gv_batch + s * gv_s_stride + H + c_idx, mask=c_mask, other=0.0
                ).to(tl.float32)
                dout = tl.load(
                    dout_batch + s * o_s_stride + c_idx, mask=c_mask, other=0.0
                ).to(tl.float32)

                tl.store(
                    dgv_batch + s * gv_s_stride + H + c_idx,
                    dout * silu_c,
                    mask=c_mask,
                )
                dc_next = dout * v_val * sig * (1.0 + c_out * (1.0 - sig))
                acc_db += dc_next
                acc_dw0 += dc_next * g_prev
                acc_dw1 += dc_next * g_curr
                acc_dw2 += dc_next * g_next

                if s >= 1:
                    dg = dc_prev * w2 + dc_curr * w1 + dc_next * w0
                    if HAS_MASK:
                        dg = dg * m_prev_out
                    tl.store(
                        dgv_batch + (s - 1) * gv_s_stride + c_idx,
                        dg,
                        mask=c_mask,
                    )

                g_prev = g_curr
                g_curr = g_next
                dc_prev = dc_curr
                dc_curr = dc_next
                if HAS_MASK:
                    m_prev_out = m_curr
                    m_curr = m_next

            if S >= 1:
                dg_last = dc_prev * w2 + dc_curr * w1
                if HAS_MASK:
                    dg_last = dg_last * m_prev_out
                tl.store(
                    dgv_batch + (S - 1) * gv_s_stride + c_idx,
                    dg_last,
                    mask=c_mask,
                )

            tl.atomic_add(db_ptr + c_idx, acc_db, mask=c_mask)
            tl.atomic_add(dw_ptr + c_i64 * stride_dw_c + 0 * stride_dw_k, acc_dw0, mask=c_mask)
            tl.atomic_add(dw_ptr + c_i64 * stride_dw_c + 1 * stride_dw_k, acc_dw1, mask=c_mask)
            tl.atomic_add(dw_ptr + c_i64 * stride_dw_c + 2 * stride_dw_k, acc_dw2, mask=c_mask)
        else:
            w0 = tl.load(w_ptr + c_i64 * stride_w_c + 0 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + c_i64 * stride_w_c + 1 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + c_i64 * stride_w_c + 2 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w3 = tl.load(w_ptr + c_i64 * stride_w_c + 3 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            w4 = tl.load(w_ptr + c_i64 * stride_w_c + 4 * stride_w_k, mask=c_mask, other=0.0).to(tl.float32)
            acc_dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            acc_dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            acc_dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            acc_dw3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            acc_dw4 = tl.zeros((BLOCK_C,), dtype=tl.float32)

            g_m2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            g_m1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            g_0 = tl.load(gv_batch + c_idx, mask=(0 < S) & c_mask, other=0.0).to(tl.float32)
            g_p1 = tl.load(
                gv_batch + gv_s_stride + c_idx, mask=(1 < S) & c_mask, other=0.0
            ).to(tl.float32)
            m_0 = tl.load(km_batch, mask=(0 < S), other=0.0).to(tl.float32) if HAS_MASK else 1.0
            m_p1 = (
                tl.load(km_batch + km_s_stride, mask=(1 < S), other=0.0).to(tl.float32)
                if HAS_MASK
                else 1.0
            )
            if HAS_MASK:
                g_0 = g_0 * m_0
                g_p1 = g_p1 * m_p1

            dc_m2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            dc_m1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            dc_0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            dc_p1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
            m_out_m2 = 0.0
            m_out_m1 = 0.0

            for s in range(0, S):
                s_p2 = s + 2
                p2_ok = s_p2 < S
                g_p2 = tl.load(
                    gv_batch + s_p2 * gv_s_stride + c_idx,
                    mask=p2_ok & c_mask,
                    other=0.0,
                ).to(tl.float32)
                m_p2 = (
                    tl.load(km_batch + s_p2 * km_s_stride, mask=p2_ok, other=0.0).to(tl.float32)
                    if HAS_MASK
                    else 1.0
                )
                if HAS_MASK:
                    g_p2 = g_p2 * m_p2

                c_out = g_m2 * w0 + g_m1 * w1 + g_0 * w2 + g_p1 * w3 + g_p2 * w4 + bias
                sig = tl.sigmoid(c_out)
                silu_c = c_out * sig

                v_val = tl.load(
                    gv_batch + s * gv_s_stride + H + c_idx, mask=c_mask, other=0.0
                ).to(tl.float32)
                dout = tl.load(
                    dout_batch + s * o_s_stride + c_idx, mask=c_mask, other=0.0
                ).to(tl.float32)

                tl.store(
                    dgv_batch + s * gv_s_stride + H + c_idx,
                    dout * silu_c,
                    mask=c_mask,
                )
                dc_p2 = dout * v_val * sig * (1.0 + c_out * (1.0 - sig))
                acc_db += dc_p2
                acc_dw0 += dc_p2 * g_m2
                acc_dw1 += dc_p2 * g_m1
                acc_dw2 += dc_p2 * g_0
                acc_dw3 += dc_p2 * g_p1
                acc_dw4 += dc_p2 * g_p2

                if s >= 2:
                    dg = dc_m2 * w4 + dc_m1 * w3 + dc_0 * w2 + dc_p1 * w1 + dc_p2 * w0
                    if HAS_MASK:
                        dg = dg * m_out_m2
                    tl.store(
                        dgv_batch + (s - 2) * gv_s_stride + c_idx,
                        dg,
                        mask=c_mask,
                    )

                g_m2 = g_m1
                g_m1 = g_0
                g_0 = g_p1
                g_p1 = g_p2
                dc_m2 = dc_m1
                dc_m1 = dc_0
                dc_0 = dc_p1
                dc_p1 = dc_p2
                if HAS_MASK:
                    m_out_m2 = m_out_m1
                    m_out_m1 = m_0
                    m_0 = m_p1
                    m_p1 = m_p2

            if S >= 2:
                dg_m2 = dc_m2 * w4 + dc_m1 * w3 + dc_0 * w2 + dc_p1 * w1
                if HAS_MASK:
                    dg_m2 = dg_m2 * m_out_m2
                tl.store(
                    dgv_batch + (S - 2) * gv_s_stride + c_idx,
                    dg_m2,
                    mask=c_mask,
                )
            if S >= 1:
                dg_m1 = dc_m1 * w4 + dc_0 * w3 + dc_p1 * w2
                if HAS_MASK:
                    dg_m1 = dg_m1 * m_out_m1
                tl.store(
                    dgv_batch + (S - 1) * gv_s_stride + c_idx,
                    dg_m1,
                    mask=c_mask,
                )

            tl.atomic_add(db_ptr + c_idx, acc_db, mask=c_mask)
            tl.atomic_add(dw_ptr + c_i64 * stride_dw_c + 0 * stride_dw_k, acc_dw0, mask=c_mask)
            tl.atomic_add(dw_ptr + c_i64 * stride_dw_c + 1 * stride_dw_k, acc_dw1, mask=c_mask)
            tl.atomic_add(dw_ptr + c_i64 * stride_dw_c + 2 * stride_dw_k, acc_dw2, mask=c_mask)
            tl.atomic_add(dw_ptr + c_i64 * stride_dw_c + 3 * stride_dw_k, acc_dw3, mask=c_mask)
            tl.atomic_add(dw_ptr + c_i64 * stride_dw_c + 4 * stride_dw_k, acc_dw4, mask=c_mask)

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

    @torch.library.custom_op("mvsep::triton_bhsd_sigmoid_gate", mutates_args=())
    def _triton_bhsd_sigmoid_gate_op(
        attn: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_heads, seq_len, head_dim = attn.shape
        dim = num_heads * head_dim
        if attn.stride(-1) != 1:
            attn = attn.contiguous()
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        out = torch.empty((batch, seq_len, dim), device=attn.device, dtype=attn.dtype)
        n_tokens = batch * seq_len
        block_t = 128
        block_d = triton.next_power_of_2(head_dim)
        grid = (triton.cdiv(n_tokens, block_t), num_heads)
        _bhsd_sigmoid_gate_fwd_kernel[grid](
            attn,
            gate,
            out,
            attn.stride(0),
            attn.stride(1),
            attn.stride(2),
            gate.stride(0),
            gate.stride(1),
            out.stride(0),
            out.stride(1),
            n_tokens,
            seq_len,
            HEAD_DIM=head_dim,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=2,
        )
        return out

    @_triton_bhsd_sigmoid_gate_op.register_fake
    def _(attn: torch.Tensor, gate: torch.Tensor):
        del gate
        batch, num_heads, seq_len, head_dim = attn.shape
        return attn.new_empty((batch, seq_len, num_heads * head_dim))

    @torch.library.custom_op("mvsep::triton_bhsd_sigmoid_gate_bwd", mutates_args=())
    def _triton_bhsd_sigmoid_gate_bwd_op(
        dout: torch.Tensor,
        attn: torch.Tensor,
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, num_heads, seq_len, head_dim = attn.shape
        if attn.stride(-1) != 1:
            attn = attn.contiguous()
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        dout_c = dout.contiguous()
        dattn = torch.empty_like(attn)
        dgate = torch.empty(
            (batch, seq_len, num_heads * head_dim), device=gate.device, dtype=gate.dtype
        )
        n_tokens = batch * seq_len
        block_t = 128
        block_d = triton.next_power_of_2(head_dim)
        grid = (triton.cdiv(n_tokens, block_t), num_heads)
        _bhsd_sigmoid_gate_bwd_kernel[grid](
            dout_c,
            attn,
            gate,
            dattn,
            dgate,
            dout_c.stride(0),
            dout_c.stride(1),
            attn.stride(0),
            attn.stride(1),
            attn.stride(2),
            gate.stride(0),
            gate.stride(1),
            dgate.stride(0),
            dgate.stride(1),
            n_tokens,
            seq_len,
            HEAD_DIM=head_dim,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=2,
        )
        return dattn, dgate

    @_triton_bhsd_sigmoid_gate_bwd_op.register_fake
    def _(dout: torch.Tensor, attn: torch.Tensor, gate: torch.Tensor):
        del dout
        return torch.empty_like(attn), torch.empty_like(gate)

    def _bhsd_sigmoid_gate_setup_context(ctx, inputs, output):
        del output
        attn, gate = inputs
        ctx.save_for_backward(attn, gate)

    def _bhsd_sigmoid_gate_backward(ctx, dout):
        attn, gate = ctx.saved_tensors
        return _triton_bhsd_sigmoid_gate_bwd_op(dout, attn, gate)

    _triton_bhsd_sigmoid_gate_op.register_autograd(
        _bhsd_sigmoid_gate_backward,
        setup_context=_bhsd_sigmoid_gate_setup_context,
    )

    @torch.library.custom_op("mvsep::triton_dwconv_swiglu", mutates_args=())
    def _triton_dwconv_swiglu_op(
        gv: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        key_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq_len, two_h = gv.shape
        hidden = two_h // 2
        k_size = weight.shape[-1]
        gv_c = gv.contiguous()
        w_2d = weight.reshape(hidden, k_size).contiguous()
        b_c = bias.contiguous()
        has_mask = key_mask is not None
        km_c = (
            key_mask.to(dtype=torch.float32).contiguous()
            if has_mask
            else gv_c.new_empty((1, 1), dtype=torch.float32)
        )
        out = torch.empty((batch, seq_len, hidden), device=gv.device, dtype=gv.dtype)
        block_c = 64
        grid = (batch, triton.cdiv(hidden, block_c))
        _dwconv_swiglu_fwd_kernel[grid](
            gv_c,
            w_2d,
            b_c,
            km_c,
            out,
            gv_c.stride(0),
            gv_c.stride(1),
            w_2d.stride(0),
            w_2d.stride(1),
            km_c.stride(0),
            km_c.stride(1),
            out.stride(0),
            out.stride(1),
            seq_len,
            hidden,
            K=k_size,
            HAS_MASK=has_mask,
            BLOCK_C=block_c,
            num_warps=2,
            num_stages=2,
        )
        return out

    @_triton_dwconv_swiglu_op.register_fake
    def _(
        gv: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        key_mask: torch.Tensor | None,
    ):
        del weight, bias, key_mask
        batch, seq_len, two_h = gv.shape
        return gv.new_empty((batch, seq_len, two_h // 2))

    @torch.library.custom_op("mvsep::triton_dwconv_swiglu_bwd", mutates_args=())
    def _triton_dwconv_swiglu_bwd_op(
        dout: torch.Tensor,
        gv: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        key_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len, two_h = gv.shape
        hidden = two_h // 2
        k_size = weight.shape[-1]
        dout_c = dout.contiguous()
        gv_c = gv.contiguous()
        w_2d = weight.reshape(hidden, k_size).contiguous()
        b_c = bias.contiguous()
        has_mask = key_mask is not None
        km_c = (
            key_mask.to(dtype=torch.float32).contiguous()
            if has_mask
            else gv_c.new_empty((1, 1), dtype=torch.float32)
        )

        dgv = torch.empty_like(gv_c)
        dw = torch.zeros((hidden, k_size), device=gv.device, dtype=torch.float32)
        db = torch.zeros((hidden,), device=gv.device, dtype=torch.float32)

        block_c = 64
        grid = (batch, triton.cdiv(hidden, block_c))
        _dwconv_swiglu_bwd_kernel[grid](
            dout_c,
            gv_c,
            w_2d,
            b_c,
            km_c,
            dgv,
            dw,
            db,
            dout_c.stride(0),
            dout_c.stride(1),
            gv_c.stride(0),
            gv_c.stride(1),
            w_2d.stride(0),
            w_2d.stride(1),
            dw.stride(0),
            dw.stride(1),
            km_c.stride(0),
            km_c.stride(1),
            seq_len,
            hidden,
            K=k_size,
            HAS_MASK=has_mask,
            BLOCK_C=block_c,
            num_warps=2,
            num_stages=2,
        )
        return (
            dgv,
            dw.reshape_as(weight).to(dtype=weight.dtype),
            db.to(dtype=bias.dtype),
        )

    @_triton_dwconv_swiglu_bwd_op.register_fake
    def _(
        dout: torch.Tensor,
        gv: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        key_mask: torch.Tensor | None,
    ):
        del dout, key_mask
        return (
            torch.empty_like(gv),
            torch.empty_like(weight),
            torch.empty_like(bias),
        )

    def _dwconv_swiglu_setup_context(ctx, inputs, output):
        del output
        gv, weight, bias, key_mask = inputs
        ctx.save_for_backward(gv, weight, bias, key_mask)

    def _dwconv_swiglu_backward(ctx, dout):
        gv, weight, bias, key_mask = ctx.saved_tensors
        dgv, dw, db = _triton_dwconv_swiglu_bwd_op(dout, gv, weight, bias, key_mask)
        return dgv, dw, db, None

    _triton_dwconv_swiglu_op.register_autograd(
        _dwconv_swiglu_backward,
        setup_context=_dwconv_swiglu_setup_context,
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
    architecture: str = "mel124_trap_df3_ls_roformer_v9"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.n_fft <= 0 or self.n_fft % 2 != 0:
            raise ValueError("n_fft must be a positive even integer.")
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
            raise ValueError(f"This architecture requires num_bands=124, got {self.num_bands}.")
        if self.architecture != "mel124_trap_df3_ls_roformer_v9":
            raise ValueError(f"Unsupported architecture {self.architecture!r}.")


@dataclass
class LossConfig:
    waveform_weight: float = 1.0
    sdr_weight: float = 0.12
    mrstft_weight: float = 1.50
    midside_weight: float = 0.20
    silence_weight: float = 0.02
    silence_margin: float = 1.5
    silence_floor_db: float = -65.0
    silence_active_db: float = -54.0


@dataclass(frozen=True)
class MelBandSpec:
    start: int
    end: int
    weights: tuple[float, ...]
    center_hz: float
    width_hz: float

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


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _bucket_width(width: int) -> int:
    for bound in WIDTH_BUCKET_BOUNDS:
        if width <= bound:
            return bound
    return ((width + 31) // 32) * 32


def build_overlapping_mel_bands(
    sample_rate: int,
    n_fft: int,
    num_bands: int,
    overlap_frac: float = 0.20,
    max_edge_bins: int = 8,
) -> list[MelBandSpec]:
    """Constructs `num_bands` flat-top trapezoidal Mel-scale subbands with a
    narrow edge crossfade and an exact partition of unity over all
    `n_fft // 2 + 1` STFT bins:
        sum_{k: f in band_k} w_{k, f} == 1.0  for every bin f.
    """
    freq_bins = n_fft // 2 + 1
    if num_bands < 2 or num_bands > freq_bins:
        raise ValueError(
            f"num_bands must be in [2, {freq_bins}], got {num_bands}."
        )

    nyquist = 0.5 * sample_rate
    knots_frac = np.array(
        [0.00, 0.11, 0.31, 0.70, 0.86, 0.97, 1.00], dtype=np.float64
    )
    knots_hz = np.minimum(
        np.array(
            [0.0, 300.0, 1000.0, 4000.0, 8000.0, 16000.0, nyquist],
            dtype=np.float64,
        ),
        nyquist,
    )
    knots_mel = np.array([_hz_to_mel(h) for h in knots_hz], dtype=np.float64)
    u = np.linspace(0.0, 1.0, num_bands + 1, dtype=np.float64)
    mel_edges = np.interp(u, knots_frac, knots_mel)
    hz_edges = np.array([_mel_to_hz(m) for m in mel_edges], dtype=np.float64)
    bin_edges = np.rint(hz_edges * (n_fft / float(sample_rate))).astype(np.int64)

    min_width = 2 if num_bands * 2 <= freq_bins else 1
    bin_edges[0] = 0
    bin_edges[-1] = freq_bins
    for k in range(1, num_bands):
        min_edge = int(bin_edges[k - 1]) + min_width
        max_edge = freq_bins - (num_bands - k) * min_width
        bin_edges[k] = min(max(int(bin_edges[k]), min_edge), max_edge)

    base_widths = np.diff(bin_edges)
    weights = np.zeros((num_bands, freq_bins), dtype=np.float64)
    for k in range(num_bands):
        weights[k, int(bin_edges[k]) : int(bin_edges[k + 1])] = 1.0

    for k in range(1, num_bands):
        edge = int(bin_edges[k])
        w_left = int(base_widths[k - 1])
        w_right = int(base_widths[k])
        half_overlap = max(1, int(round(overlap_frac * min(w_left, w_right))))
        half_overlap = min(half_overlap, max_edge_bins, w_left // 2, w_right // 2)
        if half_overlap <= 0:
            continue
        ramp = (np.arange(2 * half_overlap, dtype=np.float64) + 0.5) / (
            2.0 * half_overlap
        )
        sl = slice(edge - half_overlap, edge + half_overlap)
        weights[k - 1, sl] = 1.0 - ramp
        weights[k, sl] = ramp

    bands: list[MelBandSpec] = []
    hz_per_bin = float(sample_rate) / float(n_fft)
    for k in range(num_bands):
        active = np.nonzero(weights[k] > 1e-7)[0]
        if active.size == 0:
            raise RuntimeError(f"Mel band {k} has empty bin support.")
        start = int(active[0])
        end = int(active[-1]) + 1
        w_slice = weights[k, start:end]
        center_bin = float(np.sum(np.arange(start, end) * w_slice) / np.sum(w_slice))
        bands.append(
            MelBandSpec(
                start=start,
                end=end,
                weights=tuple(float(v) for v in w_slice),
                center_hz=center_bin * hz_per_bin,
                width_hz=(end - start) * hz_per_bin,
            )
        )

    check = np.zeros(freq_bins, dtype=np.float64)
    for b in bands:
        check[b.start : b.end] += np.asarray(b.weights, dtype=np.float64)
    if not np.allclose(check, 1.0, atol=1e-5):
        raise RuntimeError(
            f"Trapezoidal Mel bands failed partition of unity: "
            f"min={check.min():.6f}, max={check.max():.6f}"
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


class GatedRoPEBlock(nn.Module):
    """RoPE Transformer block: QK-RMSNorm + Gated SDPA + Conv-SwiGLU FFN.
    Uses fused Triton kernels on CUDA when available for QK-RMSNorm+RoPE+transpose,
    BHSD->BSHD sigmoid gating, and channels-last depthwise Conv1d+SwiGLU.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        ffn_mult: float = 3.0,
        rope_base: float = 10_000.0,
        ffn_kernel_size: int = 3,
        dropout: float = 0.0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.ffn_kernel_size = ffn_kernel_size
        self.dropout = dropout
        ffn_hidden = max(64, int(round(dim * ffn_mult / 64.0)) * 64)

        self.attn_norm = nn.RMSNorm(dim)
        self.qkvg_proj = nn.Linear(dim, dim * 4, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, base=rope_base)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.ls_attn = nn.Parameter(torch.full((dim,), residual_scale))

        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn_in = nn.Linear(dim, ffn_hidden * 2, bias=False)
        self.ffn_dwconv = nn.Conv1d(
            ffn_hidden,
            ffn_hidden,
            kernel_size=ffn_kernel_size,
            padding=ffn_kernel_size // 2,
            groups=ffn_hidden,
            bias=True,
        )
        self.ffn_out = nn.Linear(ffn_hidden, dim, bias=False)
        self.ls_ffn = nn.Parameter(torch.full((dim,), residual_scale))

        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._init_weights()

    def _init_weights(self) -> None:
        in_std = 1.0 / math.sqrt(self.dim)
        for proj in (self.qkvg_proj, self.ffn_in, self.attn_out):
            nn.init.normal_(proj.weight, std=in_std)
        nn.init.normal_(self.ffn_out.weight, std=1.0 / math.sqrt(self.ffn_out.in_features))
        nn.init.zeros_(self.ffn_dwconv.weight)
        self.ffn_dwconv.weight.data[:, 0, self.ffn_dwconv.kernel_size[0] // 2] = 1.0
        nn.init.zeros_(self.ffn_dwconv.bias)

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_eff, seq_len, dim = x.shape

        h = self.attn_norm(x)
        qkvg = self.qkvg_proj(h)
        if rope_cos is None or rope_sin is None:
            rope_cos, rope_sin = self.rope.get_cos_sin(seq_len, qkvg.device, qkvg.dtype)

        use_triton = (
            _USE_TRITON_KERNELS
            and _HAS_TRITON
            and qkvg.is_cuda
            and self.head_dim <= 256
        )
        if use_triton:
            eps = (
                float(self.q_norm.eps)
                if self.q_norm.eps is not None
                else float(torch.finfo(qkvg.dtype).eps)
            )
            q, k, v, _, _ = _triton_qkv_qknorm_rope_op(
                qkvg[..., : 3 * dim],
                self.q_norm.weight,
                self.k_norm.weight,
                rope_cos,
                rope_sin,
                self.num_heads,
                eps,
            )
            attn_gate = qkvg[..., 3 * dim :]
        else:
            q, k, v, attn_gate = qkvg.chunk(4, dim=-1)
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
        if use_triton:
            attn = _triton_bhsd_sigmoid_gate_op(attn, attn_gate)
        else:
            attn = attn.transpose(1, 2).reshape(batch_eff, seq_len, dim)
            attn = attn * torch.sigmoid(attn_gate)
        x = x + self.drop(self.attn_out(attn) * self.ls_attn.to(dtype=x.dtype))

        h = self.ffn_norm(x)
        ffn_gv = self.ffn_in(h)
        if (
            use_triton
            and self.ffn_kernel_size in (3, 5)
            and self.ffn_dwconv.bias is not None
        ):
            ffn = _triton_dwconv_swiglu_op(
                ffn_gv,
                self.ffn_dwconv.weight,
                self.ffn_dwconv.bias,
                key_mask,
            )
        else:
            ffn_gate, ffn_val = ffn_gv.chunk(2, dim=-1)
            if key_mask is not None:
                ffn_gate = ffn_gate * key_mask.to(dtype=ffn_gate.dtype).unsqueeze(-1)
            ffn_gate = self.ffn_dwconv(ffn_gate.transpose(1, 2)).transpose(1, 2)
            ffn = F.silu(ffn_gate) * ffn_val
        x = x + self.drop(self.ffn_out(self.drop(ffn)) * self.ls_ffn.to(dtype=x.dtype))
        return x


class GEGLUFusion(nn.Module):
    """Orthogonal Discrepancy GEGLU Gated Residual Skip Fusion.
    Re-injects fine input band features orthogonal to the deep axial representation.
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
        self.deep_norm = nn.RMSNorm(dim)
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
        y_deep: torch.Tensor,
    ) -> torch.Tensor:
        s_f = self.skip_norm(x_skip).float()
        c = self.deep_norm(y_deep)
        c_dir = F.normalize(c.float(), dim=-1, eps=1e-6)
        s_ortho = (
            s_f - (s_f * c_dir).sum(dim=-1, keepdim=True) * c_dir
        ).to(dtype=c.dtype)
        y_cat = torch.cat((s_ortho, c), dim=-1)
        wg, wv = self.wgv(y_cat).chunk(2, dim=-1)
        gated = F.gelu(wg) * wv
        return y_deep + self.drop(self.wo(self.drop(gated)))


class RoFormerEncoder(nn.Module):
    """Axial RoPE Transformer Separator.
    Alternates subband-axis and temporal-axis GatedRoPEBlock layers for `depth`
    layers, aggregates all axial depths via a learned per-layer readout, and
    fuses the input skip representation via orthogonal GEGLU fusion.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.depth = config.depth
        self.drop_path = config.drop_path
        res_scale = 1.0 / math.sqrt(2.0 * config.depth)

        self.freq_layers = nn.ModuleList(
            GatedRoPEBlock(
                dim=config.dim,
                num_heads=config.num_heads,
                ffn_mult=config.ffn_mult,
                rope_base=1_000.0,
                ffn_kernel_size=3,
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
                ffn_kernel_size=5,
                dropout=config.dropout,
                residual_scale=res_scale,
            )
            for _ in range(config.depth)
        )
        init_logits = torch.zeros(config.depth, dtype=torch.float32)
        init_logits[-1] = 2.0
        self.layer_mix_logits = nn.Parameter(init_logits)

        self.geglu_fusion = GEGLUFusion(
            dim=config.dim,
            ffn_mult=min(2.0, config.ffn_mult),
            dropout=config.dropout,
            residual_scale=res_scale,
        )
        self.output_norm = nn.RMSNorm(config.dim)
        self.use_checkpoint = config.use_checkpoint

    def compile_layers(self, mode: str = "default") -> None:
        for unit in (*self.freq_layers, *self.time_layers):
            unit.compile(mode=mode, dynamic=False)
        self.geglu_fusion.compile(mode=mode, dynamic=False)

    @staticmethod
    def _run_module(
        module: nn.Module,
        x: torch.Tensor,
        use_checkpoint: bool,
        mask: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not use_checkpoint:
            return module(x, mask, rope_cos, rope_sin)
        return checkpoint(module, x, mask, rope_cos, rope_sin, use_reentrant=False)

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
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))

        should_checkpoint = (
            self.use_checkpoint and torch.is_grad_enabled() and x.requires_grad
        )
        total_blocks = max(1, 2 * self.depth)
        layer_weights = torch.softmax(self.layer_mix_logits.float(), dim=0).to(
            dtype=x.dtype
        )

        # Precompute RoPE cos/sin once per axis instead of 28x across blocks
        freq_cos, freq_sin = self.freq_layers[0].rope.get_cos_sin(
            bands, x.device, x.dtype
        )
        time_cos, time_sin = self.time_layers[0].rope.get_cos_sin(
            frames, x.device, x.dtype
        )

        x_skip = x
        h = x
        h_agg: torch.Tensor | None = None
        for layer_idx, (freq_layer, time_layer) in enumerate(
            zip(self.freq_layers, self.time_layers)
        ):
            p_freq = self.drop_path * (2 * layer_idx) / total_blocks
            keep_f = self._drop_keep_mask(batch, p_freq, h.device, h.dtype)
            if not (isinstance(keep_f, float) and keep_f == 0.0):
                freq_in = h.reshape(batch * frames, bands, dim)
                freq_out = self._run_module(
                    freq_layer, freq_in, should_checkpoint, None, freq_cos, freq_sin
                )
                freq_out = freq_out.reshape(batch, frames, bands, dim)
                h = freq_out if keep_f is None else h + (freq_out - h) * keep_f

            p_time = self.drop_path * (2 * layer_idx + 1) / total_blocks
            keep_t = self._drop_keep_mask(batch, p_time, h.device, h.dtype)
            if not (isinstance(keep_t, float) and keep_t == 0.0):
                time_in = h.transpose(1, 2).reshape(batch * bands, frames, dim)
                time_out = self._run_module(
                    time_layer, time_in, should_checkpoint, t_mask, time_cos, time_sin
                )
                time_out = (
                    time_out.reshape(batch, bands, frames, dim)
                    .transpose(1, 2)
                    .contiguous()
                )
                h = time_out if keep_t is None else h + (time_out - h) * keep_t

            weighted_h = h * layer_weights[layer_idx]
            h_agg = weighted_h if h_agg is None else h_agg + weighted_h

        assert h_agg is not None
        if should_checkpoint:
            h_out = checkpoint(self.geglu_fusion, x_skip, h_agg, use_reentrant=False)
        else:
            h_out = self.geglu_fusion(x_skip, h_agg)
        return self.output_norm(h_out)


class MelBandInputGroup(nn.Module):
    """Padded width-bucketed flat-top trapezoidal Mel-band input projection with
    window-weighted stereo spatial cues (M/S ratio, ILD, complex coherence).
    """

    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[MelBandSpec],
        band_ids: Sequence[int],
        padded_width: int,
    ):
        super().__init__()
        self.padded_width = padded_width
        self.feature_width = padded_width * config.audio_channels * 2
        self.num_group_bands = len(band_ids)

        self.register_buffer(
            "band_ids", torch.tensor(band_ids, dtype=torch.long), persistent=False
        )
        freq_indices = torch.zeros(
            self.num_group_bands, padded_width, dtype=torch.long
        )
        bin_weights = torch.zeros(
            self.num_group_bands, padded_width, dtype=torch.float32
        )
        valid_mask = torch.zeros(
            self.num_group_bands, padded_width, dtype=torch.float32
        )
        valid_feature_widths = torch.empty(self.num_group_bands, dtype=torch.float32)

        for local_index, band_id in enumerate(band_ids):
            spec = bands[band_id]
            w = spec.width
            if w > padded_width:
                raise ValueError(
                    f"Band {band_id} width {w} exceeds bucket width {padded_width}."
                )
            freq_indices[local_index, :w] = torch.arange(
                spec.start, spec.end, dtype=torch.long
            )
            bin_weights[local_index, :w] = torch.tensor(
                spec.weights, dtype=torch.float32
            )
            valid_mask[local_index, :w] = 1.0
            valid_feature_widths[local_index] = float(w * config.audio_channels * 2)

        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.register_buffer("bin_weights", bin_weights, persistent=False)
        self.register_buffer("valid_mask", valid_mask, persistent=False)
        self.register_buffer(
            "valid_feature_widths", valid_feature_widths, persistent=False
        )
        self.register_buffer(
            "weight_sum", bin_weights.sum(dim=-1).clamp_min(1e-6), persistent=False
        )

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

    def forward(
        self,
        real_imag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, frames = real_imag.shape[0], real_imag.shape[1]
        gathered = real_imag[:, :, self.freq_indices].float()
        vmask = self.valid_mask[None, None]
        w = self.bin_weights[None, None]
        inv_w_sum = (1.0 / self.weight_sum)[None, None]

        left_r = gathered[..., 0, 0]
        left_i = gathered[..., 0, 1]
        right_r = gathered[..., 1, 0]
        right_i = gathered[..., 1, 1]

        left_sq = left_r.square() + left_i.square()
        right_sq = right_r.square() + right_i.square()
        left_pow = (left_sq * w).sum(dim=-1)
        right_pow = (right_sq * w).sum(dim=-1)
        cross_r = ((left_r * right_r + left_i * right_i) * w).sum(dim=-1)
        cross_i = ((left_i * right_r - left_r * right_i) * w).sum(dim=-1)

        total_pow = left_pow + right_pow
        mid_pow = (0.25 * inv_w_sum) * (total_pow + 2.0 * cross_r).clamp_min(0.0)
        side_pow = (0.25 * inv_w_sum) * (total_pow - 2.0 * cross_r).clamp_min(0.0)
        ms_log_ratio = (0.5 * torch.log((mid_pow + 1e-7) / (side_pow + 1e-7))).clamp(
            -8.0, 8.0
        )
        lr_log_ratio = (
            0.5 * torch.log((left_pow + 1e-7) / (right_pow + 1e-7))
        ).clamp(-8.0, 8.0)

        coh_denom = (left_pow * right_pow).clamp_min(0.0).sqrt() + 1e-7
        coh_real = (cross_r / coh_denom).clamp(-1.0, 1.0)
        coh_imag = (cross_i / coh_denom).clamp(-1.0, 1.0)
        spatial_cues = torch.stack(
            (ms_log_ratio, lr_log_ratio, coh_real, coh_imag), dim=-1
        )

        # Reuse left_sq / right_sq for phase-preserving power compression (|X|^0.5)
        bin_pow = torch.stack((left_sq, right_sq), dim=-1)
        comp_scale = (bin_pow + 1e-10).pow(-0.25)
        comp_gathered = gathered * comp_scale[..., None]

        # |comp_gathered|^2 == bin_pow * (bin_pow + 1e-10)^(-0.5)
        comp_pow_sum = (bin_pow * comp_scale.square()).sum(dim=-1)
        raw_total = (comp_pow_sum * vmask).sum(dim=-1)
        raw_mean_sq = (
            raw_total / self.valid_feature_widths[None, None]
        ).unsqueeze(-1)

        features = (comp_gathered * vmask[..., None, None]).reshape(
            batch, frames, self.num_group_bands, self.feature_width
        )
        features = features * torch.rsqrt(raw_mean_sq + 1e-7)
        features = features * self.gamma[None, None].float()

        # Direct bmm over [N_group, B*T, feature_width] avoids einsum dispatch overhead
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
        tokens = tokens_n.reshape(
            self.num_group_bands, batch, frames, -1
        ).permute(1, 2, 0, 3)
        if torch.is_autocast_enabled(tokens.device.type):
            tokens = tokens.to(torch.get_autocast_dtype(tokens.device.type))

        weighted_mean_pow = (0.25 * inv_w_sum) * total_pow
        return tokens, weighted_mean_pow, spatial_cues


class MelBandSplit(nn.Module):
    """Overlapping Mel-Scale BandSplit with 7-feature Stereo + Local-Energy FiLM
    conditioning.
    """

    SPATIAL_ENERGY_DIM = 7
    LOCAL_ANCHOR_SECONDS = 2.0

    def __init__(self, config: ModelConfig, bands: Sequence[MelBandSpec]):
        super().__init__()
        self.dim = config.dim
        self.num_bands = len(bands)
        self.local_anchor_frames = max(
            1,
            int(round(self.LOCAL_ANCHOR_SECONDS * config.sample_rate / config.hop_length)),
        )

        grouped_ids: dict[int, list[int]] = {}
        for band_id, spec in enumerate(bands):
            grouped_ids.setdefault(_bucket_width(spec.width), []).append(band_id)

        self.groups = nn.ModuleList(
            MelBandInputGroup(config, bands, ids, padded_width)
            for padded_width, ids in sorted(grouped_ids.items())
        )
        eff_bins = torch.tensor(
            [sum(spec.weights) for spec in bands],
            dtype=torch.float32,
        )
        self.register_buffer("band_effective_bins", eff_bins, persistent=False)
        self._inv_eff_bins_sum = 1.0 / float(eff_bins.sum().item())

        freq_bins = config.n_fft // 2 + 1
        nyquist = 0.5 * config.sample_rate
        metadata = [
            (
                math.log1p(spec.center_hz) / math.log1p(nyquist),
                math.log1p(spec.width_hz) / math.log1p(nyquist),
                spec.start / max(1, freq_bins - 1),
                (spec.end - 1) / max(1, freq_bins - 1),
            )
            for spec in bands
        ]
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

        cue_hidden = 64
        self.cue_mlp = nn.Sequential(
            nn.Linear(self.SPATIAL_ENERGY_DIM, cue_hidden),
            nn.SiLU(),
            nn.Linear(cue_hidden, config.dim * 2),
        )
        nn.init.normal_(
            self.cue_mlp[0].weight, std=1.0 / math.sqrt(self.SPATIAL_ENERGY_DIM)
        )
        nn.init.zeros_(self.cue_mlp[0].bias)
        nn.init.normal_(self.cue_mlp[2].weight, std=0.02)
        nn.init.zeros_(self.cue_mlp[2].bias)

    def _local_temporal_anchor(
        self,
        log_rms: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        frames = log_rms.shape[1]
        clamped = log_rms.clamp_min(-9.0)
        if frame_mask is not None:
            weight = frame_mask.to(dtype=log_rms.dtype).reshape(
                log_rms.shape[0], frames, 1
            )
        else:
            weight = torch.ones(
                (log_rms.shape[0], frames, 1),
                device=log_rms.device,
                dtype=log_rms.dtype,
            )
        win = min(self.local_anchor_frames, frames)
        if win % 2 == 0:
            win = max(1, win - 1)
        if win <= 1:
            return (clamped * weight).sum(dim=1, keepdim=True) / (
                weight.sum(dim=1, keepdim=True).clamp_min(1e-6)
            )
        half = win // 2
        val_pad = F.pad(
            (clamped * weight).transpose(1, 2),
            (half, half),
            mode="constant",
            value=0.0,
        )
        w_pad = F.pad(
            weight.transpose(1, 2),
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
        real_imag = real_imag.permute(0, 3, 2, 1, 4)
        batch, frames = real_imag.shape[0], real_imag.shape[1]

        first_tokens, first_power, first_spatial = self.groups[0](real_imag)
        output = first_tokens.new_zeros(batch, frames, self.num_bands, self.dim)
        band_power = first_power.new_zeros(batch, frames, self.num_bands)
        spatial_all = first_spatial.new_zeros(batch, frames, self.num_bands, 4)

        output.index_copy_(2, self.groups[0].band_ids, first_tokens)
        band_power.index_copy_(2, self.groups[0].band_ids, first_power)
        spatial_all.index_copy_(2, self.groups[0].band_ids, first_spatial)

        for group in self.groups[1:]:
            group_tokens, group_power, group_spatial = group(real_imag)
            output.index_copy_(2, group.band_ids, group_tokens.to(dtype=output.dtype))
            band_power.index_copy_(2, group.band_ids, group_power)
            spatial_all.index_copy_(2, group.band_ids, group_spatial)

        log_rms = 0.5 * torch.log(band_power + 1e-7)
        eff_bins = self.band_effective_bins.to(dtype=band_power.dtype)
        frame_power = (
            (band_power * eff_bins[None, None]).sum(dim=2, keepdim=True)
            * self._inv_eff_bins_sum
        )
        frame_log_rms = 0.5 * torch.log(frame_power + 1e-7)

        spectral_relative = (log_rms - frame_log_rms).clamp(-10.0, 10.0)
        # Single batched local anchor pool for both frame_log_rms and band log_rms
        combined_rms = torch.cat((frame_log_rms, log_rms), dim=2)
        combined_anchor = self._local_temporal_anchor(combined_rms, frame_mask)
        frame_anchor = combined_anchor[:, :, :1]
        band_anchor = combined_anchor[:, :, 1:]
        temporal_relative = (frame_log_rms - frame_anchor).clamp(-10.0, 10.0)
        band_temporal_relative = (log_rms - band_anchor).clamp(-10.0, 10.0)

        cue_features = torch.cat(
            (
                spectral_relative.unsqueeze(-1),
                temporal_relative.expand_as(log_rms).unsqueeze(-1),
                band_temporal_relative.unsqueeze(-1),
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
            cue_proj = self.cue_mlp(cue_features.float())
        cue_scale, cue_shift = cue_proj.chunk(2, dim=-1)
        cue_gate = (1.0 + torch.tanh(cue_scale)).to(dtype=output.dtype)
        metadata_tokens = self.metadata_proj(
            self.band_metadata.to(device=output.device, dtype=output.dtype)
        )[None, None].to(dtype=output.dtype)
        return output * cue_gate + cue_shift.to(dtype=output.dtype) + metadata_tokens


class MelBandMaskGroup(nn.Module):
    """Padded width-bucketed MLP complex mask head predicting a 3-tap deep
    filtering 2x2 stereo mask on narrow bands (<=12 bins) and a 1-tap center
    2x2 stereo mask on wider high-frequency bands.
    """

    @staticmethod
    def _select_bottleneck_dim(padded_width: int, hidden_dim: int) -> int:
        if padded_width <= 64:
            return min(hidden_dim, 128)
        return min(hidden_dim, 96)

    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[MelBandSpec],
        band_ids: Sequence[int],
        padded_width: int,
    ):
        super().__init__()
        self.audio_channels = config.audio_channels
        self.matrix_channels = self.audio_channels * self.audio_channels
        self.padded_width = padded_width
        self.num_taps = 3 if padded_width <= 12 else 1
        self.out_channels = self.num_taps * self.matrix_channels
        feature_width = padded_width * self.out_channels * 2
        self.num_group_bands = len(band_ids)

        self.register_buffer(
            "band_ids", torch.tensor(band_ids, dtype=torch.long), persistent=False
        )
        freq_indices = torch.zeros(
            self.num_group_bands, padded_width, dtype=torch.long
        )
        bin_weights = torch.zeros(
            self.num_group_bands, padded_width, dtype=torch.float32
        )
        for local_index, band_id in enumerate(band_ids):
            spec = bands[band_id]
            w = spec.width
            if w > padded_width:
                raise ValueError(
                    f"Band {band_id} width {w} exceeds bucket width {padded_width}."
                )
            freq_indices[local_index, :w] = torch.arange(
                spec.start, spec.end, dtype=torch.long
            )
            bin_weights[local_index, :w] = torch.tensor(
                spec.weights, dtype=torch.float32
            )

        self.register_buffer(
            "flat_freq_indices", freq_indices.reshape(-1), persistent=False
        )
        self.register_buffer(
            "flat_bin_weights", bin_weights.reshape(-1), persistent=False
        )

        self.bottleneck_dim = self._select_bottleneck_dim(padded_width, config.dim)
        hidden_dim = self.bottleneck_dim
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
        # Keep [N_group, B*T, *] layout across both bmm projections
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

        # Output directly in [B, num_taps * matrix_channels * 2, N_group * W_pad, T]
        # so MelMaskHead can index_add_ straight into [B, 24, F, T] for MaskRefiner2D
        raw = raw.reshape(
            self.num_group_bands,
            batch,
            frames,
            self.padded_width,
            self.num_taps,
            self.matrix_channels,
            2,
        )
        source = raw.permute(1, 4, 5, 6, 0, 3, 2).reshape(
            batch,
            self.num_taps * self.matrix_channels * 2,
            self.num_group_bands * self.padded_width,
            frames,
        )
        source = source * self.flat_bin_weights[None, None, :, None]
        return source, self.flat_freq_indices


class MaskRefiner2D(nn.Module):
    """Lightweight 2-layer 3x3 depthwise-separable residual conv over (F, T)
    to polish bin-level cross-band seams and temporal mask continuity.
    """

    def __init__(self, channels: int, hidden: int = 48):
        super().__init__()
        self.dw1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.dw2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(
        self,
        mask_2d: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if frame_mask is not None:
            t_valid = frame_mask.to(dtype=mask_2d.dtype)[:, None, None, :]
            h = mask_2d * t_valid
        else:
            t_valid = None
            h = mask_2d
        h = F.silu(self.pw1(self.dw1(h)))
        if t_valid is not None:
            h = h * t_valid
        delta = self.pw2(self.dw2(h))
        if t_valid is not None:
            delta = delta * t_valid
        return mask_2d + delta


class MelMaskHead(nn.Module):
    """Trapezoidal Mel-Band 3-Tap Deep-Filtering Complex Mask Head + 2D Refiner."""

    NUM_TAPS = 3

    def __init__(
        self,
        config: ModelConfig,
        bands: Sequence[MelBandSpec],
    ):
        super().__init__()
        self.dim = config.dim
        self.audio_channels = config.audio_channels
        self.matrix_channels = self.audio_channels * self.audio_channels
        self.freq_bins = config.n_fft // 2 + 1

        grouped_ids: dict[int, list[int]] = {}
        for band_id, spec in enumerate(bands):
            grouped_ids.setdefault(_bucket_width(spec.width), []).append(band_id)
        self.groups = nn.ModuleList(
            MelBandMaskGroup(config, bands, ids, padded_width)
            for padded_width, ids in sorted(grouped_ids.items())
        )
        self.refiner = MaskRefiner2D(
            channels=self.NUM_TAPS * self.matrix_channels * 2,
            hidden=48,
        )

        mask_bias = torch.zeros(
            1,
            self.NUM_TAPS,
            self.audio_channels,
            self.audio_channels,
            1,
            1,
            2,
            dtype=torch.float32,
        )
        for ch in range(self.audio_channels):
            mask_bias[:, 1, ch, ch, :, :, 0] = 0.5
        self.register_buffer("mask_bias", mask_bias, persistent=False)

    def forward_real(
        self,
        x: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, frames = x.shape[0], x.shape[1]
        tap_ch = self.matrix_channels * 2
        mask_2d = x.new_zeros(
            batch,
            self.NUM_TAPS * tap_ch,
            self.freq_bins,
            frames,
            dtype=torch.float32,
        )
        for group in self.groups:
            group_x = x.index_select(2, group.band_ids)
            source, flat_indices = group(group_x)
            if group.num_taps == self.NUM_TAPS:
                mask_2d.index_add_(2, flat_indices, source)
            else:
                mask_2d[:, tap_ch : 2 * tap_ch].index_add_(2, flat_indices, source)

        device_type = mask_2d.device.type
        no_autocast = (
            torch.amp.autocast(device_type=device_type, enabled=False)
            if device_type == "cuda"
            else contextlib.nullcontext()
        )
        with no_autocast:
            mask_2d = self.refiner(mask_2d, frame_mask=frame_mask)

        refined = (
            mask_2d.reshape(
                batch,
                self.NUM_TAPS,
                self.audio_channels,
                self.audio_channels,
                2,
                self.freq_bins,
                frames,
            )
            .permute(0, 1, 2, 3, 5, 6, 4)
            .contiguous()
        )
        return refined + self.mask_bias


class StemSeparator(nn.Module):
    """Overlapping Mel-Band RoPE Transformer Separator
    with single-stem 2x2 complex stereo masking and exact
    mixture consistency (`other = mix - vocals`).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        bands = build_overlapping_mel_bands(
            config.sample_rate, config.n_fft, config.num_bands
        )
        self.band_split = MelBandSplit(config, bands)
        self.encoder = RoFormerEncoder(config)
        self.mask_head = MelMaskHead(config, bands)

    def compile_modules(self, mode: str = "default") -> None:
        self.encoder.compile_layers(mode=mode)
        self.mask_head.refiner.compile(mode=mode, dynamic=False)

    def forward_masks_real(
        self,
        mixture_real_imag: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self.band_split.forward_real(mixture_real_imag, frame_mask)
        if tokens.shape[2] != self.config.num_bands:
            raise ValueError(
                f"Expected {self.config.num_bands} band tokens, got {tokens.shape[2]}."
            )
        tokens = self.encoder(tokens, frame_mask=frame_mask)
        return self.mask_head.forward_real(tokens, frame_mask=frame_mask)

    def forward(
        self,
        mixture_spec: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns 3-tap 2x2 complex stereo mask for vocals: [B, 3, C_out, C_in, F, T]."""
        mixture_spec_c64 = mixture_spec.to(torch.complex64)
        mixture_real_imag = torch.view_as_real(mixture_spec_c64)
        masks_ri = self.forward_masks_real(mixture_real_imag, frame_mask)
        return torch.view_as_complex(masks_ri)

    def estimate_specs(
        self,
        mixture_spec: torch.Tensor,
        mask_deadzone: float = 0.0,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mixture_c64 = mixture_spec.to(torch.complex64)
        vocal_mask = self(mixture_c64, frame_mask=frame_mask)  # [B, 3, C_out, C_in, F, T]
        c_max = 3.0
        mask_abs_sq = vocal_mask.real.square() + vocal_mask.imag.square()
        vocal_mask = vocal_mask * (c_max * torch.rsqrt(c_max * c_max + mask_abs_sq))

        # Apply 3-tap 2x2 complex filter directly without allocating 3x/12x intermediates
        mix_pad = F.pad(mixture_c64, (1, 1))
        m_prev = mix_pad[..., :-2]
        m_curr = mix_pad[..., 1:-1]
        m_next = mix_pad[..., 2:]
        vocal_est = (
            (vocal_mask[:, 0] * m_prev[:, None]).sum(dim=2)
            + (vocal_mask[:, 1] * m_curr[:, None]).sum(dim=2)
            + (vocal_mask[:, 2] * m_next[:, None]).sum(dim=2)
        )

        if mask_deadzone > 0.0:
            mix_mag = mixture_c64.abs()
            est_mag = vocal_est.abs().clamp_min(1e-8)
            thresh = mask_deadzone * mix_mag
            gain = ((est_mag - thresh).clamp_min(0.0) / est_mag).clamp_max(1.0)
            vocal_est = vocal_est * gain

        other_est = mixture_c64 - vocal_est
        return torch.stack((vocal_est, other_est), dim=1)


def power_compress_complex(
    spec: torch.Tensor,
    exp: float = 0.4,
    eps: float = 1e-10,
) -> torch.Tensor:
    power = spec.real.square() + spec.imag.square() + eps
    return spec * power.pow(0.5 * (exp - 1.0))


def _complex_stft_loss_terms(
    pred_spec: torch.Tensor,
    target_spec: torch.Tensor,
    compress_exp: float = 0.4,
    w_l1: float = 0.25,
    w_comp: float = 0.25,
) -> torch.Tensor:
    """Phase-consistent complex RMSE + complex L1 (modulus) + power-compressed
    L/R & Mid/Side complex RMSE anchored to target scale.
    """
    w_rmse = 1.0 - w_l1 - w_comp
    with torch.no_grad():
        target_sq = target_spec.real.square() + target_spec.imag.square()
        target_mag = (target_sq + 1e-16).sqrt()
        item_dims = tuple(range(1, target_mag.ndim))
        rms_scale = target_sq.mean(dim=item_dims).add(1e-10).sqrt().clamp_min(1e-3)
        l1_scale = target_mag.mean(dim=item_dims).clamp_min(1e-3)
        targ_comp = power_compress_complex(target_spec, compress_exp)
        if target_spec.ndim >= 4:
            stem_reduce = tuple(range(2, target_spec.ndim))
            stem_comp_scale = (target_mag + 1e-5).pow(compress_exp).mean(dim=stem_reduce)
            mix_comp_scale = stem_comp_scale.amax(dim=1, keepdim=True).clamp_min(1e-3)
            stem_comp_denom = torch.maximum(stem_comp_scale, 0.25 * mix_comp_scale)
        else:
            comp_scale = (
                (target_mag + 1e-5)
                .pow(compress_exp)
                .mean(dim=item_dims)
                .clamp_min(1e-3)
            )
            stem_comp_denom = comp_scale

    diff_c = pred_spec - target_spec
    diff_sq = diff_c.real.square() + diff_c.imag.square()
    complex_rmse = (
        diff_sq.mean(dim=item_dims).add(1e-10).sqrt() / rms_scale
    ).mean()
    complex_l1 = ((diff_sq + 1e-12).sqrt().mean(dim=item_dims) / l1_scale).mean()

    pred_comp = power_compress_complex(pred_spec, compress_exp)
    comp_diff = pred_comp - targ_comp
    comp_sq = comp_diff.real.square() + comp_diff.imag.square()

    if target_spec.ndim >= 4:
        lr_comp_rmse = (
            comp_sq.mean(dim=stem_reduce).add(1e-10).sqrt() / stem_comp_denom
        ).mean()
    else:
        lr_comp_rmse = (
            comp_sq.mean(dim=item_dims).add(1e-10).sqrt() / stem_comp_denom
        ).mean()

    if target_spec.ndim == 5 and target_spec.shape[2] == 2:
        pred_ms = torch.stack(
            (
                0.5 * (pred_spec[:, :, 0] + pred_spec[:, :, 1]),
                0.5 * (pred_spec[:, :, 0] - pred_spec[:, :, 1]),
            ),
            dim=2,
        )
        with torch.no_grad():
            targ_ms = torch.stack(
                (
                    0.5 * (target_spec[:, :, 0] + target_spec[:, :, 1]),
                    0.5 * (target_spec[:, :, 0] - target_spec[:, :, 1]),
                ),
                dim=2,
            )
            targ_ms_comp = power_compress_complex(targ_ms, compress_exp)
        ms_diff = power_compress_complex(pred_ms, compress_exp) - targ_ms_comp
        ms_sq = ms_diff.real.square() + ms_diff.imag.square()
        ms_comp_rmse = (
            ms_sq.mean(dim=(2, 3, 4)).add(1e-10).sqrt() / stem_comp_denom
        ).mean()
        comp_complex_rmse = 0.75 * lr_comp_rmse + 0.25 * ms_comp_rmse
    else:
        comp_complex_rmse = lr_comp_rmse

    return w_rmse * complex_rmse + w_l1 * complex_l1 + w_comp * comp_complex_rmse


class MultiResolutionSTFTLoss(nn.Module):
    """Post-iSTFT multi-resolution complex STFT loss using matched `n_fft == win_length`
    and 75% overlap across 5 dyadic scales (4096 down to 256).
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
        compress_exp: float = 0.4,
    ):
        super().__init__()
        self.resolutions = tuple(resolutions)
        self.compress_exp = compress_exp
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
        lead_shape = prediction.shape[:-1] if prediction.ndim >= 2 else (1,)
        pred_flat = prediction.reshape(-1, prediction.shape[-1]).float()
        target_flat = target.reshape(-1, target.shape[-1]).float()
        total = pred_flat.new_tensor(0.0)

        # Compute target STFT under no_grad so backward only differentiates pred_flat (2x less FFT bwd)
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
            spec_f, spec_t = pred_spec.shape[-2], pred_spec.shape[-1]
            pred_spec_b = pred_spec.reshape(*lead_shape, spec_f, spec_t)
            target_spec_b = target_spec.reshape(*lead_shape, spec_f, spec_t)

            total = total + _complex_stft_loss_terms(
                pred_spec_b, target_spec_b, compress_exp=self.compress_exp
            )

        return total / len(self.resolutions)


def loudness_anchored_wave_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    external_anchor: torch.Tensor | None = None,
) -> torch.Tensor:
    w_l1 = 0.20
    w_rmse = 1.0 - w_l1

    pred_f = prediction.float()
    targ_f = target.float()
    diff = pred_f - targ_f
    l1_err = diff.abs().mean(dim=-1)
    rmse_err = diff.square().mean(dim=-1).add(1e-10).sqrt()

    with torch.no_grad():
        targ_rms = targ_f.square().mean(dim=-1).add(1e-10).sqrt()
        if external_anchor is not None:
            shape = (external_anchor.shape[0],) + (1,) * (targ_rms.ndim - 1)
            mix_anchor = external_anchor.reshape(shape)
        elif targ_rms.ndim > 1:
            reduce_dims = tuple(range(1, targ_rms.ndim))
            mix_anchor = targ_rms.amax(dim=reduce_dims, keepdim=True)
        else:
            mix_anchor = targ_rms
        soft_anchor = (
            0.5 * mix_anchor
            + 0.5 * torch.maximum(mix_anchor, mix_anchor.new_tensor(0.04))
        ).clamp_min(1e-3)
        stem_denom = torch.maximum(targ_rms, 0.25 * soft_anchor)

    return (w_rmse * (rmse_err / soft_anchor) + w_l1 * (l1_err / stem_denom)).mean()


def tamed_sdr_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    saturation_db: float = 30.0,
    rel_error_floor: float = 1e-5,
    chunk_samples: int = 88_200,
) -> torch.Tensor:
    """Scale-dependent SDR loss on both L/R and Mid/Side stereo signals,
    combining full-crop SDR with 2-second chunked SDR.
    """
    pred_f = prediction.float()
    targ_f = target.float()

    def _sdr_term(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        error_power = (p - t).square().mean(dim=(-2, -1))
        with torch.no_grad():
            target_power = t.square().mean(dim=(-2, -1))
            ref_power = (
                target_power.amax(dim=-1, keepdim=True)
                if target_power.ndim > 1
                else target_power
            )
            audible = ref_power.expand_as(target_power) > 1e-6
            signal_anchor = target_power + 0.01 * ref_power + 1e-9
            valid_f = audible.to(p.dtype)
        floored_error = error_power + rel_error_floor * signal_anchor + 1e-9
        ratio_db = 10.0 * torch.log10(signal_anchor / floored_error)
        ratio_db = saturation_db * torch.tanh(ratio_db / saturation_db)
        if ratio_db.ndim > 1:
            per_item = -(ratio_db * valid_f).sum(dim=-1) / valid_f.sum(
                dim=-1
            ).clamp_min(1.0)
            return per_item.mean()
        denom = valid_f.sum().clamp_min(1.0)
        return -(ratio_db * valid_f).sum() / denom

    def _stereo_sdr(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        lr_sdr = _sdr_term(p, t)
        if p.ndim >= 3 and p.shape[-2] == 2:
            pred_ms = torch.stack(mid_side(p), dim=-2)
            targ_ms = torch.stack(mid_side(t), dim=-2)
            ms_sdr = _sdr_term(pred_ms, targ_ms)
            return 0.75 * lr_sdr + 0.25 * ms_sdr
        return lr_sdr

    full_sdr = _stereo_sdr(pred_f, targ_f)
    total_samples = pred_f.shape[-1]
    num_chunks = total_samples // chunk_samples if chunk_samples > 0 else 0
    if num_chunks >= 2:
        usable = num_chunks * chunk_samples
        p_chunks = (
            pred_f[..., :usable]
            .reshape(*pred_f.shape[:-1], num_chunks, chunk_samples)
            .movedim(-2, 1)
            .reshape(-1, *pred_f.shape[1:-1], chunk_samples)
        )
        t_chunks = (
            targ_f[..., :usable]
            .reshape(*targ_f.shape[:-1], num_chunks, chunk_samples)
            .movedim(-2, 1)
            .reshape(-1, *targ_f.shape[1:-1], chunk_samples)
        )
        return 0.5 * full_sdr + 0.5 * _stereo_sdr(p_chunks, t_chunks)
    return full_sdr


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
    return _frame_mean(audio.float().square().mean(dim=-2), frame)


def vocal_silence_weight(
    target_vocal_power: torch.Tensor,
    mixture_power: torch.Tensor,
    floor_db: float = -65.0,
    active_db: float = -54.0,
) -> torch.Tensor:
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


def _silence_residue_loss_framed(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    frame_weight: torch.Tensor,
    margin: float,
    frame: int = SILENCE_FRAME,
) -> torch.Tensor:
    """Exact equivalent of silence_residue_loss with repeat_interleave(frame_weight, frame),
    without allocating the full-sample weight tensor.
    """
    n_samples = predicted.shape[-1]
    excess = (predicted - margin * reference).clamp_min(0.0)
    pad = (-n_samples) % frame
    if pad:
        excess_padded = F.pad(excess, (0, pad))
    else:
        excess_padded = excess
    n_frames = excess_padded.shape[-1] // frame
    fw = frame_weight[..., :n_frames]
    excess_framed = excess_padded.reshape(*excess.shape[:-1], n_frames, frame)
    weighted_sum = (excess_framed.sum(dim=-1) * fw).sum(dim=-1)
    if pad:
        # Last frame has (frame - pad) valid samples; others have `frame`
        total_weight = (
            fw[..., :-1].sum(dim=-1) * frame + fw[..., -1] * (frame - pad)
        ).clamp_min(1e-6)
    else:
        total_weight = (fw.sum(dim=-1) * frame).clamp_min(1e-6)
    return (weighted_sum / total_weight).mean()


class SeparationLoss(nn.Module):
    """100% post-iSTFT waveform + multi-resolution complex STFT + chunked/full
    SDR + Mid/Side + vocal silence residue loss.
    """

    def __init__(self, model_config: ModelConfig, loss_config: LossConfig):
        super().__init__()
        self.model_config = model_config
        self.loss_config = loss_config
        self.mrstft = MultiResolutionSTFTLoss()
        self.activity_threshold = 1e-4
        self.sdr_chunk_samples = 2 * model_config.sample_rate
        window = torch.hann_window(model_config.win_length)
        self.register_buffer("window", window, persistent=False)

    def compute_from_estimates(
        self,
        estimates: torch.Tensor,
        mixture_spec: torch.Tensor,
        target_audio: torch.Tensor,
        mixture_audio: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        estimates = estimates.to(torch.complex64)
        mixture_spec = mixture_spec.to(torch.complex64)
        target_audio = target_audio.float()
        if mixture_audio is not None:
            mixture_audio = mixture_audio.float()

        pred_audio = make_istft(
            estimates,
            length=target_audio.shape[-1],
            n_fft=self.model_config.n_fft,
            hop_length=self.model_config.hop_length,
            win_length=self.model_config.win_length,
            window=self.window,
        )

        wave_loss = loudness_anchored_wave_loss(pred_audio, target_audio)
        mrstft_loss = self.mrstft(pred_audio, target_audio)
        sdr_loss = tamed_sdr_loss(
            pred_audio, target_audio, chunk_samples=self.sdr_chunk_samples
        )

        with torch.no_grad():
            stereo_anchor = (
                target_audio.square()
                .mean(dim=-1)
                .add(1e-10)
                .sqrt()
                .amax(dim=(1, 2))
            )
            true_mid, true_side = mid_side(target_audio)
        pred_mid, pred_side = mid_side(pred_audio)
        midside_loss = 0.5 * (
            loudness_anchored_wave_loss(
                pred_mid, true_mid, external_anchor=stereo_anchor
            )
            + loudness_anchored_wave_loss(
                pred_side, true_side, external_anchor=stereo_anchor
            )
        )

        cfg = self.loss_config
        with torch.no_grad():
            mixture_stem = (
                mixture_audio if mixture_audio is not None else target_audio.sum(dim=1)
            )
            raw_silence_weight = vocal_silence_weight(
                _stem_frame_power(target_audio[:, 0]),
                _stem_frame_power(mixture_stem),
                cfg.silence_floor_db,
                cfg.silence_active_db,
            )
            if raw_silence_weight.shape[-1] >= 3:
                silence_frame_weight = -F.max_pool1d(
                    -raw_silence_weight.unsqueeze(1),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ).squeeze(1)
            else:
                silence_frame_weight = raw_silence_weight
            wave_silence_scale = (
                mixture_stem.abs()
                .mean(dim=(-2, -1), keepdim=True)
                .squeeze(-1)
                .clamp_min(1e-3)
            )
            target_vocal_env = target_audio[:, 0].abs().mean(dim=1) / wave_silence_scale

        silence_wave = _silence_residue_loss_framed(
            pred_audio[:, 0].abs().mean(dim=1) / wave_silence_scale,
            target_vocal_env,
            silence_frame_weight,
            cfg.silence_margin,
            frame=SILENCE_FRAME,
        )

        total = (
            cfg.waveform_weight * wave_loss
            + cfg.mrstft_weight * mrstft_loss
            + cfg.sdr_weight * sdr_loss
            + cfg.midside_weight * midside_loss
            + cfg.silence_weight * silence_wave
        )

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
            "sdr": sdr_loss.detach(),
            "silence_wave": silence_wave.detach(),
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


def random_spectral_eq(
    audio: torch.Tensor,
    sample_rate: int,
) -> torch.Tensor:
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


_PINK_NOISE_CACHE: dict[int, torch.Tensor] = {}


def _pink_noise_buffer(sample_rate: int, needed: int) -> torch.Tensor:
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
        buffer = buffer / buffer.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(
            1e-8
        )
        _PINK_NOISE_CACHE.clear()
        _PINK_NOISE_CACHE[sample_rate] = buffer
    return buffer


def _stereo_pink_noise(length: int, sample_rate: int) -> torch.Tensor:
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
        vocal_rms = targets[0].square().mean().sqrt()
        if random.random() < 0.025 and vocal_rms > 2e-3:
            other = torch.zeros_like(other)
        targets[1] = other

        if random.random() < 0.16:
            targets = apply_bus_compression(targets)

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
                targets = self._augment(self._sample_targets(), self.sample_rate)
                if random.random() < 0.12:
                    targets_2 = self._augment(self._sample_targets(), self.sample_rate)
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


NO_DECAY_KEYWORDS = ("bias", "norm", "gamma", "gate", "layer_mix", "dw", "ls_")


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
def _separate_single_pass(
    model: StemSeparator,
    mixture: torch.Tensor,
    chunk_size: int,
    overlap: int,
    device: torch.device,
    precision: str = "bf16",
    show_progress: bool = False,
    mask_deadzone: float = 0.0,
    infer_batch_size: int = 1,
    stft_window: torch.Tensor | None = None,
    force_eager_on_masked: bool = False,
) -> list[torch.Tensor]:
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
    if stft_window is None:
        stft_window = torch.hann_window(model.config.win_length, device=device)

    infer_batch_size = max(1, int(infer_batch_size))
    full_indices: list[int] = []
    padded_indices: list[int] = []
    for idx, start in enumerate(starts):
        if min(chunk_size, total_length - start) == chunk_size:
            full_indices.append(idx)
        else:
            padded_indices.append(idx)

    # Group full-length chunks into batches; run padded tail chunk(s) individually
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
        frame_mask = None
        if len(batch_chunk_ids) == 1 and usables[0] < chunk_size:
            valid_frames = (usables[0] - 1) // model.config.hop_length + 1
            frame_mask = (
                torch.arange(spec.shape[-1], device=device) < valid_frames
            ).unsqueeze(0)

        use_eager = (
            force_eager_on_masked
            and frame_mask is not None
            and hasattr(torch.compiler, "set_stance")
        )
        stance_ctx = (
            torch.compiler.set_stance("force_eager")
            if use_eager
            else contextlib.nullcontext()
        )
        with stance_ctx, autocast_context(device, precision):
            estimated_specs = model.estimate_specs(
                spec, mask_deadzone=mask_deadzone, frame_mask=frame_mask
            )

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
        if mask_deadzone <= 0.0:
            if trim_start > 0:
                output[1, :, :trim_start] = mixture[:, :trim_start]
            if trim_end < orig_length:
                output[1, :, trim_end:] = mixture[:, trim_end:]
    return [output[index] for index in range(model.config.num_stems)]


@torch.inference_mode()
def separate_tensor(
    model: StemSeparator,
    mixture: torch.Tensor,
    chunk_size: int,
    overlap: int,
    device: torch.device,
    precision: str = "bf16",
    show_progress: bool = False,
    mask_deadzone: float = 0.0,
    use_tta: bool = False,
    infer_batch_size: int = 1,
    force_eager_on_masked: bool = False,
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
    stft_window = torch.hann_window(model.config.win_length, device=device)
    common_kwargs = dict(
        chunk_size=chunk_size,
        overlap=overlap,
        device=device,
        precision=precision,
        mask_deadzone=mask_deadzone,
        infer_batch_size=infer_batch_size,
        stft_window=stft_window,
        force_eager_on_masked=force_eager_on_masked,
    )
    out = _separate_single_pass(
        model, mixture, show_progress=show_progress, **common_kwargs
    )
    if not use_tta:
        return out

    out_swap = _separate_single_pass(
        model, mixture.flip(dims=(0,)), show_progress=False, **common_kwargs
    )
    out_inv = _separate_single_pass(
        model, -mixture, show_progress=False, **common_kwargs
    )
    out_both = _separate_single_pass(
        model, -mixture.flip(dims=(0,)), show_progress=False, **common_kwargs
    )
    return [
        0.25 * (a + b.flip(dims=(0,)) - c - d.flip(dims=(0,)))
        for a, b, c, d in zip(out, out_swap, out_inv, out_both)
    ]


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
    use_tta: bool = False,
    infer_batch_size: int = 1,
    force_eager_on_masked: bool = False,
) -> tuple[list[float], float | None, float | None, float | None, float | None]:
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
                use_tta=use_tta,
                infer_batch_size=infer_batch_size,
                force_eager_on_masked=force_eager_on_masked,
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
            "Gated-RoPE axial blocks, GEGLUFusion, and MaskRefiner2D."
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
                estimates = model.estimate_specs(mixture_spec, mask_deadzone=0.0)
            loss, latest_metrics = loss_module.compute_from_estimates(
                estimates,
                mixture_spec,
                target_audio,
                mixture_audio,
            )
            scaled_loss = loss / args.grad_accumulation
            scaler.scale(scaled_loss).backward()
            accumulated_loss_tensor.add_(loss.detach())
            del estimates, loss, scaled_loss

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip, error_if_nonfinite=False
        )

        # Single batched GPU->CPU sync per optimizer step for finiteness + logging
        accumulated_loss_tensor.div_(args.grad_accumulation)
        if latest_metrics:
            stats_cpu = (
                torch.stack(
                    (
                        accumulated_loss_tensor.float(),
                        grad_norm.float(),
                        latest_metrics["wave"].float(),
                        latest_metrics["mrstft"].float(),
                        latest_metrics["sdr"].float(),
                        latest_metrics["vocal_level_db"].float(),
                        latest_metrics["vocal_mask_mag"].float(),
                        latest_metrics["silence_wave"].float(),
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
            wave, mrstft, sdr_val, vocal_db, mask_mag, residue_wave = stats_cpu[2:]
            progress.set_postfix(
                wave=f"{wave:.3f}",
                mr=f"{mrstft:.3f}",
                sdr=f"{-sdr_val:.2f}",
                vdb=f"{vocal_db:+.1f}",
                vmask=f"{mask_mag:.3f}",
                sil=f"{residue_wave:.3f}",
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
                    precision=args.precision,
                    mask_deadzone=0.0,
                    use_tta=args.tta,
                    infer_batch_size=args.infer_batch_size,
                    force_eager_on_masked=args.compile,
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
        num_bands=args.num_bands,
        dim=args.model_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        ffn_mult=args.ffn_mult,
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
        description="124-Band Trapezoidal Mel RoPE Transformer MVSEP Separator"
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
        help="Use fused Triton CUDA kernels when Triton is installed.",
    )
    parser.add_argument(
        "--infer_batch_size",
        type=int,
        default=1,
        help="Number of full chunks to batch together during inference/validation.",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable 4-way stereo L/R + polarity flip TTA during inference/validation.",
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
    parser.add_argument(
        "--mask_deadzone",
        type=float,
        default=0.0,
        help="Optional inference soft-threshold on estimated vocal magnitude.",
    )
    parser.add_argument("--silence_weight", type=float, default=0.02)
    parser.add_argument("--silence_margin", type=float, default=1.5)
    parser.add_argument("--silence_floor_db", type=float, default=-65.0)
    parser.add_argument("--silence_active_db", type=float, default=-54.0)
    parser.add_argument("--sdr_weight", type=float, default=0.12)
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
    if args.mask_deadzone < 0.0 or args.mask_deadzone >= 1.0:
        raise ValueError("--mask_deadzone must be in [0, 1).")
    if args.silence_weight < 0.0:
        raise ValueError("--silence_weight cannot be negative.")
    if args.sdr_weight < 0.0:
        raise ValueError("--sdr_weight cannot be negative.")
    if args.silence_floor_db >= args.silence_active_db:
        raise ValueError(
            "--silence_floor_db must be below --silence_active_db."
        )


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
        print("Fused Triton CUDA kernels enabled (QK-RMSNorm+RoPE, Gated Attn, Conv-SwiGLU).")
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
    split_count = sum(
        parameter.numel() for parameter in model.band_split.parameters()
    )
    print(
        f"{config.num_bands}-band Trapezoidal Mel RoPE Transformer "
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
        mask_deadzone=args.mask_deadzone,
        use_tta=args.tta,
        infer_batch_size=args.infer_batch_size,
        force_eager_on_masked=args.compile,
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