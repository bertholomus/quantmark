# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Scott Biggart
"""Local UTQ (``utq.v1``) safetensors adapter with self-contained reference decoders.

Implements the frozen ``utq.v1`` specification (Apache-2.0, https://github.com/swbiggart/utq)
using only NumPy, PyTorch, and safetensors (zero external runtime dependencies):

- Uniform and half-integer trellis linears (``bpw_x2`` in ``2..12``, ``1.0..6.0 bpw``) across
  all three signed ``int8`` Gaussian codebooks (``gauss128_i8``, ``gauss512_i8``, ``gauss1024_i8``),
  generated analytically via Acklam's inverse normal CDF and verified against ``spec/luts.sha256``.
- ``TILE_32x8`` LSB-first circular bitstreams (``mul_const = 0x6B859E4D``, ``scale_factor = 128.0``),
  packed 1-bit ``U32`` Rademacher signs (including ``signs_alias_json``),
  orthonormal FWHT-128, and ``orig_shapes_json`` cropping.
- Per-expert ragged 3D MoE tensors (``.trellis_flat``, ``.expert_bpw_x2``, ``.expert_codebook_id``).
- Auxiliary passthrough formats: ``int8_gs64``, ``nf4_gs64`` (PLE/MTP), ``F8_E4M3`` FP8 (PLE scalar
  ``.weight_scale`` or general blockwise/per-channel/UE8M0 passthrough scales), and plain tensors
  (preserving integer/bool dtypes).

Third-party attribution (Apache License 2.0, Section 4(d)):
Selected tile bit-packing and kernel architecture patterns used in UTQ —
specifically the TILE_32x8 tail-biting bpw_x2 lane bit-offset geometry and
the orthonormal Sylvester FWHT-128 butterfly — are adapted from or informed by
TensorFold, distributed under the Apache License, Version 2.0.

In compliance with Section 4(d) of the Apache License, Version 2.0, the original
TensorFold NOTICE file is preserved verbatim below:

---
TensorFold
Copyright 2026 TensorFold contributors
https://github.com/ashhart/TensorFold

TensorFold is licensed under the Apache License, Version 2.0 (LICENSE) from 0.6.0.
Releases up to 0.5.0 were MIT-licensed, and code written before 0.6.0 keeps its
MIT notice in LICENSES/MIT.txt. Third-party code and its licenses are listed in
THIRD_PARTY_NOTICES.md.
---
"""
from __future__ import annotations

import array
import functools
import hashlib
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from ..inspect_quant import (
    SAFETENSOR_DTYPE_BYTES,
    TensorInfo,
    build_autopsy_report,
    classify_tensor_module,
    extract_layer_index,
    local_files,
    select_safetensors,
)
from .base import EVAL_BACKEND_DEQUANT_REF, AdapterSpec, QuantAdapter

UTQ_MUL_CONST = 0x6B859E4D
UTQ_MAX_READER_VERSION = 1
UTQ_AUX_GROUP_SIZE = 64
UTQ_KNOWN_FEATURES: frozenset[str] = frozenset({
    "lsb_ring", "packed_1bit_u32_signs", "embedding", "tied_weights",
    "rate_1p0", "per_expert_bpw", "int8_gs64", "nf4_ple_gs64", "nf4_mtp_gs64",
})
# cb_id -> (name, half_size, hash_shift, pinned_sha256) from utq.v1 spec/luts.sha256
UTQ_CB_SPECS: dict[int, tuple[str, int, int, str]] = {
    0: ("gauss128_i8", 64, 25, "aa6c06926a77149c7b67b85133a65713c8d2236701877be30701b06b589a43e9"),
    1: ("gauss512_i8", 256, 23, "78d6360ee930903895b2d4951be44af853634b3cb0123cd5ba91257684a27b79"),
    2: ("gauss1024_i8", 512, 22, "2dc4ad45759e26f61077cff63e76155ccb91b79e3a8b284a8b5dc4e0c46a6fee"),
}
_NF4_LUT_F32: tuple[float, ...] = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)
_FOREIGN_QUANT_SUFFIXES = (".suh", ".svh", ".qweight", ".qzeros", ".g_idx")
_UTQ_PART_SUFFIXES = (
    ".trellis", ".trellis_flat", ".scales", ".signs",
    ".expert_bpw_x2", ".expert_codebook_id", ".expert_offsets",
)
_FLOAT_SCALE_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32"})
_FP8_PASSTHROUGH_SCALE_DTYPES: frozenset[str] = frozenset({"F16", "BF16", "F32", "U8", "F8_E8M0"})
_FP8_PASSTHROUGH_SCALE_SUFFIXES: tuple[str, ...] = (".weight_scale_inv", ".weight_scale", ".scale_inv", ".scale")
_FP8_ALT_SCALE_SUFFIXES: tuple[str, ...] = ("_weight_scale_inv", "_weight_scale", "_scale_inv")
_STRICT_ORPHAN_SCALE_SUFFIXES: tuple[str, ...] = (
    ".weight_scale_inv", ".weight_scale", ".weight_scale_2", ".scale_inv", ".scale",
    "_weight_scale_inv", "_weight_scale",
)
_PLE_NGRAM_RX = re.compile(r"(?:^|[._])ngram_embedding(?:$|[._])")
_HEX64_RE = re.compile(r"[0-9a-fA-F]{64}")
_VISUAL_COMPONENTS: frozenset[str] = frozenset({
    "visual", "vision", "vision_tower", "vision_model", "aligner",
    "mm_projector", "multi_modal_projector", "embed_vision",
})
_MOE_EXPERT_LAYOUTS: tuple[tuple[str, str, str, str], ...] = (
    (".mlp.experts", "gate_proj.weight", "up_proj.weight", "down_proj.weight"),
    (".ffn.experts", "w1.weight", "w3.weight", "w2.weight"),
    (".block_sparse_moe.experts", "w1.weight", "w3.weight", "w2.weight"),
)
_HAD128_INV = 1.0 / math.sqrt(128.0)


def _norm_ppf(p: float) -> float:
    """Acklam rational inverse normal CDF matching the ``utq.v1`` spec bit-for-bit."""
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.357751867269, -30.66479806614716, 2.506628277459239)
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572)
    c = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


@functools.lru_cache(maxsize=3)
def build_utq_signed_i8_lut(cb_id: int) -> bytes:
    """Build and SHA-256 verify the canonical ``utq.v1`` signed ``int8`` codebook bytes."""
    if cb_id not in UTQ_CB_SPECS:
        raise ValueError(f"Unsupported UTQ codebook_id={cb_id!r}; expected one of {sorted(UTQ_CB_SPECS)}")
    _, half, _, expected_sha = UTQ_CB_SPECS[cb_id]
    full = half * 2
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    raw = []
    for j in range(half):
        z0 = 0.0 if j == 0 else _norm_ppf(0.5 + j / float(full))
        phi0 = inv_sqrt2pi * math.exp(-0.5 * z0 * z0)
        phi1 = 0.0 if j == half - 1 else inv_sqrt2pi * math.exp(-0.5 * (_norm_ppf(0.5 + (j + 1) / float(full)) ** 2))
        raw.append(float(full) * (phi0 - phi1))
    top = raw[-1]
    pos = [max(1, min(127, int(round(127.0 * r / top)))) for r in raw]
    lut_bytes = array.array("b", pos + [-m for m in pos]).tobytes()
    got_sha = hashlib.sha256(lut_bytes).hexdigest()
    if got_sha != expected_sha:
        raise RuntimeError(f"UTQ codebook {cb_id} SHA-256 drift: got {got_sha}, expected {expected_sha}")
    return lut_bytes


@functools.lru_cache(maxsize=1)
def _hadamard_128_cpu_f32() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h * _HAD128_INV).to(torch.float32).contiguous()


def _valid_rate_cb(rate_x2: int, cb_id: int) -> bool:
    return 2 <= rate_x2 <= 12 and ((cb_id == 0) if rate_x2 <= 7 else (cb_id in (1, 2)))


def _as_u32_tensor(x: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(x, np.ndarray):
        arr = np.ascontiguousarray(x, dtype="<u4")
        return torch.from_numpy(arr.view(np.int32).copy()).to(device=device, dtype=torch.int64) & 0xFFFFFFFF
    return x.to(device=device, dtype=torch.int64) & 0xFFFFFFFF


def _as_u8_1d_list(x: np.ndarray | torch.Tensor, name: str) -> list[int]:
    if isinstance(x, torch.Tensor):
        if x.dtype != torch.uint8 or x.ndim != 1:
            raise ValueError(f"{name} must be 1D U8 [E], got ({x.dtype}, {tuple(x.shape)})")
        return x.detach().cpu().to(torch.int64).tolist()
    arr = np.asarray(x)
    if arr.dtype != np.uint8 or arr.ndim != 1:
        raise ValueError(f"{name} must be 1D U8 [E], got ({arr.dtype}, {arr.shape})")
    return arr.astype(np.int64).tolist()


def _strict_int(raw: Any, label: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{label}: boolean {raw!r} is not a valid integer")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        return int(raw.strip(), 10)
    raise ValueError(f"{label}: invalid integer {raw!r}")


def _validate_orig_shape(orig: Any, padded_shape: tuple[int, ...], label: str) -> None:
    if not isinstance(orig, (list, tuple)) or len(orig) != len(padded_shape):
        raise ValueError(f"{label}: orig_shape {orig!r} rank mismatch vs padded {list(padded_shape)}")
    for i, (od, pd) in enumerate(zip(orig, padded_shape)):
        if isinstance(od, bool) or not isinstance(od, int) or od <= 0 or od > pd:
            raise ValueError(f"{label}: orig_shape[{i}]={od!r} out of range 1..{pd}")
    if len(padded_shape) == 3 and orig[0] != padded_shape[0]:
        raise ValueError(f"{label}: MoE orig_shape[0]={orig[0]} != E={padded_shape[0]}")


def unpack_utq_signs(signs_u32: np.ndarray | torch.Tensor, device: torch.device | str = "cpu") -> torch.Tensor:
    """Unpack 1-bit ``U32`` Rademacher signs (bit==1 -> -1.0, bit==0 -> +1.0) to FP32 ``[..., K]``."""
    dev = torch.device(device)
    u = _as_u32_tensor(signs_u32, dev)
    bits = (u.unsqueeze(-1) >> torch.arange(32, device=dev, dtype=torch.int64)) & 1
    return torch.where(bits == 1, -1.0, 1.0).to(torch.float32).reshape(*u.shape[:-1], u.shape[-1] * 32)


def dequant_utq_trellis(
    trellis_u32: np.ndarray | torch.Tensor,
    scales_f32: np.ndarray | torch.Tensor,
    signs_u32: np.ndarray | torch.Tensor,
    cb_id: int,
    *,
    orig_shape: list[int] | tuple[int, ...] | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    chunk_experts: int = 32,
) -> torch.Tensor:
    """Dequantize a ``utq.v1`` trellis tensor (``[N/32, K/8, 4*r]`` or ``[E, N/32, K/8, 4*r]``)."""
    dev = torch.device(device)
    tw_raw = _as_u32_tensor(trellis_u32, dev)
    sr_raw = (
        torch.from_numpy(np.ascontiguousarray(scales_f32, dtype="<f4")).to(dev)
        if isinstance(scales_f32, np.ndarray)
        else scales_f32.to(device=dev, dtype=torch.float32)
    )
    su_raw = _as_u32_tensor(signs_u32, dev)
    is_dense = tw_raw.ndim == 3
    tw, sr = (tw_raw.unsqueeze(0), sr_raw.unsqueeze(0)) if is_dense else (tw_raw, sr_raw)
    if tw.ndim != 4:
        raise ValueError(f"Expected 3D or 4D UTQ trellis tensor, got shape {tuple(tw_raw.shape)}")
    e_all, n_rt, n_cb, nwords = tw.shape
    if nwords % 4 != 0 or not (8 <= nwords <= 48):
        raise ValueError(f"Invalid UTQ trellis nwords={nwords} (expected multiple of 4 in 8..48)")
    rate_x2 = nwords // 4
    if not _valid_rate_cb(rate_x2, cb_id):
        raise ValueError(f"Invalid UTQ (bpw_x2={rate_x2}, codebook_id={cb_id}) pairing")
    n_dim, k_dim = n_rt * 32, n_cb * 8
    if sr.shape != (e_all, n_dim):
        raise ValueError(f"UTQ scales shape {tuple(sr_raw.shape)} mismatch for E={e_all}, N={n_dim}")
    if su_raw.ndim not in (1, 2) or su_raw.shape[-1] * 32 != k_dim or (su_raw.ndim == 2 and su_raw.shape[0] != e_all):
        raise ValueError(f"UTQ signs shape {tuple(su_raw.shape)} incompatible with E={e_all}, K={k_dim}")
    if k_dim % 128 != 0:
        raise ValueError(f"UTQ padded K={k_dim} must be a multiple of 128")
    if orig_shape is not None:
        _validate_orig_shape(orig_shape, (n_dim, k_dim) if is_dense else (e_all, n_dim, k_dim), "trellis")
    if (not is_dense) and chunk_experts > 0 and e_all > chunk_experts:
        e_lim = int(orig_shape[0]) if orig_shape is not None else e_all
        n_lim = int(orig_shape[1]) if orig_shape is not None else n_dim
        k_lim = int(orig_shape[2]) if orig_shape is not None else k_dim
        out = torch.empty((e_lim, n_lim, k_lim), dtype=dtype, device=dev)
        for e0 in range(0, e_lim, chunk_experts):
            e1 = min(e0 + chunk_experts, e_lim)
            out[e0:e1] = dequant_utq_trellis(
                tw[e0:e1], sr[e0:e1], su_raw[e0:e1] if su_raw.ndim == 2 else su_raw, cb_id,
                orig_shape=(e1 - e0, n_lim, k_lim), device=dev, dtype=dtype, chunk_experts=0,
            )
        return out
    k_even, k_odd = rate_x2 >> 1, (rate_x2 + 1) >> 1
    tw_ring = torch.cat([tw[..., -1:], tw, torch.zeros((e_all, n_rt, n_cb, 2), dtype=torch.int64, device=dev)], dim=-1)
    b0 = 16 + 4 * torch.arange(32, device=dev, dtype=torch.int64) * rate_x2 + k_even
    widx, off = b0 >> 5, b0 & 31
    t0, t1, t2 = tw_ring[..., widx], tw_ring[..., widx + 1], tw_ring[..., widx + 2]
    rsh_mask = (1 << (32 - off)) - 1
    lo32 = torch.where(off == 0, t0, ((t0 >> off) & rsh_mask) | ((t1 << (32 - off)) & 0xFFFFFFFF))
    hi32 = torch.where(off == 0, t1, ((t1 >> off) & rsh_mask) | ((t2 << (32 - off)) & 0xFFFFFFFF))
    states_list = []
    for pair in range(4):
        for sh in (pair * rate_x2, pair * rate_x2 + k_odd):
            if sh + 16 <= 32:
                st = (lo32 >> sh) & 0xFFFF
            elif sh >= 32:
                st = (hi32 >> (sh - 32)) & 0xFFFF
            else:
                st = ((lo32 >> sh) | (hi32 << (32 - sh))) & 0xFFFF
            states_list.append(st)
    states = torch.stack(states_list, dim=-1).permute(0, 1, 3, 2, 4).reshape(e_all, n_dim, k_dim)
    lut_arr = array.array("b")
    lut_arr.frombytes(build_utq_signed_i8_lut(cb_id))
    lut_f32 = torch.tensor(list(lut_arr), dtype=torch.float32, device=dev) * (1.0 / 128.0)
    idx = ((states * UTQ_MUL_CONST) & 0xFFFFFFFF) >> UTQ_CB_SPECS[cb_id][2]
    w_rot = lut_f32[idx] * sr.unsqueeze(-1)
    w_orig = torch.matmul(
        w_rot.reshape(-1, k_dim // 128, 128), _hadamard_128_cpu_f32().to(device=dev)
    ).reshape(e_all, n_dim, k_dim)
    su_f32 = unpack_utq_signs(su_raw, dev)
    w_orig = w_orig * (su_f32.view(1, 1, k_dim) if su_f32.ndim == 1 else su_f32.unsqueeze(1))
    if is_dense:
        w_orig = w_orig.squeeze(0)
        if orig_shape is not None:
            w_orig = w_orig[: int(orig_shape[0]), : int(orig_shape[1])]
    elif orig_shape is not None:
        w_orig = w_orig[: int(orig_shape[0]), : int(orig_shape[1]), : int(orig_shape[2])]
    return w_orig.to(dtype=dtype).contiguous()


def dequant_utq_trellis_flat(
    trellis_flat_u32: np.ndarray | torch.Tensor,
    scales_f32: np.ndarray | torch.Tensor,
    signs_u32: np.ndarray | torch.Tensor,
    expert_bpw_x2: np.ndarray | torch.Tensor,
    expert_codebook_id: np.ndarray | torch.Tensor,
    *,
    orig_shape: list[int] | tuple[int, ...] | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a ragged per-expert ``utq.v1`` ``.trellis_flat`` MoE tensor."""
    dev = torch.device(device)
    tf = _as_u32_tensor(trellis_flat_u32, dev).reshape(-1)
    sr = (
        torch.from_numpy(np.ascontiguousarray(scales_f32, dtype="<f4")).to(dev)
        if isinstance(scales_f32, np.ndarray)
        else scales_f32.to(device=dev, dtype=torch.float32)
    )
    su = _as_u32_tensor(signs_u32, dev)
    rates = _as_u8_1d_list(expert_bpw_x2, "expert_bpw_x2")
    cbs = _as_u8_1d_list(expert_codebook_id, "expert_codebook_id")
    if sr.ndim != 2 or int(sr.shape[0]) <= 0 or int(sr.shape[1]) <= 0 or int(sr.shape[1]) % 32 != 0:
        raise ValueError(f"Invalid trellis_flat scales shape {tuple(sr.shape)}")
    e_dim, n_dim = int(sr.shape[0]), int(sr.shape[1])
    if len(rates) != e_dim or len(cbs) != e_dim:
        raise ValueError(f"expert_bpw_x2/expert_codebook_id length mismatch with E={e_dim}")
    k_dim = int(su.shape[-1]) * 32
    if k_dim <= 0 or k_dim % 128 != 0 or su.ndim not in (1, 2) or (su.ndim == 2 and su.shape[0] != e_dim):
        raise ValueError(f"UTQ trellis_flat signs shape {tuple(su.shape)} incompatible with E={e_dim}, K={k_dim}")
    if orig_shape is not None:
        _validate_orig_shape(orig_shape, (e_dim, n_dim, k_dim), "trellis_flat")
    n_rt, n_cb = n_dim // 32, k_dim // 8
    exp_orig = (int(orig_shape[1]), int(orig_shape[2])) if (orig_shape is not None and len(orig_shape) == 3) else None
    off = 0
    parts: list[torch.Tensor] = []
    for e in range(e_dim):
        rx2, cid = int(rates[e]), int(cbs[e])
        if not _valid_rate_cb(rx2, cid):
            raise ValueError(f"Expert {e}: invalid UTQ (bpw_x2={rx2}, codebook_id={cid}) pairing")
        ewords = n_rt * n_cb * (4 * rx2)
        if off + ewords > int(tf.numel()):
            raise ValueError(f"Truncated trellis_flat at expert {e}: need {off + ewords}, have {int(tf.numel())}")
        tw_e = tf[off : off + ewords].reshape(n_rt, n_cb, 4 * rx2)
        off += ewords
        parts.append(dequant_utq_trellis(
            tw_e, sr[e], su[e] if su.ndim == 2 else su, cid, orig_shape=exp_orig, device=dev, dtype=dtype
        ))
    if off != int(tf.numel()):
        raise ValueError(f"Unexpected trailing words in trellis_flat: consumed {off}, total {int(tf.numel())}")
    out = torch.stack(parts, dim=0)
    return (out[: int(orig_shape[0])] if orig_shape is not None and len(orig_shape) == 3 else out).contiguous()


def dequant_utq_int8_gs64(
    weight_i8: torch.Tensor, scale_f16: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize a symmetric group-64 ``int8_gs64`` tensor with ``F16`` ``.weight_scale``."""
    if weight_i8.dtype != torch.int8 or scale_f16.dtype != torch.float16:
        raise ValueError(f"int8_gs64 expects (int8, float16), got ({weight_i8.dtype}, {scale_f16.dtype})")
    if weight_i8.ndim != 2 or weight_i8.shape[-1] < UTQ_AUX_GROUP_SIZE or weight_i8.shape[-1] % UTQ_AUX_GROUP_SIZE:
        raise ValueError(f"int8_gs64 expects 2D [N, K] with K%64==0, got {tuple(weight_i8.shape)}")
    exp_sc = (int(weight_i8.shape[0]), int(weight_i8.shape[1]) // UTQ_AUX_GROUP_SIZE)
    if tuple(scale_f16.shape) != exp_sc:
        raise ValueError(f"int8_gs64 scale shape {tuple(scale_f16.shape)} != expected {exp_sc}")
    wf = weight_i8.to(torch.float32).reshape(*exp_sc, UTQ_AUX_GROUP_SIZE)
    return (wf * scale_f16.to(torch.float32).unsqueeze(-1)).reshape(weight_i8.shape).to(dtype=dtype)


def dequant_utq_nf4_gs64(
    packed_u8: torch.Tensor, scale_f16: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize a low-nibble-first ``U8`` NF4 group-64 tensor with ``F16`` ``.weight_scale``."""
    if packed_u8.dtype != torch.uint8 or scale_f16.dtype != torch.float16:
        raise ValueError(f"nf4_gs64 expects (uint8, float16), got ({packed_u8.dtype}, {scale_f16.dtype})")
    if packed_u8.ndim not in (2, 3) or packed_u8.shape[-1] < 32 or packed_u8.shape[-1] % 32:
        raise ValueError(f"nf4_gs64 expects 2D/3D U8 [..., K//2] with K%64==0, got {tuple(packed_u8.shape)}")
    lead = tuple(int(d) for d in packed_u8.shape[:-1])
    k_dim = int(packed_u8.shape[-1]) * 2
    ng = k_dim // UTQ_AUX_GROUP_SIZE
    if tuple(scale_f16.shape) != (*lead, ng):
        raise ValueError(f"nf4_gs64 scale shape {tuple(scale_f16.shape)} != expected {(*lead, ng)}")
    lut = torch.tensor(_NF4_LUT_F32, dtype=torch.float32, device=packed_u8.device)
    p = packed_u8.to(torch.int64)
    unpacked = torch.stack((lut[p & 0x0F], lut[(p >> 4) & 0x0F]), dim=-1).reshape(*lead, ng, UTQ_AUX_GROUP_SIZE)
    return (unpacked * scale_f16.to(torch.float32).unsqueeze(-1)).reshape(*lead, k_dim).to(dtype=dtype)


def _resolve_fp8_block_dim(dim: int, s_dim: int, hint: int | None, axis: str) -> int:
    if s_dim <= 0 or s_dim > dim:
        raise ValueError(f"Incompatible FP8 block scale {axis}={s_dim} for dim={dim}")
    if s_dim == dim:
        return 1
    if hint is not None:
        if hint <= 0 or (dim + hint - 1) // hint != s_dim:
            raise ValueError(f"FP8 scale {axis}={s_dim} does not match explicit block size {hint} for dim={dim}")
        return int(hint)
    if dim % s_dim == 0:
        cand = dim // s_dim
        if cand > 0 and (cand & (cand - 1)) == 0:
            return cand
    raise ValueError(
        f"Ambiguous FP8 block scale {axis}={s_dim} for dim={dim} without explicit weight_block_size"
    )


def dequant_utq_fp8_passthrough(
    weight_fp8: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_shape: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize an ``F8_E4M3`` passthrough tensor with scalar, per-channel, or blockwise/UE8M0 scales."""
    wf = weight_fp8.to(torch.float32)
    e8m0_dt = getattr(torch, "float8_e8m0fnu", None)
    if scale.dtype == torch.uint8 or (e8m0_dt is not None and scale.dtype == e8m0_dt):
        u8 = scale.view(torch.uint8).to(device=wf.device)
        if bool((u8 == 255).any()):
            raise ValueError("Invalid UE8M0 scale value 255 (NaN)")
        sf = torch.pow(2.0, u8.to(torch.float32) - 127.0)
    else:
        sf = scale.to(device=wf.device, dtype=torch.float32)
    if sf.ndim == 0 or int(sf.numel()) == 1:
        return (wf * sf.reshape(())).to(dtype=dtype)
    if sf.shape == wf.shape:
        return (wf * sf).to(dtype=dtype)
    if wf.ndim not in (2, 3):
        raise ValueError(f"Unsupported FP8 passthrough rank {wf.ndim} for shape {tuple(wf.shape)}")
    rows, cols = int(wf.shape[-2]), int(wf.shape[-1])
    if wf.ndim == 2 and sf.ndim == 1:
        if int(sf.shape[0]) == rows:
            return (wf * sf.unsqueeze(-1)).to(dtype=dtype)
        if int(sf.shape[0]) == cols:
            return (wf * sf.unsqueeze(0)).to(dtype=dtype)
        raise ValueError(f"Incompatible 1D FP8 scale shape {tuple(sf.shape)} for weight {tuple(wf.shape)}")
    if sf.shape == wf.shape[:-1]:
        return (wf * sf.unsqueeze(-1)).to(dtype=dtype)
    if sf.shape == (*wf.shape[:-1], 1) or sf.shape == (*wf.shape[:-2], 1, cols) or sf.shape == (*wf.shape[:-2], 1, 1):
        return (wf * sf).to(dtype=dtype)
    if sf.ndim == wf.ndim and sf.shape[:-2] == wf.shape[:-2]:
        sr, sc = int(sf.shape[-2]), int(sf.shape[-1])
        bo_hint, bi_hint = (int(block_shape[0]), int(block_shape[1])) if block_shape is not None else (None, None)
        br = _resolve_fp8_block_dim(rows, sr, bo_hint, "rows")
        bc = _resolve_fp8_block_dim(cols, sc, bi_hint, "cols")
        sf_exp = sf.repeat_interleave(br, dim=-2)[..., :rows, :].repeat_interleave(bc, dim=-1)[..., :cols]
        return (wf * sf_exp).to(dtype=dtype)
    raise ValueError(f"Incompatible FP8 scale shape {tuple(sf.shape)} for weight {tuple(wf.shape)}")


def _read_shard_metadata(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            return {}
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > 256 * 1024 * 1024:
            return {}
        meta = json.loads(f.read(hdr_len).decode("utf-8")).get("__metadata__")
    return meta if isinstance(meta, dict) else {}


def _is_utq_meta(meta: dict[str, Any]) -> bool:
    if "schema_version" in meta and meta["schema_version"] != "utq.v1":
        return False
    if "format" in meta and meta["format"] not in ("utq.v1", "pt"):
        return False
    if meta.get("schema_version") == "utq.v1" or meta.get("format") == "utq.v1":
        return True
    try:
        return meta.get("bit_order") == "lsb_ring" and int(str(meta.get("mul_const", "")), 0) == UTQ_MUL_CONST
    except (TypeError, ValueError):
        return False


def _parse_json_dict(raw_str: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw_str, str):
        raise ValueError(f"{label}: expected JSON object string")
    try:
        obj = json.loads(raw_str)
    except Exception as exc:
        raise ValueError(f"{label}: invalid JSON ({exc})") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{label}: expected JSON object, got {type(obj).__name__}")
    return obj


def _sha256_file(path: Path, cache: dict[Path, str] | None = None) -> str:
    key = path.resolve()
    if cache is not None and key in cache:
        return cache[key]
    with key.open("rb") as fh:
        if hasattr(hashlib, "file_digest"):
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        else:
            h = hashlib.sha256()
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
            digest = h.hexdigest()
    if cache is not None:
        cache[key] = digest
    return digest


def _check_safe_rel_path(ckpt_dir: Path, rel: Any, label: str) -> None:
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel or rel.startswith("/"):
        raise ValueError(f"{label}: unsafe shard path {rel!r}")
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"{label}: unsafe relative shard path {rel!r}")
    root = ckpt_dir.resolve()
    target = (root / p).resolve()
    try:
        target.relative_to(root)
        return
    except ValueError:
        pass
    # Allow Hugging Face Hub snapshot_download() symlinks:
    # - Per-repo cache:   <repo_cache>/snapshots/<rev>/[sub/]<file> -> ../../[../]blobs/<sha>
    # - Shared hub blobs: <hub_cache>/models--*/snapshots/<rev>/[sub/]<file>
    #                     -> ../../blobs/<etag> -> <hub_cache>/blobs/<xx>/<sha>
    for anc in root.parents:
        if anc.name == "snapshots":
            repo_cache = anc.parent
            blob_roots = [repo_cache / "blobs"]
            if repo_cache.name.startswith(("models--", "datasets--", "spaces--")):
                blob_roots.append(repo_cache.parent / "blobs")
            for blobs_raw in blob_roots:
                if blobs_raw.is_dir() and not blobs_raw.is_symlink():
                    blobs_dir = blobs_raw.resolve()
                    try:
                        target.relative_to(blobs_dir)
                    except ValueError:
                        continue
                    if target != blobs_dir and target.is_file():
                        return
            break
    raise ValueError(f"{label}: shard path {rel!r} escapes checkpoint root")


def _check_features(feats: Any, label: str) -> list[str]:
    if not isinstance(feats, list) or not all(isinstance(f, str) for f in feats):
        raise ValueError(f"{label}: required features must be a list of strings")
    bad = [f for f in feats if f not in UTQ_KNOWN_FEATURES]
    if bad:
        raise ValueError(f"{label}: unsupported required features: {bad!r}")
    return list(feats)


def _extract_fp8_block_shape(hf_cfg: dict[str, Any] | None) -> tuple[int, int] | None:
    if isinstance(hf_cfg, dict):
        qcfg = hf_cfg.get("quantization_config")
        for sub in (qcfg, hf_cfg):
            if isinstance(sub, dict) and "weight_block_size" in sub and sub["weight_block_size"] is not None:
                blk = sub["weight_block_size"]
                if (
                    isinstance(blk, (list, tuple))
                    and len(blk) == 2
                    and all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in blk)
                ):
                    return (int(blk[0]), int(blk[1]))
                raise ValueError(f"config.json: invalid weight_block_size={blk!r} (expected two positive ints)")
    return None


def _validate_utq_config(
    ckpt_dir: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, tuple[int, int] | None]:
    cfg: dict[str, Any] | None = None
    cfg_path = ckpt_dir / "utq_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("utq_config.json: root must be a JSON object")
        sv = cfg.get("schema_version") or cfg.get("format")
        if sv != "utq.v1" or ("format" in cfg and cfg["format"] != "utq.v1"):
            raise ValueError("utq_config.json: unsupported schema_version/format (expected 'utq.v1')")
        if "min_reader_version" not in cfg:
            raise ValueError("utq_config.json: missing required min_reader_version")
        mv = _strict_int(cfg["min_reader_version"], "utq_config.json:min_reader_version")
        if not (1 <= mv <= UTQ_MAX_READER_VERSION):
            raise ValueError(f"utq_config.json: unsupported min_reader_version={cfg.get('min_reader_version')!r}")
        if cfg.get("packaging_mode") not in (None, "complete"):
            raise ValueError(
                f"utq_config.json: unsupported packaging_mode={cfg.get('packaging_mode')!r}; "
                "overlay requires base tensors"
            )
        if "required_features" in cfg:
            _check_features(cfg["required_features"], "utq_config.json")
        mc = cfg.get("mul_const")
        try:
            mc_ok = mc is not None and not isinstance(mc, bool) and int(str(mc), 0) == UTQ_MUL_CONST
        except ValueError:
            mc_ok = False
        if not mc_ok:
            raise ValueError(f"utq_config.json: invalid mul_const={mc!r}")
        if (cfg.get("bit_order") != "lsb_ring" or cfg.get("tile_shape") != "32x8"
                or cfg.get("signs_dtype") != "packed_1bit_u32"):
            raise ValueError("utq_config.json: invalid bit_order, tile_shape, or signs_dtype")
        hb = cfg.get("hadamard_block")
        if isinstance(hb, bool) or hb != 128 or cfg.get("rot_out") is not False or cfg.get("tail_bite") is not True:
            raise ValueError("utq_config.json: invalid hadamard_block, rot_out, or tail_bite")
        if "scale_factor" in cfg:
            sf = cfg["scale_factor"]
            if isinstance(sf, bool) or not isinstance(sf, (int, float)) or float(sf) != 128.0:
                raise ValueError(f"utq_config.json: invalid scale_factor={sf!r}")
        if "tensors" in cfg and cfg["tensors"] is not None:
            if not isinstance(cfg["tensors"], dict):
                raise ValueError("utq_config.json: tensors must be a JSON object")
            for tname, tinfo in cfg["tensors"].items():
                if isinstance(tinfo, dict) and "shard" in tinfo:
                    _check_safe_rel_path(ckpt_dir, tinfo["shard"], f"utq_config.json:tensors[{tname!r}].shard")
        if "layers" in cfg and cfg["layers"] is not None:
            if not isinstance(cfg["layers"], dict):
                raise ValueError("utq_config.json: layers must be a JSON object")
            for lkey, linfo in cfg["layers"].items():
                if isinstance(linfo, dict) and "shard" in linfo:
                    _check_safe_rel_path(ckpt_dir, linfo["shard"], f"utq_config.json:layers[{lkey!r}].shard")
        if "shard_sha256" in cfg:
            if not isinstance(cfg["shard_sha256"], dict):
                raise ValueError("utq_config.json: shard_sha256 must be a JSON object")
            for sp, digest in cfg["shard_sha256"].items():
                _check_safe_rel_path(ckpt_dir, sp, f"utq_config.json:shard_sha256[{sp!r}]")
                if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
                    raise ValueError(
                        f"utq_config.json:shard_sha256[{sp!r}]: expected 64-hex SHA-256 digest, got {digest!r}"
                    )
        if "passthrough_shards" in cfg and cfg["passthrough_shards"] is not None:
            if not isinstance(cfg["passthrough_shards"], list):
                raise ValueError("utq_config.json: passthrough_shards must be a JSON list")
            for i, sp in enumerate(cfg["passthrough_shards"]):
                _check_safe_rel_path(ckpt_dir, sp, f"utq_config.json:passthrough_shards[{i}]")
    idx_path = ckpt_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        if not isinstance(idx_obj, dict):
            raise ValueError("model.safetensors.index.json: root must be a JSON object")
        if "weight_map" in idx_obj:
            wmap = idx_obj["weight_map"]
            if not isinstance(wmap, dict):
                raise ValueError("model.safetensors.index.json: weight_map must be a JSON object")
            for tname, sp in wmap.items():
                _check_safe_rel_path(ckpt_dir, sp, f"model.safetensors.index.json:weight_map[{tname!r}]")
    qcfg: dict[str, Any] | None = None
    hf_cfg: dict[str, Any] | None = None
    hf_cfg_path = ckpt_dir / "config.json"
    if hf_cfg_path.is_file():
        raw_hf_cfg = json.loads(hf_cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw_hf_cfg, dict):
            hf_cfg = raw_hf_cfg
            cand = hf_cfg.get("quantization_config")
            if isinstance(cand, dict):
                if cand.get("packaging_mode") not in (None, "complete"):
                    raise ValueError(
                        f"config.json: unsupported packaging_mode={cand.get('packaging_mode')!r}; "
                        "overlay requires base tensors"
                    )
                if (
                    str(cand.get("quant_method") or "").lower() == "utq"
                    or str(cand.get("format") or "").lower() == "utq.v1"
                ):
                    qcfg = cand
                    if "min_reader_version" in qcfg:
                        mv = _strict_int(qcfg["min_reader_version"], "config.json:quantization_config.min_reader_version")
                        if not (1 <= mv <= UTQ_MAX_READER_VERSION):
                            raise ValueError(f"config.json: unsupported min_reader_version={mv}")
                    if "required_features" in qcfg:
                        _check_features(qcfg["required_features"], "config.json:quantization_config")
    return cfg, qcfg, _extract_fp8_block_shape(hf_cfg)


def _validate_utq_shard_meta(meta: dict[str, Any], sname: str, *, has_rect: bool, has_flat: bool) -> list[str]:
    if "schema_version" in meta and meta["schema_version"] != "utq.v1":
        raise ValueError(f"{sname}: conflicting schema_version={meta['schema_version']!r}")
    if has_flat and "schema_version" not in meta:
        raise ValueError(f"{sname}: .trellis_flat requires schema_version='utq.v1'")
    if "format" in meta and meta["format"] != "utq.v1":
        raise ValueError(f"{sname}: conflicting format={meta['format']!r}")
    if has_flat and "min_reader_version" not in meta:
        raise ValueError(f"{sname}: .trellis_flat requires min_reader_version")
    if "min_reader_version" in meta:
        mv = _strict_int(meta["min_reader_version"], f"{sname}:min_reader_version")
        if not (1 <= mv <= UTQ_MAX_READER_VERSION):
            raise ValueError(f"{sname}: unsupported min_reader_version={mv}")
    if "required_features_json" in meta:
        try:
            raw_feats = json.loads(meta["required_features_json"])
        except Exception as exc:
            raise ValueError(f"{sname}: invalid required_features_json ({exc})") from exc
        feats = _check_features(raw_feats, sname)
    else:
        feats = []
    if has_flat and "per_expert_bpw" not in feats:
        raise ValueError(f"{sname}: .trellis_flat requires 'per_expert_bpw' in required_features_json")
    try:
        mc_val = int(str(meta.get("mul_const", "")), 0)
    except ValueError:
        mc_val = -1
    if mc_val != UTQ_MUL_CONST or meta.get("bit_order") != "lsb_ring":
        raise ValueError(f"{sname}: invalid or missing mul_const/bit_order")
    if has_flat:
        if "codebook_id" in meta or ("codebook_map_json" in meta and not has_rect):
            raise ValueError(f"{sname}: scalar codebook_id and all-flat codebook_map_json are forbidden")
        if "bpw_x2" in meta or ("bpw_x2_map_json" in meta and not has_rect):
            raise ValueError(f"{sname}: scalar bpw_x2 and all-flat bpw_x2_map_json are forbidden")
        if has_rect and "codebook_map_json" not in meta:
            raise ValueError(f"{sname}: mixed shard requires codebook_map_json for rectangular prefixes")
    elif has_rect and "codebook_id" not in meta and "codebook_map_json" not in meta:
        raise ValueError(f"{sname}: missing codebook_id and codebook_map_json")
    if "rot_out" in meta and str(meta["rot_out"]).strip().lower() not in ("0", "false"):
        raise ValueError(f"{sname}: unsupported rot_out={meta['rot_out']!r}")
    if "tail_bite" in meta and str(meta["tail_bite"]).strip().lower() not in ("1", "true"):
        raise ValueError(f"{sname}: unsupported tail_bite={meta['tail_bite']!r}")
    if "signs_dtype" in meta and str(meta["signs_dtype"]).strip() != "packed_1bit_u32":
        raise ValueError(f"{sname}: unsupported signs_dtype={meta['signs_dtype']!r}")
    if "tile_shape" in meta and str(meta["tile_shape"]).strip() != "32x8":
        raise ValueError(f"{sname}: unsupported tile_shape={meta['tile_shape']!r}")
    if "hadamard_block" in meta and _strict_int(meta["hadamard_block"], f"{sname}:hadamard_block") != 128:
        raise ValueError(f"{sname}: unsupported hadamard_block={meta['hadamard_block']!r}")
    if "scale_factor" in meta:
        sf = float(str(meta["scale_factor"]))
        if not math.isfinite(sf) or sf != 128.0:
            raise ValueError(f"{sname}: unsupported scale_factor={meta['scale_factor']!r}")
    return feats


def _is_ple_ngram_key(name: str) -> bool:
    """True only for Qwen4-style N-gram PLE table paths (never matching ``engram_embedding`` or ``.ple.linear``)."""
    return bool(_PLE_NGRAM_RX.search(name.lower()))


def _is_ple_table_key(name: str) -> bool:
    """True only for host-RAM offloaded PLE (ngram_embedding) or Engram table tensors."""
    low = name.lower()
    if _is_ple_ngram_key(low):
        return True
    parts = low.split(".")
    for i, part in enumerate(parts):
        if part in ("engram_embed", "engram_embedding", "engram_table"):
            return True
        if part == "engram" and i + 1 < len(parts) and parts[i + 1] in ("embed", "table", "weight"):
            return True
    return False


def _is_visual_key(name: str) -> bool:
    parts = name.lower().split(".")
    return any(p in _VISUAL_COMPONENTS for p in parts)


def _is_mtp_key(name: str) -> bool:
    return name.startswith("mtp.") or ".mtp." in name or ".mtp_" in name


def _raw_tensor_nbytes(info: dict[str, Any], name: str = "") -> int:
    shape = info.get("shape")
    if shape is None:
        shape = ()
    if not isinstance(shape, (list, tuple)) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in shape):
        raise ValueError(f"Tensor {name!r}: invalid shape {shape!r}")
    dt = str(info.get("dtype") or "")
    dt_bytes = SAFETENSOR_DTYPE_BYTES.get(dt, 0)
    expected = int(math.prod(shape)) * dt_bytes if dt_bytes > 0 else None
    offs = info.get("data_offsets")
    if isinstance(offs, (list, tuple)) and len(offs) == 2:
        span = int(offs[1]) - int(offs[0])
        if span < 0:
            raise ValueError(f"Tensor {name!r}: negative data_offsets span {span}")
        if expected is not None and span != expected:
            raise ValueError(
                f"Tensor {name!r}: data_offsets span {span} != shape {list(shape)} * {dt_bytes} ({expected})"
            )
        return span
    return expected if expected is not None else 0


def _is_mlx_packed_layout(raw: dict[str, Any]) -> bool:
    return any(
        k.endswith(".biases") and f"{k[:-7]}.weight" in raw and f"{k[:-7]}.scales" in raw
        for k in raw
    )


def _has_utq_config_marker(ckpt_dir: Path) -> bool:
    if (ckpt_dir / "utq_config.json").is_file():
        try:
            ucfg = json.loads((ckpt_dir / "utq_config.json").read_text(encoding="utf-8"))
        except Exception:
            ucfg = {}
        if isinstance(ucfg, dict) and (ucfg.get("format") == "utq.v1" or ucfg.get("schema_version") == "utq.v1"):
            return True
    if (ckpt_dir / "config.json").is_file():
        try:
            qcfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8")).get("quantization_config")
        except Exception:
            qcfg = None
        if isinstance(qcfg, dict) and (
            str(qcfg.get("quant_method") or "").lower() == "utq"
            or str(qcfg.get("format") or "").lower() == "utq.v1"
        ):
            return True
    return False


def _selected_shards_and_index(
    ckpt_dir: Path, files: dict[str, Any], variant: str | None, *, check_index_path: bool = True
) -> tuple[list[str], str | None]:
    indexes = [p for p in files if p.endswith(".safetensors.index.json")]
    if indexes:
        if len(indexes) == 1:
            index = indexes[0]
        elif variant:
            exact = [p for p in indexes if p == variant or Path(p).stem == variant]
            matches = exact or [p for p in indexes if variant.lower() in p.lower()]
            if len(matches) != 1:
                return [], None
            index = matches[0]
        else:
            return [], None
        if check_index_path:
            _check_safe_rel_path(ckpt_dir, index, f"checkpoint index {index!r}")
        try:
            idx_obj = json.loads(Path(files[index]["full"]).read_text(encoding="utf-8"))
        except Exception as exc:
            if check_index_path:
                raise ValueError(f"{index}: invalid JSON ({exc})") from exc
            return [], index
        if not isinstance(idx_obj, dict):
            if check_index_path:
                raise ValueError(f"{index}: root must be a JSON object")
            return [], index
        wmap = idx_obj.get("weight_map")
        if not isinstance(wmap, dict):
            if check_index_path:
                raise ValueError(f"{index}: weight_map must be a JSON object")
            return [], index
        parent = Path(index).parent
        rel_shards: set[str] = set()
        for tname, f in wmap.items():
            if not isinstance(f, str):
                if check_index_path:
                    raise ValueError(f"{index}:weight_map[{tname!r}]: expected string shard path, got {f!r}")
                continue
            rel_shards.add(str(parent / f))
        return sorted(rel_shards), index
    paths = [p for p in files if p.endswith(".safetensors")]
    if variant:
        exact = [p for p in paths if p == variant or Path(p).stem == variant]
        paths = exact or [p for p in paths if variant.lower() in p.lower()]
    return sorted(paths), None


def _has_direct_safetensors(d: Path) -> bool:
    try:
        return any(f.suffix.lower() == ".safetensors" and f.is_file() for f in d.iterdir())
    except OSError:
        return False


def _variant_config_dirs(ckpt_dir: Path, rel_paths: Any, selected_index: str | None = None) -> list[Path]:
    """Return config directories nearest to selected shards up to ``ckpt_dir``, always including ``index_dir``."""
    rel_list = sorted(set(rel_paths))
    index_dir = (
        (ckpt_dir if Path(selected_index).parent == Path(".") else ckpt_dir / Path(selected_index).parent)
        if selected_index is not None else None
    )
    if not rel_list:
        return [index_dir] if (index_dir is not None and index_dir.is_dir()) else ([ckpt_dir] if ckpt_dir.is_dir() else [])
    seen: set[Path] = set()
    ordered: list[Path] = []
    for rp in rel_list:
        shard_dir = ckpt_dir if Path(rp).parent == Path(".") else (ckpt_dir / Path(rp).parent)
        cur = shard_dir
        while True:
            if cur != shard_dir and cur != index_dir and _has_direct_safetensors(cur):
                break
            if cur not in seen and cur.is_dir():
                seen.add(cur)
                ordered.append(cur)
            if cur == ckpt_dir or cur.parent == cur:
                break
            if (cur / "utq_config.json").is_file() and (index_dir is None or index_dir in seen):
                break
            cur = cur.parent
    if index_dir is not None and index_dir not in seen and index_dir.is_dir():
        ordered.append(index_dir)
    return ordered


def _inspect_utq_dir(
    ckpt_dir: Path, variant: str | None = None, *, check_paths_first: bool = False
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, dict[str, Any]], str | None]:
    files = local_files(ckpt_dir)
    sel_shards, sel_index = _selected_shards_and_index(ckpt_dir, files, variant, check_index_path=check_paths_first)
    if check_paths_first:
        for sname in sel_shards:
            _check_safe_rel_path(ckpt_dir, sname, f"checkpoint shard {sname!r}")
    raw, owners = select_safetensors(files, variant)
    if check_paths_first:
        for sname in sorted(set(owners.values())):
            _check_safe_rel_path(ckpt_dir, sname, f"checkpoint shard {sname!r}")
    shard_meta = {sname: _read_shard_metadata(Path(files[sname]["full"])) for sname in sorted(set(owners.values()))}
    return files, raw, owners, shard_meta, sel_index


def _is_utq_inventory(
    ckpt_dir: Path,
    raw: dict[str, Any],
    shard_meta: dict[str, dict[str, Any]],
    owners: dict[str, str] | None = None,
    selected_index: str | None = None,
) -> bool:
    if not raw or any(k.endswith(_FOREIGN_QUANT_SUFFIXES) for k in raw) or _is_mlx_packed_layout(raw):
        return False
    if any(_is_utq_meta(meta) for meta in shard_meta.values()):
        return True
    # Legacy EXL3 uses I16 .trellis with .su/.sv companions and no UTQ shard metadata; avoid hijacking
    # genuine legacy EXL3 on a stale utq_config.json while routing metadata-less UTQ/corrupt trellis shards
    # next to valid utq_config.json to UTQAdapter so they fail closed.
    trellis_keys = [k for k in raw if k.endswith(".trellis")]
    if (
        trellis_keys
        and not any(k.endswith(".trellis_flat") for k in raw)
        and all(str((raw[k] or {}).get("dtype") or "") == "I16" for k in trellis_keys)
        and any(f"{k[:-8]}.su" in raw or f"{k[:-8]}.sv" in raw for k in trellis_keys)
    ):
        return False
    cfg_dirs = (
        _variant_config_dirs(ckpt_dir, owners.values(), selected_index) if owners else [ckpt_dir]
    )
    shard_dirs = (
        {ckpt_dir if Path(s).parent == Path(".") else ckpt_dir / Path(s).parent for s in owners.values()}
        if owners else {ckpt_dir}
    )
    index_dir = (
        (ckpt_dir if Path(selected_index).parent == Path(".") else ckpt_dir / Path(selected_index).parent)
        if selected_index is not None else None
    )
    has_trellis = any(k.endswith((".trellis", ".trellis_flat")) for k in raw)
    for d in cfg_dirs:
        if not _has_utq_config_marker(d):
            continue
        if d in shard_dirs or d == index_dir or has_trellis:
            return True
    return False


def is_utq_checkpoint(ckpt_dir: Path | str, variant: str | None = None) -> bool:
    """True only for local folders carrying explicit ``utq.v1`` markers and no foreign packed tensors."""
    p = Path(ckpt_dir)
    if not p.is_dir():
        return False
    try:
        _, raw, owners, shard_meta, sel_index = _inspect_utq_dir(p, variant)
    except Exception:
        return False
    return _is_utq_inventory(p, raw, shard_meta, owners, sel_index)


def _open_utq_if_detected(
    ckpt_dir: Path | str,
    *,
    variant: str | None = None,
    kv_cache_dtype: str = "bf16",
    engram_dtype: str = "bf16",
    visibility: str = "public",
) -> UTQAdapter | None:
    p = Path(ckpt_dir)
    if not p.is_dir():
        return None
    try:
        inspected = _inspect_utq_dir(p, variant)
    except Exception:
        try:
            files = local_files(p)
            sel, sel_index = _selected_shards_and_index(p, files, variant, check_index_path=False)
            if any(_has_utq_config_marker(d) for d in _variant_config_dirs(p, sel, sel_index)):
                if sel_index is not None:
                    _check_safe_rel_path(p, sel_index, f"checkpoint index {sel_index!r}")
                for sname in sel:
                    _check_safe_rel_path(p, sname, f"checkpoint shard {sname!r}")
        except ValueError:
            raise
        except Exception:
            pass
        return None
    if not _is_utq_inventory(p, inspected[1], inspected[3], inspected[2], inspected[4]):
        return None
    return UTQAdapter(p, variant=variant, kv_cache_dtype=kv_cache_dtype,
                      engram_dtype=engram_dtype, visibility=visibility, _preinspected=inspected)


def _ple_table_dtype_label(ram_dtypes: set[str]) -> tuple[str, str]:
    if not ram_dtypes:
        return "none", ""
    known = {
        "NF4_GS64": ("nf4-gs64", "NF4"),
        "FP8_E4M3": ("fp8_e4m3", "FP8"),
        "INT8_GS64": ("int8-gs64", "INT8"),
        "BF16": ("bf16", "BF16"),
        "F16": ("fp16", "FP16"),
        "F32": ("fp32", "FP32"),
    }
    if len(ram_dtypes) > 1:
        return "mixed", "mixed"
    only = next(iter(ram_dtypes))
    if only in known:
        return known[only]
    return only.lower(), only


def _resolve_shard_signs(pfx: str, keys: set[str], signs_alias: dict[str, str], sname: str) -> str:
    sk = f"{pfx}.signs"
    if sk in keys and pfx in signs_alias and signs_alias[pfx] != sk:
        raise ValueError(f"{sname}: conflicting {sk} and signs_alias_json={signs_alias[pfx]!r}")
    if sk in keys:
        return sk
    if pfx in signs_alias:
        if signs_alias[pfx] not in keys:
            raise ValueError(f"{sname}: broken signs_alias for {pfx!r} -> {signs_alias[pfx]!r}")
        return signs_alias[pfx]
    raise ValueError(f"{sname}: missing .signs tensor or signs_alias for {pfx!r}")


def _validate_fp8_ple_scales(k: str, sc_k: str, all_keys: set[str], raw: dict[str, Any]) -> str:
    idx = k.find(".shard_")
    is_sharded = idx > 0
    root_pfx = k[:idx] if is_sharded else (k[:-7] if k.endswith(".weight") else k)
    global_sc = f"{root_pfx}.weight_scale"
    for ak in sorted(all_keys):
        if ak.startswith(f"{root_pfx}.") and ak.endswith((".weight_scale_inv", ".weight_scale_2")):
            raise ValueError(f"FP8 PLE {k!r}: unsupported competing scale {ak!r}")
    shard_sc_keys = sorted(
        ak for ak in all_keys if ak.startswith(f"{root_pfx}.shard_") and ak.endswith(".weight_scale")
    )
    shard_w_keys = sorted(ak for ak in all_keys if ak.startswith(f"{root_pfx}.shard_") and ak.endswith(".weight"))
    if is_sharded:
        if f"{root_pfx}.weight" in all_keys:
            raise ValueError(f"FP8 PLE {k!r}: competing unsharded table '{root_pfx}.weight'")
        for sk in shard_sc_keys:
            owner_w = sk[: -len(".weight_scale")] + ".weight"
            if owner_w not in all_keys or str(raw[owner_w].get("dtype") or "") != "F8_E4M3":
                raise ValueError(f"FP8 PLE {k!r}: unowned per-shard scale {sk!r}")
        if shard_sc_keys and global_sc in all_keys:
            raise ValueError(f"FP8 PLE {k!r}: competing per-shard and global weight_scale tensors")
        chosen = sc_k if shard_sc_keys else global_sc
        if chosen not in all_keys:
            raise ValueError(f"FP8 PLE {k!r}: missing scale {chosen!r}")
    else:
        if shard_sc_keys:
            raise ValueError(f"FP8 PLE {k!r}: unowned shard scale {shard_sc_keys[0]!r} on unsharded table")
        if shard_w_keys:
            raise ValueError(f"FP8 PLE {k!r}: competing sharded table {shard_w_keys[0]!r} on unsharded table")
        if sc_k not in all_keys:
            raise ValueError(f"FP8 PLE tensor {k!r} missing .weight_scale")
        chosen = sc_k
    sc_dt, sc_sh = str(raw[chosen].get("dtype") or ""), raw[chosen].get("shape")
    if sc_dt not in _FLOAT_SCALE_DTYPES:
        raise ValueError(f"FP8 PLE scale {chosen!r}: expected float dtype, got {sc_dt!r}")
    if not isinstance(sc_sh, list) or sc_sh not in ([], [1]):
        raise ValueError(f"FP8 PLE scale {chosen!r}: expected scalar shape [] or [1], got {sc_sh!r}")
    return chosen


class UTQAdapter(QuantAdapter):
    """Layer-streamed ``utq.v1`` safetensors adapter (trellis, ragged MoE, ``int8_gs64``, ``nf4_gs64``)."""

    format_name = "utq"

    def __init__(
        self,
        ckpt_dir: Path | str,
        *,
        variant: str | None = None,
        kv_cache_dtype: str = "bf16",
        engram_dtype: str = "bf16",
        visibility: str = "public",
        fuse_moe_experts: bool = False,
        verify_shard_sha256: bool = True,
        _preinspected: tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, dict[str, Any]], str | None] | None = None,
    ):
        self.ckpt_dir = Path(ckpt_dir)
        self._fuse_moe_experts = bool(fuse_moe_experts)
        if not self.ckpt_dir.is_dir():
            raise FileNotFoundError(f"UTQ checkpoint folder not found: {self.ckpt_dir}")
        if _preinspected is not None:
            files, raw, owners, shard_meta, sel_index = _preinspected
        else:
            try:
                files, raw, owners, shard_meta, sel_index = _inspect_utq_dir(
                    self.ckpt_dir, variant, check_paths_first=True
                )
            except ValueError:
                if variant is None and (self.ckpt_dir / "utq_config.json").is_file():
                    _validate_utq_config(self.ckpt_dir)
                raise
        if sel_index is not None:
            _check_safe_rel_path(self.ckpt_dir, sel_index, f"checkpoint index {sel_index!r}")
        for sname in sorted(set(owners.values())):
            _check_safe_rel_path(self.ckpt_dir, sname, f"checkpoint shard {sname!r}")
        if not _is_utq_inventory(self.ckpt_dir, raw, shard_meta, owners, sel_index):
            raise ValueError(f"Not a valid utq.v1 checkpoint directory: {self.ckpt_dir}")
        utq_cfgs: list[tuple[Path, dict[str, Any]]] = []
        hf_qcfgs: list[dict[str, Any]] = []
        fp8_blk: tuple[int, int] | None = None
        for cfg_dir in _variant_config_dirs(self.ckpt_dir, owners.values(), sel_index):
            sub_ucfg, sub_qcfg, sub_fp8 = _validate_utq_config(cfg_dir)
            if sub_ucfg is not None:
                utq_cfgs.append((cfg_dir, sub_ucfg))
            if sub_qcfg is not None:
                hf_qcfgs.append(sub_qcfg)
            if sub_fp8 is not None:
                if fp8_blk is not None and fp8_blk != sub_fp8:
                    raise ValueError(f"config.json: conflicting weight_block_size ({fp8_blk} vs {sub_fp8})")
                fp8_blk = sub_fp8
        self._fp8_block_shape = fp8_blk
        self._raw_to_shard = {k: str(files[n]["full"]) for k, n in owners.items()}
        self._raw_info = raw
        shard_keys: dict[str, set[str]] = {}
        for k, sname in owners.items():
            shard_keys.setdefault(sname, set()).add(k)
        self._logical: dict[str, dict[str, Any]] = {}
        consumed: set[str] = set()
        rate_hist: dict[str, int] = {}
        declared_features: set[str] = set()
        for _, ucfg in utq_cfgs:
            if isinstance(ucfg.get("required_features"), list):
                declared_features.update(ucfg["required_features"])
        for qcfg in hf_qcfgs:
            if isinstance(qcfg.get("required_features"), list):
                declared_features.update(qcfg["required_features"])
        n_trellis, n_ragged, has_any_flat = self._register_utq_projections(
            shard_keys, shard_meta, raw, owners, consumed, rate_hist, declared_features
        )
        for _, ucfg in utq_cfgs:
            if has_any_flat and "per_expert_bpw" not in (ucfg.get("required_features") or []):
                raise ValueError("utq_config.json: .trellis_flat requires 'per_expert_bpw' in required_features")
        for qcfg in hf_qcfgs:
            if has_any_flat and (
                qcfg.get("packaging_mode") == "complete" or "required_features" in qcfg
            ) and "per_expert_bpw" not in (qcfg.get("required_features") or []):
                raise ValueError("config.json: .trellis_flat requires 'per_expert_bpw' in required_features")
        n_int8, n_nf4, n_fp8_ple, n_fp8_pt = self._register_aux_and_plain(raw, owners, consumed, declared_features)
        self._moe_fused, self._moe_replaced_split = self._register_moe_aliases()
        if verify_shard_sha256:
            sha_cache: dict[Path, str] = {}
            for cfg_dir, ucfg in utq_cfgs:
                self._validate_shard_sha256(cfg_dir, ucfg, owners, files, sha_cache)
        for cfg_dir, ucfg in utq_cfgs:
            self._validate_manifest_tensors(cfg_dir, ucfg, owners)
        self._report = self._build_autopsy(files, raw, owners)
        super().__init__(AdapterSpec(
            source=self.ckpt_dir.name, format_name="utq", eval_backend=EVAL_BACKEND_DEQUANT_REF,
            variant=variant, kv_cache_dtype=kv_cache_dtype, engram_dtype=engram_dtype, visibility=visibility,
            extra={
                "n_trellis_tensors": n_trellis, "n_ragged_tensors": n_ragged,
                "n_int8_gs64": n_int8, "n_nf4_gs64": n_nf4, "n_fp8_ple": n_fp8_ple,
                "n_fp8_passthrough": n_fp8_pt,
                "n_fused_moe_aliases": len(self._moe_fused), "rates_bpw_histogram": dict(sorted(rate_hist.items())),
            },
        ))

    def _register_utq_projections(
        self,
        shard_keys: dict[str, set[str]],
        shard_meta: dict[str, dict[str, Any]],
        raw: dict[str, Any],
        owners: dict[str, str],
        consumed: set[str],
        rate_hist: dict[str, int],
        declared_features: set[str],
    ) -> tuple[int, int, bool]:
        n_trellis = n_ragged = 0
        has_any_flat = False
        for sname in sorted(shard_keys):
            keys = shard_keys[sname]
            t_keys = sorted(k for k in keys if k.endswith(".trellis"))
            f_keys = sorted(k for k in keys if k.endswith(".trellis_flat"))
            meta = shard_meta[sname]
            if not t_keys and not f_keys:
                aux_keys = ("schema_version", "min_reader_version", "required_features_json", "utq_role")
                if any(k in meta for k in aux_keys) or ("format" in meta and meta["format"] != "pt"):
                    if "schema_version" in meta and meta["schema_version"] != "utq.v1":
                        raise ValueError(f"{sname}: conflicting schema_version={meta['schema_version']!r}")
                    if "format" in meta and meta["format"] != "utq.v1":
                        raise ValueError(f"{sname}: conflicting format={meta['format']!r}")
                    if "min_reader_version" in meta:
                        mv = _strict_int(meta["min_reader_version"], f"{sname}:min_reader_version")
                        if not (1 <= mv <= UTQ_MAX_READER_VERSION):
                            raise ValueError(f"{sname}: unsupported min_reader_version={mv}")
                    if "required_features_json" in meta:
                        try:
                            raw_f = json.loads(meta["required_features_json"])
                        except Exception as exc:
                            raise ValueError(f"{sname}: invalid required_features_json ({exc})") from exc
                        declared_features.update(_check_features(raw_f, sname))
                continue
            t_pfxs = {k[:-8] for k in t_keys}
            f_pfxs = {k[:-13] for k in f_keys}
            dup = sorted(t_pfxs & f_pfxs)
            if dup:
                raise ValueError(f"{sname}: conflicting .trellis and .trellis_flat for {dup[0]!r}")
            has_rect, has_flat = bool(t_keys), bool(f_keys)
            has_any_flat = has_any_flat or has_flat
            declared_features.update(_validate_utq_shard_meta(meta, sname, has_rect=has_rect, has_flat=has_flat))

            signs_alias: dict[str, str] = {}
            if "signs_alias_json" in meta:
                for sk, sv in _parse_json_dict(meta["signs_alias_json"], f"{sname}:signs_alias_json").items():
                    if not isinstance(sv, str):
                        raise ValueError(f"{sname}:signs_alias_json[{sk!r}]: expected string target, got {sv!r}")
                    signs_alias[str(sk)] = sv
            orig_shapes = (
                _parse_json_dict(meta["orig_shapes_json"], f"{sname}:orig_shapes_json")
                if "orig_shapes_json" in meta else {}
            )
            default_cb = _strict_int(meta["codebook_id"], f"{sname}:codebook_id") if "codebook_id" in meta else None
            meta_rate = _strict_int(meta["bpw_x2"], f"{sname}:bpw_x2") if "bpw_x2" in meta else None
            cb_map: dict[str, int] | None = None
            if "codebook_map_json" in meta:
                cb_map = {}
                for ck, cv in _parse_json_dict(meta["codebook_map_json"], f"{sname}:codebook_map_json").items():
                    if str(ck) in f_pfxs or str(ck) not in t_pfxs:
                        raise ValueError(f"{sname}: invalid codebook_map_json key {ck!r}")
                    cb_map[str(ck)] = _strict_int(cv, f"{sname}:codebook_map_json[{ck!r}]")
            rate_map: dict[str, int] | None = None
            if "bpw_x2_map_json" in meta:
                rate_map = {}
                for rk, rv in _parse_json_dict(meta["bpw_x2_map_json"], f"{sname}:bpw_x2_map_json").items():
                    if str(rk) in f_pfxs or str(rk) not in t_pfxs:
                        raise ValueError(f"{sname}: invalid bpw_x2_map_json key {rk!r}")
                    rate_map[str(rk)] = _strict_int(rv, f"{sname}:bpw_x2_map_json[{rk!r}]")

            for tk in t_keys:
                pfx = tk[:-8]
                if f"{pfx}.weight" in owners:
                    raise ValueError(f"{sname}: conflicting plain and trellis tensors for {pfx!r}")
                t_sh = raw[tk]["shape"]
                if str(raw[tk].get("dtype") or "") != "U32" or len(t_sh) not in (3, 4):
                    raise ValueError(f"{sname}:{tk}: invalid trellis dtype/shape ({raw[tk].get('dtype')}, {t_sh})")
                n_rt, n_cb, nw = int(t_sh[-3]), int(t_sh[-2]), int(t_sh[-1])
                if (n_rt <= 0 or n_cb <= 0 or (len(t_sh) == 4 and int(t_sh[0]) <= 0)
                        or nw % 4 or not (8 <= nw <= 48) or (n_cb * 8) % 128):
                    raise ValueError(f"{sname}:{tk}: invalid trellis geometry {t_sh}")
                rx2 = nw // 4
                if len(t_sh) == 4:
                    e_dim = int(t_sh[0])
                    padded = (e_dim, n_rt * 32, n_cb * 8)
                    exp_sc = [e_dim, n_rt * 32]
                    valid_su = ([n_cb * 8 // 32], [e_dim, n_cb * 8 // 32])
                else:
                    padded, exp_sc, valid_su = (n_rt * 32, n_cb * 8), [n_rt * 32], ([n_cb * 8 // 32],)
                if pfx in orig_shapes:
                    _validate_orig_shape(orig_shapes[pfx], padded, f"{sname}:{pfx}")
                if ((meta_rate is not None and meta_rate != rx2)
                        or (rate_map is not None and pfx in rate_map and rate_map[pfx] != rx2)):
                    raise ValueError(f"{sname}:{pfx}: bpw_x2 contradicts trellis width {rx2}")
                sc_k = f"{pfx}.scales"
                if sc_k not in keys or str(raw[sc_k].get("dtype") or "") != "F32" or raw[sc_k]["shape"] != exp_sc:
                    raise ValueError(f"{sname}:{sc_k}: expected (F32, {exp_sc})")
                su_k = _resolve_shard_signs(pfx, keys, signs_alias, sname)
                if str(raw[su_k].get("dtype") or "") != "U32" or raw[su_k]["shape"] not in valid_su:
                    raise ValueError(f"{sname}:{su_k}: invalid signs dtype/shape")
                if cb_map is not None:
                    cid = cb_map.get(pfx)
                else:
                    cid = default_cb
                if cid is None or (default_cb is not None and cid != default_cb) or not _valid_rate_cb(rx2, cid):
                    raise ValueError(f"{sname}:{pfx}: invalid (bpw_x2={rx2}, codebook_id={cid})")
                rate_hist[f"{rx2 / 2:.1f}bpw"] = rate_hist.get(f"{rx2 / 2:.1f}bpw", 0) + 1
                consumed.update((tk, sc_k, su_k))
                su_owned = su_k == f"{pfx}.signs"
                self._logical[f"{pfx}.weight"] = {
                    "kind": "trellis", "parts": {"trellis": tk, "scales": sc_k, "signs": su_k},
                    "cb_id": cid, "bpw_x2": rx2, "orig_shape": orig_shapes.get(pfx), "padded_shape": padded,
                    "logical_shape": tuple(int(x) for x in orig_shapes[pfx]) if pfx in orig_shapes else padded,
                    "primary": tk, "payload_raw": [tk],
                    "owned_raw": [tk, sc_k] + ([su_k] if su_owned else []),
                    "shared_raw": [] if su_owned else [su_k], "autopsy_dtype": "UTQ_TRELLIS",
                }
                n_trellis += 1

            for fk in f_keys:
                pfx = fk[:-13]
                if f"{pfx}.weight" in owners:
                    raise ValueError(f"{sname}: conflicting plain and trellis_flat tensors for {pfx!r}")
                f_sh = raw[fk]["shape"]
                if str(raw[fk].get("dtype") or "") != "U32" or len(f_sh) != 1 or int(f_sh[0]) <= 0:
                    raise ValueError(f"{sname}:{fk}: trellis_flat must be non-empty 1D U32")
                sc_k, eb_k = f"{pfx}.scales", f"{pfx}.expert_bpw_x2"
                ec_k, eo_k = f"{pfx}.expert_codebook_id", f"{pfx}.expert_offsets"
                for req in (sc_k, eb_k, ec_k):
                    if req not in keys:
                        raise ValueError(f"{sname}: missing required {req!r}")
                su_k = _resolve_shard_signs(pfx, keys, signs_alias, sname)
                sc_sh, su_sh = raw[sc_k]["shape"], raw[su_k]["shape"]
                if (str(raw[sc_k].get("dtype") or "") != "F32" or str(raw[su_k].get("dtype") or "") != "U32"
                        or len(sc_sh) != 2 or int(sc_sh[0]) <= 0 or int(sc_sh[1]) <= 0 or int(sc_sh[1]) % 32
                        or len(su_sh) not in (1, 2) or int(su_sh[-1]) <= 0 or (int(su_sh[-1]) * 32) % 128
                        or (len(su_sh) == 2 and int(su_sh[0]) != int(sc_sh[0]))):
                    raise ValueError(f"{sname}:{pfx}: invalid trellis_flat geometry")
                e_dim = int(sc_sh[0])
                for tk_name in (eb_k, ec_k):
                    if str(raw[tk_name].get("dtype") or "") != "U8" or raw[tk_name]["shape"] != [e_dim]:
                        raise ValueError(f"{sname}:{tk_name}: expected (U8, [{e_dim}])")
                padded = (e_dim, int(sc_sh[1]), int(su_sh[-1]) * 32)
                if pfx in orig_shapes:
                    _validate_orig_shape(orig_shapes[pfx], padded, f"{sname}:{pfx}")
                consumed.update((fk, sc_k, su_k, eb_k, ec_k))
                owned_raw = [fk, sc_k, eb_k, ec_k]
                if eo_k in keys:
                    if (str(raw[eo_k].get("dtype") or "") not in ("U64", "I64", "U32")
                            or raw[eo_k]["shape"] not in ([e_dim], [e_dim + 1])):
                        raise ValueError(f"{sname}:{eo_k}: invalid expert_offsets")
                    consumed.add(eo_k)
                    owned_raw.append(eo_k)
                su_owned = su_k == f"{pfx}.signs"
                if su_owned:
                    owned_raw.append(su_k)
                self._logical[f"{pfx}.weight"] = {
                    "kind": "trellis_flat",
                    "parts": {
                        "trellis_flat": fk, "scales": sc_k, "signs": su_k,
                        "expert_bpw_x2": eb_k, "expert_codebook_id": ec_k,
                    },
                    "orig_shape": orig_shapes.get(pfx), "padded_shape": padded,
                    "logical_shape": tuple(int(x) for x in orig_shapes[pfx]) if pfx in orig_shapes else padded,
                    "primary": fk, "payload_raw": [fk], "owned_raw": owned_raw,
                    "shared_raw": [] if su_owned else [su_k], "autopsy_dtype": "UTQ_RAGGED",
                }
                rate_hist["ragged"] = rate_hist.get("ragged", 0) + 1
                n_ragged += 1
        return n_trellis, n_ragged, has_any_flat

    def _validate_manifest_tensors(
        self, cfg_dir: Path, ucfg: dict[str, Any], owners: dict[str, str]
    ) -> None:
        tensors_cfg = ucfg.get("tensors")
        if not isinstance(tensors_cfg, dict):
            return
        expected_pfxs = {
            lname[:-7] for lname, ent in self._logical.items()
            if lname.endswith(".weight") and ent.get("kind") in ("trellis", "trellis_flat")
        }
        missing = sorted(expected_pfxs - set(tensors_cfg))
        if missing:
            raise ValueError(f"utq_config.json:tensors missing loaded UTQ projection(s): {missing[:5]!r}")
        for pfx, tinfo in tensors_cfg.items():
            if not isinstance(tinfo, dict):
                raise ValueError(f"utq_config.json:tensors[{pfx!r}] must be a JSON object")
            lname = f"{pfx}.weight"
            entry = self._logical.get(lname)
            if entry is None or entry.get("kind") not in ("trellis", "trellis_flat"):
                raise ValueError(f"utq_config.json:tensors[{pfx!r}] not found in loaded UTQ shards")
            if "shard" in tinfo and tinfo["shard"] is not None:
                actual_full = (self.ckpt_dir / owners[entry["primary"]]).resolve()
                declared_full = (cfg_dir / str(tinfo["shard"])).resolve()
                if actual_full != declared_full:
                    raise ValueError(
                        f"utq_config.json:tensors[{pfx!r}].shard={tinfo['shard']!r} "
                        f"contradicts loaded shard {owners[entry['primary']]!r}"
                    )
            is_flat = entry["kind"] == "trellis_flat"
            if "per_expert" in tinfo:
                if not isinstance(tinfo["per_expert"], bool) or tinfo["per_expert"] != is_flat:
                    raise ValueError(
                        f"utq_config.json:tensors[{pfx!r}].per_expert={tinfo['per_expert']!r} "
                        f"contradicts shard ({is_flat})"
                    )
            if "bpw_x2" in tinfo:
                if is_flat:
                    raise ValueError(f"utq_config.json:tensors[{pfx!r}].bpw_x2 is invalid for ragged tensor")
                cfg_rx2 = _strict_int(tinfo["bpw_x2"], f"utq_config.json:tensors[{pfx!r}].bpw_x2")
                if cfg_rx2 != entry["bpw_x2"]:
                    raise ValueError(
                        f"utq_config.json:tensors[{pfx!r}].bpw_x2={cfg_rx2} contradicts shard {entry['bpw_x2']}"
                    )
            if "codebook_id" in tinfo:
                if is_flat:
                    raise ValueError(f"utq_config.json:tensors[{pfx!r}].codebook_id is invalid for ragged tensor")
                cfg_cb = _strict_int(tinfo["codebook_id"], f"utq_config.json:tensors[{pfx!r}].codebook_id")
                if cfg_cb != entry["cb_id"]:
                    raise ValueError(
                        f"utq_config.json:tensors[{pfx!r}].codebook_id={cfg_cb} contradicts shard {entry['cb_id']}"
                    )
            if "bpw_x2_set" in tinfo or "codebook_id_set" in tinfo:
                if not is_flat:
                    raise ValueError(
                        f"utq_config.json:tensors[{pfx!r}]: bpw_x2_set/codebook_id_set invalid for rectangular tensor"
                    )
                if "bpw_x2_set" in tinfo:
                    bset = tinfo["bpw_x2_set"]
                    if not isinstance(bset, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in bset):
                        raise ValueError(f"utq_config.json:tensors[{pfx!r}].bpw_x2_set={bset!r} invalid")
                    eb = self._read_raw(entry["parts"]["expert_bpw_x2"])
                    actual_bset = sorted({int(x) for x in eb.tolist()})
                    if sorted(set(bset)) != actual_bset:
                        raise ValueError(
                            f"utq_config.json:tensors[{pfx!r}].bpw_x2_set={bset!r} contradicts shard {actual_bset!r}"
                        )
                if "codebook_id_set" in tinfo:
                    cset = tinfo["codebook_id_set"]
                    if not isinstance(cset, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in cset):
                        raise ValueError(f"utq_config.json:tensors[{pfx!r}].codebook_id_set={cset!r} invalid")
                    ec = self._read_raw(entry["parts"]["expert_codebook_id"])
                    actual_cset = sorted({int(x) for x in ec.tolist()})
                    if sorted(set(cset)) != actual_cset:
                        raise ValueError(
                            f"utq_config.json:tensors[{pfx!r}].codebook_id_set={cset!r} contradicts shard {actual_cset!r}"
                        )
            if "orig_shape" in tinfo:
                os_val = tinfo["orig_shape"]
                if os_val is None:
                    if entry["orig_shape"] is not None:
                        raise ValueError(
                            f"utq_config.json:tensors[{pfx!r}].orig_shape=None contradicts shard {entry['orig_shape']!r}"
                        )
                else:
                    if (
                        not isinstance(os_val, list)
                        or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in os_val)
                    ):
                        raise ValueError(f"utq_config.json:tensors[{pfx!r}].orig_shape={os_val!r} invalid")
                    if os_val != list(entry["logical_shape"]):
                        raise ValueError(
                            f"utq_config.json:tensors[{pfx!r}].orig_shape={os_val!r} "
                            f"contradicts shard {list(entry['logical_shape'])!r}"
                        )
            elif entry["orig_shape"] is not None:
                raise ValueError(
                    f"utq_config.json:tensors[{pfx!r}] omits orig_shape declared in shard ({entry['orig_shape']!r})"
                )
            if "shape" in tinfo and tinfo["shape"] is not None:
                sh_val = tinfo["shape"]
                if (
                    not isinstance(sh_val, list)
                    or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in sh_val)
                ):
                    raise ValueError(f"utq_config.json:tensors[{pfx!r}].shape={sh_val!r} invalid")
                if sh_val != list(entry["padded_shape"]):
                    raise ValueError(
                        f"utq_config.json:tensors[{pfx!r}].shape={sh_val!r} "
                        f"contradicts shard {list(entry['padded_shape'])!r}"
                    )
            if "signs_alias" in tinfo and tinfo["signs_alias"] is not None:
                if not isinstance(tinfo["signs_alias"], str) or tinfo["signs_alias"] != entry["parts"]["signs"]:
                    raise ValueError(
                        f"utq_config.json:tensors[{pfx!r}].signs_alias={tinfo['signs_alias']!r} "
                        f"contradicts shard {entry['parts']['signs']!r}"
                    )
            elif entry["parts"]["signs"] != f"{pfx}.signs":
                raise ValueError(
                    f"utq_config.json:tensors[{pfx!r}] omits signs_alias declared in shard ({entry['parts']['signs']!r})"
                )

    def _validate_shard_sha256(
        self,
        cfg_dir: Path,
        ucfg: dict[str, Any],
        owners: dict[str, str],
        files: dict[str, Any],
        sha_cache: dict[Path, str],
    ) -> None:
        raw_shas = ucfg.get("shard_sha256")
        if not isinstance(raw_shas, dict):
            return
        cfg_root = cfg_dir.resolve()
        ckpt_root = self.ckpt_dir.resolve()
        loaded_by_name: dict[str, Path] = {}
        scoped_loaded: dict[str, Path] = {}
        for sname in sorted(set(owners.values())):
            rp = Path(files[sname]["full"]).resolve()
            loaded_by_name[sname] = rp
            # Scope required coverage to shards lexically under cfg_dir (preserving HF Hub symlinks).
            try:
                (ckpt_root / sname).relative_to(cfg_root)
            except ValueError:
                pass
            else:
                scoped_loaded[sname] = rp
        loaded_resolved = set(loaded_by_name.values())
        covered_resolved: set[Path] = set()
        for sp, expected in raw_shas.items():
            target = cfg_dir / sp
            if not target.is_file():
                continue
            resolved = target.resolve()
            if resolved not in loaded_resolved:
                continue
            actual = _sha256_file(resolved, sha_cache)
            if actual != expected.lower():
                raise ValueError(
                    f"utq_config.json:shard_sha256[{sp!r}] mismatch: expected {expected.lower()}, got {actual}"
                )
            covered_resolved.add(resolved)
        missing = [sname for sname, rp in scoped_loaded.items() if rp not in covered_resolved]
        if missing:
            raise ValueError(f"utq_config.json:shard_sha256 missing loaded shard(s): {missing[:5]!r}")

    def _register_aux_and_plain(
        self, raw: dict[str, Any], owners: dict[str, str], consumed: set[str], declared_features: set[str]
    ) -> tuple[int, int, int, int]:
        n_int8 = n_nf4 = n_fp8_ple = n_fp8_pt = 0
        all_keys = {k for k in owners if not k.startswith("__pad")}
        orphans = sorted(k for k in (all_keys - consumed) if k.endswith(_UTQ_PART_SUFFIXES))
        if orphans:
            raise ValueError(f"Orphan UTQ tensor(s) without valid owning projection: {orphans[:5]!r}")
        for k in sorted(all_keys - consumed):
            if k in consumed or k.endswith(_STRICT_ORPHAN_SCALE_SUFFIXES) or k.endswith(_FP8_ALT_SCALE_SUFFIXES):
                continue
            dt = str(raw[k].get("dtype") or "")
            stem = k[:-7] if k.endswith(".weight") else k
            sc_k = f"{stem}.weight_scale"
            if dt == "I8":
                if sc_k in all_keys:
                    if sc_k in consumed:
                        raise ValueError(f"int8_gs64 scale {sc_k!r} already claimed by another weight")
                    wsh = tuple(int(x) for x in (raw[k].get("shape") or ()))
                    if len(wsh) != 2 or wsh[0] <= 0 or wsh[1] < UTQ_AUX_GROUP_SIZE or wsh[1] % UTQ_AUX_GROUP_SIZE:
                        raise ValueError(f"int8_gs64 tensor {k!r} requires 2D [N, K] with K%64==0, got {wsh}")
                    exp_sc = [wsh[0], wsh[1] // UTQ_AUX_GROUP_SIZE]
                    if str(raw[sc_k].get("dtype") or "") != "F16" or raw[sc_k].get("shape") != exp_sc:
                        raise ValueError(
                            f"int8_gs64 scale {sc_k!r} expected (F16, {exp_sc}), "
                            f"got ({raw[sc_k].get('dtype')!r}, {raw[sc_k].get('shape')!r})"
                        )
                    consumed.update((k, sc_k))
                    self._logical[k] = {
                        "kind": "int8_gs64", "weight": k, "scale": sc_k,
                        "logical_shape": wsh, "primary": k,
                        "payload_raw": [k], "owned_raw": [k, sc_k], "shared_raw": [], "autopsy_dtype": "INT8_GS64",
                    }
                    n_int8 += 1
                elif "int8_gs64" in declared_features or k.endswith(".weight"):
                    raise ValueError(f"int8_gs64 tensor {k!r} missing companion {sc_k!r}")
            elif dt == "U8":
                rsh = tuple(int(x) for x in raw[k]["shape"])
                if sc_k in all_keys:
                    if sc_k in consumed:
                        raise ValueError(f"nf4_gs64 scale {sc_k!r} already claimed by another weight")
                    if len(rsh) not in (2, 3) or any(d <= 0 for d in rsh) or rsh[-1] < 32 or rsh[-1] % 32:
                        raise ValueError(f"nf4_gs64 tensor {k!r} requires 2D/3D U8 [..., K//2] with K%64==0, got {rsh}")
                    exp_sc = [*rsh[:-1], rsh[-1] // 32]
                    if str(raw[sc_k].get("dtype") or "") != "F16" or raw[sc_k].get("shape") != exp_sc:
                        raise ValueError(
                            f"nf4_gs64 scale {sc_k!r} expected (F16, {exp_sc}), "
                            f"got ({raw[sc_k].get('dtype')!r}, {raw[sc_k].get('shape')!r})"
                        )
                    consumed.update((k, sc_k))
                    self._logical[k] = {
                        "kind": "nf4_gs64", "weight": k, "scale": sc_k,
                        "logical_shape": (*rsh[:-1], rsh[-1] * 2), "primary": k,
                        "payload_raw": [k], "owned_raw": [k, sc_k], "shared_raw": [], "autopsy_dtype": "NF4_GS64",
                    }
                    n_nf4 += 1
                elif (
                    k.endswith(".weight")
                    or _is_ple_ngram_key(k)
                    or (
                        _is_mtp_key(k)
                        and len(rsh) in (2, 3)
                        and rsh[-1] >= 32
                        and rsh[-1] % 32 == 0
                        and k.endswith("_proj")
                    )
                ):
                    raise ValueError(f"nf4_gs64 tensor {k!r} missing companion {sc_k!r}")
            elif dt == "F8_E4M3" and _is_ple_ngram_key(k):
                wsh = raw[k].get("shape") or []
                if len(wsh) != 2 or int(wsh[0]) <= 0 or int(wsh[1]) <= 0:
                    raise ValueError(f"FP8 PLE weight {k!r}: expected positive 2D shape, got {wsh!r}")
                chosen_sc = _validate_fp8_ple_scales(k, sc_k, all_keys, raw)
                consumed.update((k, chosen_sc))
                sc_owned = chosen_sc == sc_k
                self._logical[k] = {
                    "kind": "fp8_ple", "weight": k, "scale": chosen_sc,
                    "logical_shape": (int(wsh[0]), int(wsh[1])), "primary": k,
                    "payload_raw": [k], "owned_raw": [k] + ([chosen_sc] if sc_owned else []),
                    "shared_raw": [] if sc_owned else [chosen_sc], "autopsy_dtype": "FP8_E4M3",
                }
                n_fp8_ple += 1
            elif dt == "F8_E4M3":
                cands: list[str] = []
                for base_s in (stem, k):
                    for suf in _FP8_PASSTHROUGH_SCALE_SUFFIXES:
                        ck = f"{base_s}{suf}"
                        if ck not in cands:
                            cands.append(ck)
                for suf in (*_FP8_ALT_SCALE_SUFFIXES, "_scale"):
                    ck = f"{k}{suf}"
                    if ck not in cands:
                        cands.append(ck)
                found_sc = [ck for ck in cands if ck in all_keys]
                if not found_sc:
                    raise ValueError(
                        f"FP8 passthrough tensor {k!r} missing companion scale "
                        f"({_FP8_PASSTHROUGH_SCALE_SUFFIXES})"
                    )
                if len(found_sc) > 1:
                    raise ValueError(f"Ambiguous FP8 scale tensors for {k!r}: {found_sc!r}")
                chosen_sc = found_sc[0]
                if chosen_sc in consumed:
                    raise ValueError(f"FP8 scale tensor {chosen_sc!r} already claimed by another weight")
                sc_dt = str(raw[chosen_sc].get("dtype") or "")
                if sc_dt not in _FP8_PASSTHROUGH_SCALE_DTYPES:
                    raise ValueError(f"FP8 scale {chosen_sc!r}: unsupported dtype {sc_dt!r}")
                consumed.update((k, chosen_sc))
                self._logical[k] = {
                    "kind": "fp8_passthrough", "weight": k, "scale": chosen_sc,
                    "logical_shape": tuple(int(x) for x in raw[k]["shape"]), "primary": k,
                    "payload_raw": [k], "owned_raw": [k, chosen_sc], "shared_raw": [],
                    "autopsy_dtype": "FP8_E4M3",
                }
                n_fp8_pt += 1
        orphan_scales = sorted(
            k for k in (all_keys - consumed)
            if k.endswith(_STRICT_ORPHAN_SCALE_SUFFIXES) or k.endswith(_FP8_ALT_SCALE_SUFFIXES)
        )
        if orphan_scales:
            raise ValueError(f"Orphan quantization scale tensor(s) without owning weight: {orphan_scales[:5]!r}")
        for k in sorted(all_keys - consumed):
            self._logical[k] = {
                "kind": "plain", "key": k, "logical_shape": tuple(int(x) for x in raw[k]["shape"]),
                "primary": k, "payload_raw": [k], "owned_raw": [k], "shared_raw": [],
                "autopsy_dtype": str(raw[k].get("dtype") or "UNKNOWN"),
            }
        return n_int8, n_nf4, n_fp8_ple, n_fp8_pt

    def _register_moe_aliases(self) -> tuple[dict[str, dict[str, Any]], set[str]]:
        moe_fused: dict[str, dict[str, Any]] = {}
        moe_replaced: set[str] = set()
        for parent_suf, gate_leaf, up_leaf, down_leaf in _MOE_EXPERT_LAYOUTS:
            exp_prefixes = {
                lname[: -len(f"{parent_suf}.{leaf}")] + parent_suf
                for lname in self._logical
                for leaf in (gate_leaf, up_leaf, down_leaf)
                if lname.endswith(f"{parent_suf}.{leaf}")
            }
            for exp_pfx in sorted(exp_prefixes):
                gk, uk, fk = f"{exp_pfx}.{gate_leaf}", f"{exp_pfx}.{up_leaf}", f"{exp_pfx}.gate_up_proj"
                if ((gk in self._logical or uk in self._logical)
                        and (fk in self._logical or f"{fk}.weight" in self._logical)):
                    raise ValueError(f"Conflicting physical fused and split MoE gate/up tensors for {exp_pfx!r}")
                if self._fuse_moe_experts and (gk in self._logical) != (uk in self._logical):
                    present = gk if gk in self._logical else uk
                    if len(self._logical[present]["logical_shape"]) == 3:
                        raise ValueError(f"Incomplete split MoE gate/up pair for {exp_pfx!r}")
                gu_shape: tuple[int, ...] | None = None
                if gk in self._logical and uk in self._logical:
                    gs = tuple(int(x) for x in self._logical[gk]["logical_shape"])
                    us = tuple(int(x) for x in self._logical[uk]["logical_shape"])
                    if len(gs) != len(us) or gs != us:
                        raise ValueError(f"MoE gate/up shape mismatch for {exp_pfx!r}: gate={gs}, up={us}")
                    if len(gs) == 3:
                        gu_shape = gs
                        moe_fused[fk] = {
                            "kind": "fused_gate_up", "gate": gk, "up": uk,
                            "shape": (gs[0], gs[1] + us[1], gs[2]), "gate_inter": gs[1],
                        }
                        moe_replaced.update((gk, uk))
                dk, ak = f"{exp_pfx}.{down_leaf}", f"{exp_pfx}.down_proj"
                if dk in self._logical:
                    if ak in self._logical or (f"{ak}.weight" != dk and f"{ak}.weight" in self._logical):
                        raise ValueError(f"Conflicting physical fused and split MoE down tensors for {exp_pfx!r}")
                    ds = tuple(int(x) for x in self._logical[dk]["logical_shape"])
                    if self._fuse_moe_experts and gu_shape is not None:
                        exp_ds = (gu_shape[0], gu_shape[2], gu_shape[1])
                        if ds != exp_ds:
                            raise ValueError(
                                f"MoE down_proj shape mismatch for {exp_pfx!r}: down={ds}, expected {exp_ds}"
                            )
                    if len(ds) == 3:
                        moe_fused[ak] = {"kind": "alias", "target": dk, "shape": ds}
                        moe_replaced.add(dk)
        return moe_fused, moe_replaced

    def _build_autopsy(self, files: dict[str, Any], raw: dict[str, Any], owners: dict[str, str]) -> dict[str, Any]:
        # Two-pass byte attribution so shared tensors (aliased signs, shared FP8 scales) are counted once.
        per_bytes: dict[str, int] = {lname: 0 for lname in self._logical}
        counted: set[str] = set()
        for pass_key in ("owned_raw", "shared_raw"):
            for lname in sorted(self._logical):
                for rk in self._logical[lname][pass_key]:
                    if rk not in counted:
                        per_bytes[lname] += _raw_tensor_nbytes(raw[rk], rk)
                        counted.add(rk)
        tensor_infos = []
        for lname in sorted(self._logical):
            entry = self._logical[lname]
            shape = tuple(int(x) for x in entry["logical_shape"])
            params = int(math.prod(shape)) if shape else 1
            nb = int(per_bytes[lname])
            raw_keys = (*entry["owned_raw"], *entry["shared_raw"])
            is_aux_non_dec = _is_visual_key(lname) or _is_mtp_key(lname)
            mod = "vision_or_mtp" if is_aux_non_dec else classify_tensor_module(lname)
            tensor_infos.append(TensorInfo(
                name=lname, shape=shape, dtype=str(entry["autopsy_dtype"]), nbytes=nb, params=params,
                effective_bpw=(8.0 * nb / params) if params > 0 else 0.0,
                module=mod, layer=extract_layer_index(lname),
                source_file=owners[entry["primary"]],
                raw_dtypes=tuple(sorted({str(raw[rk].get("dtype") or "") for rk in raw_keys})),
            ))
        inspected = sorted(set(owners.values()))
        report = build_autopsy_report(
            target=self.ckpt_dir.name, revision=None, format_name="utq",
            disk_bytes=sum(int(files[p]["size"]) for p in inspected),
            tensors=tensor_infos, files_inspected=inspected,
        )
        vis_b = mtp_b = ram_b = dec_b = dec_p = ram_p = 0
        has_engram = has_ple = False
        ram_dtypes: set[str] = set()
        for ti in tensor_infos:
            if _is_visual_key(ti.name):
                vis_b += ti.nbytes
            elif _is_mtp_key(ti.name):
                mtp_b += ti.nbytes
            elif _is_ple_table_key(ti.name):
                ram_b += ti.nbytes
                ram_p += ti.params
                ram_dtypes.add(ti.dtype)
                has_engram = has_engram or ("engram" in ti.name.lower())
                has_ple = has_ple or ("engram" not in ti.name.lower())
            else:
                dec_b += ti.nbytes
                dec_p += ti.params
        pad_keys = {k for k in owners if k.startswith("__pad")}
        indep_raw = sum(_raw_tensor_nbytes(raw[k], k) for k in owners if k not in pad_keys)
        if (dec_b + ram_b + vis_b + mtp_b != int(report["active_weight_bytes"])
                or len(counted) != (len(owners) - len(pad_keys))
                or int(report["active_weight_bytes"]) != indep_raw):
            raise AssertionError("UTQ autopsy raw-byte conservation failed")

        r_pay = r_inc = r_par = 0
        for lname, entry in self._logical.items():
            if (_is_visual_key(lname) or _is_mtp_key(lname)):
                continue
            if classify_tensor_module(lname) == "routed_experts":
                r_pay += sum(_raw_tensor_nbytes(raw[rk]) for rk in entry.get("payload_raw", ()))
                r_inc += int(per_bytes[lname])
                sh = tuple(int(x) for x in entry["logical_shape"])
                r_par += int(math.prod(sh)) if sh else 1
        if r_par > 0:
            report["routed_bpw_payload"] = 8.0 * float(r_pay) / float(r_par)
            report["routed_bpw_inc_meta"] = 8.0 * float(r_inc) / float(r_par)

        gib = float(1 << 30)
        ram_gib = float(ram_b) / gib
        ple_short, ple_lbl = _ple_table_dtype_label(ram_dtypes)
        tbl_kind = "Engram" if (has_engram and not has_ple) else "PLE"
        if ram_b > 0 and ram_p > 0:
            pb = 8.0 * float(ram_b) / float(ram_p)
            fmt_map = {"nf4-gs64": "nf4-gs64", "fp8_e4m3": "fp8_e4m3", "bf16": "bf16 exact", "fp16": "fp16 exact"}
            fmt_desc = fmt_map.get(ple_short, ple_short)
            report["ple_mode_short"] = ple_short
            report["ple_table_component_desc"] = f"{fmt_desc} ({pb:.2f} bpw, {ram_gib:.2f} GiB)"
        else:
            report["ple_mode_short"] = "none"
            report["ple_table_component_desc"] = "none"

        ovh_b = max(0, int(report["disk_bytes"]) - int(report["active_weight_bytes"]))
        report.update({
            "gpu_vram_bytes": int(dec_b), "gpu_vram_gib": float(dec_b) / gib,
            "ram_offload_bytes": int(ram_b), "ram_offload_gib": ram_gib,
            "total_footprint_gib": float(dec_b + ram_b) / gib,
            "non_ple_weight_bytes": int(report["active_weight_bytes"]) - ram_b,
            "non_ple_weight_gib": float(int(report["active_weight_bytes"]) - ram_b) / gib,
            "decoder_params": int(dec_p),
            "decoder_effective_bpw": (8.0 * dec_b / dec_p) if dec_p > 0 else None,
        })
        if ovh_b > 0:
            report["container_overhead_bytes"] = int(ovh_b)
            report["container_overhead_gib"] = float(ovh_b) / gib
        if vis_b > 0:
            report["visual_excluded_gib"] = float(vis_b) / gib
        if mtp_b > 0:
            report["mtp_excluded_gib"] = float(mtp_b) / gib
        if ram_b > 0:
            report["offload_note"] = f"{tbl_kind} in System RAM"
        excl = [x for x, b in (("vision", vis_b), ("MTP", mtp_b)) if b > 0]
        excl_desc = f", excluding {'/'.join(excl)}" if excl else ""
        report["footprint_scope"] = (
            f"decoder-only GPU VRAM (utq.v1 core/head + routed experts{excl_desc})"
            + (f"; {ple_lbl} {tbl_kind} table offloaded to System RAM" if ram_b > 0 else "")
        )
        return report

    def _read_raw(self, raw_name: str, *, as_numpy: bool = False) -> np.ndarray | torch.Tensor:
        with safe_open(self._raw_to_shard[raw_name], framework="numpy" if as_numpy else "pt", device="cpu") as f:
            return f.get_tensor(raw_name)

    def list_tensors(self) -> list[str]:
        if not self._fuse_moe_experts:
            return sorted(self._logical)
        return sorted((set(self._logical) - self._moe_replaced_split) | set(self._moe_fused))

    def tensor_kind(self, name: str) -> str:
        if name in self._logical:
            return str(self._logical[name]["kind"])
        if self._fuse_moe_experts and name in self._moe_fused:
            fe = self._moe_fused[name]
            return "fused_gate_up" if fe["kind"] == "fused_gate_up" else str(self._logical[fe["target"]]["kind"])
        raise KeyError(f"Tensor {name!r} not found in UTQ checkpoint")

    def load_tensor(
        self, name: str, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        if self._fuse_moe_experts and name not in self._logical and name in self._moe_fused:
            fe = self._moe_fused[name]
            if fe["kind"] == "alias":
                return self.load_tensor(fe["target"], device=device, dtype=dtype)
            e_dim, i_tot, h_dim = fe["shape"]
            ig = int(fe["gate_inter"])
            out = torch.empty((e_dim, i_tot, h_dim), device=device, dtype=dtype)
            out[:, :ig].copy_(self.load_tensor(fe["gate"], device=device, dtype=dtype))
            out[:, ig:].copy_(self.load_tensor(fe["up"], device=device, dtype=dtype))
            return out
        if name not in self._logical:
            raise KeyError(f"Tensor {name!r} not found in UTQ checkpoint")
        e = self._logical[name]
        kind = e["kind"]
        if kind == "plain":
            t = self._read_raw(e["key"])
            return t.to(device=device, dtype=dtype) if t.is_floating_point() else t.to(device=device)
        if kind == "trellis":
            p = e["parts"]
            return dequant_utq_trellis(
                self._read_raw(p["trellis"], as_numpy=True), self._read_raw(p["scales"], as_numpy=True),
                self._read_raw(p["signs"], as_numpy=True), int(e["cb_id"]),
                orig_shape=e["orig_shape"], device=device, dtype=dtype,
            )
        if kind == "trellis_flat":
            p = e["parts"]
            return dequant_utq_trellis_flat(
                self._read_raw(p["trellis_flat"], as_numpy=True), self._read_raw(p["scales"], as_numpy=True),
                self._read_raw(p["signs"], as_numpy=True), self._read_raw(p["expert_bpw_x2"], as_numpy=True),
                self._read_raw(p["expert_codebook_id"], as_numpy=True),
                orig_shape=e["orig_shape"], device=device, dtype=dtype,
            )
        if kind == "int8_gs64":
            return dequant_utq_int8_gs64(
                self._read_raw(e["weight"]), self._read_raw(e["scale"]), dtype=dtype
            ).to(device)
        if kind == "nf4_gs64":
            return dequant_utq_nf4_gs64(self._read_raw(e["weight"]), self._read_raw(e["scale"]), dtype=dtype).to(device)
        if kind == "fp8_ple":
            w = self._read_raw(e["weight"]).to(device=device, dtype=torch.float32)
            s = self._read_raw(e["scale"]).to(device=device, dtype=torch.float32).reshape(())
            return (w * s).to(dtype=dtype)
        if kind == "fp8_passthrough":
            w = self._read_raw(e["weight"]).to(device=device)
            s = self._read_raw(e["scale"]).to(device=device)
            return dequant_utq_fp8_passthrough(w, s, block_shape=self._fp8_block_shape, dtype=dtype)
        raise ValueError(f"Unsupported UTQ logical tensor kind: {kind!r}")

    def autopsy(self) -> dict[str, Any]:
        return self._report

    def build_run_meta(
        self,
        *,
        arm: str,
        family: str,
        teacher_repo: str,
        teacher_revision: str,
        tokenizer_fingerprint_sha256: str,
        hardware: str = "rtx5090-32g",
        engine: str = "quantmark-ref",
        teacher_dtype: str = "bf16",
        kl_dtype: str = "fp64",
        autopsy_report: dict[str, Any] | None = None,
        quant_repo: str | None = None,
        quant_revision: str | None = None,
    ) -> dict[str, Any]:
        """Assemble QuantMark v1.0 ``run_meta.json`` with decoder/PLE/routed-BPW split."""
        rep = autopsy_report if autopsy_report is not None else self.autopsy()
        meta = super().build_run_meta(
            arm=arm, family=family, teacher_repo=teacher_repo, teacher_revision=teacher_revision,
            tokenizer_fingerprint_sha256=tokenizer_fingerprint_sha256, hardware=hardware,
            engine=engine, teacher_dtype=teacher_dtype, kl_dtype=kl_dtype, autopsy_report=rep,
        )
        if quant_revision and not quant_repo:
            raise ValueError("quant_revision requires quant_repo")
        if quant_repo:
            meta["quant_repo"] = meta["quant_source"] = meta["hf_repo"] = str(quant_repo)
            meta["model_id_or_path"] = f"{quant_repo}@{quant_revision}" if quant_revision else str(quant_repo)
        if quant_revision:
            meta["quant_revision"] = str(quant_revision)
        gpu_b, gpu_g = rep.get("gpu_vram_bytes"), rep.get("gpu_vram_gib")
        ram_b, ram_g = rep.get("ram_offload_bytes"), rep.get("ram_offload_gib")
        vis_e, mtp_e, dec_p = rep.get("visual_excluded_gib"), rep.get("mtp_excluded_gib"), rep.get("decoder_params")
        if gpu_b is not None:
            meta["gpu_vram_bytes"] = int(gpu_b)
        if gpu_g is not None:
            meta["gpu_vram_gib"] = float(gpu_g)
            meta["vram_split_recorded"] = True
        if ram_b is not None:
            meta["ram_offload_bytes"] = int(ram_b)
        if ram_g is not None:
            meta["ram_offload_gib"] = float(ram_g)
        if rep.get("total_footprint_gib") is not None:
            meta["total_footprint_gib"] = float(rep["total_footprint_gib"])
        elif gpu_g is not None and ram_g is not None:
            meta["total_footprint_gib"] = float(gpu_g) + float(ram_g)
        if ram_b is not None and int(ram_b) > 0 and rep.get("offload_note"):
            meta["offload_note"] = str(rep["offload_note"])
        if vis_e is not None and float(vis_e) > 0.0:
            meta["visual_excluded_gib"] = float(vis_e)
        if mtp_e is not None and float(mtp_e) > 0.0:
            meta["mtp_excluded_gib"] = float(mtp_e)
        ovh_g = rep.get("container_overhead_gib")
        if ovh_g is not None and float(ovh_g) > 0.0:
            meta["container_overhead_gib"] = float(ovh_g)
        if rep.get("routed_bpw_payload") is not None:
            meta["routed_bpw"] = round(float(rep["routed_bpw_payload"]), 4)
        if rep.get("routed_bpw_inc_meta") is not None:
            meta["routed_bpw_inc_meta"] = round(float(rep["routed_bpw_inc_meta"]), 4)
        if rep.get("ple_mode_short") is not None:
            meta["ple_mode"] = str(rep["ple_mode_short"])
        if rep.get("ple_table_component_desc") is not None:
            qmap = dict(meta.get("quant_component_map") or {})
            qmap["ple_or_engram"] = str(rep["ple_table_component_desc"])
            meta["quant_component_map"] = qmap
            if isinstance(meta.get("storage_precision"), dict):
                sp = dict(meta["storage_precision"])
                sp["ple_or_engram"] = str(rep["ple_table_component_desc"])
                meta["storage_precision"] = sp
        has_split = (
            (ram_b is not None and int(ram_b) > 0)
            or (vis_e is not None and float(vis_e) > 0.0)
            or (mtp_e is not None and float(mtp_e) > 0.0)
        )
        if has_split and gpu_b and dec_p:
            gb, dp = int(gpu_b), int(dec_p)
            meta["active_weight_bytes"], meta["total_params"] = gb, dp
            meta["effective_bpw"] = 8.0 * float(gb) / float(dp)
            if meta.get("disk_bytes"):
                meta["disk_bpw"] = 8.0 * float(meta["disk_bytes"]) / float(dp)
        return meta
