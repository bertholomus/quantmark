"""Pluggable KV-cache & Engram/PLE precision simulation hooks for QuantMark (Gaps 3 & 5).

Provides deterministic, zero-extra-disk fake-quantization (quantize + dequantize) operators
so Wave 1/2 reference runners can sweep orthogonal KV-cache precision (`--kv-cache-dtype`)
and Engram/PLE table precision (`--engram-dtype`) against the exact same locked teacher cache.

Supported `--kv-cache-dtype` values:
  - ``bf16``     : native bfloat16 passthrough
  - ``fp8_e4m3`` : per-row (head/token) FP8 E4M3FN quantization
  - ``q8_0``     : exact GGML block-32 symmetric INT8 (``scale = max(|x|) / 127``)
  - ``q4_0``     : exact GGML block-32 symmetric INT4 (``ggml-quants.c:quantize_row_q4_0_ref``)
  - ``nvfp4``    : block-16 E2M1 FP4 with FP8 E4M3 block scale + per-tensor FP32 scale_2

Supported `--engram-dtype` values:
  - ``bf16``        : native bfloat16
  - ``native_8bit`` : passthrough for upstream native 8-bit Engram tables (e.g. DS4.1-1214)
  - ``fp8_row``     : per-row FP8 E4M3FN
  - ``q8_0``        : exact GGML block-32 symmetric INT8
  - ``iq4_nl``      : exact GGML 16-entry non-linear LUT (``kvalues_iq4nl``) + block-32 FP16 scale
  - ``nf4_row``     : per-row 16-level NormalFloat4 (QLoRA NF4 codebook)
"""
from __future__ import annotations

import argparse
from typing import Any

import torch

VALID_KV_CACHE_DTYPES: tuple[str, ...] = ("bf16", "fp8_e4m3", "q8_0", "q4_0", "nvfp4")
VALID_ENGRAM_DTYPES: tuple[str, ...] = ("bf16", "native_8bit", "fp8_row", "q8_0", "iq4_nl", "nf4_row")

# Exact GGML kvalues_iq4nl 16-entry non-linear codebook (ggml/src/ggml-quants.c)
KVALUES_IQ4NL: tuple[int, ...] = (
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
)

# Standard 16-level NormalFloat4 codebook (bitsandbytes / QLoRA)
NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# Signed FP4 E2M1 representable magnitudes (NVFP4)
E2M1_POS_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_SIGNED_CODEBOOK: tuple[float, ...] = (
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
)

_FP8_E4M3_MAX: float = 448.0


def _cast_fp8_e4m3_roundtrip(x_f32: torch.Tensor) -> torch.Tensor:
    """Round FP32 tensor through FP8 E4M3FN and back to FP32 (CPU & CUDA safe)."""
    clamped = x_f32.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        try:
            return clamped.to(torch.float8_e4m3fn).to(torch.float32)
        except (RuntimeError, NotImplementedError):
            pass
    # Pure FP32 E4M3 emulation fallback (exponent bias=7, 3 mantissa bits)
    sign = torch.sign(clamped)
    ax = clamped.abs()
    zero_m = ax == 0.0
    # Subnormals (< 2^-6): step = 2^-9
    sub_m = ax < (2.0 ** -6)
    sub_q = torch.round(ax * (2.0 ** 9)) * (2.0 ** -9)
    exp = torch.floor(torch.log2(ax.clamp_min(2.0 ** -6)))
    step = torch.pow(2.0, exp - 3.0)
    norm_q = torch.round(ax / step) * step
    out = torch.where(zero_m, torch.zeros_like(ax), torch.where(sub_m, sub_q, norm_q))
    return (sign * out.clamp_max(_FP8_E4M3_MAX)).to(torch.float32)


def _pad_last_dim(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int]:
    orig_last = int(x.shape[-1])
    rem = orig_last % block_size
    if rem == 0:
        return x, orig_last
    pad = block_size - rem
    zeros = torch.zeros((*x.shape[:-1], pad), dtype=x.dtype, device=x.device)
    return torch.cat([x, zeros], dim=-1), orig_last


def _nearest_codebook_quantize(normed: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Map normalized values to nearest sorted 1D codebook entry via binary search."""
    # Midpoints between adjacent codebook entries
    mids = 0.5 * (codebook[:-1] + codebook[1:])
    idx = torch.bucketize(normed.contiguous(), mids)
    return codebook[idx]


def quant_dequant_fp8_row(x: torch.Tensor) -> torch.Tensor:
    """Per-row (last-dim) FP8 E4M3FN fake quantization."""
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / _FP8_E4M3_MAX).clamp_min(1e-12)
    q = _cast_fp8_e4m3_roundtrip(xf / scale)
    out = torch.where(amax > 0.0, q * scale, torch.zeros_like(xf))
    return out.to(orig_dtype)


def quant_dequant_q8_0(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact GGML Q8_0 block-32 symmetric INT8 fake quantization (FP16 block scale)."""
    orig_dtype = x.dtype
    xf, orig_last = _pad_last_dim(x.to(torch.float32), block_size)
    blk = xf.reshape(*xf.shape[:-1], -1, block_size)
    amax = blk.abs().amax(dim=-1, keepdim=True)
    d = amax / 127.0
    inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-12), torch.zeros_like(d))
    scaled = blk * inv_d
    q = scaled.sign() * (scaled.abs() + 0.5).floor().clamp_max(127)
    d = d.half().float()
    out = (q * d).reshape(*xf.shape)[..., :orig_last]
    return out.to(orig_dtype)


def quant_dequant_q4_0(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact GGML Q4_0 block-32 symmetric INT4 fake quantization (FP16 block scale).

    Matches ``ggml-quants.c:quantize_row_q4_0_ref``:
      ``d = signed_max_abs / -8.0``, ``q = clamp(trunc(x / d + 8.5), 0, 15)``, ``x_hat = (q - 8) * d``.
    """
    orig_dtype = x.dtype
    xf, orig_last = _pad_last_dim(x.to(torch.float32), block_size)
    blk = xf.reshape(*xf.shape[:-1], -1, block_size)
    abs_blk = blk.abs()
    max_idx = abs_blk.argmax(dim=-1, keepdim=True)
    signed_max = blk.gather(-1, max_idx)
    d = signed_max / -8.0
    inv_d = torch.where(d != 0.0, 1.0 / torch.where(d != 0.0, d, torch.ones_like(d)), torch.zeros_like(d))
    q = torch.trunc(blk * inv_d + 8.5).clamp(0.0, 15.0)
    d = d.half().float()
    out = ((q - 8.0) * d).reshape(*xf.shape)[..., :orig_last]
    return out.to(orig_dtype)


def quant_dequant_nvfp4(x: torch.Tensor, block_size: int = 16, *, per_row: bool = False) -> torch.Tensor:
    """NVFP4 block-16 E2M1 + FP8 E4M3 block scale + per-tensor FP32 scale_2 fake quantization."""
    orig_dtype = x.dtype
    xf, orig_last = _pad_last_dim(x.to(torch.float32), block_size)
    # KV scales must never depend on later tokens or other sequences.
    if not xf.numel():
        return x.clone()
    amax = xf.abs().amax(-1, keepdim=True).unsqueeze(-1) if per_row else xf.abs().amax()
    scale_2 = amax.clamp_min(1e-24) / (6.0 * _FP8_E4M3_MAX)
    blk = xf.reshape(*xf.shape[:-1], -1, block_size)
    blk_amax = blk.abs().amax(dim=-1, keepdim=True)
    raw_blk_scale = blk_amax / (6.0 * scale_2)
    fp8_blk_scale = _cast_fp8_e4m3_roundtrip(raw_blk_scale)
    eff_scale = fp8_blk_scale * scale_2
    inv_eff = torch.where(eff_scale > 0.0, 1.0 / eff_scale.clamp_min(1e-24), torch.zeros_like(eff_scale))
    codebook = torch.tensor(E2M1_SIGNED_CODEBOOK, dtype=torch.float32, device=xf.device)
    q = _nearest_codebook_quantize(blk * inv_eff, codebook)
    out = (q * eff_scale).reshape(*xf.shape)[..., :orig_last]
    return out.to(orig_dtype)


def quant_dequant_iq4_nl(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact GGML IQ4_NL block-32 non-linear 16-entry LUT fake quantization (FP16 block scale)."""
    orig_dtype = x.dtype
    xf, orig_last = _pad_last_dim(x.to(torch.float32), block_size)
    blk = xf.reshape(*xf.shape[:-1], -1, block_size)
    abs_blk = blk.abs()
    max_idx = abs_blk.argmax(dim=-1, keepdim=True)
    signed_max = blk.gather(-1, max_idx)
    # GGML make_qx_quants scale d = -signed_max / 127.0 so largest magnitude maps near -127
    d = (signed_max / -127.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d != 0.0, 1.0 / torch.where(d != 0.0, d, torch.ones_like(d)), torch.zeros_like(d))
    lut = torch.tensor(KVALUES_IQ4NL, dtype=torch.float32, device=xf.device)
    q_val = _nearest_codebook_quantize(blk * inv_d, lut)
    out = (q_val * d).reshape(*xf.shape)[..., :orig_last]
    return out.to(orig_dtype)


def quant_dequant_nf4_row(x: torch.Tensor) -> torch.Tensor:
    """Per-row 16-level NormalFloat4 (NF4) fake quantization."""
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    inv_a = torch.where(amax > 0.0, 1.0 / amax.clamp_min(1e-12), torch.zeros_like(amax))
    codebook = torch.tensor(NF4_CODEBOOK, dtype=torch.float32, device=xf.device)
    q = _nearest_codebook_quantize(xf * inv_a, codebook)
    out = (q * amax).to(orig_dtype)
    return out


def normalize_kv_cache_dtype(dtype: str | None) -> str:
    val = (dtype or "bf16").strip().lower()
    if val not in VALID_KV_CACHE_DTYPES:
        raise ValueError(f"Unsupported kv_cache_dtype={dtype!r}; expected one of {VALID_KV_CACHE_DTYPES}")
    return val


def normalize_engram_dtype(dtype: str | None) -> str:
    val = (dtype or "bf16").strip().lower()
    if val not in VALID_ENGRAM_DTYPES:
        raise ValueError(f"Unsupported engram_dtype={dtype!r}; expected one of {VALID_ENGRAM_DTYPES}")
    return val


def quantize_dequantize_kv(x: torch.Tensor, kv_cache_dtype: str) -> torch.Tensor:
    """Apply configured KV-cache quantization-dequantization to a K or V tensor."""
    mode = normalize_kv_cache_dtype(kv_cache_dtype)
    if mode == "bf16":
        return x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
    if mode == "fp8_e4m3":
        return quant_dequant_fp8_row(x)
    if mode == "q8_0":
        return quant_dequant_q8_0(x)
    if mode == "q4_0":
        return quant_dequant_q4_0(x)
    if mode == "nvfp4":
        return quant_dequant_nvfp4(x, per_row=True)
    raise ValueError(f"Unhandled kv_cache_dtype={mode!r}")


def apply_kv_cache_hook(
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache_dtype: str = "bf16",
    *,
    v_dtype: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply KV-cache precision hook to ``(K, V)`` right before SDPA/attention consumption."""
    k_mode = normalize_kv_cache_dtype(kv_cache_dtype)
    v_mode = normalize_kv_cache_dtype(v_dtype) if v_dtype is not None else k_mode
    return quantize_dequantize_kv(k, k_mode), quantize_dequantize_kv(v, v_mode)


def quantize_dequantize_engram(x: torch.Tensor, engram_dtype: str) -> torch.Tensor:
    """Apply configured Engram / PLE lookup table precision hook."""
    mode = normalize_engram_dtype(engram_dtype)
    if mode == "bf16":
        return x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
    if mode == "native_8bit":
        return x
    if mode == "fp8_row":
        return quant_dequant_fp8_row(x)
    if mode == "q8_0":
        return quant_dequant_q8_0(x)
    if mode == "iq4_nl":
        return quant_dequant_iq4_nl(x)
    if mode == "nf4_row":
        return quant_dequant_nf4_row(x)
    raise ValueError(f"Unhandled engram_dtype={mode!r}")


def add_precision_args(parser: argparse.ArgumentParser) -> None:
    """Attach canonical ``--kv-cache-dtype`` and ``--engram-dtype`` CLI flags to an eval runner."""
    parser.add_argument(
        "--kv-cache-dtype",
        type=str,
        default="bf16",
        choices=VALID_KV_CACHE_DTYPES,
        help="KV-cache precision sweep hook applied before attention (default: bf16).",
    )
    parser.add_argument(
        "--engram-dtype",
        type=str,
        default="bf16",
        choices=VALID_ENGRAM_DTYPES,
        help="Engram / PLE lookup table precision hook (default: bf16).",
    )


def precision_metadata_fields(
    *,
    kv_cache_dtype: str = "bf16",
    engram_dtype: str = "bf16",
) -> dict[str, Any]:
    """Return canonical QuantMark v1.0 run_meta fields for KV-cache and Engram/PLE precision."""
    kv = normalize_kv_cache_dtype(kv_cache_dtype)
    eg = normalize_engram_dtype(engram_dtype)
    return {
        "requested_precision": {"kv_cache": kv, "ple_or_engram": eg},
        "simulated_precision": {},
        "quant_component_map_overrides": {},
    }
