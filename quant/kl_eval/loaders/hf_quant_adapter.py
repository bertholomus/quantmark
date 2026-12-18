"""HF Safetensors QuantAdapter: NVFP4, Block-FP8, AWQ INT4, and BF16/FP16 (local or zero-disk HTTP Range)."""
from __future__ import annotations

import concurrent.futures as cf
import json
import struct
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from ..inspect_quant import (
    _auth_headers,
    hf_list_tree,
    hf_model_info,
    hf_resolve_model_url,
    local_files,
    read_json_entry,
    select_safetensors,
    st_report,
)
from .base import EVAL_BACKEND_DEQUANT_REF, AdapterSpec, QuantAdapter

# IEEE / NVFP4 FP4 E2M1 nibble lookup table (bit3 = sign, bits2..0 = magnitude index)
_E2M1_NIBBLE_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

# AWQ INT4 packed int32 nibble order (AutoAWQ / vLLM standard)
_AWQ_NIBBLE_ORDER: tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)

_ST_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
if hasattr(torch, "float8_e4m3fn"):
    _ST_DTYPE_TO_TORCH["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _ST_DTYPE_TO_TORCH["F8_E5M2"] = torch.float8_e5m2


def dequant_nvfp4(
    weight_u8: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor | float | None = None,
    *,
    block_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed NVFP4 ``weight`` (uint8, 2× E2M1 nibbles/byte) + block-16 FP8 scale + FP32 scale_2.

    Supports both 2D ``[out, in//2]`` and 3D MoE ``[E, out, in//2]`` tensors.
    """
    dev = weight_u8.device
    u8 = weight_u8.to(torch.int64)
    lo = u8 & 0x0F
    hi = (u8 >> 4) & 0x0F
    unpacked_idx = torch.stack((lo, hi), dim=-1).reshape(*weight_u8.shape[:-1], weight_u8.shape[-1] * 2)
    lut = torch.tensor(_E2M1_NIBBLE_LUT, dtype=torch.float32, device=dev)
    vals = lut[unpacked_idx]

    in_dim = int(vals.shape[-1])
    if in_dim % block_size != 0:
        raise ValueError(f"NVFP4 unpacked last dim {in_dim} not divisible by block_size={block_size}")
    sc = weight_scale.to(device=dev, dtype=torch.float32)
    vals_blk = vals.reshape(*vals.shape[:-1], in_dim // block_size, block_size)
    # Broadcast block scale cleanly
    if sc.ndim == vals_blk.ndim - 1:
        sc = sc.unsqueeze(-1)
    out = (vals_blk * sc).reshape(*vals.shape)

    if weight_scale_2 is not None:
        s2 = (
            weight_scale_2.to(device=dev, dtype=torch.float32)
            if isinstance(weight_scale_2, torch.Tensor)
            else torch.tensor(float(weight_scale_2), dtype=torch.float32, device=dev)
        )
        if s2.numel() == 1:
            s2 = s2.reshape(())
        elif out.ndim == 3 and s2.shape in ((out.size(0),), (out.size(0), 1, 1)):
            s2 = s2.reshape(-1, 1, 1)
        else:
            raise ValueError(f"Expected scalar or per-expert NVFP4 secondary scale, got {s2.shape}")
        out = out * s2
    return out.to(dtype)


def dequant_block_fp8(
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    *,
    block_shape: tuple[int, int] = (128, 128),
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize FP8 E4M3 weights with block-wise, per-row, or per-tensor ``weight_scale_inv``."""
    wf = weight_fp8.to(torch.float32)
    sc = weight_scale_inv.to(device=wf.device, dtype=torch.float32)
    if sc.numel() == 1:
        return (wf * sc.reshape(())).to(dtype)
    if sc.shape == wf.shape:
        return (wf * sc).to(dtype)
    if wf.ndim not in (2, 3):
        raise ValueError("Expected FP8 matrix or expert stack")
    rows, cols = wf.shape[-2:]
    if (wf.ndim == 2 and sc.shape == (rows,)) or sc.shape == wf.shape[:-1]:
        return (wf * sc.unsqueeze(-1)).to(dtype)
    if sc.shape == (*wf.shape[:-1], 1):
        return (wf * sc).to(dtype)
    bo, bi = block_shape
    if bo <= 0 or bi <= 0 or sc.shape != (*wf.shape[:-2], (rows+bo-1)//bo, (cols+bi-1)//bi):
        raise ValueError(f"Wrong FP8 scale grid {sc.shape} for {wf.shape}, blocks {block_shape}")
    scales = sc.repeat_interleave(bo, -2)[..., :rows, :].repeat_interleave(bi, -1)
    return (wf * scales[..., :cols]).to(dtype)


def dequant_awq_int4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    *,
    group_size: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize AutoAWQ packed INT4 ``qweight`` (int32) + ``scales`` + ``qzeros`` into ``[out, in]``."""
    dev = qweight.device
    shifts = torch.tensor([o * 4 for o in _AWQ_NIBBLE_ORDER], dtype=torch.int32, device=dev)

    # qweight shape: [in_features, out_features // 8] (AutoAWQ layout)
    qw = qweight.to(torch.int32).unsqueeze(-1)
    unpacked_w = ((qw >> shifts) & 0x0F).reshape(qweight.shape[0], qweight.shape[1] * 8).to(torch.float32)

    qz = qzeros.to(device=dev, dtype=torch.int32).unsqueeze(-1)
    unpacked_z = ((qz >> shifts) & 0x0F).reshape(qzeros.shape[0], qzeros.shape[1] * 8).to(torch.float32)

    sc = scales.to(device=dev, dtype=torch.float32)
    in_f = int(unpacked_w.shape[0])
    n_groups = int(sc.shape[0])
    gs = group_size if group_size is not None else max(1, (in_f + n_groups - 1) // n_groups)

    sc_exp = sc.repeat_interleave(gs, dim=0)[:in_f, :]
    z_exp = unpacked_z.repeat_interleave(gs, dim=0)[:in_f, :]
    # Return standard PyTorch nn.Linear weight layout [out_features, in_features]
    w_in_out = (unpacked_w - z_exp) * sc_exp
    return w_in_out.transpose(0, 1).contiguous().to(dtype)


class RemoteSafetensorsPool:
    """Zero-disk HTTP Range reader for remote HuggingFace safetensors shards."""

    def __init__(self, repo_id: str, revision: str, *, workers: int = 8, part_bytes: int = 32 << 20):
        self.repo_id = repo_id
        self.revision = revision
        self.part_bytes = part_bytes
        self._pool = cf.ThreadPoolExecutor(max_workers=workers)
        self._lock = threading.Lock()
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _get_range(self, filename: str, start: int, end_excl: int) -> bytes:
        url = hf_resolve_model_url(self.repo_id, self.revision, filename)
        hdrs = _auth_headers()
        hdrs["Range"] = f"bytes={start}-{end_excl - 1}"
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                if len(data) != end_excl - start:
                    raise IOError(f"Short HTTP Range read: {len(data)} != {end_excl - start}")
                return data
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
        raise RuntimeError(f"Unreachable retry loop for {filename}")

    def header(self, filename: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if filename in self._headers:
                return self._headers[filename]
        raw8 = self._get_range(filename, 0, 8)
        n = struct.unpack("<Q", raw8)[0]
        hdr = json.loads(self._get_range(filename, 8, 8 + n).decode("utf-8"))
        with self._lock:
            self._headers[filename] = (8 + n, hdr)
        return 8 + n, hdr

    def read_tensor(self, filename: str, tensor_name: str) -> torch.Tensor:
        base_off, hdr = self.header(filename)
        info = hdr[tensor_name]
        a = base_off + int(info["data_offsets"][0])
        b = base_off + int(info["data_offsets"][1])
        buf = bytearray(b - a)
        futs = [(p, self._pool.submit(self._get_range, filename, p, min(b, p + self.part_bytes))) for p in range(a, b, self.part_bytes)]
        for p, fu in futs:
            d = fu.result()
            buf[p - a : p - a + len(d)] = d
        dt_str = str(info["dtype"])
        if dt_str not in _ST_DTYPE_TO_TORCH:
            raise ValueError(f"Unsupported safetensors dtype {dt_str!r} for {tensor_name}")
        raw = torch.frombuffer(buf, dtype=torch.uint8)
        return raw.view(_ST_DTYPE_TO_TORCH[dt_str]).reshape(info["shape"]).clone()

    def close(self) -> None:
        self._pool.shutdown(wait=False)


class HFQuantAdapter(QuantAdapter):
    """Unified safetensors adapter supporting BF16/FP16, NVFP4, Block-FP8, and AWQ INT4."""

    format_name = "hf_quant"

    def __init__(
        self,
        source: Path | str,
        *,
        is_hf_repo: bool = False,
        revision: str = "main",
        kv_cache_dtype: str = "bf16",
        engram_dtype: str = "bf16",
        visibility: str = "public",
        workers: int = 8,
        variant: str | None = None,
    ):
        self._is_hf = is_hf_repo
        self._local_dir: Path | None = None
        self._remote_pool: RemoteSafetensorsPool | None = None
        self._raw_to_shard: dict[str, str] = {}
        self._logical_map: dict[str, dict[str, str]] = {}
        resolved_rev: str | None = None

        if is_hf_repo:
            repo_id = str(source)
            info = hf_model_info(repo_id, revision=revision)
            resolved_rev = str(info.get("sha") or revision)
            tree = hf_list_tree(repo_id, revision=resolved_rev)
            self._remote_pool = RemoteSafetensorsPool(repo_id, resolved_rev, workers=workers)
            files = {e["path"]: dict(e, url=hf_resolve_model_url(repo_id, resolved_rev, e["path"])) for e in tree}
        else:
            files = local_files(source)
        raw, owners = select_safetensors(files, variant, workers)
        suffixed_trellis = [k for k in raw if ".trellis." in k]
        if suffixed_trellis:
            raise ValueError(
                f"Unsupported suffixed trellis checkpoint variant ({suffixed_trellis[0]!r}); "
                "cannot load packed trellis weights as plain safetensors"
            )
        if any(k.endswith(".trellis") for k in raw):
            raise RuntimeError("EXL3 trellis checkpoint needs a local EXL3Adapter with a dequant_fn decoder")
        q8_keys = [k for k in raw if k.endswith(".q8")]
        if q8_keys:
            raise ValueError(
                f"Unsupported packed Q8_EXLR8 checkpoint ({q8_keys[0]!r}); "
                "cannot load packed Q8 weights as plain safetensors"
            )
        bnb_keys = [
            k
            for k in raw
            if ".quant_state.bitsandbytes__" in k
            or (
                k.endswith(".weight")
                and str((raw.get(k) or {}).get("dtype") or "") in ("U8", "I8")
                and f"{k[:-len('.weight')]}.absmax" in raw
            )
        ]
        if bnb_keys:
            raise ValueError(
                f"Unsupported packed BNB_NF4/bitsandbytes checkpoint ({bnb_keys[0]!r}); "
                "cannot load packed NF4/INT4 weights as plain safetensors"
            )
        self._raw_meta = raw
        self._report = st_report(files, raw, owners, str(source), resolved_rev)
        self._raw_to_shard = {key: str(files[name].get("full", name)) for key, name in owners.items()}
        self._block_shape = (128, 128)
        for name in ("config.json", "quantization_config.json", "quantize_config.json"):
            if name in files:
                cfg = read_json_entry(files[name])
                qcfg = cfg.get("quantization_config")
                block = (qcfg if isinstance(qcfg, dict) else cfg).get("weight_block_size")
                if block is not None:
                    self._block_shape = tuple(block)
                    break
        self._build_logical_index()
        detected_fmt = self._infer_format_name()
        self.format_name = detected_fmt
        super().__init__(
            AdapterSpec(
                source=str(source),
                format_name=detected_fmt,
                eval_backend=EVAL_BACKEND_DEQUANT_REF,
                revision=resolved_rev,
                kv_cache_dtype=kv_cache_dtype,
                engram_dtype=engram_dtype,
                visibility=visibility,
            )
        )

    def _build_logical_index(self) -> None:
        raw_keys = set(self._raw_to_shard.keys())
        consumed: set[str] = set()
        for k in sorted(raw_keys):
            if k.endswith(".qweight"):
                stem = k[: -len(".qweight")]
                logical = f"{stem}.weight"
                entry = {"kind": "awq", "qweight": k}
                for comp in ("scales", "qzeros"):
                    ck = f"{stem}.{comp}"
                    if ck in raw_keys:
                        entry[comp] = ck
                        consumed.add(ck)
                consumed.add(k)
                self._logical_map[logical] = entry
            elif k.endswith(".weight"):
                stem = k[: -len(".weight")]
                w_dt = str((self._raw_meta.get(k) or {}).get("dtype") or "")
                s1 = f"{stem}.weight_scale"
                s_inv = f"{stem}.weight_scale_inv"
                s2 = f"{stem}.weight_scale_2"
                parent, _, leaf = stem.rpartition(".")
                if leaf.startswith("shard_") and parent:
                    if s1 not in raw_keys and s_inv not in raw_keys:
                        s1, s_inv = parent + ".weight_scale", parent + ".weight_scale_inv"
                    if s2 not in raw_keys:
                        s2 = parent + ".weight_scale_2"
                scale_name = s1 if s1 in raw_keys else (s_inv if s_inv in raw_keys else None)
                if w_dt in ("U8", "I8") and scale_name is not None and s2 in raw_keys:
                    self._logical_map[k] = {"kind": "nvfp4", "weight": k, "weight_scale": scale_name, "weight_scale_2": s2}
                    consumed.update((k, scale_name, s2))
                elif s_inv in raw_keys:
                    self._logical_map[k] = {"kind": "block_fp8", "weight": k, "weight_scale_inv": s_inv}
                    consumed.update((k, s_inv))
                elif s1 in raw_keys:
                    self._logical_map[k] = {"kind": "block_fp8", "weight": k, "weight_scale_inv": s1}
                    consumed.update((k, s1))
                else:
                    self._logical_map[k] = {"kind": "plain", "weight": k}
                    consumed.add(k)
        for k in sorted(raw_keys - consumed):
            if not k.endswith((".input_scale", ".activation_scale", ".g_idx")):
                self._logical_map[k] = {"kind": "plain", "weight": k}

    def _infer_format_name(self) -> str:
        kinds = {v["kind"] for v in self._logical_map.values()}
        if "nvfp4" in kinds:
            return "nvfp4"
        if "awq" in kinds:
            return "awq"
        if "block_fp8" in kinds:
            return "fp8"
        return "safetensors"

    def _read_raw(self, raw_name: str) -> torch.Tensor:
        shard = self._raw_to_shard[raw_name]
        if self._remote_pool is not None:
            return self._remote_pool.read_tensor(shard, raw_name)
        with safe_open(shard, framework="pt", device="cpu") as f:
            return f.get_tensor(raw_name)

    def list_tensors(self) -> list[str]:
        return sorted(self._logical_map.keys())

    def load_tensor(
        self,
        name: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if name not in self._logical_map:
            raise KeyError(f"Logical tensor {name!r} not found")
        spec = self._logical_map[name]
        kind = spec["kind"]
        if kind == "plain":
            return self._read_raw(spec["weight"]).to(device=device, dtype=dtype)
        if kind == "nvfp4":
            w = self._read_raw(spec["weight"]).to(device=device)
            s1 = self._read_raw(spec["weight_scale"]).to(device=device)
            s2 = self._read_raw(spec["weight_scale_2"]).to(device=device)
            return dequant_nvfp4(w, s1, s2, dtype=dtype)
        if kind == "block_fp8":
            w = self._read_raw(spec["weight"]).to(device=device)
            si = self._read_raw(spec["weight_scale_inv"]).to(device=device)
            return dequant_block_fp8(w, si, block_shape=self._block_shape, dtype=dtype)
        if kind == "awq":
            qw = self._read_raw(spec["qweight"]).to(device=device)
            sc = self._read_raw(spec["scales"]).to(device=device)
            qz = self._read_raw(spec["qzeros"]).to(device=device)
            return dequant_awq_int4(qw, sc, qz, dtype=dtype)
        raise ValueError(f"Unknown HFQuantAdapter tensor kind: {kind!r}")

    def autopsy(self) -> dict[str, Any]:
        return self._report

    def close(self) -> None:
        if self._remote_pool is not None:
            self._remote_pool.close()
