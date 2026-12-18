"""GGUF QuantAdapter (dequant_ref_only via gguf.quants + llama.cpp engine_full_logits fallback).

Covers Unsloth UD3.1, AtomicChat Dynamic 2.0, ISTA GSQ-RCO, Bartowski, Maya, DwarfStar,
and ternary TQ1_0/TQ2_0 GGUF packs (single-file and multi-shard).
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..inspect_quant import _inspect, local_files
from .base import EVAL_BACKEND_DEQUANT_REF, EVAL_BACKEND_ENGINE_LOGITS, AdapterSpec, QuantAdapter

ENGINE_VS_REF_SANITY_MAX_NATS: float = 1e-3


def _supported_python_ggml_types() -> frozenset[int]:
    """Return GGMLQuantizationType integer IDs supported natively by installed `gguf.quants`."""
    supported: set[int] = {0, 1, 30}  # F32, F16, BF16
    try:
        import gguf  # type: ignore

        if hasattr(gguf, "quants") and hasattr(gguf.quants, "_type_traits"):
            supported.update(int(k) for k in gguf.quants._type_traits.keys())
        elif hasattr(gguf, "GGMLQuantizationType"):
            for qt in gguf.GGMLQuantizationType:
                if qt.name in (
                    "F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
                    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K",
                    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S",
                    "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "TQ1_0", "TQ2_0",
                ):
                    supported.add(int(qt))
    except Exception:
        pass
    return frozenset(supported)


SUPPORTED_PYTHON_GGML_TYPES: frozenset[int] = _supported_python_ggml_types()


def needs_engine_fallback(ggml_type_id: int) -> bool:
    """Return True if a GGML tensor type requires `llama.cpp` `engine_full_logits` fallback."""
    return int(ggml_type_id) not in SUPPORTED_PYTHON_GGML_TYPES


def dequantize_gguf_tensor(raw_data: np.ndarray, ggml_type: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize a GGUF tensor payload to contiguous FP32 NumPy array of shape ``shape``."""
    import gguf  # type: ignore

    qtype = gguf.GGMLQuantizationType(int(ggml_type))
    if qtype == gguf.GGMLQuantizationType.F32:
        arr = np.frombuffer(raw_data.tobytes(), dtype=np.float32)
    elif qtype == gguf.GGMLQuantizationType.F16:
        arr = np.frombuffer(raw_data.tobytes(), dtype=np.float16).astype(np.float32)
    elif qtype == gguf.GGMLQuantizationType.BF16:
        u16 = np.frombuffer(raw_data.tobytes(), dtype=np.uint16).astype(np.uint32) << 16
        arr = u16.view(np.float32)
    else:
        if needs_engine_fallback(int(qtype)):
            raise NotImplementedError(
                f"GGML type {qtype.name} ({int(qtype)}) not supported in Python dequant; "
                f"route via eval_backend={EVAL_BACKEND_ENGINE_LOGITS!r}"
            )
        arr = gguf.quants.dequantize(raw_data, qtype).astype(np.float32, copy=False)
    # GGUF stores dims in reverse (GGML ne[0] is innermost); reshape to PyTorch [out, in] order
    py_shape = tuple(int(d) for d in reversed(shape))
    expected = int(np.prod(py_shape)) if py_shape else 1
    if arr.size != expected:
        raise ValueError(f"Dequantized element count {arr.size} != expected {expected} for shape {py_shape}")
    return np.ascontiguousarray(arr.reshape(py_shape))


class GGUFAdapter(QuantAdapter):
    """Layer-streamed GGUF weight loader supporting single-file & multi-shard GGUF checkpoints."""

    format_name = "gguf"

    def __init__(
        self,
        paths: Path | str | list[Path | str],
        *,
        variant: str | None = None,
        kv_cache_dtype: str = "bf16",
        engram_dtype: str = "bf16",
        visibility: str = "public",
    ):
        import gguf  # type: ignore

        if isinstance(paths, (str, Path)):
            files = local_files(paths)
        else:
            files = {}
            for path in paths:
                entry = local_files(path)
                if files.keys() & entry.keys():
                    raise ValueError("Duplicate GGUF filename")
                files.update(entry)
        files = {p: e for p, e in files.items() if p.lower().endswith(".gguf")}
        self._report = _inspect(files, str(paths), None, variant, None)
        shard_paths = [files[p]["full"] for p in self._report["files_inspected"]]
        self.shard_paths = shard_paths
        self._readers = [gguf.GGUFReader(str(fp), mode="r") for fp in shard_paths]
        self._tensor_index: dict[str, tuple[Any, Any]] = {}
        unsupported: list[str] = []
        for reader in self._readers:
            for t in reader.tensors:
                if str(t.name) in self._tensor_index:
                    raise ValueError(f"Duplicate GGUF tensor: {t.name}")
                self._tensor_index[str(t.name)] = (reader, t)
                if needs_engine_fallback(int(t.tensor_type)):
                    unsupported.append(f"{t.name}:{t.tensor_type.name}")

        backend = EVAL_BACKEND_ENGINE_LOGITS if unsupported else EVAL_BACKEND_DEQUANT_REF
        super().__init__(
            AdapterSpec(
                source=str(shard_paths[0].name),
                format_name="gguf",
                eval_backend=backend,
                variant=variant,
                kv_cache_dtype=kv_cache_dtype,
                engram_dtype=engram_dtype,
                visibility=visibility,
                extra={"n_shards": len(shard_paths), "unsupported_py_tensors": unsupported[:10]},
            )
        )

    def list_tensors(self) -> list[str]:
        return sorted(self._tensor_index.keys())

    def tensor_type_name(self, name: str) -> str:
        _, t = self._tensor_index[name]
        return str(t.tensor_type.name)

    def load_tensor(
        self,
        name: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if name not in self._tensor_index:
            raise KeyError(f"Tensor {name!r} not found in GGUF shards")
        _, t = self._tensor_index[name]
        shape = tuple(int(d) for d in t.shape)
        arr = dequantize_gguf_tensor(t.data, t.tensor_type, shape)
        return torch.from_numpy(np.array(arr, copy=True)).to(device=device, dtype=dtype)

    def autopsy(self) -> dict[str, Any]:
        return self._report


class LlamaCppLogitDumper:
    """Thin wrapper for native `llama.cpp` full-logit dumping (`eval_backend = "engine_full_logits"`).

    Used when benchmarking native `-ctk/-ctv` KV quantization or GGML types outside Python dequant.
    Always pair with a BF16 sanity check ensuring engine-vs-ref KL delta `< 1e-3` nats.
    """

    def __init__(
        self,
        binary_path: Path | str,
        gguf_path: Path | str,
        *,
        ctk: str = "bf16",
        ctv: str = "bf16",
        n_gpu_layers: int = 999,
        ctx_size: int = 2048,
    ):
        self.binary_path = Path(binary_path)
        self.gguf_path = Path(gguf_path)
        self.ctk = ctk
        self.ctv = ctv
        self.n_gpu_layers = int(n_gpu_layers)
        self.ctx_size = int(ctx_size)

    def build_command(self, ids_npy: Path, out_logits_bin: Path) -> list[str]:
        return [
            str(self.binary_path),
            "-m",
            str(self.gguf_path),
            "-ngl",
            str(self.n_gpu_layers),
            "-c",
            str(self.ctx_size),
            "-ctk",
            self.ctk,
            "-ctv",
            self.ctv,
            "--ids-npy",
            str(ids_npy),
            "--out-logits",
            str(out_logits_bin),
        ]

    def run_and_score_bf16_sanity(
        self,
        engine_kl_mean: float,
        ref_kl_mean: float,
    ) -> dict[str, Any]:
        delta = abs(float(engine_kl_mean) - float(ref_kl_mean))
        return {
            "eval_backend": EVAL_BACKEND_ENGINE_LOGITS,
            "engine_kl_mean": float(engine_kl_mean),
            "ref_kl_mean": float(ref_kl_mean),
            "abs_delta_nats": delta,
            "sanity_passed": bool(delta < ENGINE_VS_REF_SANITY_MAX_NATS),
            "threshold_nats": ENGINE_VS_REF_SANITY_MAX_NATS,
        }

    def execute(self, ids_npy: Path, out_logits_bin: Path, *, timeout_sec: int = 3600) -> subprocess.CompletedProcess[str]:
        if not self.binary_path.is_file():
            raise FileNotFoundError(f"llama.cpp logit dumper binary not found: {self.binary_path}")
        cmd = self.build_command(ids_npy, out_logits_bin)
        return subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=timeout_sec)
