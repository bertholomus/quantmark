"""Local EXL3 adapter with a caller-supplied trellis decoder."""
from __future__ import annotations

import os
import sys

from pathlib import Path
from typing import Any, Callable

import torch
from safetensors import safe_open

from ..inspect_quant import local_files, select_safetensors, st_report
from .base import EVAL_BACKEND_DEQUANT_REF, AdapterSpec, QuantAdapter

def exl3_runtime_available() -> bool:
    """Return True if `exllamav3` is importable in the active Python environment."""
    try:
        import exllamav3  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


class EXL3Adapter(QuantAdapter):
    """Layer-streamed EXL3 safetensors adapter (`*.trellis` + `.suh`/`.svh` + unquantized dense weights).

    Trellis tensors require an explicit family-specific dequant_fn.
    """

    format_name = "exl3"

    def __init__(
        self,
        ckpt_dir: Path | str,
        *,
        dequant_fn: Callable[[dict[str, torch.Tensor], torch.device | str, torch.dtype], torch.Tensor] | None = None,
        variant: str | None = None,
        kv_cache_dtype: str = "bf16",
        engram_dtype: str = "bf16",
        visibility: str = "public",
    ):
        self.ckpt_dir = Path(ckpt_dir)
        if not self.ckpt_dir.exists():
            raise FileNotFoundError(f"EXL3 checkpoint path not found: {self.ckpt_dir}")
        self._dequant_fn = dequant_fn
        self._raw_to_shard: dict[str, str] = {}
        self._logical: dict[str, dict[str, Any]] = {}

        files = local_files(self.ckpt_dir)
        raw, owners = select_safetensors(files, variant)
        suffixed_trellis = [k for k in raw if ".trellis." in k]
        if suffixed_trellis:
            raise ValueError(
                f"Unsupported suffixed trellis checkpoint variant ({suffixed_trellis[0]!r}); "
                "EXL3Adapter only supports canonical *.trellis tensors"
            )
        if any(k.endswith(".trellis") for k in raw) and not callable(dequant_fn):
            raise RuntimeError("EXL3 trellis checkpoint requires a dequant_fn decoder")
        self._report = st_report(files, raw, owners, self.ckpt_dir.name)
        self._raw_to_shard = {key: str(files[name]["full"]) for key, name in owners.items()}
        raw_keys = set(self._raw_to_shard.keys())
        consumed: set[str] = set()
        for k in sorted(raw_keys):
            if k.endswith(".trellis"):
                stem = k[: -len(".trellis")]
                parts = {"trellis": k}
                consumed.add(k)
                for suf in ("suh", "svh", "mcg", "mul1"):
                    ck = f"{stem}.{suf}"
                    if ck in raw_keys:
                        parts[suf] = ck
                        consumed.add(ck)
                self._logical[f"{stem}.weight"] = {"kind": "exl3", "parts": parts}
        for k in sorted(raw_keys - consumed):
            self._logical[k] = {"kind": "plain", "key": k}

        super().__init__(
            AdapterSpec(
                source=self.ckpt_dir.name,
                format_name="exl3",
                eval_backend=EVAL_BACKEND_DEQUANT_REF,
                kv_cache_dtype=kv_cache_dtype,
                engram_dtype=engram_dtype,
                visibility=visibility,
                extra={
                    "exllamav3_importable": exl3_runtime_available(),
                    "n_trellis_tensors": sum(1 for v in self._logical.values() if v["kind"] == "exl3"),
                },
            )
        )

    def _read_raw(self, raw_name: str) -> torch.Tensor:
        shard = self._raw_to_shard[raw_name]
        with safe_open(shard, framework="pt", device="cpu") as f:
            return f.get_tensor(raw_name)

    def list_tensors(self) -> list[str]:
        return sorted(self._logical.keys())

    def tensor_kind(self, name: str) -> str:
        return str(self._logical[name]["kind"])

    def load_tensor(
        self,
        name: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if name not in self._logical:
            raise KeyError(f"Tensor {name!r} not found in EXL3 checkpoint")
        entry = self._logical[name]
        if entry["kind"] == "plain":
            return self._read_raw(entry["key"]).to(device=device, dtype=dtype)

        parts_tensors = {role: self._read_raw(raw_k) for role, raw_k in entry["parts"].items()}
        return self._dequant_fn(parts_tensors, device, dtype)

    def autopsy(self) -> dict[str, Any]:
        return self._report
