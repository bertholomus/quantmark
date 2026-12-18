"""Basalt (`BASALTMF` v2/v3) & Strata (`STRATA`) wire-format detector and routing adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ..inspect_quant import (
    _NeedMoreBytes,
    _http_get_bytes,
    hf_list_tree,
    hf_model_info,
    hf_resolve_model_url,
    inspect_basalt_remote,
    inspect_hf_repo,
    inspect_local_path,
    parse_basalt_dense_index,
    parse_basalt_experts_layout,
    parse_basalt_toc_bytes,
)
from .base import EVAL_BACKEND_ENGINE_LOGITS, AdapterSpec, QuantAdapter


def detect_wire_format_bytes(head: bytes) -> str:
    """Identify binary container wire format from the leading bytes of a file."""
    if len(head) >= 8 and head[:8] == b"BASALTMF":
        return "basalt_mf"
    if len(head) >= 6 and head[:6] == b"STRATA":
        return "strata"
    if len(head) >= 4 and head[:4] == b"GGUF":
        return "gguf"
    if len(head) >= 10:
        hdr_len = int.from_bytes(head[:8], "little")
        if 2 <= hdr_len <= 256 * 1024 * 1024 and head[8:9] == b"{":
            return "safetensors"
    return "unknown"


def detect_basalt_wire_format(
    source: Path | str,
    *,
    is_hf_repo: bool = False,
    revision: str = "main",
    variant: str | None = None,
) -> dict[str, Any]:
    """Zero-GPU wire-format inspection for Basalt/Strata/GGUF/safetensors checkpoints.

    Returns exact wire format (`basalt_mf`, `strata`, `gguf`, `safetensors`), recommended
    routing adapter, and archive TOC entries when `basalt_mf` is detected.
    """
    if is_hf_repo:
        repo_id = str(source)
        info = hf_model_info(repo_id, revision=revision)
        sha = str(info.get("sha") or revision)
        tree = hf_list_tree(repo_id, revision=sha)
        cands = [
            e
            for e in tree
            if e["path"].lower().endswith((".basalt", ".strata", ".gguf", ".safetensors"))
            and "mmproj" not in e["path"].lower()
        ]
        if variant:
            cands = [e for e in cands if variant.lower() in e["path"].lower()]
        if not cands:
            raise FileNotFoundError(f"No model weight files found in {repo_id} @ {sha[:12]}")
        pick = cands[0]
        url = hf_resolve_model_url(repo_id, sha, pick["path"])
        head = _http_get_bytes(url, byte_range=(0, min(int(pick["size"]) - 1, 8191)))
        wire = detect_wire_format_bytes(head)
        out: dict[str, Any] = {
            "source": repo_id,
            "revision": sha,
            "inspected_file": pick["path"],
            "file_bytes": int(pick["size"]),
            "wire_format": wire,
        }
        if wire == "basalt_mf":
            ver, entries = parse_basalt_toc_bytes(head)
            out["basalt_version"] = ver
            out["entries"] = {e["name"]: e["size"] for e in entries}
            out["recommended_adapter"] = "basalt"
            out["recommended_eval_backend"] = EVAL_BACKEND_ENGINE_LOGITS
        elif wire == "strata":
            out["recommended_adapter"] = "strata"
            out["recommended_eval_backend"] = EVAL_BACKEND_ENGINE_LOGITS
        elif wire == "gguf":
            out["recommended_adapter"] = "gguf"
            out["recommended_eval_backend"] = "dequant_ref_only"
        elif wire == "safetensors":
            out["recommended_adapter"] = "hf_quant"
            out["recommended_eval_backend"] = "dequant_ref_only"
        else:
            out["recommended_adapter"] = "unknown"
            out["recommended_eval_backend"] = EVAL_BACKEND_ENGINE_LOGITS
        return out

    p = Path(source)
    if p.is_dir():
        cands_l = sorted(
            fp for fp in p.rglob("*")
            if fp.is_file() and fp.suffix.lower() in (".basalt", ".strata", ".gguf", ".safetensors")
        )
        if variant:
            cands_l = [f for f in cands_l if variant.lower() in str(f.relative_to(p)).lower()]
        if not cands_l:
            raise FileNotFoundError(f"No weight files found in {p}")
        fp = cands_l[0]
    else:
        fp = p
    with fp.open("rb") as f:
        head = f.read(8192)
    wire = detect_wire_format_bytes(head)
    out = {
        "source": str(fp.name),
        "revision": None,
        "inspected_file": str(fp.relative_to(p)) if p.is_dir() else fp.name,
        "file_bytes": fp.stat().st_size,
        "wire_format": wire,
    }
    if wire == "basalt_mf":
        try:
            ver, entries = parse_basalt_toc_bytes(head)
        except _NeedMoreBytes as need:
            if need.min_needed > out["file_bytes"]:
                raise ValueError(
                    f"Truncated BASALTMF table of contents: need {need.min_needed}B, file is {out['file_bytes']}B"
                ) from need
            with fp.open("rb") as f:
                head = f.read(need.min_needed)
            ver, entries = parse_basalt_toc_bytes(head)
        out["basalt_version"] = ver
        out["entries"] = {e["name"]: e["size"] for e in entries}
        out["recommended_adapter"] = "basalt"
        out["recommended_eval_backend"] = EVAL_BACKEND_ENGINE_LOGITS
    elif wire == "strata":
        out["recommended_adapter"] = "strata"
        out["recommended_eval_backend"] = EVAL_BACKEND_ENGINE_LOGITS
    elif wire == "gguf":
        out["recommended_adapter"] = "gguf"
        out["recommended_eval_backend"] = "dequant_ref_only"
    elif wire == "safetensors":
        out["recommended_adapter"] = "hf_quant"
        out["recommended_eval_backend"] = "dequant_ref_only"
    else:
        out["recommended_adapter"] = "unknown"
        out["recommended_eval_backend"] = EVAL_BACKEND_ENGINE_LOGITS
    return out


class BasaltAdapter(QuantAdapter):
    """Basalt (`BASALTMF` v2/v3) metadata/TOC reader & `engine_full_logits` routing adapter."""

    format_name = "basalt"

    def __init__(
        self,
        source: Path | str,
        *,
        is_hf_repo: bool = False,
        revision: str = "main",
        variant: str | None = None,
        kv_cache_dtype: str = "bf16",
        engram_dtype: str = "bf16",
        visibility: str = "public",
    ):
        self._is_hf = is_hf_repo
        self._probe = detect_basalt_wire_format(source, is_hf_repo=is_hf_repo, revision=revision, variant=variant)
        self._entries: dict[str, int] = dict(self._probe.get("entries") or {})
        self._tensor_names: list[str] = []

        if not is_hf_repo and self._probe["wire_format"] == "basalt_mf":
            fp = Path(source)
            if fp.is_dir():
                fp = fp / self._probe["inspected_file"]
            with fp.open("rb") as f:
                head = f.read(16384)
                try:
                    _, entries = parse_basalt_toc_bytes(head)
                except _NeedMoreBytes as need:
                    f.seek(0)
                    head = f.read(need.min_needed)
                    _, entries = parse_basalt_toc_bytes(head)
                by_name = {e["name"]: e for e in entries}
                if "dense.index" in by_name:
                    di = by_name["dense.index"]
                    f.seek(di["offset"])
                    txt = f.read(di["size"]).decode("utf-8", errors="replace")
                    self._tensor_names.extend(t.name for t in parse_basalt_dense_index(txt))
                if "experts.layout" in by_name:
                    el = by_name["experts.layout"]
                    f.seek(el["offset"])
                    txt = f.read(el["size"]).decode("utf-8", errors="replace")
                    self._tensor_names.extend(t.name for t in parse_basalt_experts_layout(txt))

        super().__init__(
            AdapterSpec(
                source=str(source),
                format_name="basalt",
                eval_backend=EVAL_BACKEND_ENGINE_LOGITS,
                revision=self._probe.get("revision"),
                variant=variant,
                kv_cache_dtype=kv_cache_dtype,
                engram_dtype=engram_dtype,
                visibility=visibility,
                extra={"wire_format": self._probe["wire_format"], "entries": self._entries},
            )
        )

    def list_tensors(self) -> list[str]:
        return sorted(self._tensor_names)

    def load_tensor(
        self,
        name: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "BASALTMF v2/v3 stores packed custom expert/dense slabs; evaluate via eval_backend='engine_full_logits' "
            "or convert embedded GGUF slabs before dequant_ref_only scoring."
        )

    def autopsy(self) -> dict[str, Any]:
        if self._is_hf:
            return inspect_hf_repo(self.spec.source, revision=self.spec.revision or "main", variant=self.spec.variant)
        return inspect_local_path(Path(self.spec.source), variant=self.spec.variant)
