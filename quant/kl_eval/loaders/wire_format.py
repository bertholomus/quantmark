"""Wire-format detector for QuantMark checkpoints (GGUF and safetensors)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..inspect_quant import (
    _http_get_bytes,
    hf_list_tree,
    hf_model_info,
    hf_resolve_model_url,
)
from .base import EVAL_BACKEND_DEQUANT_REF, EVAL_BACKEND_ENGINE_LOGITS


def detect_wire_format_bytes(head: bytes) -> str:
    """Identify binary container wire format from the leading bytes of a file."""
    if len(head) >= 4 and head[:4] == b"GGUF":
        return "gguf"
    if len(head) >= 10:
        hdr_len = int.from_bytes(head[:8], "little")
        if 2 <= hdr_len <= 256 * 1024 * 1024 and head[8:9] == b"{":
            return "safetensors"
    return "unknown"


def detect_wire_format(
    source: Path | str,
    *,
    is_hf_repo: bool = False,
    revision: str = "main",
    variant: str | None = None,
) -> dict[str, Any]:
    """Zero-GPU wire-format inspection for GGUF and safetensors checkpoints."""
    if is_hf_repo:
        repo_id = str(source)
        info = hf_model_info(repo_id, revision=revision)
        sha = str(info.get("sha") or revision)
        tree = hf_list_tree(repo_id, revision=sha)
        cands = [
            e
            for e in tree
            if e["path"].lower().endswith((".gguf", ".safetensors"))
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
        if wire == "gguf":
            out["recommended_adapter"] = "gguf"
            out["recommended_eval_backend"] = EVAL_BACKEND_DEQUANT_REF
        elif wire == "safetensors":
            out["recommended_adapter"] = "hf_quant"
            out["recommended_eval_backend"] = EVAL_BACKEND_DEQUANT_REF
        else:
            out["recommended_adapter"] = "unknown"
            out["recommended_eval_backend"] = EVAL_BACKEND_ENGINE_LOGITS
        return out

    p = Path(source)
    if p.is_dir():
        cands_l = sorted(
            fp for fp in p.rglob("*")
            if fp.is_file() and fp.suffix.lower() in (".gguf", ".safetensors")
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
    if wire == "gguf":
        out["recommended_adapter"] = "gguf"
        out["recommended_eval_backend"] = EVAL_BACKEND_DEQUANT_REF
    elif wire == "safetensors":
        out["recommended_adapter"] = "hf_quant"
        out["recommended_eval_backend"] = EVAL_BACKEND_DEQUANT_REF
    else:
        out["recommended_adapter"] = "unknown"
        out["recommended_eval_backend"] = EVAL_BACKEND_ENGINE_LOGITS
    return out
