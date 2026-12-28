"""Unified QuantMark community quant loader adapters (GGUF, EXL3, MLX, NVFP4/FP8/AWQ safetensors)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .wire_format import detect_wire_format, detect_wire_format_bytes
from .base import (
    EVAL_BACKEND_DEQUANT_REF,
    EVAL_BACKEND_ENGINE_LOGITS,
    VALID_EVAL_BACKENDS,
    AdapterSpec,
    QuantAdapter,
)
from .exl3_adapter import EXL3Adapter, exl3_runtime_available
from .gguf_adapter import (
    ENGINE_VS_REF_SANITY_MAX_NATS,
    SUPPORTED_PYTHON_GGML_TYPES,
    GGUFAdapter,
    LlamaCppLogitDumper,
    dequantize_gguf_tensor,
    needs_engine_fallback,
)
from .mlx_adapter import (
    MLXAdapter,
    dequant_mlx_affine,
    is_mlx_checkpoint,
    refuse_outside_links,
    unpack_mlx_bits,
)
from .utq_adapter import (
    UTQAdapter,
    _open_utq_if_detected,
    build_utq_signed_i8_lut,
    dequant_utq_fp8_passthrough,
    dequant_utq_int8_gs64,
    dequant_utq_nf4_gs64,
    dequant_utq_trellis,
    dequant_utq_trellis_flat,
    is_utq_checkpoint,
)
from .hf_quant_adapter import (
    HFQuantAdapter,
    RemoteSafetensorsPool,
    dequant_awq_int4,
    dequant_block_fp8,
    dequant_nvfp4,
)


def resolve_adapter(
    source: Path | str,
    *,
    is_hf_repo: bool = False,
    revision: str = "main",
    variant: str | None = None,
    kv_cache_dtype: str = "bf16",
    engram_dtype: str = "bf16",
    visibility: str = "public",
    dequant_fn: Any = None,
    tcq_shapes: dict[str, tuple[int, int]] | None = None,
) -> QuantAdapter:
    """Auto-detect checkpoint wire format and instantiate the matching QuantAdapter.

    ``tcq_shapes`` (true shapes of padded TCQ modules) is for local MLX folders; any other checkpoint refuses it."""
    def refuse_tcq_shapes(found: str) -> None:
        if tcq_shapes:
            raise ValueError(f"tcq_shapes applies only to local MLX checkpoints, found {found}")

    if is_hf_repo:
        refuse_tcq_shapes("a remote repo")
    else:
        refuse_outside_links(source, variant)  # before anything reads the files
    probe = detect_wire_format(source, is_hf_repo=is_hf_repo, revision=revision, variant=variant)
    wire = probe["wire_format"]
    if wire == "gguf":
        refuse_tcq_shapes("GGUF")
        if is_hf_repo:
            raise ValueError("GGUFAdapter expects local GGUF file(s); inspect remotely via inspect_quant.py first.")
        return GGUFAdapter(
            source,
            variant=variant,
            kv_cache_dtype=kv_cache_dtype,
            engram_dtype=engram_dtype,
            visibility=visibility,
        )
    if wire == "safetensors":
        if not is_hf_repo:
            from ..inspect_quant import local_files, select_safetensors

            utq_ad = _open_utq_if_detected(
                source,
                variant=variant,
                kv_cache_dtype=kv_cache_dtype,
                engram_dtype=engram_dtype,
                visibility=visibility,
            )
            if utq_ad is not None:
                refuse_tcq_shapes("UTQ")
                return utq_ad
            if is_mlx_checkpoint(source, variant):
                return MLXAdapter(source, variant=variant, dequant_fn=dequant_fn, kv_cache_dtype=kv_cache_dtype,
                                  engram_dtype=engram_dtype, visibility=visibility, tcq_shapes=tcq_shapes)
            raw, _ = select_safetensors(local_files(source), variant)
            refuse_tcq_shapes("other safetensors")
            suffixed_trellis = [k for k in raw if ".trellis." in k]
            if suffixed_trellis:
                raise ValueError(
                    f"Unsupported suffixed trellis checkpoint variant ({suffixed_trellis[0]!r}); "
                    "no reference safetensors decoder available"
                )
            if any(k.endswith(".trellis") for k in raw):
                return EXL3Adapter(source, variant=variant, dequant_fn=dequant_fn,
                                   kv_cache_dtype=kv_cache_dtype, engram_dtype=engram_dtype,
                                   visibility=visibility)
        return HFQuantAdapter(
            source,
            is_hf_repo=is_hf_repo,
            revision=probe.get("revision") or revision,
            variant=variant,
            kv_cache_dtype=kv_cache_dtype,
            engram_dtype=engram_dtype,
            visibility=visibility,
        )
    raise ValueError(f"Unsupported checkpoint wire format {wire!r} for {source!r}")


__all__ = [
    "AdapterSpec",
    "ENGINE_VS_REF_SANITY_MAX_NATS",
    "EVAL_BACKEND_DEQUANT_REF",
    "EVAL_BACKEND_ENGINE_LOGITS",
    "EXL3Adapter",
    "GGUFAdapter",
    "HFQuantAdapter",
    "LlamaCppLogitDumper",
    "MLXAdapter",
    "QuantAdapter",
    "RemoteSafetensorsPool",
    "SUPPORTED_PYTHON_GGML_TYPES",
    "UTQAdapter",
    "VALID_EVAL_BACKENDS",
    "build_utq_signed_i8_lut",
    "dequant_awq_int4",
    "dequant_block_fp8",
    "dequant_mlx_affine",
    "dequant_nvfp4",
    "dequant_utq_fp8_passthrough",
    "dequant_utq_int8_gs64",
    "dequant_utq_nf4_gs64",
    "dequant_utq_trellis",
    "dequant_utq_trellis_flat",
    "dequantize_gguf_tensor",
    "detect_wire_format",
    "detect_wire_format_bytes",
    "exl3_runtime_available",
    "is_mlx_checkpoint",
    "is_utq_checkpoint",
    "needs_engine_fallback",
    "resolve_adapter",
    "unpack_mlx_bits",
]
