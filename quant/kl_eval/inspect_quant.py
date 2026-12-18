#!/usr/bin/env python3
"""Zero-GPU Quant Header Autopsy & Allocation-Trap Detector for QuantMark (Gap 2).

Reads ONLY file headers via local seeks or HuggingFace HTTP Range requests (zero full-model
downloads, zero GPU usage) across GGUF (single & multi-shard), Safetensors (BF16/FP8/NVFP4/AWQ),
EXL3, EXLR8, Basalt, and Strata checkpoints.

Outputs:
  - Exact disk bytes, active_weight_bytes, total_params, effective_bpw, routed_bpw
  - Canonical 11-key QuantMark v1.0 `quant_component_map`
  - Per-module summary (`embed_tokens`, `lm_head`, `attention`, `router`, `shared_expert`,
    `routed_experts`, `dense_mlp`, `engram_or_ple`, `norms_hc`, `vision_or_mtp`)
  - Per-layer (`L0..L_N`) bit allocation profile by module
  - Deterministic Allocation-Trap Flags:
      * `early_layer_lt_3bpw`
      * `router_lt_fp16`
      * `lm_head_lt_6bpw`
      * `shared_lt_3bpw`
      * `non_uniform_experts`
      * `engram_lt_6bpw`
      * `uncensored_or_finetuned_caveat`

Usage:
  python3 quant/kl_eval/inspect_quant.py --hf unsloth/Qwen4-35B-A3B-GGUF --variant UD-Q4_K_XL
  python3 quant/kl_eval/inspect_quant.py --hf nvidia/Qwen4-35B-A3B-NVFP4 --out nvfp4_autopsy.json
  python3 quant/kl_eval/inspect_quant.py --local /path/to/model_or_gguf --markdown
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# GGML quant type metadata: id -> (name, block_size, type_size_bytes)
_GGML_TYPE_FALLBACK: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 40),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 16, 9),
    42: ("GGML_T42_2.25BPW", 32, 9),
    46: ("MXFP8", 32, 33),
}


def _build_ggml_type_table() -> dict[int, tuple[str, int, int]]:
    table = dict(_GGML_TYPE_FALLBACK)
    try:
        import gguf  # type: ignore

        for qtype, (blk, tsz) in gguf.GGML_QUANT_SIZES.items():
            table[int(qtype)] = (str(qtype.name), int(blk), int(tsz))
    except Exception:
        pass
    return table


GGML_TYPES: dict[int, tuple[str, int, int]] = _build_ggml_type_table()

SAFETENSOR_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

# GGUF KV scalar sizes (type_id -> byte length)
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|blk|h|blocks)\.(\d+)\.")
_SHARD_SUFFIX_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_UNCENSORED_RE = re.compile(r"(?:uncensored|ablit|heretic|obliterat|lorablated|fine[-_]?tune)", re.IGNORECASE)

# Companion scale/metadata suffixes grouped onto their parent weight tensor in safetensors
_COMPANION_SUFFIXES: tuple[str, ...] = (
    ".weight_scale_inv",
    ".weight_scale_2",
    ".weight_scale",
    ".input_scale",
    ".activation_scale",
    ".scales",
    ".qzeros",
    ".g_idx",
    ".suh",
    ".svh",
    ".mcg",
    ".mul1",
    ".scale",
    ".scales_inv",
    ".zero_point",
    ".q_scale",
    ".absmax",
    ".code",
    ".quant_map",
    ".quant_state.bitsandbytes__nf4",
    ".quant_state.bitsandbytes__fp4",
    ".row_scales",
    ".col_scales",
    ".group_scales",
    ".had_sign",
    ".s8",
    ".checksum",
    ".record",
)


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    params: int
    effective_bpw: float
    module: str
    layer: int | None
    source_file: str = ""
    raw_dtypes: tuple[str, ...] = field(default_factory=tuple)
    data_offset: int | None = None
    ggml_type_id: int | None = None


def _auth_headers() -> dict[str, str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    hdrs = {"User-Agent": "quantmark-inspect/1.0"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    return hdrs


def _http_get_bytes(url: str, *, byte_range: tuple[int, int] | None = None, timeout: int = 60, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        hdrs = _auth_headers()
        if byte_range is not None:
            hdrs["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        req = urllib.request.Request(url, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404, 416):
                raise
            last_err = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
        time.sleep(min(8.0, 1.0 * (attempt + 1)))
    raise RuntimeError(f"HTTP request failed after {retries} retries for {url}: {last_err}")


def _http_get_json(url: str, timeout: int = 60) -> Any:
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))


def hf_model_info(repo_id: str, revision: str = "main") -> dict[str, Any]:
    """Fetch HF model metadata (exact 40-char commit SHA, tags, siblings)."""
    enc_repo = urllib.parse.quote(repo_id, safe="/")
    enc_rev = urllib.parse.quote(revision, safe="")
    url = f"https://huggingface.co/api/models/{enc_repo}/revision/{enc_rev}"
    return _http_get_json(url)


def hf_list_tree(repo_id: str, revision: str = "main") -> list[dict[str, Any]]:
    """List all files recursively in a HuggingFace model repo with exact byte sizes."""
    enc_repo = urllib.parse.quote(repo_id, safe="/")
    enc_rev = urllib.parse.quote(revision, safe="")
    url = f"https://huggingface.co/api/models/{enc_repo}/tree/{enc_rev}?recursive=true&expand=false"
    items: list[dict[str, Any]] = []
    next_url: str | None = url
    while next_url:
        hdrs = _auth_headers()
        req = urllib.request.Request(next_url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=60) as resp:
            page = json.loads(resp.read().decode("utf-8"))
            if isinstance(page, list):
                for entry in page:
                    if entry.get("type") == "file":
                        lfs = entry.get("lfs") or {}
                        sz = int(lfs.get("size") or entry.get("size") or 0)
                        items.append(
                            {
                                "path": str(entry["path"]),
                                "size": sz,
                                "oid": str(lfs.get("oid") or entry.get("oid") or ""),
                            }
                        )
            link_hdr = resp.headers.get("Link") or ""
            m = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
            next_url = m.group(1) if m else None
    return items


def hf_resolve_model_url(repo_id: str, revision: str, filepath: str) -> str:
    enc_repo = urllib.parse.quote(repo_id, safe="/")
    enc_rev = urllib.parse.quote(revision, safe="")
    enc_path = urllib.parse.quote(filepath, safe="/")
    return f"https://huggingface.co/{enc_repo}/resolve/{enc_rev}/{enc_path}"


# ---------------------------------------------------------------------------
# Tensor classification & layer extraction
# ---------------------------------------------------------------------------

def extract_layer_index(name: str) -> int | None:
    m = _LAYER_RE.search(name)
    if m:
        return int(m.group(1))
    return None


def classify_tensor_module(name: str) -> str:
    """Classify a HF / GGUF / EXL3 / EXLR8 tensor name into a canonical QuantMark module."""
    low = name.lower()

    # Vision / multimodal / MTP heads first so they don't pollute LLM layer stats
    if any(k in low for k in ("vision_tower", "visual.", "vision_model", "mm_projector", "multi_modal_projector", "mtp.", ".mtp_")):
        return "vision_or_mtp"

    # Norms / hyper-connections / layernorm
    if any(
        k in low
        for k in (
            "norm.weight",
            "norm.bias",
            "norm_weight",
            "layernorm",
            "rmsnorm",
            "attn_norm",
            "ffn_norm",
            "post_attention_layernorm",
            "input_layernorm",
            "output_norm",
            "q_a_layernorm",
            "kv_a_layernorm",
            "q_norm",
            "k_norm",
            ".hc_",
            "mhc_",
            "hyper_connection",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        )
    ):
        return "norms_hc"

    # Engram / PLE / N-gram tables
    if any(
        k in low
        for k in (
            "engram",
            "embed_tokens_per_layer",
            "per_layer_token_embd",
            "per_layer_model_projection",
            "per_layer_input_gate",
            "per_layer_projection",
            "per_layer_embd",
            "token_embd_per_layer",
            "ple_",
            ".ple.",
            "ngram",
        )
    ):
        return "engram_or_ple"

    # Embeddings & LM head
    if (
        low in ("embed.weight", "embed", "tok_emb.weight")
        or low.endswith((".embed.weight", ".tok_emb.weight"))
        or any(k in low for k in ("embed_tokens", "token_embd", "wte.weight", "tok_embeddings"))
    ):
        return "embed_tokens"
    if (
        low in ("output.weight", "head.weight", "head")
        or low.startswith("output.")
        or low.endswith(".head.weight")
        or "lm_head" in low
    ):
        return "lm_head"

    # MoE router gates & expert selection biases
    if any(
        k in low
        for k in (
            "ffn_gate_inp",
            "exp_probs_b",
            "e_score_correction_bias",
            "shared_expert_gate",
            "mlp.gate.weight",
            "mlp.gate.bias",
            "mlp.router",
            "block_sparse_moe.gate",
            "moe.gate.weight",
            "ffn.gate.weight",
            "ffn.gate.bias",
        )
    ):
        return "router"

    # Shared experts
    if any(k in low for k in ("shared_expert", "shared_experts", "_shexp", "shexp.")):
        return "shared_expert"

    # Routed MoE experts
    if any(
        k in low
        for k in (
            ".experts.",
            "experts_",
            "_exps.",
            "ffn_gate_exps",
            "ffn_up_exps",
            "ffn_down_exps",
            "ffn_gate_up_exps",
            "_exp.",
            "switch_mlp",
        )
    ):
        return "routed_experts"

    # Attention / MLA / GQA / Linear-Attention / SSM / DeltaNet / Indexer
    if any(
        k in low
        for k in (
            "self_attn",
            "linear_attn",
            "attn_",
            ".attn.",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "qkv_proj",
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj",
            "kv_b_proj",
            "indexer",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "ssm_",
            "conv1d",
            "dt_bias",
            "a_log",
        )
    ):
        return "attention"

    # Dense MLP (dense layers in hybrid MoE or fully dense models like Qwen3.8-27B)
    if any(k in low for k in ("gate_proj", "up_proj", "down_proj", "gate_up_proj", "ffn_gate", "ffn_up", "ffn_down", ".mlp.")):
        return "dense_mlp"

    return "other"


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 Header Parser (works over local file OR HTTP Range)
# ---------------------------------------------------------------------------

class _NeedMoreBytes(Exception):
    def __init__(self, min_needed: int):
        super().__init__(f"need at least {min_needed} bytes")
        self.min_needed = min_needed


class _BufCursor:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.n = len(data)

    def ensure(self, k: int) -> None:
        if self.pos + k > self.n:
            raise _NeedMoreBytes(self.pos + k)

    def read_fmt(self, fmt: str) -> tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        self.ensure(sz)
        out = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += sz
        return out

    def read_u32(self) -> int:
        return int(self.read_fmt("<I")[0])

    def read_u64(self) -> int:
        return int(self.read_fmt("<Q")[0])

    def read_str(self) -> str:
        ln = self.read_u64()
        self.ensure(ln)
        raw = self.data[self.pos : self.pos + ln]
        self.pos += ln
        return raw.decode("utf-8", errors="replace")

    def skip_str(self) -> None:
        ln = self.read_u64()
        self.ensure(ln)
        self.pos += ln

    def skip_value(self, vtype: int) -> None:
        if vtype == 8:  # STRING
            self.skip_str()
            return
        if vtype == 9:  # ARRAY
            elem_type = self.read_u32()
            count = self.read_u64()
            if elem_type in _GGUF_SCALAR_SIZES:
                sz = _GGUF_SCALAR_SIZES[elem_type] * count
                self.ensure(sz)
                self.pos += sz
            else:
                for _ in range(count):
                    self.skip_value(elem_type)
            return
        sz = _GGUF_SCALAR_SIZES.get(vtype)
        if sz is None:
            raise ValueError(f"Unknown GGUF KV type {vtype}")
        self.ensure(sz)
        self.pos += sz

    def read_scalar_or_str(self, vtype: int) -> Any:
        if vtype == 8:
            return self.read_str()
        if vtype == 0:
            return int(self.read_fmt("<B")[0])
        if vtype == 1:
            return int(self.read_fmt("<b")[0])
        if vtype == 2:
            return int(self.read_fmt("<H")[0])
        if vtype == 3:
            return int(self.read_fmt("<h")[0])
        if vtype == 4:
            return int(self.read_fmt("<I")[0])
        if vtype == 5:
            return int(self.read_fmt("<i")[0])
        if vtype == 6:
            return float(self.read_fmt("<f")[0])
        if vtype == 7:
            return bool(self.read_fmt("<B")[0])
        if vtype == 10:
            return int(self.read_fmt("<Q")[0])
        if vtype == 11:
            return int(self.read_fmt("<q")[0])
        if vtype == 12:
            return float(self.read_fmt("<d")[0])
        self.skip_value(vtype)
        return None


_KEEP_GGUF_KV_KEYS: frozenset[str] = frozenset({
    "general.alignment",
    "general.architecture",
    "general.name",
    "general.file_type",
    "general.quantization_version",
    "general.basename",
    "general.size_label",
    "split.no",
    "split.count",
    "split.tensors.count",
})


def parse_gguf_header_bytes(buf: bytes, *, source_file: str = "", file_size: int | None = None) -> tuple[dict[str, Any], list[TensorInfo]]:
    """Parse a GGUF v2/v3 header buffer into `(metadata, tensors)`. Raises `_NeedMoreBytes` if truncated."""
    cur = _BufCursor(buf)
    cur.ensure(24)
    magic = buf[0:4]
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file (magic={magic!r}) in {source_file}")
    cur.pos = 4
    version = cur.read_u32()
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version} in {source_file}")
    n_tensors = cur.read_u64()
    n_kv = cur.read_u64()

    meta: dict[str, Any] = {"gguf_version": version, "n_tensors": n_tensors, "n_kv": n_kv}
    for _ in range(n_kv):
        key = cur.read_str()
        vtype = cur.read_u32()
        if (
            key in _KEEP_GGUF_KV_KEYS
            or key.endswith(".block_count")
            or key.endswith(".expert_count")
            or key.endswith(".expert_used_count")
            or key.endswith(".embedding_length")
            or key.endswith(".context_length")
        ):
            meta[key] = cur.read_scalar_or_str(vtype)
        else:
            cur.skip_value(vtype)

    tensors: list[TensorInfo] = []
    extents = []
    for _ in range(n_tensors):
        tname = cur.read_str()
        n_dims = cur.read_u32()
        dims = tuple(cur.read_u64() for _ in range(n_dims))
        ggml_type_id = cur.read_u32()
        _offset = cur.read_u64()

        if ggml_type_id not in GGML_TYPES:
            raise ValueError(f"Unknown GGUF type {ggml_type_id} in {source_file}")
        type_name, blk_size, type_sz = GGML_TYPES[ggml_type_id]
        if not dims or min(dims) <= 0 or dims[0] % blk_size:
            raise ValueError(f"Invalid {type_name} dimensions for {tname}: {dims}")
        params = 1
        for d in dims:
            params *= int(d)
        if blk_size > 1:
            n_blocks = (params + blk_size - 1) // blk_size
            nbytes = n_blocks * type_sz
        else:
            nbytes = params * type_sz
        extents.append((_offset, _offset + nbytes))
        eff_bpw = (8.0 * nbytes / params) if params > 0 else 0.0
        tensors.append(
            TensorInfo(
                name=tname,
                shape=dims,
                dtype=type_name,
                nbytes=int(nbytes),
                params=int(params),
                effective_bpw=float(eff_bpw),
                module=classify_tensor_module(tname),
                layer=extract_layer_index(tname),
                source_file=source_file,
                raw_dtypes=(type_name,),
                data_offset=_offset,
                ggml_type_id=ggml_type_id,
            )
        )
    if file_size is not None:
        align = int(meta.get("general.alignment", 32))
        if align <= 0 or align & (align - 1):
            raise ValueError("Invalid GGUF alignment")
        start = (cur.pos + align - 1) // align * align
        for t in tensors:
            t.data_offset += start
        last = 0
        for lo, hi in sorted(extents):
            if lo < last or lo % align or start + hi > file_size:
                raise ValueError(f"Invalid or truncated GGUF payload in {source_file}")
            last = hi
    return meta, tensors


def inspect_gguf_stream(
    fetch_prefix_fn: Any,
    *,
    file_size: int,
    source_file: str = "",
    initial_bytes: int = 4 * 1024 * 1024,
    max_header_bytes: int = 64 * 1024 * 1024,
) -> tuple[dict[str, Any], list[TensorInfo]]:
    """Incrementally fetch ONLY the GGUF header prefix (typically 1–8 MB) until parsed."""
    want = min(file_size, initial_bytes) if file_size > 0 else initial_bytes
    while True:
        buf = fetch_prefix_fn(want)
        try:
            return parse_gguf_header_bytes(buf, source_file=source_file, file_size=file_size)
        except _NeedMoreBytes as exc:
            next_want = max(want * 2, exc.min_needed + 2 * 1024 * 1024)
            if file_size > 0:
                next_want = min(file_size, next_want)
            if next_want <= want or next_want > max_header_bytes:
                raise RuntimeError(
                    f"GGUF header for {source_file} exceeds cap ({max_header_bytes} bytes; needed {exc.min_needed})"
                ) from exc
            want = next_want


# ---------------------------------------------------------------------------
# Safetensors Header Parser (BF16 / FP8 / NVFP4 / AWQ / EXL3 / EXLR8 / Basalt)
# ---------------------------------------------------------------------------

def parse_safetensors_header_dict(
    header: dict[str, Any],
    *,
    source_file: str = "",
) -> tuple[dict[str, Any], list[TensorInfo]]:
    """Convert raw safetensors JSON header into grouped logical `TensorInfo` entries.

    Groups companion scales/zeros/EXL3 trellis auxiliary tensors onto their parent weight tensor
    so effective BPW reflects true storage cost per logical parameter.
    """
    st_meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    raw_entries: dict[str, dict[str, Any]] = {
        k: v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)
    }

    # Group companion tensors onto base stem
    groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for tname, info in raw_entries.items():
        if tname.startswith("__pad"):
            continue
        base = tname
        if tname.endswith(".trellis"):
            base = tname[: -len(".trellis")]
        elif ".trellis." in tname:
            base = tname.split(".trellis.", 1)[0]
        elif tname.endswith(".qweight"):
            base = tname[: -len(".qweight")]
        elif tname.endswith(".q8"):
            base = tname[: -len(".q8")]
        elif tname.endswith(".weight"):
            base = tname[: -len(".weight")]
        else:
            for suf in _COMPANION_SUFFIXES:
                if tname.endswith(suf):
                    base = tname[: -len(suf)]
                    break
        if tname.endswith((".weight_scale", ".weight_scale_inv", ".weight_scale_2")) and base + ".weight" not in raw_entries:
            # One scale can serve all physical PLE shards. Charge its bytes exactly once.
            first = base + ".shard_0"
            if first + ".weight" in raw_entries:
                base = first
            else:
                shard_matches = sorted(
                    k[: -len(".weight")]
                    for k in raw_entries
                    if k.startswith(base + ".shard_") and k.endswith(".weight")
                )
                if shard_matches:
                    base = shard_matches[0]
        groups.setdefault(base, []).append((tname, info))

    tensors: list[TensorInfo] = []
    for base, members in groups.items():
        total_bytes = 0
        raw_dtypes: list[str] = []
        primary_name = base
        primary_shape: tuple[int, ...] = ()
        primary_dtype = ""
        params = 0
        member_map = {n: inf for n, inf in members}

        trellis_keys = [n for n in member_map if n == f"{base}.trellis" or n.startswith(f"{base}.trellis.")]
        if sum(base + suffix in member_map for suffix in (".weight", ".qweight", ".q8")) + len(trellis_keys) > 1:
            raise ValueError(f"Duplicate logical weight: {base}")
        for n, inf in members:
            offs = inf.get("data_offsets") or [0, 0]
            nb = max(0, int(offs[1]) - int(offs[0]))
            total_bytes += nb
            dt = str(inf.get("dtype") or "UNKNOWN")
            if dt not in raw_dtypes:
                raw_dtypes.append(dt)

        # Case 1: EXL3 / EXLR8 trellis tensor (*.trellis or *.trellis.<codebook> + optional .suh/.svh/.mcg/.mul1)
        trellis_key = trellis_keys[0] if trellis_keys else None
        if trellis_key is not None:
            t_inf = member_map[trellis_key]
            t_shape = tuple(int(x) for x in (t_inf.get("shape") or ()))
            # EXL3 trellis shape is typically [out_tiles, in_tiles, K*16] (or [E, out_tiles, in_tiles, K*16])
            # where each tile is 16x16 weights and K is trellis bits per weight (uint16 elements).
            # Check suh/svh shapes if present for exact out_dim x in_dim!
            suh_inf = member_map.get(f"{base}.suh")
            svh_inf = member_map.get(f"{base}.svh")
            if suh_inf and svh_inf and len(suh_inf.get("shape", ())) >= 1 and len(svh_inf.get("shape", ())) >= 1:
                suh_s = tuple(int(x) for x in suh_inf["shape"])
                svh_s = tuple(int(x) for x in svh_inf["shape"])
                # suh has last dim = in_features, svh has last dim = out_features (possibly with leading expert dim)
                if len(suh_s) == len(svh_s):
                    lead = 1
                    for d in suh_s[:-1]:
                        lead *= d
                    params = lead * suh_s[-1] * svh_s[-1]
                    primary_shape = (*suh_s[:-1], svh_s[-1], suh_s[-1])
            elif len(t_shape) >= 3:
                lead = 1
                for d in t_shape[:-3]:
                    lead *= d
                params = lead * (t_shape[-3] * 16) * (t_shape[-2] * 16)
                primary_shape = (*t_shape[:-3], t_shape[-3] * 16, t_shape[-2] * 16)
            k_bits = (t_shape[-1] // 16) if (t_shape and t_shape[-1] >= 16 and t_shape[-1] % 16 == 0) else 0
            primary_dtype = f"EXL3_{k_bits}bpw" if k_bits > 0 else "EXL3"
            primary_name = trellis_key

        # Case 2: AWQ / GPTQ packed INT4 (*.qweight [in, out//8] I32 + .scales + .qzeros)
        elif f"{base}.qweight" in member_map:
            qw = member_map[f"{base}.qweight"]
            q_shape = tuple(int(x) for x in (qw.get("shape") or ()))
            q_dt = str(qw.get("dtype") or "I32")
            pack_factor = 8 if q_dt in ("I32", "U32") else (2 if q_dt in ("U8", "I8") else 1)
            q_elems = 1
            for d in q_shape:
                q_elems *= d
            params = q_elems * pack_factor
            primary_shape = q_shape
            primary_dtype = "AWQ_INT4" if f"{base}.qzeros" in member_map else "PACKED_INT4"
            primary_name = f"{base}.qweight"

        # Case 2b: EXLR8 Q8 packed tensor (*.q8 + .s8)
        elif f"{base}.q8" in member_map:
            q8 = member_map[f"{base}.q8"]
            q_shape = tuple(int(x) for x in (q8.get("shape") or ()))
            q_elems = 1
            for d in q_shape:
                q_elems *= d
            params = q_elems
            primary_shape = q_shape
            primary_dtype = "Q8_EXLR8"
            primary_name = f"{base}.q8"

        # Case 3: Standard / NVFP4 / FP8 / BNB / EXLR8 weight tensor (*.weight)
        elif f"{base}.weight" in member_map:
            w = member_map[f"{base}.weight"]
            w_shape = tuple(int(x) for x in (w.get("shape") or ()))
            w_dt = str(w.get("dtype") or "UNKNOWN")
            w_elems = 1
            for d in w_shape:
                w_elems *= d
            parent, _, leaf = base.rpartition(".")
            has_parent_shard = leaf.startswith("shard_") and bool(parent)
            has_s = (
                f"{base}.weight_scale" in raw_entries
                or f"{base}.weight_scale_inv" in raw_entries
                or (
                    has_parent_shard
                    and (f"{parent}.weight_scale" in raw_entries or f"{parent}.weight_scale_inv" in raw_entries)
                )
            )
            has_s2 = (
                f"{base}.weight_scale_2" in raw_entries
                or (has_parent_shard and f"{parent}.weight_scale_2" in raw_entries)
            )
            if w_dt in ("U8", "I8") and has_s and has_s2:
                # NVFP4: 2 E2M1 values packed per U8 byte
                params = w_elems * 2
                primary_dtype = "NVFP4"
            elif w_dt in ("U8", "I8") and (f"{base}.quant_state.bitsandbytes__nf4" in member_map or f"{base}.absmax" in member_map):
                params = w_elems * 2
                primary_dtype = "BNB_NF4"
            elif w_dt in ("F8_E4M3", "F8_E5M2"):
                params = w_elems
                primary_dtype = f"{w_dt}_BLOCK" if has_s else w_dt
            elif w_dt in ("I8", "U8") and has_s:
                params = w_elems
                primary_dtype = "INT8_SCALED"
            else:
                params = w_elems
                primary_dtype = w_dt
            primary_shape = w_shape
            primary_name = f"{base}.weight"

        # Case 4: Standalone tensor (e.g., bias, norm, EXLR8 packed slab, Basalt custom tensor)
        else:
            # Pick largest member by byte size as primary
            members_sorted = sorted(
                members,
                key=lambda kv: max(0, int((kv[1].get("data_offsets") or [0, 0])[1]) - int((kv[1].get("data_offsets") or [0, 0])[0])),
                reverse=True,
            )
            primary_name, prim = members_sorted[0]
            primary_shape = tuple(int(x) for x in (prim.get("shape") or ()))
            primary_dtype = str(prim.get("dtype") or "UNKNOWN")
            p = 1
            for d in primary_shape:
                p *= d
            params = 0 if primary_name.endswith(_COMPANION_SUFFIXES) else p

        eff_bpw = (8.0 * total_bytes / params) if params > 0 else 0.0
        tensors.append(
            TensorInfo(
                name=primary_name,
                shape=primary_shape,
                dtype=primary_dtype,
                nbytes=int(total_bytes),
                params=int(params),
                effective_bpw=float(eff_bpw),
                module=classify_tensor_module(primary_name),
                layer=extract_layer_index(primary_name),
                source_file=source_file,
                raw_dtypes=tuple(raw_dtypes),
            )
        )
    return st_meta, tensors


def inspect_safetensors_header_local(path: Path) -> tuple[dict[str, Any], list[TensorInfo]]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return parse_safetensors_header_dict(hdr, source_file=path.name)


def inspect_safetensors_header_remote(url: str, *, source_file: str = "") -> tuple[dict[str, Any], list[TensorInfo]]:
    raw8 = _http_get_bytes(url, byte_range=(0, 7))
    hdr_len = struct.unpack("<Q", raw8)[0]
    raw_hdr = _http_get_bytes(url, byte_range=(8, 8 + hdr_len - 1))
    hdr = json.loads(raw_hdr.decode("utf-8"))
    return parse_safetensors_header_dict(hdr, source_file=source_file)


# ---------------------------------------------------------------------------
# Basalt (`BASALTMF` v2/v3) & Strata (`STRATA`) Container Parsers
# ---------------------------------------------------------------------------

def parse_basalt_toc_bytes(head: bytes) -> tuple[int, list[dict[str, Any]]]:
    """Parse a `BASALTMF` v2/v3 archive table of contents (64B header + 128B entries)."""
    if len(head) < 64 or head[:8] != b"BASALTMF":
        raise ValueError(f"Not a BASALTMF container (magic={head[:8]!r})")
    ver, n_entries = struct.unpack_from("<II", head, 8)
    needed = 64 + int(n_entries) * 128
    if len(head) < needed:
        raise _NeedMoreBytes(needed)
    entries: list[dict[str, Any]] = []
    off = 64
    for _ in range(int(n_entries)):
        chunk = head[off : off + 128]
        name = chunk[:64].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        e_off, e_sz, h_lo, h_hi = struct.unpack_from("<4Q", chunk, 64)
        entries.append({"name": name, "offset": int(e_off), "size": int(e_sz), "hash_lo": int(h_lo), "hash_hi": int(h_hi)})
        off += 128
    return int(ver), entries


def parse_basalt_experts_layout(text: str, *, source_file: str = "") -> list[TensorInfo]:
    """Parse Basalt `experts.layout` ASCII table into per-layer routed expert `TensorInfo` entries."""
    n_expert = 0
    tensors: list[TensorInfo] = []
    m_hdr = re.search(r"n_expert\s+(\d+)", text)
    if m_hdr:
        n_expert = int(m_hdr.group(1))
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 5:
            continue
        try:
            lidx = int(parts[0])
            gu_tid = int(parts[1])
            d_tid = int(parts[2])
            _off = int(parts[3])
            blob_bytes = int(parts[4])
        except ValueError:
            continue
        gu_name, gu_blk, gu_tsz = GGML_TYPES.get(gu_tid, (f"GGML_{gu_tid}", 1, 2))
        d_name, d_blk, d_tsz = GGML_TYPES.get(d_tid, (f"GGML_{d_tid}", 1, 2))
        gu_bpw = 8.0 * gu_tsz / gu_blk
        d_bpw = 8.0 * d_tsz / d_blk
        # Routed MoE expert has 3 projections: gate + up (2/3 of params at gu_bpw) and down (1/3 at d_bpw)
        avg_bpw = (2.0 * gu_bpw + d_bpw) / 3.0
        layer_bytes = blob_bytes * max(1, n_expert)
        est_params = int(round(8.0 * layer_bytes / avg_bpw)) if avg_bpw > 0 else 0
        dt_label = gu_name if gu_name == d_name else f"{gu_name}/{d_name}"
        tensors.append(
            TensorInfo(
                name=f"blk.{lidx}.ffn_experts.basalt",
                shape=(max(1, n_expert),),
                dtype=dt_label,
                nbytes=int(layer_bytes),
                params=int(est_params),
                effective_bpw=float(avg_bpw),
                module="routed_experts",
                layer=lidx,
                source_file=source_file,
                raw_dtypes=(gu_name, d_name),
            )
        )
    return tensors


def parse_basalt_dense_index(text: str, *, source_file: str = "") -> list[TensorInfo]:
    """Parse Basalt `dense.index` v3 ASCII table into dense/attention/router/head `TensorInfo` entries."""
    tensors: list[TensorInfo] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 12:
            continue
        name = parts[0]
        try:
            dense_bytes = int(parts[4])
            dim0 = int(parts[7])
            dim1 = int(parts[8])
            ggml_tid = int(parts[9])
        except ValueError:
            continue
        params = dim0 * dim1 if dim1 > 0 else dim0
        if params <= 0:
            continue
        if dense_bytes > 0:
            nbytes = dense_bytes
            eff_bpw = 8.0 * nbytes / params
            dtype = "F32" if eff_bpw >= 30.0 else ("BF16" if eff_bpw >= 15.0 else "INT8")
        else:
            tname, blk, tsz = GGML_TYPES.get(ggml_tid, (f"GGML_{ggml_tid}", 1, 2))
            dtype = tname
            if blk > 1:
                nbytes = ((params + blk - 1) // blk) * tsz
            else:
                nbytes = params * tsz
            eff_bpw = 8.0 * nbytes / params
        shape = (dim0, dim1) if dim1 > 0 else (dim0,)
        tensors.append(
            TensorInfo(
                name=name,
                shape=shape,
                dtype=dtype,
                nbytes=int(nbytes),
                params=int(params),
                effective_bpw=float(eff_bpw),
                module=classify_tensor_module(name),
                layer=extract_layer_index(name),
                source_file=source_file,
                raw_dtypes=(dtype,),
            )
        )
    return tensors


def _inspect_basalt_with_reader(
    read_range: Any, *, file_size: int, source_file: str = ""
) -> tuple[dict[str, Any], list[TensorInfo]]:
    head = read_range(0, min(file_size - 1, 16383))
    try:
        ver, entries = parse_basalt_toc_bytes(head)
    except _NeedMoreBytes as need:
        if need.min_needed > file_size:
            raise ValueError(f"Truncated BASALTMF table of contents: need {need.min_needed}B, file is {file_size}B") from need
        head = read_range(0, min(file_size - 1, need.min_needed - 1))
        ver, entries = parse_basalt_toc_bytes(head)
    by_name = {e["name"]: e for e in entries}
    tensors: list[TensorInfo] = []
    meta: dict[str, Any] = {
        "container": "BASALTMF",
        "basalt_version": ver,
        "entries": {e["name"]: e["size"] for e in entries},
    }

    # 1. Dense tensor index (`dense.index`, plain ASCII table covering embeddings, head, attention, routers, norms, shared)
    if "dense.index" in by_name and 0 < by_name["dense.index"]["size"] <= 8 * 1024 * 1024:
        di = by_name["dense.index"]
        di_txt = read_range(di["offset"], di["offset"] + di["size"] - 1).decode("utf-8", errors="replace")
        tensors.extend(parse_basalt_dense_index(di_txt, source_file=f"{source_file}:dense.index"))

    # 2. Per-layer routed expert layout
    if "experts.layout" in by_name and 0 < by_name["experts.layout"]["size"] <= 2 * 1024 * 1024:
        el = by_name["experts.layout"]
        el_txt = read_range(el["offset"], el["offset"] + el["size"] - 1).decode("utf-8", errors="replace")
        tensors.extend(parse_basalt_experts_layout(el_txt, source_file=f"{source_file}:experts.layout"))

    # 3. Embedded Engram slab (e.g. DS4.1 Basalt quantized engram)
    if "engram" in by_name and by_name["engram"]["size"] > 0:
        eg_sz = int(by_name["engram"]["size"])
        tensors.append(
            TensorInfo(
                name="engram.basalt_slab",
                shape=(eg_sz,),
                dtype="BASALT_ENGRAM",
                nbytes=eg_sz,
                params=0,
                effective_bpw=0.0,
                module="engram_or_ple",
                layer=None,
                source_file=f"{source_file}:engram",
                raw_dtypes=("BASALT_ENGRAM",),
            )
        )
    return meta, tensors


def inspect_basalt_local(path: Path, *, file_size: int, source_file: str = "") -> tuple[dict[str, Any], list[TensorInfo]]:
    """Inspect a local `.basalt` (`BASALTMF`) file via range reads."""
    def _read_local(start: int, end: int) -> bytes:
        with path.open("rb") as f:
            f.seek(start)
            return f.read(max(0, end - start + 1))

    return _inspect_basalt_with_reader(_read_local, file_size=file_size, source_file=source_file)


def inspect_basalt_remote(url: str, *, file_size: int, source_file: str = "") -> tuple[dict[str, Any], list[TensorInfo]]:
    """Inspect a remote `.basalt` (`BASALTMF`) file via HTTP Range requests ONLY."""
    return _inspect_basalt_with_reader(
        lambda start, end: _http_get_bytes(url, byte_range=(start, end)),
        file_size=file_size,
        source_file=source_file,
    )


def _flatten_manifest_bits(obj: Any) -> list[float]:
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return [float(obj)]
    if isinstance(obj, str):
        try:
            return [float(obj.strip())]
        except ValueError:
            return []
    if isinstance(obj, dict):
        return _flatten_manifest_bits(list(obj.values()))
    if isinstance(obj, list):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_manifest_bits(item))
        return out
    return []


def _format_exlr8_bit_label(b: float) -> str:
    if abs(b - round(b)) < 1e-6:
        return f"K{int(round(b))}"
    return f"K{b:.2f}".rstrip("0").rstrip(".")


def parse_exlr8_manifest_routed(
    manifest: dict[str, Any],
    *,
    source_file: str = "",
) -> list[TensorInfo]:
    """Derive exact per-layer routed & shared expert bitwidth & byte counts from an EXLR8 v4 manifest JSON."""
    hidden = int(manifest.get("hidden_size") or 0)
    inter = int(manifest.get("moe_intermediate_size") or 0)
    num_experts_cfg = int(manifest.get("num_experts") or 0)
    layers = manifest.get("layers")
    if not isinstance(layers, dict) or hidden <= 0 or inter <= 0:
        return []
    tensors: list[TensorInfo] = []
    params_per_proj_per_expert = hidden * inter
    for lkey, lval in sorted(layers.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 9999):
        if not isinstance(lval, dict):
            continue
        lidx = int(lkey) if str(lkey).isdigit() else None
        total_params = 0
        weighted_bits = 0.0
        bits_seen: set[float] = set()
        for proj in ("gate", "up", "down"):
            grid = lval.get(proj)
            if grid is None:
                continue
            flat_bits = _flatten_manifest_bits(grid)
            if not flat_bits:
                continue
            if isinstance(grid, list) and grid:
                n_exp = len(grid)
            elif num_experts_cfg > 0:
                n_exp = num_experts_cfg
            else:
                continue
            proj_params = n_exp * params_per_proj_per_expert
            mean_b = sum(flat_bits) / len(flat_bits)
            bits_seen.update(round(b, 3) for b in flat_bits)
            total_params += proj_params
            weighted_bits += proj_params * mean_b
        if total_params > 0:
            avg_bpw = weighted_bits / total_params
            nbytes = int(round(total_params * avg_bpw / 8.0))
            if len(bits_seen) == 1:
                dt = f"EXLR8_{_format_exlr8_bit_label(next(iter(bits_seen)))}"
            else:
                dt = "EXLR8_MIXED_" + "+".join(_format_exlr8_bit_label(b) for b in sorted(bits_seen))
            tensors.append(
                TensorInfo(
                    name=f"model.layers.{lkey}.mlp.experts.exlr8",
                    shape=(total_params,),
                    dtype=dt,
                    nbytes=nbytes,
                    params=total_params,
                    effective_bpw=float(avg_bpw),
                    module="routed_experts",
                    layer=lidx,
                    source_file=source_file,
                    raw_dtypes=(dt,),
                )
            )
        # Optional shared expert quantization grid inside EXLR8 v4 manifests (e.g., DS4.1 shared @ K4)
        shared_obj = lval.get("shared")
        if isinstance(shared_obj, dict):
            sh_bits: list[float] = []
            sh_params = 0
            sh_weighted = 0.0
            sh_inter = int(manifest.get("shared_intermediate_size") or inter)
            for proj in ("gate", "up", "down"):
                if proj not in shared_obj:
                    continue
                pb = _flatten_manifest_bits(shared_obj[proj])
                if not pb:
                    continue
                pp = hidden * sh_inter
                mb = sum(pb) / len(pb)
                sh_bits.extend(pb)
                sh_params += pp
                sh_weighted += pp * mb
            if sh_params > 0:
                sh_bpw = sh_weighted / sh_params
                sh_bytes = int(round(sh_params * sh_bpw / 8.0))
                uniq_sh = sorted({round(b, 3) for b in sh_bits})
                sh_dt = (
                    f"EXLR8_{_format_exlr8_bit_label(uniq_sh[0])}"
                    if len(uniq_sh) == 1
                    else "EXLR8_MIXED_" + "+".join(_format_exlr8_bit_label(b) for b in uniq_sh)
                )
                tensors.append(
                    TensorInfo(
                        name=f"model.layers.{lkey}.mlp.shared_expert.exlr8",
                        shape=(sh_params,),
                        dtype=sh_dt,
                        nbytes=sh_bytes,
                        params=sh_params,
                        effective_bpw=float(sh_bpw),
                        module="shared_expert",
                        layer=lidx,
                        source_file=source_file,
                        raw_dtypes=(sh_dt,),
                    )
                )
    return tensors


# ---------------------------------------------------------------------------
# Autopsy Aggregation, Component Map & Allocation-Trap Flags
# ---------------------------------------------------------------------------

def _dominant_dtype_label(dtype_bytes: dict[str, int], bpw: float) -> str:
    if not dtype_bytes:
        return "unknown"
    total = sum(dtype_bytes.values())
    ordered = sorted(dtype_bytes.items(), key=lambda kv: kv[1], reverse=True)
    top_dt, top_b = ordered[0]
    if total > 0 and top_b / total >= 0.90:
        return f"{top_dt} ({bpw:.2f} bpw)"
    top2 = "+".join(dt for dt, _ in ordered[:2])
    return f"mixed[{top2}] ({bpw:.2f} bpw)"


def detect_quant_format(
    repo_id_or_path: str,
    files: list[str],
    tensors: list[TensorInfo],
    configs: dict[str, Any],
) -> str:
    """Detect canonical quant format family from files, configs, and tensor dtypes."""
    low_name = repo_id_or_path.lower()
    low_files = [f.lower() for f in files]
    dtypes = {t.dtype for t in tensors}

    if any(f.endswith(".gguf") for f in low_files):
        return "gguf"
    if "basalt" in low_name or any("basalt" in f for f in low_files):
        return "basalt"
    if "strata" in low_name or any("strata" in f for f in low_files):
        return "strata"
    if "exlr8" in low_name or any("exlr8" in f for f in low_files):
        return "exlr8"
    if any(dt.startswith("EXL3") for dt in dtypes) or "exl3" in low_name or "exl3_config.json" in configs:
        return "exl3"
    if "NVFP4" in dtypes or "nvfp4" in low_name:
        return "nvfp4"
    qcfg = (configs.get("config.json") or {}).get("quantization_config") or configs.get("quantize_config.json") or {}
    qmethod = str(qcfg.get("quant_method") or qcfg.get("format") or "").lower()
    if "nvfp4" in qmethod or "fp4" in qmethod:
        return "nvfp4"
    if "awq" in qmethod or "AWQ_INT4" in dtypes:
        return "awq"
    if "fp8" in qmethod or any(dt.startswith("F8_") for dt in dtypes):
        return "fp8"
    if all(dt in ("BF16", "F16", "F32") for dt in dtypes if dt):
        return "bf16_or_fp16"
    return "safetensors_custom"


def build_autopsy_report(
    *,
    target: str,
    revision: str | None,
    format_name: str,
    disk_bytes: int,
    tensors: list[TensorInfo],
    files_inspected: list[str],
    configs: dict[str, Any] | None = None,
    gguf_meta: dict[str, Any] | None = None,
    total_params_override: int | None = None,
) -> dict[str, Any]:
    """Aggregate parsed tensors into the canonical `<arm>_autopsy.json` structure."""
    configs = configs or {}
    gguf_meta = gguf_meta or {}

    # Module-level aggregation
    mod_stats: dict[str, dict[str, Any]] = {}
    layer_mod: dict[int, dict[str, dict[str, Any]]] = {}

    active_weight_bytes = 0
    tensor_params_sum = 0
    names = set()
    for t in tensors:
        if t.name in names:
            raise ValueError(f"Duplicate tensor {t.name}")
        names.add(t.name)
        active_weight_bytes += t.nbytes
        tensor_params_sum += t.params

        ms = mod_stats.setdefault(t.module, {"bytes": 0, "params": 0, "n_tensors": 0, "dtype_bytes": {}})
        ms["bytes"] += t.nbytes
        ms["params"] += t.params
        ms["n_tensors"] += 1
        ms["dtype_bytes"][t.dtype] = ms["dtype_bytes"].get(t.dtype, 0) + t.nbytes

        if t.layer is not None:
            lm = layer_mod.setdefault(t.layer, {}).setdefault(
                t.module, {"bytes": 0, "params": 0, "dtype_bytes": {}}
            )
            lm["bytes"] += t.nbytes
            lm["params"] += t.params
            lm["dtype_bytes"][t.dtype] = lm["dtype_bytes"].get(t.dtype, 0) + t.nbytes

    # Finalize module bpw & dominant dtypes
    modules_out: dict[str, dict[str, Any]] = {}
    for mname, ms in sorted(mod_stats.items()):
        bpw = (8.0 * ms["bytes"] / ms["params"]) if ms["params"] > 0 else 0.0
        modules_out[mname] = {
            "bytes": int(ms["bytes"]),
            "gib": round(ms["bytes"] / float(1 << 30), 4),
            "params": int(ms["params"]),
            "n_tensors": int(ms["n_tensors"]),
            "bpw": round(bpw, 4),
            "dominant_dtype": _dominant_dtype_label(ms["dtype_bytes"], bpw),
            "dtype_bytes": dict(sorted(ms["dtype_bytes"].items(), key=lambda kv: kv[1], reverse=True)),
        }

    # Finalize per-layer profile
    per_layer_out: dict[str, dict[str, Any]] = {}
    routed_layer_bpws: list[float] = []
    early_layer_alerts: list[dict[str, Any]] = []
    for lidx in sorted(layer_mod):
        l_entry: dict[str, Any] = {}
        for mname, lm in sorted(layer_mod[lidx].items()):
            bpw = (8.0 * lm["bytes"] / lm["params"]) if lm["params"] > 0 else 0.0
            l_entry[mname] = {
                "bytes": int(lm["bytes"]),
                "params": int(lm["params"]),
                "bpw": round(bpw, 4),
                "dominant_dtype": _dominant_dtype_label(lm["dtype_bytes"], bpw),
            }
            if mname == "routed_experts" and lm["params"] > 0:
                routed_layer_bpws.append(bpw)
            if lidx <= 3 and mname in ("attention", "shared_expert", "dense_mlp") and lm["params"] > 0 and bpw < 3.0:
                early_layer_alerts.append({"layer": lidx, "module": mname, "bpw": round(bpw, 3)})
        per_layer_out[f"L{lidx}"] = l_entry

    if total_params_override is not None and tensor_params_sum and total_params_override != tensor_params_sum:
        raise ValueError("Cannot override measured total_params")
    total_params = int(tensor_params_sum or total_params_override or 0)
    effective_bpw = (8.0 * active_weight_bytes / total_params) if total_params > 0 else None
    disk_bpw = (8.0 * disk_bytes / total_params) if (total_params > 0 and disk_bytes > 0) else None
    routed_bpw = modules_out["routed_experts"]["bpw"] if "routed_experts" in modules_out else None

    # Deterministic Allocation-Trap Flags (Gap 2 + Gap 5 + Caveats)
    flags: dict[str, Any] = {
        "early_layer_lt_3bpw": bool(early_layer_alerts),
        "early_layer_details": early_layer_alerts,
        "router_lt_fp16": bool("router" in modules_out and modules_out["router"]["params"] > 0 and modules_out["router"]["bpw"] < 15.5),
        "lm_head_lt_6bpw": bool("lm_head" in modules_out and modules_out["lm_head"]["params"] > 0 and modules_out["lm_head"]["bpw"] < 6.0),
        "shared_lt_3bpw": bool("shared_expert" in modules_out and modules_out["shared_expert"]["params"] > 0 and modules_out["shared_expert"]["bpw"] < 3.0),
        "non_uniform_experts": bool(len(routed_layer_bpws) >= 2 and (max(routed_layer_bpws) - min(routed_layer_bpws)) > 0.5),
        "routed_bpw_range": [round(min(routed_layer_bpws), 3), round(max(routed_layer_bpws), 3)] if routed_layer_bpws else None,
        "engram_lt_6bpw": bool("engram_or_ple" in modules_out and modules_out["engram_or_ple"]["params"] > 0 and modules_out["engram_or_ple"]["bpw"] < 6.0),
        "uncensored_or_finetuned_caveat": bool(_UNCENSORED_RE.search(target)),
    }
    active_traps = [
        k for k in ("early_layer_lt_3bpw", "router_lt_fp16", "lm_head_lt_6bpw", "shared_lt_3bpw", "engram_lt_6bpw", "uncensored_or_finetuned_caveat")
        if flags[k]
    ]
    flags["active_traps"] = active_traps

    def _mod_desc(key: str, default: str = "absent") -> str:
        return modules_out[key]["dominant_dtype"] if key in modules_out else default

    # Auto-fill canonical 11-key QuantMark v1.0 quant_component_map
    qmap: dict[str, str] = {
        "routed_experts": _mod_desc("routed_experts", _mod_desc("dense_mlp", "absent")),
        "shared_experts": _mod_desc("shared_expert", _mod_desc("dense_mlp", "absent")),
        "attention": _mod_desc("attention", "absent"),
        "embed_tokens": _mod_desc("embed_tokens", "absent"),
        "lm_head": _mod_desc("lm_head", "tied_or_absent"),
        "ple_or_engram": _mod_desc("engram_or_ple", "none"),
        "router_weights": _mod_desc("router", "none"),
        "router_compute": "fp32_teacher_ref",
        "norms_hc": _mod_desc("norms_hc", "bf16_or_fp32"),
        "kv_cache": "bf16",
        "eval_backend": "dequant_ref_only",
    }

    return {
        "schema_version": "quantmark-autopsy-v1",
        "target": target,
        "revision": revision,
        "format": format_name,
        "files_inspected": files_inspected,
        "n_tensors_grouped": len(tensors),
        "disk_bytes": int(disk_bytes),
        "disk_size_gib": disk_bytes / (1 << 30),
        "footprint_scope": "selected weight files including quantization auxiliaries",
        "active_weight_bytes": int(active_weight_bytes),
        "active_weight_gib": round(active_weight_bytes / float(1 << 30), 4),
        "total_params": int(total_params),
        "effective_bpw": effective_bpw,
        "disk_bpw": disk_bpw,
        "routed_bpw": round(routed_bpw, 4) if routed_bpw is not None else None,
        "quant_component_map": qmap,
        "modules": modules_out,
        "allocation_traps": flags,
        "n_layers_detected": len(per_layer_out),
        "per_layer": per_layer_out,
        "gguf_meta": gguf_meta or None,
    }


# ---------------------------------------------------------------------------
# GGUF Variant Grouping Helper
# ---------------------------------------------------------------------------

def group_gguf_variants(file_entries: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group single-file and multi-shard GGUF files into named quant variants."""
    variants: dict[str, list[dict[str, Any]]] = {}
    for entry in file_entries:
        p = str(entry["path"])
        if not p.lower().endswith(".gguf"):
            continue
        if "mmproj" in p.lower() or "imatrix" in p.lower():
            continue
        vname = _SHARD_SUFFIX_RE.sub("", p)
        if vname.lower().endswith(".gguf"):
            vname = vname[:-5]
        variants.setdefault(vname, []).append(entry)
    for v in variants.values():
        v.sort(key=lambda e: e["path"])
    return dict(sorted(variants.items()))


# ---------------------------------------------------------------------------
# High-Level Local & Remote Inspection Drivers
# ---------------------------------------------------------------------------

def one_variant(options, variant):
    keys = list(options)
    if variant:
        q = variant.lower()
        exact = [k for k in keys if q in (k.lower(), Path(k).stem.lower(),
                                         Path(k).stem.lower().removeprefix("exlr8-manifest-"))]
        keys = exact or [k for k in keys if q in k.lower()]
    if len(keys) != 1:
        raise ValueError(f"Expected one checkpoint for {variant!r}, found: {keys[:20]}")
    return keys[0]


def select_gguf(entries, variant=None):
    groups = group_gguf_variants(entries)
    selected = groups[one_variant(groups, variant)]
    parts = [_SHARD_SUFFIX_RE.search(e["path"]) for e in selected]
    if any(parts):
        if any(m is None or int(m[1]) != i or int(m[2]) != len(parts)
               for i, m in enumerate(parts, 1)):
            raise ValueError("Incomplete or inconsistent GGUF split")
    elif len(selected) != 1:
        raise ValueError("Duplicate GGUF file")
    return selected


def check_gguf_parts(parts):
    total = sum(len(ts) for _, ts in parts)
    if not total:
        raise ValueError("Empty GGUF checkpoint")
    split = any("split.no" in m or "split.count" in m for m, _ in parts)
    for i, (meta, _) in enumerate(parts):
        if split and (meta.get("split.count") != len(parts) or meta.get("split.no") != i):
            raise ValueError("Incomplete GGUF split metadata")
        if meta.get("split.tensors.count", total) != total:
            raise ValueError("GGUF split tensor count mismatch")


def gguf_runner_index(names, sizes, read_range, pool):
    """Use the same split, extent and type checks for local and streamed runners."""
    entries = select_gguf([{"path": str(n), "size": size} for n, size in zip(names, sizes, strict=True)])
    if len(entries) != len(names):
        raise ValueError("Unexpected files in GGUF checkpoint")

    def read(entry):
        name = entry["path"]
        return inspect_gguf_stream(lambda n: read_range(name, 0, n),
                                   file_size=entry["size"], source_file=name)

    parts = list(pool.map(read, entries))
    check_gguf_parts(parts)
    index = {}
    for _, tensors in parts:
        for t in tensors:
            if t.name in index:
                raise ValueError(f"Duplicate tensor {t.name}")
            index[t.name] = (t.source_file, t.data_offset, t.shape, t.ggml_type_id, t.nbytes)
    return index


def local_gguf_index(paths, readers, pool):
    def read(name, start, stop):
        with open(name, "rb") as f:
            return f.read(stop)

    expected = gguf_runner_index(paths, [p.stat().st_size for p in paths], read, pool)
    index = {}
    for path, reader in zip(paths, readers, strict=True):
        for tensor in reader.tensors:
            name = str(tensor.name)
            actual = (str(path), int(tensor.data_offset), tuple(tensor.shape),
                      int(tensor.tensor_type), int(tensor.n_bytes))
            if expected.pop(name, None) != actual:
                raise ValueError(f"Reader/header mismatch for {name}")
            index[name] = (path, tensor)
    if expected:
        raise ValueError("Incomplete GGUF reader index")
    return index


def local_files(path):
    path = Path(path)
    if path.is_file():
        return {path.name: {"path": path.name, "full": path, "size": path.stat().st_size}}
    if not path.is_dir():
        raise FileNotFoundError(path)
    return {str(f.relative_to(path)): {"path": str(f.relative_to(path)), "full": f,
                                      "size": f.stat().st_size}
            for f in sorted(path.rglob("*"))
            if f.suffix.lower() in (".gguf", ".safetensors", ".json", ".bin", ".basalt", ".strata") and f.is_file()}


def read_st_header(entry):
    if "full" in entry:
        with entry["full"].open("rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            raw = f.read(n)
    else:
        n, = struct.unpack("<Q", _http_get_bytes(entry["url"], byte_range=(0, 7)))
        raw = _http_get_bytes(entry["url"], byte_range=(8, 7 + n))
    header = json.loads(raw)
    end = 0
    for lo, hi in sorted(v["data_offsets"] for k, v in header.items() if k != "__metadata__"):
        if lo != end or hi < lo:
            raise ValueError(f"Bad tensor extent in {entry['path']}")
        end = hi
    if not n or 8 + n + end != entry["size"]:
        raise ValueError(f"Truncated or oversized safetensors: {entry['path']}")
    return header


def read_json_entry(entry):
    return (json.loads(entry["full"].read_bytes()) if "full" in entry
            else _http_get_json(entry["url"]))


def merge_headers(headers, weight_map=None):
    combined, owners = {}, {}
    for filename, header in headers.items():
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if name in owners:
                raise ValueError(f"Duplicate tensor {name} in {filename} and {owners[name]}")
            owners[name], combined[name] = filename, info
    if not owners or (weight_map is not None and owners != weight_map):
        raise ValueError("Empty checkpoint or safetensors index/header mismatch")
    return combined, owners


def select_safetensors(files, variant=None, workers=8):
    """Read only one checkpoint and compare any index against actual shard headers."""
    indexes = [p for p in files if p.endswith(".safetensors.index.json")]
    weight_map = None
    if indexes:
        index = one_variant(indexes, variant)
        weight_map = {k: str(Path(index).parent / f)
                      for k, f in read_json_entry(files[index])["weight_map"].items()}
        paths = sorted(set(weight_map.values()))
        if not paths or not all(p in files and p.endswith(".safetensors") for p in paths):
            raise ValueError("Incomplete safetensors index")
    else:
        paths = [p for p in files if p.endswith(".safetensors")]
        if variant:
            exact = [p for p in paths if p == variant or Path(p).stem == variant]
            paths = exact or [p for p in paths if variant.lower() in p.lower()]
        if not paths or len({Path(p).parent for p in paths}) != 1:
            raise ValueError("Select one safetensors checkpoint")
        parts = [re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", p) for p in sorted(paths)]
        if any(parts) and (not all(parts) or any(
                m[1] != parts[0][1] or int(m[2]) != i or int(m[3]) != len(parts)
                for i, m in enumerate(parts, 1))):
            raise ValueError("Incomplete or ambiguous safetensors shard set")
    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(paths)))) as pool:
        headers = dict(zip(paths, pool.map(read_st_header, (files[p] for p in paths))))
    return merge_headers(headers, weight_map)


def st_report(files, raw, owners, target, revision=None, configs=None, total_params=None):
    paths = sorted(set(owners.values()))
    _, tensors = parse_safetensors_header_dict(raw)
    for t in tensors:
        t.source_file = owners[t.name]
    return build_autopsy_report(
        target=target, revision=revision, files_inspected=paths,
        format_name=detect_quant_format(target, paths, tensors, configs or {}),
        disk_bytes=sum(files[p]["size"] for p in paths), tensors=tensors,
        total_params_override=total_params)


def selected_payload(headers, sizes, *, streamed=False):
    """Measure actual non-padding tensors and whole files, independent of transfer bytes."""
    active = disk = 0
    for name, (start, header) in headers.items():
        end = 0
        spans = sorted((*v["data_offsets"], k) for k, v in header.items() if k != "__metadata__")
        for lo, hi, key in spans:
            if lo != end or hi < lo:
                raise ValueError(f"Invalid payload extent in {name}")
            end = hi
            if key.startswith("__pad"):
                continue
            if streamed:
                # GLM loads same-shaped overrides in place, and fetches only these code tensors.
                if name.startswith("manifests/"):
                    continue
                if name.endswith(".k3.safetensors") and not key.startswith("trellis."):
                    continue
                if name.endswith(".k4.safetensors") and not key.startswith("shared.trellis."):
                    continue
            active += hi - lo
        if start + end != sizes[name]:
            raise ValueError(f"Wrong physical size for {name}")
        disk += sizes[name]
    return active, disk


def _exlr8_width_key(bit_val: float | int) -> str:
    return "k" + format(float(bit_val), "g").replace(".", "p")


def _exlr8_manifest_active_bytes(
    headers: dict[str, tuple[int, dict[str, Any]]],
    sizes: dict[str, int],
    manifest_name: str,
    layers: int,
    files: dict[str, Any],
) -> tuple[int, int] | None:
    """Compute exact physical bytes for ONLY the experts & index slices selected by an EXLR8 manifest.

    Returns ``(active_bytes, disk_bytes)`` when ``manifest_name`` embeds an EXLR8 ``layers`` routing map,
    or ``None`` for synthetic/legacy manifests without routing metadata.
    """
    if manifest_name.endswith(".json"):
        meta = read_json_entry(files[manifest_name])
    elif manifest_name in headers:
        raw_meta = headers[manifest_name][1].get("__metadata__", {}).get("manifest")
        if not raw_meta:
            return None
        meta = json.loads(raw_meta)
    else:
        return None

    layer_map = meta.get("layers") if isinstance(meta, dict) else None
    if not isinstance(layer_map, dict) or not layer_map:
        return None

    # 1. Exact active + disk bytes of non-expert files (dense, vocab, manifest overlay)
    non_expert_headers = {k: v for k, v in headers.items() if not k.startswith("experts/")}
    non_expert_sizes = {k: sizes[k] for k in non_expert_headers}
    active, disk = selected_payload(non_expert_headers, non_expert_sizes)
    if manifest_name.endswith(".json"):
        disk += files[manifest_name]["size"]

    # 2. Exact manifest-selected routed expert tensors & matching per-width index tensors per layer
    for layer in range(layers):
        lcfg = layer_map.get(str(layer))
        if not isinstance(lcfg, dict):
            raise ValueError(f"Manifest {manifest_name} missing layer {layer} routing entry")
        used_widths: set[str] = set()
        layer_active = 0
        for proj in ("gate", "up", "down"):
            grid = lcfg.get(proj)
            if grid is None:
                continue
            if isinstance(grid, (int, float)) and not isinstance(grid, bool):
                w_counts = {_exlr8_width_key(grid): 1}
                denom = 1
            elif isinstance(grid, list) and grid:
                flat = _flatten_manifest_bits(grid)
                if not flat:
                    continue
                w_counts = {}
                for b in flat:
                    wk = _exlr8_width_key(b)
                    w_counts[wk] = w_counts.get(wk, 0) + 1
                denom = len(flat)
            else:
                continue

            for wk, cnt in w_counts.items():
                used_widths.add(wk)
                fname = f"experts/exlr8-layer-{layer:03d}.{wk}.safetensors"
                if fname not in headers:
                    raise ValueError(f"Manifest {manifest_name} references missing expert file {fname}")
                _, hdr = headers[fname]
                proj_spans = [
                    (int(info["data_offsets"][1]) - int(info["data_offsets"][0]))
                    for k, info in hdr.items()
                    if k != "__metadata__"
                    and not k.startswith("__pad")
                    and (k.startswith(f"trellis.{proj}.") or k == f"trellis.{proj}")
                ]
                if not proj_spans:
                    raise ValueError(f"Missing trellis.{proj} tensor in {fname}")
                proj_bytes = sum(proj_spans)
                if denom == 1:
                    layer_active += proj_bytes
                else:
                    if proj_bytes % denom != 0:
                        layer_active += int(round(proj_bytes * cnt / denom))
                    else:
                        layer_active += (proj_bytes // denom) * cnt

        idx_fname = f"experts/exlr8-layer-{layer:03d}.index.safetensors"
        if idx_fname in headers:
            _, ihdr = headers[idx_fname]
            for k, info in ihdr.items():
                if k == "__metadata__" or k.startswith("__pad"):
                    continue
                lo, hi = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                head_tok = k.split(".", 1)[0]
                if head_tok.startswith("k") and len(head_tok) >= 2 and head_tok[1].isdigit():
                    if head_tok in used_widths:
                        layer_active += hi - lo
                else:
                    layer_active += hi - lo

        active += layer_active
        disk += layer_active

    return active, disk


def exlr8_inventory(root, manifest, dense, widths, layers, params):
    """Qwen runner: count the manifest-selected physical weight payloads (never multi-width overcounting)."""
    from .loaders.base import footprint
    files = local_files(root)
    directory = "dense" if dense == "q8" else f"dense/{dense}"
    selected = [f"{directory}/exlr8-dense.safetensors"]
    if "dense/exlr8-vocab.safetensors" in files:
        selected.append("dense/exlr8-vocab.safetensors")
    if manifest.endswith(".safetensors"):
        selected.append(manifest)
    if not widths or not layers:
        raise ValueError("Missing expert widths or layers")
    for layer in range(layers):
        prefix = f"experts/exlr8-layer-{layer:03d}."
        selected.extend(prefix + width + ".safetensors" for width in ["index", *widths])
    headers, sizes = {}, {}
    for name in selected:
        if name not in files:
            raise ValueError(f"Missing selected EXLR8 weight file: {name}")
        entry = files[name]
        with entry["full"].open("rb") as f:
            start = 8 + struct.unpack("<Q", f.read(8))[0]
        headers[name] = (start, read_st_header(entry))
        sizes[name] = entry["size"]
    # Always validate physical integrity of every selected shard first
    active_all, disk_all = selected_payload(headers, sizes)
    sliced = _exlr8_manifest_active_bytes(headers, sizes, manifest, layers, files)
    if sliced is not None:
        active, disk = sliced
        scope = "selected dense, manifest and manifest-selected expert/index payloads; decoded logical weights"
    else:
        active, disk = active_all, disk_all
        if manifest.endswith(".json"):
            disk += files[manifest]["size"]
        scope = "selected dense, manifest and complete selected expert width/index payloads; decoded logical weights"
    return footprint(active, disk, params, scope)


def _exlr8_report(files, manifests, variant, target, revision, total_params):
    mp = one_variant(manifests, variant)
    if mp.endswith(".json"):
        manifest, overlay = read_json_entry(files[mp]), {}
    else:
        overlay = read_st_header(files[mp])
        manifest = json.loads(overlay.pop("__metadata__")["manifest"])
    if "_st_tensors" in manifest:
        packed = manifest["_st_tensors"]
        if not isinstance(packed, dict) or (overlay and packed != overlay):
            raise ValueError("Conflicting manifest tensor inventory")
        overlay = packed
    routed = parse_exlr8_manifest_routed(manifest, source_file=mp)
    projected = sum(t.nbytes for t in routed)
    dense = manifest.get("dense", "q8")
    candidates = [p for p in files if p.startswith("dense/") and p.endswith(".safetensors")]
    prefix = f"dense/{dense}"
    if dense == "q8" and not any(str(Path(p).parent) == prefix for p in candidates):
        prefix = "dense"
    dense_paths = [p for p in candidates if str(Path(p).parent) == prefix or
                   p == "dense/exlr8-vocab.safetensors"]
    if candidates and not any(str(Path(p).parent) == prefix and "vocab" not in p for p in dense_paths):
        raise ValueError(f"Missing selected dense weights: {dense}")
    selected = [mp, *dense_paths]
    def logical(t):
        key = re.sub(r"\.(weight|q8|trellis(?:\.[^.]+)?|qweight)$", "", t.name.removeprefix("dense."))
        for suffix in ("embed_tokens", "lm_head"):
            if key.endswith("." + suffix):
                return suffix
        return key

    # Keep layer-local names distinct. Treat vocabulary and manifest as ordered
    # overrides, never as duplicate parameters or as additional dense tiers.
    headers = {}
    vocab = "dense/exlr8-vocab.safetensors"
    for p in dense_paths:
        header = read_st_header(files[p])
        layer = re.search(r"exlr8-dense-(\d+)\.safetensors$", p)
        prefix = f"model.layers.{int(layer[1])}." if layer else ""
        headers[p] = {prefix + k: v for k, v in header.items()
                      if not k.startswith(("__metadata__", "__pad"))}
    preferred = headers.pop(vocab, {})
    tensors = []
    if headers:
        raw, _ = merge_headers(headers)
        _, tensors = parse_safetensors_header_dict(raw)
    for path, raw in ((vocab, preferred), (mp, overlay)):
        _, overrides = parse_safetensors_header_dict(raw, source_file=path)
        overridden = {logical(t) for t in overrides}
        tensors = [t for t in tensors if logical(t) not in overridden] + overrides
    tensors.extend(routed)
    widths = {"k" + format(b, "g").replace(".", "p")
              for layer in manifest.get("layers", {}).values()
              for proj in ("gate", "up", "down", "shared")
              for b in _flatten_manifest_bits(layer.get(proj))}
    expert_files = [p for p in files if p.startswith("experts/") and
                    p.endswith(tuple(f".{w}.safetensors" for w in widths | {"index"}))]
    selected.extend(expert_files)
    external = 0
    ple = manifest.get("ple")
    if ple and ple != "none":
        desc = [p for p in files if p.startswith("ple/") and p.endswith(".json")]
        if not isinstance(ple, str):
            raise ValueError("Invalid PLE selection")
        matches = [p for p in desc if ple.lower() in p.lower()]
        pp = one_variant(matches or desc, ple if matches else None)
        d = read_json_entry(files[pp])
        rows, dim, nb = int(d["rows"]), int(d["dim"]), int(d["file_bytes"])
        dtype = str(d.get("dtype") or d.get("source_dtype") or ple).upper()
        if (min(rows, dim, nb) <= 0 or (not matches and dtype.lower() != ple.lower())
                or ("row_bytes" in d and int(d["row_bytes"]) * rows != nb)
                or (dtype == "BF16" and nb != 2 * rows * dim)):
            raise ValueError("Invalid or unrelated PLE descriptor")
        selected.append(pp)
        if d.get("file"):
            table = str(Path(pp).parent / d["file"])
            if table not in files or files[table]["size"] != nb:
                raise ValueError("Missing or truncated PLE table")
            selected.append(table)
        else:
            external = nb
        layer = int(d.get("layer", 1))
        tensors.append(TensorInfo(f"model.layers.{layer}.ple.weight", (rows, dim), dtype, nb,
                                  rows * dim, 8 * nb / (rows * dim), "engram_or_ple", layer, pp))
    report = build_autopsy_report(
        target=f"{target}:{Path(mp).stem}", revision=revision, format_name="exlr8",
        disk_bytes=sum(files[p]["size"] for p in selected) + external,
        files_inspected=selected, tensors=tensors, total_params_override=total_params)
    report.update(projected_code_bytes=projected, dense=dense,
                  footprint_scope="selected physical files plus descriptor table; active expert codes projected",
                  expert_files_present=bool(expert_files))
    return report


def _inspect(files, target, revision, variant, total_params, workers=8):
    manifests = [p for p in files if "exlr8-manifest-" in p and p.endswith((".json", ".safetensors"))]
    if manifests:
        return _exlr8_report(files, manifests, variant, target, revision, total_params)
    gg = group_gguf_variants(list(files.values()))
    special = [p for p in files if p.endswith((".basalt", ".strata"))]
    if not special and not gg:
        configs = {p: read_json_entry(files[p]) for p in ("config.json", "quantize_config.json",
                   "quantization_config.json", "exl3_config.json") if p in files}
        raw, owners = select_safetensors(files, variant, workers)
        return st_report(files, raw, owners, target, revision, configs, total_params)
    if special:
        p = one_variant(special, variant)
        e = files[p]
        if p.endswith(".basalt"):
            if "full" in e:
                meta, tensors = inspect_basalt_local(e["full"], file_size=e["size"], source_file=p)
            else:
                meta, tensors = inspect_basalt_remote(e["url"], file_size=e["size"], source_file=p)
        else:
            sz = e["size"]
            meta = {"container": "STRATA", "container_bytes": sz}
            tensors = [TensorInfo(p, (sz,), "STRATA_PACKED", sz, 0, 0., "other", None, p)]
        entries = [e]
    else:
        entries = select_gguf(list(files.values()), variant)
        def inspect(entry):
            def prefix(n):
                if "full" in entry:
                    with entry["full"].open("rb") as f:
                        return f.read(n)
                return _http_get_bytes(entry["url"], byte_range=(0, n - 1))
            return inspect_gguf_stream(prefix, file_size=entry["size"], source_file=entry["path"])
        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(entries)))) as pool:
            parts = list(pool.map(inspect, entries))
        check_gguf_parts(parts)
        meta = parts[0][0]
        tensors = [t for _, part in parts for t in part]
    paths = [e["path"] for e in entries]
    return build_autopsy_report(
        target=target, revision=revision, format_name=detect_quant_format(target, paths, tensors, {}),
        disk_bytes=sum(e["size"] for e in entries), files_inspected=paths,
        tensors=tensors, gguf_meta=meta, total_params_override=total_params)


def inspect_local_path(path: Path, *, variant: str | None = None, total_params: int | None = None):
    return _inspect(local_files(path), Path(path).name, None, variant, total_params)


def pinned_revision(repo_id, revision="main"):
    if re.fullmatch("[0-9a-f]{40}", revision):
        return revision
    sha = hf_model_info(repo_id, revision=revision)["sha"]
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("HF did not return an immutable snapshot")
    return sha


def inspect_hf_repo(repo_id: str, *, revision: str = "main", variant: str | None = None,
                    file_filter: str | None = None, total_params: int | None = None, max_workers: int = 8):
    sha = pinned_revision(repo_id, revision)
    files = {e["path"]: dict(e, url=hf_resolve_model_url(repo_id, sha, e["path"]))
             for e in hf_list_tree(repo_id, revision=sha)}
    if file_filter:
        matches = [p for p in files if file_filter.lower() in p.lower()]
        p = one_variant(matches, file_filter)
        if "exlr8-manifest-" in p:
            variant = p
        else:
            files = {p: files[p]}
    report = _inspect(files, repo_id, sha, variant, total_params, max_workers)
    report["repo_id"] = repo_id
    return report


def format_autopsy_markdown(report: dict[str, Any]) -> str:
    """Format an autopsy report into a clean Markdown breakdown matching Teardown Section 3."""
    lines: list[str] = []
    rev = (report.get("revision") or "local")[:12]
    lines.append(f"### `{report['target']}` (`{report['format']}` @ `{rev}`)")
    lines.append(
        f"- **Disk:** `{report['disk_size_gib']:.2f} GiB` | "
        f"**Active weights:** `{report['active_weight_gib']:.2f} GiB` | "
        f"**Eff. BPW:** `{report['effective_bpw']}` | "
        f"**Routed BPW:** `{report['routed_bpw']}` | "
        f"**Layers:** `{report['n_layers_detected']}`"
    )
    traps = report.get("allocation_traps") or {}
    active = traps.get("active_traps") or []
    lines.append(
        f"- **Allocation Traps:** `{', '.join(active) if active else 'NONE'}` "
        f"| **Non-uniform experts:** `{traps.get('non_uniform_experts')}` "
        f"(range `{traps.get('routed_bpw_range')}`)"
    )
    lines.append("")
    lines.append("| Component | Dtype / Bit Allocation | Size (GiB) | Params |")
    lines.append("| :--- | :--- | ---: | ---: |")
    mods = report.get("modules") or {}
    for key in (
        "embed_tokens",
        "lm_head",
        "attention",
        "router",
        "shared_expert",
        "dense_mlp",
        "routed_experts",
        "engram_or_ple",
        "norms_hc",
        "vision_or_mtp",
        "other",
    ):
        if key not in mods:
            continue
        m = mods[key]
        lines.append(f"| `{key}` | `{m['dominant_dtype']}` | {m['gib']:.3f} | {m['params']:,} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", type=str, help="HuggingFace repo ID (e.g. unsloth/Qwen4-35B-A3B-GGUF)")
    src.add_argument("--local", type=Path, help="Local GGUF/safetensors file or directory")
    ap.add_argument("--revision", type=str, default="main", help="HF git revision/branch/SHA (default: main)")
    ap.add_argument("--variant", type=str, default=None, help="Select a GGUF/safetensors variant substring")
    ap.add_argument("--file", type=str, default=None, help="Exact file/substring filter inside HF repo")
    ap.add_argument("--list-variants", action="store_true", help="List available GGUF variants in an HF repo and exit")
    ap.add_argument("--total-params", type=int, default=None, help="Optional canonical model param count override")
    ap.add_argument("--workers", type=int, default=8, help="Parallel HTTP Range header workers (default: 8)")
    ap.add_argument("--out", type=Path, default=None, help="Write full autopsy JSON to path")
    ap.add_argument("--markdown", action="store_true", help="Print Markdown summary table")
    args = ap.parse_args(argv)

    if args.list_variants:
        if not args.hf:
            ap.error("--list-variants requires --hf")
        info = hf_model_info(args.hf, revision=args.revision)
        sha = str(info.get("sha") or args.revision)
        tree = hf_list_tree(args.hf, revision=sha)
        vgroups = group_gguf_variants([e for e in tree if e["path"].lower().endswith(".gguf")])
        for vname, entries in vgroups.items():
            tot_gib = sum(int(e["size"]) for e in entries) / float(1 << 30)
            print(f"{vname:48s}  {len(entries):2d} file(s)  {tot_gib:7.2f} GiB")
        return 0

    if args.hf:
        report = inspect_hf_repo(
            args.hf,
            revision=args.revision,
            variant=args.variant,
            file_filter=args.file,
            total_params=args.total_params,
            max_workers=args.workers,
        )
    else:
        report = inspect_local_path(args.local, variant=args.variant, total_params=args.total_params)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.markdown:
        print(format_autopsy_markdown(report))
    elif not args.out:
        print(json.dumps(report, indent=2))
    else:
        traps = report["allocation_traps"]["active_traps"]
        print(
            f"INSPECTED {report['target']} ({report['format']}) -> {args.out} | "
            f"disk={report['disk_size_gib']:.2f} GiB, eff_bpw={report['effective_bpw']}, "
            f"routed_bpw={report['routed_bpw']}, traps={traps}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
