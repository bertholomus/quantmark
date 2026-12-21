#!/usr/bin/env python3
"""Deterministic per-model tokenizer packer for QuantMark (Kindling KL Eval Corpus v1).

Converts tokenizer-agnostic raw UTF-8 JSONL shards into fixed-shape `.npy` arrays with:
  - `*_ids.npy`         : int32 [N, S] token IDs
  - `*_valid_mask.npy`  : bool  [N, S-1] valid next-token prediction mask (0 on pad & doc-boundary crossings)
  - `*_score_mask.npy`  : bool  [N, S-1] model-written/assistant mask for chat records, valid mask for raw text
  - `*_domain_ids.npy`  : int16 [N] single homogeneous domain ID per row (for exact macro-averaged KL)
  - `*_tier_ids.npy`    : int8  [N] tier ID per row (0=public, 1=private_vault)
  - `*_pos_buckets.npy` : int8  [N, S-1] position bucket IDs (0:[0,512), 1:[512,2048), 2:[2048,8192), 3:8192+)
  - `*_manifest.json`   : SHA-256 receipts, token counts, domain balance, sequence distributions, zero-truncation check

Usage:
  python3 quant/kl_eval/pack_corpus.py --corpus corpus_v1 --model /path/to/tokenizer \\
      --out corpus_v1/packed/qwen4-35b-a3b --seq 2048 --long-seq 32768 --tier all
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import secrets
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from quant.kl_eval.schema import (
        ALL_TIERS,
        CANARY_DOMAINS,
        CORPUS_VERSION,
        DOMAINS,
        DOMAIN_TO_ID,
        ID_TO_DOMAIN,
        ID_TO_TIER,
        POS_BUCKET_EDGES,
        POS_BUCKET_NAMES,
        PROCEDURAL_SOURCE_DATASET,
        SLICES,
        SUITE_NAME,
        TIER_TO_ID,
        validate_record,
    )
else:
    from .schema import (
        ALL_TIERS,
        CANARY_DOMAINS,
        CORPUS_VERSION,
        DOMAINS,
        DOMAIN_TO_ID,
        ID_TO_DOMAIN,
        ID_TO_TIER,
        POS_BUCKET_EDGES,
        POS_BUCKET_NAMES,
        PROCEDURAL_SOURCE_DATASET,
        SLICES,
        SUITE_NAME,
        TIER_TO_ID,
        validate_record,
    )

# Default target rows per (domain, tier) for standard slices at seq=2048 across 10 domains.
DEFAULT_FAST_ROWS_PER_DOMAIN_TIER = 7     # 7 * 10 domains * 2 tiers = 140 rows * 2048 = 286,720 tokens
DEFAULT_FULL_EXT_ROWS_PER_DOMAIN_TIER = 14  # 14 * 10 * 2 = 280 rows * 2048 = 573,440 tokens
VALID_PACK_MODES: tuple[str, ...] = ("single_doc", "multi_doc")

# Token class IDs aligned with quant/kl_eval/logit_metrics.py TOKEN_CLASS_NAMES:
# 0=lexical_other, 1=control_protocol, 2=digits, 3=struct_syntax
TOK_CLASS_LEXICAL = 0
TOK_CLASS_CONTROL = 1
TOK_CLASS_DIGITS = 2
TOK_CLASS_STRUCT = 3

_KNOWN_STOP_TOKEN_STRINGS: tuple[str, ...] = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<end_of_turn>",
    "</s>",
    "<|return|>",
    "<|end|>",
    "<|user|>",
    "<end>",
)
_CONTROL_SUBSTRINGS: tuple[str, ...] = (
    "<|",
    "|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<function_call>",
    "</function_call>",
    "<end>",
    "</s>",
    "<s>",
    "<bos>",
    "<eos>",
    "<pad>",
)
_DIGIT_CHARS = frozenset("0123456789.,+-_%")
_STRUCT_CHARS = frozenset("{}[]():,;=\"'/\\|<>+-*`~!@#$%^&? \t\r\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_pos_buckets(n_rows: int, seq_len: int) -> np.ndarray:
    """Return int8 [n_rows, seq_len - 1] position bucket indices matching POS_BUCKET_EDGES."""
    pos = np.arange(seq_len - 1, dtype=np.int32)
    buckets = np.digitize(pos, POS_BUCKET_EDGES).astype(np.int8)
    return np.broadcast_to(buckets[None, :], (n_rows, seq_len - 1)).copy()


def make_pos_buckets_from_local_pos(doc_local_pos: np.ndarray) -> np.ndarray:
    """Compute int8 [N, S-1] position buckets from per-document local positions (pad falls back to col index)."""
    if doc_local_pos.ndim != 2 or doc_local_pos.shape[1] < 2:
        return np.zeros((doc_local_pos.shape[0], max(0, doc_local_pos.shape[1] - 1)), dtype=np.int8)
    raw = doc_local_pos[:, :-1]
    col_pos = np.broadcast_to(np.arange(raw.shape[1], dtype=np.int32)[None, :], raw.shape)
    lp = np.where(raw >= 0, raw, col_pos)
    return np.digitize(lp, POS_BUCKET_EDGES).astype(np.int8)


def validate_document_positions(bundle: dict[str, np.ndarray]) -> None:
    """Reconstruct document-local offsets, separators and padding independently."""
    docs, pos = bundle["doc_ids"], bundle["doc_local_pos"]
    if docs.shape != bundle["ids"].shape or pos.shape != docs.shape:
        raise ValueError("Document position shape mismatch")
    live = docs >= 0
    same_doc = live[:, 1:] & (docs[:, 1:] == docs[:, :-1])
    starts = live.copy()
    starts[:, 1:] &= ~same_doc
    cols = np.arange(docs.shape[1])
    offsets = cols - np.maximum.accumulate(np.where(starts, cols, 0), axis=1)
    if (not np.array_equal(pos, np.where(live, offsets, -1))
            or not np.array_equal(docs, np.where(live, starts.cumsum(axis=1) - 1, -1))
            or not np.array_equal(bundle["valid_mask"], same_doc)
            or not np.array_equal(bundle["pos_buckets"], make_pos_buckets_from_local_pos(pos))):
        raise ValueError("Invalid document-local positions, valid_mask or pos_buckets")


def _get_stop_token_ids(tok: Any) -> set[int]:
    """Collect chat stop/EOS token IDs for post-stop mask truncation."""
    stop_ids: set[int] = set()
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int) and eos >= 0:
        stop_ids.add(int(eos))
    elif isinstance(eos, (list, tuple)):
        for x in eos:
            if isinstance(x, int) and x >= 0:
                stop_ids.add(int(x))
    unk = getattr(tok, "unk_token_id", None)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if callable(conv):
        for s in _KNOWN_STOP_TOKEN_STRINGS:
            try:
                tid = conv(s)
            except Exception:
                continue
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                stop_ids.add(int(tid))
    elif hasattr(tok, "_vocab") and isinstance(tok._vocab, dict):
        for s in _KNOWN_STOP_TOKEN_STRINGS:
            if s in tok._vocab:
                stop_ids.add(int(tok._vocab[s]))
    return stop_ids


def _resolve_special_marker_ids(tok: Any, markers: tuple[str, ...]) -> set[int]:
    ids: set[int] = set()
    unk = getattr(tok, "unk_token_id", None)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if callable(conv):
        for s in markers:
            try:
                tid = conv(s)
            except Exception:
                continue
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                ids.add(int(tid))
    elif hasattr(tok, "_vocab") and isinstance(tok._vocab, dict):
        for s in markers:
            if s in tok._vocab:
                ids.add(int(tok._vocab[s]))
    return ids


def build_vocab_token_classes(tok: Any, vocab_size: int | None = None) -> tuple[np.ndarray, list[int]]:
    """Classify every vocab token ID into uint8 [V]: 0=lexical, 1=control_protocol, 2=digits, 3=struct_syntax."""
    vocab: dict[str, int] = {}
    if callable(getattr(tok, "get_vocab", None)):
        try:
            vocab = dict(tok.get_vocab())
        except Exception:
            vocab = {}
    elif hasattr(tok, "_vocab") and isinstance(tok._vocab, dict):
        vocab = dict(tok._vocab)

    if vocab_size is None:
        try:
            vocab_size = len(tok)
        except Exception:
            vocab_size = (max(vocab.values()) + 1) if vocab else 0
    if vocab:
        vocab_size = max(int(vocab_size), max(int(v) for v in vocab.values()) + 1)

    classes = np.full((int(vocab_size),), TOK_CLASS_LEXICAL, dtype=np.uint8)
    special_ids: set[int] = set(_get_stop_token_ids(tok))
    for attr in ("bos_token_id", "pad_token_id", "eos_token_id"):
        v = getattr(tok, attr, None)
        if isinstance(v, int) and 0 <= v < vocab_size:
            special_ids.add(int(v))
    all_spec = getattr(tok, "all_special_ids", None)
    if isinstance(all_spec, (list, tuple, set)):
        for sid in all_spec:
            if isinstance(sid, int) and 0 <= sid < vocab_size:
                special_ids.add(int(sid))

    for tok_str, tid in vocab.items():
        if not isinstance(tid, int) or tid < 0 or tid >= vocab_size:
            continue
        if tid in special_ids or any(sub in tok_str for sub in _CONTROL_SUBSTRINGS):
            classes[tid] = TOK_CLASS_CONTROL
            special_ids.add(tid)
            continue
        # Strip BPE space prefixes (\u0120 = Ġ, \u2581 = ▁) and byte-level newline/tab glyphs (Ċ/ĉ).
        norm = tok_str.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n").replace("\u0109", "\t")
        stripped = norm.strip()
        if not stripped:
            if norm:
                classes[tid] = TOK_CLASS_STRUCT
            continue
        if any(ch.isdigit() for ch in stripped) and all(ch in _DIGIT_CHARS for ch in stripped):
            classes[tid] = TOK_CLASS_DIGITS
        elif all(ch in _STRUCT_CHARS for ch in norm):
            classes[tid] = TOK_CLASS_STRUCT

    for sid in special_ids:
        if 0 <= sid < vocab_size:
            classes[sid] = TOK_CLASS_CONTROL
    control_ids = sorted(int(x) for x in np.flatnonzero(classes == TOK_CLASS_CONTROL).tolist())
    return classes, control_ids


def compute_tokenizer_fingerprint(model_dir: Path, tok: Any, vocab_size: int, eos_id: int) -> str:
    """Compute composite SHA-256 fingerprint over tokenizer config/vocab/chat-template artifacts."""
    file_hashes: dict[str, str] = {}
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
    ):
        fp = model_dir / fname
        if fp.exists() and fp.is_file():
            file_hashes[fname] = sha256_file(fp)
    ct = getattr(tok, "chat_template", None)
    ct_sha = _sha256_bytes(str(ct).encode("utf-8")) if ct else None
    payload = {
        "files": file_hashes,
        "vocab_size": int(vocab_size),
        "eos_token_id": int(eos_id),
        "chat_template_sha256": ct_sha,
    }
    return _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def release_completeness(domains, tiers, slices, tokens, position_groups):
    """One coverage gate for packing, emission and paired full-release comparisons."""
    errors = []
    counts = Counter(zip(slices, domains, tiers))
    totals = {}
    targets = {"fast_core": DEFAULT_FAST_ROWS_PER_DOMAIN_TIER,
               "full_extension": DEFAULT_FULL_EXT_ROWS_PER_DOMAIN_TIER}
    for sl in SLICES:
        tier_counts = {t: sum(n for (s, _, tier), n in counts.items() if s == sl and tier == t)
                       for t in ("public", "private_vault")}
        totals[sl] = tier_counts
        n = sum(tier_counts.values())
        minimum = 2 * len(DOMAINS) * targets[sl] if sl in targets else 8
        if n < minimum:
            errors.append(f"{sl} rows {n} < {minimum}")
        if tier_counts["public"] != tier_counts["private_vault"]:
            errors.append(f"{sl} imbalanced tiers: {tier_counts}")
        if sl in targets:
            for dom in DOMAINS:
                pub, priv = (counts[sl, dom, t] for t in tier_counts)
                if min(pub, priv) < targets[sl] or pub != priv:
                    errors.append(f"{sl}/{dom}: public={pub}, private_vault={priv}, target={targets[sl]} each")
    missing = sorted(set(POS_BUCKET_NAMES) - set(position_groups))
    if missing:
        errors.append(f"missing pos_buckets: {missing}")
    if tokens < 250_000:
        errors.append(f"total scored tokens {tokens} < 250,000")
    return {"complete": not errors, "status": "full_release" if not errors else "incomplete_release",
            "rows_by_slice_tier": totals, "scored_tokens": tokens, "errors": errors}


def packed_release_completeness(bundles):
    domains, tiers, slices, positions = [], [], [], set()
    tokens = 0
    for sl in SLICES:
        b = bundles[sl]
        ranked = b["tier_ids"] != TIER_TO_ID["calib_trap"]
        domains.extend(ID_TO_DOMAIN[int(d)] for d in b["domain_ids"][ranked])
        tiers.extend(ID_TO_TIER[int(t)] for t in b["tier_ids"][ranked])
        slices.extend([sl] * int(ranked.sum()))
        sm = b["score_mask"] & ranked[:, None]
        tokens += int(sm.sum())
        if {"doc_ids", "doc_local_pos"}.issubset(b):
            validate_document_positions(b)
            pb = b["pos_buckets"]
        else:
            n, seq = b["ids"].shape
            vm = b["valid_mask"]
            if vm.shape[1] > 1 and bool(np.any(~vm[:, :-1] & vm[:, 1:])):
                raise ValueError(f"{sl}: non-prefix valid_mask in single-doc pack")
            pb = make_pos_buckets(n, seq)
            if not np.array_equal(b["pos_buckets"], pb):
                raise ValueError(f"{sl}: pos_buckets does not match canonical single-doc positions for seq_len={seq}")
        positions.update(POS_BUCKET_NAMES[int(i)] for i in np.unique(pb[sm]))
    return release_completeness(domains, tiers, slices, tokens, positions)


def procedural_coverage(packed_dir, manifest, slices):
    generated = manifest.get("generated_cases_by_slice")
    if generated is None:
        return None
    rows = json.loads((packed_dir / "row_meta.json").read_text())
    coverage = {}
    for sl in SLICES:
        packed = sum(len(r["doc_ids"]) for r in rows[sl])
        scored = packed if sl in slices else 0
        if generated[sl] < packed:
            raise ValueError(f"{sl}: packed more procedural cases than generated")
        coverage[sl] = {"generated": generated[sl], "packed": packed,
                        "scored": scored, "omitted": generated[sl] - scored}
    return coverage


def pack_content_sha256(manifest: dict[str, Any]) -> str:
    """Stable identity of the packed content, independent of random vault commitments."""
    content = {k: manifest.get(k) for k in (
        "files", "row_meta_sha256", "vocab_token_classes_file", "control_token_ids",
        "tokenizer_fingerprint_sha256",
    )}
    return _sha256_bytes(json.dumps(content, sort_keys=True, separators=(",", ":")).encode())


def _compute_public_binding_for_arrays(slice_name: str, arrs: dict[str, np.ndarray]) -> dict[str, Any] | None:
    """Compute public-only cryptographic binding (5 SHA-256s) matching distributed_eval.build_public_binding."""
    pub_idx = np.flatnonzero(arrs["tier_ids"] == TIER_TO_ID["public"]).astype(np.int32)
    if pub_idx.size == 0:
        return None
    return {
        "slice": slice_name,
        "public_rows": int(pub_idx.size),
        "public_row_indices_sha256": _sha256_bytes(np.ascontiguousarray(pub_idx, dtype="<i4").tobytes()),
        "public_ids_sha256": _sha256_bytes(np.ascontiguousarray(arrs["ids"][pub_idx], dtype="<i4").tobytes()),
        "public_domain_ids_sha256": _sha256_bytes(np.ascontiguousarray(arrs["domain_ids"][pub_idx], dtype="<i2").tobytes()),
        "public_valid_mask_sha256": _sha256_bytes(np.ascontiguousarray(arrs["valid_mask"][pub_idx], dtype=np.bool_).tobytes()),
        "public_score_mask_sha256": _sha256_bytes(np.ascontiguousarray(arrs["score_mask"][pub_idx], dtype=np.bool_).tobytes()),
        "public_pos_buckets_sha256": _sha256_bytes(np.ascontiguousarray(arrs["pos_buckets"][pub_idx], dtype=np.int8).tobytes()),
    }


def _compute_private_binding_for_arrays(
    slice_name: str,
    arrs: dict[str, np.ndarray],
    salt_hex: str,
    vault_commitment: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute salted commitment over private_vault packed rows without exposing private hashes."""
    priv_idx = np.flatnonzero(arrs["tier_ids"] == TIER_TO_ID["private_vault"]).astype(np.int32)
    if priv_idx.size == 0:
        return None
    h = hashlib.sha256()
    h.update(bytes.fromhex(salt_hex))
    h.update(slice_name.encode("utf-8"))
    h.update(np.ascontiguousarray(arrs["ids"][priv_idx], dtype="<i4").tobytes())
    h.update(np.ascontiguousarray(arrs["score_mask"][priv_idx], dtype=np.bool_).tobytes())
    h.update(np.ascontiguousarray(arrs["domain_ids"][priv_idx], dtype="<i2").tobytes())
    out: dict[str, Any] = {
        "slice": slice_name,
        "private_rows": int(priv_idx.size),
        "private_tokens": int(arrs["score_mask"][priv_idx].sum()),
        "private_pack_salted_sha256": h.hexdigest(),
    }
    if isinstance(vault_commitment, dict):
        if vault_commitment.get("commitment_sha256"):
            out["vault_commit_sha256"] = str(vault_commitment["commitment_sha256"])
        if vault_commitment.get("merkle_root"):
            out["merkle_root"] = str(vault_commitment["merkle_root"])
    return out


def private_score_binding(manifest, pack_sha, bundles, slices):
    """Bind exactly the ordered private rows used for this scorecard."""
    h = hashlib.sha256(pack_sha.encode())
    rows = tokens = 0
    for sl in slices:
        b = bundles[sl]
        private = b["tier_ids"] == TIER_TO_ID["private_vault"]
        rows += int(private.sum())
        tokens += int(b["score_mask"][private].sum())
        for key in ("ids", "domain_ids", "valid_mask", "score_mask", "pos_buckets"):
            h.update(np.ascontiguousarray(b[key][private]).tobytes())
    return {
        "vault_commit_sha256": manifest.get("vault_commit_sha256"),
        "merkle_root": manifest.get("merkle_root"),
        "private_rows": rows, "private_tokens": tokens, "private_pack_salted_sha256": h.hexdigest(),
    }


def _checked_array(path, receipt):
    if not isinstance(receipt, dict) or not path.is_file():
        raise ValueError(f"Missing packed file or receipt: {path.name}")
    raw = path.read_bytes()
    if len(raw) != receipt.get("bytes") or _sha256_bytes(raw) != receipt.get("sha256"):
        raise ValueError(f"{path.name}: byte size or sha256 mismatch")
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    if list(arr.shape) != receipt.get("shape") or str(arr.dtype) != receipt.get("dtype"):
        raise ValueError(f"{path.name}: shape/dtype mismatch")
    return arr


def verify_packed_files(packed_dir, manifest, *, required=SLICES, public_export=False):
    """Load verified bytes, not a second copy of a potentially changed score dependency."""
    from quant.kl_eval.schema import check_sha64, validate_vault_commitment

    files = manifest.get("files")
    if not isinstance(files, dict) or not set(required).issubset(files):
        raise ValueError("Missing required packed slice receipts")
    prefixes = set(SLICES) | {"full_standard", "calib_trap"}
    if set(files) - prefixes or (set(SLICES).issubset(files) and "full_standard" not in files):
        raise ValueError("Invalid set of packed slices")
    if (manifest.get("totals", {}).get("calib_trap_rows") or "calib_trap" in manifest.get("slices", {})) and "calib_trap" not in files:
        raise ValueError("Missing calib_trap receipts")
    lut_path = packed_dir / "vocab_token_classes.npy"
    lut_rec = manifest.get("vocab_token_classes_file")
    lut = None
    if lut_rec is not None or lut_path.exists():
        lut = _checked_array(lut_path, lut_rec)
        if (lut_rec.get("name") != lut_path.name or lut.shape != (manifest.get("vocab_size"),)
                or lut.dtype not in (np.uint8, np.int8) or np.any((lut < 0) | (lut > 3))):
            raise ValueError("Invalid vocab_token_classes.npy")
    rows_path = packed_dir / "row_meta.json"
    if not rows_path.is_file():
        raise ValueError("Missing row_meta.json")
    # Earlier canonical packs can prove the public subset from tier_ids and
    # public_binding. Their unbound row labels are never used for export.
    legacy_export = public_export and "pack_content_sha256" not in manifest
    if not legacy_export or "row_meta_sha256" in manifest:
        if sha256_file(rows_path) != manifest.get("row_meta_sha256"):
            raise ValueError("row_meta.json sha256 mismatch")
    rows = json.loads(rows_path.read_text())
    bundles, public, private = {}, {}, {}
    core = {"ids", "score_mask", "valid_mask", "domain_ids", "tier_ids", "pos_buckets"}
    for sl in sorted(prefixes):
        found = {fp.name for fp in packed_dir.glob(f"{sl}_*.npy")}
        if sl not in files and not found:
            continue
        receipts = files.get(sl)
        if not isinstance(receipts, dict) or set(receipts) != found:
            raise ValueError(f"{sl}: missing or unbound packed array")
        b = {name[len(sl)+1:-4]: _checked_array(packed_dir / name, rec) for name, rec in receipts.items()}
        if not core.issubset(b) or b["ids"].ndim != 2:
            raise ValueError(f"{sl}: incomplete bundle")
        n, seq = b["ids"].shape
        vm, sm = b["valid_mask"], b["score_mask"]
        if (not all(np.issubdtype(b[k].dtype, np.integer) for k in ("ids", "domain_ids", "tier_ids", "pos_buckets"))
                or np.any(b["ids"] < 0) or np.any(b["ids"] >= manifest.get("vocab_size", 0))):
            raise ValueError(f"{sl}: invalid token IDs or metadata dtype")
        if (any(b[k].shape != (n, seq-1) for k in ("valid_mask", "score_mask", "pos_buckets"))
                or any(b[k].shape != (n,) for k in ("tier_ids", "domain_ids"))
                or vm.dtype != bool or sm.dtype != bool or np.any(sm & ~vm)
                or not np.isin(b["tier_ids"], list(TIER_TO_ID.values())).all()
                or not np.isin(b["domain_ids"], list(DOMAIN_TO_ID.values())).all()
                or (sl == "calib_trap" and np.any(b["tier_ids"] != TIER_TO_ID["calib_trap"]))):
            raise ValueError(f"{sl}: invalid packed masks, domains or tiers")
        if "fork_mask" in b:
            fm = b["fork_mask"]
            if fm.dtype != bool or fm.shape != sm.shape or np.any(fm & ~sm):
                raise ValueError(f"{sl}: invalid fork_mask")
        if manifest.get("pack_mode") == "multi_doc" or {"doc_ids", "doc_local_pos"} & b.keys():
            if not {"doc_ids", "doc_local_pos"}.issubset(b):
                raise ValueError(f"{sl}: missing document positions")
            validate_document_positions(b)
        else:
            if vm.shape[1] > 1 and bool(np.any(~vm[:, :-1] & vm[:, 1:])):
                raise ValueError(f"{sl}: non-prefix valid_mask in single-doc pack")
            expected_pb = make_pos_buckets(n, seq)
            if not np.array_equal(b["pos_buckets"], expected_pb):
                raise ValueError(f"{sl}: pos_buckets does not match canonical single-doc positions for seq_len={seq}")
        if sl != "full_standard":
            meta = rows.get(sl)
            if not isinstance(meta, list) or len(meta) != n:
                raise ValueError(f"{sl}: row_meta count mismatch")
            for i, row in enumerate(meta):
                if (row.get("row") != i or TIER_TO_ID.get(row.get("tier")) != b["tier_ids"][i]
                        or DOMAIN_TO_ID.get(row.get("domain")) != b["domain_ids"][i]
                        or row.get("scored_tokens") != int(sm[i].sum()) or row.get("valid_tokens") != int(vm[i].sum())):
                    raise ValueError(f"{sl}: row_meta mismatch at row {i}")
        bundles[sl] = b
        pub = _compute_public_binding_for_arrays(sl, b)
        if pub:
            public[sl] = pub
        if not legacy_export and np.any(b["tier_ids"] == TIER_TO_ID["private_vault"]):
            salt = manifest.get("private_pack_salt_hex")
            if not check_sha64(salt):
                raise ValueError("Missing private pack salt; repack to verify private roots")
            validate_vault_commitment(manifest)
            private[sl] = _compute_private_binding_for_arrays(sl, b, salt, manifest["vault_commitment"])
    if "full_standard" in bundles:
        fast, ext, full = (bundles.get(k, {}) for k in ("fast_core", "full_extension", "full_standard"))
        if fast.keys() != ext.keys() or full.keys() != fast.keys():
            raise ValueError("Inconsistent full_standard keys")
        for k in full:
            if not np.array_equal(full[k], np.concatenate((fast[k], ext[k]))):
                raise ValueError(f"full_standard_{k} != concat(fast_core, full_extension)")
    if public != manifest.get("public_binding", {}):
        raise ValueError("Packed public_binding mismatch")
    if not legacy_export:
        if private != manifest.get("private_binding", {}):
            raise ValueError("Packed private_binding mismatch")
        if manifest.get("pack_content_sha256") != pack_content_sha256(manifest):
            raise ValueError("pack_content_sha256 mismatch")
    return bundles, lut


def _normalize_messages_for_hf_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize tool_calls[].function.arguments JSON strings to dicts as required by HF Jinja chat templates."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        tcs = m.get("tool_calls")
        if not tcs:
            out.append(m)
            continue
        norm_tcs: list[dict[str, Any]] = []
        changed = False
        for tc in tcs:
            if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                fn = tc["function"]
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            tc = {**tc, "function": {**fn, "arguments": parsed}}
                            changed = True
                    except Exception:
                        pass
            norm_tcs.append(tc)
        out.append({**m, "tool_calls": norm_tcs} if changed else m)
    return out


def _attach_orphan_tool_responses_for_template(
    messages: list[dict[str, Any]],
    chat_template: str | None,
) -> list[dict[str, Any]]:
    """Preserve orphan `role=='tool'` turns for HF templates using `tool_responses` (e.g. Gemma 4).

    Gemma 4's Jinja template skips standalone `role == 'tool'` messages unless the preceding
    assistant message carries `tool_calls[]`, whereas it natively renders `tool_responses[]`
    on an assistant turn via `<|tool_response>...<tool_response|>`. No-op for templates that
    do not declare `tool_responses` (preserves bit-exact packs for Qwen/DeepSeek/GLM/Kimi).
    """
    tpl = str(chat_template or "")
    if "tool_responses" not in tpl:
        return messages
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "tool":
            if out and out[-1].get("role") == "assistant" and out[-1].get("tool_calls"):
                out.append(m)
            elif out and out[-1].get("role") == "assistant":
                prev = dict(out[-1])
                tr = list(prev.get("tool_responses") or [])
                tr.append({"name": str(m.get("name") or "tool"), "response": m.get("content", "")})
                prev["tool_responses"] = tr
                out[-1] = prev
            else:
                out.append({"role": "user", "content": str(m.get("content") or "")})
        else:
            out.append(m)
    return out


def _apply_chat(
    tok: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    add_gen: bool,
    *,
    fallback_counter: list[int] | None = None,
) -> list[int]:
    """Render chat messages safely across Qwen/DeepSeek/GLM/Llama/Gemma HF chat templates."""
    norm_msgs = _normalize_messages_for_hf_template(messages)
    norm_msgs = _attach_orphan_tool_responses_for_template(norm_msgs, getattr(tok, "chat_template", None))
    # Some templates ignore or choke on `tools=None` or custom `reasoning_content` keys; try native first.
    kw: dict[str, Any] = {"tokenize": True, "add_generation_prompt": add_gen, "return_dict": False}
    if tools:
        kw["tools"] = tools
    try:
        ids = tok.apply_chat_template(norm_msgs, **kw)
        if isinstance(ids, dict) and "input_ids" in ids:
            ids = ids["input_ids"]
        elif hasattr(ids, "input_ids"):
            ids = ids.input_ids
        return [int(x) for x in ids]
    except Exception:
        if fallback_counter is not None:
            fallback_counter[0] += 1
        # Fallback: fold reasoning_content into content and serialize tools into system turn.
        clean_msgs: list[dict[str, str]] = []
        if tools:
            clean_msgs.append({"role": "system", "content": "Available tools:\n" + json.dumps(tools, ensure_ascii=False)})
        for m in norm_msgs:
            role = m.get("role", "user")
            if role not in ("system", "user", "assistant"):
                role = "user"
            content = str(m.get("content") or "")
            if m.get("reasoning_content"):
                content = f"<think>\n{m['reasoning_content']}\n</think>\n{content}"
            if m.get("tool_calls"):
                compact_tcs = [
                    {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"].get("arguments", {}),
                    }
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict) and tc["function"].get("name")
                    else tc
                    for tc in m["tool_calls"]
                ]
                tc_str = "\n".join(
                    f"<tool_call>\n{json.dumps(item, ensure_ascii=False, sort_keys=True)}\n</tool_call>"
                    for item in compact_tcs
                )
                content = f"{content}\n{tc_str}" if content else tc_str
            if clean_msgs and clean_msgs[-1]["role"] == role:
                clean_msgs[-1]["content"] += "\n\n" + content
            else:
                clean_msgs.append({"role": role, "content": content})
        ids = tok.apply_chat_template(clean_msgs, tokenize=True, add_generation_prompt=add_gen, return_dict=False)
        if isinstance(ids, dict) and "input_ids" in ids:
            ids = ids["input_ids"]
        elif hasattr(ids, "input_ids"):
            ids = ids.input_ids
        return [int(x) for x in ids]


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _truncate_span_after_stop(full_ids: list[int], start: int, end: int, stop_ids: set[int]) -> int:
    """Truncate an assistant turn span immediately after its stop/EOS token so trailing template newlines are never scored."""
    hi = min(len(full_ids), end)
    if not stop_ids:
        return hi
    for j in range(max(1, start), hi):
        if full_ids[j] in stop_ids:
            return j + 1
    return hi


def _assistant_span(full, before, after, tok, message):
    """Require a rendered prompt boundary, never guess by searching for a short content prefix."""
    if before and full[:len(before)] == before and full[:len(after)] == after and len(after) > len(before):
        return len(before), len(after)
    # Some templates change the thinking marker when a turn becomes historical.
    # Accept only the complete answer immediately after that one marker.
    start = _common_prefix_len(full, before)
    if start > 0 and start == len(before) - 1 and start < len(full):
        markers = _resolve_special_marker_ids(tok, ("<think>", "</think>"))
        if before[start] in markers and full[start] in markers and message.get("content"):
            answer = tok.encode(str(message["content"]), add_special_tokens=False)
            if answer and full[start + 1:start + 1 + len(answer)] == answer:
                return start + 1, start + 1 + len(answer)
    raise ValueError("Chat template does not preserve the assistant prompt prefix")


def _render_chat_detailed(
    tok: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_seq: int,
    *,
    require_final_assistant_turn: bool = False,
    allow_turn_drop: bool = True,
    record_id: str | None = None,
    fallback_counter: list[int] | None = None,
) -> tuple[list[int], list[bool], list[bool], bool] | None:
    """Internal chat renderer returning `(token_ids, token_is_assistant, token_is_fork, dropped_any_turns)`."""
    orig_asst_count = sum(1 for m in messages if m.get("role") == "assistant")
    chosen_msgs = list(messages)
    full_ids: list[int] | None = None
    while len(chosen_msgs) >= 2:
        while chosen_msgs and chosen_msgs[-1].get("role") != "assistant":
            chosen_msgs.pop()
        if len(chosen_msgs) < 2 or not any(m.get("role") == "assistant" for m in chosen_msgs):
            if require_final_assistant_turn:
                raise ValueError(
                    f"BF16 continuation record {record_id or '<unknown>'} has no renderable final assistant turn"
                )
            return None
        ids = _apply_chat(tok, chosen_msgs, tools, add_gen=False, fallback_counter=fallback_counter)
        if len(ids) <= max_seq:
            full_ids = ids
            break
        if require_final_assistant_turn:
            raise ValueError(
                f"BF16 continuation record {record_id or '<unknown>'} rendered to {len(ids)} tokens, "
                f"exceeding max_seq={max_seq}; refusing to drop the final assistant continuation turn"
            )
        if not allow_turn_drop:
            return None
        chosen_msgs.pop()
    if not full_ids or len(full_ids) < 16:
        if require_final_assistant_turn:
            raise ValueError(
                f"BF16 continuation record {record_id or '<unknown>'} rendered to "
                f"{len(full_ids) if full_ids else 0} tokens (< 16)"
            )
        return None

    dropped_any = sum(1 for m in chosen_msgs if m.get("role") == "assistant") < orig_asst_count
    stop_ids = _get_stop_token_ids(tok)
    fork_trigger_ids = _resolve_special_marker_ids(
        tok, ("</think>", "<tool_call>", "<|call|>", "<function_call>")
    )

    tok_is_asst = [False] * len(full_ids)
    tok_is_fork = [False] * len(full_ids)
    final_asst_idx = len(chosen_msgs) - 1
    final_asst_masked = False
    for idx, m in enumerate(chosen_msgs):
        if m.get("role") != "assistant":
            continue
        pref_before = _apply_chat(tok, chosen_msgs[:idx], tools, add_gen=True, fallback_counter=fallback_counter)
        pref_after = _apply_chat(tok, chosen_msgs[: idx + 1], tools, add_gen=False, fallback_counter=fallback_counter)
        start, end = _assistant_span(full_ids, pref_before, pref_after, tok, m)
        # Post-stop fix: truncate immediately after the assistant turn's stop/EOS token so
        # trailing template whitespace (e.g. `\n` after `<|im_end|>`) is NEVER scored!
        end = _truncate_span_after_stop(full_ids, start, end, stop_ids)
        lo_j = max(1, start)
        hi_j = min(len(full_ids), end)
        for j in range(lo_j, hi_j):
            tok_is_asst[j] = True
            if idx == final_asst_idx:
                final_asst_masked = True
        # Mark high-leverage fork tokens: first 8 tokens of assistant turn + 8 tokens after </think> / <tool_call>.
        for j in range(lo_j, min(hi_j, lo_j + 8)):
            tok_is_fork[j] = True
        if fork_trigger_ids:
            for j in range(lo_j, hi_j):
                if full_ids[j] in fork_trigger_ids:
                    for k in range(j + 1, min(hi_j, j + 9)):
                        tok_is_fork[k] = True

    if not any(tok_is_asst) or (require_final_assistant_turn and not final_asst_masked):
        if require_final_assistant_turn:
            raise ValueError(
                f"BF16 continuation record {record_id or '<unknown>'} produced zero scored tokens for its final assistant turn"
            )
        return None
    # Post-stop invariant: never score the transition OUT of a stop token inside a chat turn.
    if stop_ids:
        for j in range(1, len(full_ids)):
            if tok_is_asst[j] and full_ids[j - 1] in stop_ids:
                tok_is_asst[j] = False
                tok_is_fork[j] = False
    return full_ids, tok_is_asst, tok_is_fork, dropped_any


def render_chat_with_assistant_mask(
    tok: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_seq: int,
    *,
    require_final_assistant_turn: bool = False,
    record_id: str | None = None,
) -> tuple[list[int], list[bool]] | None:
    """Render a chat record without cutting mid-turn, returning (token_ids, token_is_assistant).

    `token_is_assistant[j]` is True iff token `j` was written by an assistant turn (including its
    stop/end-of-turn token, strictly excluding any trailing template newline after stop/EOS).
    In next-token prediction, position `j-1` predicts token `j`, so `score_mask[j-1] = token_is_assistant[j]`.

    When `require_final_assistant_turn=True` (used for records marked
    `continuation_source="bf16_model_generated"`), overflowing `max_seq` fails closed with
    `ValueError` naming `record_id` instead of silently dropping the final assistant turn.
    """
    res = _render_chat_detailed(
        tok,
        messages,
        tools,
        max_seq,
        require_final_assistant_turn=require_final_assistant_turn,
        allow_turn_drop=not require_final_assistant_turn,
        record_id=record_id,
    )
    if res is None:
        return None
    full_ids, tok_is_asst, _tok_is_fork, _dropped = res
    return full_ids, tok_is_asst


def _trim_text_for_seq(tok: Any, text: str, max_seq: int) -> list[int]:
    """Encode text cleanly so it fits in <= max_seq tokens without mid-word/mid-line truncation."""
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= max_seq:
        return ids
    # Binary-search clean character prefix (ending on newline/paragraph/sentence) whose token count <= max_seq.
    lo, hi = 1, len(text)
    best_ids: list[int] = []
    # Initial guess based on chars/token ratio.
    est = int(len(text) * (max_seq / max(len(ids), 1)) * 0.95)
    for _ in range(10):
        cand_len = max(1, min(len(text), est))
        sub = text[:cand_len]
        for sep in ("\n\n", "\n", ". ", "。", " "):
            cut = sub.rfind(sep)
            if cut >= int(cand_len * 0.7):
                sub = sub[: cut + (len(sep) if sep in (". ", "。") else 0)].rstrip()
                break
        c_ids = tok.encode(sub, add_special_tokens=False)
        if len(c_ids) <= max_seq:
            best_ids = c_ids
            lo = cand_len + 1
            if len(c_ids) >= int(max_seq * 0.92):
                break
        else:
            hi = cand_len - 1
        if lo > hi:
            break
        est = (lo + hi) // 2
    if best_ids:
        return best_ids
    # Safety fallback if a single unspaced line exceeds max_seq.
    return ids[:max_seq]


def pack_standard_slice(
    records: list[dict[str, Any]],
    tok: Any,
    eos_id: int,
    seq_len: int,
    rows_per_domain_tier: int,
    *,
    pack_mode: str = "single_doc",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pack standard records into single-domain, single-tier rows of length `seq_len` with exact masks.

    `pack_mode="single_doc"` (v1.0 default, P0-1 fix) places strictly 1 document per row (right-padded
    with `eos_id`), eliminating cross-document attention/GDN/KDA/RoPE/PLE state bleed.
    `pack_mode="multi_doc"` packs multiple documents per row separated by masked `eos_id` boundaries,
    recording `doc_ids` and `doc_local_pos` so `pos_buckets` are computed strictly per-document.
    """
    if pack_mode not in VALID_PACK_MODES:
        raise ValueError(f"Unsupported pack_mode {pack_mode!r}; expected one of {VALID_PACK_MODES}")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["tier"], r["domain"]), []).append(r)

    all_ids: list[list[int]] = []
    all_vm: list[list[bool]] = []
    all_sm: list[list[bool]] = []
    all_fork: list[list[bool]] = []
    all_doc_ids: list[list[int]] = []
    all_doc_local_pos: list[list[int]] = []
    all_dom: list[int] = []
    all_tier: list[int] = []
    row_is_chat: list[bool] = []
    row_meta: list[dict[str, Any]] = []
    doc_token_lens: list[int] = []
    skipped_docs = 0
    dropped_turn_docs = 0
    overflow_skipped_docs = 0
    fallback_counter = [0]

    for tier in ALL_TIERS:
        for domain in DOMAINS:
            recs = grouped.get((tier, domain), [])
            if not recs:
                continue
            dom_id = DOMAIN_TO_ID[domain]
            tier_id = TIER_TO_ID[tier]

            # Encode each document into (ids, tok_score_flags, tok_fork_flags, doc_id, is_chat).
            encoded: list[tuple[list[int], list[bool], list[bool], str, bool]] = []
            for r in recs:
                if r["format"] == "chat":
                    is_bf16_cont = (r.get("procedural_meta") or {}).get("continuation_source") == "bf16_model_generated"
                    is_realmark = r["domain"] == "realmark_sessions"
                    res = _render_chat_detailed(
                        tok,
                        r["messages"],
                        r.get("tools"),
                        max_seq=seq_len,
                        require_final_assistant_turn=is_bf16_cont,
                        allow_turn_drop=False,
                        record_id=r["id"],
                        fallback_counter=fallback_counter,
                    )
                    if res is None:
                        skipped_docs += 1
                        if is_realmark:
                            overflow_skipped_docs += 1
                        continue
                    d_ids, d_flags, d_fork, dropped_any = res
                    if dropped_any:
                        dropped_turn_docs += 1
                    encoded.append((d_ids, d_flags, d_fork, r["id"], True))
                else:
                    d_ids = _trim_text_for_seq(tok, r["text"], max_seq=seq_len)
                    if len(d_ids) < 32:
                        skipped_docs += 1
                        continue
                    d_flags = [True] * len(d_ids)
                    d_fork = [False] * len(d_ids)
                    for j in range(1, min(len(d_ids), 9)):
                        d_fork[j] = True
                    encoded.append((d_ids, d_flags, d_fork, r["id"], False))

            cur_ids: list[int] = []
            cur_vm: list[bool] = []
            cur_sm: list[bool] = []
            cur_fork: list[bool] = []
            cur_dids: list[int] = []
            cur_lpos: list[int] = []
            cur_docs: list[str] = []
            cur_doc_lens: list[int] = []
            cur_has_chat = False
            rows_emitted = 0

            def flush_row() -> None:
                nonlocal cur_ids, cur_vm, cur_sm, cur_fork, cur_dids, cur_lpos, cur_docs, cur_doc_lens, cur_has_chat, rows_emitted
                if not cur_ids or rows_emitted >= rows_per_domain_tier:
                    cur_ids, cur_vm, cur_sm, cur_fork = [], [], [], []
                    cur_dids, cur_lpos, cur_docs, cur_doc_lens = [], [], [], []
                    cur_has_chat = False
                    return
                n_tok = len(cur_ids)
                pad_n = seq_len - n_tok
                row_i = cur_ids + [eos_id] * pad_n
                row_dids = cur_dids + [-1] * pad_n
                row_lpos = cur_lpos + [-1] * pad_n
                vm_full = cur_vm + [False] * (seq_len - 1 - len(cur_vm))
                sm_full = cur_sm + [False] * (seq_len - 1 - len(cur_sm))
                fork_full = cur_fork + [False] * (seq_len - 1 - len(cur_fork))
                all_ids.append(row_i)
                all_vm.append(vm_full)
                all_sm.append(sm_full)
                all_fork.append(fork_full)
                all_doc_ids.append(row_dids)
                all_doc_local_pos.append(row_lpos)
                all_dom.append(dom_id)
                all_tier.append(tier_id)
                row_is_chat.append(cur_has_chat)
                doc_token_lens.extend(cur_doc_lens)
                row_meta.append({
                    "row": len(all_ids) - 1,
                    "tier": tier,
                    "domain": domain,
                    "n_docs": len(cur_docs),
                    "doc_ids": cur_docs,
                    "valid_tokens": int(sum(vm_full)),
                    "scored_tokens": int(sum(sm_full)),
                    "fork_tokens": int(sum(fork_full)),
                    "filled_tokens": n_tok,
                })
                rows_emitted += 1
                cur_ids, cur_vm, cur_sm, cur_fork = [], [], [], []
                cur_dids, cur_lpos, cur_docs, cur_doc_lens = [], [], [], []
                cur_has_chat = False

            for d_ids, d_flags, d_fork, doc_id, is_chat in encoded:
                if rows_emitted >= rows_per_domain_tier:
                    break
                if pack_mode == "single_doc":
                    if cur_ids:
                        flush_row()
                        if rows_emitted >= rows_per_domain_tier:
                            break
                else:
                    sep_cost = 1 if cur_ids else 0
                    if cur_ids and len(cur_ids) + sep_cost + len(d_ids) > seq_len:
                        flush_row()
                        if rows_emitted >= rows_per_domain_tier:
                            break
                    if cur_ids:
                        cur_ids.append(eos_id)
                        cur_dids.append(-1)
                        cur_lpos.append(-1)
                        cur_vm.append(False)
                        cur_sm.append(False)
                        cur_fork.append(False)
                        cur_vm.append(False)
                        cur_sm.append(False)
                        cur_fork.append(False)
                local_doc_idx = len(cur_docs)
                cur_ids.extend(d_ids)
                cur_dids.extend([local_doc_idx] * len(d_ids))
                cur_lpos.extend(range(len(d_ids)))
                for j in range(1, len(d_ids)):
                    cur_vm.append(True)
                    sc = bool(d_flags[j])
                    cur_sm.append(sc)
                    cur_fork.append(bool(sc and d_fork[j]))
                cur_docs.append(doc_id)
                cur_doc_lens.append(len(d_ids))
                cur_has_chat = cur_has_chat or is_chat
                if pack_mode == "single_doc":
                    flush_row()

            flush_row()

    n_rows = len(all_ids)
    ids_arr = np.asarray(all_ids, dtype=np.int32) if n_rows else np.zeros((0, seq_len), dtype=np.int32)
    vm_arr = np.asarray(all_vm, dtype=np.bool_) if n_rows else np.zeros((0, seq_len - 1), dtype=np.bool_)
    sm_arr = np.asarray(all_sm, dtype=np.bool_) if n_rows else np.zeros((0, seq_len - 1), dtype=np.bool_)
    fork_arr = np.asarray(all_fork, dtype=np.bool_) if n_rows else np.zeros((0, seq_len - 1), dtype=np.bool_)
    doc_ids_arr = np.asarray(all_doc_ids, dtype=np.int16) if n_rows else np.zeros((0, seq_len), dtype=np.int16)
    doc_lpos_arr = np.asarray(all_doc_local_pos, dtype=np.int32) if n_rows else np.zeros((0, seq_len), dtype=np.int32)
    dom_arr = np.asarray(all_dom, dtype=np.int16)
    tier_arr = np.asarray(all_tier, dtype=np.int8)
    pos_arr = make_pos_buckets_from_local_pos(doc_lpos_arr)

    # Invariants: score_mask <= valid_mask, fork_mask <= score_mask, no post-stop chat scoring, doc_token_lens parity.
    assert not bool(np.any(sm_arr & ~vm_arr)), "score_mask contains positions where valid_mask is False"
    assert not bool(np.any(fork_arr & ~sm_arr)), "fork_mask contains positions where score_mask is False"
    stop_ids = _get_stop_token_ids(tok)
    if n_rows and stop_ids and any(row_is_chat):
        chat_mask = np.asarray(row_is_chat, dtype=np.bool_)
        prev_is_stop = np.isin(ids_arr[chat_mask, :-1], list(stop_ids))
        assert not bool(np.any(sm_arr[chat_mask] & prev_is_stop)), (
            "score_mask scored a post-stop token immediately following a chat EOS/stop token"
        )
    packed_doc_count = sum(len(m["doc_ids"]) for m in row_meta)
    assert len(doc_token_lens) == packed_doc_count, (
        f"doc_token_lens ({len(doc_token_lens)}) != row_meta doc count ({packed_doc_count})"
    )

    stats = _summarize_packed(ids_arr, vm_arr, sm_arr, dom_arr, tier_arr, doc_token_lens, skipped_docs, row_meta)
    stats["source_docs"] = len(records)
    stats["pack_mode"] = pack_mode
    stats["dropped_turn_docs"] = int(dropped_turn_docs)
    stats["overflow_skipped_docs"] = int(overflow_skipped_docs)
    stats["chat_template_fallbacks"] = int(fallback_counter[0])
    stats["fork_tokens"] = int(fork_arr.sum())
    return {
        "ids": ids_arr,
        "valid_mask": vm_arr,
        "score_mask": sm_arr,
        "fork_mask": fork_arr,
        "doc_ids": doc_ids_arr,
        "doc_local_pos": doc_lpos_arr,
        "domain_ids": dom_arr,
        "tier_ids": tier_arr,
        "pos_buckets": pos_arr,
    }, stats


def _mark_probe_lags(
    exact_ids: list[int],
    sm_row: list[bool],
    tok: Any,
    probe_spans: list[dict[str, Any]] | None,
) -> list[int]:
    """Build int8 [S-1] probe lag mask (`1..4` for 1K/4K/16K/28K lags, `0` elsewhere) for Layer 2 X-Ray."""
    lag_row = [0] * (len(exact_ids) - 1)
    if not probe_spans:
        return lag_row
    for span in probe_spans:
        if not isinstance(span, dict):
            continue
        target = str(span.get("target") or "")
        lag_bucket = int(span.get("lag_bucket", 0))
        if not target or not (1 <= lag_bucket <= 4):
            continue
        candidates = [
            tok.encode(target, add_special_tokens=False),
            tok.encode(" " + target, add_special_tokens=False),
            tok.encode("\n" + target, add_special_tokens=False),
        ]
        matched = False
        for sub_ids in candidates:
            if not sub_ids:
                continue
            nlen = len(sub_ids)
            # Search only inside scored assistant positions (from the end backward so final answer hits first).
            for pos in range(len(exact_ids) - nlen, 0, -1):
                if exact_ids[pos : pos + nlen] == sub_ids and sm_row[pos - 1]:
                    for k in range(pos, min(len(exact_ids), pos + nlen)):
                        if sm_row[k - 1]:
                            lag_row[k - 1] = lag_bucket
                    matched = True
                    break
            if matched:
                break
    return lag_row


def pack_long_32k_slice(
    records: list[dict[str, Any]],
    tok: Any,
    long_seq: int = 32768,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pack genuine single-document or multi-turn session >= 32K-token rows (supports both text and chat)."""
    all_ids: list[list[int]] = []
    all_vm: list[list[bool]] = []
    all_sm: list[list[bool]] = []
    all_fork: list[list[bool]] = []
    all_probe_lag: list[list[int]] = []
    all_doc_ids: list[list[int]] = []
    all_doc_local_pos: list[list[int]] = []
    all_dom: list[int] = []
    all_tier: list[int] = []
    row_is_chat: list[bool] = []
    row_meta: list[dict[str, Any]] = []
    raw_lens: list[int] = []
    fallback_counter = [0]
    stop_ids = _get_stop_token_ids(tok)
    fork_trigger_ids = _resolve_special_marker_ids(
        tok, ("</think>", "<tool_call>", "<|call|>", "<function_call>")
    )
    eos_id = getattr(tok, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(tok, "pad_token_id", 0) or 0
    eos_id = int(eos_id)

    for r in records:
        pmeta = r.get("procedural_meta") if isinstance(r.get("procedural_meta"), dict) else None
        has_probe_spans = bool(pmeta and pmeta.get("probe_spans"))
        if r.get("format") == "chat":
            msgs = r["messages"]
            tools = r.get("tools")
            full_ids = _apply_chat(tok, msgs, tools, add_gen=False, fallback_counter=fallback_counter)
            raw_lens.append(len(full_ids))
            # Procedural X-Ray records fit strictly <= long_seq (right-padded) so the final answer is never truncated.
            if len(full_ids) < long_seq and not has_probe_spans:
                raise ValueError(
                    f"Long-context chat record {r['id']} tokenized to only {len(full_ids)} tokens (< {long_seq})!"
                )
            if len(full_ids) > long_seq and has_probe_spans and long_seq >= 16384:
                raise ValueError(
                    f"Procedural X-Ray record {r['id']} tokenized to {len(full_ids)} tokens (> {long_seq}), truncating probe answer!"
                )
            filled = min(len(full_ids), long_seq)
            exact = [int(x) for x in full_ids[:filled]]
            pad_n = long_seq - filled
            if pad_n > 0:
                exact = exact + [eos_id] * pad_n

            tok_is_asst = [False] * long_seq
            tok_is_fork = [False] * long_seq
            for idx, m in enumerate(msgs):
                if m.get("role") != "assistant":
                    continue
                pref_before = _apply_chat(tok, msgs[:idx], tools, add_gen=True, fallback_counter=fallback_counter)
                pref_after = _apply_chat(tok, msgs[: idx + 1], tools, add_gen=False, fallback_counter=fallback_counter)
                start, end = _assistant_span(full_ids, pref_before, pref_after, tok, m)
                if start >= filled:
                    break
                end = min(filled, end)
                end = _truncate_span_after_stop(exact[:filled], start, end, stop_ids)
                lo_j = max(1, start)
                hi_j = min(filled, end)
                for j in range(lo_j, hi_j):
                    tok_is_asst[j] = True
                for j in range(lo_j, min(hi_j, lo_j + 8)):
                    tok_is_fork[j] = True
                if fork_trigger_ids:
                    for j in range(lo_j, hi_j):
                        if exact[j] in fork_trigger_ids:
                            for k in range(j + 1, min(hi_j, j + 9)):
                                tok_is_fork[k] = True
            if stop_ids:
                for j in range(1, filled):
                    if tok_is_asst[j] and exact[j - 1] in stop_ids:
                        tok_is_asst[j] = False
                        tok_is_fork[j] = False
            vm_row = [j < filled for j in range(1, long_seq)]
            sm_row = [bool(tok_is_asst[j] and j < filled) for j in range(1, long_seq)]
            fork_row = [bool(tok_is_fork[j] and sm_row[j - 1]) for j in range(1, long_seq)]
            if not any(sm_row):
                raise ValueError(f"Long-context chat record {r['id']} yielded 0 scored assistant tokens!")
            doc_ids_row = [0] * filled + [-1] * pad_n
            doc_lpos_row = list(range(filled)) + [-1] * pad_n
            probe_lag_row = _mark_probe_lags(exact, sm_row, tok, pmeta.get("probe_spans") if pmeta else None)
            row_is_chat.append(True)
        else:
            ids = tok.encode(r["text"], add_special_tokens=False)
            raw_lens.append(len(ids))
            if len(ids) < long_seq:
                raise ValueError(
                    f"Long-context record {r['id']} tokenized to only {len(ids)} tokens (< {long_seq})!"
                )
            filled = long_seq
            exact = [int(x) for x in ids[:long_seq]]
            vm_row = [True] * (long_seq - 1)
            sm_row = [True] * (long_seq - 1)
            fork_row = [j < 8 for j in range(long_seq - 1)]
            doc_ids_row = [0] * long_seq
            doc_lpos_row = list(range(long_seq))
            probe_lag_row = [0] * (long_seq - 1)
            row_is_chat.append(False)

        all_ids.append(exact)
        all_vm.append(vm_row)
        all_sm.append(sm_row)
        all_fork.append(fork_row)
        all_probe_lag.append(probe_lag_row)
        all_doc_ids.append(doc_ids_row)
        all_doc_local_pos.append(doc_lpos_row)
        all_dom.append(DOMAIN_TO_ID[r["domain"]])
        all_tier.append(TIER_TO_ID[r["tier"]])
        row_meta.append({
            "row": len(all_ids) - 1,
            "tier": r["tier"],
            "domain": r["domain"],
            "format": r.get("format", "text"),
            "doc_ids": [r["id"]],
            "raw_tokens": raw_lens[-1],
            "valid_tokens": int(sum(vm_row)),
            "scored_tokens": int(sum(sm_row)),
            "fork_tokens": int(sum(fork_row)),
            "probe_tokens": int(sum(1 for x in probe_lag_row if x > 0)),
            "filled_tokens": filled,
        })

    n_rows = len(all_ids)
    ids_arr = np.asarray(all_ids, dtype=np.int32) if n_rows else np.zeros((0, long_seq), dtype=np.int32)
    vm_arr = np.asarray(all_vm, dtype=np.bool_) if n_rows else np.zeros((0, long_seq - 1), dtype=np.bool_)
    sm_arr = np.asarray(all_sm, dtype=np.bool_) if n_rows else np.zeros((0, long_seq - 1), dtype=np.bool_)
    fork_arr = np.asarray(all_fork, dtype=np.bool_) if n_rows else np.zeros((0, long_seq - 1), dtype=np.bool_)
    probe_lag_arr = np.asarray(all_probe_lag, dtype=np.int8) if n_rows else np.zeros((0, long_seq - 1), dtype=np.int8)
    doc_ids_arr = np.asarray(all_doc_ids, dtype=np.int16) if n_rows else np.zeros((0, long_seq), dtype=np.int16)
    doc_lpos_arr = np.asarray(all_doc_local_pos, dtype=np.int32) if n_rows else np.zeros((0, long_seq), dtype=np.int32)
    dom_arr = np.asarray(all_dom, dtype=np.int16)
    tier_arr = np.asarray(all_tier, dtype=np.int8)
    pos_arr = make_pos_buckets_from_local_pos(doc_lpos_arr)

    assert not bool(np.any(sm_arr & ~vm_arr)), "long_32k: score_mask contains positions where valid_mask is False"
    assert not bool(np.any(fork_arr & ~sm_arr)), "long_32k: fork_mask contains positions where score_mask is False"
    if n_rows and stop_ids and any(row_is_chat):
        chat_mask = np.asarray(row_is_chat, dtype=np.bool_)
        prev_is_stop = np.isin(ids_arr[chat_mask, :-1], list(stop_ids))
        assert not bool(np.any(sm_arr[chat_mask] & prev_is_stop)), (
            "long_32k: score_mask scored a post-stop token immediately following a chat EOS/stop token"
        )

    stats = _summarize_packed(ids_arr, vm_arr, sm_arr, dom_arr, tier_arr, raw_lens, 0, row_meta)
    stats["chat_template_fallbacks"] = int(fallback_counter[0])
    stats["fork_tokens"] = int(fork_arr.sum())
    stats["source_docs"] = len(records)
    stats["probe_tokens"] = int(np.sum(probe_lag_arr > 0))
    return {
        "ids": ids_arr,
        "valid_mask": vm_arr,
        "score_mask": sm_arr,
        "fork_mask": fork_arr,
        "probe_lag": probe_lag_arr,
        "doc_ids": doc_ids_arr,
        "doc_local_pos": doc_lpos_arr,
        "domain_ids": dom_arr,
        "tier_ids": tier_arr,
        "pos_buckets": pos_arr,
    }, stats


def _summarize_packed(
    ids: np.ndarray,
    vm: np.ndarray,
    sm: np.ndarray,
    dom: np.ndarray,
    tier: np.ndarray,
    doc_lens: list[int],
    skipped_docs: int,
    row_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    by_domain: dict[str, Any] = {}
    for did, dname in ID_TO_DOMAIN.items():
        mask = dom == did
        if not bool(mask.any()):
            continue
        by_domain[dname] = {
            "rows": int(mask.sum()),
            "total_slots": int(mask.sum() * ids.shape[1]),
            "valid_tokens": int(vm[mask].sum()),
            "scored_tokens": int(sm[mask].sum()),
            "is_canary": dname in CANARY_DOMAINS,
        }
    by_tier: dict[str, Any] = {}
    for tname, tid in TIER_TO_ID.items():
        mask = tier == tid
        if not bool(mask.any()):
            continue
        by_tier[tname] = {
            "rows": int(mask.sum()),
            "total_slots": int(mask.sum() * ids.shape[1]),
            "valid_tokens": int(vm[mask].sum()),
            "scored_tokens": int(sm[mask].sum()),
        }
    len_stats = {}
    if doc_lens:
        q = np.quantile(doc_lens, [0.0, 0.25, 0.5, 0.75, 0.95, 1.0])
        len_stats = {
            "docs_packed": len(doc_lens),
            "min": int(q[0]),
            "p25": int(q[1]),
            "p50": int(q[2]),
            "p75": int(q[3]),
            "p95": int(q[4]),
            "max": int(q[5]),
        }
    return {
        "shape": list(ids.shape),
        "total_tokens": int(ids.size),
        "valid_tokens": int(vm.sum()),
        "scored_tokens": int(sm.sum()),
        "packing_density_pct": round(100.0 * float(vm.sum()) / max(1, int(vm.size)), 2),
        "skipped_docs": skipped_docs,
        "by_domain": by_domain,
        "by_tier": by_tier,
        "doc_token_length_dist": len_stats,
        "row_meta": row_meta,
    }


def macro_kl_summary(
    kl_per_pos: np.ndarray,
    score_mask: np.ndarray,
    domain_ids: np.ndarray,
    tier_ids: np.ndarray | None = None,
    pos_buckets: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute unweighted macro-averaged KL across domains (plus core/canary, tier, and position buckets)."""
    if not np.all(np.isfinite(kl_per_pos[score_mask]) & (kl_per_pos[score_mask] >= 0)):
        raise ValueError("Invalid scored KL")
    original_mask = score_mask
    if tier_ids is not None:
        score_mask = score_mask & (tier_ids != TIER_TO_ID["calib_trap"])[:, None]
    by_domain: dict[str, float] = {}
    for did, dname in ID_TO_DOMAIN.items():
        rmask = domain_ids == did
        if not bool(rmask.any()):
            continue
        sm = score_mask[rmask]
        if not bool(sm.any()):
            continue
        by_domain[dname] = float(kl_per_pos[rmask][sm].mean())

    macro_all = float(np.mean(list(by_domain.values()))) if by_domain else float("nan")
    core_vals = [v for k, v in by_domain.items() if k not in CANARY_DOMAINS]
    canary_vals = [v for k, v in by_domain.items() if k in CANARY_DOMAINS]
    micro_all = float(kl_per_pos[score_mask].mean()) if bool(score_mask.any()) else float("nan")

    out: dict[str, Any] = {
        "macro_kl_all_domains": macro_all,
        "macro_kl_core_domains": float(np.mean(core_vals)) if core_vals else float("nan"),
        "macro_kl_canary_domains": float(np.mean(canary_vals)) if canary_vals else float("nan"),
        "micro_kl_all_tokens": micro_all,
        "by_domain": by_domain,
    }
    if tier_ids is not None:
        by_tier: dict[str, float] = {}
        for tname, tid in TIER_TO_ID.items():
            rmask = tier_ids == tid
            if bool(rmask.any()) and bool(original_mask[rmask].any()):
                by_tier[tname] = float(kl_per_pos[rmask][original_mask[rmask]].mean())
        out["by_tier"] = by_tier
    if pos_buckets is not None:
        by_pos: dict[str, float] = {}
        for bid, bname in enumerate(POS_BUCKET_NAMES):
            m = score_mask & (pos_buckets == bid)
            if bool(m.any()):
                by_pos[bname] = float(kl_per_pos[m].mean())
        out["by_pos_bucket"] = by_pos
    return out


def _save_bundle(out_dir: Path, prefix: str, arrays: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    receipts: dict[str, dict[str, Any]] = {}
    for key, arr in arrays.items():
        fp = out_dir / f"{prefix}_{key}.npy"
        np.save(fp, arr)
        receipts[fp.name] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }
    return receipts


def load_and_validate_corpus(corpus_dir: Path, tiers: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Load and fail-closed validate a real-text or QuantMark Procedural corpus across all slices.

    - Procedural suites (`<corpus_dir>/public/manifest.json`) are validated via `load_procedural_suite()`
      (manifest SHA-256/bytes/docs/chars/counts, `validate_procedural_record()`, single seed, unique IDs).
    - Real-text corpora are validated via `validate_record(rec, allow_procedural=False)` with strict
      tier/slice parity and unique record IDs (rejecting smuggled procedural records or mixed suites).
    """
    has_proc_manifest = (corpus_dir / "public" / "manifest.json").exists()
    has_real_manifest = any((corpus_dir / t / "corpus_manifest.json").exists() for t in tiers)

    if has_proc_manifest and has_real_manifest:
        raise ValueError(
            f"Mixed corpus directory {corpus_dir}: contains both corpus_manifest.json and procedural manifest.json"
        )

    if has_proc_manifest:
        if tiers != ["public"]:
            raise ValueError("QuantMark Procedural suites contain only the 'public' tier; pass --tier public")
        from quant.kl_eval.procedural import load_procedural_suite

        _seed, slices = load_procedural_suite(corpus_dir)
        return slices

    slices_out: dict[str, list[dict[str, Any]]] = {sl: [] for sl in SLICES}
    seen_ids: set[str] = set()
    from quant.kl_eval.decontam import check_internal_disjointness
    from quant.kl_eval.private_vault import compute_salted_merkle_commitment
    from quant.kl_eval.schema import check_sha64

    groups = {}
    for tier in tiers:
        manifest_path = corpus_dir / tier / ("vault_manifest.json" if tier == "private_vault" else "corpus_manifest.json")
        if not manifest_path.is_file():
            raise ValueError(f"Missing corpus manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("corpus_version") != CORPUS_VERSION:
            raise ValueError(f"Invalid corpus manifest: {manifest_path}")
        allow_user_private = tier == "private_vault" and manifest.get("vault_kind") == "user_private_vault"
        if not allow_user_private and manifest.get("tier") != tier:
            raise ValueError(f"Invalid tier in {manifest_path}")
        vault_shas = []
        for sl in SLICES:
            fp = corpus_dir / tier / f"{sl}.jsonl"
            if not fp.exists():
                raise FileNotFoundError(f"Missing corpus file: {fp}")
            raw_bytes = fp.read_bytes()
            fmeta = (manifest.get("files") or {}).get(fp.name)
            if not isinstance(fmeta, dict):
                raise ValueError(f"{manifest_path}: missing files entry for {fp.name}")
            if hashlib.sha256(raw_bytes).hexdigest() != fmeta.get("sha256"):
                raise ValueError(f"{fp}: sha256 mismatch vs {manifest_path.name}")
            if len(raw_bytes) != fmeta.get("bytes"):
                raise ValueError(f"{fp}: byte length mismatch vs {manifest_path.name}")
            group = groups[f"{tier}:{sl}"] = []
            slice_recs = 0
            slice_chars = 0
            for ln, line in enumerate(raw_bytes.decode("utf-8").split("\n"), 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rid = rec.get("id")
                if not isinstance(rid, str) or not rid:
                    raise ValueError(f"{fp}:{ln}: missing or invalid record id")
                if rid in seen_ids:
                    raise ValueError(f"{fp}:{ln}: duplicate record id {rid!r}")
                seen_ids.add(rid)
                if rec.get("source_dataset") == PROCEDURAL_SOURCE_DATASET or "procedural_seed" in rec:
                    raise ValueError(
                        f"{fp}:{ln}: procedural record {rid!r} found without a valid procedural manifest.json"
                    )
                errs = validate_record(rec, allow_procedural=False, allow_user_private=allow_user_private)
                if errs:
                    raise ValueError(f"{fp}:{ln}: invalid record {rid!r}: {errs}")
                if rec.get("tier") != tier:
                    raise ValueError(f"{fp}:{ln}: tier mismatch {rec.get('tier')!r} != {tier!r}")
                if rec.get("slice") != sl:
                    raise ValueError(f"{fp}:{ln}: slice mismatch {rec.get('slice')!r} != {sl!r}")
                slices_out[sl].append(rec)
                slice_recs += 1
                slice_chars += int(rec.get("char_len", 0))

                group.append(rec)
                if tier == "private_vault":
                    vault_shas.append(rec["sha256"])
            if slice_recs != fmeta.get("docs") or slice_chars != fmeta.get("chars"):
                raise ValueError(f"{fp}: doc/char count mismatch vs {manifest_path.name}")
        if tier == "private_vault":
            commitment = json.loads((manifest_path.parent / "private_vault_commitment.json").read_text())
            salt = manifest.get("private_salt_hex")
            if not check_sha64(salt):
                raise ValueError("Missing private vault salt: rebuild the vault to verify its Merkle root")
            expected = compute_salted_merkle_commitment(vault_shas, salt_hex=salt)
            key = "commitment_sha256" if allow_user_private else "vault_commit_sha256"
            if (not isinstance(commitment, dict) or any(commitment.get(k) != v for k, v in expected.items())
                    or manifest.get(key) != expected["commitment_sha256"]
                    or manifest.get("merkle_root") != expected["merkle_root"]):
                raise ValueError("Private vault commitment mismatch")
    if not check_internal_disjointness(groups, strip_fixed_templates=True)["passed"]:
        raise ValueError("Real corpus slices and tiers must be disjoint")
    return slices_out


def load_records(corpus_dir: Path, tiers: list[str], slice_name: str) -> list[dict[str, Any]]:
    if slice_name not in SLICES:
        raise ValueError(f"Unknown slice {slice_name!r}; expected one of {SLICES}")
    return load_and_validate_corpus(corpus_dir, tiers)[slice_name]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="Built raw corpus directory (e.g. corpus_v1)")
    ap.add_argument("--model", required=True, help="HF tokenizer directory")
    ap.add_argument("--teacher-repo", help="Full-release teacher repository")
    ap.add_argument("--teacher-revision", help="Full-release teacher commit SHA")
    ap.add_argument("--teacher-dtype", help="Full-release teacher precision")
    ap.add_argument("--model-label", default=None, help="Human-readable label for manifest")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for packed .npy + manifest")
    ap.add_argument("--tier", choices=("public", "private_vault", "all"), default="all")
    ap.add_argument("--seq", type=int, default=2048, help="Sequence length for standard slices (default 2048)")
    ap.add_argument("--long-seq", type=int, default=32768, help="Sequence length for long_32k slice (default 32768)")
    ap.add_argument("--fast-rows-per-dom-tier", type=int, default=DEFAULT_FAST_ROWS_PER_DOMAIN_TIER)
    ap.add_argument("--full-ext-rows-per-dom-tier", type=int, default=DEFAULT_FULL_EXT_ROWS_PER_DOMAIN_TIER)
    ap.add_argument("--pack-mode", choices=VALID_PACK_MODES, default="single_doc", help="single_doc (P0-1 isolated, default) or multi_doc")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    tiers = ["public", "private_vault"] if args.tier == "all" else [args.tier]
    try:
        validated_slices = load_and_validate_corpus(args.corpus, tiers)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    # Optional diagnostic calibration-trap tier (quarantined from all ranked slices).
    calib_trap_recs: list[dict[str, Any]] = []
    ct_fp = args.corpus / "calib_trap" / "fast_core.jsonl"
    if not ct_fp.exists():
        ct_fp = args.corpus / "calib_trap" / "calib_trap.jsonl"
    if ct_fp.exists():
        for ln, line in enumerate(ct_fp.read_text(encoding="utf-8").split("\n"), 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            errs = validate_record(rec, allow_procedural=False, allow_user_private=True)
            if errs:
                raise SystemExit(f"ERROR: {ct_fp}:{ln}: invalid calib_trap record: {errs}")
            calib_trap_recs.append(rec)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    if eos_id is None:
        raise SystemExit("Tokenizer has neither eos_token_id nor pad_token_id")
    vocab_size = len(tok)

    args.out.mkdir(parents=True, exist_ok=True)

    fast_recs = validated_slices["fast_core"]
    ext_recs = validated_slices["full_extension"]
    long_recs = validated_slices["long_32k"]

    fast_arrs, fast_stats = pack_standard_slice(
        fast_recs, tok, int(eos_id), args.seq, args.fast_rows_per_dom_tier, pack_mode=args.pack_mode
    )
    ext_arrs, ext_stats = pack_standard_slice(
        ext_recs, tok, int(eos_id), args.seq, args.full_ext_rows_per_dom_tier, pack_mode=args.pack_mode
    )
    long_arrs, long_stats = pack_long_32k_slice(long_recs, tok, long_seq=args.long_seq)

    # Full standard suite = fast_core concatenated with full_extension (disjoint rows).
    full_std_arrs = {
        k: np.concatenate([fast_arrs[k], ext_arrs[k]], axis=0)
        for k in fast_arrs
    }

    calib_trap_arrs: dict[str, np.ndarray] | None = None
    calib_trap_stats: dict[str, Any] | None = None
    if calib_trap_recs:
        calib_trap_arrs, calib_trap_stats = pack_standard_slice(
            calib_trap_recs, tok, int(eos_id), args.seq, max(16, len(calib_trap_recs)), pack_mode="single_doc"
        )

    # Verify strict token ID bounds across all packed arrays.
    check_bundles: list[tuple[str, dict[str, np.ndarray]]] = [
        ("fast_core", fast_arrs),
        ("full_standard", full_std_arrs),
        ("long_32k", long_arrs),
    ]
    if calib_trap_arrs is not None:
        check_bundles.append(("calib_trap", calib_trap_arrs))
    for name, arrs in check_bundles:
        ids = arrs["ids"]
        if ids.size:
            mn, mx = int(ids.min()), int(ids.max())
            if mn < 0 or mx >= vocab_size:
                raise SystemExit(f"{name}: token ID out of vocab bounds [{mn}, {mx}] vs {vocab_size}")

    # Emit vocab_token_classes.npy (0=lexical_other, 1=control_protocol, 2=digits, 3=struct_syntax).
    vocab_classes, control_token_ids = build_vocab_token_classes(tok, vocab_size=vocab_size)
    vcls_fp = args.out / "vocab_token_classes.npy"
    np.save(vcls_fp, vocab_classes)

    receipts: dict[str, Any] = {
        "fast_core": _save_bundle(args.out, "fast_core", fast_arrs),
        "full_extension": _save_bundle(args.out, "full_extension", ext_arrs),
        "full_standard": _save_bundle(args.out, "full_standard", full_std_arrs),
        "long_32k": _save_bundle(args.out, "long_32k", long_arrs),
    }
    if calib_trap_arrs is not None:
        receipts["calib_trap"] = _save_bundle(args.out, "calib_trap", calib_trap_arrs)

    total_release_tokens = int(full_std_arrs["ids"].size + long_arrs["ids"].size)
    total_release_valid = int(full_std_arrs["valid_mask"].sum() + long_arrs["valid_mask"].sum())
    total_release_scored = int(full_std_arrs["score_mask"].sum() + long_arrs["score_mask"].sum())

    # Compact per-slice summaries (keep row_meta in separate file to keep manifest concise).
    row_meta_bundle: dict[str, Any] = {
        "fast_core": fast_stats.pop("row_meta"),
        "full_extension": ext_stats.pop("row_meta"),
        "long_32k": long_stats.pop("row_meta"),
    }
    if calib_trap_stats is not None:
        row_meta_bundle["calib_trap"] = calib_trap_stats.pop("row_meta")
    (args.out / "row_meta.json").write_text(json.dumps(row_meta_bundle, indent=2) + "\n", encoding="utf-8")

    model_dir = Path(args.model)
    tok_json = model_dir / "tokenizer.json"
    tok_fp_sha = compute_tokenizer_fingerprint(model_dir, tok, vocab_size=vocab_size, eos_id=int(eos_id))

    # Split-root cryptographic bindings (public vs private_vault).
    vault_commit: dict[str, Any] | None = None
    vc_fp = args.corpus / "private_vault" / "private_vault_commitment.json"
    if "private_vault" in tiers:
        vault_commit = json.loads(vc_fp.read_text(encoding="utf-8"))
    salt_hex = secrets.token_hex(32)
    public_binding: dict[str, Any] = {}
    private_binding: dict[str, Any] = {}
    for sname, sarrs in (
        ("fast_core", fast_arrs),
        ("full_extension", ext_arrs),
        ("full_standard", full_std_arrs),
        ("long_32k", long_arrs),
    ):
        pb = _compute_public_binding_for_arrays(sname, sarrs)
        if pb is not None:
            public_binding[sname] = pb
        prb = _compute_private_binding_for_arrays(sname, sarrs, salt_hex, vault_commitment=vault_commit)
        if prb is not None:
            private_binding[sname] = prb

    slices_manifest: dict[str, Any] = {
        "fast_core": fast_stats,
        "full_extension": ext_stats,
        "long_32k": long_stats,
    }
    if calib_trap_stats is not None:
        slices_manifest["calib_trap"] = calib_trap_stats

    manifest = {
        "suite": SUITE_NAME,
        "corpus_version": CORPUS_VERSION,
        "model_label": args.model_label or model_dir.name,
        "tokenizer_name": model_dir.name,
        "tokenizer_fingerprint_sha256": tok_fp_sha,
        "tokenizer_json_sha256": sha256_file(tok_json) if tok_json.exists() else None,
        "vocab_size": vocab_size,
        "eos_token_id": int(eos_id),
        "pack_mode": args.pack_mode,
        "tiers": tiers,
        "seq_standard": args.seq,
        "seq_long": args.long_seq,
        "domain_id_map": DOMAIN_TO_ID,
        "tier_id_map": TIER_TO_ID,
        "pos_bucket_edges": list(POS_BUCKET_EDGES),
        "pos_bucket_names": list(POS_BUCKET_NAMES),
        "vocab_token_classes_file": {
            "name": vcls_fp.name,
            "shape": list(vocab_classes.shape),
            "dtype": str(vocab_classes.dtype),
            "bytes": vcls_fp.stat().st_size,
            "sha256": sha256_file(vcls_fp),
        },
        "control_token_ids": control_token_ids,
        "public_binding": public_binding,
        "private_binding": private_binding,
        "row_meta_sha256": sha256_file(args.out / "row_meta.json"),
        "private_pack_salt_hex": salt_hex if private_binding else None,
        "vault_commitment": ({k: vault_commit[k] for k in
                              ("commitment_sha256", "merkle_root", "leaf_count", "salt_sha256")}
                             if vault_commit else None),
        "vault_commit_sha256": vault_commit.get("commitment_sha256") if isinstance(vault_commit, dict) else None,
        "merkle_root": vault_commit.get("merkle_root") if isinstance(vault_commit, dict) else None,
        "totals": {
            "fast_core_tokens": int(fast_arrs["ids"].size),
            "fast_core_valid_tokens": int(fast_arrs["valid_mask"].sum()),
            "fast_core_scored_tokens": int(fast_arrs["score_mask"].sum()),
            "full_standard_tokens": int(full_std_arrs["ids"].size),
            "long_32k_tokens": int(long_arrs["ids"].size),
            "full_release_total_tokens": total_release_tokens,
            "full_release_valid_tokens": total_release_valid,
            "full_release_scored_tokens": total_release_scored,
            "calib_trap_rows": int(calib_trap_arrs["ids"].shape[0]) if calib_trap_arrs is not None else 0,
        },
        "slices": slices_manifest,
        "files": receipts,
    }
    if (args.corpus / "public" / "manifest.json").exists():
        manifest["generated_cases_by_slice"] = {sl: len(validated_slices[sl]) for sl in SLICES}
    elif len(tiers) == 2:
        manifest["release_completeness"] = packed_release_completeness({
            "fast_core": fast_arrs, "full_extension": ext_arrs, "long_32k": long_arrs})
    manifest["pack_content_sha256"] = pack_content_sha256(manifest)
    if args.teacher_repo or args.teacher_revision or args.teacher_dtype:
        if not (args.teacher_repo and args.teacher_revision and args.teacher_dtype):
            raise ValueError("Provide the full teacher repo, revision and dtype together")
        manifest.update(teacher_repo=args.teacher_repo, teacher_revision=args.teacher_revision,
                        teacher_dtype=args.teacher_dtype, kl_mode="exact_full_vocab")
    (args.out / "pack_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"PACKED [{manifest['model_label']}]: fast_core={fast_arrs['ids'].shape} ({fast_arrs['ids'].size:,} tok), "
        f"full_standard={full_std_arrs['ids'].shape} ({full_std_arrs['ids'].size:,} tok), "
        f"long_32k={long_arrs['ids'].shape} ({long_arrs['ids'].size:,} tok) -> "
        f"{manifest.get('release_completeness', {}).get('status', 'packed')} = {total_release_tokens:,} tokens ({total_release_valid:,} valid, {total_release_scored:,} scored)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
