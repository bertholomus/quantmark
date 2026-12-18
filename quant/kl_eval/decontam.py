"""Exact SHA-256 + 16-gram deduplication and external contamination verification.

Supports both:
  1. Tokenizer-agnostic canonical 16-gram checks (NFC-normalized, case-folded Unicode word and
     CJK char-level tokenization with 64-bit blake2b digests for low memory footprint).
  2. Exact tokenizer-ID 16-gram checks against packed `.npy` / `.pt` token arrays.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import unicodedata
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .schema import canonical_record_text

# Unicode-aware lexical units: CJK/Hangul/Kana char-level + all non-CJK Unicode word runs
# (covers Latin, accented Latin, Cyrillic, Greek, Arabic, digits, underscores; ignores punctuation).
_LEX_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]|[^\W\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+"
)


def normalize_text_nfc(text: str) -> str:
    """Apply Unicode NFC normalization so canonically equivalent sequences hash identically."""
    return unicodedata.normalize("NFC", text)


def lex_units(text: str) -> list[str]:
    """Deterministic tokenizer-agnostic lexical units (NFC + casefold, Unicode words + CJK char-level)."""
    norm = normalize_text_nfc(text).casefold()
    return _LEX_RE.findall(norm)


def hash_16gram_lex(units: Sequence[str], n: int = 16) -> list[int]:
    """Return 64-bit blake2b hashes of all sliding lexical n-grams."""
    if len(units) < n:
        return []
    out: list[int] = []
    join = "\x1f".join
    b2 = hashlib.blake2b
    for i in range(0, len(units) - n + 1):
        d = b2(join(units[i : i + n]).encode("utf-8"), digest_size=8).digest()
        out.append(int.from_bytes(d, "little"))
    return out


def text_16gram_hashes(text: str, n: int = 16) -> set[int]:
    return set(hash_16gram_lex(lex_units(text), n=n))


def text_non_ascii_ngram_hashes(text: str, n: int = 10) -> set[int]:
    """Extract secondary n-gram hashes (default n=10) for windows containing non-ASCII / CJK units.

    Closes the subword expansion gap where <16 CJK/multilingual characters expand into >=16 BPE tokens.
    """
    units = lex_units(text)
    if len(units) < n:
        return set()
    is_non_ascii = [any(ord(ch) > 127 for ch in u) for u in units]
    if not any(is_non_ascii):
        return set()
    # Prefix sum for O(1) window check.
    ps = [0] * (len(units) + 1)
    for i, flag in enumerate(is_non_ascii):
        ps[i + 1] = ps[i] + (1 if flag else 0)
    out: set[int] = set()
    join = "\x1f".join
    b2 = hashlib.blake2b
    for i in range(0, len(units) - n + 1):
        if ps[i + n] - ps[i] > 0:
            d = b2(join(units[i : i + n]).encode("utf-8"), digest_size=8).digest()
            out.add(int.from_bytes(d, "little"))
    return out


def _extract_reference_text(obj: Any) -> str:
    """Extract reference text from canonical QuantMark, ShareGPT (`conversations`), or prompt/completion JSONL."""
    if not isinstance(obj, dict):
        return ""
    txt = canonical_record_text(obj, strip_fixed_templates=False)
    parts = [txt] if txt else []
    convs = obj.get("conversations")
    if isinstance(convs, list):
        for turn in convs:
            if isinstance(turn, dict):
                v = turn.get("value") or turn.get("content") or turn.get("text")
                if isinstance(v, str) and v.strip():
                    parts.append(v)
    for key in ("prompt", "instruction", "input", "question", "completion", "output", "response", "answer"):
        v = obj.get(key)
        if isinstance(v, str) and v.strip():
            parts.append(v)
    return "\n".join(parts)


def token_id_16grams(arr: np.ndarray, n: int = 16, valid_mask: np.ndarray | None = None) -> set[int]:
    """Extract 64-bit hashes of all n-grams of exact integer token IDs from a 1D or 2D array.

    Uses vectorized uint64 FNV-1a + SplitMix64 avalanche hashing (~100x faster than Python-loop blake2b).
    If `valid_mask` (shape [N, S-1]) is provided, only n-grams whose internal transitions are all valid
    are included (ignoring padding and cross-doc boundaries).
    """
    if arr.ndim == 1:
        arr = arr[None, :]
        if valid_mask is not None and valid_mask.ndim == 1:
            valid_mask = valid_mask[None, :]
    out: set[int] = set()
    rows, seq = arr.shape
    if seq < n:
        return out
    arr_u64 = np.ascontiguousarray(arr, dtype=np.int32).astype(np.uint64)
    win = np.lib.stride_tricks.sliding_window_view(arr_u64, n, axis=1)
    need = n - 1
    init = np.uint64(0xCBF29CE484222325)
    salt = np.uint64(0x9E3779B97F4A7C15)
    mult = np.uint64(0x100000001B3)
    m1 = np.uint64(0xBF58476D1CE4E5B9)
    m2 = np.uint64(0x94D049BB133111EB)
    s30, s27, s31 = np.uint64(30), np.uint64(27), np.uint64(31)

    with np.errstate(over="ignore"):
        for r in range(rows):
            if valid_mask is not None:
                vm = valid_mask[r]
                csum = np.empty(len(vm) + 1, dtype=np.int32)
                csum[0] = 0
                np.cumsum(vm.astype(np.int32), out=csum[1:])
                ok = (csum[need:] - csum[:-need]) == need
                if not bool(ok.any()):
                    continue
                w = win[r][ok]
            else:
                w = win[r]
            h = np.full(w.shape[0], init, dtype=np.uint64)
            for col in range(n):
                h = (h ^ (w[:, col] + salt)) * mult
            h ^= h >> s30
            h *= m1
            h ^= h >> s27
            h *= m2
            h ^= h >> s31
            out.update(h.tolist())
    return out


class NgramFilter:
    """Streaming exact-SHA256 + lexical 16-gram + secondary CJK/non-ASCII 10-gram + optional token-ID 16-gram filter."""

    def __init__(self, n: int = 16, secondary_non_ascii_n: int = 10):
        self.n = n
        self.secondary_non_ascii_n = secondary_non_ascii_n
        self.blocked_hashes: set[int] = set()
        self.blocked_secondary_hashes: set[int] = set()
        self.seen_doc_sha: set[str] = set()
        self.seen_doc_hashes: set[int] = set()
        self.seen_secondary_hashes: set[int] = set()
        self.ref_counts: dict[str, int] = {}
        self.tok_filters: list[dict[str, Any]] = []

    def _add_blocked_text(self, text: str) -> int:
        hs = text_16gram_hashes(text, n=self.n)
        self.blocked_hashes.update(hs)
        if self.secondary_non_ascii_n > 0:
            self.blocked_secondary_hashes.update(
                text_non_ascii_ngram_hashes(text, n=self.secondary_non_ascii_n)
            )
        return len(hs)

    def add_reference_text(self, label: str, text: str) -> int:
        n_hs = self._add_blocked_text(text)
        self.ref_counts[label] = self.ref_counts.get(label, 0) + n_hs
        return n_hs

    def add_reference_jsonl(self, label: str, path: str | Path, *, strict: bool = False) -> int:
        p = Path(path)
        opener = gzip.open if p.suffix == ".gz" else open
        added = 0
        nonempty_lines = 0
        with opener(p, "rt", encoding="utf-8", errors="strict" if strict else "replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                nonempty_lines += 1
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    if strict:
                        raise
                    continue
                txt = _extract_reference_text(obj)
                if strict and not txt.strip():
                    raise ValueError(f"{p}: unsupported record {nonempty_lines}")
                if txt:
                    added += self._add_blocked_text(txt)
        if (strict or nonempty_lines) and added == 0:
            msg = (
                f"add_reference_jsonl({label!r}, {p.name}): parsed {nonempty_lines} non-empty line(s) "
                "but extracted 0 lexical n-grams (possible unsupported JSONL schema)"
            )
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        self.ref_counts[label] = self.ref_counts.get(label, 0) + added
        return added

    def add_reference_parquet(self, label: str, path: str | Path, text_col: str = "text") -> int:
        import pyarrow.parquet as pq

        tbl = pq.read_table(path)
        col = text_col if text_col in tbl.column_names else ("page" if "page" in tbl.column_names else tbl.column_names[0])
        added = 0
        for val in tbl[col].to_pylist():
            if isinstance(val, str) and val.strip():
                added += self._add_blocked_text(val)
        self.ref_counts[label] = self.ref_counts.get(label, 0) + added
        return added

    def add_reference_dir_files(self, label: str, root: str | Path) -> int:
        root_p = Path(root)
        added = 0
        for dirpath, _, filenames in os.walk(root_p):
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                raw = fp.read_bytes()
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    txt = raw.decode("latin-1", errors="ignore")
                added += self._add_blocked_text(txt)
        self.ref_counts[label] = self.ref_counts.get(label, 0) + added
        return added

    def add_reference_decoded_npy(self, label: str, npy_path: str | Path, tokenizer: Any) -> int:
        arr = np.load(npy_path)
        if arr.ndim == 1:
            arr = arr[None, :]
        added = 0
        for r in range(arr.shape[0]):
            txt = tokenizer.decode(arr[r].tolist(), skip_special_tokens=True)
            if txt:
                added += self._add_blocked_text(txt)
        self.ref_counts[label] = self.ref_counts.get(label, 0) + added
        return added

    def add_reference_decoded_pt(self, label: str, pt_path: str | Path, tokenizer: Any) -> int:
        import torch

        obj = torch.load(pt_path, map_location="cpu", weights_only=False)
        arrays: list[np.ndarray] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, torch.Tensor) and "ids" in k:
                    arrays.append(v.numpy())
        elif isinstance(obj, torch.Tensor):
            arrays.append(obj.numpy())
        added = 0
        for arr in arrays:
            if arr.ndim == 1:
                arr = arr[None, :]
            for r in range(arr.shape[0]):
                txt = tokenizer.decode(arr[r].tolist(), skip_special_tokens=True)
                if txt:
                    added += self._add_blocked_text(txt)
        self.ref_counts[label] = self.ref_counts.get(label, 0) + added
        return added

    def add_token_filter(
        self,
        name: str,
        tokenizer: Any,
        *,
        ref_npy_paths: Sequence[Path] = (),
        ref_pt_paths: Sequence[Path] = (),
    ) -> dict[str, int]:
        """Attach an exact model-native token-ID 16-gram filter (internal + external .npy/.pt)."""
        blocked: set[int] = set()
        loaded: dict[str, int] = {}
        for p in ref_npy_paths:
            if not p.exists():
                continue
            arr = np.load(p)
            ngs = token_id_16grams(arr, n=self.n)
            blocked.update(ngs)
            loaded[str(p.resolve())] = len(ngs)
        if ref_pt_paths:
            import torch

            for p in ref_pt_paths:
                if not p.exists():
                    continue
                obj = torch.load(p, map_location="cpu", weights_only=False)
                ngs = set()
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, torch.Tensor) and "ids" in k:
                            ngs.update(token_id_16grams(v.numpy(), n=self.n))
                elif isinstance(obj, torch.Tensor):
                    ngs.update(token_id_16grams(obj.numpy(), n=self.n))
                blocked.update(ngs)
                loaded[str(p.resolve())] = len(ngs)
        self.tok_filters.append({
            "name": name,
            "tokenizer": tokenizer,
            "blocked": blocked,
            "seen": set(),
        })
        return loaded

    def register_existing_corpus_record(self, rec: dict[str, Any], *, max_seq: int = 2048) -> None:
        """Seed internal seen sets from an existing corpus record (e.g., public tier during vault-only build)."""
        body = canonical_record_text(rec, strip_fixed_templates=True)
        sha = hashlib.sha256(normalize_text_nfc(body).encode("utf-8")).hexdigest()
        self.seen_doc_sha.add(sha)
        self.seen_doc_hashes.update(text_16gram_hashes(body, n=self.n))
        is_chat = rec.get("format") == "chat" or "messages" in rec
        probe = rec if is_chat else None
        seq_cap = 32768 if rec.get("slice") == "long_32k" else max_seq
        for tf in self.tok_filters:
            scored_ngs, _ = self._extract_tok_16grams(tf["tokenizer"], body, probe, max_seq=seq_cap)
            tf["seen"].update(scored_ngs)

    def _extract_tok_16grams(
        self,
        tok: Any,
        body_text: str,
        record_probe: dict[str, Any] | None,
        max_seq: int,
    ) -> tuple[set[int], set[int]]:
        """Return (scored_tok_16grams, ext_check_tok_16grams) for a single tokenizer."""
        if record_probe and "messages" in record_probe:
            from .pack_corpus import render_chat_with_assistant_mask

            # Canonicalize dict key order to match sort_keys=True JSONL serialization on disk.
            canon_probe = json.loads(json.dumps(record_probe, sort_keys=True, ensure_ascii=False))
            res = render_chat_with_assistant_mask(
                tok,
                canon_probe["messages"],
                canon_probe.get("tools"),
                max_seq=max_seq,
            )
            if res is None:
                return set(), set()
            ids, is_asst = res
            arr = np.asarray(ids, dtype=np.int32)[None, :]
            sm = np.asarray(is_asst[1:], dtype=np.bool_)[None, :]
            scored = token_id_16grams(arr, n=self.n, valid_mask=sm)
            # Also check raw user/assistant/tool message texts, tools, and tool_calls against external token refs.
            ext = set(scored)
            tools_obj = record_probe.get("tools")
            if tools_obj:
                t_str = json.dumps(tools_obj, sort_keys=True, ensure_ascii=False)
                if len(t_str) >= 24:
                    t_ids = tok.encode(t_str, add_special_tokens=False)
                    if len(t_ids) >= self.n:
                        ext.update(token_id_16grams(np.asarray(t_ids, dtype=np.int32), n=self.n))
            for m in record_probe["messages"]:
                if m.get("role") == "system":
                    continue
                for k in ("reasoning_content", "content"):
                    v = m.get(k)
                    if isinstance(v, str) and len(v) >= 24:
                        m_ids = tok.encode(v, add_special_tokens=False)
                        if len(m_ids) >= self.n:
                            ext.update(token_id_16grams(np.asarray(m_ids, dtype=np.int32), n=self.n))
                tc_obj = m.get("tool_calls")
                if tc_obj:
                    tc_str = json.dumps(tc_obj, sort_keys=True, ensure_ascii=False)
                    if len(tc_str) >= 24:
                        tc_ids = tok.encode(tc_str, add_special_tokens=False)
                        if len(tc_ids) >= self.n:
                            ext.update(token_id_16grams(np.asarray(tc_ids, dtype=np.int32), n=self.n))
            return scored, ext
        ids = tok.encode(body_text, add_special_tokens=False)
        if len(ids) < self.n:
            return set(), set()
        ngs = token_id_16grams(np.asarray(ids, dtype=np.int32), n=self.n)
        return ngs, ngs

    def check_external_only(
        self,
        full_text: str,
        *,
        record_probe: dict[str, Any] | None = None,
        max_seq: int = 32768,
    ) -> tuple[bool, str]:
        """Check text against external lexical, secondary non-ASCII/CJK, and token-ID filters without mutating state."""
        ext_hs = text_16gram_hashes(full_text, n=self.n)
        if not ext_hs:
            return False, "too_short"
        if self.blocked_hashes and not ext_hs.isdisjoint(self.blocked_hashes):
            return False, "external_16gram_overlap"
        if self.secondary_non_ascii_n > 0 and self.blocked_secondary_hashes:
            sec_hs = text_non_ascii_ngram_hashes(full_text, n=self.secondary_non_ascii_n)
            if sec_hs and not sec_hs.isdisjoint(self.blocked_secondary_hashes):
                return False, "external_non_ascii_10gram_overlap"
        for tf in self.tok_filters:
            _, ext_ngs = self._extract_tok_16grams(tf["tokenizer"], full_text, record_probe, max_seq=max_seq)
            if tf["blocked"] and ext_ngs and not ext_ngs.isdisjoint(tf["blocked"]):
                return False, f"external_tok16_overlap:{tf['name']}"
        return True, "ok"

    def check_and_register(
        self,
        text: str,
        *,
        full_text: str | None = None,
        record_probe: dict[str, Any] | None = None,
        max_seq: int = 2048,
    ) -> tuple[bool, str]:
        """Return (accepted, reason). If accepted, registers the document's SHA-256 and n-grams.

        `text` is checked for internal disjointness (with only exact allowlisted templates stripped).
        `full_text` (defaulting to `text`) includes everything and is checked against external refs.
        If token filters are configured, also enforces exact token-ID 16-gram 0-overlap.
        """
        sha = hashlib.sha256(normalize_text_nfc(text).encode("utf-8")).hexdigest()
        if sha in self.seen_doc_sha:
            return False, "exact_sha_dup"
        hs = text_16gram_hashes(text, n=self.n)
        if not hs:
            return False, "too_short"
        ext_src = full_text if full_text is not None else text
        ext_hs = text_16gram_hashes(ext_src, n=self.n) if full_text is not None else hs
        if self.blocked_hashes and not ext_hs.isdisjoint(self.blocked_hashes):
            return False, "external_16gram_overlap"
        if self.seen_doc_hashes and not hs.isdisjoint(self.seen_doc_hashes):
            return False, "internal_16gram_overlap"
        sec_hs: set[int] = set()
        if self.secondary_non_ascii_n > 0:
            sec_hs = text_non_ascii_ngram_hashes(text, n=self.secondary_non_ascii_n)
            ext_sec = (
                text_non_ascii_ngram_hashes(ext_src, n=self.secondary_non_ascii_n)
                if full_text is not None
                else sec_hs
            )
            if self.blocked_secondary_hashes and ext_sec and not ext_sec.isdisjoint(self.blocked_secondary_hashes):
                return False, "external_non_ascii_10gram_overlap"

        tok_updates: list[tuple[dict[str, Any], set[int]]] = []
        for tf in self.tok_filters:
            scored_ngs, ext_ngs = self._extract_tok_16grams(tf["tokenizer"], text, record_probe, max_seq=max_seq)
            if tf["blocked"] and ext_ngs and not ext_ngs.isdisjoint(tf["blocked"]):
                return False, f"external_tok16_overlap:{tf['name']}"
            if tf["seen"] and scored_ngs and not scored_ngs.isdisjoint(tf["seen"]):
                return False, f"internal_tok16_overlap:{tf['name']}"
            tok_updates.append((tf, scored_ngs))

        self.seen_doc_sha.add(sha)
        self.seen_doc_hashes.update(hs)
        if sec_hs:
            self.seen_secondary_hashes.update(sec_hs)
        for tf, scored_ngs in tok_updates:
            tf["seen"].update(scored_ngs)
        return True, "ok"


def check_internal_disjointness(
    groups: dict[str, Iterable[dict[str, Any]]],
    n: int = 16,
    *,
    strip_fixed_templates: bool = False,
) -> dict[str, Any]:
    """Verify exact SHA-256 and 16-gram disjointness both within and across named record groups."""
    group_shas: dict[str, set[str]] = {}
    group_ngs: dict[str, set[int]] = {}
    within_sha_dups: dict[str, int] = {}
    within_16g_dups: dict[str, int] = {}

    for name, recs in groups.items():
        shas: set[str] = set()
        ngs: set[int] = set()
        w_sha = 0
        w_16g = 0
        for r in recs:
            txt = canonical_record_text(r, strip_fixed_templates=strip_fixed_templates)
            sha = hashlib.sha256(normalize_text_nfc(txt).encode("utf-8")).hexdigest()
            if sha in shas:
                w_sha += 1
            shas.add(sha)
            hs = text_16gram_hashes(txt, n=n)
            if not hs.isdisjoint(ngs):
                w_16g += 1
            ngs.update(hs)
        group_shas[name] = shas
        group_ngs[name] = ngs
        within_sha_dups[name] = w_sha
        within_16g_dups[name] = w_16g

    names = sorted(groups.keys())
    cross_sha: dict[str, int] = {}
    cross_16g: dict[str, int] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pair = f"{a}__vs__{b}"
            cross_sha[pair] = len(group_shas[a] & group_shas[b])
            cross_16g[pair] = len(group_ngs[a] & group_ngs[b])

    total_leaks = (
        sum(within_sha_dups.values())
        + sum(within_16g_dups.values())
        + sum(cross_sha.values())
        + sum(cross_16g.values())
    )
    return {
        "within_sha_dups": within_sha_dups,
        "within_16gram_doc_dups": within_16g_dups,
        "cross_split_sha_overlap": cross_sha,
        "cross_split_16gram_overlap": cross_16g,
        "total_leaks": total_leaks,
        "passed": total_leaks == 0,
    }
