#!/usr/bin/env python3
"""Fail-closed automated verification and contamination audit gate for QuantMark (Kindling KL Eval Corpus v1).

Verifies:
  1. Raw manifest SHA-256s, doc/char/byte counts, attribution file parity, schema validity,
     pinned 40-char revisions registered in PINNED_SOURCES, license policy compliance, host-path
     hygiene, and SHA-256 hashes.
  2. Internal 0-overlap (exact SHA-256 + NFC Unicode 16-gram) across all splits & tiers (including
     optional `calib_trap` diagnostic tier) using ONLY exact SHA-256-allowlisted fixed protocol
     headers (never blind-stripping arbitrary system/tools).
  3. External 0-overlap (lexical 16-gram) on ranked tiers against configured calibration sources,
     extra text/JSONL references, WikiText-2/103, and decoded local reference token corpora
     (`calib_trap` diagnostic rows are whitelisted from external overlap while strictly enforcing
     0 internal overlap).
  4. Packed artifact integrity: all 24 `.npy` SHA-256s, `full_standard == concat(fast_core, full_extension)`,
     recomputed totals vs `pack_manifest.json`, `dropped_turn_docs == 0`, zero leaked host paths,
     `score_mask <= valid_mask`, no zero-scored rows, vocab bounds, exact `pos_buckets`, tier balance,
     domain coverage, and `row_meta.json` parity.
  5. Exact token-ID 16-gram 0-overlap: internal across slices/tiers on scored tokens, AND external
     against ALL configured reference token arrays on BOTH `valid_mask` (full non-padded context
     including prompts/tools) AND `score_mask`.
  6. Size gates (>= 1.0M Full Release tokens, 250K-400K Fast Core, >= 8 x 32K Long-Context).

Fails closed on missing/empty/unreadable reference sets, missing packed dirs, wrong packed model or
tokenizer identity, or omitted packed models (unless `--raw-only` or `--allow-missing-refs` is
explicitly requested).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.kl_eval.decontam import (
    NgramFilter,
    check_internal_disjointness,
    text_16gram_hashes,
    token_id_16grams,
)
from quant.kl_eval.pack_corpus import make_pos_buckets, sha256_file, validate_document_positions, verify_packed_files
from quant.kl_eval.refs import discover_reference_inventory, filename_sha256
from quant.kl_eval.schema import (
    CANARY_DOMAINS,
    CODE_LANGUAGES,
    CORE_DOMAINS,
    DOMAINS,
    ID_TO_DOMAIN,
    ID_TO_TIER,
    LONG_32K_DOMAINS,
    MULTILINGUAL_LANGS,
    SLICES,
    TIERS,
    canonical_record_text,
    validate_record,
)

PACK_ARRAY_KEYS: tuple[str, ...] = (
    "ids",
    "valid_mask",
    "score_mask",
    "domain_ids",
    "tier_ids",
    "pos_buckets",
)

ATTRIBUTION_FIELDS: tuple[str, ...] = (
    "id",
    "domain",
    "slice",
    "source_dataset",
    "source_revision",
    "source_license",
    "source_row_ref",
)

_LEAKED_HOST_PATH_RE = re.compile(r"(?:^|[\s\"'=])(?:/home/[^/\s\"']+|/Users/[^/\s\"']+|/root/|/mnt/[^/\s\"']+)")


def _find_leaked_host_paths(obj: Any, prefix: str = "") -> list[str]:
    """Recursively detect leaked local filesystem paths inside JSON manifests."""
    hits: list[str] = []
    if isinstance(obj, str):
        if _LEAKED_HOST_PATH_RE.search(obj):
            hits.append(f"leaked_host_path:{prefix}={obj[:80]}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_leaked_host_paths(v, f"{prefix}[{i}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            hits.extend(_find_leaked_host_paths(v, sub))
    return hits


def audit_raw_corpus(
    corpus_dir: Path,
    ref_inventory: dict[str, Any] | None = None,
    *,
    allow_missing_refs: bool = False,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    schema_errors: list[str] = []
    manifest_errors: list[str] = []
    all_records: list[dict[str, Any]] = []
    ranked_records: list[dict[str, Any]] = []
    raw_doc_index: dict[str, tuple[str, str, str]] = {}

    for tier in TIERS:
        tier_dir = corpus_dir / tier
        m_name = "vault_manifest.json" if tier == "private_vault" else "corpus_manifest.json"
        m_path = tier_dir / m_name
        manifest: dict[str, Any] | None = None
        if not m_path.exists():
            manifest_errors.append(f"missing {m_path}")
        else:
            try:
                manifest = json.loads(m_path.read_text(encoding="utf-8"))
                manifest_errors.extend(_find_leaked_host_paths(manifest, m_name))
            except Exception as exc:
                manifest_errors.append(f"unreadable {m_path}: {exc}")

        tier_records: list[dict[str, Any]] = []
        tier_domains: set[str] = set()
        tier_long_domains: set[str] = set()

        for sl in SLICES:
            fp = tier_dir / f"{sl}.jsonl"
            if not fp.exists():
                schema_errors.append(f"missing {fp}")
                continue
            raw_bytes = fp.read_bytes()
            recs = [json.loads(line) for line in raw_bytes.decode("utf-8").split("\n") if line.strip()]
            groups[f"{tier}:{sl}"] = recs

            if manifest is not None:
                fmeta = (manifest.get("files") or {}).get(f"{sl}.jsonl")
                if not isinstance(fmeta, dict):
                    manifest_errors.append(f"{m_path}: missing files entry for {sl}.jsonl")
                else:
                    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                    if actual_sha != fmeta.get("sha256"):
                        manifest_errors.append(f"{fp}: sha256 mismatch ({actual_sha} != {fmeta.get('sha256')})")
                    if len(raw_bytes) != fmeta.get("bytes"):
                        manifest_errors.append(f"{fp}: bytes mismatch ({len(raw_bytes)} != {fmeta.get('bytes')})")
                    if len(recs) != fmeta.get("docs"):
                        manifest_errors.append(f"{fp}: docs mismatch ({len(recs)} != {fmeta.get('docs')})")
                    actual_chars = sum(int(r.get("char_len", 0)) for r in recs)
                    if actual_chars != fmeta.get("chars"):
                        manifest_errors.append(f"{fp}: chars mismatch ({actual_chars} != {fmeta.get('chars')})")

            for r in recs:
                errs = validate_record(r)
                if errs:
                    schema_errors.append(f"{r.get('id')}: {errs}")
                rid = r.get("id")
                if isinstance(rid, str):
                    if rid in raw_doc_index:
                        schema_errors.append(f"duplicate record id across corpus: {rid}")
                    raw_doc_index[rid] = (tier, sl, str(r.get("domain", "")))
                tier_records.append(r)
                dom = r.get("domain")
                if isinstance(dom, str):
                    tier_domains.add(dom)
                    if sl == "long_32k":
                        tier_long_domains.add(dom)
                all_records.append(r)
                ranked_records.append(r)

        missing_tier_doms = [d for d in DOMAINS if d not in tier_domains]
        if missing_tier_doms:
            manifest_errors.append(f"{tier}: missing domains {missing_tier_doms}")
        missing_long_doms = [d for d in LONG_32K_DOMAINS if d not in tier_long_domains]
        if missing_long_doms:
            manifest_errors.append(f"{tier}: missing long_32k domains {missing_long_doms}")

        attr_path = tier_dir / "licenses_attribution.jsonl"
        if not attr_path.exists():
            manifest_errors.append(f"missing {attr_path}")
        else:
            try:
                attr_rows = [json.loads(line) for line in attr_path.read_text(encoding="utf-8").split("\n") if line.strip()]
            except Exception as exc:
                manifest_errors.append(f"unreadable {attr_path}: {exc}")
                attr_rows = []
            else:
                expected_keys = set(ATTRIBUTION_FIELDS)
                if len(attr_rows) != len(tier_records):
                    manifest_errors.append(
                        f"{attr_path}: attribution row count ({len(attr_rows)}) != tier record count ({len(tier_records)})"
                    )
                else:
                    for idx, (arow, raw_rec) in enumerate(zip(attr_rows, tier_records)):
                        if not isinstance(arow, dict) or set(arow.keys()) != expected_keys:
                            manifest_errors.append(
                                f"{attr_path}[{idx}]: key mismatch (got {sorted(arow.keys()) if isinstance(arow, dict) else type(arow).__name__})"
                            )
                            break
                        mismatched = [k for k in ATTRIBUTION_FIELDS if arow.get(k) != raw_rec.get(k)]
                        if mismatched:
                            manifest_errors.append(
                                f"{attr_path}[{idx}] ({raw_rec.get('id')}): field mismatch on {mismatched}"
                            )
                            break

    # Optional diagnostic `calib_trap` tier: enforce strict internal 0-overlap against public/private,
    # while whitelisting it from external WikiText/C4/calibration lexical overlap.
    trap_dir = corpus_dir / "calib_trap"
    calib_trap_docs = 0
    if trap_dir.exists() and trap_dir.is_dir():
        for sl in SLICES:
            fp = trap_dir / f"{sl}.jsonl"
            if not fp.exists():
                continue
            raw_bytes = fp.read_bytes()
            recs = [json.loads(line) for line in raw_bytes.decode("utf-8").split("\n") if line.strip()]
            if recs:
                groups[f"calib_trap:{sl}"] = recs
                for r in recs:
                    if r.get("tier") != "calib_trap":
                        schema_errors.append(f"{r.get('id')}: expected tier='calib_trap', got {r.get('tier')!r}")
                    rid = r.get("id")
                    if isinstance(rid, str):
                        if rid in raw_doc_index:
                            schema_errors.append(f"duplicate record id across corpus: {rid}")
                        raw_doc_index[rid] = ("calib_trap", sl, str(r.get("domain", "")))
                    calib_trap_docs += 1
                    all_records.append(r)

    internal = check_internal_disjointness(groups, n=16, strip_fixed_templates=True)

    # Corpus-wide lexical 16-grams over ranked tiers (100% full text including system/tools;
    # diagnostic `calib_trap` rows are intentionally excluded from external WikiText/C4 overlap).
    corpus_lex_ngs: set[int] = set()
    for r in ranked_records:
        corpus_lex_ngs.update(text_16gram_hashes(canonical_record_text(r, strip_fixed_templates=False), n=16))

    ext_audit: dict[str, dict[str, int]] = {}
    missing_or_empty_refs: list[str] = []

    if not ref_inventory:
        if not allow_missing_refs:
            missing_or_empty_refs.append("ref_inventory_not_provided")
    else:
        for disc_err in ref_inventory.get("all_discovery_errors") or []:
            missing_or_empty_refs.append(f"discovery:{disc_err}")

        def check_group(group_label: str, loader_fn) -> None:
            f_tmp = NgramFilter(n=16)
            try:
                loader_fn(f_tmp)
            except Exception as exc:
                missing_or_empty_refs.append(f"{group_label}:load_error:{type(exc).__name__}:{exc}")
                return
            n_ref = len(f_tmp.blocked_hashes)
            ov = len(corpus_lex_ngs & f_tmp.blocked_hashes)
            ext_audit[group_label] = {
                "ref_16grams": n_ref,
                "overlap_16grams": ov,
            }
            if n_ref == 0:
                missing_or_empty_refs.append(f"{group_label}:empty_0_16grams")

        calib_dirs = ref_inventory.get("calib_sources_dirs") or []
        if not calib_dirs and ref_inventory.get("calib_sources_dir"):
            calib_dirs = [("calib_sources", Path(ref_inventory["calib_sources_dir"]))]
        if not calib_dirs:
            missing_or_empty_refs.append("calib_sources_dirs:none_configured")
        for label, cs_dir in calib_dirs:
            cs_path = Path(cs_dir)
            if not cs_path.exists():
                missing_or_empty_refs.append(f"{label}:missing:{cs_path}")
            else:
                def _load_cs(f_tmp: NgramFilter, d: Path = cs_path) -> None:
                    for fp in sorted(d.glob("*.jsonl")):
                        if fp.name != "commitpackft-attribution.jsonl":
                            f_tmp.add_reference_jsonl(fp.name, fp, strict=True)
                check_group(label, _load_cs)

        for label, txt_dir in ref_inventory.get("extra_text_dirs") or []:
            td_path = Path(txt_dir)
            if not td_path.exists():
                missing_or_empty_refs.append(f"{label}:missing:{td_path}")
            else:
                check_group(label, lambda f_tmp, d=td_path, lbl=label: f_tmp.add_reference_dir_files(lbl, d))

        for label, jfp in ref_inventory.get("extra_jsonl_files") or []:
            jp = Path(jfp)
            if not jp.exists():
                missing_or_empty_refs.append(f"{label}:missing:{jp}")
            else:
                check_group(label, lambda f_tmp, p=jp: f_tmp.add_reference_jsonl(p.name, p, strict=True))

        wt2_dir = ref_inventory.get("wikitext2_dir")
        if wt2_dir is not None:
            if not Path(wt2_dir).exists():
                missing_or_empty_refs.append(f"wikitext2_dir:missing:{wt2_dir}")
            else:
                def _load_wt2(f_tmp: NgramFilter, d: Path = Path(wt2_dir)) -> None:
                    for fp in sorted(d.glob("*.parquet")):
                        f_tmp.add_reference_parquet(fp.name, fp)
                check_group("wikitext2_all_splits", _load_wt2)

        wt103_dir = ref_inventory.get("wikitext103_dir")
        if wt103_dir is not None:
            if not Path(wt103_dir).exists():
                missing_or_empty_refs.append(f"wikitext103_dir:missing:{wt103_dir}")
            else:
                def _load_wt103(f_tmp: NgramFilter, d: Path = Path(wt103_dir)) -> None:
                    for fp in sorted(d.glob("*.parquet")):
                        f_tmp.add_reference_parquet(fp.name, fp)
                check_group("wikitext103_val_test", _load_wt103)

        tok_cache: dict[str, Any] = {}

        def _get_tok(tok_dir: Path) -> Any:
            key = str(tok_dir)
            if key not in tok_cache:
                from transformers import AutoTokenizer

                tok_cache[key] = AutoTokenizer.from_pretrained(key, trust_remote_code=True)
            return tok_cache[key]

        extra_npys = ref_inventory.get("extra_npy_pairs") or []
        extra_pts = ref_inventory.get("extra_pt_pairs") or []
        for label, npy_path, tok_dir in extra_npys:
            p = Path(npy_path)
            td = Path(tok_dir)
            if not p.exists() or not td.exists():
                missing_or_empty_refs.append(f"decoded_{label}:missing:{p}")
            else:
                check_group(f"decoded_{label}", lambda f_tmp, pp=p, tt=td: f_tmp.add_reference_decoded_npy(label, pp, _get_tok(tt)))
        for label, pt_path, tok_dir in extra_pts:
            p = Path(pt_path)
            td = Path(tok_dir)
            if not p.exists() or not td.exists():
                missing_or_empty_refs.append(f"decoded_{label}:missing:{p}")
            else:
                check_group(f"decoded_{label}", lambda f_tmp, pp=p, tt=td: f_tmp.add_reference_decoded_pt(label, pp, _get_tok(tt)))

    # Domain & language coverage verification (ranked records)
    present_domains = {r["domain"] for r in ranked_records}
    missing_domains = [d for d in DOMAINS if d not in present_domains]
    present_langs = sorted({r["lang"] for r in ranked_records if r["domain"] == "multilingual"})
    missing_langs = [lg for lg in MULTILINGUAL_LANGS if lg not in present_langs]
    present_code_langs = sorted({r["lang"] for r in ranked_records if r["domain"] == "code"})
    missing_code_langs = [lg for lg in CODE_LANGUAGES if lg not in present_code_langs]

    ext_total_overlap = sum(v["overlap_16grams"] for v in ext_audit.values())
    refs_ok = True if allow_missing_refs else (len(missing_or_empty_refs) == 0 and len(ext_audit) > 0)
    passed = (
        len(ranked_records) > 0
        and len(schema_errors) == 0
        and len(manifest_errors) == 0
        and internal["passed"]
        and ext_total_overlap == 0
        and len(missing_domains) == 0
        and len(missing_langs) == 0
        and len(missing_code_langs) == 0
        and refs_ok
    )
    return {
        "total_docs": len(ranked_records),
        "calib_trap_docs": calib_trap_docs,
        "schema_errors_count": len(schema_errors),
        "schema_errors_sample": schema_errors[:10],
        "manifest_errors_count": len(manifest_errors),
        "manifest_errors_sample": manifest_errors[:10],
        "missing_domains": missing_domains,
        "missing_multilingual_langs": missing_langs,
        "missing_code_langs": missing_code_langs,
        "core_domains_covered": [d for d in CORE_DOMAINS if d in present_domains],
        "canary_domains_covered": [d for d in CANARY_DOMAINS if d in present_domains],
        "multilingual_langs_covered": present_langs,
        "code_langs_covered": present_code_langs,
        "internal_disjointness": internal,
        "external_lexical_16gram_audit": ext_audit,
        "external_lexical_total_overlap": ext_total_overlap,
        "missing_or_empty_refs": missing_or_empty_refs,
        "passed": passed,
        "_raw_doc_index": raw_doc_index,
    }


def _load_slice_arrays(packed_dir: Path, prefix: str, errors: list[str]) -> dict[str, np.ndarray]:
    arrs: dict[str, np.ndarray] = {}
    for key in PACK_ARRAY_KEYS:
        fp = packed_dir / f"{prefix}_{key}.npy"
        if not fp.exists():
            errors.append(f"missing {fp.name}")
            continue
        try:
            arrs[key] = np.load(fp)
        except (OSError, EOFError, ValueError) as exc:
            errors.append(f"{fp.name}: {exc}")
    return arrs


def audit_packed_model(
    packed_dir: Path,
    *,
    ref_token_arrays: dict[str, Path] | None = None,
    ref_pt_files: dict[str, Path] | None = None,
    raw_doc_index: dict[str, tuple[str, str, str]] | None = None,
    allow_missing_refs: bool = False,
    expected_model_label: str | None = None,
    expected_tokenizer_dir: Path | None = None,
    discovery_errors: list[str] | None = None,
    require_npy_refs: bool = True,
    require_pt_refs: bool = False,
    required_ref_name_sha256s: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed audit of packed token arrays, manifest SHA-256s, hygiene, masks, row_meta, and 16-gram disjointness."""
    integrity_errors: list[str] = []
    if not packed_dir.exists():
        return {"packed_dir": packed_dir.name, "integrity_errors": [f"packed_dir does not exist: {packed_dir.name}"], "passed": False}

    manifest_path = packed_dir / "pack_manifest.json"
    row_meta_path = packed_dir / "row_meta.json"
    if not manifest_path.exists():
        return {"packed_dir": packed_dir.name, "integrity_errors": ["missing pack_manifest.json"], "passed": False}
    if not row_meta_path.exists():
        integrity_errors.append("missing row_meta.json")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    row_meta_all = json.loads(row_meta_path.read_text(encoding="utf-8")) if row_meta_path.exists() else {}

    # Fail closed on leaked local filesystem host paths inside pack_manifest.json
    integrity_errors.extend(_find_leaked_host_paths(manifest, "pack_manifest.json"))

    # Fail closed if pack_manifest reports silently dropped chat-turn documents
    top_dropped = manifest.get("dropped_turn_docs", 0)
    if isinstance(top_dropped, (int, float)) and int(top_dropped) > 0:
        integrity_errors.append(f"pack_manifest.json reports dropped_turn_docs={int(top_dropped)} (> 0)")
    for sl_name, sl_meta in (manifest.get("slices") or {}).items():
        if isinstance(sl_meta, dict):
            sl_dropped = sl_meta.get("dropped_turn_docs", 0)
            if isinstance(sl_dropped, (int, float)) and int(sl_dropped) > 0:
                integrity_errors.append(
                    f"pack_manifest.json slices.{sl_name}.dropped_turn_docs={int(sl_dropped)} (> 0)"
                )

    vocab_size = int(manifest.get("vocab_size", 0))
    if vocab_size <= 0:
        integrity_errors.append(f"invalid vocab_size in pack_manifest.json: {vocab_size}")
    expected_tiers = list(manifest.get("tiers") or [])

    if expected_model_label is not None and manifest.get("model_label") != expected_model_label:
        integrity_errors.append(
            f"model_label mismatch: manifest has {manifest.get('model_label')!r}, expected {expected_model_label!r}"
        )
    if expected_tokenizer_dir is not None:
        tok_json = Path(expected_tokenizer_dir) / "tokenizer.json"
        if not tok_json.exists():
            if not allow_missing_refs:
                integrity_errors.append(f"expected tokenizer.json missing: {tok_json}")
        else:
            actual_tok_sha = sha256_file(tok_json)
            if manifest.get("tokenizer_json_sha256") != actual_tok_sha:
                integrity_errors.append(
                    f"tokenizer_json_sha256 mismatch: manifest={manifest.get('tokenizer_json_sha256')} != expected={actual_tok_sha}"
                )

    # Collect additional overlap diagnostics even on a stale receipt.
    expected_prefixes = (*SLICES, "full_standard")
    verified_file_count = 0
    try:
        bundles, lut = verify_packed_files(packed_dir, manifest)
        verified_file_count = sum(map(len, bundles.values())) + int(lut is not None)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        integrity_errors.append(str(exc))
        bundles = {p: _load_slice_arrays(packed_dir, p, integrity_errors) for p in expected_prefixes}
    if any(not set(PACK_ARRAY_KEYS).issubset(bundles[p]) for p in expected_prefixes):
        return {
            "model_label": manifest.get("model_label"),
            "verified_files": verified_file_count,
            "integrity_errors_count": len(integrity_errors),
            "integrity_errors": integrity_errors,
            "integrity_errors_sample": integrity_errors[:20],
            "passed": False,
        }

    # 3. Verify exact full_standard == concat(fast_core, full_extension) across ALL 6 arrays.
    for key in PACK_ARRAY_KEYS:
        expected_cat = np.concatenate([bundles["fast_core"][key], bundles["full_extension"][key]], axis=0)
        if not np.array_equal(bundles["full_standard"][key], expected_cat):
            integrity_errors.append(f"full_standard_{key}.npy != concat(fast_core_{key}, full_extension_{key})")

    # 4. Validate every array invariant (vocab bounds, score_mask <= valid_mask, non-zero scored rows,
    #    pos_buckets exact, tier balance, domain coverage, and row_meta.json parity).
    for sl in SLICES:
        b = bundles[sl]
        ids = b["ids"]
        vm = b["valid_mask"]
        sm = b["score_mask"]
        dom = b["domain_ids"]
        tier = b["tier_ids"]
        pb = b["pos_buckets"]

        if ids.ndim != 2 or ids.shape[0] == 0:
            integrity_errors.append(f"{sl}: ids has invalid shape {ids.shape}")
            continue
        n_rows, seq_len = ids.shape
        if vm.shape != (n_rows, seq_len - 1) or sm.shape != (n_rows, seq_len - 1):
            integrity_errors.append(f"{sl}: mask shape mismatch vm={vm.shape}, sm={sm.shape} vs ids={ids.shape}")
        if dom.shape != (n_rows,) or tier.shape != (n_rows,):
            integrity_errors.append(f"{sl}: 1D metadata shape mismatch dom={dom.shape}, tier={tier.shape}")
        if ids.min() < 0 or (vocab_size > 0 and int(ids.max()) >= vocab_size):
            integrity_errors.append(f"{sl}: token IDs out of bounds [{int(ids.min())}, {int(ids.max())}] vs vocab {vocab_size}")
        if bool(np.any(sm & ~vm)):
            integrity_errors.append(f"{sl}: score_mask has True where valid_mask is False")

        vm_row_sums = vm.sum(axis=1)
        sm_row_sums = sm.sum(axis=1)
        if bool(np.any(vm_row_sums == 0)):
            integrity_errors.append(f"{sl}: {int((vm_row_sums == 0).sum())} row(s) have 0 valid tokens")
        if bool(np.any(sm_row_sums == 0)):
            integrity_errors.append(f"{sl}: {int((sm_row_sums == 0).sum())} row(s) have 0 scored tokens")

        if manifest.get("pack_mode") == "multi_doc" or (packed_dir / f"{sl}_doc_local_pos.npy").exists():
            try:
                for key in ("doc_ids", "doc_local_pos"):
                    if key not in b:
                        b[key] = np.load(packed_dir / f"{sl}_{key}.npy")
                validate_document_positions(b)
            except (ValueError, OSError) as exc:
                integrity_errors.append(f"{sl}: {exc}")
        elif not np.array_equal(pb, make_pos_buckets(n_rows, seq_len)):
            integrity_errors.append(f"{sl}: pos_buckets does not match POS_BUCKET_EDGES")

        if "public" in expected_tiers and "private_vault" in expected_tiers:
            pub_n = int((tier == 0).sum())
            priv_n = int((tier == 1).sum())
            if pub_n == 0 or priv_n == 0 or pub_n != priv_n:
                integrity_errors.append(f"{sl}: imbalanced tier counts public={pub_n}, private_vault={priv_n}")

        req_doms = LONG_32K_DOMAINS if sl == "long_32k" else DOMAINS
        ranked_t = tier != 2
        present_doms = {ID_TO_DOMAIN.get(int(d), "") for d in np.unique(dom[ranked_t])} if bool(ranked_t.any()) else set()
        miss_d = [d for d in req_doms if d not in present_doms]
        if miss_d:
            integrity_errors.append(f"{sl}: missing domains {miss_d}")

        sl_manifest = (manifest.get("slices") or {}).get(sl) or {}
        if sl_manifest.get("total_tokens") != int(ids.size):
            integrity_errors.append(f"{sl}: manifest total_tokens {sl_manifest.get('total_tokens')} != actual {int(ids.size)}")
        if sl_manifest.get("valid_tokens") != int(vm.sum()):
            integrity_errors.append(f"{sl}: manifest valid_tokens {sl_manifest.get('valid_tokens')} != actual {int(vm.sum())}")
        if sl_manifest.get("scored_tokens") != int(sm.sum()):
            integrity_errors.append(f"{sl}: manifest scored_tokens {sl_manifest.get('scored_tokens')} != actual {int(sm.sum())}")

        rm_list = row_meta_all.get(sl)
        if not isinstance(rm_list, list) or len(rm_list) != n_rows:
            integrity_errors.append(f"{sl}: row_meta count {len(rm_list) if isinstance(rm_list, list) else None} != {n_rows}")
        else:
            total_meta_docs = 0
            for r_idx, rm in enumerate(rm_list):
                if rm.get("row") != r_idx:
                    integrity_errors.append(f"{sl}: row_meta[{r_idx}].row={rm.get('row')}")
                    break
                if rm.get("valid_tokens") != int(vm_row_sums[r_idx]):
                    integrity_errors.append(f"{sl}: row_meta[{r_idx}] valid_tokens mismatch")
                    break
                if rm.get("scored_tokens") != int(sm_row_sums[r_idx]):
                    integrity_errors.append(f"{sl}: row_meta[{r_idx}] scored_tokens mismatch")
                    break
                if rm.get("domain") != ID_TO_DOMAIN.get(int(dom[r_idx])):
                    integrity_errors.append(f"{sl}: row_meta[{r_idx}] domain mismatch")
                    break
                if rm.get("tier") != ID_TO_TIER.get(int(tier[r_idx])):
                    integrity_errors.append(f"{sl}: row_meta[{r_idx}] tier mismatch")
                    break
                dids = rm.get("doc_ids") or []
                total_meta_docs += len(dids)
                if raw_doc_index is not None:
                    for did in dids:
                        info = raw_doc_index.get(did)
                        if info is None or info != (rm["tier"], sl, rm["domain"]):
                            integrity_errors.append(f"{sl}: row_meta[{r_idx}] doc_id {did!r} not in raw ({rm['tier']}, {sl}, {rm['domain']})")
                            break
            dist_docs = (sl_manifest.get("doc_token_length_dist") or {}).get("docs_packed")
            if dist_docs is not None and dist_docs != total_meta_docs:
                integrity_errors.append(
                    f"{sl}: manifest doc_token_length_dist.docs_packed ({dist_docs}) != row_meta doc count ({total_meta_docs})"
                )

    # 5. Recompute actual totals from loaded .npy arrays.
    fast_ids, fast_vm, fast_sm = bundles["fast_core"]["ids"], bundles["fast_core"]["valid_mask"], bundles["fast_core"]["score_mask"]
    ext_ids, ext_vm, ext_sm = bundles["full_extension"]["ids"], bundles["full_extension"]["valid_mask"], bundles["full_extension"]["score_mask"]
    full_std_ids = bundles["full_standard"]["ids"]
    full_std_vm = bundles["full_standard"]["valid_mask"]
    full_std_sm = bundles["full_standard"]["score_mask"]
    long_ids, long_vm, long_sm = bundles["long_32k"]["ids"], bundles["long_32k"]["valid_mask"], bundles["long_32k"]["score_mask"]

    actual_totals = {
        "fast_core_tokens": int(fast_ids.size),
        "fast_core_valid_tokens": int(fast_vm.sum()),
        "fast_core_scored_tokens": int(fast_sm.sum()),
        "full_standard_tokens": int(full_std_ids.size),
        "long_32k_tokens": int(long_ids.size),
        "full_release_total_tokens": int(full_std_ids.size + long_ids.size),
        "full_release_valid_tokens": int(full_std_vm.sum() + long_vm.sum()),
        "full_release_scored_tokens": int(full_std_sm.sum() + long_sm.sum()),
    }
    manifest_totals = manifest.get("totals") or {}
    for k, v in actual_totals.items():
        if manifest_totals.get(k) != v:
            integrity_errors.append(f"pack_manifest.json totals.{k} ({manifest_totals.get(k)}) != actual ({v})")

    # 6. Extract exact static literal token spans injected by this model's own chat_template
    # (e.g. built-in system/tools header, DSML/Kimi XML tool/think tags) so `valid_mask` external
    # checking and internal cross-slice checking never flag the tokenizer's own hardcoded protocol
    # boilerplate while checking 100% of actual content (`ranked_scored_ngs` external check ALWAYS
    # uses raw `score_mask` with ZERO exclusions).
    tpl_spans: list[np.ndarray] = []
    if expected_tokenizer_dir is not None and Path(expected_tokenizer_dir).exists():
        try:
            import difflib
            from transformers import AutoTokenizer

            _tok = AutoTokenizer.from_pretrained(str(expected_tokenizer_dir), trust_remote_code=True)
            if getattr(_tok, "chat_template", None) or hasattr(_tok, "apply_chat_template"):
                s1 = ("XQMSYS9.", "XQMUSR7.", "XQMTOOL4", "XQMDESC8", "XQMPAR2", "XQMVAL6", "XQMOBS3", "XQMASST5.", "XQMTHK1.")
                s2 = ("YQMSYS1!", "YQMUSR2!", "YQMTOOL3", "YQMDESC4", "YQMPAR5", "YQMVAL8", "YQMOBS9", "YQMASST6!", "YQMTHK2!")
                # Distinct key order / types in t1 vs t2 prevent difflib from swallowing JSON schema keys into static template headers.
                t1 = [{"type": "function", "function": {"name": s1[2], "description": s1[3], "parameters": {"type": "object", "properties": {s1[4]: {"type": "string", "description": s1[3]}}}}}]
                t2 = [{"function": {"description": s2[3], "name": s2[2], "parameters": {"properties": {s2[4]: {"description": s2[3], "type": "integer"}}, "type": "object"}}, "type": "function"}]
                tc1 = [{"id": "c1", "type": "function", "function": {"name": s1[2], "arguments": {s1[4]: s1[5]}}}]
                tc2 = [{"id": "c2", "type": "function", "function": {"name": s2[2], "arguments": {s2[4]: s2[5]}}}]
                tc1_empty = [{"id": "c1", "type": "function", "function": {"name": s1[2], "arguments": {}}}]
                tc2_empty = [{"id": "c2", "type": "function", "function": {"name": s2[2], "arguments": {}}}]
                probe_pairs = [
                    ([{"role": "user", "content": s1[1]}], None, [{"role": "user", "content": s2[1]}], None),
                    ([{"role": "system", "content": s1[0]}, {"role": "user", "content": s1[1]}], None,
                     [{"role": "system", "content": s2[0]}, {"role": "user", "content": s2[1]}], None),
                    ([{"role": "user", "content": s1[1]}, {"role": "assistant", "content": s1[7]}, {"role": "user", "content": s1[6]}], None,
                     [{"role": "user", "content": s2[1]}, {"role": "assistant", "content": s2[7]}, {"role": "user", "content": s2[6]}], None),
                    ([{"role": "user", "content": s1[1]}, {"role": "assistant", "reasoning_content": s1[8], "content": s1[7]}, {"role": "user", "content": s1[6]}], None,
                     [{"role": "user", "content": s2[1]}, {"role": "assistant", "reasoning_content": s2[8], "content": s2[7]}, {"role": "user", "content": s2[6]}], None),
                    ([{"role": "system", "content": s1[0]}, {"role": "user", "content": s1[1]}], t1,
                     [{"role": "system", "content": s2[0]}, {"role": "user", "content": s2[1]}], t2),
                    ([{"role": "user", "content": s1[1]}], t1, [{"role": "user", "content": s2[1]}], t2),
                    ([{"role": "user", "content": s1[1]}, {"role": "assistant", "reasoning_content": s1[8], "content": "", "tool_calls": tc1},
                      {"role": "tool", "tool_call_id": "c1", "content": s1[6]}], t1,
                     [{"role": "user", "content": s2[1]}, {"role": "assistant", "reasoning_content": s2[8], "content": "", "tool_calls": tc2},
                      {"role": "tool", "tool_call_id": "c2", "content": s2[6]}], t2),
                    ([{"role": "user", "content": s1[1]}, {"role": "assistant", "content": "", "tool_calls": tc1_empty},
                      {"role": "tool", "tool_call_id": "c1", "content": s1[6]}], t1,
                     [{"role": "user", "content": s2[1]}, {"role": "assistant", "content": "", "tool_calls": tc2_empty},
                      {"role": "tool", "tool_call_id": "c2", "content": s2[6]}], t2),
                ]
                special_ids: set[int] = set(int(x) for x in (getattr(_tok, "all_special_ids", None) or []))
                if hasattr(_tok, "added_tokens_encoder") and isinstance(_tok.added_tokens_encoder, dict):
                    special_ids.update(int(v) for v in _tok.added_tokens_encoder.values())
                seen_sp: set[tuple[int, ...]] = set()
                for m1, ta, m2, tb in probe_pairs:
                    try:
                        r1 = _tok.apply_chat_template(m1, tools=ta, tokenize=False, add_generation_prompt=True)
                        r2 = _tok.apply_chat_template(m2, tools=tb, tokenize=False, add_generation_prompt=True)
                    except Exception:
                        continue
                    id1 = _tok.encode(r1, add_special_tokens=False)
                    id2 = _tok.encode(r2, add_special_tokens=False)
                    for tag, i1, i2, _j1, _j2 in difflib.SequenceMatcher(None, id1, id2, autojunk=False).get_opcodes():
                        if tag != "equal":
                            continue
                        seg = id1[i1:i2]
                        has_special = any(t in special_ids for t in seg)
                        if len(seg) >= 8:
                            for trim in (0, 1, 2, 3):
                                cand = seg[trim : len(seg) - trim] if trim else seg
                                if len(cand) >= 6:
                                    tup = tuple(cand)
                                    if tup not in seen_sp:
                                        seen_sp.add(tup)
                                        tpl_spans.append(np.asarray(cand, dtype=np.int32))
                        elif len(seg) >= 4 and has_special:
                            tup = tuple(seg)
                            if tup not in seen_sp:
                                seen_sp.add(tup)
                                tpl_spans.append(np.asarray(seg, dtype=np.int32))
        except Exception:
            tpl_spans = []

    def _mask_static_template_spans(ids_2d: np.ndarray, vm_2d: np.ndarray) -> np.ndarray:
        if not tpl_spans or ids_2d.size == 0:
            return vm_2d
        out_vm = vm_2d.copy()
        seq_len_loc = ids_2d.shape[1]
        for sp in tpl_spans:
            L = int(sp.shape[0])
            if L > seq_len_loc or L < 3:
                continue
            s0, s1_t, s2_t = int(sp[0]), int(sp[1]), int(sp[2])
            cand_r, cand_c = np.where(
                (ids_2d[:, : seq_len_loc - L + 1] == s0)
                & (ids_2d[:, 1 : seq_len_loc - L + 2] == s1_t)
                & (ids_2d[:, 2 : seq_len_loc - L + 3] == s2_t)
            )
            pad_l = 2 if L >= 8 else 0
            pad_r = 1 if L >= 8 else 0
            for r_i, c_i in zip(cand_r.tolist(), cand_c.tolist()):
                if np.array_equal(ids_2d[r_i, c_i : c_i + L], sp):
                    out_vm[r_i, max(0, c_i - pad_l) : min(seq_len_loc - 1, c_i + L + pad_r)] = False
        return out_vm

    fast_ngs = token_id_16grams(fast_ids, n=16, valid_mask=_mask_static_template_spans(fast_ids, fast_sm))
    ext_ngs = token_id_16grams(ext_ids, n=16, valid_mask=_mask_static_template_spans(ext_ids, ext_sm))
    long_ngs = token_id_16grams(long_ids, n=16, valid_mask=_mask_static_template_spans(long_ids, long_sm))

    pub_ngs: set[int] = set()
    priv_ngs: set[int] = set()
    trap_ngs: set[int] = set()
    if "calib_trap" in bundles:
        trap = bundles["calib_trap"]
        trap_ngs.update(token_id_16grams(trap["ids"], n=16, valid_mask=trap["valid_mask"]))
    # External decontamination checks BOTH valid_mask (full non-padded context including prompts/tools,
    # minus only exact static tokenizer chat_template boilerplate) AND score_mask (zero exclusions)
    # on ranked tiers (tier != 2; diagnostic calib_trap is whitelisted from external refs).
    ranked_scored_ngs: set[int] = set()
    ranked_valid_ngs: set[int] = set()
    for sl in SLICES:
        ids = bundles[sl]["ids"]
        vm = bundles[sl]["valid_mask"]
        sm = bundles[sl]["score_mask"]
        sm_int = _mask_static_template_spans(ids, sm)
        tids = bundles[sl]["tier_ids"]
        if bool((tids == 0).any()):
            pub_ngs.update(token_id_16grams(ids[tids == 0], n=16, valid_mask=sm_int[tids == 0]))
        if bool((tids == 1).any()):
            priv_ngs.update(token_id_16grams(ids[tids == 1], n=16, valid_mask=sm_int[tids == 1]))
        if bool((tids == 2).any()):
            trap_ngs.update(token_id_16grams(ids[tids == 2], n=16, valid_mask=sm_int[tids == 2]))
        ranked_m = tids != 2
        if bool(ranked_m.any()):
            ranked_scored_ngs.update(token_id_16grams(ids[ranked_m], n=16, valid_mask=sm[ranked_m]))
            vm_content = _mask_static_template_spans(ids[ranked_m], vm[ranked_m])
            ranked_valid_ngs.update(token_id_16grams(ids[ranked_m], n=16, valid_mask=vm_content))

    internal_tok_overlap: dict[str, int] = {
        "fast_vs_full_extension_16grams": len(fast_ngs & ext_ngs),
        "fast_vs_long_32k_16grams": len(fast_ngs & long_ngs),
        "full_extension_vs_long_32k_16grams": len(ext_ngs & long_ngs),
        "public_vs_private_vault_16grams": len(pub_ngs & priv_ngs),
    }
    if trap_ngs:
        internal_tok_overlap["calib_trap_vs_ranked_context_16grams"] = len(trap_ngs & ranked_valid_ngs)
        internal_tok_overlap["calib_trap_vs_public_16grams"] = len(trap_ngs & pub_ngs)
        internal_tok_overlap["calib_trap_vs_private_vault_16grams"] = len(trap_ngs & priv_ngs)

    # 7. External exact token-ID 16-gram check against ALL ref .npy / .pt arrays (valid_mask + score_mask).
    ext_tok_audit: dict[str, dict[str, int]] = {}
    missing_or_empty_refs: list[str] = [f"discovery:{e}" for e in (discovery_errors or [])]

    if not allow_missing_refs:
        if not ref_token_arrays and not ref_pt_files:
            missing_or_empty_refs.append("no_external_token_refs_provided")
        if require_npy_refs and not ref_token_arrays:
            missing_or_empty_refs.append("no_external_npy_token_refs_provided")
        if require_pt_refs and not ref_pt_files:
            missing_or_empty_refs.append("no_external_pt_token_refs_provided")

    audited_npy_name_hashes: set[str] = set()
    if ref_token_arrays:
        for label, p in sorted(ref_token_arrays.items()):
            p = Path(p)
            if not p.exists():
                missing_or_empty_refs.append(f"{label}:missing:{p}")
                continue
            try:
                ref_arr = np.load(p)
                ref_ngs = token_id_16grams(ref_arr, n=16)
            except Exception as exc:
                missing_or_empty_refs.append(f"{label}:unreadable:{p}:{type(exc).__name__}:{exc}")
                continue
            if not ref_ngs:
                missing_or_empty_refs.append(f"{label}:empty_0_16grams")
            else:
                audited_npy_name_hashes.add(filename_sha256(p.name))
            ov_valid = len(ranked_valid_ngs & ref_ngs)
            ov_scored = len(ranked_scored_ngs & ref_ngs)
            ext_tok_audit[label] = {
                "ref_tokens": int(ref_arr.size),
                "ref_16grams": len(ref_ngs),
                "overlap_16grams": max(ov_valid, ov_scored),
                "valid_mask_overlap_16grams": ov_valid,
                "scored_mask_overlap_16grams": ov_scored,
            }

    if not allow_missing_refs and required_ref_name_sha256s:
        for req_h in required_ref_name_sha256s:
            if req_h not in audited_npy_name_hashes:
                missing_or_empty_refs.append(f"missing_required_ref_name_sha256:{req_h}")

    if ref_pt_files:
        import torch

        for label, p in sorted(ref_pt_files.items()):
            p = Path(p)
            if not p.exists():
                missing_or_empty_refs.append(f"{label}:missing:{p}")
                continue
            try:
                obj = torch.load(p, map_location="cpu", weights_only=False)
                ref_ngs = set()
                ref_toks = 0
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(v, torch.Tensor) and "ids" in k:
                            arr = v.numpy()
                            ref_toks += int(arr.size)
                            ref_ngs.update(token_id_16grams(arr, n=16))
                elif isinstance(obj, torch.Tensor):
                    arr = obj.numpy()
                    ref_toks = int(arr.size)
                    ref_ngs = token_id_16grams(arr, n=16)
            except Exception as exc:
                missing_or_empty_refs.append(f"{label}:unreadable:{p}:{type(exc).__name__}:{exc}")
                continue
            if not ref_ngs:
                missing_or_empty_refs.append(f"{label}:empty_0_16grams")
            ov_valid = len(ranked_valid_ngs & ref_ngs)
            ov_scored = len(ranked_scored_ngs & ref_ngs)
            ext_tok_audit[label] = {
                "ref_tokens": ref_toks,
                "ref_16grams": len(ref_ngs),
                "overlap_16grams": max(ov_valid, ov_scored),
                "valid_mask_overlap_16grams": ov_valid,
                "scored_mask_overlap_16grams": ov_scored,
            }

    size_gates = {
        "full_release_ge_1m_tokens": actual_totals["full_release_total_tokens"] >= 1_000_000,
        "fast_core_250k_to_400k_tokens": 250_000 <= actual_totals["fast_core_tokens"] <= 400_000,
        "long_32k_ge_8_docs_256k_tokens": long_ids.shape[0] >= 8 and long_ids.shape[1] >= 32768 and long_ids.size >= 262_144,
    }
    refs_ok = True if allow_missing_refs else (len(missing_or_empty_refs) == 0 and len(ext_tok_audit) > 0)
    passed = (
        len(integrity_errors) == 0
        and all(size_gates.values())
        and sum(internal_tok_overlap.values()) == 0
        and sum(v["overlap_16grams"] for v in ext_tok_audit.values()) == 0
        and refs_ok
    )
    return {
        "model_label": manifest.get("model_label"),
        "verified_files": verified_file_count,
        "integrity_errors_count": len(integrity_errors),
        "integrity_errors_sample": integrity_errors[:20],
        "totals": actual_totals,
        "size_gates": size_gates,
        "internal_token_id_16gram_overlap": internal_tok_overlap,
        "external_token_id_16gram_audit": ext_tok_audit,
        "missing_or_empty_refs": missing_or_empty_refs,
        "passed": passed,
    }


def _parse_packed_specs(raw_specs: list[str] | None) -> tuple[list[tuple[str, Path]], list[str]]:
    out: list[tuple[str, Path]] = []
    errs: list[str] = []
    for item in raw_specs or []:
        if "=" not in item:
            errs.append(f"--packed expects <label>=<dir>, got {item!r}")
            continue
        lbl, p_str = item.split("=", 1)
        lbl = lbl.strip()
        p = Path(p_str.strip())
        if not lbl:
            errs.append(f"--packed empty label in {item!r}")
            continue
        out.append((lbl, p))
    return out, errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument(
        "--packed",
        action="append",
        default=[],
        metavar="LABEL=DIR",
        help="Repeatable generic packed model directory to audit (e.g. --packed my-model=/path/to/packed)",
    )
    ap.add_argument("--packed-qwen4", type=Path, default=None)
    ap.add_argument("--packed-ds41", type=Path, default=None)
    ap.add_argument("--packed-glm53", type=Path, default=None)
    ap.add_argument("--ref-inventory", type=Path, default=None, help="Path to external reference inventory JSON")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw-only", action="store_true", help="Explicitly audit raw corpus without packed model dirs")
    ap.add_argument(
        "--allow-missing-refs",
        action="store_true",
        help="Explicitly allow missing local external reference paths (offline/CI mode only)",
    )
    args = ap.parse_args()

    refs = discover_reference_inventory(ref_inventory_path=args.ref_inventory)
    raw_report = audit_raw_corpus(args.corpus, refs, allow_missing_refs=args.allow_missing_refs)
    raw_doc_index = raw_report.pop("_raw_doc_index", None)

    packed_reports: dict[str, Any] = {}
    cli_errors: list[str] = []
    models_refs = refs.get("models") or {}

    def _audit_one(model_label: str, pdir: Path, flag_name: str) -> None:
        if not pdir.exists():
            cli_errors.append(f"{flag_name} path does not exist: {pdir}")
            return
        mref = models_refs.get(model_label) or {}
        packed_reports[model_label] = audit_packed_model(
            pdir,
            ref_token_arrays=mref.get("ref_npys"),
            ref_pt_files=mref.get("ref_pts"),
            raw_doc_index=raw_doc_index,
            allow_missing_refs=args.allow_missing_refs,
            expected_model_label=model_label,
            expected_tokenizer_dir=mref.get("tokenizer_dir"),
            discovery_errors=mref.get("discovery_errors"),
            require_npy_refs=True,
            require_pt_refs=bool(mref.get("ref_pts")),
            required_ref_name_sha256s=mref.get("required_npy_name_sha256s"),
        )

    generic_specs, parse_errs = _parse_packed_specs(args.packed)
    cli_errors.extend(parse_errs)

    if generic_specs:
        for lbl, pdir in generic_specs:
            _audit_one(lbl, pdir, f"--packed {lbl}")
        expected_packed_count = len(generic_specs)
    else:
        if args.packed_qwen4 is not None:
            _audit_one("qwen4-35b-a3b", args.packed_qwen4, "--packed-qwen4")
        elif not args.raw_only:
            cli_errors.append("--packed-qwen4 (or --packed <label>=<dir>) is required unless --raw-only is passed")

        if args.packed_ds41 is not None:
            _audit_one("deepseek-v4.1-flash-1214", args.packed_ds41, "--packed-ds41")
        elif not args.raw_only:
            cli_errors.append("--packed-ds41 (or --packed <label>=<dir>) is required unless --raw-only is passed")

        if args.packed_glm53 is not None:
            _audit_one("glm-5.3-flash", args.packed_glm53, "--packed-glm53")

        expected_packed_count = 2 + (1 if args.packed_glm53 is not None else 0)

    all_passed = (
        len(cli_errors) == 0
        and raw_report["passed"]
        and (args.raw_only or (len(packed_reports) == expected_packed_count and all(r["passed"] for r in packed_reports.values())))
    )
    receipt = {
        "passed": all_passed,
        "cli_errors": cli_errors,
        "raw_corpus_audit": raw_report,
        "packed_model_audits": packed_reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "passed": all_passed,
        "cli_errors": cli_errors,
        "raw_passed": raw_report["passed"],
        "packed_passed": {k: v["passed"] for k, v in packed_reports.items()},
    }, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
