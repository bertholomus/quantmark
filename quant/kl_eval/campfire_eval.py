#!/usr/bin/env python3
"""QuantMark Campfire Eval Mode v1: distributed public + procedural KL evaluation coordinator.

Models Campfire's unmodified `mode: "batch"` D1 control plane (`campfire/migrations/0018_runs.sql`
+ `campfire/migrations/0025_run_dense.sql` for `held_at`/`hold_reason`) with zero D1 schema
migrations while keeping coordinator-only metadata and `private_vault` airgap enforcement in
separate coordinator state:

  - `private_vault` (50% held-out tier) is NEVER sharded, uploaded, dispatched, written to gold
    references, or aggregated by Campfire Eval Mode. Canonical `tier_id_map` (`public=0`,
    `private_vault=1`) is strictly enforced, conflicting tier/domain maps are rejected outright,
    and mixed-pack export plus `create_run()` registration require an independent public-only
    pack or pinned public row/hash binding.
  - Deterministic 10-15% quorum selection (`quorum_required = 2`, DB-enforced anti-self-quorum;
    100% `quorum_required = 2` for `bf16_teacher_capture`; v1 initial quorum bounded to 1 or 2,
    max 3 after split) verifies candidate top-1 token digests (`top1_sha256` + `top1_row_hashes` +
    `spot_top1_ids`) and per-row KL / top-1 rate parity.
  - Same-hardware digest mismatches never take the cross-hardware tolerant path.
  - 2-way quorum splits hold both leases, keep `run_units.state = 'open'`, and raise
    `quorum_required = 3` for a 3rd distinct contributor tie-breaker. On a unique agreeing pair
    among 3 submissions, D1 `quorum_required` is lowered to `2` FIRST (closing any claim window),
    the outlier is rejected with a once-per-lease strike, and the 2 agreeing leases are accepted
    (transitioning `run_units.state = 'done'` per Campfire `runs.ts` batch completion rules).
    Ambiguous non-transitive tie-breaks (2 agreeing pairs, no unique outlier) and 3-way total
    splits disable `run_units.state = 'disabled'` FIRST before cancelling or rejecting leases.
  - Accepted public shards aggregate into a `compare_kl.py`-compatible JSON artifact plus unified
    model and contributor leaderboards, enforcing exact unit and row completeness.

Usage:
  python3 quant/kl_eval/campfire_eval.py shard --packed-dir DIR --public-pack-dir PUB_DIR --slice fast_core --run-id RUN --out STORE
  python3 quant/kl_eval/campfire_eval.py aggregate --db eval.sqlite --store STORE --run-id RUN --out-kl kl.json --out-leaderboard lb.json
  python3 quant/kl_eval/campfire_eval.py demo-e2e --seed 101 --out ./campfire_eval_demo
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import math
import re
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from quant.kl_eval.schema import (
        CORPUS_VERSION,
        DOMAINS,
        DOMAIN_TO_ID,
        ID_TO_DOMAIN,
        ID_TO_TIER,
        POS_BUCKET_NAMES,
        TIER_TO_ID,
    )
else:
    from .schema import (
        CORPUS_VERSION,
        DOMAINS,
        DOMAIN_TO_ID,
        ID_TO_DOMAIN,
        ID_TO_TIER,
        POS_BUCKET_NAMES,
        TIER_TO_ID,
    )

EVAL_MODE_VERSION = "campfire-eval-v1"
GOLD_FORMAT_VERSION = "quantmark-gold-v1"
PUBLIC_TIER_ID = TIER_TO_ID["public"]
PRIVATE_VAULT_TIER_ID = TIER_TO_ID["private_vault"]
VALID_SHARD_SLICES: tuple[str, ...] = ("fast_core", "full_extension", "full_standard", "long_32k")
DEFAULT_QUORUM_RATE = 0.15
MIN_QUORUM_RATE = 0.10
MAX_QUORUM_RATE = 1.00
DEFAULT_SPOT_POSITIONS = 256
DEFAULT_STRIKE_THRESHOLD = 3
DEFAULT_KL_ATOL = 1e-3
DEFAULT_KL_RTOL = 0.02
DEFAULT_MIN_SPOT_TOP1_AGREEMENT = 0.98
DEFAULT_TOP1_RATE_TOL = 0.01
EXACT_DIGEST_TOP1_RATE_TOL = 1e-6
DEFAULT_TAIL_MASS_TOL = 0.003
_PUBLIC_CONTENT_HASH_FIELDS: tuple[str, ...] = (
    "public_ids_sha256",
    "public_domain_ids_sha256",
    "public_valid_mask_sha256",
    "public_score_mask_sha256",
    "public_pos_buckets_sha256",
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_PROB_EPS = 1e-12


def _normalize_topk_and_tail(
    lp: np.ndarray,
    *,
    tail_mass: np.ndarray | None = None,
    tail_logprob: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize top-K logprobs and residual tail mass in FP64 without clamping deep negative logprobs.

    A zero residual has log probability -inf unless an explicit finite log survived underflow.
    """
    lp64 = np.asarray(lp, dtype=np.float64)
    prob = np.exp(lp64)
    mass = np.sum(prob, axis=1)
    if tail_logprob is not None:
        log_tail = np.asarray(tail_logprob, dtype=np.float64)
        tail = np.exp(log_tail)
        if tail_mass is not None and not np.allclose(tail, tail_mass, rtol=.001, atol=1e-8):
            raise ValueError("tail_mass and tail_logprob disagree")
        if not np.allclose(mass + tail, 1., atol=DEFAULT_TAIL_MASS_TOL, rtol=0):
            raise ValueError("tail_mass inconsistent with top-K mass")
    else:
        if tail_mass is None:
            if np.any(mass > 1.0 + DEFAULT_TAIL_MASS_TOL):
                raise ValueError("top-K probabilities exceed unit mass")
            tail = np.maximum(1. - mass, 0.)
        else:
            tail = np.asarray(tail_mass, dtype=np.float64)
            if not np.all(np.isfinite(tail)) or np.any(tail < 0.0):
                raise ValueError("tail_mass must be finite and >= 0")
            if not np.allclose(mass + tail, 1., atol=DEFAULT_TAIL_MASS_TOL, rtol=0):
                raise ValueError("tail_mass inconsistent with top-K mass")
        with np.errstate(divide="ignore"):
            log_tail = np.log(tail)
    total = mass + tail
    if not np.all(np.isfinite(total)) or np.any(total <= 0.0):
        raise ValueError("total probability mass must be finite and > 0")
    log_total = np.log(total)
    return prob / total[:, None], lp64 - log_total[:, None], tail / total, log_tail - log_total


def _lumped_kl(prob, lp, tail, log_tail, other_lp, other_tail, *, allow_divergent: bool = False):
    # Mask *before* subtraction to avoid 0.0 * inf -> NaN or -inf - -inf for equal zero supports.
    prob = np.asarray(prob, dtype=np.float64)
    lp = np.asarray(lp, dtype=np.float64)
    tail = np.asarray(tail, dtype=np.float64)
    log_tail = np.asarray(log_tail, dtype=np.float64)
    other_lp = np.asarray(other_lp, dtype=np.float64)
    other_tail = np.asarray(other_tail, dtype=np.float64)
    nz_p = prob > 0.0
    if not allow_divergent and np.any(nz_p & ~np.isfinite(other_lp)):
        raise ValueError("Divergent KL: positive mass against zero support")
    diff = np.zeros_like(prob, dtype=np.float64)
    diff[nz_p] = prob[nz_p] * (lp[nz_p] - other_lp[nz_p])
    kl = np.sum(diff, axis=1)
    nz_t = tail > 0.0
    if not allow_divergent and np.any(nz_t & ~np.isfinite(other_tail)):
        raise ValueError("Divergent KL: positive mass against zero support")
    kl[nz_t] += tail[nz_t] * (log_tail[nz_t] - other_tail[nz_t])
    if not allow_divergent and not np.isfinite(kl).all():
        raise ValueError("Divergent KL: positive mass against zero support")
    return np.where(np.isfinite(kl), np.maximum(kl, 0.0), kl)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _validate_hex64(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.match(value):
        raise ValueError(f"{label} must be a 64-char lowercase hex SHA-256 digest, got {value!r}")
    return value


def _safe_store_path(store_dir: Path, rel_key: str, label: str) -> Path:
    if not isinstance(rel_key, str) or not rel_key or rel_key.startswith("/") or ".." in Path(rel_key).parts:
        raise ValueError(f"{label}: unsafe relative key {rel_key!r}")
    root = store_dir.resolve()
    target = (store_dir / rel_key).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label}: key {rel_key!r} escapes store_dir") from exc
    return target


def _assert_public_only_tier_ids(tier_ids: np.ndarray, context: str) -> None:
    arr = np.asarray(tier_ids, dtype=np.int8)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{context}: tier_ids must be a non-empty 1D array")
    bad = np.flatnonzero(arr != PUBLIC_TIER_ID)
    if len(bad) > 0:
        raise ValueError(
            f"{context}: private_vault airgap violation: found {len(bad)} non-public row(s) "
            f"(first tier_id={int(arr[int(bad[0])])}); Campfire Eval Mode only accepts public rows"
        )


def _assert_public_only_tiers(tiers: list[str], context: str) -> None:
    if not tiers:
        raise ValueError(f"{context}: tiers list must be non-empty")
    bad = [t for t in tiers if t != "public"]
    if bad:
        raise ValueError(
            f"{context}: private_vault airgap violation: found non-public tier {bad[0]!r}; "
            "private_vault rows are strictly internal and forbidden on Campfire"
        )


def compute_top1_digest(top1_ids: np.ndarray) -> str:
    """Canonical SHA-256 over little-endian int32 argmax token IDs for all scored positions."""
    arr = np.ascontiguousarray(np.asarray(top1_ids, dtype="<i4"))
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"top1_ids must be a non-empty 1D array, got shape {arr.shape}")
    return _sha256_bytes(arr.tobytes())


def select_spot_positions(n_scored: int, run_id: str, unit_id: int, max_spots: int = DEFAULT_SPOT_POSITIONS) -> np.ndarray:
    """Deterministically select sorted spot-check indices within [0, n_scored)."""
    if n_scored <= 0:
        raise ValueError(f"n_scored must be > 0, got {n_scored}")
    if max_spots <= 0:
        raise ValueError(f"max_spots must be > 0, got {max_spots}")
    if n_scored <= max_spots:
        return np.arange(n_scored, dtype=np.int32)
    seed_bytes = hashlib.sha256(f"{run_id}:spot:{unit_id}:{n_scored}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    chosen = rng.choice(n_scored, size=max_spots, replace=False)
    chosen.sort()
    return chosen.astype(np.int32)


def select_quorum_unit_ids(
    num_units: int,
    run_id: str,
    quorum_rate: float = DEFAULT_QUORUM_RATE,
    *,
    secret: str | None = None,
) -> set[int]:
    """Deterministically select ceil(quorum_rate * num_units) unit IDs for 2x quorum verification.

    When `secret` is supplied (coordinator-only salt, Audit 3 P0-3), uses HMAC-SHA256 so workers
    cannot predict which unit_ids are audited vs single-worker from the public `run_id`.
    """
    if num_units <= 0:
        raise ValueError(f"num_units must be > 0, got {num_units}")
    if not (MIN_QUORUM_RATE <= quorum_rate <= MAX_QUORUM_RATE):
        raise ValueError(
            f"quorum_rate must be in [{MIN_QUORUM_RATE}, {MAX_QUORUM_RATE}] for Campfire Eval Mode v1, got {quorum_rate}"
        )
    k = min(num_units, max(1, math.ceil(num_units * quorum_rate)))
    if secret is not None:
        key_bytes = secret.encode("utf-8")
        ranked = sorted(
            range(num_units),
            key=lambda uid: (
                hmac.new(key_bytes, f"{run_id}:quorum:{uid}".encode("utf-8"), hashlib.sha256).hexdigest(),
                uid,
            ),
        )
    else:
        ranked = sorted(
            range(num_units),
            key=lambda uid: (hashlib.sha256(f"{run_id}:quorum:{uid}".encode("utf-8")).hexdigest(), uid),
        )
    return set(ranked[:k])


def _resolve_pack_maps(manifest: dict[str, Any], packed_dir: Path) -> tuple[int, int | None, dict[int, str], dict[int, str]]:
    """Enforce canonical `tier_id_map` (`public=0`, `private_vault=1`) and `domain_id_map` from `pack_manifest.json`."""
    raw_tier_map = manifest.get("tier_id_map")
    if not isinstance(raw_tier_map, dict) or not raw_tier_map:
        raise ValueError(f"{packed_dir}/pack_manifest.json missing non-empty 'tier_id_map'")
    id_to_tier: dict[int, str] = {}
    for tname, tid in raw_tier_map.items():
        if not isinstance(tname, str) or tname not in TIER_TO_ID:
            raise ValueError(
                f"{packed_dir}/pack_manifest.json has unknown tier {tname!r} in tier_id_map "
                f"(expected canonical {TIER_TO_ID!r})"
            )
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise ValueError(f"{packed_dir}/pack_manifest.json has non-integer tier_id {tid!r} for {tname!r}")
        if tid != TIER_TO_ID[tname]:
            raise ValueError(
                f"{packed_dir}/pack_manifest.json has conflicting tier_id_map entry {tname!r}={tid} "
                f"(canonical schema requires {tname!r}={TIER_TO_ID[tname]})"
            )
        id_to_tier[tid] = tname
    if "public" not in raw_tier_map:
        raise ValueError(f"{packed_dir}/pack_manifest.json tier_id_map missing 'public' tier")
    public_tid = PUBLIC_TIER_ID
    private_tid = PRIVATE_VAULT_TIER_ID if "private_vault" in raw_tier_map else None

    if "tiers" in manifest:
        tiers_list = manifest["tiers"]
        if not isinstance(tiers_list, list) or not all(isinstance(t, str) for t in tiers_list):
            raise ValueError(f"{packed_dir}/pack_manifest.json 'tiers' must be a list of strings")
        if "public" not in tiers_list:
            raise ValueError(
                f"{packed_dir}/pack_manifest.json tiers={tiers_list!r} does not include 'public'; "
                "refusing to shard private_vault-only pack for Campfire"
            )
        for t in tiers_list:
            if t not in TIER_TO_ID or t not in raw_tier_map:
                raise ValueError(f"{packed_dir}/pack_manifest.json lists tier {t!r} absent from canonical tier_id_map")

    raw_domain_map = manifest.get("domain_id_map")
    if raw_domain_map is None:
        id_to_domain = dict(ID_TO_DOMAIN)
    else:
        if not isinstance(raw_domain_map, dict) or not raw_domain_map:
            raise ValueError(f"{packed_dir}/pack_manifest.json has invalid 'domain_id_map'")
        id_to_domain = {}
        for dname, did in raw_domain_map.items():
            if not isinstance(dname, str) or dname not in DOMAIN_TO_ID:
                raise ValueError(f"{packed_dir}/pack_manifest.json has unknown domain {dname!r} in domain_id_map")
            if isinstance(did, bool) or not isinstance(did, int):
                raise ValueError(f"{packed_dir}/pack_manifest.json has non-integer domain_id {did!r} for {dname!r}")
            if did != DOMAIN_TO_ID[dname]:
                raise ValueError(
                    f"{packed_dir}/pack_manifest.json has conflicting domain_id_map entry {dname!r}={did} "
                    f"(canonical schema requires {dname!r}={DOMAIN_TO_ID[dname]})"
                )
            id_to_domain[did] = dname

    return public_tid, private_tid, id_to_tier, id_to_domain


def _load_verified_packed_slice(
    packed_dir: Path,
    slice_name: str,
    *,
    expected_pack_manifest_sha256: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str, dict[str, str]]:
    """Load and SHA-256 verify packed arrays for `slice_name` from `packed_dir`."""
    if slice_name not in VALID_SHARD_SLICES:
        raise ValueError(f"Unsupported slice {slice_name!r}; expected one of {list(VALID_SHARD_SLICES)}")
    manifest_fp = packed_dir / "pack_manifest.json"
    if not manifest_fp.exists():
        raise ValueError(f"Missing pack_manifest.json under {packed_dir}")
    manifest_sha = _sha256_file(manifest_fp)
    if expected_pack_manifest_sha256 is not None:
        exp_msha = _validate_hex64(expected_pack_manifest_sha256, "expected_pack_manifest_sha256")
        if manifest_sha != exp_msha:
            raise ValueError(
                f"{packed_dir}/pack_manifest.json SHA-256 mismatch ({manifest_sha} != {exp_msha})"
            )
    manifest = json.loads(manifest_fp.read_text(encoding="utf-8"))
    raw_files = manifest.get("files")
    if not isinstance(raw_files, dict):
        raise ValueError(f"{packed_dir}/pack_manifest.json missing 'files' dict")
    # Real pack_corpus.py nests files under manifest["files"][slice_name][fname].
    slice_files = raw_files.get(slice_name)
    if not isinstance(slice_files, dict):
        raise ValueError(f"{packed_dir}/pack_manifest.json missing files[{slice_name!r}] entry")

    arrs: dict[str, np.ndarray] = {}
    slice_file_hashes: dict[str, str] = {}
    for suffix, expected_dtype in (
        ("ids", np.int32),
        ("valid_mask", np.bool_),
        ("score_mask", np.bool_),
        ("domain_ids", np.int16),
        ("tier_ids", np.int8),
        ("pos_buckets", np.int8),
    ):
        fname = f"{slice_name}_{suffix}.npy"
        fp = packed_dir / fname
        if not fp.exists():
            raise ValueError(f"Missing packed file {fp}")
        if fname not in slice_files or not isinstance(slice_files[fname], dict):
            raise ValueError(f"{packed_dir}/pack_manifest.json missing files[{slice_name!r}][{fname!r}]")
        meta = slice_files[fname]
        exp_sha = _validate_hex64(meta.get("sha256"), f"pack_manifest.files[{slice_name}][{fname}].sha256")
        actual_sha = _sha256_file(fp)
        if exp_sha != actual_sha:
            raise ValueError(f"{fname}: SHA-256 mismatch ({actual_sha} != {exp_sha})")
        if meta.get("bytes") is None or fp.stat().st_size != int(meta["bytes"]):
            raise ValueError(f"{fname}: byte size mismatch")
        arr = np.load(fp, allow_pickle=False)
        if arr.dtype != expected_dtype:
            raise ValueError(f"{fname}: dtype {arr.dtype} != {expected_dtype}")
        if meta.get("shape") is not None and list(arr.shape) != [int(x) for x in meta["shape"]]:
            raise ValueError(f"{fname}: shape {list(arr.shape)} != manifest {meta['shape']}")
        if meta.get("dtype") is not None and str(arr.dtype) != str(meta["dtype"]):
            raise ValueError(f"{fname}: dtype {arr.dtype} != manifest {meta['dtype']}")
        arrs[suffix] = arr
        slice_file_hashes[fname] = actual_sha

    n_rows = int(arrs["ids"].shape[0])
    if n_rows == 0:
        raise ValueError(f"{packed_dir}/{slice_name}: slice has 0 rows")
    seq_len = int(arrs["ids"].shape[1])
    if arrs["valid_mask"].shape != (n_rows, seq_len - 1):
        raise ValueError(f"{slice_name}: valid_mask shape mismatch")
    if arrs["score_mask"].shape != (n_rows, seq_len - 1):
        raise ValueError(f"{slice_name}: score_mask shape mismatch")
    if arrs["pos_buckets"].shape != (n_rows, seq_len - 1):
        raise ValueError(f"{slice_name}: pos_buckets shape mismatch")
    if arrs["domain_ids"].shape != (n_rows,) or arrs["tier_ids"].shape != (n_rows,):
        raise ValueError(f"{slice_name}: domain_ids or tier_ids shape mismatch")
    if bool(np.any(arrs["score_mask"] & ~arrs["valid_mask"])):
        raise ValueError(f"{slice_name}: score_mask has True positions where valid_mask is False")

    # Validate pos_buckets bounds [0, 3] and canonical single-doc / multi-doc positions (R3-A6)
    pb = arrs["pos_buckets"]
    if bool(np.any((pb < 0) | (pb > 3))):
        raise ValueError(f"{slice_name}: pos_buckets contains values outside canonical [0, 3]")
    from quant.kl_eval import pack_corpus as _pc

    has_doc_pos = (
        manifest.get("pack_mode") == "multi_doc"
        or f"{slice_name}_doc_ids.npy" in slice_files
        or f"{slice_name}_doc_local_pos.npy" in slice_files
    )
    if has_doc_pos:
        extra_bundle = dict(arrs)
        for opt_suffix in ("doc_ids", "doc_local_pos"):
            fname = f"{slice_name}_{opt_suffix}.npy"
            fp = packed_dir / fname
            if fname not in slice_files or not isinstance(slice_files[fname], dict) or not fp.exists():
                raise ValueError(f"{slice_name}: missing multi-doc position file {fname}")
            meta = slice_files[fname]
            exp_sha = _validate_hex64(meta.get("sha256"), f"pack_manifest.files[{slice_name}][{fname}].sha256")
            if _sha256_file(fp) != exp_sha or meta.get("bytes") is None or fp.stat().st_size != int(meta["bytes"]):
                raise ValueError(f"{fname}: SHA-256 or byte size mismatch")
            extra_bundle[opt_suffix] = np.load(fp, allow_pickle=False)
        _pc.validate_document_positions(extra_bundle)
    else:
        vm = arrs["valid_mask"]
        if vm.shape[1] > 1 and bool(np.any(~vm[:, :-1] & vm[:, 1:])):
            raise ValueError(f"{slice_name}: non-prefix valid_mask in single-doc pack")
        expected_pb = _pc.make_pos_buckets(n_rows, seq_len)
        if not np.array_equal(pb, expected_pb):
            raise ValueError(
                f"{slice_name}: pos_buckets does not match canonical single-doc positions for seq_len={seq_len}"
            )

    return arrs, manifest, manifest_sha, slice_file_hashes


def _extract_public_slice_from_pack(
    packed_dir: Path,
    slice_name: str,
    *,
    expected_pack_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Load, verify, and canonically extract ONLY public rows from a packed directory using `tier_id_map`."""
    arrs, pack_manifest, pack_manifest_sha, slice_file_hashes = _load_verified_packed_slice(
        packed_dir,
        slice_name,
        expected_pack_manifest_sha256=expected_pack_manifest_sha256,
    )
    public_tid, private_tid, id_to_tier, id_to_domain = _resolve_pack_maps(pack_manifest, packed_dir)

    tier_ids = arrs["tier_ids"]
    unknown_tiers = [int(t) for t in np.unique(tier_ids) if int(t) not in id_to_tier]
    if unknown_tiers:
        raise ValueError(f"{slice_name}: unknown tier_ids {unknown_tiers} not in pack_manifest.tier_id_map")

    pub_idx = np.flatnonzero(tier_ids == public_tid).astype(np.int32)
    excluded_non_public = int(len(tier_ids) - len(pub_idx))
    priv_count = int(np.sum(tier_ids == private_tid)) if private_tid is not None else excluded_non_public
    if len(pub_idx) == 0:
        raise ValueError(
            f"{packed_dir}/{slice_name}: 0 public rows found ({priv_count} private_vault / non-public rows rejected); "
            "refusing to shard private_vault rows for Campfire"
        )

    raw_pub_dom = arrs["domain_ids"][pub_idx]
    unknown_doms = [int(d) for d in np.unique(raw_pub_dom) if int(d) not in id_to_domain]
    if unknown_doms:
        raise ValueError(f"{slice_name}: unknown domain_ids {unknown_doms} not in pack_manifest.domain_id_map")

    # Select strictly canonical public rows (tier_id == 0); never relabel non-zero tier rows.
    pub_ids = np.ascontiguousarray(arrs["ids"][pub_idx], dtype=np.int32)
    pub_vm = np.ascontiguousarray(arrs["valid_mask"][pub_idx], dtype=np.bool_)
    pub_sm = np.ascontiguousarray(arrs["score_mask"][pub_idx], dtype=np.bool_)
    pub_dom = np.ascontiguousarray(raw_pub_dom, dtype=np.int16)
    pub_tier = np.ascontiguousarray(tier_ids[pub_idx], dtype=np.int8)
    pub_pb = np.ascontiguousarray(arrs["pos_buckets"][pub_idx], dtype=np.int8)
    _assert_public_only_tier_ids(pub_tier, f"_extract_public_slice_from_pack({slice_name})")

    zero_rows = np.flatnonzero(pub_sm.sum(axis=1) == 0)
    if len(zero_rows) > 0:
        raise ValueError(f"{slice_name}: public row {int(pub_idx[int(zero_rows[0])])} has 0 scored tokens")

    raw_tiers = pack_manifest.get("tiers")
    is_strict_public_manifest = isinstance(raw_tiers, list) and raw_tiers == ["public"]
    is_mixed_pack = bool(excluded_non_public > 0 or not is_strict_public_manifest)

    return {
        "pack_manifest": pack_manifest,
        "pack_manifest_sha256": pack_manifest_sha,
        "slice_files_sha256": slice_file_hashes,
        "is_mixed_pack": is_mixed_pack,
        "pub_idx": pub_idx,
        "pub_ids": pub_ids,
        "pub_vm": pub_vm,
        "pub_sm": pub_sm,
        "pub_dom": pub_dom,
        "pub_tier": pub_tier,
        "pub_pb": pub_pb,
        "excluded_non_public_rows": excluded_non_public,
        "private_vault_excluded_rows": priv_count,
        "public_row_indices_sha256": _sha256_bytes(np.ascontiguousarray(pub_idx, dtype="<i4").tobytes()),
        "public_ids_sha256": _sha256_bytes(np.ascontiguousarray(pub_ids, dtype="<i4").tobytes()),
        "public_domain_ids_sha256": _sha256_bytes(np.ascontiguousarray(pub_dom, dtype="<i2").tobytes()),
        "public_valid_mask_sha256": _sha256_bytes(np.ascontiguousarray(pub_vm, dtype=np.bool_).tobytes()),
        "public_score_mask_sha256": _sha256_bytes(np.ascontiguousarray(pub_sm, dtype=np.bool_).tobytes()),
        "public_pos_buckets_sha256": _sha256_bytes(np.ascontiguousarray(pub_pb, dtype=np.int8).tobytes()),
    }


def build_public_binding(
    public_packed_dir: Path,
    slice_name: str,
    *,
    expected_public_pack_sha256: str | None = None,
) -> dict[str, Any]:
    """Build an independent public-pack row/hash binding from a strictly public-only packed directory."""
    pub = _extract_public_slice_from_pack(
        public_packed_dir,
        slice_name,
        expected_pack_manifest_sha256=expected_public_pack_sha256,
    )
    if pub["is_mixed_pack"]:
        raise ValueError(
            f"{public_packed_dir}/{slice_name}: public_pack_dir must be strictly public-only "
            f"(found {pub['excluded_non_public_rows']} non-public row(s) or non-public tiers in pack_manifest.json)"
        )
    return {
        "slice": slice_name,
        "public_rows": int(len(pub["pub_idx"])),
        "public_pack_manifest_sha256": pub["pack_manifest_sha256"],
        "tokenizer_hash": _validate_hex64(pub["pack_manifest"].get("tokenizer_fingerprint_sha256"), "tokenizer_hash"),
        "public_ids_sha256": pub["public_ids_sha256"],
        "public_domain_ids_sha256": pub["public_domain_ids_sha256"],
        "public_valid_mask_sha256": pub["public_valid_mask_sha256"],
        "public_score_mask_sha256": pub["public_score_mask_sha256"],
        "public_pos_buckets_sha256": pub["public_pos_buckets_sha256"],
    }


def _load_and_validate_public_binding(
    public_binding: dict[str, Any] | Path,
    slice_name: str,
) -> dict[str, Any]:
    if isinstance(public_binding, (str, Path)):
        bp = Path(public_binding)
        if not bp.exists():
            raise ValueError(f"Missing public binding JSON file: {bp}")
        obj = json.loads(bp.read_text(encoding="utf-8"))
    elif isinstance(public_binding, dict):
        obj = dict(public_binding)
    else:
        raise ValueError("public_binding must be a dict or path to JSON")

    if not isinstance(obj, dict):
        raise ValueError("public_binding JSON must be an object")
    if obj.get("slice") != slice_name:
        raise ValueError(f"public_binding slice {obj.get('slice')!r} != expected {slice_name!r}")
    pub_rows = obj.get("public_rows")
    if isinstance(pub_rows, bool) or not isinstance(pub_rows, int) or pub_rows <= 0:
        raise ValueError(f"public_binding public_rows must be a positive int, got {pub_rows!r}")
    out: dict[str, Any] = {"slice": slice_name, "public_rows": int(pub_rows)}
    out["tokenizer_hash"] = _validate_hex64(obj.get("tokenizer_hash"), "tokenizer_hash")
    for field in _PUBLIC_CONTENT_HASH_FIELDS:
        out[field] = _validate_hex64(obj.get(field), f"public_binding.{field}")
    if obj.get("public_row_indices_sha256") is not None:
        out["public_row_indices_sha256"] = _validate_hex64(
            obj["public_row_indices_sha256"], "public_binding.public_row_indices_sha256"
        )
    if obj.get("public_pack_manifest_sha256") is not None:
        out["public_pack_manifest_sha256"] = _validate_hex64(
            obj["public_pack_manifest_sha256"], "public_binding.public_pack_manifest_sha256"
        )
    return out


def _resolve_independent_public_binding(
    *,
    slice_name: str,
    source_packed_dir: Path | None,
    public_pack_dir: Path | None,
    expected_public_pack_sha256: str | None,
    public_binding: dict[str, Any] | Path | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve and cross-validate independent public-pack / public-binding provenance inputs."""
    from_dir: dict[str, Any] | None = None
    if public_pack_dir is not None:
        if source_packed_dir is not None and public_pack_dir.resolve() == source_packed_dir.resolve():
            raise ValueError(
                "public_pack_dir must be an independent public-only pack directory, not the same packed_dir"
            )
        from_dir = build_public_binding(
            public_pack_dir,
            slice_name,
            expected_public_pack_sha256=expected_public_pack_sha256,
        )
    elif expected_public_pack_sha256 is not None and public_binding is None:
        raise ValueError("expected_public_pack_sha256 requires public_pack_dir or public_binding")

    from_obj: dict[str, Any] | None = None
    if public_binding is not None:
        from_obj = _load_and_validate_public_binding(public_binding, slice_name)
        if expected_public_pack_sha256 is not None:
            exp_sha = _validate_hex64(expected_public_pack_sha256, "expected_public_pack_sha256")
            if from_obj.get("public_pack_manifest_sha256") != exp_sha:
                raise ValueError(
                    f"public_binding.public_pack_manifest_sha256 ({from_obj.get('public_pack_manifest_sha256')}) "
                    f"!= expected ({exp_sha})"
                )

    if from_dir is not None and from_obj is not None:
        if from_dir["public_rows"] != from_obj["public_rows"]:
            raise ValueError("public_pack_dir and public_binding disagree on public_rows")
        for field in _PUBLIC_CONTENT_HASH_FIELDS:
            if from_dir[field] != from_obj[field]:
                raise ValueError(f"public_pack_dir and public_binding disagree on {field}")
        if (
            from_obj.get("public_pack_manifest_sha256") is not None
            and from_obj["public_pack_manifest_sha256"] != from_dir["public_pack_manifest_sha256"]
        ):
            raise ValueError("public_pack_dir and public_binding disagree on public_pack_manifest_sha256")
        merged = dict(from_dir)
        if "public_row_indices_sha256" in from_obj:
            merged["public_row_indices_sha256"] = from_obj["public_row_indices_sha256"]
        return merged, "public_pack_dir+public_binding"

    if from_dir is not None:
        return from_dir, "public_pack_dir"
    if from_obj is not None:
        return from_obj, "public_binding"
    return None, None


def _verify_against_public_binding(
    actual_public_rows: int,
    actual_hashes: dict[str, str],
    binding: dict[str, Any],
    context: str,
) -> None:
    if actual_public_rows != int(binding["public_rows"]):
        raise ValueError(
            f"{context}: public_rows ({actual_public_rows}) != independent public binding ({binding['public_rows']})"
        )
    for field in _PUBLIC_CONTENT_HASH_FIELDS:
        if actual_hashes.get(field) != binding[field]:
            raise ValueError(f"{context}: {field} disagrees with independent public-pack binding")
    if (
        binding.get("public_row_indices_sha256") is not None
        and actual_hashes.get("public_row_indices_sha256") != binding["public_row_indices_sha256"]
    ):
        raise ValueError(f"{context}: public_row_indices_sha256 disagrees with independent public-pack binding")


def _validate_unit_input_npz(
    store_dir: Path,
    unit_meta: dict[str, Any],
    *,
    expected_slice: str | None = None,
    expected_run_id: str | None = None,
) -> dict[str, np.ndarray]:
    """Fail-closed validator for an actual public `.npz` input unit on disk."""
    uid = int(unit_meta["unit_id"])
    if unit_meta.get("tier") != "public":
        raise ValueError(
            f"unit {uid}: private_vault airgap violation: unit_meta.tier={unit_meta.get('tier')!r}, expected 'public'"
        )
    unit_slice = str(unit_meta.get("slice", ""))
    if unit_slice not in VALID_SHARD_SLICES:
        raise ValueError(f"unit {uid}: unsupported slice {unit_slice!r}")
    if expected_slice is not None and unit_slice != expected_slice:
        raise ValueError(f"unit {uid}: slice {unit_slice!r} != expected {expected_slice!r}")

    input_key = str(unit_meta.get("input_key", ""))
    input_fp = _safe_store_path(store_dir, input_key, f"unit {uid} input_key")
    if not input_fp.exists():
        raise ValueError(f"unit {uid}: missing input shard file {input_fp}")
    exp_sha = _validate_hex64(unit_meta.get("input_sha256"), f"unit {uid} input_sha256")
    actual_sha = _sha256_file(input_fp)
    if actual_sha != exp_sha:
        raise ValueError(f"unit {uid}: input shard SHA-256 mismatch ({actual_sha} != {exp_sha})")
    if unit_meta.get("input_size") is not None and input_fp.stat().st_size != int(unit_meta["input_size"]):
        raise ValueError(f"unit {uid}: input shard byte size mismatch")

    required_keys = ("row_indices", "ids", "valid_mask", "score_mask", "domain_ids", "tier_ids", "pos_buckets", "spot_positions")
    with np.load(input_fp, allow_pickle=False) as z:
        missing = [k for k in required_keys if k not in z.files]
        if missing:
            raise ValueError(f"unit {uid}: input shard .npz missing keys {missing}")
        data = {k: z[k] for k in required_keys}

    if data["row_indices"].dtype != np.int32 or data["row_indices"].ndim != 1 or data["row_indices"].size == 0:
        raise ValueError(f"unit {uid}: row_indices must be non-empty 1D int32")
    n_rows = int(data["row_indices"].shape[0])
    if len(set(data["row_indices"].tolist())) != n_rows:
        raise ValueError(f"unit {uid}: duplicate row_indices inside input shard")
    if data["ids"].dtype != np.int32 or data["ids"].ndim != 2 or data["ids"].shape[0] != n_rows or data["ids"].shape[1] < 2:
        raise ValueError(f"unit {uid}: ids dtype/shape mismatch")
    seq_len = int(data["ids"].shape[1])
    if data["valid_mask"].dtype != np.bool_ or data["valid_mask"].shape != (n_rows, seq_len - 1):
        raise ValueError(f"unit {uid}: valid_mask dtype/shape mismatch")
    if data["score_mask"].dtype != np.bool_ or data["score_mask"].shape != (n_rows, seq_len - 1):
        raise ValueError(f"unit {uid}: score_mask dtype/shape mismatch")
    if data["pos_buckets"].dtype != np.int8 or data["pos_buckets"].shape != (n_rows, seq_len - 1):
        raise ValueError(f"unit {uid}: pos_buckets dtype/shape mismatch")
    if data["domain_ids"].dtype != np.int16 or data["domain_ids"].shape != (n_rows,):
        raise ValueError(f"unit {uid}: domain_ids dtype/shape mismatch")
    if data["tier_ids"].dtype != np.int8 or data["tier_ids"].shape != (n_rows,):
        raise ValueError(f"unit {uid}: tier_ids dtype/shape mismatch")
    if bool(np.any(data["score_mask"] & ~data["valid_mask"])):
        raise ValueError(f"unit {uid}: score_mask has True positions where valid_mask is False")
    _assert_public_only_tier_ids(data["tier_ids"], f"_validate_unit_input_npz(unit={uid})")

    exp_row_indices = [int(x) for x in unit_meta["row_indices"]]
    if data["row_indices"].tolist() != exp_row_indices:
        raise ValueError(f"unit {uid}: input .npz row_indices disagree with unit_meta")
    exp_row_ids = [f"{unit_slice}:{ri}" for ri in exp_row_indices]
    if unit_meta.get("row_ids") != exp_row_ids:
        raise ValueError(f"unit {uid}: unit_meta.row_ids disagree with row_indices/slice")

    actual_domains: list[str] = []
    for d in data["domain_ids"].tolist():
        if int(d) not in ID_TO_DOMAIN:
            raise ValueError(f"unit {uid}: unknown domain_id {int(d)} in input .npz")
        actual_domains.append(ID_TO_DOMAIN[int(d)])
    if unit_meta.get("row_domains") != actual_domains:
        raise ValueError(f"unit {uid}: input .npz domain_ids disagree with unit_meta.row_domains")

    actual_scored = [int(x) for x in data["score_mask"].sum(axis=1).tolist()]
    if any(c <= 0 for c in actual_scored):
        raise ValueError(f"unit {uid}: input .npz contains row with 0 scored tokens")
    if unit_meta.get("row_scored_tokens") != actual_scored:
        raise ValueError(f"unit {uid}: input .npz score_mask counts disagree with unit_meta.row_scored_tokens")
    n_scored = int(sum(actual_scored))
    if int(unit_meta.get("n_scored_tokens", -1)) != n_scored:
        raise ValueError(f"unit {uid}: unit_meta.n_scored_tokens ({unit_meta.get('n_scored_tokens')}) != {n_scored}")

    actual_bt: list[dict[str, int]] = []
    for m in range(n_rows):
        pb_m = data["pos_buckets"][m][data["score_mask"][m]]
        bt: dict[str, int] = {}
        for bid, bname in enumerate(POS_BUCKET_NAMES):
            cnt = int(np.sum(pb_m == bid))
            if cnt > 0:
                bt[bname] = cnt
        actual_bt.append(bt)
    if unit_meta.get("row_bucket_tokens") != actual_bt:
        raise ValueError(f"unit {uid}: input .npz pos_buckets disagree with unit_meta.row_bucket_tokens")

    spot = data["spot_positions"]
    if spot.dtype != np.int32 or spot.ndim != 1 or spot.size == 0:
        raise ValueError(f"unit {uid}: spot_positions must be non-empty 1D int32")
    if bool(np.any((spot < 0) | (spot >= n_scored))):
        raise ValueError(f"unit {uid}: spot_positions out of [0, {n_scored})")
    if spot.size > 1 and bool(np.any(np.diff(spot) <= 0)):
        raise ValueError(f"unit {uid}: spot_positions must be strictly increasing")
    if int(unit_meta.get("spot_positions_count", -1)) != int(spot.size):
        raise ValueError(f"unit {uid}: spot_positions_count mismatch")
    spot_sha = _sha256_bytes(np.ascontiguousarray(spot, dtype="<i4").tobytes())
    if unit_meta.get("spot_positions_sha256") != spot_sha:
        raise ValueError(f"unit {uid}: spot_positions_sha256 mismatch")
    if expected_run_id is not None:
        exp_spot = select_spot_positions(n_scored, expected_run_id, uid, max_spots=int(spot.size))
        if not np.array_equal(spot, exp_spot):
            raise ValueError(f"unit {uid}: spot_positions do not match deterministic run_id selection")

    return data


def shard_public_packed_dir(
    packed_dir: Path,
    slice_name: str,
    run_id: str,
    store_dir: Path,
    *,
    shard_rows: int = 10,
    quorum_rate: float | None = None,
    max_spots: int = DEFAULT_SPOT_POSITIONS,
    corpus_kind: str = "quantmark_public",
    procedural_seed: int | None = None,
    hardware_classes: list[str] | None = None,
    expected_pack_manifest_sha256: str | None = None,
    public_pack_dir: Path | None = None,
    expected_public_pack_sha256: str | None = None,
    public_binding: dict[str, Any] | Path | None = None,
    quorum_secret: str | None = None,
) -> dict[str, Any]:
    """Shard ONLY canonical public rows (`tier_id == 0`) into `.npz` work units.

    Strictly strips and audits any `private_vault` / non-public rows so they NEVER touch the
    Campfire store or leave internal infrastructure. Exporting ALWAYS requires provenance
    authorization: an independent public-pack binding (`public_pack_dir` or `public_binding`,
    mandatory for any mixed pack) OR an independently pinned `expected_pack_manifest_sha256`
    on a strictly public-only pack (`tiers == ["public"]`, zero non-public rows).
    """
    if shard_rows <= 0:
        raise ValueError(f"shard_rows must be > 0, got {shard_rows}")
    if corpus_kind not in ("quantmark_public", "quantmark_procedural", "bf16_teacher_capture"):
        raise ValueError(f"Unsupported corpus_kind {corpus_kind!r}")
    if corpus_kind == "quantmark_procedural" and (
        procedural_seed is None or isinstance(procedural_seed, bool) or procedural_seed < 0
    ):
        raise ValueError("quantmark_procedural requires a non-negative integer procedural_seed")

    if corpus_kind == "bf16_teacher_capture":
        if quorum_rate is None:
            effective_quorum_rate = 1.0
        else:
            if abs(float(quorum_rate) - 1.0) > 1e-12:
                raise ValueError(
                    f"bf16_teacher_capture requires quorum_rate=1.0 (quorum_required=2 on 100% of units), got {quorum_rate}"
                )
            effective_quorum_rate = 1.0
    else:
        effective_quorum_rate = DEFAULT_QUORUM_RATE if quorum_rate is None else float(quorum_rate)

    if hardware_classes is not None:
        if len(set(hardware_classes)) != len(hardware_classes) or any(not str(h).strip() for h in hardware_classes):
            raise ValueError(f"hardware_classes must contain unique non-empty strings, got {hardware_classes!r}")

    pub = _extract_public_slice_from_pack(
        packed_dir,
        slice_name,
        expected_pack_manifest_sha256=expected_pack_manifest_sha256,
    )
    indep_binding, binding_source = _resolve_independent_public_binding(
        slice_name=slice_name,
        source_packed_dir=packed_dir,
        public_pack_dir=public_pack_dir,
        expected_public_pack_sha256=expected_public_pack_sha256,
        public_binding=public_binding,
    )
    if pub["is_mixed_pack"] and indep_binding is None:
        raise ValueError(
            f"{packed_dir}/{slice_name}: mixed pack contains private_vault/non-public rows or lacks "
            "strictly public-only tiers=['public']; refusing to export without an independent public-pack "
            "row/hash binding (supply public_pack_dir or public_binding)"
        )
    if indep_binding is not None:
        _verify_against_public_binding(
            len(pub["pub_idx"]),
            pub,
            indep_binding,
            f"shard_public_packed_dir({packed_dir}/{slice_name})",
        )
    elif expected_pack_manifest_sha256 is not None:
        binding_source = "pinned_public_only_pack"
    else:
        raise ValueError(
            f"{packed_dir}/{slice_name}: refusing to export unpinned pack even though pack_manifest.json "
            "declares tiers=['public']; supply an independent public_binding / public_pack_dir OR pin the "
            "strictly public-only pack via expected_pack_manifest_sha256 (--expected-pack-sha256)"
        )
    pack_manifest = pub["pack_manifest"]
    pub_idx = pub["pub_idx"]
    pub_ids = pub["pub_ids"]
    pub_vm = pub["pub_vm"]
    pub_sm = pub["pub_sm"]
    pub_dom = pub["pub_dom"]
    pub_tier = pub["pub_tier"]
    pub_pb = pub["pub_pb"]

    tokenizer_hash = _validate_hex64(pack_manifest.get("tokenizer_fingerprint_sha256"), "tokenizer_hash")
    if indep_binding and indep_binding["tokenizer_hash"] != tokenizer_hash:
        raise ValueError("Public pack tokenizer mismatch")
    store_dir.mkdir(parents=True, exist_ok=True)
    if any(store_dir.iterdir()):
        raise ValueError("Campfire needs an empty run store")
    inputs_dir = store_dir / "inputs"
    inputs_dir.mkdir(exist_ok=False)
    (store_dir / "outputs").mkdir(parents=True, exist_ok=True)
    (store_dir / "gold_refs").mkdir(parents=True, exist_ok=True)

    # Partition public rows into deterministic disjoint units.
    n_pub = len(pub_idx)
    slices_ranges = [(start, min(start + shard_rows, n_pub)) for start in range(0, n_pub, shard_rows)]
    base_units = len(slices_ranges)
    hw_list = list(hardware_classes) if hardware_classes else [None]
    total_units = base_units * len(hw_list)
    quorum_ids = select_quorum_unit_ids(total_units, run_id, quorum_rate=effective_quorum_rate, secret=quorum_secret)
    if corpus_kind == "bf16_teacher_capture":
        quorum_ids = set(range(total_units))

    units_meta: list[dict[str, Any]] = []
    uid = 0
    for hw_class in hw_list:
        for start, end in slices_ranges:
            u_row_indices = pub_idx[start:end].astype(np.int32)
            u_ids = pub_ids[start:end]
            u_vm = pub_vm[start:end]
            u_sm = pub_sm[start:end]
            u_dom = pub_dom[start:end]
            u_tier = pub_tier[start:end]
            u_pb = pub_pb[start:end]
            _assert_public_only_tier_ids(u_tier, f"unit {uid}")

            n_scored_unit = int(u_sm.sum())
            spot_pos = select_spot_positions(n_scored_unit, run_id, uid, max_spots=max_spots)
            spot_pos_sha = _sha256_bytes(np.ascontiguousarray(spot_pos, dtype="<i4").tobytes())

            input_rel = f"inputs/u{uid:05d}.npz"
            input_fp = store_dir / input_rel
            np.savez(
                input_fp,
                row_indices=u_row_indices,
                ids=u_ids,
                valid_mask=u_vm,
                score_mask=u_sm,
                domain_ids=u_dom,
                tier_ids=u_tier,
                pos_buckets=u_pb,
                spot_positions=spot_pos,
            )
            input_sha = _sha256_file(input_fp)
            input_size = input_fp.stat().st_size

            row_ids = [f"{slice_name}:{int(ri)}" for ri in u_row_indices]
            row_domains = [ID_TO_DOMAIN[int(d)] for d in u_dom]
            row_scored = [int(x) for x in u_sm.sum(axis=1)]
            row_bucket_tokens: list[dict[str, int]] = []
            for m in range(len(u_row_indices)):
                pb_m = u_pb[m][u_sm[m]]
                bt: dict[str, int] = {}
                for bid, bname in enumerate(POS_BUCKET_NAMES):
                    cnt = int(np.sum(pb_m == bid))
                    if cnt > 0:
                        bt[bname] = cnt
                row_bucket_tokens.append(bt)

            q_req = 2 if (corpus_kind == "bf16_teacher_capture" or uid in quorum_ids) else 1
            umeta = {
                "unit_id": uid,
                "run_id": run_id,
                "tokenizer_hash": tokenizer_hash,
                "tier": "public",
                "slice": slice_name,
                "hardware_class": hw_class,
                "quorum_required": q_req,
                "input_key": input_rel,
                "input_sha256": input_sha,
                "input_size": input_size,
                "row_indices": [int(x) for x in u_row_indices],
                "row_ids": row_ids,
                "row_domains": row_domains,
                "row_scored_tokens": row_scored,
                "row_bucket_tokens": row_bucket_tokens,
                "n_scored_tokens": n_scored_unit,
                "spot_positions_count": int(len(spot_pos)),
                "spot_positions_sha256": spot_pos_sha,
            }
            _validate_unit_input_npz(store_dir, umeta, expected_slice=slice_name, expected_run_id=run_id)
            units_meta.append(umeta)
            uid += 1

    run_manifest = {
        "eval_mode_version": EVAL_MODE_VERSION,
        "corpus_version": CORPUS_VERSION,
        "run_id": run_id,
        "corpus_kind": corpus_kind,
        "procedural_seed": procedural_seed,
        "model_label": str(pack_manifest.get("model_label", "unknown")),
        "tokenizer_hash": tokenizer_hash,
        "slice": slice_name,
        "tier": "public",
        "private_vault_strictly_excluded": True,
        "private_vault_excluded_rows": int(pub["private_vault_excluded_rows"]),
        "excluded_non_public_rows": int(pub["excluded_non_public_rows"]),
        "public_rows": int(n_pub),
        "pack_manifest_sha256": pub["pack_manifest_sha256"],
        "public_binding_source": binding_source,
        "public_pack_manifest_sha256": (
            indep_binding.get("public_pack_manifest_sha256")
            if indep_binding is not None
            else pub["pack_manifest_sha256"]
        ),
        "slice_files_sha256": pub["slice_files_sha256"],
        "public_row_indices_sha256": pub["public_row_indices_sha256"],
        "public_ids_sha256": pub["public_ids_sha256"],
        "public_domain_ids_sha256": pub["public_domain_ids_sha256"],
        "public_score_mask_sha256": pub["public_score_mask_sha256"],
        "public_valid_mask_sha256": pub["public_valid_mask_sha256"],
        "public_pos_buckets_sha256": pub["public_pos_buckets_sha256"],
        "shard_rows": shard_rows,
        "quorum_rate": effective_quorum_rate,
        "quorum_salted": bool(quorum_secret is not None),
        "quorum_units": int(sum(1 for u in units_meta if u["quorum_required"] >= 2)),
        "total_units": len(units_meta),
        "hardware_classes": list(hardware_classes) if hardware_classes else [],
        "units": units_meta,
    }
    manifest_out = store_dir / "run_manifest.json"
    manifest_out.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return run_manifest


def _teacher_binding(meta):
    binding = {
        "teacher_id": meta.get("teacher_model_id"),
        "teacher_revision": meta.get("teacher_revision"),
        "teacher_dtype": meta.get("teacher_dtype"),
        "tokenizer_hash": _validate_hex64(meta.get("tokenizer_hash"), "tokenizer_hash"),
        "topk_k": meta.get("topk"),
    }
    if not all(isinstance(binding[k], str) and binding[k].strip()
               for k in ("teacher_id", "teacher_revision", "teacher_dtype")):
        raise ValueError("Incomplete teacher identity")
    if type(binding["topk_k"]) is not int or binding["topk_k"] <= 0:
        raise ValueError("Invalid teacher K")
    return binding


def _check_teacher(manifest, meta):
    binding = _teacher_binding(meta)
    if (manifest["tokenizer_hash"] != binding["tokenizer_hash"] or
            manifest["run_id"] != meta.get("run_id") or
            manifest.get("teacher_binding", binding) != binding):
        raise ValueError("Gold teacher binding mismatch")
    return binding


def _verification(quorum, total):
    return {"quorum_verified_units": quorum, "unverified_kl_units": total - quorum,
            "verification_level": "quorum" if quorum == total else ("mixed" if quorum else "spot_only")}


def write_gold_ref(
    store_dir: Path,
    unit_meta: dict[str, Any],
    *,
    teacher_model_id: str,
    teacher_revision: str,
    teacher_dtype: str,
    topk_ids: np.ndarray,
    topk_logprobs: np.ndarray,
    tail_mass: np.ndarray,
    tail_logprob: np.ndarray | None = None,
    teacher_entropy: np.ndarray | None = None,
    dtype: str = "fp32",
) -> dict[str, Any]:
    """Write and validate a compact binary gold reference `.gold.npz` + `.gold_meta.json`.

    Defaults to exact FP32 (`dtype="fp32"`) for `topk_logprobs`, `tail_mass`, and `tail_logprob`
    to eliminate FP16 tail-cliff underflow and the `"bf16"` metadata lie. Supports explicit
    `dtype="fp16"` for legacy tests; passing `dtype="bf16"` stores FP32 and labels `"fp32"`.
    """
    uid = int(unit_meta["unit_id"])
    # Enforce public-only unit tier and actual NPZ integrity BEFORE writing any gold reference files.
    if unit_meta.get("tier") != "public":
        raise ValueError(
            f"unit {uid}: private_vault airgap violation: refusing to write gold reference for tier={unit_meta.get('tier')!r}"
        )
    manifest = json.loads((store_dir / "run_manifest.json").read_bytes())
    if unit_meta != manifest["units"][uid] or "teacher_binding" in manifest:
        raise ValueError("Wrong run or gold already sealed")
    _validate_unit_input_npz(store_dir, unit_meta, expected_run_id=manifest["run_id"])

    row_indices = np.asarray(unit_meta["row_indices"], dtype=np.int32)
    scored_count = np.asarray(unit_meta["row_scored_tokens"], dtype=np.int32)
    n_scored = int(scored_count.sum())

    if dtype == "fp16":
        storage_dtype = np.float16
        meta_dtype = "fp16"
    elif dtype in ("fp32", "bf16"):
        storage_dtype = np.float32
        meta_dtype = "fp32"
    else:
        raise ValueError(f"unit {uid}: unsupported gold dtype {dtype!r}; expected 'fp32' or 'fp16'")

    ids_arr = np.asarray(topk_ids, dtype=np.int32)
    lp_arr = np.asarray(topk_logprobs, dtype=storage_dtype)
    tail_arr = np.asarray(tail_mass, dtype=storage_dtype)
    if ids_arr.ndim != 2 or ids_arr.shape[0] != n_scored or ids_arr.shape[1] < 1:
        raise ValueError(f"unit {uid}: topk_ids shape {ids_arr.shape} invalid for n_scored={n_scored}")
    if bool(np.any(ids_arr < 0)):
        raise ValueError(f"unit {uid}: topk_ids contains negative token IDs")
    if lp_arr.shape != ids_arr.shape:
        raise ValueError(f"unit {uid}: topk_logprobs shape {lp_arr.shape} != {ids_arr.shape}")
    if tail_arr.shape != (n_scored,):
        raise ValueError(f"unit {uid}: tail_mass shape {tail_arr.shape} != ({n_scored},)")

    if tail_logprob is not None:
        tlp_arr = np.asarray(tail_logprob, dtype=np.float32)
        if tlp_arr.shape != (n_scored,):
            raise ValueError(f"unit {uid}: tail_logprob shape {tlp_arr.shape} != ({n_scored},)")
    else:
        tm64 = np.maximum(np.asarray(tail_mass, dtype=np.float64), 0.0)
        with np.errstate(divide="ignore"):
            tlp_arr = np.log(tm64).astype(np.float32)

    top1_arr = np.ascontiguousarray(ids_arr[:, 0], dtype=np.int32)
    if teacher_entropy is None:
        probs_n, lp_n, tail_n, tail_lp_n = _normalize_topk_and_tail(
            lp_arr.astype(np.float64),
            tail_mass=tail_arr.astype(np.float64),
            tail_logprob=tlp_arr.astype(np.float64) if tail_logprob is not None else None,
        )
        tok_ent = -np.sum(np.where(probs_n > 0.0, probs_n * lp_n, 0.0), axis=1)
        tok_ent -= tail_n * np.where(tail_n > 0.0, tail_lp_n, 0.0)
        tok_ent = np.maximum(tok_ent, 0.0)
        ent_rows: list[float] = []
        off = 0
        for sc in scored_count:
            c = int(sc)
            ent_rows.append(float(np.mean(tok_ent[off : off + c])))
            off += c
        ent_arr = np.asarray(ent_rows, dtype=np.float32)
    else:
        ent_arr = np.asarray(teacher_entropy, dtype=np.float32)
        if ent_arr.shape != (len(row_indices),):
            raise ValueError(f"unit {uid}: teacher_entropy shape {ent_arr.shape} != ({len(row_indices)},)")

    gold_dir = store_dir / "gold_refs"
    gold_dir.mkdir(parents=True, exist_ok=True)
    gold_rel = f"gold_refs/u{uid:05d}.gold.npz"
    gold_fp = store_dir / gold_rel
    meta_fp = store_dir / f"gold_refs/u{uid:05d}.gold_meta.json"
    tmp_tag = uuid.uuid4().hex[:8]
    tmp_gold_fp = gold_dir / f".tmp_u{uid:05d}_{tmp_tag}.npz"
    tmp_meta_fp = gold_dir / f".tmp_u{uid:05d}_{tmp_tag}.json"

    try:
        np.savez(
            tmp_gold_fp,
            row_indices=row_indices,
            scored_count=scored_count,
            top1_ids=top1_arr,
            topk_ids=ids_arr,
            topk_logprobs=lp_arr,
            tail_mass=tail_arr,
            tail_logprob=tlp_arr,
            teacher_entropy=ent_arr,
        )
        gold_sha = _sha256_file(tmp_gold_fp)
        meta = {
            "format_version": GOLD_FORMAT_VERSION,
            "tier": "public",
            "unit_id": uid,
            "teacher_model_id": teacher_model_id,
            "teacher_dtype": teacher_dtype,
            "tokenizer_hash": unit_meta["tokenizer_hash"],
            "run_id": unit_meta["run_id"],
            "teacher_revision": teacher_revision,
            "dtype": meta_dtype,
            "topk": int(ids_arr.shape[1]),
            "n_rows": int(len(row_indices)),
            "n_scored_tokens": n_scored,
            "input_shard_sha256": unit_meta["input_sha256"],
            "gold_key": gold_rel,
            "gold_sha256": gold_sha,
            "gold_top1_sha256": compute_top1_digest(top1_arr),
        }
        tmp_meta_fp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Validate temp gold pack BEFORE committing to final paths so corrupt writes never clobber disk.
        _validate_gold_files(tmp_gold_fp, tmp_meta_fp, unit_meta, expected_gold_sha=gold_sha)
        _check_teacher(manifest, meta)
        tmp_gold_fp.replace(gold_fp)
        tmp_meta_fp.replace(meta_fp)
    finally:
        for p in (tmp_gold_fp, tmp_meta_fp):
            if p.exists():
                p.unlink()

    return meta


def _validate_gold_files(
    gold_fp: Path,
    meta_fp: Path,
    unit_meta: dict[str, Any],
    *,
    expected_gold_sha: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    uid = int(unit_meta["unit_id"])
    if unit_meta.get("tier") != "public":
        raise ValueError(f"unit {uid}: private_vault airgap violation in unit_meta.tier={unit_meta.get('tier')!r}")
    if not gold_fp.exists() or not meta_fp.exists():
        raise ValueError(f"unit {uid}: missing gold reference files")

    meta = json.loads(meta_fp.read_text(encoding="utf-8"))
    if meta.get("format_version") != GOLD_FORMAT_VERSION:
        raise ValueError(f"unit {uid}: unsupported gold format_version {meta.get('format_version')!r}")
    if meta.get("tier") != "public":
        raise ValueError(f"unit {uid}: private_vault airgap violation: gold_meta.tier={meta.get('tier')!r}")
    if meta.get("input_shard_sha256") != unit_meta["input_sha256"]:
        raise ValueError(f"unit {uid}: gold_meta input_shard_sha256 mismatch")

    actual_sha = _sha256_file(gold_fp)
    if meta.get("unit_id") != uid or meta.get("gold_key") != f"gold_refs/u{uid:05d}.gold.npz":
        raise ValueError("Gold unit identity mismatch")
    if meta.get("gold_sha256") != actual_sha:
        raise ValueError(f"unit {uid}: gold.npz SHA-256 mismatch ({actual_sha} != {meta.get('gold_sha256')})")
    if expected_gold_sha is not None and actual_sha != expected_gold_sha:
        raise ValueError(f"unit {uid}: gold.npz SHA-256 differs from expected ({actual_sha} != {expected_gold_sha})")

    with np.load(gold_fp, allow_pickle=False) as z:
        required = ("row_indices", "scored_count", "top1_ids", "topk_ids", "topk_logprobs", "tail_mass", "teacher_entropy")
        missing = [k for k in required if k not in z.files]
        if missing:
            raise ValueError(f"unit {uid}: gold.npz missing keys {missing}")
        gold = {k: z[k] for k in required}
        if "tail_logprob" in z.files:
            gold["tail_logprob"] = z["tail_logprob"]

    exp_rows = np.asarray(unit_meta["row_indices"], dtype=np.int32)
    exp_scored = np.asarray(unit_meta["row_scored_tokens"], dtype=np.int32)
    n_scored = int(exp_scored.sum())

    if gold["row_indices"].dtype != np.int32 or not np.array_equal(gold["row_indices"], exp_rows):
        raise ValueError(f"unit {uid}: gold row_indices mismatch")
    if gold["scored_count"].dtype != np.int32 or not np.array_equal(gold["scored_count"], exp_scored):
        raise ValueError(f"unit {uid}: gold scored_count mismatch")
    if gold["topk_ids"].ndim != 2 or gold["topk_ids"].shape[0] != n_scored or gold["topk_ids"].shape[1] != int(meta["topk"]):
        raise ValueError(f"unit {uid}: gold topk_ids shape mismatch")
    if gold["topk_ids"].dtype != np.int32 or gold["top1_ids"].dtype != np.int32:
        raise ValueError(f"unit {uid}: gold token ID arrays must be int32")
    if bool(np.any(gold["topk_ids"] < 0)) or bool(np.any(gold["top1_ids"] < 0)):
        raise ValueError(f"unit {uid}: gold token IDs must be non-negative")
    if gold["topk_ids"].shape[1] > 1:
        sorted_ids = np.sort(gold["topk_ids"], axis=1)
        if bool(np.any(np.diff(sorted_ids, axis=1) == 0)):
            raise ValueError(f"unit {uid}: gold topk_ids contains duplicate token IDs at the same position")
    if not np.array_equal(gold["top1_ids"], gold["topk_ids"][:, 0]):
        raise ValueError(f"unit {uid}: gold top1_ids != topk_ids[:, 0]")
    if compute_top1_digest(gold["top1_ids"]) != meta.get("gold_top1_sha256"):
        raise ValueError(f"unit {uid}: gold_top1_sha256 mismatch")

    lp = gold["topk_logprobs"].astype(np.float64)
    if gold["topk_logprobs"].dtype not in (np.float32, np.float16) or lp.shape != gold["topk_ids"].shape:
        raise ValueError(f"unit {uid}: gold topk_logprobs dtype/shape mismatch")
    if not bool(np.all(np.isfinite(lp))) or bool(np.any(lp > 1e-4)):
        raise ValueError(f"unit {uid}: gold topk_logprobs must be finite and <= 0")
    if lp.shape[1] > 1 and bool(np.any(np.diff(lp, axis=1) > 1e-3)):
        raise ValueError(f"unit {uid}: gold topk_logprobs must be sorted descending per position")
    mass = np.sum(np.exp(lp), axis=1)
    if bool(np.any(mass > 1.01)):
        raise ValueError(f"unit {uid}: gold sum(exp(topk_logprobs)) exceeds 1.0 (max={float(mass.max()):.4f})")

    tail = gold["tail_mass"].astype(np.float64)
    if gold["tail_mass"].dtype not in (np.float32, np.float16) or tail.shape != (n_scored,):
        raise ValueError(f"unit {uid}: gold tail_mass dtype/shape mismatch")
    if not bool(np.all(np.isfinite(tail))) or bool(np.any((tail < -1e-4) | (tail > 1.001))):
        raise ValueError(f"unit {uid}: gold tail_mass out of [0, 1]")
    expected_tail = np.clip(1.0 - mass, 0.0, 1.0)
    max_tail_err = float(np.max(np.abs(tail - expected_tail)))
    if max_tail_err > DEFAULT_TAIL_MASS_TOL:
        raise ValueError(
            f"unit {uid}: gold tail_mass inconsistent with max(0, 1 - sum(exp(topk_logprobs))) "
            f"(max_abs_err={max_tail_err:.4f} > {DEFAULT_TAIL_MASS_TOL})"
        )
    if "tail_logprob" in gold:
        tlp = gold["tail_logprob"].astype(np.float64)
        if gold["tail_logprob"].dtype not in (np.float32, np.float64) or tlp.shape != (n_scored,):
            raise ValueError(f"unit {uid}: gold tail_logprob dtype/shape mismatch")
        if np.isnan(tlp).any() or (tlp > 0).any():
            raise ValueError(f"unit {uid}: invalid gold tail_logprob")
        _normalize_topk_and_tail(lp, tail_mass=tail, tail_logprob=tlp)

    ent = gold["teacher_entropy"].astype(np.float64)
    if gold["teacher_entropy"].dtype != np.float32 or ent.shape != (len(exp_rows),):
        raise ValueError(f"unit {uid}: gold teacher_entropy dtype/shape mismatch")
    if not bool(np.all(np.isfinite(ent))) or bool(np.any(ent < -1e-5)):
        raise ValueError(f"unit {uid}: gold teacher_entropy must be finite and >= 0")

    return gold, meta


def load_and_validate_gold_ref(
    store_dir: Path,
    unit_meta: dict[str, Any],
    *,
    expected_gold_sha: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fail-closed validator and loader for a unit's BF16 gold reference pack."""
    uid = int(unit_meta["unit_id"])
    gold_fp = store_dir / f"gold_refs/u{uid:05d}.gold.npz"
    meta_fp = store_dir / f"gold_refs/u{uid:05d}.gold_meta.json"
    gold, meta = _validate_gold_files(gold_fp, meta_fp, unit_meta, expected_gold_sha=expected_gold_sha)
    _check_teacher(unit_meta, meta)
    return gold, meta


def score_shard_against_gold(
    store_dir: Path,
    run_manifest: dict[str, Any],
    unit_meta: dict[str, Any],
    *,
    lease_id: str,
    candidate_id: str,
    hardware_class: str,
    engine_version: str,
    cand_topk_logprobs: np.ndarray,
    cand_top1_ids: np.ndarray,
    cand_tail_logprob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-row KL, tail/cliff/flip diagnostics, position-bucket KL, top-1 match rate, and quorum digests."""
    uid = int(unit_meta["unit_id"])
    inp = _validate_unit_input_npz(
        store_dir,
        unit_meta,
        expected_slice=str(run_manifest.get("slice", unit_meta.get("slice", ""))),
        expected_run_id=str(run_manifest["run_id"]),
    )
    score_mask = inp["score_mask"]
    pos_buckets = inp["pos_buckets"]
    spot_positions = inp["spot_positions"]

    gold, gold_meta = load_and_validate_gold_ref(store_dir, unit_meta)
    _check_teacher(run_manifest, gold_meta)
    n_scored = int(unit_meta["n_scored_tokens"])
    k_width = int(gold["topk_ids"].shape[1])

    q_lp = np.asarray(cand_topk_logprobs, dtype=np.float64)
    c_top1_raw = np.asarray(cand_top1_ids)
    if q_lp.shape != (n_scored, k_width) or not bool(np.all(np.isfinite(q_lp))) or bool(np.any(q_lp > 1e-4)):
        raise ValueError(f"unit {uid}: cand_topk_logprobs must be finite <= 0 with shape {(n_scored, k_width)}")
    if bool(np.any(np.sum(np.exp(q_lp), axis=1) > 1.01)):
        raise ValueError(f"unit {uid}: cand_topk_logprobs probabilities sum > 1.0")
    if (
        c_top1_raw.shape != (n_scored,)
        or c_top1_raw.dtype.kind not in ("i", "u")
        or bool(np.any(c_top1_raw < 0))
        or bool(np.any(c_top1_raw > np.iinfo(np.int32).max))
    ):
        raise ValueError(f"unit {uid}: cand_top1_ids must be non-negative int32 with shape ({n_scored},)")
    c_top1 = c_top1_raw.astype(np.int32, copy=False)

    q_tlp_in: np.ndarray | None = None
    if cand_tail_logprob is not None:
        q_tlp_in = np.asarray(cand_tail_logprob, dtype=np.float64)
        if (
            q_tlp_in.shape != (n_scored,)
            or bool(np.any(np.isnan(q_tlp_in)))
            or bool(np.any(np.isposinf(q_tlp_in)))
            or bool(np.any(q_tlp_in > 1e-4))
        ):
            raise ValueError(f"unit {uid}: cand_tail_logprob must be finite or -inf, <= 0, with shape ({n_scored},)")

    p_lp = gold["topk_logprobs"].astype(np.float64)
    p_prob, p_lp_norm, p_tail, p_tail_lp = _normalize_topk_and_tail(
        p_lp, tail_mass=gold["tail_mass"], tail_logprob=gold.get("tail_logprob")
    )
    if q_tlp_in is None:
        q_raw_mass = np.sum(np.exp(q_lp), axis=1)
        if bool(np.any((p_tail > 0.0) & (q_raw_mass > 1.0))):
            raise ValueError(
                f"unit {uid}: Indeterminate candidate tail (rounded top-K probabilities sum > 1.0 "
                f"while teacher tail_mass > 0; cannot infer exact zero tail); "
                f"supply explicit cand_tail_logprob (or -inf for exact zero tail)"
            )
        if bool(np.any((p_tail > 0.0) & (q_raw_mass == 1.0))):
            raise ValueError(
                f"unit {uid}: Divergent or indeterminate candidate tail (top-K probabilities sum == 1.0 "
                f"while teacher tail_mass > 0); supply explicit cand_tail_logprob (or -inf for exact zero tail)"
            )
    q_prob, q_lp_norm, q_tail, q_tail_lp = _normalize_topk_and_tail(q_lp, tail_logprob=q_tlp_in)

    # Validate reported candidate argmax IDs against available candidate probabilities and tail bound (allowing ties).
    in_topk = gold["topk_ids"] == c_top1[:, None]
    has_cand = np.any(in_topk, axis=1)
    cand_idx_in_topk = np.argmax(in_topk, axis=1)
    q_max_topk = np.max(q_prob, axis=1)
    cand_q_upper = np.where(
        has_cand,
        q_prob[np.arange(n_scored), cand_idx_in_topk],
        q_tail,
    )
    argmax_tie_tol = np.maximum(1e-12, 1e-5 * q_max_topk)
    impossible_argmax = (cand_q_upper + argmax_tie_tol) < q_max_topk
    if bool(np.any(impossible_argmax)):
        bad_idx = int(np.flatnonzero(impossible_argmax)[0])
        raise ValueError(
            f"unit {uid}: impossible cand_top1_ids[{bad_idx}]={int(c_top1[bad_idx])} "
            f"(candidate prob/tail upper bound {float(cand_q_upper[bad_idx]):.6g} < "
            f"max top-K candidate prob {float(q_max_topk[bad_idx]):.6g})"
        )

    kl_tok = _lumped_kl(p_prob, p_lp_norm, p_tail, p_tail_lp, q_lp_norm, q_tail_lp)
    # Diagnostic reverse KL can legitimately be +inf when a sharp teacher has p_tail == 0
    # and the quantized student retains q_tail > 0; never abort finite forward KL scoring.
    rkl_tok = _lumped_kl(
        q_prob, q_lp_norm, q_tail, q_tail_lp, p_lp_norm, p_tail_lp, allow_divergent=True
    )

    top1_match = (c_top1 == gold["top1_ids"]).astype(np.float64)

    # Flip-Regret, HardFlip@0.5 (> 0.5), and High-Confidence Flips (HCF@0.8) using probability differences
    # aligned with logit_metrics.py:396-403. For unknown candidate IDs outside teacher top-K with p_tail > 0,
    # true p(cand) lies in [0, min(p_tail, min(p_prob))], so bracket exact lower/upper bounds explicitly.
    t_top1_p = p_prob[:, 0]
    p_min_topk = np.min(p_prob, axis=1)
    cand_p_known = p_prob[np.arange(n_scored), cand_idx_in_topk]
    cand_p_ub = np.where(has_cand, cand_p_known, np.minimum(p_tail, p_min_topk))
    cand_p_lb = np.where(has_cand, cand_p_known, 0.0)
    unknown_tail_tok = (~has_cand) & (p_tail > 0.0)
    flip_regret_lb_tok = np.where(c_top1 == gold["top1_ids"], 0.0, np.maximum(0.0, t_top1_p - cand_p_ub))
    flip_regret_ub_tok = np.where(c_top1 == gold["top1_ids"], 0.0, np.maximum(0.0, t_top1_p - cand_p_lb))
    hard_flip_lb_tok = (flip_regret_lb_tok > 0.5).astype(np.float64)
    hard_flip_ub_tok = (flip_regret_ub_tok > 0.5).astype(np.float64)
    hcf_elig_tok = t_top1_p >= 0.8
    hcf_hit_tok = hcf_elig_tok & (c_top1 != gold["top1_ids"])

    rows_out: list[dict[str, Any]] = []
    top1_row_hashes: list[str] = []
    offset = 0
    for m, (rid, dom, n_m) in enumerate(
        zip(unit_meta["row_ids"], unit_meta["row_domains"], unit_meta["row_scored_tokens"])
    ):
        sl = slice(offset, offset + n_m)
        kl_row = kl_tok[sl]
        rkl_row = rkl_tok[sl]
        t1_row = top1_match[sl]
        fr_lb_row = flip_regret_lb_tok[sl]
        fr_ub_row = flip_regret_ub_tok[sl]
        hf_lb_row = hard_flip_lb_tok[sl]
        hf_ub_row = hard_flip_ub_tok[sl]
        n_unknown_tail_row = int(np.sum(unknown_tail_tok[sl]))
        c_t1_row = c_top1[sl]
        top1_row_hashes.append(compute_top1_digest(c_t1_row))
        pb_row = pos_buckets[m][score_mask[m]]
        pb_kl: dict[str, float] = {}
        pb_toks: dict[str, int] = {}
        for bid, bname in enumerate(POS_BUCKET_NAMES):
            bmask = pb_row == bid
            cnt = int(np.sum(bmask))
            if cnt > 0:
                pb_toks[bname] = cnt
                pb_kl[bname] = float(np.mean(kl_row[bmask]))
        k5 = max(1, math.ceil(0.05 * n_m))
        k99 = max(1, math.ceil(0.01 * n_m))
        sorted_kl = np.sort(kl_row)
        rows_out.append(
            {
                "row_id": rid,
                "domain": dom,
                "tier": "public",
                "slice": unit_meta["slice"],
                "n_scored_tokens": int(n_m),
                "row_kl": float(np.mean(kl_row)),
                "top1_match_rate": float(np.mean(t1_row)),
                "cliff_1nat_rate": float(np.mean(kl_row >= 1.0)),
                "cliff_2nat_rate": float(np.mean(kl_row >= 2.0)),
                "tail_excess_1nat": float(np.mean(np.maximum(kl_row - 1.0, 0.0))),
                "row_cvar5_kl": float(np.mean(sorted_kl[-k5:])),
                "row_cvar99_kl": float(np.mean(sorted_kl[-k99:])),
                "row_rkl": float(np.mean(rkl_row)) if bool(np.all(np.isfinite(rkl_row))) else None,
                "row_flip_regret": float(np.mean(fr_lb_row)),
                "row_flip_regret_upper_bound": float(np.mean(fr_ub_row)),
                "row_flip_regret_exact": bool(n_unknown_tail_row == 0),
                "row_flip_regret_unknown_tail_tokens": n_unknown_tail_row,
                "row_hard_flip": float(np.mean(hf_lb_row)),
                "row_hard_flip_upper_bound": float(np.mean(hf_ub_row)),
                "row_hard_flip_exact": bool(np.all(hf_lb_row == hf_ub_row)),
                "row_hcf_hits": int(np.sum(hcf_hit_tok[sl])),
                "row_hcf_eligible": int(np.sum(hcf_elig_tok[sl])),
                "pos_bucket_kl": pb_kl,
                "pos_bucket_tokens": pb_toks,
            }
        )
        offset += n_m

    spot_top1 = c_top1[spot_positions].astype(np.int32)
    return {
        "eval_mode_version": EVAL_MODE_VERSION,
        "kl_mode": "topk_lumped_lower_bound",
        "topk": k_width,
        "teacher_binding": _teacher_binding(gold_meta),
        "run_id": run_manifest["run_id"],
        "unit_id": uid,
        "lease_id": lease_id,
        "candidate_id": candidate_id,
        "hardware_class": hardware_class,
        "engine_version": engine_version,
        "tier": "public",
        "slice": unit_meta["slice"],
        "input_shard_sha256": unit_meta["input_sha256"],
        "gold_ref_sha256": gold_meta["gold_sha256"],
        "digests": {
            "top1_sha256": compute_top1_digest(c_top1),
            "top1_row_hashes": top1_row_hashes,
            "spot_positions_sha256": unit_meta["spot_positions_sha256"],
            "spot_top1_ids": [int(x) for x in spot_top1],
        },
        "rows": rows_out,
    }


def _reconcile_submission_structure(
    payload: dict[str, Any],
    unit_meta: dict[str, Any],
    *,
    expected_run_id: str,
    expected_lease_id: str,
    expected_gold_sha: str,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    """Phase-A fail-closed structural & numeric reconciliation check on worker submissions."""
    if not isinstance(payload, dict):
        raise ValueError("Submission payload must be a JSON object")
    if payload.get("eval_mode_version") != EVAL_MODE_VERSION:
        raise ValueError(f"Unsupported eval_mode_version {payload.get('eval_mode_version')!r}")
    if payload.get("run_id") != expected_run_id:
        raise ValueError(f"run_id mismatch: {payload.get('run_id')!r} != {expected_run_id!r}")
    if int(payload.get("unit_id", -1)) != int(unit_meta["unit_id"]):
        raise ValueError(f"unit_id mismatch: {payload.get('unit_id')!r} != {unit_meta['unit_id']!r}")
    if payload.get("lease_id") != expected_lease_id:
        raise ValueError(f"lease_id mismatch: {payload.get('lease_id')!r} != {expected_lease_id!r}")
    if payload.get("tier") != "public":
        raise ValueError(f"private_vault airgap violation: submission tier must be 'public', got {payload.get('tier')!r}")
    if payload.get("slice") != unit_meta["slice"]:
        raise ValueError(f"slice mismatch: {payload.get('slice')!r} != {unit_meta['slice']!r}")
    if payload.get("input_shard_sha256") != unit_meta["input_sha256"]:
        raise ValueError("input_shard_sha256 mismatch")
    if payload.get("gold_ref_sha256") != expected_gold_sha:
        raise ValueError("gold_ref_sha256 mismatch")
    for req_str in ("candidate_id", "hardware_class", "engine_version"):
        if not isinstance(payload.get(req_str), str) or not payload[req_str].strip():
            raise ValueError(f"Submission missing non-empty {req_str!r}")

    digests = payload.get("digests")
    if not isinstance(digests, dict):
        raise ValueError("Submission missing 'digests' block")
    _validate_hex64(digests.get("top1_sha256"), "digests.top1_sha256")
    if digests.get("spot_positions_sha256") != unit_meta["spot_positions_sha256"]:
        raise ValueError("digests.spot_positions_sha256 mismatch")
    spot_ids = digests.get("spot_top1_ids")
    if (
        not isinstance(spot_ids, list)
        or len(spot_ids) != int(unit_meta["spot_positions_count"])
        or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in spot_ids)
    ):
        raise ValueError("digests.spot_top1_ids must be a list of non-negative ints matching spot_positions_count")
    row_hashes = digests.get("top1_row_hashes")
    if not isinstance(row_hashes, list) or len(row_hashes) != len(unit_meta["row_ids"]):
        raise ValueError("digests.top1_row_hashes length mismatch")
    for i, rh in enumerate(row_hashes):
        _validate_hex64(rh, f"digests.top1_row_hashes[{i}]")
    if int(unit_meta["spot_positions_count"]) == int(unit_meta["n_scored_tokens"]):
        spot_arr = np.asarray(spot_ids, dtype=np.int32)
        if compute_top1_digest(spot_arr) != digests["top1_sha256"]:
            raise ValueError("digests.top1_sha256 disagrees with full spot_top1_ids array")
        off = 0
        for m, n_m in enumerate(unit_meta["row_scored_tokens"]):
            c = int(n_m)
            if compute_top1_digest(spot_arr[off : off + c]) != row_hashes[m]:
                raise ValueError(f"digests.top1_row_hashes[{m}] disagrees with full spot_top1_ids slice")
            off += c

    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != len(unit_meta["row_ids"]):
        raise ValueError(f"rows length mismatch: expected {len(unit_meta['row_ids'])}")

    _assert_public_only_tiers([str(r.get("tier")) for r in rows], f"submission(unit={unit_meta['unit_id']})")
    for idx, (row, exp_rid, exp_dom, exp_tok, exp_bt) in enumerate(
        zip(
            rows,
            unit_meta["row_ids"],
            unit_meta["row_domains"],
            unit_meta["row_scored_tokens"],
            unit_meta["row_bucket_tokens"],
        )
    ):
        if row.get("row_id") != exp_rid:
            raise ValueError(f"rows[{idx}].row_id {row.get('row_id')!r} != {exp_rid!r}")
        if row.get("domain") != exp_dom:
            raise ValueError(f"rows[{idx}].domain {row.get('domain')!r} != {exp_dom!r}")
        if row.get("slice") != unit_meta["slice"]:
            raise ValueError(f"rows[{idx}].slice mismatch")
        if isinstance(row.get("n_scored_tokens"), bool) or int(row.get("n_scored_tokens", -1)) != int(exp_tok):
            raise ValueError(f"rows[{idx}].n_scored_tokens mismatch")
        rkl = row.get("row_kl")
        if isinstance(rkl, bool) or not isinstance(rkl, (int, float)) or not math.isfinite(rkl) or rkl < 0.0:
            raise ValueError(f"rows[{idx}].row_kl must be finite and >= 0, got {rkl!r}")
        t1 = row.get("top1_match_rate")
        if isinstance(t1, bool) or not isinstance(t1, (int, float)) or not math.isfinite(t1) or not (0.0 <= t1 <= 1.0):
            raise ValueError(f"rows[{idx}].top1_match_rate must be finite in [0, 1], got {t1!r}")
        t1_cnt = float(t1) * int(exp_tok)
        if abs(t1_cnt - round(t1_cnt)) > 1e-4:
            raise ValueError(
                f"rows[{idx}].top1_match_rate ({t1}) * n_scored_tokens ({exp_tok}) is not an integer match count"
            )

        pb_kl = row.get("pos_bucket_kl")
        pb_tok = row.get("pos_bucket_tokens")
        if not isinstance(pb_kl, dict) or not isinstance(pb_tok, dict):
            raise ValueError(f"rows[{idx}] missing pos_bucket_kl or pos_bucket_tokens")
        if set(pb_tok.keys()) != set(exp_bt.keys()) or set(pb_kl.keys()) != set(exp_bt.keys()):
            raise ValueError(f"rows[{idx}] pos_bucket keys mismatch expected {sorted(exp_bt.keys())}")
        num = 0.0
        den = 0
        for bname, exp_cnt in exp_bt.items():
            got_cnt = pb_tok[bname]
            if isinstance(got_cnt, bool) or int(got_cnt) != int(exp_cnt):
                raise ValueError(f"rows[{idx}].pos_bucket_tokens[{bname}] {got_cnt} != {exp_cnt}")
            bkl = pb_kl[bname]
            if isinstance(bkl, bool) or not isinstance(bkl, (int, float)) or not math.isfinite(bkl) or bkl < 0.0:
                raise ValueError(f"rows[{idx}].pos_bucket_kl[{bname}] invalid: {bkl!r}")
            num += float(bkl) * int(exp_cnt)
            den += int(exp_cnt)
        if den != int(exp_tok):
            raise ValueError(f"rows[{idx}] sum(pos_bucket_tokens) != n_scored_tokens")
        recon = num / den
        if abs(recon - float(rkl)) > atol + rtol * max(abs(float(rkl)), abs(recon)):
            raise ValueError(
                f"rows[{idx}] weighted pos_bucket_kl ({recon:.8f}) disagrees with row_kl ({float(rkl):.8f})"
            )


def _check_gold_spot_consistency(
    payload: dict[str, Any],
    store_dir: Path,
    unit_meta: dict[str, Any],
    gold: dict[str, np.ndarray],
) -> tuple[bool, str]:
    """Verify submitted spot_top1_ids against gold reference top1_ids globally AND per row."""
    inp = _validate_unit_input_npz(store_dir, unit_meta)
    spot_pos = inp["spot_positions"]
    gold_spot = gold["top1_ids"][spot_pos]
    sub_spot = np.asarray(payload["digests"]["spot_top1_ids"], dtype=np.int32)
    matches = (sub_spot == gold_spot)
    spot_match_rate = float(np.mean(matches))

    rows = payload["rows"]
    tot_tok = sum(int(r["n_scored_tokens"]) for r in rows)
    claimed_rate = sum(float(r["top1_match_rate"]) * int(r["n_scored_tokens"]) for r in rows) / max(tot_tok, 1)

    n_spots = len(spot_pos)
    if n_spots == tot_tok:
        tol = 1e-6
    else:
        fpc = max(0.0, 1.0 - (n_spots / max(tot_tok, 1)))
        se = math.sqrt(max(claimed_rate * (1.0 - claimed_rate), 0.01) * fpc / max(n_spots, 1))
        tol = max(0.02, 6.0 * se)
    if abs(spot_match_rate - claimed_rate) > tol:
        return (
            False,
            f"gold spot top1 mismatch: spot_match={spot_match_rate:.4f} vs claimed={claimed_rate:.4f} (tol={tol:.4f})",
        )

    # Reconcile per-row top1_match_rate against each row's spotted tokens (catches swapped per-row rates).
    offset = 0
    for idx, row in enumerate(rows):
        n_m = int(row["n_scored_tokens"])
        r_m = float(row["top1_match_rate"])
        in_row = (spot_pos >= offset) & (spot_pos < offset + n_m)
        s_m = int(np.sum(in_row))
        if s_m > 0:
            k_m = int(np.sum(matches[in_row]))
            claimed_matches_m = int(round(r_m * n_m))
            # Exact deterministic feasibility: total matches in row must be in [k_m, n_m - (s_m - k_m)].
            if claimed_matches_m < k_m or claimed_matches_m > n_m - (s_m - k_m):
                return (
                    False,
                    f"gold spot row[{idx}] impossible top1_match_rate={r_m:.4f} "
                    f"(claimed_matches={claimed_matches_m}, spot_matches={k_m}/{s_m}, n={n_m})",
                )
            row_spot_rate = k_m / s_m
            if s_m == n_m:
                if abs(row_spot_rate - r_m) > 1e-6:
                    return (
                        False,
                        f"gold spot row[{idx}] exact mismatch: spot={row_spot_rate:.6f} vs claimed={r_m:.6f}",
                    )
            elif s_m >= 8:
                fpc_m = max(0.0, 1.0 - (s_m / n_m))
                se_m = math.sqrt(max(r_m * (1.0 - r_m), 0.01) * fpc_m / s_m)
                tol_m = max(0.02, 6.0 * se_m)
                if abs(row_spot_rate - r_m) > tol_m:
                    return (
                        False,
                        f"gold spot row[{idx}] mismatch: spot={row_spot_rate:.4f} vs claimed={r_m:.4f} "
                        f"(s={s_m}, tol={tol_m:.4f})",
                    )
        offset += n_m

    return True, f"gold_spot_ok(spot={spot_match_rate:.4f},claimed={claimed_rate:.4f})"


def _compare_quorum_pair(
    sub_a: dict[str, Any],
    sub_b: dict[str, Any],
    *,
    strict_digest: bool = False,
    min_spot_top1_agreement: float = DEFAULT_MIN_SPOT_TOP1_AGREEMENT,
    kl_atol: float = DEFAULT_KL_ATOL,
    kl_rtol: float = DEFAULT_KL_RTOL,
    top1_rate_tol: float = DEFAULT_TOP1_RATE_TOL,
) -> dict[str, Any]:
    """Compare two distinct contributors' submissions for the same unit."""
    exact_top1_sha = sub_a["digests"]["top1_sha256"] == sub_b["digests"]["top1_sha256"]
    exact_row_hashes = sub_a["digests"]["top1_row_hashes"] == sub_b["digests"]["top1_row_hashes"]
    same_hardware = str(sub_a["hardware_class"]).strip() == str(sub_b["hardware_class"]).strip()
    spot_a = np.asarray(sub_a["digests"]["spot_top1_ids"], dtype=np.int32)
    spot_b = np.asarray(sub_b["digests"]["spot_top1_ids"], dtype=np.int32)
    spot_agreement = float(np.mean(spot_a == spot_b))

    max_kl_diff = 0.0
    max_t1_diff = 0.0
    kl_ok = True
    t1_ok = True
    for ra, rb in zip(sub_a["rows"], sub_b["rows"]):
        ka, kb = float(ra["row_kl"]), float(rb["row_kl"])
        d_kl = abs(ka - kb)
        max_kl_diff = max(max_kl_diff, d_kl)
        if d_kl > kl_atol + kl_rtol * max(abs(ka), abs(kb)):
            kl_ok = False
        d_t1 = abs(float(ra["top1_match_rate"]) - float(rb["top1_match_rate"]))
        max_t1_diff = max(max_t1_diff, d_t1)
        if d_t1 > top1_rate_tol:
            t1_ok = False

    # If top1_sha256 matches identically against the same gold reference, per-row hashes, spot IDs,
    # and per-row top1_match_rate MUST match identically (no tolerant fallback for forged per-row rates).
    if exact_top1_sha:
        exact_t1_ok = max_t1_diff <= EXACT_DIGEST_TOP1_RATE_TOL
        if exact_row_hashes and spot_agreement == 1.0 and kl_ok and exact_t1_ok:
            return {
                "agreed": True,
                "mode": "exact_digest",
                "spot_top1_agreement": spot_agreement,
                "max_row_kl_diff": max_kl_diff,
                "max_top1_rate_diff": max_t1_diff,
            }
        reasons: list[str] = []
        if not exact_row_hashes:
            reasons.append("exact_digest_row_hashes_mismatch")
        if spot_agreement < 1.0:
            reasons.append(f"exact_digest_spot_mismatch={spot_agreement:.4f}")
        if not exact_t1_ok:
            reasons.append(f"exact_digest_row_top1_rate_mismatch={max_t1_diff:.6f}")
        if not kl_ok:
            reasons.append(f"max_row_kl_diff={max_kl_diff:.6f}")
        return {
            "agreed": False,
            "mode": "mismatch",
            "reason": "; ".join(reasons) or "exact_digest_inconsistent_rows",
            "spot_top1_agreement": spot_agreement,
            "max_row_kl_diff": max_kl_diff,
            "max_top1_rate_diff": max_t1_diff,
        }

    # Cross-hardware tolerant path: ONLY allowed when hardware_class differs and strict_digest is False.
    if (not strict_digest) and (not same_hardware) and spot_agreement >= min_spot_top1_agreement and kl_ok and t1_ok:
        return {
            "agreed": True,
            "mode": "tolerant_quorum_pass",
            "spot_top1_agreement": spot_agreement,
            "max_row_kl_diff": max_kl_diff,
            "max_top1_rate_diff": max_t1_diff,
        }

    reasons = []
    if strict_digest:
        reasons.append("strict_digest_mismatch")
    if same_hardware:
        reasons.append("same_hardware_digest_mismatch")
    if spot_agreement < min_spot_top1_agreement:
        reasons.append(f"spot_top1_agreement={spot_agreement:.4f}<{min_spot_top1_agreement}")
    if not kl_ok:
        reasons.append(f"max_row_kl_diff={max_kl_diff:.6f}")
    if not t1_ok:
        reasons.append(f"max_top1_rate_diff={max_t1_diff:.4f}")
    return {
        "agreed": False,
        "mode": "mismatch",
        "reason": "; ".join(reasons) or "quorum_mismatch",
        "spot_top1_agreement": spot_agreement,
        "max_row_kl_diff": max_kl_diff,
        "max_top1_rate_diff": max_t1_diff,
    }


# Local SQLite prototype schema models Campfire's unmodified D1 batch control plane
# (`campfire/migrations/0018_runs.sql` plus `campfire/migrations/0025_run_dense.sql` for
# `held_at`/`hold_reason`): `eval_*` preserves exact D1 state enums and uniqueness constraints
# (no `tier` columns, `eval_units.state` in open/done/disabled, `eval_leases.state` in
# claimed/submitted/accepted/rejected/expired/cancelled) while omitting production worker-claim
# columns (`stage`, `gpu_count`, `vram_gb`, `ckpt_version`, `reject_reason_admin`) that Campfire's
# Worker populates from worker requests. Eval-specific metadata and `tier = 'public'` enforcement
# live in separate `coord_*` tables (zero Campfire D1 migration required).
_SQLITE_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS eval_runs (
  run_id TEXT PRIMARY KEY,
  mode TEXT NOT NULL DEFAULT 'batch' CHECK (mode IN ('batch', 'stepped')),
  status TEXT NOT NULL DEFAULT 'active'
    CHECK (status IN ('initializing', 'active', 'aggregating', 'paused', 'completed')),
  points_per_unit INTEGER NOT NULL DEFAULT 100 CHECK (points_per_unit >= 0),
  claim_cap INTEGER NOT NULL DEFAULT 8 CHECK (claim_cap >= 1),
  strike_threshold INTEGER NOT NULL DEFAULT 3 CHECK (strike_threshold >= 1),
  admin_config_json TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_units (
  run_id TEXT NOT NULL REFERENCES eval_runs(run_id),
  step INTEGER NOT NULL DEFAULT 0 CHECK (step >= 0),
  unit_id INTEGER NOT NULL,
  input_key TEXT NOT NULL,
  input_sha256 TEXT NOT NULL,
  input_size INTEGER NOT NULL,
  ready INTEGER NOT NULL DEFAULT 1 CHECK (ready IN (0, 1)),
  quorum_required INTEGER NOT NULL DEFAULT 1 CHECK (quorum_required >= 1),
  state TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'done', 'disabled')),
  metadata_json TEXT NOT NULL,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (run_id, step, unit_id)
);

CREATE TABLE IF NOT EXISTS eval_leases (
  lease_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  step INTEGER NOT NULL DEFAULT 0 CHECK (step >= 0),
  unit_id INTEGER NOT NULL,
  user_id INTEGER NOT NULL,
  worker_id TEXT NOT NULL,
  hardware_class TEXT NOT NULL,
  quorum_mode INTEGER NOT NULL CHECK (quorum_mode IN (0, 1)),
  state TEXT NOT NULL
    CHECK (state IN ('claimed', 'submitted', 'accepted', 'rejected', 'expired', 'cancelled')),
  request_id TEXT,
  claimed_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  submitted_at INTEGER,
  verified_at INTEGER,
  held_at INTEGER,
  hold_reason TEXT,
  output_key TEXT,
  output_sha256 TEXT,
  top1_sha256 TEXT,
  reject_reason TEXT,
  FOREIGN KEY (run_id, step, unit_id) REFERENCES eval_units(run_id, step, unit_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS eval_leases_active_single
  ON eval_leases(run_id, step, unit_id)
  WHERE state IN ('claimed', 'submitted', 'accepted') AND quorum_mode = 0;

CREATE UNIQUE INDEX IF NOT EXISTS eval_leases_active_quorum_user
  ON eval_leases(run_id, step, unit_id, user_id)
  WHERE state IN ('claimed', 'submitted', 'accepted') AND quorum_mode = 1;

CREATE UNIQUE INDEX IF NOT EXISTS eval_leases_req
  ON eval_leases(user_id, request_id)
  WHERE request_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS eval_strikes (
  run_id TEXT NOT NULL REFERENCES eval_runs(run_id),
  user_id INTEGER NOT NULL,
  strikes INTEGER NOT NULL DEFAULT 0 CHECK (strikes >= 0),
  quarantined INTEGER NOT NULL DEFAULT 0 CHECK (quarantined IN (0, 1)),
  last_reason TEXT,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (run_id, user_id)
);

-- Coordinator-only tables (stored in coordinator state, NOT Campfire D1).
CREATE TABLE IF NOT EXISTS coord_runs (
  run_id TEXT PRIMARY KEY REFERENCES eval_runs(run_id),
  corpus_kind TEXT NOT NULL,
  model_label TEXT NOT NULL,
  candidate_id TEXT,
  slice TEXT NOT NULL,
  tier TEXT NOT NULL CHECK (tier = 'public'),
  strict_digest INTEGER NOT NULL DEFAULT 0 CHECK (strict_digest IN (0, 1)),
  manifest_json TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS coord_units (
  run_id TEXT NOT NULL,
  step INTEGER NOT NULL DEFAULT 0 CHECK (step >= 0),
  unit_id INTEGER NOT NULL,
  tier TEXT NOT NULL CHECK (tier = 'public'),
  slice TEXT NOT NULL,
  hardware_class TEXT,
  gold_key TEXT NOT NULL,
  gold_sha256 TEXT NOT NULL,
  base_quorum_required INTEGER NOT NULL CHECK (base_quorum_required IN (1, 2)),
  coord_state TEXT NOT NULL DEFAULT 'open' CHECK (coord_state IN ('open', 'split', 'done', 'escalated')),
  agreement_mode TEXT,
  unit_meta_json TEXT NOT NULL,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (run_id, step, unit_id),
  FOREIGN KEY (run_id, step, unit_id) REFERENCES eval_units(run_id, step, unit_id)
);

CREATE TABLE IF NOT EXISTS coord_strike_leases (
  lease_id TEXT PRIMARY KEY REFERENCES eval_leases(lease_id),
  run_id TEXT NOT NULL,
  user_id INTEGER NOT NULL,
  reason TEXT NOT NULL,
  recorded_at INTEGER NOT NULL
);
"""


class CampfireEvalStore:
    """SQLite prototype modeling Campfire's D1 `runs` batch control plane + separate coordinator state."""

    def __init__(self, db_path: Path, store_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.store_dir = Path(store_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout = 30000;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.executescript(_SQLITE_SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CampfireEvalStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextlib.contextmanager
    def _write_tx(self) -> Iterator[None]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.conn.execute("COMMIT")
        except Exception:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise

    def create_run(
        self,
        run_manifest: dict[str, Any],
        gold_metas: dict[int, dict[str, Any]],
        *,
        candidate_id: str | None = None,
        points_per_unit: int = 100,
        claim_cap: int = 8,
        strike_threshold: int = DEFAULT_STRIKE_THRESHOLD,
        strict_digest: bool = False,
        trusted_pack_dir: Path | None = None,
        trusted_pack_manifest_sha256: str | None = None,
        trusted_public_pack_dir: Path | None = None,
        trusted_public_pack_sha256: str | None = None,
        trusted_public_binding: dict[str, Any] | Path | None = None,
        now_ms: int | None = None,
    ) -> None:
        """Register a public-only eval run after validating NPZ shards, completeness, and independent public binding."""
        if run_manifest.get("tier") != "public" or not run_manifest.get("private_vault_strictly_excluded"):
            raise ValueError("private_vault airgap violation: run_manifest must be strictly public-only")
        run_id = str(run_manifest["run_id"])
        slice_name = str(run_manifest["slice"])
        corpus_kind = str(run_manifest["corpus_kind"])
        if slice_name not in VALID_SHARD_SLICES:
            raise ValueError(f"run {run_id}: unsupported slice {slice_name!r}")
        if corpus_kind not in ("quantmark_public", "quantmark_procedural", "bf16_teacher_capture"):
            raise ValueError(f"run {run_id}: unsupported corpus_kind {corpus_kind!r}")

        manifest_pack_sha = _validate_hex64(run_manifest.get("pack_manifest_sha256"), "run_manifest.pack_manifest_sha256")
        if trusted_pack_manifest_sha256 is not None:
            exp_p = _validate_hex64(trusted_pack_manifest_sha256, "trusted_pack_manifest_sha256")
            if manifest_pack_sha != exp_p:
                raise ValueError(f"run {run_id}: pack_manifest_sha256 ({manifest_pack_sha}) != trusted ({exp_p})")

        trusted_pub_pack: dict[str, Any] | None = None
        if trusted_pack_dir is not None:
            trusted_pub_pack = _extract_public_slice_from_pack(
                trusted_pack_dir,
                slice_name,
                expected_pack_manifest_sha256=manifest_pack_sha,
            )
            if int(run_manifest.get("public_rows", -1)) != len(trusted_pub_pack["pub_idx"]):
                raise ValueError(
                    f"run {run_id}: manifest public_rows ({run_manifest.get('public_rows')}) != "
                    f"trusted pack public rows ({len(trusted_pub_pack['pub_idx'])})"
                )

        indep_binding, _ = _resolve_independent_public_binding(
            slice_name=slice_name,
            source_packed_dir=trusted_pack_dir if (trusted_pub_pack is not None and trusted_pub_pack["is_mixed_pack"]) else None,
            public_pack_dir=trusted_public_pack_dir,
            expected_public_pack_sha256=trusted_public_pack_sha256,
            public_binding=trusted_public_binding,
        )
        # Allow a strictly public-only `trusted_pack_dir` to act as the independent public-pack binding,
        # but NEVER accept a mixed pack or an unbound manifest without an independent public-pack binding.
        if indep_binding is None:
            if trusted_pub_pack is not None and not trusted_pub_pack["is_mixed_pack"]:
                indep_binding = {
                    "slice": slice_name,
                    "public_rows": int(len(trusted_pub_pack["pub_idx"])),
                    "public_pack_manifest_sha256": trusted_pub_pack["pack_manifest_sha256"],
                    "tokenizer_hash": trusted_pub_pack["pack_manifest"]["tokenizer_fingerprint_sha256"],
                    "public_ids_sha256": trusted_pub_pack["public_ids_sha256"],
                    "public_domain_ids_sha256": trusted_pub_pack["public_domain_ids_sha256"],
                    "public_valid_mask_sha256": trusted_pub_pack["public_valid_mask_sha256"],
                    "public_score_mask_sha256": trusted_pub_pack["public_score_mask_sha256"],
                    "public_pos_buckets_sha256": trusted_pub_pack["public_pos_buckets_sha256"],
                }
            else:
                raise ValueError(
                    f"run {run_id}: create_run requires an independent public-pack row/hash binding "
                    "(supply trusted_public_pack_dir, trusted_public_binding, or a strictly public-only trusted_pack_dir)"
                )

        if int(run_manifest.get("public_rows", -1)) != int(indep_binding["public_rows"]):
            raise ValueError(
                f"run {run_id}: manifest public_rows ({run_manifest.get('public_rows')}) != "
                f"independent public binding ({indep_binding['public_rows']})"
            )

        if run_manifest.get("tokenizer_hash") != indep_binding["tokenizer_hash"]:
            raise ValueError("Run tokenizer mismatch")
        teacher = run_manifest.get("teacher_binding")
        units = run_manifest.get("units") or []
        expected_total_units = int(run_manifest.get("total_units", -1))
        expected_public_rows = int(run_manifest.get("public_rows", -1))
        if not units or expected_total_units <= 0 or expected_public_rows <= 0:
            raise ValueError(f"run {run_id}: run_manifest has empty units or invalid totals")
        if len(units) != expected_total_units:
            raise ValueError(
                f"run {run_id}: truncated or mismatched unit list ({len(units)} != total_units={expected_total_units})"
            )
        unit_ids = [int(u["unit_id"]) for u in units]
        if unit_ids != list(range(expected_total_units)):
            raise ValueError(f"run {run_id}: unit_ids must be contiguous 0..{expected_total_units - 1}, got {unit_ids}")
        if set(int(k) for k in gold_metas.keys()) != set(unit_ids):
            raise ValueError(f"run {run_id}: gold_metas keys do not match exact unit_ids 0..{expected_total_units - 1}")

        for u in units:
            raw_q = u.get("quorum_required")
            if isinstance(raw_q, bool) or not isinstance(raw_q, int) or raw_q not in (1, 2):
                raise ValueError(
                    f"run {run_id} unit {u.get('unit_id')}: Campfire Eval Mode v1 bounds initial quorum_required "
                    f"to 1 or 2 (max 3 after 2-way split), got {raw_q!r}"
                )
        q_units = sum(1 for u in units if int(u["quorum_required"]) == 2)
        if int(run_manifest.get("quorum_units", -1)) != q_units:
            raise ValueError(
                f"run {run_id}: manifest quorum_units ({run_manifest.get('quorum_units')}) != actual ({q_units})"
            )
        if corpus_kind == "bf16_teacher_capture":
            if q_units != len(units):
                raise ValueError(
                    f"run {run_id}: bf16_teacher_capture requires quorum_required = 2 on all {len(units)} units "
                    f"(got {q_units}/{len(units)})"
                )
        else:
            min_q = min(len(units), max(1, math.ceil(len(units) * MIN_QUORUM_RATE)))
            if q_units < min_q:
                raise ValueError(
                    f"run {run_id}: only {q_units}/{len(units)} quorum units; "
                    f"Campfire Eval Mode v1 requires at least {min_q} (>= {int(MIN_QUORUM_RATE * 100)}%)"
                )

        # Validate every actual input .npz shard on disk, gold reference, and exact unit/row completeness.
        declared_hw = run_manifest.get("hardware_classes") or []
        expected_hw_list: list[str | None] = list(declared_hw) if declared_hw else [None]
        by_hw_arrays: dict[str | None, list[dict[str, np.ndarray]]] = {hw: [] for hw in expected_hw_list}
        validated_gold: dict[int, dict[str, Any]] = {}

        for u in units:
            uid = int(u["unit_id"])
            if u.get("tier") != "public":
                raise ValueError(f"unit {uid}: private_vault airgap violation (tier={u.get('tier')!r})")
            u_hw = u.get("hardware_class")
            if u_hw not in by_hw_arrays:
                raise ValueError(f"unit {uid}: unexpected hardware_class {u_hw!r} (expected one of {expected_hw_list!r})")
            npz_data = _validate_unit_input_npz(
                self.store_dir,
                u,
                expected_slice=slice_name,
                expected_run_id=run_id,
            )
            by_hw_arrays[u_hw].append(npz_data)

            gmeta = gold_metas.get(uid)
            if gmeta is None:
                raise ValueError(f"unit {uid}: missing gold reference metadata")
            _, actual = load_and_validate_gold_ref(self.store_dir, u, expected_gold_sha=gmeta["gold_sha256"])
            binding = _check_teacher(run_manifest, actual)
            if actual != gmeta or (teacher is not None and binding != teacher):
                raise ValueError(f"unit {uid}: inconsistent teacher or gold metadata")
            teacher = binding
            validated_gold[uid] = gmeta

        # Verify exact row coverage and cryptographic parity with manifest (and trusted pack if supplied).
        for hw, shard_list in by_hw_arrays.items():
            if not shard_list:
                raise ValueError(f"run {run_id}: hardware_class {hw!r} has 0 units")
            cat_row_idx = np.concatenate([s["row_indices"] for s in shard_list]).astype(np.int32)
            cat_ids = np.concatenate([s["ids"] for s in shard_list], axis=0).astype(np.int32)
            cat_vm = np.concatenate([s["valid_mask"] for s in shard_list], axis=0).astype(np.bool_)
            cat_sm = np.concatenate([s["score_mask"] for s in shard_list], axis=0).astype(np.bool_)
            cat_dom = np.concatenate([s["domain_ids"] for s in shard_list]).astype(np.int16)
            cat_pb = np.concatenate([s["pos_buckets"] for s in shard_list], axis=0).astype(np.int8)

            if len(cat_row_idx) != expected_public_rows:
                raise ValueError(
                    f"run {run_id} (hw={hw!r}): unit row count ({len(cat_row_idx)}) != public_rows ({expected_public_rows})"
                )
            if len(set(cat_row_idx.tolist())) != expected_public_rows:
                raise ValueError(f"run {run_id} (hw={hw!r}): duplicate row_indices across units")

            actual_hashes = {
                "public_row_indices_sha256": _sha256_bytes(np.ascontiguousarray(cat_row_idx, dtype="<i4").tobytes()),
                "public_ids_sha256": _sha256_bytes(np.ascontiguousarray(cat_ids, dtype="<i4").tobytes()),
                "public_domain_ids_sha256": _sha256_bytes(np.ascontiguousarray(cat_dom, dtype="<i2").tobytes()),
                "public_valid_mask_sha256": _sha256_bytes(np.ascontiguousarray(cat_vm, dtype=np.bool_).tobytes()),
                "public_score_mask_sha256": _sha256_bytes(np.ascontiguousarray(cat_sm, dtype=np.bool_).tobytes()),
                "public_pos_buckets_sha256": _sha256_bytes(np.ascontiguousarray(cat_pb, dtype=np.int8).tobytes()),
            }
            for field, actual_digest in actual_hashes.items():
                exp_digest = _validate_hex64(run_manifest.get(field), f"run_manifest.{field}")
                if actual_digest != exp_digest:
                    raise ValueError(
                        f"run {run_id} (hw={hw!r}): concatenated shards disagree with run_manifest.{field}"
                    )
                if trusted_pub_pack is not None and actual_digest != trusted_pub_pack[field]:
                    raise ValueError(
                        f"run {run_id} (hw={hw!r}): shards disagree with trusted pack {field}"
                    )
            _verify_against_public_binding(
                len(cat_row_idx),
                actual_hashes,
                indep_binding,
                f"create_run({run_id}, hw={hw!r})",
            )

        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        manifest_path = self.store_dir / "run_manifest.json"
        if json.loads(manifest_path.read_bytes()) != run_manifest:
            raise ValueError("Run manifest differs from store")
        run_manifest["teacher_binding"] = teacher
        for unit in units:
            unit["teacher_binding"] = teacher
        admin_cfg = {
            "eval_mode_version": EVAL_MODE_VERSION,
            "corpus_kind": corpus_kind,
            "slice": slice_name,
            "model_label": str(run_manifest["model_label"]),
            "public_only": True,
            "pack_manifest_sha256": manifest_pack_sha,
            "total_units": expected_total_units,
            "public_rows": expected_public_rows,
        }

        with self._write_tx():
            self.conn.execute(
                """INSERT INTO eval_runs
                   (run_id, mode, status, points_per_unit, claim_cap, strike_threshold,
                    admin_config_json, created_at, updated_at)
                   VALUES (?, 'batch', 'active', ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    int(points_per_unit),
                    int(claim_cap),
                    int(strike_threshold),
                    json.dumps(admin_cfg, sort_keys=True),
                    now,
                    now,
                ),
            )
            self.conn.execute(
                """INSERT INTO coord_runs
                   (run_id, corpus_kind, model_label, candidate_id, slice, tier, strict_digest, manifest_json, created_at)
                   VALUES (?, ?, ?, ?, ?, 'public', ?, ?, ?)""",
                (
                    run_id,
                    corpus_kind,
                    str(run_manifest["model_label"]),
                    candidate_id,
                    slice_name,
                    1 if strict_digest else 0,
                    json.dumps(run_manifest, sort_keys=True),
                    now,
                ),
            )
            for u in units:
                uid = int(u["unit_id"])
                gmeta = validated_gold[uid]
                d1_meta = {
                    "slice": str(u["slice"]),
                    "hardware_class": u.get("hardware_class"),
                    "n_scored_tokens": int(u["n_scored_tokens"]),
                    "gold_key": str(gmeta["gold_key"]),
                    "gold_sha256": str(gmeta["gold_sha256"]),
                }
                self.conn.execute(
                    """INSERT INTO eval_units
                       (run_id, step, unit_id, input_key, input_sha256, input_size,
                        ready, quorum_required, state, metadata_json, updated_at)
                       VALUES (?, 0, ?, ?, ?, ?, 1, ?, 'open', ?, ?)""",
                    (
                        run_id,
                        uid,
                        str(u["input_key"]),
                        str(u["input_sha256"]),
                        int(u["input_size"]),
                        int(u["quorum_required"]),
                        json.dumps(d1_meta, sort_keys=True),
                        now,
                    ),
                )
                self.conn.execute(
                    """INSERT INTO coord_units
                       (run_id, step, unit_id, tier, slice, hardware_class, gold_key, gold_sha256,
                        base_quorum_required, coord_state, agreement_mode, unit_meta_json, updated_at)
                       VALUES (?, 0, ?, 'public', ?, ?, ?, ?, ?, 'open', NULL, ?, ?)""",
                    (
                        run_id,
                        uid,
                        str(u["slice"]),
                        u.get("hardware_class"),
                        str(gmeta["gold_key"]),
                        str(gmeta["gold_sha256"]),
                        int(u["quorum_required"]),
                        json.dumps(u, sort_keys=True),
                        now,
                    ),
                )

        sealed = manifest_path.with_suffix(".tmp")
        sealed.write_text(json.dumps(run_manifest, sort_keys=True) + "\n")
        sealed.replace(manifest_path)

    def _expire_stale_leases(self, run_id: str, now_ms: int) -> None:
        self.conn.execute(
            "UPDATE eval_leases SET state = 'expired' WHERE run_id = ? AND state = 'claimed' AND expires_at <= ?",
            (run_id, now_ms),
        )

    def _assert_not_quarantined(self, run_id: str, user_id: int) -> None:
        strike_row = self.conn.execute(
            "SELECT quarantined FROM eval_strikes WHERE run_id = ? AND user_id = ?",
            (run_id, int(user_id)),
        ).fetchone()
        if strike_row is not None and int(strike_row["quarantined"]) == 1:
            raise PermissionError(f"user {user_id} is quarantined on run {run_id}")

    def claim_shard(
        self,
        run_id: str,
        user_id: int,
        worker_id: str,
        hardware_class: str,
        *,
        request_id: str | None = None,
        lease_seconds: int = 3600,
        now_ms: int | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim one eligible public work unit (aligned with Campfire runs.ts:1481-1640)."""
        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        deferred_exc: Exception | None = None

        with self._write_tx():
            run = self.conn.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
            if run is None:
                raise ValueError(f"Unknown run_id {run_id!r}")
            c_run = self.conn.execute("SELECT * FROM coord_runs WHERE run_id = ?", (run_id,)).fetchone()
            if c_run is None or c_run["tier"] != "public":
                raise ValueError(f"run {run_id}: missing public coordinator metadata")
            if run["status"] != "active":
                return None

            self._expire_stale_leases(run_id, now)
            # Align with runs.ts:1481: check quarantine BEFORE idempotent request_id replay,
            # deferring the exception until after commit so expired leases stay persisted.
            try:
                self._assert_not_quarantined(run_id, int(user_id))
            except PermissionError as exc:
                deferred_exc = exc

            # Align with runs.ts:1484-1502: only replay an active non-expired 'claimed' lease.
            if deferred_exc is None and request_id is not None:
                prev = self.conn.execute(
                    "SELECT * FROM eval_leases WHERE user_id = ? AND request_id = ?",
                    (int(user_id), str(request_id)),
                ).fetchone()
                if prev is not None:
                    if prev["run_id"] != run_id:
                        deferred_exc = ValueError("request_id already bound to another run")
                    elif prev["state"] == "claimed" and int(prev["expires_at"]) > now:
                        u_row = self.conn.execute(
                            "SELECT * FROM eval_units WHERE run_id = ? AND step = 0 AND unit_id = ?",
                            (run_id, int(prev["unit_id"])),
                        ).fetchone()
                        cu_row = self.conn.execute(
                            "SELECT * FROM coord_units WHERE run_id = ? AND step = 0 AND unit_id = ?",
                            (run_id, int(prev["unit_id"])),
                        ).fetchone()
                        if u_row is None or cu_row is None or cu_row["tier"] != "public":
                            raise ValueError(f"unit {prev['unit_id']}: missing public unit binding")
                        umeta = json.loads(cu_row["unit_meta_json"])
                        _validate_unit_input_npz(
                            self.store_dir,
                            umeta,
                            expected_slice=str(c_run["slice"]),
                            expected_run_id=run_id,
                        )
                        return self._format_lease_response(prev, u_row, cu_row)
                    else:
                        deferred_exc = ValueError(f"request_id {request_id!r} already settled (state={prev['state']})")

            if deferred_exc is None:
                active_claims = int(
                    self.conn.execute(
                        "SELECT COUNT(*) FROM eval_leases WHERE run_id = ? AND user_id = ? AND state = 'claimed' AND expires_at > ?",
                        (run_id, int(user_id), now),
                    ).fetchone()[0]
                )
                if active_claims >= int(run["claim_cap"]):
                    deferred_exc = PermissionError(
                        f"user {user_id} reached claim_cap={int(run['claim_cap'])} on run {run_id}"
                    )

            if deferred_exc is None:
                units = self.conn.execute(
                    """SELECT u.*, c.tier AS coord_tier, c.slice AS coord_slice, c.hardware_class AS coord_hw,
                              c.gold_key, c.gold_sha256, c.coord_state, c.unit_meta_json
                       FROM eval_units u
                       JOIN coord_units c ON c.run_id = u.run_id AND c.step = u.step AND c.unit_id = u.unit_id
                       WHERE u.run_id = ? AND u.step = 0 AND u.state = 'open' AND u.ready = 1
                       ORDER BY CASE WHEN c.coord_state = 'split' THEN 0 ELSE 1 END, u.unit_id ASC""",
                    (run_id,),
                ).fetchall()

                for u in units:
                    if u["coord_tier"] != "public":
                        continue
                    if u["coord_hw"] is not None and u["coord_hw"] != hardware_class:
                        continue
                    uid = int(u["unit_id"])
                    q_req = int(u["quorum_required"])
                    active_leases = self.conn.execute(
                        """SELECT user_id, state FROM eval_leases
                           WHERE run_id = ? AND step = 0 AND unit_id = ? AND state IN ('claimed', 'submitted', 'accepted')""",
                        (run_id, uid),
                    ).fetchall()
                    if len(active_leases) >= q_req:
                        continue
                    # Anti-self-quorum: a user can NEVER hold/submit/accept more than 1 lease on the same unit.
                    if any(int(al["user_id"]) == int(user_id) for al in active_leases):
                        continue
                    # Prevent previously rejected users from reclaiming the same unit as tie-breaker.
                    prev_rej = self.conn.execute(
                        "SELECT 1 FROM eval_leases WHERE run_id = ? AND step = 0 AND unit_id = ? AND user_id = ? AND state = 'rejected'",
                        (run_id, uid, int(user_id)),
                    ).fetchone()
                    if prev_rej is not None:
                        continue

                    # Validate actual input .npz on disk BEFORE dispatch (fail closed on tampering/airgap violation).
                    umeta = json.loads(u["unit_meta_json"])
                    _validate_unit_input_npz(
                        self.store_dir,
                        umeta,
                        expected_slice=str(c_run["slice"]),
                        expected_run_id=run_id,
                    )

                    lease_id = f"ls_{uuid.uuid4().hex[:16]}"
                    q_mode = 1 if q_req > 1 else 0
                    expires_at = now + int(lease_seconds) * 1000
                    cur_ins = self.conn.execute(
                        """INSERT INTO eval_leases
                           (lease_id, run_id, step, unit_id, user_id, worker_id, hardware_class,
                            quorum_mode, state, request_id, claimed_at, expires_at)
                           SELECT ?, ?, 0, ?, ?, ?, ?, ?, 'claimed', ?, ?, ?
                           WHERE EXISTS (
                             SELECT 1 FROM eval_units
                             WHERE run_id = ? AND step = 0 AND unit_id = ? AND state = 'open' AND ready = 1
                           )""",
                        (
                            lease_id,
                            run_id,
                            uid,
                            int(user_id),
                            str(worker_id),
                            str(hardware_class),
                            q_mode,
                            request_id,
                            now,
                            expires_at,
                            run_id,
                            uid,
                        ),
                    )
                    if cur_ins.rowcount != 1:
                        continue
                    l_row = self.conn.execute("SELECT * FROM eval_leases WHERE lease_id = ?", (lease_id,)).fetchone()
                    u_row = self.conn.execute(
                        "SELECT * FROM eval_units WHERE run_id = ? AND step = 0 AND unit_id = ?",
                        (run_id, uid),
                    ).fetchone()
                    cu_row = self.conn.execute(
                        "SELECT * FROM coord_units WHERE run_id = ? AND step = 0 AND unit_id = ?",
                        (run_id, uid),
                    ).fetchone()
                    return self._format_lease_response(l_row, u_row, cu_row)

        if deferred_exc is not None:
            raise deferred_exc
        return None

    def _format_lease_response(
        self,
        lease_row: sqlite3.Row,
        unit_row: sqlite3.Row,
        coord_unit_row: sqlite3.Row,
    ) -> dict[str, Any]:
        # Audit 3 P0-3: strip quorum_required from worker lease responses and unit_meta so a
        # malicious worker cannot selectively cheat on single-worker (non-quorum) units.
        umeta = json.loads(coord_unit_row["unit_meta_json"])
        if isinstance(umeta, dict):
            umeta.pop("quorum_required", None)
        return {
            "lease_id": str(lease_row["lease_id"]),
            "run_id": str(lease_row["run_id"]),
            "unit_id": int(lease_row["unit_id"]),
            "user_id": int(lease_row["user_id"]),
            "hardware_class": str(lease_row["hardware_class"]),
            "input_key": str(unit_row["input_key"]),
            "input_sha256": str(unit_row["input_sha256"]),
            "gold_key": str(coord_unit_row["gold_key"]),
            "gold_sha256": str(coord_unit_row["gold_sha256"]),
            "expires_at": int(lease_row["expires_at"]),
            "unit_meta": umeta,
        }

    def submit_shard(
        self,
        lease_id: str,
        user_id: int,
        payload: dict[str, Any],
        *,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Phase-A gate: enforce quarantine/lease/structural parity and persist submission JSON."""
        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        expired_err: str | None = None

        with self._write_tx():
            lease = self.conn.execute("SELECT * FROM eval_leases WHERE lease_id = ?", (lease_id,)).fetchone()
            if lease is None:
                raise ValueError(f"Unknown lease_id {lease_id!r}")
            if int(lease["user_id"]) != int(user_id):
                raise PermissionError("Lease belongs to another user")
            run_id = str(lease["run_id"])
            # Align with runs.ts:1653: quarantined contributor cannot submit pending leases.
            self._assert_not_quarantined(run_id, int(user_id))
            if lease["state"] != "claimed":
                raise ValueError(f"Lease {lease_id} is in state {lease['state']!r}, expected 'claimed'")
            if int(lease["expires_at"]) <= now:
                self.conn.execute(
                    "UPDATE eval_leases SET state = 'expired' WHERE lease_id = ? AND state = 'claimed'",
                    (lease_id,),
                )
                # Commit the expiry transition BEFORE raising so the lease never rolls back to 'claimed'.
                expired_err = f"Lease {lease_id} expired"
            if expired_err is None:
                cu = self.conn.execute(
                    "SELECT * FROM coord_units WHERE run_id = ? AND step = 0 AND unit_id = ?",
                    (run_id, int(lease["unit_id"])),
                ).fetchone()
                c_run = self.conn.execute("SELECT * FROM coord_runs WHERE run_id = ?", (run_id,)).fetchone()
                if cu is None or c_run is None or cu["tier"] != "public" or c_run["tier"] != "public":
                    raise ValueError("private_vault airgap violation: unit or run is not public")

                unit_meta = json.loads(cu["unit_meta_json"])
                if c_run["candidate_id"] is not None and payload.get("candidate_id") != c_run["candidate_id"]:
                    raise ValueError(
                        f"candidate_id mismatch: submission {payload.get('candidate_id')!r} != pinned {c_run['candidate_id']!r}"
                    )
                if payload.get("hardware_class") != lease["hardware_class"]:
                    raise ValueError(
                        f"hardware_class mismatch: submission {payload.get('hardware_class')!r} != lease {lease['hardware_class']!r}"
                    )

                _validate_unit_input_npz(
                    self.store_dir,
                    unit_meta,
                    expected_slice=str(c_run["slice"]),
                    expected_run_id=run_id,
                )
                pinned = json.loads(c_run["manifest_json"])["teacher_binding"]
                if payload.get("teacher_binding") != pinned or payload.get("topk") != pinned["topk_k"]:
                    raise ValueError("Submission teacher binding mismatch")
                load_and_validate_gold_ref(self.store_dir, unit_meta, expected_gold_sha=cu["gold_sha256"])
                _reconcile_submission_structure(
                    payload,
                    unit_meta,
                    expected_run_id=run_id,
                    expected_lease_id=lease_id,
                    expected_gold_sha=str(cu["gold_sha256"]),
                )

                out_rel = f"outputs/s0000_u{int(lease['unit_id']):05d}_{lease_id}.json"
                out_fp = self.store_dir / out_rel
                out_fp.parent.mkdir(parents=True, exist_ok=True)
                raw_bytes = _canonical_json_bytes(payload)
                out_fp.write_bytes(raw_bytes)
                out_sha = _sha256_bytes(raw_bytes)
                top1_sha = str(payload["digests"]["top1_sha256"])

                cur = self.conn.execute(
                    """UPDATE eval_leases
                       SET state = 'submitted', submitted_at = ?, output_key = ?, output_sha256 = ?, top1_sha256 = ?
                       WHERE lease_id = ? AND state = 'claimed' AND expires_at > ?""",
                    (now, out_rel, out_sha, top1_sha, lease_id, now),
                )
                if cur.rowcount != 1:
                    raise ValueError(f"Lease {lease_id} state changed concurrently")
                return {"lease_id": lease_id, "state": "submitted", "output_key": out_rel, "output_sha256": out_sha}

        raise ValueError(expired_err)

    def _reject_lease_and_strike_once(
        self,
        run_id: str,
        lease_id: str,
        user_id: int,
        reason: str,
        threshold: int,
        now_ms: int,
    ) -> dict[str, Any] | None:
        """Atomically transition one submitted lease to rejected and record at most one strike (runs.ts:2551-2575)."""
        cur = self.conn.execute(
            """UPDATE eval_leases
               SET state = 'rejected', verified_at = ?, reject_reason = ?
               WHERE lease_id = ? AND state = 'submitted'""",
            (now_ms, reason, lease_id),
        )
        if cur.rowcount != 1:
            return None

        # Schema-level once-per-lease strike guard.
        ins = self.conn.execute(
            """INSERT OR IGNORE INTO coord_strike_leases (lease_id, run_id, user_id, reason, recorded_at)
               VALUES (?, ?, ?, ?, ?)""",
            (lease_id, run_id, int(user_id), reason, now_ms),
        )
        if ins.rowcount != 1:
            return None

        # Atomic SQL increment matching Campfire runs.ts:2559-2566.
        self.conn.execute(
            """INSERT INTO eval_strikes (run_id, user_id, strikes, quarantined, last_reason, updated_at)
               VALUES (?, ?, 1, CASE WHEN 1 >= ? THEN 1 ELSE 0 END, ?, ?)
               ON CONFLICT(run_id, user_id) DO UPDATE SET
                 strikes = eval_strikes.strikes + 1,
                 quarantined = CASE WHEN eval_strikes.strikes + 1 >= ? THEN 1 ELSE eval_strikes.quarantined END,
                 last_reason = excluded.last_reason,
                 updated_at = excluded.updated_at""",
            (run_id, int(user_id), threshold, reason, now_ms, threshold),
        )
        srow = self.conn.execute(
            "SELECT strikes, quarantined FROM eval_strikes WHERE run_id = ? AND user_id = ?",
            (run_id, int(user_id)),
        ).fetchone()
        quarantined = bool(int(srow["quarantined"]))
        # Align with runs.ts:2571-2575: immediately cancel all other claimed leases of a quarantined contributor.
        if quarantined:
            self.conn.execute(
                """UPDATE eval_leases
                   SET state = 'cancelled', reject_reason = 'contributor_quarantined'
                   WHERE run_id = ? AND user_id = ? AND state = 'claimed'""",
                (run_id, int(user_id)),
            )
        return {"user_id": int(user_id), "lease_id": lease_id, "strikes": int(srow["strikes"]), "quarantined": quarantined}

    def _accept_lease_once(self, lease_id: str, now_ms: int) -> bool:
        cur = self.conn.execute(
            """UPDATE eval_leases
               SET state = 'accepted', verified_at = ?
               WHERE lease_id = ? AND state = 'submitted'""",
            (now_ms, lease_id),
        )
        return cur.rowcount == 1

    def verify_unit(
        self,
        run_id: str,
        unit_id: int,
        *,
        min_spot_top1_agreement: float = DEFAULT_MIN_SPOT_TOP1_AGREEMENT,
        kl_atol: float = DEFAULT_KL_ATOL,
        kl_rtol: float = DEFAULT_KL_RTOL,
        top1_rate_tol: float = DEFAULT_TOP1_RATE_TOL,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Phase-B coordinator gate: atomic gold spot-checks, quorum digest consensus, and once-per-lease strikes."""
        now = int(time.time() * 1000) if now_ms is None else int(now_ms)

        with self._write_tx():
            run = self.conn.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
            c_run = self.conn.execute("SELECT * FROM coord_runs WHERE run_id = ?", (run_id,)).fetchone()
            unit = self.conn.execute(
                "SELECT * FROM eval_units WHERE run_id = ? AND step = 0 AND unit_id = ?",
                (run_id, int(unit_id)),
            ).fetchone()
            c_unit = self.conn.execute(
                "SELECT * FROM coord_units WHERE run_id = ? AND step = 0 AND unit_id = ?",
                (run_id, int(unit_id)),
            ).fetchone()
            if run is None or c_run is None or unit is None or c_unit is None:
                raise ValueError(f"Unknown run/unit ({run_id!r}, {unit_id})")
            if unit["state"] == "done" or c_unit["coord_state"] == "done":
                return {
                    "unit_id": unit_id,
                    "state": "done",
                    "d1_unit_state": "done",
                    "agreement_mode": c_unit["agreement_mode"],
                    **_verification(int(c_unit["agreement_mode"] in ("exact_digest", "tolerant_quorum_pass")), 1),
                    "strikes_issued": [],
                }
            if unit["state"] == "disabled" or c_unit["coord_state"] == "escalated":
                return {
                    "unit_id": unit_id,
                    "state": "escalated",
                    "d1_unit_state": str(unit["state"]),
                    "agreement_mode": c_unit["agreement_mode"],
                    "strikes_issued": [],
                }

            unit_meta = json.loads(c_unit["unit_meta_json"])
            gold, _ = load_and_validate_gold_ref(
                self.store_dir, unit_meta, expected_gold_sha=str(c_unit["gold_sha256"])
            )
            strict_digest = bool(int(c_run["strict_digest"]))
            strike_threshold = int(run["strike_threshold"])

            submitted = self.conn.execute(
                """SELECT * FROM eval_leases
                   WHERE run_id = ? AND step = 0 AND unit_id = ? AND state = 'submitted'
                   ORDER BY submitted_at ASC, lease_id ASC""",
                (run_id, int(unit_id)),
            ).fetchall()

            valid_subs: list[tuple[sqlite3.Row, dict[str, Any]]] = []
            strikes_issued: list[dict[str, Any]] = []
            for lrow in submitted:
                lid = str(lrow["lease_id"])
                uid_u = int(lrow["user_id"])
                out_fp = _safe_store_path(self.store_dir, str(lrow["output_key"]), f"lease {lid} output_key")
                if not out_fp.exists() or _sha256_file(out_fp) != str(lrow["output_sha256"]):
                    st_info = self._reject_lease_and_strike_once(
                        run_id, lid, uid_u, "output_sha256_mismatch", strike_threshold, now
                    )
                    if st_info is not None:
                        strikes_issued.append(st_info)
                    continue
                payload = json.loads(out_fp.read_text(encoding="utf-8"))
                try:
                    _reconcile_submission_structure(
                        payload,
                        unit_meta,
                        expected_run_id=run_id,
                        expected_lease_id=lid,
                        expected_gold_sha=str(c_unit["gold_sha256"]),
                    )
                except ValueError as exc:
                    st_info = self._reject_lease_and_strike_once(
                        run_id, lid, uid_u, f"phase_b_structure: {exc}", strike_threshold, now
                    )
                    if st_info is not None:
                        strikes_issued.append(st_info)
                    continue
                ok_spot, spot_msg = _check_gold_spot_consistency(payload, self.store_dir, unit_meta, gold)
                if not ok_spot:
                    st_info = self._reject_lease_and_strike_once(
                        run_id, lid, uid_u, spot_msg, strike_threshold, now
                    )
                    if st_info is not None:
                        strikes_issued.append(st_info)
                    continue
                valid_subs.append((lrow, payload))

            q_req = int(unit["quorum_required"])
            if len(valid_subs) < q_req:
                return {
                    "unit_id": unit_id,
                    "state": str(c_unit["coord_state"]),
                    "d1_unit_state": str(unit["state"]),
                    "waiting_for": q_req - len(valid_subs),
                    "strikes_issued": strikes_issued,
                }

            # Single-worker unit (quorum_required == 1): accept verified submission.
            if q_req == 1:
                lrow, _ = valid_subs[0]
                lid = str(lrow["lease_id"])
                if not self._accept_lease_once(lid, now):
                    raise RuntimeError(f"unit {unit_id}: lease {lid} state changed concurrently")
                acc_n = int(
                    self.conn.execute(
                        "SELECT COUNT(*) FROM eval_leases WHERE run_id = ? AND step = 0 AND unit_id = ? AND state = 'accepted'",
                        (run_id, int(unit_id)),
                    ).fetchone()[0]
                )
                if acc_n >= q_req:
                    self.conn.execute(
                        "UPDATE eval_units SET state = 'done', updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                        (now, run_id, int(unit_id)),
                    )
                    self.conn.execute(
                        """UPDATE coord_units
                           SET coord_state = 'done', agreement_mode = 'single_spot_only', updated_at = ?
                           WHERE run_id = ? AND step = 0 AND unit_id = ?""",
                        (now, run_id, int(unit_id)),
                    )
                return {
                    "unit_id": unit_id,
                    "state": "done",
                    "d1_unit_state": "done",
                    "agreement_mode": "single_spot_only",
                    **_verification(0, 1),
                    "accepted_leases": [lid],
                    "strikes_issued": strikes_issued,
                }

            # Multi-worker quorum unit (v1 bounded to quorum_required in {2, 3}): simple agreeing-pair check.
            if q_req not in (2, 3):
                raise RuntimeError(f"unit {unit_id}: Campfire Eval Mode v1 bounds quorum_required to 1..3, got {q_req}")
            distinct_users = {int(lrow["user_id"]) for lrow, _ in valid_subs}
            if len(distinct_users) < 2:
                raise RuntimeError(f"unit {unit_id}: self-quorum invariant violated")

            n = len(valid_subs)
            if n not in (2, 3):
                raise RuntimeError(f"unit {unit_id}: expected 2 or 3 submitted quorum leases in v1, got {n}")

            agreeing_pairs: list[tuple[int, int]] = []
            pair_modes: dict[tuple[int, int], dict[str, Any]] = {}
            for i in range(n):
                for j in range(i + 1, n):
                    cmp = _compare_quorum_pair(
                        valid_subs[i][1],
                        valid_subs[j][1],
                        strict_digest=strict_digest,
                        min_spot_top1_agreement=min_spot_top1_agreement,
                        kl_atol=kl_atol,
                        kl_rtol=kl_rtol,
                        top1_rate_tol=top1_rate_tol,
                    )
                    pair_modes[(i, j)] = cmp
                    if cmp["agreed"]:
                        agreeing_pairs.append((i, j))

            # Case 1: Initial 2-worker quorum (n == 2).
            if n == 2:
                if len(agreeing_pairs) == 1:
                    agg_mode = str(pair_modes[(0, 1)]["mode"])
                    accepted_ids: list[str] = []
                    for lrow, _ in valid_subs:
                        lid = str(lrow["lease_id"])
                        if not self._accept_lease_once(lid, now):
                            raise RuntimeError(f"unit {unit_id}: lease {lid} state changed concurrently")
                        accepted_ids.append(lid)
                    self.conn.execute(
                        "UPDATE eval_units SET state = 'done', updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                        (now, run_id, int(unit_id)),
                    )
                    self.conn.execute(
                        """UPDATE coord_units
                           SET coord_state = 'done', agreement_mode = ?, updated_at = ?
                           WHERE run_id = ? AND step = 0 AND unit_id = ?""",
                        (agg_mode, now, run_id, int(unit_id)),
                    )
                    return {
                        "unit_id": unit_id,
                        "state": "done",
                        "d1_unit_state": "done",
                        "agreement_mode": agg_mode,
                        **_verification(1, 1),
                        "accepted_leases": accepted_ids,
                        "rejected_leases": [],
                        "strikes_issued": strikes_issued,
                    }

                # 2-way disagreement: hold both leases, keep D1 unit 'open', raise D1 quorum_required = 3,
                # and record coordinator state 'split' for a 3rd distinct tie-breaker.
                for lrow, _ in valid_subs:
                    self.conn.execute(
                        """UPDATE eval_leases
                           SET held_at = ?, hold_reason = 'quorum_2way_split'
                           WHERE lease_id = ? AND state = 'submitted'""",
                        (now, str(lrow["lease_id"])),
                    )
                self.conn.execute(
                    "UPDATE eval_units SET quorum_required = 3, updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                    (now, run_id, int(unit_id)),
                )
                self.conn.execute(
                    "UPDATE coord_units SET coord_state = 'split', updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                    (now, run_id, int(unit_id)),
                )
                return {
                    "unit_id": unit_id,
                    "state": "split",
                    "d1_unit_state": "open",
                    "quorum_required": 3,
                    "pair_detail": pair_modes[(0, 1)],
                    "strikes_issued": strikes_issued,
                }

            # Case 2: 3-worker tie-breaker (n == 3, exhaustive over 0, 1, 2, or 3 agreeing pairs).
            if len(agreeing_pairs) == 3:
                # All 3 submissions mutually agree -> accept all 3 cleanly.
                modes_used = {pair_modes[p]["mode"] for p in agreeing_pairs}
                agg_mode = "exact_digest" if modes_used == {"exact_digest"} else "tolerant_quorum_pass"
                accepted_ids = []
                for lrow, _ in valid_subs:
                    lid = str(lrow["lease_id"])
                    if not self._accept_lease_once(lid, now):
                        raise RuntimeError(f"unit {unit_id}: lease {lid} state changed concurrently")
                    accepted_ids.append(lid)
                self.conn.execute(
                    "UPDATE eval_units SET state = 'done', updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                    (now, run_id, int(unit_id)),
                )
                self.conn.execute(
                    """UPDATE coord_units
                       SET coord_state = 'done', agreement_mode = ?, updated_at = ?
                       WHERE run_id = ? AND step = 0 AND unit_id = ?""",
                    (agg_mode, now, run_id, int(unit_id)),
                )
                return {
                    "unit_id": unit_id,
                    "state": "done",
                    "d1_unit_state": "done",
                    "agreement_mode": agg_mode,
                    **_verification(1, 1),
                    "accepted_leases": accepted_ids,
                    "rejected_leases": [],
                    "strikes_issued": strikes_issued,
                }

            if len(agreeing_pairs) == 1:
                # Unique agreeing pair (a, b) with 1 strictly disjoint outlier c.
                # D1-safe sequencing (runs.ts:1522-1529, 1569-1573, 1623, 2524-2532, 2946-2965):
                #   1. In ONE upsert, lower run_units.quorum_required = 2 AND set ready = 0 (ready=false)
                #      FIRST while all 3 leases are still active. Setting ready = 0 closes BOTH new
                #      claims and any interleaved claim that already cached quorum_required = 3 at
                #      runs.ts:1522-1524 before outlier rejection, because the atomic claim INSERT at
                #      runs.ts:1623 requires `state = 'open' AND ready = 1`.
                #   2. Reject the outlier lease with once-per-lease strike (active drops 3 -> 2).
                #   3. Accept the 2 agreeing leases so COUNT(accepted) == 2 >= 2 transitions state = 'done'.
                pair = agreeing_pairs[0]
                a, b = pair
                outlier = 3 - a - b
                agg_mode = str(pair_modes[pair]["mode"])

                self.conn.execute(
                    "UPDATE eval_units SET quorum_required = 2, ready = 0, updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                    (now, run_id, int(unit_id)),
                )

                out_row = valid_subs[outlier][0]
                out_lid = str(out_row["lease_id"])
                rejected_ids: list[str] = []
                st_info = self._reject_lease_and_strike_once(
                    run_id, out_lid, int(out_row["user_id"]), "quorum_outlier", strike_threshold, now
                )
                if st_info is not None:
                    rejected_ids.append(out_lid)
                    strikes_issued.append(st_info)

                accepted_ids = []
                for idx in (a, b):
                    lid = str(valid_subs[idx][0]["lease_id"])
                    if not self._accept_lease_once(lid, now):
                        raise RuntimeError(f"unit {unit_id}: lease {lid} state changed concurrently")
                    accepted_ids.append(lid)

                acc_n = int(
                    self.conn.execute(
                        "SELECT COUNT(*) FROM eval_leases WHERE run_id = ? AND step = 0 AND unit_id = ? AND state = 'accepted'",
                        (run_id, int(unit_id)),
                    ).fetchone()[0]
                )
                if acc_n < 2:
                    raise RuntimeError(f"unit {unit_id}: accepted count {acc_n} < quorum_required 2")
                self.conn.execute(
                    "UPDATE eval_units SET state = 'done', updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                    (now, run_id, int(unit_id)),
                )
                self.conn.execute(
                    """UPDATE coord_units
                       SET coord_state = 'done', agreement_mode = ?, updated_at = ?
                       WHERE run_id = ? AND step = 0 AND unit_id = ?""",
                    (agg_mode, now, run_id, int(unit_id)),
                )
                return {
                    "unit_id": unit_id,
                    "state": "done",
                    "d1_unit_state": "done",
                    "agreement_mode": agg_mode,
                    **_verification(1, 1),
                    "accepted_leases": accepted_ids,
                    "rejected_leases": rejected_ids,
                    "strikes_issued": strikes_issued,
                }

            if len(agreeing_pairs) == 2:
                # Non-transitive ambiguity (A != B while C agrees with both A and B; no unique outlier):
                # D1-safe sequencing: disable run_units (state = 'disabled', ready = 0) FIRST BEFORE
                # cancelling leases so no new or interleaved claim is eligible (runs.ts:1522-1524, 1623).
                # Zero strikes issued.
                self.conn.execute(
                    "UPDATE eval_units SET state = 'disabled', ready = 0, updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                    (now, run_id, int(unit_id)),
                )
                cancelled_ids: list[str] = []
                for lrow, _ in valid_subs:
                    lid = str(lrow["lease_id"])
                    cur = self.conn.execute(
                        """UPDATE eval_leases
                           SET state = 'cancelled', verified_at = ?, reject_reason = 'quorum_ambiguous_escalation'
                           WHERE lease_id = ? AND state = 'submitted'""",
                        (now, lid),
                    )
                    if cur.rowcount == 1:
                        cancelled_ids.append(lid)
                self.conn.execute(
                    """UPDATE coord_units
                       SET coord_state = 'escalated', agreement_mode = 'quorum_ambiguous_escalation', updated_at = ?
                       WHERE run_id = ? AND step = 0 AND unit_id = ?""",
                    (now, run_id, int(unit_id)),
                )
                return {
                    "unit_id": unit_id,
                    "state": "escalated",
                    "d1_unit_state": "disabled",
                    "agreement_mode": "quorum_ambiguous_escalation",
                    "cancelled_leases": cancelled_ids,
                    "strikes_issued": strikes_issued,
                }

            # 0 agreeing pairs (3-way total disagreement):
            # D1-safe sequencing: disable run_units (state = 'disabled', ready = 0) FIRST BEFORE
            # rejecting leases so no new or interleaved claim is eligible (runs.ts:1522-1524, 1623).
            self.conn.execute(
                "UPDATE eval_units SET state = 'disabled', ready = 0, updated_at = ? WHERE run_id = ? AND step = 0 AND unit_id = ?",
                (now, run_id, int(unit_id)),
            )
            for lrow, _ in valid_subs:
                st_info = self._reject_lease_and_strike_once(
                    run_id, str(lrow["lease_id"]), int(lrow["user_id"]), "quorum_3way_split", strike_threshold, now
                )
                if st_info is not None:
                    strikes_issued.append(st_info)
            self.conn.execute(
                """UPDATE coord_units
                   SET coord_state = 'escalated', agreement_mode = 'quorum_3way_split', updated_at = ?
                   WHERE run_id = ? AND step = 0 AND unit_id = ?""",
                (now, run_id, int(unit_id)),
            )
            return {
                "unit_id": unit_id,
                "state": "escalated",
                "d1_unit_state": "disabled",
                "agreement_mode": "quorum_3way_split",
                "strikes_issued": strikes_issued,
            }

    def aggregate_run(
        self,
        run_id: str,
        *,
        hardware_class: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Aggregate accepted public shards into (quantmark_compare_json, leaderboard_json)."""
        run = self.conn.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
        c_run = self.conn.execute("SELECT * FROM coord_runs WHERE run_id = ?", (run_id,)).fetchone()
        if run is None or c_run is None:
            raise ValueError(f"Unknown run_id {run_id!r}")
        if c_run["tier"] != "public":
            raise ValueError(f"run {run_id}: private_vault airgap violation")
        run_manifest = json.loads(c_run["manifest_json"])

        declared_hw = list(run_manifest.get("hardware_classes") or [])
        manifest_units = list(run_manifest.get("units") or [])
        if len(manifest_units) != int(run_manifest.get("total_units", -1)):
            raise ValueError(f"run {run_id}: manifest unit list does not match total_units")

        if hardware_class is not None:
            if declared_hw and hardware_class not in declared_hw:
                raise ValueError(f"run {run_id}: unknown hardware_class {hardware_class!r} (expected one of {declared_hw})")
            expected_units = [u for u in manifest_units if u.get("hardware_class") == hardware_class]
            units = self.conn.execute(
                """SELECT u.*, c.tier AS coord_tier, c.slice AS coord_slice, c.hardware_class AS coord_hw,
                          c.base_quorum_required, c.coord_state, c.agreement_mode, c.unit_meta_json
                   FROM eval_units u
                   JOIN coord_units c ON c.run_id = u.run_id AND c.step = u.step AND c.unit_id = u.unit_id
                   WHERE u.run_id = ? AND u.step = 0 AND c.hardware_class = ?
                   ORDER BY u.unit_id ASC""",
                (run_id, hardware_class),
            ).fetchall()
        else:
            expected_units = manifest_units
            units = self.conn.execute(
                """SELECT u.*, c.tier AS coord_tier, c.slice AS coord_slice, c.hardware_class AS coord_hw,
                          c.base_quorum_required, c.coord_state, c.agreement_mode, c.unit_meta_json
                   FROM eval_units u
                   JOIN coord_units c ON c.run_id = u.run_id AND c.step = u.step AND c.unit_id = u.unit_id
                   WHERE u.run_id = ? AND u.step = 0
                   ORDER BY u.unit_id ASC""",
                (run_id,),
            ).fetchall()

        if not expected_units or not units:
            raise ValueError(f"run {run_id}: no units found (hardware_class={hardware_class!r})")

        expected_unit_ids = sorted(int(u["unit_id"]) for u in expected_units)
        actual_unit_ids = [int(u["unit_id"]) for u in units]
        if actual_unit_ids != expected_unit_ids:
            raise ValueError(
                f"run {run_id}: incomplete or mismatched unit set in DB "
                f"(got {len(actual_unit_ids)} units, expected {len(expected_unit_ids)})"
            )

        incomplete = [int(u["unit_id"]) for u in units if u["state"] != "done" or u["coord_state"] != "done"]
        if incomplete:
            raise ValueError(f"run {run_id}: cannot aggregate with incomplete unit(s): {incomplete[:5]}")

        multi_hw_unfiltered = hardware_class is None and len(declared_hw) > 1
        expected_row_ids_ordered: list[str] = []
        for eu in sorted(expected_units, key=lambda x: int(x["unit_id"])):
            for rid in eu["row_ids"]:
                expected_row_ids_ordered.append(f"{rid}@{eu['hardware_class']}" if multi_hw_unfiltered else str(rid))
        expected_row_count = int(run_manifest["public_rows"]) * (
            1 if hardware_class is not None else max(1, len(declared_hw))
        )
        if len(expected_row_ids_ordered) != expected_row_count:
            raise ValueError(
                f"run {run_id}: expected row count mismatch ({len(expected_row_ids_ordered)} != {expected_row_count})"
            )

        # Collect accepted submissions per unit and average quorum-accepted rows deterministically.
        row_kl: list[float] = []
        row_domains: list[str] = []
        row_tokens: list[int] = []
        row_tiers: list[str] = []
        row_slices: list[str] = []
        row_ids: list[str] = []
        row_top1: list[float] = []
        pos_bucket_kl: dict[str, list[float]] = {b: [] for b in POS_BUCKET_NAMES}
        pos_bucket_tokens: dict[str, list[int]] = {b: [] for b in POS_BUCKET_NAMES}
        pos_bucket_rows: dict[str, list[int]] = {b: [] for b in POS_BUCKET_NAMES}

        agreement_counts: dict[str, int] = {}
        hw_seen: set[str] = set()
        candidates_seen: set[str] = set()
        seen_row_ids: set[str] = set()
        expected_quorum_units = 0

        for u in units:
            uid = int(u["unit_id"])
            unit_meta = json.loads(u["unit_meta_json"])
            _, gold_meta = load_and_validate_gold_ref(
                self.store_dir, unit_meta, expected_gold_sha=json.loads(u["metadata_json"])["gold_sha256"])
            _check_teacher(run_manifest, gold_meta)
            if u["coord_tier"] != "public":
                raise ValueError(f"unit {uid}: private_vault airgap violation during aggregation")
            mode = str(u["agreement_mode"] or "unknown")
            agreement_counts[mode] = agreement_counts.get(mode, 0) + 1
            if int(u["base_quorum_required"]) >= 2:
                expected_quorum_units += 1

            acc_leases = self.conn.execute(
                """SELECT * FROM eval_leases
                   WHERE run_id = ? AND step = 0 AND unit_id = ? AND state = 'accepted'
                   ORDER BY lease_id ASC""",
                (run_id, uid),
            ).fetchall()
            if not acc_leases:
                raise ValueError(f"unit {uid}: marked done with 0 accepted leases")
            if int(u["base_quorum_required"]) >= 2 or int(u["quorum_required"]) >= 2 or mode in ("exact_digest", "tolerant_quorum_pass"):
                distinct_u = {int(l["user_id"]) for l in acc_leases}
                if len(acc_leases) < 2 or len(distinct_u) < 2:
                    raise ValueError(f"unit {uid}: quorum unit lacks >= 2 distinct accepted contributors")

            subs = []
            for lrow in acc_leases:
                hw_seen.add(str(lrow["hardware_class"]))
                out_fp = _safe_store_path(self.store_dir, str(lrow["output_key"]), f"unit {uid} output_key")
                if not out_fp.exists() or _sha256_file(out_fp) != str(lrow["output_sha256"]):
                    raise ValueError(f"unit {uid} lease {lrow['lease_id']}: output file tampered on disk")
                sub = json.loads(out_fp.read_text(encoding="utf-8"))
                candidates_seen.add(str(sub["candidate_id"]))
                subs.append(sub)

            umeta = json.loads(u["unit_meta_json"])
            n_u_rows = len(umeta["row_ids"])
            if any(len(s["rows"]) != n_u_rows for s in subs):
                raise ValueError(f"unit {uid}: accepted submission row count mismatch")
            for r_idx in range(n_u_rows):
                r0 = subs[0]["rows"][r_idx]
                rid = f"{r0['row_id']}@{u['coord_hw']}" if multi_hw_unfiltered else str(r0["row_id"])
                if r0["tier"] != "public":
                    raise ValueError(f"row {rid}: private_vault airgap violation")
                if rid in seen_row_ids:
                    raise ValueError(f"Duplicate row_id {rid!r} across aggregated units")
                seen_row_ids.add(rid)

                n_tok = int(r0["n_scored_tokens"])
                avg_kl = float(np.mean([float(s["rows"][r_idx]["row_kl"]) for s in subs]))
                avg_t1 = float(np.mean([float(s["rows"][r_idx]["top1_match_rate"]) for s in subs]))
                agg_row_idx = len(row_kl)

                row_kl.append(avg_kl)
                row_domains.append(str(r0["domain"]))
                row_tokens.append(n_tok)
                row_tiers.append("public")
                row_slices.append(str(r0["slice"]))
                row_ids.append(rid)
                row_top1.append(avg_t1)

                for bname in POS_BUCKET_NAMES:
                    if bname in r0["pos_bucket_tokens"]:
                        b_tok = int(r0["pos_bucket_tokens"][bname])
                        b_kl = float(np.mean([float(s["rows"][r_idx]["pos_bucket_kl"][bname]) for s in subs]))
                        pos_bucket_kl[bname].append(b_kl)
                        pos_bucket_tokens[bname].append(b_tok)
                        pos_bucket_rows[bname].append(agg_row_idx)

        if len(row_kl) != expected_row_count or row_ids != expected_row_ids_ordered:
            raise ValueError(
                f"run {run_id}: aggregated row coverage mismatch (got {len(row_kl)} rows, expected {expected_row_count})"
            )

        # Prune empty position buckets (e.g. 2048_8192 / 8192_plus on 2K fast_core).
        pb_kl_out = {k: v for k, v in pos_bucket_kl.items() if v}
        pb_tok_out = {k: v for k, v in pos_bucket_tokens.items() if v}
        pb_rows_out = {k: v for k, v in pos_bucket_rows.items() if v}

        _assert_public_only_tiers(row_tiers, f"aggregate_run({run_id})")
        if len(candidates_seen) != 1:
            raise ValueError(f"run {run_id}: expected exactly 1 candidate_id across accepted units, got {sorted(candidates_seen)}")
        if c_run["candidate_id"] is not None and next(iter(candidates_seen)) != c_run["candidate_id"]:
            raise ValueError(
                f"run {run_id}: aggregated candidate_id {next(iter(candidates_seen))!r} != pinned {c_run['candidate_id']!r}"
            )

        # Token-weighted per-domain KL + unweighted macro KL across present domains (matches pack_corpus.py).
        by_domain: dict[str, dict[str, Any]] = {}
        for dom in DOMAINS:
            idxs = [i for i, d in enumerate(row_domains) if d == dom]
            if not idxs:
                continue
            w = np.asarray([row_tokens[i] for i in idxs], dtype=np.float64)
            kls = np.asarray([row_kl[i] for i in idxs], dtype=np.float64)
            t1s = np.asarray([row_top1[i] for i in idxs], dtype=np.float64)
            by_domain[dom] = {
                "rows": len(idxs),
                "scored_tokens": int(w.sum()),
                "mean_kl": float(np.sum(kls * w) / np.sum(w)),
                "top1_match_rate": float(np.sum(t1s * w) / np.sum(w)),
            }
        macro_kl = float(np.mean([v["mean_kl"] for v in by_domain.values()]))
        total_scored = int(sum(row_tokens))
        overall_top1 = float(
            sum(t * w for t, w in zip(row_top1, row_tokens)) / max(total_scored, 1)
        )

        # Contributor leaderboard (mirrors Campfire unified campfire-score ledger).
        pts_per_unit = int(run["points_per_unit"])
        lease_rows = self.conn.execute(
            "SELECT user_id, state, quorum_mode FROM eval_leases WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        strike_rows = {
            int(r["user_id"]): {"strikes": int(r["strikes"]), "quarantined": bool(int(r["quarantined"]))}
            for r in self.conn.execute("SELECT user_id, strikes, quarantined FROM eval_strikes WHERE run_id = ?", (run_id,)).fetchall()
        }
        contrib: dict[int, dict[str, Any]] = {}
        for lr in lease_rows:
            u_id = int(lr["user_id"])
            entry = contrib.setdefault(
                u_id,
                {
                    "user_id": u_id,
                    "accepted_units": 0,
                    "quorum_units_accepted": 0,
                    "rejected_units": 0,
                    "strikes": strike_rows.get(u_id, {}).get("strikes", 0),
                    "quarantined": strike_rows.get(u_id, {}).get("quarantined", False),
                    "campfire_points": 0,
                },
            )
            if lr["state"] == "accepted":
                entry["accepted_units"] += 1
                entry["campfire_points"] += pts_per_unit
                if int(lr["quorum_mode"]) == 1:
                    entry["quorum_units_accepted"] += 1
            elif lr["state"] == "rejected":
                entry["rejected_units"] += 1

        contributor_board = sorted(
            contrib.values(),
            key=lambda x: (-x["campfire_points"], -x["accepted_units"], x["user_id"]),
        )

        quorum_verified = agreement_counts.get("exact_digest", 0) + agreement_counts.get("tolerant_quorum_pass", 0)
        if quorum_verified < expected_quorum_units:
            raise ValueError(
                f"run {run_id}: quorum_verified ({quorum_verified}) < expected quorum units ({expected_quorum_units})"
            )

        receipt = {**run_manifest["teacher_binding"], **_verification(quorum_verified, len(units))}
        quantmark_kl_json = {
            **receipt,
            "eval_mode_version": EVAL_MODE_VERSION,
            "kl_mode": "topk_lumped_lower_bound",
            "run_id": run_id,
            "tier": "public",
            "slice": str(c_run["slice"]),
            "model_label": str(c_run["model_label"]),
            "candidate_ids": sorted(candidates_seen),
            "hardware_classes": sorted(hw_seen),
            "pack_sha256": run_manifest["pack_manifest_sha256"],
            "row_ids": row_ids,
            "row_kl": row_kl,
            "row_domains": row_domains,
            "row_tokens": row_tokens,
            "row_tiers": row_tiers,
            "row_slices": row_slices,
            "pos_bucket_kl": pb_kl_out,
            "pos_bucket_tokens": pb_tok_out,
            "pos_bucket_rows": pb_rows_out,
            "campfire_eval_audit": {
                "public_only": True,
                "private_vault_excluded_rows": int(run_manifest["private_vault_excluded_rows"]),
                "expected_units": len(expected_units),
                "total_units": len(units),
                "expected_public_rows": expected_row_count,
                "aggregated_public_rows": len(row_kl),
                **receipt,
                "quorum_verified_pct": round(100.0 * quorum_verified / max(len(units), 1), 2),
                "agreement_modes": agreement_counts,
                "strikes_total": int(sum(v["strikes"] for v in strike_rows.values())),
            },
        }

        leaderboard_json = {
            **receipt,
            "eval_mode_version": EVAL_MODE_VERSION,
            "run_id": run_id,
            "public_only": True,
            "private_vault_excluded_rows": int(run_manifest["private_vault_excluded_rows"]),
            "model_entry": {
                "model_label": str(c_run["model_label"]),
                "candidate_ids": sorted(candidates_seen),
                "slice": str(c_run["slice"]),
                "corpus_kind": str(c_run["corpus_kind"]),
                "procedural_seed": run_manifest.get("procedural_seed"),
                "public_rows": len(row_kl),
                "scored_tokens": total_scored,
                "macro_kl": macro_kl,
                "top1_match_rate": overall_top1,
                "by_domain": by_domain,
                "hardware_classes": sorted(hw_seen),
                **receipt,
                "total_units": len(units),
                "quorum_verified_pct": round(100.0 * quorum_verified / max(len(units), 1), 2),
                "agreement_modes": agreement_counts,
            },
            "contributor_leaderboard": contributor_board,
        }
        return quantmark_kl_json, leaderboard_json


def _make_synthetic_gold_and_candidate(
    n_scored: int,
    *,
    topk: int = 8,
    seed: int = 101,
    kl_noise: float = 0.08,
    top1_flip_prob: float = 0.0,
    topk_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic CPU helper producing valid teacher gold refs + candidate logprobs for offline demos/tests."""
    rng = np.random.default_rng(seed)
    if topk_ids is None:
        base_ids = np.arange(100, 100 + topk, dtype=np.int32)[None, :]
        shifts = rng.integers(0, 5000, size=(n_scored, 1), dtype=np.int32)
        topk_ids = base_ids + shifts
    else:
        topk_ids = np.asarray(topk_ids, dtype=np.int32)
        topk = int(topk_ids.shape[1])

    # Peaked realistic teacher logits sorted descending.
    raw_logits = np.linspace(3.5, 0.2, topk, dtype=np.float64)[None, :] + rng.uniform(0.0, 0.2, size=(n_scored, topk))
    raw_logits = np.sort(raw_logits, axis=1)[:, ::-1]
    lse = np.log(np.sum(np.exp(raw_logits), axis=1, keepdims=True) + 0.05)
    p_lp = (raw_logits - lse).astype(np.float16)
    p_mass = np.sum(np.exp(p_lp.astype(np.float64)), axis=1)
    tail_mass = np.clip(1.0 - p_mass, 0.0, 1.0).astype(np.float16)

    # Candidate logits perturbed deterministically.
    cand_logits = raw_logits + rng.normal(0.0, kl_noise, size=(n_scored, topk))
    cand_lse = np.log(np.sum(np.exp(cand_logits), axis=1, keepdims=True) + 0.06)
    q_lp = cand_logits - cand_lse
    if top1_flip_prob > 0.0 and topk >= 2:
        flips = rng.random(n_scored) < top1_flip_prob
        if bool(np.any(flips)):
            f_idx = np.flatnonzero(flips)
            max_cols = np.argmax(q_lp[f_idx], axis=1)
            # Swap max probability into column 1 so cand_top1 == topk_ids[:, 1] is a genuine candidate argmax.
            max_vals = q_lp[f_idx, max_cols].copy()
            col1_vals = q_lp[f_idx, 1].copy()
            q_lp[f_idx, max_cols] = col1_vals
            q_lp[f_idx, 1] = max_vals
    cand_top1 = topk_ids[np.arange(n_scored), np.argmax(q_lp, axis=1)].astype(np.int32)
    return topk_ids, p_lp, tail_mass, q_lp, cand_top1


def run_demo_e2e(out_dir: Path, *, seed: int = 101, quorum_rate: float = DEFAULT_QUORUM_RATE) -> dict[str, Any]:
    """Run a complete CPU-only Campfire Eval Mode v1 simulation (claim -> score -> quorum -> leaderboard)."""
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from quant.kl_eval.compare_kl import _load_kl_input, compare_paired_rows
    from quant.kl_eval.pack_corpus import pack_standard_slice
    from quant.kl_eval.procedural import generate_procedural_suite
    from quant.kl_eval.test_kl_eval import FakeChatTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = FakeChatTokenizer()
    slices = generate_procedural_suite(seed, cases_per_category=10, long_32k_cases=0)
    arrs, stats = pack_standard_slice(slices["fast_core"], tok, eos_id=2, seq_len=512, rows_per_domain_tier=4)

    packed_dir = out_dir / "packed"
    packed_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, Any] = {}
    for k, a in arrs.items():
        fname = f"fast_core_{k}.npy"
        fp = packed_dir / fname
        np.save(fp, a)
        files_meta[fname] = {"sha256": _sha256_file(fp), "bytes": fp.stat().st_size, "shape": list(a.shape), "dtype": str(a.dtype)}
    (packed_dir / "pack_manifest.json").write_text(
        json.dumps(
            {
                "model_label": "demo-tok",
                "tokenizer_fingerprint_sha256": _sha256_bytes(b"FakeChatTokenizer"),
                "tiers": ["public"],
                "tier_id_map": TIER_TO_ID,
                "domain_id_map": DOMAIN_TO_ID,
                "files": {"fast_core": files_meta},
                "slices": {"fast_core": stats},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    store_dir = out_dir / "r2_store"
    run_id = f"quantmark-proc-s{seed}"
    pack_manifest_sha = _sha256_file(packed_dir / "pack_manifest.json")
    run_manifest = shard_public_packed_dir(
        packed_dir,
        "fast_core",
        run_id,
        store_dir,
        shard_rows=4,
        quorum_rate=quorum_rate,
        corpus_kind="quantmark_procedural",
        procedural_seed=seed,
        expected_pack_manifest_sha256=pack_manifest_sha,
    )

    # Generate gold refs + deterministic baseline/candidate logprobs per unit.
    gold_metas: dict[int, dict[str, Any]] = {}
    cand_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for u in run_manifest["units"]:
        uid = int(u["unit_id"])
        tk_ids, p_lp, tail, q_lp, c_top1 = _make_synthetic_gold_and_candidate(
            int(u["n_scored_tokens"]), topk=8, seed=seed * 1000 + uid, kl_noise=0.12
        )
        gold_metas[uid] = write_gold_ref(
            store_dir,
            u,
            teacher_model_id="demo-bf16-teacher", teacher_dtype="bf16",
            teacher_revision="a" * 40,
            topk_ids=tk_ids,
            topk_logprobs=p_lp,
            tail_mass=tail,
        )
        cand_cache[uid] = (q_lp, c_top1)

    db_path = out_dir / "campfire_eval.sqlite"
    with CampfireEvalStore(db_path, store_dir) as store:
        store.create_run(
            run_manifest,
            gold_metas,
            points_per_unit=100,
            strike_threshold=3,
            trusted_pack_dir=packed_dir,
            trusted_pack_manifest_sha256=pack_manifest_sha,
        )

        # Simulate 3 distinct community contributors claiming, scoring, and quorum-verifying all shards.
        workers = [(1001, "rig-alpha", "rtx5090"), (1002, "rig-beta", "dgx-spark"), (1003, "rig-gamma", "rtx4090")]
        while True:
            progressed = False
            for user_id, wid, hw in workers:
                lease = store.claim_shard(run_id, user_id, wid, hw)
                if lease is None:
                    continue
                progressed = True
                uid = int(lease["unit_id"])
                q_lp, c_top1 = cand_cache[uid]
                payload = score_shard_against_gold(
                    store_dir,
                    run_manifest,
                    lease["unit_meta"],
                    lease_id=lease["lease_id"],
                    candidate_id="demo-k4-cand",
                    hardware_class=hw,
                    engine_version="tesserax-demo-v1",
                    cand_topk_logprobs=q_lp,
                    cand_top1_ids=c_top1,
                )
                store.submit_shard(lease["lease_id"], user_id, payload)
                store.verify_unit(run_id, uid)
            if not progressed:
                break

        kl_json, lb_json = store.aggregate_run(run_id)

    kl_fp = out_dir / "quantmark_public_kl.json"
    lb_fp = out_dir / "campfire_leaderboard.json"
    kl_fp.write_text(json.dumps(kl_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lb_fp.write_text(json.dumps(lb_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Verify compare_kl.py loads the aggregated JSON cleanly (self-comparison -> INCONCLUSIVE tie, 0 errors).
    loaded = _load_kl_input(kl_fp)
    pb_base = {k: np.asarray(v, dtype=np.float64) for k, v in (loaded.get("pos_bucket_kl") or {}).items()}
    pb_tok = {k: np.asarray(v, dtype=np.float64) for k, v in (loaded.get("pos_bucket_tokens") or {}).items()}
    cmp = compare_paired_rows(
        baseline_row_kl=np.asarray(loaded["row_kl"]),
        candidate_row_kl=np.asarray(loaded["row_kl"]),
        row_domains=loaded["row_domains"],
        row_tokens=np.asarray(loaded["row_tokens"]),
        row_tiers=loaded["row_tiers"],
        row_slices=loaded["row_slices"],
        pos_bucket_kl_base=pb_base or None,
        pos_bucket_kl_cand=pb_base or None,
        pos_bucket_tokens=pb_tok or None,
        n_boot=200,
        seed=seed,
    )
    return {
        "run_id": run_id,
        "kl_json": str(kl_fp),
        "leaderboard_json": str(lb_fp),
        "total_units": run_manifest["total_units"],
        "quorum_units": run_manifest["quorum_units"],
        **_verification(lb_json["model_entry"]["quorum_verified_units"], run_manifest["total_units"]),
        "macro_kl": lb_json["model_entry"]["macro_kl"],
        "compare_verdict": cmp["verdict"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_shard = sub.add_parser("shard", help="Shard public-only rows from a packed QuantMark directory")
    p_shard.add_argument("--packed-dir", type=Path, required=True, help="Directory containing pack_manifest.json and .npy files")
    p_shard.add_argument("--slice", choices=list(VALID_SHARD_SLICES), default="fast_core")
    p_shard.add_argument("--run-id", type=str, required=True, help="Unique Campfire eval run identifier")
    p_shard.add_argument("--out", type=Path, required=True, help="Output R2-mirror store directory")
    p_shard.add_argument("--shard-rows", type=int, default=10, help="Public rows per work unit (default 10)")
    p_shard.add_argument(
        "--quorum-rate",
        type=float,
        default=None,
        help="Quorum spot-check fraction in [0.10, 1.0] (default 0.15; bf16_teacher_capture requires 1.0)",
    )
    p_shard.add_argument("--corpus-kind", choices=["quantmark_public", "quantmark_procedural", "bf16_teacher_capture"], default="quantmark_public")
    p_shard.add_argument("--procedural-seed", type=int, default=None, help="Seed when --corpus-kind quantmark_procedural")
    p_shard.add_argument("--hardware-class", action="append", default=None, help="Optional hardware class pin (repeatable)")
    p_shard.add_argument(
        "--expected-pack-sha256",
        type=str,
        default=None,
        help="Pinned SHA-256 of pack_manifest.json (required for strictly public-only packs unless --public-pack-dir or --public-binding is supplied)",
    )
    p_shard.add_argument(
        "--public-pack-dir",
        type=Path,
        default=None,
        help="Independent strictly public-only packed directory (required for mixed packs; alternative to --public-binding)",
    )
    p_shard.add_argument(
        "--expected-public-pack-sha256",
        type=str,
        default=None,
        help="Optional pinned SHA-256 of --public-pack-dir/pack_manifest.json",
    )
    p_shard.add_argument(
        "--public-binding",
        type=Path,
        default=None,
        help="Path to independent public-pack row/hash binding JSON (required for mixed packs unless --public-pack-dir is supplied; also accepted for public-only packs)",
    )

    p_bind = sub.add_parser("bind-public", help="Emit an independent public-pack row/hash binding JSON from a public-only packed directory")
    p_bind.add_argument("--public-pack-dir", type=Path, required=True, help="Strictly public-only packed directory")
    p_bind.add_argument("--slice", choices=list(VALID_SHARD_SLICES), default="fast_core")
    p_bind.add_argument("--expected-public-pack-sha256", type=str, default=None, help="Optional pinned SHA-256 of pack_manifest.json")
    p_bind.add_argument("--out", type=Path, required=True, help="Output public binding JSON path")

    p_agg = sub.add_parser("aggregate", help="Aggregate completed Campfire Eval Mode units into QuantMark JSON + leaderboard")
    p_agg.add_argument("--db", type=Path, required=True, help="Path to SQLite Campfire eval DB")
    p_agg.add_argument("--store", type=Path, required=True, help="Path to R2-mirror store directory")
    p_agg.add_argument("--run-id", type=str, required=True, help="Run ID to aggregate")
    p_agg.add_argument("--hardware-class", type=str, default=None, help="Optional hardware class filter")
    p_agg.add_argument("--out-kl", type=Path, required=True, help="Output compare_kl.py-compatible JSON path")
    p_agg.add_argument("--out-leaderboard", type=Path, required=True, help="Output leaderboard JSON path")

    p_demo = sub.add_parser("demo-e2e", help="Run a local CPU-only end-to-end public shard -> quorum -> leaderboard demo")
    p_demo.add_argument("--seed", type=int, default=101, help="Procedural seed for demo (default 101)")
    p_demo.add_argument("--quorum-rate", type=float, default=DEFAULT_QUORUM_RATE, help="Quorum rate in [0.10, 1.0]")
    p_demo.add_argument("--out", type=Path, required=True, help="Output directory for demo artifacts")

    args = ap.parse_args(argv)
    if args.cmd == "shard":
        man = shard_public_packed_dir(
            args.packed_dir,
            args.slice,
            args.run_id,
            args.out,
            shard_rows=args.shard_rows,
            quorum_rate=args.quorum_rate,
            corpus_kind=args.corpus_kind,
            procedural_seed=args.procedural_seed,
            hardware_classes=args.hardware_class,
            expected_pack_manifest_sha256=args.expected_pack_sha256,
            public_pack_dir=args.public_pack_dir,
            expected_public_pack_sha256=args.expected_public_pack_sha256,
            public_binding=args.public_binding,
        )
        print(
            f"[campfire-eval] sharded run={man['run_id']} slice={man['slice']} "
            f"public_rows={man['public_rows']} excluded_private_vault={man['private_vault_excluded_rows']} "
            f"units={man['total_units']} quorum_units={man['quorum_units']}"
        )
        return 0

    if args.cmd == "bind-public":
        binding = build_public_binding(
            args.public_pack_dir,
            args.slice,
            expected_public_pack_sha256=args.expected_public_pack_sha256,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"[campfire-eval] bound public-only pack slice={binding['slice']} "
            f"public_rows={binding['public_rows']} manifest_sha256={binding['public_pack_manifest_sha256'][:16]}..."
        )
        return 0

    if args.cmd == "aggregate":
        with CampfireEvalStore(args.db, args.store) as store:
            kl_json, lb_json = store.aggregate_run(args.run_id, hardware_class=args.hardware_class)
        args.out_kl.parent.mkdir(parents=True, exist_ok=True)
        args.out_leaderboard.parent.mkdir(parents=True, exist_ok=True)
        args.out_kl.write_text(json.dumps(kl_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        args.out_leaderboard.write_text(json.dumps(lb_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"[campfire-eval] aggregated run={args.run_id} rows={len(kl_json['row_kl'])} "
            f"macro_kl={lb_json['model_entry']['macro_kl']:.6f} "
            f"quorum_verified={lb_json['model_entry']['quorum_verified_pct']}%"
        )
        return 0

    if args.cmd == "demo-e2e":
        res = run_demo_e2e(args.out, seed=args.seed, quorum_rate=args.quorum_rate)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
