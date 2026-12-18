#!/usr/bin/env python3
"""Export strictly PUBLIC-ONLY QuantMark v1.0 teacher packs for community self-evaluation.

Exports canonical public tokens only, or a topk_lumped_lower_bound artifact
with producer-bound teacher arrays. Neither mode is an exact full-vocabulary score.
The producer must call bind_teacher_data when generating the logits, not on
unverified arrays at export time.

CLI:
    python3 -m quant.kl_eval export-teacher-pack \\
      --packed-dir /path/to/corpus_v1_0/packed/qwen4-35b-a3b \\
      --teacher-repo Qwen/Qwen4-35B-A3B \\
      --out-dir /path/to/public_teacher_pack
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.kl_eval.pack_corpus import sha256_file, verify_packed_files
from quant.kl_eval.schema import ID_TO_DOMAIN, ID_TO_TIER, SLICES, check_sha40, check_sha64


def _load_pack_rows(packed_dir: Path, split: str = "fast_core"):
    """Build export rows from verified canonical arrays, never a sidecar index."""
    if split not in SLICES:
        raise ValueError(f"Invalid source split: {split}")
    raw = (packed_dir / "pack_manifest.json").read_bytes()
    manifest = json.loads(raw)
    bundles, _ = verify_packed_files(packed_dir, manifest, required=(split,), public_export=True)
    b = bundles[split]
    rows = [{"row_id": f"{split}:{i}", "domain": ID_TO_DOMAIN[int(d)], "slice": split,
             "tier": ID_TO_TIER[int(tid)], "scored_tokens": int(sm.sum())}
            for i, (d, tid, sm) in enumerate(zip(b["domain_ids"], b["tier_ids"], b["score_mask"]))]
    return rows, b["ids"], b["score_mask"], hashlib.sha256(raw).hexdigest()


def _array_digest(arr):
    arr = np.asarray(arr)
    if arr.dtype.hasobject:
        raise ValueError("Invalid teacher array dtype")
    h = hashlib.sha256(json.dumps([arr.dtype.str, arr.shape]).encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def bind_teacher_data(packed_dir, split, teacher_repo, teacher_revision, teacher_dtype,
                      topk_ids, topk_logprobs, teacher_entropy=None):
    """Producer receipt over the full ordered inputs, including nonpublic rows."""
    return {
        "pack_sha256": sha256_file(packed_dir / "pack_manifest.json"), "split": split,
        "teacher_repo": teacher_repo, "teacher_revision": teacher_revision, "teacher_dtype": teacher_dtype,
        "ids_sha256": _array_digest(topk_ids), "logprobs_sha256": _array_digest(topk_logprobs),
        "entropy_sha256": _array_digest(teacher_entropy) if teacher_entropy is not None else None,
    }


def _log_and_mass_bounds(logprobs):
    """Enclose original log-probabilities and linear probabilities for rounded inputs."""
    raw = np.asarray(logprobs)
    lp = np.asarray(raw, dtype=np.float64)
    if np.any(np.isnan(lp) | (lp > 0)):
        raise ValueError("Invalid top-K log probability")
    # In low precision a head can round up while its complement rounds down.
    # Take one ULP of slack rather than treating that discrepancy as evidence.
    radius = np.zeros_like(lp)
    if raw.dtype.kind == "f":
        finite = np.isfinite(lp)
        radius[finite] = np.finfo(raw.dtype).eps * np.maximum(1., np.abs(lp[finite]))
    lp_lo = lp - radius
    lp_hi = np.minimum(0., lp + radius)
    lo, hi = np.exp(lp_lo), np.exp(lp_hi)
    if np.any(lo.sum(axis=-1) > 1. + 1e-12):
        raise ValueError("Top-K probabilities exceed unit mass")
    return lp_lo, lp_hi, lo, hi


def _mass_bounds(logprobs):
    """Enclose original probabilities when given rounded log probabilities."""
    _, _, lo, hi = _log_and_mass_bounds(logprobs)
    return lo, hi


def compute_topk_kl_with_tail(teacher_topk_logprobs, student_topk_logprobs, teacher_tail_mass, *,
                              known_mask=None) -> np.ndarray:
    """Lower bound over shared token IDs and one residual bin, in nats.

    Missing student IDs must be marked unknown, not assigned a logprob floor.
    Each bin contributes p log(p/q) - p + q. For lossy input, minimize that
    nonnegative term over its mass intervals, using zero if they intersect.
    Computes log(p) - log(q) directly in log-space for top-K bins so deep finite
    student logprobs (< -745) never underflow to q=0 and spuriously return +inf.
    """
    t, s = np.asarray(teacher_topk_logprobs), np.asarray(student_topk_logprobs)
    tail = np.asarray(teacher_tail_mass)
    if not t.ndim or t.shape != s.shape or tail.shape != t.shape[:-1]:
        raise ValueError("Top-K logprob or tail shape mismatch")
    known = np.ones(t.shape, bool) if known_mask is None else np.asarray(known_mask)
    if known.shape != t.shape or known.dtype != bool:
        raise ValueError("Invalid known_mask")
    lp_t_lo, lp_t_hi, p_lo, p_hi = _log_and_mass_bounds(t)
    lp_s_lo, lp_s_hi, q_lo, q_hi = _log_and_mass_bounds(np.where(known, s, -np.inf))
    tol = max(1e-12, np.finfo(tail.dtype).eps if tail.dtype.kind == "f" else 0.)
    if (np.any(~np.isfinite(tail) | (tail < 0) | (tail > 1))
            or np.any(tail + p_lo.sum(-1) > 1 + tol) or np.any(tail + p_hi.sum(-1) < 1 - tol)):
        raise ValueError("Inconsistent teacher tail mass")

    # Known top-K bins evaluated directly in log-space to avoid float64 exp underflow.
    t_above = known & (lp_t_lo > lp_s_hi)
    t_below = known & (lp_t_hi < lp_s_lo)
    p_k = np.where(t_above, p_lo, np.where(t_below, p_hi, 0.))
    q_k = np.where(t_above, q_hi, np.where(t_below, q_lo, 0.))
    lp_p_k = np.where(t_above, lp_t_lo, np.where(t_below, lp_t_hi, 0.))
    lp_q_k = np.where(t_above, lp_s_hi, np.where(t_below, lp_s_lo, 0.))
    act_k = p_k > 0
    terms_k = np.array(q_k - p_k, dtype=np.float64, copy=True)
    if np.any(act_k):
        terms_k[act_k] += p_k[act_k] * (lp_p_k[act_k] - lp_q_k[act_k])

    # Single lumped residual bin (unknown top-K + tail).
    p_lo_k = np.where(known, p_lo, 0.)
    p_hi_k = np.where(known, p_hi, 0.)
    q_lo_k = np.where(known, q_lo, 0.)
    q_hi_k = np.where(known, q_hi, 0.)
    pr_lo = np.maximum(0., 1. - p_hi_k.sum(axis=-1))
    pr_hi = np.maximum(0., 1. - p_lo_k.sum(axis=-1))
    qr_lo = np.maximum(0., 1. - q_hi_k.sum(axis=-1))
    qr_hi = np.maximum(0., 1. - q_lo_k.sum(axis=-1))
    pr = np.where(pr_lo > qr_hi, pr_lo, np.where(pr_hi < qr_lo, pr_hi, 0.))
    qr = np.where(pr_lo > qr_hi, qr_hi, np.where(pr_hi < qr_lo, qr_lo, 0.))
    act_r = pr > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_pr = np.where(act_r, pr, 1.)
        safe_qr = np.where(act_r, qr, 1.)
        terms_r = np.where(act_r, (qr - pr) + pr * (np.log(safe_pr) - np.log(safe_qr)), qr - pr)

    return np.maximum(0., terms_k.sum(axis=-1) + terms_r)


def export_public_teacher_pack(
    *,
    packed_dir: Path,
    out_dir: Path,
    teacher_repo: str,
    teacher_revision: str = "",
    teacher_dtype: str = "bf16",
    split: str = "fast_core",
    topk_ids: np.ndarray | None = None,
    topk_logprobs: np.ndarray | None = None,
    teacher_entropy: np.ndarray | None = None,
    teacher_receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a strictly PUBLIC-ONLY teacher pack (fail-closed against private_vault leaks)."""
    rows, tokens, mask, source_pack_sha = _load_pack_rows(packed_dir, split=split)

    source = json.loads((packed_dir / "pack_manifest.json").read_text())
    fingerprint = source.get("tokenizer_fingerprint_sha256") or source.get("tokenizer_json_sha256")
    if not check_sha64(fingerprint):
        raise ValueError("Missing source tokenizer fingerprint")
    if not teacher_revision:
        teacher_revision = source.get("teacher_revision", "")
    teacher = dict(teacher_repo=teacher_repo, teacher_revision=teacher_revision, teacher_dtype=teacher_dtype)
    has_logits = topk_ids is not None or topk_logprobs is not None
    if not teacher_repo.strip() or not teacher_dtype.strip():
        raise ValueError("Teacher repo and dtype must be nonempty")
    if any(source.get(k) != v for k, v in teacher.items() if has_logits or k in source):
        raise ValueError("Teacher identity does not match the packed teacher")
    if has_logits:
        if topk_ids is None or topk_logprobs is None or not check_sha40(teacher_revision):
            raise ValueError("Both teacher arrays and pinned revision are required")
        # Snapshot first so selection cannot use different bytes from the receipt.
        ids, lp = np.array(topk_ids), np.array(topk_logprobs)
        entropy = None if teacher_entropy is None else np.array(teacher_entropy)
        receipt = bind_teacher_data(packed_dir, split, **teacher, topk_ids=ids,
                                    topk_logprobs=lp, teacher_entropy=entropy)
        if receipt["pack_sha256"] != source_pack_sha or receipt != teacher_receipt:
            raise ValueError("Missing or stale producer teacher receipt")
        if (ids.ndim != 3 or ids.shape[:2] != mask.shape or ids.shape[-1] == 0 or lp.shape != ids.shape
                or ids.dtype.kind not in "iu" or lp.dtype != np.float64):
            raise ValueError("Expected aligned integer token IDs and FP64 logprobs [N, S-1, K]")
        if (np.any(ids < 0) or np.any(ids >= source["vocab_size"])
                or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)):
            raise ValueError("Top-K IDs must be unique and in vocabulary")
        if entropy is not None and (entropy.shape != mask.shape or not np.all(np.isfinite(entropy))):
            raise ValueError("Invalid teacher entropy")
        _mass_bounds(lp)
        tail_mass = np.maximum(0., 1 - np.exp(lp).sum(axis=-1))
    elif teacher_entropy is not None or teacher_receipt is not None:
        raise ValueError("Teacher data without top-K logits")

    public_indices = [i for i, row in enumerate(rows) if row["tier"] == "public"]
    if not public_indices:
        raise ValueError("No public rows in source split")
    public_rows = [rows[i] for i in public_indices]
    skipped_private = len(rows) - len(public_rows)
    pub_mask = mask[public_indices]
    arrays = {"public_tokens.npy": tokens[public_indices], "public_mask.npy": pub_mask}
    kl_mode, topk_k = "tokens_only", 0
    if has_logits:
        arrays.update({
            "teacher_topk_ids.npy": ids[public_indices].astype(np.int32),
            "teacher_topk_logprobs.npy": lp[public_indices],
            "teacher_tail_mass.npy": tail_mass[public_indices],
        })
        if entropy is not None:
            arrays["teacher_entropy.npy"] = entropy[public_indices]
        kl_mode, topk_k = "topk_lumped_lower_bound", int(ids.shape[-1])

    out_dir.mkdir(parents=True, exist_ok=True)
    allowed = {"manifest.json", "public_rows.json", "public_tokens.npy", "public_mask.npy",
               "teacher_topk_ids.npy", "teacher_topk_logprobs.npy", "teacher_tail_mass.npy", "teacher_entropy.npy"}
    if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in out_dir.iterdir()):
        raise ValueError("Expected a dedicated teacher pack output directory")
    (out_dir / "manifest.json").unlink(missing_ok=True)
    for name in allowed - arrays.keys() - {"public_rows.json", "manifest.json"}:
        (out_dir / name).unlink(missing_ok=True)
    for name, array in arrays.items():
        np.save(out_dir / name, array)
    (out_dir / "public_rows.json").write_text(json.dumps(public_rows, indent=2) + "\n")
    artifacts = {name: sha256_file(out_dir / name) for name in [*arrays, "public_rows.json"]}
    public_pack_sha = hashlib.sha256(
        json.dumps(artifacts, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest = {
        "schema_version": "quantmark-public-teacher-pack-v1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "teacher_repo": teacher_repo,
        "teacher_revision": teacher_revision,
        "teacher_dtype": teacher_dtype,
        "tokenizer_fingerprint_sha256": fingerprint,
        "split": split,
        "tier": "public_only",
        "private_vault_excluded": True,
        "public_rows": len(public_rows),
        "excluded_private_rows": skipped_private,
        "scored_tokens": int(np.sum(pub_mask > 0)),
        "domains": sorted({r["domain"] for r in public_rows}),
        "kl_mode": kl_mode,
        "topk_k": topk_k,
        "source_pack_sha256": source_pack_sha,
        "public_pack_sha256": public_pack_sha,
        "artifacts_sha256": artifacts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packed-dir", type=Path, required=True, help="Source corpus_v1_0 packed directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output public teacher pack directory")
    ap.add_argument("--teacher-repo", required=True, help="Base HF teacher repo (e.g. Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--teacher-revision", default="", help="Base HF teacher commit SHA")
    ap.add_argument("--teacher-dtype", default="bf16", help="Teacher precision (bf16/fp8)")
    ap.add_argument("--split", default="fast_core", help="Corpus split to export (default: fast_core)")
    ap.add_argument("--topk-ids", type=Path, default=None, help="Optional .npy top-K teacher token IDs")
    ap.add_argument("--topk-logprobs", type=Path, default=None, help="Optional .npy top-K teacher logprobs")
    ap.add_argument("--teacher-entropy", type=Path, default=None, help="Optional .npy per-token teacher entropy")
    ap.add_argument("--teacher-receipt", type=Path, help="Producer JSON receipt for the ordered teacher arrays")
    args = ap.parse_args(argv)

    manifest = export_public_teacher_pack(
        packed_dir=args.packed_dir,
        out_dir=args.out_dir,
        teacher_repo=args.teacher_repo,
        teacher_revision=args.teacher_revision,
        teacher_dtype=args.teacher_dtype,
        split=args.split,
        topk_ids=np.load(args.topk_ids) if args.topk_ids else None,
        topk_logprobs=np.load(args.topk_logprobs) if args.topk_logprobs else None,
        teacher_entropy=np.load(args.teacher_entropy) if args.teacher_entropy else None,
        teacher_receipt=json.loads(args.teacher_receipt.read_text()) if args.teacher_receipt else None,
    )
    print(
        f"PUBLIC TEACHER PACK EXPORTED | rows={manifest['public_rows']} "
        f"(excluded_private={manifest['excluded_private_rows']}) "
        f"tokens={manifest['scored_tokens']:,} mode={manifest['kl_mode']} "
        f"sha256={manifest['public_pack_sha256'][:16]} -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
