#!/usr/bin/env python3
"""Fail-closed generator and verifier for QuantMark `VALIDITY_3SCAN_RECEIPT.json` receipts.

Enforces P2-4 receipt hygiene invariants:
  - Refuses `teacher_pack_verified: true` whenever `teacher_pack_dir` or
    `teacher_pack_manifest_sha256` is null/empty or not a valid 64-char SHA-256 hex digest.
  - Refuses `first_3_scans_audited` entries with null/non-finite `macro_kl` or `top1_agree`.
  - Verifies canonical tamper-evident `receipt_sha256` and optional on-disk manifest digest.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

RECEIPT_SCHEMA_VERSION = "quantmark-validity-3scan-receipt-v1.0"
RECEIPT_FILENAME = "VALIDITY_3SCAN_RECEIPT.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


class ValidityReceiptError(RuntimeError):
    """Raised when a validity receipt cannot be signed or fails verification."""


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_receipt_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical tamper-evident SHA-256 over a receipt payload (excluding `receipt_sha256`)."""
    clean = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    return _sha256_bytes(_canonical_json_bytes(clean))


def _validate_teacher_pack_binding(
    *,
    teacher_pack_verified: Any,
    teacher_pack_dir: Any,
    teacher_pack_manifest_sha256: Any,
) -> list[str]:
    errs: list[str] = []
    if teacher_pack_verified is not True:
        errs.append("teacher_pack_verified must be True")
        return errs
    tp_dir = str(teacher_pack_dir).strip() if isinstance(teacher_pack_dir, str) else ""
    tp_sha = str(teacher_pack_manifest_sha256).strip().lower() if isinstance(teacher_pack_manifest_sha256, str) else ""
    if not tp_dir:
        errs.append("teacher_pack_verified=True refused: teacher_pack_dir is null or empty")
    if not tp_sha:
        errs.append("teacher_pack_verified=True refused: teacher_pack_manifest_sha256 is null or empty")
    elif not SHA256_RE.fullmatch(tp_sha):
        errs.append(f"teacher_pack_manifest_sha256 must be 64-hex SHA-256 (got {tp_sha!r})")
    return errs


def _validate_audited_scans(scans: Any) -> list[str]:
    errs: list[str] = []
    if not isinstance(scans, (list, tuple)) or len(scans) < 2:
        return ["first_3_scans_audited must list at least 2 audited arms"]
    seen_arms: set[str] = set()
    for i, entry in enumerate(scans):
        if not isinstance(entry, Mapping):
            errs.append(f"first_3_scans_audited[{i}] must be a mapping")
            continue
        arm = str(entry.get("arm") or "").strip()
        if not arm:
            errs.append(f"first_3_scans_audited[{i}] missing non-empty arm")
        elif arm in seen_arms:
            errs.append(f"first_3_scans_audited[{i}] duplicates audited arm {arm!r}")
        else:
            seen_arms.add(arm)
        mkl = entry.get("macro_kl")
        top1 = entry.get("top1_agree")
        if type(mkl) not in (int, float) or not math.isfinite(float(mkl)) or float(mkl) < 0.0:
            errs.append(f"first_3_scans_audited[{i}] ({arm or '?'}) has invalid/null macro_kl={mkl!r}")
        if type(top1) not in (int, float) or not math.isfinite(float(top1)) or not (0.0 <= float(top1) <= 1.0):
            errs.append(f"first_3_scans_audited[{i}] ({arm or '?'}) has invalid/null top1_agree={top1!r}")
    if len(seen_arms) < 2:
        errs.append("first_3_scans_audited must audit at least 2 distinct arms")
    return errs


def sign_validity_receipt(
    *,
    model_key: str,
    signed_by: str,
    teacher_repo: str,
    teacher_revision: str,
    tokenizer_fingerprint_sha256: str,
    l1_pack_sha256: str,
    teacher_alignment_offset0_verified: bool,
    teacher_full_row_audit: Mapping[str, Any],
    quirks_checked: Mapping[str, Any],
    first_3_scans_audited: Sequence[Mapping[str, Any]],
    teacher_pack_dir: str | None = None,
    teacher_pack_manifest_sha256: str | None = None,
    teacher_pack_verified: bool = True,
    notes: str = "",
    out_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Create and sign a `VALIDITY_3SCAN_RECEIPT.json` payload fail-closed."""
    mkey = str(model_key).strip().lower()
    errs: list[str] = []
    if not mkey:
        errs.append("model_key is required")
    if not str(signed_by).strip():
        errs.append("signed_by is required")
    if not str(teacher_repo).strip():
        errs.append("teacher_repo is required")
    if not SHA40_RE.fullmatch(str(teacher_revision).strip().lower()):
        errs.append(f"teacher_revision must be a 40-hex commit SHA (got {teacher_revision!r})")
    if not SHA256_RE.fullmatch(str(tokenizer_fingerprint_sha256).strip().lower()):
        errs.append("tokenizer_fingerprint_sha256 must be a 64-hex SHA-256")
    if not SHA256_RE.fullmatch(str(l1_pack_sha256).strip().lower()):
        errs.append("l1_pack_sha256 must be a 64-hex SHA-256")
    if teacher_alignment_offset0_verified is not True:
        errs.append("teacher_alignment_offset0_verified must be True")
    if str(teacher_full_row_audit.get("truncation", "")).upper() != "NONE":
        errs.append("teacher_full_row_audit.truncation must be 'NONE'")

    errs.extend(
        _validate_teacher_pack_binding(
            teacher_pack_verified=teacher_pack_verified,
            teacher_pack_dir=teacher_pack_dir,
            teacher_pack_manifest_sha256=teacher_pack_manifest_sha256,
        )
    )
    errs.extend(_validate_audited_scans(first_3_scans_audited))

    if errs:
        raise ValidityReceiptError(f"Cannot sign validity receipt for {mkey or '?'}: " + "; ".join(errs))

    payload: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "model_key": mkey,
        "status": "PASS",
        "signed_by": str(signed_by).strip(),
        "signed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "teacher_repo": str(teacher_repo).strip(),
        "teacher_revision": str(teacher_revision).strip().lower(),
        "tokenizer_fingerprint_sha256": str(tokenizer_fingerprint_sha256).strip().lower(),
        "l1_pack_sha256": str(l1_pack_sha256).strip().lower(),
        "teacher_pack_verified": True,
        "teacher_pack_dir": str(teacher_pack_dir).strip(),
        "teacher_pack_manifest_sha256": str(teacher_pack_manifest_sha256).strip().lower(),
        "teacher_alignment_offset0_verified": True,
        "teacher_full_row_audit": dict(teacher_full_row_audit),
        "quirks_checked": dict(quirks_checked),
        "first_3_scans_audited": [dict(x) for x in first_3_scans_audited],
        "notes": str(notes),
    }
    payload["receipt_sha256"] = compute_receipt_sha256(payload)

    for p in out_paths:
        out_p = Path(p)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def validate_validity_receipt_dict(
    rec: Mapping[str, Any],
    *,
    expected_model_key: str | None = None,
    expected_teacher_revision: str | None = None,
    expected_tokenizer_fp: str | None = None,
    require_teacher_pack_on_disk: bool = False,
) -> list[str]:
    """Return list of validation errors for a `VALIDITY_3SCAN_RECEIPT.json` payload (empty = PASS)."""
    if not isinstance(rec, Mapping):
        return ["receipt payload must be a JSON object"]
    errors: list[str] = []
    if rec.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(f"unexpected schema_version={rec.get('schema_version')!r}")
    mkey = str(rec.get("model_key") or "").strip().lower()
    if not mkey:
        errors.append("missing model_key")
    elif expected_model_key and mkey != expected_model_key.strip().lower():
        errors.append(f"model_key={mkey!r} != {expected_model_key!r}")
    if rec.get("status") != "PASS":
        errors.append(f"status={rec.get('status')!r} != 'PASS'")
    if not str(rec.get("signed_by") or "").strip():
        errors.append("missing signed_by")
    if not str(rec.get("signed_at_utc") or "").strip():
        errors.append("missing signed_at_utc")
    if not str(rec.get("teacher_repo") or "").strip():
        errors.append("missing teacher_repo")
    t_rev = str(rec.get("teacher_revision") or "").strip().lower()
    if not SHA40_RE.fullmatch(t_rev):
        errors.append(f"teacher_revision must be a 40-hex commit SHA (got {rec.get('teacher_revision')!r})")
    tok_fp = str(rec.get("tokenizer_fingerprint_sha256") or "").strip().lower()
    if not SHA256_RE.fullmatch(tok_fp):
        errors.append("tokenizer_fingerprint_sha256 must be a 64-hex SHA-256")
    l1_sha = str(rec.get("l1_pack_sha256") or "").strip().lower()
    if not SHA256_RE.fullmatch(l1_sha):
        errors.append("l1_pack_sha256 must be a 64-hex SHA-256")
    if rec.get("teacher_alignment_offset0_verified") is not True:
        errors.append("teacher_alignment_offset0_verified is not True")

    errors.extend(
        _validate_teacher_pack_binding(
            teacher_pack_verified=rec.get("teacher_pack_verified"),
            teacher_pack_dir=rec.get("teacher_pack_dir"),
            teacher_pack_manifest_sha256=rec.get("teacher_pack_manifest_sha256"),
        )
    )
    audit = rec.get("teacher_full_row_audit")
    if not isinstance(audit, Mapping) or str(audit.get("truncation", "")).upper() != "NONE":
        errors.append("teacher_full_row_audit.truncation must be 'NONE'")
    errors.extend(_validate_audited_scans(rec.get("first_3_scans_audited")))

    stored_sha = str(rec.get("receipt_sha256") or "")
    expected_sha = compute_receipt_sha256(rec)
    if not stored_sha or stored_sha != expected_sha:
        errors.append(
            f"receipt_sha256 mismatch (tampered or unsigned): stored={stored_sha[:12]} expected={expected_sha[:12]}"
        )

    if expected_teacher_revision and str(rec.get("teacher_revision") or "").lower() != expected_teacher_revision.lower():
        errors.append(
            f"teacher_revision mismatch: expected={expected_teacher_revision} vs receipt={rec.get('teacher_revision')}"
        )
    if expected_tokenizer_fp and str(rec.get("tokenizer_fingerprint_sha256") or "").lower() != expected_tokenizer_fp.lower():
        errors.append("tokenizer_fingerprint_sha256 mismatch")

    if require_teacher_pack_on_disk and not any("teacher_pack_dir" in e or "teacher_pack_manifest_sha256" in e for e in errors):
        tp_dir = Path(str(rec["teacher_pack_dir"]))
        tp_sha = str(rec["teacher_pack_manifest_sha256"]).lower()
        manifest_path: Path | None = None
        for cand in (tp_dir / "manifest.json", tp_dir / "meta.json", tp_dir):
            if cand.is_file():
                manifest_path = cand
                break
        if manifest_path is None:
            errors.append(f"teacher pack manifest not found on disk at {tp_dir}")
        else:
            actual_sha = _sha256_file(manifest_path)
            if actual_sha != tp_sha:
                errors.append(
                    f"teacher pack manifest SHA mismatch: disk={actual_sha[:12]} vs receipt={tp_sha[:12]}"
                )
    return errors


def verify_validity_receipt_file(
    receipt_path: Path,
    *,
    expected_model_key: str | None = None,
    expected_teacher_revision: str | None = None,
    expected_tokenizer_fp: str | None = None,
    require_teacher_pack_on_disk: bool = False,
) -> dict[str, Any]:
    """Load and fail-closed verify a `VALIDITY_3SCAN_RECEIPT.json` file."""
    try:
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValidityReceiptError(f"Corrupt receipt {receipt_path}: {exc}") from exc
    errs = validate_validity_receipt_dict(
        rec,
        expected_model_key=expected_model_key,
        expected_teacher_revision=expected_teacher_revision,
        expected_tokenizer_fp=expected_tokenizer_fp,
        require_teacher_pack_on_disk=require_teacher_pack_on_disk,
    )
    if errs:
        raise ValidityReceiptError(f"Validity receipt rejected ({receipt_path}): " + "; ".join(errs))
    return rec
