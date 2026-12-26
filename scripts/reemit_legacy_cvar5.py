#!/usr/bin/env python3
"""Deterministic, auditable CPU re-emitter for legacy QuantMark CVaR-5% scores.

Fixes P0-4 (mixed CVaR-5% formulas):
- Scans a read-only QuantMark results directory (never mutates source files).
- Verifies exact <= 1e-9 parity against `emit_scores.py:660` (`compute_cvar(all_scored, 0.05)`)
  on already-global arms that have saved `full_standard_kl.npy` + `long_32k_kl.npy`.
- For every legacy arm lacking top-level `cvar5_kl` in `scores/full_release.json` or
  `scores/fast_core.json`:
    * If `full_standard_kl.npy` and `long_32k_kl.npy` are present: verifies cryptographic
      `score_mask_sha256` and per-row `row_kl` parity (<= 1e-9), recomputes exact FP64
      global-token CVaR-5% across all ranked (non-`calib_trap`) scored tokens, and writes
      staged `scores/full_release.json`, `scores/fast_core.json`, `scores/summary.json`
      (plus `scores/procedural.json` and `run_meta.json` copies) with
      `cvar5_method: "global_token_tail_fp64"` and recomputed `scorecard_sha256`.
    * If raw `.npy` arrays are missing: stages `cvar5_kl: null` and
      `cvar5_method: "row_avg_legacy"` so legacy/unverifiable values are excluded from
      sorting and comparison.
- Emits a deterministic `reemit_manifest.json` audit receipt in `--stage-dir`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.kl_eval.compare_kl import _canonical_json_sha256
from quant.kl_eval.logit_metrics import compute_cvar
from quant.kl_eval.schema import ID_TO_TIER

DEFAULT_STAGE_DIR = REPO_ROOT / "reemit_cvar_stage"

GLOBAL_CVAR5_METHOD = "global_token_tail_fp64"
LEGACY_CVAR5_METHOD = "row_avg_legacy"

DEFAULT_FAMILY_PACKED_MAP: dict[str, str] = {
    "qwen4": "qwen4-35b-a3b",
    "gemma4-26b": "gemma-4-26b-a4b",
    "gemma4-31b": "gemma-4-26b-a4b",
    "ds41": "deepseek-v4.1-flash-1214",
    "glm53": "glm-5.3-flash",
    "glm54": "glm-5.4",
    "qwen38": "qwen3.8-27b",
    "mistral5-nano": "mistral-5-nano-95b",
    "muse-glimmer-30b": "muse-glimmer-1.5-30b",
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as fh:
        tmp = Path(fh.name)
        try:
            fh.write(data)
            fh.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _infer_family_from_arm(arm_dir: Path, summary: dict[str, Any], run_meta: dict[str, Any]) -> str:
    meta = dict(summary.get("metadata") or {})
    meta.update({k: v for k, v in run_meta.items() if v is not None})
    blob = " ".join(
        str(x or "")
        for x in (
            meta.get("family"),
            meta.get("teacher_repo"),
            meta.get("teacher_id"),
            meta.get("arm"),
            arm_dir.name,
        )
    ).lower()
    if "gemma-4" in blob or "gemma4" in blob:
        return "gemma4-31b" if "31b" in blob else "gemma4-26b"
    if "qwen4" in blob:
        return "qwen4"
    if "ds41" in blob or "deepseek" in blob:
        return "ds41"
    if "glm-5.4" in blob or "glm5.4" in blob or "glm54" in blob or "glm_5.4" in blob:
        return "glm54"
    if "glm-5.3" in blob or "glm53" in blob:
        return "glm53"
    if "qwen3.8" in blob or "qwen38" in blob:
        return "qwen38"
    if "mistral-5-nano" in blob or "mistral5-nano" in blob:
        return "mistral5-nano"
    if "muse-glimmer" in blob or "muse_glimmer" in blob:
        return "muse-glimmer-30b"
    raise ValueError(f"Cannot map arm {arm_dir.name!r} to a packed corpus family (blob={blob!r})")


def load_packed_slice_masks(packed_dir: Path) -> dict[str, Any]:
    """Load score_mask + tier_ids arrays and compute exact score_mask_sha256 for full_release & fast_core."""
    slices_data: dict[str, dict[str, np.ndarray]] = {}
    h_full = hashlib.sha256()
    h_fast = hashlib.sha256()
    for sl in ("fast_core", "full_extension", "long_32k"):
        sm_path = packed_dir / f"{sl}_score_mask.npy"
        ti_path = packed_dir / f"{sl}_tier_ids.npy"
        if not sm_path.is_file() or not ti_path.is_file():
            raise FileNotFoundError(f"Missing packed mask/tier file in {packed_dir}: {sm_path.name} / {ti_path.name}")
        sm = np.ascontiguousarray(np.load(sm_path))
        ti = np.ascontiguousarray(np.load(ti_path))
        h_full.update(sm.tobytes())
        if sl == "fast_core":
            h_fast.update(sm.tobytes())
        slices_data[sl] = {"score_mask": sm.astype(np.bool_), "tier_ids": ti}
    return {
        "packed_dir": packed_dir,
        "full_score_mask_sha256": h_full.hexdigest(),
        "fast_score_mask_sha256": h_fast.hexdigest(),
        "slices": slices_data,
    }


def _recompute_slice_global_cvar5(
    kl_by_slice: dict[str, np.ndarray],
    packed_masks: dict[str, Any],
    slice_names: tuple[str, ...],
    expected_payload: dict[str, Any],
    *,
    expected_sm_sha: str,
    tol: float = 1e-9,
) -> tuple[float, float]:
    """Recompute exact global-token CVaR-5% matching emit_scores.py:660 and verify row_kl + mask SHA."""
    actual_sm_sha = str(expected_payload.get("score_mask_sha256") or "")
    if actual_sm_sha and actual_sm_sha != expected_sm_sha:
        raise ValueError(
            f"score_mask_sha256 mismatch: payload={actual_sm_sha[:16]} vs packed={expected_sm_sha[:16]}"
        )

    ranked_chunks: list[np.ndarray] = []
    recomputed_row_kl: list[float] = []
    recomputed_row_tokens: list[int] = []

    for sl in slice_names:
        kl = np.asarray(kl_by_slice[sl], dtype=np.float64)
        sm = packed_masks["slices"][sl]["score_mask"]
        ti = packed_masks["slices"][sl]["tier_ids"]
        if kl.shape != sm.shape:
            raise ValueError(f"Slice {sl} KL shape {kl.shape} != score_mask shape {sm.shape}")
        for r_idx in range(kl.shape[0]):
            m = sm[r_idx]
            cnt = int(m.sum())
            if cnt <= 0:
                continue
            vals = kl[r_idx][m]
            if not bool(np.all(np.isfinite(vals))) or bool((vals < 0.0).any()):
                raise ValueError(f"Non-finite or negative KL in slice {sl} row {r_idx}")
            recomputed_row_kl.append(float(vals.mean()))
            recomputed_row_tokens.append(cnt)
            tier = ID_TO_TIER[int(ti[r_idx])]
            if tier != "calib_trap":
                ranked_chunks.append(vals)

    exp_rkl = expected_payload.get("row_kl")
    exp_rtok = expected_payload.get("row_tokens")
    if not isinstance(exp_rkl, list) or len(exp_rkl) != len(recomputed_row_kl):
        raise ValueError(
            f"row_kl length mismatch for {slice_names}: payload={len(exp_rkl) if isinstance(exp_rkl, list) else None} "
            f"vs recomputed={len(recomputed_row_kl)}"
        )
    if isinstance(exp_rtok, list) and exp_rtok != recomputed_row_tokens:
        raise ValueError(f"row_tokens mismatch for {slice_names}")

    max_row_diff = float(np.max(np.abs(np.asarray(exp_rkl, dtype=np.float64) - np.asarray(recomputed_row_kl, dtype=np.float64))))
    if max_row_diff > tol:
        raise ValueError(f"row_kl parity failed for {slice_names}: max_abs_diff={max_row_diff:.3e} > {tol:.1e}")

    if not ranked_chunks:
        raise ValueError(f"No ranked scored tokens found for {slice_names}")
    all_scored = np.concatenate(ranked_chunks)
    cvar5 = float(compute_cvar(all_scored))
    return cvar5, max_row_diff


def _reseal_score_payload(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    out.pop("scorecard_sha256", None)
    out["scorecard_sha256"] = _canonical_json_sha256(out)
    return out


def recompute_global_cvar5_for_arm(
    arm_dir: Path,
    packed_masks: dict[str, Any],
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Compute exact global-token CVaR-5% for both full_release and fast_core from saved .npy arrays."""
    fr_path = arm_dir / "scores" / "full_release.json"
    fc_path = arm_dir / "scores" / "fast_core.json"
    fs_npy = arm_dir / "full_standard_kl.npy"
    l32_npy = arm_dir / "long_32k_kl.npy"

    if not (fs_npy.is_file() and l32_npy.is_file()):
        raise FileNotFoundError(f"Missing raw KL .npy arrays in {arm_dir}")

    fr_doc = json.loads(fr_path.read_text(encoding="utf-8"))
    fc_doc = json.loads(fc_path.read_text(encoding="utf-8"))

    n_fast = int(packed_masks["slices"]["fast_core"]["score_mask"].shape[0])
    n_ext = int(packed_masks["slices"]["full_extension"]["score_mask"].shape[0])

    fs_kl = np.load(fs_npy)
    l32_kl = np.load(l32_npy)
    if fs_kl.shape[0] != n_fast + n_ext:
        raise ValueError(
            f"{arm_dir.name}: full_standard_kl rows {fs_kl.shape[0]} != fast_core ({n_fast}) + full_extension ({n_ext})"
        )

    kl_map = {
        "fast_core": fs_kl[:n_fast],
        "full_extension": fs_kl[n_fast : n_fast + n_ext],
        "long_32k": l32_kl,
    }
    full_cvar5, full_row_diff = _recompute_slice_global_cvar5(
        kl_map,
        packed_masks,
        ("fast_core", "full_extension", "long_32k"),
        fr_doc,
        expected_sm_sha=packed_masks["full_score_mask_sha256"],
        tol=tol,
    )
    fast_cvar5, fast_row_diff = _recompute_slice_global_cvar5(
        kl_map,
        packed_masks,
        ("fast_core",),
        fc_doc,
        expected_sm_sha=packed_masks["fast_score_mask_sha256"],
        tol=tol,
    )
    return {
        "full_cvar5_kl": full_cvar5,
        "fast_cvar5_kl": fast_cvar5,
        "full_row_kl_max_abs_diff": full_row_diff,
        "fast_row_kl_max_abs_diff": fast_row_diff,
    }


def _arm_is_already_global(fr_doc: dict[str, Any], fc_doc: dict[str, Any], summary: dict[str, Any]) -> bool:
    fr_top = fr_doc.get("cvar5_kl")
    fc_top = fc_doc.get("cvar5_kl")
    if not (_is_finite_number(fr_top) and _is_finite_number(fc_top)):
        return False
    sm_fr = (summary.get("full_release") or {}).get("cvar5_kl")
    sm_fc = (summary.get("fast_core") or {}).get("cvar5_kl")
    if not (_is_finite_number(sm_fr) and _is_finite_number(sm_fc)):
        return False
    return abs(float(fr_top) - float(sm_fr)) <= 1e-9 and abs(float(fc_top) - float(sm_fc)) <= 1e-9


def reemit_legacy_cvar5_dir(
    *,
    source_dir: Path,
    packed_root: Path,
    stage_dir: Path,
    family_packed_map: dict[str, str] | None = None,
    verify_global: bool = True,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Audit all arms in `source_dir` (read-only), verify global parity, and stage re-emitted legacy arms."""
    source_dir = Path(source_dir).resolve()
    packed_root = Path(packed_root).resolve()
    stage_dir = Path(stage_dir).resolve()
    if stage_dir == source_dir or source_dir in stage_dir.parents:
        raise ValueError(f"Refusing to write staging outputs inside read-only source_dir: {stage_dir}")
    stage_dir.mkdir(parents=True, exist_ok=True)

    fam_map = dict(DEFAULT_FAMILY_PACKED_MAP)
    if family_packed_map:
        fam_map.update(family_packed_map)

    mask_cache: dict[Path, dict[str, Any]] = {}

    def _get_masks(fam: str) -> dict[str, Any]:
        if fam not in fam_map:
            raise KeyError(f"No packed corpus mapping configured for family {fam!r}")
        pdir = packed_root / fam_map[fam]
        if pdir not in mask_cache:
            mask_cache[pdir] = load_packed_slice_masks(pdir)
        return mask_cache[pdir]

    arm_dirs = sorted(
        p for p in source_dir.iterdir()
        if p.is_dir() and (p / "scores" / "summary.json").is_file()
    )

    counts = {
        "total_arms": len(arm_dirs),
        "already_global": 0,
        "already_global_verified_with_npy": 0,
        "already_global_without_npy": 0,
        "legacy_total": 0,
        "legacy_reemitted_global": 0,
        "legacy_missing_npy_nulled": 0,
    }
    by_family_reemitted: dict[str, int] = {}
    by_family_nulled: dict[str, int] = {}
    max_global_full_diff = 0.0
    max_global_fast_diff = 0.0
    max_legacy_row_kl_diff = 0.0
    arm_entries: list[dict[str, Any]] = []

    for adir in arm_dirs:
        scores_dir = adir / "scores"
        fr_path = scores_dir / "full_release.json"
        fc_path = scores_dir / "fast_core.json"
        sm_path = scores_dir / "summary.json"
        rm_path = adir / "run_meta.json"
        pr_path = scores_dir / "procedural.json"

        fr_doc = json.loads(fr_path.read_text(encoding="utf-8"))
        fc_doc = json.loads(fc_path.read_text(encoding="utf-8"))
        summary = json.loads(sm_path.read_text(encoding="utf-8"))
        run_meta = json.loads(rm_path.read_text(encoding="utf-8")) if rm_path.is_file() else {}
        fam = _infer_family_from_arm(adir, summary, run_meta)

        has_npy = (adir / "full_standard_kl.npy").is_file() and (adir / "long_32k_kl.npy").is_file()
        is_glob = _arm_is_already_global(fr_doc, fc_doc, summary)

        if is_glob:
            counts["already_global"] += 1
            if verify_global and has_npy:
                masks = _get_masks(fam)
                rec = recompute_global_cvar5_for_arm(adir, masks, tol=tol)
                df_full = abs(rec["full_cvar5_kl"] - float(fr_doc["cvar5_kl"]))
                df_fast = abs(rec["fast_cvar5_kl"] - float(fc_doc["cvar5_kl"]))
                if df_full > tol or df_fast > tol:
                    raise ValueError(
                        f"Global CVaR-5% parity FAILED for {adir.name}: "
                        f"full_diff={df_full:.3e}, fast_diff={df_fast:.3e} (tol={tol:.1e})"
                    )
                max_global_full_diff = max(max_global_full_diff, df_full)
                max_global_fast_diff = max(max_global_fast_diff, df_fast)
                counts["already_global_verified_with_npy"] += 1
                arm_entries.append(
                    {
                        "slug": adir.name,
                        "family": fam,
                        "action": "already_global_verified",
                        "full_cvar5_kl": float(fr_doc["cvar5_kl"]),
                        "fast_cvar5_kl": float(fc_doc["cvar5_kl"]),
                        "parity_full_abs_diff": df_full,
                        "parity_fast_abs_diff": df_fast,
                    }
                )
            else:
                if not has_npy:
                    counts["already_global_without_npy"] += 1
                arm_entries.append(
                    {
                        "slug": adir.name,
                        "family": fam,
                        "action": "already_global_unverified_no_npy" if not has_npy else "already_global_skipped_verify",
                        "full_cvar5_kl": float(fr_doc["cvar5_kl"]),
                        "fast_cvar5_kl": float(fc_doc["cvar5_kl"]),
                    }
                )
            continue

        # Legacy arm: stage updated files in stage_dir / adir.name (never touch source_dir!)
        counts["legacy_total"] += 1
        old_full = (summary.get("full_release") or {}).get("cvar5_kl")
        old_fast = (summary.get("fast_core") or {}).get("cvar5_kl")
        old_method = (summary.get("full_release") or {}).get("cvar5_method")

        out_arm = stage_dir / adir.name
        out_scores = out_arm / "scores"
        out_scores.mkdir(parents=True, exist_ok=True)
        if rm_path.is_file():
            shutil.copy2(rm_path, out_arm / "run_meta.json")
        if pr_path.is_file():
            shutil.copy2(pr_path, out_scores / "procedural.json")

        fr_new = dict(fr_doc)
        fc_new = dict(fc_doc)
        sm_new = json.loads(json.dumps(summary))

        if has_npy:
            masks = _get_masks(fam)
            rec = recompute_global_cvar5_for_arm(adir, masks, tol=tol)
            new_full = rec["full_cvar5_kl"]
            new_fast = rec["fast_cvar5_kl"]
            max_legacy_row_kl_diff = max(
                max_legacy_row_kl_diff,
                rec["full_row_kl_max_abs_diff"],
                rec["fast_row_kl_max_abs_diff"],
            )

            fr_new["cvar5_kl"] = new_full
            fr_new["cvar5_method"] = GLOBAL_CVAR5_METHOD
            fc_new["cvar5_kl"] = new_fast
            fc_new["cvar5_method"] = GLOBAL_CVAR5_METHOD
            sm_new["full_release"]["cvar5_kl"] = new_full
            sm_new["full_release"]["cvar5_method"] = GLOBAL_CVAR5_METHOD
            sm_new["fast_core"]["cvar5_kl"] = new_fast
            sm_new["fast_core"]["cvar5_method"] = GLOBAL_CVAR5_METHOD

            counts["legacy_reemitted_global"] += 1
            by_family_reemitted[fam] = by_family_reemitted.get(fam, 0) + 1
            action = "reemitted_global_from_npy"
            note = ""
        else:
            new_full = None
            new_fast = None
            fr_new["cvar5_kl"] = None
            fr_new["cvar5_method"] = LEGACY_CVAR5_METHOD
            fc_new["cvar5_kl"] = None
            fc_new["cvar5_method"] = LEGACY_CVAR5_METHOD
            sm_new["full_release"]["cvar5_kl"] = None
            sm_new["full_release"]["cvar5_method"] = LEGACY_CVAR5_METHOD
            sm_new["fast_core"]["cvar5_kl"] = None
            sm_new["fast_core"]["cvar5_method"] = LEGACY_CVAR5_METHOD

            counts["legacy_missing_npy_nulled"] += 1
            by_family_nulled[fam] = by_family_nulled.get(fam, 0) + 1
            action = "nulled_missing_npy"
            note = (
                "Raw full_standard_kl.npy / long_32k_kl.npy absent and full_release.json lacks "
                f"bound cvar5_kl (prior summary cvar5_method={old_method!r}); nulled fail-closed."
            )

        _atomic_write_json(out_scores / "full_release.json", _reseal_score_payload(fr_new))
        _atomic_write_json(out_scores / "fast_core.json", _reseal_score_payload(fc_new))
        _atomic_write_json(out_scores / "summary.json", sm_new)

        arm_entries.append(
            {
                "slug": adir.name,
                "family": fam,
                "action": action,
                "old_full_cvar5_kl": old_full,
                "new_full_cvar5_kl": new_full,
                "old_fast_cvar5_kl": old_fast,
                "new_fast_cvar5_kl": new_fast,
                "cvar5_method": GLOBAL_CVAR5_METHOD if has_npy else LEGACY_CVAR5_METHOD,
                "note": note,
            }
        )

    manifest = {
        "schema_version": "quantmark-cvar5-reemit-v1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_dir": str(source_dir),
        "packed_root": str(packed_root),
        "stage_dir": str(stage_dir),
        "parity_tolerance": tol,
        "counts": counts,
        "by_family_reemitted": by_family_reemitted,
        "by_family_nulled": by_family_nulled,
        "global_parity_check": {
            "verified_arms": counts["already_global_verified_with_npy"],
            "max_full_cvar5_abs_diff": max_global_full_diff,
            "max_fast_cvar5_abs_diff": max_global_fast_diff,
            "passed": max_global_full_diff <= tol and max_global_fast_diff <= tol,
        },
        "legacy_row_kl_max_abs_diff": max_legacy_row_kl_diff,
        "arms": arm_entries,
    }
    _atomic_write_json(stage_dir / "reemit_manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", type=Path, required=True, help="Read-only QuantMark results directory")
    ap.add_argument("--packed-root", type=Path, required=True, help="Packed corpus root directory")
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR, help="Staging output directory")
    ap.add_argument("--no-verify-global", action="store_true", help="Skip parity re-check on already-global arms")
    ap.add_argument("--tol", type=float, default=1e-9, help="Maximum allowed absolute tolerance (default 1e-9)")
    args = ap.parse_args(argv)

    manifest = reemit_legacy_cvar5_dir(
        source_dir=args.source_dir,
        packed_root=args.packed_root,
        stage_dir=args.stage_dir,
        verify_global=not args.no_verify_global,
        tol=args.tol,
    )
    c = manifest["counts"]
    gp = manifest["global_parity_check"]
    print(
        f"CVaR-5% re-emit complete -> {args.stage_dir}\n"
        f"  total arms               : {c['total_arms']}\n"
        f"  already global           : {c['already_global']} "
        f"(verified {gp['verified_arms']} w/ .npy: max full diff={gp['max_full_cvar5_abs_diff']:.3e}, "
        f"max fast diff={gp['max_fast_cvar5_abs_diff']:.3e})\n"
        f"  legacy total             : {c['legacy_total']}\n"
        f"  legacy re-emitted global : {c['legacy_reemitted_global']} {manifest['by_family_reemitted']}\n"
        f"  legacy nulled (no .npy)  : {c['legacy_missing_npy_nulled']} {manifest['by_family_nulled']}\n"
        f"  legacy row_kl max diff   : {manifest['legacy_row_kl_max_abs_diff']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
