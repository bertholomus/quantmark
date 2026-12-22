#!/usr/bin/env python3
"""Single-pass score emitter and analyzer for QuantMark (Kindling KL Eval Corpus v1).

Converts per-slice per-position KL arrays (`full_standard_kl.npy` + `long_32k_kl.npy`, plus
optional Layer 2 procedural KL arrays and optional logit-aux arrays) against a packed model
directory into:
  - `full_release.json`: bound payload with explicit release_completeness; partial runs cannot pass --require-full-release
  - `fast_core.json`: first 140 rows sliced directly from `full_standard_kl.npy[:140]` (zero redundant forward pass)
  - `procedural.json`: optional Layer 2 procedural payload (when `--proc-packed-dir` + procedural KL arrays are supplied)
  - `summary.json`: single-quant macro KL (all / core / canary), fidelity %, worst-domain floor,
    use-case pills, zero-GPU tail/cliff/CVaR/control/context diagnostics, optional logit & optimal-
    temperature (beta*) decomposition, Public vs. Private Benchmax Alarm, and sanitized metadata.

Usage:
  python3 quant/kl_eval/emit_scores.py \\
      --packed-dir corpus_v1/packed/deepseek-v4.1-flash-1214 \\
      --full-standard-kl results/ds41_k3/full_standard_kl.npy \\
      --long-32k-kl results/ds41_k3/long_32k_kl.npy \\
      --meta results/ds41_k3/run_meta.json \\
      --out-dir results/ds41_k3/scores
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from quant.kl_eval.compare_kl import (
        _canonical_json_sha256,
        _validate_diagnostic_kl,
        _beta_estimate,
        _solve_beta_star_from_means,
        analyze_single_quant_benchmax,
        verify_inputs_against_packed_dir,
    )
    from quant.kl_eval.logit_metrics import (
        MARGIN_BUCKET_NAMES,
        TOOL_FORK_DOMAINS,
        TURN_DEPTH_BUCKET_NAMES,
        compute_cvar,
        compute_turn_depth_buckets_1d,
    )
    from quant.kl_eval.pack_corpus import (packed_release_completeness, private_score_binding,
                             procedural_coverage, verify_packed_files)
    from quant.kl_eval.schema import (
        BETA_GRID,
        BETA_GRID_NON_UNIT,
        CANARY_DOMAINS,
        CONF_BUCKET_NAMES,
        CORPUS_VERSION,
        DOMAIN_TO_PROCEDURAL_CATEGORY,
        DOMAINS,
        ID_TO_DOMAIN,
        ID_TO_TIER,
        POS_BUCKET_NAMES,
        PROCEDURAL_CATEGORIES,
        SLICES,
        TOKEN_CLASS_NAMES,
        validate_run_metadata,
    )
else:
    from .compare_kl import (
        _canonical_json_sha256,
        _validate_diagnostic_kl,
        _beta_estimate,
        _solve_beta_star_from_means,
        analyze_single_quant_benchmax,
        verify_inputs_against_packed_dir,
    )
    from .logit_metrics import (
        MARGIN_BUCKET_NAMES,
        TOOL_FORK_DOMAINS,
        TURN_DEPTH_BUCKET_NAMES,
        compute_cvar,
        compute_turn_depth_buckets_1d,
    )
    from .pack_corpus import (packed_release_completeness, private_score_binding,
                             procedural_coverage, verify_packed_files)
    from .schema import (
        BETA_GRID,
        BETA_GRID_NON_UNIT,
        CANARY_DOMAINS,
        CONF_BUCKET_NAMES,
        CORPUS_VERSION,
        DOMAIN_TO_PROCEDURAL_CATEGORY,
        DOMAINS,
        ID_TO_DOMAIN,
        ID_TO_TIER,
        POS_BUCKET_NAMES,
        PROCEDURAL_CATEGORIES,
        SLICES,
        TOKEN_CLASS_NAMES,
        validate_run_metadata,
    )

# Token-class integer ID mapping matching logit_metrics.py
_TOKEN_CLASS_ID_TO_NAME: dict[int, str] = {
    0: "lexical_other",
    1: "control_protocol",
    2: "digits",
    3: "struct_syntax",
}
_CONF_LOCKED_MAX = 0.25
_CONF_CONSTRAINED_MAX = 1.50
_BETA_UNIT_INDEX = BETA_GRID.index(1.00)


def solve_beta_star(
    mean_kl: float,
    mean_h_p: float,
    mean_ep_q: float,
    mean_lse_grid: np.ndarray | list[float],
) -> tuple[float, float, float]:
    """Solve optimal post-hoc temperature scaling beta* via smooth spline minimization in ln(beta).

    Returns `(beta_star, kl_irrev, kl_scale)` where `kl_irrev = clamp(L(beta*), 0, mean_kl)`
    and `kl_scale = max(0.0, mean_kl - kl_irrev)`.
    """
    return _solve_beta_star_from_means(mean_kl, mean_h_p, mean_ep_q, mean_lse_grid)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _load_slice_bundle(packed_dir: Path, slice_name: str) -> dict[str, np.ndarray]:
    manifest = json.loads((packed_dir / "pack_manifest.json").read_text())
    bundles, _ = verify_packed_files(packed_dir, manifest, required=(slice_name,))
    return bundles[slice_name]


def _normalize_lse_grid_row(vec: np.ndarray) -> list[float]:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == len(BETA_GRID_NON_UNIT):
        return [float(x) for x in arr]
    if arr.size == len(BETA_GRID):
        return [float(arr[i]) for i in range(len(BETA_GRID)) if i != _BETA_UNIT_INDEX]
    raise ValueError(
        f"lse_grid last dim must be {len(BETA_GRID_NON_UNIT)} or {len(BETA_GRID)}, got {arr.size}"
    )


def _aux_receipts(aux, kl, sm, pack_sha, row_ids, arm):
    """One receipt per row so full_standard can be sliced without rebinding."""
    if not isinstance(arm, str) or not arm.strip():
        raise ValueError("Auxiliary metrics require the expected arm")
    if kl.shape != sm.shape or len(row_ids) != len(sm) or not np.all(np.isfinite(kl[sm]) & (kl[sm] >= 0)):
        raise ValueError("Invalid auxiliary KL or score mask")
    metrics = {k: np.asarray(v) for k, v in aux.items() if k != "aux_binding_sha256"}
    if not metrics or any(a.ndim == 0 or len(a) != len(sm) or a.dtype.kind not in "biuf"
                          for a in metrics.values()):
        raise ValueError("Expected numeric auxiliary arrays with one entry per row")
    counts = sm.sum(1)
    if np.any(counts == 0) or ("row_tokens" in metrics and not np.array_equal(metrics["row_tokens"], counts)):
        raise ValueError("Auxiliary token counts disagree with score mask")
    if "row_kl" in metrics:
        means = np.where(sm, kl, 0.).sum(1) / counts
        if metrics["row_kl"].shape != means.shape or not np.allclose(metrics["row_kl"], means, rtol=1e-10, atol=1e-14):
            raise ValueError("Auxiliary row KL disagrees with scored KL")
    keys = sorted(metrics)
    layout = [(k, metrics[k].dtype.str, metrics[k].shape[1:]) for k in keys]
    base = hashlib.sha256(json.dumps([arm, pack_sha, layout]).encode())
    digests = []
    for i, row_id in enumerate(row_ids):
        h = base.copy()
        h.update(json.dumps([row_id, int(counts[i]), sm.shape[1]]).encode())
        h.update(sm[i].tobytes())
        h.update(np.asarray(kl[i, sm[i]], dtype="<f8").tobytes())
        for k in keys:
            h.update(metrics[k][i].tobytes())
        digests.append(h.hexdigest())
    return np.asarray(digests, dtype="U64")


def bind_aux_metrics(aux, kl, packed_dir, slices, arm):
    """Bind companion metrics at production time, before saving either artifact."""
    if "aux_binding_sha256" in aux:
        raise ValueError("Cannot rebind previously produced auxiliary data")
    packed_dir = Path(packed_dir)
    raw = (packed_dir / "pack_manifest.json").read_bytes()
    bundles, _ = verify_packed_files(packed_dir, json.loads(raw), required=slices)
    masks = [bundles[sl]["score_mask"] for sl in slices]
    row_ids = [f"{sl}:{i}" for sl, mask in zip(slices, masks) for i in range(len(mask))]
    receipts = _aux_receipts(aux, np.asarray(kl, dtype=np.float64), np.concatenate(masks),
                             hashlib.sha256(raw).hexdigest(), row_ids, arm)
    return {**aux, "aux_binding_sha256": receipts}


def build_bound_score_payload(
    packed_dir: Path,
    slice_kl_per_pos: dict[str, np.ndarray],
    *,
    slices: tuple[str, ...] = SLICES,
    metadata: dict[str, Any] | None = None,
    strict_meta: bool = False,
    control_token_ids: set[int] | list[int] | None = None,
    vocab_token_classes: np.ndarray | None = None,
    slice_aux_per_pos: dict[str, dict[str, np.ndarray]] | None = None,
    slice_row_aux: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a cryptographically bound QuantMark v1.0 per-row KL score payload."""
    manifest_path = packed_dir / "pack_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing pack_manifest.json in {packed_dir}")
    raw = manifest_path.read_bytes()
    pack_sha = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)

    clean_meta: dict[str, Any] = {}
    if metadata is not None:
        clean_meta, meta_errs = validate_run_metadata(metadata, strict=strict_meta)
        if meta_errs:
            raise ValueError("Invalid run metadata: " + "; ".join(meta_errs))
    elif strict_meta:
        _, meta_errs = validate_run_metadata({}, strict=True)
        if meta_errs:
            raise ValueError("Invalid run metadata: " + "; ".join(meta_errs))

    bundles, vtc = verify_packed_files(packed_dir, manifest, required=slices)
    ctrl_ids = set(manifest.get("control_token_ids", []))
    if control_token_ids is not None and set(control_token_ids) != ctrl_ids:
        raise ValueError("Unbound control token IDs")
    if vocab_token_classes is not None and not np.array_equal(vocab_token_classes, vtc):
        raise ValueError("Unbound vocab token classes")
    has_token_classes = vtc is not None or bool(ctrl_ids)

    row_ids: list[str] = []
    row_kl: list[float] = []
    row_tokens: list[int] = []
    row_domains: list[str] = []
    row_tiers: list[str] = []
    row_slices: list[str] = []

    # Always-computed zero-GPU tail / cliff / CVaR / context arrays
    row_cliff_1: list[float] = []
    row_cliff_2: list[float] = []
    row_tail_kl_1: list[float] = []
    row_cvar5_kl: list[float] = []
    long_32k_4k_bins: dict[str, list[float | None]] = {}

    pb_kl: dict[str, list[float]] = {k: [] for k in POS_BUCKET_NAMES}
    pb_cliff_1: dict[str, list[float]] = {k: [] for k in POS_BUCKET_NAMES}
    pb_rows: dict[str, list[int]] = {k: [] for k in POS_BUCKET_NAMES}
    pb_tokens: dict[str, list[int]] = {k: [] for k in POS_BUCKET_NAMES}

    # Optional token-class slicing
    row_control_kl: list[float | None] = []
    row_control_tokens: list[int] = []
    tc_kl: dict[str, list[float]] = {k: [] for k in TOKEN_CLASS_NAMES}
    tc_tokens: dict[str, list[int]] = {k: [] for k in TOKEN_CLASS_NAMES}
    tc_rows: dict[str, list[int]] = {k: [] for k in TOKEN_CLASS_NAMES}

    # Optional logit-aux per-row accumulators
    aux_scalar_keys = (
        ("top1_match", "row_top1_match"),
        ("flip_regret", "row_flip_regret"),
        ("hard_flip_05", "row_hard_flip_05"),
        ("reverse_kl", "row_reverse_kl"),
        ("entropy_delta", "row_entropy_delta"),
        ("teacher_entropy", "row_teacher_entropy"),
        ("ep_q", "row_ep_q"),
    )
    aux_lists: dict[str, list[float]] = {}
    row_lse_grid: list[list[float]] = []
    cb_kl: dict[str, list[float]] = {k: [] for k in CONF_BUCKET_NAMES}
    cb_tokens: dict[str, list[int]] = {k: [] for k in CONF_BUCKET_NAMES}
    cb_rows: dict[str, list[int]] = {k: [] for k in CONF_BUCKET_NAMES}
    has_conf_buckets = False

    # Gap 4: close-margin flips, margin buckets, tool-fork slice, and turn-depth decay
    row_cm_tokens: list[int] = []
    row_cm_flips: list[int] = []
    mb_tokens: dict[str, list[int]] = {k: [] for k in MARGIN_BUCKET_NAMES}
    mb_flips: dict[str, list[int]] = {k: [] for k in MARGIN_BUCKET_NAMES}
    mb_kl: dict[str, list[float]] = {k: [] for k in MARGIN_BUCKET_NAMES}
    mb_rows: dict[str, list[int]] = {k: [] for k in MARGIN_BUCKET_NAMES}
    has_margin_buckets = False

    tf_rows: list[int] = []
    tf_tokens: list[int] = []
    tf_kl: list[float] = []
    tf_top1_hits: list[int | None] = []
    tf_cm_tokens: list[int | None] = []
    tf_cm_flips: list[int | None] = []

    td_rows: dict[str, list[int]] = {k: [] for k in TURN_DEPTH_BUCKET_NAMES}
    td_tokens: dict[str, list[int]] = {k: [] for k in TURN_DEPTH_BUCKET_NAMES}
    td_kl: dict[str, list[float]] = {k: [] for k in TURN_DEPTH_BUCKET_NAMES}
    td_cliff_1: dict[str, list[float]] = {k: [] for k in TURN_DEPTH_BUCKET_NAMES}
    td_hf_hits: dict[str, list[int | None]] = {k: [] for k in TURN_DEPTH_BUCKET_NAMES}
    td_cm_tokens: dict[str, list[int | None]] = {k: [] for k in TURN_DEPTH_BUCKET_NAMES}
    td_cm_flips: dict[str, list[int | None]] = {k: [] for k in TURN_DEPTH_BUCKET_NAMES}

    # Corpus-level exact token quantiles (ranked rows only: tier != "calib_trap")
    ranked_scored_chunks: list[np.ndarray] = []

    h_sm = hashlib.sha256()
    h_vm = hashlib.sha256()
    h_pb = hashlib.sha256()

    # Split-root hashes: public-only and salted private
    h_pub_ids = hashlib.sha256()
    h_pub_dom = hashlib.sha256()
    h_pub_vm = hashlib.sha256()
    h_pub_sm = hashlib.sha256()
    h_pub_pb = hashlib.sha256()

    for sl in slices:
        if sl not in slice_kl_per_pos:
            raise ValueError(f"Missing KL array for slice '{sl}'")
        b = bundles[sl]
        ids = np.asarray(b["ids"])
        sm = np.asarray(b["score_mask"], dtype=np.bool_)
        vm = np.asarray(b["valid_mask"], dtype=np.bool_)
        pb = np.asarray(b["pos_buckets"], dtype=np.int8)
        dom_arr = np.asarray(b["domain_ids"])
        tier_arr = np.asarray(b["tier_ids"])
        fm_arr = np.asarray(b["fork_mask"], dtype=np.bool_) if "fork_mask" in b else None

        kl = np.asarray(slice_kl_per_pos[sl], dtype=np.float64)
        if kl.shape != sm.shape:
            raise ValueError(
                f"Slice '{sl}' kl_per_pos shape {kl.shape} != packed score_mask shape {sm.shape}"
            )
        if not bool(np.all(np.isfinite(kl[sm]) & (kl[sm] >= 0))):
            raise ValueError(f"Slice '{sl}' contains negative or non-finite KL values where score_mask is True")

        h_sm.update(np.ascontiguousarray(sm).tobytes())
        h_vm.update(np.ascontiguousarray(vm).tobytes())
        h_pb.update(np.ascontiguousarray(pb).tobytes())

        pub_m = tier_arr == 0
        if bool(pub_m.any()):
            h_pub_ids.update(np.ascontiguousarray(ids[pub_m]).tobytes())
            h_pub_dom.update(np.ascontiguousarray(dom_arr[pub_m]).tobytes())
            h_pub_vm.update(np.ascontiguousarray(vm[pub_m]).tobytes())
            h_pub_sm.update(np.ascontiguousarray(sm[pub_m]).tobytes())
            h_pub_pb.update(np.ascontiguousarray(pb[pub_m]).tobytes())

        sl_aux_pp = (slice_aux_per_pos or {}).get(sl) or {}
        sl_aux_row = (slice_row_aux or {}).get(sl) or {}
        n_rows, seq_minus_1 = sm.shape

        for companion in (sl_aux_pp, sl_aux_row):
            if companion:
                expected = _aux_receipts(companion, kl, sm, pack_sha, [f"{sl}:{i}" for i in range(n_rows)],
                                         clean_meta.get("arm") or clean_meta.get("label"))
                if not np.array_equal(companion.get("aux_binding_sha256"), expected):
                    raise ValueError(f"{sl}: missing or mismatched auxiliary row receipts")

        # Validate per-position aux array shapes upfront
        for raw_k, _ in aux_scalar_keys:
            if raw_k in sl_aux_pp and sl_aux_pp[raw_k] is not None:
                arr = np.asarray(sl_aux_pp[raw_k], dtype=np.float64)
                if arr.shape != sm.shape:
                    raise ValueError(f"Slice '{sl}' aux '{raw_k}' shape {arr.shape} != {sm.shape}")
        if "lse_grid" in sl_aux_pp and sl_aux_pp["lse_grid"] is not None:
            lg = np.asarray(sl_aux_pp["lse_grid"], dtype=np.float64)
            if lg.ndim != 3 or lg.shape[:2] != sm.shape:
                raise ValueError(f"Slice '{sl}' aux 'lse_grid' shape {lg.shape} != ({n_rows}, {seq_minus_1}, 8|9)")

        for r_idx in range(n_rows):
            sm_row = sm[r_idx]
            cnt = int(sm_row.sum())
            if cnt <= 0:
                raise ValueError(f"Slice '{sl}' row {r_idx} has 0 scored tokens")
            global_idx = len(row_ids)
            rid = f"{sl}:{r_idx}"
            tier_name = ID_TO_TIER[int(tier_arr[r_idx])]
            r_vals = kl[r_idx][sm_row]

            if tier_name != "calib_trap":
                ranked_scored_chunks.append(r_vals)

            row_ids.append(rid)
            row_kl.append(float(r_vals.mean()))
            row_tokens.append(cnt)
            row_domains.append(ID_TO_DOMAIN[int(dom_arr[r_idx])])
            row_tiers.append(tier_name)
            row_slices.append(sl)

            row_cliff_1.append(float(np.mean(r_vals >= 1.0)))
            row_cliff_2.append(float(np.mean(r_vals >= 2.0)))
            row_tail_kl_1.append(float(np.mean(np.maximum(0.0, r_vals - 1.0))))
            row_cvar5_kl.append(compute_cvar(r_vals, 0.05))

            pb_row = pb[r_idx]
            for bid, bname in enumerate(POS_BUCKET_NAMES):
                bm = sm_row & (pb_row == bid)
                bcnt = int(bm.sum())
                if bcnt > 0:
                    bvals = kl[r_idx][bm]
                    pb_kl[bname].append(float(bvals.mean()))
                    pb_cliff_1[bname].append(float(np.mean(bvals >= 1.0)))
                    pb_rows[bname].append(global_idx)
                    pb_tokens[bname].append(bcnt)

            if sl == "long_32k":
                bins_8: list[float | None] = []
                for bi in range(8):
                    lo_p = bi * 4096
                    hi_p = min(seq_minus_1, (bi + 1) * 4096)
                    if lo_p >= seq_minus_1:
                        bins_8.append(None)
                        continue
                    bm = sm_row[lo_p:hi_p]
                    if bool(bm.any()):
                        bins_8.append(float(kl[r_idx, lo_p:hi_p][bm].mean()))
                    else:
                        bins_8.append(None)
                long_32k_4k_bins[rid] = bins_8

            # Token-class slicing on next-token targets ids[r_idx, 1:]
            if has_token_classes:
                target_ids = ids[r_idx, 1:]
                scored_tids = target_ids[sm_row]
                if vtc is not None:
                    cls_ids = np.zeros(len(scored_tids), dtype=np.int8)
                    in_bounds = (scored_tids >= 0) & (scored_tids < vtc.size)
                    cls_ids[in_bounds] = vtc[scored_tids[in_bounds]]
                    if ctrl_ids:
                        ctrl_hit = np.isin(scored_tids, list(ctrl_ids))
                        cls_ids[ctrl_hit] = 1
                else:
                    cls_ids = np.where(np.isin(scored_tids, list(ctrl_ids)), 1, 0).astype(np.int8)

                ctrl_m = cls_ids == 1
                ctrl_cnt = int(ctrl_m.sum())
                row_control_tokens.append(ctrl_cnt)
                row_control_kl.append(float(r_vals[ctrl_m].mean()) if ctrl_cnt > 0 else None)

                for cid, cname in _TOKEN_CLASS_ID_TO_NAME.items():
                    cm = cls_ids == cid
                    ccnt = int(cm.sum())
                    if ccnt > 0:
                        tc_kl[cname].append(float(r_vals[cm].mean()))
                        tc_tokens[cname].append(ccnt)
                        tc_rows[cname].append(global_idx)

            # Optional per-position or pre-aggregated per-row logit aux
            for raw_k, out_k in aux_scalar_keys:
                if raw_k in sl_aux_pp and sl_aux_pp[raw_k] is not None:
                    arr = np.asarray(sl_aux_pp[raw_k], dtype=np.float64)
                    aux_lists.setdefault(out_k, []).append(float(arr[r_idx][sm_row].mean()))
                elif out_k in sl_aux_row and sl_aux_row[out_k] is not None:
                    aux_lists.setdefault(out_k, []).append(float(sl_aux_row[out_k][r_idx]))
                elif raw_k in sl_aux_row and sl_aux_row[raw_k] is not None:
                    aux_lists.setdefault(out_k, []).append(float(sl_aux_row[raw_k][r_idx]))

            if "lse_grid" in sl_aux_pp and sl_aux_pp["lse_grid"] is not None:
                lg = np.asarray(sl_aux_pp["lse_grid"], dtype=np.float64)
                row_lse_grid.append(_normalize_lse_grid_row(lg[r_idx][sm_row].mean(axis=0)))
            elif "row_lse_grid" in sl_aux_row and sl_aux_row["row_lse_grid"] is not None:
                row_lse_grid.append(_normalize_lse_grid_row(sl_aux_row["row_lse_grid"][r_idx]))
            elif "lse_grid" in sl_aux_row and sl_aux_row["lse_grid"] is not None:
                row_lse_grid.append(_normalize_lse_grid_row(sl_aux_row["lse_grid"][r_idx]))

            if "teacher_entropy" in sl_aux_pp and sl_aux_pp["teacher_entropy"] is not None:
                has_conf_buckets = True
                hp_row = np.asarray(sl_aux_pp["teacher_entropy"], dtype=np.float64)[r_idx][sm_row]
                bucket_masks = (
                    ("locked", hp_row < _CONF_LOCKED_MAX),
                    ("constrained", (hp_row >= _CONF_LOCKED_MAX) & (hp_row < _CONF_CONSTRAINED_MAX)),
                    ("branch", hp_row >= _CONF_CONSTRAINED_MAX),
                )
                for cb_name, cm in bucket_masks:
                    ccnt = int(cm.sum())
                    if ccnt > 0:
                        cb_kl[cb_name].append(float(r_vals[cm].mean()))
                        cb_tokens[cb_name].append(ccnt)
                        cb_rows[cb_name].append(global_idx)
            elif (
                "row_conf_tokens" in sl_aux_row
                and "row_conf_kl" in sl_aux_row
                and sl_aux_row["row_conf_tokens"] is not None
                and sl_aux_row["row_conf_kl"] is not None
            ):
                has_conf_buckets = True
                rc_tok = np.asarray(sl_aux_row["row_conf_tokens"][r_idx], dtype=np.int64)
                rc_kl = np.asarray(sl_aux_row["row_conf_kl"][r_idx], dtype=np.float64)
                for bi, cb_name in enumerate(CONF_BUCKET_NAMES):
                    if bi < rc_tok.size and bi < rc_kl.size:
                        ccnt = int(rc_tok[bi])
                        if ccnt > 0:
                            cb_kl[cb_name].append(float(rc_kl[bi]))
                            cb_tokens[cb_name].append(ccnt)
                            cb_rows[cb_name].append(global_idx)

            # Gap 4: close-margin flips & margin buckets (from per-pos or per-row aux)
            if "close_margin" in sl_aux_pp and "close_margin_flip" in sl_aux_pp:
                cm_pp = np.asarray(sl_aux_pp["close_margin"], dtype=np.bool_)[r_idx][sm_row]
                cmf_pp = np.asarray(sl_aux_pp["close_margin_flip"], dtype=np.bool_)[r_idx][sm_row]
                row_cm_tokens.append(int(cm_pp.sum()))
                row_cm_flips.append(int(cmf_pp.sum()))
            elif (
                "row_close_margin_tokens" in sl_aux_row
                and "row_close_margin_flips" in sl_aux_row
                and sl_aux_row["row_close_margin_tokens"] is not None
                and sl_aux_row["row_close_margin_flips"] is not None
            ):
                row_cm_tokens.append(int(sl_aux_row["row_close_margin_tokens"][r_idx]))
                row_cm_flips.append(int(sl_aux_row["row_close_margin_flips"][r_idx]))

            if (
                "row_margin_bucket_tokens" in sl_aux_row
                and "row_margin_bucket_flips" in sl_aux_row
                and "row_margin_bucket_kl" in sl_aux_row
                and sl_aux_row["row_margin_bucket_tokens"] is not None
            ):
                has_margin_buckets = True
                rm_tok = np.asarray(sl_aux_row["row_margin_bucket_tokens"][r_idx], dtype=np.int64)
                rm_flp = np.asarray(sl_aux_row["row_margin_bucket_flips"][r_idx], dtype=np.int64)
                rm_kl = np.asarray(sl_aux_row["row_margin_bucket_kl"][r_idx], dtype=np.float64)
                for bi, mb_name in enumerate(MARGIN_BUCKET_NAMES):
                    if bi < rm_tok.size:
                        bcnt = int(rm_tok[bi])
                        if bcnt > 0:
                            mb_tokens[mb_name].append(bcnt)
                            mb_flips[mb_name].append(int(rm_flp[bi]))
                            mb_kl[mb_name].append(float(rm_kl[bi]))
                            mb_rows[mb_name].append(global_idx)

            # Gap 4: Tool-fork slice & multi-turn depth decay on agentic / realmark_sessions rows
            dom_name = row_domains[-1]
            if dom_name in TOOL_FORK_DOMAINS:
                if fm_arr is not None:
                    fmask = sm_row & fm_arr[r_idx]
                    fcnt = int(fmask.sum())
                    if fcnt > 0:
                        tf_rows.append(global_idx)
                        tf_tokens.append(fcnt)
                        tf_kl.append(float(kl[r_idx][fmask].mean()))
                        if (
                            "row_fork_tokens" in sl_aux_row
                            and "row_fork_top1_hits" in sl_aux_row
                            and int(sl_aux_row["row_fork_tokens"][r_idx]) == fcnt
                        ):
                            tf_top1_hits.append(int(sl_aux_row["row_fork_top1_hits"][r_idx]))
                        elif "top1_match" in sl_aux_pp and sl_aux_pp["top1_match"] is not None:
                            t1_pp = np.asarray(sl_aux_pp["top1_match"], dtype=np.bool_)[r_idx]
                            tf_top1_hits.append(int(t1_pp[fmask].sum()))
                        else:
                            tf_top1_hits.append(None)

                        if (
                            "row_fork_close_margin_tokens" in sl_aux_row
                            and "row_fork_close_margin_flips" in sl_aux_row
                            and int(sl_aux_row.get("row_fork_tokens", [fcnt] * n_rows)[r_idx]) == fcnt
                        ):
                            tf_cm_tokens.append(int(sl_aux_row["row_fork_close_margin_tokens"][r_idx]))
                            tf_cm_flips.append(int(sl_aux_row["row_fork_close_margin_flips"][r_idx]))
                        elif "close_margin" in sl_aux_pp and "close_margin_flip" in sl_aux_pp:
                            tf_cm_tokens.append(int(np.asarray(sl_aux_pp["close_margin"], dtype=np.bool_)[r_idx][fmask].sum()))
                            tf_cm_flips.append(int(np.asarray(sl_aux_pp["close_margin_flip"], dtype=np.bool_)[r_idx][fmask].sum()))
                        else:
                            tf_cm_tokens.append(None)
                            tf_cm_flips.append(None)

                tb_row = compute_turn_depth_buckets_1d(sm_row)
                r_turn_tok_aux = sl_aux_row.get("row_turn_tokens")
                r_turn_hf_aux = sl_aux_row.get("row_turn_hard_flip_hits")
                r_turn_cmt_aux = sl_aux_row.get("row_turn_close_margin_tokens")
                r_turn_cmf_aux = sl_aux_row.get("row_turn_close_margin_flips")
                for bi, tb_name in enumerate(TURN_DEPTH_BUCKET_NAMES):
                    tm = sm_row & (tb_row == bi)
                    tcnt = int(tm.sum())
                    if tcnt > 0:
                        tvals = kl[r_idx][tm]
                        td_rows[tb_name].append(global_idx)
                        td_tokens[tb_name].append(tcnt)
                        td_kl[tb_name].append(float(tvals.mean()))
                        td_cliff_1[tb_name].append(float(np.mean(tvals >= 1.0)))
                        aux_ok = r_turn_tok_aux is not None and int(r_turn_tok_aux[r_idx][bi]) == tcnt
                        if aux_ok and r_turn_hf_aux is not None:
                            td_hf_hits[tb_name].append(int(r_turn_hf_aux[r_idx][bi]))
                        elif "hard_flip_05" in sl_aux_pp and sl_aux_pp["hard_flip_05"] is not None:
                            td_hf_hits[tb_name].append(int(np.asarray(sl_aux_pp["hard_flip_05"], dtype=np.bool_)[r_idx][tm].sum()))
                        else:
                            td_hf_hits[tb_name].append(None)

                        if aux_ok and r_turn_cmt_aux is not None and r_turn_cmf_aux is not None:
                            td_cm_tokens[tb_name].append(int(r_turn_cmt_aux[r_idx][bi]))
                            td_cm_flips[tb_name].append(int(r_turn_cmf_aux[r_idx][bi]))
                        elif "close_margin" in sl_aux_pp and "close_margin_flip" in sl_aux_pp:
                            td_cm_tokens[tb_name].append(int(np.asarray(sl_aux_pp["close_margin"], dtype=np.bool_)[r_idx][tm].sum()))
                            td_cm_flips[tb_name].append(int(np.asarray(sl_aux_pp["close_margin_flip"], dtype=np.bool_)[r_idx][tm].sum()))
                        else:
                            td_cm_tokens[tb_name].append(None)
                            td_cm_flips[tb_name].append(None)

    # Corpus-wide exact token quantiles across all ranked scored tokens
    if not ranked_scored_chunks:
        raise ValueError("No ranked KL rows to emit")
    all_scored = np.concatenate(ranked_scored_chunks)
    q50, q95, q99, q999 = np.quantile(all_scored, [0.50, 0.95, 0.99, 0.999])
    token_quantiles = {
        "p50": float(q50),
        "p95": float(q95),
        "p99": float(q99),
        "p999": float(q999),
        "max": float(all_scored.max()),
    }

    public_binding = {
        "public_ids_sha256": h_pub_ids.hexdigest(),
        "public_domain_ids_sha256": h_pub_dom.hexdigest(),
        "public_valid_mask_sha256": h_pub_vm.hexdigest(),
        "public_score_mask_sha256": h_pub_sm.hexdigest(),
        "public_pos_buckets_sha256": h_pub_pb.hexdigest(),
    }
    private_binding = private_score_binding(manifest, pack_sha, bundles, slices)

    payload: dict[str, Any] = {
        "corpus_version": CORPUS_VERSION,
        "pack_sha256": pack_sha,
        "score_mask_sha256": h_sm.hexdigest(),
        "valid_mask_sha256": h_vm.hexdigest(),
        "pos_buckets_sha256": h_pb.hexdigest(),
        "public_binding": public_binding,
        "private_binding": private_binding,
        "row_ids": row_ids,
        "row_kl": row_kl,
        "row_tokens": row_tokens,
        "row_domains": row_domains,
        "row_tiers": row_tiers,
        "row_slices": row_slices,
        "pos_bucket_kl": {k: v for k, v in pb_kl.items() if v},
        "pos_bucket_cliff_1": {k: v for k, v in pb_cliff_1.items() if v},
        "pos_bucket_rows": {k: v for k, v in pb_rows.items() if v},
        "pos_bucket_tokens": {k: v for k, v in pb_tokens.items() if v},
        "row_cliff_1": row_cliff_1,
        "row_cliff_2": row_cliff_2,
        "row_tail_kl_1": row_tail_kl_1,
        "row_cvar5_kl": row_cvar5_kl,
    }
    if tuple(slices) == SLICES:
        payload["release_completeness"] = packed_release_completeness(bundles)
    coverage = procedural_coverage(packed_dir, manifest, slices)
    if coverage is not None:
        payload["procedural_coverage"] = coverage
    payload["token_quantiles"] = token_quantiles
    payload["cvar5_kl"] = compute_cvar(all_scored)
    if long_32k_4k_bins:
        payload["long_32k_4k_bins"] = long_32k_4k_bins
    if has_token_classes:
        payload["row_control_kl"] = row_control_kl
        payload["row_control_tokens"] = row_control_tokens
        payload["token_class_kl"] = {k: v for k, v in tc_kl.items() if v}
        payload["token_class_tokens"] = {k: v for k, v in tc_tokens.items() if v}
        payload["token_class_rows"] = {k: v for k, v in tc_rows.items() if v}

    n_total = len(row_ids)
    for out_k, vals in aux_lists.items():
        if len(vals) == n_total:
            payload[out_k] = vals
    if len(row_lse_grid) == n_total:
        payload["row_lse_grid"] = row_lse_grid
    if has_conf_buckets:
        payload["conf_bucket_kl"] = {k: v for k, v in cb_kl.items() if v}
        payload["conf_bucket_tokens"] = {k: v for k, v in cb_tokens.items() if v}
        payload["conf_bucket_rows"] = {k: v for k, v in cb_rows.items() if v}

    if len(row_cm_tokens) == n_total and len(row_cm_flips) == n_total:
        payload["row_close_margin_tokens"] = row_cm_tokens
        payload["row_close_margin_flips"] = row_cm_flips
    if has_margin_buckets:
        payload["margin_bucket_tokens"] = {k: v for k, v in mb_tokens.items() if v}
        payload["margin_bucket_flips"] = {k: v for k, v in mb_flips.items() if v}
        payload["margin_bucket_kl"] = {k: v for k, v in mb_kl.items() if v}
        payload["margin_bucket_rows"] = {k: v for k, v in mb_rows.items() if v}
    if tf_rows:
        payload["tool_fork_rows"] = tf_rows
        payload["tool_fork_tokens"] = tf_tokens
        payload["tool_fork_kl"] = tf_kl
        if any(x is not None for x in tf_top1_hits):
            payload["tool_fork_top1_hits"] = tf_top1_hits
        if any(x is not None for x in tf_cm_tokens):
            payload["tool_fork_close_margin_tokens"] = tf_cm_tokens
            payload["tool_fork_close_margin_flips"] = tf_cm_flips
    if any(td_rows.values()):
        payload["turn_depth_rows"] = {k: v for k, v in td_rows.items() if v}
        payload["turn_depth_tokens"] = {k: v for k, v in td_tokens.items() if v}
        payload["turn_depth_kl"] = {k: v for k, v in td_kl.items() if v}
        payload["turn_depth_cliff_1"] = {k: v for k, v in td_cliff_1.items() if v}
        if any(any(x is not None for x in v) for v in td_hf_hits.values()):
            payload["turn_depth_hard_flip_hits"] = {k: v for k, v in td_hf_hits.items() if td_rows[k]}
        if any(any(x is not None for x in v) for v in td_cm_tokens.values()):
            payload["turn_depth_close_margin_tokens"] = {k: v for k, v in td_cm_tokens.items() if td_rows[k]}
            payload["turn_depth_close_margin_flips"] = {k: v for k, v in td_cm_flips.items() if td_rows[k]}

    if clean_meta:
        payload["metadata"] = clean_meta

    _validate_diagnostic_kl(payload)
    payload["scorecard_sha256"] = _canonical_json_sha256(payload)
    return payload


def _pill_entry(mean_kl: float) -> dict[str, Any]:
    tier = "GOOD" if mean_kl <= 0.05 else ("AMBER" if mean_kl <= 0.10 else "WARNING")
    return {
        "mean_kl": float(mean_kl),
        "fidelity_pct": float(100.0 * math.exp(-mean_kl)),
        "tier": tier,
    }


def _compute_single_beta_ctx(
    payload: dict[str, Any],
    ranked_mask: np.ndarray,
    rslice: list[str],
) -> dict[str, Any] | None:
    """Within-doc long_32k context drift ratio (8K+ vs 0-4K/0-2K) and OLS doubling slope."""
    bins_map = payload.get("long_32k_4k_bins")
    rids = payload.get("row_ids")
    ranked_id_set = (
        {rids[i] for i, ok in enumerate(ranked_mask) if ok}
        if isinstance(rids, list) and len(rids) == len(ranked_mask)
        else None
    )

    ratios: list[float] = []
    slopes: list[float] = []
    mids = np.array([(i + 0.5) * 4096.0 for i in range(8)], dtype=np.float64)
    x_doub = np.log2(mids / mids[0])

    if isinstance(bins_map, dict) and bins_map:
        for rid, bins in sorted(bins_map.items()):
            if ranked_id_set is not None and rid not in ranked_id_set:
                continue
            if not isinstance(bins, list) or len(bins) < 3 or bins[0] is None:
                continue
            late = [float(v) for v in bins[2:] if v is not None]
            if not late:
                continue
            early = float(bins[0])
            if early > 1e-12:
                ratios.append(float(np.mean(late) / early - 1.0))
            valid_k = [i for i in range(min(8, len(bins))) if bins[i] is not None]
            if len(valid_k) >= 3:
                xv = x_doub[valid_k]
                yv = np.array([float(bins[i]) for i in valid_k], dtype=np.float64)
                xm = xv - xv.mean()
                denom = float((xm * xm).sum())
                if denom > 0.0:
                    slopes.append(float((xm * (yv - yv.mean())).sum() / denom))

    if not ratios and rslice:
        pb_kl = payload.get("pos_bucket_kl") or {}
        pb_rows = payload.get("pos_bucket_rows") or {}
        pb_toks = payload.get("pos_bucket_tokens") or {}
        if "8192_plus" in pb_kl and "8192_plus" in pb_rows:
            def _rm(bname: str, src: dict[str, Any]) -> dict[int, float]:
                if bname not in src or bname not in pb_rows:
                    return {}
                return {int(r): float(v) for r, v in zip(pb_rows[bname], src[bname])}

            m8 = _rm("8192_plus", pb_kl)
            m0 = _rm("0_512", pb_kl)
            m1 = _rm("512_2048", pb_kl)
            t0 = _rm("0_512", pb_toks)
            t1 = _rm("512_2048", pb_toks)
            for r in sorted(m8):
                if r >= len(ranked_mask) or not ranked_mask[r] or rslice[r] != "long_32k":
                    continue
                t_den = t0.get(r, 0.0) + t1.get(r, 0.0)
                if t_den <= 0.0:
                    continue
                early = (m0.get(r, 0.0) * t0.get(r, 0.0) + m1.get(r, 0.0) * t1.get(r, 0.0)) / t_den
                if early > 1e-12:
                    ratios.append(float(m8[r] / early - 1.0))

    if not ratios:
        return None
    return {
        "n_rows": int(len(ratios)),
        "ratio": float(np.mean(ratios)),
        "doubling_slope": float(np.mean(slopes)) if slopes else None,
    }


def summarize_score_payload(
    payload: dict[str, Any],
    *,
    n_boot: int = 5_000,
    seed: int = 20261216,
    is_procedural: bool = False,
) -> dict[str, Any]:
    """Compute single-quant QuantMark v1.0 summary scalars, breakdowns, and Benchmax Alarm.

    Quarantines `tier == "calib_trap"` rows from all ranked macros, domain means, and weighted means.
    Gracefully emits `None` for optional v1 diagnostic fields absent from legacy v0 payloads.
    """
    _validate_diagnostic_kl(payload)
    rkl_all = np.asarray(payload["row_kl"], dtype=np.float64)
    rtok_all = np.asarray(payload["row_tokens"], dtype=np.float64)
    rdom_all = list(payload["row_domains"])
    rtier_all = list(payload.get("row_tiers") or [])
    rslice_all = list(payload.get("row_slices") or [])
    n_all = len(rkl_all)

    if (rkl_all.ndim != 1 or rkl_all.shape != rtok_all.shape or not np.isfinite(rkl_all).all()
            or (rkl_all < 0).any() or not np.isfinite(rtok_all).all() or (rtok_all <= 0).any()
            or len(rdom_all) != n_all or set(rdom_all) - set(DOMAINS)
            or (rtier_all and (len(rtier_all) != n_all or (set(rtier_all) - set(ID_TO_TIER.values()))))
            or (rslice_all and len(rslice_all) != n_all)):
        raise ValueError("Invalid scored KL, row counts or labels")
    if rtier_all:
        ranked_mask = np.array([t != "calib_trap" for t in rtier_all], dtype=np.bool_)
        trap_mask = np.array([t == "calib_trap" for t in rtier_all], dtype=np.bool_)
    else:
        ranked_mask = np.ones(n_all, dtype=np.bool_)
        trap_mask = np.zeros(n_all, dtype=np.bool_)

    if not ranked_mask.any():
        raise ValueError("No ranked KL rows")
    rkl = rkl_all[ranked_mask]
    rtok = rtok_all[ranked_mask]
    rdom = [d for d, ok in zip(rdom_all, ranked_mask) if ok]
    rtier = [t for t, ok in zip(rtier_all, ranked_mask) if ok] if rtier_all else []
    rslice = [s for s, ok in zip(rslice_all, ranked_mask) if ok] if rslice_all else []

    def _wmean(vals: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
        return float((vals[mask] * weights[mask]).sum() / weights[mask].sum())

    std_mask = np.array([s != "long_32k" for s in rslice], dtype=np.bool_) if rslice else np.ones(len(rkl), dtype=np.bool_)
    long_mask = ~std_mask

    by_domain: dict[str, dict[str, Any]] = {}
    by_domain_standard: dict[str, dict[str, Any]] = {}
    by_domain_long_32k: dict[str, dict[str, Any]] = {}
    for dom in DOMAINS:
        m = np.array([d == dom for d in rdom], dtype=np.bool_)
        if not bool(m.any()):
            continue
        ms = m & std_mask
        ml = m & long_mask
        if bool(ms.any()):
            by_domain_standard[dom] = {
                "rows": int(ms.sum()),
                "scored_tokens": int(round(float(rtok[ms].sum()))),
                "mean_kl": _wmean(rkl, rtok, ms),
                "is_canary": dom in CANARY_DOMAINS,
            }
        if bool(ml.any()):
            by_domain_long_32k[dom] = {
                "rows": int(ml.sum()),
                "scored_tokens": int(round(float(rtok[ml].sum()))),
                "mean_kl": _wmean(rkl, rtok, ml),
                "is_canary": dom in CANARY_DOMAINS,
            }
        by_domain[dom] = by_domain_standard[dom] if dom in by_domain_standard else by_domain_long_32k[dom]

    core_vals = [v["mean_kl"] for k, v in by_domain.items() if k not in CANARY_DOMAINS]
    canary_vals = [v["mean_kl"] for k, v in by_domain.items() if k in CANARY_DOMAINS]
    all_vals = [v["mean_kl"] for v in by_domain.values()]

    macro_all_kl = float(np.mean(all_vals)) if all_vals else 0.0
    macro_core_kl = float(np.mean(core_vals)) if core_vals else None
    macro_canary_kl = float(np.mean(canary_vals)) if canary_vals else None
    weighted_mean_kl = float((rkl * rtok).sum() / rtok.sum()) if len(rkl) > 0 else 0.0
    fidelity_pct = float(100.0 * math.exp(-macro_all_kl))

    by_tier: dict[str, dict[str, Any]] = {}
    if rtier_all:
        for t in sorted(set(rtier_all)):
            m = np.array([x == t for x in rtier_all], dtype=np.bool_)
            by_tier[t] = {
                "rows": int(m.sum()),
                "scored_tokens": int(round(float(rtok_all[m].sum()))),
                "mean_kl": _wmean(rkl_all, rtok_all, m),
            }

    by_slice: dict[str, dict[str, Any]] = {}
    if rslice:
        for sl in sorted(set(rslice)):
            m = np.array([x == sl for x in rslice], dtype=np.bool_)
            by_slice[sl] = {
                "rows": int(m.sum()),
                "scored_tokens": int(round(float(rtok[m].sum()))),
                "mean_kl": _wmean(rkl, rtok, m),
            }

    by_pos_bucket: dict[str, dict[str, Any]] = {}
    pb_kl = payload.get("pos_bucket_kl") or {}
    pb_tok = payload.get("pos_bucket_tokens") or {}
    pb_rows = payload.get("pos_bucket_rows") or {}
    pb_c1 = payload.get("pos_bucket_cliff_1") or {}
    for bname in POS_BUCKET_NAMES:
        if bname in pb_kl and bname in pb_tok:
            v = np.asarray(pb_kl[bname], dtype=np.float64)
            w = np.asarray(pb_tok[bname], dtype=np.float64)
            c1 = np.asarray(pb_c1[bname], dtype=np.float64) if bname in pb_c1 else None
            if bname in pb_rows and bool(trap_mask.any()):
                keep = [k for k, r in enumerate(pb_rows[bname]) if 0 <= r < n_all and ranked_mask[r]]
                if not keep:
                    continue
                v = v[keep]
                w = w[keep]
                if c1 is not None:
                    c1 = c1[keep]
            entry_pb: dict[str, Any] = {
                "rows": int(len(v)),
                "scored_tokens": int(round(float(w.sum()))),
                "mean_kl": float((v * w).sum() / w.sum()),
            }
            if c1 is not None and len(c1) == len(w):
                entry_pb["cliff_rate_1"] = float((c1 * w).sum() / w.sum())
            by_pos_bucket[bname] = entry_pb

    # Worst-domain floor & use-case pills
    worst_domain_floor: dict[str, Any] | None = None
    if by_domain:
        w_dom = max(by_domain.items(), key=lambda kv: kv[1]["mean_kl"])
        w_kl = float(w_dom[1]["mean_kl"])
        worst_domain_floor = {
            "domain": w_dom[0],
            "mean_kl": w_kl,
            "fidelity_pct": float(100.0 * math.exp(-w_kl)),
            "spread_vs_macro": float(w_kl - macro_all_kl),
            "floor_spread_nats": w_kl - macro_all_kl,
            "floor_ratio": w_kl / macro_all_kl if macro_all_kl > 0 else None,
        }

    use_case_pills: dict[str, dict[str, Any] | None] = {}
    use_case_pills["CODE"] = _pill_entry(by_domain["code"]["mean_kl"]) if "code" in by_domain else None
    agent_vals = [by_domain[d]["mean_kl"] for d in ("agentic", "realmark_sessions") if d in by_domain]
    use_case_pills["AGENT"] = _pill_entry(max(agent_vals)) if agent_vals else None
    use_case_pills["REASON"] = _pill_entry(by_domain["reasoning"]["mean_kl"]) if "reasoning" in by_domain else None
    long_vals: list[float] = []
    if "long_32k" in by_slice:
        long_vals.append(float(by_slice["long_32k"]["mean_kl"]))
    if "8192_plus" in by_pos_bucket:
        long_vals.append(float(by_pos_bucket["8192_plus"]["mean_kl"]))
    use_case_pills["LONG"] = _pill_entry(max(long_vals)) if long_vals else None
    ood_vals = [by_domain[d]["mean_kl"] for d in ("multilingual", *CANARY_DOMAINS) if d in by_domain]
    use_case_pills["OOD_ML"] = _pill_entry(max(ood_vals)) if ood_vals else None

    # Helper for optional ranked weighted mean
    def _opt_ranked_wmean(key: str) -> float | None:
        raw = payload.get(key)
        if not isinstance(raw, list) or len(raw) != n_all:
            return None
        vals = np.asarray(raw, dtype=np.float64)[ranked_mask]
        if vals.size == 0 or not bool(np.all(np.isfinite(vals))):
            return None
        return float((vals * rtok).sum() / rtok.sum())

    cliff_rate_1 = _opt_ranked_wmean("row_cliff_1")
    cliff_rate_2 = _opt_ranked_wmean("row_cliff_2")
    tail_kl_1 = _opt_ranked_wmean("row_tail_kl_1")
    cvar5_kl = payload.get("cvar5_kl")
    expected_clean_run = (float(1.0 / cliff_rate_1) if (cliff_rate_1 is not None and cliff_rate_1 > 0.0) else None)
    expected_clean_run_2 = (float(1.0 / cliff_rate_2) if (cliff_rate_2 is not None and cliff_rate_2 > 0.0) else None)

    # Token classes & control_kl
    by_token_class: dict[str, dict[str, Any]] = {}
    tc_kl = payload.get("token_class_kl") or {}
    tc_tok = payload.get("token_class_tokens") or {}
    tc_rows = payload.get("token_class_rows") or {}
    for cname in TOKEN_CLASS_NAMES:
        if cname in tc_kl and cname in tc_tok:
            v = np.asarray(tc_kl[cname], dtype=np.float64)
            w = np.asarray(tc_tok[cname], dtype=np.float64)
            if cname in tc_rows and bool(trap_mask.any()):
                keep = [k for k, r in enumerate(tc_rows[cname]) if 0 <= r < n_all and ranked_mask[r]]
                if not keep:
                    continue
                v, w = v[keep], w[keep]
            if w.sum() > 0:
                by_token_class[cname] = {
                    "rows": int(len(v)),
                    "scored_tokens": int(round(float(w.sum()))),
                    "mean_kl": float((v * w).sum() / w.sum()),
                }

    control_kl: float | None = None
    if "control_protocol" in by_token_class:
        control_kl = by_token_class["control_protocol"]["mean_kl"]
    elif isinstance(payload.get("row_control_kl"), list) and isinstance(payload.get("row_control_tokens"), list):
        rck = payload["row_control_kl"]
        rct = payload["row_control_tokens"]
        if len(rck) == n_all and len(rct) == n_all:
            pairs = [
                (float(rck[i]), float(rct[i]))
                for i in range(n_all)
                if ranked_mask[i] and rck[i] is not None and float(rct[i]) > 0.0
            ]
            if pairs:
                wt_c = sum(w for _, w in pairs)
                control_kl = float(sum(v * w for v, w in pairs) / wt_c)

    # Optional logit aux scalars
    top1_match_rate = _opt_ranked_wmean("row_top1_match")
    flip_regret = _opt_ranked_wmean("row_flip_regret")
    hard_flip_05 = _opt_ranked_wmean("row_hard_flip_05")
    reverse_kl = _opt_ranked_wmean("row_reverse_kl")
    entropy_delta = _opt_ranked_wmean("row_entropy_delta")
    teacher_entropy = _opt_ranked_wmean("row_teacher_entropy")

    # Confidence buckets (accepts "branch" or Track-1 alias "open")
    cb_kl_p = payload.get("conf_bucket_kl") or {}
    cb_tok_p = payload.get("conf_bucket_tokens") or {}
    cb_rows_p = payload.get("conf_bucket_rows") or {}

    def _conf_mean(keys: tuple[str, ...]) -> float | None:
        for k in keys:
            if k in cb_kl_p and k in cb_tok_p:
                v = np.asarray(cb_kl_p[k], dtype=np.float64)
                w = np.asarray(cb_tok_p[k], dtype=np.float64)
                if k in cb_rows_p and bool(trap_mask.any()):
                    keep = [i for i, r in enumerate(cb_rows_p[k]) if 0 <= r < n_all and ranked_mask[r]]
                    if not keep:
                        continue
                    v, w = v[keep], w[keep]
                if w.sum() > 0:
                    return float((v * w).sum() / w.sum())
        return None

    locked_kl = _conf_mean(("locked",))
    constrained_kl = _conf_mean(("constrained",))
    branch_kl = _conf_mean(("branch", "open"))

    # Dimensionless NKL (domain-macro of mean_kl_d / mean_H_d when per-row H available)
    nkl: float | None = None
    raw_hp = payload.get("row_teacher_entropy")
    if isinstance(raw_hp, list) and len(raw_hp) == n_all:
        hp_r = np.asarray(raw_hp, dtype=np.float64)[ranked_mask]
        dom_nkls: list[float] = []
        for dom in by_domain:
            m = np.array([d == dom for d in rdom], dtype=np.bool_)
            ms = m & std_mask
            use_m = ms if bool(ms.any()) else m
            h_d = _wmean(hp_r, rtok, use_m)
            if h_d > 1e-12:
                dom_nkls.append(by_domain[dom]["mean_kl"] / h_d)
        if dom_nkls:
            nkl = float(np.mean(dom_nkls))
        elif teacher_entropy is not None and teacher_entropy > 1e-12:
            nkl = float(weighted_mean_kl / teacher_entropy)

    # Optimal-temperature decomposition beta* / kl_scale / kl_irrev
    beta: dict[str, Any] = {}
    beta_star: float | None = None
    kl_irrev: float | None = None
    kl_scale: float | None = None
    mean_ep_q = _opt_ranked_wmean("row_ep_q")
    raw_lse = payload.get("row_lse_grid")
    if (
        teacher_entropy is not None
        and mean_ep_q is not None
        and isinstance(raw_lse, list)
        and len(raw_lse) == n_all
    ):
        lse_r = np.asarray(raw_lse, dtype=np.float64)[ranked_mask]
        if lse_r.ndim == 2 and lse_r.shape[0] == len(rtok) and rtok.sum() > 0:
            mean_lse = (lse_r * rtok[:, None]).sum(axis=0) / rtok.sum()
            beta = _beta_estimate(weighted_mean_kl, teacher_entropy, mean_ep_q, mean_lse)
            beta_star, kl_irrev, kl_scale = beta["beta_star"], beta["kl_irrev"], beta["kl_scale"]

    beta_ctx = _compute_single_beta_ctx(payload, ranked_mask, rslice_all)

    # Calibration trap diagnostics
    calib_trap_kl: float | None = None
    calib_trap_ratio: float | None = None
    if bool(trap_mask.any()):
        calib_trap_kl = _wmean(rkl_all, rtok_all, trap_mask)
        if calib_trap_kl > 1e-12 and macro_canary_kl is not None and macro_canary_kl > 0.0:
            calib_trap_ratio = float(macro_canary_kl / calib_trap_kl)

    # Gap 4: Close-margin flip rate, margin buckets, tool_fork slice, and by_turn_depth
    close_margin_tokens: int | None = None
    close_margin_flip_rate: float | None = None
    raw_cmt = payload.get("row_close_margin_tokens")
    raw_cmf = payload.get("row_close_margin_flips")
    if isinstance(raw_cmt, list) and isinstance(raw_cmf, list) and len(raw_cmt) == n_all and len(raw_cmf) == n_all:
        cmt_r = np.asarray(raw_cmt, dtype=np.int64)[ranked_mask]
        cmf_r = np.asarray(raw_cmf, dtype=np.int64)[ranked_mask]
        tot_cm = int(cmt_r.sum())
        close_margin_tokens = tot_cm
        if tot_cm > 0:
            close_margin_flip_rate = float(int(cmf_r.sum()) / tot_cm)

    by_margin_bucket: dict[str, dict[str, Any]] | None = None
    mb_tok_p = payload.get("margin_bucket_tokens") or {}
    mb_flp_p = payload.get("margin_bucket_flips") or {}
    mb_kl_p = payload.get("margin_bucket_kl") or {}
    mb_rows_p = payload.get("margin_bucket_rows") or {}
    if mb_tok_p:
        tmp_mb: dict[str, dict[str, Any]] = {}
        for bname in MARGIN_BUCKET_NAMES:
            if bname not in mb_tok_p or bname not in mb_flp_p or bname not in mb_kl_p:
                continue
            w = np.asarray(mb_tok_p[bname], dtype=np.float64)
            f = np.asarray(mb_flp_p[bname], dtype=np.float64)
            v = np.asarray(mb_kl_p[bname], dtype=np.float64)
            if bname in mb_rows_p and bool(trap_mask.any()):
                keep = [i for i, r in enumerate(mb_rows_p[bname]) if 0 <= r < n_all and ranked_mask[r]]
                if not keep:
                    continue
                w, f, v = w[keep], f[keep], v[keep]
            wt = float(w.sum())
            if wt > 0.0:
                tmp_mb[bname] = {
                    "tokens": int(round(wt)),
                    "flip_rate": float(f.sum() / wt),
                    "mean_kl": float((v * w).sum() / wt),
                }
        if tmp_mb:
            by_margin_bucket = tmp_mb

    tool_fork: dict[str, Any] | None = None
    tf_rows_p = payload.get("tool_fork_rows")
    tf_tok_p = payload.get("tool_fork_tokens")
    tf_kl_p = payload.get("tool_fork_kl")
    if isinstance(tf_rows_p, list) and isinstance(tf_tok_p, list) and isinstance(tf_kl_p, list) and tf_rows_p:
        keep = [i for i, r in enumerate(tf_rows_p) if 0 <= r < n_all and ranked_mask[r]]
        if keep:
            w = np.asarray([tf_tok_p[i] for i in keep], dtype=np.float64)
            v = np.asarray([tf_kl_p[i] for i in keep], dtype=np.float64)
            wt = float(w.sum())
            if wt > 0.0:
                tf_entry: dict[str, Any] = {
                    "rows": int(len(keep)),
                    "tokens": int(round(wt)),
                    "mean_kl": float((v * w).sum() / wt),
                    "top1_match_rate": None,
                    "close_margin_tokens": None,
                    "close_margin_flip_rate": None,
                }
                tf_t1_p = payload.get("tool_fork_top1_hits")
                if isinstance(tf_t1_p, list) and len(tf_t1_p) == len(tf_rows_p):
                    t1_pairs = [(tf_t1_p[i], tf_tok_p[i]) for i in keep if tf_t1_p[i] is not None]
                    if t1_pairs:
                        t1_den = sum(int(t) for _, t in t1_pairs)
                        if t1_den > 0:
                            tf_entry["top1_match_rate"] = float(sum(int(h) for h, _ in t1_pairs) / t1_den)
                tf_cmt_p = payload.get("tool_fork_close_margin_tokens")
                tf_cmf_p = payload.get("tool_fork_close_margin_flips")
                if (
                    isinstance(tf_cmt_p, list)
                    and isinstance(tf_cmf_p, list)
                    and len(tf_cmt_p) == len(tf_rows_p)
                    and len(tf_cmf_p) == len(tf_rows_p)
                ):
                    cm_pairs = [
                        (int(tf_cmt_p[i]), int(tf_cmf_p[i]))
                        for i in keep
                        if tf_cmt_p[i] is not None and tf_cmf_p[i] is not None
                    ]
                    if cm_pairs:
                        tot_tf_cm = sum(t for t, _ in cm_pairs)
                        tf_entry["close_margin_tokens"] = int(tot_tf_cm)
                        if tot_tf_cm > 0:
                            tf_entry["close_margin_flip_rate"] = float(sum(f for _, f in cm_pairs) / tot_tf_cm)
                tool_fork = tf_entry

    by_turn_depth: dict[str, dict[str, Any]] | None = None
    td_rows_p = payload.get("turn_depth_rows") or {}
    td_tok_p = payload.get("turn_depth_tokens") or {}
    td_kl_p = payload.get("turn_depth_kl") or {}
    td_c1_p = payload.get("turn_depth_cliff_1") or {}
    td_hf_p = payload.get("turn_depth_hard_flip_hits") or {}
    td_cmt_p = payload.get("turn_depth_close_margin_tokens") or {}
    td_cmf_p = payload.get("turn_depth_close_margin_flips") or {}
    if td_rows_p:
        tmp_td: dict[str, dict[str, Any]] = {}
        for tb_name in TURN_DEPTH_BUCKET_NAMES:
            if tb_name not in td_rows_p or tb_name not in td_tok_p or tb_name not in td_kl_p:
                continue
            rlist = td_rows_p[tb_name]
            keep = [i for i, r in enumerate(rlist) if 0 <= r < n_all and ranked_mask[r]]
            if not keep:
                continue
            w = np.asarray([td_tok_p[tb_name][i] for i in keep], dtype=np.float64)
            v = np.asarray([td_kl_p[tb_name][i] for i in keep], dtype=np.float64)
            wt = float(w.sum())
            if wt <= 0.0:
                continue
            entry_td: dict[str, Any] = {
                "rows": int(len(keep)),
                "scored_tokens": int(round(wt)),
                "mean_kl": float((v * w).sum() / wt),
            }
            if tb_name in td_c1_p and len(td_c1_p[tb_name]) == len(rlist):
                c1v = np.asarray([td_c1_p[tb_name][i] for i in keep], dtype=np.float64)
                entry_td["cliff_rate_1"] = float((c1v * w).sum() / wt)
            if tb_name in td_hf_p and len(td_hf_p[tb_name]) == len(rlist):
                hf_pairs = [(td_hf_p[tb_name][i], td_tok_p[tb_name][i]) for i in keep if td_hf_p[tb_name][i] is not None]
                if hf_pairs:
                    hf_den = sum(int(t) for _, t in hf_pairs)
                    if hf_den > 0:
                        entry_td["hard_flip_05"] = float(sum(int(h) for h, _ in hf_pairs) / hf_den)
            if (
                tb_name in td_cmt_p
                and tb_name in td_cmf_p
                and len(td_cmt_p[tb_name]) == len(rlist)
                and len(td_cmf_p[tb_name]) == len(rlist)
            ):
                cm_pairs = [
                    (int(td_cmt_p[tb_name][i]), int(td_cmf_p[tb_name][i]))
                    for i in keep
                    if td_cmt_p[tb_name][i] is not None and td_cmf_p[tb_name][i] is not None
                ]
                if cm_pairs:
                    tot_tcm = sum(t for t, _ in cm_pairs)
                    entry_td["close_margin_tokens"] = int(tot_tcm)
                    entry_td["close_margin_flip_rate"] = (
                        float(sum(f for _, f in cm_pairs) / tot_tcm) if tot_tcm > 0 else None
                    )
            tmp_td[tb_name] = entry_td
        if tmp_td:
            by_turn_depth = tmp_td

    benchmax = analyze_single_quant_benchmax(
        row_kl=rkl_all,
        row_domains=rdom_all,
        row_tiers=rtier_all or None,
        row_tokens=rtok_all,
        row_slices=rslice_all or None,
        n_boot=n_boot,
        seed=seed,
    )

    out: dict[str, Any] = {
        "rows": int(len(rkl)),
        "scored_tokens": int(round(float(rtok.sum()))),
        "weighted_mean_kl": weighted_mean_kl,
        "macro_all_kl": macro_all_kl,
        "macro_core_kl": macro_core_kl,
        "macro_canary_kl": macro_canary_kl,
        "fidelity_pct": fidelity_pct,
        "worst_domain_floor": worst_domain_floor,
        "floor_spread_nats": worst_domain_floor["floor_spread_nats"],
        "floor_ratio": worst_domain_floor["floor_ratio"],
        "use_case_pills": use_case_pills,
        "token_quantiles": payload.get("token_quantiles"),
        "cliff_rate_1": cliff_rate_1,
        "cliff_rate_2": cliff_rate_2,
        "tail_kl_1": tail_kl_1,
        "cvar5_kl": cvar5_kl,
        "expected_clean_run": expected_clean_run,
        "expected_clean_run_zero_events": cliff_rate_1 == 0.,
        "expected_clean_run_2_zero_events": cliff_rate_2 == 0.,
        "expected_clean_run_2": expected_clean_run_2,
        "control_kl": control_kl,
        "beta_ctx": beta_ctx,
        "top1_match_rate": top1_match_rate,
        "flip_regret": flip_regret,
        "hard_flip_05": hard_flip_05,
        "close_margin_tokens": close_margin_tokens,
        "close_margin_flip_rate": close_margin_flip_rate,
        "by_margin_bucket": by_margin_bucket,
        "tool_fork": tool_fork,
        "by_turn_depth": by_turn_depth,
        "locked_kl": locked_kl,
        "constrained_kl": constrained_kl,
        "branch_kl": branch_kl,
        "reverse_kl": reverse_kl,
        "entropy_delta": entropy_delta,
        "beta_star": beta_star,
        "beta_method": beta.get("beta_method"),
        "kl_irrev_bounds": beta.get("kl_irrev_bounds"),
        "kl_irrev_error_bound": beta.get("kl_irrev_error_bound"),
        "kl_scale": kl_scale,
        "kl_irrev": kl_irrev,
        "teacher_entropy": teacher_entropy,
        "nkl": nkl,
        "calib_trap_kl": calib_trap_kl,
        "calib_trap_ratio": calib_trap_ratio,
        "by_domain": by_domain,
        "by_domain_standard": by_domain_standard,
        "by_domain_long_32k": by_domain_long_32k,
        "by_tier": by_tier,
        "by_slice": by_slice,
        "by_pos_bucket": by_pos_bucket,
        "by_token_class": by_token_class,
        "benchmax_alarm": benchmax,
    }

    if "release_completeness" in payload:
        out["release_completeness"] = payload["release_completeness"]
        out["suite_complete"] = out["release_completeness"]["complete"]
    if is_procedural:
        out["procedural_coverage"] = payload.get("procedural_coverage")
        out["macro_procedural_scope"] = "standard_only"
        by_category: dict[str, dict[str, Any]] = {}
        for dom, info in by_domain_standard.items():
            cat = DOMAIN_TO_PROCEDURAL_CATEGORY.get(dom)
            if cat in PROCEDURAL_CATEGORIES:
                by_category[cat] = dict(info, domain=dom)
        out["by_category"] = by_category
        cat_vals = [v["mean_kl"] for v in by_category.values()]
        out["macro_procedural_kl"] = float(np.mean(cat_vals)) if cat_vals else None
        out["macro_procedural_standard_kl"] = out["macro_procedural_kl"]

    return out


CATASTROPHIC_KL_THRESHOLD = 2.0
CATASTROPHIC_TOP1_THRESHOLD = 0.10


def _extract_top1_match_rate(full_summary: dict[str, Any], clean_meta: dict[str, Any]) -> float | None:
    t1 = full_summary.get("top1_match_rate")
    if isinstance(t1, (int, float)) and np.isfinite(float(t1)):
        return float(t1)
    meta_t1 = clean_meta.get("top1_match_rate")
    if isinstance(meta_t1, (int, float)) and np.isfinite(float(meta_t1)):
        return float(meta_t1)
    if isinstance(meta_t1, dict):
        for key in ("full_release", "full_standard", "fast_core"):
            v = meta_t1.get(key)
            if isinstance(v, (int, float)) and np.isfinite(float(v)):
                return float(v)
    return None


def emit_single_pass_scores(
    *,
    packed_dir: Path,
    full_standard_kl: np.ndarray,
    long_32k_kl: np.ndarray,
    out_dir: Path,
    metadata: dict[str, Any] | None = None,
    strict_meta: bool = False,
    control_token_ids: set[int] | list[int] | None = None,
    vocab_token_classes: np.ndarray | None = None,
    full_standard_aux_per_pos: dict[str, np.ndarray] | None = None,
    long_32k_aux_per_pos: dict[str, np.ndarray] | None = None,
    full_standard_row_aux: dict[str, np.ndarray] | None = None,
    long_32k_row_aux: dict[str, np.ndarray] | None = None,
    proc_packed_dir: Path | None = None,
    proc_fast_kl: np.ndarray | None = None,
    proc_long_kl: np.ndarray | None = None,
    proc_fast_row_aux: dict[str, np.ndarray] | None = None,
    proc_long_row_aux: dict[str, np.ndarray] | None = None,
    n_boot: int = 5_000,
    seed: int = 20261216,
    allow_catastrophic_kl: bool = False,
) -> dict[str, Any]:
    """Emit bound `full_release.json`, `fast_core.json`, optional `procedural.json`, and `summary.json`."""
    clean_meta, meta_errs = validate_run_metadata(metadata or {}, strict=strict_meta)
    if meta_errs:
        raise ValueError("Invalid run metadata: " + "; ".join(meta_errs))

    fast_sm = np.load(packed_dir / "fast_core_score_mask.npy")
    ext_sm = np.load(packed_dir / "full_extension_score_mask.npy")
    n_fast = int(fast_sm.shape[0])
    n_ext = int(ext_sm.shape[0])

    fs_kl = np.asarray(full_standard_kl, dtype=np.float64)
    if fs_kl.shape[0] != n_fast + n_ext:
        raise ValueError(
            f"full_standard_kl rows {fs_kl.shape[0]} != fast_core ({n_fast}) + full_extension ({n_ext})"
        )

    fast_kl = fs_kl[:n_fast]
    ext_kl = fs_kl[n_fast : n_fast + n_ext]

    full_aux: dict[str, dict[str, np.ndarray]] | None = None
    fast_aux: dict[str, dict[str, np.ndarray]] | None = None
    if full_standard_aux_per_pos or long_32k_aux_per_pos:
        full_aux = {}
        fast_aux = {}
        if full_standard_aux_per_pos:
            fc_a: dict[str, np.ndarray] = {}
            ex_a: dict[str, np.ndarray] = {}
            for k, arr in full_standard_aux_per_pos.items():
                a = np.asarray(arr)
                if not a.ndim or len(a) != len(fs_kl):
                    raise ValueError(f"Wrong auxiliary row count for {k}")
                fc_a[k] = a[:n_fast]
                ex_a[k] = a[n_fast : n_fast + n_ext]
            full_aux["fast_core"] = fc_a
            full_aux["full_extension"] = ex_a
            fast_aux["fast_core"] = fc_a
        if long_32k_aux_per_pos:
            full_aux["long_32k"] = {k: np.asarray(v) for k, v in long_32k_aux_per_pos.items()}

    full_row_aux: dict[str, dict[str, np.ndarray]] | None = None
    fast_row_aux: dict[str, dict[str, np.ndarray]] | None = None
    if full_standard_row_aux or long_32k_row_aux:
        full_row_aux = {}
        fast_row_aux = {}
        if full_standard_row_aux:
            fc_r: dict[str, np.ndarray] = {}
            ex_r: dict[str, np.ndarray] = {}
            for k, arr in full_standard_row_aux.items():
                a = np.asarray(arr)
                if not a.ndim or len(a) != len(fs_kl):
                    raise ValueError(f"Wrong auxiliary row count for {k}")
                fc_r[k] = a[:n_fast]
                ex_r[k] = a[n_fast : n_fast + n_ext]
            full_row_aux["fast_core"] = fc_r
            full_row_aux["full_extension"] = ex_r
            fast_row_aux["fast_core"] = fc_r
        if long_32k_row_aux:
            full_row_aux["long_32k"] = {k: np.asarray(v) for k, v in long_32k_row_aux.items()}

    full_payload = build_bound_score_payload(
        packed_dir,
        {
            "fast_core": fast_kl,
            "full_extension": ext_kl,
            "long_32k": np.asarray(long_32k_kl, dtype=np.float64),
        },
        slices=("fast_core", "full_extension", "long_32k"),
        metadata=clean_meta,
        strict_meta=strict_meta,
        control_token_ids=control_token_ids,
        vocab_token_classes=vocab_token_classes,
        slice_aux_per_pos=full_aux,
        slice_row_aux=full_row_aux,
    )
    # Fail-closed self-check against compare_kl cryptographic binding on BOTH full_release AND fast_core.
    binding = verify_inputs_against_packed_dir(full_payload, packed_dir, label="full_release", slices=SLICES)

    fast_payload = build_bound_score_payload(
        packed_dir,
        {"fast_core": fast_kl},
        slices=("fast_core",),
        metadata=clean_meta,
        strict_meta=strict_meta,
        control_token_ids=control_token_ids,
        vocab_token_classes=vocab_token_classes,
        slice_aux_per_pos=fast_aux,
        slice_row_aux=fast_row_aux,
    )
    fast_binding = verify_inputs_against_packed_dir(
        fast_payload, packed_dir, label="fast_core", slices=("fast_core",)
    )

    full_summary = summarize_score_payload(full_payload, n_boot=n_boot, seed=seed)
    fast_summary = summarize_score_payload(fast_payload, n_boot=n_boot, seed=seed)

    # Fail-closed catastrophic-KL / random-noise quarantine guard (prevents emitting benchmax=OK on broken dequantizers)
    if not allow_catastrophic_kl:
        macro_kl = full_summary.get("macro_all_kl")
        top1_rate = _extract_top1_match_rate(full_summary, clean_meta)
        q_reasons: list[str] = []
        if macro_kl is None or not np.isfinite(float(macro_kl)) or float(macro_kl) > CATASTROPHIC_KL_THRESHOLD:
            q_reasons.append(f"macro_all_kl={macro_kl} > {CATASTROPHIC_KL_THRESHOLD}")
        if top1_rate is not None and float(top1_rate) < CATASTROPHIC_TOP1_THRESHOLD:
            q_reasons.append(f"top1_match_rate={top1_rate:.4f} < {CATASTROPHIC_TOP1_THRESHOLD}")
        if q_reasons:
            out_dir.mkdir(parents=True, exist_ok=True)
            _write_json(
                out_dir / "QUARANTINED_CATASTROPHIC_KL.json",
                {
                    "status": "QUARANTINED",
                    "arm": clean_meta.get("arm"),
                    "reasons": q_reasons,
                    "macro_all_kl": macro_kl,
                    "fidelity_pct": full_summary.get("fidelity_pct"),
                    "top1_match_rate": top1_rate,
                },
            )
            raise ValueError(
                "QUARANTINED (fail-closed): refusing to emit scores/summary.json for catastrophic result ("
                + "; ".join(q_reasons)
                + "). Possible evaluator/dequantizer bug; pass --allow-catastrophic-kl to override."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    full_path = out_dir / "full_release.json"
    fast_path = out_dir / "fast_core.json"
    _write_json(full_path, full_payload)
    _write_json(fast_path, fast_payload)

    summary: dict[str, Any] = {
        "packed_dir": packed_dir.name,
        "packed_dir_binding": binding,
        "fast_core_binding": fast_binding,
        "metadata": clean_meta,
        "full_release": full_summary,
        "fast_core": fast_summary,
    }

    if proc_packed_dir is not None and proc_fast_kl is not None:
        proc_slices_map: dict[str, np.ndarray] = {"fast_core": np.asarray(proc_fast_kl, dtype=np.float64)}
        proc_slice_names: list[str] = ["fast_core"]
        proc_row_aux: dict[str, dict[str, np.ndarray]] | None = None
        if proc_fast_row_aux:
            proc_row_aux = {"fast_core": {k: np.asarray(v) for k, v in proc_fast_row_aux.items()}}
        if proc_long_kl is not None:
            proc_slices_map["long_32k"] = np.asarray(proc_long_kl, dtype=np.float64)
            proc_slice_names.append("long_32k")
            if proc_long_row_aux:
                proc_row_aux = proc_row_aux or {}
                proc_row_aux["long_32k"] = {k: np.asarray(v) for k, v in proc_long_row_aux.items()}
        proc_payload = build_bound_score_payload(
            proc_packed_dir,
            proc_slices_map,
            slices=tuple(proc_slice_names),
            metadata=clean_meta,
            strict_meta=strict_meta,
            control_token_ids=control_token_ids,
            vocab_token_classes=vocab_token_classes,
            slice_row_aux=proc_row_aux,
        )
        proc_binding = verify_inputs_against_packed_dir(
            proc_payload, proc_packed_dir, label="procedural", slices=tuple(proc_slice_names)
        )
        proc_path = out_dir / "procedural.json"
        _write_json(proc_path, proc_payload)
        summary["procedural_binding"] = proc_binding
        summary["procedural"] = summarize_score_payload(
            proc_payload, n_boot=n_boot, seed=seed, is_procedural=True
        )

    summary_path = out_dir / "summary.json"
    _write_json(summary_path, summary)
    return summary


def _load_optional_aux_npz(explicit_path: Path | None, kl_path: Path | None) -> dict[str, np.ndarray] | None:
    cand = explicit_path
    if cand is None and kl_path is not None and kl_path.name.endswith("_kl.npy"):
        sibling = kl_path.with_name(kl_path.name[: -len("_kl.npy")] + "_aux.npz")
        if sibling.exists():
            cand = sibling
    if cand is None:
        return None
    with np.load(cand, allow_pickle=False) as z:
        if "aux_binding_sha256" not in z.files:
            raise ValueError(f"Unbound auxiliary companion: {cand.name}")
        return {k: np.asarray(z[k]) for k in z.files}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packed-dir", type=Path, required=True, help="Packed Layer 1 model directory")
    ap.add_argument("--full-standard-kl", type=Path, required=True, help="Path to full_standard_kl.npy [420, 2047]")
    ap.add_argument("--long-32k-kl", type=Path, required=True, help="Path to long_32k_kl.npy [24, 32767]")
    ap.add_argument("--full-standard-aux", type=Path, default=None, help="Optional full_standard_aux.npz (auto-detected if sibling exists)")
    ap.add_argument("--long-32k-aux", type=Path, default=None, help="Optional long_32k_aux.npz (auto-detected if sibling exists)")
    ap.add_argument("--meta", type=Path, default=None, help="Optional run_meta.json with timings and hardware metadata")
    ap.add_argument("--strict-meta", action="store_true", help="Enforce strict QuantMark v1.0 run metadata validation")
    ap.add_argument("--proc-packed-dir", type=Path, default=None, help="Optional packed Layer 2 procedural directory")
    ap.add_argument("--proc-fast-kl", type=Path, default=None, help="Optional proc_fast_kl.npy [N, 2047]")
    ap.add_argument("--proc-long-kl", type=Path, default=None, help="Optional proc_long_kl.npy [M, 32767]")
    ap.add_argument("--proc-fast-aux", type=Path, default=None, help="Optional proc_fast_aux.npz (auto-detected if sibling exists)")
    ap.add_argument("--proc-long-aux", type=Path, default=None, help="Optional proc_long_aux.npz (auto-detected if sibling exists)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for score JSONs and summary.json")
    ap.add_argument("--bootstrap", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument(
        "--allow-catastrophic-kl",
        action="store_true",
        help="Override fail-closed quarantine guard (macro_all_kl > 2.0 or top1 < 0.10)",
    )
    args = ap.parse_args(argv)

    meta = json.loads(args.meta.read_text(encoding="utf-8")) if args.meta and args.meta.exists() else {}
    summary = emit_single_pass_scores(
        packed_dir=args.packed_dir,
        full_standard_kl=np.load(args.full_standard_kl),
        long_32k_kl=np.load(args.long_32k_kl),
        full_standard_row_aux=_load_optional_aux_npz(args.full_standard_aux, args.full_standard_kl),
        long_32k_row_aux=_load_optional_aux_npz(args.long_32k_aux, args.long_32k_kl),
        out_dir=args.out_dir,
        metadata=meta,
        strict_meta=args.strict_meta,
        proc_packed_dir=args.proc_packed_dir,
        proc_fast_kl=np.load(args.proc_fast_kl) if args.proc_fast_kl else None,
        proc_long_kl=np.load(args.proc_long_kl) if args.proc_long_kl else None,
        proc_fast_row_aux=_load_optional_aux_npz(args.proc_fast_aux, args.proc_fast_kl),
        proc_long_row_aux=_load_optional_aux_npz(args.proc_long_aux, args.proc_long_kl),
        n_boot=args.bootstrap,
        seed=args.seed,
        allow_catastrophic_kl=args.allow_catastrophic_kl,
    )
    fr = summary["full_release"]
    fc = summary["fast_core"]
    bm = fr["benchmax_alarm"]
    print(
        f"EMITTED SCORES -> {args.out_dir}\n"
        f"  {fr['release_completeness']['status']} : macro_all={fr['macro_all_kl']:.5f} (core={fr['macro_core_kl']}, canary={fr['macro_canary_kl']}), "
        f"fidelity={fr['fidelity_pct']:.2f}%, scored={fr['scored_tokens']:,}\n"
        f"  fast_core    : macro_all={fc['macro_all_kl']:.5f} (core={fc['macro_core_kl']}, canary={fc['macro_canary_kl']}), "
        f"fidelity={fc['fidelity_pct']:.2f}%, scored={fc['scored_tokens']:,}\n"
        f"  benchmax     : [{bm['status']}] {bm.get('reason', '')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
