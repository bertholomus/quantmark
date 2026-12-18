#!/usr/bin/env python3
"""Deterministic paired A/B statistical comparator for QuantMark (Kindling KL Eval Corpus v1).

Proves or disproves any calibration, quantization, or post-quantization tuning hypothesis in one command:
  - Row-by-row paired delta-KL (candidate minus baseline) using a token-weighted ratio-of-means
    estimator matching `pack_corpus.py:macro_kl_summary` identically on unequal scored lengths.
  - Deterministic slice-stratified 95% paired row-bootstrap confidence intervals across EVERY domain,
    core/canary macro, geometric-mean ratio, tier (public + private_vault; calib_trap quarantined),
    slice (fast_core, full_extension, long_32k), and position bucket (0_512, 512_2048, 2048_8192,
    8192_plus).
  - Holm-Bonferroni FWER-controlled zero-sum regression gating across domain and position-bucket
    families so false positives stay bounded without hiding genuine regressions.
  - Slice-Stratified Inverse-Variance Weighted (IVW) Log-Ratio + Max-Stratum Holm Benchmax Alarm
    (scale-invariant, exact antisymmetry, default release-gating).
  - Emits a deterministic PASS / REJECT / INCONCLUSIVE JSON receipt and terminal report.

Usage:
  python3 quant/kl_eval/compare_kl.py --baseline base.json --candidate cand.json \\
      --out compare_receipt.json [--bootstrap 10000] [--seed 20261216] \\
      [--packed-dir corpus_v1/packed/qwen4-35b-a3b --require-full-release]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from quant.kl_eval.logit_metrics import compute_beta_ctx, compute_cvar, solve_optimal_beta
    from quant.kl_eval.schema import (
        check_sha40,
        BETA_GRID,
        BETA_GRID_NON_UNIT,
        CANARY_DOMAINS,
        CORPUS_VERSION,
        DOMAINS,
        ID_TO_DOMAIN,
        ID_TO_TIER,
        POS_BUCKET_NAMES,
        SLICES,
    )
else:
    from .logit_metrics import compute_beta_ctx, compute_cvar, solve_optimal_beta
    from .schema import (
        check_sha40,
        BETA_GRID,
        BETA_GRID_NON_UNIT,
        CANARY_DOMAINS,
        CORPUS_VERSION,
        DOMAINS,
        ID_TO_DOMAIN,
        ID_TO_TIER,
        POS_BUCKET_NAMES,
        SLICES,
    )

from quant.kl_eval.pack_corpus import (packed_release_completeness, private_score_binding,
                                        release_completeness, verify_packed_files)

_ZERO_BASE_EPS = 1e-12
_LOG_RATIO_EPS = 1e-8
_VAR_FLOOR = 1e-12
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(obj: dict[str, Any], *, exclude_keys: tuple[str, ...] = ("scorecard_sha256",)) -> str:
    filtered = {k: v for k, v in obj.items() if k not in exclude_keys}
    raw = json.dumps(filtered, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _safe_rel_pct(diff: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Compute 100 * diff / base without divide-by-zero RuntimeWarnings."""
    out = np.zeros_like(diff, dtype=np.float64)
    np.divide(100.0 * diff, base, out=out, where=base > _ZERO_BASE_EPS)
    return out


def _validate_finite_1d(arr: np.ndarray, name: str, *, signed: bool = False) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {out.shape}")
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} contains NaN or Inf values")
    if not signed and (out < 0).any():
        raise ValueError(f"{name} contains negative values")
    return out


def _validate_diagnostic_kl(payload):
    """Optional diagnostic KLs are unsigned too; null denotes an unavailable group."""
    for key, field in payload.items():
        if not (key.endswith("_kl") or key in {"row_tail_kl_1", "long_32k_4k_bins"}):
            continue
        for values in (field.values() if isinstance(field, dict) else (field,)):
            if values is None:
                continue
            vals = np.asarray(values, dtype=object).reshape(-1)
            if any(x is not None and (not math.isfinite(float(x)) or float(x) < 0) for x in vals):
                raise ValueError(f"{key}: negative or non-finite KL")


def _validate_weights(weights: np.ndarray | None, n: int, name: str = "row_tokens") -> np.ndarray:
    if weights is None:
        return np.ones(n, dtype=np.float64)
    w = _validate_finite_1d(weights, name)
    if len(w) != n:
        raise ValueError(f"{name} length {len(w)} != expected {n}")
    if bool(np.any(w <= 0)):
        raise ValueError(f"{name} must be strictly positive (> 0) for every row")
    return w


def _length_band(sl: str | None) -> str:
    return "long_32k" if sl == "long_32k" else "std_2k"


# ---------------------------------------------------------------------------
# Pure-Python Student-t distribution (zero SciPy dependency)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_sf(t_stat: float, df: float) -> float:
    """One-sided upper-tail survival probability P(T_df >= t_stat)."""
    if not math.isfinite(t_stat):
        return 0.0 if t_stat > 0 else 1.0
    if df <= 0.0 or not math.isfinite(df):
        df = 1.0
    if df >= 1.0e6:
        return 0.5 * math.erfc(t_stat / math.sqrt(2.0))
    if t_stat == 0.0:
        return 0.5
    x = df / (df + t_stat * t_stat)
    two_sided = _reg_inc_beta(0.5 * df, 0.5, x)
    half = 0.5 * two_sided
    return max(0.0, min(1.0, half if t_stat > 0.0 else 1.0 - half))


def _student_t_crit_975(df: float) -> float:
    """Two-sided 95% (one-sided 97.5%) Student-t critical value via bisection."""
    if df >= 1.0e6:
        return 1.959963984540054
    df = max(1.0, float(df))
    lo = 1.95
    hi = 2.0
    while _student_t_sf(hi, df) > 0.025:
        hi *= 2.0
        if hi > 1.0e6:
            break
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if _student_t_sf(mid, df) > 0.025:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Optimal-temperature solver (pure NumPy, shared for paired_diagnostics)
# ---------------------------------------------------------------------------


def _solve_beta_star_from_means(
    mean_kl: float,
    mean_h_p: float,
    mean_ep_q: float,
    mean_lse_grid: np.ndarray | list[float],
) -> tuple[float, float, float]:
    sol = _beta_estimate(mean_kl, mean_h_p, mean_ep_q, mean_lse_grid)
    return sol["beta_star"], sol["kl_irrev"], sol["kl_scale"]


def _beta_estimate(kl, hp, ep, lse):
    grid = np.asarray(lse, dtype=np.float64).reshape(-1)
    if grid.size == len(BETA_GRID_NON_UNIT):
        grid = np.insert(grid, BETA_GRID.index(1.), kl + hp + ep)
    return solve_optimal_beta(hp, ep, grid, BETA_GRID)


# ---------------------------------------------------------------------------
# Stratified paired bootstrap primitives
# ---------------------------------------------------------------------------


def _stratified_resample_totals(
    base_sum: np.ndarray,
    diff_sum: np.ndarray,
    w: np.ndarray,
    strata: list[str] | None,
    n_boot: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run (optionally stratified) paired bootstrap returning (b_base, b_diff)."""
    n = len(w)
    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        b_w = w[idx].sum(axis=1)
        return base_sum[idx].sum(axis=1) / b_w, diff_sum[idx].sum(axis=1) / b_w

    groups: dict[str, list[int]] = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    if len(groups) <= 1:
        idx = rng.integers(0, n, size=(n_boot, n))
        b_w = w[idx].sum(axis=1)
        return base_sum[idx].sum(axis=1) / b_w, diff_sum[idx].sum(axis=1) / b_w

    b_w = np.zeros(n_boot, dtype=np.float64)
    b_base_tot = np.zeros(n_boot, dtype=np.float64)
    b_diff_tot = np.zeros(n_boot, dtype=np.float64)
    for key in sorted(groups):
        g_idx = np.asarray(groups[key], dtype=np.int64)
        ng = len(g_idx)
        draw = g_idx[rng.integers(0, ng, size=(n_boot, ng))]
        b_w += w[draw].sum(axis=1)
        b_base_tot += base_sum[draw].sum(axis=1)
        b_diff_tot += diff_sum[draw].sum(axis=1)
    return b_base_tot / b_w, b_diff_tot / b_w


def _bootstrap_paired_ci(
    base_rows: np.ndarray,
    cand_rows: np.ndarray,
    *,
    signed: bool = False,
    row_tokens: np.ndarray | None = None,
    strata: list[str] | None = None,
    n_boot: int = 10_000,
    seed: int = 20261216,
    regression_rel_tol_pct: float = 0.5,
    regression_abs_tol: float = 0.0005,
) -> dict[str, Any]:
    """Paired token-weighted ratio-of-means row-bootstrap 95% CI on delta (cand - base).

    Supports optional `strata` (e.g. `(domain, length_band)`) so heterogeneous sequence lengths
    (`2K` vs `32K`) never mix in an unstratified resample.
    """
    base = _validate_finite_1d(base_rows, "baseline_row_kl", signed=signed)
    cand = _validate_finite_1d(cand_rows, "candidate_row_kl", signed=signed)
    if base.shape != cand.shape:
        raise ValueError(f"Paired row arrays must share 1D shape: {base.shape} vs {cand.shape}")
    n = len(base)
    w = _validate_weights(row_tokens, n)
    if strata is not None and len(strata) != n:
        raise ValueError(f"strata length {len(strata)} != {n}")

    diff = cand - base
    w_total = float(w.sum())
    base_sum = base * w
    cand_sum = cand * w
    diff_sum = diff * w

    base_mean = float(base_sum.sum() / w_total)
    cand_mean = float(cand_sum.sum() / w_total)
    delta_mean = float(diff_sum.sum() / w_total)
    rel_tol = regression_rel_tol_pct / 100.0
    rel_pct = (100.0 * delta_mean / base_mean) if base_mean > _ZERO_BASE_EPS else 0.0
    wins = int((diff < 0).sum())
    losses = int((diff > 0).sum())
    ties = int((diff == 0).sum())

    if n < 2:
        return {
            "n_rows": n,
            "scored_tokens": int(round(w_total)),
            "base_mean": base_mean,
            "cand_mean": cand_mean,
            "delta_abs": delta_mean,
            "delta_rel_pct": rel_pct,
            "ci95_abs": None,
            "ci95_rel_pct": None,
            "ci95_rel_excess_lo": None,
            "p_reg": 1.0,
            "insufficient_n": True,
            "low_power": True,
            "win_rate": float(wins / n),
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }

    b_base, b_diff = _stratified_resample_totals(base_sum, diff_sum, w, strata, n_boot, seed)
    b_rel = _safe_rel_pct(b_diff, b_base)
    b_excess = b_diff - rel_tol * b_base
    abs_lo, abs_hi = np.quantile(b_diff, [0.025, 0.975])
    rel_lo, rel_hi = np.quantile(b_rel, [0.025, 0.975])
    excess_lo = float(np.quantile(b_excess, 0.025))
    n_fail = int(np.sum((b_diff <= regression_abs_tol) | (b_excess <= 0.0)))
    p_reg = float((1 + n_fail) / (n_boot + 1))
    return {
        "n_rows": n,
        "scored_tokens": int(round(w_total)),
        "base_mean": base_mean,
        "cand_mean": cand_mean,
        "delta_abs": delta_mean,
        "delta_rel_pct": rel_pct,
        "ci95_abs": [float(abs_lo), float(abs_hi)],
        "ci95_rel_pct": [float(rel_lo), float(rel_hi)],
        "ci95_rel_excess_lo": excess_lo,
        "p_reg": p_reg,
        "n_reg_fail": n_fail,
        "insufficient_n": False,
        "low_power": bool(n < 5),
        "win_rate": float(wins / n),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _stratified_macro_bootstrap(
    domain_triples: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    n_boot: int = 10_000,
    seed: int = 20261216,
    regression_rel_tol_pct: float = 0.5,
    regression_abs_tol: float = 0.0005,
) -> dict[str, Any]:
    """Stratified row-bootstrap 95% CI on unweighted macro-average of token-weighted domain KL means."""
    names = sorted(k for k, (b, _, _) in domain_triples.items() if len(b) > 0)
    if not names:
        return {"n_domains": 0}
    rng = np.random.default_rng(seed)
    boot_base = np.zeros(n_boot, dtype=np.float64)
    boot_diff = np.zeros(n_boot, dtype=np.float64)
    obs_base = 0.0
    obs_cand = 0.0
    total_rows = 0
    for nm in names:
        b, c, w = domain_triples[nm]
        d = c - b
        b_sum = b * w
        c_sum = c * w
        d_sum = d * w
        w_tot = float(w.sum())
        obs_base += float(b_sum.sum() / w_tot)
        obs_cand += float(c_sum.sum() / w_tot)
        n = len(b)
        total_rows += n
        idx = rng.integers(0, n, size=(n_boot, n))
        bw = w[idx].sum(axis=1)
        boot_base += b_sum[idx].sum(axis=1) / bw
        boot_diff += d_sum[idx].sum(axis=1) / bw
    k = float(len(names))
    obs_base /= k
    obs_cand /= k
    obs_diff = obs_cand - obs_base
    obs_rel = (100.0 * obs_diff / obs_base) if obs_base > _ZERO_BASE_EPS else 0.0
    if total_rows < 2:
        return {
            "n_domains": len(names),
            "domains": names,
            "base_macro_kl": obs_base,
            "cand_macro_kl": obs_cand,
            "delta_abs": obs_diff,
            "delta_rel_pct": obs_rel,
            "ci95_abs": None,
            "ci95_rel_pct": None,
            "ci95_rel_excess_lo": None,
            "p_reg": 1.0,
            "insufficient_n": True,
        }
    boot_base /= k
    boot_diff /= k
    boot_rel = _safe_rel_pct(boot_diff, boot_base)
    boot_excess = boot_diff - (regression_rel_tol_pct / 100.0) * boot_base
    abs_lo, abs_hi = np.quantile(boot_diff, [0.025, 0.975])
    rel_lo, rel_hi = np.quantile(boot_rel, [0.025, 0.975])
    excess_lo = float(np.quantile(boot_excess, 0.025))
    n_fail = int(np.sum((boot_diff <= regression_abs_tol) | (boot_excess <= 0.0)))
    p_reg = float((1 + n_fail) / (n_boot + 1))
    return {
        "n_domains": len(names),
        "domains": names,
        "base_macro_kl": obs_base,
        "cand_macro_kl": obs_cand,
        "delta_abs": obs_diff,
        "delta_rel_pct": obs_rel,
        "ci95_abs": [float(abs_lo), float(abs_hi)],
        "ci95_rel_pct": [float(rel_lo), float(rel_hi)],
        "ci95_rel_excess_lo": excess_lo,
        "p_reg": p_reg,
        "insufficient_n": False,
    }


def _stratified_geomean_bootstrap(
    domain_triples: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    n_boot: int = 10_000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Stratified row-bootstrap 95% CI on geometric mean of per-domain KL ratios."""
    names = sorted(k for k, (b, _, _) in domain_triples.items() if len(b) > 0)
    if not names:
        return {"n_domains": 0}
    rng = np.random.default_rng(seed)
    boot_log_r = np.zeros(n_boot, dtype=np.float64)
    obs_log_r = 0.0
    for nm in names:
        b, c, w = domain_triples[nm]
        b_sum = b * w
        c_sum = c * w
        w_tot = float(w.sum())
        bm = float(b_sum.sum() / w_tot)
        cm = float(c_sum.sum() / w_tot)
        obs_log_r += math.log((cm + _LOG_RATIO_EPS) / (bm + _LOG_RATIO_EPS))
        n = len(b)
        idx = rng.integers(0, n, size=(n_boot, n))
        bw = w[idx].sum(axis=1)
        bb = b_sum[idx].sum(axis=1) / bw
        bc = c_sum[idx].sum(axis=1) / bw
        boot_log_r += np.log((bc + _LOG_RATIO_EPS) / (bb + _LOG_RATIO_EPS))
    k = float(len(names))
    obs_log_r /= k
    boot_log_r /= k
    obs_ratio = float(math.exp(obs_log_r))
    boot_ratio = np.exp(boot_log_r)
    r_lo, r_hi = np.quantile(boot_ratio, [0.025, 0.975])
    return {
        "n_domains": len(names),
        "domains": names,
        "ratio": obs_ratio,
        "log_ratio": float(obs_log_r),
        "delta_rel_pct": float((obs_ratio - 1.0) * 100.0),
        "ci95_ratio": [float(r_lo), float(r_hi)],
        "ci95_rel_pct": [float((r_lo - 1.0) * 100.0), float((r_hi - 1.0) * 100.0)],
    }


def _apply_holm_bonferroni(
    items: list[tuple[str, dict[str, Any]]],
    *,
    regression_abs_tol: float,
    regression_rel_tol_pct: float,
    alpha_fwer: float = 0.025,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply Holm-Bonferroni step-down across a family of scopes at one-sided alpha_fwer.

    Returns (confirmed_regressions, advisory_warnings).
    """
    eligible: list[tuple[str, dict[str, Any], float, bool]] = []
    for scope, stats in items:
        if not stats or "ci95_abs" not in stats or stats.get("insufficient_n"):
            continue
        abs_lo = float(stats["ci95_abs"][0])
        excess_lo = stats.get("ci95_rel_excess_lo")
        if excess_lo is None:
            base_val = float(stats.get("base_mean", stats.get("base_macro_kl", 0.0)))
            excess_lo = abs_lo - (regression_rel_tol_pct / 100.0) * base_val
        unadj_hit = bool(abs_lo > regression_abs_tol and float(excess_lo) > 0.0)
        p_val = float(stats.get("p_reg", 0.0 if unadj_hit else 1.0))
        eligible.append((scope, stats, p_val, unadj_hit))

    m = len(eligible)
    if m == 0:
        return [], []

    order = sorted(range(m), key=lambda i: (eligible[i][2], eligible[i][0]))
    holm_rejected: set[int] = set()
    for rank, idx in enumerate(order):
        scope, stats, p_val, unadj_hit = eligible[idx]
        alpha_k = alpha_fwer / float(m - rank)
        # A zero-failure bootstrap still cannot reject below its attainable resolution.
        passes_holm = p_val <= alpha_k
        if passes_holm and unadj_hit:
            holm_rejected.add(idx)
        else:
            # Holm step-down stops at the first non-rejection
            break

    confirmed: list[dict[str, Any]] = []
    advisory: list[dict[str, Any]] = []
    for rank, idx in enumerate(order):
        scope, stats, p_val, unadj_hit = eligible[idx]
        alpha_k = alpha_fwer / float(m - rank)
        entry = {
            "scope": scope,
            "delta_abs": stats["delta_abs"],
            "delta_rel_pct": stats["delta_rel_pct"],
            "ci95_abs": stats["ci95_abs"],
            "ci95_rel_pct": stats["ci95_rel_pct"],
            "ci95_rel_excess_lo": float(stats.get("ci95_rel_excess_lo", 0.0)),
            "p_reg": p_val,
            "holm_alpha": alpha_k,
            "insufficient_resolution": stats.get("n_reg_fail") == 0 and p_val > alpha_k,
        }
        if idx in holm_rejected:
            confirmed.append(entry)
        elif unadj_hit:
            advisory.append(entry)
    return confirmed, advisory


# ---------------------------------------------------------------------------
# Benchmax Alarms (Single-Quant & Slice-Stratified IVW Log-Ratio Paired)
# ---------------------------------------------------------------------------


def _benchmax_strata(domains, slices, public, private, *, min_rows_per_tier: int = 2):
    """Disjoint domain/length cells, each with at least `min_rows_per_tier` rows in both tiers."""
    labels = [(d, _length_band(slices[i] if slices else None)) for i, d in enumerate(domains)]
    valid, excluded = [], {}
    for domain, band in sorted(set(labels)):
        mask = np.array([label == (domain, band) for label in labels])
        pm, vm = mask & public, mask & private
        if min(int(pm.sum()), int(vm.sum())) >= min_rows_per_tier:
            valid.append((domain, band, pm, vm))
        elif pm.any() or vm.any():
            excluded[f"{domain}:{band}"] = {"public_rows": int(pm.sum()), "private_rows": int(vm.sum())}
    return valid, excluded


def _insufficient_strata(excluded, *, min_rows_per_tier: int = 2):
    return {
        "status": "INSUFFICIENT",
        "reason": f"No shared domain/length stratum with at least {min_rows_per_tier} rows per tier.",
        "excluded_strata": excluded,
        "by_stratum": {},
    }


def analyze_single_quant_benchmax(
    *,
    row_kl: np.ndarray,
    row_domains: list[str],
    row_tiers: list[str] | None,
    row_tokens: np.ndarray | None = None,
    row_slices: list[str] | None = None,
    n_boot: int = 10_000,
    seed: int = 20261216,
    rel_threshold_pct: float = 15.0,
    abs_threshold: float | None = None,
    domain_rel_threshold_pct: float = 35.0,
    min_rows_per_tier: int = 5,
    domain_holm_alpha: float = 0.01,
) -> dict[str, Any]:
    """Single-quant Public vs. Private Gap ('Benchmax Alarm') across shared domains.

    Stratifies by `(domain, length_band)` when `row_slices` is supplied so 32K rows do not mix
    with 2K standard rows, skips small-sample strata with fewer than `min_rows_per_tier` rows per
    tier (default 5) so n=2 noise cannot fire false flags, uses Welch t + Holm-Bonferroni FWER
    correction for per-domain flagging and IVW Satterthwaite significance for macro gating, and
    quarantines `calib_trap` rows while reporting `calib_trap_ratio`.
    """
    if row_tiers is None:
        return {"status": "UNAVAILABLE", "reason": "row_tiers not provided (requires public and private_vault tiers)."}
    vals = _validate_finite_1d(row_kl, "row_kl")
    n = len(vals)
    if len(row_domains) != n or len(row_tiers) != n:
        raise ValueError("Mismatched lengths between row_kl, row_domains, and row_tiers")
    if row_slices is not None and len(row_slices) != n:
        raise ValueError("Mismatched length for row_slices")
    w = _validate_weights(row_tokens, n)

    pub_mask = np.array([t == "public" for t in row_tiers], dtype=np.bool_)
    priv_mask = np.array([t == "private_vault" for t in row_tiers], dtype=np.bool_)
    trap_mask = np.array([t == "calib_trap" for t in row_tiers], dtype=np.bool_)
    if not bool(pub_mask.any()) or not bool(priv_mask.any()):
        return {
            "status": "UNAVAILABLE",
            "reason": "Requires both 'public' and 'private_vault' tiers to evaluate Public vs. Private gap.",
        }

    # Optional calib_trap diagnostic ratio (canary KL / calib_trap KL)
    calib_trap_ratio: float | None = None
    if bool(trap_mask.any()):
        trap_kl = float((vals[trap_mask] * w[trap_mask]).sum() / w[trap_mask].sum())
        can_mask = np.array([d in CANARY_DOMAINS and t != "calib_trap" for d, t in zip(row_domains, row_tiers)], dtype=np.bool_)
        ref_mask = can_mask if bool(can_mask.any()) else (pub_mask | priv_mask)
        ref_kl = float((vals[ref_mask] * w[ref_mask]).sum() / w[ref_mask].sum())
        if trap_kl > _ZERO_BASE_EPS:
            calib_trap_ratio = float(ref_kl / trap_kl)

    eff_min_rows = max(2, int(min_rows_per_tier))
    strata, excluded = _benchmax_strata(
        row_domains, row_slices, pub_mask, priv_mask, min_rows_per_tier=eff_min_rows
    )
    if not strata:
        return _insufficient_strata(excluded, min_rows_per_tier=eff_min_rows)
    shared_domains = sorted({d for d, *_ in strata})

    boot_pub_macro = np.zeros(n_boot, dtype=np.float64)
    boot_priv_macro = np.zeros(n_boot, dtype=np.float64)
    obs_pub_macro = 0.0
    obs_priv_macro = 0.0
    by_domain_gap: dict[str, dict[str, Any]] = {}
    flagged_domains: list[str] = []

    # First pass for domain means + log-ratio Welch t statistics
    dom_data: list[dict[str, Any]] = []
    ivw_num = 0.0
    ivw_den = 0.0
    ivw_satt_den = 0.0

    for domain, band, pm, vm in strata:
        dom = domain if band == "std_2k" else f"{domain}:{band}"
        pv, pw = vals[pm], w[pm]
        vv, vw = vals[vm], w[vm]
        p_mean = float((pv * pw).sum() / pw.sum())
        v_mean = float((vv * vw).sum() / vw.sum())
        obs_pub_macro += p_mean
        obs_priv_macro += v_mean

        # Log-ratio Welch two-sample contrast per stratum
        ly_p = np.log(pv + _LOG_RATIO_EPS)
        ly_v = np.log(vv + _LOG_RATIO_EPS)
        d_s = float(ly_v.mean() - ly_p.mean())
        s2_p = float(ly_p.var(ddof=1)) if len(ly_p) > 1 else 0.0
        s2_v = float(ly_v.var(ddof=1)) if len(ly_v) > 1 else 0.0
        v_s = (s2_p / len(ly_p)) + (s2_v / len(ly_v))
        if len(ly_p) > 1 and len(ly_v) > 1 and (s2_p > 0.0 or s2_v > 0.0):
            nu_s = (v_s * v_s) / (
                ((s2_p / len(ly_p)) ** 2) / (len(ly_p) - 1)
                + ((s2_v / len(ly_v)) ** 2) / (len(ly_v) - 1)
            )
        else:
            nu_s = max(1.0, float(len(ly_p) + len(ly_v) - 2))
        v_eff = max(v_s, _VAR_FLOOR)
        t_s = d_s / math.sqrt(v_eff)
        p_s = _student_t_sf(t_s, nu_s)
        wt_s = 1.0 / v_eff
        ivw_num += wt_s * d_s
        ivw_den += wt_s
        ivw_satt_den += (wt_s * wt_s) / max(1.0, nu_s)

        dom_data.append(
            {
                "dom": dom,
                "pv": pv,
                "pw": pw,
                "vv": vv,
                "vw": vw,
                "p_mean": p_mean,
                "v_mean": v_mean,
                "t_stat": float(t_s),
                "df": float(nu_s),
                "p_value": float(p_s),
                "p_holm": 1.0,
            }
        )

    # Holm-Bonferroni step-down across all eligible strata (FWER control)
    k_strata = len(dom_data)
    sorted_idx = sorted(range(k_strata), key=lambda i: (dom_data[i]["p_value"], dom_data[i]["dom"]))
    p_holm_running = 0.0
    for rank, idx in enumerate(sorted_idx):
        p_holm_running = max(p_holm_running, min(1.0, (k_strata - rank) * dom_data[idx]["p_value"]))
        dom_data[idx]["p_holm"] = float(p_holm_running)

    k = float(k_strata)
    obs_pub_macro /= k
    obs_priv_macro /= k
    eff_abs_threshold = float(abs_threshold) if abs_threshold is not None else max(0.0005, 0.05 * obs_pub_macro)

    for i, item in enumerate(dom_data):
        dom = item["dom"]
        pv, pw, vv, vw = item["pv"], item["pw"], item["vv"], item["vw"]
        p_sum, v_sum = pv * pw, vv * vw
        p_mean = item["p_mean"]
        v_mean = item["v_mean"]
        gap_abs = v_mean - p_mean
        gap_rel = (100.0 * gap_abs / p_mean) if p_mean > 0 else None
        ratio = (v_mean / p_mean) if p_mean > 0 else None

        drng = np.random.default_rng(seed + 701 + i)
        p_idx = drng.integers(0, len(pv), size=(n_boot, len(pv)))
        v_idx = drng.integers(0, len(vv), size=(n_boot, len(vv)))
        bp = p_sum[p_idx].sum(axis=1) / pw[p_idx].sum(axis=1)
        bv = v_sum[v_idx].sum(axis=1) / vw[v_idx].sum(axis=1)
        boot_pub_macro += bp
        boot_priv_macro += bv

        bgap = bv - bp
        a_lo, a_hi = np.quantile(bgap, [0.025, 0.975])
        rel_ci = np.quantile(100 * bgap / bp, [.025, .975]).tolist() if np.all(bp > 0) else None
        dom_flagged = bool(
            item["p_holm"] < domain_holm_alpha
            and gap_abs > eff_abs_threshold
            and (gap_rel is None or gap_rel >= domain_rel_threshold_pct)
        )
        if dom_flagged:
            flagged_domains.append(dom)
        by_domain_gap[dom] = {
            "public_rows": int(len(pv)),
            "private_rows": int(len(vv)),
            "public_mean": p_mean,
            "private_mean": v_mean,
            "gap_abs": gap_abs,
            "gap_rel_pct": gap_rel,
            "private_to_public_ratio": ratio,
            "ci95_abs": [float(a_lo), float(a_hi)],
            "ci95_rel_pct": rel_ci,
            "t_stat": item["t_stat"],
            "df": item["df"],
            "p_value": item["p_value"],
            "p_holm": item["p_holm"],
            "ratio_undefined": ratio is None,
            "flagged": dom_flagged,
        }

    obs_gap_abs = obs_priv_macro - obs_pub_macro
    obs_gap_rel = (100.0 * obs_gap_abs / obs_pub_macro) if obs_pub_macro > 0 else None
    obs_ratio = (obs_priv_macro / obs_pub_macro) if obs_pub_macro > 0 else None

    boot_pub_macro /= k
    boot_priv_macro /= k
    boot_gap = boot_priv_macro - boot_pub_macro
    m_alo, m_ahi = np.quantile(boot_gap, [0.025, 0.975])
    macro_ci = (np.quantile(100 * boot_gap / boot_pub_macro, [.025, .975]).tolist()
                if np.all(boot_pub_macro > 0) else None)
    pub_mask = np.logical_or.reduce([pm for _, _, pm, _ in strata])
    priv_mask = np.logical_or.reduce([vm for _, _, _, vm in strata])
    pub_weighted = float((vals[pub_mask] * w[pub_mask]).sum() / w[pub_mask].sum())
    priv_weighted = float((vals[priv_mask] * w[priv_mask]).sum() / w[priv_mask].sum())

    log_ratio = float(ivw_num / ivw_den) if ivw_den > 0.0 else 0.0
    z_score = float(log_ratio * math.sqrt(ivw_den)) if ivw_den > 0.0 else 0.0
    df_eff = float((ivw_den * ivw_den) / ivw_satt_den) if ivw_satt_den > 0.0 else float(k_strata)
    p_ivw = float(_student_t_sf(z_score, df_eff)) if ivw_den > 0.0 else 1.0
    max_stratum_p = float(min(1.0, k_strata * min(item["p_value"] for item in dom_data))) if dom_data else 1.0

    if (
        p_ivw < 0.005
        and m_alo > eff_abs_threshold
        and (obs_gap_rel is None or obs_gap_rel >= rel_threshold_pct)
    ) or len(flagged_domains) >= 2:
        status = "ALARM"
    elif (
        p_ivw < 0.01
        and m_alo > 0
        and (obs_gap_rel is None or obs_gap_rel >= 0.5 * rel_threshold_pct)
    ) or flagged_domains:
        status = "WATCH"
    else:
        status = "OK"
    relative = "ratio undefined (zero public KL)" if obs_ratio is None else f"{obs_gap_rel:+.2f}%"
    reason = (
        f"Private vs public macro KL gap {obs_gap_abs:+.5f} nats ({relative}); "
        f"Welch IVW p={p_ivw:.3f}, 95% absolute CI [{m_alo:+.5f}, {m_ahi:+.5f}]"
    )
    return {
        "status": status,
        "reason": reason,
        "shared_domains": shared_domains,
        "public_macro_kl": obs_pub_macro,
        "private_macro_kl": obs_priv_macro,
        "public_weighted_kl": pub_weighted,
        "private_weighted_kl": priv_weighted,
        "gap_abs": obs_gap_abs,
        "gap_rel_pct": obs_gap_rel,
        "private_to_public_ratio": obs_ratio,
        "log_ratio": log_ratio,
        "z_score": z_score,
        "df_eff": df_eff,
        "p_ivw": p_ivw,
        "max_stratum_p": max_stratum_p,
        "calib_trap_ratio": calib_trap_ratio,
        "ci95_abs": [float(m_alo), float(m_ahi)],
        "ci95_rel_pct": macro_ci,
        "ratio_undefined": obs_ratio is None,
        "excluded_strata": excluded,
        "flagged_domains": flagged_domains,
        "thresholds": {
            "rel_threshold_pct": rel_threshold_pct,
            "abs_threshold": eff_abs_threshold,
            "domain_rel_threshold_pct": domain_rel_threshold_pct,
            "min_rows_per_tier": eff_min_rows,
            "domain_holm_alpha": domain_holm_alpha,
        },
        "by_domain_gap": by_domain_gap,
    }


def analyze_paired_benchmax(
    *,
    baseline_row_kl: np.ndarray,
    candidate_row_kl: np.ndarray,
    row_domains: list[str],
    row_tiers: list[str] | None,
    row_tokens: np.ndarray | None = None,
    row_slices: list[str] | None = None,
    n_boot: int = 10_000,
    seed: int = 20261216,
    did_rel_threshold_pct: float = 2.5,
    did_abs_threshold: float = 0.001,
    single_rel_threshold_pct: float = 15.0,
    single_abs_threshold: float = 0.005,
    max_stratum_rel_threshold_pct: float = 8.0,
    min_rows_per_tier: int | None = None,
) -> dict[str, Any]:
    """Slice-Stratified Inverse-Variance Weighted (IVW) Log-Ratio + Max-Stratum Holm Benchmax Alarm.

    Transforms each row into log-ratio space `y_i = ln((cand_i + eps) / (base_i + eps))`,
    yielding:
      - Exact scale-invariance across 10x KL magnitudes (2-bit vs 8-bit quants)
      - Exact antisymmetry when swapping baseline and candidate
      - Disjoint shared (domain, length) strata with small-sample protection (excludes n<5 cells
        when >=5 strata exist so df=1 variance collapse cannot hijack IVW weights)
      - IVW meta-combination + Satterthwaite df + Cochran's Q + Max-Stratum Holm targeted cheat test
      - Zero single-quant OOD cliff false alarms (handles arbitrary DIY private vaults cleanly)
    """
    del n_boot, seed, single_rel_threshold_pct, single_abs_threshold  # kept for backward-compat signature
    if row_tiers is None:
        return {"status": "UNAVAILABLE", "reason": "row_tiers not provided (requires public and private_vault tiers)."}
    base = _validate_finite_1d(baseline_row_kl, "baseline_row_kl")
    cand = _validate_finite_1d(candidate_row_kl, "candidate_row_kl")
    n = len(base)
    if len(cand) != n or len(row_domains) != n or len(row_tiers) != n:
        raise ValueError("Mismatched lengths between baseline_row_kl, candidate_row_kl, row_domains, and row_tiers")
    if row_slices is not None and len(row_slices) != n:
        raise ValueError("Mismatched length for row_slices")
    w = _validate_weights(row_tokens, n)

    pub_mask = np.array([t == "public" for t in row_tiers], dtype=np.bool_)
    priv_mask = np.array([t == "private_vault" for t in row_tiers], dtype=np.bool_)
    trap_mask = np.array([t == "calib_trap" for t in row_tiers], dtype=np.bool_)
    if not bool(pub_mask.any()) or not bool(priv_mask.any()):
        return {
            "status": "UNAVAILABLE",
            "reason": "Requires both 'public' and 'private_vault' tiers to evaluate Public vs. Private Benchmax Alarm.",
        }

    if min_rows_per_tier is not None:
        eff_min_rows = max(2, int(min_rows_per_tier))
        strata, excluded = _benchmax_strata(
            row_domains, row_slices, pub_mask, priv_mask, min_rows_per_tier=eff_min_rows
        )
    else:
        strata_5, excluded_5 = _benchmax_strata(
            row_domains, row_slices, pub_mask, priv_mask, min_rows_per_tier=5
        )
        if strata_5:
            eff_min_rows = 5
            strata, excluded = strata_5, excluded_5
        else:
            eff_min_rows = 2
            strata, excluded = _benchmax_strata(
                row_domains, row_slices, pub_mask, priv_mask, min_rows_per_tier=2
            )
    if not strata:
        return _insufficient_strata(excluded, min_rows_per_tier=eff_min_rows)
    shared_domains = sorted({d for d, *_ in strata})
    y = np.log(cand + _LOG_RATIO_EPS) - np.log(base + _LOG_RATIO_EPS)

    calib_trap_ratio: float | None = None
    if bool(trap_mask.any()):
        y_trap = float(y[trap_mask].mean())
        can_mask = np.array(
            [d in CANARY_DOMAINS and t != "calib_trap" for d, t in zip(row_domains, row_tiers)],
            dtype=np.bool_,
        )
        ref_mask = can_mask if bool(can_mask.any()) else (pub_mask | priv_mask)
        y_ref = float(y[ref_mask].mean())
        calib_trap_ratio = float(math.exp(y_ref - y_trap))

    by_stratum: dict[str, dict[str, Any]] = {}
    by_domain_did: dict[str, dict[str, Any]] = {}
    valid_strata: list[dict[str, Any]] = []

    obs_pub_base = 0.0
    obs_pub_diff = 0.0
    obs_priv_base = 0.0
    obs_priv_diff = 0.0
    pub_y_means: list[float] = []
    pub_y_vars: list[float] = []
    priv_y_means: list[float] = []

    for dom, band, pm, vm in strata:
        yp, yv = y[pm], y[vm]
        np_s, nv_s = len(yp), len(yv)
        mu_p, mu_v = float(yp.mean()), float(yv.mean())
        d_s = mu_v - mu_p
        s2_p = float(yp.var(ddof=1)) if np_s > 1 else 0.0
        s2_v = float(yv.var(ddof=1)) if nv_s > 1 else 0.0
        v_s = (s2_p / np_s) + (s2_v / nv_s)
        if np_s > 1 and nv_s > 1 and (s2_p > 0.0 or s2_v > 0.0):
            nu_s = (v_s * v_s) / (
                ((s2_p / np_s) ** 2) / (np_s - 1) + ((s2_v / nv_s) ** 2) / (nv_s - 1)
            )
        else:
            nu_s = max(1.0, float(np_s + nv_s - 2))
        v_eff = max(v_s, _VAR_FLOOR)
        se_s = math.sqrt(v_eff)
        t_s = d_s / se_s
        p_s = _student_t_sf(t_s, nu_s)
        t_crit_s = _student_t_crit_975(nu_s)
        ci_lr_s = [d_s - t_crit_s * se_s, d_s + t_crit_s * se_s]
        rel_pp_s = (math.exp(d_s) - 1.0) * 100.0
        ci_rel_s = [(math.exp(ci_lr_s[0]) - 1.0) * 100.0, (math.exp(ci_lr_s[1]) - 1.0) * 100.0]

        # Also compute token-weighted abs/rel summaries for display parity
        pb, pc, pw = base[pm], cand[pm], w[pm]
        vb, vc, vw = base[vm], cand[vm], w[vm]
        pd_m = float(((pc - pb) * pw).sum() / pw.sum())
        pb_m = float((pb * pw).sum() / pw.sum())
        vd_m = float(((vc - vb) * vw).sum() / vw.sum())
        vb_m = float((vb * vw).sum() / vw.sum())
        obs_pub_base += pb_m
        obs_pub_diff += pd_m
        obs_priv_base += vb_m
        obs_priv_diff += vd_m
        pub_y_means.append(mu_p)
        pub_y_vars.append(max(s2_p / np_s, _VAR_FLOOR))
        priv_y_means.append(mu_v)

        stratum_key = f"{dom}:{band}"
        entry = {
            "stratum": stratum_key,
            "domain": dom,
            "public_rows": int(np_s),
            "private_rows": int(nv_s),
            "log_ratio": d_s,
            "se": se_s,
            "var": v_s,
            "var_eff": v_eff,
            "df": float(nu_s),
            "t_stat": t_s,
            "p_value": p_s,
            "did_rel_pct": rel_pp_s,
            "did_rel_pp": rel_pp_s,
            "ci95_log_ratio": ci_lr_s,
            "ci95_did_rel_pp": ci_rel_s,
            "public_delta_abs": pd_m,
            "public_delta_rel_pct": (100.0 * pd_m / pb_m) if pb_m > _ZERO_BASE_EPS else 0.0,
            "private_delta_abs": vd_m,
            "private_delta_rel_pct": (100.0 * vd_m / vb_m) if vb_m > _ZERO_BASE_EPS else 0.0,
            "did_abs": vd_m - pd_m,
            "flagged": False,
        }
        by_stratum[stratum_key] = entry
        by_domain_did[dom if band == "std_2k" else stratum_key] = entry
        valid_strata.append(entry)

    ws = np.array([1.0 / s["var_eff"] for s in valid_strata], dtype=np.float64)
    ds = np.array([s["log_ratio"] for s in valid_strata], dtype=np.float64)
    nus = np.array([max(1.0, float(s["df"])) for s in valid_strata], dtype=np.float64)
    w_tot = float(ws.sum())
    log_ratio = float((ws * ds).sum() / w_tot)
    se_ivw = math.sqrt(1.0 / w_tot)
    z_score = float(log_ratio / se_ivw)
    satt_den = float(((ws * ws) / nus).sum())
    df_eff = float((w_tot * w_tot) / satt_den) if satt_den > 0.0 else float(len(valid_strata))
    p_ivw = _student_t_sf(z_score, df_eff)
    t_crit = _student_t_crit_975(df_eff)
    ci95_log_ratio = [float(log_ratio - t_crit * se_ivw), float(log_ratio + t_crit * se_ivw)]
    did_rel_pp = float((math.exp(log_ratio) - 1.0) * 100.0)
    ci95_did_rel_pp = [
        float((math.exp(ci95_log_ratio[0]) - 1.0) * 100.0),
        float((math.exp(ci95_log_ratio[1]) - 1.0) * 100.0),
    ]
    cochran_q = float((ws * ((ds - log_ratio) ** 2)).sum())

    # Max-stratum Holm test for targeted single-domain benchmaxing
    k_strata = len(valid_strata)
    sorted_idx = sorted(range(k_strata), key=lambda i: (valid_strata[i]["p_value"], valid_strata[i]["stratum"]))
    min_p = float(valid_strata[sorted_idx[0]]["p_value"])
    max_stratum_p = float(min(1.0, k_strata * min_p))
    p_holm = 0.0
    flagged_domains: list[str] = []
    for rank, idx in enumerate(sorted_idx):
        st = valid_strata[idx]
        p_holm = max(p_holm, min(1.0, (k_strata - rank) * st["p_value"]))
        st["p_holm"] = p_holm
        if p_holm < 0.001 and float(st["did_rel_pp"]) >= max_stratum_rel_threshold_pct:
            st["flagged"] = True
            flagged_domains.append(str(st["domain"]))

    # Scale-invariant sign-flip check: public significantly improves while private degrades
    k_dom = float(len(strata))
    obs_pub_base /= k_dom
    obs_pub_diff /= k_dom
    obs_priv_base /= k_dom
    obs_priv_diff /= k_dom
    pub_rel = (100.0 * obs_pub_diff / obs_pub_base) if obs_pub_base > _ZERO_BASE_EPS else 0.0
    priv_rel = (100.0 * obs_priv_diff / obs_priv_base) if obs_priv_base > _ZERO_BASE_EPS else 0.0
    did_abs = obs_priv_diff - obs_pub_diff

    mean_pub_y = float(np.mean(pub_y_means))
    se_pub_y = math.sqrt(float(np.sum(pub_y_vars))) / k_dom
    mean_priv_y = float(np.mean(priv_y_means))
    sign_flip = bool((mean_pub_y + 1.96 * se_pub_y) < 0.0 and mean_priv_y > 0.0)

    did_alarm = bool(
        (p_ivw < 0.001 and did_rel_pp >= did_rel_threshold_pct)
        or (len(flagged_domains) > 0)
        or (sign_flip and p_ivw < 0.01)
    )
    did_watch = bool(
        (p_ivw < 0.01 and did_rel_pp > 0.0)
        or any(s["p_holm"] < .01 and s["log_ratio"] > 0. for s in valid_strata)
    )

    if did_alarm:
        status = "ALARM"
        parts = [
            f"Candidate diverges between open public ({pub_rel:+.2f}%) and private vault ({priv_rel:+.2f}%): "
            f"IVW DiD {did_rel_pp:+.2f}% (log-ratio {log_ratio:+.5f}, t={z_score:+.2f}, p={p_ivw:.2e}, "
            f"95% CI [{ci95_did_rel_pp[0]:+.2f}, {ci95_did_rel_pp[1]:+.2f}]%)"
        ]
        if sign_flip:
            parts.append("SIGN-FLIP (improves on public while degrading on private)")
        if flagged_domains:
            parts.append(f"flagged strata: {', '.join(flagged_domains)}")
        reason = "; ".join(parts)
    elif did_watch:
        status = "WATCH"
        reason = (
            f"Moderate public-vs-private divergence: public {pub_rel:+.2f}% vs private {priv_rel:+.2f}% "
            f"(IVW DiD {did_rel_pp:+.2f}%, t={z_score:+.2f}, p={p_ivw:.2e}, max_stratum_p={max_stratum_p:.2e})"
        )
    else:
        status = "OK"
        reason = (
            f"Public ({pub_rel:+.2f}%) and private vault ({priv_rel:+.2f}%) deltas track cleanly "
            f"(IVW DiD {did_rel_pp:+.2f}%, p={p_ivw:.3f}, 95% CI [{ci95_did_rel_pp[0]:+.2f}, {ci95_did_rel_pp[1]:+.2f}]%)."
        )

    return {
        "status": status,
        "reason": reason,
        "sign_flip": sign_flip,
        "shared_domains": shared_domains,
        "log_ratio": log_ratio,
        "ci95_log_ratio": ci95_log_ratio,
        "z_score": z_score,
        "df_eff": df_eff,
        "p_ivw": p_ivw,
        "cochran_q": cochran_q,
        "max_stratum_p": max_stratum_p,
        "calib_trap_ratio": calib_trap_ratio,
        "public_delta_abs": obs_pub_diff,
        "public_delta_rel_pct": pub_rel,
        "private_delta_abs": obs_priv_diff,
        "private_delta_rel_pct": priv_rel,
        "did_abs": did_abs,
        "excluded_strata": excluded,
        "did_rel_pct": did_rel_pp,
        "ci95_did_rel_pct": ci95_did_rel_pp,
        "did_rel_pp": did_rel_pp,  # legacy alias
        "ci95_did_rel_pp": ci95_did_rel_pp,
        "flagged_domains": flagged_domains,
        "thresholds": {
            "did_rel_threshold_pct": did_rel_threshold_pct,
            "did_abs_threshold": did_abs_threshold,
            "max_stratum_rel_threshold_pct": max_stratum_rel_threshold_pct,
            "min_rows_per_tier": eff_min_rows,
        },
        "by_stratum": by_stratum,
        "by_domain_did": by_domain_did,
    }


# ---------------------------------------------------------------------------
# Paired diagnostics & metadata helpers
# ---------------------------------------------------------------------------


def _extract_arm_meta(payload: dict[str, Any] | None, fallback_arm: str) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    meta = dict(payload.get("metadata") or {})
    return {
        "arm": meta.get("arm") or meta.get("label") or fallback_arm,
        "score_sha256": payload.get("scorecard_sha256"),
        "teacher_repo": meta.get("teacher_repo"),
        "teacher_revision": meta.get("teacher_revision"),
        "effective_bpw": meta.get("effective_bpw"),
        "disk_size_gib": meta.get("disk_size_gib"),
        "kl_mode": meta.get("kl_mode"),
        "kv_cache_dtype": meta.get("kv_cache_dtype"),
    }


def _compute_component_map_diffs(
    b_payload: dict[str, Any] | None,
    c_payload: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    if not isinstance(b_payload, dict) or not isinstance(c_payload, dict):
        return {}
    bm = (b_payload.get("metadata") or {}).get("quant_component_map")
    cm = (c_payload.get("metadata") or {}).get("quant_component_map")
    if not isinstance(bm, dict) or not isinstance(cm, dict):
        return {}
    diffs: dict[str, dict[str, Any]] = {}
    for k in sorted(set(bm.keys()) | set(cm.keys())):
        if bm.get(k) != cm.get(k):
            diffs[k] = {"baseline": bm.get(k), "candidate": cm.get(k)}
    return diffs


def _compute_paired_beta_ctx(
    b_payload: dict[str, Any],
    c_payload: dict[str, Any],
    *,
    ranked_mask: np.ndarray,
    row_slices: list[str] | None,
    n_boot: int,
    seed: int,
) -> dict[str, Any] | None:
    """Within-doc long_32k paired context drift ratio + doubling slope + 95% CI."""
    b_bins = b_payload.get("long_32k_4k_bins")
    c_bins = c_payload.get("long_32k_4k_bins")
    ratios: list[float] = []
    slopes: list[float] = []

    if isinstance(b_bins, dict) and isinstance(c_bins, dict) and b_bins and c_bins:
        shared_ids = sorted(set(b_bins.keys()) & set(c_bins.keys()))
        # Filter out calib_trap rows if row_ids is available
        rids = b_payload.get("row_ids")
        ranked_id_set = (
            {rids[i] for i, ok in enumerate(ranked_mask) if ok}
            if isinstance(rids, list) and len(rids) == len(ranked_mask)
            else None
        )
        for rid in shared_ids:
            if ranked_id_set is not None and rid not in ranked_id_set:
                continue
            bb = b_bins[rid]
            cb = c_bins[rid]
            if not (isinstance(bb, list) and isinstance(cb, list) and len(bb) >= 3 and len(cb) >= 3):
                continue
            if bb[0] is None or cb[0] is None:
                continue
            b_late = [float(v) for v in bb[2:] if v is not None]
            c_late = [float(v) for v in cb[2:] if v is not None]
            if not b_late or not c_late:
                continue
            b0, c0 = float(bb[0]), float(cb[0])
            b8, c8 = float(np.mean(b_late)), float(np.mean(c_late))
            r_val = ((c8 + _LOG_RATIO_EPS) / (b8 + _LOG_RATIO_EPS)) / ((c0 + _LOG_RATIO_EPS) / (b0 + _LOG_RATIO_EPS)) - 1.0
            ratios.append(float(r_val))

            slope = compute_beta_ctx(c0, c8, b0, b8, cb, bb)["beta_ctx_doubling"]
            if slope is not None:
                slopes.append(slope)

    # Fallback: use pos_bucket_kl on long_32k rows (8192_plus vs 0_512 + 512_2048)
    if not ratios and row_slices is not None:
        pb_b = b_payload.get("pos_bucket_kl") or {}
        pb_c = c_payload.get("pos_bucket_kl") or {}
        pb_rows = b_payload.get("pos_bucket_rows") or {}
        pb_toks = b_payload.get("pos_bucket_tokens") or {}
        if "8192_plus" in pb_b and "8192_plus" in pb_c and "8192_plus" in pb_rows:
            def _row_map(pb_dict: dict[str, Any], bname: str) -> dict[int, float]:
                if bname not in pb_dict or bname not in pb_rows:
                    return {}
                return {int(r): float(v) for r, v in zip(pb_rows[bname], pb_dict[bname])}

            b8_m, c8_m = _row_map(pb_b, "8192_plus"), _row_map(pb_c, "8192_plus")
            b0_m, c0_m = _row_map(pb_b, "0_512"), _row_map(pb_c, "0_512")
            b1_m, c1_m = _row_map(pb_b, "512_2048"), _row_map(pb_c, "512_2048")
            t0_m = _row_map(pb_toks, "0_512")
            t1_m = _row_map(pb_toks, "512_2048")
            for r in sorted(set(b8_m) & set(c8_m)):
                if r >= len(ranked_mask) or not ranked_mask[r] or row_slices[r] != "long_32k":
                    continue
                b_num = (b0_m.get(r, 0.0) * t0_m.get(r, 0.0)) + (b1_m.get(r, 0.0) * t1_m.get(r, 0.0))
                c_num = (c0_m.get(r, 0.0) * t0_m.get(r, 0.0)) + (c1_m.get(r, 0.0) * t1_m.get(r, 0.0))
                t_den = t0_m.get(r, 0.0) + t1_m.get(r, 0.0)
                if t_den <= 0.0:
                    continue
                b0, c0 = b_num / t_den, c_num / t_den
                b8, c8 = b8_m[r], c8_m[r]
                r_val = ((c8 + _LOG_RATIO_EPS) / (b8 + _LOG_RATIO_EPS)) / ((c0 + _LOG_RATIO_EPS) / (b0 + _LOG_RATIO_EPS)) - 1.0
                ratios.append(float(r_val))

    if not ratios:
        return None

    arr = np.asarray(ratios, dtype=np.float64)
    mean_r = float(arr.mean())
    if len(arr) >= 2:
        rng = np.random.default_rng(seed + 1701)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        b_means = arr[idx].mean(axis=1)
        lo, hi = np.quantile(b_means, [0.025, 0.975])
        ci_r = [float(lo), float(hi)]
    else:
        ci_r = None

    if ci_r is None:
        status = "INSUFFICIENT"
    elif ci_r[0] > 0.05:
        status = "REGRESSED"
    elif ci_r[1] < -0.05:
        status = "IMPROVED"
    else:
        status = "OK"

    doubling_slope = float(np.mean(slopes)) if slopes else None
    return {
        "n_rows": int(len(arr)),
        "ratio": mean_r,
        "ci95_ratio": ci_r,
        "doubling_slope": doubling_slope,
        "status": status,
    }


def _compute_paired_diagnostics(
    b_payload: dict[str, Any] | None,
    c_payload: dict[str, Any] | None,
    *,
    ranked_mask: np.ndarray,
    w_ranked: np.ndarray,
    strata_ranked: list[str] | None,
    row_slices: list[str] | None,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if not isinstance(b_payload, dict) or not isinstance(c_payload, dict):
        return {}
    _validate_diagnostic_kl(b_payload)
    _validate_diagnostic_kl(c_payload)
    out: dict[str, Any] = {}
    n_total = len(ranked_mask)

    per_row_specs: tuple[tuple[str, str, str | None], ...] = (
        ("cliff_rate_1", "row_cliff_1", None),
        ("cliff_rate_2", "row_cliff_2", None),
        ("tail_kl_1", "row_tail_kl_1", None),
        ("control_kl", "row_control_kl", "row_control_tokens"),
        ("top1_match_rate", "row_top1_match", None),
        ("flip_regret", "row_flip_regret", None),
        ("hard_flip_05", "row_hard_flip_05", None),
        ("reverse_kl", "row_reverse_kl", None),
        ("entropy_delta", "row_entropy_delta", None),
    )

    for idx_m, (name, key, wt_key) in enumerate(per_row_specs):
        bv = b_payload.get(key)
        cv = c_payload.get(key)
        if not (isinstance(bv, list) and isinstance(cv, list) and len(bv) == n_total and len(cv) == n_total):
            continue
        if wt_key is not None:
            bw_raw = b_payload.get(wt_key)
            cw_raw = c_payload.get(wt_key)
            if not (isinstance(bw_raw, list) and len(bw_raw) == n_total):
                continue
            valid_idx = [
                i for i in range(n_total)
                if ranked_mask[i] and bv[i] is not None and cv[i] is not None and float(bw_raw[i]) > 0.0
                and (cw_raw is None or float(cw_raw[i]) > 0.0)
            ]
            if not valid_idx:
                continue
            b_arr = np.array([float(bv[i]) for i in valid_idx], dtype=np.float64)
            c_arr = np.array([float(cv[i]) for i in valid_idx], dtype=np.float64)
            w_arr = np.array([float(bw_raw[i]) for i in valid_idx], dtype=np.float64)
            st_arr = [strata_ranked[k] for k, orig in enumerate(np.flatnonzero(ranked_mask)) if orig in set(valid_idx)] if strata_ranked else None
            if st_arr is not None and len(st_arr) != len(valid_idx):
                st_arr = None
        else:
            valid_pos = [
                (k, i) for k, i in enumerate(np.flatnonzero(ranked_mask))
                if bv[i] is not None and cv[i] is not None
            ]
            if not valid_pos:
                continue
            b_arr = np.array([float(bv[i]) for _, i in valid_pos], dtype=np.float64)
            c_arr = np.array([float(cv[i]) for _, i in valid_pos], dtype=np.float64)
            w_arr = np.array([float(w_ranked[k]) for k, _ in valid_pos], dtype=np.float64)
            st_arr = [strata_ranked[k] for k, _ in valid_pos] if strata_ranked is not None else None

        if bool(np.all(np.isfinite(b_arr))) and bool(np.all(np.isfinite(c_arr))):
            out[name] = _bootstrap_paired_ci(
                b_arr,
                c_arr,
                row_tokens=w_arr,
                strata=st_arr,
                n_boot=n_boot,
                seed=seed + 1501 + idx_m,
                signed=name == "entropy_delta",
            )

    # Only a global token tail is sufficient. Row tail means cannot recover it.
    if all(p.get("cvar5_kl") is not None for p in (b_payload, c_payload)):
        b, c = _validate_finite_1d([b_payload["cvar5_kl"], c_payload["cvar5_kl"]], "cvar5_kl")
        out["cvar5_kl"] = {"base_mean": float(b), "cand_mean": float(c), "delta_abs": float(c-b),
                           "delta_rel_pct": float(100*(c-b)/b) if b > 0 else None, "ci95_abs": None}

    def locked(p):
        vals = p.get("conf_bucket_kl", {}).get("locked", [])
        rows = p.get("conf_bucket_rows", {}).get("locked", [])
        counts = p.get("conf_bucket_tokens", {}).get("locked", [])
        if (len(vals) != len(rows) or len(rows) != len(counts) or len(set(rows)) != len(rows)
                or any(not isinstance(i, int) or not 0 <= i < n_total for i in rows)):
            raise ValueError("Invalid locked confidence row IDs")
        return {i: (v, w) for i, v, w in zip(rows, vals, counts) if ranked_mask[i]}

    bl, cl = locked(b_payload), locked(c_payload)
    if bl and cl:
        if bl.keys() != cl.keys() or any(bl[i][1] != cl[i][1] for i in bl):
            raise ValueError("Mismatched locked confidence rows or counts")
        out["locked_kl"] = _bootstrap_paired_ci(
            [bl[i][0] for i in bl], [cl[i][0] for i in bl], row_tokens=[bl[i][1] for i in bl],
            n_boot=n_boot, seed=seed + 1601,
        )

    # kl_irrev paired delta via optimal-temperature decomposition
    req_temp = ("row_teacher_entropy", "row_ep_q", "row_lse_grid")
    if all(isinstance(b_payload.get(k), list) and isinstance(c_payload.get(k), list) for k in req_temp):
        b_kl = np.asarray(b_payload["row_kl"], dtype=np.float64)[ranked_mask]
        c_kl = np.asarray(c_payload["row_kl"], dtype=np.float64)[ranked_mask]
        b_hp = np.asarray(b_payload["row_teacher_entropy"], dtype=np.float64)[ranked_mask]
        c_hp = np.asarray(c_payload["row_teacher_entropy"], dtype=np.float64)[ranked_mask]
        b_ep = np.asarray(b_payload["row_ep_q"], dtype=np.float64)[ranked_mask]
        c_ep = np.asarray(c_payload["row_ep_q"], dtype=np.float64)[ranked_mask]
        b_lse = np.asarray(b_payload["row_lse_grid"], dtype=np.float64)[ranked_mask]
        c_lse = np.asarray(c_payload["row_lse_grid"], dtype=np.float64)[ranked_mask]
        if len(b_kl) > 0 and b_lse.ndim == 2 and c_lse.ndim == 2:
            wt_sum = float(w_ranked.sum())
            b_est = _beta_estimate(
                float((b_kl * w_ranked).sum() / wt_sum),
                float((b_hp * w_ranked).sum() / wt_sum),
                float((b_ep * w_ranked).sum() / wt_sum),
                (b_lse * w_ranked[:, None]).sum(axis=0) / wt_sum,
            )
            c_est = _beta_estimate(
                float((c_kl * w_ranked).sum() / wt_sum),
                float((c_hp * w_ranked).sum() / wt_sum),
                float((c_ep * w_ranked).sum() / wt_sum),
                (c_lse * w_ranked[:, None]).sum(axis=0) / wt_sum,
            )
            b_irrev, c_irrev = b_est["kl_irrev"], c_est["kl_irrev"]
            # Paired row-bootstrap of kl_irrev delta (using capped resamples for fast runtime)
            nb_t = min(n_boot, 1000)
            if len(b_kl) >= 2:
                rng_t = np.random.default_rng(seed + 1651)
                boot_d = np.empty(nb_t, dtype=np.float64)
                n_r = len(b_kl)
                for bi in range(nb_t):
                    ii = rng_t.integers(0, n_r, size=n_r)
                    wb = w_ranked[ii]
                    wbs = float(wb.sum())
                    _, bi_irr, _ = _solve_beta_star_from_means(
                        float((b_kl[ii] * wb).sum() / wbs),
                        float((b_hp[ii] * wb).sum() / wbs),
                        float((b_ep[ii] * wb).sum() / wbs),
                        (b_lse[ii] * wb[:, None]).sum(axis=0) / wbs,
                    )
                    _, ci_irr, _ = _solve_beta_star_from_means(
                        float((c_kl[ii] * wb).sum() / wbs),
                        float((c_hp[ii] * wb).sum() / wbs),
                        float((c_ep[ii] * wb).sum() / wbs),
                        (c_lse[ii] * wb[:, None]).sum(axis=0) / wbs,
                    )
                    boot_d[bi] = ci_irr - bi_irr
                ilo, ihi = np.quantile(boot_d, [0.025, 0.975])
                ci_irrev = [float(ilo), float(ihi)]
            else:
                ci_irrev = None
            d_irrev = c_irrev - b_irrev
            out["kl_irrev"] = {
                "beta_method": "spline_estimate",
                "base_bounds": b_est["kl_irrev_bounds"],
                "cand_bounds": c_est["kl_irrev_bounds"],
                "delta_error_bound": b_est["kl_irrev_error_bound"] + c_est["kl_irrev_error_bound"],
                "base_mean": b_irrev,
                "cand_mean": c_irrev,
                "delta_abs": d_irrev,
                "delta_rel_pct": (100.0 * d_irrev / b_irrev) if b_irrev > _ZERO_BASE_EPS else 0.0,
                "ci95_abs": ci_irrev,
                "base_beta_star": b_est["beta_star"],
                "cand_beta_star": c_est["beta_star"],
                "base_kl_scale": b_est["kl_scale"],
                "cand_kl_scale": c_est["kl_scale"],
            }

    # beta_ctx within-doc paired context drift
    beta_ctx = _compute_paired_beta_ctx(
        b_payload,
        c_payload,
        ranked_mask=ranked_mask,
        row_slices=row_slices,
        n_boot=n_boot,
        seed=seed,
    )
    if beta_ctx is not None:
        out["beta_ctx"] = beta_ctx

    return out


# ---------------------------------------------------------------------------
# Main paired comparator
# ---------------------------------------------------------------------------


def compare_paired_rows(
    *,
    baseline_row_kl: np.ndarray,
    candidate_row_kl: np.ndarray,
    row_domains: list[str],
    row_tokens: np.ndarray | None = None,
    row_tiers: list[str] | None = None,
    row_slices: list[str] | None = None,
    pos_bucket_kl_base: dict[str, np.ndarray] | None = None,
    pos_bucket_kl_cand: dict[str, np.ndarray] | None = None,
    pos_bucket_tokens: dict[str, np.ndarray] | None = None,
    pos_bucket_rows: dict[str, list[int]] | None = None,
    baseline_payload: dict[str, Any] | None = None,
    candidate_payload: dict[str, Any] | None = None,
    n_boot: int = 10_000,
    seed: int = 20261216,
    regression_rel_tol_pct: float = 0.5,
    regression_abs_tol: float = 0.0005,
    improvement_abs_tol: float = 0.0,
    require_full_release: bool = False,
    benchmax_did_rel_tol_pct: float = 2.5,
    benchmax_did_abs_tol: float = 0.001,
    fail_on_benchmax: bool = True,
) -> dict[str, Any]:
    """Compare paired baseline vs candidate per-row KL across domains, tiers, slices, and position buckets.

    Verdict rules (QuantMark v1.0):
      - `calib_trap` rows are strictly quarantined from ranked macro/domain/tier/slice/pos metrics.
      - Standard `2K` rows and `long_32k` rows are decoupled in `by_domain` / `macro_*` and
        stratified by `(domain, length_band)` in `overall_paired_rows`, `by_tier`, `by_slice`,
        and `by_pos_bucket`.
      - REJECT if ANY primary scope (`macro_all`, `macro_core`, `macro_canary`, `tier:*`, `slice:*`)
        or Holm-Bonferroni family-corrected scope (`domain:*`, `pos_bucket:*`) triggers a
        statistically significant regression (ci95_abs[0] > regression_abs_tol AND
        ci95_rel_excess_lo > 0.0), OR if `fail_on_benchmax` is True and `benchmax_alarm.status == "ALARM"`.
      - PASS if `macro_all.ci95_abs[1] < -improvement_abs_tol` AND (when `macro_core` is present)
        `macro_core.ci95_abs[1] < 0.0` AND zero regression triggers fired.
      - INCONCLUSIVE otherwise.
    """
    base_all = _validate_finite_1d(baseline_row_kl, "baseline_row_kl")
    cand_all = _validate_finite_1d(candidate_row_kl, "candidate_row_kl")
    if base_all.shape != cand_all.shape or len(base_all) != len(row_domains):
        raise ValueError("Mismatched lengths between baseline_row_kl, candidate_row_kl, and row_domains")
    n_all = len(base_all)
    w_all = _validate_weights(row_tokens, n_all)
    if row_tiers is not None and len(row_tiers) != n_all:
        raise ValueError(f"row_tiers length {len(row_tiers)} != {n_all}")
    if row_slices is not None and len(row_slices) != n_all:
        raise ValueError(f"row_slices length {len(row_slices)} != {n_all}")

    # Quarantine `calib_trap` from all ranked statistics
    if row_tiers is not None:
        ranked_mask = np.array([t != "calib_trap" for t in row_tiers], dtype=np.bool_)
        trap_mask = np.array([t == "calib_trap" for t in row_tiers], dtype=np.bool_)
    else:
        ranked_mask = np.ones(n_all, dtype=np.bool_)
        trap_mask = np.zeros(n_all, dtype=np.bool_)

    if not bool(ranked_mask.any()):
        raise ValueError("No ranked (non-calib_trap) rows available for comparison")

    base = base_all[ranked_mask]
    cand = cand_all[ranked_mask]
    w = w_all[ranked_mask]
    doms = [d for d, ok in zip(row_domains, ranked_mask) if ok]
    tiers = [t for t, ok in zip(row_tiers, ranked_mask) if ok] if row_tiers is not None else None
    slices_r = [s for s, ok in zip(row_slices, ranked_mask) if ok] if row_slices is not None else None
    n = len(base)
    bands = [_length_band(s) for s in slices_r] if slices_r is not None else ["std_2k"] * n
    row_strata = [f"{d}:{b}" for d, b in zip(doms, bands)]

    overall_paired = _bootstrap_paired_ci(
        base,
        cand,
        row_tokens=w,
        strata=row_strata if slices_r is not None else None,
        n_boot=n_boot,
        seed=seed,
        regression_rel_tol_pct=regression_rel_tol_pct,
        regression_abs_tol=regression_abs_tol,
    )

    by_domain: dict[str, dict[str, Any]] = {}
    by_domain_standard: dict[str, dict[str, Any]] = {}
    by_domain_long_32k: dict[str, dict[str, Any]] = {}
    domain_triples: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    std_mask = np.array([b == "std_2k" for b in bands], dtype=np.bool_)
    long_mask = np.array([b == "long_32k" for b in bands], dtype=np.bool_)

    for i, dom in enumerate(sorted(set(doms))):
        dmask = np.array([d == dom for d in doms], dtype=np.bool_)
        sm_d = dmask & std_mask
        lm_d = dmask & long_mask

        if bool(sm_d.any()):
            b_s, c_s, w_s = base[sm_d], cand[sm_d], w[sm_d]
            st_std = _bootstrap_paired_ci(
                b_s,
                c_s,
                row_tokens=w_s,
                n_boot=n_boot,
                seed=seed + 101 + i,
                regression_rel_tol_pct=regression_rel_tol_pct,
                regression_abs_tol=regression_abs_tol,
            )
            st_std["is_canary"] = dom in CANARY_DOMAINS
            by_domain_standard[dom] = st_std

        if bool(lm_d.any()):
            b_l, c_l, w_l = base[lm_d], cand[lm_d], w[lm_d]
            st_long = _bootstrap_paired_ci(
                b_l,
                c_l,
                row_tokens=w_l,
                n_boot=n_boot,
                seed=seed + 151 + i,
                regression_rel_tol_pct=regression_rel_tol_pct,
                regression_abs_tol=regression_abs_tol,
            )
            st_long["is_canary"] = dom in CANARY_DOMAINS
            by_domain_long_32k[dom] = st_long

        if dom in by_domain_standard:
            by_domain[dom] = by_domain_standard[dom]
            domain_triples[dom] = (base[sm_d], cand[sm_d], w[sm_d])
        else:
            by_domain[dom] = by_domain_long_32k[dom]
            domain_triples[dom] = (base[lm_d], cand[lm_d], w[lm_d])

    macro_all = _stratified_macro_bootstrap(
        domain_triples,
        n_boot=n_boot,
        seed=seed + 1,
        regression_rel_tol_pct=regression_rel_tol_pct,
        regression_abs_tol=regression_abs_tol,
    )
    core_triples = {k: v for k, v in domain_triples.items() if k not in CANARY_DOMAINS}
    canary_triples = {k: v for k, v in domain_triples.items() if k in CANARY_DOMAINS}
    macro_core = (
        _stratified_macro_bootstrap(
            core_triples,
            n_boot=n_boot,
            seed=seed + 2,
            regression_rel_tol_pct=regression_rel_tol_pct,
            regression_abs_tol=regression_abs_tol,
        )
        if core_triples
        else {}
    )
    macro_canary = (
        _stratified_macro_bootstrap(
            canary_triples,
            n_boot=n_boot,
            seed=seed + 3,
            regression_rel_tol_pct=regression_rel_tol_pct,
            regression_abs_tol=regression_abs_tol,
        )
        if canary_triples
        else {}
    )
    macro_geomean = _stratified_geomean_bootstrap(domain_triples, n_boot=n_boot, seed=seed + 4)

    by_tier: dict[str, dict[str, Any]] = {}
    if tiers is not None:
        for i, tier in enumerate(sorted(set(tiers))):
            mask = np.array([t == tier for t in tiers], dtype=np.bool_)
            t_strata = [s for s, m in zip(row_strata, mask) if m] if slices_r is not None else None
            by_tier[tier] = _bootstrap_paired_ci(
                base[mask],
                cand[mask],
                row_tokens=w[mask],
                strata=t_strata,
                n_boot=n_boot,
                seed=seed + 201 + i,
                regression_rel_tol_pct=regression_rel_tol_pct,
                regression_abs_tol=regression_abs_tol,
            )

    calib_trap_stats: dict[str, Any] | None = None
    if bool(trap_mask.any()):
        calib_trap_stats = _bootstrap_paired_ci(
            base_all[trap_mask],
            cand_all[trap_mask],
            row_tokens=w_all[trap_mask],
            n_boot=n_boot,
            seed=seed + 251,
            regression_rel_tol_pct=regression_rel_tol_pct,
            regression_abs_tol=regression_abs_tol,
        )

    by_slice: dict[str, dict[str, Any]] = {}
    if slices_r is not None:
        for i, sl in enumerate(sorted(set(slices_r))):
            mask = np.array([s == sl for s in slices_r], dtype=np.bool_)
            sl_strata = [d for d, m in zip(doms, mask) if m]
            by_slice[sl] = _bootstrap_paired_ci(
                base[mask],
                cand[mask],
                row_tokens=w[mask],
                strata=sl_strata,
                n_boot=n_boot,
                seed=seed + 301 + i,
                regression_rel_tol_pct=regression_rel_tol_pct,
                regression_abs_tol=regression_abs_tol,
            )

    by_pos_bucket: dict[str, dict[str, Any]] = {}
    if pos_bucket_kl_base is not None or pos_bucket_kl_cand is not None:
        pb_b = pos_bucket_kl_base or {}
        pb_c = pos_bucket_kl_cand or {}
        if set(pb_b.keys()) != set(pb_c.keys()):
            raise ValueError(f"Position bucket keys differ between baseline and candidate: {sorted(pb_b)} vs {sorted(pb_c)}")
        for i, bname in enumerate(POS_BUCKET_NAMES):
            if bname in pb_b:
                vb = np.asarray(pb_b[bname], dtype=np.float64)
                vc = np.asarray(pb_c[bname], dtype=np.float64)
                bw = np.asarray(pos_bucket_tokens[bname], dtype=np.float64) if (pos_bucket_tokens and bname in pos_bucket_tokens) else None
                b_strata: list[str] | None = None
                if pos_bucket_rows is not None and bname in pos_bucket_rows:
                    r_indices = pos_bucket_rows[bname]
                    keep = [k for k, r in enumerate(r_indices) if 0 <= r < n_all and ranked_mask[r]]
                    if not keep:
                        continue
                    vb = vb[keep]
                    vc = vc[keep]
                    if bw is not None:
                        bw = bw[keep]
                    b_strata = [
                        f"{row_domains[r_indices[k]]}:{_length_band(row_slices[r_indices[k]] if row_slices else None)}"
                        for k in keep
                    ]
                elif len(vb) == n_all and bool(trap_mask.any()):
                    vb = vb[ranked_mask]
                    vc = vc[ranked_mask]
                    if bw is not None:
                        bw = bw[ranked_mask]
                    b_strata = row_strata if slices_r is not None else None
                elif len(vb) == n and slices_r is not None:
                    b_strata = row_strata
                by_pos_bucket[bname] = _bootstrap_paired_ci(
                    vb,
                    vc,
                    row_tokens=bw,
                    strata=b_strata,
                    n_boot=n_boot,
                    seed=seed + 401 + i,
                    regression_rel_tol_pct=regression_rel_tol_pct,
                    regression_abs_tol=regression_abs_tol,
                )

    if require_full_release:
        if not baseline_payload or not candidate_payload:
            raise ValueError("Full release requires both scorecards with teacher provenance")
        _assert_aligned_inputs(baseline_payload, candidate_payload, require_full_release=True)
        coverage = release_completeness(doms, tiers or [], slices_r or [], int(w.sum()), by_pos_bucket)
        coverage_errs = coverage["errors"]
        if row_tokens is None or pos_bucket_tokens is None:
            coverage_errs.append("missing row_tokens or pos_bucket_tokens weights")
        if coverage_errs:
            raise ValueError("Full-release coverage check failed: " + "; ".join(coverage_errs))

    # Primary regression checks + Holm-Bonferroni FWER control on domain & pos-bucket families
    regressions: list[dict[str, Any]] = []
    advisory_warnings: list[dict[str, Any]] = []

    def _check_primary_reg(scope: str, stats: dict[str, Any]) -> None:
        if not stats or "ci95_abs" not in stats or stats.get("insufficient_n"):
            return
        abs_lo = float(stats["ci95_abs"][0])
        excess_lo = stats.get("ci95_rel_excess_lo")
        if excess_lo is None:
            base_val = float(stats.get("base_mean", stats.get("base_macro_kl", 0.0)))
            excess_lo = abs_lo - (regression_rel_tol_pct / 100.0) * base_val
        if abs_lo > regression_abs_tol and float(excess_lo) > 0.0:
            target = regressions if stats.get("p_reg", 1.) <= .025 else advisory_warnings
            target.append({
                "scope": scope,
                "delta_abs": stats["delta_abs"],
                "delta_rel_pct": stats["delta_rel_pct"],
                "ci95_abs": stats["ci95_abs"],
                "ci95_rel_pct": stats["ci95_rel_pct"],
                "ci95_rel_excess_lo": float(excess_lo),
                "p_reg": float(stats.get("p_reg", 0.0)),
            })

    _check_primary_reg("macro_all", macro_all)
    if macro_core:
        _check_primary_reg("macro_core", macro_core)
    if macro_canary:
        _check_primary_reg("macro_canary", macro_canary)
    for tier in sorted(by_tier):
        _check_primary_reg(f"tier:{tier}", by_tier[tier])
    for sl in sorted(by_slice):
        _check_primary_reg(f"slice:{sl}", by_slice[sl])

    dom_reg, dom_adv = _apply_holm_bonferroni(
        [(f"domain:{dom}", by_domain[dom]) for dom in sorted(by_domain)],
        regression_abs_tol=regression_abs_tol,
        regression_rel_tol_pct=regression_rel_tol_pct,
        alpha_fwer=0.025,
    )
    regressions.extend(dom_reg)
    advisory_warnings.extend(dom_adv)

    pb_reg, pb_adv = _apply_holm_bonferroni(
        [(f"pos_bucket:{bname}", by_pos_bucket[bname]) for bname in POS_BUCKET_NAMES if bname in by_pos_bucket],
        regression_abs_tol=regression_abs_tol,
        regression_rel_tol_pct=regression_rel_tol_pct,
        alpha_fwer=0.025,
    )
    regressions.extend(pb_reg)
    advisory_warnings.extend(pb_adv)

    macro_ci_hi = macro_all["ci95_abs"][1] if macro_all.get("ci95_abs") else float("nan")
    macro_ci_lo = macro_all["ci95_abs"][0] if macro_all.get("ci95_abs") else float("nan")
    core_ci_hi = (
        macro_core["ci95_abs"][1]
        if (macro_core and macro_core.get("ci95_abs"))
        else (float("nan") if macro_core else -1.0)  # no core domains present (e.g., canary-only subset)
    )
    core_improved = not math.isnan(core_ci_hi) and core_ci_hi < 0.0

    if regressions:
        verdict = "REJECT"
        verdict_reason = (
            f"Detected {len(regressions)} significant regression(s): "
            + ", ".join(
                f"{r['scope']} ({r['delta_abs']:+.5f} nats / {r['delta_rel_pct']:+.2f}%)"
                for r in regressions
            )
        )
    elif macro_all.get("insufficient_n") or (macro_core and macro_core.get("insufficient_n")):
        verdict = "INCONCLUSIVE"
        verdict_reason = "Insufficient rows for a macro confidence interval."
    elif any(a.get("insufficient_resolution", n_boot < 39) for a in advisory_warnings):
        verdict = "INCONCLUSIVE"
        verdict_reason = "Insufficient bootstrap resolution for the regression significance threshold."
    elif not math.isnan(macro_ci_hi) and macro_ci_hi < -improvement_abs_tol and core_improved:
        verdict = "PASS"
        verdict_reason = (
            f"Macro KL improved {macro_all['delta_rel_pct']:+.2f}% "
            f"(95% CI [{macro_all['ci95_rel_pct'][0]:+.2f}%, {macro_all['ci95_rel_pct'][1]:+.2f}%]) "
            "with core improvement and 0 domain/tier/slice/position regressions."
        )
    else:
        verdict = "INCONCLUSIVE"
        rel_lo, rel_hi = macro_all.get("ci95_rel_pct", [float("nan"), float("nan")])
        if not math.isnan(macro_ci_hi) and macro_ci_hi < -improvement_abs_tol and not core_improved:
            verdict_reason = (
                f"Macro KL improved ({macro_all['delta_rel_pct']:+.2f}%) but core domains did not reach "
                f"significance (macro_core 95% CI [{macro_core['ci95_abs'][0]:+.5f}, {macro_core['ci95_abs'][1]:+.5f}])."
            )
        elif macro_ci_lo > 0.0:
            verdict_reason = (
                f"Macro KL increased below regression threshold "
                f"(95% CI [{rel_lo:+.2f}%, {rel_hi:+.2f}%], abs [{macro_ci_lo:+.5f}, {macro_ci_hi:+.5f}]) "
                "with 0 thresholded regressions."
            )
        elif macro_ci_hi < 0.0:
            verdict_reason = (
                f"Macro KL improved below improvement threshold "
                f"(95% CI [{rel_lo:+.2f}%, {rel_hi:+.2f}%], abs [{macro_ci_lo:+.5f}, {macro_ci_hi:+.5f}]) "
                "with 0 significant regressions."
            )
        else:
            verdict_reason = (
                f"Macro KL 95% CI spans 0 ([{rel_lo:+.2f}%, {rel_hi:+.2f}%]) "
                "with 0 significant regressions."
            )

    benchmax_alarm = analyze_paired_benchmax(
        baseline_row_kl=base_all,
        candidate_row_kl=cand_all,
        row_domains=row_domains,
        row_tiers=row_tiers,
        row_tokens=w_all,
        row_slices=row_slices,
        n_boot=n_boot,
        seed=seed,
        did_rel_threshold_pct=benchmax_did_rel_tol_pct,
        did_abs_threshold=benchmax_did_abs_tol,
    )

    if fail_on_benchmax and benchmax_alarm.get("status") == "ALARM" and verdict != "REJECT":
        verdict = "REJECT"
        verdict_reason = f"BENCHMAX ALARM: {benchmax_alarm['reason']}"

    paired_diagnostics = _compute_paired_diagnostics(
        baseline_payload,
        candidate_payload,
        ranked_mask=ranked_mask,
        w_ranked=w,
        strata_ranked=row_strata if slices_r is not None else None,
        row_slices=row_slices,
        n_boot=n_boot,
        seed=seed,
    )

    res: dict[str, Any] = {
        "corpus_version": CORPUS_VERSION,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "bootstrap_resamples": n_boot,
        "seed": seed,
        "thresholds": {
            "regression_rel_tol_pct": regression_rel_tol_pct,
            "regression_abs_tol": regression_abs_tol,
            "improvement_abs_tol": improvement_abs_tol,
            "benchmax_did_rel_tol_pct": benchmax_did_rel_tol_pct,
            "benchmax_did_abs_tol": benchmax_did_abs_tol,
            "fail_on_benchmax": fail_on_benchmax,
        },
        "baseline_meta": _extract_arm_meta(baseline_payload, "baseline"),
        "candidate_meta": _extract_arm_meta(candidate_payload, "candidate"),
        "component_map_diffs": _compute_component_map_diffs(baseline_payload, candidate_payload),
        "regressions": regressions,
        "advisory_warnings": advisory_warnings,
        "benchmax_alarm": benchmax_alarm,
        "macro_all": macro_all,
        "macro_core": macro_core,
        "macro_canary": macro_canary,
        "macro_geomean": macro_geomean,
        "overall_paired_rows": overall_paired,
        "by_domain": by_domain,
        "by_domain_standard": by_domain_standard,
        "by_domain_long_32k": by_domain_long_32k,
        "by_tier": by_tier,
        "by_slice": by_slice,
        "by_pos_bucket": by_pos_bucket,
        "paired_diagnostics": paired_diagnostics,
    }
    if calib_trap_stats is not None:
        res["calib_trap"] = calib_trap_stats
    return res


# ---------------------------------------------------------------------------
# Input loading, alignment, and cryptographic packed-dir binding
# ---------------------------------------------------------------------------


def _decode_str_array(arr: np.ndarray) -> list[str]:
    out: list[str] = []
    for x in arr.tolist():
        if isinstance(x, bytes):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out


def _validate_hex64(val: Any, name: str) -> str:
    if not isinstance(val, str) or not _HEX64_RE.fullmatch(val):
        raise ValueError(f"{name} must be a 64-char lowercase hex SHA-256 string, got {val!r}")
    return val


def _validate_unique_row_ids(row_ids: Any, n: int, src: str) -> list[Any]:
    if not isinstance(row_ids, list) or len(row_ids) != n:
        raise ValueError(f"{src}: row_ids must be a list of length {n}")
    if len(set(row_ids)) != n:
        raise ValueError(f"{src}: row_ids contains duplicate identifiers")
    return row_ids


def _validate_pos_bucket_consistency(
    *,
    row_kl: np.ndarray,
    row_tokens: np.ndarray | None,
    pos_bucket_kl: dict[str, Any],
    pos_bucket_rows: dict[str, Any] | None,
    pos_bucket_tokens: dict[str, Any] | None,
    src: str,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    """Fail closed if per-bucket KL scores disagree with per-row KL or token totals."""
    n = len(row_kl)
    if (pos_bucket_rows is None) != (pos_bucket_tokens is None):
        raise ValueError(f"{src}: pos_bucket_rows and pos_bucket_tokens must either both be provided or both omitted")

    if pos_bucket_rows is not None and pos_bucket_tokens is not None:
        row_num = np.zeros(n, dtype=np.float64)
        row_den = np.zeros(n, dtype=np.float64)
        for bname, vals in pos_bucket_kl.items():
            v_arr = np.asarray(vals, dtype=np.float64)
            r_arr = np.asarray(pos_bucket_rows[bname], dtype=np.int64)
            t_arr = np.asarray(pos_bucket_tokens[bname], dtype=np.float64)
            row_num[r_arr] += v_arr * t_arr
            row_den[r_arr] += t_arr
        uncovered = np.flatnonzero(row_den <= 0.0)
        if len(uncovered) > 0:
            raise ValueError(
                f"{src}: {len(uncovered)} row(s) have 0 tokens covered across pos_bucket_kl (first row {int(uncovered[0])})"
            )
        if row_tokens is not None:
            bad_tok = np.flatnonzero(np.abs(row_den - row_tokens) > 1e-6)
            if len(bad_tok) > 0:
                i0 = int(bad_tok[0])
                raise ValueError(
                    f"{src}: sum(pos_bucket_tokens) ({row_den[i0]:.6g}) != row_tokens ({row_tokens[i0]:.6g}) "
                    f"on {len(bad_tok)} row(s) (first row {i0})"
                )
        recon = row_num / row_den
        tol = atol + rtol * np.maximum(np.abs(row_kl), np.abs(recon))
        bad_kl = np.flatnonzero(np.abs(recon - row_kl) > tol)
        if len(bad_kl) > 0:
            i0 = int(bad_kl[0])
            raise ValueError(
                f"{src}: weighted pos_bucket_kl mean ({recon[i0]:.8f}) disagrees with row_kl ({row_kl[i0]:.8f}) "
                f"on {len(bad_kl)} row(s) (first row {i0})"
            )
        return

    if pos_bucket_kl and all(len(v) == n for v in pos_bucket_kl.values()):
        mat = np.vstack([np.asarray(v, dtype=np.float64) for v in pos_bucket_kl.values()])
        lo = mat.min(axis=0)
        hi = mat.max(axis=0)
        tol = atol + rtol * np.maximum(np.abs(row_kl), np.maximum(np.abs(lo), np.abs(hi)))
        bad = np.flatnonzero((row_kl < lo - tol) | (row_kl > hi + tol))
        if len(bad) > 0:
            i0 = int(bad[0])
            raise ValueError(
                f"{src}: row_kl ({row_kl[i0]:.8f}) falls outside pos_bucket_kl range [{lo[i0]:.8f}, {hi[i0]:.8f}] "
                f"on {len(bad)} row(s) (first row {i0})"
            )


def _load_kl_input(path: Path) -> dict[str, Any]:
    """Load and validate per-row KL inputs from JSON or NPZ."""
    if path.suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict) or "row_kl" not in obj or "row_domains" not in obj:
            raise ValueError(f"{path}: JSON must contain 'row_kl' and 'row_domains'")
        if "scorecard_sha256" in obj and obj["scorecard_sha256"] != _canonical_json_sha256(obj):
            raise ValueError(f"{path}: scorecard_sha256 self-check failed")
        _validate_diagnostic_kl(obj)
        rkl = _validate_finite_1d(np.asarray(obj["row_kl"], dtype=np.float64), f"{path}:row_kl")
        n = len(rkl)
        if not isinstance(obj["row_domains"], list) or len(obj["row_domains"]) != n:
            raise ValueError(f"{path}: row_domains must be a list of length {n}")
        if "row_tokens" in obj and obj["row_tokens"] is not None:
            _validate_weights(np.asarray(obj["row_tokens"], dtype=np.float64), n, f"{path}:row_tokens")
        if "row_tiers" in obj and obj["row_tiers"] is not None:
            if not isinstance(obj["row_tiers"], list) or len(obj["row_tiers"]) != n:
                raise ValueError(f"{path}: row_tiers must be a list of length {n}")
        if "row_slices" in obj and obj["row_slices"] is not None:
            if not isinstance(obj["row_slices"], list) or len(obj["row_slices"]) != n:
                raise ValueError(f"{path}: row_slices must be a list of length {n}")
        if "row_ids" in obj and obj["row_ids"] is not None:
            _validate_unique_row_ids(obj["row_ids"], n, str(path))
        for hash_key in ("pack_sha256", "score_mask_sha256", "pos_buckets_sha256", "valid_mask_sha256", "scorecard_sha256"):
            if hash_key in obj and obj[hash_key] is not None:
                _validate_hex64(obj[hash_key], f"{path}:{hash_key}")

        if "score_mask" in obj and obj["score_mask"] is not None:
            sm = np.asarray(obj["score_mask"], dtype=np.bool_)
            if sm.ndim != 2 or sm.shape[0] != n or sm.shape[1] == 0:
                raise ValueError(f"{path}: score_mask must be a non-empty 2D bool array with {n} rows, got {sm.shape}")
            row_counts = sm.sum(axis=1)
            zero_rows = np.flatnonzero(row_counts == 0)
            if len(zero_rows) > 0:
                raise ValueError(f"{path}: {len(zero_rows)} row(s) have 0 scored tokens in raw score_mask")
            if obj.get("row_tokens") is not None and [int(x) for x in obj["row_tokens"]] != row_counts.astype(int).tolist():
                raise ValueError(f"{path}: row_tokens disagrees with raw score_mask row sums")
            sm_sha = hashlib.sha256(np.ascontiguousarray(sm).tobytes()).hexdigest()
            if obj.get("score_mask_sha256") is not None and obj["score_mask_sha256"] != sm_sha:
                raise ValueError(f"{path}: score_mask_sha256 disagrees with raw score_mask")
            obj["score_mask_sha256"] = sm_sha

        if "valid_mask" in obj and obj["valid_mask"] is not None:
            vm = np.asarray(obj["valid_mask"], dtype=np.bool_)
            if vm.ndim != 2 or vm.shape[0] != n or vm.shape[1] == 0:
                raise ValueError(f"{path}: valid_mask must be a non-empty 2D bool array with {n} rows, got {vm.shape}")
            if "score_mask" in obj and obj["score_mask"] is not None:
                sm = np.asarray(obj["score_mask"], dtype=np.bool_)
                if sm.shape != vm.shape or bool(np.any(sm & ~vm)):
                    raise ValueError(f"{path}: score_mask violates valid_mask")
            vm_sha = hashlib.sha256(np.ascontiguousarray(vm).tobytes()).hexdigest()
            if obj.get("valid_mask_sha256") is not None and obj["valid_mask_sha256"] != vm_sha:
                raise ValueError(f"{path}: valid_mask_sha256 disagrees with raw valid_mask")
            obj["valid_mask_sha256"] = vm_sha

        if "pos_buckets" in obj and obj["pos_buckets"] is not None:
            pb = np.asarray(obj["pos_buckets"], dtype=np.int8)
            if pb.ndim != 2 or pb.shape[0] != n or pb.shape[1] == 0:
                raise ValueError(f"{path}: pos_buckets must be a non-empty 2D array with {n} rows, got {pb.shape}")
            pb_sha = hashlib.sha256(np.ascontiguousarray(pb).tobytes()).hexdigest()
            if obj.get("pos_buckets_sha256") is not None and obj["pos_buckets_sha256"] != pb_sha:
                raise ValueError(f"{path}: pos_buckets_sha256 disagrees with raw pos_buckets")
            obj["pos_buckets_sha256"] = pb_sha

        if "pos_bucket_kl" in obj and obj["pos_bucket_kl"] is not None:
            pb_kl = obj["pos_bucket_kl"]
            if not isinstance(pb_kl, dict):
                raise ValueError(f"{path}: pos_bucket_kl must be a dict")
            unknown_b = [k for k in pb_kl if k not in POS_BUCKET_NAMES]
            if unknown_b:
                raise ValueError(f"{path}: unknown pos_bucket_kl keys: {unknown_b}")
            for bname, vals in pb_kl.items():
                _validate_finite_1d(np.asarray(vals, dtype=np.float64), f"{path}:pos_bucket_kl[{bname}]")
            if obj.get("pos_bucket_rows") is not None:
                pb_rows = obj["pos_bucket_rows"]
                if not isinstance(pb_rows, dict) or set(pb_rows.keys()) != set(pb_kl.keys()):
                    raise ValueError(f"{path}: pos_bucket_rows keys must match pos_bucket_kl")
                for bname, rlist in pb_rows.items():
                    if not isinstance(rlist, list) or len(rlist) != len(pb_kl[bname]):
                        raise ValueError(f"{path}: pos_bucket_rows[{bname}] length mismatch")
                    if len(set(rlist)) != len(rlist) or any((not isinstance(r, int) or r < 0 or r >= n) for r in rlist):
                        raise ValueError(f"{path}: pos_bucket_rows[{bname}] contains invalid or duplicate row indices")
            if obj.get("pos_bucket_tokens") is not None:
                pb_toks = obj["pos_bucket_tokens"]
                if not isinstance(pb_toks, dict) or set(pb_toks.keys()) != set(pb_kl.keys()):
                    raise ValueError(f"{path}: pos_bucket_tokens keys must match pos_bucket_kl")
                for bname, tlist in pb_toks.items():
                    _validate_weights(np.asarray(tlist, dtype=np.float64), len(pb_kl[bname]), f"{path}:pos_bucket_tokens[{bname}]")
            _validate_pos_bucket_consistency(
                row_kl=rkl,
                row_tokens=np.asarray(obj["row_tokens"], dtype=np.float64) if obj.get("row_tokens") is not None else None,
                pos_bucket_kl=pb_kl,
                pos_bucket_rows=obj.get("pos_bucket_rows"),
                pos_bucket_tokens=obj.get("pos_bucket_tokens"),
                src=str(path),
            )
        return obj

    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        for req_key in ("kl_per_pos", "score_mask", "domain_ids"):
            if req_key not in z:
                raise ValueError(f"{path}: missing required array '{req_key}'")
        kl_pos = np.asarray(z["kl_per_pos"], dtype=np.float64)
        sm = np.asarray(z["score_mask"], dtype=np.bool_)
        dom_ids = np.asarray(z["domain_ids"])
        if kl_pos.ndim != 2 or kl_pos.shape[0] == 0 or kl_pos.shape != sm.shape:
            raise ValueError(f"{path}: bad shapes kl_per_pos={kl_pos.shape} vs score_mask={sm.shape}")
        if dom_ids.ndim != 1 or len(dom_ids) != kl_pos.shape[0]:
            raise ValueError(f"{path}: domain_ids shape {dom_ids.shape} != ({kl_pos.shape[0]},)")
        row_counts = sm.sum(axis=1)
        zero_rows = np.flatnonzero(row_counts == 0)
        if len(zero_rows) > 0:
            raise ValueError(
                f"{path}: {len(zero_rows)} row(s) have 0 scored tokens in score_mask (first row {int(zero_rows[0])})"
            )
        if not bool(np.all(np.isfinite(kl_pos[sm]) & (kl_pos[sm] >= 0))):
            raise ValueError(f"{path}: negative or non-finite values in kl_per_pos where score_mask is True")

        masked_kl = np.where(sm, kl_pos, 0.0)
        row_kl = masked_kl.sum(axis=1) / row_counts.astype(np.float64)
        ranked = sm.copy()
        if "tier_ids" in z:
            ranked[np.asarray(z["tier_ids"]) == 2] = False
        out: dict[str, Any] = {
            "cvar5_kl": compute_cvar(kl_pos[ranked]),
            "row_kl": row_kl.tolist(),
            "row_tokens": row_counts.astype(np.int64).tolist(),
            "row_domains": [ID_TO_DOMAIN[int(d)] for d in dom_ids],
            "score_mask_sha256": hashlib.sha256(np.ascontiguousarray(sm).tobytes()).hexdigest(),
        }
        if "tier_ids" in z:
            tids = np.asarray(z["tier_ids"])
            if tids.ndim != 1 or len(tids) != kl_pos.shape[0]:
                raise ValueError(f"{path}: tier_ids shape {tids.shape} != ({kl_pos.shape[0]},)")
            out["row_tiers"] = [ID_TO_TIER[int(t)] for t in tids]
        if "row_slices" in z:
            rs = _decode_str_array(np.asarray(z["row_slices"]))
            if len(rs) != kl_pos.shape[0]:
                raise ValueError(f"{path}: row_slices len {len(rs)} != {kl_pos.shape[0]}")
            out["row_slices"] = rs
        if "row_ids" in z:
            ri = _decode_str_array(np.asarray(z["row_ids"]))
            _validate_unique_row_ids(ri, kl_pos.shape[0], str(path))
            out["row_ids"] = ri
        if "pack_sha256" in z:
            ps = z["pack_sha256"]
            val = ps.item() if ps.ndim == 0 else ps.tolist()
            decoded_ps = val.decode("utf-8") if isinstance(val, bytes) else val
            out["pack_sha256"] = _validate_hex64(decoded_ps, f"{path}:pack_sha256")
        if "pos_buckets" in z:
            pb = np.asarray(z["pos_buckets"])
            if pb.shape != sm.shape:
                raise ValueError(f"{path}: pos_buckets shape {pb.shape} != score_mask shape {sm.shape}")
            out["pos_buckets_sha256"] = hashlib.sha256(np.ascontiguousarray(pb).tobytes()).hexdigest()
            pb_dict: dict[str, list[float]] = {}
            pb_toks: dict[str, list[int]] = {}
            pb_rows: dict[str, list[int]] = {}
            for bid, bname in enumerate(POS_BUCKET_NAMES):
                m = sm & (pb == bid)
                counts = m.sum(axis=1)
                rows = np.flatnonzero(counts > 0)
                if len(rows) > 0:
                    b_masked = np.where(m[rows], kl_pos[rows], 0.0)
                    vals = b_masked.sum(axis=1) / counts[rows].astype(np.float64)
                    pb_dict[bname] = vals.tolist()
                    pb_toks[bname] = counts[rows].astype(np.int64).tolist()
                    pb_rows[bname] = rows.astype(np.int64).tolist()
            out["pos_bucket_kl"] = pb_dict
            out["pos_bucket_tokens"] = pb_toks
            out["pos_bucket_rows"] = pb_rows
        return out
    raise ValueError(f"Unsupported KL score file format: {path}")


def _assert_aligned_inputs(b: dict[str, Any], c: dict[str, Any], *, require_full_release: bool = False) -> None:
    """Fail closed if ANY pairing metadata or teacher/tokenizer provenance differs."""
    if b["row_domains"] != c["row_domains"]:
        raise ValueError("Row domains do not align between baseline and candidate")
    for key in (
        "row_tiers",
        "row_slices",
        "row_ids",
        "row_tokens",
        "pack_sha256",
        "score_mask_sha256",
        "valid_mask_sha256",
        "pos_buckets_sha256",
        "pos_bucket_rows",
        "pos_bucket_tokens",
        "score_mask",
        "valid_mask",
        "pos_buckets",
    ):
        bv = b.get(key)
        cv = c.get(key)
        if bv is not None or cv is not None:
            if bv != cv:
                raise ValueError(f"Pairing metadata '{key}' does not match between baseline and candidate")

    bm = b.get("metadata") if isinstance(b.get("metadata"), dict) else {}
    cm = c.get("metadata") if isinstance(c.get("metadata"), dict) else {}
    for mkey in ("teacher_repo", "teacher_revision", "teacher_dtype", "kl_mode"):
        if require_full_release and any(not isinstance(m.get(mkey), str) or not m[mkey].strip() for m in (bm, cm)):
            raise ValueError(f"Missing full-release teacher provenance: {mkey}")
        if bm.get(mkey) and cm.get(mkey) and bm[mkey] != cm[mkey]:
            raise ValueError(f"Metadata provenance mismatch on '{mkey}': {bm[mkey]!r} vs {cm[mkey]!r}")
    b_tok = bm.get("tokenizer_fingerprint_sha256") or bm.get("tokenizer_json_sha256")
    c_tok = cm.get("tokenizer_fingerprint_sha256") or cm.get("tokenizer_json_sha256")
    if require_full_release:
        if not check_sha40(bm["teacher_revision"]) or bm["kl_mode"] != "exact_full_vocab":
            raise ValueError("Full release requires pinned teacher revision and exact_full_vocab")
        for fp in (b_tok, c_tok):
            _validate_hex64(fp, "full release tokenizer fingerprint")
    if b_tok and c_tok and b_tok != c_tok:
        raise ValueError(f"Metadata provenance mismatch on tokenizer fingerprint: {b_tok!r} vs {c_tok!r}")


def verify_inputs_against_packed_dir(
    inp: dict[str, Any],
    packed_dir: Path,
    label: str = "input",
    *,
    slices: tuple[str, ...] = SLICES,
    public_only: bool = False,
    require_full_release: bool = False,
) -> dict[str, Any]:
    """Cryptographically bind a KL score payload (`full_release`, `fast_core`, or `procedural`) to a packed dir.

    When `public_only=True`, verifies the split-root `public_binding` hashes (5 SHA-256s over
    `tier == "public"` rows) and optional `scorecard_sha256` without requiring private_vault rows
    to be present on disk.
    """
    manifest_path = packed_dir / "pack_manifest.json"
    row_meta_path = packed_dir / "row_meta.json"
    if not manifest_path.exists() or not row_meta_path.exists():
        raise ValueError(f"--packed-dir {packed_dir} missing pack_manifest.json or row_meta.json")

    _validate_diagnostic_kl(inp)
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    row_meta = json.loads(row_meta_path.read_text(encoding="utf-8"))
    expected_pack_sha = hashlib.sha256(raw).hexdigest()
    if require_full_release:
        if public_only:
            raise ValueError("Public-only verification cannot verify a full release")
        _assert_aligned_inputs(inp, inp, require_full_release=True)
        meta = inp["metadata"]
        for key in ("teacher_repo", "teacher_revision", "teacher_dtype", "kl_mode"):
            if manifest.get(key) != meta[key]:
                raise ValueError(f"Missing or mismatched packed teacher provenance: {key}")
        tok_key = "tokenizer_fingerprint_sha256" if meta.get("tokenizer_fingerprint_sha256") else "tokenizer_json_sha256"
        if meta[tok_key] != manifest.get(tok_key):
            raise ValueError(f"{label}: tokenizer fingerprint mismatch with pack")

    # Verify canonical scorecard_sha256 self-consistency if present
    if inp.get("scorecard_sha256") is not None:
        calc_sc = _canonical_json_sha256(inp)
        if inp["scorecard_sha256"] != calc_sc:
            raise ValueError(
                f"{label} failed scorecard_sha256 self-check: got {inp['scorecard_sha256']} != {calc_sc}"
            )

    loaded_bundles, lut = verify_packed_files(packed_dir, manifest, required=slices)
    verified_files = sum(map(len, loaded_bundles.values())) + int(lut is not None)
    if not public_only:
        if require_full_release or "release_completeness" in inp:
            if tuple(slices) != SLICES:
                raise ValueError("Full-release coverage requires all canonical slices")
            coverage = packed_release_completeness(loaded_bundles)
            if require_full_release and not coverage["complete"]:
                raise ValueError("Full-release coverage check failed: " + "; ".join(coverage["errors"]))
            if "release_completeness" in inp and inp["release_completeness"] != coverage:
                raise ValueError("Mismatched full-release coverage")
        expected_private = private_score_binding(manifest, expected_pack_sha, loaded_bundles, slices)
        if (expected_private["private_rows"] or "private_binding" in inp) and inp.get("private_binding") != expected_private:
            raise ValueError(f"{label} failed private_binding verification")

    vocab_size = int(manifest.get("vocab_size", 0))
    exp_domains: list[str] = []
    exp_tiers: list[str] = []
    exp_slices: list[str] = []
    exp_row_ids: list[str] = []
    exp_row_tokens: list[int] = []
    exp_pb_rows: dict[str, list[int]] = {k: [] for k in POS_BUCKET_NAMES}
    exp_pb_tokens: dict[str, list[int]] = {k: [] for k in POS_BUCKET_NAMES}
    h_sm = hashlib.sha256()
    h_vm = hashlib.sha256()
    h_pb = hashlib.sha256()

    h_pub_ids = hashlib.sha256()
    h_pub_dom = hashlib.sha256()
    h_pub_vm = hashlib.sha256()
    h_pub_sm = hashlib.sha256()
    h_pub_pb = hashlib.sha256()
    pub_row_count = 0

    for sl in slices:
        b = loaded_bundles[sl]
        ids = b["ids"]
        vm = b["valid_mask"]
        sm = b["score_mask"]
        pb = b["pos_buckets"]
        dom_arr = b["domain_ids"]
        tier_arr = b["tier_ids"]

        if ids.ndim != 2 or ids.shape[0] == 0:
            raise ValueError(f"--packed-dir {packed_dir}: {sl}_ids.npy invalid shape {ids.shape}")
        n_rows, seq_len = ids.shape
        if vm.shape != (n_rows, seq_len - 1) or sm.shape != (n_rows, seq_len - 1) or pb.shape != (n_rows, seq_len - 1):
            raise ValueError(f"--packed-dir {packed_dir}: {sl} array shape mismatch vs ids {ids.shape}")
        if bool(np.any(sm & ~vm)):
            raise ValueError(f"--packed-dir {packed_dir}: {sl}_score_mask violates {sl}_valid_mask")
        if ids.min() < 0 or (vocab_size > 0 and int(ids.max()) >= vocab_size):
            raise ValueError(f"--packed-dir {packed_dir}: {sl}_ids out of vocab bounds [0, {vocab_size})")

        h_sm.update(np.ascontiguousarray(sm).tobytes())
        h_vm.update(np.ascontiguousarray(vm).tobytes())
        h_pb.update(np.ascontiguousarray(pb).tobytes())

        pub_m = tier_arr == 0
        if bool(pub_m.any()):
            pub_row_count += int(pub_m.sum())
            h_pub_ids.update(np.ascontiguousarray(ids[pub_m]).tobytes())
            h_pub_dom.update(np.ascontiguousarray(dom_arr[pub_m]).tobytes())
            h_pub_vm.update(np.ascontiguousarray(vm[pub_m]).tobytes())
            h_pub_sm.update(np.ascontiguousarray(sm[pub_m]).tobytes())
            h_pub_pb.update(np.ascontiguousarray(pb[pub_m]).tobytes())

        rm_list = row_meta.get(sl)
        if not isinstance(rm_list, list) or len(rm_list) != n_rows:
            raise ValueError(f"--packed-dir {packed_dir}: row_meta[{sl}] count mismatch")
        for r_idx, (m, vm_row, sm_row, pb_row) in enumerate(zip(rm_list, vm, sm, pb)):
            dom = ID_TO_DOMAIN[int(dom_arr[r_idx])]
            tier = ID_TO_TIER[int(tier_arr[r_idx])]
            if (
                m.get("domain") != dom
                or m.get("tier") != tier
                or m.get("row") != r_idx
                or m.get("valid_tokens") != int(vm_row.sum())
                or m.get("scored_tokens") != int(sm_row.sum())
            ):
                raise ValueError(f"--packed-dir {packed_dir}: corrupted row_meta[{sl}][{r_idx}]")
            global_idx = len(exp_row_ids)
            exp_domains.append(dom)
            exp_tiers.append(tier)
            exp_slices.append(sl)
            exp_row_ids.append(f"{sl}:{r_idx}")
            exp_row_tokens.append(int(sm_row.sum()))
            for bid, bname in enumerate(POS_BUCKET_NAMES):
                cnt = int(((pb_row == bid) & sm_row).sum())
                if cnt > 0:
                    exp_pb_rows[bname].append(global_idx)
                    exp_pb_tokens[bname].append(cnt)

    exp_public_binding = {
        "public_ids_sha256": h_pub_ids.hexdigest(),
        "public_domain_ids_sha256": h_pub_dom.hexdigest(),
        "public_valid_mask_sha256": h_pub_vm.hexdigest(),
        "public_score_mask_sha256": h_pub_sm.hexdigest(),
        "public_pos_buckets_sha256": h_pub_pb.hexdigest(),
    }

    if public_only:
        got_pb = inp.get("public_binding")
        if not isinstance(got_pb, dict):
            raise ValueError(f"{label} missing 'public_binding' required for --verify-public-only")
        for k, exp_h in exp_public_binding.items():
            if got_pb.get(k) != exp_h:
                raise ValueError(f"{label} failed public-only binding on 'public_binding.{k}' against {packed_dir}")
        return {
            "model_label": manifest.get("model_label"),
            "verification_mode": "public_only",
            "slices": list(slices),
            "public_binding": exp_public_binding,
            "verified_files": verified_files,
            "public_rows": pub_row_count,
        }

    exp_sm_sha = h_sm.hexdigest()
    exp_vm_sha = h_vm.hexdigest()
    exp_pb_sha = h_pb.hexdigest()
    exp_pb_rows = {k: v for k, v in exp_pb_rows.items() if v}
    exp_pb_tokens = {k: v for k, v in exp_pb_tokens.items() if v}

    checks: list[tuple[str, Any, Any]] = [
        ("pack_sha256", inp.get("pack_sha256"), expected_pack_sha),
        ("score_mask_sha256", inp.get("score_mask_sha256"), exp_sm_sha),
        ("pos_buckets_sha256", inp.get("pos_buckets_sha256"), exp_pb_sha),
        ("row_ids", inp.get("row_ids"), exp_row_ids),
        ("row_domains", inp.get("row_domains"), exp_domains),
        ("row_tiers", inp.get("row_tiers"), exp_tiers),
        ("row_slices", inp.get("row_slices"), exp_slices),
        ("row_tokens", [int(x) for x in inp["row_tokens"]] if inp.get("row_tokens") is not None else None, exp_row_tokens),
        ("pos_bucket_rows", inp.get("pos_bucket_rows"), exp_pb_rows),
        ("pos_bucket_tokens", inp.get("pos_bucket_tokens"), exp_pb_tokens),
    ]
    if inp.get("valid_mask_sha256") is not None:
        checks.append(("valid_mask_sha256", inp.get("valid_mask_sha256"), exp_vm_sha))
    if isinstance(inp.get("public_binding"), dict):
        for k, exp_h in exp_public_binding.items():
            checks.append((f"public_binding.{k}", inp["public_binding"].get(k), exp_h))
    for field, got, exp in checks:
        if got != exp:
            raise ValueError(f"{label} failed --packed-dir binding on '{field}' against {packed_dir}")

    pb_kl = inp.get("pos_bucket_kl")
    if not isinstance(pb_kl, dict) or set(pb_kl.keys()) != set(exp_pb_rows.keys()):
        raise ValueError(f"{label} failed --packed-dir binding on 'pos_bucket_kl' keys against {packed_dir}")
    for bname, exp_rows in exp_pb_rows.items():
        if len(pb_kl[bname]) != len(exp_rows):
            raise ValueError(f"{label} failed --packed-dir binding on 'pos_bucket_kl[{bname}]' length against {packed_dir}")
    for name, vals in pb_kl.items():
        _validate_finite_1d(vals, name)
    _validate_pos_bucket_consistency(
        row_kl=_validate_finite_1d(inp["row_kl"], "row_kl"),
        row_tokens=np.asarray(exp_row_tokens, dtype=np.float64),
        pos_bucket_kl=pb_kl,
        pos_bucket_rows=exp_pb_rows,
        pos_bucket_tokens=exp_pb_tokens,
        src=f"{label} (--packed-dir {packed_dir})",
    )

    return {
        "model_label": manifest.get("model_label"),
        "slices": list(slices),
        "pack_sha256": expected_pack_sha,
        "score_mask_sha256": exp_sm_sha,
        "valid_mask_sha256": exp_vm_sha,
        "pos_buckets_sha256": exp_pb_sha,
        "public_binding": exp_public_binding,
        "verified_files": verified_files,
        "rows": len(exp_row_ids),
        "scored_tokens": int(sum(exp_row_tokens)),
    }


def format_report_table(res: dict[str, Any]) -> str:
    lines = [
        f"VERDICT: {res['verdict']} - {res['verdict_reason']}",
        "",
        f"{'Scope':26s} {'N':>4s} {'Base KL':>9s} {'Cand KL':>9s} {'Delta %':>9s} {'95% CI %':>21s} {'Win%':>7s}",
        "-" * 92,
    ]
    def ci(stats):
        bounds = stats.get("ci95_rel_pct")
        return f"[{bounds[0]:+7.2f}%, {bounds[1]:+7.2f}%]" if bounds else "      unavailable     "

    ma = res["macro_all"]
    lines.append(
        f"{'MACRO (all domains)':26s} {ma['n_domains']:4d} {ma['base_macro_kl']:9.5f} {ma['cand_macro_kl']:9.5f} "
        f"{ma['delta_rel_pct']:+8.2f}% {ci(ma)} {'-':>7s}"
    )
    if res.get("macro_core"):
        mc = res["macro_core"]
        lines.append(
            f"{'MACRO (core)':26s} {mc['n_domains']:4d} {mc['base_macro_kl']:9.5f} {mc['cand_macro_kl']:9.5f} "
            f"{mc['delta_rel_pct']:+8.2f}% {ci(mc)} {'-':>7s}"
        )
    if res.get("macro_canary"):
        mk = res["macro_canary"]
        lines.append(
            f"{'MACRO (canary OOM)':26s} {mk['n_domains']:4d} {mk['base_macro_kl']:9.5f} {mk['cand_macro_kl']:9.5f} "
            f"{mk['delta_rel_pct']:+8.2f}% {ci(mk)} {'-':>7s}"
        )
    lines.append("-" * 92)
    for dom in DOMAINS:
        if dom not in res["by_domain"]:
            continue
        st = res["by_domain"][dom]
        lines.append(
            f"{dom:26s} {st['n_rows']:4d} {st['base_mean']:9.5f} {st['cand_mean']:9.5f} "
            f"{st['delta_rel_pct']:+8.2f}% {ci(st)} "
            f"{100.0 * st['win_rate']:6.1f}%"
        )
    if res.get("by_tier"):
        lines.append("-" * 92)
        for tier, st in res["by_tier"].items():
            lines.append(
                f"{'tier:' + tier:26s} {st['n_rows']:4d} {st['base_mean']:9.5f} {st['cand_mean']:9.5f} "
                f"{st['delta_rel_pct']:+8.2f}% {ci(st)} "
                f"{100.0 * st['win_rate']:6.1f}%"
            )
    if res.get("by_slice"):
        lines.append("-" * 92)
        for sl, st in res["by_slice"].items():
            lines.append(
                f"{'slice:' + sl:26s} {st['n_rows']:4d} {st['base_mean']:9.5f} {st['cand_mean']:9.5f} "
                f"{st['delta_rel_pct']:+8.2f}% {ci(st)} "
                f"{100.0 * st['win_rate']:6.1f}%"
            )
    if res.get("by_pos_bucket"):
        lines.append("-" * 92)
        for bname in POS_BUCKET_NAMES:
            if bname not in res["by_pos_bucket"]:
                continue
            st = res["by_pos_bucket"][bname]
            lines.append(
                f"{'pos:' + bname:26s} {st['n_rows']:4d} {st['base_mean']:9.5f} {st['cand_mean']:9.5f} "
                f"{st['delta_rel_pct']:+8.2f}% {ci(st)} "
                f"{100.0 * st['win_rate']:6.1f}%"
            )
    bm = res.get("benchmax_alarm")
    if isinstance(bm, dict) and bm.get("status") and bm.get("status") != "UNAVAILABLE":
        lines.append("-" * 92)
        lines.append(f"BENCHMAX ALARM [{bm['status']}]: {bm.get('reason', '')}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", type=Path, required=True, help="Baseline KL scores (.json or .npz)")
    ap.add_argument("--candidate", type=Path, required=True, help="Candidate KL scores (.json or .npz)")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON verdict receipt")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--regression-rel-tol", type=float, default=0.5, help="Relative %% regression threshold")
    ap.add_argument("--regression-abs-tol", type=float, default=0.0005, help="Absolute nat regression threshold")
    ap.add_argument("--improvement-abs-tol", type=float, default=0.0, help="Minimum absolute nat improvement for PASS")
    ap.add_argument(
        "--benchmax-did-rel-tol",
        type=float,
        default=2.5,
        help="Public-vs-private IVW log-ratio DiD relative percentage threshold for Benchmax Alarm (default 2.5%%)",
    )
    ap.add_argument(
        "--benchmax-did-abs-tol",
        type=float,
        default=0.001,
        help="Public-vs-private DiD absolute nat threshold (retained for receipt metadata; default 0.001)",
    )
    ap.add_argument(
        "--fail-on-benchmax",
        action="store_true",
        default=True,
        help="Promote BENCHMAX ALARM status to REJECT verdict (enabled by default in QuantMark v1.0)",
    )
    ap.add_argument(
        "--allow-benchmax-alarm",
        action="store_true",
        help="Explicitly override default release gating and do not reject on BENCHMAX ALARM",
    )
    ap.add_argument(
        "--packed-dir",
        type=Path,
        default=None,
        help="Packed model directory to cryptographically bind row IDs, domains, tiers, slices, masks, and pos_buckets (required with --require-full-release)",
    )
    ap.add_argument(
        "--verify-public-only", "--public-only",
        action="store_true",
        help="Verify split-root public_binding SHA-256s against a public-only packed directory",
    )
    ap.add_argument(
        "--require-full-release",
        action="store_true",
        help="Require --packed-dir binding plus full 10-domain, 2-tier, 3-slice, 4-position-bucket release coverage",
    )
    args = ap.parse_args()

    fail_on_benchmax = bool(args.fail_on_benchmax) and not bool(args.allow_benchmax_alarm)

    try:
        if args.require_full_release and args.verify_public_only:
            raise ValueError("--public-only cannot verify --require-full-release")
        if args.require_full_release and args.packed_dir is None:
            raise ValueError(
                "--require-full-release requires --packed-dir <dir> to bind inputs to actual packed corpus identity"
            )
        b = _load_kl_input(args.baseline)
        c = _load_kl_input(args.candidate)
        _assert_aligned_inputs(b, c, require_full_release=args.require_full_release)
        packed_binding: dict[str, Any] | None = None
        if args.packed_dir is not None:
            packed_binding = verify_inputs_against_packed_dir(
                b, args.packed_dir, label="baseline", public_only=args.verify_public_only,
                require_full_release=args.require_full_release,
            )
            verify_inputs_against_packed_dir(
                c, args.packed_dir, label="candidate", public_only=args.verify_public_only,
                require_full_release=args.require_full_release,
            )
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    pb_b = {k: np.asarray(v, dtype=np.float64) for k, v in b.get("pos_bucket_kl", {}).items()} or None
    pb_c = {k: np.asarray(v, dtype=np.float64) for k, v in c.get("pos_bucket_kl", {}).items()} or None
    pb_toks = {k: np.asarray(v, dtype=np.float64) for k, v in b.get("pos_bucket_tokens", {}).items()} or None
    pb_rows = b.get("pos_bucket_rows")
    row_toks = np.asarray(b["row_tokens"], dtype=np.float64) if b.get("row_tokens") is not None else None

    try:
        res = compare_paired_rows(
            baseline_row_kl=np.asarray(b["row_kl"], dtype=np.float64),
            candidate_row_kl=np.asarray(c["row_kl"], dtype=np.float64),
            row_domains=b["row_domains"],
            row_tokens=row_toks,
            row_tiers=b.get("row_tiers"),
            row_slices=b.get("row_slices"),
            pos_bucket_kl_base=pb_b,
            pos_bucket_kl_cand=pb_c,
            pos_bucket_tokens=pb_toks,
            pos_bucket_rows=pb_rows,
            baseline_payload=b,
            candidate_payload=c,
            n_boot=args.bootstrap,
            seed=args.seed,
            regression_rel_tol_pct=args.regression_rel_tol,
            regression_abs_tol=args.regression_abs_tol,
            improvement_abs_tol=args.improvement_abs_tol,
            require_full_release=args.require_full_release,
            benchmax_did_rel_tol_pct=args.benchmax_did_rel_tol,
            benchmax_did_abs_tol=args.benchmax_did_abs_tol,
            fail_on_benchmax=fail_on_benchmax,
        )
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    if packed_binding is not None:
        res["packed_dir_binding"] = packed_binding

    print(format_report_table(res))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if res["verdict"] == "PASS" else (2 if res["verdict"] == "INCONCLUSIVE" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
