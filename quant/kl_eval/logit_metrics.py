"""Unified logit metrics & scoring math for QuantMark v1.0.

Replaces the 4 duplicated ``score_against_teacher()`` loops across runners with ONE
FP64, ``0 * (-inf)`` NaN-safe scorer computing every signal
agreed in ``V1_SCHEMA_CONTRACT.md``:
  - Exact forward KL (``kl``) + ``Cliff@1``, ``Cliff@2``, ``TailKL@1``, ``CVaR-5%``, ``CVaR-99%``, ``Clean Run``
  - ``ControlKL`` / token-class slicing (``control_protocol``, ``digits``, ``struct_syntax``, ``lexical_other``)
  - ``top1_match`` (exact per-row & per-slice), ``FlipRegret``, ``HardFlip@0.5``, ``HCF@0.8``
  - Teacher-confidence-stratified ``LockedKL`` / ``ConstrainedKL`` / ``BranchKL`` + ``H_teacher`` (for ``NKL``)
  - Clamped Reverse KL (``rkl``) + Signed Entropy Drift (``delta_h = H(Q) - H(P)``)
  - Optimal-temperature ``beta*`` decomposition (``KL = KL_scale + KL_irrev``) via 9-point ``logsumexp`` grid
  - Within-document position-drift slope ``beta_ctx`` (``beta_ctx_ratio`` + 8-bin doubling OLS)
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Any

import numpy as np

CONF_BUCKET_NAMES: tuple[str, ...] = ("locked", "constrained", "branch")
CONF_LOCKED_MAX: float = 0.25
CONF_CONSTRAINED_MAX: float = 1.50

TOKEN_CLASS_NAMES: tuple[str, ...] = (
    "lexical_other",
    "control_protocol",
    "digits",
    "struct_syntax",
)

BETA_GRID: tuple[float, ...] = (0.50, 0.63, 0.75, 0.87, 1.00, 1.15, 1.33, 1.60, 2.00)
_BETA_ONE_IDX: int = BETA_GRID.index(1.00)

RKL_TEACHER_LOGPROB_FLOOR: float = -18.0
CLIFF_1NAT_THRESH: float = 1.0
CLIFF_2NAT_THRESH: float = 2.0
HARD_FLIP_THRESH: float = 0.50
HCF_CONF_THRESH: float = 0.80
CLOSE_MARGIN_THRESH: float = 0.15
MARGIN_BUCKET_NAMES: tuple[str, ...] = ("m_0_05", "m_05_15", "m_15_50", "m_50_plus")
MARGIN_BUCKET_EDGES: tuple[float, ...] = (0.05, 0.15, 0.50)
TURN_DEPTH_BUCKET_NAMES: tuple[str, ...] = ("turn_1_2", "turn_3_5", "turn_6_plus")
TOOL_FORK_DOMAINS: frozenset[str] = frozenset({"agentic", "realmark_sessions"})
NEG_KL_GUARD_TOL: float = -1e-4
KL_MODE_EXACT: str = "exact_full_vocab"


def compute_turn_depth_buckets_1d(score_mask_row: np.ndarray) -> np.ndarray:
    """Assign each position in a 1D ``score_mask`` row to a turn-depth bucket based on contiguous True runs.

    Returns ``int8`` array of same length:
      - ``-1`` where ``score_mask_row`` is False
      - ``0`` for turns 1–2 (``turn_1_2``)
      - ``1`` for turns 3–5 (``turn_3_5``)
      - ``2`` for turns 6+  (``turn_6_plus``)
    """
    sm = np.asarray(score_mask_row, dtype=np.bool_).reshape(-1)
    out = np.full(sm.size, -1, dtype=np.int8)
    if not bool(sm.any()):
        return out
    padded = np.concatenate(([False], sm, [False]))
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    for turn_idx, (s, e) in enumerate(zip(starts, ends), start=1):
        if turn_idx <= 2:
            b = 0
        elif turn_idx <= 5:
            b = 1
        else:
            b = 2
        out[int(s) : int(e)] = b
    return out


def compute_cvar(values: np.ndarray, tail_frac: float = 0.05) -> float:
    """Coherent mean of the worst ``ceil(tail_frac * n)`` elements."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return 0.0
    k = max(1, int(math.ceil(float(tail_frac) * n)))
    if k >= n:
        return float(arr.mean())
    # np.partition selects the largest k values in O(n) without full sort
    top_k = np.partition(arr, n - k)[n - k :]
    return float(top_k.mean())


def compute_clean_run(cliff_rate: float) -> float | None:
    """Expected tokens between cliff events (``1 / r_cliff``)."""
    r = float(cliff_rate)
    if not math.isfinite(r) or r <= 0.0:
        return None
    return float(1.0 / r)


def compute_nkl(kl_mean: float, teacher_entropy_mean: float, eps: float = 1e-12) -> float | None:
    """Dimensionless Entropy Tax (``NKL = KL / H_teacher``)."""
    if not (math.isfinite(kl_mean) and math.isfinite(teacher_entropy_mean)):
        return None
    if teacher_entropy_mean <= eps:
        return None
    return float(kl_mean / teacher_entropy_mean)


def _natural_cubic_spline_eval(xs: np.ndarray, ys: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Pure-NumPy natural cubic spline evaluation (zero SciPy dependency)."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    n = x.size
    if n < 2:
        return np.full_like(xq, float(y[0]) if n == 1 else 0.0, dtype=np.float64)
    h = np.diff(x)
    # Build tridiagonal system for second derivatives M_1..M_{n-2}
    m = np.zeros(n, dtype=np.float64)
    if n > 2:
        k = n - 2
        a = np.zeros((k, k), dtype=np.float64)
        rhs = np.zeros(k, dtype=np.float64)
        for i in range(k):
            a[i, i] = 2.0 * (h[i] + h[i + 1])
            if i > 0:
                a[i, i - 1] = h[i]
            if i < k - 1:
                a[i, i + 1] = h[i + 1]
            rhs[i] = 6.0 * ((y[i + 2] - y[i + 1]) / h[i + 1] - (y[i + 1] - y[i]) / h[i])
        m[1:-1] = np.linalg.solve(a, rhs)

    xq_arr = np.asarray(xq, dtype=np.float64)
    idx = np.clip(np.searchsorted(x, xq_arr, side="right") - 1, 0, n - 2)
    hi = h[idx]
    dx_l = xq_arr - x[idx]
    dx_r = x[idx + 1] - xq_arr
    return (
        (m[idx] * dx_r**3 + m[idx + 1] * dx_l**3) / (6.0 * hi)
        + (y[idx] / hi - m[idx] * hi / 6.0) * dx_r
        + (y[idx + 1] / hi - m[idx + 1] * hi / 6.0) * dx_l
    )


def solve_optimal_beta(
    h_p_mean: float,
    ep_q_mean: float,
    lse_grid_mean: np.ndarray | list[float],
    beta_grid: tuple[float, ...] = BETA_GRID,
    *,
    student_logits: Any = None,
) -> dict[str, Any]:
    """Decompose ``KL(1) = KL_scale + KL_irrev`` via convex spline minimization over ``u = ln(beta)``.

    Exact objective: ``L(beta) = -H_P - beta * E_P[q] + E[logsumexp(beta * q)]``.
    """
    betas = np.asarray(beta_grid, dtype=np.float64)
    lse = np.asarray(lse_grid_mean, dtype=np.float64)
    if lse.shape != betas.shape:
        raise ValueError(f"lse_grid_mean shape {lse.shape} != beta_grid shape {betas.shape}")

    losses = -float(h_p_mean) - betas * float(ep_q_mean) + lse
    losses = np.maximum(losses, 0.0)

    one_idx = int(np.argmin(np.abs(betas - 1.0)))
    kl_raw = float(losses[one_idx])

    u_grid = np.log(betas)
    # Interpolation locates a starting point, not a certified optimum.
    u_coarse = np.linspace(u_grid[0], u_grid[-1], 1001)
    y_coarse = _natural_cubic_spline_eval(u_grid, losses, u_coarse)
    best_i = int(np.argmin(y_coarse))
    u_lo = u_coarse[max(0, best_i - 2)]
    u_hi = u_coarse[min(u_coarse.size - 1, best_i + 2)]
    u_fine = np.linspace(u_lo, u_hi, 401)
    y_fine = _natural_cubic_spline_eval(u_grid, losses, u_fine)
    best_j = int(np.argmin(y_fine))

    beta_star = float(math.exp(float(u_fine[best_j])))
    # KL >= 0 and every sampled objective is an upper bound on its minimum.
    lower, upper = 0.0, float(losses.min())
    kl_irrev = max(0.0, float(y_fine[best_j]))
    if kl_irrev > upper:
        beta_star, kl_irrev = float(betas[losses.argmin()]), upper
    if student_logits is not None:
        # Safeguarded Newton on the actual convex objective. A replayable chunk
        # factory avoids retaining a full slice of vocab-sized tensors.
        import torch
        lo, hi = float(betas[0]), float(betas[-1])
        for step in range(32):
            chunks = student_logits() if callable(student_logits) else (student_logits,)
            count = 0
            sums = None
            for chunk in chunks:
                q = torch.as_tensor(chunk).double()
                p = (beta_star * q).softmax(-1)
                safe = q.masked_fill(torch.isneginf(q), 0)
                mu = (p * safe).sum(-1, keepdim=True)
                var = (p * (safe - mu).square()).sum()
                stats = torch.stack((torch.logsumexp(beta_star*q, -1).sum(), mu.sum(), var))
                sums = stats if sums is None else sums + stats
                count += len(q)
            if not count or not torch.isfinite(sums).all():
                raise ValueError("Invalid temperature objective")
            log_z, mean, curvature = (sums / count).tolist()
            grad = mean - ep_q_mean
            kl_irrev = max(0., log_z - h_p_mean - beta_star * ep_q_mean)
            # A tangent lower-bounds the optimum on the current bracket.
            lower = max(0., kl_irrev + grad * ((lo if grad > 0 else hi) - beta_star))
            upper = kl_irrev
            if upper - lower <= 1e-10 or step == 31:
                break
            if grad > 0:
                hi = beta_star
            else:
                lo = beta_star
            trial = beta_star - grad / curvature if curvature else lo
            beta_star = trial if lo < trial < hi else (lo + hi) / 2
    kl_scale = float(max(0.0, kl_raw - kl_irrev))
    fixable_frac = float(kl_scale / kl_raw) if kl_raw > 1e-12 else 0.0
    return {
        "beta_star": beta_star,
        "beta_method": "spline_estimate" if student_logits is None else "refined_logits",
        "kl_irrev_bounds": [lower, upper],
        "kl_irrev_error_bound": max(kl_irrev - lower, upper - kl_irrev),
        "kl_raw": kl_raw,
        "kl_scale": kl_scale,
        "kl_irrev": kl_irrev,
        "fixable_frac": fixable_frac,
    }


def compute_control_token_kl(
    kl_2d: np.ndarray,
    ids_2d: np.ndarray,
    score_mask: np.ndarray,
    vocab_classes: np.ndarray,
) -> dict[str, dict[str, float | int | None]]:
    """Slice exact per-token KL by next-token class (``control_protocol``, ``digits``, ``struct_syntax``, ``lexical_other``)."""
    kl_arr = np.asarray(kl_2d, dtype=np.float64)
    ids_arr = np.asarray(ids_2d, dtype=np.int64)
    sm = np.asarray(score_mask, dtype=np.bool_)
    lut = np.asarray(vocab_classes, dtype=np.uint8)
    if kl_arr.shape != sm.shape:
        raise ValueError(f"kl_2d shape {kl_arr.shape} != score_mask shape {sm.shape}")
    if ids_arr.shape[0] != sm.shape[0] or ids_arr.shape[1] != sm.shape[1] + 1:
        raise ValueError(f"ids_2d shape {ids_arr.shape} incompatible with score_mask shape {sm.shape}")

    targets = ids_arr[:, 1:]
    valid_targets = np.clip(targets, 0, lut.size - 1)
    cls_2d = lut[valid_targets]

    out: dict[str, dict[str, float | int | None]] = {}
    for cid, cname in enumerate(TOKEN_CLASS_NAMES):
        mask = sm & (cls_2d == cid)
        n = int(mask.sum())
        if n == 0:
            out[cname] = {
                "tokens": 0,
                "kl": None,
                "cliff_1nat": None,
                "cliff_2nat": None,
                "tail_excess_1nat": None,
                "clean_run_1nat": None,
            }
            continue
        vals = kl_arr[mask]
        c1 = float((vals >= CLIFF_1NAT_THRESH).mean())
        c2 = float((vals >= CLIFF_2NAT_THRESH).mean())
        out[cname] = {
            "tokens": n,
            "kl": float(vals.mean()),
            "cliff_1nat": c1,
            "cliff_2nat": c2,
            "tail_excess_1nat": float(np.maximum(vals - CLIFF_1NAT_THRESH, 0.0).mean()),
            "clean_run_1nat": compute_clean_run(c1),
            "clean_run_1nat_zero_events": c1 == 0,
        }
    return out


def compute_long_4k_bins(
    kl_2d: np.ndarray,
    score_mask: np.ndarray,
    n_bins: int = 8,
    bin_width: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-row 4K-stride mean KL and token counts on ``long_32k`` rows."""
    kl_arr = np.asarray(kl_2d, dtype=np.float64)
    sm = np.asarray(score_mask, dtype=np.bool_)
    n_rows, seq_pred = kl_arr.shape
    means = np.full((n_rows, n_bins), np.nan, dtype=np.float64)
    counts = np.zeros((n_rows, n_bins), dtype=np.int64)
    for b in range(n_bins):
        s0 = b * bin_width
        s1 = min(seq_pred, (b + 1) * bin_width)
        if s0 >= seq_pred:
            break
        sub_sm = sm[:, s0:s1]
        sub_kl = kl_arr[:, s0:s1]
        cnt = sub_sm.sum(axis=1)
        counts[:, b] = cnt
        for r in range(n_rows):
            if cnt[r] > 0:
                means[r, b] = float(sub_kl[r][sub_sm[r]].mean())
    return means, counts


def compute_beta_ctx(
    cand_early_kl: float,
    cand_late_kl: float,
    base_early_kl: float,
    base_late_kl: float,
    cand_4k_means: np.ndarray | None = None,
    base_4k_means: np.ndarray | None = None,
    eps: float = 1e-12,
) -> dict[str, float | None]:
    """Within-document position-drift slope ``beta_ctx`` (ratio + optional 8-bin doubling OLS)."""
    if min(cand_early_kl, cand_late_kl, base_early_kl, base_late_kl) <= eps:
        ratio = None
    else:
        ratio = float((cand_late_kl / base_late_kl) / (cand_early_kl / base_early_kl) - 1.0)

    doubling = None
    if cand_4k_means is not None and base_4k_means is not None:
        c = np.asarray(cand_4k_means, dtype=np.float64)
        b = np.asarray(base_4k_means, dtype=np.float64)
        if c.shape == b.shape and c.ndim == 1 and c.size >= 2:
            mids = np.array([(i + 0.5) * 4096.0 for i in range(c.size)], dtype=np.float64)
            valid = np.isfinite(c) & np.isfinite(b) & (c > eps) & (b > eps)
            if int(valid.sum()) >= 2:
                x = np.log2(mids[valid] / 2048.0)
                y = np.log(c[valid] / b[valid])
                dx = x - x.mean()
                denom = float(np.dot(dx, dx))
                if denom > eps:
                    doubling = float(np.dot(dx, y - y.mean()) / denom)
    return {
        "beta_ctx_ratio": ratio,
        "beta_ctx_doubling": doubling,
    }


def score_logit_chunk(
    orig_logits: Any,
    cand_logits: Any,
    beta_grid: tuple[float, ...] = BETA_GRID,
) -> dict[str, Any]:
    """Compute exact FP64 KL + all diagnostic signals on a logit chunk ``[B, V]``.

    Guards against:
      - ``0 * (-inf) = NaN`` on masked/unused vocab entries
      - non-finite logits/KL
      - negative KL bugs (asserts ``kl_raw.min() >= -1e-4`` before clamping to ``0.0``)
    """
    import torch
    import torch.nn.functional as F

    ol = orig_logits.double()
    ql = cand_logits.double()
    if ol.shape != ql.shape:
        raise ValueError(f"orig_logits shape {tuple(ol.shape)} != cand_logits shape {tuple(ql.shape)}")
    if ol.ndim != 2:
        raise ValueError(f"Expected 2D [B, V] logits, got shape {tuple(ol.shape)}")

    for label, logits in (("teacher", ol), ("student", ql)):
        if (torch.isnan(logits).any() or torch.isposinf(logits).any()
                or not torch.isfinite(logits).any(dim=1).all()):
            raise ValueError(f"Invalid {label} logits: require nonempty finite support and only -inf exclusions")
    if (torch.isfinite(ol) & torch.isneginf(ql)).any():
        raise ValueError("Teacher support outside student support: infinite KL")

    lpo = F.log_softmax(ol, dim=-1)
    lpq = F.log_softmax(ql, dim=-1)
    po = lpo.exp()
    pq = lpq.exp()

    zero_p = torch.zeros_like(po)
    fkl_term = torch.where(po > 0.0, po * (lpo - lpq), zero_p)
    kl_raw = fkl_term.sum(dim=-1, dtype=torch.float64)
    if not bool(torch.isfinite(kl_raw).all().item()):
        raise RuntimeError("Non-finite forward KL detected in score_logit_chunk")
    min_kl = float(kl_raw.min().item()) if kl_raw.numel() > 0 else 0.0
    if min_kl < NEG_KL_GUARD_TOL:
        raise RuntimeError(f"Negative forward KL {min_kl:.6e} below guard tolerance {NEG_KL_GUARD_TOL}")
    kl = kl_raw.clamp_min(0.0)

    # Clamped Reverse KL (bounded variance against ultra-tiny teacher tails)
    lpo_clamped = lpo.clamp_min(RKL_TEACHER_LOGPROB_FLOOR)
    rkl_term = torch.where(pq > 0.0, pq * (lpq - lpo_clamped), zero_p)
    rkl = rkl_term.sum(dim=-1, dtype=torch.float64).clamp_min(0.0)

    # Teacher & student Shannon entropies (nats)
    h_p = (-torch.where(po > 0.0, po * lpo, zero_p).sum(dim=-1, dtype=torch.float64)).clamp_min(0.0)
    h_q = (-torch.where(pq > 0.0, pq * lpq, zero_p).sum(dim=-1, dtype=torch.float64)).clamp_min(0.0)
    delta_h = h_q - h_p

    # Greedy argmax stability: exact top1, FlipRegret, HardFlip@0.5, HCF@0.8
    t_top1 = ol.argmax(dim=-1)
    q_top1 = ql.argmax(dim=-1)
    top1_match = t_top1 == q_top1
    p_t_top1 = po.gather(-1, t_top1.unsqueeze(-1)).squeeze(-1).to(torch.float64)
    p_t_qtop1 = po.gather(-1, q_top1.unsqueeze(-1)).squeeze(-1).to(torch.float64)
    flip_regret = (p_t_top1 - p_t_qtop1).clamp_min(0.0)
    hard_flip = flip_regret > HARD_FLIP_THRESH
    hcf_eligible = p_t_top1 >= HCF_CONF_THRESH
    hcf_hit = hcf_eligible & (~top1_match)

    # Teacher top-2 probability margin (m = p1 - p2) & close-margin flip diagnostics (Gap 4)
    if po.shape[-1] >= 2:
        top2_p, _ = torch.topk(po, k=2, dim=-1)
        top2_margin = (top2_p[:, 0] - top2_p[:, 1]).to(torch.float64).clamp_min(0.0)
    else:
        top2_margin = po[:, 0].to(torch.float64).clamp_min(0.0)
    close_margin = top2_margin <= CLOSE_MARGIN_THRESH
    close_margin_flip = close_margin & (~top1_match)
    margin_bucket = torch.where(
        top2_margin <= MARGIN_BUCKET_EDGES[0],
        torch.zeros_like(top2_margin, dtype=torch.int8),
        torch.where(
            top2_margin <= MARGIN_BUCKET_EDGES[1],
            torch.ones_like(top2_margin, dtype=torch.int8),
            torch.where(
                top2_margin <= MARGIN_BUCKET_EDGES[2],
                torch.full_like(top2_margin, 2, dtype=torch.int8),
                torch.full_like(top2_margin, 3, dtype=torch.int8),
            ),
        ),
    )

    # Teacher-confidence buckets: 0=locked, 1=constrained, 2=open
    conf_bucket = torch.where(
        h_p < CONF_LOCKED_MAX,
        torch.zeros_like(h_p, dtype=torch.int8),
        torch.where(
            h_p < CONF_CONSTRAINED_MAX,
            torch.ones_like(h_p, dtype=torch.int8),
            torch.full_like(h_p, 2, dtype=torch.int8),
        ),
    )

    # Optimal-temperature sufficient stats (E_P[q] + 9-point logsumexp grid)
    ep_q = torch.where(po > 0.0, po * ql, zero_p).sum(dim=-1, dtype=torch.float64)
    lse_cols = []
    # Exact logsumexp(1.0 * ql) in fp64 (reused without drift)
    for b in beta_grid:
        if abs(b - 1.0) < 1e-12:
            lse_b = torch.logsumexp(ql, dim=-1).to(torch.float64)
        else:
            lse_b = torch.logsumexp(ql * float(b), dim=-1).to(torch.float64)
        lse_cols.append(lse_b)
    lse_grid = torch.stack(lse_cols, dim=-1)

    return {
        "kl": kl,
        "rkl": rkl,
        "teacher_entropy": h_p,
        "student_entropy": h_q,
        "delta_h": delta_h,
        "top1_match": top1_match,
        "flip_regret": flip_regret,
        "hard_flip": hard_flip,
        "hcf_eligible": hcf_eligible,
        "hcf_hit": hcf_hit,
        "top2_margin": top2_margin,
        "close_margin": close_margin,
        "close_margin_flip": close_margin_flip,
        "margin_bucket": margin_bucket,
        "cliff_1nat": kl >= CLIFF_1NAT_THRESH,
        "cliff_2nat": kl >= CLIFF_2NAT_THRESH,
        "tail_excess_1nat": (kl - CLIFF_1NAT_THRESH).clamp_min(0.0),
        "conf_bucket": conf_bucket,
        "ep_q": ep_q,
        "lse_grid": lse_grid,
    }


def _aggregate_slice_rows(
    sm_np: np.ndarray,
    kl_vals: np.ndarray,
    rkl_vals: np.ndarray,
    hp_vals: np.ndarray,
    hq_vals: np.ndarray,
    dh_vals: np.ndarray,
    top1_vals: np.ndarray,
    regret_vals: np.ndarray,
    hard_flip_vals: np.ndarray,
    hcf_elig_vals: np.ndarray,
    hcf_hit_vals: np.ndarray,
    conf_vals: np.ndarray,
    ep_q_vals: np.ndarray,
    lse_vals: np.ndarray,
    *,
    close_margin_vals: np.ndarray | None = None,
    close_margin_flip_vals: np.ndarray | None = None,
    margin_bucket_vals: np.ndarray | None = None,
    fork_mask_2d: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Reduce flat active-token arrays into exact per-row arrays matching ``V1_SCHEMA_CONTRACT.md``."""
    n_rows = int(sm_np.shape[0])
    row_counts = sm_np.sum(axis=1).astype(np.int64)
    n_beta = int(lse_vals.shape[1])
    n_mb = len(MARGIN_BUCKET_NAMES)
    n_tb = len(TURN_DEPTH_BUCKET_NAMES)

    has_margin = close_margin_vals is not None and close_margin_flip_vals is not None
    has_margin_buckets = margin_bucket_vals is not None
    fm_np: np.ndarray | None = None
    if fork_mask_2d is not None:
        fm_arr = np.asarray(fork_mask_2d, dtype=np.bool_)
        if fm_arr.shape != sm_np.shape:
            raise ValueError(f"fork_mask_2d shape {fm_arr.shape} != score_mask shape {sm_np.shape}")
        fm_np = fm_arr

    row_kl = np.zeros(n_rows, dtype=np.float64)
    row_cliff_1nat = np.zeros(n_rows, dtype=np.float64)
    row_cliff_2nat = np.zeros(n_rows, dtype=np.float64)
    row_tail_excess_1nat = np.zeros(n_rows, dtype=np.float64)
    row_cvar5_kl = np.zeros(n_rows, dtype=np.float64)
    row_cvar99_kl = np.zeros(n_rows, dtype=np.float64)
    row_top1_hits = np.zeros(n_rows, dtype=np.int64)
    row_top1_match = np.zeros(n_rows, dtype=np.float64)
    row_flip_regret = np.zeros(n_rows, dtype=np.float64)
    row_hard_flip = np.zeros(n_rows, dtype=np.float64)
    row_hcf_hits = np.zeros(n_rows, dtype=np.int64)
    row_hcf_eligible = np.zeros(n_rows, dtype=np.int64)
    row_rkl = np.zeros(n_rows, dtype=np.float64)
    row_teacher_entropy = np.zeros(n_rows, dtype=np.float64)
    row_student_entropy = np.zeros(n_rows, dtype=np.float64)
    row_delta_h = np.zeros(n_rows, dtype=np.float64)
    row_ep_q = np.zeros(n_rows, dtype=np.float64)
    row_lse_grid = np.zeros((n_rows, n_beta), dtype=np.float64)
    row_conf_tokens = np.zeros((n_rows, 3), dtype=np.int64)
    row_conf_kl = np.zeros((n_rows, 3), dtype=np.float64)
    row_conf_delta_h = np.zeros((n_rows, 3), dtype=np.float64)

    # Gap 4: close-margin flips, margin buckets, tool-fork slice, and turn-depth buckets
    row_close_margin_tokens = np.zeros(n_rows, dtype=np.int64)
    row_close_margin_flips = np.zeros(n_rows, dtype=np.int64)
    row_close_margin_flip_rate = np.full(n_rows, np.nan, dtype=np.float64)
    row_margin_bucket_tokens = np.zeros((n_rows, n_mb), dtype=np.int64)
    row_margin_bucket_flips = np.zeros((n_rows, n_mb), dtype=np.int64)
    row_margin_bucket_kl = np.zeros((n_rows, n_mb), dtype=np.float64)
    row_fork_tokens = np.zeros(n_rows, dtype=np.int64)
    row_fork_top1_hits = np.zeros(n_rows, dtype=np.int64)
    row_fork_kl = np.zeros(n_rows, dtype=np.float64)
    row_fork_close_margin_tokens = np.zeros(n_rows, dtype=np.int64)
    row_fork_close_margin_flips = np.zeros(n_rows, dtype=np.int64)
    row_turn_tokens = np.zeros((n_rows, n_tb), dtype=np.int64)
    row_turn_kl = np.zeros((n_rows, n_tb), dtype=np.float64)
    row_turn_cliff_1nat = np.zeros((n_rows, n_tb), dtype=np.float64)
    row_turn_hard_flip_hits = np.zeros((n_rows, n_tb), dtype=np.int64)
    row_turn_close_margin_tokens = np.zeros((n_rows, n_tb), dtype=np.int64)
    row_turn_close_margin_flips = np.zeros((n_rows, n_tb), dtype=np.int64)

    pos = 0
    for r in range(n_rows):
        cnt = int(row_counts[r])
        if cnt == 0:
            continue
        sl = slice(pos, pos + cnt)
        pos += cnt
        k = kl_vals[sl]
        t1_arr = top1_vals[sl]
        hf_arr = hard_flip_vals[sl]
        row_kl[r] = float(k.mean())
        row_cliff_1nat[r] = float((k >= CLIFF_1NAT_THRESH).mean())
        row_cliff_2nat[r] = float((k >= CLIFF_2NAT_THRESH).mean())
        row_tail_excess_1nat[r] = float(np.maximum(k - CLIFF_1NAT_THRESH, 0.0).mean())
        row_cvar5_kl[r] = compute_cvar(k, 0.05)
        row_cvar99_kl[r] = compute_cvar(k, 0.01)
        t1 = int(t1_arr.sum())
        row_top1_hits[r] = t1
        row_top1_match[r] = float(t1 / cnt)
        row_flip_regret[r] = float(regret_vals[sl].mean())
        row_hard_flip[r] = float(hf_arr.mean())
        row_hcf_eligible[r] = int(hcf_elig_vals[sl].sum())
        row_hcf_hits[r] = int(hcf_hit_vals[sl].sum())
        row_rkl[r] = float(rkl_vals[sl].mean())
        row_teacher_entropy[r] = float(hp_vals[sl].mean())
        row_student_entropy[r] = float(hq_vals[sl].mean())
        row_delta_h[r] = float(dh_vals[sl].mean())
        row_ep_q[r] = float(ep_q_vals[sl].mean())
        row_lse_grid[r] = lse_vals[sl].mean(axis=0)
        cb = conf_vals[sl]
        dh = dh_vals[sl]
        for b in range(3):
            bm = cb == b
            bc = int(bm.sum())
            row_conf_tokens[r, b] = bc
            if bc > 0:
                row_conf_kl[r, b] = float(k[bm].mean())
                row_conf_delta_h[r, b] = float(dh[bm].mean())

        cm_r = close_margin_vals[sl] if has_margin else None
        cmf_r = close_margin_flip_vals[sl] if has_margin else None
        if has_margin and cm_r is not None and cmf_r is not None:
            cm_cnt = int(cm_r.sum())
            cmf_cnt = int(cmf_r.sum())
            row_close_margin_tokens[r] = cm_cnt
            row_close_margin_flips[r] = cmf_cnt
            if cm_cnt > 0:
                row_close_margin_flip_rate[r] = float(cmf_cnt / cm_cnt)

        if has_margin_buckets and margin_bucket_vals is not None:
            mb_r = margin_bucket_vals[sl]
            flips_r = ~t1_arr
            for b in range(n_mb):
                bm = mb_r == b
                bc = int(bm.sum())
                row_margin_bucket_tokens[r, b] = bc
                if bc > 0:
                    row_margin_bucket_flips[r, b] = int(flips_r[bm].sum())
                    row_margin_bucket_kl[r, b] = float(k[bm].mean())

        if fm_np is not None:
            fm_active = fm_np[r][sm_np[r]]
            fc = int(fm_active.sum())
            row_fork_tokens[r] = fc
            if fc > 0:
                row_fork_top1_hits[r] = int(t1_arr[fm_active].sum())
                row_fork_kl[r] = float(k[fm_active].mean())
                if cm_r is not None and cmf_r is not None:
                    row_fork_close_margin_tokens[r] = int(cm_r[fm_active].sum())
                    row_fork_close_margin_flips[r] = int(cmf_r[fm_active].sum())

        tb_active = compute_turn_depth_buckets_1d(sm_np[r])[sm_np[r]]
        for tb in range(n_tb):
            tm = tb_active == tb
            tc = int(tm.sum())
            row_turn_tokens[r, tb] = tc
            if tc > 0:
                row_turn_kl[r, tb] = float(k[tm].mean())
                row_turn_cliff_1nat[r, tb] = float((k[tm] >= CLIFF_1NAT_THRESH).mean())
                row_turn_hard_flip_hits[r, tb] = int(hf_arr[tm].sum())
                if cm_r is not None and cmf_r is not None:
                    row_turn_close_margin_tokens[r, tb] = int(cm_r[tm].sum())
                    row_turn_close_margin_flips[r, tb] = int(cmf_r[tm].sum())

    out: dict[str, np.ndarray] = {
        "row_tokens": row_counts,
        "row_kl": row_kl,
        "row_cliff_1nat": row_cliff_1nat,
        "row_cliff_2nat": row_cliff_2nat,
        "row_tail_excess_1nat": row_tail_excess_1nat,
        "row_cvar5_kl": row_cvar5_kl,
        "row_cvar99_kl": row_cvar99_kl,
        "row_top1_hits": row_top1_hits,
        "row_top1_match": row_top1_match,
        "row_flip_regret": row_flip_regret,
        "row_hard_flip": row_hard_flip,
        "row_hard_flip_05": row_hard_flip,
        "row_hcf_hits": row_hcf_hits,
        "row_hcf_eligible": row_hcf_eligible,
        "row_rkl": row_rkl,
        "row_reverse_kl": row_rkl,
        "row_teacher_entropy": row_teacher_entropy,
        "row_student_entropy": row_student_entropy,
        "row_delta_h": row_delta_h,
        "row_entropy_delta": row_delta_h,
        "row_ep_q": row_ep_q,
        "row_lse_grid": row_lse_grid,
        "row_conf_tokens": row_conf_tokens,
        "row_conf_kl": row_conf_kl,
        "row_conf_delta_h": row_conf_delta_h,
        "row_turn_tokens": row_turn_tokens,
        "row_turn_kl": row_turn_kl,
        "row_turn_cliff_1nat": row_turn_cliff_1nat,
        "row_turn_hard_flip_hits": row_turn_hard_flip_hits,
    }
    if has_margin:
        out["row_close_margin_tokens"] = row_close_margin_tokens
        out["row_close_margin_flips"] = row_close_margin_flips
        out["row_close_margin_flip_rate"] = row_close_margin_flip_rate
        out["row_turn_close_margin_tokens"] = row_turn_close_margin_tokens
        out["row_turn_close_margin_flips"] = row_turn_close_margin_flips
    if has_margin_buckets:
        out["row_margin_bucket_tokens"] = row_margin_bucket_tokens
        out["row_margin_bucket_flips"] = row_margin_bucket_flips
        out["row_margin_bucket_kl"] = row_margin_bucket_kl
    if fm_np is not None:
        out["row_fork_tokens"] = row_fork_tokens
        out["row_fork_top1_hits"] = row_fork_top1_hits
        out["row_fork_kl"] = row_fork_kl
        if has_margin:
            out["row_fork_close_margin_tokens"] = row_fork_close_margin_tokens
            out["row_fork_close_margin_flips"] = row_fork_close_margin_flips
    return out


@contextmanager
def _fp32_bf16_matmul_reduction(torch_mod: Any):
    """Disable cuBLASLt BF16 split-K reduced-precision reduction during lm_head projection.

    On CUDA 13.0+ (Blackwell sm_120), allow_bf16_reduced_precision_reduction=True can
    dispatch a BF16 split-K GEMM at logit_chunk=256 that shifts short-row teacher entropy
    by >1e-3 nats on bit-identical teacher activations.
    """
    matmul = getattr(getattr(getattr(torch_mod, "backends", None), "cuda", None), "matmul", None)
    prev = getattr(matmul, "allow_bf16_reduced_precision_reduction", None)
    if prev is None:
        yield
        return
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = prev


def score_activations_against_teacher(
    teacher_acts: dict[str, Any],
    cand_acts: dict[str, Any],
    inputs: dict[str, dict[str, Any]],
    orig_head: Any,
    cand_head: Any,
    dev: Any,
    *,
    logit_chunk: int = 256,
    n_fast_rows: int = 140,
    cand_logit_fn: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict[str, float], dict[str, Any]]:
    """Unified full-vocab scorer across all slices in ``inputs``.

    Returns:
      - ``kl_arrays``: dict of ``float64 [N, seq-1]`` with strictly ``0.0`` on unscored slots
      - ``aux_arrays``: dict of per-slice row-level metric dicts (ready for ``save_aux_metrics``)
      - ``top1_rates``: exact token-weighted per-slice & union Top-1 rates (never copied!)
      - ``summary_metrics``: slice-level summary diagnostics (including ``beta_star`` & ``NKL``)
    """
    import torch
    import torch.nn.functional as F

    kl_arrays: dict[str, np.ndarray] = {}
    aux_arrays: dict[str, dict[str, np.ndarray]] = {}
    top1_rates: dict[str, float] = {}
    summary_metrics: dict[str, Any] = {}

    if not inputs:
        raise ValueError("Missing requested input slices")
    orig_head_dev = orig_head.to(dev)
    cand_head_dev = cand_head.to(dev)
    n_beta = len(BETA_GRID)

    with torch.no_grad(), _fp32_bf16_matmul_reduction(torch):
        for k in inputs:
            if k not in teacher_acts or k not in cand_acts:
                raise ValueError(f"Missing requested activation slice {k}")
            entry = inputs[k]
            sm_raw = entry.get("sm", entry.get("score_mask"))
            sm_np = np.asarray(sm_raw, dtype=np.bool_)
            if sm_np.ndim != 2 or not sm_np.any():
                raise ValueError(f"Missing or empty 2D score mask for {k}")
            expected_positions = np.flatnonzero(sm_np)
            # Collapsed hidden states carry no intrinsic coordinates. Require both
            # extraction receipts in the original order, not just matching counts.
            for key in ("teacher_positions", "candidate_positions"):
                positions = np.asarray(entry.get(key))
                if positions.dtype.kind not in "iu" or not np.array_equal(positions, expected_positions):
                    raise ValueError(f"{k}: missing or misaligned {key}")
            g_act = teacher_acts[k]
            q_act = cand_acts[k]
            n_tot = int(g_act.shape[0])
            expected = int(sm_np.sum())
            if n_tot != int(q_act.shape[0]) or n_tot != expected:
                raise RuntimeError(
                    f"Active token count mismatch on {k}: teacher={n_tot}, cand={int(q_act.shape[0])}, mask={expected}"
                )

            kl_vals = np.empty(n_tot, dtype=np.float64)
            rkl_vals = np.empty(n_tot, dtype=np.float64)
            hp_vals = np.empty(n_tot, dtype=np.float64)
            hq_vals = np.empty(n_tot, dtype=np.float64)
            dh_vals = np.empty(n_tot, dtype=np.float64)
            top1_vals = np.empty(n_tot, dtype=np.bool_)
            regret_vals = np.empty(n_tot, dtype=np.float64)
            hard_flip_vals = np.empty(n_tot, dtype=np.bool_)
            hcf_elig_vals = np.empty(n_tot, dtype=np.bool_)
            hcf_hit_vals = np.empty(n_tot, dtype=np.bool_)
            close_margin_vals = np.empty(n_tot, dtype=np.bool_)
            close_margin_flip_vals = np.empty(n_tot, dtype=np.bool_)
            margin_bucket_vals = np.empty(n_tot, dtype=np.int8)
            conf_vals = np.empty(n_tot, dtype=np.int8)
            ep_q_vals = np.empty(n_tot, dtype=np.float64)
            lse_vals = np.empty((n_tot, n_beta), dtype=np.float64)

            for c0 in range(0, n_tot, logit_chunk):
                c1 = min(n_tot, c0 + logit_chunk)
                ol = F.linear(g_act[c0:c1].to(dev, orig_head_dev.dtype), orig_head_dev)
                if cand_logit_fn is not None:
                    ql = cand_logit_fn(q_act[c0:c1].to(dev))
                else:
                    ql = F.linear(q_act[c0:c1].to(dev, cand_head_dev.dtype), cand_head_dev)
                m = score_logit_chunk(ol, ql)
                kl_vals[c0:c1] = m["kl"].cpu().numpy()
                rkl_vals[c0:c1] = m["rkl"].cpu().numpy()
                hp_vals[c0:c1] = m["teacher_entropy"].cpu().numpy()
                hq_vals[c0:c1] = m["student_entropy"].cpu().numpy()
                dh_vals[c0:c1] = m["delta_h"].cpu().numpy()
                top1_vals[c0:c1] = m["top1_match"].cpu().numpy()
                regret_vals[c0:c1] = m["flip_regret"].cpu().numpy()
                hard_flip_vals[c0:c1] = m["hard_flip"].cpu().numpy()
                hcf_elig_vals[c0:c1] = m["hcf_eligible"].cpu().numpy()
                hcf_hit_vals[c0:c1] = m["hcf_hit"].cpu().numpy()
                close_margin_vals[c0:c1] = m["close_margin"].cpu().numpy()
                close_margin_flip_vals[c0:c1] = m["close_margin_flip"].cpu().numpy()
                margin_bucket_vals[c0:c1] = m["margin_bucket"].cpu().numpy()
                conf_vals[c0:c1] = m["conf_bucket"].cpu().numpy()
                ep_q_vals[c0:c1] = m["ep_q"].cpu().numpy()
                lse_vals[c0:c1] = m["lse_grid"].cpu().numpy()

            kl_2d = np.zeros(sm_np.shape, dtype=np.float64)
            kl_2d[sm_np] = kl_vals
            kl_arrays[k] = kl_2d

            fm_raw = inputs[k].get("fork_mask")
            fm_np = (
                fm_raw.numpy().astype(np.bool_)
                if fm_raw is not None and hasattr(fm_raw, "numpy")
                else (np.asarray(fm_raw, dtype=np.bool_) if fm_raw is not None else None)
            )
            aux = _aggregate_slice_rows(
                sm_np,
                kl_vals,
                rkl_vals,
                hp_vals,
                hq_vals,
                dh_vals,
                top1_vals,
                regret_vals,
                hard_flip_vals,
                hcf_elig_vals,
                hcf_hit_vals,
                conf_vals,
                ep_q_vals,
                lse_vals,
                close_margin_vals=close_margin_vals,
                close_margin_flip_vals=close_margin_flip_vals,
                margin_bucket_vals=margin_bucket_vals,
                fork_mask_2d=fm_np,
            )
            aux_arrays[k] = aux
            top1_rates[k] = float(top1_vals.mean()) if n_tot > 0 else None

            def student_chunks():
                for start in range(0, n_tot, logit_chunk):
                    if cand_logit_fn is not None:
                        yield cand_logit_fn(q_act[start:start + logit_chunk].to(dev))
                    else:
                        hidden = q_act[start:start + logit_chunk].to(dev, cand_head_dev.dtype)
                        yield F.linear(hidden, cand_head_dev)

            opt_beta = solve_optimal_beta(
                float(hp_vals.mean()),
                float(ep_q_vals.mean()),
                lse_vals.mean(axis=0),
                student_logits=student_chunks,
            )
            c1_rate = float((kl_vals >= CLIFF_1NAT_THRESH).mean()) if n_tot > 0 else 0.0
            c2_rate = float((kl_vals >= CLIFF_2NAT_THRESH).mean()) if n_tot > 0 else 0.0
            mean_kl = float(kl_vals.mean()) if n_tot > 0 else 0.0
            mean_hp = float(hp_vals.mean()) if n_tot > 0 else 0.0
            mean_rkl = float(rkl_vals.mean()) if n_tot > 0 else 0.0
            hcf_e = int(hcf_elig_vals.sum())
            cm_tot = int(close_margin_vals.sum())
            cm_flips = int(close_margin_flip_vals.sum())
            by_mb: dict[str, dict[str, float | int | None]] = {}
            for bi, bname in enumerate(MARGIN_BUCKET_NAMES):
                bm = margin_bucket_vals == bi
                bc = int(bm.sum())
                by_mb[bname] = {
                    "tokens": bc,
                    "flip_rate": float((~top1_vals[bm]).mean()) if bc > 0 else None,
                    "mean_kl": float(kl_vals[bm].mean()) if bc > 0 else None,
                }
            ranked_kl = kl_vals
            if "tier_ids" in entry:
                tiers = np.asarray(entry["tier_ids"])
                if tiers.shape != (len(sm_np),) or not np.isin(tiers, (0, 1, 2)).all():
                    raise ValueError(f"{k}: invalid tier IDs")
                ranked_kl = kl_2d[sm_np & (tiers != 2)[:, None]]
            summary_metrics[k] = {
                "kl_mode": KL_MODE_EXACT,
                "scored_tokens": n_tot,
                "mean_kl": mean_kl,
                "mean_rkl": mean_rkl,
                "rkl_fkl_ratio": float(mean_rkl / mean_kl) if mean_kl > 1e-12 else None,
                "teacher_entropy": mean_hp,
                "student_entropy": float(hq_vals.mean()) if n_tot > 0 else 0.0,
                "delta_h": float(dh_vals.mean()) if n_tot > 0 else 0.0,
                "nkl": compute_nkl(mean_kl, mean_hp),
                "top1_match_rate": top1_rates[k],
                "flip_regret": float(regret_vals.mean()) if n_tot > 0 else 0.0,
                "hard_flip_rate": float(hard_flip_vals.mean()) if n_tot > 0 else 0.0,
                "hcf_08_rate": float(hcf_hit_vals.sum() / hcf_e) if hcf_e > 0 else None,
                "close_margin_tokens": cm_tot,
                "close_margin_flip_rate": float(cm_flips / cm_tot) if cm_tot > 0 else None,
                "by_margin_bucket": by_mb,
                "cliff_1nat": c1_rate,
                "cliff_2nat": c2_rate,
                "tail_excess_1nat": float(np.maximum(kl_vals - CLIFF_1NAT_THRESH, 0.0).mean()) if n_tot > 0 else 0.0,
                "cvar5_kl": compute_cvar(ranked_kl, 0.05) if ranked_kl.size else None,
                "cvar99_kl": compute_cvar(ranked_kl, 0.01) if ranked_kl.size else None,
                "clean_run_1nat": compute_clean_run(c1_rate),
                "clean_run_2nat": compute_clean_run(c2_rate),
                "clean_run_1nat_zero_events": c1_rate == 0,
                "clean_run_2nat_zero_events": c2_rate == 0,
                **opt_beta,
            }
            if fm_np is not None:
                ft = int(aux["row_fork_tokens"].sum())
                f_cm = int(aux["row_fork_close_margin_tokens"].sum())
                f_cmf = int(aux["row_fork_close_margin_flips"].sum())
                summary_metrics[k]["fork_tokens"] = ft
                summary_metrics[k]["fork_top1_match_rate"] = (
                    float(aux["row_fork_top1_hits"].sum() / ft) if ft > 0 else None
                )
                summary_metrics[k]["fork_close_margin_tokens"] = f_cm
                summary_metrics[k]["fork_close_margin_flip_rate"] = (
                    float(f_cmf / f_cm) if f_cm > 0 else None
                )

    # Exact per-slice & union Top-1 rates (never copy-pasted from full_standard!)
    if "full_standard" in aux_arrays:
        fs = aux_arrays["full_standard"]
        nf = min(int(n_fast_rows), int(fs["row_tokens"].size))
        ft = int(fs["row_tokens"][:nf].sum())
        et = int(fs["row_tokens"][nf:].sum())
        if ft > 0:
            top1_rates["fast_core"] = float(fs["row_top1_hits"][:nf].sum() / ft)
        if et > 0:
            top1_rates["full_extension"] = float(fs["row_top1_hits"][nf:].sum() / et)
        if "long_32k" in aux_arrays:
            lg = aux_arrays["long_32k"]
            tot_t = int(fs["row_tokens"].sum() + lg["row_tokens"].sum())
            tot_h = int(fs["row_top1_hits"].sum() + lg["row_top1_hits"].sum())
            if tot_t > 0:
                top1_rates["full_release"] = float(tot_h / tot_t)
    if "proc_fast" in aux_arrays:
        pf = aux_arrays["proc_fast"]
        tot_t = int(pf["row_tokens"].sum())
        tot_h = int(pf["row_top1_hits"].sum())
        if "proc_long" in aux_arrays:
            pl = aux_arrays["proc_long"]
            tot_t += int(pl["row_tokens"].sum())
            tot_h += int(pl["row_top1_hits"].sum())
        if tot_t > 0:
            top1_rates["procedural"] = float(tot_h / tot_t)

    return kl_arrays, aux_arrays, top1_rates, summary_metrics


def save_aux_metrics(path: Path | str, aux: dict[str, np.ndarray]) -> Path:
    """Save companion ``*_aux.npz`` per-row metric bundle."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out), **aux)
    return out


def load_aux_metrics(path: Path | str) -> dict[str, np.ndarray]:
    """Load companion ``*_aux.npz`` per-row metric bundle."""
    with np.load(str(path)) as z:
        return {k: z[k] for k in z.files}
