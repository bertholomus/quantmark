#!/usr/bin/env python3
"""Unit tests for QuantMark v1.0 render_card.py and build_leaderboard.py.

Covers:
  - Single-arm card rendering (v0 graceful fallback & full v1.0 fields)
  - Dual readout (Macro KL + Fidelity % + Clean Run + Effective BPW), NKL, Floor, 5 Readiness pills
  - Removal of noisy eval-harness Peak VRAM & Runtime from cards & leaderboard
  - Benchmax status coloring for OK / WATCH / ALARM / FLAG / UNAVAILABLE
  - Native `--compare-card` H2H paired diff card rendering (diverging bars, CI sig, v1.0 diagnostics)
  - BPW Pareto Frontier & `delta_bpw_eq` math
  - `--public` scrub hygiene, visibility="private" filtering, stale PNG cleanup, and standalone assets
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from quant.kl_eval import build_leaderboard as bl
from quant.kl_eval import render_card as rc


def _make_domain_block(base_kl: float = 0.05) -> dict[str, dict[str, Any]]:
    mults = {
        "agentic": 0.95,
        "code": 0.78,
        "multilingual": 1.75,
        "prose": 0.82,
        "realmark_sessions": 1.35,
        "reasoning": 0.65,
        "canary_legal": 0.92,
        "canary_literary": 1.60,
        "canary_scientific": 0.75,
        "canary_syslogs": 0.42,
    }
    out: dict[str, dict[str, Any]] = {}
    for d, m in mults.items():
        out[d] = {
            "rows": 42,
            "scored_tokens": 50_000,
            "mean_kl": round(base_kl * m, 6),
            "is_canary": d.startswith("canary_"),
        }
    return out


def _write_arm(
    root: Path,
    slug: str,
    *,
    arm: str | None = None,
    family: str = "qwen4",
    fmt: str = "exlr8",
    ple_mode: str = "nf4_row",
    macro_kl: float = 0.055,
    bm_status: str = "OK",
    v1_fields: bool = False,
    effective_bpw: float | None = None,
    routed_bpw: float | None = None,
    disk_size_gib: float | None = None,
    visibility: str = "public",
    include_detail_rows: bool = True,
    hf_repo: str | None = None,
) -> Path:
    arm_dir = root / slug
    scores_dir = arm_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    by_dom = _make_domain_block(macro_kl)
    core_kl = sum(v["mean_kl"] for k, v in by_dom.items() if not v["is_canary"]) / 6.0
    can_kl = sum(v["mean_kl"] for k, v in by_dom.items() if v["is_canary"]) / 4.0
    macro_all = sum(v["mean_kl"] for v in by_dom.values()) / 10.0

    by_dom_gap = {}
    for d, info in by_dom.items():
        by_dom_gap[d] = {
            "public_mean": info["mean_kl"] * 0.98,
            "private_mean": info["mean_kl"] * (1.28 if (bm_status == "ALARM" and d == "code") else 1.02),
            "gap_rel_pct": 30.6 if (bm_status == "ALARM" and d == "code") else 4.1,
            "flagged": bool(bm_status == "ALARM" and d == "code"),
        }

    full_blk: dict[str, Any] = {
        "rows": 420,
        "scored_tokens": 500_000,
        "weighted_mean_kl": macro_all,
        "macro_all_kl": macro_all,
        "macro_core_kl": core_kl,
        "macro_canary_kl": can_kl,
        "by_domain": by_dom,
        "by_slice": {
            "fast_core": {"rows": 140, "scored_tokens": 150_000, "mean_kl": macro_all * 1.04},
            "full_extension": {"rows": 268, "scored_tokens": 250_000, "mean_kl": macro_all * 1.01},
            "long_32k": {"rows": 12, "scored_tokens": 100_000, "mean_kl": macro_all * 0.86},
        },
        "by_pos_bucket": {
            "0_512": {"rows": 420, "scored_tokens": 120_000, "mean_kl": macro_all * 1.15},
            "512_2048": {"rows": 350, "scored_tokens": 180_000, "mean_kl": macro_all * 1.00},
            "2048_8192": {"rows": 80, "scored_tokens": 110_000, "mean_kl": macro_all * 0.88},
            "8192_plus": {"rows": 12, "scored_tokens": 90_000, "mean_kl": macro_all * 0.78},
        },
        "benchmax_alarm": {
            "status": bm_status,
            "private_to_public_ratio": 1.18 if bm_status == "ALARM" else 1.01,
            "gap_rel_pct": 18.0 if bm_status == "ALARM" else 1.0,
            "ci95_rel_pct": [8.0, 26.0] if bm_status == "ALARM" else [-5.0, 7.0],
            "flagged_domains": ["code"] if bm_status == "ALARM" else [],
            "by_domain_gap": by_dom_gap,
        },
    }

    if v1_fields:
        full_blk.update(
            {
                "fidelity_pct": 100.0 * math.exp(-macro_all),
                "cliff_rate_1": 0.00526,
                "cliff_rate_2": 0.00132,
                "tail_kl_1": 0.00981,
                "cvar5_kl": 0.4123,
                "expected_clean_run": 190.1,
                "expected_clean_run_2": 757.6,
                "control_kl": 0.2145,
                "beta_ctx": {"ratio": -0.0037, "doubling_slope": -0.0012, "status": "OK"},
                "teacher_entropy": 0.945,
                "nkl": macro_all / 0.945,
                "top1_match_rate": 0.924,
                "flip_regret": 0.0112,
                "hard_flip_05": 0.0031,
                "kl_irrev": macro_all * 0.92,
                "beta_star": 1.04,
                "calib_trap_kl": 0.041,
                "calib_trap_ratio": 1.25,
                "token_quantiles": {
                    "p50": 0.0081,
                    "p95": 0.2140,
                    "p99": 0.7120,
                    "p999": 2.3100,
                    "max": 11.4200,
                },
            }
        )

    summary = {
        "pack_sha256": "5f21d63588ba99887766554433221100aabbccddeeff00112233445566778899",
        "full_release": full_blk,
        "fast_core": {**full_blk, "rows": 140, "scored_tokens": 150_000},
    }
    (scores_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    if include_detail_rows:
        detail = {
            "pack_sha256": summary["pack_sha256"],
            "row_ids": [f"fast_core:{i}" for i in range(6)],
            "row_kl": [0.255, 0.241, 0.239, 0.210, 0.195, 0.045],
            "row_domains": [
                "realmark_sessions",
                "realmark_sessions",
                "realmark_sessions",
                "canary_literary",
                "canary_literary",
                "code",
            ],
            "row_tiers": ["private_vault", "public", "public", "private_vault", "public", "public"],
            "row_tokens": [81, 76, 65, 2033, 1428, 3100],
            "row_slices": ["fast_core"] * 6,
            "row_teacher_entropy": [0.95, 0.97, 0.99, 1.01, 1.03, 1.05],
        }
        (scores_dir / "full_release.json").write_text(json.dumps(detail), encoding="utf-8")
        (scores_dir / "fast_core.json").write_text(json.dumps(detail), encoding="utf-8")

    run_meta: dict[str, Any] = {
        "arm": arm or slug,
        "family": family,
        "format": fmt,
        "ple_mode": ple_mode,
        "hardware": "rtx5090-32g",
        "visibility": visibility,
        "teacher_repo": "Qwen/Qwen4-35B-A3B",
        "teacher_revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        "teacher_dtype": "bf16",
        "kl_dtype": "fp64",
        "peak_vram_gib": 20.39,
        "timings_sec": {"quant": {"total": 505.0}, "teacher": {"total": 850.0}},
        "top1_match_rate": {"full_standard": 0.9114, "long_32k": 0.9350},
    }
    if effective_bpw is not None:
        run_meta["effective_bpw"] = effective_bpw
    if routed_bpw is not None:
        run_meta["routed_bpw"] = routed_bpw
    if disk_size_gib is not None:
        run_meta["disk_size_gib"] = disk_size_gib
    if hf_repo is not None:
        run_meta["model_id_or_path"] = hf_repo
    (arm_dir / "run_meta.json").write_text(json.dumps(run_meta), encoding="utf-8")
    return arm_dir


def _write_compare(
    root: Path,
    filename: str,
    *,
    base_arm: str = "qwen4-ref-k3",
    cand_arm: str = "qwen4-exlr8-k3",
    verdict: str = "PASS",
    bm_status: str = "OK",
    base_kl: float = 0.06053,
    cand_kl: float = 0.05503,
    include_v1_meta: bool = True,
) -> Path:
    by_dom = {}
    for i, d in enumerate(rc.DOMAIN_ORDER):
        # Make 2 domains non-significant (CI spans 0) and 8 significant wins
        if d in ("agentic", "realmark_sessions"):
            ci = [-7.2, 12.4]
            drel = -1.8
            wr = 0.45
        else:
            drel = -8.5 - i * 1.1
            ci = [drel - 2.0, drel + 1.8]
            wr = 0.85
        by_dom[d] = {
            "is_canary": d.startswith("canary_"),
            "base_mean": base_kl * (1.0 + 0.03 * i),
            "cand_mean": base_kl * (1.0 + 0.03 * i) * (1.0 + drel / 100.0),
            "delta_rel_pct": drel,
            "ci95_rel_pct": ci,
            "win_rate": wr,
        }

    payload: dict[str, Any] = {
        "pack_sha256": "5f21d63588ba99887766554433221100aabbccddeeff00112233445566778899",
        "verdict": verdict,
        "verdict_reason": "Macro KL improved -9.09% with 0 regressions.",
        "macro_all": {
            "base_macro_kl": base_kl,
            "cand_macro_kl": cand_kl,
            "delta_abs": cand_kl - base_kl,
            "delta_rel_pct": 100.0 * (cand_kl - base_kl) / base_kl,
            "ci95_rel_pct": [-10.22, -2.77],
        },
        "macro_core": {"delta_rel_pct": -8.40},
        "macro_canary": {"delta_rel_pct": -10.15},
        "overall_paired_rows": {
            "n_rows": 432,
            "wins": 311,
            "losses": 121,
            "win_rate": 0.72,
            "scored_tokens": 952_401,
        },
        "by_domain": by_dom,
        "by_slice": {
            "fast_core": {"delta_rel_pct": -9.11, "base_mean": 0.064, "cand_mean": 0.058, "win_rate": 0.71},
            "full_extension": {"delta_rel_pct": -10.09, "base_mean": 0.064, "cand_mean": 0.058, "win_rate": 0.73},
            "long_32k": {"delta_rel_pct": -9.11, "base_mean": 0.048, "cand_mean": 0.043, "win_rate": 0.83},
        },
        "by_pos_bucket": {
            "0_512": {"delta_rel_pct": -10.45},
            "512_2048": {"delta_rel_pct": -9.38},
            "2048_8192": {"delta_rel_pct": -7.90},
            "8192_plus": {"delta_rel_pct": -9.51},
        },
        "by_tier": {
            "public": {"delta_rel_pct": -9.66, "base_mean": 0.061, "cand_mean": 0.055},
            "private_vault": {"delta_rel_pct": -9.45, "base_mean": 0.059, "cand_mean": 0.053},
        },
        "benchmax_alarm": {
            "status": bm_status,
            "did_rel_pp": 12.5 if bm_status == "ALARM" else (6.2 if bm_status == "WATCH" else -0.31),
            "reason": "Public and private vault moved in lockstep.",
        },
        "regressions": [] if verdict == "PASS" else [{"scope": "code"}],
    }
    if include_v1_meta:
        payload["baseline_meta"] = {
            "arm": base_arm,
            "teacher_repo": "Qwen/Qwen4-35B-A3B",
            "effective_bpw": 3.00,
        }
        payload["candidate_meta"] = {
            "arm": cand_arm,
            "teacher_repo": "Qwen/Qwen4-35B-A3B",
            "effective_bpw": 3.08,
        }
        payload["paired_diagnostics"] = {
            "cliff_rate_1": {"delta_rel_pct": -15.8},
            "control_kl": {"delta_rel_pct": -4.2},
            "tail_kl_1": {"delta_rel_pct": -18.4},
            "beta_ctx": {"ratio": -0.0037, "status": "OK"},
        }

    cp = root / filename
    cp.write_text(json.dumps(payload), encoding="utf-8")
    return cp


# ---------------------------------------------------------------------------
# 1. Single-Arm Card Tests (v0 fallback, v1.0 full, Benchmax colors, footnotes)
# ---------------------------------------------------------------------------

def test_render_card_v1_dual_readout_and_no_vram_runtime(tmp_path: Path) -> None:
    arm_dir = _write_arm(
        tmp_path,
        "qwen4-exlr8-k3",
        v1_fields=True,
        effective_bpw=3.08,
        disk_size_gib=14.2,
        bm_status="OK",
    )
    job, ansi, metrics = rc.prepare_arm_job(arm_dir, tmp_path / "card.png", public=True)
    plain = rc.ANSI_RE.sub("", ansi)

    # Dual readout + v1.0 headline & signals
    assert "Macro KL:" in plain
    assert "Fidelity " in plain
    assert "Clean Run 190t" in plain
    assert "3.08 eff. bpw" in plain
    assert "Floor " in plain
    assert "NKL " in plain
    for pill in ("CODE ", "AGENT ", "LONG ", "REASON ", "PROSE "):
        assert pill in plain
    assert "Cliff@1 0.53%" in plain
    assert "ControlKL 0.21450" in plain
    assert "beta_ctx -0.37% (OK)" in plain
    assert "Footprint & Receipt: 3.08 eff. bpw (14.20 GiB)" in plain
    assert "Pack: 5f21d63588ba" in plain

    # Noisy eval-harness Peak VRAM & Runtime MUST NOT appear on card
    assert "VRAM" not in plain
    assert "Runtime:" not in plain
    assert "505.0s" not in plain

    # Right plot must strictly contain position buckets, never 32K or Proc on the position axis
    assert "KL by context position" in plain
    assert [lbl for lbl, _ in metrics["pos_series"]] == ["0-512", "512-2K", "2K-8K", "8K+"]

    # Zero orphaned footnotes: every numbered superscript in footnotes appears inside the box
    box_part, fn_part = plain.split("╰", 1)
    for idx in range(1, len(metrics["footnotes"]) + 1):
        mark = rc.sup(idx)
        assert mark in fn_part
        assert mark in box_part

    assert "<!doctype html>" in job["html"]
    assert "github.com/kindlingai/quantmark" in job["html"]


def test_all_rendered_cards_include_repo_url_footer(tmp_path: Path) -> None:
    """Every rendered QuantMark card (single-arm full/fast/v0 and H2H compare) displays Kindling AI brand + repo URL footer."""
    assert rc.CARD_BRAND_LABEL == "Kindling AI · QuantMark"
    assert rc.CARD_REPO_URL == "github.com/kindlingai/quantmark"

    arm_dir = _write_arm(
        tmp_path,
        "qwen4-exlr8-footer",
        v1_fields=True,
        effective_bpw=3.08,
        disk_size_gib=14.2,
    )
    cp = _write_compare(
        tmp_path,
        "compare_qwen4_footer.json",
        base_arm="qwen4-ref-k3",
        cand_arm="qwen4-exlr8-footer",
    )

    single_full, _, _ = rc.prepare_arm_job(arm_dir, tmp_path / "full.png", prefer_slice="full_release", public=True)
    single_fast, _, _ = rc.prepare_arm_job(arm_dir, tmp_path / "fast.png", prefer_slice="fast_core", public=True)
    single_v0_dir = _write_arm(tmp_path, "qwen4-v0-footer", v1_fields=False, routed_bpw=3.0)
    single_v0, _, _ = rc.prepare_arm_job(single_v0_dir, tmp_path / "v0.png", public=False)
    compare_job, _, _ = rc.prepare_compare_job(cp, tmp_path / "h2h.png", public=True)

    for label, job in (
        ("single_full", single_full),
        ("single_fast", single_fast),
        ("single_v0", single_v0),
        ("compare_h2h", compare_job),
    ):
        doc = job["html"]
        assert "background: #13100d;" in doc, f"Missing Kindling dark canvas in {label}"
        assert '<div class="footer">' in doc, f"Missing footer container in {label}"
        assert '<span class="footer-brand">Kindling AI · QuantMark</span>' in doc, (
            f"Missing Kindling AI brand in footer of {label}"
        )
        assert '<span class="footer-url">github.com/kindlingai/quantmark</span>' in doc, (
            f"Missing repo URL in {label}"
        )
        # Footer must sit cleanly below </pre> inside .term (zero overlap with TUI body)
        pre_end = doc.index("</pre>")
        footer_start = doc.index('<div class="footer">')
        brand_pos = doc.index("Kindling AI · QuantMark")
        url_pos = doc.index("github.com/kindlingai/quantmark")
        assert pre_end < footer_start < brand_pos < url_pos
        rc.assert_clean(doc, public=True, where=label)


def test_render_card_v0_graceful_fallback(tmp_path: Path) -> None:
    arm_dir = _write_arm(
        tmp_path,
        "qwen4-exlr8-k3",
        v1_fields=False,
        effective_bpw=None,
        routed_bpw=3.0,
        bm_status="OK",
    )
    _, ansi, metrics = rc.prepare_arm_job(arm_dir, tmp_path / "v0.png", public=True)
    plain = rc.ANSI_RE.sub("", ansi)

    # Derived v1.0 signals still light up on v0 summaries
    assert "Fidelity " in plain
    assert "Floor " in plain
    assert "3.00 routed bpw" in plain
    for pill in ("CODE ", "AGENT ", "LONG ", "REASON ", "PROSE "):
        assert pill in plain
    # Missing v1.0-only fields gracefully omitted (no 'None', no 'nan')
    assert "Clean Run" not in plain
    assert "ControlKL" not in plain
    assert "None" not in plain
    assert "VRAM" not in plain
    assert metrics["expected_clean_run"] is None
    assert metrics["nkl"] is None


@pytest.mark.parametrize(
    ("status", "expected_ansi"),
    [
        ("OK", rc.GOOD),
        ("WATCH", rc.AMBER),
        ("ALARM", rc.WARNING),
        ("FLAG", rc.WARNING),
        ("UNAVAILABLE", rc.MUTED),
    ],
)
def test_render_card_benchmax_status_colors(tmp_path: Path, status: str, expected_ansi: str) -> None:
    assert rc.benchmax_ansi_color(status) == expected_ansi
    arm_dir = _write_arm(tmp_path, f"qwen4-exlr8-{status.lower()}", bm_status=status)
    _, ansi, _ = rc.prepare_arm_job(arm_dir, tmp_path / "bm.png", public=True)
    # Headline Benchmax status MUST be painted with the exact status color (never gray MUTED for ALARM/WATCH)
    assert f"\x1b[0;{rc.BG_RGB};1;{expected_ansi}m{status}" in ansi


# ---------------------------------------------------------------------------
# 2. Native `--compare-card` H2H Paired Diff Card Tests
# ---------------------------------------------------------------------------

def test_compare_card_renders_h2h_with_diverging_bars_and_v1_diagnostics(tmp_path: Path) -> None:
    cp = _write_compare(
        tmp_path,
        "compare_qwen4_ref_vs_exlr8.json",
        base_arm="qwen4-ref-k3",
        cand_arm="qwen4-exlr8-k3",
        verdict="PASS",
        bm_status="OK",
        include_v1_meta=True,
    )
    job, ansi, cm = rc.prepare_compare_job(cp, tmp_path / "h2h.png", public=True)
    plain = rc.ANSI_RE.sub("", ansi)

    assert "QuantMark Paired H2H" in plain
    assert "qwen4-exlr8-k3 vs qwen4-ref-k3" in plain
    assert "8/10 sig. won (10 pt)" in plain
    assert "Cliff@1 -15.8%" in plain
    assert "ControlKL -4.2%" in plain
    assert "beta_ctx -0.37% (OK)" in plain
    assert "█" in plain  # significant domains get solid bar
    assert "▒" in plain  # CI-spanning domains get shaded bar
    assert "badge-pass" in job["html"]
    assert cm["sig_wins"] == 8
    assert cm["pt_wins"] == 10


@pytest.mark.parametrize(
    ("verdict", "bm_status", "badge_cls", "bm_ansi"),
    [
        ("REJECT", "ALARM", "badge-reject", rc.WARNING),
        ("INCONCLUSIVE", "WATCH", 'class="badge"', rc.AMBER),
    ],
)
def test_compare_card_verdict_and_benchmax_alarm_watch(
    tmp_path: Path, verdict: str, bm_status: str, badge_cls: str, bm_ansi: str
) -> None:
    cp = _write_compare(
        tmp_path,
        f"compare_qwen4_{bm_status.lower()}.json",
        verdict=verdict,
        bm_status=bm_status,
    )
    job, ansi, _ = rc.prepare_compare_job(cp, tmp_path / "h2h.png", public=True)
    assert badge_cls in job["html"]
    assert f"\x1b[0;{rc.BG_RGB};1;{bm_ansi}m{bm_status}" in ansi


def test_compare_card_public_scrub_rejects_banned_tokens(tmp_path: Path) -> None:
    banned_arm = "qwen4-c001-k3"
    cp = _write_compare(
        tmp_path,
        "compare_qwen4_bad.json",
        base_arm=banned_arm,
        cand_arm="qwen4-exlr8-k3",
    )
    with pytest.raises(ValueError, match="Public scrub violation"):
        rc.prepare_compare_job(cp, tmp_path / "h2h.png", public=True)


def test_public_community_shootout_arms_pass_visibility_gating_while_internal_stays_banned(tmp_path: Path) -> None:
    res = tmp_path / "results"
    for slug, fmt in (
        ("qwen4-unsloth-ud-q4-k-xl", "gguf"),
        ("qwen4-bartowski-exl3-3bpw", "exl3"),
        ("qwen4-atomicchat-dyn2", "gguf"),
        ("qwen4-ista-gsq-rco-iq3-xxs", "gguf"),
        ("qwen4-bartowski-q4-k-m", "gguf"),
        ("qwen4-nvidia-nvfp4", "nvfp4"),
        ("qwen4-dwarfstar-q4-k", "gguf"),
        ("qwen4-exlr8-k3", "exlr8"),
    ):
        _write_arm(res, slug, fmt=fmt, macro_kl=0.055, effective_bpw=3.5, v1_fields=True, visibility="public")
    # Explicitly private community arm must still be excluded
    _write_arm(res, "qwen4-unsloth-draft", fmt="gguf", macro_kl=0.060, effective_bpw=3.0, visibility="private")
    # Unlisted local FITQ arm must be excluded even if mistakenly tagged public
    _write_arm(res, "qwen4-local-fitq-k3", fmt="exlr8", macro_kl=0.048, effective_bpw=3.0, visibility="public")

    out_dir = tmp_path / "pub_shootout"
    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=out_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )
    slugs = sorted(a["slug"] for a in payload["arms"])
    assert len(slugs) == 8
    assert "qwen4-unsloth-ud-q4-k-xl" in slugs
    assert "qwen4-bartowski-exl3-3bpw" in slugs
    assert "qwen4-nvidia-nvfp4" in slugs
    assert "qwen4-dwarfstar-q4-k" in slugs
    assert "qwen4-unsloth-draft" not in slugs
    assert "qwen4-local-fitq-k3" not in slugs
    rc.assert_clean((out_dir / "data" / "leaderboard.json").read_text(encoding="utf-8"), public=True)


# ---------------------------------------------------------------------------
# 3. Leaderboard, Pareto Frontier, Benchmax UI & `--public` Scrub Tests
# ---------------------------------------------------------------------------

def test_pareto_frontier_and_delta_bpw_eq(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _write_arm(res, "qwen4-k2", macro_kl=0.090, effective_bpw=2.45, disk_size_gib=11.0)
    _write_arm(res, "qwen4-k3-par", macro_kl=0.050, effective_bpw=3.00, disk_size_gib=13.5)
    _write_arm(res, "qwen4-k3-dom", macro_kl=0.056, effective_bpw=3.05, disk_size_gib=13.7)
    _write_arm(res, "qwen4-k4", macro_kl=0.028, effective_bpw=4.00, disk_size_gib=18.0)
    _write_arm(res, "qwen4-nobpw", macro_kl=0.062, effective_bpw=None, routed_bpw=None)

    out_dir = tmp_path / "out"
    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=out_dir,
        public=False,
        skip_cards=True,
        assets_src=tmp_path / "missing_assets_dir",
    )

    by_slug = {a["slug"]: a for a in payload["arms"]}
    assert by_slug["qwen4-k2"]["full"]["is_pareto_optimal"] is True
    assert by_slug["qwen4-k3-par"]["full"]["is_pareto_optimal"] is True
    assert by_slug["qwen4-k4"]["full"]["is_pareto_optimal"] is True
    assert by_slug["qwen4-k3-dom"]["full"]["is_pareto_optimal"] is False
    assert by_slug["qwen4-nobpw"]["full"]["is_pareto_optimal"] is False

    # Frontier-pushing interior point saves bits (> 0); dominated point costs extra bits (< 0)
    assert by_slug["qwen4-k3-par"]["full"]["delta_bpw_eq"] > 0.0
    assert by_slug["qwen4-k3-dom"]["full"]["delta_bpw_eq"] < 0.0
    # Endpoints do not extrapolate
    assert by_slug["qwen4-k2"]["full"]["delta_bpw_eq"] is None
    assert by_slug["qwen4-k4"]["full"]["delta_bpw_eq"] is None

    # Kindling AI brand SVGs created even when assets_src does not exist (embedded fallback)
    assert (out_dir / "assets" / "favicon.svg").is_file()
    assert (out_dir / "assets" / "kindling-lockup-on-dark.svg").is_file()


def test_leaderboard_html_open_minimal_ui_and_hygiene(tmp_path: Path) -> None:
    html_text = bl.build_index_html(public=True)
    # Kindling AI branding matching BusinessMark's dark editorial design system
    assert "<title>QuantMark Leaderboard · Kindling AI</title>" in html_text
    assert 'src="./assets/kindling-lockup-on-dark.svg"' in html_text
    assert 'data-theme="dark"' in html_text
    assert "--canvas: #13100D;" in html_text
    assert "--ember: #FF6B1A;" in html_text
    assert "Kindling AI · QuantMark Open Quantization Benchmark" in html_text
    # Benchmax ALARM / WATCH / OK classes wired cleanly
    assert ".bm-watch" in html_text
    assert 'if (s === "WATCH") return "bm-watch"' in html_text
    assert 'if (s === "ALARM" || s === "FLAG" || s === "FAIL" || s === "ALERT") return "bm-flag"' in html_text
    # Hardware presets + table + mobile cards + Pareto toggle + Detail Drawer (10 domains, compare, card, appendix)
    for tok in (
        'id="kpi-grid"',
        'id="hw-preset-bar"',
        'id="mobile-cards"',
        'id="mobile-sort"',
        'id="pareto-svg"',
        'id="detail-drawer"',
        'data-dtab="domains"',
        'data-dtab="compare"',
        'data-dtab="card"',
        'data-dtab="appendix"',
        "8 GB GPU",
        "16 GB GPU",
        "32 GB GPU",
        "128 GB (1x Spark)",
        "192 GB 2x PRO 6000",
        "256 GB (2x Spark)",
        "512 GB (4x Spark)",
        "768 GB (6x Spark)",
        "1024 GB (8x Spark)",
        "prefix of <code>full_standard</code>",
    ):
        assert tok in html_text, f"Missing expected UI element: {tok}"
    assert "148,340" not in html_text
    # Eval-harness Peak VRAM & Runtime columns removed
    assert 'data-key="peak_vram"' not in html_text
    assert 'data-key="runtime"' not in html_text
    # Public mode omits private preview banner, internal toggle button, internal tags, and restricted tokens
    assert "DO NOT PUBLISH" not in html_text
    assert "PRIVATE " + "INTERNAL PREVIEW" not in html_text
    assert "public-only-btn" not in html_text
    assert "Public " + "Only" not in html_text
    assert ">" + "INTERNAL<" not in html_text
    assert ("un" + "biased") not in html_text.lower()
    about_text = bl.build_about_html(public=True)
    assert ("un" + "biased") not in about_text.lower()
    rc.assert_clean(html_text, public=True, where="index.html")
    for banned in ("c001", "c999", "fitq-local", "/ho" + "me/dev/model"):
        with pytest.raises(ValueError):
            rc.assert_clean(f"arm-{banned}-v2", public=True, where="ban_check")


def test_leaderboard_public_scrub_visibility_and_stale_png_cleanup(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _write_arm(res, "qwen4-exlr8-k3", macro_kl=0.055, effective_bpw=3.08, v1_fields=True, visibility="public")
    _write_arm(res, "qwen4-secret-arm", macro_kl=0.051, effective_bpw=3.00, visibility="private")
    priv_slug = "qwen4-local-fitq-k3"
    _write_arm(res, priv_slug, macro_kl=0.049, effective_bpw=3.00, visibility="public")
    _write_compare(
        res,
        "compare_qwen4_" + "fit" + "q_vs_exlr8.json",
        base_arm="qwen4-" + "fit" + "q-3.0bpw",
        cand_arm="qwen4-exlr8-k3",
    )

    out_dir = tmp_path / "pub_out"
    stale_card = out_dir / "cards" / "stale-private.png"
    stale_diff = out_dir / "cards" / "diff-stale-private.png"
    stale_card.parent.mkdir(parents=True, exist_ok=True)
    stale_card.write_bytes(b"fake")
    stale_diff.write_bytes(b"fake")

    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=out_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )

    slugs = [a["slug"] for a in payload["arms"]]
    assert slugs == ["qwen4-exlr8-k3"]
    assert payload["paired_diffs"] == []
    assert not stale_card.exists()
    assert not stale_diff.exists()
    rc.assert_clean((out_dir / "data" / "leaderboard.json").read_text(encoding="utf-8"), public=True)
    rc.assert_clean((out_dir / "index.html").read_text(encoding="utf-8"), public=True)


def test_leaderboard_prefers_explicit_compare_meta_over_kl_float_match(tmp_path: Path) -> None:
    res = tmp_path / "results"
    # Two arms with IDENTICAL macro KL to prove explicit metadata matching beats float collision
    _write_arm(res, "qwen4-arm-alpha", arm="qwen4-arm-alpha", macro_kl=0.05503, effective_bpw=3.0)
    _write_arm(res, "qwen4-arm-beta", arm="qwen4-arm-beta", macro_kl=0.05503, effective_bpw=3.05)
    _write_compare(
        res,
        "compare_qwen4_alpha_vs_beta.json",
        base_arm="qwen4-arm-alpha",
        cand_arm="qwen4-arm-beta",
        base_kl=0.05503,
        cand_kl=0.05503,
        include_v1_meta=True,
    )

    out_dir = tmp_path / "out"
    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=out_dir,
        public=False,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )
    assert len(payload["paired_diffs"]) == 1
    diff = payload["paired_diffs"][0]
    assert diff["baseline_arm"] == "qwen4-arm-alpha"
    assert diff["candidate_arm"] == "qwen4-arm-beta"
    assert diff["baseline_slug"] == "qwen4-arm-alpha"
    assert diff["candidate_slug"] == "qwen4-arm-beta"
    assert diff["domains_sig_won"] == 8
    # P1-18: skip_cards=True must NOT advertise an unrendered card_path
    assert diff["card_path"] == ""


def test_leaderboard_model_picker_teacher_explainer_filters_and_top10_ux(tmp_path: Path) -> None:
    res = tmp_path / "results"
    # Build 12 public Qwen4 arms across 3 providers to exercise Top-10 default + See All + provider filters
    for i in range(12):
        prov_slug = ["unsloth", "exlr8", "bartowski"][i % 3]
        fmt = ["gguf", "exlr8", "exl3"][i % 3]
        _write_arm(
            res,
            f"qwen4-{prov_slug}-arm{i:02d}",
            fmt=fmt,
            macro_kl=0.030 + i * 0.005,
            effective_bpw=2.0 + i * 0.25,
            disk_size_gib=10.0 + i * 1.5,
            v1_fields=True,
            visibility="public",
        )
    out_dir = tmp_path / "ux_pub"
    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=out_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )
    assert payload["arms_count"] == 12
    assert len(payload["models"]) >= 1
    q4 = next(m for m in payload["models"] if m["key"] == "qwen4")
    assert q4["arms_count"] == 12
    assert q4["teacher_repo"] == "Qwen/Qwen4-35B-A3B"
    assert "BF16" in q4["teacher_precision"]
    assert "token-for-token" in q4["explainer"]
    assert set(q4["providers"]) == {"EXLR8", "Bartowski", "Unsloth"}

    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    for token in (
        'id="model-picker"',
        'id="teacher-explainer"',
        'id="hw-preset-bar"',
        'id="format-select"',
        'id="makers-btn"',
        'id="makers-list"',
        'id="makers-search"',
        'id="approx-check"',
        'id="tier-group"',
        'id="view-group"',
        'id="submit-modal"',
        "DEFAULT_TOP_N = 15",
        'data-xmetric="vram" aria-pressed="true"',
        'data-xmetric="total"',
        'data-xmetric="bpw"',
        'data-ymetric="fidelity"',
    ):
        assert token in html_text, f"Missing redesigned UX element: {token}"
    rc.assert_clean(html_text, public=True, where="ux_index.html")
    rc.assert_clean((out_dir / "data" / "leaderboard.json").read_text(encoding="utf-8"), public=True, where="ux_json")


def test_public_third_party_fitq_allowlist_passes_while_internal_stays_banned(tmp_path: Path) -> None:
    res = tmp_path / "results"
    # 1. Verified third-party HF FITQ repos MUST pass --public leaderboard + card rendering
    aktor_dir = _write_arm(
        res,
        "qwen4-aktor-lab-fitq-4bpw",
        arm="Qwen4-35B-A3B FITQ 4.00bpw",
        fmt="fitq",
        macro_kl=0.041,
        effective_bpw=4.00,
        disk_size_gib=18.2,
        v1_fields=True,
        visibility="public",
        hf_repo="aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw",
    )
    _write_arm(
        res,
        "qwen4-launch80-fitq",
        arm="Qwen4-35B-A3B FITQ",
        fmt="fitq",
        macro_kl=0.047,
        effective_bpw=3.50,
        disk_size_gib=16.0,
        v1_fields=True,
        visibility="public",
        hf_repo="Launch80/Qwen4-35B-A3B-FITQ",
    )
    _write_arm(
        res,
        "ds41-adrienbrault-fitq-3bpw",
        arm="DeepSeek-V4.1-Flash FITQ 3.0bpw",
        family="ds41",
        fmt="fitq",
        macro_kl=0.039,
        effective_bpw=3.00,
        disk_size_gib=24.0,
        v1_fields=True,
        visibility="public",
        hf_repo="AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw",
    )
    # 2. Local / internal / unverified FITQ experiments MUST stay strictly excluded
    _write_arm(
        res,
        "qwen4-local-fitq-exp",
        fmt="fitq",
        macro_kl=0.030,
        effective_bpw=3.00,
        visibility="public",
    )
    _write_arm(
        res,
        "qwen4-kindling-fitq-internal",
        fmt="fitq",
        macro_kl=0.031,
        effective_bpw=3.00,
        visibility="public",
        hf_repo="kindlingai/Qwen4-35B-A3B-FITQ-internal",
    )
    _write_arm(
        res,
        "qwen4-unlisted-fitq",
        fmt="fitq",
        macro_kl=0.032,
        effective_bpw=3.00,
        visibility="public",
        hf_repo="random-user/Qwen4-35B-A3B-FITQ-unverified",
    )
    # 3. Allowlisted FITQ repo marked internal visibility MUST STILL be strictly excluded
    _write_arm(
        res,
        "qwen4-aktor-fitq-internal-draft",
        fmt="fitq",
        macro_kl=0.025,
        effective_bpw=4.00,
        visibility="internal",
        hf_repo="aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw",
    )

    # Single-arm public card rendering succeeds for allowlisted third-party FITQ repo
    job, ansi, _ = rc.prepare_arm_job(aktor_dir, tmp_path / "aktor.png", public=True)
    assert "FITQ" in rc.ANSI_RE.sub("", ansi)
    assert "<!doctype html>" in job["html"]
    assert "github.com/kindlingai/quantmark" in job["html"]

    # Public leaderboard includes ONLY the 3 verified public third-party FITQ arms
    out_dir = tmp_path / "pub_fitq"
    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=out_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )
    slugs = sorted(a["slug"] for a in payload["arms"])
    assert slugs == [
        "ds41-adrienbrault-fitq-3bpw",
        "qwen4-aktor-lab-fitq-4bpw",
        "qwen4-launch80-fitq",
    ]
    by_slug = {a["slug"]: a for a in payload["arms"]}
    assert by_slug["qwen4-aktor-lab-fitq-4bpw"]["format_label"] == "FITQ"
    assert by_slug["qwen4-aktor-lab-fitq-4bpw"]["provider"] == "aktor-lab"
    assert by_slug["qwen4-launch80-fitq"]["provider"] == "Launch80"
    assert by_slug["ds41-adrienbrault-fitq-3bpw"]["provider"] == "AdrienBrault"

    # Strict hygiene check: even with allow_public_fitq=True, internal/private markers are ALWAYS forbidden
    for banned in ("c001", "c999"):
        with pytest.raises(ValueError, match="Public scrub violation"):
            rc.assert_clean(f"aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw {banned}", public=True, allow_public_fitq=True)
    # Without allow_public_fitq=True, bare FITQ remains forbidden in assert_clean
    with pytest.raises(ValueError, match="Public scrub violation"):
        rc.assert_clean("local-fitq-experiment", public=True, allow_public_fitq=False)


# ---------------------------------------------------------------------------
# 4. Track 4 Hardening Regression Tests (Audit 4 P0/P1/P2 + Audit 3 + M18)
# ---------------------------------------------------------------------------

def test_t4_p0_02_bpw_consistency_and_dual_scope_footprint(tmp_path: Path) -> None:
    """P0-02: Fail-closed on contradictory BPW (>0.01 diff) and surface DS4.1 dual-scope footprint."""
    res = tmp_path / "results"
    arm_dir = _write_arm(
        res,
        "ds41-exlr8-k4",
        arm="DeepSeek-V4.1-Flash-1214 EXLR8 K4",
        family="ds41",
        fmt="exlr8",
        macro_kl=0.035,
        effective_bpw=4.12,
        disk_size_gib=42.5,
        v1_fields=True,
    )
    rm_path = arm_dir / "run_meta.json"
    rm = json.loads(rm_path.read_text(encoding="utf-8"))
    # Consistent bytes/params (8 * 4.12e9 / 8e9 == 4.12 bpw) + dual-scope Engram disclosure
    rm["active_weight_bytes"] = 4_120_000_000
    rm["total_params"] = 8_000_000_000
    rm["footprint_scope"] = "decoder_only"
    rm["footprint_scopes"] = {
        "decoder_only": {"effective_bpw": 4.12, "disk_size_gib": 42.5},
        "full_with_engram": {"effective_bpw": 5.38, "disk_size_gib": 58.2},
    }
    rm_path.write_text(json.dumps(rm), encoding="utf-8")

    payload = bl.build_leaderboard(
        results_dir=res, out_dir=tmp_path / "out_ok", public=True, skip_cards=True, assets_src=tmp_path / "none"
    )
    arm = payload["arms"][0]
    assert arm["footprint_scope"] == "decoder_only"
    assert arm["footprint_scopes"]["full_with_engram"]["disk_size_gib"] == 58.2
    assert arm["bpw_consistency"] == "consistent"

    _, ansi, _ = rc.prepare_arm_job(arm_dir, tmp_path / "ds41.png", public=True)
    plain = rc.ANSI_RE.sub("", ansi)
    unwrapped = " ".join(plain.replace("│", " ").split())
    assert "decoder-only" in unwrapped.lower()
    assert "58.20 GiB" in unwrapped

    # Contradictory supplied BPW vs bytes/params (> 0.01 bpw mismatch) MUST fail closed by default
    rm["effective_bpw"] = 4.95
    rm_path.write_text(json.dumps(rm), encoding="utf-8")
    with pytest.raises(ValueError, match="[Bb][Pp][Ww]"):
        bl.build_leaderboard(
            results_dir=res, out_dir=tmp_path / "out_bad", public=True, skip_cards=True, assets_src=tmp_path / "none"
        )
    # With allow_bpw_mismatch=True, it succeeds and explicitly flags bpw_mismatch
    payload_allow = bl.build_leaderboard(
        results_dir=res,
        out_dir=tmp_path / "out_allow",
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
        allow_bpw_mismatch=True,
    )
    assert payload_allow["arms"][0]["bpw_consistency"] == "mismatch"


def test_t4_p0_03_fail_closed_invalid_metrics_and_no_nan(tmp_path: Path) -> None:
    """P0-03: Fail-closed on missing macro, negative KL, Fidelity > 100%, contradictory Fidelity, NaN/Inf, negative BPW/size."""
    # Missing macro_all_kl must raise (never default to 0.0 / 100% Fidelity)
    arm_dir = _write_arm(tmp_path / "c1", "qwen4-missing-macro", v1_fields=True, effective_bpw=3.0)
    sp = arm_dir / "scores" / "summary.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    del s["full_release"]["macro_all_kl"]
    sp.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(ValueError):
        bl.build_leaderboard(
            results_dir=tmp_path / "c1", out_dir=tmp_path / "o1", public=True, skip_cards=True, assets_src=tmp_path / "none"
        )

    # Negative KL must raise
    arm_dir2 = _write_arm(tmp_path / "c2", "qwen4-neg-kl", v1_fields=True, effective_bpw=3.0)
    sp2 = arm_dir2 / "scores" / "summary.json"
    s2 = json.loads(sp2.read_text(encoding="utf-8"))
    s2["full_release"]["macro_all_kl"] = -0.01
    sp2.write_text(json.dumps(s2), encoding="utf-8")
    with pytest.raises(ValueError):
        bl.build_leaderboard(
            results_dir=tmp_path / "c2", out_dir=tmp_path / "o2", public=True, skip_cards=True, assets_src=tmp_path / "none"
        )

    # Contradictory fidelity_pct (> 100% or disagrees with 100*exp(-macro)) must raise
    arm_dir3 = _write_arm(tmp_path / "c3", "qwen4-bad-fid", v1_fields=True, effective_bpw=3.0)
    sp3 = arm_dir3 / "scores" / "summary.json"
    s3 = json.loads(sp3.read_text(encoding="utf-8"))
    s3["full_release"]["fidelity_pct"] = 104.5
    sp3.write_text(json.dumps(s3), encoding="utf-8")
    with pytest.raises(ValueError):
        rc.load_arm_metrics(arm_dir3)

    # Negative BPW or negative disk size must raise
    arm_dir4 = _write_arm(tmp_path / "c4", "qwen4-neg-bpw", v1_fields=True, effective_bpw=-2.5, disk_size_gib=12.0)
    with pytest.raises(ValueError):
        bl.build_leaderboard(
            results_dir=tmp_path / "c4", out_dir=tmp_path / "o4", public=True, skip_cards=True, assets_src=tmp_path / "none"
        )

    # Non-finite NaN in summary must raise
    arm_dir5 = _write_arm(tmp_path / "c5", "qwen4-nan", v1_fields=True, effective_bpw=3.0)
    sp5 = arm_dir5 / "scores" / "summary.json"
    sp5.write_text(sp5.read_text(encoding="utf-8").replace("0.055", "NaN", 1), encoding="utf-8")
    with pytest.raises(ValueError):
        bl.build_leaderboard(
            results_dir=tmp_path / "c5", out_dir=tmp_path / "o5", public=True, skip_cards=True, assets_src=tmp_path / "none"
        )


def test_t4_p0_05_fail_fast_duplicate_slug_and_corrupt_json(tmp_path: Path) -> None:
    """P0-05: Fail-fast on duplicate arm slugs, corrupt community submission JSON, and corrupt compare_*.json."""
    # Corrupt compare_*.json must raise ValueError (not silently drop)
    res_bad_cmp = tmp_path / "bad_cmp"
    _write_arm(res_bad_cmp, "qwen4-exlr8-k3", effective_bpw=3.0)
    (res_bad_cmp / "compare_broken.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        bl.build_leaderboard(
            results_dir=res_bad_cmp, out_dir=tmp_path / "o_cmp", public=True, skip_cards=True, assets_src=tmp_path / "none"
        )

    # Corrupt community submission JSON must raise ValueError
    res_ok = tmp_path / "ok_res"
    _write_arm(res_ok, "qwen4-exlr8-k3", effective_bpw=3.0)
    subs_bad = tmp_path / "subs_bad"
    subs_bad.mkdir(parents=True)
    (subs_bad / "broken_sub.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        bl.build_leaderboard(
            results_dir=res_ok,
            submissions_dir=subs_bad,
            out_dir=tmp_path / "o_sub",
            public=True,
            skip_cards=True,
            assets_src=tmp_path / "none",
        )

    # Duplicate slug between verified arm and community submission must raise ValueError
    from quant.kl_eval import validate_submission as vs

    subs_dup = tmp_path / "subs_dup"
    subs_dup.mkdir(parents=True)
    teacher_repo, teacher_rev, teacher_dtype = vs.TEACHERS["qwen4"]
    by_dom = {
        d: {
            "mean_kl": 0.05,
            "rows": 7,
            "scored_tokens": 1000,
            "fidelity_pct": round(100.0 * math.exp(-0.05), 4),
            "is_canary": d in vs.CANARY_DOMAINS,
        }
        for d in vs.DOMAINS
    }
    sub_obj: dict[str, Any] = {
        "schema_version": vs.SCHEMA_VERSION,
        "model_family": "qwen4",
        "teacher_repo": teacher_repo,
        "teacher_revision": teacher_rev,
        "teacher_dtype": teacher_dtype,
        "tokenizer_hash": "d" * 64,
        "slug": "qwen4-exlr8-k3",
        "display_label": "Duplicate Arm",
        "provider": "Unsloth",
        "format": "gguf",
        "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "commit_sha": "a" * 40,
        "quant_file": "Q4_K_M.gguf",
        "corpus_version": vs.CORPUS_VERSION,
        "corpus_sha256": "b" * 64,
        "slice": "fast_core",
        "suite_complete": False,
        "kl_mode": "exact_full_vocab",
        "scoring_mode": "exact_full_vocab",
        "topk_k": 0,
        "trust_tier": "community",
        "disk_size_gib": 33.75,
        "gpu_vram_gib": 22.98,
        "ram_offload_gib": 10.77,
        "offload_note": "PLE in System RAM",
        "effective_bpw": 5.63,
        "macro_all_kl": 0.05,
        "fidelity_pct": round(100.0 * math.exp(-0.05), 4),
        "by_domain": by_dom,
        "runner": "quantmark-cli",
        "submitter": "@tester",
    }
    sub_obj["run_digest_sha256"] = vs.compute_run_digest(sub_obj)
    (subs_dup / "dup.json").write_text(json.dumps(sub_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        bl.build_leaderboard(
            results_dir=res_ok,
            submissions_dir=subs_dup,
            out_dir=tmp_path / "o_dup",
            public=True,
            skip_cards=True,
            assets_src=tmp_path / "none",
        )


def test_t4_p0_07_public_card_never_prints_private_vault_footnotes(tmp_path: Path) -> None:
    """P0-07: Public cards filter worst-tail row footnotes strictly to tier == 'public' rows."""
    arm_dir = _write_arm(tmp_path, "qwen4-priv-rows", v1_fields=True, effective_bpw=3.08, include_detail_rows=True)
    # In _write_arm, row 0 (fast_core:0, kl=0.255) and row 3 (fast_core:3, kl=0.210) are private_vault!
    _, ansi_pub, metrics_pub = rc.prepare_arm_job(arm_dir, tmp_path / "pub.png", public=True)
    plain_pub = rc.ANSI_RE.sub("", ansi_pub)
    assert "fast_core:0" not in plain_pub
    assert "fast_core:3" not in plain_pub
    assert "(priv)" not in plain_pub
    assert all("private_vault" not in fn and "(priv)" not in fn for fn in metrics_pub["footnotes"])
    # Public worst row (fast_core:1, kl=0.241) IS still reported cleanly
    assert "fast_core:1" in plain_pub


def test_t4_p1_01_floor_multiplier_ratio_not_difference(tmp_path: Path) -> None:
    """P1-01 / Audit 3 P1-6: Floor multiplier is worst_domain_kl / macro_kl (e.g. 2.07x), NEVER worst - macro."""
    arm_dir = _write_arm(tmp_path, "ds41-floor-check", v1_fields=True, effective_bpw=4.0)
    sp = arm_dir / "scores" / "summary.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    by_dom = s["full_release"]["by_domain"]
    # Set exact known values: macro = 0.035081, worst = 0.072534 -> ratio = 2.0676 -> 2.07x
    for d in by_dom:
        by_dom[d]["mean_kl"] = 0.030920
    by_dom["canary_literary"]["mean_kl"] = 0.072534
    s["full_release"]["macro_all_kl"] = 0.035081
    s["full_release"]["fidelity_pct"] = 100.0 * math.exp(-0.035081)
    sp.write_text(json.dumps(s), encoding="utf-8")

    _, ansi, metrics = rc.prepare_arm_job(arm_dir, tmp_path / "floor.png", public=True)
    plain = rc.ANSI_RE.sub("", ansi)
    assert metrics["worst_domain_floor"]["floor_ratio"] == pytest.approx(0.072534 / 0.035081, rel=1e-4)
    assert "2.07x" in plain
    assert "0.04x" not in plain


def test_t4_p1_02_line_wrapping_and_middle_truncation_preserve_suffixes(tmp_path: Path) -> None:
    """P1-02 / Audit 3 P1-7: No 88-char clipping on arm or H2H cards, and title truncation keeps variant suffix."""
    arm_dir = _write_arm(
        tmp_path,
        "ds41-exlr8-k4",
        arm="DeepSeek-V4.1-Flash-1214-EXLR8-LongVariantDescriptor-K4",
        family="ds41",
        v1_fields=True,
        effective_bpw=4.12,
        disk_size_gib=42.5,
    )
    job, ansi, _ = rc.prepare_arm_job(arm_dir, tmp_path / "arm_wrap.png", public=True)
    plain = rc.ANSI_RE.sub("", ansi)
    # Wrapped lines keep every token intact (zero 88-char truncation)
    unwrapped = " ".join(plain.replace("│", " ").split())
    assert "HardFlip 0.31%" in unwrapped
    for line in plain.splitlines():
        if line.startswith("│") and line.endswith("│"):
            assert len(line) == rc.BOX_INNER + 2
    # Title preserves trailing variant suffix K4
    assert "K4" in job["html"]

    cp = _write_compare(
        tmp_path,
        "compare_ds41_k3_vs_k4.json",
        base_arm="DeepSeek-V4.1-Flash-1214 EXLR8 K3",
        cand_arm="DeepSeek-V4.1-Flash-1214 EXLR8 K4",
        include_v1_meta=True,
    )
    _, h2h_ansi, _ = rc.prepare_compare_job(cp, tmp_path / "h2h_wrap.png", public=True)
    h2h_plain = rc.ANSI_RE.sub("", h2h_ansi)
    assert "TailKL@1 -18.4%" in h2h_plain
    assert "Cliff@1 -15.8%" in h2h_plain
    # Every box interior line must fit cleanly without overflowing BOX_INNER
    for line in h2h_plain.splitlines():
        if line.startswith("│") and line.endswith("│"):
            assert len(line) == rc.BOX_INNER + 2


def test_t4_p1_03_compare_explicit_name_never_falls_through_to_fuzzy_kl(tmp_path: Path) -> None:
    """P1-03: Explicit baseline/candidate arm name failing to match MUST NOT fall back to fuzzy KL matching."""
    res = tmp_path / "results"
    _write_arm(res, "qwen4-arm-real", arm="qwen4-arm-real", macro_kl=0.05503, effective_bpw=3.0)
    _write_arm(res, "qwen4-arm-other", arm="qwen4-arm-other", macro_kl=0.06053, effective_bpw=2.8)
    _write_compare(
        res,
        "compare_nonexistent_vs_real.json",
        base_arm="qwen4-arm-nonexistent",
        cand_arm="qwen4-arm-real",
        base_kl=0.06053,  # Deliberately matches qwen4-arm-other's KL!
        cand_kl=0.05503,
        include_v1_meta=True,
    )
    payload_pub = bl.build_leaderboard(
        results_dir=res, out_dir=tmp_path / "out_pub", public=True, skip_cards=True, assets_src=tmp_path / "none"
    )
    # C04: in public mode, a paired diff with a missing/ineligible endpoint is excluded completely
    assert payload_pub["paired_diffs"] == []

    payload_priv = bl.build_leaderboard(
        results_dir=res, out_dir=tmp_path / "out_priv", public=False, skip_cards=True, assets_src=tmp_path / "none"
    )
    diff = payload_priv["paired_diffs"][0]
    assert diff["baseline_slug"] is None
    assert diff["candidate_slug"] == "qwen4-arm-real"


def test_t4_p1_04_unrounded_ci_significance_missing_ci_and_exact_bootstrap_resamples(tmp_path: Path) -> None:
    """P1-04: Significance uses unrounded CI bounds; missing CI is never a sig win; exact bootstrap_resamples shown."""
    res = tmp_path / "results"
    _write_arm(res, "qwen4-ref-a", macro_kl=0.06053, effective_bpw=3.0)
    _write_arm(res, "qwen4-cand-b", macro_kl=0.05503, effective_bpw=3.05)
    cp = _write_compare(res, "compare_ci_edge.json", base_arm="qwen4-ref-a", cand_arm="qwen4-cand-b")
    data = json.loads(cp.read_text(encoding="utf-8"))
    data["bootstrap_resamples"] = 1500
    # Unrounded CI high is +0.002 -> spans zero (tie!), even though rounded to 2 decimals it would look like 0.00
    data["by_domain"]["code"]["ci95_rel_pct"] = [-4.2, 0.002]
    # Missing CI on prose -> tie (never sig win!)
    data["by_domain"]["prose"]["ci95_rel_pct"] = None
    data["by_domain"]["prose"]["delta_rel_pct"] = -9.5
    cp.write_text(json.dumps(data), encoding="utf-8")

    payload = bl.build_leaderboard(
        results_dir=res, out_dir=tmp_path / "out", public=True, skip_cards=True, assets_src=tmp_path / "none"
    )
    diff = payload["paired_diffs"][0]
    by_dom_map = {row["domain"]: row for row in diff["by_domain"]}
    assert by_dom_map["code"]["sig"] == "tie"
    assert by_dom_map["prose"]["sig"] == "tie"
    assert diff["bootstrap_resamples"] == 1500
    assert diff["ci95_rel_pct_raw"] == [-10.22, -2.77]

    _, ansi, _ = rc.prepare_compare_job(cp, tmp_path / "ci.png", public=True)
    plain = rc.ANSI_RE.sub("", ansi)
    assert "boot 1,500" in plain


def test_t4_p1_05_beta_ctx_no_magnitude_heuristic_and_null_status_ungraded(tmp_path: Path) -> None:
    """P1-05 & Audit 3 P1-10: beta_ctx always formats ratio*100 (no magnitude-2 heuristic); null status -> UNGRADED."""
    # Ratio 2.5 -> +250.00% (never treated as already-percent +2.50%)
    assert rc._format_beta_ctx(2.5, "DRIFT") == "+250.00% (DRIFT)"
    assert rc._format_beta_ctx(-0.0037, None) == "-0.37% (UNGRADED)"

    html_text = bl.build_index_html(public=True)
    assert 'UNGRADED' in html_text
    assert 'beta_ctx_status || "OK"' not in html_text


def test_t4_p1_06_community_submission_validator_and_verified_rejection(tmp_path: Path) -> None:
    """P1-06: Community submission ingestion runs validate_submission and rejects self-assigned verified / Top-1 > 1."""
    from quant.kl_eval import validate_submission as vs

    by_dom = {
        d: {"mean_kl": 0.05, "scored_tokens": 1000}
        for d in ("agentic", "code", "multilingual", "prose", "realmark_sessions", "reasoning")
    }
    base_sub: dict[str, Any] = {
        "schema_version": vs.SCHEMA_VERSION,
        "model_family": "qwen4",
        "teacher_repo": "Qwen/Qwen4-35B-A3B",
        "slug": "qwen4-comm-test",
        "display_label": "Comm Test",
        "provider": "Unsloth",
        "format": "gguf",
        "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "commit_sha": "a" * 40,
        "quant_file": "Q4_K_M.gguf",
        "corpus_version": "v1.0",
        "corpus_sha256": "b" * 64,
        "kl_mode": "exact_full_vocab",
        "disk_size_gib": 33.75,
        "gpu_vram_gib": 22.98,
        "ram_offload_gib": 10.77,
        "offload_note": "PLE in System RAM",
        "effective_bpw": 5.63,
        "macro_all_kl": 0.05,
        "fidelity_pct": round(100.0 * math.exp(-0.05), 2),
        "by_domain": by_dom,
        "runner": "quantmark-cli",
        "submitter": "@tester",
    }
    base_sub["run_digest_sha256"] = vs.compute_run_digest(base_sub)

    # Self-assigned trust_tier == "verified" MUST be rejected
    bad_verified = dict(base_sub, trust_tier="verified")
    sub_dir1 = tmp_path / "s1"
    sub_dir1.mkdir()
    (sub_dir1 / "v.json").write_text(json.dumps(bad_verified), encoding="utf-8")
    with pytest.raises(ValueError, match="verified"):
        bl.build_leaderboard(
            results_dir=tmp_path / "empty", submissions_dir=sub_dir1, out_dir=tmp_path / "o1", public=True, skip_cards=True
        )

    # Out-of-range top1_match_rate > 1.0 MUST be rejected
    bad_top1 = dict(base_sub, top1_match_rate=1.25)
    sub_dir2 = tmp_path / "s2"
    sub_dir2.mkdir()
    (sub_dir2 / "t.json").write_text(json.dumps(bad_top1), encoding="utf-8")
    with pytest.raises(ValueError, match="top1"):
        bl.build_leaderboard(
            results_dir=tmp_path / "empty", submissions_dir=sub_dir2, out_dir=tmp_path / "o2", public=True, skip_cards=True
        )


def test_t4_p1_07_scoring_mode_and_partial_domain_ranking_isolation(tmp_path: Path) -> None:
    """P1-07: Partial 6-domain top-K lower-bound submissions never outrank complete 10-domain exact_full_vocab arms."""
    from quant.kl_eval import validate_submission as vs

    res = tmp_path / "results"
    _write_arm(res, "qwen4-exact-10dom", macro_kl=0.050, effective_bpw=3.5, disk_size_gib=16.0, v1_fields=True)

    # Community submission with LOWER KL (0.010) but topk_api_k64 + fast_core (incomplete suite)
    subs = tmp_path / "subs"
    subs.mkdir()
    teacher_repo, teacher_rev, teacher_dtype = vs.TEACHERS["qwen4"]
    by_dom10 = {
        d: {
            "mean_kl": 0.010,
            "rows": 7,
            "scored_tokens": 1000,
            "fidelity_pct": round(100.0 * math.exp(-0.010), 4),
            "is_canary": d in vs.CANARY_DOMAINS,
        }
        for d in vs.DOMAINS
    }
    sub_obj: dict[str, Any] = {
        "schema_version": vs.SCHEMA_VERSION,
        "model_family": "qwen4",
        "teacher_repo": teacher_repo,
        "teacher_revision": teacher_rev,
        "teacher_dtype": teacher_dtype,
        "slug": "qwen4-topk-partial",
        "display_label": "TopK Partial",
        "provider": "Unsloth",
        "format": "gguf",
        "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "commit_sha": "a" * 40,
        "quant_file": "Q4_K_M.gguf",
        "corpus_version": vs.CORPUS_VERSION,
        "corpus_sha256": "b" * 64,
        "kl_mode": "topk_api_k64",
        "disk_size_gib": 25.0,
        "gpu_vram_gib": 15.0,
        "ram_offload_gib": 10.0,
        "offload_note": "PLE in System RAM",
        "effective_bpw": 3.4,
        "macro_all_kl": 0.010,
        "fidelity_pct": round(100.0 * math.exp(-0.010), 4),
        "by_domain": by_dom10,
        "runner": "quantmark-cli",
        "submitter": "@tester",
        "slice": "fast_core",
        "suite_complete": False,
        "scoring_mode": "topk_lower_bound",
        "trust_tier": "community",
        "tokenizer_hash": "d" * 64,
        "topk_k": 64,
    }
    sub_obj["run_digest_sha256"] = vs.compute_run_digest(sub_obj)
    (subs / "topk.json").write_text(json.dumps(sub_obj), encoding="utf-8")

    payload = bl.build_leaderboard(
        results_dir=res, submissions_dir=subs, out_dir=tmp_path / "out", public=True, skip_cards=True, assets_src=tmp_path / "none"
    )
    # Complete exact_full_vocab arm MUST rank #1 and be model best, NOT the partial topk lower-bound!
    assert payload["arms"][0]["slug"] == "qwen4-exact-10dom"
    by_slug = {a["slug"]: a for a in payload["arms"]}
    assert by_slug["qwen4-exact-10dom"]["scoring_mode"] == "exact_full_vocab"
    assert by_slug["qwen4-topk-partial"]["scoring_mode"] == "topk_lower_bound"
    assert by_slug["qwen4-topk-partial"]["slice"] == "fast_core"
    assert by_slug["qwen4-topk-partial"]["suite_complete"] is False
    assert by_slug["qwen4-topk-partial"]["topk_k"] == 64
    assert by_slug["qwen4-topk-partial"]["teacher_revision"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    assert by_slug["qwen4-topk-partial"]["tokenizer_fingerprint_sha256"] == "d" * 64
    assert "--quant-format gguf" in by_slug["qwen4-topk-partial"]["repro_cmd"]
    assert by_slug["qwen4-topk-partial"]["full"] is None
    assert by_slug["qwen4-topk-partial"]["fast"]["is_pareto_optimal"] is False
    q4 = next(m for m in payload["models"] if m["key"] == "qwen4")
    assert q4["best_arm"] == "qwen4-exact-10dom"
    assert q4["best_scoring_mode"] == "exact_full_vocab"


def test_t4_p1_08_gemma4_31b_family_routing() -> None:
    """P1-08: Gemma-4-31B variants route to gemma4-31b / Gemma-4-31B, never falling through to gemma4-26b."""
    assert bl.normalize_family("gemma4", arm_name="gemma4-31b-exlr8-k4", teacher_id="google/gemma-4-31B-it")[0] == "gemma4-31b"
    assert bl.normalize_family("gemma-4-31b-it")[0] == "gemma4-31b"
    assert bl.normalize_family("", teacher_id="google/gemma-4-31B-it")[1] == "Gemma-4-31B"
    assert bl.normalize_family("gemma4", arm_name="gemma4-26b-exlr8-k4")[0] == "gemma4-26b"


def test_t4_p1_09_p1_10_nested_pack_hashes_single_rev_and_repro_cmds(tmp_path: Path) -> None:
    """P1-09 & P1-10: Extract nested pack/procedural hashes, never double @rev@rev, and include --out in every repro cmd."""
    res = tmp_path / "results"
    arm_dir = _write_arm(
        res,
        "qwen4-nested-hashes",
        effective_bpw=3.5,
        disk_size_gib=16.5,
        v1_fields=True,
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF@abcdef1234567890abcdef1234567890abcdef12",
    )
    sp = arm_dir / "scores" / "summary.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    s.pop("pack_sha256", None)
    s["full_release"]["pack_sha256"] = "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
    s["fast_core"]["pack_sha256"] = "2222333344445555666677778888999900001111bbbbccccddddeeeeffffaaaa"
    s["procedural_binding"] = {"pack_sha256": "3333444455556666777788889999000011112222ccccddddeeeeffffaaaabbbb"}
    sp.write_text(json.dumps(s), encoding="utf-8")

    rm_path = arm_dir / "run_meta.json"
    rm = json.loads(rm_path.read_text(encoding="utf-8"))
    rm["quant_revision"] = "abcdef1234567890abcdef1234567890abcdef12"
    rm_path.write_text(json.dumps(rm), encoding="utf-8")

    payload = bl.build_leaderboard(
        results_dir=res, out_dir=tmp_path / "out", public=True, skip_cards=True, assets_src=tmp_path / "none"
    )
    arm = payload["arms"][0]
    assert arm["pack_sha256"] == "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
    assert arm["fast_pack_sha256"] == "2222333344445555666677778888999900001111bbbbccccddddeeeeffffaaaa"
    assert arm["procedural_pack_sha256"] == "3333444455556666777788889999000011112222ccccddddeeeeffffaaaabbbb"
    assert arm["hf_repo"] == "unsloth/Qwen4-35B-A3B-GGUF"
    assert arm["revision"] == "abcdef1234567890abcdef1234567890abcdef12"
    assert "@" not in arm["hf_repo"]
    assert not arm.get("repro_cmd")
    assert "@abcdef" not in arm["seal_receipt_cmd"].replace("@abcdef1234567890abcdef1234567890abcdef12", "", 1)
    assert "--out " in arm["seal_receipt_cmd"]
    assert "--from-summary public_receipts/" in arm["seal_receipt_cmd"]
    assert "--slice fast_core" in arm["seal_receipt_cmd"]

    # T2 OpenAI-API repro command contract includes --quant-format, --disk-size-gib, --format openai-api, --teacher-pack, --api-base, --out
    api_cmd = bl._build_repro_cmd(
        "Qwen/Qwen4-35B-A3B",
        "unsloth/Qwen4-35B-A3B-GGUF",
        "gguf",
        kl_mode="topk_api_k64",
        disk_size_gib=19.4,
        family_key="qwen4",
        provider="Unsloth",
        slug="qwen4-unsloth-q4",
    )
    for flag in ("--quant-format gguf", "--format openai-api", "--disk-size-gib 19.40", "--teacher-pack ", "--api-base ", "--out "):
        assert flag in api_cmd


def test_t4_p1_11_p2_5_dynamic_family_tokens_and_glm_bf16_explainer(tmp_path: Path) -> None:
    """P1-11 & Audit 3 P2-5: Per-family dynamic token counts (no hardcoded 148,340) and GLM BF16 repo wording."""
    res = tmp_path / "results"
    d1 = _write_arm(res, "ds41-exlr8-k4", family="ds41", effective_bpw=4.0, disk_size_gib=42.0)
    sp1 = d1 / "scores" / "summary.json"
    s1 = json.loads(sp1.read_text(encoding="utf-8"))
    s1["full_release"]["scored_tokens"] = 1_152_912
    s1["fast_core"]["scored_tokens"] = 146_921
    sp1.write_text(json.dumps(s1), encoding="utf-8")

    d2 = _write_arm(res, "glm53-exlr8-k4", family="glm53", effective_bpw=4.0, disk_size_gib=22.0)
    sp2 = d2 / "scores" / "summary.json"
    s2 = json.loads(sp2.read_text(encoding="utf-8"))
    s2["full_release"]["scored_tokens"] = 1_152_748
    s2["fast_core"]["scored_tokens"] = 147_013
    sp2.write_text(json.dumps(s2), encoding="utf-8")
    rm2 = json.loads((d2 / "run_meta.json").read_text(encoding="utf-8"))
    rm2["teacher_repo"] = "zai-org/GLM-5.3-Flash-BF16"
    (d2 / "run_meta.json").write_text(json.dumps(rm2), encoding="utf-8")

    payload = bl.build_leaderboard(
        results_dir=res, out_dir=tmp_path / "out", public=True, skip_cards=True, assets_src=tmp_path / "none"
    )
    models = {m["key"]: m for m in payload["models"]}
    assert models["ds41"]["full_scored_tokens"] == 1_152_912
    assert models["ds41"]["fast_scored_tokens"] == 146_921
    assert models["glm53"]["full_scored_tokens"] == 1_152_748
    assert models["glm53"]["fast_scored_tokens"] == 147_013
    assert "zai-org/GLM-5.3-Flash-BF16" in models["glm53"]["explainer"]


def test_t4_p1_12_unified_visibility_rejection_summary_only_and_direct_card(tmp_path: Path) -> None:
    """P1-12: Reject visibility=private/hidden/internal consistently on summary-only arms, direct cards, and H2H."""
    res = tmp_path / "results"
    arm_dir = _write_arm(res, "qwen4-summary-private", effective_bpw=3.0, visibility="public")
    # Remove run_meta.json and put visibility="hidden" only in summary.json
    (arm_dir / "run_meta.json").unlink()
    sp = arm_dir / "scores" / "summary.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    s["visibility"] = "hidden"
    sp.write_text(json.dumps(s), encoding="utf-8")

    payload = bl.build_leaderboard(
        results_dir=res, out_dir=tmp_path / "out", public=True, skip_cards=True, assets_src=tmp_path / "none", allow_empty=True
    )
    assert payload["arms"] == []

    with pytest.raises(ValueError, match="private|hidden|visibility"):
        rc.prepare_arm_job(arm_dir, tmp_path / "priv.png", public=True)

    cp = _write_compare(tmp_path, "compare_priv.json", base_arm="qwen4-a", cand_arm="qwen4-b")
    cdata = json.loads(cp.read_text(encoding="utf-8"))
    cdata["baseline_meta"]["visibility"] = "private"
    cp.write_text(json.dumps(cdata), encoding="utf-8")
    with pytest.raises(ValueError, match="private|visibility"):
        rc.prepare_compare_job(cp, tmp_path / "priv_h2h.png", public=True)


def test_t4_p1_15_m18_hardened_scrub_and_png_trailing_bytes() -> None:
    """P1-15 / Audit 2 M18: Scrub emails, local paths, private IPs, secrets, underscore hosts, and PNG trailing bytes."""
    bad_samples = [
        "/ho" + "me/alice/work",
        "/Us" + "ers/bob/proj",
        "alice" + "@example.com",
        "http://10." + "1.2.3:8000",
        "http://192." + "168.1.10:8000",
        "http://100." + "100.10.5:8000",
        "http://gpu" + "_box.internal:8000",
        "token=" + "hf_" + "1234567890abcdefghijklmnop",
        "key=" + "sk-" + "1234567890abcdefghijklmnop",
        "AKIA" + "IOSFODNN7EXAMPLE",
    ]
    for sample in bad_samples:
        with pytest.raises(ValueError, match="Hygiene scrub violation"):
            rc.assert_clean(sample, public=True, where="hygiene_test")

    # Clean 1x1 PNG + disallowed tEXt chunk + trailing secret bytes after IEND
    import struct
    import zlib

    def _chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    text = _chunk(b"tEXt", b"Author\x00secret")
    idat = _chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
    iend = _chunk(b"IEND", b"")
    dirty_png = rc.PNG_SIG + ihdr + text + idat + iend + b"TRAILING_SECRET_BYTES"

    errs = rc.verify_clean_png_bytes(dirty_png)
    assert any("tEXt" in e for e in errs)
    assert any("Trailing bytes" in e for e in errs)

    clean_png = rc.strip_png_bytes(dirty_png)
    assert rc.verify_clean_png_bytes(clean_png) == []
    assert b"TRAILING_SECRET_BYTES" not in clean_png
    assert b"tEXt" not in clean_png


def test_t4_p1_18_card_path_only_set_when_png_rendered_and_verified(tmp_path: Path) -> None:
    """P1-18: skip_cards=True must NOT advertise unverified/corrupt PNGs as card_path, and cleans them."""
    res = tmp_path / "results"
    _write_arm(res, "qwen4-exlr8-k3", effective_bpw=3.08, v1_fields=True)
    out_dir = tmp_path / "out"
    (out_dir / "cards").mkdir(parents=True)
    stale = out_dir / "cards" / "qwen4-exlr8-k3.png"
    stale.write_bytes(b"stale")

    payload = bl.build_leaderboard(
        results_dir=res, out_dir=out_dir, public=True, skip_cards=True, assets_src=tmp_path / "none"
    )
    assert payload["arms"][0]["card_path"] == ""
    assert not stale.exists()


def test_t4_p2_01_p2_06_unrounded_ranking_single_round_top1_and_combined_proc_top1(tmp_path: Path) -> None:
    """P2-01 & P2-06: Rank/Pareto on unrounded floats, single-round Top-1, and combined L2 proc Top-1 on cards."""
    res = tmp_path / "results"
    # Two arms differing only at the 7th decimal place (round(6) would tie at 0.050000!)
    a1 = _write_arm(res, "qwen4-arm-better", macro_kl=0.0500001, effective_bpw=3.0, disk_size_gib=14.0)
    a2 = _write_arm(res, "qwen4-arm-worse", macro_kl=0.0500004, effective_bpw=3.0, disk_size_gib=14.0)
    for d, exact_kl in ((a1, 0.0500001), (a2, 0.0500004)):
        sp = d / "scores" / "summary.json"
        s = json.loads(sp.read_text(encoding="utf-8"))
        for dom_info in s["full_release"]["by_domain"].values():
            dom_info["mean_kl"] = exact_kl
        s["full_release"]["macro_all_kl"] = exact_kl
        s["procedural"] = {
            "rows": 40,
            "scored_tokens": 4000,
            "macro_all_kl": 0.0475,
            "by_domain": {"code": {"rows": 40, "scored_tokens": 4000, "mean_kl": 0.0475, "is_canary": False}},
            "by_slice": {
                "fast_core": {"rows": 10, "scored_tokens": 1000, "mean_kl": 0.04},
                "long_32k": {"rows": 30, "scored_tokens": 3000, "mean_kl": 0.05},
            },
        }
        sp.write_text(json.dumps(s), encoding="utf-8")
        rm_p = d / "run_meta.json"
        rm = json.loads(rm_p.read_text(encoding="utf-8"))
        rm["top1_match_rate"]["proc_fast"] = 0.90
        rm["top1_match_rate"]["proc_long"] = 0.80
        rm_p.write_text(json.dumps(rm), encoding="utf-8")

    payload = bl.build_leaderboard(
        results_dir=res, out_dir=tmp_path / "out", public=True, skip_cards=True, assets_src=tmp_path / "none"
    )
    assert [a["slug"] for a in payload["arms"]] == ["qwen4-arm-better", "qwen4-arm-worse"]

    # Combined L2 token-weighted proc Top-1 = (0.90*1000 + 0.80*3000) / 4000 = 0.825 -> 82.5%
    _, ansi, metrics = rc.prepare_arm_job(a1, tmp_path / "proc.png", public=True)
    plain = rc.ANSI_RE.sub("", ansi)
    assert metrics["top1"]["procedural"] == pytest.approx(0.825, rel=1e-4)
    assert "proc 82.5%" in plain


def test_r2_lane_b_and_c_board_cards_provenance_and_guards(tmp_path: Path) -> None:
    """Round 2 hardening regressions: C01, C02, C03, C04, C09, C11, C12, C14, C15, C17, B P0-1/P1-2/P1-3/P2-1/P2-2."""
    from quant.kl_eval.test_community_submission import valid_submission, reseal

    # C01: positive domain mean (0.0004) vs claimed macro_all_kl=0.0 MUST raise in both board and card
    res_c01 = tmp_path / "c01"
    a_c01 = _write_arm(res_c01, "ds41-exlr8-k3", family="ds41", fmt="exlr8", effective_bpw=3.10, disk_size_gib=199.3)
    sp = a_c01 / "scores" / "summary.json"
    sp.write_text(
        json.dumps({
            "full_release": {
                "by_domain": {d: {"mean_kl": 0.0004, "rows": 42, "scored_tokens": 50000} for d in rc.DOMAIN_ORDER},
                "macro_all_kl": 0.0,
                "benchmax_alarm": {"status": "OK"},
            }
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contradict|macro_all_kl|zero"):
        bl.build_leaderboard(res_c01, tmp_path / "c01_out", public=True, skip_cards=True, assets_src=tmp_path / "none")
    with pytest.raises(ValueError, match="contradict|macro_all_kl|zero"):
        rc.prepare_arm_job(a_c01, tmp_path / "c01.png", public=True)

    # C02: missing row_tiers in full_release.json MUST emit zero private-vault footnotes on card
    res_c02 = tmp_path / "c02"
    a_c02 = _write_arm(res_c02, "qwen4-c02", family="qwen4", effective_bpw=3.10, disk_size_gib=15.0)
    (a_c02 / "scores" / "full_release.json").write_text(
        json.dumps({
            "row_ids": ["priv_row_1", "priv_row_2"],
            "row_kl": [0.95, 0.85],
            "row_domains": ["code", "math"],
            "row_tokens": [1000, 1000],
            "row_slices": ["full_std", "full_std"],
            # row_tiers intentionally omitted!
        }),
        encoding="utf-8",
    )
    _, _, m_c02 = rc.prepare_arm_job(a_c02, tmp_path / "c02.png", public=True)
    assert not any("priv_row_" in fn for fn in m_c02.get("footnotes", []))

    # C03 & C04: wrong orientation on --compare returns empty paired_note; private endpoint/receipt suppressed
    res_c03 = tmp_path / "c03"
    k3 = _write_arm(res_c03, "ds41-exlr8-k3", arm="DS41 K3", family="ds41", fmt="exlr8", macro_kl=0.053, effective_bpw=3.10, disk_size_gib=199.3)
    k4 = _write_arm(res_c03, "ds41-exlr8-k4", arm="DS41 K4", family="ds41", fmt="exlr8", macro_kl=0.035, effective_bpw=4.12, disk_size_gib=255.0)
    cp = _write_compare(
        res_c03, "compare_ds41_exlr8_k3_vs_k4.json",
        base_arm="DS41 K3", cand_arm="DS41 K4",
        base_kl=0.053, cand_kl=0.035, verdict="PASS", include_v1_meta=True,
    )
    # Passing K3-as-baseline receipt directly to K3 must NOT award PASS to K3
    m_k3_cmp = rc.load_arm_metrics(k3, compare_path=cp, public=True)
    assert not m_k3_cmp.get("paired_note")
    # C03: nested baseline_meta/candidate_meta score_sha256 must propagate into leaderboard.json & reject mismatches
    cdata_base = json.loads(cp.read_text(encoding="utf-8"))
    k3_full_d = json.loads((k3 / "scores" / "full_release.json").read_text(encoding="utf-8"))
    k4_full_d = json.loads((k4 / "scores" / "full_release.json").read_text(encoding="utf-8"))
    k3_sha = "a" * 64
    k4_sha = "b" * 64
    (k3 / "scores" / "full_release.json").write_text(json.dumps({**k3_full_d, "scorecard_sha256": k3_sha}), encoding="utf-8")
    (k4 / "scores" / "full_release.json").write_text(json.dumps({**k4_full_d, "scorecard_sha256": k4_sha}), encoding="utf-8")
    cdata_sha_ok = dict(
        cdata_base,
        baseline_meta={**dict(cdata_base.get("baseline_meta") or {}), "score_sha256": k3_sha},
        candidate_meta={**dict(cdata_base.get("candidate_meta") or {}), "score_sha256": k4_sha},
    )
    cp.write_text(json.dumps(cdata_sha_ok), encoding="utf-8")
    bd_c03_ok = bl.build_leaderboard(res_c03, tmp_path / "c03_ok", public=True, skip_cards=True, assets_src=tmp_path / "none")
    assert len(bd_c03_ok["paired_diffs"]) == 1
    assert bd_c03_ok["paired_diffs"][0]["baseline_score_sha256"] == k3_sha
    assert bd_c03_ok["paired_diffs"][0]["candidate_score_sha256"] == k4_sha
    assert rc.load_arm_metrics(k4, compare_path=cp, public=True).get("paired_note")
    # Now mismatch candidate_meta.score_sha256 even with identical macro_all_kl -> MUST reject in both board & card
    cdata_sha_bad = dict(
        cdata_sha_ok,
        candidate_meta={**dict(cdata_sha_ok["candidate_meta"]), "score_sha256": "c" * 64},
    )
    cp.write_text(json.dumps(cdata_sha_bad), encoding="utf-8")
    bd_c03_bad = bl.build_leaderboard(res_c03, tmp_path / "c03_bad", public=True, skip_cards=True, assets_src=tmp_path / "none")
    assert bd_c03_bad["paired_diffs"] == []
    assert not rc.load_arm_metrics(k4, compare_path=cp, public=True).get("paired_note")
    # Restore valid nested sha receipt for subsequent checks
    cp.write_text(json.dumps(cdata_sha_ok), encoding="utf-8")
    # Private receipt-level visibility must raise on load_compare_metrics(public=True)
    cdata = json.loads(cp.read_text(encoding="utf-8"))
    cdata_priv = dict(cdata, visibility="private")
    cp_priv = res_c03 / "compare_priv.json"
    cp_priv.write_text(json.dumps(cdata_priv), encoding="utf-8")
    with pytest.raises(ValueError, match="private|visibility"):
        rc.load_compare_metrics(cp_priv, public=True)
    cp_priv.unlink()
    # Mark K3 run_meta private -> board must drop the paired diff completely (C04)
    rm_k3 = json.loads((k3 / "run_meta.json").read_text(encoding="utf-8"))
    (k3 / "run_meta.json").write_text(json.dumps({**rm_k3, "visibility": "private"}), encoding="utf-8")
    bd_c04 = bl.build_leaderboard(res_c03, tmp_path / "c04_out", public=True, skip_cards=True, assets_src=tmp_path / "none")
    assert len(bd_c04["arms"]) == 1 and bd_c04["paired_diffs"] == []
    (k3 / "run_meta.json").write_text(json.dumps(rm_k3), encoding="utf-8")

    # B P2-2: H2H card prints '%' (not 'pp') for Benchmax DiD
    _, h2h_ansi, _ = rc.prepare_compare_job(cp, tmp_path / "h2h.png", public=True)
    h2h_plain = rc.ANSI_RE.sub("", h2h_ansi)
    assert "BM DiD: OK (-0.31%)" in h2h_plain and "BM DiD: OK (-0.31pp)" not in h2h_plain

    # C09: stale worst_domain_floor.floor_ratio=0.07 overridden by true quotient
    sp_k4 = k4 / "scores" / "summary.json"
    sk4 = json.loads(sp_k4.read_text(encoding="utf-8"))
    sk4["full_release"]["worst_domain_floor"] = {"domain": "code", "mean_kl": 0.070, "floor_ratio": 0.07}
    sp_k4.write_text(json.dumps(sk4), encoding="utf-8")
    _, _, m_c09 = rc.prepare_arm_job(k4, tmp_path / "c09.png", public=True)
    assert m_c09["worst_domain_floor"]["floor_ratio"] > 0.9

    # C11: pinned Qwen4 submission with Gemma-4-31B display label stays qwen4; clean_family_display prefers teacher_repo
    sub_p = tmp_path / "sub_c11.json"
    sub_p.write_text(json.dumps(reseal(dict(valid_submission(), display_label="Gemma-4-31B test"))), encoding="utf-8")
    assert bl.load_community_submission(sub_p, public=True)["family_key"] == "qwen4"
    assert rc.clean_family_display("gemma4", "google/gemma-4-31B-it") == "Gemma-4-31B"

    # C12 / P0-8: conflicting revision pins raise ValueError; empty commit_sha rejected by community validator
    rm_k4 = json.loads((k4 / "run_meta.json").read_text(encoding="utf-8"))
    (k4 / "run_meta.json").write_text(json.dumps({**rm_k4, "commit_sha": "a" * 40, "revision": "f" * 40}), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        bl.load_arm_record(k4, public=True)
    (k4 / "run_meta.json").write_text(json.dumps(rm_k4), encoding="utf-8")
    sub_unp = tmp_path / "sub_unp.json"
    sub_unp.write_text(json.dumps(reseal(dict(valid_submission(), commit_sha=""))), encoding="utf-8")
    with pytest.raises(ValueError, match="commit_sha"):
        bl.load_community_submission(sub_unp, public=True)

    # C14/B P0-1, C17/B P1-3, B P1-2, B P2-1: DS4.1 FP8/FP4 teacher, cvar5_method, coverage_note, ple_container/precision
    res_meta = tmp_path / "meta_r2"
    a_ds = _write_arm(res_meta, "ds41-exlr8-k4", family="ds41", fmt="exlr8", effective_bpw=4.12, disk_size_gib=255.0, v1_fields=True)
    rm_ds = json.loads((a_ds / "run_meta.json").read_text(encoding="utf-8"))
    rm_ds.update({
        "teacher_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "teacher_dtype": "bf16",
        "teacher_compute_dtype": "bf16",
        "teacher_source_checkpoint_dtype": "fp8/fp4",
        "ple_container": "gguf_quant",
        "ple_precision": "bf16",
        "fast_core_rows": 137,
        "fast_core_expected_rows": 140,
        "coverage_note": "realmark_sessions has 11/14 fast_core rows (137/140 total)",
    })
    (a_ds / "run_meta.json").write_text(json.dumps(rm_ds), encoding="utf-8")
    sp_ds = a_ds / "scores" / "summary.json"
    sds = json.loads(sp_ds.read_text(encoding="utf-8"))
    sds["full_release"]["cvar5_method"] = "row_tail_legacy_no_raw_arrays"
    sp_ds.write_text(json.dumps(sds), encoding="utf-8")

    bd_meta = bl.build_leaderboard(res_meta, tmp_path / "meta_out", public=True, skip_cards=True, assets_src=tmp_path / "none")
    ds_mod = next(m for m in bd_meta["models"] if m["key"] == "ds41")
    assert "FP8/FP4" in ds_mod["teacher_precision"] and "BF16 compute" in ds_mod["teacher_precision"]
    arm_ds = bd_meta["arms"][0]
    assert arm_ds["full"]["cvar5_method"] == "row_tail_legacy_no_raw_arrays"
    assert arm_ds["coverage_note"].startswith("realmark_sessions")
    assert arm_ds["fast_core_rows"] == 137 and arm_ds["suite_complete"] is False
    assert arm_ds["ple_container"] == "gguf_quant" and arm_ds["ple_precision"] == "bf16"

    _, ds_ansi, _ = rc.prepare_arm_job(a_ds, tmp_path / "ds_meta.png", public=True)
    ds_plain = rc.ANSI_RE.sub("", ds_ansi)
    assert "FP8/FP4" in ds_plain and "BF16 compute" in ds_plain
    assert "legacy row-tail" in ds_plain
    assert "Coverage Note:" in ds_plain

    # C15: root developer path rejected by assert_clean
    with pytest.raises(ValueError, match="Hygiene scrub violation"):
        rc.assert_clean("/ro" + "ot/local-dev/checkpoint", public=True, where="c15_test")


def test_r3_c02_c03_c04_b3_hardening(tmp_path: Path) -> None:
    """R3-C02 (missing-SHA fail-closed + zero cross-slice fallback), R3-C03 (summary/run_meta visibility), R3-C04 (kl<=5e-5 fid=100), R3-B3 (digest label/scope)."""
    # R3-C02: missing live full_release.json SHA must fail closed; cross-slice fast_core fallback must be rejected
    r2a = tmp_path / "c02a"
    k3 = _write_arm(r2a, "ds41-exlr8-k3", arm="DS41 K3", family="ds41", fmt="exlr8", macro_kl=0.053, effective_bpw=3.10, disk_size_gib=199.3, v1_fields=True)
    k4 = _write_arm(r2a, "ds41-exlr8-k4", arm="DS41 K4", family="ds41", fmt="exlr8", macro_kl=0.035, effective_bpw=4.12, disk_size_gib=255.0, v1_fields=True)
    cmp_p = _write_compare(r2a, "compare_ds41_exlr8_k3_vs_k4.json", base_arm="DS41 K3", cand_arm="DS41 K4", base_kl=0.053, cand_kl=0.035)
    cmp_d = json.loads(cmp_p.read_text(encoding="utf-8"))
    cmp_d["baseline_meta"]["score_sha256"] = "a" * 64
    cmp_d["candidate_meta"]["score_sha256"] = "b" * 64
    cmp_p.write_text(json.dumps(cmp_d), encoding="utf-8")
    # Neither arm has full_release.json -> live SHA is "" -> MUST fail closed (0 diffs, paired_note=None)
    b2a = bl.build_leaderboard(r2a, tmp_path / "out2a", public=True, skip_cards=True, assets_src=tmp_path / "none")
    assert len(b2a["paired_diffs"]) == 0
    c2a = rc.load_arm_metrics(k4, compare_path=cmp_p, public=True)
    assert c2a["paired_note"] is None

    # Cross-slice fallback: k4 only has fast_core while compare is full_release (no SHA) -> MUST reject
    r2b = tmp_path / "c02b"
    _write_arm(r2b, "ds41-exlr8-k3", arm="DS41 K3", family="ds41", fmt="exlr8", macro_kl=0.053, effective_bpw=3.10, disk_size_gib=199.3, v1_fields=True)
    k4b = _write_arm(r2b, "ds41-exlr8-k4", arm="DS41 K4", family="ds41", fmt="exlr8", macro_kl=0.035, effective_bpw=4.12, disk_size_gib=255.0, v1_fields=True)
    s4b = json.loads((k4b / "scores" / "summary.json").read_text(encoding="utf-8"))
    s4b["fast_core"] = s4b.pop("full_release")
    (k4b / "scores" / "summary.json").write_text(json.dumps(s4b), encoding="utf-8")
    cmp_b = _write_compare(r2b, "compare_ds41_exlr8_k3_vs_k4.json", base_arm="DS41 K3", cand_arm="DS41 K4", base_kl=0.053, cand_kl=0.035)
    b2b = bl.build_leaderboard(r2b, tmp_path / "out2b", public=True, skip_cards=True, assets_src=tmp_path / "none")
    assert len(b2b["paired_diffs"]) == 0
    c2b = rc.load_arm_metrics(k4b, compare_path=cmp_b, public=True)
    assert c2b["paired_note"] is None

    # R3-C03: conflicting visibility between run_meta ("public") and summary.json ("private") fails closed
    r3 = tmp_path / "c03"
    a3 = _write_arm(r3, "qwen4-conflict-vis", family="qwen4", fmt="gguf", visibility="public", effective_bpw=4.0, v1_fields=True)
    s3 = json.loads((a3 / "scores" / "summary.json").read_text(encoding="utf-8"))
    s3["visibility"] = "private"
    (a3 / "scores" / "summary.json").write_text(json.dumps(s3), encoding="utf-8")
    b3 = bl.build_leaderboard(r3, tmp_path / "out3", public=True, skip_cards=True, assets_src=tmp_path / "none", allow_empty=True)
    assert len(b3["arms"]) == 0
    with pytest.raises(ValueError, match="private"):
        bl.load_arm_record(a3, public=True)
    with pytest.raises(ValueError, match="private"):
        rc.load_arm_metrics(a3, public=True)

    # R3-C04: positive 0 < macro_all_kl <= 5e-5 with fidelity_pct=100.0 must be rejected
    r4 = tmp_path / "c04"
    a4 = _write_arm(r4, "qwen4-tiny-kl", family="qwen4", fmt="gguf", macro_kl=0.00004, effective_bpw=4.0, v1_fields=True)
    s4 = json.loads((a4 / "scores" / "summary.json").read_text(encoding="utf-8"))
    for dv in s4["full_release"]["by_domain"].values():
        dv["mean_kl"] = 0.00004
    s4["full_release"]["macro_all_kl"] = 0.00004
    s4["full_release"]["fidelity_pct"] = 100.0
    (a4 / "scores" / "summary.json").write_text(json.dumps(s4), encoding="utf-8")
    with pytest.raises(ValueError, match="Contradictory fidelity_pct"):
        bl.load_arm_record(a4, public=True)
    with pytest.raises(ValueError, match="Contradictory fidelity_pct"):
        rc.load_arm_metrics(a4, public=True)

    # R3-B3: HTML digest label clarified to Artifact / Manifest SHA256 with scope metadata
    html_text = (tmp_path / "out2a" / "index.html").read_text(encoding="utf-8")
    assert "Artifact / Manifest SHA256" in html_text
    assert ">File SHA256<" not in html_text
    assert "file_sha256_scope" in b2a["arms"][0]


def test_r4_c02_c03_c04_baseline_endpoint_fast_detail_and_slice_inference(tmp_path: Path) -> None:
    """R3-C02 (live baseline check), R3-C03 (no full detail fallback for fast), R3-C04 (consistent slice inference)."""
    res = tmp_path / "r4c"
    k3 = _write_arm(res, "ds41-exlr8-k3", arm="ds41-exlr8-k3", family="ds41", fmt="exlr8", macro_kl=0.053, effective_bpw=3.10, disk_size_gib=199.3, v1_fields=True)
    k4 = _write_arm(res, "ds41-exlr8-k4", arm="ds41-exlr8-k4", family="ds41", fmt="exlr8", macro_kl=0.035, effective_bpw=4.12, disk_size_gib=255.0, v1_fields=True)
    k3_full_sha, k4_full_sha = "1" * 64, "2" * 64
    k3_fast_sha, k4_fast_sha = "3" * 64, "4" * 64
    for arm_d, f_sha, fc_sha, f_kl, fc_kl in (
        (k3, k3_full_sha, k3_fast_sha, 0.053, 0.061),
        (k4, k4_full_sha, k4_fast_sha, 0.035, 0.041),
    ):
        sm = json.loads((arm_d / "scores" / "summary.json").read_text(encoding="utf-8"))
        fc_blk = json.loads(json.dumps(sm["full_release"]))
        for dv in fc_blk["by_domain"].values():
            dv["mean_kl"] = fc_kl
        fc_blk["macro_all_kl"] = fc_kl
        fc_blk["fidelity_pct"] = rc.fidelity_from_kl(fc_kl)
        sm["fast_core"] = fc_blk
        (arm_d / "scores" / "summary.json").write_text(json.dumps(sm), encoding="utf-8")
        full_d = json.loads((arm_d / "scores" / "full_release.json").read_text(encoding="utf-8"))
        (arm_d / "scores" / "full_release.json").write_text(json.dumps({**full_d, "scorecard_sha256": f_sha}), encoding="utf-8")
        (arm_d / "scores" / "fast_core.json").write_text(json.dumps({**full_d, "scorecard_sha256": fc_sha}), encoding="utf-8")

    cp = _write_compare(res, "compare_ds41_exlr8_k3_vs_k4.json", base_arm="ds41-exlr8-k3", cand_arm="ds41-exlr8-k4", base_kl=0.053, cand_kl=0.035, include_v1_meta=True)
    base_cmp = json.loads(cp.read_text(encoding="utf-8"))
    base_cmp["baseline_meta"]["score_sha256"] = k3_full_sha
    base_cmp["candidate_meta"]["score_sha256"] = k4_full_sha
    base_cmp["by_slice"] = {"fast_core": {"n_rows": 140}, "full_extension": {"n_rows": 280}, "long_32k": {"n_rows": 24}}
    cp.write_text(json.dumps(base_cmp), encoding="utf-8")

    # Control: valid bound full comparison attaches to both leaderboard and candidate card
    recs = [bl.load_arm_record(x, public=True) for x in (k3, k4)]
    assert len(bl.load_paired_diffs(res, recs, public=True)[0]) == 1
    assert rc.load_arm_metrics(k4, compare_path=cp, public=True)["paired_note"] is not None

    # R3-C02a: deleting baseline full_release.json suppresses candidate paired_note
    k3_full_p = k3 / "scores" / "full_release.json"
    k3_full_bak = k3_full_p.read_text(encoding="utf-8")
    k3_full_p.unlink()
    assert rc.load_arm_metrics(k4, compare_path=cp, public=True)["paired_note"] is None
    k3_full_p.write_text(k3_full_bak, encoding="utf-8")

    # R3-C02b: marking baseline private in any of the 3 visibility sources suppresses candidate paired_note
    rm_p, sm_p = k3 / "run_meta.json", k3 / "scores" / "summary.json"
    rm_bak, sm_bak = rm_p.read_text(encoding="utf-8"), sm_p.read_text(encoding="utf-8")
    for idx in range(3):
        rm_d, sm_d = json.loads(rm_bak), json.loads(sm_bak)
        sm_meta = sm_d.setdefault("metadata", {})
        for j, obj in enumerate((rm_d, sm_d, sm_meta)):
            obj["visibility"] = "private" if j == idx else "public"
        rm_p.write_text(json.dumps(rm_d), encoding="utf-8")
        sm_p.write_text(json.dumps(sm_d), encoding="utf-8")
        assert rc.load_arm_metrics(k4, compare_path=cp, public=True)["paired_note"] is None
    rm_p.write_text(rm_bak, encoding="utf-8")
    sm_p.write_text(sm_bak, encoding="utf-8")

    # R3-C03: missing fast_core.json on candidate must NOT fall back to full_release.json detail/SHA
    k4_fc_p = k4 / "scores" / "fast_core.json"
    k4_fc_bak = k4_fc_p.read_text(encoding="utf-8")
    k4_fc_p.unlink()
    sm4_p = k4 / "scores" / "summary.json"
    sm4_bak = sm4_p.read_text(encoding="utf-8")
    sm4 = json.loads(sm4_bak)
    for dv in sm4["fast_core"]["by_domain"].values():
        dv["mean_kl"] = 0.035
    sm4["fast_core"]["macro_all_kl"] = 0.035
    sm4["fast_core"]["fidelity_pct"] = rc.fidelity_from_kl(0.035)
    sm4_p.write_text(json.dumps(sm4), encoding="utf-8")
    cmp_fast_forged = json.loads(json.dumps(base_cmp))
    cmp_fast_forged["slice"] = "fast_core"
    cmp_fast_forged["by_slice"] = {"fast_core": {"n_rows": 140}}
    cp.write_text(json.dumps(cmp_fast_forged), encoding="utf-8")
    assert rc.load_arm_metrics(k4, prefer_slice="fast_core", compare_path=cp, public=True)["paired_note"] is None
    k4_fc_p.write_text(k4_fc_bak, encoding="utf-8")
    sm4_p.write_text(sm4_bak, encoding="utf-8")

    # R3-C04: implicit fast_core by_slice (no explicit slice) binds to fast, never full; contradictions rejected
    cmp_impl_fast_bad = json.loads(json.dumps(base_cmp))
    cmp_impl_fast_bad.pop("slice", None)
    cmp_impl_fast_bad["baseline_meta"].pop("score_sha256", None)
    cmp_impl_fast_bad["candidate_meta"].pop("score_sha256", None)
    cmp_impl_fast_bad["by_slice"] = {"fast_core": {"n_rows": 140}}
    cp.write_text(json.dumps(cmp_impl_fast_bad), encoding="utf-8")
    recs = [bl.load_arm_record(x, public=True) for x in (k3, k4)]
    assert len(bl.load_paired_diffs(res, recs, public=True)[0]) == 0
    assert rc.load_arm_metrics(k4, compare_path=cp, public=True)["paired_note"] is None

    # Valid implicit fast receipt (by_slice={'fast_core'}, fast SHAs & fast KLs, no explicit slice) accepted by both
    cmp_impl_fast_ok = json.loads(json.dumps(base_cmp))
    cmp_impl_fast_ok.pop("slice", None)
    cmp_impl_fast_ok["by_slice"] = {"fast_core": {"n_rows": 140}}
    cmp_impl_fast_ok["baseline_meta"]["score_sha256"] = k3_fast_sha
    cmp_impl_fast_ok["candidate_meta"]["score_sha256"] = k4_fast_sha
    cmp_impl_fast_ok["macro_all"]["base_macro_kl"] = 0.061
    cmp_impl_fast_ok["macro_all"]["cand_macro_kl"] = 0.041
    cp.write_text(json.dumps(cmp_impl_fast_ok), encoding="utf-8")
    assert len(bl.load_paired_diffs(res, recs, public=True)[0]) == 1
    assert rc.load_arm_metrics(k4, prefer_slice="fast_core", compare_path=cp, public=True)["paired_note"] is not None

    # Contradictory explicit slice='full_release' with by_slice={'fast_core'} rejected by both
    cmp_contra = json.loads(json.dumps(cmp_impl_fast_ok))
    cmp_contra["slice"] = "full_release"
    cp.write_text(json.dumps(cmp_contra), encoding="utf-8")
    assert len(bl.load_paired_diffs(res, recs, public=True)[0]) == 0
    assert rc.load_arm_metrics(k4, prefer_slice="fast_core", compare_path=cp, public=True)["paired_note"] is None


def test_leaderboard_invariants_and_mobile_ui_layout_gate(tmp_path: Path) -> None:
    """Fail-closed Footprint / VRAM-Split / Single-Denominator BPW + 390x844 mobile UI overlap gate."""
    # 1. Valid DS-V4.1 pair (EXLR8 + GGUF both splitting Engram into System RAM, decoder-only BPW)
    good_payload = {
        "arms": [
            {
                "arm": "ds41-exlr8-k4",
                "family_key": "ds41",
                "gpu_vram_gib": 262.602,
                "ram_offload_gib": 188.833,
                "total_footprint_gib": 451.435,
                "effective_bpw": 4.087,
                "vram_split_recorded": True,
            },
            {
                "arm": "ds41-unsloth-ud-q4-k-xl",
                "family_key": "ds41",
                "gpu_vram_gib": 277.170,
                "ram_offload_gib": 194.867,
                "total_footprint_gib": 472.037,
                "effective_bpw": 4.314,
                "vram_split_recorded": True,
            },
        ]
    }
    assert bl.validate_leaderboard_invariants(good_payload) == []

    # 2. Unsplit GGUF bundling Engram into GPU VRAM & total-with-Engram BPW must hard-fail
    bad_ds41 = {
        "arms": [
            good_payload["arms"][0],
            {
                "arm": "ds41-unsloth-ud-q4-k-xl",
                "family_key": "ds41",
                "gpu_vram_gib": 472.042,
                "ram_offload_gib": 0.0,
                "total_footprint_gib": 472.042,
                "effective_bpw": 5.417,
                "vram_split_recorded": False,
            },
        ]
    }
    errs = bl.validate_leaderboard_invariants(bad_ds41)
    assert any("Mixed host-RAM offload" in e for e in errs)
    assert any("vram_split_recorded=True" in e for e in errs)
    assert any("Single-denominator BPW mismatch" in e for e in errs)
    assert any("Q4/k4 physical sanity violation" in e for e in errs)

    # 3. gpu + ram != total (>0.1 GiB) must hard-fail
    bad_sum = {
        "arms": [
            {
                **good_payload["arms"][0],
                "total_footprint_gib": 460.0,
            }
        ]
    }
    assert any("Footprint sum mismatch" in e for e in bl.validate_leaderboard_invariants(bad_sum))

    # 4. Mobile 390x844 + Desktop 1440x900 headless UI header overlap & clipping gate
    playwright = pytest.importorskip("playwright.sync_api")
    assert playwright is not None
    site_dir = tmp_path / "ui_site"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "data").mkdir(exist_ok=True)
    (site_dir / "data" / "leaderboard.json").write_text(
        json.dumps({"schema_version": "quantmark-leaderboard-v1.0", "models": [], "arms": [], "paired_diffs": []}),
        encoding="utf-8",
    )
    (site_dir / "index.html").write_text(bl.build_index_html(public=True), encoding="utf-8")
    bl.copy_brand_assets(site_dir, public=True)
    ui_errs = bl.verify_site_ui_layout(site_dir, viewports=((390, 844), (1440, 900)))
    assert ui_errs == [], f"UI layout gate failed: {ui_errs}"






def test_mobile_model_picker_static_contract() -> None:
    """Touch devices: no search autofocus (iOS keyboard), inputs >= 16px (no iOS auto-zoom), tap copy, sheet close."""
    html_text = bl.build_index_html(public=True)
    assert 'const IS_TOUCH = window.matchMedia("(pointer: coarse)").matches || window.innerWidth <= 768;' in html_text
    assert "if (!IS_TOUCH) inp.focus();" in html_text
    assert 'if (!IS_TOUCH) document.getElementById("fb-summary").focus();' in html_text
    assert "\n      inp.focus();" not in html_text, "model search must never be focused unconditionally"
    assert 'select, textarea { font-size: 16px !important; }' in html_text
    assert 'IS_TOUCH ? "tap to switch" : "click to search"' in html_text
    assert 'id="model-pop-close"' in html_text and 'id="model-backdrop"' in html_text
    assert "—" not in html_text and "&mdash;" not in html_text
    assert "—" not in bl.build_about_html(public=True)


def _serve_dir(site_dir: Path):
    import functools
    import http.server
    import socketserver
    import threading

    class _Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(site_dir)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_mobile_dropdown_open_state_overflow_and_input_font(tmp_path: Path) -> None:
    """Playwright touch emulation at 375/390/430: open picker does not focus search, no horizontal overflow
    in closed or open state, every text input/select is >= 16px, options are >= 44px tall."""
    sync_api = pytest.importorskip("playwright.sync_api")
    repo_data = Path(__file__).resolve().parents[2] / "site" / "data" / "leaderboard.json"
    if not repo_data.is_file():
        pytest.skip("site/data/leaderboard.json not present in this checkout")
    site_dir = tmp_path / "site"
    (site_dir / "data").mkdir(parents=True)
    (site_dir / "data" / "leaderboard.json").write_text(repo_data.read_text(encoding="utf-8"), encoding="utf-8")
    (site_dir / "index.html").write_text(bl.build_index_html(public=True), encoding="utf-8")
    (site_dir / "about.html").write_text(bl.build_about_html(public=True), encoding="utf-8")
    bl.copy_brand_assets(site_dir, public=True)
    srv = _serve_dir(site_dir)
    port = srv.server_address[1]
    probe = """() => {
      const bad = [];
      document.querySelectorAll('input,select,textarea').forEach(e => {
        if (['checkbox','radio','hidden'].includes(e.type)) return;
        const f = parseFloat(getComputedStyle(e).fontSize);
        if (f < 16) bad.push(e.id + ':' + f);
      });
      return {sw: document.documentElement.scrollWidth, iw: window.innerWidth,
              active: document.activeElement ? document.activeElement.id : '', smallInputs: bad};
    }"""
    try:
        with sync_api.sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                for vw, vh in ((375, 667), (390, 844), (430, 932)):
                    ctx = browser.new_context(viewport={"width": vw, "height": vh}, is_mobile=True, has_touch=True)
                    page = ctx.new_page()
                    page.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())
                    page.route("**/fonts.googleapis.com/**", lambda r: r.abort())
                    page.route("**/fonts.gstatic.com/**", lambda r: r.abort())
                    for name in ("index.html", "about.html"):
                        page.goto(f"http://127.0.0.1:{port}/{name}", wait_until="networkidle", timeout=20000)
                        r = page.evaluate(probe)
                        assert r["sw"] <= r["iw"], f"{name} {vw}px horizontal overflow: {r}"
                        assert r["smallInputs"] == [], f"{name} {vw}px inputs < 16px (iOS auto-zoom): {r}"
                    page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle", timeout=20000)
                    assert "tap to switch" in page.inner_text("#model-combo-sub")
                    page.tap("#model-combo-btn")
                    page.wait_for_timeout(150)
                    r = page.evaluate(probe)
                    assert r["active"] != "model-search", f"{vw}px: search input auto-focused on touch"
                    assert r["sw"] <= r["iw"], f"{vw}px open dropdown overflow: {r}"
                    box = page.locator("#model-pop").bounding_box()
                    assert box and box["x"] >= 0 and box["x"] + box["width"] <= vw + 0.5, f"{vw}px sheet clipped: {box}"
                    heights = page.eval_on_selector_all(".m-opt", "els => els.map(e => e.getBoundingClientRect().height)")
                    assert heights and min(heights) >= 44, f"{vw}px option tap targets < 44px: {heights}"
                    close = page.locator("#model-pop-close").bounding_box()
                    assert close and close["height"] >= 44 and close["width"] >= 44
                    page.tap("#model-pop-close")
                    assert page.locator("#model-pop").is_hidden()
                    ctx.close()
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_kindling_recipe_urls_are_schema_v2_only() -> None:
    """Block legacy v1 4-segment kindlingai/recipes URLs and verify all emitted v2 recipe links/commands."""
    valid_v2_models = {
        "mistral-5-nano",
        "qwen4-35b-a3b",
        "glm-5.3-flash",
        "qwen3.8-27b",
        "deepseek-v4.1-flash-1214",
        "muse-glimmer-1.5-30b",
    }
    prefix = "https://github.com/kindlingai/recipes/tree/main/"
    cases = [
        ("qwen4", "exlr8-v2", "kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4", 15.0, 19.1),
        ("qwen4", "exlr8-v2", "kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4", 20.0, 38.2),
        ("qwen4", "exlr8-v2", "kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4", 26.0, 38.2),
        ("qwen4", "fp8", "Qwen/Qwen4-35B-A3B-FP8", 36.9, 19.1),
        ("qwen4", "nvfp4", "nvidia/Qwen4-35B-A3B-NVFP4", 24.5, 19.1),
        ("qwen4", "exl3", "turboderp/Qwen4-35B-A3B-exl3", 18.0, 38.2),
        ("qwen4", "fitq", "aktor-lab/Qwen4-35B-A3B-FITQ", 17.8, 19.4),
        ("qwen4", "gguf", "unsloth/Qwen4-35B-A3B-GGUF", 18.0, 10.8),
        ("mistral5-nano", "exlr8", "kindlingai/mistral-5-nano-exlr8", 34.0, 0.0),
        ("mistral5-nano", "oxil_fitq", "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP", 33.3, 0.0),
        ("mistral5-nano", "lamq", "LookAtMyQuant/mistral-5-nano-lamq", 32.0, 0.0),
        ("mistral5-nano", "gguf", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", 35.0, 0.0),
        ("glm53", "exlr8", "kindlingai/glm-5.3-flash-exlr8-k2-k3-k4", 163.3, 0.0),
        ("glm53", "gguf", "unsloth/GLM-5.3-Flash-GGUF", 140.0, 0.0),
        ("qwen38", "exlr8", "kindlingai/qwen3.8-27b-exlr8-bit235", 10.4, 0.0),
        ("qwen38", "gguf", "unsloth/Qwen3.8-27B-GGUF", 15.0, 0.0),
        ("ds41", "exlr8", "kindlingai/deepseek-v4.1-flash-1214-exlr8", 250.0, 188.8),
        ("ds41", "exl3", "vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw", 200.0, 188.8),
        ("ds41", "gguf", "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", 250.0, 188.8),
        ("gemma4-26b", "gguf", "unsloth/gemma-4-26B-A4B-it-GGUF", 15.0, 0.0),
        ("gemma4-31b", "gguf", "unsloth/gemma-4-31B-it-GGUF", 18.0, 0.0),
        ("muse-glimmer-30b", "exlr8", "kindlingai/muse-glimmer-1.5-30b-exlr8", 16.7, 0.0),
        ("muse-glimmer-30b", "nvfp4", "meta-models/Muse-Glimmer-1.5-30B-NVFP4", 14.6, 0.0),
        ("muse-glimmer-30b", "int4", "meta-models/Muse-Glimmer-1.5-30B-INT4", 13.4, 0.0),
        ("muse-glimmer-30b", "gguf", "bartowski/Muse-Glimmer-1.5-30B-GGUF", 16.1, 0.0),
    ]
    seen_recipe_models: set[str] = set()
    for fam, fmt, repo, vram, ram in cases:
        recs = bl._build_serving_recipes(
            {
                "family_key": fam,
                "format": fmt,
                "hf_repo": repo,
                "gpu_vram_gib": vram,
                "ram_offload_gib": ram,
                "arm": f"{fam}-{fmt}",
                "provider": "Kindling AI",
            }
        )
        assert recs, f"Expected recipes for {fam}/{fmt}"
        for r in recs:
            url = str(r.get("url") or "")
            cmd = str(r.get("cmd") or "")
            if url.startswith(prefix):
                tail = url[len(prefix):].strip("/")
                assert "/" not in tail, f"Legacy v1 multi-segment recipe URL emitted: {url}"
                assert tail in valid_v2_models, f"Unverified v2 recipe slug {tail!r} in {url}"
                seen_recipe_models.add(tail)
            assert not bl._LEGACY_V1_RECIPE_CMD_RE.search(cmd), f"Legacy v1 CLI alias emitted: {cmd}"
    assert seen_recipe_models == valid_v2_models

    # Fail-closed invariant check must reject legacy v1 4-segment URLs and unknown v2 slugs
    bad_v1_payload = {
        "arms": [
            {
                "arm": "mistral5-nano-exlr8-test",
                "family_key": "mistral5-nano",
                "gpu_vram_gib": 35.0,
                "ram_offload_gib": 0.0,
                "total_footprint_gib": 35.0,
                "effective_bpw": 3.158,
                "recipes": [
                    {
                        "id": "bad",
                        "url": "https://github.com/kindlingai/recipes/tree/main/mistral-5-nano/dgx-spark/1x/exlr8-tessera",
                        "cmd": "npx @kindlingai/recipe mistral-5-nano-exlr8-tessera-1x-spark",
                    }
                ],
            }
        ]
    }
    errs = bl.validate_leaderboard_invariants(bad_v1_payload)
    assert any("Legacy v1 multi-segment" in e for e in errs), f"Expected v1 URL error, got {errs}"
    assert any("Legacy v1 @kindlingai/recipe" in e for e in errs), f"Expected v1 CLI error, got {errs}"

    bad_slug_payload = {
        "arms": [
            {
                "arm": "ds41-exlr8-test",
                "family_key": "ds41",
                "gpu_vram_gib": 240.0,
                "ram_offload_gib": 188.83,
                "total_footprint_gib": 428.83,
                "vram_split_recorded": True,
                "effective_bpw": 3.735,
                "recipes": [
                    {
                        "id": "bad-slug",
                        "url": "https://github.com/kindlingai/recipes/tree/main/deepseek-v4.1-flash",
                        "cmd": "tesserax --recipe kindling:deepseek-v4.1-flash-1214 serve",
                    }
                ],
            }
        ]
    }
    errs2 = bl.validate_leaderboard_invariants(bad_slug_payload)
    assert any("Unknown Schema v2" in e for e in errs2), f"Expected unknown slug error, got {errs2}"

    # Verify checked-in site/data/leaderboard.json has zero legacy recipe URLs
    repo_data = Path(__file__).resolve().parents[2] / "site" / "data" / "leaderboard.json"
    if repo_data.is_file():
        live_lb = json.loads(repo_data.read_text(encoding="utf-8"))
        for arm in live_lb.get("arms", []):
            for r in arm.get("recipes") or []:
                url = str(r.get("url") or "")
                cmd = str(r.get("cmd") or "")
                if url.startswith(prefix):
                    tail = url[len(prefix):].strip("/")
                    assert "/" not in tail, f"Legacy v1 recipe URL in live leaderboard.json: {url}"
                    assert tail in valid_v2_models, f"Unknown v2 recipe slug in live leaderboard.json: {url}"
                assert not bl._LEGACY_V1_RECIPE_CMD_RE.search(cmd), f"Legacy v1 CLI in live leaderboard.json: {cmd}"


def test_added_dates_survive_rebuilds_and_renames() -> None:
    def arm(slug: str, repo: str, fmt: str = "exl3", **kw: str) -> dict:
        return {"slug": slug, "hf_repo": repo, "revision": "abc", "format": fmt, **kw}

    seen = {
        a["slug"]: a
        for a in (
            arm("kept", "o/kept", added_at_utc="T1"),
            arm("old-name", "o/renamed", added_at_utc="T2"),
            arm("gone-q4", "o/many-gguf", "gguf", added_at_utc="T3"),
        )
    }
    arms = [arm("kept", "o/kept"), arm("new-name", "o/renamed"), arm("new-q5", "o/many-gguf", "gguf"), arm("new", "o/new")]
    bl.stamp_added_dates(arms, seen, "NOW")
    assert {a["slug"]: a["added_at_utc"] for a in arms} == {"kept": "T1", "new-name": "T2", "new-q5": "NOW", "new": "NOW"}

    # The checked-in board must keep a real date on every arm (front-page Recently Added feed)
    board = json.loads(bl.PUBLISHED_BOARD.read_text(encoding="utf-8"))
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", a.get("added_at_utc") or "") for a in board["arms"])


def test_only_gguf_arms_get_gguf_run_commands() -> None:
    """Every accepted format except gguf must never fall back to llama.cpp / GGUF commands."""
    from quant.kl_eval import validate_submission as vs

    repo = "owner/some-quant"
    for fam in ("qwen4", "ds41", "glm53", "qwen38"):
        for fmt in sorted(vs.VALID_FORMATS - {"gguf"}):
            recs = bl._build_serving_recipes({"family_key": fam, "format": fmt, "hf_repo": repo})
            assert recs and all("-gguf-" not in r["id"] and "llama-" not in r["cmd"] for r in recs), (fam, fmt, recs)
        for fmt in ("rad", "htr", "mlx", "awq", "mxfp4"):
            (rec,) = bl._build_serving_recipes({"family_key": fam, "format": fmt, "hf_repo": repo})
            assert rec["url"] == f"https://huggingface.co/{repo}" and rec["cmd"] == ""
        gguf = bl._build_serving_recipes({"family_key": fam, "format": "gguf", "hf_repo": repo, "arm": "x-q4-k-m"})
        assert gguf[0]["cmd"].startswith("llama-server -hf owner/some-quant:")


def test_ws1_recipes_disclosures_favicon_and_provider_normalization(tmp_path: Path) -> None:
    """P1-2/3/4/8/10 + P2-1/2: Zero is_alternative upsells, honest disclosures, about.html favicon, normalized providers."""
    # 1. P1-8: Zero is_alternative Tessera upsells on GGUF / EXL3 / FITQ / LAMQ
    for fam, fmt, repo in (
        ("qwen4", "gguf", "unsloth/Qwen4-35B-A3B-GGUF"),
        ("qwen4", "exl3", "turboderp/Qwen4-35B-A3B-exl3"),
        ("qwen4", "fitq", "aktor-lab/Qwen4-35B-A3B-FITQ"),
        ("ds41", "exl3", "vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw"),
        ("ds41", "gguf", "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"),
        ("mistral5-nano", "lamq", "LookAtMyQuant/mistral-5-nano-lamq"),
        ("mistral5-nano", "oxil_fitq", "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP"),
        ("glm53", "gguf", "unsloth/GLM-5.3-Flash-GGUF"),
        ("qwen38", "gguf", "unsloth/Qwen3.8-27B-GGUF"),
    ):
        recs = bl._build_serving_recipes(
            {"family_key": fam, "format": fmt, "hf_repo": repo, "arm": f"{fam}-{fmt}", "provider": "Unsloth"}
        )
        assert recs and all(not r.get("is_alternative") for r in recs), f"Alternative upsell on {fam}/{fmt}: {recs}"

    # 2. P2-1: about.html favicon points to ./assets/favicon.svg (no 404 kindling-favicon.svg)
    about_html = bl.build_about_html(public=True)
    assert "./assets/favicon.svg" in about_html
    assert "kindling-favicon.svg" not in about_html

    # 3. P2-2: Provider alias normalization
    assert bl.infer_provider("mistral5-nano-exlr8-dense-k4", "exlr8", explicit="Kindling") == "EXLR8"
    assert bl.infer_provider("qwen4-exlr8-k4", "exlr8", explicit="Kindling AI") == "EXLR8"
    assert bl.infer_provider("qwen4-fitq-maya", "fitq", explicit="peasantsmith (Maya)") == "peasantsmith"
    assert bl.infer_provider("qwen4-fitq-maya", "fitq", explicit="Maya") == "peasantsmith"
    assert bl.infer_provider("qwen4-gsq", "gguf", explicit="AtomicChat (GSQ-RCO)") == "AtomicChat"
    assert bl.infer_provider("ds41-sage-rexl3", "exl3", explicit="SAGE REXL3") == "vcruz305"
    assert bl.infer_provider("ds41-sage-rexl3", "exl3") == "vcruz305"
    assert bl.infer_provider("qwen4-maya-fitq", "fitq") == "peasantsmith"

    # 4. P1-2/3/4/10: activation_quant, is_qat, dequant_ref_only HTML chips, ds41 FP8/FP4 default precision
    res = tmp_path / "ws1_res"
    _write_arm(res, "qwen4-nvidia-nvfp4", family="qwen4", fmt="nvfp4", effective_bpw=4.5, disk_size_gib=21.0, v1_fields=True)
    _write_arm(res, "gemma4-31b-google-qat-q4-0", family="gemma4-31b", fmt="gguf", effective_bpw=4.5, disk_size_gib=18.0, v1_fields=True)
    _write_arm(res, "ds41-exlr8-k4", family="ds41", fmt="exlr8", effective_bpw=4.1, disk_size_gib=255.0, v1_fields=True)
    out = tmp_path / "ws1_out"
    payload = bl.build_leaderboard(results_dir=res, out_dir=out, public=True, skip_cards=True, assets_src=tmp_path / "none")
    by_slug = {a["slug"]: a for a in payload["arms"]}
    assert by_slug["qwen4-nvidia-nvfp4"]["activation_quant"] == "W4A4 (FP4 acts)"
    assert by_slug["qwen4-nvidia-nvfp4"]["is_qat"] is False
    assert by_slug["gemma4-31b-google-qat-q4-0"]["activation_quant"] == "W*A16 (BF16 acts)"
    assert by_slug["gemma4-31b-google-qat-q4-0"]["is_qat"] is True
    assert not by_slug["qwen4-nvidia-nvfp4"].get("repro_cmd")
    assert "--from-summary" in by_slug["qwen4-nvidia-nvfp4"]["seal_receipt_cmd"]

    ds_mod = next(m for m in payload["models"] if m["key"] == "ds41")
    assert ds_mod["teacher_precision"] == "Native FP8/FP4 (BF16 compute)"

    index_html = (out / "index.html").read_text(encoding="utf-8")
    assert "dequant_ref_only" in index_html
    assert "Eval: dequant_ref_only (weight quant isolated)" not in index_html
    assert "W4A4 (FP4 acts)" in index_html
    assert "QAT (retrained)" in index_html
    assert "QAT (retrained - non-comparable to PTQ KL)" in index_html
    assert "EXLR8 Alternative" not in index_html
    assert "Seal Precomputed Receipt Command (Does Not Run Inference)" in index_html

    # 5. Live checked-in site/data/leaderboard.json & site/about.html invariants
    repo_root = Path(__file__).resolve().parents[2]
    live_lb_path = repo_root / "site" / "data" / "leaderboard.json"
    if live_lb_path.is_file():
        live_lb = json.loads(live_lb_path.read_text(encoding="utf-8"))
        for arm in live_lb.get("arms", []):
            assert all(not r.get("is_alternative") for r in (arm.get("recipes") or [])), arm["slug"]
            if "--from-summary" in str(arm.get("seal_receipt_cmd") or arm.get("repro_cmd") or ""):
                assert not arm.get("repro_cmd"), f"from-summary arm still has repro_cmd: {arm['slug']}"
                assert arm.get("seal_receipt_cmd"), f"missing seal_receipt_cmd: {arm['slug']}"
            assert arm["provider"] not in ("Kindling", "Maya", "peasantsmith (Maya)", "AtomicChat (GSQ-RCO)", "SAGE REXL3")
        ds_live = next(m for m in live_lb["models"] if m["key"] == "ds41")
        assert ds_live["teacher_precision"] == "Native FP8/FP4 (BF16 compute)"
        m5_live = next(m for m in live_lb["models"] if m["key"] == "mistral5-nano")
        assert m5_live["teacher_precision"] == "Native FP8 + MXFP4 (BF16 compute)"
    live_about = repo_root / "site" / "about.html"
    if live_about.is_file():
        about_txt = live_about.read_text(encoding="utf-8")
        assert "./assets/favicon.svg" in about_txt
        assert "kindling-favicon.svg" not in about_txt


def test_muse_glimmer_30b_family_provider_int4_and_recipes(tmp_path: Path) -> None:
    """Muse-Glimmer-1.5-30B family routing, Meta provider precedence over NVFP4, INT4 format/recipes, QAT & footprint invariants."""
    from quant.kl_eval import validate_submission as vs

    assert bl.normalize_family("muse-glimmer-30b") == ("muse-glimmer-30b", "Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B")
    assert bl.normalize_family("muse-glimmer-1.5-30b")[0] == "muse-glimmer-30b"
    assert bl.normalize_family("", teacher_id="meta-models/Muse-Glimmer-1.5-30B")[0] == "muse-glimmer-30b"
    assert bl.normalize_family("muse-glimmer-70b")[0] != "muse-glimmer-30b"
    assert rc.clean_family_display("muse-glimmer-30b") == "Muse-Glimmer-1.5-30B"
    assert rc.clean_family_display("muse_glimmer") == "Muse-Glimmer-1.5-30B"

    # Explicit Meta and meta-models/* owner must NOT fall through to NVIDIA on NVFP4; third-party repos must NOT match Meta
    assert bl.infer_provider("muse-glimmer-30b-official-nvfp4", "nvfp4", explicit="Meta", hf_repo="meta-models/Muse-Glimmer-1.5-30B-NVFP4") == "Meta"
    assert bl.infer_provider("muse-glimmer-30b-official-nvfp4", "nvfp4", explicit="", hf_repo="meta-models/Muse-Glimmer-1.5-30B-NVFP4") == "Meta"
    assert bl.infer_provider("muse-glimmer-30b-official-int4", "int4", explicit="", hf_repo="meta-models/Muse-Glimmer-1.5-30B-INT4") == "Meta"
    assert bl.infer_provider("muse-glimmer-30b-meta-nvfp4", "nvfp4", explicit="", hf_repo="") == "Meta"
    assert bl.infer_provider("muse-glimmer-30b-nvfp4", "nvfp4", explicit="", hf_repo="nvidia/Muse-Glimmer-1.5-30B-NVFP4") == "NVIDIA"
    assert bl.infer_provider("muse-glimmer-30b-nvfp4", "nvfp4", explicit="", hf_repo="johndoe/meta-models-muse-nvfp4") != "Meta"
    assert bl.infer_provider("muse-glimmer-30b-exlr8-k4", "exlr8", explicit="Kindling AI") == "EXLR8"

    # Format label precedence: compound formats keep their primary format; exact int4/fractional_q4 -> INT4
    assert bl.clean_format_label("int4") == "INT4"
    assert bl.clean_format_label("fractional_q4") == "INT4"
    assert bl.clean_format_label("awq-int4") == "AWQ"
    assert bl.clean_format_label("mlx-int4") == "MLX"
    assert bl.clean_format_label("fp8-int4") == "FP8"
    assert bl.clean_format_label("fitq-int4") == "FITQ"
    assert bl._activation_quant_label("int4") == "W*A16 (BF16 acts)"
    assert bl._activation_quant_label("nvfp4") == "W4A4 (FP4 acts)"
    assert bl._activation_quant_label("mxfp4", "RedHatAI/GLM-5.3-Flash-MXFP4xFP8") == "W4A8 (FP8 acts)"
    assert bl._activation_quant_label("mxfp4", "amd/GLM-5.3-Flash-MXFP4") == "W4 (acts: see model card)"

    # Validate submission registry includes muse-glimmer-30b and int4
    assert "int4" in vs.VALID_FORMATS
    assert "mxfp4" in vs.VALID_FORMATS
    assert vs.TEACHERS["muse-glimmer-30b"] == (
        "meta-models/Muse-Glimmer-1.5-30B",
        "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        "bf16",
    )

    # Meta INT4 uses muse-inference (packed fractional_q4), NEVER GGUF llama-server or fake compressed-tensors
    meta_int4_recs = bl._build_serving_recipes({
        "family_key": "muse-glimmer-30b",
        "format": "int4",
        "hf_repo": "meta-models/Muse-Glimmer-1.5-30B-INT4",
        "hf_repo_url": "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4",
        "arm": "muse-glimmer-30b-official-int4",
        "provider": "Meta",
    })
    assert meta_int4_recs and all("llama-server" not in r["cmd"] for r in meta_int4_recs)
    assert all(not r.get("is_alternative") for r in meta_int4_recs)
    assert any("muse-inference" in r["url"] for r in meta_int4_recs)

    # Generic non-Meta INT4 uses vLLM/SGLang and handles empty hf_repo safely (no broken empty CLI args)
    empty_int4_recs = bl._build_serving_recipes({
        "family_key": "qwen38",
        "format": "int4",
        "hf_repo": "",
        "hf_repo_url": "https://huggingface.co/example/repo",
        "arm": "qwen38-int4",
        "provider": "Community",
    })
    assert empty_int4_recs and all("<owner>/<repo>" in r["cmd"] for r in empty_int4_recs)
    assert all(not r["cmd"].strip().endswith("hf download") for r in empty_int4_recs)

    # Official Meta NVFP4 exposes the verified Kindling v2 recipe; third-party NVFP4 gets generic hf:<repo>
    nvfp4_recs = bl._build_serving_recipes({
        "family_key": "muse-glimmer-30b",
        "format": "nvfp4",
        "hf_repo": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        "arm": "muse-glimmer-30b-official-nvfp4",
        "provider": "Meta",
    })
    assert nvfp4_recs[0]["is_tessera"] is True
    assert nvfp4_recs[0]["cmd"] == "tesserax --recipe kindling:muse-glimmer-1.5-30b serve"
    assert all(not r.get("is_alternative") for r in nvfp4_recs)

    third_party_nvfp4 = bl._build_serving_recipes({
        "family_key": "muse-glimmer-30b",
        "format": "nvfp4",
        "hf_repo": "nvidia/Muse-Glimmer-1.5-30B-NVFP4",
        "arm": "muse-glimmer-30b-nvidia-nvfp4",
        "provider": "NVIDIA",
    })
    assert third_party_nvfp4[0]["cmd"] == "tesserax --model hf:nvidia/Muse-Glimmer-1.5-30B-NVFP4 serve"

    # EXLR8 recipes have distinct CUDA/Metal commands and zero is_alternative upsells
    exlr8_recs = bl._build_serving_recipes({
        "family_key": "muse-glimmer-30b",
        "format": "exlr8",
        "hf_repo": "kindlingai/muse-glimmer-1.5-30b-exlr8",
        "arm": "muse-glimmer-30b-exlr8-k4",
        "provider": "EXLR8",
    })
    assert exlr8_recs and all(not r.get("is_alternative") for r in exlr8_recs)
    assert any("--backend metal" in r["cmd"] for r in exlr8_recs)

    # Footprint spec, explicit is_qat override, Benchmax PTQ anchor exclusion, and invariant check
    spec = bl.FAMILY_FOOTPRINT_SPECS["muse-glimmer-30b"]
    assert spec["decoder_params"] == 27_854_794_240
    assert spec["total_params"] == 27_854_794_240
    assert spec["has_host_offload_table"] is False

    res = tmp_path / "muse_res"
    for slug, fmt, prov, vram, bpw, repo, is_qat in (
        ("muse-glimmer-30b-exlr8-k4", "exlr8", "Kindling AI", 16.7429, 5.163, "kindlingai/muse-glimmer-1.5-30b-exlr8", False),
        ("muse-glimmer-30b-official-int4", "int4", "Meta", 13.3783, 4.126, "meta-models/Muse-Glimmer-1.5-30B-INT4", True),
        ("muse-glimmer-30b-official-nvfp4", "nvfp4", "Meta", 14.5943, 4.501, "meta-models/Muse-Glimmer-1.5-30B-NVFP4", True),
    ):
        adir = _write_arm(res, slug, family="muse-glimmer-30b", fmt=fmt, effective_bpw=bpw, disk_size_gib=vram, v1_fields=True, hf_repo=repo)
        mp = adir / "run_meta.json"
        rm = json.loads(mp.read_text(encoding="utf-8"))
        rm.update({
            "provider": prov,
            "is_qat": is_qat,
            "gpu_vram_gib": vram,
            "ram_offload_gib": 0.0,
            "total_footprint_gib": vram,
            "commit_sha": "a" * 40,
            "teacher_repo": "meta-models/Muse-Glimmer-1.5-30B",
            "teacher_revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        })
        mp.write_text(json.dumps(rm), encoding="utf-8")

    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=tmp_path / "muse_out",
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
        validate_invariants=True,
    )
    by_slug = {a["slug"]: a for a in payload["arms"]}
    assert by_slug["muse-glimmer-30b-official-nvfp4"]["provider"] == "Meta"
    assert by_slug["muse-glimmer-30b-official-nvfp4"]["is_qat"] is True
    assert by_slug["muse-glimmer-30b-official-nvfp4"]["activation_quant"] == "W4A4 (FP4 acts)"
    assert bl._is_ptq_anchor_candidate(by_slug["muse-glimmer-30b-official-nvfp4"]) is False
    assert by_slug["muse-glimmer-30b-official-int4"]["provider"] == "Meta"
    assert by_slug["muse-glimmer-30b-official-int4"]["format_label"] == "INT4"
    assert by_slug["muse-glimmer-30b-official-int4"]["is_qat"] is True
    assert by_slug["muse-glimmer-30b-official-int4"]["activation_quant"] == "W*A16 (BF16 acts)"
    assert bl._is_ptq_anchor_candidate(by_slug["muse-glimmer-30b-official-int4"]) is False
    assert by_slug["muse-glimmer-30b-exlr8-k4"]["provider"] == "EXLR8"
    assert by_slug["muse-glimmer-30b-exlr8-k4"]["is_qat"] is False
    assert bl.validate_leaderboard_invariants(payload, require_pinned_shas=True) == []


def test_sweet_spot_default_view_and_official_reference_lines(tmp_path: Path) -> None:
    """Verify Sweet Spot bounds, official base reference lines metadata, and Playwright toggle UX."""
    import functools
    import http.server
    import socketserver
    import threading

    res = tmp_path / "sweet_res"

    def _add(slug: str, fam: str, fmt: str, prov: str, kl: float, vram: float, bpw: float, ram: float = 0.0) -> None:
        adir = _write_arm(
            res, slug, family=fam, fmt=fmt, macro_kl=kl, effective_bpw=bpw,
            disk_size_gib=vram + ram, v1_fields=True, hf_repo=f"org/{slug}",
        )
        mp = adir / "run_meta.json"
        rm = json.loads(mp.read_text(encoding="utf-8"))
        rm.update({
            "provider": prov,
            "gpu_vram_gib": vram,
            "ram_offload_gib": ram,
            "total_footprint_gib": vram + ram,
            "commit_sha": "b" * 40,
        })
        mp.write_text(json.dumps(rm), encoding="utf-8")

    # Qwen4 (BF16 + Official FP8): 1 broken (<80%), 2 sweet spot (<=6 bpw & >=80%), 1 near-base (>6 bpw)
    _add("qwen4-broken-iq1", "qwen4", "gguf", "Unsloth", kl=0.40, vram=8.0, bpw=1.96, ram=10.0)     # fid ~67.0% -> outside
    _add("qwen4-sweet-k3", "qwen4", "exlr8", "EXLR8", kl=0.06, vram=14.0, bpw=3.43, ram=19.0)       # fid ~94.2% -> sweet
    _add("qwen4-sweet-k4", "qwen4", "gguf", "Unsloth", kl=0.04, vram=19.0, bpw=4.66, ram=10.0)      # fid ~96.1% -> sweet
    _add("qwen4-official-fp8", "qwen4", "fp8", "Qwen", kl=0.025, vram=36.912, bpw=9.049, ram=19.113)  # bpw 9.05 -> outside

    # Mistral-5-Nano (Native FP8+MXFP4, 54.078 GiB decoder, 90% = 48.67 GiB): 1 broken, 1 sweet, 1 oversized
    _add("mistral5-nano-broken", "mistral5-nano", "gguf", "ggml", kl=0.95, vram=34.0, bpw=3.07)     # fid ~38.7% -> outside
    _add("mistral5-nano-sweet-k3", "mistral5-nano", "exlr8", "EXLR8", kl=0.02, vram=40.2, bpw=3.63)  # fid ~98.0% -> sweet
    _add("mistral5-nano-oversized", "mistral5-nano", "gguf", "ggml", kl=0.003, vram=55.7, bpw=5.03)  # 55.7 > 48.67 -> outside

    site_dir = tmp_path / "sweet_site"
    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=site_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )

    models_by_key = {m["key"]: m for m in payload["models"]}
    q4m = models_by_key["qwen4"]
    assert q4m["arms_count"] == 4
    assert q4m["sweet_spot_arms_count"] == 2
    assert q4m["sweet_spot"]["max_gpu_bpw"] == 6.0
    assert q4m["sweet_spot"]["min_fidelity_pct"] == 80.0
    assert q4m["official_refs"]["top_line"]["label"] == "Official BF16"
    assert q4m["official_refs"]["vertical_ref"]["label"] == "Official FP8"
    assert q4m["official_refs"]["vertical_ref"]["gpu_vram_gib"] == pytest.approx(36.912)

    m5m = models_by_key["mistral5-nano"]
    assert m5m["arms_count"] == 3
    assert m5m["sweet_spot_arms_count"] == 1
    assert m5m["sweet_spot"]["mode"] == "ratio_of_base"
    assert m5m["sweet_spot"]["max_gpu_vram_gib"] == pytest.approx(48.67)
    assert m5m["official_refs"]["top_line"]["label"] == "Official Native FP8+MXFP4"
    assert m5m["official_refs"]["vertical_ref"]["gpu_vram_gib"] == pytest.approx(54.078)

    # Zero em-dashes or en-dashes in generated HTML or leaderboard JSON
    html_out = (site_dir / "index.html").read_text(encoding="utf-8")
    json_out = (site_dir / "data" / "leaderboard.json").read_text(encoding="utf-8")
    assert "\u2014" not in html_out and "\u2013" not in html_out and "&mdash;" not in html_out
    assert "\u2014" not in json_out and "\u2013" not in json_out
    rc.assert_clean(html_out, public=True, where="sweet_site/index.html")

    sync_api = pytest.importorskip("playwright.sync_api")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site_dir))

    class _SilentServer(socketserver.TCPServer):
        allow_reuse_address = True

    srv = _SilentServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]
    try:
        with sync_api.sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 900})
                page.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())
                page.goto(f"http://127.0.0.1:{port}/index.html#model=qwen4", wait_until="networkidle", timeout=20000)

                # Default Sweet Spot + Grouped-by-Tier active: 2 of 4 shown, top BF16 ref line present, right-edge Official FP8 callout present
                assert page.locator("#scope-sweet-btn").inner_text().strip() == "Sweet Spot (2)"
                assert page.locator("#scope-all-btn").inner_text().strip() == "All (4)"
                assert page.locator("#scope-sweet-btn").get_attribute("aria-pressed") == "true"
                assert page.locator("#hw-grouped-shell").is_visible()
                assert page.locator("#pareto-svg .p-dot").count() == 2
                # Switch to Flat List to verify exact flat row counts alongside scope toggles
                page.locator('#layout-group [data-layout="flat"]').click()
                assert page.locator("#table-body tr[data-slug]").count() == 2
                assert page.locator('#pareto-svg line[data-ref="top"]').count() == 1
                assert page.locator('#pareto-svg [data-ref-action="show-all"]').count() == 1
                assert float(page.locator("#pareto-svg").get_attribute("data-xmax")) < 25.0

                # Click right-edge Official FP8 callout -> switches to All (4) and shows vertical Official FP8 line!
                page.locator('#pareto-svg [data-ref-action="show-all"]').click()
                assert page.locator("#scope-all-btn").get_attribute("aria-pressed") == "true"
                assert page.locator("#table-body tr[data-slug]").count() == 4
                assert page.locator('#pareto-svg line[data-ref="top"]').count() == 1
                assert page.locator('#pareto-svg line[data-ref="vertical"]').count() == 1
                assert float(page.locator("#pareto-svg").get_attribute("data-xmax")) >= 36.9

                # Switch back to Sweet Spot and switch to Mistral-5-Nano -> 1 of 3 in Sweet Spot
                page.locator("#scope-sweet-btn").click()
                page.locator('#model-picker [data-model="mistral5-nano"]').click()
                assert page.locator("#scope-sweet-btn").inner_text().strip() == "Sweet Spot (1)"
                assert page.locator("#scope-all-btn").inner_text().strip() == "All (3)"
                assert page.locator("#table-body tr[data-slug]").count() == 1
                assert page.locator('#pareto-svg [data-ref-action="show-all"]').count() == 1

                # Deep-link on fresh load to an arm outside Sweet Spot auto-switches to All
                page2 = browser.new_page(viewport={"width": 1440, "height": 900})
                page2.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())
                page2.goto(f"http://127.0.0.1:{port}/index.html#quant=qwen4-official-fp8", wait_until="networkidle", timeout=20000)
                assert page2.locator("#scope-all-btn").get_attribute("aria-pressed") == "true"
                assert page2.locator("#detail-drawer.open").count() == 1
                assert page2.locator('#hw-grouped-shell tr[data-slug="qwen4-official-fp8"]').count() >= 1
                page2.locator("#drawer-close").click()
                page2.locator('#layout-group [data-layout="flat"]').click()
                assert page2.locator('#table-body tr[data-slug="qwen4-official-fp8"]').count() == 1
                page2.close()
                page.close()
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_by_hardware_split_chooser_multi_model_and_filters_drawer(tmp_path: Path) -> None:
    """Verify split-in-half Choose a Model OR Choose Your Hardware UI, 8x Spark ladder, multi-model 32 GB GPU fit, Filters drawer, URL state, and mobile layout."""
    import functools
    import http.server
    import socketserver
    import threading

    results_dir = tmp_path / "results"
    site_dir = tmp_path / "hw_site"

    def _add(slug: str, fam: str, fmt: str, prov: str, kl: float, vram: float, bpw: float, ram: float = 0.0) -> None:
        adir = _write_arm(
            results_dir, slug, family=fam, fmt=fmt, macro_kl=kl, effective_bpw=bpw,
            disk_size_gib=vram + ram, v1_fields=True, hf_repo=f"org/{slug}",
        )
        mp = adir / "run_meta.json"
        rm = json.loads(mp.read_text(encoding="utf-8"))
        rm.update({
            "provider": prov,
            "gpu_vram_gib": vram,
            "ram_offload_gib": ram,
            "total_footprint_gib": vram + ram,
            "commit_sha": "c" * 40,
        })
        mp.write_text(json.dumps(rm), encoding="utf-8")

    # Qwen4: 2 arms fit 32 GB GPU (<= 28 GiB VRAM, with RAM offload), 1 arm too large (36.9 GiB)
    _add("qwen4-k3", "qwen4", "exlr8", "EXLR8", kl=0.032, vram=15.3, bpw=3.5, ram=10.8)
    _add("qwen4-q4", "qwen4", "gguf", "Unsloth", kl=0.025, vram=23.0, bpw=4.8, ram=10.8)
    _add("qwen4-fp8", "qwen4", "fp8", "Qwen", kl=0.008, vram=36.9, bpw=8.42, ram=19.1)
    # Qwen3.8-27B: fits 32 GB GPU in pure VRAM (16.5 GiB, 0 RAM offload)
    _add("qwen38-k4", "qwen38", "exlr8", "EXLR8", kl=0.021, vram=16.5, bpw=4.1, ram=0.0)
    # Mistral-5-Nano-95B: one 26.8 GiB arm fits 32 GB GPU (<= 28 GiB), one 34.0 GiB arm fits 48 GB+
    _add("mistral5-iq2", "mistral5-nano", "gguf", "Unsloth", kl=0.088, vram=26.8, bpw=2.3, ram=0.0)
    _add("mistral5-k3", "mistral5-nano", "exlr8", "EXLR8", kl=0.041, vram=34.0, bpw=2.95, ram=0.0)
    # DS4.1: huge 310 GiB total arm -> only fits 4x/6x/8x Sparks (512+ GB)
    _add("ds41-k3", "ds41", "exlr8", "EXLR8", kl=0.045, vram=180.0, bpw=3.05, ram=130.0)

    bl.build_leaderboard(
        results_dir=results_dir,
        out_dir=site_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )
    html_out = (site_dir / "index.html").read_text(encoding="utf-8")
    assert "\u2014" not in html_out and "\u2013" not in html_out and "&mdash;" not in html_out
    rc.assert_clean(html_out, public=True, where="hw_site/index.html")
    for token in (
        'id="primary-chooser"',
        'id="chooser-model"',
        'id="chooser-hardware"',
        "Choose a Model",
        "Choose Your Hardware",
        "768 GB (6x Spark)",
        "1024 GB (8x Spark)",
    ):
        assert token in html_out, f"Missing {token!r} in rendered index.html"

    sync_api = pytest.importorskip("playwright.sync_api")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site_dir))

    class _SilentServer(socketserver.TCPServer):
        allow_reuse_address = True

    srv = _SilentServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]
    try:
        with sync_api.sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                # 1. Desktop query-param ?hardware=32gb boots directly in By Hardware mode with ALL 3 fitting models together!
                page = browser.new_page(viewport={"width": 1440, "height": 900})
                console_errs: list[str] = []
                page.on("pageerror", lambda e: console_errs.append(f"pageerror: {e}"))
                page.on("console", lambda m: console_errs.append(m.text) if m.type == "error" and "ERR_FAILED" not in m.text else None)
                page.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())
                page.goto(f"http://127.0.0.1:{port}/index.html?hardware=32gb", wait_until="networkidle", timeout=20000)

                assert page.locator("#chooser-hardware.is-active").count() == 1
                hw_summary_txt = page.locator("#hw-summary-strip").inner_text()
                assert "32 GB GPU" in hw_summary_txt
                assert "29.6 GiB usable VRAM" in hw_summary_txt
                assert "128K min ctx" in hw_summary_txt
                # Decluttered UI checks: no redundant prompt bar, hero kicker, feature pills, tier key, or repeated Verified pills
                assert page.locator(".kicker").count() == 0
                assert page.locator(".feat-chips").count() == 0
                assert page.locator(".chooser-prompt-bar").count() == 0
                assert page.locator(".tier-key").count() == 0
                assert page.locator("#table-body .tier-verified").count() == 0

                # All 3 fitting models (Qwen4, Qwen3.8, Mistral-5-Nano) appear TOGETHER in table + chart
                slugs = set(page.eval_on_selector_all("#table-body tr[data-slug]", "els => els.map(e => e.dataset.slug)"))
                assert slugs == {"qwen4-k3", "qwen4-q4", "qwen38-k4", "mistral5-iq2"}, f"Unexpected 32GB slugs: {slugs}"
                assert page.locator("#table-body .model-fam-badge").count() == 4
                assert "ctx" in page.locator('#table-body tr[data-slug="qwen38-k4"] .fit-pill').inner_text()
                assert page.locator("#ctx-col-th").is_visible()

                # Cross-model scatter chart plots all 4 dots + Hardware Cap vertical line + Top Teacher line
                assert page.locator("#pareto-svg .p-dot").count() == 4
                assert page.locator('#pareto-svg line[data-ref="hw-cap"]').count() == 1
                assert page.locator('#pareto-svg line[data-ref="top"]').count() == 1
                assert page.locator("#hw-model-strip [data-hw-fam]").count() == 4  # All + 3 fitting families

                # Verify 8x Spark ladder buttons exist up to 1024 GB
                for slug_tier in ("8gb", "12gb", "16gb", "24gb", "32gb", "48gb", "64gb", "96gb", "128gb", "256gb", "512gb", "768gb", "1024gb"):
                    assert page.locator(f'#hw-browse-presets [data-hw-slug="{slug_tier}"]').count() == 1

                # Click a single model chip to filter, then All fitting to restore
                page.locator('#hw-model-strip [data-hw-fam="qwen38"]').click()
                assert page.locator("#table-body tr[data-slug]").count() == 1
                page.locator('#hw-model-strip [data-hw-fam=""]').click()
                assert page.locator("#table-body tr[data-slug]").count() == 4

                # Click a row -> opens detail drawer cleanly WITHOUT leaving By Hardware mode!
                page.locator('#table-body tr[data-slug="qwen4-k3"]').click()
                assert page.locator("#detail-drawer.open").count() == 1
                page.locator("#dtab-compare").click()
                # Compare peers are Qwen4 peers, not other models
                cmp_vals = page.eval_on_selector_all("#cmp-select option", "els => els.map(e => e.value)")
                assert "qwen4-q4" in cmp_vals
                assert "mistral5-iq2" not in cmp_vals
                page.locator("#drawer-close").click()
                assert page.locator("#chooser-hardware.is-active").count() == 1
                assert "#hardware=32gb" in page.url

                # Click 1024 GB (8x Spark) -> DS4.1 + Mistral-5 K3 + Qwen4 FP8 (under All) all fit!
                page.locator('#hw-browse-presets [data-hw-slug="1024gb"]').click()
                assert page.locator("#table-body tr[data-slug='ds41-k3']").count() == 1
                assert page.locator("#table-body tr[data-slug='mistral5-k3']").count() == 1
                page.locator("#scope-all-btn").click()
                assert page.locator("#table-body tr[data-slug='qwen4-fp8']").count() == 1

                # Advanced Filters drawer is collapsed by default, opens on click, supports Custom GB (40 GB GPU -> <= 35.2 GiB weights)
                assert page.locator("#mobile-filters-btn").get_attribute("aria-expanded") == "false"
                page.locator("#mobile-filters-btn").click()
                assert page.locator("#mobile-filters-btn").get_attribute("aria-expanded") == "true"
                page.locator("#rig-vram-input").fill("40")
                assert page.locator("#rig-unified").is_checked()
                page.locator("#rig-unified").uncheck()
                assert "40 GB GPU" in page.locator("#hw-summary-strip").inner_text()
                # Mistral-5 K3 (34.0 GiB) fits <= 35.2 GiB, while Qwen4 FP8 (36.9 GiB) does not
                assert page.locator('#table-body tr[data-slug="mistral5-k3"]').count() == 1
                assert page.locator('#table-body tr[data-slug="qwen4-fp8"]').count() == 0
                assert page.locator("#mobile-filters-badge").inner_text().strip() == "1"

                # Switch cleanly back to By Model
                page.locator('#model-picker [data-model="qwen38"]').click()
                assert page.locator("#chooser-model.is-active").count() == 1
                assert page.locator("#teacher-explainer").is_visible()
                assert page.locator("#hw-context-box").is_hidden()

                # Hash deep link #hardware=40gb works too
                page2 = browser.new_page(viewport={"width": 1440, "height": 900})
                page2.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())
                page2.goto(f"http://127.0.0.1:{port}/index.html#hardware=40gb", wait_until="networkidle", timeout=20000)
                assert "40 GB GPU" in page2.locator("#hw-summary-strip").inner_text()
                assert page2.locator('#table-body tr[data-slug="mistral5-k3"]').count() == 1
                page2.close()

                # Mobile 375x667 in By Hardware mode: zero horizontal overflow + mobile cards render model badges
                mctx = browser.new_context(viewport={"width": 375, "height": 667}, is_mobile=True, has_touch=True)
                mpage = mctx.new_page()
                mpage.on("pageerror", lambda e: console_errs.append(f"mobile pageerror: {e}"))
                mpage.on("console", lambda m: console_errs.append(m.text) if m.type == "error" and "ERR_FAILED" not in m.text else None)
                mpage.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())
                mpage.goto(f"http://127.0.0.1:{port}/index.html?hardware=32gb", wait_until="networkidle", timeout=20000)
                ov = mpage.evaluate("() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth })")
                assert ov["sw"] <= ov["iw"], f"Mobile 375px overflow in By Hardware mode: {ov}"
                assert mpage.locator("#mobile-cards article.m-card").count() == 4
                assert mpage.locator("#mobile-cards .model-fam-badge").count() == 4
                assert "EST. MAX CTX" in mpage.locator("#mobile-cards article.m-card").first.inner_text().upper()
                mctx.close()
                page.close()
                assert console_errs == [], f"Console errors during By Hardware test: {console_errs}"
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_grouped_hw_tiers_quantmark_score_and_pareto_bands(tmp_path: Path) -> None:
    """Verify default grouped hardware tiers, real usable VRAM + 128K min ctx gate, QuantMark Score toggle, matched Pareto shading, and mobile layout."""
    import functools
    import http.server
    import socketserver
    import threading

    results_dir = tmp_path / "results"
    site_dir = tmp_path / "grouped_site"

    def _add_qwen4(slug: str, fmt: str, prov: str, kl: float, vram: float, bpw: float, ram: float = 10.8) -> None:
        adir = _write_arm(
            results_dir, slug, family="qwen4", fmt=fmt, macro_kl=kl, effective_bpw=bpw,
            disk_size_gib=vram + ram, v1_fields=True, hf_repo=f"org/{slug}",
        )
        mp = adir / "run_meta.json"
        rm = json.loads(mp.read_text(encoding="utf-8"))
        rm.update({
            "provider": prov,
            "gpu_vram_gib": vram,
            "ram_offload_gib": ram,
            "total_footprint_gib": vram + ram,
            "commit_sha": "d" * 40,
        })
        mp.write_text(json.dumps(rm), encoding="utf-8")

    # 12 GB GPU usable = 10.01 GiB, Qwen4 128K KV = 2.89 GiB -> max weights 7.12 GiB (0 arms qualify -> honest empty disclosure)
    # 16 GB GPU usable = 13.93 GiB -> max weights 11.04 GiB (only qwen4-k2-small at 10.6 GiB fits 16 GB!)
    # 24 GB GPU usable = 21.77 GiB -> max weights 18.88 GiB (qwen4-k2-small, qwen4-k3-balanced 15.3 GiB, qwen4-k4-tight 18.6 GiB)
    #   Notice on 24 GB: qwen4-k4-tight (18.6 GiB, higher fidelity) has only ~140K ctx whereas qwen4-k3-balanced (15.3 GiB) has ~286K ctx!
    #   Pure KL ranks qwen4-k4-tight #1 on 24 GB, while QuantMark Score rewards 256K+ context on qwen4-k3-balanced!
    # 32 GB GPU usable = 29.61 GiB -> max weights 26.72 GiB (+ qwen4-k5-large 23.0 GiB)
    # 48 GB GPU usable = 45.29 GiB -> same top set in Sweet Spot -> redundant collapsed 1-line summary!
    _add_qwen4("qwen4-k2-small", "exlr8", "EXLR8", kl=0.065, vram=10.6, bpw=2.55, ram=10.8)
    _add_qwen4("qwen4-k3-balanced", "exlr8", "EXLR8", kl=0.032, vram=15.3, bpw=3.65, ram=10.8)
    _add_qwen4("qwen4-k4-tight", "gguf", "Unsloth", kl=0.029, vram=18.6, bpw=4.35, ram=10.8)
    _add_qwen4("qwen4-k5-large", "gguf", "Unsloth", kl=0.019, vram=23.0, bpw=5.20, ram=10.8)
    _add_qwen4("qwen4-fp8-full", "fp8", "Qwen", kl=0.006, vram=36.9, bpw=8.42, ram=19.1)

    # Also test 8 GB GPU tier (usable 6.09 GiB after 1.91 GiB reserve):
    # - muse-glimmer-30b (kv128 = 0.49 GiB -> maxW8 = 5.60 GiB): 4.8 GiB arm qualifies for 8 GB GPU!
    # - gemma4-26b (kv128 = 1.25 GiB -> maxW8 = 4.84 GiB, maxW12 = 8.76 GiB): 8.2 GiB arm qualifies for 12 GB -> 8 GB shows honest empty disclosure!
    for fam, slug, kl, vram, bpw in [
        ("muse-glimmer-30b", "muse-k2-8gb", 0.072, 4.8, 1.85),
        ("muse-glimmer-30b", "muse-k3-12gb", 0.041, 8.2, 2.75),
        ("gemma4-26b", "gemma4-k2-12gb", 0.055, 8.2, 2.40),
        ("gemma4-26b", "gemma4-k4-16gb", 0.028, 11.4, 3.60),
    ]:
        adir = _write_arm(
            results_dir, slug, family=fam, fmt="exlr8", macro_kl=kl, effective_bpw=bpw,
            disk_size_gib=vram, v1_fields=True, hf_repo=f"org/{slug}",
        )
        mp = adir / "run_meta.json"
        rm = json.loads(mp.read_text(encoding="utf-8"))
        rm.update({
            "provider": "EXLR8",
            "gpu_vram_gib": vram,
            "ram_offload_gib": 0.0,
            "total_footprint_gib": vram,
            "commit_sha": "e" * 40,
        })
        mp.write_text(json.dumps(rm), encoding="utf-8")

    bl.build_leaderboard(
        results_dir=results_dir,
        out_dir=site_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )

    lb_data = json.loads((site_dir / "data" / "leaderboard.json").read_text(encoding="utf-8"))
    q4_meta = next(m for m in lb_data["models"] if m["key"] == "qwen4")
    assert q4_meta["kv_spec"]["source"] == "published"
    assert q4_meta["kv_spec"]["bytes_per_token_bf16"] == 23692.0

    html_out = (site_dir / "index.html").read_text(encoding="utf-8")
    assert "\u2014" not in html_out and "\u2013" not in html_out and "&mdash;" not in html_out
    rc.assert_clean(html_out, public=True, where="grouped_site/index.html")

    sync_api = pytest.importorskip("playwright.sync_api")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site_dir))

    class _SilentServer(socketserver.TCPServer):
        allow_reuse_address = True

    srv = _SilentServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    port = srv.server_address[1]
    try:
        with sync_api.sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 900})
                console_errs: list[str] = []
                bad_status: list[str] = []
                page.on("pageerror", lambda e: console_errs.append(f"pageerror: {e}"))
                page.on("console", lambda m: console_errs.append(m.text) if m.type == "error" and "ERR_FAILED" not in m.text else None)
                page.on("response", lambda r: bad_status.append(f"{r.status} {r.url}") if r.status >= 400 and "analytics.adaptdigitalsolutions.com" not in r.url else None)
                page.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())

                page.goto(f"http://127.0.0.1:{port}/index.html#model=qwen4", wait_until="networkidle", timeout=20000)

                # 1. Default grouped hardware tiers render cleanly with QuantMark Score as default sort
                assert page.locator("#hw-grouped-shell").is_visible()
                assert page.locator("#flat-table-scroll").is_hidden()
                assert page.locator('#layout-group [data-layout="grouped"]').get_attribute("aria-pressed") == "true"
                assert page.locator('#rank-mode-group [data-rankmode="qmscore"]').get_attribute("aria-pressed") == "true"

                # 12 GB GPU honest empty-tier disclosure
                sec12 = page.locator("#hw-tier-sec-12gb")
                assert sec12.count() == 1
                assert "0 quants qualify for 12 GB GPU at 128K minimum context" in sec12.inner_text()

                # 16 GB GPU has only qwen4-k2-small (10.6 GiB <= 11.04 GiB)
                slugs16 = page.eval_on_selector_all("#hw-tier-sec-16gb tbody tr[data-slug]", "els => els.map(e => e.dataset.slug)")
                assert slugs16 == ["qwen4-k2-small"], f"Unexpected 16GB slugs: {slugs16}"

                # 24 GB GPU default QuantMark Score ranks 286K-ctx balanced arm #1 ahead of qwen4-k4-tight
                slugs24_qm = page.eval_on_selector_all("#hw-tier-sec-24gb tbody tr[data-slug]", "els => els.map(e => e.dataset.slug)")
                assert slugs24_qm[0] == "qwen4-k3-balanced", f"Expected default QuantMark Score to lift 286K-ctx balanced arm to #1 on 24GB, got: {slugs24_qm}"
                assert page.locator("#hw-tier-sec-24gb .qm-score-main").count() >= 2
                row24_txt = page.locator("#hw-tier-sec-24gb tbody tr").first.inner_text()
                assert "host RAM" in row24_txt and "ctx" in row24_txt

                # 2. Clicking Pure KL toggles rankings and updates URL to rank=kl
                page.locator('#rank-mode-group [data-rankmode="kl"]').click()
                assert page.locator('#rank-mode-group [data-rankmode="kl"]').get_attribute("aria-pressed") == "true"
                assert "rank=kl" in page.url
                slugs24_kl = page.eval_on_selector_all("#hw-tier-sec-24gb tbody tr[data-slug]", "els => els.map(e => e.dataset.slug)")
                assert slugs24_kl[:2] == ["qwen4-k4-tight", "qwen4-k3-balanced"], f"Unexpected 24GB KL order: {slugs24_kl}"

                # Clicking QuantMark Score switches back cleanly
                page.locator('#rank-mode-group [data-rankmode="qmscore"]').click()
                assert page.locator('#rank-mode-group [data-rankmode="qmscore"]').get_attribute("aria-pressed") == "true"
                assert "rank=kl" not in page.url
                slugs24_qm2 = page.eval_on_selector_all("#hw-tier-sec-24gb tbody tr[data-slug]", "els => els.map(e => e.dataset.slug)")
                assert slugs24_qm2[0] == "qwen4-k3-balanced", f"Unexpected 24GB QM order after toggle back: {slugs24_qm2}"

                # 3. Matched Pareto chart bands & jump labels
                assert page.locator("#pareto-svg .p-hw-band").count() >= 3
                assert page.locator("#pareto-svg [data-band-jump]").count() >= 3
                assert page.locator("#pareto-legend .leg-band").count() >= 3

                # 4. Redundant upper tier (48 GB in Sweet Spot) is collapsed by default and expands on click;
                #    20% maker spacing collapses Unsloth 18.6G (19.1% from Unsloth 23.0G) while keeping
                #    EXLR8 10.6G (30.7% from EXLR8 15.3G), and 'Show all 4' reveals every qualifying variant.
                sec48 = page.locator("#hw-tier-sec-48gb")
                assert sec48.count() == 1
                assert sec48.locator(".hw-group-head.is-collapsed").count() == 1
                sec48.locator('button[data-tier-toggle="48gb"]').click()
                slugs48_diverse = page.eval_on_selector_all("#hw-tier-sec-48gb tbody tr[data-slug]", "els => els.map(e => e.dataset.slug)")
                assert len(slugs48_diverse) == 3, f"Expected 3 diverse rows (20% maker spacing), got: {slugs48_diverse}"
                assert "qwen4-k5-large" in slugs48_diverse and "qwen4-k4-tight" not in slugs48_diverse
                assert "qwen4-k3-balanced" in slugs48_diverse and "qwen4-k2-small" in slugs48_diverse
                more48 = sec48.locator('button[data-tier-more="48gb"]')
                assert more48.count() == 1 and "Show all 4" in more48.inner_text()
                more48.click()
                assert sec48.locator("tbody tr[data-slug]").count() == 4
                sec48.locator('button[data-tier-more="48gb"]').click()
                assert sec48.locator("tbody tr[data-slug]").count() == 3

                # 5. Flat List toggle restores flat table cleanly, By Tier restores grouped view; test desktop '?' why-ranked expansion
                page.locator('#layout-group [data-layout="flat"]').click()
                assert page.locator("#hw-grouped-shell").is_hidden()
                assert page.locator("#flat-table-scroll").is_visible()
                assert page.locator("#table-body tr[data-slug]").count() == 4
                page.locator("#table-body tr[data-slug]").first.locator(".qm-why-btn").click()
                assert page.locator("#table-body tr.qm-why-row").count() == 1
                assert "QM Score = 100" in page.locator("#table-body tr.qm-why-row").first.inner_text()
                assert not page.locator("#detail-drawer.open").count()
                page.locator("#table-body tr.qm-why-row .qm-why-close").click()
                assert page.locator("#table-body tr.qm-why-row").count() == 0
                page.locator('#layout-group [data-layout="grouped"]').click()
                assert page.locator("#hw-grouped-shell").is_visible()
                page.locator("#hw-tier-sec-24gb tbody tr[data-slug]").first.locator(".qm-why-btn").click()
                why_desk = page.locator("#hw-tier-sec-24gb tbody tr.qm-why-row:not([hidden])")
                assert why_desk.count() == 1
                assert "Why #1 on 24 GB GPU?" in why_desk.inner_text()
                assert "QM Score = 100" in why_desk.inner_text()
                assert "log2(MaxCtx / 8K)" in why_desk.inner_text()
                assert "128K min = 0.80" in why_desk.inner_text()
                assert "log2(MaxCtx / 32K)" not in why_desk.inner_text()
                assert not page.locator("#detail-drawer.open").count()
                why_desk.locator(".qm-why-close").click()
                assert page.locator("#hw-tier-sec-24gb tbody tr.qm-why-row:not([hidden])").count() == 0

                # 6. Mobile 375x667 grouped mode: zero horizontal overflow, QM Score shown ONCE (not duplicated),
                #    and tapping '?' expands Why-#1 + formula inline without opening the drawer
                mctx = browser.new_context(viewport={"width": 375, "height": 667}, is_mobile=True, has_touch=True)
                mpage = mctx.new_page()
                mpage.on("pageerror", lambda e: console_errs.append(f"mobile pageerror: {e}"))
                mpage.on("console", lambda m: console_errs.append(m.text) if m.type == "error" and "ERR_FAILED" not in m.text else None)
                mpage.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())
                mpage.goto(f"http://127.0.0.1:{port}/index.html#model=qwen4&rank=qmscore", wait_until="networkidle", timeout=20000)
                ov = mpage.evaluate("() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth })")
                assert ov["sw"] <= ov["iw"], f"Mobile 375px overflow in grouped mode: {ov}"
                mcard = mpage.locator("#hw-tier-sec-24gb .hw-group-mcards article.m-card").first
                mcard_txt = mcard.inner_text().upper()
                assert "MAX CTX" in mcard_txt and "HOST" in mcard_txt
                # QM Score appears ONCE (in header .m-score-box, NOT duplicated as a .m-stat in QM mode)
                stat_labels = [el.inner_text().strip().upper() for el in mcard.locator(".m-stats .m-stat-label").all()]
                assert "QM SCORE" not in stat_labels, f"QM Score duplicated in mobile stats: {stat_labels}"
                assert "FIDELITY" in stat_labels
                # Tap '?' -> expands why-ranked formula panel inline, drawer stays closed, still zero overflow
                mcard.locator(".qm-why-btn").click()
                mpanel = mcard.locator(".qm-why-panel")
                assert mpanel.is_visible()
                mpanel_txt = mpanel.inner_text()
                assert "Why #1 on 24 GB GPU?" in mpanel_txt
                assert "QM Score = 100" in mpanel_txt
                assert "QualityFit" in mpanel_txt and "ContextFit" in mpanel_txt and "HostFit" in mpanel_txt
                assert not mpage.locator("#detail-drawer.open").count()
                ov_open = mpage.evaluate("() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth })")
                assert ov_open["sw"] <= ov_open["iw"], f"Mobile 375px overflow with why panel open: {ov_open}"
                mpanel.locator(".qm-why-close").click()
                assert mpanel.is_hidden()
                mctx.close()

                # 7. 8 GB GPU hardware tier (6.09 GiB usable): qualifying arm + matched Pareto band on muse-glimmer-30b,
                #    and honest empty disclosure right below 12 GB on gemma4-26b.
                assert page.locator('#hw-preset-bar [data-hw="1x8"]').count() == 1
                page.goto(f"http://127.0.0.1:{port}/index.html?model=muse-glimmer-30b", wait_until="networkidle", timeout=20000)
                sec8 = page.locator("#hw-tier-sec-8gb")
                assert sec8.count() == 1
                slugs8 = page.eval_on_selector_all("#hw-tier-sec-8gb tbody tr[data-slug]", "els => els.map(e => e.dataset.slug)")
                assert slugs8 == ["muse-k2-8gb"], f"Unexpected 8GB slugs: {slugs8}"
                assert page.locator('[data-jump-tier="8gb"]').count() == 1
                assert page.locator('#pareto-svg .p-hw-band[data-hw-band="8gb"]').count() == 1

                page.goto(f"http://127.0.0.1:{port}/index.html?model=gemma4-26b", wait_until="networkidle", timeout=20000)
                sec8_empty = page.locator("#hw-tier-sec-8gb")
                assert sec8_empty.count() == 1
                assert "0 quants qualify for 8 GB GPU at 128K minimum context" in sec8_empty.inner_text()

                page.close()

                assert console_errs == [], f"Console errors during grouped tiers test: {console_errs}"
                assert bad_status == [], f"HTTP >=400 during grouped tiers test: {bad_status}"
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("place", ["top", "nested", "meta"])
def test_local_arm_with_retired_pack_is_refused(tmp_path: Path, place: str) -> None:
    adir = _write_arm(tmp_path, "qwen4-retired-k4")
    bl.load_arm_record(adir, public=True)
    sp, mp = adir / "scores" / "summary.json", adir / "run_meta.json"
    summary, meta = json.loads(sp.read_text(encoding="utf-8")), json.loads(mp.read_text(encoding="utf-8"))
    sha = next(iter(bl.vs.RETIRED_PACK_SHA256))
    if place == "top":
        summary["pack_sha256"] = sha
    elif place == "nested":
        summary["fast_core_binding"] = {"pack_sha256": sha}
    else:
        meta["corpus_sha256"] = sha
    sp.write_text(json.dumps(summary), encoding="utf-8")
    mp.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="retired"):
        bl.load_arm_record(adir, public=True)


def test_utq_serving_recipes_pin_v020() -> None:
    recipes = bl._build_serving_recipes({
        "family_key": "qwen4",
        "format": "utq",
        "hf_repo": "swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G",
        "hf_repo_url": "https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-4.0bpw-19G",
    })
    assert [r["id"] for r in recipes] == ["qwen4-utq-vllm", "qwen4-utq-mlx", "qwen4-utq-verify"]
    for r in recipes:
        assert "0.1.0" not in r["cmd"]
        assert "0.1.0" not in r["summary"]
        assert "0.2.0" in r["cmd"]
    src = Path(bl.__file__).read_text(encoding="utf-8")
    assert '1.0-6.0 bpw trellis quantization format' in src
    assert 'PLE stored as NF4, FP8, or BF16; auxiliary projections optionally INT8.' in src


def test_int8_format_validation_detection_and_leaderboard_support() -> None:
    from quant.kl_eval import inspect_quant as iq
    from quant.kl_eval import seo_and_agents as saa
    from quant.kl_eval import validate_submission as vs

    assert "int8" in vs.VALID_FORMATS
    assert bl.clean_format_label("int8") == "INT8"
    assert bl._activation_quant_label("int8") == "W8 (acts: see model card)"
    assert saa._normalize_format_query("int8") == "int8"
    assert saa._normalize_format_query("INT8") == "int8"
    assert saa._canonical_format({"format": "int8", "format_label": "INT8"}) == "int8"
    assert iq.detect_quant_format("org/model-int8", ["model.safetensors"], [], {}) == "int8"
    assert iq.detect_quant_format("org/model", ["model.safetensors"], [], {"config.json": {"quantization_config": {"quant_method": "int8"}}}) == "int8"
    (rec,) = bl._build_serving_recipes({"family_key": "qwen4", "format": "int8", "hf_repo": "org/model-int8"})
    assert rec["url"] == "https://huggingface.co/org/model-int8" and rec["cmd"] == ""
    src = Path(bl.__file__).read_text(encoding="utf-8")
    assert "fmt_int8:" in src and 'if (u === "INT8") return "fmt_int8";' in src


def test_stq_format_validation_detection_and_leaderboard_support() -> None:
    from quant.kl_eval import inspect_quant as iq
    from quant.kl_eval import seo_and_agents as saa
    from quant.kl_eval import validate_submission as vs

    assert "stq" in vs.VALID_FORMATS
    assert "stq" in bl._MULTI_QUANT_REPO_FORMATS
    assert bl.clean_format_label("stq") == "STQ"
    assert bl._activation_quant_label("stq") == "W*A16 (BF16 acts)"
    assert saa._normalize_format_query("stq") == "stq"
    assert saa._normalize_format_query("STQ") == "stq"
    assert saa._canonical_format({"format": "stq", "format_label": "STQ"}) == "stq"
    assert iq.detect_quant_format("org/Qwen4-35B-A3B-STQ", ["Qwen4-35B-A3B-STQ-3.000bpw.bin"], [], {}) == "stq"
    assert bl._norm_manifest_id("Qwen4-35B-A3B-STQ-3.000bpw-16GB.bin", "org/Qwen4-35B-A3B-STQ") != bl._norm_manifest_id(
        "Qwen4-35B-A3B-STQ-2.500bpw-8GB.bin", "org/Qwen4-35B-A3B-STQ"
    )
    (rec,) = bl._build_serving_recipes({"family_key": "qwen4", "format": "stq", "hf_repo": "org/Qwen4-STQ"})
    assert rec["url"] == "https://huggingface.co/org/Qwen4-STQ" and rec["cmd"] == ""
    src = Path(bl.__file__).read_text(encoding="utf-8")
    assert "fmt_stq:" in src and 'if (u === "STQ") return "fmt_stq";' in src


def test_empty_tier_near_floor_fallback_contract() -> None:
    """Empty hardware tiers in Sweet Spot mode fall back to >=75% fits with <80% badge without altering FID_FLOOR_PCT=80."""
    src = Path(bl.__file__).read_text(encoding="utf-8")
    assert "const FID_FLOOR_PCT = 80.0;" in src
    assert "const TIER_FALLBACK_MIN_FID_PCT = 75.0;" in src
    assert "function passesSweetSizeCap(arm, meta)" in src
    assert "function isEligibleNearFloorFallbackArm(arm)" in src
    assert "function belowFloorBadgeHtml(arm, ev)" in src
    assert "function hardwareFallbackSlugsForRig(rig, ignoreScopeMode = false)" in src
    assert "below_sweet_floor:" in src
    assert "isBelowFloorFallback" in src
    assert "isBelowFloorTier" in src
    html = bl.build_index_html(public=True)
    assert "\u2014" not in html and "&mdash;" not in html.lower()

