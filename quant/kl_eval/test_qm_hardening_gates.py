#!/usr/bin/env python3
"""Comprehensive regression tests for QuantMark P0-1..P0-5 & P1-1 hardening gates.

Covers:
  - P0-1: Dual Pareto (`is_pareto_vram` vs `is_pareto_total`, `gpu_bpw` vs `total_bpw`,
    `delta_bpw_eq_vram` vs `delta_bpw_eq_total`) + Playwright dynamic UI switching across
    table Frontier badges, Hero KPIs, Model Summary, Pareto chart, and Detail Drawer.
  - P0-2: DS41 `disk_size_gib` unification (`decoder_only` -> `full_with_engram`, preserving
    `gpu_vram_gib` & `footprint_scopes`) + fail-closed `abs(total - disk) < 1.0` & scope gates.
  - P0-3: Hard fail-closed teacher-consistency gate (`max(|row_teacher_entropy - canonical|) < 1e-3`),
    `--quarantine-divergent-teachers` quarantine payload, and `.quarantine-banner` UI disclosure.
  - P0-4: `scripts/reemit_legacy_cvar5.py` exact parity (<= 1e-9 vs `compute_cvar`), read-only
    source guarantee, null fallback when `.npy` missing, resealed `scorecard_sha256`, and
    fail-closed mixed/legacy CVaR-5% gate in `validate_leaderboard_invariants()`.
  - P0-5: Neutral high-precision `benchmax_anchor` policy (Q8_0/FP8 > neutral standard > vendor).
  - P1-1: `macro_excl_realmark_kl`, `fidelity_excl_realmark_pct`, `realmark_share_pct`, NKL,
    and UI quality-mode toggle (`Macro KL (10)` | `NKL` | `Excl. RealMark (9)`).
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import math
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from quant.kl_eval import build_leaderboard as bl
from quant.kl_eval import render_card as rc
from quant.kl_eval.compare_kl import _canonical_json_sha256
from quant.kl_eval.logit_metrics import compute_cvar
from quant.kl_eval.schema import TIER_TO_ID
from scripts import reemit_legacy_cvar5 as reemit


GIB8 = 8.0 * float(1024**3)
PACK_SHA = "5f21d63588ba99887766554433221100aabbccddeeff00112233445566778899"


def _make_domains(base_kl: float, realmark_mult: float = 1.35) -> dict[str, dict[str, Any]]:
    mults = {
        "agentic": 0.95,
        "code": 0.80,
        "multilingual": 1.45,
        "prose": 0.85,
        "realmark_sessions": realmark_mult,
        "reasoning": 0.70,
        "canary_legal": 0.92,
        "canary_literary": 1.38,
        "canary_scientific": 0.78,
        "canary_syslogs": 0.55,
    }
    return {
        d: {
            "rows": 40,
            "scored_tokens": 50_000,
            "mean_kl": round(base_kl * m, 6),
            "is_canary": d.startswith("canary_"),
        }
        for d, m in mults.items()
    }


def _make_detail_rows(
    base_kl: float,
    *,
    teacher_entropies: list[float] | None = None,
    priv_mult: float = 1.01,
    cvar5_kl: float | None = 0.35,
    cvar5_method: str | None = "global_token_tail_fp64",
) -> dict[str, Any]:
    """Create 20 paired rows (10 public, 10 private_vault) across 2 domains so min_rows_per_tier=5 is satisfied."""
    row_ids: list[str] = []
    row_kl: list[float] = []
    row_domains: list[str] = []
    row_tiers: list[str] = []
    row_tokens: list[int] = []
    row_slices: list[str] = []
    row_te: list[float] = []

    idx = 0
    for dom in ("code", "prose"):
        for tier in ("public", "private_vault"):
            for k in range(5):
                row_ids.append(f"fast_core:{idx}")
                scale = (1.0 + 0.04 * k) * (priv_mult if tier == "private_vault" else 1.0)
                row_kl.append(round(base_kl * scale, 6))
                row_domains.append(dom)
                row_tiers.append(tier)
                row_tokens.append(512)
                row_slices.append("fast_core")
                row_te.append(round(0.95 + 0.02 * (idx % 5), 6))
                idx += 1

    if teacher_entropies is not None:
        assert len(teacher_entropies) == len(row_te)
        row_te = list(teacher_entropies)

    doc: dict[str, Any] = {
        "pack_sha256": PACK_SHA,
        "row_ids": row_ids,
        "row_kl": row_kl,
        "row_domains": row_domains,
        "row_tiers": row_tiers,
        "row_tokens": row_tokens,
        "row_slices": row_slices,
        "row_teacher_entropy": row_te,
        "cvar5_kl": cvar5_kl,
        "cvar5_method": cvar5_method,
    }
    doc["scorecard_sha256"] = _canonical_json_sha256(doc)
    return doc


def _write_hardened_arm(
    root: Path,
    slug: str,
    *,
    family: str = "qwen4",
    fmt: str = "gguf",
    provider: str = "unsloth",
    macro_kl: float = 0.05,
    realmark_mult: float = 1.35,
    gpu_vram_gib: float = 20.0,
    ram_offload_gib: float = 12.0,
    disk_size_gib: float | None = None,
    footprint_scope: str | None = None,
    footprint_scopes: dict[str, Any] | None = None,
    teacher_entropies: list[float] | None = None,
    cvar5_kl: float | None = 0.35,
    cvar5_method: str | None = "global_token_tail_fp64",
    teacher_entropy: float = 0.95,
    priv_mult: float = 1.01,
    hf_repo: str | None = None,
) -> Path:
    arm_dir = root / slug
    scores_dir = arm_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    spec = bl.FAMILY_FOOTPRINT_SPECS[family]
    tot_gib = round(gpu_vram_gib + ram_offload_gib, 4)
    if disk_size_gib is None:
        disk_size_gib = tot_gib
    if spec["bpw_mode"] == "decoder_only":
        eff_bpw = round(gpu_vram_gib * GIB8 / float(spec["decoder_params"]), 4)
    else:
        eff_bpw = round(tot_gib * GIB8 / float(spec["total_params"]), 4)

    by_dom = _make_domains(macro_kl, realmark_mult=realmark_mult)
    macro_all = sum(v["mean_kl"] for v in by_dom.values()) / 10.0
    macro_core = sum(v["mean_kl"] for v in by_dom.values() if not v["is_canary"]) / 6.0
    macro_can = sum(v["mean_kl"] for v in by_dom.values() if v["is_canary"]) / 4.0

    slice_blk: dict[str, Any] = {
        "rows": 20,
        "scored_tokens": 10_240,
        "weighted_mean_kl": macro_all,
        "macro_all_kl": macro_all,
        "macro_core_kl": macro_core,
        "macro_canary_kl": macro_can,
        "fidelity_pct": 100.0 * math.exp(-macro_all),
        "cvar5_kl": cvar5_kl,
        "cvar5_method": cvar5_method,
        "cliff_rate_1": 0.004,
        "cliff_rate_2": 0.001,
        "expected_clean_run": 250.0,
        "teacher_entropy": teacher_entropy,
        "nkl": macro_all / teacher_entropy,
        "top1_match_rate": 0.93,
        "flip_regret": 0.01,
        "hard_flip_05": 0.003,
        "by_domain": by_dom,
        "by_slice": {
            "fast_core": {"rows": 20, "scored_tokens": 10_240, "mean_kl": macro_all},
            "long_32k": {"rows": 4, "scored_tokens": 4_096, "mean_kl": macro_all * 0.92},
        },
        "by_pos_bucket": {
            "0_512": {"rows": 20, "scored_tokens": 2_560, "mean_kl": macro_all * 1.05},
            "8192_plus": {"rows": 4, "scored_tokens": 2_560, "mean_kl": macro_all * 0.95},
        },
        "benchmax_alarm": {
            "status": "OK",
            "private_to_public_ratio": priv_mult,
            "gap_rel_pct": (priv_mult - 1.0) * 100.0,
            "flagged_domains": [],
        },
    }
    summary = {
        "pack_sha256": PACK_SHA,
        "full_release": slice_blk,
        "fast_core": dict(slice_blk),
    }
    (scores_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    detail = _make_detail_rows(
        macro_all,
        teacher_entropies=teacher_entropies,
        priv_mult=priv_mult,
        cvar5_kl=cvar5_kl,
        cvar5_method=cvar5_method,
    )
    (scores_dir / "full_release.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    (scores_dir / "fast_core.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")

    repo = hf_repo or f"{provider}/{slug}-repo"
    meta: dict[str, Any] = {
        "arm": slug,
        "family": family,
        "format": fmt,
        "provider": provider,
        "visibility": "public",
        "model_id_or_path": repo,
        "revision": "abcdef1234567890abcdef1234567890abcdef12",
        "disk_size_gib": disk_size_gib,
        "effective_bpw": eff_bpw,
        "gpu_vram_gib": gpu_vram_gib,
        "ram_offload_gib": ram_offload_gib,
        "total_footprint_gib": tot_gib,
        "vram_split_recorded": True,
        "offload_note": (
            f"{spec['host_table_name']} table in System RAM" if spec["has_host_offload_table"] else ""
        ),
        "bpw_sanity_override_reason": "synthetic_hardening_test",
    }
    if footprint_scope is not None:
        meta["footprint_scope"] = footprint_scope
    if footprint_scopes is not None:
        meta["footprint_scopes"] = footprint_scopes
    (arm_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return arm_dir


def _serve_dir(site_dir: Path) -> socketserver.TCPServer:
    class _Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(site_dir)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ---------------------------------------------------------------------------
# P0-1: Dual Pareto (VRAM vs Total) + GPU BPW vs Total BPW
# ---------------------------------------------------------------------------


def test_p0_1_dual_pareto_vram_vs_total_and_bpw_metrics(tmp_path: Path) -> None:
    res = tmp_path / "results"
    # Qwen4 inversion: arm_a has smallest GPU VRAM (12 GiB) but huge PLE RAM (36 GiB -> 48 GiB total),
    # so it is ON the VRAM Pareto frontier (`is_pareto_vram=True`) yet STRICTLY DOMINATED on Total
    # (`is_pareto_total=False`) by arm_b (27 GiB total, lower KL) and arm_c (30 GiB total, lower KL).
    _write_hardened_arm(res, "qwen4-exlr8-k2-hi-ram", family="qwen4", fmt="exlr8", provider="Kindling AI", macro_kl=0.080, gpu_vram_gib=12.0, ram_offload_gib=36.0)
    _write_hardened_arm(res, "qwen4-unsloth-q3-k-m", family="qwen4", fmt="gguf", provider="unsloth", macro_kl=0.060, gpu_vram_gib=15.0, ram_offload_gib=12.0)
    _write_hardened_arm(res, "qwen4-unsloth-q4-k-m", family="qwen4", fmt="gguf", provider="unsloth", macro_kl=0.035, gpu_vram_gib=18.0, ram_offload_gib=12.0)
    _write_hardened_arm(res, "qwen4-official-fp8", family="qwen4", fmt="fp8", provider="Qwen", macro_kl=0.008, gpu_vram_gib=33.0, ram_offload_gib=24.0)

    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=tmp_path / "out",
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
        validate_invariants=True,
    )
    by_slug = {a["slug"]: a for a in payload["arms"]}

    hi_ram = by_slug["qwen4-exlr8-k2-hi-ram"]
    q3 = by_slug["qwen4-unsloth-q3-k-m"]
    q4 = by_slug["qwen4-unsloth-q4-k-m"]
    fp8 = by_slug["qwen4-official-fp8"]

    # GPU BPW vs Total BPW distinctness and formula parity
    assert hi_ram["gpu_bpw"] < q3["gpu_bpw"] < q4["gpu_bpw"] < fp8["gpu_bpw"]
    assert q3["total_bpw"] < q4["total_bpw"] < hi_ram["total_bpw"] < fp8["total_bpw"]

    # Dual Pareto inversion verified on both full and fast slices
    for sk in ("full", "fast"):
        assert hi_ram[sk]["is_pareto_vram"] is True
        assert hi_ram[sk]["is_pareto_optimal"] is True
        assert hi_ram[sk]["is_pareto_total"] is False

        assert q3[sk]["is_pareto_vram"] is True and q3[sk]["is_pareto_total"] is True
        assert q4[sk]["is_pareto_vram"] is True and q4[sk]["is_pareto_total"] is True
        assert fp8[sk]["is_pareto_vram"] is True and fp8[sk]["is_pareto_total"] is True

        # q4 is interior on both frontiers -> positive delta_bpw_eq on VRAM & Total
        assert q4[sk]["delta_bpw_eq_vram"] is not None
        assert q4[sk]["delta_bpw_eq_total"] is not None
        assert q4[sk]["delta_bpw_eq"] == q4[sk]["delta_bpw_eq_vram"]
        assert q4[sk]["ref_bpw_at_kl_vram"] != q4[sk]["ref_bpw_at_kl_total"]


# ---------------------------------------------------------------------------
# P0-2: DS41 disk_size_gib unification & fail-closed invariant gates
# ---------------------------------------------------------------------------


def test_mtp_credit_limit_in_leaderboard_gate():
    def errs(mtp, tier):
        arm = {"arm": "a", "family_key": "qwen38", "trust_tier": tier, "gpu_vram_gib": 14.0,
               "ram_offload_gib": 0.0, "total_footprint_gib": 14.0, "disk_size_gib": 14.8,
               "mtp_excluded_gib": mtp}
        return [e for e in bl.validate_leaderboard_invariants({"arms": [arm]}) if "mtp_excluded_gib" in e]

    # The loaders round to three decimals: a value that validate accepts must pass here too.
    limit = bl.vs.TEACHER_MTP_PARAMS["qwen38"] * 2 * 1.01 / 1024**3
    for tier in ("community", "verified"):
        assert errs(None, tier) == errs(bl._r(limit, 3), tier) == []
        for bad in (0.81, "0.5", float("nan"), -1.0):
            assert errs(bad, tier), (tier, bad)


def test_p0_2_ds41_disk_size_unification_and_fail_closed_gates(tmp_path: Path) -> None:
    res = tmp_path / "results"
    dec_bpw = round(205.0 * GIB8 / float(bl.FAMILY_FOOTPRINT_SPECS["ds41"]["decoder_params"]), 4)
    full_bpw = round(390.0 * GIB8 / float(bl.FAMILY_FOOTPRINT_SPECS["ds41"]["total_params"]), 4)

    # Arm 1 simulates legacy DS41 metadata reporting decoder_only disk_size_gib=205 alongside full_with_engram=390
    _write_hardened_arm(
        res,
        "ds41-exlr8-k3",
        family="ds41",
        fmt="exlr8",
        provider="Kindling AI",
        macro_kl=0.045,
        gpu_vram_gib=205.0,
        ram_offload_gib=185.0,
        disk_size_gib=205.0,
        footprint_scope="decoder_only",
        footprint_scopes={
            "decoder_only": {"disk_size_gib": 205.0, "effective_bpw": dec_bpw},
            "full_with_engram": {"disk_size_gib": 390.0, "effective_bpw": full_bpw},
        },
    )
    _write_hardened_arm(
        res,
        "ds41-unsloth-ud-q4-k-xl",
        family="ds41",
        fmt="gguf",
        provider="unsloth",
        macro_kl=0.032,
        gpu_vram_gib=240.0,
        ram_offload_gib=180.0,
        disk_size_gib=420.0,
        footprint_scope="full_with_engram",
    )

    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=tmp_path / "out",
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
        validate_invariants=True,
    )
    by_slug = {a["slug"]: a for a in payload["arms"]}
    exlr8 = by_slug["ds41-exlr8-k3"]

    # Unified to full_with_engram while preserving GPU decoder-only VRAM and dual footprint_scopes
    assert exlr8["footprint_scope"] == "full_with_engram"
    assert abs(exlr8["disk_size_gib"] - 390.0) < 0.01
    assert abs(exlr8["total_footprint_gib"] - 390.0) < 0.01
    assert abs(exlr8["gpu_vram_gib"] - 205.0) < 0.01
    assert abs(exlr8["ram_offload_gib"] - 185.0) < 0.01
    assert abs(exlr8["gpu_bpw"] - dec_bpw) < 0.01
    assert abs(exlr8["total_bpw"] - full_bpw) < 0.01
    assert "decoder_only" in exlr8["footprint_scopes"]
    assert "full_with_engram" in exlr8["footprint_scopes"]

    # Fail-closed gate checks on mutated payloads
    bad_disk = json.loads(json.dumps(payload))
    bad_disk["arms"][0]["disk_size_gib"] = 205.0
    errs_disk = bl.validate_leaderboard_invariants(bad_disk)
    assert any("Asymmetric disk_size_gib vs total_footprint_gib" in e for e in errs_disk)

    bad_scope = json.loads(json.dumps(payload))
    bad_scope["arms"][0]["footprint_scope"] = "decoder_only"
    errs_scope = bl.validate_leaderboard_invariants(bad_scope)
    assert any("cannot publish footprint_scope='decoder_only'" in e for e in errs_scope)
    assert any("Mixed footprint_scope" in e for e in errs_scope)

    bad_tot_bpw = json.loads(json.dumps(payload))
    bad_tot_bpw["arms"][0]["total_bpw"] = 9.999
    errs_bpw = bl.validate_leaderboard_invariants(bad_tot_bpw)
    assert any("Total BPW mismatch" in e for e in errs_bpw)

    # Explicit excluded vision/MTP auxiliary weights reconcile disk_size_gib vs total_footprint_gib cleanly
    ok_aux = json.loads(json.dumps(payload))
    ok_aux["arms"][0]["disk_size_gib"] = ok_aux["arms"][0]["total_footprint_gib"] + 1.322
    ok_aux["arms"][0]["mtp_excluded_gib"] = 0.477
    ok_aux["arms"][0]["visual_excluded_gib"] = 0.832
    assert bl.validate_leaderboard_invariants(ok_aux) == []

    bad_aux_neg = json.loads(json.dumps(ok_aux))
    bad_aux_neg["arms"][0]["mtp_excluded_gib"] = -0.5
    assert any("Invalid excluded auxiliary weight size" in e for e in bl.validate_leaderboard_invariants(bad_aux_neg))

    bad_aux_big = json.loads(json.dumps(ok_aux))
    bad_aux_big["arms"][0]["visual_excluded_gib"] = 6.0
    assert any("Invalid excluded auxiliary weight size" in e for e in bl.validate_leaderboard_invariants(bad_aux_big))

    # Large MoE MTP layer (e.g. 7.4B GLM-5.3 MTP at 6-bit = 5.24 GiB + 1.05 GiB vision) reconciles cleanly
    ok_large_mtp = json.loads(json.dumps(payload))
    ok_large_mtp["arms"][0]["disk_size_gib"] = ok_large_mtp["arms"][0]["total_footprint_gib"] + 6.303
    ok_large_mtp["arms"][0]["mtp_excluded_gib"] = 5.242
    ok_large_mtp["arms"][0]["visual_excluded_gib"] = 1.050
    ok_large_mtp["arms"][0]["container_overhead_gib"] = 0.011
    assert bl.validate_leaderboard_invariants(ok_large_mtp) == []

    bad_mtp_huge = json.loads(json.dumps(ok_large_mtp))
    bad_mtp_huge["arms"][0]["mtp_excluded_gib"] = 27.5
    assert any("Invalid excluded auxiliary weight size" in e for e in bl.validate_leaderboard_invariants(bad_mtp_huge))

    # GLM-5.4 BF16 teacher MTP (18.539 GiB) + vision (1.222 GiB) = 19.761 GiB reconciles cleanly under per-family ceiling
    glm54_arm = {
        "arm": "glm54-official-bf16",
        "family_key": "glm54",
        "trust_tier": "verified",
        "gpu_vram_gib": 1384.648,
        "ram_offload_gib": 0.0,
        "total_footprint_gib": 1384.648,
        "disk_size_gib": 1404.408,
        "mtp_excluded_gib": 18.539,
        "visual_excluded_gib": 1.222,
    }
    assert [e for e in bl.validate_leaderboard_invariants({"arms": [glm54_arm]}) if "excluded" in e or "mtp_excluded" in e] == []
    glm54_over = dict(glm54_arm, mtp_excluded_gib=19.0, disk_size_gib=1404.870)
    assert any("exceeds the glm54 limit" in e for e in bl.validate_leaderboard_invariants({"arms": [glm54_over]}))

    # Malformed / NaN / bool / overflow excluded aux values must fail closed (never silently bypass disk parity)
    for field, bad_val in (
        ("visual_excluded_gib", float("nan")),
        ("container_overhead_gib", float("nan")),
        ("visual_excluded_gib", True),
        ("container_overhead_gib", True),
        ("mtp_excluded_gib", "abc"),
        ("mtp_excluded_gib", 10**350),
    ):
        malformed = dict(glm54_arm, disk_size_gib=2000.0)
        malformed[field] = bad_val
        errs_m = bl.validate_leaderboard_invariants({"arms": [malformed]})
        assert any("Invalid excluded auxiliary weight size" in e for e in errs_m), (field, bad_val, errs_m)

    bad_aux_gap = json.loads(json.dumps(ok_aux))
    bad_aux_gap["arms"][0]["disk_size_gib"] = bad_aux_gap["arms"][0]["total_footprint_gib"] + 3.0
    assert any("Asymmetric disk_size_gib vs total_footprint_gib" in e for e in bl.validate_leaderboard_invariants(bad_aux_gap))


# ---------------------------------------------------------------------------
# P0-4: CVaR-5% deterministic CPU re-emitter, null fallback & mixed/legacy gate
# ---------------------------------------------------------------------------


def _build_synthetic_packed_corpus(packed_dir: Path) -> dict[str, Any]:
    packed_dir.mkdir(parents=True, exist_ok=True)
    # fast_core: 3 rows (row 2 is calib_trap so we verify calib_trap exclusion!)
    fc_sm = np.array(
        [
            [True, True, True, True, False, False],
            [True, True, True, True, True, False],
            [True, True, True, False, False, False],
        ],
        dtype=np.bool_,
    )
    fc_ti = np.array([TIER_TO_ID["public"], TIER_TO_ID["private_vault"], TIER_TO_ID["calib_trap"]], dtype=np.int32)
    # full_extension: 2 rows
    fe_sm = np.array(
        [
            [True, True, True, True, True, True],
            [True, True, False, False, False, False],
        ],
        dtype=np.bool_,
    )
    fe_ti = np.array([TIER_TO_ID["public"], TIER_TO_ID["private_vault"]], dtype=np.int32)
    # long_32k: 1 row
    l32_sm = np.array([[True, True, True, True, True, True, True, True]], dtype=np.bool_)
    l32_ti = np.array([TIER_TO_ID["public"]], dtype=np.int32)

    np.save(packed_dir / "fast_core_score_mask.npy", fc_sm)
    np.save(packed_dir / "fast_core_tier_ids.npy", fc_ti)
    np.save(packed_dir / "full_extension_score_mask.npy", fe_sm)
    np.save(packed_dir / "full_extension_tier_ids.npy", fe_ti)
    np.save(packed_dir / "long_32k_score_mask.npy", l32_sm)
    np.save(packed_dir / "long_32k_tier_ids.npy", l32_ti)

    h_fast = hashlib.sha256(np.ascontiguousarray(fc_sm).tobytes()).hexdigest()
    h_full_obj = hashlib.sha256()
    for arr in (fc_sm, fe_sm, l32_sm):
        h_full_obj.update(np.ascontiguousarray(arr).tobytes())
    return {
        "fc_sm": fc_sm,
        "fe_sm": fe_sm,
        "l32_sm": l32_sm,
        "fast_sha": h_fast,
        "full_sha": h_full_obj.hexdigest(),
    }


def test_p0_4_cvar5_reemit_exact_parity_null_fallback_and_mixed_gate(tmp_path: Path) -> None:
    packed_root = tmp_path / "packed"
    pinfo = _build_synthetic_packed_corpus(packed_root / "qwen4-35b-a3b")

    source_dir = tmp_path / "source_ro"
    stage_dir = tmp_path / "stage"

    rng = np.random.default_rng(2026)
    fs_kl = rng.exponential(scale=0.12, size=(5, 6)).astype(np.float64)
    # Put huge KL in the calib_trap row (row 2) so if calib_trap were mistakenly included, CVaR would explode!
    fs_kl[2, :] = 999.0
    l32_kl = rng.exponential(scale=0.18, size=(1, 8)).astype(np.float64)

    # Exact reference CVaR-5% matching emit_scores.py:660
    fast_ranked = np.concatenate([fs_kl[0][pinfo["fc_sm"][0]], fs_kl[1][pinfo["fc_sm"][1]]])
    full_ranked = np.concatenate(
        [
            fs_kl[0][pinfo["fc_sm"][0]],
            fs_kl[1][pinfo["fc_sm"][1]],
            fs_kl[3][pinfo["fe_sm"][0]],
            fs_kl[4][pinfo["fe_sm"][1]],
            l32_kl[0][pinfo["l32_sm"][0]],
        ]
    )
    expected_fast_cvar5 = float(compute_cvar(fast_ranked))
    expected_full_cvar5 = float(compute_cvar(full_ranked))
    assert expected_full_cvar5 < 10.0, "calib_trap row (999.0) must not leak into ranked CVaR"

    fast_row_kl = [float(fs_kl[i][pinfo["fc_sm"][i]].mean()) for i in range(3)]
    fast_row_tok = [int(pinfo["fc_sm"][i].sum()) for i in range(3)]
    full_row_kl = fast_row_kl + [
        float(fs_kl[3][pinfo["fe_sm"][0]].mean()),
        float(fs_kl[4][pinfo["fe_sm"][1]].mean()),
        float(l32_kl[0][pinfo["l32_sm"][0]].mean()),
    ]
    full_row_tok = fast_row_tok + [
        int(pinfo["fe_sm"][0].sum()),
        int(pinfo["fe_sm"][1].sum()),
        int(pinfo["l32_sm"][0].sum()),
    ]

    def _write_cvar_arm(name: str, *, legacy: bool, with_npy: bool) -> Path:
        adir = source_dir / name
        sdir = adir / "scores"
        sdir.mkdir(parents=True, exist_ok=True)
        fr: dict[str, Any] = {
            "score_mask_sha256": pinfo["full_sha"],
            "row_kl": full_row_kl,
            "row_tokens": full_row_tok,
        }
        fc: dict[str, Any] = {
            "score_mask_sha256": pinfo["fast_sha"],
            "row_kl": fast_row_kl,
            "row_tokens": fast_row_tok,
        }
        if not legacy:
            fr["cvar5_kl"] = expected_full_cvar5
            fc["cvar5_kl"] = expected_fast_cvar5
            fr["cvar5_method"] = reemit.GLOBAL_CVAR5_METHOD
            fc["cvar5_method"] = reemit.GLOBAL_CVAR5_METHOD
        fr["scorecard_sha256"] = _canonical_json_sha256(fr)
        fc["scorecard_sha256"] = _canonical_json_sha256(fc)

        summary = {
            "metadata": {"family": "qwen4", "arm": name},
            "full_release": {"macro_all_kl": 0.05, "cvar5_kl": 0.999 if legacy else expected_full_cvar5},
            "fast_core": {"macro_all_kl": 0.05, "cvar5_kl": 0.888 if legacy else expected_fast_cvar5},
        }
        (sdir / "full_release.json").write_text(json.dumps(fr), encoding="utf-8")
        (sdir / "fast_core.json").write_text(json.dumps(fc), encoding="utf-8")
        (sdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (adir / "run_meta.json").write_text(json.dumps({"arm": name, "family": "qwen4"}), encoding="utf-8")
        if with_npy:
            np.save(adir / "full_standard_kl.npy", fs_kl)
            np.save(adir / "long_32k_kl.npy", l32_kl)
        return adir

    _write_cvar_arm("qwen4-already-global", legacy=False, with_npy=True)
    _write_cvar_arm("qwen4-legacy-reemit", legacy=True, with_npy=True)
    _write_cvar_arm("qwen4-legacy-no-npy", legacy=True, with_npy=False)

    # Snapshot source file hashes to guarantee read-only source behavior
    def _tree_hashes(root: Path) -> dict[str, str]:
        return {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before_hashes = _tree_hashes(source_dir)
    manifest = reemit.reemit_legacy_cvar5_dir(
        source_dir=source_dir,
        packed_root=packed_root,
        stage_dir=stage_dir,
        verify_global=True,
    )
    assert _tree_hashes(source_dir) == before_hashes, "source_dir must NEVER be mutated"

    assert manifest["counts"] == {
        "total_arms": 3,
        "already_global": 1,
        "already_global_verified_with_npy": 1,
        "already_global_without_npy": 0,
        "legacy_total": 2,
        "legacy_reemitted_global": 1,
        "legacy_missing_npy_nulled": 1,
    }
    assert manifest["global_parity_check"]["max_full_cvar5_abs_diff"] <= 1e-12
    assert manifest["global_parity_check"]["max_fast_cvar5_abs_diff"] <= 1e-12
    assert manifest["global_parity_check"]["passed"] is True
    assert manifest["legacy_row_kl_max_abs_diff"] <= 1e-12

    # Check staged re-emitted arm exact parity and resealed scorecard_sha256
    re_fr = json.loads((stage_dir / "qwen4-legacy-reemit" / "scores" / "full_release.json").read_text(encoding="utf-8"))
    re_fc = json.loads((stage_dir / "qwen4-legacy-reemit" / "scores" / "fast_core.json").read_text(encoding="utf-8"))
    re_sm = json.loads((stage_dir / "qwen4-legacy-reemit" / "scores" / "summary.json").read_text(encoding="utf-8"))
    assert abs(re_fr["cvar5_kl"] - expected_full_cvar5) <= 1e-12
    assert abs(re_fc["cvar5_kl"] - expected_fast_cvar5) <= 1e-12
    assert re_fr["cvar5_method"] == reemit.GLOBAL_CVAR5_METHOD
    assert re_sm["full_release"]["cvar5_kl"] == re_fr["cvar5_kl"]
    assert re_sm["full_release"]["cvar5_method"] == reemit.GLOBAL_CVAR5_METHOD
    re_fr_no_sha = {k: v for k, v in re_fr.items() if k != "scorecard_sha256"}
    assert re_fr["scorecard_sha256"] == _canonical_json_sha256(re_fr_no_sha)

    # Check staged nulled arm (missing .npy)
    nu_fr = json.loads((stage_dir / "qwen4-legacy-no-npy" / "scores" / "full_release.json").read_text(encoding="utf-8"))
    nu_sm = json.loads((stage_dir / "qwen4-legacy-no-npy" / "scores" / "summary.json").read_text(encoding="utf-8"))
    assert nu_fr["cvar5_kl"] is None
    assert nu_fr["cvar5_method"] == reemit.LEGACY_CVAR5_METHOD
    assert nu_sm["full_release"]["cvar5_kl"] is None
    assert nu_sm["full_release"]["cvar5_method"] == reemit.LEGACY_CVAR5_METHOD

    # Check fail-closed CVaR-5% gates in validate_leaderboard_invariants()
    res_gate = tmp_path / "res_gate"
    _write_hardened_arm(res_gate, "qwen4-a-global", family="qwen4", macro_kl=0.05, gpu_vram_gib=18.0, ram_offload_gib=12.0, cvar5_kl=0.32, cvar5_method="global_token_tail_fp64")
    _write_hardened_arm(res_gate, "qwen4-b-nulled", family="qwen4", macro_kl=0.06, gpu_vram_gib=16.0, ram_offload_gib=12.0, cvar5_kl=None, cvar5_method="row_avg_legacy")
    ok_payload = bl.build_leaderboard(
        results_dir=res_gate,
        out_dir=tmp_path / "out_gate",
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
        validate_invariants=True,
    )
    assert bl.validate_leaderboard_invariants(ok_payload) == []

    # Publishing a non-null legacy CVaR-5% value must fail closed
    bad_legacy = json.loads(json.dumps(ok_payload))
    bad_legacy["arms"][1]["full"]["cvar5_kl"] = 0.44
    bad_legacy["arms"][1]["full"]["cvar5_method"] = "row_avg_legacy"
    errs_leg = bl.validate_leaderboard_invariants(bad_legacy)
    assert any("Legacy non-global CVaR-5%" in e for e in errs_leg)

    # Mixing two distinct non-null CVaR-5% methods within the same family must fail closed
    bad_mixed = json.loads(json.dumps(ok_payload))
    bad_mixed["arms"][1]["full"]["cvar5_kl"] = 0.44
    bad_mixed["arms"][1]["full"]["cvar5_method"] = "custom_approx_v2"
    errs_mix = bl.validate_leaderboard_invariants(bad_mixed)
    assert any("Mixed CVaR-5% definitions" in e for e in errs_mix)


# ---------------------------------------------------------------------------
# P0-3: Fail-closed teacher-consistency gate & quarantine disclosure
# ---------------------------------------------------------------------------


def test_p0_3_teacher_consistency_fail_closed_and_quarantine(tmp_path: Path) -> None:
    res = tmp_path / "results"
    canon_te = [round(0.95 + 0.02 * (i % 5), 6) for i in range(20)]
    divergent_te = list(canon_te)
    divergent_te[2] = round(divergent_te[2] + 0.0056, 6)

    _write_hardened_arm(res, "gemma4-31b-ggml-q8-0", family="gemma4-31b", fmt="gguf", provider="ggml-org", macro_kl=0.005, gpu_vram_gib=31.0, ram_offload_gib=0.0, teacher_entropies=canon_te)
    _write_hardened_arm(res, "gemma4-31b-unsloth-q4-k-m", family="gemma4-31b", fmt="gguf", provider="unsloth", macro_kl=0.030, gpu_vram_gib=18.0, ram_offload_gib=0.0, teacher_entropies=canon_te)
    _write_hardened_arm(res, "gemma4-31b-unsloth-q3-k-m", family="gemma4-31b", fmt="gguf", provider="unsloth", macro_kl=0.045, gpu_vram_gib=15.0, ram_offload_gib=0.0, teacher_entropies=canon_te)
    _write_hardened_arm(res, "gemma4-31b-unsloth-ud-q2-k-xl", family="gemma4-31b", fmt="gguf", provider="unsloth", macro_kl=0.070, gpu_vram_gib=12.0, ram_offload_gib=0.0, teacher_entropies=divergent_te)

    # 1. Fails closed by default without quarantine flag
    with pytest.raises(ValueError, match="TEACHER CONSISTENCY GATE FAILED"):
        bl.build_leaderboard(
            results_dir=res,
            out_dir=tmp_path / "out_fail",
            public=True,
            skip_cards=True,
            assets_src=tmp_path / "none",
            validate_invariants=True,
            quarantine_divergent_teachers=False,
        )

    # 2. Quarantine flag isolates divergent arm cleanly & attaches disclosure to models[]
    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=tmp_path / "out_ok",
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
        validate_invariants=True,
        quarantine_divergent_teachers=True,
    )
    active_slugs = {a["slug"] for a in payload["arms"]}
    assert "gemma4-31b-unsloth-ud-q2-k-xl" not in active_slugs
    assert len(payload["arms"]) == 3
    assert payload["quarantined_arms_count"] == 1
    q = payload["quarantined_arms"][0]
    assert q["slug"] == "gemma4-31b-unsloth-ud-q2-k-xl"
    assert abs(q["max_teacher_entropy_diff"] - 0.0056) < 1e-5
    assert q["affected_rows"] == 1
    assert q["worst_row_id"] == "fast_core:2"

    m_g31 = next(m for m in payload["models"] if m["key"] == "gemma4-31b")
    assert len(m_g31["quarantined_arms"]) == 1
    assert m_g31["quarantined_arms"][0]["slug"] == "gemma4-31b-unsloth-ud-q2-k-xl"

    # 3. 2-arm pairwise divergence check also fails closed (midpoint median must NOT hide 0.0014 diff)
    res2 = tmp_path / "results_2arm"
    te2_bad = list(canon_te)
    te2_bad[0] = round(te2_bad[0] + 0.0014, 6)
    _write_hardened_arm(res2, "qwen38-unsloth-q8-0", family="qwen38", fmt="gguf", provider="unsloth", macro_kl=0.005, gpu_vram_gib=27.0, ram_offload_gib=0.0, teacher_entropies=canon_te)
    _write_hardened_arm(res2, "qwen38-unsloth-q4-k-m", family="qwen38", fmt="gguf", provider="unsloth", macro_kl=0.030, gpu_vram_gib=15.0, ram_offload_gib=0.0, teacher_entropies=te2_bad)
    with pytest.raises(ValueError, match="TEACHER CONSISTENCY GATE FAILED"):
        bl.build_leaderboard(
            results_dir=res2,
            out_dir=tmp_path / "out_2arm",
            public=True,
            skip_cards=True,
            assets_src=tmp_path / "none",
        )

    # 4. Invariant validator catches leaked teacher_entropy_max_diff >= 1e-3 or missing value on multi-arm family
    bad_te = json.loads(json.dumps(payload))
    bad_te["arms"][0]["teacher_entropy_max_diff"] = 0.0025
    assert any("Teacher entropy divergence gate failed" in e for e in bl.validate_leaderboard_invariants(bad_te))

    missing_te = json.loads(json.dumps(payload))
    missing_te["arms"][0].pop("teacher_entropy_max_diff", None)
    assert any("Missing teacher_entropy_max_diff" in e for e in bl.validate_leaderboard_invariants(missing_te))


def test_b2_teacher_gate_uncheckable_shortened_and_reversed_row_ids(tmp_path: Path) -> None:
    """B2 regression: missing/malformed/non-finite/shortened/reversed row_ids NEVER fail open."""
    canon_te = [round(0.90 + 0.03 * i, 6) for i in range(20)]

    def _make_base(sub: Path) -> Path:
        _write_hardened_arm(sub, "ds41-a", family="ds41", fmt="gguf", provider="unsloth", macro_kl=0.02, gpu_vram_gib=240.0, ram_offload_gib=188.0, teacher_entropies=canon_te)
        _write_hardened_arm(sub, "ds41-b", family="ds41", fmt="gguf", provider="unsloth", macro_kl=0.03, gpu_vram_gib=210.0, ram_offload_gib=188.0, teacher_entropies=canon_te)
        _write_hardened_arm(sub, "ds41-c", family="ds41", fmt="gguf", provider="unsloth", macro_kl=0.04, gpu_vram_gib=190.0, ram_offload_gib=188.0, teacher_entropies=canon_te)
        return _write_hardened_arm(sub, "ds41-bad", family="ds41", fmt="exlr8", provider="Kindling AI", macro_kl=0.05, gpu_vram_gib=170.0, ram_offload_gib=188.0, teacher_entropies=canon_te)

    # Case 1: Missing full_release.json
    r1 = tmp_path / "case_missing"
    bad1 = _make_base(r1)
    (bad1 / "scores" / "full_release.json").unlink()
    with pytest.raises(ValueError, match="TEACHER CONSISTENCY GATE FAILED"):
        bl.build_leaderboard(r1, tmp_path / "o1", public=True, skip_cards=True, assets_src=tmp_path / "none")
    pay1 = bl.build_leaderboard(r1, tmp_path / "o1q", public=True, skip_cards=True, assets_src=tmp_path / "none", quarantine_divergent_teachers=True, validate_invariants=True)
    assert [q["slug"] for q in pay1["quarantined_arms"]] == ["ds41-bad"]
    assert pay1["quarantined_arms"][0]["reason"] == "uncheckable_teacher_entropy"

    # Case 2: Non-finite (NaN) teacher entropy
    r2 = tmp_path / "case_nan"
    bad2 = _make_base(r2)
    fp2 = bad2 / "scores" / "full_release.json"
    d2 = json.loads(fp2.read_text(encoding="utf-8"))
    d2["row_teacher_entropy"][0] = float("nan")
    fp2.write_text(json.dumps(d2, allow_nan=True), encoding="utf-8")
    with pytest.raises(ValueError, match="TEACHER CONSISTENCY GATE FAILED"):
        bl.build_leaderboard(r2, tmp_path / "o2", public=True, skip_cards=True, assets_src=tmp_path / "none")
    pay2 = bl.build_leaderboard(r2, tmp_path / "o2q", public=True, skip_cards=True, assets_src=tmp_path / "none", quarantine_divergent_teachers=True, validate_invariants=True)
    assert [q["slug"] for q in pay2["quarantined_arms"]] == ["ds41-bad"]

    # Case 3: Shortened singleton-length array (10 rows vs canonical 20)
    r3 = tmp_path / "case_short"
    bad3 = _make_base(r3)
    fp3 = bad3 / "scores" / "full_release.json"
    d3 = json.loads(fp3.read_text(encoding="utf-8"))
    d3["row_ids"] = d3["row_ids"][:10]
    d3["row_teacher_entropy"] = d3["row_teacher_entropy"][:10]
    fp3.write_text(json.dumps(d3), encoding="utf-8")
    with pytest.raises(ValueError, match="TEACHER CONSISTENCY GATE FAILED"):
        bl.build_leaderboard(r3, tmp_path / "o3", public=True, skip_cards=True, assets_src=tmp_path / "none")
    pay3 = bl.build_leaderboard(r3, tmp_path / "o3q", public=True, skip_cards=True, assets_src=tmp_path / "none", quarantine_divergent_teachers=True, validate_invariants=True)
    assert [q["slug"] for q in pay3["quarantined_arms"]] == ["ds41-bad"]

    # Case 4: Reversed row_ids paired with unreversed canonical values (must align by row_id and catch!)
    r4 = tmp_path / "case_reversed"
    bad4 = _make_base(r4)
    fp4 = bad4 / "scores" / "full_release.json"
    d4 = json.loads(fp4.read_text(encoding="utf-8"))
    d4["row_ids"] = list(reversed(d4["row_ids"]))
    fp4.write_text(json.dumps(d4), encoding="utf-8")
    with pytest.raises(ValueError, match="TEACHER CONSISTENCY GATE FAILED"):
        bl.build_leaderboard(r4, tmp_path / "o4", public=True, skip_cards=True, assets_src=tmp_path / "none")
    pay4 = bl.build_leaderboard(r4, tmp_path / "o4q", public=True, skip_cards=True, assets_src=tmp_path / "none", quarantine_divergent_teachers=True, validate_invariants=True)
    assert [q["slug"] for q in pay4["quarantined_arms"]] == ["ds41-bad"]
    assert pay4["quarantined_arms"][0]["reason"] == "teacher_entropy_divergence"
    assert pay4["quarantined_arms"][0]["max_teacher_entropy_diff"] > 0.5


def test_m3_cvar5_summary_scorecard_parity_fails_closed(tmp_path: Path) -> None:
    """M3 regression: summary.json cvar5_kl tampering vs authoritative scorecard fails closed."""
    res = tmp_path / "res_m3"
    adir = _write_hardened_arm(
        res, "qwen4-cvar-tamper", family="qwen4", fmt="gguf", provider="unsloth",
        macro_kl=0.04, gpu_vram_gib=18.0, ram_offload_gib=12.0,
        cvar5_kl=0.35, cvar5_method="global_token_tail_fp64",
    )
    sp = adir / "scores" / "summary.json"
    sm = json.loads(sp.read_text(encoding="utf-8"))
    sm["full_release"]["cvar5_kl"] = 9.9
    sp.write_text(json.dumps(sm), encoding="utf-8")
    with pytest.raises(ValueError, match="CVaR-5% parity violation"):
        bl.load_arm_record(adir, public=True)

    # Also verify unverified summary-only cvar5_kl (when authoritative scorecard has None) is nulled, never leaked
    res2 = tmp_path / "res_m3_null"
    adir2 = _write_hardened_arm(
        res2, "qwen4-cvar-unverified", family="qwen4", fmt="gguf", provider="unsloth",
        macro_kl=0.04, gpu_vram_gib=18.0, ram_offload_gib=12.0,
        cvar5_kl=None, cvar5_method="row_avg_legacy",
    )
    sp2 = adir2 / "scores" / "summary.json"
    sm2 = json.loads(sp2.read_text(encoding="utf-8"))
    sm2["full_release"]["cvar5_kl"] = 0.777
    sp2.write_text(json.dumps(sm2), encoding="utf-8")
    rec2 = bl.load_arm_record(adir2, public=True)
    assert rec2["full"]["cvar5_kl"] is None
    assert rec2["full"]["cvar5_method"] == "row_avg_legacy"


# ---------------------------------------------------------------------------
# P0-5: Neutral high-precision benchmax_anchor policy
# ---------------------------------------------------------------------------


def test_p0_5_neutral_high_precision_benchmax_anchor_preference(tmp_path: Path) -> None:
    # Direct tier unit checks
    assert bl._anchor_neutrality_tier({"slug": "qwen4-official-fp8", "format": "fp8", "provider": "Qwen", "effective_bpw": 8.1}) == 0
    assert bl._anchor_neutrality_tier({"slug": "qwen38-unsloth-q8-0", "format": "gguf", "provider": "unsloth", "effective_bpw": 8.5}) == 0
    assert bl._anchor_neutrality_tier({"slug": "mistral5-nano-unsloth-ud-q8-k-xl", "format": "gguf", "provider": "unsloth", "effective_bpw": 8.8}) == 0
    # Low-bit neutral GGUF (including bartowski IQ1_S or misnamed low-bpw Q8) MUST be Tier 1, NOT Tier 0!
    assert bl._anchor_neutrality_tier({"slug": "glm53-bartowski-iq1-s", "format": "gguf", "provider": "bartowski", "effective_bpw": 1.8}) == 1
    assert bl._anchor_neutrality_tier({"slug": "ds41-unsloth-ud-q4-k-xl", "format": "gguf", "provider": "unsloth", "effective_bpw": 4.5}) == 1
    assert bl._anchor_neutrality_tier({"slug": "qwen4-unsloth-q8-0-lowbpw", "format": "gguf", "provider": "unsloth", "effective_bpw": 4.0}) == 1
    # Vendor low-bit / QAT arms MUST be Tier 2
    assert bl._anchor_neutrality_tier({"slug": "qwen4-exlr8-k4", "format": "exlr8", "provider": "Kindling AI", "effective_bpw": 4.1}) == 2
    assert bl._anchor_neutrality_tier({"slug": "qwen4-exlr8-v2-k4", "format": "exlr8-v2", "provider": "community", "effective_bpw": 4.1}) == 2
    assert bl._anchor_neutrality_tier({"slug": "qwen4-exl3-8bpw", "format": "exl3", "provider": "turboderp", "effective_bpw": 8.0}) == 2
    assert bl._anchor_neutrality_tier({"slug": "qwen4-qat-q8-0", "format": "gguf", "provider": "unsloth", "effective_bpw": 8.5}) == 2

    # End-to-end Case A: official FP8 (KL=0.008) MUST beat lower-KL EXLR8 (KL=0.004) as family anchor
    res_a = tmp_path / "res_a"
    _write_hardened_arm(res_a, "qwen4-exlr8-k4", family="qwen4", fmt="exlr8", provider="Kindling AI", macro_kl=0.004, gpu_vram_gib=18.0, ram_offload_gib=12.0)
    _write_hardened_arm(res_a, "qwen4-official-fp8", family="qwen4", fmt="fp8", provider="Qwen", macro_kl=0.008, gpu_vram_gib=33.0, ram_offload_gib=24.0)
    _write_hardened_arm(res_a, "qwen4-unsloth-q4-k-m", family="qwen4", fmt="gguf", provider="unsloth", macro_kl=0.030, gpu_vram_gib=19.0, ram_offload_gib=12.0)
    pay_a = bl.build_leaderboard(res_a, tmp_path / "out_a", public=True, skip_cards=True, assets_src=tmp_path / "none")
    m_q4 = next(m for m in pay_a["models"] if m["key"] == "qwen4")
    assert m_q4["benchmax_anchor"] == "qwen4-official-fp8"

    # End-to-end Case B: no Q8/FP8 exists -> neutral standard GGUF beats lower-KL EXLR8
    res_b = tmp_path / "res_b"
    _write_hardened_arm(res_b, "glm53-exlr8-k4", family="glm53", fmt="exlr8", provider="Kindling AI", macro_kl=0.015, gpu_vram_gib=160.0, ram_offload_gib=0.0)
    _write_hardened_arm(res_b, "glm53-bartowski-q4-k-m", family="glm53", fmt="gguf", provider="bartowski", macro_kl=0.032, gpu_vram_gib=175.0, ram_offload_gib=0.0)
    pay_b = bl.build_leaderboard(res_b, tmp_path / "out_b", public=True, skip_cards=True, assets_src=tmp_path / "none")
    m_glm = next(m for m in pay_b["models"] if m["key"] == "glm53")
    assert m_glm["benchmax_anchor"] == "glm53-bartowski-q4-k-m"

    # End-to-end Case C: only EXLR8 arms exist -> graceful fallback without error
    res_c = tmp_path / "res_c"
    _write_hardened_arm(res_c, "qwen38-exlr8-k4", family="qwen38", fmt="exlr8", provider="Kindling AI", macro_kl=0.020, gpu_vram_gib=14.0, ram_offload_gib=0.0)
    _write_hardened_arm(res_c, "qwen38-exlr8-k3", family="qwen38", fmt="exlr8", provider="Kindling AI", macro_kl=0.038, gpu_vram_gib=11.0, ram_offload_gib=0.0)
    pay_c = bl.build_leaderboard(res_c, tmp_path / "out_c", public=True, skip_cards=True, assets_src=tmp_path / "none")
    m_q38 = next(m for m in pay_c["models"] if m["key"] == "qwen38")
    assert m_q38["benchmax_anchor"] == "qwen38-exlr8-k4"


# ---------------------------------------------------------------------------
# P1-1: Macro KL excl. realmark_sessions + realmark_share_pct + NKL
# ---------------------------------------------------------------------------


def test_p1_1_excl_realmark_and_nkl_fields(tmp_path: Path) -> None:
    res = tmp_path / "results"
    _write_hardened_arm(res, "qwen38-unsloth-q4-k-m", family="qwen38", fmt="gguf", provider="unsloth", macro_kl=0.050, realmark_mult=4.0, gpu_vram_gib=15.0, ram_offload_gib=0.0, teacher_entropy=1.0)
    pay = bl.build_leaderboard(res, tmp_path / "out", public=True, skip_cards=True, assets_src=tmp_path / "none")
    s = pay["arms"][0]["full"]

    expected_9 = [v["mean_kl"] for k, v in s["by_domain"].items() if k != "realmark_sessions"]
    expected_excl = sum(expected_9) / len(expected_9)
    assert abs(s["macro_excl_realmark_kl"] - expected_excl) < 1e-5
    assert abs(s["fidelity_excl_realmark_pct"] - 100.0 * math.exp(-expected_excl)) < 0.02
    assert s["macro_excl_realmark_kl"] < s["macro_all_kl"]
    assert s["realmark_share_pct"] > 30.0
    assert abs(s["nkl"] - s["macro_all_kl"]) < 1e-5


# ---------------------------------------------------------------------------
# End-to-End Playwright UI Test: Dual Pareto Dynamic Switching, Quarantine Banner,
# Nulled CVaR Subtext, Full w/ Engram Badge, P1-1 Quality Toggle & Zero Overflow
# ---------------------------------------------------------------------------


def test_ui_playwright_dual_pareto_dynamic_switching_quarantine_and_quality_toggle(tmp_path: Path) -> None:
    sync_api = pytest.importorskip("playwright.sync_api")

    res = tmp_path / "results"
    canon_te = [round(0.95 + 0.02 * (i % 5), 6) for i in range(20)]
    bad_te = list(canon_te)
    bad_te[3] = round(bad_te[3] + 0.0085, 6)

    # Qwen4 family:
    # - hi-ram EXLR8 is VRAM-frontier (12 GiB VRAM) but Total-dominated (48 GiB total vs 27/30 GiB)
    #   and also has nulled legacy CVaR-5% to verify drawer subtext!
    # - unsloth-q3 has very high realmark_sessions KL so Excl. RealMark (9) re-ranks it ahead of q4!
    # - divergent arm is quarantined via teacher-consistency gate to verify .quarantine-banner!
    _write_hardened_arm(
        res, "qwen4-exlr8-k2-hi-ram", family="qwen4", fmt="exlr8", provider="Kindling AI",
        macro_kl=0.080, realmark_mult=1.20, gpu_vram_gib=12.0, ram_offload_gib=36.0,
        teacher_entropies=canon_te, cvar5_kl=None, cvar5_method="row_avg_legacy",
    )
    _write_hardened_arm(
        res, "qwen4-unsloth-q3-k-m", family="qwen4", fmt="gguf", provider="unsloth",
        macro_kl=0.042, realmark_mult=5.50, gpu_vram_gib=15.0, ram_offload_gib=12.0,
        teacher_entropies=canon_te, cvar5_kl=0.31, cvar5_method="global_token_tail_fp64",
    )
    _write_hardened_arm(
        res, "qwen4-unsloth-q4-k-m", family="qwen4", fmt="gguf", provider="unsloth",
        macro_kl=0.048, realmark_mult=0.60, gpu_vram_gib=18.0, ram_offload_gib=12.0,
        teacher_entropies=canon_te, cvar5_kl=0.25, cvar5_method="global_token_tail_fp64",
    )
    _write_hardened_arm(
        res, "qwen4-official-fp8", family="qwen4", fmt="fp8", provider="Qwen",
        macro_kl=0.008, realmark_mult=1.00, gpu_vram_gib=33.0, ram_offload_gib=24.0,
        teacher_entropies=canon_te, cvar5_kl=0.08, cvar5_method="global_token_tail_fp64",
    )
    _write_hardened_arm(
        res, "qwen4-divergent-teacher", family="qwen4", fmt="gguf", provider="unsloth",
        macro_kl=0.050, realmark_mult=1.00, gpu_vram_gib=16.0, ram_offload_gib=12.0,
        teacher_entropies=bad_te, cvar5_kl=0.29, cvar5_method="global_token_tail_fp64",
    )

    # DS41 arm to verify unified Full w/ Engram badge (NOT hardcoded Decoder-only)
    dec_bpw = round(205.0 * GIB8 / float(bl.FAMILY_FOOTPRINT_SPECS["ds41"]["decoder_params"]), 4)
    full_bpw = round(390.0 * GIB8 / float(bl.FAMILY_FOOTPRINT_SPECS["ds41"]["total_params"]), 4)
    _write_hardened_arm(
        res, "ds41-exlr8-k3", family="ds41", fmt="exlr8", provider="Kindling AI",
        macro_kl=0.040, gpu_vram_gib=205.0, ram_offload_gib=185.0, disk_size_gib=205.0,
        footprint_scope="decoder_only",
        footprint_scopes={
            "decoder_only": {"disk_size_gib": 205.0, "effective_bpw": dec_bpw},
            "full_with_engram": {"disk_size_gib": 390.0, "effective_bpw": full_bpw},
        },
        teacher_entropies=canon_te,
    )

    site_dir = tmp_path / "site"
    bl.build_leaderboard(
        results_dir=res,
        out_dir=site_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
        validate_invariants=True,
        quarantine_divergent_teachers=True,
    )

    # Hygiene: no em-dash / en-dash / banned tokens in built site
    html_out = (site_dir / "index.html").read_text(encoding="utf-8")
    rc.assert_clean(html_out, public=True, where="test_site/index.html")
    assert "\u2014" not in html_out and "\u2013" not in html_out and "&mdash;" not in html_out

    # Layout check at mobile 390x844 + desktop 1440x900
    ui_errs = bl.verify_site_ui_layout(site_dir, viewports=((390, 844), (1440, 900)))
    assert ui_errs == [], f"Layout gate failed: {ui_errs}"

    srv = _serve_dir(site_dir)
    port = srv.server_address[1]
    try:
        with sync_api.sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 900})
                page.goto(f"http://127.0.0.1:{port}/index.html#model=qwen4", wait_until="networkidle", timeout=20000)

                # 1. Quarantine banner present & lists divergent arm
                q_banner = page.locator(".quarantine-banner")
                assert q_banner.is_visible()
                q_txt = q_banner.inner_text()
                assert "QUARANTINED (1)" in q_txt
                assert "qwen4-divergent-teacher" in q_txt
                assert "0.008500" in q_txt

                # 2. Switch to Flat List (this test exercises flat-table headers/rows) and verify GPU VRAM mode:
                # On qwen4 VRAM: hi-ram (12 GiB, 0.080), q3 (15 GiB, ~0.060), q4 (18 GiB, ~0.043), fp8 (33 GiB, 0.008) -> all 4 on VRAM frontier!
                # Total hero frontier = 4 (qwen4) + 1 (ds41) = 5.
                page.locator('#layout-group [data-layout="flat"]').click()
                hi_row = page.locator('#table-body tr[data-slug="qwen4-exlr8-k2-hi-ram"]')
                assert hi_row.locator(".frontier-badge").count() == 1
                assert page.locator('[data-ms-frontier]').inner_text().strip() == "4"
                assert "5 quants" in page.locator("#kpi-grid .kpi").first.inner_text()
                assert page.locator("#size-th-label").text_content().strip() == "VRAM / Host RAM"

                # Open drawer on hi-ram arm -> Reliability tab -> check On frontier + nulled legacy CVaR subtext
                hi_row.click()
                page.locator("#dtab-reliability").click()
                rel_txt = page.locator("#d-body").inner_text()
                assert "On frontier" in rel_txt
                assert "excluded (legacy row-avg, awaiting global re-emit)" in rel_txt
                assert page.locator('#d-sub .frontier-badge').count() == 1

                # Check Appendix tab shows GPU BPW (excl. host table) / Total / Routed + nulled CVaR
                page.locator("#dtab-appendix").click()
                app_txt = page.locator("#d-body").inner_text()
                assert "GPU BPW (EXCL. HOST TABLE) / TOTAL / ROUTED" in app_txt.upper()
                assert "excluded (legacy row-avg, awaiting global re-emit)" in app_txt

                # Check Domains tab shows quality strip with Macro KL (10), Excl. RealMark (9), NKL
                page.locator("#dtab-domains").click()
                strip_txt = page.locator(".quality-strip").inner_text()
                assert "Macro KL (10):" in strip_txt
                assert "Excl. RealMark (9):" in strip_txt
                assert "NKL:" in strip_txt

                # Keep drawer on Reliability tab and switch size mode to Total via JS-accessible click
                page.locator("#dtab-reliability").click()
                page.locator("#drawer-close").click()

                # 3. Open Advanced Filters drawer and switch to Total (VRAM + RAM): hi-ram arm MUST lose Frontier badge, counts decrement!
                page.locator("#mobile-filters-btn").click()
                page.locator('#size-group [data-size="total"]').click()
                assert hi_row.locator(".frontier-badge").count() == 0
                assert page.locator('[data-ms-frontier]').inner_text().strip() == "3"
                assert "4 quants" in page.locator("#kpi-grid .kpi").first.inner_text()
                assert page.locator("#size-th-label").text_content().strip() == "Total / Host RAM"

                # Re-open drawer on hi-ram arm -> Reliability tab MUST now say "Not on frontier" & Total scope
                hi_row.click()
                page.locator("#dtab-reliability").click()
                rel_total_txt = page.locator("#d-body").inner_text()
                assert "Not on frontier" in rel_total_txt
                assert "TOTAL FOOTPRINT (TOTAL GIB / TOTAL BPW)" in rel_total_txt.upper()
                assert page.locator('#d-sub .frontier-badge').count() == 0
                page.locator("#drawer-close").click()

                # 4. Switch Pareto X-axis pills: Total BPW -> GPU BPW (syncs sizeMode back to vram!)
                page.locator('[data-xmetric="total_bpw"]').click()
                assert "Total BPW (incl. host table)" in (page.locator("#pareto-svg").text_content() or "")
                assert hi_row.locator(".frontier-badge").count() == 0

                page.locator('[data-xmetric="bpw"]').click()
                assert "GPU BPW (excl. host table)" in (page.locator("#pareto-svg").text_content() or "")
                assert hi_row.locator(".frontier-badge").count() == 1
                assert page.locator('[data-ms-frontier]').inner_text().strip() == "4"

                # 5. P1-1 / M4 Quality mode toggle: Macro KL (10) -> Excl. RealMark (9) -> NKL
                #    Verify BOTH table ordering AND dynamic Frontier badges/counts match the active chart hull!
                slugs_macro = page.eval_on_selector_all("#table-body tr[data-slug]", "els => els.map(e => e.dataset.slug)")
                # In Macro KL (10): q4 (~0.044) beats q3 (~0.059 because q3 had realmark_mult=5.5)
                assert slugs_macro.index("qwen4-unsloth-q4-k-m") < slugs_macro.index("qwen4-unsloth-q3-k-m")
                # In Macro KL (10) VRAM: q4 (18 GiB, ~0.044) is on the frontier (q3 is 15 GiB, ~0.059)
                q4_row = page.locator('#table-body tr[data-slug="qwen4-unsloth-q4-k-m"]')
                q3_row = page.locator('#table-body tr[data-slug="qwen4-unsloth-q3-k-m"]')
                assert q4_row.locator(".frontier-badge").count() == 1
                assert q3_row.locator(".frontier-badge").count() == 1

                page.locator('#quality-group [data-qmode="excl_rm"]').click()
                assert page.locator("#kl-th-label").text_content().strip() == "Excl. RealMark (9)"
                slugs_excl = page.eval_on_selector_all("#table-body tr[data-slug]", "els => els.map(e => e.dataset.slug)")
                # Excluding RealMark: q3 (15 GiB, base 0.042) beats AND STRICTLY DOMINATES q4 (18 GiB, base 0.048)!
                assert slugs_excl.index("qwen4-unsloth-q3-k-m") < slugs_excl.index("qwen4-unsloth-q4-k-m")
                # M4: q4 MUST drop off the Frontier dynamically (count drops 4 -> 3) and match chart hull!
                assert q3_row.locator(".frontier-badge").count() == 1
                assert q4_row.locator(".frontier-badge").count() == 0
                assert page.locator('[data-ms-frontier]').inner_text().strip() == "3"
                assert "4 quants" in page.locator("#kpi-grid .kpi").first.inner_text()

                page.locator('#quality-group [data-qmode="nkl"]').click()
                assert page.locator("#kl-th-label").text_content().strip() == "NKL / KL"
                assert "Entropy-Norm." in (page.locator("#pareto-svg").text_content() or "")
                # All Qwen4 synthetic arms share teacher_entropy=0.95 -> NKL frontier matches Macro (4)
                assert q4_row.locator(".frontier-badge").count() == 1
                assert page.locator('[data-ms-frontier]').inner_text().strip() == "4"

                # 6. Switch to DS41 model -> verify Full w/ Engram badge (NOT Decoder-only)
                page.locator('#model-picker [data-model="ds41"]').click()
                ds_badge = page.locator('#table-body tr[data-slug="ds41-exlr8-k3"] .scope-badge').inner_text().strip()
                assert ds_badge == "Full w/ Engram", f"Expected 'Full w/ Engram', got {ds_badge!r}"

                page.close()

                # 7. Mobile 375x667 touch viewport overflow check with quarantine banner + all new controls
                ctx = browser.new_context(viewport={"width": 375, "height": 667}, is_mobile=True, has_touch=True)
                mpage = ctx.new_page()
                mpage.goto(f"http://127.0.0.1:{port}/index.html#model=qwen4", wait_until="networkidle", timeout=20000)
                dims = mpage.evaluate("() => ({sw: document.documentElement.scrollWidth, iw: window.innerWidth})")
                assert dims["sw"] <= dims["iw"], f"Mobile 375px overflow with new controls: {dims}"
                ctx.close()
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_m2_all_checked_in_active_verified_seal_commands_pass_dry_run(tmp_path: Path) -> None:
    """M2 regression: 100% of active verified seal_receipt_cmd strings in site/data/leaderboard.json execute & validate."""
    import shlex
    from quant.kl_eval import community_eval as ce
    from quant.kl_eval import validate_submission as vs

    lb = json.loads((_REPO_ROOT / "site" / "data" / "leaderboard.json").read_text(encoding="utf-8"))
    verified = [a for a in lb["arms"] if a.get("trust_tier") == "verified"]
    assert len(verified) > 100
    failures: list[str] = []
    for idx, arm in enumerate(verified):
        cmd = arm.get("seal_receipt_cmd") or ""
        if not cmd:
            failures.append(f"{arm['slug']}: missing seal_receipt_cmd")
            continue
        toks = shlex.split(cmd)
        assert toks[:2] == ["quantmark", "eval"], f"Unexpected prefix for {arm['slug']}: {toks[:2]}"
        argv = toks[2:]
        out_i = argv.index("--out")
        out_p = tmp_path / f"seal_{idx}_{arm['slug']}.json"
        argv[out_i + 1] = str(out_p)
        try:
            rc_code = ce.main(argv)
            if rc_code != 0 or not out_p.is_file():
                failures.append(f"{arm['slug']}: rc={rc_code}")
                continue
            sub = json.loads(out_p.read_text(encoding="utf-8"))
            errs = vs.validate_submission_dict(sub, where=arm["slug"], check_hf=False)
            if errs:
                failures.append(f"{arm['slug']}: {errs}")
        except BaseException as exc:
            failures.append(f"{arm['slug']}: EXC {exc}")
    assert failures == [], f"{len(failures)}/{len(verified)} seal commands failed:\n" + "\n".join(failures[:20])
