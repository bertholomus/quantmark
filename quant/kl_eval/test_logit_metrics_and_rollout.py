"""Comprehensive Track 1 v1.0 unit tests: logit_metrics, micro_rollout, procedural v1.0, build_corpus v1.0, private_vault v1.0."""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
import torch

from quant.kl_eval import build_corpus, logit_metrics, micro_rollout, private_vault, procedural


def test_score_logit_chunk_nan_guard_and_exact_zero() -> None:
    """Masked vocab entries (-inf) must never trigger 0 * (-inf) = NaN, and P == Q gives exact 0 KL."""
    ol = torch.tensor([[2.5, 0.3, -1.2, float("-inf")], [0.0, 0.0, float("-inf"), float("-inf")]], dtype=torch.float32)
    ql = ol.clone()
    out = logit_metrics.score_logit_chunk(ol, ql)
    assert torch.isfinite(out["kl"]).all()
    assert float(out["kl"].max().item()) < 1e-12
    assert torch.isfinite(out["rkl"]).all()
    assert bool(out["top1_match"].all().item())
    assert float(out["flip_regret"].max().item()) == 0.0
    assert logit_metrics.CONF_BUCKET_NAMES == ("locked", "constrained", "branch")


def test_solve_optimal_beta_recovers_pure_temperature_scaling() -> None:
    """When Q logits are scaled by alpha (q = alpha * o), beta* should recover 1/alpha and kl_irrev ~= 0."""
    torch.manual_seed(42)
    ol = torch.randn((128, 64), dtype=torch.float32) * 1.5
    alpha = 0.70  # student is under-confident -> optimal beta* ~= 1/0.70 ~= 1.4286
    ql = ol * alpha
    m = logit_metrics.score_logit_chunk(ol, ql)
    sol = logit_metrics.solve_optimal_beta(
        float(m["teacher_entropy"].mean().item()),
        float(m["ep_q"].mean().item()),
        m["lse_grid"].mean(dim=0).numpy(),
    )
    assert sol["kl_raw"] > 0.05
    assert abs(sol["beta_star"] - (1.0 / alpha)) < 0.05
    assert sol["kl_irrev"] < 1e-3
    assert sol["kl_scale"] > 0.95 * sol["kl_raw"]
    assert sol["fixable_frac"] > 0.95


def test_compute_beta_ctx_ratio_and_doubling_slope() -> None:
    base_4k = np.array([0.05] * 8, dtype=np.float64)
    # Candidate degrades smoothly with log2(pos)
    mids = np.array([(i + 0.5) * 4096.0 for i in range(8)], dtype=np.float64)
    true_slope = 0.25
    cand_4k = base_4k * np.exp(true_slope * np.log2(mids / 2048.0))
    res = logit_metrics.compute_beta_ctx(
        cand_early_kl=0.05,
        cand_late_kl=0.10,
        base_early_kl=0.05,
        base_late_kl=0.05,
        cand_4k_means=cand_4k,
        base_4k_means=base_4k,
    )
    assert math.isclose(res["beta_ctx_ratio"], 1.0, rel_tol=1e-6)
    assert math.isclose(res["beta_ctx_doubling"], true_slope, abs_tol=1e-5)


def test_compute_control_token_kl_slices_all_classes() -> None:
    kl_2d = np.array([[0.1, 0.5, 1.5, 2.5]], dtype=np.float64)
    ids_2d = np.array([[0, 1, 2, 3, 4]], dtype=np.int64)
    sm = np.array([[True, True, True, True]], dtype=np.bool_)
    # target IDs [1,2,3,4] -> classes [0,1,2,3]
    lut = np.array([0, 0, 1, 2, 3], dtype=np.uint8)
    res = logit_metrics.compute_control_token_kl(kl_2d, ids_2d, sm, lut)
    assert set(res.keys()) == set(logit_metrics.TOKEN_CLASS_NAMES)
    assert math.isclose(res["lexical_other"]["kl"], 0.1)
    assert math.isclose(res["control_protocol"]["kl"], 0.5)
    assert math.isclose(res["digits"]["kl"], 1.5)
    assert math.isclose(res["struct_syntax"]["kl"], 2.5)
    assert res["struct_syntax"]["cliff_2nat"] == 1.0


def test_score_activations_and_aux_npz_roundtrip() -> None:
    torch.manual_seed(7)
    n_rows, seq, hidden, vocab = 6, 17, 16, 32
    sm = torch.ones((n_rows, seq - 1), dtype=torch.bool)
    sm[:, :2] = False  # leave 2 unscored prefix tokens per row
    n_act = int(sm.sum().item())

    t_act = torch.randn((n_act, hidden), dtype=torch.float32)
    c_act = t_act + 0.1 * torch.randn_like(t_act)
    head = torch.randn((vocab, hidden), dtype=torch.float32)

    inputs = {"full_standard": {"ids": torch.zeros((n_rows, seq), dtype=torch.long), "sm": sm,
                                  "teacher_positions": np.flatnonzero(sm),
                                  "candidate_positions": np.flatnonzero(sm)}}
    kl_arrs, aux_arrs, top1_rates, summary = logit_metrics.score_activations_against_teacher(
        {"full_standard": t_act},
        {"full_standard": c_act},
        inputs,
        head,
        head,
        torch.device("cpu"),
        logit_chunk=16,
        n_fast_rows=2,
    )
    assert kl_arrs["full_standard"].shape == (n_rows, seq - 1)
    assert float(kl_arrs["full_standard"][:, :2].sum()) == 0.0
    assert "fast_core" in top1_rates and "full_extension" in top1_rates
    assert summary["full_standard"]["kl_mode"] == logit_metrics.KL_MODE_EXACT

    aux = aux_arrs["full_standard"]
    for req_key in (
        "row_top1_match",
        "row_flip_regret",
        "row_hard_flip_05",
        "row_reverse_kl",
        "row_entropy_delta",
        "row_teacher_entropy",
        "row_ep_q",
        "row_lse_grid",
    ):
        assert req_key in aux, f"Missing V1_SCHEMA_CONTRACT aux key: {req_key}"

    with tempfile.TemporaryDirectory() as td:
        p = logit_metrics.save_aux_metrics(Path(td) / "full_standard_aux.npz", aux)
        loaded = logit_metrics.load_aux_metrics(p)
        assert np.allclose(loaded["row_lse_grid"], aux["row_lse_grid"])
        assert np.allclose(loaded["row_hard_flip_05"], aux["row_hard_flip_05"])


def test_micro_rollout_regret_lint_and_evaluate() -> None:
    lp_max = np.zeros((2, 32), dtype=np.float64)
    lp_y = np.zeros((2, 32), dtype=np.float64)
    # Row 0: matches teacher for first 10 tokens, then diverges strongly late
    lp_y[0, 10:16] = -0.2
    lp_y[0, 16:] = -1.0
    # Row 1: exact greedy match throughout
    stats = micro_rollout.compute_on_policy_regret(lp_y, lp_max)
    assert stats["row_survival_depth"] == [10.0, 32.0]
    assert stats["greedy_survival_depth"] == 21.0
    assert stats["late_regret_17_32"] > stats["early_regret_1_8"]
    assert stats["compounding_ratio"] > 1.0

    # Structural linter checks
    assert micro_rollout.lint_rollout_text(
        "<tool_call>{\"name\": \"lookup_order\", \"arguments\": {\"id\": 1}}</tool_call>",
        list(range(20)),
        category="agentic_tools",
        legal_tool_names=("lookup_order",),
    )["passed"]
    assert not micro_rollout.lint_rollout_text(
        "<tool_call>{\"name\": \"lookup_order\"}</tool_call>",
        list(range(20)),
        category="agentic_tools",
        expect_abstention=True,
    )["passed"]
    assert micro_rollout.lint_rollout_text(
        "I need the order ID before I can look that up.",
        list(range(20)),
        category="agentic_tools",
        expect_abstention=True,
    )["passed"]
    assert not micro_rollout.lint_rollout_text(
        "SELECT 1; " * 20,
        [5, 6, 7, 8] * 8,
        category="structured_json_sql",
    )["passed"]

    # End-to-end prompt build & evaluate from procedural records
    slices = procedural.generate_procedural_suite(101, cases_per_category=4, long_32k_cases=0, paired_twins=True)
    prompts = micro_rollout.build_micro_rollout_prompts(slices["fast_core"], n_prompts=16)
    assert len(prompts) == 16
    assert any(p.fork_kind == "post_think" for p in prompts)
    assert any(p.fork_kind == "cold_start" for p in prompts)

    def _gen(ps, max_new):
        out = []
        for p in ps:
            if p.category == "agentic_tools":
                txt = "Cannot proceed without required parameters." if p.expect_abstention else f"<tool_call>{{\"name\": \"{p.legal_tool_names[0] if p.legal_tool_names else 'fn'}\"}}</tool_call>"
            elif p.category == "code_diff":
                txt = "@@ -1,2 +1,2 @@\n-old\n+new"
            elif p.category == "structured_json_sql":
                txt = "SELECT id FROM t;"
            else:
                txt = "Therefore the final answer is 42."
            out.append((list(range(max_new)), txt))
        return out

    def _prefill(ps, gen_ids):
        n = len(ps)
        t = len(gen_ids[0])
        return np.full((n, t), -0.05), np.zeros((n, t)), np.ones((n, t), dtype=np.bool_)

    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "micro_rollout.json"
        res = micro_rollout.evaluate_micro_rollouts(prompts, _gen, _prefill, max_new_tokens=16, out_path=out_json)
        assert out_json.is_file()
        assert res["n_prompts"] == 16
        assert res["struct_pass_rate"] == 1.0
        assert math.isclose(res["mean_on_policy_regret"], 0.05, abs_tol=1e-9)


def test_procedural_v1_twins_xray_native_tools_and_export() -> None:
    slices = procedural.generate_procedural_suite(
        20261216, cases_per_category=10, long_32k_cases=2, long_target_chars=36_000, paired_twins=True
    )
    fast_recs = slices["fast_core"]
    long_recs = slices["long_32k"]

    # Metamorphic Isomorphic Twins (stored in procedural_meta)
    by_pair: dict[str, list[dict]] = {}
    for r in fast_recs:
        pmeta = r.get("procedural_meta") or {}
        assert pmeta.get("twin_pair_id")
        assert pmeta.get("twin_arm") in ("A", "B")
        by_pair.setdefault(pmeta["twin_pair_id"], []).append(r)
    complete_pairs = [v for v in by_pair.values() if len(v) == 2]
    assert len(complete_pairs) >= 15
    for pair in complete_pairs:
        arms = {pair[0]["procedural_meta"]["twin_arm"], pair[1]["procedural_meta"]["twin_arm"]}
        assert arms == {"A", "B"}
        assert pair[0]["sha256"] != pair[1]["sha256"]

    # Native HF tool_calls with dict arguments
    agentic = [r for r in fast_recs if r["procedural_category"] == "agentic_tools"]
    tc_found = False
    for r in agentic:
        for m in r["messages"]:
            if m.get("tool_calls"):
                tc_found = True
                for tc in m["tool_calls"]:
                    assert isinstance(tc["function"]["arguments"], dict)
    assert tc_found

    # Dual-Mode 32K X-Ray (even=state_tracking, odd=code_symbols), 4 probe lags, zero target leak in reasoning_content
    assert len(long_recs) == 2
    assert long_recs[0]["sub_domain"] == "proc_state_tracking_32k"
    assert long_recs[1]["sub_domain"] == "proc_code_symbols_32k"
    for lr in long_recs:
        spans = (lr.get("procedural_meta") or {}).get("probe_spans") or lr.get("probe_spans") or []
        assert {int(s["lag_bucket"]) for s in spans} == {1, 2, 3, 4}
        asst = [m for m in lr["messages"] if m["role"] == "assistant"][-1]
        rc = str(asst.get("reasoning_content") or "")
        for s in spans:
            assert s["target"] not in rc
            assert s["target"] in asst["content"]

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "prompts.jsonl"
        prompts = procedural.export_micro_rollout_prompts(slices, out_p, n_prompts=16)
        lines = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(prompts) == 16 and len(lines) == 16


def test_build_corpus_v1_helpers_stratified_split_and_entropy() -> None:
    assert build_corpus._gzip_ratio("ERROR node01 timeout\n" * 500) < build_corpus.SYSLOG_MIN_GZIP_RATIO
    assert build_corpus._gzip_ratio("".join(f"evt_{i}_hash_{i*2654435761 & 0xFFFFFFFF:08x} " for i in range(400))) >= build_corpus.SYSLOG_MIN_GZIP_RATIO

    big_out = "HEAD_" + ("x" * 5000) + "_TAIL"
    trunc = build_corpus._middle_truncate_tool_output(big_out, max_chars=600)
    assert len(trunc) <= 640
    assert trunc.startswith("HEAD_") and trunc.endswith("_TAIL")
    assert "truncated" in trunc

    # Compact Pythonic call syntax in RealMark (zero template-boilerplate overlap across disjoint lanes)
    # + native dict tool_calls in _normalize_tool_call_dict, Hermes, and APIGen
    rm_msg = build_corpus._clean_realmark_msg({
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}}],
    })
    assert rm_msg is not None and rm_msg["content"] == 'read_file("a.py")'
    norm_tc = build_corpus._normalize_tool_call_dict(
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}},
        "c1",
    )
    assert norm_tc is not None and isinstance(norm_tc["function"]["arguments"], dict)
    assert norm_tc["function"]["arguments"] == {"path": "a.py"}

    api_tcs = build_corpus._parse_apigen_answers('[{"name": "get_weather", "arguments": {"city": "NYC"}}]')
    assert api_tcs is not None and api_tcs[0]["function"]["arguments"] == {"city": "NYC"}

    clean_txt, h_tcs = build_corpus._extract_hermes_tool_calls(
        'Checking now. <tool_call>{"name": "calc", "arguments": {"x": 3}}</tool_call>'
    )
    assert clean_txt == "Checking now."
    assert len(h_tcs) == 1 and h_tcs[0]["function"]["arguments"] == {"x": 3}

    # Stratified round-robin split preserves sub_domain/lang ratio
    items = (
        [{"sub_domain": "sub_a", "lang": "en", "char_len": 100} for _ in range(12)]
        + [{"sub_domain": "sub_b", "lang": "fr", "char_len": 100} for _ in range(12)]
    )
    fast, ext = build_corpus._split_fast_and_full(items, fast_target_chars=800)
    assert sum(x["char_len"] for x in fast) >= 800
    assert sum(1 for x in fast if x["sub_domain"] == "sub_a") == 4
    assert sum(1 for x in fast if x["sub_domain"] == "sub_b") == 4
    assert sum(1 for x in ext if x["sub_domain"] == "sub_a") == 8
    assert sum(1 for x in ext if x["sub_domain"] == "sub_b") == 8


def test_private_vault_v1_inline_secret_and_salted_merkle() -> None:
    assert private_vault.contains_inline_secret("export AWS_KEY=" + "AKIA" + "IOSFODNN7EXAMPLE")
    assert private_vault.contains_inline_secret("token: " + "hf_" + "abcdefghijklmnopqrstuvwxyz1234")
    assert private_vault.contains_inline_secret("-----BEGIN RSA " + "PRIVATE KEY-----\nabc")
    assert not private_vault.contains_inline_secret("Normal technical documentation with no secrets.")

    shas = ["a" * 64, "b" * 64, "c" * 64]
    c1 = private_vault.compute_salted_merkle_commitment(shas, salt_hex="11" * 32)
    c2 = private_vault.compute_salted_merkle_commitment(list(reversed(shas)), salt_hex="11" * 32)
    c3 = private_vault.compute_salted_merkle_commitment(shas, salt_hex="22" * 32)
    assert c1["merkle_root"] == c2["merkle_root"]
    assert c1["commitment_sha256"] == c2["commitment_sha256"]
    assert c1["merkle_root"] != c3["merkle_root"]
    assert c1["leaf_count"] == 3
    assert "salt" not in c1  # raw salt is never returned in commitment payload


@pytest.mark.parametrize("bad", [[float("nan"), 0], [float("inf"), 0], [-float("inf")]*2])
def test_invalid_logit_support_on_either_side(bad):
    good, invalid = torch.zeros(1, 2), torch.tensor([bad])
    for p, q in ((good, invalid), (invalid, good)):
        with pytest.raises(ValueError, match="support"):
            logit_metrics.score_logit_chunk(p, q)


def test_double_precision_and_pre_exp_support():
    p = torch.zeros(1, 2)
    q = torch.tensor([[0., 0.0005]])
    assert logit_metrics.score_logit_chunk(p, q)["kl"].item() == pytest.approx(3.125e-8, rel=1e-6)
    for tail in (-110., -1000.):
        with pytest.raises(ValueError, match="support"):
            logit_metrics.score_logit_chunk(torch.tensor([[0., tail]]), torch.tensor([[0., -torch.inf]]))


def test_temperature_refinement_and_grid_bounds():
    q = torch.zeros((1, 131072), dtype=torch.float64)
    q[0, 0] = math.log(q.size(1)) / 1.05
    m = logit_metrics.score_logit_chunk(q * 1.05, q)
    args = (m["teacher_entropy"].item(), m["ep_q"].item(), m["lse_grid"][0].numpy())
    exact = logit_metrics.solve_optimal_beta(*args, student_logits=q)
    assert exact["kl_irrev"] < 1e-5 and abs(exact["beta_star"] - 1.05) < 1e-5
    grid = logit_metrics.solve_optimal_beta(*args)
    assert grid["beta_method"] == "spline_estimate"
    assert grid["kl_irrev_bounds"][0] == 0 <= grid["kl_irrev_bounds"][1] <= grid["kl_raw"]
    assert grid["kl_irrev_error_bound"] >= abs(grid["kl_irrev"] - exact["kl_irrev"])


def test_activation_position_provenance_missing_swapped_and_json():
    act = {"a": 10 * torch.eye(2)}
    entry = {"score_mask": np.array([[True, False, True]])}
    inputs = {"a": entry}
    def score():
        return logit_metrics.score_activations_against_teacher(act, act, inputs, torch.eye(2), torch.eye(2), "cpu")
    with pytest.raises(ValueError, match="positions"):
        score()
    entry.update(teacher_positions=[0, 2], candidate_positions=[2, 0])
    with pytest.raises(ValueError, match="positions"):
        score()
    entry["candidate_positions"] = [0, 2]
    stats = score()[-1]["a"]
    json.dumps(stats, allow_nan=False)
    assert stats["clean_run_1nat"] is None and stats["clean_run_1nat_zero_events"]
    inputs["long"] = entry
    with pytest.raises(ValueError, match="long"):
        score()


def test_activation_cvar_excludes_traps_and_requires_requested_inputs():
    sm = np.ones((3, 20), bool)
    pos = np.flatnonzero(sm)
    p = torch.tile(torch.tensor([[1000., 0.]]), (60, 1))
    q = p.clone()
    q[:2] = torch.tensor([0., 100.])
    q[40:] = torch.tensor([0., 500.])
    entry = dict(sm=sm, teacher_positions=pos, candidate_positions=pos, tier_ids=[0, 1, 2])
    _, _, _, metrics = logit_metrics.score_activations_against_teacher(
        {"a": p}, {"a": q}, {"a": entry}, torch.eye(2), torch.eye(2), "cpu")
    assert metrics["a"]["cvar5_kl"] == pytest.approx(100.)
    with pytest.raises(ValueError):
        logit_metrics.score_activations_against_teacher({}, {}, {}, torch.eye(2), torch.eye(2), "cpu")


def test_cliff_boundary_equality():
    kl = np.array([[1., 2., 0., 0.]])
    out = logit_metrics.compute_control_token_kl(kl, np.zeros((1, 5)), kl >= 0, np.zeros(1))
    assert out["lexical_other"]["cliff_1nat"] == .5
    assert out["lexical_other"]["cliff_2nat"] == .25
    json.dumps(out, allow_nan=False)


def test_rollout_requires_matching_steps_and_late_window():
    stats = micro_rollout.compute_on_policy_regret(-np.ones((1, 8)), np.zeros((1, 8)))
    assert stats["late_regret_17_32"] is None and stats["compounding_ratio"] is None
    for shape in ((2, 32), (1, 32), (1, 1)):
        with pytest.raises(ValueError, match="rollout"):
            micro_rollout.evaluate_micro_rollouts(
                [None], lambda *_: [([1, 2], "")], lambda *_: (np.zeros(shape), np.zeros(shape), None))
