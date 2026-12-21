#!/usr/bin/env python3
"""CPU-only unit, adversarial, and end-to-end tests for QuantMark Distributed Eval Mode v1.

Runs cleanly under both `pytest` and `python3 -m unittest`.
"""
from __future__ import annotations

import concurrent.futures
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.kl_eval.distributed_eval import (
    DistributedEvalStore,
    _compare_quorum_pair,
    _make_synthetic_gold_and_candidate,
    _sha256_file,
    build_public_binding,
    compute_top1_digest,
    load_and_validate_gold_ref,
    run_demo_e2e,
    score_shard_against_gold,
    select_quorum_unit_ids,
    shard_public_packed_dir,
    write_gold_ref,
)
from quant.kl_eval.compare_kl import _load_kl_input, compare_paired_rows
from quant.kl_eval.pack_corpus import make_pos_buckets, pack_standard_slice
from quant.kl_eval.procedural import generate_procedural_suite
from quant.kl_eval.schema import DOMAINS, DOMAIN_TO_ID, TIER_TO_ID
from quant.kl_eval.test_kl_eval import FakeChatTokenizer


def _write_packed_dir(
    packed_dir: Path,
    slice_name: str,
    arrs: dict[str, np.ndarray],
    model_label: str = "test-tok",
    *,
    tier_id_map: dict[str, int] | None = None,
    domain_id_map: dict[str, int] | None = None,
) -> None:
    packed_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, Any] = {}
    for k, a in arrs.items():
        fname = f"{slice_name}_{k}.npy"
        fp = packed_dir / fname
        np.save(fp, a)
        files_meta[fname] = {
            "sha256": _sha256_file(fp),
            "bytes": fp.stat().st_size,
            "shape": list(a.shape),
            "dtype": str(a.dtype),
        }
    tmap = TIER_TO_ID if tier_id_map is None else tier_id_map
    dmap = DOMAIN_TO_ID if domain_id_map is None else domain_id_map
    inv_t = {int(v): k for k, v in tmap.items()}
    tiers_present = sorted({inv_t[int(t)] for t in np.unique(arrs["tier_ids"]) if int(t) in inv_t})
    manifest = {
        "model_label": model_label,
        "tokenizer_fingerprint_sha256": "d" * 64,
        "tiers": tiers_present,
        "tier_id_map": tmap,
        "domain_id_map": dmap,
        "files": {slice_name: files_meta},
    }
    (packed_dir / "pack_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _make_mixed_public_and_private_packed(
    packed_dir: Path,
    *,
    n_public: int = 20,
    n_private: int = 20,
    seq_len: int = 128,
    seed: int = 77,
    public_only_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    total = n_public + n_private
    ids = rng.integers(10, 5000, size=(total, seq_len), dtype=np.int32)
    vm = np.ones((total, seq_len - 1), dtype=np.bool_)
    sm = np.zeros((total, seq_len - 1), dtype=np.bool_)
    sm[:, 16 : seq_len - 8] = True
    dom = np.asarray([DOMAIN_TO_ID[DOMAINS[i % len(DOMAINS)]] for i in range(total)], dtype=np.int16)
    tiers = np.asarray(
        [TIER_TO_ID["public"]] * n_public + [TIER_TO_ID["private_vault"]] * n_private,
        dtype=np.int8,
    )
    pb = make_pos_buckets(total, seq_len)
    arrs = {
        "ids": ids,
        "valid_mask": vm,
        "score_mask": sm,
        "domain_ids": dom,
        "tier_ids": tiers,
        "pos_buckets": pb,
    }
    _write_packed_dir(packed_dir, "fast_core", arrs)
    if public_only_dir is not None and n_public > 0:
        pub_arrs = {k: v[:n_public].copy() for k, v in arrs.items()}
        _write_packed_dir(public_only_dir, "fast_core", pub_arrs)
    return arrs


def _tie_top2_for_flip(
    tk: np.ndarray,
    qlp: np.ndarray,
    indices: list[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a mathematically valid top-2 tie at `indices` so either col 0 or col 1 is a valid candidate argmax."""
    qlp_tied = np.asarray(qlp, dtype=np.float64).copy()
    ct1_alt = tk[np.arange(len(tk)), np.argmax(qlp_tied, axis=1)].astype(np.int32)
    for idx in indices:
        i = int(idx)
        c0 = int(np.argmax(qlp_tied[i]))
        c1 = 1 if c0 == 0 else 0
        # Equalize probability mass between top-2 columns while keeping total probability mass identical.
        p_mid = 0.5 * (float(np.exp(qlp_tied[i, c0])) + float(np.exp(qlp_tied[i, c1])))
        lp_mid = float(np.log(p_mid))
        qlp_tied[i, c0] = lp_mid
        qlp_tied[i, c1] = lp_mid
        ct1_alt[i] = int(tk[i, c1])
    return qlp_tied, ct1_alt


def _make_mixed_and_public(
    base_dir: Path,
    tag: str,
    *,
    n_public: int = 20,
    n_private: int = 20,
    seq_len: int = 128,
    seed: int = 77,
) -> tuple[Path, Path]:
    mixed_dir = base_dir / f"packed_{tag}_mixed"
    pub_dir = base_dir / f"packed_{tag}_public"
    _make_mixed_public_and_private_packed(
        mixed_dir,
        n_public=n_public,
        n_private=n_private,
        seq_len=seq_len,
        seed=seed,
        public_only_dir=pub_dir,
    )
    return mixed_dir, pub_dir


class TestPrivateVaultAirgap(unittest.TestCase):
    def test_sharding_strictly_excludes_private_vault_and_rejects_private_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mixed_dir, pub_dir = _make_mixed_and_public(td_p, "airgap", n_public=20, n_private=20)

            store_dir = td_p / "store"
            man = shard_public_packed_dir(
                mixed_dir, "fast_core", "run-airgap-01", store_dir,
                shard_rows=5, quorum_rate=0.15, public_pack_dir=pub_dir,
            )
            self.assertTrue(man["private_vault_strictly_excluded"])
            self.assertEqual(man["public_rows"], 20)
            self.assertEqual(man["private_vault_excluded_rows"], 20)
            self.assertEqual(man["total_units"], 4)
            self.assertGreaterEqual(man["quorum_units"], 1)

            # Verify every single emitted shard .npz has tier_ids strictly == 0 (public) and indices < 20.
            all_rows: list[int] = []
            for u in man["units"]:
                self.assertEqual(u["tier"], "public")
                with np.load(store_dir / u["input_key"], allow_pickle=False) as z:
                    self.assertTrue(bool(np.all(z["tier_ids"] == TIER_TO_ID["public"])))
                    self.assertTrue(bool(np.all(z["row_indices"] < 20)))
                    all_rows.extend(z["row_indices"].tolist())
            self.assertEqual(sorted(all_rows), list(range(20)))

            # Private-vault-only packed dir MUST fail closed with zero shards written.
            priv_only_dir = td_p / "packed_priv_only"
            _make_mixed_public_and_private_packed(priv_only_dir, n_public=0, n_private=10)
            with self.assertRaises(ValueError) as ctx:
                shard_public_packed_dir(priv_only_dir, "fast_core", "run-priv-fail", td_p / "store_fail")
            self.assertIn("private_vault", str(ctx.exception))

            # Tampered pack_manifest.json missing file hash MUST fail closed.
            bad_man_dir, bad_pub_dir = _make_mixed_and_public(td_p, "bad_man", n_public=10, n_private=10)
            pm_fp = bad_man_dir / "pack_manifest.json"
            pm = json.loads(pm_fp.read_text(encoding="utf-8"))
            del pm["files"]["fast_core"]["fast_core_tier_ids.npy"]
            pm_fp.write_text(json.dumps(pm), encoding="utf-8")
            with self.assertRaises(ValueError):
                shard_public_packed_dir(
                    bad_man_dir, "fast_core", "run-bad-man", td_p / "store_bad_man", public_pack_dir=bad_pub_dir
                )

    def test_smuggled_private_vault_rejected_at_db_and_submission_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "smuggle", n_public=10, n_private=10)
            store_dir = td_p / "store"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-smuggle", store_dir,
                shard_rows=5, quorum_rate=0.15, public_pack_dir=pub_dir,
            )

            gold_metas: dict[int, dict[str, Any]] = {}
            cand_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=500 + uid)
                gold_metas[uid] = write_gold_ref(
                    store_dir, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="b" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                cand_cache[uid] = (qlp, ct1)

            # 1. Forged run_manifest with tier='private_vault' MUST fail create_run.
            forged_man = json.loads(json.dumps(man))
            forged_man["tier"] = "private_vault"
            with DistributedEvalStore(td_p / "db1.sqlite", store_dir) as st:
                with self.assertRaises(ValueError):
                    st.create_run(forged_man, gold_metas, trusted_public_pack_dir=pub_dir)

            # 2. Forged submission claiming tier='private_vault' MUST fail Phase-A submit_shard.
            with DistributedEvalStore(td_p / "db2.sqlite", store_dir) as st:
                st.create_run(man, gold_metas, trusted_public_pack_dir=pub_dir)
                lease = st.claim_shard("run-smuggle", 101, "w1", "rtx5090")
                assert lease is not None
                uid = int(lease["unit_id"])
                qlp, ct1 = cand_cache[uid]
                payload = score_shard_against_gold(
                    store_dir, man, lease["unit_meta"],
                    lease_id=lease["lease_id"], candidate_id="cand-1",
                    hardware_class="rtx5090", engine_version="v1",
                    cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                )
                bad_payload = json.loads(json.dumps(payload))
                bad_payload["rows"][0]["tier"] = "private_vault"
                with self.assertRaises(ValueError) as ctx:
                    st.submit_shard(lease["lease_id"], 101, bad_payload)
                self.assertIn("private_vault", str(ctx.exception))


class TestGoldRefValidation(unittest.TestCase):
    def test_gold_ref_rejects_corrupt_logprobs_sorting_top1_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "gold", n_public=5, n_private=5)
            store_dir = td_p / "store"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-gold", store_dir,
                shard_rows=5, quorum_rate=0.15, public_pack_dir=pub_dir,
            )
            u0 = man["units"][0]
            n_sc = int(u0["n_scored_tokens"])
            tk, plp, tail, _, _ = _make_synthetic_gold_and_candidate(n_sc, topk=8, seed=11)

            # Valid gold ref writes and validates cleanly.
            gmeta = write_gold_ref(
                store_dir, u0, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="c" * 40,
                topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
            )
            gold, meta = load_and_validate_gold_ref(store_dir, u0, expected_gold_sha=gmeta["gold_sha256"])
            self.assertEqual(gold["topk_ids"].shape, (n_sc, 8))
            self.assertEqual(meta["gold_top1_sha256"], compute_top1_digest(gold["top1_ids"]))

            # Positive logprob MUST fail.
            bad_plp = plp.copy()
            bad_plp[0, 0] = np.float16(0.5)
            with self.assertRaises(ValueError):
                write_gold_ref(
                    store_dir, u0, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="c" * 40,
                    topk_ids=tk, topk_logprobs=bad_plp, tail_mass=tail,
                )

            # Unsorted logprobs (ascending) MUST fail.
            unsorted_plp = plp[:, ::-1].copy()
            with self.assertRaises(ValueError):
                write_gold_ref(
                    store_dir, u0, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="c" * 40,
                    topk_ids=tk, topk_logprobs=unsorted_plp, tail_mass=tail,
                )

            # Duplicate token IDs at the same position MUST fail.
            dup_tk = tk.copy()
            dup_tk[0, 1] = dup_tk[0, 0]
            with self.assertRaises(ValueError):
                write_gold_ref(
                    store_dir, u0, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="c" * 40,
                    topk_ids=dup_tk, topk_logprobs=plp, tail_mass=tail,
                )

            # Negative token IDs MUST fail.
            neg_tk = tk.copy()
            neg_tk[0, 0] = -1
            with self.assertRaises(ValueError):
                write_gold_ref(
                    store_dir, u0, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="c" * 40,
                    topk_ids=neg_tk, topk_logprobs=plp, tail_mass=tail,
                )

            # Tampered gold_meta top1 mismatch MUST fail on load.
            write_gold_ref(
                store_dir, u0, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="c" * 40,
                topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
            )
            meta_fp = store_dir / "gold_refs/u00000.gold_meta.json"
            m_obj = json.loads(meta_fp.read_text(encoding="utf-8"))
            m_obj["gold_top1_sha256"] = "0" * 64
            meta_fp.write_text(json.dumps(m_obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_validate_gold_ref(store_dir, u0)


class TestQuorumVerificationStrikesAndTieBreaker(unittest.TestCase):
    def test_quorum_rate_bounds_and_determinism(self) -> None:
        with self.assertRaises(ValueError):
            select_quorum_unit_ids(10, "r1", quorum_rate=0.05)
        with self.assertRaises(ValueError):
            select_quorum_unit_ids(10, "r1", quorum_rate=1.5)
        q1 = select_quorum_unit_ids(20, "run-q", quorum_rate=0.15)
        q2 = select_quorum_unit_ids(20, "run-q", quorum_rate=0.15)
        self.assertEqual(q1, q2)
        self.assertEqual(len(q1), 3)  # exact 15% of 20 units

    def test_anti_self_quorum_exact_tolerant_tiebreaker_and_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "quorum", n_public=15, n_private=15)
            store_dir = td_p / "store"
            # quorum_rate=1.0 so all 3 units require quorum=2 for targeted protocol testing.
            man = shard_public_packed_dir(
                packed, "fast_core", "run-quorum", store_dir,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            self.assertEqual(man["total_units"], 3)
            self.assertEqual(man["quorum_units"], 3)

            gold_metas: dict[int, dict[str, Any]] = {}
            gold_tks: dict[int, np.ndarray] = {}
            honest_cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(
                    int(u["n_scored_tokens"]), topk=8, seed=800 + uid, kl_noise=0.10
                )
                gold_metas[uid] = write_gold_ref(
                    store_dir, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="d" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                gold_tks[uid] = tk
                honest_cands[uid] = (qlp, ct1)

            with DistributedEvalStore(td_p / "eval.sqlite", store_dir) as st:
                st.create_run(man, gold_metas, points_per_unit=150, strike_threshold=2, trusted_public_pack_dir=pub_dir)

                # --- Unit 0: Anti-self-quorum + Exact Digest Quorum PASS ---
                l0_a = st.claim_shard("run-quorum", 10, "w10", "rtx5090", request_id="req-u10-1")
                assert l0_a is not None and l0_a["unit_id"] == 0
                # Idempotent retry with same request_id returns exact same lease.
                l0_a_retry = st.claim_shard("run-quorum", 10, "w10", "rtx5090", request_id="req-u10-1")
                assert l0_a_retry is not None
                self.assertEqual(l0_a_retry["lease_id"], l0_a["lease_id"])

                qlp0, ct1_0 = honest_cands[0]
                p0_a = score_shard_against_gold(
                    store_dir, man, l0_a["unit_meta"], lease_id=l0_a["lease_id"],
                    candidate_id="cand-k4", hardware_class="rtx5090", engine_version="v1",
                    cand_topk_logprobs=qlp0, cand_top1_ids=ct1_0,
                )
                st.submit_shard(l0_a["lease_id"], 10, p0_a)
                v0_wait = st.verify_unit("run-quorum", 0)
                self.assertEqual(v0_wait["waiting_for"], 1)

                # Same user 10 claiming again MUST NOT get unit 0 (gets unit 1 instead -> anti-self-quorum!).
                l_next_u10 = st.claim_shard("run-quorum", 10, "w10", "rtx5090")
                assert l_next_u10 is not None
                self.assertEqual(l_next_u10["unit_id"], 1)

                # Distinct user 20 claims unit 0 and submits exact matching digest -> exact_digest PASS!
                l0_b = st.claim_shard("run-quorum", 20, "w20", "rtx5090")
                assert l0_b is not None and l0_b["unit_id"] == 0
                p0_b = score_shard_against_gold(
                    store_dir, man, l0_b["unit_meta"], lease_id=l0_b["lease_id"],
                    candidate_id="cand-k4", hardware_class="rtx5090", engine_version="v1",
                    cand_topk_logprobs=qlp0, cand_top1_ids=ct1_0,
                )
                st.submit_shard(l0_b["lease_id"], 20, p0_b)
                v0 = st.verify_unit("run-quorum", 0)
                self.assertEqual(v0["state"], "done")
                self.assertEqual(v0["agreement_mode"], "exact_digest")

                # --- Unit 1: Cross-Hardware Tolerant Quorum PASS (tiny 1-token argmax tie-flip) ---
                qlp1, ct1_1 = honest_cands[1]
                qlp1_tie, ct1_1_flip = _tie_top2_for_flip(gold_tks[1], qlp1, [0])
                p1_a = score_shard_against_gold(
                    store_dir, man, l_next_u10["unit_meta"], lease_id=l_next_u10["lease_id"],
                    candidate_id="cand-k4", hardware_class="rtx5090", engine_version="v1",
                    cand_topk_logprobs=qlp1_tie, cand_top1_ids=ct1_1,
                )
                st.submit_shard(l_next_u10["lease_id"], 10, p1_a)

                l1_b = st.claim_shard("run-quorum", 20, "w20", "dgx-spark")
                assert l1_b is not None and l1_b["unit_id"] == 1
                p1_b = score_shard_against_gold(
                    store_dir, man, l1_b["unit_meta"], lease_id=l1_b["lease_id"],
                    candidate_id="cand-k4", hardware_class="dgx-spark", engine_version="v1",
                    cand_topk_logprobs=qlp1_tie, cand_top1_ids=ct1_1_flip,
                )
                st.submit_shard(l1_b["lease_id"], 20, p1_b)
                v1 = st.verify_unit("run-quorum", 1)
                self.assertEqual(v1["state"], "done")
                self.assertEqual(v1["agreement_mode"], "tolerant_quorum_pass")

                # --- Unit 2: Malicious worker (user 99) -> 2-way split -> 3rd tie-breaker (user 30) -> strike ---
                l2_honest = st.claim_shard("run-quorum", 10, "w10", "rtx5090")
                l2_bad = st.claim_shard("run-quorum", 99, "w99", "rtx4090")
                assert l2_honest is not None and l2_bad is not None
                self.assertEqual((l2_honest["unit_id"], l2_bad["unit_id"]), (2, 2))

                qlp2, ct1_2 = honest_cands[2]
                p2_h = score_shard_against_gold(
                    store_dir, man, l2_honest["unit_meta"], lease_id=l2_honest["lease_id"],
                    candidate_id="cand-k4", hardware_class="rtx5090", engine_version="v1",
                    cand_topk_logprobs=qlp2, cand_top1_ids=ct1_2,
                )
                # Malicious user 99 runs a completely wrong/degraded model (passes gold spot check because
                # its own top1_match_rate is self-consistent, but disagrees with honest peer on KL & top1!).
                _, _, _, qlp2_bad, ct1_2_bad = _make_synthetic_gold_and_candidate(
                    int(man["units"][2]["n_scored_tokens"]),
                    topk=8,
                    seed=9999,
                    kl_noise=2.5,
                    top1_flip_prob=0.5,
                    topk_ids=gold_tks[2],
                )
                p2_b = score_shard_against_gold(
                    store_dir, man, l2_bad["unit_meta"], lease_id=l2_bad["lease_id"],
                    candidate_id="cand-k4", hardware_class="rtx4090", engine_version="v1",
                    cand_topk_logprobs=qlp2_bad, cand_top1_ids=ct1_2_bad,
                )
                st.submit_shard(l2_honest["lease_id"], 10, p2_h)
                st.submit_shard(l2_bad["lease_id"], 99, p2_b)

                v2_split = st.verify_unit("run-quorum", 2)
                self.assertEqual(v2_split["state"], "split")
                self.assertEqual(v2_split["quorum_required"], 3)

                # User 30 claims tie-breaker on unit 2 and agrees with honest user 10.
                l2_tie = st.claim_shard("run-quorum", 30, "w30", "rtx5090")
                assert l2_tie is not None and l2_tie["unit_id"] == 2
                p2_t = score_shard_against_gold(
                    store_dir, man, l2_tie["unit_meta"], lease_id=l2_tie["lease_id"],
                    candidate_id="cand-k4", hardware_class="rtx5090", engine_version="v1",
                    cand_topk_logprobs=qlp2, cand_top1_ids=ct1_2,
                )
                st.submit_shard(l2_tie["lease_id"], 30, p2_t)
                v2_done = st.verify_unit("run-quorum", 2)
                self.assertEqual(v2_done["state"], "done")
                self.assertEqual(v2_done["agreement_mode"], "exact_digest")
                self.assertEqual(len(v2_done["accepted_leases"]), 2)
                self.assertEqual(v2_done["rejected_leases"], [l2_bad["lease_id"]])
                self.assertEqual(v2_done["strikes_issued"][0]["user_id"], 99)
                self.assertEqual(v2_done["strikes_issued"][0]["strikes"], 1)

                # Aggregate and check leaderboard points & strikes.
                kl_json, lb_json = st.aggregate_run("run-quorum")
                self.assertTrue(lb_json["public_only"])
                self.assertEqual(lb_json["private_vault_excluded_rows"], 15)
                self.assertEqual(len(kl_json["row_kl"]), 15)
                self.assertEqual(lb_json["model_entry"]["quorum_verified_units"], 3)
                by_user = {c["user_id"]: c for c in lb_json["contributor_leaderboard"]}
                self.assertEqual(by_user[10]["contributor_points"], 450)  # 3 accepted units * 150
                self.assertEqual(by_user[20]["contributor_points"], 300)  # 2 accepted units * 150
                self.assertEqual(by_user[30]["contributor_points"], 150)  # 1 tie-breaker accepted * 150
                self.assertEqual(by_user[99]["contributor_points"], 0)
                self.assertEqual(by_user[99]["strikes"], 1)
                self.assertEqual(by_user[99]["rejected_units"], 1)

    def test_solo_gold_spot_check_catches_forgery_and_quarantines_repeat_offender(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "solo", n_public=10, n_private=10)
            store_dir = td_p / "store"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-solo-cheat", store_dir,
                shard_rows=5, quorum_rate=0.15, public_pack_dir=pub_dir,
            )

            gold_metas: dict[int, dict[str, Any]] = {}
            cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=600 + uid)
                gold_metas[uid] = write_gold_ref(
                    store_dir, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="e" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                cands[uid] = (qlp, ct1)

            with DistributedEvalStore(td_p / "solo.sqlite", store_dir) as st:
                st.create_run(man, gold_metas, strike_threshold=1, trusted_public_pack_dir=pub_dir)
                lease = st.claim_shard("run-solo-cheat", 777, "cheater", "rtx5090")
                assert lease is not None
                uid = int(lease["unit_id"])
                qlp, ct1 = cands[uid]
                payload = score_shard_against_gold(
                    store_dir, man, lease["unit_meta"], lease_id=lease["lease_id"],
                    candidate_id="cand-cheat", hardware_class="rtx5090", engine_version="v1",
                    cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                )
                # Fabricate garbage spot_top1_ids while leaving claimed top1_match_rate high.
                payload["digests"]["spot_top1_ids"] = [999999] * len(payload["digests"]["spot_top1_ids"])
                st.submit_shard(lease["lease_id"], 777, payload)
                res = st.verify_unit("run-solo-cheat", uid)
                self.assertEqual(res["strikes_issued"][0]["user_id"], 777)
                self.assertTrue(res["strikes_issued"][0]["quarantined"])

                # Quarantined user MUST be blocked from claiming any further shards.
                with self.assertRaises(PermissionError):
                    st.claim_shard("run-solo-cheat", 777, "cheater", "rtx5090")

    def test_phase_a_rejects_bucket_inconsistency_and_strict_digest_rejects_flip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "strict", n_public=5, n_private=5)
            store_dir = td_p / "store"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-strict", store_dir,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            u0 = man["units"][0]
            tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u0["n_scored_tokens"]), seed=42)
            gmeta = write_gold_ref(
                store_dir, u0, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="f" * 40,
                topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
            )

            with DistributedEvalStore(td_p / "strict.sqlite", store_dir) as st:
                st.create_run(man, {0: gmeta}, strict_digest=True, trusted_public_pack_dir=pub_dir)
                l_a = st.claim_shard("run-strict", 1, "w1", "rtx5090")
                l_b = st.claim_shard("run-strict", 2, "w2", "dgx-spark")
                assert l_a is not None and l_b is not None

                qlp_tie, ct1_flip = _tie_top2_for_flip(tk, qlp, [0])
                p_a = score_shard_against_gold(
                    store_dir, man, u0, lease_id=l_a["lease_id"], candidate_id="c1",
                    hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_tie, cand_top1_ids=ct1,
                )
                # Tamper row_kl without updating pos_bucket_kl -> Phase-A MUST reject.
                bad_p = json.loads(json.dumps(p_a))
                bad_p["rows"][0]["row_kl"] = float(bad_p["rows"][0]["row_kl"]) + 0.25
                with self.assertRaises(ValueError):
                    st.submit_shard(l_a["lease_id"], 1, bad_p)

                # Submit clean A and 1-token-flipped B under strict_digest=True -> MUST split!
                st.submit_shard(l_a["lease_id"], 1, p_a)
                p_b = score_shard_against_gold(
                    store_dir, man, u0, lease_id=l_b["lease_id"], candidate_id="c1",
                    hardware_class="dgx-spark", engine_version="v1", cand_topk_logprobs=qlp_tie, cand_top1_ids=ct1_flip,
                )
                st.submit_shard(l_b["lease_id"], 2, p_b)
                v = st.verify_unit("run-strict", 0)
                self.assertEqual(v["state"], "split")
                self.assertIn("strict_digest_mismatch", v["pair_detail"]["reason"])


class TestEndToEndDistributedEvalEvalAndMultiHardware(unittest.TestCase):
    def test_ephemeral_procedural_end_to_end_compare_kl_pass_and_reject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tok = FakeChatTokenizer()
            slices = generate_procedural_suite(202, cases_per_category=8, long_32k_cases=0)
            arrs, _ = pack_standard_slice(slices["fast_core"], tok, eos_id=2, seq_len=512, rows_per_domain_tier=3)
            packed_dir = td_p / "packed_s202"
            _write_packed_dir(packed_dir, "fast_core", arrs)
            packed_sha = _sha256_file(packed_dir / "pack_manifest.json")

            # Run two DistributedEval evals on the exact same public procedural shards: baseline vs improved candidate,
            # plus a regressed candidate, and gate both directly with compare_kl.py!
            store_base = td_p / "store_template"
            man_base = shard_public_packed_dir(
                packed_dir, "fast_core", "proc-s202-base", store_base,
                shard_rows=5, quorum_rate=0.15, corpus_kind="quantmark_procedural", procedural_seed=202,
                expected_pack_manifest_sha256=packed_sha,
            )

            gold_shared: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for u in man_base["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, _, _ = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), topk=8, seed=2020 + uid)
                gold_shared[uid] = (tk, plp, tail)

            def _run_candidate(run_tag: str, kl_noise: float) -> Path:
                sdir = td_p / f"store_{run_tag}"
                man = shard_public_packed_dir(
                    packed_dir, "fast_core", f"proc-s202-{run_tag}", sdir,
                    shard_rows=5, quorum_rate=0.15, corpus_kind="quantmark_procedural", procedural_seed=202,
                    expected_pack_manifest_sha256=packed_sha,
                )
                gmetas: dict[int, dict[str, Any]] = {}
                ccache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                for u in man["units"]:
                    uid = int(u["unit_id"])
                    tk, plp, tail = gold_shared[uid]
                    gmetas[uid] = write_gold_ref(
                        sdir, u, teacher_dtype="bf16", teacher_model_id="bf16-teacher", teacher_revision="1" * 40,
                        topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                    )
                    rng = np.random.default_rng(7000 + uid)
                    q_logits = plp.astype(np.float64) + rng.normal(0.0, kl_noise, size=plp.shape)
                    q_lse = np.log(np.sum(np.exp(q_logits), axis=1, keepdims=True) + 0.05)
                    q_lp = q_logits - q_lse
                    c_t1 = tk[np.arange(len(tk)), np.argmax(q_lp, axis=1)].astype(np.int32)
                    ccache[uid] = (q_lp, c_t1)

                with DistributedEvalStore(td_p / f"{run_tag}.sqlite", sdir) as st:
                    st.create_run(man, gmetas, trusted_public_pack_dir=packed_dir)
                    while True:
                        moved = False
                        for uid_u, hw in ((1, "rtx5090"), (2, "dgx-spark")):
                            ls = st.claim_shard(man["run_id"], uid_u, f"w-{uid_u}", hw)
                            if ls is None:
                                continue
                            moved = True
                            q_lp, c_t1 = ccache[int(ls["unit_id"])]
                            pay = score_shard_against_gold(
                                sdir, man, ls["unit_meta"], lease_id=ls["lease_id"],
                                candidate_id=run_tag, hardware_class=hw, engine_version="v1",
                                cand_topk_logprobs=q_lp, cand_top1_ids=c_t1,
                            )
                            st.submit_shard(ls["lease_id"], uid_u, pay)
                            st.verify_unit(man["run_id"], int(ls["unit_id"]))
                        if not moved:
                            break
                    kl_j, lb_j = st.aggregate_run(man["run_id"])
                self.assertGreaterEqual(lb_j["model_entry"]["quorum_verified_pct"], 15.0)
                out_fp = td_p / f"{run_tag}_kl.json"
                out_fp.write_text(json.dumps(kl_j, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                return out_fp

            base_fp = _run_candidate("base", kl_noise=0.45)
            good_fp = _run_candidate("good", kl_noise=0.05)
            bad_fp = _run_candidate("bad", kl_noise=1.20)

            b = _load_kl_input(base_fp)
            g = _load_kl_input(good_fp)
            r = _load_kl_input(bad_fp)

            cmp_pass = compare_paired_rows(
                baseline_row_kl=np.asarray(b["row_kl"]),
                candidate_row_kl=np.asarray(g["row_kl"]),
                row_domains=b["row_domains"],
                row_tokens=np.asarray(b["row_tokens"]),
                row_tiers=b["row_tiers"],
                row_slices=b["row_slices"],
                pos_bucket_kl_base={k: np.asarray(v, dtype=np.float64) for k, v in b["pos_bucket_kl"].items()},
                pos_bucket_kl_cand={k: np.asarray(v, dtype=np.float64) for k, v in g["pos_bucket_kl"].items()},
                pos_bucket_tokens={k: np.asarray(v, dtype=np.float64) for k, v in b["pos_bucket_tokens"].items()},
                n_boot=300,
                seed=202,
            )
            self.assertEqual(cmp_pass["verdict"], "PASS")

            cmp_rej = compare_paired_rows(
                baseline_row_kl=np.asarray(b["row_kl"]),
                candidate_row_kl=np.asarray(r["row_kl"]),
                row_domains=b["row_domains"],
                row_tokens=np.asarray(b["row_tokens"]),
                row_tiers=b["row_tiers"],
                row_slices=b["row_slices"],
                pos_bucket_kl_base={k: np.asarray(v, dtype=np.float64) for k, v in b["pos_bucket_kl"].items()},
                pos_bucket_kl_cand={k: np.asarray(v, dtype=np.float64) for k, v in r["pos_bucket_kl"].items()},
                pos_bucket_tokens={k: np.asarray(v, dtype=np.float64) for k, v in b["pos_bucket_tokens"].items()},
                n_boot=300,
                seed=202,
            )
            self.assertEqual(cmp_rej["verdict"], "REJECT")

            # Also verify compare_kl.py CLI runs directly on the aggregated JSON files with 0 errors.
            receipt_fp = td_p / "compare_receipt.json"
            cli_cmp = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/compare_kl.py"),
                    "--baseline",
                    str(base_fp),
                    "--candidate",
                    str(good_fp),
                    "--out",
                    str(receipt_fp),
                    "--bootstrap",
                    "300",
                    "--seed",
                    "202",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(receipt_fp.read_text(encoding="utf-8"))["verdict"], "PASS")

    def test_multi_hardware_pinned_dispatch_and_cli_demo_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "hw", n_public=10, n_private=10)
            sdir = td_p / "store_hw"
            man = shard_public_packed_dir(
                packed, "fast_core", "hw-parity-01", sdir,
                shard_rows=5, quorum_rate=0.15, hardware_classes=["rtx5090", "dgx-spark"],
                public_pack_dir=pub_dir,
            )
            self.assertEqual(man["total_units"], 4)  # 2 base shards x 2 hardware classes

            gmetas: dict[int, dict[str, Any]] = {}
            cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=300 + uid)
                gmetas[uid] = write_gold_ref(
                    sdir, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="2" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                cands[uid] = (qlp, ct1)

            with DistributedEvalStore(td_p / "hw.sqlite", sdir) as st:
                st.create_run(man, gmetas, trusted_public_pack_dir=pub_dir)
                # A metal worker cannot claim rtx5090/dgx-spark pinned units.
                self.assertIsNone(st.claim_shard("hw-parity-01", 99, "mac", "metal"))
                while True:
                    moved = False
                    for uid_u, hw in ((1, "rtx5090"), (2, "rtx5090"), (3, "dgx-spark"), (4, "dgx-spark")):
                        ls = st.claim_shard("hw-parity-01", uid_u, f"w-{uid_u}", hw)
                        if ls is None:
                            continue
                        moved = True
                        self.assertEqual(ls["unit_meta"]["hardware_class"], hw)
                        qlp, ct1 = cands[int(ls["unit_id"])]
                        pay = score_shard_against_gold(
                            sdir, man, ls["unit_meta"], lease_id=ls["lease_id"],
                            candidate_id="cand-hw", hardware_class=hw, engine_version="v1",
                            cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                        )
                        st.submit_shard(ls["lease_id"], uid_u, pay)
                        st.verify_unit("hw-parity-01", int(ls["unit_id"]))
                    if not moved:
                        break
                kl_5090, _ = st.aggregate_run("hw-parity-01", hardware_class="rtx5090")
                kl_spark, _ = st.aggregate_run("hw-parity-01", hardware_class="dgx-spark")
                kl_all, lb_all = st.aggregate_run("hw-parity-01")
                self.assertEqual(kl_5090["row_ids"], kl_spark["row_ids"])
                self.assertEqual(len(kl_all["row_ids"]), 20)
                self.assertEqual(sorted(lb_all["model_entry"]["hardware_classes"]), ["dgx-spark", "rtx5090"])

            # Verify CLI demo-e2e subcommand executes cleanly end-to-end.
            demo_out = td_p / "demo_cli"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/distributed_eval.py"),
                    "demo-e2e",
                    "--seed",
                    "101",
                    "--out",
                    str(demo_out),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["compare_verdict"], "INCONCLUSIVE")
            self.assertGreaterEqual(summary["quorum_units"], 1)
            self.assertTrue((demo_out / "quantmark_public_kl.json").exists())
            self.assertTrue((demo_out / "distributed_leaderboard.json").exists())

            # Verify CLI `bind-public`, `shard` (with --public-pack-dir and --public-binding), and `aggregate`.
            binding_fp = td_p / "public_binding.json"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/distributed_eval.py"),
                    "bind-public",
                    "--public-pack-dir",
                    str(pub_dir),
                    "--slice",
                    "fast_core",
                    "--out",
                    str(binding_fp),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            cli_store = td_p / "cli_store"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/distributed_eval.py"),
                    "shard",
                    "--packed-dir",
                    str(packed),
                    "--public-pack-dir",
                    str(pub_dir),
                    "--public-binding",
                    str(binding_fp),
                    "--slice",
                    "fast_core",
                    "--run-id",
                    "cli-shard-01",
                    "--out",
                    str(cli_store),
                    "--shard-rows",
                    "5",
                    "--quorum-rate",
                    "0.15",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            cli_man = json.loads((cli_store / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(cli_man["public_rows"], 10)
            self.assertEqual(cli_man["private_vault_excluded_rows"], 10)
            self.assertEqual(cli_man["public_binding_source"], "public_pack_dir+public_binding")

            # CLI `shard` on a mixed pack WITHOUT --public-pack-dir / --public-binding MUST fail closed.
            bad_cli = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/distributed_eval.py"),
                    "shard",
                    "--packed-dir",
                    str(packed),
                    "--slice",
                    "fast_core",
                    "--run-id",
                    "cli-shard-unbound",
                    "--out",
                    str(td_p / "cli_store_fail"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_cli.returncode, 0)

            out_kl_cli = td_p / "cli_agg_kl.json"
            out_lb_cli = td_p / "cli_agg_lb.json"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/distributed_eval.py"),
                    "aggregate",
                    "--db",
                    str(td_p / "hw.sqlite"),
                    "--store",
                    str(sdir),
                    "--run-id",
                    "hw-parity-01",
                    "--hardware-class",
                    "rtx5090",
                    "--out-kl",
                    str(out_kl_cli),
                    "--out-leaderboard",
                    str(out_lb_cli),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(len(json.loads(out_kl_cli.read_text(encoding="utf-8"))["row_kl"]), 10)
            self.assertTrue(json.loads(out_lb_cli.read_text(encoding="utf-8"))["public_only"])

    def test_lease_expiry_claim_cap_and_three_way_split_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "edge", n_public=10, n_private=10)
            sdir = td_p / "store_edge"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-edge", sdir,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            gmetas: dict[int, dict[str, Any]] = {}
            gold_tks_edge: dict[int, np.ndarray] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, _, _ = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=900 + uid)
                gmetas[uid] = write_gold_ref(
                    sdir, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="3" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                gold_tks_edge[uid] = tk

            with DistributedEvalStore(td_p / "edge.sqlite", sdir) as st:
                st.create_run(man, gmetas, claim_cap=1, strike_threshold=3, trusted_public_pack_dir=pub_dir)
                t0 = 1_700_000_000_000
                l1 = st.claim_shard("run-edge", 1, "w1", "rtx5090", lease_seconds=60, now_ms=t0)
                assert l1 is not None
                # claim_cap=1 blocks a 2nd concurrent claim by user 1.
                with self.assertRaises(PermissionError):
                    st.claim_shard("run-edge", 1, "w1", "rtx5090", lease_seconds=60, now_ms=t0 + 1000)
                # After expiry, lease 1 expires and submit_shard rejects it; user 1 can claim fresh.
                u0 = man["units"][0]
                _, _, _, qlp_a, ct1_a = _make_synthetic_gold_and_candidate(
                    int(u0["n_scored_tokens"]), seed=1111, kl_noise=0.1, topk_ids=gold_tks_edge[0]
                )
                pay_exp = score_shard_against_gold(
                    sdir, man, u0, lease_id=l1["lease_id"], candidate_id="c1",
                    hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_a, cand_top1_ids=ct1_a,
                )
                with self.assertRaises(ValueError):
                    st.submit_shard(l1["lease_id"], 1, pay_exp, now_ms=t0 + 61_000)

                # 3-way split on unit 0 (3 mutually incompatible submissions -> escalated).
                for idx, (uid_u, noise, flip) in enumerate(((10, 0.05, 0.0), (20, 1.8, 0.4), (30, 3.5, 0.7))):
                    ls = st.claim_shard("run-edge", uid_u, f"w{uid_u}", "rtx5090", now_ms=t0 + 70_000 + idx * 1000)
                    assert ls is not None and ls["unit_id"] == 0
                    _, _, _, qlp_i, ct1_i = _make_synthetic_gold_and_candidate(
                        int(u0["n_scored_tokens"]),
                        seed=2000 + uid_u,
                        kl_noise=noise,
                        top1_flip_prob=flip,
                        topk_ids=gold_tks_edge[0],
                    )
                    pay = score_shard_against_gold(
                        sdir, man, u0, lease_id=ls["lease_id"], candidate_id="c1",
                        hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_i, cand_top1_ids=ct1_i,
                    )
                    st.submit_shard(ls["lease_id"], uid_u, pay, now_ms=t0 + 70_500 + idx * 1000)
                    res = st.verify_unit("run-edge", 0, now_ms=t0 + 70_600 + idx * 1000)
                    if idx == 1:
                        self.assertEqual(res["state"], "split")
                    elif idx == 2:
                        self.assertEqual(res["state"], "escalated")
                        self.assertEqual(len(res["strikes_issued"]), 3)

    def test_zero_quorum_manifest_and_mixed_candidate_ids_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "q0", n_public=10, n_private=10)
            sdir = td_p / "store_q0"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-q0", sdir,
                shard_rows=5, quorum_rate=0.15, public_pack_dir=pub_dir,
            )
            gmetas: dict[int, dict[str, Any]] = {}
            cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=1200 + uid)
                gmetas[uid] = write_gold_ref(
                    sdir, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="4" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                cands[uid] = (qlp, ct1)

            # 1. Hand-edited 0%-quorum manifest MUST be rejected by create_run.
            bad_man = json.loads(json.dumps(man))
            for u in bad_man["units"]:
                u["quorum_required"] = 1
            with DistributedEvalStore(td_p / "q0.sqlite", sdir) as st:
                with self.assertRaises(ValueError):
                    st.create_run(bad_man, gmetas, trusted_public_pack_dir=pub_dir)

            # 2. Pinned candidate_id mismatch MUST be rejected at Phase-A submit_shard.
            with DistributedEvalStore(td_p / "pin.sqlite", sdir) as st:
                st.create_run(man, gmetas, candidate_id="model-alpha", trusted_public_pack_dir=pub_dir)
                ls = st.claim_shard("run-q0", 1, "w1", "rtx5090")
                assert ls is not None
                qlp, ct1 = cands[int(ls["unit_id"])]
                wrong_pay = score_shard_against_gold(
                    sdir, man, ls["unit_meta"], lease_id=ls["lease_id"], candidate_id="model-beta",
                    hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                )
                with self.assertRaises(ValueError):
                    st.submit_shard(ls["lease_id"], 1, wrong_pay)

            # 3. Unpinned run mixing two different candidate_ids across units MUST fail aggregate_run.
            with DistributedEvalStore(td_p / "mix.sqlite", sdir) as st:
                st.create_run(man, gmetas, trusted_public_pack_dir=pub_dir)
                while True:
                    moved = False
                    for uid_u in (1, 2):
                        ls = st.claim_shard("run-q0", uid_u, f"w{uid_u}", "rtx5090")
                        if ls is None:
                            continue
                        moved = True
                        u_idx = int(ls["unit_id"])
                        qlp, ct1 = cands[u_idx]
                        cid = "cand-A" if u_idx == 0 else "cand-B"
                        pay = score_shard_against_gold(
                            sdir, man, ls["unit_meta"], lease_id=ls["lease_id"], candidate_id=cid,
                            hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                        )
                        st.submit_shard(ls["lease_id"], uid_u, pay)
                        st.verify_unit("run-q0", u_idx)
                    if not moved:
                        break
                with self.assertRaises(ValueError):
                    st.aggregate_run("run-q0")


class TestHardeningRegressions(unittest.TestCase):
    def test_blocker1_canonical_tier_map_independent_public_binding_npz_dispatch_and_gold_tier_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Contradictory/reversed tier_id_map MUST be rejected outright (canonical public=0, private_vault=1 only).
            swapped_dir = td_p / "packed_swapped"
            rng = np.random.default_rng(123)
            total, seq_len = 10, 64
            ids = rng.integers(10, 2000, size=(total, seq_len), dtype=np.int32)
            vm = np.ones((total, seq_len - 1), dtype=np.bool_)
            sm = np.zeros((total, seq_len - 1), dtype=np.bool_)
            sm[:, 8 : seq_len - 4] = True
            dom = np.asarray([DOMAIN_TO_ID[DOMAINS[i % len(DOMAINS)]] for i in range(total)], dtype=np.int16)
            tiers = np.asarray([0] * 5 + [1] * 5, dtype=np.int8)
            pb = make_pos_buckets(total, seq_len)
            _write_packed_dir(
                swapped_dir,
                "fast_core",
                {"ids": ids, "valid_mask": vm, "score_mask": sm, "domain_ids": dom, "tier_ids": tiers, "pos_buckets": pb},
                tier_id_map={"private_vault": 0, "public": 1},
            )
            with self.assertRaises(ValueError) as ctx_sw:
                shard_public_packed_dir(swapped_dir, "fast_core", "run-swapped", td_p / "store_swapped", shard_rows=5, quorum_rate=1.0)
            self.assertIn("conflicting tier_id_map", str(ctx_sw.exception))

            # Conflicting domain_id_map MUST also be rejected outright.
            bad_dom_dir = td_p / "packed_baddom"
            rev_dom_map = {d: (len(DOMAINS) - 1 - i) for i, d in enumerate(DOMAINS)}
            _write_packed_dir(
                bad_dom_dir,
                "fast_core",
                {"ids": ids, "valid_mask": vm, "score_mask": sm, "domain_ids": dom, "tier_ids": tiers, "pos_buckets": pb},
                domain_id_map=rev_dom_map,
            )
            with self.assertRaises(ValueError) as ctx_dom:
                shard_public_packed_dir(bad_dom_dir, "fast_core", "run-baddom", td_p / "store_baddom")
            self.assertIn("conflicting domain_id_map", str(ctx_dom.exception))

            # Missing tier_id_map in pack_manifest.json MUST fail closed.
            no_map_dir, no_map_pub = _make_mixed_and_public(td_p, "nomap", n_public=5, n_private=5)
            pm_fp = no_map_dir / "pack_manifest.json"
            pm = json.loads(pm_fp.read_text(encoding="utf-8"))
            del pm["tier_id_map"]
            pm_fp.write_text(json.dumps(pm), encoding="utf-8")
            with self.assertRaises(ValueError):
                shard_public_packed_dir(no_map_dir, "fast_core", "run-nomap", td_p / "store_nomap", public_pack_dir=no_map_pub)

            # 2. Mixed-pack export MUST require an independent public-pack binding; self-binding or flipped private rows MUST fail.
            good_dir, good_pub = _make_mixed_and_public(td_p, "good", n_public=10, n_private=10)
            with self.assertRaises(ValueError) as ctx_unbound:
                shard_public_packed_dir(good_dir, "fast_core", "run-unbound", td_p / "store_unbound")
            self.assertIn("independent public-pack", str(ctx_unbound.exception))

            # Passing the mixed pack itself as public_pack_dir MUST fail closed.
            with self.assertRaises(ValueError):
                shard_public_packed_dir(good_dir, "fast_core", "run-selfbind", td_p / "store_selfbind", public_pack_dir=good_dir)

            # Wrong expected_pack_manifest_sha256 MUST fail closed.
            with self.assertRaises(ValueError):
                shard_public_packed_dir(
                    good_dir, "fast_core", "run-badsha", td_p / "store_badsha",
                    expected_pack_manifest_sha256="0" * 64,
                    public_pack_dir=good_pub,
                )

            # Tampered mixed pack where 1 private row is flipped to tier_id=0 and pack_manifest recomputed
            # MUST fail closed against the independent public-only pack binding!
            flipped_dir = td_p / "packed_flipped"
            arrs_flip = _make_mixed_public_and_private_packed(flipped_dir, n_public=10, n_private=10, seed=77)
            arrs_flip["tier_ids"][10] = TIER_TO_ID["public"]  # secretly re-label 1 private row as public!
            _write_packed_dir(flipped_dir, "fast_core", arrs_flip)
            with self.assertRaises(ValueError):
                shard_public_packed_dir(
                    flipped_dir, "fast_core", "run-flipped", td_p / "store_flipped",
                    public_pack_dir=good_pub,
                )

            store_g = td_p / "store_good"
            pub_binding = build_public_binding(good_pub, "fast_core")
            man_g = shard_public_packed_dir(
                good_dir, "fast_core", "run-good", store_g,
                shard_rows=5, quorum_rate=0.15, public_binding=pub_binding,
            )
            u0 = man_g["units"][0]
            tk0, plp0, tail0, _, _ = _make_synthetic_gold_and_candidate(int(u0["n_scored_tokens"]), seed=401)

            # 3. Gold write MUST check unit_meta.tier == 'public' BEFORE writing any files.
            bad_u0 = json.loads(json.dumps(u0))
            bad_u0["tier"] = "private_vault"
            with self.assertRaises(ValueError) as ctx_g:
                write_gold_ref(
                    store_g, bad_u0, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="a" * 40,
                    topk_ids=tk0, topk_logprobs=plp0, tail_mass=tail0,
                )
            self.assertIn("private_vault", str(ctx_g.exception))
            self.assertFalse((store_g / "gold_refs/u00000.gold.npz").exists())

            # Write valid gold refs for both units.
            gmetas: dict[int, dict[str, Any]] = {}
            for u in man_g["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, _, _ = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=410 + uid)
                gmetas[uid] = write_gold_ref(
                    store_g, u, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="a" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )

            # 4. create_run MUST reject missing independent public-pack binding AND mixed trusted_pack_dir alone.
            with DistributedEvalStore(td_p / "unbound_reg.sqlite", store_g) as st:
                with self.assertRaises(ValueError):
                    st.create_run(man_g, gmetas)
                with self.assertRaises(ValueError):
                    st.create_run(man_g, gmetas, trusted_pack_dir=good_dir)

            # 5. Tampered .npz with non-public tier_ids MUST fail at registration AND dispatch.
            store_tamp = td_p / "store_tamp"
            man_t = shard_public_packed_dir(
                good_dir, "fast_core", "run-tamp", store_tamp,
                shard_rows=5, quorum_rate=0.15, public_pack_dir=good_pub,
            )
            inp0_fp = store_tamp / man_t["units"][0]["input_key"]
            with np.load(inp0_fp, allow_pickle=False) as z:
                d_tamp = {k: z[k].copy() for k in z.files}
            d_tamp["tier_ids"][0] = TIER_TO_ID["private_vault"]
            np.savez(inp0_fp, **d_tamp)
            man_t["units"][0]["input_sha256"] = _sha256_file(inp0_fp)
            man_t["units"][0]["input_size"] = inp0_fp.stat().st_size
            # Gold write must reject tampered non-public .npz.
            with self.assertRaises(ValueError):
                write_gold_ref(
                    store_tamp, man_t["units"][0], teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="a" * 40,
                    topk_ids=tk0, topk_logprobs=plp0, tail_mass=tail0,
                )
            # create_run must reject tampered .npz.
            with DistributedEvalStore(td_p / "tamp_reg.sqlite", store_tamp) as st:
                with self.assertRaises(ValueError):
                    st.create_run(man_t, gmetas, trusted_public_pack_dir=good_pub)

            # Register valid run bound to independent public pack, then tamper .npz on disk BEFORE dispatch.
            with DistributedEvalStore(td_p / "tamp_disp.sqlite", store_g) as st:
                st.create_run(man_g, gmetas, trusted_pack_dir=good_dir, trusted_public_pack_dir=good_pub)
                inp0_g = store_g / man_g["units"][0]["input_key"]
                orig_bytes = inp0_g.read_bytes()
                try:
                    with np.load(inp0_g, allow_pickle=False) as z:
                        d_bad = {k: z[k].copy() for k in z.files}
                    d_bad["tier_ids"][0] = TIER_TO_ID["private_vault"]
                    np.savez(inp0_g, **d_bad)
                    with self.assertRaises(ValueError):
                        st.claim_shard("run-good", 1, "w1", "rtx5090")
                finally:
                    inp0_g.write_bytes(orig_bytes)

            # Wrong trusted_pack_manifest_sha256 MUST fail create_run.
            with DistributedEvalStore(td_p / "bad_trust.sqlite", store_g) as st:
                with self.assertRaises(ValueError):
                    st.create_run(man_g, gmetas, trusted_public_pack_dir=good_pub, trusted_pack_manifest_sha256="f" * 64)

    def test_blocker2_d1_schema_constraints_and_2of3_quorum_reset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "d1", n_public=10, n_private=10)
            sdir = td_p / "store_d1"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-d1", sdir,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            gmetas: dict[int, dict[str, Any]] = {}
            gold_tks_d1: dict[int, np.ndarray] = {}
            honest: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=510 + uid)
                gmetas[uid] = write_gold_ref(
                    sdir, u, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="b" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                gold_tks_d1[uid] = tk
                honest[uid] = (qlp, ct1)

            with DistributedEvalStore(td_p / "d1.sqlite", sdir) as st:
                st.create_run(man, gmetas, trusted_public_pack_dir=pub_dir)
                # SQLite mirror tables (eval_runs, eval_units) have NO 'tier' column; coord tables enforce tier='public'.
                run_cols = {r["name"] for r in st.conn.execute("PRAGMA table_info(eval_runs)").fetchall()}
                unit_cols = {r["name"] for r in st.conn.execute("PRAGMA table_info(eval_units)").fetchall()}
                self.assertNotIn("tier", run_cols)
                self.assertNotIn("tier", unit_cols)
                coord_unit_cols = {r["name"] for r in st.conn.execute("PRAGMA table_info(coord_units)").fetchall()}
                self.assertIn("tier", coord_unit_cols)

                # SQLite CHECK constraints MUST reject 'split'/'escalated' on eval_units and 'released' on eval_leases.
                with self.assertRaises(sqlite3.IntegrityError):
                    st.conn.execute("UPDATE eval_units SET state = 'split' WHERE run_id = 'run-d1' AND unit_id = 0")
                with self.assertRaises(sqlite3.IntegrityError):
                    st.conn.execute("UPDATE eval_units SET state = 'escalated' WHERE run_id = 'run-d1' AND unit_id = 0")
                with self.assertRaises(sqlite3.IntegrityError):
                    st.conn.execute(
                        """INSERT INTO eval_leases
                           (lease_id, run_id, step, unit_id, user_id, worker_id, hardware_class,
                            quorum_mode, state, claimed_at, expires_at)
                           VALUES ('ls_bad', 'run-d1', 0, 0, 1, 'w1', 'rtx5090', 1, 'released', 1, 2)"""
                    )

                # 2-way split -> SQLite eval_units stays 'open' with quorum_required=3; 2-of-3 tie-break resets
                # eval_units.quorum_required back to 2 so COUNT(accepted)==2 >= quorum_required marks 'done'.
                l_a = st.claim_shard("run-d1", 10, "w10", "rtx5090")
                l_b = st.claim_shard("run-d1", 20, "w20", "rtx4090")
                assert l_a is not None and l_b is not None
                qlp0, ct1_0 = honest[0]
                _, _, _, qlp_bad, ct1_bad = _make_synthetic_gold_and_candidate(
                    int(man["units"][0]["n_scored_tokens"]),
                    seed=9991,
                    kl_noise=2.2,
                    top1_flip_prob=0.45,
                    topk_ids=gold_tks_d1[0],
                )
                st.submit_shard(
                    l_a["lease_id"], 10,
                    score_shard_against_gold(
                        sdir, man, l_a["unit_meta"], lease_id=l_a["lease_id"], candidate_id="c1",
                        hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp0, cand_top1_ids=ct1_0,
                    ),
                )
                st.submit_shard(
                    l_b["lease_id"], 20,
                    score_shard_against_gold(
                        sdir, man, l_b["unit_meta"], lease_id=l_b["lease_id"], candidate_id="c1",
                        hardware_class="rtx4090", engine_version="v1", cand_topk_logprobs=qlp_bad, cand_top1_ids=ct1_bad,
                    ),
                )
                v_split = st.verify_unit("run-d1", 0)
                self.assertEqual(v_split["state"], "split")
                self.assertEqual(v_split["d1_unit_state"], "open")
                eu = st.conn.execute("SELECT state, quorum_required FROM eval_units WHERE run_id='run-d1' AND unit_id=0").fetchone()
                self.assertEqual((eu["state"], int(eu["quorum_required"])), ("open", 3))

                l_c = st.claim_shard("run-d1", 30, "w30", "rtx5090")
                assert l_c is not None and l_c["unit_id"] == 0
                st.submit_shard(
                    l_c["lease_id"], 30,
                    score_shard_against_gold(
                        sdir, man, l_c["unit_meta"], lease_id=l_c["lease_id"], candidate_id="c1",
                        hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp0, cand_top1_ids=ct1_0,
                    ),
                )
                v_done = st.verify_unit("run-d1", 0)
                self.assertEqual(v_done["state"], "done")
                self.assertEqual(v_done["d1_unit_state"], "done")
                eu2 = st.conn.execute("SELECT state, quorum_required FROM eval_units WHERE run_id='run-d1' AND unit_id=0").fetchone()
                acc_n = int(
                    st.conn.execute("SELECT COUNT(*) FROM eval_leases WHERE run_id='run-d1' AND unit_id=0 AND state='accepted'").fetchone()[0]
                )
                self.assertEqual((eu2["state"], int(eu2["quorum_required"]), acc_n), ("done", 2, 2))

    def test_blocker3_expired_request_quarantine_cancels_pending_and_concurrent_single_strike(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "q3", n_public=15, n_private=15)
            sdir = td_p / "store_q"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-q3", sdir,
                shard_rows=5, quorum_rate=0.15, public_pack_dir=pub_dir,
            )
            gmetas: dict[int, dict[str, Any]] = {}
            cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=610 + uid)
                gmetas[uid] = write_gold_ref(
                    sdir, u, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="c" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                cands[uid] = (qlp, ct1)

            db_fp = td_p / "q3.sqlite"
            t0 = 1_700_000_000_000
            with DistributedEvalStore(db_fp, sdir) as st:
                st.create_run(man, gmetas, strike_threshold=1, claim_cap=4, trusted_public_pack_dir=pub_dir)

                # 1. Expired request_id retry MUST fail (never return expired unusable lease).
                l_exp = st.claim_shard("run-q3", 50, "w50", "rtx5090", request_id="req-exp-1", lease_seconds=30, now_ms=t0)
                assert l_exp is not None
                with self.assertRaises(ValueError) as ctx_exp:
                    st.claim_shard("run-q3", 50, "w50", "rtx5090", request_id="req-exp-1", lease_seconds=30, now_ms=t0 + 31_000)
                self.assertIn("settled", str(ctx_exp.exception))

                # 2. User 77 holds TWO pending claimed leases; gets quarantined on first -> second is immediately
                # cancelled, cannot be retried via request_id, cannot be submitted, and earns 0 points.
                l_a = st.claim_shard("run-q3", 77, "w77", "rtx5090", request_id="req-77-a", now_ms=t0 + 40_000)
                l_b = st.claim_shard("run-q3", 77, "w77", "rtx5090", request_id="req-77-b", now_ms=t0 + 40_100)
                assert l_a is not None and l_b is not None and l_a["unit_id"] != l_b["unit_id"]

                qlp_a, ct1_a = cands[int(l_a["unit_id"])]
                bad_a = score_shard_against_gold(
                    sdir, man, l_a["unit_meta"], lease_id=l_a["lease_id"], candidate_id="c1",
                    hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_a, cand_top1_ids=ct1_a,
                )
                bad_a["digests"]["spot_top1_ids"] = [999999] * len(bad_a["digests"]["spot_top1_ids"])
                st.submit_shard(l_a["lease_id"], 77, bad_a, now_ms=t0 + 40_200)

                # 3. Concurrent verifiers across two independent connections MUST record EXACTLY 1 strike for 1 rejected lease.
                def _verify_worker() -> dict[str, Any]:
                    with DistributedEvalStore(db_fp, sdir) as st_conn:
                        return st_conn.verify_unit("run-q3", int(l_a["unit_id"]), now_ms=t0 + 40_300)

                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    f1 = pool.submit(_verify_worker)
                    f2 = pool.submit(_verify_worker)
                    r1, r2 = f1.result(), f2.result()

                total_strikes_emitted = len(r1.get("strikes_issued", [])) + len(r2.get("strikes_issued", []))
                self.assertEqual(total_strikes_emitted, 1)
                srow = st.conn.execute("SELECT strikes, quarantined FROM eval_strikes WHERE run_id='run-q3' AND user_id=77").fetchone()
                self.assertEqual((int(srow["strikes"]), int(srow["quarantined"])), (1, 1))
                csl = int(st.conn.execute("SELECT COUNT(*) FROM coord_strike_leases WHERE lease_id=?", (l_a["lease_id"],)).fetchone()[0])
                self.assertEqual(csl, 1)

                # Pending lease l_b MUST already be 'cancelled' immediately upon quarantine.
                lb_row = st.conn.execute("SELECT state FROM eval_leases WHERE lease_id=?", (l_b["lease_id"],)).fetchone()
                self.assertEqual(lb_row["state"], "cancelled")

                # Retrying request_id="req-77-b" or submitting l_b MUST raise PermissionError (quarantined).
                with self.assertRaises(PermissionError):
                    st.claim_shard("run-q3", 77, "w77", "rtx5090", request_id="req-77-b", now_ms=t0 + 40_400)
                qlp_b, ct1_b = cands[int(l_b["unit_id"])]
                pay_b = score_shard_against_gold(
                    sdir, man, l_b["unit_meta"], lease_id=l_b["lease_id"], candidate_id="c1",
                    hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_b, cand_top1_ids=ct1_b,
                )
                with self.assertRaises(PermissionError):
                    st.submit_shard(l_b["lease_id"], 77, pay_b, now_ms=t0 + 40_500)

    def test_blocker4_same_hardware_rejects_tolerant_and_ambiguous_abc_escalates_order_independently(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "c4", n_public=5, n_private=5)
            sdir = td_p / "store_c4"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-c4", sdir,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            u0 = man["units"][0]
            tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u0["n_scored_tokens"]), seed=701)
            gmeta = write_gold_ref(
                sdir, u0, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="d" * 40,
                topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
            )

            # 1. Same-hardware 1-token flip MUST NOT take cross-hardware tolerant_quorum_pass.
            qlp_tie1, ct1_flip = _tie_top2_for_flip(tk, qlp, [0])
            p_same_a = score_shard_against_gold(
                sdir, man, u0, lease_id="ls_a", candidate_id="c1",
                hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_tie1, cand_top1_ids=ct1,
            )
            p_same_b = score_shard_against_gold(
                sdir, man, u0, lease_id="ls_b", candidate_id="c1",
                hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_tie1, cand_top1_ids=ct1_flip,
            )
            cmp_same = _compare_quorum_pair(p_same_a, p_same_b, strict_digest=False)
            self.assertFalse(cmp_same["agreed"])
            self.assertIn("same_hardware_digest_mismatch", cmp_same["reason"])

            # 2. Ambiguous non-transitive tie-break: A != B, C agrees with BOTH A and B (no unique outlier).
            # Construct A (rtx5090), B (dgx-spark), C (rtx4090) where C flips 1 token per row from A
            # (diff = 1/104 = 0.0096 <= 0.01, spot_agreement > 0.98 -> A ~ C), B flips 1 additional token
            # per row from C (diff = 0.0096 <= 0.01 -> C ~ B), so A vs B differs by 2/104 = 0.0192 > 0.01 (A != B).
            flip_c_idxs: list[int] = []
            flip_b_idxs: list[int] = []
            offset = 0
            for n_m in u0["row_scored_tokens"]:
                flip_c_idxs.append(offset)
                flip_b_idxs.extend([offset, offset + 1])
                offset += int(n_m)
            qlp_ambig, ct1_B = _tie_top2_for_flip(tk, qlp, flip_b_idxs)
            ct1_A = ct1.copy()
            ct1_C = ct1.copy()
            for idx in flip_c_idxs:
                ct1_C[idx] = ct1_B[idx]

            # Verify exact non-transitive pairwise graph: A != B, A ~ C, B ~ C.
            p_chk_A = score_shard_against_gold(
                sdir, man, u0, lease_id="la", candidate_id="c1",
                hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_ambig, cand_top1_ids=ct1_A,
            )
            p_chk_B = score_shard_against_gold(
                sdir, man, u0, lease_id="lb", candidate_id="c1",
                hardware_class="dgx-spark", engine_version="v1", cand_topk_logprobs=qlp_ambig, cand_top1_ids=ct1_B,
            )
            p_chk_C = score_shard_against_gold(
                sdir, man, u0, lease_id="lc", candidate_id="c1",
                hardware_class="rtx4090", engine_version="v1", cand_topk_logprobs=qlp_ambig, cand_top1_ids=ct1_C,
            )
            self.assertFalse(_compare_quorum_pair(p_chk_A, p_chk_B)["agreed"])
            self.assertTrue(_compare_quorum_pair(p_chk_A, p_chk_C)["agreed"])
            self.assertTrue(_compare_quorum_pair(p_chk_B, p_chk_C)["agreed"])

            # Verify both orders (A, B, C) and (B, A, C) escalate with 0 strikes (no order-dependent strike!).
            for order_tag, seq in (("ABC", [(1, "rtx5090", ct1_A), (2, "dgx-spark", ct1_B), (3, "rtx4090", ct1_C)]),
                                   ("BAC", [(2, "dgx-spark", ct1_B), (1, "rtx5090", ct1_A), (3, "rtx4090", ct1_C)])):
                with DistributedEvalStore(td_p / f"ambig_{order_tag}.sqlite", sdir) as st:
                    st.create_run(man, {0: gmeta}, trusted_public_pack_dir=pub_dir)
                    for idx, (uid_u, hw, arr_t1) in enumerate(seq):
                        ls = st.claim_shard("run-c4", uid_u, f"w{uid_u}", hw)
                        assert ls is not None
                        pay = score_shard_against_gold(
                            sdir, man, u0, lease_id=ls["lease_id"], candidate_id="c1",
                            hardware_class=hw, engine_version="v1", cand_topk_logprobs=qlp_ambig, cand_top1_ids=arr_t1,
                        )
                        st.submit_shard(ls["lease_id"], uid_u, pay)
                        res = st.verify_unit("run-c4", 0)
                        if idx == 1:
                            self.assertEqual(res["state"], "split")
                        elif idx == 2:
                            self.assertEqual(res["state"], "escalated")
                            self.assertEqual(res["d1_unit_state"], "disabled")
                            self.assertEqual(res["agreement_mode"], "quorum_ambiguous_escalation")
                            self.assertEqual(res["strikes_issued"], [])
                            self.assertEqual(len(res["cancelled_leases"]), 3)
                    strikes_cnt = int(st.conn.execute("SELECT COUNT(*) FROM eval_strikes").fetchone()[0])
                    self.assertEqual(strikes_cnt, 0)

    def test_blocker5_teacher_capture_quorum_tail_mass_and_per_row_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "m5", n_public=35, n_private=35)
            sdir_tc = td_p / "store_tc"

            # 1. bf16_teacher_capture MUST set quorum_required=2 on 100% of units (7/7), and reject quorum_rate < 1.0.
            man_tc = shard_public_packed_dir(
                packed, "fast_core", "run-tc-01", sdir_tc,
                shard_rows=5, corpus_kind="bf16_teacher_capture", public_pack_dir=pub_dir,
            )
            self.assertEqual(man_tc["total_units"], 7)
            self.assertEqual(man_tc["quorum_units"], 7)
            self.assertTrue(all(u["quorum_required"] == 2 for u in man_tc["units"]))
            with self.assertRaises(ValueError):
                shard_public_packed_dir(
                    packed, "fast_core", "run-tc-bad", td_p / "store_tc_bad",
                    shard_rows=5, quorum_rate=0.15, corpus_kind="bf16_teacher_capture", public_pack_dir=pub_dir,
                )

            # 2. Inconsistent tail_mass MUST be rejected (prevents bogus KL on identical logprobs).
            u0 = man_tc["units"][0]
            n_sc = int(u0["n_scored_tokens"])
            tk, plp, tail, _, _ = _make_synthetic_gold_and_candidate(n_sc, topk=8, seed=801)
            bad_tail = np.full_like(tail, np.float16(0.90))
            with self.assertRaises(ValueError) as ctx_tail:
                write_gold_ref(
                    sdir_tc, u0, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="e" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=bad_tail,
                )
            self.assertIn("tail_mass", str(ctx_tail.exception))

            # Valid gold with identical teacher/candidate logprobs MUST yield exact KL == 0.0 (< 1e-3).
            gmeta0 = write_gold_ref(
                sdir_tc, u0, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="e" * 40,
                topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
            )
            identical_pay = score_shard_against_gold(
                sdir_tc, man_tc, u0, lease_id="ls_id", candidate_id="c1",
                hardware_class="rtx5090", engine_version="v1",
                cand_topk_logprobs=plp.astype(np.float64), cand_top1_ids=tk[:, 0],
                cand_tail_logprob=np.log(tail.astype(np.float64)).astype(np.float32),
            )
            self.assertEqual(max(r["row_kl"] for r in identical_pay["rows"]), 0.0)

            # 3. Per-row top1_match_rate swap & per-row hash tampering MUST fail both solo spot-check and exact_digest.
            packed_2r, pub_2r = _make_mixed_and_public(td_p, "2r", n_public=2, n_private=2, seq_len=128)
            sdir_2r = td_p / "store_2r"
            man_2r = shard_public_packed_dir(
                packed_2r, "fast_core", "run-swap", sdir_2r,
                shard_rows=2, quorum_rate=1.0, public_pack_dir=pub_2r,
            )
            u_sw = man_2r["units"][0]
            n_sw = int(u_sw["n_scored_tokens"])
            n_r0 = int(u_sw["row_scored_tokens"][0])
            tk_s, plp_s, tail_s, qlp_s, _ = _make_synthetic_gold_and_candidate(n_sw, topk=8, seed=802)
            gmeta_sw = write_gold_ref(
                sdir_2r, u_sw, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="e" * 40,
                topk_ids=tk_s, topk_logprobs=plp_s, tail_mass=tail_s,
            )
            # Row 0 matches teacher 100%, Row 1 matches teacher 20% (global rate = 60%).
            asym_idxs = list(range(n_r0 + int(0.2 * (n_sw - n_r0)), n_sw))
            qlp_s_asym, ct1_asym = _tie_top2_for_flip(tk_s, plp_s.astype(np.float64), asym_idxs)
            honest_sw = score_shard_against_gold(
                sdir_2r, man_2r, u_sw, lease_id="ls_h", candidate_id="c1",
                hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_s_asym, cand_top1_ids=ct1_asym,
            )
            # Swap row 0 and row 1 top1_match_rate (global mean unchanged, top1_sha256 unchanged!).
            swapped_sw = json.loads(json.dumps(honest_sw))
            swapped_sw["rows"][0]["top1_match_rate"], swapped_sw["rows"][1]["top1_match_rate"] = (
                swapped_sw["rows"][1]["top1_match_rate"],
                swapped_sw["rows"][0]["top1_match_rate"],
            )
            # Must fail exact_digest (and NOT fall back to tolerant_quorum_pass!).
            cmp_sw = _compare_quorum_pair(honest_sw, swapped_sw, strict_digest=False)
            self.assertFalse(cmp_sw["agreed"])
            self.assertIn("exact_digest_row_top1_rate_mismatch", cmp_sw["reason"])

            # Even a tiny per-row swap (diff < 0.01) with identical top1_sha256 MUST fail exact_digest!
            qlp_s_close, ct1_close = _tie_top2_for_flip(tk_s, plp_s.astype(np.float64), [0])
            honest_cl = score_shard_against_gold(
                sdir_2r, man_2r, u_sw, lease_id="ls_c1", candidate_id="c1",
                hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp_s_close, cand_top1_ids=ct1_close,
            )
            swapped_cl = json.loads(json.dumps(honest_cl))
            swapped_cl["rows"][0]["top1_match_rate"], swapped_cl["rows"][1]["top1_match_rate"] = (
                swapped_cl["rows"][1]["top1_match_rate"],
                swapped_cl["rows"][0]["top1_match_rate"],
            )
            cmp_cl = _compare_quorum_pair(honest_cl, swapped_cl, strict_digest=False)
            self.assertFalse(cmp_cl["agreed"])
            self.assertIn("exact_digest_row_top1_rate_mismatch", cmp_cl["reason"])

            # Solo gold spot-check MUST also reject swapped_sw (even though global match rate is identical!)
            # AND Phase-A MUST reject tampered top1_row_hashes on full-spot unit!
            with DistributedEvalStore(td_p / "swap.sqlite", sdir_2r) as st:
                st.create_run(man_2r, {0: gmeta_sw}, strike_threshold=1, trusted_public_pack_dir=pub_2r)
                ls = st.claim_shard("run-swap", 1, "w1", "rtx5090")
                assert ls is not None
                swapped_sw["lease_id"] = ls["lease_id"]
                bad_rh = json.loads(json.dumps(honest_sw))
                bad_rh["lease_id"] = ls["lease_id"]
                bad_rh["digests"]["top1_row_hashes"][0] = "0" * 64
                with self.assertRaises(ValueError):
                    st.submit_shard(ls["lease_id"], 1, bad_rh)

                st.submit_shard(ls["lease_id"], 1, swapped_sw)
                res = st.verify_unit("run-swap", 0)
                self.assertEqual(len(res["strikes_issued"]), 1)
                self.assertTrue(res["strikes_issued"][0]["quarantined"])

    def test_blocker6_truncated_unit_lists_rejected_at_registration_and_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "c6", n_public=10, n_private=10)
            sdir = td_p / "store_c6"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-c6", sdir,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            gmetas: dict[int, dict[str, Any]] = {}
            cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for u in man["units"]:
                uid = int(u["unit_id"])
                tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u["n_scored_tokens"]), seed=910 + uid)
                gmetas[uid] = write_gold_ref(
                    sdir, u, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="f" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
                )
                cands[uid] = (qlp, ct1)

            # 1. Truncated units list with original total_units MUST fail create_run.
            trunc1 = json.loads(json.dumps(man))
            trunc1["units"] = trunc1["units"][:1]
            with DistributedEvalStore(td_p / "t1.sqlite", sdir) as st:
                with self.assertRaises(ValueError):
                    st.create_run(trunc1, {0: gmetas[0]}, trusted_public_pack_dir=pub_dir)

            # 2. Truncated units list even with forged total_units=1 & quorum_units=1 MUST fail row coverage/hash check!
            trunc2 = json.loads(json.dumps(man))
            trunc2["units"] = trunc2["units"][:1]
            trunc2["total_units"] = 1
            trunc2["quorum_units"] = 1
            with DistributedEvalStore(td_p / "t2.sqlite", sdir) as st:
                with self.assertRaises(ValueError):
                    st.create_run(trunc2, {0: gmetas[0]}, trusted_public_pack_dir=pub_dir)

            # 3. Complete run, then delete 1 unit row from SQLite -> aggregate_run MUST fail closed!
            with DistributedEvalStore(td_p / "agg_trunc.sqlite", sdir) as st:
                st.create_run(man, gmetas, trusted_public_pack_dir=pub_dir)
                while True:
                    moved = False
                    for uid_u in (1, 2):
                        ls = st.claim_shard("run-c6", uid_u, f"w{uid_u}", "rtx5090")
                        if ls is None:
                            continue
                        moved = True
                        qlp, ct1 = cands[int(ls["unit_id"])]
                        pay = score_shard_against_gold(
                            sdir, man, ls["unit_meta"], lease_id=ls["lease_id"], candidate_id="c1",
                            hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                        )
                        st.submit_shard(ls["lease_id"], uid_u, pay)
                        st.verify_unit("run-c6", int(ls["unit_id"]))
                    if not moved:
                        break

                # Healthy aggregation succeeds with exact expected counts.
                kl_ok, _ = st.aggregate_run("run-c6")
                self.assertEqual(kl_ok["distributed_eval_audit"]["expected_units"], 2)
                self.assertEqual(kl_ok["distributed_eval_audit"]["aggregated_public_rows"], 10)

                # Delete unit 1 from DB -> aggregate_run MUST reject truncated unit set!
                st.conn.execute("PRAGMA foreign_keys = OFF;")
                st.conn.execute("DELETE FROM coord_units WHERE run_id='run-c6' AND unit_id=1")
                st.conn.execute("DELETE FROM eval_units WHERE run_id='run-c6' AND unit_id=1")
                st.conn.execute("PRAGMA foreign_keys = ON;")
                with self.assertRaises(ValueError) as ctx_agg:
                    st.aggregate_run("run-c6")
                self.assertIn("incomplete or mismatched unit set", str(ctx_agg.exception))

    def test_r2_d1_sequencing_order_and_v1_quorum_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "seq", n_public=5, n_private=5)
            sdir = td_p / "store_seq"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-seq", sdir,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            u0 = man["units"][0]
            tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u0["n_scored_tokens"]), seed=1301)
            gmeta = write_gold_ref(
                sdir, u0, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="7" * 40,
                topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
            )

            # 1. v1 initial quorum_required MUST be bounded to {1, 2} (reject 3 or 0 at create_run).
            for bad_q in (0, 3):
                bad_man = json.loads(json.dumps(man))
                bad_man["units"][0]["quorum_required"] = bad_q
                with DistributedEvalStore(td_p / f"badq_{bad_q}.sqlite", sdir) as st:
                    with self.assertRaises(ValueError):
                        st.create_run(bad_man, {0: gmeta}, trusted_public_pack_dir=pub_dir)

            def _install_audit_triggers(conn: sqlite3.Connection) -> None:
                conn.executescript(
                    """
                    CREATE TABLE d1_audit (
                      seq INTEGER PRIMARY KEY AUTOINCREMENT,
                      op TEXT NOT NULL,
                      unit_state TEXT NOT NULL,
                      unit_ready INTEGER NOT NULL,
                      quorum_req INTEGER NOT NULL,
                      active_leases INTEGER NOT NULL
                    );
                    CREATE TRIGGER trg_unit_upd AFTER UPDATE ON eval_units
                    BEGIN
                      INSERT INTO d1_audit (op, unit_state, unit_ready, quorum_req, active_leases)
                      VALUES (
                        'unit:' || NEW.state || ':q=' || NEW.quorum_required || ':r=' || NEW.ready,
                        NEW.state,
                        NEW.ready,
                        NEW.quorum_required,
                        (SELECT COUNT(*) FROM eval_leases
                         WHERE run_id = NEW.run_id AND step = NEW.step AND unit_id = NEW.unit_id
                           AND state IN ('claimed', 'submitted', 'accepted'))
                      );
                    END;
                    CREATE TRIGGER trg_lease_upd AFTER UPDATE OF state ON eval_leases
                    BEGIN
                      INSERT INTO d1_audit (op, unit_state, unit_ready, quorum_req, active_leases)
                      VALUES (
                        'lease:' || NEW.state,
                        (SELECT state FROM eval_units WHERE run_id = NEW.run_id AND step = NEW.step AND unit_id = NEW.unit_id),
                        (SELECT ready FROM eval_units WHERE run_id = NEW.run_id AND step = NEW.step AND unit_id = NEW.unit_id),
                        (SELECT quorum_required FROM eval_units WHERE run_id = NEW.run_id AND step = NEW.step AND unit_id = NEW.unit_id),
                        (SELECT COUNT(*) FROM eval_leases
                         WHERE run_id = NEW.run_id AND step = NEW.step AND unit_id = NEW.unit_id
                           AND state IN ('claimed', 'submitted', 'accepted'))
                      );
                    END;
                    """
                )

            # 2. 2-of-3 resolution: MUST lower quorum_required=2 BEFORE rejecting outlier (zero claim window!).
            with DistributedEvalStore(td_p / "seq_2of3.sqlite", sdir) as st:
                st.create_run(man, {0: gmeta}, trusted_public_pack_dir=pub_dir)
                l_a = st.claim_shard("run-seq", 10, "w10", "rtx5090")
                l_b = st.claim_shard("run-seq", 20, "w20", "rtx4090")
                assert l_a is not None and l_b is not None
                _, _, _, qlp_bad, ct1_bad = _make_synthetic_gold_and_candidate(
                    int(u0["n_scored_tokens"]), seed=9995, kl_noise=2.2, top1_flip_prob=0.45, topk_ids=tk
                )
                st.submit_shard(
                    l_a["lease_id"], 10,
                    score_shard_against_gold(
                        sdir, man, u0, lease_id=l_a["lease_id"], candidate_id="c1",
                        hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                    ),
                )
                st.submit_shard(
                    l_b["lease_id"], 20,
                    score_shard_against_gold(
                        sdir, man, u0, lease_id=l_b["lease_id"], candidate_id="c1",
                        hardware_class="rtx4090", engine_version="v1", cand_topk_logprobs=qlp_bad, cand_top1_ids=ct1_bad,
                    ),
                )
                self.assertEqual(st.verify_unit("run-seq", 0)["state"], "split")
                l_c = st.claim_shard("run-seq", 30, "w30", "rtx5090")
                assert l_c is not None
                st.submit_shard(
                    l_c["lease_id"], 30,
                    score_shard_against_gold(
                        sdir, man, u0, lease_id=l_c["lease_id"], candidate_id="c1",
                        hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                    ),
                )
                _install_audit_triggers(st.conn)
                res = st.verify_unit("run-seq", 0)
                self.assertEqual(res["state"], "done")
                rows = st.conn.execute("SELECT op, unit_state, unit_ready, quorum_req, active_leases FROM d1_audit ORDER BY seq ASC").fetchall()
                ops = [r["op"] for r in rows]
                # Lower quorum AND set ready=0 in the SAME upsert FIRST, then reject outlier, then accept 2 winners, then mark done.
                self.assertEqual(
                    ops,
                    ["unit:open:q=2:r=0", "lease:rejected", "lease:accepted", "lease:accepted", "unit:done:q=2:r=0"],
                )
                # Zero intermediate or interleaved claim window: ready==0 from the very first upsert onward!
                for r in rows:
                    self.assertEqual(int(r["unit_ready"]), 0)
                    if r["unit_state"] == "open":
                        self.assertGreaterEqual(int(r["active_leases"]), int(r["quorum_req"]))

            # 3. Escalation (3-way total split AND ambiguous 2-pair tie-break): MUST disable unit BEFORE releasing leases!
            for esc_mode in ("three_way", "ambiguous"):
                with DistributedEvalStore(td_p / f"seq_{esc_mode}.sqlite", sdir) as st:
                    st.create_run(man, {0: gmeta}, trusted_public_pack_dir=pub_dir)
                    if esc_mode == "three_way":
                        _, _, _, q1, t1 = _make_synthetic_gold_and_candidate(int(u0["n_scored_tokens"]), seed=4101, kl_noise=0.05, top1_flip_prob=0.0, topk_ids=tk)
                        _, _, _, q2, t2 = _make_synthetic_gold_and_candidate(int(u0["n_scored_tokens"]), seed=4102, kl_noise=1.8, top1_flip_prob=0.4, topk_ids=tk)
                        _, _, _, q3, t3 = _make_synthetic_gold_and_candidate(int(u0["n_scored_tokens"]), seed=4103, kl_noise=3.5, top1_flip_prob=0.7, topk_ids=tk)
                        subs_spec = [(10, "rtx5090", q1, t1), (20, "rtx4090", q2, t2), (30, "dgx-spark", q3, t3)]
                    else:
                        flip_c_i: list[int] = []
                        flip_b_i: list[int] = []
                        off = 0
                        for n_m in u0["row_scored_tokens"]:
                            flip_c_i.append(off)
                            flip_b_i.extend([off, off + 1])
                            off += int(n_m)
                        qlp_amb, ct1_B = _tie_top2_for_flip(tk, qlp, flip_b_i)
                        ct1_A = ct1.copy()
                        ct1_C = ct1.copy()
                        for idx_f in flip_c_i:
                            ct1_C[idx_f] = ct1_B[idx_f]
                        subs_spec = [(10, "rtx5090", qlp_amb, ct1_A), (20, "dgx-spark", qlp_amb, ct1_B), (30, "rtx4090", qlp_amb, ct1_C)]

                    for idx, (uid_u, hw, q_arr, t_arr) in enumerate(subs_spec):
                        ls = st.claim_shard("run-seq", uid_u, f"w{uid_u}", hw)
                        assert ls is not None
                        st.submit_shard(
                            ls["lease_id"], uid_u,
                            score_shard_against_gold(
                                sdir, man, u0, lease_id=ls["lease_id"], candidate_id="c1",
                                hardware_class=hw, engine_version="v1", cand_topk_logprobs=q_arr, cand_top1_ids=t_arr,
                            ),
                        )
                        if idx == 1:
                            self.assertEqual(st.verify_unit("run-seq", 0)["state"], "split")
                        elif idx == 2:
                            _install_audit_triggers(st.conn)
                            res_e = st.verify_unit("run-seq", 0)
                            self.assertEqual(res_e["state"], "escalated")
                            rows_e = st.conn.execute("SELECT op, unit_state, unit_ready, quorum_req, active_leases FROM d1_audit ORDER BY seq ASC").fetchall()
                            ops_e = [r["op"] for r in rows_e]
                            expected_lease_op = "lease:rejected" if esc_mode == "three_way" else "lease:cancelled"
                            self.assertEqual(ops_e[0], "unit:disabled:q=3:r=0")
                            self.assertEqual(ops_e[1:], [expected_lease_op, expected_lease_op, expected_lease_op])
                            # Every lease release saw unit_state == 'disabled' AND ready == 0 (zero claim window!).
                            self.assertTrue(all(r["unit_state"] == "disabled" and int(r["unit_ready"]) == 0 for r in rows_e))

    def test_r2_fp16_identity_exact_repro_tail_guard_and_expired_submit_persists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            packed, pub_dir = _make_mixed_and_public(td_p, "fp16", n_public=5, n_private=5)
            sdir = td_p / "store_fp16"
            man = shard_public_packed_dir(
                packed, "fast_core", "run-fp16", sdir,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            u0 = man["units"][0]
            n_sc = int(u0["n_scored_tokens"])

            # 1. Exact FP16 rounding repro: 16 linear logits 0..-2.3, top-k mass 0.9998, tail 0.0002.
            logits = np.linspace(0.0, -2.3, 16, dtype=np.float64)
            probs_k = np.exp(logits)
            probs_k = probs_k / probs_k.sum() * 0.9998
            p_lp_row_f16 = np.log(probs_k).astype(np.float16)
            # Confirm FP16 sum(exp(p_lp)) actually exceeds 1.0 (~1.000078), which broke the old asymmetric formula.
            self.assertGreater(float(np.sum(np.exp(p_lp_row_f16.astype(np.float64)))), 1.0)

            tk = np.broadcast_to(np.arange(100, 116, dtype=np.int32)[None, :], (n_sc, 16)).copy()
            plp = np.broadcast_to(p_lp_row_f16[None, :], (n_sc, 16)).copy()
            tail_ok = np.full((n_sc,), np.float16(0.0002), dtype=np.float16)

            # A 0.01 tail discrepancy MUST be rejected fail-closed by the tightened tail consistency guard (0.003).
            tail_bad = np.full((n_sc,), np.float16(0.01), dtype=np.float16)
            with self.assertRaises(ValueError) as ctx_tb:
                write_gold_ref(
                    sdir, u0, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="8" * 40,
                    topk_ids=tk, topk_logprobs=plp, tail_mass=tail_bad,
                )
            self.assertIn("tail_mass", str(ctx_tb.exception))

            # Valid FP16 gold with IDENTICAL stored teacher/candidate logprobs & IDs MUST yield KL == 0.0!
            gmeta = write_gold_ref(
                sdir, u0, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="8" * 40,
                topk_ids=tk, topk_logprobs=plp, tail_mass=tail_ok,
            )
            pay_ident = score_shard_against_gold(
                sdir, man, u0, lease_id="ls_fp16", candidate_id="c1",
                hardware_class="rtx5090", engine_version="v1",
                cand_topk_logprobs=plp.astype(np.float64), cand_top1_ids=tk[:, 0],
                cand_tail_logprob=np.log(tail_ok.astype(np.float64)).astype(np.float32),
            )
            self.assertEqual(max(r["row_kl"] for r in pay_ident["rows"]), 0.0)

            # 2. Expired submission MUST persist state='expired' in SQLite before raising (never roll back to 'claimed').
            t0 = 1_700_000_000_000
            with DistributedEvalStore(td_p / "exp_persist.sqlite", sdir) as st:
                st.create_run(man, {0: gmeta}, trusted_public_pack_dir=pub_dir)
                ls = st.claim_shard("run-fp16", 42, "w42", "rtx5090", lease_seconds=30, now_ms=t0)
                assert ls is not None
                pay_ident["lease_id"] = ls["lease_id"]
                with self.assertRaises(ValueError) as ctx_exp:
                    st.submit_shard(ls["lease_id"], 42, pay_ident, now_ms=t0 + 31_000)
                self.assertIn("expired", str(ctx_exp.exception))
                row = st.conn.execute("SELECT state FROM eval_leases WHERE lease_id = ?", (ls["lease_id"],)).fetchone()
                self.assertEqual(row["state"], "expired")

                # Expired request_id retry in claim_shard MUST also persist state='expired' before raising!
                ls2 = st.claim_shard("run-fp16", 43, "w43", "rtx5090", request_id="req-persist-43", lease_seconds=30, now_ms=t0 + 40_000)
                assert ls2 is not None
                with self.assertRaises(ValueError):
                    st.claim_shard("run-fp16", 43, "w43", "rtx5090", request_id="req-persist-43", lease_seconds=30, now_ms=t0 + 71_000)
                row2 = st.conn.execute("SELECT state FROM eval_leases WHERE lease_id = ?", (ls2["lease_id"],)).fetchone()
                self.assertEqual(row2["state"], "expired")

    def test_public_export_requires_binding_or_pin_and_d1_interleaved_race_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Tampered 5+5 fixture where private tier_ids are rewritten to 0 and pack_manifest declares tiers=['public'].
            packed_mix, pub_dir = _make_mixed_and_public(td_p, "tamper_pub", n_public=5, n_private=5)
            tampered_dir = td_p / "packed_tampered_all_zero"
            arrs_t = _make_mixed_public_and_private_packed(tampered_dir, n_public=5, n_private=5, seed=77)
            arrs_t["tier_ids"] = np.zeros_like(arrs_t["tier_ids"])  # rewrite all 10 rows (including 5 private) to tier_id=0!
            _write_packed_dir(tampered_dir, "fast_core", arrs_t)
            self.assertEqual(json.loads((tampered_dir / "pack_manifest.json").read_text(encoding="utf-8"))["tiers"], ["public"])

            # Unpinned Python API MUST reject exporting tampered_dir even though tiers=['public'] and tier_ids==0!
            with self.assertRaises(ValueError) as ctx_unpinned:
                shard_public_packed_dir(tampered_dir, "fast_core", "run-tamp-unpin", td_p / "s_unpin")
            self.assertIn("unpinned", str(ctx_unpinned.exception))
            self.assertFalse((td_p / "s_unpin" / "run_manifest.json").exists())

            # Unpinned CLI `shard` on tampered_dir MUST also fail closed and emit zero shards!
            bad_cli = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/distributed_eval.py"),
                    "shard",
                    "--packed-dir",
                    str(tampered_dir),
                    "--slice",
                    "fast_core",
                    "--run-id",
                    "cli-tampered-unpinned",
                    "--out",
                    str(td_p / "cli_tamp_fail"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_cli.returncode, 0)
            self.assertFalse((td_p / "cli_tamp_fail" / "run_manifest.json").exists())

            # Self-binding `--public-pack-dir <tampered_dir>` MUST fail closed!
            with self.assertRaises(ValueError):
                shard_public_packed_dir(
                    tampered_dir, "fast_core", "run-tamp-self", td_p / "s_self",
                    public_pack_dir=tampered_dir,
                )

            # Binding tampered_dir against the real public-only pack (or real public pack SHA) MUST fail closed!
            real_pub_sha = _sha256_file(pub_dir / "pack_manifest.json")
            with self.assertRaises(ValueError):
                shard_public_packed_dir(
                    tampered_dir, "fast_core", "run-tamp-realpub", td_p / "s_realpub",
                    public_pack_dir=pub_dir,
                )
            with self.assertRaises(ValueError):
                shard_public_packed_dir(
                    tampered_dir, "fast_core", "run-tamp-realsha", td_p / "s_realsha",
                    expected_pack_manifest_sha256=real_pub_sha,
                )

            # A pack omitting 'tiers' MUST be treated as non-public-only and rejected even with expected_pack_manifest_sha256!
            notiers_dir = td_p / "packed_notiers"
            arrs_nt = _make_mixed_public_and_private_packed(notiers_dir, n_public=5, n_private=0, seed=77)
            _write_packed_dir(notiers_dir, "fast_core", arrs_nt)
            pm_nt_fp = notiers_dir / "pack_manifest.json"
            pm_nt = json.loads(pm_nt_fp.read_text(encoding="utf-8"))
            del pm_nt["tiers"]
            pm_nt_fp.write_text(json.dumps(pm_nt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                shard_public_packed_dir(
                    notiers_dir, "fast_core", "run-notiers", td_p / "s_notiers",
                    expected_pack_manifest_sha256=_sha256_file(pm_nt_fp),
                )

            # Genuine strictly public-only pack pinned via CLI --expected-pack-sha256 MUST succeed!
            cli_pub_store = td_p / "cli_pub_pinned"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/distributed_eval.py"),
                    "shard",
                    "--packed-dir",
                    str(pub_dir),
                    "--expected-pack-sha256",
                    real_pub_sha,
                    "--slice",
                    "fast_core",
                    "--run-id",
                    "cli-pub-pinned-01",
                    "--out",
                    str(cli_pub_store),
                    "--shard-rows",
                    "5",
                    "--quorum-rate",
                    "1.0",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            pub_man = json.loads((cli_pub_store / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(pub_man["public_rows"], 5)
            self.assertEqual(pub_man["public_binding_source"], "pinned_public_only_pack")

            # 2. Simulate exact SQLite interleaved claim race:
            # Worker 4 reads open unit with cached quorum_required=3 BEFORE coordinator starts 2-of-3 resolution.
            # Coordinator executes Step 1 (quorum_required=2, ready=0) and Step 2 (reject outlier -> active=2).
            # Worker 4 then reads active=2 (< cached 3) and executes the atomic INSERT guarded by ready=1.
            sdir_race = td_p / "store_race"
            man_r = shard_public_packed_dir(
                packed_mix, "fast_core", "run-race", sdir_race,
                shard_rows=5, quorum_rate=1.0, public_pack_dir=pub_dir,
            )
            u0 = man_r["units"][0]
            tk, plp, tail, qlp, ct1 = _make_synthetic_gold_and_candidate(int(u0["n_scored_tokens"]), seed=1401)
            _, _, _, qlp_bad, ct1_bad = _make_synthetic_gold_and_candidate(
                int(u0["n_scored_tokens"]), seed=9996, kl_noise=2.2, top1_flip_prob=0.45, topk_ids=tk
            )
            gmeta = write_gold_ref(
                sdir_race, u0, teacher_dtype="bf16", teacher_model_id="bf16", teacher_revision="9" * 40,
                topk_ids=tk, topk_logprobs=plp, tail_mass=tail,
            )
            with DistributedEvalStore(td_p / "race.sqlite", sdir_race) as st:
                st.create_run(man_r, {0: gmeta}, trusted_public_pack_dir=pub_dir)
                l1 = st.claim_shard("run-race", 10, "w10", "rtx5090")
                l2 = st.claim_shard("run-race", 20, "w20", "rtx4090")
                assert l1 is not None and l2 is not None
                st.submit_shard(
                    l1["lease_id"], 10,
                    score_shard_against_gold(
                        sdir_race, man_r, u0, lease_id=l1["lease_id"], candidate_id="c1",
                        hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                    ),
                )
                st.submit_shard(
                    l2["lease_id"], 20,
                    score_shard_against_gold(
                        sdir_race, man_r, u0, lease_id=l2["lease_id"], candidate_id="c1",
                        hardware_class="rtx4090", engine_version="v1", cand_topk_logprobs=qlp_bad, cand_top1_ids=ct1_bad,
                    ),
                )
                self.assertEqual(st.verify_unit("run-race", 0)["state"], "split")
                l3 = st.claim_shard("run-race", 30, "w30", "rtx5090")
                assert l3 is not None
                st.submit_shard(
                    l3["lease_id"], 30,
                    score_shard_against_gold(
                        sdir_race, man_r, u0, lease_id=l3["lease_id"], candidate_id="c1",
                        hardware_class="rtx5090", engine_version="v1", cand_topk_logprobs=qlp, cand_top1_ids=ct1,
                    ),
                )

                # Step A (Worker 4 reads units BEFORE coordinator upsert -> caches quorum_required=3, ready=1).
                cached_unit = st.conn.execute(
                    "SELECT unit_id, quorum_required, state, ready FROM eval_units "
                    "WHERE run_id = 'run-race' AND step = 0 AND state = 'open' AND ready = 1"
                ).fetchone()
                self.assertEqual(int(cached_unit["quorum_required"]), 3)

                # Step B (Coordinator Step 1 + Step 2: upsert quorum_required=2, ready=0, then reject outlier l2).
                now_ms = 1_700_000_000_000
                st.conn.execute(
                    "UPDATE eval_units SET quorum_required = 2, ready = 0, updated_at = ? "
                    "WHERE run_id = 'run-race' AND step = 0 AND unit_id = 0",
                    (now_ms,),
                )
                st.conn.execute(
                    "UPDATE eval_leases SET state = 'rejected', verified_at = ?, reject_reason = 'quorum_outlier' "
                    "WHERE lease_id = ? AND state = 'submitted'",
                    (now_ms, l2["lease_id"]),
                )

                # Step C (Worker 4 sees 2 < cached 3, then runs atomic INSERT guarded by ready=1).
                active_cnt = int(
                    st.conn.execute(
                        "SELECT COUNT(*) FROM eval_leases WHERE run_id = 'run-race' AND step = 0 AND unit_id = 0 "
                        "AND state IN ('claimed', 'submitted', 'accepted')"
                    ).fetchone()[0]
                )
                self.assertLess(active_cnt, int(cached_unit["quorum_required"]))  # 2 < cached 3!
                cur_race = st.conn.execute(
                    """INSERT INTO eval_leases
                       (lease_id, run_id, step, unit_id, user_id, worker_id, hardware_class,
                        quorum_mode, state, request_id, claimed_at, expires_at)
                       SELECT 'ls_interleaved_4', 'run-race', 0, 0, 40, 'w40', 'rtx5090',
                              1, 'claimed', 'req-race-4', ?, ?
                       WHERE EXISTS (
                         SELECT 1 FROM eval_units
                         WHERE run_id = 'run-race' AND step = 0 AND unit_id = 0 AND state = 'open' AND ready = 1
                       )""",
                    (now_ms, now_ms + 3600_000),
                )
                # Interleaved claim MUST be blocked atomically by ready=0 (0 rows inserted)!
                self.assertEqual(cur_race.rowcount, 0)
                # And claim_shard() also returns None while ready=0.
                self.assertIsNone(st.claim_shard("run-race", 40, "w40", "rtx5090"))
                # Step D (Coordinator accepts the 2 agreeing leases -> unit transitions cleanly to done with 0 stray claims).
                res_done = st.verify_unit("run-race", 0)
                self.assertEqual(res_done["state"], "done")
                self.assertEqual(res_done["d1_unit_state"], "done")


if __name__ == "__main__":
    unittest.main()


def test_teacher_binding_and_store_isolation(tmp_path):
    import pytest
    packed, pub = _make_mixed_and_public(tmp_path, "identity", n_public=10)
    store = tmp_path/"store"
    man = shard_public_packed_dir(packed, "fast_core", "first", store, shard_rows=5,
                                  public_pack_dir=pub, quorum_rate=1.)
    metas = {}
    for i, u in enumerate(man["units"]):
        ids, lp, tail, _, _ = _make_synthetic_gold_and_candidate(u["n_scored_tokens"])
        metas[i] = write_gold_ref(store, u, teacher_model_id="teacher"+str(i),
                                  teacher_revision="a"*40, teacher_dtype="bf16",
                                  topk_ids=ids, topk_logprobs=lp, tail_mass=tail)
    before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="empty run store"):
        shard_public_packed_dir(packed, "fast_core", "second", store, public_pack_dir=pub)
    assert all(p.read_bytes() == raw for p, raw in before.items())
    with DistributedEvalStore(tmp_path/"db", store) as db:
        with pytest.raises(ValueError, match="teacher"):
            db.create_run(man, metas, trusted_public_pack_dir=pub)
        metas[1] = write_gold_ref(store, u, teacher_model_id="teacher0",
                                  teacher_revision="a"*40, teacher_dtype="bf16",
                                  topk_ids=ids, topk_logprobs=lp, tail_mass=tail)
        db.create_run(man, metas, trusted_public_pack_dir=pub)
        assert json.loads((store/"run_manifest.json").read_bytes())["teacher_binding"] == {
            "teacher_id": "teacher0", "teacher_revision": "a"*40, "teacher_dtype": "bf16",
            "tokenizer_hash": "d"*64, "topk_k": ids.shape[1]}
        for field in ("teacher_model_id", "teacher_revision", "teacher_dtype", "tokenizer_hash", "topk"):
            fp = store/"gold_refs/u00001.gold_meta.json"
            fp.write_text(json.dumps({**metas[1], field: "c"*64 if field != "topk" else 99}))
            with pytest.raises(ValueError):
                load_and_validate_gold_ref(store, u)


def test_tail_support_and_deep_logs(tmp_path):
    import pytest
    packed, pub = _make_mixed_and_public(tmp_path, "tail", n_public=1)
    store = tmp_path/"tail"
    man = shard_public_packed_dir(packed, "fast_core", "tail", store, public_pack_dir=pub)
    u = man["units"][0]
    n = u["n_scored_tokens"]
    def gold(p, log=None):
        write_gold_ref(store, u, teacher_model_id="t", teacher_revision="a"*40, teacher_dtype="bf16",
                       topk_ids=np.ones((n,1)), topk_logprobs=np.full((n,1), np.log(p)),
                       tail_mass=np.full(n, 1-p), tail_logprob=log)
    def score(p, log=None):
        return score_shard_against_gold(store, man, u, lease_id="l", candidate_id="c",
            hardware_class="cpu", engine_version="v", cand_top1_ids=np.ones(n, dtype=np.int32),
            cand_topk_logprobs=np.full((n,1), np.log(p)), cand_tail_logprob=log)["rows"][0]
    with pytest.raises(ValueError, match="tail_mass"):
        gold(.8, np.zeros(n))
    gold(.8)
    with pytest.raises(ValueError, match="Divergent"):
        score(1.)
    deep = np.full(n, -1000.)
    assert score(1., deep)["row_kl"] == pytest.approx(199.4996)
    # Sharp teacher (p_tail=0) with student q_tail>0 has finite forward KL and divergent diagnostic RKL (None)
    gold(1.)
    sharp_row = score(.8)
    assert sharp_row["row_kl"] == pytest.approx(float(-np.log(0.8)))
    assert sharp_row["row_rkl"] is None
    gold(1., deep)
    assert score(.8)["row_rkl"] == pytest.approx(199.4996)
    assert score(1.)["row_kl"] == 0.


def test_quorum_receipt(tmp_path):
    for rate, level in ((.15, "mixed"), (1., "quorum")):
        result = run_demo_e2e(tmp_path/level, quorum_rate=rate)
        for obj in (result, json.loads(Path(result["kl_json"]).read_text()),
                    json.loads(Path(result["leaderboard_json"]).read_text())["model_entry"]):
            assert obj["verification_level"] == level
            assert obj["unverified_kl_units"] == result["total_units"] - obj["quorum_verified_units"]
        assert obj["teacher_id"] == "demo-bf16-teacher" and obj["topk_k"] == 8


def test_r2_new_p0_1_lumped_kl_mask_and_tail_validation():
    import math
    import pytest
    from quant.kl_eval import distributed_eval as ce

    # 1) Deep finite logprob (-1000 -> prob=0.0) against -inf or shared -inf must NOT produce NaN/false divergence
    out1 = ce._lumped_kl(
        np.array([[1.0, 0.0]]),
        np.array([[0.0, -1000.0]]),
        np.array([0.0]),
        np.array([-np.inf]),
        np.array([[0.0, -np.inf]]),
        np.array([-np.inf]),
    )
    assert np.isfinite(out1).all() and out1[0] == pytest.approx(0.0)

    out2 = ce._lumped_kl(
        np.array([[1.0, 0.0]]),
        np.array([[0.0, -np.inf]]),
        np.array([0.0]),
        np.array([-np.inf]),
        np.array([[0.0, -np.inf]]),
        np.array([-np.inf]),
    )
    assert np.isfinite(out2).all() and out2[0] == pytest.approx(0.0)

    # 2) _normalize_topk_and_tail must validate tail_mass even when tail_logprob is None
    with pytest.raises(ValueError, match="tail_mass"):
        ce._normalize_topk_and_tail(
            np.array([[math.log(0.8)]]),
            tail_mass=np.array([0.9]),
            tail_logprob=None,
        )
    with pytest.raises(ValueError, match="tail_mass"):
        ce._normalize_topk_and_tail(
            np.array([[math.log(0.8)]]),
            tail_mass=np.array([-0.1]),
            tail_logprob=None,
        )


def test_r3_a2_explicit_neg_inf_and_rounded_head_indeterminate_tail(tmp_path):
    """R3-A2 (P1): accept explicit -inf zero tail, keep forward divergence fatal, and require explicit tail on rounded heads."""
    import pytest
    from quant.kl_eval import distributed_eval as ce

    def _run_case(p, q, t, qt):
        d = tmp_path / f"case_{t}_{qt}_{len(list(tmp_path.iterdir()))}"
        mix, pub = _make_mixed_and_public(d, "r3a2", n_public=10, n_private=10)
        s = d / "store"
        m = ce.shard_public_packed_dir(mix, "fast_core", "run-r3a2", s, shard_rows=5, quorum_rate=0.15, public_pack_dir=pub)
        u = m["units"][0]
        n = u["n_scored_tokens"]
        ids = np.tile([1, 2], (n, 1))
        P = np.tile(np.log(p), (n, 1)).astype("f")
        ce.write_gold_ref(
            s, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="b" * 40,
            topk_ids=ids, topk_logprobs=P, tail_mass=np.full(n, t),
        )
        return ce.score_shard_against_gold(
            s, m, u, lease_id="l", candidate_id="c", hardware_class="h", engine_version="v",
            cand_topk_logprobs=np.tile(np.log(q), (n, 1)).astype("f"), cand_top1_ids=ids[:, 0],
            cand_tail_logprob=None if qt is None else np.full(n, qt),
        )["rows"][0]

    # Explicit -inf zero tail matches exact zero gold tail cleanly
    row_zero = _run_case([0.6, 0.4], [0.6, 0.4], 0.0, -np.inf)
    assert row_zero["row_kl"] == pytest.approx(0.0)
    assert row_zero["row_rkl"] == pytest.approx(0.0)

    # Explicit -inf zero tail against positive gold tail stays fatal forward divergence
    with pytest.raises(ValueError, match="Divergent"):
        _run_case([0.55, 0.449999999], [0.55, 0.449999999], 1e-9, -np.inf)

    # Rounded FP32 head with omitted tail fails with actionable indeterminate-tail error (not proven-zero divergence)
    with pytest.raises(ValueError, match="Indeterminate candidate tail.*cand_tail_logprob"):
        _run_case([0.55, 0.449999999], [0.55, 0.449999999], 1e-9, None)

    # Supplying explicit log(1e-9) tail scores near zero cleanly
    row_ok = _run_case([0.55, 0.449999999], [0.55, 0.449999999], 1e-9, np.log(1e-9))
    assert row_ok["row_kl"] < 1e-12
    assert row_ok["row_rkl"] == pytest.approx(0.0)


def test_r4_a6_distributed_eval_rejects_forged_pos_buckets(tmp_path):
    """R3-A6 (P2): DistributedEval _load_verified_packed_slice rejects forged or out-of-range pos_buckets."""
    import pytest
    from quant.kl_eval import distributed_eval as ce, pack_corpus as pc

    mix, pub = _make_mixed_and_public(tmp_path, "r4a6", n_public=10, n_private=10)
    for pd_dir in (mix, pub):
        pb_p = pd_dir / "fast_core_pos_buckets.npy"
        pb = np.load(pb_p)
        np.save(pb_p, np.tile(np.arange(pb.shape[1]) % 4, (pb.shape[0], 1)).astype(np.int8))
        mf_p = pd_dir / "pack_manifest.json"
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        mf["files"]["fast_core"]["fast_core_pos_buckets.npy"]["sha256"] = pc.sha256_file(pb_p)
        mf["files"]["fast_core"]["fast_core_pos_buckets.npy"]["bytes"] = pb_p.stat().st_size
        mf_p.write_text(json.dumps(mf), encoding="utf-8")

    with pytest.raises(ValueError, match="pos_buckets"):
        ce.shard_public_packed_dir(
            mix, "fast_core", "run-r4a6", tmp_path / "store", shard_rows=5, quorum_rate=0.15, public_pack_dir=pub
        )


def test_r5_a3_distributed_eval_flip_regret_and_hard_flip_match_logit_metrics_and_tail_bounds(tmp_path):
    """R4-A3 (P2): DistributedEval FlipRegret/HardFlip use probability differences (>0.5) matching logit_metrics and distinguish unknown tails."""
    import pytest
    import torch
    from quant.kl_eval import distributed_eval as ce
    from quant.kl_eval.logit_metrics import score_logit_chunk

    def _score_case(p, q, p_tail, q_tail_lp, cand_top1_val):
        d = tmp_path / f"r5a3_{len(list(tmp_path.iterdir()))}"
        mix, pub = _make_mixed_and_public(d, "r5a3", n_public=10, n_private=10)
        s = d / "store"
        m = ce.shard_public_packed_dir(mix, "fast_core", "run-r5a3", s, shard_rows=5, quorum_rate=0.15, public_pack_dir=pub)
        u = m["units"][0]
        n = u["n_scored_tokens"]
        ids = np.tile([1, 2], (n, 1)).astype(np.int32)
        ce.write_gold_ref(
            s, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="a" * 40,
            topk_ids=ids, topk_logprobs=np.tile(np.log(p), (n, 1)).astype("f"),
            tail_mass=np.full(n, p_tail, dtype=np.float32),
        )
        return ce.score_shard_against_gold(
            s, m, u, lease_id="l", candidate_id="c", hardware_class="h", engine_version="v",
            cand_topk_logprobs=np.tile(np.log(q), (n, 1)).astype("f"),
            cand_top1_ids=np.full(n, cand_top1_val, dtype=np.int32),
            cand_tail_logprob=None if q_tail_lp is None else np.full(n, q_tail_lp, dtype=np.float64),
        )["rows"][0]

    # 1) Exact match to logit_metrics.score_logit_chunk on known IDs (p=[0.65, 0.35], q=[0.25, 0.75], zero tail)
    row = _score_case([0.65, 0.35], [0.25, 0.75], 0.0, -np.inf, 2)
    ref = score_logit_chunk(
        torch.tensor([np.log([0.65, 0.35]).tolist()]),
        torch.tensor([np.log([0.25, 0.75]).tolist()]),
    )
    assert row["row_kl"] == pytest.approx(ref["kl"].item(), abs=1e-6)
    assert row["row_flip_regret"] == pytest.approx(ref["flip_regret"].item(), abs=1e-6)
    assert row["row_flip_regret"] == pytest.approx(0.30, abs=1e-6)
    assert row["row_flip_regret_upper_bound"] == pytest.approx(0.30, abs=1e-6)
    assert row["row_flip_regret_exact"] is True
    assert row["row_flip_regret_unknown_tail_tokens"] == 0
    assert row["row_hard_flip"] == 0.0
    assert row["row_hard_flip_exact"] is True

    # 2) Strict > 0.5 threshold for HardFlip@0.5 (boundary 0.50 -> 0.0; 0.52 -> 1.0)
    row_eq = _score_case([0.75, 0.25], [0.25, 0.75], 0.0, -np.inf, 2)
    assert row_eq["row_flip_regret"] == pytest.approx(0.50, abs=1e-6)
    assert row_eq["row_hard_flip"] == 0.0
    row_gt = _score_case([0.76, 0.24], [0.25, 0.75], 0.0, -np.inf, 2)
    assert row_gt["row_flip_regret"] == pytest.approx(0.52, abs=1e-6)
    assert row_gt["row_hard_flip"] == 1.0

    # 3) Unknown tail candidate ID with positive teacher tail explicitly distinguishes bounds
    row_unk = _score_case([0.55, 0.35], [0.20, 0.20], 0.10, float(np.log(0.60)), 999)
    assert row_unk["row_flip_regret"] == pytest.approx(0.45, abs=1e-3)
    assert row_unk["row_flip_regret_upper_bound"] == pytest.approx(0.55, abs=1e-3)
    assert row_unk["row_flip_regret_exact"] is False
    assert row_unk["row_flip_regret_unknown_tail_tokens"] == row_unk["n_scored_tokens"]
    assert row_unk["row_hard_flip"] == 0.0
    assert row_unk["row_hard_flip_upper_bound"] == 1.0
    assert row_unk["row_hard_flip_exact"] is False


def test_r5_a4_distributed_eval_rejects_impossible_cand_top1_and_allows_ties(tmp_path):
    """R4-A4 (P2): score_shard_against_gold rejects impossible cand_top1_ids against candidate probs & tail bound, while allowing ties."""
    import pytest
    from quant.kl_eval import distributed_eval as ce

    def _run_argmax(p, q, p_tail, q_tail_lp, cand_top1_val):
        d = tmp_path / f"r5a4_{len(list(tmp_path.iterdir()))}"
        mix, pub = _make_mixed_and_public(d, "r5a4", n_public=10, n_private=10)
        s = d / "store"
        m = ce.shard_public_packed_dir(mix, "fast_core", "run-r5a4", s, shard_rows=5, quorum_rate=0.15, public_pack_dir=pub)
        u = m["units"][0]
        n = u["n_scored_tokens"]
        ids = np.tile([1, 2], (n, 1)).astype(np.int32)
        ce.write_gold_ref(
            s, u, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="a" * 40,
            topk_ids=ids, topk_logprobs=np.tile(np.log(p), (n, 1)).astype("f"),
            tail_mass=np.full(n, p_tail, dtype=np.float32),
        )
        return ce.score_shard_against_gold(
            s, m, u, lease_id="l", candidate_id="c", hardware_class="h", engine_version="v",
            cand_topk_logprobs=np.tile(np.log(q), (n, 1)).astype("f"),
            cand_top1_ids=np.full(n, cand_top1_val, dtype=np.int32),
            cand_tail_logprob=None if q_tail_lp is None else np.full(n, q_tail_lp, dtype=np.float64),
        )["rows"][0]

    # Impossible in-top-K argmax (claiming 0.25 token when 0.75 token is in top-K) -> rejected
    with pytest.raises(ValueError, match="impossible cand_top1_ids"):
        _run_argmax([0.65, 0.35], [0.25, 0.75], 0.0, -np.inf, 1)

    # Exact tie in top-K ([0.5, 0.5]) -> BOTH token 1 and token 2 accepted
    r_tie1 = _run_argmax([0.65, 0.35], [0.50, 0.50], 0.0, -np.inf, 1)
    r_tie2 = _run_argmax([0.65, 0.35], [0.50, 0.50], 0.0, -np.inf, 2)
    assert r_tie1["top1_match_rate"] == 1.0
    assert r_tie2["top1_match_rate"] == 0.0

    # Impossible out-of-top-K argmax (q_tail=0.35 < max_topk=0.40) -> rejected
    with pytest.raises(ValueError, match="impossible cand_top1_ids"):
        _run_argmax([0.50, 0.40], [0.40, 0.25], 0.10, float(np.log(0.35)), 999)

    # Valid out-of-top-K argmax (q_tail=0.50 >= max_topk=0.30) -> accepted
    r_tail_ok = _run_argmax([0.50, 0.40], [0.30, 0.20], 0.10, float(np.log(0.50)), 999)
    assert r_tail_ok["top1_match_rate"] == 0.0

    # R5-P2-2: Reject float truncation, bool, and int64 overflow in cand_top1_ids before int32 cast
    d_dt = tmp_path / "r5_p2_2_dtypes"
    mix_dt, pub_dt = _make_mixed_and_public(d_dt, "r5dt", n_public=10, n_private=10)
    s_dt = d_dt / "store"
    m_dt = ce.shard_public_packed_dir(mix_dt, "fast_core", "run-r5dt", s_dt, shard_rows=5, quorum_rate=0.15, public_pack_dir=pub_dt)
    u_dt = m_dt["units"][0]
    n_dt = u_dt["n_scored_tokens"]
    ids_dt = np.tile([1, 2], (n_dt, 1)).astype(np.int32)
    ce.write_gold_ref(
        s_dt, u_dt, teacher_dtype="bf16", teacher_model_id="bf16-ref", teacher_revision="a" * 40,
        topk_ids=ids_dt, topk_logprobs=np.tile(np.log([0.65, 0.35]), (n_dt, 1)).astype("f"),
        tail_mass=np.zeros(n_dt, dtype=np.float32),
    )
    q_dt = np.tile(np.log([0.25, 0.75]), (n_dt, 1)).astype("f")
    t_dt = np.full(n_dt, -np.inf, dtype=np.float64)
    for bad_ids in (
        np.full(n_dt, 2.7, dtype=np.float64),
        np.ones(n_dt, dtype=np.bool_),
        np.full(n_dt, (1 << 32) + 2, dtype=np.int64),
    ):
        with pytest.raises(ValueError, match="cand_top1_ids"):
            ce.score_shard_against_gold(
                s_dt, m_dt, u_dt, lease_id="l", candidate_id="c", hardware_class="h", engine_version="v",
                cand_topk_logprobs=q_dt, cand_top1_ids=bad_ids, cand_tail_logprob=t_dt,
            )
