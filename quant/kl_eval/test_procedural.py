#!/usr/bin/env python3
"""CPU-only unit and dual-tokenizer verification tests for QuantMark Layer 2 (branding + procedural --seed).

Runs cleanly under both `pytest` and `python3 -m unittest`.
"""
from __future__ import annotations

import json
import os
import re
import shutil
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

from quant.kl_eval.compare_kl import _load_kl_input, compare_paired_rows
from quant.kl_eval.decontam import check_internal_disjointness, token_id_16grams
from quant.kl_eval.pack_corpus import load_and_validate_corpus, pack_long_32k_slice, pack_standard_slice
from quant.kl_eval.procedural import (
    _generate_one_case,
    export_prompts,
    generate_procedural_suite,
    import_continuations,
    load_procedural_suite,
    write_procedural_suite,
)
from quant.kl_eval.schema import (
    POS_BUCKET_NAMES,
    PROCEDURAL_CATEGORIES,
    PROCEDURAL_CATEGORY_TO_DOMAIN,
    PROCEDURAL_SOURCE_DATASET,
    SUITE_NAME,
    SUITE_PILLARS,
    SUITE_TIERS,
    procedural_seed_revision,
    validate_procedural_record,
    validate_record,
)
from quant.kl_eval.test_kl_eval import FakeChatTokenizer


class TestQuantMarkBrandingAndSchema(unittest.TestCase):
    def test_branding_constants(self) -> None:
        self.assertEqual(SUITE_NAME, "QuantMark")
        self.assertEqual(SUITE_PILLARS, {"speed": "RealMark", "quality": "QuantMark", "real_world": "BusinessMark"})
        self.assertEqual(SUITE_TIERS["light"], "QuantMark Light")
        self.assertEqual(SUITE_TIERS["full"], "QuantMark Full")
        self.assertEqual(SUITE_TIERS["procedural"], "QuantMark Procedural")
        self.assertEqual(len(PROCEDURAL_CATEGORIES), 5)
        self.assertEqual(len(set(PROCEDURAL_CATEGORY_TO_DOMAIN.values())), 5)

    def test_procedural_record_isolated_from_real_text_validator(self) -> None:
        slices = generate_procedural_suite(42, cases_per_category=2, long_32k_cases=0)
        rec = slices["fast_core"][0]
        # Default validate_record() MUST reject procedural records so they cannot be smuggled into real-text shards.
        real_errs = validate_record(rec)
        self.assertTrue(any("unregistered source pin" in e for e in real_errs), f"Expected rejection: {real_errs}")

        # Explicit procedural validation MUST pass.
        self.assertEqual(validate_procedural_record(rec), [])
        self.assertEqual(validate_record(rec, allow_procedural=True), [])

        # Tampering checks fail closed.
        self.assertTrue(validate_procedural_record(dict(rec, source_revision=procedural_seed_revision(999))))
        self.assertTrue(validate_procedural_record(dict(rec, domain="prose")))
        self.assertTrue(validate_procedural_record(dict(rec, source_license="MIT")))
        self.assertTrue(validate_procedural_record(dict(rec, source_row_ref="seed:999:fast_core:agentic_tools:0")))
        self.assertTrue(validate_procedural_record(dict(rec, procedural_seed=-1)))
        self.assertTrue(validate_procedural_record(dict(rec, procedural_seed=True)))
        self.assertTrue(validate_procedural_record(dict(rec, source_dataset="someone/forged")))
        with self.assertRaises(ValueError):
            procedural_seed_revision(-5)
        with self.assertRaises(ValueError):
            procedural_seed_revision(True)  # type: ignore[arg-type]

    def test_frozen_proc_v1_exact_parity_seed_20261216(self) -> None:
        """Frozen quantmark-proc-v1 generator MUST match bc9f38c verbatim (200/200 fast_core + 2/2 long_32k)."""
        import hashlib

        suite = generate_procedural_suite(20261216)
        self.assertEqual(len(suite["fast_core"]), 200)
        self.assertEqual(len(suite["full_extension"]), 0)
        self.assertEqual(len(suite["long_32k"]), 2)
        expected_digests = {
            "fast_core": "052cfd9cc9b7fbee101b4b89c09b1960aa6d0eb5ea760d5d9fc9694c2bd96e2e",
            "full_extension": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
            "long_32k": "6a4d27ca859b52b0868b13816e0df7868e77d1b4f367c8f0e102aac05876418a",
        }
        for sk, exp_sha in expected_digests.items():
            got_sha = hashlib.sha256(json.dumps(suite[sk], sort_keys=True).encode("utf-8")).hexdigest()
            self.assertEqual(got_sha, exp_sha, f"Frozen quantmark-proc-v1 drift detected in {sk}")
        # Ensure all generated records still validate cleanly and bind to seed 20261216 revision.
        exp_rev = procedural_seed_revision(20261216)
        for rec in suite["fast_core"] + suite["long_32k"]:
            self.assertEqual(rec["source_revision"], exp_rev)
            self.assertEqual(validate_procedural_record(rec), [])


class TestProceduralDeterminismAndDisjointness(unittest.TestCase):
    def test_same_seed_byte_identical_across_pythonhashseed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for tag, hseed in (("run_a", "1"), ("run_b", "987654321")):
                env = dict(os.environ, PYTHONHASHSEED=hseed)
                r = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "quant/kl_eval/procedural.py"),
                        "--seed",
                        "101",
                        "--cases-per-category",
                        "8",
                        "--long-32k-cases",
                        "1",
                        "--long-target-chars",
                        "6000",
                        "--out",
                        str(td_p / tag),
                        "--export-prompts",
                        str(td_p / f"{tag}_prompts.jsonl"),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=True,
                )
                self.assertIn("seed=101", r.stdout)

            for fn in ("fast_core.jsonl", "full_extension.jsonl", "long_32k.jsonl", "manifest.json"):
                self.assertEqual(
                    (td_p / "run_a/public" / fn).read_bytes(),
                    (td_p / "run_b/public" / fn).read_bytes(),
                    f"Non-deterministic output file: {fn}",
                )
            self.assertEqual(
                (td_p / "run_a_prompts.jsonl").read_bytes(),
                (td_p / "run_b_prompts.jsonl").read_bytes(),
            )

    def test_distinct_seeds_zero_overlap_and_full_category_coverage(self) -> None:
        groups: dict[str, list[dict[str, Any]]] = {}
        for s in (1, 2, 101, 202, 424242, 99999):
            sl = generate_procedural_suite(s, cases_per_category=10, ext_cases_per_category=2, long_32k_cases=1, long_target_chars=6000)
            recs = [r for v in sl.values() for r in v]
            for r in recs:
                self.assertEqual(validate_procedural_record(r), [])
            groups[f"seed_{s}"] = recs

        disj = check_internal_disjointness(groups, n=16, strip_fixed_templates=False)
        self.assertTrue(disj["passed"], f"Cross-seed or within-seed lexical 16-gram overlap: {disj}")
        self.assertEqual(disj["total_leaks"], 0)

        # Verify all 5 categories, 5 code diff languages, both agentic regimes, and all 4 math/logic variants.
        sample_recs = groups["seed_101"]
        cats = {r["procedural_category"] for r in sample_recs}
        self.assertEqual(cats, set(PROCEDURAL_CATEGORIES))
        code_langs = {r["lang"] for r in sample_recs if r["procedural_category"] == "code_diff"}
        self.assertEqual(code_langs, {"python", "rust", "typescript", "go", "c++"})
        agentic_subs = {r["sub_domain"] for r in sample_recs if r["procedural_category"] == "agentic_tools"}
        self.assertEqual(agentic_subs, {"proc_agentic_multistep", "proc_agentic_abstention"})
        math_subs = {r["sub_domain"] for r in sample_recs if r["procedural_category"] == "math_logic"}
        self.assertEqual(
            math_subs,
            {"proc_math_modular_crt", "proc_math_linear_system", "proc_math_recurrence", "proc_logic_constraints"},
        )

    def test_generated_code_diffs_have_valid_hunks_and_parse_with_git_apply(self) -> None:
        hunk_re = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@$")
        git_bin = shutil.which("git")
        checked = 0
        for seed in (101, 202, 424242):
            sl = generate_procedural_suite(seed, cases_per_category=40, long_32k_cases=0)
            for rec in sl["fast_core"]:
                if rec["procedural_category"] != "code_diff":
                    continue
                content = rec["messages"][-1]["content"]
                self.assertTrue(content.startswith("```diff\n") and content.endswith("\n```"))
                patch = content[len("```diff\n") : -len("```")]
                lines = patch.splitlines()
                # Pure-Python unified diff hunk count verification
                hunks_found = 0
                i = 0
                while i < len(lines):
                    m = hunk_re.match(lines[i])
                    if m:
                        hunks_found += 1
                        exp_old, exp_new = int(m.group(2)), int(m.group(4))
                        got_old = got_new = 0
                        i += 1
                        while i < len(lines) and not lines[i].startswith(("diff --git ", "--- ", "+++ ", "@@ ")):
                            prefix = lines[i][0] if lines[i] else ""
                            self.assertIn(prefix, (" ", "-", "+"), f"{rec['id']}: bad diff line {lines[i]!r}")
                            if prefix in (" ", "-"):
                                got_old += 1
                            if prefix in (" ", "+"):
                                got_new += 1
                            i += 1
                        self.assertEqual((got_old, got_new), (exp_old, exp_new), f"{rec['id']}: hunk mismatch")
                    else:
                        i += 1
                self.assertEqual(hunks_found, 2, f"{rec['id']}: expected 2 file hunks")
                if git_bin:
                    with tempfile.TemporaryDirectory() as git_td:
                        git_env = dict(os.environ, GIT_DIR=os.devnull)
                        proc = subprocess.run(
                            [git_bin, "apply", "--numstat", "-"],
                            input=patch,
                            text=True,
                            capture_output=True,
                            cwd=git_td,
                            env=git_env,
                        )
                    self.assertEqual(proc.returncode, 0, f"{rec['id']} failed git apply --numstat: {proc.stderr}")
                    self.assertEqual(len(proc.stdout.strip().splitlines()), 2, f"{rec['id']} numstat: {proc.stdout}")
                checked += 1
        self.assertEqual(checked, 120)

    def test_generated_linear_systems_strictly_nonsingular_and_unique_across_many_seeds(self) -> None:
        checked = 0
        for seed in [101, 202, 424242, 99999] + list(range(1, 101)):
            for idx in range(1, 40, 4):
                rec = _generate_one_case(seed, "fast_core", "math_logic", idx, 0, long_target_chars=6000)
                self.assertEqual(rec["sub_domain"], "proc_math_linear_system")
                rows = rec["messages"][1]["content"].splitlines()
                a1, b1, c1 = [int(v) for v in re.findall(r"(\d+)\*", rows[1])]
                a2, b2, c2 = [int(v) for v in re.findall(r"(\d+)\*", rows[2])]
                det = a1 * (b2 - c2) - b1 * (a2 - c2) + c1 * (a2 - b2)
                self.assertNotEqual(det, 0, f"Singular system at seed={seed} idx={idx}: {[a1,b1,c1]} {[a2,b2,c2]}")
                checked += 1
        self.assertGreaterEqual(checked, 1000)


class TestProceduralPackingAndCompare(unittest.TestCase):
    def test_explicit_sampled_coverage_and_standard_only_macro(self):
        from quant.kl_eval.emit_scores import build_bound_score_payload, summarize_score_payload
        from quant.kl_eval.test_kl_eval import _make_synth_packed_dir

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            generated = generate_procedural_suite(42, cases_per_category=40, ext_cases_per_category=3,
                                                  long_32k_cases=2, long_target_chars=6000)
            raw = write_procedural_suite(root, 42, generated)
            counts = {"fast_core": 200, "full_extension": 15, "long_32k": 2}
            self.assertEqual(raw["generated_cases_by_slice"], counts)
            _, stats = pack_standard_slice(generated["fast_core"], FakeChatTokenizer(), 2, 2048, 7)
            self.assertEqual(stats["source_docs"], 200)
            self.assertEqual(stats["doc_token_length_dist"]["docs_packed"], 35)
            pack = _make_synth_packed_dir(root/"pack", n_fast=35, n_ext=10, n_long=2)
            fp = pack/"pack_manifest.json"
            man = json.loads(fp.read_text())
            man["generated_cases_by_slice"] = counts
            fp.write_text(json.dumps(man))
            arrays = {"fast_core": np.full((35, 31), .02), "long_32k": np.ones((2, 127))}
            for slices in (("fast_core",), ("fast_core", "long_32k")):
                payload = build_bound_score_payload(pack, arrays, slices=slices)
                result = summarize_score_payload(payload, is_procedural=True, n_boot=20)
                coverage = result["procedural_coverage"]
                self.assertEqual(coverage["fast_core"]["scored"], 35)
                self.assertEqual(coverage["fast_core"]["generated"], 200)
                self.assertEqual(coverage["full_extension"]["omitted"], 15)
                self.assertEqual(coverage["long_32k"]["omitted"], 0 if len(slices) == 2 else 2)
                self.assertEqual(result["macro_procedural_scope"], "standard_only")
                self.assertAlmostEqual(result["macro_procedural_kl"], .02)
                if len(slices) == 2:
                    self.assertGreater(result["weighted_mean_kl"], .02)

    def test_offline_pack_masks_zero_token_overlap_and_compare_kl(self) -> None:
        tok = FakeChatTokenizer()
        s101 = generate_procedural_suite(101, cases_per_category=12, long_32k_cases=1, long_target_chars=16_000)
        s202 = generate_procedural_suite(202, cases_per_category=12, long_32k_cases=1, long_target_chars=16_000)

        a101, st101 = pack_standard_slice(s101["fast_core"], tok, eos_id=2, seq_len=512, rows_per_domain_tier=3)
        a202, _ = pack_standard_slice(s202["fast_core"], tok, eos_id=2, seq_len=512, rows_per_domain_tier=3)

        self.assertEqual(set(st101["by_domain"].keys()), set(PROCEDURAL_CATEGORY_TO_DOMAIN.values()))
        self.assertFalse(bool(np.any(a101["score_mask"] & ~a101["valid_mask"])))
        self.assertTrue(bool(np.all(a101["score_mask"].sum(axis=1) > 0)))

        # Offline token-ID 16-gram 0-overlap between seed=101 and seed=202
        ngs101 = token_id_16grams(a101["ids"], n=16, valid_mask=a101["score_mask"])
        ngs202 = token_id_16grams(a202["ids"], n=16, valid_mask=a202["score_mask"])
        self.assertGreater(len(ngs101), 0)
        self.assertEqual(len(ngs101 & ngs202), 0)

        # Long-context packing with smaller seq for offline speed
        l_arrs, _ = pack_long_32k_slice(s101["long_32k"], tok, long_seq=1024)
        self.assertEqual(l_arrs["ids"].shape, (1, 1024))
        self.assertFalse(bool(np.any(l_arrs["score_mask"] & ~l_arrs["valid_mask"])))
        self.assertGreater(int(l_arrs["score_mask"].sum()), 0)

        # End-to-end compare_kl.py integration via NPZ
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sm = a101["score_mask"]
            dom = a101["domain_ids"]
            tier = a101["tier_ids"]
            pb = a101["pos_buckets"]
            rng = np.random.default_rng(123)
            base_kl = rng.uniform(0.06, 0.14, size=sm.shape)
            cand_pass = base_kl * 0.90
            cand_reg = base_kl.copy()
            # Regress ONLY one procedural category (code_diff -> code)
            code_dom = [k for k, v in PROCEDURAL_CATEGORY_TO_DOMAIN.items() if k == "code_diff"]
            self.assertEqual(len(code_dom), 1)
            cand_reg[dom == 2] = base_kl[dom == 2] * 1.35

            np.savez(td_p / "base.npz", kl_per_pos=base_kl, score_mask=sm, domain_ids=dom, tier_ids=tier, pos_buckets=pb)
            np.savez(td_p / "pass.npz", kl_per_pos=cand_pass, score_mask=sm, domain_ids=dom, tier_ids=tier, pos_buckets=pb)
            np.savez(td_p / "reg.npz", kl_per_pos=cand_reg, score_mask=sm, domain_ids=dom, tier_ids=tier, pos_buckets=pb)

            b = _load_kl_input(td_p / "base.npz")
            p = _load_kl_input(td_p / "pass.npz")
            r = _load_kl_input(td_p / "reg.npz")

            res_pass = compare_paired_rows(
                baseline_row_kl=np.asarray(b["row_kl"]),
                candidate_row_kl=np.asarray(p["row_kl"]),
                row_domains=b["row_domains"],
                row_tokens=np.asarray(b["row_tokens"]),
                row_tiers=b["row_tiers"],
                n_boot=500,
                seed=101,
            )
            self.assertEqual(res_pass["verdict"], "PASS")
            self.assertEqual(set(res_pass["by_domain"].keys()), set(PROCEDURAL_CATEGORY_TO_DOMAIN.values()))

            res_reg = compare_paired_rows(
                baseline_row_kl=np.asarray(b["row_kl"]),
                candidate_row_kl=np.asarray(r["row_kl"]),
                row_domains=b["row_domains"],
                row_tokens=np.asarray(b["row_tokens"]),
                row_tiers=b["row_tiers"],
                n_boot=500,
                seed=101,
            )
            self.assertEqual(res_reg["verdict"], "REJECT")
            self.assertTrue(any(x["scope"] == "domain:code" for x in res_reg["regressions"]))


class TestBF16ContinuationHook(unittest.TestCase):
    def test_duplicate_imported_continuations_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = generate_procedural_suite(77, cases_per_category=1, long_32k_cases=0)
            write_procedural_suite(root, 77, cases)
            fp = root / "answers.jsonl"
            fp.write_text("".join(json.dumps({"id": r["id"], "assistant_content": "same " * 60})
                                  + "\n" for r in cases["fast_core"]))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                import_continuations(root, fp, root / "out")
            self.assertFalse((root / "out").exists())

    def test_export_and_import_continuations_full_partial_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_dir = td_p / "seed_77"
            slices = generate_procedural_suite(77, cases_per_category=2, long_32k_cases=0)
            write_procedural_suite(src_dir, 77, slices)

            prompts_fp = td_p / "prompts.jsonl"
            exp = export_prompts(slices, prompts_fp)
            self.assertEqual(exp["exported"], 10)
            prompt_rows = [json.loads(line) for line in prompts_fp.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(prompt_rows), 10)
            for row in prompt_rows:
                self.assertEqual(row["reference_assistant"]["role"], "assistant")
                self.assertGreaterEqual(len(row["prompt_messages"]), 2)
                self.assertNotEqual(row["prompt_messages"][-1]["role"], "assistant")

            # Build complete BF16 continuations JSONL and import cleanly.
            cont_fp = td_p / "bf16_full.jsonl"
            with open(cont_fp, "w", encoding="utf-8") as f:
                for i, row in enumerate(prompt_rows):
                    f.write(
                        json.dumps({
                            "id": row["id"],
                            "reasoning_content": f"BF16 step trace {i} for {row['id']}",
                            "assistant_content": f"BF16 verified continuation payload {i} for {row['id']}.",
                            "model_id": "bf16-ref-test",
                        })
                        + "\n"
                    )

            out_full = td_p / "seed_77_bf16"
            man = import_continuations(src_dir, cont_fp, out_full, allow_partial=False)
            self.assertEqual(man["continuations"]["replaced_records"], 10)
            self.assertEqual(man["continuations"]["model_ids"], ["bf16-ref-test"])

            loaded_seed, loaded_slices = load_procedural_suite(out_full)
            self.assertEqual(loaded_seed, 77)
            for rec in loaded_slices["fast_core"]:
                self.assertEqual(validate_procedural_record(rec), [])
                self.assertEqual(rec["procedural_meta"]["continuation_source"], "bf16_model_generated")
                self.assertIn("BF16 verified continuation payload", rec["messages"][-1]["content"])

            # Verify imported BF16 suite packs cleanly with assistant score_mask.
            tok = FakeChatTokenizer()
            arrs, _ = pack_standard_slice(loaded_slices["fast_core"], tok, eos_id=2, seq_len=512, rows_per_domain_tier=2)
            self.assertFalse(bool(np.any(arrs["score_mask"] & ~arrs["valid_mask"])))
            self.assertTrue(bool(np.all(arrs["score_mask"].sum(axis=1) > 0)))

            # Partial import fails closed unless allow_partial=True.
            partial_fp = td_p / "bf16_partial.jsonl"
            partial_fp.write_text(
                json.dumps({"id": prompt_rows[0]["id"], "assistant_content": "Partial BF16 answer."}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                import_continuations(src_dir, partial_fp, td_p / "fail_partial", allow_partial=False)
            man_part = import_continuations(src_dir, partial_fp, td_p / "ok_partial", allow_partial=True)
            self.assertEqual(man_part["continuations"]["replaced_records"], 1)

            # Unknown ID, duplicate ID, and empty content all fail closed.
            bad_unknown = td_p / "bad_unknown.jsonl"
            bad_unknown.write_text(json.dumps({"id": "nonexistent", "assistant_content": "x"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                import_continuations(src_dir, bad_unknown, td_p / "fail_u", allow_partial=True)

            bad_empty = td_p / "bad_empty.jsonl"
            bad_empty.write_text(json.dumps({"id": prompt_rows[0]["id"], "assistant_content": "   "}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                import_continuations(src_dir, bad_empty, td_p / "fail_e", allow_partial=True)

            # Long-32k records MUST be excluded from default export, rejected on explicit export,
            # rejected on import_continuations, and preserved untouched when standard continuations are imported.
            src_with_long = td_p / "seed_77_long"
            slices_long = generate_procedural_suite(77, cases_per_category=2, long_32k_cases=1, long_target_chars=6000)
            write_procedural_suite(src_with_long, 77, slices_long)
            long_id = slices_long["long_32k"][0]["id"]

            exp_long = export_prompts(slices_long, td_p / "prompts_std_only.jsonl")
            self.assertEqual(exp_long["exported"], 10)
            self.assertEqual(exp_long["excluded_slices"], {"long_32k": 1})
            with self.assertRaises(ValueError):
                export_prompts(slices_long, td_p / "prompts_fail_long.jsonl", include_slices=("long_32k",))

            bad_long_cont = td_p / "bad_long_cont.jsonl"
            bad_long_cont.write_text(
                json.dumps({"id": long_id, "assistant_content": "MOCK LONG REPLACEMENT"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                import_continuations(src_with_long, bad_long_cont, td_p / "fail_long_imp", allow_partial=True)

            # Importing valid standard continuations mutates packed fast_core tensors while preserving long_32k.
            out_std_bf16 = td_p / "seed_77_long_bf16"
            man_std = import_continuations(src_with_long, cont_fp, out_std_bf16, allow_partial=False)
            self.assertEqual(man_std["continuations"]["replaced_records"], 10)
            self.assertEqual(man_std["continuations"]["eligible_records"], 10)
            self.assertEqual(man_std["continuations"]["untouched_long_32k_records"], 1)
            _, bf_slices = load_procedural_suite(out_std_bf16)
            arrs_orig, _ = pack_standard_slice(slices_long["fast_core"], tok, eos_id=2, seq_len=512, rows_per_domain_tier=2)
            arrs_bf, _ = pack_standard_slice(bf_slices["fast_core"], tok, eos_id=2, seq_len=512, rows_per_domain_tier=2)
            self.assertFalse(np.array_equal(arrs_orig["ids"], arrs_bf["ids"]))
            self.assertEqual(bf_slices["long_32k"][0]["sha256"], slices_long["long_32k"][0]["sha256"])

    def test_load_and_pack_fail_closed_on_corrupt_revision_manifest_and_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "clean"
            slices = generate_procedural_suite(101, cases_per_category=2, long_32k_cases=0)
            write_procedural_suite(src, 101, slices)

            # 1. Tampered all-zero source_revision (even if manifest.json hash is left stale OR recomputed) MUST fail
            bad_rev = td_p / "bad_rev"
            shutil.copytree(src, bad_rev)
            fc_fp = bad_rev / "public" / "fast_core.jsonl"
            lines = fc_fp.read_text(encoding="utf-8").splitlines()
            row0 = json.loads(lines[0])
            row0["source_revision"] = "0" * 40
            lines[0] = json.dumps(row0, sort_keys=True)
            fc_fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_procedural_suite(bad_rev)
            with self.assertRaises(ValueError):
                load_and_validate_corpus(bad_rev, ["public"])

            # 2. Duplicate record IDs MUST fail both load_procedural_suite and load_and_validate_corpus
            dup_dir = td_p / "dup_ids"
            shutil.copytree(src, dup_dir)
            dup_fc = dup_dir / "public" / "fast_core.jsonl"
            dlines = dup_fc.read_text(encoding="utf-8").splitlines()
            dlines[1] = dlines[0]
            dup_fc.write_text("\n".join(dlines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_procedural_suite(dup_dir)
            with self.assertRaises(ValueError):
                load_and_validate_corpus(dup_dir, ["public"])

            # 3. Duplicate record IDs with freshly rewritten manifest hashes STILL fail closed on unique-ID check!
            dup_slices = {"fast_core": [slices["fast_core"][0], slices["fast_core"][0]], "full_extension": [], "long_32k": []}
            dup_rehash = td_p / "dup_rehash"
            write_procedural_suite(dup_rehash, 101, dup_slices)
            with self.assertRaises(ValueError):
                load_procedural_suite(dup_rehash)
            with self.assertRaises(ValueError):
                load_and_validate_corpus(dup_rehash, ["public"])

            # 4. Procedural records without manifest.json (attempting to pass as real-text corpus) MUST fail
            no_man = td_p / "no_man"
            shutil.copytree(src, no_man)
            (no_man / "public" / "manifest.json").unlink()
            with self.assertRaises(ValueError):
                load_and_validate_corpus(no_man, ["public"])

    def test_bf16_continuation_overflow_fails_closed_while_reference_trims(self) -> None:
        target_id = "qmproc_s101_fast_core_agentic_tools_0000"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "seed_101"
            slices = generate_procedural_suite(101, cases_per_category=2, long_32k_cases=0)
            write_procedural_suite(src, 101, slices)
            self.assertTrue(any(r["id"] == target_id for r in slices["fast_core"]))

            tok = FakeChatTokenizer()
            packed_fit: dict[str, np.ndarray] = {}
            for label, payload in (("alpha", " alpha" * 1024), ("beta", " beta" * 1024)):
                cont_fp = td_p / f"cont_{label}.jsonl"
                cont_fp.write_text(
                    json.dumps({"id": target_id, "assistant_content": payload, "model_id": "bf16-test"}) + "\n",
                    encoding="utf-8",
                )
                out_dir = td_p / f"seed_101_{label}"
                import_continuations(src, cont_fp, out_dir, allow_partial=True)
                _, bf_slices = load_procedural_suite(out_dir)

                # Overflowing seq_len MUST fail closed naming the exact offending record ID.
                with self.assertRaises(ValueError) as ctx:
                    pack_standard_slice(bf_slices["fast_core"], tok, eos_id=2, seq_len=1024, rows_per_domain_tier=2)
                self.assertIn(target_id, str(ctx.exception))

                # Fitting seq_len MUST succeed and retain the supplied final continuation.
                arrs, _ = pack_standard_slice(bf_slices["fast_core"], tok, eos_id=2, seq_len=2048, rows_per_domain_tier=2)
                packed_fit[label] = arrs["ids"]

            self.assertFalse(np.array_equal(packed_fit["alpha"], packed_fit["beta"]))

            # Ordinary reference records (not bf16_model_generated) still trim trailing turns without raising.
            ref_copy = json.loads(json.dumps(slices["fast_core"]))
            for r in ref_copy:
                if r["id"] == target_id:
                    r["messages"][-1]["content"] = " alpha" * 1024
                    break
            ref_arrs, _ = pack_standard_slice(ref_copy, tok, eos_id=2, seq_len=1024, rows_per_domain_tier=2)
            self.assertGreater(int(ref_arrs["score_mask"].sum()), 0)


class TestProceduralDualLocalTokenizers(unittest.TestCase):
    """Live verification on Qwen4 and DeepSeek-V4.1 local tokenizers when available on disk."""

    def test_dual_local_tokenizers_determinism_and_zero_token_overlap(self) -> None:
        tok_qwen = Path(os.environ.get("QUANTMARK_TEST_TOK_A", "/nonexistent_tok_a"))
        tok_ds41 = Path(os.environ.get("QUANTMARK_TEST_TOK_B", "/nonexistent_tok_b"))
        if not (tok_qwen.exists() and tok_ds41.exists()):
            self.skipTest("Local Qwen4/DS4.1 tokenizers not mounted in this environment")

        with tempfile.TemporaryDirectory(prefix="qm_dual_tok_") as td:
            td_p = Path(td)
            for name, seed in (("s101a", 101), ("s101b", 101), ("s202", 202), ("s424242", 424242)):
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "quant/kl_eval/procedural.py"),
                        "--seed",
                        str(seed),
                        "--out",
                        str(td_p / name),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )

            # Verify pack_corpus.py CLI fails closed on corrupt procedural source_revision
            bad_dir = td_p / "s101_bad"
            shutil.copytree(td_p / "s101a", bad_dir)
            bad_fc = bad_dir / "public" / "fast_core.jsonl"
            blines = bad_fc.read_text(encoding="utf-8").splitlines()
            r0 = json.loads(blines[0])
            r0["source_revision"] = "0" * 40
            blines[0] = json.dumps(r0, sort_keys=True)
            bad_fc.write_text("\n".join(blines) + "\n", encoding="utf-8")
            bad_pack = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/pack_corpus.py"),
                    "--corpus",
                    str(bad_dir),
                    "--tier",
                    "public",
                    "--model",
                    str(tok_qwen),
                    "--out",
                    str(td_p / "packed_bad"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_pack.returncode, 0, "pack_corpus.py CLI must reject corrupt procedural source_revision")

            for mlabel, mpath in (("qwen4", tok_qwen), ("ds41", tok_ds41)):
                for name in ("s101a", "s101b", "s202", "s424242"):
                    subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "quant/kl_eval/pack_corpus.py"),
                            "--corpus",
                            str(td_p / name),
                            "--tier",
                            "public",
                            "--model",
                            str(mpath),
                            "--model-label",
                            f"{mlabel}-{name}",
                            "--out",
                            str(td_p / f"packed_{mlabel}_{name}"),
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                p1a = td_p / f"packed_{mlabel}_s101a"
                p1b = td_p / f"packed_{mlabel}_s101b"
                p2 = td_p / f"packed_{mlabel}_s202"
                p3 = td_p / f"packed_{mlabel}_s424242"

                # Byte-identical packed .npy determinism
                for fp in sorted(p1a.glob("*.npy")):
                    self.assertEqual(fp.read_bytes(), (p1b / fp.name).read_bytes(), f"{mlabel}: {fp.name} mismatch")

                # Exact 5-domain 7-row packing + all 4 position buckets in long_32k
                man = json.loads((p1a / "pack_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(man["generated_cases_by_slice"]["fast_core"], 200)
                self.assertEqual(man["slices"]["fast_core"]["doc_token_length_dist"]["docs_packed"], 35)
                fc_doms = man["slices"]["fast_core"]["by_domain"]
                self.assertEqual(set(fc_doms.keys()), set(PROCEDURAL_CATEGORY_TO_DOMAIN.values()))
                for dname, dstats in fc_doms.items():
                    self.assertEqual(dstats["rows"], 7, f"{mlabel} {dname} rows={dstats['rows']}")

                l_sm = np.load(p1a / "long_32k_score_mask.npy")
                l_pb = np.load(p1a / "long_32k_pos_buckets.npy")
                for bid, bname in enumerate(POS_BUCKET_NAMES):
                    self.assertGreater(int((l_sm & (l_pb == bid)).sum()), 0, f"{mlabel}: empty bucket {bname}")

                # Strict 0 exact scored token-ID 16-gram overlap across ALL pairs of (101, 202, 424242)
                seed_ngs: dict[str, set[int]] = {}
                for tag, pdir in (("101", p1a), ("202", p2), ("424242", p3)):
                    s_set: set[int] = set()
                    for sl in ("fast_core", "long_32k"):
                        s_set.update(
                            token_id_16grams(
                                np.load(pdir / f"{sl}_ids.npy"),
                                n=16,
                                valid_mask=np.load(pdir / f"{sl}_score_mask.npy"),
                            )
                        )
                    self.assertGreater(len(s_set), 0)
                    seed_ngs[tag] = s_set
                for a, b in (("101", "202"), ("101", "424242"), ("202", "424242")):
                    self.assertEqual(
                        len(seed_ngs[a] & seed_ngs[b]),
                        0,
                        f"{mlabel}: non-zero cross-seed scored token-ID 16-gram overlap between {a} and {b}",
                    )

    def test_dual_local_tokenizers_bf16_overflow_fails_closed(self) -> None:
        tok_qwen = Path(os.environ.get("QUANTMARK_TEST_TOK_A", "/nonexistent_tok_a"))
        tok_ds41 = Path(os.environ.get("QUANTMARK_TEST_TOK_B", "/nonexistent_tok_b"))
        if not (tok_qwen.exists() and tok_ds41.exists()):
            self.skipTest("Local Qwen4/DS4.1 tokenizers not mounted in this environment")

        target_id = "qmproc_s101_fast_core_agentic_tools_0000"
        with tempfile.TemporaryDirectory(prefix="qm_bf16_overflow_") as td:
            td_p = Path(td)
            base_dir = td_p / "s101"
            slices = generate_procedural_suite(101, cases_per_category=1, long_32k_cases=0)
            write_procedural_suite(base_dir, 101, slices)

            bf_dirs: dict[str, Path] = {}
            for label, payload in (("alpha", " alpha" * 1024), ("beta", " beta" * 1024)):
                cont_fp = td_p / f"{label}.jsonl"
                cont_fp.write_text(
                    json.dumps({"id": target_id, "assistant_content": payload, "model_id": "bf16-repro"}) + "\n",
                    encoding="utf-8",
                )
                out_dir = td_p / f"s101_{label}"
                import_continuations(base_dir, cont_fp, out_dir, allow_partial=True)
                bf_dirs[label] = out_dir

            for mlabel, mpath in (("qwen4", tok_qwen), ("ds41", tok_ds41)):
                # At default --seq 2048, both overflowing BF16 continuations MUST fail closed naming target_id.
                for label in ("alpha", "beta"):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "quant/kl_eval/pack_corpus.py"),
                            "--corpus",
                            str(bf_dirs[label]),
                            "--tier",
                            "public",
                            "--model",
                            str(mpath),
                            "--model-label",
                            f"{mlabel}-{label}-2048",
                            "--seq",
                            "2048",
                            "--out",
                            str(td_p / f"packed_{mlabel}_{label}_2048"),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(proc.returncode, 0, f"{mlabel}/{label}: expected fail-closed on --seq 2048")
                    self.assertIn(target_id, proc.stderr + proc.stdout, f"{mlabel}/{label}: missing target_id in error")

                # At --seq 4096, both MUST succeed and pack distinct fast_core_ids.npy arrays.
                fit_ids: dict[str, np.ndarray] = {}
                for label in ("alpha", "beta"):
                    out_p = td_p / f"packed_{mlabel}_{label}_4096"
                    subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "quant/kl_eval/pack_corpus.py"),
                            "--corpus",
                            str(bf_dirs[label]),
                            "--tier",
                            "public",
                            "--model",
                            str(mpath),
                            "--model-label",
                            f"{mlabel}-{label}-4096",
                            "--seq",
                            "4096",
                            "--out",
                            str(out_p),
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    fit_ids[label] = np.load(out_p / "fast_core_ids.npy")
                self.assertFalse(
                    np.array_equal(fit_ids["alpha"], fit_ids["beta"]),
                    f"{mlabel}: alpha and beta BF16 continuations produced identical packed arrays",
                )


if __name__ == "__main__":
    unittest.main()
