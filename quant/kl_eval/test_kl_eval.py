#!/usr/bin/env python3
"""CPU-only unit and live artifact verification tests for Kindling KL Eval Corpus v1.

Runs cleanly under both `pytest` and `python3 -m unittest` using only stdlib + numpy.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unicodedata
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.kl_eval import pack_corpus, teacher_pack, audit, build_corpus, compare_kl, emit_scores, refs, stream_io
from quant.kl_eval.build_corpus import make_record, trim_clean_boundary
from quant.kl_eval.compare_kl import (
    _assert_aligned_inputs,
    _bootstrap_paired_ci,
    _load_kl_input,
    compare_paired_rows,
    format_report_table,
    verify_inputs_against_packed_dir,
)
from quant.kl_eval.emit_scores import (
    build_bound_score_payload,
    emit_single_pass_scores,
    solve_beta_star,
    summarize_score_payload,
)
from quant.kl_eval.decontam import (
    NgramFilter,
    check_internal_disjointness,
    text_16gram_hashes,
    token_id_16grams,
)
from quant.kl_eval.pack_corpus import (
    macro_kl_summary,
    make_pos_buckets,
    pack_long_32k_slice,
    pack_standard_slice,
    render_chat_with_assistant_mask,
    sha256_file,
)
from quant.kl_eval.schema import (
    ALL_TIERS,
    VALID_TEACHER_PACK_MODES,
    BETA_GRID_NON_UNIT,
    CANARY_DOMAINS,
    CODE_LANGUAGES,
    CORPUS_VERSION,
    DOMAINS,
    QUANT_COMPONENT_MAP_KEYS,
    compute_effective_bpw,
    sanitize_public_metadata,
    validate_run_metadata,
    DOMAIN_TO_ID,
    FIRST_PARTY_INTERNAL_LICENSES,
    MULTILINGUAL_LANGS,
    PERMISSIVE_LICENSES,
    PINNED_SOURCES,
    POS_BUCKET_NAMES,
    REALMARK_TOOLS,
    SLICES,
    TIERS,
    canonical_record_text,
    check_sha40,
    is_permissive_license,
    validate_record,
    vault_window_seed,
)


class FakeChatTokenizer:
    """Deterministic byte/word-level tokenizer with a realistic chat template for offline CPU unit tests."""

    eos_token_id = 2
    pad_token_id = 2

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<user>": 3, "<asst>": 4, "<end>": 5, "<sys>": 6}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab)
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._id(w) for w in text.split()]

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
    ) -> list[int]:
        ids: list[int] = [1]
        if tools:
            ids.append(6)
            ids.extend(self.encode("tools " + " ".join(str(t.get("function", {}).get("name", "fn")) for t in tools)))
            ids.append(5)
        for m in messages:
            role = m["role"]
            ids.append(6 if role == "system" else (4 if role == "assistant" else 3))
            if m.get("reasoning_content"):
                ids.extend(self.encode(m["reasoning_content"]))
            if m.get("content"):
                ids.extend(self.encode(str(m["content"])))
            if m.get("tool_calls"):
                ids.extend(self.encode(json.dumps(m["tool_calls"], sort_keys=True)))
            ids.append(5)
        if add_generation_prompt:
            ids.append(4)
        return ids


def _synth_text(prefix: str, n_words: int) -> str:
    return " ".join(f"{prefix}_w{i}" for i in range(n_words))


class TestSchemaAndLicenses(unittest.TestCase):
    def test_all_pinned_sources_have_sha40_and_valid_license_policy(self) -> None:
        self.assertEqual(len(PINNED_SOURCES), 19)
        self.assertEqual(PINNED_SOURCES["realmark_ripal"].license, "kindling-first-party")
        self.assertNotIn("kindling-first-party", PERMISSIVE_LICENSES)
        self.assertIn("kindling-first-party", FIRST_PARTY_INTERNAL_LICENSES)
        external_permissive = 0
        first_party = 0
        for key, src in PINNED_SOURCES.items():
            self.assertTrue(check_sha40(src.revision), f"{key} has invalid revision: {src.revision}")
            self.assertIn(src.domain, DOMAIN_TO_ID, f"{key} has invalid domain: {src.domain}")
            if src.license in FIRST_PARTY_INTERNAL_LICENSES:
                first_party += 1
            elif src.license.startswith("per-file permissive SPDX"):
                external_permissive += 1
            else:
                self.assertTrue(is_permissive_license(src.license), f"{key} has non-permissive license: {src.license}")
                external_permissive += 1
        self.assertEqual(external_permissive, 18)
        self.assertEqual(first_party, 1)

    def test_license_whitelist_accepts_permissive_and_compound_and_rejects_restricted(self) -> None:
        for ok in (
            "MIT",
            "Apache-2.0",
            "BSD-3-Clause",
            "BSD-2-Clause",
            "ISC",
            "CC0-1.0",
            "Unlicense",
            "Public Domain",
            "CC-BY-4.0",
            "ODC-By 1.0",
            "apache-2.0 AND bsd-3-clause AND mit",
        ):
            self.assertTrue(is_permissive_license(ok), f"Expected permissive: {ok}")
        for bad in (
            "CC-BY-NC-4.0",
            "CC-BY-ND-4.0",
            "CC-BY-SA-3.0",
            "GPL-3.0",
            "AGPL-3.0",
            "LGPL-2.1",
            "MIT AND GPL-3.0",
            "kindling-first-party",
            "unknown",
            "",
            None,
        ):
            self.assertFalse(is_permissive_license(bad), f"Expected rejected: {bad}")

    def test_historical_realmark_license_backward_compatibility(self) -> None:
        from quant.kl_eval.schema import PinnedSource, _license_matches_source_policy

        legacy_label = bytes.fromhex("6b696e646c696e672d696e7465726e616c").decode("ascii")
        realmark_src = PINNED_SOURCES["realmark_ripal"]
        self.assertIn(legacy_label, FIRST_PARTY_INTERNAL_LICENSES)
        self.assertFalse(is_permissive_license(legacy_label))
        # Current pinned source accepts both canonical and historical first-party labels.
        self.assertTrue(_license_matches_source_policy(realmark_src, "kindling-first-party"))
        self.assertTrue(_license_matches_source_policy(realmark_src, legacy_label))
        self.assertFalse(_license_matches_source_policy(realmark_src, "MIT"))
        # Historical PinnedSource constructed with legacy label also accepts both labels.
        legacy_src = PinnedSource(
            key="realmark_ripal",
            dataset=realmark_src.dataset,
            revision=realmark_src.revision,
            license=legacy_label,
            domain=realmark_src.domain,
            notes=realmark_src.notes,
        )
        self.assertTrue(_license_matches_source_policy(legacy_src, legacy_label))
        self.assertTrue(_license_matches_source_policy(legacy_src, "kindling-first-party"))
        # External permissive pinned sources must still reject first-party labels.
        self.assertFalse(_license_matches_source_policy(PINNED_SOURCES["hermes_reasoning_tool_use"], legacy_label))
        self.assertFalse(_license_matches_source_policy(PINNED_SOURCES["hermes_reasoning_tool_use"], "kindling-first-party"))

    def test_record_schema_rejects_forged_pin_constant_sha_bad_ref_and_license_mismatch(self) -> None:
        rec = make_record(
            rec_id="klv1_public_fast_core_canary_legal_0001",
            tier="public",
            slice_name="fast_core",
            domain="canary_legal",
            sub_domain="caselaw_judicial_opinion",
            lang="en",
            fmt="text",
            source_key="caselaw_cp",
            source_license="Public Domain",
            source_row_ref="cap_00010.jsonl.gz:5",
            text=_synth_text("legaldoc", 40),
        )
        self.assertEqual(validate_record(rec), [])
        self.assertTrue(rec["is_canary"])

        # Tampering with content invalidates SHA-256
        bad_sha = dict(rec, text=rec["text"] + " tampered")
        self.assertTrue(any("sha256" in e for e in validate_record(bad_sha)))

        # Tampering with canary flag fails validation
        bad_canary = dict(rec, is_canary=False)
        self.assertTrue(any("is_canary" in e for e in validate_record(bad_canary)))

        # Constant all-zero SHA40 + unregistered dataset fails validation
        forged_pin = dict(rec, source_dataset="UNKNOWN", source_revision="0" * 40, source_license="MIT")
        forged_errs = validate_record(forged_pin)
        self.assertTrue(any("source_revision" in e for e in forged_errs))
        self.assertTrue(any("unregistered source pin" in e for e in forged_errs))

        # Valid-looking random SHA40 not in PINNED_SOURCES fails validation
        unreg = dict(rec, source_dataset="someone/evil", source_revision="0123456789abcdef" * 2 + "01234567")
        self.assertTrue(any("unregistered source pin" in e for e in validate_record(unreg)))

        # License mismatch against pinned source policy fails validation
        wrong_lic = dict(rec, source_license="MIT")
        self.assertTrue(any("violates policy" in e for e in validate_record(wrong_lic)))

        # None in source_row_ref fails validation
        bad_ref = dict(rec, source_row_ref="id:None")
        self.assertTrue(any("source_row_ref" in e for e in validate_record(bad_ref)))

        # RealMark requires kindling-first-party (rejects Apache-2.0)
        rm_ok = make_record(
            rec_id="klv1_public_fast_core_realmark_sessions_0001",
            tier="public",
            slice_name="fast_core",
            domain="realmark_sessions",
            sub_domain="realmark_workspace_episode",
            lang="en",
            fmt="chat",
            source_key="realmark_ripal",
            source_license="kindling-first-party",
            source_row_ref="realmark.json:c=1:L1:ep0",
            messages=[
                {"role": "user", "content": _synth_text("rmu", 20)},
                {"role": "assistant", "content": _synth_text("rma", 20)},
            ],
            tools=REALMARK_TOOLS,
        )
        self.assertEqual(validate_record(rm_ok), [])
        rm_bad_lic = dict(rm_ok, source_license="Apache-2.0")
        self.assertTrue(any("violates policy" in e for e in validate_record(rm_bad_lic)))

        # Multi-file code bundle compound SPDX license accepted
        bundle_ok = make_record(
            rec_id="klv1_public_long_32k_code_0001",
            tier="public",
            slice_name="long_32k",
            domain="code",
            sub_domain="code_long_repo_bundle_rust",
            lang="rust",
            fmt="text",
            source_key="the_stack_smol_xl",
            source_license="apache-2.0 AND bsd-3-clause AND mit",
            source_row_ref="rust:bundle:2files:aaa,bbb",
            text=_synth_text("rustbundle", 50),
        )
        self.assertEqual(validate_record(bundle_ok), [])

    def test_canonical_record_text_only_strips_exact_allowlisted_templates(self) -> None:
        custom_tools = [{"type": "function", "function": {"name": "custom_fn", "description": _synth_text("tool", 25)}}]
        rec = {
            "tools": custom_tools,
            "messages": [
                {"role": "system", "content": _synth_text("customsys", 25)},
                {"role": "user", "content": _synth_text("usr", 20)},
                {"role": "assistant", "content": _synth_text("asst", 20)},
            ],
        }
        # Custom system/tools MUST NOT be stripped even with strip_fixed_templates=True
        t_full = canonical_record_text(rec, strip_fixed_templates=False)
        t_strip = canonical_record_text(rec, strip_fixed_templates=True)
        self.assertEqual(t_full, t_strip)
        self.assertIn("custom_fn", t_strip)
        self.assertIn("customsys_w0", t_strip)

        # Exact allowlisted REALMARK_TOOLS IS stripped when strip_fixed_templates=True
        rm_rec = {
            "tools": REALMARK_TOOLS,
            "messages": [
                {"role": "user", "content": _synth_text("usr", 20)},
                {"role": "assistant", "content": _synth_text("asst", 20)},
            ],
        }
        self.assertIn("search_records", canonical_record_text(rm_rec, strip_fixed_templates=False))
        self.assertNotIn("search_records", canonical_record_text(rm_rec, strip_fixed_templates=True))

    def test_schema_rejects_dual_text_and_messages_and_decontam_not_blinded(self) -> None:
        chat_rec = make_record(
            rec_id="klv1_public_fast_core_agentic_dual_0001",
            tier="public",
            slice_name="fast_core",
            domain="agentic",
            sub_domain="apigen_structured_fc",
            lang="en",
            fmt="chat",
            source_key="apigen_fc",
            source_license="CC-BY-4.0",
            source_row_ref="rg1:row0",
            messages=[
                {"role": "user", "content": _synth_text("dualu", 20)},
                {"role": "assistant", "content": _synth_text("duala", 20)},
            ],
        )
        # Attaching an extra `text` key to a chat record MUST fail schema validation
        dual1 = dict(chat_rec, id="dup0", text=_synth_text("decoy_one", 35))
        dual2 = dict(chat_rec, id="dup1", text=_synth_text("decoy_two", 35))
        self.assertTrue(any("must not contain 'text'" in e for e in validate_record(dual1)))

        # Even if raw decontamination runs on malformed dual-payload records, messages MUST NOT be shadowed
        res = check_internal_disjointness({"public": [dual1], "vault": [dual2]}, n=16, strip_fixed_templates=True)
        self.assertFalse(res["passed"])

        # Attaching `messages` or `tools` to a format=text record MUST also fail schema validation
        text_rec = make_record(
            rec_id="klv1_public_fast_core_prose_dual_0001",
            tier="public",
            slice_name="fast_core",
            domain="prose",
            sub_domain="fineweb_edu_tech_encyclopedic",
            lang="en",
            fmt="text",
            source_key="fineweb_edu_2024",
            source_license="ODC-By-1.0",
            source_row_ref="r:0",
            text=_synth_text("plaindoc", 30),
        )
        bad_text = dict(text_rec, messages=[{"role": "assistant", "content": "hidden"}], tools=REALMARK_TOOLS)
        errs = validate_record(bad_text)
        self.assertTrue(any("must not contain 'messages'" in e for e in errs))
        self.assertTrue(any("must not contain 'tools'" in e for e in errs))

    def test_canonical_record_text_preserves_non_fixed_fields_on_allowlisted_system_turn(self) -> None:
        allowlisted_sys = "You are a helpful assistant with access to structured function tools."
        pure_sys = {"messages": [{"role": "system", "content": allowlisted_sys}], "tools": REALMARK_TOOLS}
        self.assertEqual(canonical_record_text(pure_sys, strip_fixed_templates=True), "")

        # Non-fixed reasoning_content on an allowlisted system turn MUST be preserved!
        hidden_payload = _synth_text("hidden_sys_reason", 22)
        smuggled_sys = {
            "messages": [{"role": "system", "content": allowlisted_sys, "reasoning_content": hidden_payload}],
            "tools": REALMARK_TOOLS,
        }
        stripped = canonical_record_text(smuggled_sys, strip_fixed_templates=True)
        self.assertIn("hidden_sys_reason_w0", stripped)
        self.assertNotIn(allowlisted_sys, stripped)


class TestDeterminismAndVaultWindows(unittest.TestCase):
    def test_vault_window_seed_deterministic_and_distinct(self) -> None:
        s1 = vault_window_seed("2026-12", 20261216)
        s2 = vault_window_seed("2026-12", 20261216)
        s3 = vault_window_seed("2027-01", 20261216)
        s4 = vault_window_seed("2026-12", 99999999)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertNotEqual(s1, s4)

    def test_clean_boundary_trimming_avoids_mid_word_cuts(self) -> None:
        text = "First paragraph sentence one.\n\nSecond paragraph has several distinct words here.\n\nThird paragraph trailing."
        trimmed = trim_clean_boundary(text, max_chars=75, min_chars=20)
        self.assertTrue(len(trimmed) <= 75)
        self.assertTrue(trimmed.endswith(".") or trimmed.endswith("here.") or not trimmed.endswith("wor"))


class TestDedupAndDecontamination(unittest.TestCase):
    def test_strict_reference_inventory_and_all_fields(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(FileNotFoundError):
                build_corpus.load_external_decontam_references(NgramFilter(), {"calib_sources_dirs": [("a", root)]})
            prompt = _synth_text("hidden", 60)
            line = json.dumps({"text": _synth_text("other", 60), "prompt": prompt}) + "\n"
            ref = root / "refs.jsonl"
            ref.write_text(line + "{\n")
            with self.assertRaises(ValueError):
                NgramFilter().add_reference_jsonl("a", ref, strict=True)
            ref.write_text(line)
            filt = NgramFilter()
            filt.add_reference_jsonl("a", ref, strict=True)
            self.assertTrue(text_16gram_hashes(prompt) <= filt.blocked_hashes)
            cfg = root / "refs.json"
            cfg.write_text(json.dumps({"models": {"x": {"tokenizer_dir": ".",
                "pt_files": ["a/ref.pt", "b/ref.pt"]}}}))
            inv = refs.load_reference_inventory(cfg)
            self.assertEqual(len(inv["models"]["x"]["ref_pts"]), 2)
            self.assertEqual(len(inv["extra_pt_pairs"]), 2)
            rec = {"messages": [{"role": "system", "content": "custom", "extra": prompt}]}
            self.assertIn(prompt, canonical_record_text(rec, strip_fixed_templates=True))

    def test_non_latin_and_unicode_nfc_nfd_16grams(self) -> None:
        cyr = " ".join(f"слово{i}" for i in range(25))
        grk = " ".join(f"αλφα{i}" for i in range(25))
        self.assertGreater(len(text_16gram_hashes(cyr)), 0)
        self.assertGreater(len(text_16gram_hashes(grk)), 0)

        nfc = " ".join(f"café{i}" for i in range(25))
        nfd = unicodedata.normalize("NFD", nfc)
        self.assertNotEqual(nfc, nfd)
        self.assertEqual(text_16gram_hashes(nfc), text_16gram_hashes(nfd))

        filt = NgramFilter(n=16)
        ok1, _ = filt.check_and_register(nfc)
        ok2, reason2 = filt.check_and_register(nfd)
        self.assertTrue(ok1)
        self.assertFalse(ok2)
        self.assertIn(reason2, ("exact_sha_dup", "internal_16gram_overlap"))

    def test_ngram_filter_blocks_exact_dup_internal_leak_and_external_ref(self) -> None:
        filt = NgramFilter(n=16)
        ext_doc = _synth_text("calib_ref", 40)
        filt.add_reference_text("mock_calib", ext_doc)

        clean = _synth_text("eval_clean", 40)
        ok, reason = filt.check_and_register(clean)
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

        ok2, reason2 = filt.check_and_register(clean)
        self.assertFalse(ok2)
        self.assertEqual(reason2, "exact_sha_dup")

        leaked_internal = _synth_text("prefix_a", 20) + " " + " ".join(clean.split()[5:22]) + " " + _synth_text("suffix_a", 20)
        ok3, reason3 = filt.check_and_register(leaked_internal)
        self.assertFalse(ok3)
        self.assertEqual(reason3, "internal_16gram_overlap")

        leaked_ext = _synth_text("prefix_b", 20) + " " + " ".join(ext_doc.split()[3:20]) + " " + _synth_text("suffix_b", 20)
        ok4, reason4 = filt.check_and_register(leaked_ext)
        self.assertFalse(ok4)
        self.assertEqual(reason4, "external_16gram_overlap")

    def test_cross_split_disjointness_catches_planted_leak_and_shared_agentic_tools(self) -> None:
        shared_span = _synth_text("shared_leak", 18)
        r_pub = {"text": _synth_text("pub_head", 20) + " " + shared_span + " " + _synth_text("pub_tail", 20)}
        r_priv = {"text": _synth_text("priv_head", 20) + " " + shared_span + " " + _synth_text("priv_tail", 20)}
        res_bad = check_internal_disjointness({"public:fast": [r_pub], "private:fast": [r_priv]}, n=16)
        self.assertFalse(res_bad["passed"])
        self.assertGreater(res_bad["total_leaks"], 0)

        # Shared non-RealMark agentic tool schema MUST be caught even with strip_fixed_templates=True
        shared_tools = [{"type": "function", "function": {"name": "search_img", "description": _synth_text("imgtool", 24)}}]
        ag_pub = {"tools": shared_tools, "messages": [{"role": "user", "content": _synth_text("u1", 20)}, {"role": "assistant", "content": _synth_text("a1", 20)}]}
        ag_priv = {"tools": shared_tools, "messages": [{"role": "user", "content": _synth_text("u2", 20)}, {"role": "assistant", "content": _synth_text("a2", 20)}]}
        res_tools = check_internal_disjointness({"public:fast": [ag_pub], "private:fast": [ag_priv]}, n=16, strip_fixed_templates=True)
        self.assertFalse(res_tools["passed"])

    def test_token_id_16grams_respects_valid_mask(self) -> None:
        row = np.arange(100, 140, dtype=np.int32)[None, :]
        vm = np.ones((1, 39), dtype=np.bool_)
        vm[0, 15] = False
        ngs_masked = token_id_16grams(row, n=16, valid_mask=vm)
        ngs_unmasked = token_id_16grams(row, n=16, valid_mask=None)
        self.assertLess(len(ngs_masked), len(ngs_unmasked))
        planted = np.arange(120, 136, dtype=np.int32)[None, :]
        self.assertEqual(len(ngs_masked & token_id_16grams(planted, n=16)), 1)


class TestStreamIO(unittest.TestCase):
    def test_all_gzip_members_and_exact_resume(self):
        records = [b'{"v":1}\n', b'{"v":2}\n', b'{"v":3}\n']
        raw = b"".join(records)
        def response(data, offset=0):
            resp = io.BytesIO(data[offset:])
            resp.status = 206
            resp.headers = {"Content-Range": f"bytes {offset}-{len(data)-1}/{len(data)}"}
            return mock.patch.object(stream_io, "_urlopen_retry", return_value=resp)

        with response(b"".join(map(gzip.compress, records))):
            self.assertEqual([x["v"] for _, x in stream_io.stream_gzip_jsonl("d", "a"*40, "f")], [1, 2, 3])
        with response(raw, len(records[0])-1):
            rows = stream_io.stream_jsonl_range("d", "a"*40, "f", byte_offset=len(records[0]))
            self.assertEqual([x["v"] for _, x in rows], [2, 3])

    def test_stream_jsonl_range_rejects_http_200_and_handles_multibyte_cut(self) -> None:
        # Simulate a 200 response when byte_offset > 0 -> must raise RuntimeError
        class FakeResp:
            def __init__(self, status: int, data: bytes, headers: dict[str, str]):
                self.status = status
                self._bio = io.BytesIO(data)
                self.headers = headers

            def read(self, n: int = -1) -> bytes:
                return self._bio.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        bad_resp = FakeResp(200, b'{"a":1}\n', {})
        with mock.patch.object(stream_io, "_urlopen_retry", return_value=bad_resp):
            with self.assertRaises(RuntimeError):
                list(stream_io.stream_jsonl_range("ds", "a" * 39 + "b", "f.jsonl", byte_offset=10))

        # Mid-UTF8 leading partial line + valid middle UTF8 line + partial trailing UTF8 line -> cleanly yields middle line!
        valid_line = json.dumps({"text": "café 日本語 привет"}, ensure_ascii=False).encode("utf-8")
        # Leading broken UTF-8 continuation bytes before first \n, trailing truncated UTF-8 bytes after last \n
        payload = b"\x80\xbfpartial\n" + valid_line + b"\n" + '{"text":"trun\xe6'.encode("latin-1")
        ok_resp = FakeResp(206, payload, {"Content-Range": f"bytes 9-{9 + len(payload) - 1}/99999"})
        with mock.patch.object(stream_io, "_urlopen_retry", return_value=ok_resp):
            rows = list(stream_io.stream_jsonl_range("ds", "a" * 39 + "b", "f.jsonl", byte_offset=10))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1]["text"], "café 日本語 привет")

    def test_stream_gzip_jsonl_incremental_utf8_across_chunk_boundary(self) -> None:
        # Craft a gzipped JSONL whose multi-byte UTF-8 character straddles a 65536-byte decompressed boundary
        pad = "a" * 65520
        line1 = json.dumps({"text": pad + "日本語テスト"}, ensure_ascii=False) + "\n"
        gz = gzip.compress(line1.encode("utf-8"))

        class FakeGzipResp:
            def __init__(self, data: bytes):
                self.status = 206
                self.headers = {"Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"}
                self._bio = io.BytesIO(data)

            def read(self, n: int = -1) -> bytes:
                # Force tiny compressed chunks to split multi-byte UTF-8 across decompress() calls
                return self._bio.read(min(n, 17) if n > 0 else n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with mock.patch.object(stream_io, "_urlopen_retry", return_value=FakeGzipResp(gz)):
            rows = list(stream_io.stream_gzip_jsonl("ds", "a" * 39 + "b", "f.jsonl.gz", max_rows=5))
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0][1]["text"].endswith("日本語テスト"))
        self.assertNotIn("\ufffd", rows[0][1]["text"])

    def test_stream_io_rejects_overlimit_200_206_mismatch_and_drops_single_chunk_partial_utf8(self) -> None:
        class FakeResp(io.BytesIO):
            def __init__(self, status: int, data: bytes, content_range: str | None = None):
                super().__init__(data)
                self.status = status
                self.headers = {"Content-Range": content_range} if content_range is not None else {}

        # 1. HTTP 200 exceeding max_bytes on stream_jsonl_range -> RuntimeError
        with mock.patch.object(stream_io, "_urlopen_retry", return_value=FakeResp(200, b'{"a":1}\n{"a":2}\n')):
            with self.assertRaises(RuntimeError):
                list(stream_io.stream_jsonl_range("a", "b" * 39 + "c", "f.jsonl", byte_offset=0, max_bytes=2))

        # 2. HTTP 206 body length mismatch vs Content-Range (claims 2 bytes, returns 10) -> RuntimeError
        with mock.patch.object(
            stream_io,
            "_urlopen_retry",
            return_value=FakeResp(206, b'x\n{"a":2}\n', "bytes 100-101/200"),
        ):
            with self.assertRaises(RuntimeError):
                list(stream_io.stream_jsonl_range("a", "b" * 39 + "c", "f.jsonl", byte_offset=100, max_bytes=2))

        # 3. Single-chunk 206 with no newline and broken UTF-8 boundaries -> empty string, zero U+FFFD
        with mock.patch.object(
            stream_io,
            "_urlopen_retry",
            return_value=FakeResp(206, b"\x80abcd\xe2", "bytes 99-104/200"),
        ):
            out = stream_io.fetch_text_range("a", "b" * 39 + "c", "f.txt", byte_offset=100, num_bytes=6)
        self.assertEqual(out, "")
        self.assertNotIn("\ufffd", out)

        # 4. HTTP 200 exceeding max_compressed_bytes on stream_gzip_jsonl -> RuntimeError
        gz = gzip.compress(b'{"a":1}\n')
        with mock.patch.object(stream_io, "_urlopen_retry", return_value=FakeResp(200, gz)):
            with self.assertRaises(RuntimeError):
                list(stream_io.stream_gzip_jsonl("a", "b" * 39 + "c", "f.jsonl.gz", max_compressed_bytes=2))


class TestPackerMasksAndMacroKL(unittest.TestCase):
    def test_chat_assistant_score_mask_excludes_user_and_tools(self) -> None:
        tok = FakeChatTokenizer()
        msgs = [
            {"role": "system", "content": "you are a careful assistant"},
            {"role": "user", "content": "compute sum of three numbers please"},
            {"role": "assistant", "content": "the sum is forty two done"},
        ]
        tools = [{"type": "function", "function": {"name": "add_nums", "description": "add", "parameters": {}}}]
        res = render_chat_with_assistant_mask(tok, msgs, tools, max_seq=128)
        self.assertIsNotNone(res)
        ids, is_asst = res  # type: ignore[misc]
        self.assertEqual(len(ids), len(is_asst))
        self.assertFalse(is_asst[0])
        self.assertTrue(any(is_asst))
        self.assertEqual(sum(is_asst), 7)

    def test_packer_boundary_masks_determinism_and_exact_doc_count_parity(self) -> None:
        tok = FakeChatTokenizer()
        # Supply 12 docs (more than fit in 2 rows of 128) to exercise row-cap cutoff doc counting!
        recs = [
            make_record(
                rec_id=f"klv1_public_fast_core_prose_{i:04d}",
                tier="public",
                slice_name="fast_core",
                domain="prose",
                sub_domain="fineweb_edu_tech_encyclopedic",
                lang="en",
                fmt="text",
                source_key="fineweb_edu_2024",
                source_license="ODC-By-1.0",
                source_row_ref=f"r:{i}",
                text=_synth_text(f"doc{i}", 50),
            )
            for i in range(12)
        ] + [
            make_record(
                rec_id=f"klv1_public_fast_core_agentic_{i:04d}",
                tier="public",
                slice_name="fast_core",
                domain="agentic",
                sub_domain="apigen_structured_fc",
                lang="en",
                fmt="chat",
                source_key="apigen_fc",
                source_license="CC-BY-4.0",
                source_row_ref=f"rg2:row{i}",
                messages=[
                    {"role": "user", "content": _synth_text(f"u{i}", 25)},
                    {"role": "assistant", "content": _synth_text(f"a{i}", 25)},
                ],
            )
            for i in range(8)
        ]

        arrs1, stats1 = pack_standard_slice(recs, tok, eos_id=2, seq_len=128, rows_per_domain_tier=2)
        arrs2, _ = pack_standard_slice(recs, tok, eos_id=2, seq_len=128, rows_per_domain_tier=2)
        for k in arrs1:
            self.assertTrue(np.array_equal(arrs1[k], arrs2[k]), f"Non-deterministic packed array: {k}")

        # Exact doc count parity between doc_token_length_dist and row_meta!
        row_meta_docs = sum(len(m["doc_ids"]) for m in stats1["row_meta"])
        self.assertEqual(stats1["doc_token_length_dist"]["docs_packed"], row_meta_docs)

        ids = arrs1["ids"]
        vm = arrs1["valid_mask"]
        sm = arrs1["score_mask"]
        self.assertFalse(bool(np.any(sm & ~vm)))
        for r in range(ids.shape[0]):
            for t in range(ids.shape[1] - 1):
                if ids[r, t] == 2 or ids[r, t + 1] == 2:
                    self.assertFalse(bool(vm[r, t]))
                    self.assertFalse(bool(sm[r, t]))

        ag_mask = arrs1["domain_ids"] == DOMAIN_TO_ID["agentic"]
        self.assertTrue(bool(ag_mask.any()))
        self.assertLess(int(sm[ag_mask].sum()), int(vm[ag_mask].sum()))

    def test_pack_long_32k_rejects_short_doc_and_packs_exact(self) -> None:
        tok = FakeChatTokenizer()
        short_rec = make_record(
            rec_id="klv1_public_long_32k_canary_scientific_0001",
            tier="public",
            slice_name="long_32k",
            domain="canary_scientific",
            sub_domain="arxiv_long_paper",
            lang="en",
            fmt="text",
            source_key="arxiv_cp",
            source_license="CC-BY-4.0",
            source_row_ref="arxiv:0",
            text=_synth_text("short", 50),
        )
        with self.assertRaises(ValueError):
            pack_long_32k_slice([short_rec], tok, long_seq=128)

        long_rec = make_record(
            rec_id="klv1_public_long_32k_canary_scientific_0002",
            tier="public",
            slice_name="long_32k",
            domain="canary_scientific",
            sub_domain="arxiv_long_paper",
            lang="en",
            fmt="text",
            source_key="arxiv_cp",
            source_license="CC-BY-4.0",
            source_row_ref="arxiv:1",
            text=_synth_text("longsci", 200),
        )
        arrs, _ = pack_long_32k_slice([long_rec], tok, long_seq=128)
        self.assertEqual(arrs["ids"].shape, (1, 128))
        self.assertTrue(bool(arrs["valid_mask"].all()))
        self.assertTrue(bool(arrs["score_mask"].all()))

    def test_pack_long_32k_chat_realmark_score_mask(self) -> None:
        tok = FakeChatTokenizer()
        chat_rec = make_record(
            rec_id="klv1_public_long_32k_realmark_sessions_0001",
            tier="public",
            slice_name="long_32k",
            domain="realmark_sessions",
            sub_domain="realmark_32k_multiturn_session",
            lang="en",
            fmt="chat",
            source_key="realmark_ripal",
            source_license="kindling-first-party",
            source_row_ref="realmark:c=1:L1",
            messages=[
                {"role": "system", "content": _synth_text("sys", 15)},
                {"role": "user", "content": _synth_text("usr1", 30)},
                {"role": "assistant", "content": _synth_text("asst1", 35)},
                {"role": "user", "content": _synth_text("usr2", 30)},
                {"role": "assistant", "content": _synth_text("asst2", 40)},
            ],
        )
        arrs, _ = pack_long_32k_slice([chat_rec], tok, long_seq=128)
        self.assertEqual(arrs["ids"].shape, (1, 128))
        self.assertTrue(bool(arrs["valid_mask"].all()))
        self.assertGreater(int(arrs["score_mask"].sum()), 10)
        self.assertLess(int(arrs["score_mask"].sum()), int(arrs["valid_mask"].sum()))


class TestPairedCompareKL(unittest.TestCase):
    def _make_domains(self, n_per_dom: int = 12) -> list[str]:
        out: list[str] = []
        for d in DOMAINS:
            out.extend([d] * n_per_dom)
        return out

    def test_compare_kl_pass_and_determinism(self) -> None:
        doms = self._make_domains(12)
        rng = np.random.default_rng(7)
        base = rng.uniform(0.08, 0.12, size=len(doms))
        cand = base * 0.96
        r1 = compare_paired_rows(baseline_row_kl=base, candidate_row_kl=cand, row_domains=doms, n_boot=2000, seed=42)
        r2 = compare_paired_rows(baseline_row_kl=base, candidate_row_kl=cand, row_domains=doms, n_boot=2000, seed=42)
        self.assertEqual(r1["verdict"], "PASS")
        self.assertEqual(r1["regressions"], [])
        self.assertEqual(r1["macro_all"]["ci95_rel_pct"], r2["macro_all"]["ci95_rel_pct"])
        self.assertIn("VERDICT: PASS", format_report_table(r1))

    def test_compare_kl_rejects_zero_sum_shift_on_canary_realmark_public_and_position(self) -> None:
        doms = self._make_domains(10)
        n = len(doms)
        tiers = ["public" if i % 2 == 0 else "private_vault" for i in range(n)]
        base = np.full(n, 0.10)

        # Public tier regresses +20% while private_vault improves -60% -> MUST REJECT (tier:public)!
        cand_pub = np.where(np.array(tiers) == "public", 0.12, 0.04)
        res_pub = compare_paired_rows(
            baseline_row_kl=base, candidate_row_kl=cand_pub, row_domains=doms, row_tiers=tiers, n_boot=1000, seed=42
        )
        self.assertEqual(res_pub["verdict"], "REJECT")
        self.assertIn("tier:public", {r["scope"] for r in res_pub["regressions"]})

        # 8192_plus position bucket regresses while short positions improve -> MUST REJECT (pos_bucket:8192_plus)!
        pb_base = {"0_512": np.full(n, 0.10), "8192_plus": np.full(n, 0.10)}
        pb_cand = {"0_512": np.full(n, 0.05), "8192_plus": np.full(n, 0.12)}
        res_pos = compare_paired_rows(
            baseline_row_kl=base,
            candidate_row_kl=np.full(n, 0.06),
            row_domains=doms,
            pos_bucket_kl_base=pb_base,
            pos_bucket_kl_cand=pb_cand,
            n_boot=1000,
            seed=42,
        )
        self.assertEqual(res_pos["verdict"], "REJECT")
        self.assertIn("pos_bucket:8192_plus", {r["scope"] for r in res_pos["regressions"]})

    def test_compare_kl_exact_parity_with_macro_kl_summary_on_unequal_scored_lengths(self) -> None:
        # 90 rows with 1 scored token (0.10 -> 0.05) + 10 rows with 100 scored tokens (0.10 -> 0.20) per domain.
        di = np.repeat(np.arange(10), 100)
        m = np.zeros((1000, 100), dtype=np.bool_)
        m[:, 0] = True
        m[::10, :] = True
        a = np.full((1000, 100), 0.10, dtype=np.float64)
        c = np.full((1000, 100), 0.05, dtype=np.float64)
        c[::10, :] = 0.20

        pack_delta = macro_kl_summary(c, m, di)["macro_kl_all_domains"] - macro_kl_summary(a, m, di)["macro_kl_all_domains"]
        row_tokens = m.sum(axis=1)
        out = compare_paired_rows(
            baseline_row_kl=a[:, 0],
            candidate_row_kl=c[:, 0],
            row_domains=[DOMAINS[i] for i in di],
            row_tokens=row_tokens,
            n_boot=1000,
            seed=42,
        )
        self.assertAlmostEqual(out["macro_all"]["delta_abs"], pack_delta, places=10)
        self.assertGreater(pack_delta, 0.08)
        self.assertEqual(out["verdict"], "REJECT")

    def test_compare_kl_zero_baseline_regression_no_warning_and_rejects(self) -> None:
        doms = self._make_domains(10)
        n = len(doms)
        base = np.full(n, 0.10)
        base[10:20] = 0.0  # realmark_sessions baseline = 0
        cand = np.full(n, 0.07)
        cand[10:20] = 0.02  # realmark_sessions regresses +0.02 nats from 0.0!
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = compare_paired_rows(baseline_row_kl=base, candidate_row_kl=cand, row_domains=doms, n_boot=1000, seed=42)
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [], f"Unexpected RuntimeWarnings: {runtime_warns}")
        self.assertEqual(res["verdict"], "REJECT")
        self.assertIn("domain:realmark_sessions", {r["scope"] for r in res["regressions"]})

    def test_compare_kl_mixed_zero_baseline_regression_rejects_via_paired_excess(self) -> None:
        # Reproduce mixed-zero baseline: 43 rows at 0.0 and 1 row at 0.001 in realmark_sessions,
        # all regressing by +0.02 while every other domain improves from 0.10 -> 0.02.
        doms: list[str] = []
        base_vals: list[float] = []
        cand_vals: list[float] = []
        for d in DOMAINS:
            cnt = 44 if d == "realmark_sessions" else 42
            doms.extend([d] * cnt)
            if d == "realmark_sessions":
                base_vals.extend([0.001] + [0.0] * 43)
                cand_vals.extend([0.021] + [0.02] * 43)
            else:
                base_vals.extend([0.10] * cnt)
                cand_vals.extend([0.02] * cnt)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = compare_paired_rows(
                baseline_row_kl=np.array(base_vals),
                candidate_row_kl=np.array(cand_vals),
                row_domains=doms,
                n_boot=2000,
                seed=20261216,
            )
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [], f"Unexpected RuntimeWarnings: {runtime_warns}")
        self.assertEqual(res["verdict"], "REJECT")
        self.assertIn("domain:realmark_sessions", {r["scope"] for r in res["regressions"]})
        self.assertGreater(res["by_domain"]["realmark_sessions"]["ci95_rel_excess_lo"], 0.0)

    def test_compare_kl_inconclusive_reason_distinguishes_subthreshold_drift_and_ties(self) -> None:
        doms = self._make_domains(10)
        base = np.full(len(doms), 0.10)
        res_small_reg = compare_paired_rows(
            baseline_row_kl=base, candidate_row_kl=base + 0.0003, row_domains=doms, n_boot=500, seed=42
        )
        self.assertEqual(res_small_reg["verdict"], "INCONCLUSIVE")
        self.assertNotIn("spans 0", res_small_reg["verdict_reason"])
        self.assertIn("below regression threshold", res_small_reg["verdict_reason"])

        res_ties = compare_paired_rows(
            baseline_row_kl=base, candidate_row_kl=base, row_domains=doms, n_boot=500, seed=42
        )
        self.assertEqual(res_ties["verdict"], "INCONCLUSIVE")
        self.assertIn("spans 0", res_ties["verdict_reason"])

    def test_compare_kl_cli_rejects_wrongrows_nomask_and_enforces_full_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. Mismatched row_tiers / row_slices / row_ids -> non-zero exit
            b_json = d / "b.json"
            c_json = d / "c.json"
            b_json.write_text(json.dumps({"row_domains": ["code"], "row_kl": [0.1], "row_tiers": ["public"], "row_slices": ["long_32k"], "row_ids": ["a"]}))
            c_json.write_text(json.dumps({"row_domains": ["code"], "row_kl": [0.05], "row_tiers": ["private_vault"], "row_slices": ["full_extension"], "row_ids": ["b"]}))
            r1 = subprocess.run(
                [sys.executable, str(REPO_ROOT / "quant/kl_eval/compare_kl.py"), "--baseline", str(b_json), "--candidate", str(c_json)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r1.returncode, 0)

            # 2. All-False score_mask in .npz -> non-zero exit
            n = 20
            base_npz = d / "base.npz"
            cand_npz = d / "cand.npz"
            common = {
                "domain_ids": np.repeat(np.arange(10), 2),
                "tier_ids": np.tile([0, 1], 10),
                "kl_per_pos": np.full((n, 10), 0.1),
                "pos_buckets": np.tile([0] * 9 + [3], (n, 1)),
                "row_slices": np.array(["long_32k"] * n),
            }
            np.savez(base_npz, **common, score_mask=np.ones((n, 10), dtype=np.bool_))
            np.savez(cand_npz, **common, score_mask=np.zeros((n, 10), dtype=np.bool_))
            r2 = subprocess.run(
                [sys.executable, str(REPO_ROOT / "quant/kl_eval/compare_kl.py"), "--baseline", str(base_npz), "--candidate", str(cand_npz)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r2.returncode, 0)

            # 3. NPZ with row_slices loads by_slice and rejects --require-full-release when missing slices/buckets
            cand_ok = d / "cand_ok.npz"
            np.savez(cand_ok, **{**common, "kl_per_pos": np.full((n, 10), 0.08)}, score_mask=np.ones((n, 10), dtype=np.bool_))
            loaded = _load_kl_input(cand_ok)
            self.assertEqual(loaded["row_slices"], ["long_32k"] * n)
            r3 = subprocess.run(
                [sys.executable, str(REPO_ROOT / "quant/kl_eval/compare_kl.py"), "--baseline", str(base_npz), "--candidate", str(cand_ok), "--require-full-release"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r3.returncode, 0)

            # 4. Tiny 10-row JSON, raw JSON score_mask mismatch, and duplicate row_ids / bad pack_sha256 MUST fail
            tiny = {
                "row_domains": list(DOMAINS),
                "row_tiers": list(TIERS) * 5,
                "row_slices": list(SLICES) * 3 + [SLICES[0]],
                "row_kl": [0.1] * 10,
                "pos_bucket_kl": {k: [0.1] for k in POS_BUCKET_NAMES},
            }
            tiny_c = dict(tiny, row_kl=[0.09] * 10, pos_bucket_kl={k: [0.09] for k in POS_BUCKET_NAMES})
            for tag, b_obj, c_obj, extra_args in (
                ("tiny", tiny, tiny_c, ["--require-full-release"]),
                ("jsonmask", dict(tiny, score_mask=[[True]] * 10), dict(tiny_c, score_mask=[[False]] * 10), []),
                ("dup", dict(tiny, row_ids=["x"] * 10, pack_sha256="x"), dict(tiny_c, row_ids=["x"] * 10, pack_sha256="x"), []),
            ):
                bp = d / f"{tag}_b.json"
                cp = d / f"{tag}_c.json"
                bp.write_text(json.dumps(b_obj), encoding="utf-8")
                cp.write_text(json.dumps(c_obj), encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, str(REPO_ROOT / "quant/kl_eval/compare_kl.py"), "--baseline", str(bp), "--candidate", str(cp), *extra_args],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(proc.returncode, 0, f"Case {tag} should have failed closed")

    def test_macro_kl_summary_is_unweighted_across_domains(self) -> None:
        kl = np.zeros((2, 100), dtype=np.float64)
        sm = np.zeros((2, 100), dtype=np.bool_)
        kl[0, :100] = 0.10
        sm[0, :100] = True
        kl[1, :10] = 0.90
        sm[1, :10] = True
        dom = np.array([DOMAIN_TO_ID["agentic"], DOMAIN_TO_ID["canary_literary"]], dtype=np.int16)
        tier = np.array([0, 1], dtype=np.int8)
        pos = make_pos_buckets(2, 101)
        res = macro_kl_summary(kl, sm, dom, tier_ids=tier, pos_buckets=pos)
        self.assertAlmostEqual(res["macro_kl_all_domains"], 0.50, places=6)
        self.assertAlmostEqual(res["macro_kl_core_domains"], 0.10, places=6)
        self.assertAlmostEqual(res["macro_kl_canary_domains"], 0.90, places=6)
        self.assertAlmostEqual(res["by_tier"]["public"], 0.10, places=6)
        self.assertAlmostEqual(res["by_tier"]["private_vault"], 0.90, places=6)


class TestFailClosedAudit(unittest.TestCase):
    def test_audit_packed_rejects_zero_scored_stale_manifest_and_missing_refs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth"
            p.mkdir()
            fake_manifest = {
                "model_label": "synth",
                "vocab_size": 100,
                "tiers": ["public", "private_vault"],
                "totals": {
                    "fast_core_tokens": 286_720,
                    "fast_core_valid_tokens": 200_000,
                    "fast_core_scored_tokens": 180_000,
                    "full_standard_tokens": 860_160,
                    "long_32k_tokens": 393_216,
                    "full_release_total_tokens": 1_253_376,
                    "full_release_valid_tokens": 1_000_000,
                    "full_release_scored_tokens": 900_000,
                },
                "slices": {},
                "files": {},
            }
            (p / "pack_manifest.json").write_text(json.dumps(fake_manifest), encoding="utf-8")
            for sl, n, seq in (("fast_core", 1, 32), ("full_extension", 1, 32), ("full_standard", 2, 32), ("long_32k", 8, 32768)):
                np.save(p / f"{sl}_ids.npy", np.ones((n, seq), dtype=np.int32))
                np.save(p / f"{sl}_valid_mask.npy", np.ones((n, seq - 1), dtype=np.bool_))
                np.save(p / f"{sl}_score_mask.npy", np.zeros((n, seq - 1), dtype=np.bool_))
                np.save(p / f"{sl}_domain_ids.npy", np.zeros(n, dtype=np.int16))
                np.save(p / f"{sl}_tier_ids.npy", np.zeros(n, dtype=np.int8))
                np.save(p / f"{sl}_pos_buckets.npy", make_pos_buckets(n, seq))
            res = audit.audit_packed_model(p, ref_token_arrays={"missing": Path(td) / "nonexistent.npy"})
            self.assertFalse(res["passed"])
            self.assertGreater(res["integrity_errors_count"], 0)
            self.assertGreater(len(res["missing_or_empty_refs"]), 0)

    def test_audit_raw_fails_closed_when_refs_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = audit.audit_raw_corpus(Path(td), ref_inventory={"calib_sources_dirs": [("1x", Path(td) / "missing")]})
            self.assertFalse(res["passed"])
            self.assertGreater(len(res["missing_or_empty_refs"]), 0)

    def test_audit_cli_fails_closed_on_missing_packed_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "out.json"
            r = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/audit.py"),
                    "--corpus",
                    str(Path(td) / "missing_corpus"),
                    "--packed-qwen4",
                    str(Path(td) / "missing_pack"),
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r.returncode, 0)

    def test_refs_discovery_surfaces_missing_and_unreadable_npys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            inv_missing = refs.discover_reference_inventory(ws_root=ws, mdl_root=ws / "models", hub_cache=ws / "hub")
            self.assertTrue(inv_missing["all_discovery_errors"])

            model_dir = ws / "refs" / "models" / "sample-model"
            model_dir.mkdir(parents=True)
            (model_dir / "corrupt.npy").write_bytes(b"not a valid npy file")
            paths, errs = refs._discover_token_npys(model_dir)
            self.assertEqual(paths, [])
            self.assertTrue(any("unreadable_npy" in e for e in errs))

    def test_refs_and_audit_reject_missing_required_npy_sha256_in_config_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            npy_dir = ws / "model_refs"
            npy_dir.mkdir(parents=True)
            sample = np.arange(100, 140, dtype=np.int32)[None, :]
            present_names = ("calib_a.npy", "calib_b.npy")
            for fname in present_names:
                np.save(npy_dir / fname, sample)
            req_hashes = [refs.filename_sha256(n) for n in (*present_names, "missing_ref.npy")]
            cfg = {
                "calib_sources_dirs": [["calib_1x", str(ws / "calib")]],
                "models": {
                    "sample-model": {
                        "tokenizer_dir": str(ws / "tok"),
                        "npy_dirs": [str(npy_dir)],
                        "required_npy_name_sha256s": req_hashes,
                    }
                },
            }
            cfg_path = ws / "ref_inventory.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            inv = refs.discover_reference_inventory(ref_inventory_path=cfg_path)
            m_errs = inv["models"]["sample-model"]["discovery_errors"]
            self.assertEqual(
                [e for e in m_errs if e.startswith("missing_required_npy_name_sha256:")],
                [f"missing_required_npy_name_sha256:sample-model:{refs.filename_sha256('missing_ref.npy')}"],
            )
            self.assertTrue(any("missing_required_npy_name_sha256:" in e for e in inv["all_discovery_errors"]))

    def test_compare_kl_rejects_inconsistent_row_vs_bucket_scores_standalone(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. Explicit pos_bucket_rows + pos_bucket_tokens where weighted mean (0.10) != row_kl (0.07)
            bad_weighted = {
                "row_domains": ["code", "prose"],
                "row_kl": [0.07, 0.07],
                "row_tokens": [100, 100],
                "pos_bucket_kl": {"0_512": [0.10, 0.10], "512_2048": [0.10, 0.10]},
                "pos_bucket_rows": {"0_512": [0, 1], "512_2048": [0, 1]},
                "pos_bucket_tokens": {"0_512": [60, 40], "512_2048": [40, 60]},
            }
            p_bad = d / "bad_weighted.json"
            p_bad.write_text(json.dumps(bad_weighted), encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_kl_input(p_bad)

            # 2. Exact weighted reconciliation passes (0.6*0.05 + 0.4*0.10 = 0.07; 0.4*0.05 + 0.6*0.10 = 0.08)
            good_weighted = dict(
                bad_weighted,
                row_kl=[0.07, 0.08],
                pos_bucket_kl={"0_512": [0.05, 0.05], "512_2048": [0.10, 0.10]},
            )
            p_good = d / "good_weighted.json"
            p_good.write_text(json.dumps(good_weighted), encoding="utf-8")
            loaded = _load_kl_input(p_good)
            self.assertEqual(loaded["row_kl"], [0.07, 0.08])

            # 3. Without pos_bucket_rows/tokens, row_kl outside [min_bucket, max_bucket] fails closed
            bad_hull = {
                "row_domains": ["code", "prose"],
                "row_kl": [0.07, 0.07],
                "pos_bucket_kl": {"0_512": [0.10, 0.10], "512_2048": [0.12, 0.11]},
            }
            p_hull = d / "bad_hull.json"
            p_hull.write_text(json.dumps(bad_hull), encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_kl_input(p_hull)

    def test_audit_rejects_attribution_tamper_swapped_model_and_omitted_second_pack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. Tampered licenses_attribution.jsonl field (IDs match, license tampered) -> manifest_errors > 0
            rec = make_record(
                rec_id="klv1_public_fast_core_prose_0001",
                tier="public",
                slice_name="fast_core",
                domain="prose",
                sub_domain="fineweb_edu_tech_encyclopedic",
                lang="en",
                fmt="text",
                source_key="fineweb_edu_2024",
                source_license="ODC-By-1.0",
                source_row_ref="r:0",
                text=_synth_text("attrdoc", 30),
            )
            pub_dir = d / "public"
            pub_dir.mkdir()
            (pub_dir / "fast_core.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            (pub_dir / "full_extension.jsonl").write_text("", encoding="utf-8")
            (pub_dir / "long_32k.jsonl").write_text("", encoding="utf-8")
            (pub_dir / "corpus_manifest.json").write_text(json.dumps({"tier": "public", "files": {}}), encoding="utf-8")
            bad_attr = {
                "id": rec["id"],
                "domain": rec["domain"],
                "slice": rec["slice"],
                "source_dataset": rec["source_dataset"],
                "source_revision": rec["source_revision"],
                "source_license": "MIT",  # tampered!
                "source_row_ref": rec["source_row_ref"],
            }
            (pub_dir / "licenses_attribution.jsonl").write_text(json.dumps(bad_attr) + "\n", encoding="utf-8")
            raw_res = audit.audit_raw_corpus(d, ref_inventory=None, allow_missing_refs=True)
            self.assertFalse(raw_res["passed"])
            self.assertTrue(any("field mismatch" in e for e in raw_res["manifest_errors_sample"]))

            # 2. Swapped model_label / tokenizer_json_sha256 fails audit_packed_model
            corpus_dir = REPO_ROOT / "corpus_v1"
            ds_pack = corpus_dir / "packed" / "deepseek-v4.1-flash-1214"
            if ds_pack.exists():
                swapped = audit.audit_packed_model(
                    ds_pack,
                    allow_missing_refs=True,
                    expected_model_label="qwen4-35b-a3b",
                )
                self.assertFalse(swapped["passed"])
                self.assertTrue(any("model_label mismatch" in e for e in swapped["integrity_errors_sample"]))

            # 3. Omitting --packed-ds41 without --raw-only fails audit.py CLI
            out_json = d / "cli_out.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/audit.py"),
                    "--corpus",
                    str(corpus_dir if corpus_dir.exists() else d),
                    "--packed-qwen4",
                    str(ds_pack if ds_pack.exists() else d / "missing"),
                    "--allow-missing-refs",
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_load_existing_public_rejects_empty_shards_and_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Missing manifest -> FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                build_corpus._load_existing_public_into_filter(p, NgramFilter())
            # Empty shards + manifest -> ValueError
            files_meta = {}
            for sl in SLICES:
                fp = p / f"{sl}.jsonl"
                fp.write_text("", encoding="utf-8")
                files_meta[f"{sl}.jsonl"] = {"sha256": sha256_file(fp), "bytes": 0, "docs": 0, "chars": 0}
            (p / "corpus_manifest.json").write_text(json.dumps({"tier": "public", "files": files_meta}), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_corpus._load_existing_public_into_filter(p, NgramFilter())


class TestBuiltCorpusV1Artifacts(unittest.TestCase):
    """Live on-disk verification of built corpus_v1 artifacts (never trusts stale receipt JSON alone)."""

    def test_live_raw_and_packed_corpus_v1_invariants(self) -> None:
        corpus_dir = REPO_ROOT / "corpus_v1"
        if not (corpus_dir / "public" / "fast_core.jsonl").exists():
            self.skipTest("corpus_v1 not built in this checkout (CPU-only CI mode)")

        # 1. Live raw corpus check (manifests, SHA-256s, schemas, internal disjointness, domains/langs)
        raw_live = audit.audit_raw_corpus(corpus_dir, ref_inventory=None, allow_missing_refs=True)
        raw_doc_index = raw_live.pop("_raw_doc_index")
        self.assertTrue(raw_live["passed"], f"Live raw corpus audit failed: {raw_live}")
        self.assertEqual(raw_live["schema_errors_count"], 0)
        self.assertEqual(raw_live["manifest_errors_count"], 0)
        self.assertEqual(raw_live["missing_domains"], [])
        self.assertEqual(raw_live["internal_disjointness"]["total_leaks"], 0)
        self.assertEqual(set(raw_live["canary_domains_covered"]), set(CANARY_DOMAINS))
        self.assertTrue(set(MULTILINGUAL_LANGS.keys()).issubset(set(raw_live["multilingual_langs_covered"])))
        self.assertTrue(set(CODE_LANGUAGES).issubset(set(raw_live["code_langs_covered"])))

        # 2. Live packed model integrity check on both Qwen4 and DeepSeek-V4.1 (all 24 .npy SHA-256s,
        #    full_standard concat parity, masks, row_meta parity, docs_packed parity, internal 16-gram 0-overlap)
        packed_root = corpus_dir / "packed"
        for model_name in ("qwen4-35b-a3b", "deepseek-v4.1-flash-1214"):
            pdir = packed_root / model_name
            self.assertTrue(pdir.exists(), f"Missing packed model dir: {pdir}")
            rep = audit.audit_packed_model(pdir, raw_doc_index=raw_doc_index, allow_missing_refs=True)
            self.assertTrue(rep["passed"], f"Live packed audit failed for {model_name}: {rep}")
            self.assertGreaterEqual(rep["verified_files"], 24)
            self.assertEqual(rep["integrity_errors_count"], 0)
            self.assertGreaterEqual(rep["totals"]["full_release_total_tokens"], 1_000_000)
            self.assertGreaterEqual(rep["totals"]["fast_core_tokens"], 250_000)
            self.assertLessEqual(rep["totals"]["fast_core_tokens"], 300_000)
            self.assertGreaterEqual(rep["totals"]["long_32k_tokens"], 262_144)
            self.assertEqual(sum(rep["internal_token_id_16gram_overlap"].values()), 0)

        # 3. Also verify audit_receipt.json matches full external decontamination pass
        receipt_path = corpus_dir / "audit_receipt.json"
        self.assertTrue(receipt_path.exists(), "Missing corpus_v1/audit_receipt.json")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertTrue(receipt["passed"], f"audit_receipt.json failed: {receipt}")
        self.assertEqual(receipt["raw_corpus_audit"]["external_lexical_total_overlap"], 0)
        self.assertEqual(receipt["raw_corpus_audit"]["missing_or_empty_refs"], [])
        self.assertGreaterEqual(len(receipt["packed_model_audits"]), 2)
        for model_name, rep in receipt["packed_model_audits"].items():
            self.assertTrue(rep["passed"], f"Receipt failed for {model_name}")
            self.assertEqual(rep["missing_or_empty_refs"], [])
            self.assertEqual(sum(v["overlap_16grams"] for v in rep["external_token_id_16gram_audit"].values()), 0)

    def test_live_compare_kl_packed_dir_binding_pass_reject_and_tamper(self) -> None:
        pdir = REPO_ROOT / "corpus_v1" / "packed" / "qwen4-35b-a3b"
        if not (pdir / "pack_manifest.json").exists():
            self.skipTest("corpus_v1 packed artifacts not built in this checkout")

        meta = json.loads((pdir / "row_meta.json").read_text(encoding="utf-8"))
        pack_sha = sha256_file(pdir / "pack_manifest.json")

        def build_payload(kind: str) -> dict[str, Any]:
            x: dict[str, Any] = {
                "row_domains": [],
                "row_tiers": [],
                "row_slices": [],
                "row_ids": [],
                "row_tokens": [],
                "row_kl": [],
                "pack_sha256": pack_sha,
                "pos_bucket_kl": {k: [] for k in POS_BUCKET_NAMES},
                "pos_bucket_tokens": {k: [] for k in POS_BUCKET_NAMES},
                "pos_bucket_rows": {k: [] for k in POS_BUCKET_NAMES},
            }
            h_sm = hashlib.sha256()
            h_pb = hashlib.sha256()
            rm_idx = 0
            for sl in SLICES:
                sm = np.load(pdir / f"{sl}_score_mask.npy")
                pb = np.load(pdir / f"{sl}_pos_buckets.npy")
                h_sm.update(np.ascontiguousarray(sm).tobytes())
                h_pb.update(np.ascontiguousarray(pb).tobytes())
                for m, sm_r, pb_r in zip(meta[sl], sm, pb):
                    dom = m["domain"]
                    g_idx = len(x["row_kl"])
                    if kind == "base_mixed":
                        kl = (0.001 if rm_idx == 0 else 0.0) if dom == "realmark_sessions" else 0.10
                    elif kind == "cand_mixed":
                        kl = ((0.001 if rm_idx == 0 else 0.0) + 0.02) if dom == "realmark_sessions" else 0.02
                    elif kind == "base_ok":
                        kl = 0.10
                    else:
                        kl = 0.08
                    if dom == "realmark_sessions":
                        rm_idx += 1
                    x["row_domains"].append(dom)
                    x["row_tiers"].append(m["tier"])
                    x["row_slices"].append(sl)
                    x["row_ids"].append(f"{sl}:{m['row']}")
                    x["row_tokens"].append(int(sm_r.sum()))
                    x["row_kl"].append(kl)
                    for bid, bname in enumerate(POS_BUCKET_NAMES):
                        cnt = int(((pb_r == bid) & sm_r).sum())
                        if cnt > 0:
                            x["pos_bucket_kl"][bname].append(kl)
                            x["pos_bucket_rows"][bname].append(g_idx)
                            x["pos_bucket_tokens"][bname].append(cnt)
            x["private_binding"] = pack_corpus.private_score_binding(
                json.loads((pdir / "pack_manifest.json").read_text()), pack_sha,
                {sl: emit_scores._load_slice_bundle(pdir, sl) for sl in SLICES}, SLICES)
            x["score_mask_sha256"] = h_sm.hexdigest()
            x["pos_buckets_sha256"] = h_pb.hexdigest()
            return x

        base_ok = build_payload("base_ok")
        cand_ok = build_payload("cand_ok")
        base_mix = build_payload("base_mixed")
        cand_mix = build_payload("cand_mixed")

        binding = verify_inputs_against_packed_dir(base_ok, pdir)
        self.assertEqual(binding["model_label"], "qwen4-35b-a3b")
        self.assertEqual(binding["rows"], 432)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            b_ok_p, c_ok_p = d / "b_ok.json", d / "c_ok.json"
            b_mix_p, c_mix_p = d / "b_mix.json", d / "c_mix.json"
            b_ok_p.write_text(json.dumps(base_ok), encoding="utf-8")
            c_ok_p.write_text(json.dumps(cand_ok), encoding="utf-8")
            b_mix_p.write_text(json.dumps(base_mix), encoding="utf-8")
            c_mix_p.write_text(json.dumps(cand_mix), encoding="utf-8")

            # Bound PASS on uniform improvement
            out_pass = d / "pass.json"
            r_pass = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/compare_kl.py"),
                    "--baseline", str(b_ok_p),
                    "--candidate", str(c_ok_p),
                    "--packed-dir", str(pdir),
                    "--require-full-release",
                    "--bootstrap", "1000",
                    "--out", str(out_pass),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(r_pass.returncode, 0, r_pass.stderr)
            self.assertEqual(json.loads(out_pass.read_text())["verdict"], "PASS")

            # Bound REJECT on mixed-zero RealMark regression
            out_rej = d / "rej.json"
            r_rej = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/compare_kl.py"),
                    "--baseline", str(b_mix_p),
                    "--candidate", str(c_mix_p),
                    "--packed-dir", str(pdir),
                    "--require-full-release",
                    "--bootstrap", "1000",
                    "--out", str(out_rej),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(r_rej.returncode, 1, r_rej.stderr)
            rej_obj = json.loads(out_rej.read_text())
            self.assertEqual(rej_obj["verdict"], "REJECT")
            self.assertIn("domain:realmark_sessions", {r["scope"] for r in rej_obj["regressions"]})

            # Tampered row_ids fails binding
            bad = dict(base_ok, row_ids=list(reversed(base_ok["row_ids"])))
            with self.assertRaises(ValueError):
                verify_inputs_against_packed_dir(bad, pdir)

            # Omitting *_ids.npy and *_valid_mask.npy from --packed-dir MUST fail closed
            mini_dir = d / "noids_pack"
            mini_dir.mkdir()
            for fp in pdir.iterdir():
                if fp.name.endswith(("_ids.npy", "_valid_mask.npy")) and not fp.name.endswith(
                    ("_tier_ids.npy", "_domain_ids.npy")
                ):
                    continue
                (mini_dir / fp.name).symlink_to(fp.resolve())
            r_noids = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/compare_kl.py"),
                    "--baseline", str(b_ok_p),
                    "--candidate", str(c_ok_p),
                    "--packed-dir", str(mini_dir),
                    "--require-full-release",
                    "--bootstrap", "200",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r_noids.returncode, 0, "Omitting *_ids/*_valid_mask must fail closed")

            # Inconsistent candidate row_kl (0.07) vs unchanged pos_bucket_kl (0.10) MUST fail closed
            cand_inconsistent = json.loads(json.dumps(cand_ok))
            cand_inconsistent["row_kl"] = [0.07] * len(cand_inconsistent["row_kl"])
            cand_inconsistent["pos_bucket_kl"] = {k: [0.10] * len(v) for k, v in cand_inconsistent["pos_bucket_kl"].items()}
            c_inc_p = d / "c_inconsistent.json"
            c_inc_p.write_text(json.dumps(cand_inconsistent), encoding="utf-8")
            r_inc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "quant/kl_eval/compare_kl.py"),
                    "--baseline", str(b_ok_p),
                    "--candidate", str(c_inc_p),
                    "--packed-dir", str(pdir),
                    "--require-full-release",
                    "--bootstrap", "200",
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r_inc.returncode, 0, "Inconsistent row_kl vs pos_bucket_kl must fail closed")


if __name__ == "__main__":
    unittest.main()


def _make_synth_packed_dir(
    root: Path,
    *,
    seq_std: int = 32,
    seq_long: int = 128,
    n_fast: int = 20,
    n_ext: int = 20,
    n_long: int = 4,
    dropped_turn_docs: int = 0,
    leaked_path: str | None = None,
    include_calib_trap: bool = False,
    dedicated_trap: bool = False,
) -> Path:
    """Build a complete self-consistent synthetic packed directory on disk for v1 tests."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    def _build_slice(sl: str, n_rows: int, seq_len: int, base_tok: int) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        ids = np.arange(base_tok, base_tok + n_rows * seq_len, dtype=np.int32).reshape(n_rows, seq_len)
        vm = np.ones((n_rows, seq_len - 1), dtype=np.bool_)
        sm = np.ones((n_rows, seq_len - 1), dtype=np.bool_)
        # Leave prefix unscored on every row to test valid_mask vs score_mask separation
        sm[:, :4] = False
        doms = np.array([(i // 2) % len(DOMAINS) for i in range(n_rows)], dtype=np.int16)
        tiers = np.array([i % 2 for i in range(n_rows)], dtype=np.int8)
        if include_calib_trap and sl == "fast_core" and n_rows >= 4:
            tiers[-2:] = 2
        pb = make_pos_buckets(n_rows, seq_len)
        rm = [
            {
                "row": r,
                "domain": DOMAINS[int(doms[r])],
                "tier": {0: "public", 1: "private_vault", 2: "calib_trap"}[int(tiers[r])],
                "valid_tokens": int(vm[r].sum()),
                "scored_tokens": int(sm[r].sum()),
                "doc_ids": [f"{sl}_doc_{r}"],
            }
            for r in range(n_rows)
        ]
        return {"ids": ids, "valid_mask": vm, "score_mask": sm, "fork_mask": sm.copy(),
                "domain_ids": doms, "tier_ids": tiers, "pos_buckets": pb}, rm

    fc, rm_fc = _build_slice("fast_core", n_fast, seq_std, 100)
    fe, rm_fe = _build_slice("full_extension", n_ext, seq_std, 100_000)
    fs = {k: np.concatenate([fc[k], fe[k]], axis=0) for k in fc}
    l32, rm_l32 = _build_slice("long_32k", n_long, seq_long, 200_000)

    bundles = {"fast_core": fc, "full_extension": fe, "full_standard": fs, "long_32k": l32}
    rows = {"fast_core": rm_fc, "full_extension": rm_fe, "long_32k": rm_l32}
    if dedicated_trap:
        bundles["calib_trap"], rows["calib_trap"] = _build_slice("calib_trap", 1, seq_std, 100)
        bundles["calib_trap"]["tier_ids"][:] = 2
        rows["calib_trap"][0]["tier"] = "calib_trap"
    files_manifest: dict[str, dict[str, Any]] = {}
    for pref, b in bundles.items():
        files_manifest[pref] = {}
        for k, arr in b.items():
            fname = f"{pref}_{k}.npy"
            fp = root / fname
            np.save(fp, arr)
            files_manifest[pref][fname] = {
                "sha256": sha256_file(fp),
                "bytes": fp.stat().st_size,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }

    slices_manifest = {}
    for sl in SLICES:
        b = bundles[sl]
        slices_manifest[sl] = {
            "total_tokens": int(b["ids"].size),
            "valid_tokens": int(b["valid_mask"].sum()),
            "scored_tokens": int(b["score_mask"].sum()),
            "dropped_turn_docs": dropped_turn_docs if sl == "fast_core" else 0,
        }

    manifest: dict[str, Any] = {
        "model_label": "synth-model",
        "vocab_size": 500_000,
        "tiers": ["public", "private_vault"] + (["calib_trap"] if include_calib_trap else []),
        "dropped_turn_docs": dropped_turn_docs,
        "control_token_ids": [105, 106, 107],
        "files": files_manifest,
        "slices": slices_manifest,
        "totals": {
            "fast_core_tokens": int(fc["ids"].size),
            "fast_core_valid_tokens": int(fc["valid_mask"].sum()),
            "fast_core_scored_tokens": int(fc["score_mask"].sum()),
            "full_standard_tokens": int(fs["ids"].size),
            "long_32k_tokens": int(l32["ids"].size),
            "full_release_total_tokens": int(fs["ids"].size + l32["ids"].size),
            "full_release_valid_tokens": int(fs["valid_mask"].sum() + l32["valid_mask"].sum()),
            "full_release_scored_tokens": int(fs["score_mask"].sum() + l32["score_mask"].sum()),
        },
    }
    if leaked_path is not None:
        manifest["source_dir"] = leaked_path
    from quant.kl_eval.private_vault import compute_salted_merkle_commitment
    vc = compute_salted_merkle_commitment(["a"*64], salt_hex="f"*64)
    (root / "row_meta.json").write_text(json.dumps(rows))
    lut = pack_corpus._save_bundle(root, "vocab", {"token_classes": np.zeros(500_000, np.int8)})
    manifest.update(
        row_meta_sha256=sha256_file(root / "row_meta.json"),
        vocab_token_classes_file=dict(lut["vocab_token_classes.npy"], name="vocab_token_classes.npy"),
        tokenizer_fingerprint_sha256="b"*64, private_pack_salt_hex="e"*64, vault_commitment=vc,
        vault_commit_sha256=vc["commitment_sha256"], merkle_root=vc["merkle_root"],
        public_binding={}, private_binding={},
    )
    for name, b in bundles.items():
        pub = pack_corpus._compute_public_binding_for_arrays(name, b)
        priv = pack_corpus._compute_private_binding_for_arrays(name, b, "e"*64, vc)
        if pub:
            manifest["public_binding"][name] = pub
        if priv:
            manifest["private_binding"][name] = priv
    manifest["pack_content_sha256"] = pack_corpus.pack_content_sha256(manifest)
    (root / "pack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


class TestQuantMarkV1Upgrades(unittest.TestCase):
    def test_aux_must_match_pack_arm_rows_masks_counts_kl_and_contents(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_synth_packed_dir(Path(td) / "pack")
            sm = np.load(root / "fast_core_score_mask.npy")
            kl = np.where(sm, np.arange(sm.shape[1]), 0.)
            rows = dict(row_top1_match=np.full(len(sm), .25), row_tokens=sm.sum(1),
                        row_kl=kl[:, 4:].mean(1))
            sl = ("fast_core",)
            def build(aux, scores=kl, arm="candidate"):
                return build_bound_score_payload(root, {"fast_core": scores}, slices=sl,
                    metadata={"arm": arm}, slice_row_aux={"fast_core": aux})
            with self.assertRaises(ValueError):
                build(rows)
            bound = emit_scores.bind_aux_metrics(rows, kl, root, sl, "candidate")
            self.assertEqual(build(bound)["row_top1_match"][0], .25)
            for bad in (dict(bound, row_top1_match=np.full(len(sm), .99)),
                        {k:v[::-1] for k, v in bound.items()}):
                with self.assertRaises(ValueError):
                    build(bad)
            with self.assertRaises(ValueError):
                build(bound, arm="other")
            with self.assertRaises(ValueError):
                build(bound, scores=np.where(sm, kl[:, ::-1], 0.))
            same_means = kl.copy()
            same_means[:, 4:] = same_means[:, 4:][:, ::-1]
            with self.assertRaises(ValueError):
                build(bound, scores=same_means)
            for k in ("row_kl", "row_tokens"):
                with self.assertRaises(ValueError):
                    emit_scores.bind_aux_metrics({**rows, k: rows[k] + 1}, kl, root, sl, "candidate")
            np.savez(root/"candidate_aux.npz", **bound)
            sibling = emit_scores._load_optional_aux_npz(None, root/"candidate_kl.npy")
            with self.assertRaises(ValueError):
                build(sibling, arm="other")
            fp = root / "pack_manifest.json"
            fp.write_text(fp.read_text() + " ")
            with self.assertRaises(ValueError):
                build(bound)
            per_pos = emit_scores.bind_aux_metrics({"top1_match": np.ones_like(kl)}, kl, root, sl, "candidate")
            per_pos["top1_match"][0, 4] = 0.
            with self.assertRaises(ValueError):
                build_bound_score_payload(root, {"fast_core": kl}, slices=sl, metadata={"arm":"candidate"},
                                          slice_aux_per_pos={"fast_core": per_pos})

    def test_topk_padded_rounded_and_unknown_support(self):
        for vals in ([1., 0.], [.6111], [.9 / 64] * 64):
            with np.errstate(divide="ignore"):
                lp = np.log([vals])
            tail = np.array([1. - sum(vals)]).clip(0)
            for dtype in (np.float16, np.float64):
                self.assertEqual(teacher_pack.compute_topk_kl_with_tail(
                    lp.astype(dtype), lp, tail.astype(dtype)).item(), 0.)
        p, q = np.array([.60, .40]), np.array([.49, .51])
        bound = teacher_pack.compute_topk_kl_with_tail(np.log(p[:1]), np.array([-20.]), 0.4,
                                                      known_mask=np.array([False]))
        self.assertEqual(bound.item(), 0.)
        exact = np.sum(p * np.log(p/q))
        known = teacher_pack.compute_topk_kl_with_tail(np.log(p[:1]), np.log(q[:1]), .4)
        self.assertAlmostEqual(known.item(), exact)
        with self.assertRaises(ValueError):
            teacher_pack.compute_topk_kl_with_tail([0.], [np.nan], 0.)
        with self.assertRaises(ValueError):
            teacher_pack.compute_topk_kl_with_tail([0.], [0.], .4)

    def test_canonical_export_bound_teacher_and_clean_reexport(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_synth_packed_dir(Path(td) / "source")
            out = root.parent / "output"
            fp = root / "pack_manifest.json"
            pins = dict(teacher_repo="org/model", teacher_revision="ab"*20, teacher_dtype="bf16")
            fp.write_text(json.dumps(dict(json.loads(fp.read_text()), **pins)))
            opts = dict(packed_dir=root, out_dir=out, **pins)
            ids = np.arange(20)[:, None, None] + np.zeros((20, 31, 1), np.int32)
            lp = np.full(ids.shape, np.log(.6111))
            data = dict(topk_ids=ids, topk_logprobs=lp, teacher_entropy=np.ones(lp.shape[:2]))
            receipt = teacher_pack.bind_teacher_data(root, "fast_core", **pins, **data)
            for bad in (dict(data), dict(data, teacher_receipt=receipt, topk_ids=ids[::-1]),
                        dict(data, teacher_receipt=receipt, topk_logprobs=lp-.1),
                        dict(data, teacher_receipt=receipt, teacher_entropy=np.zeros(lp.shape[:2]))):
                with self.assertRaises(ValueError):
                    teacher_pack.export_public_teacher_pack(**opts, **bad)
                self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                teacher_pack.export_public_teacher_pack(**dict(opts, teacher_repo="wrong"), **data,
                                                        teacher_receipt=receipt)
            manifest = teacher_pack.export_public_teacher_pack(**opts, **data, teacher_receipt=receipt)
            self.assertEqual(manifest["kl_mode"], "topk_lumped_lower_bound")
            self.assertEqual(manifest["tokenizer_fingerprint_sha256"], "b"*64)
            self.assertFalse(validate_run_metadata({"kl_mode": manifest["kl_mode"]})[1])
            np.testing.assert_array_equal(np.load(out/"teacher_topk_ids.npy"), ids[::2])
            np.testing.assert_array_equal(np.load(out/"public_tokens.npy"), np.load(root/"fast_core_ids.npy")[::2])
            saved = np.load(out/"teacher_topk_logprobs.npy")
            self.assertEqual(saved.dtype, np.float64)
            self.assertEqual(teacher_pack.compute_topk_kl_with_tail(
                saved, lp[::2], np.load(out/"teacher_tail_mass.npy")).max(), 0.)
            manifest = teacher_pack.export_public_teacher_pack(**opts)
            self.assertEqual(manifest["kl_mode"], "tokens_only")
            self.assertIn(manifest["kl_mode"], VALID_TEACHER_PACK_MODES)
            self.assertFalse(list(out.glob("teacher_*.npy")))
            self.assertEqual(set(manifest["artifacts_sha256"]), {p.name for p in out.glob("public_*")})

    def test_public_export_rejects_swapped_rows_and_legacy_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "p"
            root.mkdir()
            opts = dict(packed_dir=root, out_dir=root.parent / "out", teacher_repo="org/repo")
            np.save(root/"fast_core_tokens.npy", [[999, 999], [1, 2]])
            np.save(root/"fast_core_mask.npy", [[True], [True]])
            np.save(root/"fast_core_tier_ids.npy", [1, 0])
            (root/"fast_core_rows.json").write_text('[{"tier":"public"},{"tier":"private_vault"}]')
            with self.assertRaises((ValueError, FileNotFoundError)):
                teacher_pack.export_public_teacher_pack(**opts)
            _make_synth_packed_dir(root.parent / "canonical")
            root = root.parent / "canonical"
            fp = root / "row_meta.json"
            rows = json.loads(fp.read_text())
            rows["fast_core"][0], rows["fast_core"][1] = rows["fast_core"][1], rows["fast_core"][0]
            fp.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                teacher_pack.export_public_teacher_pack(**dict(opts, packed_dir=root))
            self.assertFalse(opts["out_dir"].exists())

    def test_all_pack_receipts_and_private_roots(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_synth_packed_dir(Path(td), dedicated_trap=True)
            arrays = {s: np.zeros_like(np.load(root / f"{s}_score_mask.npy"), float) for s in SLICES}
            payload = build_bound_score_payload(root, arrays)
            verify_inputs_against_packed_dir(payload, root)
            for name in ("vocab_token_classes", "fast_core_fork_mask", "calib_trap_ids"):
                fp = root / (name + ".npy")
                original = fp.read_bytes()
                fp.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, name):
                    build_bound_score_payload(root, arrays)
                with self.assertRaisesRegex(ValueError, name):
                    verify_inputs_against_packed_dir(payload, root)
                result = audit.audit_packed_model(root, allow_missing_refs=True)
                self.assertIn(name, str(result["integrity_errors_sample"]))
                fp.write_bytes(original)
            # Real build_vocab_token_classes produces uint8; verify_packed_files must accept uint8 LUTs too.
            u8_root = _make_synth_packed_dir(Path(td) / "u8_lut", dedicated_trap=True)
            u8_lut = pack_corpus._save_bundle(u8_root, "vocab", {"token_classes": np.zeros(500_000, np.uint8)})
            m = json.loads((u8_root / "pack_manifest.json").read_text())
            m["vocab_token_classes_file"] = dict(u8_lut["vocab_token_classes.npy"], name="vocab_token_classes.npy")
            m["pack_content_sha256"] = pack_corpus.pack_content_sha256(m)
            (u8_root / "pack_manifest.json").write_text(json.dumps(m))
            u8_arrays = {s: np.zeros_like(np.load(u8_root / f"{s}_score_mask.npy"), float) for s in SLICES}
            payload_u8 = build_bound_score_payload(u8_root, u8_arrays)
            verify_inputs_against_packed_dir(payload_u8, u8_root)
            for k in payload["private_binding"]:
                bad = dict(payload, private_binding={**payload["private_binding"], k: 0})
                bad["scorecard_sha256"] = compare_kl._canonical_json_sha256(bad)
                with self.assertRaisesRegex(ValueError, "private_binding"):
                    verify_inputs_against_packed_dir(bad, root)
            fp = root / "pack_manifest.json"
            man = json.loads(fp.read_text())
            for field in ("merkle_root", "vault_commit_sha256", "private_pack_salt_hex", "pack_content_sha256"):
                fp.write_text(json.dumps(dict(man, **{field: "0"*64})))
                with self.assertRaises(ValueError, msg=field):
                    build_bound_score_payload(root, arrays)

    def test_dedicated_trap_overlap_audited(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_synth_packed_dir(Path(td), dedicated_trap=True)
            result = audit.audit_packed_model(root, allow_missing_refs=True)
            self.assertGreater(result["internal_token_id_16gram_overlap"]["calib_trap_vs_public_16grams"], 0)

    def test_nonprefix_chat_rejects_prompt_scoring(self):
        class Broken(FakeChatTokenizer):
            def apply_chat_template(self, *args, **kwargs):
                ids = super().apply_chat_template(*args, **kwargs)
                if kwargs.get("add_generation_prompt"):
                    ids[0] = 999
                return ids
        msgs = [{"role": "user", "content": _synth_text("prompt", 16)},
                {"role": "assistant", "content": _synth_text("answer", 5)}]
        tok = Broken()
        with self.assertRaisesRegex(ValueError, "prefix"):
            render_chat_with_assistant_mask(tok, msgs, None, 100, require_final_assistant_turn=True)
        record = dict(format="chat", messages=msgs, id="test", domain="code", tier="public")
        with self.assertRaisesRegex(ValueError, "prefix"):
            pack_long_32k_slice([record], tok, long_seq=len(tok.apply_chat_template(msgs)))

    def test_content_digest_independent_of_private_salt(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_synth_packed_dir(Path(td))
            man = json.loads((root / "pack_manifest.json").read_text())
            a = emit_scores._load_slice_bundle(root, "fast_core")
            first, second = [pack_corpus._compute_private_binding_for_arrays("fast_core", a, k*64)
                             for k in ("a", "b")]
            self.assertNotEqual(first, second)
            before = pack_corpus.pack_content_sha256(dict(man, private_binding=first))
            self.assertEqual(before, pack_corpus.pack_content_sha256(dict(man, private_binding=second)))
            man["files"]["fast_core"]["fast_core_ids.npy"]["sha256"] = "a" * 64
            self.assertNotEqual(before, pack_corpus.pack_content_sha256(man))

    def test_multidoc_local_buckets_and_padding(self):
        docs = [dict(format="text", text=_synth_text(i, 540), domain="code", tier="public", id=str(i)) for i in range(2)]
        arr, _ = pack_standard_slice(docs, FakeChatTokenizer(), 2, 1280, 1, pack_mode="multi_doc")
        self.assertFalse(np.array_equal(arr["pos_buckets"], make_pos_buckets(1, 1280)))
        audit.validate_document_positions(arr)
        for key, column in (("doc_local_pos", 545), ("doc_ids", 1200), ("pos_buckets", 550),
                            ("valid_mask", 540)):
            bad = {**arr, key: arr[key].copy()}
            bad[key][0, column] = 1
            with self.assertRaises(ValueError, msg=key):
                audit.validate_document_positions(bad)

    def test_reduced_release_flagged_and_gate_refuses_it(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_synth_packed_dir(Path(td)/"pack", n_fast=137, n_ext=280, n_long=12)
            meta = dict(teacher_repo="org/model", teacher_revision="ab"*20, teacher_dtype="bf16",
                        kl_mode="exact_full_vocab", tokenizer_fingerprint_sha256="b"*64)
            fp = root / "pack_manifest.json"
            fp.write_text(json.dumps({**json.loads(fp.read_text()), **meta}))
            out = root.parent / "scores"
            summary = emit_single_pass_scores(
                packed_dir=root, full_standard_kl=np.full((417, 31), .1), long_32k_kl=np.full((12, 127), .1),
                out_dir=out, metadata=meta, n_boot=20)
            payload = json.loads((out/"full_release.json").read_text())
            status = summary["full_release"]["release_completeness"]
            self.assertEqual(status, payload["release_completeness"])
            self.assertEqual(status["status"], "incomplete_release")
            self.assertIn("fast_core rows 137 < 140", status["errors"])
            self.assertIn("imbalanced tiers", str(status["errors"]))
            with self.assertRaisesRegex(ValueError, "coverage"):
                verify_inputs_against_packed_dir(payload, root, require_full_release=True)

    def test_complete_teacher_provenance_and_pack(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_synth_packed_dir(Path(td), n_fast=140, n_ext=280, n_long=12,
                                          seq_std=640, seq_long=8300)
            meta = dict(teacher_repo="org/model", teacher_revision="ab"*20, teacher_dtype="bf16",
                        kl_mode="exact_full_vocab", tokenizer_fingerprint_sha256="b"*64)
            fp = root / "pack_manifest.json"
            fp.write_text(json.dumps({**json.loads(fp.read_text()), **meta}))
            arrays = {s: np.zeros_like(np.load(root / f"{s}_score_mask.npy"), float) for s in SLICES}
            payload = build_bound_score_payload(root, arrays, slices=SLICES, metadata=meta)
            verify_inputs_against_packed_dir(payload, root, require_full_release=True)
            self.assertTrue(payload["release_completeness"]["complete"])
            for k in meta:
                for other in ({name:v for name, v in meta.items() if name != k}, {**meta, k: "bad"}):
                    with self.assertRaises(ValueError):
                        _assert_aligned_inputs(payload, dict(payload, metadata=other), require_full_release=True)
            bad = build_bound_score_payload(root, arrays, slices=SLICES, metadata=dict(meta, teacher_repo="org/other"))
            with self.assertRaisesRegex(ValueError, "teacher_repo"):
                verify_inputs_against_packed_dir(bad, root, require_full_release=True)

    def test_stale_scorecard_and_conflicting_release_flags(self):
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "s.json"
            fp.write_text(json.dumps({"row_kl": [.1], "row_domains": ["code"], "scorecard_sha256": "a"*64}))
            with self.assertRaisesRegex(ValueError, "self-check"):
                _load_kl_input(fp)
            with mock.patch.object(sys, "argv", ["compare", "--public-only", "--require-full-release",
                                    "--baseline", str(fp), "--candidate", str(fp), "--packed-dir", td]):
                with self.assertRaisesRegex(SystemExit, "public-only"):
                    compare_kl.main()

    def test_fast_core_audit_units(self):
        with tempfile.TemporaryDirectory() as td:
            rep = audit.audit_packed_model(_make_synth_packed_dir(Path(td)), allow_missing_refs=True)
            self.assertIn("fast_core_250k_to_400k_tokens", rep["size_gates"])

    def test_negative_kl_all_routes(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pdir = _make_synth_packed_dir(d / "p", seq_std=25, n_fast=2)
            for bad in (-.01, float("inf"), float("nan")):
                payload = {"row_kl": [bad], "row_tokens": [1], "row_domains": ["code"]}
                js = d / "bad.json"
                js.write_text(json.dumps(payload))
                npz = d / "bad.npz"
                np.savez(npz, kl_per_pos=[[bad, 1]], score_mask=[[True, True]], domain_ids=[0])
                for path in (js, npz):
                    with self.assertRaises(ValueError):
                        _load_kl_input(path)
                with self.assertRaises(ValueError):
                    summarize_score_payload(payload)
                with self.assertRaises(ValueError):
                    compare_paired_rows(baseline_row_kl=[bad], candidate_row_kl=[.01], row_domains=["code"])
                with self.assertRaises(ValueError):
                    build_bound_score_payload(pdir, {"fast_core": np.full((2, 24), bad)}, slices=("fast_core",))

    def test_invalid_diagnostic_kl_and_empty_ranked_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_synth_packed_dir(Path(td))
            with self.assertRaisesRegex(ValueError, "ranked"):
                build_bound_score_payload(root, {}, slices=())
            for key, val in (("cvar5_kl", -.1), ("conf_bucket_kl", {"locked": [-.2]}),
                             ("row_reverse_kl", [float("inf")])):
                payload = dict(row_domains=["code"], row_tokens=[1], row_kl=[.1], **{key: val})
                with self.assertRaises(ValueError):
                    summarize_score_payload(payload)
                path = root / "scores.json"
                path.write_text(json.dumps(payload))
                with self.assertRaises(ValueError):
                    _load_kl_input(path)

    def test_global_cvar5_not_row_tail_average(self):
        with tempfile.TemporaryDirectory() as td:
            pdir = _make_synth_packed_dir(Path(td), seq_std=25, n_fast=2)
            kl = np.zeros((2, 24))
            kl[0, 4:6] = 100.
            p = build_bound_score_payload(pdir, {"fast_core": kl}, slices=("fast_core",))
            self.assertEqual(p["row_tokens"], [20, 20])
            self.assertEqual(summarize_score_payload(p)["cvar5_kl"], 100.)
            diag = compare_kl._compute_paired_diagnostics(p, p, ranked_mask=np.ones(2, bool),
                w_ranked=np.array([20, 20]), strata_ranked=None, row_slices=None, n_boot=10, seed=1)
            self.assertEqual(diag["cvar5_kl"]["base_mean"], 100.)

    def test_ranked_traps_and_confidence_indices(self):
        vals = np.array([[.01], [.01], [10.]])
        summary = macro_kl_summary(vals, vals > 0, np.zeros(3, int), np.array([0, 1, 2]))
        self.assertEqual(summary["macro_kl_all_domains"], .01)
        self.assertEqual(summary["micro_kl_all_tokens"], .01)
        def diag(order):
            a = {"conf_bucket_kl": {"locked": [.01, .01, .01]}, "conf_bucket_rows": {"locked": [0, 1, 2]},
                 "conf_bucket_tokens": {"locked": [3, 3, 3]}}
            b = dict(a, conf_bucket_kl={"locked": [1., .01, .01]}, conf_bucket_rows={"locked": order})
            return compare_kl._compute_paired_diagnostics(a, b, ranked_mask=np.array([True, True, False]),
                w_ranked=np.array([3, 3]), strata_ranked=None, row_slices=None, n_boot=10, seed=1)
        self.assertEqual(diag([2, 0, 1])["locked_kl"]["cand_mean"], .01)
        with self.assertRaises(ValueError):
            diag([0, 0, 1])

    def test_unavailable_groups_floor_and_zero_cliffs(self):
        p = {"row_kl": [.1, .3], "row_tokens": [2, 2], "row_domains": ["code", "prose"],
             "row_cliff_1": [0., 0.], "row_cliff_2": [0., 0.]}
        s = summarize_score_payload(p)
        self.assertIsNone(s["macro_canary_kl"])
        self.assertAlmostEqual(s["worst_domain_floor"]["floor_ratio"], 1.5)
        self.assertAlmostEqual(s["floor_spread_nats"], .1)
        self.assertIsNone(s["expected_clean_run"])
        self.assertTrue(s["expected_clean_run_zero_events"])
        self.assertTrue(s["expected_clean_run_2_zero_events"])
        self.assertIsNone(summarize_score_payload(dict(p, row_kl=[0., 0.]))["floor_ratio"])
        with self.assertRaises(ValueError):
            summarize_score_payload(dict(p, row_tiers=["calib_trap"] * 2))

    def test_paired_log_ratio_doubling(self):
        def bins(scale):
            return {"long_32k_4k_bins": {"r": [scale * x for x in range(1, 9)]}}
        res = compare_kl._compute_paired_beta_ctx(bins(.01), bins(.02),
            ranked_mask=np.array([True]), row_slices=None, n_boot=10, seed=2)
        self.assertAlmostEqual(res["doubling_slope"], 0.)

    def test_atomic_strict_score_output(self):
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "summary.json"
            emit_scores._write_json(fp, {"v": 1})
            with mock.patch.object(emit_scores.os, "replace", side_effect=OSError):
                with self.assertRaises(OSError):
                    emit_scores._write_json(fp, {"v": 2})
            with self.assertRaises(ValueError):
                emit_scores._write_json(fp, {"v": float("inf")})
            self.assertEqual(json.loads(fp.read_text()), {"v": 1})
            self.assertEqual(list(fp.parent.iterdir()), [fp])

    def test_canonical_disk_and_active_footprint(self):
        meta = dict(disk_bytes=120, active_weight_bytes=100, total_params=200, footprint_scope="selected")
        clean, errors = validate_run_metadata(meta)
        self.assertEqual(errors, [])
        self.assertEqual(clean["disk_bpw"], 4.8)
        self.assertEqual(clean["effective_bpw"], 4.)
        self.assertEqual(clean["disk_size_gib"], 120 / 2**30)
        for key, value in (("effective_bpw", 4.02), ("disk_bpw", 4.), ("total_params", float("nan"))):
            self.assertTrue(validate_run_metadata({**meta, key: value})[1])


    def test_v1_schema_metadata_effective_bpw_and_path_sanitization(self) -> None:
        self.assertEqual(TIERS, ("public", "private_vault"))
        self.assertIn("calib_trap", ALL_TIERS)
        self.assertAlmostEqual(compute_effective_bpw(5_000_000_000, 10_000_000_000), 4.0, places=6)

        raw_meta = {
            "arm": "cand_k4",
            "active_weight_bytes": 16 * (1 << 30),
            "disk_bytes": 16 * (1 << 30),
            "footprint_scope": "selected_checkpoint",
            "total_params": 32_000_000_000,
            "teacher_repo": "org/model-bf16",
            "teacher_revision": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
            "teacher_dtype": "bf16",
            "tokenizer_fingerprint_sha256": "f" * 64,
            "kl_dtype": "fp64",
            "kl_mode": "exact_full_vocab",
            "kv_cache_dtype": "bf16",
            "engine": "kindling",
            "vram_measurement_mode": "resident",
            "visibility": "public",
            "local_dir": "/ho" + "me/alice/private/workdir/arm_a",
            "quant_component_map": {k: "bf16" for k in QUANT_COMPONENT_MAP_KEYS},
        }
        clean, errs = validate_run_metadata(raw_meta, strict=True)
        self.assertEqual(errs, [])
        self.assertEqual(clean["local_dir"], "arm_a")
        self.assertEqual(clean["teacher_repo"], "org/model-bf16")
        self.assertAlmostEqual(clean["disk_size_gib"], 16.0, places=6)
        self.assertGreater(clean["effective_bpw"], 4.0)

        # Strict mode rejects missing fields; non-strict accepts legacy v0
        _, legacy_errs = validate_run_metadata({"arm": "v0"}, strict=False)
        self.assertEqual(legacy_errs, [])
        _, strict_errs = validate_run_metadata({"arm": "v0"}, strict=True)
        self.assertTrue(strict_errs)

        san = sanitize_public_metadata({"a": "/Us" + "ers/bob/secret/file.json", "b": "org/repo"})
        self.assertEqual(san["a"], "file.json")
        self.assertEqual(san["b"], "org/repo")

    def test_emit_scores_v1_zero_gpu_aux_beta_star_split_binding_and_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pdir = _make_synth_packed_dir(d / "packed_synth", seq_long=16384, include_calib_trap=True)
            fs_sm = np.load(pdir / "full_standard_score_mask.npy")
            l_sm = np.load(pdir / "long_32k_score_mask.npy")
            rng = np.random.default_rng(11)

            fs_kl = np.where(fs_sm, rng.uniform(0.02, 0.08, size=fs_sm.shape), 0.0)
            fs_kl[0, 5] = 2.5  # trigger cliff_1 and cliff_2
            l_kl = np.where(l_sm, rng.uniform(0.03, 0.09, size=l_sm.shape), 0.0)

            # Synthetic logit aux where optimal beta* != 1.0 (e.g. beta* = 1.33 reduces KL)
            def _make_aux(kl_arr: np.ndarray, arm="synth_a") -> dict[str, np.ndarray]:
                h_p = np.full_like(kl_arr, 1.20)
                ep_q = np.full_like(kl_arr, -1.50)
                # Construct lse_grid such that L(beta) = kl_arr + 0.04 * (ln(beta) - ln(1.33))^2 - 0.04 * ln(1.33)^2
                lse_g = np.zeros((*kl_arr.shape, len(BETA_GRID_NON_UNIT)), dtype=np.float64)
                u0 = np.log(1.33)
                for j, b in enumerate(BETA_GRID_NON_UNIT):
                    target_l = np.maximum(0.001, kl_arr + 0.04 * ((np.log(b) - u0) ** 2 - u0**2))
                    lse_g[..., j] = target_l + h_p + b * ep_q
                slices = ("long_32k",) if kl_arr.shape == l_sm.shape else ("fast_core", "full_extension")
                return emit_scores.bind_aux_metrics({
                    "top1_match": np.full_like(kl_arr, 0.94),
                    "flip_regret": np.full_like(kl_arr, 0.012),
                    "hard_flip_05": np.full_like(kl_arr, 0.005),
                    "reverse_kl": kl_arr * 1.1,
                    "entropy_delta": np.full_like(kl_arr, 0.03),
                    "teacher_entropy": h_p,
                    "ep_q": ep_q,
                    "lse_grid": lse_g,
                }, kl_arr, pdir, slices, arm)

            out_dir = d / "scores"
            summary = emit_single_pass_scores(
                packed_dir=pdir,
                full_standard_kl=fs_kl,
                long_32k_kl=l_kl,
                out_dir=out_dir,
                metadata={"arm": "synth_a", "host_path": "/ho" + "me/alice/secret/run"},
                full_standard_aux_per_pos=_make_aux(fs_kl),
                long_32k_aux_per_pos=_make_aux(l_kl),
                n_boot=300,
            )
            # Sanitized packed_dir basename and metadata path scrub
            self.assertEqual(summary["packed_dir"], "packed_synth")
            self.assertEqual(summary["metadata"]["host_path"], "run")
            self.assertIn("fast_core_binding", summary)
            fr = summary["full_release"]
            self.assertGreater(fr["fidelity_pct"], 90.0)
            self.assertGreater(fr["cliff_rate_1"], 0.0)
            self.assertGreater(fr["cliff_rate_2"], 0.0)
            self.assertGreater(fr["tail_kl_1"], 0.0)
            self.assertGreater(fr["cvar5_kl"], 0.0)
            self.assertIsNotNone(fr["expected_clean_run"])
            self.assertIsNotNone(fr["worst_domain_floor"])
            self.assertIn("CODE", fr["use_case_pills"])
            self.assertIn("p99", fr["token_quantiles"])
            self.assertIsNotNone(fr["calib_trap_kl"])
            self.assertIsNotNone(fr["calib_trap_ratio"])
            self.assertAlmostEqual(fr["top1_match_rate"], 0.94, places=5)
            self.assertIsNotNone(fr["constrained_kl"])
            self.assertIsNotNone(fr["beta_star"])
            self.assertGreater(fr["beta_star"], 1.15)
            self.assertGreater(fr["kl_scale"], 0.0)
            self.assertLess(fr["kl_irrev"], fr["weighted_mean_kl"])
            self.assertIsNotNone(fr["nkl"])

            # Verify split-root public-only binding succeeds on full_release.json
            full_payload = json.loads((out_dir / "full_release.json").read_text(encoding="utf-8"))
            self.assertIn("public_binding", full_payload)
            self.assertIn("private_binding", full_payload)
            self.assertIn("scorecard_sha256", full_payload)
            pub_bind = verify_inputs_against_packed_dir(full_payload, pdir, public_only=True)
            self.assertEqual(pub_bind["verification_mode"], "public_only")

            # Tampering row_kl breaks scorecard_sha256 self-check
            tampered = dict(full_payload, row_kl=[x * 0.5 for x in full_payload["row_kl"]])
            with self.assertRaises(ValueError):
                verify_inputs_against_packed_dir(tampered, pdir, public_only=True)

            # Paired diagnostics between two emitted payloads
            fs_kl_b = fs_kl * 0.85
            l_kl_b = l_kl * 0.85
            cand_payload = build_bound_score_payload(
                pdir,
                {
                    "fast_core": fs_kl_b[:20],
                    "full_extension": fs_kl_b[20:],
                    "long_32k": l_kl_b,
                },
                metadata={"arm": "synth_b", "quant_component_map": {"lm_head": "fp16"}},
                slice_aux_per_pos={
                    "fast_core": {k: v[:20] for k, v in _make_aux(fs_kl_b, "synth_b").items()},
                    "full_extension": {k: v[20:] for k, v in _make_aux(fs_kl_b, "synth_b").items()},
                    "long_32k": _make_aux(l_kl_b, "synth_b"),
                },
            )
            cmp_res = compare_paired_rows(
                baseline_row_kl=np.asarray(full_payload["row_kl"]),
                candidate_row_kl=np.asarray(cand_payload["row_kl"]),
                row_domains=full_payload["row_domains"],
                row_tokens=np.asarray(full_payload["row_tokens"]),
                row_tiers=full_payload["row_tiers"],
                row_slices=full_payload["row_slices"],
                pos_bucket_kl_base={k: np.asarray(v) for k, v in full_payload["pos_bucket_kl"].items()},
                pos_bucket_kl_cand={k: np.asarray(v) for k, v in cand_payload["pos_bucket_kl"].items()},
                pos_bucket_tokens={k: np.asarray(v) for k, v in full_payload["pos_bucket_tokens"].items()},
                pos_bucket_rows=full_payload["pos_bucket_rows"],
                baseline_payload=full_payload,
                candidate_payload=cand_payload,
                n_boot=300,
            )
            self.assertIn("macro_geomean", cmp_res)
            self.assertIn("calib_trap", cmp_res)
            pd = cmp_res["paired_diagnostics"]
            for key in ("cliff_rate_1", "tail_kl_1", "kl_irrev", "beta_ctx"):
                self.assertIn(key, pd)

    def test_compare_kl_verdict_bugfixes_n1_holm_and_core_requirement(self) -> None:
        # 1. n=1 returns insufficient_n=True and never hard-REJECTs
        st1 = _bootstrap_paired_ci(np.array([0.05]), np.array([0.20]), n_boot=500, seed=1)
        self.assertTrue(st1["insufficient_n"])
        self.assertTrue(st1["low_power"])
        self.assertEqual(st1["p_reg"], 1.0)
        res_n1 = compare_paired_rows(
            baseline_row_kl=np.array([0.05]),
            candidate_row_kl=np.array([0.20]),
            row_domains=["code"],
            n_boot=500,
            seed=1,
        )
        self.assertNotEqual(res_n1["verdict"], "REJECT")

        # 2. No line-831 threshold bypass: abs_lo > 0.0005 but rel_pct < 0.5% -> INCONCLUSIVE (not REJECT)
        doms = [d for d in DOMAINS for _ in range(10)]
        base = np.full(len(doms), 1.0)
        cand = np.full(len(doms), 1.002)  # +0.002 nats > 0.0005, but only +0.2% < 0.5%
        res_bypass = compare_paired_rows(
            baseline_row_kl=base,
            candidate_row_kl=cand,
            row_domains=doms,
            n_boot=500,
            seed=7,
            regression_rel_tol_pct=0.5,
            regression_abs_tol=0.0005,
        )
        self.assertEqual(res_bypass["verdict"], "INCONCLUSIVE")
        self.assertEqual(res_bypass["regressions"], [])

        # 3. PASS requires macro_core improvement too: canary improves hugely, core flat -> INCONCLUSIVE
        base2 = np.full(len(doms), 0.10)
        cand2 = np.array([0.03 if d in CANARY_DOMAINS else 0.10 for d in doms], dtype=np.float64)
        res_canary_only = compare_paired_rows(
            baseline_row_kl=base2,
            candidate_row_kl=cand2,
            row_domains=doms,
            n_boot=500,
            seed=7,
        )
        self.assertEqual(res_canary_only["verdict"], "INCONCLUSIVE")
        self.assertIn("core domains", res_canary_only["verdict_reason"])

        # 4. Slice decoupling: 2 huge long_32k rows do not contaminate by_domain standard means
        doms_mix = ["code"] * 10 + ["code"] * 2
        slices_mix = ["fast_core"] * 10 + ["long_32k"] * 2
        toks_mix = np.array([2000] * 10 + [32000] * 2, dtype=np.float64)
        base_m = np.full(12, 0.10)
        cand_m = np.array([0.08] * 10 + [0.099] * 2)
        res_mix = compare_paired_rows(
            baseline_row_kl=base_m,
            candidate_row_kl=cand_m,
            row_domains=doms_mix,
            row_tokens=toks_mix,
            row_slices=slices_mix,
            n_boot=500,
            seed=7,
        )
        self.assertAlmostEqual(res_mix["by_domain"]["code"]["cand_mean"], 0.08, places=6)
        self.assertAlmostEqual(res_mix["by_domain_long_32k"]["code"]["cand_mean"], 0.099, places=6)

        # 5. Provenance mismatch in _assert_aligned_inputs fails closed
        p_a = {"row_domains": ["code"], "metadata": {"teacher_revision": "a" * 40}}
        p_b = {"row_domains": ["code"], "metadata": {"teacher_revision": "b" * 40}}
        with self.assertRaises(ValueError):
            _assert_aligned_inputs(p_a, p_b)

    def test_audit_packed_valid_mask_decontam_dropped_docs_and_leaked_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. dropped_turn_docs > 0 and leaked host path in pack_manifest.json both fail closed
            p_bad = _make_synth_packed_dir(
                d / "bad_pack", dropped_turn_docs=3, leaked_path="/ho" + "me/alice/private/corpus"
            )
            rep_bad = audit.audit_packed_model(p_bad, allow_missing_refs=True)
            self.assertFalse(rep_bad["passed"])
            errs = " ".join(rep_bad["integrity_errors_sample"])
            self.assertIn("dropped_turn_docs", errs)
            self.assertIn("leaked_host_path", errs)

            # 2. Unscored valid_mask token-ID 16-gram overlap MUST be caught even when score_mask is clean!
            p_clean = _make_synth_packed_dir(d / "clean_pack", seq_std=40)
            ids = np.load(p_clean / "fast_core_ids.npy")
            sm = np.load(p_clean / "fast_core_score_mask.npy")
            # Make first 20 tokens unscored (valid_mask=True, score_mask=False), plant ref matching those 20 tokens
            sm[0, :20] = False
            np.save(p_clean / "fast_core_score_mask.npy", sm)
            ref_fp = d / "planted_ref.npy"
            np.save(ref_fp, ids[0:1, :20])
            rep_vm = audit.audit_packed_model(
                p_clean,
                ref_token_arrays={"planted": ref_fp},
                allow_missing_refs=False,
            )
            self.assertFalse(rep_vm["passed"])
            self.assertGreater(rep_vm["external_token_id_16gram_audit"]["planted"]["valid_mask_overlap_16grams"], 0)
            self.assertEqual(rep_vm["external_token_id_16gram_audit"]["planted"]["scored_mask_overlap_16grams"], 0)

    def test_r2_new_p0_2_new_p1_1_new_p2_2(self) -> None:
        import math

        # NEW-P0-2: Deep finite student logprob (-1000.0) must give finite lower bound <= true_kl (1D and 2D)
        t_lp_2d = np.array([[math.log(0.8), math.log(0.2)]], dtype=np.float64)
        s_lp_2d = np.array([[-1e-10, -1000.0]], dtype=np.float64)
        t_tail_2d = np.array([0.0], dtype=np.float64)
        true_kl = 0.8 * (math.log(0.8) + 1e-10) + 0.2 * (math.log(0.2) + 1000.0)
        kl_lb_2d = teacher_pack.compute_topk_kl_with_tail(t_lp_2d, s_lp_2d, t_tail_2d)
        self.assertTrue(np.isfinite(kl_lb_2d[0]))
        self.assertLessEqual(float(kl_lb_2d[0]), true_kl + 1e-9)
        self.assertGreater(float(kl_lb_2d[0]), 199.0)

        kl_lb_1d = teacher_pack.compute_topk_kl_with_tail(t_lp_2d[0], s_lp_2d[0], float(t_tail_2d[0]))
        self.assertTrue(np.isfinite(float(kl_lb_1d)))
        self.assertAlmostEqual(float(kl_lb_1d), float(kl_lb_2d[0]), places=9)

        # NEW-P2-2: summarize_score_payload must reject unknown tier names (e.g. typo)
        bad_payload = {
            "row_kl": [0.05],
            "row_tokens": [100],
            "row_domains": ["code"],
            "row_tiers": ["calibration_trap"],
            "row_slices": ["fast_core"],
        }
        with self.assertRaises(ValueError):
            summarize_score_payload(bad_payload)

        # NEW-P1-1: verify_inputs_against_packed_dir(..., public_only=True) succeeds on mixed-pack full_release.json
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mixed = _make_synth_packed_dir(d / "mixed_pack", seq_std=24)
            # Build matching public-only packed dir containing only public rows from mixed
            pub = d / "pub_pack"
            pub.mkdir()
            pub_manifest = json.loads((mixed / "pack_manifest.json").read_text(encoding="utf-8"))
            pub_slices_meta: dict[str, Any] = {}
            pub_files: dict[str, Any] = {}
            pub_bundles: dict[str, dict[str, np.ndarray]] = {}
            for sl in ("fast_core", "full_extension", "full_standard", "long_32k"):
                tiers = np.load(mixed / f"{sl}_tier_ids.npy")
                keep = tiers == 0  # public
                pub_files[sl] = {}
                pub_bundles[sl] = {}
                for suf in ("ids", "valid_mask", "score_mask", "fork_mask", "pos_buckets", "domain_ids", "tier_ids"):
                    arr = np.load(mixed / f"{sl}_{suf}.npy")[keep]
                    pub_bundles[sl][suf] = arr
                    fp = pub / f"{sl}_{suf}.npy"
                    np.save(fp, arr)
                    pub_files[sl][fp.name] = {
                        "sha256": sha256_file(fp),
                        "bytes": fp.stat().st_size,
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                    }
                pub_slices_meta[sl] = {
                    "rows": int(keep.sum()),
                    "seq_len": int(np.load(pub / f"{sl}_ids.npy").shape[1]),
                    "scored_tokens": int(np.load(pub / f"{sl}_score_mask.npy").sum()),
                }
            rm_all = json.loads((mixed / "row_meta.json").read_text(encoding="utf-8"))
            rm_pub = {
                sl: [{**r, "row": idx} for idx, r in enumerate(r for r in rows if r.get("tier") == "public")]
                for sl, rows in rm_all.items()
            }
            rm_fp = pub / "row_meta.json"
            rm_fp.write_text(json.dumps(rm_pub), encoding="utf-8")
            pub_manifest["slices"] = pub_slices_meta
            pub_manifest["files"] = pub_files
            pub_manifest["row_meta_sha256"] = sha256_file(rm_fp)
            pub_manifest["public_binding"] = {
                sl: pack_corpus._compute_public_binding_for_arrays(sl, b)
                for sl, b in pub_bundles.items()
            }
            pub_manifest.pop("private_binding", None)
            pub_manifest["pack_content_sha256"] = pack_corpus.pack_content_sha256(pub_manifest)
            if (mixed / "vocab_token_classes.npy").is_file():
                import shutil
                shutil.copy2(mixed / "vocab_token_classes.npy", pub / "vocab_token_classes.npy")
            (pub / "pack_manifest.json").write_text(json.dumps(pub_manifest), encoding="utf-8")

            # Emit full_release.json from the mixed pack
            kl_by_slice: dict[str, np.ndarray] = {}
            for sl in ("fast_core", "full_extension", "long_32k"):
                sm = np.load(mixed / f"{sl}_score_mask.npy")
                kl_by_slice[sl] = np.where(sm, 0.04, 0.0).astype(np.float64)
            fr = build_bound_score_payload(
                mixed,
                kl_by_slice,
                slices=("fast_core", "full_extension", "long_32k"),
                metadata={"arm": "test", "family": "qwen4", "kl_mode": "exact_full_vocab"},
            )
            # Must verify against BOTH mixed pack (public_only=False) AND public-only pack (public_only=True)
            verify_inputs_against_packed_dir(
                fr, mixed, public_only=False, require_full_release=False
            )
            res_pub = verify_inputs_against_packed_dir(
                fr, pub, public_only=True, require_full_release=False
            )
            self.assertGreater(res_pub["verified_files"], 0)

    def test_r3_a1_single_doc_forged_pos_buckets_rejected(self):
        """R3-A1 (P0): single-doc packs must match canonical make_pos_buckets(n, seq); forged 640-token labels fail closed."""
        from unittest.mock import patch
        from quant.kl_eval import pack_corpus

        with tempfile.TemporaryDirectory() as td:
            with patch.object(
                sys.modules[__name__],
                "make_pos_buckets",
                lambda n, l: np.tile(np.arange(l - 1) % 4, (n, 1)).astype("i1"),
            ):
                d = _make_synth_packed_dir(Path(td), seq_std=640, seq_long=640, n_fast=140, n_ext=280, n_long=8)
            f = d / "pack_manifest.json"
            m = json.loads(f.read_bytes())
            meta = dict(
                teacher_repo="a/b",
                teacher_revision="1234abcd" * 5,
                teacher_dtype="bf16",
                kl_mode="exact_full_vocab",
                tokenizer_fingerprint_sha256="b" * 64,
            )
            m.update(meta)
            m["pack_content_sha256"] = pack_corpus.pack_content_sha256(m)
            f.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pos_buckets"):
                build_bound_score_payload(
                    d,
                    {k: np.full(np.load(d / f"{k}_score_mask.npy").shape, 0.04) for k in pack_corpus.SLICES},
                    metadata=meta,
                )

    def test_r3_a5_padded_teacher_no_warning_under_Werror(self):
        """R3-A5 (P2): padded -inf teacher bins must not trigger RuntimeWarning under warnings-as-errors."""
        import warnings
        from quant.kl_eval import teacher_pack as tp

        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=RuntimeWarning)
            val = tp.compute_topk_kl_with_tail([0.0, -np.inf], np.log([0.8, 0.2]), 0.0)
        self.assertAlmostEqual(float(val), float(-np.log(0.8)), places=12)

    def test_r4_a3_single_doc_non_prefix_valid_mask_rejected(self):
        """R3-A3 (P1): single-doc packs with non-prefix valid_mask (False before True) must fail closed."""
        with tempfile.TemporaryDirectory() as td:
            pack = _make_synth_packed_dir(Path(td) / "pack", seq_std=640, seq_long=8194, n_fast=140, n_ext=280, n_long=8)
            vm = np.zeros((8, 8193), dtype=bool)
            vm[:, [2048, 8192]] = True
            sm = vm.copy()
            np.save(pack / "long_32k_valid_mask.npy", vm)
            np.save(pack / "long_32k_score_mask.npy", sm)
            if (pack / "long_32k_fork_mask.npy").exists():
                np.save(pack / "long_32k_fork_mask.npy", np.zeros_like(sm))
            rm_path = pack / "row_meta.json"
            rm = json.loads(rm_path.read_text(encoding="utf-8"))
            for r in rm["long_32k"]:
                r["valid_tokens"] = 2
                r["scored_tokens"] = 2
            rm_path.write_text(json.dumps(rm), encoding="utf-8")
            mf_path = pack / "pack_manifest.json"
            m = json.loads(mf_path.read_text(encoding="utf-8"))
            for fn in ("long_32k_valid_mask.npy", "long_32k_score_mask.npy", "long_32k_fork_mask.npy"):
                p = pack / fn
                if p.exists() and fn in m["files"]["long_32k"]:
                    m["files"]["long_32k"][fn]["sha256"] = pack_corpus.sha256_file(p)
                    m["files"]["long_32k"][fn]["bytes"] = p.stat().st_size
            m["row_meta_sha256"] = pack_corpus.sha256_file(rm_path)
            b_l = {k: np.load(pack / f"long_32k_{k}.npy") for k in ("ids", "valid_mask", "score_mask", "domain_ids", "tier_ids", "pos_buckets")}
            m["public_binding"]["long_32k"] = pack_corpus._compute_public_binding_for_arrays("long_32k", b_l)
            m["private_binding"]["long_32k"] = pack_corpus._compute_private_binding_for_arrays("long_32k", b_l, m["private_pack_salt_hex"], m["vault_commitment"])
            meta = dict(
                teacher_repo="a/b",
                teacher_revision="1234abcd" * 5,
                teacher_dtype="bf16",
                kl_mode="exact_full_vocab",
                tokenizer_fingerprint_sha256="b" * 64,
            )
            m.update(meta)
            m["pack_content_sha256"] = pack_corpus.pack_content_sha256(m)
            mf_path.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-prefix valid_mask"):
                build_bound_score_payload(
                    pack,
                    {k: np.full(np.load(pack / f"{k}_score_mask.npy").shape, 0.04) for k in pack_corpus.SLICES},
                    metadata=meta,
                )

    def test_emit_scores_fail_closed_catastrophic_kl_quarantine(self) -> None:
        """Fail-closed guard refuses to emit scores/summary.json when macro_all_kl > 2.0 or top1 < 0.10."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pdir = _make_synth_packed_dir(d / "packed_cat", seq_std=256, seq_long=512, n_fast=140, n_ext=140, n_long=8)
            fs_sm = np.load(pdir / "full_standard_score_mask.npy")
            l_sm = np.load(pdir / "long_32k_score_mask.npy")
            bad_fs = np.full(fs_sm.shape, 11.76, dtype=np.float32)
            bad_l = np.full(l_sm.shape, 11.90, dtype=np.float32)
            out_dir = d / "scores_quarantined"
            with self.assertRaisesRegex(ValueError, "QUARANTINED \\(fail-closed\\)"):
                emit_single_pass_scores(
                    packed_dir=pdir,
                    full_standard_kl=bad_fs,
                    long_32k_kl=bad_l,
                    out_dir=out_dir,
                    metadata={"arm": "synth_broken_nvfp4", "top1_match_rate": {"full_release": 0.0001}},
                    n_boot=100,
                )
            self.assertFalse((out_dir / "summary.json").exists())
            self.assertTrue((out_dir / "QUARANTINED_CATASTROPHIC_KL.json").is_file())
            q = json.loads((out_dir / "QUARANTINED_CATASTROPHIC_KL.json").read_text(encoding="utf-8"))
            self.assertEqual(q["status"], "QUARANTINED")
            self.assertGreater(q["macro_all_kl"], 2.0)
            self.assertLess(q["top1_match_rate"], 0.10)

            # Explicit override allows emission for diagnostic analysis
            out_ok = d / "scores_override"
            summary = emit_single_pass_scores(
                packed_dir=pdir,
                full_standard_kl=bad_fs,
                long_32k_kl=bad_l,
                out_dir=out_ok,
                metadata={"arm": "synth_broken_nvfp4", "top1_match_rate": {"full_release": 0.0001}},
                n_boot=100,
                allow_catastrophic_kl=True,
            )
            self.assertTrue((out_ok / "summary.json").is_file())
            self.assertGreater(summary["full_release"]["macro_all_kl"], 2.0)


if __name__ == "__main__":
    unittest.main()
