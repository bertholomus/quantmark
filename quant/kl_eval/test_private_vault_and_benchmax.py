"""Unit tests for DIY Private Vault CLI (`init-private`), Benchmax Alarm, `emit_scores`, and unified CLI."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from quant.kl_eval import compare_kl
from quant.kl_eval.compare_kl import (
    analyze_paired_benchmax,
    analyze_single_quant_benchmax,
    compare_paired_rows,
    format_report_table,
)
from quant.kl_eval.decontam import text_16gram_hashes
from quant.kl_eval.emit_scores import emit_single_pass_scores
from quant.kl_eval.pack_corpus import load_and_validate_corpus
from quant.kl_eval.private_vault import init_private_vault
from quant.kl_eval.schema import (
    CORPUS_VERSION,
    DOMAINS,
    PINNED_SOURCES,
    USER_PRIVATE_VAULT_SOURCE_DATASET,
    USER_PRIVATE_VAULT_SOURCE_LICENSE,
    USER_PRIVATE_VAULT_VERSION,
    canonical_record_text,
    record_content_sha256,
    validate_private_vault_record,
    validate_record,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_open_manifest(pub):
    files = {}
    for path in pub.glob("*.jsonl"):
        data = path.read_bytes()
        records = [json.loads(line) for line in data.splitlines() if line.strip()]
        files[path.name] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                                docs=len(records), chars=sum(r["char_len"] for r in records))
    (pub / "corpus_manifest.json").write_text(json.dumps(dict(
        corpus_version=CORPUS_VERSION, tier="public", files=files)))


def test_real_pack_requires_receipts_and_disjointness(tmp_path):
    pub = _make_open_public_corpus(tmp_path, "original") / "public"
    assert load_and_validate_corpus(tmp_path, ["public"])["fast_core"]
    fp = pub / "full_extension.jsonl"
    rec = json.loads((pub / "fast_core.jsonl").read_text())
    fp.write_text(json.dumps(dict(rec, id="other", slice="full_extension")) + "\n")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_and_validate_corpus(tmp_path, ["public"])
    _write_open_manifest(pub)
    with pytest.raises(ValueError, match="disjoint"):
        load_and_validate_corpus(tmp_path, ["public"])
    (pub / "corpus_manifest.json").write_text('{"files": {}}')
    with pytest.raises(ValueError, match="manifest"):
        load_and_validate_corpus(tmp_path, ["public"])


def _make_open_public_corpus(root: Path, overlap_sentence: str) -> Path:
    """Create a minimal valid open public corpus for 0-overlap private vault testing."""
    pub = root / "public"
    pub.mkdir(parents=True, exist_ok=True)
    src = PINNED_SOURCES["fineweb_edu_2024"]
    rec_text = (
        "Open public benchmark paragraph introducing distributed consensus and memory hierarchies. "
        + overlap_sentence
        + " Additional unique tokens ensure comfortable length for sixteen-gram extraction and validation."
    )
    rec = {
        "id": "open_pub_fast_0001",
        "corpus_version": CORPUS_VERSION,
        "tier": "public",
        "slice": "fast_core",
        "domain": "prose",
        "sub_domain": "open_edu",
        "lang": "en",
        "is_canary": False,
        "format": "text",
        "source_dataset": src.dataset,
        "source_revision": src.revision,
        "source_license": "ODC-By-1.0",
        "source_row_ref": "row:0",
        "text": rec_text,
    }
    rec["sha256"] = record_content_sha256(rec)
    rec["char_len"] = len(rec_text)
    assert validate_record(rec) == []

    (pub / "fast_core.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    (pub / "full_extension.jsonl").write_text("", encoding="utf-8")
    (pub / "long_32k.jsonl").write_text("", encoding="utf-8")
    _write_open_manifest(pub)
    return root


def test_init_private_vault_ingestion_decontam_secret_filter_and_manifest(tmp_path: Path) -> None:
    overlap_phrase = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon"
    )
    open_dir = _make_open_public_corpus(tmp_path / "open_corpus", overlap_phrase)

    src_dir = tmp_path / "user_docs"
    src_dir.mkdir()
    # 1. Clean code file
    (src_dir / "engine.py").write_text(
        "def compute_quant_residual(weights, scales, zero_points):\n"
        "    '''Compute deterministic residual quantization error across tile groups.'''\n"
        "    total = 0.0\n"
        "    for idx, (w, s, z) in enumerate(zip(weights, scales, zero_points)):\n"
        "        recon = (round(w / s) + z) * s\n"
        "        total += (w - recon) ** 2 + idx * 1e-9\n"
        "    return total / max(1, len(weights))\n" * 3,
        encoding="utf-8",
    )
    # 2. Clean prose markdown file
    (src_dir / "architecture_notes.md").write_text(
        "# Local Deployment Architecture Notes\n\n"
        "When evaluating low-bit quantization formats on proprietary engineering documentation, "
        "maintaining a strictly disjoint local holdout prevents calibration overfitting from masking "
        "downstream accuracy collapse. Every paragraph in this note describes internal deployment "
        "patterns, telemetry schemas, checkpoint rollbacks, and alert routing procedures used by our "
        "operations engineers during quarterly releases.\n\n"
        "Furthermore, verifying exact sixteen-gram disjointness against the public half guarantees "
        "that no shared snippets inflate confidence or distort paired bootstrap intervals.\n",
        encoding="utf-8",
    )
    # 3. Clean chat transcript JSONL
    chat_obj = {
        "messages": [
            {"role": "system", "content": "You are an internal reliability assistant helping diagnose cluster alerts."},
            {"role": "user", "content": "Node bravo-7 reported elevated ECC single-bit corrections after firmware update 4.2. What checks should we run?"},
            {
                "role": "assistant",
                "content": (
                    "First inspect nvidia-smi ECC counters and dmesg PCIe AER logs across the last 24 hours. "
                    "Verify firmware revision parity across sibling nodes, drain active inference queues cleanly, "
                    "and schedule an offline memory stress pass before returning node bravo-7 to production rotation."
                ),
            },
        ]
    }
    (src_dir / "support_chats.jsonl").write_text(json.dumps(chat_obj) + "\n", encoding="utf-8")
    # 4. Overlapping doc that MUST be rejected by 16-gram check against open half
    (src_dir / "leaked_overlap.txt").write_text(
        "This local draft accidentally pasted open benchmark text verbatim: "
        + overlap_phrase
        + " followed by extra commentary about unrelated software engineering topics and release notes.\n" * 2,
        encoding="utf-8",
    )
    # 5. Secret files and binary blob that MUST be skipped by default
    (src_dir / ".env").write_text("API_KEY=super_secret_token_value_1234567890\n" * 20, encoding="utf-8")
    (src_dir / "prod_credentials.json").write_text('{"password": "never_ingest_this_secret"}\n' * 20, encoding="utf-8")
    (src_dir / "blob.txt").write_bytes(b"\x00\x01\x02binary payload" * 100)

    out_dir = tmp_path / "my_suite"
    receipt = init_private_vault(
        sources=[src_dir],
        out_dir=out_dir,
        open_corpus=open_dir,
        vault_name="unit-test-vault",
    )

    assert receipt["overlap_16gram_vs_open"] == 0
    assert receipt["accepted_docs"] == 3
    assert receipt["chunks_rejected"]["ngram_16_overlap_with_open"] == 1
    assert receipt["files_skipped"]["secret_name"] == 2
    assert receipt["files_skipped"]["binary_or_unreadable"] == 1
    assert receipt["open_wired"] == "symlinked"
    assert (out_dir / "public" / "fast_core.jsonl").exists()
    assert (out_dir / "private_vault" / "vault_manifest.json").exists()

    # Load through pack_corpus fail-closed validator across BOTH tiers ("public" + "private_vault")
    slices = load_and_validate_corpus(out_dir, ["public", "private_vault"])
    priv_recs = [r for sl in slices.values() for r in sl if r["tier"] == "private_vault"]
    pub_recs = [r for sl in slices.values() for r in sl if r["tier"] == "public"]
    assert len(priv_recs) == 3
    assert len(pub_recs) == 1

    # Verify strict 0-overlap between open public and built private vault
    pub_ngs = set()
    for r in pub_recs:
        pub_ngs.update(text_16gram_hashes(canonical_record_text(r), n=16))
    priv_ngs = set()
    for r in priv_recs:
        priv_ngs.update(text_16gram_hashes(canonical_record_text(r), n=16))
    assert len(pub_ngs & priv_ngs) == 0

    cp = out_dir / "private_vault" / "private_vault_commitment.json"
    saved = cp.read_text()
    for bad in ("{", json.dumps(dict(json.loads(saved), merkle_root="f" * 64))):
        cp.write_text(bad)
        with pytest.raises(ValueError):
            load_and_validate_corpus(out_dir, ["private_vault"])
    cp.write_text(saved)
    # Verify fail-closed tamper detection on private_vault JSONL
    fast_fp = out_dir / "private_vault" / "fast_core.jsonl"
    fast_fp.write_text(fast_fp.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_and_validate_corpus(out_dir, ["private_vault"])


def test_user_private_record_cannot_smuggle_into_public_tier(tmp_path: Path) -> None:
    rec = {
        "id": "smuggled_001",
        "corpus_version": CORPUS_VERSION,
        "vault_version": USER_PRIVATE_VAULT_VERSION,
        "tier": "public",
        "slice": "fast_core",
        "domain": "prose",
        "sub_domain": "user_md",
        "lang": "en",
        "is_canary": False,
        "format": "text",
        "source_dataset": USER_PRIVATE_VAULT_SOURCE_DATASET,
        "source_revision": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
        "source_license": USER_PRIVATE_VAULT_SOURCE_LICENSE,
        "source_row_ref": "doc.md#chunk:0",
        "text": "Attempting to smuggle a user-private record into the public tier.",
    }
    rec["sha256"] = record_content_sha256(rec)
    rec["char_len"] = len(rec["text"])
    assert validate_private_vault_record(rec)  # rejects tier != private_vault
    assert validate_record(rec, allow_user_private=False)  # rejects unregistered source


def test_single_quant_benchmax_alarm_ok_vs_alarm() -> None:
    rng = np.random.default_rng(42)
    doms: list[str] = []
    tiers: list[str] = []
    ok_kl: list[float] = []
    bad_kl: list[float] = []
    toks: list[int] = []
    for dom in DOMAINS[:6]:
        for tier in ("public", "private_vault"):
            for _ in range(10):
                doms.append(dom)
                tiers.append(tier)
                base_val = 0.05 + float(rng.normal(0.0, 0.0015))
                ok_kl.append(base_val)
                # Benchmaxed quant: suspiciously low on public, 40% worse on private!
                bad_kl.append(base_val * (0.80 if tier == "public" else 1.25))
                toks.append(1500)

    res_ok = analyze_single_quant_benchmax(
        row_kl=np.array(ok_kl),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        n_boot=2000,
    )
    assert res_ok["status"] == "OK"

    res_bad = analyze_single_quant_benchmax(
        row_kl=np.array(bad_kl),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        n_boot=2000,
    )
    assert res_bad["status"] == "ALARM"
    assert res_bad["gap_rel_pct"] > 40.0
    assert res_bad["private_to_public_ratio"] > 1.4


def test_paired_benchmax_alarm_catches_public_overfit_and_sign_flip() -> None:
    rng = np.random.default_rng(123)
    doms: list[str] = []
    tiers: list[str] = []
    base: list[float] = []
    cand_honest: list[float] = []
    cand_benchmax: list[float] = []
    toks: list[int] = []

    for dom in DOMAINS[:6]:
        for tier in ("public", "private_vault"):
            # Even if private_vault is naturally 10% harder for BOTH models, honest improvement cancels out in DiD!
            tier_scale = 1.0 if tier == "public" else 1.10
            for _ in range(10):
                doms.append(dom)
                tiers.append(tier)
                b = 0.08 * tier_scale + float(rng.normal(0.0, 0.001))
                base.append(b)
                cand_honest.append(b * 0.90)  # honest -10% across BOTH public and private
                # Benchmaxed candidate: -15% on public, +5% regression on private (sign-flip!)
                cand_benchmax.append(b * (0.85 if tier == "public" else 1.05))
                toks.append(1600)

    res_honest = compare_paired_rows(
        baseline_row_kl=np.array(base),
        candidate_row_kl=np.array(cand_honest),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        n_boot=2000,
    )
    assert res_honest["verdict"] == "PASS"
    assert res_honest["benchmax_alarm"]["status"] == "OK"
    assert abs(res_honest["benchmax_alarm"]["did_rel_pp"]) < 1.0

    # Pure public-only gain (private flat 0%, public -15%) -> passes zero-regression check unless --fail-on-benchmax,
    # while ALWAYS firing BENCHMAX ALARM!
    cand_pub_only = [
        b * (0.85 if t == "public" else 1.0) for b, t in zip(base, tiers)
    ]
    res_pub_only = compare_paired_rows(
        baseline_row_kl=np.array(base),
        candidate_row_kl=np.array(cand_pub_only),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        n_boot=2000,
        fail_on_benchmax=False,
    )
    assert res_pub_only["benchmax_alarm"]["status"] == "ALARM"
    assert res_pub_only["benchmax_alarm"]["did_rel_pp"] > 10.0
    assert "BENCHMAX ALARM [ALARM]" in format_report_table(res_pub_only)

    res_pub_only_strict = compare_paired_rows(
        baseline_row_kl=np.array(base),
        candidate_row_kl=np.array(cand_pub_only),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        n_boot=2000,
        fail_on_benchmax=True,
    )
    assert res_pub_only_strict["verdict"] == "REJECT"
    assert "BENCHMAX ALARM" in res_pub_only_strict["verdict_reason"]

    # Sign-flip benchmax (public -15%, private +5%)
    res_flip = analyze_paired_benchmax(
        baseline_row_kl=np.array(base),
        candidate_row_kl=np.array(cand_benchmax),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        n_boot=2000,
    )
    assert res_flip["status"] == "ALARM"
    assert res_flip["sign_flip"] is True


def test_emit_scores_and_cli_help_clean(tmp_path: Path) -> None:
    # Regression test for Shakeout Bug #3: compare_kl --help must not garble '%'
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "quant/kl_eval/compare_kl.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "option_strings" not in proc.stdout
    assert "Relative % regression threshold" in proc.stdout

    # Unified CLI help
    proc_cli = subprocess.run(
        [sys.executable, "-m", "quant.kl_eval", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "init-private" in proc_cli.stdout
    assert "emit-scores" in proc_cli.stdout

    # End-to-end emit_scores against packed glm-5.3-flash if available in worktree
    packed_glm = REPO_ROOT / "packed" / "glm-5.3-flash"
    if packed_glm.exists():
        fs_sm = np.load(packed_glm / "full_standard_score_mask.npy")
        l_sm = np.load(packed_glm / "long_32k_score_mask.npy")
        rng = np.random.default_rng(7)
        fs_kl_base = np.where(fs_sm, rng.uniform(0.04, 0.06, size=fs_sm.shape), 0.0).astype(np.float32)
        l_kl_base = np.where(l_sm, rng.uniform(0.04, 0.06, size=l_sm.shape), 0.0).astype(np.float32)
        fs_kl_cand = (fs_kl_base * 0.92).astype(np.float32)
        l_kl_cand = (l_kl_base * 0.92).astype(np.float32)

        s_base = emit_single_pass_scores(
            packed_dir=packed_glm,
            full_standard_kl=fs_kl_base,
            long_32k_kl=l_kl_base,
            out_dir=tmp_path / "base",
            metadata={"arm": "base"},
            n_boot=500,
        )
        emit_single_pass_scores(
            packed_dir=packed_glm,
            full_standard_kl=fs_kl_cand,
            long_32k_kl=l_kl_cand,
            out_dir=tmp_path / "cand",
            metadata={"arm": "cand"},
            n_boot=500,
        )
        assert s_base["full_release"]["benchmax_alarm"]["status"] == "OK"
        assert (tmp_path / "base" / "full_release.json").exists()
        assert (tmp_path / "base" / "fast_core.json").exists()

        # Verify emitted full_release.json passes compare_kl --packed-dir --require-full-release!
        cmp_proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "quant/kl_eval/compare_kl.py"),
                "--baseline",
                str(tmp_path / "base" / "full_release.json"),
                "--candidate",
                str(tmp_path / "cand" / "full_release.json"),
                "--packed-dir",
                str(packed_glm),
                "--require-full-release",
                "--bootstrap",
                "1000",
                "--out",
                str(tmp_path / "cmp.json"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "VERDICT: PASS" in cmp_proc.stdout
        assert "BENCHMAX ALARM [OK]" in cmp_proc.stdout


def test_ivw_log_ratio_benchmax_subtle_cheat_scale_invariance_antisymmetry_and_targeted_holm() -> None:
    rng = np.random.default_rng(2026)
    doms: list[str] = []
    tiers: list[str] = []
    slices: list[str] = []
    base: list[float] = []
    cand_subtle: list[float] = []
    cand_targeted: list[float] = []
    cand_diy_ood: list[float] = []
    base_diy_ood: list[float] = []
    toks: list[int] = []

    for dom in DOMAINS:
        for tier in ("public", "private_vault"):
            for _ in range(21):
                doms.append(dom)
                tiers.append(tier)
                slices.append("fast_core")
                b = 0.06 + float(rng.normal(0.0, 0.002))
                base.append(b)
                # Subtle -3.2% public-only cheat with realistic per-row noise
                noise = float(rng.normal(0.0, 0.008))
                cand_subtle.append(b * ((0.968 if tier == "public" else 1.0) + noise))
                # Targeted single-domain cheat: only `code` public drops -12%
                cand_targeted.append(b * ((0.88 if (dom == "code" and tier == "public") else 1.0) + noise * 0.5))
                # DIY private vault naturally 2x harder for BOTH arms, honest -5% improvement across BOTH
                b_ood = b * (1.0 if tier == "public" else 2.0)
                base_diy_ood.append(b_ood)
                cand_diy_ood.append(b_ood * (0.95 + noise * 0.5))
                toks.append(1600)

    # Singleton long strata are excluded because neither variance is estimable.
    for dom in DOMAINS[:6]:
        for tier in ("public", "private_vault"):
            doms.append(dom)
            tiers.append(tier)
            slices.append("long_32k")
            b = 0.07 + float(rng.normal(0.0, 0.002))
            l_noise = float(rng.normal(0.0, 0.006))
            base.append(b)
            cand_subtle.append(b * ((0.968 if tier == "public" else 1.0) + l_noise))
            cand_targeted.append(b * (1.0 + l_noise * 0.5))
            b_ood = b * (1.0 if tier == "public" else 2.0)
            base_diy_ood.append(b_ood)
            cand_diy_ood.append(b_ood * (0.95 + l_noise * 0.5))
            toks.append(28000)

    b_arr = np.array(base)
    c_sub = np.array(cand_subtle)
    t_arr = np.array(toks)

    # 1. Subtle -3.2% public cheat -> ALARM and default fail_on_benchmax=True -> REJECT
    res_sub = analyze_paired_benchmax(
        baseline_row_kl=b_arr,
        candidate_row_kl=c_sub,
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=t_arr,
        row_slices=slices,
    )
    assert res_sub["status"] == "ALARM"
    assert res_sub["p_ivw"] < 0.001
    assert len(res_sub["excluded_strata"]) == 6
    assert "_pooled_long_32k" not in res_sub["by_stratum"]

    cmp_default = compare_paired_rows(
        baseline_row_kl=b_arr,
        candidate_row_kl=c_sub,
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=t_arr,
        row_slices=slices,
        n_boot=500,
    )
    assert cmp_default["thresholds"]["fail_on_benchmax"] is True
    assert cmp_default["verdict"] == "REJECT"

    # 2. Scale invariance (0.5x and 2.0x scaling of BOTH arms -> identical log_ratio, z_score, p_ivw)
    res_half = analyze_paired_benchmax(
        baseline_row_kl=b_arr * 0.5,
        candidate_row_kl=c_sub * 0.5,
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=t_arr,
        row_slices=slices,
    )
    res_dbl = analyze_paired_benchmax(
        baseline_row_kl=b_arr * 2.0,
        candidate_row_kl=c_sub * 2.0,
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=t_arr,
        row_slices=slices,
    )
    assert abs(res_half["log_ratio"] - res_sub["log_ratio"]) < 1e-5
    assert abs(res_dbl["log_ratio"] - res_sub["log_ratio"]) < 1e-5
    assert abs(res_half["z_score"] - res_sub["z_score"]) < 1e-3
    assert res_half["status"] == res_dbl["status"] == "ALARM"

    # 3. Exact antisymmetry when swapping baseline and candidate
    res_swap = analyze_paired_benchmax(
        baseline_row_kl=c_sub,
        candidate_row_kl=b_arr,
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=t_arr,
        row_slices=slices,
    )
    assert abs(res_swap["log_ratio"] + res_sub["log_ratio"]) < 1e-10
    assert abs(res_swap["z_score"] + res_sub["z_score"]) < 1e-10

    # 4. Targeted single-domain cheat -> Max-Stratum Holm ALARM flagging `code`
    res_tgt = analyze_paired_benchmax(
        baseline_row_kl=b_arr,
        candidate_row_kl=np.array(cand_targeted),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=t_arr,
        row_slices=slices,
    )
    assert res_tgt["status"] == "ALARM"
    assert "code" in res_tgt["flagged_domains"]
    assert res_tgt["max_stratum_p"] < 0.001

    # 5. DIY vault OOD (private 2x harder for BOTH arms, honest -5% across both) -> OK (no single-quant false alarm!)
    res_ood = analyze_paired_benchmax(
        baseline_row_kl=np.array(base_diy_ood),
        candidate_row_kl=np.array(cand_diy_ood),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=t_arr,
        row_slices=slices,
    )
    assert res_ood["status"] == "OK"


def test_calib_trap_quarantined_from_ranked_macros_and_reported_in_ratio() -> None:
    doms: list[str] = []
    tiers: list[str] = []
    base: list[float] = []
    cand: list[float] = []
    toks: list[int] = []
    for dom in DOMAINS[:6]:
        for tier in ("public", "private_vault"):
            for _ in range(6):
                doms.append(dom)
                tiers.append(tier)
                base.append(0.10)
                cand.append(0.09)
                toks.append(1000)
    # Add extreme calib_trap rows: if NOT quarantined, they would completely corrupt macro_all!
    for _ in range(10):
        doms.append("prose")
        tiers.append("calib_trap")
        base.append(5.0)
        cand.append(0.5)
        toks.append(1000)

    res = compare_paired_rows(
        baseline_row_kl=np.array(base),
        candidate_row_kl=np.array(cand),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        n_boot=500,
    )
    assert abs(res["macro_all"]["base_macro_kl"] - 0.10) < 1e-9
    assert abs(res["macro_all"]["cand_macro_kl"] - 0.09) < 1e-9
    assert "calib_trap" in res
    assert res["benchmax_alarm"]["calib_trap_ratio"] is not None
    assert res["benchmax_alarm"]["calib_trap_ratio"] > 5.0



def test_vault_refuses_populated_destination_and_missing_sources(tmp_path):
    source = tmp_path / "notes.txt"
    source.write_text(" ".join(f"example{i}" for i in range(120)))
    out = tmp_path / "vault"
    dst = out / "public"
    dst.mkdir(parents=True)
    marker = dst / "saved"
    marker.write_text("preserve")
    public = _make_open_public_corpus(tmp_path / "open", "public")
    with pytest.raises(FileExistsError):
        init_private_vault(sources=[source], out_dir=out, open_corpus=public)
    assert marker.read_text() == "preserve"
    assert not (out / "private_vault").exists()


def test_open_split_must_be_complete_or_explicitly_unchecked(tmp_path):
    source = tmp_path / "notes.txt"
    source.write_text(" ".join(f"example{i}" for i in range(120)))
    out = tmp_path / "vault"
    public = tmp_path / "open"
    for i in range(3):
        if i == 1:
            _make_open_public_corpus(public, "example")
            (public / "public/fast_core.jsonl").write_text("")
        if i == 2:
            (public / "public/fast_core.jsonl").unlink()
        with pytest.raises((FileNotFoundError, ValueError)):
            init_private_vault(sources=[source], out_dir=out, open_corpus=public)
        assert not out.exists()
    receipt = init_private_vault(sources=[source], out_dir=out)
    assert receipt["open_check"] == "unchecked" and receipt["overlap_16gram_vs_open"] is None


def test_zero_public_relative_gap_undefined():
    out = analyze_single_quant_benchmax(row_kl=[0.]*10 + [.2]*10, row_domains=["code"]*20,
                                       row_tiers=["public"]*10 + ["private_vault"]*10, n_boot=100)
    assert out["status"] == "ALARM" and out["ratio_undefined"]
    assert out["gap_rel_pct"] is out["ci95_rel_pct"] is out["private_to_public_ratio"] is None
    assert out["ci95_abs"] == pytest.approx([.2, .2])


@pytest.mark.parametrize("n,unmatched", [(1, False), (8, True)])
def test_not_estimable_benchmax(n, unmatched):
    kwargs = dict(row_domains=["code"]*(2*n), row_tiers=["public"]*n + ["private_vault"]*n,
                  row_slices=["fast_core"]*n + ["long_32k" if unmatched else "fast_core"]*n)
    vals = [.1]*n + [.2]*n
    for result in (analyze_single_quant_benchmax(row_kl=vals, **kwargs),
                   analyze_paired_benchmax(baseline_row_kl=[.1]*(2*n), candidate_row_kl=vals, **kwargs)):
        assert result["status"] == "INSUFFICIENT"
        assert result["excluded_strata"] and "ci95_abs" not in result


def test_long_strata_counted_once_and_relative_units():
    out = analyze_paired_benchmax(baseline_row_kl=[.1]*8, candidate_row_kl=[.2, .2, .22, .22]*2,
        row_domains=["code"]*4+["prose"]*4, row_tiers=["public"]*2+["private_vault"]*2+["public"]*2+["private_vault"]*2,
        row_slices=["long_32k"]*8)
    assert set(out["by_stratum"]) == {"code:long_32k", "prose:long_32k"}
    assert sum(s["public_rows"] for s in out["by_stratum"].values()) == 4
    assert out["did_rel_pct"] == pytest.approx(10., abs=1e-5)
    assert " pp" not in out["reason"]


def test_paired_holm_stops_at_first_failure(monkeypatch):
    # Isolate the step-down from numerical t-tail inversion.
    ps = iter([.0004, .00045, 1., 1.])
    monkeypatch.setattr(compare_kl, "_student_t_sf", lambda *_: next(ps))
    monkeypatch.setattr(compare_kl, "_student_t_crit_975", lambda *_: 2.)
    out = analyze_paired_benchmax(baseline_row_kl=[.1]*12, candidate_row_kl=[.1, .1, .2, .2]*3,
        row_domains=["code"]*4 + ["prose"]*4 + ["reasoning"]*4, row_tiers=(["public"]*2+["private_vault"]*2)*3)
    assert out["status"] != "ALARM"
    assert sorted(s["p_holm"] for s in out["by_stratum"].values()) == pytest.approx([.0012, .0012, 1.])


def test_significance_and_effect_must_coincide():
    out = analyze_paired_benchmax(baseline_row_kl=np.ones(40),
        candidate_row_kl=np.exp([0.]*10 + [.01]*10 + [0.]*10 + [-1., 1.4]*5),
        row_domains=["code"]*20 + ["prose"]*20, row_tiers=(["public"]*10+["private_vault"]*10)*2)
    assert not out["flagged_domains"] and out["status"] != "ALARM"


def test_regression_bootstrap_resolution():
    stats = compare_kl._bootstrap_paired_ci([.1]*10, [.2]*10, n_boot=10)
    reg, adv = compare_kl._apply_holm_bonferroni([("code", stats)], regression_abs_tol=.0005, regression_rel_tol_pct=.5)
    assert not reg and adv[0]["p_reg"] > adv[0]["holm_alpha"]
    result = compare_paired_rows(baseline_row_kl=[.1]*10, candidate_row_kl=[.2]*10, row_domains=["code"]*10, n_boot=10)
    assert result["verdict"] == "INCONCLUSIVE"
    json.dumps(compare_paired_rows(baseline_row_kl=[.1], candidate_row_kl=[.2], row_domains=["code"]), allow_nan=False)


def test_single_quant_n2_harder_private_docs_does_not_false_alarm() -> None:
    """Regression test: n=2 harder private docs (long_32k) must NOT false-alarm, while real overfitting still triggers ALARM."""
    rng = np.random.default_rng(20261218)
    doms: list[str] = []
    tiers: list[str] = []
    slices: list[str] = []
    honest_kl: list[float] = []
    overfit_kl: list[float] = []
    targeted_kl: list[float] = []
    toks: list[int] = []

    for dom in DOMAINS:
        for tier in ("public", "private_vault"):
            for _ in range(21):
                doms.append(dom)
                tiers.append(tier)
                slices.append("fast_core")
                base_val = 0.035 + float(rng.normal(0.0, 0.002))
                honest_kl.append(base_val)
                # Genuine global benchmaxing: -20% on public, +25% on private
                overfit_kl.append(base_val * (0.80 if tier == "public" else 1.25))
                # Genuine targeted benchmaxing on two domains (code + prose)
                if dom in ("code", "prose") and tier == "private_vault":
                    targeted_kl.append(base_val * 1.55)
                else:
                    targeted_kl.append(base_val)
                toks.append(1600)

    # Add 2v2 long_32k strata where canary_legal private docs are naturally +50% harder with tight variance
    for dom in ("canary_legal", "code", "realmark_sessions"):
        for tier in ("public", "private_vault"):
            for j in range(2):
                doms.append(dom)
                tiers.append(tier)
                slices.append("long_32k")
                mult = 1.50 if (dom == "canary_legal" and tier == "private_vault") else 1.0
                val = 0.040 * mult + 0.0001 * j
                honest_kl.append(val)
                overfit_kl.append(val * (0.80 if tier == "public" else 1.25))
                targeted_kl.append(val)
                toks.append(28000)

    res_honest = analyze_single_quant_benchmax(
        row_kl=np.array(honest_kl),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        row_slices=slices,
        n_boot=1000,
    )
    assert res_honest["status"] == "OK"
    assert res_honest["flagged_domains"] == []
    assert "canary_legal:long_32k" in res_honest["excluded_strata"]

    res_overfit = analyze_single_quant_benchmax(
        row_kl=np.array(overfit_kl),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        row_slices=slices,
        n_boot=1000,
    )
    assert res_overfit["status"] == "ALARM"

    res_targeted = analyze_single_quant_benchmax(
        row_kl=np.array(targeted_kl),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        row_slices=slices,
        n_boot=1000,
    )
    assert res_targeted["status"] == "ALARM"
    assert {"code", "prose"}.issubset(set(res_targeted["flagged_domains"]))


def test_paired_did_excludes_n2_variance_collapse_when_std2k_exists() -> None:
    """n=2 long_32k cells with tiny accidental variance must not hijack IVW weights over 21v21 std_2k strata."""
    rng = np.random.default_rng(777)
    doms: list[str] = []
    tiers: list[str] = []
    slices: list[str] = []
    base: list[float] = []
    cand_clean: list[float] = []
    cand_cheat: list[float] = []
    toks: list[int] = []

    for dom in DOMAINS:
        for tier in ("public", "private_vault"):
            for _ in range(21):
                doms.append(dom)
                tiers.append(tier)
                slices.append("fast_core")
                b = 0.03 + float(rng.normal(0.0, 0.002))
                base.append(b)
                cand_clean.append(b * (1.50 + float(rng.normal(0.0, 0.04))))
                cand_cheat.append(b * ((1.40 if tier == "public" else 1.50) + float(rng.normal(0.0, 0.015))))
                toks.append(1600)

    # Inject a 2v2 long_32k cell with nearly zero within-tier variance and +25% jump
    for tier in ("public", "private_vault"):
        for j in range(2):
            doms.append("realmark_sessions")
            tiers.append(tier)
            slices.append("long_32k")
            b = 0.02 + 1e-5 * j
            base.append(b)
            cand_clean.append(b * (1.875 if tier == "private_vault" else 1.50) + 1e-6 * j)
            cand_cheat.append(b * (1.875 if tier == "private_vault" else 1.50) + 1e-6 * j)
            toks.append(28000)

    res_clean = analyze_paired_benchmax(
        baseline_row_kl=np.array(base),
        candidate_row_kl=np.array(cand_clean),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        row_slices=slices,
    )
    assert res_clean["status"] == "OK"
    assert "realmark_sessions:long_32k" in res_clean["excluded_strata"]

    res_cheat = analyze_paired_benchmax(
        baseline_row_kl=np.array(base),
        candidate_row_kl=np.array(cand_cheat),
        row_domains=doms,
        row_tiers=tiers,
        row_tokens=np.array(toks),
        row_slices=slices,
    )
    assert res_cheat["status"] == "ALARM"


def test_leaderboard_family_normalized_benchmax_did(tmp_path: Path) -> None:
    """Family-normalized DiD clears intrinsic-difficulty false WATCH while flagging genuinely benchmaxed arms."""
    from quant.kl_eval import build_leaderboard as bl
    from quant.kl_eval import render_card as rc

    rng = np.random.default_rng(9001)
    row_ids: list[str] = []
    doms: list[str] = []
    tiers: list[str] = []
    slices: list[str] = []
    toks: list[int] = []
    anchor_kls: list[float] = []
    honest_kls: list[float] = []
    overfit_kls: list[float] = []

    idx = 0
    for dom in DOMAINS:
        for tier in ("public", "private_vault"):
            # Intrinsic doc difficulty: prose private docs are naturally +60% harder for EVERY quant
            doc_diff = 1.60 if (dom == "prose" and tier == "private_vault") else 1.0
            for _ in range(10):
                row_ids.append(f"r_{idx:04d}")
                idx += 1
                doms.append(dom)
                tiers.append(tier)
                slices.append("fast_core")
                toks.append(1600)
                a_kl = (0.025 * doc_diff) + float(rng.normal(0.0, 0.0008))
                anchor_kls.append(a_kl)
                honest_kls.append(a_kl * (1.40 + float(rng.normal(0.0, 0.015))))
                # Benchmaxed arm: -18% better on public, +12% worse on private relative to honest 1.4x scaling
                overfit_kls.append(a_kl * (1.15 if tier == "public" else 1.57))

    # Also include 2v2 canary_legal:long_32k with +50% naturally harder private docs
    for tier in ("public", "private_vault"):
        for j in range(2):
            row_ids.append(f"r_{idx:04d}")
            idx += 1
            doms.append("canary_legal")
            tiers.append(tier)
            slices.append("long_32k")
            toks.append(28000)
            a_kl = 0.030 * (1.50 if tier == "private_vault" else 1.0) + 1e-4 * j
            anchor_kls.append(a_kl)
            honest_kls.append(a_kl * 1.40)
            overfit_kls.append(a_kl * (1.15 if tier == "public" else 1.57))

    def _write_arm(slug: str, label: str, bpw: float, kls: list[float], stale_bm_status: str) -> None:
        adir = tmp_path / "results" / slug
        sdir = adir / "scores"
        sdir.mkdir(parents=True, exist_ok=True)
        by_dom: dict[str, dict[str, object]] = {}
        for dom in DOMAINS:
            vals = [k for k, d in zip(kls, doms) if d == dom]
            by_dom[dom] = {
                "mean_kl": float(np.mean(vals)),
                "is_canary": dom.startswith("canary_"),
                "rows": len(vals),
                "scored_tokens": len(vals) * 1600,
            }
        macro_all = float(np.mean([v["mean_kl"] for v in by_dom.values()]))
        summary = {
            "metadata": {
                "arm": slug,
                "display_label": label,
                "family": "ds41",
                "format": "exlr8",
                "provider": "EXLR8",
                "effective_bpw": bpw,
                "disk_size_gib": bpw * 5.0,
                "visibility": "public",
                "kl_mode": "exact_full_vocab",
                "model_id_or_path": "kindlingai/deepseek-v4.1-flash-exlr8",
                "revision": "a" * 40,
            },
            "full_release": {
                "macro_all_kl": macro_all,
                "weighted_mean_kl": macro_all,
                "rows": len(kls),
                "scored_tokens": int(sum(toks)),
                "by_domain": by_dom,
                "benchmax_alarm": {
                    "status": stale_bm_status,
                    "private_to_public_ratio": 1.06,
                    "gap_rel_pct": 6.0,
                    "flagged_domains": ["prose", "canary_legal:long_32k"] if stale_bm_status != "OK" else [],
                },
            },
        }
        (sdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        detail = {
            "row_ids": row_ids,
            "row_kl": kls,
            "row_domains": doms,
            "row_tiers": tiers,
            "row_tokens": toks,
            "row_slices": slices,
            "row_teacher_entropy": [round(0.95 + 0.01 * (i % 5), 6) for i in range(len(row_ids))],
        }
        (sdir / "full_release.json").write_text(json.dumps(detail), encoding="utf-8")

    _write_arm("ds41-exlr8-k4", "DS4.1 EXLR8 (k4)", 4.10, anchor_kls, "OK")
    _write_arm("ds41-exlr8-k3", "DS4.1 EXLR8 (k3)", 3.10, honest_kls, "WATCH")
    _write_arm("ds41-overfit-k3", "DS4.1 Overfit (k3)", 3.10, overfit_kls, "OK")

    out_dir = tmp_path / "site"
    payload = bl.build_leaderboard(tmp_path / "results", out_dir, public=True, skip_cards=True)

    arms = {a["slug"]: a for a in payload["arms"]}
    assert payload["models"][0]["benchmax_anchor"] == "ds41-exlr8-k4"

    # Anchor cross-checked cleanly against honest runner-up
    anc_f = arms["ds41-exlr8-k4"]["full"]
    assert anc_f["benchmax_mode"] == "paired_did_anchor_xcheck"
    assert anc_f["benchmax_is_anchor"] is True
    assert anc_f["benchmax_status"] == "OK"

    # Honest 3-bit arm: stale single-arm WATCH is cleared by family-normalized DiD, raw ratio preserved
    hon_f = arms["ds41-exlr8-k3"]["full"]
    assert hon_f["benchmax_mode"] == "paired_did"
    assert hon_f["benchmax_anchor"] == "ds41-exlr8-k4"
    assert hon_f["benchmax_status"] == "OK"
    assert abs(hon_f["benchmax_did_pct"]) < 2.0
    assert hon_f["benchmax_ratio"] == pytest.approx(1.06, abs=1e-4)
    assert hon_f["benchmax_flagged"] == []
    assert hon_f["by_domain"]["prose"]["flagged"] is False

    # Genuinely overfit arm: caught as ALARM by family-normalized DiD even though stale summary said OK!
    ovf_f = arms["ds41-overfit-k3"]["full"]
    assert ovf_f["benchmax_mode"] == "paired_did"
    assert ovf_f["benchmax_status"] == "ALARM"
    assert ovf_f["benchmax_did_pct"] > 25.0

    # Zero em-dashes and passes public hygiene scrub
    html_txt = (out_dir / "index.html").read_text(encoding="utf-8")
    about_txt = (out_dir / "about.html").read_text(encoding="utf-8")
    lb_txt = (out_dir / "data" / "leaderboard.json").read_text(encoding="utf-8")
    for name, txt in [("index.html", html_txt), ("about.html", about_txt), ("leaderboard.json", lb_txt)]:
        assert "\u2014" not in txt, f"Found em-dash in {name}"
        rc.assert_clean(txt, public=True, where=name)
