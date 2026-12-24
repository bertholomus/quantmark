#!/usr/bin/env python3
"""Tests for P2-4 validity receipt hygiene guards and P0-8/P1-9/P2-3 hardening."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from quant.kl_eval import build_leaderboard as bl
from quant.kl_eval import validate_submission as vs
from quant.kl_eval import validity_receipt as vr


def _base_receipt_kwargs(tp_dir: Path) -> dict:
    manifest_p = tp_dir / "manifest.json"
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text('{"split":"fast_core"}\n', encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()
    return dict(
        model_key="mistral5-nano",
        signed_by="QuantMark Audit",
        teacher_repo="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        teacher_revision="734979ee6f2e51b194a223139ce58b00f7a6dde2",
        tokenizer_fingerprint_sha256="5136d0fa70d52ee2dc29ae7528ee67cf898bcf6af169b0635ac8e3380da0e863",
        l1_pack_sha256="f78c093b54b58c3a6dba562109102b731361af683ca46a916a78ffb1a3826f61",
        teacher_alignment_offset0_verified=True,
        teacher_full_row_audit={"truncation": "NONE", "prompt_format_kl_clean": True},
        quirks_checked={"bos_required": True},
        first_3_scans_audited=[
            {"arm": "mistral5-nano-a", "macro_kl": 0.0031, "top1_agree": 0.962},
            {"arm": "mistral5-nano-b", "macro_kl": 0.0112, "top1_agree": 0.931},
            {"arm": "mistral5-nano-c", "macro_kl": 0.0410, "top1_agree": 0.892},
        ],
        teacher_pack_dir=str(tp_dir),
        teacher_pack_manifest_sha256=manifest_sha,
    )


def test_validity_receipt_refuses_null_teacher_pack_fields_and_null_scans(tmp_path: Path) -> None:
    """P2-4: Refuse teacher_pack_verified=True when teacher_pack_dir or manifest_sha256 is null."""
    tp_dir = tmp_path / "public_teacher_packs" / "mistral5-nano"
    kwargs = _base_receipt_kwargs(tp_dir)

    # 1. Valid receipt signs and verifies cleanly (including on-disk manifest check)
    out_p = tmp_path / "VALIDITY_3SCAN_RECEIPT.json"
    rec = vr.sign_validity_receipt(**kwargs, out_paths=[out_p])
    assert rec["teacher_pack_verified"] is True
    assert vr.validate_validity_receipt_dict(rec, require_teacher_pack_on_disk=True) == []
    assert vr.verify_validity_receipt_file(out_p, require_teacher_pack_on_disk=True)["model_key"] == "mistral5-nano"

    # 2. Signing with null teacher_pack_dir or null teacher_pack_manifest_sha256 MUST raise
    with pytest.raises(vr.ValidityReceiptError, match="teacher_pack_dir"):
        vr.sign_validity_receipt(**{**kwargs, "teacher_pack_dir": None})
    with pytest.raises(vr.ValidityReceiptError, match="teacher_pack_manifest_sha256"):
        vr.sign_validity_receipt(**{**kwargs, "teacher_pack_manifest_sha256": None})
    with pytest.raises(vr.ValidityReceiptError, match="64-hex"):
        vr.sign_validity_receipt(**{**kwargs, "teacher_pack_manifest_sha256": "short"})

    # 3. Verifying a hand-crafted / legacy receipt with teacher_pack_verified=True and null dir/sha MUST fail
    bad_rec = dict(rec, teacher_pack_dir=None, teacher_pack_manifest_sha256=None)
    bad_rec["receipt_sha256"] = vr.compute_receipt_sha256(bad_rec)
    errs = vr.validate_validity_receipt_dict(bad_rec, require_teacher_pack_on_disk=False)
    assert any("teacher_pack_dir" in e for e in errs)
    assert any("teacher_pack_manifest_sha256" in e for e in errs)

    # 4. Null macro_kl / top1_agree in first_3_scans_audited MUST be rejected on both sign and verify
    null_scans = [{"arm": "a", "macro_kl": None, "top1_agree": None}, {"arm": "b", "macro_kl": 0.02, "top1_agree": 0.9}]
    with pytest.raises(vr.ValidityReceiptError, match="macro_kl"):
        vr.sign_validity_receipt(**{**kwargs, "first_3_scans_audited": null_scans})
    bad_scan_rec = dict(rec, first_3_scans_audited=null_scans)
    bad_scan_rec["receipt_sha256"] = vr.compute_receipt_sha256(bad_scan_rec)
    scan_errs = vr.validate_validity_receipt_dict(bad_scan_rec)
    assert any("macro_kl" in e for e in scan_errs) and any("top1_agree" in e for e in scan_errs)


def test_p0_8_sha_pin_gate_and_community_dedupe_and_corpus_tokens_sha() -> None:
    """P0-8 + P1-9: Fail-closed 40-char SHA gate, Verified->Community dedupe, and corpus_tokens_sha256 parity."""
    # 1. Short / empty SHA blocked in validate_leaderboard_invariants
    base_arm = {
        "slug": "qwen38-unsloth-q8-0",
        "arm": "qwen38-unsloth-q8-0",
        "family_key": "qwen38",
        "trust_tier": "verified",
        "hf_repo": "unsloth/Qwen3.8-27B-GGUF",
        "revision": "4af51b3542",
        "is_pinned": False,
        "gpu_vram_gib": 27.052,
        "ram_offload_gib": 0.0,
        "total_footprint_gib": 27.052,
        "effective_bpw": 8.471,
        "vram_split_recorded": True,
    }
    sha_errs = bl.validate_leaderboard_invariants({"arms": [base_arm]})
    assert any("Unpinned or short commit SHA blocked" in e for e in sha_errs)

    pinned_arm = {**base_arm, "revision": "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "is_pinned": True}
    assert bl.validate_leaderboard_invariants({"arms": [pinned_arm]}) == []

    # 2. Community dedupe: identical (hf_repo, commit_sha) EXL3 superseded; distinct GGUF file in same repo kept
    ver_ds = {
        "slug": "ds41-vcruz305-sage-rexl3-2.84bpw",
        "arm": "ds41-vcruz305-sage-rexl3-2.84bpw",
        "family_key": "ds41",
        "trust_tier": "verified",
        "format": "exl3",
        "hf_repo": "vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw",
        "revision": "a75f74da3903ce55c50e5c3a22592492a5dc86b2",
        "is_pinned": True,
        "manifest": "model.safetensors.index.json",
        "gpu_vram_gib": 194.227,
        "ram_offload_gib": 188.833,
        "total_footprint_gib": 383.060,
        "effective_bpw": 3.023,
        "vram_split_recorded": True,
    }
    dup_comm = {
        **ver_ds,
        "slug": "ds41-vcruz305-sage-r2.84bpw",
        "arm": "ds41-vcruz305-sage-r2.84bpw",
        "trust_tier": "community",
        "manifest": "SAGE-REXL3-2.84bpw",
    }
    assert bl._verified_supersedes_community(dup_comm, [ver_ds]) is ver_ds
    dedupe_errs = bl.validate_leaderboard_invariants({"arms": [ver_ds, dup_comm]})
    assert any("Superseded community submission duplicates verified arm" in e for e in dedupe_errs)

    # Same single-checkpoint repo + same slug after a README-only commit also supersedes Community
    dup_comm_old_rev = {
        **ver_ds,
        "trust_tier": "community",
        "revision": "49a6c3634382ef9d707419d9491aefce83f7256e",
    }
    assert bl._verified_supersedes_community(dup_comm_old_rev, [ver_ds]) is ver_ds

    # Distinct GGUF quant in same multi-file repo is NOT falsely superseded
    ver_gguf = {**pinned_arm, "format": "gguf", "manifest": "Qwen3.8-27B-Q8_0.gguf"}
    comm_gguf_other = {**pinned_arm, "slug": "qwen38-unsloth-q6-k", "trust_tier": "community", "format": "gguf", "manifest": "Qwen3.8-27B-Q6_K.gguf"}
    assert bl._verified_supersedes_community(comm_gguf_other, [ver_gguf]) is None

    # Public-only receipt mirror (suite_complete=True, exact_full_vocab) supersedes partial fast_core exact PR submission
    pub_mirror_fitq2 = {
        **ver_ds,
        "slug": "qwen4-fitq2-wrldsuksgo2mars-k3-cal-v5",
        "family_key": "qwen4",
        "hf_repo": "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5",
        "format": "fitq2",
        "manifest": "fitq_manifest.json",
        "trust_tier": "community",
        "scoring_mode": "exact_full_vocab",
        "suite_complete": True,
    }
    pr_fast_core_fitq2 = {**pub_mirror_fitq2, "suite_complete": False}
    assert bl._verified_supersedes_community(pr_fast_core_fitq2, [pub_mirror_fitq2]) is pub_mirror_fitq2
    assert bl._verified_supersedes_community(pub_mirror_fitq2, [pr_fast_core_fitq2]) is None

    # 3. corpus_tokens_sha256 invariant: identical token bindings produce identical hash despite different pack_sha256
    common_pub = {
        "public_domain_ids_sha256": "1" * 64,
        "public_ids_sha256": "2" * 64,
        "public_pos_buckets_sha256": "3" * 64,
        "public_score_mask_sha256": "4" * 64,
        "public_valid_mask_sha256": "5" * 64,
    }
    b1 = {
        "packed_dir_binding": {
            "pack_sha256": "df4fd3b8" + "0" * 56,
            "verified_files": 47,
            "slices": ["fast_core", "full_extension", "long_32k"],
            "rows": 444,
            "scored_tokens": 1155346,
            "score_mask_sha256": "a" * 64,
            "valid_mask_sha256": "b" * 64,
            "pos_buckets_sha256": "c" * 64,
            "public_binding": common_pub,
        }
    }
    b2 = {
        "packed_dir_binding": {
            **b1["packed_dir_binding"],
            "pack_sha256": "1281cce8" + "f" * 56,
            "verified_files": 24,
        }
    }
    t1, _ = bl.compute_corpus_tokens_sha256(b1)
    t2, _ = bl.compute_corpus_tokens_sha256(b2)
    assert len(t1) == 64 and t1 == t2

    # Divergent corpus_tokens_sha256 across verified arms in same family MUST fail invariants
    div_errs = bl.validate_leaderboard_invariants({
        "arms": [
            {**pinned_arm, "corpus_tokens_sha256": "1" * 64},
            {**pinned_arm, "slug": "qwen38-other", "arm": "qwen38-other", "corpus_tokens_sha256": "2" * 64},
        ]
    })
    assert any("Divergent corpus_tokens_sha256" in e for e in div_errs)


def test_validate_submission_requires_40char_sha_and_offloaded_vram_ram() -> None:
    """P0-8 Part B: validate_submission requires 40-char commit_sha and gpu_vram_gib+ram_offload_gib on qwen4/ds41."""
    from quant.kl_eval.test_community_submission import reseal, valid_submission

    good = valid_submission()
    assert vs.validate_submission_dict(good) == []

    # Short or empty commit_sha rejected even when check_hf=False
    for bad_sha in ("", "3260a77d6f", "z" * 40):
        errs = vs.validate_submission_dict(reseal({**good, "commit_sha": bad_sha}), check_hf=False)
        assert any("commit_sha" in e for e in errs), f"Expected commit_sha failure for {bad_sha!r}, got {errs}"

    # Missing gpu_vram_gib / ram_offload_gib on offloaded family qwen4 MUST fail
    no_split = {k: v for k, v in good.items() if k not in ("gpu_vram_gib", "ram_offload_gib", "offload_note")}
    errs_ns = vs.validate_submission_dict(reseal(no_split))
    assert any("offloaded family" in e for e in errs_ns), errs_ns

    # Out-of-bounds ram_offload_gib on ds41 (missing 188.8 GiB Engram) MUST fail
    repo, rev, dtype = vs.TEACHERS["ds41"]
    ds_bad = {
        **good,
        "model_family": "ds41",
        "teacher_repo": repo,
        "teacher_revision": rev,
        "teacher_dtype": dtype,
        "disk_size_gib": 108.4928,
        "gpu_vram_gib": 108.4928,
        "ram_offload_gib": 0.0,
    }
    errs_ds = vs.validate_submission_dict(reseal(ds_bad))
    assert any("offloaded family 'ds41'" in e and "ram_offload_gib" in e for e in errs_ds), errs_ds


def test_checked_in_repo_pins_community_dedupe_and_corpus_tokens_sha() -> None:
    """Verify checked-in site/data/leaderboard.json, submissions/, and public_receipts/ meet all P0-8/P1-9/P2-3 gates."""
    root = Path(__file__).resolve().parents[2]
    lb = json.loads((root / "site" / "data" / "leaderboard.json").read_text(encoding="utf-8"))
    assert bl.validate_leaderboard_invariants(lb, require_pinned_shas=True) == []
    assert sum(1 for a in lb["arms"] if not a.get("is_pinned")) == 0
    slugs = {a["slug"] for a in lb["arms"]}
    assert "ds41-vcruz305-sage-r2.84bpw" not in slugs
    assert "ds41-vcruz305-sage-r1.55bpw" not in slugs
    assert "ds41-vcruz305-sage-rexl3-2.84bpw" in slugs
    assert "ds41-vcruz305-sage-rexl3-1.55bpw" in slugs

    q4 = next(m for m in lb["models"] if m["key"] == "qwen4")
    assert len(q4["corpus_tokens_sha256"]) == 64
    assert q4["corpus_provenance_note"]

    # Scope parity is a verified-arm invariant; community rows always carry the declared "full" footprint
    q38_scopes = {
        a["footprint_scope"] for a in lb["arms"] if a["family_key"] == "qwen38" and a["trust_tier"] == "verified"
    }
    assert q38_scopes == {"text_decoder_only", "text_plus_vision_excl_mtp"}

    n_files, sub_errs = vs.validate_paths([root / "submissions"], check_hf=False)
    n_expected = len(list((root / "submissions").rglob("*.json")))
    assert n_files == n_expected >= 14 and sub_errs == []


def test_m2_validity_receipt_enforces_unique_arms_and_signer_provenance(tmp_path: Path) -> None:
    """m2 regression: duplicate audited scans and missing teacher/tokenizer/L1 fields fail closed."""
    from quant.kl_eval import validity_receipt as vr

    tp_dir = tmp_path / "tp"
    tp_dir.mkdir()
    m_path = tp_dir / "manifest.json"
    m_path.write_text('{"ok": true}\n', encoding="utf-8")
    m_sha = vr._sha256_file(m_path)

    base = vr.sign_validity_receipt(
        model_key="qwen4",
        signed_by="qa",
        teacher_repo="Qwen/Qwen4-35B-A3B",
        teacher_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        tokenizer_fingerprint_sha256="1" * 64,
        l1_pack_sha256="2" * 64,
        teacher_alignment_offset0_verified=True,
        teacher_full_row_audit={"truncation": "NONE"},
        quirks_checked={"bos": "ok"},
        first_3_scans_audited=[
            {"arm": "arm-a", "macro_kl": 0.01, "top1_agree": 0.95},
            {"arm": "arm-b", "macro_kl": 0.02, "top1_agree": 0.93},
        ],
        teacher_pack_dir=str(tp_dir),
        teacher_pack_manifest_sha256=m_sha,
    )
    assert vr.validate_validity_receipt_dict(base) == []

    # Duplicate scan arm self-digested must fail closed
    dup = {**base, "first_3_scans_audited": [base["first_3_scans_audited"][0], dict(base["first_3_scans_audited"][0])]}
    dup["receipt_sha256"] = vr.compute_receipt_sha256(dup)
    dup_errs = vr.validate_validity_receipt_dict(dup)
    assert any("duplicates audited arm" in e for e in dup_errs), dup_errs

    # Missing teacher_repo / teacher_revision / tokenizer_fingerprint_sha256 / l1_pack_sha256 / signed_at_utc fail closed
    for field in ("teacher_repo", "teacher_revision", "tokenizer_fingerprint_sha256", "l1_pack_sha256", "signed_at_utc"):
        stripped = {k: v for k, v in base.items() if k != field}
        stripped["receipt_sha256"] = vr.compute_receipt_sha256(stripped)
        errs = vr.validate_validity_receipt_dict(stripped)
        assert any(field in e for e in errs), f"Expected failure when {field} omitted, got {errs}"


def test_m3_backfill_verify_manifest_binds_forensic_empty_prefix_values(monkeypatch) -> None:
    """m3 regression: verify_manifest(live_hf=True) rejects substituted SHA or repo on empty-prefix forensic entries."""
    from scripts import backfill_full_shas as bf

    called = []
    monkeypatch.setattr(bf, "verify_forensic_pin_live", lambda arm, spec: called.append((arm, spec["full_sha"])))

    arm = next(iter(bf.FORENSIC_EMPTY_REV_PINS))
    spec = bf.FORENSIC_EMPTY_REV_PINS[arm]

    # Exact match passes and invokes live verification
    bf.verify_manifest(
        {"arms": {arm: {"hf_repo": spec["hf_repo"], "original_revision": "", "full_sha": spec["full_sha"]}}},
        live_hf=True,
    )
    assert called == [(arm, spec["full_sha"])]

    # Substituted full_sha must raise BEFORE live check
    with pytest.raises(ValueError, match="Forensic pin SHA mismatch"):
        bf.verify_manifest(
            {"arms": {arm: {"hf_repo": spec["hf_repo"], "original_revision": "", "full_sha": "a" * 40}}},
            live_hf=True,
        )

    # Substituted repo must raise BEFORE live check
    with pytest.raises(ValueError, match="Forensic pin repo mismatch"):
        bf.verify_manifest(
            {"arms": {arm: {"hf_repo": "evil/repo", "original_revision": "", "full_sha": spec["full_sha"]}}},
            live_hf=True,
        )

    # Unknown empty-prefix arm must raise
    with pytest.raises(ValueError, match="not in FORENSIC_EMPTY_REV_PINS"):
        bf.verify_manifest(
            {"arms": {"unknown-arm": {"hf_repo": "a/b", "original_revision": "", "full_sha": "b" * 40}}},
            live_hf=True,
        )

