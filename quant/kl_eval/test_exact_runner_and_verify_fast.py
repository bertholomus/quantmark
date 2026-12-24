"""Unit tests for QuantMark v1.1 exact full_standard teacher packs, runner, and verify-fast."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from quant.kl_eval import exact_runner as er
from quant.kl_eval import schema
from quant.kl_eval import teacher_pack as tp
from quant.kl_eval import validate_submission as vs
from quant.kl_eval import verify_fast as vf
from quant.kl_eval.pack_corpus import sha256_file


def _make_synthetic_packed_dir(root: Path, *, vocab_size: int = 64, seq_len: int = 16, hidden_size: int = 8):
    """Build a minimal valid packed corpus dir with fast_core + full_extension (public + private_vault)."""
    from quant.kl_eval import pack_corpus as pc
    from quant.kl_eval.loaders.base import file_digest

    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    files_manifest: dict[str, Any] = {}
    public_binding: dict[str, Any] = {}
    row_meta: dict[str, Any] = {}
    all_masks: list[np.ndarray] = []

    for sl, rows_per_dom_tier in (("fast_core", 1), ("full_extension", 2)):
        n_rows = len(schema.DOMAINS) * rows_per_dom_tier * 2
        ids = rng.integers(0, vocab_size, size=(n_rows, seq_len), dtype=np.int32)
        score_mask = np.zeros((n_rows, seq_len - 1), dtype=bool)
        score_mask[:, 2:10] = True
        valid_mask = np.ones((n_rows, seq_len - 1), dtype=bool)
        pos_buckets = np.zeros((n_rows, seq_len - 1), dtype=np.int8)
        domain_ids = np.zeros((n_rows,), dtype=np.int32)
        tier_ids = np.zeros((n_rows,), dtype=np.int32)
        idx = 0
        for d_i in range(len(schema.DOMAINS)):
            for t_i in (0, 1):  # 0=public, 1=private_vault
                for _ in range(rows_per_dom_tier):
                    domain_ids[idx] = d_i
                    tier_ids[idx] = t_i
                    idx += 1
        all_masks.append(score_mask)
        b = dict(
            ids=ids,
            score_mask=score_mask,
            valid_mask=valid_mask,
            pos_buckets=pos_buckets,
            domain_ids=domain_ids,
            tier_ids=tier_ids,
        )
        files_manifest[sl] = pc._save_bundle(root, sl, b)
        public_binding[sl] = pc._compute_public_binding_for_arrays(sl, b)
        row_meta[sl] = [
            dict(
                row=i,
                tier=schema.ID_TO_TIER[int(t)],
                domain=schema.ID_TO_DOMAIN[int(d)],
                scored_tokens=int(sm.sum()),
                valid_tokens=int(vm.sum()),
            )
            for i, (t, d, sm, vm) in enumerate(zip(tier_ids, domain_ids, score_mask, valid_mask))
        ]

    (root / "row_meta.json").write_text(json.dumps(row_meta), encoding="utf-8")
    tok_fp = hashlib.sha256(b"synthetic-tokenizer-v1").hexdigest()
    pack_manifest = {
        "corpus_version": schema.CORPUS_VERSION,
        "vocab_size": vocab_size,
        "teacher_repo": "Qwen/Qwen4-35B-A3B",
        "teacher_revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        "teacher_dtype": "bf16",
        "tokenizer_fingerprint_sha256": tok_fp,
        "row_meta_sha256": file_digest(root / "row_meta.json"),
        "files": files_manifest,
        "public_binding": public_binding,
    }
    (root / "pack_manifest.json").write_text(json.dumps(pack_manifest, indent=2), encoding="utf-8")

    total_active = int(sum(int(m.sum()) for m in all_masks))
    gen = torch.Generator().manual_seed(42)
    teacher_hidden = torch.randn((total_active, hidden_size), generator=gen, dtype=torch.bfloat16)
    lm_head = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.bfloat16)
    return pack_manifest, teacher_hidden, lm_head


def _make_deterministic_student(teacher_hidden, lm_head, tokens_all, mask_all, noise_scale: float = 0.05, priv_noise: float = 0.05, tier_ids: list[str] | None = None):
    """Build a synthetic student row_logit_fn keyed by token sequence bytes."""
    flat_sm = mask_all.reshape(-1)
    amap = np.full(flat_sm.shape, -1, dtype=np.int64)
    amap[flat_sm > 0] = np.arange(int((flat_sm > 0).sum()), dtype=np.int64)
    amap_2d = amap.reshape(mask_all.shape)

    seq_to_row: dict[bytes, tuple[int, str]] = {}
    for i in range(len(tokens_all)):
        tier = tier_ids[i] if tier_ids else "public"
        seq_to_row[tokens_all[i].tobytes()] = (i, tier)

    def _fn(seq: np.ndarray, pos: np.ndarray) -> torch.Tensor:
        r_idx, tier = seq_to_row[seq.tobytes()]
        act_ids = [int(amap_2d[r_idx, p]) for p in pos.tolist()]
        h = teacher_hidden[torch.tensor(act_ids, dtype=torch.long)]
        logits = F.linear(h.float(), lm_head.float())
        scale = priv_noise if tier != "public" else noise_scale
        if scale > 0.0:
            g = torch.Generator().manual_seed(1000 + r_idx)
            logits = logits + scale * torch.randn(logits.shape, generator=g, dtype=torch.float32)
        return logits

    return _fn


def test_public_exact_pack_export_excludes_private_and_self_kl_zero(tmp_path: Path):
    packed_dir = tmp_path / "packed"
    out_dir = tmp_path / "exact_pack"
    pm, t_hidden, lm_head = _make_synthetic_packed_dir(packed_dir)

    manifest = tp.export_public_full_standard_teacher_pack(
        packed_dir=packed_dir,
        out_dir=out_dir,
        teacher_repo=pm["teacher_repo"],
        teacher_revision=pm["teacher_revision"],
        teacher_dtype=pm["teacher_dtype"],
        teacher_full_standard_hidden=t_hidden,
        teacher_lm_head=lm_head,
        softcap=0.0,
    )
    assert manifest["schema_version"] == tp.PUBLIC_EXACT_PACK_SCHEMA
    assert manifest["private_vault_excluded"] is True
    assert manifest["tier"] == "public_only"
    assert manifest["kl_mode"] == "exact_full_vocab"
    assert manifest["public_rows"] == 30
    assert manifest["excluded_private_rows"] == 30

    m_ld, rows, toks, mask, h_pub, lm_pub = tp.load_public_exact_teacher_pack(out_dir)
    assert m_ld["public_pack_sha256"] == manifest["public_pack_sha256"]
    assert all(r["tier"] == "public" for r in rows)
    assert "private" not in (out_dir / "public_rows.json").read_text(encoding="utf-8").lower()

    # Self-KL must be 0.0 and top-1 agreement must be 100.0%
    h0 = h_pub[: rows[0]["scored_tokens"]]
    self_logits = F.linear(h0.float(), lm_pub.float())
    res = tp.compute_exact_full_vocab_row_metrics(self_logits, h0, lm_pub, row_id=rows[0]["row_id"])
    assert res["row_kl"] == 0.0
    assert res["row_top1_pct"] == 100.0
    assert len(res["row_logit_hash"]) == 64

    # Tampering any artifact must fail-closed
    (out_dir / "public_rows.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        tp.load_public_exact_teacher_pack(out_dir)


def test_exact_runner_and_verify_fast_pass_and_reject_tamper_and_benchmax(tmp_path: Path):
    packed_dir = tmp_path / "packed"
    pack_dir = tmp_path / "exact_pack"
    pm, t_hidden, lm_head = _make_synthetic_packed_dir(packed_dir)

    tp.export_public_full_standard_teacher_pack(
        packed_dir=packed_dir,
        out_dir=pack_dir,
        teacher_repo=pm["teacher_repo"],
        teacher_revision=pm["teacher_revision"],
        teacher_dtype=pm["teacher_dtype"],
        teacher_full_standard_hidden=t_hidden,
        teacher_lm_head=lm_head,
    )
    m_pub, pub_rows, pub_toks, pub_mask, pub_hidden, pub_lm = tp.load_public_exact_teacher_pack(pack_dir)

    # Save offline private teacher files for canary verification
    acts_pt = tmp_path / "teacher_acts.pt"
    lm_pt = tmp_path / "lm_head_bf16.pt"
    torch.save({"full_standard": t_hidden}, acts_pt)
    torch.save(lm_head, lm_pt)
    priv_bundle = vf.load_offline_private_canary_slice(
        packed_dir=packed_dir,
        teacher_acts_path=acts_pt,
        teacher_lm_head_path=lm_pt,
        canary_rows=10,
        seed=7,
    )

    all_rows, all_toks, all_mask, _, _ = tp._load_full_standard_pack_rows(packed_dir)
    all_tiers = [r["tier"] for r in all_rows]

    # 1) Honest student (same small noise on public & private) -> PASS
    honest_fn = _make_deterministic_student(t_hidden, lm_head, all_toks, all_mask, noise_scale=0.15, priv_noise=0.15, tier_ids=all_tiers)
    receipts = er.score_rows_exact_with_logit_fn(
        manifest=m_pub,
        rows=pub_rows,
        tokens=pub_toks,
        mask=pub_mask,
        teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=honest_fn,
        verbose=False,
    )
    payload = er.build_v1_1_submission_payload(
        manifest=m_pub,
        model_family="qwen4",
        slug="qwen4-test-honest",
        display_label="Test Honest Q4",
        provider="TestLab",
        fmt="gguf",
        hf_repo="TestLab/Qwen4-35B-A3B-GGUF",
        commit_sha="a" * 40,
        quant_file="model.gguf",
        file_sha256="b" * 64,
        disk_size_gib=22.5,
        gpu_vram_gib=12.66,
        ram_offload_gib=9.84,
        effective_bpw=4.1,
        routed_bpw=3.8,
        runner="quantmark_exact_gguf_v1_1",
        hardware="rtx4090-24g",
        submitter="tester",
        row_receipts=receipts,
    )
    assert vf.check_submission_receipt_integrity(payload) == []

    ver_ok = vf.verify_submission_fast(
        payload=payload,
        teacher_pack_manifest=m_pub,
        public_rows=pub_rows,
        public_tokens=pub_toks,
        public_mask=pub_mask,
        public_teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=honest_fn,
        private_canary_bundle=priv_bundle,
        sample_public_rows=6,
        strict_logit_hash=True,
        seed=99,
        verbose=False,
    )
    assert ver_ok["status"] == "verified"
    assert ver_ok["slug"] == payload["slug"]
    assert ver_ok["run_digest_sha256"] == payload["run_digest_sha256"]
    assert ver_ok["commit_sha_verified"] == payload["commit_sha"]
    assert ver_ok["sampled_public_rows"] == 6
    assert ver_ok["exact_logit_hash_matches"] == 6
    assert ver_ok["max_abs_row_kl_diff"] < 1e-7
    assert ver_ok["private_canary_rows"] == 10
    assert ver_ok["canary_did_status"] == "PASS"
    assert "private_canary_macro_kl" not in ver_ok
    assert "canary_did_nats" not in ver_ok
    assert "verification" not in payload
    assert payload["suite_complete"] is False
    assert ver_ok["verification_digest_sha256"] == vf.compute_verification_digest(ver_ok)

    # 2) Forged/fudged row_kl (> 1e-4 delta, re-sealed digest) -> AUTO-REJECT
    forged_receipts = [dict(r) for r in receipts]
    for r in forged_receipts:
        r["row_kl"] = max(0.0, round(r["row_kl"] - 0.002, 8))
    forged_payload = er.build_v1_1_submission_payload(
        manifest=m_pub,
        model_family="qwen4",
        slug="qwen4-test-forged",
        display_label="Test Forged Q4",
        provider="TestLab",
        fmt="gguf",
        hf_repo="TestLab/Qwen4-35B-A3B-GGUF",
        commit_sha="a" * 40,
        quant_file="model.gguf",
        file_sha256="b" * 64,
        disk_size_gib=22.5,
        gpu_vram_gib=12.66,
        ram_offload_gib=9.84,
        effective_bpw=4.1,
        routed_bpw=3.8,
        runner="quantmark_exact_gguf_v1_1",
        hardware="rtx4090-24g",
        submitter="tester",
        row_receipts=forged_receipts,
    )
    ver_forged = vf.verify_submission_fast(
        payload=forged_payload,
        teacher_pack_manifest=m_pub,
        public_rows=pub_rows,
        public_tokens=pub_toks,
        public_mask=pub_mask,
        public_teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=honest_fn,
        private_canary_bundle=priv_bundle,
        sample_public_rows=6,
        seed=99,
        verbose=False,
    )
    assert ver_forged["status"] == "rejected"
    assert any("KL mismatch" in r for r in ver_forged["rejection_reasons"])

    # 3) Benchmaxed student (great on public rows, terrible on private_vault canary) -> AUTO-REJECT
    benchmax_fn = _make_deterministic_student(t_hidden, lm_head, all_toks, all_mask, noise_scale=0.05, priv_noise=1.25, tier_ids=all_tiers)
    bm_receipts = er.score_rows_exact_with_logit_fn(
        manifest=m_pub,
        rows=pub_rows,
        tokens=pub_toks,
        mask=pub_mask,
        teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=benchmax_fn,
        verbose=False,
    )
    bm_payload = er.build_v1_1_submission_payload(
        manifest=m_pub,
        model_family="qwen4",
        slug="qwen4-test-benchmax",
        display_label="Test Benchmax Q4",
        provider="TestLab",
        fmt="gguf",
        hf_repo="TestLab/Qwen4-35B-A3B-GGUF",
        commit_sha="a" * 40,
        quant_file="model.gguf",
        file_sha256="b" * 64,
        disk_size_gib=22.5,
        gpu_vram_gib=12.66,
        ram_offload_gib=9.84,
        effective_bpw=4.1,
        routed_bpw=3.8,
        runner="quantmark_exact_gguf_v1_1",
        hardware="rtx4090-24g",
        submitter="tester",
        row_receipts=bm_receipts,
    )
    ver_bm = vf.verify_submission_fast(
        payload=bm_payload,
        teacher_pack_manifest=m_pub,
        public_rows=pub_rows,
        public_tokens=pub_toks,
        public_mask=pub_mask,
        public_teacher_hidden=pub_hidden,
        teacher_lm_head=pub_lm,
        row_logit_fn=benchmax_fn,
        private_canary_bundle=priv_bundle,
        sample_public_rows=6,
        seed=99,
        verbose=False,
    )
    assert ver_bm["status"] == "rejected"
    assert ver_bm["canary_did_status"] == "FAIL"
    assert any("Private canary DiD FAIL" in r for r in ver_bm["rejection_reasons"])


def test_split_gguf_expansion_and_download(tmp_path: Path, monkeypatch) -> None:
    parts = er.expand_split_gguf_filenames("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    assert parts == [
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    ]
    # Also normalizes when user passes shard 2 of 3
    assert er.expand_split_gguf_filenames("model-00002-of-00003.gguf") == [
        "model-00001-of-00003.gguf",
        "model-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
    ]
    assert er.expand_split_gguf_filenames("Qwen3.8-27B-UD-Q4_K_XL.gguf") == ["Qwen3.8-27B-UD-Q4_K_XL.gguf"]

    downloaded: list[tuple[str, str, str]] = []

    def _fake_dl(*, repo_id: str, filename: str, revision: str) -> str:
        downloaded.append((repo_id, filename, revision))
        out = tmp_path / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"gguf")
        return str(out)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)
    res = er.resolve_local_or_hf_quant_artifact(
        quant="unsloth/Qwen4-35B-A3B-GGUF",
        fmt="gguf",
        commit_sha="a" * 40,
        quant_file="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    )
    assert res.name == "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    assert [f for _, f, _ in downloaded] == parts


def test_format_hf_requires_quant_format(tmp_path: Path) -> None:
    out_json = tmp_path / "sub.json"
    with pytest.raises(SystemExit) as excinfo:
        er.run_exact_full_standard_cli([
            "--suite", "full_standard",
            "--model", "qwen4",
            "--quant", "nvidia/Qwen4-35B-A3B-NVFP4",
            "--format", "hf",
            "--commit-sha", "a" * 40,
            "--disk-size-gib", "20.0",
            "--out", str(out_json),
        ])
    assert excinfo.value.code == 2


def test_fast_hf_materialize_ctx_clones_and_restores(monkeypatch) -> None:
    import sys
    import types

    calls: list[str] = []

    class _FakeTensor:
        dtype = "bf16"

        def clone(self):
            calls.append("clone")
            return self

        def to(self, *, device=None, dtype=None):
            if device is not None:
                calls.append(f"dev:{device}")
            if dtype is not None:
                calls.append(f"dtype:{dtype}")
                self.dtype = dtype
            return self

    class _FakeSlice:
        def __getitem__(self, key):
            calls.append("slice")
            return _FakeTensor()

    orig_sentinel = lambda t, device=None, dtype=None: ("orig", t)  # noqa: E731
    fake_cml = types.SimpleNamespace(_materialize_copy=orig_sentinel)
    fake_transformers = types.SimpleNamespace(core_model_loading=fake_cml)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.core_model_loading", fake_cml)

    with er._fast_hf_materialize_ctx():
        assert fake_cml._materialize_copy is not orig_sentinel
        res = fake_cml._materialize_copy(_FakeSlice(), device="cuda:0", dtype="bf16")
        assert isinstance(res, _FakeTensor)
        # Same dtype skipped; device copy ran after clone
        assert calls == ["slice", "clone", "dev:cuda:0"]
        res2 = fake_cml._materialize_copy(_FakeSlice(), device="cuda:0", dtype="fp32")
        assert res2.dtype == "fp32"
        assert calls[-4:] == ["slice", "clone", "dev:cuda:0", "dtype:fp32"]

    assert fake_cml._materialize_copy is orig_sentinel


def test_validate_submission_v1_1_and_leaderboard_ingestion(tmp_path: Path) -> None:
    from quant.kl_eval import build_leaderboard as bl
    from quant.kl_eval import validate_submission as vs

    # Build a valid synthetic v1.1 full_standard payload across all 10 canonical domains (21 rows/domain)
    row_receipts = []
    for dom in schema.DOMAINS:
        for i in range(21):
            row_receipts.append({
                "row_id": f"{'fast_core' if i < 7 else 'full_extension'}:{dom}:{i}",
                "domain": dom,
                "slice": "fast_core" if i < 7 else "full_extension",
                "scored_tokens": 100,
                "row_kl": 0.05,
                "row_top1_pct": 95.0,
                "row_logit_hash": hashlib.sha256(f"{dom}:{i}".encode()).hexdigest(),
            })
    manifest = {
        "teacher_repo": "Qwen/Qwen3.8-27B",
        "teacher_dtype": "bf16",
        "teacher_revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "tokenizer_fingerprint_sha256": "a" * 64,
        "public_pack_sha256": "b" * 64,
        "split": "full_standard",
        "logit_hash_spec": tp.LOGIT_HASH_SPEC,
    }
    payload = er.build_v1_1_submission_payload(
        manifest=manifest,
        model_family="qwen38",
        slug="qwen38-test-fp8",
        display_label="Qwen3.8 Test FP8",
        provider="Qwen",
        fmt="fp8",
        hf_repo="Qwen/Qwen3.8-27B-FP8",
        commit_sha="c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
        quant_file="",
        file_sha256="",
        disk_size_gib=28.75,
        effective_bpw=8.89,
        routed_bpw=None,
        runner="quantmark_exact_hf_v1_1",
        hardware="local-gpu",
        submitter="kindlingai",
        row_receipts=row_receipts,
    )
    assert vs.validate_submission_dict(payload, where="valid_v1_1.json") == []

    # A pull request cannot carry its own verification: ours live in <results-dir>/verifications/
    self_verified = dict(payload, verification={"status": "verified"})
    assert any("unsupported submission fields" in e for e in vs.validate_submission_dict(self_verified))

    # Tampered row_receipts fails both row_receipts_sha256 and domain parity
    tampered = json.loads(json.dumps(payload))
    tampered["row_receipts"][0]["row_kl"] = 0.99
    errs = vs.validate_submission_dict(tampered, where="tampered_v1_1.json")
    assert any("row_receipts_sha256" in e for e in errs)
    tampered["row_receipts_sha256"] = er.compute_row_receipts_sha256(tampered["row_receipts"])
    errs = vs.validate_submission_dict(tampered, where="resealed_v1_1.json")
    assert any("do not reproduce by_domain" in e for e in errs)

    # Leaderboard ingests v1.1 full_standard submission cleanly with exact full_standard repro_cmd
    sub_file = tmp_path / "qwen38-test-fp8.json"
    sub_file.write_text(json.dumps(payload), encoding="utf-8")
    rec = bl.load_community_submission(sub_file, public=True)
    assert rec is not None
    assert rec["slice"] == "full_standard"
    assert rec["has_full"] is True
    assert rec["is_full_10_domain"] is True
    assert rec["is_primary_ranked"] is False  # until our own verify-fast result promotes it
    assert rec["scoring_mode"] == "exact_full_vocab"
    assert "--suite full_standard" in rec.get("repro_cmd", "")
    assert "seal_receipt_cmd" not in rec




@pytest.mark.parametrize("family", ["muse-glimmer-30b", "gemma4-26b", "gemma4-31b"])
def test_output_scaling_applies_to_teacher_only(tmp_path: Path, family: str):
    """Engines return final logits, so a lossless quant must score 0 and raw lm_head output must be refused."""
    repo, revision, dtype = vs.TEACHERS[family]
    mult, cap = tp.OUTPUT_SCALING[repo]
    pm, t_hidden, lm_head = _make_synthetic_packed_dir(tmp_path / "packed")
    out_dir = tmp_path / "pack"
    export = dict(packed_dir=tmp_path / "packed", out_dir=out_dir, teacher_repo=repo, teacher_revision=revision,
                  teacher_dtype=dtype, teacher_full_standard_hidden=t_hidden * 8, teacher_lm_head=lm_head * 8)
    with pytest.raises(ValueError, match="does not match"):
        tp.export_public_full_standard_teacher_pack(**export, softcap=0.0)
    tp.export_public_full_standard_teacher_pack(**export)
    m, rows, toks, mask, hidden, lm = tp.load_public_exact_teacher_pack(out_dir)
    assert (m["output_multiplier"], m["softcap"]) == (mult, cap)

    raw = F.linear(hidden.float(), lm.float())
    assert float(raw.abs().max()) > cap  # the cap must matter, or this test proves nothing
    final = cap * torch.tanh(raw * mult / cap)
    offsets = {toks[i].tobytes(): er._build_row_offsets(rows, mask)[i] for i in range(len(rows))}

    def score(logits):
        return er.score_rows_exact_with_logit_fn(
            manifest=m, rows=rows, tokens=toks, mask=mask, teacher_hidden=hidden, teacher_lm_head=lm,
            row_logit_fn=lambda seq, pos: logits[slice(*offsets[seq.tobytes()])], verbose=False)

    assert max(r["row_kl"] for r in score(final)) < 1e-9
    assert max(r["row_kl"] for r in score(cap * torch.tanh(final / cap))) > 1e-3  # the old double cap
    with pytest.raises(ValueError, match="raw lm_head output"):
        score(raw)

    # A pack without the right scaling, or with the digest of the first packs, is refused.
    path = out_dir / "manifest.json"
    old_digest = hashlib.sha256(json.dumps(m["artifacts_sha256"], sort_keys=True).encode()).hexdigest()
    assert old_digest != m["public_pack_sha256"]
    for change, message in (({"output_multiplier": 1.0, "softcap": 0.0}, "retired pack"),
                            ({"public_pack_sha256": old_digest}, "digest mismatch")):
        path.write_text(json.dumps({**m, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            tp.load_public_exact_teacher_pack(out_dir)


def test_verify_fast_api_refuses_retired_packs(tmp_path: Path):
    """The Python API gets a manifest directly, so the check cannot live only in the pack loader."""
    for sha, family in vs.RETIRED_PACK_SHA256.items():
        repo = vs.TEACHERS[family][0]
        mult, cap = tp.OUTPUT_SCALING[repo]
        rows = [{"row_id": "fast_core:0", "domain": "code", "slice": "fast_core", "scored_tokens": 2}]
        toks, mask = np.zeros((1, 3), dtype=np.int32), np.ones((1, 2), dtype=np.int8)
        hidden, lm = torch.ones((2, 1)), torch.tensor([[10.0], [8.0], [-1.0]])
        final = cap * torch.tanh(F.linear(hidden, lm) * mult / cap)
        args = dict(rows=rows, tokens=toks, mask=mask, teacher_hidden=hidden, teacher_lm_head=lm,
                    row_logit_fn=lambda seq, pos: final, verbose=False)
        good = {"teacher_repo": repo, "teacher_revision": "a" * 40, "teacher_dtype": "bf16", "split": "full_standard",
                "tokenizer_fingerprint_sha256": "a" * 64, "output_multiplier": mult, "softcap": cap, "public_pack_sha256": "c" * 64}
        receipts = er.score_rows_exact_with_logit_fn(manifest=good, **args)
        assert receipts[0]["row_kl"] == 0.0
        bad = [{**good, "public_pack_sha256": sha}]
        if family == "muse-glimmer-30b":  # its first manifest had no scaling at all
            bad.append({**good, "public_pack_sha256": sha, "output_multiplier": 1.0, "softcap": 0.0})
        for manifest in (good, *bad):
            payload = er.build_v1_1_submission_payload(
                manifest=manifest, model_family=family, slug="x", display_label="x", provider="x", fmt="gguf", hf_repo="a/b",
                commit_sha="a" * 40, quant_file="", file_sha256="", disk_size_gib=1.0, effective_bpw=None, routed_bpw=None,
                runner="x", hardware="x", submitter="x", row_receipts=receipts)
            replay = dict(payload=payload, teacher_pack_manifest=manifest, public_rows=rows, public_tokens=toks, public_mask=mask,
                          public_teacher_hidden=hidden, teacher_lm_head=lm, row_logit_fn=lambda seq, pos: final, verbose=False)
            if manifest is good:
                assert vf.verify_submission_fast(**replay)["status"] == "verified"
            else:
                with pytest.raises(ValueError, match="retired"):
                    vf.verify_submission_fast(**replay)


def test_pack_digest_is_unchanged_without_output_scaling():
    artifacts = {"b": "2" * 64, "a": "1" * 64}
    assert tp.exact_pack_digest(artifacts, 1.0, 0.0) == hashlib.sha256(json.dumps(artifacts, sort_keys=True).encode()).hexdigest()


def test_scores_from_retired_packs_fail_validation():
    for sha, family in vs.RETIRED_PACK_SHA256.items():
        errs = vs.validate_submission_dict({"model_family": family, "corpus_sha256": sha}, where="x")
        assert any(f"retired {family} full_standard teacher pack" in e for e in errs)
        assert not any("retired" in e for e in vs.validate_submission_dict({"model_family": family, "corpus_sha256": "0" * 64}, where="x"))


def test_gguf_file_name_selects_that_file():
    """`--file` names a real file: measure that file's own group, or stop. Never a similar one."""
    from quant.kl_eval.inspect_quant import select_gguf

    def pick(variant, *names):
        return [e["path"] for e in select_gguf([{"path": n, "size": 1} for n in names], variant)]

    q8 = ["Q8/M-Q8-00001-of-00002.gguf", "Q8/M-Q8-00002-of-00002.gguf"]
    names = ["M-Q4_K.gguf", "M-Q4_K.v2.gguf", "M-Q4_K_M.gguf", "old/M-Q4_K.gguf", *q8]
    for name in names[:4]:
        assert pick(name, *names) == [name]
    assert pick("m-q4_k_m.GGUF", *names) == ["M-Q4_K_M.gguf"]
    assert pick(q8[0], *names) == pick(q8[1], *names) == pick("Q8/M-Q8", *names) == q8
    assert pick("Q8/M-Q8.gguf", "Q8/M-Q8.gguf", *q8) == ["Q8/M-Q8.gguf"]
    assert pick("Q4_K_M", *names) == ["M-Q4_K_M.gguf"]  # a variant without .gguf still matches loosely

    # literal case wins; two files that differ only in case are ambiguous for a third spelling
    assert pick("a.gguf", "A.gguf", "a.gguf") == ["a.gguf"]
    for variant, present in (
        ("M-Q4_K.gguf", ["M-Q4_K_M.gguf"]),
        ("M-Q4_K.gguf", ["old/M-Q4_K.gguf"]),
        ("Q8/M-Q8-00001-of-00003.gguf", q8),
        ("aB.gguf", ["AB.gguf", "ab.gguf"]),
    ):
        with pytest.raises(ValueError, match="GGUF file"):
            pick(variant, *present)

    # names that share a normalized group stay apart
    upper = [n.replace(".gguf", ".GGUF") for n in q8]
    for name in ("a.gguf", "a.GGUF"):
        assert pick(name, "a.gguf", "a.GGUF") == [name]
    assert pick(q8[0], *q8, *upper) == q8
    assert pick(upper[1], *q8, *upper) == upper
    for present in ([q8[0]], [q8[0], "Q8/M-Q8.gguf-00002-of-00002.gguf"], [q8[0], upper[1]]):
        with pytest.raises(ValueError, match="Incomplete"):
            pick(q8[0], *present)
