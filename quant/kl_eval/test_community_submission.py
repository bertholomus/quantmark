#!/usr/bin/env python3
"""Tests for QuantMark public teacher pack export, community eval CLI, CI validator, and leaderboard ingestion."""
from __future__ import annotations

import hashlib
import http.server
import json
import math
import socketserver
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from quant.kl_eval import build_leaderboard as bl
from quant.kl_eval import community_eval as ce
from quant.kl_eval import teacher_pack as tp
from quant.kl_eval import validate_submission as vs


def _write_test_pack(root: Path, bundles: dict, **metadata) -> None:
    """Create minimal self-contained packed corpus + manifest + receipts for public-repo tests."""
    from quant.kl_eval import pack_corpus as pc
    from quant.kl_eval.loaders.base import file_digest
    from quant.kl_eval.schema import DOMAIN_TO_ID, TIER_TO_ID

    root.mkdir(parents=True, exist_ok=True)
    domains = {v: k for k, v in DOMAIN_TO_ID.items()}
    tiers = {v: k for k, v in TIER_TO_ID.items()}
    rows, files, public = {}, {}, {}
    for stem, b in bundles.items():
        files[stem] = pc._save_bundle(root, stem, b)
        public[stem] = pc._compute_public_binding_for_arrays(stem, b)
        if stem != "full_standard":
            rows[stem] = [
                dict(
                    row=i,
                    tier=tiers[t],
                    domain=domains[d],
                    scored_tokens=int(sm.sum()),
                    valid_tokens=int(vm.sum()),
                )
                for i, (t, d, sm, vm) in enumerate(
                    zip(b["tier_ids"], b["domain_ids"], b["score_mask"], b["valid_mask"])
                )
            ]
    (root / "row_meta.json").write_text(json.dumps(rows))
    manifest = dict(
        files=files,
        public_binding=public,
        row_meta_sha256=file_digest(root / "row_meta.json"),
        tokenizer_fingerprint_sha256="a" * 64,
        vocab_size=1024,
        corpus_version="kindling-kl-eval-v1",
        **metadata,
    )
    if hasattr(pc, "pack_content_sha256") and not any(
        np.any(b["tier_ids"] == TIER_TO_ID["private_vault"]) for b in bundles.values()
    ):
        manifest["pack_content_sha256"] = pc.pack_content_sha256(manifest)
    (root / "pack_manifest.json").write_text(json.dumps(manifest))


def _export_fixture(packed, out_dir):
    from quant.kl_eval.schema import DOMAIN_TO_ID
    repo, rev, dtype = vs.TEACHERS["qwen4"]
    teacher = dict(teacher_repo=repo, teacher_revision=rev, teacher_dtype=dtype)
    # Interleave the public and private rows of every canonical domain.
    domains = [d for d in vs.DOMAINS for _ in range(14)]
    n = len(domains)
    ids = np.arange(n * 3, dtype=np.int32).reshape(n, 3)
    mask = np.ones((n, 2), dtype=bool)
    bundle = dict(ids=ids, score_mask=mask, valid_mask=mask, pos_buckets=np.zeros_like(mask, dtype=np.int8),
                  domain_ids=np.array([DOMAIN_TO_ID[d] for d in domains]), tier_ids=np.arange(n) % 2)
    _write_test_pack(packed, {"fast_core": bundle}, **teacher)
    data = dict(topk_ids=np.tile([10,11,12,13], (n, 2, 1)),
                topk_logprobs=np.tile(np.log([.5,.2,.12,.08]), (n, 2, 1)))
    if hasattr(tp, "bind_teacher_data"):
        data["teacher_receipt"] = tp.bind_teacher_data(packed, "fast_core", **teacher, **data)
    else:
        # Pre-merge exporter reads the old sidecar names.
        rows = json.loads((packed/"row_meta.json").read_text())["fast_core"]
        (packed/"fast_core_rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        np.save(packed/"fast_core_tokens.npy", ids)
        np.save(packed/"fast_core_mask.npy", mask)
    return tp.export_public_teacher_pack(packed_dir=packed, out_dir=out_dir, **teacher, **data)


def test_public_teacher_pack_excludes_all_private_rows_and_bounds_kl(tmp_path: Path) -> None:
    out_dir = tmp_path / "pub_pack"
    manifest = _export_fixture(tmp_path/"packed", out_dir)
    assert manifest["private_vault_excluded"] is True
    assert manifest["public_rows"] == manifest["excluded_private_rows"] == 70
    assert manifest["topk_k"] == 4
    if hasattr(tp, "bind_teacher_data"):
        assert ce._public_pack(out_dir)[0]["scoring_mode"] == "topk_lower_bound"

    exported_rows = json.loads((out_dir / "public_rows.json").read_text(encoding="utf-8"))
    assert len(exported_rows) == 70
    assert np.array_equal(np.load(out_dir/"public_tokens.npy")[:, 0], np.arange(70)*6)
    assert all(r["tier"] == "public" for r in exported_rows)
    assert all(not r["row_id"].startswith("priv:") for r in exported_rows)

    # Identical student logprobs -> KL == 0
    tail = np.load(out_dir / "teacher_tail_mass.npy")
    pub_lp = np.load(out_dir / "teacher_topk_logprobs.npy")
    kl_zero = tp.compute_topk_kl_with_tail(pub_lp, pub_lp, tail)
    assert float(np.max(kl_zero)) < 1e-4

    # Perturbed student logprobs -> strictly positive KL
    shifted = pub_lp.astype(np.float64) - 0.15
    kl_pos = tp.compute_topk_kl_with_tail(pub_lp, shifted, tail)
    assert float(np.min(kl_pos)) > 0.01


def test_openai_compatible_eval_validator_and_leaderboard_ingestion(tmp_path: Path) -> None:
    pack_dir = tmp_path/"api"
    if hasattr(tp, "bind_teacher_data"):
        _export_fixture(tmp_path/"packed", pack_dir)
    else:
        pack_dir = _api_pack(tmp_path)

    # Start local mock OpenAI /v1/completions server returning slightly shifted student logprobs
    class MockHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            seq_len = len(req["prompt"])
            # Slightly worse than teacher probs [0.50, 0.20, 0.12, 0.08]
            s_map = {"10": math.log(0.45), "11": math.log(0.22), "12": math.log(0.13), "13": math.log(0.09)}
            resp = {"choices": [{"logprobs": {"token_ids": req["prompt"],
                                              "top_logprobs": [None]+[s_map]*(seq_len-1)}}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        sub_out = tmp_path / "submissions" / "qwen4-35b-a3b" / "unsloth" / "ud-q4-k-xl.json"
        rc_code = ce.main(
            [
                "--model", "Qwen/Qwen4-35B-A3B",
                "--quant", "unsloth/Qwen4-35B-A3B-GGUF",
                "--format", "openai-api", "--quant-format", "gguf",
                "--file", "UD-Q4_K_XL",
                "--disk-size-gib", "33.75",
                "--effective-bpw", "5.14",
                "--teacher-pack", str(pack_dir),
                "--api-base", f"http://127.0.0.1:{port}/v1",
                "--submitter", "tester",
                "--out", str(sub_out),
            ]
        )
        assert rc_code == 0
        assert sub_out.is_file()
    finally:
        srv.shutdown()
        srv.server_close()

    # Validator passes clean submission
    n_files, errs = vs.validate_paths([tmp_path / "submissions"], check_hf=False)
    assert n_files == 1
    assert errs == []

    # Leaderboard ingests community submission cleanly with trust_tier == "community"
    lb_out = tmp_path / "lb"
    payload = bl.build_leaderboard(
        results_dir=tmp_path / "empty_results",
        submissions_dir=tmp_path / "submissions",
        out_dir=lb_out,
        public=True,
        skip_cards=True,
    )
    assert payload["arms_count"] == 1
    arm = payload["arms"][0]
    assert arm["trust_tier"] == "community"
    assert arm["provider"] == "Unsloth"
    assert arm["kl_mode"] == "topk_api_k4"
    assert arm["disk_size_gib"] == 33.75

    # Tampering with macro_all_kl fails validator (digest + consistency mismatch)
    tampered = json.loads(sub_out.read_text(encoding="utf-8"))
    tampered["macro_all_kl"] = 0.00001
    t_errs = vs.validate_submission_dict(tampered, where="tampered.json")
    assert any("digest" in e or "does not match" in e for e in t_errs)

    # Abliterated repo fails clean-base check
    ablit = json.loads(sub_out.read_text(encoding="utf-8"))
    ablit["hf_repo"] = "huihui-ai/Qwen4-35B-A3B-abliterated-GGUF"
    ablit["run_digest_sha256"] = vs.compute_run_digest(ablit)
    a_errs = vs.validate_submission_dict(ablit, where="ablit.json")
    assert any("abliterated" in e.lower() for e in a_errs)

    # Verified public third-party HF FITQ repo passes validator + leaderboard ingestion
    fitq_ok = json.loads(sub_out.read_text(encoding="utf-8"))
    fitq_ok["slug"] = "qwen4-aktor-lab-fitq-4.00bpw"
    fitq_ok["display_label"] = "aktor-lab FITQ 4.00bpw"
    fitq_ok["provider"] = "aktor-lab"
    fitq_ok["format"] = "fitq"
    fitq_ok["hf_repo"] = "aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw"
    fitq_ok["run_digest_sha256"] = vs.compute_run_digest(fitq_ok)
    assert vs.validate_submission_dict(fitq_ok, where="fitq_ok.json") == []

    # Unlisted / local / internal FITQ submission is strictly rejected
    fitq_bad = dict(fitq_ok)
    fitq_bad["hf_repo"] = "kindlingai/Qwen4-35B-A3B-FITQ-local"
    fitq_bad["run_digest_sha256"] = vs.compute_run_digest(fitq_bad)
    f_errs = vs.validate_submission_dict(fitq_bad, where="fitq_bad.json")
    assert any("un-whitelisted" in e.lower() or "public scrub violation" in e.lower() for e in f_errs)

    # Verified third-party FITQ repo containing an internal S05 term is STILL rejected
    fitq_s05 = dict(fitq_ok)
    fitq_s05["display_label"] = "aktor-lab FITQ " + "q" + "heal"
    fitq_s05["run_digest_sha256"] = vs.compute_run_digest(fitq_s05)
    s_errs = vs.validate_submission_dict(fitq_s05, where="fitq_s05.json")
    assert any("public scrub violation" in e.lower() for e in s_errs)


def _api_pack(tmp_path):
    root = tmp_path/"api"
    root.mkdir()
    rows = [{"row_id": str(i)+d, "tier": "public", "domain": d, "slice": "fast_core", "scored_tokens": 2}
            for d in vs.DOMAINS for i in range(7)]
    n = len(rows)
    (root/"public_rows.json").write_text(json.dumps(rows))
    np.save(root/"public_tokens.npy", np.arange(n*3).reshape(n, 3))
    np.save(root/"public_mask.npy", np.ones((n, 2), dtype=bool))
    np.save(root/"teacher_topk_ids.npy", np.tile([10,11,12,13], (n, 2, 1)))
    np.save(root/"teacher_topk_logprobs.npy", np.tile(np.log([.5,.2,.12,.08]), (n, 2, 1)))
    np.save(root/"teacher_tail_mass.npy", np.full((n, 2), .1))
    repo, rev, dtype = vs.TEACHERS["qwen4"]
    m = dict(teacher_repo=repo, teacher_revision=rev, teacher_dtype=dtype, tokenizer_hash="a"*64,
             private_vault_excluded=True, tier="public_only", split="fast_core", public_rows=n,
             scored_tokens=2*n, kl_mode="exact_full_vocab", topk_k=4)
    _seal(root, m)
    return root


def _seal(root, m):
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.name != "manifest.json"}
    m.update(artifacts_sha256=hashes, public_pack_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())
    (root/"manifest.json").write_text(json.dumps(m))


def test_echo_alignment_and_support():
    echo = {"token_ids": [0, 1, 2], "top_logprobs": [None, {"10": math.log(.49)}, {"11": math.log(.51)}]}
    def score(block):
        return ce._echo_probs(block, [0,1,2], np.array([1,0]), np.array([[10],[11]]))
    lp, hits = score(echo)
    assert hits == 1 and np.exp(lp[0,0]) == pytest.approx(.49)
    for bad in ([0,0,1,2], [1,0,2], [0,1]):
        with pytest.raises(ValueError):
            score(dict(echo, token_ids=bad))
    for bad in ({"11": math.log(.51)}, {"decoded": math.log(.49)}, None):
        with pytest.raises(ValueError):
            score(dict(echo, top_logprobs=[None,bad,None]))
    with pytest.raises(ValueError):
        score(dict(echo, top_logprobs=[None]+echo["top_logprobs"]))


def test_private_stale_or_mislabeled_pack(tmp_path):
    root = _api_pack(tmp_path)
    m = ce._public_pack(root)[0]
    assert m["kl_mode"] == "topk_api_k4"
    with pytest.raises(ValueError, match="Requested teacher"):
        ce.score_openai_compatible_server(teacher_pack_dir=root, api_base="", model_name="student", expected_teacher="Wrong/Teacher")
    for field, invalid in (("teacher_repo", "Wrong/Teacher"), ("teacher_revision","a"*40),
                           ("tokenizer_hash",""), ("tokenizer_fingerprint_sha256", "b"*64), ("topk_k",0), ("public_pack_sha256","a"*64)):
        (root/"manifest.json").write_text(json.dumps({**m, field:invalid}))
        with pytest.raises(ValueError):
            ce._public_pack(root)
    _seal(root,m)
    file = root/"public_rows.json"
    rows = json.loads(file.read_text())
    rows[-1]["tier"] = "private_vault"
    file.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="hash"):
        ce._public_pack(root)
    _seal(root,m)
    with pytest.raises(ValueError, match="Private"):
        ce._public_pack(root)


def valid_submission():
    repo, rev, dtype = vs.TEACHERS["qwen4"]
    return ce.build_submission_payload(model_family="qwen4", teacher_repo=repo, teacher_dtype=dtype,
        teacher_revision=rev, tokenizer_hash="b"*64, slice_name="fast_core", slug="qwen4-gguf",
        display_label="Qwen test", provider="Unsloth", fmt="gguf", hf_repo="unsloth/Qwen4-GGUF",
        commit_sha="a"*40, quant_file="q.gguf", file_sha256="e"*64, disk_size_gib=20.,
        effective_bpw=4.5, routed_bpw=4., corpus_version=vs.CORPUS_VERSION, corpus_sha256="d"*64,
        kl_mode="topk_api_k4", runner="openai_compatible_api", hardware="cpu", submitter="tester",
        by_domain={d:dict(rows=7, scored_tokens=70, mean_kl=.2) for d in vs.DOMAINS}, top1_match_rate=.9)


def reseal(data):
    data["run_digest_sha256"] = vs.compute_run_digest(data)
    return data


def test_submission_inventory_digest_and_policy():
    good = valid_submission()
    assert vs.validate_submission_dict(good) == []
    for key in good.keys()-{"run_digest_sha256"}:
        assert vs.compute_run_digest({**good, key:"changed"}) != good["run_digest_sha256"], key
    for key, bad in (("trust_tier","verified"), ("top1_match_rate",2), ("teacher_dtype","bad"),
                     ("routed_bpw",-1), ("disk_size_gib",0), ("effective_bpw",float("inf")),
                     ("macro_all_kl",float("nan")), ("fidelity_pct",101), ("macro_all_kl",-1),
                     ("corpus_sha256","unknown"), ("teacher_repo","Other/Teacher"), ("topk_k",0),
                     ("scoring_mode","exact_full_vocab"), ("suite_complete",True)):
        assert vs.validate_submission_dict(reseal({**good,key:bad})), key
    for field,bad in (("rows",0),("scored_tokens",1),("mean_kl",float("nan")),("mean_kl",-1),
                      ("fidelity_pct",101),("extra",{})):
        copy = valid_submission()
        copy["by_domain"]["code"][field] = bad
        assert vs.validate_submission_dict(reseal(copy))
    bad = valid_submission()
    bad["by_domain"]["invented"] = bad["by_domain"].pop("code")
    assert vs.validate_submission_dict(reseal(bad))
    dirty = reseal(dict(good, hf_repo="test/uncensored", allow_modified_base=True))
    assert vs.validate_submission_dict(dirty)
    del dirty["allow_modified_base"]
    assert not vs.validate_submission_dict(reseal(dirty), allow_modified_base=True)


@pytest.mark.parametrize(
    "value",
    [
        "user" + "@example.org",
        "/Us" + "ers/Somebody/file",
        "/ho" + "me/example/file",
        "10." + "1.2.3",
        "192." + "168.1.1",
        "hf_" + "z" * 32,
        "private" + "_vault",
    ],
)
def test_recursive_scrub(value):
    assert vs.validate_submission_dict(reseal(dict(valid_submission(), display_label=value)))
    nested = reseal(dict(valid_submission(), other=[{"private":value}]))
    assert any("scrub" in e for e in vs.validate_submission_dict(nested))


def test_summary_requires_matching_public_receipts(tmp_path):
    from quant.kl_eval.compare_kl import _canonical_json_sha256
    from quant.kl_eval.emit_scores import summarize_score_payload
    good = valid_submission()
    meta = {k:good[k] for k in ("teacher_repo","teacher_revision","teacher_dtype","disk_size_gib",
                                "effective_bpw","provider","format")}
    meta.update(arm="qwen4-a", family="qwen4", model_id_or_path=good["hf_repo"]+"@"+"a"*40,
                hardware="cpu", engine="eval", kl_mode="topk_lumped_lower_bound", topk_k=4,
                tokenizer_fingerprint_sha256=good["tokenizer_hash"], visibility="public")
    scores, run = tmp_path/"summary.json", tmp_path/"run_meta.json"
    def convert(**kwargs):
        args = dict(scores_summary_path=scores, run_meta_path=run, slice_name="fast_core",
                    hf_repo="", commit_sha="", quant_file="", file_sha256="", submitter="tester")
        return ce.convert_scores_summary_to_submission(**{**args, **kwargs})
    with pytest.raises(ValueError):
        convert()
    run.write_text(json.dumps(meta))
    binding = dict(pack_sha256="a"*64, public_binding={"public_ids_sha256":"b"*64},
                   score_mask_sha256="c"*64, valid_mask_sha256="d"*64, pos_buckets_sha256="e"*64)
    n = 70
    score = dict(binding, corpus_version=vs.CORPUS_VERSION, metadata=meta, row_tiers=["public"]*n,
                 row_slices=["fast_core"]*n, row_kl=[.2]*n, row_tokens=[10]*n, row_domains=list(vs.DOMAINS)*7,
                 row_ids=list(map(str,range(n))), private_binding={"private_rows":0})
    def write():
        score["scorecard_sha256"] = _canonical_json_sha256(score)
        (tmp_path/"fast_core.json").write_text(json.dumps(score))
        scores.write_text(json.dumps(dict(metadata=meta, fast_core=summarize_score_payload(score,n_boot=10),
                                          fast_core_binding=dict(binding,slices=["fast_core"]))))
    write()
    sub = convert()
    assert sub["scoring_mode"] == "topk_lower_bound" and not sub["suite_complete"]
    for args in (dict(hf_repo="Alien/Other"),dict(slice_name=""),dict(quant_file="wrong")):
        with pytest.raises(ValueError):
            convert(**args)
    for change in (dict(arm="unrelated"), dict(topk_k=22), dict(quant_file="another")):
        run.write_text(json.dumps(dict(meta, **change)))
        with pytest.raises(ValueError):
            convert()
    run.write_text(json.dumps(meta))
    score["row_tiers"][0] = "private_vault"
    write()
    with pytest.raises(ValueError):
        convert()


def test_eval_cli_help(capsys):
    from quant.kl_eval.__main__ import main
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "--from-summary" in text and "--slice" in text and "--quant-format" in text
    with pytest.raises(SystemExit):
        main(["eval","--from-summary","folder/summary.json","--out","never.json"])


def test_openai_api_near_certain_float64_tail_and_true_divergence(tmp_path: Path) -> None:
    """Near-certain student logprobs whose float64 exp().sum() rounds >= 1.0 must not false-reject."""
    root = _api_pack(tmp_path)
    # Replace teacher top-K with near-certain distribution (top1 lp ~ -2.3e-14, tail ~ 2.3e-14)
    n = 70
    t_lp = np.tile(np.array([-2.3e-14, -36.0, -37.0, -38.0], dtype=np.float64), (n, 2, 1))
    t_tail = np.maximum(0.0, -np.expm1(ce._student_topk_logsumexp(t_lp)))
    assert float(np.min(t_tail)) > 0.0 and float(np.max(t_tail)) < 1e-12
    np.save(root / "teacher_topk_logprobs.npy", t_lp)
    np.save(root / "teacher_tail_mass.npy", t_tail)
    m = json.loads((root / "manifest.json").read_text())
    _seal(root, m)

    # Position 0: student top-1 lp -3.8e-12 with float64 sum == 1.0 (exact rounding boundary)
    # Position 1: student top-1 lp 0.0 + tiny second token (float32 log_softmax overshoot ~1.4e-11)
    s_map_round_1 = {"10": -3.8e-12, "11": math.log(3.8e-12), "12": -40.0, "13": -41.0}
    s_map_f32_zero = {"10": 0.0, "11": -25.0, "12": -40.0, "13": -41.0}
    assert sum(math.exp(v) for v in s_map_round_1.values()) >= 1.0
    assert sum(math.exp(v) for v in s_map_f32_zero.values()) > 1.0

    class MockNearCertainHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = {"choices": [{"logprobs": {
                "token_ids": req["prompt"],
                "top_logprobs": [None, s_map_round_1, s_map_f32_zero],
            }}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), MockNearCertainHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        by_dom, top1, _ = ce.score_openai_compatible_server(
            teacher_pack_dir=root,
            api_base=f"http://127.0.0.1:{port}/v1",
            model_name="student-near-certain",
        )
        assert top1 == pytest.approx(1.0)
        assert all(math.isfinite(d["mean_kl"]) and d["mean_kl"] < 1e-8 for d in by_dom.values())

        # Genuine divergence (large teacher tail 0.10 against zero student tail) must still raise
        (tmp_path / "div").mkdir()
        div_root = _api_pack(tmp_path / "div")
        with pytest.raises(ValueError, match="Divergent or unrepresentable student tail"):
            ce.score_openai_compatible_server(
                teacher_pack_dir=div_root,
                api_base=f"http://127.0.0.1:{port}/v1",
                model_name="student-divergent",
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_validate_check_hf_requires_commit_sha_and_provider_inference(monkeypatch) -> None:
    monkeypatch.setattr(vs, "check_hf_repo_live", lambda repo, timeout=10.0: (True, "HTTP 200"))
    good = valid_submission()
    assert vs.validate_submission_dict(good, check_hf=True) == []
    no_sha = reseal(dict(good, commit_sha=""))
    assert vs.validate_submission_dict(no_sha, check_hf=False) == []
    errs = vs.validate_submission_dict(no_sha, check_hf=True)
    assert any("commit_sha" in e for e in errs)

    # Provider inference preserves third-party HF org for MLX repos while keeping mlx-community intact
    assert bl.infer_provider("AcmeQuant/GLM-5.3-Flash-MLX-4bit-MTP", "mlx", hf_repo="AcmeQuant/GLM-5.3-Flash-MLX-4bit-MTP") == "AcmeQuant"
    assert bl.infer_provider("mlx-community/Qwen4-35B-A3B-4bit", "mlx", hf_repo="mlx-community/Qwen4-35B-A3B-4bit") == "MLX Community"
    assert bl.infer_provider("qwen4-generic-mlx-4bit", "mlx") == "MLX Community"


def test_community_host_ram_offload_declaration_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """Option (a): community host-RAM offload declaration (gpu_vram_gib, ram_offload_gib, offload_note)."""
    # 1. Valid Mia-AiLab host-RAM-PLE submissions (24GB at 57.63 GiB explicit BPW, 16GB at 52.11 GiB auto-BPW)
    base = dict(
        valid_submission(),
        slug="qwen4-mia-ailab-exl3-24gb",
        display_label="Qwen4 EXL3 Mia-AiLab 24GB",
        provider="Mia-AiLab",
        format="exl3",
        hf_repo="Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB",
        disk_size_gib=57.63,
        effective_bpw=4.776,
    )
    sub_24 = reseal({
        **base,
        "gpu_vram_gib": 19.48,
        "ram_offload_gib": 38.15,
        "offload_note": "PLE in System RAM",
    })
    assert vs.validate_submission_dict(sub_24) == []

    sub_16 = reseal({
        **base,
        "slug": "qwen4-mia-ailab-exl3-16gb",
        "display_label": "Qwen4 EXL3 Mia-AiLab 16GB",
        "hf_repo": "Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB",
        "disk_size_gib": 52.11,
        "effective_bpw": None,
        "gpu_vram_gib": 13.96,
        "ram_offload_gib": 38.15,
        "offload_note": "PLE in System RAM",
    })
    assert vs.validate_submission_dict(sub_16) == []

    p24 = tmp_path / "exl3-24gb.json"
    p16 = tmp_path / "exl3-16gb.json"
    p24.write_text(json.dumps(sub_24), encoding="utf-8")
    p16.write_text(json.dumps(sub_16), encoding="utf-8")

    rec_24 = bl.load_community_submission(p24, public=True)
    rec_16 = bl.load_community_submission(p16, public=True)
    assert rec_24 is not None and rec_16 is not None
    assert rec_24["vram_split_recorded"] is True
    assert rec_24["gpu_vram_gib"] == pytest.approx(19.48, abs=1e-3)
    assert rec_24["ram_offload_gib"] == pytest.approx(38.15, abs=1e-3)
    assert rec_24["total_footprint_gib"] == pytest.approx(57.63, abs=1e-3)
    assert rec_24["offload_note"] == "PLE in System RAM"
    assert "--gpu-vram-gib 19.48" in rec_24["repro_cmd"]
    assert "--ram-offload-gib 38.15" in rec_24["repro_cmd"]

    # Auto-computed canonical decoder-only effective_bpw when omitted
    assert rec_16["vram_split_recorded"] is True
    assert rec_16["effective_bpw"] == pytest.approx(13.96 * 8.0 * (1024**3) / 35_038_065_792, abs=1e-3)
    assert bl.validate_leaderboard_invariants({"arms": [rec_24, rec_16]}) == []

    # 2. Fail-closed rejections in validate_submission_dict
    bad_sum = reseal({**sub_24, "gpu_vram_gib": 19.00, "ram_offload_gib": 38.15})
    assert any("within 0.1 GiB" in e for e in vs.validate_submission_dict(bad_sum))

    half_only = reseal({**base, "gpu_vram_gib": 19.48})
    assert any("both be provided together" in e for e in vs.validate_submission_dict(half_only))

    neg_ram = reseal({**base, "gpu_vram_gib": 58.63, "ram_offload_gib": -1.0})
    assert any("ram_offload_gib" in e for e in vs.validate_submission_dict(neg_ram))

    zero_vram = reseal({**base, "gpu_vram_gib": 0.0, "ram_offload_gib": 57.63})
    assert any("gpu_vram_gib" in e for e in vs.validate_submission_dict(zero_vram))

    inf_vram = dict(base, gpu_vram_gib=float("inf"), ram_offload_gib=38.15)
    assert any("gpu_vram_gib" in e for e in vs.validate_submission_dict(inf_vram))

    orphan_note = reseal({**base, "offload_note": "PLE in System RAM"})
    assert any("offload_note requires" in e for e in vs.validate_submission_dict(orphan_note))

    # 3. Fail-closed validate_leaderboard_invariants STILL blocks unsplit 57.63 GiB Qwen4 & out-of-bounds RAM
    unsplit_p = tmp_path / "unsplit.json"
    unsplit_p.write_text(json.dumps(reseal(base)), encoding="utf-8")
    rec_unsplit = bl.load_community_submission(unsplit_p, public=True)
    assert rec_unsplit is not None
    unsplit_errs = bl.validate_leaderboard_invariants({"arms": [rec_unsplit]})
    assert any("appears to bundle host table" in e for e in unsplit_errs)

    oob_ram = reseal({**base, "disk_size_gib": 119.48, "gpu_vram_gib": 19.48, "ram_offload_gib": 100.0})
    oob_p = tmp_path / "oob.json"
    oob_p.write_text(json.dumps(oob_ram), encoding="utf-8")
    rec_oob = bl.load_community_submission(oob_p, public=True)
    assert rec_oob is not None
    assert any("outside canonical bounds" in e for e in bl.validate_leaderboard_invariants({"arms": [rec_oob]}))

    # 4. CLI flags (--gpu-vram-gib, --ram-offload-gib, --offload-note) round-trip
    (tmp_path / "pack").mkdir()
    pack_dir = _api_pack(tmp_path / "pack")
    m = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    fake_by_dom = {
        d: {"mean_kl": 0.04, "rows": 7, "scored_tokens": 100, "is_canary": d in vs.CANARY_DOMAINS}
        for d in vs.DOMAINS
    }
    monkeypatch.setattr(
        ce,
        "score_openai_compatible_server",
        lambda **kw: (fake_by_dom, 0.91, {
            **m,
            "tokenizer_hash": m["tokenizer_hash"],
            "kl_mode": "topk_api_k20",
        }),
    )
    out_json = tmp_path / "cli_out.json"
    rc_code = ce.main([
        "--model", m["teacher_repo"],
        "--quant", "Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB",
        "--quant-format", "exl3",
        "--format", "openai-api",
        "--api-base", "http://127.0.0.1:8080/v1",
        "--teacher-pack", str(pack_dir),
        "--file", "exl3-24gb",
        "--commit-sha", "a" * 40,
        "--disk-size-gib", "57.63",
        "--gpu-vram-gib", "19.48",
        "--ram-offload-gib", "38.15",
        "--offload-note", "PLE in System RAM",
        "--out", str(out_json),
    ])
    assert rc_code == 0
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["gpu_vram_gib"] == pytest.approx(19.48)
    assert written["ram_offload_gib"] == pytest.approx(38.15)
    assert written["offload_note"] == "PLE in System RAM"
    assert vs.validate_submission_dict(written) == []
    rec_cli = bl.load_community_submission(out_json, public=True)
    assert rec_cli is not None and rec_cli["vram_split_recorded"] is True
    assert bl.validate_leaderboard_invariants({"arms": [rec_cli]}) == []

