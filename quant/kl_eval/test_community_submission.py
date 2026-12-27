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
                "--commit-sha", "a" * 40,
                "--disk-size-gib", "33.75",
                "--gpu-vram-gib", "22.98",
                "--ram-offload-gib", "10.77",
                "--offload-note", "PLE in System RAM",
                "--effective-bpw", "5.63",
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

    # Uncensored / modified-base variant fails clean-base check even on valid format
    uncens = json.loads(sub_out.read_text(encoding="utf-8"))
    uncens["display_label"] = "Qwen4-35B-A3B uncensored Q4_K_XL"
    uncens["run_digest_sha256"] = vs.compute_run_digest(uncens)
    u_errs = vs.validate_submission_dict(uncens, where="uncens.json")
    assert any("abliterated" in e.lower() or "uncensored" in e.lower() for e in u_errs)

    # Verified third-party FITQ repo containing a private/scrub-banned token is STILL rejected
    fitq_priv = dict(fitq_ok)
    fitq_priv["display_label"] = "aktor-lab FITQ private_vault"
    fitq_priv["run_digest_sha256"] = vs.compute_run_digest(fitq_priv)
    p_errs = vs.validate_submission_dict(fitq_priv, where="fitq_priv.json")
    assert any("public scrub violation" in e.lower() for e in p_errs)

    fitq_code = dict(fitq_ok)
    fitq_code["display_label"] = "aktor-lab FITQ c001"
    fitq_code["run_digest_sha256"] = vs.compute_run_digest(fitq_code)
    c_errs = vs.validate_submission_dict(fitq_code, where="fitq_code.json")
    assert any("public scrub violation" in e.lower() for e in c_errs)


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
    def score(block, tokenizer=None):
        return ce._echo_probs(block, [0, 1, 2], np.array([1, 0]), np.array([[10], [11]]), tokenizer=tokenizer)
    lp, known, q_extra, hits = score(echo)
    assert hits == 1 and bool(known[0, 0]) is True and np.exp(lp[0, 0]) == pytest.approx(.49) and q_extra[0] == pytest.approx(0.0)
    # Missing teacher token ID must NOT crash: marked unknown and student mass goes to q_extra.
    lp_miss, known_miss, q_extra_miss, hits_miss = score(dict(echo, top_logprobs=[None, {"11": math.log(.51)}, None]))
    assert bool(known_miss[0, 0]) is False and np.isneginf(lp_miss[0, 0]) and q_extra_miss[0] == pytest.approx(.51) and hits_miss == 0
    for bad in ([0, 0, 1, 2], [1, 0, 2], [0, 1]):
        with pytest.raises(ValueError):
            score(dict(echo, token_ids=bad))
    for bad in ({"decoded": math.log(.49)}, None, {}, {"10": 0.1}, {"10": math.log(.6), "11": math.log(.5)}):
        with pytest.raises(ValueError):
            score(dict(echo, top_logprobs=[None, bad, None]))
    with pytest.raises(ValueError):
        score(dict(echo, top_logprobs=[None] + echo["top_logprobs"]))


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
        commit_sha="a"*40, quant_file="q.gguf", file_sha256="e"*64, disk_size_gib=33.75,
        effective_bpw=5.63, routed_bpw=4., corpus_version=vs.CORPUS_VERSION, corpus_sha256="d"*64,
        kl_mode="topk_api_k4", runner="openai_compatible_api", hardware="cpu", submitter="tester",
        by_domain={d:dict(rows=7, scored_tokens=70, mean_kl=.2) for d in vs.DOMAINS}, top1_match_rate=.9,
        gpu_vram_gib=22.98, ram_offload_gib=10.77, offload_note="PLE in System RAM")


def reseal(data):
    data["run_digest_sha256"] = vs.compute_run_digest(data)
    return data


def test_htr_community_format():
    payload = reseal(dict(valid_submission(), format="htr", slug="qwen4-htr",
                          hf_repo="example/Qwen4-HTR", quant_file="manifest.json"))
    assert vs.validate_submission_dict(payload) == []


def test_stq_community_format():
    payload = reseal(dict(valid_submission(), format="stq", slug="qwen4-stq-3.000bpw",
                          hf_repo="example/Qwen4-STQ", quant_file="Qwen4-STQ-3.000bpw-16GB.bin"))
    assert vs.validate_submission_dict(payload) == []


def test_mtp_exclusion_is_limited_by_the_teacher():
    assert vs.TEACHER_MTP_PARAMS.keys() == vs.TEACHERS.keys()
    # A full BF16 qwen4 MTP layer (1.599 GiB) is fine; more means other weights were left out.
    for size, ok in ((0.0, True), (0.514, True), (1.5993, True), (1.7, False), (7.54, False)):
        errs = vs.validate_submission_dict(reseal(dict(
            valid_submission(), mtp_excluded_gib=size, disk_size_gib=33.75 + size)))
        assert (errs == []) is ok, (size, errs)
        assert ok or any("exceeds the qwen4 limit" in e for e in errs)
    for bad in ("1.0", True, -1, float("nan"), 33.0, 10**350):
        assert "outside [0.0, 32.0]" in vs.mtp_excluded_error("qwen4", bad), bad
    assert "exceeds the qwen4 limit" in vs.mtp_excluded_error("qwen4", 17.0)
    assert any("mtp_excluded_gib outside" in e for e in vs.validate_submission_dict(
        reseal(dict(valid_submission(), mtp_excluded_gib=10**350))))
    # FP4-packed teachers: the full BF16 size counts two weights per expert byte.
    assert vs.mtp_excluded_error("mistral5-nano", 6.1473) == vs.mtp_excluded_error("ds41", 15.3578) == ""
    assert vs.mtp_excluded_error("mistral5-nano", 6.3)
    # GLM-5.4 BF16 MTP layer (9.95B params = 18.539 GiB; +1% ceiling = 18.724 GiB).
    assert vs.mtp_excluded_error("glm54", 18.539) == vs.mtp_excluded_error("glm54", 18.724) == ""
    assert "exceeds the glm54 limit" in vs.mtp_excluded_error("glm54", 18.8)
    # No MTP in the teacher, or no known teacher: no credit.
    for fam in ("gemma4-31b", "qwen3.8"):
        assert vs.mtp_excluded_error(fam, 0.0) == vs.mtp_excluded_error(fam, None) == ""
        assert vs.mtp_excluded_error(fam, 0.1)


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

        # Legitimate divergent FP32 student (large teacher tail 0.10 against FP32-saturated top-K)
        # yields a large, finite lower bound rather than falsely aborting; true support collapse
        # (s=-inf on positive teacher mass) still raises fail-closed.
        (tmp_path / "div").mkdir()
        div_root = _api_pack(tmp_path / "div")
        div_by_dom, div_top1, _ = ce.score_openai_compatible_server(
            teacher_pack_dir=div_root,
            api_base=f"http://127.0.0.1:{port}/v1",
            model_name="student-divergent",
        )
        assert div_top1 == pytest.approx(1.0)
        assert all(math.isfinite(d["mean_kl"]) and d["mean_kl"] > 5.0 for d in div_by_dom.values())
    finally:
        srv.shutdown()
        srv.server_close()


def test_validate_check_hf_requires_commit_sha_and_provider_inference(monkeypatch) -> None:
    monkeypatch.setattr(vs, "check_hf_repo_live", lambda repo, timeout=10.0: (True, "HTTP 200"))
    good = valid_submission()
    assert vs.validate_submission_dict(good, check_hf=True) == []
    no_sha = reseal(dict(good, commit_sha=""))
    errs_local = vs.validate_submission_dict(no_sha, check_hf=False)
    assert any("commit_sha" in e for e in errs_local)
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

    half_only = reseal({k: v for k, v in base.items() if k not in ("ram_offload_gib", "offload_note")} | {"gpu_vram_gib": 19.48})
    assert any("requires both" in e or "both be provided together" in e for e in vs.validate_submission_dict(half_only))

    neg_ram = reseal({**base, "gpu_vram_gib": 58.63, "ram_offload_gib": -1.0})
    assert any("ram_offload_gib" in e for e in vs.validate_submission_dict(neg_ram))

    zero_vram = reseal({**base, "gpu_vram_gib": 0.0, "ram_offload_gib": 57.63})
    assert any("gpu_vram_gib" in e for e in vs.validate_submission_dict(zero_vram))

    inf_vram = dict(base, gpu_vram_gib=float("inf"), ram_offload_gib=38.15)
    assert any("gpu_vram_gib" in e for e in vs.validate_submission_dict(inf_vram))

    # Non-offloaded family (qwen38) rejects orphan offload_note without split
    q38_repo, q38_rev, q38_dt = vs.TEACHERS["qwen38"]
    q38_base = {
        k: v for k, v in base.items() if k not in ("gpu_vram_gib", "ram_offload_gib", "offload_note")
    } | {
        "model_family": "qwen38",
        "teacher_repo": q38_repo,
        "teacher_revision": q38_rev,
        "teacher_dtype": q38_dt,
        "disk_size_gib": 16.4,
    }
    orphan_note = reseal({**q38_base, "offload_note": "PLE in System RAM"})
    assert any("offload_note requires" in e for e in vs.validate_submission_dict(orphan_note))

    # 3. Fail-closed validate_submission_dict AND validate_leaderboard_invariants block unsplit & out-of-bounds Qwen4
    unsplit_raw = {k: v for k, v in base.items() if k not in ("gpu_vram_gib", "ram_offload_gib", "offload_note")}
    assert any("offloaded family" in e for e in vs.validate_submission_dict(reseal(unsplit_raw)))
    unsplit_errs = bl.validate_leaderboard_invariants({
        "arms": [{
            "arm": "qwen4-unsplit-comm",
            "family_key": "qwen4",
            "trust_tier": "community",
            "gpu_vram_gib": 57.63,
            "ram_offload_gib": 0.0,
            "total_footprint_gib": 57.63,
            "effective_bpw": 14.13,
            "vram_split_recorded": False,
        }]
    })
    assert any("appears to bundle host table" in e or "vram_split_recorded=True" in e for e in unsplit_errs)

    oob_ram = reseal({**base, "disk_size_gib": 119.48, "gpu_vram_gib": 19.48, "ram_offload_gib": 100.0})
    assert any("must be within" in e for e in vs.validate_submission_dict(oob_ram))
    assert any(
        "outside canonical bounds" in e
        for e in bl.validate_leaderboard_invariants({
            "arms": [{
                "arm": "qwen4-oob-comm",
                "family_key": "qwen4",
                "trust_tier": "community",
                "gpu_vram_gib": 19.48,
                "ram_offload_gib": 100.0,
                "total_footprint_gib": 119.48,
                "effective_bpw": 4.776,
                "vram_split_recorded": True,
            }]
        })
    )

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
            "tail_bound_method": ce.TAIL_BOUND_METHOD,
            "topk_coverage_rate": 0.95,
            "topk_mass_coverage": 0.985,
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


def test_p0_6_partial_overlap_two_bin_lower_bound_and_decoded_string_keys(tmp_path: Path) -> None:
    """P0-6: Partial top-K overlap, catastrophic collapse detection, Monte-Carlo lower-bound proof, and decoded-string keys."""
    # 1. Exact Monte-Carlo proof over 250 random full-vocab distributions:
    #    0 <= _compute_intersection_tail_kl_lower_bound <= exact_kl + 1e-12
    rng = np.random.default_rng(20261220)
    V, K = 64, 20
    t_logits = rng.normal(0.0, 2.2, size=(250, V))
    s_logits = t_logits + rng.normal(0.0, 1.8, size=(250, V))
    # Add 25 severe shifted rows where student diverges strongly from teacher
    s_logits[:25] = rng.normal(0.0, 3.0, size=(25, V))
    t_lp_full = t_logits - np.log(np.exp(t_logits - t_logits.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - t_logits.max(axis=1, keepdims=True)
    s_lp_full = s_logits - np.log(np.exp(s_logits - s_logits.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s_logits.max(axis=1, keepdims=True)
    t_p_full = np.exp(t_lp_full)
    s_p_full = np.exp(s_lp_full)
    exact_kl = np.sum(t_p_full * (t_lp_full - s_lp_full), axis=1)

    t_topk_idx = np.argsort(-t_lp_full, axis=1)[:, :K]
    s_topk_idx = np.argsort(-s_lp_full, axis=1)[:, :K]
    t_topk_lp = np.take_along_axis(t_lp_full, t_topk_idx, axis=1)
    t_tail = np.maximum(0.0, 1.0 - np.exp(t_topk_lp).sum(axis=1))

    s_topk_lp = np.full((250, K), -np.inf, dtype=np.float64)
    known = np.zeros((250, K), dtype=bool)
    q_extra = np.zeros((250,), dtype=np.float64)
    for i in range(250):
        s_set = set(s_topk_idx[i].tolist())
        t_set = set(t_topk_idx[i].tolist())
        for j, tid in enumerate(t_topk_idx[i].tolist()):
            if tid in s_set:
                known[i, j] = True
                s_topk_lp[i, j] = s_lp_full[i, tid]
        q_extra[i] = sum(float(s_p_full[i, tid]) for tid in s_set if tid not in t_set)

    lb = ce._compute_intersection_tail_kl_lower_bound(t_topk_lp, s_topk_lp, t_tail, known, q_extra)
    assert np.all(np.isfinite(lb))
    assert np.all(lb >= 0.0)
    assert np.all(lb <= exact_kl + 1e-12)
    # Confirm partial overlap actually occurred and 2-bin bound strictly beats 1-bin when student puts mass outside T
    assert not np.all(known)
    one_bin_same_prec = ce._compute_intersection_tail_kl_lower_bound(
        t_topk_lp, s_topk_lp, t_tail, known, np.zeros_like(q_extra)
    )
    assert np.all(lb + 1e-15 >= one_bin_same_prec)
    assert float(np.max(lb - one_bin_same_prec)) > 0.1
    one_bin = tp.compute_topk_kl_with_tail(t_topk_lp, s_topk_lp, t_tail, known_mask=known)
    assert float(np.max(lb - one_bin)) > 0.1

    # FP32-quantized Monte-Carlo check: 0 <= lb_fp32 <= exact_kl with ZERO overshoot across all 250 rows
    s_topk_lp_fp32 = np.where(known, s_topk_lp.astype(np.float32).astype(np.float64), -np.inf)
    q_extra_fp32 = np.zeros_like(q_extra)
    for i in range(250):
        s_set = set(s_topk_idx[i].tolist())
        t_set = set(t_topk_idx[i].tolist())
        q_extra_fp32[i] = sum(
            math.exp(float(np.float32(s_lp_full[i, tid]))) for tid in s_set if tid not in t_set
        )
    lb_fp32 = ce._compute_intersection_tail_kl_lower_bound(t_topk_lp, s_topk_lp_fp32, t_tail, known, q_extra_fp32)
    assert np.all(np.isfinite(lb_fp32)) and np.all(lb_fp32 >= 0.0) and np.all(lb_fp32 <= exact_kl)

    # 2. Catastrophic zero-overlap collapse: I = empty, p_tail = 0.05, q_extra = 0.99 -> huge positive KL (~4.18 nats)
    cat_t_lp = np.log([[0.50, 0.25, 0.15, 0.05]])
    cat_s_lp = np.full((1, 4), -np.inf)
    cat_known = np.zeros((1, 4), dtype=bool)
    cat_kl = ce._compute_intersection_tail_kl_lower_bound(cat_t_lp, cat_s_lp, np.array([0.05]), cat_known, np.array([0.99]))
    assert float(cat_kl[0]) > 4.0 and float(cat_kl[0]) == pytest.approx(
        0.05 * math.log(0.05 / 0.99) + 0.95 * math.log(0.95 / 0.01), rel=1e-4
    )

    # 3. Decoded-string keys via tokenizer: digit string "1" must map via tokenizer (NOT token ID 1!),
    #    vLLM "token_id:<N>" supported, ambiguous strings stay conservative, extra BOS rejected.
    tok_map = {0: "alpha", 1: "beta", 2: "gamma", 10: "ten", 11: "eleven", 99: "1", 100: "dup", 101: "dup"}
    str_block = {
        "tokens": ["alpha", "beta", "gamma"],
        "top_logprobs": [
            None,
            {"ten": math.log(0.40), "1": math.log(0.35), "dup": math.log(0.15), "token_id:11": math.log(0.05)},
            None,
        ],
    }
    # Missing tokenizer raises ValueError
    with pytest.raises(ValueError, match="tokenizer"):
        ce._echo_probs(str_block, [0, 1, 2], np.array([1, 0]), np.array([[1, 10, 11, 100], [1, 10, 11, 100]]), tokenizer=None)

    s_lp_str, known_str, qe_str, hits_str = ce._echo_probs(
        str_block, [0, 1, 2], np.array([1, 0]), np.array([[1, 10, 11, 100], [1, 10, 11, 100]]), tokenizer=tok_map
    )
    # "1" mapped to token 99 (NOT teacher ID 1!), "ten"->10, "token_id:11"->11, "dup"->ambiguous(None, NOT in q_extra!)
    assert known_str[0].tolist() == [False, True, True, False]
    assert np.exp(s_lp_str[0, 1]) == pytest.approx(0.40)
    assert np.exp(s_lp_str[0, 2]) == pytest.approx(0.05)
    assert qe_str[0] == pytest.approx(0.35)  # only token 99 ("1"), NOT ambiguous "dup"
    assert hits_str == 0  # student argmax is "ten" (10), teacher top-1 is 1

    # Added BOS in decoded-string mode rejected
    bos_block = {
        "tokens": ["<bos>", "alpha", "beta", "gamma"],
        "top_logprobs": [None, None, {"ten": math.log(0.5)}, None],
    }
    with pytest.raises(ValueError):
        ce._echo_probs(bos_block, [0, 1, 2], np.array([1, 0]), np.array([[10], [11]]), tokenizer=tok_map)

    # 4. End-to-end mock OpenAI server with K=20 teacher pack returning only 14/20 overlapping teacher IDs
    #    + 6 off-support student IDs -> CLI succeeds, records coverage + tail_bound_method, passes validator!
    pack_dir = tmp_path / "k20_pack"
    pack_dir.mkdir()
    rows = [
        {"row_id": f"{i}:{d}", "tier": "public", "domain": d, "slice": "fast_core", "scored_tokens": 2}
        for d in vs.DOMAINS for i in range(7)
    ]
    n = len(rows)
    (pack_dir / "public_rows.json").write_text(json.dumps(rows))
    np.save(pack_dir / "public_tokens.npy", np.arange(n * 3, dtype=np.int32).reshape(n, 3))
    np.save(pack_dir / "public_mask.npy", np.ones((n, 2), dtype=bool))
    t_ids_20 = np.tile(np.arange(100, 120, dtype=np.int32), (n, 2, 1))
    probs_20 = np.array([0.40, 0.20, 0.10, 0.06, 0.04, 0.03, 0.02, 0.015, 0.012, 0.010,
                         0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.003, 0.002, 0.0015, 0.001], dtype=np.float64)
    np.save(pack_dir / "teacher_topk_ids.npy", t_ids_20)
    np.save(pack_dir / "teacher_topk_logprobs.npy", np.tile(np.log(probs_20), (n, 2, 1)))
    np.save(pack_dir / "teacher_tail_mass.npy", np.full((n, 2), 1.0 - float(probs_20.sum()), dtype=np.float64))
    repo, rev, dtype = vs.TEACHERS["mistral5-nano"]
    m20 = dict(
        teacher_repo=repo, teacher_revision=rev, teacher_dtype=dtype, tokenizer_hash="a" * 64,
        private_vault_excluded=True, tier="public_only", split="fast_core", public_rows=n,
        scored_tokens=2 * n, kl_mode="topk_lumped_lower_bound", topk_k=20,
    )
    _seal(pack_dir, m20)

    # Server returns 14 teacher IDs (100..113) using vLLM "token_id:<N>" format + 6 extra non-teacher IDs (500..505)
    s_map_partial = {f"token_id:{100 + j}": math.log(probs_20[j] * 0.92) for j in range(14)}
    for j in range(6):
        s_map_partial[f"token_id:{500 + j}"] = math.log(0.012)

    class MockPartialHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = {"choices": [{"logprobs": {
                "token_ids": req["prompt"],
                "top_logprobs": [None] + [s_map_partial] * (len(req["prompt"]) - 1),
            }}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), MockPartialHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out_sub = tmp_path / "submissions" / "mistral5-nano" / "community" / "partial-k20.json"
        rc_code = ce.main([
            "--model", repo,
            "--quant", "community/NemoChonk-Nano-95B-GGUF",
            "--quant-format", "gguf",
            "--format", "openai-api",
            "--api-base", f"http://127.0.0.1:{port}/v1",
            "--teacher-pack", str(pack_dir),
            "--disk-size-gib", "50.0",
            "--commit-sha", "b" * 40,
            "--out", str(out_sub),
        ])
        assert rc_code == 0
        sub_obj = json.loads(out_sub.read_text(encoding="utf-8"))
        assert sub_obj["model_family"] == "mistral5-nano"
        assert sub_obj["kl_mode"] == "topk_api_k20"
        assert sub_obj["tail_bound_method"] == ce.TAIL_BOUND_METHOD
        assert sub_obj["topk_coverage_rate"] == pytest.approx(14.0 / 20.0, abs=1e-5)
        assert sub_obj["topk_mass_coverage"] == pytest.approx(float(probs_20[:14].sum() / probs_20.sum()), abs=1e-5)
        assert sub_obj["macro_all_kl"] > 0.0
        assert vs.validate_submission_dict(sub_obj, where=str(out_sub)) == []
        # B4: verify coverage & tail_bound_method survive into leaderboard record
        lb_rec = bl.load_community_submission(out_sub, public=True)
        assert lb_rec is not None
        assert lb_rec["tail_bound_method"] == ce.TAIL_BOUND_METHOD
        assert lb_rec["topk_coverage_rate"] == pytest.approx(14.0 / 20.0, abs=1e-5)
        assert lb_rec["topk_mass_coverage"] == pytest.approx(float(probs_20[:14].sum() / probs_20.sum()), abs=1e-5)
    finally:
        srv.shutdown()
        srv.server_close()


def test_b3_all_published_quickstarts_pass_end_to_end_and_fail_fast(tmp_path: Path) -> None:
    """B3 regression: every published OpenAI-API Quickstart (README, CONTRIBUTING, site HTML + modal) runs & validates."""
    import html as html_mod
    import re
    import shlex

    repo_root = Path(__file__).resolve().parents[2]
    readme_txt = (repo_root / "README.md").read_text(encoding="utf-8")
    contrib_txt = (repo_root / "CONTRIBUTING.md").read_text(encoding="utf-8")

    # Render fresh site HTML from build_leaderboard template to verify generated index.html inline + modal + data-copy
    res = tmp_path / "empty_res"
    res.mkdir()
    site_out = tmp_path / "site_b3"
    bl.build_leaderboard(res, site_out, public=True, skip_cards=True, assets_src=tmp_path / "none", allow_empty=True)
    index_html = (site_out / "index.html").read_text(encoding="utf-8")

    def _extract_md_cmd(md: str) -> list[str]:
        m = re.search(
            r"(?:quantmark|python3 -m quant\.kl_eval)\s+eval\s+\\(?:(?!--from-summary).)*?--format\s+openai-api.*?--out\s+\S+",
            md,
            re.S,
        )
        assert m is not None, "Could not locate openai-api eval quickstart in markdown"
        joined = re.sub(r"\\\s*\n\s*", " ", m.group(0))
        toks = shlex.split(joined)
        if toks[:3] == ["python3", "-m", "quant.kl_eval"]:
            assert toks[3] == "eval"
            return toks[4:]
        assert toks[:2] == ["quantmark", "eval"]
        return toks[2:]

    # Collect all 6 published command variants: README, CONTRIBUTING, inline visible, inline copy, modal visible, modal copy
    cmds: dict[str, list[str]] = {
        "README.md": _extract_md_cmd(readme_txt),
        "CONTRIBUTING.md": _extract_md_cmd(contrib_txt),
    }

    # data-copy attributes containing "quantmark eval"
    copy_attrs = re.findall(r'data-copy="([^"]*quantmark eval[^"]*)"', index_html)
    assert len(copy_attrs) == 2, f"Expected 2 data-copy quickstarts (inline + modal), got {len(copy_attrs)}"
    for idx, attr in enumerate(copy_attrs):
        lines = [ln.strip() for ln in html_mod.unescape(attr).splitlines() if ln.strip().startswith("quantmark eval")]
        assert len(lines) == 1
        cmds[f"index_copy_{idx}"] = shlex.split(lines[0])[2:]

    # Visible code blocks containing "quantmark eval"
    code_boxes = re.findall(r'<div class="code-box">(.*?)</div>', index_html, re.S)
    vis_idx = 0
    for box in code_boxes:
        box_no_btn = re.sub(r"<button[^>]*>.*?</button>", "", box, flags=re.S)
        plain = html_mod.unescape(re.sub(r"<[^>]+>", "", box_no_btn))
        m = re.search(r"quantmark eval\b.*?--out\s+\S+", plain, re.S)
        if m:
            joined = re.sub(r"\\\s*\n\s*", " ", m.group(0))
            cmds[f"index_visible_{vis_idx}"] = shlex.split(joined)[2:]
            vis_idx += 1
    assert vis_idx == 2, f"Expected 2 visible quickstarts in index.html (inline + modal), got {vis_idx}"

    # Mock OpenAI server + synthetic qwen4 public teacher pack
    pack_root = tmp_path / "public_teacher_packs"
    pack_root.mkdir(parents=True)
    pack_dir = _api_pack(pack_root)

    class MockQuickstartHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            probs = {"10": math.log(0.42), "11": math.log(0.28), "12": math.log(0.16), "13": math.log(0.06)}
            resp = {"choices": [{"logprobs": {
                "token_ids": req["prompt"],
                "top_logprobs": [None] + [probs] * (len(req["prompt"]) - 1),
            }}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), MockQuickstartHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for name, argv in cmds.items():
            # Redirect only --api-base, --teacher-pack, and --out to local test paths; keep ALL other flags verbatim!
            rewritten = list(argv)
            for flag, new_val in (
                ("--api-base", f"http://127.0.0.1:{port}/v1"),
                ("--teacher-pack", str(pack_dir)),
                ("--out", str(tmp_path / f"out_{name.replace('.', '_')}.json")),
            ):
                i = rewritten.index(flag)
                rewritten[i + 1] = new_val
            rc_code = ce.main(rewritten)
            assert rc_code == 0, f"Quickstart {name} failed with rc={rc_code}"
            written = json.loads((tmp_path / f"out_{name.replace('.', '_')}.json").read_text(encoding="utf-8"))
            assert vs.validate_submission_dict(written, where=name) == []
            assert written["effective_bpw"] == pytest.approx(5.63)
            assert written["gpu_vram_gib"] == pytest.approx(22.97)
            assert written["ram_offload_gib"] == pytest.approx(10.77)

        # Fail-fast check: missing --commit-sha or missing --gpu-vram-gib/--ram-offload-gib on qwen4 MUST
        # fail via SystemExit BEFORE any HTTP call to an unreachable port!
        with pytest.raises(SystemExit):
            ce.main([
                "--model", "Qwen/Qwen4-35B-A3B",
                "--quant", "unsloth/Qwen4-35B-A3B-GGUF",
                "--quant-format", "gguf",
                "--format", "openai-api",
                "--api-base", "http://127.0.0.1:1/v1",
                "--disk-size-gib", "33.75",
                "--teacher-pack", str(pack_dir),
                "--out", str(tmp_path / "never1.json"),
            ])
        with pytest.raises(SystemExit):
            ce.main([
                "--model", "Qwen/Qwen4-35B-A3B",
                "--quant", "unsloth/Qwen4-35B-A3B-GGUF",
                "--quant-format", "gguf",
                "--format", "openai-api",
                "--api-base", "http://127.0.0.1:1/v1",
                "--commit-sha", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
                "--disk-size-gib", "33.75",
                "--teacher-pack", str(pack_dir),
                "--out", str(tmp_path / "never2.json"),
            ])
    finally:
        srv.shutdown()
        srv.server_close()


def test_b4_decoded_key_ambiguity_all_unmapped_and_coverage_gates() -> None:
    """B4 regression: Astra's exact decoded-digit + token_ids counterexample, ambiguous digit keys, all-unmapped, and coverage validation."""
    # 1. Exact counterexample: tokenizer 20->"1", 21->"2", P=Q=(0.6 on 20, 0.3 on 21, 0.1 tail)
    tok = {0: "bos", 20: "1", 21: "2"}
    seq = [0, 20]
    mask = np.array([1], dtype=bool)
    t_ids = np.array([[20, 21]], dtype=np.int32)
    t_lp = np.log([[0.6, 0.3]])
    t_tail = np.array([0.1], dtype=np.float64)

    # Decoded tokens WITHOUT token_ids -> LB=0, hit=1
    blk_str_only = {
        "tokens": ["bos", "1"],
        "top_logprobs": [None, {"1": math.log(0.6), "2": math.log(0.3)}],
    }
    s1, k1, qe1, h1 = ce._echo_probs(blk_str_only, seq, mask, t_ids, tokenizer=tok)
    lb1 = ce._compute_intersection_tail_kl_lower_bound(t_lp, s1, t_tail, k1, qe1)
    assert h1 == 1 and k1.all() and float(qe1[0]) == 0.0 and float(lb1[0]) == pytest.approx(0.0, abs=1e-12)

    # Decoded tokens WITH matching token_ids -> MUST ALSO bind decoded_string (LB=0, hit=1, NOT 1.7577!)
    blk_both = {
        "token_ids": seq,
        "tokens": ["bos", "1"],
        "top_logprobs": [None, {"1": math.log(0.6), "2": math.log(0.3)}],
    }
    s2, k2, qe2, h2 = ce._echo_probs(blk_both, seq, mask, t_ids, tokenizer=tok)
    lb2 = ce._compute_intersection_tail_kl_lower_bound(t_lp, s2, t_tail, k2, qe2)
    assert h2 == 1 and k2.all() and float(qe2[0]) == 0.0 and float(lb2[0]) == pytest.approx(0.0, abs=1e-12)

    # 2. Ambiguous digit-only keys WITH token_ids + tokenizer (no `tokens` field) -> MUST fail closed under auto!
    blk_ambig = {
        "token_ids": seq,
        "top_logprobs": [None, {"1": math.log(0.6), "2": math.log(0.3)}],
    }
    with pytest.raises(ValueError, match="Ambiguous digit-only logprob key"):
        ce._echo_probs(blk_ambig, seq, mask, t_ids, tokenizer=tok, key_encoding="auto")
    # Explicit key_encoding="decoded_string" resolves cleanly to LB=0, hit=1
    s3, k3, qe3, h3 = ce._echo_probs(blk_ambig, seq, mask, t_ids, tokenizer=tok, key_encoding="decoded_string")
    assert h3 == 1 and k3.all() and float(qe3[0]) == 0.0

    # 3. All-unmapped keys MUST fail closed instead of returning KL=0
    blk_unmapped = {
        "tokens": ["bos", "1"],
        "top_logprobs": [None, {"<unmapped_a>": math.log(0.6), "<unmapped_b>": math.log(0.3)}],
    }
    with pytest.raises(ValueError, match="All top_logprobs keys unmapped"):
        ce._echo_probs(blk_unmapped, seq, mask, t_ids, tokenizer=tok)

    # 4. Validator requires positive topk_coverage_rate & topk_mass_coverage when tail_bound_method is set
    good = valid_submission()
    sub_cov_ok = reseal({
        **good,
        "tail_bound_method": ce.TAIL_BOUND_METHOD,
        "topk_coverage_rate": 0.75,
        "topk_mass_coverage": 0.92,
    })
    assert vs.validate_submission_dict(sub_cov_ok) == []

    sub_cov_missing = reseal({**good, "tail_bound_method": ce.TAIL_BOUND_METHOD})
    errs_miss = vs.validate_submission_dict(sub_cov_missing)
    assert any("topk_coverage_rate" in e for e in errs_miss) and any("topk_mass_coverage" in e for e in errs_miss)

    sub_cov_zero = reseal({**good, "tail_bound_method": ce.TAIL_BOUND_METHOD, "topk_coverage_rate": 0.0, "topk_mass_coverage": 0.0})
    errs_zero = vs.validate_submission_dict(sub_cov_zero)
    assert any("strictly positive" in e for e in errs_zero)


def test_m1_fp32_logprob_sum_overshoot_conservative_and_true_divergence_rejected() -> None:
    """M1 regression: FP32-rounded self-student sum=1.00000003 succeeds with near-zero finite KL; true divergence still fails."""
    # Exact teacher distribution with small tail p_rem = 1e-8
    p_known = np.array([[0.99999995, 2e-8, 1e-8, 1e-8]], dtype=np.float64)
    p_tail = np.array([1.0 - float(p_known.sum())], dtype=np.float64)
    assert 0.0 < float(p_tail[0]) < 1e-7
    t_lp = np.log(p_known)

    # Simulate FP32 rounding overshoot where sum(exp(s)) = 1.00000003 (> 1 + 1e-8, <= 1 + 1e-5)
    s_lp = np.array([[math.log(0.99999999), math.log(2e-8), math.log(1e-8), math.log(1e-8)]], dtype=np.float64)
    assert sum(math.exp(v) for v in s_lp[0]) > 1.0 + 1e-8
    known = np.ones((1, 4), dtype=bool)
    qe = np.zeros((1,), dtype=np.float64)

    # _echo_probs accepts FP32 overshoot <= 1 + 1e-5
    blk = {
        "token_ids": [0, 10],
        "top_logprobs": [None, {"10": float(s_lp[0, 0]), "11": float(s_lp[0, 1]), "12": float(s_lp[0, 2]), "13": float(s_lp[0, 3])}],
    }
    s_out, k_out, qe_out, hits_out = ce._echo_probs(blk, [0, 10], np.array([1], dtype=bool), np.array([[10, 11, 12, 13]]))
    assert hits_out == 1 and k_out.all()
    kl = ce._compute_intersection_tail_kl_lower_bound(t_lp, s_out, p_tail, k_out, qe_out)
    assert np.all(np.isfinite(kl)) and float(kl[0]) < 1e-7

    # Legitimate divergent FP32 student (teacher tail = 0.10 while FP32 student top-K sums slightly > 1.0)
    # must NOT falsely abort: returns a large, finite lower bound independent of teacher tail mass.
    t_lp_div = np.log([[0.50, 0.20, 0.15, 0.05]])
    kl_div = ce._compute_intersection_tail_kl_lower_bound(t_lp_div, s_lp, np.array([0.10]), known, qe)
    assert np.all(np.isfinite(kl_div)) and float(kl_div[0]) > 5.0

    # Astra M4 exact counterexample: P=(0.51, 0.48, 0.01 tail), Q=(0.51, 0.489999999, 1e-9 tail),
    # FP32-rounded student top-2 sums to 1.0000000048347228 > 1.0 while true KL is finite (~0.15128 nats).
    p_astra = np.array([[0.51, 0.48]], dtype=np.float64)
    p_astra_tail = np.array([0.01], dtype=np.float64)
    q_astra_true = np.array([0.51, 0.489999999], dtype=np.float64)
    q_astra_tail = 1e-9
    true_kl_astra = (
        0.51 * math.log(0.51 / 0.51)
        + 0.48 * math.log(0.48 / 0.489999999)
        + 0.01 * math.log(0.01 / q_astra_tail)
    )
    s_astra_fp32 = np.log(q_astra_true).astype(np.float32).astype(np.float64)[None, :]
    assert float(np.exp(s_astra_fp32).sum()) > 1.0
    kl_astra = ce._compute_intersection_tail_kl_lower_bound(
        np.log(p_astra), s_astra_fp32, p_astra_tail, np.ones((1, 2), dtype=bool), np.zeros((1,), dtype=np.float64)
    )
    assert np.all(np.isfinite(kl_astra))
    assert 0.05 < float(kl_astra[0]) <= true_kl_astra + 1e-12

    # True support divergence (s = -inf on a known positive-mass teacher token) MUST still raise!
    s_zero_supp = np.array([[math.log(0.50), -np.inf, math.log(0.25), math.log(0.15)]], dtype=np.float64)
    with pytest.raises(ValueError, match="Divergent or unrepresentable student tail"):
        ce._compute_intersection_tail_kl_lower_bound(t_lp_div, s_zero_supp, np.array([0.10]), known, qe)

    # Grossly unnormalized student (sum = 1.01 > 1 + 1e-5) MUST still raise!
    s_bad = np.array([[0.0, math.log(0.01), -40.0, -41.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="Top-K probabilities exceed unit mass"):
        ce._compute_intersection_tail_kl_lower_bound(t_lp, s_bad, p_tail, known, qe)


def test_r4_m4_fp32_interval_uncertainty_above_1e5_residual_and_direct_sum_check(tmp_path: Path) -> None:
    """R4-M4 + Grumpy m4: FP32 interval slack holds across 1e-5 residual threshold & direct callers validate total mass."""
    # 1. Astra R3 exact counterexample: K=20, all IDs shared, coverage=1;
    #    P = 20 heads 0.9/20 + 100 tails 0.1/100; Q = 20 heads (1-1.01e-5)/20 + 100 tails 1.01e-5/100.
    k_val = 20
    p_head = np.full((1, k_val), 0.9 / k_val, dtype=np.float64)
    p_tail = np.array([0.1], dtype=np.float64)
    q_tail_true = 1.01e-5
    q_head_true = np.full((1, k_val), (1.0 - q_tail_true) / k_val, dtype=np.float64)
    exact_kl = float(
        np.sum(p_head * np.log(p_head / q_head_true))
        + 100 * (0.1 / 100.0) * math.log((0.1 / 100.0) / (q_tail_true / 100.0))
    )
    assert exact_kl == pytest.approx(0.8252236300662, abs=1e-10)

    s_fp32_val = float(np.float32(math.log((1.0 - q_tail_true) / k_val)))
    assert s_fp32_val == pytest.approx(-2.9957423210144043, abs=1e-12)
    s_fp32 = np.full((1, k_val), s_fp32_val, dtype=np.float64)
    inferred_rem = 1.0 - float(np.exp(s_fp32).sum())
    assert inferred_rem > 1e-5  # above _FP32_SUM_TOL threshold!

    lb_direct = ce._compute_intersection_tail_kl_lower_bound(
        np.log(p_head),
        s_fp32,
        p_tail,
        np.ones((1, k_val), dtype=bool),
        np.zeros((1,), dtype=np.float64),
    )
    assert np.all(np.isfinite(lb_direct))
    assert 0.80 < float(lb_direct[0]) <= exact_kl

    # 2. Verify end-to-end via score_openai_compatible_server on the exact same K=20 counterexample
    pack_dir = tmp_path / "pack_astra_r3"
    pack_dir.mkdir()
    min_rows = vs.MIN_ROWS["fast_core"]
    pub_rows = [
        {
            "row_id": f"fast_core:{dom}:{idx}",
            "domain": dom,
            "slice": "fast_core",
            "tier": "public",
            "scored_tokens": 1,
        }
        for dom in sorted(vs.DOMAINS)
        for idx in range(min_rows)
    ]
    n_rows = len(pub_rows)
    tokens = np.tile(np.array([[0, 1]], dtype=np.int32), (n_rows, 1))
    mask = np.ones((n_rows, 1), dtype=np.uint8)
    tk_ids = np.broadcast_to(np.arange(1, k_val + 1, dtype=np.int32).reshape(1, 1, k_val), (n_rows, 1, k_val)).copy()
    tk_lp = np.broadcast_to(np.log(p_head).reshape(1, 1, k_val), (n_rows, 1, k_val)).copy()
    t_tail_arr = np.full((n_rows, 1), float(p_tail[0]), dtype=np.float64)
    np.save(pack_dir / "public_tokens.npy", tokens)
    np.save(pack_dir / "public_mask.npy", mask)
    np.save(pack_dir / "teacher_topk_ids.npy", tk_ids)
    np.save(pack_dir / "teacher_topk_logprobs.npy", tk_lp)
    np.save(pack_dir / "teacher_tail_mass.npy", t_tail_arr)
    (pack_dir / "public_rows.json").write_text(json.dumps(pub_rows), encoding="utf-8")
    arts = {
        fn: hashlib.sha256((pack_dir / fn).read_bytes()).hexdigest()
        for fn in (
            "public_tokens.npy",
            "public_mask.npy",
            "teacher_topk_ids.npy",
            "teacher_topk_logprobs.npy",
            "teacher_tail_mass.npy",
            "public_rows.json",
        )
    }
    pub_pack_sha = hashlib.sha256(json.dumps(arts, sort_keys=True).encode("utf-8")).hexdigest()
    teacher_repo, teacher_rev, teacher_dtype = vs.TEACHERS["qwen4"]
    manifest = {
        "schema_version": "quantmark-public-teacher-pack-v1.0",
        "teacher_repo": teacher_repo,
        "teacher_revision": teacher_rev,
        "teacher_dtype": teacher_dtype,
        "tokenizer_fingerprint_sha256": "a" * 64,
        "split": "fast_core",
        "tier": "public_only",
        "private_vault_excluded": True,
        "public_rows": n_rows,
        "excluded_private_rows": 0,
        "scored_tokens": n_rows,
        "domains": sorted(vs.DOMAINS),
        "kl_mode": "topk_lumped_lower_bound",
        "topk_k": k_val,
        "source_pack_sha256": "b" * 64,
        "public_pack_sha256": pub_pack_sha,
        "artifacts_sha256": arts,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    top_map = {str(tid): s_fp32_val for tid in range(1, k_val + 1)}

    class _AstraR3Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            resp = {
                "choices": [
                    {
                        "logprobs": {
                            "token_ids": [0, 1],
                            "top_logprobs": [None, top_map],
                        }
                    }
                ]
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.HTTPServer(("127.0.0.1", 0), _AstraR3Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        by_dom, top1, extra = ce.score_openai_compatible_server(
            teacher_pack_dir=pack_dir,
            api_base=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            model_name="astra-r3-fp32",
        )
        assert extra["topk_coverage_rate"] == pytest.approx(1.0)
        assert 0.80 < by_dom["code"]["mean_kl"] <= exact_kl
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Sweep FP32 residuals across 1e-12..0.5 and K in (2, 5, 20, 64): NEVER overshoots exact KL
    for k_sweep in (2, 5, 20, 64):
        for qt in (1e-12, 1e-9, 1e-6, 9.9e-6, 1.0e-5, 1.01e-5, 5e-5, 1e-3, 0.1):
            ph = np.full((1, k_sweep), 0.9 / k_sweep, dtype=np.float64)
            qh = np.full((1, k_sweep), (1.0 - qt) / k_sweep, dtype=np.float64)
            ex = float(np.sum(ph * np.log(ph / qh)) + 0.1 * math.log(0.1 / qt))
            sf = np.log(qh).astype(np.float32).astype(np.float64)
            lb_s = ce._compute_intersection_tail_kl_lower_bound(
                np.log(ph), sf, np.array([0.1]), np.ones((1, k_sweep), dtype=bool), np.zeros((1,))
            )
            assert np.all(np.isfinite(lb_s)) and 0.0 <= float(lb_s[0]) <= ex

    # 4. Grumpy m4: Direct callers passing exp(s_known_lse) + q_extra > 1 + _FP32_SUM_TOL MUST fail closed
    t_small = np.log([[0.50, 0.30, 0.15]])
    s_small = np.array([[math.log(0.60), math.log(0.20), -np.inf]], dtype=np.float64)
    known_small = np.array([[True, True, False]], dtype=bool)
    with pytest.raises(ValueError, match="Top-K probabilities exceed unit mass"):
        ce._compute_intersection_tail_kl_lower_bound(
            t_small, s_small, np.array([0.05]), known_small, np.array([0.25])  # 0.80 + 0.25 = 1.05 > 1 + 1e-5
        )
    # Just above tolerance (0.80 + 0.2001 = 1.0001 > 1 + 1e-5) also fails closed
    with pytest.raises(ValueError, match="Top-K probabilities exceed unit mass"):
        ce._compute_intersection_tail_kl_lower_bound(
            t_small, s_small, np.array([0.05]), known_small, np.array([0.2001])
        )

