#!/usr/bin/env python3
"""Create a community submission using either of these workflows:

  eval --from-summary ARM/scores/summary.json --slice fast_core --out submission.json
  eval --format openai-api --quant OWNER/REPO --quant-format gguf --disk-size-gib SIZE
       --teacher-pack PACK --api-base URL --out submission.json

The summary must have matching public row and arm receipts. API scoring requires
an exact token-ID echo with no extra BOS and probabilities for all teacher IDs.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import io
import math
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from . import build_leaderboard as bl
    from . import render_card as rc
    from . import teacher_pack as tp
    from . import validate_submission as vs
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_leaderboard as bl
    import render_card as rc
    import teacher_pack as tp
    import validate_submission as vs


def _slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", s.strip().lower()).strip("-") or "quant"


def build_submission_payload(
    *,
    model_family: str,
    teacher_repo: str,
    teacher_dtype: str,
    teacher_revision: str,
    tokenizer_hash: str,
    slice_name: str,
    slug: str,
    display_label: str,
    provider: str,
    fmt: str,
    hf_repo: str,
    commit_sha: str,
    quant_file: str,
    file_sha256: str,
    disk_size_gib: float,
    effective_bpw: float | None,
    routed_bpw: float | None,
    corpus_version: str,
    corpus_sha256: str,
    kl_mode: str,
    runner: str,
    hardware: str,
    submitter: str,
    by_domain: dict[str, dict[str, Any]],
    top1_match_rate: float | None = None,
    gpu_vram_gib: float | None = None,
    ram_offload_gib: float | None = None,
    offload_note: str | None = None,
) -> dict[str, Any]:
    """Assemble and cryptographically seal a Community PR submission JSON."""
    clean_doms: dict[str, dict[str, Any]] = {}
    kls: list[float] = []
    for dk in sorted(by_domain):
        dv = by_domain[dk]
        mkl = round(float(dv["mean_kl"]), 6)
        kls.append(mkl)
        clean_doms[dk] = {
            "mean_kl": mkl,
            "fidelity_pct": round(100.0 * math.exp(-max(0.0, mkl)), 2),
            "rows": int(dv.get("rows", 0)),
            "scored_tokens": int(dv.get("scored_tokens", 0)),
            "is_canary": bool(dv.get("is_canary", dk.startswith("canary_"))),
        }
    macro_kl = round(sum(kls) / len(kls), 6) if kls else 0.0
    fid_pct = round(100.0 * math.exp(-max(0.0, macro_kl)), 2)

    payload: dict[str, Any] = {
        "schema_version": vs.SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trust_tier": "community",
        "model_family": model_family,
        "teacher_repo": teacher_repo,
        "teacher_dtype": teacher_dtype,
        "teacher_revision": teacher_revision,
        "tokenizer_hash": tokenizer_hash,
        "slice": slice_name,
        "suite_complete": slice_name == "full_release",
        "scoring_mode": "exact_full_vocab" if kl_mode == "exact_full_vocab" else "topk_lower_bound",
        "topk_k": 0 if kl_mode == "exact_full_vocab" else int(kl_mode.removeprefix("topk_api_k")),
        "slug": _slugify(slug),
        "display_label": rc.safe_text(display_label),
        "provider": rc.safe_text(provider),
        "format": fmt.strip().lower(),
        "hf_repo": hf_repo.strip(),
        "commit_sha": commit_sha.strip(),
        "quant_file": quant_file.strip(),
        "file_sha256": file_sha256.strip(),
        "disk_size_gib": float(disk_size_gib),
        "effective_bpw": float(effective_bpw) if effective_bpw is not None else None,
        "routed_bpw": float(routed_bpw) if routed_bpw is not None else None,
        "corpus_version": corpus_version,
        "corpus_sha256": corpus_sha256,
        "kl_mode": kl_mode,
        "runner": rc.safe_text(runner),
        "hardware": rc.clean_hardware_display(hardware) or rc.safe_text(hardware),
        "submitter": rc.safe_text(submitter),
        "macro_all_kl": macro_kl,
        "fidelity_pct": fid_pct,
        "top1_match_rate": round(float(top1_match_rate), 6) if top1_match_rate is not None else None,
        "by_domain": clean_doms,
    }
    if gpu_vram_gib is not None:
        payload["gpu_vram_gib"] = float(gpu_vram_gib)
    if ram_offload_gib is not None:
        payload["ram_offload_gib"] = float(ram_offload_gib)
    if offload_note is not None and str(offload_note).strip():
        payload["offload_note"] = rc.safe_text(str(offload_note)).strip()[:80]
    payload["run_digest_sha256"] = vs.compute_run_digest(payload)
    return payload


def _family(meta):
    repo, rev, dtype = (meta.get(k) for k in ("teacher_repo", "teacher_revision", "teacher_dtype"))
    for family, snapshot in vs.TEACHERS.items():
        allowed_dtypes = getattr(vs, "TEACHER_ALLOWED_DTYPES", {}).get(family, {snapshot[2]})
        if (repo, rev) == snapshot[:2] and dtype in allowed_dtypes:
            return family
    raise ValueError("Unknown teacher snapshot")


def _public_pack(root):
    m = json.loads((root/"manifest.json").read_bytes())
    if m.get("private_vault_excluded") is not True or m.get("tier") != "public_only":
        raise ValueError("A public-only teacher pack is required")
    _family(m)
    if "tokenizer_hash" in m and m.get("tokenizer_fingerprint_sha256", m["tokenizer_hash"]) != m["tokenizer_hash"]:
        raise ValueError("Conflicting tokenizer fingerprints")
    m["tokenizer_hash"] = m.get("tokenizer_hash") or m.get("tokenizer_fingerprint_sha256")
    if not vs.SHA.fullmatch(str(m["tokenizer_hash"])) or m.get("split") != "fast_core":
        raise ValueError("Expected a tokenizer-bound fast_core pack")
    required = {"public_tokens.npy", "public_mask.npy", "public_rows.json",
                "teacher_topk_ids.npy", "teacher_topk_logprobs.npy", "teacher_tail_mass.npy"}
    hashes = m["artifacts_sha256"]
    if not required <= hashes.keys() or hashes.keys() - required - {"teacher_entropy.npy"}:
        raise ValueError("Missing or unexpected public pack artifacts")
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if digest != m["public_pack_sha256"]:
        raise ValueError("Wrong public pack digest")
    arrays = {}
    for name, sha in hashes.items():
        data = (root/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Public artifact hash mismatch")
        if name == "public_rows.json":
            rows = json.loads(data)
        else:
            arrays[name] = np.load(io.BytesIO(data), allow_pickle=False)
    tokens, mask = arrays["public_tokens.npy"], arrays["public_mask.npy"]
    ids, lp, tail = (arrays["teacher_"+name+".npy"] for name in ("topk_ids", "topk_logprobs", "tail_mass"))
    k = m.get("topk_k")
    if (tokens.ndim != 2 or mask.shape != (len(tokens), tokens.shape[1]-1) or
            tokens.dtype.kind not in "iu" or np.any(tokens < 0) or not np.isin(mask, [0,1]).all() or
            type(k) is not int or k < 1 or ids.shape != (*mask.shape, k) or
            ids.dtype.kind not in "iu" or lp.shape != ids.shape or tail.shape != mask.shape or
            len(rows) != len(tokens) or len(rows) != m.get("public_rows") or
            int(mask.sum()) != m.get("scored_tokens")):
        raise ValueError("Teacher pack shape, token counts or K mismatch")
    if any(r.get("tier") != "public" or r.get("slice") != m["split"] or
           r.get("scored_tokens") != int(mask[i].sum()) or not mask[i].any() for i,r in enumerate(rows)):
        raise ValueError("Private or inconsistent public row")
    if len({r["row_id"] for r in rows}) != len(rows) or any(
            sum(r["domain"] == d for r in rows) < vs.MIN_ROWS["fast_core"] for d in vs.DOMAINS
    ) or {r["domain"] for r in rows} != set(vs.DOMAINS):
        raise ValueError("Invalid public domain inventory")
    active = mask.astype(bool)
    logits, residual = lp[active].astype(float), tail[active].astype(float)
    if (np.any(ids[active] < 0) or np.any(np.diff(np.sort(ids[active]), axis=1) == 0)
            or not np.isfinite(logits).all() or (logits > 0).any() or (np.diff(logits, axis=1) > 0).any()
            or (residual < 0).any() or not np.allclose(np.exp(logits).sum(1)+residual, 1, atol=.003)):
        raise ValueError("Invalid teacher distribution")
    m.update(kl_mode=f"topk_api_k{k}", scoring_mode="topk_lower_bound")
    return m, rows, tokens, mask, ids, lp, tail


def _echo_probs(block, seq, mask, teacher_ids):
    echoed = block.get("token_ids", block.get("tokens"))
    top = block.get("top_logprobs", [])
    if (echoed != seq or any(type(t) is not int for t in echoed) or len(top) != len(seq)):
        raise ValueError("Expected exact echoed token IDs, no added BOS")
    scores, hits = [], 0
    for pos in np.flatnonzero(mask):
        # Mask position j-1 predicts prompt token j.
        probs = top[pos+1]
        if (not isinstance(probs, dict) or not probs or
                any(not re.fullmatch("0|[1-9][0-9]*", key) or not vs._number(lp, -1e300, 0.)
                    for key, lp in probs.items()) or sum(math.exp(lp) for lp in probs.values()) > 1+1e-8):
            raise ValueError("Expected valid token-ID log probabilities")
        keys = [str(t) for t in teacher_ids[pos]]
        if not all(key in probs for key in keys):
            raise ValueError("Server omitted a teacher token ID")
        scores.append([probs[key] for key in keys])
        hits += int(max(probs, key=probs.get) == keys[0])
    return np.asarray(scores, dtype=np.float64), hits


def _student_topk_logsumexp(s_lp: np.ndarray) -> np.ndarray:
    """Compute log(sum(exp(s_lp))) accurately near 0 using log1p on non-max terms."""
    max_idx = np.argmax(s_lp, axis=-1, keepdims=True)
    m = np.take_along_axis(s_lp, max_idx, axis=-1)
    diff = s_lp - m
    mask_rest = np.ones_like(s_lp, dtype=bool)
    np.put_along_axis(mask_rest, max_idx, False, axis=-1)
    rest = np.sum(np.where(mask_rest, np.exp(diff), 0.0), axis=-1)
    return m.squeeze(-1) + np.log1p(rest)


def score_openai_compatible_server(
    *,
    teacher_pack_dir: Path,
    api_base: str,
    model_name: str,
    api_key: str = "EMPTY",
    timeout: float = 120.0,
    expected_teacher: str = "",
) -> tuple[dict[str, dict[str, Any]], float, dict[str, Any]]:
    manifest, rows, tokens, mask, tk_ids, tk_lp, t_tail = _public_pack(teacher_pack_dir)
    if expected_teacher and manifest["teacher_repo"] != expected_teacher:
        raise ValueError("Requested teacher does not match the pack")
    url = api_base.rstrip("/") + "/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    k_val = int(tk_ids.shape[-1])

    dom_kl_sum: dict[str, float] = {}
    dom_tok_cnt: dict[str, int] = {}
    dom_row_cnt: dict[str, int] = {}
    top1_hits = 0
    top1_total = 0

    for i, r in enumerate(rows):
        seq = [int(t) for t in tokens[i].tolist()]
        m_row = mask[i] > 0
        body = json.dumps(
            {
                "model": model_name,
                "prompt": seq,
                "max_tokens": 0,
                "temperature": 0.0,
                "echo": True,
                "add_special_tokens": False,
                "logprobs": k_val,
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        lp_blk = (out.get("choices") or [{}])[0].get("logprobs") or {}
        scored_pos = np.flatnonzero(m_row)
        s_lp, hits = _echo_probs(lp_blk, seq, m_row, tk_ids[i])
        top1_hits += hits
        top1_total += len(scored_pos)
        row_t_tail = t_tail[i, scored_pos]
        s_lse = _student_topk_logsumexp(s_lp)
        s_tail = -np.expm1(s_lse)
        # Allow float32/float64 rounding overshoot (within _echo_probs 1e-8 tolerance)
        # only on near-certain tokens where teacher tail mass <= 1e-9.
        near_certain_round = (s_tail <= 0.0) & (s_lse <= 1e-8) & (row_t_tail <= 1e-9)
        if np.any((s_tail <= 0.0) & (row_t_tail > 0.0) & ~near_certain_round):
            raise ValueError("Divergent or unrepresentable student tail")
        s_lp_eval = s_lp
        if np.any(near_certain_round):
            s_lp_eval = np.array(s_lp, dtype=np.float64, copy=True)
            shift = np.maximum(0.0, s_lse[near_certain_round]) + 1e-12
            s_lp_eval[near_certain_round] -= shift[:, None]
        kls = tp.compute_topk_kl_with_tail(
            tk_lp[i, scored_pos],
            s_lp_eval,
            row_t_tail,
        )
        if not np.all(np.isfinite(kls)):
            raise ValueError("Divergent or unrepresentable student tail")
        dom = str(r["domain"])
        dom_kl_sum[dom] = dom_kl_sum.get(dom, 0.0) + float(np.sum(kls))
        dom_tok_cnt[dom] = dom_tok_cnt.get(dom, 0) + int(len(scored_pos))
        dom_row_cnt[dom] = dom_row_cnt.get(dom, 0) + 1

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted(dom_kl_sum):
        toks = max(1, dom_tok_cnt[dom])
        by_domain[dom] = {
            "mean_kl": dom_kl_sum[dom] / toks,
            "rows": dom_row_cnt[dom],
            "scored_tokens": dom_tok_cnt[dom],
            "is_canary": dom.startswith("canary_"),
        }
    top1_rate = (top1_hits / top1_total) if top1_total > 0 else None
    return by_domain, top1_rate, manifest


def convert_scores_summary_to_submission(
    *,
    scores_summary_path: Path,
    run_meta_path: Path | None,
    hf_repo: str,
    commit_sha: str,
    quant_file: str,
    file_sha256: str,
    submitter: str,
    slice_name: str,
    fmt_override: str | None = None,
    provider_override: str | None = None,
) -> dict[str, Any]:
    from .compare_kl import _canonical_json_sha256, _load_kl_input
    from .emit_scores import summarize_score_payload
    if slice_name not in vs.MIN_ROWS or not run_meta_path or not run_meta_path.is_file():
        raise ValueError("Select a score slice and supply its run_meta.json")
    summary = json.loads(scores_summary_path.read_bytes())
    meta = json.loads(run_meta_path.read_bytes())
    blk = summary[slice_name]
    binding = summary["fast_core_binding" if slice_name == "fast_core" else "packed_dir_binding"]
    score_path = scores_summary_path.with_name(slice_name + ".json")
    score = _load_kl_input(score_path)
    expected = {"fast_core"} if slice_name == "fast_core" else {"fast_core", "full_extension", "long_32k"}
    if (score.get("scorecard_sha256") != _canonical_json_sha256(score)
            or score.get("metadata") != summary.get("metadata") or not score.get("metadata")
            or meta.get("visibility") != "public" or not meta.get("arm")
            or set(blk.get("by_tier", {})) != {"public"} or set(score["row_tiers"]) != {"public"}
            or score["private_binding"]["private_rows"] != 0
            or len(score["row_tiers"]) != len(score["row_kl"]) or set(score["row_slices"]) != expected
            or set(binding["slices"]) != expected or not binding.get("public_binding")
            or any(binding[k] != score[k] for k in ("pack_sha256", "public_binding", "score_mask_sha256",
                                                    "valid_mask_sha256", "pos_buckets_sha256"))
            or not vs.SHA.fullmatch(score["pack_sha256"])):
        raise ValueError("Missing or mismatched public score receipts")
    for key in ("arm", "family", "teacher_repo", "teacher_revision", "teacher_dtype", "visibility",
                "tokenizer_fingerprint_sha256", "disk_size_gib", "model_id_or_path", "format",
                "provider", "kl_mode", "hardware", "engine", "revision", "manifest", "file_sha256",
                "effective_bpw", "routed_bpw", "eval_backend", "display_label", "topk_k", "scoring_mode",
                "quant_file", "commit_sha", "hf_repo", "quant_revision", "disk_bytes",
                "active_weight_bytes", "total_params", "footprint_scope", "disk_bpw"):
        if score["metadata"].get(key) != meta.get(key):
            raise ValueError(f"Unrelated arm metadata: {key}")
    actual = summarize_score_payload(score, n_boot=10)
    if any(actual.get(k) != blk.get(k) for k in ("by_domain", "top1_match_rate")):
        raise ValueError("Summary score mismatch")
    repo, _, rev = meta["model_id_or_path"].partition("@")
    snapshots = {x for x in (rev, meta.get("revision"), meta.get("commit_sha"), meta.get("quant_revision")) if x}
    if len(snapshots) != 1 or meta.get("hf_repo", repo) != repo:
        raise ValueError("Conflicting or missing quant provenance")
    rev = snapshots.pop()
    if not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("An immutable quant revision is required")
    file = meta.get("manifest") or meta.get("quant_file") or ""
    sha = meta.get("file_sha256") or ""
    for override, value in ((hf_repo, repo), (commit_sha, rev), (quant_file, file), (file_sha256, sha),
                            (fmt_override, meta["format"]), (provider_override, meta["provider"])):
        if override and override != value:
            raise ValueError("Quant override does not match the score receipt")
    mode = meta["kl_mode"]
    if mode == "topk_lumped_lower_bound":
        mode = f"topk_api_k{meta['topk_k']}"
    if not vs.VALID_KL_MODE_RE.fullmatch(mode):
        raise ValueError("Missing or unsupported scoring mode")
    return build_submission_payload(
        model_family=_family(meta), teacher_repo=meta["teacher_repo"], teacher_dtype=meta["teacher_dtype"],
        teacher_revision=meta["teacher_revision"], tokenizer_hash=meta["tokenizer_fingerprint_sha256"],
        slice_name=slice_name, slug=meta["arm"], display_label=meta.get("display_label") or meta["arm"],
        provider=meta["provider"], fmt=meta["format"], hf_repo=repo, commit_sha=rev, quant_file=file,
        file_sha256=sha, disk_size_gib=meta["disk_size_gib"], effective_bpw=meta.get("effective_bpw"),
        routed_bpw=meta.get("routed_bpw"), corpus_version=score["corpus_version"],
        corpus_sha256=binding["pack_sha256"], kl_mode=mode,
        runner=meta.get("eval_backend") or meta["engine"], hardware=meta["hardware"],
        submitter=submitter,
        by_domain=blk["by_domain"],
        top1_match_rate=rc._opt_float(blk.get("top1_match_rate")),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="", help="Base HF teacher repo (e.g. Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--quant", default="", help="Quant HF repo ID (e.g. unsloth/Qwen4-35B-A3B-GGUF)")
    ap.add_argument("--format", default="", help="openai-api, or a matching summary format")
    ap.add_argument("--quant-format", choices=sorted(vs.VALID_FORMATS), help="Actual weight format for API scoring")
    ap.add_argument("--slice", choices=sorted(vs.MIN_ROWS), help="Required for --from-summary")
    ap.add_argument("--file", default="", help="Quant filename / variant / manifest inside --quant repo")
    ap.add_argument("--commit-sha", default="", help="Exact HF commit SHA of --quant")
    ap.add_argument("--file-sha256", default="", help="Optional SHA256 of the quant weight file")
    ap.add_argument("--provider", default="", help="Provider label (auto-inferred if omitted)")
    ap.add_argument("--display-label", default="", help="Display label on leaderboard")
    ap.add_argument("--disk-size-gib", type=float, default=None, help="Quant weight size on disk (GiB)")
    ap.add_argument("--gpu-vram-gib", type=float, default=None, help="GPU-resident weight footprint (GiB); pair with --ram-offload-gib")
    ap.add_argument("--ram-offload-gib", type=float, default=None, help="Host System RAM offloaded weight footprint (GiB), e.g. PLE/Engram")
    ap.add_argument("--offload-note", default="", help="Short note describing host-RAM offloaded table (e.g. 'PLE in System RAM')")
    ap.add_argument("--effective-bpw", type=float, default=None, help="Effective bits per weight")
    ap.add_argument("--routed-bpw", type=float, default=None, help="Routed expert bits per weight (MoE)")
    ap.add_argument("--hardware", default="local-gpu", help="GPU/system descriptor (e.g. rtx4090-24g)")
    ap.add_argument("--submitter", default="community", help="GitHub/HF handle of submitter")
    ap.add_argument("--teacher-pack", type=Path, default=None, help="Path to downloaded public teacher pack")
    ap.add_argument("--api-base", default="", help="OpenAI-compatible API base URL (for --format openai-api)")
    ap.add_argument("--api-model", default="", help="Served model name for --format openai-api")
    ap.add_argument("--api-key", default="EMPTY", help="Optional Bearer token for --api-base")
    ap.add_argument("--from-summary", type=Path, default=None, help="Convert existing local scores/summary.json to PR submission")
    ap.add_argument("--run-meta", type=Path, default=None, help="Companion run_meta.json when using --from-summary")
    ap.add_argument("--out", type=Path, required=True, help="Output submission JSON path")
    args = ap.parse_args(argv)

    if args.from_summary:
        if not args.slice or args.teacher_pack or args.api_base or args.quant_format:
            ap.error("--from-summary requires --slice and cannot be combined with API scoring")
        summary_path = args.from_summary
        if not summary_path.is_absolute() and not summary_path.is_file():
            repo_rel = Path(__file__).resolve().parents[2] / summary_path
            if repo_rel.is_file():
                summary_path = repo_rel
        run_meta_path = args.run_meta
        if run_meta_path is not None and not run_meta_path.is_absolute() and not run_meta_path.is_file():
            repo_rel_meta = Path(__file__).resolve().parents[2] / run_meta_path
            if repo_rel_meta.is_file():
                run_meta_path = repo_rel_meta
        payload = convert_scores_summary_to_submission(
            scores_summary_path=summary_path,
            slice_name=args.slice,
            run_meta_path=run_meta_path or (summary_path.parent.parent / "run_meta.json"),
            hf_repo=args.quant,
            commit_sha=args.commit_sha,
            quant_file=args.file,
            file_sha256=args.file_sha256,
            submitter=args.submitter,
            fmt_override=None if args.format == "auto" else args.format,
            provider_override=args.provider or None,
        )
    elif args.format.lower() == "openai-api":
        if not args.teacher_pack or not args.api_base or not args.quant or not args.quant_format or args.slice:
            ap.error("--format openai-api requires --teacher-pack, --api-base, --quant and --quant-format; pack selects slice")
        if args.disk_size_gib is None:
            ap.error("--disk-size-gib is required for --format openai-api")
        by_dom, top1, manifest = score_openai_compatible_server(
            teacher_pack_dir=args.teacher_pack,
            api_base=args.api_base,
            model_name=args.api_model or args.quant,
            api_key=args.api_key,
            expected_teacher=args.model,
        )
        fam_key = _family(manifest)
        label = args.display_label or f"{args.quant.split('/')[-1]} {args.file}".strip()
        prov = args.provider or bl.infer_provider(f"{args.quant} {label}", args.quant_format, hf_repo=args.quant)
        payload = build_submission_payload(
            model_family=fam_key,
            teacher_repo=manifest["teacher_repo"],
            teacher_dtype=manifest["teacher_dtype"],
            teacher_revision=manifest["teacher_revision"],
            tokenizer_hash=manifest["tokenizer_hash"],
            slice_name=manifest["split"],
            slug=_slugify(f"{fam_key}-{prov}-{args.file or args.quant.split('/')[-1]}"),
            display_label=label,
            provider=prov,
            fmt=args.quant_format,
            hf_repo=args.quant,
            commit_sha=args.commit_sha,
            quant_file=args.file,
            file_sha256=args.file_sha256,
            disk_size_gib=args.disk_size_gib,
            gpu_vram_gib=args.gpu_vram_gib,
            ram_offload_gib=args.ram_offload_gib,
            offload_note=args.offload_note or None,
            effective_bpw=args.effective_bpw,
            routed_bpw=args.routed_bpw,
            corpus_version=vs.CORPUS_VERSION,
            corpus_sha256=str(manifest.get("public_pack_sha256") or ""),
            kl_mode=manifest["kl_mode"],
            runner="openai_compatible_api",
            hardware=args.hardware,
            submitter=args.submitter,
            by_domain=by_dom,
            top1_match_rate=top1,
        )
    else:
        ap.error(
            "Direct local scoring requires either --from-summary <arm/scores/summary.json> "
            "or --format openai-api --teacher-pack <dir> --api-base <url>. "
            "For full-vocab layer-streamed runs, execute the model evaluator first and pass --from-summary."
        )

    if args.model and payload["teacher_repo"] != args.model:
        ap.error("--model does not match the teacher receipt")
    errs = vs.validate_submission_dict(payload, where=str(args.out), check_hf=False)
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"SUBMISSION WRITTEN | {args.out} | kl={payload['macro_all_kl']:.5f} "
        f"fid={payload['fidelity_pct']:.2f}% mode={payload['kl_mode']} "
        f"digest={payload['run_digest_sha256'][:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
