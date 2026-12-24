#!/usr/bin/env python3
"""One-command exact full-vocabulary QuantMark `full_standard` evaluator.

Evaluates a pinned HuggingFace or local quantized checkpoint (GGUF, EXL3, or HF/transformers)
against a strictly public-only exact full-vocab teacher pack (`kindlingai/quantmark-teacher-packs`)
and outputs a cryptographically sealed `quantmark-submission-v1.1` JSON carrying per-row receipts
(`row_id`, `row_kl`, `row_top1_pct`, `row_logit_hash`) for fast Spark verification.

Example:
    python3 -m quant.kl_eval eval --suite full_standard \\
      --model qwen4 --quant owner/repo --format gguf --file model.gguf \\
      --disk-size-gib 22.5 --gpu-vram-gib 12.66 --ram-offload-gib 9.84 \\
      --out submissions/qwen4/owner/model.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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

SUBMISSION_SCHEMA_V1_1: str = "quantmark-submission-v1.1"
DEFAULT_TEACHER_PACK_REPO: str = "kindlingai/quantmark-teacher-packs"
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


def compute_row_receipts_sha256(row_receipts: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over the canonical ordered per-row receipt list."""
    raw = json.dumps(row_receipts, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_v1_1_run_digest(payload: dict[str, Any]) -> str:
    """Bind the full submission payload (including `row_receipts`, excluding `verification`)."""
    canonical = {
        k: v
        for k, v in payload.items()
        if k not in ("run_digest_sha256", "verification")
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def resolve_family_key(model_arg: str) -> str:
    """Resolve either a short family key (`qwen4`) or full teacher repo (`Qwen/Qwen4-35B-A3B`)."""
    s = (model_arg or "").strip()
    if s in vs.TEACHERS:
        return s
    for fam, snap in vs.TEACHERS.items():
        if snap[0].lower() == s.lower():
            return fam
    raise ValueError(
        f"Unknown model family {model_arg!r}; expected one of {sorted(vs.TEACHERS)} or a pinned teacher repo"
    )


def ensure_public_exact_teacher_pack(
    *,
    family: str,
    teacher_pack_dir: Path | None = None,
    hf_repo: str = DEFAULT_TEACHER_PACK_REPO,
    cache_dir: Path | None = None,
) -> Path:
    """Return a local directory holding the verified public exact `full_standard` teacher pack."""
    if teacher_pack_dir is not None:
        if not (teacher_pack_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"Teacher pack manifest not found at {teacher_pack_dir / 'manifest.json'}")
        return teacher_pack_dir

    from huggingface_hub import snapshot_download

    sub = f"{family}/full_standard"
    dl_root = snapshot_download(
        repo_id=hf_repo,
        repo_type="dataset",
        allow_patterns=[f"{sub}/*"],
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    out = Path(dl_root) / family / "full_standard"
    if not (out / "manifest.json").is_file():
        raise FileNotFoundError(
            f"Exact full_standard teacher pack not found at {hf_repo}/{sub}. "
            f"Pass --teacher-pack <local_dir> or publish {sub} to {hf_repo}."
        )
    return out


def resolve_pinned_commit_sha(hf_repo: str, commit_sha: str = "") -> str:
    """Resolve and verify an immutable 40-hex HuggingFace commit SHA."""
    sha = (commit_sha or "").strip().lower()
    if sha:
        if not _SHA40_RE.fullmatch(sha):
            raise ValueError(f"--commit-sha must be a 40-hex commit SHA, got {commit_sha!r}")
        return sha
    if not vs.HF_REPO_RE.fullmatch((hf_repo or "").strip()):
        raise ValueError(f"Cannot auto-resolve commit SHA for non-HF repo {hf_repo!r}; pass --commit-sha")
    from huggingface_hub import HfApi

    info = HfApi().model_info(hf_repo.strip())
    resolved = str(info.sha or "").strip().lower()
    if not _SHA40_RE.fullmatch(resolved):
        raise ValueError(f"Failed to resolve 40-hex commit SHA for {hf_repo!r} (got {resolved!r})")
    return resolved


def _build_row_offsets(rows: list[dict[str, Any]], mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) offsets into packed active teacher hidden states for each row."""
    offsets: list[tuple[int, int]] = []
    cur = 0
    for i, r in enumerate(rows):
        n = int(np.sum(mask[i] > 0))
        if n != int(r["scored_tokens"]):
            raise ValueError(f"Mask token count {n} != row metadata {r['scored_tokens']} for {r['row_id']}")
        offsets.append((cur, cur + n))
        cur += n
    return offsets


def build_v1_1_submission_payload(
    *,
    manifest: dict[str, Any],
    model_family: str,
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
    runner: str,
    hardware: str,
    submitter: str,
    row_receipts: list[dict[str, Any]],
    gpu_vram_gib: float | None = None,
    ram_offload_gib: float | None = None,
    offload_note: str | None = None,
    mtp_excluded_gib: float | None = None,
    visual_excluded_gib: float | None = None,
    container_overhead_gib: float | None = None,
    suite_complete: bool = False,
) -> dict[str, Any]:
    """Assemble and cryptographically seal a `quantmark-submission-v1.1` JSON payload."""
    if not row_receipts:
        raise ValueError("row_receipts must be non-empty")

    dom_kl_sum: dict[str, float] = {}
    dom_tok_cnt: dict[str, int] = {}
    dom_row_cnt: dict[str, int] = {}
    total_top1_weighted = 0.0
    total_toks = 0
    clean_receipts: list[dict[str, Any]] = []

    for r in row_receipts:
        dom = str(r["domain"])
        toks = int(r["scored_tokens"])
        r_kl = round(float(r["row_kl"]), 8)
        r_top1 = round(float(r["row_top1_pct"]), 4)
        r_hash = str(r["row_logit_hash"]).strip().lower()
        if not vs.SHA.fullmatch(r_hash):
            raise ValueError(f"Invalid row_logit_hash for {r.get('row_id')!r}")
        clean_receipts.append({
            "row_id": str(r["row_id"]),
            "domain": dom,
            "slice": str(r["slice"]),
            "scored_tokens": toks,
            "row_kl": r_kl,
            "row_top1_pct": r_top1,
            "row_logit_hash": r_hash,
        })
        dom_kl_sum[dom] = dom_kl_sum.get(dom, 0.0) + float(r["row_kl"]) * toks
        dom_tok_cnt[dom] = dom_tok_cnt.get(dom, 0) + toks
        dom_row_cnt[dom] = dom_row_cnt.get(dom, 0) + 1
        total_top1_weighted += (float(r["row_top1_pct"]) / 100.0) * toks
        total_toks += toks

    by_domain: dict[str, dict[str, Any]] = {}
    kls: list[float] = []
    for dk in sorted(dom_kl_sum):
        mkl = round(dom_kl_sum[dk] / max(1, dom_tok_cnt[dk]), 6)
        kls.append(mkl)
        by_domain[dk] = {
            "mean_kl": mkl,
            "fidelity_pct": round(100.0 * math.exp(-max(0.0, mkl)), 2),
            "rows": dom_row_cnt[dk],
            "scored_tokens": dom_tok_cnt[dk],
            "is_canary": dk.startswith("canary_"),
        }

    macro_kl = round(sum(kls) / len(kls), 6) if kls else 0.0
    fid_pct = round(100.0 * math.exp(-max(0.0, macro_kl)), 2)
    top1_rate = round(total_top1_weighted / max(1, total_toks), 6)

    slug_clean = re.sub(r"[^a-z0-9._-]+", "-", slug.strip().lower()).strip("-") or "quant"
    payload: dict[str, Any] = {
        "schema_version": SUBMISSION_SCHEMA_V1_1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trust_tier": "community",
        "model_family": model_family,
        "teacher_repo": str(manifest["teacher_repo"]),
        "teacher_dtype": str(manifest["teacher_dtype"]),
        "teacher_revision": str(manifest["teacher_revision"]),
        "tokenizer_hash": str(manifest["tokenizer_fingerprint_sha256"]),
        "slice": str(manifest.get("split", "full_standard")),
        "suite_complete": bool(suite_complete),
        "scoring_mode": "exact_full_vocab",
        "topk_k": 0,
        "slug": slug_clean,
        "display_label": rc.safe_text(display_label),
        "provider": rc.safe_text(provider),
        "format": fmt.strip().lower(),
        "hf_repo": hf_repo.strip(),
        "commit_sha": commit_sha.strip().lower(),
        "quant_file": quant_file.strip(),
        "file_sha256": file_sha256.strip().lower(),
        "disk_size_gib": float(disk_size_gib),
        "effective_bpw": float(effective_bpw) if effective_bpw is not None else None,
        "routed_bpw": float(routed_bpw) if routed_bpw is not None else None,
        "corpus_version": vs.CORPUS_VERSION,
        "corpus_sha256": str(manifest["public_pack_sha256"]),
        "kl_mode": "exact_full_vocab",
        "logit_hash_spec": str(manifest.get("logit_hash_spec", tp.LOGIT_HASH_SPEC)),
        "runner": rc.safe_text(runner),
        "hardware": rc.clean_hardware_display(hardware) or rc.safe_text(hardware),
        "submitter": rc.safe_text(submitter),
        "macro_all_kl": macro_kl,
        "fidelity_pct": fid_pct,
        "top1_match_rate": top1_rate,
        "by_domain": by_domain,
        "row_receipts_sha256": compute_row_receipts_sha256(clean_receipts),
        "row_receipts": clean_receipts,
    }
    if gpu_vram_gib is not None:
        payload["gpu_vram_gib"] = float(gpu_vram_gib)
    if ram_offload_gib is not None:
        payload["ram_offload_gib"] = float(ram_offload_gib)
    if offload_note is not None and str(offload_note).strip():
        payload["offload_note"] = rc.safe_text(str(offload_note)).strip()[:80]
    if mtp_excluded_gib is not None and float(mtp_excluded_gib) > 0.0:
        payload["mtp_excluded_gib"] = round(float(mtp_excluded_gib), 4)
    if visual_excluded_gib is not None and float(visual_excluded_gib) > 0.0:
        payload["visual_excluded_gib"] = round(float(visual_excluded_gib), 4)
    if container_overhead_gib is not None and float(container_overhead_gib) > 0.0:
        payload["container_overhead_gib"] = round(float(container_overhead_gib), 4)

    payload["run_digest_sha256"] = compute_v1_1_run_digest(payload)
    return payload


def score_rows_exact_with_logit_fn(
    *,
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    tokens: np.ndarray,
    mask: np.ndarray,
    teacher_hidden: Any,
    teacher_lm_head: Any,
    row_logit_fn: Callable[[np.ndarray, np.ndarray], Any],
    row_indices: list[int] | None = None,
    chunk_size: int = 256,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Score selected (or all) rows using exact full-vocab FP64 KL against the teacher pack.

    ``row_logit_fn(input_ids_1d, scored_positions_1d)`` receives:
      - ``input_ids_1d``: ``np.ndarray`` of shape ``[S]`` (exact token IDs, NO extra BOS!)
      - ``scored_positions_1d``: ``np.ndarray`` of shape ``[T]`` (0-indexed next-token prediction
        positions where ``mask[row_idx, pos] > 0``)
    and returns a 2D ``torch.Tensor`` of shape ``[T, V]`` (full-vocabulary FINAL student logits at
    those scored positions, after any output multiplier or softcap the model applies).
    """
    # Every scoring path (runner, verify-fast replay, private canary) goes through here.
    output_multiplier, softcap = tp.check_output_scaling(manifest)
    if retired := vs.retired_pack_error(manifest.get("public_pack_sha256")):
        raise ValueError(f"Teacher pack refused: {retired}")
    offsets = _build_row_offsets(rows, mask)
    indices = list(range(len(rows))) if row_indices is None else list(row_indices)
    receipts: list[dict[str, Any]] = []
    t0 = time.time()

    for step, r_idx in enumerate(indices, start=1):
        r = rows[r_idx]
        seq = tokens[r_idx]
        pos = np.flatnonzero(mask[r_idx] > 0)
        h_s, h_e = offsets[r_idx]
        s_logits = row_logit_fn(seq, pos)
        m_row = tp.compute_exact_full_vocab_row_metrics(
            s_logits,
            teacher_hidden[h_s:h_e],
            teacher_lm_head,
            row_id=str(r["row_id"]),
            output_multiplier=output_multiplier,
            softcap=softcap,
            chunk_size=chunk_size,
        )
        receipts.append({
            "row_id": str(r["row_id"]),
            "domain": str(r["domain"]),
            "slice": str(r["slice"]),
            "scored_tokens": int(m_row["scored_tokens"]),
            "row_kl": float(m_row["row_kl"]),
            "row_top1_pct": float(m_row["row_top1_pct"]),
            "row_logit_hash": str(m_row["row_logit_hash"]),
        })
        if verbose and (step % 25 == 0 or step == len(indices)):
            el = time.time() - t0
            print(
                f"  [exact-eval] row {step}/{len(indices)} ({r['row_id']}) "
                f"kl={m_row['row_kl']:.5f} top1={m_row['row_top1_pct']:.2f}% | elapsed={el:.1f}s",
                flush=True,
            )
    return receipts


@contextmanager
def _fast_hf_materialize_ctx():
    """Work around transformers v5 tmpfs/mmap -> CUDA stall and regex cache thrashing.

    On Linux unified-memory GPUs (e.g. GB10 Spark) + safetensors on tmpfs, calling
    ``tensor[...].to(device=dev, dtype=dt)`` directly on a read-only mmap slice triggers
    severe CUDA page-migration stalls (>20s/shard). Cloning the slice into anonymous RAM
    first and separating ``.to(device)`` from ``.to(dtype)`` restores full-speed loading.
    """
    prev_cache = getattr(re, "_MAXCACHE", 512)
    try:
        re._MAXCACHE = max(int(prev_cache), 16384)
    except Exception:
        pass
    cml = None
    orig_fn = None
    try:
        import transformers.core_model_loading as cml  # type: ignore

        orig_fn = getattr(cml, "_materialize_copy", None)
        if callable(orig_fn):
            def _fast_materialize_copy(tensor: Any, device: Any = None, dtype: Any = None) -> Any:
                out = tensor[...].clone()
                if device is not None:
                    out = out.to(device=device)
                if dtype is not None and getattr(out, "dtype", None) != dtype:
                    out = out.to(dtype=dtype)
                return out

            cml._materialize_copy = _fast_materialize_copy
    except Exception:
        cml = None
        orig_fn = None
    try:
        yield
    finally:
        if cml is not None and orig_fn is not None:
            cml._materialize_copy = orig_fn


def _has_c_compiler() -> bool:
    if os.environ.get("CC"):
        return True
    return any(shutil.which(c) is not None for c in ("cc", "gcc", "clang"))


def make_hf_row_logit_fn(
    model_id_or_path: str,
    *,
    revision: str | None = None,
    device: str = "auto",
    dtype_str: str = "auto",
    trust_remote_code: bool = False,
) -> tuple[Callable[[np.ndarray, np.ndarray], Any], Callable[[], None]]:
    """Build a full-vocab logit callable backed by HuggingFace `AutoModelForCausalLM`."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    dtype_map: dict[str, Any] = {
        "auto": "auto",
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    req_dtype = dtype_map.get(dtype_str.lower(), "auto")
    kwargs: dict[str, Any] = {
        "dtype": req_dtype,
        "trust_remote_code": trust_remote_code,
    }
    if revision:
        kwargs["revision"] = revision
    if device == "auto":
        kwargs["device_map"] = "auto"

    # When no C compiler is installed, Triton JIT kernels (e.g. kernels-community/fla and
    # FineGrainedFP8 block matmul) fail at runtime. Fall back cleanly to pure-PyTorch GPU ops.
    if not _has_c_compiler():
        kwargs["use_kernels"] = False
        try:
            cfg = AutoConfig.from_pretrained(
                model_id_or_path,
                revision=revision,
                trust_remote_code=trust_remote_code,
            )
            qcfg = getattr(cfg, "quantization_config", None)
            qmethod = (
                qcfg.get("quant_method") if isinstance(qcfg, dict) else getattr(qcfg, "quant_method", None)
            )
            if str(qmethod or "").lower() == "fp8":
                from transformers import FineGrainedFP8Config  # type: ignore

                kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
        except Exception:
            pass

    with _fast_hf_materialize_ctx():
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id_or_path, **kwargs)
        except TypeError as exc:
            # Compatibility with transformers v4 where `dtype`/`use_kernels` may be unsupported
            if "dtype" in str(exc) or "use_kernels" in str(exc):
                kwargs.pop("use_kernels", None)
                d = kwargs.pop("dtype", None)
                if d is not None:
                    kwargs["torch_dtype"] = d
                model = AutoModelForCausalLM.from_pretrained(model_id_or_path, **kwargs)
            else:
                raise
    if device != "auto":
        model = model.to(device)
    model.eval()
    in_dev = next(model.parameters()).device

    def _run(seq: np.ndarray, pos: np.ndarray):
        with torch.no_grad():
            ids = torch.as_tensor(seq, dtype=torch.long, device=in_dev).unsqueeze(0)
            out = model(input_ids=ids, use_cache=False)
            logits = out.logits[0]  # [S, V]
            pos_t = torch.as_tensor(pos, dtype=torch.long, device=logits.device)
            return logits.index_select(0, pos_t).detach()

    def _close():
        nonlocal model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _run, _close


def make_gguf_row_logit_fn(
    gguf_path: Path | str,
    *,
    n_gpu_layers: int = -1,
    n_ctx: int = 2048,
    n_threads: int | None = None,
) -> tuple[Callable[[np.ndarray, np.ndarray], Any], Callable[[], None]]:
    """Build a full-vocab logit callable backed by `llama_cpp.Llama(logits_all=True)`.

    Feeds raw integer token IDs directly to `llm.eval(tokens)` (zero extra BOS) and reads
    exact full-vocabulary FP32 logits from `llm.scores[pos]`.
    """
    import torch

    try:
        from llama_cpp import Llama  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "GGUF exact full-vocab scoring requires `llama-cpp-python` (`pip install llama-cpp-python`). "
            "Alternatively pass a custom row_logit_fn or use --format hf / --format exl3."
        ) from exc

    llm_kwargs: dict[str, Any] = {
        "model_path": str(gguf_path),
        "n_gpu_layers": int(n_gpu_layers),
        "n_ctx": int(n_ctx),
        "logits_all": True,
        "verbose": False,
    }
    if n_threads:
        llm_kwargs["n_threads"] = int(n_threads)
    llm = Llama(**llm_kwargs)

    def _run(seq: np.ndarray, pos: np.ndarray):
        llm.reset()
        llm.eval([int(x) for x in seq.tolist()])
        scores = np.asarray(llm.scores, dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(scores[pos]))

    def _close():
        nonlocal llm
        try:
            llm.close()
        except Exception:
            pass
        del llm

    return _run, _close


def make_exl3_row_logit_fn(
    ckpt_dir: Path | str,
    *,
    device: str = "cuda",
) -> tuple[Callable[[np.ndarray, np.ndarray], Any], Callable[[], None]]:
    """Build a full-vocab logit callable backed by `exllamav3` (when installed)."""
    import torch

    try:
        from exllamav3 import Config, Model  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "EXL3 exact full-vocab local scoring requires `exllamav3` installed in the active Python environment."
        ) from exc

    cfg = Config.from_directory(str(ckpt_dir))
    model = Model.from_config(cfg)
    model.load()

    def _run(seq: np.ndarray, pos: np.ndarray):
        with torch.no_grad():
            ids = torch.as_tensor(seq, dtype=torch.long).unsqueeze(0)
            logits = model.forward(ids)[0]
            pos_t = torch.as_tensor(pos, dtype=torch.long, device=logits.device)
            return logits.index_select(0, pos_t).detach()

    def _close():
        nonlocal model
        try:
            model.unload()
        except Exception:
            pass
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _run, _close


_SPLIT_GGUF_RE = re.compile(r"^(.*-)(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)


def expand_split_gguf_filenames(quant_file: str) -> list[str]:
    """Expand a split GGUF shard name (`*-00001-of-00002.gguf`) into all ordered parts.

    Returns ``[quant_file]`` unchanged for single-file GGUFs.
    """
    m = _SPLIT_GGUF_RE.match(quant_file.strip())
    if not m:
        return [quant_file.strip()]
    prefix, _idx_str, total_str, ext = m.groups()
    total = int(total_str)
    if total <= 1 or total > 64:
        return [quant_file.strip()]
    return [f"{prefix}{i:05d}-of-{total:05d}{ext}" for i in range(1, total + 1)]


def resolve_local_or_hf_quant_artifact(
    *,
    quant: str,
    fmt: str,
    commit_sha: str,
    quant_file: str = "",
    local_path: Path | None = None,
) -> Path:
    """Resolve a local path or download pinned HF file(s) for GGUF / EXL3 scoring.

    For split GGUFs (`*-00001-of-0000N.gguf`), downloads ALL shard files into the
    same pinned snapshot directory and returns the shard-1 path expected by llama.cpp.
    """
    if local_path is not None and local_path.exists():
        return local_path
    p_cand = Path(quant)
    if p_cand.exists():
        return p_cand

    from huggingface_hub import hf_hub_download, snapshot_download

    if fmt == "gguf":
        if not quant_file:
            raise ValueError("--file <quant.gguf> is required when downloading a GGUF from HuggingFace")
        parts = expand_split_gguf_filenames(quant_file)
        paths = [
            Path(hf_hub_download(repo_id=quant, filename=part, revision=commit_sha))
            for part in parts
        ]
        return paths[0]
    if fmt == "exl3":
        return Path(snapshot_download(repo_id=quant, revision=commit_sha))
    raise ValueError(f"Unsupported local artifact download format: {fmt!r}")


def _auto_measure_footprint(
    *,
    quant: str,
    fmt: str,
    commit_sha: str,
    quant_file: str,
    local_path: Path | None,
) -> dict[str, Any]:
    """Auto-measure disk_size_gib / effective_bpw / routed_bpw from local or HF headers when omitted."""
    try:
        from . import inspect_quant as iq
    except Exception:
        import inspect_quant as iq  # type: ignore

    if local_path is not None and local_path.exists():
        files = iq.local_files(local_path)
        rep = iq._inspect(files, str(local_path), None, quant_file or None, None)
    else:
        rep = iq.inspect_hf_repo(quant, revision=commit_sha, variant=quant_file or None)
    return rep if isinstance(rep, dict) else {}


def run_exact_full_standard_cli(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `quantmark eval --suite full_standard ...`."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="full_standard", choices=("full_standard",), help="Evaluation suite")
    ap.add_argument("--model", required=True, help="Model family key (e.g. qwen4) or base teacher HF repo")
    ap.add_argument("--quant", required=True, help="Quant HF repo ID (owner/repo)")
    ap.add_argument("--quant-format", default="", help="Quant weight format (e.g. gguf, exl3, nvfp4, fp8, mxfp4, awq, int4)")
    ap.add_argument("--format", default="", help="Optional backend/format alias (gguf, exl3, hf)")
    ap.add_argument("--file", default="", help="Quant filename/variant inside --quant repo")
    ap.add_argument("--local-path", type=Path, default=None, help="Optional local path to quant weights")
    ap.add_argument("--commit-sha", default="", help="Exact 40-hex HF commit SHA (auto-resolved if omitted)")
    ap.add_argument("--file-sha256", default="", help="Optional SHA-256 of the quant weight file")
    ap.add_argument("--provider", default="", help="Provider label (auto-inferred if omitted)")
    ap.add_argument("--display-label", default="", help="Display label on leaderboard")
    ap.add_argument("--disk-size-gib", type=float, default=None, help="Quant weight size on disk (GiB; auto-measured if omitted)")
    ap.add_argument("--gpu-vram-gib", type=float, default=None, help="GPU-resident weight footprint (GiB)")
    ap.add_argument("--ram-offload-gib", type=float, default=None, help="Host RAM offloaded footprint (GiB)")
    ap.add_argument("--offload-note", default="", help="Short note describing host-RAM offload")
    ap.add_argument("--mtp-excluded-gib", type=float, default=None)
    ap.add_argument("--visual-excluded-gib", type=float, default=None)
    ap.add_argument("--container-overhead-gib", type=float, default=None)
    ap.add_argument("--effective-bpw", type=float, default=None)
    ap.add_argument("--routed-bpw", type=float, default=None)
    ap.add_argument("--hardware", default="local-gpu", help="GPU/system descriptor")
    ap.add_argument("--submitter", default="community", help="GitHub/HF handle of submitter")
    ap.add_argument("--teacher-pack", type=Path, default=None, help="Local exact full_standard teacher pack dir")
    ap.add_argument("--teacher-pack-repo", default=DEFAULT_TEACHER_PACK_REPO, help="HF dataset repo for teacher packs")
    ap.add_argument("--device", default="auto", help="Device for HF/EXL3 backend (default: auto)")
    ap.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers for GGUF backend (-1 = all)")
    ap.add_argument("--chunk-size", type=int, default=256, help="Token chunk size for exact full-vocab KL")
    ap.add_argument("--out", type=Path, required=True, help="Output v1.1 submission JSON path")
    args = ap.parse_args(argv)

    raw_fmt = (args.quant_format or args.format or "").strip().lower()
    if not raw_fmt:
        ap.error("Specify --quant-format (e.g. gguf, exl3, nvfp4, fp8) or --format (gguf, exl3, hf)")
    fmt_in = "gguf" if raw_fmt == "gguf" else ("exl3" if raw_fmt == "exl3" else "hf")
    if args.format and args.format.strip().lower() in ("gguf", "exl3", "hf"):
        fmt_in = args.format.strip().lower()
    if fmt_in == "hf" and not args.quant_format.strip():
        ap.error("--quant-format (e.g. fp8, nvfp4, mxfp4, awq, int4) is required when using --format hf")

    fam_key = resolve_family_key(args.model)
    commit_sha = resolve_pinned_commit_sha(args.quant, args.commit_sha)

    disk_gib = args.disk_size_gib
    eff_bpw = args.effective_bpw
    routed_bpw = args.routed_bpw
    if disk_gib is None:
        rep = _auto_measure_footprint(
            quant=args.quant,
            fmt=fmt_in,
            commit_sha=commit_sha,
            quant_file=args.file,
            local_path=args.local_path,
        )
        if rep.get("disk_bytes"):
            disk_gib = float(rep["disk_bytes"]) / float(1 << 30)
        if eff_bpw is None and rep.get("effective_bpw") is not None:
            eff_bpw = float(rep["effective_bpw"])
        if routed_bpw is None and rep.get("routed_bpw") is not None:
            routed_bpw = float(rep["routed_bpw"])
    if disk_gib is None:
        ap.error("Could not auto-measure disk size; pass --disk-size-gib <GiB>")

    pack_dir = ensure_public_exact_teacher_pack(
        family=fam_key,
        teacher_pack_dir=args.teacher_pack,
        hf_repo=args.teacher_pack_repo,
    )
    manifest, rows, tokens, mask, t_hidden, t_lm_head = tp.load_public_exact_teacher_pack(pack_dir)

    if fmt_in == "hf":
        model_src = str(args.local_path) if args.local_path else args.quant
        row_fn, close_fn = make_hf_row_logit_fn(
            model_src,
            revision=None if args.local_path else commit_sha,
            device=args.device,
        )
        runner_name = "quantmark_exact_hf_v1_1"
    elif fmt_in == "gguf":
        artifact = resolve_local_or_hf_quant_artifact(
            quant=args.quant,
            fmt="gguf",
            commit_sha=commit_sha,
            quant_file=args.file,
            local_path=args.local_path,
        )
        row_fn, close_fn = make_gguf_row_logit_fn(
            artifact,
            n_gpu_layers=args.n_gpu_layers,
            n_ctx=int(tokens.shape[1]),
        )
        runner_name = "quantmark_exact_gguf_v1_1"
    elif fmt_in == "exl3":
        artifact = resolve_local_or_hf_quant_artifact(
            quant=args.quant,
            fmt="exl3",
            commit_sha=commit_sha,
            quant_file=args.file,
            local_path=args.local_path,
        )
        row_fn, close_fn = make_exl3_row_logit_fn(artifact, device=args.device)
        runner_name = "quantmark_exact_exl3_v1_1"
    else:
        raise ValueError(f"Unsupported format: {fmt_in!r}")

    try:
        receipts = score_rows_exact_with_logit_fn(
            manifest=manifest,
            rows=rows,
            tokens=tokens,
            mask=mask,
            teacher_hidden=t_hidden,
            teacher_lm_head=t_lm_head,
            row_logit_fn=row_fn,
            chunk_size=args.chunk_size,
        )
    finally:
        close_fn()

    lb_fmt = (args.quant_format or fmt_in).strip().lower()
    label = args.display_label or f"{args.quant.split('/')[-1]} {args.file}".strip()
    prov = args.provider or bl.infer_provider(f"{args.quant} {label}", lb_fmt, hf_repo=args.quant)
    slug = f"{fam_key}-{prov}-{args.file or args.quant.split('/')[-1]}"

    payload = build_v1_1_submission_payload(
        manifest=manifest,
        model_family=fam_key,
        slug=slug,
        display_label=label,
        provider=prov,
        fmt=lb_fmt,
        hf_repo=args.quant,
        commit_sha=commit_sha,
        quant_file=args.file,
        file_sha256=args.file_sha256,
        disk_size_gib=disk_gib,
        effective_bpw=eff_bpw,
        routed_bpw=routed_bpw,
        runner=runner_name,
        hardware=args.hardware,
        submitter=args.submitter,
        row_receipts=receipts,
        gpu_vram_gib=args.gpu_vram_gib,
        ram_offload_gib=args.ram_offload_gib,
        offload_note=args.offload_note or None,
        mtp_excluded_gib=args.mtp_excluded_gib,
        visual_excluded_gib=args.visual_excluded_gib,
        container_overhead_gib=args.container_overhead_gib,
        suite_complete=False,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"EXACT FULL_STANDARD SUBMISSION WRITTEN | {args.out} | rows={len(receipts)} "
        f"kl={payload['macro_all_kl']:.5f} fid={payload['fidelity_pct']:.2f}% "
        f"top1={100.0 * payload['top1_match_rate']:.2f}% digest={payload['run_digest_sha256'][:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_exact_full_standard_cli())
