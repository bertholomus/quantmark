#!/usr/bin/env python3
"""One-command exact full-vocabulary QuantMark `full_standard` evaluator.

Evaluates a pinned HuggingFace or local quantized checkpoint (GGUF, EXL3, UTQ, or HF/transformers)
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
            sel = logits.index_select(0, pos_t).detach()
            # Apple Silicon MPS does not support IEEE-754 FP64 required by exact log_softmax KL.
            if sel.device.type == "mps":
                sel = sel.to(device="cpu")
            return sel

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


_UTQ_OFFLOAD_NAME_RE = re.compile(
    r"(?:^|[._])(?:ngram_embedding|engram(?:_embedding|_tables?))(?:$|[._])"
)
_UTQ_VISUAL_COMPONENTS: frozenset[str] = frozenset({
    "visual", "vision", "vision_tower", "vision_model", "aligner",
    "mm_projector", "multi_modal_projector", "embed_vision",
})
_UTQ_MTP_RE = re.compile(r"(?:^|\.)mtp(?:\.|_|$)")
_UTQ_SPLIT_EXPERT_RE = re.compile(
    r"^(?P<pfx>.+\.experts)\.(?P<idx>\d+)\.(?P<leaf>(?:gate_proj|up_proj|down_proj|w1|w2|w3)\.weight)$"
)


def _is_utq_offload_name(name: str) -> bool:
    return bool(_UTQ_OFFLOAD_NAME_RE.search(name))


def _is_utq_optional_non_decoder_key(name: str) -> bool:
    low = name.lower()
    if any(part in _UTQ_VISUAL_COMPONENTS for part in low.split(".")):
        return True
    return bool(_UTQ_MTP_RE.search(low))


def _strip_quantization_config(cfg: Any) -> None:
    """Remove quantization_config so transformers builds a clean BF16 dequant_ref skeleton."""
    for obj in (cfg, getattr(cfg, "text_config", None)):
        if obj is None:
            continue
        if hasattr(obj, "quantization_config"):
            try:
                delattr(obj, "quantization_config")
            except Exception:
                try:
                    setattr(obj, "quantization_config", None)
                except Exception:
                    pass
        if isinstance(getattr(obj, "__dict__", None), dict):
            obj.__dict__.pop("quantization_config", None)


def _resolve_utq_config_dir(ckpt_dir: Path, variant: str | None = None) -> Path:
    """Resolve the directory holding `config.json` for a UTQ checkpoint or subfolder variant."""
    if __package__:
        from .inspect_quant import local_files
        from .loaders.utq_adapter import (
            _check_safe_rel_path,
            _selected_shards_and_index,
            _variant_config_dirs,
        )
    else:
        from inspect_quant import local_files  # type: ignore
        from loaders.utq_adapter import (  # type: ignore
            _check_safe_rel_path,
            _selected_shards_and_index,
            _variant_config_dirs,
        )

    root = Path(ckpt_dir)
    root_res = root.resolve()

    def _safe_cfg_dir(d: Path) -> Path | None:
        if not d.is_dir():
            return None
        d_res = d.resolve()
        if d_res != root_res and not d_res.is_relative_to(root_res):
            raise ValueError(f"UTQ variant directory escapes checkpoint root: {d}")
        cfg_file = d / "config.json"
        if not cfg_file.is_file():
            return None
        rel_cfg = str(cfg_file.relative_to(root))
        _check_safe_rel_path(root, rel_cfg, f"config {rel_cfg!r}")
        return d

    v = ""
    vp = Path(".")
    if variant:
        v = str(variant).strip().replace("\\", "/")
        vp = Path(v)
        if vp.is_absolute() or ".." in vp.parts:
            raise ValueError(f"Unsafe UTQ variant path: {variant!r}")
        if v and vp != Path("."):
            cand = root / vp
            if cand.is_symlink() or cand.is_dir():
                c_res = cand.resolve()
                if c_res != root_res and not c_res.is_relative_to(root_res):
                    raise ValueError(f"UTQ variant directory escapes checkpoint root: {variant!r}")
            elif cand.parent != root and (cand.parent.is_symlink() or cand.parent.is_dir()):
                p_res = cand.parent.resolve()
                if p_res != root_res and not p_res.is_relative_to(root_res):
                    raise ValueError(f"UTQ variant directory escapes checkpoint root: {variant!r}")

    if root.is_dir():
        files = local_files(root)
        sel_shards, sel_index = _selected_shards_and_index(
            root, files, variant, check_index_path=True
        )
        if sel_shards or sel_index is not None:
            for d in _variant_config_dirs(root, sel_shards, sel_index):
                hit = _safe_cfg_dir(d)
                if hit is not None:
                    return hit

    if v and vp != Path("."):
        cand = root / vp
        start_dir: Path | None = None
        if cand != root and cand.is_dir():
            start_dir = cand
        elif cand.parent != root and cand.parent.is_dir():
            start_dir = cand.parent
        if start_dir is not None:
            cur = start_dir
            while cur != root and cur.parent != cur:
                hit = _safe_cfg_dir(cur)
                if hit is not None:
                    return hit
                cur = cur.parent

    hit = _safe_cfg_dir(root)
    if hit is not None:
        return hit
    return root


def _build_empty_utq_skeleton(
    ckpt_dir: Path,
    *,
    variant: str | None = None,
    dtype: Any,
    trust_remote_code: bool = False,
) -> Any:
    """Construct an unquantized `meta`-device transformers skeleton for a UTQ checkpoint."""
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg_dir = _resolve_utq_config_dir(ckpt_dir, variant=variant)
    cfg = AutoConfig.from_pretrained(str(cfg_dir), trust_remote_code=trust_remote_code)
    _strip_quantization_config(cfg)
    for obj in (cfg, getattr(cfg, "text_config", None)):
        if obj is not None:
            if hasattr(obj, "dtype"):
                try:
                    obj.dtype = dtype
                except Exception:
                    pass
            else:
                try:
                    obj.torch_dtype = dtype
                except Exception:
                    pass

    archs = list(getattr(cfg, "architectures", []) or [])
    has_text_cfg = getattr(cfg, "text_config", None) is not None and hasattr(cfg, "get_text_config")

    with torch.device("meta"):
        if has_text_cfg:
            try:
                return AutoModelForCausalLM.from_config(
                    cfg.get_text_config(), trust_remote_code=trust_remote_code
                )
            except (ValueError, KeyError):
                pass
            if hasattr(cfg, "language_model_only"):
                cfg.language_model_only = True
            for cls_name in archs:
                cls = getattr(transformers, cls_name, None)
                if cls is None and cls_name == "Qwen4MoeForConditionalGeneration":
                    cls = getattr(transformers, "Qwen4ExpForConditionalGeneration", None)
                if cls is not None:
                    return cls(cfg)
            auto_it = getattr(transformers, "AutoModelForImageTextToText", None)
            if auto_it is not None:
                return auto_it.from_config(cfg, trust_remote_code=trust_remote_code)

        try:
            return AutoModelForCausalLM.from_config(cfg, trust_remote_code=trust_remote_code)
        except (ValueError, KeyError):
            for cls_name in archs:
                cls = getattr(transformers, cls_name, None)
                if cls is not None:
                    return cls(cfg)
            raise


_MLX_SWITCH_EXPERT_RE = re.compile(r"^(?P<pfx>.+\.experts)\.(?P<leaf>gate_up_proj|down_proj)$")


def _utq_key_candidates(skel_key: str) -> list[str]:
    """Generate ordered UTQ logical tensor key candidates for a skeleton parameter/buffer."""
    cands: list[str] = []

    def _add(k: str) -> None:
        if k and k not in cands:
            cands.append(k)

    _add(skel_key)
    if skel_key.startswith("model.language_model."):
        rest = skel_key[len("model.language_model."):]
        _add(f"model.{rest}")
        _add(f"language_model.model.{rest}")
        _add(f"language_model.{rest}")
        _add(rest)
    elif skel_key.startswith("language_model.model."):
        rest = skel_key[len("language_model.model."):]
        _add(f"model.{rest}")
        _add(f"model.language_model.{rest}")
        _add(f"language_model.{rest}")
        _add(rest)
    elif skel_key.startswith("language_model."):
        rest = skel_key[len("language_model."):]
        _add(rest)
        _add(f"model.{rest}")
        _add(f"model.language_model.{rest}")
        _add(f"language_model.model.{rest}")
    elif skel_key.startswith("model."):
        rest = skel_key[len("model."):]
        _add(f"model.language_model.{rest}")
        _add(f"language_model.model.{rest}")
        _add(f"language_model.{rest}")
        _add(rest)
    else:
        _add(f"language_model.{skel_key}")
        _add(f"model.{skel_key}")
        _add(f"model.language_model.{skel_key}")

    for base in list(cands):
        if base.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            _add(f"{base}.weight")
        elif base.endswith((".experts.gate_up_proj.weight", ".experts.down_proj.weight")):
            _add(base[: -len(".weight")])
    return cands


def _set_submodule_tensor(
    model: Any,
    full_name: str,
    tensor: Any,
    *,
    is_param: bool,
    persistent: bool = True,
) -> None:
    """Assign a materialized tensor directly onto its owning submodule."""
    import torch

    parts = full_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]
    if is_param:
        param = torch.nn.Parameter(tensor, requires_grad=False)
        param._is_hf_initialized = True
        parent._parameters[leaf] = param
    else:
        tensor._is_hf_initialized = True
        parent.register_buffer(leaf, tensor, persistent=persistent)


def _collect_utq_offload_leaf_modules(model: Any) -> set[str]:
    """Return leaf parameter-owning submodule names for host-RAM offloaded PLE/Engram tables."""
    leaves: set[str] = set()
    for mname, mod in model.named_modules():
        if not mname or _is_utq_optional_non_decoder_key(mname):
            continue
        if list(mod.children()) or not list(mod.parameters(recurse=False)):
            continue
        if _is_utq_offload_name(mname):
            leaves.add(mname)
    return leaves


def _get_parent_and_attr(model: Any, full_name: str) -> tuple[Any, str]:
    parts = full_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _install_cpu_offload_hooks(model: Any, cpu_offload_leaves: set[str]) -> None:
    """Keep CPU-resident PLE/Engram tables on CPU during forward (zero weight copy to GPU)."""
    import torch

    if not cpu_offload_leaves:
        return
    mod_map = dict(model.named_modules())
    for leaf_name in sorted(cpu_offload_leaves):
        mod = mod_map.get(leaf_name)
        if mod is None or getattr(mod, "_utq_cpu_offload_hooked", False):
            continue

        def _pre(m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
            orig_dev = None
            new_args = []
            for a in args:
                if isinstance(a, torch.Tensor):
                    if orig_dev is None:
                        orig_dev = a.device
                    new_args.append(a.to(device="cpu") if a.device.type != "cpu" else a)
                else:
                    new_args.append(a)
            new_kwargs = {}
            for k, v in kwargs.items():
                if isinstance(v, torch.Tensor):
                    if orig_dev is None:
                        orig_dev = v.device
                    new_kwargs[k] = v.to(device="cpu") if v.device.type != "cpu" else v
                else:
                    new_kwargs[k] = v
            m._utq_orig_in_dev = orig_dev
            return tuple(new_args), new_kwargs

        def _post(m: Any, _args: tuple[Any, ...], output: Any):
            orig_dev = getattr(m, "_utq_orig_in_dev", None)
            if orig_dev is not None and orig_dev.type != "cpu" and isinstance(output, torch.Tensor):
                return output.to(device=orig_dev)
            return output

        mod.register_forward_pre_hook(_pre, with_kwargs=True)
        mod.register_forward_hook(_post)
        mod._utq_cpu_offload_hooked = True


def _plan_utq_auto_device_map(
    model: Any,
    *,
    dtype: Any,
    free_vram_by_gpu: dict[int, int] | None = None,
    headroom_fraction: float = 0.88,
) -> tuple[dict[str, int | str] | None, set[str]]:
    """Plan `device='auto'` placement for a BF16 UTQ skeleton.

    Returns ``(device_map, cpu_offload_leaves)``:
    - ``(None, set())`` when all weights fit cleanly on GPU 0 (or no CUDA GPUs exist).
    - ``(None, cpu_offload_leaves)`` when decoder weights fit on GPU 0 with PLE/Engram tables
      pinned directly on CPU (no accelerate offload hooks, zero per-forward GPU weight copy).
    - ``(multi_gpu_device_map, cpu_offload_leaves)`` when decoder weights fit across multiple
      CUDA GPUs with PLE/Engram tables kept on CPU outside accelerate's device_map.
    Raises ``RuntimeError`` if decoder-only BF16 weights exceed usable VRAM across all GPUs.
    """
    import torch

    if free_vram_by_gpu is None:
        if not torch.cuda.is_available():
            return None, set()
        free_vram_by_gpu = {
            i: int(torch.cuda.mem_get_info(i)[0]) for i in range(torch.cuda.device_count())
        }
    if not free_vram_by_gpu:
        return None, set()

    itemsize = int(torch.empty((), dtype=dtype).element_size())
    offload_leaves = _collect_utq_offload_leaf_modules(model)
    total_bytes = 0
    offload_bytes = 0

    for pname, param in model.named_parameters():
        if _is_utq_optional_non_decoder_key(pname):
            continue
        nbytes = int(param.numel()) * itemsize
        total_bytes += nbytes
        if _is_utq_offload_name(pname) or any(
            pname == op or pname.startswith(f"{op}.") for op in offload_leaves
        ):
            offload_bytes += nbytes

    decoder_only_bytes = total_bytes - offload_bytes
    gpu_ids = sorted(free_vram_by_gpu)
    budgets = {i: int(float(free_vram_by_gpu[i]) * float(headroom_fraction)) for i in gpu_ids}
    if total_bytes <= budgets[gpu_ids[0]]:
        return None, set()

    if offload_leaves and decoder_only_bytes <= budgets[gpu_ids[0]]:
        return None, offload_leaves

    total_budget = sum(budgets.values())
    if len(gpu_ids) <= 1 or decoder_only_bytes > total_budget:
        raise RuntimeError(
            f"Dequantized UTQ decoder ({decoder_only_bytes / (1 << 30):.2f} GiB BF16"
            + (f", excluding {offload_bytes / (1 << 30):.2f} GiB CPU-offloaded PLE/Engram" if offload_bytes else "")
            + f") exceeds usable GPU VRAM ({total_budget / (1 << 30):.2f} GiB across {len(gpu_ids)} GPU(s)). "
            "Pass `--device cpu` or run on a host with more GPU VRAM."
        )

    try:
        from accelerate import infer_auto_device_map  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"Dequantized UTQ decoder ({decoder_only_bytes / (1 << 30):.2f} GiB) requires multi-GPU sharding "
            f"across {len(gpu_ids)} GPUs. Install `accelerate` or pass `--device cpu`."
        ) from exc

    # Temporarily swap offload leaf modules with empty placeholders so infer_auto_device_map
    # allocates GPU budgets strictly for decoder layers and never charges PLE/Engram to GPU 0.
    saved_leaves: dict[str, tuple[Any, str, Any]] = {}
    for leaf_name in sorted(offload_leaves):
        parent, attr = _get_parent_and_attr(model, leaf_name)
        saved_leaves[leaf_name] = (parent, attr, getattr(parent, attr))
        setattr(parent, attr, torch.nn.Module())
    try:
        no_split = list(getattr(model, "_no_split_modules", []) or [])
        max_memory: dict[int | str, int] = {i: budgets[i] for i in gpu_ids}
        max_memory["cpu"] = 1 << 40
        inferred = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split,
            dtype=dtype,
        )
    finally:
        for _leaf_name, (parent, attr, orig_mod) in saved_leaves.items():
            setattr(parent, attr, orig_mod)

    if any(v == "cpu" or v == "disk" for v in inferred.values()):
        raise RuntimeError(
            f"Dequantized UTQ decoder ({decoder_only_bytes / (1 << 30):.2f} GiB) could not fit cleanly across "
            f"{len(gpu_ids)} GPU(s) without CPU layer offload. Pass `--device cpu` or use larger GPUs."
        )
    for op in offload_leaves:
        for k in list(inferred):
            if k == op or k.startswith(f"{op}."):
                inferred.pop(k, None)
    return inferred, offload_leaves


def _resolve_device_for_key(
    key: str,
    *,
    device_map: dict[str, int | str] | None,
    default_device: Any,
) -> Any:
    import torch

    if not device_map:
        return default_device
    best_len = -1
    best_dev: int | str | None = None
    for pfx, dev in device_map.items():
        if pfx == "" or key == pfx or key.startswith(f"{pfx}."):
            if len(pfx) > best_len:
                best_len = len(pfx)
                best_dev = dev
    if best_dev is None:
        return default_device
    if isinstance(best_dev, int):
        return torch.device(f"cuda:{best_dev}")
    return torch.device(str(best_dev))


def _reinit_meta_non_persistent_buffers(
    model: Any,
    *,
    device_map: dict[str, int | str] | None,
    default_device: Any,
) -> None:
    """Materialize and reinitialize non-persistent meta buffers (e.g. rotary_emb.inv_freq)."""
    import torch

    for mod_name, mod in model.named_modules():
        non_pers = set(getattr(mod, "_non_persistent_buffers_set", ()) or ())
        meta_bufs = [
            (bname, buf)
            for bname, buf in mod.named_buffers(recurse=False)
            if buf.device.type == "meta" and bname in non_pers
        ]
        if not meta_bufs:
            continue
        full_first = f"{mod_name}.{meta_bufs[0][0]}" if mod_name else meta_bufs[0][0]
        target_dev = _resolve_device_for_key(
            full_first, device_map=device_map, default_device=default_device
        )
        # Allocate on CPU first with NaN sentinel so we can verify _init_weights actually initialized it.
        for bname, buf in meta_bufs:
            if buf.is_floating_point() or buf.is_complex():
                fill = torch.full(buf.shape, float("nan"), dtype=buf.dtype, device="cpu")
            else:
                fill = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")
            mod.register_buffer(bname, fill, persistent=False)
        if hasattr(model, "_init_weights"):
            model._init_weights(mod)
        # Fallback for transformers v4 RotaryEmbedding / helper modules whose buffers are only built in __init__.
        needs_fallback = any(
            (not (getattr(mod, bname).is_floating_point() or getattr(mod, bname).is_complex()))
            or bool(torch.isnan(getattr(mod, bname)).any())
            for bname, _ in meta_bufs
        )
        if needs_fallback and hasattr(mod, "config") and not list(mod.parameters(recurse=False)):
            try:
                fresh = type(mod)(mod.config)
            except TypeError:
                fresh = None
            if fresh is not None:
                for bname, _ in meta_bufs:
                    if hasattr(fresh, bname):
                        mod.register_buffer(bname, getattr(fresh, bname).to(device="cpu"), persistent=False)
        uninit = []
        for bname, _ in meta_bufs:
            cur = getattr(mod, bname, None)
            if (
                cur is None
                or cur.device.type == "meta"
                or ((cur.is_floating_point() or cur.is_complex()) and bool(torch.isnan(cur).any()))
            ):
                uninit.append(f"{mod_name}.{bname}" if mod_name else bname)
        if uninit:
            raise ValueError(
                f"UTQ skeleton has uninitialized non-persistent buffer(s) after reinitialization: {uninit!r}"
            )
        for bname, _ in meta_bufs:
            cur = getattr(mod, bname)
            if cur.device != target_dev:
                mod.register_buffer(bname, cur.to(device=target_dev), persistent=False)


def _materialize_utq_adapter_into_skeleton(
    model: Any,
    adapter: Any,
    *,
    dtype: Any,
    device_map: dict[str, int | str] | None,
    default_device: Any,
    cpu_offload_leaves: set[str] | None = None,
    decoder_only: bool = False,
) -> set[str]:
    """Populate a `meta` skeleton directly from a `QuantAdapter` (`dequant_ref_only`), fail-closed.

    ``decoder_only`` leaves vision / MTP modules unloaded (they are dropped in step 4). MLX stores vision
    convolutions channels-last, so their shapes need not match the transformers skeleton.
    """
    import torch

    adapter_keys = set(adapter.list_tensors())
    consumed_adapter_keys: set[str] = set()
    split_3d_cache: dict[str, torch.Tensor] = {}
    split_3d_layer_pfx: str | None = None
    active_cpu_leaves: set[str] = set(cpu_offload_leaves or ())
    # Index row-sharded embedding tables (e.g. Qwen4 PLE: <stem>.shard_0.weight .. .shard_127.weight)
    sharded_tables: dict[str, list[tuple[int, str]]] = {}
    _shard_rx = re.compile(r"^(?P<stem>.+)\.shard_(?P<idx>\d+)(?P<suf>\.weight)?$")
    for ak in adapter_keys:
        sm = _shard_rx.match(ak)
        if sm is not None:
            stem = sm.group("stem")
            sharded_tables.setdefault(f"{stem}.weight", []).append((int(sm.group("idx")), ak))

    def _find_adapter_tensor(
        skel_key: str,
        target_dev: Any,
        meta_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor | None:
        nonlocal split_3d_layer_pfx
        for cand in _utq_key_candidates(skel_key):
            if cand in adapter_keys:
                consumed_adapter_keys.add(cand)
                return adapter.load_tensor(cand, device=target_dev, dtype=dtype)
        for cand in _utq_key_candidates(skel_key):
            shards = sharded_tables.get(cand)
            if shards:
                ordered = sorted(shards, key=lambda x: x[0])
                idxs = [i for i, _ in ordered]
                if idxs != list(range(len(ordered))):
                    raise ValueError(
                        f"UTQ sharded table {cand!r} has non-contiguous shard indices: {idxs[:10]!r}"
                    )
                if meta_shape is not None and len(meta_shape) >= 1:
                    out = torch.empty(meta_shape, device=target_dev, dtype=dtype)
                    row_off = 0
                    for _i, sk in ordered:
                        consumed_adapter_keys.add(sk)
                        part = adapter.load_tensor(sk, device=target_dev, dtype=dtype)
                        n_r = int(part.shape[0])
                        if tuple(part.shape[1:]) != tuple(meta_shape[1:]) or row_off + n_r > int(meta_shape[0]):
                            raise ValueError(
                                f"UTQ sharded table {cand!r} shard {sk!r} shape {tuple(part.shape)} "
                                f"does not fit expected {meta_shape} at row offset {row_off}"
                            )
                        out[row_off : row_off + n_r].copy_(part)
                        row_off += n_r
                        del part
                    if row_off != int(meta_shape[0]):
                        raise ValueError(
                            f"UTQ sharded table {cand!r} assembled {row_off} rows != expected {meta_shape[0]}"
                        )
                    return out
                parts = []
                for _i, sk in ordered:
                    consumed_adapter_keys.add(sk)
                    parts.append(adapter.load_tensor(sk, device=target_dev, dtype=dtype))
                return torch.cat(parts, dim=0)
        # MLX stacks experts as `experts.switch_glu.{gate,up,down}_proj` [E, out, in]; the skeleton fuses gate + up.
        m = _MLX_SWITCH_EXPERT_RE.match(skel_key)
        if m is not None:
            leaves = ("gate_proj", "up_proj") if m.group("leaf") == "gate_up_proj" else ("down_proj",)
            for cand in _utq_key_candidates(m.group("pfx")):
                keys = [f"{cand}.switch_glu.{leaf}.weight" for leaf in leaves]
                if all(k in adapter_keys for k in keys):
                    consumed_adapter_keys.update(keys)
                    parts = [adapter.load_tensor(k, device=target_dev, dtype=dtype) for k in keys]
                    if len(parts) == 1:
                        return parts[0]
                    if parts[0].ndim != 3 or parts[0].shape != parts[1].shape:
                        raise ValueError(
                            f"MLX expert gate/up shapes do not fuse for {skel_key!r}: "
                            f"{tuple(parts[0].shape)} vs {tuple(parts[1].shape)}"
                        )
                    return torch.cat(parts, dim=1)
        m = _UTQ_SPLIT_EXPERT_RE.match(skel_key)
        if m is not None:
            layer_pfx = m.group("pfx")
            parent_3d = f"{layer_pfx}.{m.group('leaf')}"
            idx = int(m.group("idx"))
            for cand in _utq_key_candidates(parent_3d):
                if cand in adapter_keys:
                    if split_3d_layer_pfx is not None and split_3d_layer_pfx != layer_pfx:
                        split_3d_cache.clear()
                    split_3d_layer_pfx = layer_pfx
                    if cand not in split_3d_cache:
                        split_3d_cache[cand] = adapter.load_tensor(cand, device="cpu", dtype=dtype)
                    consumed_adapter_keys.add(cand)
                    t3 = split_3d_cache[cand]
                    if t3.ndim == 3 and 0 <= idx < int(t3.shape[0]):
                        return t3[idx].to(device=target_dev).contiguous()
        return None

    itemsize = int(torch.empty((), dtype=dtype).element_size())
    explicitly_loaded_params: set[str] = set()

    def _in_cpu_leaves(key: str) -> bool:
        return any(key == leaf or key.startswith(f"{leaf}.") for leaf in active_cpu_leaves)

    # 1. Materialize every parameter (including tied names via remove_duplicate=False) and persistent buffer.
    for pname, meta_p in list(model.named_parameters(remove_duplicate=False)):
        if decoder_only and _is_utq_optional_non_decoder_key(pname):
            continue
        is_cpu_offload = _is_utq_optional_non_decoder_key(pname) or _in_cpu_leaves(pname)
        target_dev = (
            torch.device("cpu")
            if is_cpu_offload
            else _resolve_device_for_key(pname, device_map=device_map, default_device=default_device)
        )
        # Keep large host-offload tables (PLE/Engram > 1 GiB) on CPU on MPS to avoid Metal single-buffer caps.
        if target_dev.type == "mps" and _is_utq_offload_name(pname) and int(meta_p.numel()) * itemsize > (1 << 30):
            target_dev = torch.device("cpu")
            leaf_mod = pname.rsplit(".", 1)[0] if "." in pname else ""
            if leaf_mod:
                active_cpu_leaves.add(leaf_mod)
        t = _find_adapter_tensor(pname, target_dev, meta_shape=tuple(int(x) for x in meta_p.shape))
        if t is None:
            continue
        if tuple(t.shape) != tuple(meta_p.shape):
            raise ValueError(
                f"UTQ weight shape mismatch for {pname!r}: adapter returned {tuple(t.shape)}, "
                f"model expects {tuple(meta_p.shape)}"
            )
        _set_submodule_tensor(model, pname, t, is_param=True)
        explicitly_loaded_params.add(pname)

    for bname, meta_b in list(model.named_buffers()):
        parts = bname.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        is_pers = parts[-1] not in set(getattr(parent, "_non_persistent_buffers_set", ()) or ())
        if not is_pers:
            continue
        if decoder_only and _is_utq_optional_non_decoder_key(bname):
            continue
        is_cpu_offload = _is_utq_optional_non_decoder_key(bname) or _in_cpu_leaves(bname)
        target_dev = (
            torch.device("cpu")
            if is_cpu_offload
            else _resolve_device_for_key(bname, device_map=device_map, default_device=default_device)
        )
        t = _find_adapter_tensor(bname, target_dev, meta_shape=tuple(int(x) for x in meta_b.shape))
        if t is None:
            continue
        if tuple(t.shape) != tuple(meta_b.shape):
            raise ValueError(
                f"UTQ buffer shape mismatch for {bname!r}: adapter returned {tuple(t.shape)}, "
                f"model expects {tuple(meta_b.shape)}"
            )
        _set_submodule_tensor(model, bname, t, is_param=False, persistent=True)

    split_3d_cache.clear()

    # 2. Tie shared weights (e.g. tied lm_head.weight <-> embed_tokens.weight) ONLY when a tied
    #    parameter was not explicitly provided in the checkpoint. If an explicit lm_head.weight was
    #    loaded on a tie_word_embeddings=True skeleton, disable re-tying so dispatch_model preserves it.
    has_explicit_lm_head = any(
        (p == "lm_head.weight" or p.endswith(".lm_head.weight"))
        and not _is_utq_optional_non_decoder_key(p)
        for p in explicitly_loaded_params
    )
    if has_explicit_lm_head:
        cfg_obj = getattr(model, "config", None)
        lm_mod = getattr(model, "language_model", None)
        inner_lm_mod = getattr(getattr(model, "model", None), "language_model", None)
        for obj in (
            cfg_obj,
            getattr(cfg_obj, "text_config", None) if cfg_obj is not None else None,
            getattr(lm_mod, "config", None) if lm_mod is not None else None,
            getattr(inner_lm_mod, "config", None) if inner_lm_mod is not None else None,
        ):
            if obj is not None and getattr(obj, "tie_word_embeddings", False):
                try:
                    obj.tie_word_embeddings = False
                except Exception:
                    pass
    has_meta_params = any(
        p.device.type == "meta" and not _is_utq_optional_non_decoder_key(n)
        for n, p in model.named_parameters(remove_duplicate=False)
    )
    if has_meta_params and hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except TypeError:
            model.tie_weights(missing_keys=None, recompute_mapping=False)

    # 3. Fail closed if ANY required decoder parameter/buffer remained on `meta` or if the checkpoint
    #    contains unmapped non-optional decoder tensors.
    missing_decoder: list[str] = []
    for pname, param in model.named_parameters(remove_duplicate=False):
        if param.device.type == "meta" and not _is_utq_optional_non_decoder_key(pname):
            missing_decoder.append(pname)
    for bname, buf in model.named_buffers():
        parts = bname.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        is_pers = parts[-1] not in set(getattr(parent, "_non_persistent_buffers_set", ()) or ())
        if is_pers and buf.device.type == "meta" and not _is_utq_optional_non_decoder_key(bname):
            missing_decoder.append(bname)
    if missing_decoder:
        raise ValueError(
            f"UTQ checkpoint missing {len(missing_decoder)} required decoder weight(s): "
            f"{missing_decoder[:10]!r}"
        )

    unmapped_decoder = sorted(
        k for k in (adapter_keys - consumed_adapter_keys)
        if not _is_utq_optional_non_decoder_key(k) and not k.startswith("__pad")
    )
    if unmapped_decoder:
        raise ValueError(
            f"UTQ checkpoint contains {len(unmapped_decoder)} unmapped decoder tensor(s): "
            f"{unmapped_decoder[:10]!r}"
        )

    # 4. Drop unused optional visual/MTP submodules still holding meta tensors so dispatch_model stays clean.
    for attr in tuple(_UTQ_VISUAL_COMPONENTS) + ("mtp",):
        for container in (model, getattr(model, "model", None)):
            if container is not None and hasattr(container, attr):
                sub = getattr(container, attr)
                if isinstance(sub, torch.nn.Module) and any(
                    t.device.type == "meta" for t in (*sub.parameters(), *sub.buffers())
                ):
                    setattr(container, attr, None)

    # 5. Materialize & reinitialize non-persistent meta buffers (e.g. rotary_emb.inv_freq).
    _reinit_meta_non_persistent_buffers(
        model, device_map=device_map, default_device=default_device
    )

    stray_meta = [
        n for n, t in (*model.named_parameters(remove_duplicate=False), *model.named_buffers())
        if t.device.type == "meta"
    ]
    if stray_meta:
        raise ValueError(f"UTQ model still has uninitialized meta tensor(s): {stray_meta[:10]!r}")
    return active_cpu_leaves


def _default_utq_device(device: str) -> Any:
    import torch

    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_utq_row_logit_fn(
    ckpt_dir: Path | str,
    *,
    variant: str | None = None,
    device: str = "auto",
    dtype_str: str = "bf16",
    trust_remote_code: bool = False,
    autopsy_out: dict[str, Any] | None = None,
    _adapter: Any = None,
    _skeleton: Any = None,
    _decoder_only: bool = False,
) -> tuple[Callable[[np.ndarray, np.ndarray], Any], Callable[[], None]]:
    """Build a `dequant_ref_only` full-vocab logit callable backed by `UTQAdapter`.

    Dequantizes `utq.v1` tensors directly into an in-memory BF16 `transformers` skeleton
    (zero temp-disk duplication, zero external `utq` runtime dependency).
    """
    import torch

    if __package__:
        from .loaders.utq_adapter import UTQAdapter
    else:
        from loaders.utq_adapter import UTQAdapter

    dtype_map: dict[str, Any] = {
        "auto": torch.bfloat16,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    req_dtype = dtype_map.get((dtype_str or "bf16").lower(), torch.bfloat16)
    ckpt_path = Path(ckpt_dir)

    model = (
        _skeleton
        if _skeleton is not None
        else _build_empty_utq_skeleton(
            ckpt_path, variant=variant, dtype=req_dtype, trust_remote_code=trust_remote_code
        )
    )
    skel_keys = set(model.state_dict().keys())
    wants_fused_moe = any(
        k.endswith(".experts.gate_up_proj") or k.endswith(".experts.gate_up_proj.weight")
        for k in skel_keys
    )

    device_map: dict[str, int | str] | None = None
    cpu_offload_leaves: set[str] = set()
    default_dev = _default_utq_device(device)
    if device == "auto":
        device_map, cpu_offload_leaves = _plan_utq_auto_device_map(model, dtype=req_dtype)

    owns_adapter = _adapter is None
    adapter = _adapter if _adapter is not None else UTQAdapter(ckpt_path, variant=variant, fuse_moe_experts=wants_fused_moe)
    try:
        if autopsy_out is not None:
            autopsy_out.clear()
            autopsy_out.update(adapter.autopsy())
        cpu_offload_leaves = _materialize_utq_adapter_into_skeleton(
            model,
            adapter,
            dtype=req_dtype,
            device_map=device_map,
            default_device=default_dev,
            cpu_offload_leaves=cpu_offload_leaves,
            decoder_only=_decoder_only,
        )
    finally:
        if owns_adapter:
            adapter.close()

    if device_map is not None:
        from accelerate import dispatch_model  # type: ignore

        # Detach CPU-resident PLE/Engram leaves around dispatch_model so accelerate never copies
        # them onto GPU 0 or installs per-forward CPU->GPU offload hooks on them.
        saved_leaves: dict[str, tuple[Any, str, Any]] = {}
        for leaf_name in sorted(cpu_offload_leaves):
            parent, attr = _get_parent_and_attr(model, leaf_name)
            saved_leaves[leaf_name] = (parent, attr, getattr(parent, attr))
            setattr(parent, attr, torch.nn.Module())
        try:
            model = dispatch_model(model, device_map=device_map)
        finally:
            for _leaf_name, (parent, attr, orig_mod) in saved_leaves.items():
                setattr(parent, attr, orig_mod)

    _install_cpu_offload_hooks(model, cpu_offload_leaves)

    model.eval()
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None and hasattr(emb, "weight"):
        in_dev = emb.weight.device
    else:
        in_dev = next(model.parameters()).device

    def _run(seq: np.ndarray, pos: np.ndarray):
        with torch.no_grad():
            ids = torch.as_tensor(seq, dtype=torch.long, device=in_dev).unsqueeze(0)
            out = model(input_ids=ids, use_cache=False)
            logits = out.logits[0]  # [S, V]
            pos_t = torch.as_tensor(pos, dtype=torch.long, device=logits.device)
            sel = logits.index_select(0, pos_t).detach()
            # Apple Silicon MPS does not support IEEE-754 FP64 required by exact log_softmax KL.
            if sel.device.type == "mps":
                sel = sel.to(device="cpu")
            return sel

    def _close():
        nonlocal model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _run, _close


def make_mlx_row_logit_fn(
    ckpt_dir: Path | str,
    *,
    variant: str | None = None,
    device: str = "auto",
) -> tuple[Callable[[np.ndarray, np.ndarray], Any], Callable[[], None]]:
    """Build a `dequant_ref_only` full-vocab logit callable for a local MLX folder (affine or TCQ).

    `MLXAdapter` dequantizes every tensor into the same BF16 `transformers` skeleton the UTQ path uses,
    so MLX itself is not needed. Vision and MTP weights are not loaded.
    """
    if __package__:
        from .loaders.mlx_adapter import MLXAdapter
    else:
        from loaders.mlx_adapter import MLXAdapter

    adapter = MLXAdapter(ckpt_dir, variant=variant)
    try:
        return make_utq_row_logit_fn(
            ckpt_dir, variant=variant, device=device, _adapter=adapter, _decoder_only=True
        )
    finally:
        adapter.close()


def _extract_utq_footprint(autopsy_report: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical QuantMark v1.1 footprint & BPW fields from `UTQAdapter.autopsy()`."""
    gib = float(1 << 30)
    out: dict[str, Any] = {}
    if autopsy_report.get("disk_bytes"):
        out["disk_size_gib"] = round(float(autopsy_report["disk_bytes"]) / gib, 4)
    if autopsy_report.get("gpu_vram_gib") is not None:
        out["gpu_vram_gib"] = round(float(autopsy_report["gpu_vram_gib"]), 4)
    if autopsy_report.get("ram_offload_gib") is not None:
        out["ram_offload_gib"] = round(float(autopsy_report["ram_offload_gib"]), 4)
    if autopsy_report.get("offload_note"):
        out["offload_note"] = str(autopsy_report["offload_note"])
    for k in ("mtp_excluded_gib", "visual_excluded_gib", "container_overhead_gib"):
        v = autopsy_report.get(k)
        if v is not None and round(float(v), 4) > 0.0:
            out[k] = round(float(v), 4)
    eff = autopsy_report.get("decoder_effective_bpw")
    if eff is None:
        eff = autopsy_report.get("effective_bpw")
    if eff is not None:
        out["effective_bpw"] = round(float(eff), 4)
    rb = autopsy_report.get("routed_bpw_payload")
    if rb is None:
        rb = autopsy_report.get("routed_bpw")
    if rb is not None:
        out["routed_bpw"] = round(float(rb), 4)
    return out


def _check_utq_footprint_against_submission(
    payload: dict[str, Any],
    autopsy_report: dict[str, Any],
    *,
    tol_gib: float = 0.15,
    tol_bpw: float = 0.05,
    min_disk_gib: float = 0.1,
) -> list[str]:
    """Compare submission footprint & BPW fields against a loaded UTQ checkpoint's autopsy."""
    def _finite_float(v: Any) -> float | None:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        f = float(v)
        return f if math.isfinite(f) else None

    fp = _extract_utq_footprint(autopsy_report)
    errs: list[str] = []

    for bpw_key in ("effective_bpw", "routed_bpw"):
        sub_v = payload.get(bpw_key)
        exp_v = fp.get(bpw_key)
        if sub_v is None:
            continue
        sub_f = _finite_float(sub_v)
        if sub_f is None:
            errs.append(f"UTQ footprint invalid {bpw_key}: {sub_v!r}")
            continue
        if exp_v is None:
            errs.append(
                f"UTQ footprint unsubstantiated {bpw_key}: submission={sub_f:.4f} bpw "
                f"but checkpoint autopsy has no {bpw_key}"
            )
            continue
        if abs(sub_f - float(exp_v)) > float(tol_bpw):
            errs.append(
                f"UTQ footprint mismatch on {bpw_key}: submission={sub_f:.4f} bpw vs "
                f"checkpoint autopsy={float(exp_v):.4f} bpw (tol={tol_bpw:.2f} bpw)"
            )

    exp_disk = fp.get("disk_size_gib")
    exp_ram = fp.get("ram_offload_gib")
    has_ram_offload = exp_ram is not None and float(exp_ram) > 0.0
    check_gib = (exp_disk is not None and float(exp_disk) >= float(min_disk_gib)) or has_ram_offload
    if not check_gib:
        return errs

    for key in ("disk_size_gib", "gpu_vram_gib", "ram_offload_gib"):
        sub_v = payload.get(key)
        exp_v = fp.get(key)
        if exp_v is None:
            continue
        if sub_v is None:
            if key == "disk_size_gib" or has_ram_offload:
                errs.append(
                    f"UTQ footprint missing required {key}: checkpoint autopsy reports {float(exp_v):.4f} GiB"
                    + (
                        f" (ram_offload_gib={float(exp_ram):.4f} GiB)"
                        if key != "disk_size_gib" and has_ram_offload
                        else ""
                    )
                )
            continue
        sub_f = _finite_float(sub_v)
        if sub_f is None:
            errs.append(f"UTQ footprint invalid {key}: {sub_v!r}")
            continue
        if abs(sub_f - float(exp_v)) > float(tol_gib):
            errs.append(
                f"UTQ footprint mismatch on {key}: submission={sub_f:.4f} GiB vs "
                f"checkpoint autopsy={float(exp_v):.4f} GiB (tol={tol_gib:.2f} GiB)"
            )
    return errs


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
    if fmt in ("exl3", "utq", "mlx"):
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
    ap.add_argument("--quant-format", default="", help="Quant weight format (e.g. gguf, exl3, utq, mlx, nvfp4, fp8, mxfp4, awq, int4)")
    ap.add_argument("--format", default="", help="Optional backend/format alias (gguf, exl3, utq, mlx, hf)")
    ap.add_argument("--file", default="", help="Quant filename/variant inside --quant repo")
    ap.add_argument("--local-path", type=Path, default=None, help="Optional local path to quant weights")
    ap.add_argument("--commit-sha", default="", help="Exact 40-hex HF commit SHA (auto-resolved if omitted)")
    ap.add_argument("--file-sha256", default="", help="Optional SHA-256 of the quant weight file")
    ap.add_argument("--provider", default="", help="Provider label (auto-inferred if omitted)")
    ap.add_argument("--display-label", default="", help="Display label on leaderboard")
    ap.add_argument("--disk-size-gib", type=float, default=None, help="Quant weight size on disk (GiB; auto-measured if omitted, required for mlx)")
    ap.add_argument("--gpu-vram-gib", type=float, default=None, help="GPU-resident weight footprint (GiB)")
    ap.add_argument("--ram-offload-gib", type=float, default=None, help="Host RAM offloaded footprint (GiB)")
    ap.add_argument("--offload-note", default="", help="Short note describing host-RAM offload")
    ap.add_argument("--mtp-excluded-gib", type=float, default=None)
    ap.add_argument("--visual-excluded-gib", type=float, default=None)
    ap.add_argument("--container-overhead-gib", type=float, default=None)
    ap.add_argument("--effective-bpw", type=float, default=None, help="Effective bits per weight (required for mlx)")
    ap.add_argument("--routed-bpw", type=float, default=None)
    ap.add_argument("--hardware", default="local-gpu", help="GPU/system descriptor")
    ap.add_argument("--submitter", default="community", help="GitHub/HF handle of submitter")
    ap.add_argument("--teacher-pack", type=Path, default=None, help="Local exact full_standard teacher pack dir")
    ap.add_argument("--teacher-pack-repo", default=DEFAULT_TEACHER_PACK_REPO, help="HF dataset repo for teacher packs")
    ap.add_argument("--device", default="auto", help="Device for HF/EXL3/UTQ/MLX backend (default: auto)")
    ap.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers for GGUF backend (-1 = all)")
    ap.add_argument("--chunk-size", type=int, default=256, help="Token chunk size for exact full-vocab KL")
    ap.add_argument("--out", type=Path, required=True, help="Output v1.1 submission JSON path")
    args = ap.parse_args(argv)

    raw_fmt = (args.quant_format or args.format or "").strip().lower()
    if not raw_fmt:
        ap.error("Specify --quant-format (e.g. gguf, exl3, utq, mlx, nvfp4, fp8) or --format (gguf, exl3, utq, mlx, hf)")
    fmt_in = raw_fmt if raw_fmt in ("gguf", "exl3", "utq", "mlx") else "hf"
    if args.format and args.format.strip().lower() in ("gguf", "exl3", "utq", "mlx", "hf"):
        fmt_in = args.format.strip().lower()
    if fmt_in == "hf" and not args.quant_format.strip():
        ap.error("--quant-format (e.g. fp8, nvfp4, mxfp4, awq, int4) is required when using --format hf")
    if "mlx" in (fmt_in, raw_fmt) and (args.disk_size_gib is None or args.effective_bpw is None):
        # The generic safetensors header report does not know MLX's packed uint32 weights and `.biases`.
        ap.error("MLX folders need explicit --disk-size-gib and --effective-bpw (no MLX footprint auto-measure yet)")

    fam_key = resolve_family_key(args.model)
    commit_sha = resolve_pinned_commit_sha(args.quant, args.commit_sha)

    disk_gib = args.disk_size_gib
    eff_bpw = args.effective_bpw
    routed_bpw = args.routed_bpw
    gpu_vram_gib = args.gpu_vram_gib
    ram_offload_gib = args.ram_offload_gib
    offload_note = args.offload_note or ""
    mtp_excluded_gib = args.mtp_excluded_gib
    visual_excluded_gib = args.visual_excluded_gib
    container_overhead_gib = args.container_overhead_gib

    utq_artifact: Path | None = None
    utq_skeleton: Any = None
    utq_adapter: Any = None
    if fmt_in == "utq":
        import torch

        if __package__:
            from .loaders.utq_adapter import UTQAdapter
        else:
            from loaders.utq_adapter import UTQAdapter

        utq_artifact = resolve_local_or_hf_quant_artifact(
            quant=args.quant,
            fmt="utq",
            commit_sha=commit_sha,
            quant_file=args.file,
            local_path=args.local_path,
        )
        utq_skeleton = _build_empty_utq_skeleton(
            utq_artifact, variant=args.file or None, dtype=torch.bfloat16
        )
        wants_fused_moe = any(
            k.endswith(".experts.gate_up_proj") or k.endswith(".experts.gate_up_proj.weight")
            for k in utq_skeleton.state_dict().keys()
        )
        utq_adapter = UTQAdapter(utq_artifact, variant=args.file or None, fuse_moe_experts=wants_fused_moe)
        fp = _extract_utq_footprint(utq_adapter.autopsy())
        if eff_bpw is None and "effective_bpw" in fp:
            eff_bpw = fp["effective_bpw"]
        if routed_bpw is None and "routed_bpw" in fp:
            routed_bpw = fp["routed_bpw"]
        # Auto-fill the conserved byte-split tuple together only when the caller did not override
        # disk/VRAM/RAM footprint fields explicitly (preventing mixed CLI + autopsy sums).
        no_fp_override = (
            args.disk_size_gib is None
            and args.gpu_vram_gib is None
            and args.ram_offload_gib is None
        )
        if no_fp_override:
            if "disk_size_gib" in fp:
                disk_gib = fp["disk_size_gib"]
            if "gpu_vram_gib" in fp:
                gpu_vram_gib = fp["gpu_vram_gib"]
            if "ram_offload_gib" in fp:
                ram_offload_gib = fp["ram_offload_gib"]
            if not offload_note and "offload_note" in fp:
                offload_note = str(fp["offload_note"])
            if mtp_excluded_gib is None and "mtp_excluded_gib" in fp:
                mtp_excluded_gib = fp["mtp_excluded_gib"]
            if visual_excluded_gib is None and "visual_excluded_gib" in fp:
                visual_excluded_gib = fp["visual_excluded_gib"]
            if container_overhead_gib is None and "container_overhead_gib" in fp:
                container_overhead_gib = fp["container_overhead_gib"]
    elif disk_gib is None:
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
        if utq_adapter is not None:
            utq_adapter.close()
        ap.error("Could not auto-measure disk size; pass --disk-size-gib <GiB>")

    pack_dir = ensure_public_exact_teacher_pack(
        family=fam_key,
        teacher_pack_dir=args.teacher_pack,
        hf_repo=args.teacher_pack_repo,
    )
    manifest, rows, tokens, mask, t_hidden, t_lm_head = tp.load_public_exact_teacher_pack(pack_dir)

    runner_name = {
        "hf": "quantmark_exact_hf_v1_1",
        "gguf": "quantmark_exact_gguf_v1_1",
        "exl3": "quantmark_exact_exl3_v1_1",
        "utq": "quantmark_exact_utq_v1_1",
        "mlx": "quantmark_exact_mlx_v1_1",
    }.get(fmt_in)
    if runner_name is None:
        if utq_adapter is not None:
            utq_adapter.close()
        raise ValueError(f"Unsupported format: {fmt_in!r}")

    lb_fmt = (args.quant_format or fmt_in).strip().lower()
    label = args.display_label or f"{args.quant.split('/')[-1]} {args.file}".strip()
    prov = args.provider or bl.infer_provider(f"{args.quant} {label}", lb_fmt, hf_repo=args.quant)
    slug = f"{fam_key}-{prov}-{args.file or args.quant.split('/')[-1]}"

    # Validate static submission fields upfront before loading weights or running scoring.
    probe_receipts = [
        {
            "row_id": str(r["row_id"]),
            "domain": str(r["domain"]),
            "slice": str(r["slice"]),
            "scored_tokens": int(r["scored_tokens"]),
            "row_kl": 0.0,
            "row_top1_pct": 100.0,
            "row_logit_hash": "0" * 64,
        }
        for r in rows
    ]
    probe_payload = build_v1_1_submission_payload(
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
        row_receipts=probe_receipts,
        gpu_vram_gib=gpu_vram_gib,
        ram_offload_gib=ram_offload_gib,
        offload_note=offload_note or None,
        mtp_excluded_gib=mtp_excluded_gib,
        visual_excluded_gib=visual_excluded_gib,
        container_overhead_gib=container_overhead_gib,
        suite_complete=False,
    )
    pre_errs = vs.validate_submission_dict(probe_payload, where=str(args.out), check_hf=False)
    if pre_errs:
        if utq_adapter is not None:
            utq_adapter.close()
        for e in pre_errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if fmt_in == "hf":
        model_src = str(args.local_path) if args.local_path else args.quant
        row_fn, close_fn = make_hf_row_logit_fn(
            model_src,
            revision=None if args.local_path else commit_sha,
            device=args.device,
        )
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
    elif fmt_in == "exl3":
        artifact = resolve_local_or_hf_quant_artifact(
            quant=args.quant,
            fmt="exl3",
            commit_sha=commit_sha,
            quant_file=args.file,
            local_path=args.local_path,
        )
        row_fn, close_fn = make_exl3_row_logit_fn(artifact, device=args.device)
    elif fmt_in == "mlx":
        artifact = resolve_local_or_hf_quant_artifact(
            quant=args.quant,
            fmt="mlx",
            commit_sha=commit_sha,
            quant_file=args.file,
            local_path=args.local_path,
        )
        row_fn, close_fn = make_mlx_row_logit_fn(artifact, variant=args.file or None, device=args.device)
    else:
        assert utq_artifact is not None and utq_adapter is not None
        try:
            row_fn, close_fn = make_utq_row_logit_fn(
                utq_artifact,
                variant=args.file or None,
                device=args.device,
                _adapter=utq_adapter,
                _skeleton=utq_skeleton,
            )
        finally:
            utq_adapter.close()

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
        gpu_vram_gib=gpu_vram_gib,
        ram_offload_gib=ram_offload_gib,
        offload_note=offload_note or None,
        mtp_excluded_gib=mtp_excluded_gib,
        visual_excluded_gib=visual_excluded_gib,
        container_overhead_gib=container_overhead_gib,
        suite_complete=False,
    )
    errs = vs.validate_submission_dict(payload, where=str(args.out), check_hf=False)
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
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
