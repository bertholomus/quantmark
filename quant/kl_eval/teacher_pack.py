#!/usr/bin/env python3
"""Export strictly PUBLIC-ONLY QuantMark v1.0 teacher packs for community self-evaluation.

Exports canonical public tokens only, or a topk_lumped_lower_bound artifact
with producer-bound teacher arrays. Neither mode is an exact full-vocabulary score.
The producer must call bind_teacher_data when generating the logits, not on
unverified arrays at export time.

CLI:
    python3 -m quant.kl_eval export-teacher-pack \\
      --packed-dir /path/to/corpus_v1_0/packed/qwen4-35b-a3b \\
      --teacher-repo Qwen/Qwen4-35B-A3B \\
      --out-dir /path/to/public_teacher_pack
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.kl_eval.pack_corpus import sha256_file, verify_packed_files
from quant.kl_eval.schema import ID_TO_DOMAIN, ID_TO_TIER, SLICES, check_sha40, check_sha64

LOGIT_HASH_SPEC: str = "argmax_i32_top1lp_q100_v1"
PUBLIC_EXACT_PACK_SCHEMA: str = "quantmark-public-teacher-pack-v1.1"

# How a model turns raw lm_head output into final logits: (output_multiplier, softcap), from config.json
# at the pinned teacher revision. final = softcap * tanh(raw * output_multiplier / softcap).
# Teachers not listed here use the raw lm_head output.
NO_SCALING: tuple[float, float] = (1.0, 0.0)
OUTPUT_SCALING: dict[str, tuple[float, float]] = {
    "meta-models/Muse-Glimmer-1.5-30B": (0.19611613513818404, 20.0),
    "google/gemma-4-26B-A4B-it": (1.0, 30.0),
    "google/gemma-4-31B-it": (1.0, 30.0),
}


def check_output_scaling(manifest: dict[str, Any]) -> tuple[float, float]:
    """Return a pack's (output_multiplier, softcap); refuse one that does not match its teacher model."""
    scaling = (float(manifest.get("output_multiplier", 1.0)), float(manifest.get("softcap") or 0.0))
    expected = OUTPUT_SCALING.get(str(manifest.get("teacher_repo")), NO_SCALING)
    if scaling != expected:
        raise ValueError(
            f"Teacher pack output scaling {scaling} does not match {manifest.get('teacher_repo')} {expected}. "
            "This is a retired pack: download it again"
        )
    return scaling


def exact_pack_digest(artifacts: dict[str, str], output_multiplier: float, softcap: float) -> str:
    """Pack digest. Output scaling is part of it, so scores made with different scaling never share a digest."""
    body: dict[str, Any] = dict(artifacts)
    if (output_multiplier, softcap) != NO_SCALING:
        body["output_scaling"] = {"output_multiplier": output_multiplier, "softcap": softcap}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def compute_row_logit_hash(row_id: str, argmax_ids: np.ndarray, top1_logprobs: np.ndarray) -> str:
    """Deterministic SHA-256 binding a row's per-token argmax IDs and quantized top-1 logprobs.

    Uses little-endian int32 argmax token IDs and little-endian int16 quantized top-1 logprobs
    ``round(clamp(lp, -32.0, 0.0) * 100)``. Reproducible bit-for-bit on matching hardware and
    paired with per-row KL (<1e-4 nats) + top-1% verification across GPU architectures.
    """
    ids_arr = np.ascontiguousarray(np.asarray(argmax_ids, dtype="<i4"))
    lp_arr = np.asarray(top1_logprobs, dtype=np.float64)
    if ids_arr.ndim != 1 or lp_arr.ndim != 1 or ids_arr.shape != lp_arr.shape or ids_arr.size == 0:
        raise ValueError(f"Expected non-empty 1D aligned argmax_ids and top1_logprobs for {row_id!r}")
    if not np.all(np.isfinite(lp_arr)):
        raise ValueError(f"Non-finite top1_logprobs for {row_id!r}")
    q_lp = np.rint(np.clip(lp_arr, -32.0, 0.0) * 100.0).astype("<i2")
    h = hashlib.sha256(f"qm-row-logit-v1:{row_id}:".encode("utf-8"))
    h.update(ids_arr.tobytes())
    h.update(q_lp.tobytes())
    return h.hexdigest()


def compute_exact_full_vocab_row_metrics(
    student_logits: Any,
    teacher_hidden: Any,
    teacher_lm_head: Any,
    *,
    row_id: str,
    output_multiplier: float = 1.0,
    softcap: float = 0.0,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Compute exact full-vocab FP64 forward KL, top-1 agreement %, and row_logit_hash for one row.

    ``student_logits`` has shape ``[T, V]`` (or ``[T, V_padded]`` where ``V_padded >= V``). They must be
    the model's FINAL logits: transformers and llama.cpp already apply ``output_multiplier`` and
    ``softcap`` inside the model, so both are applied here to the teacher only.
    ``teacher_hidden`` has shape ``[T, H]`` (pre-lm_head BF16/FP32 teacher activations).
    ``teacher_lm_head`` has shape ``[V, H]`` (exact BF16/FP32 teacher lm_head weight).
    """
    import torch
    import torch.nn.functional as F

    if student_logits.ndim != 2 or teacher_hidden.ndim != 2 or teacher_lm_head.ndim != 2:
        raise ValueError("Expected 2D tensors: student_logits[T,V], teacher_hidden[T,H], teacher_lm_head[V,H]")
    n_tok = int(teacher_hidden.shape[0])
    vocab_size = int(teacher_lm_head.shape[0])
    if int(student_logits.shape[0]) != n_tok or int(student_logits.shape[1]) < vocab_size:
        raise ValueError(
            f"Shape mismatch for {row_id!r}: student={tuple(student_logits.shape)} "
            f"vs teacher_hidden={tuple(teacher_hidden.shape)}, lm_head={tuple(teacher_lm_head.shape)}"
        )
    if n_tok == 0:
        raise ValueError(f"Empty scored token set for {row_id!r}")

    dev = student_logits.device
    lm_head_f32 = teacher_lm_head.to(device=dev, dtype=torch.float32)
    kl_sum = 0.0
    top1_hits = 0
    argmax_out = np.empty((n_tok,), dtype="<i4")
    top1_lp_out = np.empty((n_tok,), dtype=np.float64)

    with torch.no_grad():
        for s0 in range(0, n_tok, max(1, int(chunk_size))):
            s1 = min(n_tok, s0 + max(1, int(chunk_size)))
            h_c = teacher_hidden[s0:s1].to(device=dev, dtype=torch.float32)
            t_logits = F.linear(h_c, lm_head_f32)
            s_logits = student_logits[s0:s1, :vocab_size].float()
            if output_multiplier != 1.0:
                t_logits = t_logits * output_multiplier
            if softcap > 0.0:
                t_logits = torch.tanh(t_logits / softcap) * softcap
                if float(s_logits.abs().max()) > softcap * 1.001:
                    raise ValueError(
                        f"Student logits for {row_id!r} exceed the model's softcap ({softcap:g}): "
                        "the engine returned raw lm_head output, not final logits"
                    )
            t_lp = F.log_softmax(t_logits, dim=-1, dtype=torch.float64)
            s_lp = F.log_softmax(s_logits, dim=-1, dtype=torch.float64)
            t_p = t_lp.exp()
            kl_c = (t_p * (t_lp - s_lp)).sum(dim=-1).clamp_min(0.0)
            kl_sum += float(kl_c.sum().item())

            t_arg = t_lp.argmax(dim=-1)
            s_top_lp, s_arg = s_lp.max(dim=-1)
            top1_hits += int((s_arg == t_arg).sum().item())
            argmax_out[s0:s1] = s_arg.cpu().numpy().astype("<i4")
            top1_lp_out[s0:s1] = s_top_lp.cpu().numpy().astype(np.float64)

    row_kl = kl_sum / float(n_tok)
    row_top1_pct = 100.0 * float(top1_hits) / float(n_tok)
    row_logit_hash = compute_row_logit_hash(row_id, argmax_out, top1_lp_out)
    return {
        "row_id": row_id,
        "scored_tokens": n_tok,
        "row_kl": round(row_kl, 8),
        "row_top1_pct": round(row_top1_pct, 4),
        "row_logit_hash": row_logit_hash,
        "top1_hits": top1_hits,
        "kl_sum": kl_sum,
    }


def _load_full_standard_pack_rows(packed_dir: Path):
    """Load verified canonical full_standard rows (fast_core + full_extension in exact order)."""
    raw = (packed_dir / "pack_manifest.json").read_bytes()
    manifest = json.loads(raw)
    bundles, _ = verify_packed_files(packed_dir, manifest, required=("fast_core", "full_extension"), public_export=True)
    rows: list[dict[str, Any]] = []
    tokens_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for sl in ("fast_core", "full_extension"):
        b = bundles[sl]
        tokens_list.append(b["ids"])
        mask_list.append(b["score_mask"])
        for i, (d, tid, sm) in enumerate(zip(b["domain_ids"], b["tier_ids"], b["score_mask"])):
            rows.append({
                "row_id": f"{sl}:{i}",
                "domain": ID_TO_DOMAIN[int(d)],
                "slice": sl,
                "tier": ID_TO_TIER[int(tid)],
                "scored_tokens": int(sm.sum()),
            })
    tokens = np.concatenate(tokens_list, axis=0)
    mask = np.concatenate(mask_list, axis=0)
    return rows, tokens, mask, hashlib.sha256(raw).hexdigest(), manifest


def export_public_full_standard_teacher_pack(
    *,
    packed_dir: Path,
    out_dir: Path,
    teacher_repo: str,
    teacher_revision: str,
    teacher_dtype: str,
    teacher_full_standard_hidden: Any,
    teacher_lm_head: Any,
    softcap: float | None = None,
) -> dict[str, Any]:
    """Export strictly PUBLIC-ONLY exact full-vocab `full_standard` teacher pack (0 private_vault rows).

    Stores ONLY the 210 public rows' tokens, score masks, pre-lm_head BF16 teacher hidden states,
    and official BF16 lm_head so any community GPU can compute 100% exact full-vocab forward KL
    across all 10 domains without loading the full BF16 teacher model.
    """
    import torch
    from safetensors.torch import save_file

    if not check_sha40(teacher_revision) or not teacher_repo.strip() or not teacher_dtype.strip():
        raise ValueError("Pinned teacher_repo, 40-hex teacher_revision, and teacher_dtype are required")
    output_multiplier, model_softcap = OUTPUT_SCALING.get(teacher_repo, NO_SCALING)
    if softcap is not None and float(softcap) != model_softcap:
        raise ValueError(f"softcap={softcap} does not match {teacher_repo} ({model_softcap}); see OUTPUT_SCALING")

    rows, tokens, mask, source_pack_sha, source = _load_full_standard_pack_rows(packed_dir)
    fingerprint = source.get("tokenizer_fingerprint_sha256") or source.get("tokenizer_json_sha256")
    if not check_sha64(fingerprint):
        raise ValueError("Missing source tokenizer fingerprint")
    vocab_size = int(source["vocab_size"])

    flat_sm = mask.reshape(-1)
    total_active = int((flat_sm > 0).sum())
    if teacher_full_standard_hidden.ndim != 2 or int(teacher_full_standard_hidden.shape[0]) != total_active:
        raise ValueError(
            f"teacher_full_standard_hidden rows ({teacher_full_standard_hidden.shape}) != active mask sum ({total_active})"
        )
    hidden_size = int(teacher_full_standard_hidden.shape[1])

    lm_head_t = teacher_lm_head
    if lm_head_t.ndim != 2 or int(lm_head_t.shape[1]) != hidden_size or int(lm_head_t.shape[0]) < vocab_size:
        raise ValueError(
            f"teacher_lm_head shape {tuple(lm_head_t.shape)} incompatible with vocab={vocab_size}, hidden={hidden_size}"
        )
    lm_head_bf16 = lm_head_t[:vocab_size].to(dtype=torch.bfloat16, device="cpu").contiguous()

    # Build active index map across full_standard, then strictly select ONLY tier=='public' rows!
    amap = np.full(flat_sm.shape, -1, dtype=np.int64)
    amap[flat_sm > 0] = np.arange(total_active, dtype=np.int64)
    amap_2d = amap.reshape(mask.shape)

    public_indices = [i for i, r in enumerate(rows) if r["tier"] == "public"]
    if not public_indices:
        raise ValueError("No public rows in full_standard")
    public_rows = [rows[i] for i in public_indices]
    excluded_private = len(rows) - len(public_rows)
    if any(r["tier"] != "public" for r in public_rows):
        raise ValueError("Private row leaked into public_rows")

    pub_tokens = np.ascontiguousarray(tokens[public_indices])
    pub_mask = np.ascontiguousarray(mask[public_indices])
    pub_act_indices: list[int] = []
    for r_idx in public_indices:
        pos = np.flatnonzero(mask[r_idx] > 0)
        pub_act_indices.extend(int(amap_2d[r_idx, p]) for p in pos.tolist())
    n_pub_tok = int(np.sum(pub_mask > 0))
    if len(pub_act_indices) != n_pub_tok:
        raise ValueError(f"Public active token index mismatch: {len(pub_act_indices)} != {n_pub_tok}")

    idx_tensor = torch.tensor(pub_act_indices, dtype=torch.long)
    pub_hidden_bf16 = teacher_full_standard_hidden[idx_tensor].to(dtype=torch.bfloat16, device="cpu").contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    allowed = {
        "manifest.json",
        "public_rows.json",
        "public_tokens.npy",
        "public_mask.npy",
        "public_teacher_hidden_bf16.safetensors",
        "teacher_lm_head_bf16.safetensors",
    }
    if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in out_dir.iterdir()):
        raise ValueError("Expected a dedicated exact teacher pack output directory")

    (out_dir / "manifest.json").unlink(missing_ok=True)
    np.save(out_dir / "public_tokens.npy", pub_tokens)
    np.save(out_dir / "public_mask.npy", pub_mask)
    (out_dir / "public_rows.json").write_text(json.dumps(public_rows, indent=2) + "\n", encoding="utf-8")
    save_file({"hidden_states": pub_hidden_bf16}, str(out_dir / "public_teacher_hidden_bf16.safetensors"))
    save_file({"weight": lm_head_bf16}, str(out_dir / "teacher_lm_head_bf16.safetensors"))

    artifact_names = [
        "public_tokens.npy",
        "public_mask.npy",
        "public_rows.json",
        "public_teacher_hidden_bf16.safetensors",
        "teacher_lm_head_bf16.safetensors",
    ]
    artifacts = {name: sha256_file(out_dir / name) for name in artifact_names}
    public_pack_sha = exact_pack_digest(artifacts, output_multiplier, model_softcap)

    manifest = {
        "schema_version": PUBLIC_EXACT_PACK_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "teacher_repo": teacher_repo,
        "teacher_revision": teacher_revision,
        "teacher_dtype": teacher_dtype,
        "tokenizer_fingerprint_sha256": fingerprint,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "output_multiplier": output_multiplier,
        "softcap": model_softcap,
        "split": "full_standard",
        "tier": "public_only",
        "private_vault_excluded": True,
        "public_rows": len(public_rows),
        "excluded_private_rows": excluded_private,
        "scored_tokens": n_pub_tok,
        "domains": sorted({r["domain"] for r in public_rows}),
        "kl_mode": "exact_full_vocab",
        "logit_hash_spec": LOGIT_HASH_SPEC,
        "topk_k": 0,
        "source_pack_sha256": source_pack_sha,
        "public_pack_sha256": public_pack_sha,
        "artifacts_sha256": artifacts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_public_exact_teacher_pack(root: Path, *, verify_hashes: bool = True):
    """Load and cryptographically verify a public-only exact `full_standard` teacher pack."""
    from safetensors.torch import load_file

    m = json.loads((root / "manifest.json").read_bytes())
    if m.get("schema_version") != PUBLIC_EXACT_PACK_SCHEMA:
        raise ValueError(f"Expected {PUBLIC_EXACT_PACK_SCHEMA!r}, got {m.get('schema_version')!r}")
    if m.get("private_vault_excluded") is not True or m.get("tier") != "public_only":
        raise ValueError("A public-only teacher pack is required")
    if m.get("kl_mode") != "exact_full_vocab" or m.get("split") != "full_standard":
        raise ValueError("Expected an exact_full_vocab full_standard teacher pack")
    hashes = m.get("artifacts_sha256") or {}
    required = {
        "public_tokens.npy",
        "public_mask.npy",
        "public_rows.json",
        "public_teacher_hidden_bf16.safetensors",
        "teacher_lm_head_bf16.safetensors",
    }
    if set(hashes.keys()) != required:
        raise ValueError(f"Unexpected artifact set in exact teacher pack: {sorted(hashes.keys())}")
    if exact_pack_digest(hashes, *check_output_scaling(m)) != m.get("public_pack_sha256"):
        raise ValueError("public_pack_sha256 digest mismatch: download the teacher pack again")
    if verify_hashes:
        for name, expected_sha in hashes.items():
            if sha256_file(root / name) != expected_sha:
                raise ValueError(f"Exact teacher pack artifact SHA-256 mismatch: {name}")

    rows = json.loads((root / "public_rows.json").read_bytes())
    tokens = np.load(root / "public_tokens.npy", allow_pickle=False)
    mask = np.load(root / "public_mask.npy", allow_pickle=False)
    if len(rows) != len(tokens) or len(rows) != int(m["public_rows"]) or mask.shape != (len(tokens), tokens.shape[1] - 1):
        raise ValueError("Exact teacher pack row/token/mask shape mismatch")
    if int(np.sum(mask > 0)) != int(m["scored_tokens"]):
        raise ValueError("Exact teacher pack scored_tokens mismatch")
    if any(r.get("tier") != "public" or r.get("scored_tokens") != int(mask[i].sum()) for i, r in enumerate(rows)):
        raise ValueError("Private or inconsistent row in public exact teacher pack")

    hidden = load_file(str(root / "public_teacher_hidden_bf16.safetensors"))["hidden_states"]
    lm_head = load_file(str(root / "teacher_lm_head_bf16.safetensors"))["weight"]
    if int(hidden.shape[0]) != int(m["scored_tokens"]) or int(hidden.shape[1]) != int(m["hidden_size"]):
        raise ValueError(f"Hidden state shape mismatch: {tuple(hidden.shape)}")
    if int(lm_head.shape[0]) != int(m["vocab_size"]) or int(lm_head.shape[1]) != int(m["hidden_size"]):
        raise ValueError(f"lm_head shape mismatch: {tuple(lm_head.shape)}")
    return m, rows, tokens, mask, hidden, lm_head


def _load_pack_rows(packed_dir: Path, split: str = "fast_core"):
    """Build export rows from verified canonical arrays, never a sidecar index."""
    if split not in SLICES:
        raise ValueError(f"Invalid source split: {split}")
    raw = (packed_dir / "pack_manifest.json").read_bytes()
    manifest = json.loads(raw)
    bundles, _ = verify_packed_files(packed_dir, manifest, required=(split,), public_export=True)
    b = bundles[split]
    rows = [{"row_id": f"{split}:{i}", "domain": ID_TO_DOMAIN[int(d)], "slice": split,
             "tier": ID_TO_TIER[int(tid)], "scored_tokens": int(sm.sum())}
            for i, (d, tid, sm) in enumerate(zip(b["domain_ids"], b["tier_ids"], b["score_mask"]))]
    return rows, b["ids"], b["score_mask"], hashlib.sha256(raw).hexdigest()


def _array_digest(arr):
    arr = np.asarray(arr)
    if arr.dtype.hasobject:
        raise ValueError("Invalid teacher array dtype")
    h = hashlib.sha256(json.dumps([arr.dtype.str, arr.shape]).encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def bind_teacher_data(packed_dir, split, teacher_repo, teacher_revision, teacher_dtype,
                      topk_ids, topk_logprobs, teacher_entropy=None):
    """Producer receipt over the full ordered inputs, including nonpublic rows."""
    return {
        "pack_sha256": sha256_file(packed_dir / "pack_manifest.json"), "split": split,
        "teacher_repo": teacher_repo, "teacher_revision": teacher_revision, "teacher_dtype": teacher_dtype,
        "ids_sha256": _array_digest(topk_ids), "logprobs_sha256": _array_digest(topk_logprobs),
        "entropy_sha256": _array_digest(teacher_entropy) if teacher_entropy is not None else None,
    }


def _log_and_mass_bounds(logprobs):
    """Enclose original log-probabilities and linear probabilities for rounded inputs."""
    raw = np.asarray(logprobs)
    lp = np.asarray(raw, dtype=np.float64)
    if np.any(np.isnan(lp) | (lp > 0)):
        raise ValueError("Invalid top-K log probability")
    # In low precision a head can round up while its complement rounds down.
    # Take one ULP of slack rather than treating that discrepancy as evidence.
    radius = np.zeros_like(lp)
    if raw.dtype.kind == "f":
        finite = np.isfinite(lp)
        radius[finite] = np.finfo(raw.dtype).eps * np.maximum(1., np.abs(lp[finite]))
    lp_lo = lp - radius
    lp_hi = np.minimum(0., lp + radius)
    lo, hi = np.exp(lp_lo), np.exp(lp_hi)
    if np.any(lo.sum(axis=-1) > 1. + 1e-12):
        raise ValueError("Top-K probabilities exceed unit mass")
    return lp_lo, lp_hi, lo, hi


def _mass_bounds(logprobs):
    """Enclose original probabilities when given rounded log probabilities."""
    _, _, lo, hi = _log_and_mass_bounds(logprobs)
    return lo, hi


def compute_topk_kl_with_tail(teacher_topk_logprobs, student_topk_logprobs, teacher_tail_mass, *,
                              known_mask=None) -> np.ndarray:
    """Lower bound over shared token IDs and one residual bin, in nats.

    Missing student IDs must be marked unknown, not assigned a logprob floor.
    Each bin contributes p log(p/q) - p + q. For lossy input, minimize that
    nonnegative term over its mass intervals, using zero if they intersect.
    Computes log(p) - log(q) directly in log-space for top-K bins so deep finite
    student logprobs (< -745) never underflow to q=0 and spuriously return +inf.
    """
    t, s = np.asarray(teacher_topk_logprobs), np.asarray(student_topk_logprobs)
    tail = np.asarray(teacher_tail_mass)
    if not t.ndim or t.shape != s.shape or tail.shape != t.shape[:-1]:
        raise ValueError("Top-K logprob or tail shape mismatch")
    known = np.ones(t.shape, bool) if known_mask is None else np.asarray(known_mask)
    if known.shape != t.shape or known.dtype != bool:
        raise ValueError("Invalid known_mask")
    lp_t_lo, lp_t_hi, p_lo, p_hi = _log_and_mass_bounds(t)
    lp_s_lo, lp_s_hi, q_lo, q_hi = _log_and_mass_bounds(np.where(known, s, -np.inf))
    tol = max(1e-12, np.finfo(tail.dtype).eps if tail.dtype.kind == "f" else 0.)
    if (np.any(~np.isfinite(tail) | (tail < 0) | (tail > 1))
            or np.any(tail + p_lo.sum(-1) > 1 + tol) or np.any(tail + p_hi.sum(-1) < 1 - tol)):
        raise ValueError("Inconsistent teacher tail mass")

    # Known top-K bins evaluated directly in log-space to avoid float64 exp underflow.
    t_above = known & (lp_t_lo > lp_s_hi)
    t_below = known & (lp_t_hi < lp_s_lo)
    p_k = np.where(t_above, p_lo, np.where(t_below, p_hi, 0.))
    q_k = np.where(t_above, q_hi, np.where(t_below, q_lo, 0.))
    lp_p_k = np.where(t_above, lp_t_lo, np.where(t_below, lp_t_hi, 0.))
    lp_q_k = np.where(t_above, lp_s_hi, np.where(t_below, lp_s_lo, 0.))
    act_k = p_k > 0
    terms_k = np.array(q_k - p_k, dtype=np.float64, copy=True)
    if np.any(act_k):
        terms_k[act_k] += p_k[act_k] * (lp_p_k[act_k] - lp_q_k[act_k])

    # Single lumped residual bin (unknown top-K + tail).
    p_lo_k = np.where(known, p_lo, 0.)
    p_hi_k = np.where(known, p_hi, 0.)
    q_lo_k = np.where(known, q_lo, 0.)
    q_hi_k = np.where(known, q_hi, 0.)
    pr_lo = np.maximum(0., 1. - p_hi_k.sum(axis=-1))
    pr_hi = np.maximum(0., 1. - p_lo_k.sum(axis=-1))
    qr_lo = np.maximum(0., 1. - q_hi_k.sum(axis=-1))
    qr_hi = np.maximum(0., 1. - q_lo_k.sum(axis=-1))
    pr = np.where(pr_lo > qr_hi, pr_lo, np.where(pr_hi < qr_lo, pr_hi, 0.))
    qr = np.where(pr_lo > qr_hi, qr_hi, np.where(pr_hi < qr_lo, qr_lo, 0.))
    act_r = pr > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_pr = np.where(act_r, pr, 1.)
        safe_qr = np.where(act_r, qr, 1.)
        terms_r = np.where(act_r, (qr - pr) + pr * (np.log(safe_pr) - np.log(safe_qr)), qr - pr)

    return np.maximum(0., terms_k.sum(axis=-1) + terms_r)


def export_public_teacher_pack(
    *,
    packed_dir: Path,
    out_dir: Path,
    teacher_repo: str,
    teacher_revision: str = "",
    teacher_dtype: str = "bf16",
    split: str = "fast_core",
    topk_ids: np.ndarray | None = None,
    topk_logprobs: np.ndarray | None = None,
    teacher_entropy: np.ndarray | None = None,
    teacher_receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a strictly PUBLIC-ONLY teacher pack (fail-closed against private_vault leaks)."""
    rows, tokens, mask, source_pack_sha = _load_pack_rows(packed_dir, split=split)

    source = json.loads((packed_dir / "pack_manifest.json").read_text())
    fingerprint = source.get("tokenizer_fingerprint_sha256") or source.get("tokenizer_json_sha256")
    if not check_sha64(fingerprint):
        raise ValueError("Missing source tokenizer fingerprint")
    if not teacher_revision:
        teacher_revision = source.get("teacher_revision", "")
    teacher = dict(teacher_repo=teacher_repo, teacher_revision=teacher_revision, teacher_dtype=teacher_dtype)
    has_logits = topk_ids is not None or topk_logprobs is not None
    if not teacher_repo.strip() or not teacher_dtype.strip():
        raise ValueError("Teacher repo and dtype must be nonempty")
    if any(source.get(k) != v for k, v in teacher.items() if has_logits or k in source):
        raise ValueError("Teacher identity does not match the packed teacher")
    if has_logits:
        if topk_ids is None or topk_logprobs is None or not check_sha40(teacher_revision):
            raise ValueError("Both teacher arrays and pinned revision are required")
        # Snapshot first so selection cannot use different bytes from the receipt.
        ids, lp = np.array(topk_ids), np.array(topk_logprobs)
        entropy = None if teacher_entropy is None else np.array(teacher_entropy)
        receipt = bind_teacher_data(packed_dir, split, **teacher, topk_ids=ids,
                                    topk_logprobs=lp, teacher_entropy=entropy)
        if receipt["pack_sha256"] != source_pack_sha or receipt != teacher_receipt:
            raise ValueError("Missing or stale producer teacher receipt")
        if (ids.ndim != 3 or ids.shape[:2] != mask.shape or ids.shape[-1] == 0 or lp.shape != ids.shape
                or ids.dtype.kind not in "iu" or lp.dtype != np.float64):
            raise ValueError("Expected aligned integer token IDs and FP64 logprobs [N, S-1, K]")
        if (np.any(ids < 0) or np.any(ids >= source["vocab_size"])
                or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)):
            raise ValueError("Top-K IDs must be unique and in vocabulary")
        if entropy is not None and (entropy.shape != mask.shape or not np.all(np.isfinite(entropy))):
            raise ValueError("Invalid teacher entropy")
        _mass_bounds(lp)
        tail_mass = np.maximum(0., 1 - np.exp(lp).sum(axis=-1))
    elif teacher_entropy is not None or teacher_receipt is not None:
        raise ValueError("Teacher data without top-K logits")

    public_indices = [i for i, row in enumerate(rows) if row["tier"] == "public"]
    if not public_indices:
        raise ValueError("No public rows in source split")
    public_rows = [rows[i] for i in public_indices]
    skipped_private = len(rows) - len(public_rows)
    pub_mask = mask[public_indices]
    arrays = {"public_tokens.npy": tokens[public_indices], "public_mask.npy": pub_mask}
    kl_mode, topk_k = "tokens_only", 0
    if has_logits:
        arrays.update({
            "teacher_topk_ids.npy": ids[public_indices].astype(np.int32),
            "teacher_topk_logprobs.npy": lp[public_indices],
            "teacher_tail_mass.npy": tail_mass[public_indices],
        })
        if entropy is not None:
            arrays["teacher_entropy.npy"] = entropy[public_indices]
        kl_mode, topk_k = "topk_lumped_lower_bound", int(ids.shape[-1])

    out_dir.mkdir(parents=True, exist_ok=True)
    allowed = {"manifest.json", "public_rows.json", "public_tokens.npy", "public_mask.npy",
               "teacher_topk_ids.npy", "teacher_topk_logprobs.npy", "teacher_tail_mass.npy", "teacher_entropy.npy"}
    if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in out_dir.iterdir()):
        raise ValueError("Expected a dedicated teacher pack output directory")
    (out_dir / "manifest.json").unlink(missing_ok=True)
    for name in allowed - arrays.keys() - {"public_rows.json", "manifest.json"}:
        (out_dir / name).unlink(missing_ok=True)
    for name, array in arrays.items():
        np.save(out_dir / name, array)
    (out_dir / "public_rows.json").write_text(json.dumps(public_rows, indent=2) + "\n")
    artifacts = {name: sha256_file(out_dir / name) for name in [*arrays, "public_rows.json"]}
    public_pack_sha = hashlib.sha256(
        json.dumps(artifacts, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest = {
        "schema_version": "quantmark-public-teacher-pack-v1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "teacher_repo": teacher_repo,
        "teacher_revision": teacher_revision,
        "teacher_dtype": teacher_dtype,
        "tokenizer_fingerprint_sha256": fingerprint,
        "split": split,
        "tier": "public_only",
        "private_vault_excluded": True,
        "public_rows": len(public_rows),
        "excluded_private_rows": skipped_private,
        "scored_tokens": int(np.sum(pub_mask > 0)),
        "domains": sorted({r["domain"] for r in public_rows}),
        "kl_mode": kl_mode,
        "topk_k": topk_k,
        "source_pack_sha256": source_pack_sha,
        "public_pack_sha256": public_pack_sha,
        "artifacts_sha256": artifacts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packed-dir", type=Path, required=True, help="Source corpus_v1_0 packed directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output public teacher pack directory")
    ap.add_argument("--teacher-repo", required=True, help="Base HF teacher repo (e.g. Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--teacher-revision", default="", help="Base HF teacher commit SHA")
    ap.add_argument("--teacher-dtype", default="bf16", help="Teacher precision (bf16/fp8)")
    ap.add_argument("--split", default="fast_core", help="Corpus split to export (default: fast_core)")
    ap.add_argument("--topk-ids", type=Path, default=None, help="Optional .npy top-K teacher token IDs")
    ap.add_argument("--topk-logprobs", type=Path, default=None, help="Optional .npy top-K teacher logprobs")
    ap.add_argument("--teacher-entropy", type=Path, default=None, help="Optional .npy per-token teacher entropy")
    ap.add_argument("--teacher-receipt", type=Path, help="Producer JSON receipt for the ordered teacher arrays")
    args = ap.parse_args(argv)

    manifest = export_public_teacher_pack(
        packed_dir=args.packed_dir,
        out_dir=args.out_dir,
        teacher_repo=args.teacher_repo,
        teacher_revision=args.teacher_revision,
        teacher_dtype=args.teacher_dtype,
        split=args.split,
        topk_ids=np.load(args.topk_ids) if args.topk_ids else None,
        topk_logprobs=np.load(args.topk_logprobs) if args.topk_logprobs else None,
        teacher_entropy=np.load(args.teacher_entropy) if args.teacher_entropy else None,
        teacher_receipt=json.loads(args.teacher_receipt.read_text()) if args.teacher_receipt else None,
    )
    print(
        f"PUBLIC TEACHER PACK EXPORTED | rows={manifest['public_rows']} "
        f"(excluded_private={manifest['excluded_private_rows']}) "
        f"tokens={manifest['scored_tokens']:,} mode={manifest['kl_mode']} "
        f"sha256={manifest['public_pack_sha256'][:16]} -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
