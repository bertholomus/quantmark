#!/usr/bin/env python3
"""Create a community submission using either of these workflows:

  eval --from-summary ARM/scores/summary.json --slice fast_core --out submission.json
       (Seals an existing local exact/public score receipt into a signed PR JSON;
        does NOT run model inference.)
  eval --format openai-api --quant OWNER/REPO --quant-format gguf --disk-size-gib SIZE
       --teacher-pack PACK --api-base URL [--tokenizer REPO_OR_DIR] --out submission.json
       (Scores a live OpenAI-compatible server against a public teacher pack using an
        exact intersection + two-bin residual KL lower bound.)

The summary mode requires matching public row and arm receipts. API scoring verifies
exact prompt echo alignment (no extra BOS), supports both token-ID and decoded-string
logprob keys (via --tokenizer or auto-loaded teacher tokenizer), and safely bounds
partial top-K overlap without crashing or substituting logprob floors.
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
    mtp_excluded_gib: float | None = None,
    visual_excluded_gib: float | None = None,
    container_overhead_gib: float | None = None,
    tail_bound_method: str | None = None,
    topk_coverage_rate: float | None = None,
    topk_mass_coverage: float | None = None,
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
    if mtp_excluded_gib is not None and float(mtp_excluded_gib) > 0.0:
        payload["mtp_excluded_gib"] = round(float(mtp_excluded_gib), 4)
    if visual_excluded_gib is not None and float(visual_excluded_gib) > 0.0:
        payload["visual_excluded_gib"] = round(float(visual_excluded_gib), 4)
    if container_overhead_gib is not None and float(container_overhead_gib) > 0.0:
        payload["container_overhead_gib"] = round(float(container_overhead_gib), 4)
    if tail_bound_method is not None and str(tail_bound_method).strip():
        payload["tail_bound_method"] = rc.safe_text(str(tail_bound_method)).strip()
    if topk_coverage_rate is not None:
        payload["topk_coverage_rate"] = round(float(topk_coverage_rate), 6)
    if topk_mass_coverage is not None:
        payload["topk_mass_coverage"] = round(float(topk_mass_coverage), 6)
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


TAIL_BOUND_METHOD = "intersection_two_bin_lumped_lower_bound"
_FP32_SUM_TOL = 1e-5
_INT_KEY_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_VLLM_TID_RE = re.compile(r"^token_id:(0|[1-9][0-9]*)$")


class _NeedsTokenizerError(ValueError):
    """Internal signal that server returned decoded string tokens/keys requiring a tokenizer."""


class _TokenizerLookup:
    """Cached bidirectional token-ID <-> text lookup for decoded-string OpenAI logprobs.

    Ambiguous decoded strings (shared by >1 token ID) map to None so they are
    treated conservatively as unknown and never falsely attributed to a teacher ID
    or to extra student probability mass outside teacher top-K.
    """

    def __init__(self, tokenizer: Any) -> None:
        self.id_to_decoded: dict[int, str] = {}
        self.id_to_raw: dict[int, str] = {}
        self.decoded_to_id: dict[str, int | None] = {}
        self.raw_to_id: dict[str, int | None] = {}

        if isinstance(tokenizer, dict):
            for k, v in tokenizer.items():
                if type(k) is not int or k < 0 or not isinstance(v, str):
                    raise ValueError("Tokenizer dict must map non-negative int token IDs to str")
                self.id_to_decoded[k] = v
        else:
            all_ids: list[int] = []
            if hasattr(tokenizer, "get_vocab") and callable(tokenizer.get_vocab):
                vocab = tokenizer.get_vocab()
                for tok_str, tid in vocab.items():
                    tid_i = int(tid)
                    self.id_to_raw[tid_i] = str(tok_str)
                all_ids = sorted(self.id_to_raw.keys())
            elif hasattr(tokenizer, "vocab_size"):
                all_ids = list(range(int(tokenizer.vocab_size)))
                if hasattr(tokenizer, "convert_ids_to_tokens") and callable(tokenizer.convert_ids_to_tokens):
                    raw_toks = tokenizer.convert_ids_to_tokens(all_ids)
                    if isinstance(raw_toks, list) and len(raw_toks) == len(all_ids):
                        for tid_i, tok_str in zip(all_ids, raw_toks):
                            if isinstance(tok_str, str):
                                self.id_to_raw[tid_i] = tok_str
            else:
                raise ValueError("Unsupported tokenizer object (expected dict or HuggingFace tokenizer)")

            if all_ids:
                if hasattr(tokenizer, "batch_decode") and callable(tokenizer.batch_decode):
                    decoded = tokenizer.batch_decode([[i] for i in all_ids], skip_special_tokens=False)
                    for tid_i, txt in zip(all_ids, decoded):
                        self.id_to_decoded[tid_i] = str(txt)
                elif hasattr(tokenizer, "decode") and callable(tokenizer.decode):
                    for tid_i in all_ids:
                        self.id_to_decoded[tid_i] = str(tokenizer.decode([tid_i], skip_special_tokens=False))

        for tid_i, txt in self.id_to_decoded.items():
            if txt not in self.decoded_to_id:
                self.decoded_to_id[txt] = tid_i
            elif self.decoded_to_id[txt] != tid_i:
                self.decoded_to_id[txt] = None

        for tid_i, tok_str in self.id_to_raw.items():
            if tok_str not in self.raw_to_id:
                self.raw_to_id[tok_str] = tid_i
            elif self.raw_to_id[tok_str] != tid_i:
                self.raw_to_id[tok_str] = None

    def matches_echoed_token(self, tid: int, token_str: str) -> bool:
        m = _VLLM_TID_RE.fullmatch(token_str)
        if m is not None and int(m.group(1)) == tid:
            return True
        dec = self.id_to_decoded.get(tid)
        if dec is not None and token_str == dec:
            return True
        raw = self.id_to_raw.get(tid)
        if raw is not None and token_str == raw:
            return True
        return False

    def key_to_id(self, key: str) -> int | None:
        # In decoded-string mode, NEVER parse bare digit strings (e.g. "1") as token IDs.
        if key in self.decoded_to_id:
            return self.decoded_to_id[key]
        if key in self.raw_to_id:
            return self.raw_to_id[key]
        m = _VLLM_TID_RE.fullmatch(key)
        if m is not None:
            return int(m.group(1))
        return None


def _coerce_tokenizer_lookup(tokenizer: Any) -> _TokenizerLookup | None:
    if tokenizer is None or tokenizer == "":
        return None
    if isinstance(tokenizer, _TokenizerLookup):
        return tokenizer
    if isinstance(tokenizer, (str, Path)):
        try:
            from transformers import AutoTokenizer
        except Exception as exc:
            raise ValueError(
                f"Cannot load tokenizer {str(tokenizer)!r}: install transformers or pass a local tokenizer ({exc})"
            ) from exc
        tok = AutoTokenizer.from_pretrained(str(tokenizer), trust_remote_code=False)
        return _TokenizerLookup(tok)
    return _TokenizerLookup(tokenizer)


def _parse_token_id_key(key: str) -> int | None:
    if _INT_KEY_RE.fullmatch(key):
        return int(key)
    m = _VLLM_TID_RE.fullmatch(key)
    if m is not None:
        return int(m.group(1))
    return None


def _echo_probs(
    block: dict[str, Any],
    seq: list[int],
    mask: np.ndarray,
    teacher_ids: np.ndarray,
    tokenizer: Any = None,
    key_encoding: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse echoed OpenAI /v1/completions logprobs into intersection arrays + extra student mass.

    Binds ONE consistent ``key_encoding`` across every scored position in the block (never guesses
    per position):
      - ``"vllm_token_id"``: explicit ``token_id:<N>`` keys.
      - ``"token_id"``: integer token-ID keys (``"123"`` or ``"token_id:123"``).
      - ``"decoded_string"``: decoded/raw token strings mapped strictly via ``tokenizer``.
      - ``"auto"``: selects ``vllm_token_id`` if all keys use ``token_id:<N>``; else ``decoded_string``
        if ``tokens`` echoes decoded strings or any key is non-numeric; else ``token_id`` ONLY when
        bare digit keys do not collide ambiguously with the tokenizer vocabulary (otherwise fails closed).

    Fails closed if any scored position has zero mapped keys (all-unmapped keys).
    """
    if key_encoding not in ("auto", "token_id", "decoded_string"):
        raise ValueError(f"Unsupported key_encoding {key_encoding!r} (expected auto, token_id, or decoded_string)")
    if not isinstance(block, dict):
        raise ValueError("Expected logprobs object in server response")
    top = block.get("top_logprobs")
    if not isinstance(top, list) or len(top) != len(seq):
        raise ValueError("Expected top_logprobs aligned with prompt length, no added BOS")

    lookup = _coerce_tokenizer_lookup(tokenizer)
    token_ids_field = block.get("token_ids")
    tokens_field = block.get("tokens")

    has_token_ids = token_ids_field is not None
    if has_token_ids:
        if (
            not isinstance(token_ids_field, list)
            or any(type(t) is not int for t in token_ids_field)
            or token_ids_field != seq
        ):
            raise ValueError("Expected exact echoed token IDs, no added BOS")

    tokens_are_ints = (
        isinstance(tokens_field, list)
        and len(tokens_field) == len(seq)
        and all(type(t) is int for t in tokens_field)
    )
    tokens_are_vllm = (
        isinstance(tokens_field, list)
        and len(tokens_field) == len(seq)
        and all(isinstance(t, str) and _VLLM_TID_RE.fullmatch(t) for t in tokens_field)
    )
    tokens_are_decoded_strs = (
        isinstance(tokens_field, list)
        and len(tokens_field) == len(seq)
        and all(isinstance(t, str) for t in tokens_field)
        and not tokens_are_vllm
    )

    if tokens_are_ints:
        if tokens_field != seq:
            raise ValueError("Expected exact echoed token IDs, no added BOS")
    elif tokens_are_vllm:
        parsed_tok = [int(_VLLM_TID_RE.fullmatch(t).group(1)) for t in tokens_field]  # type: ignore[union-attr]
        if parsed_tok != seq:
            raise ValueError("Expected exact echoed token IDs, no added BOS")
    elif not has_token_ids and not tokens_are_decoded_strs:
        raise ValueError("Expected exact echoed token IDs or token strings, no added BOS")

    scored_pos = np.flatnonzero(mask)
    k_val = int(teacher_ids.shape[-1])
    s_lp = np.full((len(scored_pos), k_val), -np.inf, dtype=np.float64)
    known = np.zeros((len(scored_pos), k_val), dtype=bool)
    q_extra = np.zeros((len(scored_pos),), dtype=np.float64)
    hits = 0

    # Validate all scored positions upfront and determine ONE global key encoding for the block.
    all_keys: set[str] = set()
    for pos in scored_pos:
        probs = top[pos + 1]
        if (
            not isinstance(probs, dict)
            or not probs
            or any(not isinstance(key, str) or not vs._number(lp, -1e300, 0.0) for key, lp in probs.items())
            or sum(math.exp(float(lp)) for lp in probs.values()) > 1.0 + _FP32_SUM_TOL
        ):
            raise ValueError("Expected valid token log probabilities")
        all_keys.update(probs.keys())

    if key_encoding == "token_id":
        if any(_parse_token_id_key(k) is None for k in all_keys):
            raise ValueError("Non-token-ID key encountered with key_encoding='token_id'")
        resolved_encoding = "token_id"
    elif key_encoding == "decoded_string":
        resolved_encoding = "decoded_string"
    else:
        if all_keys and all(_VLLM_TID_RE.fullmatch(k) is not None for k in all_keys):
            resolved_encoding = "vllm_token_id"
        elif tokens_are_decoded_strs:
            # When the server echoes decoded token strings (even alongside token_ids), top_logprobs keys
            # are decoded strings; never parse bare digit strings like "1" as token ID 1.
            resolved_encoding = "decoded_string"
        elif any(_parse_token_id_key(k) is None for k in all_keys):
            resolved_encoding = "decoded_string"
        else:
            if lookup is not None:
                for k in all_keys:
                    if _INT_KEY_RE.fullmatch(k):
                        in_vocab = (k in lookup.decoded_to_id) or (k in lookup.raw_to_id)
                        mapped_str_id = (
                            lookup.decoded_to_id[k]
                            if k in lookup.decoded_to_id
                            else lookup.raw_to_id.get(k)
                        )
                        if in_vocab and mapped_str_id != int(k):
                            raise ValueError(
                                f"Ambiguous digit-only logprob key {k!r} matches both token ID {int(k)} "
                                f"and decoded token {mapped_str_id!r}; specify key_encoding='token_id' "
                                f"or key_encoding='decoded_string' explicitly"
                            )
            resolved_encoding = "token_id"

    if resolved_encoding == "decoded_string":
        if lookup is None:
            raise _NeedsTokenizerError(
                "Decoded string logprob keys require --tokenizer or transformers tokenizer"
            )
        if tokens_are_decoded_strs:
            assert isinstance(tokens_field, list)
            for tok_str, tid in zip(tokens_field, seq):
                if not lookup.matches_echoed_token(tid, tok_str):
                    raise ValueError(
                        "Echoed token strings do not match prompt token IDs (possible extra BOS or tokenizer mismatch)"
                    )
    elif tokens_are_decoded_strs and lookup is not None:
        # Even if keys were explicit token_id:<N> or caller forced key_encoding='token_id', verify echoed tokens if lookup exists
        assert isinstance(tokens_field, list)
        for tok_str, tid in zip(tokens_field, seq):
            if not lookup.matches_echoed_token(tid, tok_str):
                raise ValueError(
                    "Echoed token strings do not match prompt token IDs (possible extra BOS or tokenizer mismatch)"
                )

    for row_idx, pos in enumerate(scored_pos):
        # Mask position j-1 predicts prompt token j.
        probs = top[pos + 1]
        mapped_lp: dict[int, float] = {}
        key_to_tid: dict[str, int | None] = {}

        for key, lp_val in probs.items():
            if resolved_encoding == "vllm_token_id":
                tid: int | None = int(_VLLM_TID_RE.fullmatch(key).group(1))  # type: ignore[union-attr]
            elif resolved_encoding == "token_id":
                tid = _parse_token_id_key(key)
            else:
                assert lookup is not None
                tid = lookup.key_to_id(key)
            key_to_tid[key] = tid
            if tid is not None:
                if tid in mapped_lp:
                    raise ValueError("Duplicate token ID in top_logprobs")
                mapped_lp[tid] = float(lp_val)

        if not mapped_lp:
            raise ValueError(
                f"All top_logprobs keys unmapped at scored position {int(pos)} "
                f"(resolved key_encoding={resolved_encoding!r}; check --tokenizer or --key-encoding)"
            )

        t_row = [int(t) for t in teacher_ids[pos]]
        t_set = set(t_row)
        for j, tid in enumerate(t_row):
            if tid in mapped_lp:
                known[row_idx, j] = True
                s_lp[row_idx, j] = mapped_lp[tid]

        extra_mass = 0.0
        for tid, lp_val in mapped_lp.items():
            if tid not in t_set:
                extra_mass += math.exp(lp_val)
        q_extra[row_idx] = extra_mass

        best_key = max(probs, key=lambda k: float(probs[k]))
        best_tid = key_to_tid.get(best_key)
        hits += int(best_tid is not None and best_tid == t_row[0])

    return s_lp, known, q_extra, hits


def _student_topk_logsumexp(s_lp: np.ndarray) -> np.ndarray:
    """Compute log(sum(exp(s_lp))) accurately near 0 using log1p on non-max terms."""
    if s_lp.shape[-1] == 0:
        return np.full(s_lp.shape[:-1], -np.inf, dtype=np.float64)
    max_idx = np.argmax(s_lp, axis=-1, keepdims=True)
    m = np.take_along_axis(s_lp, max_idx, axis=-1)
    all_neg_inf = ~np.isfinite(m.squeeze(-1))
    safe_m = np.where(np.isfinite(m), m, 0.0)
    diff = np.where(np.isfinite(s_lp), s_lp - safe_m, -np.inf)
    mask_rest = np.ones_like(s_lp, dtype=bool)
    np.put_along_axis(mask_rest, max_idx, False, axis=-1)
    rest = np.sum(np.where(mask_rest & np.isfinite(diff), np.exp(diff), 0.0), axis=-1)
    out = safe_m.squeeze(-1) + np.log1p(rest)
    return np.where(all_neg_inf, -np.inf, out)


def _student_interval_bounds(
    s_known: np.ndarray,
    s_known_lse: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enclose student logprobs and probabilities under FP32/API rounding uncertainty.

    Models student rounding uncertainty strictly from the student distribution (never from
    teacher tail mass) across ALL residual regimes, because OpenAI-compatible servers compute
    logprobs in FP32 and serialize JSON floats parsed into Python float64. Legitimate models
    whose FP32 logprobs round slightly above true values (whether residual is below or above
    `_FP32_SUM_TOL`) therefore still yield a strict, finite interval lower bound while true
    unit-mass violations (`> 1 + _FP32_SUM_TOL`) fail closed.
    """
    s_f64 = np.asarray(s_known, dtype=np.float64)
    if np.any(np.isnan(s_f64) | (s_f64 > 0.0)):
        raise ValueError("Invalid top-K log probability")
    fp32_eps = float(np.finfo(np.float32).eps)
    # Carry at least 1 FP32 ULP of rounding uncertainty across all residuals (not only <= 1e-5),
    # plus any positive unit-mass overshoot (s_known_lse > 0) independently of teacher tail mass.
    row_eps = np.maximum(fp32_eps, np.maximum(0.0, s_known_lse) + fp32_eps)
    finite = np.isfinite(s_f64)
    scale = np.broadcast_to(np.asarray(row_eps)[..., None], s_f64.shape)
    rad = np.zeros_like(s_f64)
    rad[finite] = scale[finite] * np.maximum(1.0, np.abs(s_f64[finite]))
    lp_s_lo = s_f64 - rad
    lp_s_hi = np.minimum(0.0, s_f64 + rad)
    q_lo = np.exp(lp_s_lo)
    q_hi = np.exp(lp_s_hi)
    if np.any(q_lo.sum(axis=-1) > 1.0 + 1e-12):
        raise ValueError("Top-K probabilities exceed unit mass")
    return lp_s_lo, lp_s_hi, q_lo, q_hi


def _compute_intersection_tail_kl_lower_bound(
    teacher_topk_lp: np.ndarray,
    student_topk_lp: np.ndarray,
    teacher_tail_mass: np.ndarray,
    known_mask: np.ndarray,
    q_extra: np.ndarray,
) -> np.ndarray:
    """Exact intersection + two-bin residual KL lower bound, in nats.

    Partitions vocabulary V into:
      1. Individual shared bins {v} for v in I = T cap S (known_mask == True)
      2. Extra student bin B = S \\ T with known student mass q_extra and unknown teacher mass x in [0, p_tail]
      3. Unobserved remainder bin C = V \\ S with student mass q_rem = Q_R - q_extra and teacher mass P_R - x

    Minimizing phi(x, q_extra) + phi(P_R - x, q_rem) over x in [0, p_tail] gives the unique convex minimizer:
      x* = min(p_tail, P_R * q_extra / Q_R),
    which decomposes cleanly as:
      phi(P_R, Q_R) + P_R * KL_Bern(x* / P_R || q_extra / Q_R).

    Student logprobs always carry conservative FP32 interval uncertainty across all residuals so
    FP32-quantized API logprobs parsed as float64 never produce an invalid KL overshoot.
    """
    t = np.asarray(teacher_topk_lp)
    s = np.asarray(student_topk_lp, dtype=np.float64)
    tail = np.asarray(teacher_tail_mass)
    known = np.asarray(known_mask, dtype=bool)
    qe = np.asarray(q_extra, dtype=np.float64)
    if not t.ndim or t.shape != s.shape or known.shape != t.shape or tail.shape != t.shape[:-1] or qe.shape != tail.shape:
        raise ValueError("Intersection KL input shape mismatch")
    if np.any(~np.isfinite(qe) | (qe < 0.0) | (qe > 1.0 + _FP32_SUM_TOL)):
        raise ValueError("Invalid extra student probability mass")

    # Validate student logprobs and total observed student mass (shared + extra) for all callers.
    s_known = np.where(known, s, -np.inf)
    if np.any(np.isnan(s_known) | (s_known > 0.0)):
        raise ValueError("Invalid top-K log probability")
    s_known_lse = _student_topk_logsumexp(s_known)
    if np.any(s_known_lse > math.log1p(_FP32_SUM_TOL) + 1e-12):
        raise ValueError("Top-K probabilities exceed unit mass")
    s_known_sum = np.where(np.isfinite(s_known_lse), np.exp(s_known_lse), 0.0)
    if np.any(s_known_sum + qe > 1.0 + _FP32_SUM_TOL):
        raise ValueError("Top-K probabilities exceed unit mass")

    lp_t_lo, lp_t_hi, p_lo, p_hi = tp._log_and_mass_bounds(t)
    lp_s_lo, lp_s_hi, q_lo, q_hi = _student_interval_bounds(s_known, s_known_lse)

    # 1. Conservative FP32-safe shared bins + 1-bin lumped residual phi(P_R, Q_R) across ALL residuals.
    tol = max(1e-12, float(np.finfo(tail.dtype).eps) if tail.dtype.kind == "f" else 0.0)
    if (
        np.any(~np.isfinite(tail) | (tail < 0) | (tail > 1))
        or np.any(tail + p_lo.sum(-1) > 1 + tol)
        or np.any(tail + p_hi.sum(-1) < 1 - tol)
    ):
        raise ValueError("Inconsistent teacher tail mass")
    t_above = known & (lp_t_lo > lp_s_hi)
    t_below = known & (lp_t_hi < lp_s_lo)
    p_k = np.where(t_above, p_lo, np.where(t_below, p_hi, 0.0))
    q_k = np.where(t_above, q_hi, np.where(t_below, q_lo, 0.0))
    lp_p_k = np.where(t_above, lp_t_lo, np.where(t_below, lp_t_hi, 0.0))
    lp_q_k = np.where(t_above, lp_s_hi, np.where(t_below, lp_s_lo, 0.0))
    act_k = p_k > 0
    terms_k = np.array(q_k - p_k, dtype=np.float64, copy=True)
    if np.any(act_k):
        terms_k[act_k] += p_k[act_k] * (lp_p_k[act_k] - lp_q_k[act_k])
    pr_lo_r = np.maximum(0.0, 1.0 - np.where(known, p_hi, 0.0).sum(axis=-1))
    pr_hi_r = np.maximum(0.0, 1.0 - np.where(known, p_lo, 0.0).sum(axis=-1))
    qr_lo_r = np.maximum(0.0, 1.0 - np.where(known, q_hi, 0.0).sum(axis=-1))
    qr_hi_r = np.maximum(0.0, 1.0 - np.where(known, q_lo, 0.0).sum(axis=-1))
    pr_r = np.where(pr_lo_r > qr_hi_r, pr_lo_r, np.where(pr_hi_r < qr_lo_r, pr_hi_r, 0.0))
    qr_r = np.where(pr_lo_r > qr_hi_r, qr_hi_r, np.where(pr_hi_r < qr_lo_r, qr_lo_r, 0.0))
    act_r = pr_r > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_pr = np.where(act_r, pr_r, 1.0)
        safe_qr = np.where(act_r, qr_r, 1.0)
        terms_r = np.where(act_r, (qr_r - pr_r) + pr_r * (np.log(safe_pr) - np.log(safe_qr)), qr_r - pr_r)
    base_kl = np.maximum(0.0, terms_k.sum(axis=-1) + terms_r)

    if not np.all(np.isfinite(base_kl)):
        raise ValueError("Divergent or unrepresentable student tail")

    # Fast path: full overlap or no student mass outside teacher top-K.
    if np.all(known) or not np.any(qe > 0.0):
        return base_kl

    # 2. Non-negative two-bin excess: P_R * KL_Bern(alpha_hi || beta_lo).
    # Conservative interval bounds ensure float32/float64 rounding never overestimates exact KL.
    pr_lo = pr_lo_r
    qr_hi = qr_hi_r

    tail_tol = max(1e-12, float(np.finfo(tail.dtype).eps) if tail.dtype.kind == "f" else 0.0)
    t_tol = max(1e-12, float(np.finfo(t.dtype).eps) if t.dtype.kind == "f" else 0.0)
    p_tail_hi = np.minimum(pr_lo, np.asarray(tail, dtype=np.float64) + tail_tol + t.shape[-1] * t_tol)

    # Account for FP32 logprob rounding on the summed extra-token mass q_extra via Jensen entropy bound,
    # and floor q_rem at _FP32_SUM_TOL so confident wrong tokens stay finite and strictly conservative.
    fp32_eps = float(np.finfo(np.float32).eps)
    m_extra_cap = float(max(int(t.shape[-1]), 64))
    safe_qe = np.where(qe > 0.0, qe, 1.0)
    qe_rad = np.where(
        qe > 0.0,
        fp32_eps * (qe + qe * np.maximum(0.0, np.log(m_extra_cap / safe_qe))),
        0.0,
    )
    qe_conservative = np.maximum(0.0, qe - qe_rad)
    q_rem_safe = np.minimum(qr_hi, np.maximum(qr_hi - qe_conservative, _FP32_SUM_TOL))
    q_e_lo = np.maximum(0.0, qr_hi - q_rem_safe)

    active = (~np.all(known, axis=-1)) & (pr_lo > 0.0) & (qr_hi > 0.0) & (q_e_lo > 0.0) & (q_rem_safe > 0.0)
    if not np.any(active):
        return base_kl

    extra_kl = np.zeros_like(base_kl, dtype=np.float64)
    pr_a = pr_lo[active]
    qr_a = qr_hi[active]
    pt_a = p_tail_hi[active]
    qe_a = q_e_lo[active]

    beta = np.clip(qe_a / qr_a, 0.0, 1.0)
    alpha = np.minimum(beta, np.clip(pt_a / pr_a, 0.0, 1.0))
    need = (alpha < beta) & (beta > 0.0) & (beta < 1.0)
    if np.any(need):
        a = alpha[need]
        b = beta[need]
        term1 = np.where(a > 0.0, a * (np.log(np.where(a > 0.0, a, 1.0)) - np.log(b)), 0.0)
        one_m_a = np.maximum(0.0, 1.0 - a)
        one_m_b = np.maximum(1e-300, 1.0 - b)
        term2 = np.where(one_m_a > 0.0, one_m_a * (np.log(np.where(one_m_a > 0.0, one_m_a, 1.0)) - np.log(one_m_b)), 0.0)
        bern_kl = np.maximum(0.0, term1 + term2)
        sub_extra = np.zeros_like(pr_a)
        sub_extra[need] = pr_a[need] * bern_kl
        extra_kl[active] = sub_extra

    return np.maximum(0.0, base_kl + extra_kl)


def score_openai_compatible_server(
    *,
    teacher_pack_dir: Path,
    api_base: str,
    model_name: str,
    api_key: str = "EMPTY",
    timeout: float = 120.0,
    expected_teacher: str = "",
    tokenizer: Any = None,
    key_encoding: str = "auto",
) -> tuple[dict[str, dict[str, Any]], float, dict[str, Any]]:
    manifest, rows, tokens, mask, tk_ids, tk_lp, t_tail = _public_pack(teacher_pack_dir)
    if expected_teacher and manifest["teacher_repo"] != expected_teacher:
        raise ValueError("Requested teacher does not match the pack")
    url = api_base.rstrip("/") + "/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    k_val = int(tk_ids.shape[-1])
    lookup = _coerce_tokenizer_lookup(tokenizer)

    dom_kl_sum: dict[str, float] = {}
    dom_tok_cnt: dict[str, int] = {}
    dom_row_cnt: dict[str, int] = {}
    top1_hits = 0
    top1_total = 0
    known_slots = 0
    total_slots = 0
    mass_cov_sum = 0.0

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
        try:
            s_lp, known_mask, q_extra, hits = _echo_probs(
                lp_blk, seq, m_row, tk_ids[i], tokenizer=lookup, key_encoding=key_encoding
            )
        except _NeedsTokenizerError as exc:
            if lookup is not None:
                raise
            try:
                from transformers import AutoTokenizer
                auto_tok = AutoTokenizer.from_pretrained(
                    manifest["teacher_repo"],
                    revision=manifest["teacher_revision"],
                    trust_remote_code=False,
                )
                lookup = _TokenizerLookup(auto_tok)
            except Exception as tok_exc:
                raise ValueError(
                    "Server returned decoded string logprob keys and auto-loading teacher tokenizer "
                    f"{manifest['teacher_repo']}@{manifest['teacher_revision'][:12]} failed; "
                    f"pass --tokenizer <hf_repo_or_local_dir> ({tok_exc})"
                ) from exc
            s_lp, known_mask, q_extra, hits = _echo_probs(
                lp_blk, seq, m_row, tk_ids[i], tokenizer=lookup, key_encoding=key_encoding
            )

        top1_hits += hits
        top1_total += len(scored_pos)
        known_slots += int(np.sum(known_mask))
        total_slots += int(known_mask.size)

        row_t_lp = tk_lp[i, scored_pos]
        row_t_tail = t_tail[i, scored_pos]
        t_probs = np.exp(np.asarray(row_t_lp, dtype=np.float64))
        t_topk_sum = np.maximum(1e-300, np.sum(t_probs, axis=-1))
        t_known_sum = np.sum(np.where(known_mask, t_probs, 0.0), axis=-1)
        mass_cov_sum += float(np.sum(np.clip(t_known_sum / t_topk_sum, 0.0, 1.0)))

        kls = _compute_intersection_tail_kl_lower_bound(
            row_t_lp,
            s_lp,
            row_t_tail,
            known_mask,
            q_extra,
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
    if total_slots > 0 and known_slots == 0:
        raise ValueError(
            "Zero teacher top-K overlap across all scored positions (topk_coverage_rate=0); "
            "check served model, --tokenizer, and --key-encoding"
        )
    top1_rate = (top1_hits / top1_total) if top1_total > 0 else None
    out_manifest = dict(manifest)
    out_manifest["tail_bound_method"] = TAIL_BOUND_METHOD
    out_manifest["topk_coverage_rate"] = round(known_slots / total_slots, 6) if total_slots > 0 else 0.0
    out_manifest["topk_mass_coverage"] = round(mass_cov_sum / top1_total, 6) if top1_total > 0 else 0.0
    return by_domain, top1_rate, out_manifest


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
                "active_weight_bytes", "total_params", "footprint_scope", "disk_bpw",
                "mtp_excluded_gib", "visual_excluded_gib", "container_overhead_gib"):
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
        gpu_vram_gib=rc._opt_float(meta.get("gpu_vram_gib")),
        ram_offload_gib=rc._opt_float(meta.get("ram_offload_gib")),
        offload_note=meta.get("offload_note") if isinstance(meta.get("offload_note"), str) else None,
        mtp_excluded_gib=rc._opt_float(meta.get("mtp_excluded_gib")),
        visual_excluded_gib=rc._opt_float(meta.get("visual_excluded_gib")),
        container_overhead_gib=rc._opt_float(meta.get("container_overhead_gib")),
    )


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--suite" in raw_argv or any(a.startswith("--suite=") for a in raw_argv):
        if __package__:
            from .exact_runner import run_exact_full_standard_cli
        else:
            from exact_runner import run_exact_full_standard_cli
        return run_exact_full_standard_cli(raw_argv)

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
    ap.add_argument("--mtp-excluded-gib", type=float, default=None, help="Optional excluded MTP weight size on disk (GiB)")
    ap.add_argument("--visual-excluded-gib", type=float, default=None, help="Optional excluded vision weight size on disk (GiB)")
    ap.add_argument("--container-overhead-gib", type=float, default=None, help="Optional container/header padding overhead on disk (GiB)")
    ap.add_argument("--effective-bpw", type=float, default=None, help="Effective bits per weight")
    ap.add_argument("--routed-bpw", type=float, default=None, help="Routed expert bits per weight (MoE)")
    ap.add_argument("--hardware", default="local-gpu", help="GPU/system descriptor (e.g. rtx4090-24g)")
    ap.add_argument("--submitter", default="community", help="GitHub/HF handle of submitter")
    ap.add_argument("--teacher-pack", type=Path, default=None, help="Path to downloaded public teacher pack")
    ap.add_argument("--api-base", default="", help="OpenAI-compatible API base URL (for --format openai-api)")
    ap.add_argument("--api-model", default="", help="Served model name for --format openai-api")
    ap.add_argument("--api-key", default="EMPTY", help="Optional Bearer token for --api-base")
    ap.add_argument(
        "--key-encoding",
        choices=("auto", "token_id", "decoded_string"),
        default="auto",
        help="How server top_logprobs keys are encoded (auto, token_id, or decoded_string)",
    )
    ap.add_argument(
        "--tokenizer",
        default="",
        help=(
            "Optional HF repo or local tokenizer directory for mapping decoded string logprob keys "
            "(auto-loads pinned teacher tokenizer only if server returns string keys)"
        ),
    )
    ap.add_argument(
        "--from-summary",
        type=Path,
        default=None,
        help="Seal an existing precomputed local scores/summary.json into a PR submission (does NOT run inference)",
    )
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
        if args.disk_size_gib is None or not vs._number(args.disk_size_gib, 0.1, 2000.0):
            ap.error("--disk-size-gib (in [0.1, 2000.0]) is required for --format openai-api")
        if not re.fullmatch(r"[0-9a-f]{40}", (args.commit_sha or "").strip()):
            ap.error(
                "--commit-sha must be a full 40-hex HuggingFace commit SHA for --format openai-api "
                "(validated before scoring)"
            )
        # Fail-fast footprint & host-offload split check BEFORE hitting the inference server
        pre_fam: str | None = None
        m_path = args.teacher_pack / "manifest.json"
        if m_path.is_file():
            try:
                pre_fam = _family(json.loads(m_path.read_bytes()))
            except Exception:
                pre_fam = None
        if pre_fam is None and args.model:
            for fk_cand, snap in vs.TEACHERS.items():
                if snap[0] == args.model:
                    pre_fam = fk_cand
                    break
        pre_excl = (
            float(args.mtp_excluded_gib or 0.0)
            + float(args.visual_excluded_gib or 0.0)
            + float(args.container_overhead_gib or 0.0)
        )
        if pre_fam in vs.OFFLOADED_FAMILIES:
            tbl_name, lo_ram, hi_ram = vs.OFFLOADED_FAMILIES[pre_fam]
            if args.gpu_vram_gib is None or args.ram_offload_gib is None:
                ap.error(
                    f"offloaded family {pre_fam!r} ({tbl_name}) requires both --gpu-vram-gib and "
                    f"--ram-offload-gib (in [{lo_ram}, {hi_ram}] GiB) before scoring"
                )
            if not (vs._number(args.ram_offload_gib, lo_ram, hi_ram)):
                ap.error(
                    f"offloaded family {pre_fam!r} ({tbl_name}) --ram-offload-gib ({args.ram_offload_gib}) "
                    f"must be within [{lo_ram}, {hi_ram}] GiB"
                )
        if args.gpu_vram_gib is not None or args.ram_offload_gib is not None:
            if args.gpu_vram_gib is None or args.ram_offload_gib is None:
                ap.error("--gpu-vram-gib and --ram-offload-gib must both be provided together")
            if not (vs._number(args.gpu_vram_gib, 0.0, 2000.0) and float(args.gpu_vram_gib) > 0.0):
                ap.error("--gpu-vram-gib must be a finite positive number in (0, 2000]")
            if not vs._number(args.ram_offload_gib, 0.0, 2000.0):
                ap.error("--ram-offload-gib must be a finite non-negative number in [0, 2000]")
            if abs((float(args.gpu_vram_gib) + float(args.ram_offload_gib) + pre_excl) - float(args.disk_size_gib)) > 0.1:
                ap.error(
                    f"--gpu-vram-gib ({args.gpu_vram_gib}) + --ram-offload-gib ({args.ram_offload_gib})"
                    + (f" + excluded_aux ({pre_excl:.3f})" if pre_excl > 0.0 else "")
                    + f" must equal --disk-size-gib ({args.disk_size_gib}) within 0.1 GiB"
                )

        by_dom, top1, manifest = score_openai_compatible_server(
            teacher_pack_dir=args.teacher_pack,
            api_base=args.api_base,
            model_name=args.api_model or args.quant,
            api_key=args.api_key,
            expected_teacher=args.model,
            tokenizer=args.tokenizer or None,
            key_encoding=args.key_encoding,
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
            mtp_excluded_gib=args.mtp_excluded_gib,
            visual_excluded_gib=args.visual_excluded_gib,
            container_overhead_gib=args.container_overhead_gib,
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
            tail_bound_method=str(manifest["tail_bound_method"]) if manifest.get("tail_bound_method") else None,
            topk_coverage_rate=manifest.get("topk_coverage_rate"),
            topk_mass_coverage=manifest.get("topk_mass_coverage"),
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
