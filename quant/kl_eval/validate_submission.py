#!/usr/bin/env python3
"""Automated CI validator for QuantMark community PR submissions.

Validates JSON files under `submissions/<model>/<provider>/<quant>.json`:
  1. Schema version & required fields check (`quantmark-submission-v1.0`)
  2. Deterministic `run_digest_sha256` verification (catches hand-edited numbers)
  3. Public hygiene check (zero local paths, clean typography, valid provenance)
  4. Domain & metric consistency (exact `macro_all_kl` & `fidelity_pct` recomputation, bounds)
  5. Clean-base contamination check (rejects abliterated/uncensored repos in clean-base slots)
  6. Per-row receipts that reproduce the domain numbers (required for `full_standard`, schema v1.1)
  7. Optional `--check-hf` live HuggingFace HTTP-200 repo verification

CLI:
    python3 -m quant.kl_eval validate submissions/qwen4/unsloth/ud-q4-k-xl.json
    python3 -m quant.kl_eval validate --check-hf submissions/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __package__:
    from . import render_card as rc
    from .schema import CORPUS_VERSION, DOMAINS, CANARY_DOMAINS
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import render_card as rc
    from schema import CORPUS_VERSION, DOMAINS, CANARY_DOMAINS

SCHEMA_VERSION = "quantmark-submission-v1.0"
SCHEMA_VERSION_V11 = "quantmark-submission-v1.1"  # adds per-row receipts
SCHEMA_VERSIONS = (SCHEMA_VERSION, SCHEMA_VERSION_V11)
LOGIT_HASH_SPEC = "argmax_i32_top1lp_q100_v1"
ROW_RECEIPT_KEYS = {"row_id", "domain", "slice", "scored_tokens", "row_kl", "row_top1_pct", "row_logit_hash"}
RECEIPT_FIELDS = ("logit_hash_spec", "row_receipts_sha256", "row_receipts")
VALID_FORMATS = {"gguf", "exl3", "nvfp4", "int4", "int8", "fp8", "fp8-fp4", "fp8-mxfp4", "bf16", "awq", "mlx", "exlr8", "exlr8-v2", "fitq", "fitq2", "fitqp", "ftq", "lamq", "utq", "htr", "rad", "mxfp4", "stq"}
# First exact full_standard packs (2026-12-23) for models that scale their output. Muse had no output
# scaling, and the runner of that time capped Gemma student logits twice. Scores made with them are wrong.
RETIRED_PACK_SHA256 = {
    "4ccec51de1d612cc62395b9e856c390072f2329521bc2179950d1904a769b499": "muse-glimmer-30b",
    "9db44516fbd800d37d7b9ef3bc057e4925fd5867ceb1747753971768b276fc24": "gemma4-26b",
    "7cb5cb6bf74b83af908884d1eba4e1137ad24ba41df712ffda233a10e42eb3b9": "gemma4-31b",
}


def retired_pack_error(*pack_sha256: Any) -> str:
    """Message if any of these pack hashes is retired, else an empty string."""
    for sha in pack_sha256:
        if family := RETIRED_PACK_SHA256.get(str(sha or "").strip().lower()):
            return (f"scored with a retired {family} full_standard teacher pack (wrong output scaling). "
                    "Update quantmark, download the pack again and score again")
    return ""



VALID_KL_MODE_RE = re.compile(r"^(exact_full_vocab|topk_api_k\d+)$")
HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
ABLITERATED_RE = re.compile(r"(abliterat|uncensored|heretic|derestricted)", re.IGNORECASE)

# The pinned teacher snapshots used by the public v1 family runners.
TEACHERS = {
    "qwen4": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", "bf16"),
    "qwen38": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "bf16"),
    "glm53": ("zai-org/GLM-5.3-Flash-BF16", "f9fed3bbc82291073373d67452e9f25317ef7577", "bf16"),
    "glm54": ("zai-org/GLM-5.4-BF16", "a546af7b525aac32187222e5fcff6a67ed960a08", "bf16"),
    "ds41": ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "1589ebaad349c28fa53ee02584ff0b48c1728522", "fp8_fp4_official"),
    "gemma4-26b": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", "bf16"),
    "gemma4-31b": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", "bf16"),
    "mistral5-nano": ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "734979ee6f2e51b194a223139ce58b00f7a6dde2", "bf16"),
    "muse-glimmer-30b": ("meta-models/Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa", "bf16"),
}
# Families whose official source checkpoint uses mixed FP8/FP4 weights computed in BF16.
TEACHER_ALLOWED_DTYPES: dict[str, set[str]] = {
    "ds41": {"fp8_fp4_official", "bf16"},
    "mistral5-nano": {"fp8_mxfp4_official", "bf16"},
}
# Families with mandatory host-RAM offload tables (PLE / Engram):
# (table_name, min_ram_offload_gib, max_ram_offload_gib) matching FAMILY_FOOTPRINT_SPECS.
OFFLOADED_FAMILIES: dict[str, tuple[str, float, float]] = {
    "qwen4": ("PLE", 5.0, 42.0),
    "ds41": ("Engram", 40.0, 420.0),
}
# MTP weights in each pinned teacher snapshot, counted from its safetensors headers.
# ds41 and mistral5-nano pack two FP4 expert weights per byte: both are counted, their
# quantization scales are not.
TEACHER_MTP_PARAMS: dict[str, int] = {
    "qwen4": 858_624_768,
    "qwen38": 424_699_392,
    "glm53": 7_432_592_416,
    "glm54": 9_952_920_576,
    "ds41": 14_225_362_530,
    "gemma4-26b": 0,
    "gemma4-31b": 0,
    "mistral5-nano": 3_300_300_288,
    "muse-glimmer-30b": 0,
}
# pack_corpus: seven public fast rows per domain and fourteen extension rows.
MIN_ROWS = {"fast_core": 7, "full_standard": 21, "full_release": 21}
SHA = re.compile(r"[0-9a-f]{64}")
PRIVATE_TEXT = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:^|[\s:=])(?:[A-Z]:[/\\]|~/|/(?:Users|home|root|tmp|mnt|srv|var|opt)/)"
    r"|(?<![\d.])(?:10|127|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d+\.\d+"
    r"|(?:hf_|gh[pousr]_|github_pat_|sk-|xox[baprs]-|AKIA)[\w-]{8,}|bearer\s+\S+"
    r"|(?:api[_-]?key|password|secret|token)\s*[:=]|private[_-]vault|(?:^|[^\w]|_)dgx\d+(?:\b|_)",
    re.I,
)


MAX_MTP_EXCLUDED_GIB: float = 32.0
MAX_VISUAL_EXCLUDED_GIB: float = 5.0
MAX_CONTAINER_OVERHEAD_GIB: float = 2.0


def mtp_excluded_limit_gib(family: str) -> float:
    """Maximum permitted mtp_excluded_gib for a family: teacher MTP weights in BF16 (+1%), at 3 decimals."""
    return min(MAX_MTP_EXCLUDED_GIB, round(TEACHER_MTP_PARAMS.get(family, 0) * 2 * 1.01 / 1024**3, 3))


def aux_excluded_limit_gib(family: str) -> float:
    """Maximum permitted sum of excluded auxiliary/container weights (MTP + visual + container overhead)."""
    return round(mtp_excluded_limit_gib(family) + MAX_VISUAL_EXCLUDED_GIB + MAX_CONTAINER_OVERHEAD_GIB, 3)


def mtp_excluded_error(family: str, mtp_excluded_gib: Any) -> str:
    """Check the MTP size credit: at most MAX_MTP_EXCLUDED_GIB and at most the teacher's MTP weights in BF16 (+1%)."""
    if mtp_excluded_gib is None:
        return ""
    if not _number(mtp_excluded_gib, 0.0, MAX_MTP_EXCLUDED_GIB):
        return f"mtp_excluded_gib outside [0.0, {MAX_MTP_EXCLUDED_GIB:.1f}]"
    # The board stores three decimals, so compare at that precision in both gates.
    limit = mtp_excluded_limit_gib(family)
    if round(mtp_excluded_gib, 3) <= limit:
        return ""
    return (
        f"mtp_excluded_gib={mtp_excluded_gib:.3f} exceeds the {family} limit of {limit:.3f} GiB "
        "(all teacher MTP weights in BF16); count other weights in gpu_vram_gib and leave separate "
        "draft model files out of disk_size_gib"
    )


def compute_run_digest(payload: dict[str, Any]) -> str:
    """Bind the full submission except the digest itself. This is not an attestation."""
    canonical = {k: v for k, v in payload.items() if k != "run_digest_sha256"}
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _row_receipt_errors(data: dict[str, Any], where: str) -> list[str]:
    """Check that the per-row receipts are well formed and reproduce the submitted domain numbers.

    Without this, honest rows could pass the spot check while the headline numbers say something else.
    """
    if data.get("schema_version") != SCHEMA_VERSION_V11 or data.get("kl_mode") != "exact_full_vocab":
        return [f"{where}: row receipts require {SCHEMA_VERSION_V11} and exact_full_vocab"]
    rows = data.get("row_receipts")
    if data.get("logit_hash_spec") != LOGIT_HASH_SPEC:
        return [f"{where}: logit_hash_spec must be {LOGIT_HASH_SPEC!r}"]
    if not isinstance(rows, list) or not rows:
        return [f"{where}: row_receipts must be a non-empty list"]
    sums = {d: [0, 0, 0.0, 0.0] for d in DOMAINS}  # rows, tokens, KL * tokens, top-1 % * tokens
    seen: set[str] = set()
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or set(row) != ROW_RECEIPT_KEYS
                or not isinstance(row["row_id"], str) or not row["row_id"].strip() or row["row_id"] in seen
                or not isinstance(row["domain"], str) or row["domain"] not in sums
                or not isinstance(row["slice"], str) or not row["slice"].strip()
                or type(row["scored_tokens"]) is not int or row["scored_tokens"] < 1
                or not _number(row["row_kl"], 0., 100.) or not _number(row["row_top1_pct"], 0., 100.)
                or not isinstance(row["row_logit_hash"], str) or not SHA.fullmatch(row["row_logit_hash"])):
            return [f"{where}: invalid or duplicate row receipt at index {i}"]
        seen.add(row["row_id"])
        acc, tok = sums[row["domain"]], row["scored_tokens"]
        acc[0] += 1
        acc[1] += tok
        acc[2] += row["row_kl"] * tok
        acc[3] += row["row_top1_pct"] * tok
    if data.get("row_receipts_sha256") != canonical_sha256(rows):
        return [f"{where}: row_receipts_sha256 mismatch"]
    errs = []
    by_dom = data.get("by_domain")
    for dom, (n, tok, kl, _) in sums.items():
        stats = by_dom.get(dom) if isinstance(by_dom, dict) else None
        if (not isinstance(stats, dict) or stats.get("rows") != n or stats.get("scored_tokens") != tok or not tok
                or not _number(stats.get("mean_kl"), 0., 15.) or abs(stats["mean_kl"] - kl / tok) > 1e-5):
            errs.append(f"{where}: row receipts do not reproduce by_domain[{dom}]")
    top1 = sum(v[3] for v in sums.values()) / sum(v[1] for v in sums.values()) / 100.0
    if not _number(data.get("top1_match_rate"), 0., 1.) or abs(data["top1_match_rate"] - top1) > 1e-4:
        errs.append(f"{where}: row receipts do not reproduce top1_match_rate")
    return errs


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _number(value, low, high):
    return type(value) in (float, int) and low <= value <= high and math.isfinite(value)


def check_hf_repo_live(hf_repo: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Verify HuggingFace model repo exists live (HTTP 200)."""
    url = f"https://huggingface.co/api/models/{hf_repo}"
    req = urllib.request.Request(url, headers={"User-Agent": "quantmark-ci-validator/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return (resp.status == 200), f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, str(e)


def validate_submission_dict(
    data: dict[str, Any],
    *,
    where: str = "submission.json",
    check_hf: bool = False,
    allow_modified_base: bool = False,
) -> list[str]:
    """Return list of validation errors (empty list = VALID)."""
    errs: list[str] = []

    if not isinstance(data, dict):
        return [f"{where}: root JSON must be an object"]

    if data.get("schema_version") not in SCHEMA_VERSIONS:
        errs.append(f"{where}: schema_version must be one of {SCHEMA_VERSIONS}, got {data.get('schema_version')!r}")

    req_str = (
        "model_family", "teacher_revision", "teacher_dtype", "tokenizer_hash",
        "slice", "scoring_mode", "trust_tier",
        "teacher_repo",
        "slug",
        "display_label",
        "provider",
        "format",
        "hf_repo",
        "commit_sha",
        "corpus_version",
        "corpus_sha256",
        "kl_mode",
        "runner",
        "run_digest_sha256",
    )
    for k in req_str:
        v = data.get(k)
        if not isinstance(v, str) or not v.strip():
            errs.append(f"{where}: missing or empty required string field {k!r}")

    opt_str = {
        "quant_file", "file_sha256", "generated_at_utc", "hardware", "submitter",
        "tail_bound_method",
    }
    allowed = set(req_str) | opt_str | {
        "schema_version", "top1_match_rate", "suite_complete", "topk_k", "effective_bpw",
        "disk_size_gib", "routed_bpw", "macro_all_kl", "by_domain", "fidelity_pct",
        "gpu_vram_gib", "ram_offload_gib", "offload_note",
        "mtp_excluded_gib", "visual_excluded_gib", "container_overhead_gib",
        "topk_coverage_rate", "topk_mass_coverage", *RECEIPT_FIELDS,
    }
    if data.keys() - allowed or any(not isinstance(data[k], str) for k in opt_str & data.keys()):
        errs.append(f"{where}: unsupported submission fields or types")
    offload_note = data.get("offload_note")
    if offload_note is not None and (not isinstance(offload_note, str) or len(offload_note.strip()) > 80):
        errs.append(f"{where}: offload_note must be a string up to 80 characters")
    if data.get("trust_tier") != "community":
        errs.append(f"{where}: trust_tier must be community")
    fam_key = str(data.get("model_family"))
    expected_teacher = TEACHERS.get(fam_key)
    teacher = tuple(data.get(k) for k in ("teacher_repo", "teacher_revision", "teacher_dtype"))
    allowed_dtypes = TEACHER_ALLOWED_DTYPES.get(fam_key)
    teacher_ok = (
        expected_teacher is not None
        and teacher[0] == expected_teacher[0]
        and teacher[1] == expected_teacher[1]
        and (teacher[2] == expected_teacher[2] or (allowed_dtypes is not None and teacher[2] in allowed_dtypes))
    )
    if not teacher_ok:
        errs.append(f"{where}: unknown teacher snapshot or precision")
    if data.get("corpus_version") != CORPUS_VERSION:
        errs.append(f"{where}: unknown corpus version")
    for key in ("corpus_sha256", "tokenizer_hash", "file_sha256"):
        if key == "file_sha256" and data.get(key, "") == "":
            continue
        if not SHA.fullmatch(str(data.get(key, ""))):
            errs.append(f"{where}: invalid {key}")
    if retired := retired_pack_error(data.get("corpus_sha256")):
        errs.append(f"{where}: {retired}")
    commit_sha = str(data.get("commit_sha") or "")
    if not re.fullmatch("[a-f0-9]{40}", commit_sha):
        errs.append(f"{where}: commit_sha must be a full 40-hex commit SHA (got {commit_sha!r})")
    split = str(data.get("slice"))
    if split not in MIN_ROWS or data.get("suite_complete") is not (split == "full_release"):
        errs.append(f"{where}: invalid slice or suite completeness")
    if split == "full_standard" or any(f in data for f in RECEIPT_FIELDS):
        errs.extend(_row_receipt_errors(data, where))
    fmt = str(data.get("format") or "").strip().lower()
    if fmt and fmt not in VALID_FORMATS:
        errs.append(f"{where}: unsupported format {fmt!r} (expected one of {sorted(VALID_FORMATS)})")

    kl_mode = str(data.get("kl_mode") or "")
    if kl_mode and not VALID_KL_MODE_RE.match(kl_mode):
        errs.append(f"{where}: invalid kl_mode {kl_mode!r} (expected exact_full_vocab or topk_api_k<N>)")

    k = data.get("topk_k")
    exact = kl_mode == "exact_full_vocab"
    if (type(k) is not int or (k != 0 if exact else not (1 <= k <= 2**31-1 and kl_mode == f"topk_api_k{k}"))
            or data.get("scoring_mode") != ("exact_full_vocab" if exact else "topk_lower_bound")
            or (exact and data.get("runner") == "openai_compatible_api")):
        errs.append(f"{where}: inconsistent scoring_mode or topk_k")
    hf_repo = str(data.get("hf_repo") or "")
    if hf_repo and not HF_REPO_RE.match(hf_repo):
        errs.append(f"{where}: invalid hf_repo {hf_repo!r} (expected owner/repo)")

    # Reject abliterated / uncensored weights from clean-base KL leaderboard
    base_blob = f"{hf_repo} {data.get('display_label', '')} {data.get('slug', '')}"
    if not allow_modified_base and ABLITERATED_RE.search(base_blob + " " + str(data.get("quant_file", ""))):
        errs.append(
            f"{where}: abliterated/uncensored weight repo cannot be mixed into clean-base teacher KL rows"
        )

    for key, low, high in (("disk_size_gib", .1, 2000.), ("effective_bpw", .5, 32.),
                           ("routed_bpw", .5, 32.), ("top1_match_rate", 0., 1.),
                           ("topk_coverage_rate", 0., 1.), ("topk_mass_coverage", 0., 1.),
                           ("visual_excluded_gib", 0., MAX_VISUAL_EXCLUDED_GIB),
                           ("container_overhead_gib", 0., MAX_CONTAINER_OVERHEAD_GIB),
                           ("macro_all_kl", 0., 15.), ("fidelity_pct", 0., 100.)):
        if key in (
            "effective_bpw", "routed_bpw", "top1_match_rate",
            "topk_coverage_rate", "topk_mass_coverage",
            "visual_excluded_gib", "container_overhead_gib",
        ) and data.get(key) is None:
            continue
        if not _number(data.get(key), low, high):
            errs.append(f"{where}: {key} outside [{low}, {high}]")

    if data.get("tail_bound_method") == "intersection_two_bin_lumped_lower_bound":
        for cov_k in ("topk_coverage_rate", "topk_mass_coverage"):
            if data.get(cov_k) is None:
                errs.append(f"{where}: {cov_k} is required when tail_bound_method is intersection_two_bin_lumped_lower_bound")
    for cov_k in ("topk_coverage_rate", "topk_mass_coverage"):
        cov_v = data.get(cov_k)
        if cov_v is not None and _number(cov_v, 0.0, 1.0) and float(cov_v) <= 0.0:
            errs.append(f"{where}: {cov_k} must be strictly positive (> 0.0), got {cov_v}")

    if mtp_err := mtp_excluded_error(fam_key, data.get("mtp_excluded_gib")):
        errs.append(f"{where}: {mtp_err}")
    mtp_excl = float(data["mtp_excluded_gib"]) if _number(data.get("mtp_excluded_gib"), 0.0, MAX_MTP_EXCLUDED_GIB) else 0.0
    vis_excl = float(data["visual_excluded_gib"]) if _number(data.get("visual_excluded_gib"), 0.0, MAX_VISUAL_EXCLUDED_GIB) else 0.0
    ovh_excl = float(data["container_overhead_gib"]) if _number(data.get("container_overhead_gib"), 0.0, MAX_CONTAINER_OVERHEAD_GIB) else 0.0
    excl_aux = mtp_excl + vis_excl + ovh_excl
    excl_aux_r = round(round(mtp_excl, 3) + round(vis_excl, 3) + round(ovh_excl, 3), 3)
    aux_limit = aux_excluded_limit_gib(fam_key)
    if excl_aux_r > aux_limit:
        errs.append(f"{where}: excluded auxiliary/container overhead sum ({excl_aux:.3f} GiB) exceeds {aux_limit:.3f} GiB")

    gpu_vram = data.get("gpu_vram_gib")
    ram_offload = data.get("ram_offload_gib")
    offload_spec = OFFLOADED_FAMILIES.get(fam_key)
    if offload_spec is not None and (gpu_vram is None or ram_offload is None):
        tbl_name, lo_ram, hi_ram = offload_spec
        errs.append(
            f"{where}: offloaded family {fam_key!r} ({tbl_name}) requires both "
            f"gpu_vram_gib and ram_offload_gib (in [{lo_ram}, {hi_ram}] GiB)"
        )
    elif gpu_vram is not None or ram_offload is not None:
        if gpu_vram is None or ram_offload is None:
            errs.append(f"{where}: gpu_vram_gib and ram_offload_gib must both be provided together")
        else:
            vram_ok = _number(gpu_vram, 0.0, 2000.0) and float(gpu_vram) > 0.0
            ram_ok = _number(ram_offload, 0.0, 2000.0)
            if not vram_ok:
                errs.append(f"{where}: gpu_vram_gib must be a finite positive number in (0, 2000]")
            if not ram_ok:
                errs.append(f"{where}: ram_offload_gib must be a finite non-negative number in [0, 2000]")
            if offload_spec is not None and ram_ok:
                tbl_name, lo_ram, hi_ram = offload_spec
                if not (lo_ram <= float(ram_offload) <= hi_ram):
                    errs.append(
                        f"{where}: offloaded family {fam_key!r} ({tbl_name}) ram_offload_gib ({ram_offload}) "
                        f"must be within [{lo_ram}, {hi_ram}] GiB"
                    )
            if vram_ok and ram_ok and _number(data.get("disk_size_gib"), .1, 2000.):
                if abs((float(gpu_vram) + float(ram_offload) + excl_aux) - float(data["disk_size_gib"])) > 0.1:
                    errs.append(
                        f"{where}: gpu_vram_gib ({gpu_vram}) + ram_offload_gib ({ram_offload})"
                        + (f" + excluded_aux ({excl_aux:.3f})" if excl_aux > 0.0 else "")
                        + f" must equal disk_size_gib ({data['disk_size_gib']}) within 0.1 GiB"
                    )
    elif isinstance(offload_note, str) and offload_note.strip():
        errs.append(f"{where}: offload_note requires gpu_vram_gib and ram_offload_gib")
    by_dom = data.get("by_domain")
    if not isinstance(by_dom, dict) or set(by_dom) != set(DOMAINS):
        errs.append(f"{where}: expected the canonical ten public domains")
    else:
        kls = []
        for domain, stats in by_dom.items():
            if not isinstance(stats, dict) or set(stats) != {"mean_kl", "rows", "scored_tokens", "fidelity_pct", "is_canary"}:
                errs.append(f"{where}: invalid domain schema")
                continue
            rows, tokens, kl = stats["rows"], stats["scored_tokens"], stats["mean_kl"]
            if (type(rows) is not int or rows < MIN_ROWS.get(split, 1) or type(tokens) is not int or
                    tokens < rows or stats["is_canary"] is not (domain in CANARY_DOMAINS)):
                errs.append(f"{where}: invalid public inventory for {domain}")
            if (not _number(kl, 0., 15.) or not _number(stats["fidelity_pct"], 0., 100.) or
                    abs(stats["fidelity_pct"] - 100*math.exp(-kl)) > .005001):
                errs.append(f"{where}: invalid KL or fidelity for {domain}")
            else:
                kls.append(kl)
        if len(kls) == len(DOMAINS):
            macro = sum(kls)/len(kls)
            if (not _number(data.get("macro_all_kl"), 0., 15.)
                    or (data["macro_all_kl"] == 0.0 and macro > 0.0)
                    or abs(data["macro_all_kl"]-macro) > .000001
                    or not _number(data.get("fidelity_pct"), 0., 100.)
                    or abs(data["fidelity_pct"]-100*math.exp(-macro)) > .0051):
                errs.append(f"{where}: macro or fidelity does not match domains")

    # Deterministic digest check
    got_digest = str(data.get("run_digest_sha256") or "")
    exp_digest = compute_run_digest(data)
    if got_digest and got_digest != exp_digest:
        errs.append(f"{where}: run_digest_sha256 mismatch (got {got_digest[:12]}, expected {exp_digest[:12]})")

    # Public third-party FITQ / FITQ2 / FTQ gate: ONLY allow verified third-party HF repos (reject local/internal FITQ)
    fitq_blob = f"{fmt} {hf_repo} {data.get('display_label', '')} {data.get('slug', '')}"
    allow_public_fitq = rc.is_allowed_public_fitq_repo(hf_repo)
    if rc.FITQ_ARM_RE.search(fitq_blob) and not allow_public_fitq:
        errs.append(
            f"{where}: un-whitelisted FITQ/FTQ submission ({hf_repo!r}) - only verified public third-party HF FITQ repos are permitted"
        )

    try:
        for value in _strings(data):
            if PRIVATE_TEXT.search(value) or any(ord(c) < 32 for c in value):
                raise ValueError("private text")
            rc.assert_clean(value, public=True, where=where, allow_public_fitq=allow_public_fitq)
    except ValueError:
        errs.append(f"{where}: public scrub violation")

    # Optional live HuggingFace existence check (requires pinned 40-hex commit_sha)
    if check_hf:
        if not re.fullmatch("[a-f0-9]{40}", str(data.get("commit_sha") or "")):
            errs.append(f"{where}: --check-hf requires a non-empty 40-hex commit_sha")
        if hf_repo and HF_REPO_RE.match(hf_repo):
            ok, detail = check_hf_repo_live(hf_repo)
            if not ok:
                errs.append(f"{where}: HuggingFace repo {hf_repo!r} check failed ({detail})")

    return errs


def validate_paths(paths: list[Path], *, check_hf: bool = False) -> tuple[int, list[str]]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.json")))
        elif p.is_file():
            files.append(p)
        else:
            return 0, [f"Path not found: {p}"]

    all_errs: list[str] = []
    for f in files:
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            all_errs.append(f"{f}: invalid JSON ({e})")
            continue
        all_errs.extend(validate_submission_dict(obj, where=str(f), check_hf=check_hf))
    return len(files), all_errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", type=Path, help="Submission JSON file(s) or directories")
    ap.add_argument("--check-hf", action="store_true", help="Verify HF repo IDs return HTTP 200 live")
    args = ap.parse_args(argv)

    n_files, errs = validate_paths(args.paths, check_hf=args.check_hf)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        print(f"VALIDATION FAILED: {len(errs)} error(s) across {n_files} file(s)", file=sys.stderr)
        return 1
    print(f"VALIDATION PASSED: {n_files} submission file(s) OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
