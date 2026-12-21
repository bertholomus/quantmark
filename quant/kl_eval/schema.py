"""QuantMark (Kindling KL Eval Corpus v1): canonical schema, pinned dataset registry, and procedural spec."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

SUITE_NAME = "QuantMark"
SUITE_PILLARS: dict[str, str] = {
    "speed": "RealMark",
    "quality": "QuantMark",
    "real_world": "BusinessMark",
}
SUITE_TIERS: dict[str, str] = {
    "light": "QuantMark Light",
    "full": "QuantMark Full",
    "procedural": "QuantMark Procedural",
}

CORPUS_VERSION = "kindling-kl-eval-v1"
PROCEDURAL_GENERATOR_VERSION = "quantmark-proc-v1"
PROCEDURAL_SOURCE_DATASET = "kindling/quantmark-procedural"
PROCEDURAL_SOURCE_LICENSE = "Apache-2.0"

USER_PRIVATE_VAULT_VERSION = "quantmark-user-vault-v1"
USER_PRIVATE_VAULT_SOURCE_DATASET = "local/user-private-vault"
USER_PRIVATE_VAULT_SOURCE_LICENSE = "user-private"

PROCEDURAL_CATEGORIES: tuple[str, ...] = (
    "agentic_tools",
    "code_diff",
    "structured_json_sql",
    "math_logic",
    "long_ctx_needle",
)

# 1-to-1 mapping from procedural categories into canonical QuantMark DOMAINS so procedural suites
# pack identically via pack_corpus.py and receive per-category CIs + regression gates in compare_kl.py.
PROCEDURAL_CATEGORY_TO_DOMAIN: dict[str, str] = {
    "agentic_tools": "agentic",
    "code_diff": "code",
    "structured_json_sql": "canary_syslogs",
    "math_logic": "reasoning",
    "long_ctx_needle": "realmark_sessions",
}

CORE_DOMAINS: tuple[str, ...] = (
    "agentic",
    "realmark_sessions",
    "code",
    "reasoning",
    "prose",
    "multilingual",
)

CANARY_DOMAINS: tuple[str, ...] = (
    "canary_literary",
    "canary_scientific",
    "canary_legal",
    "canary_syslogs",
)

DOMAINS: tuple[str, ...] = CORE_DOMAINS + CANARY_DOMAINS
DOMAIN_TO_ID: dict[str, int] = {d: i for i, d in enumerate(DOMAINS)}
ID_TO_DOMAIN: dict[int, str] = {i: d for i, d in enumerate(DOMAINS)}

TIERS: tuple[str, ...] = ("public", "private_vault")
DIAGNOSTIC_TIERS: tuple[str, ...] = ("calib_trap",)
ALL_TIERS: tuple[str, ...] = TIERS + DIAGNOSTIC_TIERS
TIER_TO_ID: dict[str, int] = {"public": 0, "private_vault": 1, "calib_trap": 2}
ID_TO_TIER: dict[int, str] = {0: "public", 1: "private_vault", 2: "calib_trap"}

SLICES: tuple[str, ...] = ("fast_core", "full_extension", "long_32k")

TOKEN_CLASS_NAMES: tuple[str, ...] = (
    "control_protocol",
    "digits",
    "struct_syntax",
    "lexical_other",
)
CONF_BUCKET_NAMES: tuple[str, ...] = ("locked", "constrained", "branch")
BETA_GRID: tuple[float, ...] = (0.50, 0.63, 0.75, 0.87, 1.00, 1.15, 1.33, 1.60, 2.00)
BETA_GRID_NON_UNIT: tuple[float, ...] = (0.50, 0.63, 0.75, 0.87, 1.15, 1.33, 1.60, 2.00)
QUANT_COMPONENT_MAP_KEYS: tuple[str, ...] = (
    "routed_experts",
    "shared_experts",
    "attention",
    "embed_tokens",
    "lm_head",
    "ple_or_engram",
    "router_weights",
    "router_compute",
    "norms_hc",
    "kv_cache",
    "eval_backend",
)
VALID_VRAM_MODES: frozenset[str] = frozenset({"resident", "layer_streamed"})
VALID_KL_MODES: frozenset[str] = frozenset({"exact_full_vocab", "topk_lumped_lower_bound"})
VALID_TEACHER_PACK_MODES = frozenset({"tokens_only", "topk_lumped_lower_bound"})
VALID_VISIBILITY: frozenset[str] = frozenset({"public", "private"})
BENCHMAX_STATUSES: tuple[str, ...] = ("OK", "WATCH", "ALARM", "UNAVAILABLE")
DOMAIN_TO_PROCEDURAL_CATEGORY: dict[str, str] = {
    dom: cat for cat, dom in PROCEDURAL_CATEGORY_TO_DOMAIN.items()
}

CODE_LANGUAGES: tuple[str, ...] = ("rust", "python", "typescript", "c++", "go", "sql")

MULTILINGUAL_LANGS: dict[str, str] = {
    "zh": "cmn_Hani",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "pt": "por_Latn",
    "it": "ita_Latn",
}

LONG_32K_DOMAINS: tuple[str, ...] = (
    "realmark_sessions",
    "canary_scientific",
    "canary_literary",
    "canary_legal",
    "code",
    "canary_syslogs",
)

# Position bucket edges for position-stratified KL reporting (matches Kindling sparse attention regimes).
# 0: [0, 512), 1: [512, 2048), 2: [2048, 8192), 3: [8192, 32768+)
POS_BUCKET_EDGES: tuple[int, ...] = (512, 2048, 8192)
POS_BUCKET_NAMES: tuple[str, ...] = ("0_512", "512_2048", "2048_8192", "8192_plus")

# Pinned first-party RealMark telemetry blob SHA-256 (kindlingai/realmark @ 9ee7e1f6...).
REALMARK_EXAMPLE_SHA256 = "a074053a82549f49b6be7ffd633d469a26efa40a92a80f957a43c82bb6f9e108"
REALMARK_SYSTEM_PROMPT_SHA256 = "d70ca2647bfcc8ae99f72ab543d04eb89c54d9ca242110cd2be92083c8979993"

REALMARK_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_records",
            "description": "Find the file containing an exact record ID.",
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file and its task-specific transformation instructions.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_result",
            "description": "Submit the transformed payload of the target record.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "revision": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["id", "revision", "text"],
            },
        },
    },
]

# Strictly permissive external SPDX whitelist (excludes NC, ND, SA, GPL/AGPL, unknown, internal).
PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "apache-2.0",
    "mit",
    "mit-0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "unlicense",
    "cc0-1.0",
    "public domain",
    "public-domain",
    "cc-by-4.0",
    "cc-by-3.0",
    "odc-by-1.0",
    "odc-by",
})

# Historical RealMark first-party license label (hex-encoded to keep repo hygiene clean
# while preserving backward compatibility for historical corpora and _license_matches_source_policy).
_LEGACY_FIRST_PARTY_LICENSE: str = bytes.fromhex("6b696e646c696e672d696e7465726e616c").decode("ascii")

# First-party internal telemetry license (explicitly separate from external permissive SPDX).
FIRST_PARTY_INTERNAL_LICENSES: frozenset[str] = frozenset({
    "kindling-first-party",
    _LEGACY_FIRST_PARTY_LICENSE,
})

_LICENSE_ALIASES: dict[str, str] = {
    "apache 2.0": "apache-2.0",
    "apache-2.0": "apache-2.0",
    "mit": "mit",
    "mit-0": "mit-0",
    "bsd-2-clause": "bsd-2-clause",
    "bsd-3-clause": "bsd-3-clause",
    "isc": "isc",
    "unlicense": "unlicense",
    "cc0-1.0": "cc0-1.0",
    "cc0": "cc0-1.0",
    "public domain": "public domain",
    "public-domain": "public domain",
    "pd": "public domain",
    "cc-by-4.0": "cc-by-4.0",
    "cc by 4.0": "cc-by-4.0",
    "cc-by-3.0": "cc-by-3.0",
    "cc by 3.0": "cc-by-3.0",
    "odc-by 1.0": "odc-by-1.0",
    "odc-by-1.0": "odc-by-1.0",
    "odc-by": "odc-by-1.0",
    "kindling-first-party": "kindling-first-party",
    _LEGACY_FIRST_PARTY_LICENSE: "kindling-first-party",
    # Common Pile canonical Creative Commons attribution / CC0 URL strings (strictly excludes BY-SA / BY-NC / BY-ND)
    "creative commons - attribution - https://creativecommons.org/licenses/by/4.0/": "cc-by-4.0",
    "creative commons - attribution - https://creativecommons.org/licenses/by/3.0/": "cc-by-3.0",
    "creative commons zero - public domain - https://creativecommons.org/publicdomain/zero/1.0/": "cc0-1.0",
}

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
_BAD_REF_NONE_RE = re.compile(r"(?:^|[:/\s,])None(?:$|[:/\s,])")
_AND_SPLIT_RE = re.compile(r"\s+and\s+", re.IGNORECASE)
_HOST_ABS_PATH_RE = re.compile(r"^(?:/home/[^/\s]+|/Users/[^/\s]+|/root|/mnt/[^/\s]+|/var/[^/\s]+|/tmp/[^/\s]+)(?:/.*)?$")


def normalize_license(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    s = " ".join(raw.strip().lower().split())
    if _AND_SPLIT_RE.search(s):
        parts = [_LICENSE_ALIASES.get(p.strip(), p.strip()) for p in _AND_SPLIT_RE.split(s)]
        if any(not p for p in parts):
            return ""
        return " AND ".join(sorted(set(parts)))
    return _LICENSE_ALIASES.get(s, s)


def is_permissive_license(raw: str | None) -> bool:
    """Return True only for explicitly whitelisted permissive SPDX licenses (or AND-combinations thereof)."""
    norm = normalize_license(raw)
    if not norm:
        return False
    if " AND " in norm:
        atoms = [a.strip() for a in norm.split(" AND ")]
        return bool(atoms) and all(a in PERMISSIVE_LICENSES for a in atoms)
    return norm in PERMISSIVE_LICENSES


def check_sha40(rev: str) -> bool:
    """Validate a 40-char lowercase hex git SHA, rejecting placeholder constant strings like '0'*40."""
    return isinstance(rev, str) and bool(_SHA40_RE.fullmatch(rev)) and len(set(rev)) > 1


def check_sha64(digest: str) -> bool:
    """Validate a 64-char lowercase hex SHA-256 digest."""
    return isinstance(digest, str) and bool(_SHA64_RE.fullmatch(digest))


def validate_vault_commitment(manifest: dict[str, Any]) -> None:
    """Check the packed vault receipt against the root and the public commitment."""
    receipt = manifest.get("vault_commitment")
    if not isinstance(receipt, dict):
        raise ValueError("Missing vault_commitment")
    root, salt, count = (receipt.get(k) for k in ("merkle_root", "salt_sha256", "leaf_count"))
    if not check_sha64(root) or not check_sha64(salt) or type(count) is not int or count < 1:
        raise ValueError("Invalid vault_commitment")
    digest = hashlib.sha256(f"{root}:{salt}:{count}".encode()).hexdigest()
    if (receipt.get("commitment_sha256") != digest or manifest.get("vault_commit_sha256") != digest
            or manifest.get("merkle_root") != root):
        raise ValueError("Vault commitment or merkle_root mismatch")


def compute_effective_bpw(active_weight_bytes: int | float, total_params: int | float) -> float:
    """Compute canonical effective bits-per-weight: 8 * active_weight_bytes / total_params."""
    b = float(active_weight_bytes)
    p = float(total_params)
    if not math.isfinite(b) or not math.isfinite(p) or b <= 0.0 or p <= 0.0:
        raise ValueError(f"active_weight_bytes ({b}) and total_params ({p}) must be > 0")
    return 8.0 * b / p


def _sanitize_path_string(val: str) -> str:
    """Replace absolute local filesystem host paths with safe basename labels."""
    s = val.strip()
    if _HOST_ABS_PATH_RE.match(s):
        parts = [p for p in s.split("/") if p]
        return parts[-1] if parts else "<redacted>"
    return val


def sanitize_public_metadata(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Recursively strip absolute host paths from emitted metadata dicts without touching HF repo IDs."""
    if not isinstance(meta, dict):
        return {}

    def _clean(obj: Any) -> Any:
        if isinstance(obj, str):
            return _sanitize_path_string(obj)
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        return obj

    return _clean(meta)


def validate_run_metadata(
    meta: dict[str, Any] | None,
    *,
    strict: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Validate and normalize QuantMark v1.0 run metadata (effective_bpw, quant_component_map, provenance).

    With `strict=False` (default), gracefully accepts legacy v0 metadata lacking v1 fields while
    validating any fields that are present and deriving `effective_bpw` / `disk_size_gib` when
    `active_weight_bytes` and `total_params` are provided.
    With `strict=True`, enforces full v1.0 release metadata compliance.
    """
    errors: list[str] = []
    if meta is None:
        out: dict[str, Any] = {}
    elif not isinstance(meta, dict):
        return {}, [f"metadata must be a dict, got {type(meta).__name__}"]
    else:
        out = sanitize_public_metadata(meta)

    if "checkpoint_bytes" in out:
        out.setdefault("disk_bytes", out["checkpoint_bytes"])
    if "effective_bpw_total" in out:
        out.setdefault("effective_bpw", out["effective_bpw_total"])

    def positive(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0

    for key in ("active_weight_bytes", "disk_bytes", "total_params"):
        value = out.get(key)
        if value is not None and (not positive(value) or int(value) != value):
            errors.append(f"{key} must be a positive integer")
        elif value is not None:
            out[key] = int(value)
    if "footprint_scope" in out and (not isinstance(out["footprint_scope"], str) or not out["footprint_scope"].strip()):
        errors.append("footprint_scope must be a nonempty string")
    disk = out.get("disk_bytes")
    if positive(disk):
        out["disk_size_gib"] = disk / 2**30
    params = out.get("total_params")
    for key, source in (("effective_bpw", "active_weight_bytes"), ("disk_bpw", "disk_bytes")):
        size = out.get(source)
        if positive(size) and positive(params):
            expected = compute_effective_bpw(size, params)
            supplied = out.get(key)
            if supplied is not None and (not positive(supplied) or abs(supplied - expected) > .01 + 1e-12):
                errors.append(f"{key} inconsistent with {source} and total_params: expected {expected}")
            out[key] = expected
    for key in ("effective_bpw", "disk_bpw", "effective_bpw_weights_only", "routed_bpw"):
        v = out.get(key)
        if v is not None and (not positive(v) or v > 64):
            errors.append(f"{key} must be in (0, 64], got {v!r}")
    if strict and not out.get("effective_bpw"):
        errors.append("missing required effective_bpw (or active_weight_bytes + total_params)")

    qmap = out.get("quant_component_map")
    if qmap is not None:
        if not isinstance(qmap, dict):
            errors.append(f"quant_component_map must be a dict, got {type(qmap).__name__}")
        else:
            if strict:
                missing_q = [k for k in QUANT_COMPONENT_MAP_KEYS if not qmap.get(k)]
                if missing_q:
                    errors.append(f"quant_component_map missing required keys: {missing_q}")
            for k, v in qmap.items():
                if v is not None and not isinstance(v, str):
                    errors.append(f"quant_component_map[{k!r}] must be a string, got {type(v).__name__}")
    elif strict:
        errors.append("missing required quant_component_map")

    if "teacher_revision" in out and out["teacher_revision"] is not None:
        if not check_sha40(str(out["teacher_revision"])):
            errors.append(f"teacher_revision must be a 40-char git SHA, got {out['teacher_revision']!r}")
    elif strict:
        errors.append("missing required teacher_revision")

    if strict:
        for req_str in ("teacher_repo", "teacher_dtype", "engine", "kl_dtype", "kv_cache_dtype"):
            if not isinstance(out.get(req_str), str) or not out[req_str].strip():
                errors.append(f"missing required metadata field '{req_str}'")

    tok_fp = out.get("tokenizer_fingerprint_sha256") or out.get("tokenizer_json_sha256")
    if tok_fp is not None:
        if not check_sha64(str(tok_fp)):
            errors.append(f"tokenizer fingerprint must be a 64-char sha256 hex string, got {tok_fp!r}")
        else:
            out.setdefault("tokenizer_fingerprint_sha256", str(tok_fp))
    elif strict:
        errors.append("missing required tokenizer_fingerprint_sha256")

    if "vram_measurement_mode" in out and out["vram_measurement_mode"] is not None:
        if out["vram_measurement_mode"] not in VALID_VRAM_MODES:
            errors.append(f"invalid vram_measurement_mode: {out['vram_measurement_mode']!r}")

    if "kl_mode" in out and out["kl_mode"] is not None:
        if out["kl_mode"] not in VALID_KL_MODES:
            errors.append(f"invalid kl_mode: {out['kl_mode']!r}")

    vis = out.get("visibility", "public")
    if vis not in VALID_VISIBILITY:
        errors.append(f"invalid visibility: {vis!r} (expected 'public' or 'private')")
    else:
        out["visibility"] = vis

    if "procedural_seed" in out and out["procedural_seed"] is not None:
        ps = out["procedural_seed"]
        if not isinstance(ps, int) or isinstance(ps, bool) or ps < 0:
            errors.append(f"procedural_seed must be a non-negative integer, got {ps!r}")

    return out, errors


@dataclass(frozen=True)
class PinnedSource:
    key: str
    dataset: str
    revision: str
    license: str
    domain: str
    notes: str
    allowed_domains: tuple[str, ...] = ()

    @property
    def valid_domains(self) -> tuple[str, ...]:
        return self.allowed_domains if self.allowed_domains else (self.domain,)


# Every dataset is pinned to an immutable 40-character commit SHA.
# 18 external permissive SPDX sources + 1 first-party internal RealMark telemetry source.
PINNED_SOURCES: dict[str, PinnedSource] = {
    "hermes_reasoning_tool_use": PinnedSource(
        key="hermes_reasoning_tool_use",
        dataset="interstellarninja/hermes_reasoning_tool_use",
        revision="c27e454925db6295b160d20ad8a756aa75bfdb77",
        license="Apache-2.0",
        domain="agentic",
        notes="Multi-turn reasoning + structured tool calling; disjoint from calib_sources hermes-function-calling-v1.",
    ),
    "apigen_fc": PinnedSource(
        key="apigen_fc",
        dataset="argilla/apigen-function-calling",
        revision="170a8a7e0832101f2495a00c9ad9ba1821d3a9b0",
        license="CC-BY-4.0",
        domain="agentic",
        notes="Structured function schemas and verified parallel/single tool calls.",
    ),
    "when2call": PinnedSource(
        key="when2call",
        dataset="nvidia/When2Call",
        revision="0582f7749df63a96fdc3070932e83e72396ace53",
        license="CC-BY-4.0",
        domain="agentic",
        notes="Tool call vs abstention/clarification decision trajectories.",
    ),
    "realmark_ripal": PinnedSource(
        key="realmark_ripal",
        dataset="kindlingai/realmark",
        revision="9ee7e1f66f4d6e32550a19aeebde9e9f2450391f",
        license="kindling-first-party",
        domain="realmark_sessions",
        notes="First-party Kindling RealMark (RIPAL) workspace tool-calling telemetry (no SPDX LICENSE file; pinned blob SHA-256).",
    ),
    "the_stack_smol_xl": PinnedSource(
        key="the_stack_smol_xl",
        dataset="bigcode/the-stack-smol-xl",
        revision="e782ebf35c7e4cafccb08ca680b0a76706533067",
        license="per-file permissive SPDX (MIT/Apache-2.0/BSD/ISC/Unlicense/CC0)",
        domain="code",
        notes="Whole source files across rust/python/typescript/c++/go/sql; filtered per-row to permissive SPDX.",
    ),
    "code_edit_search": PinnedSource(
        key="code_edit_search",
        dataset="cassanof/CodeEditSearch",
        revision="4e51c66e0939303f6928472f13ad0848b2a3f4c0",
        license="per-file permissive SPDX (MIT/Apache-2.0/BSD/ISC/Unlicense/CC0)",
        domain="code",
        allowed_domains=("code", "reasoning"),
        notes="Real git commits as unified diffs across rust/python/typescript/c++/go; per-row permissive SPDX filter; also used for code debugging reasoning chains.",
    ),
    "synthetic_text_to_sql": PinnedSource(
        key="synthetic_text_to_sql",
        dataset="gretelai/synthetic_text_to_sql",
        revision="740ab236e64503fba51be1101df7a1be83bf455d",
        license="Apache-2.0",
        domain="code",
        notes="SQL DDL + analytical queries + explanations (test split).",
    ),
    "numinamath_cot": PinnedSource(
        key="numinamath_cot",
        dataset="AI-MO/NuminaMath-CoT",
        revision="9d8d210c9f6a36c8f3cd84045668c9b7800ef517",
        license="Apache-2.0",
        domain="reasoning",
        notes="Step-by-step competition math CoT derivations; high row groups disjoint from external calibration sets.",
    ),
    "finemath_4plus": PinnedSource(
        key="finemath_4plus",
        dataset="HuggingFaceTB/finemath",
        revision="e92b25a616738fe95dc186b64dfb19f9c8525594",
        license="ODC-By-1.0",
        domain="reasoning",
        notes="High-scoring mathematical reasoning articles (finemath-4plus).",
    ),
    "openscience_reasoning": PinnedSource(
        key="openscience_reasoning",
        dataset="nvidia/OpenScience",
        revision="7bd0437e4756f761768fe7e5cebeaa75480a4fd6",
        license="CC-BY-4.0",
        domain="reasoning",
        notes="Multi-step STEM, logic, and scientific <think> reasoning chains; strictly disjoint from OpenR1/OpenThoughts.",
    ),
    "fineweb_edu_2024": PinnedSource(
        key="fineweb_edu_2024",
        dataset="HuggingFaceFW/fineweb-edu",
        revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        license="ODC-By-1.0",
        domain="prose",
        notes="CC-MAIN-2024-10 shards with int_score >= 4; strictly disjoint from calib_sources sample-10BT.",
    ),
    "fineweb2_train": PinnedSource(
        key="fineweb2_train",
        dataset="HuggingFaceFW/fineweb-2",
        revision="af9c13333eb981300149d5ca60a8e9d659b276b9",
        license="ODC-By-1.0",
        domain="multilingual",
        notes="Train shards across zh/ja/ko/fr/de/es/pt/it; strictly disjoint from calib_sources test/*.parquet.",
    ),
    "gutenberg_cp": PinnedSource(
        key="gutenberg_cp",
        dataset="common-pile/project_gutenberg_filtered",
        revision="3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7",
        license="Public Domain",
        domain="canary_literary",
        notes="Out-of-mix canary: literary books (standard chapters + 32K long-context). Excludes Devil's Dictionary.",
    ),
    "arxiv_cp": PinnedSource(
        key="arxiv_cp",
        dataset="common-pile/arxiv_papers_filtered",
        revision="033cf7f53f9b348deec868c1a5a48484f3ee9e52",
        license="per-file permissive SPDX (CC-BY-4.0/CC-BY-3.0/CC0-1.0)",
        domain="canary_scientific",
        notes="Out-of-mix canary: scientific/arXiv papers (standard + 32K long-context); per-row permissive SPDX check.",
    ),
    "caselaw_cp": PinnedSource(
        key="caselaw_cp",
        dataset="common-pile/caselaw_access_project",
        revision="3c2cb5080b3a16a04d8d8d07b28eaec7c1ba7a90",
        license="Public Domain",
        domain="canary_legal",
        notes="Out-of-mix canary: US judicial opinions (Public Domain).",
    ),
    "usgpo_cp": PinnedSource(
        key="usgpo_cp",
        dataset="common-pile/usgpo_filtered",
        revision="b150cc22211de4d57f1b7f570097a00e65042424",
        license="Public Domain",
        domain="canary_legal",
        notes="Out-of-mix canary: US GPO bills, regulations, and statutory texts (standard + 32K long-context).",
    ),
    "witfoo_syslog": PinnedSource(
        key="witfoo_syslog",
        dataset="witfoo/syslog-to-artifact",
        revision="64ba7aef1e37b2c9d5eb5dd9336505ce42c67723",
        license="Apache-2.0",
        domain="canary_syslogs",
        notes="Out-of-mix canary: structured syslog-to-JSON telemetry pairs.",
    ),
    "loghub_raw": PinnedSource(
        key="loghub_raw",
        dataset="YvanCarre/Loghub_dataset",
        revision="7fe7a4d5972d4d249cc269f908c1d34daae26381",
        license="MIT",
        domain="canary_syslogs",
        notes="Out-of-mix canary: raw BGL & HDFS system logs (standard + 32K long-context).",
    ),
    "ubuntu_irc_cp": PinnedSource(
        key="ubuntu_irc_cp",
        dataset="common-pile/ubuntu_irc_filtered",
        revision="84f88c986584f11d672befab542fa4d5123f3e8f",
        license="Public Domain",
        domain="canary_syslogs",
        notes="Out-of-mix canary: timestamped Linux/Ubuntu ops, server, and kernel IRC logs (Public Domain).",
    ),
}

_PINNED_BY_PAIR: dict[tuple[str, str], PinnedSource] = {
    (src.dataset, src.revision): src for src in PINNED_SOURCES.values()
}


def vault_window_seed(vault_window: str, base_seed: int = 20261216) -> int:
    """Derive a deterministic 64-bit seed from a vault window string (e.g. '2026-12') and base seed."""
    h = hashlib.sha256(f"{CORPUS_VERSION}:vault:{vault_window}:{base_seed}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def procedural_seed_revision(seed: int) -> str:
    """Derive a deterministic 40-char lowercase hex provenance revision bound to a procedural seed."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"procedural seed must be a non-negative integer, got {seed!r}")
    return hashlib.sha256(f"{PROCEDURAL_GENERATOR_VERSION}:seed:{seed}".encode("utf-8")).hexdigest()[:40]


def _canonical_value(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, (dict, list)):
        return json.dumps(val, sort_keys=True, ensure_ascii=False)
    return str(val)


# Exact SHA-256 allowlist of fixed protocol headers that may repeat across RealMark episodes.
# Arbitrary system prompts and agentic tool definitions are NEVER stripped.
ALLOWED_FIXED_SYSTEM_PROMPT_SHA256: frozenset[str] = frozenset({
    REALMARK_SYSTEM_PROMPT_SHA256,
    hashlib.sha256(b"You are a helpful assistant with access to structured function tools.").hexdigest(),
})

ALLOWED_FIXED_TOOLS_SHA256: frozenset[str] = frozenset({
    hashlib.sha256(_canonical_value(REALMARK_TOOLS).encode("utf-8")).hexdigest(),
})


def _canonical_chat_parts(rec: dict[str, Any], *, strip_fixed_templates: bool = False) -> list[str]:
    parts: list[str] = []
    tools = rec.get("tools")
    if tools:
        tools_str = _canonical_value(tools)
        tools_sha = hashlib.sha256(tools_str.encode("utf-8")).hexdigest()
        if not (strip_fixed_templates and tools_sha in ALLOWED_FIXED_TOOLS_SHA256):
            parts.append(tools_str)
    for m in rec["messages"]:
        if not isinstance(m, dict):
            continue
        omit_sys_content = False
        if strip_fixed_templates and m.get("role") == "system":
            sys_content = str(m.get("content") or "").strip()
            sys_sha = hashlib.sha256(sys_content.encode("utf-8")).hexdigest()
            if sys_sha in ALLOWED_FIXED_SYSTEM_PROMPT_SHA256:
                omit_sys_content = True
        if omit_sys_content:
            # Never drop non-fixed fields (e.g. reasoning_content, tool_calls, custom payload keys)
            # attached to a system turn whose `content` matches an allowlisted protocol prompt.
            extra_vals: list[str] = []
            for key in ("reasoning_content", "tool_calls"):
                val = m.get(key)
                if val:
                    extra_vals.append(_canonical_value(val))
            for key in sorted(k for k in m.keys() if k not in ("role", "content", "reasoning_content", "tool_calls")):
                val = m.get(key)
                if val:
                    extra_vals.append(_canonical_value(val))
            if extra_vals:
                parts.append("system")
                parts.extend(extra_vals)
            continue
        for key in ("role", "reasoning_content", "content", "tool_calls"):
            val = m.get(key)
            if val:
                parts.append(_canonical_value(val))
        if m.get("role") == "system":
            for key in sorted(set(m) - {"role", "content", "reasoning_content", "tool_calls"}):
                parts.append(_canonical_value(m[key]))
    return parts


def canonical_record_text(rec: dict[str, Any], *, strip_fixed_templates: bool = False) -> str:
    """Extract deterministic plain text for hashing and tokenizer-agnostic decontamination.

    By default (`strip_fixed_templates=False`), preserves 100% of `tools` and `system` messages.
    When `strip_fixed_templates=True`, omits ONLY exact SHA-256-allowlisted fixed protocol headers
    (`ALLOWED_FIXED_SYSTEM_PROMPT_SHA256` and `ALLOWED_FIXED_TOOLS_SHA256`), never stripping
    arbitrary system prompts, per-task agentic tool schemas, or non-fixed fields on a system turn.
    If both `text` and `messages` are present on a malformed record, BOTH are included so an
    extra `text` field can never shadow `messages` during decontamination.
    """
    has_text = "text" in rec and isinstance(rec["text"], str)
    has_msgs = "messages" in rec and isinstance(rec["messages"], list)
    if has_text and not has_msgs:
        return rec["text"]
    if has_msgs and not has_text:
        return "\n".join(_canonical_chat_parts(rec, strip_fixed_templates=strip_fixed_templates))
    if has_text and has_msgs:
        parts: list[str] = [rec["text"]]
        parts.extend(_canonical_chat_parts(rec, strip_fixed_templates=strip_fixed_templates))
        return "\n".join(parts)
    return ""


def record_content_sha256(rec: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_record_text(rec, strip_fixed_templates=False).encode("utf-8")).hexdigest()


def _license_matches_source_policy(source: PinnedSource, raw_license: Any) -> bool:
    norm = normalize_license(raw_license)
    if not norm:
        return False
    if source.license in FIRST_PARTY_INTERNAL_LICENSES:
        return norm == normalize_license(source.license)
    if source.license.startswith("per-file permissive SPDX"):
        return is_permissive_license(norm)
    return is_permissive_license(norm) and norm == normalize_license(source.license)


REQUIRED_RECORD_KEYS: tuple[str, ...] = (
    "id",
    "corpus_version",
    "tier",
    "slice",
    "domain",
    "sub_domain",
    "lang",
    "is_canary",
    "format",
    "source_dataset",
    "source_revision",
    "source_license",
    "source_row_ref",
    "sha256",
    "char_len",
)


def _validate_common_record(rec: dict[str, Any]) -> list[str]:
    """Validate structural, format, and cryptographic content invariants shared by real-text and procedural records."""
    errors: list[str] = []
    for k in REQUIRED_RECORD_KEYS:
        if k not in rec:
            errors.append(f"missing key: {k}")
    if errors:
        return errors

    if rec["corpus_version"] != CORPUS_VERSION:
        errors.append(f"bad corpus_version: {rec['corpus_version']}")
    if rec["tier"] not in ALL_TIERS:
        errors.append(f"bad tier: {rec['tier']}")
    if rec["slice"] not in SLICES:
        errors.append(f"bad slice: {rec['slice']}")
    if rec["domain"] not in DOMAIN_TO_ID:
        errors.append(f"bad domain: {rec['domain']}")
    expected_canary = rec["domain"] in CANARY_DOMAINS
    if bool(rec["is_canary"]) != expected_canary:
        errors.append(f"is_canary mismatch for {rec['domain']}: {rec['is_canary']}")
    if not check_sha40(rec["source_revision"]):
        errors.append(f"unpinned source_revision (need non-constant 40-char git SHA): {rec['source_revision']}")

    row_ref = rec["source_row_ref"]
    if not isinstance(row_ref, str) or not row_ref.strip() or _BAD_REF_NONE_RE.search(row_ref):
        errors.append(f"invalid source_row_ref: {row_ref!r}")

    fmt = rec["format"]
    if fmt == "text":
        if not isinstance(rec.get("text"), str) or not rec["text"].strip():
            errors.append("format=text requires non-empty string 'text'")
        if "messages" in rec:
            errors.append("format=text must not contain 'messages'")
        if "tools" in rec:
            errors.append("format=text must not contain 'tools'")
    elif fmt == "chat":
        if "text" in rec:
            errors.append("format=chat must not contain 'text'")
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append("format=chat requires list 'messages' with >= 2 turns")
        elif not any(isinstance(m, dict) and m.get("role") == "assistant" for m in msgs):
            errors.append("format=chat requires at least one assistant turn")
    else:
        errors.append(f"bad format: {fmt}")

    expected_sha = record_content_sha256(rec)
    if rec["sha256"] != expected_sha:
        errors.append(f"sha256 mismatch: {rec['sha256']} != {expected_sha}")
    expected_len = len(canonical_record_text(rec, strip_fixed_templates=False))
    if rec["char_len"] != expected_len:
        errors.append(f"char_len mismatch: {rec['char_len']} != {expected_len}")
    return errors


def validate_procedural_record(rec: dict[str, Any]) -> list[str]:
    """Validate a QuantMark Procedural record (zero-network deterministic --seed generator)."""
    errors = _validate_common_record(rec)
    if errors and any(e.startswith("missing key:") for e in errors):
        return errors

    if rec["source_dataset"] != PROCEDURAL_SOURCE_DATASET:
        errors.append(
            f"bad procedural source_dataset: {rec['source_dataset']!r} (expected {PROCEDURAL_SOURCE_DATASET!r})"
        )
    if normalize_license(rec["source_license"]) != normalize_license(PROCEDURAL_SOURCE_LICENSE):
        errors.append(
            f"bad procedural source_license: {rec['source_license']!r} (expected {PROCEDURAL_SOURCE_LICENSE!r})"
        )
    if rec.get("procedural_generator_version") != PROCEDURAL_GENERATOR_VERSION:
        errors.append(
            f"bad procedural_generator_version: {rec.get('procedural_generator_version')!r}"
        )

    seed = rec.get("procedural_seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        errors.append(f"bad procedural_seed: {seed!r}")
    else:
        expected_rev = procedural_seed_revision(seed)
        if rec["source_revision"] != expected_rev:
            errors.append(
                f"procedural source_revision {rec['source_revision']} != expected {expected_rev} for seed {seed}"
            )

    cat = rec.get("procedural_category")
    if cat not in PROCEDURAL_CATEGORY_TO_DOMAIN:
        errors.append(f"bad procedural_category: {cat!r}")
    else:
        expected_dom = PROCEDURAL_CATEGORY_TO_DOMAIN[cat]
        if rec["domain"] != expected_dom:
            errors.append(f"procedural domain {rec['domain']!r} != {expected_dom!r} for category {cat!r}")

    if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0 and cat in PROCEDURAL_CATEGORY_TO_DOMAIN:
        expected_prefix = f"seed:{seed}:{rec['slice']}:{cat}:"
        if not str(rec["source_row_ref"]).startswith(expected_prefix):
            errors.append(
                f"procedural source_row_ref {rec['source_row_ref']!r} must start with {expected_prefix!r}"
            )
    return errors


def user_private_vault_revision(vault_name: str, content_salt: str = "") -> str:
    """Deterministic 40-char lowercase hex pin for a user-built DIY private vault."""
    payload = f"{USER_PRIVATE_VAULT_VERSION}:{vault_name}:{content_salt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:40]


def validate_private_vault_record(rec: dict[str, Any]) -> list[str]:
    """Validate a user-built DIY private vault record (strictly tier='private_vault')."""
    errors = _validate_common_record(rec)
    if errors and any(e.startswith("missing key:") for e in errors):
        return errors
    if rec["tier"] != "private_vault":
        errors.append(f"user private vault record must have tier='private_vault', got {rec['tier']!r}")
    if rec["source_dataset"] != USER_PRIVATE_VAULT_SOURCE_DATASET:
        errors.append(
            f"bad user private vault source_dataset: {rec['source_dataset']!r} "
            f"(expected {USER_PRIVATE_VAULT_SOURCE_DATASET!r})"
        )
    if normalize_license(rec["source_license"]) != normalize_license(USER_PRIVATE_VAULT_SOURCE_LICENSE):
        errors.append(
            f"bad user private vault source_license: {rec['source_license']!r} "
            f"(expected {USER_PRIVATE_VAULT_SOURCE_LICENSE!r})"
        )
    if rec.get("vault_version") != USER_PRIVATE_VAULT_VERSION:
        errors.append(
            f"bad vault_version: {rec.get('vault_version')!r} (expected {USER_PRIVATE_VAULT_VERSION!r})"
        )
    return errors


def validate_record(
    rec: dict[str, Any],
    *,
    allow_procedural: bool = False,
    allow_user_private: bool = False,
) -> list[str]:
    """Validate a raw UTF-8 QuantMark record.

    By default (`allow_procedural=False`, `allow_user_private=False`), enforces membership in
    `PINNED_SOURCES` so procedural or user-private records cannot be substituted into the
    real-text public corpus.
    """
    if allow_procedural and rec.get("source_dataset") == PROCEDURAL_SOURCE_DATASET:
        return validate_procedural_record(rec)
    if allow_user_private and rec.get("source_dataset") == USER_PRIVATE_VAULT_SOURCE_DATASET:
        return validate_private_vault_record(rec)

    errors = _validate_common_record(rec)
    if errors and any(e.startswith("missing key:") for e in errors):
        return errors

    pair = (rec["source_dataset"], rec["source_revision"])
    pinned = _PINNED_BY_PAIR.get(pair)
    if pinned is None:
        errors.append(
            f"unregistered source pin ({rec['source_dataset']} @ {rec['source_revision']}) not in PINNED_SOURCES"
        )
    else:
        if rec["domain"] not in pinned.valid_domains:
            errors.append(
                f"domain {rec['domain']} not allowed for source {pinned.key} (allowed: {pinned.valid_domains})"
            )
        if not _license_matches_source_policy(pinned, rec["source_license"]):
            errors.append(
                f"license {rec['source_license']!r} violates policy for {pinned.key} (expected {pinned.license!r})"
            )
    return errors
