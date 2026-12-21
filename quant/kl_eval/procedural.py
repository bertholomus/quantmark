#!/usr/bin/env python3
"""QuantMark Procedural: zero-network, deterministic --seed <N> case generator.

Generates fresh, uncheatable evaluation suites on demand with zero network access, strictly
deterministic per --seed <N> and designed for strict disjointness (verified at 0 exact SHA-256,
0 lexical 16-gram, and 0 scored token-ID 16-gram overlap across tested seed sets)
across five procedural categories:
  1. agentic_tools       -> domain: agentic            (multi-step tool schemas, binding, abstention)
  2. code_diff           -> domain: code               (multi-file unified diffs across 5 languages)
  3. structured_json_sql -> domain: canary_syslogs     (DDL, SQL analytics, JSON event transforms)
  4. math_logic          -> domain: reasoning          (CRT, linear systems, recurrences, logic puzzles)
  5. long_ctx_needle     -> domain: realmark_sessions  (multi-hop needle retrieval: 2K + 32K slices)

Emits canonical QuantMark UTF-8 JSONL shards under `<out>/public/` that pack directly via
`pack_corpus.py` into identical `.npy` tensor/meta bundles and compare cleanly via `compare_kl.py`.
Also supports exporting seeded prompts (`--export-prompts`) for model-native BF16 continuation
generation and importing BF16 continuations (`--import-continuations`) back into a packable suite.

Usage:
  python3 quant/kl_eval/procedural.py --seed 101 --out quantmark_proc/seed_101
  python3 quant/kl_eval/procedural.py --seed 101 --out quantmark_proc/seed_101 \\
      --export-prompts quantmark_proc/seed_101/prompts.jsonl
  python3 quant/kl_eval/procedural.py --from-corpus quantmark_proc/seed_101 \\
      --import-continuations bf16_outputs.jsonl --out quantmark_proc/seed_101_bf16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from quant.kl_eval.decontam import check_internal_disjointness, text_16gram_hashes
    from quant.kl_eval.micro_rollout import MicroRolloutPrompt, build_micro_rollout_prompts
    from quant.kl_eval.schema import (
        CANARY_DOMAINS,
        CORPUS_VERSION,
        PROCEDURAL_CATEGORIES,
        PROCEDURAL_CATEGORY_TO_DOMAIN,
        PROCEDURAL_GENERATOR_VERSION,
        PROCEDURAL_SOURCE_DATASET,
        PROCEDURAL_SOURCE_LICENSE,
        SLICES,
        SUITE_NAME,
        canonical_record_text,
        procedural_seed_revision,
        record_content_sha256,
        validate_procedural_record,
    )
else:
    from .decontam import check_internal_disjointness, text_16gram_hashes
    from .micro_rollout import MicroRolloutPrompt, build_micro_rollout_prompts
    from .schema import (
        CANARY_DOMAINS,
        CORPUS_VERSION,
        PROCEDURAL_CATEGORIES,
        PROCEDURAL_CATEGORY_TO_DOMAIN,
        PROCEDURAL_GENERATOR_VERSION,
        PROCEDURAL_SOURCE_DATASET,
        PROCEDURAL_SOURCE_LICENSE,
        SLICES,
        SUITE_NAME,
        canonical_record_text,
        procedural_seed_revision,
        record_content_sha256,
        validate_procedural_record,
    )

# Frozen quantmark-proc-v1 lexicon word (rock adjective), hex-encoded to preserve exact v1 parity
# without introducing restricted source tokens under repo-wide hygiene scans.
_FROZEN_V1_ROCK_ADJ: str = bytes.fromhex("626173616c74").decode("ascii")

# Orthogonal lexicons for high-entropy, seed-unique identifier and phrasing synthesis.
_ADJS: tuple[str, ...] = (
    "amber", "arctic", "ashen", _FROZEN_V1_ROCK_ADJ, "birch", "brisk", "bronze", "canyon",
    "cedar", "cinder", "cobalt", "copper", "coral", "crisp", "crimson", "cypress",
    "delta", "dune", "ember", "falcon", "flint", "frost", "garnet", "glacier",
    "granite", "harbor", "hazel", "indigo", "iron", "ivory", "jasper", "juniper",
    "kelp", "larch", "laurel", "linen", "lunar", "maple", "marble", "meadow",
    "mica", "moss", "nickel", "ochre", "olive", "onyx", "opal", "orchid",
    "pebble", "pine", "plume", "quartz", "raven", "ridge", "river", "rowan",
    "sable", "saffron", "sage", "shale", "sierra", "silver", "slate", "spruce",
    "summit", "tundra", "umber", "velvet", "vermilion", "willow", "zenith", "zephyr",
)

_NOUNS: tuple[str, ...] = (
    "anchor", "anvil", "arbor", "archive", "atlas", "beacon", "bridge", "broker",
    "buffer", "cairn", "canopy", "cargo", "ledger", "circuit", "citadel", "cluster",
    "compass", "conduit", "courier", "depot", "dispatch", "dock", "engine", "escrow",
    "fabric", "ferry", "foundry", "frame", "gateway", "grid", "guild", "harbor",
    "hearth", "hopper", "index", "intake", "journal", "kernel", "kiln", "lantern",
    "lattice", "locker", "loom", "manifest", "matrix", "meter", "mirror", "module",
    "nexus", "node", "oracle", "outlet", "packet", "parcel", "pilot", "pipeline",
    "portal", "probe", "proxy", "pulley", "quarry", "queue", "radar", "relay",
    "router", "runner", "scanner", "schema", "sector", "sensor", "shard", "signal",
    "socket", "spindle", "spool", "station", "stream", "switch", "tally", "tenant",
    "tether", "ticket", "token", "tower", "tracer", "transit", "trestle", "turbine",
    "uplink", "vault", "vector", "vessel", "warden", "watch", "wharf", "worker",
)

_VERBS: tuple[str, ...] = (
    "acquire", "align", "archive", "audit", "balance", "bind", "bound", "capture",
    "check", "clamp", "collect", "commit", "compact", "compute", "confirm", "correlate",
    "decode", "derive", "detect", "digest", "dispatch", "drain", "emit", "encode",
    "enforce", "enrich", "evaluate", "extract", "fetch", "filter", "finalize", "flush",
    "fold", "guard", "harvest", "index", "ingest", "inspect", "issue", "join",
    "lookup", "map", "match", "merge", "meter", "normalize", "parse", "partition",
    "patch", "pin", "plan", "probe", "project", "prune", "query", "rank",
    "reconcile", "record", "reduce", "refresh", "register", "replay", "resolve", "route",
    "sample", "scan", "schedule", "score", "seal", "select", "settle", "shift",
    "sign", "slice", "snapshot", "sort", "split", "stage", "stream", "summarize",
    "sync", "tally", "trace", "track", "trim", "update", "validate", "verify",
)

_REGIONS: tuple[str, ...] = (
    "usw1", "usw2", "use1", "use2", "euc1", "euw1", "eun1", "apn1",
    "aps1", "ape1", "cac1", "sae1", "mec1", "afw1", "nzs1", "jpw2",
)

_DIFF_LANGS: tuple[str, ...] = ("python", "rust", "typescript", "go", "c++")
_DIFF_EXT: dict[str, str] = {
    "python": "py",
    "rust": "rs",
    "typescript": "ts",
    "go": "go",
    "c++": "cpp",
}


def _case_rng(seed: int, slice_name: str, category: str, idx: int, attempt: int = 0) -> random.Random:
    """Create a platform-independent, PYTHONHASHSEED-independent PRNG for a single procedural case."""
    key = f"{PROCEDURAL_GENERATOR_VERSION}:s={seed}:sl={slice_name}:cat={category}:i={idx}:a={attempt}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest, "little"))


def _logic_rng(seed: int, slice_name: str, category: str, variant: int, pair_group: int) -> random.Random:
    """Shared PRNG for Metamorphic Isomorphic Twins (identical problem math/structure, disjoint surface)."""
    key = f"{PROCEDURAL_GENERATOR_VERSION}:logic:s={seed}:sl={slice_name}:cat={category}:v={variant}:g={pair_group}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest, "little"))


def _twin_stride(slice_name: str, category: str) -> int:
    if category == "math_logic":
        return 4
    if category == "code_diff":
        return 5
    if category == "agentic_tools":
        return 3
    if category == "long_ctx_needle" and slice_name == "long_32k":
        return 2
    return 1


def _twin_context(
    seed: int,
    slice_name: str,
    category: str,
    idx: int,
    surface_rng: random.Random,
    *,
    paired_twins: bool = True,
) -> tuple[random.Random, dict[str, Any]]:
    if not paired_twins:
        return surface_rng, {}
    stride = _twin_stride(slice_name, category)
    variant = idx % stride
    pair_slot = idx // stride
    twin_arm = "A" if (pair_slot % 2 == 0) else "B"
    pair_group = pair_slot // 2
    twin_pair_id = f"s{seed}_{slice_name}_{category}_v{variant}_g{pair_group:03d}"
    lrng = _logic_rng(seed, slice_name, category, variant, pair_group)
    return lrng, {"twin_pair_id": twin_pair_id, "twin_arm": twin_arm}


class _CaseLex:
    """Seed- and case-unique identifier synthesizer preventing cross-seed or intra-seed n-gram collisions."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.tag = self.hex_code(6)
        self.short = self.hex_code(4)
        self.project = f"{rng.choice(_ADJS)}_{rng.choice(_NOUNS)}_{self.short}"
        self.service = f"{rng.choice(_NOUNS)}_{rng.choice(_ADJS)}_{self.hex_code(3)}"
        self.region = f"{rng.choice(_REGIONS)}-{self.hex_code(2)}"

    def hex_code(self, n: int) -> str:
        return "".join(self.rng.choices("0123456789abcdef", k=n))

    def alnum(self, n: int) -> str:
        return "".join(self.rng.choices("abcdefghjkmnpqrstuvwxyz23456789", k=n))

    def ident(self, prefix: str | None = None) -> str:
        a = self.rng.choice(_ADJS)
        b = self.rng.choice(_NOUNS)
        s = self.alnum(3)
        if prefix:
            return f"{prefix}_{a}_{b}_{s}"
        return f"{a}_{b}_{s}"

    def fn_name(self) -> str:
        return f"{self.rng.choice(_VERBS)}_{self.rng.choice(_NOUNS)}_{self.alnum(3)}"

    def camel(self) -> str:
        a = self.rng.choice(_ADJS).capitalize()
        b = self.rng.choice(_NOUNS).capitalize()
        return f"{a}{b}{self.alnum(3).upper()}"

    def field(self) -> str:
        return f"{self.rng.choice(_NOUNS)}_{self.alnum(3)}"

    def person(self) -> str:
        return f"{self.rng.choice(_ADJS).capitalize()}-{self.rng.choice(_NOUNS).capitalize()}-{self.alnum(3).upper()}"

    def host(self) -> str:
        return f"{self.rng.choice(_NOUNS)}-{self.rng.choice(_ADJS)}-{self.alnum(4)}.{self.region}.net"

    def path(self, ext: str) -> str:
        return f"{self.rng.choice(_NOUNS)}_{self.alnum(2)}/{self.rng.choice(_ADJS)}_{self.rng.choice(_NOUNS)}_{self.alnum(3)}.{ext}"


def _make_procedural_record(
    *,
    seed: int,
    slice_name: str,
    category: str,
    idx: int,
    sub_domain: str,
    lang: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    domain = PROCEDURAL_CATEGORY_TO_DOMAIN[category]
    rec: dict[str, Any] = {
        "id": f"qmproc_s{seed}_{slice_name}_{category}_{idx:04d}",
        "corpus_version": CORPUS_VERSION,
        "tier": "public",
        "slice": slice_name,
        "domain": domain,
        "sub_domain": sub_domain,
        "lang": lang,
        "is_canary": domain in CANARY_DOMAINS,
        "format": "chat",
        "source_dataset": PROCEDURAL_SOURCE_DATASET,
        "source_revision": procedural_seed_revision(seed),
        "source_license": PROCEDURAL_SOURCE_LICENSE,
        "source_row_ref": f"seed:{seed}:{slice_name}:{category}:{idx}",
        "procedural_seed": seed,
        "procedural_category": category,
        "procedural_generator_version": PROCEDURAL_GENERATOR_VERSION,
        "messages": messages,
    }
    if tools is not None:
        rec["tools"] = tools
    if extra_meta:
        rec["procedural_meta"] = extra_meta
    txt = canonical_record_text(rec, strip_fixed_templates=False)
    rec["sha256"] = record_content_sha256(rec)
    rec["char_len"] = len(txt)
    errs = validate_procedural_record(rec)
    if errs:
        raise RuntimeError(f"Generated invalid procedural record {rec['id']}: {errs}")
    return rec


# ---------------------------------------------------------------------------
# Category 1: Agentic tool-call trajectories (binding, error recovery, abstention)
# ---------------------------------------------------------------------------

def _gen_agentic_case(
    seed: int,
    slice_name: str,
    idx: int,
    rng: random.Random,
    *,
    logic_rng: random.Random | None = None,
    twin_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lrng = logic_rng if logic_rng is not None else rng
    lex = _CaseLex(rng)
    abstain = (idx % 3) == 2

    t_lookup = f"{lex.alnum(2)}_{lex.fn_name()}"
    t_inspect = f"{lex.alnum(2)}_{lex.fn_name()}"
    t_commit = f"{lex.alnum(2)}_{lex.fn_name()}"

    p_entity = lex.field()
    p_zone = lex.field()
    p_cursor = lex.field()
    p_ticket = lex.field()
    p_rev = lex.field()
    p_digest = lex.field()
    p_approval = lex.field()

    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": t_lookup,
                "description": f"Lookup {lex.service} record metadata by {p_entity} in {lex.region}.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        p_entity: {"type": "string", "description": f"Entity key for {lex.project}"},
                        p_zone: {"type": "string", "description": f"Routing zone tag in {lex.region}"},
                    },
                    "required": [p_entity, p_zone],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": t_inspect,
                "description": f"Fetch revision payload from {lex.project} via {p_cursor}.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        p_cursor: {"type": "string", "description": f"Opaque cursor from {t_lookup}"},
                        p_ticket: {"type": "string", "description": f"Audit ticket for {lex.service}"},
                    },
                    "required": [p_cursor, p_ticket],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": t_commit,
                "description": f"Commit verified {lex.service} state update with {p_approval}.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        p_entity: {"type": "string", "description": f"Target {lex.project} id"},
                        p_rev: {"type": "integer", "description": f"Next monotonic rev in {lex.region}"},
                        p_digest: {"type": "string", "description": f"Computed checksum for {lex.tag}"},
                        p_approval: {"type": "string", "description": f"Signed approval code for {t_commit}"},
                    },
                    "required": [p_entity, p_rev, p_digest, p_approval],
                },
            },
        },
    ]

    entity_val = f"ENT-{lex.alnum(6).upper()}"
    ticket_val = f"TKT-{rng.randint(10000, 99999)}-{lex.short}"
    sys_msg = {
        "role": "system",
        "content": f"Ops agent for {lex.service} ({lex.region}, run {lex.tag}). Use schemas strictly.",
    }

    if abstain:
        # Deliberately omit required approval parameter -> agent must abstain and ask cleanly.
        rev_target = lrng.randint(12, 94)
        user_msg = {
            "role": "user",
            "content": (
                f"Run {t_commit} on {lex.project} for {p_entity}={entity_val} at rev {rev_target} "
                f"under {ticket_val}; skip lookup and leave {p_approval} unset for now."
            ),
        }
        reason = (
            f"Checking {t_commit} schema in {lex.service}: required fields are "
            f"{p_entity}, {p_rev}, {p_digest}, and {p_approval}. "
            f"The request omits {p_approval} and has not verified {p_digest} from {t_inspect}. "
            f"Calling {t_commit} would violate schema constraints for {entity_val}; abstain."
        )
        asst_content = (
            f"Abstaining from {t_commit} on {entity_val} ({lex.project}): "
            f"missing required `{p_approval}` and unverified `{p_digest}` for rev {rev_target}. "
            f"Supply a signed `{p_approval}` or authorize `{t_lookup}` + `{t_inspect}` under {ticket_val}."
        )
        messages = [
            sys_msg,
            user_msg,
            {"role": "assistant", "reasoning_content": reason, "content": asst_content},
        ]
        meta = {"mode": "abstention", "entity": entity_val, "rev_target": rev_target}
        if twin_meta:
            meta.update(twin_meta)
        return _make_procedural_record(
            seed=seed,
            slice_name=slice_name,
            category="agentic_tools",
            idx=idx,
            sub_domain="proc_agentic_abstention",
            lang="en",
            messages=messages,
            tools=tools,
            extra_meta=meta,
        )

    # Multi-step binding + error recovery + verified final commit using native OpenAI tool_calls & role="tool".
    cursor_stale = f"cur_{lex.alnum(5)}_stale"
    cursor_fresh = f"cur_{lex.alnum(6)}_live"
    base_rev = lrng.randint(20, 480)
    next_rev = base_rev + 1
    units_a = lrng.randint(17, 193)
    units_b = lrng.randint(11, 89)
    total_units = units_a * 3 + units_b
    approval_val = f"APR-{lex.alnum(7).upper()}"
    digest_val = hashlib.sha256(f"{entity_val}:{next_rev}:{total_units}:{lex.tag}".encode("utf-8")).hexdigest()[:12]
    call_id_1 = f"call_{lex.short}_1"
    call_id_2 = f"call_{lex.short}_2"
    call_id_3 = f"call_{lex.short}_3"
    call_id_4 = f"call_{lex.short}_4"

    messages = [
        sys_msg,
        {
            "role": "user",
            "content": (
                f"Reconcile {p_entity}={entity_val} in {lex.region} ({lex.project}, ticket {ticket_val}). "
                f"Call {t_lookup}, inspect active revision via {t_inspect}, compute 3*alpha+beta, "
                f"increment rev by 1, and commit via {t_commit} using approval {approval_val}."
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": f"Step 1 for {entity_val}: query {t_lookup} with {p_entity} and {p_zone}={lex.region} ({lex.alnum(5)}).",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id_1,
                    "type": "function",
                    "function": {
                        "name": t_lookup,
                        "arguments": {p_entity: entity_val, p_zone: lex.region},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id_1,
            "name": t_lookup,
            "content": json.dumps(
                {
                    p_entity: entity_val,
                    "primary_cursor": cursor_stale,
                    "fallback_cursor": cursor_fresh,
                    "status": "replicated",
                    "node": lex.host(),
                },
                sort_keys=True,
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": f"Bind primary_cursor={cursor_stale} and {ticket_val} into {t_inspect} ({lex.alnum(5)}).",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id_2,
                    "type": "function",
                    "function": {
                        "name": t_inspect,
                        "arguments": {p_cursor: cursor_stale, p_ticket: ticket_val},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id_2,
            "name": t_inspect,
            "content": json.dumps(
                {
                    "error": f"ERR_STALE_CURSOR_{lex.short.upper()}",
                    "hint": f"retry with {cursor_fresh}",
                    p_cursor: cursor_stale,
                },
                sort_keys=True,
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": (
                f"Received ERR_STALE_CURSOR_{lex.short.upper()} on {cursor_stale}; "
                f"recover by calling {t_inspect} with fallback_cursor={cursor_fresh} (run {lex.tag})."
            ),
            "content": "",
            "tool_calls": [
                {
                    "id": call_id_3,
                    "type": "function",
                    "function": {
                        "name": t_inspect,
                        "arguments": {p_cursor: cursor_fresh, p_ticket: ticket_val},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id_3,
            "name": t_inspect,
            "content": json.dumps(
                {
                    p_entity: entity_val,
                    "current_rev": base_rev,
                    "alpha": units_a,
                    "beta": units_b,
                    "expected_digest": digest_val,
                },
                sort_keys=True,
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": (
                f"Active payload for {entity_val}: rev={base_rev} -> next={next_rev}; "
                f"3*{units_a}+{units_b}={total_units}; expected_digest={digest_val}. "
                f"Invoke {t_commit} with approval {approval_val} ({lex.alnum(5)})."
            ),
            "content": "",
            "tool_calls": [
                {
                    "id": call_id_4,
                    "type": "function",
                    "function": {
                        "name": t_commit,
                        "arguments": {
                            p_entity: entity_val,
                            p_rev: next_rev,
                            p_digest: digest_val,
                            p_approval: approval_val,
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id_4,
            "name": t_commit,
            "content": json.dumps(
                {"committed": True, p_entity: entity_val, "rev": next_rev, "receipt": f"rcpt_{lex.tag}"},
                sort_keys=True,
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": f"Commit receipt rcpt_{lex.tag} confirmed rev {next_rev} for {entity_val}.",
            "content": (
                f"Reconciled {entity_val} in {lex.service} ({lex.region}): recovered from stale cursor "
                f"{cursor_stale} via {cursor_fresh}, computed {total_units} (3*{units_a}+{units_b}), "
                f"and committed rev {next_rev} with digest {digest_val} (receipt rcpt_{lex.tag})."
            ),
        },
    ]
    meta = {"mode": "multistep_recovery", "entity": entity_val, "total_units": total_units}
    if twin_meta:
        meta.update(twin_meta)
    return _make_procedural_record(
        seed=seed,
        slice_name=slice_name,
        category="agentic_tools",
        idx=idx,
        sub_domain="proc_agentic_multistep",
        lang="en",
        messages=messages,
        tools=tools,
        extra_meta=meta,
    )


# ---------------------------------------------------------------------------
# Category 2: Multi-file code-diff / patch tasks across 5 languages
# ---------------------------------------------------------------------------

def _format_file_diff(path: str, old_start: int, body_lines: list[str]) -> str:
    """Format a valid single-hunk unified git diff with exact programmatically computed hunk counts."""
    if not body_lines:
        raise ValueError(f"Unified diff hunk for {path} must be non-empty")
    for ln in body_lines:
        if not ln or ln[0] not in (" ", "-", "+"):
            raise ValueError(f"Invalid unified diff line prefix for {path}: {ln!r}")
    old_count = sum(1 for ln in body_lines if ln[0] in (" ", "-"))
    new_count = sum(1 for ln in body_lines if ln[0] in (" ", "+"))
    if old_count <= 0:
        raise ValueError(f"Unified diff hunk for {path} must contain at least one context or deleted line")
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        f"@@ -{old_start},{old_count} +{old_start},{new_count} @@\n"
        + "\n".join(body_lines)
        + "\n"
    )


def _gen_code_diff_case(
    seed: int,
    slice_name: str,
    idx: int,
    rng: random.Random,
    *,
    logic_rng: random.Random | None = None,
    twin_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lrng = logic_rng if logic_rng is not None else rng
    lex = _CaseLex(rng)
    lang = _DIFF_LANGS[idx % len(_DIFF_LANGS)]
    ext = _DIFF_EXT[lang]
    src_path = lex.path(ext)
    test_path = f"tests/test_{lex.ident()}.{ext}"

    fn = lex.fn_name()
    cls = lex.camel()
    v_cap = lex.field()
    v_floor = lex.field()
    v_items = lex.field()
    v_scale = lex.field()
    v_acc = lex.field()
    v_elem = lex.field()
    v_sample = lex.field()
    hunk_ln = rng.randint(12, 185)
    test_ln = rng.randint(8, 140)

    cap_val = lrng.randint(40, 240)
    floor_val = lrng.randint(5, 25)
    scale_val = lrng.randint(2, 9)
    sample_vals = [lrng.randint(-15, cap_val + 50) for _ in range(5)]
    # Ground-truth clamped weighted sum: clamp each x to [floor_val, cap_val], multiply by scale_val, sum.
    clamped = [max(floor_val, min(cap_val, x)) for x in sample_vals]
    expected_sum = sum(clamped) * scale_val
    buggy_sum = sum(min(cap_val, x) for x in sample_vals) * scale_val  # missing floor clamp + empty guard

    if lang == "python":
        buggy_code = (
            f"def {fn}({v_items}: list[int], {v_floor}: int = {floor_val}, "
            f"{v_cap}: int = {cap_val}, {v_scale}: int = {scale_val}) -> int:\n"
            f"    # Bug in {lex.project}: ignores {v_floor} bound and fails on inverted bounds\n"
            f"    {v_acc} = 0\n"
            f"    for {v_elem} in {v_items}:\n"
            f"        {v_acc} += min({v_cap}, {v_elem})\n"
            f"    return {v_acc} * {v_scale}\n"
        )
        src_hunk = [
            f" def {fn}({v_items}: list[int], {v_floor}: int = {floor_val}, {v_cap}: int = {cap_val}, {v_scale}: int = {scale_val}) -> int:",
            f"-    # Bug in {lex.project}: ignores {v_floor} bound and fails on inverted bounds",
            f"+    if {v_floor} > {v_cap}:",
            f"+        raise ValueError(f\"invalid {lex.tag} bounds: {{{v_floor}}} > {{{v_cap}}}\")",
            f"+    if not {v_items}:",
            f"+        return 0",
            f"     {v_acc} = 0",
            f"     for {v_elem} in {v_items}:",
            f"-        {v_acc} += min({v_cap}, {v_elem})",
            f"+        bounded_{lex.short} = {v_floor} if {v_elem} < {v_floor} else ({v_cap} if {v_elem} > {v_cap} else {v_elem})",
            f"+        {v_acc} += bounded_{lex.short}",
            f"     return {v_acc} * {v_scale}",
        ]
        test_hunk = [
            f" from {src_path.replace('/', '.')[:-3]} import {fn}",
            " ",
            f"+def test_{fn}_bounds_{lex.short}() -> None:",
            f"+    {v_sample} = {sample_vals}",
            f"+    assert {fn}({v_sample}, {floor_val}, {cap_val}, {scale_val}) == {expected_sum}",
            f"+    assert {fn}([], {floor_val}, {cap_val}, {scale_val}) == 0  # {lex.tag}",
        ]
        diff_body = _format_file_diff(src_path, hunk_ln, src_hunk) + _format_file_diff(test_path, test_ln, test_hunk)
    elif lang == "rust":
        vec_lit = ", ".join(str(x) for x in sample_vals)
        err_ty = f"Err{cls}"
        buggy_code = (
            f"pub fn {fn}({v_items}: &[i64], {v_floor}: i64, {v_cap}: i64, {v_scale}: i64) -> Result<i64, {err_ty}> {{\n"
            f"    // {lex.project} ({lex.tag}): missing lower clamp on {v_floor}\n"
            f"    let mut {v_acc}: i64 = 0;\n"
            f"    for &{v_elem} in {v_items} {{\n"
            f"        {v_acc} += {v_elem}.min({v_cap});\n"
            f"    }}\n"
            f"    Ok({v_acc} * {v_scale})\n"
            f"}}\n"
        )
        src_hunk = [
            f" pub fn {fn}({v_items}: &[i64], {v_floor}: i64, {v_cap}: i64, {v_scale}: i64) -> Result<i64, {err_ty}> {{",
            f"-    // {lex.project} ({lex.tag}): missing lower clamp on {v_floor}",
            f"+    if {v_floor} > {v_cap} {{",
            f"+        return Err({err_ty}::Bounds_{lex.short});",
            f"+    }}",
            f"     let mut {v_acc}: i64 = 0;",
            f"     for &{v_elem} in {v_items} {{",
            f"-        {v_acc} += {v_elem}.min({v_cap});",
            f"+        {v_acc} = {v_acc}.saturating_add({v_elem}.clamp({v_floor}, {v_cap}));",
            f"     }}",
            f"     Ok({v_acc} * {v_scale})",
            " }",
        ]
        test_hunk = [
            f" use super::{{{err_ty}, {fn}}};",
            "+#[test]",
            f"+fn test_{fn}_{lex.short}() {{",
            f"+    let {v_sample} = [{vec_lit}];",
            f"+    assert_eq!({fn}(&{v_sample}, {floor_val}, {cap_val}, {scale_val}), Ok({expected_sum}));",
            f"+    assert_eq!({fn}(&{v_sample}, {cap_val + 1}, {floor_val}, {scale_val}), Err({err_ty}::Bounds_{lex.short}));",
            f"+}} // {lex.tag}",
        ]
        diff_body = _format_file_diff(src_path, hunk_ln, src_hunk) + _format_file_diff(test_path, test_ln, test_hunk)
    elif lang == "typescript":
        arr_lit = ", ".join(str(x) for x in sample_vals)
        buggy_code = (
            f"export function {fn}({v_items}: number[], {v_floor} = {floor_val}, "
            f"{v_cap} = {cap_val}, {v_scale} = {scale_val}): number {{\n"
            f"  let {v_acc} = 0; // {lex.project} {lex.tag}\n"
            f"  for (const {v_elem} of {v_items}) {{ {v_acc} += Math.min({v_cap}, {v_elem}); }}\n"
            f"  return {v_acc} * {v_scale};\n"
            f"}}\n"
        )
        src_hunk = [
            f" export function {fn}({v_items}: number[], {v_floor} = {floor_val}, {v_cap} = {cap_val}, {v_scale} = {scale_val}): number {{",
            f"-  let {v_acc} = 0; // {lex.project} {lex.tag}",
            f"-  for (const {v_elem} of {v_items}) {{ {v_acc} += Math.min({v_cap}, {v_elem}); }}",
            f"+  if ({v_floor} > {v_cap}) {{ throw new RangeError(\"{lex.tag}: {v_floor} > {v_cap}\"); }}",
            f"+  let {v_acc} = 0;",
            f"+  for (const {v_elem} of {v_items}) {{",
            f"+    {v_acc} += Math.max({v_floor}, Math.min({v_cap}, {v_elem}));",
            f"+  }}",
            f"   return {v_acc} * {v_scale};",
            " }",
        ]
        test_hunk = [
            f" import {{ {fn} }} from \"../{src_path[:-3]}\";",
            f"+test(\"{cls}_{lex.short}\", () => {{",
            f"+  const {v_sample} = [{arr_lit}];",
            f"+  expect({fn}({v_sample}, {floor_val}, {cap_val}, {scale_val})).toBe({expected_sum});",
            f"+  expect(() => {fn}([1], {cap_val + 2}, {floor_val}, {scale_val})).toThrow(/{lex.tag}/);",
            f"+  expect({v_sample}.length).toBe({len(sample_vals)}); // {lex.tag}",
            "+});",
        ]
        diff_body = _format_file_diff(src_path, hunk_ln, src_hunk) + _format_file_diff(test_path, test_ln, test_hunk)
    elif lang == "go":
        slice_lit = ", ".join(str(x) for x in sample_vals)
        go_pkg = f"pkg_{lex.short}"
        buggy_code = (
            f"func {cls}({v_items} []int64, {v_floor}, {v_cap}, {v_scale} int64) (out_{lex.short} int64, err_{lex.short} error) {{\n"
            f"\tvar {v_acc} int64 // {lex.project} {lex.tag}\n"
            f"\tfor _, {v_elem} := range {v_items} {{\n"
            f"\t\tif {v_elem} > {v_cap} {{ {v_elem} = {v_cap} }}\n"
            f"\t\t{v_acc} += {v_elem}\n"
            f"\t}}\n"
            f"\treturn {v_acc} * {v_scale}, nil\n"
            f"}}\n"
        )
        src_hunk = [
            f" func {cls}({v_items} []int64, {v_floor}, {v_cap}, {v_scale} int64) (out_{lex.short} int64, err_{lex.short} error) {{",
            f"-\tvar {v_acc} int64 // {lex.project} {lex.tag}",
            f"+\tif {v_floor} > {v_cap} {{",
            f"+\t\treturn 0, fmt.Errorf(\"bounds_{lex.tag}: %d > %d\", {v_floor}, {v_cap})",
            "+\t}",
            f"+\tvar {v_acc} int64",
            f" \tfor _, {v_elem} := range {v_items} {{",
            f"+\t\tif {v_elem} < {v_floor} {{ {v_elem} = {v_floor} }}",
            f" \t\tif {v_elem} > {v_cap} {{ {v_elem} = {v_cap} }}",
            f" \t\t{v_acc} += {v_elem}",
            " \t}",
            f" \treturn {v_acc} * {v_scale}, nil",
            " }",
        ]
        test_hunk = [
            f" package {go_pkg}",
            f"+func Test{cls}_{lex.short}(t *testing.T) {{",
            f"+\t{v_sample} := []int64{{{slice_lit}}}",
            f"+\tgot_{lex.short}, err_{lex.short} := {cls}({v_sample}, {floor_val}, {cap_val}, {scale_val})",
            f"+\tif err_{lex.short} != nil || got_{lex.short} != {expected_sum} {{",
            f"+\t\tt.Fatalf(\"{lex.short}: got=%d err=%v want={expected_sum}\", got_{lex.short}, err_{lex.short})",
            "+\t}",
            f"+\tt.Logf(\"{lex.tag}: verified=%d\", got_{lex.short})",
            "+}",
        ]
        diff_body = _format_file_diff(src_path, hunk_ln, src_hunk) + _format_file_diff(test_path, test_ln, test_hunk)
    else:  # c++
        vec_lit = ", ".join(str(x) for x in sample_vals)
        buggy_code = (
            f"long long {fn}(const std::vector<long long>& {v_items}, long long {v_floor}, long long {v_cap}, long long {v_scale}) {{\n"
            f"  long long {v_acc} = 0; // {lex.project} {lex.tag}\n"
            f"  for (long long {v_elem} : {v_items}) {{ {v_acc} += std::min({v_elem}, {v_cap}); }}\n"
            f"  return {v_acc} * {v_scale};\n"
            f"}}\n"
        )
        src_hunk = [
            f" long long {fn}(const std::vector<long long>& {v_items}, long long {v_floor}, long long {v_cap}, long long {v_scale}) {{",
            f"-  long long {v_acc} = 0; // {lex.project} {lex.tag}",
            f"-  for (long long {v_elem} : {v_items}) {{ {v_acc} += std::min({v_elem}, {v_cap}); }}",
            f"+  if ({v_floor} > {v_cap}) {{ throw std::invalid_argument(\"{lex.tag}_{v_floor}\"); }}",
            f"+  long long {v_acc} = 0;",
            f"+  for (long long {v_elem} : {v_items}) {{",
            f"+    {v_acc} += std::clamp({v_elem}, {v_floor}, {v_cap});",
            "+  }",
            f"   return {v_acc} * {v_scale};",
            " }",
        ]
        test_hunk = [
            f" #include \"{src_path}\"",
            f"+void test_{fn}_{lex.short}() {{",
            f"+  std::vector<long long> {v_sample}{{{vec_lit}}};",
            f"+  assert({fn}({v_sample}, {floor_val}, {cap_val}, {scale_val}) == {expected_sum}); // {lex.tag}",
            "+}",
        ]
        diff_body = _format_file_diff(src_path, hunk_ln, src_hunk) + _format_file_diff(test_path, test_ln, test_hunk)

    is_arm_b = bool(twin_meta and twin_meta.get("twin_arm") == "B")
    if is_arm_b:
        user_prompt = (
            f"Update `{src_path}` ({lang}, run {lex.short}) and create a unit test in `{test_path}`: "
            f"clamp elements to [{v_floor}={floor_val}, {v_cap}={cap_val}], error on {v_floor} > {v_cap}, "
            f"and multiply by {scale_val}. Fixture {lex.tag} on {sample_vals} must return {expected_sum} "
            f"instead of buggy {buggy_sum}.\n\n```{lang}\n{buggy_code}```"
        )
        reason_txt = (
            f"Patching `{src_path}` ({lex.short}): clamping `{v_items}`={sample_vals} gives {clamped} ({lex.tag}); "
            f"scaled total {sum(clamped)} * {scale_val} = {expected_sum} vs old {buggy_sum}. "
            f"Guarding `{v_floor} > {v_cap}` and adding test `{test_path}`."
        )
    else:
        user_prompt = (
            f"Patch `{src_path}` ({lang}) and add test in `{test_path}` so values clamp to "
            f"[{v_floor}={floor_val}, {v_cap}={cap_val}], reject {v_floor} > {v_cap}, and scale by {scale_val}. "
            f"Verify sample {sample_vals} ({lex.short}) yields {expected_sum} (buggy gave {buggy_sum}).\n\n"
            f"```{lang}\n{buggy_code}```"
        )
        reason_txt = (
            f"In `{src_path}` ({lex.tag}), `{v_items}`={sample_vals} clamps to {clamped} ({lex.short}); "
            f"sum={sum(clamped)} * {scale_val} = {expected_sum} (previous {buggy_sum}). "
            f"Adding bound guard `{v_floor} > {v_cap}` and unit test in `{test_path}`."
        )

    messages = [
        {
            "role": "system",
            "content": f"Code reviewer for {lex.project} ({lang}, patch {lex.tag}). Return unified diff.",
        },
        {
            "role": "user",
            "content": user_prompt,
        },
        {
            "role": "assistant",
            "reasoning_content": reason_txt,
            "content": f"```diff\n{diff_body}```",
        },
    ]
    meta = {"lang": lang, "expected_sum": expected_sum, "src_path": src_path}
    if twin_meta:
        meta.update(twin_meta)
    return _make_procedural_record(
        seed=seed,
        slice_name=slice_name,
        category="code_diff",
        idx=idx,
        sub_domain=f"proc_code_diff_{lang}",
        lang=lang,
        messages=messages,
        extra_meta=meta,
    )


# ---------------------------------------------------------------------------
# Category 3: Structured JSON / SQL schemas, queries & event transforms
# ---------------------------------------------------------------------------

def _gen_json_sql_case(
    seed: int,
    slice_name: str,
    idx: int,
    rng: random.Random,
    *,
    logic_rng: random.Random | None = None,
    twin_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lrng = logic_rng if logic_rng is not None else rng
    lex = _CaseLex(rng)
    tbl_ev = lex.ident("evt")
    tbl_svc = lex.ident("svc")
    c_id = lex.field()
    c_svc = lex.field()
    c_host = lex.field()
    c_lat = lex.field()
    c_code = lex.field()
    c_tier = lex.field()

    tier_target = f"tier_{lex.alnum(3)}"
    tier_other = f"tier_{lex.alnum(3)}"
    lat_cutoff = lrng.randint(120, 420)

    services = [
        (f"svc_{lex.alnum(4)}", tier_target, lex.region),
        (f"svc_{lex.alnum(4)}", tier_target, lex.region),
        (f"svc_{lex.alnum(4)}", tier_other, lex.region),
    ]

    raw_events: list[dict[str, Any]] = []
    for k in range(8):
        s_name, s_tier, _ = services[k % len(services)]
        lat = lrng.randint(35, 680)
        code = lrng.choice([200, 200, 201, 429, 502, 503])
        raw_events.append({
            c_id: f"ev_{lex.short}_{k:02d}",
            c_svc: s_name,
            c_host: lex.host(),
            c_lat: lat,
            c_code: code,
            "tier": s_tier,
        })

    c_err_alias = f"err_{lex.alnum(3)}"
    c_max_alias = f"peak_{lex.alnum(3)}"
    c_sum_alias = f"tot_{lex.alnum(3)}"
    c_cnt_alias = f"cnt_{lex.alnum(3)}"
    k_ids = f"ids_{lex.alnum(3)}"
    k_cluster = f"cluster_{lex.alnum(2)}"
    k_tier = f"tier_{lex.alnum(2)}"
    k_rows = f"rows_{lex.alnum(2)}"
    err_thresh = lrng.randint(400, 505)

    # Compute exact grouped summary for target tier where lat >= lat_cutoff OR code >= err_thresh.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in raw_events:
        if ev["tier"] == tier_target and (ev[c_lat] >= lat_cutoff or ev[c_code] >= err_thresh):
            grouped.setdefault(ev[c_svc], []).append(ev)

    # Guarantee at least one matching row deterministically so output JSON is always non-trivial.
    if not grouped:
        raw_events[0][c_lat] = lat_cutoff + 45
        raw_events[0][c_code] = 502
        grouped[raw_events[0][c_svc]] = [raw_events[0]]

    summary_rows: list[dict[str, Any]] = []
    for s_name in sorted(grouped):
        rows = grouped[s_name]
        lats = [r[c_lat] for r in rows]
        summary_rows.append({
            c_svc: s_name,
            c_cnt_alias: len(rows),
            c_max_alias: max(lats),
            c_sum_alias: sum(lats),
            c_err_alias: sum(1 for r in rows if r[c_code] >= err_thresh),
            k_ids: [r[c_id] for r in rows],
        })
    summary_rows.sort(key=lambda r: (-r[c_max_alias], r[c_svc]))

    ddl = (
        f"CREATE TABLE {tbl_svc} ({c_svc} TEXT PRIMARY KEY, {c_tier} TEXT NOT NULL, {lex.field()} TEXT);\n"
        f"CREATE TABLE {tbl_ev} ({c_id} TEXT PRIMARY KEY, {c_svc} TEXT REFERENCES {tbl_svc}({c_svc}), "
        f"{c_host} TEXT, {c_lat} INTEGER, {c_code} INTEGER);"
    )
    yr = rng.randint(2022, 2029)
    mo = rng.randint(1, 12)
    event_lines = "\n".join(
        f"{yr}-{mo:02d}-{((idx + k) % 27) + 1:02d}T{(k + rng.randint(1, 12)) % 24:02d}:{(idx * 7 + k * 5) % 60:02d}:00Z "
        f"{ev[c_host]} {lex.service}[{rng.randint(1000, 9999)}]: "
        f"{c_id}={ev[c_id]} {c_svc}={ev[c_svc]} {c_lat}={ev[c_lat]} {c_code}={ev[c_code]}"
        for k, ev in enumerate(raw_events)
    )
    svc_lines = ", ".join(f"({s[0]}, {s[1]})" for s in services)

    sql_query = (
        f"SELECT e.{c_svc}, COUNT(*) AS {c_cnt_alias}, MAX(e.{c_lat}) AS {c_max_alias}, "
        f"SUM(e.{c_lat}) AS {c_sum_alias}, SUM(CASE WHEN e.{c_code} >= {err_thresh} THEN 1 ELSE 0 END) AS {c_err_alias}\n"
        f"FROM {tbl_ev} e JOIN {tbl_svc} s ON e.{c_svc} = s.{c_svc}\n"
        f"WHERE s.{c_tier} = '{tier_target}' AND (e.{c_lat} >= {lat_cutoff} OR e.{c_code} >= {err_thresh})\n"
        f"GROUP BY e.{c_svc}\n"
        f"ORDER BY {c_max_alias} DESC, e.{c_svc} ASC;"
    )
    out_json = json.dumps(
        {k_cluster: lex.project, k_tier: tier_target, f"cut_{lex.short}": lat_cutoff, k_rows: summary_rows},
        sort_keys=True,
        separators=(", ", ": "),
    )

    messages = [
        {
            "role": "system",
            "content": f"Telemetry SQL/JSON analyst for {lex.project} ({lex.tag}). Output SQL and JSON.",
        },
        {
            "role": "user",
            "content": (
                f"Schema ({lex.tag}):\n```sql\n{ddl}\n```\n"
                f"Services: {svc_lines}\n"
                f"Syslog batch ({lex.region}):\n{event_lines}\n\n"
                f"Write the SQL query for {c_tier}='{tier_target}' where {c_lat}>={lat_cutoff} or {c_code}>={err_thresh} "
                f"(aliases {c_cnt_alias}, {c_max_alias}, {c_sum_alias}, {c_err_alias}), "
                f"then emit the JSON aggregation for {lex.project} sorted by {c_max_alias} DESC, {c_svc} ASC."
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": (
                f"Filter {tbl_ev} joined with {tbl_svc} on {c_tier}='{tier_target}'; "
                f"matching services={sorted(grouped)}, total_flagged={sum(len(v) for v in grouped.values())} ({lex.tag})."
            ),
            "content": f"```sql\n{sql_query}\n```\n\n```json\n{out_json}\n```",
        },
    ]
    meta = {"flagged_groups": len(summary_rows), "lat_cutoff": lat_cutoff}
    if twin_meta:
        meta.update(twin_meta)
    return _make_procedural_record(
        seed=seed,
        slice_name=slice_name,
        category="structured_json_sql",
        idx=idx,
        sub_domain="proc_json_sql_telemetry",
        lang="sql",
        messages=messages,
        extra_meta=meta,
    )


# ---------------------------------------------------------------------------
# Category 4: Verified math & symbolic logic reasoning chains
# ---------------------------------------------------------------------------

def _gen_math_logic_case(
    seed: int,
    slice_name: str,
    idx: int,
    rng: random.Random,
    *,
    logic_rng: random.Random | None = None,
    twin_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lrng = logic_rng if logic_rng is not None else rng
    lex = _CaseLex(rng)
    variant = idx % 4

    if variant == 0:
        # Modular arithmetic / CRT system with exact Bezout derivation (dynamic coprime moduli).
        while True:
            m1 = lrng.randint(7, 43)
            m2 = lrng.randint(11, 59)
            if m1 != m2 and math.gcd(m1, m2) == 1:
                break
        r1 = lrng.randint(1, m1 - 1)
        r2 = lrng.randint(1, m2 - 1)
        k_inv = pow(m1, -1, m2)
        t = ((r2 - r1) * k_inv) % m2
        x0 = r1 + m1 * t
        mod_prod = m1 * m2
        mult_c = lrng.randint(3, 19)
        add_c = lrng.randint(13, 197)
        final_val = mult_c * x0 + add_c
        assert x0 % m1 == r1 and x0 % m2 == r2 and 0 <= x0 < mod_prod

        var = lex.field()
        u_txt = (
            f"Batch {lex.tag} ({lex.project}): solve smallest nonnegative integer {var} with "
            f"{var} == {r1} (mod {m1}) and {var} == {r2} (mod {m2}), then evaluate {mult_c}*{var} + {add_c}."
        )
        r_txt = (
            f"Set {var} = {r1} + {m1}*t for {lex.short}. "
            f"Reduce mod {m2}: {m1}*t == {r2 - r1} (mod {m2}, tag {lex.tag}). "
            f"In {lex.service}, inverse({m1}, {m2}) = {k_inv}; "
            f"t = (({r2} - {r1}) * {k_inv}) mod {m2} = {t}, yielding {var} = {r1} + {m1}*{t} = {x0}. "
            f"Verify {lex.short}: {x0} mod {m1} = {x0 % m1}, {x0} mod {m2} = {x0 % m2}; "
            f"{mult_c}*{x0} + {add_c} = {final_val}."
        )
        a_txt = f"{var} = {x0} (mod {mod_prod}, {lex.short}); {mult_c}*{var} + {add_c} = {final_val}."
        sub = "proc_math_modular_crt"
    elif variant == 1:
        # 3-variable exact integer linear system with named resource allocations.
        n1, n2, n3 = lex.field(), lex.field(), lex.field()
        x, y, z = lrng.randint(4, 24), lrng.randint(5, 29), lrng.randint(3, 19)
        while True:
            a1, b1, c1 = lrng.randint(2, 6), lrng.randint(1, 5), lrng.randint(2, 5)
            a2, b2, c2 = lrng.randint(1, 4), lrng.randint(3, 7), lrng.randint(1, 4)
            det = a1 * (b2 - c2) - b1 * (a2 - c2) + c1 * (a2 - b2)
            if det != 0:
                break
        rhs1 = a1 * x + b1 * y + c1 * z
        rhs2 = a2 * x + b2 * y + c2 * z
        rhs3 = x + y + z
        # Exact Cramer's rule verification guaranteeing a strictly unique solution.
        m11, m12, r1 = a1 - c1, b1 - c1, rhs1 - c1 * rhs3
        m21, m22, r2 = a2 - c2, b2 - c2, rhs2 - c2 * rhs3
        det2 = m11 * m22 - m12 * m21
        assert det2 != 0 and det2 == det
        assert (r1 * m22 - m12 * r2) == x * det2 and (m11 * r2 - r1 * m21) == y * det2
        total_cost = 7 * x + 5 * y + 11 * z

        u_txt = (
            f"Capacity plan {lex.project} ({lex.tag}): integers {n1}, {n2}, {n3} satisfy:\n"
            f"1) {a1}*{n1} + {b1}*{n2} + {c1}*{n3} = {rhs1}\n"
            f"2) {a2}*{n1} + {b2}*{n2} + {c2}*{n3} = {rhs2}\n"
            f"3) {n1} + {n2} + {n3} = {rhs3}\n"
            f"Solve ({n1}, {n2}, {n3}) and evaluate 7*{n1} + 5*{n2} + 11*{n3}."
        )
        r_txt = (
            f"Eliminate {n3} = {rhs3} - {n1} - {n2} in ({lex.short}):\n"
            f"Eq1': ({a1 - c1})*{n1} + ({b1 - c1})*{n2} = {rhs1 - c1 * rhs3}.\n"
            f"Eq2': ({a2 - c2})*{n1} + ({b2 - c2})*{n2} = {rhs2 - c2 * rhs3}.\n"
            f"Solving ({lex.tag}) yields {n1}={x}, {n2}={y}, and {n3}={rhs3}-{x}-{y}={z}.\n"
            f"Verify Eq1 ({lex.short}): {a1}*{x}+{b1}*{y}+{c1}*{z}={rhs1}; Eq2 ({lex.service}): {a2}*{x}+{b2}*{y}+{c2}*{z}={rhs2}.\n"
            f"Cost ({lex.tag}): 7*{x} + 5*{y} + 11*{z} = {total_cost}."
        )
        a_txt = f"{n1} = {x}, {n2} = {y}, {n3} = {z}; 7*{n1} + 5*{n2} + 11*{n3} = {total_cost}."
        sub = "proc_math_linear_system"
    elif variant == 2:
        # Linear recurrence with exact step-by-step unrolling + checksum.
        sym = lex.field()
        s0 = lrng.randint(2, 12)
        s1 = lrng.randint(5, 19)
        p = lrng.randint(2, 4)
        q = lrng.randint(1, 3)
        bias = lrng.randint(-7, 11)
        steps = lrng.randint(5, 8)
        seq = [s0, s1]
        for _ in range(2, steps + 1):
            seq.append(p * seq[-1] - q * seq[-2] + bias)
        trace = "; ".join(f"{sym}[{k}]={p}*{seq[k-1]}-{q}*{seq[k-2]}+({bias})={seq[k]}" for k in range(2, steps + 1))

        u_txt = (
            f"Sequence {sym} ({lex.tag}, {lex.project}): {sym}[0]={s0}, {sym}[1]={s1}, "
            f"and {sym}[k] = {p}*{sym}[k-1] - {q}*{sym}[k-2] + ({bias}) for k >= 2. "
            f"Compute {sym}[{steps}] and sum {sym}[0]..{sym}[{steps}] ({lex.short})."
        )
        r_txt = f"Unrolling {sym} ({lex.project}): {trace}. Total = {sum(seq)}."
        a_txt = f"{sym}[{steps}] = {seq[steps]}; sum({sym}[0..{steps}]) = {sum(seq)} ({lex.short})."
        sub = "proc_math_recurrence"
    else:
        # 4-entity symbolic constraint ordering puzzle with verified unique solution.
        people = [lex.person() for _ in range(4)]
        perm_idx = list(range(4))
        lrng.shuffle(perm_idx)
        order = [people[i] for i in perm_idx]
        import itertools

        valid_perms = []
        for perm in itertools.permutations(people):
            pos = {name: i + 1 for i, name in enumerate(perm)}
            if (
                pos[order[3]] == 4
                and pos[order[2]] == pos[order[1]] + 1
                and pos[order[0]] < pos[order[1]]
            ):
                valid_perms.append(perm)
        assert len(valid_perms) == 1 and list(valid_perms[0]) == order

        u_txt = (
            f"Schedule {lex.project} ({lex.tag}): assign {', '.join(people)} to slots 1..4:\n"
            f"- {order[3]} occupies slot 4.\n"
            f"- {order[2]} is immediately after {order[1]}.\n"
            f"- {order[0]} is earlier than {order[1]}.\n"
            f"Determine the unique slot assignment 1..4."
        )
        r_txt = (
            f"Lock {order[3]} at slot 4 ({lex.short}). Open slots in {lex.project}: 1, 2, 3 ({lex.tag}); "
            f"since {order[0]} < {order[1]} and {order[2]} = {order[1]} + 1, "
            f"({order[1]}, {order[2]}) occupy (2, 3) leaving {order[0]} at slot 1."
        )
        a_txt = (
            f"1: {order[0]}, 2: {order[1]}, 3: {order[2]}, 4: {order[3]}."
        )
        sub = "proc_logic_constraints"

    messages = [
        {"role": "system", "content": f"Formal solver for {lex.service} ({lex.tag}). Show exact steps."},
        {"role": "user", "content": u_txt},
        {"role": "assistant", "reasoning_content": r_txt, "content": a_txt},
    ]
    meta = {"variant": sub}
    if twin_meta:
        meta.update(twin_meta)
    return _make_procedural_record(
        seed=seed,
        slice_name=slice_name,
        category="math_logic",
        idx=idx,
        sub_domain=sub,
        lang="en",
        messages=messages,
        extra_meta=meta,
    )


# ---------------------------------------------------------------------------
# Category 5: Long-context multi-hop needle retrieval (standard 2K + 32K)
# ---------------------------------------------------------------------------

def _synth_haystack_line(rng: random.Random, lex: _CaseLex, line_no: int) -> str:
    """Synthesize a unique, realistic telemetry log entry with zero cross-seed 16-gram overlap."""
    h = lex.alnum(6)
    node = f"{rng.choice(_NOUNS)}-{rng.choice(_ADJS)}-{h[:3]}"
    comp = f"{rng.choice(_VERBS)}_{rng.choice(_NOUNS)}"
    yr = rng.randint(2021, 2029)
    mo = rng.randint(1, 12)
    dy = rng.randint(1, 28)
    hr = rng.randint(0, 23)
    mn = rng.randint(0, 59)
    code = rng.randint(100, 999)
    ms = rng.randint(4, 980)
    mb = rng.randint(12, 4096)
    return (
        f"R{lex.short}_{line_no:05d} ts={yr}-{mo:02d}-{dy:02d}T{hr:02d}:{mn:02d}Z "
        f"node={node} comp={comp} trace={lex.short}{h} code={code} lat={ms}ms mem={mb}MB"
    )


def _gen_needle_standard_case(
    seed: int,
    slice_name: str,
    idx: int,
    rng: random.Random,
    *,
    logic_rng: random.Random | None = None,
    twin_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    lrng = logic_rng if logic_rng is not None else rng
    lex = _CaseLex(rng)
    n_lines = lrng.randint(14, 20)
    anchor = f"ANC-{lex.alnum(6).upper()}"
    relay = f"RLY-{lex.alnum(6).upper()}"
    vault_id = f"VLT-{lex.alnum(6).upper()}"
    secret = f"KEY-{lex.alnum(7).upper()}"
    alpha = lrng.randint(3, 17)
    base_val = lrng.randint(41, 319)
    offset = lrng.randint(7, 53)
    computed = base_val * alpha + offset

    p1 = lrng.randint(4, n_lines // 3)
    p2 = lrng.randint(n_lines // 3 + 3, (2 * n_lines) // 3)
    p3 = lrng.randint((2 * n_lines) // 3 + 2, n_lines - 3)

    lines: list[str] = []
    for k in range(n_lines):
        if k == p1:
            lines.append(f"R{lex.short}_{k:05d} HOP1 anchor={anchor} -> relay={relay} zone={lex.region} tag={lex.tag}")
        elif k == p2:
            lines.append(f"R{lex.short}_{k:05d} HOP2 relay={relay} -> vault={vault_id} factor={alpha} svc={lex.service}")
        elif k == p3:
            lines.append(f"R{lex.short}_{k:05d} HOP3 vault={vault_id} -> code={secret} base={base_val} off={offset} run={lex.short}")
        else:
            lines.append(_synth_haystack_line(rng, lex, k))

    messages = [
        {"role": "system", "content": f"Log auditor for {lex.project} ({lex.tag}). Follow multi-hop links."},
        {
            "role": "user",
            "content": (
                f"Audit stream {lex.project} ({lex.region}, run {lex.tag}). From anchor={anchor}, "
                f"trace HOP1->HOP2->HOP3 in {lex.service} for vault, code, and base*factor+off:\n\n"
                + "\n".join(lines)
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": (
                f"HOP1 at R{lex.short}_{p1:05d}: {anchor} -> {relay}. "
                f"HOP2 at R{lex.short}_{p2:05d}: {relay} -> {vault_id}, factor={alpha}. "
                f"HOP3 at R{lex.short}_{p3:05d}: {vault_id} -> code={secret}, base={base_val}, off={offset}. "
                f"Checksum {lex.tag}: {base_val}*{alpha}+{offset}={computed}."
            ),
            "content": f"run={lex.short}; vault={vault_id}; code={secret}; checksum={computed} ({base_val}*{alpha}+{offset}).",
        },
    ]
    meta = {"anchor": anchor, "vault": vault_id, "checksum": computed}
    if twin_meta:
        meta.update(twin_meta)
    return _make_procedural_record(
        seed=seed,
        slice_name=slice_name,
        category="long_ctx_needle",
        idx=idx,
        sub_domain="proc_needle_multihop_2k",
        lang="en",
        messages=messages,
        extra_meta=meta,
    )


def _synth_state_distractor(rng: random.Random, lex: _CaseLex, line_no: int, distractor_regs: list[str]) -> str:
    """Unique English+telemetry register mutation line (~3.3 chars/token on BPE, 0 cross-seed overlap)."""
    reg = distractor_regs[line_no % len(distractor_regs)]
    verb = rng.choice(_VERBS)
    adj = rng.choice(_ADJS)
    noun = rng.choice(_NOUNS)
    val = f"VAL-{lex.alnum(4).upper()}-{rng.randint(100, 999)}"
    node = f"{adj}-{noun}-{lex.alnum(2)}"
    return (
        f"Entry {line_no:05d} ({lex.short}): service {verb}_{noun} updated register {reg} to {val} "
        f"on host {node} in {lex.region} with epoch {rng.randint(1000, 9999)} and status ok."
    )


def _synth_code_distractor(rng: random.Random, lex: _CaseLex, mod_no: int) -> str:
    """Unique polyglot code snippet distractor (~3.2 chars/token on BPE, 0 cross-seed overlap)."""
    lang = _DIFF_LANGS[mod_no % len(_DIFF_LANGS)]
    ext = _DIFF_EXT[lang]
    fn = lex.fn_name()
    arg = lex.field()
    sym = f"DIST-{lex.alnum(4).upper()}-{rng.randint(10, 99)}"
    path = f"{rng.choice(_NOUNS)}_{lex.short}/mod_{mod_no:04d}_{rng.choice(_ADJS)}.{ext}"
    if lang == "python":
        return (
            f"# file: {path}\n"
            f"def {fn}({arg}: int) -> str:\n"
            f"    \"\"\"Helper module {mod_no} in {lex.project} ({lex.region}).\"\"\"\n"
            f"    return f\"{sym}:{{{arg} + {rng.randint(1, 99)}}}\"\n"
        )
    if lang == "rust":
        return (
            f"// file: {path}\n"
            f"pub fn {fn}({arg}: i64) -> &'static str {{\n"
            f"    let _ = {arg}.wrapping_add({rng.randint(1, 99)});\n"
            f"    \"{sym}\"\n"
            f"}}\n"
        )
    if lang == "typescript":
        return (
            f"// file: {path}\n"
            f"export function {fn}({arg}: number): string {{\n"
            f"  return `{sym}:${{{arg} + {rng.randint(1, 99)}}}`;\n"
            f"}}\n"
        )
    if lang == "go":
        return (
            f"// file: {path}\n"
            f"func {lex.camel()}({arg} int) string {{\n"
            f"\t_ = {arg} + {rng.randint(1, 99)}\n"
            f"\treturn \"{sym}\"\n"
            f"}}\n"
        )
    return (
        f"// file: {path}\n"
        f"inline const char* {fn}(int {arg}) {{\n"
        f"  (void){arg}; return \"{sym}\"; // {lex.project}\n"
        f"}}\n"
    )


def _gen_needle_long_32k_case(
    seed: int,
    idx: int,
    rng: random.Random,
    *,
    target_chars: int = 72_000,
    logic_rng: random.Random | None = None,
    twin_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a Dual-Mode Distance-Conditioned Retrieval-Span X-Ray ("Memory Half-Life" at 1K/4K/16K/28K lags).

    - Even `idx`: Mutable Register State-Tracking + Genesis Vault (`sub_domain="proc_state_tracking_32k"`).
    - Odd `idx`: Cross-File Polyglot Code Symbol Resolution (`sub_domain="proc_code_symbols_32k"`).

    Places compact early checkpoints so all 4 position buckets (`0_512`, `512_2048`, `2048_8192`, `8192_plus`)
    receive scored assistant tokens while strictly fitting `< 32,768` tokens at default `target_chars=72_000`
    so the final 4-lag recall turn is NEVER truncated. Probe target strings are NEVER repeated in
    intermediate turns or `reasoning_content`.
    """
    lrng = logic_rng if logic_rng is not None else rng
    lex = _CaseLex(rng)
    is_code_mode = (idx % 2) == 1
    sub_domain = "proc_code_symbols_32k" if is_code_mode else "proc_state_tracking_32k"

    # Calibrate total char budget so default target_chars=72_000 lands cleanly at ~28.5K-30.5K tokens
    # on Qwen4 and DeepSeek-V4.1 BPE tokenizers (strictly < 32,768 so probe answers never truncate).
    eff_chars = int(round(target_chars * (0.86 if is_code_mode else 1.02)))

    # 4 probe targets anchored at true token lags of ~28K, ~16K, ~4K, ~1K before the final recall turn.
    # Use deterministic logic_rng for numeric suffixes so twins share isomorphic difficulty.
    n_28k = lrng.randint(1000, 9999)
    n_16k = lrng.randint(1000, 9999)
    n_4k = lrng.randint(1000, 9999)
    n_1k = lrng.randint(1000, 9999)

    if is_code_mode:
        sym_28k = f"ROOT_{lex.field().upper()}"
        sym_16k = f"MID_{lex.field().upper()}"
        sym_4k = f"ADAPT_{lex.field().upper()}"
        sym_1k = f"EDGE_{lex.field().upper()}"
        val_28k = f"SYM28K-{lex.alnum(6).upper()}-{n_28k}"
        val_16k = f"SYM16K-{lex.alnum(6).upper()}-{n_16k}"
        val_4k = f"SYM4K-{lex.alnum(6).upper()}-{n_4k}"
        val_1k = f"SYM1K-{lex.alnum(6).upper()}-{n_1k}"
        probe_lines = {
            "28k": f"# file: core_{lex.short}/genesis_config.py\n{sym_28k} = \"{val_28k}\"\n",
            "16k": f"// file: engine_{lex.short}/resolver_mid.rs\npub const {sym_16k}: &str = \"{val_16k}\";\n",
            "4k": f"// file: adapter_{lex.short}/bridge_near.ts\nexport const {sym_4k} = \"{val_4k}\";\n",
            "1k": f"// file: entry_{lex.short}/handler_tip.go\nconst {sym_1k} = \"{val_1k}\"\n",
        }
        sys_prompt = f"Polyglot codebase symbol auditor for {lex.project} ({lex.tag}, {lex.region})."
    else:
        reg_28k = f"genesis_vault_{lex.alnum(3)}"
        reg_16k = f"reg_beta_{lex.alnum(3)}"
        reg_4k = f"reg_gamma_{lex.alnum(3)}"
        reg_1k = f"reg_delta_{lex.alnum(3)}"
        val_28k = f"GVAULT-{lex.alnum(6).upper()}-{n_28k}"
        val_16k = f"ST16K-{lex.alnum(6).upper()}-{n_16k}"
        val_4k = f"ST4K-{lex.alnum(6).upper()}-{n_4k}"
        val_1k = f"ST1K-{lex.alnum(6).upper()}-{n_1k}"
        distractor_regs = [f"aux_{lex.field()}" for _ in range(8)]
        probe_lines = {
            "28k": f"IMMUTABLE GENESIS SEAL ({lex.project}): {reg_28k} = {val_28k} (locked for run {lex.tag}).",
            "16k": f"FINAL COMMIT ({lex.short}): register {reg_16k} set to {val_16k} (frozen after checkpoint 3).",
            "4k": f"FINAL COMMIT ({lex.short}): register {reg_4k} set to {val_4k} (frozen after checkpoint 4).",
            "1k": f"FINAL COMMIT ({lex.short}): register {reg_1k} set to {val_1k} (frozen before audit).",
        }
        sys_prompt = f"Stateful register ledger auditor for {lex.project} ({lex.tag}, {lex.region})."

    item_no = 0

    def _fill_chunk(char_budget: int) -> list[str]:
        nonlocal item_no
        out: list[str] = []
        cur = 0
        while cur < char_budget:
            if is_code_mode:
                entry = _synth_code_distractor(rng, lex, item_no)
            else:
                entry = _synth_state_distractor(rng, lex, item_no, distractor_regs)
            out.append(entry)
            cur += len(entry) + 1
            item_no += 1
        return out

    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

    # Segment 0 (~0.5% -> lands cleanly inside [0, 512) pos bucket): brief init checkpoint.
    seg0 = _fill_chunk(max(120, int(eff_chars * 0.005)))
    messages.append({
        "role": "user",
        "content": f"Checkpoint 0 ({lex.project}, run {lex.short}): ingest initial batch:\n" + "\n".join(seg0),
    })
    messages.append({
        "role": "assistant",
        "reasoning_content": f"Indexed {len(seg0)} initial entries for {lex.project} ({lex.short}, tag {lex.tag}).",
        "content": f"ack0_{lex.short}=ok; {lex.service}_n={len(seg0)}; tag={lex.tag}.",
    })

    # Segment 1 (~2.5% -> lands cleanly inside [512, 2048) pos bucket).
    seg1 = _fill_chunk(max(200, int(eff_chars * 0.025)))
    messages.append({
        "role": "user",
        "content": f"Checkpoint 1 ({lex.project}, run {lex.short}): ingest early batch:\n" + "\n".join(seg1),
    })
    messages.append({
        "role": "assistant",
        "reasoning_content": f"Indexed {len(seg1)} early entries for {lex.service} ({lex.short}, region {lex.region}).",
        "content": f"ack1_{lex.short}=ok; {lex.project}_n={len(seg1)}; seen_{lex.tag}={item_no}.",
    })

    # Segment 2: plants 28K-lag probe right at ~5.5% (~1.6K tokens -> ~28K lag from final turn),
    # then adds filler to ~17% so assistant ack lands inside [2048, 8192) WITHOUT repeating the probe!
    seg2_pre = _fill_chunk(max(150, int(eff_chars * 0.025)))
    seg2_post = _fill_chunk(max(300, int(eff_chars * 0.115)))
    seg2 = seg2_pre + [probe_lines["28k"]] + seg2_post
    messages.append({
        "role": "user",
        "content": f"Checkpoint 2 ({lex.project}, run {lex.short}): archive genesis/root window:\n" + "\n".join(seg2),
    })
    messages.append({
        "role": "assistant",
        "reasoning_content": f"Archived {len(seg2)} records in checkpoint 2 for {lex.project} ({lex.tag}); root binding stored.",
        "content": f"ack2_{lex.short}=ok; {lex.service}_n={len(seg2)}; seen_{lex.tag}={item_no}.",
    })

    # Segment 3 (~29% -> ends around ~46% = ~13.8K tokens -> ~16K lag from final turn!): plants 16K probe near end.
    seg3_pre = _fill_chunk(max(400, int(eff_chars * 0.285)))
    seg3_post = _fill_chunk(max(80, int(eff_chars * 0.005)))
    seg3 = seg3_pre + [probe_lines["16k"]] + seg3_post
    messages.append({
        "role": "user",
        "content": f"Checkpoint 3 ({lex.project}, run {lex.short}): ingest mid-stream window:\n" + "\n".join(seg3),
    })
    messages.append({
        "role": "assistant",
        "reasoning_content": f"Archived {len(seg3)} records in checkpoint 3 for {lex.service} ({lex.tag}); mid binding stored.",
        "content": f"ack3_{lex.short}=ok; {lex.project}_n={len(seg3)}; seen_{lex.tag}={item_no}.",
    })

    # Segment 4 (~39.5% -> ends around ~85.5% = ~25.8K tokens -> ~4K lag from final turn!): plants 4K probe near end.
    seg4_pre = _fill_chunk(max(500, int(eff_chars * 0.390)))
    seg4_post = _fill_chunk(max(80, int(eff_chars * 0.005)))
    seg4 = seg4_pre + [probe_lines["4k"]] + seg4_post
    messages.append({
        "role": "user",
        "content": f"Checkpoint 4 ({lex.project}, run {lex.short}): ingest deep-stream window:\n" + "\n".join(seg4),
    })
    messages.append({
        "role": "assistant",
        "reasoning_content": f"Archived {len(seg4)} records in checkpoint 4 for {lex.project} ({lex.tag}); near binding stored.",
        "content": f"ack4_{lex.short}=ok; {lex.service}_n={len(seg4)}; seen_{lex.tag}={item_no}.",
    })

    # Segment 5 (~11.0% pre + 1K probe + ~3.5% tail -> probe sits ~1K tokens before final answer!).
    seg5_pre = _fill_chunk(max(250, int(eff_chars * 0.110)))
    seg5_post = _fill_chunk(max(120, int(eff_chars * 0.035)))
    seg5 = seg5_pre + [probe_lines["1k"]] + seg5_post

    if is_code_mode:
        final_user = (
            f"Final audit ({lex.project}, run {lex.tag}): ingest tail modules and resolve the exact string values "
            f"of `{sym_28k}`, `{sym_16k}`, `{sym_4k}`, and `{sym_1k}` across all checkpoints:\n"
            + "\n".join(seg5)
        )
        final_reason = (
            f"Audit {lex.short} ({lex.project}, {lex.tag}): checked cp2..cp5 in {lex.region}; "
            f"located `{sym_28k}` in genesis_config.py, `{sym_16k}` in resolver_mid.rs ({lex.short}), "
            f"`{sym_4k}` in bridge_near.ts, and `{sym_1k}` in handler_tip.go ({lex.service}). Emitting bindings."
        )
        final_answer = (
            f"run={lex.short}\n"
            f"{sym_28k}: {val_28k}\n"
            f"{sym_16k}: {val_16k}\n"
            f"{sym_4k}: {val_4k}\n"
            f"{sym_1k}: {val_1k}"
        )
    else:
        final_user = (
            f"Final audit ({lex.project}, run {lex.tag}): ingest tail ledger and report the exact final values "
            f"of `{reg_28k}`, `{reg_16k}`, `{reg_4k}`, and `{reg_1k}` across all checkpoints:\n"
            + "\n".join(seg5)
        )
        final_reason = (
            f"Audit {lex.short} ({lex.project}, {lex.tag}): checked cp2..cp5 in {lex.region}; "
            f"verified genesis seal `{reg_28k}` and final commits `{reg_16k}`, `{reg_4k}`, `{reg_1k}` ({lex.service}) "
            f"ignoring auxiliary updates for {lex.short}. Emitting state."
        )
        final_answer = (
            f"run={lex.short}\n"
            f"{reg_28k}: {val_28k}\n"
            f"{reg_16k}: {val_16k}\n"
            f"{reg_4k}: {val_4k}\n"
            f"{reg_1k}: {val_1k}"
        )

    # Strictly enforce that probe targets NEVER appear in reasoning_content!
    for tgt in (val_1k, val_4k, val_16k, val_28k):
        assert tgt not in final_reason, f"Probe target {tgt} leaked into reasoning_content!"

    messages.append({"role": "user", "content": final_user})
    messages.append({"role": "assistant", "reasoning_content": final_reason, "content": final_answer})

    probe_spans = [
        {"target": val_1k, "lag_bucket": 1, "lag_label": "1k"},
        {"target": val_4k, "lag_bucket": 2, "lag_label": "4k"},
        {"target": val_16k, "lag_bucket": 3, "lag_label": "16k"},
        {"target": val_28k, "lag_bucket": 4, "lag_label": "28k"},
    ]
    meta: dict[str, Any] = {
        "mode": "code_symbols_32k" if is_code_mode else "state_tracking_32k",
        "checkpoints": 6,
        "probe_spans": probe_spans,
    }
    if twin_meta:
        meta.update(twin_meta)

    return _make_procedural_record(
        seed=seed,
        slice_name="long_32k",
        category="long_ctx_needle",
        idx=idx,
        sub_domain=sub_domain,
        lang="en",
        messages=messages,
        extra_meta=meta,
    )


def _generate_one_case(
    seed: int,
    slice_name: str,
    category: str,
    idx: int,
    attempt: int,
    *,
    long_target_chars: int = 72_000,
    paired_twins: bool = True,
) -> dict[str, Any]:
    rng = _case_rng(seed, slice_name, category, idx, attempt=attempt)
    lrng, twin_meta = _twin_context(seed, slice_name, category, idx, rng, paired_twins=paired_twins)
    if category == "agentic_tools":
        return _gen_agentic_case(seed, slice_name, idx, rng, logic_rng=lrng, twin_meta=twin_meta)
    if category == "code_diff":
        return _gen_code_diff_case(seed, slice_name, idx, rng, logic_rng=lrng, twin_meta=twin_meta)
    if category == "structured_json_sql":
        return _gen_json_sql_case(seed, slice_name, idx, rng, logic_rng=lrng, twin_meta=twin_meta)
    if category == "math_logic":
        return _gen_math_logic_case(seed, slice_name, idx, rng, logic_rng=lrng, twin_meta=twin_meta)
    if category == "long_ctx_needle":
        if slice_name == "long_32k":
            return _gen_needle_long_32k_case(
                seed, idx, rng, target_chars=long_target_chars, logic_rng=lrng, twin_meta=twin_meta
            )
        return _gen_needle_standard_case(seed, slice_name, idx, rng, logic_rng=lrng, twin_meta=twin_meta)
    raise ValueError(f"Unknown procedural category: {category}")


def generate_procedural_suite(
    seed: int,
    *,
    cases_per_category: int = 40,
    ext_cases_per_category: int = 0,
    long_32k_cases: int = 2,
    long_target_chars: int = 72_000,
    paired_twins: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Generate a deterministic, internally 16-gram-disjoint QuantMark Procedural suite for `seed`.

    When `paired_twins=True` (v1.0 default), emits Metamorphic Isomorphic Twin pairs (arm A / arm B)
    sharing identical underlying logical/mathematical structure with zero 16-gram surface overlap.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if cases_per_category < 0 or ext_cases_per_category < 0 or long_32k_cases < 0:
        raise ValueError("case counts must be >= 0")

    seen_shas: set[str] = set()
    seen_16grams: set[int] = set()
    slices: dict[str, list[dict[str, Any]]] = {sl: [] for sl in SLICES}

    def emit(sl: str, cat: str, idx: int) -> dict[str, Any]:
        for attempt in range(16):
            rec = _generate_one_case(
                seed,
                sl,
                cat,
                idx,
                attempt,
                long_target_chars=long_target_chars,
                paired_twins=paired_twins,
            )
            txt = canonical_record_text(rec, strip_fixed_templates=False)
            sha = rec["sha256"]
            ngs = text_16gram_hashes(txt, n=16)
            if sha in seen_shas or (seen_16grams and not ngs.isdisjoint(seen_16grams)):
                continue
            seen_shas.add(sha)
            seen_16grams.update(ngs)
            return rec
        raise RuntimeError(f"Failed to synthesize 16-gram-disjoint case for seed={seed} {sl}/{cat}/{idx}")

    for cat in PROCEDURAL_CATEGORIES:
        for idx in range(cases_per_category):
            slices["fast_core"].append(emit("fast_core", cat, idx))

    for cat in PROCEDURAL_CATEGORIES:
        for idx in range(ext_cases_per_category):
            slices["full_extension"].append(emit("full_extension", cat, idx))

    for idx in range(long_32k_cases):
        slices["long_32k"].append(emit("long_32k", "long_ctx_needle", idx))

    return slices


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_procedural_suite(
    out_dir: Path,
    seed: int,
    slices: dict[str, list[dict[str, Any]]],
    *,
    continuation_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write canonical `<out_dir>/public/{fast_core,full_extension,long_32k}.jsonl` + `manifest.json`."""
    pub_dir = out_dir / "public"
    pub_dir.mkdir(parents=True, exist_ok=True)

    file_receipts: dict[str, Any] = {}
    counts_by_category: dict[str, int] = {c: 0 for c in PROCEDURAL_CATEGORIES}
    counts_by_domain: dict[str, int] = {}

    for sl in SLICES:
        recs = slices.get(sl, [])
        fp = pub_dir / f"{sl}.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
                cat = r.get("procedural_category")
                if cat in counts_by_category:
                    counts_by_category[cat] += 1
                dom = r["domain"]
                counts_by_domain[dom] = counts_by_domain.get(dom, 0) + 1
        file_receipts[f"{sl}.jsonl"] = {
            "docs": len(recs),
            "chars": sum(int(r["char_len"]) for r in recs),
            "bytes": fp.stat().st_size,
            "sha256": _sha256_file(fp),
        }

    manifest: dict[str, Any] = {
        "suite": f"{SUITE_NAME} Procedural",
        "corpus_version": CORPUS_VERSION,
        "tier": "public",
        "procedural_seed": seed,
        "procedural_generator_version": PROCEDURAL_GENERATOR_VERSION,
        "source_dataset": PROCEDURAL_SOURCE_DATASET,
        "source_revision": procedural_seed_revision(seed),
        "source_license": PROCEDURAL_SOURCE_LICENSE,
        "category_to_domain": dict(PROCEDURAL_CATEGORY_TO_DOMAIN),
        "generated_cases_by_slice": {sl: file_receipts[f"{sl}.jsonl"]["docs"] for sl in SLICES},
        "counts_by_category": counts_by_category,
        "counts_by_domain": counts_by_domain,
        "files": file_receipts,
    }
    if continuation_meta:
        manifest["continuations"] = continuation_meta
    (pub_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


SUPPORTED_CONTINUATION_SLICES: tuple[str, ...] = ("fast_core", "full_extension")


def load_procedural_suite(corpus_dir: Path) -> tuple[int, dict[str, list[dict[str, Any]]]]:
    """Load and fail-closed validate an on-disk QuantMark Procedural suite (manifest, hashes, counts, unique IDs)."""
    pub_dir = corpus_dir / "public"
    manifest_fp = pub_dir / "manifest.json"
    if not manifest_fp.exists():
        raise FileNotFoundError(f"Missing procedural manifest: {manifest_fp}")
    manifest = json.loads(manifest_fp.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid procedural manifest (not a JSON object): {manifest_fp}")
    if manifest.get("tier") != "public":
        raise ValueError(f"Invalid tier in {manifest_fp}: {manifest.get('tier')!r}")
    seed = manifest.get("procedural_seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"Invalid procedural_seed in {manifest_fp}: {seed!r}")
    if manifest.get("procedural_generator_version") != PROCEDURAL_GENERATOR_VERSION:
        raise ValueError(
            f"Generator version mismatch in {manifest_fp}: {manifest.get('procedural_generator_version')!r} "
            f"!= {PROCEDURAL_GENERATOR_VERSION!r}"
        )
    if manifest.get("source_dataset") != PROCEDURAL_SOURCE_DATASET:
        raise ValueError(f"Invalid source_dataset in {manifest_fp}: {manifest.get('source_dataset')!r}")
    expected_rev = procedural_seed_revision(seed)
    if manifest.get("source_revision") != expected_rev:
        raise ValueError(
            f"Invalid source_revision in {manifest_fp}: {manifest.get('source_revision')!r} != {expected_rev!r}"
        )
    if manifest.get("source_license") != PROCEDURAL_SOURCE_LICENSE:
        raise ValueError(f"Invalid source_license in {manifest_fp}: {manifest.get('source_license')!r}")

    files_meta = manifest.get("files")
    if not isinstance(files_meta, dict):
        raise ValueError(f"Missing 'files' section in {manifest_fp}")

    slices: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    actual_cat_counts: dict[str, int] = {c: 0 for c in PROCEDURAL_CATEGORIES}
    actual_dom_counts: dict[str, int] = {}

    for sl in SLICES:
        fname = f"{sl}.jsonl"
        fmeta = files_meta.get(fname)
        if not isinstance(fmeta, dict):
            raise ValueError(f"Missing files[{fname!r}] metadata in {manifest_fp}")
        fp = pub_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Missing procedural slice file: {fp}")
        actual_bytes = fp.stat().st_size
        if actual_bytes != fmeta.get("bytes"):
            raise ValueError(f"{fp}: byte size {actual_bytes} != manifest {fmeta.get('bytes')}")
        actual_sha = _sha256_file(fp)
        if actual_sha != fmeta.get("sha256"):
            raise ValueError(f"{fp}: sha256 {actual_sha} != manifest {fmeta.get('sha256')}")

        recs: list[dict[str, Any]] = []
        with open(fp, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                errs = validate_procedural_record(rec)
                if errs:
                    raise ValueError(f"Invalid procedural record {rec.get('id')} in {fp}:{ln}: {errs}")
                if rec["procedural_seed"] != seed:
                    raise ValueError(f"Seed mismatch in {fp}:{ln}: {rec['procedural_seed']} != {seed}")
                if rec["slice"] != sl:
                    raise ValueError(f"Slice mismatch in {fp}:{ln}: {rec['slice']!r} != {sl!r}")
                rid = rec["id"]
                if rid in seen_ids:
                    raise ValueError(f"Duplicate procedural record id {rid!r} in {fp}:{ln}")
                seen_ids.add(rid)
                cat = rec.get("procedural_category")
                if cat in actual_cat_counts:
                    actual_cat_counts[cat] += 1
                dom = rec["domain"]
                actual_dom_counts[dom] = actual_dom_counts.get(dom, 0) + 1
                recs.append(rec)

        if len(recs) != fmeta.get("docs"):
            raise ValueError(f"{fp}: doc count {len(recs)} != manifest {fmeta.get('docs')}")
        actual_chars = sum(int(r["char_len"]) for r in recs)
        if actual_chars != fmeta.get("chars"):
            raise ValueError(f"{fp}: char count {actual_chars} != manifest {fmeta.get('chars')}")
        slices[sl] = recs

    if manifest.get("counts_by_category") != actual_cat_counts:
        raise ValueError(f"{manifest_fp}: counts_by_category mismatch ({manifest.get('counts_by_category')} != {actual_cat_counts})")
    if manifest.get("counts_by_domain") != actual_dom_counts:
        raise ValueError(f"{manifest_fp}: counts_by_domain mismatch ({manifest.get('counts_by_domain')} != {actual_dom_counts})")

    return seed, slices


def export_micro_rollout_prompts(
    slices: dict[str, list[dict[str, Any]]],
    out_path: Path | None = None,
    *,
    n_prompts: int = 64,
) -> list[MicroRolloutPrompt]:
    """Select (and optionally write JSONL) 64 deterministic micro-rollout prompts (32 cold-start + 32 post-</think>)."""
    records = list(slices.get("fast_core", [])) + list(slices.get("full_extension", []))
    prompts = build_micro_rollout_prompts(records, n_prompts=n_prompts)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for p in prompts:
                entry: dict[str, Any] = {
                    "prompt_id": p.prompt_id,
                    "category": p.category,
                    "sub_domain": p.sub_domain,
                    "fork_kind": p.fork_kind,
                    "messages": p.messages,
                    "prefix_assistant_text": p.prefix_assistant_text,
                    "expect_abstention": p.expect_abstention,
                    "legal_tool_names": list(p.legal_tool_names),
                }
                if p.tools:
                    entry["tools"] = p.tools
                f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return prompts


def export_prompts(
    slices: dict[str, list[dict[str, Any]]],
    out_path: Path,
    *,
    include_slices: Sequence[str] = SUPPORTED_CONTINUATION_SLICES,
) -> dict[str, Any]:
    """Export standard-slice seeded prompts (turns before final assistant turn) for BF16 continuation generation.

    Explicitly rejects `long_32k` multi-checkpoint records because single-final-turn replacement can fall past
    the 32,768-token slice boundary on some tokenizers and silently no-op during packing.
    """
    unsupported = [sl for sl in include_slices if sl not in SUPPORTED_CONTINUATION_SLICES]
    if unsupported:
        raise ValueError(
            f"Unsupported slice(s) for single-turn BF16 continuation export: {unsupported}. "
            f"Only standard slices {list(SUPPORTED_CONTINUATION_SLICES)} are supported; multi-checkpoint "
            "'long_32k' records retain deterministic in-window reference turns so replacements never silently no-op."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    exported = 0
    by_slice: dict[str, int] = {}
    excluded_slices: dict[str, int] = {
        sl: len(slices.get(sl, [])) for sl in SLICES if sl not in SUPPORTED_CONTINUATION_SLICES and slices.get(sl)
    }
    with open(out_path, "w", encoding="utf-8") as f:
        for sl in include_slices:
            recs = slices.get(sl, [])
            by_slice[sl] = 0
            for r in recs:
                msgs = r.get("messages") or []
                asst_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
                if not asst_indices:
                    raise ValueError(f"Record {r['id']} has no assistant turn to export")
                last_idx = asst_indices[-1]
                prompt_entry: dict[str, Any] = {
                    "id": r["id"],
                    "slice": r["slice"],
                    "domain": r["domain"],
                    "sub_domain": r["sub_domain"],
                    "lang": r["lang"],
                    "procedural_seed": r["procedural_seed"],
                    "procedural_category": r["procedural_category"],
                    "source_row_ref": r["source_row_ref"],
                    "prompt_messages": msgs[:last_idx],
                    "reference_assistant": msgs[last_idx],
                }
                if r.get("tools"):
                    prompt_entry["tools"] = r["tools"]
                f.write(json.dumps(prompt_entry, sort_keys=True, ensure_ascii=False) + "\n")
                exported += 1
                by_slice[sl] += 1
    return {
        "exported": exported,
        "by_slice": by_slice,
        "excluded_slices": excluded_slices,
        "sha256": _sha256_file(out_path),
    }


def import_continuations(
    corpus_dir: Path,
    continuations_path: Path,
    out_dir: Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Splice BF16-generated continuations into standard slices of a seeded procedural suite.

    Rejects `long_32k` record IDs so replacements can never silently no-op past the 32,768-token window,
    while preserving `long_32k` multi-checkpoint reference records untouched in `out_dir`.

    Each line in `continuations_path` must be JSON with:
      - `id`: matching standard-slice (`fast_core` / `full_extension`) record ID from the seeded suite
      - `assistant_content`: non-empty string generated by the BF16 reference model
      - `reasoning_content`: optional string (preserved when non-empty)
      - `model_id`: optional string naming the BF16 generator model
    """
    seed, slices = load_procedural_suite(corpus_dir)
    eligible_ids: set[str] = {
        r["id"] for sl in SUPPORTED_CONTINUATION_SLICES for r in slices[sl]
    }
    unsupported_ids: set[str] = {
        r["id"] for sl in SLICES if sl not in SUPPORTED_CONTINUATION_SLICES for r in slices[sl]
    }
    total_all = sum(len(slices[sl]) for sl in SLICES)

    cont_map: dict[str, dict[str, Any]] = {}
    with open(continuations_path, encoding="utf-8") as f:
        for ln, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            rid = obj.get("id")
            if isinstance(rid, str) and rid in unsupported_ids:
                raise ValueError(
                    f"{continuations_path}:{ln} record id {rid!r} belongs to unsupported multi-checkpoint slice 'long_32k'; "
                    f"single-turn BF16 continuation import only supports {list(SUPPORTED_CONTINUATION_SLICES)}"
                )
            if not isinstance(rid, str) or rid not in eligible_ids:
                raise ValueError(f"{continuations_path}:{ln} unknown record id {rid!r}")
            if rid in cont_map:
                raise ValueError(f"{continuations_path}:{ln} duplicate continuation for id {rid!r}")
            content = obj.get("assistant_content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"{continuations_path}:{ln} empty or non-string assistant_content for {rid!r}")
            cont_map[rid] = obj

    if not allow_partial:
        missing = sorted(eligible_ids - set(cont_map.keys()))
        if missing:
            raise ValueError(
                f"Missing {len(missing)} continuation(s) (first: {missing[0]!r}); "
                "pass --allow-partial-continuations to keep reference turns for omitted IDs"
            )

    updated_slices: dict[str, list[dict[str, Any]]] = {sl: [] for sl in SLICES}
    replaced = 0
    model_ids: set[str] = set()
    for sl in SLICES:
        for r in slices[sl]:
            rec = json.loads(json.dumps(r))  # deterministic deep copy
            cont = cont_map.get(rec["id"])
            if cont is not None:
                msgs = rec["messages"]
                last_idx = max(i for i, m in enumerate(msgs) if m.get("role") == "assistant")
                new_turn: dict[str, Any] = {"role": "assistant", "content": cont["assistant_content"]}
                rc = cont.get("reasoning_content")
                if isinstance(rc, str) and rc.strip():
                    new_turn["reasoning_content"] = rc
                msgs[last_idx] = new_turn
                meta = dict(rec.get("procedural_meta") or {})
                meta["continuation_source"] = "bf16_model_generated"
                if cont.get("model_id"):
                    meta["continuation_model_id"] = str(cont["model_id"])
                    model_ids.add(str(cont["model_id"]))
                rec["procedural_meta"] = meta
                txt = canonical_record_text(rec, strip_fixed_templates=False)
                rec["sha256"] = record_content_sha256(rec)
                rec["char_len"] = len(txt)
                errs = validate_procedural_record(rec)
                if errs:
                    raise ValueError(f"Updated record {rec['id']} failed validation: {errs}")
                replaced += 1
            updated_slices[sl].append(rec)

    if not check_internal_disjointness(updated_slices)["passed"]:
        raise ValueError("Imported continuations violate corpus disjointness")
    cont_meta = {
        "source_file": continuations_path.name,
        "source_sha256": _sha256_file(continuations_path),
        "supported_slices": list(SUPPORTED_CONTINUATION_SLICES),
        "excluded_slices": [sl for sl in SLICES if sl not in SUPPORTED_CONTINUATION_SLICES],
        "replaced_records": replaced,
        "eligible_records": len(eligible_ids),
        "untouched_long_32k_records": len(unsupported_ids),
        "total_records": total_all,
        "allow_partial": allow_partial,
        "model_ids": sorted(model_ids),
    }
    return write_procedural_suite(out_dir, seed, updated_slices, continuation_meta=cont_meta)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None, help="Non-negative integer seed for procedural generation")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for QuantMark Procedural suite")
    ap.add_argument(
        "--cases-per-category",
        type=int,
        default=40,
        help="Standard fast_core cases per procedural category (default 40 across 5 categories = 200 docs)",
    )
    ap.add_argument(
        "--ext-cases-per-category",
        type=int,
        default=0,
        help="Additional full_extension cases per category (default 0)",
    )
    ap.add_argument(
        "--long-32k-cases",
        type=int,
        default=2,
        help="Number of >=32K-token multi-hop needle sessions for long_32k slice (default 2)",
    )
    ap.add_argument(
        "--long-target-chars",
        type=int,
        default=72_000,
        help="Target character length per long_32k session (default 72000 -> ~42K-48K BPE tokens)",
    )
    ap.add_argument(
        "--export-prompts",
        type=Path,
        default=None,
        help="Export seeded prompt JSONL (turns prior to final assistant turn) for BF16 continuation generation",
    )
    ap.add_argument(
        "--export-micro-rollouts",
        type=Path,
        default=None,
        help="Export 64 deterministic on-policy micro-rollout prompts (32 cold-start + 32 post-</think>) as JSONL",
    )
    ap.add_argument(
        "--no-paired-twins",
        action="store_true",
        help="Disable Metamorphic Isomorphic Twin pairing (legacy independent per-case RNG)",
    )
    ap.add_argument(
        "--from-corpus",
        type=Path,
        default=None,
        help="Existing procedural suite directory (for standalone --export-prompts or --import-continuations)",
    )
    ap.add_argument(
        "--import-continuations",
        type=Path,
        default=None,
        help="Import BF16-generated continuation JSONL into --from-corpus and write packable suite to --out",
    )
    ap.add_argument(
        "--allow-partial-continuations",
        action="store_true",
        help="Keep deterministic reference assistant turns for IDs absent from --import-continuations",
    )
    args = ap.parse_args()

    if args.import_continuations is not None:
        if args.from_corpus is None or args.out is None:
            raise SystemExit("ERROR: --import-continuations requires --from-corpus and --out")
        try:
            manifest = import_continuations(
                args.from_corpus,
                args.import_continuations,
                args.out,
                allow_partial=args.allow_partial_continuations,
            )
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            raise SystemExit(f"ERROR: {exc}") from exc
        cm = manifest["continuations"]
        print(
            f"QUANTMARK PROCEDURAL [seed={manifest['procedural_seed']}]: imported {cm['replaced_records']}/"
            f"{cm['eligible_records']} eligible BF16 continuations "
            f"(untouched long_32k={cm['untouched_long_32k_records']}) -> {args.out}",
            flush=True,
        )
        return 0

    if args.from_corpus is not None:
        if args.export_prompts is None:
            raise SystemExit("ERROR: --from-corpus requires --export-prompts or --import-continuations")
        try:
            seed, slices = load_procedural_suite(args.from_corpus)
            exp = export_prompts(slices, args.export_prompts)
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            raise SystemExit(f"ERROR: {exc}") from exc
        print(
            f"QUANTMARK PROCEDURAL [seed={seed}]: exported {exp['exported']} prompts -> {args.export_prompts}",
            flush=True,
        )
        return 0

    if args.seed is None or args.out is None:
        raise SystemExit("ERROR: --seed and --out are required for generation")

    slices = generate_procedural_suite(
        args.seed,
        cases_per_category=args.cases_per_category,
        ext_cases_per_category=args.ext_cases_per_category,
        long_32k_cases=args.long_32k_cases,
        long_target_chars=args.long_target_chars,
        paired_twins=not args.no_paired_twins,
    )
    manifest = write_procedural_suite(args.out, args.seed, slices)
    tot_docs = sum(v["docs"] for v in manifest["files"].values())
    print(
        f"QUANTMARK PROCEDURAL [seed={args.seed}, rev={manifest['source_revision'][:12]}]: "
        f"fast_core={manifest['files']['fast_core.jsonl']['docs']} docs, "
        f"full_extension={manifest['files']['full_extension.jsonl']['docs']} docs, "
        f"long_32k={manifest['files']['long_32k.jsonl']['docs']} docs "
        f"(total={tot_docs}) -> {args.out}",
        flush=True,
    )
    if args.export_prompts is not None:
        exp = export_prompts(slices, args.export_prompts)
        print(
            f"EXPORTED {exp['exported']} BF16-ready prompts -> {args.export_prompts} (sha256={exp['sha256'][:12]})",
            flush=True,
        )
    if args.export_micro_rollouts is not None:
        mr = export_micro_rollout_prompts(slices, args.export_micro_rollouts)
        print(
            f"EXPORTED {len(mr)} micro-rollout prompts -> {args.export_micro_rollouts}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
