#!/usr/bin/env python3
"""Deterministic builder for QuantMark (Kindling KL Eval Corpus v1: public + private held-out vault).

10 balanced domains (6 core including realmark_sessions + diverse reasoning, plus 4 out-of-mix canaries)
and 12 x 32K long-context documents (including 2 real 32K multi-turn RealMark sessions).
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import random
import re
import secrets
import sys
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.kl_eval.decontam import NgramFilter, check_internal_disjointness
from quant.kl_eval.pack_corpus import sha256_file
from quant.kl_eval.private_vault import compute_salted_merkle_commitment
from quant.kl_eval.refs import default_realmark_example_path, discover_reference_inventory
from quant.kl_eval.schema import (
    CANARY_DOMAINS,
    CODE_LANGUAGES,
    CORPUS_VERSION,
    DOMAINS,
    LONG_32K_DOMAINS,
    MULTILINGUAL_LANGS,
    PINNED_SOURCES,
    REALMARK_EXAMPLE_SHA256,
    REALMARK_TOOLS,
    SLICES,
    canonical_record_text,
    is_permissive_license,
    normalize_license,
    record_content_sha256,
    validate_record,
    vault_window_seed,
)
from quant.kl_eval.stream_io import (
    fetch_text_range,
    read_parquet_row_groups,
    stream_gzip_jsonl,
    stream_jsonl_range,
)

# Per-domain raw character targets per tier (public or private_vault).
# Sized with margin so fast_core fills 7x2048 rows/domain/tier (140x2048 = 286,720 tok total)
# and full_extension fills 14x2048 rows/domain/tier (280x2048 = 573,440 tok total) across all 10 domains.
# agentic & realmark_sessions are sized ~2.2x higher in raw chars because assistant-only score_mask
# scores ~35-40% of chat tokens, bringing scored tokens to ~80-100K+ each.
FAST_CHARS_PER_DOMAIN: dict[str, int] = {
    "agentic": 240_000,
    "realmark_sessions": 55_000,
    "code": 110_000,
    "reasoning": 110_000,
    "prose": 110_000,
    "multilingual": 100_000,
    "canary_literary": 115_000,
    "canary_scientific": 115_000,
    "canary_legal": 115_000,
    "canary_syslogs": 110_000,
}

FULL_EXT_CHARS_PER_DOMAIN: dict[str, int] = {
    k: int(v * 2.0) for k, v in FAST_CHARS_PER_DOMAIN.items()
}

# Token-balanced character weights for multilingual (CJK chars encode ~2x more tokens/char than Latin).
MULTILINGUAL_CHAR_WEIGHTS: dict[str, float] = {
    "zh": 0.65,
    "ja": 0.65,
    "ko": 0.65,
    "fr": 1.20,
    "de": 1.20,
    "es": 1.20,
    "pt": 1.20,
    "it": 1.20,
}
MULTILINGUAL_EXCLUDED_SUBSTRINGS: tuple[str, ...] = (
    "udn旅遊休閒",
    "udn旅游休闲",
)

LONG_32K_MIN_CHARS = 185_000
REALMARK_LONG_32K_MIN_CHARS = 115_000
LONG_32K_MAX_CHARS = 225_000
STANDARD_MAX_DOC_CHARS = 10_000
TOOL_OUTPUT_MAX_CHARS = 1_500
SYSLOG_MIN_GZIP_RATIO = 0.15
CALIB_TRAP_TARGET_CHARS = 180_000
DEFAULT_LONG_PER_DOMAIN_TIER = 2

_HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _gzip_ratio(text: str) -> float:
    """Return compressed/raw byte ratio (entropy floor against hyper-repetitive log traces)."""
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        return 0.0
    return float(len(zlib.compress(raw, level=6)) / len(raw))


def _middle_truncate_tool_output(content: str, max_chars: int = TOOL_OUTPUT_MAX_CHARS) -> str:
    """Middle-truncate oversized unscored tool outputs so episodes fit <= 2048 with submit_result intact."""
    s = content.strip()
    if len(s) <= max_chars:
        return s
    head_len = max(200, int(max_chars * 0.52))
    tail_len = max(200, max_chars - head_len - 48)
    dropped = max(0, len(s) - head_len - tail_len)
    return f"{s[:head_len].rstrip()}\n... [truncated {dropped} chars] ...\n{s[-tail_len:].lstrip()}"


def _parse_args_to_dict(raw_args: Any) -> dict[str, Any]:
    """Always return a dict for HF Jinja tool_calls[].function.arguments compatibility."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except Exception:
            return {"raw": s}
    if raw_args is None:
        return {}
    return {"value": raw_args}


def _normalize_tool_call_dict(tc: Any, fallback_id: str) -> dict[str, Any] | None:
    """Normalize a tool call object into native OpenAI/HF format with dict `arguments`."""
    if isinstance(tc, str):
        try:
            tc = json.loads(tc)
        except Exception:
            return None
    if not isinstance(tc, dict):
        return None
    fn = tc.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        name = str(fn["name"]).strip()
        args = _parse_args_to_dict(fn.get("arguments"))
        tc_id = str(tc.get("id") or fallback_id)
    elif tc.get("name"):
        name = str(tc["name"]).strip()
        args = _parse_args_to_dict(tc.get("arguments", tc.get("parameters")))
        tc_id = str(tc.get("id") or fallback_id)
    else:
        return None
    if not name:
        return None
    return {
        "id": tc_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": args,
        },
    }


def _extract_hermes_tool_calls(text: str, id_prefix: str = "call") -> tuple[str, list[dict[str, Any]]]:
    """Extract `<tool_call>{...}</tool_call>` blocks into native OpenAI tool_calls with dict arguments."""
    calls: list[dict[str, Any]] = []
    if "<tool_call>" not in text:
        return text, calls

    def _repl(m: re.Match[str]) -> str:
        norm = _normalize_tool_call_dict(m.group(1), f"{id_prefix}_{len(calls) + 1}")
        if norm is not None:
            calls.append(norm)
            return ""
        return m.group(0)

    cleaned = _HERMES_TOOL_CALL_RE.sub(_repl, text).strip()
    return cleaned, calls


def _parse_apigen_answers(ans: str) -> list[dict[str, Any]] | None:
    """Parse APIGen JSON answer list into native OpenAI tool_calls with dict arguments."""
    s = ans.strip()
    if not s or s[0] not in "[{":
        return None
    try:
        parsed = json.loads(s)
    except Exception:
        return None
    items = parsed if isinstance(parsed, list) else [parsed]
    calls: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        norm = _normalize_tool_call_dict(item, f"apigen_{i + 1}")
        if norm is None:
            return None
        calls.append(norm)
    return calls or None


def trim_clean_boundary(text: str, max_chars: int, min_chars: int = 200) -> str:
    text = text.replace("\x00", "").strip()
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    for sep in ("\n\n", "\n", ". ", "。", "!\n", "?\n", " "):
        idx = window.rfind(sep)
        if idx >= min_chars:
            end = idx + (len(sep) if sep in (". ", "。", "!\n", "?\n") else 0)
            return window[:end].rstrip()
    return window.rstrip()


def make_record(
    *,
    rec_id: str,
    tier: str,
    slice_name: str,
    domain: str,
    sub_domain: str,
    lang: str,
    fmt: str,
    source_key: str,
    source_license: str,
    source_row_ref: str,
    text: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    src = PINNED_SOURCES[source_key]
    rec: dict[str, Any] = {
        "id": rec_id,
        "corpus_version": CORPUS_VERSION,
        "tier": tier,
        "slice": slice_name,
        "domain": domain,
        "sub_domain": sub_domain,
        "lang": lang,
        "is_canary": domain in CANARY_DOMAINS,
        "format": fmt,
        "source_dataset": src.dataset,
        "source_revision": src.revision,
        "source_license": source_license,
        "source_row_ref": source_row_ref,
    }
    if fmt == "text":
        rec["text"] = text or ""
    else:
        rec["messages"] = messages or []
        if tools:
            rec["tools"] = tools
    rec["sha256"] = record_content_sha256(rec)
    rec["char_len"] = len(canonical_record_text(rec))
    errs = validate_record(rec)
    if errs:
        raise ValueError(f"Invalid record {rec_id}: {errs}")
    return rec


def _normalize_tools(raw_tools: Any) -> list[dict[str, Any]] | None:
    if not raw_tools:
        return None
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_tools, list):
        return None
    out: list[dict[str, Any]] = []
    for item in raw_tools:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError:
                continue
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            out.append(item)
        elif "name" in item:
            params = item.get("parameters")
            if isinstance(params, dict) and "type" not in params:
                params = {"type": "object", "properties": params}
            elif not isinstance(params, dict):
                params = {"type": "object", "properties": {}}
            out.append({
                "type": "function",
                "function": {
                    "name": str(item["name"]),
                    "description": str(item.get("description", "")),
                    "parameters": params,
                },
            })
    return out or None


def _parse_hermes_tool_row(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None] | None:
    convs = row.get("conversations")
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    role_map = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "tool": "tool"}
    msgs: list[dict[str, Any]] = []
    call_seq = 0
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        role = role_map.get(str(turn.get("from", turn.get("role", ""))).lower())
        val = turn.get("value", turn.get("content"))
        raw_tcs = turn.get("tool_calls")
        if not role:
            continue
        val_str = val.strip() if isinstance(val, str) else ""
        if not val_str and not raw_tcs:
            continue
        # Drop boilerplate Nous Hermes function-calling system prompt (duplicates calib_sources
        # hermes-function-calling-v1 system preamble; structured tools are already preserved in row["tools"]).
        if role == "system" and "you are a function calling ai model" in val_str.lower():
            continue
        if role == "assistant":
            msg: dict[str, Any] = {"role": "assistant"}
            rest = val_str
            if "<think>" in rest and "</think>" in rest:
                think, after = rest.split("</think>", 1)
                think = think.split("<think>", 1)[-1].strip()
                after = after.strip()
                if think:
                    msg["reasoning_content"] = think
                rest = after
            norm_calls: list[dict[str, Any]] = []
            if isinstance(raw_tcs, list):
                for tc in raw_tcs:
                    call_seq += 1
                    ntc = _normalize_tool_call_dict(tc, f"hermes_{call_seq}")
                    if ntc is not None:
                        norm_calls.append(ntc)
            cleaned_rest, inline_calls = _extract_hermes_tool_calls(rest, id_prefix=f"hermes_{call_seq}")
            if inline_calls:
                call_seq += len(inline_calls)
                norm_calls.extend(inline_calls)
                rest = cleaned_rest
            if norm_calls:
                msg["tool_calls"] = norm_calls
                msg["content"] = rest
            elif rest:
                msg["content"] = rest
            elif msg.get("reasoning_content"):
                msg["content"] = val_str
            else:
                continue
            msgs.append(msg)
        elif role == "tool":
            # Strip <tool_response> wrappers if present and middle-truncate oversized outputs
            tr = val_str
            if tr.startswith("<tool_response>") and tr.endswith("</tool_response>"):
                tr = tr[len("<tool_response>") : -len("</tool_response>")].strip()
            if not tr:
                continue
            tmsg: dict[str, Any] = {"role": "tool", "content": _middle_truncate_tool_output(tr)}
            if turn.get("tool_call_id"):
                tmsg["tool_call_id"] = str(turn["tool_call_id"])
            msgs.append(tmsg)
        else:
            if val_str:
                msgs.append({"role": role, "content": val_str})
    if not any(m["role"] == "user" for m in msgs) or not any(m["role"] == "assistant" for m in msgs):
        return None
    first_user = next(i for i, m in enumerate(msgs) if m["role"] == "user")
    first_asst = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    if first_asst < first_user:
        return None
    return msgs, _normalize_tools(row.get("tools"))


def _fetch_agentic(tier: str, rng: random.Random, target_chars: int, filt: NgramFilter) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    src_h = PINNED_SOURCES["hermes_reasoning_tool_use"]
    rgs_h = [0, 1, 2] if tier == "public" else [3, 4, 5]
    rows_h, _ = read_parquet_row_groups(
        src_h.dataset, src_h.revision, "data/train-00000-of-00001.parquet", rgs_h,
        columns=["conversations", "tools", "scenario_category"],
        include_row_loc=True,
    )
    rng.shuffle(rows_h)
    for r in rows_h:
        parsed = _parse_hermes_tool_row(r)
        if not parsed:
            continue
        msgs, tools = parsed
        raw_len = sum(
            len(str(m.get("content", "")))
            + len(str(m.get("reasoning_content", "")))
            + len(json.dumps(m["tool_calls"], ensure_ascii=False) if m.get("tool_calls") else "")
            for m in msgs
        )
        if not (350 <= raw_len <= 6800):
            continue
        candidates.append({
            "sub_domain": f"tool_reasoning_{r.get('scenario_category') or 'multi'}",
            "source_key": "hermes_reasoning_tool_use",
            "license": "Apache-2.0",
            "ref": f"rg{r['_rg_idx']}:row{r['_rg_row']}",
            "messages": msgs,
            "tools": tools,
        })
        if len(candidates) >= 950:
            break

    src_a = PINNED_SOURCES["apigen_fc"]
    rgs_a = [2, 3, 4, 5, 6, 7, 8] if tier == "public" else [30 + (b := rng.randint(0, 55)), 31 + b, 32 + b, 33 + b, 34 + b, 35 + b, 36 + b]
    rows_a, _ = read_parquet_row_groups(
        src_a.dataset, src_a.revision, "data/train-00000-of-00001.parquet", rgs_a,
        columns=["query", "tools", "answers", "id"],
        include_row_loc=True,
    )
    rng.shuffle(rows_a)
    added_a = 0
    for r in rows_a:
        q = (r.get("query") or "").strip()
        ans = (r.get("answers") or "").strip()
        tools = _normalize_tools(r.get("tools"))
        if not q or not ans or not tools:
            continue
        rid_val = r.get("id")
        ref_str = f"rg{r['_rg_idx']}:row{r['_rg_row']}" + (f":id{rid_val}" if rid_val is not None else "")
        parsed_tcs = _parse_apigen_answers(ans)
        asst_msg: dict[str, Any] = (
            {"role": "assistant", "content": "", "tool_calls": parsed_tcs}
            if parsed_tcs
            else {"role": "assistant", "content": ans}
        )
        candidates.append({
            "sub_domain": "apigen_structured_fc",
            "source_key": "apigen_fc",
            "license": "CC-BY-4.0",
            "ref": ref_str,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant with access to structured function tools."},
                {"role": "user", "content": q},
                asst_msg,
            ],
            "tools": tools,
        })
        added_a += 1
        if added_a >= 750:
            break

    src_w = PINNED_SOURCES["when2call"]
    off_w = 0 if tier == "public" else 14_000_000 + (rng.randint(0, 10) * 500_000)
    added_w = 0
    for idx, r in stream_jsonl_range(src_w.dataset, src_w.revision, "train/when2call_train_sft.jsonl",
                                     byte_offset=off_w, max_bytes=12_000_000, max_rows=1200):
        raw_msgs = r.get("messages")
        if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
            continue
        msgs = []
        tc_seq = 0
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            c_str = content.strip() if isinstance(content, str) else ""
            raw_tcs = m.get("tool_calls")
            if role == "assistant" and raw_tcs:
                norm_tcs = []
                for tc in (raw_tcs if isinstance(raw_tcs, list) else [raw_tcs]):
                    tc_seq += 1
                    ntc = _normalize_tool_call_dict(tc, f"w2c_{tc_seq}")
                    if ntc is not None:
                        norm_tcs.append(ntc)
                if norm_tcs:
                    msgs.append({"role": "assistant", "content": c_str, "tool_calls": norm_tcs})
                elif c_str:
                    msgs.append({"role": "assistant", "content": c_str})
            elif role == "tool" and c_str:
                tmsg: dict[str, Any] = {"role": "tool", "content": _middle_truncate_tool_output(c_str)}
                if m.get("tool_call_id"):
                    tmsg["tool_call_id"] = str(m["tool_call_id"])
                msgs.append(tmsg)
            elif role in ("system", "user", "assistant") and c_str:
                msgs.append({"role": role, "content": c_str})
        if not any(m["role"] == "user" for m in msgs) or not any(m["role"] == "assistant" for m in msgs):
            continue
        candidates.append({
            "sub_domain": "when2call_abstention_or_call",
            "source_key": "when2call",
            "license": "CC-BY-4.0",
            "ref": f"off{off_w}:row{idx}",
            "messages": msgs,
            "tools": _normalize_tools(r.get("tools")),
        })
        added_w += 1
        if added_w >= 650:
            break

    rng.shuffle(candidates)
    accepted: list[dict[str, Any]] = []
    acc_chars = 0
    for c in candidates:
        probe = {"messages": c["messages"], **({"tools": c["tools"]} if c["tools"] else {})}
        # Only exact allowlisted fixed templates are stripped; agentic tool schemas are preserved and deduped.
        body_txt = canonical_record_text(probe, strip_fixed_templates=True)
        full_txt = canonical_record_text(probe, strip_fixed_templates=False)
        ok, _ = filt.check_and_register(body_txt, full_text=full_txt, record_probe=probe, max_seq=2048)
        if not ok:
            continue
        c["char_len"] = len(full_txt)
        accepted.append(c)
        acc_chars += c["char_len"]
        if acc_chars >= target_chars:
            break
    return accepted


def _clean_realmark_msg(m: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a RealMark telemetry message into clean OpenAI chat format for cross-tokenizer rendering."""
    role = m.get("role")
    if role not in ("system", "user", "assistant", "tool"):
        return None
    out: dict[str, Any] = {"role": role}
    if role == "assistant":
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and rc.strip():
            out["reasoning_content"] = rc.strip()
        if m.get("tool_calls"):
            # Render RealMark's 3 fixed workspace tool_calls in compact Pythonic syntax so verbose
            # DSML/XML chat-template wrappers around identical tool names do not create false-positive
            # 16-token overlap across disjoint episodes/tiers (native dict tool_calls remain active
            # across all diverse-schema `agentic` records).
            call_lines: list[str] = []
            raw_tcs = m["tool_calls"]
            for tc in (raw_tcs if isinstance(raw_tcs, list) else [raw_tcs]):
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    name = str(fn["name"])
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        parsed = None
                    if isinstance(parsed, dict):
                        if len(parsed) == 1:
                            val = next(iter(parsed.values()))
                            call_lines.append(f"{name}({json.dumps(val, ensure_ascii=False)})")
                        else:
                            kv = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in parsed.items())
                            call_lines.append(f"{name}({kv})")
                    else:
                        call_lines.append(f"{name}({raw_args})")
                else:
                    call_lines.append(json.dumps(tc, ensure_ascii=False))
            tc_body = "\n".join(call_lines)
            content = (m.get("content") or "").strip()
            out["content"] = f"{content}\n{tc_body}".strip()
        else:
            content = (m.get("content") or "").strip()
            if not content:
                return None
            out["content"] = content
    elif role == "tool":
        content = (m.get("content") or "").strip()
        if not content:
            return None
        # Drop the fixed mock-harness post-submission ack ("Task closed. It is not graded here...")
        if "it is not graded here and cannot be resubmitted" in content.lower():
            return None
        out["role"] = "tool"
        out["content"] = _middle_truncate_tool_output(content, TOOL_OUTPUT_MAX_CHARS)
        if m.get("tool_call_id"):
            out["tool_call_id"] = str(m["tool_call_id"])
    else:
        content = (m.get("content") or "").strip()
        if not content:
            return None
        out["content"] = content
    return out


def _resolve_realmark_path(realmark_json: Path | None) -> Path:
    """Locate RealMark telemetry JSON locally, with optional QUANTMARK_REALMARK_URL HTTPS fallback."""
    rm_path = realmark_json or default_realmark_example_path()
    if rm_path.exists():
        return rm_path
    url = os.environ.get("QUANTMARK_REALMARK_URL", "").strip()
    if url:
        cache_root = Path(os.environ.get("QUANTMARK_CACHE_DIR", str(Path.home() / ".cache" / "quantmark")))
        cache_root.mkdir(parents=True, exist_ok=True)
        dst = cache_root / "realmark_example.json"
        if not dst.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "quantmark-corpus-builder/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                dst.write_bytes(resp.read())
        return dst
    raise FileNotFoundError(
        f"RealMark telemetry file not found: {rm_path} "
        "(pass --realmark-json <path> or set QUANTMARK_REALMARK_URL)"
    )


def _fetch_realmark_sessions(
    tier: str,
    rng: random.Random,
    target_chars: int,
    filt: NgramFilter,
    realmark_json: Path | None = None,
    long_count: int = DEFAULT_LONG_PER_DOMAIN_TIER,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract real multi-turn RealMark (RIPAL) workspace sessions (standard episodes + `long_count` x 32K+ sessions).

    Uses ALL 7 strictly disjoint lanes:
      - public        : c=1 lane 0, c=2 lane 0, c=2 lane 1, c=4 lane 0
      - private_vault : c=4 lane 1, c=4 lane 2, c=4 lane 3
    """
    rm_path = _resolve_realmark_path(realmark_json)
    actual_sha = sha256_file(rm_path)
    if actual_sha != REALMARK_EXAMPLE_SHA256:
        raise ValueError(
            f"RealMark telemetry file SHA-256 mismatch for {rm_path}: "
            f"got {actual_sha}, expected pinned {REALMARK_EXAMPLE_SHA256}"
        )
    data = json.loads(rm_path.read_text(encoding="utf-8"))
    lane_specs = (
        [("c=1", 0), ("c=2", 1)]
        if tier == "public"
        else [("c=4", 2), ("c=4", 3)]
    )

    all_episodes: list[tuple[str, list[dict[str, Any]]]] = []
    sys_msg: dict[str, Any] | None = None

    runs_map = data.get("runs") or {}
    for ckey, lidx in lane_specs:
        lanes = (runs_map.get(ckey) or {}).get("lanes") or []
        if lidx >= len(lanes):
            continue
        lane = lanes[lidx]
        tel = lane["telemetry"]
        raw_msgs: list[dict[str, Any]] = []
        for phase in ("warmup", "run"):
            for e in tel.get(phase, []):
                t = e.get("type")
                if t == "session_start":
                    if not raw_msgs:
                        raw_msgs.extend(e.get("messages") or [])
                        raw_msgs.extend(e.get("history") or [])
                    else:
                        raw_msgs.extend(e.get("messages") or [])
                elif t == "messages":
                    raw_msgs.extend(e.get("messages") or [])
        if sys_msg is None:
            for m in raw_msgs:
                if m.get("role") == "system" and m.get("content"):
                    sys_msg = {"role": "system", "content": str(m["content"]).strip()}
                    break

        # Partition lane into clean multi-turn task episodes starting at each search_records call.
        starts = [
            i for i, m in enumerate(raw_msgs)
            if m.get("role") == "assistant"
            and m.get("tool_calls")
            and m["tool_calls"][0].get("function", {}).get("name") == "search_records"
        ]
        for ep_i, (a, b) in enumerate(zip(starts, starts[1:] + [len(raw_msgs)])):
            try:
                raw_args = raw_msgs[a]["tool_calls"][0]["function"]["arguments"]
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                task_id = args.get("id", f"task-{ep_i}") if isinstance(args, dict) else f"task-{ep_i}"
            except Exception:
                task_id = f"task-{ep_i}"
            ep_msgs: list[dict[str, Any]] = [{"role": "user", "content": f"Complete workspace task for {task_id}."}]
            for m in raw_msgs[a:b]:
                cm = _clean_realmark_msg(m)
                if cm is not None:
                    ep_msgs.append(cm)
            # Ensure episode ends cleanly on an assistant turn (submit_result).
            while ep_msgs and ep_msgs[-1]["role"] != "assistant":
                ep_msgs.pop()
            if len(ep_msgs) >= 4 and any(m["role"] == "assistant" for m in ep_msgs):
                all_episodes.append((f"{ckey}:L{lidx + 1}:ep{ep_i}:{task_id}", ep_msgs))

    # Reserve contiguous blocks of episodes to form `long_count` genuine >= 32K-token continuous
    # multi-turn RealMark sessions (chronological history -> exercises 8K-32K+ sparse attention!).
    long_docs: list[dict[str, Any]] = []
    ep_cursor = 0
    for _ in range(max(1, int(long_count))):
        long_msgs: list[dict[str, Any]] = [sys_msg] if sys_msg else []
        long_refs: list[str] = []
        long_chars = 0
        while ep_cursor < len(all_episodes):
            ref, ep_msgs = all_episodes[ep_cursor]
            ep_cursor += 1
            ep_probe = {"messages": ([sys_msg] if sys_msg else []) + ep_msgs, "tools": REALMARK_TOOLS}
            ep_txt = canonical_record_text(ep_probe, strip_fixed_templates=True)
            ep_full = canonical_record_text(ep_probe, strip_fixed_templates=False)
            ok, _ = filt.check_and_register(ep_txt, full_text=ep_full, record_probe=ep_probe, max_seq=4096)
            if not ok:
                continue
            long_msgs.extend(ep_msgs)
            long_refs.append(ref)
            long_chars += len(ep_txt)
            if long_chars >= REALMARK_LONG_32K_MIN_CHARS + 3_000:
                break
        if long_chars >= REALMARK_LONG_32K_MIN_CHARS and long_refs:
            long_probe = {"messages": long_msgs, "tools": REALMARK_TOOLS}
            long_full_txt = canonical_record_text(long_probe, strip_fixed_templates=False)
            ok_ext, ext_reason = filt.check_external_only(long_full_txt, record_probe=long_probe, max_seq=32768)
            if not ok_ext:
                raise RuntimeError(f"RealMark 32K session failed external decontam check: {ext_reason}")
            long_docs.append({
                "fmt": "chat",
                "sub_domain": "realmark_32k_multiturn_session",
                "lang": "en",
                "source_key": "realmark_ripal",
                "license": "kindling-first-party",
                "ref": f"{rm_path.name}:{long_refs[0]}..{long_refs[-1]}({len(long_refs)}eps)",
                "messages": long_msgs,
                "tools": REALMARK_TOOLS,
                "char_len": len(long_full_txt),
            })

    # Remaining episodes become strictly disjoint standard multi-turn RealMark records.
    rem_episodes = all_episodes[ep_cursor:]
    rng.shuffle(rem_episodes)
    standard: list[dict[str, Any]] = []
    acc_chars = 0
    for ref, ep_msgs in rem_episodes:
        full_ep = ([sys_msg] if sys_msg else []) + ep_msgs
        ep_probe = {"messages": full_ep, "tools": REALMARK_TOOLS}
        ep_txt = canonical_record_text(ep_probe, strip_fixed_templates=True)
        ep_full = canonical_record_text(ep_probe, strip_fixed_templates=False)
        ok, _ = filt.check_and_register(ep_txt, full_text=ep_full, record_probe=ep_probe, max_seq=2048)
        if not ok:
            continue
        char_len = len(ep_full)
        standard.append({
            "fmt": "chat",
            "sub_domain": "realmark_workspace_episode",
            "lang": "en",
            "source_key": "realmark_ripal",
            "license": "kindling-first-party",
            "ref": f"{rm_path.name}:{ref}",
            "messages": full_ep,
            "tools": REALMARK_TOOLS,
            "char_len": char_len,
        })
        acc_chars += char_len
        if acc_chars >= target_chars:
            break

    return standard, long_docs


def _fetch_code(tier: str, rng: random.Random, target_chars: int, filt: NgramFilter) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    per_lang_files = max(22, target_chars // (len(CODE_LANGUAGES) * 2 * 2500))

    src_s = PINNED_SOURCES["the_stack_smol_xl"]
    for lang in CODE_LANGUAGES:
        off = 0 if tier == "public" else 35_000_000 + (rng.randint(0, 30) * 1_000_000)
        got = 0
        for idx, r in stream_jsonl_range(
            src_s.dataset, src_s.revision, f"data/{lang}/data.json",
            byte_offset=off, max_bytes=4_000_000, max_rows=600,
        ):
            lics = r.get("max_stars_repo_licenses") or []
            permissive = [l for l in lics if is_permissive_license(l)]
            if not permissive:
                continue
            content = r.get("content") or ""
            if not (450 <= len(content) <= 18_000):
                continue
            path = r.get("max_stars_repo_path") or f"file.{r.get('ext', lang)}"
            repo = r.get("max_stars_repo_name") or "unknown"
            rendered = f"// repo: {repo} | path: {path} | lang: {lang}\n{trim_clean_boundary(content, STANDARD_MAX_DOC_CHARS, 400)}"
            hexsha = r.get("hexsha")
            candidates.append({
                "sub_domain": f"whole_file_{lang}",
                "lang": lang,
                "source_key": "the_stack_smol_xl",
                "license": normalize_license(permissive[0]),
                "ref": f"{lang}:{hexsha if hexsha else f'off{off}_r{idx}'}",
                "text": rendered,
            })
            got += 1
            if got >= per_lang_files:
                break

    src_d = PINNED_SOURCES["code_edit_search"]
    for lang in ("rust", "python", "typescript", "c++", "go"):
        rows_rg0, n_rg = read_parquet_row_groups(
            src_d.dataset, src_d.revision, f"{lang}/train-00000-of-00001.parquet", [0],
            columns=["before", "after", "diff", "instruction", "license", "repos", "commit"],
        )
        if tier == "public":
            rows = rows_rg0 if n_rg >= 2 else rows_rg0[: len(rows_rg0) // 2]
        else:
            if n_rg >= 2:
                rows, _ = read_parquet_row_groups(
                    src_d.dataset, src_d.revision, f"{lang}/train-00000-of-00001.parquet", [1],
                    columns=["before", "after", "diff", "instruction", "license", "repos", "commit"],
                )
            else:
                rows = rows_rg0[len(rows_rg0) // 2 :]
        rng.shuffle(rows)
        got = 0
        for r in rows:
            lic = r.get("license") or ""
            if not is_permissive_license(lic):
                continue
            diff = (r.get("diff") or "").strip()
            if len(diff) < 120:
                before = (r.get("before") or "").splitlines(keepends=True)
                after = (r.get("after") or "").splitlines(keepends=True)
                diff = "".join(difflib.unified_diff(before, after, fromfile=f"a/src.{lang}", tofile=f"b/src.{lang}"))
            if len(diff) < 250:
                continue
            instr = (r.get("instruction") or "").strip()
            commit = (r.get("commit") or "")[:12] or f"row{got}"
            before_snippet = trim_clean_boundary((r.get("before") or "").strip(), 1500, 100)
            user_prompt = f"Generate a unified git diff for commit {commit} ({lang}).\nTask: {instr}"
            if before_snippet:
                user_prompt += f"\n\nBefore:\n```{lang}\n{before_snippet}\n```"
            asst_diff = trim_clean_boundary(diff, STANDARD_MAX_DOC_CHARS, 250)
            candidates.append({
                "fmt": "chat",
                "sub_domain": f"unified_diff_{lang}",
                "lang": lang,
                "source_key": "code_edit_search",
                "license": normalize_license(lic),
                "ref": f"{lang}:{commit}",
                "messages": [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_diff},
                ],
            })
            got += 1
            if got >= per_lang_files:
                break

    src_sql = PINNED_SOURCES["synthetic_text_to_sql"]
    rows_sql, _ = read_parquet_row_groups(
        src_sql.dataset, src_sql.revision, "synthetic_text_to_sql_test.snappy.parquet", [0],
        columns=["id", "sql_prompt", "sql_context", "sql", "sql_explanation"],
    )
    half = len(rows_sql) // 2
    sub_sql = rows_sql[:half] if tier == "public" else rows_sql[half:]
    rng.shuffle(sub_sql)
    for sql_i, r in enumerate(sub_sql[:60]):
        user_sql = f"-- SQL Schema\n{r['sql_context']}\n\n-- Question: {r['sql_prompt']}"
        asst_sql = f"{r['sql']}\n\n-- Explanation: {r['sql_explanation']}"
        rid_sql = r.get("id")
        candidates.append({
            "fmt": "chat",
            "sub_domain": "sql_schema_query",
            "lang": "sql",
            "source_key": "synthetic_text_to_sql",
            "license": "Apache-2.0",
            "ref": f"test:{rid_sql if rid_sql is not None else f'row{sql_i}'}",
            "messages": [
                {"role": "user", "content": user_sql},
                {"role": "assistant", "content": asst_sql},
            ],
        })

    rng.shuffle(candidates)
    accepted: list[dict[str, Any]] = []
    acc_chars = 0
    for c in candidates:
        is_chat = c.get("fmt") == "chat"
        if is_chat:
            probe = {"messages": c["messages"]}
            body_txt = canonical_record_text(probe, strip_fixed_templates=True)
            full_txt = canonical_record_text(probe, strip_fixed_templates=False)
            ok, _ = filt.check_and_register(body_txt, full_text=full_txt, record_probe=probe, max_seq=2048)
            clen = len(full_txt)
        else:
            ok, _ = filt.check_and_register(c["text"])
            clen = len(c["text"])
        if not ok:
            continue
        c["char_len"] = clen
        accepted.append(c)
        acc_chars += clen
        if acc_chars >= target_chars:
            break
    return accepted


def _fetch_reasoning(tier: str, rng: random.Random, target_chars: int, filt: NgramFilter) -> list[dict[str, Any]]:
    """Diverse reasoning chains: competition math CoT + math derivations + STEM/logic <think> + code debugging."""
    candidates: list[dict[str, Any]] = []

    # 1) Competition math CoT (AI-MO/NuminaMath-CoT, Apache-2.0)
    src_n = PINNED_SOURCES["numinamath_cot"]
    rgs_n = [60, 61] if tier == "public" else [110 + (b := rng.randint(0, 45)), 112 + b]
    rows_n, _ = read_parquet_row_groups(
        src_n.dataset, src_n.revision, "data/train-00000-of-00005.parquet", rgs_n,
        columns=["source", "problem", "solution"],
    )
    rng.shuffle(rows_n)
    got_n = 0
    for idx, r in enumerate(rows_n):
        prob = (r.get("problem") or "").strip()
        sol = (r.get("solution") or "").strip()
        if not (80 <= len(prob) <= 2500 and 300 <= len(sol) <= 5500):
            continue
        candidates.append({
            "fmt": "chat",
            "sub_domain": f"math_cot_{r.get('source') or 'olympiad'}",
            "source_key": "numinamath_cot",
            "license": "Apache-2.0",
            "ref": f"rg{rgs_n[0]}:{idx}",
            "messages": [{"role": "user", "content": prob}, {"role": "assistant", "content": sol}],
        })
        got_n += 1
        if got_n >= 90:
            break

    # 2) STEM & logic <think> reasoning chains (nvidia/OpenScience, CC-BY-4.0)
    src_o = PINNED_SOURCES["openscience_reasoning"]
    off_o = 0 if tier == "public" else 30_000_000 + (rng.randint(0, 20) * 2_000_000)
    got_o = 0
    for idx, r in stream_jsonl_range(
        src_o.dataset, src_o.revision, "OS-Q3-235B-4.jsonl",
        byte_offset=off_o, max_bytes=6_000_000, max_rows=250,
    ):
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if not (100 <= len(inp) <= 2500 and 400 <= len(out) <= 6500):
            continue
        if "<think>" in out and "</think>" in out:
            think, ans = out.split("</think>", 1)
            think = think.split("<think>", 1)[-1].strip()
            ans = ans.strip()
            asst: dict[str, Any] = {"role": "assistant", "reasoning_content": think, "content": ans} if ans else {"role": "assistant", "content": out}
        else:
            asst = {"role": "assistant", "content": out}
        candidates.append({
            "fmt": "chat",
            "sub_domain": "stem_logic_think_chain",
            "source_key": "openscience_reasoning",
            "license": "CC-BY-4.0",
            "ref": f"off{off_o}:{idx}",
            "messages": [{"role": "user", "content": inp}, asst],
        })
        got_o += 1
        if got_o >= 90:
            break

    # 3) Code debugging & refactoring reasoning chats (cassanof/CodeEditSearch, MIT)
    src_d = PINNED_SOURCES["code_edit_search"]
    for lang in ("python", "rust", "go"):
        rows_rg, n_rg = read_parquet_row_groups(
            src_d.dataset, src_d.revision, f"{lang}/train-00000-of-00001.parquet", [0],
            columns=["before", "after", "diff", "instruction", "license", "commit"],
        )
        # Use tail slices not touched by _fetch_code
        sub = rows_rg[-180:-90] if tier == "public" else rows_rg[-90:]
        rng.shuffle(sub)
        got_c = 0
        for r in sub:
            lic = r.get("license") or ""
            if not is_permissive_license(lic):
                continue
            before = (r.get("before") or "").strip()
            after = (r.get("after") or "").strip()
            instr = (r.get("instruction") or "").strip()
            if not (200 <= len(before) <= 2800 and 200 <= len(after) <= 2800 and len(instr) >= 25):
                continue
            commit_dbg = (r.get("commit") or "")[:12] or f"row{got_c}"
            candidates.append({
                "fmt": "chat",
                "sub_domain": f"code_debug_reasoning_{lang}",
                "source_key": "code_edit_search",
                "license": normalize_license(lic),
                "ref": f"debug:{lang}:{commit_dbg}",
                "messages": [
                    {"role": "user", "content": f"Refactor this {lang} code to satisfy: {instr}\n\n```{lang}\n{before}\n```"},
                    {"role": "assistant", "content": f"```{lang}\n{after}\n```"},
                ],
            })
            got_c += 1
            if got_c >= 25:
                break

    # 4) Worked mathematical proofs & derivations (HuggingFaceTB/finemath 4+, ODC-By-1.0)
    src_f = PINNED_SOURCES["finemath_4plus"]
    rgs_f = [10, 11] if tier == "public" else [40 + (bf := rng.randint(0, 50)), 42 + bf]
    rows_f, _ = read_parquet_row_groups(
        src_f.dataset, src_f.revision, "finemath-4plus/train-00000-of-00064.parquet", rgs_f,
        columns=["text"],
    )
    rng.shuffle(rows_f)
    got_f = 0
    for idx, r in enumerate(rows_f):
        txt = (r.get("text") or "").strip()
        if len(txt) < 600:
            continue
        candidates.append({
            "fmt": "text",
            "sub_domain": "finemath_derivation",
            "source_key": "finemath_4plus",
            "license": "ODC-By-1.0",
            "ref": f"rg{rgs_f[0]}:{idx}",
            "text": trim_clean_boundary(txt, STANDARD_MAX_DOC_CHARS, 500),
        })
        got_f += 1
        if got_f >= 70:
            break

    rng.shuffle(candidates)
    accepted: list[dict[str, Any]] = []
    acc_chars = 0
    for c in candidates:
        probe = {"messages": c["messages"]} if c["fmt"] == "chat" else {"text": c["text"]}
        body_txt = canonical_record_text(probe, strip_fixed_templates=True)
        full_txt = canonical_record_text(probe, strip_fixed_templates=False)
        ok, _ = filt.check_and_register(
            body_txt,
            full_text=full_txt,
            record_probe=(probe if c["fmt"] == "chat" else None),
            max_seq=2048,
        )
        if not ok:
            continue
        c["char_len"] = len(full_txt)
        accepted.append(c)
        acc_chars += c["char_len"]
        if acc_chars >= target_chars:
            break
    return accepted


def _fetch_prose(tier: str, rng: random.Random, target_chars: int, filt: NgramFilter) -> list[dict[str, Any]]:
    src = PINNED_SOURCES["fineweb_edu_2024"]
    if tier == "public":
        fname = "data/CC-MAIN-2024-10/000_00000.parquet"
        rgs = [5, 12, 19]
    else:
        fname = "data/CC-MAIN-2024-10/000_00001.parquet"
        base = 25 + rng.randint(0, 60)
        rgs = [base, base + 7, base + 14]
    rows, _ = read_parquet_row_groups(src.dataset, src.revision, fname, rgs, columns=["text", "int_score", "id"])
    rng.shuffle(rows)
    accepted: list[dict[str, Any]] = []
    acc_chars = 0
    for r in rows:
        if (r.get("int_score") or 0) < 4:
            continue
        txt = (r.get("text") or "").strip()
        if len(txt) < 800:
            continue
        trimmed = trim_clean_boundary(txt, STANDARD_MAX_DOC_CHARS, 600)
        ok, _ = filt.check_and_register(trimmed)
        if not ok:
            continue
        accepted.append({
            "sub_domain": "fineweb_edu_tech_encyclopedic",
            "lang": "en",
            "source_key": "fineweb_edu_2024",
            "license": "ODC-By-1.0",
            "ref": str(r.get("id") or f"{fname}:{len(accepted)}"),
            "text": trimmed,
            "char_len": len(trimmed),
        })
        acc_chars += len(trimmed)
        if acc_chars >= target_chars:
            break
    return accepted


def _fetch_multilingual(tier: str, rng: random.Random, target_chars: int, filt: NgramFilter) -> list[dict[str, Any]]:
    src = PINNED_SOURCES["fineweb2_train"]
    total_w = sum(MULTILINGUAL_CHAR_WEIGHTS.get(lc, 1.0) for lc in MULTILINGUAL_LANGS)
    accepted: list[dict[str, Any]] = []
    for lang_code, fw_code in MULTILINGUAL_LANGS.items():
        per_lang = max(1, int(target_chars * (MULTILINGUAL_CHAR_WEIGHTS.get(lang_code, 1.0) / total_w)))
        fname = f"data/{fw_code}/train/000_00000.parquet"
        rgs = [5, 8] if tier == "public" else [20 + (b := rng.randint(0, 80)), 25 + b]
        rows, _ = read_parquet_row_groups(src.dataset, src.revision, fname, rgs, columns=["text", "id"])
        rng.shuffle(rows)
        lang_chars = 0
        min_c = 250 if lang_code in ("zh", "ja", "ko") else 500
        max_c = 4500 if lang_code in ("zh", "ja", "ko") else STANDARD_MAX_DOC_CHARS
        for r in rows:
            txt = (r.get("text") or "").strip()
            if len(txt) < min_c:
                continue
            txt_low = txt.lower()
            if any(bad.lower() in txt_low for bad in MULTILINGUAL_EXCLUDED_SUBSTRINGS):
                continue
            trimmed = trim_clean_boundary(txt, max_c, min_c)
            ok, _ = filt.check_and_register(trimmed)
            if not ok:
                continue
            accepted.append({
                "sub_domain": f"multilingual_{lang_code}",
                "lang": lang_code,
                "source_key": "fineweb2_train",
                "license": "ODC-By-1.0",
                "ref": f"{fw_code}:{r.get('id') or len(accepted)}",
                "text": trimmed,
                "char_len": len(trimmed),
            })
            lang_chars += len(trimmed)
            if lang_chars >= per_lang:
                break
    rng.shuffle(accepted)
    return accepted


def _fetch_canary_literary(
    tier: str,
    rng: random.Random,
    target_chars: int,
    filt: NgramFilter,
    long_count: int = DEFAULT_LONG_PER_DOMAIN_TIER,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    src = PINNED_SOURCES["gutenberg_cp"]
    shard_idx = 1 if tier == "public" else 6 + (rng.randint(0, 8))
    fname = f"project_gutenberg-dolma-{shard_idx:04d}.json.gz"
    long_docs: list[dict[str, Any]] = []
    std_pool: list[dict[str, Any]] = []
    pool_chars = 0
    pool_target = int(target_chars * 1.4)

    for row_idx, obj in stream_gzip_jsonl(
        src.dataset, src.revision, fname, skip_rows=0, max_rows=360, max_compressed_bytes=36 * 1024 * 1024
    ):
        meta = obj.get("metadata") or {}
        lic = meta.get("license") or ""
        if not is_permissive_license(lic):
            continue
        title = str(meta.get("title") or "")
        if "devil's dictionary" in title.lower():
            continue
        txt = (obj.get("text") or "").strip()
        if len(txt) < 2000:
            continue
        if len(long_docs) < long_count and len(txt) >= LONG_32K_MIN_CHARS:
            trimmed_long = trim_clean_boundary(txt, LONG_32K_MAX_CHARS, LONG_32K_MIN_CHARS)
            if len(trimmed_long) >= LONG_32K_MIN_CHARS:
                ok, _ = filt.check_and_register(trimmed_long)
                if ok:
                    long_docs.append({
                        "sub_domain": "literary_long_book",
                        "lang": "en",
                        "source_key": "gutenberg_cp",
                        "license": normalize_license(lic),
                        "ref": f"{fname}:{row_idx}",
                        "text": trimmed_long,
                        "char_len": len(trimmed_long),
                    })
                    continue
        if pool_chars < pool_target:
            start = min(max(0, len(txt) // 5), 6000)
            nl = txt.find("\n\n", start)
            excerpt_src = txt[nl + 2 :] if nl != -1 else txt[start:]
            trimmed = trim_clean_boundary(excerpt_src, STANDARD_MAX_DOC_CHARS, 1000)
            if len(trimmed) < 1000:
                continue
            std_pool.append({
                "sub_domain": "literary_prose_chapter",
                "lang": "en",
                "source_key": "gutenberg_cp",
                "license": normalize_license(lic),
                "ref": f"{fname}:{row_idx}",
                "text": trimmed,
                "char_len": len(trimmed),
            })
            pool_chars += len(trimmed)
        if pool_chars >= pool_target and len(long_docs) >= long_count:
            break

    rng.shuffle(std_pool)
    standard: list[dict[str, Any]] = []
    acc_chars = 0
    for c in std_pool:
        ok, _ = filt.check_and_register(c["text"])
        if not ok:
            continue
        standard.append(c)
        acc_chars += c["char_len"]
        if acc_chars >= target_chars:
            break
    return standard, long_docs


def _fetch_canary_scientific(
    tier: str,
    rng: random.Random,
    target_chars: int,
    filt: NgramFilter,
    long_count: int = DEFAULT_LONG_PER_DOMAIN_TIER,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    src = PINNED_SOURCES["arxiv_cp"]
    shard_indices = [1, 2] if tier == "public" else [4 + (rng.randint(0, 2)), 7]
    long_docs: list[dict[str, Any]] = []
    std_pool: list[dict[str, Any]] = []
    pool_chars = 0
    pool_target = int(target_chars * 1.4)

    for shard_idx in shard_indices:
        fname = f"arxiv-papers-{shard_idx:04d}.json.gz"
        for row_idx, obj in stream_gzip_jsonl(
            src.dataset, src.revision, fname, skip_rows=0, max_rows=1000, max_compressed_bytes=48 * 1024 * 1024
        ):
            meta = obj.get("metadata") or {}
            lic = meta.get("license") or ""
            if not is_permissive_license(lic):
                continue
            txt = (obj.get("text") or "").strip()
            if len(txt) < 2500:
                continue
            if len(long_docs) < long_count and len(txt) >= LONG_32K_MIN_CHARS:
                trimmed_long = trim_clean_boundary(txt, LONG_32K_MAX_CHARS, LONG_32K_MIN_CHARS)
                if len(trimmed_long) >= LONG_32K_MIN_CHARS:
                    ok, _ = filt.check_and_register(trimmed_long)
                    if ok:
                        long_docs.append({
                            "sub_domain": "arxiv_long_paper",
                            "lang": "en",
                            "source_key": "arxiv_cp",
                            "license": normalize_license(lic),
                            "ref": f"{fname}:{row_idx}",
                            "text": trimmed_long,
                            "char_len": len(trimmed_long),
                        })
                        continue
            if pool_chars < pool_target:
                trimmed = trim_clean_boundary(txt, STANDARD_MAX_DOC_CHARS, 1200)
                if len(trimmed) < 1200:
                    continue
                std_pool.append({
                    "sub_domain": "arxiv_scientific_paper",
                    "lang": "en",
                    "source_key": "arxiv_cp",
                    "license": normalize_license(lic),
                    "ref": f"{fname}:{row_idx}",
                    "text": trimmed,
                    "char_len": len(trimmed),
                })
                pool_chars += len(trimmed)
            if pool_chars >= pool_target and len(long_docs) >= long_count:
                break
        if pool_chars >= pool_target and len(long_docs) >= long_count:
            break

    rng.shuffle(std_pool)
    standard: list[dict[str, Any]] = []
    acc_chars = 0
    for c in std_pool:
        ok, _ = filt.check_and_register(c["text"])
        if not ok:
            continue
        standard.append(c)
        acc_chars += c["char_len"]
        if acc_chars >= target_chars:
            break
    return standard, long_docs


def _fetch_canary_legal(
    tier: str,
    rng: random.Random,
    target_chars: int,
    filt: NgramFilter,
    long_count: int = DEFAULT_LONG_PER_DOMAIN_TIER,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    standard: list[dict[str, Any]] = []
    long_docs: list[dict[str, Any]] = []
    acc_chars = 0

    # 1) Scan caselaw_cp first for up to half of long_docs + half of standard target.
    src_c = PINNED_SOURCES["caselaw_cp"]
    c_base = 10 if tier == "public" else 60 + (rng.randint(0, 80))
    c_shards = [c_base, c_base + 1]
    c_long_quota = max(1, long_count // 2)
    for c_shard in c_shards:
        c_fname = f"cap_{c_shard:05d}.jsonl.gz"
        for row_idx, obj in stream_gzip_jsonl(
            src_c.dataset, src_c.revision, c_fname, skip_rows=0, max_rows=1400, max_compressed_bytes=40 * 1024 * 1024
        ):
            meta = obj.get("metadata") or {}
            lic = meta.get("license") or ""
            if not is_permissive_license(lic):
                continue
            txt = (obj.get("text") or "").strip()
            if len(txt) < 1200:
                continue
            if len(long_docs) < c_long_quota and len(txt) >= LONG_32K_MIN_CHARS:
                trimmed_long = trim_clean_boundary(txt, LONG_32K_MAX_CHARS, LONG_32K_MIN_CHARS)
                if len(trimmed_long) >= LONG_32K_MIN_CHARS:
                    ok, _ = filt.check_and_register(trimmed_long)
                    if ok:
                        long_docs.append({
                            "sub_domain": "caselaw_long_opinion",
                            "lang": "en",
                            "source_key": "caselaw_cp",
                            "license": normalize_license(lic),
                            "ref": f"{c_fname}:{row_idx}",
                            "text": trimmed_long,
                            "char_len": len(trimmed_long),
                        })
                        continue
            if acc_chars < target_chars // 2:
                trimmed = trim_clean_boundary(txt, STANDARD_MAX_DOC_CHARS, 1000)
                if len(trimmed) < 1000:
                    continue
                ok, _ = filt.check_and_register(trimmed)
                if not ok:
                    continue
                standard.append({
                    "sub_domain": "caselaw_judicial_opinion",
                    "lang": "en",
                    "source_key": "caselaw_cp",
                    "license": normalize_license(lic),
                    "ref": f"{c_fname}:{row_idx}",
                    "text": trimmed,
                    "char_len": len(trimmed),
                })
                acc_chars += len(trimmed)
            if acc_chars >= target_chars // 2 and len(long_docs) >= c_long_quota:
                break
        if acc_chars >= target_chars // 2 and len(long_docs) >= c_long_quota:
            break

    # 2) Scan usgpo_cp (statutes/regulations, rich in >=185K char docs) to complete target_chars and long_count.
    src_g = PINNED_SOURCES["usgpo_cp"]
    g_shards = [2, 3, 4] if tier == "public" else [8 + (rng.randint(0, 7)), 16, 17]
    for g_shard in g_shards:
        g_fname = f"usgpo-{g_shard:04d}.json.gz"
        for row_idx, obj in stream_gzip_jsonl(
            src_g.dataset, src_g.revision, g_fname, skip_rows=0, max_rows=1800, max_compressed_bytes=64 * 1024 * 1024
        ):
            meta = obj.get("metadata") or {}
            lic = meta.get("license") or ""
            if not is_permissive_license(lic):
                continue
            txt = (obj.get("text") or "").strip()
            if len(txt) < 1200:
                continue
            if len(long_docs) < long_count and len(txt) >= LONG_32K_MIN_CHARS:
                trimmed_long = trim_clean_boundary(txt, LONG_32K_MAX_CHARS, LONG_32K_MIN_CHARS)
                if len(trimmed_long) >= LONG_32K_MIN_CHARS:
                    ok, _ = filt.check_and_register(trimmed_long)
                    if ok:
                        long_docs.append({
                            "sub_domain": "usgpo_long_statute",
                            "lang": "en",
                            "source_key": "usgpo_cp",
                            "license": normalize_license(lic),
                            "ref": f"{g_fname}:{row_idx}",
                            "text": trimmed_long,
                            "char_len": len(trimmed_long),
                        })
                        continue
            if acc_chars < target_chars:
                trimmed = trim_clean_boundary(txt, STANDARD_MAX_DOC_CHARS, 1000)
                if len(trimmed) < 1000:
                    continue
                ok, _ = filt.check_and_register(trimmed)
                if not ok:
                    continue
                standard.append({
                    "sub_domain": "usgpo_regulatory",
                    "lang": "en",
                    "source_key": "usgpo_cp",
                    "license": normalize_license(lic),
                    "ref": f"{g_fname}:{row_idx}",
                    "text": trimmed,
                    "char_len": len(trimmed),
                })
                acc_chars += len(trimmed)
            if acc_chars >= target_chars and len(long_docs) >= long_count:
                break
        if acc_chars >= target_chars and len(long_docs) >= long_count:
            break

    rng.shuffle(standard)
    return standard, long_docs


def _fetch_canary_syslogs(
    tier: str,
    rng: random.Random,
    target_chars: int,
    filt: NgramFilter,
    long_count: int = DEFAULT_LONG_PER_DOMAIN_TIER,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    standard: list[dict[str, Any]] = []
    long_docs: list[dict[str, Any]] = []
    acc_chars = 0

    # 1) Multi-vendor syslogs + compact JSON artifacts from witfoo/syslog-to-artifact (format="chat":
    # score only the assistant artifact/explanation response!).
    src_w = PINNED_SOURCES["witfoo_syslog"]
    w_rgs = [0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132] if tier == "public" else [6, 18, 30, 42, 54, 66, 78, 90, 102, 114, 126, 138]
    rows_w, _ = read_parquet_row_groups(
        src_w.dataset, src_w.revision, "data/train-00000-of-00001.parquet", w_rgs,
        columns=["input_text", "output_text", "instruction"],
    )
    rng.shuffle(rows_w)
    witfoo_idx = 0
    witfoo_long_parts: list[str] = []
    witfoo_long_chars = 0
    witfoo_long_refs: list[str] = []
    for r in rows_w:
        instr = (r.get("instruction") or "").strip()
        if "JSON" not in instr and "Explain" not in instr:
            continue
        inp = (r.get("input_text") or "").strip()
        out = (r.get("output_text") or "").strip()
        if not inp or not out:
            continue
        try:
            out_fmt = json.dumps(json.loads(out), separators=(",", ":"), ensure_ascii=False)
        except Exception:
            out_fmt = " ".join(out.split())
        if len(inp) + len(out_fmt) < 220:
            continue
        if acc_chars < int(target_chars * 0.30):
            msgs = [
                {"role": "user", "content": f"{instr}\n\nSYSLOG:\n{trim_clean_boundary(inp, 4500, 100)}"},
                {"role": "assistant", "content": trim_clean_boundary(out_fmt, 4500, 50)},
            ]
            probe = {"messages": msgs}
            body_txt = canonical_record_text(probe, strip_fixed_templates=True)
            full_txt = canonical_record_text(probe, strip_fixed_templates=False)
            if _gzip_ratio(full_txt) < SYSLOG_MIN_GZIP_RATIO:
                continue
            ok, _ = filt.check_and_register(body_txt, full_text=full_txt, record_probe=probe, max_seq=2048)
            if ok:
                witfoo_idx += 1
                standard.append({
                    "fmt": "chat",
                    "sub_domain": "syslog_json_artifacts",
                    "lang": "log",
                    "source_key": "witfoo_syslog",
                    "license": "Apache-2.0",
                    "ref": f"{tier}:witfoo:{witfoo_idx}",
                    "messages": msgs,
                    "char_len": len(full_txt),
                })
                acc_chars += len(full_txt)
        elif long_count >= 2 and witfoo_long_chars < LONG_32K_MIN_CHARS + 10_000:
            entry = f"SYSLOG: {inp}\nARTIFACT: {out_fmt}\n"
            if len(entry) < 120 or _gzip_ratio(entry) < SYSLOG_MIN_GZIP_RATIO:
                continue
            sep_len = 1 if witfoo_long_parts else 0
            if witfoo_long_chars + sep_len + len(entry) > LONG_32K_MAX_CHARS:
                if witfoo_long_chars >= LONG_32K_MIN_CHARS:
                    break
                continue
            ok, _ = filt.check_and_register(entry)
            if ok:
                witfoo_idx += 1
                witfoo_long_parts.append(entry)
                witfoo_long_chars += sep_len + len(entry)
                witfoo_long_refs.append(str(witfoo_idx))
        elif acc_chars >= int(target_chars * 0.30):
            break

    if witfoo_long_chars >= LONG_32K_MIN_CHARS:
        w_bundle = "\n".join(witfoo_long_parts)
        if _gzip_ratio(w_bundle) >= SYSLOG_MIN_GZIP_RATIO:
            ok_ext, ext_reason = filt.check_external_only(w_bundle, max_seq=32768)
            if ok_ext:
                long_docs.append({
                    "sub_domain": "witfoo_syslog_long_stream",
                    "lang": "log",
                    "source_key": "witfoo_syslog",
                    "license": "Apache-2.0",
                    "ref": f"{tier}:witfoo_bundle:{len(witfoo_long_refs)}events",
                    "text": w_bundle,
                    "char_len": len(w_bundle),
                })

    # 2) Standard Loghub traces ONLY when high-entropy (_gzip_ratio >= 0.15); NO hyper-repetitive BGL/HDFS 32K logs!
    src_l = PINNED_SOURCES["loghub_raw"]
    if tier == "public":
        std_file = "raw/BGL.log"
        std_offsets = [40_000_000 + k * 35_000_000 for k in range(12)]
    else:
        std_file = "raw/HDFS.log"
        std_offsets = [120_000_000 + k * 60_000_000 for k in range(12)]

    for off in std_offsets:
        if acc_chars >= int(target_chars * 0.45):
            break
        raw_chunk = fetch_text_range(
            src_l.dataset, src_l.revision, std_file,
            byte_offset=off, num_bytes=24_000,
        )
        lines = raw_chunk.splitlines()[1:-1]
        for i in range(0, len(lines), 40):
            block = "\n".join(lines[i : i + 40]).strip()
            if len(block) < 1200:
                continue
            trimmed = trim_clean_boundary(block, STANDARD_MAX_DOC_CHARS, 1000)
            if _gzip_ratio(trimmed) < SYSLOG_MIN_GZIP_RATIO:
                continue
            ok, _ = filt.check_and_register(trimmed)
            if not ok:
                continue
            standard.append({
                "sub_domain": f"loghub_{Path(std_file).stem.lower()}",
                "lang": "log",
                "source_key": "loghub_raw",
                "license": "MIT",
                "ref": f"{std_file}:off{off}:L{i}",
                "text": trimmed,
                "char_len": len(trimmed),
            })
            acc_chars += len(trimmed)
            break

    # 3) Timestamped Linux/Ubuntu ops, server, and kernel IRC logs (common-pile/ubuntu_irc_filtered, Public Domain).
    # Supplies BOTH standard ops logs AND high-entropy >= 32K long_32k ops/syslog sessions!
    src_u = PINNED_SOURCES["ubuntu_irc_cp"]
    u_fname = "ubuntu-chat-dolma-0000.json.gz" if tier == "public" else "ubuntu-chat-dolma-0001.json.gz"
    u_skip = 0 if tier == "public" else rng.randint(0, 80)
    irc_long_parts: list[str] = []
    irc_long_chars = 0
    irc_long_refs: list[str] = []
    irc_long_lic = "Public Domain"

    for row_idx, obj in stream_gzip_jsonl(
        src_u.dataset, src_u.revision, u_fname, skip_rows=u_skip, max_rows=1800, max_compressed_bytes=48 * 1024 * 1024
    ):
        meta = obj.get("metadata") or {}
        lic = meta.get("license") or ""
        if not is_permissive_license(lic):
            continue
        txt = (obj.get("text") or "").strip()
        if len(txt) < 1200:
            continue
        chan = str(meta.get("channel") or "#ubuntu")
        norm_lic = normalize_license(lic)

        if len(long_docs) < long_count and len(txt) >= LONG_32K_MIN_CHARS:
            trimmed_long = f"# channel: {chan}\n{trim_clean_boundary(txt, LONG_32K_MAX_CHARS - 32, LONG_32K_MIN_CHARS)}"
            if len(trimmed_long) >= LONG_32K_MIN_CHARS and _gzip_ratio(trimmed_long) >= SYSLOG_MIN_GZIP_RATIO:
                ok, _ = filt.check_and_register(trimmed_long)
                if ok:
                    long_docs.append({
                        "sub_domain": "ubuntu_ops_irc_long_log",
                        "lang": "log",
                        "source_key": "ubuntu_irc_cp",
                        "license": norm_lic,
                        "ref": f"{u_fname}:{row_idx}:{chan}",
                        "text": trimmed_long,
                        "char_len": len(trimmed_long),
                    })
                    continue

        if acc_chars < target_chars:
            rendered = f"# channel: {chan}\n{trim_clean_boundary(txt, STANDARD_MAX_DOC_CHARS, 1000)}"
            if _gzip_ratio(rendered) < SYSLOG_MIN_GZIP_RATIO:
                continue
            ok, _ = filt.check_and_register(rendered)
            if not ok:
                continue
            standard.append({
                "sub_domain": "ubuntu_ops_irc_log",
                "lang": "log",
                "source_key": "ubuntu_irc_cp",
                "license": norm_lic,
                "ref": f"{u_fname}:{row_idx}:{chan}",
                "text": rendered,
                "char_len": len(rendered),
            })
            acc_chars += len(rendered)
        elif len(long_docs) < long_count:
            # Assemble a continuous high-entropy multi-session IRC ops log if individual rows < 185K chars.
            block = f"# === ops session channel: {chan} (row {row_idx}) ===\n{trim_clean_boundary(txt, 28_000, 1200)}\n"
            if _gzip_ratio(block) < SYSLOG_MIN_GZIP_RATIO:
                continue
            sep_len = 1 if irc_long_parts else 0
            if irc_long_chars + sep_len + len(block) > LONG_32K_MAX_CHARS:
                if irc_long_chars >= LONG_32K_MIN_CHARS:
                    bundle = "\n".join(irc_long_parts)
                    ok_ext, _ = filt.check_external_only(bundle, max_seq=32768)
                    if ok_ext and _gzip_ratio(bundle) >= SYSLOG_MIN_GZIP_RATIO:
                        long_docs.append({
                            "sub_domain": "ubuntu_ops_irc_long_bundle",
                            "lang": "log",
                            "source_key": "ubuntu_irc_cp",
                            "license": irc_long_lic,
                            "ref": f"{u_fname}:bundle:{len(irc_long_refs)}sessions:" + ",".join(irc_long_refs[:8]),
                            "text": bundle,
                            "char_len": len(bundle),
                        })
                    irc_long_parts, irc_long_chars, irc_long_refs = [], 0, []
                continue
            ok, _ = filt.check_and_register(block)
            if not ok:
                continue
            irc_long_parts.append(block)
            irc_long_chars += sep_len + len(block)
            irc_long_refs.append(str(row_idx))
            irc_long_lic = norm_lic
            if irc_long_chars >= LONG_32K_MIN_CHARS + 8_000:
                bundle = "\n".join(irc_long_parts)
                ok_ext, _ = filt.check_external_only(bundle, max_seq=32768)
                if ok_ext and _gzip_ratio(bundle) >= SYSLOG_MIN_GZIP_RATIO:
                    long_docs.append({
                        "sub_domain": "ubuntu_ops_irc_long_bundle",
                        "lang": "log",
                        "source_key": "ubuntu_irc_cp",
                        "license": irc_long_lic,
                        "ref": f"{u_fname}:bundle:{len(irc_long_refs)}sessions:" + ",".join(irc_long_refs[:8]),
                        "text": bundle,
                        "char_len": len(bundle),
                    })
                irc_long_parts, irc_long_chars, irc_long_refs = [], 0, []

        if acc_chars >= target_chars and len(long_docs) >= long_count:
            break

    if len(long_docs) < long_count and irc_long_chars >= LONG_32K_MIN_CHARS:
        bundle = "\n".join(irc_long_parts)
        ok_ext, _ = filt.check_external_only(bundle, max_seq=32768)
        if ok_ext and _gzip_ratio(bundle) >= SYSLOG_MIN_GZIP_RATIO:
            long_docs.append({
                "sub_domain": "ubuntu_ops_irc_long_bundle",
                "lang": "log",
                "source_key": "ubuntu_irc_cp",
                "license": irc_long_lic,
                "ref": f"{u_fname}:bundle:{len(irc_long_refs)}sessions:" + ",".join(irc_long_refs[:8]),
                "text": bundle,
                "char_len": len(bundle),
            })

    rng.shuffle(standard)
    return standard, long_docs[:long_count]


def _fetch_long_code_docs(
    tier: str,
    rng: random.Random,
    filt: NgramFilter,
    count: int = DEFAULT_LONG_PER_DOMAIN_TIER,
) -> list[dict[str, Any]]:
    """Build `count` multi-language >= 32K code repository bundles balanced across BOTH public and private_vault."""
    src_s = PINNED_SOURCES["the_stack_smol_xl"]
    lang_tuple = ("rust", "python", "typescript") if tier == "public" else ("python", "rust", "go")
    docs: list[dict[str, Any]] = []

    for doc_i in range(max(1, int(count))):
        parts: list[str] = []
        total = 0
        used_refs: list[str] = []
        licenses: set[str] = set()
        used_langs: list[str] = []
        target_per_lang = (LONG_32K_MIN_CHARS + 12_000) // len(lang_tuple)

        # Rotate starting language per doc_i for balanced coverage across bundles
        ordered_langs = lang_tuple[doc_i % len(lang_tuple) :] + lang_tuple[: doc_i % len(lang_tuple)]
        for l_pos, lang in enumerate(ordered_langs):
            lang_total = 0
            if tier == "public":
                base_off = 10_000_000 + doc_i * 18_000_000 + l_pos * 4_000_000
                offsets = (base_off, base_off + 12_000_000)
            else:
                base_off = 48_000_000 + (rng.randint(0, 8) * 1_000_000) + doc_i * 10_000_000
                offsets = (base_off, base_off + 12_000_000)

            lang_budget = target_per_lang if l_pos < len(ordered_langs) - 1 else (LONG_32K_MIN_CHARS + 12_000 - total)
            for off in offsets:
                if lang_total >= lang_budget or total >= LONG_32K_MIN_CHARS + 12_000:
                    break
                for idx, r in stream_jsonl_range(
                    src_s.dataset, src_s.revision, f"data/{lang}/data.json",
                    byte_offset=off, max_bytes=12_000_000, max_rows=2000,
                ):
                    lics = r.get("max_stars_repo_licenses") or []
                    perm = [l for l in lics if is_permissive_license(l)]
                    if not perm:
                        continue
                    content = (r.get("content") or "").strip()
                    if not (1500 <= len(content) <= 28_000):
                        continue
                    path = r.get("max_stars_repo_path") or f"mod_{idx}.{lang}"
                    repo = r.get("max_stars_repo_name") or "repo"
                    file_lic = normalize_license(perm[0])
                    block = f"// === file: {repo}/{path} (lang: {lang}, license: {file_lic}) ===\n{content}\n"
                    sep_len = 1 if parts else 0
                    if total + sep_len + len(block) > LONG_32K_MAX_CHARS:
                        if total >= LONG_32K_MIN_CHARS:
                            break
                        continue
                    ok_part, _ = filt.check_and_register(block)
                    if not ok_part:
                        continue
                    parts.append(block)
                    total += sep_len + len(block)
                    lang_total += len(block)
                    hexsha = r.get("hexsha")
                    used_refs.append(f"{lang}:{str(hexsha)[:10] if hexsha else f'off{off}_r{idx}'}")
                    licenses.add(file_lic)
                    if lang not in used_langs:
                        used_langs.append(lang)
                    if lang_total >= lang_budget or total >= LONG_32K_MIN_CHARS + 12_000:
                        break

        if total < LONG_32K_MIN_CHARS:
            continue
        bundle = "\n".join(parts)
        ok_ext, ext_reason = filt.check_external_only(bundle, max_seq=32768)
        if not ok_ext:
            raise RuntimeError(f"Long code bundle ({tier}/doc{doc_i}) failed external decontam check: {ext_reason}")
        compound_lic = " AND ".join(sorted(licenses))
        primary_lang = used_langs[0] if len(used_langs) == 1 else "multi"
        docs.append({
            "sub_domain": f"code_long_repo_bundle_{'_'.join(used_langs)}",
            "lang": primary_lang,
            "source_key": "the_stack_smol_xl",
            "license": compound_lic,
            "ref": f"{'_'.join(used_langs)}:bundle{doc_i}:{len(used_refs)}files:" + ",".join(used_refs[:24]),
            "text": bundle,
            "char_len": len(bundle),
        })
    return docs


def _fetch_long_code_doc(tier: str, rng: random.Random, filt: NgramFilter) -> dict[str, Any] | None:
    """Backwards-compatible single-doc wrapper around `_fetch_long_code_docs`."""
    docs = _fetch_long_code_docs(tier, rng, filt, count=1)
    return docs[0] if docs else None


def load_external_decontam_references(
    filt: NgramFilter,
    inventory: dict[str, Any],
    *,
    allow_missing_refs: bool = False,
) -> dict[str, int]:
    loaded: dict[str, int] = {}
    missing: list[str] = list(inventory.get("all_discovery_errors") or [])

    calib_dirs = inventory.get("calib_sources_dirs") or []
    for label, cs_dir in calib_dirs:
        p = Path(cs_dir)
        if not p.exists():
            missing.append(f"{label}:{p}")
            continue
        files = [fp for fp in sorted(p.glob("*.jsonl")) if fp.name != "commitpackft-attribution.jsonl"]
        if not files:
            missing.append(f"{label}:{p}")
        for fp in files:
            key = f"{label}/{fp.name}"
            loaded[key] = filt.add_reference_jsonl(key, fp, strict=True)

    for label, txt_dir in inventory.get("extra_text_dirs") or []:
        td_path = Path(txt_dir)
        if td_path.exists():
            loaded[label] = filt.add_reference_dir_files(label, td_path)
        else:
            missing.append(f"{label}:{td_path}")

    for label, jfp in inventory.get("extra_jsonl_files") or []:
        jp = Path(jfp)
        if jp.exists():
            loaded[label] = filt.add_reference_jsonl(label, jp, strict=True)
        else:
            missing.append(f"{label}:{jp}")

    wt2_dir = inventory.get("wikitext2_dir")
    if wt2_dir is not None:
        if any(Path(wt2_dir).glob("*.parquet")):
            for fp in sorted(Path(wt2_dir).glob("*.parquet")):
                loaded[f"wikitext2/{fp.name}"] = filt.add_reference_parquet(f"wikitext2/{fp.name}", fp)
        else:
            missing.append(f"wikitext2_dir:{wt2_dir}")

    wt103_dir = inventory.get("wikitext103_dir")
    if wt103_dir is not None:
        if any(Path(wt103_dir).glob("*.parquet")):
            for fp in sorted(Path(wt103_dir).glob("*.parquet")):
                loaded[f"wikitext103/{fp.name}"] = filt.add_reference_parquet(f"wikitext103/{fp.name}", fp)
        else:
            missing.append(f"wikitext103_dir:{wt103_dir}")

    tok_cache: dict[str, Any] = {}

    def _get_tok(tok_dir: Path) -> Any:
        key = str(tok_dir)
        if key not in tok_cache:
            from transformers import AutoTokenizer

            tok_cache[key] = AutoTokenizer.from_pretrained(key, trust_remote_code=True)
        return tok_cache[key]

    for label, npy_path, tok_dir in inventory.get("extra_npy_pairs") or []:
        p = Path(npy_path)
        td = Path(tok_dir)
        if not p.exists() or not td.exists():
            missing.append(f"{label}:{p}")
            continue
        loaded[label] = filt.add_reference_decoded_npy(label, p, _get_tok(td))

    for label, pt_path, tok_dir in inventory.get("extra_pt_pairs") or []:
        p = Path(pt_path)
        td = Path(tok_dir)
        if not p.exists() or not td.exists():
            missing.append(f"{label}:{p}")
            continue
        loaded[label] = filt.add_reference_decoded_pt(label, p, _get_tok(td))

    for spec in inventory.get("token_filter_specs") or []:
        tok_dir = Path(spec["tokenizer_dir"])
        if not tok_dir.exists():
            missing.append(f"tok:{spec['name']}:{tok_dir}")
            continue
        tok = _get_tok(tok_dir)
        tf_loaded = filt.add_token_filter(
            spec["name"],
            tok,
            ref_npy_paths=spec.get("ref_npy_paths", ()),
            ref_pt_paths=spec.get("ref_pt_paths", ()),
        )
        for k, v in tf_loaded.items():
            loaded[f"tok16:{spec['name']}/{k}"] = v

    missing.extend(f"empty:{label}" for label, count in loaded.items() if count == 0)
    if missing and not allow_missing_refs:
        raise FileNotFoundError(
            "Missing required external decontamination reference(s) (pass --allow-missing-refs to override): "
            + ", ".join(missing[:10])
        )
    return loaded


def _split_fast_and_full(
    items: list[dict[str, Any]],
    fast_target_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified round-robin split by `(sub_domain, lang)` so fast_core and full_extension match balance."""
    if not items:
        return [], []
    total_chars = sum(int(it.get("char_len", 0)) for it in items)
    if total_chars <= fast_target_chars or fast_target_chars <= 0:
        return list(items), []

    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        key = (str(it.get("sub_domain", "")), str(it.get("lang", "en")))
        strata[key].append(it)

    fast_frac = min(1.0, max(0.0, float(fast_target_chars) / float(total_chars)))
    fast: list[dict[str, Any]] = []
    full_ext: list[dict[str, Any]] = []
    fast_chars = 0

    # First pass: allocate each stratum proportionally (round-robin across strata)
    stratum_keys = sorted(strata.keys())
    stratum_fast_budget: dict[tuple[str, str], float] = {
        k: sum(int(x.get("char_len", 0)) for x in strata[k]) * fast_frac for k in stratum_keys
    }
    stratum_fast_used: dict[tuple[str, str], int] = {k: 0 for k in stratum_keys}
    stratum_idx: dict[tuple[str, str], int] = {k: 0 for k in stratum_keys}

    remaining = True
    while remaining:
        remaining = False
        for k in stratum_keys:
            idx = stratum_idx[k]
            grp = strata[k]
            if idx >= len(grp):
                continue
            remaining = True
            it = grp[idx]
            stratum_idx[k] = idx + 1
            clen = int(it.get("char_len", 0))
            if stratum_fast_used[k] < stratum_fast_budget[k] and fast_chars < fast_target_chars:
                fast.append(it)
                stratum_fast_used[k] += clen
                fast_chars += clen
            else:
                full_ext.append(it)

    # Top up fast_core from full_ext if rounding left fast_chars slightly below fast_target_chars
    if fast_chars < fast_target_chars and full_ext:
        still_ext: list[dict[str, Any]] = []
        for it in full_ext:
            if fast_chars < fast_target_chars:
                fast.append(it)
                fast_chars += int(it.get("char_len", 0))
            else:
                still_ext.append(it)
        full_ext = still_ext

    return fast, full_ext


def build_calib_trap_tier(
    *,
    out_dir: Path,
    seed: int,
    filt: NgramFilter,
    target_chars: int = CALIB_TRAP_TARGET_CHARS,
) -> dict[str, Any]:
    """Build quarantined diagnostic `tier='calib_trap'` (14x2K encyclopedic prose rows from disjoint FineWeb-Edu shard)."""
    rng = random.Random(seed ^ 0x5A17_C41B)
    tier = "calib_trap"
    tier_dir = out_dir / tier
    tier_dir.mkdir(parents=True, exist_ok=True)

    src = PINNED_SOURCES["fineweb_edu_2024"]
    fname = "data/CC-MAIN-2024-10/000_00002.parquet"
    rgs = [3, 9, 15, 21]
    rows, _ = read_parquet_row_groups(src.dataset, src.revision, fname, rgs, columns=["text", "int_score", "id"])
    rng.shuffle(rows)

    recs: list[dict[str, Any]] = []
    acc_chars = 0
    for r in rows:
        if (r.get("int_score") or 0) < 4:
            continue
        txt = (r.get("text") or "").strip()
        if len(txt) < 1200:
            continue
        trimmed = trim_clean_boundary(txt, STANDARD_MAX_DOC_CHARS, 1000)
        ok, _ = filt.check_and_register(trimmed)
        if not ok:
            continue
        recs.append(make_record(
            rec_id=f"klv1_calib_trap_fast_core_prose_{len(recs) + 1:04d}",
            tier=tier,
            slice_name="fast_core",
            domain="prose",
            sub_domain="calib_trap_prose",
            lang="en",
            fmt="text",
            source_key="fineweb_edu_2024",
            source_license="ODC-By-1.0",
            source_row_ref=f"calib_trap:{r.get('id') or f'{fname}:{len(recs)}'}",
            text=trimmed,
        ))
        acc_chars += len(trimmed)
        if acc_chars >= target_chars and len(recs) >= 16:
            break

    fp = tier_dir / "fast_core.jsonl"
    with open(fp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    raw_bytes = fp.read_bytes()
    manifest = {
        "corpus_version": CORPUS_VERSION,
        "tier": tier,
        "seed": seed,
        "quarantined": True,
        "files": {
            "fast_core.jsonl": {
                "docs": len(recs),
                "chars": sum(r["char_len"] for r in recs),
                "bytes": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "by_domain": {"prose": {"docs": len(recs), "chars": sum(r["char_len"] for r in recs)}},
            }
        },
    }
    (tier_dir / "calib_trap_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def build_tier(
    *,
    tier: str,
    out_dir: Path,
    seed: int,
    vault_window: str | None,
    filt: NgramFilter,
    realmark_json: Path | None = None,
    long_per_domain_tier: int = DEFAULT_LONG_PER_DOMAIN_TIER,
) -> dict[str, Any]:
    rng = random.Random(seed)
    tier_dir = out_dir / tier
    tier_dir.mkdir(parents=True, exist_ok=True)

    fast_recs: list[dict[str, Any]] = []
    full_ext_recs: list[dict[str, Any]] = []
    long_recs: list[dict[str, Any]] = []
    counters: dict[str, int] = {}

    def next_id(domain: str, sl: str) -> str:
        k = f"{tier}_{sl}_{domain}"
        counters[k] = counters.get(k, 0) + 1
        return f"klv1_{tier}_{sl}_{domain}_{counters[k]:04d}"

    def emit_standard(domain: str, raw_items: list[dict[str, Any]], default_fmt: str = "text") -> None:
        fast_items, ext_items = _split_fast_and_full(raw_items, FAST_CHARS_PER_DOMAIN[domain])
        for sl_name, bucket, dest in (
            ("fast_core", fast_items, fast_recs),
            ("full_extension", ext_items, full_ext_recs),
        ):
            for it in bucket:
                fmt = it.get("fmt", default_fmt)
                dest.append(make_record(
                    rec_id=next_id(domain, sl_name),
                    tier=tier,
                    slice_name=sl_name,
                    domain=domain,
                    sub_domain=it["sub_domain"],
                    lang=it.get("lang", "en"),
                    fmt=fmt,
                    source_key=it["source_key"],
                    source_license=it["license"],
                    source_row_ref=it["ref"],
                    text=it.get("text"),
                    messages=it.get("messages"),
                    tools=it.get("tools"),
                ))

    def emit_long(domain: str, items: list[dict[str, Any]] | dict[str, Any] | None) -> None:
        if items is None:
            item_list: list[dict[str, Any]] = []
        elif isinstance(items, dict):
            item_list = [items]
        else:
            item_list = list(items)
        if len(item_list) < long_per_domain_tier:
            raise RuntimeError(
                f"Failed to acquire {long_per_domain_tier} x >= {LONG_32K_MIN_CHARS}-char 32K doc(s) "
                f"for {tier}/{domain} (got {len(item_list)})"
            )
        for item in item_list[:long_per_domain_tier]:
            long_recs.append(make_record(
                rec_id=next_id(domain, "long_32k"),
                tier=tier,
                slice_name="long_32k",
                domain=domain,
                sub_domain=item["sub_domain"],
                lang=item.get("lang", "en"),
                fmt=item.get("fmt", "text"),
                source_key=item["source_key"],
                source_license=item["license"],
                source_row_ref=item["ref"],
                text=item.get("text"),
                messages=item.get("messages"),
                tools=item.get("tools"),
            ))

    total_need = lambda d: FAST_CHARS_PER_DOMAIN[d] + FULL_EXT_CHARS_PER_DOMAIN[d]  # noqa: E731

    print(f"[{tier}] Fetching agentic...", flush=True)
    emit_standard("agentic", _fetch_agentic(tier, rng, total_need("agentic"), filt), default_fmt="chat")

    print(f"[{tier}] Fetching realmark_sessions (+{long_per_domain_tier}x 32K)...", flush=True)
    rm_std, rm_longs = _fetch_realmark_sessions(
        tier, rng, total_need("realmark_sessions"), filt, realmark_json=realmark_json, long_count=long_per_domain_tier
    )
    emit_standard("realmark_sessions", rm_std, default_fmt="chat")
    emit_long("realmark_sessions", rm_longs)

    print(f"[{tier}] Fetching code (+{long_per_domain_tier}x 32K multi-lang)...", flush=True)
    emit_standard("code", _fetch_code(tier, rng, total_need("code"), filt), default_fmt="text")
    emit_long("code", _fetch_long_code_docs(tier, rng, filt, count=long_per_domain_tier))

    print(f"[{tier}] Fetching reasoning (math + STEM/logic + code debugging)...", flush=True)
    emit_standard("reasoning", _fetch_reasoning(tier, rng, total_need("reasoning"), filt), default_fmt="chat")

    print(f"[{tier}] Fetching prose...", flush=True)
    emit_standard("prose", _fetch_prose(tier, rng, total_need("prose"), filt), default_fmt="text")

    print(f"[{tier}] Fetching multilingual (zh/ja/ko/fr/de/es/pt/it, token-balanced)...", flush=True)
    emit_standard("multilingual", _fetch_multilingual(tier, rng, total_need("multilingual"), filt), default_fmt="text")

    print(f"[{tier}] Fetching canary_literary (+{long_per_domain_tier}x 32K)...", flush=True)
    lit_std, lit_longs = _fetch_canary_literary(
        tier, rng, total_need("canary_literary"), filt, long_count=long_per_domain_tier
    )
    emit_standard("canary_literary", lit_std, default_fmt="text")
    emit_long("canary_literary", lit_longs)

    print(f"[{tier}] Fetching canary_scientific (+{long_per_domain_tier}x 32K)...", flush=True)
    sci_std, sci_longs = _fetch_canary_scientific(
        tier, rng, total_need("canary_scientific"), filt, long_count=long_per_domain_tier
    )
    emit_standard("canary_scientific", sci_std, default_fmt="text")
    emit_long("canary_scientific", sci_longs)

    print(f"[{tier}] Fetching canary_legal (+{long_per_domain_tier}x 32K)...", flush=True)
    leg_std, leg_longs = _fetch_canary_legal(
        tier, rng, total_need("canary_legal"), filt, long_count=long_per_domain_tier
    )
    emit_standard("canary_legal", leg_std, default_fmt="text")
    emit_long("canary_legal", leg_longs)

    print(f"[{tier}] Fetching canary_syslogs (+{long_per_domain_tier}x 32K high-entropy)...", flush=True)
    log_std, log_longs = _fetch_canary_syslogs(
        tier, rng, total_need("canary_syslogs"), filt, long_count=long_per_domain_tier
    )
    emit_standard("canary_syslogs", log_std, default_fmt="text")
    emit_long("canary_syslogs", log_longs)

    files_meta: dict[str, Any] = {}
    for fname, recs in (
        ("fast_core.jsonl", fast_recs),
        ("full_extension.jsonl", full_ext_recs),
        ("long_32k.jsonl", long_recs),
    ):
        fp = tier_dir / fname
        with open(fp, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        raw_bytes = fp.read_bytes()
        by_dom: dict[str, dict[str, int]] = {}
        for r in recs:
            d = by_dom.setdefault(r["domain"], {"docs": 0, "chars": 0})
            d["docs"] += 1
            d["chars"] += r["char_len"]
        files_meta[fname] = {
            "docs": len(recs),
            "chars": sum(r["char_len"] for r in recs),
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "by_domain": by_dom,
        }

    all_recs = fast_recs + full_ext_recs + long_recs
    attr_path = tier_dir / "licenses_attribution.jsonl"
    with open(attr_path, "w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps({
                "id": r["id"],
                "slice": r["slice"],
                "domain": r["domain"],
                "source_dataset": r["source_dataset"],
                "source_revision": r["source_revision"],
                "source_license": r["source_license"],
                "source_row_ref": r["source_row_ref"],
            }, sort_keys=True) + "\n")

    commitment: dict[str, Any] | None = None
    if tier == "private_vault":
        vault_salt = secrets.token_hex(32)
        commitment = compute_salted_merkle_commitment([r["sha256"] for r in all_recs], salt_hex=vault_salt)
        commit_doc = {
            "corpus_version": CORPUS_VERSION,
            "tier": tier,
            "vault_window": vault_window,
            **commitment,
        }
        (tier_dir / "private_vault_commitment.json").write_text(
            json.dumps(commit_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    manifest = {
        "corpus_version": CORPUS_VERSION,
        "tier": tier,
        "seed": seed,
        "vault_window": vault_window,
        "long_per_domain_tier": long_per_domain_tier,
        "domains": list(DOMAINS),
        "canary_domains": list(CANARY_DOMAINS),
        "long_32k_domains": list(LONG_32K_DOMAINS),
        "files": files_meta,
        "pinned_sources": {
            k: {"dataset": v.dataset, "revision": v.revision, "license": v.license, "domain": v.domain}
            for k, v in PINNED_SOURCES.items()
        },
        **({"private_salt_hex": vault_salt, "vault_commit_sha256": commitment["commitment_sha256"], "merkle_root": commitment["merkle_root"]} if commitment else {}),
    }
    manifest_name = "vault_manifest.json" if tier == "private_vault" else "corpus_manifest.json"
    (tier_dir / manifest_name).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # The build summary is not the place for a private vault opening.
    return {k: v for k, v in manifest.items() if k != "private_salt_hex"}


def _load_existing_public_into_filter(pub_dir: Path, filt: NgramFilter) -> dict[str, list[dict[str, Any]]]:
    """Load and verify existing public tier JSONLs + manifest into `filt` so vault-only rebuilds stay 100% disjoint."""
    manifest_path = pub_dir / "corpus_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Standalone --tier private_vault requires verified public manifest {manifest_path} "
            "(pass --public-corpus <dir> or --allow-no-public-ref to override)"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Unreadable public corpus_manifest.json at {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("tier") != "public":
        raise ValueError(f"{manifest_path}: expected tier='public', got {manifest.get('tier') if isinstance(manifest, dict) else None!r}")
    files_meta = manifest.get("files")
    if not isinstance(files_meta, dict):
        raise ValueError(f"{manifest_path}: missing 'files' section")

    groups: dict[str, list[dict[str, Any]]] = {}
    for sl in SLICES:
        fp = pub_dir / f"{sl}.jsonl"
        if not fp.exists():
            raise FileNotFoundError(
                f"Standalone --tier private_vault requires existing public shard {fp} "
                "(pass --public-corpus <dir> or --allow-no-public-ref to override)"
            )
        raw_bytes = fp.read_bytes()
        recs = [json.loads(line) for line in raw_bytes.decode("utf-8").split("\n") if line.strip()]
        if not recs:
            raise ValueError(f"Public shard {fp} is empty (0 records); refusing unseeded private_vault build")
        fmeta = files_meta.get(f"{sl}.jsonl")
        if not isinstance(fmeta, dict):
            raise ValueError(f"{manifest_path}: missing files entry for {sl}.jsonl")
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != fmeta.get("sha256"):
            raise ValueError(f"{fp}: sha256 mismatch ({actual_sha} != {fmeta.get('sha256')})")
        if len(raw_bytes) != fmeta.get("bytes"):
            raise ValueError(f"{fp}: bytes mismatch ({len(raw_bytes)} != {fmeta.get('bytes')})")
        if len(recs) != fmeta.get("docs"):
            raise ValueError(f"{fp}: docs mismatch ({len(recs)} != {fmeta.get('docs')})")
        actual_chars = sum(int(r.get("char_len", 0)) for r in recs)
        if actual_chars != fmeta.get("chars"):
            raise ValueError(f"{fp}: chars mismatch ({actual_chars} != {fmeta.get('chars')})")
        for r in recs:
            errs = validate_record(r)
            if errs:
                raise ValueError(f"{fp}: invalid public record {r.get('id')!r}: {errs}")
            if r.get("tier") != "public" or r.get("slice") != sl:
                raise ValueError(f"{fp}: record {r.get('id')!r} has wrong tier/slice ({r.get('tier')}/{r.get('slice')})")
        groups[f"public:{sl}"] = recs
        for r in recs:
            filt.register_existing_corpus_record(r)
    return groups


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tier", choices=("public", "private_vault", "calib_trap", "all"), default="all")
    ap.add_argument("--public-seed", type=int, default=20261216)
    ap.add_argument("--vault-window", default="2026-12")
    ap.add_argument("--vault-seed", type=int, default=20261216)
    ap.add_argument("--long-per-domain-tier", type=int, default=DEFAULT_LONG_PER_DOMAIN_TIER,
                    help="Number of >=32K documents per (domain, tier); default 2 (24 total across 6 domains x 2 tiers)")
    ap.add_argument("--skip-calib-trap", action="store_true", help="Skip diagnostic tier='calib_trap' build")
    ap.add_argument("--realmark-json", type=Path, default=None)
    ap.add_argument("--public-corpus", type=Path, default=None, help="Existing public tier dir for --tier private_vault")
    ap.add_argument("--allow-no-public-ref", action="store_true", help="Allow --tier private_vault without public dir")
    ap.add_argument("--ref-inventory", type=Path, default=None, help="Path to external reference inventory JSON")
    ap.add_argument("--allow-missing-refs", action="store_true", help="Allow missing local external ref files")
    ap.add_argument("--no-local-decontam", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    filt = NgramFilter(n=16)

    ref_summary: dict[str, int] = {}
    if not args.no_local_decontam:
        print("Loading unified external decontamination references from configured inventory...", flush=True)
        inv = discover_reference_inventory(ref_inventory_path=args.ref_inventory)
        ref_summary = load_external_decontam_references(filt, inv, allow_missing_refs=args.allow_missing_refs)
        print(f"Loaded {len(filt.blocked_hashes):,} unique external 16-gram hashes from {len(ref_summary)} reference files.", flush=True)

    existing_pub_groups: dict[str, list[dict[str, Any]]] = {}
    if args.tier == "private_vault" and not args.allow_no_public_ref:
        pub_dir = args.public_corpus or (args.out / "public")
        existing_pub_groups = _load_existing_public_into_filter(pub_dir, filt)
        print(f"Seeded filter with {sum(len(v) for v in existing_pub_groups.values())} existing public records from {pub_dir}.", flush=True)

    manifests: dict[str, Any] = {}
    if args.tier in ("public", "all"):
        manifests["public"] = build_tier(
            tier="public",
            out_dir=args.out,
            seed=args.public_seed,
            vault_window=None,
            filt=filt,
            realmark_json=args.realmark_json,
            long_per_domain_tier=args.long_per_domain_tier,
        )
    if args.tier in ("private_vault", "all"):
        v_seed = vault_window_seed(args.vault_window, args.vault_seed)
        manifests["private_vault"] = build_tier(
            tier="private_vault",
            out_dir=args.out,
            seed=v_seed,
            vault_window=args.vault_window,
            filt=filt,
            realmark_json=args.realmark_json,
            long_per_domain_tier=args.long_per_domain_tier,
        )
    if args.tier == "calib_trap" or (args.tier == "all" and not args.skip_calib_trap):
        print("[calib_trap] Fetching diagnostic calibration-trap prose tier...", flush=True)
        manifests["calib_trap"] = build_calib_trap_tier(
            out_dir=args.out,
            seed=args.public_seed,
            filt=filt,
        )

    groups: dict[str, list[dict[str, Any]]] = dict(existing_pub_groups)
    for tier in manifests:
        tier_slices = ("fast_core",) if tier == "calib_trap" else SLICES
        for sl in tier_slices:
            fp = args.out / tier / f"{sl}.jsonl"
            groups[f"{tier}:{sl}"] = [json.loads(line) for line in fp.read_text(encoding="utf-8").split("\n") if line.strip()]
    disjoint = check_internal_disjointness(groups, n=16, strip_fixed_templates=True)
    if not disjoint["passed"]:
        raise SystemExit(f"FATAL: internal 16-gram/SHA leakage detected: {disjoint}")

    summary = {
        "corpus_version": CORPUS_VERSION,
        "tiers_built": list(manifests.keys()),
        "long_per_domain_tier": args.long_per_domain_tier,
        "external_refs_loaded": ref_summary,
        "unique_external_16grams_blocked": len(filt.blocked_hashes),
        "internal_disjointness": disjoint,
        "manifests": manifests,
    }
    (args.out / "build_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"BUILD COMPLETE -> {args.out / 'build_summary.json'} (internal leaks = {disjoint['total_leaks']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
