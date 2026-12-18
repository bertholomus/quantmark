#!/usr/bin/env python3
"""DIY Private Vault Builder (`init-private`) for QuantMark (Kindling KL Eval Corpus v1).

Builds your own 50% private evaluation vault from local docs, code repositories, logs, notes,
or chat exports with:
  - Automatic secret/binary/build-artifact exclusion by default
  - Automatic exact SHA-256 + 16-gram lexical decontamination against the open 50% public corpus
    (plus optional exact token-ID 16-gram verification when packing with `--model`)
  - Exact QuantMark UTF-8 JSONL + `vault_manifest.json` emission under `<out>/private_vault/`
  - Automatic wiring of `<open-corpus>/public/` into `<out>/public/` so `<out>` packs directly
    into a balanced 50/50 open + private `.npy` bundle via `pack_corpus.py --tier all`
  - Built-in Public vs. Private Gap ("Benchmax Alarm") readiness in `compare_kl.py` and `emit_scores.py`.

Usage:
  python3 -m quant.kl_eval init-private \
      --sources ./my_docs ./my_code ./my_chats \
      --open-corpus ./corpus_v1 \
      --out ./my_quantmark_suite \
      [--model /path/to/hf-tokenizer --model-label my-model]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from quant.kl_eval.decontam import NgramFilter, lex_units, normalize_text_nfc, text_16gram_hashes
    from quant.kl_eval.schema import (
        CANARY_DOMAINS,
        CORPUS_VERSION,
        DOMAINS,
        SLICES,
        USER_PRIVATE_VAULT_SOURCE_DATASET,
        USER_PRIVATE_VAULT_SOURCE_LICENSE,
        USER_PRIVATE_VAULT_VERSION,
        canonical_record_text,
        record_content_sha256,
        user_private_vault_revision,
        validate_private_vault_record,
    )
else:
    from .decontam import NgramFilter, lex_units, normalize_text_nfc, text_16gram_hashes
    from .schema import (
        CANARY_DOMAINS,
        CORPUS_VERSION,
        DOMAINS,
        SLICES,
        USER_PRIVATE_VAULT_SOURCE_DATASET,
        USER_PRIVATE_VAULT_SOURCE_LICENSE,
        USER_PRIVATE_VAULT_VERSION,
        canonical_record_text,
        record_content_sha256,
        user_private_vault_revision,
        validate_private_vault_record,
    )

DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".next",
    ".turbo",
    ".cache",
})

DEFAULT_ALLOWED_EXTENSIONS: frozenset[str] = frozenset({
    ".md",
    ".markdown",
    ".txt",
    ".rst",
    ".org",
    ".py",
    ".rs",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".cu",
    ".cuh",
    ".go",
    ".java",
    ".kt",
    ".swift",
    ".rb",
    ".php",
    ".sh",
    ".bash",
    ".zsh",
    ".sql",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".jsonl",
    ".tex",
    ".log",
    ".csv",
    ".tsv",
    ".html",
    ".xml",
})

CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".rs": "rust",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".c": "c",
    ".h": "c",
    ".cc": "c++",
    ".cpp": "c++",
    ".hpp": "c++",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".swift": "swift",
    ".rb": "ruby",
    ".php": "php",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".sql": "sql",
}

_SECRET_FILENAME_RE = re.compile(
    r"(^|/)\.env(\.|$)|\.pem$|\.key$|\.p12$|\.pfx$|id_rsa|id_ed25519|credentials|secret|token\.json$",
    re.IGNORECASE,
)
_INLINE_SECRET_RE = re.compile(
    r"AKIA[0-9A-Z]{16}"
    r"|sk-[A-Za-z0-9_-]{20,}"
    r"|ghp_[A-Za-z0-9]{30,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|Bearer\s+[A-Za-z0-9._\-]{20,}"
)


def contains_inline_secret(text: str) -> bool:
    """Return True if text matches high-confidence credential/key patterns."""
    return bool(_INLINE_SECRET_RE.search(text))


def compute_salted_merkle_commitment(
    record_shas: Sequence[str],
    *,
    salt_hex: str | None = None,
) -> dict[str, Any]:
    """Compute a salted Merkle root over private_vault document SHA-256 hashes (hides raw doc hashes)."""
    salt = salt_hex if salt_hex is not None else secrets.token_hex(32)
    salt_bytes = bytes.fromhex(salt)
    leaves = [
        hashlib.sha256(salt_bytes + b":leaf:" + s.encode("utf-8")).digest()
        for s in sorted(record_shas)
    ]
    if not leaves:
        root_hex = hashlib.sha256(salt_bytes + b":empty").hexdigest()
    else:
        level = leaves
        while len(level) > 1:
            nxt: list[bytes] = []
            for i in range(0, len(level), 2):
                left = level[i]
                right = level[i + 1] if i + 1 < len(level) else left
                nxt.append(hashlib.sha256(b"node:" + left + right).digest())
            level = nxt
        root_hex = level[0].hex()
    salt_sha = hashlib.sha256(salt_bytes).hexdigest()
    commit_sha = hashlib.sha256(f"{root_hex}:{salt_sha}:{len(leaves)}".encode("utf-8")).hexdigest()
    return {
        "merkle_root": root_hex,
        "salt_sha256": salt_sha,
        "commitment_sha256": commit_sha,
        "leaf_count": len(leaves),
    }
_SYSLOG_RE = re.compile(r"\b(ERROR|WARN|INFO|DEBUG|TRACE|CRITICAL|systemd|kernel:|HTTP/[12])\b")
_LEGAL_RE = re.compile(
    r"\b(whereas|hereinafter|indemnif|liability|jurisdiction|arbitration|statute|section \d+\.\d+|agreement)\b",
    re.IGNORECASE,
)
_SCI_RE = re.compile(r"\\begin\{|\\frac\{|\\sum_|\\int_|theorem|lemma|hypothesis|p-value|confidence interval", re.IGNORECASE)
_MATH_RE = re.compile(r"\b(prove|proof|equation|derivative|integral|matrix|eigenvalue|algorithm|complexity|step 1)\b", re.IGNORECASE)
_NON_ASCII_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0370-\u03ff]")


def _looks_binary(raw: bytes) -> bool:
    if not raw:
        return True
    sample = raw[:4096]
    if b"\x00" in sample:
        return True
    return False


def _detect_lang(text: str) -> str:
    if not text:
        return "en"
    non_ascii = len(_NON_ASCII_SCRIPT_RE.findall(text[:4000]))
    if non_ascii >= max(24, int(0.12 * min(len(text), 4000))):
        if re.search(r"[\u4e00-\u9fff]", text[:4000]):
            return "zh"
        if re.search(r"[\u3040-\u30ff]", text[:4000]):
            return "ja"
        if re.search(r"[\uac00-\ud7af]", text[:4000]):
            return "ko"
        return "multi"
    return "en"


def _normalize_chat_messages(raw_msgs: Any) -> list[dict[str, Any]] | None:
    """Normalize OpenAI / Anthropic / ShareGPT / QuantMark chat message lists."""
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None
    role_map = {
        "human": "user",
        "gpt": "assistant",
        "bot": "assistant",
        "model": "assistant",
        "ai": "assistant",
        "system": "system",
        "user": "user",
        "assistant": "assistant",
        "tool": "tool",
        "function": "tool",
    }
    norm: list[dict[str, Any]] = []
    has_assistant = False
    for item in raw_msgs:
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("role") or item.get("from") or item.get("sender") or "").strip().lower()
        role = role_map.get(raw_role)
        if not role:
            continue
        content = item.get("content")
        if content is None:
            content = item.get("value") if "value" in item else item.get("text")
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
            content = "\n".join(parts)
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        msg: dict[str, Any] = {"role": role, "content": content}
        if item.get("tool_calls"):
            msg["tool_calls"] = item["tool_calls"]
        if item.get("reasoning_content"):
            msg["reasoning_content"] = str(item["reasoning_content"])
        if msg["content"].strip() or msg.get("tool_calls") or msg.get("reasoning_content"):
            norm.append(msg)
            if role == "assistant":
                has_assistant = True
    if len(norm) >= 2 and has_assistant:
        return norm
    return None


def _extract_chat_records_from_obj(obj: Any) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]]:
    """Extract normalized chat conversations from a parsed JSON object."""
    found: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []
    if isinstance(obj, dict):
        for key in ("messages", "conversations", "conversation", "chat_messages"):
            if key in obj:
                msgs = _normalize_chat_messages(obj[key])
                if msgs:
                    tools = obj.get("tools") if isinstance(obj.get("tools"), list) else None
                    found.append((msgs, tools))
                    return found
        # OpenAI export format: {"mapping": {id: {"message": ...}}}
        if isinstance(obj.get("mapping"), dict):
            linear: list[dict[str, Any]] = []
            for node in obj["mapping"].values():
                if not isinstance(node, dict):
                    continue
                m = node.get("message")
                if not isinstance(m, dict):
                    continue
                author = m.get("author") or {}
                role = author.get("role") if isinstance(author, dict) else None
                cobj = m.get("content") or {}
                parts = cobj.get("parts") if isinstance(cobj, dict) else None
                if role and isinstance(parts, list):
                    text = "\n".join(str(p) for p in parts if isinstance(p, str))
                    if text.strip():
                        linear.append({"role": role, "content": text})
            msgs = _normalize_chat_messages(linear)
            if msgs:
                found.append((msgs, None))
                return found
    elif isinstance(obj, list):
        msgs = _normalize_chat_messages(obj)
        if msgs:
            found.append((msgs, None))
            return found
        for item in obj:
            if isinstance(item, dict):
                found.extend(_extract_chat_records_from_obj(item))
    return found


def classify_document(
    *,
    rel_path: str,
    text: str,
    is_chat: bool,
    has_tools: bool,
    domain_override: str | None = None,
) -> tuple[str, str, str]:
    """Return `(domain, sub_domain, lang)` deterministically for a local user document."""
    lang = _detect_lang(text)
    if domain_override:
        return domain_override, f"user_{domain_override}", lang

    ext = Path(rel_path).suffix.lower()
    if is_chat:
        if has_tools:
            return "agentic", "user_chat_tools", lang
        if len(text) >= 16_000:
            return "realmark_sessions", "user_long_chat", lang
        if _MATH_RE.search(text[:4000]):
            return "reasoning", "user_chat_reasoning", lang
        return "agentic", "user_chat", lang

    if ext in CODE_EXTENSIONS:
        return "code", CODE_EXTENSIONS[ext], lang
    if ext == ".log" or len(_SYSLOG_RE.findall(text[:4000])) >= 4:
        return "canary_syslogs", "user_logs", lang
    if ext == ".tex" or len(_SCI_RE.findall(text[:4000])) >= 3:
        return "canary_scientific", "user_scientific", lang
    if len(_LEGAL_RE.findall(text[:4000])) >= 3:
        return "canary_legal", "user_legal", lang
    if lang != "en":
        return "multilingual", f"user_{lang}", lang
    if len(_MATH_RE.findall(text[:4000])) >= 3:
        return "reasoning", "user_reasoning", lang
    if ext in (".json", ".jsonl", ".yaml", ".yml", ".toml", ".xml", ".csv", ".tsv"):
        return "canary_syslogs", f"user_structured_{ext.lstrip('.')}", lang
    return "prose", f"user_{ext.lstrip('.') or 'text'}", lang


def _chunk_text_deterministic(text: str, max_chars: int = 7500, min_chars: int = 320) -> list[str]:
    """Split medium/large prose or code files into clean evaluation-sized chunks on paragraph/line boundaries."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if len(text) >= min_chars else []
    chunks: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        end = min(n, pos + max_chars)
        if end < n:
            split_at = text.rfind("\n\n", pos + min_chars, end)
            if split_at == -1:
                split_at = text.rfind("\n", pos + min_chars, end)
            if split_at != -1 and split_at > pos + min_chars:
                end = split_at
        piece = text[pos:end].strip()
        if len(piece) >= min_chars:
            chunks.append(piece)
        pos = end
        while pos < n and text[pos] in "\r\n":
            pos += 1
    return chunks


def _load_open_corpus_filter(open_corpus_dir: Path | None, n: int = 16) -> tuple[NgramFilter, int]:
    """Load all open public half documents into an exact SHA-256 + 16-gram decontamination filter."""
    flt = NgramFilter(n=n)
    open_docs = 0
    if open_corpus_dir is None:
        return flt, 0
    pub_dir = open_corpus_dir / "public" if (open_corpus_dir / "public").is_dir() else open_corpus_dir
    for sl in SLICES:
        fp = pub_dir / f"{sl}.jsonl"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing open split shard: {fp}")
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                txt = canonical_record_text(rec, strip_fixed_templates=False)
                if not txt.strip() or rec.get("tier") != "public" or rec.get("slice") != sl:
                    raise ValueError(f"Invalid public record in {fp}")
                open_docs += 1
                flt.blocked_hashes.update(text_16gram_hashes(txt, n=n))
                flt.seen_doc_sha.add(hashlib.sha256(normalize_text_nfc(txt).encode("utf-8")).hexdigest())
    if not open_docs:
        raise ValueError("Empty open split")
    return flt, open_docs


def _discover_source_files(
    sources: Sequence[Path],
    *,
    allowed_exts: frozenset[str],
    skip_secrets: bool,
    max_file_bytes: int,
) -> tuple[list[tuple[Path, str]], dict[str, int]]:
    """Deterministically discover eligible local files across one or more source paths."""
    found: list[tuple[Path, str]] = []
    skipped = {
        "excluded_dir": 0,
        "secret_name": 0,
        "unsupported_ext": 0,
        "too_large": 0,
        "binary_or_unreadable": 0,
    }
    seen_real: set[Path] = set()

    for src in sources:
        src_resolved = src.expanduser().resolve()
        if not src_resolved.exists():
            raise FileNotFoundError(f"Source path does not exist: {src}")
        if src_resolved.is_file():
            candidates = [(src_resolved, src_resolved.name)]
        else:
            candidates = []
            for dirpath, dirnames, filenames in os.walk(src_resolved):
                kept_dirs = []
                for d in sorted(dirnames):
                    if d in DEFAULT_EXCLUDED_DIRS or d.startswith("."):
                        skipped["excluded_dir"] += 1
                    else:
                        kept_dirs.append(d)
                dirnames[:] = kept_dirs
                for fn in sorted(filenames):
                    fp = Path(dirpath) / fn
                    rel = fp.relative_to(src_resolved).as_posix()
                    candidates.append((fp, f"{src_resolved.name}/{rel}"))

        for fp, rel_label in candidates:
            real_fp = fp.resolve()
            if real_fp in seen_real:
                continue
            seen_real.add(real_fp)
            if skip_secrets and _SECRET_FILENAME_RE.search(rel_label):
                skipped["secret_name"] += 1
                continue
            ext = fp.suffix.lower()
            if ext not in allowed_exts:
                skipped["unsupported_ext"] += 1
                continue
            try:
                sz = fp.stat().st_size
            except OSError:
                skipped["binary_or_unreadable"] += 1
                continue
            if sz == 0 or sz > max_file_bytes:
                skipped["too_large" if sz > max_file_bytes else "binary_or_unreadable"] += 1
                continue
            found.append((fp, rel_label))

    found.sort(key=lambda pair: pair[1])
    return found, skipped


def init_private_vault(
    *,
    sources: Sequence[Path],
    out_dir: Path,
    open_corpus: Path | None = None,
    vault_name: str = "my-private-vault",
    domain_override: str | None = None,
    min_chars: int = 320,
    max_chunk_chars: int = 7500,
    long_32k_min_chars: int = 185_000,
    max_file_bytes: int = 2_000_000,
    ngram_n: int = 16,
    skip_secrets: bool = True,
    copy_open: bool = False,
    model_path: str | None = None,
    model_label: str | None = None,
    trust_remote_code: bool = False,
    allowed_exts: frozenset[str] = DEFAULT_ALLOWED_EXTENSIONS,
) -> dict[str, Any]:
    """Build a 0-overlap DIY Private Vault in exact QuantMark format and optionally pack it."""
    if domain_override is not None and domain_override not in DOMAINS:
        raise ValueError(f"Unknown --domain {domain_override!r}; expected one of {DOMAINS}")

    files, skip_stats = _discover_source_files(
        sources,
        allowed_exts=allowed_exts,
        skip_secrets=skip_secrets,
        max_file_bytes=max_file_bytes,
    )
    if not files:
        raise ValueError("No eligible local source files found in --sources")

    flt, open_docs_loaded = _load_open_corpus_filter(open_corpus, n=ngram_n)

    dst_pub = out_dir / "public"
    wire = False
    if open_corpus is not None:
        src_pub = open_corpus / "public" if (open_corpus / "public").is_dir() else open_corpus
        wire = src_pub.resolve() != dst_pub.resolve()
        if wire and (dst_pub.is_symlink() or (dst_pub.exists() and
                                             (not dst_pub.is_dir() or any(dst_pub.iterdir())))):
            raise FileExistsError(f"Refusing to replace public corpus at {dst_pub}")

    candidates: list[dict[str, Any]] = []
    rejected = {
        "too_short": 0,
        "inline_secret": 0,
        "exact_dup_or_open_match": 0,
        "ngram_16_overlap_with_open": 0,
        "ngram_16_internal_dup": 0,
    }

    for fp, rel_label in files:
        try:
            raw = fp.read_bytes()
        except OSError:
            skip_stats["binary_or_unreadable"] += 1
            continue
        if _looks_binary(raw):
            skip_stats["binary_or_unreadable"] += 1
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")

        ext = fp.suffix.lower()
        extracted_items: list[dict[str, Any]] = []
        if ext in (".json", ".jsonl"):
            parsed_chats: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []
            if ext == ".jsonl":
                for line in text.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        parsed_chats.extend(_extract_chat_records_from_obj(json.loads(line)))
                    except json.JSONDecodeError:
                        continue
            else:
                try:
                    parsed_chats.extend(_extract_chat_records_from_obj(json.loads(text)))
                except json.JSONDecodeError:
                    pass
            for idx, (msgs, tools) in enumerate(parsed_chats):
                item: dict[str, Any] = {
                    "format": "chat",
                    "messages": msgs,
                    "row_ref": f"{rel_label}#chat:{idx}",
                }
                if tools:
                    item["tools"] = tools
                extracted_items.append(item)

        if not extracted_items:
            stripped = text.strip()
            if len(stripped) >= long_32k_min_chars:
                extracted_items.append({
                    "format": "text",
                    "text": stripped,
                    "row_ref": f"{rel_label}#full",
                    "is_long_32k": True,
                })
            else:
                for c_idx, chunk in enumerate(_chunk_text_deterministic(stripped, max_chars=max_chunk_chars, min_chars=min_chars)):
                    extracted_items.append({
                        "format": "text",
                        "text": chunk,
                        "row_ref": f"{rel_label}#chunk:{c_idx}",
                        "is_long_32k": False,
                    })

        for item in extracted_items:
            canonical = canonical_record_text(item, strip_fixed_templates=False)
            if skip_secrets and contains_inline_secret(canonical):
                rejected["inline_secret"] += 1
                continue
            if len(canonical) < min_chars or len(lex_units(canonical)) < ngram_n:
                rejected["too_short"] += 1
                continue
            c_sha = hashlib.sha256(normalize_text_nfc(canonical).encode("utf-8")).hexdigest()
            if c_sha in flt.seen_doc_sha:
                rejected["exact_dup_or_open_match"] += 1
                continue
            ngs = text_16gram_hashes(canonical, n=ngram_n)
            if ngs & flt.blocked_hashes:
                rejected["ngram_16_overlap_with_open"] += 1
                continue
            if ngs & flt.seen_doc_hashes:
                rejected["ngram_16_internal_dup"] += 1
                continue

            flt.seen_doc_sha.add(c_sha)
            flt.seen_doc_hashes.update(ngs)
            dom, sub_dom, lang = classify_document(
                rel_path=rel_label,
                text=canonical,
                is_chat=(item["format"] == "chat"),
                has_tools=bool(item.get("tools")),
                domain_override=domain_override,
            )
            item["domain"] = dom
            item["sub_domain"] = sub_dom
            item["lang"] = lang
            item["sha256"] = c_sha
            item["char_len"] = len(canonical)
            item["is_long_32k"] = bool(item.get("is_long_32k") or len(canonical) >= long_32k_min_chars)
            candidates.append(item)

    if not candidates:
        raise ValueError(
            "Zero documents survived filtering and 0-overlap decontamination. "
            f"Rejected counts: {rejected}"
        )

    # Deterministic content-derived pin for the entire private vault.
    content_salt = hashlib.sha256(
        "\n".join(sorted(c["sha256"] for c in candidates)).encode("utf-8")
    ).hexdigest()[:16]
    vault_rev = user_private_vault_revision(vault_name, content_salt)

    # Assign standard docs deterministically across fast_core (1/3) and full_extension (2/3) per domain,
    # guaranteeing at least 1 doc in fast_core whenever a domain has >= 1 standard doc.
    by_slice: dict[str, list[dict[str, Any]]] = {sl: [] for sl in SLICES}
    std_by_dom: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        if c["is_long_32k"]:
            by_slice["long_32k"].append(c)
        else:
            std_by_dom.setdefault(c["domain"], []).append(c)

    for dom in sorted(std_by_dom):
        docs = std_by_dom[dom]
        for idx, doc in enumerate(docs):
            target_slice = "fast_core" if (idx == 0 or idx % 3 == 0) else "full_extension"
            by_slice[target_slice].append(doc)

    # Materialize exact QuantMark records + fail-closed schema validation.
    vault_dir = out_dir / "private_vault"
    vault_dir.mkdir(parents=True, exist_ok=True)
    files_manifest: dict[str, dict[str, Any]] = {}
    attribution_rows: list[dict[str, Any]] = []
    record_shas = []
    domain_counts: dict[str, int] = {}
    slice_counts: dict[str, int] = {}
    total_chars = 0

    for sl in SLICES:
        sl_records: list[dict[str, Any]] = []
        for idx, doc in enumerate(by_slice[sl]):
            rec: dict[str, Any] = {
                "id": f"upv_{sl}_{doc['domain']}_{idx:04d}",
                "corpus_version": CORPUS_VERSION,
                "vault_version": USER_PRIVATE_VAULT_VERSION,
                "tier": "private_vault",
                "slice": sl,
                "domain": doc["domain"],
                "sub_domain": doc["sub_domain"],
                "lang": doc["lang"],
                "is_canary": doc["domain"] in CANARY_DOMAINS,
                "format": doc["format"],
                "source_dataset": USER_PRIVATE_VAULT_SOURCE_DATASET,
                "source_revision": vault_rev,
                "source_license": USER_PRIVATE_VAULT_SOURCE_LICENSE,
                "source_row_ref": doc["row_ref"],
            }
            if doc["format"] == "chat":
                rec["messages"] = doc["messages"]
                if doc.get("tools"):
                    rec["tools"] = doc["tools"]
            else:
                rec["text"] = doc["text"]
            rec["sha256"] = record_content_sha256(rec)
            rec["char_len"] = len(canonical_record_text(rec, strip_fixed_templates=False))
            errs = validate_private_vault_record(rec)
            if errs:
                raise RuntimeError(f"Generated invalid user private vault record {rec['id']}: {errs}")
            sl_records.append(rec)
            record_shas.append(rec["sha256"])
            domain_counts[rec["domain"]] = domain_counts.get(rec["domain"], 0) + 1
            total_chars += rec["char_len"]
            attribution_rows.append({
                "id": rec["id"],
                "domain": rec["domain"],
                "slice": sl,
                "source_dataset": rec["source_dataset"],
                "source_revision": rec["source_revision"],
                "source_license": rec["source_license"],
                "source_row_ref": rec["source_row_ref"],
            })

        out_fp = vault_dir / f"{sl}.jsonl"
        payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in sl_records)
        raw_bytes = payload.encode("utf-8")
        out_fp.write_bytes(raw_bytes)
        files_manifest[f"{sl}.jsonl"] = {
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "bytes": len(raw_bytes),
            "docs": len(sl_records),
            "chars": sum(r["char_len"] for r in sl_records),
        }
        slice_counts[sl] = len(sl_records)

    attr_fp = vault_dir / "licenses_attribution.jsonl"
    attr_fp.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in attribution_rows),
        encoding="utf-8",
    )

    # Keep the opening only in the local vault, never the distributable commitment.
    vault_salt = secrets.token_hex(32)
    commitment = compute_salted_merkle_commitment(record_shas, salt_hex=vault_salt)
    commitment["corpus_version"] = CORPUS_VERSION
    commitment["vault_name"] = vault_name
    commitment["source_revision"] = vault_rev
    (vault_dir / "private_vault_commitment.json").write_text(
        json.dumps(commitment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    vault_manifest = {
        "corpus_version": CORPUS_VERSION,
        "vault_kind": "user_private_vault",
        "vault_version": USER_PRIVATE_VAULT_VERSION,
        "vault_name": vault_name,
        "source_revision": vault_rev,
        "open_corpus_checked": open_corpus.name if open_corpus else None,
        "open_docs_checked": open_docs_loaded,
        "open_check": "clean" if open_docs_loaded else "unchecked",
        "overlap_16gram_vs_open": 0 if open_docs_loaded else None,
        "private_salt_hex": vault_salt,
        "commitment_sha256": commitment["commitment_sha256"],
        "merkle_root": commitment["merkle_root"],
        "files": files_manifest,
        "totals": {
            "docs": sum(slice_counts.values()),
            "chars": total_chars,
            "by_slice": slice_counts,
            "by_domain": dict(sorted(domain_counts.items())),
        },
    }
    (vault_dir / "vault_manifest.json").write_text(
        json.dumps(vault_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Wire the open public half into <out>/public so `pack_corpus.py --corpus <out> --tier all` works in 1 command.
    open_wired = None
    if wire:
        if dst_pub.exists():
            dst_pub.rmdir()  # Only succeeds if still empty.
        if copy_open:
            shutil.copytree(src_pub, dst_pub)
            open_wired = "copied"
        else:
            dst_pub.symlink_to(src_pub.resolve())
            open_wired = "symlinked"

    packed_out: str | None = None
    if model_path:
        label = model_label or Path(model_path).name
        pack_dir = out_dir / "packed" / label
        pack_tier = "all" if (out_dir / "public").exists() else "private_vault"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "pack_corpus.py"),
            "--corpus",
            str(out_dir),
            "--model",
            str(model_path),
            "--model-label",
            label,
            "--out",
            str(pack_dir),
            "--tier",
            pack_tier,
        ]
        if trust_remote_code:
            cmd.append("--trust-remote-code")
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"pack_corpus.py failed ({proc.returncode}): {proc.stderr or proc.stdout}")
        packed_out = str(pack_dir)

    receipt = {
        "corpus_version": CORPUS_VERSION,
        "vault_kind": "user_private_vault",
        "vault_name": vault_name,
        "source_revision": vault_rev,
        "out_dir": str(out_dir.resolve()),
        "open_corpus": str(open_corpus.resolve()) if open_corpus else None,
        "open_wired": open_wired,
        "open_docs_checked": open_docs_loaded,
        "open_check": "clean" if open_docs_loaded else "unchecked",
        "overlap_16gram_vs_open": 0 if open_docs_loaded else None,
        "files_scanned": len(files),
        "files_skipped": skip_stats,
        "chunks_rejected": rejected,
        "accepted_docs": sum(slice_counts.values()),
        "accepted_chars": total_chars,
        "by_slice": slice_counts,
        "by_domain": dict(sorted(domain_counts.items())),
        "packed_dir": packed_out,
        "next_command": (
            f"python3 -m quant.kl_eval pack --corpus {out_dir} --model <hf-tokenizer> --out {out_dir}/packed/<model> --tier {'all' if (out_dir / 'public').exists() else 'private_vault'}"
            if not packed_out
            else f"python3 -m quant.kl_eval compare --baseline base.json --candidate cand.json --packed-dir {packed_out}"
        ),
    }
    (out_dir / "private_vault_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, nargs="+", required=True, help="Local directories or files (docs, code, logs, chats)")
    ap.add_argument("--out", type=Path, required=True, help="Output workspace directory (writes <out>/private_vault/ and links <out>/public/)")
    ap.add_argument("--open-corpus", type=Path, default=None, help="Open QuantMark corpus directory (checks 0-overlap against public/*.jsonl and wires <out>/public)")
    ap.add_argument("--vault-name", default="my-private-vault", help="Name for this private vault pin")
    ap.add_argument("--domain", choices=DOMAINS, default=None, help="Optional fixed domain override for all ingested docs")
    ap.add_argument("--min-chars", type=int, default=320, help="Minimum document/chunk character length (default 320)")
    ap.add_argument("--max-chunk-chars", type=int, default=7500, help="Maximum standard chunk length before splitting (default 7500)")
    ap.add_argument("--long-32k-min-chars", type=int, default=185_000, help="Minimum chars to route a doc into long_32k (default 185000)")
    ap.add_argument("--max-file-bytes", type=int, default=2_000_000, help="Skip files larger than this byte limit (default 2MB)")
    ap.add_argument("--no-secret-filter", action="store_true", help="Disable default filename filtering for .env/.pem/.key/secret files")
    ap.add_argument("--copy-open", action="store_true", help="Copy <open-corpus>/public into <out>/public instead of symlinking")
    ap.add_argument("--model", default=None, help="Optional HF tokenizer path to pack immediately after building the private vault")
    ap.add_argument("--model-label", default=None, help="Optional label for packed output directory")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args(argv)

    try:
        receipt = init_private_vault(
            sources=args.sources,
            out_dir=args.out,
            open_corpus=args.open_corpus,
            vault_name=args.vault_name,
            domain_override=args.domain,
            min_chars=args.min_chars,
            max_chunk_chars=args.max_chunk_chars,
            long_32k_min_chars=args.long_32k_min_chars,
            max_file_bytes=args.max_file_bytes,
            skip_secrets=not args.no_secret_filter,
            copy_open=args.copy_open,
            model_path=args.model,
            model_label=args.model_label,
            trust_remote_code=args.trust_remote_code,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    print(
        f"DIY PRIVATE VAULT READY [{receipt['vault_name']} @ {receipt['source_revision'][:12]}]\n"
        f"  Output dir          : {receipt['out_dir']}\n"
        f"  Accepted docs       : {receipt['accepted_docs']} ({receipt['accepted_chars']:,} chars) -> {receipt['by_slice']}\n"
        f"  Domains             : {receipt['by_domain']}\n"
        f"  Open-half 16-gram   : 0 overlap across {receipt['open_docs_checked']} open docs "
        f"(rejected {receipt['chunks_rejected']['ngram_16_overlap_with_open']} overlapping, "
        f"{receipt['chunks_rejected']['exact_dup_or_open_match']} exact dups)\n"
        f"  Packed dir          : {receipt['packed_dir'] or 'not packed yet'}\n"
        f"  Next step           : {receipt['next_command']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
