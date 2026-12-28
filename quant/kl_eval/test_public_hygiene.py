#!/usr/bin/env python3
"""Permanent repo-wide public hygiene gate for QuantMark.

Scans all tracked public files (docs, scripts, submissions, site, quant/, public_receipts/)
to guarantee zero leaked local paths, private network addresses, internal jargon, or
unpublished R&D codenames ever re-enter the public repository, while verifying that
`render_card.assert_clean` and `render_card.is_private_arm` still fail closed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from quant.kl_eval import render_card as rc

REPO_ROOT = Path(__file__).resolve().parents[2]

# Construct banned literals from hex bytes so the test source itself contains zero
# plaintext occurrences under a repo-wide case-insensitive grep.
def _hx(h: str) -> str:
    return bytes.fromhex(h).decode("ascii")


_TOK_A = _hx("716865616c")
_TOK_B = _hx("756e6865616c6564")
_TOK_C = _hx("6d656c646564")
_TOK_D = _hx("733035")
_TOK_A_PREFIX = _hx("71")
_TOK_A_SUFFIX = _hx("6865616c")
_TOK_HOME = _hx("2f686f6d652f")
_TOK_USERS = _hx("2f55736572732f")
_TOK_USER = _hx("726567676965")
_TOK_LEGIONS = _hx("6c6567696f6e732f")
_TOK_CODENAME_1 = _hx("626173616c74")
_TOK_CODENAME_2 = _hx("6a6573646761")
_TOK_CODENAME_3 = _hx("6b696e646c696e672d696e7465726e616c")
_TOK_CODENAME_4 = _hx("63616d7066697265")
_TOK_STRATA_UP = _hx("535452415441")
_TOK_STRATA_CAP = _hx("537472617461")
_TOK_STRATA_LO = _hx("737472617461")
_TOK_TSNET = _hx("2e74732e6e6574")

_BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("term_a", re.compile(re.escape(_TOK_A), re.IGNORECASE)),
    ("term_b", re.compile(re.escape(_TOK_B), re.IGNORECASE)),
    ("term_c", re.compile(re.escape(_TOK_C), re.IGNORECASE)),
    ("term_d", re.compile(r"\b" + re.escape(_TOK_D) + r"\b", re.IGNORECASE)),
    (
        "term_a_split",
        re.compile(
            r"""["']""" + re.escape(_TOK_A_PREFIX) + r"""["']\s*\+\s*["']""" + re.escape(_TOK_A_SUFFIX) + r"""["']""",
            re.IGNORECASE,
        ),
    ),
    ("home_path", re.compile(re.escape(_TOK_HOME) + r"[a-zA-Z0-9_.-]+")),
    ("users_path", re.compile(re.escape(_TOK_USERS) + r"[a-zA-Z0-9_.-]+")),
    ("internal_user", re.compile(r"\b" + re.escape(_TOK_USER) + r"\b", re.IGNORECASE)),
    ("internal_legions", re.compile(re.escape(_TOK_LEGIONS), re.IGNORECASE)),
    ("codename_1", re.compile(re.escape(_TOK_CODENAME_1), re.IGNORECASE)),
    ("codename_2", re.compile(re.escape(_TOK_CODENAME_2), re.IGNORECASE)),
    ("codename_3", re.compile(re.escape(_TOK_CODENAME_3), re.IGNORECASE)),
    ("codename_4", re.compile(re.escape(_TOK_CODENAME_4), re.IGNORECASE)),
    (
        "brand_container_fmt",
        re.compile(
            r"\b" + re.escape(_TOK_STRATA_UP) + r"\b"
            r"|\b" + re.escape(_TOK_STRATA_CAP) + r"\b"
            r"|\." + re.escape(_TOK_STRATA_LO) + r"\b"
            r"|[\"']" + re.escape(_TOK_STRATA_LO) + r"[\"']"
        ),
    ),
    (
        "tailscale_ip",
        re.compile(r"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![\d.])"),
    ),
    (
        "lan_ip",
        re.compile(r"(?<![\d.])192\.168\.\d{1,3}\.\d{1,3}(?![\d.])"),
    ),
    (
        "tailnet_domain",
        re.compile(r"[a-zA-Z0-9-]+" + re.escape(_TOK_TSNET) + r"\b", re.IGNORECASE),
    ),
)

_SKIP_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".npy", ".npz", ".bin",
    ".pt", ".pth", ".safetensors", ".gguf", ".pyc", ".pyo", ".so", ".woff", ".woff2",
})


def _iter_public_repo_files() -> list[Path]:
    files: list[Path] = []
    for top_doc in ("README.md", "CONTRIBUTING.md", "SPEC.md", "pyproject.toml"):
        p = REPO_ROOT / top_doc
        if p.is_file():
            files.append(p)
    for rel_dir in ("scripts", "submissions", "site", "docs", "quant", "public_receipts"):
        d = REPO_ROOT / rel_dir
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts:
                continue
            if p.suffix.lower() in _SKIP_SUFFIXES:
                continue
            files.append(p)
    return files


_EXTERNAL_STQ_CONTAINER_RE = re.compile(
    r"(?:[A-Za-z0-9._-]+-stq-[A-Za-z0-9._-]*\." + re.escape(_TOK_CODENAME_1) + r"\b"
    r"|[A-Za-z0-9._-]+-stq-" + re.escape(_TOK_CODENAME_1) + r"\b)",
    re.IGNORECASE,
)


def _strip_allowed_external_stq_refs(text: str) -> str:
    """Allow third-party external *-STQ-<ext> repo/file names while keeping all other matches banned."""
    return _EXTERNAL_STQ_CONTAINER_RE.sub("", text)


def test_repo_contains_zero_internal_jargon_leaks() -> None:
    """Fail if any scanned public file, script, submission, receipt, or code/test file leaks restricted terms."""
    violations: list[str] = []
    files = _iter_public_repo_files()
    assert files, "Expected public repo files to scan"
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for label, pat in _BANNED_PATTERNS:
            scan_text = _strip_allowed_external_stq_refs(text) if label == "codename_1" else text
            m = pat.search(scan_text)
            if m is not None:
                line_no = scan_text.count("\n", 0, m.start()) + 1
                violations.append(f"{rel}:{line_no} matched {label}")
    assert violations == [], "Public hygiene leak(s) detected:\n" + "\n".join(violations)


def test_codename_1_scope_still_blocks_internal_usage() -> None:
    """Verify external *-STQ-* container identifiers are allowed while any other usage remains banned."""
    codename_pat = dict(_BANNED_PATTERNS)["codename_1"]
    assert codename_pat.search(_strip_allowed_external_stq_refs(f"florian862-art/Qwen4-35B-A3B-STQ-{_TOK_CODENAME_1.title()}")) is None
    assert codename_pat.search(_strip_allowed_external_stq_refs(f"Qwen4-35B-A3B-STQ-3.000bpw-16GB.{_TOK_CODENAME_1}")) is None
    assert codename_pat.search(_strip_allowed_external_stq_refs(f"internal {_TOK_CODENAME_1} release")) is not None
    assert codename_pat.search(_strip_allowed_external_stq_refs(f"kindling-{_TOK_CODENAME_1}")) is not None


def test_render_card_scrub_still_blocks_restricted_terms() -> None:
    """Confirm hashed scrub filters in render_card still reject restricted terms fail-closed."""
    with pytest.raises(ValueError, match="Public scrub violation"):
        rc.assert_clean(f"qwen4-{_TOK_A}-k3", public=True, where="hygiene_test")
    with pytest.raises(ValueError, match="Public scrub violation"):
        rc.assert_clean(
            f"aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw {_TOK_A}",
            public=True,
            where="hygiene_test",
            allow_public_fitq=True,
        )
    assert rc.is_private_arm(
        f"qwen4-aktor-fitq-{_TOK_A}",
        fmt="fitq",
        visibility="public",
        hf_repo="aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw",
    )
