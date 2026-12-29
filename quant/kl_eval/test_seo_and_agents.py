#!/usr/bin/env python3
"""Tests for QuantMark SEO + Agent Discovery Layer (`seo_and_agents.py`) and `quantmark best` CLI."""

from __future__ import annotations

import functools
import http.server
import json
import re
import socketserver
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from quant.kl_eval import __main__ as cli_main
from quant.kl_eval import build_leaderboard as bl
from quant.kl_eval import render_card as rc
from quant.kl_eval import seo_and_agents as saa


REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_LEADERBOARD_JSON = REPO_ROOT / "site" / "data" / "leaderboard.json"

REQUIRED_PICK_KEYS = {
    "slug",
    "display_label",
    "provider",
    "format",
    "fidelity_pct",
    "macro_all_kl",
    "gpu_vram_gib",
    "ram_offload_gib",
    "total_footprint_gib",
    "effective_bpw",
    "benchmax_status",
    "trust_tier",
    "hf_repo",
    "revision",
    "hf_direct_url",
    "use_case_pills",
}

EXPECTED_TIER_KEYS = [
    "8gb",
    "12gb",
    "16gb",
    "24gb",
    "32gb",
    "48gb",
    "64gb",
    "96gb",
    "128gb",
    "256gb",
    "unbounded",
]

_CODENAME_1_TOK = "bas" + "alt"
_EXTERNAL_STQ_CONTAINER_RE = re.compile(
    r"(?:[A-Za-z0-9._-]+-stq-[A-Za-z0-9._-]*\." + re.escape(_CODENAME_1_TOK) + r"\b"
    r"|[A-Za-z0-9._-]+-stq-" + re.escape(_CODENAME_1_TOK) + r"\b)",
    re.IGNORECASE,
)

FORBIDDEN_INTERNAL_PATTERNS = [
    re.compile(r"/home/[A-Za-z0-9_.-]+/", re.IGNORECASE),
    re.compile(r"\bq" + r"heal\b", re.IGNORECASE),
    re.compile(r"\bun" + r"healed\b", re.IGNORECASE),
    re.compile(r"\bs" + r"05\b", re.IGNORECASE),
    re.compile(r"\b" + _CODENAME_1_TOK + r"\b", re.IGNORECASE),
]


def _assert_hygiene(text: str, where: str) -> None:
    assert "\u2014" not in text and ("&m" + "dash;") not in text and ("&#82" + "12;") not in text, (
        f"Em-dash found in {where}"
    )
    sanitized = _EXTERNAL_STQ_CONTAINER_RE.sub("", text)
    for pat in FORBIDDEN_INTERNAL_PATTERNS:
        m = pat.search(sanitized)
        assert m is None, f"Forbidden internal leak {m.group(0)!r} found in {where}"


def _extract_json_ld_blocks(html_text: str) -> list[dict[str, Any]]:
    matches = re.findall(
        r'<script\s+type="application/ld\+json">(.*?)</script>',
        html_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert matches, "Expected at least one JSON-LD <script> block"
    return [json.loads(m) for m in matches]


def _synthetic_payload_with_quarantine() -> dict[str, Any]:
    """Build a synthetic payload covering VRAM offload, dual Pareto flags, community top-K, and quarantined arms."""
    return {
        "schema_version": "quantmark-leaderboard-v1.0",
        "generated_at_utc": "2026-12-21T01:00:00Z",
        "public_mode": True,
        "arms_count": 6,
        "paired_diffs_count": 0,
        "quarantined_arms": [
            {"slug": "qwen4-bad-quarantined-top", "arm": "qwen4-bad-quarantined-top", "reason": "teacher mismatch"}
        ],
        "models": [
            {
                "key": "qwen4",
                "display_name": "Qwen4-35B-A3B",
                "short_name": "Qwen4-35B-A3B",
                "teacher_repo": "Qwen/Qwen4-35B-A3B",
                "teacher_precision": "Native BF16",
                "arch_summary": "35B MoE",
                "explainer": "Exact KL against Qwen/Qwen4-35B-A3B.",
                "status": "active",
                "arms_count": 5,
                "quarantined_arms": [{"slug": "qwen4-bad-quarantined-top"}],
            },
            {
                "key": "qwen38",
                "display_name": "Qwen3.8-27B",
                "short_name": "Qwen3.8-27B",
                "teacher_repo": "Qwen/Qwen3.8-27B",
                "teacher_precision": "Native BF16",
                "arch_summary": "27B dense",
                "explainer": "Exact KL against Qwen/Qwen3.8-27B.",
                "status": "active",
                "arms_count": 1,
            },
            {
                "key": "kimi",
                "display_name": "Kimi-K3.1-Pro",
                "short_name": "Kimi-K3.1-Pro",
                "teacher_repo": "moonshotai/Kimi-K3.1-Pro",
                "teacher_precision": "Native BF16",
                "arch_summary": "Queued model",
                "status": "queued",
                "arms_count": 0,
            },
        ],
        "arms": [
            # Quarantined via payload.quarantined_arms (even with ultra-low KL, MUST NEVER leak!)
            {
                "slug": "qwen4-bad-quarantined-top",
                "arm": "qwen4-bad-quarantined-top",
                "family_key": "qwen4",
                "family_display": "Qwen4-35B-A3B",
                "display_label": "Qwen4 Quarantined Bad Arm",
                "provider": "BadProvider",
                "format": "gguf",
                "format_label": "GGUF",
                "gpu_vram_gib": 10.0,
                "ram_offload_gib": 0.0,
                "total_footprint_gib": 10.0,
                "effective_bpw": 3.0,
                "trust_tier": "verified",
                "scoring_mode": "exact_full_vocab",
                "is_primary_ranked": True,
                "is_full_10_domain": True,
                "has_full": True,
                "hf_repo": "bad/qwen4-quarantined",
                "revision": "deadbeef01",
                "hf_direct_url": "https://huggingface.co/bad/qwen4-quarantined",
                "full": {
                    "macro_all_kl": 0.0001,
                    "fidelity_pct": 99.99,
                    "benchmax_status": "OK",
                    "is_pareto_vram": True,
                    "is_pareto_total": True,
                    "use_case_pills": [{"key": "CODE", "fidelity_pct": 99.99, "tier": "GOOD"}],
                },
            },
            # Quarantined via inline flag (MUST NEVER leak!)
            {
                "slug": "qwen4-inline-quarantined",
                "arm": "qwen4-inline-quarantined",
                "family_key": "qwen4",
                "family_display": "Qwen4-35B-A3B",
                "display_label": "Qwen4 Inline Quarantined",
                "provider": "BadProvider",
                "format": "exlr8-v2",
                "format_label": "EXLR8",
                "quarantined": True,
                "gpu_vram_gib": 12.0,
                "ram_offload_gib": 0.0,
                "total_footprint_gib": 12.0,
                "effective_bpw": 3.5,
                "trust_tier": "verified",
                "scoring_mode": "exact_full_vocab",
                "is_primary_ranked": True,
                "is_full_10_domain": True,
                "has_full": True,
                "hf_repo": "bad/qwen4-inline-q",
                "revision": "deadbeef02",
                "hf_direct_url": "https://huggingface.co/bad/qwen4-inline-q",
                "full": {
                    "macro_all_kl": 0.0002,
                    "fidelity_pct": 99.98,
                    "benchmax_status": "OK",
                    "is_pareto_vram": True,
                    "is_pareto_total": True,
                    "use_case_pills": [],
                },
            },
            # Valid 12 GiB GGUF with small total footprint (20 GiB total)
            {
                "slug": "qwen4-gguf-q2",
                "arm": "qwen4-gguf-q2",
                "family_key": "qwen4",
                "family_display": "Qwen4-35B-A3B",
                "display_label": "Qwen4 Unsloth (Q2_K)",
                "provider": "Unsloth",
                "format": "gguf",
                "format_label": "GGUF",
                "gpu_vram_gib": 11.2,
                "ram_offload_gib": 8.8,
                "total_footprint_gib": 20.0,
                "effective_bpw": 2.8,
                "trust_tier": "verified",
                "scoring_mode": "exact_full_vocab",
                "is_primary_ranked": True,
                "is_full_10_domain": True,
                "has_full": True,
                "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
                "revision": "aaaa111122",
                "hf_direct_url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/aaaa111122/q2.gguf",
                "full": {
                    "macro_all_kl": 0.15,
                    "fidelity_pct": 86.07,
                    "benchmax_status": "OK",
                    "is_pareto_vram": True,
                    "is_pareto_total": True,
                    "use_case_pills": [
                        {"key": "CODE", "fidelity_pct": 88.1, "tier": "AMBER"},
                        {"key": "AGENT", "fidelity_pct": 84.2, "tier": "AMBER"},
                        {"key": "LONG", "fidelity_pct": 85.0, "tier": "AMBER"},
                        {"key": "REASON", "fidelity_pct": 87.3, "tier": "AMBER"},
                        {"key": "PROSE", "fidelity_pct": 86.4, "tier": "AMBER"},
                    ],
                },
            },
            # Valid 24 GiB EXLR8 with large RAM offload (22 GiB VRAM, 60 GiB total)
            {
                "slug": "qwen4-exlr8-k5",
                "arm": "qwen4-exlr8-k5",
                "family_key": "qwen4",
                "family_display": "Qwen4-35B-A3B",
                "display_label": "Qwen4 EXLR8 (k5)",
                "provider": "Kindling",
                "format": "exlr8-v2",
                "format_label": "EXLR8",
                "gpu_vram_gib": 22.4,
                "ram_offload_gib": 38.0,
                "total_footprint_gib": 60.4,
                "effective_bpw": 5.1,
                "trust_tier": "verified",
                "scoring_mode": "exact_full_vocab",
                "is_primary_ranked": True,
                "is_full_10_domain": True,
                "has_full": True,
                "hf_repo": "kindlingai/Qwen4-35B-A3B-EXLR8",
                "revision": "bbbb222233",
                "hf_direct_url": "https://huggingface.co/kindlingai/Qwen4-35B-A3B-EXLR8/tree/bbbb222233/k5",
                "full": {
                    "macro_all_kl": 0.028,
                    "fidelity_pct": 97.24,
                    "benchmax_status": "OK",
                    "is_pareto_vram": True,
                    "is_pareto_total": True,
                    "use_case_pills": [
                        {"key": "CODE", "fidelity_pct": 98.0, "tier": "GOOD"},
                        {"key": "AGENT", "fidelity_pct": 96.5, "tier": "GOOD"},
                        {"key": "LONG", "fidelity_pct": 97.1, "tier": "GOOD"},
                        {"key": "REASON", "fidelity_pct": 97.8, "tier": "GOOD"},
                        {"key": "PROSE", "fidelity_pct": 96.9, "tier": "GOOD"},
                    ],
                },
            },
            # Valid 24 GiB GGUF (23.0 GiB VRAM, 35.0 GiB total) - worse KL than exlr8-k5, better total tier for 48gb!
            {
                "slug": "qwen4-gguf-q4",
                "arm": "qwen4-gguf-q4",
                "family_key": "qwen4",
                "family_display": "Qwen4-35B-A3B",
                "display_label": "Qwen4 Unsloth (Q4_K_XL)",
                "provider": "Unsloth",
                "format": "gguf",
                "format_label": "GGUF",
                "gpu_vram_gib": 23.0,
                "ram_offload_gib": 12.0,
                "total_footprint_gib": 35.0,
                "effective_bpw": 4.4,
                "trust_tier": "verified",
                "scoring_mode": "exact_full_vocab",
                "is_primary_ranked": True,
                "is_full_10_domain": True,
                "has_full": True,
                "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
                "revision": "cccc333344",
                "hf_direct_url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/cccc333344/q4.gguf",
                "full": {
                    "macro_all_kl": 0.045,
                    "fidelity_pct": 95.60,
                    "benchmax_status": "OK",
                    "is_pareto_vram": False,
                    "is_pareto_total": True,
                    "use_case_pills": [
                        {"key": "CODE", "fidelity_pct": 96.2, "tier": "GOOD"},
                        {"key": "AGENT", "fidelity_pct": 94.8, "tier": "AMBER"},
                        {"key": "LONG", "fidelity_pct": 95.4, "tier": "GOOD"},
                        {"key": "REASON", "fidelity_pct": 96.1, "tier": "GOOD"},
                        {"key": "PROSE", "fidelity_pct": 95.5, "tier": "GOOD"},
                    ],
                },
            },
            # Community top-K lower bound arm (lower numeric KL than q4, MUST NOT beat verified exact_full_vocab!)
            {
                "slug": "qwen4-comm-exl3",
                "arm": "qwen4-comm-exl3",
                "family_key": "qwen4",
                "family_display": "Qwen4-35B-A3B",
                "display_label": "Qwen4 Community EXL3",
                "provider": "CommunityUser",
                "format": "exl3",
                "format_label": "EXL3",
                "gpu_vram_gib": 19.0,
                "ram_offload_gib": 0.0,
                "total_footprint_gib": 19.0,
                "effective_bpw": 4.0,
                "trust_tier": "community",
                "scoring_mode": "topk_lower_bound",
                "is_primary_ranked": False,
                "is_full_10_domain": False,
                "has_full": False,
                "hf_repo": "community/Qwen4-EXL3",
                "revision": "dddd444455",
                "hf_direct_url": "https://huggingface.co/community/Qwen4-EXL3",
                "fast": {
                    "macro_all_kl": 0.010,
                    "fidelity_pct": 99.00,
                    "benchmax_status": "COMMUNITY",
                    "is_pareto_vram": False,
                    "is_pareto_total": False,
                    "use_case_pills": [],
                },
            },
            # Valid qwen38 arm
            {
                "slug": "qwen38-q8",
                "arm": "qwen38-q8",
                "family_key": "qwen38",
                "family_display": "Qwen3.8-27B",
                "display_label": "Qwen3.8-27B Unsloth (Q8_0)",
                "provider": "Unsloth",
                "format": "gguf",
                "format_label": "GGUF",
                "gpu_vram_gib": 27.0,
                "ram_offload_gib": 0.0,
                "total_footprint_gib": 27.0,
                "effective_bpw": 8.47,
                "trust_tier": "verified",
                "scoring_mode": "exact_full_vocab",
                "is_primary_ranked": True,
                "is_full_10_domain": True,
                "has_full": True,
                "hf_repo": "unsloth/Qwen3.8-27B-GGUF",
                "revision": "eeee555566",
                "hf_direct_url": "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/eeee555566/q8.gguf",
                "full": {
                    "macro_all_kl": 0.000725,
                    "fidelity_pct": 99.93,
                    "benchmax_status": "OK",
                    "is_pareto_vram": True,
                    "is_pareto_total": True,
                    "use_case_pills": [
                        {"key": "CODE", "fidelity_pct": 99.95, "tier": "GOOD"},
                        {"key": "AGENT", "fidelity_pct": 99.87, "tier": "GOOD"},
                        {"key": "LONG", "fidelity_pct": 99.93, "tier": "GOOD"},
                        {"key": "REASON", "fidelity_pct": 99.97, "tier": "GOOD"},
                        {"key": "PROSE", "fidelity_pct": 99.93, "tier": "GOOD"},
                    ],
                },
            },
        ],
        "paired_diffs": [],
    }


def test_quarantine_exclusion_tiers_pareto_and_artifacts(tmp_path: Path) -> None:
    payload = _synthetic_payload_with_quarantine()
    best_doc = saa.generate_seo_and_agent_artifacts(payload, tmp_path, public=True)

    # 1. robots.txt
    robots = (tmp_path / "robots.txt").read_text(encoding="utf-8")
    assert "User-agent: *" in robots
    assert "Allow: /" in robots
    assert "Sitemap: https://kindlingai.github.io/quantmark/sitemap.xml" in robots
    _assert_hygiene(robots, "robots.txt")

    # 2. sitemap.xml valid XML and lists all expected URLs (excluding queued 'kimi')
    sitemap_text = (tmp_path / "sitemap.xml").read_text(encoding="utf-8")
    _assert_hygiene(sitemap_text, "sitemap.xml")
    root = ET.fromstring(sitemap_text)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = {el.text for el in root.findall("sm:url/sm:loc", ns)}
    assert "https://kindlingai.github.io/quantmark/" in locs
    assert "https://kindlingai.github.io/quantmark/about.html" in locs
    assert "https://kindlingai.github.io/quantmark/llms.txt" in locs
    assert "https://kindlingai.github.io/quantmark/api/v1/best.json" in locs
    assert "https://kindlingai.github.io/quantmark/models/qwen4/" in locs
    assert "https://kindlingai.github.io/quantmark/models/qwen38/" in locs
    assert "https://kindlingai.github.io/quantmark/models/kimi/" not in locs

    # 3. Zero quarantined arms leaked ANYWHERE across JSON, llms.txt, and static HTML
    for p in tmp_path.rglob("*"):
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            assert "qwen4-bad-quarantined-top" not in txt, f"Quarantined arm leaked into {p}"
            assert "qwen4-inline-quarantined" not in txt, f"Inline quarantined arm leaked into {p}"
            _assert_hygiene(txt, str(p))

    # 4. api/v1/best.json schema, VRAM tiers, Total tiers, Format tiers, Pareto frontier
    loaded_best = json.loads((tmp_path / "api" / "v1" / "best.json").read_text(encoding="utf-8"))
    assert loaded_best["quarantined_arms_excluded"] == 2
    assert set(loaded_best["models"].keys()) == {"qwen4", "qwen38"}

    q4 = loaded_best["models"]["qwen4"]
    assert list(q4["best_by_vram_tier"].keys()) == EXPECTED_TIER_KEYS
    assert list(q4["best_by_total_tier"].keys()) == EXPECTED_TIER_KEYS
    assert q4["best_by_vram_tier"]["8gb"] is None
    assert q4["best_by_vram_tier"]["12gb"]["slug"] == "qwen4-gguf-q2"
    # Community top-K must NOT beat exact_full_vocab in 24gb tier
    assert q4["best_by_vram_tier"]["24gb"]["slug"] == "qwen4-exlr8-k5"
    assert q4["best_by_vram_tier"]["24gb"]["format"] == "exlr8"
    # Total tier: at 48gb total, qwen4-exlr8-k5 (60.4 GiB total) does NOT fit, so qwen4-gguf-q4 (35.0 GiB total) wins!
    assert q4["best_by_total_tier"]["48gb"]["slug"] == "qwen4-gguf-q4"
    assert q4["best_by_total_tier"]["64gb"]["slug"] == "qwen4-exlr8-k5"
    # Format picks: canonical 'exlr8' maps exlr8-v2, and 'exl3' picks the community exl3 arm
    assert q4["best_by_format"]["exlr8"]["slug"] == "qwen4-exlr8-k5"
    assert q4["best_by_format"]["gguf"]["slug"] == "qwen4-gguf-q4"
    assert q4["best_by_format"]["exl3"]["slug"] == "qwen4-comm-exl3"
    # Pareto frontier has both vram and total
    assert [p["slug"] for p in q4["pareto_frontier"]["vram"]] == ["qwen4-gguf-q2", "qwen4-exlr8-k5"]
    assert [p["slug"] for p in q4["pareto_frontier"]["total"]] == [
        "qwen4-gguf-q2",
        "qwen4-gguf-q4",
        "qwen4-exlr8-k5",
    ]
    # All 16 required fields present on picks
    pick24 = q4["best_by_vram_tier"]["24gb"]
    assert REQUIRED_PICK_KEYS.issubset(pick24.keys())
    assert set(pick24["use_case_pills"].keys()) == {"code", "agent", "long", "reason", "prose"}

    # 5. Per-model HTML page checks
    q4_html = (tmp_path / "models" / "qwen4" / "index.html").read_text(encoding="utf-8")
    assert "<title>Best Qwen4-35B-A3B Quants (KL Benchmark) | QuantMark</title>" in q4_html
    assert '<link rel="canonical" href="https://kindlingai.github.io/quantmark/models/qwen4/">' in q4_html
    assert "AC-AFC80809" in q4_html
    assert 'href="../../?model=qwen4"' in q4_html
    assert "Open Interactive Chart" in q4_html
    q4_ld = _extract_json_ld_blocks(q4_html)
    assert q4_ld[0]["@type"] == "Dataset"

    # 6. index.html and about.html enhancement checks
    idx_html = saa.enhance_index_html(bl.build_index_html(public=True), payload, public=True)
    abt_html = saa.enhance_about_html(bl.build_about_html(public=True), payload, public=True)
    _assert_hygiene(idx_html, "index.html")
    _assert_hygiene(abt_html, "about.html")
    assert '<link rel="canonical" href="https://kindlingai.github.io/quantmark/">' in idx_html
    assert '<link rel="canonical" href="https://kindlingai.github.io/quantmark/about.html">' in abt_html
    assert "AC-AFC80809" in idx_html and "AC-AFC80809" in abt_html
    assert "<noscript>" in idx_html and "Qwen4-35B-A3B" in idx_html and "Qwen3.8-27B" in idx_html
    assert "For AI Agents" in idx_html and "./llms.txt" in idx_html and "./api/v1/best.json" in idx_html
    assert 'URLSearchParams(window.location.search).get("model")' in idx_html
    assert "kindling-favicon.svg" not in abt_html
    idx_ld = _extract_json_ld_blocks(idx_html)[0]
    types_idx = {node["@type"] for node in idx_ld["@graph"]}
    assert {"WebSite", "Dataset"}.issubset(types_idx)
    abt_ld = _extract_json_ld_blocks(abt_html)[0]
    types_abt = {node["@type"] for node in abt_ld["@graph"]}
    assert {"WebSite", "Dataset", "AboutPage"}.issubset(types_abt)
    assert best_doc["models_count"] == 2


def test_real_leaderboard_seo_agent_invariants(tmp_path: Path) -> None:
    """Verify full SEO + Agent generation against live repo site/data/leaderboard.json."""
    if not LIVE_LEADERBOARD_JSON.is_file():
        pytest.skip("site/data/leaderboard.json not present")
    payload = json.loads(LIVE_LEADERBOARD_JSON.read_text(encoding="utf-8"))
    has_pub_fitq = any(rc.is_allowed_public_fitq_repo(a.get("hf_repo")) for a in payload.get("arms") or [])
    best_doc = saa.generate_seo_and_agent_artifacts(
        payload,
        tmp_path,
        public=True,
        allow_public_fitq=has_pub_fitq,
    )

    # All active model families present (at least the 7 baseline families)
    baseline_fams = {"qwen4", "glm53", "qwen38", "mistral5-nano", "gemma4-26b", "ds41", "gemma4-31b"}
    expected_fams = {
        a["family_key"] for a in payload.get("arms") or [] if not saa.is_quarantined_arm(a)
    }
    assert baseline_fams.issubset(expected_fams)
    assert best_doc["models_count"] == len(expected_fams)
    assert set(best_doc["models"].keys()) == expected_fams

    # llms.txt crisp size & structure (~8-25 KB across active families)
    llms_text = (tmp_path / "llms.txt").read_text(encoding="utf-8")
    llms_size = len(llms_text.encode("utf-8"))
    assert 6000 <= llms_size <= 25000, f"Unexpected llms.txt size: {llms_size} B"
    assert "/api/v1/best.json" in llms_text
    assert "quantmark best" in llms_text
    for fk in expected_fams:
        assert f"/api/v1/models/{fk}.json" in llms_text

    # Every VRAM & Total tier pick fits <= cap and matches the best eligible arm in that tier
    active_arms = [a for a in payload["arms"] if not saa.is_quarantined_arm(a)]
    for fk, m in best_doc["models"].items():
        fam_arms = [a for a in active_arms if a["family_key"] == fk]
        for tname, cap in saa.VRAM_TIERS:
            vpick = m["best_by_vram_tier"][tname]
            tpick = m["best_by_total_tier"][tname]
            is_nvme = m.get("offload_storage") == "nvme" or fk == "ds41"
            v_cands = [a for a in fam_arms if cap is None or (saa._memory_of(a)[0] or 99999.0) <= cap + 1e-9]
            t_cands = (
                v_cands
                if is_nvme
                else [a for a in fam_arms if cap is None or (saa._memory_of(a)[2] or 99999.0) <= cap + 1e-9]
            )
            if not v_cands:
                assert vpick is None
            else:
                assert vpick is not None
                assert REQUIRED_PICK_KEYS.issubset(vpick.keys())
                if cap is not None:
                    assert vpick["gpu_vram_gib"] <= cap + 1e-9
                # Must have minimum KL among matching candidates of same (best) rank group
                best_grp = min(saa._arm_rank_group(a) for a in v_cands)
                same_grp = [a for a in v_cands if saa._arm_rank_group(a) == best_grp]
                min_kl = min(float(saa._primary_slice(a)["macro_all_kl"]) for a in same_grp)
                assert abs(vpick["macro_all_kl"] - round(min_kl, 6)) <= 1e-5
            if not t_cands:
                assert tpick is None
            else:
                assert tpick is not None
                assert REQUIRED_PICK_KEYS.issubset(tpick.keys())
                if cap is not None:
                    eff_mem = tpick["gpu_vram_gib"] if is_nvme else tpick["total_footprint_gib"]
                    assert eff_mem <= cap + 1e-9
                best_grp = min(saa._arm_rank_group(a) for a in t_cands)
                same_grp = [a for a in t_cands if saa._arm_rank_group(a) == best_grp]
                min_kl = min(float(saa._primary_slice(a)["macro_all_kl"]) for a in same_grp)
                assert abs(tpick["macro_all_kl"] - round(min_kl, 6)) <= 1e-5

        # Per-model static HTML & JSON files exist and pass hygiene
        page_html = (tmp_path / "models" / fk / "index.html").read_text(encoding="utf-8")
        _assert_hygiene(page_html, f"models/{fk}/index.html")
        assert "AC-AFC80809" in page_html
        assert f'href="../../?model={fk}"' in page_html
        assert f'<link rel="canonical" href="https://kindlingai.github.io/quantmark/models/{fk}/">' in page_html
        mdoc = json.loads((tmp_path / "api" / "v1" / "models" / f"{fk}.json").read_text(encoding="utf-8"))
        assert len(mdoc["arms"]) == len(fam_arms)

    # Compact best.json is drastically smaller than full leaderboard.json
    best_size = (tmp_path / "api" / "v1" / "best.json").stat().st_size
    lb_size = LIVE_LEADERBOARD_JSON.stat().st_size
    assert best_size < lb_size / 15, f"best.json ({best_size} B) should be much smaller than leaderboard.json ({lb_size} B)"


def test_quantmark_best_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = _synthetic_payload_with_quarantine()
    saa.generate_seo_and_agent_artifacts(payload, tmp_path, public=True)
    best_path = tmp_path / "api" / "v1" / "best.json"

    # 1. Exact VRAM query via unified CLI (`quantmark best --model qwen4 --vram 24 --json`)
    rc_code = cli_main.main(
        ["best", "--model", "qwen4", "--vram", "24", "--json", "--source", str(best_path)]
    )
    assert rc_code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["found"] is True
    assert out["model"] == "qwen4"
    assert out["pick"]["slug"] == "qwen4-exlr8-k5"
    assert out["pick"]["gpu_vram_gib"] <= 24.0

    # 2. Combined VRAM + total-gib + format filter (must respect total<=48 -> picks qwen4-gguf-q4!)
    rc_code = cli_main.main(
        [
            "best",
            "--model",
            "Qwen4-35B-A3B",
            "--vram",
            "24",
            "--total-gib",
            "48",
            "--format",
            "gguf",
            "--json",
            "--source",
            str(best_path),
        ]
    )
    assert rc_code == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["found"] is True
    assert out2["pick"]["slug"] == "qwen4-gguf-q4"
    assert out2["pick"]["format"] == "gguf"
    assert out2["pick"]["total_footprint_gib"] <= 48.0

    # 3. Impossible budget exits 1 with found=False
    rc_code = cli_main.main(
        ["best", "--model", "qwen4", "--vram", "4", "--json", "--source", str(best_path)]
    )
    assert rc_code == 1
    out3 = json.loads(capsys.readouterr().out)
    assert out3["found"] is False
    assert out3["pick"] is None

    # 4. List models works
    rc_code = cli_main.main(["best", "--list-models", "--json", "--source", str(best_path)])
    assert rc_code == 0
    out4 = json.loads(capsys.readouterr().out)
    assert {m["key"] for m in out4["models"]} == {"qwen4", "qwen38"}

    # 5. Human-readable (non-JSON) CLI output works and includes key pick facts
    rc_code = cli_main.main(
        ["best", "--model", "qwen4", "--vram", "24", "--top", "2", "--source", str(best_path)]
    )
    assert rc_code == 0
    human_out = capsys.readouterr().out
    assert "Qwen4-35B-A3B" in human_out
    assert "qwen4-exlr8-k5" in human_out
    assert "#1 " in human_out and "#2 " in human_out
    _assert_hygiene(human_out, "quantmark best stdout")

    # 6. Live URL fallback to local site/api/v1/best.json works when offline
    if (REPO_ROOT / "site" / "api" / "v1" / "best.json").is_file():
        rc_code = cli_main.main(["best", "--model", "qwen4", "--vram", "24", "--json"])
        assert rc_code == 0
        out5 = json.loads(capsys.readouterr().out)
        assert out5["found"] is True
        assert out5["pick"]["gpu_vram_gib"] <= 24.0


def test_build_leaderboard_auto_generates_seo_and_agent_files(tmp_path: Path) -> None:
    """End-to-end check that real public_receipts pass strict teacher gate with 0 quarantined arms, and synthetic divergence still fails closed."""
    receipts_dir = REPO_ROOT / "public_receipts"
    subs_dir = REPO_ROOT / "submissions"
    if not receipts_dir.is_dir():
        pytest.skip("public_receipts directory not present")

    # Strict default mode (quarantine_divergent_teachers=False) MUST pass cleanly on live public_receipts/ (0 quarantined!)
    out_dir = tmp_path / "built_site"
    payload = bl.build_leaderboard(
        results_dir=receipts_dir,
        submissions_dir=subs_dir if subs_dir.is_dir() else None,
        out_dir=out_dir,
        public=True,
        skip_cards=True,
        validate_invariants=True,
        quarantine_divergent_teachers=False,
    )
    assert payload["arms_count"] >= 260
    assert payload["quarantined_arms"] == [], f"Expected 0 quarantined arms, got: {payload['quarantined_arms']}"
    assert (out_dir / "robots.txt").is_file()
    assert (out_dir / "sitemap.xml").is_file()
    assert (out_dir / "llms.txt").is_file()
    assert (out_dir / "api" / "v1" / "best.json").is_file()
    best_doc = json.loads((out_dir / "api" / "v1" / "best.json").read_text(encoding="utf-8"))
    assert best_doc["models_count"] >= 8
    for fk in best_doc["models"]:
        assert (out_dir / "api" / "v1" / "models" / f"{fk}.json").is_file()
        assert (out_dir / "models" / fk / "index.html").is_file()
    idx_text = (out_dir / "index.html").read_text(encoding="utf-8")
    assert '<link rel="canonical" href="https://kindlingai.github.io/quantmark/">' in idx_text
    assert "<noscript>" in idx_text
    assert "For AI Agents" in idx_text
    assert "AC-AFC80809" in idx_text

    # Grumpy M1 regression: synthetic divergent fast_core-only arm MUST still fail closed in strict mode
    import shutil
    synth_dir = tmp_path / "synth_receipts"
    synth_dir.mkdir()
    for src_arm in sorted(receipts_dir.iterdir()):
        if not src_arm.is_dir() or not src_arm.name.startswith("ds41-"):
            continue
        dst_arm = synth_dir / src_arm.name
        if src_arm.name == "ds41-exlr8-bit285":
            shutil.copytree(src_arm, dst_arm)
            fc_p = dst_arm / "scores" / "fast_core.json"
            fc_d = json.loads(fc_p.read_text(encoding="utf-8"))
            rte = fc_d.get("row_teacher_entropy")
            if isinstance(rte, list) and rte:
                rte[0] = float(rte[0]) + 0.075
            elif isinstance(rte, dict) and rte:
                k0 = next(iter(rte))
                rte[k0] = float(rte[k0]) + 0.075
            fc_p.write_text(json.dumps(fc_d, indent=2), encoding="utf-8")
        else:
            dst_arm.symlink_to(src_arm)
    with pytest.raises(ValueError, match="TEACHER CONSISTENCY GATE FAILED") as exc_info:
        bl.build_leaderboard(
            results_dir=synth_dir,
            out_dir=tmp_path / "strict_fail",
            public=True,
            skip_cards=True,
            validate_invariants=True,
            quarantine_divergent_teachers=False,
        )
    assert "ds41-exlr8-bit285" in str(exc_info.value)


def test_playwright_index_and_model_page_zero_errors_zero_404s(tmp_path: Path) -> None:
    """Headless Playwright check on index.html (?model=glm53) and models/qwen4/index.html with analytics aborted."""
    sync_api = pytest.importorskip("playwright.sync_api")
    if not LIVE_LEADERBOARD_JSON.is_file():
        pytest.skip("site/data/leaderboard.json not present")

    payload = json.loads(LIVE_LEADERBOARD_JSON.read_text(encoding="utf-8"))
    has_pub_fitq = any(rc.is_allowed_public_fitq_repo(a.get("hf_repo")) for a in payload.get("arms") or [])
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "leaderboard.json").write_text(
        LIVE_LEADERBOARD_JSON.read_text(encoding="utf-8"), encoding="utf-8"
    )
    bl.copy_brand_assets(tmp_path, public=True)
    (tmp_path / "index.html").write_text(
        saa.enhance_index_html(bl.build_index_html(public=True), payload, public=True), encoding="utf-8"
    )
    (tmp_path / "about.html").write_text(
        saa.enhance_about_html(bl.build_about_html(public=True), payload, public=True), encoding="utf-8"
    )
    saa.generate_seo_and_agent_artifacts(payload, tmp_path, public=True, allow_public_fitq=has_pub_fitq)

    class _Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(tmp_path)))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with sync_api.sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                # Never pollute live AC-AFC80809 analytics during automated checks
                page.route("**/analytics.adaptdigitalsolutions.com/**", lambda r: r.abort())
                # Stub Google Fonts so offline tests stay fast and crisp
                page.route("**/fonts.googleapis.com/**", lambda r: r.abort())
                page.route("**/fonts.gstatic.com/**", lambda r: r.abort())

                console_errs: list[str] = []
                page_errs: list[str] = []
                local_404s: list[str] = []
                local_failed: list[str] = []

                def _on_console(msg: Any) -> None:
                    if msg.type == "error":
                        loc_url = str((msg.location or {}).get("url") or "")
                        if (
                            "analytics.adaptdigitalsolutions.com" in loc_url
                            or "fonts.googleapis.com" in loc_url
                            or "fonts.gstatic.com" in loc_url
                        ):
                            return
                        console_errs.append(f"{msg.text} ({loc_url})")

                page.on("console", _on_console)
                page.on("pageerror", lambda exc: page_errs.append(str(exc)))
                page.on(
                    "response",
                    lambda resp: local_404s.append(f"{resp.status} {resp.url}")
                    if resp.url.startswith(f"http://127.0.0.1:{port}") and resp.status >= 400
                    else None,
                )
                page.on(
                    "requestfailed",
                    lambda req: local_failed.append(f"{req.url}: {req.failure}")
                    if req.url.startswith(f"http://127.0.0.1:{port}")
                    else None,
                )

                # 1. Visit static model page and click "Open Interactive Chart"
                page.goto(f"http://127.0.0.1:{port}/models/glm53/index.html", wait_until="networkidle", timeout=20000)
                assert "Best GLM-5.3-Flash Quants" in page.title()
                cta_href = page.locator("a.btn-primary").get_attribute("href")
                assert cta_href == "../../?model=glm53"

                # 2. Follow link to /?model=glm53 and verify GLM-5.3-Flash is selected!
                page.goto(f"http://127.0.0.1:{port}/?model=glm53", wait_until="networkidle", timeout=20000)
                page.wait_for_selector("#hw-grouped-shell tr[data-slug], #table-body tr", timeout=10000)
                active_name = page.locator("#model-combo-name").inner_text()
                assert "GLM-5.3-Flash" in active_name, f"Expected GLM-5.3-Flash selected via ?model=glm53, got {active_name!r}"

                # 3. Verify about.html also loads with 0 local 404s (favicon fixed!)
                page.goto(f"http://127.0.0.1:{port}/about.html", wait_until="networkidle", timeout=20000)

                # 4. Mobile 375x667 overflow check on enhanced index.html + static model page
                page.set_viewport_size({"width": 375, "height": 667})
                for rel in ("index.html", "models/qwen4/index.html"):
                    page.goto(f"http://127.0.0.1:{port}/{rel}", wait_until="networkidle", timeout=20000)
                    dims = page.evaluate("() => ({sw: document.documentElement.scrollWidth, iw: window.innerWidth})")
                    assert dims["sw"] <= dims["iw"], f"Mobile 375px overflow on {rel}: {dims}"

                assert console_errs == [], f"Console errors: {console_errs}"
                assert page_errs == [], f"Page errors: {page_errs}"
                assert local_404s == [], f"Local 404/error responses: {local_404s}"
                assert local_failed == [], f"Local failed requests: {local_failed}"
            finally:
                browser.close()
    finally:
        srv.shutdown()
        srv.server_close()


def _minimal_clean_png_bytes() -> bytes:
    """Create a minimal valid, clean PNG byte stream passing `render_card.verify_clean_png_bytes`."""
    import struct
    import zlib

    def _chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = _chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
    iend = _chunk(b"IEND", b"")
    data = rc.PNG_SIG + ihdr + idat + iend
    assert rc.verify_clean_png_bytes(data) == []
    return data


def test_skip_cards_preserves_existing_active_pngs_and_card_paths(tmp_path: Path) -> None:
    """R2-M1 regression: build_leaderboard(..., skip_cards=True) preserves existing active PNG cards and card_path links."""
    from quant.kl_eval.test_card_and_leaderboard import _write_arm, _write_compare

    res = tmp_path / "results"
    _write_arm(res, "qwen4-arm-alpha", arm="qwen4-arm-alpha", macro_kl=0.055, effective_bpw=3.0, v1_fields=True)
    _write_arm(res, "qwen4-arm-beta", arm="qwen4-arm-beta", macro_kl=0.045, effective_bpw=3.5, v1_fields=True)
    _write_compare(
        res,
        "compare_qwen4_alpha_vs_beta.json",
        base_arm="qwen4-arm-alpha",
        cand_arm="qwen4-arm-beta",
        base_kl=0.055,
        cand_kl=0.045,
        include_v1_meta=True,
    )

    out_dir = tmp_path / "out"
    cards_dir = out_dir / "cards"
    cards_dir.mkdir(parents=True)
    valid_png = _minimal_clean_png_bytes()

    alpha_png = cards_dir / "qwen4-arm-alpha.png"
    diff_png = cards_dir / "diff-compare_qwen4_alpha_vs_beta.png"
    stale_png = cards_dir / "removed-stale-arm.png"
    alpha_png.write_bytes(valid_png)
    diff_png.write_bytes(valid_png)
    stale_png.write_bytes(valid_png)

    payload = bl.build_leaderboard(
        results_dir=res,
        out_dir=out_dir,
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
    )

    by_slug = {a["slug"]: a for a in payload["arms"]}
    # Existing verified-clean active arm PNG is preserved and linked
    assert alpha_png.is_file()
    assert by_slug["qwen4-arm-alpha"]["card_path"] == "./cards/qwen4-arm-alpha.png"
    # Active arm without an existing PNG does NOT fabricate a broken card_path
    assert by_slug["qwen4-arm-beta"]["card_path"] == ""
    # Existing verified-clean active H2H diff PNG is preserved and linked
    assert diff_png.is_file()
    assert len(payload["paired_diffs"]) == 1
    assert payload["paired_diffs"][0]["card_path"] == "./cards/diff-compare_qwen4_alpha_vs_beta.png"
    # Non-active / stale PNG is cleaned up
    assert not stale_png.exists()


def test_static_seo_method_disclosure_dual_frontier_badges_and_cli_vram_cap(tmp_path: Path) -> None:
    """R2-M2 + m1 + m2 regression: Top-K lower-bound disclosure, explicit VRAM/Total Frontier badges, rank fields, and model VRAM tier CLI."""
    payload = _synthetic_payload_with_quarantine()
    # Add a large model whose smallest fit is 128 GiB to verify .cli-box picks --vram 128 instead of --vram 24
    payload["models"].append(
        {
            "key": "ds41",
            "display_name": "DeepSeek-V4.1-Flash-1214",
            "short_name": "DS-V4.1-Flash",
            "teacher_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "teacher_precision": "Native FP8/FP4 (BF16 compute)",
            "arch_summary": "Big MoE",
            "explainer": "Exact KL against DeepSeek-V4.1-Flash-1214.",
            "status": "active",
            "arms_count": 1,
        }
    )
    payload["arms"].append(
        {
            "slug": "ds41-unsloth-q2",
            "arm": "ds41-unsloth-q2",
            "family_key": "ds41",
            "family_display": "DeepSeek-V4.1-Flash-1214",
            "display_label": "DS41 Unsloth (UD-Q2_K_XL)",
            "provider": "Unsloth",
            "format": "gguf",
            "format_label": "GGUF",
            "gpu_vram_gib": 109.4,
            "ram_offload_gib": 150.0,
            "total_footprint_gib": 259.4,
            "effective_bpw": 2.9,
            "trust_tier": "verified",
            "scoring_mode": "exact_full_vocab",
            "is_primary_ranked": True,
            "is_full_10_domain": True,
            "has_full": True,
            "hf_repo": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
            "revision": "ffff666677",
            "hf_direct_url": "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
            "full": {
                "macro_all_kl": 0.055,
                "fidelity_pct": 94.65,
                "benchmax_status": "OK",
                "is_pareto_vram": True,
                "is_pareto_total": True,
                "use_case_pills": [],
            },
        }
    )

    best_doc = saa.generate_seo_and_agent_artifacts(payload, tmp_path, public=True)

    # 1. _compact_pick includes has_full, is_full_10_domain, is_primary_ranked and _pick_rank_key respects all 4 groups
    q4_model = json.loads((tmp_path / "api" / "v1" / "models" / "qwen4.json").read_text(encoding="utf-8"))
    by_slug = {a["slug"]: a for a in q4_model["arms"]}
    assert by_slug["qwen4-exlr8-k5"]["has_full"] is True
    assert by_slug["qwen4-exlr8-k5"]["is_full_10_domain"] is True
    assert by_slug["qwen4-exlr8-k5"]["is_primary_ranked"] is True
    assert by_slug["qwen4-comm-exl3"]["has_full"] is False
    assert by_slug["qwen4-comm-exl3"]["is_full_10_domain"] is False
    assert by_slug["qwen4-comm-exl3"]["is_primary_ranked"] is False
    # Verify fast-only exact arm (group 1) ranks behind full 10-domain exact arm (group 0)
    # and partial exact arm (both is_full_10_domain=False & is_primary_ranked=False -> group 2) ranks ahead of top-K (group 3)
    full_pick = dict(by_slug["qwen4-exlr8-k5"], macro_all_kl=0.050)
    fast_pick = dict(by_slug["qwen4-exlr8-k5"], slug="qwen4-fast-only", macro_all_kl=0.010, has_full=False)
    part_pick = dict(
        by_slug["qwen4-exlr8-k5"],
        slug="qwen4-partial",
        macro_all_kl=0.005,
        is_full_10_domain=False,
        is_primary_ranked=False,
    )
    comm_pick = dict(by_slug["qwen4-comm-exl3"], macro_all_kl=0.001)
    ranked = sorted([comm_pick, part_pick, fast_pick, full_pick], key=saa._pick_rank_key)
    assert [p["slug"] for p in ranked] == ["qwen4-exlr8-k5", "qwen4-fast-only", "qwen4-partial", "qwen4-comm-exl3"]

    # 2. qwen4 page (mixed 3 verified exact + 1 community top-K LB) explicitly discloses top-K lower bounds
    q4_html = (tmp_path / "models" / "qwen4" / "index.html").read_text(encoding="utf-8")
    assert "3 verified exact full-vocabulary KL + 1 community top-K lower-bound" in q4_html
    assert "Compare 4 Qwen4-35B-A3B quantizations on exact full-vocabulary KL" not in q4_html
    assert "Top-K Lower Bound" in q4_html
    assert "Exact Full-Vocab" in q4_html
    assert "Community Top-K LB" in q4_html
    assert "KL_lower_bound &lt;= KL_exact" in q4_html
    q4_ld = _extract_json_ld_blocks(q4_html)[0]
    assert "community top-K lower-bound" in q4_ld["description"]
    assert "Community Top-K KL Lower Bound" in q4_ld["variableMeasured"]

    # 3. Explicit VRAM Frontier vs Total Frontier badges (no generic "Frontier"!)
    assert "&#9670; Frontier</span>" not in q4_html
    assert "&#9670; VRAM Frontier</span>" in q4_html
    assert "&#9670; Total Frontier</span>" in q4_html
    # qwen4-gguf-q4 has is_pareto_vram=False, is_pareto_total=True -> MUST show Total Frontier only!
    q4_row_m = re.search(r"<tr>(?:(?!</tr>).)*?qwen4-gguf-q4(?:(?!</tr>).)*?</tr>", q4_html, flags=re.DOTALL)
    assert q4_row_m is not None
    assert "Total Frontier" in q4_row_m.group(0)
    assert "VRAM Frontier" not in q4_row_m.group(0)

    # 4. .cli-box uses each model's smallest non-null finite VRAM tier cap (not hardcoded 24)
    assert "quantmark best --model qwen4 --vram 12 --json" in q4_html
    ds41_html = (tmp_path / "models" / "ds41" / "index.html").read_text(encoding="utf-8")
    assert "quantmark best --model ds41 --vram 128 --json" in ds41_html
    assert "--vram 24" not in ds41_html
    assert best_doc["models"]["ds41"]["best_by_vram_tier"]["128gb"]["slug"] == "ds41-unsloth-q2"


def test_cli_best_fail_closed_without_sibling_and_rejects_non_finite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R2-M3 + minor regression: fail closed when sibling model JSON is missing during arbitrary filters/--top, and reject NaN/inf/<=0."""
    payload = _synthetic_payload_with_quarantine()
    saa.generate_seo_and_agent_artifacts(payload, tmp_path, public=True)
    best_path = tmp_path / "api" / "v1" / "best.json"
    sib_path = tmp_path / "api" / "v1" / "models" / "qwen4.json"
    assert sib_path.is_file()

    # Delete sibling models/qwen4.json to simulate unfetchable/missing per-model dataset
    sib_path.unlink()

    # 1. Exact precomputed summary lookups still work cleanly without sibling
    for argv, exp_slug in (
        (["best", "--model", "qwen4", "--vram", "24", "--json", "--source", str(best_path)], "qwen4-exlr8-k5"),
        (["best", "--model", "qwen4", "--total-gib", "48", "--json", "--source", str(best_path)], "qwen4-gguf-q4"),
        (["best", "--model", "qwen4", "--format", "gguf", "--json", "--source", str(best_path)], "qwen4-gguf-q4"),
        (["best", "--model", "qwen4", "--json", "--source", str(best_path)], "qwen4-exlr8-k5"),
    ):
        code = cli_main.main(argv)
        assert code == 0, f"Exact summary lookup failed for {argv}"
        out = json.loads(capsys.readouterr().out)
        assert out["found"] is True and out["pick"]["slug"] == exp_slug

    # 2. Arbitrary filters / combined filters / --top > 1 MUST FAIL CLOSED (exit 2, never silent partial list!)
    for bad_argv in (
        ["best", "--model", "qwen4", "--vram", "18", "--format", "gguf", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--vram", "24", "--format", "gguf", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--vram", "20", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--vram", "24", "--total-gib", "48", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--vram", "24", "--top", "2", "--json", "--source", str(best_path)],
    ):
        code = cli_main.main(bad_argv)
        assert code == 2, f"Expected fail-closed exit 2 without sibling for {bad_argv}, got {code}"
        raw = capsys.readouterr().out
        parsed = json.loads(raw)
        assert parsed["found"] is False and "unavailable" in parsed["error"].lower()

    # 3. Non-finite / non-positive --vram, --total-gib, --top rejected cleanly with exit 2 and valid strict JSON
    for invalid_argv in (
        ["best", "--model", "qwen4", "--vram", "nan", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--vram", "inf", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--vram=-inf", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--vram", "0", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--vram=-12", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--total-gib", "nan", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--total-gib", "inf", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--total-gib=-inf", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--total-gib", "0", "--json", "--source", str(best_path)],
        ["best", "--model", "qwen4", "--top", "0", "--json", "--source", str(best_path)],
    ):
        code = cli_main.main(invalid_argv)
        assert code == 2, f"Expected exit 2 for invalid args {invalid_argv}, got {code}"
        raw = capsys.readouterr().out
        assert "NaN" not in raw and "Infinity" not in raw
        parsed = json.loads(raw)
        assert parsed["found"] is False and "error" in parsed

    # 4. Grumpy m3: --model "" / whitespace / omitted with --json emits strict JSON error + exit 2 (NOT plain ap.error)
    for empty_model_argv in (
        ["best", "--model", "", "--json", "--source", str(best_path)],
        ["best", "--model", "   ", "--json", "--source", str(best_path)],
        ["best", "--json", "--source", str(best_path)],
    ):
        code = cli_main.main(empty_model_argv)
        assert code == 2, f"Expected exit 2 for {empty_model_argv}, got {code}"
        captured = capsys.readouterr()
        parsed = json.loads(captured.out)
        assert parsed["found"] is False and "--model" in parsed["error"]


def test_r4_m1_fail_closed_missing_or_empty_results_preserves_populated_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R4-M1 regression: missing or empty --results-dir fails closed BEFORE any PNG/JSON/HTML cleanup or writes."""
    # Create a populated site directory with cards/*.png, data/leaderboard.json, api/v1/models/*.json, models/*/index.html
    pop_dir = tmp_path / "populated_site"
    payload = _synthetic_payload_with_quarantine()
    (pop_dir / "data").mkdir(parents=True)
    lb_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    (pop_dir / "data" / "leaderboard.json").write_bytes(lb_bytes)
    cards_dir = pop_dir / "cards"
    cards_dir.mkdir(parents=True)
    png_stub = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16 + b"IEND\xaeB`\x82"
    for slug in ("qwen4-exlr8-k5", "qwen4-gguf-q4", "ds41-unsloth-q4"):
        (cards_dir / f"{slug}.png").write_bytes(png_stub)
    saa.generate_seo_and_agent_artifacts(payload, pop_dir, public=True)

    def _snapshot(root: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before = _snapshot(pop_dir)
    assert len(list(cards_dir.glob("*.png"))) == 3
    assert len(list((pop_dir / "api" / "v1" / "models").glob("*.json"))) == 2
    assert (pop_dir / "models" / "qwen4" / "index.html").is_file()
    assert (pop_dir / "models" / "qwen38" / "index.html").is_file()

    # 1. Missing --results-dir via CLI `__main__.main(["leaderboard", ...])` -> exit 2, ZERO deletions/edits
    missing_dir = tmp_path / "does_not_exist_results"
    rc_missing = cli_main.main(
        ["leaderboard", "--public", "--results-dir", str(missing_dir), "--out-dir", str(pop_dir), "--skip-cards"]
    )
    assert rc_missing == 2
    assert "does not exist" in capsys.readouterr().err.lower()
    assert _snapshot(pop_dir) == before

    # 2. Existing EMPTY --results-dir via CLI -> exit 2, ZERO deletions/edits
    empty_dir = tmp_path / "empty_results"
    empty_dir.mkdir()
    rc_empty = cli_main.main(
        ["leaderboard", "--public", "--results-dir", str(empty_dir), "--out-dir", str(pop_dir), "--skip-cards"]
    )
    assert rc_empty == 2
    assert "0 active arms" in capsys.readouterr().err
    assert _snapshot(pop_dir) == before

    # 3. Direct API calls raise FileNotFoundError / ValueError (even with allow_empty=True on populated out_dir!)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        bl.build_leaderboard(missing_dir, pop_dir, public=True, skip_cards=True)
    with pytest.raises(ValueError, match="populated output directory"):
        bl.build_leaderboard(empty_dir, pop_dir, public=True, skip_cards=True)
    with pytest.raises(ValueError, match="populated output directory"):
        bl.build_leaderboard(empty_dir, pop_dir, public=True, skip_cards=True, allow_empty=True)
    assert _snapshot(pop_dir) == before

    # 4. Direct SEO generator refuses to wipe populated model JSON/HTML dirs on empty payload
    with pytest.raises(ValueError, match="Refusing to wipe"):
        saa.generate_seo_and_agent_artifacts({"arms": [], "models": []}, pop_dir, public=True)
    assert _snapshot(pop_dir) == before

    # 5. Invariant validator rejects empty payload
    empty_errs = bl.validate_leaderboard_invariants({"arms": []})
    assert any("0 active arms" in e for e in empty_errs)

    # 6. R5 Astra M1 regression: valid --submissions-dir MUST NOT bypass missing/empty --results-dir!
    subs_dir = REPO_ROOT / "submissions"
    if subs_dir.is_dir():
        # (a) Explicit nonexistent --results-dir + valid --submissions-dir -> exit 2, 0 mutations (even on fresh OR populated out_dir!)
        rc_exp_pop = cli_main.main(
            [
                "leaderboard",
                "--public",
                "--out-dir",
                str(pop_dir),
                "--skip-cards",
                "--results-dir",
                str(missing_dir),
                "--submissions-dir",
                str(subs_dir),
            ]
        )
        assert rc_exp_pop == 2
        assert "does not exist" in capsys.readouterr().err.lower()
        assert _snapshot(pop_dir) == before

        fresh_never = tmp_path / "fresh_never_created"
        rc_exp_fresh = cli_main.main(
            [
                "leaderboard",
                "--public",
                "--out-dir",
                str(fresh_never),
                "--skip-cards",
                "--results-dir",
                str(missing_dir),
                "--submissions-dir",
                str(subs_dir),
            ]
        )
        assert rc_exp_fresh == 2
        assert "does not exist" in capsys.readouterr().err.lower()
        assert not fresh_never.exists()

        # (b) Absent default results/ + valid --submissions-dir against populated site -> exit 2, 0 mutations
        orig_default_res = bl.DEFAULT_RESULTS_DIR
        try:
            bl.DEFAULT_RESULTS_DIR = missing_dir
            rc_def_pop = cli_main.main(
                [
                    "leaderboard",
                    "--public",
                    "--out-dir",
                    str(pop_dir),
                    "--skip-cards",
                    "--submissions-dir",
                    str(subs_dir),
                ]
            )
            assert rc_def_pop == 2
            assert "refusing to overwrite" in capsys.readouterr().err.lower()
            assert _snapshot(pop_dir) == before

            # (c) Existing EMPTY --results-dir + valid --submissions-dir against populated site -> exit 2, 0 mutations
            rc_empty_subs = cli_main.main(
                [
                    "leaderboard",
                    "--public",
                    "--out-dir",
                    str(pop_dir),
                    "--skip-cards",
                    "--results-dir",
                    str(empty_dir),
                    "--submissions-dir",
                    str(subs_dir),
                ]
            )
            assert rc_empty_subs == 2
            assert "0 local results arms" in capsys.readouterr().err.lower()
            assert _snapshot(pop_dir) == before

            # (d) Fresh submission-only build into an empty out_dir (default absent results/) STILL succeeds cleanly!
            fresh_sub_only = tmp_path / "fresh_sub_only"
            rc_fresh_ok = cli_main.main(
                [
                    "leaderboard",
                    "--public",
                    "--out-dir",
                    str(fresh_sub_only),
                    "--skip-cards",
                    "--submissions-dir",
                    str(subs_dir),
                ]
            )
            assert rc_fresh_ok == 0
            _ = capsys.readouterr()
            fresh_lb = json.loads((fresh_sub_only / "data" / "leaderboard.json").read_text(encoding="utf-8"))
            # Every checked-in submission becomes an arm here (no verified receipts to supersede it)
            n_subs = len(list((Path(__file__).resolve().parents[2] / "submissions").rglob("*.json")))
            assert fresh_lb["arms_count"] == n_subs >= 14
        finally:
            bl.DEFAULT_RESULTS_DIR = orig_default_res


def test_r4_grumpy_m1_teacher_gate_and_invariants_on_fast_core_local_arms(tmp_path: Path) -> None:
    """Grumpy M1 regression: fast_core-only local results_dir arms (trust_tier='community') enforce teacher consistency."""
    from quant.kl_eval.test_qm_hardening_gates import _write_hardened_arm

    res = tmp_path / "fast_only_receipts"
    canon_te = [round(0.95 + 0.02 * i, 6) for i in range(20)]
    div_te = [v + 0.05 for v in canon_te]

    def _make_fast_only(slug: str, kl: float, vram: float, tes: list[float]) -> None:
        adir = _write_hardened_arm(
            res, slug, family="ds41", fmt="gguf", provider="unsloth",
            macro_kl=kl, gpu_vram_gib=vram, ram_offload_gib=188.0, teacher_entropies=tes,
        )
        # Convert to fast_core-only without Benchmax (same shape as public_receipts/ -> load_arm_record sets trust_tier="community")
        (adir / "scores" / "full_release.json").unlink()
        sp = adir / "scores" / "summary.json"
        sm = json.loads(sp.read_text(encoding="utf-8"))
        sm.pop("full_release", None)
        sm["fast_core"].pop("benchmax_alarm", None)
        sm["fast_core"]["benchmax_status"] = "N/A"
        sp.write_text(json.dumps(sm), encoding="utf-8")
        mp = adir / "run_meta.json"
        rm = json.loads(mp.read_text(encoding="utf-8"))
        rm.pop("trust_tier", None)
        mp.write_text(json.dumps(rm), encoding="utf-8")

    _make_fast_only("ds41-fast-a", 0.020, 240.0, canon_te)
    _make_fast_only("ds41-fast-b", 0.030, 210.0, canon_te)
    _make_fast_only("ds41-fast-bad", 0.040, 180.0, div_te)

    # Confirm load_arm_record assigns trust_tier="community" on fast_core-only receipts
    assert bl.load_arm_record(res / "ds41-fast-bad", public=True)["trust_tier"] == "community"

    # Strict mode MUST fail closed even though all 3 arms have trust_tier="community"
    with pytest.raises(ValueError, match="TEACHER CONSISTENCY GATE FAILED") as exc_info:
        bl.build_leaderboard(res, tmp_path / "strict_out", public=True, skip_cards=True, assets_src=tmp_path / "none")
    assert "ds41-fast-bad" in str(exc_info.value)

    # Quarantine mode isolates ds41-fast-bad, records teacher_entropy_max_diff on survivors, and passes invariants
    pay = bl.build_leaderboard(
        res,
        tmp_path / "q_out",
        public=True,
        skip_cards=True,
        assets_src=tmp_path / "none",
        quarantine_divergent_teachers=True,
        validate_invariants=True,
    )
    assert [q["slug"] for q in pay["quarantined_arms"]] == ["ds41-fast-bad"]
    assert len(pay["arms"]) == 2
    assert all(a.get("teacher_entropy_max_diff") == 0.0 for a in pay["arms"])

    # validate_leaderboard_invariants MUST catch divergent OR missing teacher_entropy_max_diff on fast_core-only local arms
    bad_div = json.loads(json.dumps(pay))
    bad_div["arms"][0]["teacher_entropy_max_diff"] = 0.073669
    assert any("Teacher entropy divergence gate failed" in e for e in bl.validate_leaderboard_invariants(bad_div))

    bad_miss = json.loads(json.dumps(pay))
    bad_miss["arms"][0].pop("teacher_entropy_max_diff", None)
    assert any("Missing teacher_entropy_max_diff" in e for e in bl.validate_leaderboard_invariants(bad_miss))


def test_r4_m2_rank_group_parity_between_leaderboard_and_seo_agents() -> None:
    """Astra m2 regression: partial exact arm (is_full_10_domain=False & is_primary_ranked=False) gets group 2 everywhere."""
    arms = [
        {"slug": "exact-full", "scoring_mode": "exact_full_vocab", "is_full_10_domain": True, "is_primary_ranked": True, "has_full": True, "macro_all_kl": 0.05},
        {"slug": "exact-fast", "scoring_mode": "exact_full_vocab", "is_full_10_domain": True, "is_primary_ranked": True, "has_full": False, "macro_all_kl": 0.02},
        {"slug": "exact-partial", "scoring_mode": "exact_full_vocab", "is_full_10_domain": False, "is_primary_ranked": False, "has_full": False, "macro_all_kl": 0.005},
        {"slug": "topk-lb", "scoring_mode": "topk_lower_bound", "is_full_10_domain": False, "is_primary_ranked": False, "has_full": False, "macro_all_kl": 0.001},
    ]
    expected_groups = [0, 1, 2, 3]
    for arm, exp_g in zip(arms, expected_groups):
        assert bl._rank_group_for_arm(arm) == exp_g
        assert saa._arm_rank_group(arm) == exp_g
        assert saa._pick_rank_key(arm)[0] == exp_g
    ordered = sorted(reversed(arms), key=saa._pick_rank_key)
    assert [a["slug"] for a in ordered] == ["exact-full", "exact-fast", "exact-partial", "topk-lb"]


def test_muse_glimmer_30b_aliases_and_int4_format() -> None:
    """Muse-Glimmer-1.5-30B aliases and INT4 format normalize cleanly in SEO + agent CLI."""
    for alias in ("muse-glimmer-30b", "muse_glimmer_30b", "muse-glimmer-1.5-30b", "muse-glimmer", "muse_glimmer"):
        assert saa._MODEL_ALIASES[alias] == "muse-glimmer-30b"
    assert "muse" not in saa._MODEL_ALIASES
    assert saa._normalize_format_query("int4") == "int4"
    assert saa._normalize_format_query("INT4") == "int4"
    assert saa._canonical_format({"format": "int4", "format_label": "INT4"}) == "int4"
