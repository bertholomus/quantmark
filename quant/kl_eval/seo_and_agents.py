#!/usr/bin/env python3
"""QuantMark SEO + Agent Discovery Layer generator and `quantmark best` CLI.

Generates static, crawlable SEO assets and compact machine-readable agent APIs
directly from a QuantMark `leaderboard.json` payload on every leaderboard build:
  - `robots.txt`
  - `sitemap.xml`
  - `llms.txt`
  - `api/v1/best.json`
  - `api/v1/models/<family>.json`
  - `models/<family>/index.html` (static crawlable per-model landing pages)
  - `<link rel="canonical">`, JSON-LD (`WebSite` + `Dataset`), `<noscript>` summary,
    `?model=<family>` URL query support, and footer agent links for `index.html` / `about.html`

Also implements `quantmark best` CLI for 1-command quant selection by model, VRAM,
total memory footprint, and format.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

if __package__:
    from . import render_card as rc
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import render_card as rc


SITE_BASE_URL = "https://kindlingai.github.io/quantmark"
DEFAULT_LIVE_BEST_URL = f"{SITE_BASE_URL}/api/v1/best.json"
DEFAULT_LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"
OG_IMAGE_URL = f"{SITE_BASE_URL}/assets/og-quantmark.png"
REPO_URL = "https://github.com/kindlingai/quantmark"
ANALYTICS_ID = "AC-AFC80809"

VRAM_TIERS: tuple[tuple[str, float | None], ...] = (
    ("8gb", 8.0),
    ("12gb", 12.0),
    ("16gb", 16.0),
    ("24gb", 24.0),
    ("32gb", 32.0),
    ("48gb", 48.0),
    ("64gb", 64.0),
    ("96gb", 96.0),
    ("128gb", 128.0),
    ("256gb", 256.0),
    ("unbounded", None),
)

USE_CASE_KEYS: tuple[str, ...] = ("code", "agent", "long", "reason", "prose")

_QUARANTINED_STATUSES = frozenset({"quarantined", "quarantine", "excluded", "invalid", "retracted"})
_PRIVATE_VISIBILITIES = frozenset({"private", "internal", "hidden", "quarantined"})

_MODEL_ALIASES: dict[str, str] = {
    "qwen4": "qwen4",
    "qwen4-35b": "qwen4",
    "qwen4-35b-a3b": "qwen4",
    "glm53": "glm53",
    "glm-5.3-flash": "glm53",
    "glm53-flash": "glm53",
    "glm54": "glm54",
    "glm-5.4": "glm54",
    "glm5.4": "glm54",
    "glm_5.4": "glm54",
    "glm-5.4-bf16": "glm54",
    "qwen38": "qwen38",
    "qwen3.8": "qwen38",
    "qwen3.8-27b": "qwen38",
    "mistral5-nano": "mistral5-nano",
    "mistral-5-nano": "mistral5-nano",
    "mistral-5-nano-95b": "mistral5-nano",
    "nemochonk-nano": "mistral5-nano",
    "gemma4-26b": "gemma4-26b",
    "gemma-4-26b": "gemma4-26b",
    "gemma-4-26b-a4b": "gemma4-26b",
    "gemma4-31b": "gemma4-31b",
    "gemma-4-31b": "gemma4-31b",
    "muse-glimmer-30b": "muse-glimmer-30b",
    "muse_glimmer_30b": "muse-glimmer-30b",
    "muse-glimmer-1.5-30b": "muse-glimmer-30b",
    "muse-glimmer": "muse-glimmer-30b",
    "muse_glimmer": "muse-glimmer-30b",
    "ds41": "ds41",
    "ds4.1": "ds41",
    "deepseek-v4.1-flash": "ds41",
    "deepseek-v4.1-flash-1214": "ds41",
}

_FORMAT_ALIASES: dict[str, str] = {
    "exlr8-v2": "exlr8",
    "exlr8_v2": "exlr8",
    "exlr8": "exlr8",
    "gguf": "gguf",
    "fitq": "fitq",
    "fitq2": "fitq2",
    "fitq-2": "fitq2",
    "fitq2.0": "fitq2",
    "exl3": "exl3",
    "mlx": "mlx",
    "fp8": "fp8",
    "fp8-fp4": "fp8-fp4",
    "fp8/fp4": "fp8-fp4",
    "fp8-mxfp4": "fp8-mxfp4",
    "fp8+mxfp4": "fp8-mxfp4",
    "bf16": "bf16",
    "nvfp4": "nvfp4",
    "int4": "int4",
    "int8": "int8",
    "lamq": "lamq",
}

_ANALYTICS_SNIPPET = """<!-- Analytics Tracking Code -->
<script>
(function(w,d,s,u,t){w['AnalyticsObject']=t;w[t]=w[t]||function(){
(w[t].q=w[t].q||[]).push(arguments)};w[t].l=1*new Date();
var f=d.getElementsByTagName(s)[0],j=d.createElement(s);
j.async=1;j.src=u;f.parentNode.insertBefore(j,f);
})(window,document,'script','https://analytics.adaptdigitalsolutions.com/tracker.js','ac');
ac('init', 'AC-AFC80809');
ac('trackPageview');
</script>"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _safe_json_ld(obj: Any) -> str:
    """Serialize JSON-LD safely for embedding inside HTML <script> tags."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _primary_slice(arm: dict[str, Any]) -> dict[str, Any] | None:
    full = arm.get("full")
    if isinstance(full, dict) and _finite_float(full.get("macro_all_kl")) is not None:
        return full
    fast = arm.get("fast")
    if isinstance(fast, dict) and _finite_float(fast.get("macro_all_kl")) is not None:
        return fast
    return None


def _canonical_format(arm: dict[str, Any]) -> str:
    lbl = str(arm.get("format_label") or "").strip().lower()
    raw = str(arm.get("format") or "").strip().lower()
    cand = lbl or raw
    if not cand:
        return "unknown"
    return _FORMAT_ALIASES.get(cand, cand)


def _normalize_format_query(fmt: str | None) -> str:
    s = str(fmt or "any").strip().lower()
    if not s or s in ("any", "all", "*"):
        return "any"
    return _FORMAT_ALIASES.get(s, s)


def _memory_of(arm: dict[str, Any]) -> tuple[float | None, float, float | None]:
    disk = _finite_float(arm.get("disk_size_gib"))
    vram = _finite_float(arm.get("gpu_vram_gib"))
    if vram is None:
        vram = disk
    ram_raw = _finite_float(arm.get("ram_offload_gib"))
    ram = max(0.0, ram_raw) if ram_raw is not None else 0.0
    total = _finite_float(arm.get("total_footprint_gib"))
    if total is None and vram is not None:
        total = vram + ram
    return vram, ram, total


def _collect_quarantined_slugs(payload: dict[str, Any]) -> set[str]:
    q: set[str] = set()
    for entry in payload.get("quarantined_arms") or []:
        if isinstance(entry, str):
            q.add(entry.strip())
        elif isinstance(entry, dict):
            for k in ("slug", "arm"):
                v = str(entry.get(k) or "").strip()
                if v:
                    q.add(v)
    for m in payload.get("models") or []:
        if not isinstance(m, dict):
            continue
        for entry in m.get("quarantined_arms") or []:
            if isinstance(entry, str):
                q.add(entry.strip())
            elif isinstance(entry, dict):
                for k in ("slug", "arm"):
                    v = str(entry.get(k) or "").strip()
                    if v:
                        q.add(v)
    q.discard("")
    return q


def is_quarantined_arm(arm: dict[str, Any], quarantined_slugs: set[str] | None = None) -> bool:
    """Return True if an arm is quarantined, private, or excluded from recommendations."""
    qset = quarantined_slugs or set()
    slug = str(arm.get("slug") or "").strip()
    arm_id = str(arm.get("arm") or "").strip()
    if (slug and slug in qset) or (arm_id and arm_id in qset):
        return True
    if arm.get("quarantined") is True or arm.get("is_quarantined") is True:
        return True
    if arm.get("excluded") is True or arm.get("is_private") is True:
        return True
    if arm.get("quarantine") or arm.get("quarantine_reason"):
        return True
    st = str(arm.get("status") or "").strip().lower()
    if st in _QUARANTINED_STATUSES:
        return True
    vis = str(arm.get("visibility") or "").strip().lower()
    if vis in _PRIVATE_VISIBILITIES:
        return True
    blk = _primary_slice(arm)
    if blk is not None:
        bm = str(blk.get("benchmax_status") or "").strip().upper()
        if bm in ("QUARANTINED", "QUARANTINE"):
            return True
    return False


def _arm_rank_group(arm: dict[str, Any]) -> int:
    """Match build_leaderboard._rank_group_for_arm: exact 10-domain full (0) > fast (1) > partial (2) > top-K (3)."""
    mode = str(arm.get("scoring_mode") or "exact_full_vocab").strip().lower()
    if mode != "exact_full_vocab":
        return 3
    if arm.get("is_full_10_domain") is False or arm.get("is_primary_ranked") is False:
        return 2
    if arm.get("has_full") is True or isinstance(arm.get("full"), dict):
        return 0
    return 1


def _pick_rank_key(pick: dict[str, Any]) -> tuple[int, float, float, float, str]:
    if "_rank_group" in pick and isinstance(pick["_rank_group"], int):
        grp = pick["_rank_group"]
    else:
        mode = str(pick.get("scoring_mode") or "exact_full_vocab").strip().lower()
        if mode != "exact_full_vocab":
            grp = 3
        elif pick.get("is_full_10_domain") is False or pick.get("is_primary_ranked") is False:
            grp = 2
        elif pick.get("has_full") is False:
            grp = 1
        else:
            grp = 0
    kl = _finite_float(pick.get("macro_all_kl"))
    vram = _finite_float(pick.get("gpu_vram_gib"))
    tot = _finite_float(pick.get("total_footprint_gib"))
    return (
        grp,
        kl if kl is not None else 999.0,
        vram if vram is not None else 99999.0,
        tot if tot is not None else 99999.0,
        str(pick.get("slug") or ""),
    )


def _extract_use_case_pills(blk: dict[str, Any]) -> dict[str, float]:
    raw_pills = blk.get("use_case_pills")
    out: dict[str, float] = {}
    if isinstance(raw_pills, dict):
        for k in USE_CASE_KEYS:
            v = raw_pills.get(k)
            if isinstance(v, dict):
                v = v.get("fidelity_pct")
            fv = _finite_float(v)
            if fv is not None:
                out[k] = round(fv, 2)
        return out
    if isinstance(raw_pills, list):
        by_k: dict[str, float] = {}
        for item in raw_pills:
            if not isinstance(item, dict):
                continue
            k = str(item.get("key") or "").strip().lower()
            fv = _finite_float(item.get("fidelity_pct"))
            if k in USE_CASE_KEYS and fv is not None:
                by_k[k] = round(fv, 2)
        for k in USE_CASE_KEYS:
            if k in by_k:
                out[k] = by_k[k]
    return out


def _compact_pick(arm: dict[str, Any], *, include_extra: bool = False) -> dict[str, Any]:
    blk = _primary_slice(arm) or {}
    vram, ram, total = _memory_of(arm)
    kl = _finite_float(blk.get("macro_all_kl"))
    fid = _finite_float(blk.get("fidelity_pct"))
    if fid is None and kl is not None:
        fid = round(100.0 * math.exp(-kl), 2)
    bpw = _finite_float(arm.get("effective_bpw"))
    if bpw is None:
        bpw = _finite_float(arm.get("bpw_for_plot"))
    hf_direct = str(arm.get("hf_direct_url") or arm.get("hf_repo_url") or "").strip()
    pick: dict[str, Any] = {
        "slug": str(arm.get("slug") or arm.get("arm") or ""),
        "display_label": str(arm.get("display_label") or arm.get("slug") or arm.get("arm") or ""),
        "provider": str(arm.get("provider") or ""),
        "format": _canonical_format(arm),
        "fidelity_pct": round(fid, 2) if fid is not None else None,
        "macro_all_kl": round(kl, 6) if kl is not None else None,
        "gpu_vram_gib": round(vram, 3) if vram is not None else None,
        "ram_offload_gib": round(ram, 3),
        "total_footprint_gib": round(total, 3) if total is not None else None,
        "effective_bpw": round(bpw, 3) if bpw is not None else None,
        "benchmax_status": str(blk.get("benchmax_status") or "N/A"),
        "trust_tier": str(arm.get("trust_tier") or "verified"),
        "hf_repo": str(arm.get("hf_repo") or ""),
        "revision": str(arm.get("revision") or ""),
        "hf_direct_url": hf_direct,
        "use_case_pills": _extract_use_case_pills(blk),
    }
    if arm.get("is_official_base") is True:
        pick["is_official_base"] = True
    scoring_mode = str(arm.get("scoring_mode") or "exact_full_vocab")
    has_full = arm.get("has_full") if isinstance(arm.get("has_full"), bool) else isinstance(arm.get("full"), dict)
    is_full_10 = arm.get("is_full_10_domain") if isinstance(arm.get("is_full_10_domain"), bool) else (
        scoring_mode.strip().lower() == "exact_full_vocab"
    )
    is_primary = arm.get("is_primary_ranked") if isinstance(arm.get("is_primary_ranked"), bool) else (
        scoring_mode.strip().lower() == "exact_full_vocab"
    )
    pick["has_full"] = bool(has_full)
    pick["is_full_10_domain"] = bool(is_full_10)
    pick["is_primary_ranked"] = bool(is_primary)
    if include_extra or scoring_mode != "exact_full_vocab":
        pick["scoring_mode"] = scoring_mode
    if include_extra:
        is_pv = blk.get("is_pareto_vram")
        if not isinstance(is_pv, bool):
            is_pv = bool(blk.get("is_pareto_optimal"))
        pick["is_pareto_vram"] = is_pv
        if isinstance(blk.get("is_pareto_total"), bool):
            pick["is_pareto_total"] = blk["is_pareto_total"]
        else:
            pick["is_pareto_total"] = bool(is_pv) if ram <= 0.01 else False
    return pick


def _pareto_from_size_kl(arms: list[dict[str, Any]], *, size_attr: str) -> list[dict[str, Any]]:
    """Compute strictly non-dominated Pareto frontier on (size_gib, macro_all_kl) for primary arms."""
    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    for a in arms:
        if _arm_rank_group(a) >= 2:
            continue
        blk = _primary_slice(a)
        if blk is None:
            continue
        kl = _finite_float(blk.get("macro_all_kl"))
        vram, _, total = _memory_of(a)
        sz = total if size_attr == "total" else vram
        if kl is None or sz is None or sz <= 0:
            continue
        scored.append((sz, kl, str(a.get("slug") or ""), a))
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    hull: list[dict[str, Any]] = []
    best_kl = float("inf")
    last_sz: float | None = None
    for sz, kl, _, arm in scored:
        if last_sz is not None and abs(sz - last_sz) <= 1e-9:
            if kl < best_kl - 1e-12:
                hull[-1] = arm
                best_kl = kl
            continue
        if kl < best_kl - 1e-12:
            hull.append(arm)
            best_kl = kl
            last_sz = sz
    return hull


def _build_family_pareto(arms: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Return VRAM Pareto frontier and (if present or distinct via offload) Total Pareto frontier."""
    has_explicit_vram = any(
        isinstance((_primary_slice(a) or {}).get("is_pareto_vram"), bool) for a in arms
    )
    has_explicit_total = any(
        isinstance((_primary_slice(a) or {}).get("is_pareto_total"), bool) for a in arms
    )
    has_offload = any(_memory_of(a)[1] > 0.01 for a in arms)

    if has_explicit_vram:
        vram_arms = [a for a in arms if (_primary_slice(a) or {}).get("is_pareto_vram") is True]
    else:
        vram_arms = [a for a in arms if (_primary_slice(a) or {}).get("is_pareto_optimal") is True]
    if not vram_arms:
        vram_arms = _pareto_from_size_kl(arms, size_attr="vram")
    vram_arms.sort(
        key=lambda a: (
            _memory_of(a)[0] if _memory_of(a)[0] is not None else 99999.0,
            kl_v if (kl_v := _finite_float((_primary_slice(a) or {}).get("macro_all_kl"))) is not None else 999.0,
            str(a.get("slug") or ""),
        )
    )

    out: dict[str, list[dict[str, Any]]] = {
        "vram": [_compact_pick(a) for a in vram_arms],
    }

    if has_explicit_total:
        tot_arms = [a for a in arms if (_primary_slice(a) or {}).get("is_pareto_total") is True]
        tot_arms.sort(
            key=lambda a: (
                _memory_of(a)[2] if _memory_of(a)[2] is not None else 99999.0,
                kl_v if (kl_v := _finite_float((_primary_slice(a) or {}).get("macro_all_kl"))) is not None else 999.0,
                str(a.get("slug") or ""),
            )
        )
        out["total"] = [_compact_pick(a) for a in tot_arms]
    elif has_offload:
        tot_arms = _pareto_from_size_kl(arms, size_attr="total")
        out["total"] = [_compact_pick(a) for a in tot_arms]

    return out


def _best_arm(cands: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not cands:
        return None

    def _key(a: dict[str, Any]) -> tuple[int, float, float, float, str]:
        blk = _primary_slice(a) or {}
        kl = _finite_float(blk.get("macro_all_kl"))
        vram, _, total = _memory_of(a)
        return (
            _arm_rank_group(a),
            kl if kl is not None else 999.0,
            vram if vram is not None else 99999.0,
            total if total is not None else 99999.0,
            str(a.get("slug") or ""),
        )

    return min(cands, key=_key)


def build_agent_datasets(
    payload: dict[str, Any],
    *,
    site_base_url: str = SITE_BASE_URL,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Build compact `api/v1/best.json` and per-family `api/v1/models/<family>.json` dicts."""
    base = site_base_url.rstrip("/")
    quarantined_slugs = _collect_quarantined_slugs(payload)
    all_arms = payload.get("arms") or []

    active_by_family: dict[str, list[dict[str, Any]]] = {}
    excluded_count = len(quarantined_slugs)
    seen_excluded: set[str] = set(quarantined_slugs)
    for arm in all_arms:
        if not isinstance(arm, dict):
            continue
        if is_quarantined_arm(arm, quarantined_slugs):
            slug = str(arm.get("slug") or arm.get("arm") or "")
            if slug and slug not in seen_excluded:
                seen_excluded.add(slug)
                excluded_count += 1
            continue
        if _primary_slice(arm) is None:
            continue
        fk = str(arm.get("family_key") or "").strip()
        if not fk:
            continue
        active_by_family.setdefault(fk, []).append(arm)

    # Preserve model ordering from payload["models"], keeping only active families with >= 1 scored non-quarantined arm
    models_meta: list[dict[str, Any]] = []
    seen_fams: set[str] = set()
    for m in payload.get("models") or []:
        if not isinstance(m, dict):
            continue
        fk = str(m.get("key") or "").strip()
        if not fk or fk not in active_by_family:
            continue
        models_meta.append(m)
        seen_fams.add(fk)
    for fk in sorted(active_by_family.keys()):
        if fk not in seen_fams:
            sample = active_by_family[fk][0]
            models_meta.append(
                {
                    "key": fk,
                    "display_name": sample.get("family_display") or fk,
                    "short_name": sample.get("family_short") or sample.get("family_display") or fk,
                    "teacher_repo": sample.get("teacher_repo") or "",
                    "teacher_precision": "Native BF16",
                    "arch_summary": "",
                    "explainer": "",
                    "status": "active",
                }
            )

    generated_at = str(payload.get("generated_at_utc") or "")
    best_models: dict[str, dict[str, Any]] = {}
    per_model_docs: dict[str, dict[str, Any]] = {}
    total_active_arms = 0

    for m in models_meta:
        fk = str(m["key"])
        arms = list(active_by_family[fk])
        arms.sort(
            key=lambda a: (
                _arm_rank_group(a),
                kl_v if (kl_v := _finite_float((_primary_slice(a) or {}).get("macro_all_kl"))) is not None else 999.0,
                _memory_of(a)[0] if _memory_of(a)[0] is not None else 99999.0,
                str(a.get("slug") or ""),
            )
        )
        total_active_arms += len(arms)

        is_nvme_offload = str(m.get("offload_storage") or "").strip().lower() == "nvme" or fk == "ds41"
        best_by_vram: dict[str, dict[str, Any] | None] = {}
        best_by_total: dict[str, dict[str, Any] | None] = {}
        for tname, cap in VRAM_TIERS:
            if cap is None:
                v_cands = arms
                t_cands = arms
            else:
                v_cands = [
                    a for a in arms if (_memory_of(a)[0] is not None and _memory_of(a)[0] <= cap + 1e-9)
                ]
                # NVMe-streamed tables (e.g. DeepSeek-V4.1-Flash Engram) do not consume unified RAM or host RAM.
                t_cands = (
                    v_cands
                    if is_nvme_offload
                    else [
                        a for a in arms if (_memory_of(a)[2] is not None and _memory_of(a)[2] <= cap + 1e-9)
                    ]
                )
            vb = _best_arm(v_cands)
            tb = _best_arm(t_cands)
            best_by_vram[tname] = _compact_pick(vb) if vb is not None else None
            best_by_total[tname] = _compact_pick(tb) if tb is not None else None

        by_fmt_groups: dict[str, list[dict[str, Any]]] = {}
        for a in arms:
            by_fmt_groups.setdefault(_canonical_format(a), []).append(a)
        best_by_format: dict[str, dict[str, Any]] = {}
        for fmt_key in sorted(by_fmt_groups.keys()):
            fb = _best_arm(by_fmt_groups[fmt_key])
            if fb is not None:
                best_by_format[fmt_key] = _compact_pick(fb)

        pareto = _build_family_pareto(arms)
        fam_q_count = len(m.get("quarantined_arms") or [])
        model_page_url = f"{base}/models/{fk}/"
        model_api_url = f"{base}/api/v1/models/{fk}.json"
        display_name = str(m.get("display_name") or fk)
        short_name = str(m.get("short_name") or display_name)

        entry: dict[str, Any] = {
            "key": fk,
            "display_name": display_name,
            "short_name": short_name,
            "teacher_repo": str(m.get("teacher_repo") or ""),
            "teacher_precision": str(m.get("teacher_precision") or ""),
            "arch_summary": str(m.get("arch_summary") or ""),
            "offload_storage": "nvme" if is_nvme_offload else m.get("offload_storage"),
            "arms_count": len(arms),
            "quarantined_arms_count": fam_q_count,
            "formats": sorted(by_fmt_groups.keys()),
            "model_page_url": model_page_url,
            "model_api_url": model_api_url,
            "best_by_vram_tier": best_by_vram,
            "best_by_total_tier": best_by_total,
            "best_by_format": best_by_format,
            "pareto_frontier": pareto,
        }
        best_models[fk] = entry

        per_model_docs[fk] = {
            "schema_version": "quantmark-agent-model-v1",
            "generated_at_utc": generated_at,
            "site_url": f"{base}/",
            **entry,
            "explainer": str(m.get("explainer") or ""),
            "full_scored_tokens": m.get("full_scored_tokens"),
            "fast_scored_tokens": m.get("fast_scored_tokens"),
            "proc_scored_tokens": m.get("proc_scored_tokens"),
            "arms": [_compact_pick(a, include_extra=True) for a in arms],
        }

    best_doc: dict[str, Any] = {
        "schema_version": "quantmark-agent-best-v1",
        "generated_at_utc": generated_at,
        "site_url": f"{base}/",
        "llms_txt_url": f"{base}/llms.txt",
        "leaderboard_json_url": f"{base}/data/leaderboard.json",
        "models_api_template": f"{base}/api/v1/models/{{family}}.json",
        "tier_caps_gib": {tname: cap for tname, cap in VRAM_TIERS},
        "use_case_pills_note": "Per-use-case fidelity_pct (0-100) for code, agent, long, reason, prose.",
        "models_count": len(best_models),
        "active_arms_count": total_active_arms,
        "quarantined_arms_excluded": excluded_count,
        "models": best_models,
    }
    return best_doc, per_model_docs


def build_robots_txt(*, site_base_url: str = SITE_BASE_URL) -> str:
    base = site_base_url.rstrip("/")
    return f"User-agent: *\nAllow: /\n\nSitemap: {base}/sitemap.xml\n"


def build_sitemap_xml(
    model_keys: list[str],
    *,
    generated_at_utc: str = "",
    site_base_url: str = SITE_BASE_URL,
) -> str:
    base = site_base_url.rstrip("/")
    lastmod = generated_at_utc[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", generated_at_utc) else ""
    urls: list[tuple[str, str]] = [
        (f"{base}/", "1.0"),
        (f"{base}/about.html", "0.8"),
        (f"{base}/llms.txt", "0.9"),
        (f"{base}/api/v1/best.json", "0.9"),
    ]
    for fk in model_keys:
        urls.append((f"{base}/models/{fk}/", "0.9"))

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ]
    for loc, prio in urls:
        lines.append("  <url>")
        lines.append(f"    <loc>{_esc(loc)}</loc>")
        if lastmod:
            lines.append(f"    <lastmod>{_esc(lastmod)}</lastmod>")
        lines.append("    <changefreq>daily</changefreq>")
        lines.append(f"    <priority>{prio}</priority>")
        lines.append("  </url>")
    lines.append("</urlset>")
    return "\n".join(lines) + "\n"


def _fmt_gib(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f} GiB"


def _fmt_fid(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:.2f}%"


def _fmt_kl(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:.4f}"


def _distinct_tier_rows(tier_map: dict[str, dict[str, Any] | None]) -> list[tuple[str, dict[str, Any]]]:
    """Return ordered (tier_label, pick) pairs whenever the winning pick improves over smaller tiers."""
    rows: list[tuple[str, dict[str, Any]]] = []
    prev_slug: str | None = None
    for tname, _ in VRAM_TIERS:
        pick = tier_map.get(tname)
        if not pick:
            continue
        slug = str(pick.get("slug") or "")
        if slug != prev_slug:
            rows.append((tname, pick))
            prev_slug = slug
    return rows


def build_llms_txt(
    best_doc: dict[str, Any],
    *,
    site_base_url: str = SITE_BASE_URL,
) -> str:
    """Build crisp ~8-15 KB llms.txt markdown entrypoint for AI agents."""
    base = site_base_url.rstrip("/")
    models = best_doc.get("models") or {}
    gen = str(best_doc.get("generated_at_utc") or "")
    active_arms = int(best_doc.get("active_arms_count") or 0)
    models_count = int(best_doc.get("models_count") or len(models))

    observed_formats = sorted(
        {str(f).lower() for m in models.values() for f in (m.get("formats") or []) if str(f).strip()}
    ) or ["gguf", "exlr8", "exl3", "fp8"]
    fmt_list_str = ", ".join(f"`{f}`" for f in observed_formats)

    lines: list[str] = [
        "# QuantMark: Open LLM Quantization Benchmark",
        "",
        (
            "> QuantMark measures exact FP64 full-vocabulary KL divergence of quantized LLMs "
            "against unmodified native-precision base teachers (BF16 or native FP8/FP4 with BF16 compute) "
            "across 10 domains (6 core + 4 held-out canary), 32K long-context, deterministic Layer-2 "
            "procedural splits, and a held-out Benchmax overfitting check. Higher Fidelity % "
            "(100 * exp(-Macro KL)) and lower Macro KL mean closer agreement with the full-precision teacher."
        ),
        "",
        f"Snapshot: {gen or 'latest'} | {models_count} active model families | {active_arms} active quants (quarantined arms excluded).",
        "",
        "## Quick Machine-Readable Endpoints (Zero JS, 1 Fetch)",
        "",
        f"- Compact recommendations for all models and VRAM tiers: {base}/api/v1/best.json",
        f"- Per-model full arm list and frontier JSON: {base}/api/v1/models/<family>.json",
        f"- Static crawlable per-model HTML tables: {base}/models/<family>/",
        f"- Full raw leaderboard dataset: {base}/data/leaderboard.json",
        f"- Interactive leaderboard UI: {base}/",
        f"- Methodology and Benchmax overview: {base}/about.html",
        f"- Source repository (Apache-2.0): {REPO_URL}",
        "",
        "## CLI Lookup (`quantmark best`)",
        "",
        "```bash",
        "quantmark best --model qwen4 --vram 24",
        "quantmark best --model qwen4 --vram 24 --total-gib 64 --format gguf --json",
        "quantmark best --model mistral5-nano --vram 48 --format exlr8 --json",
        "quantmark best --list-models --json",
        "```",
        "",
        "## How to Pick a Quant",
        "",
        "- Discrete GPU + System RAM offload: check `best_by_vram_tier` (`gpu_vram_gib <= VRAM budget`) and verify `ram_offload_gib` fits your host RAM.",
        "- Unified memory (Apple Silicon, DGX Spark) or strict total memory cap: check `best_by_total_tier` (`total_footprint_gib <= budget`, or `gpu_vram_gib <= budget` for models with NVMe-streamed tables such as `ds41` where `offload_storage == \"nvme\"`).",
        f"- Format preference ({fmt_list_str}): check `best_by_format` or pass `--format`.",
        "- Trust and integrity: `verified` entries use exact full-vocabulary KL (`exact_full_vocab`); `community` entries may use top-K lower bounds and are ranked separately from verified exact full-vocab picks. Always check `benchmax_status` (`OK` vs `WATCH`/`ALARM`).",
        "",
        "## Active Model Families and Per-Model Endpoints",
        "",
    ]

    for fk, m in models.items():
        top = (m.get("best_by_vram_tier") or {}).get("unbounded")
        base_tag = " [Official Base]" if (top and top.get("is_official_base") is True) else ""
        top_str = (
            f"{top['display_label']}{base_tag} ({_fmt_fid(top.get('fidelity_pct'))}, {_fmt_gib(top.get('gpu_vram_gib'))} VRAM)"
            if top
            else "none"
        )
        fmts = ", ".join(m.get("formats") or [])
        lines.append(
            f"- `{fk}` ({m['display_name']}, teacher `{m['teacher_repo']}`, {m['arms_count']} entries, "
            f"formats: {fmts}): top overall `{top_str}` | "
            f"JSON: {m['model_api_url']} | Page: {m['model_page_url']}"
        )

    lines.extend(["", "## Top Picks Cheat-Sheet by Model and VRAM Tier", ""])

    for fk, m in models.items():
        lines.append(f"### {m['display_name']} (`{fk}`)")
        lines.append(
            f"Teacher: `{m['teacher_repo']}` ({m['teacher_precision'] or 'Native BF16'}) | "
            f"API: {m['model_api_url']}"
        )
        lines.append("")
        lines.append("| VRAM Tier | Best Pick | Format | Fidelity | Macro KL | VRAM | Total | BPW | Repo |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        v_rows = _distinct_tier_rows(m.get("best_by_vram_tier") or {})
        for tname, pick in v_rows:
            tier_lbl = "Unbounded" if tname == "unbounded" else f"<={tname.upper()}"
            bpw = f"{pick['effective_bpw']:.2f}" if pick.get("effective_bpw") is not None else "-"
            p_base = " [Base]" if pick.get("is_official_base") is True else ""
            lines.append(
                f"| {tier_lbl} | {pick['display_label']}{p_base} (`{pick['slug']}`) | {pick['format'].upper()} | "
                f"{_fmt_fid(pick.get('fidelity_pct'))} | {_fmt_kl(pick.get('macro_all_kl'))} | "
                f"{_fmt_gib(pick.get('gpu_vram_gib'))} | {_fmt_gib(pick.get('total_footprint_gib'))} | "
                f"{bpw} | {pick.get('hf_repo') or '-'} |"
            )

        # Highlight Total-footprint tiers when RAM offload makes them differ from VRAM tiers
        t_rows = _distinct_tier_rows(m.get("best_by_total_tier") or {})
        v_sig = [(k, p["slug"]) for k, p in v_rows]
        t_sig = [(k, p["slug"]) for k, p in t_rows]
        if t_rows and t_sig != v_sig:
            t_parts = [
                f"{'Unbounded' if k == 'unbounded' else '<=' + k.upper()}: `{p['slug']}` ({_fmt_fid(p.get('fidelity_pct'))}, {_fmt_gib(p.get('total_footprint_gib'))} total)"
                for k, p in t_rows
            ]
            lines.append("")
            lines.append("Total-footprint (unified memory / VRAM+RAM) winners: " + "; ".join(t_parts) + ".")

        bf = m.get("best_by_format") or {}
        if bf:
            f_parts = [
                f"{fmt.upper()}: `{p['slug']}` ({_fmt_fid(p.get('fidelity_pct'))}, {_fmt_gib(p.get('gpu_vram_gib'))})"
                for fmt, p in bf.items()
            ]
            lines.append("")
            lines.append("Best by format: " + " | ".join(f_parts) + ".")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _build_site_json_ld(
    payload: dict[str, Any],
    best_doc: dict[str, Any],
    *,
    page_kind: str = "index",
    site_base_url: str = SITE_BASE_URL,
) -> dict[str, Any]:
    base = site_base_url.rstrip("/")
    models = best_doc.get("models") or {}
    model_names = [m["display_name"] for m in models.values()]
    gen = str(payload.get("generated_at_utc") or "")
    org = {"@type": "Organization", "name": "Kindling AI", "url": "https://github.com/kindlingai"}
    website = {
        "@type": "WebSite",
        "@id": f"{base}/#website",
        "name": "QuantMark",
        "alternateName": "Kindling AI QuantMark",
        "url": f"{base}/",
        "description": (
            "Open, reproducible token-level LLM quantization benchmark measuring exact full-vocabulary "
            "FP64 KL divergence against unmodified native-precision base teachers."
        ),
        "publisher": org,
    }
    observed_formats = sorted(
        {str(f).upper() for m in models.values() for f in (m.get("formats") or []) if str(f).strip()}
    ) or ["GGUF", "EXLR8"]
    dataset = {
        "@type": "Dataset",
        "@id": f"{base}/#dataset",
        "name": "QuantMark LLM Quantization Benchmark",
        "description": (
            "Exact full-vocabulary FP64 KL divergence, fidelity (100 * exp(-KL)), CVaR-5% tail risk, "
            "32K long-context KL, procedural KL, memory footprint, and Benchmax anti-overfitting scores "
            "for quantized LLMs across: " + (", ".join(model_names) if model_names else "open base models") + "."
        ),
        "url": f"{base}/",
        "version": "1.0",
        "dateModified": gen,
        "license": DEFAULT_LICENSE_URL,
        "isAccessibleForFree": True,
        "creator": org,
        "keywords": [
            "LLM quantization benchmark",
            "KL divergence",
            "Pareto frontier",
            *observed_formats,
            *model_names,
        ],
        "variableMeasured": [
            "Macro KL Divergence",
            "Fidelity (%)",
            "Top-1 Match Rate",
            "CVaR-5% Tail KL",
            "32K Long-Context KL",
            "Effective BPW",
            "GPU VRAM (GiB)",
            "RAM Offload (GiB)",
            "Total Footprint (GiB)",
            "Benchmax Status",
        ],
        "distribution": [
            {
                "@type": "DataDownload",
                "name": "QuantMark Best Quants API v1",
                "encodingFormat": "application/json",
                "contentUrl": f"{base}/api/v1/best.json",
            },
            {
                "@type": "DataDownload",
                "name": "QuantMark Full Leaderboard JSON",
                "encodingFormat": "application/json",
                "contentUrl": f"{base}/data/leaderboard.json",
            },
            {
                "@type": "DataDownload",
                "name": "QuantMark AI Agent Guide (llms.txt)",
                "encodingFormat": "text/plain",
                "contentUrl": f"{base}/llms.txt",
            },
        ],
        "hasPart": [
            {
                "@type": "Dataset",
                "name": f"Best {m['display_name']} Quants (QuantMark)",
                "url": m["model_page_url"],
                "license": DEFAULT_LICENSE_URL,
                "distribution": [
                    {
                        "@type": "DataDownload",
                        "encodingFormat": "application/json",
                        "contentUrl": m["model_api_url"],
                    }
                ],
            }
            for m in models.values()
        ],
    }
    graph: list[dict[str, Any]] = [website, dataset]
    if page_kind == "about":
        graph.append(
            {
                "@type": "AboutPage",
                "@id": f"{base}/about.html#about",
                "name": "About QuantMark",
                "url": f"{base}/about.html",
                "isPartOf": {"@id": f"{base}/#website"},
                "about": {"@id": f"{base}/#dataset"},
            }
        )
    return {"@context": "https://schema.org", "@graph": graph}


def _build_noscript_summary(best_doc: dict[str, Any]) -> str:
    """Build a compact static <noscript> HTML summary table of all active model families."""
    models = best_doc.get("models") or {}
    if not models:
        return ""
    rows_html: list[str] = []
    for fk, m in models.items():
        top = (m.get("best_by_vram_tier") or {}).get("unbounded")
        pick24 = (m.get("best_by_vram_tier") or {}).get("24gb")
        if pick24 is not None:
            fit_label = (
                f"{_esc(pick24['display_label'])} "
                f"({_fmt_fid(pick24.get('fidelity_pct'))}, {_fmt_gib(pick24.get('gpu_vram_gib'))})"
            )
        else:
            # Show smallest available tier for large models >24 GiB
            small_rows = _distinct_tier_rows(m.get("best_by_vram_tier") or {})
            if small_rows:
                tk, sp = small_rows[0]
                t_tag = "Unbounded" if tk == "unbounded" else f"&lt;={tk.upper()}"
                fit_label = (
                    f"Min {t_tag}: {_esc(sp['display_label'])} "
                    f"({_fmt_fid(sp.get('fidelity_pct'))}, {_fmt_gib(sp.get('gpu_vram_gib'))})"
                )
            else:
                fit_label = "-"
        top_label = (
            f"{_esc(top['display_label'])} ({_fmt_fid(top.get('fidelity_pct'))}, "
            f"KL {_fmt_kl(top.get('macro_all_kl'))}, {_fmt_gib(top.get('gpu_vram_gib'))})"
            if top
            else "-"
        )
        rows_html.append(
            "<tr>"
            f'<td><a href="./models/{_esc(fk)}/">{_esc(m["display_name"])}</a></td>'
            f'<td><code>{_esc(m["teacher_repo"])}</code></td>'
            f"<td>{int(m['arms_count'])}</td>"
            f"<td>{top_label}</td>"
            f"<td>{fit_label}</td>"
            f'<td><a href="./models/{_esc(fk)}/">Table</a> · <a href="./api/v1/models/{_esc(fk)}.json">JSON</a></td>'
            "</tr>"
        )
    return (
        '\n  <noscript>\n'
        '    <section class="qm-noscript" aria-label="QuantMark Model Summary (No JavaScript)" '
        'style="margin:24px 0;padding:18px;border:1px solid rgba(242,237,228,0.17);border-radius:12px;background:#181410;">\n'
        '      <h2 style="margin:0 0 8px;font-size:18px;color:#FFF6E3;">QuantMark Benchmarked Models Summary</h2>\n'
        '      <p style="margin:0 0 12px;color:#A39A8C;font-size:14px;">'
        'JavaScript is disabled. Browse static per-model tables below, or fetch machine-readable picks via '
        '<a href="./llms.txt">llms.txt</a> and <a href="./api/v1/best.json">api/v1/best.json</a>.</p>\n'
        '      <div style="overflow-x:auto;">\n'
        '        <table style="width:100%;border-collapse:collapse;font-size:13px;text-align:left;">\n'
        '          <thead><tr>'
        '<th style="padding:8px;border-bottom:1px solid rgba(242,237,228,0.17);">Model Family</th>'
        '<th style="padding:8px;border-bottom:1px solid rgba(242,237,228,0.17);">Teacher</th>'
        '<th style="padding:8px;border-bottom:1px solid rgba(242,237,228,0.17);">Quants</th>'
        '<th style="padding:8px;border-bottom:1px solid rgba(242,237,228,0.17);">Top Overall</th>'
        '<th style="padding:8px;border-bottom:1px solid rgba(242,237,228,0.17);">Best &lt;=24 GiB / Min Tier</th>'
        '<th style="padding:8px;border-bottom:1px solid rgba(242,237,228,0.17);">Static / API</th>'
        '</tr></thead>\n'
        '          <tbody>\n            '
        + "\n            ".join(rows_html)
        + "\n          </tbody>\n"
        "        </table>\n"
        "      </div>\n"
        "    </section>\n"
        "  </noscript>\n"
    )


def enhance_index_html(
    html_text: str,
    payload: dict[str, Any],
    *,
    public: bool = False,
    site_base_url: str = SITE_BASE_URL,
) -> str:
    """Inject canonical link, JSON-LD, ?model= support, <noscript> summary, and AI Agent footer into index.html."""
    base = site_base_url.rstrip("/")
    best_doc, _ = build_agent_datasets(payload, site_base_url=base)
    json_ld = _build_site_json_ld(payload, best_doc, page_kind="index", site_base_url=base)
    head_inject = (
        f'  <link rel="canonical" href="{_esc(base)}/">\n'
        f'  <link rel="alternate" type="text/plain" title="QuantMark LLMs Guide" href="{_esc(base)}/llms.txt">\n'
        f'  <link rel="alternate" type="application/json" title="QuantMark Best Quants API v1" href="{_esc(base)}/api/v1/best.json">\n'
        f'  <script type="application/ld+json">{_safe_json_ld(json_ld)}</script>\n'
        "  <style>\n"
        "    .footer-agents { margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--line); "
        "display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; font-size: 12.5px; color: var(--muted); }\n"
        "    .footer-agents strong { color: var(--paper); font-weight: 600; }\n"
        "    .footer-agents code { background: var(--surface-2); border: 1px solid var(--line); "
        "border-radius: 6px; padding: 2px 7px; font-size: 11.5px; color: var(--paper); "
        "max-width: 100%; overflow-wrap: anywhere; word-break: break-word; }\n"
        "  </style>\n"
    )
    out = html_text
    if 'rel="canonical"' not in out and "</head>" in out:
        out = out.replace("</head>", head_inject + "</head>", 1)

    # Support ?model=<family> query links in addition to #model=<family> hash links
    target_hm = 'const hm = hashParam("model");'
    replacement_hm = 'const hm = hashParam("model") || new URLSearchParams(window.location.search).get("model");'
    if target_hm in out:
        out = out.replace(target_hm, replacement_hm, 1)

    # Inject static crawlable <noscript> summary table inside <main>
    noscript_block = _build_noscript_summary(best_doc)
    if noscript_block and "<noscript>" not in out and "</main>" in out:
        out = out.replace("</main>", noscript_block + "  </main>", 1)

    # Add "For AI Agents" links & CLI snippet inside <footer class="site-footer">
    agent_footer = (
        '    <div class="wrap footer-agents" aria-label="For AI Agents">\n'
        "      <strong>For AI Agents:</strong>\n"
        '      <a href="./llms.txt">llms.txt</a>\n'
        '      <a href="./api/v1/best.json">Best Quants JSON API</a>\n'
        "      <code>quantmark best --model qwen4 --vram 24 --json</code>\n"
        "    </div>\n"
        "  </footer>"
    )
    if 'class="wrap footer-agents"' not in out and "  </footer>" in out:
        out = out.replace("  </footer>", agent_footer, 1)

    return out


def enhance_about_html(
    about_text: str,
    payload: dict[str, Any],
    *,
    public: bool = False,
    site_base_url: str = SITE_BASE_URL,
) -> str:
    """Inject canonical link, OG/Twitter tags, JSON-LD, favicon fix, and agent links into about.html."""
    base = site_base_url.rstrip("/")
    best_doc, _ = build_agent_datasets(payload, site_base_url=base)
    json_ld = _build_site_json_ld(payload, best_doc, page_kind="about", site_base_url=base)
    out = about_text.replace('href="./assets/kindling-favicon.svg"', 'href="./assets/favicon.svg"')
    head_inject = (
        f'  <link rel="canonical" href="{_esc(base)}/about.html">\n'
        '  <meta property="og:type" content="website">\n'
        '  <meta property="og:site_name" content="Kindling AI QuantMark">\n'
        f'  <meta property="og:url" content="{_esc(base)}/about.html">\n'
        '  <meta property="og:title" content="About QuantMark · Kindling AI">\n'
        '  <meta property="og:description" content="Open, reproducible token-level quantization benchmark measuring exact full-vocabulary KL divergence against unmodified native-precision teachers.">\n'
        f'  <meta property="og:image" content="{_esc(OG_IMAGE_URL)}">\n'
        '  <meta name="twitter:card" content="summary_large_image">\n'
        '  <meta name="twitter:title" content="About QuantMark · Kindling AI">\n'
        '  <meta name="twitter:description" content="Open, reproducible token-level quantization benchmark measuring exact full-vocabulary KL divergence against unmodified native-precision teachers.">\n'
        f'  <meta name="twitter:image" content="{_esc(OG_IMAGE_URL)}">\n'
        f'  <script type="application/ld+json">{_safe_json_ld(json_ld)}</script>\n'
    )
    if 'rel="canonical"' not in out and "</head>" in out:
        out = out.replace("</head>", head_inject + "</head>", 1)

    raw_footer_target = '<a href="https://huggingface.co/kindlingai" target="_blank" rel="noopener">Hugging Face</a>'
    if raw_footer_target in out and "./llms.txt" not in out:
        out = out.replace(
            raw_footer_target,
            raw_footer_target
            + '\n        <a href="./llms.txt">llms.txt</a>'
            + '\n        <a href="./api/v1/best.json">Best API JSON</a>',
            1,
        )
    return out


def _render_pills_html(pills: dict[str, float]) -> str:
    if not pills:
        return '<span class="dim">-</span>'
    parts: list[str] = []
    for k in USE_CASE_KEYS:
        if k not in pills:
            continue
        v = pills[k]
        cls = "pill-good" if v >= 95.0 else ("pill-warn" if v >= 85.0 else "pill-bad")
        parts.append(f'<span class="uc-pill {cls}">{k.upper()} {v:.1f}%</span>')
    return " ".join(parts) if parts else '<span class="dim">-</span>'


def build_model_page_html(
    model_doc: dict[str, Any],
    all_models: dict[str, dict[str, Any]],
    *,
    public: bool = False,
    site_base_url: str = SITE_BASE_URL,
) -> str:
    """Build a static, crawlable dark-theme HTML landing page for one model family."""
    base = site_base_url.rstrip("/")
    fk = str(model_doc["key"])
    display = str(model_doc["display_name"])
    teacher_repo = str(model_doc.get("teacher_repo") or "")
    teacher_prec = str(model_doc.get("teacher_precision") or "Native BF16")
    arch = str(model_doc.get("arch_summary") or "")
    explainer = str(model_doc.get("explainer") or "")
    arms = model_doc.get("arms") or []
    formats = [str(f).upper() for f in (model_doc.get("formats") or [])]
    gen = str(model_doc.get("generated_at_utc") or "")

    top_pick = (model_doc.get("best_by_vram_tier") or {}).get("unbounded")
    vrams = [a["gpu_vram_gib"] for a in arms if a.get("gpu_vram_gib") is not None]
    min_v = min(vrams) if vrams else None
    max_v = max(vrams) if vrams else None

    n_exact = sum(
        1 for a in arms if str(a.get("scoring_mode") or "exact_full_vocab").strip().lower() == "exact_full_vocab"
    )
    n_topk = len(arms) - n_exact

    # Pick each model's smallest non-null finite VRAM tier cap for the example CLI snippet
    cli_vram_cap: float | None = None
    vram_tiers_map = model_doc.get("best_by_vram_tier") or {}
    for tname, cap in VRAM_TIERS:
        if cap is not None and vram_tiers_map.get(tname) is not None:
            cli_vram_cap = cap
            break
    if cli_vram_cap is not None:
        cap_str = str(int(cli_vram_cap)) if float(cli_vram_cap).is_integer() else f"{cli_vram_cap:g}"
        cli_cmd = f"quantmark best --model {fk} --vram {cap_str} --json"
    else:
        cli_cmd = f"quantmark best --model {fk} --json"

    title = f"Best {display} Quants (KL Benchmark) | QuantMark"
    if n_topk > 0 and n_exact > 0:
        desc_bits = [
            f"Compare {len(arms)} {display} quantizations ({n_exact} verified exact full-vocabulary KL "
            f"+ {n_topk} community top-K lower-bound submissions) against {teacher_repo or display}."
        ]
    elif n_topk > 0:
        desc_bits = [
            f"Compare {n_topk} {display} community top-K lower-bound quantizations against {teacher_repo or display}."
        ]
    else:
        desc_bits = [
            f"Compare {len(arms)} verified {display} quantizations on exact full-vocabulary KL divergence against {teacher_repo or display}."
        ]
    if top_pick:
        top_is_topk = str(top_pick.get("scoring_mode") or "exact_full_vocab").strip().lower() != "exact_full_vocab"
        kl_tag = (
            f"top-K lower bound KL >={_fmt_kl(top_pick.get('macro_all_kl'))}"
            if top_is_topk
            else f"exact KL {_fmt_kl(top_pick.get('macro_all_kl'))}"
        )
        if top_pick.get("is_official_base") is True:
            top_quant = next((a for a in arms if a.get("is_official_base") is not True), None)
            if top_quant:
                tq_is_topk = str(top_quant.get("scoring_mode") or "exact_full_vocab").strip().lower() != "exact_full_vocab"
                tq_kl = (
                    f"top-K LB KL >={_fmt_kl(top_quant.get('macro_all_kl'))}"
                    if tq_is_topk
                    else f"exact KL {_fmt_kl(top_quant.get('macro_all_kl'))}"
                )
                desc_bits.append(
                    f"Top quantized fidelity: {top_quant['display_label']} at {_fmt_fid(top_quant.get('fidelity_pct'))} ({tq_kl}); official base reference {top_pick['display_label']} included at 100.00%."
                )
            else:
                desc_bits.append(
                    f"Official base reference: {top_pick['display_label']} at {_fmt_fid(top_pick.get('fidelity_pct'))} ({kl_tag})."
                )
        else:
            desc_bits.append(
                f"Top fidelity: {top_pick['display_label']} at {_fmt_fid(top_pick.get('fidelity_pct'))} ({kl_tag})."
            )
    if min_v is not None and max_v is not None:
        desc_bits.append(f"GPU VRAM range: {min_v:.1f} to {max_v:.1f} GiB across {', '.join(formats)}.")
    description = " ".join(desc_bits)
    canonical_url = f"{base}/models/{fk}/"
    api_url = f"{base}/api/v1/models/{fk}.json"

    var_measured = [
        "Macro KL Divergence",
        "Fidelity (%)",
        "GPU VRAM (GiB)",
        "RAM Offload (GiB)",
        "Total Footprint (GiB)",
        "Effective BPW",
        "Benchmax Status",
    ]
    if n_topk > 0:
        var_measured.append("Community Top-K KL Lower Bound")

    json_ld = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": f"Best {display} Quants - QuantMark KL Benchmark",
        "description": description,
        "url": canonical_url,
        "dateModified": gen,
        "license": DEFAULT_LICENSE_URL,
        "isAccessibleForFree": True,
        "creator": {"@type": "Organization", "name": "Kindling AI", "url": "https://github.com/kindlingai"},
        "isPartOf": {"@type": "Dataset", "name": "QuantMark LLM Quantization Benchmark", "url": f"{base}/"},
        "keywords": [display, teacher_repo, "LLM quantization", "KL divergence", *formats],
        "variableMeasured": var_measured,
        "distribution": [
            {
                "@type": "DataDownload",
                "name": f"{display} QuantMark JSON API",
                "encodingFormat": "application/json",
                "contentUrl": api_url,
            },
            {
                "@type": "DataDownload",
                "name": "QuantMark Best Quants API v1",
                "encodingFormat": "application/json",
                "contentUrl": f"{base}/api/v1/best.json",
            },
        ],
    }

    # Build VRAM + Total tier rows
    vram_tier_rows = _distinct_tier_rows(vram_tiers_map)
    total_tier_rows = _distinct_tier_rows(model_doc.get("best_by_total_tier") or {})
    show_total_section = bool(
        total_tier_rows
        and [(k, p["slug"]) for k, p in total_tier_rows] != [(k, p["slug"]) for k, p in vram_tier_rows]
    )

    def _tier_table_rows(rows: list[tuple[str, dict[str, Any]]]) -> str:
        out_rows: list[str] = []
        for tname, p in rows:
            tlbl = "Unbounded" if tname == "unbounded" else f"&lt;={tname.upper()}"
            p_is_topk = str(p.get("scoring_mode") or "exact_full_vocab").strip().lower() != "exact_full_vocab"
            p_comm_badge = ' <span class="badge comm">Community Top-K LB</span>' if p_is_topk else ""
            p_kl_str = f"&gt;={_fmt_kl(p.get('macro_all_kl'))} (LB)" if p_is_topk else _fmt_kl(p.get("macro_all_kl"))
            hf_link = (
                f'<a href="{_esc(p["hf_direct_url"])}" target="_blank" rel="noopener noreferrer">HF &#8599;</a>'
                if p.get("hf_direct_url")
                else "-"
            )
            bpw = f"{p['effective_bpw']:.2f}" if p.get("effective_bpw") is not None else "-"
            out_rows.append(
                "<tr>"
                f'<td class="mono">{tlbl}</td>'
                f'<td><strong>{_esc(p["display_label"])}</strong> <span class="badge fmt">{_esc(p["format"].upper())}</span>{p_comm_badge}</td>'
                f'<td>{_esc(p.get("provider") or "-")}</td>'
                f'<td class="mono good">{_fmt_fid(p.get("fidelity_pct"))}</td>'
                f'<td class="mono">{p_kl_str}</td>'
                f'<td class="mono">{_fmt_gib(p.get("gpu_vram_gib"))}</td>'
                f'<td class="mono">{_fmt_gib(p.get("total_footprint_gib"))}</td>'
                f'<td class="mono">{bpw}</td>'
                f"<td>{hf_link}</td>"
                "</tr>"
            )
        return "\n".join(out_rows)

    total_tier_section = ""
    if show_total_section:
        total_tier_section = f"""
    <section class="panel" aria-labelledby="total-tiers-h">
      <h2 id="total-tiers-h">Best {_esc(display)} Quants by Total Memory Footprint (VRAM + System RAM)</h2>
      <p class="sub">Recommended for unified memory systems (Apple Silicon, DGX Spark) or strict host-RAM budgets where offloaded tables count against total memory.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Total Budget</th><th>Best Quant</th><th>Provider</th><th>Fidelity</th><th>Macro KL</th><th>GPU VRAM</th><th>Total</th><th>BPW</th><th>Weights</th></tr>
          </thead>
          <tbody>
            {_tier_table_rows(total_tier_rows)}
          </tbody>
        </table>
      </div>
    </section>"""

    # Full crawlable comparison table of all active arms
    arm_rows_html: list[str] = []
    for idx, a in enumerate(arms, start=1):
        is_pv = bool(a.get("is_pareto_vram"))
        is_pt = bool(a.get("is_pareto_total"))
        frontier_tags = ""
        if is_pv:
            frontier_tags += ' <span class="badge frontier">&#9670; VRAM Frontier</span>'
        if is_pt:
            frontier_tags += ' <span class="badge frontier-total">&#9670; Total Frontier</span>'
        is_topk = str(a.get("scoring_mode") or "exact_full_vocab").strip().lower() != "exact_full_vocab"
        if is_topk:
            tier_tag = ' <span class="badge comm">Community Top-K LB</span>'
            method_cell = '<span class="badge comm">Top-K Lower Bound</span>'
            kl_cell = (
                f'<strong>{_fmt_fid(a.get("fidelity_pct"))}</strong>'
                f'<div class="dim">KL &gt;={_fmt_kl(a.get("macro_all_kl"))} (top-K LB)</div>'
            )
        else:
            tier_tag = (
                ' <span class="badge comm">Community</span>'
                if str(a.get("trust_tier") or "").lower() != "verified"
                else ""
            )
            method_cell = '<span class="badge exact">Exact Full-Vocab</span>'
            kl_cell = (
                f'<strong>{_fmt_fid(a.get("fidelity_pct"))}</strong>'
                f'<div class="dim">KL {_fmt_kl(a.get("macro_all_kl"))}</div>'
            )
        bm = str(a.get("benchmax_status") or "N/A")
        bm_cls = (
            "bm-ok"
            if bm == "OK"
            else ("bm-base" if bm == "BASE" else ("bm-warn" if bm in ("WATCH", "COMMUNITY") else "bm-bad"))
        )
        base_tag = ' <span class="badge bm-base">Base</span>' if a.get("is_official_base") is True else ""
        ram = float(a.get("ram_offload_gib") or 0.0)
        is_nvme_page = str(model_doc.get("offload_storage") or "").strip().lower() == "nvme" or fk == "ds41"
        off_lbl = "NVMe" if is_nvme_page else "RAM"
        tot_cell = (
            f'{_fmt_gib(a.get("total_footprint_gib"))} <span class="dim">(+{ram:.1f} {off_lbl})</span>'
            if ram > 0.01
            else _fmt_gib(a.get("total_footprint_gib"))
        )
        bpw = f"{a['effective_bpw']:.2f}" if a.get("effective_bpw") is not None else "-"
        hf_url = str(a.get("hf_direct_url") or "")
        hf_cell = (
            f'<a href="{_esc(hf_url)}" target="_blank" rel="noopener noreferrer">{_esc(a.get("hf_repo") or "Hugging Face")} &#8599;</a>'
            if hf_url
            else '<span class="dim">-</span>'
        )
        arm_rows_html.append(
            "<tr>"
            f'<td class="mono dim">{idx}</td>'
            f'<td><strong>{_esc(a["display_label"])}</strong> <span class="badge fmt">{_esc(a["format"].upper())}</span>{base_tag}{frontier_tags}{tier_tag}'
            f'<div class="slug-sub mono">{_esc(a["slug"])}</div></td>'
            f'<td>{_esc(a.get("provider") or "-")}</td>'
            f"<td>{method_cell}</td>"
            f'<td class="mono">{kl_cell}</td>'
            f'<td class="mono">{_fmt_gib(a.get("gpu_vram_gib"))}</td>'
            f'<td class="mono">{tot_cell}</td>'
            f'<td class="mono">{bpw}</td>'
            f'<td><span class="badge {bm_cls}">{_esc(bm)}</span></td>'
            f'<td class="pills-cell">{_render_pills_html(a.get("use_case_pills") or {})}</td>'
            f"<td>{hf_cell}</td>"
            "</tr>"
        )

    lede_text = explainer or description
    if explainer and n_topk > 0:
        lede_text = (
            f"{explainer} Includes {n_exact} verified exact full-vocabulary KL arms and "
            f"{n_topk} community top-K lower-bound submissions (ranked separately below verified exact arms)."
        )
    active_sub = (
        f"{n_exact} exact · {n_topk} top-K LB · {', '.join(formats)}"
        if n_topk > 0
        else (", ".join(formats) or "-")
    )
    vram_tiers_sub = (
        "Highest teacher fidelity fitting each GPU VRAM cap. Verified exact full-vocabulary KL picks always "
        "outrank community top-K lower bounds; quarantined arms are excluded."
        if n_topk > 0
        else "Highest teacher fidelity (lowest exact full-vocabulary Macro KL) fitting each GPU VRAM cap. Quarantined arms are excluded."
    )
    all_arms_sub = (
        f"Includes {n_exact} verified exact full-vocabulary KL arms ranked first, followed by {n_topk} "
        "community top-K lower-bound submissions (ranked separately; top-K lower bounds are not directly "
        "comparable to exact full-vocabulary KL)."
        if n_topk > 0
        else f"All {len(arms)} active arms are verified exact full-vocabulary KL evaluations "
        "(lower Macro KL is closer to the unmodified native teacher)."
    )
    is_nvme_page_fn = str(model_doc.get("offload_storage") or "").strip().lower() == "nvme" or fk == "ds41"
    if is_nvme_page_fn:
        frontier_note = (
            "Frontier badges: VRAM Frontier marks non-dominated arms on GPU VRAM vs Macro KL; "
            "Total Frontier marks non-dominated arms on Total Storage (GPU VRAM + NVMe-streamed Engram) vs Macro KL "
            "(hardware-tier qualification uses decoder VRAM because Engram streams from NVMe)."
        )
    else:
        frontier_note = (
            "Frontier badges: VRAM Frontier marks non-dominated arms on GPU VRAM vs Macro KL; "
            "Total Frontier marks non-dominated arms on Total Footprint (GPU VRAM + System RAM offload) vs Macro KL."
        )
    footnote_parts = [frontier_note]
    if n_topk > 0:
        footnote_parts.append(
            "Method note: Verified Exact Full-Vocab rows measure exact FP64 full-vocabulary KL divergence across "
            "the 10-domain corpus. Community Top-K Lower Bound rows are computed from public API top-K logprobs "
            "(KL_lower_bound <= KL_exact), are not directly comparable to exact full-vocabulary KL, and are "
            "ranked in a separate tier below verified exact arms."
        )
    table_footnote = " ".join(footnote_parts)

    sibling_links = " ".join(
        f'<a class="model-link{" current" if k == fk else ""}" href="../{_esc(k)}/">{_esc(m["display_name"])} ({int(m["arms_count"])})</a>'
        for k, m in all_models.items()
    )

    teacher_link = (
        f'<a href="https://huggingface.co/{_esc(teacher_repo)}" target="_blank" rel="noopener noreferrer"><code>{_esc(teacher_repo)}</code></a>'
        if teacher_repo and "/" in teacher_repo
        else f"<code>{_esc(teacher_repo or display)}</code>"
    )
    priv_banner = (
        ""
        if public
        else '<div class="priv-banner" role="alert"><div class="wrap">LOCAL PREVIEW: DO NOT PUBLISH</div></div>'
    )

    return f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_esc(title)}</title>
  <meta name="description" content="{_esc(description)}">
  <meta name="theme-color" content="#FF6B1A">
  <link rel="canonical" href="{_esc(canonical_url)}">
  <link rel="alternate" type="application/json" title="{_esc(display)} QuantMark JSON API" href="{_esc(api_url)}">
  <link rel="alternate" type="text/plain" title="QuantMark LLMs Guide" href="{_esc(base)}/llms.txt">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="Kindling AI QuantMark">
  <meta property="og:url" content="{_esc(canonical_url)}">
  <meta property="og:title" content="{_esc(title)}">
  <meta property="og:description" content="{_esc(description)}">
  <meta property="og:image" content="{_esc(OG_IMAGE_URL)}">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="{_esc(title)}">
  <meta name="twitter:description" content="{_esc(description)}">
  <meta name="twitter:image" content="{_esc(OG_IMAGE_URL)}">
  <link rel="icon" href="../../assets/favicon.svg" type="image/svg+xml">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
{_ANALYTICS_SNIPPET}
  <script type="application/ld+json">{_safe_json_ld(json_ld)}</script>
  <style>
    :root {{
      --ink: #16130F;
      --canvas: #13100D;
      --surface-1: #181410;
      --surface-2: #1E1914;
      --paper: #F2EDE4;
      --muted: #A39A8C;
      --dim: #7D7468;
      --ember: #FF6B1A;
      --amber: #FFC24A;
      --white-hot: #FFF6E3;
      --good: #6EE7A0;
      --good-bg: rgba(110, 231, 160, 0.13);
      --warn: #FFC24A;
      --warn-bg: rgba(255, 194, 74, 0.14);
      --bad: #EF6A50;
      --bad-bg: rgba(239, 106, 80, 0.16);
      --line: rgba(242, 237, 228, 0.10);
      --line-strong: rgba(242, 237, 228, 0.18);
      --font-display: "Space Grotesk", ui-sans-serif, system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
      color-scheme: dark;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background:
        radial-gradient(900px 420px at 85% -6%, rgba(255, 107, 26, 0.11), transparent 60%),
        var(--canvas);
      color: var(--paper);
      font-family: var(--font-display);
      font-size: 15px;
      line-height: 1.5;
      min-height: 100vh;
    }}
    a {{ color: var(--amber); text-decoration: none; }}
    a:hover {{ color: var(--white-hot); text-decoration: underline; }}
    code, .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 0 20px; }}
    .priv-banner {{ background: #3b1708; color: var(--amber); font-size: 13px; padding: 8px 0; border-bottom: 1px solid var(--ember); }}
    .site-header {{ position: sticky; top: 0; z-index: 20; background: rgba(19, 16, 13, 0.92); backdrop-filter: blur(10px); border-bottom: 1px solid var(--line); }}
    .header-row {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; min-height: 60px; flex-wrap: wrap; padding: 8px 0; }}
    .brand {{ display: inline-flex; align-items: center; gap: 10px; color: var(--white-hot); font-weight: 700; text-decoration: none; }}
    .brand-sep {{ width: 1px; height: 20px; background: var(--line-strong); }}
    .nav {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; font-size: 14px; }}
    .nav a {{ color: var(--muted); }}
    .nav a:hover {{ color: var(--white-hot); }}
    .hero {{ padding: 28px 0 20px; }}
    .kicker {{ font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ember); font-weight: 600; margin-bottom: 8px; }}
    h1 {{ margin: 0 0 10px; font-size: clamp(26px, 4vw, 38px); line-height: 1.15; color: var(--white-hot); }}
    .lede {{ margin: 0 0 16px; color: var(--muted); max-width: 78ch; }}
    .cta-row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 16px 0 14px; }}
    .btn {{ display: inline-flex; align-items: center; gap: 8px; padding: 10px 16px; border-radius: 9px; font-weight: 600; font-size: 14px; border: 1px solid var(--line-strong); background: var(--surface-2); color: var(--paper); text-decoration: none; }}
    .btn:hover {{ border-color: var(--amber); color: var(--white-hot); text-decoration: none; }}
    .btn-primary {{ background: var(--ember); border-color: var(--ember); color: var(--ink); }}
    .btn-primary:hover {{ background: var(--amber); border-color: var(--amber); color: var(--ink); }}
    .cli-box {{ display: inline-block; max-width: 100%; overflow-wrap: anywhere; background: var(--surface-1); border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; font-size: 12.5px; color: var(--paper); }}
    .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 18px 0; }}
    .stat {{ background: var(--surface-1); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; }}
    .stat-k {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
    .stat-v {{ font-size: 18px; font-weight: 700; color: var(--white-hot); margin-top: 3px; }}
    .stat-sub {{ font-size: 12px; color: var(--dim); margin-top: 2px; }}
    .panel {{ background: var(--surface-1); border: 1px solid var(--line); border-radius: 12px; padding: 18px; margin: 18px 0; }}
    .panel h2 {{ margin: 0 0 6px; font-size: 18px; color: var(--white-hot); }}
    .sub {{ margin: 0 0 14px; font-size: 13.5px; color: var(--muted); }}
    .table-wrap {{ width: 100%; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
    th {{ text-align: left; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); padding: 9px 10px; border-bottom: 1px solid var(--line-strong); white-space: nowrap; }}
    td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
    tr:hover td {{ background: rgba(255, 107, 26, 0.06); }}
    .dim {{ color: var(--muted); font-size: 12px; }}
    .good {{ color: var(--good); font-weight: 600; }}
    .slug-sub {{ font-size: 11.5px; color: var(--dim); margin-top: 2px; }}
    .badge {{ display: inline-block; font-size: 11px; font-weight: 600; padding: 1px 6px; border-radius: 5px; vertical-align: middle; }}
    .badge.fmt {{ background: var(--surface-2); border: 1px solid var(--line-strong); color: var(--paper); }}
    .badge.frontier {{ background: rgba(255, 107, 26, 0.16); color: var(--amber); border: 1px solid rgba(255, 107, 26, 0.4); }}
    .badge.frontier-total {{ background: rgba(110, 231, 160, 0.14); color: var(--good); border: 1px solid rgba(110, 231, 160, 0.38); }}
    .badge.exact {{ background: rgba(110, 231, 160, 0.12); color: var(--good); border: 1px solid rgba(110, 231, 160, 0.30); white-space: nowrap; }}
    .badge.comm {{ background: var(--warn-bg); color: var(--warn); white-space: nowrap; }}
    .table-footnote {{ margin: 12px 0 0; font-size: 12.5px; color: var(--muted); line-height: 1.5; }}
    .badge.bm-ok {{ background: var(--good-bg); color: var(--good); }}
    .badge.bm-base {{ background: rgba(245, 194, 72, 0.16); color: #f5c248; border: 1px solid rgba(245, 194, 72, 0.42); }}
    .badge.bm-warn {{ background: var(--warn-bg); color: var(--warn); }}
    .badge.bm-bad {{ background: var(--bad-bg); color: var(--bad); }}
    .pills-cell {{ min-width: 190px; }}
    .uc-pill {{ display: inline-block; font-family: var(--font-mono); font-size: 11px; padding: 1px 5px; border-radius: 4px; margin: 1px 2px 1px 0; }}
    .pill-good {{ background: var(--good-bg); color: var(--good); }}
    .pill-warn {{ background: var(--warn-bg); color: var(--warn); }}
    .pill-bad {{ background: var(--bad-bg); color: var(--bad); }}
    .models-nav {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
    .model-link {{ padding: 6px 10px; border-radius: 8px; border: 1px solid var(--line); background: var(--surface-2); color: var(--paper); font-size: 13px; }}
    .model-link.current {{ border-color: var(--ember); color: var(--white-hot); background: rgba(255, 107, 26, 0.15); }}
    .site-footer {{ margin-top: 32px; padding: 20px 0 32px; border-top: 1px solid var(--line); font-size: 13px; color: var(--muted); }}
    .footer-row {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
    .footer-links {{ display: flex; gap: 14px; flex-wrap: wrap; }}
  </style>
</head>
<body>
  {priv_banner}
  <header class="site-header">
    <div class="wrap header-row">
      <a class="brand" href="../../">
        <img src="../../assets/kindling-lockup-on-dark.svg" alt="Kindling AI" height="26">
        <span class="brand-sep"></span>
        <span>QuantMark</span>
      </a>
      <nav class="nav" aria-label="Primary">
        <a href="../../?model={_esc(fk)}">Interactive Chart</a>
        <a href="../../">All Models</a>
        <a href="../../about.html">About</a>
        <a href="../../llms.txt">llms.txt</a>
        <a href="../../api/v1/models/{_esc(fk)}.json">Model JSON</a>
        <a href="{_esc(REPO_URL)}" target="_blank" rel="noopener">GitHub</a>
      </nav>
    </div>
  </header>

  <main class="wrap">
    <section class="hero">
      <div class="kicker">QuantMark KL Benchmark · Model Quantization Guide</div>
      <h1>Best {_esc(display)} Quants</h1>
      <p class="lede">{_esc(lede_text)}</p>
      <div class="cta-row">
        <a class="btn btn-primary" href="../../?model={_esc(fk)}">Open Interactive Chart</a>
        <a class="btn" href="../../api/v1/models/{_esc(fk)}.json">Model JSON API</a>
        <a class="btn" href="../../llms.txt">Agent Guide (llms.txt)</a>
      </div>
      <div class="cli-box mono">{_esc(cli_cmd)}</div>

      <div class="stats-grid">
        <div class="stat">
          <div class="stat-k">Base Teacher</div>
          <div class="stat-v" style="font-size:14px;">{teacher_link}</div>
          <div class="stat-sub">{_esc(teacher_prec)}</div>
        </div>
        <div class="stat">
          <div class="stat-k">Active Quants</div>
          <div class="stat-v mono">{len(arms)}</div>
          <div class="stat-sub">{_esc(active_sub)}</div>
        </div>
        <div class="stat">
          <div class="stat-k">Top Fidelity</div>
          <div class="stat-v mono good">{_fmt_fid(top_pick.get('fidelity_pct')) if top_pick else '-'}</div>
          <div class="stat-sub">{_esc(top_pick['display_label']) if top_pick else '-'}</div>
        </div>
        <div class="stat">
          <div class="stat-k">Architecture</div>
          <div class="stat-v" style="font-size:14px;">{_esc(arch or display)}</div>
          <div class="stat-sub">VRAM {f'{min_v:.1f}-{max_v:.1f} GiB' if (min_v is not None and max_v is not None) else '-'}</div>
        </div>
      </div>
    </section>

    <section class="panel" aria-labelledby="vram-tiers-h">
      <h2 id="vram-tiers-h">Best {_esc(display)} Quants by GPU VRAM Tier</h2>
      <p class="sub">{_esc(vram_tiers_sub)}</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>VRAM Budget</th><th>Best Quant</th><th>Provider</th><th>Fidelity</th><th>Macro KL</th><th>GPU VRAM</th><th>Total</th><th>BPW</th><th>Weights</th></tr>
          </thead>
          <tbody>
            {_tier_table_rows(vram_tier_rows)}
          </tbody>
        </table>
      </div>
    </section>
    {total_tier_section}

    <section class="panel" aria-labelledby="all-arms-h">
      <h2 id="all-arms-h">All {_esc(display)} Quants Compared ({len(arms)} Active)</h2>
      <p class="sub">{_esc(all_arms_sub)} Click <a href="../../?model={_esc(fk)}">Open Interactive Chart</a> for Pareto zoom, 10-domain breakdowns, and side-by-side comparisons.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Quant</th>
              <th>Provider</th>
              <th>Method</th>
              <th>Fidelity / KL</th>
              <th>GPU VRAM</th>
              <th>Total Footprint</th>
              <th>BPW</th>
              <th>Benchmax</th>
              <th>Use Cases</th>
              <th>Hugging Face</th>
            </tr>
          </thead>
          <tbody>
            {"".join(arm_rows_html)}
          </tbody>
        </table>
      </div>
      <p class="table-footnote">{_esc(table_footnote)}</p>
    </section>

    <section class="panel" aria-labelledby="other-models-h">
      <h2 id="other-models-h">Other Benchmarked Models on QuantMark</h2>
      <div class="models-nav">{sibling_links}</div>
    </section>
  </main>

  <footer class="site-footer">
    <div class="wrap footer-row">
      <span>Kindling AI · QuantMark Open Quantization Benchmark (Apache-2.0 License)</span>
      <div class="footer-links">
        <a href="../../?model={_esc(fk)}">Interactive Chart</a>
        <a href="../../">Leaderboard</a>
        <a href="../../about.html">About</a>
        <a href="../../llms.txt">llms.txt</a>
        <a href="../../api/v1/best.json">Best API JSON</a>
        <a href="../../api/v1/models/{_esc(fk)}.json">Model JSON</a>
        <a href="{_esc(REPO_URL)}" target="_blank" rel="noopener">GitHub</a>
      </div>
    </div>
  </footer>
</body>
</html>
"""


def _assert_no_em_dash(text: str, where: str) -> None:
    if "\u2014" in text or ("&m" + "dash;") in text or ("&#82" + "12;") in text:
        raise ValueError(f"Em-dash forbidden in generated artifact {where}")


def generate_seo_and_agent_artifacts(
    payload: dict[str, Any],
    out_dir: Path,
    *,
    public: bool = False,
    allow_public_fitq: bool = False,
    site_base_url: str = SITE_BASE_URL,
) -> dict[str, Any]:
    """Generate robots.txt, sitemap.xml, llms.txt, api/v1/*.json, and models/<family>/index.html."""
    out_dir = Path(out_dir)
    base = site_base_url.rstrip("/")
    best_doc, per_model_docs = build_agent_datasets(payload, site_base_url=base)
    model_keys = list(best_doc["models"].keys())

    # Fail closed BEFORE touching disk if 0 active models would wipe populated SEO/agent model outputs
    api_v1_dir = out_dir / "api" / "v1"
    api_models_dir = api_v1_dir / "models"
    models_html_root = out_dir / "models"
    if not model_keys:
        has_existing_models = (
            (api_models_dir.is_dir() and any(api_models_dir.glob("*.json")))
            or (
                models_html_root.is_dir()
                and any(child.is_dir() for child in models_html_root.iterdir())
            )
        )
        if has_existing_models:
            raise ValueError(
                f"Refusing to wipe existing model JSON/HTML artifacts in {out_dir} with 0 active models"
            )

    # Pre-build and validate EVERY artifact in memory BEFORE writing or deleting anything on disk
    robots_txt = build_robots_txt(site_base_url=base)
    _assert_no_em_dash(robots_txt, "robots.txt")
    rc.assert_clean(robots_txt, public=public, where="robots.txt", allow_public_fitq=allow_public_fitq)

    sitemap_xml = build_sitemap_xml(
        model_keys,
        generated_at_utc=str(payload.get("generated_at_utc") or ""),
        site_base_url=base,
    )
    _assert_no_em_dash(sitemap_xml, "sitemap.xml")
    rc.assert_clean(sitemap_xml, public=public, where="sitemap.xml", allow_public_fitq=allow_public_fitq)

    llms_txt = build_llms_txt(best_doc, site_base_url=base)
    _assert_no_em_dash(llms_txt, "llms.txt")
    rc.assert_clean(llms_txt, public=public, where="llms.txt", allow_public_fitq=allow_public_fitq)

    best_json = json.dumps(best_doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    _assert_no_em_dash(best_json, "api/v1/best.json")
    rc.assert_clean(best_json, public=public, where="api/v1/best.json", allow_public_fitq=allow_public_fitq)

    per_model_json_texts: dict[str, str] = {}
    per_model_html_texts: dict[str, str] = {}
    for fk, mdoc in per_model_docs.items():
        mjson = json.dumps(mdoc, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        where_json = f"api/v1/models/{fk}.json"
        _assert_no_em_dash(mjson, where_json)
        rc.assert_clean(mjson, public=public, where=where_json, allow_public_fitq=allow_public_fitq)
        per_model_json_texts[fk] = mjson

        page_html = build_model_page_html(
            mdoc,
            best_doc["models"],
            public=public,
            site_base_url=base,
        )
        where_html = f"models/{fk}/index.html"
        _assert_no_em_dash(page_html, where_html)
        rc.assert_clean(page_html, public=public, where=where_html, allow_public_fitq=allow_public_fitq)
        per_model_html_texts[fk] = page_html

    # All outputs validated cleanly -> commit writes and prune stale artifacts
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "robots.txt").write_text(robots_txt, encoding="utf-8")
    (out_dir / "sitemap.xml").write_text(sitemap_xml, encoding="utf-8")
    (out_dir / "llms.txt").write_text(llms_txt, encoding="utf-8")

    api_models_dir.mkdir(parents=True, exist_ok=True)
    (api_v1_dir / "best.json").write_text(best_json, encoding="utf-8")

    expected_model_json = {f"{fk}.json" for fk in model_keys}
    for stale_json in api_models_dir.glob("*.json"):
        if stale_json.name not in expected_model_json:
            stale_json.unlink()

    for fk, mjson in per_model_json_texts.items():
        (api_models_dir / f"{fk}.json").write_text(mjson, encoding="utf-8")

    models_html_root.mkdir(parents=True, exist_ok=True)
    expected_dirs = set(model_keys)
    for child in models_html_root.iterdir():
        if child.is_dir() and child.name not in expected_dirs:
            shutil.rmtree(child)

    for fk, page_html in per_model_html_texts.items():
        mdir = models_html_root / fk
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "index.html").write_text(page_html, encoding="utf-8")

    return best_doc


# ---------------------------------------------------------------------------
# `quantmark best` CLI
# ---------------------------------------------------------------------------


def _fetch_json_url(url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "quantmark-cli/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from {url}")
    return data


def _local_fallback_best_paths() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[2]
    cands = [
        repo_root / "site" / "api" / "v1" / "best.json",
        Path.cwd() / "site" / "api" / "v1" / "best.json",
    ]
    out: list[Path] = []
    seen: set[Path] = set()
    for p in cands:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def _load_source_json(source: str | None) -> tuple[dict[str, Any], str]:
    """Load best.json / model.json / leaderboard.json from explicit source or live URL with local fallback."""
    if source:
        if source.startswith(("http://", "https://")):
            return _fetch_json_url(source, timeout=10.0), source
        p = Path(source)
        if p.is_dir():
            if (p / "api" / "v1" / "best.json").is_file():
                p = p / "api" / "v1" / "best.json"
            elif (p / "best.json").is_file():
                p = p / "best.json"
        if not p.is_file():
            raise FileNotFoundError(f"QuantMark source file not found: {source}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {p}")
        return data, str(p)

    # Default: try live GitHub Pages API, fall back to local site/api/v1/best.json
    try:
        return _fetch_json_url(DEFAULT_LIVE_BEST_URL, timeout=3.0), DEFAULT_LIVE_BEST_URL
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        for lp in _local_fallback_best_paths():
            if lp.is_file():
                data = json.loads(lp.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data, str(lp)
        raise RuntimeError(
            f"Unable to fetch {DEFAULT_LIVE_BEST_URL} and no local fallback found at site/api/v1/best.json. "
            "Pass --source <path_or_url>."
        )


def _try_load_sibling_model_doc(source_ref: str, family_key: str) -> dict[str, Any] | None:
    """When source is best.json, try loading sibling models/<family>.json for full arm filtering."""
    try:
        if source_ref.startswith(("http://", "https://")):
            if source_ref.endswith(f"/models/{family_key}.json"):
                return None
            url = urljoin(source_ref, f"models/{family_key}.json")
            doc = _fetch_json_url(url, timeout=4.0)
            if isinstance(doc.get("arms"), list):
                return doc
            return None
        p = Path(source_ref)
        sib = p.parent / "models" / f"{family_key}.json"
        if sib.is_file():
            doc = json.loads(sib.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("arms"), list):
                return doc
    except Exception:
        return None
    return None


def _resolve_model_key(query: str, models: dict[str, dict[str, Any]]) -> str:
    q = query.strip().lower()
    if not q:
        raise ValueError("Empty --model argument.")
    if q in models:
        return q
    alias_target = _MODEL_ALIASES.get(q)
    if alias_target and alias_target in models:
        return alias_target
    # Exact match on display_name / short_name / teacher_repo
    for fk, m in models.items():
        names = (
            fk.lower(),
            str(m.get("display_name") or "").lower(),
            str(m.get("short_name") or "").lower(),
            str(m.get("teacher_repo") or "").lower(),
        )
        if q in names:
            return fk
    # Substring match
    hits = [
        fk
        for fk, m in models.items()
        if q in fk.lower()
        or q in str(m.get("display_name") or "").lower()
        or q in str(m.get("teacher_repo") or "").lower()
    ]
    if len(hits) == 1:
        return hits[0]
    avail = ", ".join(sorted(models.keys()))
    if len(hits) > 1:
        raise ValueError(f"Ambiguous --model {query!r}; matches: {', '.join(hits)}. Available: {avail}")
    raise ValueError(f"Unknown --model {query!r}. Available models: {avail}")


def _validate_positive_finite(val: Any, flag: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{flag} must be a finite positive number (GiB), got {val!r}.")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{flag} must be a finite positive number (GiB), got {val!r}.")
    return f


def _match_finite_tier_key(budget_gib: float) -> str | None:
    for tname, cap in VRAM_TIERS:
        if cap is not None and abs(budget_gib - cap) <= 1e-9:
            return tname
    return None


def _expected_sibling_model_ref(source_ref: str, family_key: str) -> str:
    if source_ref.startswith(("http://", "https://")):
        return urljoin(source_ref, f"models/{family_key}.json")
    if source_ref:
        return str(Path(source_ref).parent / "models" / f"{family_key}.json")
    return f"api/v1/models/{family_key}.json"


def query_best_quant(
    data: dict[str, Any],
    *,
    model: str,
    vram_gib: float | None = None,
    total_gib: float | None = None,
    fmt: str = "any",
    top: int = 1,
    source_ref: str = "",
) -> dict[str, Any]:
    """Query the best matching quant(s) from best.json, model.json, or leaderboard.json."""
    vram_clean = _validate_positive_finite(vram_gib, "--vram")
    total_clean = _validate_positive_finite(total_gib, "--total-gib")
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise ValueError(f"--top must be a positive integer >= 1, got {top!r}.")

    # Support raw leaderboard.json directly too
    if isinstance(data.get("arms"), list) and isinstance(data.get("models"), list):
        best_doc, per_model_docs = build_agent_datasets(data)
        models = best_doc["models"]
        fk = _resolve_model_key(model, models)
        model_entry = per_model_docs[fk]
    elif data.get("schema_version") == "quantmark-agent-model-v1" and isinstance(data.get("arms"), list):
        fk = str(data.get("key") or "")
        _resolve_model_key(model, {fk: data})
        model_entry = data
    elif isinstance(data.get("models"), dict):
        models = data["models"]
        fk = _resolve_model_key(model, models)
        model_entry = models[fk]
        # Load sibling models/<family>.json when available for exact arbitrary filtering
        sib = _try_load_sibling_model_doc(source_ref, fk) if source_ref else None
        if sib is not None:
            model_entry = sib
    else:
        raise ValueError("Unrecognized QuantMark JSON format (expected api/v1/best.json, models/<family>.json, or leaderboard.json).")

    target_fmt = _normalize_format_query(fmt)

    # Full per-model arm list available: filter and rank across all active arms
    is_nvme_offload = str(model_entry.get("offload_storage") or "").strip().lower() == "nvme" or fk == "ds41"
    if isinstance(model_entry.get("arms"), list):
        cands_by_slug: dict[str, dict[str, Any]] = {}
        for p in model_entry["arms"]:
            if isinstance(p, dict) and p.get("slug") and not is_quarantined_arm(p):
                cands_by_slug[str(p["slug"])] = p
        cands = list(cands_by_slug.values())

        filtered: list[dict[str, Any]] = []
        for p in cands:
            pv = _finite_float(p.get("gpu_vram_gib"))
            pt = pv if is_nvme_offload else _finite_float(p.get("total_footprint_gib"))
            if vram_clean is not None and (pv is None or pv > vram_clean + 1e-9):
                continue
            if total_clean is not None and (pt is None or pt > total_clean + 1e-9):
                continue
            if target_fmt != "any":
                pfmt = _normalize_format_query(str(p.get("format") or ""))
                if pfmt != target_fmt:
                    continue
            filtered.append(p)

        filtered.sort(key=_pick_rank_key)
        picks = filtered[:top]
        result: dict[str, Any] = {
            "found": bool(picks),
            "model": fk,
            "display_name": str(model_entry.get("display_name") or fk),
            "source": source_ref,
            "query": {
                "vram_gib": vram_clean,
                "total_gib": total_clean,
                "format": target_fmt,
            },
            "matches_count": len(filtered),
            "pick": picks[0] if picks else None,
        }
        if is_nvme_offload:
            result["offload_storage"] = "nvme"
        if top > 1:
            result["picks"] = picks
        if not picks:
            min_v = min((_finite_float(c.get("gpu_vram_gib")) for c in cands if _finite_float(c.get("gpu_vram_gib")) is not None), default=None)
            min_t = (
                min_v
                if is_nvme_offload
                else min((_finite_float(c.get("total_footprint_gib")) for c in cands if _finite_float(c.get("total_footprint_gib")) is not None), default=None)
            )
            min_t_label = f"Total {_fmt_gib(min_t)} (NVMe-streamed table excluded)" if is_nvme_offload else f"Total {_fmt_gib(min_t)}"
            result["reason"] = (
                f"No {model_entry.get('display_name') or fk} quant matched "
                f"(vram<={vram_clean}, total<={total_clean}, format={target_fmt}). "
                f"Smallest available: VRAM {_fmt_gib(min_v)}, {min_t_label}."
            )
        return result

    # Summary best.json only (sibling models/<family>.json missing or unfetchable):
    # Fail closed unless the query matches one of the exact precomputed single-winner tables.
    direct: dict[str, Any] | None = None
    exact_summary_hit = False
    if top == 1:
        if vram_clean is None and total_clean is None and target_fmt == "any":
            bucket = model_entry.get("best_by_vram_tier")
            if isinstance(bucket, dict) and "unbounded" in bucket:
                direct = bucket.get("unbounded")
                exact_summary_hit = True
        elif vram_clean is not None and total_clean is None and target_fmt == "any":
            tier_key = _match_finite_tier_key(vram_clean)
            bucket = model_entry.get("best_by_vram_tier")
            if tier_key is not None and isinstance(bucket, dict) and tier_key in bucket:
                direct = bucket.get(tier_key)
                exact_summary_hit = True
        elif vram_clean is None and total_clean is not None and target_fmt == "any":
            tier_key = _match_finite_tier_key(total_clean)
            bucket = model_entry.get("best_by_total_tier")
            if tier_key is not None and isinstance(bucket, dict) and tier_key in bucket:
                direct = bucket.get(tier_key)
                exact_summary_hit = True
        elif vram_clean is None and total_clean is None and target_fmt != "any":
            bucket = model_entry.get("best_by_format")
            if isinstance(bucket, dict):
                direct = bucket.get(target_fmt)
                exact_summary_hit = True

    if not exact_summary_hit:
        expected_sib = _expected_sibling_model_ref(source_ref, fk)
        raise ValueError(
            f"Complete per-model arm dataset ({expected_sib}) is unavailable and required for "
            f"arbitrary filters or --top > 1 (model={fk!r}, vram={vram_clean}, total_gib={total_clean}, "
            f"format={target_fmt}, top={top}). Provide sibling api/v1/models/{fk}.json or pass "
            f"--source path/to/models/{fk}.json or leaderboard.json."
        )

    if direct is not None and is_quarantined_arm(direct):
        raise ValueError(f"Summary entry for {fk!r} referenced a quarantined arm; refusing partial fallback.")

    res_summary: dict[str, Any] = {
        "found": direct is not None,
        "model": fk,
        "display_name": str(model_entry.get("display_name") or fk),
        "source": source_ref,
        "query": {
            "vram_gib": vram_clean,
            "total_gib": total_clean,
            "format": target_fmt,
        },
        "matches_count": None if direct is not None else 0,
        "pick": direct,
    }
    if direct is None:
        res_summary["reason"] = (
            f"No {model_entry.get('display_name') or fk} quant matched "
            f"(vram<={vram_clean}, total<={total_clean}, format={target_fmt})."
        )
    return res_summary


def cli_best(argv: list[str] | None = None) -> int:
    """CLI entry point for `quantmark best`."""
    ap = argparse.ArgumentParser(
        prog="quantmark best",
        description="Find the best QuantMark quantization for a model, VRAM/total memory budget, and format.",
    )
    ap.add_argument("--model", "-m", default=None, help="Model family key or name (e.g. qwen4, glm53, glm54, qwen38, mistral5-nano, gemma4-26b, gemma4-31b, muse-glimmer-30b, ds41)")
    ap.add_argument("--vram", type=float, default=None, help="Maximum GPU VRAM budget in GiB (e.g. 24)")
    ap.add_argument(
        "--total-gib",
        type=float,
        default=None,
        help="Maximum total runtime memory budget in GiB (GPU VRAM + System RAM offload, or GPU VRAM only for NVMe-streamed tables like ds41; e.g. 64)",
    )
    ap.add_argument("--format", dest="fmt", default="any", help="Quant format filter: any, gguf, exlr8, fitq, fitq2, exl3, fp8, nvfp4, int4, int8, lamq, mlx")
    ap.add_argument("--top", type=int, default=1, help="Number of top matching picks to return (default: 1)")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON")
    ap.add_argument("--list-models", action="store_true", help="List available active model families and exit")
    ap.add_argument(
        "--source",
        default=None,
        help=f"Optional local file/dir or URL (default: {DEFAULT_LIVE_BEST_URL} with local site/api/v1/best.json fallback)",
    )
    args = ap.parse_args(argv)

    try:
        data, src_ref = _load_source_json(args.source)
    except Exception as exc:
        if args.as_json:
            print(json.dumps({"found": False, "error": str(exc)}, indent=2, allow_nan=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.list_models:
        if isinstance(data.get("arms"), list) and isinstance(data.get("models"), list):
            best_doc, _ = build_agent_datasets(data)
            models_map = best_doc["models"]
        elif isinstance(data.get("models"), dict):
            models_map = data["models"]
        elif data.get("schema_version") == "quantmark-agent-model-v1":
            models_map = {str(data.get("key") or "model"): data}
        else:
            models_map = {}
        rows = [
            {
                "key": fk,
                "display_name": m.get("display_name"),
                "teacher_repo": m.get("teacher_repo"),
                "arms_count": m.get("arms_count"),
                "formats": m.get("formats") or [],
            }
            for fk, m in models_map.items()
        ]
        if args.as_json:
            print(json.dumps({"source": src_ref, "models": rows}, indent=2, allow_nan=False))
        else:
            print(f"QuantMark active models (source: {src_ref}):")
            for r in rows:
                print(
                    f"  {r['key']:15s}  {str(r['display_name']):26s}  "
                    f"{int(r['arms_count'] or 0):3d} quants  formats={','.join(r['formats'])}"
                )
        return 0

    if not args.model or not str(args.model).strip():
        msg = "--model is required unless --list-models is passed."
        if args.as_json:
            print(json.dumps({"found": False, "error": msg}, indent=2, allow_nan=False))
            return 2
        ap.error(msg)

    try:
        res = query_best_quant(
            data,
            model=args.model,
            vram_gib=args.vram,
            total_gib=args.total_gib,
            fmt=args.fmt,
            top=args.top,
            source_ref=src_ref,
        )
    except ValueError as exc:
        if args.as_json:
            print(json.dumps({"found": False, "error": str(exc)}, indent=2, allow_nan=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if res["found"] else 1

    if not res["found"]:
        print(res.get("reason") or "No matching quant found.", file=sys.stderr)
        return 1

    picks = res.get("picks") or ([res["pick"]] if res["pick"] else [])
    q_parts = []
    if args.vram is not None:
        q_parts.append(f"VRAM <= {args.vram:g} GiB")
    if args.total_gib is not None:
        q_parts.append(f"Total <= {args.total_gib:g} GiB")
    if res["query"]["format"] != "any":
        q_parts.append(f"format = {res['query']['format'].upper()}")
    q_desc = ", ".join(q_parts) if q_parts else "unbounded"
    match_suffix = (
        f"[{res['matches_count']} matching]"
        if res.get("matches_count") is not None
        else "[summary pick]"
    )

    print(f"Best {res['display_name']} quant ({q_desc}) {match_suffix}:")
    is_nvme_res = str(res.get("offload_storage") or "").strip().lower() == "nvme" or str(res.get("model") or "") == "ds41"
    for idx, p in enumerate(picks, start=1):
        prefix = f"#{idx} " if len(picks) > 1 else ""
        ram = float(p.get("ram_offload_gib") or 0.0)
        if ram > 0.01 and p.get("gpu_vram_gib") is not None and p.get("total_footprint_gib") is not None:
            if is_nvme_res:
                mem = f"{p['gpu_vram_gib']:.2f} GiB VRAM + {ram:.2f} GiB NVMe (Engram) = {p['total_footprint_gib']:.2f} GiB storage"
            else:
                mem = f"{p['gpu_vram_gib']:.2f} GiB VRAM + {ram:.2f} GiB RAM = {p['total_footprint_gib']:.2f} GiB total"
        else:
            mem = f"{_fmt_gib(p.get('gpu_vram_gib'), 2)} VRAM"
        pills = p.get("use_case_pills") or {}
        pills_str = " ".join(f"{k.upper()}:{v:.1f}%" for k, v in pills.items()) if pills else "n/a"
        print(f"  {prefix}{p['display_label']} ({p['slug']})")
        print(
            f"  Fidelity: {_fmt_fid(p.get('fidelity_pct'))} (Macro KL {_fmt_kl(p.get('macro_all_kl'))}) | "
            f"Format: {str(p.get('format') or '').upper()} | Provider: {p.get('provider') or '-'}"
        )
        print(
            f"  Memory:   {mem} | Eff BPW: {p['effective_bpw']:.2f}"
            if p.get("effective_bpw") is not None
            else f"  Memory:   {mem}"
        )
        print(f"  Status:   Benchmax={p.get('benchmax_status')} | Trust={p.get('trust_tier')} | Pills: {pills_str}")
        if p.get("hf_direct_url"):
            print(f"  HF URL:   {p['hf_direct_url']}")
        elif p.get("hf_repo"):
            print(f"  HF Repo:  {p['hf_repo']} ({p.get('revision') or 'main'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_best())
