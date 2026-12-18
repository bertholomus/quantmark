#!/usr/bin/env python3
"""1-command QuantMark v1.0 unbiased leaderboard + Pareto frontier + @2x card builder.

Auto-discovers every completed `<arm>` directory containing `scores/summary.json`,
optional community submission JSONs under `--submissions-dir`, and every paired diff
`compare_*.json` under `--results-dir`. Computes per-model Effective BPW Pareto
frontiers + `delta_bpw_eq`, renders `@2x` Retina summary PNG cards via `render_card.py`,
writes normalized `data/leaderboard.json`, and generates a clean, minimal, unbiased
QuantMark leaderboard UI (simple front end, full 10-domain + compare + technical
appendix details in the back).

Default mode builds a private preview (bannered DO NOT PUBLISH).
Pass `--public` to export a scrubbed public-release bundle that excludes internal
methods and passes public hygiene checks with 0 violations.

CLI:
    python3 quant/kl_eval/build_leaderboard.py --public --out-dir results/public-leaderboard
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Support both `python3 quant/kl_eval/build_leaderboard.py` and `python3 -m quant.kl_eval.build_leaderboard`
if __package__:
    from . import render_card as rc
    from . import validate_submission as vs
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import render_card as rc
    import validate_submission as vs

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_OUT_DIR = DEFAULT_RESULTS_DIR / "hub-leaderboard"
DEFAULT_ASSETS_SRC = REPO_ROOT / "sites" / "kindling" / "assets"

FAMILY_BUCKET_MAP = {
    "qwen4": ("qwen4", "Qwen4-35B-A3B", "Qwen4-35B-A3B"),
    "qwen4-35b-a3b": ("qwen4", "Qwen4-35B-A3B", "Qwen4-35B-A3B"),
    "ds41": ("ds41", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1214"),
    "ds4.1": ("ds41", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1214"),
    "deepseek-v4.1-flash-1214": ("ds41", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1214"),
    "glm53": ("glm53", "GLM-5.3-Flash", "GLM-5.3-Flash"),
    "glm-5.3-flash": ("glm53", "GLM-5.3-Flash", "GLM-5.3-Flash"),
    "glm53-full": ("glm53-full", "GLM-5.3", "GLM-5.3"),
    "glm-5.3": ("glm53-full", "GLM-5.3", "GLM-5.3"),
    "qwen3.8-27b": ("qwen38", "Qwen3.8-27B", "Qwen3.8-27B"),
    "qwen38": ("qwen38", "Qwen3.8-27B", "Qwen3.8-27B"),
    "kimi": ("kimi", "Kimi-K3.1-Pro", "Kimi-K3.1-Pro"),
    "kimi-k3.1-pro": ("kimi", "Kimi-K3.1-Pro", "Kimi-K3.1-Pro"),
    "mistral5-nano": ("mistral5-nano", "Mistral-5-Nano-95B", "Mistral-5-Nano-95B"),
    "mistral-5-nano": ("mistral5-nano", "Mistral-5-Nano-95B", "Mistral-5-Nano-95B"),
    "mistral5-flash": ("mistral5-flash", "Mistral-5-Flash-422B", "Mistral-5-Flash-422B"),
    "mistral-5-flash": ("mistral5-flash", "Mistral-5-Flash-422B", "Mistral-5-Flash-422B"),
    "gemma4": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma-4": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma4-26b": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma4_26b": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma-4-26b-a4b": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma-4-26b-a4b-it": ("gemma4-26b", "Gemma-4-26B-A4B", "Gemma-4-26B-A4B"),
    "gemma4-31b": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "gemma4_31b": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "gemma-4-31b": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "gemma-4-31b-it": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "gemma-4-31b-dense": ("gemma4-31b", "Gemma-4-31B", "Gemma-4-31B"),
    "llama4": ("llama4", "Llama-4-Scout", "Llama-4-Scout"),
    "qwen3.5": ("qwen35", "Qwen3.5-72B", "Qwen3.5-72B"),
    "minimax": ("minimax", "MiniMax-M2.5", "MiniMax-M2.5"),
    "inkling2": ("inkling2", "Inkling-2-Mini", "Inkling-2-Mini"),
    "inkling-2-mini": ("inkling2", "Inkling-2-Mini", "Inkling-2-Mini"),
}

MODEL_TEACHER_INFO: dict[str, dict[str, str]] = {
    "qwen4": {
        "display_name": "Qwen4-35B-A3B",
        "short_name": "Qwen4-35B-A3B",
        "teacher_repo": "Qwen/Qwen4-35B-A3B",
        "teacher_precision": "Native BF16",
        "arch_summary": "35B MoE (3B active, 256 experts + Per-Layer Embedding table)",
        "explainer": (
            "Scored token-for-token against native BF16 Qwen/Qwen4-35B-A3B teacher logits across "
            "the frozen QuantMark v1.0 suite (6 core + 4 held-out canary domains, 32K long-context, "
            "and the fast_core 10-domain prefix of full_standard). Lower Macro KL "
            "(higher Fidelity %) means closer agreement with the full-precision teacher."
        ),
    },
    "ds41": {
        "display_name": "DeepSeek-V4.1-Flash-1214",
        "short_name": "DeepSeek-V4.1-Flash",
        "teacher_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "teacher_precision": "FP8/FP4 checkpoint (BF16 compute)",
        "arch_summary": "Sparse MoE + Engram memory table (40 layers)",
        "explainer": (
            "Scored token-for-token against native DeepSeek-V4.1-Flash-1214 teacher logits "
            "(FP8/FP4 source checkpoint with BF16 compute) across the frozen QuantMark v1.0 suite "
            "(6 core + 4 held-out canary domains, 32K long-context, and the fast_core 10-domain prefix "
            "of full_standard). Lower Macro KL (higher Fidelity %) indicates closer teacher fidelity."
        ),
    },
    "glm53": {
        "display_name": "GLM-5.3-Flash",
        "short_name": "GLM-5.3-Flash",
        "teacher_repo": "zai-org/GLM-5.3-Flash-BF16",
        "teacher_precision": "Native BF16",
        "arch_summary": "Hybrid MoE teacher",
        "explainer": (
            "Scored token-for-token against native BF16 zai-org/GLM-5.3-Flash-BF16 teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard. "
            "Lower Macro KL (higher Fidelity %) means closer teacher agreement."
        ),
    },
    "qwen38": {
        "display_name": "Qwen3.8-27B",
        "short_name": "Qwen3.8-27B",
        "teacher_repo": "Qwen/Qwen3.8-27B",
        "teacher_precision": "Native BF16",
        "arch_summary": "27B dense transformer",
        "explainer": (
            "Scored token-for-token against native BF16 Qwen/Qwen3.8-27B teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "kimi": {
        "display_name": "Kimi-K3.1-Pro",
        "short_name": "Kimi-K3.1-Pro",
        "teacher_repo": "moonshotai/Kimi-K3.1-Pro",
        "teacher_precision": "Native FP8 / BF16",
        "arch_summary": "Large sparse MoE teacher",
        "explainer": (
            "Scored token-for-token against native moonshotai/Kimi-K3.1-Pro teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "glm53-full": {
        "display_name": "GLM-5.3",
        "short_name": "GLM-5.3",
        "teacher_repo": "zai-org/GLM-5.3",
        "teacher_precision": "Native BF16 / FP8",
        "arch_summary": "Flagship MoE teacher",
        "explainer": (
            "Scored token-for-token against native zai-org/GLM-5.3 teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "mistral5-nano": {
        "display_name": "Mistral-5-Nano-95B",
        "short_name": "Mistral-5-Nano",
        "teacher_repo": "mistralai/Mistral-5-Nano-95B",
        "teacher_precision": "Native BF16 / FP8",
        "arch_summary": "95B sparse MoE teacher",
        "explainer": (
            "Scored token-for-token against native Mistral-5-Nano-95B teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "mistral5-flash": {
        "display_name": "Mistral-5-Flash-422B",
        "short_name": "Mistral-5-Flash",
        "teacher_repo": "mistralai/Mistral-5-Flash-422B",
        "teacher_precision": "Native FP8 / BF16",
        "arch_summary": "422B sparse MoE teacher",
        "explainer": (
            "Scored token-for-token against native Mistral-5-Flash-422B teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "gemma4-26b": {
        "display_name": "Gemma-4-26B-A4B",
        "short_name": "Gemma-4-26B-A4B",
        "teacher_repo": "google/gemma-4-26B-A4B-it",
        "teacher_precision": "Native BF16",
        "arch_summary": "26B-A4B MoE teacher",
        "explainer": (
            "Scored token-for-token against native BF16 google/gemma-4-26B-A4B-it teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
    "gemma4-31b": {
        "display_name": "Gemma-4-31B",
        "short_name": "Gemma-4-31B",
        "teacher_repo": "google/gemma-4-31B-it",
        "teacher_precision": "Native BF16",
        "arch_summary": "31B dense transformer",
        "explainer": (
            "Scored token-for-token against native BF16 google/gemma-4-31B-it teacher logits across "
            "the frozen QuantMark v1.0 multi-domain corpus and fast_core 10-domain prefix of full_standard."
        ),
    },
}

DEFAULT_MODEL_TABS = ("qwen4", "qwen38", "ds41", "glm53", "gemma4-26b", "gemma4-31b", "kimi", "glm53-full", "mistral5-nano", "mistral5-flash")

# Kindling AI brand SVGs (embedded fallbacks keep standalone public exports 100% self-contained)
KINDLING_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#16130F"/>'
    '<g transform="translate(3 3) scale(0.216667)">'
    '<path d="M13 40 V26 L26 13 H40 M80 13 H94 L107 26 V40 M107 80 V94 L94 107 H80 M40 107 H26 L13 94 V80" '
    'fill="none" stroke="#F2EDE4" stroke-width="10.5" stroke-linecap="square" stroke-linejoin="miter"/>'
    '<path d="M61.14 29.08 L75.96 53.02 L82.80 71.26 L60.00 90.64 L37.20 71.26 L40.62 49.60 L53.16 59.86Z" fill="#FF6B1A"/>'
    '<path d="M60.00 56.44 L71.40 71.83 L60.00 87.22 L48.60 71.83Z" fill="#FFC24A"/>'
    "</g></svg>"
)

KINDLING_LOCKUP_ON_DARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="534.3" height="120" viewBox="0 0 534.3 120"><defs>'
    '<linearGradient id="k-tongue" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#FFC24A"/><stop offset="1" stop-color="#FF6B1A"/></linearGradient>'
    '<linearGradient id="k-flame-l" x1="0.2" y1="0" x2="0.8" y2="1">'
    '<stop offset="0" stop-color="#FFF6E3"/><stop offset="0.35" stop-color="#FFC24A"/>'
    '<stop offset="1" stop-color="#FF6B1A"/></linearGradient>'
    '<linearGradient id="k-flame-r" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#FF6B1A"/><stop offset="0.6" stop-color="#E11D48"/>'
    '<stop offset="1" stop-color="#9A1634"/></linearGradient>'
    '<linearGradient id="k-flame-core" x1="0.5" y1="0" x2="0.5" y2="1">'
    '<stop offset="0" stop-color="#FFF6E3"/><stop offset="0.65" stop-color="#FFC24A"/>'
    '<stop offset="1" stop-color="#FF6B1A"/></linearGradient></defs><g>'
    '<path d="M13 40 V26 L26 13 H40 M80 13 H94 L107 26 V40 M107 80 V94 L94 107 H80 M40 107 H26 L13 94 V80" '
    'fill="none" stroke="#F2EDE4" stroke-width="8.5" stroke-linecap="square" stroke-linejoin="miter"/>'
    '<path d="M40.96 49.80 L53.28 59.88 L60.00 90.12 L37.60 71.08Z" fill="url(#k-tongue)"/>'
    '<path d="M61.12 29.64 L53.28 59.88 L60.00 90.12Z" fill="url(#k-flame-l)"/>'
    '<path d="M61.12 29.64 L75.68 53.16 L82.40 71.08 L60.00 90.12Z" fill="url(#k-flame-r)"/>'
    '<path d="M60.00 56.52 L70.64 71.64 L60.00 86.76 L49.36 71.64Z" fill="url(#k-flame-core)"/></g><g>'
    '<path transform="translate(144.00 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 14.55L6.20 14.55L19.25 0.00L26.30 0.00L10.50 17.25L26.85 35.00L19.60 35.00L6.20 20.15L5.40 20.15L5.40 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(186.90 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(211.60 42.50)" d="M0.00 35.00L0.00 0.00L10.40 0.00L19.90 31.40L20.70 31.40L20.70 0.00L26.05 0.00L26.05 35.00L15.65 35.00L6.15 3.55L5.35 3.55L5.35 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(255.65 42.50)" d="M0.00 35.00L0.00 30.20L4.75 30.20L4.75 4.80L0.00 4.80L0.00 0.00L14.00 0.00Q20.95 0.00 24.70 3.55Q28.45 7.10 28.45 14.25L28.45 20.80Q28.45 27.95 24.70 31.48Q20.95 35.00 14.00 35.00ZM10.15 30.10L14.05 30.10Q23.05 30.10 23.05 20.95L23.05 14.05Q23.05 4.95 14.05 4.95L10.15 4.95Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(302.20 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 30.10L22.25 30.10L22.25 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(340.20 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(364.90 42.50)" d="M0.00 35.00L0.00 0.00L10.40 0.00L19.90 31.40L20.70 31.40L20.70 0.00L26.05 0.00L26.05 35.00L15.65 35.00L6.15 3.55L5.35 3.55L5.35 35.00Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(409.35 42.50)" d="M13.05 35.70Q9.30 35.70 6.35 34.08Q3.40 32.45 1.70 29.30Q0.00 26.15 0.00 21.60L0.00 13.40Q0.00 6.55 3.75 2.93Q7.50 -0.70 13.90 -0.70Q20.20 -0.70 23.60 2.73Q27.00 6.15 27.00 11.90L27.00 12.15L21.65 12.15L21.65 11.75Q21.65 8.50 19.75 6.33Q17.85 4.15 13.90 4.15Q9.90 4.15 7.65 6.58Q5.40 9.00 5.40 13.30L5.40 21.70Q5.40 26.00 7.65 28.45Q9.90 30.90 13.95 30.90Q17.95 30.90 19.80 28.73Q21.65 26.55 21.65 23.00L21.65 22.35L12.25 22.35L12.25 17.70L27.00 17.70L27.00 35.00L22.00 35.00L22.00 31.45L21.20 31.45Q20.75 32.40 19.88 33.40Q19.00 34.40 17.38 35.05Q15.75 35.70 13.05 35.70Z" fill="#F2EDE4" fill-rule="evenodd"/>'
    '<path transform="translate(470.75 42.50)" d="M0.00 35.00L9.95 0.00L19.45 0.00L29.40 35.00L23.85 35.00L21.55 26.75L7.85 26.75L5.55 35.00ZM9.20 21.75L20.20 21.75L15.10 3.35L14.30 3.35Z" fill="#FF6B1A" fill-rule="evenodd"/>'
    '<path transform="translate(516.90 42.50)" d="M0.00 35.00L0.00 0.00L5.40 0.00L5.40 35.00Z" fill="#FF6B1A" fill-rule="evenodd"/>'
    "</g></svg>"
)
FALLBACK_FAVICON_SVG = KINDLING_FAVICON_SVG


def infer_provider(arm_name: str, fmt: str = "", explicit: str = "", hf_repo: str = "") -> str:
    """Return a clean neutral provider/method label."""
    if explicit and explicit.strip():
        return explicit.strip()
    low = f"{arm_name} {hf_repo} {fmt}".lower()
    if "unsloth" in low:
        return "Unsloth"
    if "turboderp" in low:
        return "turboderp"
    if "atomicchat" in low or "atomic" in low:
        return "AtomicChat"
    if "ista" in low or "gsq-rco" in low:
        return "ISTA-DASLab"
    if "bartowski" in low:
        return "Bartowski"
    if "ggml-org" in low or "ggml" in low:
        return "ggml-org"
    if "lmstudio" in low or "lm-studio" in low:
        return "LM Studio"
    if "agentionai" in low:
        return "AgentionAI"
    if "byteshape" in low:
        return "ByteShape"
    if "mudler" in low:
        return "mudler"
    if "google-qat" in low or "google_qat" in low or low.startswith("google/") or " google/" in low:
        return "Google"
    if "redhat" in low:
        return "RedHatAI"
    if "nvidia" in low or "nvfp4" in low:
        return "NVIDIA"
    if "official-fp8" in low or "official_fp8" in low:
        return "Official FP8"
    if "antirez" in low or "dwarfstar" in low:
        return "DwarfStar"
    if "basalt" in low or "jesdga" in low:
        return "Basalt"
    if "strata" in low:
        return "Strata"
    if "maya" in low or "peasantsmith" in low:
        return "Maya"
    if "morrowmake" in low:
        return "Morrowmake"
    if "radbrad86" in low or "alphacentauri" in low:
        return "AlphaCentauri"
    if "aktor-lab" in low or "aktor_lab" in low:
        return "aktor-lab"
    if "launch80" in low:
        return "Launch80"
    if "adrienbrault" in low:
        return "AdrienBrault"
    if "mountains11" in low:
        return "mountains11"
    if "wrldsuksgo2mars" in low:
        return "wrldsuksgo2mars"
    if "mlx" in low:
        return "MLX Community"
    if "vcruz305" in low or "rexl3" in low or "sage" in low:
        return "SAGE REXL3"
    if "exlr8" in low:
        return "EXLR8"
    if "exl3" in low:
        return "EXL3"
    if "gguf" in low:
        return "GGUF"
    if "awq" in low:
        return "AWQ"
    if "fp8" in low:
        return "FP8"
    return (fmt or "Other").upper()


def clean_format_label(raw_fmt: str) -> str:
    s = (raw_fmt or "quant").strip().lower()
    if s.startswith("exlr8"):
        return "EXLR8"
    if "gguf" in s:
        return "GGUF"
    if "exl3" in s:
        return "EXL3"
    if "nvfp4" in s:
        return "NVFP4"
    if "fp8" in s:
        return "FP8"
    if "awq" in s:
        return "AWQ"
    if "mlx" in s:
        return "MLX"
    if "basalt" in s:
        return "Basalt"
    if "strata" in s:
        return "Strata"
    if "fitq2" in s:
        return "FITQ2"
    if "fitqp" in s:
        return "FITQp"
    if "fitq" in s:
        return "FITQ"
    if s == "ftq" or "ftq" in s:
        return "FTQ"
    return raw_fmt.upper() if raw_fmt else "QUANT"


def _scoring_mode_from_kl_mode(kl_mode: str) -> str:
    return "exact_full_vocab" if str(kl_mode or "").strip().lower() == "exact_full_vocab" else "topk_lower_bound"


def _slugify_cmd_part(s: str, fallback: str = "item") -> str:
    out = re.sub(r"[^a-z0-9._-]+", "-", str(s or "").strip().lower()).strip("-")
    return out or fallback


def _normalize_repo_and_revision(
    raw_repo: str,
    raw_rev: str = "",
    *extra_revs: str,
    where: str = "arm",
) -> tuple[str, str]:
    """Normalize HuggingFace repo ID and commit revision once, rejecting conflicting non-prefix pins (C12)."""
    repo = _scrub_local_path(raw_repo)
    candidates: list[str] = []
    if "@" in repo:
        base, embedded = repo.split("@", 1)
        repo = base.strip()
        emb = embedded.strip()
        if emb:
            candidates.append(emb)
    for r in (raw_rev, *extra_revs):
        s = _scrub_local_path(str(r or ""))
        if "@" in s:
            s = s.split("@")[-1].strip()
        if s:
            candidates.append(s)
    if not candidates:
        return repo, ""
    uniq_by_low: dict[str, str] = {}
    for c in candidates:
        uniq_by_low.setdefault(c.lower(), c)
    ordered = sorted(uniq_by_low.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    longest_low, longest_orig = ordered[0]
    for clow, corig in ordered[1:]:
        if not longest_low.startswith(clow):
            raise ValueError(
                f"Conflicting revision pins in {where}: {longest_orig!r} vs {corig!r}"
            )
    return repo, longest_orig


def _rank_group_for_arm(rec: dict[str, Any]) -> int:
    """Strict ranking tier: exact 10-domain full (0) > exact 10-domain fast (1) > exact partial (2) > top-K lower bound (3)."""
    if rec.get("scoring_mode") != "exact_full_vocab":
        return 3
    if not rec.get("is_full_10_domain"):
        return 2
    if rec.get("has_full"):
        return 0
    return 1


def _dominant_token_count(vals: list[int]) -> int | None:
    pos = [int(v) for v in vals if isinstance(v, (int, float)) and int(v) > 0]
    if not pos:
        return None
    counts: dict[int, int] = {}
    for v in pos:
        counts[v] = counts.get(v, 0) + 1
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def build_models_index(arm_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build per-model metadata for the Model Selector and Teacher strip."""
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for a in arm_records:
        by_fam.setdefault(a["family_key"], []).append(a)

    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    canonical_order = list(DEFAULT_MODEL_TABS) + ["gemma4", "llama4", "qwen35", "minimax", "inkling2"]
    ordered_keys = sorted(
        by_fam.keys(),
        key=lambda k: (-len(by_fam[k]), canonical_order.index(k) if k in canonical_order else 99, k),
    )
    for fk in ordered_keys:
        seen.add(fk)
        arms = by_fam[fk]
        reg = MODEL_TEACHER_INFO.get(fk, {})
        sample = arms[0]
        scored_arms = [a for a in arms if (a.get("full") or a.get("fast")) is not None]
        primary_arms = [a for a in scored_arms if a.get("is_primary_ranked")]
        pool = primary_arms if primary_arms else scored_arms
        best = (
            min(
                pool,
                key=lambda a: (
                    _rank_group_for_arm(a),
                    float((a.get("full") or a.get("fast"))["macro_all_kl"]),
                    a["arm"],
                ),
            )
            if pool
            else None
        )
        best_blk = (best.get("full") or best.get("fast")) if best else None
        teacher_repo = sample.get("teacher_repo") or reg.get("teacher_repo") or sample.get("teacher_short") or sample["family_display"]
        src_dt = str(sample.get("teacher_source_checkpoint_dtype") or "").strip()
        comp_dt = str(sample.get("teacher_compute_dtype") or sample.get("teacher_dtype") or "").strip()
        if src_dt and comp_dt and src_dt.lower() != comp_dt.lower():
            teacher_prec = f"{src_dt.upper()} checkpoint ({comp_dt.upper()} compute)"
        elif src_dt:
            teacher_prec = f"Native {src_dt.upper()}"
        elif comp_dt:
            low_dt = comp_dt.lower()
            if low_dt == "bf16":
                teacher_prec = "Native BF16"
            elif low_dt == "fp8":
                teacher_prec = "Native FP8"
            elif low_dt == "fp8_fp4_official":
                teacher_prec = "FP8/FP4 checkpoint (BF16 compute)"
            else:
                teacher_prec = comp_dt
        else:
            teacher_prec = reg.get("teacher_precision") or "Native BF16"

        coverage_notes = [str(a.get("coverage_note") or "").strip() for a in arms if str(a.get("coverage_note") or "").strip()]
        model_cov_note = coverage_notes[0] if coverage_notes else ""
        fc_rows_vals = [a.get("fast_core_rows") for a in arms if a.get("fast_core_rows") is not None]
        fc_exp_vals = [a.get("fast_core_expected_rows") for a in arms if a.get("fast_core_expected_rows") is not None]
        model_fc_rows = int(fc_rows_vals[0]) if fc_rows_vals else None
        model_fc_exp = int(fc_exp_vals[0]) if fc_exp_vals else None
        model_suite_complete = all(a.get("suite_complete", True) is not False for a in arms)

        full_tok = _dominant_token_count([a["full"]["scored_tokens"] for a in arms if a.get("full")])
        fast_tok = _dominant_token_count([a["fast"]["scored_tokens"] for a in arms if a.get("fast")])
        proc_tok = _dominant_token_count([a["proc"]["scored_tokens"] for a in arms if a.get("proc")])

        suite_parts: list[str] = []
        if full_tok is not None:
            suite_parts.append(f"full_release ({full_tok:,} scored tokens incl. 32K)")
        if fast_tok is not None:
            suite_parts.append(f"fast_core ({fast_tok:,} scored tokens, 10-domain prefix of full_standard)")
        suite_desc = " and ".join(suite_parts) if suite_parts else "the frozen QuantMark v1.0 10-domain corpus (fast_core is a prefix of full_standard)"
        explainer = (
            f"Scored token-for-token against {teacher_prec} {teacher_repo} teacher logits across "
            f"{suite_desc}. Lower Macro KL (higher Fidelity %) means closer teacher agreement."
        )
        models.append(
            {
                "key": fk,
                "display_name": reg.get("display_name") or sample["family_display"],
                "short_name": reg.get("short_name") or sample["family_short"],
                "teacher_repo": teacher_repo,
                "teacher_precision": teacher_prec,
                "teacher_source_checkpoint_dtype": src_dt,
                "teacher_compute_dtype": comp_dt,
                "coverage_note": model_cov_note,
                "fast_core_rows": model_fc_rows,
                "fast_core_expected_rows": model_fc_exp,
                "suite_complete": model_suite_complete,
                "arch_summary": reg.get("arch_summary") or "",
                "explainer": explainer,
                "status": "active",
                "arms_count": len(arms),
                "providers": sorted({a["provider"] for a in arms}),
                "formats": sorted({a["format_label"] for a in arms}),
                "full_scored_tokens": full_tok,
                "fast_scored_tokens": fast_tok,
                "proc_scored_tokens": proc_tok,
                "best_macro_kl": best_blk["macro_all_kl"] if best_blk else None,
                "best_fidelity_pct": best_blk["fidelity_pct"] if best_blk else None,
                "best_arm": best["arm"] if best else None,
                "best_scoring_mode": best.get("scoring_mode") if best else None,
            }
        )

    for fk in DEFAULT_MODEL_TABS:
        if fk in seen:
            continue
        reg = MODEL_TEACHER_INFO[fk]
        models.append(
            {
                "key": fk,
                "display_name": reg["display_name"],
                "short_name": reg["short_name"],
                "teacher_repo": reg["teacher_repo"],
                "teacher_precision": reg["teacher_precision"],
                "arch_summary": reg["arch_summary"],
                "explainer": reg["explainer"],
                "status": "queued",
                "arms_count": 0,
                "providers": [],
                "formats": [],
                "full_scored_tokens": None,
                "fast_scored_tokens": None,
                "proc_scored_tokens": None,
                "best_macro_kl": None,
                "best_fidelity_pct": None,
                "best_arm": None,
                "best_scoring_mode": None,
            }
        )
    return models


def normalize_family(raw_family: str, arm_name: str = "", teacher_id: str = "") -> tuple[str, str, str]:
    """Return (bucket_key, short_chip_label, full_display_name), prioritizing pinned family & teacher_id (C11)."""
    def _match_str(k: str, *, allow_generic_gemma: bool = True) -> tuple[str, str, str] | None:
        if not k:
            return None
        if k in FAMILY_BUCKET_MAP:
            if k == "gemma4" and not allow_generic_gemma:
                return None
            return FAMILY_BUCKET_MAP[k]
        if "qwen4" in k:
            return FAMILY_BUCKET_MAP["qwen4"]
        if "ds41" in k or "ds4.1" in k or "deepseek" in k:
            return FAMILY_BUCKET_MAP["ds41"]
        if "kimi" in k:
            return FAMILY_BUCKET_MAP["kimi"]
        if "glm-5.3-flash" in k or "glm53-flash" in k or ("glm53" in k and "full" not in k):
            return FAMILY_BUCKET_MAP["glm53"]
        if "glm-5.3" in k or "glm53-full" in k:
            return FAMILY_BUCKET_MAP["glm53-full"]
        if "qwen3.8" in k or "qwen38" in k:
            return FAMILY_BUCKET_MAP["qwen38"]
        if "mistral-5-nano" in k or "mistral5-nano" in k:
            return FAMILY_BUCKET_MAP["mistral5-nano"]
        if "mistral-5-flash" in k or "mistral5-flash" in k:
            return FAMILY_BUCKET_MAP["mistral5-flash"]
        if "gemma-4" in k or "gemma4" in k:
            if "31b" in k:
                return FAMILY_BUCKET_MAP["gemma4-31b"]
            if "26b" in k or allow_generic_gemma:
                return FAMILY_BUCKET_MAP["gemma4-26b"]
            return None
        if "inkling" in k:
            return FAMILY_BUCKET_MAP["inkling2"]
        return None

    # 1. Check pinned teacher_id & raw_family first (preferring explicit 31b/26b disambiguation on gemma4)
    pinned_blob = f"{raw_family or ''} {teacher_id or ''}".lower()
    if ("gemma-4" in pinned_blob or "gemma4" in pinned_blob) and "31b" in pinned_blob:
        return FAMILY_BUCKET_MAP["gemma4-31b"]
    if ("gemma-4" in pinned_blob or "gemma4" in pinned_blob) and "26b" in pinned_blob:
        return FAMILY_BUCKET_MAP["gemma4-26b"]
    for cand in (raw_family, teacher_id):
        hit = _match_str((cand or "").strip().lower(), allow_generic_gemma=True)
        if hit is not None:
            return hit
    # 2. Only fall back to arm_name / display_label if pinned family & teacher_id gave no known family
    for cand in (arm_name, arm_name.split("-")[0] if arm_name else ""):
        hit = _match_str((cand or "").strip().lower(), allow_generic_gemma=True)
        if hit is not None:
            return hit
    disp = rc.clean_family_display(raw_family, teacher_id)
    key = re.sub(r"[^a-z0-9]+", "-", (raw_family or disp).lower()).strip("-") or "other"
    return key, disp, disp


def _r(v: float | None, ndigits: int = 6) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    fv = float(v)
    if not math.isfinite(fv):
        return None
    return round(fv, ndigits)


def _scrub_local_path(val: str) -> str:
    s = (val or "").strip()
    if s.startswith("/") or ":\\" in s:
        return ""
    return rc.safe_text(s)


def _extract_slice_summary(blk: dict[str, Any] | None, *, where: str = "summary") -> dict[str, Any] | None:
    if blk is None:
        return None
    if not isinstance(blk, dict) or not blk.get("by_domain"):
        return None
    bm = dict(blk.get("benchmax_alarm") or {})
    by_slice = dict(blk.get("by_slice") or {})
    by_dom_clean: dict[str, dict[str, Any]] = {}
    bm_by_dom = dict(bm.get("by_domain_gap") or {})
    dom_rows_for_floor: list[dict[str, Any]] = []
    core_kls: list[float] = []
    canary_kls: list[float] = []
    for d in rc.DOMAIN_ORDER + [k for k in sorted(blk["by_domain"]) if k not in rc.DOMAIN_ORDER]:
        if d not in blk["by_domain"]:
            continue
        di = blk["by_domain"][d]
        if not isinstance(di, dict):
            raise ValueError(f"Invalid by_domain[{d!r}] entry in {where}: expected object")
        gi = bm_by_dom.get(d) or {}
        mkl = rc._req_finite_nonneg(di.get("mean_kl"), f"by_domain[{d}].mean_kl", where)
        is_can = bool(di.get("is_canary", d.startswith("canary_")))
        (canary_kls if is_can else core_kls).append(mkl)
        lbl = rc.DOMAIN_LABELS.get(d, d.replace("canary_", "").replace("_", " ").title())
        by_dom_clean[d] = {
            "label": lbl,
            "is_canary": is_can,
            "mean_kl": mkl,
            "fidelity_pct": _r(rc.fidelity_from_kl(mkl), 2),
            "public_mean": _r(rc._opt_float(gi.get("public_mean")), 6),
            "private_mean": _r(rc._opt_float(gi.get("private_mean")), 6),
            "gap_rel_pct": _r(rc._opt_float(gi.get("gap_rel_pct")), 3),
            "flagged": bool(gi.get("flagged", False)),
            "rows": int(di.get("rows", 0)),
            "scored_tokens": int(di.get("scored_tokens", 0)),
        }
        dom_rows_for_floor.append({"domain": d, "label": lbl, "mean_kl": mkl})

    if not dom_rows_for_floor:
        raise ValueError(f"Empty by_domain in {where}")

    by_pos_clean: dict[str, dict[str, Any]] = {}
    for pk in ("0_512", "512_2048", "2048_8192", "8192_plus"):
        pi = (blk.get("by_pos_bucket") or {}).get(pk)
        if pi and pi.get("mean_kl") is not None:
            pmkl = rc._req_finite_nonneg(pi.get("mean_kl"), f"by_pos_bucket[{pk}].mean_kl", where)
            by_pos_clean[pk] = {
                "mean_kl": pmkl,
                "rows": int(pi.get("rows", 0)),
                "scored_tokens": int(pi.get("scored_tokens", 0)),
            }

    # Fail-closed on missing, negative, non-finite, or contradictory macro_all_kl (C01)
    macro_all = rc._req_finite_nonneg(blk.get("macro_all_kl"), "macro_all_kl", where)
    expected_macro = sum(r["mean_kl"] for r in dom_rows_for_floor) / len(dom_rows_for_floor)
    macro_tol = max(1e-5, 1e-4 * expected_macro)
    if (macro_all == 0.0 and expected_macro > 0.0) or abs(macro_all - expected_macro) > macro_tol:
        raise ValueError(
            f"Contradictory macro_all_kl={macro_all:.6f} vs by_domain mean={expected_macro:.6f} in {where}"
        )

    if blk.get("macro_core_kl") is not None:
        macro_core = rc._req_finite_nonneg(blk.get("macro_core_kl"), "macro_core_kl", where)
    else:
        macro_core = (sum(core_kls) / len(core_kls)) if core_kls else macro_all

    if blk.get("macro_canary_kl") is not None:
        macro_canary = rc._req_finite_nonneg(blk.get("macro_canary_kl"), "macro_canary_kl", where)
    else:
        macro_canary = (sum(canary_kls) / len(canary_kls)) if canary_kls else None

    if blk.get("weighted_mean_kl") is not None:
        weighted_mean = rc._req_finite_nonneg(blk.get("weighted_mean_kl"), "weighted_mean_kl", where)
    else:
        weighted_mean = macro_all

    expected_fid = rc.fidelity_from_kl(macro_all)
    assert expected_fid is not None
    raw_fid = blk.get("fidelity_pct")
    if raw_fid is not None:
        if isinstance(raw_fid, bool):
            raise ValueError(f"Invalid fidelity_pct in {where}: {raw_fid!r}")
        try:
            fid_val = float(raw_fid)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric fidelity_pct in {where}: {raw_fid!r}") from exc
        if not math.isfinite(fid_val) or not (0.0 <= fid_val <= 100.0):
            raise ValueError(f"Out-of-range fidelity_pct in {where}: {raw_fid!r}")
        if abs(fid_val - expected_fid) > 0.02 or (fid_val >= 100.0 and macro_all > 0.0):
            raise ValueError(
                f"Contradictory fidelity_pct={fid_val:.4f} vs 100*exp(-macro_all_kl)={expected_fid:.4f} in {where}"
            )
        fid_pct = fid_val
    else:
        fid_pct = expected_fid

    worst_floor = rc.compute_worst_domain_floor(
        dom_rows_for_floor, macro_all, blk.get("worst_domain_floor")
    )
    if worst_floor:
        worst_floor = {
            "domain": worst_floor["domain"],
            "label": worst_floor["label"],
            "mean_kl": worst_floor["mean_kl"],
            "fidelity_pct": _r(worst_floor["fidelity_pct"], 2),
            "floor_ratio": _r(worst_floor.get("floor_ratio"), 3),
            "spread_vs_macro": _r(worst_floor.get("spread_vs_macro"), 6),
        }

    pills = rc.compute_use_case_pills(
        blk.get("by_domain") or {},
        by_slice,
        blk.get("by_pos_bucket") or {},
        blk.get("use_case_pills"),
    )
    pills_clean = [
        {
            "key": p["key"],
            "mean_kl": _r(p.get("mean_kl"), 6),
            "fidelity_pct": _r(p.get("fidelity_pct"), 2),
            "tier": p["tier"],
        }
        for p in pills
    ]

    cliff_1 = rc._opt_unit_rate_strict(blk.get("cliff_rate_1"), "cliff_rate_1", where)
    cliff_2 = rc._opt_unit_rate_strict(blk.get("cliff_rate_2"), "cliff_rate_2", where)
    clean_run_1 = rc._opt_float(blk.get("expected_clean_run"))
    if clean_run_1 is None and cliff_1 is not None and cliff_1 > 0:
        clean_run_1 = 1.0 / cliff_1
    clean_run_2 = rc._opt_float(blk.get("expected_clean_run_2"))
    if clean_run_2 is None and cliff_2 is not None and cliff_2 > 0:
        clean_run_2 = 1.0 / cliff_2

    teacher_ent = rc._opt_float(blk.get("teacher_entropy"))
    nkl = rc._opt_float(blk.get("nkl"))
    if nkl is None and teacher_ent is not None and teacher_ent > 1e-9:
        nkl = macro_all / teacher_ent

    top1_rate = rc._opt_unit_rate_strict(blk.get("top1_match_rate"), "top1_match_rate", where)
    hard_flip = rc._opt_unit_rate_strict(blk.get("hard_flip_05"), "hard_flip_05", where)

    bctx_val, bctx_st = rc._extract_beta_ctx_scalar(blk.get("beta_ctx"))
    bm_gap = rc._opt_float(bm.get("gap_rel_pct"))
    if bm_gap is None:
        bm_gap = rc._opt_float(bm.get("did_rel_pp"))

    def _slice_kl(sk: str) -> float | None:
        if sk not in by_slice or by_slice[sk].get("mean_kl") is None:
            return None
        return rc._req_finite_nonneg(by_slice[sk].get("mean_kl"), f"by_slice[{sk}].mean_kl", where)

    return {
        "macro_all_kl": macro_all,
        "macro_core_kl": macro_core,
        "macro_canary_kl": macro_canary,
        "weighted_mean_kl": weighted_mean,
        "fidelity_pct": _r(fid_pct, 2),
        "worst_domain_floor": worst_floor,
        "use_case_pills": pills_clean,
        "cliff_rate_1": _r(cliff_1, 6),
        "cliff_rate_2": _r(cliff_2, 6),
        "tail_kl_1": _r(rc._opt_float(blk.get("tail_kl_1")), 6),
        "cvar5_kl": _r(rc._opt_float(blk.get("cvar5_kl")), 6),
        "cvar5_method": str(blk.get("cvar5_method") or ""),
        "expected_clean_run": _r(clean_run_1, 1),
        "expected_clean_run_2": _r(clean_run_2, 1),
        "control_kl": _r(rc._opt_float(blk.get("control_kl")), 6),
        "beta_ctx": _r(bctx_val, 6),
        "beta_ctx_status": bctx_st,
        "nkl": _r(nkl, 6),
        "teacher_entropy": _r(teacher_ent, 5),
        "top1_match_rate": top1_rate,
        "flip_regret": _r(rc._opt_float(blk.get("flip_regret")), 6),
        "hard_flip_05": _r(hard_flip, 6),
        "kl_irrev": _r(rc._opt_float(blk.get("kl_irrev")), 6),
        "beta_star": _r(rc._opt_float(blk.get("beta_star")), 4),
        "calib_trap_kl": _r(rc._opt_float(blk.get("calib_trap_kl")), 6),
        "calib_trap_ratio": _r(rc._opt_float(blk.get("calib_trap_ratio")), 4),
        "fast_core_kl": _slice_kl("fast_core"),
        "full_extension_kl": _slice_kl("full_extension"),
        "long_32k_kl": _slice_kl("long_32k"),
        "rows": int(blk.get("rows", 0)),
        "scored_tokens": int(blk.get("scored_tokens", 0)),
        "benchmax_status": str(bm.get("status") or "N/A").upper(),
        "benchmax_ratio": _r(rc._opt_float(bm.get("private_to_public_ratio")), 4),
        "benchmax_gap_pct": _r(bm_gap, 3),
        "benchmax_flagged": list(bm.get("flagged_domains") or []),
        "by_domain": by_dom_clean,
        "by_pos_bucket": by_pos_clean,
        "is_pareto_optimal": False,
        "delta_bpw_eq": None,
        "ref_bpw_at_kl": None,
    }


def _extract_pareto_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return strictly non-dominated (bpw, kl) hull on unrounded floats, sorted ascending by bpw, descending by kl."""
    if not points:
        return []
    ordered = sorted(((float(b), float(k)) for b, k in points), key=lambda pt: (pt[0], pt[1]))
    hull: list[tuple[float, float]] = []
    best_kl = float("inf")
    for b, k in ordered:
        if hull and abs(b - hull[-1][0]) <= 1e-12:
            if k < hull[-1][1] - 1e-12:
                hull[-1] = (b, k)
                best_kl = k
            continue
        if k < best_kl - 1e-12:
            hull.append((b, k))
            best_kl = k
    return hull


def _interp_bpw_at_kl(hull: list[tuple[float, float]], kl_val: float) -> float | None:
    """Log-linearly interpolate b_ref(KL) along a monotone Pareto hull (never extrapolate)."""
    if len(hull) < 2 or kl_val <= 0:
        return None
    if kl_val > hull[0][1] + 1e-12 or kl_val < hull[-1][1] - 1e-12:
        return None
    log_k = math.log(max(kl_val, 1e-12))
    for i in range(len(hull) - 1):
        b0, k0 = hull[i]
        b1, k1 = hull[i + 1]
        if k1 - 1e-12 <= kl_val <= k0 + 1e-12:
            if abs(k0 - k1) < 1e-12:
                return b0
            lk0 = math.log(max(k0, 1e-12))
            lk1 = math.log(max(k1, 1e-12))
            t = (log_k - lk0) / (lk1 - lk0)
            return b0 + t * (b1 - b0)
    return None


def annotate_pareto_frontier(arm_records: list[dict[str, Any]], slice_key: str = "full") -> None:
    """Annotate `is_pareto_optimal` and `delta_bpw_eq` per (model family, scoring_mode, completeness) using unrounded values."""
    by_group: dict[tuple[str, str, bool], list[dict[str, Any]]] = {}
    for rec in arm_records:
        blk = rec.get(slice_key)
        if blk is None:
            continue
        blk["is_pareto_optimal"] = False
        blk["delta_bpw_eq"] = None
        blk["ref_bpw_at_kl"] = None
        if rec.get("bpw_for_plot") is None:
            continue
        if not rec.get("is_primary_ranked", True):
            continue
        grp_key = (
            str(rec["family_key"]),
            str(rec.get("scoring_mode") or "exact_full_vocab"),
            bool(rec.get("is_full_10_domain", True)),
        )
        by_group.setdefault(grp_key, []).append(rec)

    for grp_recs in by_group.values():
        pts = [(float(r["bpw_for_plot"]), float(r[slice_key]["macro_all_kl"])) for r in grp_recs]
        full_hull = _extract_pareto_hull(pts)
        for idx, rec in enumerate(grp_recs):
            b = float(rec["bpw_for_plot"])
            k = float(rec[slice_key]["macro_all_kl"])
            is_par = any(abs(b - hb) <= 1e-12 and abs(k - hk) <= 1e-12 for hb, hk in full_hull)
            rec[slice_key]["is_pareto_optimal"] = is_par
            if is_par:
                other_pts = [pts[j] for j in range(len(pts)) if j != idx]
                ref_hull = _extract_pareto_hull(other_pts)
            else:
                ref_hull = full_hull
            b_ref = _interp_bpw_at_kl(ref_hull, k)
            if b_ref is not None:
                rec[slice_key]["ref_bpw_at_kl"] = round(b_ref, 3)
                rec[slice_key]["delta_bpw_eq"] = round(b_ref - b, 3)


def _build_repro_cmd(
    teacher_repo: str,
    model_id: str,
    fmt: str,
    manifest: str = "",
    *,
    revision: str = "",
    slug: str = "",
    family_key: str = "",
    provider: str = "",
    kl_mode: str = "exact_full_vocab",
    disk_size_gib: float | None = None,
    effective_bpw: float | None = None,
    slice_name: str = "full_release",
) -> str:
    """Build an executable `quantmark eval` CLI command matching the T2 contract with `--out` and zero doubled revisions."""
    clean_repo, clean_rev = _normalize_repo_and_revision(model_id, revision, where=slug or model_id or "repro_cmd")
    t = teacher_repo or "<base-model-repo>"
    q = clean_repo or "<quant-hf-repo>"
    f = (fmt or "gguf").strip().lower()
    qfmt = "gguf" if f in ("", "openai-api", "quant") else f
    sl = slice_name if slice_name in ("fast_core", "full_release") else "fast_core"
    fam_part = _slugify_cmd_part(family_key, "model")
    prov_part = _slugify_cmd_part(provider, "community")
    slug_part = _slugify_cmd_part(slug or q.split("/")[-1], "quant")
    out_path = f"submissions/{fam_part}/{prov_part}/{slug_part}.json"

    if _scoring_mode_from_kl_mode(kl_mode) == "topk_lower_bound":
        gib_val = f"{disk_size_gib:.2f}" if disk_size_gib is not None else "<disk-size-gib>"
        parts = [
            "quantmark eval",
            f"--model {t}",
            f"--quant {q}",
            f"--quant-format {qfmt}",
            "--format openai-api",
            "--api-base http://127.0.0.1:8080/v1",
            f"--teacher-pack ./public_teacher_packs/{fam_part}",
            f"--disk-size-gib {gib_val}",
        ]
        if manifest:
            parts.append(f"--file {manifest}")
        if clean_rev:
            parts.append(f"--commit-sha {clean_rev}")
        if effective_bpw is not None:
            parts.append(f"--effective-bpw {effective_bpw:.3f}")
        parts.append(f"--out {out_path}")
        return " ".join(parts)

    parts = [
        "quantmark eval",
        f"--model {t}",
        f"--quant {q}",
        f"--format {qfmt}",
    ]
    if manifest:
        parts.append(f"--file {manifest}")
    if clean_rev:
        parts.append(f"--commit-sha {clean_rev}")
    parts.append(f"--from-summary public_receipts/{slug_part}/scores/summary.json")
    parts.append(f"--slice {sl}")
    parts.append(f"--out {out_path}")
    return " ".join(parts)


def load_arm_record(
    arm_dir: Path,
    public: bool = False,
    *,
    allow_bpw_mismatch: bool = False,
) -> dict[str, Any]:
    """Load one arm directory into a clean v1.0 leaderboard record."""
    summary_path = arm_dir / "scores" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError(f"Expected JSON object in {summary_path}")
    run_meta = rc._load_json_opt(arm_dir / "run_meta.json") or {}
    if not isinstance(run_meta, dict):
        raise ValueError(f"Expected JSON object in {arm_dir / 'run_meta.json'}")
    meta = dict(summary.get("metadata") or {})
    meta.update({k: v for k, v in run_meta.items() if v is not None})

    arm_name = str(meta.get("arm") or arm_dir.name)
    display_label = str(meta.get("display_label") or arm_name)
    slug = arm_dir.name
    teacher_hint = str(meta.get("teacher_repo") or meta.get("teacher_id") or "")
    fam_key, fam_short, fam_disp = normalize_family(
        str(meta.get("family") or ""),
        arm_name=arm_name,
        teacher_id=teacher_hint,
    )
    fmt = str(meta.get("format") or "quant")
    fmt_label = clean_format_label(fmt)
    ple_mode = str(meta.get("ple_mode") or "")
    hw_disp = rc.clean_hardware_display(str(meta.get("hardware") or ""))
    vis_sources = [
        run_meta.get("visibility"),
        summary.get("visibility"),
        (summary.get("metadata") or {}).get("visibility") if isinstance(summary.get("metadata"), dict) else None,
    ]
    vis_norm = [str(v).strip().lower() for v in vis_sources if v is not None and str(v).strip()]
    if any(v in ("private", "internal", "hidden") for v in vis_norm):
        raw_visibility = "private"
        visibility = "private"
    else:
        raw_visibility = next((v for v in vis_sources if v is not None and str(v).strip()), None)
        visibility = str(raw_visibility or "public").strip().lower()

    model_id, revision = _normalize_repo_and_revision(
        str(meta.get("model_id_or_path") or meta.get("hf_repo") or ""),
        str(meta.get("revision") or ""),
        str(meta.get("commit_sha") or ""),
        str(meta.get("quant_revision") or ""),
        where=f"arm({slug})",
    )
    is_priv = rc.is_private_arm(arm_name, fmt, visibility=raw_visibility, hf_repo=model_id)
    if public and is_priv:
        raise ValueError(f"Refusing to load private/internal arm {slug!r} (visibility={visibility!r}) in --public mode")

    # Footprint / BPW (fail-closed on negative/zero/non-finite or >0.01 bpw mismatch unless opted out)
    eff_bpw = rc._opt_positive_strict(meta.get("effective_bpw"), "effective_bpw", slug)
    eff_bpw_wo = rc._opt_positive_strict(meta.get("effective_bpw_weights_only"), "effective_bpw_weights_only", slug)
    routed_bpw = rc._opt_positive_strict(meta.get("routed_bpw"), "routed_bpw", slug)
    disk_size_gib = rc._opt_positive_strict(meta.get("disk_size_gib"), "disk_size_gib", slug)
    awb = rc._opt_positive_strict(meta.get("active_weight_bytes"), "active_weight_bytes", slug)
    tp = rc._opt_positive_strict(meta.get("total_params"), "total_params", slug)

    if disk_size_gib is None and awb is not None:
        disk_size_gib = awb / float(2**30)
    bpw_status, bpw_computed, bpw_abs_diff = rc.validate_bpw_consistency(
        eff_bpw,
        awb,
        tp,
        where=f"arm({slug})",
        strict=not allow_bpw_mismatch,
    )
    if eff_bpw is None and bpw_computed is not None:
        eff_bpw = bpw_computed

    footprint_scope, raw_scopes = rc.extract_footprint_scopes(meta, where=f"arm({slug})")
    footprint_scopes = {
        sk: {
            "disk_size_gib": _r(sv.get("disk_size_gib"), 2),
            "effective_bpw": _r(sv.get("effective_bpw"), 3),
        }
        for sk, sv in raw_scopes.items()
    }

    bpw_for_plot = eff_bpw if eff_bpw is not None else routed_bpw
    bpw_kind = "effective" if eff_bpw is not None else ("routed" if routed_bpw is not None else None)

    full_s = _extract_slice_summary(summary.get("full_release"), where=f"{slug}:full_release")
    fast_s = _extract_slice_summary(summary.get("fast_core"), where=f"{slug}:fast_core")
    proc_s = _extract_slice_summary(summary.get("procedural"), where=f"{slug}:procedural")

    # Fill missing logit_summary metrics (clean_run, cliff_1, flip_regret, nkl) from run_meta when present
    lsm = meta.get("logit_summary_metrics") or {}
    fs_lsm = lsm.get("full_standard") if isinstance(lsm, dict) else None
    if full_s is not None and isinstance(fs_lsm, dict):
        if full_s.get("expected_clean_run") is None and fs_lsm.get("clean_run_1nat") is not None:
            full_s["expected_clean_run"] = _r(rc._opt_float(fs_lsm.get("clean_run_1nat")), 1)
        if full_s.get("cliff_rate_1") is None and fs_lsm.get("cliff_1nat") is not None:
            c1 = rc._opt_unit_rate_strict(fs_lsm.get("cliff_1nat"), "logit_summary_metrics.cliff_1nat", slug)
            full_s["cliff_rate_1"] = _r(c1, 6)
        if full_s.get("flip_regret") is None and fs_lsm.get("flip_regret") is not None:
            full_s["flip_regret"] = _r(rc._opt_float(fs_lsm.get("flip_regret")), 6)
        if full_s.get("nkl") is None and fs_lsm.get("nkl") is not None:
            full_s["nkl"] = _r(rc._opt_float(fs_lsm.get("nkl")), 6)

    # Single-round Top-1 percentages directly from unrounded floats in [0, 1]
    top1_raw = dict(meta.get("top1_match_rate") or {})
    top1: dict[str, float] = {}
    for k, v in top1_raw.items():
        if v is None:
            continue
        rv = rc._opt_unit_rate_strict(v, f"top1_match_rate[{k}]", slug)
        if rv is not None:
            top1[k] = round(rv * 100.0, 2)
    if full_s and full_s.get("top1_match_rate") is not None:
        top1["full_release"] = round(float(full_s["top1_match_rate"]) * 100.0, 2)
    if fast_s and fast_s.get("top1_match_rate") is not None:
        top1["fast_core"] = round(float(fast_s["top1_match_rate"]) * 100.0, 2)
    if proc_s and proc_s.get("top1_match_rate") is not None:
        top1["procedural"] = round(float(proc_s["top1_match_rate"]) * 100.0, 2)

    teacher_repo = str(meta.get("teacher_repo") or "")
    teacher_dtype = str(meta.get("teacher_dtype") or "")
    teacher_src_dtype = str(meta.get("teacher_source_checkpoint_dtype") or "")
    teacher_comp_dtype = str(meta.get("teacher_compute_dtype") or teacher_dtype)
    ple_container = str(meta.get("ple_container") or "")
    ple_precision = str(meta.get("ple_precision") or "")
    coverage_note = str(
        meta.get("coverage_note")
        or (summary.get("fast_core") or {}).get("coverage_note")
        or (summary.get("full_release") or {}).get("coverage_note")
        or ""
    )
    raw_fc_rows = meta.get("fast_core_rows") if meta.get("fast_core_rows") is not None else (summary.get("fast_core") or {}).get("fast_core_rows")
    raw_fc_exp = meta.get("fast_core_expected_rows") if meta.get("fast_core_expected_rows") is not None else (summary.get("fast_core") or {}).get("fast_core_expected_rows")
    fast_core_rows = int(raw_fc_rows) if isinstance(raw_fc_rows, (int, float)) and not isinstance(raw_fc_rows, bool) else None
    fast_core_expected_rows = int(raw_fc_exp) if isinstance(raw_fc_exp, (int, float)) and not isinstance(raw_fc_exp, bool) else None
    suite_complete = bool(meta.get("suite_complete", True))
    if fast_core_rows is not None and fast_core_expected_rows is not None and fast_core_rows < fast_core_expected_rows:
        suite_complete = False

    full_score_doc = rc._load_json_opt(arm_dir / "scores" / "full_release.json") or {}
    fast_score_doc = rc._load_json_opt(arm_dir / "scores" / "fast_core.json") or {}
    full_scorecard_sha256 = str(full_score_doc.get("scorecard_sha256") or "") if isinstance(full_score_doc, dict) else ""
    fast_scorecard_sha256 = str(fast_score_doc.get("scorecard_sha256") or "") if isinstance(fast_score_doc, dict) else ""

    provider = infer_provider(f"{arm_name} {slug}", fmt, str(meta.get("provider") or ""), hf_repo=model_id)
    manifest = _scrub_local_path(str(meta.get("manifest") or meta.get("quant_file") or ""))
    file_sha256 = _scrub_local_path(str(meta.get("file_sha256") or ""))
    pack_sha256, fast_pack_sha256, proc_pack_sha256 = rc.extract_pack_hashes(summary, meta)

    kl_mode = str(meta.get("kl_mode") or "exact_full_vocab")
    scoring_mode = _scoring_mode_from_kl_mode(kl_mode)
    primary_blk = full_s or fast_s
    domains_count = len((primary_blk or {}).get("by_domain") or {})
    is_full_10_domain = all(d in ((primary_blk or {}).get("by_domain") or {}) for d in rc.DOMAIN_ORDER)
    is_primary_ranked = bool(scoring_mode == "exact_full_vocab" and is_full_10_domain)

    # Trust tier: "verified" (independently evaluated + private canary/Benchmax checked) vs "community"
    raw_tier = str(meta.get("trust_tier") or "").strip().lower()
    if raw_tier in ("verified", "community"):
        trust_tier = raw_tier
    else:
        bm_st = (full_s or fast_s or {}).get("benchmax_status", "N/A")
        trust_tier = "verified" if bm_st in ("OK", "WATCH", "ALARM", "FLAG") else "community"

    raw_repro = _scrub_local_path(str(meta.get("repro_cmd") or ""))
    if raw_repro and ("--out " in raw_repro or "--out=" in raw_repro) and (
        "--from-summary public_receipts/" in raw_repro
        or ("--format openai-api" in raw_repro and "--teacher-pack" in raw_repro and "--api-base" in raw_repro)
    ):
        repro_cmd = raw_repro
    else:
        repro_cmd = _build_repro_cmd(
            teacher_repo or MODEL_TEACHER_INFO.get(fam_key, {}).get("teacher_repo", ""),
            model_id,
            fmt,
            manifest,
            revision=revision,
            slug=slug,
            family_key=fam_key,
            provider=provider,
            kl_mode=kl_mode,
            disk_size_gib=disk_size_gib,
            effective_bpw=eff_bpw,
            slice_name="fast_core",
        )

    rec = {
        "slug": slug,
        "arm": arm_name,
        "display_label": display_label,
        "provider": provider,
        "family_key": fam_key,
        "family_short": fam_short,
        "family_display": fam_disp,
        "format": fmt,
        "format_label": fmt_label,
        "ple_mode": ple_mode,
        "ple_container": ple_container,
        "ple_precision": ple_precision,
        "hardware": hw_disp,
        "eval_backend": str(meta.get("eval_backend") or meta.get("engine") or ""),
        "kl_mode": kl_mode,
        "scoring_mode": scoring_mode,
        "domains_count": domains_count,
        "is_full_10_domain": is_full_10_domain,
        "is_primary_ranked": is_primary_ranked,
        "suite_complete": suite_complete,
        "coverage_note": coverage_note,
        "fast_core_rows": fast_core_rows,
        "fast_core_expected_rows": fast_core_expected_rows,
        "trust_tier": trust_tier,
        "submitter": _scrub_local_path(str(meta.get("submitter") or "")),
        "hf_repo": model_id,
        "revision": revision,
        "is_pinned": bool(re.fullmatch(r"[0-9a-f]{40}", revision)),
        "manifest": manifest,
        "file_sha256": file_sha256,
        "file_sha256_scope": (
            (
                f"manifest + selected-shard metadata; footprint: {footprint_scope}"
                if footprint_scope
                else "manifest + selected-shard metadata"
            )
            if "exlr8_manifest" in str(meta.get("footprint_source_method") or "").lower()
            else (
                "shard-index metadata"
                if "safetensors" in str(meta.get("footprint_source_method") or "").lower()
                else (
                    "multi-shard metadata"
                    if re.search(r"-\d{5}-of-\d{5}\.gguf$", manifest, re.IGNORECASE)
                    else (
                        "single GGUF file"
                        if manifest.lower().endswith(".gguf")
                        else (
                            f"manifest / metadata; footprint: {footprint_scope}"
                            if footprint_scope
                            else "artifact / metadata"
                        )
                    )
                )
            )
        ),
        "pack_sha256": pack_sha256,
        "fast_pack_sha256": fast_pack_sha256,
        "procedural_pack_sha256": proc_pack_sha256,
        "full_scorecard_sha256": full_scorecard_sha256,
        "fast_scorecard_sha256": fast_scorecard_sha256,
        "repro_cmd": repro_cmd,
        "visibility": visibility,
        "is_private": is_priv,
        "effective_bpw": eff_bpw,
        "effective_bpw_weights_only": eff_bpw_wo,
        "routed_bpw": routed_bpw,
        "bpw_for_plot": bpw_for_plot,
        "bpw_kind": bpw_kind,
        "bpw_consistency": bpw_status,
        "bpw_computed": _r(bpw_computed, 4),
        "bpw_abs_diff": _r(bpw_abs_diff, 4),
        "footprint_scope": footprint_scope,
        "footprint_scopes": footprint_scopes,
        "disk_size_gib": disk_size_gib,
        "teacher_short": rc._parse_teacher_short(meta),
        "teacher_repo": teacher_repo,
        "teacher_dtype": teacher_dtype,
        "teacher_source_checkpoint_dtype": teacher_src_dtype,
        "teacher_compute_dtype": teacher_comp_dtype,
        "top1_pct": top1,
        "has_full": full_s is not None,
        "has_fast": fast_s is not None,
        "has_proc": proc_s is not None,
        "full": full_s,
        "fast": fast_s,
        "proc": proc_s,
        "card_path": "",
    }
    allow_fitq = rc.is_allowed_public_fitq_repo(model_id)
    rc.assert_clean(
        json.dumps(rec, ensure_ascii=False, allow_nan=False),
        public=public,
        where=f"arm_record({slug})",
        allow_public_fitq=allow_fitq,
    )
    return rec


def load_community_submission(
    sub_path: Path,
    public: bool = False,
    *,
    allow_bpw_mismatch: bool = False,
) -> dict[str, Any] | None:
    """Load and strictly validate a community PR submission JSON (`submissions/<model>/<provider>/<quant>.json`)."""
    try:
        d = json.loads(sub_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt community submission JSON {sub_path}: {exc}") from exc
    if not isinstance(d, dict):
        raise ValueError(f"Community submission {sub_path} must be a JSON object")

    # Reject self-assigned verified tier on community submissions
    raw_tier = str(d.get("trust_tier") or "community").strip().lower()
    if raw_tier != "community":
        raise ValueError(
            f"Community submission {sub_path} cannot self-assign trust_tier={raw_tier!r} (only 'community' is allowed)"
        )

    # Reject out-of-range Top-1 match rate before building record
    top1_rate = rc._opt_unit_rate_strict(d.get("top1_match_rate"), "top1_match_rate", str(sub_path))

    # Run canonical validator (schema, digest, domain bounds, macro/fidelity parity, clean-base, FITQ allowlist, scrub)
    val_errs = vs.validate_submission_dict(d, where=str(sub_path), check_hf=False)
    if val_errs:
        raise ValueError(f"Invalid community submission {sub_path}: {'; '.join(val_errs)}")

    slug = re.sub(r"[^a-z0-9._-]+", "-", str(d.get("slug") or sub_path.stem).lower()).strip("-")
    arm_name = str(d.get("display_label") or d.get("quant_name") or slug)
    fmt = str(d.get("format") or "gguf")
    hf_repo, revision = _normalize_repo_and_revision(
        str(d.get("hf_repo") or ""),
        str(d.get("commit_sha") or ""),
        str(d.get("revision") or ""),
        where=f"submission({slug})",
    )
    if public and rc.is_private_arm(arm_name, fmt, visibility=d.get("visibility"), hf_repo=hf_repo):
        return None

    fam_key, fam_short, fam_disp = normalize_family(
        str(d.get("model_family") or d.get("family") or ""),
        arm_name=arm_name,
        teacher_id=str(d.get("teacher_repo") or ""),
    )
    by_dom_in = d["by_domain"]
    by_dom_clean: dict[str, dict[str, Any]] = {}
    core_kls: list[float] = []
    can_kls: list[float] = []
    total_tok = 0
    for dk, dv in by_dom_in.items():
        if not isinstance(dv, dict) or dv.get("mean_kl") is None:
            raise ValueError(f"Invalid domain entry {dk!r} in {sub_path}")
        mkl = rc._req_finite_nonneg(dv["mean_kl"], f"by_domain[{dk}].mean_kl", str(sub_path))
        is_can = bool(dv.get("is_canary", dk.startswith("canary_")))
        tok = int(dv.get("scored_tokens", 0))
        total_tok += tok
        (can_kls if is_can else core_kls).append(mkl)
        by_dom_clean[dk] = {
            "label": rc.DOMAIN_LABELS.get(dk, dk.replace("canary_", "").replace("_", " ").title()),
            "is_canary": is_can,
            "mean_kl": mkl,
            "fidelity_pct": _r(rc.fidelity_from_kl(mkl), 2),
            "public_mean": mkl,
            "private_mean": None,
            "gap_rel_pct": None,
            "flagged": False,
            "rows": int(dv.get("rows", 0)),
            "scored_tokens": tok,
        }
    all_kls = core_kls + can_kls
    if not all_kls:
        raise ValueError(f"Empty by_domain in {sub_path}")
    macro_all = sum(all_kls) / len(all_kls)
    macro_core = sum(core_kls) / len(core_kls) if core_kls else macro_all
    macro_can = (sum(can_kls) / len(can_kls)) if can_kls else None
    weighted_mean = rc._req_finite_nonneg(d.get("weighted_mean_kl", macro_all), "weighted_mean_kl", str(sub_path))

    slice_blk = {
        "macro_all_kl": macro_all,
        "macro_core_kl": macro_core,
        "macro_canary_kl": macro_can,
        "weighted_mean_kl": weighted_mean,
        "fidelity_pct": _r(rc.fidelity_from_kl(macro_all), 2),
        "worst_domain_floor": None,
        "use_case_pills": [],
        "cliff_rate_1": _r(rc._opt_unit_rate_strict(d.get("cliff_rate_1"), "cliff_rate_1", str(sub_path)), 6),
        "cliff_rate_2": None,
        "tail_kl_1": None,
        "cvar5_kl": None,
        "expected_clean_run": _r(rc._opt_float(d.get("expected_clean_run")), 1),
        "expected_clean_run_2": None,
        "control_kl": None,
        "beta_ctx": None,
        "beta_ctx_status": None,
        "nkl": None,
        "teacher_entropy": None,
        "top1_match_rate": top1_rate,
        "flip_regret": _r(rc._opt_float(d.get("flip_regret")), 6),
        "hard_flip_05": None,
        "kl_irrev": None,
        "beta_star": None,
        "calib_trap_kl": None,
        "calib_trap_ratio": None,
        "fast_core_kl": weighted_mean,
        "full_extension_kl": None,
        "long_32k_kl": _r(rc._opt_float(d.get("long_32k_kl")), 6),
        "rows": sum(v["rows"] for v in by_dom_clean.values()),
        "scored_tokens": total_tok,
        "benchmax_status": "COMMUNITY",
        "benchmax_ratio": None,
        "benchmax_gap_pct": None,
        "benchmax_flagged": [],
        "by_domain": by_dom_clean,
        "by_pos_bucket": {},
        "is_pareto_optimal": False,
        "delta_bpw_eq": None,
        "ref_bpw_at_kl": None,
    }
    eff_bpw = rc._opt_positive_strict(d.get("effective_bpw"), "effective_bpw", str(sub_path))
    routed_bpw = rc._opt_positive_strict(d.get("routed_bpw"), "routed_bpw", str(sub_path))
    disk_size_gib = rc._opt_positive_strict(d.get("disk_size_gib"), "disk_size_gib", str(sub_path))
    awb = rc._opt_positive_strict(d.get("active_weight_bytes"), "active_weight_bytes", str(sub_path))
    tp = rc._opt_positive_strict(d.get("total_params"), "total_params", str(sub_path))
    bpw_status, bpw_computed, bpw_abs_diff = rc.validate_bpw_consistency(
        eff_bpw,
        awb,
        tp,
        where=f"submission({slug})",
        strict=not allow_bpw_mismatch,
    )
    if eff_bpw is None and bpw_computed is not None:
        eff_bpw = bpw_computed

    bpw_plot = eff_bpw if eff_bpw is not None else routed_bpw
    teacher_repo = str(d.get("teacher_repo") or MODEL_TEACHER_INFO.get(fam_key, {}).get("teacher_repo", ""))
    manifest = _scrub_local_path(str(d.get("quant_file") or d.get("manifest") or ""))
    provider = infer_provider(f"{arm_name} {slug}", fmt, str(d.get("provider") or ""), hf_repo=hf_repo)
    kl_mode = str(d.get("kl_mode") or "exact_full_vocab")
    derived_scoring_mode = _scoring_mode_from_kl_mode(kl_mode)
    raw_scoring_mode = str(d.get("scoring_mode") or "").strip().lower()
    if raw_scoring_mode:
        if raw_scoring_mode not in ("exact_full_vocab", "topk_lower_bound"):
            raise ValueError(f"Invalid scoring_mode {raw_scoring_mode!r} in {sub_path}")
        if raw_scoring_mode != derived_scoring_mode:
            raise ValueError(
                f"Contradictory scoring_mode {raw_scoring_mode!r} vs kl_mode {kl_mode!r} in {sub_path}"
            )
        scoring_mode = raw_scoring_mode
    else:
        scoring_mode = derived_scoring_mode

    sub_slice = str(d.get("slice") or "fast_core").strip().lower()
    if sub_slice not in ("fast_core", "full_release"):
        raise ValueError(f"Invalid submission slice {sub_slice!r} in {sub_path}")

    domains_count = len(by_dom_clean)
    all_10_present = all(dom in by_dom_clean for dom in rc.DOMAIN_ORDER)
    raw_suite_complete = d.get("suite_complete")
    if raw_suite_complete is not None and not isinstance(raw_suite_complete, bool):
        raise ValueError(f"suite_complete must be boolean in {sub_path}, got {raw_suite_complete!r}")
    suite_complete = bool(raw_suite_complete) if raw_suite_complete is not None else all_10_present
    is_full_10_domain = bool(all_10_present and suite_complete)
    is_primary_ranked = bool(
        scoring_mode == "exact_full_vocab"
        and is_full_10_domain
        and (sub_slice == "full_release" or "slice" not in d)
    )
    teacher_revision = _scrub_local_path(str(d.get("teacher_revision") or ""))
    tokenizer_hash = _scrub_local_path(str(d.get("tokenizer_hash") or ""))
    raw_topk_k = d.get("topk_k")
    topk_k = int(raw_topk_k) if isinstance(raw_topk_k, int) and not isinstance(raw_topk_k, bool) and raw_topk_k > 0 else None
    has_full_sub = sub_slice == "full_release"

    rec = {
        "slug": slug,
        "arm": arm_name,
        "display_label": arm_name,
        "provider": provider,
        "family_key": fam_key,
        "family_short": fam_short,
        "family_display": fam_disp,
        "format": fmt,
        "format_label": clean_format_label(fmt),
        "ple_mode": str(d.get("ple_mode") or ""),
        "hardware": rc.clean_hardware_display(str(d.get("hardware") or "")),
        "eval_backend": str(d.get("runner") or d.get("eval_backend") or "community_cli"),
        "kl_mode": kl_mode,
        "scoring_mode": scoring_mode,
        "slice": sub_slice,
        "suite_complete": suite_complete,
        "topk_k": topk_k,
        "domains_count": domains_count,
        "is_full_10_domain": is_full_10_domain,
        "is_primary_ranked": is_primary_ranked,
        "trust_tier": "community",
        "submitter": _scrub_local_path(str(d.get("submitter") or "")),
        "hf_repo": hf_repo,
        "revision": revision,
        "is_pinned": bool(re.fullmatch(r"[0-9a-f]{40}", revision)),
        "manifest": manifest,
        "file_sha256": _scrub_local_path(str(d.get("file_sha256") or "")),
        "pack_sha256": str(d.get("corpus_sha256") or d.get("pack_sha256") or ""),
        "fast_pack_sha256": str(d.get("corpus_sha256") or d.get("pack_sha256") or ""),
        "procedural_pack_sha256": "",
        "teacher_revision": teacher_revision,
        "tokenizer_hash": tokenizer_hash,
        "repro_cmd": _build_repro_cmd(
            teacher_repo,
            hf_repo,
            fmt,
            manifest,
            revision=revision,
            slug=slug,
            family_key=fam_key,
            provider=provider,
            kl_mode=kl_mode,
            disk_size_gib=disk_size_gib,
            effective_bpw=eff_bpw,
            slice_name=sub_slice,
        ),
        "visibility": "public",
        "is_private": False,
        "effective_bpw": eff_bpw,
        "effective_bpw_weights_only": None,
        "routed_bpw": routed_bpw,
        "bpw_for_plot": bpw_plot,
        "bpw_kind": "effective" if eff_bpw is not None else ("routed" if routed_bpw is not None else None),
        "bpw_consistency": bpw_status,
        "bpw_computed": _r(bpw_computed, 4),
        "bpw_abs_diff": _r(bpw_abs_diff, 4),
        "footprint_scope": "full",
        "footprint_scopes": {},
        "disk_size_gib": disk_size_gib,
        "teacher_short": teacher_repo.split("/")[-1] if teacher_repo else fam_disp,
        "teacher_repo": teacher_repo,
        "teacher_dtype": str(d.get("teacher_dtype") or "bf16"),
        "top1_pct": {sub_slice: round(top1_rate * 100.0, 2)} if top1_rate is not None else {},
        "has_full": has_full_sub,
        "has_fast": not has_full_sub,
        "has_proc": False,
        "full": slice_blk if has_full_sub else None,
        "fast": None if has_full_sub else slice_blk,
        "proc": None,
        "card_path": "",
    }
    allow_fitq = rc.is_allowed_public_fitq_repo(hf_repo)
    rc.assert_clean(
        json.dumps(rec, ensure_ascii=False, allow_nan=False),
        public=public,
        where=f"submission({slug})",
        allow_public_fitq=allow_fitq,
    )
    return rec


def _match_arm_for_compare(
    meta_blk: dict[str, Any] | None,
    kl_val: float | None,
    arm_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match compare_kl baseline/candidate to an arm record.

    If an explicit arm name is present in `meta_blk`, require an exact arm/slug match
    and NEVER fall through to fuzzy KL matching on a miss.
    """
    if isinstance(meta_blk, dict) and str(meta_blk.get("arm") or "").strip():
        target = str(meta_blk["arm"]).strip()
        for r in arm_records:
            if r["arm"] == target or r["slug"] == target:
                return r
        return None
    if kl_val is None:
        return None
    matches: list[dict[str, Any]] = []
    for r in arm_records:
        for blk_k in ("full", "fast"):
            blk = r.get(blk_k)
            if blk and abs(float(blk["macro_all_kl"]) - float(kl_val)) < 1e-6:
                matches.append(r)
                break
    return matches[0] if len(matches) == 1 else None


def load_paired_diffs(
    results_dir: Path,
    arm_records: list[dict[str, Any]],
    public: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[Path, dict[str, Any]]]]:
    """Auto-discover every compare_*.json under results_dir (fail-fast on corrupt JSON)."""
    diffs: list[dict[str, Any]] = []
    included_paths: list[tuple[Path, dict[str, Any]]] = []
    if not results_dir.is_dir():
        return diffs, included_paths

    for cp in sorted(results_dir.glob("compare_*.json")):
        try:
            d = json.loads(cp.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt paired compare JSON {cp}: {exc}") from exc
        if not isinstance(d, dict):
            raise ValueError(f"Expected JSON object in paired compare file {cp}")
        ma = dict(d.get("macro_all") or {})
        mc = dict(d.get("macro_core") or {})
        mk = dict(d.get("macro_canary") or {})
        ov = dict(d.get("overall_paired_rows") or {})
        bm = dict(d.get("benchmax_alarm") or {})
        by_dom_raw = dict(d.get("by_domain") or {})
        bmeta = d.get("baseline_meta") if isinstance(d.get("baseline_meta"), dict) else None
        cmeta = d.get("candidate_meta") if isinstance(d.get("candidate_meta"), dict) else None
        pdiag = dict(d.get("paired_diagnostics") or {})

        base_rec = _match_arm_for_compare(bmeta, ma.get("base_macro_kl"), arm_records)
        cand_rec = _match_arm_for_compare(cmeta, ma.get("cand_macro_kl"), arm_records)

        rcpt_vis = str(d.get("visibility") or "").strip().lower()
        if public and rcpt_vis in ("private", "internal", "hidden"):
            continue
        if public and ((base_rec and base_rec["is_private"]) or (cand_rec and cand_rec["is_private"])):
            continue
        # Fail-closed (C04): in public mode, BOTH endpoints must be present eligible public arms
        if public and (base_rec is None or cand_rec is None or base_rec["slug"] == cand_rec["slug"]):
            continue

        # Strict receipt binding (C03 / R3-C04): normalize slice inference consistently & reject contradictions
        diff_slice_key = rc.infer_compare_slice(d)
        if diff_slice_key is None:
            continue
        base_sha_cmp = str(
            d.get("baseline_score_sha256")
            or (bmeta or {}).get("score_sha256")
            or (bmeta or {}).get("scorecard_sha256")
            or ""
        ).strip()
        cand_sha_cmp = str(
            d.get("candidate_score_sha256")
            or (cmeta or {}).get("score_sha256")
            or (cmeta or {}).get("scorecard_sha256")
            or ""
        ).strip()
        if base_rec is not None:
            b_live_sha = str(base_rec.get(f"{diff_slice_key}_scorecard_sha256") or "").strip()
            if base_sha_cmp and (not b_live_sha or base_sha_cmp != b_live_sha):
                continue
            b_blk = base_rec.get(diff_slice_key)
            if not b_blk:
                continue
            b_kl_cmp = rc._opt_float(ma.get("base_macro_kl"))
            if b_kl_cmp is not None:
                b_live_kl = float(b_blk["macro_all_kl"])
                if abs(b_kl_cmp - b_live_kl) > max(1e-5, 1e-4 * max(b_live_kl, 1.0)):
                    continue
        if cand_rec is not None:
            c_live_sha = str(cand_rec.get(f"{diff_slice_key}_scorecard_sha256") or "").strip()
            if cand_sha_cmp and (not c_live_sha or cand_sha_cmp != c_live_sha):
                continue
            c_blk = cand_rec.get(diff_slice_key)
            if not c_blk:
                continue
            c_kl_cmp = rc._opt_float(ma.get("cand_macro_kl"))
            if c_kl_cmp is not None:
                c_live_kl = float(c_blk["macro_all_kl"])
                if abs(c_kl_cmp - c_live_kl) > max(1e-5, 1e-4 * max(c_live_kl, 1.0)):
                    continue

        stem_body = re.sub(r"^compare_", "", cp.stem)
        if "_vs_" in stem_body:
            left_s, right_s = stem_body.split("_vs_", 1)
        else:
            left_s, right_s = stem_body, "candidate"

        base_name = (
            str(bmeta["arm"])
            if (bmeta and bmeta.get("arm"))
            else (base_rec["arm"] if base_rec else left_s.replace("_", "-"))
        )
        cand_name = (
            str(cmeta["arm"])
            if (cmeta and cmeta.get("arm"))
            else (cand_rec["arm"] if cand_rec else right_s.replace("_", "-"))
        )
        base_hf = str((bmeta or {}).get("model_id_or_path") or (bmeta or {}).get("hf_repo") or (base_rec or {}).get("hf_repo") or "")
        cand_hf = str((cmeta or {}).get("model_id_or_path") or (cmeta or {}).get("hf_repo") or (cand_rec or {}).get("hf_repo") or "")
        diff_allow_fitq = rc.is_allowed_public_fitq_repo(base_hf) or rc.is_allowed_public_fitq_repo(cand_hf)
        base_vis = (bmeta or {}).get("visibility") or d.get("visibility") or (base_rec or {}).get("visibility")
        cand_vis = (cmeta or {}).get("visibility") or d.get("visibility") or (cand_rec or {}).get("visibility")
        if public and (
            rc.is_private_arm(base_name, visibility=base_vis, hf_repo=base_hf)
            or rc.is_private_arm(cand_name, visibility=cand_vis, hf_repo=cand_hf)
            or (rc.is_private_arm(cp.stem) and not diff_allow_fitq)
            or rc._INTERNAL_PRIVATE_ARM_RE.search(cp.stem)
        ):
            continue

        if cand_rec:
            fam_key, fam_short, fam_disp = cand_rec["family_key"], cand_rec["family_short"], cand_rec["family_display"]
        elif base_rec:
            fam_key, fam_short, fam_disp = base_rec["family_key"], base_rec["family_short"], base_rec["family_display"]
        else:
            fam_key, fam_short, fam_disp = normalize_family(stem_body.split("_")[0], arm_name=cand_name)

        dom_deltas: list[dict[str, Any]] = []
        domains_won = 0
        domains_sig_won = 0
        domains_sig_lost = 0
        for dom in rc.DOMAIN_ORDER + [k for k in sorted(by_dom_raw) if k not in rc.DOMAIN_ORDER]:
            if dom not in by_dom_raw:
                continue
            di = by_dom_raw[dom]
            drel_opt = rc._opt_float(di.get("delta_rel_pct"))
            drel = drel_opt if drel_opt is not None else 0.0
            dm_ci = di.get("ci95_rel_pct")
            if drel_opt is not None and drel_opt < 0.0:
                domains_won += 1
            sig = "tie"
            ci_clean = None
            ci_raw = None
            if isinstance(dm_ci, list) and len(dm_ci) == 2:
                lo_raw = rc._opt_float(dm_ci[0])
                hi_raw = rc._opt_float(dm_ci[1])
                if lo_raw is not None and hi_raw is not None:
                    ci_raw = [lo_raw, hi_raw]
                    ci_clean = [round(lo_raw, 2), round(hi_raw, 2)]
                    # Evaluate significance strictly on UNROUNDED CI bounds; missing CI stays 'tie'
                    if hi_raw < 0.0:
                        sig = "win"
                        domains_sig_won += 1
                    elif lo_raw > 0.0:
                        sig = "loss"
                        domains_sig_lost += 1

            dom_deltas.append(
                {
                    "domain": dom,
                    "label": rc.DOMAIN_LABELS.get(dom, dom),
                    "is_canary": bool(di.get("is_canary", dom.startswith("canary_"))),
                    "base_mean": rc._req_finite_nonneg(di.get("base_mean", 0.0), f"{dom}.base_mean", cp.name),
                    "cand_mean": rc._req_finite_nonneg(di.get("cand_mean", 0.0), f"{dom}.cand_mean", cp.name),
                    "delta_rel_pct": round(drel, 2) if drel_opt is not None else None,
                    "ci95_rel_pct": ci_clean,
                    "ci95_rel_pct_raw": ci_raw,
                    "sig": sig,
                    "win_rate": round(float(di.get("win_rate", 0.0)) * 100.0, 1),
                }
            )

        by_slice_clean = {}
        for sk, si in (d.get("by_slice") or {}).items():
            by_slice_clean[sk] = {
                "delta_rel_pct": _r(rc._opt_float(si.get("delta_rel_pct")), 2),
                "cand_mean": rc._opt_float(si.get("cand_mean")),
                "base_mean": rc._opt_float(si.get("base_mean")),
                "win_rate": round(float(si.get("win_rate", 0.0)) * 100.0, 1),
            }

        by_tier_clean = {}
        for tk, ti in (d.get("by_tier") or {}).items():
            by_tier_clean[tk] = {
                "delta_rel_pct": _r(rc._opt_float(ti.get("delta_rel_pct")), 2),
                "cand_mean": rc._opt_float(ti.get("cand_mean")),
                "base_mean": rc._opt_float(ti.get("base_mean")),
            }

        pdiag_clean: dict[str, Any] = {}
        for pk in ("cliff_rate_1", "tail_kl_1", "control_kl", "kl_irrev", "cvar5_kl", "flip_regret"):
            pv = pdiag.get(pk)
            if isinstance(pv, dict) and pv.get("delta_rel_pct") is not None:
                pdiag_clean[pk] = _r(rc._opt_float(pv["delta_rel_pct"]), 2)
        bctx_v, bctx_st = rc._extract_beta_ctx_scalar(pdiag.get("beta_ctx"))
        if bctx_v is not None:
            pdiag_clean["beta_ctx"] = round(bctx_v, 6)
            pdiag_clean["beta_ctx_status"] = bctx_st

        raw_macro_ci = ma.get("ci95_rel_pct")
        macro_ci_raw: list[float] | None = None
        macro_ci_disp: list[float] | None = None
        if isinstance(raw_macro_ci, list) and len(raw_macro_ci) == 2:
            mlo = rc._opt_float(raw_macro_ci[0])
            mhi = rc._opt_float(raw_macro_ci[1])
            if mlo is not None and mhi is not None:
                macro_ci_raw = [mlo, mhi]
                macro_ci_disp = [round(mlo, 2), round(mhi, 2)]

        raw_boot = d.get("bootstrap_resamples") if d.get("bootstrap_resamples") is not None else d.get("n_bootstrap")
        boot_n = int(raw_boot) if isinstance(raw_boot, (int, float)) and not isinstance(raw_boot, bool) and int(raw_boot) > 0 else None

        rec = {
            "id": cp.stem,
            "family_key": fam_key,
            "family_short": fam_short,
            "family_display": fam_disp,
            "baseline_arm": base_name,
            "candidate_arm": cand_name,
            "baseline_slug": base_rec["slug"] if base_rec else None,
            "candidate_slug": cand_rec["slug"] if cand_rec else None,
            "baseline_score_sha256": base_sha_cmp,
            "candidate_score_sha256": cand_sha_cmp,
            "slice": diff_slice_key,
            "verdict": str(d.get("verdict") or "UNKNOWN").upper(),
            "verdict_reason": rc.safe_text(str(d.get("verdict_reason") or "")),
            "base_macro_kl": rc._req_finite_nonneg(ma.get("base_macro_kl"), "macro_all.base_macro_kl", cp.name),
            "cand_macro_kl": rc._req_finite_nonneg(ma.get("cand_macro_kl"), "macro_all.cand_macro_kl", cp.name),
            "delta_abs": rc._opt_float(ma.get("delta_abs")),
            "delta_rel_pct": _r(rc._opt_float(ma.get("delta_rel_pct")), 2),
            "ci95_rel_pct": macro_ci_disp,
            "ci95_rel_pct_raw": macro_ci_raw,
            "bootstrap_resamples": boot_n,
            "core_delta_rel_pct": _r(rc._opt_float(mc.get("delta_rel_pct")), 2) if mc else None,
            "canary_delta_rel_pct": _r(rc._opt_float(mk.get("delta_rel_pct")), 2) if mk else None,
            "domains_won": domains_won,
            "domains_sig_won": domains_sig_won,
            "domains_sig_lost": domains_sig_lost,
            "domains_total": len(dom_deltas),
            "regressions_count": len(d.get("regressions") or []),
            "rows": int(ov.get("n_rows", 0)),
            "wins": int(ov.get("wins", 0)),
            "losses": int(ov.get("losses", 0)),
            "row_win_rate_pct": round(float(ov.get("win_rate", 0.0)) * 100.0, 1),
            "scored_tokens": int(ov.get("scored_tokens", 0)),
            "benchmax_status": str(bm.get("status") or "N/A").upper(),
            "benchmax_did_rel_pp": _r(rc._opt_float(bm.get("did_rel_pp")), 2),
            "benchmax_did_rel_pct": _r(rc._opt_float(bm.get("did_rel_pp")), 2),
            "benchmax_reason": rc.safe_text(str(bm.get("reason") or "")),
            "by_slice": by_slice_clean,
            "by_tier": by_tier_clean,
            "by_domain": dom_deltas,
            "paired_diagnostics": pdiag_clean,
            "card_path": "",
        }
        rc.assert_clean(
            json.dumps(rec, ensure_ascii=False, allow_nan=False),
            public=public,
            where=f"paired_diff({cp.stem})",
            allow_public_fitq=diff_allow_fitq,
        )
        diffs.append(rec)
        included_paths.append((cp, rec))

    return diffs, included_paths


def build_index_html(public: bool = False) -> str:
    """Return the Kindling AI QuantMark v1.0 Leaderboard HTML matching BusinessMark's design system."""
    private_banner = (
        ""
        if public
        else """  <div class="priv-banner" role="alert">
    <div class="wrap priv-row">
      <span class="priv-pill">PREVIEW</span>
      <span>DO NOT PUBLISH - Preview build containing unverified / internal arms.</span>
    </div>
  </div>
"""
    )
    page_title = (
        "QuantMark Leaderboard · Kindling AI"
        if public
        else "QuantMark Leaderboard (Preview) · Kindling AI"
    )
    footer_credit = (
        "Kindling AI · QuantMark Open Quantization Benchmark (Apache-2.0 License)"
        if public
        else "Kindling AI · QuantMark v1.0 Preview Build (DO NOT PUBLISH)"
    )

    return f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{page_title}</title>
  <meta name="description" content="Kindling AI QuantMark: Open, deterministic token-level quantization benchmark measuring exact full-vocabulary KL divergence against unmodified native-precision teachers across 10 domains, 32K long-context, and procedural checks.">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="Kindling AI">
  <meta property="og:url" content="https://kindlingai.github.io/quantmark/">
  <meta property="og:title" content="{page_title}">
  <meta property="og:description" content="Open, deterministic token-level quantization benchmark measuring exact full-vocabulary KL divergence against unmodified native-precision teachers across 10 domains and 32K context.">
  <meta property="og:image" content="https://kindlingai.github.io/quantmark/assets/og-quantmark.png">
  <meta property="og:image:type" content="image/png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta property="og:image:alt" content="Kindling AI QuantMark: Exact KL for every quant. Full-vocabulary token divergence against unmodified native-precision teachers.">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="{page_title}">
  <meta name="twitter:description" content="Open, deterministic token-level quantization benchmark measuring exact full-vocabulary KL divergence against unmodified native-precision teachers across 10 domains and 32K context.">
  <meta name="twitter:image" content="https://kindlingai.github.io/quantmark/assets/og-quantmark.png">
  <meta name="twitter:image:alt" content="Kindling AI QuantMark: Exact KL for every quant. Full-vocabulary token divergence against unmodified native-precision teachers.">
  <meta name="theme-color" content="#FF6B1A">
  <link rel="icon" href="./assets/favicon.svg" type="image/svg+xml">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --ink: #16130F;
      --canvas: #13100D;
      --surface-0: #110E0B;
      --surface-1: #181410;
      --surface-2: #1E1914;
      --surface-3: #28211A;
      --paper: #F2EDE4;
      --muted: #A39A8C;
      --dim: #7D7468;
      --ember: #FF6B1A;
      --ember-deep: #E8590C;
      --amber: #FFC24A;
      --gold: #EAB531;
      --white-hot: #FFF6E3;
      --good: #6EE7A0;
      --good-bg: rgba(110, 231, 160, 0.13);
      --warn: #FFC24A;
      --warn-bg: rgba(255, 194, 74, 0.14);
      --bad: #EF6A50;
      --bad-bg: rgba(239, 106, 80, 0.16);
      --comm: #FFC24A;
      --comm-bg: rgba(234, 181, 49, 0.13);
      --line: rgba(242, 237, 228, 0.09);
      --line-strong: rgba(242, 237, 228, 0.17);
      --line-ignited: rgba(255, 107, 26, 0.45);
      --font-display: "Space Grotesk", ui-sans-serif, system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
      --radius: 12px;
      color-scheme: dark;
    }}

    * {{ box-sizing: border-box; }}
    html {{
      accent-color: var(--ember);
      scrollbar-color: var(--surface-3) var(--canvas);
      scroll-behavior: smooth;
    }}
    body {{
      margin: 0;
      background:
        radial-gradient(900px 420px at 85% -6%, rgba(255, 107, 26, 0.11), transparent 60%),
        radial-gradient(700px 360px at 12% 4%, rgba(255, 194, 74, 0.06), transparent 60%),
        var(--canvas);
      color: var(--paper);
      font-family: var(--font-display);
      font-size: 15px;
      line-height: 1.5;
      min-height: 100vh;
      overflow-x: clip;
      -webkit-font-smoothing: antialiased;
    }}
    a {{ color: var(--amber); text-underline-offset: 3px; }}
    a:hover {{ color: var(--white-hot); }}
    code, pre, .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
    button, input, select {{ font-family: inherit; color: inherit; }}

    .wrap {{ max-width: 1400px; margin: 0 auto; padding: 0 18px; }}
    @media (min-width: 720px) {{ .wrap {{ padding: 0 24px; }} }}

    /* Private preview banner (omitted in --public builds) */
    .priv-banner {{
      background: var(--bad-bg);
      border-bottom: 1px solid rgba(239, 106, 80, 0.45);
      color: var(--paper);
      font-size: 12.5px;
      padding: 8px 0;
    }}
    .priv-row {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .priv-pill {{
      background: var(--bad);
      color: var(--ink);
      font-weight: 700;
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      letter-spacing: 0.05em;
    }}

    /* Header (matches BusinessMark) */
    .site-header {{
      position: sticky; top: 0; z-index: 30;
      background: rgba(19, 16, 13, 0.86);
      backdrop-filter: blur(12px) saturate(1.2);
      border-bottom: 1px solid var(--line);
    }}
    .header-row {{
      display: flex; align-items: center; justify-content: space-between;
      height: 64px; gap: 16px;
    }}
    .brand {{
      display: flex; align-items: center; gap: 14px;
      text-decoration: none; color: var(--paper); min-width: 0;
    }}
    .brand img {{ height: 28px; width: auto; display: block; flex-shrink: 0; }}
    .brand-sep {{ width: 1px; height: 20px; background: var(--line-strong); flex-shrink: 0; }}
    .brand-sub {{
      font-size: 13px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
      color: var(--amber); white-space: nowrap;
    }}
    .nav {{ display: flex; align-items: center; gap: 8px; flex-shrink: 0; }}
    .nav a, .nav .nav-btn {{
      text-decoration: none; color: var(--muted); font-size: 14px; font-weight: 500;
      padding: 7px 12px; border-radius: 8px; transition: color 0.15s, background 0.15s;
      background: transparent; border: 0; cursor: pointer; white-space: nowrap;
    }}
    .nav a:hover, .nav .nav-btn:hover {{ color: var(--paper); background: var(--surface-2); }}
    .nav .nav-cta {{
      background: rgba(255, 107, 26, 0.14); color: var(--amber);
      border: 1px solid var(--line-ignited); font-weight: 600;
    }}
    .nav .nav-cta:hover {{ background: var(--ember); color: var(--ink); border-color: var(--ember); }}

    /* Hero + Chamfered Open-Aperture KPI Panel */
    .hero {{ padding: 40px 0 24px; }}
    .kicker {{
      display: inline-flex; align-items: center; gap: 8px;
      padding: 4px 12px; border-radius: 999px;
      background: rgba(234, 181, 49, 0.10); border: 1px solid rgba(234, 181, 49, 0.30);
      color: var(--gold); font-family: var(--font-mono); font-size: 12px; font-weight: 600;
      margin-bottom: 14px; max-width: 100%;
    }}
    .kicker-dot {{
      width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0;
      background: var(--ember); box-shadow: 0 0 8px var(--ember);
    }}
    .hero-grid {{
      display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
      gap: 28px; align-items: end;
    }}
    @media (max-width: 960px) {{ .hero-grid {{ grid-template-columns: 1fr; }} }}
    h1 {{
      font-size: clamp(30px, 4.2vw, 50px); line-height: 1.06;
      letter-spacing: -0.03em; margin: 0 0 12px; font-weight: 700;
      color: var(--white-hot);
    }}
    .ember {{ color: var(--ember); }}
    .lede {{ color: var(--muted); font-size: 15.5px; max-width: 62ch; margin: 0; }}

    .aperture {{ position: relative; min-width: 0; }}
    .chamfer {{
      --c: 12px; position: relative;
      background: linear-gradient(160deg, var(--surface-2), var(--surface-1));
      clip-path: polygon(var(--c) 0, calc(100% - var(--c)) 0, 100% var(--c), 100% calc(100% - var(--c)),
        calc(100% - var(--c)) 100%, var(--c) 100%, 0 calc(100% - var(--c)), 0 var(--c));
      padding: 18px 20px;
    }}
    .chamfer::before {{
      content: ""; position: absolute; inset: 0; pointer-events: none;
      border: 1px solid var(--line-ignited);
      --cut: transparent calc(50% - 1px), var(--line-ignited) calc(50% - 1px) calc(50% + 1px), transparent calc(50% + 1px);
      background:
        linear-gradient(to bottom right, var(--cut)) top left,
        linear-gradient(to bottom left, var(--cut)) top right,
        linear-gradient(to top right, var(--cut)) bottom left,
        linear-gradient(to top left, var(--cut)) bottom right;
      background-size: var(--c) var(--c); background-repeat: no-repeat; background-origin: border-box;
    }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px;
    }}
    .kpi {{ padding: 4px 2px; min-width: 0; }}
    .kpi-label {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }}
    .kpi-val {{
      font-family: var(--font-mono); font-size: 21px; font-weight: 700;
      color: var(--white-hot); font-variant-numeric: tabular-nums; margin-top: 2px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }}
    .kpi-val .accent {{ color: var(--amber); }}
    .kpi-sub {{
      font-size: 12px; color: var(--dim); margin-top: 2px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }}

    /* Model Selector + Teacher Strip */
    .model-section {{ margin: 4px 0 14px; }}
    .model-bar {{
      display: flex; align-items: center; gap: 7px;
      overflow-x: auto; padding: 2px 2px 6px;
      scrollbar-width: thin;
    }}
    .model-pill {{
      display: inline-flex; align-items: center; gap: 8px;
      padding: 8px 14px; border-radius: 9px;
      border: 1px solid var(--line-strong);
      background: var(--surface-1); color: var(--muted);
      font-family: var(--font-display); font-size: 13.5px; font-weight: 600;
      white-space: nowrap; cursor: pointer; transition: all 0.15s; flex-shrink: 0;
    }}
    .model-pill:hover {{ color: var(--paper); border-color: var(--muted); background: var(--surface-2); }}
    .model-pill.active {{
      background: var(--ember); border-color: var(--ember); color: var(--ink);
      box-shadow: 0 4px 14px -4px rgba(255, 107, 26, 0.65);
    }}
    .model-pill.queued {{ opacity: 0.65; }}
    .model-pill.queued:hover, .model-pill.queued.active {{ opacity: 1; }}
    .model-count {{
      font-family: var(--font-mono); font-size: 11px; font-weight: 600;
      padding: 1px 6px; border-radius: 999px;
      background: rgba(242, 237, 228, 0.08); color: var(--muted);
    }}
    .model-pill.active .model-count {{
      background: rgba(0, 0, 0, 0.22); color: var(--ink);
    }}

    .teacher-strip {{
      margin-top: 8px;
      padding: 11px 16px;
      background: var(--surface-1);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      display: flex; align-items: center; justify-content: space-between;
      gap: 12px; flex-wrap: wrap;
      font-size: 13px; color: var(--muted);
    }}
    .teacher-meta {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; min-width: 0; }}
    .teacher-meta strong {{ color: var(--white-hot); font-size: 14px; }}
    .teacher-chip {{
      font-family: var(--font-mono); font-size: 12px; font-weight: 500;
      background: var(--surface-0); border: 1px solid var(--line-strong);
      padding: 3px 9px; border-radius: 6px; color: var(--amber);
      max-width: 100%; overflow: hidden; text-overflow: ellipsis;
    }}
    .teacher-hint {{ font-size: 12.5px; color: var(--dim); }}

    /* Controls Panel: Hardware Presets + Filters */
    .controls-shell {{
      background: var(--surface-2);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 14px 16px;
      margin-bottom: 14px;
      display: flex; flex-direction: column; gap: 12px;
    }}
    .hw-row {{
      display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
    }}
    .hw-label {{
      font-size: 11.5px; font-weight: 600; color: var(--muted);
      text-transform: uppercase; letter-spacing: 0.07em;
      margin-right: 4px; white-space: nowrap;
    }}
    .chip {{
      font-family: var(--font-display); font-size: 12.5px; font-weight: 500;
      padding: 5px 11px; border-radius: 999px; cursor: pointer;
      border: 1px solid var(--line-strong); background: transparent; color: var(--muted);
      transition: all 0.14s; white-space: nowrap;
    }}
    .chip:hover {{ color: var(--paper); border-color: var(--muted); }}
    .chip.active {{
      background: var(--paper); color: var(--ink); border-color: var(--paper); font-weight: 600;
    }}
    .custom-gb {{
      display: inline-flex; align-items: center; gap: 6px;
      margin-left: auto; font-size: 12.5px; color: var(--muted); white-space: nowrap;
    }}
    .custom-gb input {{
      width: 92px; padding: 5px 9px; border-radius: 8px;
      border: 1px solid var(--line-strong); background: var(--surface-0);
      font-family: var(--font-mono); font-size: 12.5px; color: var(--paper);
    }}
    .custom-gb input:focus {{ outline: none; border-color: var(--ember); }}

    .toolbar {{
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
      padding-top: 10px; border-top: 1px solid var(--line);
    }}
    .search-input {{
      flex: 1 1 220px; min-width: 170px;
      padding: 7px 11px; border-radius: 8px;
      border: 1px solid var(--line-strong); background: var(--surface-0);
      color: var(--paper); font-size: 13px;
    }}
    .search-input::placeholder {{ color: var(--dim); }}
    .search-input:focus, .filter-select:focus {{ outline: none; border-color: var(--ember); }}
    .filter-select {{
      padding: 7px 10px; border-radius: 8px;
      border: 1px solid var(--line-strong); background: var(--surface-0);
      color: var(--paper); font-size: 13px; cursor: pointer;
    }}
    .seg-group {{
      display: inline-flex; background: var(--surface-0); padding: 3px;
      border-radius: 9px; border: 1px solid var(--line);
    }}
    .seg-btn {{
      border: 0; background: transparent;
      padding: 5px 11px; border-radius: 6px;
      font-size: 12.5px; font-weight: 600; color: var(--muted);
      cursor: pointer; transition: all 0.14s; white-space: nowrap;
    }}
    .seg-btn:hover {{ color: var(--paper); }}
    .seg-btn.active {{
      background: var(--ember); color: var(--ink);
      box-shadow: 0 2px 10px -3px rgba(255, 107, 26, 0.6);
    }}

    /* Mobile Sort Row (matches BusinessMark) */
    .mobile-sort-row {{
      display: none; width: 100%; align-items: center; gap: 8px;
    }}
    .mobile-sort-label {{ font-size: 12px; color: var(--muted); white-space: nowrap; }}
    .mobile-sort-select {{
      flex: 1; min-width: 0;
      background: var(--surface-0); border: 1px solid var(--line-strong);
      border-radius: 8px; padding: 7px 10px; color: var(--paper); font-size: 13px;
    }}
    .mobile-sort-select:focus {{ outline: none; border-color: var(--ember); }}
    .mobile-sort-dir {{
      background: var(--surface-0); border: 1px solid var(--line-strong);
      border-radius: 8px; padding: 7px 11px; color: var(--amber);
      font-family: var(--font-mono); font-size: 12px; font-weight: 600;
      cursor: pointer; white-space: nowrap;
    }}

    /* Pareto Scatter Panel */
    .pareto-card {{
      background: var(--surface-1);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 16px 18px;
      margin-bottom: 16px;
      display: none;
    }}
    .pareto-card.open {{ display: block; }}
    .pareto-head {{
      display: flex; align-items: center; justify-content: space-between;
      gap: 10px; flex-wrap: wrap; margin-bottom: 12px;
    }}
    .pareto-title {{ font-size: 15px; font-weight: 700; color: var(--white-hot); }}
    .pareto-controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .pareto-wrap {{ position: relative; width: 100%; max-width: 100%; overflow-x: auto; }}
    #pareto-svg {{ width: 100%; min-width: 820px; height: 360px; display: block; }}
    .p-dot {{ cursor: pointer; outline: none; }}
    .p-dot:focus {{ stroke: var(--amber); stroke-width: 2.8; }}
    .scope-badge {{
      display: inline-block; font-family: var(--font-mono); font-size: 10px; font-weight: 600;
      padding: 1px 6px; border-radius: 5px; margin-top: 2px;
      background: rgba(255, 194, 74, 0.14); color: var(--amber);
      border: 1px solid rgba(255, 194, 74, 0.34); white-space: nowrap;
    }}
    .mode-badge {{
      display: inline-block; font-family: var(--font-mono); font-size: 10px; font-weight: 600;
      padding: 1px 6px; border-radius: 5px; margin-left: 4px;
      background: rgba(239, 106, 80, 0.14); color: var(--bad);
      border: 1px solid rgba(239, 106, 80, 0.34); white-space: nowrap;
    }}
    .pareto-legend {{
      display: flex; gap: 12px; flex-wrap: wrap;
      margin-top: 10px; font-size: 12px; color: var(--muted);
    }}
    .leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
    .leg-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}

    /* Desktop Table Shell (matches BusinessMark) */
    .table-shell {{
      background: var(--surface-1);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      overflow: hidden;
      box-shadow: 0 20px 50px -28px rgba(0, 0, 0, 0.85);
    }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
    thead th {{
      position: sticky; top: 0; background: var(--surface-2);
      border-bottom: 1px solid var(--line-strong);
      padding: 11px 12px; font-size: 11px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted);
      text-align: left; white-space: nowrap; user-select: none;
      transition: color 0.12s;
    }}
    thead th.sortable {{ cursor: pointer; }}
    thead th.sortable:hover, thead th.sort-active {{ color: var(--amber); }}
    thead th.right {{ text-align: right; }}
    thead th.center {{ text-align: center; }}
    thead th .arrow {{ display: inline-block; margin-left: 4px; font-size: 10px; opacity: 0.9; }}
    tbody tr {{
      border-bottom: 1px solid var(--line);
      cursor: pointer; transition: background 0.12s;
    }}
    tbody tr:last-child {{ border-bottom: 0; }}
    tbody tr:hover {{ background: rgba(255, 107, 26, 0.08); }}
    tbody td {{ padding: 11px 12px; vertical-align: middle; }}
    tbody td.right {{ text-align: right; }}
    tbody td.center {{ text-align: center; }}

    .q-cell {{ display: flex; align-items: center; gap: 10px; min-width: 0; }}
    .rank-num {{
      font-family: var(--font-mono); font-size: 12px; font-weight: 700;
      color: var(--dim); width: 26px; text-align: center; flex-shrink: 0;
    }}
    tr.top-1 .rank-num {{ color: var(--amber); }}
    tr.top-2 .rank-num, tr.top-3 .rank-num {{ color: var(--paper); }}
    .q-name {{ font-weight: 600; font-size: 14px; color: var(--white-hot); line-height: 1.3; }}
    .q-prov {{ font-size: 12px; color: var(--dim); margin-top: 1px; }}

    .fmt-badge {{
      display: inline-block; font-family: var(--font-mono); font-size: 11px; font-weight: 600;
      padding: 2px 7px; border-radius: 6px;
      background: rgba(255, 107, 26, 0.14); color: #FF9352;
      border: 1px solid rgba(255, 107, 26, 0.32); white-space: nowrap;
    }}
    .fmt-badge.fmt-fp8 {{
      background: rgba(234, 181, 49, 0.12); color: var(--gold);
      border-color: rgba(234, 181, 49, 0.30);
    }}
    .fmt-badge.fmt-exlr8 {{
      background: rgba(255, 107, 26, 0.22); color: var(--amber);
      border-color: rgba(255, 107, 26, 0.45);
    }}
    .size-main {{ font-family: var(--font-mono); font-weight: 600; font-size: 13px; color: var(--paper); white-space: nowrap; }}
    .size-sub {{ font-family: var(--font-mono); font-size: 11px; color: var(--dim); white-space: nowrap; margin-top: 1px; }}
    .score-main {{ font-family: var(--font-mono); font-weight: 700; font-size: 14.5px; color: var(--white-hot); white-space: nowrap; }}
    .score-sub {{ font-family: var(--font-mono); font-size: 11px; color: var(--muted); white-space: nowrap; margin-top: 1px; }}
    .score-hi {{ color: var(--good); }}
    .score-mid {{ color: var(--amber); }}
    .score-lo {{ color: var(--bad); }}

    /* Compact 10-Domain Strip */
    .dom-strip-wrap {{ display: flex; flex-direction: column; gap: 4px; min-width: 146px; }}
    .dom-strip {{ display: flex; align-items: flex-end; gap: 3px; height: 18px; }}
    .dom-bar {{ width: 11px; border-radius: 2px; min-height: 3px; transition: transform 0.1s; }}
    .dom-bar:hover {{ transform: scaleY(1.15); }}
    .dom-range {{ font-family: var(--font-mono); font-size: 11px; color: var(--dim); }}

    /* Status & Benchmax Badges */
    .badge-tier {{
      display: inline-flex; align-items: center; gap: 4px;
      padding: 2px 8px; border-radius: 6px;
      font-family: var(--font-mono); font-size: 11px; font-weight: 600; white-space: nowrap;
    }}
    .tier-verified {{
      background: var(--good-bg); color: var(--good);
      border: 1px solid rgba(110, 231, 160, 0.28);
    }}
    .tier-community {{
      background: var(--comm-bg); color: var(--gold);
      border: 1px solid rgba(234, 181, 49, 0.30);
    }}
    .bm-ok {{ color: var(--good); font-weight: 600; }}
    .bm-watch {{ color: var(--warn); font-weight: 600; }}
    .bm-flag {{ color: var(--bad); font-weight: 600; }}
    .bm-na {{ color: var(--dim); }}

    .card-btn {{
      font-family: var(--font-mono); font-size: 11.5px; font-weight: 600;
      color: var(--gold); background: rgba(234, 181, 49, 0.10);
      border: 1px solid rgba(234, 181, 49, 0.32); border-radius: 6px;
      padding: 4px 10px; cursor: pointer; transition: all 0.14s; white-space: nowrap;
    }}
    .card-btn:hover {{ background: var(--gold); color: var(--ink); border-color: var(--gold); }}

    .btn {{
      display: inline-flex; align-items: center; gap: 6px;
      padding: 6px 12px; border-radius: 8px;
      border: 1px solid var(--line-strong); background: var(--surface-3); color: var(--paper);
      font-size: 13px; font-weight: 600; cursor: pointer; text-decoration: none;
      transition: border-color 0.14s, background 0.14s;
    }}
    .btn:hover {{ border-color: var(--muted); background: #332B22; color: var(--white-hot); }}
    .btn-primary {{
      background: var(--ember); border-color: var(--ember); color: var(--ink);
    }}
    .btn-primary:hover {{ background: #FF823D; border-color: #FF823D; color: var(--ink); }}

    .table-foot {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
      padding: 12px 16px; background: var(--surface-2); border-top: 1px solid var(--line);
      font-size: 12.5px; color: var(--muted);
    }}
    .empty-state {{ padding: 40px 20px; text-align: center; color: var(--muted); }}
    .empty-state h3 {{ margin: 0 0 6px; color: var(--white-hot); font-size: 16px; }}

    /* Mobile Score Cards (matches BusinessMark) */
    .mobile-cards {{
      display: none; padding: 10px; gap: 10px; flex-direction: column;
    }}
    .m-card {{
      background: var(--surface-2); border: 1px solid var(--line-strong);
      border-radius: 11px; padding: 12px 13px; cursor: pointer;
      transition: border-color 0.14s, background 0.14s;
    }}
    .m-card:active, .m-card:hover {{ border-color: var(--line-ignited); background: #231D17; }}
    .m-card.top-1 {{
      border-color: rgba(255, 194, 74, 0.42);
      background: linear-gradient(175deg, rgba(255, 194, 74, 0.07), var(--surface-2) 48%);
    }}
    .m-card-head {{
      display: flex; align-items: flex-start; justify-content: space-between; gap: 10px;
    }}
    .m-card-id {{ display: flex; align-items: flex-start; gap: 9px; min-width: 0; flex: 1; }}
    .m-rank {{
      font-family: var(--font-mono); font-size: 12px; font-weight: 700;
      min-width: 26px; height: 26px; border-radius: 7px;
      background: var(--surface-0); border: 1px solid var(--line-strong); color: var(--dim);
      display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; margin-top: 1px;
    }}
    .m-card.top-1 .m-rank {{
      color: var(--amber); border-color: rgba(255, 194, 74, 0.45); background: rgba(255, 194, 74, 0.12);
    }}
    .m-card.top-2 .m-rank, .m-card.top-3 .m-rank {{ color: var(--paper); }}
    .m-title-wrap {{ min-width: 0; flex: 1; }}
    .m-title {{
      font-weight: 700; font-size: 14.5px; line-height: 1.25;
      color: var(--white-hot); word-break: break-word;
    }}
    .m-meta {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 5px;
      margin-top: 4px; font-size: 11.5px; color: var(--muted);
    }}
    .m-score-box {{
      text-align: right; flex-shrink: 0;
      display: flex; flex-direction: column; align-items: flex-end; gap: 2px;
    }}
    .m-score-num {{
      font-family: var(--font-mono); font-size: 17px; font-weight: 700; line-height: 1.1;
      color: var(--white-hot); font-variant-numeric: tabular-nums;
    }}
    .m-score-sub {{ font-family: var(--font-mono); font-size: 10.5px; color: var(--muted); }}
    .m-stats {{
      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 7px; margin-top: 10px; padding-top: 9px; border-top: 1px solid var(--line);
    }}
    .m-stat {{
      background: var(--surface-1); border: 1px solid var(--line);
      border-radius: 8px; padding: 6px 8px; min-width: 0;
    }}
    .m-stat-label {{
      font-size: 9.5px; font-weight: 600; letter-spacing: 0.06em;
      text-transform: uppercase; color: var(--dim);
    }}
    .m-stat-val {{
      font-family: var(--font-mono); font-size: 12.5px; font-weight: 700;
      color: var(--paper); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }}
    .m-card-foot {{
      display: flex; align-items: center; justify-content: space-between;
      gap: 8px; margin-top: 9px;
    }}

    /* Methodology & Submit Section (matches BusinessMark) */
    .info-section {{ padding: 38px 0 52px; }}
    .info-grid {{
      display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.12fr); gap: 22px;
    }}
    @media (max-width: 900px) {{ .info-grid {{ grid-template-columns: minmax(0, 1fr); }} }}
    .panel {{
      background: var(--surface-2); border: 1px solid var(--line);
      border-radius: var(--radius); padding: 22px 24px; min-width: 0;
    }}
    .panel h2 {{
      font-size: 20px; margin: 0 0 10px; letter-spacing: -0.02em; color: var(--white-hot);
    }}
    .panel p {{ margin: 0 0 12px; color: var(--muted); font-size: 14px; }}
    .panel ul {{ margin: 0; padding-left: 18px; color: var(--muted); font-size: 13.5px; }}
    .panel li {{ margin: 6px 0; }}
    .panel li strong {{ color: var(--paper); }}

    .code-box {{
      position: relative;
      background: #0E0C09; border: 1px solid var(--line-strong); border-radius: 9px;
      padding: 12px 66px 12px 14px; overflow-x: auto;
      font-family: var(--font-mono); font-size: 12px; line-height: 1.55;
      color: var(--paper); margin: 10px 0 12px;
      white-space: pre-wrap; word-break: break-word;
    }}
    .code-box .cm {{ color: var(--dim); }}
    .code-box .kw {{ color: var(--amber); }}
    .copy-btn {{
      position: absolute; top: 8px; right: 8px;
      font-family: var(--font-mono); font-size: 11px; font-weight: 600;
      padding: 3px 9px; border-radius: 6px; cursor: pointer;
      background: var(--surface-3); color: var(--amber); border: 1px solid var(--line-strong);
    }}
    .copy-btn:hover {{ background: var(--ember); color: var(--ink); border-color: var(--ember); }}

    /* Footer (matches BusinessMark) */
    .site-footer {{ border-top: 1px solid var(--line); padding: 20px 0 32px; color: var(--dim); font-size: 13px; }}
    .footer-row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
    .footer-links {{ display: flex; flex-wrap: wrap; gap: 16px; }}
    .footer-links a {{ color: var(--muted); text-decoration: none; }}
    .footer-links a:hover {{ color: var(--amber); }}

    /* Slide-Over Detail Drawer */
    .backdrop {{
      position: fixed; inset: 0;
      background: rgba(10, 8, 6, 0.80); backdrop-filter: blur(6px);
      z-index: 60; display: none;
    }}
    .backdrop.open {{ display: block; }}
    .drawer {{
      position: fixed; top: 0; right: 0; height: 100vh;
      width: min(760px, 100vw);
      background: var(--surface-1); border-left: 1px solid var(--line-strong);
      box-shadow: 0 32px 80px rgba(0, 0, 0, 0.78);
      z-index: 70; transform: translateX(100%); transition: transform 0.2s ease;
      display: flex; flex-direction: column;
    }}
    .drawer.open {{ transform: translateX(0); }}
    .drawer-head {{
      padding: 16px 20px; background: var(--surface-2); border-bottom: 1px solid var(--line);
      display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
    }}
    .drawer-title {{ font-size: 17px; font-weight: 700; color: var(--white-hot); margin: 0 0 4px; word-break: break-word; }}
    .drawer-sub {{ font-size: 12.5px; color: var(--muted); display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
    .close-btn {{
      border: 1px solid var(--line-strong); background: var(--surface-3); color: var(--paper);
      border-radius: 8px; width: 32px; height: 32px; font-size: 18px; cursor: pointer;
      display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    }}
    .close-btn:hover {{ border-color: var(--ember); color: var(--amber); }}
    .drawer-kpis {{
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px; padding: 12px 20px; background: var(--surface-0); border-bottom: 1px solid var(--line);
    }}
    @media (max-width: 560px) {{ .drawer-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .kpi-box {{
      background: var(--surface-2); border: 1px solid var(--line);
      border-radius: 8px; padding: 8px 10px; min-width: 0;
    }}
    .kpi-lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-box .kpi-val {{
      font-size: 13.5px; line-height: 1.25; margin-top: 2px;
      white-space: normal; overflow: visible; text-overflow: clip; overflow-wrap: anywhere;
    }}
    .drawer-tabs {{
      display: flex; border-bottom: 1px solid var(--line);
      padding: 0 16px; gap: 4px; background: var(--surface-2); overflow-x: auto;
    }}
    .dtab {{
      padding: 10px 12px; border: 0; border-bottom: 2px solid transparent;
      background: transparent; font-size: 13px; font-weight: 600;
      color: var(--muted); cursor: pointer; white-space: nowrap;
    }}
    .dtab:hover {{ color: var(--paper); }}
    .dtab.active {{ color: var(--amber); border-bottom-color: var(--ember); }}
    .drawer-body {{ flex: 1; overflow-y: auto; padding: 18px 20px 28px; }}
    .sub-h {{
      font-size: 11.5px; font-weight: 600; text-transform: uppercase;
      letter-spacing: 0.07em; color: var(--amber); margin: 16px 0 8px;
    }}
    .sub-h:first-child {{ margin-top: 0; }}

    /* Domain Breakdown Bars in Drawer */
    .dom-row {{
      display: grid; grid-template-columns: 120px 1fr 64px 76px;
      align-items: center; gap: 10px; padding: 7px 0;
      border-bottom: 1px solid var(--line); font-size: 13px;
    }}
    .dom-row:last-child {{ border-bottom: 0; }}
    .dom-bar-track {{ height: 9px; background: var(--surface-3); border-radius: 999px; overflow: hidden; }}
    .dom-bar-fill {{ height: 100%; border-radius: 999px; }}
    .dom-fid {{ font-family: var(--font-mono); font-weight: 700; text-align: right; color: var(--white-hot); }}
    .dom-kl {{ font-family: var(--font-mono); font-size: 12px; color: var(--muted); text-align: right; }}

    /* Card Preview Tab inside Drawer */
    .card-preview-bar {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; margin-bottom: 12px;
    }}
    .card-preview-frame {{
      background: #0E0C09; border: 1px solid var(--line-strong); border-radius: 10px;
      padding: 10px; display: flex; justify-content: center;
    }}
    .card-preview-frame img {{ max-width: 100%; height: auto; display: block; border-radius: 8px; }}

    /* Compare Tab */
    .cmp-picker {{
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 14px;
    }}
    .cmp-picker select {{ flex: 1; min-width: 200px; max-width: 100%; }}
    .cmp-summary {{
      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px; margin-bottom: 14px;
    }}
    .cmp-table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    .cmp-table th {{
      text-align: left; padding: 8px 8px; background: var(--surface-2);
      border-bottom: 1px solid var(--line-strong); font-size: 10.5px;
      text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted);
    }}
    .cmp-table td {{
      padding: 7px 8px; border-bottom: 1px solid var(--line);
      font-family: var(--font-mono); color: var(--paper);
    }}
    .cmp-table td:first-child {{ font-family: var(--font-display); font-weight: 500; }}
    .delta-good {{ color: var(--good); font-weight: 600; }}
    .delta-bad {{ color: var(--bad); font-weight: 600; }}
    .delta-neu {{ color: var(--muted); }}

    /* Technical Appendix */
    .kv-grid {{
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px; margin-bottom: 14px;
    }}
    @media (max-width: 520px) {{ .kv-grid {{ grid-template-columns: 1fr; }} }}
    .kv-item {{
      padding: 8px 10px; border: 1px solid var(--line);
      border-radius: 8px; background: var(--surface-2); min-width: 0;
    }}
    .kv-k {{ font-size: 11px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kv-v {{ font-family: var(--font-mono); font-size: 12.5px; color: var(--paper); margin-top: 2px; word-break: break-all; }}

    /* Submit Modal */
    .modal {{
      position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%);
      width: min(660px, calc(100vw - 24px)); max-height: 88vh; overflow-y: auto;
      background: var(--surface-1); border: 1px solid var(--line-strong);
      border-radius: 14px; box-shadow: 0 32px 80px rgba(0, 0, 0, 0.80);
      z-index: 80; padding: 20px 22px; display: none;
    }}
    .modal.open {{ display: block; }}
    .step-list {{ display: flex; flex-direction: column; gap: 12px; margin-top: 14px; }}
    .step-card {{
      padding: 12px 14px; border: 1px solid var(--line);
      border-radius: 10px; background: var(--surface-2);
    }}
    .step-title {{ font-weight: 600; color: var(--white-hot); margin-bottom: 6px; font-size: 13.5px; }}

    /* Responsive Breakpoints (360 / 390 / 768 / 1440px zero overflow) */
    @media (max-width: 960px) {{
      .nav a:not(.nav-cta) {{ display: none; }}
    }}

    @media (max-width: 900px) {{
      .table-scroll {{ display: none; }}
      .mobile-cards {{ display: flex; }}
      .mobile-sort-row {{ display: flex; }}
    }}

    @media (max-width: 720px) {{
      .wrap {{ padding: 0 14px; }}
      .header-row {{ height: 56px; gap: 10px; }}
      .brand {{ gap: 10px; }}
      .brand img {{ height: 22px; }}
      .brand-sep {{ height: 16px; }}
      .brand-sub {{ font-size: 11.5px; letter-spacing: 0.06em; }}
      .nav {{ gap: 6px; }}
      .nav a:not(.nav-cta), .nav .nav-btn {{ display: none; }}
      .nav .nav-cta {{ font-size: 12px; padding: 6px 10px; }}

      .hero {{ padding: 20px 0 16px; }}
      .kicker {{ font-size: 11px; padding: 4px 10px; margin-bottom: 10px; }}
      h1 {{ font-size: clamp(25px, 7.2vw, 34px); margin-bottom: 10px; }}
      .lede {{ font-size: 14px; line-height: 1.48; }}
      .hero-grid {{ gap: 16px; }}

      .chamfer {{ padding: 14px 14px; --c: 10px; }}
      .kpi-grid {{ gap: 10px 12px; }}
      .kpi-label {{ font-size: 10px; }}
      .kpi-val {{ font-size: clamp(16px, 4.6vw, 20px); }}
      .kpi-sub {{ font-size: 11px; }}

      .teacher-strip {{ padding: 10px 12px; font-size: 12px; }}
      .controls-shell {{ padding: 11px 12px; gap: 10px; }}
      .custom-gb {{ margin-left: 0; }}
      .toolbar {{ gap: 8px; }}
      .search-input {{ flex: 1 1 100%; min-width: 0; }}
      .filter-select {{ flex: 1 1 calc(50% - 4px); min-width: 0; }}
      .seg-group {{ flex: 1 1 auto; display: flex; }}
      .seg-btn {{ flex: 1; text-align: center; padding: 6px 8px; font-size: 12px; }}

      .table-foot {{ padding: 10px 12px; font-size: 11.5px; }}
      .info-section {{ padding: 26px 0 40px; }}
      .panel {{ padding: 16px 16px; }}
      .panel h2 {{ font-size: 18px; }}
      .code-box {{ font-size: 11.5px; padding: 10px 58px 10px 11px; }}

      .drawer-head {{ padding: 13px 14px; }}
      .drawer-kpis {{ padding: 10px 14px; }}
      .drawer-body {{ padding: 14px 14px 24px; }}
      .dom-row {{ grid-template-columns: 96px 1fr 56px 64px; gap: 6px; font-size: 12px; }}
      .cmp-summary {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
{private_banner}
  <header class="site-header">
    <div class="wrap header-row">
      <a class="brand" href="#">
        <img src="./assets/kindling-lockup-on-dark.svg" alt="Kindling AI" height="28">
        <span class="brand-sep"></span>
        <span class="brand-sub">QuantMark</span>
      </a>
      <nav class="nav">
        <a href="#leaderboard">Leaderboard</a>
        <button class="nav-btn" type="button" id="submit-modal-btn">Submit a Quant</button>
        <a href="https://github.com/kindlingai/businessmark" target="_blank" rel="noopener">BusinessMark</a>
        <a href="https://github.com/kindlingai/realmark" target="_blank" rel="noopener">RealMark</a>
        <a class="nav-cta" href="https://github.com/kindlingai/quantmark" target="_blank" rel="noopener">GitHub Repo</a>
      </nav>
    </div>
  </header>

  <main class="wrap">
    <section class="hero">
      <div class="kicker"><span class="kicker-dot"></span> QuantMark v1.0 · Exact Full-Vocab KL Quantization Benchmark</div>
      <div class="hero-grid">
        <div>
          <h1>Quantization fidelity, <span class="ember">token-for-token</span> measured.</h1>
          <p class="lede">
            Exact FP64 full-vocabulary KL divergence against unmodified native-precision teachers (BF16 or native FP8
            where released as FP8) across 10 domains (6 core + 4 held-out canary), 32K long-context, and deterministic
            procedural splits. Click any quant to inspect all 10 domains, compare side-by-side, or download its QuantMark PNG card.
          </p>
        </div>
        <div class="aperture">
          <div class="chamfer">
            <div class="kpi-grid" id="kpi-grid">
              <div class="kpi"><div class="kpi-label">Top Quant</div><div class="kpi-val">...</div><div class="kpi-sub">Loading data</div></div>
              <div class="kpi"><div class="kpi-label">Best &lt;=24 GiB</div><div class="kpi-val">...</div><div class="kpi-sub">Loading data</div></div>
              <div class="kpi"><div class="kpi-label">Quants Ranked</div><div class="kpi-val">...</div><div class="kpi-sub">Across open models</div></div>
              <div class="kpi"><div class="kpi-label">Evaluation Scale</div><div class="kpi-val">...</div><div class="kpi-sub">10 domains · 32K + Proc</div></div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <section id="leaderboard">
      <!-- 1. Model Selector -->
      <div class="model-section" aria-label="Model Selector">
        <div class="model-bar" id="model-picker"></div>
        <div class="teacher-strip" id="teacher-explainer"></div>
      </div>

      <!-- 2. Hardware Size Presets + Search & Filter Controls -->
      <div class="controls-shell" aria-label="Hardware size and filter controls">
        <div class="hw-row" id="hw-preset-bar">
          <span class="hw-label" title="Filters quants whose weight size fits comfortably with KV-cache headroom on your hardware">Fits my machine:</span>
        </div>

        <div class="toolbar" aria-label="Filters">
          <input class="search-input" id="search-input" type="search" placeholder="Search quants, providers, repos..." autocomplete="off" aria-label="Search quants">
          <select class="filter-select" id="format-select" aria-label="Filter by format">
            <option value="ALL">All formats</option>
          </select>
          <select class="filter-select" id="provider-select" aria-label="Filter by provider">
            <option value="ALL">All providers</option>
          </select>
          <div class="seg-group" id="tier-group" role="group" aria-label="Trust tier">
            <button class="seg-btn active" type="button" data-tier="ALL">All</button>
            <button class="seg-btn" type="button" data-tier="verified">Verified</button>
            <button class="seg-btn" type="button" data-tier="community">Community</button>
          </div>
          <div class="seg-group" id="view-group" role="group" aria-label="View mode">
            <button class="seg-btn active" type="button" data-view="table">Table</button>
            <button class="seg-btn" type="button" data-view="pareto">BPW vs Quality</button>
          </div>

          <div class="mobile-sort-row">
            <label class="mobile-sort-label" for="mobile-sort">Sort by</label>
            <select class="mobile-sort-select" id="mobile-sort" aria-label="Sort quants">
              <option value="kl">Overall Fidelity / KL</option>
              <option value="size">Disk Size (GiB)</option>
              <option value="name">Quant Name</option>
              <option value="format">Format</option>
              <option value="tier">Trust Status</option>
            </select>
            <button class="mobile-sort-dir" id="mobile-sort-dir" type="button" title="Toggle sort direction">ASC ▲</button>
          </div>
        </div>
      </div>

      <!-- 3. Optional Pareto Scatter Toggle -->
      <section class="pareto-card" id="pareto-panel" aria-label="BPW vs Quality scatter chart">
        <div class="pareto-head">
          <div>
            <span class="pareto-title" id="pareto-title">Size / BPW vs Quality (Pareto Frontier)</span>
            <span class="teacher-hint" style="margin-left:8px;">Click any dot to inspect all 10 domains</span>
          </div>
          <div class="pareto-controls">
            <div class="seg-group" role="group" aria-label="X axis metric">
              <button class="seg-btn active" type="button" data-xmetric="bpw">Eff. BPW</button>
              <button class="seg-btn" type="button" data-xmetric="gib">Disk GiB</button>
            </div>
            <div class="seg-group" role="group" aria-label="Y axis metric">
              <button class="seg-btn active" type="button" data-ymetric="fidelity">Fidelity %</button>
              <button class="seg-btn" type="button" data-ymetric="kl">Macro KL</button>
            </div>
          </div>
        </div>
        <div class="pareto-wrap">
          <svg id="pareto-svg" viewBox="0 0 960 360" preserveAspectRatio="xMidYMid meet"></svg>
        </div>
        <div class="pareto-legend" id="pareto-legend"></div>
      </section>

      <!-- 4. Desktop Table + Mobile Score Cards -->
      <section class="table-shell" aria-label="Quantization leaderboard">
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th class="sortable" data-sort="name" tabindex="0" role="button" aria-sort="none">Quant / Provider<span class="arrow"></span></th>
                <th class="sortable" data-sort="format" tabindex="0" role="button" aria-sort="none">Format<span class="arrow"></span></th>
                <th class="sortable right" data-sort="size" tabindex="0" role="button" aria-sort="none">Size (GiB) / Eff. BPW<span class="arrow"></span></th>
                <th class="sortable right sort-active" data-sort="kl" tabindex="0" role="button" aria-sort="ascending">Fidelity / KL<span class="arrow"></span></th>
                <th>10 Domains</th>
                <th class="sortable center" data-sort="tier" tabindex="0" role="button" aria-sort="none">Status<span class="arrow"></span></th>
                <th class="center">Card</th>
              </tr>
            </thead>
            <tbody id="table-body"></tbody>
          </table>
        </div>
        <div class="mobile-cards" id="mobile-cards" aria-label="Leaderboard mobile view"></div>
        <div class="table-foot" id="table-foot"></div>
      </section>
    </section>

    <!-- 5. Methodology & Submit Section (matches BusinessMark) -->
    <section class="info-section" id="submit">
      <div class="info-grid">
        <div class="panel">
          <h2>Scoring &amp; Methodology</h2>
          <p>
            Every quantization is evaluated token-for-token in FP64 against the unmodified native-precision base-model
            teacher (BF16, or native FP8/FP4 checkpoint with BF16 compute where released as FP8/FP4) across a frozen multi-domain corpus. No LLM judge, no WikiText-only blind spots.
          </p>
          <ul>
            <li><strong>Macro KL &amp; Fidelity %:</strong> Unweighted mean exact full-vocabulary KL divergence across all 10 domains (6 core + 4 held-out canary). Fidelity % = <code>100 * exp(-KL)</code>. Exact 10-domain runs are ranked separately from partial or Top-K API lower-bound runs.</li>
            <li><strong>Evaluation Slices:</strong> Per-tokenizer packed <code>full_release</code> (~1.15M scored tokens incl. 32K long-context) and <code>fast_core</code> (~145K-148K total scored tokens / ~72K public-only tokens, an exact 10-domain prefix of <code>full_standard</code>), plus deterministic Layer-2 procedural verification.</li>
            <li><strong>Fits My Machine:</strong> Filter by measured on-disk weight footprint (GiB) with KV-cache headroom for 16 GiB to 512 GiB GPUs and unified memory nodes. Decoder-only scopes (e.g., models with external Engram tables) are explicitly badged with both scopes.</li>
            <li><strong>Benchmax Verification:</strong> Paired public vs. offline private canary checks catch calibration overfitting via bootstrap 95% confidence intervals.</li>
            <li><strong>Clean-Base Policy:</strong> Main tables evaluate unmodified base-model quantizations pinned to exact HuggingFace commit SHAs.</li>
          </ul>
        </div>

        <div class="panel">
          <h2>How to submit to <code>kindlingai/quantmark</code></h2>
          <p>
            Score any locally served quantization against a precomputed public teacher pack (no 400B teacher download required),
            or package an exact local <code>scores/summary.json</code> with <code>--from-summary</code>, and open a PR.
          </p>
          <div class="code-box"><button class="copy-btn" type="button" data-copy="git clone https://github.com/kindlingai/quantmark.git
cd quantmark && pip install -e .
quantmark eval --model Qwen/Qwen4-35B-A3B --quant unsloth/Qwen4-35B-A3B-GGUF --quant-format gguf --format openai-api --api-base http://127.0.0.1:8080/v1 --api-model Qwen4-35B-A3B-UD-Q4_K_XL --file UD-Q4_K_XL --disk-size-gib 33.75 --effective-bpw 5.14 --teacher-pack ./public_teacher_packs/qwen4-35b-a3b --out submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json
quantmark validate --check-hf submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json">Copy</button><span class="cm"># 1. Install QuantMark CLI</span>
git clone https://github.com/kindlingai/quantmark.git
cd quantmark &amp;&amp; pip install -e .

<span class="cm"># 2. Score an OpenAI-compatible server against the public teacher pack</span>
<span class="cm">#    (or pass --from-summary public_receipts/&lt;arm&gt;/scores/summary.json --slice fast_core)</span>
quantmark eval --model <span class="kw">Qwen/Qwen4-35B-A3B</span> \\
  --quant <span class="kw">unsloth/Qwen4-35B-A3B-GGUF</span> --quant-format gguf --format openai-api \\
  --api-base http://127.0.0.1:8080/v1 --api-model Qwen4-35B-A3B-UD-Q4_K_XL \\
  --file UD-Q4_K_XL --disk-size-gib 33.75 --effective-bpw 5.14 \\
  --teacher-pack ./public_teacher_packs/qwen4-35b-a3b \\
  --out submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json

<span class="cm"># 3. Validate provenance &amp; open a PR to kindlingai/quantmark</span>
quantmark validate --check-hf submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json</div>
          <p style="margin-bottom:0">
            Automated CI verifies schema, HuggingFace repo/commit provenance, and corpus SHA256 for the
            <strong>Community</strong> badge; independent reproduction promotes entries to <strong>Verified</strong>.
          </p>
        </div>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <div class="wrap footer-row">
      <span>{footer_credit}</span>
      <div class="footer-links">
        <a href="https://github.com/kindlingai/quantmark" target="_blank" rel="noopener">kindlingai/quantmark</a>
        <a href="https://github.com/kindlingai/businessmark" target="_blank" rel="noopener">kindlingai/businessmark</a>
        <a href="https://github.com/kindlingai/realmark" target="_blank" rel="noopener">kindlingai/realmark</a>
        <a href="https://huggingface.co/kindlingai" target="_blank" rel="noopener">Hugging Face</a>
        <a href="./data/leaderboard.json" target="_blank" rel="noopener">Raw JSON</a>
      </div>
    </div>
  </footer>

  <!-- Backdrop -->
  <div class="backdrop" id="backdrop"></div>

  <!-- Slide-Over Detail Drawer -->
  <aside class="drawer" id="detail-drawer" aria-hidden="true" inert>
    <div class="drawer-head">
      <div style="min-width:0">
        <h2 class="drawer-title" id="d-title"></h2>
        <div class="drawer-sub" id="d-sub"></div>
      </div>
      <button class="close-btn" type="button" id="drawer-close" aria-label="Close details">&times;</button>
    </div>
    <div class="drawer-kpis" id="d-kpis"></div>
    <div class="drawer-tabs" role="tablist">
      <button class="dtab active" type="button" data-dtab="domains">All 10 Domains</button>
      <button class="dtab" type="button" data-dtab="compare">Compare Side-by-Side</button>
      <button class="dtab" type="button" data-dtab="card">PNG Card</button>
      <button class="dtab" type="button" data-dtab="appendix">Technical Appendix</button>
    </div>
    <div class="drawer-body" id="d-body"></div>
  </aside>

  <!-- Community Submit Modal -->
  <div class="modal" id="submit-modal" role="dialog" aria-modal="true" aria-labelledby="submit-modal-title" aria-hidden="true" inert>
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
      <h2 id="submit-modal-title" style="margin:0;font-size:18px;color:var(--white-hot);">Run QuantMark Locally &amp; Submit a PR</h2>
      <button class="close-btn" type="button" id="submit-modal-close" aria-label="Close">&times;</button>
    </div>
    <p style="margin:8px 0 0;color:var(--muted);font-size:13.5px;">
      Score any quant locally against the precomputed public teacher pack (no 400B teacher download required) and submit a pull request to <code>kindlingai/quantmark</code>. Submissions pass automated CI for the <strong>Community</strong> badge and are promoted to <strong>Verified</strong> once independently reproduced against our held-out private canary split.
    </p>
    <div class="step-list">
      <div class="step-card">
        <div class="step-title">1. Install the QuantMark CLI</div>
        <div class="code-box">git clone https://github.com/kindlingai/quantmark.git &amp;&amp; cd quantmark &amp;&amp; pip install -e .<button class="copy-btn" type="button" data-copy="git clone https://github.com/kindlingai/quantmark.git && cd quantmark && pip install -e .">Copy</button></div>
      </div>
      <div class="step-card">
        <div class="step-title">2. Score a served quant against the public teacher pack (or pass --from-summary)</div>
        <div class="code-box">quantmark eval --model Qwen/Qwen4-35B-A3B --quant unsloth/Qwen4-35B-A3B-GGUF --quant-format gguf --format openai-api --api-base http://127.0.0.1:8080/v1 --api-model Qwen4-35B-A3B-UD-Q4_K_XL --file UD-Q4_K_XL --disk-size-gib 33.75 --effective-bpw 5.14 --teacher-pack ./public_teacher_packs/qwen4-35b-a3b --out submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json<button class="copy-btn" type="button" data-copy="quantmark eval --model Qwen/Qwen4-35B-A3B --quant unsloth/Qwen4-35B-A3B-GGUF --quant-format gguf --format openai-api --api-base http://127.0.0.1:8080/v1 --api-model Qwen4-35B-A3B-UD-Q4_K_XL --file UD-Q4_K_XL --disk-size-gib 33.75 --effective-bpw 5.14 --teacher-pack ./public_teacher_packs/qwen4-35b-a3b --out submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json">Copy</button></div>
      </div>
      <div class="step-card">
        <div class="step-title">3. Validate &amp; open a Pull Request</div>
        <div class="code-box">quantmark validate --check-hf submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json<button class="copy-btn" type="button" data-copy="quantmark validate --check-hf submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json">Copy</button></div>
        <div style="margin-top:6px;font-size:12px;color:var(--muted);">
          CI verifies the schema, HuggingFace repo/commit provenance, corpus SHA256, and metric bounds automatically. See <code>CONTRIBUTING.md</code> for full format notes (GGUF, EXL3, NVFP4, FP8, AWQ, EXLR8).
        </div>
      </div>
    </div>
  </div>

  <script>
    const HW_PRESETS = [
      {{ id: "any",      label: "Any Size",             maxGib: null, tip: "Show all quantization sizes" }},
      {{ id: "1x16",     label: "1× 16 GiB",            maxGib: 14,   tip: "RTX 4080 / 5080 (16 GiB VRAM -> <=14 GiB weights w/ KV headroom)" }},
      {{ id: "1x24",     label: "1× 24 GiB",            maxGib: 21,   tip: "RTX 3090 / 4090 (24 GiB VRAM -> <=21 GiB weights w/ KV headroom)" }},
      {{ id: "1x32",     label: "1× 32 GiB",            maxGib: 28,   tip: "RTX 5090 (32 GiB VRAM -> <=28 GiB weights w/ KV headroom)" }},
      {{ id: "1x96",     label: "1× PRO 6000 (96 GiB)", maxGib: 86,   tip: "1× RTX PRO 6000 (96 GiB VRAM -> <=86 GiB weights w/ KV headroom)" }},
      {{ id: "1x128",    label: "1× Spark (128 GiB)",   maxGib: 112,  tip: "1× DGX Spark / 128 GiB unified (<=112 GiB weights w/ KV headroom)" }},
      {{ id: "2x96",     label: "2× PRO 6000 (192 GiB)",maxGib: 172,  tip: "2× RTX PRO 6000 (192 GiB VRAM -> <=172 GiB weights w/ KV headroom)" }},
      {{ id: "2x128",    label: "2× Sparks (256 GiB)",  maxGib: 228,  tip: "2× DGX Sparks (256 GiB unified -> <=228 GiB weights w/ KV headroom)" }},
      {{ id: "4x128",    label: "4× Sparks (512 GiB)",  maxGib: 460,  tip: "4× DGX Sparks (512 GiB unified -> <=460 GiB weights w/ KV headroom)" }},
    ];

    const DOMAIN_ORDER = [
      "agentic", "code", "multilingual", "prose", "realmark_sessions", "reasoning",
      "canary_legal", "canary_literary", "canary_scientific", "canary_syslogs"
    ];
    const DOMAIN_LABELS = {{
      agentic: "Agentic",
      code: "Code",
      multilingual: "Multilingual",
      prose: "Prose",
      realmark_sessions: "RealMark Sess.",
      reasoning: "Reasoning",
      canary_legal: "Legal",
      canary_literary: "Literary",
      canary_scientific: "Scientific",
      canary_syslogs: "Syslogs"
    }};

    const PROVIDER_PALETTE = [
      "#FF6B1A", "#6EE7A0", "#FFC24A", "#60A5FA", "#F472B6",
      "#34D399", "#C084FC", "#FB923C", "#38BDF8", "#FACC15"
    ];

    const DEFAULT_TOP_N = 15;

    let RAW = null;
    let lastFocusedEl = null;
    const state = {{
      model: null,
      hwPreset: "any",
      customMaxGib: null,
      search: "",
      format: "ALL",
      provider: "ALL",
      tier: "ALL",
      view: "table",
      xMetric: "bpw",
      yMetric: "fidelity",
      sortKey: "kl",
      sortDir: "asc",
      showAll: false,
      activeSlug: null,
      drawerTab: "domains",
      compareSlug: null,
    }};

    function esc(s) {{
      return String(s ?? "").replace(/[&<>"']/g, c => ({{
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }}[c]));
    }}

    function primarySlice(arm) {{
      return arm.full || arm.fast || null;
    }}

    function rankGroup(arm) {{
      if ((arm.scoring_mode || "exact_full_vocab") !== "exact_full_vocab") return 3;
      if (arm.is_full_10_domain === false) return 2;
      if (arm.has_full) return 0;
      return 1;
    }}

    function fmtNum(v, d = 5) {{
      return (v === null || v === undefined || Number.isNaN(Number(v))) ? "-" : Number(v).toFixed(d);
    }}

    function fmtFid(v) {{
      return (v === null || v === undefined || Number.isNaN(Number(v))) ? "-" : `${{Number(v).toFixed(2)}}%`;
    }}

    function fmtTokensCompact(n) {{
      if (n === null || n === undefined || !Number.isFinite(Number(n)) || Number(n) <= 0) return "-";
      const v = Number(n);
      if (v >= 1000000) return `${{(v / 1000000).toFixed(2)}}M`;
      if (v >= 1000) return `${{(v / 1000).toFixed(1)}}K`;
      return String(Math.round(v));
    }}

    function fmtScoreClass(kl) {{
      if (kl === null || kl === undefined) return "";
      if (kl <= 0.04) return "score-hi";
      if (kl <= 0.10) return "score-mid";
      return "score-lo";
    }}

    function fmtBadgeClass(fmtLabel) {{
      const u = String(fmtLabel || "").toUpperCase();
      if (u === "EXLR8") return "fmt-badge fmt-exlr8";
      if (u === "FP8" || u === "NVFP4") return "fmt-badge fmt-fp8";
      return "fmt-badge";
    }}

    function bmClass(st) {{
      const s = String(st || "N/A").toUpperCase();
      if (s === "OK") return "bm-ok";
      if (s === "WATCH") return "bm-watch";
      if (s === "ALARM" || s === "FLAG" || s === "FAIL" || s === "ALERT") return "bm-flag";
      return "bm-na";
    }}

    function domColor(kl) {{
      if (kl <= 0.04) return "var(--good)";
      if (kl <= 0.08) return "var(--amber)";
      if (kl <= 0.14) return "var(--ember)";
      return "var(--bad)";
    }}

    function providerColor(prov) {{
      let h = 0;
      const s = String(prov || "");
      for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
      return PROVIDER_PALETTE[h % PROVIDER_PALETTE.length];
    }}

    function footprintScopeBadgeHtml(arm) {{
      const scopes = arm.footprint_scopes || {{}};
      const dec = scopes.decoder_only;
      const fullEng = scopes.full_with_engram;
      if (arm.footprint_scope !== "decoder_only" && !fullEng) return "";
      const parts = [];
      if (dec) {{
        parts.push(`Decoder-only: ${{dec.disk_size_gib != null ? Number(dec.disk_size_gib).toFixed(1) + " GiB" : "-"}} / ${{dec.effective_bpw != null ? Number(dec.effective_bpw).toFixed(2) + " bpw" : "-"}}`);
      }} else if (arm.disk_size_gib != null) {{
        parts.push(`Decoder-only: ${{Number(arm.disk_size_gib).toFixed(1)}} GiB`);
      }}
      if (fullEng) {{
        parts.push(`Full w/ Engram: ${{fullEng.disk_size_gib != null ? Number(fullEng.disk_size_gib).toFixed(1) + " GiB" : "-"}} / ${{fullEng.effective_bpw != null ? Number(fullEng.effective_bpw).toFixed(2) + " bpw" : "-"}}`);
      }}
      return `<div class="scope-badge" title="${{esc(parts.join(" | "))}}">Decoder-only</div>`;
    }}

    function scoringModeBadgeHtml(arm) {{
      const bits = [];
      if ((arm.scoring_mode || "exact_full_vocab") !== "exact_full_vocab") {{
        bits.push(`<span class="mode-badge" title="Top-K API lower bound (${{esc(arm.kl_mode || "topk")}}); ranked separately from exact full-vocab runs">Top-K LB</span>`);
      }} else if (arm.is_full_10_domain === false) {{
        bits.push(`<span class="mode-badge" title="Partial domain coverage (${{arm.domains_count || 0}}/10 domains); ranked separately from full 10-domain runs">Partial ${{arm.domains_count || 0}}/10</span>`);
      }}
      if (arm.is_pinned === false) {{
        bits.push(`<span class="mode-badge" title="No immutable 40-char HuggingFace commit SHA recorded">Unpinned</span>`);
      }}
      return bits.join(" ");
    }}

    function effectiveMaxGib() {{
      if (state.customMaxGib !== null && state.customMaxGib > 0) return state.customMaxGib;
      const p = HW_PRESETS.find(x => x.id === state.hwPreset);
      return p ? p.maxGib : null;
    }}

    function modelArms() {{
      if (!RAW) return [];
      return (RAW.arms || []).filter(a => a.family_key === state.model);
    }}

    function filteredArms() {{
      const q = state.search.trim().toLowerCase();
      const maxGib = effectiveMaxGib();
      let rows = modelArms().filter(a => {{
        if (state.format !== "ALL" && a.format_label !== state.format) return false;
        if (state.provider !== "ALL" && a.provider !== state.provider) return false;
        if (state.tier !== "ALL" && a.trust_tier !== state.tier) return false;
        if (maxGib !== null) {{
          if (a.disk_size_gib === null || a.disk_size_gib === undefined) return false;
          if (Number(a.disk_size_gib) > maxGib) return false;
        }}
        if (q) {{
          const hay = `${{a.display_label}} ${{a.arm}} ${{a.provider}} ${{a.format_label}} ${{a.hf_repo || ""}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      const dir = state.sortDir === "asc" ? 1 : -1;
      rows.sort((a, b) => {{
        const sa = primarySlice(a), sb = primarySlice(b);
        if (state.sortKey === "name") return dir * String(a.display_label).localeCompare(String(b.display_label));
        if (state.sortKey === "format") return dir * String(a.format_label).localeCompare(String(b.format_label));
        if (state.sortKey === "tier") return dir * String(a.trust_tier).localeCompare(String(b.trust_tier));
        if (state.sortKey === "size") {{
          const va = a.disk_size_gib ?? 999999, vb = b.disk_size_gib ?? 999999;
          return dir * (va - vb);
        }}
        const ga = rankGroup(a), gb = rankGroup(b);
        if (ga !== gb) return ga - gb;
        const ka = sa ? Number(sa.macro_all_kl) : 999, kb = sb ? Number(sb.macro_all_kl) : 999;
        return dir * (ka - kb);
      }});
      return rows;
    }}

    function renderHeroKpis() {{
      const grid = document.getElementById("kpi-grid");
      if (!RAW || !grid) return;
      const allArms = RAW.arms || [];
      const activeModels = (RAW.models || []).filter(m => m.arms_count > 0);
      const curModel = (RAW.models || []).find(m => m.key === state.model) || null;
      const allProvs = new Set(allArms.map(a => a.provider));
      const mArms = modelArms().filter(a => primarySlice(a) !== null);
      const primaryPool = mArms.filter(a => a.is_primary_ranked !== false && rankGroup(a) <= 1);
      const isFallbackTopk = !primaryPool.length && mArms.length > 0 && mArms.every(a => (a.scoring_mode || "exact_full_vocab") !== "exact_full_vocab");
      const rankPool = primaryPool.length ? primaryPool : mArms;
      const sorted = [...rankPool].sort((a, b) => {{
        const g = rankGroup(a) - rankGroup(b);
        if (g !== 0) return g;
        return Number(primarySlice(a).macro_all_kl) - Number(primarySlice(b).macro_all_kl);
      }});
      const top = sorted[0] || null;
      const topS = top ? primarySlice(top) : null;
      const topIsTopk = Boolean(top && (top.scoring_mode || "exact_full_vocab") !== "exact_full_vocab");
      const topLabel = topIsTopk ? "Top Quant (Top-K LB Fallback)" : "Top Quant";

      const withSize = sorted.filter(a => a.disk_size_gib != null && Number.isFinite(Number(a.disk_size_gib)));
      const compact = withSize.filter(a => Number(a.disk_size_gib) <= 24.0);
      const smallestByDisk = withSize.length
        ? [...withSize].sort((a, b) => (Number(a.disk_size_gib) - Number(b.disk_size_gib)) || (Number(primarySlice(a).macro_all_kl) - Number(primarySlice(b).macro_all_kl)))[0]
        : null;
      const bestCompact = compact.length ? compact[0] : (smallestByDisk || top);
      const bestCompactS = bestCompact ? primarySlice(bestCompact) : null;
      const compactIsTopk = Boolean(bestCompact && (bestCompact.scoring_mode || "exact_full_vocab") !== "exact_full_vocab");
      const compactBaseLabel = compact.length ? "Best <=24 GiB" : "Smallest Ranked";
      const compactLabel = compactIsTopk ? `${{compactBaseLabel}} (Top-K LB)` : compactBaseLabel;

      const fullTok = curModel ? curModel.full_scored_tokens : null;
      const fastTok = curModel ? curModel.fast_scored_tokens : null;
      let scaleVal = '-';
      let scaleSub = '10 domains · 32K + Proc';
      if (fullTok != null && fullTok > 0) {{
        scaleVal = `${{fmtTokensCompact(fullTok)}} <span class="accent">tok</span>`;
        scaleSub = fastTok ? `10 dom · fast ${{Number(fastTok).toLocaleString()}} tok` : "10 domains · 32K + Proc";
      }} else if (fastTok != null && fastTok > 0) {{
        scaleVal = `${{fmtTokensCompact(fastTok)}} <span class="accent">tok</span>`;
        scaleSub = isFallbackTopk ? "fast_core · Top-K lower bound" : "fast_core · 10-dom prefix";
      }}

      grid.innerHTML = `
        <div class="kpi">
          <div class="kpi-label">${{topLabel}}</div>
          <div class="kpi-val">${{topS ? fmtFid(topS.fidelity_pct) : "-"}}</div>
          <div class="kpi-sub" title="${{esc(top ? top.display_label : "")}}">${{top ? esc(top.display_label) + (topIsTopk ? " · Top-K LB" : "") : "Queued"}}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">${{compactLabel}}</div>
          <div class="kpi-val">${{bestCompactS ? fmtFid(bestCompactS.fidelity_pct) : "-"}}</div>
          <div class="kpi-sub" title="${{esc(bestCompact ? bestCompact.display_label : "")}}">${{bestCompact ? esc(bestCompact.display_label) + (bestCompact.disk_size_gib != null ? " · " + Number(bestCompact.disk_size_gib).toFixed(1) + " GiB" : "") + (compactIsTopk ? " · Top-K LB" : "") : "Queued"}}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Quants Ranked</div>
          <div class="kpi-val">${{allArms.length}} <span class="accent">arms</span></div>
          <div class="kpi-sub">${{activeModels.length}} models · ${{allProvs.size}} providers</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Evaluation Scale</div>
          <div class="kpi-val">${{scaleVal}}</div>
          <div class="kpi-sub">${{scaleSub}}</div>
        </div>
      `;
    }}

    function renderModelPicker() {{
      const el = document.getElementById("model-picker");
      const models = RAW.models || [];
      el.innerHTML = models.map(m => `
        <button class="model-pill ${{m.key === state.model ? "active" : ""}} ${{m.arms_count === 0 ? "queued" : ""}}" type="button" data-model="${{esc(m.key)}}">
          <span>${{esc(m.display_name)}}</span>
          <span class="model-count">${{m.arms_count > 0 ? m.arms_count : "Queued"}}</span>
        </button>
      `).join("");
      el.querySelectorAll(".model-pill").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.model = btn.dataset.model;
          state.format = "ALL";
          state.provider = "ALL";
          state.showAll = false;
          renderAll();
        }});
      }});

      const cur = models.find(m => m.key === state.model);
      const tEl = document.getElementById("teacher-explainer");
      if (!cur) {{
        tEl.innerHTML = "";
        return;
      }}
      const tokBits = [];
      if (cur.full_scored_tokens) tokBits.push(`full_release: ${{Number(cur.full_scored_tokens).toLocaleString()}} tok incl. 32K`);
      if (cur.fast_scored_tokens) tokBits.push(`fast_core prefix: ${{Number(cur.fast_scored_tokens).toLocaleString()}} tok`);
      const tokSummary = tokBits.length ? tokBits.join(" · ") : "10 domains (6 core + 4 held-out canary) · fast_core prefix of full_standard";
      const covChip = cur.coverage_note
        ? `<span class="mode-badge" title="${{esc(cur.coverage_note)}}">Coverage: ${{cur.fast_core_rows && cur.fast_core_expected_rows ? `${{cur.fast_core_rows}}/${{cur.fast_core_expected_rows}} fast_core rows` : "partial pack"}}</span>`
        : "";
      tEl.innerHTML = `
        <div class="teacher-meta">
          <strong>${{esc(cur.display_name)}}</strong>
          <span class="teacher-chip">Teacher: ${{esc(cur.teacher_repo)}} (${{esc(cur.teacher_precision)}})</span>
          ${{covChip}}
          <span class="teacher-hint">${{esc(tokSummary)}}</span>
        </div>
        <span class="teacher-hint">${{cur.coverage_note ? esc(cur.coverage_note) : "Click any quant for 10-domain breakdown, compare &amp; PNG card"}}</span>
      `;
    }}

    function renderHwPresets() {{
      const bar = document.getElementById("hw-preset-bar");
      const activeCustom = state.customMaxGib !== null && state.customMaxGib > 0;
      bar.innerHTML = `
        <span class="hw-label" title="Filters quants whose weight footprint (GiB) fits comfortably with KV-cache headroom on your hardware">Fits my machine:</span>
        ${{HW_PRESETS.map(p => `
          <button class="chip ${{(!activeCustom && state.hwPreset === p.id) ? "active" : ""}}"
                  type="button" data-hw="${{p.id}}" title="${{esc(p.tip)}}">${{esc(p.label)}}</button>
        `).join("")}}
        <label class="custom-gb" title="Exact maximum quant weight size on disk (GiB)">
          Max GiB:
          <input id="custom-gb-input" type="number" min="1" step="1" placeholder="e.g. 48"
                 value="${{activeCustom ? state.customMaxGib : ""}}">
        </label>
      `;
      bar.querySelectorAll("[data-hw]").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.hwPreset = btn.dataset.hw;
          state.customMaxGib = null;
          renderHwPresets();
          renderTable();
          renderPareto();
        }});
      }});
      const inp = document.getElementById("custom-gb-input");
      inp.addEventListener("input", () => {{
        const v = Number(inp.value);
        state.customMaxGib = (inp.value.trim() && Number.isFinite(v) && v > 0) ? v : null;
        if (state.customMaxGib !== null) state.hwPreset = "any";
        bar.querySelectorAll("[data-hw]").forEach(b => b.classList.toggle("active", state.customMaxGib === null && b.dataset.hw === state.hwPreset));
        renderTable();
        renderPareto();
      }});
    }}

    function renderFilterDropdowns() {{
      const arms = modelArms();
      const fmts = Array.from(new Set(arms.map(a => a.format_label))).sort();
      const provs = Array.from(new Set(arms.map(a => a.provider))).sort();

      const fSel = document.getElementById("format-select");
      fSel.innerHTML = `<option value="ALL">All formats (${{fmts.length}})</option>` +
        fmts.map(f => `<option value="${{esc(f)}}" ${{state.format === f ? "selected" : ""}}>${{esc(f)}}</option>`).join("");

      const pSel = document.getElementById("provider-select");
      pSel.innerHTML = `<option value="ALL">All providers (${{provs.length}})</option>` +
        provs.map(p => `<option value="${{esc(p)}}" ${{state.provider === p ? "selected" : ""}}>${{esc(p)}}</option>`).join("");
    }}

    function domainMiniVisual(slice) {{
      if (!slice || !slice.by_domain) return '<span class="size-sub">-</span>';
      const vals = DOMAIN_ORDER
        .filter(d => slice.by_domain[d])
        .map(d => ({{ key: d, ...slice.by_domain[d] }}));
      if (!vals.length) return '<span class="size-sub">-</span>';
      const fids = vals.map(v => v.fidelity_pct).filter(v => v !== null && v !== undefined);
      const minF = Math.min(...fids);
      const maxF = Math.max(...fids);
      const bars = vals.map(v => {{
        const fid = Number(v.fidelity_pct || 0);
        const h = Math.max(3, Math.min(18, Math.round(((fid - 70) / 30) * 18)));
        const tip = `${{v.label}}: ${{fmtFid(v.fidelity_pct)}} (KL ${{fmtNum(v.mean_kl, 4)}})`;
        return `<span class="dom-bar" style="height:${{h}}px;background:${{domColor(v.mean_kl)}}" title="${{esc(tip)}}"></span>`;
      }}).join("");
      return `
        <div class="dom-strip-wrap">
          <div class="dom-strip">${{bars}}</div>
          <span class="dom-range">${{minF.toFixed(1)}}%-${{maxF.toFixed(1)}}%</span>
        </div>
      `;
    }}

    function domainRangeText(slice) {{
      if (!slice || !slice.by_domain) return "-";
      const fids = DOMAIN_ORDER
        .filter(d => slice.by_domain[d] && slice.by_domain[d].fidelity_pct != null)
        .map(d => Number(slice.by_domain[d].fidelity_pct));
      if (!fids.length) return "-";
      return `${{Math.min(...fids).toFixed(1)}}-${{Math.max(...fids).toFixed(1)}}%`;
    }}

    function updateSortIndicators() {{
      document.querySelectorAll("thead th.sortable").forEach(th => {{
        const active = th.dataset.sort === state.sortKey;
        th.classList.toggle("sort-active", active);
        th.setAttribute("aria-sort", active ? (state.sortDir === "asc" ? "ascending" : "descending") : "none");
        const ar = th.querySelector(".arrow");
        if (ar) ar.textContent = active ? (state.sortDir === "asc" ? "▲" : "▼") : "";
      }});
      const ms = document.getElementById("mobile-sort");
      if (ms) ms.value = state.sortKey;
      const md = document.getElementById("mobile-sort-dir");
      if (md) md.textContent = state.sortDir === "asc" ? "ASC ▲" : "DESC ▼";
    }}

    function renderTable() {{
      updateSortIndicators();
      const body = document.getElementById("table-body");
      const mCards = document.getElementById("mobile-cards");
      const foot = document.getElementById("table-foot");
      const rows = filteredArms();
      const allModelCount = modelArms().length;

      if (!rows.length) {{
        const msg = allModelCount === 0
          ? "Evaluations for this model are queued in the 24/7 run pipeline and will appear automatically as they complete."
          : "No quants match your current size or filter criteria. Try raising the hardware size preset or clearing filters.";
        body.innerHTML = `<tr><td colspan="7"><div class="empty-state"><h3>No matching quants</h3><div>${{esc(msg)}}</div></div></td></tr>`;
        mCards.innerHTML = `<div class="empty-state"><h3>No matching quants</h3><div>${{esc(msg)}}</div></div>`;
        foot.innerHTML = `<span>0 shown (${{allModelCount}} total for this model)</span>`;
        return;
      }}

      const visible = state.showAll ? rows : rows.slice(0, DEFAULT_TOP_N);
      body.innerHTML = visible.map((a, idx) => {{
        const s = primarySlice(a);
        const sizeStr = a.disk_size_gib !== null && a.disk_size_gib !== undefined ? `${{Number(a.disk_size_gib).toFixed(1)}} GiB` : "-";
        const bpwStr = a.bpw_for_plot !== null && a.bpw_for_plot !== undefined
          ? `${{Number(a.bpw_for_plot).toFixed(2)}} ${{a.bpw_kind === "routed" ? "routed" : "eff."}} bpw`
          : "";
        const fidStr = s ? fmtFid(s.fidelity_pct) : "-";
        const klStr = s ? `${{fmtNum(s.macro_all_kl, 5)}} KL` : "-";
        const scCls = s ? fmtScoreClass(s.macro_all_kl) : "";
        const tierCls = a.trust_tier === "verified" ? "tier-verified" : "tier-community";
        const tierTxt = a.trust_tier === "verified" ? "Verified" : "Community";
        const topCls = idx === 0 ? "top-1" : (idx === 1 ? "top-2" : (idx === 2 ? "top-3" : ""));
        const cardBtn = a.card_path
          ? `<button class="card-btn" type="button" data-card-slug="${{esc(a.slug)}}">Card</button>`
          : `<span class="size-sub">-</span>`;
        return `
          <tr class="${{topCls}}" data-slug="${{esc(a.slug)}}" tabindex="0" role="button" aria-label="Inspect ${{esc(a.display_label || a.arm)}}">
            <td>
              <div class="q-cell">
                <span class="rank-num">${{idx + 1}}</span>
                <div>
                  <div class="q-name">${{esc(a.display_label || a.arm)}}${{scoringModeBadgeHtml(a)}}</div>
                  <div class="q-prov">${{esc(a.provider)}}</div>
                </div>
              </div>
            </td>
            <td><span class="${{fmtBadgeClass(a.format_label)}}">${{esc(a.format_label)}}</span></td>
            <td class="right">
              <div class="size-main">${{esc(sizeStr)}}</div>
              <div class="size-sub">${{esc(bpwStr)}}</div>
              ${{footprintScopeBadgeHtml(a)}}
            </td>
            <td class="right">
              <div class="score-main ${{scCls}}">${{esc(fidStr)}}</div>
              <div class="score-sub">${{esc(klStr)}}</div>
            </td>
            <td>${{domainMiniVisual(s)}}</td>
            <td class="center"><span class="badge-tier ${{tierCls}}">${{tierTxt}}</span></td>
            <td class="center">${{cardBtn}}</td>
          </tr>
        `;
      }}).join("");

      mCards.innerHTML = visible.map((a, idx) => {{
        const s = primarySlice(a);
        const sizeStr = a.disk_size_gib !== null && a.disk_size_gib !== undefined ? `${{Number(a.disk_size_gib).toFixed(1)}} GiB` : "-";
        const bpwStr = a.bpw_for_plot !== null && a.bpw_for_plot !== undefined
          ? `${{Number(a.bpw_for_plot).toFixed(2)}} bpw`
          : "-";
        const fidStr = s ? fmtFid(s.fidelity_pct) : "-";
        const klStr = s ? `${{fmtNum(s.macro_all_kl, 5)}} KL` : "-";
        const scCls = s ? fmtScoreClass(s.macro_all_kl) : "";
        const tierCls = a.trust_tier === "verified" ? "tier-verified" : "tier-community";
        const tierTxt = a.trust_tier === "verified" ? "Verified" : "Community";
        const topCls = idx === 0 ? "top-1" : (idx === 1 ? "top-2" : (idx === 2 ? "top-3" : ""));
        return `
          <article class="m-card ${{topCls}}" data-slug="${{esc(a.slug)}}" tabindex="0" role="button" aria-label="Inspect ${{esc(a.display_label || a.arm)}}">
            <div class="m-card-head">
              <div class="m-card-id">
                <span class="m-rank">${{idx + 1}}</span>
                <div class="m-title-wrap">
                  <div class="m-title">${{esc(a.display_label || a.arm)}}${{scoringModeBadgeHtml(a)}}</div>
                  <div class="m-meta">
                    <span>${{esc(a.provider)}}</span>
                    <span class="${{fmtBadgeClass(a.format_label)}}">${{esc(a.format_label)}}</span>
                    <span class="badge-tier ${{tierCls}}">${{tierTxt}}</span>
                    ${{footprintScopeBadgeHtml(a)}}
                  </div>
                </div>
              </div>
              <div class="m-score-box">
                <div class="m-score-num ${{scCls}}">${{esc(fidStr)}}</div>
                <div class="m-score-sub">${{esc(klStr)}}</div>
              </div>
            </div>
            <div class="m-stats">
              <div class="m-stat">
                <div class="m-stat-label">Disk Size</div>
                <div class="m-stat-val">${{esc(sizeStr)}}</div>
              </div>
              <div class="m-stat">
                <div class="m-stat-label">Eff. BPW</div>
                <div class="m-stat-val">${{esc(bpwStr)}}</div>
              </div>
              <div class="m-stat">
                <div class="m-stat-label">10-Dom Span</div>
                <div class="m-stat-val">${{esc(domainRangeText(s))}}</div>
              </div>
            </div>
            <div class="m-card-foot">
              ${{domainMiniVisual(s)}}
              ${{a.card_path ? `<button class="card-btn" type="button" data-card-slug="${{esc(a.slug)}}">PNG Card</button>` : ""}}
            </div>
          </article>
        `;
      }}).join("");

      const bindActivate = (el, slug) => {{
        el.addEventListener("click", () => openDrawer(slug, "domains"));
        el.addEventListener("keydown", (e) => {{
          if (e.target !== el) return;
          if (e.key === "Enter" || e.key === " ") {{
            e.preventDefault();
            openDrawer(slug, "domains");
          }}
        }});
      }};
      body.querySelectorAll("tr[data-slug]").forEach(tr => bindActivate(tr, tr.dataset.slug));
      mCards.querySelectorAll("article[data-slug]").forEach(card => bindActivate(card, card.dataset.slug));
      document.querySelectorAll("[data-card-slug]").forEach(btn => {{
        btn.addEventListener("click", (e) => {{
          e.stopPropagation();
          openDrawer(btn.dataset.cardSlug, "card");
        }});
      }});

      const maxGib = effectiveMaxGib();
      const fitNote = maxGib !== null ? ` · filtered to <=${{maxGib}} GiB` : "";
      const moreBtn = rows.length > DEFAULT_TOP_N
        ? `<button class="btn" type="button" id="see-all-btn">${{state.showAll ? `Show top ${{DEFAULT_TOP_N}}` : `Show all ${{rows.length}} quants`}}</button>`
        : "";
      foot.innerHTML = `
        <span>Showing ${{visible.length}} of ${{rows.length}} matching quant(s)${{esc(fitNote)}} · Click any row for 10-domain breakdown &amp; PNG card.</span>
        <div>${{moreBtn}}</div>
      `;
      const seeAll = document.getElementById("see-all-btn");
      if (seeAll) {{
        seeAll.addEventListener("click", () => {{
          state.showAll = !state.showAll;
          renderTable();
        }});
      }}
    }}

    function renderPareto() {{
      const panel = document.getElementById("pareto-panel");
      panel.classList.toggle("open", state.view === "pareto");
      if (state.view !== "pareto") return;

      const svg = document.getElementById("pareto-svg");
      const leg = document.getElementById("pareto-legend");
      const rows = filteredArms().filter(a => {{
        const s = primarySlice(a);
        const x = state.xMetric === "gib" ? a.disk_size_gib : a.bpw_for_plot;
        return s && x !== null && x !== undefined;
      }});
      if (!rows.length) {{
        svg.innerHTML = `<text x="480" y="180" text-anchor="middle" fill="var(--muted)" font-size="14">No plottable quants for the current filter.</text>`;
        leg.innerHTML = "";
        return;
      }}

      const W = 960, H = 360, padL = 72, padR = 28, padT = 22, padB = 48;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const pts = rows.map(a => {{
        const s = primarySlice(a);
        const x = Number(state.xMetric === "gib" ? a.disk_size_gib : a.bpw_for_plot);
        const y = Number(state.yMetric === "kl" ? s.macro_all_kl : s.fidelity_pct);
        return {{ arm: a, x, y, kl: Number(s.macro_all_kl), fid: Number(s.fidelity_pct) }};
      }});

      let minX = Math.min(...pts.map(p => p.x)), maxX = Math.max(...pts.map(p => p.x));
      let minY = Math.min(...pts.map(p => p.y)), maxY = Math.max(...pts.map(p => p.y));
      if (Math.abs(maxX - minX) < 1e-6) {{ minX -= 1; maxX += 1; }}
      if (Math.abs(maxY - minY) < 1e-6) {{ minY -= 0.5; maxY += 0.5; }}
      const dx = (maxX - minX) * 0.08, dy = (maxY - minY) * 0.12;
      minX = Math.max(0, minX - dx); maxX += dx;
      minY = Math.max(0, minY - dy);
      maxY = state.yMetric === "fidelity" ? Math.min(100, maxY + dy) : maxY + dy;

      const sx = x => padL + ((x - minX) / (maxX - minX)) * plotW;
      const sy = y => state.yMetric === "kl"
        ? padT + ((y - minY) / (maxY - minY)) * plotH
        : padT + plotH - ((y - minY) / (maxY - minY)) * plotH;

      let grid = "";
      for (let i = 0; i <= 4; i++) {{
        const t = i / 4;
        const gy = padT + t * plotH;
        const yv = state.yMetric === "kl" ? (minY + t * (maxY - minY)) : (maxY - t * (maxY - minY));
        grid += `<line x1="${{padL}}" y1="${{gy}}" x2="${{W - padR}}" y2="${{gy}}" stroke="rgba(242,237,228,0.10)" stroke-dasharray="3,3"/>`;
        grid += `<text x="${{padL - 8}}" y="${{gy + 4}}" text-anchor="end" fill="#A39A8C" font-size="12" font-family="var(--font-mono)">${{state.yMetric === "kl" ? yv.toFixed(3) : yv.toFixed(1) + "%"}}</text>`;

        const gx = padL + t * plotW;
        const xv = minX + t * (maxX - minX);
        grid += `<line x1="${{gx}}" y1="${{padT}}" x2="${{gx}}" y2="${{H - padB}}" stroke="rgba(242,237,228,0.10)" stroke-dasharray="3,3"/>`;
        grid += `<text x="${{gx}}" y="${{H - padB + 20}}" text-anchor="middle" fill="#A39A8C" font-size="12" font-family="var(--font-mono)">${{state.xMetric === "gib" ? xv.toFixed(0) + " GiB" : xv.toFixed(2)}}</text>`;
      }}

      // Primary frontier hull strictly across primary exact 10-domain runs (C10: never promote Top-K LB-only runs to primary frontier)
      const primPts = pts.filter(p => p.arm.is_primary_ranked !== false && (p.arm.scoring_mode || "exact_full_vocab") === "exact_full_vocab");
      const sortedPts = [...primPts].sort((a, b) => a.x - b.x || a.kl - b.kl);
      const hull = [];
      let bestKl = Infinity;
      for (const p of sortedPts) {{
        if (p.kl < bestKl - 1e-12) {{
          hull.push(p);
          bestKl = p.kl;
        }}
      }}
      const hullSet = new Set(hull.map(p => p.arm.slug));
      const hullPath = hull.length > 1
        ? `<polyline fill="none" stroke="#FF6B1A" stroke-width="2.2" stroke-opacity="0.78" pointer-events="none" points="${{hull.map(p => `${{sx(p.x).toFixed(1)}},${{sy(p.y).toFixed(1)}}`).join(" ")}}"/>`
        : "";
      const topkOnlyBanner = (!primPts.length && pts.length > 0)
        ? `<text x="${{W - padR - 4}}" y="${{padT + 14}}" text-anchor="end" fill="#F59E0B" font-size="11.5" font-weight="600" pointer-events="none">Top-K LB fallback only (no exact full-vocab frontier)</text>`
        : "";

      // Deterministic 2D circle-center collision relaxation (C16) so every .p-dot center is physically unobstructed at 1440/768/390/360
      const placedPts = pts.map((p, idx) => {{
        const tx = sx(p.x), ty = sy(p.y);
        const isFrontier = hullSet.has(p.arm.slug);
        return {{ ...p, idx, tx, ty, px: tx, py: ty, r: isFrontier ? 6.5 : 5.0, isFrontier }};
      }}).sort((a, b) => String(a.arm.slug).localeCompare(String(b.arm.slug)));
      const minCenterDist = 17.0;
      const xLo = padL + 9, xHi = W - padR - 9, yLo = padT + 9, yHi = H - padB - 9;
      for (let iter = 0; iter < 140; iter++) {{
        let moved = false;
        for (let i = 0; i < placedPts.length; i++) {{
          for (let j = i + 1; j < placedPts.length; j++) {{
            const a = placedPts[i], b = placedPts[j];
            let dxp = b.px - a.px, dyp = b.py - a.py;
            let dist = Math.hypot(dxp, dyp);
            if (dist < minCenterDist) {{
              if (dist < 1e-4) {{
                const ang = ((i * 2.399963 + j * 1.17) % (Math.PI * 2));
                dxp = Math.cos(ang);
                dyp = Math.sin(ang);
                dist = 1.0;
              }} else {{
                dxp /= dist;
                dyp /= dist;
              }}
              const push = (minCenterDist - dist) * 0.52 + 0.15;
              a.px = Math.max(xLo, Math.min(xHi, a.px - dxp * push));
              a.py = Math.max(yLo, Math.min(yHi, a.py - dyp * push));
              b.px = Math.max(xLo, Math.min(xHi, b.px + dxp * push));
              b.py = Math.max(yLo, Math.min(yHi, b.py + dyp * push));
              moved = true;
            }}
          }}
        }}
        if (!moved) break;
      }}

      const shortLbl = (a) => {{
        const s = String(a.display_label || a.arm)
          .replace(/^(Qwen4|Qwen3\\.8-27B|DeepSeek-V4\\.1-Flash|GLM-5\\.3-Flash|Gemma-4-\\d+B(?:-A4B)?)\\s+/i, "");
        return s.length > 22 ? s.slice(0, 14) + ".." + s.slice(-6) : s;
      }};

      // 2D bounding-box collision avoider strictly clamped inside [padL + 4, W - padR - 4] x [padT + 14, H - padB - 6]
      const placedBoxes = [];
      const dotBoxes = placedPts.map(p => ({{
        x0: p.px - 9, y0: p.py - 9, x1: p.px + 9, y1: p.py + 9, slug: p.arm.slug
      }}));
      const boxesOverlap = (a, b) => !(a.x1 <= b.x0 || a.x0 >= b.x1 || a.y1 <= b.y0 || a.y0 >= b.y1);

      // Prioritize frontier labels first so the most informative points get clean slots
      const labelOrder = [...placedPts].sort((a, b) => {{
        const fa = a.isFrontier ? 0 : 1;
        const fb = b.isFrontier ? 0 : 1;
        return fa - fb || a.kl - b.kl;
      }});
      const labelHtmlParts = [];
      for (const p of labelOrder) {{
        const isFrontier = p.isFrontier;
        if (!isFrontier && placedPts.length > 10) continue;
        const cx = p.px, cy = p.py;
        const txt = shortLbl(p.arm);
        const estW = Math.max(36, txt.length * 7.2 + 8);
        const estH = 15;
        const candidates = [
          {{ lx: cx + 10, ly: cy + 4, anchor: "start" }},
          {{ lx: cx - 10, ly: cy + 4, anchor: "end" }},
          {{ lx: cx + 10, ly: cy - 10, anchor: "start" }},
          {{ lx: cx - 10, ly: cy - 10, anchor: "end" }},
          {{ lx: cx + 10, ly: cy + 18, anchor: "start" }},
          {{ lx: cx - 10, ly: cy + 18, anchor: "end" }},
          {{ lx: cx,      ly: cy - 13, anchor: "middle" }},
          {{ lx: cx,      ly: cy + 21, anchor: "middle" }},
        ];
        let chosen = null;
        for (const c of candidates) {{
          let x0, x1;
          if (c.anchor === "start") {{ x0 = c.lx; x1 = c.lx + estW; }}
          else if (c.anchor === "end") {{ x0 = c.lx - estW; x1 = c.lx; }}
          else {{ x0 = c.lx - estW / 2; x1 = c.lx + estW / 2; }}
          const y0 = c.ly - estH + 3, y1 = c.ly + 3;
          if (x0 < padL + 4 || x1 > W - padR - 4 || y0 < padT + 2 || y1 > H - padB - 4) continue;
          const box = {{ x0: x0 - 2, y0: y0 - 2, x1: x1 + 2, y1: y1 + 2 }};
          if (placedBoxes.some(pb => boxesOverlap(box, pb))) continue;
          if (dotBoxes.some(db => db.slug !== p.arm.slug && boxesOverlap(box, db))) continue;
          chosen = {{ ...c, box }};
          break;
        }}
        if (chosen) {{
          placedBoxes.push(chosen.box);
          labelHtmlParts.push(
            `<text x="${{chosen.lx.toFixed(1)}}" y="${{chosen.ly.toFixed(1)}}" text-anchor="${{chosen.anchor}}" fill="${{isFrontier ? "#FFF6E3" : "#A39A8C"}}" font-size="12" font-weight="${{isFrontier ? "600" : "400"}}" font-family="var(--font-display)" pointer-events="none">${{esc(txt)}}</text>`
          );
        }}
      }}

      // Render subtle tethers for displaced dots + non-frontier dots first, frontier dots last; ONLY <circle class="p-dot"> is interactive!
      const tethers = placedPts.filter(p => Math.hypot(p.px - p.tx, p.py - p.ty) > 3.0).map(p =>
        `<line x1="${{p.tx.toFixed(1)}}" y1="${{p.ty.toFixed(1)}}" x2="${{p.px.toFixed(1)}}" y2="${{p.py.toFixed(1)}}" stroke="rgba(242,237,228,0.28)" stroke-width="1" stroke-dasharray="2,2" pointer-events="none"/>`
      ).join("");
      const dotOrder = [...placedPts].sort((a, b) => (a.isFrontier ? 1 : 0) - (b.isFrontier ? 1 : 0));
      const dots = dotOrder.map(p => {{
        const cx = p.px, cy = p.py;
        const col = providerColor(p.arm.provider);
        const isFrontier = p.isFrontier;
        const tip = `${{p.arm.display_label}} (${{p.arm.provider}}) · ${{fmtFid(p.fid)}} · KL ${{fmtNum(p.kl, 5)}} · ${{p.arm.disk_size_gib != null ? Number(p.arm.disk_size_gib).toFixed(1) : "-"}} GiB / ${{p.arm.bpw_for_plot != null ? Number(p.arm.bpw_for_plot).toFixed(2) : "-"}} bpw`;
        return `<circle class="p-dot" data-slug="${{esc(p.arm.slug)}}" cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{p.r}}" fill="${{col}}" fill-opacity="${{isFrontier ? "0.98" : "0.82"}}" stroke="${{isFrontier ? "#FFF6E3" : "#181410"}}" stroke-width="${{isFrontier ? 1.8 : 1.5}}" tabindex="0" role="button" aria-label="${{esc(tip)}}"><title>${{esc(tip)}}</title></circle>`;
      }}).join("");

      const xLbl = state.xMetric === "gib" ? "Disk Size (GiB) - smaller is better" : "Effective BPW - lower is smaller";
      const yLbl = state.yMetric === "kl" ? "Macro KL (lower is better)" : "Fidelity % (higher is better)";
      svg.innerHTML = `
        <g class="layer-grid" pointer-events="none">${{grid}}</g>
        <g class="layer-hull" pointer-events="none">${{hullPath}}${{topkOnlyBanner}}${{tethers}}</g>
        <g class="layer-labels" pointer-events="none">${{labelHtmlParts.join("")}}</g>
        <g class="layer-dots">${{dots}}</g>
        <text x="${{padL + plotW / 2}}" y="${{H - 8}}" text-anchor="middle" fill="#A39A8C" font-size="12" pointer-events="none">${{xLbl}}</text>
        <text x="16" y="${{padT + plotH / 2}}" text-anchor="middle" fill="#A39A8C" font-size="12" pointer-events="none" transform="rotate(-90 16 ${{padT + plotH / 2}})">${{yLbl}}</text>
      `;
      svg.querySelectorAll(".p-dot").forEach(dot => {{
        dot.addEventListener("click", () => openDrawer(dot.dataset.slug, "domains"));
        dot.addEventListener("keydown", (e) => {{
          if (e.key === "Enter" || e.key === " ") {{
            e.preventDefault();
            openDrawer(dot.dataset.slug, "domains");
          }}
        }});
      }});

      const provs = Array.from(new Set(rows.map(a => a.provider))).sort();
      leg.innerHTML = provs.map(p => `
        <span class="leg-item"><span class="leg-dot" style="background:${{providerColor(p)}}"></span>${{esc(p)}}</span>
      `).join("");
    }}

    function openDrawer(slug, tab = null) {{
      const arm = (RAW.arms || []).find(a => a.slug === slug);
      if (!arm) return;
      lastFocusedEl = document.activeElement;
      state.activeSlug = slug;
      if (tab) state.drawerTab = tab;
      const peers = modelArms().filter(a => a.slug !== slug);
      if (!peers.some(p => p.slug === state.compareSlug)) {{
        state.compareSlug = peers.length ? peers[0].slug : null;
      }}
      window.history.replaceState(null, "", `#quant=${{encodeURIComponent(slug)}}`);
      renderDrawer();
      const drawer = document.getElementById("detail-drawer");
      document.getElementById("backdrop").classList.add("open");
      drawer.classList.add("open");
      drawer.removeAttribute("inert");
      drawer.setAttribute("aria-hidden", "false");
      document.getElementById("drawer-close").focus();
    }}

    function openSubmitModal() {{
      lastFocusedEl = document.activeElement;
      const modal = document.getElementById("submit-modal");
      document.getElementById("backdrop").classList.add("open");
      modal.classList.add("open");
      modal.removeAttribute("inert");
      modal.setAttribute("aria-hidden", "false");
      document.getElementById("submit-modal-close").focus();
    }}

    function closeOverlays() {{
      document.getElementById("backdrop").classList.remove("open");
      const drawer = document.getElementById("detail-drawer");
      drawer.classList.remove("open");
      drawer.setAttribute("aria-hidden", "true");
      drawer.setAttribute("inert", "");
      const modal = document.getElementById("submit-modal");
      modal.classList.remove("open");
      modal.setAttribute("aria-hidden", "true");
      modal.setAttribute("inert", "");
      state.activeSlug = null;
      if (window.location.hash && window.location.hash.startsWith("#quant=")) {{
        window.history.replaceState(null, "", window.location.pathname + window.location.search);
      }}
      if (lastFocusedEl && typeof lastFocusedEl.focus === "function") {{
        try {{ lastFocusedEl.focus(); }} catch (_) {{}}
      }}
      lastFocusedEl = null;
    }}

    function renderDrawer() {{
      const arm = (RAW.arms || []).find(a => a.slug === state.activeSlug);
      if (!arm) return;
      const s = primarySlice(arm);
      document.getElementById("d-title").textContent = arm.display_label || arm.arm;
      const tierCls = arm.trust_tier === "verified" ? "tier-verified" : "tier-community";
      const tierTxt = arm.trust_tier === "verified" ? "Verified" : "Community";
      document.getElementById("d-sub").innerHTML = `
        <span>${{esc(arm.family_display)}}</span>
        <span>·</span>
        <span>${{esc(arm.provider)}}</span>
        <span class="${{fmtBadgeClass(arm.format_label)}}">${{esc(arm.format_label)}}</span>
        <span class="badge-tier ${{tierCls}}">${{tierTxt}}</span>
        ${{scoringModeBadgeHtml(arm)}}
        ${{footprintScopeBadgeHtml(arm)}}
      `;

      const top1Val = (arm.top1_pct && (arm.top1_pct.full_release ?? arm.top1_pct.full_standard ?? arm.top1_pct.fast_core)) ?? null;
      const sizeSub = arm.bpw_for_plot != null ? ` / ${{Number(arm.bpw_for_plot).toFixed(2)}} bpw` : "";
      document.getElementById("d-kpis").innerHTML = `
        <div class="kpi-box">
          <div class="kpi-lbl">Fidelity</div>
          <div class="kpi-val">${{s ? fmtFid(s.fidelity_pct) : "-"}}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-lbl">Macro KL</div>
          <div class="kpi-val">${{s ? fmtNum(s.macro_all_kl, 5) : "-"}}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-lbl">Size (GiB) / BPW</div>
          <div class="kpi-val">${{arm.disk_size_gib != null ? Number(arm.disk_size_gib).toFixed(1) + " GiB" + sizeSub : "-"}}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-lbl">Top-1 Match</div>
          <div class="kpi-val">${{top1Val != null ? Number(top1Val).toFixed(2) + "%" : "-"}}</div>
        </div>
      `;

      document.querySelectorAll(".dtab").forEach(b => b.classList.toggle("active", b.dataset.dtab === state.drawerTab));
      const body = document.getElementById("d-body");

      if (state.drawerTab === "domains") {{
        renderDrawerDomains(body, arm, s);
      }} else if (state.drawerTab === "compare") {{
        renderDrawerCompare(body, arm, s);
      }} else if (state.drawerTab === "card") {{
        renderDrawerCard(body, arm);
      }} else {{
        renderDrawerAppendix(body, arm, s);
      }}
    }}

    function renderDrawerDomains(body, arm, s) {{
      if (!s || !s.by_domain) {{
        body.innerHTML = `<div class="empty-state">No per-domain breakdown available.</div>`;
        return;
      }}
      const core = DOMAIN_ORDER.slice(0, 6).filter(d => s.by_domain[d]);
      const canary = DOMAIN_ORDER.slice(6).filter(d => s.by_domain[d]);

      const renderGroup = (keys) => keys.map(d => {{
        const info = s.by_domain[d];
        const fid = Number(info.fidelity_pct ?? 0);
        const w = Math.max(4, Math.min(100, ((fid - 65) / 35) * 100));
        return `
          <div class="dom-row">
            <div>${{esc(info.label || DOMAIN_LABELS[d] || d)}}</div>
            <div class="dom-bar-track"><div class="dom-bar-fill" style="width:${{w.toFixed(1)}}%;background:${{domColor(info.mean_kl)}}"></div></div>
            <div class="dom-fid">${{fmtFid(info.fidelity_pct)}}</div>
            <div class="dom-kl">${{fmtNum(info.mean_kl, 5)}}</div>
          </div>
        `;
      }}).join("");

      body.innerHTML = `
        <div class="sub-h">Core Domains (${{core.length}}) · Macro KL ${{fmtNum(s.macro_core_kl, 5)}}</div>
        <div>${{renderGroup(core)}}</div>
        ${{canary.length ? `
          <div class="sub-h">Held-Out Canary Domains (${{canary.length}}) · Macro KL ${{fmtNum(s.macro_canary_kl, 5)}}</div>
          <div>${{renderGroup(canary)}}</div>
        ` : ""}}
        <p style="margin-top:14px;font-size:12px;color:var(--muted);">
          Fidelity % = 100 &times; exp(-KL). Higher Fidelity % and lower KL mean the quantized output distribution matches the full-precision teacher more closely on that domain.
        </p>
      `;
    }}

    function renderDrawerCard(body, arm) {{
      if (!arm.card_path) {{
        body.innerHTML = `<div class="empty-state">No @2x PNG card generated for this entry.</div>`;
        return;
      }}
      const fname = `${{arm.slug}}.png`;
      body.innerHTML = `
        <div class="card-preview-bar">
          <span style="font-size:13px;color:var(--muted);">Shareable @2x Retina QuantMark Result Card</span>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <a class="btn" href="${{esc(arm.card_path)}}" target="_blank" rel="noopener">Open PNG</a>
            <a class="btn btn-primary" href="${{esc(arm.card_path)}}" download="${{esc(fname)}}">Download PNG</a>
          </div>
        </div>
        <div class="card-preview-frame">
          <img src="${{esc(arm.card_path)}}" alt="QuantMark Result Card for ${{esc(arm.display_label || arm.arm)}}">
        </div>
      `;
    }}

    function fmtSignedPct(v) {{
      const n = Number(v);
      return `${{n >= 0 ? "+" : ""}}${{n.toFixed(2)}}%`;
    }}

    function invertRelPctCi(ciRaw) {{
      if (!Array.isArray(ciRaw) || ciRaw.length !== 2) return null;
      const lo = Number(ciRaw[0]), hi = Number(ciRaw[1]);
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
      const dLo = 1 + lo / 100, dHi = 1 + hi / 100;
      if (dLo <= 0 || dHi <= 0) return null;
      const invLo = (100 / dHi) - 100;
      const invHi = (100 / dLo) - 100;
      return [invLo, invHi];
    }}

    function receiptMatchesEndpoints(d, candArm, baseArm) {{
      if (!d || !candArm || !baseArm) return false;
      const cm = candArm.scoring_mode || "exact_full_vocab";
      const bm = baseArm.scoring_mode || "exact_full_vocab";
      if (cm !== bm) return false;
      const slKey = d.slice === "fast" ? "fast" : "full";
      const cShaLive = candArm[`${{slKey}}_scorecard_sha256`] || "";
      const bShaLive = baseArm[`${{slKey}}_scorecard_sha256`] || "";
      if (d.candidate_score_sha256 && (!cShaLive || d.candidate_score_sha256 !== cShaLive)) return false;
      if (d.baseline_score_sha256 && (!bShaLive || d.baseline_score_sha256 !== bShaLive)) return false;
      const cs = candArm[slKey];
      const bs = baseArm[slKey];
      if (!cs || !bs) return false;
      if (d.cand_macro_kl != null) {{
        const cLive = Number(cs.macro_all_kl);
        if (Math.abs(Number(d.cand_macro_kl) - cLive) > Math.max(1e-5, 1e-4 * Math.max(cLive, 1))) return false;
      }}
      if (d.base_macro_kl != null) {{
        const bLive = Number(bs.macro_all_kl);
        if (Math.abs(Number(d.base_macro_kl) - bLive) > Math.max(1e-5, 1e-4 * Math.max(bLive, 1))) return false;
      }}
      return true;
    }}

    function renderDrawerCompare(body, arm, s) {{
      const peers = modelArms().filter(a => a.slug !== arm.slug);
      if (!peers.length || !s) {{
        body.innerHTML = `<div class="empty-state">Add at least two quants for ${{esc(arm.family_display)}} to compare side by side.</div>`;
        return;
      }}
      const peer = peers.find(p => p.slug === state.compareSlug) || peers[0];
      state.compareSlug = peer.slug;
      const ps = primarySlice(peer);

      const armMode = arm.scoring_mode || "exact_full_vocab";
      const peerMode = peer.scoring_mode || "exact_full_vocab";
      const incomparable = armMode !== peerMode;

      const klDeltaPct = (!incomparable && ps && Number(ps.macro_all_kl) > 0)
        ? ((Number(s.macro_all_kl) - Number(ps.macro_all_kl)) / Number(ps.macro_all_kl)) * 100
        : null;
      const sizeDelta = (arm.disk_size_gib != null && peer.disk_size_gib != null)
        ? (Number(arm.disk_size_gib) - Number(peer.disk_size_gib))
        : null;

      const forwardDiff = !incomparable ? (RAW.paired_diffs || []).find(d =>
        d.candidate_slug === arm.slug && d.baseline_slug === peer.slug && receiptMatchesEndpoints(d, arm, peer)
      ) : null;
      const reverseDiff = (!incomparable && !forwardDiff) ? (RAW.paired_diffs || []).find(d =>
        d.candidate_slug === peer.slug && d.baseline_slug === arm.slug && receiptMatchesEndpoints(d, peer, arm)
      ) : null;

      let wins = 0, total = 0;
      const domRowsHtml = DOMAIN_ORDER.filter(d => s.by_domain && s.by_domain[d] && ps && ps.by_domain && ps.by_domain[d]).map(d => {{
        const aD = s.by_domain[d], bD = ps.by_domain[d];
        const baseVal = Number(bD.mean_kl);
        const candVal = Number(aD.mean_kl);
        total += 1;
        if (incomparable) {{
          return `
            <tr>
              <td>${{esc(aD.label || DOMAIN_LABELS[d] || d)}}</td>
              <td>${{fmtNum(aD.mean_kl, 5)}}</td>
              <td>${{fmtNum(bD.mean_kl, 5)}}</td>
              <td class="delta-neu">Incomparable</td>
            </tr>
          `;
        }}
        const hasDelta = baseVal > 0;
        const pct = hasDelta ? ((candVal - baseVal) / baseVal) * 100 : null;
        if (candVal < baseVal) wins += 1;
        const cls = pct === null ? "delta-neu" : (pct < -0.5 ? "delta-good" : (pct > 0.5 ? "delta-bad" : "delta-neu"));
        const deltaTxt = pct === null ? "N/A" : fmtSignedPct(pct);
        return `
          <tr>
            <td>${{esc(aD.label || DOMAIN_LABELS[d] || d)}}</td>
            <td>${{fmtNum(aD.mean_kl, 5)}}</td>
            <td>${{fmtNum(bD.mean_kl, 5)}}</td>
            <td class="${{cls}}">${{deltaTxt}}</td>
          </tr>
        `;
      }}).join("");

      let ciBanner = "";
      if (incomparable) {{
        ciBanner = `
          <div class="kv-item" style="margin-bottom:12px;border-color:rgba(245,158,11,0.45);" data-compare-incomparable="true">
            <div class="kv-k" style="color:var(--warn);">Incomparable Scoring Cohorts</div>
            <div class="kv-v">${{esc(arm.display_label)}} (${{esc(armMode)}}) vs ${{esc(peer.display_label)}} (${{esc(peerMode)}}). A Top-K lower bound cannot establish lower KL than exact full-vocabulary scoring; direct win claims are suppressed.</div>
          </div>
        `;
      }} else if (forwardDiff) {{
        const ciArr = forwardDiff.ci95_rel_pct;
        const ciTxt = Array.isArray(ciArr) && ciArr.length === 2
          ? `95% CI [${{fmtSignedPct(ciArr[0])}}, ${{fmtSignedPct(ciArr[1])}}]`
          : "95% CI N/A";
        const bootTxt = forwardDiff.bootstrap_resamples ? ` · boot ${{Number(forwardDiff.bootstrap_resamples).toLocaleString()}}` : "";
        ciBanner = `
          <div class="kv-item" style="margin-bottom:12px;" data-compare-orientation="forward" data-compare-verdict="${{esc(forwardDiff.verdict)}}">
            <div class="kv-k">Verified Paired Bootstrap Receipt (${{esc(forwardDiff.verdict)}})</div>
            <div class="kv-v">${{ciTxt}}${{bootTxt}} · Benchmax DiD: <span class="${{bmClass(forwardDiff.benchmax_status)}}">${{esc(forwardDiff.benchmax_status)}}</span> · ${{forwardDiff.rows}} paired rows</div>
          </div>
        `;
      }} else if (reverseDiff) {{
        const invCi = invertRelPctCi(reverseDiff.ci95_rel_pct_raw || reverseDiff.ci95_rel_pct);
        let revVerdict = "INCONCLUSIVE (INVERTED)";
        if (invCi && invCi[0] > 0) {{
          revVerdict = "REJECT";
        }} else if (invCi && invCi[1] < 0) {{
          revVerdict = "NO DIRECT RECEIPT (INVERTED)";
        }}
        const ciTxt = invCi
          ? `95% CI [${{fmtSignedPct(invCi[0])}}, ${{fmtSignedPct(invCi[1])}}]`
          : "95% CI N/A";
        const bootTxt = reverseDiff.bootstrap_resamples ? ` · boot ${{Number(reverseDiff.bootstrap_resamples).toLocaleString()}}` : "";
        ciBanner = `
          <div class="kv-item" style="margin-bottom:12px;" data-compare-orientation="inverted" data-compare-verdict="${{esc(revVerdict)}}">
            <div class="kv-k">Paired Bootstrap Receipt - Inverted (${{esc(revVerdict)}})</div>
            <div class="kv-v">${{ciTxt}}${{bootTxt}} · Inverted from ${{esc(reverseDiff.candidate_arm)}} vs ${{esc(reverseDiff.baseline_arm)}} · ${{reverseDiff.rows}} paired rows</div>
          </div>
        `;
      }}

      const cmpFootnote = incomparable
        ? `Direct KL delta and win claims are suppressed because ${{esc(arm.display_label)}} (${{esc(armMode)}}) and ${{esc(peer.display_label)}} (${{esc(peerMode)}}) use incomparable scoring modes.`
        : `Negative KL Delta means ${{esc(arm.display_label)}} is closer to the teacher than ${{esc(peer.display_label)}}.`;

      body.innerHTML = `
        <div class="cmp-picker">
          <label for="cmp-select" style="font-size:12.5px;color:var(--muted);">Compare against:</label>
          <select class="filter-select" id="cmp-select">
            ${{peers.map(p => `<option value="${{esc(p.slug)}}" ${{p.slug === peer.slug ? "selected" : ""}}>${{esc(p.display_label || p.arm)}} (${{esc(p.provider)}} · ${{p.disk_size_gib != null ? Number(p.disk_size_gib).toFixed(1) + " GiB" : "-"}})</option>`).join("")}}
          </select>
        </div>
        ${{ciBanner}}
        <div class="cmp-summary">
          <div class="kpi-box">
            <div class="kpi-lbl">Macro KL Delta</div>
            <div class="kpi-val ${{!incomparable && klDeltaPct !== null && klDeltaPct < 0 ? "delta-good" : (!incomparable && klDeltaPct !== null && klDeltaPct > 0 ? "delta-bad" : "")}}">
              ${{incomparable ? "Incomparable" : (klDeltaPct !== null ? fmtSignedPct(klDeltaPct) : "N/A")}}
            </div>
          </div>
          <div class="kpi-box">
            <div class="kpi-lbl">Domains Better</div>
            <div class="kpi-val">${{incomparable ? "Incomparable" : `${{wins}} / ${{total}}`}}</div>
          </div>
          <div class="kpi-box">
            <div class="kpi-lbl">Size Delta</div>
            <div class="kpi-val">${{sizeDelta !== null ? (sizeDelta >= 0 ? "+" : "") + sizeDelta.toFixed(1) + " GiB" : "-"}}</div>
          </div>
        </div>
        <div style="overflow-x:auto;">
          <table class="cmp-table">
            <thead>
              <tr>
                <th>Domain</th>
                <th>${{esc(arm.display_label)}}</th>
                <th>${{esc(peer.display_label)}}</th>
                <th>KL Delta</th>
              </tr>
            </thead>
            <tbody>${{domRowsHtml}}</tbody>
          </table>
        </div>
        <p style="margin-top:10px;font-size:12px;color:var(--muted);">${{cmpFootnote}}</p>
      `;

      document.getElementById("cmp-select").addEventListener("change", (e) => {{
        state.compareSlug = e.target.value;
        renderDrawer();
      }});
    }}

    function renderDrawerAppendix(body, arm, s) {{
      const pos = (s && s.by_pos_bucket) || {{}};
      const posHtml = ["0_512", "512_2048", "2048_8192", "8192_plus"].filter(k => pos[k]).map(k => `
        <div class="kv-item">
          <div class="kv-k">Position ${{k.replace("_", "-").replace("plus", "+")}}</div>
          <div class="kv-v">KL ${{fmtNum(pos[k].mean_kl, 5)}} (${{Number(pos[k].scored_tokens || 0).toLocaleString()}} tok)</div>
        </div>
      `).join("");

      const repoDisplay = arm.hf_repo ? (arm.revision ? `${{arm.hf_repo}}@${{arm.revision}}` : `${{arm.hf_repo}} (Unpinned)`) : "-";
      const cardLink = arm.card_path
        ? `<a href="${{esc(arm.card_path)}}" target="_blank" rel="noopener">Open @2x PNG Summary Card</a>`
        : "Not generated";

      const betaCtxHtml = (s && s.beta_ctx != null)
        ? `${{(Number(s.beta_ctx) * 100).toFixed(2)}}% (${{esc(s.beta_ctx_status || "UNGRADED")}})`
        : "-";
      const cvar5Html = (s && s.cvar5_kl != null)
        ? `${{fmtNum(s.cvar5_kl, 4)}}${{(s.cvar5_method && s.cvar5_method !== "global_token_tail_fp64") ? " (legacy row-tail, no raw arrays)" : ""}}`
        : "-";
      const pleBits = [];
      if (arm.ple_container) pleBits.push(arm.ple_container);
      else if (arm.ple_mode) pleBits.push(arm.ple_mode);
      if (arm.ple_precision) pleBits.push(arm.ple_precision);
      const pleHtml = pleBits.length
        ? `<div class="kv-item"><div class="kv-k">PLE Container / Precision</div><div class="kv-v">${{esc(pleBits.join(" / "))}}</div></div>`
        : "";
      const covHtml = arm.coverage_note
        ? `<div class="kv-item"><div class="kv-k">Coverage Disclosure</div><div class="kv-v" style="color:var(--warn);">${{esc(arm.coverage_note)}}</div></div>`
        : "";
      const teacherPrecDisp = (arm.teacher_source_checkpoint_dtype && arm.teacher_compute_dtype && arm.teacher_source_checkpoint_dtype.toLowerCase() !== arm.teacher_compute_dtype.toLowerCase())
        ? `${{arm.teacher_source_checkpoint_dtype.toUpperCase()}} checkpoint (${{arm.teacher_compute_dtype.toUpperCase()}} compute)`
        : (arm.teacher_dtype ? arm.teacher_dtype.toUpperCase() : "-");

      const scoringModeLabel = (arm.scoring_mode || "exact_full_vocab") === "exact_full_vocab"
        ? `exact_full_vocab (${{arm.domains_count || 0}}/10 domains)`
        : `${{arm.kl_mode || "topk"}} (lower bound · ${{arm.domains_count || 0}}/10 domains)`;

      const scopes = arm.footprint_scopes || {{}};
      let scopeHtml = "";
      if (scopes.decoder_only || scopes.full_with_engram || arm.footprint_scope === "decoder_only") {{
        const dec = scopes.decoder_only;
        const fullEng = scopes.full_with_engram;
        const bits = [];
        if (dec) bits.push(`Decoder-only: ${{dec.disk_size_gib != null ? Number(dec.disk_size_gib).toFixed(2) + " GiB" : "-"}} (${{dec.effective_bpw != null ? Number(dec.effective_bpw).toFixed(3) + " bpw" : "-"}})`);
        if (fullEng) bits.push(`Full w/ Engram: ${{fullEng.disk_size_gib != null ? Number(fullEng.disk_size_gib).toFixed(2) + " GiB" : "-"}} (${{fullEng.effective_bpw != null ? Number(fullEng.effective_bpw).toFixed(3) + " bpw" : "-"}})`);
        scopeHtml = `<div class="kv-item"><div class="kv-k">Footprint Scope (${{esc(arm.footprint_scope || "decoder_only")}})</div><div class="kv-v">${{esc(bits.join(" | ") || "Decoder-only")}}</div></div>`;
      }}

      const bpwConsHtml = arm.bpw_consistency === "mismatch"
        ? `<div class="kv-item"><div class="kv-k">BPW Consistency Warning</div><div class="kv-v" style="color:var(--warn);">Supplied ${{arm.effective_bpw}} vs computed ${{arm.bpw_computed}} (diff ${{arm.bpw_abs_diff}})</div></div>`
        : "";

      const fastMacroVal = (arm.fast && arm.fast.macro_all_kl != null) ? fmtNum(arm.fast.macro_all_kl, 5) : "-";
      const fastWeightedVal = (s && s.fast_core_kl != null) ? fmtNum(s.fast_core_kl, 5) : "-";

      body.innerHTML = `
        <div class="sub-h">Long-Context &amp; Reliability Diagnostics</div>
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-k">Long-Context (long_32k KL)</div><div class="kv-v">${{s && s.long_32k_kl != null ? fmtNum(s.long_32k_kl, 5) : "-"}}</div></div>
          <div class="kv-item"><div class="kv-k">Fast Core Slice (Weighted Token Mean)</div><div class="kv-v">${{fastWeightedVal}}</div></div>
          <div class="kv-item"><div class="kv-k">Fast Core Macro KL (10-Domain)</div><div class="kv-v">${{fastMacroVal}}</div></div>
          <div class="kv-item"><div class="kv-k">Clean Run (1-nat)</div><div class="kv-v">${{s && s.expected_clean_run != null ? Number(s.expected_clean_run).toFixed(0) + " tok" : "-"}}</div></div>
          <div class="kv-item"><div class="kv-k">Cliff@1 Rate</div><div class="kv-v">${{s && s.cliff_rate_1 != null ? (Number(s.cliff_rate_1) * 100).toFixed(3) + "%" : "-"}}</div></div>
          <div class="kv-item"><div class="kv-k">CVaR5 Tail KL</div><div class="kv-v">${{cvar5Html}}</div></div>
          <div class="kv-item"><div class="kv-k">FlipRegret</div><div class="kv-v">${{s && s.flip_regret != null ? fmtNum(s.flip_regret, 5) : "-"}}</div></div>
          <div class="kv-item"><div class="kv-k">NKL / ControlKL</div><div class="kv-v">${{s && s.nkl != null ? (Number(s.nkl) * 100).toFixed(2) + "%" : "-"}} / ${{s && s.control_kl != null ? fmtNum(s.control_kl, 5) : "-"}}</div></div>
          <div class="kv-item"><div class="kv-k">&beta;_ctx Drift</div><div class="kv-v">${{betaCtxHtml}}</div></div>
          <div class="kv-item"><div class="kv-k">Benchmax Verification</div><div class="kv-v"><span class="${{bmClass(s ? s.benchmax_status : "N/A")}}">${{esc(s ? s.benchmax_status : "N/A")}}</span>${{s && s.benchmax_ratio != null ? " (ratio " + s.benchmax_ratio + "x)" : ""}}</div></div>
        </div>

        ${{posHtml ? `<div class="sub-h">Context Position Scaling</div><div class="kv-grid">${{posHtml}}</div>` : ""}}

        <div class="sub-h">Provenance &amp; Receipt</div>
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-k">HuggingFace Repo / Commit</div><div class="kv-v">${{esc(repoDisplay)}}</div></div>
          <div class="kv-item"><div class="kv-k">File / Manifest</div><div class="kv-v">${{esc(arm.manifest || "-")}}</div></div>
          <div class="kv-item"><div class="kv-k">Effective / Routed BPW</div><div class="kv-v">${{arm.effective_bpw != null ? Number(arm.effective_bpw).toFixed(3) : "-"}} eff. / ${{arm.routed_bpw != null ? Number(arm.routed_bpw).toFixed(3) : "-"}} routed</div></div>
          <div class="kv-item"><div class="kv-k">Scoring Mode</div><div class="kv-v">${{esc(scoringModeLabel)}}</div></div>
          <div class="kv-item"><div class="kv-k">Corpus Pack SHA256</div><div class="kv-v">${{esc(arm.pack_sha256 ? arm.pack_sha256.slice(0, 16) : "-")}}</div></div>
          <div class="kv-item"><div class="kv-k">Procedural Pack SHA256</div><div class="kv-v">${{esc(arm.procedural_pack_sha256 ? arm.procedural_pack_sha256.slice(0, 16) : "-")}}</div></div>
          <div class="kv-item"><div class="kv-k">Hardware / Eval Backend</div><div class="kv-v">${{esc(arm.hardware || "-")}} · ${{esc(arm.eval_backend || "-")}}</div></div>
          <div class="kv-item"><div class="kv-k">Teacher Precision</div><div class="kv-v">${{esc(teacherPrecDisp)}}</div></div>
          <div class="kv-item"><div class="kv-k">Artifact / Manifest SHA256</div><div class="kv-v">${{esc(arm.file_sha256 ? arm.file_sha256.slice(0, 16) : "-")}}${{arm.file_sha256 && arm.file_sha256_scope ? ` <span style="color:var(--muted);font-weight:400">(${{esc(arm.file_sha256_scope)}})</span>` : ""}}</div></div>
          <div class="kv-item"><div class="kv-k">Shareable Card</div><div class="kv-v">${{cardLink}}</div></div>
          ${{pleHtml}}
          ${{covHtml}}
          ${{scopeHtml}}
          ${{bpwConsHtml}}
        </div>

        <div class="sub-h">1-Line Reproduction Command</div>
        <div class="code-box">${{esc(arm.repro_cmd)}}<button class="copy-btn" type="button" data-copy="${{esc(arm.repro_cmd)}}">Copy</button></div>
      `;
      wireCopyButtons(body);
    }}

    function wireCopyButtons(root) {{
      root.querySelectorAll("[data-copy]").forEach(btn => {{
        btn.addEventListener("click", async () => {{
          try {{
            await navigator.clipboard.writeText(btn.dataset.copy);
            const old = btn.textContent;
            btn.textContent = "Copied";
            setTimeout(() => {{ btn.textContent = old; }}, 1200);
          }} catch (_) {{}}
        }});
      }});
    }}

    function renderAll() {{
      renderHeroKpis();
      renderModelPicker();
      renderHwPresets();
      renderFilterDropdowns();
      renderTable();
      renderPareto();
    }}

    function wireStaticControls() {{
      document.getElementById("search-input").addEventListener("input", (e) => {{
        state.search = e.target.value;
        renderTable();
        renderPareto();
      }});
      document.getElementById("format-select").addEventListener("change", (e) => {{
        state.format = e.target.value;
        renderTable();
        renderPareto();
      }});
      document.getElementById("provider-select").addEventListener("change", (e) => {{
        state.provider = e.target.value;
        renderTable();
        renderPareto();
      }});
      document.querySelectorAll("#tier-group [data-tier]").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.tier = btn.dataset.tier;
          document.querySelectorAll("#tier-group [data-tier]").forEach(b => b.classList.toggle("active", b === btn));
          renderTable();
          renderPareto();
        }});
      }});
      document.querySelectorAll("#view-group [data-view]").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.view = btn.dataset.view;
          document.querySelectorAll("#view-group [data-view]").forEach(b => b.classList.toggle("active", b === btn));
          renderPareto();
        }});
      }});
      document.querySelectorAll("[data-xmetric]").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.xMetric = btn.dataset.xmetric;
          document.querySelectorAll("[data-xmetric]").forEach(b => b.classList.toggle("active", b === btn));
          renderPareto();
        }});
      }});
      document.querySelectorAll("[data-ymetric]").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.yMetric = btn.dataset.ymetric;
          document.querySelectorAll("[data-ymetric]").forEach(b => b.classList.toggle("active", b === btn));
          renderPareto();
        }});
      }});
      const toggleSort = (k) => {{
        if (state.sortKey === k) {{
          state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        }} else {{
          state.sortKey = k;
          state.sortDir = "asc";
        }}
        renderTable();
      }};
      document.querySelectorAll("thead th.sortable").forEach(th => {{
        th.addEventListener("click", () => toggleSort(th.dataset.sort));
        th.addEventListener("keydown", (e) => {{
          if (e.key === "Enter" || e.key === " ") {{
            e.preventDefault();
            toggleSort(th.dataset.sort);
          }}
        }});
      }});
      document.getElementById("mobile-sort").addEventListener("change", (e) => {{
        state.sortKey = e.target.value;
        state.sortDir = "asc";
        renderTable();
      }});
      document.getElementById("mobile-sort-dir").addEventListener("click", () => {{
        state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        renderTable();
      }});

      document.querySelectorAll(".dtab").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.drawerTab = btn.dataset.dtab;
          renderDrawer();
        }});
      }});
      document.getElementById("drawer-close").addEventListener("click", closeOverlays);
      document.getElementById("backdrop").addEventListener("click", closeOverlays);
      document.getElementById("submit-modal-btn").addEventListener("click", openSubmitModal);
      document.getElementById("submit-modal-close").addEventListener("click", closeOverlays);
      document.addEventListener("keydown", (e) => {{
        if (e.key === "Escape") {{
          closeOverlays();
          return;
        }}
        if (e.key === "Tab") {{
          const modal = document.getElementById("submit-modal");
          const drawer = document.getElementById("detail-drawer");
          const activeOverlay = modal && modal.classList.contains("open")
            ? modal
            : (drawer && drawer.classList.contains("open") ? drawer : null);
          if (!activeOverlay) return;
          const focusables = [...activeOverlay.querySelectorAll(
            'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )].filter(el => el.offsetParent !== null);
          if (!focusables.length) return;
          const first = focusables[0], last = focusables[focusables.length - 1];
          if (e.shiftKey) {{
            if (document.activeElement === first || !activeOverlay.contains(document.activeElement)) {{
              e.preventDefault();
              last.focus();
            }}
          }} else {{
            if (document.activeElement === last || !activeOverlay.contains(document.activeElement)) {{
              e.preventDefault();
              first.focus();
            }}
          }}
        }}
      }});
      wireCopyButtons(document);
    }}

    async function boot() {{
      wireStaticControls();
      try {{
        const res = await fetch("./data/leaderboard.json", {{ cache: "no-store" }});
        RAW = await res.json();
        const models = RAW.models || [];
        const firstActive = models.find(m => m.arms_count > 0) || models[0];
        state.model = firstActive ? firstActive.key : null;
        renderAll();
        if (location.hash.startsWith("#quant=")) {{
          const slug = decodeURIComponent(location.hash.slice(7));
          const found = (RAW.arms || []).find(a => a.slug === slug);
          if (found) {{
            state.model = found.family_key;
            renderAll();
            openDrawer(slug, "domains");
          }}
        }}
      }} catch (err) {{
        document.getElementById("table-body").innerHTML =
          `<tr><td colspan="7"><div class="empty-state"><h3>Failed to load leaderboard data</h3><div>${{esc(err)}}</div></div></td></tr>`;
      }}
    }}
    boot();
  </script>
</body>
</html>
"""


def copy_brand_assets(out_dir: Path, assets_src: Path = DEFAULT_ASSETS_SRC, *, public: bool = False) -> None:
    """Copy Kindling AI brand SVGs (favicon + lockup), falling back to embedded SVGs, and scrub-audit them."""
    dst = out_dir / "assets"
    dst.mkdir(parents=True, exist_ok=True)
    for fname, fallback_svg in (
        ("favicon.svg", KINDLING_FAVICON_SVG),
        ("kindling-lockup-on-dark.svg", KINDLING_LOCKUP_ON_DARK_SVG),
    ):
        src_file = assets_src / fname
        if src_file.is_file():
            svg_txt = src_file.read_text(encoding="utf-8")
        else:
            svg_txt = fallback_svg
        rc.assert_clean(svg_txt, public=public, where=f"assets/{fname}")
        (dst / fname).write_text(svg_txt, encoding="utf-8")
    for candidate in (
        assets_src / "og" / "quantmark.png",
        assets_src / "og-quantmark.png",
        Path(__file__).resolve().parent / "assets" / "og-quantmark.png",
    ):
        if candidate.is_file():
            shutil.copy2(candidate, dst / "og-quantmark.png")
            break


def build_leaderboard(
    results_dir: Path,
    out_dir: Path,
    public: bool = False,
    skip_cards: bool = False,
    assets_src: Path = DEFAULT_ASSETS_SRC,
    exclude_pattern: str | None = None,
    submissions_dir: Path | None = None,
    allow_bpw_mismatch: bool = False,
) -> dict[str, Any]:
    """Auto-discover arms + community submissions + diffs, compute Pareto frontier, render cards, build JSON + HTML."""
    extra_excl = re.compile(exclude_pattern, re.IGNORECASE) if exclude_pattern else None
    arm_dirs = rc.discover_arm_dirs(results_dir)
    arm_records: list[dict[str, Any]] = []
    included_dirs: list[tuple[Path, dict[str, Any]]] = []
    seen_slugs: set[str] = set()
    skipped_private = 0

    for adir in arm_dirs:
        summary_raw = json.loads((adir / "scores" / "summary.json").read_text(encoding="utf-8"))
        if not isinstance(summary_raw, dict):
            raise ValueError(f"Expected JSON object in {adir / 'scores' / 'summary.json'}")
        run_meta = rc._load_json_opt(adir / "run_meta.json") or {}
        if not isinstance(run_meta, dict):
            raise ValueError(f"Expected JSON object in {adir / 'run_meta.json'}")
        merged_meta = dict(summary_raw.get("metadata") or {})
        merged_meta.update({k: v for k, v in run_meta.items() if v is not None})
        arm_name_hint = str(merged_meta.get("arm") or adir.name)
        hf_hint = str(merged_meta.get("model_id_or_path") or merged_meta.get("hf_repo") or "")
        vis_sources = [
            run_meta.get("visibility"),
            summary_raw.get("visibility"),
            (summary_raw.get("metadata") or {}).get("visibility")
            if isinstance(summary_raw.get("metadata"), dict)
            else None,
        ]
        vis_norm = [str(v).strip().lower() for v in vis_sources if v is not None and str(v).strip()]
        if any(v in ("private", "internal", "hidden") for v in vis_norm):
            merged_vis = "private"
        else:
            merged_vis = next((v for v in vis_sources if v is not None and str(v).strip()), None)
        if public and (
            rc.is_private_arm(
                adir.name,
                str(merged_meta.get("format") or ""),
                visibility=merged_vis,
                extra_exclude=extra_excl,
                hf_repo=hf_hint,
            )
            or rc.is_private_arm(
                arm_name_hint,
                str(merged_meta.get("format") or ""),
                visibility=merged_vis,
                extra_exclude=extra_excl,
                hf_repo=hf_hint,
            )
        ):
            skipped_private += 1
            continue
        rec = load_arm_record(adir, public=public, allow_bpw_mismatch=allow_bpw_mismatch)
        if rec["slug"] in seen_slugs:
            raise ValueError(f"Duplicate arm slug {rec['slug']!r} discovered under {results_dir}")
        arm_records.append(rec)
        seen_slugs.add(rec["slug"])
        included_dirs.append((adir, rec))

    # Optionally ingest validated community PR submissions (`submissions/<model>/<provider>/<quant>.json`)
    sub_root = submissions_dir if submissions_dir is not None else (results_dir / "submissions")
    if sub_root.is_dir():
        for sp in sorted(sub_root.rglob("*.json")):
            srec = load_community_submission(sp, public=public, allow_bpw_mismatch=allow_bpw_mismatch)
            if srec is None:
                skipped_private += 1
                continue
            if srec["slug"] in seen_slugs:
                raise ValueError(
                    f"Duplicate arm slug {srec['slug']!r} in community submission {sp} (collides with existing entry)"
                )
            arm_records.append(srec)
            seen_slugs.add(srec["slug"])

    def _sort_key(r: dict[str, Any]) -> tuple[int, float, str]:
        grp = _rank_group_for_arm(r)
        blk = r["full"] if r["full"] else r["fast"]
        kl_v = float(blk["macro_all_kl"]) if blk else 99.0
        return (grp, kl_v, r["arm"])

    arm_records.sort(key=_sort_key)

    for sk in ("full", "fast", "proc"):
        annotate_pareto_frontier(arm_records, slice_key=sk)

    paired_diffs, included_compares = load_paired_diffs(results_dir, arm_records, public=public)

    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"
    cards_dir = out_dir / "cards"
    data_dir.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    # Prepare & render ALL cards BEFORE publishing JSON so JSON can never point at missing/stale PNGs
    rendered_pngs: set[str] = set()
    if not skip_cards:
        jobs = []
        arm_job_targets: list[tuple[dict[str, Any], Path]] = []
        diff_job_targets: list[tuple[dict[str, Any], Path]] = []
        for adir, rec in included_dirs:
            png_path = cards_dir / f"{adir.name}.png"
            job, _, _ = rc.prepare_arm_job(
                adir,
                png_path,
                prefer_slice="auto",
                public=public,
                strict_bpw=not allow_bpw_mismatch,
            )
            jobs.append(job)
            arm_job_targets.append((rec, png_path))
        for cp, drec in included_compares:
            png_path = cards_dir / f"diff-{cp.stem}.png"
            job, _, _ = rc.prepare_compare_job(
                cp,
                png_path,
                public=public,
                baseline_arm_override=drec["baseline_arm"],
                candidate_arm_override=drec["candidate_arm"],
                family_override=drec["family_key"],
            )
            jobs.append(job)
            diff_job_targets.append((drec, png_path))
        if jobs:
            rc.render_jobs_to_png(jobs, strip_meta=True)
        for rec, png_path in arm_job_targets:
            if not png_path.is_file():
                raise RuntimeError(f"Expected rendered card PNG missing: {png_path}")
            png_errs = rc.verify_clean_png_bytes(png_path.read_bytes())
            if png_errs:
                raise ValueError(f"Rendered card PNG hygiene check failed for {png_path}: {'; '.join(png_errs)}")
            rec["card_path"] = f"./cards/{png_path.name}"
            rendered_pngs.add(png_path.name)
        for drec, png_path in diff_job_targets:
            if not png_path.is_file():
                raise RuntimeError(f"Expected rendered H2H card PNG missing: {png_path}")
            png_errs = rc.verify_clean_png_bytes(png_path.read_bytes())
            if png_errs:
                raise ValueError(f"Rendered H2H PNG hygiene check failed for {png_path}: {'; '.join(png_errs)}")
            drec["card_path"] = f"./cards/{png_path.name}"
            rendered_pngs.add(png_path.name)

    # Remove any stale PNGs in cards_dir that were NOT rendered in this build
    for stale in cards_dir.glob("*.png"):
        if stale.name not in rendered_pngs:
            stale.unlink()

    models_index = build_models_index(arm_records)
    payload = {
        "schema_version": "quantmark-leaderboard-v1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "public_mode": public,
        "arms_count": len(arm_records),
        "paired_diffs_count": len(paired_diffs),
        "models": models_index,
        "arms": arm_records,
        "paired_diffs": paired_diffs,
    }
    json_text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    has_allowed_public_fitq = any(rc.is_allowed_public_fitq_repo(a.get("hf_repo")) for a in arm_records)
    rc.assert_clean(
        json_text,
        public=public,
        where="data/leaderboard.json",
        allow_public_fitq=has_allowed_public_fitq,
    )
    (data_dir / "leaderboard.json").write_text(json_text, encoding="utf-8")

    html_text = build_index_html(public=public)
    rc.assert_clean(html_text, public=public, where="index.html")
    (out_dir / "index.html").write_text(html_text, encoding="utf-8")

    copy_brand_assets(out_dir, assets_src=assets_src, public=public)

    print(
        f"QuantMark v1.0 leaderboard built ({'PUBLIC' if public else 'PRIVATE PREVIEW'}): "
        f"{len(arm_records)} arm(s), {len(paired_diffs)} paired diff(s) "
        f"(skipped {skipped_private} private) -> {out_dir}"
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="QuantMark results directory to scan")
    ap.add_argument("--submissions-dir", type=Path, default=None, help="Optional community PR submissions directory")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output leaderboard directory")
    ap.add_argument("--assets-src", type=Path, default=DEFAULT_ASSETS_SRC, help="Unused legacy flag kept for CLI compatibility")
    ap.add_argument("--public", action="store_true", help="Export scrubbed public-release leaderboard (excludes private arms)")
    ap.add_argument("--exclude-pattern", default=None, help="Optional regex to exclude matching arms in --public mode")
    ap.add_argument("--skip-cards", action="store_true", help="Skip re-rendering PNG cards (refresh JSON/HTML only)")
    ap.add_argument(
        "--allow-bpw-mismatch",
        action="store_true",
        help="Allow >0.01 bpw mismatch between supplied effective_bpw and 8*active_weight_bytes/total_params (flag instead of fail-closed)",
    )
    args = ap.parse_args()

    build_leaderboard(
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        public=args.public,
        skip_cards=args.skip_cards,
        assets_src=args.assets_src,
        exclude_pattern=args.exclude_pattern,
        submissions_dir=args.submissions_dir,
        allow_bpw_mismatch=args.allow_bpw_mismatch,
    )


if __name__ == "__main__":
    main()
