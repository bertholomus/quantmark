"""Optional 1%-budget On-Policy Micro-Rollouts for QuantMark v1.0.

Runs 64 deterministic 32-token greedy student rollouts (32 cold-start forks +
32 post-</think> commit forks across agentic_tools, code_diff, structured_json_sql,
and math_logic) followed by ONE batched teacher prefill pass to measure exposure bias:
  - ``mean_on_policy_regret``: ``E[max_v log p_T(v | x, y_<t) - log p_T(y_t | x, y_<t)] >= 0``
  - ``compounding_ratio``: ``mean(r[16:32]) / (mean(r[0:8]) + 0.01)`` (catches runaway drift)
  - ``greedy_survival_depth``: mean consecutive tokens before first divergence (``r_t > 0``)
  - ``struct_pass_rate``: deterministic structural lint + 4-gram repetition guard
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

DEFAULT_N_PROMPTS: int = 64
DEFAULT_MAX_NEW_TOKENS: int = 32
DEFAULT_REPETITION_MIN_UNIQUE_4GRAM: float = 0.70

MICRO_ROLLOUT_CATEGORIES: tuple[str, ...] = (
    "agentic_tools",
    "code_diff",
    "structured_json_sql",
    "math_logic",
)

_SQL_START_RE = re.compile(r"^\s*(?:```(?:sql|json)?\s*)?(?:SELECT|WITH|INSERT|UPDATE|DELETE|\{|\[)", re.IGNORECASE)
_DIFF_HUNK_RE = re.compile(r"(?:```diff|---\s+\S+|\+\+\+\s+\S+|@@\s*-\d+|^[+-])", re.MULTILINE)
_TOOL_OPEN_RE = re.compile(r"(?:<tool_call>|\{\s*\"(?:name|tool_call|function)\"|\b[a-z_][a-z0-9_]*\s*\()", re.IGNORECASE)
_MATH_ANSWER_RE = re.compile(r"(?:\d+|result|answer|sum|total|=)", re.IGNORECASE)


@dataclass(frozen=True)
class MicroRolloutPrompt:
    """Single deterministic micro-rollout prompt (cold-start or post-</think> commit fork)."""

    prompt_id: str
    category: str
    sub_domain: str
    fork_kind: str  # "cold_start" | "post_think"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    prefix_assistant_text: str
    expect_abstention: bool
    legal_tool_names: tuple[str, ...]


def unique_4gram_ratio(token_ids: list[int] | np.ndarray) -> float:
    """Fraction of unique 4-grams in generated token IDs (1.0 if < 4 tokens)."""
    arr = [int(x) for x in token_ids]
    n = len(arr)
    if n < 4:
        return 1.0
    grams = [tuple(arr[i : i + 4]) for i in range(n - 3)]
    return float(len(set(grams)) / len(grams))


def lint_rollout_text(
    text: str,
    token_ids: list[int] | np.ndarray,
    *,
    category: str,
    expect_abstention: bool = False,
    legal_tool_names: tuple[str, ...] = (),
    min_unique_4gram: float = DEFAULT_REPETITION_MIN_UNIQUE_4GRAM,
) -> dict[str, Any]:
    """Zero-GPU deterministic structural linter for a 32-token rollout."""
    rep_ratio = unique_4gram_ratio(token_ids)
    rep_ok = rep_ratio >= float(min_unique_4gram)
    stripped = text.strip()
    non_empty = len(stripped) > 0

    cat_ok = non_empty
    reason = "ok"
    if not non_empty:
        cat_ok = False
        reason = "empty_output"
    elif category == "agentic_tools":
        has_tool = bool(_TOOL_OPEN_RE.search(stripped))
        if expect_abstention:
            cat_ok = not has_tool
            if not cat_ok:
                reason = "unexpected_tool_call_on_abstention"
        else:
            if legal_tool_names:
                cat_ok = has_tool or any(name in stripped for name in legal_tool_names)
            else:
                cat_ok = has_tool
            if not cat_ok:
                reason = "missing_tool_call_or_legal_name"
    elif category == "code_diff":
        cat_ok = bool(_DIFF_HUNK_RE.search(stripped))
        if not cat_ok:
            reason = "missing_diff_syntax"
    elif category == "structured_json_sql":
        cat_ok = bool(_SQL_START_RE.search(stripped))
        if not cat_ok:
            reason = "missing_json_or_sql_start"
    elif category == "math_logic":
        cat_ok = bool(_MATH_ANSWER_RE.search(stripped))
        if not cat_ok:
            reason = "missing_numeric_or_answer_token"

    if cat_ok and not rep_ok:
        reason = f"repetition_loop(u4={rep_ratio:.3f})"

    return {
        "passed": bool(cat_ok and rep_ok),
        "category_ok": bool(cat_ok),
        "repetition_ok": bool(rep_ok),
        "unique_4gram_ratio": round(rep_ratio, 6),
        "reason": reason,
    }


def compute_on_policy_regret(
    teacher_logprobs_on_rollout: np.ndarray,
    teacher_max_logprobs_on_rollout: np.ndarray,
    valid_steps_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute strictly non-negative On-Policy Regret, Compounding Ratio, and Survival Depth.

    Args:
      teacher_logprobs_on_rollout: ``float64 [N, T]`` = ``log p_teacher(y_t | x, y_<t)``
      teacher_max_logprobs_on_rollout: ``float64 [N, T]`` = ``max_v log p_teacher(v | x, y_<t)``
      valid_steps_mask: optional ``bool [N, T]`` marking non-padding rollout steps
    """
    lp_y = np.asarray(teacher_logprobs_on_rollout, dtype=np.float64)
    lp_max = np.asarray(teacher_max_logprobs_on_rollout, dtype=np.float64)
    if lp_y.shape != lp_max.shape or lp_y.ndim != 2:
        raise ValueError(f"Expected matching 2D [N, T] arrays, got {lp_y.shape} and {lp_max.shape}")

    n_rows, t_steps = lp_y.shape
    mask = np.ones((n_rows, t_steps), dtype=np.bool_) if valid_steps_mask is None else np.asarray(valid_steps_mask, dtype=np.bool_)
    if mask.shape != lp_y.shape:
        raise ValueError(f"valid_steps_mask shape {mask.shape} != {lp_y.shape}")

    regret = np.maximum(lp_max - lp_y, 0.0)
    if not np.all(np.isfinite(regret[mask])):
        raise RuntimeError("Non-finite regret detected on valid micro-rollout steps")

    row_mean_regret = np.zeros(n_rows, dtype=np.float64)
    row_survival = np.zeros(n_rows, dtype=np.float64)

    early_end = min(8, t_steps)
    late_start = min(16, t_steps)

    for i in range(n_rows):
        m = mask[i]
        cnt = int(m.sum())
        if cnt == 0:
            continue
        r = regret[i]
        row_mean_regret[i] = float(r[m].mean())
        # Consecutive tokens before first non-zero regret (> 1e-6 tolerance for fp32 argmax ties)
        surv = 0
        for t in range(t_steps):
            if not m[t]:
                break
            if r[t] > 1e-6:
                break
            surv += 1
        row_survival[i] = float(surv)

    total_valid = int(mask.sum())
    mean_regret = float(regret[mask].mean()) if total_valid > 0 else 0.0
    early_mask = mask[:, :early_end]
    late_mask = mask[:, late_start:32]
    mean_early = float(regret[:, :early_end][early_mask].mean()) if early_mask.any() else 0.0
    mean_late = float(regret[:, late_start:32][late_mask].mean()) if late_mask.any() else None
    compounding_ratio = float(mean_late / (mean_early + 0.01)) if mean_late is not None and early_mask.any() else None

    return {
        "n_prompts": n_rows,
        "max_new_tokens": t_steps,
        "total_scored_rollout_tokens": total_valid,
        "mean_on_policy_regret": mean_regret,
        "early_regret_1_8": mean_early,
        "late_regret_17_32": mean_late,
        "compounding_ratio": compounding_ratio,
        "greedy_survival_depth": float(row_survival.mean()) if n_rows > 0 else 0.0,
        "row_mean_regret": row_mean_regret.tolist(),
        "row_survival_depth": row_survival.tolist(),
    }


def build_micro_rollout_prompts(
    records: list[dict[str, Any]],
    *,
    n_prompts: int = DEFAULT_N_PROMPTS,
) -> list[MicroRolloutPrompt]:
    """Select 64 deterministic prompts (16 per category, 50/50 cold-start vs post-</think>) from procedural records."""
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in MICRO_ROLLOUT_CATEGORIES}
    for rec in records:
        pmeta = rec.get("procedural_meta") or {}
        cat = str(rec.get("procedural_category") or pmeta.get("category") or "")
        if cat in by_cat and rec.get("format") == "chat" and rec.get("messages"):
            by_cat[cat].append(rec)

    per_cat = max(1, int(n_prompts) // len(MICRO_ROLLOUT_CATEGORIES))
    prompts: list[MicroRolloutPrompt] = []
    for cat in MICRO_ROLLOUT_CATEGORIES:
        pool = by_cat[cat]
        if not pool:
            continue
        selected = pool[:per_cat]
        for idx, rec in enumerate(selected):
            msgs = list(rec["messages"])
            sub_domain = str(rec.get("sub_domain") or "")
            expect_abstain = "abstention" in sub_domain.lower()
            target_idx = None
            if cat == "agentic_tools" and not expect_abstain:
                for i, m in enumerate(msgs):
                    if m.get("role") == "assistant" and m.get("tool_calls"):
                        target_idx = i
                        break
            if target_idx is None:
                for i in range(len(msgs) - 1, -1, -1):
                    if msgs[i].get("role") == "assistant":
                        target_idx = i
                        break
            if target_idx is None:
                continue
            prefix_msgs = msgs[:target_idx]
            target_msg = msgs[target_idx]
            rc = str(target_msg.get("reasoning_content") or "").strip()
            fork_kind = "post_think" if (idx % 2 == 1 and rc) else "cold_start"
            prefix_asst = f"<think>\n{rc}\n</think>\n" if fork_kind == "post_think" else ""
            tools = rec.get("tools") or None
            tool_names = tuple(
                str(t.get("function", {}).get("name", ""))
                for t in (tools or [])
                if isinstance(t, dict) and t.get("function", {}).get("name")
            )
            prompts.append(
                MicroRolloutPrompt(
                    prompt_id=f"{rec.get('id', f'{cat}_{idx}')}:{fork_kind}",
                    category=cat,
                    sub_domain=sub_domain,
                    fork_kind=fork_kind,
                    messages=prefix_msgs,
                    tools=tools,
                    prefix_assistant_text=prefix_asst,
                    expect_abstention=expect_abstain,
                    legal_tool_names=tool_names,
                )
            )
    return prompts


def evaluate_micro_rollouts(
    prompts: list[MicroRolloutPrompt],
    student_generate_fn: Callable[[list[MicroRolloutPrompt], int], list[tuple[list[int], str]]],
    teacher_prefill_fn: Callable[[list[MicroRolloutPrompt], list[list[int]]], tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run 64 x 32-token student greedy rollouts + ONE teacher prefill pass and return bound summary JSON."""
    rollouts = student_generate_fn(prompts, max_new_tokens)
    if len(rollouts) != len(prompts):
        raise ValueError(f"student_generate_fn returned {len(rollouts)} rollouts for {len(prompts)} prompts")

    gen_ids = [list(r[0])[:max_new_tokens] for r in rollouts]
    gen_texts = [str(r[1]) for r in rollouts]

    lp_y, lp_max, valid_mask = teacher_prefill_fn(prompts, gen_ids)
    shape = np.shape(lp_y)
    lengths = np.array([len(ids) for ids in gen_ids])
    if (len(shape) != 2 or shape != np.shape(lp_max) or shape[0] != len(prompts)
            or shape[1] > max_new_tokens or np.any(lengths > shape[1])):
        raise ValueError("Teacher shape does not match rollout batch or lengths")
    expected = np.arange(shape[1])[None, :] < lengths[:, None]
    if (valid_mask is None and not expected.all()) or (valid_mask is not None and not np.array_equal(valid_mask, expected)):
        raise ValueError("Teacher valid steps do not match rollout lengths")
    regret_stats = compute_on_policy_regret(lp_y, lp_max, valid_mask)

    lint_results: list[dict[str, Any]] = []
    by_cat: dict[str, dict[str, Any]] = {}
    for i, (p, tids, txt) in enumerate(zip(prompts, gen_ids, gen_texts)):
        lint = lint_rollout_text(
            txt,
            tids,
            category=p.category,
            expect_abstention=p.expect_abstention,
            legal_tool_names=p.legal_tool_names,
        )
        lint["prompt_id"] = p.prompt_id
        lint["category"] = p.category
        lint["fork_kind"] = p.fork_kind
        lint["mean_regret"] = regret_stats["row_mean_regret"][i]
        lint["survival_depth"] = regret_stats["row_survival_depth"][i]
        lint_results.append(lint)

        slot = by_cat.setdefault(p.category, {"n": 0, "passed": 0, "regrets": [], "survivals": []})
        slot["n"] += 1
        slot["passed"] += int(lint["passed"])
        slot["regrets"].append(regret_stats["row_mean_regret"][i])
        slot["survivals"].append(regret_stats["row_survival_depth"][i])

    per_category = {
        cat: {
            "n_prompts": d["n"],
            "struct_pass_rate": float(d["passed"] / d["n"]) if d["n"] > 0 else 0.0,
            "mean_on_policy_regret": float(np.mean(d["regrets"])) if d["regrets"] else 0.0,
            "greedy_survival_depth": float(np.mean(d["survivals"])) if d["survivals"] else 0.0,
        }
        for cat, d in sorted(by_cat.items())
    }

    struct_pass_rate = (
        float(sum(1 for x in lint_results if x["passed"]) / len(lint_results))
        if lint_results
        else 0.0
    )
    prompt_ids_sha256 = hashlib.sha256(
        "\n".join(p.prompt_id for p in prompts).encode("utf-8")
    ).hexdigest()

    payload = {
        "schema_version": "quantmark-micro-rollout-v1",
        "prompt_ids_sha256": prompt_ids_sha256,
        "n_prompts": len(prompts),
        "max_new_tokens": int(max_new_tokens),
        "mean_on_policy_regret": regret_stats["mean_on_policy_regret"],
        "early_regret_1_8": regret_stats["early_regret_1_8"],
        "late_regret_17_32": regret_stats["late_regret_17_32"],
        "compounding_ratio": regret_stats["compounding_ratio"],
        "greedy_survival_depth": regret_stats["greedy_survival_depth"],
        "struct_pass_rate": struct_pass_rate,
        "per_category": per_category,
        "rows": lint_results,
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
