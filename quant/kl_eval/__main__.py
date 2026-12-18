#!/usr/bin/env python3
"""Unified CLI entry point for QuantMark (`python3 -m quant.kl_eval <subcommand>`).

Subcommands:
  eval                 Convert --from-summary --slice or score --format openai-api against --teacher-pack
  validate             Validate community PR submission JSONs (schema, digest, hygiene, optional HF check)
  export-teacher-pack  Export a strictly public-only teacher pack (zero private_vault rows)
  leaderboard          Build the unbiased QuantMark leaderboard HTML + JSON + @2x cards
  init-private         Build your own 50% private vault from local docs/code/chats
  pack                 Pack raw JSONL corpus into tokenizer-native `.npy` arrays
  procedural           Generate a deterministic zero-network Layer 2 procedural suite (`--seed <N>`)
  emit-scores          Convert single-pass per-position KL `.npy` arrays into bound QuantMark score JSONs
  compare              Run paired A/B statistical comparison + automatic Public vs. Private Benchmax Alarm
  audit                Run fail-closed corpus integrity and contamination audit
  campfire             Run Campfire distributed evaluation sharding, verification, and quorum aggregation
"""
from __future__ import annotations

import sys


def _usage() -> str:
    return (
        "Usage: python3 -m quant.kl_eval <subcommand> [args...]\n\n"
        "Subcommands:\n"
        "  eval                 Convert --from-summary --slice or score --format openai-api against --teacher-pack\n"
        "  validate             Validate PR submission JSON(s) (schema, digest, hygiene, --check-hf)\n"
        "  export-teacher-pack  Export strictly public-only teacher pack (excludes private_vault)\n"
        "  leaderboard          Build the QuantMark leaderboard HTML + JSON + PNG cards\n"
        "  init-private         Build a DIY 50% private vault from local docs/code/chats\n"
        "  pack                 Pack raw QuantMark corpus into tokenizer-native .npy bundles\n"
        "  procedural           Generate deterministic zero-network Layer 2 procedural suite (--seed <N>)\n"
        "  emit-scores          Emit cryptographically bound score JSONs + single-quant Benchmax Alarm\n"
        "  compare              Paired A/B bootstrap comparator + Public vs. Private Benchmax Alarm\n"
        "  audit                Fail-closed corpus & contamination audit\n"
        "  campfire             Campfire distributed evaluation mode\n"
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_usage())
        return 0
    cmd, rest = args[0], args[1:]

    if cmd == "eval":
        from quant.kl_eval.community_eval import main as sub_main
        return sub_main(rest)
    if cmd == "validate":
        from quant.kl_eval.validate_submission import main as sub_main
        return sub_main(rest)
    if cmd == "export-teacher-pack":
        from quant.kl_eval.teacher_pack import main as sub_main
        return sub_main(rest)
    if cmd == "init-private":
        from quant.kl_eval.private_vault import main as sub_main
        return sub_main(rest)
    if cmd == "emit-scores":
        from quant.kl_eval.emit_scores import main as sub_main
        return sub_main(rest)

    # Modules whose main() reads sys.argv directly
    saved_argv = sys.argv
    try:
        sys.argv = [f"quantmark {cmd}", *rest]
        if cmd == "leaderboard":
            from quant.kl_eval.build_leaderboard import main as sub_main
            sub_main()
            return 0
        if cmd == "pack":
            from quant.kl_eval.pack_corpus import main as sub_main
            return sub_main()
        if cmd == "procedural":
            from quant.kl_eval.procedural import main as sub_main
            return sub_main()
        if cmd == "compare":
            from quant.kl_eval.compare_kl import main as sub_main
            return sub_main()
        if cmd == "audit":
            from quant.kl_eval.audit import main as sub_main
            return sub_main()
        if cmd == "campfire":
            from quant.kl_eval.campfire_eval import main as sub_main
            return sub_main()
    finally:
        sys.argv = saved_argv

    print(f"ERROR: Unknown subcommand {cmd!r}\n\n{_usage()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
