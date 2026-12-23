"""Set `added_at_utc` on every arm in site/data/leaderboard.json from git history.

An arm's date is the commit time of the first commit whose published
leaderboard.json lists it (renames keep the original date). Arms not in any
commit yet get the current time. Re-running gives the same result for committed arms.

    python3 scripts/backfill_added_dates.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant.kl_eval.build_leaderboard import PUBLISHED_BOARD, stamp_added_dates  # noqa: E402

BOARD = PUBLISHED_BOARD.relative_to(ROOT).as_posix()


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    seen: dict[str, dict] = {}
    for line in _git("log", "--first-parent", "--reverse", "--format=%H %ct", "--", BOARD).splitlines():
        sha, ts = line.split()
        arms = json.loads(_git("show", f"{sha}:{BOARD}")).get("arms") or []
        stamp_added_dates(arms, seen, _iso(int(ts)))
        seen.update({a["slug"]: a for a in arms})
    board = json.loads(PUBLISHED_BOARD.read_text(encoding="utf-8"))
    stamp_added_dates(board["arms"], seen, _iso(datetime.now(timezone.utc).timestamp()))
    PUBLISHED_BOARD.write_text(json.dumps(board, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"dated {len(board['arms'])} arms from {len({a['added_at_utc'] for a in board['arms']})} publish times")


if __name__ == "__main__":
    main()
