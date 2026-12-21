#!/usr/bin/env python3
"""Deterministic backfill of full 40-char Hugging Face commit SHAs for QuantMark receipts & results.

Resolves and verifies every short (10/12-char) commit prefix and the unpinned
`qwen4-official-fp8` (`Qwen/Qwen4-35B-A3B-FP8`) checkpoint against a checked-in
manifest (`scripts/sha_backfill_manifest.json`) and optionally re-verifies every
mapping live against the Hugging Face API (`--verify-hf`).

NEVER guesses SHAs: every prefix mapping MUST satisfy
`re.fullmatch(r"[0-9a-f]{40}", full_sha)` and `full_sha.startswith(prefix.lower())`.
When patching score JSONs (`fast_core.json`, `full_release.json`, `procedural.json`),
`scorecard_sha256` is deterministically re-sealed so `--from-summary` and
`compare_kl` metadata parity stay intact.

Usage:
  # Build / refresh manifest with live HF API verification:
  python3 scripts/backfill_full_shas.py --build-manifest --receipts-dir public_receipts

  # Apply deterministic backfill to public_receipts/ (and optional results dir):
  python3 scripts/backfill_full_shas.py --apply --receipts-dir public_receipts [--results-dir DIR] [--verify-hf]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant.kl_eval.compare_kl import _canonical_json_sha256  # noqa: E402

FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_MANIFEST = REPO_ROOT / "scripts" / "sha_backfill_manifest.json"

# Verified forensic pin for qwen4-official-fp8 (`Qwen/Qwen4-35B-A3B-FP8`, revision: "").
# Proof:
#   1. Runner (`qm_qwen4_5090_v1_0.py:1549`) resolves `iq.pinned_revision("Qwen/Qwen4-35B-A3B-FP8")` (main HEAD).
#   2. Evaluation ran on 2026-12-17; latest commit on `main` is `96ea0a8503cae69ab63ba4710bce595e50d2998e`
#      dated `2026-12-08T06:26:25.000Z` (9 days prior, still HEAD).
#   3. Exact safetensors byte sum at `96ea0a8503cae69ab63ba4710bce595e50d2998e` is 60,165,780,266 B (33 shards),
#      matching `public_receipts/qwen4-official-fp8/run_meta.json` `disk_bytes = 60165780266` to the exact byte.
#   4. Dec 18 reconciled receipt (`public_release_reconciled_test/qwen4-official-fp8/run_meta.json`) explicitly
#      recorded `commit_sha = "96ea0a8503cae69ab63ba4710bce595e50d2998e"`.
FORENSIC_EMPTY_REV_PINS: dict[str, dict[str, Any]] = {
    "qwen4-official-fp8": {
        "hf_repo": "Qwen/Qwen4-35B-A3B-FP8",
        "original_prefix": "",
        "full_sha": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
        "expected_safetensors_bytes": 60165780266,
        "expected_safetensors_count": 33,
        "proof": (
            "Runner calls iq.pinned_revision('Qwen/Qwen4-35B-A3B-FP8') (main HEAD); "
            "commit 96ea0a8503cae69ab63ba4710bce595e50d2998e (2026-12-08T06:26:25Z) predates "
            "2026-12-17 evaluation by 9 days and remains HEAD; 33 safetensors shards sum to "
            "60,165,780,266 B matching run_meta.disk_bytes exactly; Dec 18 reconciled receipt "
            "independently recorded commit_sha=96ea0a8503cae69ab63ba4710bce595e50d2998e."
        ),
    }
}


def _hf_get_json(url: str, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "quantmark-sha-backfill/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_hf_prefix(hf_repo: str, prefix: str) -> str:
    """Resolve a short commit prefix on HuggingFace API and assert exact 40-hex prefix match."""
    pref = prefix.strip().lower()
    if not pref or not re.fullmatch(r"[0-9a-f]{6,40}", pref):
        raise ValueError(f"Invalid hex prefix {prefix!r} for {hf_repo}")
    obj = _hf_get_json(f"https://huggingface.co/api/models/{hf_repo}/revision/{pref}")
    full_sha = str(obj.get("sha") or "").strip().lower()
    if not FULL_SHA_RE.fullmatch(full_sha) or not full_sha.startswith(pref):
        raise RuntimeError(
            f"HF API resolution failed for {hf_repo}@{prefix}: got {full_sha!r}"
        )
    return full_sha


def verify_forensic_pin_live(arm: str, spec: dict[str, Any]) -> None:
    """Verify a forensic empty-rev pin live against HF API commit & safetensors byte sum."""
    repo = spec["hf_repo"]
    sha = spec["full_sha"]
    if not FULL_SHA_RE.fullmatch(sha):
        raise ValueError(f"Invalid forensic full_sha for {arm}: {sha!r}")
    obj = _hf_get_json(f"https://huggingface.co/api/models/{repo}/revision/{sha}")
    got_sha = str(obj.get("sha") or "").strip().lower()
    if got_sha != sha:
        raise RuntimeError(f"Forensic pin SHA mismatch for {arm}: expected {sha}, got {got_sha}")
    tree = _hf_get_json(f"https://huggingface.co/api/models/{repo}/tree/{sha}")
    st = [e for e in tree if str(e.get("path") or "").endswith(".safetensors")]
    st_bytes = sum(int(e.get("size") or 0) for e in st)
    if len(st) != int(spec["expected_safetensors_count"]) or st_bytes != int(spec["expected_safetensors_bytes"]):
        raise RuntimeError(
            f"Forensic pin byte/count mismatch for {arm}@{sha}: "
            f"got {len(st)} shards / {st_bytes} B vs expected "
            f"{spec['expected_safetensors_count']} / {spec['expected_safetensors_bytes']}"
        )


def _extract_repo_and_rev(meta: dict[str, Any]) -> tuple[str, str]:
    raw_repo = str(meta.get("model_id_or_path") or meta.get("hf_repo") or "").strip()
    candidates: list[str] = []
    if "@" in raw_repo:
        base, emb = raw_repo.split("@", 1)
        raw_repo = base.strip()
        if emb.strip():
            candidates.append(emb.strip())
    for k in ("revision", "commit_sha", "quant_revision"):
        v = str(meta.get(k) or "").strip()
        if "@" in v:
            v = v.split("@")[-1].strip()
        if v:
            candidates.append(v)
    if not candidates:
        return raw_repo, ""
    uniq = sorted({c.lower(): c for c in candidates}.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    longest_low, longest = uniq[0]
    for clow, corig in uniq[1:]:
        if not longest_low.startswith(clow):
            raise ValueError(f"Conflicting revisions in metadata for {raw_repo}: {longest!r} vs {corig!r}")
    return raw_repo, longest


def build_manifest(receipts_dir: Path, out_path: Path) -> dict[str, Any]:
    """Scan all arms in `receipts_dir`, resolve every unpinned SHA live via HF API, write manifest."""
    prefix_cache: dict[tuple[str, str], str] = {}
    arm_entries: dict[str, dict[str, Any]] = {}
    repo_prefix_map: dict[str, dict[str, str]] = {}

    for arm_dir in sorted(receipts_dir.iterdir()):
        if not arm_dir.is_dir():
            continue
        rm_path = arm_dir / "run_meta.json"
        if not rm_path.is_file():
            continue
        meta = json.loads(rm_path.read_text(encoding="utf-8"))
        repo, rev = _extract_repo_and_rev(meta)
        if FULL_SHA_RE.fullmatch(rev.lower()):
            continue

        arm = arm_dir.name
        if not rev:
            if arm not in FORENSIC_EMPTY_REV_PINS:
                raise RuntimeError(f"Unpinned arm with empty revision and no forensic pin: {arm} ({repo})")
            spec = FORENSIC_EMPTY_REV_PINS[arm]
            if spec["hf_repo"] != repo:
                raise RuntimeError(f"Forensic pin repo mismatch for {arm}: {repo} != {spec['hf_repo']}")
            verify_forensic_pin_live(arm, spec)
            full_sha = spec["full_sha"]
            arm_entries[arm] = {
                "hf_repo": repo,
                "original_revision": "",
                "full_sha": full_sha,
                "method": "forensic_hf_tree_and_reconciled_receipt",
                "proof": spec["proof"],
            }
        else:
            key = (repo, rev.lower())
            if key not in prefix_cache:
                prefix_cache[key] = resolve_hf_prefix(repo, rev)
            full_sha = prefix_cache[key]
            repo_prefix_map.setdefault(repo, {})[rev.lower()] = full_sha
            arm_entries[arm] = {
                "hf_repo": repo,
                "original_revision": rev,
                "full_sha": full_sha,
                "method": "hf_api_revision_prefix",
            }

    manifest = {
        "schema_version": "quantmark-sha-backfill-manifest-v1.0",
        "resolved_arms_count": len(arm_entries),
        "unique_prefix_resolutions_count": len(prefix_cache),
        "forensic_empty_rev_count": sum(1 for v in arm_entries.values() if not v["original_revision"]),
        "repo_prefix_map": {k: dict(sorted(v.items())) for k, v in sorted(repo_prefix_map.items())},
        "arms": dict(sorted(arm_entries.items())),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(manifest: dict[str, Any], *, live_hf: bool = False) -> None:
    """Validate every entry in the backfill manifest (and optionally re-verify live via HF API)."""
    arms = manifest.get("arms") or {}
    if not isinstance(arms, dict) or not arms:
        raise ValueError("Backfill manifest has no 'arms' entries")
    checked_pairs: set[tuple[str, str]] = set()
    for arm, entry in sorted(arms.items()):
        repo = str(entry.get("hf_repo") or "").strip()
        orig = str(entry.get("original_revision") or "").strip().lower()
        full_sha = str(entry.get("full_sha") or "").strip().lower()
        if not repo or not FULL_SHA_RE.fullmatch(full_sha):
            raise ValueError(f"Invalid manifest entry for {arm}: repo={repo!r} full_sha={full_sha!r}")
        if orig and not full_sha.startswith(orig):
            raise ValueError(f"Prefix mismatch in manifest for {arm}: {full_sha!r} does not start with {orig!r}")
        if live_hf:
            if not orig:
                if arm not in FORENSIC_EMPTY_REV_PINS:
                    raise ValueError(f"Empty-prefix manifest entry {arm!r} is not in FORENSIC_EMPTY_REV_PINS")
                spec = FORENSIC_EMPTY_REV_PINS[arm]
                if repo != str(spec["hf_repo"]).strip():
                    raise ValueError(
                        f"Forensic pin repo mismatch for {arm}: manifest={repo!r} != expected={spec['hf_repo']!r}"
                    )
                if full_sha != str(spec["full_sha"]).strip().lower():
                    raise ValueError(
                        f"Forensic pin SHA mismatch for {arm}: manifest={full_sha!r} != expected={spec['full_sha']!r}"
                    )
                verify_forensic_pin_live(arm, spec)
            elif (repo, orig) not in checked_pairs:
                live_sha = resolve_hf_prefix(repo, orig)
                if live_sha != full_sha:
                    raise RuntimeError(f"Live HF mismatch for {repo}@{orig}: manifest={full_sha} live={live_sha}")
                checked_pairs.add((repo, orig))


def _patch_meta_dict(meta: dict[str, Any], expected_repo: str, orig_rev: str, full_sha: str) -> bool:
    """Update revision fields inside a metadata dict consistently so all provenance snapshots agree."""
    changed = False
    raw_mid = str(meta.get("model_id_or_path") or "").strip()
    if raw_mid:
        base_repo, _, embedded = raw_mid.partition("@")
        if base_repo.strip() != expected_repo:
            raise ValueError(f"Repo mismatch while patching: {base_repo!r} != {expected_repo!r}")
        if embedded.strip() and not full_sha.startswith(embedded.strip().lower()):
            raise ValueError(f"Embedded rev mismatch: {embedded!r} vs {full_sha!r}")
        target_mid = f"{expected_repo}@{full_sha}"
        if raw_mid != target_mid:
            meta["model_id_or_path"] = target_mid
            changed = True

    for rev_key in ("revision", "commit_sha", "quant_revision"):
        if rev_key in meta and meta[rev_key] is not None and str(meta[rev_key]).strip():
            cur = str(meta[rev_key]).strip()
            if "@" in cur:
                cur = cur.split("@")[-1].strip()
            if not full_sha.startswith(cur.lower()):
                raise ValueError(f"Key {rev_key} mismatch: {cur!r} vs {full_sha!r}")
            if cur != full_sha:
                meta[rev_key] = full_sha
                changed = True

    # Ensure explicit `revision` is populated when model_id_or_path had none or was patched
    if not raw_mid:
        if meta.get("hf_repo") and str(meta["hf_repo"]).strip() != expected_repo:
            raise ValueError(f"hf_repo mismatch: {meta['hf_repo']!r} != {expected_repo!r}")
        meta["hf_repo"] = expected_repo
        if meta.get("revision") != full_sha:
            meta["revision"] = full_sha
            changed = True
    return changed


def patch_arm_dir(arm_dir: Path, entry: dict[str, Any]) -> list[str]:
    """Patch run_meta.json, scores/summary.json, and scores/{fast_core,full_release,procedural}.json."""
    repo = str(entry["hf_repo"])
    orig_rev = str(entry.get("original_revision") or "")
    full_sha = str(entry["full_sha"]).lower()
    if not FULL_SHA_RE.fullmatch(full_sha):
        raise ValueError(f"Refusing non-40-hex SHA {full_sha!r} for {arm_dir.name}")

    touched: list[str] = []

    rm_path = arm_dir / "run_meta.json"
    if rm_path.is_file():
        rm = json.loads(rm_path.read_text(encoding="utf-8"))
        if _patch_meta_dict(rm, repo, orig_rev, full_sha):
            rm_path.write_text(json.dumps(rm, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            touched.append(str(rm_path))

    scores_dir = arm_dir / "scores"
    sm_path = scores_dir / "summary.json"
    if sm_path.is_file():
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
        if isinstance(sm.get("metadata"), dict) and _patch_meta_dict(sm["metadata"], repo, orig_rev, full_sha):
            sm_path.write_text(json.dumps(sm, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            touched.append(str(sm_path))

    for score_name in ("fast_core.json", "full_release.json", "procedural.json"):
        sp = scores_dir / score_name
        if not sp.is_file():
            continue
        sc = json.loads(sp.read_text(encoding="utf-8"))
        if isinstance(sc.get("metadata"), dict) and _patch_meta_dict(sc["metadata"], repo, orig_rev, full_sha):
            if "scorecard_sha256" in sc:
                sc["scorecard_sha256"] = _canonical_json_sha256(sc)
            sp.write_text(json.dumps(sc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            touched.append(str(sp))

    return touched


def apply_backfill(manifest: dict[str, Any], target_dirs: list[Path]) -> dict[str, int]:
    """Apply manifest to each arm directory found across `target_dirs`."""
    arms_map = manifest["arms"]
    stats = {"arms_patched": 0, "files_patched": 0, "arms_already_pinned": 0}
    for root in target_dirs:
        if not root.is_dir():
            raise FileNotFoundError(f"Target directory not found: {root}")
        for arm_dir in sorted(root.iterdir()):
            if not arm_dir.is_dir() or not (arm_dir / "run_meta.json").is_file():
                continue
            entry = arms_map.get(arm_dir.name)
            if entry is None:
                # Verify arm is already 40-char pinned
                rm = json.loads((arm_dir / "run_meta.json").read_text(encoding="utf-8"))
                repo, rev = _extract_repo_and_rev(rm)
                if not FULL_SHA_RE.fullmatch(rev.lower()):
                    raise RuntimeError(
                        f"Arm {arm_dir.name} ({repo}@{rev}) is unpinned and missing from backfill manifest!"
                    )
                stats["arms_already_pinned"] += 1
                continue
            touched = patch_arm_dir(arm_dir, entry)
            if touched:
                stats["arms_patched"] += 1
                stats["files_patched"] += len(touched)
            else:
                stats["arms_already_pinned"] += 1
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to sha_backfill_manifest.json")
    ap.add_argument("--build-manifest", action="store_true", help="Resolve all short SHAs via HF API and write manifest")
    ap.add_argument("--apply", action="store_true", help="Apply manifest to --receipts-dir and optional --results-dir")
    ap.add_argument("--verify-hf", action="store_true", help="Re-verify every manifest SHA live against HF API")
    ap.add_argument("--receipts-dir", type=Path, default=REPO_ROOT / "public_receipts", help="public_receipts directory")
    ap.add_argument("--results-dir", type=Path, action="append", default=[], help="Additional results dir(s) to patch")
    args = ap.parse_args(argv)

    if args.build_manifest:
        manifest = build_manifest(args.receipts_dir, args.manifest)
        print(
            f"Wrote {args.manifest}: {manifest['resolved_arms_count']} arm(s), "
            f"{manifest['unique_prefix_resolutions_count']} unique HF prefix resolution(s), "
            f"{manifest['forensic_empty_rev_count']} forensic empty-rev pin(s)"
        )
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        verify_manifest(manifest, live_hf=args.verify_hf)

    if args.apply:
        targets = [args.receipts_dir, *args.results_dir]
        stats = apply_backfill(manifest, targets)
        print(
            f"Backfill applied to {[str(t) for t in targets]}: "
            f"arms_patched={stats['arms_patched']}, files_patched={stats['files_patched']}, "
            f"already_pinned={stats['arms_already_pinned']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
