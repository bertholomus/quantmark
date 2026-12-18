"""Unified config-driven external reference inventory shared by corpus builder and auditor.

Resolves local workspace, model tokenizer, and Hugging Face cache roots via environment variables
or an explicit JSON inventory (`QUANTMARK_REF_INVENTORY` / `--ref-inventory`), keeping source code
free of hardcoded machine paths or local machine artifact names.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def workspace_root() -> Path:
    """Resolve the local evaluation workspace root."""
    env = os.environ.get("KINDLING_WORKSPACE_ROOT") or os.environ.get("QUANTMARK_WORKSPACE_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def models_root() -> Path:
    """Resolve the local models root containing HF tokenizer snapshots."""
    env = os.environ.get("KINDLING_MODELS_ROOT") or os.environ.get("QUANTMARK_MODELS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / "models").resolve()


def hf_hub_cache_root() -> Path:
    """Resolve the local Hugging Face hub cache directory."""
    env = os.environ.get("HF_HUB_CACHE")
    if env:
        return Path(env).expanduser().resolve()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return (Path(hf_home).expanduser() / "hub").resolve()
    return (Path.home() / ".cache" / "huggingface" / "hub").resolve()


def default_realmark_example_path() -> Path:
    """Resolve the pinned local RealMark telemetry example JSON path."""
    env = os.environ.get("KINDLING_REALMARK_JSON") or os.environ.get("QUANTMARK_REALMARK_JSON")
    if env:
        return Path(env).expanduser().resolve()
    return workspace_root() / "refs" / "realmark-example.json"


def filename_sha256(name: str) -> str:
    """Return the lowercase hex SHA-256 digest of a reference filename."""
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def _discover_token_npys(directory: Path) -> tuple[list[Path], list[str]]:
    """Return `(paths, errors)` for all integer token-ID .npy arrays in `directory`.

    Fails closed by surfacing missing directories, unreadable/corrupt `.npy` files,
    and empty token-array directories in `errors` instead of silently ignoring them.
    """
    if not directory.exists() or not directory.is_dir():
        return [], [f"missing_dir:{directory}"]
    out: list[Path] = []
    errors: list[str] = []
    for p in sorted(directory.glob("*.npy")):
        if p.name.endswith("_mask.npy") or p.name.endswith("_buckets.npy"):
            continue
        try:
            arr = np.load(p, mmap_mode="r")
            if arr.dtype.kind in ("i", "u"):
                out.append(p)
        except Exception as exc:
            errors.append(f"unreadable_npy:{p}:{type(exc).__name__}:{exc}")
    if not out and not errors:
        errors.append(f"empty_token_npy_dir:{directory}")
    return out, errors


def _validate_single_token_npy(path: Path) -> str | None:
    if not path.exists():
        return f"missing_required_npy:{path}"
    try:
        arr = np.load(path, mmap_mode="r")
        if arr.dtype.kind not in ("i", "u"):
            return f"non_integer_required_npy:{path}"
    except Exception as exc:
        return f"unreadable_npy:{path}:{type(exc).__name__}:{exc}"
    return None


def _discover_wikitext103_dir(hub_cache: Path) -> Path:
    base = hub_cache / "datasets--EleutherAI--wikitext_document_level" / "snapshots"
    if base.exists():
        for snap in sorted(base.iterdir()):
            cand = snap / "wikitext-103-raw-v1"
            if cand.exists():
                return cand
    return base / "647234772b9554e208af6c826f23b99e3cac88c8" / "wikitext-103-raw-v1"


def _resolve_cfg_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = base_dir / p
    return p.resolve()


def _parse_labeled_paths(raw_items: Any, base_dir: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if isinstance(raw_items, dict):
        for k, v in sorted(raw_items.items()):
            out.append((str(k), _resolve_cfg_path(v, base_dir)))
    elif isinstance(raw_items, list):
        for idx, item in enumerate(raw_items):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                out.append((str(item[0]), _resolve_cfg_path(item[1], base_dir)))
            elif isinstance(item, dict) and "path" in item:
                lbl = str(item.get("label") or f"ref_{idx:02d}")
                out.append((lbl, _resolve_cfg_path(item["path"], base_dir)))
            elif isinstance(item, str):
                p = _resolve_cfg_path(item, base_dir)
                out.append((p.name, p))
    return out


def load_reference_inventory(
    ref_inventory_path: Path,
    *,
    hub_cache: Path | None = None,
) -> dict[str, Any]:
    """Load an external decontamination reference inventory from a JSON config file.

    Expected JSON structure (all sections optional):
      {
        "calib_sources_dirs": [["calib_1x", "path/to/calib"]],
        "extra_text_dirs": [["extra_text", "path/to/text_dir"]],
        "extra_jsonl_files": [["extra_eval", "path/to/eval.jsonl.gz"]],
        "wikitext2_dir": "path/to/wikitext-2-raw-v1",
        "wikitext103_dir": "path/to/wikitext-103-raw-v1",
        "models": {
          "model-label": {
            "tokenizer_dir": "path/to/tokenizer",
            "npy_dirs": ["path/to/npy_dir"],
            "npy_files": ["path/to/arr.npy"],
            "pt_files": ["path/to/arr.pt"],
            "required_npy_name_sha256s": ["<64-hex>"]
          }
        }
      }
    """
    cfg_path = Path(ref_inventory_path).expanduser().resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Reference inventory JSON not found: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Reference inventory JSON must be an object: {cfg_path}")

    base_dir = cfg_path.parent
    hub = (hub_cache or hf_hub_cache_root()).resolve()

    calib_dirs = _parse_labeled_paths(cfg.get("calib_sources_dirs"), base_dir)
    extra_text_dirs = _parse_labeled_paths(cfg.get("extra_text_dirs"), base_dir)
    extra_jsonl_files = _parse_labeled_paths(cfg.get("extra_jsonl_files"), base_dir)

    wt2_dir = (
        _resolve_cfg_path(cfg["wikitext2_dir"], base_dir)
        if cfg.get("wikitext2_dir")
        else None
    )
    wt103_dir = (
        _resolve_cfg_path(cfg["wikitext103_dir"], base_dir)
        if cfg.get("wikitext103_dir")
        else _discover_wikitext103_dir(hub)
    )

    models_out: dict[str, dict[str, Any]] = {}
    extra_npy_pairs: list[tuple[str, Path, Path]] = []
    extra_pt_pairs: list[tuple[str, Path, Path]] = []
    token_filter_specs: list[dict[str, Any]] = []
    all_disc_errs: list[str] = []

    raw_models = cfg.get("models") or {}
    if not isinstance(raw_models, dict):
        raise ValueError(f"Reference inventory 'models' must be a dict: {cfg_path}")

    for model_label, spec in sorted(raw_models.items()):
        if not isinstance(spec, dict):
            all_disc_errs.append(f"invalid_model_spec:{model_label}")
            continue
        tok_dir = _resolve_cfg_path(spec["tokenizer_dir"], base_dir) if spec.get("tokenizer_dir") else None
        disc_errs: list[str] = []
        npys: list[Path] = []
        seen_npys: set[Path] = set()

        for nd in spec.get("npy_dirs") or []:
            dpath = _resolve_cfg_path(nd, base_dir)
            found, errs = _discover_token_npys(dpath)
            disc_errs.extend(errs)
            for p in found:
                if p not in seen_npys:
                    seen_npys.add(p)
                    npys.append(p)

        for nf in spec.get("npy_files") or []:
            fpath = _resolve_cfg_path(nf, base_dir)
            err = _validate_single_token_npy(fpath)
            if err:
                disc_errs.append(err)
            if fpath not in seen_npys:
                seen_npys.add(fpath)
                npys.append(fpath)

        valid_name_hashes = {filename_sha256(p.name) for p in npys if p.exists()}
        req_hashes = tuple(str(h) for h in (spec.get("required_npy_name_sha256s") or ()))
        for req_h in req_hashes:
            if req_h not in valid_name_hashes:
                disc_errs.append(f"missing_required_npy_name_sha256:{model_label}:{req_h}")

        pts: list[Path] = []
        for pf in spec.get("pt_files") or []:
            ppath = _resolve_cfg_path(pf, base_dir)
            pts.append(ppath)
            if not ppath.exists():
                disc_errs.append(f"missing_required_pt:{ppath}")

        npy_map = {f"{model_label}_arr_{i:02d}_{p.stem}": p for i, p in enumerate(npys)}
        pt_map = {f"{model_label}_pt_{filename_sha256(str(p.resolve()))}": p for p in pts}
        if (pts or npys) and tok_dir is None:
            disc_errs.append(f"missing_tokenizer_dir:{model_label}")

        if tok_dir is not None:
            for lbl, p in npy_map.items():
                extra_npy_pairs.append((lbl, p, tok_dir))
            for lbl, p in pt_map.items():
                extra_pt_pairs.append((lbl, p, tok_dir))
            if npys or pts:
                token_filter_specs.append({
                    "name": model_label,
                    "tokenizer_dir": tok_dir,
                    "ref_npy_paths": npys,
                    "ref_pt_paths": pts,
                })

        all_disc_errs.extend(disc_errs)
        models_out[model_label] = {
            "tokenizer_dir": tok_dir,
            "ref_npys": npy_map,
            "ref_pts": pt_map,
            "required_npy_name_sha256s": req_hashes,
            "discovery_errors": disc_errs,
        }

    return {
        "source": str(cfg_path.name),
        "calib_sources_dirs": calib_dirs,
        "extra_text_dirs": extra_text_dirs,
        "extra_jsonl_files": extra_jsonl_files,
        "wikitext2_dir": wt2_dir,
        "wikitext103_dir": wt103_dir,
        "models": models_out,
        "all_discovery_errors": all_disc_errs,
        "extra_npy_pairs": extra_npy_pairs,
        "extra_pt_pairs": extra_pt_pairs,
        "token_filter_specs": token_filter_specs,
    }


def discover_reference_inventory(
    *,
    ws_root: Path | None = None,
    mdl_root: Path | None = None,
    hub_cache: Path | None = None,
    ref_inventory_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve the external decontamination reference inventory cleanly and deterministically.

    Resolution order:
      1. Explicit `ref_inventory_path` argument (JSON config).
      2. `QUANTMARK_REF_INVENTORY` environment variable (JSON config).
      3. Standard workspace `refs/` directory conventions (`<ws>/refs/calib_sources`,
         `<ws>/refs/wikitext-2-raw-v1`, `<ws>/refs/models/<model_label>/`, and HF hub cache).
    """
    cfg_env = os.environ.get("QUANTMARK_REF_INVENTORY")
    cfg_path = ref_inventory_path or (Path(cfg_env) if cfg_env else None)
    if cfg_path is not None:
        return load_reference_inventory(Path(cfg_path), hub_cache=hub_cache)

    ws = (ws_root or workspace_root()).resolve()
    mdl = (mdl_root or models_root()).resolve()
    hub = (hub_cache or hf_hub_cache_root()).resolve()

    refs_dir = ws / "refs"
    default_json = refs_dir / "ref_inventory.json"
    if default_json.exists():
        return load_reference_inventory(default_json, hub_cache=hub)

    calib_root = refs_dir / "calib_sources"
    calib_dirs: list[tuple[str, Path]] = []
    if calib_root.exists() and calib_root.is_dir():
        subdirs = [d for d in sorted(calib_root.iterdir()) if d.is_dir()]
        if subdirs:
            for d in subdirs:
                calib_dirs.append((f"calib_{d.name}", d))
        else:
            calib_dirs.append(("calib_sources", calib_root))
    else:
        calib_dirs.append(("calib_sources", calib_root))

    extra_text_dirs: list[tuple[str, Path]] = []
    extra_text_root = refs_dir / "extra_text"
    if extra_text_root.exists() and extra_text_root.is_dir():
        for d in sorted(extra_text_root.iterdir()):
            if d.is_dir():
                extra_text_dirs.append((d.name, d))

    extra_jsonl_files: list[tuple[str, Path]] = []
    extra_jsonl_root = refs_dir / "extra_jsonl"
    if extra_jsonl_root.exists() and extra_jsonl_root.is_dir():
        for fp in sorted(extra_jsonl_root.iterdir()):
            if fp.is_file() and (fp.name.endswith(".jsonl") or fp.name.endswith(".jsonl.gz")):
                extra_jsonl_files.append((fp.stem, fp))

    wt2_dir = refs_dir / "wikitext-2-raw-v1"
    wt103_dir = _discover_wikitext103_dir(hub)

    models_out: dict[str, dict[str, Any]] = {}
    extra_npy_pairs: list[tuple[str, Path, Path]] = []
    extra_pt_pairs: list[tuple[str, Path, Path]] = []
    token_filter_specs: list[dict[str, Any]] = []
    all_disc_errs: list[str] = []

    models_refs_root = refs_dir / "models"
    if models_refs_root.exists() and models_refs_root.is_dir():
        for mdir in sorted(models_refs_root.iterdir()):
            if not mdir.is_dir():
                continue
            model_label = mdir.name
            npys, disc_errs = _discover_token_npys(mdir)
            tok_dir = mdir / "tokenizer"
            if not tok_dir.exists():
                tok_dir = mdl / model_label
            pts = sorted(mdir.glob("*.pt"))
            npy_map = {f"{model_label}_arr_{i:02d}_{p.stem}": p for i, p in enumerate(npys)}
            pt_map = {f"{model_label}_pt_{filename_sha256(str(p.resolve()))}": p for p in pts}
            for lbl, p in npy_map.items():
                extra_npy_pairs.append((lbl, p, tok_dir))
            for lbl, p in pt_map.items():
                extra_pt_pairs.append((lbl, p, tok_dir))
            if npys or pts:
                token_filter_specs.append({
                    "name": model_label,
                    "tokenizer_dir": tok_dir,
                    "ref_npy_paths": npys,
                    "ref_pt_paths": pts,
                })
            all_disc_errs.extend(disc_errs)
            models_out[model_label] = {
                "tokenizer_dir": tok_dir,
                "ref_npys": npy_map,
                "ref_pts": pt_map,
                "required_npy_name_sha256s": (),
                "discovery_errors": disc_errs,
            }
    else:
        all_disc_errs.append(f"missing_dir:{models_refs_root}")

    return {
        "source": "workspace_refs",
        "calib_sources_dirs": calib_dirs,
        "extra_text_dirs": extra_text_dirs,
        "extra_jsonl_files": extra_jsonl_files,
        "wikitext2_dir": wt2_dir,
        "wikitext103_dir": wt103_dir,
        "models": models_out,
        "all_discovery_errors": all_disc_errs,
        "extra_npy_pairs": extra_npy_pairs,
        "extra_pt_pairs": extra_pt_pairs,
        "token_filter_specs": token_filter_specs,
    }
