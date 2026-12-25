import json
import torch
import pytest
from pathlib import Path
from safetensors.torch import save_file

from quant.kl_eval import inspect_quant as iq


def _make_exlr8_repo(
    root: Path,
    *,
    root_vocab_elems: int | None = 100,
    override_dir: str | None = None,
    override_dense_elems: int | None = None,
    override_vocab_elems: int | None = None,
    extra_override_dir: str | None = None,
    extra_vocab_elems: int | None = None,
    manifest_name: str = "exlr8-manifest-v3.json",
    manifest_obj: dict | None = None,
    manifest_tensors: dict | None = None,
):
    (root / "dense").mkdir(parents=True, exist_ok=True)
    (root / "experts").mkdir(parents=True, exist_ok=True)
    (root / "manifests").mkdir(parents=True, exist_ok=True)

    # Root dense + optional root vocab
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(16, dtype=torch.bfloat16)},
              str(root / "dense" / "exlr8-dense.safetensors"))
    if root_vocab_elems is not None:
        save_file({"embed_tokens.weight": torch.zeros(root_vocab_elems, dtype=torch.bfloat16)},
                  str(root / "dense" / "exlr8-vocab.safetensors"))

    if override_dir:
        od = root / "dense" / override_dir
        od.mkdir(parents=True, exist_ok=True)
        if override_dense_elems is not None:
            save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(override_dense_elems, dtype=torch.bfloat16)},
                      str(od / "exlr8-dense.safetensors"))
        if override_vocab_elems is not None:
            save_file({"embed_tokens.weight": torch.zeros(override_vocab_elems, dtype=torch.uint8)},
                      str(od / "exlr8-vocab.safetensors"))

    if extra_override_dir:
        ed = root / "dense" / extra_override_dir
        ed.mkdir(parents=True, exist_ok=True)
        if extra_vocab_elems is not None:
            save_file({"embed_tokens.weight": torch.zeros(extra_vocab_elems, dtype=torch.uint8)},
                      str(ed / "exlr8-vocab.safetensors"))

    # Minimal 1-layer expert k3 shard + index
    save_file({"trellis.gate.codes": torch.zeros(32, dtype=torch.uint8)},
              str(root / "experts" / "exlr8-layer-000.k3.safetensors"))
    save_file({"k3.gate.svh": torch.zeros(8, dtype=torch.float16)},
              str(root / "experts" / "exlr8-layer-000.index.safetensors"))

    mobj = manifest_obj or {"layers": {"0": {"gate": 3}}}
    mpath = root / "manifests" / manifest_name
    if manifest_name.endswith(".json"):
        mpath.write_text(json.dumps(mobj))
    else:
        save_file(manifest_tensors or {}, str(mpath), metadata={"manifest": json.dumps(mobj)})
    return f"manifests/{manifest_name}"


def test_exlr8_inventory_uses_override_vocab_over_root_vocab(tmp_path):
    """Gate 1B A2: dense/<bracket>/exlr8-vocab.safetensors MUST replace root dense/exlr8-vocab.safetensors."""
    mp = _make_exlr8_repo(
        tmp_path,
        root_vocab_elems=1000,         # 2000 bytes (BF16) - must NOT be counted!
        override_dir="v3-24g",
        override_dense_elems=20,       # 40 bytes (BF16)
        override_vocab_elems=50,       # 50 bytes (U8)
        manifest_obj={"dense": {"overrides": ["v3-24g"]}, "layers": {"0": {"gate": 3}}},
    )
    # Test both dict form and string form
    for dense_arg in ({"overrides": ["v3-24g"]}, ["v3-24g"], "v3-24g"):
        rep = iq.exlr8_inventory(tmp_path, mp, dense_arg, ["k3"], 1, 100)
        # Expected active bytes: dense(40) + override_vocab(50) + k3_codes(32) + k3_idx(16) = 138
        assert rep["active_weight_bytes"] == 138


def test_exlr8_inventory_no_root_vocab_counts_override_vocab(tmp_path):
    """Gate 1B A2: When root dense/exlr8-vocab.safetensors is absent, override vocab must still be counted."""
    mp = _make_exlr8_repo(
        tmp_path,
        root_vocab_elems=None,
        override_dir="v3-16g",
        override_dense_elems=10,       # 20 bytes
        override_vocab_elems=64,       # 64 bytes
        manifest_obj={"dense": {"overrides": ["v3-16g"]}, "layers": {"0": {"gate": 3}}},
    )
    rep = iq.exlr8_inventory(tmp_path, mp, {"overrides": ["v3-16g"]}, ["k3"], 1, 100)
    # Expected: dense(20) + override_vocab(64) + k3_codes(32) + k3_idx(16) = 132
    assert rep["active_weight_bytes"] == 132


def test_exlr8_inventory_chained_overrides_last_wins(tmp_path):
    """Tessera shard.rs resolve_dense_in: later override wins per file independently."""
    mp = _make_exlr8_repo(
        tmp_path,
        root_vocab_elems=1000,
        override_dir="k4",
        override_dense_elems=24,       # 48 bytes (from k4)
        override_vocab_elems=200,      # overridden by embed_fp8_row
        extra_override_dir="embed_fp8_row",
        extra_vocab_elems=72,          # 72 bytes (wins!)
        manifest_obj={"dense": {"overrides": ["k4", "embed_fp8_row"]}, "layers": {"0": {"gate": 3}}},
    )
    rep = iq.exlr8_inventory(tmp_path, mp, {"overrides": ["k4", "embed_fp8_row"]}, ["k3"], 1, 100)
    # Expected: k4 dense(48) + embed_fp8_row vocab(72) + k3_codes(32) + k3_idx(16) = 168
    assert rep["active_weight_bytes"] == 168


def test_exlr8_inventory_vocab_only_override_falls_back_to_root_dense(tmp_path):
    """Override directory with only exlr8-vocab.safetensors keeps root dense/exlr8-dense.safetensors."""
    mp = _make_exlr8_repo(
        tmp_path,
        root_vocab_elems=1000,
        override_dir="embed_fp8_row",
        override_dense_elems=None,
        override_vocab_elems=72,
        manifest_obj={"dense": {"overrides": ["embed_fp8_row"]}, "layers": {"0": {"gate": 3}}},
    )
    rep = iq.exlr8_inventory(tmp_path, mp, {"overrides": ["embed_fp8_row"]}, ["k3"], 1, 100)
    # Expected: root dense(32) + embed_fp8_row vocab(72) + k3_codes(32) + k3_idx(16) = 152
    assert rep["active_weight_bytes"] == 152


def test_exlr8_report_dict_dense_and_override_vocab(tmp_path):
    """Gate 1B A2: _exlr8_report handles manifest['dense'] = {'overrides': [...]} and resolves override vocab."""
    mp = _make_exlr8_repo(
        tmp_path,
        root_vocab_elems=1000,         # 2000 bytes - must NOT be picked!
        override_dir="v3-24g",
        override_dense_elems=20,       # 40 bytes
        override_vocab_elems=50,       # 50 bytes
        manifest_name="exlr8-manifest-v3-24g.safetensors",
        manifest_obj={"dense": {"overrides": ["v3-24g"]}, "layers": {"0": {"gate": 3}}},
    )
    rep = iq.inspect_local_path(tmp_path, variant=mp)
    assert "dense/v3-24g/exlr8-dense.safetensors" in rep["files_inspected"]
    assert "dense/v3-24g/exlr8-vocab.safetensors" in rep["files_inspected"]
    assert "dense/exlr8-vocab.safetensors" not in rep["files_inspected"]


def test_exlr8_inventory_missing_override_fails_closed(tmp_path):
    mp = _make_exlr8_repo(tmp_path, root_vocab_elems=10)
    with pytest.raises(ValueError, match="Missing selected dense weights"):
        iq.exlr8_inventory(tmp_path, mp, {"overrides": ["nonexistent"]}, ["k3"], 1, 100)


def test_exlr8_inventory_rejects_path_traversal_override(tmp_path):
    mp = _make_exlr8_repo(tmp_path, root_vocab_elems=10)
    for bad in ("../escape", "a/b", "..", ".", "a\\b"):
        with pytest.raises(ValueError, match="Invalid EXLR8 dense override entry"):
            iq.exlr8_inventory(tmp_path, mp, {"overrides": [bad]}, ["k3"], 1, 100)


def test_exlr8_inventory_rejects_unknown_dense_dict_keys(tmp_path):
    mp = _make_exlr8_repo(tmp_path, root_vocab_elems=10)
    with pytest.raises(ValueError, match="Unsupported EXLR8 dense selector keys"):
        iq.exlr8_inventory(tmp_path, mp, {"base": "q4"}, ["k3"], 1, 100)


def test_exlr8_layered_override_not_masked_by_root_single_dense(tmp_path):
    """Layered override dense/<opt>/exlr8-dense-NN.safetensors wins over root single exlr8-dense.safetensors."""
    mp = _make_exlr8_repo(
        tmp_path,
        root_vocab_elems=1000,
        override_dir="k4",
        override_dense_elems=None,
        override_vocab_elems=40,
        manifest_name="exlr8-manifest-layered.safetensors",
        manifest_obj={"dense": {"overrides": ["k4"]}, "layers": {"0": {"gate": 3}}},
    )
    save_file(
        {"self_attn.q_proj.weight": torch.zeros(12, dtype=torch.bfloat16)},
        str(tmp_path / "dense" / "k4" / "exlr8-dense-00.safetensors"),
    )
    rep = iq.exlr8_inventory(tmp_path, mp, {"overrides": ["k4"]}, ["k3"], 1, 100)
    # Expected: k4 dense-00(24) + k4 vocab(40) + k3_codes(32) + k3_idx(16) = 112 (root single 32B must NOT win)
    assert rep["active_weight_bytes"] == 112
    full_rep = iq.inspect_local_path(tmp_path, variant=mp)
    assert "dense/k4/exlr8-dense-00.safetensors" in full_rep["files_inspected"]
    assert "dense/exlr8-dense.safetensors" not in full_rep["files_inspected"]


def test_exlr8_report_handles_manifest_only_repo_without_dense_dir(tmp_path):
    """_exlr8_report preserves partial inspection when a repo has no dense/*.safetensors files."""
    (tmp_path / "manifests").mkdir(parents=True, exist_ok=True)
    mobj = {"dense": {"overrides": ["v3-24g"]}, "layers": {"0": {"gate": 3}}}
    mpath = tmp_path / "manifests" / "exlr8-manifest-only.safetensors"
    save_file(
        {"model.layers.0.input_layernorm.weight": torch.zeros(8, dtype=torch.bfloat16)},
        str(mpath),
        metadata={"manifest": json.dumps(mobj)},
    )
    rep = iq.inspect_local_path(tmp_path, variant="manifests/exlr8-manifest-only.safetensors")
    assert rep["files_inspected"] == ["manifests/exlr8-manifest-only.safetensors"]


def test_exlr8_inventory_legacy_q8_still_works(tmp_path):
    mp = _make_exlr8_repo(tmp_path, root_vocab_elems=10)
    rep = iq.exlr8_inventory(tmp_path, mp, "q8", ["k3"], 1, 100)
    # root dense(32) + root vocab(20) + k3_codes(32) + k3_idx(16) = 100
    assert rep["active_weight_bytes"] == 100
