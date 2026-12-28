"""MLXAdapter tests (no MLX needed): pack codes the way MLX does, write a tiny checkpoint, compare."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from quant.kl_eval.loaders import MLXAdapter, is_mlx_checkpoint, resolve_adapter
from quant.kl_eval.loaders.mlx_adapter import dequant_mlx_affine, unpack_mlx_bits


def pack_mlx(codes: np.ndarray, bits: int) -> np.ndarray:
    """Reference packer: one little-endian bit stream per row (matches mx.quantize for 2/3/4/5/6/8 bits)."""
    lead, n = codes.shape[:-1], codes.shape[-1]
    bitsarr = ((codes[..., None].astype(np.uint16) >> np.arange(bits)) & 1).astype(np.uint8)
    stream = np.packbits(bitsarr.reshape(*lead, n * bits), axis=-1, bitorder="little")
    return stream.view("<u4").reshape(*lead, n * bits // 32)


def quantize_np(w: np.ndarray, bits: int, gs: int):
    g = w.reshape(*w.shape[:-1], w.shape[-1] // gs, gs)
    lo, hi = g.min(-1), g.max(-1)
    scale = np.maximum((hi - lo) / (2**bits - 1), 1e-8)
    q = np.clip(np.round((g - lo[..., None]) / scale[..., None]), 0, 2**bits - 1).astype(np.uint8)
    return q.reshape(w.shape), scale.astype(np.float32), lo.astype(np.float32)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("shape", [(16, 128), (3, 8, 256)])
def test_unpack_roundtrip(bits, shape):
    rng = np.random.default_rng(bits)
    codes = rng.integers(0, 2**bits, size=shape, dtype=np.uint8)
    assert np.array_equal(unpack_mlx_bits(pack_mlx(codes, bits), bits, shape[-1]), codes)


def test_dequant_matches_reference():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2, 12, 256)).astype(np.float32)
    q, s, b = quantize_np(w, 3, 64)
    out = dequant_mlx_affine(pack_mlx(q, 3), torch.from_numpy(s).bfloat16(), torch.from_numpy(b).bfloat16(),
                             bits=3, group_size=64, dtype=torch.float32)
    sb, bb = torch.from_numpy(s).bfloat16().float().numpy(), torch.from_numpy(b).bfloat16().float().numpy()
    ref = (q.reshape(2, 12, 4, 64) * sb[..., None] + bb[..., None]).reshape(w.shape)
    assert np.abs(out.numpy() - ref).max() < 1e-6
    assert np.abs(out.numpy() - w).max() < 0.6  # sane 3-bit error on unit-normal weights


def _ckpt(tmp_path):
    rng = np.random.default_rng(1)
    t, layout = {}, {"model.layers.0.self_attn.q_proj": (4, 32), "model.layers.0.mlp.switch_mlp.up_proj": (2, 64),
                     "lm_head": (6, 64)}
    dense = {}
    for mod, (bits, gs) in layout.items():
        shape = (4, 16, 128) if "switch" in mod else (32, 128)
        w = rng.normal(size=shape).astype(np.float32)
        q, s, b = quantize_np(w, bits, gs)
        t[f"{mod}.weight"] = torch.from_numpy(pack_mlx(q, bits).view(np.int32).copy()).view(torch.uint32) \
            if hasattr(torch, "uint32") else torch.from_numpy(pack_mlx(q, bits).view(np.int32).copy())
        t[f"{mod}.scales"] = torch.from_numpy(s).bfloat16()
        t[f"{mod}.biases"] = torch.from_numpy(b).bfloat16()
        dense[mod] = (q, s, b, bits, gs)
    t["model.norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
    save_file(t, str(tmp_path / "model.safetensors"), metadata={"format": "mlx"})
    q = {"group_size": 64, "bits": 6, "model.layers.0.self_attn.q_proj": {"group_size": 32, "bits": 4},
         "model.layers.0.mlp.switch_mlp.up_proj": {"group_size": 64, "bits": 2}}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tiny", "quantization": q}))
    return dense


def test_adapter_mixed_layout(tmp_path):
    dense = _ckpt(tmp_path)
    a = resolve_adapter(tmp_path)
    assert isinstance(a, MLXAdapter) and a.format_name == "mlx"
    names = a.list_tensors()
    assert "model.norm.weight" in names and not any(n.endswith((".scales", ".biases")) for n in names)
    for mod, (q, s, b, bits, gs) in dense.items():
        name = f"{mod}.weight"
        assert a.tensor_bits(name) == (bits, gs)
        got = a.load_tensor(name, dtype=torch.float32).numpy()
        sb = torch.from_numpy(s).bfloat16().float().numpy()
        bb = torch.from_numpy(b).bfloat16().float().numpy()
        ref = (q.reshape(*q.shape[:-1], -1, gs) * sb[..., None] + bb[..., None]).reshape(q.shape)
        assert np.abs(got - ref).max() < 1e-6, mod
    assert a.load_tensor("model.norm.weight").dtype == torch.bfloat16
    assert set(a.iter_layer_tensors(0)) == {"model.layers.0.self_attn.q_proj.weight",
                                             "model.layers.0.mlp.switch_mlp.up_proj.weight"}
    assert a.spec.extra["bits_histogram"] == {"affine2g64": 1, "affine4g32": 1, "affine6g64": 1}


def test_custom_mode_needs_decoder(tmp_path):
    _ckpt(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["quantization"]["lm_head"] = {"group_size": 64, "bits": 6, "mode": "mxfp4"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(RuntimeError):
        MLXAdapter(tmp_path)
    a = MLXAdapter(tmp_path, dequant_fn=lambda parts, qc, dev, dt: torch.zeros(32, 128, dtype=dt))
    assert a.tensor_kind("lm_head.weight") == "custom"
    assert a.load_tensor("lm_head.weight").abs().sum() == 0


def _write_hf_quant(tmp_path, method):
    """Tiny AWQ / GPTQ checkpoints: packed int32 codes + fp16 scales, quant_method in quantization_config."""
    rng = np.random.default_rng(5)
    n_in, n_out, gs = 256, 128, 128
    p = "model.layers.0.self_attn.q_proj"
    t = {f"{p}.scales": rng.normal(size=(n_in // gs, n_out)).astype(np.float16),
         f"{p}.qzeros": rng.integers(0, 2**31, size=(n_in // gs, n_out // 8), dtype=np.int64).astype(np.int32),
         "model.norm.weight": np.ones(n_in, np.float16)}
    if method == "awq":
        t[f"{p}.qweight"] = rng.integers(0, 2**31, size=(n_in, n_out // 8), dtype=np.int64).astype(np.int32)
    else:
        t[f"{p}.qweight"] = rng.integers(0, 2**31, size=(n_in // 8, n_out), dtype=np.int64).astype(np.int32)
        t[f"{p}.g_idx"] = (np.arange(n_in) // gs).astype(np.int32)
    from safetensors.numpy import save_file as save_np
    save_np(t, str(tmp_path / "model.safetensors"))
    qc = {"quant_method": method, "bits": 4, "group_size": gs}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tiny", "quantization_config": qc}))


@pytest.mark.parametrize("method", ["awq", "gptq"])
def test_awq_gptq_folders_are_not_mlx(tmp_path, method):
    """Regression: a quantization_config with bits/group_size must not route AWQ/GPTQ folders to MLXAdapter."""
    from quant.kl_eval.loaders import HFQuantAdapter
    from quant.kl_eval.loaders.mlx_adapter import mlx_quant_config
    _write_hf_quant(tmp_path, method)
    assert mlx_quant_config(tmp_path) == {}
    assert not is_mlx_checkpoint(tmp_path)
    with pytest.raises(ValueError):
        MLXAdapter(tmp_path)
    try:
        a = resolve_adapter(tmp_path)
    except Exception as e:  # HFQuantAdapter may refuse a toy checkpoint; it just must not be MLX
        assert "MLX" not in str(e)
    else:
        assert isinstance(a, HFQuantAdapter) and not isinstance(a, MLXAdapter)


def test_quant_method_block_is_not_mlx_even_with_mlx_tensors(tmp_path):
    _ckpt(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["quantization_config"] = {**cfg.pop("quantization"), "quant_method": "gptq"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert not is_mlx_checkpoint(tmp_path)


def test_mlx_lm_quantization_config_copy_is_accepted(tmp_path):
    """mlx-lm also writes the block as quantization_config (no quant_method)."""
    _ckpt(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["quantization_config"] = cfg.pop("quantization")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert is_mlx_checkpoint(tmp_path) and isinstance(resolve_adapter(tmp_path), MLXAdapter)


def test_mlx_config_without_mlx_tensors_is_not_mlx(tmp_path):
    from safetensors.numpy import save_file as save_np
    save_np({"model.norm.weight": np.ones(8, np.float32)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64}}))
    assert not is_mlx_checkpoint(tmp_path)


def test_trellis_without_rotations_is_refused(tmp_path):
    _ckpt(tmp_path)
    from safetensors.torch import load_file
    t = load_file(str(tmp_path / "model.safetensors"))
    t["model.layers.1.mlp.down_proj.trellis"] = torch.zeros((4, 8, 2, 16), dtype=torch.int32)
    save_file(t, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="suh"):
        MLXAdapter(tmp_path)


def _add_index(d, shard="model.safetensors", index=None):
    from safetensors import safe_open
    with safe_open(str(d / shard), framework="pt") as f:
        wmap = {k: shard for k in f.keys()}
    (d / (index or f"{shard}.index.json")).write_text(json.dumps({"weight_map": wmap}))


def _link_out(d, name, content=None):
    """Move ``d/name`` out of the checkpoint (or write ``content`` there) and leave a symlink in its place."""
    out = d.parent / "outside" / Path(name).name
    out.parent.mkdir(exist_ok=True)
    if content is None:
        (d / name).rename(out)
    else:
        (d / name).unlink()
        out.write_bytes(content)
    (d / name).symlink_to(out)
    return out


_WATCH: list[set[str]] = []


def _audit(event, args):
    if event == "open" and _WATCH and isinstance(args[0], (str, bytes)):
        _WATCH[-1].add(os.path.realpath(os.fsdecode(args[0])))


sys.addaudithook(_audit)


def _assert_refused_unread(d, out, variant=None):
    """All three entry points refuse ``d`` without opening ``out``."""
    _WATCH.append(set())
    try:
        assert not is_mlx_checkpoint(d, variant)
        for load in (MLXAdapter, resolve_adapter):  # resolve_adapter must not fall back to another adapter
            with pytest.raises(ValueError, match="escapes checkpoint root"):
                load(d, variant=variant)
    finally:
        opened = _WATCH.pop()
    assert str(out.resolve()) not in opened


@pytest.mark.parametrize("name,indexed", [
    ("model.safetensors", False), ("model.safetensors", True), ("config.json", False), ("config.json", True),
    ("model.safetensors.index.json", True)])
def test_symlink_out_of_the_checkpoint_is_refused(tmp_path, name, indexed):
    d = tmp_path / "ckpt"
    d.mkdir()
    _ckpt(d)
    if indexed:
        _add_index(d)
    _assert_refused_unread(d, _link_out(d, name))


@pytest.mark.parametrize("name", ["model.safetensors", "config.json", "model.safetensors.index.json"])
@pytest.mark.parametrize("content", [b"{}", b"not a checkpoint file", b"GGUF" + bytes(64)])
def test_symlink_to_an_outside_non_mlx_file_is_refused(tmp_path, name, content):
    """What the outside file holds makes no difference: it is refused before it is read."""
    d = tmp_path / "ckpt"
    d.mkdir()
    _ckpt(d)
    _add_index(d)
    _assert_refused_unread(d, _link_out(d, name, content))


def test_outside_plain_hf_shard_or_config_does_not_reach_the_hf_adapter(tmp_path):
    from quant.kl_eval.loaders import HFQuantAdapter
    d = tmp_path / "ckpt"
    d.mkdir()
    save_file({"model.norm.weight": torch.ones(8)}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({"model_type": "tiny"}))
    assert isinstance(resolve_adapter(d), HFQuantAdapter)
    for name in ("model.safetensors", "config.json"):
        out = _link_out(d, name)
        _assert_refused_unread(d, out)
        (d / name).unlink()
        out.rename(d / name)
    _add_index(d)
    _link_out(d, "model.safetensors.index.json")
    assert isinstance(resolve_adapter(d), HFQuantAdapter)  # only the index may be outside
    _assert_refused_unread(d, _link_out(d, "model.safetensors"))


def test_gguf_variant_ignores_an_outside_config(tmp_path):
    from quant.kl_eval.loaders.mlx_adapter import refuse_outside_links
    d = tmp_path / "ckpt"
    d.mkdir()
    _ckpt(d)
    (d / "m.gguf").write_bytes(b"GGUF")
    _link_out(d, "config.json")
    refuse_outside_links(d, "m.gguf")
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        refuse_outside_links(d)


def test_outside_index_is_refused_with_the_config_next_to_the_shards(tmp_path):
    d = tmp_path / "ckpt"
    (d / "weights").mkdir(parents=True)
    _ckpt(d / "weights")
    _add_index(d, "weights/model.safetensors", "model.safetensors.index.json")
    assert isinstance(resolve_adapter(d), MLXAdapter)
    _assert_refused_unread(d, _link_out(d, "model.safetensors.index.json"))


def test_outside_link_is_refused_next_to_an_unreadable_config(tmp_path):
    d = tmp_path / "ckpt"
    (d / "Q4").mkdir(parents=True)
    _ckpt(d / "Q4")
    (d / "Q4" / "config.json").write_text("{not json")
    _assert_refused_unread(d, _link_out(d, "Q4/model.safetensors"), "Q4")


def test_index_variant_is_checked_as_select_safetensors_picks_it(tmp_path):
    """Variant names match without case, so the checked index must be the one that is read."""
    d = tmp_path / "ckpt"
    d.mkdir()
    _ckpt(d)
    for n in ("Q4", "x-Q4"):
        (d / f"{n}.safetensors").write_bytes((d / "model.safetensors").read_bytes())
        _add_index(d, f"{n}.safetensors")
    (d / "model.safetensors").unlink()
    variant = "q4.safetensors.index"  # a substring of both names, an exact stem only without case
    assert MLXAdapter(d, variant=variant).list_tensors()
    _assert_refused_unread(d, _link_out(d, "Q4.safetensors.index.json"), variant)


def test_hf_cache_snapshot_symlinks_are_accepted(tmp_path):
    repo = tmp_path / "models--org--m"
    snap, blobs = repo / "snapshots" / "abc", repo / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir()
    _ckpt(snap)
    _add_index(snap)
    for i, f in enumerate(sorted(snap.iterdir())):
        f.rename(blobs / str(i))
        f.symlink_to(blobs / str(i))
    assert is_mlx_checkpoint(snap) and MLXAdapter(snap).list_tensors()


def test_subfolder_variant_uses_its_own_config(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _ckpt(a)
    want = MLXAdapter(a)
    (a / "model.safetensors").rename(b / "b.safetensors")
    (a / "config.json").rename(b / "config.json")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tiny"}))  # no MLX block at the root
    assert is_mlx_checkpoint(tmp_path, "b")
    got = MLXAdapter(tmp_path, variant="b")
    assert got.list_tensors() == want.list_tensors()
    assert all(got.tensor_bits(k) == want.tensor_bits(k) for k in got.list_tensors())
