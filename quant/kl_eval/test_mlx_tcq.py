"""TCQ (trellis) decoder tests: a literal per-lane transcription of the Metal decoder vs the vectorized one,
the dense-weight algebra vs the layer's forward formula, and MLXAdapter on a tiny TCQ checkpoint."""
import json

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from quant.kl_eval.loaders import MLXAdapter, resolve_adapter
from quant.kl_eval.loaders.mlx_tcq import PAIR1, TILE_SCALE, tcq_weight, trellis_dense

M32 = 0xFFFFFFFF


def _h2(u):  # uint32 -> (lo, hi) fp16, like as_type<half2>
    return np.array([u & 0xFFFF], np.uint16).view(np.float16)[0], np.array([u >> 16], np.uint16).view(np.float16)[0]


def _lane_ref(w, l, n):
    """stq_lane<N>() from the Metal header, transcribed per lane (both code paths)."""
    mult, rot, m0, m1 = PAIR1[n]; nw = n // 2; v = []
    for j in range(4):
        if 6 * n <= 256:
            end = ((8 * l + 8) * n) >> 4; last = (end - 1) // 32; prev = last - 1 if last else nw - 1
            sh = 32 * (last + 1) - end; f = (((int(w[prev]) << 32) | int(w[last])) >> sh) & M32
            st = (f >> (end - (((8 * l + 2 * j + 2) * n) >> 4))) & 0xFFFF
        else:
            end = ((8 * l + 2 * j + 2) * n) >> 4; last = (end - 1) // 32; prev = last - 1 if last else nw - 1
            sh = 32 * (last + 1) - end
            f = ((int(w[last]) >> sh) | (int(w[prev]) << (32 - sh))) & M32 if sh else int(w[last])
            st = f & 0xFFFF
        p = (st * mult) & M32; r = ((p << rot) | (p >> (32 - rot))) & M32
        a0, a1 = _h2(p & m0); b0, b1 = _h2(r & m1)
        v.append((np.float16(a0 + a1), np.float16(b0 + b1)))
    return v


def _dense_ref(t, n):
    """dense() kernel: [OP, IT, 2, n/2] -> [IT*16, OP*32]."""
    op, it = t.shape[:2]; L = op * 32; out = np.zeros((it * 16, L), np.float32)
    for o in range(op):
        for i in range(it):
            for p in range(2):
                for l in range(32):
                    r, c = (l % 4) * 2, l // 4
                    for j, (x, y) in enumerate(_lane_ref(t[o, i, p], l, n)):
                        row, col = i * 16 + r + (j % 2) * 8, o * 32 + p * 16 + c + (j // 2) * 8
                        out[row, col] = np.float16(x * np.float16(TILE_SCALE))
                        out[row + 1, col] = np.float16(y * np.float16(TILE_SCALE))
    return out


@pytest.mark.parametrize("n", [24, 32, 40, 48, 64])
def test_trellis_dense_matches_lane_transcription(n):
    rng = np.random.default_rng(n)
    t = rng.integers(0, 2**32, size=(2, 3, 2, n // 2), dtype=np.uint64).astype(np.uint32)
    assert np.array_equal(trellis_dense(t, n), _dense_ref(t, n))


def _had(n):
    h = np.ones((1, 1))
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return np.kron(np.eye(n // 128), h / np.sqrt(128))


def test_codes_are_finite_and_bounded():
    """The PAIR1 masks clear the high fp16 exponent bits, so every code is a small finite number."""
    rng = np.random.default_rng(0)
    for n in sorted(PAIR1):
        C = trellis_dense(rng.integers(0, 2**32, size=(1, 2, 2, n // 2), dtype=np.uint64).astype(np.uint32), n)
        assert np.isfinite(C).all() and np.abs(C).max() < 64


def test_weight_equals_forward_formula():
    """y = H(H(x*suh) @ C) * svh (the layer) must equal x @ W.T with W from tcq_weight."""
    rng = np.random.default_rng(3)
    t = rng.integers(0, 2**32, size=(8, 16, 2, 20), dtype=np.uint64).astype(np.uint32)   # out 256, in 256
    suh = (rng.choice([-1, 1], 256) * rng.uniform(.5, 1.5, 256)).astype(np.float16)
    svh = (rng.choice([-1, 1], 256) * rng.uniform(.5, 1.5, 256)).astype(np.float16)
    x = rng.normal(size=(5, 256))
    H = _had(256)
    C = trellis_dense(t, 40).astype(np.float64)
    y_layer = (((x * suh.astype(np.float64)) @ H) @ C) @ H * svh.astype(np.float64)
    W = tcq_weight(t, suh, svh, dtype=torch.float32).double().numpy()
    assert np.allclose(x @ W.T, y_layer, rtol=1e-4, atol=1e-5 * np.abs(y_layer).max())
    assert tuple(tcq_weight(t, suh, svh, shape=(200, 250)).shape) == (200, 250)


def test_adapter_reads_tcq_checkpoint(tmp_path):
    rng = np.random.default_rng(7)
    mod = "language_model.model.layers.0.mlp.down_proj"
    t = rng.integers(0, 2**32, size=(4, 8, 2, 16), dtype=np.uint64).astype(np.uint32)   # out 128, in 128, n 32
    suh = rng.choice([-1.0, 1.0], 128).astype(np.float32); svh = (rng.uniform(.5, 1, 128) * 1e-3).astype(np.float32)
    norm = rng.normal(size=(128,)).astype(np.float32)
    head = {"lm_head.weight": np.zeros((8, 12), np.uint32), "lm_head.scales": np.ones((8, 2), np.float32),
            "lm_head.biases": np.zeros((8, 2), np.float32)}  # one 3-bit affine tensor, as in the real repos
    save_file({f"{mod}.trellis": t, f"{mod}.suh": suh, f"{mod}.svh": svh,
               "language_model.model.norm.weight": norm, **head}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "x", "trellis": {mod: 32},
                                                      "quantization": {"bits": 3, "group_size": 64}}))
    ad = resolve_adapter(str(tmp_path))
    assert isinstance(ad, MLXAdapter)
    name = f"{mod}.weight"
    assert ad.tensor_kind(name) == "tcq" and ad.tensor_bits(name) == (2.0, 0)
    assert ad.spec.extra["bits_histogram"] == {"affine3g64": 1, "tcq2": 1}
    W = ad.load_tensor(name, dtype=torch.float32)
    assert torch.equal(W, tcq_weight(t, suh, svh, n=32, dtype=torch.float32))
    assert torch.allclose(ad.load_tensor("language_model.model.norm.weight", dtype=torch.float32), torch.from_numpy(norm))
    ad2 = MLXAdapter(tmp_path, tcq_shapes={name: (100, 128)})
    assert tuple(ad2.load_tensor(name).shape) == (100, 128)


# One 16x32 tile of a published 2-bit TCQ checkpoint (layer 0 k_proj, n = 32), with the sha256 of the float16
# codes that the Metal decoder shipped in the model repo produced for it on an M5 Max. This checks the decoder
# (constants, bit order, tile layout) against an independent implementation, not against itself.
_METAL_TILE_WORDS = [
    0x72EDA024, 0x0E9D7E42, 0x46BFD5C1, 0x5A9685AE, 0x9E3AC041, 0x5B185DC7, 0x51EC7CCE, 0x68616BD2,
    0x04A82F07, 0x5A78A21A, 0x6EAAF697, 0xA114317A, 0xBA152E4E, 0xBADBED6D, 0x3396AED3, 0x8D010E47,
    0xE28EA612, 0x37799F72, 0x122B381A, 0x3F9530D3, 0x528CD6F9, 0xB71A933A, 0xE10213FA, 0x8215892E,
    0x503D285D, 0xD8112CE6, 0xFA13A745, 0x6DFE5A81, 0xE261F97B, 0x12B579E4, 0x9BDF4512, 0x16355516]
_METAL_TILE_SHA256 = "d52fc675466284e38eac5d34c7a050893020003e4b54dfccd98a404211d9aa2b"


def test_matches_metal_decoder_on_real_tile():
    import hashlib
    assert PAIR1[32] == (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03)   # literal copy, not read from the module
    t = np.array(_METAL_TILE_WORDS, np.uint32).reshape(1, 1, 2, 16)
    C = trellis_dense(t, 32).astype(np.float16)
    assert C.shape == (16, 32)
    assert hashlib.sha256(C.tobytes()).hexdigest() == _METAL_TILE_SHA256


def _tcq_ckpt(tmp_path, *, trellis_cfg=True, scale_dtype=torch.float32):
    from safetensors.torch import save_file as save_pt
    rng = np.random.default_rng(3)
    mod = "model.layers.0.mlp.down_proj"
    t = rng.integers(0, 2**32, size=(4, 8, 2, 16), dtype=np.uint64).astype(np.uint32)
    suh = torch.from_numpy(rng.choice([-1.0, 1.0], 128).astype(np.float32))
    svh = torch.from_numpy((rng.uniform(.5, 1, 128) * 1e-3).astype(np.float32))
    tensors = {f"{mod}.trellis": torch.from_numpy(t.view(np.int32)),
               f"{mod}.suh": suh.to(scale_dtype), f"{mod}.svh": svh.to(scale_dtype),
               "lm_head.weight": torch.zeros((8, 12), dtype=torch.int32),
               "lm_head.scales": torch.ones((8, 2)), "lm_head.biases": torch.zeros((8, 2))}
    save_pt(tensors, str(tmp_path / "model.safetensors"))
    cfg = {"model_type": "x", "quantization": {"bits": 3, "group_size": 64}}
    if trellis_cfg:
        cfg["trellis"] = {mod: 32}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return mod, t, suh, svh


def test_bf16_rotation_vectors_are_read(tmp_path):
    mod, t, suh, svh = _tcq_ckpt(tmp_path, scale_dtype=torch.bfloat16)
    W = MLXAdapter(tmp_path).load_tensor(f"{mod}.weight", dtype=torch.float32)
    ref = tcq_weight(t, suh.to(torch.bfloat16).float(), svh.to(torch.bfloat16).float(), n=32, dtype=torch.float32)
    assert torch.equal(W, ref)


def test_tcq_module_missing_from_trellis_config_is_refused(tmp_path):
    _tcq_ckpt(tmp_path, trellis_cfg=False)
    with pytest.raises(RuntimeError, match="not listed"):
        MLXAdapter(tmp_path)


def test_unknown_tcq_shapes_key_is_refused(tmp_path):
    mod, *_ = _tcq_ckpt(tmp_path)
    with pytest.raises(ValueError, match="not TCQ modules"):
        MLXAdapter(tmp_path, tcq_shapes={"model.layers.0.mlp.up_proj.weight": (100, 128)})
    with pytest.raises(ValueError, match="exceeds"):
        MLXAdapter(tmp_path, tcq_shapes={f"{mod}.weight": (200, 128)}).load_tensor(f"{mod}.weight")


def test_non_integer_trellis_codes_are_refused():
    with pytest.raises(TypeError, match="uint32"):
        tcq_weight(np.zeros((4, 8, 2, 16), np.float32), np.ones(128), np.ones(128), n=32)


def _drop_module(tmp_path, suffixes):
    from safetensors.torch import load_file, save_file as save_pt
    path = str(tmp_path / "model.safetensors")
    save_pt({k: v for k, v in load_file(path).items() if not k.endswith(suffixes)}, path)


@pytest.mark.parametrize("suffixes", [(".trellis", ".suh", ".svh"), (".trellis",)])
def test_listed_tcq_module_without_tensors_is_refused(tmp_path, suffixes):
    mod, *_ = _tcq_ckpt(tmp_path)
    _drop_module(tmp_path, suffixes)
    with pytest.raises(RuntimeError, match=f"no .trellis tensor.*{mod}"):
        MLXAdapter(tmp_path)


def _padded_ckpt(tmp_path, out_pad, in_pad):
    from safetensors.torch import save_file as save_pt
    mod = "model.layers.0.mlp.down_proj"
    t = np.random.default_rng(5).integers(0, 2**32, size=(out_pad // 32, in_pad // 16, 2, 16), dtype=np.uint64)
    save_pt({f"{mod}.trellis": torch.from_numpy(t.astype(np.uint32).view(np.int32)),
             f"{mod}.suh": torch.ones(in_pad, dtype=torch.float16), f"{mod}.svh": torch.ones(out_pad, dtype=torch.float16),
             "lm_head.weight": torch.zeros((8, 12), dtype=torch.int32),
             "lm_head.scales": torch.ones((8, 2)), "lm_head.biases": torch.zeros((8, 2))},
            str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "x", "trellis": {mod: 32},
                                                      "quantization": {"bits": 3, "group_size": 64}}))
    return f"{mod}.weight"


@pytest.mark.parametrize("true,stored,bpw", [((130, 130), (256, 256), 8.2405), ((130, 300), (256, 384), 5.3038)])
def test_padded_module_reports_true_params_and_bpw(tmp_path, true, stored, bpw):
    """2-bit codes: the padding costs bytes but is not parameters."""
    name = _padded_ckpt(tmp_path, *stored)
    padded, cropped = resolve_adapter(tmp_path), resolve_adapter(tmp_path, tcq_shapes={name: true})
    assert tuple(padded.load_tensor(name).shape) == stored
    assert torch.equal(cropped.load_tensor(name), padded.load_tensor(name)[:true[0], :true[1]])
    nbytes = stored[0] * stored[1] // 4 + 2 * sum(stored)
    for ad, params, want in ((padded, stored[0] * stored[1], 8 * nbytes / (stored[0] * stored[1])),
                             (cropped, true[0] * true[1], bpw)):
        rep = ad.autopsy()
        assert rep["modules"]["dense_mlp"]["bytes"] == nbytes and rep["modules"]["dense_mlp"]["params"] == params
        assert rep["modules"]["dense_mlp"]["bpw"] == rep["per_layer"]["L0"]["dense_mlp"]["bpw"] == round(want, 4)
    a, b = padded.autopsy(), cropped.autopsy()
    assert a["total_params"] - b["total_params"] == stored[0] * stored[1] - true[0] * true[1]
    assert a["active_weight_bytes"] == b["active_weight_bytes"] and a["disk_bytes"] == b["disk_bytes"]


@pytest.mark.parametrize("shape", [(300, 130), (100, 300), (130, 385), (0, 300), (-1, 300), (300,)])
def test_invalid_tcq_shape_is_refused_when_opening(tmp_path, shape):
    name = _padded_ckpt(tmp_path, 256, 384)
    with pytest.raises(ValueError, match="does not pad to"):
        MLXAdapter(tmp_path, tcq_shapes={name: shape})


def test_resolve_adapter_refuses_tcq_shapes_it_cannot_use(tmp_path):
    from safetensors.torch import save_file as save_pt
    shapes = {"model.norm.weight": (4, 4)}
    with pytest.raises(ValueError, match="only to local MLX.*remote"):
        resolve_adapter("a/b", is_hf_repo=True, tcq_shapes=shapes)
    save_pt({"model.norm.weight": torch.ones(8)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "x"}))
    with pytest.raises(ValueError, match="only to local MLX.*other safetensors"):
        resolve_adapter(tmp_path, tcq_shapes=shapes)


def test_resolve_adapter_keeps_the_real_error_with_tcq_shapes(tmp_path):
    name = _padded_ckpt(tmp_path, 256, 384)
    path = tmp_path / "model.safetensors"
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(ValueError, match="Truncated"):
        resolve_adapter(tmp_path, tcq_shapes={name: (130, 300)})
