# SPDX-License-Identifier: Apache-2.0
"""Self-contained tests for UTQAdapter (utq.v1 decoders, routing, autopsy, and fail-closed guards)."""
from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file as save_np
from safetensors.torch import save_file

from quant.kl_eval.loaders import (
    EXL3Adapter,
    HFQuantAdapter,
    MLXAdapter,
    UTQAdapter,
    build_utq_signed_i8_lut,
    dequant_utq_fp8_passthrough,
    dequant_utq_int8_gs64,
    dequant_utq_nf4_gs64,
    dequant_utq_trellis,
    dequant_utq_trellis_flat,
    is_utq_checkpoint,
    resolve_adapter,
)
from quant.kl_eval.loaders.utq_adapter import UTQ_CB_SPECS

# Compact zlib+base64 golden utq.v1 conformance shards (Apache-2.0, swbiggart/utq).
_GOLDEN_VECTORS_ZB64: dict[str, str] = {
    "pair_cb0_r02": (
        "eNrt0GtQVGUYB/AIsVCsCDQFTTioJLuz7nJZNmJfLgmsxqVilJTL6bB7gIVddjnnLLLuIAvISNxjgmCVawhO3CQwU1R0QCp1QIUa"
        "nGwgLIccrpPcEqRdZjSN+ti35/ftfZ/n+b/PvHMeLyzTYDguJxlCQjAEjmNuGowWx5ByAk8kKVqqiMfcMBWTwEnkYWwsSkHJCWbl"
        "zTO9hku5NB6nSEJCUv8sqGS4WBFPGyK4SXxvgcvbPs679YVIKYMrKP2AviCjI3FKGh+tvxYrJGSkQhGHywklHksv52jCMCWliA3D"
        "3LjJhknlITzJ8d8bHJOfzZBKDK8+HdEfHPUHikxQSSlSgkeRBKOiSPpJTGjY003CMLY+kxDH6dt4hlVVTo44LY2Op5crFMGQOE/J"
        "DcPCsWT28uMchiJlMilt+E4Jo1aS+sB9Tob36BjCcArlsXl8tiCcjS3/uyIqiiYZfXsol+3Ccwx/EkOLCRn5XIrvcylOjisT9PNs"
        "vjP37wzDov+9iPPKBP00m+/CD09OtgEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA8H9TdzRVHx2W3rYwe+i2"
        "Hzty8uL0A4+59vaNs4GWtQ9wM7XXK7ZNDYV2NdbjavNLN2ynTdaJtlfquqxTcmstb1+oTzTl/2bT76dJszNftbSja/hwwLqbj0SB"
        "t1xfKhNtPv91xOSt/fzVC1W8JlaRVWPeqdhdRRuGSicTw7Lyyx6erR4rkZcWtE5u87K2cdLt2TCz6fPLP4vUV0ranLVvNI8QWUbe"
        "qwjjofv+Vyuz3/Gsqo34Zt51e9flzzzrFjoqpnYsUIUu9jt7qweZHtTybp2LrNvuowT5qRTdyPiXEvuM6e8OenbunrL4tufEgonR"
        "exPlIZwFFnFm/RcfFrDWZDZ/EkF713Nczk1pvLomrHKDBeqc4l8w1iLrwkHBomCL69bT9g70LnVqZn/WqB/fP7T61yuP6fKXfdZq"
        "sSFjB+sOcqH9dUGCaM+cn9by5LYGcYBJa1Sw81Junx83c9Bu1i+5dOTPUgulOcHrdq/zZeIOpFf0bOVE/1BTMM3leil6M6oKhgUO"
        "RneGgxok46/N0ffX3OWrTb23VGicBooma0IqKKtrbe69VWW+uhyrnFKN5Q2qfGn2Y3I4YEJ7mjk2+Dtn4KvG7kvSls1mbdf7j6cb"
        "P+pbHYyHNuZNzrxlI8mLznDX6jrP3uOhi2/erTruk90XVBxvcWDfdKdy+ubRnV0Tn149k1b8h8KHxULzP84J2S1JaExbifLvqdDj"
        "mb3I44MB4aHaAvR+oDGa588LR8aikVuLDeqQrUVGh1PRNXIvYpfUI/FoM0q//iJSFxWi83nnhEGiE6isPh2FuCsRsstGzhItsj9S"
        "h5Q6O5RarUNT/kK0eOd7YYxpGnpVlI82qdxsa35KqW2lmPWJG4+N/gVBoqyO"
    ),
    "pair_cb0_r04": (
        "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"
    ),
    "pair_cb2_r08": (
        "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"
    ),
}
_GOLDEN_F32_SHA256: dict[str, str] = {
    "pair_cb0_r02": "a1937c4cb925368505e0b94f27bfb098eb51a4d38e9b1ba5e5f5cbc0dfbcf03b",
    "pair_cb0_r04": "3580dcab14c54151741d204bec7d5b85deeb4bcde174e1d6bb53997c4ae4bba0",
    "pair_cb2_r08": "fce673018fdadaac7d5be82be95b1537106cff4ffcf3183e38ecb08689fd38f5",
}


def _meta(**overrides) -> dict[str, str]:
    m = {
        "schema_version": "utq.v1", "format": "utq.v1", "min_reader_version": "1",
        "mul_const": "0x6B859E4D", "bit_order": "lsb_ring", "tile_shape": "32x8",
        "hadamard_block": "128", "rot_out": "false", "tail_bite": "true",
        "signs_dtype": "packed_1bit_u32", "scale_factor": "128.0",
    }
    m.update(overrides)
    return m


def _cfg(**overrides) -> dict:
    c = {
        "schema_version": "utq.v1", "format": "utq.v1", "min_reader_version": 1,
        "required_features": ["lsb_ring", "packed_1bit_u32_signs"],
        "mul_const": "0x6B859E4D", "bit_order": "lsb_ring", "tile_shape": "32x8",
        "hadamard_block": 128, "rot_out": False, "tail_bite": True,
        "signs_dtype": "packed_1bit_u32", "scale_factor": 128.0,
        "tensors": {"proj": {"shard": "model.safetensors"}},
    }
    c.update(overrides)
    return c


def _dense_trellis(
    rng: np.random.Generator, n_rt: int, n_cb: int, rx2: int, pfx: str, *, experts: int | None = None
) -> dict[str, np.ndarray]:
    t_sh = (experts, n_rt, n_cb, 4 * rx2) if experts is not None else (n_rt, n_cb, 4 * rx2)
    s_sh = (experts, n_rt * 32) if experts is not None else (n_rt * 32,)
    return {
        f"{pfx}.trellis": rng.integers(0, 2**32, size=t_sh, dtype=np.uint32),
        f"{pfx}.scales": rng.random(s_sh, dtype=np.float32) * 0.05 + 0.01,
        f"{pfx}.signs": rng.integers(0, 2**32, size=(n_cb * 8 // 32,), dtype=np.uint32),
    }


def _ragged_tensors(
    rng: np.random.Generator, pfx: str, eb_dt=np.uint8, ec_dt=np.uint8, *, n_rt: int = 1, n_cb: int = 16
) -> dict[str, np.ndarray]:
    e0 = rng.integers(0, 2**32, size=(n_rt * n_cb * 8,), dtype=np.uint32)
    e1 = rng.integers(0, 2**32, size=(n_rt * n_cb * 32,), dtype=np.uint32)
    return {
        f"{pfx}.trellis_flat": np.concatenate([e0, e1]),
        f"{pfx}.scales": rng.random((2, n_rt * 32), dtype=np.float32) * 0.05 + 0.01,
        f"{pfx}.signs": rng.integers(0, 2**32, size=(n_cb * 8 // 32,), dtype=np.uint32),
        f"{pfx}.expert_bpw_x2": np.array([2, 8], dtype=eb_dt),
        f"{pfx}.expert_codebook_id": np.array([0, 2], dtype=ec_dt),
    }


def test_lut_sha256_pins():
    for cb_id, (_, _, _, expected_sha) in UTQ_CB_SPECS.items():
        assert hashlib.sha256(build_utq_signed_i8_lut(cb_id)).hexdigest() == expected_sha


@pytest.mark.parametrize("name", sorted(_GOLDEN_VECTORS_ZB64))
def test_golden_conformance_vectors(tmp_path: Path, name: str):
    (tmp_path / f"{name}.safetensors").write_bytes(zlib.decompress(base64.b64decode(_GOLDEN_VECTORS_ZB64[name])))
    assert is_utq_checkpoint(tmp_path)
    adapter = resolve_adapter(tmp_path)
    assert isinstance(adapter, UTQAdapter) and adapter.format_name == "utq"
    assert adapter.list_tensors() == ["proj.weight"]
    got = adapter.load_tensor("proj.weight", dtype=torch.float32).numpy()
    assert got.shape == (32, 128)
    assert hashlib.sha256(np.ascontiguousarray(got, dtype="<f4").tobytes()).hexdigest() == _GOLDEN_F32_SHA256[name]


def test_mixed_checkpoint_all_tensor_kinds(tmp_path: Path):
    rng = np.random.default_rng(7)
    dense_pfx, up_pfx = "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"
    moe_pfx, rag_pfx = "model.layers.0.mlp.experts.down_proj", "model.layers.1.mlp.experts.gate_proj"
    utq = _dense_trellis(rng, 1, 16, 5, dense_pfx)
    utq[f"{up_pfx}.trellis"] = rng.integers(0, 2**32, size=(1, 16, 20), dtype=np.uint32)
    utq[f"{up_pfx}.scales"] = rng.random((32,), dtype=np.float32) * 0.05 + 0.01
    utq[f"{moe_pfx}.trellis"] = rng.integers(0, 2**32, size=(2, 1, 16, 12), dtype=np.uint32)
    utq[f"{moe_pfx}.scales"] = rng.random((2, 32), dtype=np.float32) * 0.05 + 0.01
    utq[f"{moe_pfx}.signs"] = rng.integers(0, 2**32, size=(4,), dtype=np.uint32)
    rag = _ragged_tensors(rng, rag_pfx)
    utq.update(rag)
    save_np(utq, str(tmp_path / "model-utq-L000.safetensors"), metadata=_meta(
        codebook_map_json=json.dumps({dense_pfx: 0, up_pfx: 0, moe_pfx: 0}),
        bpw_x2_map_json=json.dumps({dense_pfx: 5, up_pfx: 5, moe_pfx: 3}),
        signs_alias_json=json.dumps({up_pfx: f"{dense_pfx}.signs"}),
        orig_shapes_json=json.dumps({dense_pfx: [29, 115]}),
        required_features_json=json.dumps(["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw"]),
    ))

    w_i8 = torch.from_numpy(rng.integers(-127, 128, size=(4, 128), dtype=np.int8))
    s_i8 = torch.from_numpy((rng.random((4, 2), dtype=np.float32) * 0.1 + 0.01).astype(np.float16))
    ple_nf4 = torch.from_numpy(rng.integers(0, 256, size=(8, 64), dtype=np.uint8))
    ple_s = torch.from_numpy((rng.random((8, 2), dtype=np.float32) * 0.2 + 0.01).astype(np.float16))
    mtp_nf4 = torch.from_numpy(rng.integers(0, 256, size=(4, 64), dtype=np.uint8))
    mtp_s = torch.from_numpy((rng.random((4, 2), dtype=np.float32) * 0.2 + 0.01).astype(np.float16))
    fp8_w = torch.from_numpy(rng.normal(size=(4, 64)).astype(np.float32)).to(torch.float8_e4m3fn)
    fp8_s = torch.tensor([0.25], dtype=torch.bfloat16)
    t_i64 = torch.tensor([0, 64_073_160_585], dtype=torch.int64)
    t_bool = torch.tensor([True, False])
    t_bf16 = torch.ones((64,), dtype=torch.bfloat16)
    save_file({
        "model.layers.0.linear_attn.out_proj.weight": w_i8,
        "model.layers.0.linear_attn.out_proj.weight_scale": s_i8,
        "model.language_model.per_layer_ngram_embedding.weight": ple_nf4,
        "model.language_model.per_layer_ngram_embedding.weight_scale": ple_s,
        "mtp.fc.weight": mtp_nf4, "mtp.fc.weight_scale": mtp_s,
        "model.ple.ngram_embedding.shard_0.weight": fp8_w,
        "model.ple.ngram_embedding.weight_scale": fp8_s,
        "meta.offsets": t_i64, "meta.mask": t_bool, "model.norm.weight": t_bf16,
    }, str(tmp_path / "model-aux.safetensors"))
    (tmp_path / "utq_config.json").write_text(json.dumps(_cfg(
        required_features=[
            "lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw",
            "int8_gs64", "nf4_ple_gs64", "nf4_mtp_gs64",
        ],
        tensors={
            dense_pfx: {"shard": "model-utq-L000.safetensors", "orig_shape": [29, 115]},
            up_pfx: {"shard": "model-utq-L000.safetensors", "signs_alias": f"{dense_pfx}.signs"},
            moe_pfx: {"shard": "model-utq-L000.safetensors"},
            rag_pfx: {"shard": "model-utq-L000.safetensors", "per_expert": True, "bpw_x2_set": [2, 8], "codebook_id_set": [0, 2]},
        },
        passthrough_shards=["model-aux.safetensors"],
    )))

    ad = resolve_adapter(tmp_path)
    assert isinstance(ad, UTQAdapter)
    ex = ad.spec.extra
    assert (
        ex["n_trellis_tensors"], ex["n_ragged_tensors"], ex["n_int8_gs64"], ex["n_nf4_gs64"], ex["n_fp8_ple"]
    ) == (3, 1, 1, 2, 1)
    assert ad.load_tensor(f"{dense_pfx}.weight").shape == (29, 115)
    assert ad.load_tensor(f"{moe_pfx}.weight").shape == (2, 32, 128)
    got_rag = ad.load_tensor(f"{rag_pfx}.weight", dtype=torch.float32)
    ref_e0 = dequant_utq_trellis(
        rag[f"{rag_pfx}.trellis_flat"][:128].reshape(1, 16, 8),
        rag[f"{rag_pfx}.scales"][0], rag[f"{rag_pfx}.signs"], 0, dtype=torch.float32,
    )
    ref_e1 = dequant_utq_trellis(
        rag[f"{rag_pfx}.trellis_flat"][128:].reshape(1, 16, 32),
        rag[f"{rag_pfx}.scales"][1], rag[f"{rag_pfx}.signs"], 2, dtype=torch.float32,
    )
    assert torch.equal(got_rag, torch.stack([ref_e0, ref_e1], dim=0))
    assert torch.equal(
        ad.load_tensor("model.layers.0.linear_attn.out_proj.weight", dtype=torch.float32),
        dequant_utq_int8_gs64(w_i8, s_i8, dtype=torch.float32),
    )
    assert torch.equal(
        ad.load_tensor("model.language_model.per_layer_ngram_embedding.weight", dtype=torch.float32),
        dequant_utq_nf4_gs64(ple_nf4, ple_s, dtype=torch.float32),
    )
    assert torch.equal(
        ad.load_tensor("mtp.fc.weight", dtype=torch.float32),
        dequant_utq_nf4_gs64(mtp_nf4, mtp_s, dtype=torch.float32),
    )
    assert torch.equal(
        ad.load_tensor("model.ple.ngram_embedding.shard_0.weight", dtype=torch.float32),
        fp8_w.float() * fp8_s.float(),
    )
    got_i64 = ad.load_tensor("meta.offsets", dtype=torch.bfloat16)
    assert got_i64.dtype == torch.int64 and torch.equal(got_i64, t_i64)
    got_bool = ad.load_tensor("meta.mask", dtype=torch.bfloat16)
    assert got_bool.dtype == torch.bool and torch.equal(got_bool, t_bool)
    assert torch.equal(ad.load_tensor("model.norm.weight"), t_bf16)


def test_all_ragged_shard_omitting_codebook_fields(tmp_path: Path):
    """Per utq.v1 spec/extensions.md, all-flat shards omit scalar/map codebook and bpw_x2 fields."""
    rng = np.random.default_rng(71)
    pfx = "model.language_model.layers.0.mlp.experts.down_proj"
    save_np(_ragged_tensors(rng, pfx), str(tmp_path / "model-utq-L000.safetensors"), metadata=_meta(
        required_features_json=json.dumps(["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw", "rate_1p0"])
    ))
    ad = UTQAdapter(tmp_path)
    assert ad.spec.extra["n_ragged_tensors"] == 1
    assert ad.load_tensor(f"{pfx}.weight", dtype=torch.float32).shape == (2, 32, 128)


def test_moe_fused_gate_up_and_down_aliases(tmp_path: Path):
    rng = np.random.default_rng(37)
    l0, l1 = "model.language_model.layers.0.mlp.experts", "model.language_model.layers.1.mlp.experts"
    tensors: dict[str, np.ndarray] = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        n_rt = 4 if proj == "down_proj" else 1
        pfx = f"{l0}.{proj}"
        tensors[f"{pfx}.trellis"] = rng.integers(0, 2**32, size=(2, n_rt, 16, 16), dtype=np.uint32)
        tensors[f"{pfx}.scales"] = rng.random((2, n_rt * 32), dtype=np.float32) * 0.05 + 0.01
        tensors[f"{pfx}.signs"] = rng.integers(0, 2**32, size=(4,), dtype=np.uint32)
        tensors.update(_ragged_tensors(rng, f"{l1}.{proj}", n_rt=n_rt))
    orig_shapes = {f"{l0}.down_proj": [2, 128, 32], f"{l1}.down_proj": [2, 128, 32]}
    save_np(tensors, str(tmp_path / "model-utq.safetensors"), metadata=_meta(
        codebook_map_json=json.dumps({f"{l0}.{p}": 0 for p in ("gate_proj", "up_proj", "down_proj")}),
        bpw_x2_map_json=json.dumps({f"{l0}.{p}": 4 for p in ("gate_proj", "up_proj", "down_proj")}),
        orig_shapes_json=json.dumps(orig_shapes),
        required_features_json=json.dumps(["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw"]),
    ))
    fused = UTQAdapter(tmp_path, fuse_moe_experts=True)
    assert fused.list_tensors() == sorted(
        [f"{l0}.down_proj", f"{l0}.gate_up_proj", f"{l1}.down_proj", f"{l1}.gate_up_proj"]
    )
    for lp in (l0, l1):
        g, u, d = (
            fused.load_tensor(f"{lp}.{p}.weight", dtype=torch.float32)
            for p in ("gate_proj", "up_proj", "down_proj")
        )
        assert torch.equal(fused.load_tensor(f"{lp}.gate_up_proj", dtype=torch.float32), torch.cat([g, u], dim=1))
        assert torch.equal(fused.load_tensor(f"{lp}.down_proj", dtype=torch.float32), d)

    for label, bad in (
        ("fused_and_split", {
            "model.layers.0.mlp.experts.gate_proj.weight": torch.zeros((2, 16, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.gate_up_proj.weight": torch.zeros((2, 32, 128), dtype=torch.bfloat16),
        }),
        ("unequal_gu", {
            "model.layers.0.mlp.experts.gate_proj.weight": torch.zeros((2, 31, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.up_proj.weight": torch.zeros((2, 33, 128), dtype=torch.bfloat16),
        }),
        ("mixed_rank", {
            "model.layers.0.mlp.experts.gate_proj.weight": torch.zeros((16, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.up_proj.weight": torch.zeros((2, 16, 128), dtype=torch.bfloat16),
        }),
        ("bad_down_shape", {
            "model.layers.0.mlp.experts.gate_proj.weight": torch.zeros((2, 32, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.up_proj.weight": torch.zeros((2, 32, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.down_proj.weight": torch.zeros((3, 32, 128), dtype=torch.bfloat16),
        }),
        ("rank2_down_shape", {
            "model.layers.0.mlp.experts.gate_proj.weight": torch.zeros((2, 32, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.up_proj.weight": torch.zeros((2, 32, 128), dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.down_proj.weight": torch.zeros((128, 32), dtype=torch.bfloat16),
        }),
    ):
        d = tmp_path / label
        d.mkdir()
        save_np(
            _dense_trellis(rng, 1, 16, 4, "proj"), str(d / "t.safetensors"),
            metadata=_meta(codebook_id="0", bpw_x2="4"),
        )
        save_file(bad, str(d / "p.safetensors"))
        if label in ("fused_and_split", "unequal_gu", "mixed_rank"):
            with pytest.raises(ValueError, match="MoE|fused"):
                UTQAdapter(d)
        with pytest.raises(ValueError, match="MoE|fused"):
            UTQAdapter(d, fuse_moe_experts=True)

    # Same-shape synthetic MoE vectors (e.g. gate/up/down all [E, 32, 128]) load when fuse_moe_experts=False
    d_same = tmp_path / "same_shape_moe"
    d_same.mkdir()
    save_np(
        _dense_trellis(rng, 1, 16, 4, "proj"), str(d_same / "t.safetensors"),
        metadata=_meta(codebook_id="0", bpw_x2="4"),
    )
    save_file({
        "model.layers.0.mlp.experts.gate_proj.weight": torch.zeros((4, 32, 128), dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.up_proj.weight": torch.zeros((4, 32, 128), dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.down_proj.weight": torch.zeros((4, 32, 128), dtype=torch.bfloat16),
    }, str(d_same / "p.safetensors"))
    ad_same = UTQAdapter(d_same, fuse_moe_experts=False)
    assert "model.layers.0.mlp.experts.down_proj.weight" in ad_same.list_tensors()
    with pytest.raises(ValueError, match="down_proj shape mismatch"):
        UTQAdapter(d_same, fuse_moe_experts=True)


def test_routing_isolation_non_utq_formats(tmp_path: Path):
    rng = np.random.default_rng(19)
    # EXL3
    d_exl = tmp_path / "exl3"
    d_exl.mkdir()
    save_file(
        {"l0.trellis": torch.zeros((4, 8, 2), dtype=torch.int16), "l0.suh": torch.ones((64,), dtype=torch.float16)},
        str(d_exl / "model.safetensors"),
    )
    assert not is_utq_checkpoint(d_exl)
    with pytest.raises(RuntimeError):
        resolve_adapter(d_exl)
    assert isinstance(resolve_adapter(d_exl, dequant_fn=lambda *a: torch.zeros(1)), EXL3Adapter)

    # AWQ / GPTQ
    for method in ("awq", "gptq"):
        d = tmp_path / method
        d.mkdir()
        t = {
            "l0.qweight": rng.integers(0, 10, (8, 8), dtype=np.int32),
            "l0.scales": np.ones((2, 8), np.float16),
            "l0.qzeros": np.zeros((2, 8), np.int32),
        }
        if method == "gptq":
            t["l0.g_idx"] = np.zeros((8,), np.int32)
        save_np(t, str(d / "model.safetensors"))
        qc = {"quant_method": method, "bits": 4, "group_size": 4}
        (d / "config.json").write_text(json.dumps({"quantization_config": qc}))
        assert not is_utq_checkpoint(d)
        try:
            a = resolve_adapter(d)
        except Exception as exc:
            assert "UTQ" not in str(exc)
        else:
            assert isinstance(a, HFQuantAdapter)

    # MLX (even with a stale utq_config.json)
    d_mlx = tmp_path / "mlx"
    d_mlx.mkdir()
    save_file(
        {
            "m.weight": torch.zeros((4, 4), dtype=torch.uint32),
            "m.scales": torch.ones((4, 1), dtype=torch.float16),
            "m.biases": torch.zeros((4, 1), dtype=torch.float16),
        },
        str(d_mlx / "model.safetensors"),
    )
    (d_mlx / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 32}}))
    (d_mlx / "utq_config.json").write_text(json.dumps(_cfg()))
    assert not is_utq_checkpoint(d_mlx) and isinstance(resolve_adapter(d_mlx), MLXAdapter)

    # Suffixed trellis variant refused
    d_suf = tmp_path / "suf"
    d_suf.mkdir()
    save_file({"l0.trellis.packed": torch.zeros((4, 4), dtype=torch.int16)}, str(d_suf / "model.safetensors"))
    with pytest.raises(ValueError, match="suffixed trellis"):
        resolve_adapter(d_suf)


def test_fail_closed_validation(tmp_path: Path):
    rng = np.random.default_rng(83)
    pfx = "model.layers.0.mlp.experts.gate_proj"

    def _mk_single(name: str, tensors=None, meta=None, cfg=None, idx=None):
        d = tmp_path / name
        d.mkdir()
        ts = tensors if tensors is not None else _dense_trellis(rng, 1, 16, 4, "proj")
        md = meta if meta is not None else _meta(codebook_id="0", bpw_x2="4")
        save_np(ts, str(d / "model.safetensors"), metadata=md)
        if cfg is not None:
            (d / "utq_config.json").write_text(json.dumps(cfg))
        if idx is not None:
            (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": idx}))
        return d

    for name, cfg in (
        ("ver99", _cfg(min_reader_version=99)),
        ("bad_feat", _cfg(required_features=["future_magic"])),
        ("overlay", _cfg(packaging_mode="overlay")),
        ("trav_cfg", _cfg(tensors={"proj": {"shard": "../escape.safetensors"}})),
    ):
        with pytest.raises(ValueError):
            UTQAdapter(_mk_single(name, cfg=cfg))
    with pytest.raises(ValueError, match="unsafe"):
        UTQAdapter(_mk_single("trav_idx", idx={"proj": "../escape.safetensors"}))

    # Ragged guards: duplicate form, non-U8 table, missing per_expert_bpw, forbidden scalar, missing header version
    dup = _ragged_tensors(rng, pfx)
    dup[f"{pfx}.trellis"] = rng.integers(0, 2**32, size=(2, 1, 16, 8), dtype=np.uint32)
    with pytest.raises(ValueError, match="conflicting .trellis and .trellis_flat"):
        UTQAdapter(_mk_single("dup", tensors=dup, meta=_meta(required_features_json='["per_expert_bpw"]')))
    bad = _ragged_tensors(rng, pfx, eb_dt=np.int32)
    with pytest.raises(ValueError, match="U8"):
        UTQAdapter(_mk_single("i32_tab", tensors=bad, meta=_meta(required_features_json='["per_expert_bpw"]')))
    with pytest.raises(ValueError, match="U8"):
        dequant_utq_trellis_flat(
            bad[f"{pfx}.trellis_flat"], bad[f"{pfx}.scales"], bad[f"{pfx}.signs"],
            bad[f"{pfx}.expert_bpw_x2"], bad[f"{pfx}.expert_codebook_id"],
        )
    with pytest.raises(ValueError, match="per_expert_bpw"):
        UTQAdapter(_mk_single(
            "no_peb", tensors=_ragged_tensors(rng, pfx), meta=_meta(required_features_json='["lsb_ring"]'),
        ))
    with pytest.raises(ValueError, match="forbidden"):
        UTQAdapter(_mk_single(
            "flat_cb", tensors=_ragged_tensors(rng, pfx),
            meta=_meta(codebook_id="0", required_features_json='["per_expert_bpw"]'),
        ))
    m_nover = _meta(required_features_json='["per_expert_bpw"]')
    m_nover.pop("schema_version")
    with pytest.raises(ValueError, match="schema_version"):
        UTQAdapter(_mk_single("flat_nover", tensors=_ragged_tensors(rng, pfx), meta=m_nover))

    # Orphan reserved suffixes (including I8 .expert_bpw_x2 + .weight_scale) and unknown map prefix
    d_orph = _mk_single("orph_i8")
    save_file(
        {
            "ghost.expert_bpw_x2": torch.zeros((2, 64), dtype=torch.int8),
            "ghost.expert_bpw_x2.weight_scale": torch.ones((2, 1), dtype=torch.float16),
        },
        str(d_orph / "p.safetensors"),
    )
    with pytest.raises(ValueError, match="Orphan UTQ"):
        UTQAdapter(d_orph)
    with pytest.raises(ValueError, match="codebook_map_json"):
        UTQAdapter(_mk_single("ghost_cb", meta=_meta(codebook_map_json='{"proj":0,"ghost":0}')))

    # Sharded and unsharded FP8 PLE scale ownership checks + clean unsharded 258-byte baseline
    for label, base_t, extra in (
        ("sh_bad_shape", {"model.ple.ngram_embedding.shard_0.weight": torch.zeros((2, 128), dtype=torch.float8_e4m3fn)},
         {"model.ple.ngram_embedding.shard_0.weight_scale": torch.ones((2, 1, 1), dtype=torch.int32)}),
        ("sh_inv", {"model.ple.ngram_embedding.shard_0.weight": torch.ones((2, 128), dtype=torch.float8_e4m3fn),
                    "model.ple.ngram_embedding.shard_0.weight_scale": torch.tensor([0.5], dtype=torch.bfloat16)},
         {"model.ple.ngram_embedding.shard_0.weight_scale_inv": torch.tensor([1.0], dtype=torch.float32)}),
        ("sh_unowned", {"model.ple.ngram_embedding.shard_0.weight": torch.ones((2, 128), dtype=torch.float8_e4m3fn),
                        "model.ple.ngram_embedding.shard_0.weight_scale": torch.tensor([0.5], dtype=torch.bfloat16)},
         {"model.ple.ngram_embedding.shard_9.weight_scale": torch.tensor([1.0], dtype=torch.float32)}),
        ("unsh_s9", {"model.ple.ngram_embedding.weight": torch.ones((2, 128), dtype=torch.float8_e4m3fn),
                     "model.ple.ngram_embedding.weight_scale": torch.tensor([0.5], dtype=torch.bfloat16)},
         {"model.ple.ngram_embedding.shard_9.weight_scale": torch.tensor([1.0], dtype=torch.float32)}),
        ("unsh_inv", {"model.ple.ngram_embedding.weight": torch.ones((2, 128), dtype=torch.float8_e4m3fn),
                      "model.ple.ngram_embedding.weight_scale": torch.tensor([0.5], dtype=torch.bfloat16)},
         {"model.ple.ngram_embedding.shard_0.weight_scale_inv": torch.tensor([1.0], dtype=torch.float32)}),
    ):
        d_fp8 = _mk_single(f"fp8_{label}")
        save_file({**base_t, **extra}, str(d_fp8 / "p.safetensors"))
        with pytest.raises(ValueError, match="FP8 PLE"):
            UTQAdapter(d_fp8)

    d_ok_fp8 = _mk_single("fp8_unsh_ok")
    save_file(
        {
            "model.ple.ngram_embedding.weight": torch.ones((2, 128), dtype=torch.float8_e4m3fn),
            "model.ple.ngram_embedding.weight_scale": torch.tensor([0.5], dtype=torch.bfloat16),
        },
        str(d_ok_fp8 / "p.safetensors"),
    )
    assert UTQAdapter(d_ok_fp8).autopsy()["ram_offload_bytes"] == 258

    # config.json quantization_config version/feature guards & aux shard metadata guards
    for label, qcfg in (
        ("cfg_v99", {"quant_method": "utq", "min_reader_version": 99}),
        ("cfg_feat", {"quant_method": "utq", "required_features": ["future_magic"]}),
    ):
        d_qc = _mk_single(label)
        (d_qc / "config.json").write_text(json.dumps({"quantization_config": qcfg}))
        with pytest.raises(ValueError):
            UTQAdapter(d_qc)
    d_qc_flat = _mk_single("cfg_flat_no_peb", tensors=_ragged_tensors(rng, pfx),
                           meta=_meta(required_features_json='["per_expert_bpw"]'))
    qc_flat = {"quant_method": "utq", "packaging_mode": "complete", "required_features": ["lsb_ring"]}
    (d_qc_flat / "config.json").write_text(json.dumps({"quantization_config": qc_flat}))
    with pytest.raises(ValueError, match="per_expert_bpw"):
        UTQAdapter(d_qc_flat)

    for label, aux_meta in (
        ("aux_v99", {"utq_role": "aux", "min_reader_version": "99"}),
        ("aux_feat", {"utq_role": "aux", "required_features_json": '["future_magic"]'}),
    ):
        d_ax = _mk_single(label)
        save_file({"model.norm.weight": torch.ones((4,), dtype=torch.bfloat16)}, str(d_ax / "a.safetensors"),
                  metadata=aux_meta)
        with pytest.raises(ValueError):
            UTQAdapter(d_ax)
    d_ax_pt = _mk_single("aux_pt_ok")
    save_file({"model.norm.weight": torch.ones((4,), dtype=torch.bfloat16)}, str(d_ax_pt / "a.safetensors"),
              metadata={"format": "pt"})
    assert "model.norm.weight" in UTQAdapter(d_ax_pt).list_tensors()


def test_native_autopsy_memory_split_and_projection_only_ple(tmp_path: Path):
    from quant.kl_eval import render_card as rc

    rng = np.random.default_rng(23)
    dense_pfx = "model.language_model.layers.0.mlp.shared_expert.gate_proj"
    lm_pfx, rag_pfx = "lm_head", "model.language_model.layers.0.mlp.experts.down_proj"
    utq = _dense_trellis(rng, 1, 16, 8, dense_pfx)
    utq.update(_dense_trellis(rng, 1, 16, 12, lm_pfx))
    rag = _ragged_tensors(rng, rag_pfx)
    utq.update(rag)
    save_np(utq, str(tmp_path / "model-utq-L000.safetensors"), metadata=_meta(
        codebook_map_json=json.dumps({dense_pfx: 2, lm_pfx: 2}),
        bpw_x2_map_json=json.dumps({dense_pfx: 8, lm_pfx: 12}),
        orig_shapes_json=json.dumps({dense_pfx: [29, 115]}),
        required_features_json=json.dumps(["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw"]),
    ))

    ple_nf4 = torch.from_numpy(rng.integers(0, 256, size=(8, 64), dtype=np.uint8))
    ple_s = torch.from_numpy((rng.random((8, 2), dtype=np.float32) * 0.2 + 0.01).astype(np.float16))
    mtp_nf4 = torch.from_numpy(rng.integers(0, 256, size=(4, 64), dtype=np.uint8))
    mtp_s = torch.from_numpy((rng.random((4, 2), dtype=np.float32) * 0.2 + 0.01).astype(np.float16))
    fp8_w0 = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
    fp8_w1 = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
    fp8_s = torch.tensor([0.25], dtype=torch.bfloat16)
    vis_w = torch.ones((16, 32), dtype=torch.bfloat16)
    router_w = torch.ones((8, 16), dtype=torch.bfloat16)
    aux = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": ple_nf4,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight_scale": ple_s,
        "mtp.fc.weight": mtp_nf4, "mtp.fc.weight_scale": mtp_s,
        "model.ple.ngram_embedding.shard_0.weight": fp8_w0, "model.ple.ngram_embedding.shard_1.weight": fp8_w1,
        "model.ple.ngram_embedding.weight_scale": fp8_s,
        "model.visual.patch_embed.proj.weight": vis_w, "model.language_model.layers.0.mlp.gate.weight": router_w,
    }
    save_file(aux, str(tmp_path / "model-aux.safetensors"))

    ad = UTQAdapter(tmp_path)
    aut = ad.autopsy()
    expected_raw = sum(v.nbytes for v in utq.values()) + sum(t.numel() * t.element_size() for t in aux.values())
    vis_b = vis_w.numel() * vis_w.element_size()
    mtp_b = mtp_nf4.numel() * mtp_nf4.element_size() + mtp_s.numel() * mtp_s.element_size()
    ple_b = ple_nf4.numel() + ple_s.numel() * 2 + fp8_w0.numel() + fp8_w1.numel() + fp8_s.numel() * 2
    assert aut["active_weight_bytes"] == expected_raw
    assert aut["ram_offload_bytes"] == ple_b and aut["gpu_vram_bytes"] == expected_raw - vis_b - mtp_b - ple_b
    assert aut["allocation_traps"]["lm_head_lt_6bpw"] is False
    assert aut["routed_bpw_payload"] <= aut["routed_bpw_inc_meta"]
    rm = ad.build_run_meta(arm="test-utq", family="qwen4", teacher_repo="Qwen/Qwen4-35B-A3B",
                           teacher_revision="0" * 40, tokenizer_fingerprint_sha256="1" * 64)
    assert rm["offload_note"] == "PLE in System RAM" and rm["ple_mode"] == "mixed"
    _, _, diff = rc.validate_bpw_consistency(
        rm["effective_bpw"], rm["active_weight_bytes"], rm["total_params"], where="test-utq", strict=True,
    )
    assert diff is not None and diff < 1e-9

    # Projection-only .ple. weight (no table) must emit ple_mode='none' and ple_or_engram='none'
    d_pp = tmp_path / "ple_proj_only"
    d_pp.mkdir()
    save_np(
        _dense_trellis(rng, 1, 16, 4, "proj"), str(d_pp / "t.safetensors"),
        metadata=_meta(codebook_id="0", bpw_x2="4"),
    )
    save_file(
        {"model.layers.0.ple.linear.weight": torch.zeros((16, 16), dtype=torch.bfloat16)},
        str(d_pp / "p.safetensors"),
    )
    rm_pp = UTQAdapter(d_pp).build_run_meta(arm="proj-only", family="qwen4", teacher_repo="Qwen/Qwen4-35B-A3B",
                                            teacher_revision="0" * 40, tokenizer_fingerprint_sha256="1" * 64)
    assert rm_pp["ple_mode"] == "none" and rm_pp["quant_component_map"]["ple_or_engram"] == "none"


def test_build_run_meta_and_leaderboard_invariants(tmp_path: Path):
    from quant.kl_eval import build_leaderboard as bl
    from quant.kl_eval import render_card as rc

    rng = np.random.default_rng(53)
    save_np(
        _dense_trellis(rng, 1, 16, 4, "proj"), str(tmp_path / "model.safetensors"),
        metadata=_meta(codebook_id="0", bpw_x2="4"),
    )
    ad = UTQAdapter(tmp_path)
    gib = float(1 << 30)
    gpu_b, ram_b, disk_b = int(round(12.0 * gib)), int(round(10.0 * gib)), int(round(23.0 * gib))
    dec_p, tot_p = 35_000_000_000, 56_000_000_000
    fake_aut = {
        "active_weight_bytes": disk_b, "disk_bytes": disk_b, "disk_bpw": 8.0 * disk_b / tot_p,
        "total_params": tot_p, "decoder_params": dec_p, "effective_bpw": 8.0 * disk_b / tot_p,
        "decoder_effective_bpw": 8.0 * gpu_b / dec_p, "routed_bpw": 3.0,
        "gpu_vram_bytes": gpu_b, "gpu_vram_gib": gpu_b / gib,
        "ram_offload_bytes": ram_b, "ram_offload_gib": ram_b / gib,
        "total_footprint_gib": (gpu_b + ram_b) / gib, "visual_excluded_gib": 0.75, "mtp_excluded_gib": 0.25,
        "offload_note": "PLE in System RAM",
        "footprint_scope": (
            "decoder-only GPU VRAM (utq.v1 weights, excluding vision/MTP); "
            "PLE/Engram table offloaded to System RAM"
        ),
        "quant_component_map": {"routed_experts": "UTQ_RAGGED (3.00 bpw)", "ple_or_engram": "NF4_GS64 (4.25 bpw)"},
        "allocation_traps": {"lm_head_lt_6bpw": True, "router_lt_fp16": False},
    }
    rm = ad.build_run_meta(
        arm="qwen4-utq-synthetic-offload", family="qwen4", teacher_repo="Qwen/Qwen4-35B-A3B",
        teacher_revision="0" * 40, tokenizer_fingerprint_sha256="1" * 64,
        autopsy_report=fake_aut, quant_repo="example/Synthetic-MoE-UTQ-3.0bpw", quant_revision="a" * 40,
    )
    assert rm["model_id_or_path"] == f"example/Synthetic-MoE-UTQ-3.0bpw@{'a' * 40}"
    _, _, bpw_diff = rc.validate_bpw_consistency(
        rm["effective_bpw"], rm["active_weight_bytes"], rm["total_params"], where="synth", strict=True,
    )
    assert bpw_diff is not None and bpw_diff < 1e-6
    mem = bl._memory_split(rm, rm["disk_size_gib"], "qwen4-utq-synthetic-offload")
    assert (mem["gpu_vram_gib"], mem["ram_offload_gib"], mem["total_footprint_gib"]) == (12.0, 10.0, 22.0)
    arm = {
        "arm": "qwen4-utq-synthetic-offload", "slug": "qwen4-utq-synthetic-offload", "family_key": "qwen4",
        "trust_tier": "verified", "hf_repo": "example/Synthetic-MoE-UTQ-3.0bpw", "revision": "a" * 40,
        "is_pinned": True, "disk_size_gib": round(rm["disk_size_gib"], 3), "effective_bpw": rm["effective_bpw"],
        "footprint_scope": rm["footprint_scope"], "visual_excluded_gib": 0.75, "mtp_excluded_gib": 0.25,
        "teacher_entropy_max_diff": 0.0, "fast": {"macro_all_kl": 0.100000, "fidelity_pct": 90.48}, **mem,
    }
    assert bl.validate_leaderboard_invariants({"arms": [arm]}, require_pinned_shas=True) == []

    # Partial provenance: quant_repo alone preserved; quant_revision without quant_repo refused
    rm_repo = ad.build_run_meta(arm="r", family="qwen4", teacher_repo="Qwen/Qwen4-35B-A3B",
                                teacher_revision="0" * 40, tokenizer_fingerprint_sha256="1" * 64,
                                quant_repo="example/Synthetic-Repo")
    assert rm_repo["hf_repo"] == "example/Synthetic-Repo"
    with pytest.raises(ValueError, match="quant_revision requires quant_repo"):
        ad.build_run_meta(arm="r", family="qwen4", teacher_repo="Qwen/Qwen4-35B-A3B",
                          teacher_revision="0" * 40, tokenizer_fingerprint_sha256="1" * 64, quant_revision="b" * 40)


def test_explicit_mtp_and_container_overhead_conservation(tmp_path: Path):
    """Explicit mtp.* and vision tensors are excluded; __pad* enters container_overhead_gib conserving disk_size_gib."""
    rng = np.random.default_rng(71)
    pfx_l0 = "model.language_model.layers.0.mlp.experts.down_proj"
    save_np(
        _dense_trellis(rng, 1, 16, 4, pfx_l0, experts=2),
        str(tmp_path / "model-utq-L000.safetensors"),
        metadata=_meta(codebook_id="0", bpw_x2="4"),
    )
    mtp_nf4 = torch.from_numpy(rng.integers(0, 256, size=(4, 64), dtype=np.uint8))
    mtp_sc = torch.from_numpy((rng.random((4, 2), dtype=np.float32) * 0.2 + 0.01).astype(np.float16))
    mtp_exp_bf16 = torch.ones((2, 16, 32), dtype=torch.bfloat16)
    mtp_mask = torch.tensor([1, 0, 1, 0], dtype=torch.uint8)
    vis_hi = torch.ones((8, 16), dtype=torch.bfloat16)
    vis_nested = torch.ones((4, 16), dtype=torch.bfloat16)
    pad_buf = torch.zeros((64,), dtype=torch.uint8)
    save_file({
        "mtp.layers.0.mlp.experts.0.gate_proj.weight": mtp_exp_bf16,
        "mtp.eh_proj.weight": mtp_nf4,
        "mtp.eh_proj.weight_scale": mtp_sc,
        "mtp.layers.0.mask": mtp_mask,
        "model.vision_tower.encoder.layers.5.proj.weight": vis_hi,
        "model.vision.encoder.layers.5.proj.weight": vis_nested,
        "__pad0": pad_buf,
    }, str(tmp_path / "model-aux.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "utq", "format": "utq.v1", "min_reader_version": 1},
    }))

    ad = UTQAdapter(tmp_path)
    assert "__pad0" not in ad.list_tensors()
    assert ad.tensor_kind("mtp.eh_proj.weight") == "nf4_gs64"
    assert ad.tensor_kind("mtp.layers.0.mask") == "plain"
    assert ad.load_tensor("mtp.layers.0.mask").dtype == torch.uint8
    torch.testing.assert_close(
        ad.load_tensor("mtp.eh_proj.weight", dtype=torch.float32),
        dequant_utq_nf4_gs64(mtp_nf4, mtp_sc, dtype=torch.float32),
    )
    aut = ad.autopsy()
    mtp_bytes = mtp_exp_bf16.numel() * 2 + mtp_nf4.numel() + mtp_sc.numel() * 2 + mtp_mask.numel()
    vis_bytes = (vis_hi.numel() + vis_nested.numel()) * 2
    gib = float(1 << 30)
    assert abs(aut["mtp_excluded_gib"] - mtp_bytes / gib) < 1e-12
    assert abs(aut["visual_excluded_gib"] - vis_bytes / gib) < 1e-12
    assert aut["container_overhead_bytes"] >= pad_buf.numel()
    # MTP BF16 experts must not pollute routed_bpw (layer 0 is 2.0 bpw payload)
    assert abs(aut["routed_bpw_payload"] - 2.0) < 1e-9
    rm = ad.build_run_meta(
        arm="synth-explicit-mtp", family="qwen4", teacher_repo="example/Synthetic-Teacher",
        teacher_revision="0" * 40, tokenizer_fingerprint_sha256="1" * 64,
    )
    reconstructed = (
        rm["gpu_vram_gib"] + rm["ram_offload_gib"]
        + rm.get("mtp_excluded_gib", 0.0) + rm.get("visual_excluded_gib", 0.0)
        + rm.get("container_overhead_gib", 0.0)
    )
    assert abs(reconstructed - rm["disk_size_gib"]) < 1e-12


def test_non_offload_per_layer_embed_and_embed_vision(tmp_path: Path):
    """Per-layer embeddings without ngram_embedding/engram stay GPU-resident; embed_vision is excluded."""
    rng = np.random.default_rng(73)
    save_np(
        _dense_trellis(rng, 1, 16, 4, "model.language_model.layers.0.mlp.down_proj"),
        str(tmp_path / "model-utq.safetensors"),
        metadata=_meta(codebook_id="0", bpw_x2="4"),
    )
    ple_gpu = torch.ones((16, 32), dtype=torch.bfloat16)
    emb_vis = torch.ones((8, 32), dtype=torch.bfloat16)
    save_file({
        "model.language_model.embed_tokens_per_layer.weight": ple_gpu,
        "model.embed_vision.embedding_projection.weight": emb_vis,
    }, str(tmp_path / "model-aux.safetensors"))

    ad = UTQAdapter(tmp_path)
    aut = ad.autopsy()
    assert aut["ram_offload_bytes"] == 0
    assert aut["ple_mode_short"] == "none"
    assert abs(aut["visual_excluded_gib"] - (emb_vis.numel() * 2) / float(1 << 30)) < 1e-12


def test_engram_aligner_ffn_moe_aliases_and_fp8_passthrough(tmp_path: Path):
    """Engram table offload, aligner vision exclusion, w1/w3/w2 MoE fusion, and blockwise/UE8M0 FP8 passthrough."""
    rng = np.random.default_rng(79)
    e = 2
    utq_tensors: dict[str, np.ndarray] = {}
    for parent in ("layers.0.ffn.experts", "layers.1.block_sparse_moe.experts"):
        g = _dense_trellis(rng, 8, 16, 4, f"{parent}.w1", experts=e)   # [2, 256, 128]
        u = _dense_trellis(rng, 8, 16, 4, f"{parent}.w3", experts=e)   # [2, 256, 128]
        d = _dense_trellis(rng, 4, 32, 4, f"{parent}.w2", experts=e)   # [2, 128, 256]
        u.pop(f"{parent}.w3.signs")
        utq_tensors.update(g)
        utq_tensors.update(u)
        utq_tensors.update(d)
    save_np(
        utq_tensors,
        str(tmp_path / "model-utq.safetensors"),
        metadata=_meta(
            codebook_id="0",
            bpw_x2="4",
            signs_alias_json=json.dumps({
                f"{p}.w3": f"{p}.w1.signs"
                for p in ("layers.0.ffn.experts", "layers.1.block_sparse_moe.experts")
            }),
        ),
    )

    # Independent numerical oracle for non-multiple 32x32 blockwise FP8 ([100, 160] -> [4, 5] scales)
    fp8_rect = torch.from_numpy(rng.normal(size=(100, 160)).astype(np.float32)).to(torch.float8_e4m3fn)
    fp8_rect_sc = torch.from_numpy((rng.random((4, 5), dtype=np.float32) * 0.5 + 0.25))
    oracle = torch.empty((100, 160), dtype=torch.float32)
    fp8_rect_f32 = fp8_rect.float()
    for br in range(4):
        r0, r1 = br * 32, min((br + 1) * 32, 100)
        for bc in range(5):
            c0, c1 = bc * 32, min((bc + 1) * 32, 160)
            oracle[r0:r1, c0:c1] = fp8_rect_f32[r0:r1, c0:c1] * float(fp8_rect_sc[br, bc])

    # Ambiguous grid without explicit weight_block_size must fail closed (100/4=25 vs ceil(100/32)=4)
    with pytest.raises(ValueError, match="Ambiguous FP8 block scale"):
        dequant_utq_fp8_passthrough(fp8_rect, fp8_rect_sc, block_shape=None, dtype=torch.float32)
    # Invalid UE8M0 NaN byte 255 must fail closed
    with pytest.raises(ValueError, match="UE8M0"):
        dequant_utq_fp8_passthrough(
            torch.ones((4, 8), dtype=torch.float8_e4m3fn),
            torch.tensor([[255, 127]] * 4, dtype=torch.uint8),
            dtype=torch.float32,
        )

    fp8_ple_proj = torch.ones((32, 64), dtype=torch.float8_e4m3fn)
    fp8_ple_proj_sc = torch.full((1, 2), 0.5, dtype=torch.float32)
    fp8_engram = torch.ones((32, 64), dtype=torch.float8_e4m3fn)
    fp8_engram_u8 = torch.full((32, 2), 128, dtype=torch.uint8)  # UE8M0: 2^(128-127) = 2.0
    fp8_alt_dot = torch.ones((32, 32), dtype=torch.float8_e4m3fn)
    fp8_alt_dot_sc = torch.tensor([0.25], dtype=torch.float32)
    fp8_alt_us = torch.ones((32, 32), dtype=torch.float8_e4m3fn)
    fp8_alt_us_sc = torch.tensor([0.5], dtype=torch.float32)
    fp8_alt_us2 = torch.ones((32, 32), dtype=torch.float8_e4m3fn)
    fp8_alt_us2_sc = torch.tensor([0.75], dtype=torch.float32)
    engram_projs = {
        "layers.0.engram.k_weight": torch.ones((4, 8), dtype=torch.bfloat16),
        "layers.0.engram.embed_proj.weight": torch.ones((4, 8), dtype=torch.bfloat16),
        "layers.0.engram.embedding_projection.weight": torch.ones((4, 8), dtype=torch.bfloat16),
        "layers.0.engram.table_proj.weight": torch.ones((4, 8), dtype=torch.bfloat16),
    }
    aligner_w = torch.ones((4, 8), dtype=torch.bfloat16)
    save_file({
        "layers.0.self_attn.q_proj.weight": fp8_rect,
        "layers.0.self_attn.q_proj.weight_scale_inv": fp8_rect_sc,
        "model.layers.0.ple.linear.weight": fp8_ple_proj,
        "model.layers.0.ple.linear.scale": fp8_ple_proj_sc,
        "layers.0.engram.embed.weight": fp8_engram,
        "layers.0.engram.embed.scale": fp8_engram_u8,
        "layers.0.self_attn.wq.weight": fp8_alt_dot,
        "layers.0.self_attn.wq.weight.scale": fp8_alt_dot_sc,
        "layers.0.engram.q_weight": fp8_alt_us,
        "layers.0.engram.q_weight_scale_inv": fp8_alt_us_sc,
        "layers.0.engram.v_weight": fp8_alt_us2,
        "layers.0.engram.v_weight_scale": fp8_alt_us2_sc,
        **engram_projs,
        "aligner.w1.weight": aligner_w,
    }, str(tmp_path / "model-aux.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "utq", "weight_block_size": [32, 32]},
    }))

    ad = UTQAdapter(tmp_path, fuse_moe_experts=True)
    names = set(ad.list_tensors())
    for parent in ("layers.0.ffn.experts", "layers.1.block_sparse_moe.experts"):
        assert f"{parent}.gate_up_proj" in names and f"{parent}.down_proj" in names
        assert f"{parent}.w1.weight" not in names and f"{parent}.w3.weight" not in names
        gu = ad.load_tensor(f"{parent}.gate_up_proj", dtype=torch.float32)
        assert tuple(gu.shape) == (2, 512, 128)
        assert tuple(ad.load_tensor(f"{parent}.down_proj", dtype=torch.float32).shape) == (2, 128, 256)

    assert ad.tensor_kind("layers.0.self_attn.q_proj.weight") == "fp8_passthrough"
    assert ad.tensor_kind("model.layers.0.ple.linear.weight") == "fp8_passthrough"
    assert ad.tensor_kind("layers.0.engram.embed.weight") == "fp8_passthrough"
    assert ad.tensor_kind("layers.0.self_attn.wq.weight") == "fp8_passthrough"
    assert ad.tensor_kind("layers.0.engram.q_weight") == "fp8_passthrough"
    assert ad.tensor_kind("layers.0.engram.v_weight") == "fp8_passthrough"
    torch.testing.assert_close(
        ad.load_tensor("layers.0.self_attn.q_proj.weight", dtype=torch.float32), oracle
    )
    torch.testing.assert_close(
        ad.load_tensor("model.layers.0.ple.linear.weight", dtype=torch.float32),
        torch.full((32, 64), 0.5, dtype=torch.float32),
    )
    torch.testing.assert_close(
        ad.load_tensor("layers.0.engram.embed.weight", dtype=torch.float32),
        torch.full((32, 64), 2.0, dtype=torch.float32),
    )
    torch.testing.assert_close(
        ad.load_tensor("layers.0.self_attn.wq.weight", dtype=torch.float32),
        torch.full((32, 32), 0.25, dtype=torch.float32),
    )
    torch.testing.assert_close(
        ad.load_tensor("layers.0.engram.q_weight", dtype=torch.float32),
        torch.full((32, 32), 0.5, dtype=torch.float32),
    )
    torch.testing.assert_close(
        ad.load_tensor("layers.0.engram.v_weight", dtype=torch.float32),
        torch.full((32, 32), 0.75, dtype=torch.float32),
    )
    aut = ad.autopsy()
    # Only engram.embed (weight + scale) is offloaded; all 4 engram projection tensors stay GPU-resident
    assert aut["ram_offload_bytes"] == fp8_engram.numel() + fp8_engram_u8.numel()
    assert aut["offload_note"] == "Engram in System RAM"
    assert aut["ple_mode_short"] == "fp8_e4m3"
    assert abs(aut["visual_excluded_gib"] - (aligner_w.numel() * 2) / float(1 << 30)) < 1e-12

    # Unscaled FP8, ambiguous FP8 scales, and orphan quantization scales must fail closed
    for label, extra in (
        ("unscaled_fp8", {"layers.0.proj.weight": fp8_alt_dot}),
        ("ambig_fp8", {
            "layers.0.proj.weight": fp8_alt_dot,
            "layers.0.proj.weight_scale": torch.tensor([1.0], dtype=torch.float32),
            "layers.0.proj.weight_scale_inv": torch.tensor([1.0], dtype=torch.float32),
        }),
        ("orphan_scale", {
            "layers.0.ffn.experts.ghost.weight_scale": torch.ones((4, 4), dtype=torch.float16),
        }),
    ):
        d = tmp_path / label
        d.mkdir()
        save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d / "t.safetensors"), metadata=_meta(codebook_id="0", bpw_x2="4"))
        save_file(extra, str(d / "a.safetensors"))
        with pytest.raises(ValueError):
            UTQAdapter(d)

    # Malformed explicit weight_block_size must fail closed rather than fall back to inference
    d_bad_blk = tmp_path / "bad_blk"
    d_bad_blk.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_bad_blk / "t.safetensors"), metadata=_meta(codebook_id="0", bpw_x2="4"))
    (d_bad_blk / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "utq", "weight_block_size": [0, 32]},
    }))
    with pytest.raises(ValueError, match="weight_block_size"):
        UTQAdapter(d_bad_blk)


def test_hf_snapshot_symlink_layout_and_escape_guard(tmp_path: Path):
    """HF Hub snapshots/<rev>/*.safetensors -> ../../blobs/<sha> load cleanly; other escapes fail closed."""
    rng = np.random.default_rng(97)
    hub_repo = tmp_path / "models--example--synthetic-utq"
    blobs = hub_repo / "blobs"
    snap = hub_repo / "snapshots" / ("a" * 40)
    outside = tmp_path / "outside"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    outside.mkdir()

    blob_utq = blobs / ("1" * 64)
    blob_aux = blobs / ("2" * 64)
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(blob_utq), metadata=_meta(codebook_id="0", bpw_x2="4"))
    save_file({"model.norm.weight": torch.ones((16,), dtype=torch.bfloat16)}, str(blob_aux))
    (snap / "model-utq.safetensors").symlink_to(Path("../../blobs") / blob_utq.name)
    (snap / "model-aux.safetensors").symlink_to(Path("../../blobs") / blob_aux.name)
    (snap / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "model-utq.safetensors"}},
        passthrough_shards=["model-aux.safetensors"],
    )))
    (snap / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "proj.trellis": "model-utq.safetensors",
            "proj.scales": "model-utq.safetensors",
            "proj.signs": "model-utq.safetensors",
            "model.norm.weight": "model-aux.safetensors",
        },
    }))

    ad = resolve_adapter(snap)
    assert isinstance(ad, UTQAdapter)
    assert "proj.weight" in ad.list_tensors() and "model.norm.weight" in ad.list_tensors()

    # Subfolder inside snapshots/<rev>/<variant>/ with ../../../blobs/<sha> also loads cleanly
    sub_snap = hub_repo / "snapshots" / ("b" * 40) / "subvariant"
    sub_snap.mkdir(parents=True)
    (sub_snap / "model-utq.safetensors").symlink_to(Path("../../../blobs") / blob_utq.name)
    (sub_snap / "utq_config.json").write_text(json.dumps(_cfg(tensors={"proj": {"shard": "model-utq.safetensors"}})))
    assert isinstance(resolve_adapter(sub_snap), UTQAdapter)

    # Broken symlink into blobs/ must fail closed
    (sub_snap / "broken.safetensors").symlink_to(Path("../../../blobs") / ("f" * 64))
    (sub_snap / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "model-utq.safetensors"}},
        passthrough_shards=["broken.safetensors"],
    )))
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        UTQAdapter(sub_snap)

    # Symlink escaping outside both snapshot and sibling blobs/ must fail closed even when unlisted in config/index
    evil_target = outside / "evil.safetensors"
    save_file({"model.extra.weight": torch.ones((16,), dtype=torch.bfloat16)}, str(evil_target))
    (snap / "evil.safetensors").symlink_to(evil_target)
    (snap / "model.safetensors.index.json").unlink()
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        UTQAdapter(snap)
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        resolve_adapter(snap)

    # Directory whose ONLY shard is an escaping UTQ symlink (no utq_config.json) fails closed (no EXL3 fallback)
    only_esc = tmp_path / "only_escaping_utq"
    only_esc.mkdir()
    outside_utq = outside / "outside-utq.safetensors"
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(outside_utq), metadata=_meta(codebook_id="0", bpw_x2="4"))
    (only_esc / "model.safetensors").symlink_to(outside_utq)
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        UTQAdapter(only_esc)
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        resolve_adapter(only_esc, dequant_fn=lambda *a: torch.zeros(1))


def test_routing_edge_cases_json_errors_and_strict_guards(tmp_path: Path):
    """Minimal shard detection, stale config isolation, ValueError on malformed JSON, eager guards, and MoE strictness."""
    from quant.kl_eval.loaders.utq_adapter import _raw_tensor_nbytes

    rng = np.random.default_rng(101)

    # 1. Minimal UTQ shard (mul_const + bit_order + codebook_id, no format/schema_version) routes to UTQAdapter
    d_min = tmp_path / "minimal_meta"
    d_min.mkdir()
    save_np(
        _dense_trellis(rng, 1, 16, 4, "proj"), str(d_min / "model.safetensors"),
        metadata={"mul_const": "0x6B859E4D", "bit_order": "lsb_ring", "codebook_id": "0"},
    )
    ad_min = resolve_adapter(d_min, dequant_fn=lambda *a: torch.zeros(1))
    assert isinstance(ad_min, UTQAdapter)

    # 2. Legacy EXL3 dir (I16 .trellis + .su/.sv, no UTQ shard meta) with stale utq_config.json stays EXL3
    d_leg = tmp_path / "legacy_exl3"
    d_leg.mkdir()
    save_file({
        "l0.trellis": torch.zeros((2, 2, 32), dtype=torch.int16),
        "l0.su": torch.ones((32,), dtype=torch.float16),
        "l0.sv": torch.ones((32,), dtype=torch.float16),
    }, str(d_leg / "model.safetensors"))
    (d_leg / "utq_config.json").write_text(json.dumps(_cfg()))
    assert not is_utq_checkpoint(d_leg)
    assert isinstance(resolve_adapter(d_leg, dequant_fn=lambda *a: torch.zeros(1)), EXL3Adapter)

    # 2b. Corrupt UTQ shard (valid UTQ meta + 2D I32 .trellis) stays UTQ and fails closed (no EXL3 fallback)
    d_corrupt = tmp_path / "corrupt_utq_trellis"
    d_corrupt.mkdir()
    save_file(
        {"proj.trellis": torch.zeros((4, 4), dtype=torch.int32)},
        str(d_corrupt / "m.safetensors"),
        metadata=_meta(codebook_id="0"),
    )
    assert is_utq_checkpoint(d_corrupt)
    with pytest.raises(ValueError, match="invalid trellis dtype/shape"):
        resolve_adapter(d_corrupt, dequant_fn=lambda *a: torch.zeros(1))

    # 2c. U32 or I32 trellis shard missing shard metadata next to valid utq_config.json stays UTQ and fails closed
    d_nometa = tmp_path / "utq_no_shard_meta"
    d_nometa.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_nometa / "m.safetensors"))
    (d_nometa / "utq_config.json").write_text(json.dumps(_cfg()))
    assert is_utq_checkpoint(d_nometa)
    with pytest.raises(ValueError, match="mul_const"):
        resolve_adapter(d_nometa, dequant_fn=lambda *a: torch.zeros(1))

    d_i32_nometa = tmp_path / "utq_i32_no_meta"
    d_i32_nometa.mkdir()
    save_file({"proj.trellis": torch.zeros((1, 16, 16), dtype=torch.int32)}, str(d_i32_nometa / "m.safetensors"))
    (d_i32_nometa / "utq_config.json").write_text(json.dumps(_cfg()))
    assert is_utq_checkpoint(d_i32_nometa)
    with pytest.raises(ValueError, match="mul_const"):
        resolve_adapter(d_i32_nometa, dequant_fn=lambda *a: torch.zeros(1))

    # 3. Malformed JSON metadata raises ValueError (never TypeError / AttributeError)
    for label, extra_meta in (
        ("bad_alias_val", {"codebook_id": "0", "signs_alias_json": json.dumps({"proj": ["not-a-str"]})}),
        ("bad_orig_list", {"codebook_id": "0", "orig_shapes_json": json.dumps([1, 2])}),
        ("null_cb_map", {"codebook_map_json": "null"}),
        ("null_req_feats", {"codebook_id": "0", "required_features_json": "null"}),
    ):
        d_m = tmp_path / label
        d_m.mkdir()
        save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_m / "m.safetensors"), metadata=_meta(**extra_meta))
        with pytest.raises(ValueError):
            UTQAdapter(d_m)
    for idx_label, idx_payload in (("bad_idx_val", {"weight_map": {"proj": 123}}), ("bad_idx_list", {"weight_map": [1]})):
        d_idx = tmp_path / idx_label
        d_idx.mkdir()
        save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_idx / "m.safetensors"), metadata=_meta(codebook_id="0"))
        (d_idx / "model.safetensors.index.json").write_text(json.dumps(idx_payload))
        with pytest.raises(ValueError):
            UTQAdapter(d_idx)

    # 4. Plain non-.weight I8 passes when int8_gs64 is undeclared; I8 .weight without scale always fails closed
    d_i8_plain = tmp_path / "i8_plain"
    d_i8_plain.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_i8_plain / "t.safetensors"), metadata=_meta(codebook_id="0"))
    save_file({"buf.i8": torch.tensor([1, -2, 3], dtype=torch.int8)}, str(d_i8_plain / "a.safetensors"))
    ad_i8p = UTQAdapter(d_i8_plain)
    assert ad_i8p.tensor_kind("buf.i8") == "plain" and ad_i8p.load_tensor("buf.i8").dtype == torch.int8

    d_i8_w = tmp_path / "i8_weight_missing_sc"
    d_i8_w.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_i8_w / "t.safetensors"), metadata=_meta(codebook_id="0"))
    save_file({"w.weight": torch.zeros((4, 64), dtype=torch.int8)}, str(d_i8_w / "a.safetensors"))
    with pytest.raises(ValueError, match="missing companion"):
        UTQAdapter(d_i8_w)

    d_i8_decl = tmp_path / "i8_declared_missing_sc"
    d_i8_decl.mkdir()
    save_np(
        _dense_trellis(rng, 1, 16, 4, "proj"), str(d_i8_decl / "t.safetensors"),
        metadata=_meta(codebook_id="0", required_features_json='["int8_gs64"]'),
    )
    save_file({"buf.i8": torch.zeros((4, 64), dtype=torch.int8)}, str(d_i8_decl / "a.safetensors"))
    with pytest.raises(ValueError, match="missing companion"):
        UTQAdapter(d_i8_decl)

    d_ws2 = tmp_path / "orphan_ws2"
    d_ws2.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_ws2 / "t.safetensors"), metadata=_meta(codebook_id="0"))
    save_file({"w.weight_scale_2": torch.tensor([1.0], dtype=torch.float32)}, str(d_ws2 / "a.safetensors"))
    with pytest.raises(ValueError, match="Orphan quantization scale"):
        UTQAdapter(d_ws2)

    # Eager int8_gs64 / nf4_gs64 geometry validation at init & forged data_offsets check
    d_bad_aux = tmp_path / "bad_int8_sc"
    d_bad_aux.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_bad_aux / "t.safetensors"), metadata=_meta(codebook_id="0"))
    save_file({
        "w.weight": torch.zeros((4, 64), dtype=torch.int8),
        "w.weight_scale": torch.ones((4, 2), dtype=torch.float16),
    }, str(d_bad_aux / "a.safetensors"))
    with pytest.raises(ValueError, match="int8_gs64 scale"):
        UTQAdapter(d_bad_aux)

    with pytest.raises(ValueError, match="data_offsets span"):
        _raw_tensor_nbytes({"dtype": "BF16", "shape": [8000, 8000], "data_offsets": [0, 128]}, "forged")

    # 5. MoE fusion strictness: fuse_moe_experts=False hides virtual aliases; fuse_moe_experts=True rejects gate-only
    d_moe = tmp_path / "moe_strict"
    d_moe.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_moe / "t.safetensors"), metadata=_meta(codebook_id="0"))
    save_file({
        "layers.0.mlp.experts.gate_proj.weight": torch.zeros((2, 32, 128), dtype=torch.bfloat16),
        "layers.0.mlp.experts.up_proj.weight": torch.zeros((2, 32, 128), dtype=torch.bfloat16),
        "layers.0.mlp.experts.down_proj.weight": torch.zeros((2, 128, 32), dtype=torch.bfloat16),
    }, str(d_moe / "p.safetensors"))
    ad_unfused = UTQAdapter(d_moe, fuse_moe_experts=False)
    with pytest.raises(KeyError):
        ad_unfused.tensor_kind("layers.0.mlp.experts.gate_up_proj")
    with pytest.raises(KeyError):
        ad_unfused.load_tensor("layers.0.mlp.experts.gate_up_proj")

    d_half = tmp_path / "moe_gate_only"
    d_half.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_half / "t.safetensors"), metadata=_meta(codebook_id="0"))
    save_file({
        "layers.0.mlp.experts.gate_proj.weight": torch.zeros((2, 32, 128), dtype=torch.bfloat16),
    }, str(d_half / "p.safetensors"))
    with pytest.raises(ValueError, match="Incomplete split MoE"):
        UTQAdapter(d_half, fuse_moe_experts=True)


def test_final_review_hardening_guards(tmp_path: Path):
    """Explicit-only MTP exclusion, strict signs aliases, subfolder/index/overlay config scoping, and manifest checks."""
    rng = np.random.default_rng(131)

    # 1. Every layers.N tensor stays GPU-resident even with small num_hidden_layers + enorm.weight; only mtp.* is excluded
    d_mtp = tmp_path / "explicit_mtp_only"
    d_mtp.mkdir()
    layer_tensors: dict[str, np.ndarray] = {}
    for li in range(4):
        layer_tensors.update(_dense_trellis(rng, 1, 16, 4, f"model.layers.{li}.mlp.down_proj"))
    save_np(layer_tensors, str(d_mtp / "m.safetensors"), metadata=_meta(codebook_id="0", bpw_x2="4"))
    save_file(
        {f"model.layers.{li}.enorm.weight": torch.ones((1,), dtype=torch.bfloat16) for li in range(1, 4)},
        str(d_mtp / "markers.safetensors"),
    )
    (d_mtp / "config.json").write_text(json.dumps({"num_hidden_layers": 1, "mtp_num_hidden_layers": 3}))
    ad_all = UTQAdapter(d_mtp)
    assert "mtp_excluded_gib" not in ad_all.autopsy()
    rm_all = ad_all.build_run_meta(
        arm="synth-no-spoof-mtp", family="qwen4", teacher_repo="example/Synthetic-Teacher",
        teacher_revision="0" * 40, tokenizer_fingerprint_sha256="1" * 64,
    )
    assert "mtp_excluded_gib" not in rm_all
    # Adding an explicit mtp.* tensor excludes only that tensor
    save_file({"mtp.fc.weight": torch.ones((16, 16), dtype=torch.bfloat16)}, str(d_mtp / "mtp.safetensors"))
    ad_exp = UTQAdapter(d_mtp)
    mtp_gib = (16 * 16 * 2) / float(1 << 30)
    assert abs(ad_exp.autopsy()["mtp_excluded_gib"] - mtp_gib) < 1e-12

    # 2. Implicit up_proj -> gate_proj.signs fallback is rejected without explicit signs_alias_json
    d_imp = tmp_path / "implicit_signs_rejected"
    d_imp.mkdir()
    g = _dense_trellis(rng, 1, 16, 4, "model.layers.0.mlp.gate_proj")
    u = _dense_trellis(rng, 1, 16, 4, "model.layers.0.mlp.up_proj")
    u.pop("model.layers.0.mlp.up_proj.signs")
    save_np({**g, **u}, str(d_imp / "m.safetensors"), metadata=_meta(codebook_id="0", bpw_x2="4"))
    with pytest.raises(ValueError, match="missing .signs tensor or signs_alias"):
        UTQAdapter(d_imp)

    # 3a. Subfolder utq_config.json is validated when selecting via variant=
    d_var = tmp_path / "variant_parent"
    sub_ov = d_var / "sub_overlay"
    sub_ver = d_var / "sub_v99"
    sub_ov.mkdir(parents=True)
    sub_ver.mkdir(parents=True)
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(sub_ov / "m.safetensors"), metadata=_meta(codebook_id="0"))
    (sub_ov / "utq_config.json").write_text(json.dumps(_cfg(packaging_mode="overlay")))
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(sub_ver / "m.safetensors"), metadata=_meta(codebook_id="0"))
    (sub_ver / "utq_config.json").write_text(json.dumps(_cfg(min_reader_version=99)))
    with pytest.raises(ValueError, match="overlay"):
        resolve_adapter(d_var, variant="sub_overlay")
    with pytest.raises(ValueError, match="min_reader_version"):
        UTQAdapter(d_var, variant="sub_v99")

    # 3b. Indexed nested variant (sub/model.safetensors.index.json -> weights/m.safetensors) still validates sub/utq_config.json
    sub_idx = d_var / "sub_idx"
    (sub_idx / "weights").mkdir(parents=True)
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(sub_idx / "weights" / "m.safetensors"), metadata=_meta(codebook_id="0"))
    (sub_idx / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "proj.trellis": "weights/m.safetensors",
            "proj.scales": "weights/m.safetensors",
            "proj.signs": "weights/m.safetensors",
        },
    }))
    (sub_idx / "utq_config.json").write_text(json.dumps(_cfg(packaging_mode="overlay")))
    with pytest.raises(ValueError, match="overlay"):
        resolve_adapter(d_var, variant="sub_idx")

    # 3c. packaging_mode: overlay in config.json quantization_config is rejected even without quant_method/format
    d_qov = tmp_path / "hf_qcfg_overlay"
    d_qov.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_qov / "m.safetensors"), metadata=_meta(codebook_id="0"))
    (d_qov / "config.json").write_text(json.dumps({"quantization_config": {"packaging_mode": "overlay"}}))
    with pytest.raises(ValueError, match="overlay"):
        UTQAdapter(d_qov)

    # 4. utq_config.json tensors entries, omissions, ragged sets, and layers/shard_sha256 path traversal fail closed
    for label, bad_entry in (
        ("cfg_bpw_mismatch", {"shard": "m.safetensors", "bpw_x2": 6}),
        ("cfg_cb_mismatch", {"shard": "m.safetensors", "codebook_id": 1}),
        ("cfg_orig_mismatch", {"shard": "m.safetensors", "orig_shape": [16, 128]}),
    ):
        d_mc = tmp_path / label
        d_mc.mkdir()
        save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_mc / "m.safetensors"), metadata=_meta(codebook_id="0", bpw_x2="4"))
        (d_mc / "utq_config.json").write_text(json.dumps(_cfg(tensors={"proj": bad_entry})))
        with pytest.raises(ValueError, match="contradicts shard"):
            UTQAdapter(d_mc)

    d_empty_t = tmp_path / "cfg_empty_tensors"
    d_empty_t.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_empty_t / "m.safetensors"), metadata=_meta(codebook_id="0"))
    (d_empty_t / "utq_config.json").write_text(json.dumps(_cfg(tensors={})))
    with pytest.raises(ValueError, match="missing loaded UTQ"):
        UTQAdapter(d_empty_t)

    d_rag_mc = tmp_path / "cfg_rag_mismatch"
    d_rag_mc.mkdir()
    save_np(
        _ragged_tensors(rng, "rag"),
        str(d_rag_mc / "m.safetensors"),
        metadata=_meta(required_features_json='["lsb_ring","packed_1bit_u32_signs","per_expert_bpw"]'),
    )
    (d_rag_mc / "utq_config.json").write_text(json.dumps(_cfg(
        required_features=["lsb_ring", "packed_1bit_u32_signs", "per_expert_bpw"],
        tensors={"rag": {"shard": "m.safetensors", "per_expert": True, "bpw_x2_set": [4], "codebook_id_set": [0, 2]}},
    )))
    with pytest.raises(ValueError, match="bpw_x2_set"):
        UTQAdapter(d_rag_mc)

    for trav_lbl, trav_kw in (
        ("trav_layers", {"layers": {"0": {"shard": "../evil.safetensors"}}}),
        ("trav_sha", {"shard_sha256": {"../evil.safetensors": "0" * 64}}),
    ):
        d_tr = tmp_path / trav_lbl
        d_tr.mkdir()
        save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_tr / "m.safetensors"), metadata=_meta(codebook_id="0"))
        (d_tr / "utq_config.json").write_text(json.dumps(_cfg(**trav_kw)))
        with pytest.raises(ValueError, match="unsafe"):
            UTQAdapter(d_tr)

    # 5. Plain HF folder with a symlinked index loads; MLX (even with a stale utq_config.json) and UTQ folders reject it
    ext_dir = tmp_path / "external_idx"
    ext_dir.mkdir()
    hf_dir = tmp_path / "plain_hf_symlink_idx"
    hf_dir.mkdir()
    save_file({"model.norm.weight": torch.ones((16,), dtype=torch.bfloat16)}, str(hf_dir / "model.safetensors"))
    ext_idx = ext_dir / "model.safetensors.index.json"
    ext_idx.write_text(json.dumps({"weight_map": {"model.norm.weight": "model.safetensors"}}))
    (hf_dir / "model.safetensors.index.json").symlink_to(ext_idx)
    ad_hf = resolve_adapter(hf_dir)
    assert isinstance(ad_hf, HFQuantAdapter)

    mlx_dir = tmp_path / "mlx_stale_symlink_idx"
    mlx_dir.mkdir()
    save_file({
        "l0.weight": torch.zeros((16, 16), dtype=torch.uint32),
        "l0.scales": torch.ones((16, 2), dtype=torch.float16),
        "l0.biases": torch.zeros((16, 2), dtype=torch.float16),
    }, str(mlx_dir / "model.safetensors"))
    ext_mlx_idx = ext_dir / "mlx.safetensors.index.json"
    ext_mlx_idx.write_text(json.dumps({
        "weight_map": {
            "l0.weight": "model.safetensors",
            "l0.scales": "model.safetensors",
            "l0.biases": "model.safetensors",
        },
    }))
    (mlx_dir / "model.safetensors.index.json").symlink_to(ext_mlx_idx)
    (mlx_dir / "utq_config.json").write_text(json.dumps(_cfg()))
    (mlx_dir / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64}}))
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        resolve_adapter(mlx_dir)
    (mlx_dir / "model.safetensors.index.json").unlink()
    (mlx_dir / "model.safetensors.index.json").write_text(ext_mlx_idx.read_text())
    assert isinstance(resolve_adapter(mlx_dir), MLXAdapter)

    # Unindexed nested UTQ checkpoint (sub/utq_config.json + sub/weights/m.safetensors) still validates sub/utq_config.json
    d_unidx_nested = tmp_path / "unindexed_nested"
    (d_unidx_nested / "sub" / "weights").mkdir(parents=True)
    save_np(
        _dense_trellis(rng, 1, 16, 4, "proj"),
        str(d_unidx_nested / "sub" / "weights" / "m.safetensors"),
        metadata=_meta(codebook_id="0"),
    )
    (d_unidx_nested / "sub" / "utq_config.json").write_text(json.dumps(_cfg(min_reader_version=99)))
    with pytest.raises(ValueError, match="min_reader_version"):
        UTQAdapter(d_unidx_nested, variant="sub")
    with pytest.raises(ValueError, match="min_reader_version"):
        resolve_adapter(d_unidx_nested, variant="sub")

    utq_ext_idx = tmp_path / "utq_symlink_idx"
    utq_ext_idx.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(utq_ext_idx / "model.safetensors"), metadata=_meta(codebook_id="0"))
    ext_utq_idx = ext_dir / "utq.safetensors.index.json"
    ext_utq_idx.write_text(json.dumps({
        "weight_map": {
            "proj.trellis": "model.safetensors",
            "proj.scales": "model.safetensors",
            "proj.signs": "model.safetensors",
        },
    }))
    (utq_ext_idx / "model.safetensors.index.json").symlink_to(ext_utq_idx)
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        resolve_adapter(utq_ext_idx)

    # 6. Root utq_config.json does not leak into subfolder variant= selections (plain BF16 or second UTQ release)
    multi = tmp_path / "multi_variant_root"
    (multi / "bf16").mkdir(parents=True)
    (multi / "utq_sub").mkdir(parents=True)
    save_np(_dense_trellis(rng, 1, 16, 4, "root_proj"), str(multi / "model-utq.safetensors"), metadata=_meta(codebook_id="0"))
    (multi / "utq_config.json").write_text(json.dumps(_cfg(tensors={"root_proj": {"shard": "model-utq.safetensors"}})))
    save_file({"model.norm.weight": torch.ones((16,), dtype=torch.bfloat16)}, str(multi / "bf16" / "model.safetensors"))
    save_np(_dense_trellis(rng, 1, 16, 4, "sub_proj"), str(multi / "utq_sub" / "model-sub.safetensors"), metadata=_meta(codebook_id="0"))
    (multi / "utq_sub" / "utq_config.json").write_text(json.dumps(_cfg(tensors={"sub_proj": {"shard": "model-sub.safetensors"}})))

    ad_bf16 = resolve_adapter(multi, variant="bf16")
    assert isinstance(ad_bf16, HFQuantAdapter)
    ad_sub = resolve_adapter(multi, variant="utq_sub")
    assert isinstance(ad_sub, UTQAdapter)
    assert "sub_proj.weight" in ad_sub.list_tensors()

    # 7. Plain subfolder beside UTQ subfolder with root utq_config.json (with or without tensors list) loads as HFQuant;
    #    aux-only UTQ subdir (schema_version=utq.v1) and nested indexed UTQ subdir still validate root utq_config.json
    sib = tmp_path / "sibling_subfolders"
    (sib / "utq").mkdir(parents=True)
    (sib / "bf16").mkdir(parents=True)
    (sib / "aux_utq").mkdir(parents=True)
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(sib / "utq" / "model.safetensors"), metadata=_meta(codebook_id="0"))
    save_file({"model.norm.weight": torch.ones((16,), dtype=torch.bfloat16)}, str(sib / "bf16" / "model.safetensors"))
    aux_nf4 = torch.from_numpy(rng.integers(0, 256, size=(4, 64), dtype=np.uint8))
    aux_sc = torch.from_numpy((rng.random((4, 2), dtype=np.float32) * 0.2 + 0.01).astype(np.float16))
    save_file(
        {"model.layers.2.eh_proj.weight": aux_nf4, "model.layers.2.eh_proj.weight_scale": aux_sc},
        str(sib / "aux_utq" / "aux.safetensors"),
        metadata={"schema_version": "utq.v1", "utq_role": "aux"},
    )
    cfg_no_tensors = _cfg()
    cfg_no_tensors.pop("tensors", None)
    for cfg_obj in (_cfg(tensors={"proj": {"shard": "utq/model.safetensors"}}), cfg_no_tensors):
        (sib / "utq_config.json").write_text(json.dumps(cfg_obj))
        assert isinstance(resolve_adapter(sib, variant="bf16"), HFQuantAdapter)
    ad_aux = resolve_adapter(sib, variant="aux_utq")
    assert isinstance(ad_aux, UTQAdapter)
    assert ad_aux.tensor_kind("model.layers.2.eh_proj.weight") == "nf4_gs64"
    (sib / "utq_config.json").write_text(json.dumps(_cfg(min_reader_version=99)))
    with pytest.raises(ValueError, match="min_reader_version"):
        resolve_adapter(sib, variant="aux_utq")

    # Nested UTQ index (utq/model.safetensors.index.json) with sole utq_config.json at root still validates root
    d_nidx = tmp_path / "nested_utq_idx_root_cfg"
    (d_nidx / "utq").mkdir(parents=True)
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_nidx / "utq" / "m.safetensors"), metadata=_meta(codebook_id="0"))
    (d_nidx / "utq" / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"proj.trellis": "m.safetensors", "proj.scales": "m.safetensors", "proj.signs": "m.safetensors"},
    }))
    (d_nidx / "utq_config.json").write_text(json.dumps(_cfg(min_reader_version=99)))
    with pytest.raises(ValueError, match="min_reader_version"):
        resolve_adapter(d_nidx, variant="utq")

    # 8. Indexed root checkpoint still validates root utq_config.json even if weights/ has its own clean utq_config.json
    idx_root = tmp_path / "indexed_root_override"
    (idx_root / "weights").mkdir(parents=True)
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(idx_root / "weights" / "m.safetensors"), metadata=_meta(codebook_id="0"))
    (idx_root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "proj.trellis": "weights/m.safetensors",
            "proj.scales": "weights/m.safetensors",
            "proj.signs": "weights/m.safetensors",
        },
    }))
    (idx_root / "weights" / "utq_config.json").write_text(json.dumps(_cfg(tensors={"proj": {"shard": "m.safetensors"}})))
    (idx_root / "utq_config.json").write_text(json.dumps(_cfg(min_reader_version=99)))
    with pytest.raises(ValueError, match="min_reader_version"):
        UTQAdapter(idx_root)
    with pytest.raises(ValueError, match="min_reader_version"):
        resolve_adapter(idx_root)


def test_u8_weight_and_shard_sha256_guards(tmp_path: Path, monkeypatch):
    from quant.kl_eval.loaders import utq_adapter as ua

    rng = np.random.default_rng(707)

    # 1. U8 .weight without .weight_scale fails closed across arbitrary prefixes/shapes,
    #    while plain U8 masks and F8_E4M3 + U8 UE8M0 scales still load cleanly
    d_u8_ok = tmp_path / "u8_plain_mask"
    d_u8_ok.mkdir()
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_u8_ok / "t.safetensors"), metadata=_meta(codebook_id="0"))
    nf4_w = torch.from_numpy(rng.integers(0, 256, size=(4, 64), dtype=np.uint8))
    nf4_s = torch.from_numpy((rng.random((4, 2), dtype=np.float32) * 0.2 + 0.01).astype(np.float16))
    save_file({
        "model.state_mask": torch.tensor([1, 0, 1, 0], dtype=torch.uint8),
        "model.layers.0.aux_proj.weight": nf4_w,
        "model.layers.0.aux_proj.weight_scale": nf4_s,
        "model.layers.0.fp8_proj.weight": torch.ones((4, 8), dtype=torch.float8_e4m3fn),
        "model.layers.0.fp8_proj.scale": torch.full((4, 2), 128, dtype=torch.uint8),
    }, str(d_u8_ok / "a.safetensors"))
    ad_u8_ok = UTQAdapter(d_u8_ok)
    assert ad_u8_ok.tensor_kind("model.state_mask") == "plain"
    assert ad_u8_ok.load_tensor("model.state_mask").dtype == torch.uint8
    assert ad_u8_ok.tensor_kind("model.layers.0.aux_proj.weight") == "nf4_gs64"
    assert ad_u8_ok.tensor_kind("model.layers.0.fp8_proj.weight") == "fp8_passthrough"

    for lbl, tname, shape in (
        ("u8_weight_2d", "model.layers.0.mlp.gate_proj.weight", (4, 64)),
        ("u8_weight_small", "foo.weight", (4, 8)),
        ("u8_weight_1d", "bar.weight", (16,)),
    ):
        d_bad = tmp_path / lbl
        d_bad.mkdir()
        save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(d_bad / "t.safetensors"), metadata=_meta(codebook_id="0"))
        save_file({tname: torch.zeros(shape, dtype=torch.uint8)}, str(d_bad / "a.safetensors"))
        with pytest.raises(ValueError, match="missing companion"):
            UTQAdapter(d_bad)
        with pytest.raises(ValueError, match="missing companion"):
            resolve_adapter(d_bad)

    # 2. shard_sha256 verification: exact match (case-insensitive hex), verify_shard_sha256=False,
    #    unloaded sibling skip, multi-subdir configs, HF Hub symlink, and zero-hash detection;
    #    mismatch, null/malformed digest, omitted loaded shard, duplicate alias mismatch, and root mismatch fail
    d_sha = tmp_path / "sha_ok"
    d_sha.mkdir()
    t_path = d_sha / "t.safetensors"
    a_path = d_sha / "a.safetensors"
    save_np(_dense_trellis(rng, 1, 16, 4, "proj"), str(t_path), metadata=_meta(codebook_id="0"))
    save_file({"model.norm.weight": torch.ones((16,), dtype=torch.bfloat16)}, str(a_path))
    t_sha = hashlib.sha256(t_path.read_bytes()).hexdigest()
    a_sha = hashlib.sha256(a_path.read_bytes()).hexdigest()
    bad_t_sha = ("0" if t_sha[0] != "0" else "1") + t_sha[1:]

    (d_sha / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "t.safetensors"}},
        shard_sha256={"t.safetensors": t_sha.upper(), "a.safetensors": a_sha},
    )))
    hash_calls: list[Path] = []
    orig_sha = ua._sha256_file
    def _spy_sha(path: Path, cache=None) -> str:
        hash_calls.append(Path(path))
        return orig_sha(path, cache)
    monkeypatch.setattr(ua, "_sha256_file", _spy_sha)
    assert is_utq_checkpoint(d_sha)
    assert hash_calls == []
    assert isinstance(resolve_adapter(d_sha), UTQAdapter)
    assert len(hash_calls) == 2

    # Unloaded sibling entries (absent or present) in shard_sha256 are NOT hashed when only loaded shards are checked
    hash_calls.clear()
    (d_sha / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "t.safetensors"}},
        shard_sha256={"t.safetensors": t_sha, "a.safetensors": a_sha, "unloaded_sibling.safetensors": bad_t_sha},
    )))
    assert isinstance(UTQAdapter(d_sha), UTQAdapter)
    assert len(hash_calls) == 2

    for lbl, sha_map, pattern in (
        ("wrong_hex", {"t.safetensors": bad_t_sha, "a.safetensors": a_sha}, "mismatch"),
        ("null_map", None, "JSON object"),
        ("malformed_hex", {"t.safetensors": "not-a-sha", "a.safetensors": a_sha}, "expected 64-hex"),
        ("non_str_hex", {"t.safetensors": 123, "a.safetensors": a_sha}, "expected 64-hex"),
        ("empty_map", {}, "missing loaded shard"),
        ("omitted_loaded", {"t.safetensors": t_sha}, "missing loaded shard"),
        ("dup_alias_mismatch", {"t.safetensors": t_sha, "./t.safetensors": bad_t_sha, "a.safetensors": a_sha}, "mismatch"),
    ):
        (d_sha / "utq_config.json").write_text(json.dumps(_cfg(
            tensors={"proj": {"shard": "t.safetensors"}},
            shard_sha256=sha_map,
        )))
        with pytest.raises(ValueError, match=pattern):
            UTQAdapter(d_sha)
        with pytest.raises(ValueError, match=pattern):
            resolve_adapter(d_sha)

    # verify_shard_sha256=False skips content hashing (while still enforcing config JSON/hex schema)
    hash_calls.clear()
    (d_sha / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "t.safetensors"}},
        shard_sha256={"t.safetensors": bad_t_sha, "a.safetensors": a_sha},
    )))
    assert isinstance(UTQAdapter(d_sha, verify_shard_sha256=False), UTQAdapter)
    assert hash_calls == []

    # Non-UTQ folder resolution never hashes
    d_plain = tmp_path / "plain_bf16"
    d_plain.mkdir()
    save_file({"model.norm.weight": torch.ones((16,), dtype=torch.bfloat16)}, str(d_plain / "model.safetensors"))
    assert isinstance(resolve_adapter(d_plain), HFQuantAdapter)
    assert hash_calls == []

    # Multi-subdir indexed checkpoint with per-directory utq_config.json + shard_sha256 loads cleanly
    d_multi = tmp_path / "multi_sub_sha"
    (d_multi / "a").mkdir(parents=True)
    (d_multi / "b").mkdir(parents=True)
    (d_multi / "a" / "x.safetensors").write_bytes(t_path.read_bytes())
    (d_multi / "b" / "y.safetensors").write_bytes(a_path.read_bytes())
    (d_multi / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "proj.trellis": "a/x.safetensors",
            "proj.scales": "a/x.safetensors",
            "proj.signs": "a/x.safetensors",
            "model.norm.weight": "b/y.safetensors",
        },
    }))
    (d_multi / "a" / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "x.safetensors"}},
        shard_sha256={"x.safetensors": t_sha},
    )))
    cfg_b = _cfg(shard_sha256={"y.safetensors": a_sha})
    cfg_b.pop("tensors", None)
    (d_multi / "b" / "utq_config.json").write_text(json.dumps(cfg_b))
    assert isinstance(resolve_adapter(d_multi), UTQAdapter)

    # HF Hub snapshots/<rev>/ -> ../../blobs/<digest> symlink verifies against real blob bytes
    hub = tmp_path / "hf_hub_sha"
    snap = hub / "snapshots" / "rev1"
    blobs = hub / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir(parents=True)
    blob_t = blobs / t_sha
    blob_t.write_bytes(t_path.read_bytes())
    (snap / "t.safetensors").symlink_to(Path("..") / ".." / "blobs" / t_sha)
    (snap / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "t.safetensors"}},
        shard_sha256={"t.safetensors": t_sha},
    )))
    assert isinstance(resolve_adapter(snap), UTQAdapter)
    (snap / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "t.safetensors"}},
        shard_sha256={"t.safetensors": bad_t_sha},
    )))
    with pytest.raises(ValueError, match="mismatch"):
        resolve_adapter(snap)

    # HF Hub 2.x shared blob store double-symlink:
    # <hub>/models--org--repo/snapshots/<rev>/t.safetensors -> ../../blobs/<etag> -> ../../blobs/<xx>/<sha>
    shared_hub = tmp_path / "hf_shared_hub"
    shared_blob = shared_hub / "blobs" / t_sha[:2] / t_sha
    shared_blob.parent.mkdir(parents=True)
    shared_blob.write_bytes(t_path.read_bytes())
    repo_cache = shared_hub / "models--org--repo"
    (repo_cache / "blobs").mkdir(parents=True)
    (repo_cache / "snapshots" / "rev2").mkdir(parents=True)
    (repo_cache / "blobs" / t_sha).symlink_to(Path("..") / ".." / "blobs" / t_sha[:2] / t_sha)
    (repo_cache / "snapshots" / "rev2" / "t.safetensors").symlink_to(Path("..") / ".." / "blobs" / t_sha)
    (repo_cache / "snapshots" / "rev2" / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "t.safetensors"}},
        shard_sha256={"t.safetensors": t_sha},
    )))
    assert isinstance(resolve_adapter(repo_cache / "snapshots" / "rev2"), UTQAdapter)
    # Non-models-- parent must NOT traverse to ../blobs
    non_hub = tmp_path / "not_hf_shared"
    non_blob = non_hub / "blobs" / t_sha[:2] / t_sha
    non_blob.parent.mkdir(parents=True)
    non_blob.write_bytes(t_path.read_bytes())
    bad_snap = non_hub / "plain_dir" / "snapshots" / "rev2"
    bad_snap.mkdir(parents=True)
    (bad_snap / "t.safetensors").symlink_to(non_blob)
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        resolve_adapter(bad_snap)

    # Root utq_config.json with wrong shard_sha256 is still enforced on indexed weights/ subdir
    idx_sha = tmp_path / "indexed_root_sha"
    (idx_sha / "weights").mkdir(parents=True)
    w_path = idx_sha / "weights" / "m.safetensors"
    w_path.write_bytes(t_path.read_bytes())
    (idx_sha / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "proj.trellis": "weights/m.safetensors",
            "proj.scales": "weights/m.safetensors",
            "proj.signs": "weights/m.safetensors",
        },
    }))
    (idx_sha / "weights" / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "m.safetensors"}},
        shard_sha256={"m.safetensors": t_sha},
    )))
    (idx_sha / "utq_config.json").write_text(json.dumps(_cfg(
        tensors={"proj": {"shard": "weights/m.safetensors"}},
        shard_sha256={"weights/m.safetensors": bad_t_sha},
    )))
    with pytest.raises(ValueError, match="mismatch"):
        resolve_adapter(idx_sha)
