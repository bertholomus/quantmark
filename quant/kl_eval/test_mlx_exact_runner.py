"""Exact full-vocab scoring of local MLX folders: tiny Muse Glimmer checkpoint with affine, TCQ and plain tensors."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from quant.kl_eval import exact_runner as er
from quant.kl_eval.loaders.mlx_adapter import dequant_mlx_affine
from quant.kl_eval.loaders.mlx_tcq import tcq_weight
from quant.kl_eval.test_mlx_adapter import pack_mlx, quantize_np

H, V, N_TCQ = 128, 320, 40
TEXT = dict(model_type="muse_glimmer_text", hidden_size=H, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=V, sliding_window=16,
            layer_types=["sliding_attention", "full_attention"], layer_rope_theta=[500000.0, 0],
            tie_word_embeddings=False, pad_token_id=0, bos_token_id=1, eos_token_id=2)
VISION = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
              layer_types=["full_attention"])


def _tiny_mlx_glimmer(d):
    """Write a small MLX-style Glimmer folder; return the reference transformers model with the same weights."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("transformers.models.muse_glimmer")
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
           "text_config": TEXT, "vision_config": VISION, "out_hidden_size": 128, "projector_hidden_size": 64}
    (d / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    ref = transformers.AutoModelForImageTextToText.from_config(
        transformers.AutoConfig.from_pretrained(str(d)), dtype=torch.bfloat16).eval()  # keeps fp32 rotary tables
    rng = np.random.default_rng(0)
    q, trellis, out = {"bits": 4, "group_size": 32, "mode": "affine"}, {}, {}
    with torch.no_grad():
        for name, p in ref.named_parameters():
            mlx = name.replace("model.language_model.", "language_model.model.").replace("lm_head.", "language_model.lm_head.")
            mlx = mlx.removeprefix("model.") if name.startswith("model.vision") else mlx
            mod = mlx.removesuffix(".weight")
            if ".vision_tower." in name:
                out[mlx] = torch.zeros(3, 5)  # MLX layout differs; must not be read
            elif mlx.endswith("mlp.up_proj.weight"):
                o, i = p.shape  # trellis layout: [out / 32, in / 16, 2, n / 2]
                raw = rng.integers(0, 2**32, (o // 32, i // 16, 2, N_TCQ // 2), dtype=np.uint64).astype(np.uint32)
                suh, svh = torch.randn(i) * 0.05, torch.randn(o) * 0.05
                out.update({f"{mod}.trellis": torch.from_numpy(raw.view(np.int32)), f"{mod}.suh": suh, f"{mod}.svh": svh})
                trellis[mod] = N_TCQ
                p.copy_(tcq_weight(raw, suh, svh, n=N_TCQ, dtype=torch.bfloat16))
            elif p.ndim == 2 and "language_model" in mlx:
                bits = 3 if "down_proj" in mlx else 4
                codes, s, b = quantize_np(p.float().numpy(), bits, 32)
                packed = pack_mlx(codes, bits)
                s, b = torch.from_numpy(s), torch.from_numpy(b)
                out.update({mlx: torch.from_numpy(packed.view(np.int32).copy()), f"{mod}.scales": s, f"{mod}.biases": b})
                if bits != 4:
                    q[mod] = {"bits": bits, "group_size": 32}
                p.copy_(dequant_mlx_affine(packed, s, b, bits=bits, group_size=32, dtype=torch.bfloat16))
            else:
                out[mlx] = p.detach().clone()
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({**cfg, "quantization": q, "trellis": trellis}))
    return ref


def _logits(ref, ids):
    with torch.no_grad():
        return ref(input_ids=torch.from_numpy(ids)[None], use_cache=False).logits[0]


def test_mlx_folder_scores_like_the_dequantized_model(tmp_path):
    ref = _tiny_mlx_glimmer(tmp_path / "m")
    run, close = er.make_mlx_row_logit_fn(tmp_path / "m", device="cpu")
    ids = np.arange(3, 43, dtype=np.int64)
    pos = np.array([5, 17, 38])
    got = run(ids, pos)
    close()
    assert torch.equal(got, _logits(ref, ids)[torch.from_numpy(pos)])


def test_mlx_folder_with_missing_or_extra_decoder_tensors_is_refused(tmp_path):
    from safetensors.torch import load_file

    _tiny_mlx_glimmer(tmp_path / "m")
    f = str(tmp_path / "m" / "model.safetensors")
    full = load_file(f)
    norm = "language_model.model.norm.weight"
    save_file({k: v for k, v in full.items() if k != norm}, f)
    with pytest.raises(ValueError, match="missing 1 required"):
        er.make_mlx_row_logit_fn(tmp_path / "m", device="cpu")
    save_file({**full, "language_model.model.layers.9.mlp.extra.weight": torch.zeros(2)}, f)
    with pytest.raises(ValueError, match="unmapped decoder"):
        er.make_mlx_row_logit_fn(tmp_path / "m", device="cpu")


GEMMA = dict(model_type="gemma4_text", hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=2,
             head_dim=16, global_head_dim=16, num_experts=4, top_k_experts=2, enable_moe_block=True, vocab_size=V,
             vocab_size_per_layer_input=V, hidden_size_per_layer_input=0, num_kv_shared_layers=0, sliding_window=16,
             layer_types=["sliding_attention", "full_attention"], tie_word_embeddings=True, use_cache=False,
             pad_token_id=0, bos_token_id=2, eos_token_id=1)


def test_mlx_stacked_experts_fill_the_fused_gate_up_tensor(tmp_path):
    pytest.importorskip("transformers.models.gemma4")
    d = tmp_path / "g"
    d.mkdir()
    cfg = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "text_config": GEMMA}
    (d / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    ref = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
    ref = type(ref)._from_config(ref.config, dtype=torch.bfloat16).eval()
    out = {}

    def put(mod, p):  # quantize [.., out, in] to 4 bit; return what the loader must produce
        rows = p.float().numpy().reshape(-1, p.shape[-1])
        codes, s, b = quantize_np(rows, 4, 32)
        lead = p.shape[:-1]
        w, s, b = (np.asarray(x).reshape(*lead, -1) for x in (pack_mlx(codes, 4), s, b))
        out.update({f"{mod}.weight": torch.from_numpy(w.view(np.int32).copy()),
                    f"{mod}.scales": torch.from_numpy(s.copy()), f"{mod}.biases": torch.from_numpy(b.copy())})
        return dequant_mlx_affine(w, s, b, bits=4, group_size=32, dtype=torch.bfloat16)

    with torch.no_grad():
        for name, p in ref.named_parameters():
            if p.ndim == 3:
                p.normal_(0, 0.05)
            mlx = "language_model." + name
            if name.endswith(".experts.gate_up_proj"):
                base = mlx.replace("gate_up_proj", "switch_glu.")
                p.copy_(torch.cat([put(base + n, half) for n, half in zip(("gate_proj", "up_proj"), p.chunk(2, dim=1))], 1))
            elif name.endswith(".experts.down_proj"):
                p.copy_(put(mlx.replace("down_proj", "switch_glu.down_proj"), p))
            elif p.ndim == 2 and name.endswith("_proj.weight"):
                p.copy_(put(mlx.removesuffix(".weight"), p))
            else:
                out[mlx] = p.detach().clone()
        for name, b in ref.named_buffers():
            if name.endswith("layer_scalar"):
                b.fill_(0.75)
                out["language_model." + name] = b.detach().clone()
    assert sum(".switch_glu.up_proj.weight" in k for k in out) == 2
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({**cfg, "quantization": {"bits": 4, "group_size": 32}}))
    ids, pos = np.arange(3, 43, dtype=np.int64), np.array([5, 17, 38])
    run, close = er.make_mlx_row_logit_fn(d, device="cpu")
    got = run(ids, pos)
    close()
    assert torch.equal(got, _logits(ref, ids)[torch.from_numpy(pos)])

    del out["language_model.model.layers.1.experts.switch_glu.up_proj.weight"]
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    with pytest.raises(ValueError):
        er.make_mlx_row_logit_fn(d, device="cpu")


@pytest.mark.parametrize("fmt", [["--format", "mlx"], ["--quant-format", "mlx"],
                                 ["--quant-format", "mlx", "--format", "hf"]])
@pytest.mark.parametrize("given", [[], ["--disk-size-gib", "1.0"], ["--effective-bpw", "4.5"]])
def test_mlx_eval_needs_explicit_size_and_bpw(monkeypatch, capsys, fmt: list[str], given: list[str]) -> None:
    """The generic header report inflates the bpw of MLX folders, so an MLX eval must not fall back to it."""
    def _no_measure(**_):
        raise AssertionError("auto-measure must not run for MLX")

    monkeypatch.setattr(er, "_auto_measure_footprint", _no_measure)
    with pytest.raises(SystemExit) as e:
        er.run_exact_full_standard_cli(["--model", "muse-glimmer-30b", "--quant", "org/Model-MLX", *fmt,
                                        "--commit-sha", "a" * 40, "--out", "unused.json", *given])
    assert e.value.code == 2
    assert "--disk-size-gib and --effective-bpw" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["auto", "mlx"])
def test_verify_fast_dispatches_mlx(tmp_path: Path, monkeypatch, backend: str) -> None:
    """`verify-fast` loads an `mlx` submission with the MLX path, not the generic HF one."""
    from quant.kl_eval import verify_fast as vf

    sub = tmp_path / "sub.json"
    sub.write_text(json.dumps({
        "model_family": "muse-glimmer-30b", "format": "mlx", "hf_repo": "org/Model-MLX",
        "commit_sha": "a" * 40, "quant_file": "", "slug": "model-mlx",
    }), encoding="utf-8")
    seen: dict = {}

    def _row_fn(ids, mask):
        raise AssertionError("scoring is stubbed")

    def _make_mlx(art, *, variant=None, device="auto"):
        seen.update(art=art, variant=variant, device=device)
        return _row_fn, lambda: seen.update(closed=True)

    def _verify(**kwargs):
        seen["row_fn"] = kwargs["row_logit_fn"]
        return {"status": "verified"}

    monkeypatch.setattr(vf.er, "ensure_public_exact_teacher_pack", lambda **_: tmp_path)
    monkeypatch.setattr(vf.tp, "load_public_exact_teacher_pack", lambda _: ({}, [], None, None, None, None))
    monkeypatch.setattr(vf.er, "make_mlx_row_logit_fn", _make_mlx)
    monkeypatch.setattr(vf, "verify_submission_fast", _verify)

    rc = vf.main([str(sub), "--backend", backend, "--local-path", str(tmp_path), "--device", "cpu"])
    assert rc == 0
    assert Path(seen["art"]) == tmp_path
    assert seen["variant"] is None and seen["device"] == "cpu"
    assert seen["row_fn"] is _row_fn and seen["closed"] is True
