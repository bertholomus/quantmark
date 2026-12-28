"""Local MLX safetensors adapter (mlx-lm / mlx-vlm affine quantization, optional caller-supplied decoder).

MLX stores each quantized linear as ``<module>.weight`` (uint32, values packed as one little-endian bit
stream per row), ``<module>.scales`` and ``<module>.biases`` (one pair per group of ``group_size`` input
columns), with ``bits`` / ``group_size`` from ``config.json`` ``quantization`` (global defaults plus optional
per-module overrides). Dequantized weight = ``q * scale + bias``. Mixed-precision builds (per-module bits /
group sizes) and stacked MoE experts (``[E, out, in]``) are supported. Tensor names are returned as stored.

Detection is deliberately narrow: an MLX ``quantization`` block (or a ``quantization_config`` with ``bits`` and
``group_size`` but no ``quant_method``) AND MLX-style ``<module>.weight`` + ``<module>.scales`` tensors, with no
AWQ/GPTQ-style ``qweight`` / ``qzeros`` / ``g_idx`` tensors. AWQ, GPTQ and other ``quant_method`` checkpoints keep
going to HFQuantAdapter. Non-affine MLX modes (for example mxfp4 / nvfp4) are refused unless a ``dequant_fn`` is
supplied, mirroring EXL3Adapter. LayerFit TCQ trellis-coded linears (``<module>.trellis`` / ``.suh`` / ``.svh``,
listed in config.json ``"trellis"``; the model repos ship a Metal decoder as remote code) are decoded on CPU by
``mlx_tcq``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from safetensors import safe_open

from ..inspect_quant import local_files, one_variant, select_safetensors, st_report
from .base import EVAL_BACKEND_DEQUANT_REF, AdapterSpec, QuantAdapter
from .mlx_tcq import tcq_weight
from .utq_adapter import _check_safe_rel_path, _selected_shards_and_index, _variant_config_dirs

MLX_AFFINE_BITS: frozenset[int] = frozenset({2, 3, 4, 5, 6, 8})


def unpack_mlx_bits(packed: np.ndarray, bits: int, n_in: int) -> np.ndarray:
    """Unpack MLX uint32-packed codes ``[..., n_in * bits / 32]`` into uint8 codes ``[..., n_in]``.

    MLX packs every row as one contiguous little-endian bit stream (2/4/8 bits: whole values per uint32;
    3/5/6 bits: 8 values per 3/5/6 bytes), so value i of a row occupies bits [i*bits, (i+1)*bits)."""
    if bits not in MLX_AFFINE_BITS:
        raise ValueError(f"Unsupported MLX affine bits={bits}")
    p = np.ascontiguousarray(packed, dtype="<u4")
    if p.shape[-1] * 32 != n_in * bits:
        raise ValueError(f"Packed width {p.shape[-1]} does not match n_in={n_in} at {bits} bits")
    lead = p.shape[:-1]
    stream = np.unpackbits(p.view(np.uint8).reshape(*lead, -1), axis=-1, bitorder="little")
    stream = stream.reshape(*lead, n_in, bits).astype(np.uint8)
    weights = (1 << np.arange(bits, dtype=np.uint16)).astype(np.uint16)
    return (stream * weights).sum(axis=-1).astype(np.uint8)


def dequant_mlx_affine(
    weight_u32: np.ndarray | torch.Tensor,
    scales: np.ndarray | torch.Tensor,
    biases: np.ndarray | torch.Tensor,
    *,
    bits: int,
    group_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize one MLX affine tensor (2D or stacked 3D) to ``dtype``; math in float32."""
    to_np = lambda t: t.detach().cpu().float().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, np.float32)
    w = weight_u32.cpu().numpy().view(np.uint32) if isinstance(weight_u32, torch.Tensor) else np.asarray(weight_u32)
    s, b = to_np(scales), to_np(biases)
    n_in = w.shape[-1] * 32 // bits
    if s.shape[-1] * group_size != n_in or s.shape != b.shape or s.shape[:-1] != w.shape[:-1]:
        raise ValueError(f"MLX scale grid {s.shape} / biases {b.shape} do not match weight {w.shape} "
                         f"at bits={bits} group_size={group_size}")
    q = unpack_mlx_bits(w, bits, n_in).astype(np.float32)
    q = q.reshape(*q.shape[:-1], n_in // group_size, group_size)
    out = q * s[..., None] + b[..., None]
    return torch.from_numpy(out.reshape(*w.shape[:-1], n_in)).to(dtype)


def _index_of(files: dict[str, Any], variant: str | None) -> str | None:
    """The index that ``select_safetensors`` will pick, or ``None`` for a checkpoint without one."""
    indexes = [p for p in files if p.endswith(".safetensors.index.json")]
    return one_variant(indexes, variant) if indexes else None


def _has_config(d: Path) -> bool:
    return (d / "config.json").is_file() or (d / "config.json").is_symlink()


def _check_config(ckpt_dir: Path, cfg_dir: Path) -> None:
    rel = str((cfg_dir / "config.json").relative_to(ckpt_dir))
    _check_safe_rel_path(ckpt_dir, rel, f"config {rel!r}")


def _locate(ckpt_dir: Path, variant: str | None) -> tuple[dict[str, Any], Path]:
    """``(local files, config directory)`` of one checkpoint; each path is checked before it is read.

    An index, shard or ``config.json`` outside ``ckpt_dir`` raises ``ValueError`` (Hugging Face cache symlinks are
    allowed). A subfolder variant uses the ``config.json`` nearest to its shards, as the model skeleton does."""
    files = local_files(ckpt_dir)
    index = _index_of(files, variant)
    if index is not None:
        _check_safe_rel_path(ckpt_dir, index, f"checkpoint index {index!r}")
    shards, _ = _selected_shards_and_index(ckpt_dir, files, index or variant)
    for s in shards:
        _check_safe_rel_path(ckpt_dir, s, f"checkpoint shard {s!r}")
    cfg_dir = next((d for d in _variant_config_dirs(ckpt_dir, shards, index) if _has_config(d)), ckpt_dir)
    _check_config(ckpt_dir, cfg_dir)
    return files, cfg_dir


def refuse_outside_links(ckpt_dir: Path | str, variant: str | None = None) -> None:
    """Raise ``ValueError`` if the selected safetensors checkpoint links outside its folder, before any adapter
    reads it (Hugging Face cache symlinks are allowed).

    A plain HF folder may keep only its index outside; next to an MLX ``config.json``, or one that cannot be read
    safely, that is refused too."""
    p = Path(ckpt_dir)
    if not p.is_dir():
        return
    files = local_files(p)
    shards = [f for f in files if f.endswith(".safetensors")]
    try:
        index = _index_of(files, variant)
    except ValueError:  # no single checkpoint selected; select_safetensors reports it
        return
    if index is None and not _selected_shards_and_index(p, files, variant)[0]:  # for example a GGUF variant
        return
    if index is not None:
        try:
            _check_safe_rel_path(p, index, f"checkpoint index {index!r}")
        except ValueError:
            # The index must not be read, so its shards are unknown: look next to all of them.
            for d in filter(_has_config, _variant_config_dirs(p, shards, index)):
                try:
                    _check_config(p, d)
                    may_be_mlx = bool(mlx_quant_config(d))
                except Exception:
                    may_be_mlx = True
                if may_be_mlx:
                    raise
            for s in shards:
                _check_safe_rel_path(p, s, f"checkpoint shard {s!r}")
            return
    _locate(p, variant)


def _config(ckpt_dir: Path) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json"
    return json.loads(cfg_path.read_text()) if cfg_path.exists() else {}


_FOREIGN_QUANT_SUFFIXES = (".qweight", ".qzeros", ".g_idx", ".weight_packed", ".weight_scale", ".weight_scale_inv")


def mlx_quant_config(ckpt_dir: Path) -> dict[str, Any]:
    """The MLX quantization block from config.json, or ``{}``.

    mlx-lm / mlx-vlm write ``quantization`` (and a copy as ``quantization_config``) with ``bits`` and
    ``group_size`` and no ``quant_method``. A block with a ``quant_method`` (AWQ, GPTQ, compressed-tensors, ...)
    is never treated as MLX."""
    cfg = _config(ckpt_dir)
    for key in ("quantization", "quantization_config"):
        q = cfg.get(key)
        if isinstance(q, dict) and "bits" in q and "group_size" in q and "quant_method" not in q:
            return q
    return {}


def mlx_trellis_config(ckpt_dir: Path) -> dict[str, int]:
    """``{"<module>": n}`` from config.json ``"trellis"`` (LayerFit TCQ; n / 16 = bits per weight)."""
    t = _config(ckpt_dir).get("trellis")
    if not isinstance(t, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in t.items():
        try:
            out[str(k)] = int(v)
        except (TypeError, ValueError):
            raise ValueError(f'config.json "trellis" entry {k!r} must be an integer n, got {v!r}') from None
    return out


def _has_mlx_tensors(keys: set[str]) -> bool:
    """MLX affine layout: some ``X.weight`` with a sibling ``X.scales``, and no AWQ/GPTQ-style packed tensors."""
    if any(k.endswith(_FOREIGN_QUANT_SUFFIXES) for k in keys):
        return False
    return any(k.endswith(".scales") and f"{k[: -len('.scales')]}.weight" in keys for k in keys)


def is_mlx_checkpoint(ckpt_dir: Path | str, variant: str | None = None) -> bool:
    """True for a local folder with an MLX quantization block AND MLX-style ``.weight`` + ``.scales`` tensors."""
    p = Path(ckpt_dir)
    if not p.is_dir():
        return False
    try:
        files, cfg_dir = _locate(p, variant)
        if not mlx_quant_config(cfg_dir):
            return False
        raw, _ = select_safetensors(files, variant)
    except Exception:
        return False
    return _has_mlx_tensors(set(raw))


class MLXAdapter(QuantAdapter):
    """Layer-streamed MLX safetensors adapter (affine ``.weight/.scales/.biases``, TCQ ``.trellis/.suh/.svh``
    and unquantized tensors).

    TCQ matrices are stored padded to the next multiple of 128; ``tcq_shapes`` (``{"<module>.weight": (out, in)}``)
    crops them, otherwise the padded shape is returned (dimensions that are already multiples of 128 need
    nothing). The size report counts the cropped shape as parameters, so padding raises the bpw."""

    format_name = "mlx"

    def __init__(
        self,
        ckpt_dir: Path | str,
        *,
        dequant_fn: Callable[[dict[str, torch.Tensor], dict[str, Any], torch.device | str, torch.dtype],
                             torch.Tensor] | None = None,
        variant: str | None = None,
        kv_cache_dtype: str = "bf16",
        engram_dtype: str = "bf16",
        visibility: str = "public",
        tcq_shapes: dict[str, tuple[int, int]] | None = None,
    ):
        self.ckpt_dir = Path(ckpt_dir)
        if not self.ckpt_dir.is_dir():
            raise FileNotFoundError(f"MLX checkpoint folder not found: {self.ckpt_dir}")
        files, cfg_dir = _locate(self.ckpt_dir, variant)
        self._q = mlx_quant_config(cfg_dir)
        if not self._q:
            raise ValueError("config.json has no MLX quantization block (bits + group_size, no quant_method)")
        self._trellis = mlx_trellis_config(cfg_dir)
        self._tcq_shapes = {k: tuple(int(d) for d in v) for k, v in (tcq_shapes or {}).items()}
        self._dequant_fn = dequant_fn
        raw, owners = select_safetensors(files, variant)
        for s in sorted(set(owners.values())):
            _check_safe_rel_path(self.ckpt_dir, s, f"checkpoint shard {s!r}")
        self._raw_to_shard = {k: str(files[n]["full"]) for k, n in owners.items()}
        keys = set(self._raw_to_shard)
        if not _has_mlx_tensors(keys):
            raise ValueError("no MLX-style <module>.weight + <module>.scales tensors (or AWQ/GPTQ tensors present)")
        self._logical: dict[str, dict[str, Any]] = {}
        consumed: set[str] = set()
        for k in sorted(keys):
            if not k.endswith(".scales"):
                continue
            mod = k[: -len(".scales")]
            wk = f"{mod}.weight"
            if wk not in keys:
                continue
            qc = self._module_cfg(mod)
            parts = {"weight": wk, "scales": k}
            if f"{mod}.biases" in keys:
                parts["biases"] = f"{mod}.biases"
            mode = str(qc.get("mode", "affine"))
            kind = "affine" if mode == "affine" and "biases" in parts else "custom"
            if kind == "custom" and not callable(dequant_fn):
                raise RuntimeError(f"MLX tensor {mod!r} uses mode={mode!r}; pass a dequant_fn decoder")
            consumed.update(parts.values())
            self._logical[wk] = {"kind": kind, "parts": parts, "bits": int(qc["bits"]),
                                 "group_size": int(qc["group_size"]), "mode": mode}
        for k in sorted(keys):
            if not k.endswith(".trellis"):
                continue
            mod = k[: -len(".trellis")]
            parts = {"trellis": k, "suh": f"{mod}.suh", "svh": f"{mod}.svh"}
            if not (parts["suh"] in keys and parts["svh"] in keys):
                raise RuntimeError(f"TCQ tensor {mod!r} lacks .suh/.svh")
            wk = f"{mod}.weight"
            if wk in keys:
                raise RuntimeError(f"TCQ module {mod!r} also stores a .weight tensor")
            n = self._trellis.get(mod)
            if n is None:
                raise RuntimeError(f'TCQ module {mod!r} is not listed in config.json "trellis"')
            consumed.update(parts.values())
            self._logical[wk] = {"kind": "tcq", "parts": parts, "n": n,
                                 "bits": n / 16, "group_size": 0, "mode": "tcq"}
        missing = sorted(m for m in self._trellis if f"{m}.trellis" not in keys)
        if missing:
            raise RuntimeError(f'{len(missing)} module(s) listed in config.json "trellis" have no .trellis tensor '
                               f"in the checkpoint: {missing[:3]}")
        bad = sorted(k for k in self._tcq_shapes if self._logical.get(k, {}).get("kind") != "tcq")
        if bad:
            raise ValueError(f"tcq_shapes names tensors that are not TCQ modules: {bad[:3]}")
        for k, shape in self._tcq_shapes.items():
            parts = self._logical[k]["parts"]
            padded = tuple(math.prod(raw[parts[role]]["shape"]) for role in ("svh", "suh"))
            if len(shape) != 2 or not all(0 < d <= p < d + 128 for d, p in zip(shape, padded)):
                raise ValueError(f"tcq_shapes[{k!r}] = {shape} does not pad to {padded}: need (out, in) with at most "
                                 "127 padded rows / columns; a larger shape exceeds the stored weight")
        self._report = st_report(files, raw, owners, self.ckpt_dir.name, true_shapes={
            self._logical[k]["parts"]["trellis"]: shape for k, shape in self._tcq_shapes.items()})
        for k in sorted(keys - consumed):
            self._logical[k] = {"kind": "plain", "key": k}
        n_q = sum(1 for v in self._logical.values() if v["kind"] != "plain")
        super().__init__(AdapterSpec(
            source=self.ckpt_dir.name, format_name="mlx", eval_backend=EVAL_BACKEND_DEQUANT_REF,
            variant=variant, kv_cache_dtype=kv_cache_dtype, engram_dtype=engram_dtype, visibility=visibility,
            extra={"n_quantized_tensors": n_q,
                   "bits_histogram": self._bits_histogram(),
                   "default_bits": int(self._q["bits"]), "default_group_size": int(self._q["group_size"]),
                   "n_tcq_tensors": sum(1 for v in self._logical.values() if v["kind"] == "tcq")},
        ))

    def _module_cfg(self, mod: str) -> dict[str, Any]:
        """Per-module override (mlx-lm writes ``"<module path>": {"bits":..,"group_size":..}``), else defaults."""
        o = self._q.get(mod)
        if isinstance(o, dict) and "bits" in o:
            return {**{k: v for k, v in self._q.items() if not isinstance(v, dict)}, **o}
        return {k: v for k, v in self._q.items() if not isinstance(v, dict)}

    def _bits_histogram(self) -> dict[str, int]:
        h: dict[str, int] = {}
        for v in self._logical.values():
            if v["kind"] != "plain":
                key = f'tcq{v["bits"]:g}' if v["kind"] == "tcq" \
                    else f'{v["mode"]}{v["bits"]}g{v["group_size"]}'
                h[key] = h.get(key, 0) + 1
        return dict(sorted(h.items()))

    def _read_raw(self, raw_name: str, *, packed: bool = False) -> torch.Tensor | np.ndarray:
        # packed uint32 codes are read as numpy (torch uint32 support varies by version); scales may be bf16
        with safe_open(self._raw_to_shard[raw_name], framework="numpy" if packed else "pt", device="cpu") as f:
            return f.get_tensor(raw_name)

    def list_tensors(self) -> list[str]:
        return sorted(self._logical)

    def tensor_kind(self, name: str) -> str:
        return str(self._logical[name]["kind"])

    def tensor_bits(self, name: str) -> tuple[float, int] | None:
        """``(bits, group_size)``; TCQ tensors report ``(n / 16, 0)`` (no affine groups)."""
        e = self._logical[name]
        return None if e["kind"] == "plain" else (e["bits"], e["group_size"])

    def load_tensor(self, name: str, *, device: torch.device | str = "cpu",
                    dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if name not in self._logical:
            raise KeyError(f"Tensor {name!r} not found in MLX checkpoint")
        e = self._logical[name]
        if e["kind"] == "plain":
            return self._read_raw(e["key"]).to(device=device, dtype=dtype)
        if e["kind"] == "tcq":
            p = {role: self._read_raw(k, packed=(role == "trellis")) for role, k in e["parts"].items()}
            return tcq_weight(p["trellis"], p["suh"], p["svh"], n=e["n"], shape=self._tcq_shapes.get(name),
                              device=device, dtype=dtype)
        parts = {role: self._read_raw(k, packed=(role == "weight")) for role, k in e["parts"].items()}
        if e["kind"] == "custom":
            return self._dequant_fn(parts, {"bits": e["bits"], "group_size": e["group_size"], "mode": e["mode"]},
                                    device, dtype)
        return dequant_mlx_affine(parts["weight"], parts["scales"], parts["biases"],
                                  bits=e["bits"], group_size=e["group_size"], dtype=dtype).to(device)

    def autopsy(self) -> dict[str, Any]:
        return self._report
