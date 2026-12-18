"""Base QuantAdapter interface and canonical run-metadata helpers for QuantMark loaders."""
from __future__ import annotations

import abc
import hashlib
import json
import re
import zipfile

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..precision_hooks import precision_metadata_fields

EVAL_BACKEND_DEQUANT_REF: str = "dequant_ref_only"
EVAL_BACKEND_ENGINE_LOGITS: str = "engine_full_logits"
VALID_EVAL_BACKENDS: frozenset[str] = frozenset({EVAL_BACKEND_DEQUANT_REF, EVAL_BACKEND_ENGINE_LOGITS})


@dataclass(frozen=True)
class AdapterSpec:
    """Immutable provenance & configuration descriptor for a quantized model arm."""

    source: str
    format_name: str
    eval_backend: str = EVAL_BACKEND_DEQUANT_REF
    revision: str | None = None
    variant: str | None = None
    kv_cache_dtype: str = "bf16"
    engram_dtype: str = "bf16"
    visibility: str = "public"
    extra: dict[str, Any] = field(default_factory=dict)


class QuantAdapter(abc.ABC):
    """Canonical layer-streamed weight loader feeding the locked QuantMark teacher reference pass."""

    format_name: str = "unknown"
    eval_backend: str = EVAL_BACKEND_DEQUANT_REF

    def __init__(self, spec: AdapterSpec):
        if spec.eval_backend not in VALID_EVAL_BACKENDS:
            raise ValueError(f"Unsupported eval_backend={spec.eval_backend!r}; expected {sorted(VALID_EVAL_BACKENDS)}")
        self.spec = spec
        self.eval_backend = spec.eval_backend

    @abc.abstractmethod
    def list_tensors(self) -> list[str]:
        """Return sorted logical tensor names exposed by this checkpoint."""

    @abc.abstractmethod
    def load_tensor(
        self,
        name: str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Load and dequantize one logical tensor onto ``device`` in ``dtype``."""

    def iter_layer_tensors(
        self,
        layer_idx: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        """Load all logical tensors belonging to layer ``layer_idx``."""
        prefix_tokens = (f".layers.{layer_idx}.", f"layers.{layer_idx}.", f"blk.{layer_idx}.")
        out: dict[str, torch.Tensor] = {}
        for name in self.list_tensors():
            if any(tok in name for tok in prefix_tokens):
                out[name] = self.load_tensor(name, device=device, dtype=dtype)
        return out

    def autopsy(self) -> dict[str, Any]:
        """Optional zero-GPU header autopsy dict (override in concrete adapters)."""
        return {}

    def build_run_meta(
        self,
        *,
        arm: str,
        family: str,
        teacher_repo: str,
        teacher_revision: str,
        tokenizer_fingerprint_sha256: str,
        hardware: str = "rtx5090-32g",
        engine: str = "quantmark-ref",
        teacher_dtype: str = "bf16",
        kl_dtype: str = "fp64",
        autopsy_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Assemble a strict QuantMark v1.0 ``run_meta.json`` dict from adapter spec + autopsy."""
        rep = autopsy_report if autopsy_report is not None else self.autopsy()
        prec = precision_metadata_fields(
            kv_cache_dtype=self.spec.kv_cache_dtype,
            engram_dtype=self.spec.engram_dtype,
        )
        qmap = dict(rep.get("quant_component_map") or {})
        storage = dict(qmap)
        qmap["eval_backend"] = self.eval_backend

        meta: dict[str, Any] = {
            "arm": arm,
            "family": family,
            "format": self.format_name,
            "eval_backend": self.eval_backend,
            "visibility": self.spec.visibility,
            "hardware": hardware,
            "engine": engine,
            "teacher_repo": teacher_repo,
            "teacher_revision": teacher_revision,
            "teacher_dtype": teacher_dtype,
            "kl_dtype": kl_dtype,
            "kv_cache_dtype": qmap.get("kv_cache", "unknown"),
            "ple_mode": qmap.get("ple_or_engram", "unknown"),
            "storage_precision": storage,
            "requested_precision": prec["requested_precision"],
            "simulated_precision": prec["simulated_precision"],
            "tokenizer_fingerprint_sha256": tokenizer_fingerprint_sha256,
            "quant_component_map": qmap,
        }
        if self.spec.source:
            meta["quant_source"] = self.spec.source
        if self.spec.revision:
            meta["quant_revision"] = self.spec.revision
        if rep.get("active_weight_bytes"):
            meta["active_weight_bytes"] = int(rep["active_weight_bytes"])
        if rep.get("disk_bytes"):
            meta.update({k: rep[k] for k in ("disk_bytes", "disk_bpw", "footprint_scope") if k in rep})
            meta["disk_size_gib"] = float(rep["disk_bytes"]) / float(1 << 30)
        if rep.get("total_params"):
            meta["total_params"] = int(rep["total_params"])
        if rep.get("effective_bpw") is not None:
            meta["effective_bpw"] = float(rep["effective_bpw"])
        if rep.get("routed_bpw") is not None:
            meta["routed_bpw"] = float(rep["routed_bpw"])
        if rep.get("allocation_traps") is not None:
            meta["allocation_traps"] = rep["allocation_traps"]
        return meta

    def close(self) -> None:
        """Release any open file handles or HTTP pools."""

    def __enter__(self) -> "QuantAdapter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def footprint(active, disk, params, scope="GGUF tensor payloads and complete selected files"):
    """Emit byte and parameter counts first, with unrounded ratios derived only here."""
    if any(type(n) is not int or n <= 0 for n in (active, disk, params)) or not scope:
        raise ValueError("Expected measured positive byte and parameter counts and a scope")
    return dict(active_weight_bytes=active, disk_bytes=disk, total_params=params,
                footprint_scope=scope, effective_bpw=8 * active / params,
                disk_bpw=8 * disk / params, disk_size_gib=disk / (1 << 30))


def measured(report):
    return footprint(report["active_weight_bytes"], report["disk_bytes"], report["total_params"],
                     report["footprint_scope"])


def gguf_stats(index, paths):
    """Only use measurements of the current, validated GGUF arm."""
    active = params = routed_bytes = routed_params = 0
    for name, (_, t) in index.items():
        n = int(np.prod(t.shape))
        active += int(t.n_bytes)
        params += n
        if name.endswith("_exps.weight"):
            routed_bytes += int(t.n_bytes)
            routed_params += n
    if not routed_params:
        raise ValueError("Missing routed expert tensors")
    return dict(footprint(active, sum(p.stat().st_size for p in paths), params),
                routed_bpw=8*routed_bytes/routed_params,
                lm_head=index["output.weight"][1].tensor_type.name.lower(),
                ple=index["per_layer_token_embd.weight"][1].tensor_type.name.lower())


def ple_source(descriptor, path):
    rows, dim = descriptor["rows"], descriptor["dim"]
    size = path.stat().st_size
    if (descriptor["dtype"].lower() != "bf16" or descriptor["row_bytes"] != 2 * dim
            or size != rows * dim * 2 or size != descriptor["file_bytes"]):
        raise ValueError("PLE table extent or dtype mismatch")
    return footprint(size, size, rows * dim, "full source BF16 PLE table")


def with_ple(report, teacher, mode):
    """The cache is a sparse view, and a simulated precision has no physical file."""
    src = teacher["ple_source"]
    if src["active_weight_bytes"] != src["disk_bytes"] or src["disk_bytes"] != 2 * src["total_params"]:
        raise ValueError("Invalid measured PLE source")
    scope = report["footprint_scope"] + " plus full source BF16 PLE table"
    if mode != "bf16":
        scope += f" ({mode} simulated at runtime)"
    return footprint(report["active_weight_bytes"] + src["active_weight_bytes"],
                     report["disk_bytes"] + src["disk_bytes"],
                     report["total_params"] + src["total_params"], scope)


def expert_keys(index, prefix):
    """Order is gate then up, concatenated along the intermediate dimension."""
    gate, up, fused = (prefix + "ffn_" + k + "_exps.weight" for k in ("gate", "up", "gate_up"))
    if fused in index and gate not in index and up not in index:
        return (fused,)
    if gate in index and up in index and fused not in index:
        return gate, up
    raise ValueError(f"Missing or ambiguous expert gate/up layout for {prefix}")


def expert_gate_up(index, prefix, load):
    keys = expert_keys(index, prefix)
    gate = load(keys[0], torch.bfloat16)
    if gate.ndim != 3 or (len(keys) == 1 and gate.shape[1] % 2):
        raise ValueError("Invalid expert gate/up shape")
    if len(keys) == 1:
        return gate
    both = gate.new_empty(gate.shape[0], gate.shape[1]*2, gate.shape[2])
    n = gate.shape[1]
    both[:, :n].copy_(gate)
    del gate
    up = load(keys[1], torch.bfloat16)
    if up.shape != both[:, n:].shape:
        raise ValueError("Expert gate/up shapes differ")
    both[:, n:].copy_(up)
    return both


def file_digest(path: Path) -> str:
    """Hash large cache objects in bounded memory."""
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty artifact {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_identity(inputs, l1, l2, repo, revision, dtype):
    """Validate both manifests, actual ordered IDs and masks before any cache reuse."""
    if not re.fullmatch("[a-f0-9]{40}", revision) or not repo or not dtype:
        raise ValueError("Teacher needs a pinned snapshot and precision")
    identity = dict(teacher_repo=repo, teacher_revision=revision, teacher_dtype=dtype)
    packs = {}
    for label, root in (("l1", l1), ("l2", l2)):
        path = root / "pack_manifest.json"
        identity[label+"_pack_sha256"] = file_digest(path)
        pack = packs[root] = json.loads(path.read_bytes())
        if any(k in pack and pack[k] != identity[k] for k in ("teacher_repo", "teacher_revision", "teacher_dtype")):
            raise ValueError("Packed teacher identity differs from the requested snapshot")
        fp = pack.get("tokenizer_fingerprint_sha256") or pack.get("tokenizer_json_sha256")
        if not re.fullmatch("[a-f0-9]{64}", str(fp)) or fp != identity.setdefault("tokenizer_fingerprint_sha256", fp):
            raise ValueError("Missing or mismatched tokenizer hash")
        for bundle in pack["files"].values():
            for name, receipt in bundle.items():
                if Path(name).name != name or file_digest(root/name) != receipt["sha256"]:
                    raise ValueError(f"Pack hash mismatch for {name}")
    if not {"full_standard", "long_32k", "proc_fast", "proc_long"} <= inputs.keys():
        raise ValueError("Incomplete teacher slice inventory")
    positions = {}
    for name, item in inputs.items():
        root = l2 if name.startswith("proc_") else l1
        stem = {"proc_fast": "fast_core", "proc_long": "long_32k"}.get(name, name)
        for key, field in (("ids", "ids"), ("sm", "score_mask")):
            filename = f"{stem}_{field}.npy"
            if filename not in packs[root]["files"][stem] or not np.array_equal(item[key], np.load(root/filename)):
                raise ValueError(f"Unbound or reordered {name} {key}")
        tier_file = f"{stem}_tier_ids.npy"
        if tier_file not in packs[root]["files"][stem]:
            raise ValueError(f"Missing packed tiers for {name}")
        tiers = np.load(root / tier_file, allow_pickle=False)
        if (tiers.shape != (len(item["sm"]),) or not np.isin(tiers, [0, 1, 2]).all()
                or ("tier_ids" in item and not np.array_equal(item["tier_ids"], tiers))):
            raise ValueError(f"Invalid or reordered tiers for {name}")
        item["tier_ids"] = tiers
        active = np.flatnonzero(item["sm"]).astype("<i8")
        positions[name] = hashlib.sha256(active.tobytes()).hexdigest()
    identity["slice_shapes"] = {k: list(v["sm"].shape) for k, v in inputs.items()}
    identity["positions_sha256"] = positions
    return identity


def teacher_cache(root, inputs, identity, artifacts, *, write=None):
    """Seal only freshly produced files; reject legacy caches, even if counts match."""
    path = root/"teacher_meta.json"
    digests = {name: file_digest(p) for name, p in artifacts.items()}
    expected = {**identity, "artifact_sha256": digests}
    if write is not None:
        write.update(expected)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(write, indent=2)+"\n")
        tmp.replace(path)
        meta = write
    else:
        meta = json.loads(path.read_bytes())
    if (not isinstance(meta, dict) or any(meta.get(k) != v for k, v in expected.items()) or
            meta.get("teacher_rev", identity["teacher_revision"]) != identity["teacher_revision"]):
        raise ValueError("Teacher cache identity or file hashes disagree; rebuild the cache")
    for name, item in inputs.items():
        active = np.flatnonzero(item["sm"]).astype("<i8")
        if hashlib.sha256(active.tobytes()).hexdigest() != meta["positions_sha256"][name]:
            raise ValueError(f"Wrong cached positions for {name}")
        item["teacher_positions"] = active
    return meta


def load_cached_tensor(path, meta, device="cpu"):
    if file_digest(path) != meta["artifact_sha256"][path.name]:
        raise ValueError(f"Changed teacher cache artifact: {path.name}")
    data = torch.load(path, map_location=device, weights_only=True)
    if path.name == "ple_bf16.pt":
        if not isinstance(data, dict) or data.get("source") != meta["ple_source"]:
            raise ValueError("Unbound PLE source descriptor")
        return data["slices"]
    return data


def validate_layer_checkpoint(ck, identity, inputs, layers, hc_mult, hidden):
    if (ck.get("identity") != identity or type(ck.get("next_layer")) is not int
            or not 0 < ck["next_layer"] < layers or set(ck["h_map"]) != set(inputs)):
        raise ValueError("Wrong teacher or incomplete layer checkpoint")
    for name, x in ck["h_map"].items():
        if x.shape != (*inputs[name]["ids"].shape, hc_mult, hidden) or x.dtype != torch.bfloat16:
            raise ValueError(f"Wrong checkpoint hidden state for {name}")


def record_positions(inputs, acts, role="candidate"):
    """Record the row-major flattening used at active-state extraction."""
    if set(acts) != set(inputs):
        raise ValueError("Extracted and expected slices differ")
    for name, item in inputs.items():
        pos = np.flatnonzero(item["sm"])
        if len(acts[name]) != len(pos):
            raise ValueError("Activation/mask size mismatch")
        item[role+"_positions"] = pos


def save_runner_slice(out, name, kl, aux, l1, l2, arm):
    from .. import emit_scores
    from ..logit_metrics import save_aux_metrics
    pack = l2 if name.startswith("proc_") else l1
    slices = {"full_standard": ("fast_core", "full_extension"), "proc_fast": ("fast_core",),
              "proc_long": ("long_32k",)}.get(name, (name,))
    bind = getattr(emit_scores, "bind_aux_metrics", None)
    if bind is not None:
        aux = bind(aux, kl, pack, slices, arm)
    np.save(out / f"{name}_kl.npy", kl)
    save_aux_metrics(out / f"{name}_aux.npz", aux)


def _arm_receipt(out, arm, teacher, student):
    from ..compare_kl import _canonical_json_sha256
    scores = out/"scores"
    meta = json.loads((out/"run_meta.json").read_bytes())
    summary = json.loads((scores/"summary.json").read_bytes())
    if not isinstance(summary, dict) or meta["arm"] != arm or summary["metadata"]["arm"] != arm:
        raise ValueError("Wrong arm")
    for k in ("teacher_repo", "teacher_revision", "teacher_dtype", "tokenizer_fingerprint_sha256"):
        if meta[k] != teacher[k] or summary["metadata"][k] != meta[k]:
            raise ValueError("Stale arm identity")
    paths = [out/"run_meta.json", scores/"summary.json"]
    for name in teacher["positions_sha256"]:
        matrix, aux = out/f"{name}_kl.npy", out/f"{name}_aux.npz"
        values = np.load(matrix, mmap_mode="r", allow_pickle=False)
        if list(values.shape) != teacher["slice_shapes"][name] or values.dtype.kind != "f":
            raise ValueError("Invalid KL slice")
        with np.load(aux, allow_pickle=False) as data:
            if not data.files or any(data[k].shape[:1] != values.shape[:1] for k in data.files):
                raise ValueError("Empty or wrong-size auxiliary metrics")
        paths.extend((matrix, aux))
    for name, key, pack in (("fast_core", "fast_core_binding", "l1"),
                             ("full_release", "packed_dir_binding", "l1"),
                             ("procedural", "procedural_binding", "l2")):
        path = scores/(name+".json")
        block, binding = summary[name], summary[key]
        score = json.loads(path.read_bytes())
        if (not block["by_domain"] or not score["row_kl"] or score["metadata"] != summary["metadata"]
                or score["scorecard_sha256"] != _canonical_json_sha256(score)
                or binding["pack_sha256"] != teacher[pack+"_pack_sha256"]
                or any(score[k] != binding[k] for k in ("pack_sha256", "score_mask_sha256",
                                                         "valid_mask_sha256", "pos_buckets_sha256"))):
            raise ValueError(f"Incomplete or unbound {name}")
        paths.append(path)
    return {"teacher": {k: teacher[k] for k in ("artifact_sha256", "positions_sha256")},
            "student": student, "files": {str(p.relative_to(out)): file_digest(p) for p in paths}}


def seal_arm(out, arm, teacher, student):
    receipt = _arm_receipt(out, arm, teacher, student)
    tmp = out/"completion.tmp"
    tmp.write_text(json.dumps(receipt, sort_keys=True))
    tmp.replace(out/"completion.json")


def arm_complete(out, arm, teacher, student):
    """Resume only an entire, previously sealed arm for this exact run."""
    try:
        saved = json.loads((out/"completion.json").read_bytes())
        return saved == _arm_receipt(out, arm, teacher, student)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, zipfile.BadZipFile):
        return False
