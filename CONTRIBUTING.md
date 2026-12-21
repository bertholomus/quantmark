# Contributing & Submitting QuantMark Evaluations

QuantMark is an open, reproducible, token-level quantization benchmark. Anyone can evaluate a quantization locally against our precomputed **public teacher packs** (no 400B base teacher download required) and open a pull request to add results to the leaderboard.

## Trust Badges

| Badge | Meaning |
|---|---|
| **Community** | Passed automated CI checks (schema, deterministic run digest, live HuggingFace repo verification, metric consistency, and clean-base policy) on the public split. |
| **Verified** | Independently reproduced on QuantMark infrastructure (`dequant_ref_only` weight-quant isolation) and audited against our held-out private canary split via family-normalized IVW log-ratio DiD Benchmax parity check. |

## 3-Step Quickstart

### 1. Install & Download Public Teacher Packs
```bash
git clone https://github.com/kindlingai/quantmark.git
cd quantmark
pip install -e .
hf download kindlingai/quantmark-teacher-packs --repo-type dataset --local-dir ./public_teacher_packs
```

Public teacher packs are hosted at [kindlingai/quantmark-teacher-packs](https://huggingface.co/datasets/kindlingai/quantmark-teacher-packs) under family subdirectories (e.g. `./public_teacher_packs/qwen4`, `./public_teacher_packs/qwen38`, `./public_teacher_packs/glm53`, `./public_teacher_packs/ds41`, `./public_teacher_packs/gemma4-26b`, `./public_teacher_packs/gemma4-31b`).

### 2. Run Evaluation or Seal a Local Receipt

**Option A - Seal a Precomputed Exact Full-Vocabulary Receipt (`--from-summary`, does NOT run inference):**
If you already ran a local full-vocabulary evaluator (`gguf`, `exl3`, `nvfp4`, `fp8`, `awq`, `exlr8`) and produced verified `scores/summary.json` + `run_meta.json` receipts, `--from-summary` verifies the receipts and seals them into a signed community submission JSON (it does not run model inference):

```bash
python3 -m quant.kl_eval eval \
  --model Qwen/Qwen4-35B-A3B \
  --quant unsloth/Qwen4-35B-A3B-GGUF \
  --format gguf \
  --file UD-Q4_K_XL \
  --commit-sha <hf-commit-sha> \
  --from-summary public_receipts/<arm>/scores/summary.json \
  --slice fast_core \
  --submitter @your-handle \
  --out submissions/qwen4/unsloth/ud-q4-k-xl.json
```

**Option B - Live Scoring via OpenAI-Compatible Inference Server (`vLLM`, `SGLang`, `tabbyAPI`, or compatible `/v1/completions` adapter):**
Score any locally served model live against a compact (~30 MB) top-K public teacher pack. Requires an OpenAI `/v1/completions` endpoint that accepts integer-token-array prompts (`prompt: [int, ...]`), `echo: true`, `max_tokens: 0`, `add_special_tokens: false`, and `logprobs: 20` (for example `vLLM`, `SGLang`, `tabbyAPI`, or a compatible OpenAI completions adapter; stock `ollama` and default `llama-server` builds may not accept integer token prompt arrays or echo logprobs without a compatible adapter). Both token-ID keys (`"123"`, `"token_id:123"`) and decoded-string keys (pass `--tokenizer <hf-repo-or-dir>` or let the CLI auto-load the pinned teacher tokenizer; use `--key-encoding` to disambiguate if needed) are supported:

```bash
python3 -m quant.kl_eval eval \
  --model Qwen/Qwen4-35B-A3B \
  --quant unsloth/Qwen4-35B-A3B-GGUF \
  --quant-format gguf \
  --format openai-api \
  --api-base http://127.0.0.1:8080/v1 \
  --api-model Qwen4-35B-A3B-UD-Q4_K_XL \
  --file UD-Q4_K_XL \
  --commit-sha 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --disk-size-gib 33.75 \
  --gpu-vram-gib 22.97 \
  --ram-offload-gib 10.77 \
  --effective-bpw 5.63 \
  --teacher-pack ./public_teacher_packs/qwen4 \
  --submitter @your-handle \
  --out submissions/qwen4/unsloth/ud-q4-k-xl.json
```

> **Apple-to-Apple KL Parity Rule:** OpenAI-API top-K evaluations compute a conservative intersection + two-bin residual KL lower bound (`topk_api_k20`, `tail_bound_method: "intersection_two_bin_lumped_lower_bound"`) using teacher top-K probabilities, extra student top-K mass outside teacher top-K, and residual tail mass. Missing teacher top-K tokens are handled conservatively without logprob floors, and submissions record `topk_coverage_rate` and `topk_mass_coverage`. They are always tagged `kl_mode: "topk_api_k<N>"` and kept clearly distinct from `exact_full_vocab` scores.

### 3. Validate & Open a Pull Request

Place your file at `submissions/<model>/<provider>/<quant>.json`, validate locally, and open a PR:

```bash
python3 -m quant.kl_eval validate --check-hf submissions/qwen4/unsloth/ud-q4-k-xl.json
```

GitHub Actions automatically runs schema, digest, metric-consistency, clean-base, and HuggingFace HTTP-200 checks on every PR.

## Submission Rules
- **Clean base weights only** on the main leaderboard: do not mix abliterated, uncensored, or fine-tuned weight derivatives into unmodified base-teacher KL tables.
- **Exact provenance required:** include the HuggingFace repo ID (`owner/repo`), commit SHA or file name, and disk weight size in GiB.
- **Do not hand-edit metrics:** `run_digest_sha256` binds the reported scores and metadata; CI rejects modified payloads.
- **Zero private leaks:** public teacher packs contain only the public evaluation split (`fast_core` public split: ~72K scored tokens across 10 domains out of ~145K-148K total `fast_core` tokens, and ~418K `full_standard` + ~737K separate `long_32k` = ~1.15M `full_release`, tokenizer-dependent); the private canary vault stays strictly offline for `Verified` reproduction audits.

## Adding a New Model Family or Corpus Pack

Contributors can also add new clean-base model families, tokenizer-native corpus packs, or procedural suites via PR:

1. **Pack a tokenizer-native corpus bundle** from raw JSONL rows (public split only for PRs):
   ```bash
   python3 -m quant.kl_eval pack --help
   ```
2. **Generate a deterministic Layer-2 procedural suite** (zero web overlap, reproducible from `--seed`):
   ```bash
   python3 -m quant.kl_eval procedural --seed 20261216 --out ./proc_suite
   ```
3. **Audit corpus integrity & contamination** before exporting a public teacher pack:
   ```bash
   python3 -m quant.kl_eval audit --help
   python3 -m quant.kl_eval export-teacher-pack --help
   ```
4. **Rebuild the leaderboard locally** to preview new models or submissions (`site/index.html`):
   ```bash
   python3 -m quant.kl_eval leaderboard --help
   ```
5. **Open a pull request** with your `submissions/<model>/<provider>/<quant>.json` (or corpus/pack addition) and let `.github/workflows/validate-submissions.yml` verify schema, digest, and provenance.
