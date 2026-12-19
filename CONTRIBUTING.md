# Contributing & Submitting QuantMark Evaluations

QuantMark is an open, reproducible, token-level quantization benchmark. Anyone can evaluate a quantization locally against our precomputed **public teacher packs** (no 400B base teacher download required) and open a pull request to add results to the leaderboard.

## Trust Badges

| Badge | Meaning |
|---|---|
| **Community** | Passed automated CI checks (schema, deterministic run digest, live HuggingFace repo verification, metric consistency, and clean-base policy) on the public split. |
| **Verified** | Independently reproduced on QuantMark infrastructure and audited against our held-out private canary split (Benchmax parity check). |

## 3-Step Quickstart

### 1. Install
```bash
git clone https://github.com/kindlingai/quantmark.git
cd quantmark
pip install -e .
```

### 2. Run Evaluation

**Option A - Exact Full-Vocabulary KL (recommended, bit-exact parity with Verified runs):**
Run your local adapter (`gguf`, `exl3`, `nvfp4`, `fp8`, `awq`, `basalt`, `exlr8`) against the public teacher pack, then seal the submission JSON:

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
  --out submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json
```

**Option B - OpenAI-Compatible Inference Server (`llama-server`, `vllm`, `tabbyAPI`, `mlx_lm.server`, `ollama`):**
Score any locally served model against a compact (~30 MB) top-K public teacher pack:

```bash
python3 -m quant.kl_eval eval \
  --model Qwen/Qwen4-35B-A3B \
  --quant unsloth/Qwen4-35B-A3B-GGUF \
  --quant-format gguf \
  --format openai-api \
  --api-base http://127.0.0.1:8080/v1 \
  --api-model Qwen4-35B-A3B-UD-Q4_K_XL \
  --disk-size-gib 33.75 \
  --effective-bpw 5.14 \
  --teacher-pack ./public_teacher_packs/qwen4-35b-a3b \
  --submitter @your-handle \
  --out submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json
```

> **Apple-to-Apple KL Parity Rule:** OpenAI-API top-K evaluations compute a conservative log-sum lower bound (`topk_api_k64`) using teacher top-K probabilities plus residual tail mass. They are always tagged `kl_mode: "topk_api_k64"` and kept clearly distinct from `exact_full_vocab` scores.

### 3. Validate & Open a Pull Request

Place your file at `submissions/<model>/<provider>/<quant>.json`, validate locally, and open a PR:

```bash
python3 -m quant.kl_eval validate --check-hf submissions/qwen4-35b-a3b/unsloth/ud-q4-k-xl.json
```

GitHub Actions automatically runs schema, digest, metric-consistency, clean-base, and HuggingFace HTTP-200 checks on every PR.

## Submission Rules
- **Clean base weights only** on the main leaderboard: do not mix abliterated, uncensored, or fine-tuned weight derivatives into unmodified base-teacher KL tables.
- **Exact provenance required:** include the HuggingFace repo ID (`owner/repo`), commit SHA or file name, and disk weight size in GiB.
- **Do not hand-edit metrics:** `run_digest_sha256` binds the reported scores and metadata; CI rejects modified payloads.
- **Zero private leaks:** public teacher packs contain only the public evaluation split (`fast_core` public split: ~72K scored tokens across 10 domains out of ~145K-148K total `fast_core` tokens, tokenizer-dependent); the private canary vault stays strictly offline for `Verified` reproduction audits.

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
