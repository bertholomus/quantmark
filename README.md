# QuantMark

**QuantMark** is an open, reproducible, token-level quantization benchmark measuring exact full-vocabulary KL divergence against unmodified native base-model teachers (BF16, or native FP8/FP4 checkpoint with BF16 compute where the official base release uses FP8/FP4, such as DeepSeek-V4.1-Flash).

- **Live Leaderboard:** https://kindlingai.github.io/quantmark/
- **Public Teacher Packs:** https://huggingface.co/datasets/kindlingai/quantmark-teacher-packs
- **Methodology & Specification:** [SPEC.md](SPEC.md)
- **Submit a Quant:** [CONTRIBUTING.md](CONTRIBUTING.md)

## Why QuantMark?

Perplexity on WikiText-2 hides tail failures, structured-output breakage, long-context drift, and calibration overfitting. QuantMark scores every quantization across:

- **~1.15M scored tokens (`full_release`)** split into **10 standard-length domains (`full_standard`, ~418K scored tokens)** for primary Macro KL plus separate **32K long-context evaluation (`long_32k`, ~737K scored tokens)** (exact counts are tokenizer-dependent per model family), alongside a fast reproducible split (`fast_core`, ~145K-148K total / ~72K public-only scored tokens across 10 domains, an exact prefix of `full_standard`).
- **32K long-context evaluation (`long_32k`)** reported separately to catch RoPE/attention and position-decay degradation without diluting 10-domain Macro KL.
- **Deterministic Layer-2 procedural suite** (`--seed`) generated from scratch with zero web overlap.
- **Public vs. Private Benchmax Alarm** using family-normalized IVW log-ratio Difference-in-Differences (DiD) with Holm correction against each family's clean PTQ / non-QAT reference anchor (plus paired bootstrap 95% CIs for row-paired head-to-head quant comparisons).
- **Exact full-vocabulary FP64 KL divergence** (`dequant_ref_only` isolates weight quantization from runtime kernels and KV cache), fidelity (`100 * exp(-KL)`), top-1 match rate, flip regret, CVaR-5% tail KL, and irreversible cliff rate.

## Quickstart

```bash
git clone https://github.com/kindlingai/quantmark.git
cd quantmark
pip install -e .
```

### Validate a Community Submission

```bash
quantmark validate --check-hf submissions/<model>/<provider>/<quant>.json
```

### Generate a Deterministic Procedural Suite

```bash
quantmark procedural --seed 20261216 --out ./proc_suite
```

### Score an OpenAI-Compatible Local Server Against a Public Teacher Pack

Download the precomputed public teacher packs from [kindlingai/quantmark-teacher-packs](https://huggingface.co/datasets/kindlingai/quantmark-teacher-packs), then score your locally served quantization (`topk_api_k20` intersection + two-bin residual lower bound; pass `--tokenizer` if your server returns decoded string logprob keys instead of token IDs):

```bash
hf download kindlingai/quantmark-teacher-packs --repo-type dataset --local-dir ./public_teacher_packs

quantmark eval \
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

> **Note on `--from-summary`:** Passing `--from-summary <arm>/scores/summary.json --slice fast_core` seals an existing precomputed exact local score receipt into a signed PR JSON without running model inference.

## For AI Agents

Machine-readable, zero-JS endpoints for finding the best quantization for a model and hardware budget:

- **Agent Guide:** https://kindlingai.github.io/quantmark/llms.txt
- **Compact Best-Quants API:** https://kindlingai.github.io/quantmark/api/v1/best.json
- **Per-Model JSON API:** `https://kindlingai.github.io/quantmark/api/v1/models/<family>.json`

Or query directly from the CLI:

```bash
quantmark best --model qwen4 --vram 24 --json
quantmark best --model qwen4 --vram 24 --total-gib 64 --format gguf --json
```

## License

Apache-2.0. See [LICENSE](LICENSE).
