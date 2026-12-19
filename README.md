# QuantMark

**QuantMark** is an open, reproducible, token-level quantization benchmark measuring exact full-vocabulary KL divergence against unmodified native base-model teachers (BF16, or native FP8/FP4 checkpoint with BF16 compute where the official base release uses FP8/FP4, such as DeepSeek-V4.1-Flash).

- **Live Leaderboard:** https://kindlingai.github.io/quantmark/
- **Methodology & Specification:** [SPEC.md](SPEC.md)
- **Submit a Quant:** [CONTRIBUTING.md](CONTRIBUTING.md)

## Why QuantMark?

Perplexity on WikiText-2 hides tail failures, structured-output breakage, long-context drift, and calibration overfitting. QuantMark scores every quantization across:

- **~1.15M scored tokens across 10 domains** (`full_release`, exact token counts are tokenizer-dependent per model family), plus a fast reproducible split (`fast_core`, ~145K-148K total scored tokens / ~72K public-only scored tokens across 10 domains, an exact prefix of `full_standard`).
- **32K long-context evaluation** (`long_32k`) to catch RoPE/attention and KV-sensitive degradation.
- **Deterministic Layer-2 procedural suite** (`--seed`) generated from scratch with zero web overlap.
- **Public vs. Private Benchmax Alarm** with paired bootstrap 95% confidence intervals to flag calibration overfitting.
- **Exact full-vocabulary FP64 KL divergence**, fidelity (`100 * exp(-KL)`), top-1 match rate, flip regret, CVaR-5% tail KL, and irreversible cliff rate.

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

```bash
quantmark eval \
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

## License

Apache-2.0. See [LICENSE](LICENSE).
