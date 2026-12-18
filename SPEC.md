# QuantMark v1.0 Benchmark Specification

## 1. Objective

QuantMark measures how faithfully a quantized checkpoint reproduces the next-token probability distribution of its unmodified native base teacher (BF16, or native FP8/FP4 checkpoint with BF16 compute where the official base release uses FP8/FP4, such as DeepSeek-V4.1-Flash) across diverse domains, long contexts, and procedural reasoning tasks.

## 2. Primary Metric: Exact Full-Vocabulary KL Divergence

For each scored token position $t$, let $P_t$ be the unmodified native base teacher distribution over the full vocabulary and $Q_t$ be the quantized student distribution:

$$\mathrm{KL}(P_t \parallel Q_t) = \sum_{v \in V} P_t(v) \log \frac{P_t(v)}{Q_t(v)}$$

Computed in FP64 from exact log-softmax logits (`kl_mode = "exact_full_vocab"`).

- **Macro KL (`macro_all_kl`):** Unweighted mean of domain means across all 10 evaluation domains.
- **Fidelity (%):** `100.0 * exp(-macro_all_kl)`.
- **OpenAI-API Top-K Mode (`topk_api_k64`):** When full vocabulary logits are unavailable via API, QuantMark computes a conservative log-sum lower bound using the teacher's top-K probabilities plus residual tail mass. `topk_api_k64` runs are always tagged distinctly from `exact_full_vocab` and ranked separately.

## 3. Evaluation Suites

| Suite | Scope | Purpose |
|---|---|---|
| `full_release` | ~1.15M scored tokens across 10 domains (tokenizer-dependent per model family) | Primary verified benchmark score |
| `fast_core` | Prefix of `full_standard` (~145K-148K total scored tokens / ~72K public-only scored tokens across 10 domains, tokenizer-dependent) | Fast public & community self-eval split |
| `long_32k` | 32,768-token contexts across domains | Long-context & attention degradation check |
| `proc_fast` / `proc_long` | Deterministic `--seed` procedural generators | Zero-web-overlap algorithmic verification |

## 4. Clean-Base Policy & Provenance

- Main leaderboard tables evaluate **unmodified base-model quantizations only** against the matching unmodified base teacher commit SHA (BF16, or native FP8/FP4 checkpoint with BF16 compute where the official base checkpoint uses FP8/FP4).
- Fine-tunes, abliterated/uncensored variants, merges, and pruned checkpoints are excluded from clean-base KL tables.
- Every entry records the exact HuggingFace repository, pinned commit SHA, file/manifest name, disk size (GiB), effective bits-per-weight (bpw), hardware, and evaluation backend (`dequant_ref_only` or `native_runtime`).

## 5. Benchmax Alarm (Anti-Overfitting Audit)

Verified runs are evaluated on both the public evaluation split and an offline private canary split drawn from the same 10-domain distribution. A paired bootstrap 95% confidence interval compares private vs. public macro KL; a statistically significant private inflation flags calibration overfitting.
