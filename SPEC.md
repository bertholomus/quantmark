# QuantMark v1.0 Benchmark Specification

## 1. Objective

QuantMark measures how faithfully a quantized checkpoint reproduces the next-token probability distribution of its unmodified native base teacher (BF16, or native FP8/FP4 or FP8+MXFP4 checkpoint with BF16 compute where the official base release uses FP8/FP4, such as DeepSeek-V4.1-Flash and Mistral-5-Nano) across diverse domains, long contexts, and procedural reasoning tasks.

## 2. Primary Metric: Exact Full-Vocabulary KL Divergence

For each scored token position $t$, let $P_t$ be the unmodified native base teacher distribution over the full vocabulary and $Q_t$ be the quantized student distribution:

$$\mathrm{KL}(P_t \parallel Q_t) = \sum_{v \in V} P_t(v) \log \frac{P_t(v)}{Q_t(v)}$$

Computed in FP64 from exact log-softmax logits (`kl_mode = "exact_full_vocab"`).

- **Macro KL (`macro_all_kl`):** Unweighted mean of domain means across the 10 standard-length evaluation domains (`full_standard`, ~418K scored tokens, tokenizer-dependent). Long-context 32K sequences (`long_32k`, ~737K scored tokens) are scored and reported separately (`long_32k_kl`), combining with `full_standard` into ~1.15M total `full_release` scored tokens.
- **Fidelity (%):** `100.0 * exp(-macro_all_kl)`.
- **OpenAI-API Top-K Mode (`topk_api_k20` / `topk_api_k<N>`):** When full vocabulary logits are unavailable via API, QuantMark computes a conservative intersection + two-bin residual KL lower bound (`tail_bound_method = "intersection_two_bin_lumped_lower_bound"`) using shared top-K teacher/student probabilities, extra student top-K mass strictly outside teacher top-K, and residual tail mass. Missing teacher top-K tokens are handled conservatively without logprob floors, decoded-string logprob keys are mapped via `--tokenizer` (or auto-loaded teacher tokenizer), and submissions record `topk_coverage_rate` and `topk_mass_coverage`. `topk_api_k<N>` runs are always tagged distinctly from `exact_full_vocab` and ranked separately.

## 3. Evaluation Suites

| Suite | Scope | Purpose |
|---|---|---|
| `full_standard` | ~418K scored tokens across 10 standard-length domains (6 core + 4 held-out canary, tokenizer-dependent) | Source of primary 10-domain Macro KL (`macro_all_kl`) |
| `long_32k` | ~737K scored tokens across 32,768-token contexts (tokenizer-dependent) | Separate long-context & RoPE/attention degradation check (`long_32k_kl`) |
| `full_release` | ~1.15M total scored tokens (`full_standard` + `long_32k`) | Full verified benchmark release suite |
| `fast_core` | Prefix of `full_standard` (~145K-148K total scored tokens / ~72K public-only scored tokens across 10 domains, tokenizer-dependent) | Fast public & community self-eval split |
| `proc_fast` / `proc_long` | Deterministic `--seed` procedural generators | Zero-web-overlap algorithmic verification |

## 4. Clean-Base Policy, Evaluation Scope & Disclosures

- Main leaderboard tables evaluate **unmodified base-model quantizations only** against the matching unmodified base teacher commit SHA (BF16, or native FP8/FP4 checkpoint with BF16 compute where the official base checkpoint uses FP8/FP4).
- Fine-tunes, abliterated/uncensored variants, merges, and pruned checkpoints are excluded from clean-base KL tables.
- **Weight-Quantization Isolation (`dequant_ref_only`):** Verified runs default to `dequant_ref_only`, which dequantizes quantized weights into BF16 and evaluates exact FP64 full-vocab KL against the base teacher. This isolates weight quantization error from inference runtime kernel approximations and KV-cache quantization.
- **Activation Quantization (`W4A4` vs `W*A16`):** Formats that quantize activations in addition to weights (such as `NVFP4`, labeled `W4A4 (FP4 acts)`) are explicitly badged to distinguish them from weight-only formats (`W*A16 (BF16 acts)`).
- **QAT (Quantization-Aware Training) Disclosure:** Checkpoints produced with QAT are retrained with quantization in the loop, shifting the model distribution away from the unmodified base checkpoint; their KL divergence against the base teacher is non-comparable to pure PTQ quants and is explicitly badged.
- Every entry records the exact HuggingFace repository, pinned commit SHA, file/manifest name, disk size (GiB), effective bits-per-weight (bpw), hardware, and evaluation backend (`dequant_ref_only`, `native_runtime`, or `openai_compatible_api`).

## 5. Benchmax Alarm (Anti-Overfitting Audit)

Verified runs are evaluated on both the public evaluation split and an offline private canary split drawn from the same 10-domain distribution. To cancel intrinsic document-difficulty differences between public and private prompts, Benchmax uses slice-stratified inverse-variance-weighted (IVW) log-ratio Difference-in-Differences (DiD) with Holm-Bonferroni correction against each model family's clean PTQ / non-QAT reference anchor (selected in priority order by (1) Benchmax safety (`OK` preferred over `WATCH`/`ALARM`), (2) neutrality tier (neutral high-precision `Q8_0`/`FP8` > neutral standard > vendor-specific), and (3) lowest Macro KL; falling back to Welch t-test + Holm excluding $n < 5$ strata when no family peer exists). Paired bootstrap 95% confidence intervals are used separately for row-paired head-to-head quant comparisons (`compare`).
