# SCEB-BF: Execution-Guided Entropy-Pruned Test-Time Scaling with Clean-Slate Budget-Forced Reasoning

**Author:** Mustafa Ahmed, Independent Researcher  
**ORCID:** [0009-0006-7874-8328](https://orcid.org/0009-0006-7874-8328)  
**Repository:** [https://github.com/mustafa-sec/sceb-verified-scaling](https://github.com/mustafa-sec/sceb-verified-scaling)  
**Zenodo DOI (`v1.0.0`):** [10.5281/zenodo.24852029](https://doi.org/10.5281/zenodo.24852029) (Concept DOI: [10.5281/zenodo.24852028](https://doi.org/10.5281/zenodo.24852028))  
**Paper:** [paper/main.pdf](paper/main.pdf)  
**Formal Verification:** Pure Lean 4.36.0 (`lean/SCEBTheory.lean`, `Init`-only, zero Mathlib, zero `sorry`, standard Lean axioms only: `propext`, `Classical.choice`, `Quot.sound`, zero custom axioms)

---

## Overview

**SCEB-BF** (Speculative-Counterexample Execution-Pruned Branching with Clean-Slate Budget-Forced Reasoning) is a test-time allocation framework whose candidate selection and unsupervised quantile calibration never read hidden grades. Evaluated across 384 unmodified problems (HumanEval-164, MBPP-Sanitized-120, GSM8K-100) on `Qwen3-1.7B-4bit`, SCEB-BF achieves large generated-token reductions against uniform sampling baselines (`4.02x` fewer tokens for HumanEval `PubOnly` vs. `CodeT-8`, `5.64x` for `Lite` vs. `CodeT-16` on the overlapping 40-problem HumanEval pilot, `2.83x`/`2.40x` on MBPP vs. `BoN-PubMV-8`, and `3.73x`/`3.12x` on GSM8K `Gate60`/`Opt40` vs. `Maj@8`) and targeted savings against `BF-Always-Think` (`1.26x` to `1.89x` on HumanEval `Balanced`/`Lite`/`PubOnly`, `1.50x` to `1.77x` on MBPP `Lite`/`PubOnly`, and `1.20x` on GSM8K `Gate60`, while GSM8K `Opt40` uses nearly the same total and HumanEval `Max` uses `1.22x` more tokens than `BF-Always-Think`).

### Scope of Selection Separation and Generated-Token Accounting

- **Public-only selection vs. offline cache storage:** Candidate ranking, behavioral clustering, and gate calibration never read hidden test grades. For deterministic replay, the offline benchmark harness grades candidates against hidden tests during rollout collection and stores hidden pass bits alongside public features in local cache. Gate thresholds ($\tau$) are calibrated as unsupervised empirical quantiles over the unlabeled evaluation cohort's public-passing (or clean) fast drafts rather than a separate held-out calibration split.
- **Execution boundaries and entry-point extraction:** Candidate execution uses an isolated Python child interpreter (`python -I`, 2s `RLIMIT_CPU`, temporary working directory) to limit CPU time without providing an OS-level filesystem sandbox. On MBPP-Sanitized-120, function names are extracted from `test_list[0]` via AST with a canonical-solution regex fallback in code that was unused across all 120 items.
- **Exact generated-token accounting:** Every reported token total counts exact generated tokens across fast drafts, adversarial probes, CodeT test assertions, fast repairs, thinking traces, injected `</think>` delimiters, PAL scripts, differential trace verdicts, and retries, while excluding input and prefill prompt tokens. Archived `results/paired_outcomes_*.json` files store per-problem pass bits and integer generated-token counts rather than raw token-ID arrays.

### Core Contributions

1. **Adaptive Two-Tier Verified Scaling (`SCEB-BF`):**
   - **Stage 1:** Fast non-thinking draft (`enable_thinking=False`) checked in a CPU-limited Python subprocess against public docstring assertions (HumanEval), `test_list[0]` (MBPP), or an AST+SymPy step checker (GSM8K), gated by zero-token mean negative log-likelihood ($\bar{\ell} = \frac{1}{T}\sum_t -\log p(y_t)$) calibrated from unsupervised quantiles over unlabeled evaluation drafts.
   - **Stage 2:** Tier-1 fast non-thinking counterexample repair (`99.38` mean generated tokens across 42 HumanEval attempts, `77.15` mean generated tokens across 40 MBPP attempts) for public failures, or SymPy mid-trajectory prefix-forking and PAL Python cross-checking on GSM8K. Note that on single-assertion MBPP, disabling Tier-1 fast repair (`Abl: No-FastRep`) solves one more problem at lower total cost (`81/120` at `35,345` generated tokens vs. `80/120` at `37,465`).
   - **Stage 3:** Clean-slate Budget-Forced Thinking (`B_think = 256` tokens followed by forced `</think>` closing) on unresolved public failures and high-entropy drafts, with optional differential trace disambiguation on the shortest discriminating adversarial input.
2. **Cognitive Anchoring Bias Across Full Reasoning Prompt Configurations:**
   - The clean-slate (`make_code_prompt`) and anchored (`make_repair_prompt`) reasoning arms contrast two full prompt configurations differing jointly in system prompt, task instruction, and presence/absence of the buggy draft and failure output under the same `256+224` generation cap.
   - On unmodified HumanEval-164 across all `42` fast-draft public-test failures, **post-attempt hidden pass rates** are **35.7% (15/42)** for clean-slate BF-Think (mean `393.55` generated tokens) vs. **11.9% (5/42)** for anchored BF-Think (mean `417.74` generated tokens) and **14.3% (6/42)** for fast 1-shot repair (mean `99.38` generated tokens). Two of the 42 drafts (`HumanEval/47` and `HumanEval/116`) already passed the hidden grader despite known OpenAI docstring typos (whose canonical solutions also fail the extracted public checks) and were retained by all three arms. Among the **`40` initially hidden-wrong drafts**, true fixes are **32.5% (13/40)** for clean-slate vs. **7.5% (3/40)** for anchored (**4.33x** true-fix ratio) and **10.0% (4/40)** for fast 1-shot repair, with exact two-sided paired McNemar **`+11/-1`, $p = 0.00635$**.
   - End-to-end on HumanEval-164 (`SCEB-BF Balanced` vs. `Abl: AnchoredRep` under the same generation cap, `50,098` vs. `50,719` total / `305.5` vs. `309.3` mean tokens): **65.24% (107/164) vs. 58.54% (96/164)** (`+6.71` pp, `+11/-0`, exact McNemar **$p = 0.0010$**, 10,000-draw 95% bootstrap CI `[+3.05, +10.98]` pp).
   - On MBPP-Sanitized-120 (`40` public failures, all `40/40` initially hidden-wrong), clean-slate solves **27.5% (11/40)** vs. **20.0% (8/40)** for anchored (`+5/-2`, exact McNemar **$p = 0.4531$**, non-significant alone, same direction). Pooling both coding cohorts (`N = 284` problems) yields **$p = 0.0044$** on public failures (`26/82 = 31.7%` vs. `13/82 = 15.9%` post-attempt, and `24/80 = 30.0%` vs. `11/80 = 13.8%` true fixes among initially hidden-wrong drafts, `+16/-3`) and **$p = 0.0013$** end-to-end (`187/284 = 65.85%` vs. `173/284 = 60.92%`, `+16/-2`). GSM8K had no anchoring arm.
3. **Kernel-Verified Discrete Theory in Pure Lean 4.36.0:**
   - Ten named theorems across five groups formalized in [lean/SCEBTheory.lean](lean/SCEBTheory.lean) (`Init`-only, zero Mathlib, zero `sorry`, standard Lean axioms only: `propext`, `Classical.choice`, `Quot.sound`, zero custom axioms), replayed by `lake env leanchecker -v SCEBTheory`. Theorem 5a states a conditional uniform-cost bound explicitly including failed Tier-1 repair cost `wH * Tr`, while the empirical HumanEval Balanced total (`50,098` vs. `63,037` tokens for `BF-Always-Think`, including `3,860` tokens from `38` failed Tier-1 fast repairs) is measured directly.

---

## Key Benchmark Results (Exact Matched Generated Tokens)

### 1. Full Unmodified HumanEval-164 (`Qwen3-1.7B-4bit`, `N = 164`)

Zero-token failure prediction achieves rank `AUROC(nll_mean) = 0.607`, `AUROC(nll_max) = 0.593`, and `AUROC(pub_fail + nll_mean) = 0.808` (`0.937` on the overlapping `HumanEval/0..39` pilot).

| Method | Pass@1 | Solved | Mean Tokens | vs. Greedy | vs. BF-Think | Notes |
|---|---:|---:|---:|---:|---:|---|
| Greedy Fast (`N=1`) | 54.27% | 89/164 | 85.7 | 1.00x | 0.22x | `AUROC(pub_fail + nll_mean) = 0.808`, `nll_mean = 0.607`, `nll_max = 0.593` |
| BoN-PubLogP (`N=8`) | 59.76% | 98/164 | 680.4 | 7.94x | 1.77x | |
| BoN-PubMV (`N=8`) | 60.98% | 100/164 | 765.8 | 8.94x | 1.99x | |
| BoN-CodeT (`N=8`) | 61.59% | 101/164 | 818.9 | 9.56x | 2.13x | Strongest non-thinking baseline (`134,292` total tokens) |
| Refine Fast (`K=3`) | 56.71% | 93/164 | 135.0 | 1.58x | 0.35x | |
| BF-Always-Think (`256+224`) | 58.54% | 96/164 | 384.4 | 4.49x | 1.00x | 16 overthinking regressions on fast-passing drafts |
| BF-Always-Think + Retry384 | 62.80% | 103/164 | 550.0 | 6.42x | 1.43x | |
| **SCEB-BF PubOnly** | **63.41%** | **104/164** | **203.9** | **2.38x** | **0.53x** | **4.02x fewer tokens vs. CodeT-8** (`[3.46x, 4.74x]`), `1.89x` fewer vs. BF-Think |
| **SCEB-BF Lite (`q85`)** | **64.63%** | **106/164** | **250.2** | **2.92x** | **0.65x** | +10.37 pp vs. Greedy (`p<0.0001`), **3.27x fewer vs. CodeT-8** (`[2.89x, 3.76x]`), **1.54x fewer vs. BF-Think** (`[1.33x, 1.79x]`) |
| **SCEB-BF Balanced (`q65`)** | **65.24%** | **107/164** | **305.5** | **3.56x** | **0.79x** | +6.71 pp (`p=0.0266`, `1.26x` fewer) vs. BF-Think (includes `3,860` tokens from `38` failed Tier-1 repairs) |
| **SCEB-BF DiffOr (`Diff160`)** | **66.46%** | **109/164** | **358.3** | **4.18x** | **0.93x** | Theorem 2 Differential Oracle: `2/0` overturn wins |
| **SCEB-BF StrictP (`Pub>0`)** | **67.68%** | **111/164** | **374.4** | **4.37x** | **0.97x** | Surpasses non-thinking Oracle Pass@9 (65.9%) |
| **SCEB-BF Max (`Retry384`)** | **68.29%** | **112/164** | **468.1** | **5.46x** | **1.22x** | +6.71 pp (`p=0.0266`, `1.75x` fewer) vs. CodeT-8, +9.76 pp (`p<0.0001`, `1.22x` more tokens) vs. BF-Think |
| Abl: AnchoredRep (`q65`) | 58.54% | 96/164 | 309.3 | 3.61x | 0.80x | -6.71 pp (`+11/-0`, `p=0.0010`) vs. Balanced under the same generation cap (`50,098` vs. `50,719` total generated tokens) |
| Abl: RandomGate (49% exit) | 60.26% | ~99/164* | 282.5 | 3.30x | 0.73x | `+-1.56%` (1,000 trials), *rounded Monte Carlo expectation, -4.99 pp (`-3.2 sigma`) vs. Balanced |
| Abl: No-PubCheck (NLL only) | 58.54% | 96/164 | 227.7 | 2.66x | 0.59x | -6.71 pp without public execution checks |
| Abl: No-FastRep (`q65`) | 64.02% | 105/164 | 288.1 | 3.36x | 0.75x | -1.22 pp without Tier-1 fast repair |
| Abl: No-EntGate | 67.07% | 110/164 | 487.5 | 5.69x | 1.27x | +59.6% more tokens than Balanced |

In the overlapping 40-problem `N=16` pilot (`results/humaneval_qwen3-1_7b-4bit_pilot40_bf.json`, `HumanEval/0..39`), unconstrained Always-Thinking (`max_tokens=1024`) truncates inside `<think>` on 33/40 problems (`15.0%` Pass@1 at `985.1` tokens), while `SCEB-BF Lite (q85)` achieves **80.00%** (`32/40`) at **251.0** mean tokens (**5.64x fewer tokens** and `+7.50` pp vs. `BoN-CodeT N=16` at `72.50%` / `1,416.0` mean tokens).

### 2. Unmodified GSM8K-100 (`Qwen3-1.7B-4bit`, `N = 100`)

Zero-token failure prediction achieves `AUROC(nll_mean) = 0.740`, `AUROC(nll_max) = 0.676`, and `AUROC(sympy_err + nll_mean) = 0.708`. GSM8K did not include an anchoring ablation arm.

| Method | Accuracy | Solved | Mean Tokens | vs. Greedy | vs. BF-Think | Notes |
|---|---:|---:|---:|---:|---:|---|
| Greedy Fast CoT (`N=1`) | 65.00% | 65/100 | 136.7 | 1.00x | 0.38x | `AUROC(nll_mean) = 0.740`, `nll_max = 0.676`, `sympy_err + nll_mean = 0.708` |
| Self-Consistency Maj@4 | 70.00% | 70/100 | 554.9 | 4.06x | 1.56x | |
| Self-Consistency Maj@8 | 71.00% | 71/100 | 1105.4 | 8.09x | 3.11x | `110,540` total generated tokens |
| BF-Always-Think (`256+160`) | 73.00% | 73/100 | 355.4 | 2.60x | 1.00x | |
| **Math-SCEB-Think70 (`q70`)** | **71.00%** | **71/100** | **281.9** | **2.06x** | **0.79x** | Matches Maj@8 at **3.92x fewer tokens**, `1.26x` fewer vs. BF-Think |
| **Math-SCEB-Gate60 (`PAL+Th`)** | **73.00%** | **73/100** | **296.6** | **2.17x** | **0.83x** | +2.0 pp at **3.73x fewer tokens vs. Maj@8** (`[3.28x, 4.29x]`), **1.20x fewer vs. BF-Think** |
| **Math-SCEB-Opt40 (`PAL+Th`)** | **75.00%** | **75/100** | **354.4** | **2.59x** | **1.00x** | +10.0 pp (`p=0.0414`) vs. Greedy, +4.0 pp at **3.12x fewer tokens vs. Maj@8** (`[2.82x, 3.50x]`), ~equal tokens vs. BF-Think |
| Abl: RandomGate (63% exit) | 67.96% | ~68/100* | 268.3 | 1.96x | 0.75x | `+-2.46%` (1,000 trials), *rounded Monte Carlo expectation |

**GSM8K SymPy Prefix-Forking (Theorem 3):** Of `13` drafts flagged by SymPy for intermediate arithmetic mismatches, **`8/13` are correct after prefix-forking: `7` were already correct before and after the fork, `1/6` initially wrong answers was fixed, and `5` stayed wrong**. Mean preserved prefix length is `87.8` tokens and mean generated suffix length is `59.1` tokens (`59.8%` is the preserved prefix share `87.8 / (87.8 + 59.1)` of combined prefix+suffix length). The harness supplies the preserved prefix in a fresh prompt and no separate full-regeneration control was measured.

### 3. Independent Second Coding Benchmark: Unmodified MBPP-Sanitized-120 (`Qwen3-1.7B-4bit`, `N = 120`)

Exposing `test_list[0]` as the single public specification example while evaluating all assertions (`test_list[0:]`, including sealed `test_list[1:]`) in the hidden scorer (`Canonical sanity pass = 119/120`, `Dummy = 0/120`, `AUROC(pub_fail + nll_mean) = 0.943`, `AUROC(nll_mean) = 0.675`, `40/40` precision on public failures):

| Method | Pass@1 | Solved | Mean Tokens | vs. Greedy | vs. BF-Think | Notes |
|---|---:|---:|---:|---:|---:|---|
| Greedy Fast (`N=1`) | 57.50% | 69/120 | 65.5 | 1.00x | 0.17x | `AUROC(pub_fail + nll_mean) = 0.943`, `nll_mean = 0.675` |
| BoN-PubLogP (`N=8`) | 62.50% | 75/120 | 532.3 | 8.13x | 1.36x | |
| BoN-PubMV (`N=8`) | 62.50% | 75/120 | 628.1 | 9.59x | 1.60x | `75,367` total generated tokens |
| Refine Fast (`K=2`) | 57.50% | 69/120 | 91.2 | 1.39x | 0.23x | Single public assert causes 1-test overfitting |
| BF-Always-Think (`256+224`) | 64.17% | 77/120 | 392.1 | 5.99x | 1.00x | |
| **SCEB-BF PubOnly** | **65.83%** | **79/120** | **222.0** | **3.39x** | **0.57x** | +8.33 pp (`p=0.0020`) vs. Greedy, **2.83x fewer vs. BoN-PubMV-8** (`[2.42x, 3.39x]`), **1.77x fewer vs. BF-Think** |
| **SCEB-BF Lite (`q85`)** | **66.67%** | **80/120** | **262.1** | **4.00x** | **0.67x** | Matches non-thinking Oracle Pass@8 (66.7%), **2.40x fewer vs. BoN-PubMV-8**, **1.50x fewer vs. BF-Think** |
| **SCEB-BF Balanced (`q65`)** | **66.67%** | **80/120** | **312.2** | **4.77x** | **0.80x** | `37,465` total tokens, +9.17 pp (`p=0.0010`) vs. Greedy, +2.63 pp vs. RandomGate |
| Abl: AnchoredRep (`q65`) | 64.17% | 77/120 | 312.7 | 4.78x | 0.80x | `37,525` total tokens, -2.50 pp (`+5/-2`, `p=0.4531`) vs. Balanced |
| Abl: No-FastRep (`q65`) | 67.50% | 81/120 | 294.5 | 4.50x | 0.75x | **Disabling Tier-1 fast repair solved 81/120 at 35,345 tokens vs. 80/120 at 37,465 tokens for Balanced** |
| Abl: No-EntGate | 68.33% | 82/120 | 475.2 | 7.26x | 1.21x | Surpasses Oracle Pass@8 (66.7%) at +52% more tokens |
| Abl: RandomGate (43% exit) | 64.04% | ~77/120* | 287.5 | 4.39x | 0.73x | `+-1.62%` (1,000 trials), *rounded Monte Carlo expectation |

**Pooled Coding Prompt-Configuration Comparison (`HumanEval-164 + MBPP-Sanitized-120`, `N = 284` problems):**
- Across all `82` public-test failures (`42` HumanEval + `40` MBPP): post-attempt hidden pass rate is **31.7% (26/82)** for clean-slate vs. **15.9% (13/82)** for anchored (**2.0x**, `+16/-3`, exact two-sided McNemar **$p = 0.0044$**). Across the `80` initially hidden-wrong drafts (`40` HumanEval + `40` MBPP), true fixes are **30.0% (24/80)** vs. **13.8% (11/80)** (**2.18x**, `+16/-3`, exact McNemar **$p = 0.0044$**).
- End-to-end (`SCEB-BF Balanced` vs. `Abl: AnchoredRep` under the same generation cap): **65.85% (187/284)** vs. **60.92% (173/284)** (**+4.93 pp**, `+16/-2`, exact two-sided McNemar **$p = 0.0013$**).

---

## Pure Lean 4.36.0 Formalization (`lean/SCEBTheory.lean`)

All ten named theorems across five groups compile under Lean 4.36.0 (`Init`-only, zero Mathlib, zero `sorry`) using **standard Lean axioms only (`propext`, `Quot.sound`, plus `Classical.choice` for `bayes_optimal_stopping_iff`, with zero custom axioms)** and pass kernel replay via `lake env leanchecker -v SCEBTheory`.

| Theorem | Lean Identifier | Statement |
|---|---|---|
| Theorem 1a | `sceb_strictly_fewer_tokens_at_equal_hard_budget` | Strict token dominance over Uniform `BoN-N` at equal hard compute when `(wE+wH)*g < wE*(N-1)*C` |
| Theorem 1b | `sceb_exceeds_3x_efficiency_in_realistic_regime` | Strict `> 3x` token reduction for zero-token gating when `wE >= 3*wH` and `N >= 12` |
| Theorem 1c | `sceb_strict_pareto_dominance_matched_tokens` | Strict accuracy dominance at matched total tokens when `wE*(fEN - fE1) < wH*(fHM - fHN)` |
| Theorem 2a/b | `differential_disambiguation_beats_mode_collapsed_mv`, `differential_oracle_cheaper_than_extra_rollouts` | Behavioral deduplication + differential oracle strictly beats mode-collapsed Majority Vote and costs less than extra rollouts |
| Theorem 3 | `prefix_fork_exact_savings`, `prefix_fork_strict_savings` | Exact `(k - 1) * P` token savings for prefix-forking from verified prefix length `P` |
| Theorem 4 | `bayes_optimal_stopping_iff` | Exact discrete Bayes-optimal stopping rule `(pNext - pCur) * V > dC` |
| Theorem 5a/b | `sceb_bf_strictly_cheaper_than_unconditional_thinking`, `clean_slate_strictly_dominates_anchored_equal_tokens` | Theorem 5a: conditional uniform-cost inequality accounting for failed Tier-1 fast-repair cost `wH * Tr` whenever `(wE+wR+wH)*Tf + wH*Tr < wE*Tbf + wR*(Tbf - Tr)`. Empirically, HumanEval Balanced totals `50,098` vs. `63,037` tokens for `BF-Always-Think`, including all `3,860` tokens from `38` failed fast repairs. Theorem 5b: assuming `aAnch < aClean` at equal thinking budget, clean-slate strictly increases accuracy |

---

## One-Command Independent Verification

Requires Python 3.9.6+ (standard library only) and Lean 4.36.0 (`lake` + `leanchecker`):

```bash
./verify_all.sh
```

`verify_all.sh` automatically verifies:
1. Pure Lean 4.36.0 compilation (`lake build`), zero `sorry`/`axiom`/`admit` declarations, standard-axiom-only verification (`propext`, `Classical.choice`, `Quot.sound`, zero custom axioms), and kernel replay (`lake env leanchecker -v SCEBTheory`).
2. Independent Python 3.9.6+ stdlib-only recomputation and assertion from the archived per-problem paired arrays in `results/`: all `56` full-cohort deterministic method rows (`24` HumanEval-164, `16` GSM8K-100, `16` MBPP-120), all `11` published rank AUROCs (`3` HumanEval-164, `3` overlapping `HumanEval/0..39` pilot, `3` GSM8K-100, `2` MBPP-120), anchoring and prefix-forking decompositions, all `18` HumanEval-164 archived `stats_tests`, all `9` MBPP-120 archived `stats_tests`, all `8` GSM8K-100 archived `mcnemar` records, and all `7` published paper/README 95% bootstrap CIs (10,000-draw PCG64, seed 12345). The `12` archived summary `stats_tests` of the overlapping 40-problem pilot (`results/humaneval_qwen3-1_7b-4bit_pilot40_bf.json`) have no standalone per-problem paired matrix packaged and are authenticated by `SHA256SUMS.txt`.
3. Cryptographic integrity of all tracked files via `SHA256SUMS.txt`.
4. Public repository hygiene checks (local paths, em-dashes, prose semicolons, Markdown LaTeX macros, and CFF 1.2.0 metadata).

---

## Repository Layout

- `lean/SCEBTheory.lean`: Pure Lean 4.36.0 formalization (`lakefile.toml`, `lean-toolchain`)
- `src/`: Execution and behavioral clustering helper (`sandbox.py`), MLX batched inference + budget-forcing engine (`mlx_engine.py`), benchmark harnesses (`run_humaneval_sceb_bf.py`, `run_gsm8k_sceb.py`, `run_mbpp_sceb_bf.py`), and stdlib verifier (`recompute_tables.py`)
- `results/`: Archived summary JSONs and per-problem paired outcome matrices (pass bits and integer generated-token counts)
- `scripts/make_figures.py`: Reproducible Matplotlib script generating all paper figures and summary graphics
- `paper/`: LaTeX source (`main.tex`, `references.bib`), vector figures (`figures/`), and compiled PDF (`main.pdf`)

## License

MIT License (see [LICENSE](LICENSE)).
