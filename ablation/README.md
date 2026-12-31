# Ablation Framework

The ablation framework compares checkpoints of the 435M v2 architecture. Some runs vary the number of training tokens, and others vary the data pipeline. The 18B comparison records differences in source composition and replayed tokens alongside its results.

Each experiment is a separate experiment: run the training script below, collect the checkpoint, run it against the eval suite. The framework itself is the deliverable here: the 353M first version had no way to attribute its success to data, scale, or schedule, and this is the gap the framework closes.

## Setup

```bash
# data scaling: memmap slice of the merged train.bin
py -3.12 ablation/ablation_data_scaling.py --scale 1B

# data quality: filtered vs no-filter
py -3.12 ablation/ablation_data_quality.py --mode compare

# tokenizer comparison
py -3.12 ablation/ablation_tokenizer.py --mode compare

# context length
py -3.12 ablation/ablation_context_length.py --ctx compare

# evaluation (per-sample generation; batch+mask OOMs, see CHALLENGES.md)
py -3.12 ablation/ablation_eval.py
py -3.12 ablation/eval_cross_models.py
```

Each entry point runs on its own; the shared model/training/inference code lives in `ablation_common.py`.

### Paths this repository does not ship

`eval_cross_models.py` is the one script that reads outside this repository: it loads the
earlier 353M first version from a sibling checkout, `<parent>/code-llm-project-353M/`,
expecting `checkpoints/` and `tokenizer/` under it. That is deliberate — the cross-model
table at the bottom of this file compares this project against that one, so both models
have to be loadable at once. The sibling project's checkpoints are not shipped here (they
are large), and its own sources are archived under `archive/353M/`. Point the constants at
the top of the script at wherever you keep that checkout if your layout differs.

`src/data/filter.py` carries a `CODE_LLM_PROJECT` constant for the same legacy sibling
layout, used only when filtering the original 353M corpus; the clean-rebuild path in
`data/README.md` does not touch it. Everything else in this directory runs against this
repository alone.

## Results

### 1. Data scaling (recursion emergence on fibonacci, 5 seeds): done

| Tokens | 1B | 2B | 5B | 10B | 20B | 31B (merged) |
|---|---|---|---|---|---|---|
| Recursive structure | 0/5 | 0/5 | 0/5 | 2/5 | 2/5 | **5/5** |

Recursion emerges between 10B and 31B. That matches a finding from the 353M first version, whose breakthrough came between ~2.6B and ~7.7B on a weaker data diet: recursion is a late, qualitative acquisition, not a smooth improvement. Loss barely moved in that window while generation quality jumped.

### 2. Data quality (filtered vs no-filter): 1B pilot + the 18B full run

#### @1B pilot

| @1B tokens | filtered v2 | no-filter | Δ |
|---|---|---|---|
| Val loss | 1.71 | 1.91 | **−0.20** |

#### @18B comparison (report dated 2026-09-10)

The filtered checkpoint came from the August v2 run. The weak-filter run reached its comparison checkpoint in September. The date identifies the report, not the start of either training run.

The matched evaluation uses filtered v2 at step 375,000 (18.004B tokens) and the weak-filter run at step 380,000 (18.002B). They share the 435M architecture and validation set. The weak-filter checkpoint had reread about 5.97B tokens and used a different source mix.

| @18B (training-log val, token-aligned) | filtered v2 | no-filter | Δ |
|---|---|---|---|
| Val loss at the 18.00B mark | **1.4103** | 1.4315 | **−0.021** |
| Average over 73 matched points (0.23–18.7B) | — | — | **−0.118** |
| Late window (15.0–18.7B, 16 points) | — | — | −0.067 |
| Window best (15–18.7B) | **1.3173** | 1.4133 | −0.096 |

The filtered run had lower validation loss at 72 of 73 matched points. The mean gap in the 15.0–18.7B window was 0.067 and the gap at 18B was 0.021. The repeat and source-mix differences limit attribution to filtering alone.

> Detailed analysis in **[`ABLATION_REPORT.md`](ABLATION_REPORT.md)** (matched-scale report: design, token-aligned val, failure modes, HumanEval, threats to validity).

#### What the 18B evaluation actually measured (review of generations, 5 algorithms × 10 seeds)

| Failure pattern | no-filter @18B | filtered v2 @18B | Interpretation |
|---|---|---|---|
| `exec_fail` (implemented but broken) | 30/50 | 19/50 | no-filter tries harder but writes broken code |
| `MISSING_struct` (no `mid` / no recursion) | 20/50 | 18/50 | both incomplete |
| `BANNED_cheat` (`arr.sort()` / `sorted(arr)`) | **0/50** | **13/50** | **v2 @18B resorts to builtins; no-filter never does** |
| Correct intent & style (docstring, edge cases) | low | high | v2 @18B writes GitHub-style code but can't implement |
| Correct implementations in this five-algorithm grid | 0 | 0 | Both scored 0/50 under this assessment |

At 31B the merged v2 scored 66/100 on a different ten-task rubric. The two protocols measure different outputs and have different denominators.

#### HumanEval (docstring-style prompts, 163 scored problems × 10 seeds × 2 models = 3,260 generations, September report)

| Model | pass | human-reviewed |
|---|---|---|
| no-filter @18B | 0/1,630 | 0, all outputs are comment walls / import dumps (docstring-blind, expected) |
| filtered v2 @18B | **4/1,630 (0.2%)** | **1 problem truly solved** (HumanEval/30 `get_positive`: `[i for i in l if i > 0]`, a correct implementation, reproduced across 4 seeds) |

Four filtered-run samples solved the same HumanEval problem. That observation establishes one successful task under this protocol. The recorded set excluded `HumanEval/0`. [Run details and task coverage](ABLATION_REPORT.md)

### 3-5. Tokenizer / context length / LR schedule status

**Tokenizer: I closed this row without a training run (2026-09).** One clean same-family variant was measured, vocabulary size (32K → 48K → 64K) on identical data and recipe: compression improves by only **+1.6% / +2.8%** bytes-per-token, while the untied embedding and output head grow by **+7.5% / +15.1%** parameters. That is an upside-down trade before any training dynamics are considered, and a larger vocabulary also dilutes per-token gradients.

At any affordable budget (~0.1–1B tokens) the effect sits below run-to-run noise. An earlier 353M-era check on tokenizer *training-sample size* (~31K → 624K samples) produced token-for-token identical encodings on 6 of 7 test snippets, and the old "v1 failed because of its tokenizer" attribution has been superseded by the frozen-training bug in v1's resume path (summarized in [`../CHALLENGES.md`](../CHALLENGES.md)). For scale: a generic English tokenizer (GPT-2) burns **+66% tokens** on the same code. The row is closed as *not run, by design*: measured, reasoned and decided rather than skipped.

**Context length.** I did not run the training comparison. The proposed budget was 50M tokens per arm. Earlier experiments on these tasks used billions of tokens and still gave sparse execution results, so a comparison at 50M looked unlikely to distinguish the two context lengths.

Closed by design, on the same standard as the tokenizer row: decided with reasoning rather than skipped. The script and its readiness check are still in the repository (`ablation/ablation_context_length.py`).

The LR-schedule row is unchanged (no run performed or scheduled).

## Evaluation methodology (a result in itself; see DESIGN.md §8.3)

1. An implementation that calls `arr.sort()` and then returns the sorted list can pass output tests without implementing quicksort. The later checks inspect the implementation as well.
2. **Review and execution answer different questions.** A tab/space mix can cause a `TabError` even if the algorithm looks correct. Historical review labels do not establish who assigned each grade.
3. **HumanEval prompts.** Base generations often continued a docstring with comments. In the 18B dated comparison above, the filtered checkpoint solved `HumanEval/30` on four seeds. The project algorithm tasks use a separate prompt format.
4. **Batch generation OOMs**: per-sample generation (~1 GB peak) beats batched attention-mask generation (5× estimated peak).

## Cross-model comparison (the headline)

Ten rubric-scored tasks used five generation seeds (0–2 points per attempt, maximum 100). The five named algorithms used bare signatures. The simple functions included short docstrings. The run also generated `is_prime`, which has no row in this August score sheet. Five task subtotals are displayed.

| Model | fib | quicksort | binary_search | two_sum | mergesort | **Total** |
|---|---|---|---|---|---|---|
| 353M @8B (step 140,000) | 5 | 1 | 0 | 0 | 0 | **6/100** |
| 353M @16B (continued on repeated data) | 3 | 0 | 1 | 0 | 0 | **4/100** |
| **435M @31B (this repo)** | 7 | 8 | 8 | 8 | 9 | **66/100** |

In December, a review of all 55 saved algorithm completions per 353M checkpoint revised six of the earlier checkpoint’s fifty historical grades and four of the later checkpoint’s. For example, `reverse_string` at seed 0 returned `s[::-1]` at 8B, and `sum_list` at seed 123 returned `sum(nums)`. The August sheet gave both zero. At 16B, `binary_search` at seed 123 consisted only of an unfinished docstring and had received one point. Both checkpoints scored zero on the five previously ungraded `is_prime` attempts. The revised totals are **14/110 at 8B and 6/110 at 16B**. [Full benchmark, samples and original grades](../results/benchmark/README.md)

The final 353M checkpoint includes repeated training data from online restarts. In a separate 14-seed review, the two checkpoints produced recursive Fibonacci structures 14 and 7 times. The 435M comparison also changes depth, corpus and training duration. [353M archive](../archive/353M/README.md)
