# 353M: the first generation (archived)

This directory collects the July technical report, the run history and later retrospective scores for the first model trained on the RTX 5090. The release history uses its two retained checkpoints for comparison. [Project failure analysis](../../CHALLENGES.md)

| | Details |
|---|---|
| Architecture | 353M — 18 layers / d_model 1024 / d_ff 3840 (SwiGLU) / 16 heads / 32K BPE |
| Data | codeparrot/github-code Python, loose filter (`.py` + length), ~10.6 B unique |
| Actual training | 16.09 B cumulative (8 B duplicated by a resume bug, ~2.5 B tail never seen) |
| LR schedule | cosine annealing, 2.4e-4 → 2.4e-5, 500-step warmup |
| Best/final loss | 0.91 @ step 134,800 / 1.21 @ step 280,591 |
| Emergence | recursive fibonacci structure at ~7.74 B tokens (11/14 seeds at step 135K) |
| August algorithm rubric | **6/100** at step 140,000 and **4/100** at the final step 280,591 (10 tasks × 5 seeds) |
| December review of the saved code | **14/110** and **6/110** at the same two steps. The review revised six and four historical grades respectively and included all five seeds of the previously ungraded eleventh task, `is_prime`. [Scoring details](../../ablation/README.md#cross-model-comparison-the-headline) |
| Short-function experiments | Continued next-token training on bare code. The saved benchmark checkpoint passed 0/30 execution tests. |

## Training conditions

The three known defects (also recorded in the root [`CHALLENGES.md`](../../CHALLENGES.md)):

1. **Resume re-read from file 0**: `--auto-resume` restarted the dataset from the top, so ~8 B tokens got trained twice while ~2.5 B never appeared. The "16.09 B trained" figure is ~2× inflated in coverage.
2. **Loose filtering**: `.py` + length only. No quality gates, no contamination removal, no metadata strip (the current pipeline in `src/data/filter.py` fixes this with strict filtering + copyright + content checks).
3. **Mid-training LR bump without optimizer reset**: loss spiked 1.16 → 1.58 and generation regressed until the optimizer dynamics recovered.

The merged 435M v2 later scored 66/100 under the same August rubric. Depth, training data, token budget and resume behavior also differed between the model generations. [Comparison](../../ablation/README.md#cross-model-comparison-the-headline)

## The continuation run (8B → 16B)

The model was later continued to 16.09B cumulative tokens on the same corpus, with the resume bug still active (the first ~8B got trained twice). A 14-seed human review of both checkpoints, eight tasks each (2026-08-31), measured:

| Measure (14 seeds) | 8B checkpoint | 16B checkpoint |
|---|---|---|
| fibonacci: recursive structure | 14/14 | 7/14 |
| fibonacci: correct base case | 0/14 | 0/14 |
| quicksort: an actual implementation (`arr.sort()` counts as functional, not as quicksort) | 5/14 | 0/14 |
| script pass rate (fibonacci / quicksort) | 0/14 / 3/14 | 0/14 / 0/14 |

The earlier checkpoint had more recursive Fibonacci outputs under this protocol. Those observations also document the consequences of a training run that repeatedly reread earlier files.

These numbers measure *recursive structure*, not correctness. `TECHNICAL.md`'s own 14-seed table (steps 46.4K / 70K / 135K / 141.6K) records correct and usable rates for the pretraining checkpoints, which is a different measure on the same model.

## Files

| File | What it is |
|---|---|
| `README.md` | this index and the later comparison of the two 353M checkpoints |
| `TECHNICAL.md` | the full technical report (617 lines) |
| `CHALLENGES.md` | the original war stories (including the JAX→WSL2→PyTorch platform wars) |
| `loss_curve.png` | training loss curve |

The unified pipeline in `src/` covers the same ground (with `--num-layers 18 --d_ff 3840 --lr-schedule cosine` reproducing this generation's architecture and schedule). The original 353M scripts (train.py written on JAX, later train_pt.py, plus the 6 eval variants) were intentionally folded into the unified `src/train.py` and `src/eval/eval.py` — that folding is the point of the rebuild, so they're not carried over as duplicates.
