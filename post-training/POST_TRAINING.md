# Fine-tuning a 435M code model: what worked and what did not

*September 2026 experiment log for 435M v2, about 30 runs on one RTX 5090. The October 1B comparisons use a different task protocol. [October review](../results/post-training-audit/README.md)*

> In this repo: the project overview is in [`../README.md`](../README.md), pretraining design decisions are in [`../DESIGN.md`](../DESIGN.md), bug stories in [`../CHALLENGES.md`](../CHALLENGES.md). The scripts that produced everything below are in [`scripts/`](scripts/), and every raw output is in [`results/`](results/) — indexed by model and line range in [`results/RAW-INDEX.md`](results/RAW-INDEX.md).

## 1. Context

I pretrained the 435M base on about 31B tokens of filtered Python. For post-training I wanted it to handle two ways of asking for code, a plain-English request such as “write a function that checks whether a number is prime” and a bare function signature.

Everything below ran on a single RTX 5090 (32 GB). Training runs were 12 minutes to 2 hours each; ~1.9 TB of intermediate checkpoints were produced and archived.

One thing about how the work was organised, because it shaped the results. The implementation — training harness, data pipeline, evaluation harness, most scripts — was developed with AI assistance. Every finding below is backed by a reproducible artefact rather than a summary: the two most valuable ones (a silent bug in the weight-interpolation code, and a "champion" model that did not generalise) surfaced only after re-running the code that produced them.

## 2. Before optimising anything, the measurement had to be fixed

Three problems made the first few weeks of comparisons meaningless.

**Single runs are not comparable.** Same data, same hyperparameters, only the random seed changed: pass rates ranged from 65% to 82%. Any two runs can differ by 6 points with no real difference in quality. (The 65% to 82% range is the spread across the whole seed sweep; the ±6 points quoted in the README is the typical gap between any two runs, not the full spread.) Every early claim of the form "model A beats model B by 3 points" was noise.

**Validation loss does not select models.** This came up three separate times, twice in controlled comparisons where the checkpoint with the *better* validation loss was worse on tasks — once by 17 points, from the same training run, on the same data. Loss on a per-arm validation set is also not comparable across arms, since each arm's validation set comes from its own data distribution. Model selection has to be execution-based.

**The metric itself was contaminated.** The signature-column score was partly measuring output discipline rather than correctness. Correct implementations were marked wrong for printing a usage example after the function, or for sorting a list in place and returning `None` instead of a new list. A hand audit of raw generations showed that on one task, three models had all written a correct merge sort; the only difference was whether they appended `return arr` or an example — 19/20, 4/20 and 0/20 pass rates from that alone.

The fix was a protocol, not a patch: 20 attempts per task per prompt style (which cuts the uncertainty on a comparison from ±7 points to ±1.7), per-sample hand audits of raw output, a second "lenient" metric reported alongside the strict one (allowing in-place mutation conventions), and a task set that was held out of all selection. Fixing the metric changed more conclusions than any recipe change did, and it made the numbers worse.

## 3. What was tried

| # | Approach | What it was | Result |
|---|---|---|---|
| 1 | Signature data only | 29.4M tokens of `def f(...)` → body continuation | Completion works, instructions do not: 22% on the natural-language column, worse than the un-tuned base model |
| 2 | Instruction data mixed in | Adding 3M–15M tokens of public instruction data at 10:1, 3.3:1, 2:1, 1.2:1 | The first real gain: natural-language column 22% → 42% → 71%. Signature column drops as the instruction share rises |
| 3 | "Gold standard" corpus | Keep only instruction examples whose reference solution passes its unit tests (62M → 147M → 226M tokens) | The best single decision. Teaches from verified solutions instead of hoping the model will produce them: natural-language column 42% → 78% on the same protocol |
| 4 | Ratio sweep | Nominal verified-instruction-to-signature pool sizes from 1:1 through 8:1 | Scores shifted between the two prompt formats in the early sweep. The tuned checkpoints also varied across training seeds. |
| 5 | Two-stage training | Continue a previously instruction-tuned checkpoint on signature data alone | The natural-language column fell from 78% to 60% in this particular run. |
| 6 | Self-distillation | Generate many candidates, keep only those that pass the test suite, train on those | Pipeline works but the yield is too low (19% of candidates usable, ~150 useful tokens each). Shelved |
| 7 | Weight averaging ("soups") | Average the weights of two trained models, no training | 17 blends, none better than its best parent; the blends sit between the parents and closer to the weaker one |
| 8 | Multi-seed averaging | Same recipe, three seeds, averaged weights | Better than the mean of its members (+1.7), worse than the best member (81 vs 78 in one case). Buys stability, not a new record |

A note on #7: the first pass at it was wrong in a way that produced plausible numbers. The interpolation code used `v.to(torch.float32)` to get a copy for arithmetic — but when the tensor is already float32, `.to()` returns the *same* tensor, so the in-place arithmetic overwrote the parent model. Each successive blend was interpolating with a corrupted parent, compounding the error. A least-squares check against the nominal weights exposed it: files labelled 0.65 / 0.50 / 0.35 / 0.20 actually contained 0.52 / 0.26 / 0.09 / 0.02. All α-sweep results had to be withdrawn and rebuilt, and the rebuilt code now refuses to write a blend whose measured deviation exceeds tolerance.

## 4. The trap: a champion that did not generalise

By this point one model led the board: 81.6% (mean pass rate across both prompt styles, 20 attempts per task), well clear of the field. The plan was to ship it.

Before choosing the release I evaluated seven candidates on 12 new tasks. Reference implementations passed all 12 under the strict metric. Two in-place implementations also checked that the lenient metric accepted answers using the alternative return convention.

The tuning-set leader passed 134/240 strict attempts (55.8%), the lowest of the seven candidates. G9 seed 46 passed 155/240 (64.6%), the highest. Each candidate had 12 tasks × 10 seeds × 2 prompt formats. The historical `heldout_summary.json` multiplies the pass fraction by 110. The percentages here divide the per-task strict counts by 240 and multiply by 100. [Per-task counts](results/tables/heldout_results.json)

The explanation is mundane and worth stating plainly: the "champion" had been selected on a fixed set of 11 tasks over many rounds of comparison. Part of its advantage was a stable formatting habit that happened to match what those tasks rewarded — and that habit paid nothing on new tasks. This is the standard failure mode of selecting on the same set repeatedly, and it produced the single largest correction in the project: a 26-point swing between the leaderboard and an honest evaluation.

## 5. What ships, and why

The released 435M SFT uses G9 seed 46 on the merged base. The full pool contained 144,100,650 packed instruction tokens and 29,398,025 signature tokens (4.902:1). The loader read signatures first and instructions second. When the best validation weights were saved at step 2,800, it had consumed 28,681 signature chunks and 60,919 instruction chunks. Each step used 32,768 training tokens under a cosine learning-rate schedule with a peak of 2e-5. [Checkpoint selection and source order](../results/post-training-audit/README.md#training-order-and-checkpoint-selection)

The two 435M downloads contain the pretrained and instruction-tuned weights. [435M base](https://huggingface.co/TightX/code-llm-435m-base) · [435M SFT](https://huggingface.co/TightX/code-llm-435m-sft)

## 6. Limits

Three caveats apply to every number above.

1. **The benchmark is 23 short algorithmic tasks.** That is a proxy for "writes small functions correctly"; it says nothing about debugging, library use, or multi-file changes. Every number here is bounded by that.
2. **Training seeds mattered in this 435M sweep.** The observed variation of roughly six points exceeded several three-point recipe differences. The released model comes from one training seed.
3. The 12 held-out tasks informed which of seven candidates to release. Results outside those tasks require another independent evaluation.

## 7. Follow-up experiments

The September study suggested testing multiple training seeds with separate selection and confirmation sets. More ratio changes, staged schedules and weight averaging showed limited gains in the 435M runs reported here.

Execution feedback was a proposed next step at the time. The later [1B execution-feedback run](../results/benchmark/1b-31b-followup.md) raised the combined execution count from 60/219 for AQ to 66/219 for CN. Both models passed 4/360 pairs on a fresh panel. The larger model and different tasks limit what this says about the original 435M recipe.

## 8. Reproducibility

The [generation index](results/RAW-INDEX.md) maps models to line ranges in [saved attempts](results/generations/). Each record includes the prompt, completion and pass flag. See the [summary tables](results/tables/), [recorded lenient checks](results/tables/lenient_results.json) and [example recount](README.md#check-a-recorded-score). Some historical scripts expect the local training layout and execute generated code.

Results that were superseded are kept in the report as correction records rather than deleted, including the ones that made this project look worse.
