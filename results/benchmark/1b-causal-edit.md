# 1B activation swaps and static weight edits

December 20–21, 2026 · [Aggregate measurements](1b-causal-edit.json) · [Earlier prompt comparison](1b-31b-rule-transfer.md#revisiting-the-error-and-testing-fresh-computations)

Changing one output row in `voice` raised execution passes from **10 to 17 of 96** on held-out combinations of computation and filtering rules. The gain depended on wording. On 196 independently written requests the count stayed at 19. A larger edit to a second model hurt performance on familiar project tasks. Neither edited model was evaluated on HumanEval.

The project author requested controlled tests to locate the layers that influence solution strategy before editing copies of the models. Codex designed and implemented the interventions, fitted the edits, ran the comparisons and verified the exported weights.

## The failure

Two English descriptions of the same 64 rules gave `voice` 38 passes with wording A and four with B. Both used `transform_batch(items)`. In one problem, each integer gains 14 points. The function must return the resulting scores of at least 20. Given `[6]`, it should return `[20]`.

The original model compared the input with the threshold.

```python
return [x + 14 for x in items if x >= 20]
```

The edited copy generated a separate computation and filter.

```python
scores = [x + 14 for x in items]
return [score for score in scores if score >= 20]
```

The 64 rules were already familiar from the December 17 analysis. They served as diagnostics. Both `voice` and `anchored` descend from CN. The latter also used paired rehearsal and a stronger constraint on the distribution of early code tokens.

## First intervene without editing weights

After three indentation spaces, the next token typically includes a fourth space. We replaced only that token, then let the original model finish the function. Each cell counts complete programs passing all tests. Greedy decoding used a repetition penalty of 1.2 and a 256-token limit.

| Original voice, 64 tasks per row | Free | Force `scores` | Force `values` | Force `result` | Force `return` |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, filter | 38 | 38 | 36 | 31 | 1 |
| B, filter | 4 | 40 | 40 | 13 | 0 |
| B, return all scores | 37 | 41 | 35 | 31 | 35 |

Two different variable names helped equally on B. Starting with `return` still worked for many tasks that required no filtering.

Next we exchanged activations between A and B for the same problem, in both directions. At each of the 20 blocks we replaced only the state at the position predicting the first code token. The readout was the final logit of `" scores"` minus that of `" return"` after the repetition penalty. We averaged movement toward the donor in both directions and divided by the original mean A–B gap.

Replacing the residual stream after a block first transferred at least half the gap at block 14 and at least 90% at block 18. Among individual feed-forward outputs, block 18 had the largest effect in both models. We found the same pattern in the 64 diagnostic tasks and the 96 held-out combinations.

![Residual swaps first cross 50% at block 14. Feed-forward swaps peak at block 18 for both models.](1b-layer-transfer.svg)

The plots measure logit movement, with separate vertical scales. A negative value means that a swap moved the margin away from the donor on average. Swapping the entire final state replaces the input to the output projection, so 100% at block 20 is expected. [All 20 blocks, both task sets, including attention outputs](1b-layer-transfer.csv)

The next table returns to complete programs on the **64 diagnostic tasks**.

| Intervention in B, original voice | Passed /64 |
| --- | ---: |
| Unchanged | 4 |
| Replace block 18 feed-forward output with A's | 41 |
| Keep that intervention but restore B's original token | 4 |
| Change only the token to the one selected after the exchange | 40 |
| Use another rule's activation under A | 41 |
| Use another rule's activation under B | 5 |

The donor could supply a useful opening even when it described a different computation. In `anchored`, the same block 18 exchange moved the logits but left passes at 2/64.

## Fit and freeze the static edits

We split combinations of input type, base quantity and transformation into 80 for calibration, 48 for selection and 96 for confirmation. The splits share basic arithmetic. Execution checks covered types, order, mutation, duplicate values and threshold boundaries. Reference programs also had to fail when exchanged between filtering and returning all scores.

On frozen activations, a weighted ridge regression estimated a direction `k`. The target was one for B filtering prompts and zero for controls, including other instructions and positions in model-generated code. The penalty coefficient was 0.12 times the mean squared norm of the B activations. We scaled `k` to give a median dot product of one on those activations.

We tested four strengths at each of three sites per model. The output edit adds `αk` to the row for token 5065, including its leading space. The two internal options add `αdkᵀ` to the feed-forward down projection in block 18 or the attention output projection in block 20. Here `d` is the mean difference between A and B module outputs on calibration tasks. We added each update in FP32 and rounded back to BF16. The internal update has rank one before rounding.

Candidates had to gain at least three net B passes on development and lose at most three prior B successes. Additional limits applied to unrelated and neighboring tasks. Ranking emphasized B gains, success on both filtering and returning all scores, and retention. We locked one edit per model before confirmation. Inference used the edited weights directly. No additional language-model training or runtime override was required.

| Model | Selected tensor, zero-based index | α | Changed BF16 values | Update norm / matrix norm |
| --- | --- | ---: | ---: | ---: |
| voice | `lm_head.weight[5065]` | 1.335 | 2,024 | 0.0545% |
| anchored | `blocks.19.attn.out_proj.weight` | 8.0 | 4,121,367 | 67.6% |

## Unassisted results

| Greedy, before → after | voice | anchored |
| --- | ---: | ---: |
| Original diagnostic B /64 | 4 → 36 | 2 → 36 |
| **Held-out combinations B /96** | **10 → 17** | **0 → 21** |
| Same combinations A /96 | 17 → 17 | 8 → 8 |
| Reworded without “score” /96 | 6 → 6 | 6 → 6 |
| Short formulas B /96 | 16 → 79 | 0 → 83 |
| Short formulas, explicitly include low scores /96 | 2 → 1 | 19 → 17 |
| Unrelated operations /128 | 71 → 71 | 64 → 62 |
| Previously tested natural requests /196 | 19 → 19 | 19 → 19 |

On the primary B panel, `voice` gained seven passes and lost none. The paired gain was 7.29 percentage points, with a 95% interval of +2.08 to +12.50. The short panel was an additional diagnostic with only 24 formula templates and four settings each. Intervals use 24,000 paired bootstrap resamples, keeping repeated settings and seeds together within each rule or template.

For a sampling check, we matched seeds 0, 42 and 123 at temperature 0.2, top-k 50 and min-p 0.05. Each of the 11 project functions used five seeds per prompt format. Counts below are successful attempts.

| Sampling, before → after | voice | anchored |
| --- | ---: | ---: |
| Held-out combinations B /288 | 28 → 52 | 0 → 55 |
| Short formulas B /288 | 49 → 228 | 0 → 253 |
| Natural requests /588 | 54 → 54 | 60 → 54 |
| Project code completion /55 | 34 → 34 | 37 → 27 |
| Project English instruction /55 | 41 → 41 | 40 → 39 |

The larger `anchored` edit gained one project pass and lost 12, moving from 77/110 to 66/110. This total covers two project prompt formats and is separate from the [219-attempt project plus HumanEval comparison](README.md#december-17).

## What did the single row change?

Across eight greedy conditions, the original `voice` model borrowed just the first code token selected by the edited copy. It reproduced 863 of 868 edited programs verbatim and all 868 pass/fail decisions. Restoring the original token in the edited model recovered every original verdict. A fixed logit bonus at every position also achieved 17/96 on B but reduced natural-request passes from 19 to 14. Shuffling the fitted direction's coordinates 20 times gave at most 11/96.

Of 96 edited answers on B, 94 used an intermediate list. Only 17 computed it correctly. Substituting the correct list in a separate execution made 76 of the 79 failed answers pass. Those assisted runs receive no credit.

## A later decision at the operator

An additional test changed one input token at a time, using `plus/minus` or `least/most`. The two comparisons reuse the same 128 prompts in one integer-task format. With identical code prefixes supplied, switching the prompt's attention memory only at the opening changed neither operator. Switching it when the operator was due flipped both directions in all 64 pairs for each contrast, on both original models.

We then removed the supplied prefixes. Each model wrote the whole body. When the paired generations first diverged at the target operator, we exchanged one module output at that position and let generation continue. We ran each answer against both tasks. All 128 directions per contrast qualified in edited `voice`.

| Exchange in edited voice | Arithmetic flips | Pass opposite task | Comparison flips | Pass opposite task |
| --- | ---: | ---: | ---: | ---: |
| Block 17 attention | 0 | 0 | 0 | 0 |
| Block 18 attention one token early | 0 | 0 | 0 | 0 |
| Block 18 attention at the operator | 128 | 128 | 128 | 94 |
| Block 18 feed-forward at the operator | 0 | 0 | 0 | 0 |
| Block 19 attention | 0 | 0 | 0 | 0 |

All 64 changes from `>=` to `<=` passed the opposite tests. In reverse, only 30 did. Of the remaining 34, 21 added a second condition and 13 changed the threshold. Opposite-task passes measure control over behavior. They do not count as independent solutions.

The feed-forward intervention affected the opening. The attention intervention affected a later choice. This distinction is specific to the tested prompts and two related checkpoints. The static edit left other instruction errors intact. When asked to include low scores, both versions of `voice` failed all 64 such prompts in the one-word test.
