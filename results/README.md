# Experiment history

[Repository](../README.md) · [Checkpoint table](benchmark/execution.csv) · [Scoring protocol](benchmark/README.md)

The records below group related runs by the change under test. Dates refer to the experiments in 2026. Some early checkpoints were scored again in December. A run ID such as `AQ_24` names the training branch and selected update within that run.

## July–August · Pretraining and restart behavior

| Run | Observation | Change in the next run |
| --- | --- | --- |
| 200M pilot and 353M | The streaming loader reopened earlier files after a restart. The 16.09B-token counter included repeated data. | Track data position separately from optimizer steps and compare checkpoints on saved prompts. |
| 435M v1 | Validation loss stayed near 1.974 and then 2.317 across two stages. Resume had loaded a new model while the optimizer still held references to the old parameters. | Rebuild the training state around one model instance and verify updates after resume. |
| 435M v2 | A second resume problem affected the learning rate during cooldown. | Check the learning-rate trace against the schedule, then average late checkpoints. |

**353M evaluation.** The archived checkpoints were steps 140,000 and 280,591. On 14 Fibonacci samples per checkpoint, the number with a recursive structure fell from 14 to seven. An August ten-task review also missed working completions and omitted `is_prime`. Reviewing all 11 tasks gave 14/110 and 6/110 rubric points. The corresponding execution totals were 1/55 each.

**Filtering control.** The 435M rebuild used a 32K Python tokenizer and one packed stream in the order CodeParrot, The Stack, StarCoderData. At about 18B tokens, filtered and weakly filtered runs reached validation losses of 1.4103 and 1.4315. The weak-filter run had a different source mix and reread 5.97B tokens. That comparison cannot isolate filtering alone.

[353M archive](../archive/353M/README.md) · [Restart failures](../CHALLENGES.md) · [Data pipeline](../data/README.md) · [Filtering experiment](../ablation/ABLATION_REPORT.md) · [Scoring corrections](../ablation/README.md#cross-model-comparison-the-headline)

## September–October · SFT selection and the 1B run

The 435M experiments compared signature and instruction examples, source order, training seeds and checkpoint averaging. Seven candidates went to a 12-task selection set with two prompt formats and ten attempts per format. The tuning-set leader passed 134/240. G9, seed 46, passed 155/240 and became the 435M SFT release.

The 1B model reused the tokenizer and packed corpus. It was initialized from scratch. The FP8 run used a wider network, with 20 blocks, 16 heads, width 2,048 and feed-forward width 5,120. The base release averages 21 checkpoints ending at step 630,000, corresponding to 30,977,679,360 tokens. The validation loss of 1.160929 belongs to that training step.

| SFT release | Packed order | Instruction / signature tokens in full pool | Selected step |
| --- | --- | ---: | ---: |
| 435M G9 | Signatures first | 4.902 | 2,800 |
| 1B mix42 | Instructions first | 2.125 | 2,100 |

Both loaders consumed chunks sequentially. At its best validation save, mix42 had read 6,248 signature chunks out of 67,200. The checkpoint metadata still said 2,000 because the trainer saved the improved weights before refreshing its counters. The training log and data offset identify step 2,100.

[September selection](../post-training/POST_TRAINING.md) · [Held-out task counts](../post-training/results/tables/heldout_results.json) · [1B log](1b-training-log.csv) · [Loss curve](loss_curve_1b.png) · [October audit](post-training-audit/README.md)

## December 4–6 · Prompt boundaries and the first edit

Some primality completions called `math.sqrt` without importing `math`. On 32 paired attempts, supplying `import` as the first token raised the mix42 score from 1 to 32. A separate test used six held-out function signatures and eight seeds. The unchanged SFT passed 0/48, a patch transferred from the base passed 1/48, and fitting the output-row edit on the SFT itself gave 26/48.

The wider evaluation exposed a different opening problem. On the original HumanEval prompts, mix42 sampled EOS immediately on all 164 tasks. Four extra spaces changed its score to 22/164. The next SFT comparison therefore started again from the unedited merged base and evaluated both prompt endings.

[Primality edit](post-training-audit/1B-SFT-WEIGHT-EDIT-summary.md) · [Four-space control](benchmark/README.md#how-much-did-four-spaces-change-humaneval) · [14-checkpoint archive](benchmark/scores.csv)

## December 8–14 · Following different rules under one signature

A paired trial gives a model two different requirements under one function signature. Both programs must pass. Runs A and B trained for 2,801 steps and selected step 1,050. They passed 26 and 27 original HumanEval tasks. Both passed 5/288 paired trials on 16 held-out families. Additional edge cases reduced both to 1/288 on the same completions.

The next series used 22 development families. Each selected checkpoint below initialized the next row. The fresh-pairs column uses a common 20-family test sealed on December 14.

| Checkpoint | Training change | Development pairs /396 | Fresh pairs /360 | Project /55 | HumanEval /164 |
| --- | --- | ---: | ---: | ---: | ---: |
| I_576 | Mix tested functions with paired requirements and weight the parts of the answers that differ | 97 | 5 | 26 | 25 |
| Q_384 | Continue with separate descriptions of similar programs | 102 | 17 | 36 | 27 |
| AH_32 | Rehearse verified answers sampled from Q | 102 | 14 | 30 | 26 |
| AO_72 | Inline the calculation in loops or expressions, with a helper-function variant as the control | 104 | 4 | 33 | 28 |
| AQ_24 | Add loss at the first token where the two correct programs differ | 113 | 3 | 32 | 28 |

AQ led on development. Q led on the fresh panel, where all of its paired successes came from two families. Other panels also contain 20 families. Their denominators look identical, but the tasks differ.

The [full log](benchmark/1b-specification.md) includes the controls that did not advance the selected branch, including [program composition](benchmark/1b-specification.md#earlier-checkpoints-and-transfer-across-wordings), [source overlap](benchmark/1b-specification.md#two-independent-descriptions-of-the-same-source-program), [a comparison with DeepSeek-Coder](benchmark/1b-specification.md#a-size-comparison-on-the-same-original-requirements) and [partial updates](benchmark/1b-specification.md#opencoder-data-selection-and-partial-updates).

## December 15–16 · Fixed pretraining budget

The next 38 runs varied data selection, order, supervision and execution feedback. Starting from AQ, CN used execution rewards from eight samples for each of 1,280 training problems. It reached 35/55 on the project suite and 31/164 on HumanEval. On a separate fresh panel, AQ and CN each passed 4/360 pairs. CT led on individual development answers at 300/792, but solved both requirements in only 94/396 trials.

[Training comparisons](benchmark/1b-31b-followup.md) · [Development results](benchmark/1b-31b-development.csv) · [Checkpoint scores](benchmark/1b-31b-checkpoints.csv) · [Independent confirmation](benchmark/1b-31b-individual-confirmation.json)

## December 17 · Examples and wording

Of CN's 31 HumanEval passes, 29 came from the 76 tasks containing `>>>`. Holding those tasks and three seeds fixed gave 78/228 passes with the original marker, 78 with `...` and 78 with `---`. The apparent advantage of marked problems persisted even when examples were removed.

Eleven variants started from CN. On the same 240 unseen rule combinations, `triangle` passed 215 with familiar descriptions and 42 after rewording. On 196 separately written requests, it passed 24 against CN's 23. The general development winner, `preserve`, gained one project pass. It gained four HumanEval tasks and lost four, leaving its HumanEval total at 31/164.

[Prompt controls and all 11 variants](benchmark/1b-31b-rule-transfer.md) · [Selection and confirmation data](benchmark/1b-31b-rule-transfer.json)

## December 20–21 · First-token and operator interventions

In the previous study, changing the wording of 64 filtering tasks reduced `voice` from 38 passes to four. One task required adding 14 to each number and retaining scores of at least 20. The original output discarded the input 6 even though its score reached the threshold.

```python
# Original completion
return [x + 14 for x in items if x >= 20]

# Completion after the output-row edit
scores = [x + 14 for x in items]
return [score for score in scores if score >= 20]
```

Swapping the output of block 18's feed-forward network at the first code token raised the diagnostic count from 4 to 41. Restoring the original token brought it back to four. Later, when generating an arithmetic or comparison operator, the attention output in the same block could change the operator choice.

The static `voice` edit changed 2,024 BF16 values in output row 5065, the token `" scores"`. It improved greedy execution on a separate set of 96 held-out combinations from 10 to 17. Natural requests stayed at 19/196. A second edit to `anchored` reduced project passes across two prompt formats from 77/110 to 66/110. Neither edit received a HumanEval score.

[Interventions, selection and side effects](benchmark/1b-causal-edit.md) · [Aggregate measurements](benchmark/1b-causal-edit.json)
