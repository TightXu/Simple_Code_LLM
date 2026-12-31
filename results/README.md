# Experiment history

[Repository](../README.md) · [Checkpoint table](benchmark/execution.csv) · [Scoring protocol](benchmark/README.md)

[Find an experiment by symptom](../README.md#experiments) · [Model names](benchmark/README.md#checkpoint-names) · [Which 360 pairs?](benchmark/README.md#which-360-pairs)

## Where the weights came from

![Four independent pretraining runs. G9 descends from 435M v2. The 1B merged base starts mix42, A, B and the I branch. CN starts eleven variants.](lineage.svg)

Each arrow starts at the weights used to initialize a run or make an edited copy. The diagram shows selected branches. A suffix such as `AQ_24` gives the step within that run.

- **Pretraining.** [353M](../archive/353M/README.md), [435M v1 and v2](../CHALLENGES.md) and [1B](../DESIGN.md#12-scaling-to-11b) started independently. The 1B run reused v2’s tokenizer and packed corpus. [G9 seed 46](../post-training/POST_TRAINING.md#5-what-ships-and-why) started from the merged v2 base.
- **1B starts.** [mix42](post-training-audit/README.md#training-order-and-checkpoint-selection), [A, B and I](benchmark/1b-specification.md) each started from the unedited merged base. The [December 4 import edit](post-training-audit/1B-SFT-WEIGHT-EDIT-summary.md) used a copy of mix42. No later SFT here started from that edit.
- **Selected continuations.** [I → Q → AH → AO → AQ](#paired-training) → [CN](benchmark/1b-31b-followup.md). All [11 students](benchmark/1b-31b-rule-transfer.md#development-record) started separately from CN. [preserve](https://huggingface.co/TightX/code-llm-1b-preserve) is the released student. [voice and anchored edits](benchmark/1b-causal-edit.md) used copies of those two siblings.

## Reading the timeline

The dates below refer to 2026. The December comparison also rescored earlier checkpoints. [September SFT](../post-training/README.md) includes training scripts and generations. The [October and December 4 audit](post-training-audit/README.md) covers checkpoint selection, reviews and the first edit. [Benchmark records](benchmark/README.md) cover the common scores and later experiments.

## July–August · Pretraining and restart behavior

The early 200M trial preceded the 353M run. The [platform experiments](../archive/353M/CHALLENGES.md) moved from JAX and WSL to native PyTorch. The pilot has no comparable two-suite evaluation.

| Run | Observation | Change in the next run |
| --- | --- | --- |
| 353M | After a restart the streaming loader reopened earlier files. The 16.09B-token counter included repeated data. | Track file position separately from optimizer steps and compare snapshots on saved prompts. |
| 435M v1 | Validation loss stayed near 1.974 and then 2.317 across two stages. Resume had loaded a new model while the optimizer still held references to the old parameters. | Rebuild the training state around one model instance and verify updates after resume. |
| 435M v2 | Resuming during cooldown restored the peak learning rate. | Use the initial rate as the reference and check the actual trace. |

**353M evaluation.** The evaluation used steps 140,000 and 280,591. The first-stage training save at 141,600 is a separate checkpoint. On 14 Fibonacci samples per checkpoint, the number with a recursive structure fell from 14 to seven. An August ten-task review also missed working completions and omitted `is_prime`. Reviewing all 11 tasks gave 14/110 and 6/110 rubric points. The corresponding execution totals were 1/55 each.

**Early fine-tuning.** A small 353M branch continued next-token training. Some early scores reused training examples or measured keywords. They cannot establish transfer to unseen tasks and are excluded from the execution table.

### September 10 report on filtering

**18B comparison.** The 435M rebuild used a 32K Python tokenizer and one packed stream in the order CodeParrot, The Stack, StarCoderData. The August v2 checkpoint at step 375,000 and the September weak-filter checkpoint at step 380,000 reached validation losses of 1.4103 and 1.4315 at about 18B tokens. Source mix changed and the weak-filter run reread 5.97B tokens. The gap cannot be attributed to filtering alone.

Both passed 0/50 on five algorithms. All four filtered HumanEval passes in 1,630 attempts came from the same task. The [later 11-function and 164-task evaluation](benchmark/README.md#initial-comparison) gave the same checkpoints 9/219 and 0/219. The prompts and sampling budgets differ.

[353M archive](../archive/353M/README.md) · [Restart failures](../CHALLENGES.md) · [Data pipeline](../data/README.md) · [Filtering experiment](../ablation/ABLATION_REPORT.md) · [Scoring corrections](../ablation/README.md#cross-model-comparison-the-headline)

## September–October · SFT selection and the 1B run

G9 seed 45 led the repeated 11-function comparison, 359/440 versus seed 46’s 329/440. After seven candidates were fixed, the order reversed on 12 new functions, 134/240 versus 155/240. That panel selected seed 46 for release. Self-distillation retained only 19% of candidates. A tensor alias corrupted the first interpolation sweep. After rebuilding it, none of 17 blends beat the stronger parent. [Eight approaches](../post-training/POST_TRAINING.md#3-what-was-tried) · [Tuning and release generations](../post-training/results/RAW-INDEX.md)

<a id="one-billion"></a>

### A new 1B base and the October SFT

The 1B run kept the 435M v2 tokenizer and packed corpus. The new model had 20 blocks, 16 heads, width 2,048 and feed-forward width 5,120. Training used [FP8 linear layers](../src/train_wsm.py). The October base is an equal average of 21 checkpoints from step 620,000 through 630,000. The log records 30,977,679,360 tokens and validation loss 1.160929 at the last step. That loss belongs to the training checkpoint, before averaging.

| SFT release | Packed order | Instruction / signature tokens in full pool | Selected step |
| --- | --- | ---: | ---: |
| 435M G9 | Signatures first | 4.902 | 2,800 |
| 1B mix42 | Instructions first | 2.125 | 2,100 |

The October study compared three starting checkpoints, then tested instruction-only and mixed SFT. Both released SFT loaders read chunks sequentially. At its best validation save, mix42 had read 6,248 signature chunks out of 67,200. The trainer saved weights before refreshing counters. The step labels were 2,000 for mix42 and 2,600 for G9. Training logs identify the actual steps above.

[September selection](../post-training/POST_TRAINING.md) · [Held-out task counts](../post-training/results/tables/heldout_results.json) · [1B log](1b-training-log.csv) · [Loss curve](loss_curve_1b.png) · [October audit](post-training-audit/README.md)

## December 4–6 · Prompt boundaries and the first edit

Some primality completions called `math.sqrt` without importing `math`. On 32 paired attempts, supplying `import` as the first token raised the mix42 score from 1 to 32. A separate test used six held-out function signatures and eight seeds. The unchanged SFT passed 0/48, a patch transferred from the base passed 1/48, and fitting the output-row edit on the SFT itself gave 26/48.

The wider evaluation exposed a different opening problem. On the original HumanEval prompts, mix42 sampled EOS immediately on all 164 tasks. Four extra spaces reduced that count to zero and changed passes from 0 to 22. The next SFT comparison started again from the unedited merged base and evaluated both prompt endings.

[Primality edit](post-training-audit/1B-SFT-WEIGHT-EDIT-summary.md) · [Four-space control](benchmark/README.md#how-much-did-four-spaces-change-humaneval) · [14-checkpoint archive](benchmark/scores.csv)

<a id="paired-training"></a>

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

AQ led on development. Q led on the fresh panel, where all of its paired successes came from two families. [Other 20-family panels](benchmark/README.md#which-360-pairs) used different tasks, including a second comparison that day.

The [full log](benchmark/1b-specification.md) includes the controls that did not advance the selected branch, including [program composition](benchmark/1b-specification.md#earlier-checkpoints-and-transfer-across-wordings), [source overlap](benchmark/1b-specification.md#two-independent-descriptions-of-the-same-source-program), [a comparison with DeepSeek-Coder](benchmark/1b-specification.md#a-size-comparison-on-the-same-original-requirements) and [partial updates](benchmark/1b-specification.md#opencoder-data-selection-and-partial-updates).

## December 15–16 · Fixed pretraining budget

The next 38 runs (the [first 28](benchmark/1b-31b-first28.csv) plus ten) varied data selection, order, supervision and execution feedback. Starting from AQ, CN used execution rewards from eight samples for each of 1,280 training problems. Each sample’s baseline came from the other seven. It reached 35/55 on the project suite and 31/164 on HumanEval. On a separate fresh panel, AQ and CN each passed 4/360 pairs. CT led on individual development answers at 300/792, but solved both requirements in only 94/396 trials.

[Training comparisons](benchmark/1b-31b-followup.md) · [Development results](benchmark/1b-31b-development.csv) · [Checkpoint scores](benchmark/1b-31b-checkpoints.csv) · [AQ and CN comparison](benchmark/1b-31b-sealed.csv) · [Separate CT confirmation](benchmark/1b-31b-individual-confirmation.json)

## December 17 · Examples and wording

Of CN's 31 HumanEval passes, 29 came from the 76 tasks containing `>>>`. Holding those tasks and three seeds fixed gave 78/228 passes with the original marker, 78 with `...` and 78 with `---`. The apparent advantage of marked problems persisted even when examples were removed.

Eleven variants started from CN. On a [separate blind test](benchmark/1b-31b-rule-transfer.md#a-separate-blind-test-on-independently-written-families), `preserve` solved 24/720 individual requests and 0/360 pairs. On the same 240 unseen rule combinations, `triangle` passed 215 with familiar descriptions and 42 after rewording. On 196 separately written requests, it passed 24 against CN's 23. The general development winner, `preserve`, gained one project pass. It gained four HumanEval tasks and lost four, leaving its HumanEval total at 31/164.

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
