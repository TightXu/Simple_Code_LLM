# October 2026 post-training review

These files record how the 435M and 1B checkpoints handled eleven short Python tasks at five generation seeds in each of two formats. In the **signature** column, five prompts supplied only a function declaration and six also supplied a one-line docstring. The **instruction** column used English requests. Reviewers scored each of the 55 outputs from 0 to 2, for a maximum of 110 points per column. [Project prompts](../../ablation/eval_cross_models.py)

| Score | Rubric |
|---:|---|
| 2 | Correct implementation |
| 1 | Correct approach with a material error, such as dropping a pivot, mishandling an edge case or omitting an import |
| 0 | Incorrect approach, unrelated code or an empty function |

The 13 JSONL files contain 2,475 scored rows across the two model sizes. Each row includes a reason, and the `script_passed` field records the separate execution result. Review was AI-assisted. The mix42 instruction report names a Hermes subagent as reviewer, and the 1B signature audit identifies two agent reviewers assigned different seeds. Files marked A and B cover seeds `0, 42, 123` and `999, 2024` respectively. [Instruction review](1B-MIX-NL-summary.md) · [Signature review](1B-SIG-5SEED-A-summary.md)

## 1B results

Pairs in the SFT rows read **final / best validation checkpoint**. The models below used the merged pretraining base and training seed 42.

| Checkpoint or SFT run | Signature /110 | Instruction /110 |
|---|---:|---:|
| Merged base | 61 | 83 |
| Verified instruction data only, 62.4M training tokens | 65 / 67 | 95 / 97 |
| mix42, instruction data followed by signature data, 91.8M training tokens | 85 / **91** | 98 / **97** |
| Verified instruction data only, extended to 91.8M training tokens | 70 / 68 | 94 / 103 |

At the same final training step (2,801), mix42 scored 85/110 on signatures and 98/110 on instructions. The extended instruction-only run scored 70/110 and 94/110. This comparison supports including signature data under the tested ordering. Separating order from proportion would require another control. The published SFT is the mix42 **best validation checkpoint**, scored 91/110 and 97/110. [Signature scores for mix42](1B-MIX-SIG.jsonl) · [Extended instruction-only signature scores](1B-GOLD147-SIG.jsonl)

| 1B base before SFT | Signature /110 | Instruction /110 |
|---|---:|---:|
| Merged | 61 | 83 |
| Final | 46 | 76 |
| Best validation checkpoint | 41 | 78 |

### Why the 1B base has two code-completion scores

Two October reviews scored the same code completions. The first covered three pretraining checkpoints on the project tasks and HumanEval. The later review compared the bases with SFT candidates. For each checkpoint, all 55 saved project prompts and completions match byte for byte across the two generation files at the corresponding task and seed. The recorded execution flags match as well. The benchmark uses the earlier checkpoint review, and the SFT study above uses the later judgments. [Checkpoint scores and raw samples](../benchmark/README.md) · [Later review, seeds 0, 42 and 123](1B-SIG-5SEED-A.jsonl) · [Later review, seeds 999 and 2024](1B-SIG-5SEED-B.jsonl)

| 1B pretraining checkpoint | Earlier project points /110 | Later project points /110 | Samples graded differently /55 |
|---|---:|---:|---:|
| Best validation | 41 | 41 | 4 |
| Final | 42 | 46 | 16 |
| Merged | 51 | 61 | 10 |

For the merged base, seven grades rose from 0 to 1 and three rose from 1 to 2. The three full-credit changes were in-place merge sorts at seeds 42, 999 and 2024. They sort the input correctly but return no list. The earlier reviewer counted the missing return against the function contract, and the later reviewers accepted the mutation. Among the partial-credit changes, `factorial` at seed 2024 returned `n * factorial(n - 1)` with its only base case commented out. Both reviewers recorded this defect, then gave it different scores. [Earlier scores and completions](../benchmark/README.md) · [Later reviewers’ explanations](1B-SIG-5SEED-B-summary.md)

For the released mix42 SFT, the retained October record contains item grades, reviewer explanations and execution flags. The generation file at its original location now contains a later instruction-only run. Each of the 55 December outputs from the original checkpoint was checked against its October note. The same grades apply under the October conventions. For example, the quicksort at seed 42 drops repeated pivot values, and four of the five primality tests use `math.sqrt` without importing `math`. A byte comparison between months remains unavailable. Within December, 53 of the 55 completions matched byte for byte between the original and edited checkpoints. The other two were `is_prime` at seeds 42 and 2024, where the edit supplied the missing import. [October mix42 item records](1B-MIX-SIG.jsonl) · [December paired outputs](../benchmark/README.md)

## 435M results

The six G9 variants cross three starting checkpoints with the final and best validation checkpoints of each SFT run. The historical run names identify the full-pool recipe. The September release was seed 46 and the six October variants were separate runs. [September selection](../../post-training/POST_TRAINING.md)

| Starting checkpoint and SFT run | Signature, final / best, each /110 | Instruction, final / best, each /110 |
|---|---:|---:|
| Merged base, G9 | 83 / 81 | 87 / 87 |
| Final base, G9 | 88 / 83 | 87 / 100 |
| Best validation base, G9 | 82 / 79 | 87 / 92 |
| Merged base, verified instruction data only (G1) | 69 / 67 | 91 / 93 |

| 435M base before SFT | Signature /110 | Instruction /110 |
|---|---:|---:|
| Merged | 57 | 65 |
| Final | 40 | 38 |
| Best validation checkpoint | 18 | 66 |

For 435M, all 165 project completions across the three bases also match their earlier archived generation file byte for byte. The SFT study carried forward the earlier baseline totals of 18, 40 and 57 for best validation, final and merged. The six fine-tuned variants span 9 points on the same column. [435M signature review and baseline subtotals](435M-SIG-5SEED-summary.md)

## Training order and checkpoint selection

A later comparison of the packed token files and loss masks recovered the actual training order. Both loaders ran with `shuffle=False`. The ratios below count all packed input tokens in each full pool. The selected checkpoints had consumed only part of their pools.

| Release | Verified instruction tokens | Signature tokens | Instruction / signature | Actual order | Chunks read at selection |
|---|---:|---:|---:|---|---|
| 435M G9, seed 46 | 144,100,650 | 29,398,025 | 4.902:1 | Signature first | 28,681 signature, then 60,919 instruction |
| 1B mix42, seed 42 | 62,475,800 | 29,398,025 | 2.125:1 | Instruction first | 60,952 instruction, then 6,248 signature |

The 435M run selected its weights at step 2,800. The 1B run recorded a validation loss of 0.6646 at step 2,000 and 0.6519 at step 2,100. The latter triggered the `best_val` save. The save routine wrote the improved weights before updating `state.step`, leaving step 2,000 in the checkpoint metadata. Its data offset was 68,812,800 training tokens, consistent with 2,100 steps of 32,768 tokens. Export verification matched all 143 tensors against this checkpoint after the BF16 conversion. The December edit used a copy of that export.

## Other evaluations

The project benchmark table reports execution and reviewed scores for the simple algorithm suite and HumanEval. This October audit studies signature prompts and English instructions on 11 project tasks. [Benchmark protocols and checkpoint scores](../benchmark/README.md)

The [December 4 experiment](1B-SFT-WEIGHT-EDIT-summary.md) fitted an edit to the mix42 output row for `import`. On six held-out primality signatures, the original SFT passed 0/48, the transferred base edit passed 1/48 and the SFT-fitted edit passed 26/48. The twelve other tasks in that experiment scored 37/96 on signatures and 81/96 on instructions before and after editing. Validation loss increased by 0.00132 on the fixed answer tokens.

The [December 20–21 study](../benchmark/1b-causal-edit.md) used copies of `voice` and `anchored` after the later 1B training runs. It measured how changing an opening token affected computation and filtering. Neither of those edited variants has a HumanEval result.
