# Execution results and evaluation protocol

[All 25 checkpoints (CSV)](execution.csv) · [Experiment history](../README.md) · [Run the evaluation](#check-the-results-locally) · [Root README](../../README.md)

| Suite | What counts as a pass | Denominator |
| --- | --- | ---: |
| Project | A generated function passes its test cases. Five inputs contain a bare signature and six include a one-line docstring. | 11 functions × 5 seeds = 55 |
| HumanEval | One sampled completion passes the original tests for the unmodified prompt. | 164 tasks × 1 seed = 164 |
| Combined | Sum of the two execution counts. Each project function contributes five attempts. | 219 attempts |
| Paired requirements | Both implementations for the same signature pass their respective tests. | Reported per panel |

[Checkpoint names](#checkpoint-names) · [Which 360 pairs?](#which-360-pairs) · [Four spaces](#how-much-did-four-spaces-change-humaneval) · [Evidence by row](#where-the-numbers-came-from)

## Checkpoint names

| Label in [execution.csv](execution.csv) | Weights actually evaluated |
| --- | --- |
| `435m-sft` | [G9, training seed 46](../../post-training/POST_TRAINING.md#5-what-ships-and-why), validation save at step 2,800. All 11 project functions also appeared in September tuning. The 12 release-selection functions were different. |
| `1b-merged`, `1b-sft` | Base averaged over 21 checkpoints, then [October mix42](../post-training-audit/README.md#training-order-and-checkpoint-selection), actual save at step 2,100. |
| `1b-sft-edit` | [December 4 import edit](../post-training-audit/1B-SFT-WEIGHT-EDIT-summary.md) fitted on mix42, output row 516. |
| `A_1050` through `CD_64` | Run name and update within the run. See [starting weights](../README.md#where-the-weights-came-from). |
| `preserve`, `voice` | Two [CN students](1b-31b-rule-transfer.md#development-record), both unedited. The [later voice and anchored edits](1b-causal-edit.md) have no HumanEval scores. |

In `1b-31b` filenames, 1B is the rounded parameter count (1,095,845,888) and 31B is the rounded pretraining token count (30,977,679,360). All December branches share that pretraining run.

## Records by study

| Date in 2026 | Experiment | Evidence |
| --- | --- | --- |
| Dec 5–6 | Cross-model evaluation, review points and prompt indentation | [14 checkpoints](#initial-comparison) · [3,066 attempts](samples.jsonl.gz) · [Indentation results](humaneval-indent4.jsonl.gz) |
| Dec 8–14 | Same-signature SFT, development selection and new families | [Paired experiments](1b-specification.md) · [Fresh panel](1b-specification.md#eight-checkpoints-on-a-fresh-set-of-20-original-families) |
| Dec 15–16 | 38 further runs at fixed pretraining budget | [11 measured checkpoints, including earlier controls](#december-16-comparison) · [Methods](1b-31b-followup.md) |
| Dec 17 | Example markers, new rule combinations and rephrasing | [Execution results](#december-17) · [11 variants](1b-31b-rule-transfer.md) |
| Dec 20–21 | Activation swaps and static edits on copies of two SFT models | [Report](1b-causal-edit.md) · [Measurements](1b-causal-edit.json) |

## Which 360 pairs?

Each row below uses its own 20 families. Compare models **within a row**. Three settings × two indentation boundaries × three seeds give 18 paired trials per family. Both programs must pass in the same trial. Each score below lists individual passes out of 720, then paired passes out of 360. Dates and times are local in 2026.

Follow the arrows one JSON key at a time. Replace *model* with the recorded checkpoint name, such as `AQ_24`. A dot inside a key belongs to its name. For example, `native.single` is one key.

| Panel and purpose | Individual / paired counts | Lookup in the recorded data |
| --- | --- | --- |
| Dec 11 · I against earlier SFT | A 60 / 11, B 62 / 12, I 47 / 18 | [Original assessment](1b-original-generalization.json) → `models` → model → `originals` → `blind` |
| Dec 11 · Q continuation | I 54 / 3, Q 81 / 2 | [Language study](1b-sft-language-followup.json) → `fresh_family_assessment` → `models` |
| Dec 14, 14:47 · [eight checkpoints](1b-specification.md#eight-checkpoints-on-a-fresh-set-of-20-original-families) | Q 78 / 17, AH 89 / 14, AQ 73 / 3 | [Language study](1b-sft-language-followup.json) → `prospective_self_contained_twenty` → `models` → model → `counts` |
| Dec 14, 21:50 · [OpenCoder comparison](1b-specification.md#opencoder-follow-up-on-another-20-original-families) | AQ 30 / 1, BL 32 / 3 | [Language study](1b-sft-language-followup.json) → `opencoder_postlock_fresh_originals` → `counts` |
| Dec 15 · AQ before the 38 runs | AQ 56 / 2 | [First 28](1b-31b-first28.json) → `previous_assessment` → `models` |
| Dec 16 · [main assessment](1b-31b-sealed.csv) after selection | AQ 43 / 4, CN 36 / 4, CD 22 / 0 | [Recount](1b-31b-verified.json) → `assessment` → `analysis` → `models` |
| Dec 16 · separate check of CT’s individual lead | AQ 35 / 1, CN 32 / 0, CT 26 / 2 | [CT comparison](1b-31b-individual-confirmation.json) → `metrics` |
| Dec 17 · [independently written blind test](1b-31b-rule-transfer.md#a-separate-blind-test-on-independently-written-families) | CN 9 / 0, triangle 26 / 1, preserve 24 / 0 | [Rule transfer](1b-31b-rule-transfer.json) → `after_training` → `confirmation` → `totals` → model → `native.single` and `native.both` |

Both Dec 14 records identify the same `AQ_24` weights. The family set changed. Later [curriculum checks](1b-sft-curriculum-comparisons.json) reused the opened Q panel, including AQ’s 85 / 2. Look for `previously_opened_twenty` or `previously_opened_originals`. These are diagnostics. The [A/B test](1b-specification.md) used 16 families (288 pairs), and later development used 22 (396 pairs).

**Which 240?** [triangle’s development count](1b-31b-rule-transfer.md#development-record) fell from 205/240 with familiar wording to 31/240 with reserved wording. On a [different confirmation set](1b-31b-rule-transfer.md#confirmation-on-new-combinations) of 60 families × four combinations, the same 240 tasks yielded 215 passes with familiar wording and 42 after rewriting. In [the JSON](1b-31b-rule-transfer.json), compare `unseen.long.single` and `unseen.other.single` under `after_training` → `confirmation` → `totals` → `triangle`. The separately written natural requests (24/196) and the blind test above are different again.

## Initial comparison

The December 5–6 archive includes a separate 0–2 review of each completion, for a maximum of 438 points. An answer with partial review credit can fail execution. [Original table](scores.csv) · [Per-attempt evidence](samples.jsonl.gz)

| Checkpoint | Project review /110 | HumanEval review /328 | Review total /438 | Project tests /55 | HumanEval tests /164 (pass@1) | Tests total /219 |
|---|---:|---:|---:|---:|---:|---:|
| 353M · step 140,000 (~8B) | 14 | 22 | 36 | 1 | 1 (0.6%) | 2 |
| 353M · step 280,591 (16.09B) | 6 | 11 | 17 | 1 | 0 (0.0%) | 1 |
| 435M v1 · final (12.862B) | 0 | 1 | 1 | 0 | 0 (0.0%) | 0 |
| 435M v2 · filtered (~18B) | 17 | 9 | 26 | 8 | 1 (0.6%) | 9 |
| 435M control · weak filtering (~18B) | 7 | 7 | 14 | 0 | 0 (0.0%) | 0 |
| 435M v2 · best validation | 18 | 2 | 20 | 6 | 0 (0.0%) | 6 |
| 435M v2 · final | 40 | 12 | 52 | 5 | 2 (1.2%) | 7 |
| 435M v2 · merged base | 57 | 19 | 76 | 4 | 0 (0.0%) | 4 |
| 435M SFT · G9, seed 46 | 89 | 1 | 90 | 35 | 0 (0.0%) | 35 |
| 1B · best validation | 41 | 17 | 58 | 1 | 1 (0.6%) | 2 |
| 1B · final | 42 | 25 | 67 | 3 | 3 (1.8%) | 6 |
| 1B · merged base | 51 | 23 | 74 | 9 | 3 (1.8%) | 12 |
| 1B SFT · mix42, best validation | 91 | 0 | 91 | 31 | 0 (0.0%) | 31 |
| 1B SFT · edited copy | 93 | 0 | 93 | 33 | 0 (0.0%) | 33 |

**How to read a row.** Each project task has five independently seeded attempts. HumanEval has one seeded attempt per task, so its pass@1 is the number of passing tasks divided by 164. A test pass means all assertions for that attempt passed. The two review columns use 0 for an incorrect or empty answer, 1 for a substantive partial algorithm and 2 for a correct implementation. Reviewers read the full continuation and record a reason. A correct algorithm followed by unrelated code can earn review credit and fail execution. Conversely, a shortcut can pass the few project examples and receive partial credit. The requested totals add counts directly. HumanEval contributes 328 of the 438 review points and 164 of the 219 execution attempts.

## What changed across the runs

- **353M and the first 435M.** The reread of the 353M outputs gave the ~8B model 14/110 on project tasks and the 16.09B checkpoint 6/110. August's 6/100 and 4/100 covered ten tasks and missed real code, including a correct string reversal and list sum from the earlier checkpoint. The failed 435M v1 run earned one partial HumanEval point for sorting a list in one of the required orders. It passed none of the 219 execution attempts. [August scores and December corrections](../../ablation/README.md#cross-model-comparison-the-headline)
- **Which base score to use.** The merged 1B base gets 51/110 on project tasks in its archived two-suite review. A second October assessment gave the exact same 55 code completions 61/110. Ten scores rose by one, including three in-place merge sorts that returned no list. This table keeps the 51 paired with the 23/328 HumanEval points from the same review. The execution result was 9/55 in both cases. [The ten changed judgments](../post-training-audit/README.md#why-the-1b-base-has-two-code-completion-scores)
- **What the 1B edit changed.** On the original two-suite protocol the SFT passed 31/55 project attempts. The edit raised that to 33/55. Only two of all 219 continuations changed. Both were `is_prime` with its one-line docstring (seeds 42 and 2024), and both now import the `math` module used by the primality loop. December's earlier 0/48 to 26/48 result used six held-out primality signatures without that docstring. [Weight edit and held-out signatures](../post-training-audit/1B-SFT-WEIGHT-EDIT-summary.md)

**Coverage.** The comparison includes the two preserved 353M evaluation snapshots, the failed 435M v1 final checkpoint, both 18B data runs, and the merged, final and best-validation bases at both later sizes. The selected 435M G9 and 1B mix42 SFTs and the December edited copy represent the post-training decisions. The early 200M trial has no paired set of generations here. The intermediate SFT recipes have their own larger selection studies. This keeps their extra tasks, seed sweeps and instruction-prompt results available on their original scales. [September held-out trials](../../post-training/POST_TRAINING.md) · [October signature and instruction review](../post-training-audit/README.md)

## Generation and test protocol

- **Project tasks.** The five signature-only prompts are Fibonacci, quicksort, binary search, two sum and merge sort. The other six supply a one-line docstring for palindrome, primality, reverse string, vowel count, list sum and factorial. Every prompt ends in four spaces at the start of the function body. Each uses seeds 0, 42, 123, 999 and 2024. [Task definitions and assertions](../../ablation/eval_cross_models.py)
- **HumanEval.** All 164 prompts are the original text, including their final newline. Each uses seed 0, with no chat wrapper or added indentation. All fields of the bundled JSONL were checked against the official dataset. Its uncompressed repository copy has SHA-256 `1d49078ba3e2b196b9344535bef34a43021f038fad9561d6ee7c53450609a6a2`. [Bundled problems and tests](../../ablation/HumanEval.jsonl) · [OpenAI source at the checked revision](https://github.com/openai/human-eval/blob/463c980b59e818ace59f6f9803cd92c749ceae61/data/HumanEval.jsonl.gz)
- **Decoding.** The checkpoint supplies its architecture and tokenizer. The runs use a BF16 full-prefix forward pass, temperature 0.2, top-k 50, min-p 0.05, repetition penalty 1.2, and at most 256 new tokens. Sampling resets the seed for each prompt. EOS, PAD and five identical tokens in succession end generation. The evaluator stores the decoded continuation before any execution-time trimming. The new runs used an RTX 5090, PyTorch 2.12.0.dev20260408+cu128 and tokenizers 0.23.1. [Generator and options](../../src/eval/benchmark.py) · [Historical sampler](../../ablation/eval_cross_models.py)
- **Execution.** The project evaluator cuts the continuation at the first historical top-level stop marker (a new def, class, comment beginning with a space after the hash, decorator, main guard or print). It appends the remaining text to the exact input prompt and runs the task assertions or HumanEval's original `check(candidate)`. Each program runs in an isolated Linux process with the Python standard library, up to three CPU seconds and a five-second wall-time limit. All 11 project reference answers and all 164 HumanEval canonical answers passed the harness. [Execution runner and reference answers](../../src/eval/score_benchmark.py)

## Where the numbers came from

| Rows in [execution.csv](execution.csv) | What can be checked here |
| --- | --- |
| First 14 | [3,066 attempts](samples.jsonl.gz) with prompt, graded text, execution flag and separate review. Recount by model and compare with [scores.csv](scores.csv). The [820 indentation controls](humaneval-indent4.jsonl.gz) are separate. |
| Nine additional checkpoints | [11 recorded rows](1b-31b-checkpoints.csv) include two earlier controls, Base and mix42. [Changes by task](1b-31b-public-changes.json) and [verification results](1b-31b-verified.json) supplement the counts. |
| preserve and voice | In [Rule transfer](1b-31b-rule-transfer.json), start both lookups at `after_training`. Project uses `development` → `totals` → model → `native.signature` (one key). Original HumanEval uses `confirmation` → `external` → `rates` → model → `0`. Read `passed` and `n` from each record. |

[`execution_table.py --check`](../../src/eval/execution_table.py) recounts recorded flags for the first 14, checks the two overlaps and compares the consolidated recorded counts. It neither generates nor executes code. A row identifies an evaluated model. It does not guarantee downloadable weights or per-attempt text.

The later [paired studies](1b-specification.md), [rule transfers](1b-31b-rule-transfer.md) and [interventions](1b-causal-edit.json) publish measurements and selected examples. Full private task banks, per-attempt generations, experiment drivers and fitted patches remain outside this tree. Replaying a private case or reproducing a training run needs the local archive.

### Origins of the first 14 rows

| Rows | Generations | Review points |
|---|---|---|
| Two 353M checkpoints | Complete August archive, 219 attempts per checkpoint. The 8B row uses step 140,000. | December reread of all 438 attempts. The August score is retained wherever one existed. |
| 435M and 1B best-validation, final and merged bases | Six complete archived cross-model sets, each with its matching October review. | Original per-sample scores and reasons from the cross-model review. |
| 435M v1 final and both 18B checkpoints | Fresh generation from the archived native training checkpoints. | December per-sample review. |
| 435M SFT, 1B SFT and edited 1B SFT | Fresh generation from the BF16 exports. | December review, with the October mix42 judgments checked where applicable. Identical outputs from the original and edited 1B share a judgment. |

The per-attempt file uses `model, type, name, seed` as its key. It includes `prompt`, `completion`, `execution`, `review_score`, `review_reason` and `review_uncertain`. Historical execution flags and earlier review points are included where available. All 1,752 archived execution decisions reproduced. Historical `human` labels refer to rubric review. Scores include model judgments from different review rounds. The execution columns use the same assertions for every checkpoint. [Checkpoint labels, input paths and SHA-256 digests](provenance.json)

**Public sample handling.** Some generations continued into unrelated file headers, contact details, paths, URLs or credential-like strings after the scorer's stop marker. On those rows the public copy keeps only the exact prefix used for grading and sets `completion_scope` to `graded_prefix_only`. This applies to 219 of 3,066 main records and 1 of 820 indentation controls. The prompts, scored prefixes and historical judgments are unchanged. Re-executing the public files reproduced every recorded verdict. Historical review notes refer to the original generations.

The bundled HumanEval questions, tests and reference solutions come from [OpenAI HumanEval](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf). Its [MIT notice](../../ablation/LICENSE-HumanEval.txt) also applies to HumanEval prompts reproduced in the sample files.

The September 18B study used five project algorithms and 163 HumanEval tasks with ten seeds. On the common 11-task and 164-task suites, the filtered run passed eight project attempts and HumanEval/7 (substring filtering). The weakly filtered run passed none. The filtered checkpoint's metadata records step 375,000 and 18,004,492,288 tokens. The weakly filtered checkpoint records step 380,000 and 18,001,768,448 tokens, including 5,969,920,000 prior tokens. Their source mixes also differ. [September 18B study](../../ablation/ABLATION_REPORT.md)

## How much did four spaces change HumanEval?

Every project prompt ends in an indented function body. Every original HumanEval prompt ends just after a newline. Across the original 164 prompts, the 435M SFT sampled EOS immediately 162 times. The 1B SFT and its edited copy did so 164 times each. We recorded the first sampled ID for every task in both formats on all five release-format checkpoints. An independent comparison against the historical sampler also matched token by token for five 435M SFT and three 1B SFT examples.

For the paired control, the only input change was to append four ASCII spaces. The same checkpoint then generated a fresh continuation with the same seed and decoding settings, and the original HumanEval tests received that exact indented prompt plus its output. The table below measures sensitivity to the prompt format. [Paired first-token readings, indented completions and test outcomes](humaneval-indent4.jsonl.gz)

| Checkpoint | First token EOS, original /164 | First token EOS, four spaces /164 | Passed, original /164 | Passed, four spaces /164 |
|---|---:|---:|---:|---:|
| 435M v2 · merged base | 0 | 0 | 0 | 6 |
| 435M SFT · G9, seed 46 | 162 | 0 | 0 | 20 |
| 1B · merged base | 0 | 0 | 3 | 2 |
| 1B SFT · mix42, best validation | 164 | 0 | 0 | 22 |
| 1B SFT · edited copy | 164 | 0 | 0 | 22 |

The original and edited 1B SFT passed the same 22 indented HumanEval tasks. One continuation changed, on HumanEval/153. The original failed an assertion and the edited version produced a syntax error. The two additional project passes came specifically from the two primality samples described above.

### Check the results locally

To inspect the numbers without running generated code, use Python 3.12 from the repository root. The [table builder](../../src/eval/execution_table.py) recounts pass flags in the initial archive, checks the two overlapping baselines, then reads the later recorded counts. It requires only the standard library.

```sh
python src/eval/execution_table.py
python src/eval/execution_table.py --check
```

To generate fresh samples, set `MODEL_DIR` to a release folder containing `model.safetensors`, `config.json` and `tokenizer.json`. For a trusted native `checkpoint.pt`, supply its directory and the matching `--tokenizer PATH`. Use a fresh output filename. Generation defaults to CUDA and both suites. It only writes JSONL.

```sh
python src/eval/benchmark.py --checkpoint MODEL_DIR --model my-checkpoint --output eval_output/generations.jsonl
```

Scoring runs generated Python. Use a dedicated, isolated environment. The runner needs Linux with Python 3, util-linux, mount and libseccomp, with the required namespaces enabled. On Windows it uses WSL and defaults to `Ubuntu-24.04`. Run the 175 reference solutions first.

```sh
python src/eval/score_benchmark.py --self-check
python src/eval/score_benchmark.py --input eval_output/generations.jsonl --output eval_output/execution.jsonl
```

To rescore the public archive, use `--input results/benchmark/samples.jsonl.gz` and a new output filename.

To reproduce the prompt-format control, add `--suite humaneval --indent-humaneval` to the generation command and use a different output path. Add `--record-first-token` on either input format to see the sampled ID before the EOS/PAD stop. The scorer recognizes the recorded `indent4` variant, verifies the prompt and runs the same official tests.

## December 8–14 · Paired requirements

A and B started from the unedited 1B merged base and each selected step 1,050. They scored 61/219 and 62/219. On the 16-family paired test both passed 5/288 trials, falling to 1/288 after additional edge cases. The new tests were written after inspecting failures. Both counts refer to the same saved programs.

The next selection used 22 development families. Q, AH and AQ passed 102, 102 and 113 of 396 pairs. On the same fresh 20-family panel on December 14, the counts were 17, 14 and 3 out of 360. [Full experiment log](1b-specification.md) · [Independent evaluation](1b-specification.md#eight-checkpoints-on-a-fresh-set-of-20-original-families)

<a id="december-16-comparison"></a>

## December 15–16 · The fixed 1B and 31B-token follow-up

The next independent assessment for the previously chosen AQ checkpoint gave 56/720 individual passes, 2/360 paired passes and coverage of two families. The 38 experiments include the [first 28](1b-31b-first28.csv). Their best paired development count was 111/396, behind AQ at 113. CT reached 300/792 individual passes and covered ten development families. The selection rule put paired passes first, then family coverage. CN won the new research branch and CD the local noncommercial branch.

| Checkpoint | Project /55 | HumanEval /164 | Sum /219 | Full instructions /55 | HumanEval with four spaces /164 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Merged Base | 9 | 3 | 12 | 32 | 2 |
| mix42 | 31 | 0 | 31 | 42 | 22 |
| A, step 1,050 | 35 | 26 | 61 | 40 | 23 |
| B, step 1,050 | 35 | 27 | 62 | 42 | 26 |
| I, step 576 | 26 | 25 | 51 | 42 | 20 |
| Q, step 384 | 36 | 27 | 63 | 41 | 25 |
| AH, step 32 | 30 | 26 | 56 | 41 | 27 |
| AO, step 72 | 33 | 28 | 61 | 42 | 32 |
| AQ, step 24 | 32 | 28 | 60 | 39 | 32 |
| CN, step 80 | 35 | 31 | 66 | 41 | 34 |
| CD, step 64 | 35 | 28 | 63 | 37 | 26 |

The sum uses the original project input and the original HumanEval prompt. Each project function gets five seeded attempts and each HumanEval task gets one. Only CN and CD received new public scores after the decision. On a separate assessment of 20 previously unused families, CN and AQ each solved 4/360 pairs and CD solved none. The first two models gained and lost two pairs relative to each other.

[Chronological report](1b-31b-followup.md) · [All 38 development runs](1b-31b-development.csv) · [Family assessment](1b-31b-sealed.csv) · [Public gains and losses](1b-31b-public-changes.json) · [Audited measurements](1b-31b-verified.json)

On a second, disjoint set of 20 families, CT passed 26/720 individual requests versus AQ’s 35 and CS’s 28. CN passed 32. This separate check of the individual development result did not affect model selection. [Second panel](1b-31b-individual-confirmation.json) · [Additional inference and source-transfer checks](1b-31b-diagnostics.json)

## December 17

All 11 new students started from CN. We held the pretraining run fixed and varied the combinations of rules, example formatting, language, program implementations and retention of older skills. Only the new development leaders in general and unassisted composition were given the original official HumanEval test.

| Checkpoint | Project tests /55 | HumanEval /164 | Total /219 | Instruction prompt /55 | Four extra spaces /164 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CN, prior result | 35 | 31 | 66 | 41 | 34 |
| preserve, general | 36 | 31 | 67 | 42 | 31 |
| voice, unassisted composition | 34 | 29 | 63 | 41 | 32 |

Compared with CN, `preserve` gained four HumanEval problems and lost four. It matched the incumbent on separately written, previously unseen requirements at 23/196, with both instructions satisfied on 4/98 pairs compared with CN's 6/98. Same-question changes to markers and examples are diagnostic and do not enter this table. [Question and training controls](1b-31b-rule-transfer.md)

On a new 20-family blind test, the two- and three-combination students both passed 26/720 individual attempts. They passed 3/360 and 1/360 paired attempts respectively, all in one family. CN passed 9/720 and no pairs. A review identified two problematic and two potentially ambiguous descriptions. Repeating those cases with clarified wording did not change any pass counts. [Independent blind test and sensitivity checks](1b-31b-rule-transfer.md#a-separate-blind-test-on-independently-written-families) · [Aggregate scores and provenance](1b-31b-rule-transfer.json)

## December 20–21 · Activation and weight changes

The earlier wording probe gave `voice` 38/64 passes with one description and 4/64 with another. On the latter, swapping the block 18 feed-forward output at the opening raised the count to 41. Keeping that intervention but restoring the original first code token returned it to four.

We selected the static edits before running the new confirmation tests. On 96 held-out combinations, the `voice` output-row edit raised greedy passes from 10 to 17. The `anchored` attention edit raised them from 0 to 21. Under sampling, its project score across two prompt formats fell from 77/110 to 66/110. [Paired tests and controls](1b-causal-edit.md) · [Aggregate data](1b-causal-edit.json)
