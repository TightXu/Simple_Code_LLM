# Simple_Code_LLM

PyTorch code for training, fine-tuning and evaluating decoder-only Python models on a single 32 GB RTX 5090. The project covers a 353M prototype, a 435M rebuild and a 1.096B model pretrained from scratch on 30.98B tokens.

[Quick summary](TLDR.md) · [Experiment history](results/README.md) · [25 checkpoint results](results/benchmark/execution.csv) · [Architecture](DESIGN.md) · [MIT license](LICENSE)

## Weights and code

| Model | Pretraining | Supervised fine-tuning | Implementation |
| --- | --- | --- | --- |
| 353M | [Archived runs](archive/353M/README.md) | No SFT release | [Technical notes](archive/353M/TECHNICAL.md) |
| 435M v2 | [Base](https://huggingface.co/TightX/code-llm-435m-base) | [G9, seed 46](https://huggingface.co/TightX/code-llm-435m-sft) | [Trainer](src/train.py) |
| 1B | [Base](https://huggingface.co/TightX/code-llm-1b-base) | [mix42, step 2,100](https://huggingface.co/TightX/code-llm-1b-sft) · [preserve, step 146](https://huggingface.co/TightX/code-llm-1b-preserve) | [FP8 trainer](src/train_wsm.py) |

The Hugging Face releases use the project's `CodeLLM` architecture and BF16 weights. For the highest combined execution count in this study, use **preserve**. For the October SFT baseline, use **mix42**. Both descend from the same 1B base. The training corpus and intermediate optimizer checkpoints are stored separately.

## Generate a Python function

Use a Python 3.12 environment with PyTorch installed for your machine. From the repository root, download the [preserve checkpoint](https://huggingface.co/TightX/code-llm-1b-preserve) and run the completion script.

```sh
python -m pip install -r requirements.txt huggingface_hub
hf download TightX/code-llm-1b-preserve model.safetensors config.json tokenizer.json --local-dir ../weights/preserve
python src/eval/complete.py ../weights/preserve
```

The default prompt is a function signature followed by a newline and four spaces. The script prints the completion without executing it. This is the preserve output on CPU with seed 0.

```python
def reverse_string(s):
    return s[::-1]
```

To try a different function, pass a UTF-8 file containing the start of a Python function. For mix42, leave four spaces after the last newline. The [completion script](src/eval/complete.py) preserves trailing whitespace. Add `--device cuda` for GPU inference.

```sh
python src/eval/complete.py ../weights/preserve --file prefix.py --seed 42
```

## Evaluation

The project suite runs 11 functions with five seeds each. HumanEval uses one completion for each of 164 original prompts. The last column adds the two pass counts, so each project function contributes five attempts.

| Checkpoint | Project /55 | HumanEval /164 | Sum /219 |
| --- | ---: | ---: | ---: |
| 435M v2 · merged base | 4 | 0 | 4 |
| 435M v2 · G9 SFT | 35 | 0 | 35 |
| 1B · merged base | 9 | 3 | 12 |
| 1B · mix42 SFT | 31 | 0 | 31 |
| 1B · AQ, step 24 | 32 | 28 | 60 |
| 1B · CN, step 80 | 35 | 31 | 66 |
| 1B · preserve | 36 | 31 | 67 |

The table uses the original prompts. [Formatting controls](results/benchmark/README.md#how-much-did-four-spaces-change-humaneval) and [paired tests, including AQ’s two same-day panels](results/benchmark/README.md#which-360-pairs) have separate scores.

Inspect or cross-check the [full table](results/benchmark/execution.csv) with the Python standard library. These commands read recorded results without loading a model or running sample code.

```sh
python src/eval/execution_table.py
python src/eval/execution_table.py --check
```

[Generation and scoring protocol](results/benchmark/README.md) · [Attempts for the first 14 checkpoints](results/benchmark/samples.jsonl.gz) · [Run a checkpoint evaluation](results/benchmark/README.md#check-the-results-locally)

## Experiments

[Timeline and model ancestry](results/README.md) · [Model names and evidence](results/benchmark/README.md#checkpoint-names) · [What can be checked from the archive?](results/benchmark/README.md#where-the-numbers-came-from)

| Observation | What the comparison showed |
| --- | --- |
| Training resumed but made little progress | [353M reread data](archive/353M/README.md#the-continuation-run-8b--16b). [435M v1 updated the wrong parameters](CHALLENGES.md#1-the-failed-first-attempt-435m-v1). [v2 resumed at the wrong learning rate](CHALLENGES.md#31-cooldown-silently-disabled-the-active_lr-bug). |
| Lower loss after filtering | At 18B tokens, [the weak-filter run also changed sources and replayed 5.97B tokens](ablation/ABLATION_REPORT.md). |
| The tuning leader lost | [G9 seed 45 lost to 46 on 12 new functions](post-training/POST_TRAINING.md#4-the-trap-a-champion-that-did-not-generalise). [Self-distillation yielded few solutions and blends failed to beat the best parent](post-training/POST_TRAINING.md#3-what-was-tried). |
| Scaling from 435M to 1B | [FP8 linear layers](DESIGN.md#12-scaling-to-11b) and [21 late checkpoints](results/README.md#one-billion) produced a new base on the same corpus. |
| mix42 returned nothing on HumanEval | [Four trailing spaces](results/benchmark/README.md#how-much-did-four-spaces-change-humaneval) cut immediate EOS from 164 to 0 and raised passes from 0 to 22. |
| Same signature, different rules | [Paired tests](results/benchmark/1b-specification.md) exposed weak transfer. After [38 runs](results/benchmark/1b-31b-followup.md) and [11 variants](results/benchmark/1b-31b-rule-transfer.md#development-record), rewording still cut `triangle` from [215/240 to 42/240](results/benchmark/1b-31b-rule-transfer.md#confirmation-on-new-combinations). |
| A missing `import` and a discarded 6 | [One edit helped mix42 import math](results/post-training-audit/1B-SFT-WEIGHT-EDIT-summary.md). [Another helped voice add 14 before filtering](results/benchmark/1b-causal-edit.md#the-failure), raising passes from 10 to 17 of 96 while natural requests stayed at 19/196. |

## Training

The original runs used Windows, Python 3.12 and CUDA-enabled PyTorch. Start with [data preparation](data/README.md) and the [training commands](src/README.md#training-commands). The offline trainers read packed token files. The [post-training directory](post-training/) contains the 435M SFT scripts and saved generations.

![Training and validation loss over the 1B pretraining run, with the learning-rate cooldown shaded](results/loss_curve_1b.png)

See the [data and licensing notes](data/README.md) and [OpenAI HumanEval license](ablation/LICENSE-HumanEval.txt). Some [archived samples](results/benchmark/README.md#where-the-numbers-came-from) omit generated text after the grading boundary for privacy.
