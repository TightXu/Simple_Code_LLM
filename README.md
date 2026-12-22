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

**Prompt formatting matters.** On the original HumanEval prompts, mix42 emitted EOS first on all 164 tasks. Appending four spaces produced 22 passes with the same seed and tests. The table keeps the original prompt scores. [Indentation control](results/benchmark/README.md#how-much-did-four-spaces-change-humaneval)

Inspect or cross-check the [full table](results/benchmark/execution.csv) with the Python standard library. These commands read recorded results without loading a model or running sample code.

```sh
python src/eval/execution_table.py
python src/eval/execution_table.py --check
```

[Generation and scoring protocol](results/benchmark/README.md) · [Archived attempts](results/benchmark/samples.jsonl.gz) · [Run a checkpoint evaluation](results/benchmark/README.md#check-the-results-locally)

## Experiments

| Stage | Main change | Record |
| --- | --- | --- |
| 353M → 435M | Fixed data replay and optimizer state handling after restarts. Rebuilt the tokenizer and input stream. | [Failure analysis](CHALLENGES.md) · [18B filtering comparison](ablation/ABLATION_REPORT.md) |
| 435M → 1B | Reused the 32K tokenizer and packed corpus. Trained a wider network with FP8 linear layers and averaged 21 late checkpoints. | [Training log](results/1b-training-log.csv) · [Model design](DESIGN.md#12-scaling-to-11b) |
| Supervised fine-tuning | Compared data order, training seeds and validation checkpoints for signature completion and English instructions. | [435M SFT](post-training/README.md) · [1B audit](results/post-training-audit/README.md) |
| Specification following | Tested different requirements under the same signature, then varied training data, execution feedback and example formatting. | [Paired tasks](results/benchmark/1b-specification.md) · [38 follow-up runs](results/benchmark/1b-31b-followup.md) · [11 controlled variants](results/benchmark/1b-31b-rule-transfer.md) |
| Weight editing | Tested opening tokens and layer interventions before comparing static edits on copies of two SFT checkpoints. | [Layer and weight experiments](results/benchmark/1b-causal-edit.md) |

On held-out compute-then-filter tasks, editing one output row of `voice` improved greedy execution from 10/96 to 17/96. On 196 separately written requests the result stayed at 19/196. Neither edited checkpoint was evaluated on HumanEval.

## Training

The original runs used Windows, Python 3.12 and CUDA-enabled PyTorch. Start with [data preparation](data/README.md) and the [training commands](src/README.md#training-commands). The offline trainers read packed token files. The [post-training directory](post-training/) contains the 435M SFT scripts and saved generations.

![Training and validation loss over the 1B pretraining run, with the learning-rate cooldown shaded](results/loss_curve_1b.png)

The project author set the experiment goals, chose comparisons and reviewed results. AI assistants helped implement the training pipeline, run experiments and check outputs.

See the [data and licensing notes](data/README.md) and [OpenAI HumanEval license](ablation/LICENSE-HumanEval.txt). Some [archived samples](results/benchmark/README.md#where-the-numbers-came-from) omit generated text after the grading boundary for privacy.
