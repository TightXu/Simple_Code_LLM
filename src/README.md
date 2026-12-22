# Training and evaluation

[Model releases](../README.md#weights-and-code) · [Architecture](../DESIGN.md) · [Data preparation](../data/README.md) · [Experiment history](../results/README.md)

Run commands from the repository root. The training runs used Python 3.12, CUDA-enabled PyTorch and one RTX 5090 with 32 GB of VRAM. The completion and result-inspection tools can run on CPU.

## Inspect an existing model

Install an appropriate PyTorch build, then the dependencies in [requirements.txt](../requirements.txt). Download one complete release into its own directory. Keep `config.json`, `model.safetensors` and `tokenizer.json` together.

```sh
python -m pip install -r requirements.txt
python src/eval/complete.py ../weights/1b-sft
python src/eval/complete.py ../weights/1b-sft --file prefix.py --device cuda --max-new 128
```

The prefix file contains Python source up to the cursor. To test a function signature, end with a newline and four spaces. To supply a requirement, put it in a docstring and leave the same four spaces after the final newline. The released models predict continuations. No chat template is added. The command writes the prefix and continuation to standard output.

| Tool | Input | Output |
| --- | --- | --- |
| [complete.py](eval/complete.py) | One release directory and an optional prefix | One completion, printed without execution |
| [execution_table.py](eval/execution_table.py) | Recorded CSV, JSON and compressed samples in this repo | Cross-check and display the 25 execution totals |
| [benchmark.py](eval/benchmark.py) | Release folder or trusted native checkpoint and matching tokenizer | Candidate programs as JSONL |
| [score_benchmark.py](eval/score_benchmark.py) | Generated or archived JSONL | Results from executing each candidate in a Linux worker |

[Benchmark commands and operating system requirements](../results/benchmark/README.md#check-the-results-locally)

## Training commands

The following are full pretraining jobs. For inspection only, use `--help`. Both trainers require CUDA for training. Prepare `data/all/train.bin` and `data/all/val.bin` with the [32K tokenizer](../tokenizer/tokenizer_435m.json). The packed corpus and optimizer checkpoints are not in Git.

**435M v2** uses 22 blocks and a final learning-rate cooldown of 30,000 updates.

```sh
python src/train.py --mode offline --bin-data data/all/train.bin --val-bin data/all/val.bin --ckpt-dir checkpoints_435m --batch-size 12 --grad-accum 4 --max-tokens 31013881856 --lr-schedule wsm --final-lr-steps 30000 --final-lr 1e-4 --compile-mode default
```

**1B** uses 20 blocks, a width of 2,048 and a feed-forward width of 5,120. Both commands use 48 sequences of 1,024 tokens per optimizer step. The FP8 path uses `torch._scaled_mm` for linear operations. Model weights and optimizer state remain FP32 during training. FP8 requires compatible hardware and a compatible PyTorch build. Use `--no-fp8` for a fresh run with BF16 autocast.

```sh
python src/train_wsm.py --mode offline --bin-data data/all/train.bin --val-bin data/all/val.bin --ckpt-dir checkpoints_wsm_1b --fp8 --batch-size 6 --grad-accum 8 --lr-decay-start-frac 0.10 --lr-decay-hold-frac 0.05 --compile-mode default
```

The configured token budget is a stopping limit. The [1B release record](../DESIGN.md#12-scaling-to-11b) gives the actual merge endpoint. Keep runs in separate checkpoint directories. A full 1B checkpoint with optimizer state takes about 12.25 GiB. At the default intervals the trainer retains milestones every 5,000 steps and temporary saves every 500 steps near the end. Budget storage for the whole run.

## Checkpoint averaging

For the 1B release, the intended input set was 21 checkpoints at 500-step intervals from step 620,000 to 630,000 inclusive. Use a directory containing that exact set with no later steps. Check the list printed by the script. It averages fewer files if fewer are present.

```sh
python src/merge_checkpoints.py --ckpt-dir checkpoints_wsm_1b --window-steps 10000 --n 21 --out checkpoints_wsm_1b/merged
```

This command writes a native `checkpoint.pt`. Only model weights are averaged. The remaining fields come from the last input checkpoint. Use a fresh output directory. The [435M study](../DESIGN.md) also used [weighted merging](merge_checkpoints_weighted.py).

## Fine-tuning

The [post-training directory](../post-training/README.md) contains the 435M data builders, answer masks, SFT trainer and generation archive. The [1B experiments](../results/README.md) include results and protocols for later data mixtures, execution feedback and targeted weight edits. Those experiments require additional training data and checkpoints outside this repository.
