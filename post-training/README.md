# Post-training (supervised fine-tuning)

This directory records the September 2026 work on the 435M v2 base. About 30 supervised fine-tuning runs compared signature completion and instruction following. Later reviews measured both 435M and 1B checkpoints. [September experiments](POST_TRAINING.md) · [October review](../results/post-training-audit/README.md)

The 435M release was selected using strict execution on 12 additional tasks. The tuning-set leader passed 134/240 attempts and G9 seed 46 passed 155/240. [Per-task counts](results/tables/heldout_results.json)

The December 1B work is recorded separately. The [December 4 experiment](../results/post-training-audit/1B-SFT-WEIGHT-EDIT-summary.md) edited the `import` row in a copy of mix42. Later runs tested [paired requirements](../results/benchmark/1b-specification.md), [execution feedback](../results/benchmark/1b-31b-followup.md) and [wording](../results/benchmark/1b-31b-rule-transfer.md). The [December 20–21 interventions](../results/benchmark/1b-causal-edit.md) started from two of those later variants.

## Layout

| Path | What it is |
|---|---|
| `POST_TRAINING.md` | the experiment log: eight approaches, their scores, and the corrections |
| `scripts/` | data preparation, SFT training, evaluation, weight averaging, output indexing |
| `results/tables/` | per-model summaries (both metric columns, 20-seed runs, held-out set, lenient re-judge) |
| `results/generations/` | saved attempts, one JSON record per line with `prompt`, `completion`, `passed` |
| `results/RAW-INDEX.md` | model → file → line range → pass counts; regenerate with `scripts/build_raw_index.py` |

## The pipeline as it was run

1. Signature corpus (`scripts/build_sft_data.py`): `def f(...)` → body pairs drawn from the pretraining corpus, minus a leak blacklist of the evaluation tasks.
2. Instruction data (`scripts/build_instr_data.py`): public instruction datasets (OpenCodeInstruct shards, self-oss-instruct) converted to the same contract, optionally keeping only examples whose reference solution passes its own unit tests (the "gold standard" corpus).
3. Data assembly (`scripts/mix_bins.py`) preserved the source order in the two released models’ training files. The 435M G9 pool placed signatures before verified instructions (4.902 instruction tokens per signature token). The 1B mix42 pool used the reverse order (2.125:1). Both runs loaded chunks sequentially. [Source counts and selection points](../results/post-training-audit/README.md#training-order-and-checkpoint-selection)
4. Contract check (`scripts/verify_instr_contract.py`): uint16 token ids + uint8 loss mask, chunk 1025, loss only on the solution segment.
5. Training (`scripts/sft_train.py`): 1 epoch, LR 2e-5 cosine → 10%, warmup 50, 8 × 4 accumulation = 32k tokens/step, seed parameterized.
6. Evaluation: two prompt styles, repeated over seeds, every attempt kept:
   - `scripts/eval_sft.py`, signature prompts (`def f(...):` + indent)
   - `scripts/eval_nl.py`, natural-language requests (`### Task … ### Code`)
7. Judging correction (`scripts/rejudge_lenient.py`): re-derives the lenient column on CPU only (it allows in-place mutation conventions, which the strict metric marks wrong).
8. Held-out validation (`scripts/eval_heldout.py`) scored seven candidates on 12 new tasks after the candidate list had been fixed. Those results informed the 435M release choice.
9. Weight averaging: `scripts/soup_models.py` (builds interpolations, with an exact-average self-check before writing anything) and `scripts/soup_sweep.py`.

## Historical scripts

The [shell chains](scripts/) record run order. They assume the old training tree, packed data, masks, checkpoints and logs. For example, [chain_g9_soup_final.sh](scripts/chain_g9_soup_final.sh) changes to the parent directory before calling `sft_train.py`, which now lives in `scripts/`. [build_sft_data.py](scripts/build_sft_data.py) references `os.environ` without importing `os`. The evaluation scripts expect local paths. [rejudge_lenient.py](scripts/rejudge_lenient.py) reads and writes under its own `eval/` directory and executes generated code. These are historical references.

From the repository root, `python post-training/scripts/build_raw_index.py --check` verifies the saved indexes without executing completions. Use `--output-dir <scratch-directory>` to preview a rebuild. The [index](results/RAW-INDEX.md) identifies copies and overlapping samples.

## Check a recorded score

From the repository root, count the recorded strict passes for G9 seed 46 on the 11 tuning functions, each sampled 20 times. This reads the JSONL without executing any completions. It prints `130 220`.

```python
import json
from pathlib import Path

path = Path("post-training/results/generations/generations_noise20_g9s46_sig.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
print(sum(row["passed"] for row in rows), len(rows))
```

For other runs, see the [generation index](results/RAW-INDEX.md) and [lenient scores](results/tables/lenient_results.json). The historical rejudging script expects the original local directory layout and executes candidate code.

## Caveats worth knowing before trusting a number

- Each training seed had its own validation-selected checkpoint. Generation seeds sample that checkpoint repeatedly.
- In the reported comparisons, a checkpoint with better validation loss sometimes scored lower on the code tasks. The release choice used the held-out generations.
- **The strict metric under-counts.** A correct implementation that sorts a list in place and returns `None`, or appends a usage example after the function, is marked wrong, which is why both columns are reported.
- The five- and twenty-seed tuning protocols share seed 0. Compare within each protocol and avoid double-counting shared attempts.
- The 12 held-out tasks were used for the final choice among the seven candidates. Their individual pass counts support the comparison on that set.
- **Checkpoint paths in the shipped tables are historical.** They read `fine-tuning/ckpt_g9_s46/best_val`, the directory layout of the machine that trained them; this repo ships the directory as `post-training/` and no checkpoints, so those paths do not resolve here.
- Review fields historically labeled `human` include model judgments in the [later audit](../results/post-training-audit/README.md). Use execution flags for pass counts.
