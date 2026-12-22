# Lessons from training the 435M

> What broke, why, and what the design does about it — **symptom → root cause → fix → lesson**, one short entry each.
>
> Naming: **435M v1** is this project's first attempt at this model (summarized in §1), **v2** is the clean rebuild documented in [`DESIGN.md`](DESIGN.md), and the earlier generation is always **353M** ([`archive/353M/`](archive/353M/)). New here? Start with the [`README`](README.md).

---

## 1. The failed first attempt (435M v1)

The first 435M run used 22 layers and a feed-forward width of 4,096. Its final checkpoint recorded 12,862,001,152 cumulative tokens at step 285,467. The first 8,635,478,016 tokens came from StarCoderData and the remaining 4,226,523,136 from CodeParrot. In the final record, `round_start_tokens + token_offset = total_tokens`. Validation loss stayed close to 1.974 during the first stage and 2.317 during the second. In the recorded samples, Fibonacci returned `n` and quicksort produced unrelated code.

1. **Optimizer ownership after resume.** `load_checkpoint()` constructed a new `CodeLLM` while the existing optimizer still referenced the original parameters. In a minimal reproduction an optimizer step left the restored weights unchanged. Creating the optimizer after restoring the model fixed the update. The 353M restoration code loaded weights into its existing model object.
2. **Tokenizer and corpus.** The first 435M run reused the earlier 32K BPE with many tokens for other languages. About 20% of the StarCoderData samples carried a `<gh_stars>` prefix. For v2 I removed the metadata and trained the tokenizer on a shuffled sample of the three filtered Python sources. Mean characters per token rose from 3.54 to 3.64.
3. **Cumulative-token arithmetic across rounds.** `total_tokens` accumulated across rounds while every consumer assumed a per-round value: the stop condition `total_tokens >= max_tokens` fired after one step when a smaller dataset was switched in, resume offsets read out of bounds, and ETAs went negative. Fix: track `round_start_tokens` and compute per-round values as deltas.

v1 also trained star_coder first, with its metadata still attached, and kept the sequential multi-dataset rounds (`--auto-resume`) that made the 353M's repeat-training bug possible in the first place.

---

## 2. Rebuilding clean (every v1 failure, and the response to it)

| v1 failure | v2 design response |
|---|---|
| mismatched tokenizer | retrained on uniform sample of the filtered corpus |
| 20% metadata-prefixed samples | `strip_metadata.py`, residual = 0 (3.35M train rows verified) |
| star_coder trained first | codeparrot first (matches tokenizer), then the_stack, then star_coder |
| resume re-read → repeated data | one merged 62GB train.bin, single continuous run, no resume-by-dataset |
| LR bump without momentum reset → 1.16→1.58 spike | WSM: constant LR + one final cooldown, no mid-flight changes |
| per-dataset LR schedules | global schedule over the merged stream |

---

## 3. v2 training: bugs in a run that worked

### 3.1 Cooldown silently disabled (the `active_lr` bug)

The final 30K-step cooldown (LR → 1e-4) started at step ~601K, yet by step 612,711 the LR was back at 2.5e-4: the run spent ~24K extra steps (~1.1B tokens) at full LR. Cause: the scheduler scaled by `final_lr / active_lr`, where `active_lr = optimizer.param_groups[0]["lr"]` reads the *current* LR — on a fresh run that is the peak LR, but on a resume during cooldown it is already 1e-4, so the ratio was 1.0 and the LR was multiplied back *up*. Fix: read `.get("initial_lr", ...)`, found by diffing the actual LR trajectory against the plan. **Lesson:** LR schedules fail silently; plot the curve and diff it against the plan, and never trust a "cooldown triggered" log line.

### 3.2 `reduce-overhead` is slower than `default` on sm_120

43K tok/s against 52K, plus `accessing tensor output of CUDAGraphs that has been overwritten` errors. CUDA graphs pay off for many-small-kernel workloads and a 435M model has large kernels; PyTorch 2.10+ `cudagraph_trees.py` regressions made it worse (GitHub #171672, #174575). **Lesson:** on Blackwell (sm_120) use `--compile-mode default` — measure, don't assume the "faster" mode is faster.

### 3.3 The released eval script did not run

`src/eval/eval.py` crashed on `TypeError: 'tokenizers.Encoding' object is not iterable` (`tokenizer.encode` returns an Encoding object, not a list → `.ids`), then on `RuntimeError: mat1 and mat2 have different dtype`. In `load_checkpoint(model_path, device)` the checkpoint tensors were loaded with `map_location=device` but `model.to(device)` was never called, so the model object stayed on the CPU while generation ids went to the GPU; casting the model to bf16 fails separately, because the forward's `x = self.embed(input_ids) * math.sqrt(self.config.d_model)` promotes to float32. **Lesson:** a script that ships with the code has to be run as a script before it ships — device, dtype and object-type bugs only show up when it is actually invoked.

### 3.4 Reference-pass false negatives: a docstring-writing model

v2 generated logically correct implementations and `reference_pass` still read 0/50. `check_implementation` ran on the generation only, so `required: ["def mergesort"]` failed (the `def` line lives in the prompt); a model trained on real GitHub Python writes a docstring first, spends the budget on it and follows it with junk (`# Driver Code`, `import numpy...`); and `judge_reference` executed that raw continuation. Fix: `extract_function_body(prompt + gen)` takes the first `def`, keeps its post-docstring body and stops at the first top-level line — only that core is checked and executed. Verdict: 0/50 → 7/50 (fibonacci 3/10, binary_search 3/10, two_sum 1/10; quicksort and mergesort stayed 0 because the model genuinely lacks `merge`/partition helpers, so the strictness holds), and no false positives: AST-unparseable samples still fail, no empty body passes. **Lesson:** the judging has to be compatible with the model distribution, not just the prompt style.

### 3.5 CUDA OOM with plenty of free VRAM: the Windows commit limit

WDDM charges GPU allocations against system commit. With the pagefile accidentally disabled (moved to another partition, `pagefile.sys` never created) the ceiling was ~38GB, and hitting 38/38 makes `cudaMalloc` refuse even for a tiny allocation. Fix: a fixed-size pagefile on a reliable drive, then reboot, verified with `Get-CimInstance Win32_PageFileUsage`. **Lesson:** check Task Manager → Performance → Memory → **Committed** before touching anything else.

### 3.6 State that has to survive a Windows run

Two failures of the same kind, both silent. The 18B no-filter run died 31% of the way through (step ~128K) with a decode error reading `train_meta.json`, a file written as pure ASCII, because Windows Python reads with the GBK default and choked on a UTF-8 byte; every `open()` now passes `encoding="utf-8"`. A resume replaces the model object and discards `torch.compile` (15-25% of throughput lost after every resume), and saved checkpoints carry `_orig_mod.` prefixes that break loading into an uncompiled model; both are fixed by recompiling after resume and stripping the prefix on save/load. **Lesson:** never rely on the Windows default encoding, even for files written by your own code, and treat compile state as part of the checkpoint contract.

---

## 4. Evaluation failures

1. A model can call `arr.sort()` and then return the sorted list. The implementation check catches that shortcut even when the list matches the expected output.
2. **Indentation errors.** The early 435M review could credit a recognizable algorithm even if the code raised `TabError`. The [December benchmark](results/benchmark/README.md) records the failed execution separately from the review score.
3. **Prompt format affects the result.** Base generations frequently continued a HumanEval docstring with comments or test code. In the 18B comparison the filtered checkpoint passed four samples of `HumanEval/30` in 1,630 attempts. The project algorithms used separate bare-signature prompts. [18B results and task coverage](ablation/ABLATION_REPORT.md)
4. **Batch generation OOMs**: per-sample generation (≈1GB peak) instead of batched attention-mask generation (5× estimated peak).

---

## 5. What I take from it

1. **Audit resume paths for object identity** — a new model object plus an old optimizer is a frozen model with healthy logs.
2. **Check saved data positions and learning rates.** The first 435M main run recorded 12.862B cumulative tokens despite the stalled resume path. The separate `active_lr` bug added about 24,000 steps at full LR during the v2 cooldown.
3. **Match the distribution everywhere**: tokenizer↔data, fine-tuning data↔eval task, filter↔corpus.
4. **One merged stream** removes the whole class of multi-round resume and cumulative-token bugs.
5. **Windows training**: fixed pagefile, explicit UTF-8, `--compile-mode default` on sm_120.
6. **Name the scoring protocol.** August used a 0/1/2 rubric on saved algorithm outputs. The benchmark table also reports executable tests and HumanEval with their own denominators. [Benchmark protocols](results/benchmark/README.md)

*(The first generation has its own war stories — the JAX→WSL2→PyTorch platform search, the Django/Plotly contamination disaster and the resume re-read bug: [`archive/353M/CHALLENGES.md`](archive/353M/CHALLENGES.md).)*
