# Simple_Code_LLM

Python code completion models trained from scratch on one RTX 5090. The repository includes PyTorch trainers, tokenizer and data preparation tools, supervised fine-tuning experiments, and execution results.

- **Released models** — [435M base](https://huggingface.co/TightX/code-llm-435m-base), [435M SFT](https://huggingface.co/TightX/code-llm-435m-sft), [1B base](https://huggingface.co/TightX/code-llm-1b-base), [1B mix42](https://huggingface.co/TightX/code-llm-1b-sft) and [1B preserve](https://huggingface.co/TightX/code-llm-1b-preserve).
- **Evaluation** — The October 1B SFT, mix42, passed 31/55 project attempts and 0/164 original HumanEval prompts. [Four extra spaces](results/benchmark/README.md#how-much-did-four-spaces-change-humaneval) raised HumanEval to 22/164. The December checkpoint `preserve` passed 36/55 and 31/164 on the original inputs.
- **Transfer** — [`triangle`](results/benchmark/1b-31b-rule-transfer.md#confirmation-on-new-combinations) solved 215/240 new rule combinations in familiar wording and 42/240 after rephrasing. A separate [weight edit on voice](results/benchmark/1b-causal-edit.md) improved filtering on held-out combinations from 10/96 to 17/96. Natural-language requests stayed at 19/196.

[Run a completion](README.md#generate-a-python-function) · [Compare 25 checkpoints](results/benchmark/execution.csv) · [Find an experiment](README.md#experiments) · [Timeline and model ancestry](results/README.md)
