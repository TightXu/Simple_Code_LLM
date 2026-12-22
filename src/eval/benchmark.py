"""Generate both project benchmark suites for a single checkpoint. Scoring is a separate step."""
import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ablation"))
sys.path.insert(0, str(REPO / "post-training" / "scripts"))
import eval_cross_models as reference
from fastgen import FastGen


class FirstTokenRecorder(FastGen):
    """Keep the first sample, including an EOS or PAD that decodes to empty text."""
    first_token_id = None

    def _sample(self, logits, seen, top_k, min_p):
        token, empty = super()._sample(logits, seen, top_k, min_p)
        if self.first_token_id is None and not empty:
            self.first_token_id = token.item()
        return token, empty


def cases():
    for task in reference.ALGORITHMS + reference.SIMPLE_TASKS:
        for seed in reference.DEFAULT_SEEDS:
            yield "task", task["name"], seed, task["prompt"]
    for prob in reference.load_humaneval(REPO / "ablation" / "HumanEval.jsonl"):
        yield "humaneval", prob["task_id"], 0, prob["prompt"]


def load_weights(folder, device):
    if not (folder / "model.safetensors").is_file():
        return reference.load_model(folder, device)
    from safetensors.torch import load_file

    config = reference.ModelConfig()
    for name, value in json.loads((folder / "config.json").read_text(encoding="utf-8")).items():
        if hasattr(config, name):
            setattr(config, name, value)
    model = reference.CodeLLM(config)
    model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True, assign=True)
    return model.eval().to(device=device, dtype=torch.bfloat16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Release folder or directory with checkpoint.pt")
    parser.add_argument("--tokenizer", type=Path, help="Defaults to tokenizer.json in the checkpoint directory")
    parser.add_argument("--model", required=True, help="Checkpoint identifier recorded on every row")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file. Completed runs are never overwritten.")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--suite", choices=("both", "task", "humaneval"), default="both")
    parser.add_argument("--indent-humaneval", action="store_true",
                        help="Prompt-format control. Append four spaces to each official HumanEval prompt.")
    parser.add_argument("--record-first-token", action="store_true",
                        help="Record the actual first sampled token before EOS/PAD handling.")
    args = parser.parse_args()
    if args.indent_humaneval and args.suite != "humaneval":
        parser.error("--indent-humaneval requires --suite humaneval")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    tokenizer = reference.load_tokenizer(args.tokenizer or args.checkpoint / "tokenizer.json")
    model = load_weights(args.checkpoint, args.device)
    # Reuse the project's tensorized repetition penalty and original multinomial sampler.
    # Full-prefix evaluation preserves the historical BF16 forward path and sample-level RNG.
    generator_type = FirstTokenRecorder if args.record_first_token else FastGen
    generator = generator_type(model, device=args.device, use_kv_cache=False, tensor_params=True)
    jobs = [job for job in cases() if args.suite in ("both", job[0])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    with partial.open("x", encoding="utf-8", newline="\n") as out:
        for index, (suite, name, seed, prompt) in enumerate(jobs, 1):
            if args.indent_humaneval:
                prompt += "    "
            if args.record_first_token:
                generator.first_token_id = None
            completion = generator.generate(tokenizer, prompt, seed, max_new=256, temperature=0.2,
                                            top_k=50, repetition_penalty=1.2, min_p=0.05)
            row = dict(model=args.model, type=suite, name=name, seed=seed, prompt=prompt, completion=completion)
            if args.indent_humaneval:
                row["prompt_variant"] = "indent4"
            if args.record_first_token:
                tid = generator.first_token_id
                row["first_sampled_token"] = {"id": tid, "token": tokenizer.id_to_token(tid) if tid is not None else None}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if index == 1 or index % 25 == 0 or index == len(jobs):
                print(f"{args.model}: {index}/{len(jobs)}", flush=True)
    partial.rename(args.output)


if __name__ == "__main__":
    main()
