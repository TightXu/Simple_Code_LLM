"""Print one Python completion from a released CodeLLM directory. Never run the result."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the three release files")
    parser.add_argument("--file", type=Path, help="UTF-8 Python prefix. Trailing whitespace is preserved.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new", type=int, default=128)
    args = parser.parse_args()
    if args.max_new < 1:
        parser.error("--max-new must be positive")
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        if not (args.directory / name).is_file():
            parser.error(f"missing release file: {args.directory / name}")
    try:
        prompt = args.file.read_bytes().decode("utf-8-sig") if args.file else "def reverse_string(s):\n    "
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    if not prompt.strip():
        parser.error("the prefix must include Python code")

    from benchmark import FastGen, load_weights, reference
    import torch

    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu or install CUDA-enabled PyTorch.")
    tokenizer = reference.load_tokenizer(args.directory / "tokenizer.json")
    model = load_weights(args.directory, args.device)
    if len(tokenizer.encode(prompt).ids) > model.config.max_seq_len:
        parser.error(f"prefix exceeds the {model.config.max_seq_len}-token context")
    decoder = FastGen(model, device=args.device, use_kv_cache=False, tensor_params=True)
    output = decoder.generate(tokenizer, prompt, args.seed, max_new=args.max_new)
    sys.stdout.write(prompt + output)
    if not output:
        print("Empty continuation. Check the newline and indentation at the end of the prefix.", file=sys.stderr)


if __name__ == "__main__":
    main()
