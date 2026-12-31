"""Index archived generation files. No models, candidate execution or third-party packages.

Run from the repository root with --check to verify the two committed indexes.
EVAL_DIR names the results root. --output-dir redirects both generated files.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

TUNING = frozenset("binary_search count_vowels factorial fibonacci is_palindrome is_prime "
                   "mergesort quicksort reverse_string sum_list two_sum".split())
SELECTION = frozenset("bubble_sort caesar count_occurrences digit_sum flatten gcd is_anagram "
                      "lcm longest_common_prefix remove_duplicates transpose word_count".split())
PROTOCOLS = {
    "tuning5": (TUNING, (0, 42, 123, 999, 2024), "Tuning tasks · 5 seeds"),
    "tuning20": (TUNING, tuple(range(20)), "Tuning tasks · 20 seeds"),
    "selection10": (SELECTION, tuple(range(10)), "Release selection · 10 seeds"),
}
COLUMNS = {"sig": "Signature", "nl": "Instruction"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identify(row, location):
    require(isinstance(row, dict), location)
    for key in ("model", "name", "prompt", "completion"):
        require(isinstance(row.get(key), str) and (key == "completion" or row[key]), f"{location}: invalid {key}")
    require(type(row.get("seed")) is int and type(row.get("passed")) is bool, location)
    # The old signature writer omitted column. Check the actual prompt for every row.
    prompt = row["prompt"]
    col = "sig" if prompt.startswith("def ") else "nl" if prompt.startswith("### Task\n") else None
    require(col and row.get("column", "sig") == col, f"{location}: unknown or conflicting column")
    kind = row.get("type")
    if row["name"] in TUNING:
        require(kind in (("task",) if col == "sig" else ("algo", "simple"))
                and "passed_lenient" not in row, f"{location}: unexpected tuning record")
    else:
        require(row["name"] in SELECTION and "type" not in row and "column" in row
                and type(row.get("passed_lenient")) is bool,
                f"{location}: unexpected selection record")
    return row["model"], col


def segment(path, start, batch, key):
    names = frozenset(r["name"] for r in batch)
    seeds = tuple(sorted({r["seed"] for r in batch}))
    pairs = {(r["name"], r["seed"]) for r in batch}
    protocol = next((k for k, (tasks, ids, _) in PROTOCOLS.items() if names == tasks and seeds == ids), None)
    require(protocol and len(pairs) == len(batch) == len(names) * len(seeds),
            f"{path}:{start}: incomplete, duplicated or unknown task/seed grid")
    return dict(file=path, model=key[0], column=key[1], lines=[start, start + len(batch) - 1],
                n=len(batch), passed=sum(r["passed"] for r in batch),
                lenient=sum(r["passed_lenient"] for r in batch) if protocol == "selection10" else None,
                seeds=len(seeds), tasks=len(names), protocol=protocol, seed_values=list(seeds))


def collect(root):
    rows, prompts, attempts = [], {}, {}
    whole_files, segments = defaultdict(list), defaultdict(list)
    paths = sorted(root.rglob("*.jsonl"), key=lambda p: p.relative_to(root).as_posix())
    require(paths, f"No JSONL files under {root}")
    for p in paths:
        path = p.relative_to(root).as_posix()
        # git autocrlf may change CRLF on checkout. Compare LF-normalized file bytes.
        data = p.read_bytes().replace(b"\r\n", b"\n")
        whole_files[hashlib.sha256(data).digest()].append(path)
        lines = data.splitlines()
        require(lines, f"{path}: empty file")
        batch, current = [], None
        for number, line in enumerate(lines, 1):
            loc = f"{path}:{number}"
            try:
                row = json.loads(line.decode("utf-8"))
            except ValueError as exc:
                raise ValueError(f"{loc}: invalid JSONL") from exc
            key = identify(row, loc)
            if batch and current != key:
                rows.append(segment(path, number - len(batch), batch, current))
                batch = []
            current = key
            batch.append(row)
            task = key[1], row["name"]
            require(prompts.setdefault(task, row["prompt"]) == row["prompt"], f"{loc}: changed prompt")
            attempt = (*key, row["name"], row["seed"])
            require(attempts.setdefault(attempt, row) == row, f"{loc}: conflicting repeat")
        rows.append(segment(path, len(lines) + 1 - len(batch), batch, current))
    files = {p: group for group in whole_files.values() for p in group}
    for row in rows:
        group = files[row["file"]]
        # Choose a convenient link, without inferring the historical copy direction.
        ref = min(group, key=lambda name: ("noise20" not in name, name))
        row["same_file_as"] = None if row["file"] == ref else ref
        key = row["model"], row["column"], row["protocol"]
        segments[key].append(row)
    for group in segments.values():
        ref = min(group, key=lambda r: (r["same_file_as"] is not None, r["file"], r["lines"][0]))
        for r in group:
            r["same_segment_as"] = None if r is ref else dict(file=ref["file"], lines=ref["lines"])
    rows.sort(key=lambda r: (r["file"], r["model"], r["column"], r["lines"][0]))
    return rows, len(whole_files), len(attempts)


def render(rows, blobs, attempts):
    counts = Counter(r["protocol"] for r in rows)
    distinct = [r for r in rows if not r["same_segment_as"]]
    nfiles = len({r["file"] for r in rows})
    nmodels = len({r["model"] for r in rows})
    copies = sum(r["n"] for r in rows)
    overlap = sum(r["n"] for r in distinct) - attempts
    out = [
        "# September 435M generation index", "",
        "[Training comparisons](../POST_TRAINING.md) · [Machine-readable index](raw_index.json) · "
        "[Generator](../scripts/build_raw_index.py)", "",
        f"{nfiles} file paths contain {blobs} distinct files after normalizing line endings. "
        f"The {len(rows)} contiguous segments cover {nmodels} model labels and {copies:,} physical rows. "
        f"Counting identical segments once leaves {len(distinct)} segments. "
        f"Another {overlap:,} attempts overlap across protocols because both tuning runs include seed 0. "
        f"There are {attempts:,} distinct recorded keys (model, column, task, seed). "
        "Repeated keys have identical records. Do not add overlapping runs as independent samples.", "",
        "File links select one-based inclusive lines. Labels come from the records. "
        "The task names and exact generation seeds determine the table. "
        "A dash means the record has no lenient field. A repeat points to one equivalent segment, "
        "without claiming which copy came first.", "",
        "## Repeated records", "",
        "| Path | Lines | Same records in | Match |", "| --- | ---: | --- | --- |",
    ]
    for r in rows:
        ref = r["same_segment_as"]
        if ref:
            how = "Whole file" if r["same_file_as"] else "Segment only"
            out.append(f"| {link(r)} | {span(r)} | {link(ref)} {span(ref)} | {how} |")
    if all(any(r["file"].endswith(f"generations_g6_{col}.jsonl") and r["model"].startswith("G3-")
               and r["same_file_as"] and r["same_file_as"].endswith(f"generations_g3_{col}.jsonl")
               for r in rows) for col in ("nl", "sig")):
        out.extend(["", "The two G6-named files match the G3 files. They supply no separate G6 result."])
    if any(r["model"] == "SOUP-G9x5-bestval" and r["protocol"] == "tuning20"
           and r["same_file_as"] for r in rows):
        out.extend(["", "Generic SOUP-G9x5 copies match noise20 records. Their 220 rows per column "
                    "belong in the 20-seed table."])
    for k, (tasks, seeds, title) in PROTOCOLS.items():
        selected = [r for r in rows if r["protocol"] == k]
        if not selected:
            continue
        seed_text = f"{seeds[0]}–{seeds[-1]}" if seeds == tuple(range(len(seeds))) else ", ".join(map(str, seeds))
        out.extend(["", "## " + title, "",
                    f"{len(tasks)} functions × seeds {seed_text}. {counts[k]} segments, "
                    f"{sum(not r['same_segment_as'] for r in selected)} distinct.", "",
                    "| Model | Column | File | Lines | Attempts | Strict | Lenient | Repeat |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"])
        for r in sorted(selected, key=lambda x: (x["model"], x["column"], x["file"])):
            loose = "—" if r["lenient"] is None else r["lenient"]
            kind = "File" if r["same_file_as"] else "Segment" if r["same_segment_as"] else "—"
            out.append(f"| `{r['model']}` | {COLUMNS[r['column']]} | {link(r)} | {span(r)} | "
                       f"{r['n']} | {r['passed']} | {loose} | {kind} |")
    out.extend(["", "## Related tables", "",
                "- Tuning summaries for [signatures](tables/eval_sft_summary.json) and "
                "[instructions](tables/nl_eval_summary.json).",
                "- [Lenient rejudging](tables/lenient_results.json) checks failed attempts again and "
                "accepts in-place sorting. The table uses a 55-point scale per column. "
                "The precision runs have 220 attempts per column.",
                "- [Release selection](tables/heldout_results.json) records both criteria. "
                "Its [summary](tables/heldout_summary.json) rescales scores to 110.",
                "- [Weight averages](tables/soup_summary.md) and [individual run summaries](tables/).", ""])
    return "\n".join(out)


def span(row):
    return "–".join(map(str, row["lines"]))


def link(row):
    a, b = row["lines"]
    return f"[{Path(row['file']).name}]({row['file']}#L{a}-L{b})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=os.environ.get("EVAL_DIR") or Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--output-dir", type=Path, help="Write both indexes here instead of the input root")
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    rows, blobs, attempts = collect(args.results)
    target = args.output_dir or args.results
    outputs = {"RAW-INDEX.md": render(rows, blobs, attempts),
               "raw_index.json": json.dumps(rows, ensure_ascii=False, indent=1) + "\n"}
    if args.check:
        for name, value in outputs.items():
            require((target / name).read_text(encoding="utf-8") == value, f"Stale index: {name}")
    else:
        old = target / "raw_index.json"
        if old.exists():
            previous = json.loads(old.read_text(encoding="utf-8"))
            def identity(row):
                return row["file"], row["model"], row["column"], row["tasks"], row["seeds"]
            require(not (Counter(map(identity, previous)) - Counter(map(identity, rows))),
                    "Previous segments missing. Inspect a fresh --output-dir first.")
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            for name, value in outputs.items():
                (Path(tmp) / name).write_text(value, encoding="utf-8", newline="\n")
            for name in outputs:
                (Path(tmp) / name).replace(target / name)
    print(f"{len(rows)} segments, {blobs} unique files, {attempts} distinct attempt keys")


if __name__ == "__main__":
    main()
