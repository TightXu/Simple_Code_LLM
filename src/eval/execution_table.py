"""Read recorded results, without importing ML packages or executing generated code."""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "results" / "benchmark"
FIELDS = ("model", "project_55", "humaneval_164", "total_219", "source")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def initial_runs():
    """Recount the two suites for each checkpoint in the per-attempt archive."""
    outcomes = defaultdict(dict)
    with gzip.open(DATA / "samples.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["type"], item["name"], item["seed"]
            group = outcomes[item["model"]]
            require(key not in group, f"Duplicate attempt: {item['model']} {key}")
            group[key] = item["execution"] == "passed"
    scores = read_csv("scores.csv")
    require({r["model"] for r in scores} == outcomes.keys(), "Unexpected checkpoint roster")
    reference = next(iter(outcomes.values())).keys()
    for row in scores:
        name = row["model"]
        group = outcomes[name]
        require(group.keys() == reference, f"Attempt roster differs for {name}")
        counts = []
        for suite, total in (("task", 55), ("humaneval", 164)):
            checks = [passed for (kind, _, _), passed in group.items() if kind == suite]
            require(len(checks) == total, f"Wrong attempt count for {name} {suite}")
            counts.append(sum(checks))
        expected = int(row["algorithm_passed_55"]), int(row["humaneval_passed_164"])
        require(tuple(counts) == expected and sum(counts) == int(row["combined_passed_219"]),
                f"Archive and scores.csv disagree for {name}")
        yield name, *counts, "scores.csv"


def collect():
    results = {}

    def add(name, project, human, source):
        require(0 <= project <= 55 and 0 <= human <= 164, f"Count outside range for {name}")
        require(name not in results, f"Duplicate model: {name}")
        results[name] = (project, human, project + human, source)

    for row in initial_runs():
        add(*row)

    aliases = {"Base": "1b-merged", "mix42": "1b-sft"}
    source = "1b-31b-checkpoints.csv"
    for row in read_csv(source):
        name = row["checkpoint"]
        project, human = int(row["signature_55"]), int(row["humaneval_164"])
        require(project + human == int(row["sum_219"]), f"Total differs for {name}")
        if name in aliases:
            require((project, human) == results[aliases[name]][:2], f"Baseline differs for {name}")
        else:
            add({"A": "A_1050", "B": "B_1050"}.get(name, name), project, human, source)

    source = "1b-31b-rule-transfer.json"
    study = json.loads((DATA / source).read_text(encoding="utf-8"))["after_training"]
    for name in study["selection"]["public"]:
        project = study["development"]["totals"][name]["native.signature"]
        human = study["confirmation"]["external"]["rates"][name]["0"]
        require((project["n"], human["n"]) == (55, 164), f"Protocol differs for {name}")
        add(name, project["passed"], human["passed"], source)
    return [(name, *scores) for name, scores in results.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--csv", action="store_true", help="Print the consolidated CSV to stdout")
    mode.add_argument("--check", action="store_true", help="Compare with the checked-in execution.csv")
    args = parser.parse_args()
    rows = collect()
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    elif args.check:
        expected = [dict(zip(FIELDS, map(str, row))) for row in rows]
        require(expected == read_csv("execution.csv"), "execution.csv differs from its sources")
        print(f"Verified {len(rows)} checkpoints against the recorded results.")
    else:
        print(f"{'Checkpoint':<22}  Project /55  HumanEval /164  Total /219")
        for name, project, human, total, _ in rows:
            print(f"{name:<22}  {project:>11}  {human:>14}  {total:>10}")


if __name__ == "__main__":
    main()
