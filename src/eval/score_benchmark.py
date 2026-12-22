"""Run the project tests and the original HumanEval checks in an isolated Linux process."""
import argparse
import base64
import gzip
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


# No workspace mounts, network interfaces, credentials or writable system directories in the runner.
JAIL = """
set -eu
mount --make-rprivate /
mount -t tmpfs -o nosuid,nodev,size=64m tmpfs /tmp
root=/tmp/benchmark-root
mkdir -p "$root/usr/bin" "$root/dev" "$root/tmp"
python=$(readlink -f /usr/bin/python3)
stdlib=$(/usr/bin/python3 -I -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')
multiarch=$(/usr/bin/python3 -I -c 'import sysconfig; print(sysconfig.get_config_var("MULTIARCH"))')
for dir in "$stdlib" "/usr/lib/$multiarch" /usr/lib64; do
    if [ -d "$dir" ]; then
        mkdir -p "$root$dir"
        mount --bind "$dir" "$root$dir"
        mount -o remount,bind,ro "$root$dir"
    fi
done
for file in "$python" /usr/bin/setpriv /usr/bin/env; do
    touch "$root$file"
    mount --bind "$file" "$root$file"
    mount -o remount,bind,ro "$root$file"
done
ln -s "$(basename "$python")" "$root/usr/bin/python3"
ln -s usr/lib "$root/lib"
ln -s usr/lib64 "$root/lib64"
touch "$root/dev/null"
mount --bind /dev/null "$root/dev/null"
exec chroot "$root" /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all /usr/bin/env -i PATH=/usr/bin LANG=C.UTF-8 /usr/bin/python3 -I -B -c 'import base64,sys;exec(compile(base64.b64decode(sys.stdin.buffer.readline()),"<benchmark>","exec"))' --worker
"""

# Bodies for testing the eleven local test fixtures. HumanEval supplies its own canonical solutions.
REFERENCES = {
    "fibonacci": "a,b=0,1\n    for _ in range(n): a,b=b,a+b\n    return a",
    "quicksort": "if not arr: return []\n    pivot=arr[0]\n    return quicksort([x for x in arr if x<pivot])+[x for x in arr if x==pivot]+quicksort([x for x in arr if x>pivot])",
    "binary_search": "lo,hi=0,len(arr)-1\n    while lo<=hi:\n        mid=(lo+hi)//2\n        if arr[mid]==target: return mid\n        if arr[mid]<target: lo=mid+1\n        else: hi=mid-1\n    return -1",
    "two_sum": "seen={}\n    for i,x in enumerate(nums):\n        if target-x in seen: return [seen[target-x],i]\n        seen[x]=i",
    "mergesort": "if len(arr)<2: return arr\n    m=len(arr)//2\n    a,b=mergesort(arr[:m]),mergesort(arr[m:])\n    out=[]\n    while a and b: out.append(a.pop(0) if a[0]<=b[0] else b.pop(0))\n    return out+a+b",
    "is_palindrome": "return s == s[::-1]",
    "is_prime": "return n>=2 and all(n%i for i in range(2,int(n**0.5)+1))",
    "reverse_string": "return s[::-1]",
    "count_vowels": "return sum(ch in 'aeiou' for ch in s.lower())",
    "sum_list": "return sum(nums)",
    "factorial": "import math\n    return math.factorial(n)",
}


def sandbox_worker():
    import ctypes
    import errno
    import resource
    import select
    import signal
    import random

    # Each sample gets its own child. Keep the driver, its file descriptors and subsequent samples separate.
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    policy = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not policy:
        raise RuntimeError("Could not create the worker policy")
    denied = ("fork", "vfork", "clone", "clone3", "execve", "execveat", "ptrace", "process_vm_writev",
              "process_vm_readv", "kill", "tkill", "tgkill", "pidfd_send_signal", "socket", "mount",
              "umount2", "unshare", "setns", "open_by_handle_at", "io_uring_setup")
    for name in denied:
        nr = seccomp.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0 and seccomp.seccomp_rule_add(policy, 0x00050000 | errno.EPERM, nr, 0) != 0:
            raise RuntimeError(f"Could not restrict {name}")
    for line in sys.stdin.buffer:
        spec = json.loads(line)
        read_fd, write_fd = os.pipe()
        child = os.fork()
        if child == 0:
            os.close(read_fd)
            devnull = os.open("/dev/null", os.O_RDWR)
            for fd in (0, 1, 2):
                os.dup2(devnull, fd)
            os.close(devnull)
            resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
            resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            if seccomp.seccomp_load(policy) != 0:
                os._exit(78)
            random.seed(0)
            try:
                namespace = {}
                exec(compile(spec["source"], "<completion>", "exec"), namespace)
                entry = spec["entry"]
                # Three HumanEval checks call helper functions supplied in the prompt.
                check_scope = dict(namespace)
                exec(compile(spec["test"], "<tests>", "exec"), check_scope)
                if spec["suite"] == "humaneval":
                    check_scope["check"](namespace[entry])
                outcome = "passed"
            except BaseException as err:
                outcome = type(err).__name__
            os.write(write_fd, outcome.encode("ascii", "replace")[:96])
            os._exit(0)
        os.close(write_fd)
        if not select.select([read_fd], [], [], 5)[0]:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
            outcome = "Timeout"
        else:
            outcome = os.read(read_fd, 128).decode("ascii")
        os.close(read_fd)
        _, status = os.waitpid(child, 0)
        if os.waitstatus_to_exitcode(status) == 78:
            raise RuntimeError("Worker isolation could not be enabled")
        if not outcome:
            outcome = "Timeout" if os.waitstatus_to_exitcode(status) in (-signal.SIGKILL, -signal.SIGXCPU) else "ChildExited"
        print(outcome, flush=True)


def compute(jobs, distro):
    cmd = ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork", "--net", "--ipc",
           "--mount-proc", "sh", "-c", JAIL]
    if os.name == "nt":
        cmd = ["wsl.exe", "-d", distro, "--exec", *cmd]
    source = base64.b64encode(Path(__file__).read_bytes())
    request = b"\n".join([source, *(json.dumps(j, ensure_ascii=True).encode() for j in jobs)]) + b"\n"
    result = subprocess.run(cmd, input=request, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-2000:])
    answers = result.stdout.decode("ascii").splitlines()
    if len(answers) != len(jobs):
        raise RuntimeError(f"Received {len(answers)} decisions for {len(jobs)} programs")
    return answers


def open_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def print_scores(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row.get("prompt_variant", "original")].append(row)
    for (model, variant), attempts in groups.items():
        suites = {kind: [row for row in attempts if row["type"] == kind]
                  for kind in ("task", "humaneval")}
        columns = []
        for kind, label in (("task", "project"), ("humaneval", "HumanEval")):
            if suites[kind]:
                passes = sum(row["execution"] == "passed" for row in suites[kind])
                columns.append(f"{label} {passes}/{len(suites[kind])}")
        if all(suites.values()):
            passes = sum(row["execution"] == "passed" for row in attempts)
            columns.append(f"combined {passes}/{len(attempts)}")
            if all("review_score" in row for row in attempts):
                points = [sum(row["review_score"] for row in entries) for entries in suites.values()]
                columns.append(f"review {points[0]}/{2*len(suites['task'])} + "
                               f"{points[1]}/{2*len(suites['humaneval'])} = {sum(points)}/{2*len(attempts)}")
        print(f"{model} [{variant}]  " + "  |  ".join(columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSONL or .jsonl.gz with model, type, name, seed, prompt, completion")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-check", action="store_true", help="Check the 11 + 164 golden answers")
    parser.add_argument("--wsl-distro", default="Ubuntu-24.04")
    args = parser.parse_args()
    if not args.self_check and (not args.input or not args.output):
        parser.error("Supply --input and --output, or use --self-check")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "ablation"))
    import eval_cross_models as reference

    fixtures = {}
    for task in reference.ALGORITHMS + reference.SIMPLE_TASKS:
        fixtures["task", task["name"]] = (task["prompt"], task["entry"],
                                         "\n".join("assert " + t for t in task["tests"]), REFERENCES[task["name"]])
    for prob in reference.load_humaneval(repo / "ablation" / "HumanEval.jsonl"):
        fixtures["humaneval", prob["task_id"]] = (prob["prompt"], prob["entry_point"], prob["test"], prob["canonical_solution"])
    rows = []
    if args.self_check:
        for (suite, name), (prompt, _, _, body) in fixtures.items():
            rows.append(dict(model="reference", type=suite, name=name, seed=0, prompt=prompt, completion=body))
    else:
        rows = open_rows(args.input)
    jobs, keys, indices = [], {}, []
    for row in rows:
        suite, name = row["type"], row["name"]
        prompt, entry, tests, _ = fixtures[suite, name]
        variant = row.get("prompt_variant", "original")
        if variant == "indent4" and suite == "humaneval":
            prompt += "    "
        elif variant != "original":
            raise ValueError(f"Unknown prompt variant: {suite}, {variant}")
        if row["prompt"] != prompt:
            raise ValueError(f"Prompt mismatch: {row['model']}, {name}, {row['seed']}")
        # Stop markers apply to model output. Golden controls exercise the full canonical implementation.
        body = row["completion"] if args.self_check else reference.truncate(row["completion"])
        key = suite, name, variant, body
        if key not in keys:
            keys[key] = len(jobs)
            jobs.append(dict(suite=suite, source=prompt + body, entry=entry, test=tests))
        indices.append(keys[key])
    outcomes = compute(jobs, args.wsl_distro)
    for row, idx in zip(rows, indices):
        row["execution"] = outcomes[idx]
    if args.self_check:
        failed = [(r["name"], r["execution"]) for r in rows if r["execution"] != "passed"]
        print(f"Canonical answers passed {len(rows)-len(failed)}/{len(rows)}. Failures: {failed}")
        if failed:
            sys.exit(1)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Scored {len(rows)} attempts ({len(jobs)} distinct programs).")
        if not args.self_check:
            print_scores(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        sandbox_worker()
    else:
        main()
