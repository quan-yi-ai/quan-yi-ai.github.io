"""Run same-algorithm Python/C++/Rust comparisons on Linux."""
from itertools import product
from pathlib import Path
import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CYCLE = 4096
TRIALS = 7
TARGET_NS = 180_000_000
FLAGS = {"cpp": ["-O3", "-std=c++17"], "rust": ["-C", "opt-level=3"]}


def checked(cmd):
    return subprocess.check_output(cmd, text=True).strip()


def run(cmd, shift, queries):
    return json.loads(checked([*cmd, str(shift), str(queries)]))


def expected():
    pool = [i for i in range(CYCLE) if i % 5]
    active = set(pool)
    digest = 0
    for q in range(CYCLE):
        i = (q * 2243 + 17) & (CYCLE - 1)
        count = 0
        while count < 32:
            if i in active:
                digest += i
                count += 1
            i = (i + 1) & (CYCLE - 1)
    return digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu", type=int, default=None)
    args = ap.parse_args()
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if args.cpu is None else args.cpu
    if cpu not in allowed:
        raise SystemExit("Selected CPU is outside the available affinity mask")
    os.sched_setaffinity(0, {cpu})
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        subprocess.run(["g++", *FLAGS["cpp"], str(HERE / "scan.cpp"), "-o", str(tmp / "cpp")], check=True)
        subprocess.run(["rustc", *FLAGS["rust"], str(HERE / "scan.rs"), "-o", str(tmp / "rust")], check=True)
        cmds = {"python": [sys.executable, str(HERE / "scan.py")], "cpp": [str(tmp / "cpp")], "rust": [str(tmp / "rust")]}
        cases = list(product(cmds, (0, 6)))
        digest = expected()
        counts = {}
        results = {case: [] for case in cases}
        for name, shift in cases:
            res = run(cmds[name], shift, CYCLE)
            assert res["checksum"] == digest, (name, shift, res)
            count = max(1, min(16_384, round(TARGET_NS / max(1, res["ns"]))))
            counts[(name, shift)] = count * CYCLE
        rng = random.Random(20261208)
        for _ in range(TRIALS):
            rng.shuffle(cases)
            for case in cases:
                name, shift = case
                q = counts[case]
                res = run(cmds[name], shift, q)
                assert res["checksum"] == digest * (q // CYCLE), (case, res)
                results[case].append(res["ns"] / q)
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        model = next((x.split(":", 1)[1].strip() for x in lines if x.startswith("model name")), platform.machine())
        payload = {
            "machine": model, "cpu": cpu, "python": sys.version.split()[0],
            "g++": checked(["g++", "--version"]).splitlines()[0], "rustc": checked(["rustc", "-V"]),
            "flags": FLAGS, "active_rows": CYCLE, "batch_size": 32, "checksum_per_cycle": digest, "trials": TRIALS,
            "cases": [{"language": name, "span": CYCLE << shift, "queries_per_trial": counts[(name, shift)],
                       "median_ns_per_query": round(statistics.median(values), 2),
                       "trial_ns_per_query": [round(x, 2) for x in values]}
                      for (name, shift), values in sorted(results.items())],
        }
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
