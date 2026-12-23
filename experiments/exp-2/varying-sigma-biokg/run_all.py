#!/usr/bin/env python3
"""Build the BioKG backbone closure and run the six sigma cells serially."""

import fcntl
import json
import subprocess
from pathlib import Path

import prepare

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = prepare.WORK
METHODS = ("deterministic", "random", "learned", "learned-star", "hybrid-star")


def run(command):
    print("[all] " + " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=ROOT, check=True)


def check_complete(report):
    if report["goals"] != 24 or set(report["methods"]) != set(METHODS):
        raise RuntimeError("unexpected BioKG varying-sigma report shape")
    incomplete = {method: row["observed"] for method, row in report["methods"].items()
                  if row["observed"] != report["goals"]}
    if incomplete:
        raise RuntimeError(f"incomplete method observations: {incomplete}")


def prepare_backbone_closure():
    output = WORK / "backbone_chase"
    if prepare.BACKBONE_CLOSURE.exists():
        print("[all] sigma24 complete Chase closure reused", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    command = [
        ROOT / "build/bin/gar_reason", "--mode", "chase", "--engine", "cpu",
        "--threads", "1", "--csr", prepare.CSR,
        "--rules", EXPERIMENT / "rules/sigma24", "--out", output,
        "--max-rounds", "100", "--max-derivations", "1000000000",
        "--max-matches", "1000000000", "--no-matches", "--print", "0",
    ]
    with (output / "run.log").open("w") as log:
        subprocess.run(list(map(str, command)), cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    if not prepare.BACKBONE_CLOSURE.exists():
        raise RuntimeError("sigma24 Chase did not produce closure_edges.tsv")
    print("[all] sigma24 complete Chase closure ready", flush=True)


def combine():
    reports = []
    for sigma in prepare.SIGMAS:
        path = EXPERIMENT / f"sigma{sigma}/summary.json"
        if path.exists():
            reports.append(json.loads(path.read_text()))
    lines = ["| Sigma | Method | Hits | Derived | Exec wall s | Panel wall s | Sound |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for report in reports:
        for method, row in report["methods"].items():
            eligible = row["eligible_efficiency"]
            derived = str(row["derived_sum"]) if eligible else "—"
            wall = f"{row['wall_sum']:.6f}" if eligible else "—"
            panel = f"{row['panel_end_to_end_wall']:.6f}" if eligible else "—"
            sound = (f"{row['soundness_pass']}/{row['soundness_verified']}"
                     if row["soundness_verified"] else "N/A")
            lines.append(f"| {report['dataset']} | {method} | "
                         f"{row['hits']}/{report['goals']} | {derived} | {wall} | "
                         f"{panel} | {sound} |")
    temporary = EXPERIMENT / "summary.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(EXPERIMENT / "summary.md")
    temporary = EXPERIMENT / "summary.json.tmp"
    temporary.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n")
    temporary.replace(EXPERIMENT / "summary.json")
    print(f"[all] combined {len(reports)} BioKG sigma cells", flush=True)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run_all.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another BioKG varying-sigma driver is active") from error
        run(["python3", EXPERIMENT / "prepare.py", "--phase", "rules"])
        prepare_backbone_closure()
        run(["python3", EXPERIMENT / "prepare.py", "--phase", "goals"])
        for sigma in prepare.SIGMAS:
            summary = EXPERIMENT / f"sigma{sigma}/summary.json"
            if summary.exists():
                report = json.loads(summary.read_text())
                if set(report["methods"]) == set(METHODS):
                    check_complete(report)
                    print(f"[all] sigma{sigma} reused", flush=True)
                    combine()
                    continue
                run(["python3", EXPERIMENT / "run.py", "--sigma", sigma,
                     "--phase", "test", "--wall-limit", "300"])
                run(["python3", EXPERIMENT / "run.py", "--sigma", sigma,
                     "--phase", "aggregate", "--wall-limit", "300"])
            else:
                run(["python3", EXPERIMENT / "run.py", "--sigma", sigma,
                     "--phase", "all", "--wall-limit", "300"])
            check_complete(json.loads(summary.read_text()))
            combine()


if __name__ == "__main__":
    main()
