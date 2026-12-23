#!/usr/bin/env python3
"""Run the varying-sigma matrix sequentially and combine complete cells."""

import fcntl
import json
import subprocess
from pathlib import Path

import prepare

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_varying_sigma"
METHODS = ("deterministic", "learned", "learned-star", "hybrid-star")


def run(command):
    print("[all] " + " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=ROOT, check=True)


def check_complete(report):
    if report["goals"] != 20 or set(report["methods"]) != set(METHODS):
        raise RuntimeError("unexpected varying-sigma report shape")
    incomplete = {method: row["observed"] for method, row in report["methods"].items()
                  if row["observed"] != report["goals"]}
    if incomplete:
        raise RuntimeError(f"incomplete method observations: {incomplete}")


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
    print(f"[all] combined {len(reports)} sigma cells", flush=True)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run_all.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another varying-sigma driver is active") from error
        run(["python3", EXPERIMENT / "prepare.py"])
        for sigma in prepare.SIGMAS:
            summary = EXPERIMENT / f"sigma{sigma}/summary.json"
            if summary.exists():
                check_complete(json.loads(summary.read_text()))
                print(f"[all] sigma{sigma} reused", flush=True)
            else:
                run(["python3", EXPERIMENT / "run.py", "--sigma", sigma,
                     "--phase", "all", "--wall-limit", "120"])
                check_complete(json.loads(summary.read_text()))
            combine()


if __name__ == "__main__":
    main()
