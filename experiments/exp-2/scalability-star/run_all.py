#!/usr/bin/env python3
"""Run every scalability-star scale sequentially with frozen scale02 assets."""

import fcntl
import json
import shutil
import subprocess
import time
from pathlib import Path

import prepare

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_scalability_star"
METHODS = ("deterministic", "random", "learned", "learned-star", "hybrid-star")


def run(command):
    print("[all] " + " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=ROOT, check=True)


def combine():
    reports = []
    for scale in prepare.GRAPH.SCALES:
        path = EXPERIMENT / prepare.GRAPH.scale_name(scale) / "summary.json"
        if path.exists():
            reports.append(json.loads(path.read_text()))
    lines = ["| Scale | Method | Hits | Derived | Exec wall s | Panel wall s | Sound |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for report in reports:
        for method, row in report["methods"].items():
            eligible = row["eligible_efficiency"]
            derived = str(row["derived_sum"]) if eligible else "—"
            wall = f"{row['wall_sum']:.6f}" if eligible else "—"
            panel_wall = row["panel_end_to_end_wall"]
            panel = f"{panel_wall:.6f}" if eligible and panel_wall is not None else "—"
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
    print(f"[all] combined {len(reports)} scales", flush=True)


def check_complete(report):
    if report["goals"] != 20 or set(report["methods"]) != set(METHODS):
        raise RuntimeError("unexpected scalability-star report shape")
    incomplete = {method: row["observed"] for method, row in report["methods"].items()
                  if row["observed"] != report["goals"]}
    if incomplete:
        raise RuntimeError(f"incomplete method observations: {incomplete}")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run_all.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another scalability-star run-all driver is active") from error
        run(["python3", ROOT / "experiments/exp-2/scalability-star/prepare.py",
             "--phase", "metadata"])
        while subprocess.run(["tmux", "has-session", "-t",
                              "garagent_scalability_star_02"],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL).returncode == 0:
            print("[all] waiting for scale02", flush=True)
            time.sleep(60)
        base_summary = EXPERIMENT / "scale02/summary.json"
        if not base_summary.exists():
            raise RuntimeError("scale02 ended without a summary; inspect its driver log")
        check_complete(json.loads(base_summary.read_text()))
        combine()
        for scale in prepare.GRAPH.SCALES[1:]:
            name = prepare.GRAPH.scale_name(scale)
            summary = EXPERIMENT / name / "summary.json"
            csr = prepare.csr_path(scale)
            owned = (prepare.GRAPH.scale_root(scale) /
                     "scalability_star_csr_v2.owned")
            if summary.exists():
                check_complete(json.loads(summary.read_text()))
                print(f"[all] {name} reused", flush=True)
            else:
                sample = prepare.GRAPH.scale_root(scale) / "sample.json"
                if scale != 1.0 and not sample.exists():
                    prepare.GRAPH.sample((scale,))
                if scale != 1.0 and not csr.exists():
                    owned.write_text("created by scalability-star run_all.py\n")
                run(["python3", ROOT / "experiments/exp-2/scalability-star/rebuild_csr.py",
                     "--scale", scale])
                run(["python3", ROOT / "experiments/exp-2/scalability-star/run.py",
                     "--scale", scale, "--phase", "all", "--wall-limit", "120"])
                check_complete(json.loads(summary.read_text()))
                shutil.copyfile(csr / "verification.json",
                                WORK / name / "csr_verification.json")
                combine()
            if scale != 1.0 and owned.exists() and csr.exists():
                shutil.rmtree(csr)
                owned.unlink()
                print(f"[all] removed generated {csr} after verified aggregation",
                      flush=True)
        combine()


if __name__ == "__main__":
    main()
