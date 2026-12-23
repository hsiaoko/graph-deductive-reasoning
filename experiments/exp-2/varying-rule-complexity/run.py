#!/usr/bin/env python3
"""Run the two-goal one-rule complexity pilot at a frozen graph scale."""

import argparse
import fcntl
import importlib.util
import json
import sys
from pathlib import Path

import prepare

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_varying_rule_complexity"
METHODS = ("deterministic", "no-evidence", "random", "learned", "learned-star", "hybrid")
WALL_LIMIT = 150


def load_base():
    path = ROOT / "experiments/exp-2/learned-star-overall/run.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("rule_complexity_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = load_base()
MODEL = ROOT / ".work_hdcv/exp2_scalability_star/scale02/model/relevance.meta"
STAR_MODEL = ROOT / ".work_hdcv/exp2_scalability_star/scale02/star/proof_star.meta"


def work_root(scale):
    return WORK / f"scale{round(scale * 10):02d}"


def agent_command(level, method, output, scale, seed=7):
    command = [
        BASE.BIN, "--mode", "agent-batch", "--engine", "cpu",
        "--search-direction", "forward", "--csr", prepare.CSRS[scale],
        "--rules", EXPERIMENT / "rules" / f"C{level}",
        "--tasks", EXPERIMENT / "goals/pilot.tsv", "--out", output,
        "--workers", "1", "--scorer", "null" if method == "no-evidence" else "exact",
        "--star-order", "goal",
        "--budget", "1000000000", "--wall-limit", str(WALL_LIMIT),
        "--max-candidates-per-rule", "0", "--fair-interval", "0",
        "--batch-size", "1", "--policy-seed", str(seed),
        "--hdc-seed", "42", "--hdc-dim", "64",
        "--alpha", "1", "--beta", "1", "--lambda", "0",
        "--diversity-weight", "0.1", "--branch-weight", "0.2",
        "--allow-mixed-graph-fingerprints",
    ]
    policy = {"random": "uniform-random", "hybrid": "selective-hybrid"}.get(
        method, "deterministic" if method in ("learned-star", "no-evidence") else method)
    command += ["--policy", policy]
    if method in ("learned", "hybrid"):
        command += ["--relevance-model", MODEL,
                    "--learned-handcrafted-weight", "0",
                    "--learned-relevance-weight", "1"]
    if method == "hybrid":
        command += ["--hybrid-evidence-max", "0.75",
                    "--hybrid-prediction-min", "0.65"]
    if method in ("learned-star", "hybrid"):
        command += ["--use-confidence", "--nu2", "0",
                    "--proof-star-model", STAR_MODEL,
                    "--proof-star-weight", "1", "--proof-star-min-cost", "0"]
    return command


def run_agent(level, method, scale, seed=7):
    output = work_root(scale) / f"C{level}" / method / f"seed{seed}"
    goals = BASE.read_goals(EXPERIMENT / "goals/pilot.tsv")
    command = agent_command(level, method, output, scale, seed)
    BASE.run_process(command, output, len(goals) * (WALL_LIMIT + 60) + 3600,
                     required="summary.yaml", allow_timeout=False)
    return output


def run_dep_only(level, scale):
    rows = []
    for goal in BASE.read_goals(EXPERIMENT / "goals/pilot.tsv"):
        output = work_root(scale) / f"C{level}" / "dep-only" / goal["goal_id"]
        command = [
            BASE.BIN, "--mode", "dep-only", "--csr", prepare.CSRS[scale],
            "--rules", EXPERIMENT / "rules" / f"C{level}",
            "--goal", goal["spec"], "--out", output, "--print", "0",
            "--max-rounds", "100", "--max-derivations", "1000000000",
            "--max-matches", "1000000000", "--no-matches",
        ]
        BASE.run_process(command, output, WALL_LIMIT + 3600,
                         required="summary.yaml", allow_timeout=False)
        summary = BASE.parse_summary(output / "summary.yaml")
        rows.append({"goal_id": goal["goal_id"],
                     "hit": summary.get("goal_hit") is True,
                     "wall": float(summary.get("wall_seconds", 0))})
    return {"goals": len(rows), "hits": sum(row["hit"] for row in rows),
            "wall_sum": sum(row["wall"] for row in rows), "rows": rows}


def collect_agent(level, method, scale):
    goals = BASE.read_goals(EXPERIMENT / "goals/pilot.tsv")
    rows = BASE.collect(work_root(scale) / f"C{level}" / method / "seed7", goals)
    return {**BASE.metrics(rows, len(goals)), "rows": rows}


def aggregate(scale):
    report = {"status": "pilot_only", "scale": scale,
              "csr": str(prepare.CSRS[scale]), "model_reused": str(MODEL),
              "star_model_reused": str(STAR_MODEL), "levels": {}}
    for level in prepare.LEVELS:
        cell = {}
        for method in METHODS:
            output = work_root(scale) / f"C{level}" / method / "seed7/summary.yaml"
            if output.exists():
                cell[method] = collect_agent(level, method, scale)
        dep_root = work_root(scale) / f"C{level}" / "dep-only"
        if dep_root.exists():
            rows = []
            for goal in BASE.read_goals(EXPERIMENT / "goals/pilot.tsv"):
                path = dep_root / goal["goal_id"] / "summary.yaml"
                if path.exists():
                    summary = BASE.parse_summary(path)
                    rows.append({"goal_id": goal["goal_id"],
                                 "hit": summary.get("goal_hit") is True,
                                 "wall": float(summary.get("wall_seconds", 0))})
            if rows:
                cell["dep-only"] = {
                    "goals": 2, "hits": sum(row["hit"] for row in rows),
                    "wall_sum": sum(row["wall"] for row in rows), "rows": rows}
        if cell:
            report["levels"][f"C{level}"] = cell
    report["ready_for_scale10"] = all(
        all(method in report["levels"].get(f"C{level}", {})
            and report["levels"][f"C{level}"][method]["hits"] == 2
            and report["levels"][f"C{level}"][method].get("caps", 0) == 0
            for method in METHODS)
        for level in prepare.LEVELS)
    BASE.atomic_json(work_root(scale) / "pilot_summary.json", report)
    lines = [f"Scale: {scale}", "",
             "| Level | Method | Hits | Derived | Evaluations | Exec wall s |",
             "|---|---|---:|---:|---:|---:|"]
    for level, cell in report["levels"].items():
        for method, row in cell.items():
            evaluations = (sum(item["evaluations"] for item in row["rows"])
                           if method != "dep-only" else None)
            lines.append(f"| {level} | {method} | {row['hits']}/{row['goals']} | "
                         f"{row.get('derived_sum', 'N/A')} | "
                         f"{evaluations if evaluations is not None else 'N/A'} | "
                         f"{row['wall_sum']:.6f} |")
    (work_root(scale) / "pilot_summary.md").write_text("\n".join(lines) + "\n")
    print(f"[aggregate] {work_root(scale) / 'pilot_summary.md'}", flush=True)


def require_scale02_validation():
    path = work_root(0.2) / "pilot_summary.json"
    if not path.exists():
        raise RuntimeError("run and validate the Scale 0.2 pilot before Scale 1.0")
    report = json.loads(path.read_text())
    if not report.get("ready_for_scale10"):
        raise RuntimeError("Scale 0.2 C0-C10 is incomplete or has missed/capped goals")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "pilot", "aggregate", "all"),
                        default="all")
    parser.add_argument("--levels", default=",".join(map(str, prepare.LEVELS)))
    parser.add_argument("--methods", default=",".join(METHODS + ("dep-only",)))
    parser.add_argument("--scale", type=float, choices=(0.2, 1.0), default=0.2)
    args = parser.parse_args()
    levels = tuple(int(value) for value in args.levels.split(","))
    if any(level not in prepare.LEVELS for level in levels):
        parser.error("complexity levels must be selected from C0 through C10")
    if len(set(levels)) != len(levels):
        parser.error("duplicate complexity level")
    methods = tuple(args.methods.split(","))
    if any(method not in METHODS + ("dep-only",) for method in methods):
        parser.error("unknown pilot method")
    if args.scale == 1.0 and args.phase in ("pilot", "all"):
        require_scale02_validation()
    if args.phase in ("prepare", "all"):
        prepare.main()
    root = work_root(args.scale)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "pilot.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("pilot already running at this scale; skipping duplicate invocation", flush=True)
        return
    try:
        if args.phase in ("pilot", "all"):
            for level in levels:
                for method in methods:
                    print(f"[pilot] scale={args.scale} C{level} {method}", flush=True)
                    if method == "dep-only":
                        run_dep_only(level, args.scale)
                    else:
                        run_agent(level, method, args.scale)
        if args.phase in ("aggregate", "all"):
            aggregate(args.scale)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
