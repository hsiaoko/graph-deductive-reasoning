#!/usr/bin/env python3
"""Run the nested-rule sigma matrix on the full synthetic graph."""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXPERIMENT = ROOT / "experiments/overall-performance/synth_100m_1b/sigma"
DATASET = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc")
CSR = DATASET / "immutable_csr"
WORK = ROOT / ".work_hdcv/synth_sigma"
SIGMAS = (10, 50, 100, 150, 200)
METHODS = (
    "Deterministic",
    "Random",
    "Learned",
    "AdaDeduce",
    "DG-only",
    "HDC-DG64",
    "Null-Agent",
    "Backward-DG",
)
RANDOM_SEEDS = (7, 13, 42)
MODEL = WORK / "model.meta"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_goals(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_goals(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def run_process(command, log_path, timeout):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    record = {
        "command": command,
        "command_sha256": hashlib.sha256("\0".join(command).encode()).hexdigest(),
        "timeout_seconds": timeout,
    }
    try:
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        record.update(status="completed", returncode=result.returncode, external_timeout=False)
    except subprocess.TimeoutExpired:
        record.update(status="external_timeout", returncode=None, external_timeout=True)
    record["wall_seconds"] = time.monotonic() - started
    return record


def prepare():
    if not (CSR / "meta.yaml").exists():
        raise RuntimeError("full ImmutableCSR is not ready")
    if not (CSR / "vertex_attr/meta.yaml").exists():
        raise RuntimeError("full vertex attributes are not ready")
    source_rules = DATASET / "rules/all"
    source_ids = sorted(path.name for path in source_rules.iterdir() if path.is_dir())
    if len(source_ids) != 200:
        raise RuntimeError(f"expected 200 source rules, found {len(source_ids)}")
    core = {f"fw_base_{i}" for i in range(8)}
    core |= {f"fw_recursive_{i}" for i in range(8)}
    core |= {f"sim_jaccard_{i}" for i in range(4)}
    core |= {f"mixed_{i}" for i in range(4)}
    sigma10 = [f"fw_base_{i}" for i in range(8)] + ["sim_jaccard_0", "mixed_0"]
    expansions = sorted(
        (rule_id for rule_id in source_ids if rule_id not in core),
        key=lambda rule_id: (
            0 if rule_id.startswith("fw_") else 1 if rule_id.startswith("sim_") else 2,
            int(rule_id.rsplit("_", 1)[1]),
            rule_id,
        ),
    )
    manifest = {"sigma": {}}
    for sigma in SIGMAS:
        if sigma == 10:
            selected = sigma10
        elif sigma == 200:
            selected = source_ids
        else:
            selected = sorted(core) + expansions[: sigma - len(core)]
        if len(selected) != sigma or len(set(selected)) != sigma:
            raise AssertionError(f"invalid sigma {sigma} selection")
        destination = EXPERIMENT / f"rules/sigma{sigma}"
        destination.mkdir(parents=True, exist_ok=True)
        for rule_id in selected:
            target = destination / rule_id
            if not target.exists():
                shutil.copytree(source_rules / rule_id, target)
        actual = sorted(path.name for path in destination.iterdir() if path.is_dir())
        if actual != sorted(selected):
            raise RuntimeError(f"frozen sigma directory differs: {destination}")
        digest = hashlib.sha256()
        for rule_id in sorted(selected):
            for path in sorted((destination / rule_id).iterdir()):
                digest.update(rule_id.encode())
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
        manifest["sigma"][str(sigma)] = {
            "count": sigma,
            "path": str(destination),
            "sha256": digest.hexdigest(),
            "rule_ids": selected,
        }
    atomic_json(EXPERIMENT / "frozen_rules.json", manifest)

    test_goals = read_goals(DATASET / "goals/test.tsv")
    if len(test_goals) != 64:
        raise RuntimeError("expected 64 test goals")
    write_goals(EXPERIMENT / "goals/test.tsv", test_goals)
    dep_ids = {"fw_0_1_3", "fw_0_8_15", "sim_0_15", "mixed_0_3"}
    dep_goals = [row for row in test_goals if row["goal_id"] in dep_ids]
    if len(dep_goals) != 4:
        raise RuntimeError(f"DepOnly goal selection failed: {[row['goal_id'] for row in dep_goals]}")
    write_goals(EXPERIMENT / "goals/dep_only.tsv", dep_goals)
    write_goals(EXPERIMENT / "goals/smoke.tsv", [dep_goals[0], dep_goals[2]])

    trace_ids = {
        "fw_0_1_0", "fw_1_1_0", "fw_2_8_12", "fw_3_8_12",
        "sim_0_0", "sim_1_0", "mixed_0_0", "mixed_1_0",
    }
    train_goals = read_goals(DATASET / "goals/train.tsv")
    trace_goals = [row for row in train_goals if row["goal_id"] in trace_ids]
    if len(trace_goals) != 8:
        raise RuntimeError("trace goal selection failed")
    write_goals(EXPERIMENT / "goals/training_traces.tsv", trace_goals)
    shutil.copyfile(DATASET / "goals/validation.tsv", EXPERIMENT / "goals/validation.tsv")
    print("[sigma] frozen rules and goal panels", flush=True)


def agent_command(sigma, method, seed, tasks, output):
    direction = "hybrid" if method == "AdaDeduce" else "backward" if method == "Backward-DG" else "forward"
    policy = {"Random": "random", "Learned": "learned"}.get(method, "deterministic")
    scorer = "hdc" if method == "HDC-DG64" else "null" if method == "Null-Agent" else "exact"
    beta = 0 if method in ("DG-only", "Backward-DG", "Null-Agent") else 1
    command = [
        str(ROOT / "build/bin/gar_reason_debug"),
        "--mode", "agent-batch",
        "--engine", "cpu",
        "--search-direction", direction,
        "--csr", str(CSR),
        "--rules", str(EXPERIMENT / f"rules/sigma{sigma}"),
        "--tasks", str(tasks),
        "--out", str(output),
        "--workers", "1",
        "--policy", policy,
        "--scorer", scorer,
        "--star-order", "goal",
        "--budget", "1000000000",
        "--wall-limit", "30",
        "--max-candidates-per-rule", "10000000",
        "--fair-interval", "0",
        "--batch-size", "1",
        "--policy-seed", str(seed),
        "--hdc-seed", "42",
        "--hdc-dim", "64",
        "--alpha", "1",
        "--beta", str(beta),
        "--lambda", "0",
        "--backward-max-calls", "1000000",
    ]
    if method == "Learned":
        command += ["--relevance-model", str(MODEL)]
    return command


def run_agent(sigma, method, seed, tasks):
    root = WORK / ("smoke_runs" if tasks.stem == "smoke" else "runs")
    output = root / f"sigma{sigma}" / method / f"seed{seed}"
    record_path = output / "record.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record.get("summary_present"):
            return
    if method == "Learned" and not MODEL.exists():
        atomic_json(record_path, {"status": "N/A", "error": "learned_unavailable"})
        return
    output.mkdir(parents=True, exist_ok=True)
    command = agent_command(sigma, method, seed, tasks, output)
    count = len(read_goals(tasks))
    record = run_process(command, output / "run.log", timeout=max(1800, count * 120))
    record.update(sigma=sigma, method=method, seed=seed, tasks=str(tasks), run_dir=str(output))
    record["summary_present"] = (output / "summary.yaml").exists()
    atomic_json(record_path, record)
    print(f"[sigma] {sigma}/{method}/seed{seed}: {record['status']} wall={record['wall_seconds']:.2f}", flush=True)


def smoke():
    tasks = EXPERIMENT / "goals/smoke.tsv"
    for method in ("Deterministic", "AdaDeduce", "HDC-DG64", "Backward-DG"):
        run_agent(50, method, 7, tasks)


def train():
    trace_root = WORK / "traces"
    trace_root.mkdir(parents=True, exist_ok=True)
    for goal in read_goals(EXPERIMENT / "goals/training_traces.tsv"):
        output = trace_root / goal["goal_id"]
        summary = output / "summary.yaml"
        if summary.exists():
            continue
        output.mkdir(parents=True, exist_ok=True)
        command = [
            str(ROOT / "build/bin/gar_reason_debug"),
            "--mode", "agent", "--engine", "cpu", "--search-direction", "forward",
            "--csr", str(CSR), "--rules", str(EXPERIMENT / "rules/sigma200"),
            "--goal", goal["spec"], "--out", str(output),
            "--policy", "deterministic", "--scorer", "exact", "--star-order", "goal",
            "--budget", "1000000000", "--wall-limit", "60",
            "--max-candidates-per-rule", "10000000", "--batch-size", "1",
            "--policy-seed", "7", "--hdc-dim", "64", "--hdc-seed", "42",
            "--alpha", "1", "--beta", "1", "--lambda", "0",
            "--policy-trace", str(output / "policy_trace.json"),
            "--policy-trace-negatives", "64", "--print", "0",
        ]
        record = run_process(command, output / "run.log", timeout=900)
        atomic_json(output / "trace_record.json", record)
        print(f"[sigma] trace {goal['goal_id']}: {record['status']}", flush=True)
    if MODEL.exists():
        return
    successful = [
        path.parent
        for path in trace_root.glob("*/policy_trace.json")
        if (path.parent / "summary.yaml").exists()
        and "goal_derived: true" in (path.parent / "summary.yaml").read_text()
    ]
    if not successful:
        print("[sigma] learned_unavailable: no successful traces", flush=True)
        return
    command = [
        str(ROOT / "build/bin/gar_train_policy"),
        "--csr", str(CSR), "--rules", str(EXPERIMENT / "rules/sigma200"),
        "--traces", str(trace_root),
        "--test-goals", str(EXPERIMENT / "goals/test.tsv"),
        "--validation-goals", str(EXPERIMENT / "goals/validation.tsv"),
        "--out", str(MODEL), "--hdc-dim", "64", "--hdc-seed", "42",
        "--hidden", "32",
    ]
    record = run_process(command, WORK / "model_train.log", timeout=1800)
    atomic_json(WORK / "model_train_record.json", record)


def main_matrix():
    tasks = EXPERIMENT / "goals/test.tsv"
    for sigma in SIGMAS:
        for method in METHODS:
            seeds = RANDOM_SEEDS if method == "Random" else (7,)
            for seed in seeds:
                run_agent(sigma, method, seed, tasks)


def dep_only():
    for sigma in SIGMAS:
        for goal in read_goals(EXPERIMENT / "goals/dep_only.tsv"):
            output = WORK / "dep_only" / f"sigma{sigma}" / goal["goal_id"]
            record_path = output / "record.json"
            if record_path.exists():
                record = json.loads(record_path.read_text())
                if record.get("summary_present"):
                    continue
            output.mkdir(parents=True, exist_ok=True)
            command = [
                str(ROOT / "build/bin/gar_reason_debug"),
                "--mode", "dep-only", "--engine", "cpu", "--csr", str(CSR),
                "--rules", str(EXPERIMENT / f"rules/sigma{sigma}"),
                "--goal", goal["spec"], "--out", str(output), "--print", "0",
                "--max-rounds", "100", "--max-derivations", "1000000000",
                "--max-matches", "1000000000",
            ]
            record = run_process(command, output / "run.log", timeout=3600)
            record.update(sigma=sigma, goal_id=goal["goal_id"], run_dir=str(output))
            record["summary_present"] = (output / "summary.yaml").exists()
            atomic_json(record_path, record)
            print(f"[sigma] DepOnly {sigma}/{goal['goal_id']}: {record['status']}", flush=True)


def parse_summary(path):
    values = {}
    for line in path.read_text().splitlines():
        if ":" not in line or line.startswith(" "):
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip('"')
        if value in ("true", "false"):
            values[key] = value == "true"
        else:
            try:
                values[key] = int(value)
            except ValueError:
                try:
                    values[key] = float(value)
                except ValueError:
                    values[key] = value
    return values


def task_rows(output, tasks):
    rows = {}
    for goal in read_goals(tasks):
        path = output / goal["goal_id"] / "summary.yaml"
        if not path.exists():
            continue
        summary = parse_summary(path)
        summary["family"] = goal["family"]
        summary["depth"] = int(goal["round"])
        rows[goal["goal_id"]] = summary
    return rows


def aggregate_agent():
    tasks = EXPERIMENT / "goals/test.tsv"
    goals = read_goals(tasks)
    report = {"methods": {}, "missing": []}
    for sigma in SIGMAS:
        for method in METHODS:
            seeds = RANDOM_SEEDS if method == "Random" else (7,)
            per_goal = []
            batch_walls = []
            for goal in goals:
                seed_rows = []
                for seed in seeds:
                    output = WORK / "runs" / f"sigma{sigma}" / method / f"seed{seed}"
                    record_path = output / "record.json"
                    if not record_path.exists():
                        continue
                    record = json.loads(record_path.read_text())
                    if record.get("status") == "completed":
                        batch_walls.append(record["wall_seconds"])
                    rows = task_rows(output, tasks)
                    if goal["goal_id"] in rows:
                        seed_rows.append(rows[goal["goal_id"]])
                if len(seed_rows) != len(seeds):
                    per_goal.append({
                        "goal_id": goal["goal_id"], "family": goal["family"],
                        "hit": False, "observed": False,
                    })
                    continue
                if method == "Random":
                    hit = all(row.get("goal_derived") is True for row in seed_rows)
                    wall = statistics.median(float(row.get("wall_seconds", 0)) for row in seed_rows)
                    derived = statistics.median(float(row.get("derived", 0)) for row in seed_rows)
                    caps = max(int(row.get("candidate_caps", 0)) for row in seed_rows)
                else:
                    row = seed_rows[0]
                    hit = row.get("goal_derived") is True
                    wall = float(row.get("wall_seconds", 0))
                    derived = float(row.get("derived", 0))
                    caps = int(row.get("candidate_caps", 0))
                per_goal.append({
                    "goal_id": goal["goal_id"], "family": goal["family"],
                    "hit": hit, "wall": wall, "derived": derived, "caps": caps,
                    "observed": True,
                })
            key = f"sigma{sigma}/{method}"
            if method == "Learned" and not MODEL.exists():
                report["methods"][key] = {"status": "N/A", "error": "learned_unavailable"}
                continue
            hits = sum(row["hit"] for row in per_goal)
            walls = [row.get("wall", 0) for row in per_goal]
            report["methods"][key] = {
                "status": "COMPLETE" if sum(row.get("observed", False) for row in per_goal) == 64 else "INCOMPLETE",
                "hits": hits,
                "hit_rate": hits / 64,
                "wall_sum": sum(walls),
                "wall_median": statistics.median(walls),
                "derived_sum": sum(row.get("derived", 0) for row in per_goal),
                "caps": sum(row.get("caps", 0) for row in per_goal),
                "batch_wall_sum": sum(batch_walls) / len(goals),
                "families": {
                    family: {
                        "goals": sum(row["family"] == family for row in per_goal),
                        "hits": sum(row["hit"] and row["family"] == family for row in per_goal),
                        "derived": sum(row.get("derived", 0) for row in per_goal if row["family"] == family),
                        "wall_sum": sum(row.get("wall", 0) for row in per_goal if row["family"] == family),
                    }
                    for family in ("forward", "similarity", "mixed")
                },
                "rows": per_goal,
            }
    return report


def aggregate_dep():
    report = {}
    for sigma in SIGMAS:
        rows = []
        for goal in read_goals(EXPERIMENT / "goals/dep_only.tsv"):
            output = WORK / "dep_only" / f"sigma{sigma}" / goal["goal_id"]
            record_path = output / "record.json"
            if not record_path.exists():
                continue
            record = json.loads(record_path.read_text())
            summary_path = output / "summary.yaml"
            summary = parse_summary(summary_path) if summary_path.exists() else {}
            hit = False
            if summary.get("fixpoint") is True and (output / "closure_edges.tsv").exists():
                with (output / "closure_edges.tsv").open() as handle:
                    next(handle, None)
                    for line in handle:
                        fields = line.rstrip("\n").split("\t")
                        if len(fields) >= 3 and f"{fields[1]}({fields[0]},{fields[2]})" == goal["spec"]:
                            hit = True
                            break
            rows.append({
                "goal_id": goal["goal_id"], "family": goal["family"],
                "hit": hit, "wall": record["wall_seconds"],
                "derived": summary.get("derived_total", 0),
                "fixpoint": summary.get("fixpoint") is True,
                "external_timeout": record["external_timeout"],
            })
        report[f"sigma{sigma}"] = {
            "goals": len(rows), "hits": sum(row["hit"] for row in rows),
            "wall_sum": sum(row["wall"] for row in rows),
            "derived_sum": sum(row["derived"] for row in rows), "rows": rows,
        }
    return report


def aggregate():
    report = {"agent": aggregate_agent(), "dep_only": aggregate_dep()}
    for path in (WORK / "summary.json", EXPERIMENT / "summary.json"):
        atomic_json(path, report)
    lines = [
        "# Synthetic sigma comparison",
        "",
        "All agent cells have 64 test goals. Random uses the per-goal median across seeds 7, 13, and 42.",
        "",
        "| Sigma | Method | Hits | Hit rate | Wall sum s | Wall median s | Derived | Caps |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sigma in SIGMAS:
        for method in METHODS:
            values = report["agent"]["methods"][f"sigma{sigma}/{method}"]
            if values.get("status") == "N/A":
                lines.append(f"| {sigma} | {method} | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            lines.append(
                f"| {sigma} | {method} | {values['hits']}/64 | {values['hit_rate']:.3f} | "
                f"{values['wall_sum']:.3f} | {values['wall_median']:.3f} | "
                f"{values['derived_sum']:.0f} | {values['caps']} |"
            )
    lines += [
        "",
        "Wall is per-goal execution time inside agent-batch. Batch wall also includes graph loading and is retained in summary.json.",
        "",
        "## DepOnly full goal-cone closure",
        "",
        "| Sigma | Hits | Goals | Wall sum s | Derived |",
        "|---:|---:|---:|---:|---:|",
    ]
    for sigma in SIGMAS:
        values = report["dep_only"][f"sigma{sigma}"]
        lines.append(
            f"| {sigma} | {values['hits']} | {values['goals']} | "
            f"{values['wall_sum']:.3f} | {values['derived_sum']} |"
        )
    for path in (WORK / "summary.md", EXPERIMENT / "summary.md"):
        path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("prepare", "smoke", "train", "main", "dep", "aggregate", "all"),
        default="all",
    )
    args = parser.parse_args()
    prepare()
    if args.phase == "prepare":
        return
    if args.phase in ("smoke", "all"):
        smoke()
    if args.phase in ("train", "all"):
        train()
    if args.phase in ("main", "all"):
        main_matrix()
    if args.phase in ("dep", "all"):
        dep_only()
    if args.phase in ("aggregate", "all"):
        aggregate()


if __name__ == "__main__":
    main()
