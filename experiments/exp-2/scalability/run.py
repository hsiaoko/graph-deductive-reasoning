#!/usr/bin/env python3
"""Train and evaluate forward policies on the nested scalability graphs."""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import prepare

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_scalability"
RANDOM_SEEDS = (7, 13, 42)
HYBRID_WEIGHTS = (0.25, 0.5, 1.0, 2.0)
TEST_WALL = 120


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_goals(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_summary(path):
    values = {}
    for line in path.read_text().splitlines():
        if ":" not in line or line.startswith(" "):
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip('"')
        if value in ("true", "false"):
            values[key] = value == "false" if value == "false" else True
        else:
            try:
                values[key] = int(value)
            except ValueError:
                try:
                    values[key] = float(value)
                except ValueError:
                    values[key] = value
    return values


def run_process(command, log_path, timeout):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    record = {
        "command": command,
        "command_sha256": hashlib.sha256("\0".join(command).encode()).hexdigest(),
        "timeout_seconds": timeout,
    }
    try:
        with log_path.open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        record.update(status="completed", returncode=result.returncode,
                      external_timeout=False)
    except subprocess.TimeoutExpired:
        record.update(status="external_timeout", returncode=None,
                      external_timeout=True)
    record["wall_seconds"] = time.monotonic() - started
    return record


def scale_work(scale):
    return WORK / prepare.scale_name(scale)


def model_path(scale):
    return scale_work(scale) / "model.meta"


def agent_command(scale, method, tasks, output, seed=7, weight=None, rules=None):
    policy = "random" if method == "random" else "learned" if method in ("learned", "hybrid") else "deterministic"
    rule_root = prepare.RULES if rules is None else Path(rules)
    command = [
        str(ROOT / "build/bin/gar_reason"), "--mode", "agent-batch",
        "--engine", "cpu", "--search-direction", "forward",
        "--csr", str(prepare.csr_path(scale)),
        "--rules", str(rule_root), "--tasks", str(tasks),
        "--out", str(output), "--workers", "1", "--policy", policy,
        "--scorer", "exact", "--star-order", "goal",
        "--budget", "1000000000", "--wall-limit", str(TEST_WALL),
        "--max-candidates-per-rule", "10000000", "--fair-interval", "0",
        "--batch-size", "1", "--policy-seed", str(seed),
        "--hdc-seed", "42", "--hdc-dim", "64",
        "--alpha", "1", "--beta", "1", "--lambda", "0",
        "--diversity-weight", "0.1", "--branch-weight", "0.2",
    ]
    if method in ("learned", "hybrid"):
        command += ["--relevance-model", str(model_path(scale)),
                    "--learned-relevance-weight", "1",
                    "--learned-handcrafted-weight",
                    str(weight if method == "hybrid" else 0.0)]
    return command


def run_batch(scale, method, split, seed=7, weight=None):
    tasks = EXPERIMENT / "goals" / f"{split}.tsv"
    if split == "test":
        output = scale_work(scale) / "runs" / method / f"seed{seed}"
    elif split == "validation":
        output = scale_work(scale) / "validation" / f"hybrid_w{weight}"
    else:
        output = scale_work(scale) / split / method / f"seed{seed}"
    command = agent_command(scale, method, tasks, output, seed, weight)
    digest = hashlib.sha256("\0".join(command).encode()).hexdigest()
    record_path = output / "record.json"
    if record_path.exists() and (output / "summary.yaml").exists():
        record = json.loads(record_path.read_text())
        if record.get("command_sha256") == digest:
            return record
    count = len(read_goals(tasks))
    record = run_process(command, output / "run.log",
                         timeout=max(1800, count * (TEST_WALL + 30)))
    record.update(scale=scale, method=method, split=split, seed=seed,
                  weight=weight, run_dir=str(output))
    record["summary_present"] = (output / "summary.yaml").exists()
    atomic_json(record_path, record)
    print(f"[run] {prepare.scale_name(scale)}/{split}/{method}/seed{seed}: "
          f"{record['status']} wall={record['wall_seconds']:.1f}s", flush=True)
    if record["status"] != "completed" or record["returncode"] != 0:
        raise RuntimeError(f"agent batch failed; see {output / 'run.log'}")
    return record


def generate_traces(scale):
    root = scale_work(scale) / "training_core24"
    output = root / "run"
    trace_root = root / "traces"
    tasks = EXPERIMENT / "goals/teacher.tsv"
    command = agent_command(scale, "deterministic", tasks, output,
                            rules=prepare.DATASET / "rules/core24")
    command += ["--policy-trace-dir", str(trace_root),
                "--policy-trace-negatives", "64"]
    record_path = root / "record.json"
    if not record_path.exists() or len(list(trace_root.glob("*/policy_trace.json"))) != 40:
        record = run_process(command, root / "run.log", timeout=7200)
        atomic_json(record_path, record)
        if record["status"] != "completed" or record["returncode"] != 0:
            raise RuntimeError(f"trace generation failed; see {root / 'run.log'}")
    traces = list(trace_root.glob("*/policy_trace.json"))
    if len(traces) != 40:
        raise RuntimeError(f"expected 40 traces at {prepare.scale_name(scale)}, got {len(traces)}")
    return trace_root


def train(scale):
    model = model_path(scale)
    if model.exists():
        print(f"[train] {prepare.scale_name(scale)} model reused", flush=True)
        return
    traces = generate_traces(scale)
    command = [
        str(ROOT / "build/bin/gar_train_policy"),
        "--csr", str(prepare.csr_path(scale)), "--rules", str(prepare.RULES),
        "--traces", str(traces),
        "--test-goals", str(EXPERIMENT / "goals/test.tsv"),
        "--validation-goals", str(EXPERIMENT / "goals/validation.tsv"),
        "--out", str(model), "--hdc-dim", "64", "--hdc-seed", "42",
        "--hidden", "32", "--label", "binary", "--ranking",
    ]
    record = run_process(command, scale_work(scale) / "model_train.log", timeout=3600)
    atomic_json(scale_work(scale) / "model_train_record.json", record)
    if record["status"] != "completed" or record["returncode"] != 0 or not model.exists():
        raise RuntimeError(f"model training failed at {prepare.scale_name(scale)}")
    print(f"[train] {prepare.scale_name(scale)} model ready", flush=True)


def task_rows(output, goals):
    rows = {}
    for goal in goals:
        path = output / goal["goal_id"] / "summary.yaml"
        if path.exists():
            row = parse_summary(path)
            row.update(family=goal["family"], depth=int(goal["round"]))
            rows[goal["goal_id"]] = row
    return rows


def panel(output, goals):
    rows = task_rows(output, goals)
    observed = [rows[goal["goal_id"]] for goal in goals if goal["goal_id"] in rows]
    return {
        "observed": len(observed),
        "hits": sum(row.get("goal_derived") is True for row in observed),
        "wall_sum": sum(float(row.get("wall_seconds", 0)) for row in observed),
        "derived_sum": sum(int(row.get("derived", 0)) for row in observed),
        "rows": rows,
    }


def validate(scale):
    selection_path = scale_work(scale) / "selection.json"
    if selection_path.exists():
        return json.loads(selection_path.read_text())["selected_weight"]
    goals = read_goals(EXPERIMENT / "goals/validation.tsv")
    table = []
    for weight in HYBRID_WEIGHTS:
        output = scale_work(scale) / "validation" / f"hybrid_w{weight}"
        run_batch(scale, "hybrid", "validation", weight=weight)
        values = panel(output, goals)
        table.append({"weight": weight, **{key: values[key] for key in
                     ("observed", "hits", "wall_sum", "derived_sum")}})
    eligible = [row for row in table if row["observed"] == len(goals) and row["hits"] > 0]
    if not eligible:
        raise RuntimeError(f"no usable Hybrid validation result at {prepare.scale_name(scale)}")
    selected = min(eligible, key=lambda row: (-row["hits"], row["wall_sum"], row["derived_sum"]))
    atomic_json(selection_path, {"selected_weight": selected["weight"], "validation": table})
    print(f"[validate] {prepare.scale_name(scale)} weight={selected['weight']}", flush=True)
    return selected["weight"]


def smoke(scale):
    train(scale)
    for method in ("deterministic", "random", "learned", "hybrid"):
        run_batch(scale, method, "smoke", weight=1.0 if method == "hybrid" else None)


def main_matrix(scale):
    train(scale)
    weight = validate(scale)
    for method in ("deterministic", "random", "learned", "hybrid"):
        seeds = RANDOM_SEEDS if method == "random" else (7,)
        for seed in seeds:
            run_batch(scale, method, "test", seed=seed,
                      weight=weight if method == "hybrid" else None)


def dep_only(scale):
    weight_root = scale_work(scale) / "dep_only"
    for goal in read_goals(EXPERIMENT / "goals/dep_only.tsv"):
        output = weight_root / goal["goal_id"]
        record_path = output / "record.json"
        if record_path.exists() and (output / "summary.yaml").exists():
            continue
        command = [
            str(ROOT / "build/bin/gar_reason"), "--mode", "dep-only",
            "--engine", "cpu", "--csr", str(prepare.csr_path(scale)),
            "--rules", str(prepare.RULES), "--goal", goal["spec"],
            "--out", str(output), "--print", "0", "--max-rounds", "100",
            "--max-derivations", "1000000000", "--max-matches", "1000000000",
        ]
        record = run_process(command, output / "run.log", timeout=3600)
        record.update(scale=scale, goal_id=goal["goal_id"], run_dir=str(output))
        record["summary_present"] = (output / "summary.yaml").exists()
        atomic_json(record_path, record)
        print(f"[dep] {prepare.scale_name(scale)}/{goal['goal_id']}: "
              f"{record['status']}", flush=True)


def aggregate_agent(scale):
    goals = read_goals(EXPERIMENT / "goals/test.tsv")
    selection = json.loads((scale_work(scale) / "selection.json").read_text())
    methods = {}
    for method in ("deterministic", "random", "learned", "hybrid"):
        seeds = RANDOM_SEEDS if method == "random" else (7,)
        outputs = [scale_work(scale) / "runs" / method / f"seed{seed}" for seed in seeds]
        rows = []
        for goal in goals:
            seed_rows = [task_rows(output, goals).get(goal["goal_id"]) for output in outputs]
            if any(row is None for row in seed_rows):
                rows.append({"goal_id": goal["goal_id"], "family": goal["family"],
                             "observed": False, "hit": False})
                continue
            hit = all(row.get("goal_derived") is True for row in seed_rows)
            rows.append({
                "goal_id": goal["goal_id"], "family": goal["family"],
                "depth": int(goal["round"]), "observed": True, "hit": hit,
                "wall": statistics.median(float(row.get("wall_seconds", 0)) for row in seed_rows),
                "derived": statistics.median(int(row.get("derived", 0)) for row in seed_rows),
                "caps": max(int(row.get("candidate_caps", 0)) for row in seed_rows),
            })
        observed = [row for row in rows if row["observed"]]
        hits = sum(row["hit"] for row in rows)
        methods[method] = {
            "status": "COMPLETE" if len(observed) == len(goals) else "INCOMPLETE",
            "hits": hits, "goals": len(goals), "hit_rate": hits / len(goals),
            "eligible_efficiency": hits == len(goals),
            "wall_sum": sum(row.get("wall", 0) for row in observed),
            "wall_median": statistics.median(row.get("wall", 0) for row in observed) if observed else None,
            "derived_sum": sum(row.get("derived", 0) for row in observed),
            "caps": sum(row.get("caps", 0) for row in observed),
            "hybrid_weight": selection["selected_weight"] if method == "hybrid" else None,
            "rows": rows,
        }
    comparisons = {}
    for left, right in (("learned", "deterministic"), ("hybrid", "deterministic"),
                        ("hybrid", "learned")):
        left_rows = {row["goal_id"]: row for row in methods[left]["rows"]}
        right_rows = {row["goal_id"]: row for row in methods[right]["rows"]}
        pairs = [(left_rows[key], right_rows[key]) for key in left_rows
                 if left_rows[key].get("hit") and right_rows[key].get("hit")]
        comparisons[f"{left}_faster_than_{right}"] = sum(
            left["wall"] < right["wall"] for left, right in pairs)
        comparisons[f"{left}_fewer_derived_than_{right}"] = sum(
            left["derived"] < right["derived"] for left, right in pairs)
    return {"methods": methods, "comparisons": comparisons}


def aggregate_dep(scale):
    rows = []
    for goal in read_goals(EXPERIMENT / "goals/dep_only.tsv"):
        output = scale_work(scale) / "dep_only" / goal["goal_id"]
        record_path = output / "record.json"
        if not record_path.exists():
            continue
        record = json.loads(record_path.read_text())
        summary = parse_summary(output / "summary.yaml") if (output / "summary.yaml").exists() else {}
        hit = False
        closure = output / "closure_edges.tsv"
        if summary.get("fixpoint") is True and closure.exists():
            with closure.open() as handle:
                next(handle, None)
                for line in handle:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) >= 3 and f"{fields[1]}({fields[0]},{fields[2]})" == goal["spec"]:
                        hit = True
                        break
        rows.append({"goal_id": goal["goal_id"], "hit": hit,
                     "wall": record["wall_seconds"],
                     "derived": summary.get("derived_total", 0),
                     "status": record["status"]})
    return {"goals": len(rows), "hits": sum(row["hit"] for row in rows),
            "wall_sum": sum(row["wall"] for row in rows),
            "derived_sum": sum(row["derived"] for row in rows), "rows": rows}


def aggregate(scales):
    report = {"scales": {}}
    for scale in scales:
        report["scales"][prepare.scale_name(scale)] = {
            "scale": scale,
            "input_edges": (1_000_000_000 if scale == 1.0 else
                            json.loads((prepare.scale_root(scale) / "sample.json").read_text())["input_edges"]),
            "agent": aggregate_agent(scale),
            "dep_only": aggregate_dep(scale),
        }
    atomic_json(WORK / "summary.json", report)
    atomic_json(EXPERIMENT / "summary.json", report)
    lines = [
        "# Forward scalability comparison", "",
        "Random is the per-goal median of three seeds. Efficiency ranking requires 24/24 hits.", "",
        "| Scale | Input edges | Method | Hits | Wall sum s | Wall median s | Derived |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for name, values in report["scales"].items():
        for method, row in values["agent"]["methods"].items():
            lines.append(f"| {values['scale']} | {values['input_edges']} | {method} | "
                         f"{row['hits']}/24 | {row['wall_sum']:.3f} | "
                         f"{row['wall_median']:.3f} | {row['derived_sum']:.0f} |")
    (WORK / "summary.md").write_text("\n".join(lines) + "\n")
    (EXPERIMENT / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "train", "validate", "main",
                                             "dep", "aggregate", "all"), default="all")
    parser.add_argument("--scales")
    args = parser.parse_args()
    scales = prepare.parse_scales(args.scales)
    prepare.prepare_metadata()
    if args.phase == "aggregate":
        aggregate(scales)
        return
    for scale in scales:
        if args.phase in ("smoke", "all"):
            smoke(scale)
        if args.phase in ("train", "all"):
            train(scale)
        if args.phase in ("validate", "all"):
            train(scale)
            validate(scale)
        if args.phase in ("main", "all"):
            main_matrix(scale)
        if args.phase in ("dep", "all"):
            dep_only(scale)
    if args.phase == "all":
        aggregate(scales)


if __name__ == "__main__":
    main()
