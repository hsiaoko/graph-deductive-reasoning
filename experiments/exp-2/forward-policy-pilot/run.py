#!/usr/bin/env python3
"""Run the complementary forward-policy pilot."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
DATASET = ROOT / ".work_hdcv/synth_100m_1b_hdc/pilot_v10/friendly/dataset"
CSR = DATASET / "immutable_csr"
RULES = ROOT / "experiments/exp-2/scalability/rules60"
TEACHER_RULES = DATASET / "rules/all"
WORK = ROOT / ".work_hdcv/exp2_forward_policy_pilot"
MODEL = WORK / "model.meta"
WALL_LIMIT = 60
TEACHERS = (("deterministic", 7), ("random", 7),
            ("uniform-random", 13), ("uniform-random", 42))
HYBRID_GRID = tuple((evidence, prediction)
                    for evidence in (0.25, 0.5, 0.75, 1.0)
                    for prediction in (0.55, 0.65, 0.75))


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


def tagged(rows, indices, regime):
    result = []
    for goal_id in indices:
        row = dict(rows[goal_id])
        row["regime"] = regime
        result.append(row)
    return result


def prepare():
    rows = {}
    for split in ("train", "validation", "test"):
        for row in read_goals(DATASET / "goals" / f"{split}.tsv"):
            rows[row["goal_id"]] = row
    train = (tagged(rows, [f"fw_{f}_{depth}_{index}" for f in range(8)
                           for depth, index in ((1, 0), (2, 4))], "symbolic")
             + tagged(rows, [f"sim_{f}_{i}" for f in range(4)
                             for i in (0, 4, 8, 12)], "learning")
             + tagged(rows, [f"mixed_{f}_{i}" for f in range(4)
                             for i in (0, 1)], "mixed"))
    validation = (tagged(rows, [f"fw_{f}_1_2" if f % 2 == 0 else f"fw_{f}_2_6"
                                for f in range(8)], "symbolic")
                  + tagged(rows, [f"sim_{f}_{i}" for f in range(4)
                                  for i in (10, 14)], "learning")
                  + tagged(rows, [f"mixed_{f}_{i}" for f in range(4)
                                  for i in (2, 6)], "mixed"))
    test = (tagged(rows, [f"fw_{f}_1_3" if f % 2 == 0 else f"fw_{f}_2_7"
                          for f in range(8)], "symbolic")
            + tagged(rows, [f"sim_{f}_{i}" for f in range(4)
                            for i in (11, 15)], "learning")
            + tagged(rows, [f"mixed_{f}_{i}" for f in range(4)
                            for i in (3, 7)], "mixed"))
    for name, panel in (("train", train), ("validation", validation), ("test", test)):
        write_goals(EXPERIMENT / "goals" / f"{name}.tsv", panel)
    write_goals(EXPERIMENT / "goals/teacher.tsv", train + validation)
    smoke = [dict(rows[goal_id], regime=regime) for goal_id, regime in
             (("fw_0_1_0", "symbolic"), ("sim_0_8", "learning"),
              ("mixed_0_0", "mixed"))]
    write_goals(EXPERIMENT / "goals/smoke.tsv", smoke)
    print("[pilot] 40 train, 24 validation, 24 test goals", flush=True)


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


def run_process(command, log_path, timeout):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        with log_path.open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        record = {"status": "completed", "returncode": result.returncode,
                  "external_timeout": False}
    except subprocess.TimeoutExpired:
        record = {"status": "external_timeout", "returncode": None,
                  "external_timeout": True}
    record.update(command=command,
                  command_sha256=hashlib.sha256("\0".join(command).encode()).hexdigest(),
                  wall_seconds=time.monotonic() - started)
    return record


def agent_command(method, tasks, output, seed=7, rules=RULES,
                  evidence_max=0.75, prediction_min=0.65):
    command = [
        str(ROOT / "build/bin/gar_reason"), "--mode", "agent-batch",
        "--engine", "cpu", "--search-direction", "forward",
        "--csr", str(CSR), "--rules", str(rules), "--tasks", str(tasks),
        "--out", str(output), "--workers", "1", "--policy", method,
        "--scorer", "exact", "--star-order", "goal",
        "--budget", "1000000000", "--wall-limit", str(WALL_LIMIT),
        "--max-candidates-per-rule", "10000000", "--fair-interval", "0",
        "--batch-size", "1", "--policy-seed", str(seed),
        "--hdc-seed", "42", "--hdc-dim", "64",
        "--alpha", "1", "--beta", "1", "--lambda", "0",
        "--diversity-weight", "0.1", "--branch-weight", "0.2",
    ]
    if method in ("learned", "selective-hybrid"):
        command += ["--relevance-model", str(MODEL),
                    "--learned-handcrafted-weight", "0",
                    "--learned-relevance-weight", "1",
                    "--hybrid-evidence-max", str(evidence_max),
                    "--hybrid-prediction-min", str(prediction_min)]
    return command


def run_batch(method, split, seed=7, evidence_max=0.75, prediction_min=0.65):
    tasks = EXPERIMENT / "goals" / f"{split}.tsv"
    if method == "selective-hybrid":
        name = f"h_e{evidence_max}_p{prediction_min}"
    else:
        name = {"deterministic": "d", "learned": "l"}.get(method, method)
    output = WORK / split / name / f"seed{seed}"
    command = agent_command(method, tasks, output, seed,
                            evidence_max=evidence_max,
                            prediction_min=prediction_min)
    record_path = output / "record.json"
    digest = hashlib.sha256("\0".join(command).encode()).hexdigest()
    if record_path.exists() and (output / "summary.yaml").exists():
        record = json.loads(record_path.read_text())
        if record.get("command_sha256") == digest:
            return output
    count = len(read_goals(tasks))
    record = run_process(command, output / "run.log",
                         max(600, count * (WALL_LIMIT + 15)))
    atomic_json(record_path, record)
    print(f"[pilot] {split}/{name}: {record['status']} "
          f"wall={record['wall_seconds']:.2f}s", flush=True)
    if record["status"] != "completed" or record["returncode"] != 0:
        raise RuntimeError(f"batch failed; see {output / 'run.log'}")
    return output


def generate_teacher(method, seed):
    name = f"{method}_{seed}"
    output = WORK / "teacher_runs" / name
    traces = WORK / "traces" / name
    tasks = EXPERIMENT / "goals/teacher.tsv"
    command = agent_command(method, tasks, output, seed, rules=TEACHER_RULES)
    command += ["--policy-trace-dir", str(traces),
                "--policy-trace-negatives", "64"]
    record_path = output / "record.json"
    if not record_path.exists() or len(list(traces.glob("*/policy_trace.json"))) != 64:
        record = run_process(command, output / "run.log", timeout=3600)
        atomic_json(record_path, record)
        if record["status"] != "completed" or record["returncode"] != 0:
            raise RuntimeError(f"teacher failed; see {output / 'run.log'}")
    summary = parse_summary(output / "summary.yaml")
    print(f"[teacher] {name}: hits={summary.get('goal_hits')} "
          f"derived={summary.get('derived')}", flush=True)


def train():
    if MODEL.exists():
        print("[train] model reused", flush=True)
        return
    for method, seed in TEACHERS:
        generate_teacher(method, seed)
    command = [
        str(ROOT / "build/bin/gar_train_policy"), "--csr", str(CSR),
        "--rules", str(RULES), "--traces", str(WORK / "traces"),
        "--test-goals", str(EXPERIMENT / "goals/test.tsv"),
        "--validation-goals", str(EXPERIMENT / "goals/validation.tsv"),
        "--out", str(MODEL), "--hdc-dim", "64", "--hdc-seed", "42",
        "--hidden", "32", "--label", "proof", "--label-gamma", "0.5",
        "--ranking", "--epochs", "200",
    ]
    record = run_process(command, WORK / "model_train.log", timeout=1800)
    atomic_json(WORK / "model_train_record.json", record)
    if record["status"] != "completed" or record["returncode"] != 0 or not MODEL.exists():
        raise RuntimeError("model training failed")
    print(f"[train] {MODEL.with_suffix('.report.json').read_text().strip()}", flush=True)


def collect(output, goals):
    rows = []
    for goal in goals:
        path = output / goal["goal_id"] / "summary.yaml"
        if not path.exists():
            rows.append({"goal_id": goal["goal_id"], "regime": goal["regime"],
                         "observed": False, "hit": False})
            continue
        summary = parse_summary(path)
        rows.append({
            "goal_id": goal["goal_id"], "regime": goal["regime"],
            "observed": True, "hit": summary.get("goal_derived") is True,
            "wall": float(summary.get("wall_seconds", 0)),
            "derived": int(summary.get("derived", 0)),
            "caps": int(summary.get("candidate_caps", 0)),
            "proof_star_estimated_cost": float(
                summary.get("proof_star_estimated_cost", 0)),
            "proof_star_baseline_quality": float(
                summary.get("proof_star_baseline_quality", 0)),
            "proof_star_active": summary.get("proof_star_active") is True,
        })
    return rows


def metrics(rows):
    observed = [row for row in rows if row["observed"]]
    hits = sum(row["hit"] for row in rows)
    walls = [row.get("wall", 0) for row in observed]
    return {
        "goals": len(rows), "observed": len(observed), "hits": hits,
        "eligible_efficiency": hits == len(rows),
        "wall_sum": sum(walls),
        "wall_median": statistics.median(walls) if walls else None,
        "wall_geomean": statistics.geometric_mean(max(wall, 1e-9) for wall in walls) if walls else None,
        "derived_sum": sum(row.get("derived", 0) for row in observed),
        "caps": sum(row.get("caps", 0) for row in observed),
        "rows": rows,
    }


def validate():
    train()
    goals = read_goals(EXPERIMENT / "goals/validation.tsv")
    outputs = {}
    for method in ("deterministic", "learned"):
        name = "d" if method == "deterministic" else "l"
        outputs[name] = run_batch(method, "validation")
    table = []
    for evidence, prediction in HYBRID_GRID:
        name = f"h_e{evidence}_p{prediction}"
        output = run_batch("selective-hybrid", "validation",
                           evidence_max=evidence, prediction_min=prediction)
        values = metrics(collect(output, goals))
        table.append({"evidence_max": evidence, "prediction_min": prediction,
                      **{key: values[key] for key in ("observed", "hits", "wall_sum", "derived_sum")}})
    eligible = [row for row in table
                if row["observed"] == len(goals) and row["hits"] == len(goals)]
    if not eligible:
        raise RuntimeError("no usable Hybrid validation result")
    selected = min(eligible, key=lambda row: (-row["hits"], row["wall_sum"], row["derived_sum"]))
    d_rows = collect(outputs["d"], goals)
    l_rows = collect(outputs["l"], goals)
    comparison = compare(d_rows, l_rows)
    atomic_json(WORK / "selection.json", {"selected": selected, "grid": table,
                                          "learned_vs_deterministic": comparison})
    print(f"[validate] selected={selected}; L/D={comparison}", flush=True)


def compare(d_rows, l_rows):
    d = {row["goal_id"]: row for row in d_rows}
    l = {row["goal_id"]: row for row in l_rows}
    pairs = [(d[key], l[key]) for key in d if d[key].get("hit") and l[key].get("hit")]
    return {
        "paired_hits": len(pairs),
        "l_fewer_derived": sum(lv["derived"] < dv["derived"] for dv, lv in pairs),
        "d_fewer_derived": sum(dv["derived"] < lv["derived"] for dv, lv in pairs),
        "l_faster": sum(lv["wall"] < dv["wall"] for dv, lv in pairs),
        "d_faster": sum(dv["wall"] < lv["wall"] for dv, lv in pairs),
    }


def test():
    train()
    if not (WORK / "selection.json").exists():
        validate()
    selected = json.loads((WORK / "selection.json").read_text())["selected"]
    run_batch("deterministic", "test")
    run_batch("learned", "test")
    run_batch("selective-hybrid", "test",
              evidence_max=selected["evidence_max"],
              prediction_min=selected["prediction_min"])
    aggregate()


def aggregate():
    goals = read_goals(EXPERIMENT / "goals/test.tsv")
    selected = json.loads((WORK / "selection.json").read_text())["selected"]
    name = f"h_e{selected['evidence_max']}_p{selected['prediction_min']}"
    outputs = {"Deterministic": WORK / "test/d/seed7",
               "Learned": WORK / "test/l/seed7",
               "Hybrid": WORK / "test" / name / "seed7"}
    report = {"selected_hybrid": selected, "methods": {}}
    rows_by_method = {}
    for method, output in outputs.items():
        rows = collect(output, goals)
        rows_by_method[method] = rows
        report["methods"][method] = metrics(rows)
    report["learned_vs_deterministic"] = compare(rows_by_method["Deterministic"],
                                                 rows_by_method["Learned"])
    oracle = []
    for index, goal in enumerate(goals):
        d = rows_by_method["Deterministic"][index]
        l = rows_by_method["Learned"][index]
        if d.get("hit") and l.get("hit"):
            oracle.append({"goal_id": goal["goal_id"], "regime": goal["regime"],
                           "observed": True, "hit": True,
                           "wall": min(d["wall"], l["wall"]),
                           "derived": min(d["derived"], l["derived"]), "caps": 0})
        else:
            oracle.append({"goal_id": goal["goal_id"], "regime": goal["regime"],
                           "observed": True, "hit": False})
    report["oracle_diagnostic"] = metrics(oracle)
    report["hybrid_best_overall"] = (
        report["methods"]["Hybrid"]["eligible_efficiency"] and
        report["methods"]["Hybrid"]["wall_sum"] < report["methods"]["Deterministic"]["wall_sum"] and
        report["methods"]["Hybrid"]["wall_sum"] < report["methods"]["Learned"]["wall_sum"] and
        report["methods"]["Hybrid"]["derived_sum"] < report["methods"]["Deterministic"]["derived_sum"] and
        report["methods"]["Hybrid"]["derived_sum"] < report["methods"]["Learned"]["derived_sum"])
    atomic_json(WORK / "summary.json", report)
    atomic_json(EXPERIMENT / "summary.json", report)
    lines = ["# Complementary forward-policy pilot", "",
             "| Method | Hits | Wall sum s | Wall geomean s | Derived |",
             "|---|---:|---:|---:|---:|"]
    for method in ("Deterministic", "Learned", "Hybrid"):
        row = report["methods"][method]
        lines.append(f"| {method} | {row['hits']}/24 | {row['wall_sum']:.4f} | "
                     f"{row['wall_geomean']:.6f} | {row['derived_sum']} |")
    oracle_row = report["oracle_diagnostic"]
    lines.append(f"| Oracle(D,L), diagnostic | {oracle_row['hits']}/24 | "
                 f"{oracle_row['wall_sum']:.4f} | {oracle_row['wall_geomean']:.6f} | "
                 f"{oracle_row['derived_sum']} |")
    lines += ["", f"Learned vs Deterministic: `{json.dumps(report['learned_vs_deterministic'])}`",
              "", f"Hybrid best on both aggregate metrics: `{report['hybrid_best_overall']}`", ""]
    (WORK / "summary.md").write_text("\n".join(lines))
    (EXPERIMENT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train", "smoke", "validate",
                                             "test", "aggregate", "all"), default="all")
    args = parser.parse_args()
    prepare()
    if args.phase == "prepare":
        return
    if args.phase in ("train", "smoke", "all"):
        train()
    if args.phase in ("smoke", "all"):
        run_batch("deterministic", "smoke")
        run_batch("learned", "smoke")
        run_batch("selective-hybrid", "smoke")
    if args.phase in ("validate", "all"):
        validate()
    if args.phase in ("test", "all"):
        test()


if __name__ == "__main__":
    main()
