#!/usr/bin/env python3
"""Test whether train-derived rule quality improves forward star ordering."""

import argparse
import csv
import json
import re
import shutil
import struct
from collections import Counter
from pathlib import Path

import yaml

import run as base

ROOT = base.ROOT
EXPERIMENT = base.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_forward_policy_star_probe"
ENRICHED_RULES = WORK / "rules_learned_quality"
MODEL = WORK / "proof_star.meta"
FACT = re.compile(r"([^\s]+)\(entity:(\d+),entity:(\d+)\)")


def trace_command(goal, output):
    command = base.agent_command("deterministic", EXPERIMENT / "goals/train.tsv",
                                 output)
    command[command.index("--mode") + 1] = "agent"
    command[command.index("--tasks") + 1] = goal["spec"]
    command[command.index("--tasks")] = "--goal"
    command += [
        "--print", "0",
        "--policy-trace", str(output / "policy_trace.json"),
        "--policy-trace-negatives", "64",
        "--decision-trace", str(output / "decision_trace.tsv"),
    ]
    return command


def trace(limit=0):
    goals = base.read_goals(EXPERIMENT / "goals/train.tsv")
    if limit:
        goals = goals[:limit]
    for goal in goals:
        output = WORK / "traces" / goal["goal_id"]
        record_path = output / "record.json"
        if record_path.exists() and (output / "summary.yaml").exists():
            continue
        record = base.run_process(trace_command(goal, output), output / "run.log", 90)
        base.atomic_json(record_path, record)
        if record["status"] != "completed" or record["returncode"] != 0:
            raise RuntimeError(f"trace failed; see {output / 'run.log'}")
        summary = base.parse_summary(output / "summary.yaml")
        print(f"[trace] {goal['goal_id']}: hit={summary.get('goal_derived')} "
              f"derived={summary.get('derived')}", flush=True)


def fact_key(text, predicates):
    match = FACT.fullmatch(text)
    if match is None:
        raise ValueError(f"cannot parse derived fact: {text}")
    relation, src, dst = match.groups()
    return predicates[relation], int(src), int(dst)


def learn():
    rule_ids = sorted(path.name for path in base.RULES.iterdir() if path.is_dir())
    predicates = {}
    for rule_id in rule_ids:
        data = yaml.safe_load((base.RULES / rule_id / "rule.yaml").read_text())["rule"]
        for relation, slot in data.get("labels", {}).items():
            predicates[relation] = int(slot)

    stats = {rule_id: Counter() for rule_id in rule_ids}
    for output in sorted((WORK / "traces").iterdir()):
        if not output.is_dir():
            continue
        summary = base.parse_summary(output / "summary.yaml")
        if summary.get("goal_derived") is not True:
            continue
        trace = json.loads((output / "policy_trace.json").read_text())
        proof = {(item["consequent"]["pred"], *item["consequent"]["args"])
                 for item in trace["derivations"]}
        proof_rules = set()
        with (output / "chain.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                rule_id = row["rule_id"]
                stats[rule_id]["derived_facts"] += 1
                if fact_key(row["derived_fact"], predicates) in proof:
                    stats[rule_id]["proof_facts"] += 1
                    proof_rules.add(rule_id)
        observed_rules = set()
        with (output / "decision_trace.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                observed_rules.add(rule_ids[int(row["rule"])])
        for rule_id in observed_rules:
            stats[rule_id]["observed_goals"] += 1
        for rule_id in proof_rules:
            stats[rule_id]["proof_goals"] += 1

    rows = []
    for rule_id, values in stats.items():
        observed = values["observed_goals"]
        confidence = ((values["proof_facts"] + 0.5) /
                      (values["derived_facts"] + 1))
        rows.append({
            "rule_id": rule_id,
            "observed_goals": observed,
            "proof_goals": values["proof_goals"],
            "proof_facts": values["proof_facts"],
            "derived_facts": values["derived_facts"],
            "confidence": confidence,
        })
        target = ENRICHED_RULES / rule_id
        target.mkdir(parents=True, exist_ok=True)
        for name in ("csr_offsets.bin", "csr_indices.bin", "csr_edge_labels.bin"):
            shutil.copy2(base.RULES / rule_id / name, target / name)
        data = yaml.safe_load((base.RULES / rule_id / "rule.yaml").read_text())
        data["rule"]["quality"] = {
            "support": values["derived_facts"],
            "confidence": confidence,
            "dataset": "forward-policy-pilot-train40",
            "miner": "proof-dag-rule-quality-v1",
        }
        (target / "rule.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    with (WORK / "rule_quality.tsv").open("w", newline="") as stream:
        fields = ["rule_id", "observed_goals", "proof_goals", "proof_facts",
                  "derived_facts", "confidence"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t",
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    names = ["price", "pattern_edges", "log_support", "relfam", "conf", "dp0"]
    MODEL.write_text(
        "format numeric_ridge_v1\n"
        "feature_schema proof_star_train_quality_v1\n"
        f"n_features {len(names)}\n"
        "names " + " ".join(names) + "\n"
        f"mean {' '.join('0' for _ in names)}\n"
        f"std {' '.join('1' for _ in names)}\n"
        "lam 0\ntarget learned_rule_proof_quality\n")
    MODEL.with_suffix(".bin").write_bytes(struct.pack("<7d", 0, 0, 0, 0, 1, 0, 0))
    base.atomic_json(WORK / "learning_summary.json", {
        "train_goals": len(list((WORK / "traces").iterdir())),
        "rules": len(rows),
        "proof_positive_rules": sum(row["proof_goals"] > 0 for row in rows),
        "model": str(MODEL),
    })
    print(f"[learn] wrote {MODEL}", flush=True)


def probe():
    output = WORK / "validation" / "learned_star"
    command = base.agent_command(
        "deterministic", EXPERIMENT / "goals/validation.tsv", output, rules=ENRICHED_RULES)
    command += ["--use-confidence", "--nu2", "0",
                "--proof-star-model", str(MODEL),
                "--proof-star-weight", "1", "--proof-star-min-cost", "0"]
    record = base.run_process(command, output / "run.log", 1800)
    base.atomic_json(output / "record.json", record)
    if record["status"] != "completed" or record["returncode"] != 0:
        raise RuntimeError(f"probe failed; see {output / 'run.log'}")
    goals = base.read_goals(EXPERIMENT / "goals/validation.tsv")
    learned = base.collect(output, goals)
    baseline = base.collect(
        ROOT / ".work_hdcv/exp2_forward_policy_pilot_features14/validation/d/seed7",
        goals)
    report = {
        "baseline": base.metrics(baseline),
        "learned_star": base.metrics(learned),
        "paired": base.compare(baseline, learned),
    }
    base.atomic_json(WORK / "validation_summary.json", report)
    print(json.dumps({key: {k: v for k, v in value.items() if k != "rows"}
                      if key != "paired" else value
                      for key, value in report.items()}, indent=2), flush=True)


def learned_star_command(tasks, output, quality_max=None):
    command = base.agent_command("deterministic", tasks, output,
                                 rules=ENRICHED_RULES)
    command += ["--use-confidence", "--nu2", "0",
                "--proof-star-model", str(MODEL),
                "--proof-star-weight", "1", "--proof-star-min-cost", "0"]
    if quality_max is not None:
        command += ["--proof-star-baseline-quality-max", str(quality_max)]
    return command


def run_star_batch(split, output, quality_max=None):
    command = learned_star_command(EXPERIMENT / "goals" / f"{split}.tsv",
                                   output, quality_max)
    record = base.run_process(command, output / "run.log", 1800)
    base.atomic_json(output / "record.json", record)
    if record["status"] != "completed" or record["returncode"] != 0:
        raise RuntimeError(f"batch failed; see {output / 'run.log'}")
    return base.collect(output, base.read_goals(
        EXPERIMENT / "goals" / f"{split}.tsv"))


def gate():
    table = []
    for threshold in (0.005, 0.01, 0.05, 0.1):
        rows = run_star_batch("validation", WORK / "validation" / f"gate_{threshold}",
                              threshold)
        values = base.metrics(rows)
        table.append({"baseline_quality_max": threshold, **values})
        print(f"[gate] q={threshold}: hits={values['hits']} "
              f"derived={values['derived_sum']} wall={values['wall_sum']:.3f}",
              flush=True)
    eligible = [row for row in table if row["hits"] == row["goals"]]
    if not eligible:
        raise RuntimeError("no Hybrid-star configuration hits every validation goal")
    selected = min(eligible, key=lambda row: (row["derived_sum"], row["wall_sum"]))
    base.atomic_json(WORK / "gate_selection.json", {
        "selected": {"baseline_quality_max": selected["baseline_quality_max"]},
        "grid": table,
    })


def prepare_expanded():
    goals = base.read_goals(base.DATASET / "goals/test.tsv")
    if len(goals) != 64:
        raise RuntimeError(f"expected 64 held-out test goals, found {len(goals)}")
    regimes = {"forward": "symbolic", "similarity": "learning", "mixed": "mixed"}
    for goal in goals:
        goal["regime"] = regimes[goal["family"]]
    base.write_goals(EXPERIMENT / "goals/test64.tsv", goals)


def aggregate_test(outputs, panel):
    goals = base.read_goals(EXPERIMENT / "goals" / f"{panel}.tsv")
    rows_by_method = {name: base.collect(output, goals)
                      for name, output in outputs.items()}
    methods = {name: base.metrics(rows) for name, rows in rows_by_method.items()}
    oracle = []
    for index, goal in enumerate(goals):
        d = rows_by_method["Deterministic"][index]
        learned = rows_by_method["LearnedStar"][index]
        if d.get("hit") and learned.get("hit"):
            oracle.append({"goal_id": goal["goal_id"], "regime": goal["regime"],
                           "observed": True, "hit": True,
                           "wall": min(d["wall"], learned["wall"]),
                           "derived": min(d["derived"], learned["derived"]),
                           "caps": 0})
        else:
            oracle.append({"goal_id": goal["goal_id"], "regime": goal["regime"],
                           "observed": True, "hit": False})
    regimes = {}
    for name, rows in rows_by_method.items():
        regimes[name] = {}
        for regime in ("symbolic", "learning", "mixed"):
            group = [row for row in rows if row["regime"] == regime]
            regimes[name][regime] = base.metrics(group)
    report = {
        "panel": panel,
        "goals": len(goals),
        "methods": methods,
        "regimes": regimes,
        "learned_vs_deterministic": base.compare(
            rows_by_method["Deterministic"], rows_by_method["LearnedStar"]),
        "oracle_diagnostic": base.metrics(oracle),
        "hybrid_active_goals": sum(row.get("proof_star_active") is True
                                   for row in rows_by_method["HybridStar"]),
        "hybrid_best_overall": all(
            methods["HybridStar"]["eligible_efficiency"] and
            methods["HybridStar"][metric] < methods[other][metric]
            for metric in ("derived_sum", "wall_sum")
            for other in ("Deterministic", "LearnedStar")),
    }
    suffix = "" if panel == "test" else f"_{panel}"
    work_summary = "test_summary.json" if panel == "test" else f"{panel}_summary.json"
    base.atomic_json(WORK / work_summary, report)
    base.atomic_json(EXPERIMENT / f"star_summary{suffix}.json", report)
    lines = [f"# Learned-star forward policy ({len(goals)} goals)", "",
             "| Method | Hits | Derived | Wall sum s | Wall geomean s |",
             "|---|---:|---:|---:|---:|"]
    for name in ("Deterministic", "LearnedStar", "HybridStar"):
        row = methods[name]
        lines.append(f"| {name} | {row['hits']}/{len(goals)} | {row['derived_sum']} | "
                     f"{row['wall_sum']:.4f} | {row['wall_geomean']:.6f} |")
    row = report["oracle_diagnostic"]
    lines.append(f"| Oracle(D,L), diagnostic | {row['hits']}/{len(goals)} | "
                 f"{row['derived_sum']} | {row['wall_sum']:.4f} | "
                 f"{row['wall_geomean']:.6f} |")
    lines += ["", f"Learned vs Deterministic: `{report['learned_vs_deterministic']}`",
              "", f"Hybrid best on both aggregate metrics: `{report['hybrid_best_overall']}`",
              "", f"Hybrid active goals: `{report['hybrid_active_goals']}/{len(goals)}`", ""]
    (EXPERIMENT / f"star_summary{suffix}.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


def test(panel):
    if panel == "test64":
        prepare_expanded()
    selection = json.loads((WORK / "gate_selection.json").read_text())["selected"]
    threshold = selection["baseline_quality_max"]
    tasks = EXPERIMENT / "goals" / f"{panel}.tsv"
    goal_count = len(base.read_goals(tasks))
    timeout = max(1800, goal_count * (base.WALL_LIMIT + 30))
    baseline_output = WORK / panel / "deterministic"
    command = base.agent_command("deterministic", tasks, baseline_output)
    record = base.run_process(command, baseline_output / "run.log", timeout)
    base.atomic_json(baseline_output / "record.json", record)
    if record["status"] != "completed" or record["returncode"] != 0:
        raise RuntimeError(f"test baseline failed; see {baseline_output / 'run.log'}")
    run_star_batch(panel, WORK / panel / "learned_star")
    run_star_batch(panel, WORK / panel / "hybrid_star", threshold)
    aggregate_test({
        "Deterministic": baseline_output,
        "LearnedStar": WORK / panel / "learned_star",
        "HybridStar": WORK / panel / "hybrid_star",
    }, panel)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("trace", "learn", "probe", "gate",
                                             "test", "all"), default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--panel", choices=("test", "test64"), default="test")
    args = parser.parse_args()
    if args.phase in ("trace", "all"):
        trace(args.limit)
    if args.phase in ("learn", "all"):
        learn()
    if args.phase in ("probe", "all"):
        probe()
    if args.phase in ("gate", "all"):
        gate()
    if args.phase == "test":
        test(args.panel)


if __name__ == "__main__":
    main()
