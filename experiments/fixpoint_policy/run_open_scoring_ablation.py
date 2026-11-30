#!/usr/bin/env python3
import argparse
import csv
import importlib.util
import json
import shutil
import statistics
import subprocess
from collections import Counter
from pathlib import Path

import run_scoring_ablation as shared

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".work_hdcv/rule_gen_scoring_ablation"
BINARY = ROOT / "build/bin/gar_reason"
TASKS = ROOT / ".work_hdcv/rule_gen_open_full/tasks_all.tsv"
GT = ROOT / ".work_hdcv/rule_gen_full_chase/closure/closure_edges.tsv"
BOUNDED = ROOT / "experiments/fixpoint_policy/run_bounded.py"
OPEN_EXPERIMENT = ROOT / ".work_hdcv/rule_gen_open/run_experiment.py"

spec = importlib.util.spec_from_file_location("open_experiment", OPEN_EXPERIMENT)
open_experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(open_experiment)


def load_tasks():
    with TASKS.open() as stream:
        tasks = list(csv.DictReader(stream, delimiter="\t"))
    assert len(tasks) == 27
    return tasks


def command_for(task, output, arm):
    config = shared.ARMS[arm]
    return [
        str(BINARY), "--mode", "agent", "--engine", "cpu",
        "--csr", str(open_experiment.CSR), "--rules", str(open_experiment.RULES),
        "--goal", task["spec"], "--out", str(output), "--print", "0",
        "--enumerate-open", "--search-direction", "forward",
        "--policy", "deterministic", "--scorer", config["scorer"],
        "--star-order", config["star_order"], "--budget", str(shared.BUDGET),
        "--wall-limit", str(shared.WALL_LIMIT),
        "--max-candidates-per-rule", str(shared.MATCH_CAP),
        "--fair-interval", "0", "--batch-size", "1", "--policy-seed", "7",
        "--hdc-dim", str(config.get("hdc_dim", 128)),
        "--hdc-seed", str(config.get("hdc_seed", 42)),
    ]


def run_one(task, arm):
    output = WORK / "runs" / task["task_id"] / arm
    resource_path = output / "resource.json"
    if resource_path.exists():
        saved = json.loads(resource_path.read_text())
        meta = open_experiment.yaml_summary(output / "summary.yaml")
        print(f"skip {task['task_id']}/{arm}: "
              f"{saved['status']}/{meta.get('termination', 'missing_summary')}",
              flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    bounded = [
        "python3", str(BOUNDED), "--log", str(output / "run.log"),
        "--result", str(resource_path), "--timeout-sec",
        str(shared.WALL_LIMIT + 10), "--memory-gb", "256",
        "--system-memory-gb", "256", "--",
        *map(str, command_for(task, output, arm)),
    ]
    print(f"run {task['task_id']}/{arm} ({task['relation']})", flush=True)
    subprocess.run(bounded, cwd=ROOT, check=False)


def load_target_ground_truth(relations):
    result = {relation: set() for relation in relations}
    with GT.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            relation = row["relation"]
            if relation in result:
                result[relation].add((row["# src"], row["dst"]))
    return result


def aggregate(tasks):
    original, sources, targets = open_experiment.load_original_graph()
    test = open_experiment.load_test()
    shapes = open_experiment.load_rule_shapes()
    metadata_list = open_experiment.build_tasks(original, sources, targets, test,
                                                shapes)
    metadata = {task["relation"]: task for task in metadata_list}
    gt = load_target_ground_truth(metadata)
    rows = []
    missing = []
    invalid = []
    for task in tasks:
        relation = task["relation"]
        selected = metadata[relation]["_selected"]
        coverable = metadata[relation]["_coverable"]
        for arm in shared.ARMS:
            run = WORK / "runs" / task["task_id"] / arm
            resource_path = run / "resource.json"
            if not resource_path.exists():
                missing.append(f"{task['task_id']}/{arm}")
                continue
            resource = json.loads(resource_path.read_text())
            meta = open_experiment.yaml_summary(run / "summary.yaml")
            valid_execution = bool(meta)
            if not valid_execution:
                invalid.append(f"{task['task_id']}/{arm}")
            predictions = (open_experiment.agent_predictions(
                run / "chain.tsv", relation, original)
                if valid_execution else [])
            ranks = {prediction[0]: rank
                     for rank, prediction in enumerate(predictions, 1)}
            hits = selected & ranks.keys()
            eligible_hits = coverable & hits
            sound = (all((fact[0], fact[2]) in gt[relation] for fact in ranks)
                     if valid_execution else None)

            def measurement(key, scale=1):
                return (float(meta.get(key, 0)) / scale
                        if valid_execution else None)

            rows.append({
                "task_id": task["task_id"], "relation": relation, "arm": arm,
                "scorer": shared.ARMS[arm]["scorer"],
                "star_order": shared.ARMS[arm]["star_order"],
                "status": resource["status"], "returncode": resource["returncode"],
                "valid_execution": int(valid_execution),
                "termination": (meta.get("termination", "missing")
                                if valid_execution else resource["status"]),
                "wall": resource["wall_sec"],
                "internal_wall": (shared.internal_wall(run / "run.log")
                                  if valid_execution else None),
                "execution_seconds": measurement("execution_cost_ms", 1000),
                "evaluations": measurement("evaluate_events"),
                "derived": measurement("derived"),
                "matches": measurement("match_embeddings"),
                "ready": measurement("ready_insertions"),
                "selections": measurement("select_events"),
                "score_wall_ms": measurement("score_wall_ms"),
                "caps": measurement("candidate_caps"),
                "peak_rss_gib": resource["peak_tree_rss_bytes"] / (1 << 30),
                "novel_facts": len(predictions),
                "test_facts": len(selected),
                "coverable_test_facts": len(coverable),
                "test_hits": len(hits), "eligible_test_hits": len(eligible_hits),
                "test_hit_ratio": len(hits) / len(predictions) if predictions else 0.0,
                "test_recall": len(hits) / len(selected) if selected else 0.0,
                "eligible_recall": (len(eligible_hits) / len(coverable)
                                    if coverable else 0.0),
                "hits_at_100": sum(ranks[fact] <= 100 for fact in hits),
                "hits_at_1000": sum(ranks[fact] <= 1000 for fact in hits),
                "sound": None if sound is None else int(sound),
            })

    fields = ("wall", "internal_wall", "execution_seconds", "evaluations",
              "derived", "matches", "ready", "selections", "score_wall_ms",
              "caps", "peak_rss_gib", "novel_facts", "test_hits",
              "eligible_test_hits", "test_hit_ratio", "test_recall",
              "eligible_recall", "hits_at_100", "hits_at_1000")

    def mean(selected, key):
        values = [float(row[key]) for row in selected if row[key] is not None]
        return statistics.mean(values) if values else None

    macros = []
    for arm in shared.ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        macro = {
            "arm": arm, "runs": len(selected),
            "test_hits_total": sum(row["test_hits"] for row in selected),
            "hits_at_100_total": sum(row["hits_at_100"] for row in selected),
            "hits_at_1000_total": sum(row["hits_at_1000"] for row in selected),
            "soundness_failures": sum(row["sound"] == 0 for row in selected),
            "timeouts": sum(row["termination"] == "timeout" or
                             row["status"] == "timeout" for row in selected),
            "candidate_cap_runs": sum(row["caps"] is not None and row["caps"] > 0
                                      for row in selected),
            "terminations": dict(Counter(row["termination"] for row in selected)),
        }
        macro.update({key: mean(selected, key) for key in fields})
        macros.append(macro)

    by_task_arm = {(row["task_id"], row["arm"]): row for row in rows}
    paired_rows = []
    paired_macros = []
    for treatment, reference in shared.COMPARISONS:
        common = [task for task in tasks
                  if (task["task_id"], treatment) in by_task_arm and
                  (task["task_id"], reference) in by_task_arm]
        for task in common:
            treated = by_task_arm[task["task_id"], treatment]
            baseline = by_task_arm[task["task_id"], reference]
            paired_rows.append({
                "comparison": f"{treatment}_vs_{reference}",
                "task_id": task["task_id"], "relation": task["relation"],
                "treatment_test_hits": treated["test_hits"],
                "reference_test_hits": baseline["test_hits"],
                "treatment_hits_at_1000": treated["hits_at_1000"],
                "reference_hits_at_1000": baseline["hits_at_1000"],
                "treatment_evaluations": treated["evaluations"],
                "reference_evaluations": baseline["evaluations"],
                "treatment_novel_facts": treated["novel_facts"],
                "reference_novel_facts": baseline["novel_facts"],
                "treatment_wall": treated["wall"],
                "reference_wall": baseline["wall"],
            })
        evaluation_pairs = [
            task for task in common
            if by_task_arm[task["task_id"], treatment]["valid_execution"] and
            by_task_arm[task["task_id"], reference]["valid_execution"]]
        evaluation_reduction = None
        wall_speedup = None
        if evaluation_pairs:
            evaluation_reduction = 100 * (1 - statistics.mean(
                by_task_arm[task["task_id"], treatment]["evaluations"] /
                max(1, by_task_arm[task["task_id"], reference]["evaluations"])
                for task in evaluation_pairs))
        if common:
            wall_speedup = statistics.mean(
                by_task_arm[task["task_id"], reference]["wall"] /
                by_task_arm[task["task_id"], treatment]["wall"]
                for task in common)
        paired_macros.append({
            "comparison": f"{treatment}_vs_{reference}",
            "paired_relations": len(common),
            "evaluation_pairs": len(evaluation_pairs),
            "treatment_test_hits": sum(
                by_task_arm[task["task_id"], treatment]["test_hits"]
                for task in common),
            "reference_test_hits": sum(
                by_task_arm[task["task_id"], reference]["test_hits"]
                for task in common),
            "treatment_hits_at_1000": sum(
                by_task_arm[task["task_id"], treatment]["hits_at_1000"]
                for task in common),
            "reference_hits_at_1000": sum(
                by_task_arm[task["task_id"], reference]["hits_at_1000"]
                for task in common),
            "mean_evaluation_reduction_pct": evaluation_reduction,
            "mean_wall_speedup_single_run": wall_speedup,
        })

    if missing:
        status = "incomplete"
    elif invalid:
        status = "complete_with_failures"
    else:
        status = "complete"
    report = {
        "status": status, "planned_runs": len(tasks) * len(shared.ARMS),
        "observed_runs": len(rows), "missing_runs": missing, "invalid_runs": invalid,
        "budget": shared.BUDGET, "wall_limit": shared.WALL_LIMIT,
        "match_cap": shared.MATCH_CAP,
        "validation_failures": sum(row["sound"] == 0 for row in rows),
        "soundness_scope": "all novel target-relation facts are in the full Chase closure",
        "wall_note": "single-run wall; repeat decisive comparisons before performance claims",
        "macro": macros, "paired_macro": paired_macros, "rows": rows,
    }
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    shared.write_tsv(WORK / "rows.tsv", rows)
    shared.write_tsv(WORK / "paired.tsv", paired_rows)
    shared.write_tsv(WORK / "paired_macro.tsv", paired_macros)
    flat_macros = [{key: json.dumps(value) if isinstance(value, dict) else value
                    for key, value in row.items()} for row in macros]
    shared.write_tsv(WORK / "macro.tsv", flat_macros)
    print(json.dumps({"status": status, "observed_runs": len(rows),
                      "validation_failures": report["validation_failures"],
                      "macro": macros, "paired_macro": paired_macros}, indent=2))


def main():
    global WORK
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "run", "aggregate", "all"),
                        default="all")
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    WORK = args.work.resolve()
    tasks = load_tasks()
    if args.phase != "aggregate":
        WORK.mkdir(parents=True, exist_ok=True)
        frozen_tasks = WORK / "tasks.tsv"
        if frozen_tasks.exists():
            assert shared.sha256(frozen_tasks) == shared.sha256(TASKS)
        else:
            shutil.copyfile(TASKS, frozen_tasks)
        manifest = {
            "graph": str(open_experiment.CSR),
            "rules": str(open_experiment.RULES), "tasks": str(frozen_tasks),
            "ground_truth": str(GT),
            "rules_sha256": shared.sha256_tree(open_experiment.RULES),
            "tasks_sha256": shared.sha256(frozen_tasks),
            "binary_sha256": shared.sha256(ROOT / "build/bin/gar_reason"),
            "arms": shared.ARMS, "budget": shared.BUDGET,
            "wall_limit": shared.WALL_LIMIT, "match_cap": shared.MATCH_CAP,
            "engine": "cpu", "direction": "forward", "policy": "deterministic",
            "enumerate_open": True, "policy_seed": 7, "hdc_dim": 128,
            "hdc_seed": 42, "fair_interval": 0, "batch_size": 1,
        }
        manifest_path = WORK / "manifest.json"
        if manifest_path.exists():
            assert json.loads(manifest_path.read_text()) == manifest
        else:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        selected_ids = {"r000", "r009", "r013"}
        selected = ([task for task in tasks if task["task_id"] in selected_ids]
                    if args.phase == "smoke" else tasks)
        assert args.phase != "smoke" or len(selected) == 3
        for task in selected:
            for arm in shared.ARMS:
                run_one(task, arm)
    aggregate(tasks)


if __name__ == "__main__":
    main()
