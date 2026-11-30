#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import shutil
import statistics
import subprocess
from collections import Counter
from pathlib import Path

import run_fixpoint_q as base
from aggregate import facts, internal_wall, number, sha256, summary

ROOT = Path(__file__).resolve().parents[2]


def sha256_tree(root):
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()

WORK = ROOT / ".work_hdcv/scoring_ablation640"
ARMS = {
    "N-I": {"scorer": "null", "star_order": "input"},
    "E-I": {"scorer": "exact", "star_order": "input"},
    "N-G": {"scorer": "null", "star_order": "goal"},
    "E-G": {"scorer": "exact", "star_order": "goal"},
}
COMPARISONS = (
    ("E-I", "N-I"),
    ("N-G", "N-I"),
    ("E-G", "E-I"),
    ("E-G", "N-G"),
)
BUDGET = 100000
WALL_LIMIT = 120
MATCH_CAP = 100000


def load_goals():
    with base.TEST_GOALS.open() as stream:
        goals = list(csv.DictReader(stream, delimiter="\t"))
    assert len(goals) == 36
    return goals


def command_for(goal, output, arm):
    config = ARMS[arm]
    return [
        "./build/bin/gar_reason", "--mode", "agent", "--engine", "cpu",
        "--csr", base.CSR, "--rules", str(base.RULES),
        "--goal", goal["spec"], "--out", str(output), "--print", "0",
        "--search-direction", "forward", "--policy", "deterministic",
        "--scorer", config["scorer"], "--star-order", config["star_order"],
        "--budget", str(BUDGET), "--wall-limit", str(WALL_LIMIT),
        "--max-candidates-per-rule", str(MATCH_CAP), "--fair-interval", "0",
        "--batch-size", "1", "--policy-seed", "7", "--hdc-dim", "128",
        "--hdc-seed", "42",
    ]


def run_one(goal, arm):
    output = WORK / "runs" / goal["goal_id"] / arm
    resource_path = output / "resource.json"
    summary_path = output / "summary.yaml"
    if resource_path.exists():
        saved = json.loads(resource_path.read_text())
        termination = summary(summary_path).get("termination", "missing_summary")
        print(f"skip {goal['goal_id']}/{arm}: {saved['status']}/{termination}",
              flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    command = command_for(goal, output, arm)
    bounded = [
        "python3", str(base.BOUNDED), "--log", str(output / "run.log"),
        "--result", str(resource_path), "--timeout-sec", str(WALL_LIMIT + 10),
        "--memory-gb", "256", "--system-memory-gb", "256", "--",
        *map(str, command),
    ]
    print(f"run {goal['goal_id']}/{arm} ({goal['stratum']})", flush=True)
    subprocess.run(bounded, cwd=ROOT, check=False)


def smoke_goals(goals):
    selected = []
    for stratum in ("round1", "round2", "deep"):
        matches = [goal for goal in goals if goal["stratum"] == stratum]
        assert matches
        selected.append(matches[0])
    return selected


def write_tsv(path, rows):
    if not rows:
        return
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(goals):
    gt_facts = facts(base.GT / "closure_edges.tsv")
    rows = []
    missing = []
    invalid = []
    for goal in goals:
        for arm in ARMS:
            run = WORK / "runs" / goal["goal_id"] / arm
            resource_path = run / "resource.json"
            if not resource_path.exists():
                missing.append(f"{goal['goal_id']}/{arm}")
                continue
            resource = json.loads(resource_path.read_text())
            meta = summary(run / "summary.yaml")
            if not meta:
                invalid.append(f"{goal['goal_id']}/{arm}")
                continue
            produced = facts(run / "closure_edges.tsv")
            log_wall = internal_wall(run / "run.log")
            rows.append({
                "goal": goal["goal_id"], "stratum": goal["stratum"], "arm": arm,
                "scorer": ARMS[arm]["scorer"],
                "star_order": ARMS[arm]["star_order"],
                "status": resource["status"], "returncode": resource["returncode"],
                "hit": int(meta.get("goal_derived") == "true"),
                "termination": meta.get("termination", "missing"),
                "wall": resource["wall_sec"],
                "internal_wall": log_wall,
                "execution_seconds": number(meta, "execution_cost_ms") / 1000,
                "logical_cost": number(meta, "logical_cost"),
                "evaluations": int(number(meta, "evaluate_events")),
                "derived": int(number(meta, "derived")),
                "matches": int(number(meta, "match_embeddings")),
                "ready": int(number(meta, "ready_insertions")),
                "selections": int(number(meta, "select_events")),
                "score_wall_ms": number(meta, "score_wall_ms"),
                "caps": int(number(meta, "candidate_caps")),
                "peak_rss_gib": resource["peak_tree_rss_bytes"] / (1 << 30),
                "sound": int(produced <= gt_facts),
            })

    fields = ("wall", "internal_wall", "execution_seconds", "logical_cost",
              "evaluations", "derived", "matches", "ready", "selections",
              "score_wall_ms", "caps", "peak_rss_gib")

    def mean(selected, key):
        values = [float(row[key]) for row in selected if row[key] is not None]
        return statistics.mean(values) if values else None

    macros = []
    for arm in ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        macro = {
            "arm": arm, "runs": len(selected),
            "hits": sum(row["hit"] for row in selected),
            "hit_rate": mean(selected, "hit"),
            "soundness_failures": sum(not row["sound"] for row in selected),
            "timeouts": sum(row["termination"] == "timeout" for row in selected),
            "candidate_cap_runs": sum(row["caps"] > 0 for row in selected),
            "terminations": dict(Counter(row["termination"] for row in selected)),
        }
        macro.update({key: mean(selected, key) for key in fields})
        macros.append(macro)

    by_goal_arm = {(row["goal"], row["arm"]): row for row in rows}
    paired_rows = []
    paired_macros = []
    for treatment, reference in COMPARISONS:
        common = [goal for goal in goals
                  if (goal["goal_id"], treatment) in by_goal_arm and
                  (goal["goal_id"], reference) in by_goal_arm]
        both_hit = [goal for goal in common
                    if by_goal_arm[goal["goal_id"], treatment]["hit"] and
                    by_goal_arm[goal["goal_id"], reference]["hit"]]
        for goal in common:
            goal_id = goal["goal_id"]
            treated = by_goal_arm[goal_id, treatment]
            baseline = by_goal_arm[goal_id, reference]
            paired_rows.append({
                "comparison": f"{treatment}_vs_{reference}",
                "goal": goal_id, "stratum": goal["stratum"],
                "both_hit": int(treated["hit"] and baseline["hit"]),
                "treatment_hit": treated["hit"], "reference_hit": baseline["hit"],
                "treatment_evaluations": treated["evaluations"],
                "reference_evaluations": baseline["evaluations"],
                "treatment_wall": treated["wall"],
                "reference_wall": baseline["wall"],
                "treatment_derived": treated["derived"],
                "reference_derived": baseline["derived"],
            })
        evaluation_reduction = None
        wall_speedup = None
        if both_hit:
            evaluation_reduction = 100 * (1 - statistics.mean(
                by_goal_arm[goal["goal_id"], treatment]["evaluations"] /
                max(1, by_goal_arm[goal["goal_id"], reference]["evaluations"])
                for goal in both_hit))
            wall_speedup = statistics.mean(
                by_goal_arm[goal["goal_id"], reference]["wall"] /
                by_goal_arm[goal["goal_id"], treatment]["wall"]
                for goal in both_hit)
        paired_macros.append({
            "comparison": f"{treatment}_vs_{reference}",
            "paired_goals": len(common), "both_hit": len(both_hit),
            "treatment_hits": sum(by_goal_arm[goal["goal_id"], treatment]["hit"]
                                  for goal in common),
            "reference_hits": sum(by_goal_arm[goal["goal_id"], reference]["hit"]
                                  for goal in common),
            "mean_evaluation_reduction_pct_both_hit": evaluation_reduction,
            "mean_wall_speedup_both_hit_single_run": wall_speedup,
        })

    status = "complete" if not missing and not invalid else "incomplete"
    if not missing and not invalid and any(
            row["termination"] != "goal" or row["caps"] for row in rows):
        status = "complete_with_truncation"
    report = {
        "status": status, "planned_runs": len(goals) * len(ARMS),
        "observed_runs": len(rows), "missing_runs": missing, "invalid_runs": invalid,
        "budget": BUDGET, "wall_limit": WALL_LIMIT, "match_cap": MATCH_CAP,
        "validation_failures": sum(not row["sound"] for row in rows),
        "macro": macros, "paired_macro": paired_macros,
        "wall_note": "single-run wall; repeat decisive comparisons before performance claims",
        "rows": rows,
    }
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    write_tsv(WORK / "rows.tsv", rows)
    write_tsv(WORK / "paired.tsv", paired_rows)
    write_tsv(WORK / "paired_macro.tsv", paired_macros)
    flat_macros = [{key: json.dumps(value) if isinstance(value, dict) else value
                    for key, value in row.items()} for row in macros]
    write_tsv(WORK / "macro.tsv", flat_macros)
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
    goals = load_goals()
    if args.phase != "aggregate":
        WORK.mkdir(parents=True, exist_ok=True)
        frozen_goals = WORK / "goals.tsv"
        if frozen_goals.exists():
            assert sha256(frozen_goals) == sha256(base.TEST_GOALS)
        else:
            shutil.copyfile(base.TEST_GOALS, frozen_goals)
        manifest = {
            "graph": base.CSR, "rules": str(base.RULES),
            "goals": str(frozen_goals), "ground_truth": str(base.GT),
            "rules_sha256": sha256_tree(base.RULES),
            "goals_sha256": sha256(frozen_goals),
            "binary_sha256": sha256(ROOT / "build/bin/gar_reason"),
            "arms": ARMS, "budget": BUDGET, "wall_limit": WALL_LIMIT,
            "match_cap": MATCH_CAP, "engine": "cpu", "direction": "forward",
            "policy": "deterministic", "policy_seed": 7, "hdc_dim": 128,
            "hdc_seed": 42, "fair_interval": 0, "batch_size": 1,
        }
        manifest_path = WORK / "manifest.json"
        if manifest_path.exists():
            assert json.loads(manifest_path.read_text()) == manifest
        else:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        base.gate()
        selected = smoke_goals(goals) if args.phase == "smoke" else goals
        for goal in selected:
            for arm in ARMS:
                run_one(goal, arm)
    aggregate(goals)


if __name__ == "__main__":
    main()
