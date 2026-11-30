#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
from pathlib import Path

import run_closure_hdc_dimensions as closure

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".work_hdcv/goal_hdc_dimensions"
BOUNDED = ROOT / "experiments/fixpoint_policy/run_bounded.py"
CASES = {
    "form_government": {
        "work": ROOT / ".work_hdcv/closure_hdc_dimensions_v2",
        "relation": closure.CASES["form_government"]["relation"],
    },
    "gdp_real": {
        "work": ROOT / ".work_hdcv/closure_hdc_gdp_real",
        "relation": closure.CASES["gdp_real"]["relation"],
    },
}
DIMS = (1, 2, 4, 8, 16, 32)
RANDOM_ARMS = closure.RANDOM_ARMS
ARMS = ("null", *RANDOM_ARMS, "exact", "dep-goal",
        *(f"hdc-{dim}" for dim in DIMS))
WALL_LIMIT = 120


def prepare_tasks():
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "tasks.tsv"
    if path.exists():
        return load_tasks()
    rows = []
    for case, config in CASES.items():
        relation = config["relation"]
        facts = []
        with (config["work"] / "runs/null/chain.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                fact = row["derived_fact"]
                if fact.startswith(relation + "("):
                    facts.append(fact)
        for quartile in (25, 50, 75, 100):
            rank = (len(facts) * quartile + 99) // 100
            rows.append({
                "task_id": f"{case}-q{quartile}",
                "case": case,
                "quartile": quartile,
                "null_rank": rank,
                "relation": relation,
                "spec": facts[rank - 1],
            })
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_tasks():
    with (WORK / "tasks.tsv").open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def run_bounded(command, output):
    resource_path = output / "resource.json"
    if resource_path.exists():
        saved = json.loads(resource_path.read_text())
        print(f"skip {output.parent.name}/{output.name}: {saved['status']}", flush=True)
        return
    bounded = [
        "python3", str(BOUNDED), "--log", str(output / "run.log"),
        "--result", str(resource_path), "--timeout-sec", str(WALL_LIMIT + 10),
        "--memory-gb", "256", "--system-memory-gb", "256", "--", *map(str, command),
    ]
    print(f"run {output.parent.name}/{output.name}", flush=True)
    subprocess.run(bounded, cwd=ROOT, check=False)


def run_arm(task, arm):
    case = CASES[task["case"]]
    output = WORK / "runs" / task["task_id"] / arm
    if arm == "dep-goal":
        command = [
            case["work"] / "gar_reason", "--mode", "chase", "--engine", "cpu",
            "--csr", case["work"] / "csr", "--rules", case["work"] / "rules",
            "--goal", task["spec"], "--goal-early-stop", "--out", output,
            "--print", "0", "--threads", "1", "--max-rounds", "100",
            "--max-derivations", "1000000000", "--max-matches", "1000000000",
            "--no-matches",
        ]
    else:
        scorer = "hdc" if arm.startswith("hdc-") else "null" if arm.startswith("random") else arm
        policy = "random" if arm.startswith("random") else "deterministic"
        policy_seed = int(arm.split("-s")[1]) if arm.startswith("random-s") else 7
        dim = int(arm.split("-")[1]) if scorer == "hdc" else 128
        hdc_seed = int(arm.split("-s")[1]) if scorer == "hdc" and "-s" in arm else 42
        command = [
            case["work"] / "gar_reason", "--mode", "agent", "--engine", "cpu",
            "--csr", case["work"] / "csr", "--rules", case["work"] / "rules",
            "--goal", task["spec"], "--out", output, "--print", "0",
            "--search-direction", "forward", "--policy", policy,
            "--scorer", scorer, "--star-order", "goal", "--budget", "1000000000",
            "--wall-limit", str(WALL_LIMIT), "--max-candidates-per-rule", "1000000000",
            "--fair-interval", "0", "--batch-size", "1",
            "--policy-seed", str(policy_seed), "--hdc-dim", str(dim),
            "--hdc-seed", str(hdc_seed),
        ]
    run_bounded(command, output)


def goal_fact(task):
    inner = task["spec"][len(task["relation"]) + 1:-1]
    src, dst = inner.split(",")
    return src, task["relation"], dst


def aggregate(tasks):
    rows = []
    missing = []
    invalid = []
    for task in tasks:
        reference = closure.read_closure(
            CASES[task["case"]]["work"] / "chase" / "closure_edges.tsv")
        assert goal_fact(task) in reference
        for arm in ARMS:
            output = WORK / "runs" / task["task_id"] / arm
            resource_path = output / "resource.json"
            summary_path = output / "summary.yaml"
            if not resource_path.exists() or not summary_path.exists():
                missing.append(f"{task['task_id']}/{arm}")
                continue
            resource = json.loads(resource_path.read_text())
            summary = closure.yaml_summary(summary_path)
            dep_goal = arm == "dep-goal"
            valid = (resource["status"] == "completed" and
                     resource["returncode"] == 0 and
                     (summary.get("goal_hit") == "true" if dep_goal else
                      summary.get("goal_derived") == "true" and
                      summary.get("termination") == "goal"))
            key = f"{task['task_id']}/{arm}"
            if not valid:
                invalid.append(key)
            derived = closure.number(summary, "derived_total" if dep_goal else "derived")
            rows.append({
                "task_id": task["task_id"],
                "case": task["case"],
                "quartile": int(task["quartile"]),
                "null_rank": int(task["null_rank"]),
                "arm": arm,
                "policy": "dep-goal" if dep_goal else "random" if arm.startswith("random") else "deterministic",
                "scorer": "hdc" if arm.startswith("hdc-") else "null" if arm.startswith("random") else arm,
                "dim": int(arm.split("-")[1]) if arm.startswith("hdc-") else 0,
                "valid_goal": int(valid),
                "termination": summary.get("termination", "goal" if summary.get("goal_hit") == "true" else "missing"),
                "wall_sec": resource["wall_sec"],
                "execution_ms": closure.number(summary, "execution_cost_ms"),
                "derived": int(derived),
                "matches": int(closure.number(summary, "embeddings_total" if dep_goal else "match_embeddings")),
                "scored_candidates": int(closure.number(summary, "scored_candidates")),
                "score_calls": int(closure.number(summary, "score_calls")),
                "score_wall_ms": closure.number(summary, "score_wall_ms"),
                "selection_wall_ms": closure.number(summary, "selection_wall_ms"),
                "selections": int(closure.number(summary, "select_events")),
                "suspend_events": int(closure.number(summary, "suspend_events")),
                "revive_events": int(closure.number(summary, "revive_events")),
                "proof_cost": closure.number(summary, "proof_cost"),
                "candidate_caps": int(closure.number(summary, "candidate_caps")),
                "peak_rss_gib": resource["peak_tree_rss_bytes"] / (1 << 30),
            })
    planned = len(tasks) * len(ARMS)
    report = {
        "status": ("complete" if not missing and not invalid else
                   "incomplete" if missing else "complete_with_failures"),
        "planned_runs": planned,
        "observed_runs": len(rows),
        "missing_runs": missing,
        "invalid_runs": invalid,
        "arms": ARMS,
        "rows": rows,
    }
    (WORK / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    closure.open_scoring.shared.write_tsv(WORK / "rows.tsv", rows)
    print(json.dumps({"status": report["status"], "planned_runs": planned,
                      "observed_runs": len(rows), "missing": len(missing),
                      "invalid": invalid}, indent=2), flush=True)


def main():
    global WORK
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "smoke", "run", "aggregate", "all"),
                        default="all")
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    WORK = args.work.resolve()
    tasks = prepare_tasks()
    if args.phase == "smoke":
        selected = [task for task in tasks if int(task["quartile"]) == 100]
        for task in selected:
            for arm in ARMS:
                run_arm(task, arm)
    elif args.phase in ("run", "all"):
        for task in tasks:
            for arm in ARMS:
                run_arm(task, arm)
    if args.phase != "prepare":
        aggregate(tasks)


if __name__ == "__main__":
    main()
