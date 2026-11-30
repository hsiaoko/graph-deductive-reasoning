#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

import run_open_scoring_ablation as open_scoring

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".work_hdcv/rule_gen_hdc_dimensions"
DIMS = (16, 32, 64, 128, 256)
ARMS = {
    f"H{dim}": {"scorer": "hdc", "star_order": "goal", "hdc_dim": dim,
                "hdc_seed": 42}
    for dim in DIMS
}

open_scoring.WORK = WORK
open_scoring.shared.ARMS = ARMS
open_scoring.shared.COMPARISONS = tuple(
    (f"H{dim}", "H16") for dim in DIMS[1:])


def main():
    global WORK
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "run", "aggregate", "all"),
                        default="all")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/bin/gar_reason")
    args = parser.parse_args()
    WORK = args.work.resolve()
    open_scoring.WORK = WORK
    open_scoring.BINARY = args.binary.resolve()
    tasks = open_scoring.load_tasks()
    if args.phase != "aggregate":
        WORK.mkdir(parents=True, exist_ok=True)
        frozen_tasks = WORK / "tasks.tsv"
        if frozen_tasks.exists():
            assert open_scoring.shared.sha256(frozen_tasks) == \
                open_scoring.shared.sha256(open_scoring.TASKS)
        else:
            shutil.copyfile(open_scoring.TASKS, frozen_tasks)
        manifest = {
            "graph": str(open_scoring.open_experiment.CSR),
            "rules": str(open_scoring.open_experiment.RULES),
            "tasks": str(frozen_tasks),
            "ground_truth": str(open_scoring.GT),
            "rules_sha256": open_scoring.shared.sha256_tree(
                open_scoring.open_experiment.RULES),
            "tasks_sha256": open_scoring.shared.sha256(frozen_tasks),
            "binary_sha256": open_scoring.shared.sha256(open_scoring.BINARY),
            "arms": ARMS,
            "budget": open_scoring.shared.BUDGET,
            "wall_limit": open_scoring.shared.WALL_LIMIT,
            "match_cap": open_scoring.shared.MATCH_CAP,
            "engine": "cpu",
            "direction": "forward",
            "policy": "deterministic",
            "enumerate_open": True,
            "policy_seed": 7,
            "hdc_seed": 42,
            "fair_interval": 0,
            "batch_size": 1,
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
            for arm in ARMS:
                open_scoring.run_one(task, arm)
    open_scoring.aggregate(tasks)


if __name__ == "__main__":
    main()
