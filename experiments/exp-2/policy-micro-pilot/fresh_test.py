#!/usr/bin/env python3
"""Evaluate frozen policies on fresh round-two closure goals."""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("policy_micro", EXPERIMENT / "run.py")
MICRO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MICRO)
BASE = MICRO.BASE


def link(source, destination):
    source = source.resolve()
    if destination.is_symlink() and destination.readlink() == source:
        return
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"conflicting path: {destination}")
    destination.symlink_to(source, target_is_directory=source.is_dir())


def sample_goals(dataset, count, seed):
    excluded = set()
    for split in ("train", "validation", "test"):
        with (dataset.source / "goals" / f"{split}.tsv").open() as stream:
            excluded.update(row["spec"] for row in csv.DictReader(stream, delimiter="\t"))
    candidates = {family: [] for family in dataset.families}
    with dataset.closure.open() as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                continue
            src, relation, dst, round_no = fields[:4]
            spec = f"{relation}({src},{dst})"
            if round_no != "2" or spec in excluded:
                continue
            for family in dataset.families:
                if relation == f"fw_c_{family:02d}":
                    candidates[family].append((src, relation, dst, spec))
                    break
    rows = []
    for family in dataset.families:
        group = candidates[family]
        group.sort(key=lambda row: hashlib.sha256(
            f"{seed}|{row[3]}".encode()).hexdigest())
        if len(group) < count:
            raise RuntimeError(f"family {family} has only {len(group)} fresh round-two goals")
        for index, (src, relation, dst, spec) in enumerate(group[:count]):
            rows.append({"goal_id": f"fresh_f{family}_r2_{index}", "stratum": "round2",
                         "round": 2, "relation": relation, "src": src, "dst": dst,
                         "spec": spec})
    specs = [row["spec"] for row in rows]
    if len(specs) != len(set(specs)) or excluded.intersection(specs):
        raise RuntimeError("fresh goal sample is not disjoint")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-work", type=Path,
                        default=ROOT / ".work_hdcv/policy_hard_dense_pilot/work")
    parser.add_argument("--work-root", type=Path,
                        default=ROOT / ".work_hdcv/policy_hard32_sim1_fresh/work")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "experiments/exp-2/policy-hard32-sim1-fresh")
    parser.add_argument("--goals-per-family", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261214)
    parser.add_argument("--wall-limit", type=int, default=60)
    parser.add_argument("--bin", type=Path,
                        default=ROOT / ".work_hdcv/policy_micro_pilot/build/bin/gar_reason")
    args = parser.parse_args()
    source_work = args.source_work.resolve()
    source_manifest = json.loads((source_work / "split_manifest.json").read_text())
    work = args.work_root.resolve()
    work.mkdir(parents=True, exist_ok=True)
    families = tuple(source_manifest["families"])
    dataset = MICRO.Dataset(Path(source_manifest["source"]), work, families,
                            source_manifest["cc_mode"],
                            source_manifest.get("cc_sim_count", 1))
    dataset.name += "-fresh-round2"
    link(source_work.parent / "rules", dataset.rules)
    link(source_work.parent / "chase", dataset.closure.parent)
    for name in ("model", "star", "selective_hybrid_validation.json"):
        link(source_work / name, work / name)
    rows = sample_goals(dataset, args.goals_per_family, args.sample_seed)
    test_goals = work / "test_goals.tsv"
    BASE.write_goals(test_goals, rows)
    BASE.atomic_json(work / "fresh_test_manifest.json", {
        "source_work": str(source_work), "sample_seed": args.sample_seed,
        "round": 2, "goals_per_family": args.goals_per_family,
        "goals": len(rows), "goal_ids": [row["goal_id"] for row in rows],
        "test_sha256": BASE.sha256(test_goals), "training_reused": True,
        "hybrid_validation_reused": True,
    })
    BASE.BIN = args.bin.resolve()
    BASE.WALL_LIMIT = args.wall_limit
    MICRO.test(dataset)
    BASE.run_batch(dataset, "random", "test", 7)
    for goal in BASE.read_goals(test_goals):
        BASE.run_dep_only(dataset, goal, 7)
    MICRO.METHODS = ("dep-only", *MICRO.METHODS, "random")
    MICRO.aggregate(dataset, args.output_root.resolve())
    print(f"[{dataset.name}] fresh test complete: {len(rows)} goals", flush=True)


if __name__ == "__main__":
    main()
