#!/usr/bin/env python3
"""Run the three-rule-per-family forward-policy pilot."""

import argparse
import csv
import importlib.util
import json
import struct
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "experiments/exp-2/learned-star-overall"
sys.path.insert(0, str(BASE_DIR))
SPEC = importlib.util.spec_from_file_location("learned_star_overall", BASE_DIR / "run.py")
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)

PILOT = ROOT / ".work_hdcv/policy_micro_pilot"
OUTPUT = ROOT / "experiments/exp-2/policy-micro-pilot"
METHODS = ("deterministic", "learned", "learned-star", "selective-hybrid")
HYBRID_GRID = tuple((evidence, prediction)
                    for evidence in (0.25, 0.75)
                    for prediction in (0.55, 0.65))
RULE_NAMES = ("base", "recursive", "cc")


class Dataset:
    teacher_direction = "forward"
    complete_ground_truth = True
    allow_mixed_graph_fingerprints = False

    def __init__(self, source, work, families, cc_mode, cc_sim_count):
        self.source = source
        self.work = work
        self.families = families
        self.cc_mode = cc_mode
        self.cc_sim_count = cc_sim_count
        self.name = f"policy-{len(families)}-family-{cc_mode}{cc_sim_count}-pilot"
        self.csr = source / "immutable_csr"
        self.rules = work.parent / "rules"
        self.closure = work.parent / "chase/closure_edges.tsv"


def write_hard_cc(source, destination, sim_count):
    data = yaml.safe_load((source / "rule.yaml").read_text())
    rule = data["rule"]
    rule["pattern"]["nodes"].append({"id": 3})
    rule["predicates"] = [{
        "kind": "similarity", "method": "jaccard",
        "lhs": {"var": 1, "attr": "dense_0"}, "op": ">=",
        "rhs": {"var": 3, "attr": "dense_0"}, "threshold": 0.25,
    }]
    if sim_count == 3:
        for lhs, rhs, attr in ((0, 3, "dense_1"), (2, 3, "dense_2")):
            rule["predicates"].append({
                "kind": "similarity", "method": "jaccard",
                "lhs": {"var": lhs, "attr": attr}, "op": ">=",
                "rhs": {"var": rhs, "attr": attr}, "threshold": 0.15,
            })
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "rule.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    relation = next(iter(rule["labels"].values()))
    (destination / "csr_offsets.bin").write_bytes(struct.pack("<5I", 0, 1, 2, 3, 3))
    (destination / "csr_indices.bin").write_bytes(struct.pack("<3I", 1, 2, 3))
    (destination / "csr_edge_labels.bin").write_bytes(
        struct.pack("<3I", relation, relation, relation))


def prepare(dataset):
    dataset.work.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset.work / "split_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["families"] != list(dataset.families) or \
                manifest["source"] != str(dataset.source) or \
                manifest.get("cc_mode", "plain") != dataset.cc_mode or \
                manifest.get("cc_sim_count", 1) != dataset.cc_sim_count:
            raise RuntimeError("pilot work directory belongs to another frozen panel")
    dataset.rules.mkdir(parents=True, exist_ok=True)
    for family in dataset.families:
        for name in RULE_NAMES:
            rule_id = f"fw_{name}_{family}"
            source = (dataset.source / "rules/all" / rule_id).resolve()
            destination = dataset.rules / rule_id
            if name == "cc" and dataset.cc_mode == "hard":
                if destination.is_symlink():
                    raise RuntimeError(f"hard cc path is a symlink: {destination}")
                write_hard_cc(source, destination, dataset.cc_sim_count)
                continue
            if destination.is_symlink() and destination.readlink() == source:
                continue
            if destination.exists() or destination.is_symlink():
                raise RuntimeError(f"non-symlink or conflicting rule path: {destination}")
            destination.symlink_to(source, target_is_directory=True)
    for split in ("train", "validation", "test"):
        with (dataset.source / "goals" / f"{split}.tsv").open() as stream:
            rows = [row for row in csv.DictReader(stream, delimiter="\t")
                    if any(row["goal_id"].startswith(f"fw_{family}_")
                           for family in dataset.families)]
        BASE.write_goals(dataset.work / f"{split}_goals.tsv", rows)
    specs = []
    for split in ("train", "validation", "test"):
        specs.extend(row["spec"] for row in
                     BASE.read_goals(dataset.work / f"{split}_goals.tsv"))
    if len(specs) != len(set(specs)):
        raise RuntimeError("pilot goal splits overlap")
    BASE.run_process(
        [BASE.BIN, "--mode", "chase", "--engine", "cpu", "--threads", "1",
         "--max-matches", "1000000000", "--csr", dataset.csr,
         "--rules", dataset.rules, "--out", dataset.closure.parent],
        dataset.closure.parent, 600, required="closure_edges.tsv", allow_timeout=False)
    BASE.atomic_json(manifest_path, {
        "source": str(dataset.source), "families": list(dataset.families),
        "cc_mode": dataset.cc_mode, "cc_sim_count": dataset.cc_sim_count,
        "rules": len(dataset.families) * len(RULE_NAMES),
        "train": len(dataset.families) * 8,
        "validation": len(dataset.families) * 4,
        "test": len(dataset.families) * 4,
        "train_sha256": BASE.sha256(dataset.work / "train_goals.tsv"),
        "validation_sha256": BASE.sha256(dataset.work / "validation_goals.tsv"),
        "test_sha256": BASE.sha256(dataset.work / "test_goals.tsv"),
    })
    print(f"[{dataset.name}] rules={len(dataset.families) * 3} "
          f"train={len(dataset.families) * 8} "
          f"validation={len(dataset.families) * 4} "
          f"test={len(dataset.families) * 4}", flush=True)


def run_selective(dataset, split, evidence, prediction, configuration=None):
    output = dataset.work / split / "selective-hybrid"
    if configuration is not None:
        output /= configuration
    output /= "seed7"
    command = BASE.batch_command(dataset, "learned", split, output, 7)
    policy_index = command.index("--policy")
    command[policy_index + 1] = "selective-hybrid"
    command += ["--hybrid-evidence-max", str(evidence),
                "--hybrid-prediction-min", str(prediction)]
    goal_count = len(BASE.read_goals(dataset.work / f"{split}_goals.tsv"))
    BASE.run_process(command, output, goal_count * (BASE.WALL_LIMIT + 30),
                     required="summary.yaml")


def validate(dataset):
    goals = BASE.read_goals(dataset.work / "validation_goals.tsv")
    deterministic = BASE.collect(
        BASE.run_batch(dataset, "deterministic", "validation", 7), goals,
        ground_truth=BASE.closure_facts(dataset.closure))
    learned = BASE.collect(
        BASE.run_batch(dataset, "learned", "validation", 7), goals,
        ground_truth=BASE.closure_facts(dataset.closure))
    table = []
    for evidence, prediction in HYBRID_GRID:
        configuration = f"e{evidence}_p{prediction}"
        run_selective(dataset, "validation", evidence, prediction, configuration)
        output = dataset.work / "validation/selective-hybrid" / configuration / "seed7"
        table.append({"evidence_max": evidence, "prediction_min": prediction,
                      **BASE.metrics(BASE.collect(output, goals), len(goals))})
    eligible = [row for row in table if row["eligible_efficiency"]]
    selected = (min(eligible, key=lambda row: (row["derived_sum"], row["wall_sum"]))
                if eligible else
                min(table, key=lambda row: (-row["hits"], row["derived_sum"],
                                            row["wall_sum"])))
    report = {"selected": {"evidence_max": selected["evidence_max"],
                           "prediction_min": selected["prediction_min"],
                           "all_hit_validation": bool(eligible)},
              "grid": table,
              "deterministic": BASE.metrics(deterministic, len(goals)),
              "learned": BASE.metrics(learned, len(goals))}
    BASE.atomic_json(dataset.work / "selective_hybrid_validation.json", report)


def test(dataset):
    for method in ("deterministic", "learned", "learned-star"):
        BASE.run_batch(dataset, method, "test", 7)
    selected = json.loads((dataset.work / "selective_hybrid_validation.json").read_text())[
        "selected"]
    run_selective(dataset, "test", selected["evidence_max"],
                  selected["prediction_min"])


def aggregate(dataset, output):
    report = BASE.aggregate(dataset, (7,), methods=METHODS)
    BASE.atomic_json(output / "summary.json", report)
    lines = ["| Method | Hits | Derived | Exec wall s | Sound |",
             "|---|---:|---:|---:|---:|"]
    for method, row in report["methods"].items():
        eligible = row["eligible_efficiency"]
        derived = str(row["derived_sum"]) if eligible else "—"
        wall = f"{row['wall_sum']:.6f}" if eligible else "—"
        sound = f"{row['soundness_pass']}/{row['soundness_verified']}"
        lines.append(f"| {method} | {row['hits']}/{report['goals']} | "
                     f"{derived} | {wall} | {sound} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "trace", "train", "validate",
                                             "test", "aggregate", "all"), required=True)
    parser.add_argument("--families", default="0")
    parser.add_argument("--cc-mode", choices=("plain", "hard"), default="plain")
    parser.add_argument("--cc-sim-count", type=int, choices=(1, 3), default=1)
    parser.add_argument("--dataset-root", type=Path, default=PILOT / "dataset")
    parser.add_argument("--work-root", type=Path, default=PILOT / "work")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--wall-limit", type=int, default=10)
    parser.add_argument("--bin", type=Path, default=PILOT / "build/bin/gar_reason")
    parser.add_argument("--train-bin", type=Path,
                        default=PILOT / "build/bin/gar_train_policy")
    args = parser.parse_args()
    families = tuple(int(value) for value in args.families.split(","))
    if not families or len(set(families)) != len(families) or \
            any(family < 0 or family >= 8 for family in families):
        parser.error("--families must contain unique values in [0, 8)")
    BASE.WALL_LIMIT = args.wall_limit
    BASE.BIN = args.bin.resolve()
    BASE.TRAIN_BIN = args.train_bin.resolve()
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(args.dataset_root.resolve(), args.work_root.resolve(), families,
                      args.cc_mode, args.cc_sim_count)
    if args.phase in ("prepare", "all"):
        prepare(dataset)
    if args.phase in ("trace", "all"):
        BASE.trace(dataset)
    if args.phase in ("train", "all"):
        BASE.train(dataset)
    if args.phase in ("validate", "all"):
        validate(dataset)
    if args.phase in ("test", "all"):
        test(dataset)
    if args.phase in ("aggregate", "all"):
        aggregate(dataset, output)


if __name__ == "__main__":
    main()
