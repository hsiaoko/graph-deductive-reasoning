#!/usr/bin/env python3
"""Train, validate, test, and aggregate one varying-sigma cell."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import prepare

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_varying_sigma"
TEST_METHODS = ("deterministic", "learned", "learned-star", "hybrid-star")


def load_base():
    path = ROOT / "experiments/exp-2/learned-star-overall/run.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("varying_sigma_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = load_base()
BASE_BATCH_COMMAND = BASE.batch_command


class Dataset:
    teacher_direction = "forward"
    complete_ground_truth = False
    allow_mixed_graph_fingerprints = False

    def __init__(self, sigma):
        self.sigma = sigma
        self.name = f"sigma{sigma}"
        self.csr = prepare.CSR
        self.rules = EXPERIMENT / "rules" / self.name
        self.closure = self.work / "chase/closure_edges.tsv"

    @property
    def work(self):
        return WORK / self.name


def command64(*args, **kwargs):
    command = BASE_BATCH_COMMAND(*args, **kwargs)
    index = command.index("--hdc-dim")
    command[index + 1] = "64"
    return command


BASE.batch_command = command64


def link(source, destination):
    if not source.exists():
        raise RuntimeError(f"missing teacher artifact: {source}")
    if destination.is_symlink() and destination.readlink() == source:
        return
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"conflicting teacher artifact: {destination}")
    destination.symlink_to(source)


def write_trace_chain(source, destination):
    rows = ["# step\trule_id\tderived_fact"]
    for line in source.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 5:
            raise RuntimeError(f"malformed closure edge in {source}: {line}")
        src, relation, dst, _, rule_id = fields[:5]
        rows.append(f"{len(rows)}\t{rule_id}\t{relation}({src},{dst})")
    destination.write_text("\n".join(rows) + "\n")


def normalize_traces(dataset, method, goals, output, raw_traces):
    for goal in goals:
        destination = dataset.work / "traces" / goal["goal_id"] / method
        destination.mkdir(parents=True, exist_ok=True)
        link((raw_traces / goal["goal_id"] / "policy_trace.json").resolve(),
             destination / "policy_trace.json")
        link((output / goal["goal_id"] / "summary.yaml").resolve(),
             destination / "summary.yaml")
        chain = output / goal["goal_id"] / "chain.tsv"
        if chain.exists():
            link(chain.resolve(), destination / "chain.tsv")
        else:
            write_trace_chain(output / goal["goal_id"] / "closure_edges.tsv",
                              destination / "chain.tsv")


def generate_teacher(dataset, method, goals):
    output = dataset.work / "teacher" / method / "run"
    raw_traces = dataset.work / "teacher" / method / "raw_traces"
    command = BASE.batch_command(dataset, method, "teacher", output, 7)
    command += ["--policy-trace-dir", raw_traces, "--policy-trace-negatives", "64"]
    BASE.run_process(command, output, len(goals) * (BASE.WALL_LIMIT + 60),
                     required="summary.yaml", allow_timeout=False)
    normalize_traces(dataset, method, goals, output, raw_traces)
    print(f"[{dataset.name}] teacher {method}: {len(goals)} goals", flush=True)


def train(dataset):
    train_goals = BASE.read_goals(dataset.work / "train_goals.tsv")
    validation_goals = BASE.read_goals(dataset.work / "validation_goals.tsv")
    star_manifest = dataset.work / "star/star_training_manifest.json"
    model = dataset.work / "model/relevance.meta"
    if star_manifest.exists() and model.exists():
        print(f"[{dataset.name}] models reused", flush=True)
        return
    generate_teacher(dataset, "deterministic", train_goals + validation_goals)
    generate_teacher(dataset, "random", train_goals)
    if not star_manifest.exists():
        manifest = BASE.star_quality.learn(
            dataset.rules, dataset.csr, dataset.work / "traces",
            [row["goal_id"] for row in train_goals], dataset.work / "star")
        print(f"[{dataset.name}] star trained on "
              f"{len(manifest['successful_train_goals'])} goals", flush=True)
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        command = [
            BASE.TRAIN_BIN, "--csr", dataset.csr, "--rules", dataset.rules,
            "--traces", dataset.work / "traces",
            "--test-goals", dataset.work / "test_goals.tsv",
            "--validation-goals", dataset.work / "validation_goals.tsv",
            "--out", model, "--hdc-dim", "64", "--hdc-seed", "42",
            "--hidden", "32", "--label", "proof", "--label-gamma", "0.5",
            "--ranking", "--pairs-per-positive", "8", "--epochs", "50",
            "--batch-size", "64", "--seed", "42",
        ]
        BASE.run_process(command, dataset.work / "model_train", 14400,
                         required=model, allow_timeout=False)
    print(f"[{dataset.name}] candidate model ready", flush=True)


def validate(dataset):
    BASE.validate(dataset)
    goals = BASE.read_goals(dataset.work / "validation_goals.tsv")
    learned = BASE.collect(BASE.run_batch(dataset, "learned", "validation", 7), goals)
    path = dataset.work / "validation_summary.json"
    report = json.loads(path.read_text())
    report["candidate_learned"] = BASE.metrics(learned, len(goals))
    BASE.atomic_json(path, report)
    print(f"[{dataset.name}] candidate-Learned validation "
          f"{report['candidate_learned']['hits']}/{len(goals)}", flush=True)


def test(dataset):
    threshold = json.loads((dataset.work / "validation_summary.json").read_text())[
        "selected"]["baseline_quality_max"]
    for method in TEST_METHODS:
        BASE.run_batch(dataset, method, "test", 7,
                       threshold if method == "hybrid-star" else None)
        print(f"[{dataset.name}] test {method} complete", flush=True)


def aggregate(dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    report = BASE.aggregate(dataset, (7,), methods=TEST_METHODS)
    BASE.atomic_json(output / "summary.json", report)
    lines = ["| Sigma | Method | Hits | Derived | Exec wall s | Panel wall s | Sound |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for method, row in report["methods"].items():
        eligible = row["eligible_efficiency"]
        derived = str(row["derived_sum"]) if eligible else "—"
        wall = f"{row['wall_sum']:.6f}" if eligible else "—"
        panel = f"{row['panel_end_to_end_wall']:.6f}" if eligible else "—"
        sound = (f"{row['soundness_pass']}/{row['soundness_verified']}"
                 if row["soundness_verified"] else "N/A")
        lines.append(f"| {dataset.sigma} | {method} | {row['hits']}/{report['goals']} | "
                     f"{derived} | {wall} | {panel} | {sound} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sigma", type=int, choices=prepare.SIGMAS, required=True)
    parser.add_argument("--phase", choices=("prepare", "train", "validate", "test",
                                             "aggregate", "all"), default="all")
    parser.add_argument("--wall-limit", type=int, default=120)
    args = parser.parse_args()
    BASE.BIN = ROOT / "build/bin/gar_reason"
    BASE.TRAIN_BIN = ROOT / "build/bin/gar_train_policy"
    BASE.WALL_LIMIT = args.wall_limit
    dataset = Dataset(args.sigma)
    if args.phase in ("prepare", "all"):
        dataset.work.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            source = EXPERIMENT / "goals" / f"{split}.tsv"
            destination = dataset.work / f"{split}_goals.tsv"
            if not destination.exists():
                destination.hardlink_to(source)
        teacher_goals = BASE.read_goals(dataset.work / "train_goals.tsv")
        teacher_goals += BASE.read_goals(dataset.work / "validation_goals.tsv")
        BASE.write_goals(dataset.work / "teacher_goals.tsv", teacher_goals)
    if args.phase in ("train", "all"):
        train(dataset)
    if args.phase in ("validate", "all"):
        validate(dataset)
    if args.phase in ("test", "all"):
        test(dataset)
    if args.phase in ("aggregate", "all"):
        aggregate(dataset, EXPERIMENT / dataset.name)


if __name__ == "__main__":
    main()
