#!/usr/bin/env python3
"""Train at one scale and evaluate the frozen scalability-star panel."""

import argparse
import importlib.util
import json
from pathlib import Path

import prepare

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_scalability_star"
METHOD_SEEDS = {"random": (7,)}
AGENT_METHODS = ("deterministic", "random", "learned", "learned-star", "hybrid-star")


def load_base():
    path = ROOT / "experiments/exp-2/learned-star-overall/run.py"
    spec = importlib.util.spec_from_file_location("learned_star_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = load_base()
BASE_BATCH_COMMAND = BASE.batch_command


class Dataset:
    teacher_direction = "forward"
    complete_ground_truth = False
    allow_mixed_graph_fingerprints = False

    def __init__(self, scale):
        self.scale = scale
        self.name = prepare.GRAPH.scale_name(scale)
        self.csr = prepare.csr_path(scale)
        self.rules = prepare.RULES
        self.closure = self.work / "chase/closure_edges.tsv"

    @property
    def work(self):
        return WORK / self.name


def command64(*args, **kwargs):
    dataset = args[0]
    command = BASE_BATCH_COMMAND(*args, **kwargs)
    index = command.index("--hdc-dim")
    command[index + 1] = "64"
    if dataset.scale != 0.2:
        command.append("--allow-mixed-graph-fingerprints")
    return command


BASE.batch_command = command64
BASE_RUN_BATCH = BASE.run_batch


def run_batch(dataset, method, split, seed, quality_max=None):
    output = dataset.work / split / method / f"seed{seed}"
    record_path = output / "record.json"
    summary_path = output / "summary.yaml"
    expected = len(BASE.read_goals(dataset.work / f"{split}_goals.tsv"))
    if record_path.exists() and summary_path.exists():
        tasks = BASE.parse_summary(summary_path).get("tasks")
        if tasks is not None and int(tasks) != expected:
            record_path.unlink()
    return BASE_RUN_BATCH(dataset, method, split, seed, quality_max)


BASE.run_batch = run_batch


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
    dataset.work.mkdir(parents=True, exist_ok=True)
    if dataset.scale != 0.2:
        source = WORK / "scale02"
        for name in ("model", "star", "validation_summary.json"):
            link((source / name).resolve(), dataset.work / name)
        print(f"[{dataset.name}] frozen scale02 models and validation reused",
              flush=True)
        return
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
    if dataset.scale != 0.2:
        threshold = json.loads((dataset.work / "validation_summary.json").read_text())[
            "selected"]["baseline_quality_max"]
        print(f"[{dataset.name}] frozen HybridStar q={threshold:.6g}", flush=True)
        return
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
    BASE.test(dataset, (7,), METHOD_SEEDS, include_dep_only=False)


def aggregate(dataset, output):
    report = BASE.aggregate(dataset, (7,), METHOD_SEEDS, methods=AGENT_METHODS)
    for method, row in report["methods"].items():
        summary_path = dataset.work / "test" / method / "seed7/summary.yaml"
        if summary_path.exists():
            tasks = BASE.parse_summary(summary_path).get("tasks")
            if tasks is not None and int(tasks) != report["goals"]:
                row["panel_end_to_end_wall"] = None
    BASE.atomic_json(output / "summary.json", report)
    lines = ["| Scale | Method | Hits | Derived | Exec wall s | Panel wall s | Sound |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for method, row in report["methods"].items():
        eligible = row["eligible_efficiency"]
        derived = str(row["derived_sum"]) if eligible else "—"
        wall = f"{row['wall_sum']:.6f}" if eligible else "—"
        panel_wall = row["panel_end_to_end_wall"]
        panel = f"{panel_wall:.6f}" if eligible and panel_wall is not None else "—"
        sound = (f"{row['soundness_pass']}/{row['soundness_verified']}"
                 if row["soundness_verified"] else "N/A")
        lines.append(f"| {dataset.scale} | {method} | {row['hits']}/{report['goals']} | "
                     f"{derived} | {wall} | {panel} | {sound} |")
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train", "validate", "test",
                                             "aggregate", "all"), default="all")
    parser.add_argument("--scale", type=float, default=0.2)
    parser.add_argument("--wall-limit", type=int, default=120)
    parser.add_argument("--csr-dir", type=Path)
    args = parser.parse_args()
    if args.scale not in prepare.GRAPH.SCALES:
        parser.error(f"scale must be selected from {prepare.GRAPH.SCALES}")
    BASE.BIN = ROOT / "build/bin/gar_reason"
    BASE.TRAIN_BIN = ROOT / "build/bin/gar_train_policy"
    BASE.WALL_LIMIT = args.wall_limit
    dataset = Dataset(args.scale)
    if args.csr_dir is not None:
        dataset.csr = args.csr_dir.resolve()
    output = EXPERIMENT / dataset.name
    if args.phase in ("prepare", "all"):
        dataset.work.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            source = EXPERIMENT / "goals" / f"{split}.tsv"
            destination = dataset.work / f"{split}_goals.tsv"
            if not destination.exists():
                destination.hardlink_to(source)
        source = EXPERIMENT / "goals/teacher.tsv"
        destination = dataset.work / "teacher_goals.tsv"
        if not destination.exists():
            destination.hardlink_to(source)
    if args.phase in ("train", "all"):
        train(dataset)
    if args.phase in ("validate", "all"):
        validate(dataset)
    if args.phase in ("test", "all"):
        test(dataset)
    if args.phase in ("aggregate", "all"):
        aggregate(dataset, output)


if __name__ == "__main__":
    main()
