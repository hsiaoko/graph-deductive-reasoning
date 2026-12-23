#!/usr/bin/env python3
"""Evaluate sparse forward panels with unlimited pattern matching."""

import argparse
import csv
import fcntl
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import prepare
import yaml

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_varying_sigma_forward_sparse"
METHODS = ("deterministic", "random", "learned", "learned-star", "hybrid-star")


def load_base():
    path = ROOT / "experiments/exp-2/learned-star-overall/run.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("varying_sigma_sparse_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = load_base()
BASE_BATCH_COMMAND = BASE.batch_command


class Dataset:
    teacher_direction = "forward"
    complete_ground_truth = False
    allow_mixed_graph_fingerprints = False

    def __init__(self, sigma, csr):
        self.sigma = sigma
        self.name = f"sigma{sigma}"
        self.csr = csr
        self.rules = EXPERIMENT / "rules" / self.name
        self.closure = self.work / "chase/closure_edges.tsv"

    @property
    def work(self):
        return WORK / self.name


def command_uncapped(*args, **kwargs):
    dataset = args[0]
    command = BASE_BATCH_COMMAND(*args, **kwargs)
    for option, value in (("--hdc-dim", "64"),
                          ("--max-candidates-per-rule", "0")):
        index = command.index(option)
        command[index + 1] = value
    if dataset.csr == prepare.CSR10:
        command.append("--allow-mixed-graph-fingerprints")
    if dataset.sigma > 96:
        command += ["--rule-order", EXPERIMENT / "orders" / f"{dataset.name}.txt"]
    return command


BASE.batch_command = command_uncapped


def has_only_underivable_goal_errors(dataset, output, expected):
    if dataset.sigma != 6:
        return False
    record_path = output / "record.json"
    summary_path = output / "summary.yaml"
    if not record_path.exists() or not summary_path.exists():
        return False
    record = json.loads(record_path.read_text())
    if record.get("status") != "completed" or record.get("returncode") != 1:
        return False
    summary = yaml.safe_load(summary_path.read_text())
    results = summary.get("results", [])
    errors = [row for row in results if row.get("error")]
    return (summary.get("tasks") == expected and len(results) == expected and
            summary.get("errors") == len(errors) and
            all(row.get("goal_derived") is True or row.get("error") for row in results) and
            all(str(row["error"]).startswith("goal predicate not derivable by any rule:")
                for row in errors))


def run_batch(dataset, method, split, seed, quality_max=None):
    output = dataset.work / split / method / f"seed{seed}"
    record_path = output / "record.json"
    summary_path = output / "summary.yaml"
    expected = len(BASE.read_goals(dataset.work / f"{split}_goals.tsv"))
    if record_path.exists():
        record = json.loads(record_path.read_text())
        expected_misses = has_only_underivable_goal_errors(dataset, output, expected)
        failed = (record.get("status") == "external_timeout" or
                  (record.get("status") == "completed" and record.get("returncode") != 0))
        tasks = BASE.parse_summary(summary_path).get("tasks") if summary_path.exists() else None
        if (failed and not expected_misses) or tasks is None or int(tasks) != expected:
            record_path.unlink(missing_ok=True)
    command = BASE.batch_command(dataset, method, split, output, seed, quality_max)
    try:
        BASE.run_process(command, output, expected * BASE.WALL_LIMIT + 3600,
                         required="summary.yaml", allow_timeout=False)
    except RuntimeError:
        if not has_only_underivable_goal_errors(dataset, output, expected):
            raise
    return output


BASE.run_batch = run_batch


def link(source, destination, directory=False):
    if not source.exists():
        raise RuntimeError(f"missing asset: {source}")
    if destination.is_symlink() and destination.readlink() == source:
        return
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"conflicting asset: {destination}")
    destination.symlink_to(source, target_is_directory=directory)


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
    BASE.write_goals(dataset.work / "teacher_goals.tsv", goals)
    output = dataset.work / "teacher" / method / "run"
    raw_traces = dataset.work / "teacher" / method / "raw_traces"
    command = BASE.batch_command(dataset, method, "teacher", output, 7)
    command += ["--policy-trace-dir", raw_traces, "--policy-trace-negatives", "64"]
    BASE.run_process(command, output, len(goals) * (BASE.WALL_LIMIT + 60) + 1800,
                     required="summary.yaml", allow_timeout=False)
    normalize_traces(dataset, method, goals, output, raw_traces)
    print(f"[{dataset.name}] teacher {method}: {len(goals)} goals", flush=True)


def prepare_cell(dataset):
    frozen = json.loads((EXPERIMENT / "frozen_rules.json").read_text())
    if frozen["match_cap"] != 0 or frozen["match_cap_semantics"] != "unlimited":
        raise RuntimeError("the sparse panel must declare unlimited matching")
    entry = frozen["sigma"][str(dataset.sigma)]
    actual = sorted(path.name for path in dataset.rules.iterdir() if path.is_dir())
    if actual != sorted(entry["rule_ids"]):
        raise RuntimeError(f"{dataset.name}: rule IDs differ from frozen manifest")
    if prepare.digest_rules(dataset.rules, entry["rule_ids"]) != entry["sha256"]:
        raise RuntimeError(f"{dataset.name}: rule digest differs from frozen manifest")
    if dataset.sigma > 96:
        ordered = sorted(entry["rule_ids"],
                         key=lambda rule_id: prepare.stable(
                             "order", frozen["rule_to_source"][rule_id]))
        content = "\n".join(ordered) + "\n"
        order_path = EXPERIMENT / "orders" / f"{dataset.name}.txt"
        order_path.parent.mkdir(exist_ok=True)
        if order_path.exists():
            if order_path.read_text() != content:
                raise RuntimeError(f"conflicting rule order: {order_path}")
        else:
            order_path.write_text(content)
    dataset.work.mkdir(parents=True, exist_ok=True)
    for split, expected in (("train", 16), ("validation", 8), ("test", 12)):
        source = EXPERIMENT / "goals" / f"{split}.tsv"
        destination = dataset.work / f"{split}_goals.tsv"
        if destination.exists():
            if destination.read_bytes() != source.read_bytes():
                raise RuntimeError(f"conflicting {split} goals: {destination}")
        else:
            destination.hardlink_to(source)
        if len(BASE.read_goals(destination)) != expected:
            raise RuntimeError("unexpected goal count")


def train_global(dataset):
    train_goals = BASE.read_goals(dataset.work / "train_goals.tsv")
    validation_goals = BASE.read_goals(dataset.work / "validation_goals.tsv")
    star_manifest = dataset.work / "star/star_training_manifest.json"
    model = dataset.work / "model/relevance.meta"
    if star_manifest.exists() and model.exists():
        print("[global] frozen sigma12 models reused", flush=True)
        return
    if not (dataset.work / "traces/deterministic.complete").exists():
        generate_teacher(dataset, "deterministic", train_goals + validation_goals)
        (dataset.work / "traces/deterministic.complete").touch()
    if not (dataset.work / "traces/random.complete").exists():
        generate_teacher(dataset, "random", train_goals)
        (dataset.work / "traces/random.complete").touch()
    if not star_manifest.exists():
        manifest = BASE.star_quality.learn(
            dataset.rules, dataset.csr, dataset.work / "traces",
            [row["goal_id"] for row in train_goals], dataset.work / "star")
        print(f"[global] star trained on {len(manifest['successful_train_goals'])} goals",
              flush=True)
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
    print("[global] candidate model ready", flush=True)


def reuse_assets(source, dataset):
    if dataset.sigma == source.sigma:
        return
    link(source.work / "model", dataset.work / "model", directory=True)
    star = dataset.work / "star"
    star.mkdir(exist_ok=True)
    for name in ("proof_star.meta", "proof_star.bin"):
        link(source.work / "star" / name, star / name)
    with (source.work / "star/rule_quality.tsv").open() as stream:
        qualities = {row["rule_id"]: row for row in csv.DictReader(stream, delimiter="\t")}
    enriched = star / "rules_learned_quality"
    enriched.mkdir(exist_ok=True)
    rows = []
    for rule_dir in sorted(path for path in dataset.rules.iterdir() if path.is_dir()):
        rule_id = rule_dir.name
        quality = qualities.get(rule_id, {"proof_goals": "0", "proof_facts": "0",
                                          "derived_facts": "0", "confidence": "0.0"})
        target = enriched / rule_id
        target.mkdir(exist_ok=True)
        for name in prepare.RULE_FILES:
            destination = target / name
            if not destination.exists():
                shutil.copyfile(rule_dir / name, destination)
        document = yaml.safe_load((rule_dir / "rule.yaml").read_text())
        document["rule"]["quality"] = {
            "support": int(quality["derived_facts"]),
            "confidence": float(quality["confidence"]),
            "dataset": "varying-sigma-forward-sparse-sigma12-train",
            "miner": "proof-dag-rule-efficiency-v1",
        }
        (target / "rule.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
        rows.append({"rule_id": rule_id, **quality})
    with (star / "rule_quality.tsv").open("w", newline="") as stream:
        fields = ["rule_id", "proof_goals", "proof_facts", "derived_facts", "confidence"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    BASE.atomic_json(star / "star_training_manifest.json", {
        "source": str(source.work / "star/star_training_manifest.json"),
        "rules": len(rows), "frozen_across_sigma": True})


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
    for method in METHODS:
        BASE.run_batch(dataset, method, "test", 7,
                       threshold if method == "hybrid-star" else None)
        print(f"[{dataset.name}] test {method} complete", flush=True)


def audit_multi_step(dataset, report):
    frozen = json.loads((EXPERIMENT / "frozen_rules.json").read_text())
    rule_to_source = frozen["rule_to_source"]
    goals = {row["goal_id"]: row for row in BASE.read_goals(dataset.work / "test_goals.tsv")}
    for method, rows in report["per_goal"].items():
        passed = 0
        uncapped = True
        for row in rows:
            goal = goals[row["goal_id"]]
            target = None
            path = (dataset.work / "test" / method / "seed7" / goal["goal_id"] /
                    "closure_edges.tsv")
            if path.exists():
                for line in path.read_text().splitlines():
                    if line.startswith("#") or not line:
                        continue
                    fields = line.split("\t")
                    if len(fields) >= 5 and fields[0] == f"entity:{goal['src']}" and \
                            fields[1] == goal["relation"] and fields[2] == f"entity:{goal['dst']}":
                        target = fields
            recursive = (target is not None and int(target[3]) > 1 and
                         rule_to_source[target[4]].startswith("core_fw_recursive_"))
            row["multi_step"] = bool(row["hit"] and recursive and row["derived"] > 1)
            passed += row["multi_step"]
            uncapped = uncapped and row["caps"] == 0
        metrics = report["methods"][method]
        metrics["multi_step_pass"] = passed
        metrics["uncapped"] = uncapped
        metrics["panel_under_7200"] = metrics["panel_end_to_end_wall"] < 7200
        metrics["exec_over_10"] = metrics["wall_sum"] > 10
        metrics["eligible_efficiency"] = (metrics["eligible_efficiency"] and uncapped and
                                           passed == report["goals"] and
                                           metrics["panel_under_7200"])
    deterministic = report["methods"]["deterministic"]
    learned = [report["methods"][name] for name in ("learned", "learned-star")]
    report["learned_family_beats_deterministic"] = any(
        row["eligible_efficiency"] and deterministic["eligible_efficiency"] and
        row["derived_sum"] < deterministic["derived_sum"] and
        row["wall_sum"] < deterministic["wall_sum"] and
        row["panel_end_to_end_wall"] < deterministic["panel_end_to_end_wall"] and
        row["wall_sum"] > 10 for row in learned)
    return report


def check_complete(report):
    if report["goals"] != 12 or set(report["methods"]) != set(METHODS):
        raise RuntimeError("unexpected sparse varying-sigma report shape")
    expected_observed = 9 if report["dataset"] == "sigma6" else report["goals"]
    incomplete = {method: row["observed"] for method, row in report["methods"].items()
                  if row["observed"] != expected_observed}
    if incomplete:
        raise RuntimeError(f"incomplete method observations: {incomplete}")
    if report["dataset"] == "sigma6":
        invalid = {method: (row["hits"], row["multi_step_pass"], row["eligible_efficiency"])
                   for method, row in report["methods"].items()
                   if row["hits"] != 9 or row["multi_step_pass"] != 9 or
                   row["eligible_efficiency"]}
        if invalid:
            raise RuntimeError(f"unexpected sigma6 coverage: {invalid}")


def summary_lines(reports):
    lines = ["| Sigma | Method | Hits | Multi-step | Uncapped | Derived | Exec wall s | Panel wall s | Eligible |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for report in reports:
        for method, row in report["methods"].items():
            lines.append(f"| {report['dataset']} | {method} | {row['hits']}/{report['goals']} | "
                         f"{row['multi_step_pass']}/{report['goals']} | "
                         f"{str(row['uncapped']).lower()} | {row['derived_sum']} | "
                         f"{row['wall_sum']:.6f} | {row['panel_end_to_end_wall']:.6f} | "
                         f"{str(row['eligible_efficiency']).lower()} |")
    return lines


def aggregate(dataset, output):
    report = BASE.aggregate(dataset, (7,), methods=METHODS)
    if dataset.sigma == 6:
        for method, rows in report["per_goal"].items():
            batch_path = dataset.work / "test" / method / "seed7/summary.yaml"
            batch = yaml.safe_load(batch_path.read_text())
            errors = {row["id"]: row.get("error", "") for row in batch["results"]}
            for row in rows:
                if not row["observed"]:
                    error = errors.get(row["goal_id"], "")
                    if not error.startswith("goal predicate not derivable by any rule:"):
                        raise RuntimeError(f"unexpected missing observation: {method}/{row['goal_id']}")
                    row["wall"] = 0.0
            panel_wall = report["methods"][method]["panel_end_to_end_wall"]
            report["methods"][method] = BASE.metrics(rows, report["goals"])
            report["methods"][method]["panel_end_to_end_wall"] = panel_wall
    report["graph_scale"] = 1.0
    report["training_graph_scale"] = 0.2
    report["training_sigma"] = 12
    report["csr"] = str(dataset.csr)
    report["wall_limit"] = BASE.WALL_LIMIT
    report["match_cap"] = 0
    audit_multi_step(dataset, report)
    check_complete(report)
    BASE.atomic_json(output / "summary.json", report)
    (output / "summary.md").write_text("\n".join(summary_lines([report])) + "\n")
    combine()


def combine():
    reports = []
    for sigma in prepare.PANEL_SIGMAS:
        path = EXPERIMENT / f"sigma{sigma}/summary.json"
        if path.exists():
            report = json.loads(path.read_text())
            try:
                check_complete(report)
            except RuntimeError:
                print(f"[all] sigma{sigma} awaits its five-method completion run",
                      flush=True)
                continue
            reports.append(report)
    temporary = EXPERIMENT / "summary.md.tmp"
    temporary.write_text("\n".join(summary_lines(reports)) + "\n")
    temporary.replace(EXPERIMENT / "summary.md")
    BASE.atomic_json(EXPERIMENT / "summary.json", reports)
    print(f"[all] combined {len(reports)} sigma cells", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sigma", type=int, choices=prepare.PANEL_SIGMAS)
    parser.add_argument("--phase", choices=("prepare", "train", "pilot", "validate",
                                             "test", "random", "aggregate", "all"),
                        default="all")
    parser.add_argument("--wall-limit", type=int, default=150)
    args = parser.parse_args()
    BASE.BIN = ROOT / "build/bin/gar_reason"
    BASE.TRAIN_BIN = ROOT / "build/bin/gar_train_policy"
    BASE.WALL_LIMIT = args.wall_limit
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another sparse varying-sigma driver is active") from error
        global_dataset = Dataset(12, prepare.CSR02)
        prepare_cell(global_dataset)
        if args.phase in ("train", "pilot", "all"):
            train_global(global_dataset)
        selected = (args.sigma,) if args.sigma is not None else prepare.PANEL_SIGMAS
        for sigma in selected:
            small = Dataset(sigma, prepare.CSR02)
            full = Dataset(sigma, prepare.CSR10)
            prepare_cell(small)
            if args.phase in ("train", "pilot", "all"):
                reuse_assets(global_dataset, small)
            if args.phase in ("pilot", "validate", "all"):
                validate(full)
            if args.phase in ("test", "all"):
                test(full)
            if args.phase == "random":
                BASE.run_batch(full, "random", "test", 7)
                print(f"[{full.name}] test random complete", flush=True)
            if args.phase in ("random", "aggregate", "all"):
                aggregate(full, EXPERIMENT / full.name)


if __name__ == "__main__":
    main()
