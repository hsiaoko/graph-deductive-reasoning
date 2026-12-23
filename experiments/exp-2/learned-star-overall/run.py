#!/usr/bin/env python3
"""Run the four-dataset forward learned-star experiment."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import random
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import star_quality

ROOT = Path(__file__).resolve().parents[3]
BIN = ROOT / "build/bin/gar_reason"
TRAIN_BIN = ROOT / "build/bin/gar_train_policy"
WORK_ROOT = ROOT / ".work_hdcv/exp2_learned_star_overall"
SEEDS = (7, 13, 42)
WALL_LIMIT = 900
FIELDS = ["goal_id", "round", "stratum", "relation", "src", "dst", "spec"]


@dataclass(frozen=True)
class Dataset:
    name: str
    csr: Path
    rules: Path
    closure: Path
    teacher_direction: str = "forward"
    complete_ground_truth: bool = True
    allow_mixed_graph_fingerprints: bool = False

    @property
    def work(self):
        return WORK_ROOT / self.name


DATASETS = {
    "finreflectkg": Dataset(
        "finreflectkg", Path("/ssd_data/zhuxk/graphs/KG/finreflectkg/immutable_csr"),
        Path("/ssd_data/zhuxk/graphs/KG/finreflectkg/rules"),
        Path("/tmp/fin_chase/closure_edges.tsv")),
    "dbpedia": Dataset(
        "dbpedia", ROOT / ".work_hdcv/dbpedia_exp1/csr",
        ROOT / ".work_hdcv/dbpedia_exp1/rules_all",
        ROOT / ".work_hdcv/dbpedia_exp1/baseline/chase/closure_edges.tsv",
        complete_ground_truth=False),
    "biokg": Dataset(
        "biokg", Path("/ssd_data/zhuxk/graphs/KG/ogbl-biokg/immutable_csr"),
        ROOT / ".work_hdcv/biokg_hdc_pool/rules",
        ROOT / ".work_hdcv/biokg_hdc_pool/chase/closure_edges.tsv"),
    "dblp": Dataset(
        "dblp", Path("/ssd_data/zhuxk/graphs/KG/dblp/immutable_csr"),
        Path("/ssd_data/zhuxk/graphs/KG/dblp/rules"),
        Path("/ssd_data/zhuxk/graphs/KG/dblp/chase/closure_edges.tsv"),
        teacher_direction="hybrid", complete_ground_truth=False,
        allow_mixed_graph_fingerprints=True),
}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stable(value, salt):
    return hashlib.sha256(f"{salt}|{value}".encode()).hexdigest()


def read_goals(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_goals(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t",
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for index, row in enumerate(rows):
            row = dict(row)
            row.setdefault("goal_id", f"g{index:03d}")
            row.setdefault("stratum", "round1" if int(row["round"]) == 1 else
                           ("round2" if int(row["round"]) == 2 else "deep"))
            writer.writerow(row)


def closure_rows(path):
    with path.open() as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 5:
                yield {"src": fields[0], "relation": fields[1], "dst": fields[2],
                       "round": fields[3], "spec": f"{fields[1]}({fields[0]},{fields[2]})"}


def copy_split(source, destination):
    rows = read_goals(source)
    write_goals(destination, rows)
    return rows


def prepare_finreflectkg(dataset):
    rng = random.Random(20261124)
    by_round = {}
    for row in closure_rows(dataset.closure):
        by_round.setdefault(int(row["round"]), []).append(row)
    quota = {1: 8, 2: 8, 3: 8, 4: 8, 5: 8, 6: 6, 7: 4}
    test = []
    for round_no, count in quota.items():
        pool = by_round[round_no]
        rng.shuffle(pool)
        test.extend(pool[:count])
    test_specs = {row["spec"] for row in test}
    validation, train = [], []
    for round_no in (1, 2, 3):
        group = [row for row in by_round[round_no]
                 if row["spec"] not in test_specs]
        group.sort(key=lambda row: stable(row["spec"], "fin-star-validation-v1"))
        validation.extend(group[:10])
        train.extend(group[10:50])
    if len(train) != 120 or len(validation) != 30:
        raise RuntimeError("FinReflectKG split does not provide 120 train and 30 validation goals")
    return test, train, validation


def prepare_biokg(dataset):
    source = ROOT / ".work_hdcv/biokg_hdc_pool/goals.tsv"
    test = read_goals(source)
    excluded = {row["spec"] for row in test}
    groups = {}
    for row in closure_rows(dataset.closure):
        if row["spec"] in excluded:
            continue
        stratum = "round1" if int(row["round"]) == 1 else (
            "round2" if int(row["round"]) == 2 else "deep")
        row["stratum"] = stratum
        groups.setdefault(stratum, []).append(row)
    train, validation = [], []
    for stratum in ("round1", "round2", "deep"):
        group = groups[stratum]
        group.sort(key=lambda row: stable(row["spec"], "biokg-star-split-v1"))
        validation.extend(group[:8])
        train.extend(group[8:24])
    return test, train, validation


def prepare_dblp(dataset):
    test = read_goals(ROOT / "experiments/overall-performance/dblp/work/test_goals.tsv")
    excluded = {row["spec"] for row in test}
    pool = [row for row in closure_rows(dataset.closure)
            if int(row["round"]) == 1 and row["spec"] not in excluded]
    pool.sort(key=lambda row: stable(row["spec"], "dblp-star-split-v1"))
    validation, train = pool[:12], pool[12:36]
    if len(train) != 24 or len(validation) != 12:
        raise RuntimeError("DBLP does not have enough round1 teacher goals")
    return test, train, validation


def prepare(dataset):
    dataset.work.mkdir(parents=True, exist_ok=True)
    if dataset.name == "dbpedia":
        source = ROOT / ".work_hdcv/dbpedia_exp1"
        test = copy_split(source / "test_goals.tsv", dataset.work / "test_goals.tsv")
        train = copy_split(source / "train_goals.tsv", dataset.work / "train_goals.tsv")
        validation = copy_split(source / "validation_goals.tsv",
                                dataset.work / "validation_goals.tsv")
    else:
        if dataset.name == "finreflectkg":
            test, train, validation = prepare_finreflectkg(dataset)
        elif dataset.name == "biokg":
            test, train, validation = prepare_biokg(dataset)
        else:
            test, train, validation = prepare_dblp(dataset)
        write_goals(dataset.work / "test_goals.tsv", test)
        write_goals(dataset.work / "train_goals.tsv", train)
        write_goals(dataset.work / "validation_goals.tsv", validation)
    specs = [row["spec"] for row in test + train + validation]
    if len(specs) != len(set(specs)):
        raise RuntimeError(f"{dataset.name}: goal splits overlap")
    atomic_json(dataset.work / "split_manifest.json", {
        "test": len(test), "train": len(train), "validation": len(validation),
        "test_sha256": sha256(dataset.work / "test_goals.tsv"),
        "train_sha256": sha256(dataset.work / "train_goals.tsv"),
        "validation_sha256": sha256(dataset.work / "validation_goals.tsv"),
        "complete_ground_truth": dataset.complete_ground_truth,
    })
    print(f"[{dataset.name}] test={len(test)} train={len(train)} validation={len(validation)}",
          flush=True)


def parse_summary(path):
    values = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        if not line or line[0].isspace() or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip('"')
        if value in ("true", "false"):
            values[key] = value == "true"
        else:
            try:
                values[key] = int(value)
            except ValueError:
                try:
                    values[key] = float(value)
                except ValueError:
                    values[key] = value
    return values


def run_process(command, output, timeout, required="summary.yaml", allow_timeout=True):
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / "record.json"
    command = list(map(str, command))
    digest = hashlib.sha256("\0".join(command).encode()).hexdigest()
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record.get("command_sha256") == digest:
            if record.get("status") == "external_timeout" and allow_timeout:
                return record
            if record.get("status") == "completed" and record.get("returncode") == 0 \
                    and (output / required).exists():
                return record
    started = time.monotonic()
    try:
        with (output / "run.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        record = {"status": "completed", "returncode": result.returncode,
                  "external_timeout": False}
    except subprocess.TimeoutExpired:
        record = {"status": "external_timeout", "returncode": None,
                  "external_timeout": True}
    record.update(command=command, command_sha256=digest,
                  wall_seconds=time.monotonic() - started)
    atomic_json(record_path, record)
    if record["status"] == "completed" and record["returncode"] != 0:
        raise RuntimeError(f"command failed; see {output / 'run.log'}")
    if not allow_timeout and record["status"] != "completed":
        raise RuntimeError(f"command timed out; see {output / 'run.log'}")
    return record


def agent_command(dataset, goal, output, policy, seed, trace=False):
    command = [
        BIN, "--mode", "agent", "--engine", "cpu",
        "--search-direction", dataset.teacher_direction,
        "--csr", dataset.csr, "--rules", dataset.rules,
        "--goal", goal["spec"], "--out", output, "--print", "0",
        "--policy", policy, "--scorer", "exact", "--star-order", "goal",
        "--budget", "1000000000", "--wall-limit", str(WALL_LIMIT),
        "--max-candidates-per-rule", "10000000", "--fair-interval", "0",
        "--batch-size", "1", "--policy-seed", str(seed),
        "--hdc-seed", "42", "--hdc-dim", "128",
        "--alpha", "1", "--beta", "1", "--lambda", "0",
        "--diversity-weight", "0.1", "--branch-weight", "0.2",
    ]
    if trace:
        command += ["--policy-trace", output / "policy_trace.json",
                    "--policy-trace-negatives", "64"]
    return command


def trace(dataset, limit=0):
    train = read_goals(dataset.work / "train_goals.tsv")
    validation = read_goals(dataset.work / "validation_goals.tsv")
    jobs = [(goal, policy) for goal in train
            for policy in ("deterministic", "random")]
    jobs += [(goal, "deterministic") for goal in validation]
    if limit:
        jobs = jobs[:limit]
    for index, (goal, policy) in enumerate(jobs):
        output = dataset.work / "traces" / goal["goal_id"] / policy
        if (output / "policy_trace.json").exists():
            continue
        run_process(agent_command(dataset, goal, output, policy, 7, trace=True),
                    output, WALL_LIMIT + 60, required="policy_trace.json")
        if index % 10 == 0:
            print(f"[{dataset.name}] traces {index + 1}/{len(jobs)}", flush=True)


def train(dataset):
    train_goals = read_goals(dataset.work / "train_goals.tsv")
    manifest_path = dataset.work / "star/star_training_manifest.json"
    if not manifest_path.exists():
        manifest = star_quality.learn(
            dataset.rules, dataset.csr, dataset.work / "traces",
            [row["goal_id"] for row in train_goals], dataset.work / "star",
            dataset.allow_mixed_graph_fingerprints)
        print(f"[{dataset.name}] star quality trained on "
              f"{len(manifest['successful_train_goals'])} goals", flush=True)
    model = dataset.work / "model/relevance.meta"
    if not model.exists():
        command = [
            TRAIN_BIN, "--csr", dataset.csr, "--rules", dataset.rules,
            "--traces", dataset.work / "traces",
            "--test-goals", dataset.work / "test_goals.tsv",
            "--validation-goals", dataset.work / "validation_goals.tsv",
            "--out", model, "--hdc-dim", "128", "--hdc-seed", "42",
            "--hidden", "32", "--label", "proof", "--label-gamma", "0.5",
            "--ranking", "--pairs-per-positive", "8", "--epochs", "50",
            "--batch-size", "64", "--seed", "42",
        ]
        if dataset.allow_mixed_graph_fingerprints:
            command += ["--allow-mixed-graph-fingerprints"]
        record = run_process(command, dataset.work / "model_train", 14400,
                             required=model, allow_timeout=False)
        if not model.exists():
            raise RuntimeError(f"{dataset.name}: candidate model was not produced; see {record}")


def batch_command(dataset, method, split, output, seed, quality_max=None):
    learned_rules = dataset.work / "star/rules_learned_quality"
    rules = learned_rules if method in ("learned-star", "hybrid-star") else dataset.rules
    policy = "learned" if method == "learned" else (
        "random" if method == "random" else "deterministic")
    command = [
        BIN, "--mode", "agent-batch", "--engine", "cpu",
        "--search-direction", "forward", "--csr", dataset.csr, "--rules", rules,
        "--tasks", dataset.work / f"{split}_goals.tsv", "--out", output,
        "--workers", "1", "--policy", policy, "--scorer", "exact",
        "--star-order", "goal", "--budget", "1000000000",
        "--wall-limit", str(WALL_LIMIT), "--max-candidates-per-rule", "10000000",
        "--fair-interval", "0", "--batch-size", "1", "--policy-seed", str(seed),
        "--hdc-seed", "42", "--hdc-dim", "128",
        "--alpha", "1", "--beta", "1", "--lambda", "0",
        "--diversity-weight", "0.1", "--branch-weight", "0.2",
    ]
    if method == "learned":
        command += ["--relevance-model", dataset.work / "model/relevance.meta",
                    "--learned-handcrafted-weight", "0", "--learned-relevance-weight", "1"]
    if method in ("learned-star", "hybrid-star"):
        command += ["--use-confidence", "--nu2", "0",
                    "--proof-star-model", dataset.work / "star/proof_star.meta",
                    "--proof-star-weight", "1", "--proof-star-min-cost", "0"]
    if quality_max is not None:
        command += ["--proof-star-baseline-quality-max", str(quality_max)]
    if dataset.complete_ground_truth:
        command += ["--gt", dataset.closure.parent]
    return command


def run_batch(dataset, method, split, seed, quality_max=None):
    output = dataset.work / split / method / f"seed{seed}"
    command = batch_command(dataset, method, split, output, seed, quality_max)
    run_process(command, output, len(read_goals(dataset.work / f"{split}_goals.tsv")) *
                (WALL_LIMIT + 60), required="summary.yaml")
    return output


def closure_facts(path):
    facts = set()
    if not path.exists():
        return facts
    with path.open() as stream:
        for line in stream:
            if line.startswith("# src\t"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3:
                facts.add((fields[0], fields[1], fields[2]))
    return facts


def collect(output, goals, dep_only=False, ground_truth=None):
    rows = []
    for goal in goals:
        directory = output / goal["goal_id"]
        summary = parse_summary(directory / "summary.yaml")
        record_path = directory / "record.json" if dep_only else output / "record.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else {}
        observed = bool(summary)
        if dep_only:
            hit = summary.get("goal_hit") is True
            derived = int(summary.get("derived_total", 0))
            evaluations = None
        else:
            hit = summary.get("goal_derived") is True
            derived = int(summary.get("derived", 0))
            evaluations = int(summary.get("evaluate_events", 0))
        soundness = None
        if ground_truth is not None and (directory / "closure_edges.tsv").exists():
            soundness = closure_facts(directory / "closure_edges.tsv") <= ground_truth
        rows.append({
            "goal_id": goal["goal_id"], "round": int(goal["round"]),
            "stratum": goal["stratum"], "observed": observed, "hit": hit,
            "wall": float(summary.get("wall_seconds", record.get("wall_seconds", 0))),
            "derived": derived, "evaluations": evaluations,
            "caps": int(summary.get("candidate_caps", 0)),
            "soundness": soundness,
            "proof_star_baseline_quality": float(
                summary.get("proof_star_baseline_quality", 0)),
            "proof_star_active": summary.get("proof_star_active") is True,
        })
    return rows


def metrics(rows, goal_count=None):
    goal_count = len(rows) if goal_count is None else goal_count
    return {"goals": goal_count, "observed": sum(row["observed"] for row in rows),
            "hits": sum(row["hit"] for row in rows),
            "eligible_efficiency": len(rows) == goal_count and
                                   all(row["hit"] for row in rows),
            "wall_sum": sum(row["wall"] for row in rows),
            "derived_sum": sum(row["derived"] for row in rows),
            "caps": sum(row["caps"] for row in rows),
            "soundness_verified": sum(row.get("soundness") is not None for row in rows),
            "soundness_pass": sum(row.get("soundness") is True for row in rows),
            "soundness_failures": sum(row.get("soundness") is False for row in rows)}


def compare(left, right):
    pairs = [(a, b) for a, b in zip(left, right) if a["hit"] and b["hit"]]
    return {"paired_hits": len(pairs),
            "right_fewer_derived": sum(b["derived"] < a["derived"] for a, b in pairs),
            "left_fewer_derived": sum(a["derived"] < b["derived"] for a, b in pairs)}


def validate(dataset):
    goals = read_goals(dataset.work / "validation_goals.tsv")
    deterministic = collect(run_batch(dataset, "deterministic", "validation", 7), goals)
    learned = collect(run_batch(dataset, "learned-star", "validation", 7), goals)
    qualities = sorted({row["proof_star_baseline_quality"] for row in learned})
    thresholds = [0.0]
    thresholds.extend((a + b) / 2 for a, b in zip(qualities, qualities[1:]))
    thresholds.append(qualities[-1] + max(1.0, abs(qualities[-1])) * 1e-6)
    grid = []
    for threshold in thresholds:
        rows = [learned[index] if row["proof_star_baseline_quality"] < threshold
                else deterministic[index] for index, row in enumerate(learned)]
        grid.append({"baseline_quality_max": threshold, **metrics(rows, len(goals))})
    selected = min(grid, key=lambda row: (-row["hits"], row["derived_sum"], row["wall_sum"]))
    threshold = selected["baseline_quality_max"]
    hybrid = collect(run_batch(dataset, "hybrid-star", "validation", 7, threshold), goals)
    for index, row in enumerate(learned):
        expected_active = row["proof_star_baseline_quality"] < threshold
        expected = row if expected_active else deterministic[index]
        if hybrid[index]["observed"] and \
                hybrid[index]["proof_star_active"] != expected_active:
            raise RuntimeError(f"{dataset.name}: Hybrid validation used the wrong gate")
        if hybrid[index]["hit"] and expected["hit"] and \
                hybrid[index]["derived"] != expected["derived"]:
            raise RuntimeError(f"{dataset.name}: Hybrid validation does not match gate composition")
    report = {"selected": {"baseline_quality_max": threshold}, "grid": grid,
              "deterministic": metrics(deterministic, len(goals)),
              "learned_star": metrics(learned, len(goals)),
              "hybrid_star": metrics(hybrid, len(goals)),
              "learned_vs_deterministic": compare(deterministic, learned),
              "rows": {"deterministic": deterministic, "learned_star": learned,
                       "hybrid_star": hybrid}}
    atomic_json(dataset.work / "validation_summary.json", report)
    print(f"[{dataset.name}] validation q={threshold:.6g} "
          f"D={report['deterministic']['derived_sum']} "
          f"L={report['learned_star']['derived_sum']} "
          f"H={report['hybrid_star']['derived_sum']}", flush=True)


def run_dep_only(dataset, goal, seed):
    output = dataset.work / "test/dep-only" / f"seed{seed}" / goal["goal_id"]
    command = [BIN, "--mode", "dep-only", "--csr", dataset.csr,
               "--rules", dataset.rules, "--goal", goal["spec"], "--out", output,
               "--max-rounds", "100", "--max-derivations", "1000000000",
               "--max-matches", "1000000000", "--no-matches", "--print", "0"]
    run_process(command, output, WALL_LIMIT + 60)


def test(dataset, seeds, method_seeds=None, include_dep_only=True):
    method_seeds = method_seeds or {}
    goals = read_goals(dataset.work / "test_goals.tsv")
    threshold = json.loads((dataset.work / "validation_summary.json").read_text())[
        "selected"]["baseline_quality_max"]
    for method in ("deterministic", "random", "learned", "learned-star", "hybrid-star"):
        for seed in method_seeds.get(method, seeds):
            run_batch(dataset, method, "test", seed,
                      threshold if method == "hybrid-star" else None)
        print(f"[{dataset.name}] test {method} complete", flush=True)
    if include_dep_only:
        for goal in goals:
            for seed in method_seeds.get("dep-only", seeds):
                run_dep_only(dataset, goal, seed)
        print(f"[{dataset.name}] test dep-only complete", flush=True)


def aggregate(dataset, seeds, method_seeds=None, methods=None):
    method_seeds = method_seeds or {}
    goals = read_goals(dataset.work / "test_goals.tsv")
    if methods is None:
        methods = ("dep-only", "deterministic", "random", "learned",
                   "learned-star", "hybrid-star")
    seed_sets = {method: method_seeds.get(method, seeds) for method in methods}
    report = {"dataset": dataset.name, "goals": len(goals), "seeds": list(seeds),
              "method_seeds": {method: list(seed_sets[method]) for method in methods},
              "complete_ground_truth": dataset.complete_ground_truth,
              "methods": {}, "per_goal": {}}
    ground_truth = closure_facts(dataset.closure) if dataset.complete_ground_truth else None
    medians = {}
    for method in methods:
        by_seed = []
        panel_walls = []
        for seed in seed_sets[method]:
            output = dataset.work / "test" / method / f"seed{seed}"
            by_seed.append(collect(output, goals, dep_only=method == "dep-only",
                                   ground_truth=ground_truth))
            record_path = output / "record.json"
            if method != "dep-only" and record_path.exists():
                panel_walls.append(json.loads(record_path.read_text())["wall_seconds"])
        goal_rows = []
        for index, goal in enumerate(goals):
            observations = [rows[index] for rows in by_seed]
            numeric = lambda key: statistics.median(row[key] for row in observations
                                                   if row[key] is not None)
            soundness = None
            if any(row["soundness"] is False for row in observations):
                soundness = False
            elif all(row["soundness"] is True for row in observations):
                soundness = True
            row = {"goal_id": goal["goal_id"], "round": int(goal["round"]),
                   "stratum": goal["stratum"],
                   "observed": all(row["observed"] for row in observations),
                   "hit": all(row["hit"] for row in observations),
                   "wall": numeric("wall"), "derived": numeric("derived"),
                   "caps": sum(row["caps"] for row in observations),
                   "soundness": soundness,
                   "proof_star_active": any(row["proof_star_active"]
                                            for row in observations)}
            goal_rows.append(row)
        medians[method] = goal_rows
        report["methods"][method] = metrics(goal_rows, len(goals))
        report["methods"][method]["panel_end_to_end_wall"] = (
            statistics.median(panel_walls) if panel_walls
            else report["methods"][method]["wall_sum"])
        report["per_goal"][method] = goal_rows
    if "learned-star" in medians:
        report["learned_vs_deterministic"] = compare(
            medians["deterministic"], medians["learned-star"])
    if "hybrid-star" in report["methods"]:
        hybrid = report["methods"]["hybrid-star"]
        report["hybrid_best_overall"] = hybrid["eligible_efficiency"] and all(
            hybrid[metric] < report["methods"][other][metric]
            for metric in ("derived_sum", "wall_sum")
            for other in ("deterministic", "learned-star"))
    atomic_json(dataset.work / "summary.json", report)
    return report


def combined(reports):
    lines = ["# Four-dataset learned-star experiment", "",
             "Numeric per-goal values are medians across seeds. Only full-hit methods are eligible for efficiency claims.", "",
             "| Dataset | Method | Hits | Derived | Exec wall s | Panel wall s | Sound | Eligible |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for report in reports:
        for method, row in report["methods"].items():
            sound = (f"{row['soundness_pass']}/{row['soundness_verified']}"
                     if row["soundness_verified"] else "N/A")
            lines.append(f"| {report['dataset']} | {method} | {row['hits']}/{report['goals']} | "
                         f"{row['derived_sum']} | {row['wall_sum']:.3f} | "
                         f"{row['panel_end_to_end_wall']:.3f} | {sound} | "
                         f"{row['eligible_efficiency']} |")
    lines.append("")
    (ROOT / "experiments/exp-2/learned-star-overall/summary.md").write_text("\n".join(lines))
    atomic_json(ROOT / "experiments/exp-2/learned-star-overall/summary.json", reports)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), required=True)
    parser.add_argument("--phase", choices=("prepare", "trace", "train", "validate",
                                             "test", "aggregate", "all"), required=True)
    parser.add_argument("--trace-limit", type=int, default=0)
    parser.add_argument("--seeds", default="7")
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(","))
    for name in (DATASETS if args.dataset == "all" else (args.dataset,)):
        dataset = DATASETS[name]
        dataset.work.mkdir(parents=True, exist_ok=True)
        lock = (dataset.work / "run.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[{name}] already running; skipping duplicate invocation", flush=True)
            lock.close()
            continue
        try:
            if args.phase in ("prepare", "all"):
                prepare(dataset)
            if args.phase in ("trace", "all"):
                trace(dataset, args.trace_limit)
            if args.phase in ("train", "all"):
                train(dataset)
            if args.phase in ("validate", "all"):
                validate(dataset)
            if args.phase in ("test", "all"):
                test(dataset, seeds)
            if args.phase in ("aggregate", "all"):
                aggregate(dataset, seeds)
                reports = [json.loads((DATASETS[name].work / "summary.json").read_text())
                           for name in DATASETS
                           if (DATASETS[name].work / "summary.json").exists()]
                combined(reports)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()


if __name__ == "__main__":
    main()
