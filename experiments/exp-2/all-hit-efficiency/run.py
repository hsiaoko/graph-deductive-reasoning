#!/usr/bin/env python3
"""Run reference-solved all-hit efficiency benchmarks for FinReflectKG and DBLP."""

import argparse
import fcntl
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "experiments/exp-2/learned-star-overall"
sys.path.insert(0, str(BASE_DIR))
SPEC = importlib.util.spec_from_file_location("learned_star_overall", BASE_DIR / "run.py")
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)

WORK_ROOT = ROOT / ".work_hdcv/exp2_all_hit_efficiency"
OUTPUT_ROOT = ROOT / "experiments/exp-2/all-hit-efficiency"
SELECTION_TEST_SEEDS = {"finreflectkg": (7,), "dblp": (7, 13, 42)}
EXPECTED = {
    "finreflectkg": {"test": 11, "validation": 13},
    "dblp": {"test": 4, "validation": 10},
}
METHODS = ("dep-only", "deterministic", "random", "learned",
           "learned-star", "hybrid-star")


class Benchmark:
    def __init__(self, name):
        source = BASE.DATASETS[name]
        self.name = name
        self.csr = source.csr
        self.rules = source.rules
        self.closure = source.closure
        self.complete_ground_truth = source.complete_ground_truth
        self.allow_mixed_graph_fingerprints = source.allow_mixed_graph_fingerprints
        self.source = source

    @property
    def work(self):
        return WORK_ROOT / self.name


def reference_solved(source, split, seeds):
    goals = BASE.read_goals(source.work / f"{split}_goals.tsv")
    observations = []
    for seed in seeds:
        output = source.work / split / "deterministic" / f"seed{seed}"
        if not (output / "summary.yaml").exists():
            raise RuntimeError(f"missing reference output: {output}")
        observations.append(BASE.collect(output, goals))
    selected = []
    for index, goal in enumerate(goals):
        if all(rows[index]["hit"] for rows in observations):
            selected.append(goal)
    return selected


def prepare(benchmark, rebuild_star=False):
    benchmark.work.mkdir(parents=True, exist_ok=True)
    model = benchmark.work / "model"
    if not model.exists():
        model.symlink_to(benchmark.source.work / "model", target_is_directory=True)
    star = benchmark.work / "star"
    if rebuild_star:
        if star.is_symlink():
            star.unlink()
        if not (star / "star_training_manifest.json").exists():
            train_goals = BASE.read_goals(benchmark.source.work / "train_goals.tsv")
            BASE.star_quality.learn(
                benchmark.source.rules, benchmark.source.csr,
                benchmark.source.work / "traces",
                [row["goal_id"] for row in train_goals], star,
                allow_mixed_graph_fingerprints=benchmark.allow_mixed_graph_fingerprints)
    elif not star.exists():
        star.symlink_to(benchmark.source.work / "star", target_is_directory=True)
    counts = {}
    for split in ("test", "validation"):
        seeds = (SELECTION_TEST_SEEDS[benchmark.name] if split == "test" else (7,))
        rows = reference_solved(benchmark.source, split, seeds)
        if len(rows) != EXPECTED[benchmark.name][split]:
            raise RuntimeError(
                f"{benchmark.name} {split}: expected {EXPECTED[benchmark.name][split]} "
                f"reference-solved goals, found {len(rows)}")
        BASE.write_goals(benchmark.work / f"{split}_goals.tsv", rows)
        counts[split] = len(rows)
    BASE.atomic_json(benchmark.work / "selection_manifest.json", {
        "benchmark": "reference-solved-all-hit-v1",
        "source_work": str(benchmark.source.work),
        "selection_method": "deterministic",
        "selection_test_seeds": list(SELECTION_TEST_SEEDS[benchmark.name]),
        "selection_validation_seeds": [7],
        "star_confidence": "zero_unobserved" if rebuild_star else "legacy_smoothing",
        "wall_limit": BASE.WALL_LIMIT,
        "counts": counts,
        "test_goal_ids": [row["goal_id"] for row in
                          BASE.read_goals(benchmark.work / "test_goals.tsv")],
        "validation_goal_ids": [row["goal_id"] for row in
                                BASE.read_goals(benchmark.work / "validation_goals.tsv")],
        "coverage_dataset_replaced": False,
    })
    print(f"[{benchmark.name}] reference-solved test={counts['test']} "
          f"validation={counts['validation']}", flush=True)


def validate(benchmark):
    goals = BASE.read_goals(benchmark.work / "validation_goals.tsv")
    deterministic = BASE.collect(
        BASE.run_batch(benchmark, "deterministic", "validation", 7), goals)
    learned = BASE.collect(
        BASE.run_batch(benchmark, "learned-star", "validation", 7), goals)
    qualities = sorted({row["proof_star_baseline_quality"] for row in learned})
    thresholds = [0.0]
    thresholds.extend((a + b) / 2 for a, b in zip(qualities, qualities[1:]))
    thresholds.append(qualities[-1] + max(1.0, abs(qualities[-1])) * 1e-6)
    grid = []
    for threshold in thresholds:
        rows = [learned[index] if row["proof_star_baseline_quality"] < threshold
                else deterministic[index] for index, row in enumerate(learned)]
        grid.append({"baseline_quality_max": threshold,
                     **BASE.metrics(rows, len(goals))})
    eligible = [row for row in grid if row["eligible_efficiency"]]
    if not eligible:
        raise RuntimeError(f"{benchmark.name}: no all-hit Hybrid validation configuration")
    selected = min(eligible, key=lambda row: (row["derived_sum"], row["wall_sum"]))
    threshold = selected["baseline_quality_max"]
    hybrid = BASE.collect(
        BASE.run_batch(benchmark, "hybrid-star", "validation", 7, threshold), goals)
    for index, row in enumerate(learned):
        expected_active = row["proof_star_baseline_quality"] < threshold
        expected = row if expected_active else deterministic[index]
        if hybrid[index]["observed"] and \
                hybrid[index]["proof_star_active"] != expected_active:
            raise RuntimeError(f"{benchmark.name}: Hybrid validation used the wrong gate")
        if hybrid[index]["hit"] and expected["hit"] and \
                hybrid[index]["derived"] != expected["derived"]:
            raise RuntimeError(
                f"{benchmark.name}: Hybrid validation does not match gate composition")
    report = {
        "selected": {"baseline_quality_max": threshold},
        "selection": "minimum derived and wall among all-hit configurations only",
        "grid": grid,
        "deterministic": BASE.metrics(deterministic, len(goals)),
        "learned_star": BASE.metrics(learned, len(goals)),
        "hybrid_star": BASE.metrics(hybrid, len(goals)),
        "learned_vs_deterministic": BASE.compare(deterministic, learned),
        "rows": {"deterministic": deterministic, "learned_star": learned,
                 "hybrid_star": hybrid},
    }
    BASE.atomic_json(benchmark.work / "validation_summary.json", report)
    print(f"[{benchmark.name}] all-hit validation q={threshold:.6g} "
          f"D={report['deterministic']['derived_sum']} "
          f"L={report['learned_star']['derived_sum']} "
          f"H={report['hybrid_star']['derived_sum']}", flush=True)


def aggregate(benchmark, seeds, method_seeds=None):
    report = BASE.aggregate(benchmark, seeds, method_seeds=method_seeds)
    report["benchmark"] = "reference-solved-all-hit-v1"
    report["selection_manifest"] = str(benchmark.work / "selection_manifest.json")
    BASE.atomic_json(benchmark.work / "summary.json", report)
    return report


def combined(reports):
    lines = [
        "# Reference-solved all-hit efficiency",
        "",
        "These subsets do not replace the original FinReflectKG and DBLP coverage datasets.",
        "Every method uses the same goals and 900-second per-goal limit. Only all-hit methods have efficiency entries.",
        "Numeric per-goal values are medians across the seeds listed for each method.",
        "",
        "| Dataset | Goals | Method | Seeds | Hits | Derived | Exec wall s | Panel wall s | Sound |",
        "|---|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        for method in METHODS:
            row = report["methods"][method]
            seeds = report.get("method_seeds", {}).get(method, report["seeds"])
            seed_text = ",".join(map(str, seeds))
            sound = (f"{row['soundness_pass']}/{row['soundness_verified']}"
                     if row["soundness_verified"] else "N/A")
            if row["eligible_efficiency"]:
                derived = str(row["derived_sum"])
                wall = f"{row['wall_sum']:.3f}"
                panel = f"{row['panel_end_to_end_wall']:.3f}"
            else:
                derived = wall = panel = "—"
            lines.append(f"| {report['dataset']} | {report['goals']} | {method} | "
                         f"{seed_text} | {row['hits']}/{report['goals']} | {derived} | "
                         f"{wall} | {panel} | {sound} |")
    lines.append("")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "summary.md").write_text("\n".join(lines))
    BASE.atomic_json(OUTPUT_ROOT / "summary.json", reports)


def main():
    global WORK_ROOT, OUTPUT_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("finreflectkg", "dblp", "all"), required=True)
    parser.add_argument("--phase", choices=("prepare", "validate", "test", "aggregate", "all"),
                        required=True)
    parser.add_argument("--seeds", default="7,13,42")
    parser.add_argument("--random-seeds")
    parser.add_argument("--work-root", type=Path, default=WORK_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--rebuild-star", action="store_true")
    args = parser.parse_args()
    WORK_ROOT = args.work_root.resolve()
    OUTPUT_ROOT = args.output_root.resolve()
    seeds = tuple(int(value) for value in args.seeds.split(","))
    method_seeds = ({"random": tuple(int(value) for value in args.random_seeds.split(","))}
                    if args.random_seeds else None)
    reports = []
    for name in (("finreflectkg", "dblp") if args.dataset == "all" else (args.dataset,)):
        benchmark = Benchmark(name)
        benchmark.work.mkdir(parents=True, exist_ok=True)
        lock = (benchmark.work / "run.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[{name}] all-hit benchmark already running", flush=True)
            lock.close()
            continue
        try:
            if args.phase in ("prepare", "all"):
                prepare(benchmark, rebuild_star=args.rebuild_star)
            if args.phase in ("validate", "all"):
                validate(benchmark)
            if args.phase in ("test", "all"):
                BASE.test(benchmark, seeds, method_seeds=method_seeds)
            if args.phase in ("aggregate", "all"):
                reports.append(aggregate(benchmark, seeds, method_seeds=method_seeds))
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
    if reports:
        available = []
        for name in ("finreflectkg", "dblp"):
            path = WORK_ROOT / name / "summary.json"
            if path.exists():
                available.append(json.loads(path.read_text()))
        combined(available)


if __name__ == "__main__":
    main()
