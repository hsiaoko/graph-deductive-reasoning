#!/usr/bin/env python3
"""Run the depth-matched DBLP policy experiment."""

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

WORK = ROOT / ".work_hdcv/exp2_dblp_deep_policy"
OUTPUT = ROOT / "experiments/exp-2/dblp-deep-policy"
METHODS = ("dep-only", "deterministic", "random", "learned", "selective-hybrid",
           "learned-star", "hybrid-star")
REFERENCE_SEEDS = {"random": (7,), "dep-only": (7,)}
HYBRID_GRID = tuple((evidence, prediction)
                    for evidence in (0.25, 0.50, 0.75, 1.00)
                    for prediction in (0.55, 0.65, 0.75))


class Dataset:
    def __init__(self, rules=None):
        source = BASE.DATASETS["dblp"]
        self.name = "dblp-deep-policy"
        self.csr = source.csr
        self.rules = Path(rules).resolve() if rules is not None else source.rules
        self.closure = source.closure
        self.teacher_direction = source.teacher_direction
        self.complete_ground_truth = source.complete_ground_truth
        self.allow_mixed_graph_fingerprints = source.allow_mixed_graph_fingerprints
        self.source = source

    @property
    def work(self):
        return WORK


def assign_ids(rows, prefix):
    for index, row in enumerate(rows):
        row["goal_id"] = f"{prefix}{index:03d}"
        row["stratum"] = "round2" if int(row["round"]) == 2 else "deep"


def prepare(dataset):
    dataset.work.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset.work / "split_manifest.json"
    if manifest_path.exists():
        print("[dblp-deep-policy] frozen split reused", flush=True)
        return
    excluded = set()
    for split in ("test", "train", "validation"):
        excluded.update(row["spec"] for row in
                        BASE.read_goals(dataset.source.work / f"{split}_goals.tsv"))
    pools = {round_no: [] for round_no in range(2, 6)}
    for row in BASE.closure_rows(dataset.closure):
        round_no = int(row["round"])
        if round_no in pools and row["spec"] not in excluded:
            pools[round_no].append(row)
    test, train, validation = [], [], []
    for round_no, rows in pools.items():
        rows.sort(key=lambda row: BASE.stable(row["spec"], "dblp-deep-policy-v1"))
        if len(rows) < 15:
            raise RuntimeError(f"round {round_no} has fewer than 15 eligible goals")
        test.extend(rows[:6])
        validation.extend(rows[6:9])
        train.extend(rows[9:15])
    assign_ids(test, "t")
    assign_ids(validation, "v")
    assign_ids(train, "r")
    for split, rows in (("test", test), ("train", train), ("validation", validation)):
        BASE.write_goals(dataset.work / f"{split}_goals.tsv", rows)
    specs = [row["spec"] for row in test + train + validation]
    if len(specs) != len(set(specs)) or excluded.intersection(specs):
        raise RuntimeError("DBLP deep-policy goal splits overlap")
    BASE.atomic_json(manifest_path, {
        "benchmark": "dblp-depth-matched-policy-v1",
        "selection": "stable hash before any policy run; no outcome-based filtering",
        "rounds": [2, 3, 4, 5],
        "test_per_round": 6,
        "train_per_round": 6,
        "validation_per_round": 3,
        "test": len(test),
        "train": len(train),
        "validation": len(validation),
        "test_sha256": BASE.sha256(dataset.work / "test_goals.tsv"),
        "train_sha256": BASE.sha256(dataset.work / "train_goals.tsv"),
        "validation_sha256": BASE.sha256(dataset.work / "validation_goals.tsv"),
        "complete_ground_truth": False,
    })
    print(f"[{dataset.name}] test={len(test)} train={len(train)} "
          f"validation={len(validation)}", flush=True)


def run_selective(dataset, split, seed, evidence, prediction, configuration=None):
    output = dataset.work / split / "selective-hybrid"
    if configuration is not None:
        output /= configuration
    output /= f"seed{seed}"
    command = BASE.batch_command(dataset, "learned", split, output, seed)
    policy_index = command.index("--policy")
    command[policy_index + 1] = "selective-hybrid"
    command += ["--hybrid-evidence-max", str(evidence),
                "--hybrid-prediction-min", str(prediction)]
    goal_count = len(BASE.read_goals(dataset.work / f"{split}_goals.tsv"))
    BASE.run_process(command, output, goal_count * (BASE.WALL_LIMIT + 60),
                     required="summary.yaml")
    return output


def validate_selective(dataset):
    full_goals = BASE.read_goals(dataset.work / "validation_goals.tsv")
    full_output = BASE.run_batch(dataset, "deterministic", "validation", 7)
    full_deterministic = BASE.collect(full_output, full_goals)
    solved = [goal for goal, row in zip(full_goals, full_deterministic) if row["hit"]]
    if not solved:
        raise RuntimeError("no Deterministic-solved validation goals for Hybrid tuning")
    BASE.write_goals(dataset.work / "validation_efficiency_goals.tsv", solved)
    BASE.atomic_json(dataset.work / "validation_efficiency_manifest.json", {
        "selection": "Deterministic seed-7 hits on validation only",
        "goal_ids": [row["goal_id"] for row in solved],
        "source_goals": len(full_goals),
        "selected_goals": len(solved),
        "test_goals_used": False,
    })
    goals = BASE.read_goals(dataset.work / "validation_efficiency_goals.tsv")
    deterministic = BASE.collect(
        BASE.run_batch(dataset, "deterministic", "validation_efficiency", 7), goals)
    learned = BASE.collect(
        BASE.run_batch(dataset, "learned", "validation_efficiency", 7), goals)
    table = []
    for evidence, prediction in HYBRID_GRID:
        configuration = f"e{evidence}_p{prediction}"
        output = run_selective(dataset, "validation_efficiency", 7,
                               evidence, prediction, configuration)
        table.append({"evidence_max": evidence, "prediction_min": prediction,
                      **BASE.metrics(BASE.collect(output, goals), len(goals))})
    eligible = [row for row in table if row["eligible_efficiency"]]
    selected = (min(eligible, key=lambda row: (row["derived_sum"], row["wall_sum"]))
                if eligible else
                min(table, key=lambda row: (-row["hits"], row["derived_sum"],
                                            row["wall_sum"])))
    report = {
        "selected": {"evidence_max": selected["evidence_max"],
                     "prediction_min": selected["prediction_min"],
                     "all_hit_validation": bool(eligible)},
        "selection": ("minimum derived and wall among all-hit configurations"
                      if eligible else "maximum coverage; no all-hit configuration"),
        "validation_goals": len(goals),
        "grid": table,
        "deterministic": BASE.metrics(deterministic, len(goals)),
        "learned": BASE.metrics(learned, len(goals)),
        "learned_vs_deterministic": BASE.compare(deterministic, learned),
    }
    BASE.atomic_json(dataset.work / "selective_hybrid_validation.json", report)
    print(f"[{dataset.name}] selective Hybrid "
          f"e={selected['evidence_max']} p={selected['prediction_min']} "
          f"hits={selected['hits']}/{len(goals)}", flush=True)


def test_references(dataset):
    for seed in REFERENCE_SEEDS["random"]:
        BASE.run_batch(dataset, "random", "test", seed)
    print(f"[{dataset.name}] test random complete", flush=True)
    goals = BASE.read_goals(dataset.work / "test_goals.tsv")
    for goal in goals:
        for seed in REFERENCE_SEEDS["dep-only"]:
            BASE.run_dep_only(dataset, goal, seed)
    print(f"[{dataset.name}] test dep-only complete", flush=True)


def test(dataset, seeds, core_only=False, references_only=False):
    if references_only:
        test_references(dataset)
        return
    if not core_only and not (dataset.work / "validation_summary.json").exists():
        BASE.validate(dataset)
    if not (dataset.work / "selective_hybrid_validation.json").exists():
        validate_selective(dataset)
    if core_only:
        for method in ("deterministic", "learned", "learned-star"):
            for seed in seeds:
                BASE.run_batch(dataset, method, "test", seed)
            print(f"[{dataset.name}] test {method} complete", flush=True)
    else:
        BASE.test(dataset, seeds, method_seeds=REFERENCE_SEEDS)
    selected = json.loads((dataset.work / "selective_hybrid_validation.json").read_text())[
        "selected"]
    for seed in seeds:
        run_selective(dataset, "test", seed, selected["evidence_max"],
                      selected["prediction_min"])
    print(f"[{dataset.name}] test selective-hybrid complete", flush=True)


def write_summary(report):
    lines = [
        "# DBLP depth-matched policy experiment",
        "",
        "All 24 frozen goals are retained. Only methods hitting every goal on every configured seed have efficiency entries.",
        "Each method uses the seeds listed in its row. Reduced references use seed 7.",
        "Numeric per-goal values are medians across each method's configured seeds.",
        "",
        "| Method | Seeds | Hits | Derived | Exec wall s | Panel wall s | Sound |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for method, row in report["methods"].items():
        seeds = ",".join(map(str, report["method_seeds"][method]))
        if row["eligible_efficiency"]:
            derived = str(row["derived_sum"])
            wall = f"{row['wall_sum']:.3f}"
            panel = f"{row['panel_end_to_end_wall']:.3f}"
        else:
            derived = wall = panel = "—"
        lines.append(f"| {method} | {seeds} | {row['hits']}/{report['goals']} | "
                     f"{derived} | {wall} | {panel} | N/A |")
    lines.append("")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "summary.md").write_text("\n".join(lines))
    BASE.atomic_json(OUTPUT / "summary.json", report)


def main():
    global WORK, OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "trace", "train", "validate",
                                             "test", "aggregate", "all"), required=True)
    parser.add_argument("--seeds", default="7")
    parser.add_argument("--rules")
    parser.add_argument("--work-root", type=Path, default=WORK)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--wall-limit", type=int, default=BASE.WALL_LIMIT)
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument("--with-references", action="store_true")
    args = parser.parse_args()
    if args.references_only and (args.with_references or args.phase != "test"):
        parser.error("--references-only is only valid with --phase test")
    WORK = args.work_root.resolve()
    OUTPUT = args.output_root.resolve()
    BASE.WALL_LIMIT = args.wall_limit
    seeds = tuple(int(value) for value in args.seeds.split(","))
    dataset = Dataset(args.rules)
    dataset.work.mkdir(parents=True, exist_ok=True)
    lock = (dataset.work / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[dblp-deep-policy] already running", flush=True)
        lock.close()
        return
    try:
        if args.phase in ("prepare", "all"):
            prepare(dataset)
        if args.phase in ("trace", "all"):
            BASE.trace(dataset)
        if args.phase in ("train", "all"):
            BASE.train(dataset)
        if args.phase in ("validate", "all"):
            validate_selective(dataset)
            if not args.core_only:
                BASE.validate(dataset)
        if args.phase in ("test", "all"):
            test(dataset, seeds, core_only=args.core_only,
                 references_only=args.references_only)
        if args.phase in ("aggregate", "all"):
            if args.with_references:
                methods = ("dep-only", "deterministic", "random", "learned",
                           "learned-star", "selective-hybrid")
            elif args.core_only:
                methods = ("deterministic", "learned", "learned-star",
                           "selective-hybrid")
            else:
                methods = METHODS
            report = BASE.aggregate(dataset, seeds, method_seeds=REFERENCE_SEEDS,
                                    methods=methods)
            report["split_manifest"] = str(dataset.work / "split_manifest.json")
            report["selective_hybrid_best_overall"] = (
                report["methods"]["selective-hybrid"]["eligible_efficiency"] and all(
                    report["methods"]["selective-hybrid"][metric] <
                    report["methods"][other][metric]
                    for metric in ("derived_sum", "wall_sum")
                    for other in ("deterministic", "learned")))
            BASE.atomic_json(dataset.work / "summary.json", report)
            write_summary(report)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
