#!/usr/bin/env python3
"""Run varying-sigma cells on the full Synth graph without replacing Scale 0.2."""

import argparse
import fcntl
import json
from pathlib import Path

import prepare
import run as cell

ROOT = prepare.ROOT
SOURCE = prepare.EXPERIMENT
OUTPUT = SOURCE / "scale10"
WORK = ROOT / ".work_hdcv/exp2_varying_sigma_scale10"
CSR = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/immutable_csr")
METHODS = cell.TEST_METHODS


def prepare_cell(dataset):
    if not (CSR / "meta.yaml").exists():
        raise RuntimeError(f"missing Scale 1.0 CSR: {CSR}")
    frozen = json.loads((SOURCE / "frozen_rules.json").read_text())
    entry = frozen["sigma"][str(dataset.sigma)]
    actual = sorted(path.name for path in dataset.rules.iterdir() if path.is_dir())
    if actual != sorted(entry["rule_ids"]):
        raise RuntimeError(f"sigma{dataset.sigma}: frozen rule IDs do not match")
    if prepare.digest_rules(dataset.rules, entry["rule_ids"]) != entry["sha256"]:
        raise RuntimeError(f"sigma{dataset.sigma}: frozen rule digest does not match")
    dataset.work.mkdir(parents=True, exist_ok=True)
    for split, expected in (("train", 64), ("validation", 32), ("test", 20)):
        source = SOURCE / "goals" / f"{split}.tsv"
        destination = dataset.work / f"{split}_goals.tsv"
        if destination.exists():
            if destination.read_bytes() != source.read_bytes():
                raise RuntimeError(f"conflicting {split} goals: {destination}")
        else:
            destination.hardlink_to(source)
        if len(cell.BASE.read_goals(destination)) != expected:
            raise RuntimeError(f"unexpected {split} goal count at {destination}")
    teacher_goals = cell.BASE.read_goals(dataset.work / "train_goals.tsv")
    teacher_goals += cell.BASE.read_goals(dataset.work / "validation_goals.tsv")
    cell.BASE.write_goals(dataset.work / "teacher_goals.tsv", teacher_goals)


def check_complete(report):
    if report["goals"] != 20 or set(report["methods"]) != set(METHODS):
        raise RuntimeError("unexpected Scale 1.0 varying-sigma report shape")
    incomplete = {method: row["observed"] for method, row in report["methods"].items()
                  if row["observed"] != report["goals"]}
    if incomplete:
        raise RuntimeError(f"incomplete method observations: {incomplete}")
    misses = {method: row["hits"] for method, row in report["methods"].items()
              if row["hits"] != report["goals"]}
    if misses:
        print(f"[scale10] WARNING: methods below full coverage: {misses}", flush=True)


def combine():
    reports = []
    for sigma in prepare.SIGMAS:
        path = OUTPUT / f"sigma{sigma}/summary.json"
        if path.exists():
            report = json.loads(path.read_text())
            check_complete(report)
            reports.append(report)
    lines = ["| Sigma | Method | Hits | Derived | Exec wall s | Panel wall s | Sound |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for report in reports:
        for method, row in report["methods"].items():
            eligible = row["eligible_efficiency"]
            derived = str(row["derived_sum"]) if eligible else "—"
            wall = f"{row['wall_sum']:.6f}" if eligible else "—"
            panel = f"{row['panel_end_to_end_wall']:.6f}" if eligible else "—"
            sound = (f"{row['soundness_pass']}/{row['soundness_verified']}"
                     if row["soundness_verified"] else "N/A")
            lines.append(f"| {report['dataset']} | {method} | "
                         f"{row['hits']}/{report['goals']} | {derived} | {wall} | "
                         f"{panel} | {sound} |")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT / "summary.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(OUTPUT / "summary.md")
    cell.BASE.atomic_json(OUTPUT / "summary.json", reports)
    print(f"[scale10] combined {len(reports)} sigma cells", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sigma", type=int, choices=prepare.SIGMAS)
    parser.add_argument("--wall-limit", type=int, default=120)
    args = parser.parse_args()
    cell.WORK = WORK
    cell.prepare.CSR = CSR
    cell.BASE.BIN = ROOT / "build/bin/gar_reason"
    cell.BASE.TRAIN_BIN = ROOT / "build/bin/gar_train_policy"
    cell.BASE.WALL_LIMIT = args.wall_limit
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run_scale10.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another Scale 1.0 varying-sigma driver is active") from error
        selected = (args.sigma,) if args.sigma is not None else prepare.SIGMAS
        for sigma in selected:
            dataset = cell.Dataset(sigma)
            summary = OUTPUT / dataset.name / "summary.json"
            if summary.exists():
                check_complete(json.loads(summary.read_text()))
                print(f"[scale10] sigma{sigma} reused", flush=True)
            else:
                print(f"[scale10] sigma{sigma} prepare", flush=True)
                prepare_cell(dataset)
                cell.train(dataset)
                cell.validate(dataset)
                cell.test(dataset)
                cell.aggregate(dataset, OUTPUT / dataset.name)
                report_path = summary
                report = json.loads(report_path.read_text())
                report["graph_scale"] = 1.0
                report["csr"] = str(CSR)
                report["wall_limit"] = args.wall_limit
                cell.BASE.atomic_json(report_path, report)
                check_complete(report)
            combine()


if __name__ == "__main__":
    main()
