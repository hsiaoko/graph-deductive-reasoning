#!/usr/bin/env python3
"""Generate pilot datasets and compare DG-only with HDC-DG."""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".work_hdcv/synth_100m_1b_hdc/pilot_v10"
VERTICES = 1_000_000
EDGES = 10_000_000


def run(command, log_path, timeout=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}; see {log_path}")
    return time.monotonic() - started


def ensure_dataset(kind):
    friendly = kind == "friendly"
    root = WORK / kind / "dataset"
    manifest = root / "manifest.yaml"
    if not manifest.exists() or "complete: true" not in manifest.read_text():
        command = [
            str(ROOT / "build/bin/rmat_gen"),
            "--dataset",
            "--out",
            str(root),
            "--vertices",
            str(VERTICES),
            "--edges",
            str(EDGES),
            "--seed",
            "42",
            "--threads",
            "4",
        ]
        if friendly:
            command.append("--hdc-friendly")
        run(command, WORK / kind / "generate.log")
    proof_audit = WORK / kind / "proof_audit.log"
    dataset_audit = WORK / kind / "dataset_audit.log"
    if not proof_audit.exists() or not dataset_audit.exists():
        run(
            [
                "python3",
                str(ROOT / "tools/synth/verify_dataset.py"),
                "--root",
                str(root),
                "--vertices",
                str(VERTICES),
                "--edges",
                str(EDGES),
            ],
            proof_audit,
        )
        run(
            [
                str(ROOT / "build/bin/rmat_gen"),
                "--dataset",
                "--audit",
                "--check-unique",
                "--out",
                str(root),
                "--vertices",
                str(VERTICES),
                "--edges",
                str(EDGES),
                "--seed",
                "42",
                "--threads",
                "4",
            ]
            + (["--hdc-friendly"] if friendly else []),
            dataset_audit,
        )

    csr = root / "immutable_csr"
    if not (csr / "meta.yaml").exists():
        run(
            [
                str(ROOT / "build/bin/kg_loader"),
                "convert",
                "--graph",
                str(root / "graph"),
                "--out",
                str(csr),
            ],
            WORK / kind / "convert.log",
        )
    if not (csr / "vertex_attr/meta.yaml").exists():
        run(
            [
                str(ROOT / "build/bin/kg_loader"),
                "add-vertex-attrs",
                "--csr",
                str(csr),
                "--attrs",
                str(root / "attrs"),
            ],
            WORK / kind / "attributes.log",
        )
    return root


def select_goals(dataset_root, kind):
    with (dataset_root / "goals/train.tsv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    selected = []
    forward_ids = {"fw_0_1_0", "fw_0_8_12", "fw_7_8_12"}
    similarity_ids = {
        "sim_0_0", "sim_0_4", "sim_0_8", "sim_0_12", "sim_1_12"
    }
    for row in rows:
        if row["goal_id"] in forward_ids or row["goal_id"] in similarity_ids:
            selected.append(row)
        elif row["family"] == "mixed" and row["goal_id"].endswith("_0"):
            selected.append(row)
    if len(selected) != 12:
        raise AssertionError(f"expected 12 goals, got {len(selected)}")
    path = WORK / kind / "goals.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(selected)
    return selected


def parse_summary(path):
    values = {}
    for line in path.read_text().splitlines():
        if ":" not in line or line.startswith(" "):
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


def run_arm(dataset_root, kind, arm, goals):
    records = []
    for goal in goals:
        out = WORK / kind / "runs" / arm / goal["goal_id"]
        record_path = out / "record.json"
        if record_path.exists():
            records.append(json.loads(record_path.read_text()))
            continue
        out.mkdir(parents=True, exist_ok=True)
        scorer = "hdc" if arm == "hdc64" else "exact"
        beta = "1" if arm == "hdc64" else "0"
        command = [
            str(ROOT / "build/bin/gar_reason"),
            "--mode",
            "agent",
            "--engine",
            "cpu",
            "--search-direction",
            "forward",
            "--csr",
            str(dataset_root / "immutable_csr"),
            "--rules",
            str(dataset_root / "rules/all"),
            "--goal",
            goal["spec"],
            "--budget",
            "1000000",
            "--max-candidates-per-rule",
            "1000000",
            "--policy",
            "deterministic",
            "--scorer",
            scorer,
            "--star-order",
            "goal",
            "--alpha",
            "1",
            "--beta",
            beta,
            "--lambda",
            "0",
            "--hdc-dim",
            "64",
            "--hdc-seed",
            "42",
            "--wall-limit",
            "60",
            "--out",
            str(out),
            "--print",
            "0",
        ]
        started = time.monotonic()
        timed_out = False
        try:
            run(command, out / "run.log", timeout=70)
        except subprocess.TimeoutExpired:
            timed_out = True
        process_wall = time.monotonic() - started
        summary_path = out / "summary.yaml"
        if not summary_path.exists():
            record = {
                "goal_id": goal["goal_id"],
                "family": goal["family"],
                "arm": arm,
                "valid": False,
                "process_wall": process_wall,
                "external_timeout": timed_out,
            }
        else:
            summary = parse_summary(summary_path)
            record = {
                "goal_id": goal["goal_id"],
                "family": goal["family"],
                "arm": arm,
                "valid": summary.get("goal_derived") is True
                and summary.get("termination") == "goal",
                "process_wall": process_wall,
                "external_timeout": timed_out,
                "summary": summary,
                "command_sha256": hashlib.sha256(
                    "\0".join(command).encode()
                ).hexdigest(),
            }
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        records.append(record)
        print(
            f"[pilot] {kind}/{arm}/{goal['goal_id']} valid={record['valid']} "
            f"wall={process_wall:.3f}",
            flush=True,
        )
    return records


def summarize(all_records):
    report = {"arms": {}, "pairs": [], "biokg_runner_active": Path("/proc/2467162").exists()}
    for key, records in sorted(all_records.items()):
        kind, arm = key
        summaries = [r.get("summary", {}) for r in records]
        valid = [r for r in records if r["valid"]]
        walls = [r["process_wall"] for r in records]
        report["arms"][f"{kind}/{arm}"] = {
            "runs": len(records),
            "valid_hits": len(valid),
            "derived": sum(int(s.get("derived", 0)) for s in summaries),
            "scored_candidates": sum(int(s.get("scored_candidates", 0)) for s in summaries),
            "execution_seconds": sum(float(s.get("execution_cost_ms", 0)) for s in summaries) / 1000,
            "process_seconds": sum(walls),
            "median_process_seconds": statistics.median(walls),
        }
    for kind in ("friendly", "control"):
        dg = {r["goal_id"]: r for r in all_records[kind, "dg"]}
        hdc = {r["goal_id"]: r for r in all_records[kind, "hdc64"]}
        for goal_id in sorted(dg):
            left = dg[goal_id]
            right = hdc[goal_id]
            report["pairs"].append(
                {
                    "kind": kind,
                    "goal_id": goal_id,
                    "family": left["family"],
                    "dg_valid": left["valid"],
                    "hdc_valid": right["valid"],
                    "dg_derived": left.get("summary", {}).get("derived", 0),
                    "hdc_derived": right.get("summary", {}).get("derived", 0),
                    "dg_process_seconds": left["process_wall"],
                    "hdc_process_seconds": right["process_wall"],
                }
            )
    return report


def write_report(report):
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Synthetic pilot comparison",
        "",
        f"BioKG runner active during the pilot: `{report['biokg_runner_active']}`.",
        "",
        "| Dataset/arm | Runs | Hits | Derived | Scored candidates | Execution seconds | Process seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in report["arms"].items():
        lines.append(
            f"| {name} | {values['runs']} | {values['valid_hits']} | {values['derived']} | "
            f"{values['scored_candidates']} | {values['execution_seconds']:.4f} | "
            f"{values['process_seconds']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The arm table has 12 runs per cell. Process time includes graph loading. Execution time is the agent-reported cost.",
            "",
        ]
    )
    (WORK / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("generate", "run", "all"), default="all")
    args = parser.parse_args()
    datasets = {kind: ensure_dataset(kind) for kind in ("friendly", "control")}
    if args.phase == "generate":
        return
    all_records = {}
    for kind, dataset_root in datasets.items():
        goals = select_goals(dataset_root, kind)
        for arm in ("dg", "hdc64"):
            all_records[kind, arm] = run_arm(dataset_root, kind, arm, goals)
    write_report(summarize(all_records))


if __name__ == "__main__":
    main()
