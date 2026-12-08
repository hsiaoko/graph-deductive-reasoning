#!/usr/bin/env python3
"""Resumable BioKG dense-HDC dimension experiment with full-closure DepOnly."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import yaml

ROOT = Path(__file__).resolve().parents[4]
EXPERIMENT = Path(__file__).resolve().parent
SOURCE = ROOT / ".work_hdcv/biokg_hdc_pool"
WORK = ROOT / ".work_hdcv/biokg_hdc_dimensions"
CSR = Path("/ssd_data/zhuxk/graphs/KG/ogbl-biokg/immutable_csr")
RULES = SOURCE / "rules"
GOALS = SOURCE / "goals.tsv"
GT = SOURCE / "chase/closure_edges.tsv"
BINARY = ROOT / "build/bin/gar_reason"
BOUNDED = ROOT / "experiments/fixpoint_policy/run_bounded.py"
DIMS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
HDC_SEEDS = (42, 43, 44)
POLICY_SEEDS = (7, 13, 42)
SMOKE_GOALS = ("f00", "f04", "f15", "f16", "f19", "f23")
SMOKE_ARMS = ("dg-only", "exact-full", "null", "hdc-1", "hdc-8", "hdc-16",
              "hdc-32", "hdc-256")
SENSITIVITY_DIMS = (1, 8, 16, 32, 256)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(root):
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(sha256(path).encode())
    return digest.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def number(summary, key):
    value = summary.get(key)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def boolean(summary, key):
    value = summary.get(key)
    if isinstance(value, bool):
        return value
    return value == "true" if isinstance(value, str) else None


def load_goals():
    with GOALS.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load_gt():
    facts = set()
    with GT.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            facts.add((row["# src"], row["relation"], row["dst"]))
    return facts


def derived_facts(path):
    if not path.exists():
        return None
    facts = set()
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            facts.add((row["# src"], row["relation"], row["dst"]))
    return facts


def command_hash(command):
    return hashlib.sha256(json.dumps(command).encode()).hexdigest()


def system_used_gib():
    values = {}
    with Path("/proc/meminfo").open() as stream:
        for line in stream:
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0])
    return (values["MemTotal"] - values["MemAvailable"]) / (1 << 20)


def neural_pids():
    result = subprocess.run(["pgrep", "-f", "python3 -m baselines.path_reasoning.cli"],
                            capture_output=True, text=True, check=False)
    return [int(pid) for pid in result.stdout.split() if pid.strip()]


def wait_for_clean_resources():
    while True:
        used = system_used_gib()
        neural = neural_pids()
        if used < 210 and not neural:
            return
        print(f"wait resources: system_used={used:.1f}GiB neural_pids={neural}", flush=True)
        time.sleep(60)


def freeze(work):
    work.mkdir(parents=True, exist_ok=True)
    manifest = {
        "graph": str(CSR), "rules": str(RULES), "goals": str(GOALS), "gt": str(GT),
        "binary": str(BINARY), "binary_sha256": sha256(BINARY),
        "rules_sha256": sha256_tree(RULES), "goals_sha256": sha256(GOALS),
        "gt_sha256": sha256(GT), "dims": list(DIMS), "hdc_seeds": list(HDC_SEEDS),
        "policy_seeds": list(POLICY_SEEDS), "main_runs": 1008, "sensitivity_runs": 25,
        "agent_wall_limit": 60, "agent_external_limit": 70,
        "dep_only_external_limit": 1000, "engine": "cpu", "scorer_backend": "dense-hdc",
    }
    path = work / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError("frozen manifest differs from current inputs")
    else:
        atomic_json(path, manifest)


def agent_command(goal, output, arm, seed, wall_limit):
    if arm.startswith("hdc-"):
        dim = int(arm.removeprefix("hdc-"))
        policy = "deterministic"
        scorer = "hdc"
        policy_seed = 7
        hdc_seed = seed
        weights = ("1", "1", "0")
    else:
        dim = 16
        policy = "random" if arm == "random-null" else "deterministic"
        scorer = "null" if arm in ("random-null", "null") else "exact"
        policy_seed = seed
        hdc_seed = 42
        weights = ("1", "0", "0") if arm == "dg-only" else ("1", "1", "0")
    return [
        str(BINARY), "--mode", "agent", "--engine", "cpu", "--csr", str(CSR),
        "--rules", str(RULES), "--goal", goal["spec"], "--out", str(output),
        "--print", "0", "--search-direction", "forward", "--policy", policy,
        "--scorer", scorer, "--star-order", "goal", "--budget", "1000000000",
        "--wall-limit", str(wall_limit), "--max-candidates-per-rule", "1000000000",
        "--fair-interval", "0", "--batch-size", "1", "--policy-seed", str(policy_seed),
        "--hdc-dim", str(dim), "--hdc-seed", str(hdc_seed),
        "--alpha", weights[0], "--beta", weights[1], "--lambda", weights[2],
    ]


def dep_only_command(goal, output):
    return [
        str(BINARY), "--mode", "dep-only", "--engine", "cpu", "--csr", str(CSR),
        "--rules", str(RULES), "--goal", goal["spec"], "--out", str(output),
        "--print", "0", "--threads", "1", "--max-rounds", "100",
        "--max-derivations", "1000000000", "--max-matches", "1000000000",
        "--no-matches",
    ]


def summarize_run(goal, arm, seed, phase, command, output, resource, contention):
    summary_path = output / "summary.yaml"
    summary = {}
    if summary_path.exists():
        summary = yaml.safe_load(summary_path.read_text()) or {}
    dep_only = arm == "dep-only"
    facts = derived_facts(output / "closure_edges.tsv")
    gt_facts = summarize_run.gt_facts
    sound = None if facts is None else facts <= gt_facts
    caps = int(number(summary, "candidate_caps") or 0)
    for rule in summary.get("rules", []) if isinstance(summary, dict) else []:
        if isinstance(rule, dict) and rule.get("match_capped"):
            caps += 1
    hit = boolean(summary, "goal_hit") if dep_only else boolean(summary, "goal_derived")
    termination = ("fixpoint" if boolean(summary, "fixpoint") else "not_fixpoint") \
        if dep_only else summary.get("termination")
    valid = (resource.get("status") == "completed" and resource.get("returncode") == 0 and
             sound is True and caps == 0 and
             (bool(hit) and boolean(summary, "fixpoint") is True and
              boolean(summary, "stopped_early") is False if dep_only else
              bool(hit) and termination == "goal"))
    return {
        "goal_id": goal["goal_id"], "stratum": goal["stratum"], "round": int(goal["round"]),
        "spec": goal["spec"], "arm": arm,
        "dim": int(arm.removeprefix("hdc-")) if arm.startswith("hdc-") else None,
        "seed": seed, "phase": phase, "run_dir": str(output),
        "command": command, "command_sha256": command_hash(command),
        "resource_status": resource.get("status"), "returncode": resource.get("returncode"),
        "wall_sec": resource.get("wall_sec"),
        "peak_rss_bytes": resource.get("peak_tree_rss_bytes"),
        "summary_present": summary_path.exists(), "valid": valid,
        "goal_hit": hit, "termination": termination,
        "fixpoint": boolean(summary, "fixpoint"),
        "stopped_early": boolean(summary, "stopped_early"), "sound": sound,
        "derived": number(summary, "derived_total" if dep_only else "derived"),
        "matches": number(summary, "embeddings_total" if dep_only else "match_embeddings"),
        "evaluate_events": number(summary, "evaluate_events"),
        "select_events": number(summary, "select_events"),
        "scored_candidates": number(summary, "scored_candidates"),
        "score_calls": number(summary, "score_calls"),
        "score_wall_ms": number(summary, "score_wall_ms"),
        "selection_wall_ms": number(summary, "selection_wall_ms"),
        "execution_cost_ms": number(summary, "execution_cost_ms"),
        "suspend_events": number(summary, "suspend_events"),
        "revive_events": number(summary, "revive_events"),
        "ready_peak": number(summary, "ready_peak"),
        "candidate_caps": caps, "possible_contention": contention,
    }


def run_one(goal, arm, seed, phase, work, wall_limit=None):
    output = work / phase / "runs" / goal["goal_id"] / arm / f"seed{seed}"
    command = (dep_only_command(goal, output) if arm == "dep-only" else
               agent_command(goal, output, arm, seed, wall_limit or 60))
    record_path = output / "record.json"
    if record_path.exists():
        saved = json.loads(record_path.read_text())
        if saved["command_sha256"] == command_hash(command):
            print(f"skip {phase}/{goal['goal_id']}/{arm}/seed{seed}", flush=True)
            return saved
    output.mkdir(parents=True, exist_ok=True)
    wait_for_clean_resources()
    atomic_json(output / "command.json", {"command": command})
    timeout = 1000 if arm == "dep-only" else (wall_limit or 60) + 10
    bounded = [
        "python3", str(BOUNDED), "--log", str(output / "run.log"),
        "--result", str(output / "resource.json"), "--timeout-sec", str(timeout),
        "--memory-gb", "256", "--system-memory-gb", "256", "--", *command,
    ]
    subprocess.run(bounded, cwd=ROOT, check=False)
    resource = json.loads((output / "resource.json").read_text())
    contention = bool(neural_pids())
    record = summarize_run(goal, arm, seed, phase, command, output, resource, contention)
    atomic_json(record_path, record)
    print(f"{phase}/{goal['goal_id']}/{arm}/seed{seed}: valid={record['valid']} "
          f"wall={record['wall_sec']:.3f}s derived={record['derived']}", flush=True)
    return record


def run_phase(phase, work):
    goals = load_goals()
    if phase == "smoke":
        selected = [goal for goal in goals if goal["goal_id"] in SMOKE_GOALS]
        for goal in selected:
            for arm in SMOKE_ARMS:
                run_one(goal, arm, 42 if arm.startswith("hdc-") else 7, phase, work)
        return
    if phase == "sensitivity":
        selected = [goal for goal in goals if goal["goal_id"] in SMOKE_GOALS]
        for goal in selected:
            for dim in SENSITIVITY_DIMS:
                run_one(goal, f"hdc-{dim}", 42, phase, work, wall_limit=300)
        return
    for goal_index, goal in enumerate(goals):
        for seed in POLICY_SEEDS:
            for arm in ("dg-only", "exact-full", "null", "random-null", "dep-only"):
                run_one(goal, arm, seed, phase, work)
        for seed in HDC_SEEDS:
            rotated = DIMS[goal_index % len(DIMS):] + DIMS[:goal_index % len(DIMS)]
            for dim in rotated:
                run_one(goal, f"hdc-{dim}", seed, phase, work)


def aggregate_records(records):
    groups = {}
    for record in records:
        groups.setdefault((record["phase"], record["arm"]), []).append(record)
    arms = {}
    for key, rows in groups.items():
        values = lambda field: [row[field] for row in rows if row.get(field) is not None]
        arms["/".join(key)] = {
            "runs": len(rows), "goals": len({row["goal_id"] for row in rows}),
            "valid_runs": sum(row["valid"] for row in rows),
            "goal_hits": sum(bool(row["goal_hit"]) for row in rows),
            "timeouts": sum(row["termination"] == "timeout" or
                             row["resource_status"] == "timeout" for row in rows),
            "soundness_failures": sum(row["sound"] is False for row in rows),
            "possible_contention": sum(row["possible_contention"] for row in rows),
            "wall_sec_sum": sum(values("wall_sec")),
            "wall_sec_median": statistics.median(values("wall_sec")) if values("wall_sec") else None,
            "derived_sum": sum(values("derived")),
            "scored_candidates_sum": sum(values("scored_candidates")),
            "score_wall_ms_sum": sum(values("score_wall_ms")),
            "selection_wall_ms_sum": sum(values("selection_wall_ms")),
        }
    return arms


def aggregate(work):
    records = []
    for path in sorted(work.glob("*/runs/**/record.json")):
        records.append(json.loads(path.read_text()))
    arms = aggregate_records(records)
    expected = {"main": 1008, "sensitivity": 25, "smoke": 48}
    status = {}
    for phase, count in expected.items():
        phase_records = [record for record in records if record["phase"] == phase]
        status[phase] = {"records": len(phase_records), "expected": count,
                         "complete": len(phase_records) == count,
                         "invalid": sum(not record["valid"] for record in phase_records)}
    payload = {"status": status, "arms": arms, "record_count": len(records)}
    lines = ["# BioKG varying HDC dimension results", "",
             "| Phase | Arm | Runs | Goals | Valid runs | Hits | Timeouts | Wall sum s | Derived sum | Score wall sum ms | Selection wall sum ms |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, arm in arms.items():
        phase, arm_name = name.split("/", 1)
        lines.append(
            f"| {phase} | {arm_name} | {arm['runs']} | {arm['goals']} | "
            f"{arm['valid_runs']} | {arm['goal_hits']} | {arm['timeouts']} | "
            f"{arm['wall_sec_sum']:.3f} | {arm['derived_sum']:.0f} | "
            f"{arm['score_wall_ms_sum']:.3f} | {arm['selection_wall_ms_sum']:.3f} |")
    lines += ["", "## Completion", "", "```json", json.dumps(status, indent=2), "```", "",
              "DepOnly rows are full goal-cone closures and are not time-to-first-proof runs.",
              "Raw per-run records are under `.work_hdcv/biokg_hdc_dimensions/`."]
    for root in (work, EXPERIMENT):
        atomic_json(root / "summary.json", payload)
        (root / "summary.md").write_text("\n".join(lines) + "\n")
    with (work / "rows.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    print(json.dumps(status, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "main", "sensitivity", "aggregate", "all"),
                        default="all")
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    work = args.work.resolve()
    freeze(work)
    summarize_run.gt_facts = load_gt()
    if args.phase in ("smoke", "main", "sensitivity", "all"):
        if args.phase == "all":
            run_phase("smoke", work)
            run_phase("main", work)
            run_phase("sensitivity", work)
        else:
            run_phase(args.phase, work)
    aggregate(work)


if __name__ == "__main__":
    main()
