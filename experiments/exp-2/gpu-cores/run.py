#!/usr/bin/env python3
"""Run the scale-1.0 Agentized-GPU versus DepOnly-GPU CUDA-core panel."""

import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import yaml

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
WORK = ROOT / ".work_hdcv/exp2_gpu_cores"
CSR = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/immutable_csr")
RULES = ROOT / "experiments/exp-2/scalability-star/rules68"
GOALS = ROOT / "experiments/exp-2/scalability-star/goals/test.tsv"
MODEL = EXPERIMENT / "model"
MPS_PIPE = ROOT / ".work_hdcv/mps_validation/pipe"
MPS_LOG = ROOT / ".work_hdcv/mps_validation/log"
SM_PROBE = ROOT / ".work_hdcv/mps_validation/sm_probe"
QUOTAS = (25, 50, 75, 100)
EXPECTED_SMS = {5: 4, 13: 10, 25: 20, 50: 40, 75: 60, 100: 82}
METHODS = ("agent-hybrid-star", "miniclean-dep-only-gpu")
SCALE = 1.0
PANEL_DIRECTORY = "scale10"
MAX_RSS_GIB = None


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_goals():
    with GOALS.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def environment(quota):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "0",
        "CUDA_MPS_PIPE_DIRECTORY": str(MPS_PIPE),
        "CUDA_MPS_LOG_DIRECTORY": str(MPS_LOG),
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(quota),
        "GAR_BULK_DELTA": "0",
    })
    return env


def agent_command(output):
    command = [
        ROOT / "build/bin/gar_reason",
        "--mode", "agent-batch", "--engine", "gpu",
        "--search-direction", "forward", "--csr", CSR,
        "--rules", MODEL / "rules_learned_quality",
        "--tasks", GOALS, "--out", output,
        "--workers", "1", "--policy", "deterministic", "--scorer", "exact",
        "--star-order", "goal", "--budget", "1000000000",
        "--wall-limit", "120", "--max-candidates-per-rule", "10000000",
        "--fair-interval", "0", "--batch-size", "1", "--policy-seed", "7",
        "--hdc-seed", "42", "--hdc-dim", "64",
        "--alpha", "1", "--beta", "1", "--lambda", "0",
        "--diversity-weight", "0.1", "--branch-weight", "0.2",
        "--use-confidence", "--nu2", "0",
        "--proof-star-model", MODEL / "proof_star.meta",
        "--proof-star-weight", "1", "--proof-star-min-cost", "0",
        "--proof-star-baseline-quality-max", "0.0572006",
        "--allow-mixed-graph-fingerprints",
    ]
    return [str(value) for value in command]


def miniclean_command(output):
    command = [
        ROOT / "build/bin/deduce_gpu", "--csr", CSR, "--rules", RULES,
        "--out", output, "--max-rounds", "100",
        "--max-derivations", "1000000000", "--max-matches", "16777216",
        "--no-matches", "--print", "0",
    ]
    return [str(value) for value in command]


def start_gpu_monitor(output):
    log_path = output / "gpu_monitor.csv"
    log = log_path.open("w")
    command = [
        "nvidia-smi", "-i", "0",
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits", "--loop-ms=1000",
    ]
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    return process, log


def stop_gpu_monitor(process, log):
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    log.close()


def gpu_monitor_stats(path):
    utilizations = []
    memory = []
    if not path.exists():
        return {}
    for line in path.read_text().splitlines():
        fields = line.split(",")
        if len(fields) != 2:
            continue
        try:
            utilizations.append(float(fields[0]))
            memory.append(float(fields[1]))
        except ValueError:
            continue
    if not utilizations:
        return {}
    return {
        "gpu_utilization_mean_percent": sum(utilizations) / len(utilizations),
        "gpu_utilization_max_percent": max(utilizations),
        "gpu_memory_max_mib": max(memory),
        "gpu_monitor_samples": len(utilizations),
    }


def time_stats(path):
    if not path.exists():
        return {}
    result = {}
    for line in path.read_text().splitlines():
        if "Maximum resident set size (kbytes):" in line:
            result["max_rss_kib"] = int(line.rsplit(" ", 1)[1])
        if "Elapsed (wall clock) time" in line:
            result["time_wall_clock"] = line.split(": ", 1)[1]
    return result


def closure_goal_hits(path, goals):
    pending = {
        (f"entity:{row['src']}", row["relation"], f"entity:{row['dst']}")
        for row in goals
    }
    total = len(pending)
    if not path.exists():
        return 0, total
    with path.open() as stream:
        for line in stream:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3:
                pending.discard((fields[0], fields[1], fields[2]))
                if not pending:
                    break
    return total - len(pending), total


def collect_result(method, output, returncode, timed_out):
    goals = read_goals()
    summary_path = output / "summary.yaml"
    result = {
        "returncode": returncode,
        "timed_out": timed_out,
        "hits": 0,
        "goals": len(goals),
        "eligible": False,
    }
    if not summary_path.exists():
        return result
    summary = yaml.safe_load(summary_path.read_text())
    result["summary"] = summary_path.relative_to(output.parent).as_posix()
    if method == "agent-hybrid-star":
        result.update({
            "hits": int(summary.get("goal_hits", 0)),
            "derived": int(summary.get("derived", 0)),
            "evaluations": int(summary.get("evaluate_events", 0)),
            "reasoning_wall_seconds": sum(
                float(row.get("wall_seconds", 0)) for row in summary.get("results", [])),
            "agent_batch_wall_seconds": float(summary.get("wall_seconds", 0)),
            "input_load_wall_seconds": float(
                summary.get("input_load_wall_seconds", 0)),
            "gpu_context_wall_seconds": float(
                summary.get("gpu_context_wall_seconds", 0)),
            "prepare_wall_seconds": float(
                summary.get("prepare_wall_ms", 0)) / 1000.0,
            "soundness_failures": int(summary.get("soundness_failures", 0)),
            "errors": int(summary.get("errors", 0)),
        })
        caps = 0
        for goal in goals:
            path = output / goal["goal_id"] / "summary.yaml"
            if path.exists():
                caps += int(yaml.safe_load(path.read_text()).get("candidate_caps", 0))
        result["candidate_caps"] = caps
        result["eligible"] = (
            returncode == 0 and not timed_out and result["hits"] == len(goals)
            and result["errors"] == 0 and result["soundness_failures"] == 0)
    else:
        hits, total = closure_goal_hits(output / "closure_edges.tsv", goals)
        rules = summary.get("rules", [])
        result.update({
            "hits": hits,
            "goals": total,
            "derived": int(summary.get("derived_total", 0)),
            "embeddings": int(summary.get("embeddings_total", 0)),
            "x_satisfied": int(summary.get("x_satisfied_total", 0)),
            "derivation_candidates": int(summary.get("derivation_candidates_total", 0)),
            "rounds": int(summary.get("rounds", 0)),
            "fixpoint": bool(summary.get("fixpoint", False)),
            "match_capped_rules": sum(bool(row.get("match_capped", False)) for row in rules),
            "skipped_rules": sum(bool(row.get("skipped", False)) for row in rules),
        })
        result["eligible"] = (
            returncode == 0 and not timed_out and hits == total
            and result["fixpoint"] and result["match_capped_rules"] == 0
            and result["skipped_rules"] == 0)
    return result


def process_group_rss_kib(pgid):
    result = subprocess.run(["ps", "-eo", "pgid=,rss="], check=True,
                            capture_output=True, text=True)
    total = 0
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) == 2 and int(fields[0]) == pgid:
            total += int(fields[1])
    return total


def run_cell(method, quota, repetition, timeout):
    output = WORK / PANEL_DIRECTORY / method / f"sm{quota}" / f"rep{repetition}"
    record_path = output / "record.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        print(f"skip {method} sm={quota} rep={repetition}: "
              f"eligible={record.get('eligible')}", flush=True)
        return record
    output.mkdir(parents=True, exist_ok=True)
    env = environment(quota)
    probe = subprocess.run(
        [str(SM_PROBE), "1024", "200000"], env=env,
        capture_output=True, text=True, check=True)
    (output / "sm_probe.txt").write_text(probe.stdout)
    expected = f"observed_sms={EXPECTED_SMS[quota]}"
    if expected not in probe.stdout:
        raise RuntimeError(f"MPS quota {quota} did not select {expected}: {probe.stdout}")

    command = agent_command(output) if method == METHODS[0] else miniclean_command(output)
    timed_command = ["/usr/bin/time", "-v", "-o", str(output / "time.txt")] + command
    monitor, monitor_log = start_gpu_monitor(output)
    started = time.monotonic()
    deadline = started + timeout
    timed_out = False
    memory_limit = False
    guard_max_rss_kib = 0
    with (output / "run.log").open("w") as log:
        process = subprocess.Popen(
            timed_command, stdout=log, stderr=subprocess.STDOUT,
            env=env, start_new_session=True)
        while process.poll() is None:
            if MAX_RSS_GIB is not None:
                guard_max_rss_kib = max(
                    guard_max_rss_kib, process_group_rss_kib(process.pid))
                memory_limit = guard_max_rss_kib > MAX_RSS_GIB * 1024 ** 2
            timed_out = time.monotonic() > deadline
            if timed_out or memory_limit:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
            time.sleep(1)
        returncode = process.returncode
    wall = time.monotonic() - started
    stop_gpu_monitor(monitor, monitor_log)
    record = collect_result(method, output, returncode, timed_out)
    record["eligible"] = record["eligible"] and not memory_limit
    record.update({
        "method": method,
        "scale": SCALE,
        "rules": sum(path.is_dir() for path in RULES.iterdir()),
        "quota_percent": quota,
        "observed_sms": EXPECTED_SMS[quota],
        "nominal_cuda_cores": EXPECTED_SMS[quota] * 128,
        "repetition": repetition,
        "end_to_end_wall_seconds": wall,
        "command": command,
        "mps_percentage": quota,
        "timeout_seconds": timeout,
        "max_rss_limit_gib": MAX_RSS_GIB,
        "memory_limit_exceeded": memory_limit,
        "guard_max_rss_kib": guard_max_rss_kib,
    })
    record.update(time_stats(output / "time.txt"))
    if "max_rss_kib" not in record and guard_max_rss_kib:
        record["max_rss_kib"] = guard_max_rss_kib
    record.update(gpu_monitor_stats(output / "gpu_monitor.csv"))
    atomic_json(record_path, record)
    atomic_json(WORK / "status.json", {
        "last_cell": record,
        "updated_unix": time.time(),
    })
    print(f"done {method} sm={quota} rep={repetition}: "
          f"hits={record['hits']}/{record['goals']} eligible={record['eligible']} "
          f"wall={wall:.3f}s derived={record.get('derived')}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "scaling", "all"), default="pilot")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    pilot = []
    for method in METHODS:
        pilot.append(run_cell(method, 100, 1, args.timeout))
    atomic_json(WORK / "pilot_summary.json", {"cells": pilot})
    if not all(record["eligible"] for record in pilot):
        raise SystemExit("pilot is not eligible; full matrix was not started")
    if args.phase == "pilot":
        return
    repetitions = (1,) if args.phase == "scaling" else (1, 2, 3)
    for repetition in repetitions:
        for quota in QUOTAS:
            for method in METHODS:
                if quota == 100 and repetition == 1:
                    continue
                run_cell(method, quota, repetition, args.timeout)


if __name__ == "__main__":
    main()
