#!/usr/bin/env python3
"""Run full, goal-independent Chase for every nested BioKG rule subset."""

import fcntl
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import yaml

import prepare

ROOT = prepare.ROOT
EXPERIMENT = prepare.EXPERIMENT
WORK = prepare.WORK / "full_chase"
ROUND_PATTERN = re.compile(
    r"\[chase\] round \d+: enumerate ([0-9.]+)s(?:, merge ([0-9.]+)s)?")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run_sigma(sigma):
    output = WORK / f"sigma{sigma}"
    output.mkdir(parents=True, exist_ok=True)
    command = [
        ROOT / "build/bin/gar_reason", "--mode", "chase", "--engine", "cpu",
        "--threads", "1", "--csr", prepare.CSR,
        "--rules", EXPERIMENT / f"rules/sigma{sigma}", "--out", output,
        "--max-rounds", "100", "--max-derivations", "1000000000",
        "--max-matches", "1000000000", "--no-matches", "--print", "0",
    ]
    command = list(map(str, command))
    digest = hashlib.sha256("\0".join(command).encode()).hexdigest()
    record_path = output / "record.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if (record.get("command_sha256") == digest and record.get("returncode") == 0
                and record.get("fixpoint") and (output / "closure_edges.tsv").exists()):
            print(f"[full-chase] sigma{sigma} reused", flush=True)
            return record
    started = time.monotonic()
    with (output / "run.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                timeout=7200)
    wall = time.monotonic() - started
    if result.returncode != 0:
        raise RuntimeError(f"sigma{sigma} full Chase failed; see {output / 'run.log'}")
    summary = yaml.safe_load((output / "summary.yaml").read_text())
    log_text = (output / "run.log").read_text()
    round_wall = sum(float(match.group(1)) + float(match.group(2) or 0.0)
                     for match in ROUND_PATTERN.finditer(log_text))
    record = {
        "sigma": sigma,
        "command": command,
        "command_sha256": digest,
        "returncode": result.returncode,
        "fixpoint": summary["fixpoint"] is True,
        "stopped_early": summary["stopped_early"] is True,
        "rounds": int(summary["rounds"]),
        "derived": int(summary["derived_total"]),
        "embeddings": int(summary["embeddings_total"]),
        "derivation_candidates": int(summary["derivation_candidates_total"]),
        "round_wall_seconds": round_wall,
        "end_to_end_wall_seconds": wall,
    }
    atomic_json(record_path, record)
    print(f"[full-chase] sigma{sigma} fixpoint={record['fixpoint']} "
          f"derived={record['derived']} embeddings={record['embeddings']} "
          f"round_wall={round_wall:.3f}s total_wall={wall:.3f}s", flush=True)
    return record


def combine(records):
    records.sort(key=lambda row: row["sigma"])
    atomic_json(EXPERIMENT / "full_chase_summary.json", records)
    lines = [
        "| Sigma | Fixpoint | Rounds | Derived | Embeddings | Candidates | Round wall s | Total wall s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row['sigma']} | {str(row['fixpoint']).lower()} | {row['rounds']} | "
            f"{row['derived']} | {row['embeddings']} | {row['derivation_candidates']} | "
            f"{row['round_wall_seconds']:.6f} | {row['end_to_end_wall_seconds']:.6f} |")
    (EXPERIMENT / "full_chase_summary.md").write_text("\n".join(lines) + "\n")
    if not all(row["fixpoint"] and not row["stopped_early"] for row in records):
        raise RuntimeError("full Chase matrix contains an incomplete closure")
    for left, right in zip(records, records[1:]):
        if right["derived"] < left["derived"]:
            raise RuntimeError(
                f"derived facts decreased from sigma{left['sigma']} to sigma{right['sigma']}")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another full Chase driver is active") from error
        records = [run_sigma(sigma) for sigma in prepare.SIGMAS]
        combine(records)


if __name__ == "__main__":
    main()
