#!/usr/bin/env python3
"""Run resumable real-graph NBFNet/A*Net preflight and 100-query evaluation."""

import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
BOUNDED = ROOT / "experiments/fixpoint_policy/run_bounded.py"


def wait_for_gpu(min_free_gib):
    stable = 0
    while True:
        output = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True)
        rows = [tuple(int(value.strip()) for value in line.split(","))
                for line in output.splitlines() if line.strip()]
        eligible = [(free, index) for index, free, utilization in rows
                    if free >= min_free_gib * 1024 and utilization <= 5]
        if eligible:
            free, best = max(eligible)
            stable += 1
            if stable >= 3:
                return f"cuda:{best}"
        else:
            stable = 0
        print(f"waiting for stable {min_free_gib}GiB GPU; "
              f"(index,free,utilization)={rows}; stable={stable}/3", flush=True)
        time.sleep(30)


def invoke(command, log, resource, timeout):
    bounded = ["python3", str(BOUNDED), "--log", str(log), "--result", str(resource),
               "--timeout-sec", str(timeout), "--memory-gb", "256",
               "--system-memory-gb", "400", "--", *command]
    return subprocess.run(bounded, cwd=ROOT, check=False).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("nbfnet", "astarnet"),
                        default=("nbfnet", "astarnet"))
    parser.add_argument("--min-free-gib", type=int, default=20)
    parser.add_argument("--limit-train", type=int, default=2)
    args = parser.parse_args()
    package = args.package.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    for model in args.models:
        model_status = status.get(model, {})
        model_out = out / model
        model_out.mkdir(parents=True, exist_ok=True)
        summary = model_out / "summary.json"
        preflight_resource = model_out / "preflight.resource.json"
        if not summary.exists():
            device = wait_for_gpu(args.min_free_gib)
            command = [
                "python3", "-m", "baselines.path_reasoning.cli", "train",
                "--model", model, "--data", str(package / "data"),
                "--out", str(model_out), "--device", device,
                "--num-layers", "2", "--dim", "32", "--epochs", "1",
                "--batch-size", "1", "--eval-batch-size", "1",
                "--limit-train", str(args.limit_train), "--limit-eval", "2",
                "--gradient-checkpointing", "--no-remove-one-hop", "--seed", "42",
            ]
            if model == "astarnet":
                command += ["--node-ratio", "0.1", "--degree-ratio", "1.0"]
            code = invoke(command, model_out / "preflight.log", preflight_resource, 3600)
            model_status.update(preflight_returncode=code, device=device)
            if code != 0:
                status[model] = model_status
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                continue
        checkpoint = model_out / "best.pt"
        if not checkpoint.exists():
            checkpoint = model_out / "last.pt"
        for split in ("data", "grouped"):
            eval_summary = model_out / f"{split}.summary.json"
            if eval_summary.exists():
                continue
            device = wait_for_gpu(args.min_free_gib)
            command = [
                "python3", "-m", "baselines.path_reasoning.cli", "eval",
                "--checkpoint", str(checkpoint), "--data", str(package / split),
                "--device", device, "--eval-batch-size", "1",
                "--summary", str(eval_summary),
            ]
            code = invoke(command, model_out / f"{split}.log",
                          model_out / f"{split}.resource.json", 7200)
            model_status[f"{split}_returncode"] = code
            if code != 0:
                break
        status[model] = model_status
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
