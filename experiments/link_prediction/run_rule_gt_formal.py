#!/usr/bin/env python3
"""Run the gated formal 100K rule-GT neural experiment queue."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.link_prediction.run_rule_gt_smoke import invoke, wait_for_gpu


def complete_json(path):
    return path.is_file() and path.stat().st_size > 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=ROOT / ".work_hdcv/neural_rule_gt")
    parser.add_argument("--datasets", nargs="+", choices=("finreflectkg", "dbpedia"),
                        default=("finreflectkg", "dbpedia"))
    parser.add_argument("--models", nargs="+", choices=("nbfnet", "astarnet"),
                        default=("nbfnet", "astarnet"))
    parser.add_argument("--min-free-gib", type=int, default=20)
    args = parser.parse_args()
    work = args.work.resolve()
    for dataset in args.datasets:
        package = work / dataset / "formal100k"
        audit = json.loads((package / "audit.json").read_text())
        if audit["status"] != "PASS" or not audit["hash_verified"]:
            raise RuntimeError(f"formal data audit is not complete: {package}")
    out_root = work / "formal_runs"
    out_root.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    for dataset in args.datasets:
        package = work / dataset / "formal100k"
        for model in args.models:
            key = f"{dataset}/{model}"
            model_status = status.get(key, {})
            smoke = work / dataset / "preflight" / model
            missing = [name for name in ("summary.json", "data.summary.json", "grouped.summary.json")
                       if not complete_json(smoke / name)]
            if missing:
                model_status["status"] = "SMOKE_INCOMPLETE"
                model_status["missing_smoke_files"] = missing
                status[key] = model_status
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                continue
            model_status.pop("status", None)
            model_status.pop("missing_smoke_files", None)
            model_out = out_root / dataset / model
            model_out.mkdir(parents=True, exist_ok=True)
            summary = model_out / "summary.json"
            if not summary.exists():
                device = wait_for_gpu(args.min_free_gib)
                command = [
                    "python3", "-m", "baselines.path_reasoning.cli", "train",
                    "--model", model, "--data", str(package / "data"),
                    "--out", str(model_out), "--device", device,
                    "--num-layers", "2", "--dim", "32", "--epochs", "1",
                    "--batch-size", "1", "--eval-batch-size", "1",
                    "--gradient-checkpointing", "--no-remove-one-hop", "--seed", "42",
                ]
                if model == "astarnet":
                    command += ["--node-ratio", "0.1", "--degree-ratio", "1.0"]
                code = invoke(command, model_out / "train.log",
                              model_out / "train.resource.json", 604800)
                model_status.update(train_returncode=code, device=device)
                status[key] = model_status
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                if code != 0:
                    continue
            checkpoint = model_out / "best.pt"
            if not checkpoint.exists():
                checkpoint = model_out / "last.pt"
            for repetition in (1, 2, 3):
                eval_out = model_out / f"eval_{repetition}"
                if complete_json(eval_out / "summary.json"):
                    continue
                device = wait_for_gpu(args.min_free_gib)
                command = [
                    "python3", "experiments/link_prediction/evaluate_rule_gt.py",
                    "--checkpoint", str(checkpoint), "--data", str(package / "data"),
                    "--out", str(eval_out), "--device", device,
                ]
                code = invoke(command, eval_out / "run.log",
                              eval_out / "resource.json", 7200)
                model_status[f"eval_{repetition}_returncode"] = code
                status[key] = model_status
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                if code != 0:
                    break
            grouped_summary = model_out / "grouped.summary.json"
            if not grouped_summary.exists():
                device = wait_for_gpu(args.min_free_gib)
                command = [
                    "python3", "-m", "baselines.path_reasoning.cli", "eval",
                    "--checkpoint", str(checkpoint), "--data", str(package / "grouped"),
                    "--device", device, "--eval-batch-size", "1",
                    "--summary", str(grouped_summary),
                ]
                code = invoke(command, model_out / "grouped.log",
                              model_out / "grouped.resource.json", 7200)
                model_status["grouped_returncode"] = code
            status[key] = model_status
            status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
