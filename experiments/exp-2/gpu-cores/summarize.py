#!/usr/bin/env python3
"""Aggregate fresh-process repetitions and strong-scaling metrics."""

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PANELS = {
    "full68": ROOT / ".work_hdcv/exp2_gpu_cores/scale10",
    "core32": ROOT / ".work_hdcv/exp2_gpu_cores_core32/scale10",
    "scale05": ROOT / ".work_hdcv/exp2_gpu_cores_scale05_formal/scale05",
}
METHODS = ("agent-hybrid-star", "miniclean-dep-only-gpu")
QUOTAS = (5, 13, 25, 50, 75, 100)


def median(rows, field):
    values = [float(row[field]) for row in rows if field in row]
    return statistics.median(values) if values else None


def aggregate(nested):
    result = {}
    for method in METHODS:
        rows = nested[method]
        elapsed = {quota: median(rows[quota], "end_to_end_wall_seconds")
                   for quota in QUOTAS}
        baseline = elapsed[25]
        method_rows = []
        for quota in QUOTAS:
            cells = rows[quota]
            if not cells:
                continue
            eligible = all(row["eligible"] for row in cells)
            sms = int(cells[0]["observed_sms"])
            speedup = (baseline / elapsed[quota]
                       if eligible and baseline and elapsed[quota] else None)
            row = {
                "method": method,
                "quota_percent": quota,
                "observed_sms": sms,
                "nominal_cuda_cores": sms * 128,
                "repetitions": len(cells),
                "eligible": eligible,
                "hits": median(cells, "hits"),
                "goals": median(cells, "goals"),
                "wall_seconds": elapsed[quota],
                "wall_seconds_repetitions": [
                    row["end_to_end_wall_seconds"] for row in sorted(
                        cells, key=lambda item: item["repetition"])],
                "derived": median(cells, "derived"),
                "evaluations": median(cells, "evaluations"),
                "embeddings": median(cells, "embeddings"),
                "derivation_candidates": median(cells, "derivation_candidates"),
                "rounds": median(cells, "rounds"),
                "max_rss_kib": median(cells, "max_rss_kib"),
                "gpu_memory_max_mib": max(
                    (row["gpu_memory_max_mib"] for row in cells
                     if "gpu_memory_max_mib" in row), default=None),
                "gpu_utilization_mean_percent": median(
                    cells, "gpu_utilization_mean_percent"),
                "speedup_vs_20_sm": speedup,
                "relative_parallel_efficiency": (
                    speedup / (sms / 20) if speedup is not None else None),
                "match_capped_rules": median(cells, "match_capped_rules"),
                "skipped_rules": median(cells, "skipped_rules"),
            }
            method_rows.append(row)
        result[method] = method_rows
    return result


def markdown(report):
    lines = [
        "# GPU CUDA-core strong scaling", "",
        "Times are medians over fresh-process repetitions. Only fully eligible "
        "panels receive speedup values. Full chase and goal-directed proving "
        "perform different amounts of work.", "",
        "| Method | SM | Reps | Eligible | Hits | Wall (s) | Speedup | Derived | "
        "Evaluations | Embeddings | GPU util. (%) | Max RSS (GiB) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        for row in report["methods"][method]:
            def fmt(field, digits=3):
                value = row[field]
                return "" if value is None else f"{value:.{digits}f}"
            lines.append(
                f"| {method} | {row['observed_sms']} | {row['repetitions']} | "
                f"{row['eligible']} | {fmt('hits', 0)}/{fmt('goals', 0)} | "
                f"{fmt('wall_seconds')} | {fmt('speedup_vs_20_sm')} | "
                f"{fmt('derived', 0)} | {fmt('evaluations', 0)} | "
                f"{fmt('embeddings', 0)} | {fmt('gpu_utilization_mean_percent')} | "
                f"{float(row['max_rss_kib']) / 1024 ** 2:.1f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=tuple(PANELS), default="core32")
    args = parser.parse_args()
    root = PANELS[args.panel]
    rows = []
    for path in sorted(root.glob("*/*/rep*/record.json")):
        rows.append(json.loads(path.read_text()))
    grouped = {(method, quota): [] for method in METHODS for quota in QUOTAS}
    for row in rows:
        grouped[(row["method"], row["quota_percent"])].append(row)
    nested = {
        method: {quota: grouped[(method, quota)] for quota in QUOTAS}
        for method in METHODS
    }
    report = {"panel": args.panel, "records": len(rows), "methods": aggregate(nested)}
    (root / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (root / "summary.md").write_text(markdown(report))
    print(f"[summary] {args.panel}: {len(rows)} records -> {root / 'summary.md'}")


if __name__ == "__main__":
    main()
