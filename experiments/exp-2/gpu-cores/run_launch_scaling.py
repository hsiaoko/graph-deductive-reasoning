#!/usr/bin/env python3
"""Scan total GPU launch parallelism at a fixed 20-SM allocation."""

import argparse
import json
import os
from pathlib import Path

import run_scale05 as panel

ROOT = Path(__file__).resolve().parents[3]
base = panel.base
OUTPUT = ROOT / ".work_hdcv/exp2_gpu_block8_grid_scaling_scale05"
METHODS = ("agent-hybrid-star", "miniclean-dep-only-gpu")
FIXED_BLOCK = 8
GRID_VALUES = (8, 16, 32, 64, 128)
CONFIGURATIONS = tuple((grid, FIXED_BLOCK) for grid in GRID_VALUES)
LAUNCH_VARIABLES = (
    "GAR_DEDUCE_GRID_DIM", "GAR_DEDUCE_BLOCK_DIM",
    "GAR_AGENT_GPU_GRID_CAP", "GAR_AGENT_GPU_BLOCK_DIM",
)


def record_path(method, grid, block):
    return (OUTPUT / f"g{grid}_b{block}" / "scale05" / method /
            "sm25/rep1/record.json")


def launch_environment(method, grid, block):
    if method == "agent-hybrid-star":
        return {
            "GAR_AGENT_GPU_GRID_CAP": str(grid),
            "GAR_AGENT_GPU_BLOCK_DIM": str(block),
        }
    return {
        "GAR_DEDUCE_GRID_DIM": str(grid),
        "GAR_DEDUCE_BLOCK_DIM": str(block),
    }


def write_summary():
    rows = []
    for method in METHODS:
        for grid, block in CONFIGURATIONS:
            path = record_path(method, grid, block)
            if path.exists():
                rows.append(json.loads(path.read_text()))
    base.atomic_json(OUTPUT / "launch_scaling_summary.json", {
        "fixed_sm": 20,
        "cells": rows,
    })
    lines = [
        "# Total-launch-parallelism scaling at 20 SMs",
        "",
        "The Agent grid dimension is a cap; actual blocks are min(cap, "
        "ceil(total_work/block)). Speedup is relative to the lowest total-thread "
        "configuration within each scan.",
        "",
    ]
    lines.extend([
        f"## Fixed block = {FIXED_BLOCK}", "",
        "| Method | Grid | Block | Max threads | Wall (s) | Speedup | Hits | "
        "Derived | Eligible |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for method in METHODS:
        selected = []
        for grid in GRID_VALUES:
            path = record_path(method, grid, FIXED_BLOCK)
            if path.exists():
                selected.append(json.loads(path.read_text()))
        baseline = selected[0]["end_to_end_wall_seconds"] if selected else None
        for row in selected:
            elapsed = row["end_to_end_wall_seconds"]
            speedup = baseline / elapsed if baseline is not None else None
            lines.append(
                f"| {method} | {row['grid_dim']} | {row['block_dim']} | "
                f"{row['max_threads']} | {elapsed:.3f} | "
                f"{speedup:.3f} | {row['hits']}/{row['goals']} | "
                f"{row['derived']} | {row['eligible']} |"
                if speedup is not None else
                f"| {method} | {row['grid_dim']} | {row['block_dim']} | "
                f"{row['max_threads']} | {elapsed:.3f} |  | "
                f"{row['hits']}/{row['goals']} | {row['derived']} | "
                f"{row['eligible']} |"
            )
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for grid, block in CONFIGURATIONS:
            for name in LAUNCH_VARIABLES:
                os.environ.pop(name, None)
            environment = launch_environment(method, grid, block)
            os.environ.update(environment)
            base.WORK = OUTPUT / f"g{grid}_b{block}"
            base.PANEL_DIRECTORY = "scale05"
            base.MAX_RSS_GIB = 150.0
            record = base.run_cell(method, 25, 1, args.timeout)
            record.update({
                "launch_environment": environment,
                "grid_dim": grid,
                "block_dim": block,
                "max_threads": grid * block,
            })
            base.atomic_json(record_path(method, grid, block), record)
            write_summary()
            if not record["eligible"]:
                raise SystemExit(
                    f"ineligible launch-scaling cell: {method} g{grid} b{block}")
    print(f"[launch-scaling] completed {len(METHODS) * len(CONFIGURATIONS)} cells",
          flush=True)


if __name__ == "__main__":
    main()
