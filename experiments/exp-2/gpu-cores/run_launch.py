#!/usr/bin/env python3
"""Run fixed-20-SM launch-configuration sensitivity cells on Scale 0.5."""

import json
import os
from pathlib import Path

import run_scale05 as panel

ROOT = Path(__file__).resolve().parents[3]
base = panel.base
OUTPUT = ROOT / ".work_hdcv/exp2_gpu_launch_scale05"
BASELINE = (ROOT / ".work_hdcv/exp2_gpu_cores_scale05_formal/scale05")
CONFIGURATIONS = (
    {
        "name": "deduce_g1024_b512",
        "method": "miniclean-dep-only-gpu",
        "env": {"GAR_DEDUCE_GRID_DIM": "1024", "GAR_DEDUCE_BLOCK_DIM": "512"},
    },
    {
        "name": "deduce_g2048_b256",
        "method": "miniclean-dep-only-gpu",
        "env": {"GAR_DEDUCE_GRID_DIM": "2048", "GAR_DEDUCE_BLOCK_DIM": "256"},
    },
    {
        "name": "agent_cap128_b256",
        "method": "agent-hybrid-star",
        "env": {"GAR_AGENT_GPU_GRID_CAP": "128", "GAR_AGENT_GPU_BLOCK_DIM": "256"},
    },
    {
        "name": "agent_cap512_b64",
        "method": "agent-hybrid-star",
        "env": {"GAR_AGENT_GPU_GRID_CAP": "512", "GAR_AGENT_GPU_BLOCK_DIM": "64"},
    },
)
LAUNCH_VARIABLES = (
    "GAR_DEDUCE_GRID_DIM", "GAR_DEDUCE_BLOCK_DIM",
    "GAR_AGENT_GPU_GRID_CAP", "GAR_AGENT_GPU_BLOCK_DIM",
)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cells = []
    for configuration in CONFIGURATIONS:
        for name in LAUNCH_VARIABLES:
            os.environ.pop(name, None)
        os.environ.update(configuration["env"])
        base.WORK = OUTPUT / configuration["name"]
        base.PANEL_DIRECTORY = "scale05"
        base.MAX_RSS_GIB = 150.0
        record = base.run_cell(configuration["method"], 25, 1, 1800)
        record["launch_configuration"] = configuration["name"]
        record["launch_environment"] = configuration["env"]
        record_path = (base.WORK / "scale05" / configuration["method"] /
                       "sm25/rep1/record.json")
        base.atomic_json(record_path, record)
        base.atomic_json(record_path.parent / "launch.json", configuration)
        cells.append(record)
        if not record["eligible"]:
            raise SystemExit(f"ineligible launch cell: {configuration['name']}")
    report = {"fixed_sm": 20, "cells": cells}
    base.atomic_json(OUTPUT / "launch_summary.json", report)
    print(f"[launch] completed {len(cells)} configurations", flush=True)


if __name__ == "__main__":
    main()
