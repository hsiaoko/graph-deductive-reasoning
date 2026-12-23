#!/usr/bin/env python3
"""Run optimized-Agent strong scaling on the frozen Scale-0.5 panel."""

import os

import run_scale05 as panel

ROOT = panel.ROOT
base = panel.base
base.WORK = ROOT / os.environ.get(
    "GAR_AGENT_WORK", ".work_hdcv/exp2_gpu_fast_names_scale05")
base.PANEL_DIRECTORY = "scale05"
base.MAX_RSS_GIB = 150.0
QUOTAS = (5, 13, 25, 50, 75, 100)


if __name__ == "__main__":
    for quota in QUOTAS:
        record = base.run_cell("agent-hybrid-star", quota, 1, 1800)
        if not record["eligible"]:
            raise SystemExit(f"ineligible optimized Agent cell: sm={quota}")
