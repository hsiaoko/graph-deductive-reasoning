#!/usr/bin/env python3
"""Run the shared-GPU-base Agent on the frozen Scale-0.5 core32 panel."""

import os

import run_scale05 as panel

ROOT = panel.ROOT
base = panel.base
base.WORK = ROOT / os.environ.get(
    "GAR_AGENT_WORK", ".work_hdcv/exp2_gpu_shared_base_scale05")
base.PANEL_DIRECTORY = "scale05"
base.MAX_RSS_GIB = 150.0


if __name__ == "__main__":
    record = base.run_cell("agent-hybrid-star", 25, 1, 1800)
    if not record["eligible"]:
        raise SystemExit("shared-GPU-base Agent panel is ineligible")
