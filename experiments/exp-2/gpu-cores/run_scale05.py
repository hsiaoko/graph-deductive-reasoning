#!/usr/bin/env python3
"""Run the Scale-0.5 core32 CUDA-core panel with a 150-GiB guard."""

from pathlib import Path

import run as base

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent

base.WORK = ROOT / ".work_hdcv/exp2_gpu_cores_scale05_formal"
base.CSR = ROOT / ".work_hdcv/exp2_gpu_cores_scale05/csr_scale05_dense4"
base.RULES = EXPERIMENT / "rules32"
base.MODEL = EXPERIMENT / "model32"
base.SCALE = 0.5
base.PANEL_DIRECTORY = "scale05"
base.MAX_RSS_GIB = 150.0


if __name__ == "__main__":
    base.main()
