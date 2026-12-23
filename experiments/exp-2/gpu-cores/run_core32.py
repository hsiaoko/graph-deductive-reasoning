#!/usr/bin/env python3
"""Run the complete core32 CUDA-core panel without mixing full68 records."""

from pathlib import Path

import run as base

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent

base.WORK = ROOT / ".work_hdcv/exp2_gpu_cores_core32"
base.RULES = EXPERIMENT / "rules32"
base.MODEL = EXPERIMENT / "model32"


if __name__ == "__main__":
    base.main()
