#!/usr/bin/env python3
"""Build a Scale-0.5 CSR view with only the attributes used by core32."""

from pathlib import Path

import prepare_compact as base

ROOT = Path(__file__).resolve().parents[3]
base.SOURCE = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/scalability/scale05/immutable_csr_v2")
base.DESTINATION = ROOT / ".work_hdcv/exp2_gpu_cores_scale05/csr_scale05_dense4"


if __name__ == "__main__":
    base.main()
