#!/usr/bin/env python3
"""Build a full-scale CSR view with only the attributes used by core32."""

from pathlib import Path

import prepare_compact as base

ROOT = Path(__file__).resolve().parents[3]
base.SOURCE = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/immutable_csr")
base.DESTINATION = ROOT / ".work_hdcv/exp2_gpu_cores_full_dense4/csr_scale10_dense4"


if __name__ == "__main__":
    base.main()
