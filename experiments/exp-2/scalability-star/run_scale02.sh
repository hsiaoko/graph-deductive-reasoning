#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

python3 experiments/exp-2/scalability-star/prepare.py --phase all --scales 0.2
python3 experiments/exp-2/scalability-star/rebuild_csr.py --scale 0.2
python3 experiments/exp-2/scalability-star/run.py --scale 0.2 --phase all --wall-limit 120
