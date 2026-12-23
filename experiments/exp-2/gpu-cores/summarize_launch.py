#!/usr/bin/env python3
"""Summarize fixed-20-SM launch-configuration sensitivity results."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / ".work_hdcv/exp2_gpu_launch_scale05"
BASELINE = ROOT / ".work_hdcv/exp2_gpu_cores_scale05_formal/scale05"
METHODS = ("miniclean-dep-only-gpu", "agent-hybrid-star")
DEFAULT_GEOMETRY = {
    "miniclean-dep-only-gpu": "512 x 1024",
    "agent-hybrid-star": "cap 256 x 128",
}


def main():
    report = json.loads((OUTPUT / "launch_summary.json").read_text())
    assert report["fixed_sm"] == 20
    lines = [
        "# Fixed-20-SM launch-configuration sensitivity",
        "",
        "Each cell is one fresh-process repetition on Scale 0.5. Grid/block "
        "changes are launch tuning, not hardware scalability. Agent grid caps "
        "are upper bounds; small work items may launch fewer blocks.",
        "",
        "| Method | Configuration | Grid/block | Wall (s) | Speedup vs. default | "
        "Hits | Derived | Max RSS (GiB) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    cells = {row["method"]: [] for row in report["cells"]}
    for row in report["cells"]:
        cells[row["method"]].append(row)
    for method in METHODS:
        baseline_path = BASELINE / method / "sm25/rep1/record.json"
        baseline = json.loads(baseline_path.read_text())
        baseline_time = baseline["end_to_end_wall_seconds"]
        rows = [
            ("default", DEFAULT_GEOMETRY[method], baseline),
            *[
                (
                    row["launch_configuration"],
                    (
                    f"{row['launch_environment']['GAR_DEDUCE_GRID_DIM']} x "
                    f"{row['launch_environment']['GAR_DEDUCE_BLOCK_DIM']}"
                    if method == "miniclean-dep-only-gpu" else
                    f"cap {row['launch_environment']['GAR_AGENT_GPU_GRID_CAP']} x "
                    f"{row['launch_environment']['GAR_AGENT_GPU_BLOCK_DIM']}"
                ),
                    row,
                )
                for row in cells[method]
            ],
        ]
        for name, geometry, row in rows:
            elapsed = row["end_to_end_wall_seconds"]
            lines.append(
                f"| {method} | {name} | {geometry} | {elapsed:.3f} | "
                f"{baseline_time / elapsed:.3f} | {row['hits']}/{row['goals']} | "
                f"{row['derived']} | {row['max_rss_kib'] / 1024 ** 2:.1f} |"
            )
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"[summary] launch: {len(report['cells'])} records -> {OUTPUT / 'summary.md'}")


if __name__ == "__main__":
    main()
