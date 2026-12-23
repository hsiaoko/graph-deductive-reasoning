#!/usr/bin/env python3
"""Run an independent Scale 1.0 repeat with the frozen Scale 0.2 assets."""

from pathlib import Path

import run as pilot

ROOT = pilot.ROOT
EXPERIMENT = pilot.EXPERIMENT
WORK = ROOT / ".work_hdcv/exp2_scalability_star_scale10_repeat"
SOURCE_SCALE02 = ROOT / ".work_hdcv/exp2_scalability_star/scale02"
OUTPUT = EXPERIMENT / "scale10-repeat"


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    alias = WORK / "scale02"
    if not alias.exists():
        alias.symlink_to(SOURCE_SCALE02, target_is_directory=True)
    if alias.resolve() != SOURCE_SCALE02.resolve():
        raise RuntimeError("Scale 0.2 asset alias points to the wrong directory")
    pilot.WORK = WORK
    pilot.BASE.BIN = ROOT / "build/bin/gar_reason"
    pilot.BASE.TRAIN_BIN = ROOT / "build/bin/gar_train_policy"
    pilot.BASE.WALL_LIMIT = 120
    dataset = pilot.Dataset(1.0)
    dataset.work.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test", "teacher"):
        source = EXPERIMENT / "goals" / f"{split}.tsv"
        destination = dataset.work / f"{split}_goals.tsv"
        if not destination.exists():
            destination.hardlink_to(source)
    if dataset.rules.resolve() != (EXPERIMENT / "rules68").resolve():
        raise RuntimeError("Scale 1.0 repeat is not using the Scale 0.2 rules68 panel")
    pilot.train(dataset)
    pilot.validate(dataset)
    pilot.test(dataset)
    pilot.aggregate(dataset, OUTPUT)
    print(f"[scale10-repeat] complete: {OUTPUT / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
