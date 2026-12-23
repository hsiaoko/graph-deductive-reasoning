#!/usr/bin/env python3
"""Freeze the 68-rule, 50-goal scalability-star panel."""

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRAPH = load("scalability_prepare", ROOT / "experiments/exp-2/scalability/prepare.py")
GRAPH.SCALES = (0.2, 0.4, 0.5, 0.6, 0.8, 1.0)
MICRO = load("policy_micro", ROOT / "experiments/exp-2/policy-micro-pilot/run.py")
RULES = EXPERIMENT / "rules68"
ORDER_SEED = 20261214


def csr_path(scale):
    if scale in (0.6, 0.8):
        name = GRAPH.scale_name(scale)
        return Path("/ssd_data/zhuxk/workspace/policy_workspace") / name / "immutable_csr_v2"
    if scale == 1.0:
        return GRAPH.csr_path(scale)
    return GRAPH.scale_root(scale) / "immutable_csr_v2"


RULE_FILES = ("rule.yaml", "csr_indices.bin", "csr_edge_labels.bin", "csr_offsets.bin")


def read_goals(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_goals(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stable(row, salt):
    return hashlib.sha256(f"{salt}|{row['goal_id']}".encode()).hexdigest()


def take(groups, family, depth=None, count=None, salt="panel", prefix=None):
    rows = groups[family]
    if prefix is not None:
        rows = [row for row in rows if row["goal_id"].startswith(prefix)]
    if depth is not None:
        rows = [row for row in rows if int(row["round"]) == depth]
    rows = sorted(rows, key=lambda row: stable(row, salt))
    if count is not None:
        if len(rows) < count:
            raise RuntimeError(f"insufficient {family} goals at depth {depth}")
        rows = rows[:count]
    return rows


def prepare_goals():
    source = GRAPH.DATASET / "goals"
    panels = {}
    for split in ("train", "validation", "test"):
        groups = {}
        for row in read_goals(source / f"{split}.tsv"):
            groups.setdefault(row["family"], []).append(row)
        panels[split] = groups

    train = []
    for family in range(8):
        for depth in (1, 2, 4, 8):
            train += take(panels["train"], "forward", depth, 1, "train-forward",
                          prefix=f"fw_{family}_")
    for family in range(4):
        for depth in (1, 2, 4, 8):
            train += take(panels["train"], "similarity", depth, 1, "train-similarity",
                          prefix=f"sim_{family}_")
    train += take(panels["train"], "mixed")

    validation = []
    for family in range(8):
        for depth in (2, 4):
            validation += take(panels["validation"], "forward", depth, 1,
                               "validation-forward", prefix=f"fw_{family}_")
    for family in range(4):
        for depth in (2, 4):
            validation += take(panels["validation"], "similarity", depth, 1,
                               "validation-similarity", prefix=f"sim_{family}_")
    validation += take(panels["validation"], "mixed")

    full_test = []
    for depth, count in ((1, 6), (2, 6), (4, 7), (8, 7)):
        full_test += take(panels["test"], "forward", depth, count, "test-forward")
    for family in range(4):
        for depth in (1, 2, 4, 8):
            full_test += take(panels["test"], "similarity", depth, 1, "test-similarity",
                              prefix=f"sim_{family}_")
    full_test += take(panels["test"], "mixed")
    write_goals(EXPERIMENT / "goals/test_full50.tsv", full_test)

    test = []
    for depth, count in ((1, 2), (2, 2), (4, 3), (8, 3)):
        rows = [row for row in full_test
                if row["family"] == "forward" and int(row["round"]) == depth]
        rows.sort(key=lambda row: stable(row, "light-test-forward-v1"))
        test += rows[:count]
    for depth in (1, 2, 4, 8):
        rows = [row for row in full_test
                if row["family"] == "similarity" and int(row["round"]) == depth]
        rows.sort(key=lambda row: stable(row, "light-test-similarity-v1"))
        test += rows[:2]
    rows = [row for row in full_test if row["family"] == "mixed"]
    rows.sort(key=lambda row: stable(row, "light-test-mixed-v1"))
    test += rows[:2]

    expected = {"train": 64, "validation": 32, "test": 20}
    for split, rows in (("train", train), ("validation", validation), ("test", test)):
        if len(rows) != expected[split]:
            raise RuntimeError(f"{split} has {len(rows)} goals")
        write_goals(EXPERIMENT / "goals" / f"{split}.tsv", rows)
    specs = [row["spec"] for rows in (train, validation, test) for row in rows]
    if len(specs) != len(set(specs)):
        raise RuntimeError("goal splits overlap")
    write_goals(EXPERIMENT / "goals/teacher.tsv", train + validation)
    smoke = [validation[0], validation[1], validation[15], validation[16], validation[-1]]
    write_goals(EXPERIMENT / "goals/smoke.tsv", smoke)
    manifest = {split: {"count": len(rows),
                        "sha256": GRAPH.sha256(EXPERIMENT / "goals" / f"{split}.tsv")
                        if hasattr(GRAPH, "sha256") else hashlib.sha256(
                            (EXPERIMENT / "goals" / f"{split}.tsv").read_bytes()).hexdigest(),
                        "families": {name: sum(row["family"] == name for row in rows)
                                     for name in ("forward", "similarity", "mixed")}}
                for split, rows in (("train", train), ("validation", validation),
                                    ("test", test))}
    (EXPERIMENT / "goals/manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("[prepare] goals train=64 validation=32 test=20", flush=True)


def prepare_rules():
    manifest_path = EXPERIMENT / "rules68.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["rules"] == 68 and manifest["order_seed"] == ORDER_SEED:
            print("[prepare] rules68 reused", flush=True)
            return
        raise RuntimeError("rules68 manifest belongs to another configuration")
    if not GRAPH.RULES.exists():
        GRAPH.prepare_metadata()
    temporary = EXPERIMENT / ".rules68.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    sources = temporary / "source"
    sources.mkdir(parents=True)
    source_ids = sorted(path.name for path in GRAPH.RULES.iterdir() if path.is_dir())
    for source_id in source_ids:
        destination = sources / source_id
        destination.mkdir()
        for name in RULE_FILES:
            shutil.copyfile(GRAPH.RULES / source_id / name, destination / name)
    thresholds = (0.35, 0.50, 0.65, 0.80)
    for family in range(8):
        source_id = f"fw_cc_{family}"
        destination = sources / source_id
        MICRO.write_hard_cc(GRAPH.DATASET / "rules/all" / source_id, destination, 1)
        path = destination / "rule.yaml"
        data = yaml.safe_load(path.read_text())
        predicate = data["rule"]["predicates"][0]
        predicate["lhs"]["attr"] = f"dense_{family % 4}"
        predicate["rhs"]["attr"] = f"dense_{family % 4}"
        predicate["threshold"] = thresholds[family % 4]
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        source_ids.append(source_id)

    rng = random.Random(ORDER_SEED)
    rng.shuffle(source_ids)
    output = temporary / "final"
    output.mkdir()
    mapping = []
    for position, source_id in enumerate(source_ids):
        rule_id = f"r{position:02d}_{source_id}"
        destination = output / rule_id
        destination.mkdir()
        for name in RULE_FILES[1:]:
            shutil.copyfile(sources / source_id / name, destination / name)
        data = yaml.safe_load((sources / source_id / "rule.yaml").read_text())
        data["rule"]["id"] = rule_id
        data["rule"]["name"] = rule_id
        (destination / "rule.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        mapping.append({"position": position, "source_id": source_id, "rule_id": rule_id})

    digest = hashlib.sha256()
    similarity_count = 0
    for rule_id in sorted(path.name for path in output.iterdir()):
        digest.update(rule_id.encode())
        for path in sorted((output / rule_id).iterdir()):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        predicates = yaml.safe_load((output / rule_id / "rule.yaml").read_text())[
            "rule"].get("predicates", [])
        similarity_count += any(p.get("kind") == "similarity" for p in predicates)
    if len(mapping) != 68 or similarity_count != 52:
        raise RuntimeError("rules68 content mismatch")
    manifest = {"rules": 68, "similarity_rules": similarity_count,
                "order_seed": ORDER_SEED, "sha256": digest.hexdigest(),
                "mapping": mapping}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if RULES.exists():
        raise RuntimeError(f"unregistered rules path exists: {RULES}")
    output.replace(RULES)
    shutil.rmtree(temporary)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("[prepare] rules=68 similarity=52", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scales", default="0.2")
    parser.add_argument("--phase", choices=("metadata", "sample", "convert", "all"),
                        default="all")
    args = parser.parse_args()
    scales = GRAPH.parse_scales(args.scales)
    prepare_rules()
    prepare_goals()
    if args.phase in ("sample", "all"):
        GRAPH.sample(scales)
    if args.phase in ("convert", "all"):
        for scale in scales:
            GRAPH.convert_scale(scale)


if __name__ == "__main__":
    main()
