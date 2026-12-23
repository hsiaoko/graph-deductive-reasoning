#!/usr/bin/env python3
"""Freeze nested, performance-blind rule subsets and the shared goal panel."""

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
SOURCE_EXPERIMENT = ROOT / "experiments/exp-2/scalability-star"
DATASET = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc")
CSR = DATASET / "scalability/scale02/immutable_csr_v2"
SIGMAS = (24, 36, 48, 60, 68, 80, 92, 104, 116, 128)
RULE_ORDER_SEED = 20261215
RULE_FILES = ("csr_indices.bin", "csr_edge_labels.bin", "csr_offsets.bin")


def read_goals(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def digest_rules(rule_root, rule_ids):
    digest = hashlib.sha256()
    for rule_id in rule_ids:
        digest.update(rule_id.encode())
        for path in sorted((rule_root / rule_id).iterdir()):
            if path.is_file():
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def hardlink(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not os.path.samefile(source, destination):
            raise RuntimeError(f"conflicting rule file: {destination}")
        return
    os.link(source, destination)


def materialize_extension(source_id, rule_id, destination):
    source = DATASET / "rules/all" / source_id
    for name in RULE_FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != (source / name).read_bytes():
                raise RuntimeError(f"conflicting extension rule file: {target}")
        else:
            shutil.copyfile(source / name, target)
    document = yaml.safe_load((source / "rule.yaml").read_text())
    document["rule"]["id"] = rule_id
    document["rule"]["name"] = rule_id
    content = yaml.safe_dump(document, sort_keys=False)
    path = destination / "rule.yaml"
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(f"conflicting extension rule: {path}")
        return
    path.write_text(content)


def proof_backbone(rule_mapping):
    goals = {row["goal_id"] for row in read_goals(SOURCE_EXPERIMENT / "goals/test_full50.tsv")}
    source_ids = set()
    with (DATASET / "proofs/proof_steps.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["goal_id"] in goals:
                source_ids.add(row["rule_id"])
    by_source = {row["source_id"]: row["rule_id"] for row in rule_mapping}
    missing = source_ids - set(by_source)
    if missing:
        raise RuntimeError(f"proof rules missing from rules68: {sorted(missing)}")
    backbone = {by_source[rule_id] for rule_id in source_ids}
    if len(backbone) != 24:
        raise RuntimeError(f"expected 24 proof-backbone rules, found {len(backbone)}")
    return backbone


def prepare_rules():
    manifest = json.loads((SOURCE_EXPERIMENT / "rules68.json").read_text())
    original_mapping = sorted(manifest["mapping"], key=lambda row: row["position"])
    original_ordered = [row["rule_id"] for row in original_mapping]
    source_rules = SOURCE_EXPERIMENT / "rules68"
    backbone = proof_backbone(original_mapping)
    original_fillers = sorted((set(original_ordered) - backbone),
                              key=lambda rule_id: hashlib.sha256(
                                  f"{RULE_ORDER_SEED}|{rule_id}".encode()).hexdigest())

    used_sources = {row["source_id"] for row in original_mapping}
    extension_sources = sorted(
        (path.name for path in (DATASET / "rules/all").iterdir()
         if path.is_dir() and path.name not in used_sources),
        key=lambda source_id: hashlib.sha256(
            f"{RULE_ORDER_SEED}|{source_id}".encode()).hexdigest())
    extension_sources = extension_sources[:max(SIGMAS) - len(original_ordered)]
    extension_mapping = [
        {"position": position, "source_id": source_id,
         "rule_id": f"r{position:02d}_{source_id}"}
        for position, source_id in enumerate(extension_sources, len(original_ordered))
    ]
    extension_ordered = [row["rule_id"] for row in extension_mapping]
    extension_by_id = {row["rule_id"]: row["source_id"] for row in extension_mapping}
    ordered = original_ordered + extension_ordered
    fillers = original_fillers + extension_ordered
    output_manifest = {"rule_order_seed": RULE_ORDER_SEED,
                       "proof_backbone": sorted(backbone),
                       "extension": extension_mapping, "sigma": {}}
    previous_path = EXPERIMENT / "frozen_rules.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {"sigma": {}}
    for sigma in SIGMAS:
        selected = set(backbone)
        selected.update(fillers[:sigma - len(backbone)])
        rule_ids = [rule_id for rule_id in ordered if rule_id in selected]
        if len(rule_ids) != sigma:
            raise RuntimeError(f"sigma {sigma} selected {len(rule_ids)} rules")
        destination = EXPERIMENT / "rules" / f"sigma{sigma}"
        destination.mkdir(parents=True, exist_ok=True)
        actual = {path.name for path in destination.iterdir() if path.is_dir()}
        if actual - set(rule_ids):
            raise RuntimeError(f"unregistered rules in {destination}: {sorted(actual - set(rule_ids))}")
        for rule_id in rule_ids:
            if rule_id in extension_by_id:
                materialize_extension(extension_by_id[rule_id], rule_id, destination / rule_id)
            else:
                for source in (source_rules / rule_id).iterdir():
                    if source.is_file():
                        hardlink(source, destination / rule_id / source.name)
        entry = {"count": sigma, "rule_ids": rule_ids,
                 "sha256": digest_rules(destination, rule_ids)}
        if str(sigma) in previous["sigma"] and previous["sigma"][str(sigma)] != entry:
            raise RuntimeError(f"sigma {sigma} would change an existing frozen subset")
        output_manifest["sigma"][str(sigma)] = entry
    temporary = EXPERIMENT / "frozen_rules.json.tmp"
    temporary.write_text(json.dumps(output_manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(EXPERIMENT / "frozen_rules.json")
    print("[prepare] nested rules sigma=" + ",".join(map(str, SIGMAS)), flush=True)


def prepare_goals():
    output = EXPERIMENT / "goals"
    output.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        source = SOURCE_EXPERIMENT / "goals" / f"{split}.tsv"
        destination = output / f"{split}.tsv"
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise RuntimeError(f"conflicting goal panel: {destination}")
        if not destination.exists():
            shutil.copyfile(source, destination)
        expected = {"train": 64, "validation": 32, "test": 20}[split]
        rows = read_goals(destination)
        if len(rows) != expected:
            raise RuntimeError(f"{split} has {len(rows)} goals, expected {expected}")
    print("[prepare] goals train=64 validation=32 test=20", flush=True)


def main():
    if not (CSR / "meta.yaml").exists():
        raise RuntimeError(f"missing scale02 CSR: {CSR}")
    prepare_rules()
    prepare_goals()


if __name__ == "__main__":
    main()
