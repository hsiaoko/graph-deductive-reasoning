#!/usr/bin/env python3
"""Freeze the core32 panel for the GPU CUDA-core experiment."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
SOURCE = ROOT / "experiments/exp-2/scalability-star/rules68"
LEARNED_SOURCE = EXPERIMENT / "model/rules_learned_quality"
GOALS = ROOT / "experiments/exp-2/scalability-star/goals/test.tsv"
PROOFS = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/proofs/proof_steps.tsv")
RULE_FILES = ("rule.yaml", "csr_indices.bin", "csr_edge_labels.bin", "csr_offsets.bin")


def selected_sources():
    return ([f"fw_base_{family}" for family in range(8)]
            + [f"fw_recursive_{family}" for family in range(8)]
            + [f"sim_jaccard_{family}" for family in range(4)]
            + [f"mixed_{family}" for family in range(4)]
            + [f"fw_cc_{family}" for family in range(8)])


def copy_rules(source_root, destination):
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    source_to_id = {row["source_id"]: row["rule_id"] for row in manifest["mapping"]}
    destination.mkdir(parents=True)
    mapping = []
    for source_id in selected_sources():
        rule_id = source_to_id[source_id]
        (destination / rule_id).mkdir()
        for name in RULE_FILES:
            shutil.copyfile(source_root / rule_id / name, destination / rule_id / name)
        mapping.append({"source_id": source_id, "rule_id": rule_id})
    return mapping


def digest_rules(path):
    digest = hashlib.sha256()
    for rule in sorted(item for item in path.iterdir() if item.is_dir()):
        digest.update(rule.name.encode())
        for name in RULE_FILES:
            digest.update(name.encode())
            digest.update((rule / name).read_bytes())
    return digest.hexdigest()


def audit_proofs(mapping):
    retained = {row["source_id"] for row in mapping}
    with GOALS.open() as stream:
        goals = {row["goal_id"] for row in csv.DictReader(stream, delimiter="\t")}
    used = set()
    with PROOFS.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["goal_id"] in goals:
                used.add(row["rule_id"])
    missing = used - retained
    if missing:
        raise RuntimeError(f"core32 loses proof rules: {sorted(missing)}")
    return sorted(used)


def main():
    plain = EXPERIMENT / "rules32"
    learned = EXPERIMENT / "model32/rules_learned_quality"
    if plain.exists() or learned.exists():
        raise RuntimeError("rules32 or model32 already exists; refusing to overwrite")
    mapping = copy_rules(SOURCE, plain)
    learned_mapping = copy_rules(LEARNED_SOURCE, learned)
    for name in ("proof_star.bin", "proof_star.meta", "star_training_manifest.json"):
        shutil.copyfile(EXPERIMENT / "model" / name, EXPERIMENT / "model32" / name)
    if mapping != learned_mapping:
        raise RuntimeError("plain and learned rule mappings differ")
    manifest = {
        "rules": len(mapping),
        "source_rules": 68,
        "goals": 20,
        "families": {"forward": 16, "similarity": 4, "mixed": 4, "hard_cc": 8},
        "mapping": mapping,
        "proof_rules": audit_proofs(mapping),
        "plain_sha256": digest_rules(plain),
        "learned_sha256": digest_rules(learned),
    }
    (EXPERIMENT / "rules32.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("[prepare] core32 frozen; all 20 goal proof rules retained")


if __name__ == "__main__":
    main()
