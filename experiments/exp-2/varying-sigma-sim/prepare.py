#!/usr/bin/env python3
"""Build a nested similarity-rule panel and depth-stratified goal splits."""

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
DATASET = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc")
CSR02 = DATASET / "scalability/scale02/immutable_csr_v2"
CSR10 = DATASET / "immutable_csr"
SIGMAS = (56, 80, 104, 128)
SEED = 20261217
RULE_FILES = ("csr_indices.bin", "csr_edge_labels.bin", "csr_offsets.bin")


def stable(kind, identifier):
    return hashlib.sha256(f"{SEED}|{kind}|{identifier}".encode()).hexdigest()


def digest_rules(rule_root, rule_ids):
    digest = hashlib.sha256()
    for rule_id in rule_ids:
        digest.update(rule_id.encode())
        for path in sorted((rule_root / rule_id).iterdir()):
            if path.is_file():
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def extension_specs():
    specs = []
    for family in range(4):
        for attribute in range(4):
            for threshold in (0.85, 0.90, 0.95):
                source_id = (f"sim_ext_a{attribute}_t{int(threshold * 100):02d}_"
                             f"{family}")
                specs.append({"source_id": source_id, "family": family,
                              "attribute": attribute, "threshold": threshold})
    return specs


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != source.read_bytes():
            raise RuntimeError(f"conflicting file: {destination}")
        return
    shutil.copyfile(source, destination)


def materialize_rule(source, destination, rule_id, extension=None):
    destination.mkdir(parents=True, exist_ok=True)
    for name in RULE_FILES:
        copy_file(source / name, destination / name)
    document = yaml.safe_load((source / "rule.yaml").read_text())
    document["rule"]["id"] = rule_id
    document["rule"]["name"] = rule_id
    if extension is not None:
        predicate = document["rule"]["predicates"][0]
        predicate["lhs"]["attr"] = f"dense_{extension['attribute']}"
        predicate["rhs"]["attr"] = f"dense_{extension['attribute']}"
        predicate["threshold"] = extension["threshold"]
    content = yaml.safe_dump(document, sort_keys=False)
    path = destination / "rule.yaml"
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(f"conflicting rule: {path}")
    else:
        path.write_text(content)


def prepare_rules():
    core = sorted(path.name for path in (DATASET / "rules/core24").iterdir()
                  if path.is_dir())
    similarity = sorted(path.name for path in (DATASET / "rules/similarity").iterdir()
                        if path.is_dir())
    extensions = extension_specs()
    extension_by_id = {row["source_id"]: row for row in extensions}
    fillers = sorted([rule_id for rule_id in similarity if rule_id not in core] +
                     list(extension_by_id), key=lambda item: stable("fill", item))
    ordered_sources = sorted(core + fillers, key=lambda item: stable("order", item))
    mapping = {source_id: f"r{position:03d}_{source_id}"
               for position, source_id in enumerate(ordered_sources)}
    manifest = {"seed": SEED, "core": core, "extensions": extensions,
                "fill_order": fillers, "mapping": mapping, "sigma": {}}
    for sigma in SIGMAS:
        selected = core + fillers[:sigma - len(core)]
        if len(selected) != sigma:
            raise RuntimeError(f"sigma{sigma}: selected {len(selected)} rules")
        rule_ids = [mapping[source_id] for source_id in ordered_sources
                    if source_id in set(selected)]
        destination = EXPERIMENT / "rules" / f"sigma{sigma}"
        destination.mkdir(parents=True, exist_ok=True)
        expected = set(rule_ids)
        actual = {path.name for path in destination.iterdir() if path.is_dir()}
        if actual != expected and actual & expected != actual:
            raise RuntimeError(f"unregistered rules in {destination}")
        for source_id in selected:
            source = (DATASET / "rules/similarity" / f"sim_jaccard_{extension_by_id[source_id]['family']}"
                      if source_id in extension_by_id else
                      DATASET / "rules/all" / source_id)
            materialize_rule(source, destination / mapping[source_id], mapping[source_id],
                             extension_by_id.get(source_id))
        manifest["sigma"][str(sigma)] = {
            "count": sigma, "rule_ids": rule_ids,
            "sha256": digest_rules(destination, rule_ids)}
    temporary = EXPERIMENT / "frozen_rules.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(EXPERIMENT / "frozen_rules.json")
    print("[prepare] rules sigma=" + ",".join(map(str, SIGMAS)), flush=True)


def prepare_goals():
    rounds = {"train": (1, 2, 4, 8), "validation": (2, 4), "test": (1, 2, 4, 8)}
    expected = {"train": 16, "validation": 8, "test": 16}
    output = EXPERIMENT / "goals"
    output.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        with (DATASET / "goals" / f"{split}.tsv").open() as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            fields = reader.fieldnames
            rows = [row for row in reader if row["family"] == "similarity"]
        groups = defaultdict(list)
        for row in rows:
            groups[(row["relation"], int(row["round"]))].append(row)
        selected = []
        for relation in sorted({row["relation"] for row in rows}):
            for depth in rounds[split]:
                group = sorted(groups[(relation, depth)],
                               key=lambda row: stable("goal", row["goal_id"]))
                if not group:
                    raise RuntimeError(f"missing {split} goal for {relation} depth {depth}")
                selected.append(group[0])
        selected.sort(key=lambda row: (row["relation"], int(row["round"])))
        if len(selected) != expected[split]:
            raise RuntimeError(f"{split}: selected {len(selected)} goals")
        path = output / f"{split}.tsv"
        content = "\t".join(fields) + "\n"
        content += "".join("\t".join(row[field] for field in fields) + "\n"
                           for row in selected)
        if path.exists():
            if path.read_text() != content:
                raise RuntimeError(f"conflicting goal panel: {path}")
        else:
            path.write_text(content)
        print(f"[prepare] {split} goals={len(selected)}", flush=True)


def main():
    for csr in (CSR02, CSR10):
        if not (csr / "meta.yaml").exists():
            raise RuntimeError(f"missing CSR: {csr}")
    prepare_rules()
    prepare_goals()


if __name__ == "__main__":
    main()
