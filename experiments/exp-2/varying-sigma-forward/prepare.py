#!/usr/bin/env python3
"""Freeze nested forward-rule panels and genuinely recursive goal splits."""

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
SIGMAS = (12, 24, 48, 96, 192, 394)
SEED = 20261217
RULE_FILES = ("csr_indices.bin", "csr_edge_labels.bin", "csr_offsets.bin")
THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99)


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
        for kind in ("base", "recursive"):
            for attribute in range(4):
                for threshold in THRESHOLDS:
                    code = int(threshold * 100)
                    source_id = f"fw_{kind}_sim_a{attribute}_t{code:02d}_{family}"
                    specs.append({"source_id": source_id, "family": family,
                                  "kind": kind, "attribute": attribute,
                                  "threshold": threshold})
    early = []
    for family in range(4):
        source_id = f"fw_base_sim_a{family}_t65_{family}"
        early.append(next(row for row in specs if row["source_id"] == source_id))
    remaining = [row for row in specs if row not in early]
    remainder = sorted(remaining, key=lambda row: stable("extension", row["source_id"]))[:330]
    return early, remainder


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
        document["rule"]["predicates"] = [{
            "kind": "similarity", "method": "jaccard",
            "lhs": {"var": 0, "attr": f"dense_{extension['attribute']}"},
            "op": ">=",
            "rhs": {"var": 2, "attr": f"dense_{extension['attribute']}"},
            "threshold": extension["threshold"],
        }]
    content = yaml.safe_dump(document, sort_keys=False)
    path = destination / "rule.yaml"
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(f"conflicting rule: {path}")
    else:
        path.write_text(content)


def prepare_rules():
    core = [f"fw_{kind}_{family}" for family in range(4)
            for kind in ("base", "recursive")]
    original = sorted(path.name for path in (DATASET / "rules/forward").iterdir()
                      if path.is_dir() and path.name.endswith(tuple(f"_{f}" for f in range(4)))
                      and path.name not in core)
    early, remainder = extension_specs()
    extension_by_id = {row["source_id"]: row for row in early + remainder}
    early_ids = [row["source_id"] for row in early]
    fillers = early_ids + sorted(original + [row["source_id"] for row in remainder],
                                 key=lambda item: stable("fill", item))
    if len(core) != 8 or len(original) != 52 or len(fillers) != 386:
        raise RuntimeError("forward rule pool does not have the expected shape")
    ordered_sources = sorted(core + fillers, key=lambda item: stable("order", item))
    mapping = {source_id: f"r{position:03d}_{source_id}"
               for position, source_id in enumerate(ordered_sources)}
    manifest = {"seed": SEED, "core": core, "early_similarity": early,
                "generated_extensions": extension_by_id, "fill_order": fillers,
                "mapping": mapping, "rule_to_source": {value: key for key, value in mapping.items()},
                "sigma": {}}
    for sigma in SIGMAS:
        selected = core + fillers[:sigma - len(core)]
        selected_set = set(selected)
        rule_ids = [mapping[source_id] for source_id in ordered_sources
                    if source_id in selected_set]
        if len(rule_ids) != sigma:
            raise RuntimeError(f"sigma{sigma}: selected {len(rule_ids)} rules")
        destination = EXPERIMENT / "rules" / f"sigma{sigma}"
        destination.mkdir(parents=True, exist_ok=True)
        actual = {path.name for path in destination.iterdir() if path.is_dir()}
        if actual - set(rule_ids):
            raise RuntimeError(f"unregistered rules in {destination}")
        for source_id in selected:
            extension = extension_by_id.get(source_id)
            source_id_base = (f"fw_{extension['kind']}_{extension['family']}"
                              if extension else source_id)
            source = DATASET / "rules/all" / source_id_base
            materialize_rule(source, destination / mapping[source_id], mapping[source_id],
                             extension)
        manifest["sigma"][str(sigma)] = {
            "count": sigma, "rule_ids": rule_ids,
            "sha256": digest_rules(destination, rule_ids)}
    temporary = EXPERIMENT / "frozen_rules.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(EXPERIMENT / "frozen_rules.json")
    print("[prepare] rules sigma=" + ",".join(map(str, SIGMAS)), flush=True)


def prepare_goals():
    rounds = {"train": (1, 2, 4, 8), "validation": (2, 4), "test": (2, 4, 8)}
    expected = {"train": 16, "validation": 8, "test": 12}
    output = EXPERIMENT / "goals"
    output.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        with (DATASET / "goals" / f"{split}.tsv").open() as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            fields = reader.fieldnames
            rows = [row for row in reader if row["family"] == "forward"
                    and int(row["relation"].split("_")[-1]) < 4]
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
        content = "\t".join(fields) + "\n"
        content += "".join("\t".join(row[field] for field in fields) + "\n"
                           for row in selected)
        path = output / f"{split}.tsv"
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
