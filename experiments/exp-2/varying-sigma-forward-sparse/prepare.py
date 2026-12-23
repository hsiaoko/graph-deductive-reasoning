#!/usr/bin/env python3
"""Generate goal-relevant sparse forward panels without a match cap."""

import csv
import hashlib
import json
import shutil
import struct
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
DATASET = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc")
CSR02 = DATASET / "scalability/scale02/immutable_csr_v2"
CSR10 = DATASET / "immutable_csr"
SOURCE_GOALS = ROOT / "experiments/exp-2/varying-sigma-forward/goals"
SIGMAS = (6, 12, 24, 48, 96)
PANEL_SIGMAS = SIGMAS + (192, 384)
SEED = 20261218
THRESHOLDS = (0.55, 0.75, 0.90, 0.95, 0.99)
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


def write_u32(path, values):
    path.write_bytes(struct.pack(f"<{len(values)}I", *values))


def write_csr(destination, edges, num_vertices):
    offsets = [0] * (num_vertices + 1)
    for src, _, _ in edges:
        offsets[src + 1] += 1
    for index in range(1, len(offsets)):
        offsets[index] += offsets[index - 1]
    indices = [0] * len(edges)
    labels = [0] * len(edges)
    cursor = offsets[:-1].copy()
    for src, dst, label in edges:
        position = cursor[src]
        indices[position] = dst
        labels[position] = label
        cursor[src] += 1
    write_u32(destination / "csr_offsets.bin", offsets)
    write_u32(destination / "csr_indices.bin", indices)
    write_u32(destination / "csr_edge_labels.bin", labels)


def materialize(destination, rule_id, labels, edges, num_vertices, pivot, head,
                predicate=None):
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(f"refusing to overwrite generated rule: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    write_csr(destination, edges, num_vertices)
    document = {"rule": {
        "id": rule_id,
        "name": rule_id,
        "labels": labels,
        "pattern": {
            "nodes": [{"id": node} for node in range(num_vertices)],
            "pivot": pivot,
        },
        "consequent": {"kind": "edge", "src": 0, "dst": pivot[1], "label": head},
    }}
    if predicate is not None:
        document["rule"]["predicates"] = [predicate]
    (destination / "rule.yaml").write_text(yaml.safe_dump(document, sort_keys=False))


def core_specs():
    specs = []
    for family in range(4):
        a, b, c = 64 + 3 * family, 65 + 3 * family, 66 + 3 * family
        names = f"fw_a_{family:02d}", f"fw_b_{family:02d}", f"fw_c_{family:02d}"
        specs.append({
            "source_id": f"core_fw_base_{family}", "family": family,
            "kind": "core_base", "labels": dict(zip(names, (a, b, c))),
            "edges": [(0, 1, a), (1, 2, b)], "vertices": 3, "pivot": [0, 2], "head": names[2],
        })
        specs.append({
            "source_id": f"core_fw_recursive_{family}", "family": family,
            "kind": "core_recursive", "labels": dict(zip(names, (a, b, c))),
            "edges": [(0, 1, c), (1, 2, b)], "vertices": 3, "pivot": [0, 2], "head": names[2],
        })
    return specs


def filler_specs(thresholds=THRESHOLDS):
    specs = []
    for family in range(4):
        a, b, c = 64 + 3 * family, 65 + 3 * family, 66 + 3 * family
        label_names = {
            f"fw_a_{family:02d}": a, f"fw_b_{family:02d}": b,
            f"fw_c_{family:02d}": c,
        }
        for kind in ("l2", "l4"):
            for attribute in range(4):
                for threshold in thresholds:
                    code = int(threshold * 100)
                    source_id = f"near_{kind}_f{family}_a{attribute}_t{code:02d}"
                    edges = ([(0, 1, a), (1, 2, b)] if kind == "l2" else
                             [(0, 1, a), (1, 2, b), (2, 3, a), (3, 4, b)])
                    specs.append({
                        "source_id": source_id, "family": family, "kind": kind,
                        "attribute": attribute, "threshold": threshold,
                        "labels": label_names, "edges": edges,
                        "vertices": 3 if kind == "l2" else 5,
                        "pivot": [0, 2 if kind == "l2" else 4],
                        "head": f"fw_c_{family:02d}",
                        "match_structure": f"connected_{kind}_alternating_fw_a_fw_b",
                    })
    return specs


def prepare_rules():
    core = core_specs()
    fillers = filler_specs()
    early_ids = {
        "near_l2_f0_a0_t90",
        "near_l4_f1_a1_t90",
        "near_l2_f2_a2_t90",
        "near_l4_f3_a3_t90",
    }
    early = [spec for spec in fillers if spec["source_id"] in early_ids]
    early.sort(key=lambda spec: spec["source_id"])
    remainder = [spec for spec in fillers if spec["source_id"] not in early_ids]
    remainder.sort(key=lambda spec: stable("filler", spec["source_id"]))
    kind_quotas = {
        sigma: {"l2": quota, "l4": quota, "l5": 0}
        for sigma, quota in zip(SIGMAS, (0, 2, 8, 20, 44))
    }
    ordered_fillers = early.copy()
    kind_counts = {kind: sum(spec["kind"] == kind for spec in ordered_fillers)
                   for kind in ("l2", "l4", "l5")}
    for spec in remainder:
        if len(ordered_fillers) == SIGMAS[-1] - len(core):
            break
        target = next(sigma for sigma in SIGMAS
                      if len(ordered_fillers) < sigma - len(core))
        if kind_counts[spec["kind"]] >= kind_quotas[target][spec["kind"]]:
            continue
        ordered_fillers.append(spec)
        kind_counts[spec["kind"]] += 1
    if len(ordered_fillers) != SIGMAS[-1] - len(core):
        raise RuntimeError("not enough fillers for the L2/L4 quotas")
    all_specs = core + ordered_fillers
    by_id = {spec["source_id"]: spec for spec in all_specs}
    ordered_sources = sorted(by_id, key=lambda source_id: stable("order", source_id))
    mapping = {source_id: f"r{position:03d}_{source_id}"
               for position, source_id in enumerate(ordered_sources)}
    manifest = {
        "seed": SEED, "match_cap": 0, "match_cap_semantics": "unlimited",
        "sigmas": list(SIGMAS), "kind_quotas": kind_quotas, "mapping": mapping,
        "rule_to_source": {rule_id: source_id for source_id, rule_id in mapping.items()},
        "match_structures": {
            spec["source_id"]: spec["match_structure"]
            for spec in all_specs if "match_structure" in spec},
        "sigma": {},
    }
    for sigma in SIGMAS:
        selected_core = core[:min(sigma, len(core))]
        selected = selected_core + ordered_fillers[:sigma - len(selected_core)]
        selected_ids = {spec["source_id"] for spec in selected}
        rule_ids = [mapping[source_id] for source_id in ordered_sources
                    if source_id in selected_ids]
        if len(rule_ids) != sigma:
            raise RuntimeError(f"sigma{sigma}: selected {len(rule_ids)} rules")
        destination = EXPERIMENT / "rules" / f"sigma{sigma}"
        destination.mkdir(parents=True, exist_ok=True)
        if any(destination.iterdir()):
            raise RuntimeError(f"refusing to overwrite generated panel: {destination}")
        for spec in selected:
            predicate = None
            if spec["kind"] in ("l2", "l4"):
                rhs_var = 2 if spec["kind"] == "l2" else 3
                predicate = {
                    "kind": "similarity", "method": "jaccard",
                    "lhs": {"var": 1, "attr": f"dense_{spec['attribute']}"},
                    "op": ">=",
                    "rhs": {"var": rhs_var, "attr": f"dense_{spec['attribute']}"},
                    "threshold": spec["threshold"],
                }
            rule_id = mapping[spec["source_id"]]
            materialize(destination / rule_id, rule_id, spec["labels"], spec["edges"],
                        spec["vertices"], spec["pivot"], spec["head"], predicate)
        manifest["sigma"][str(sigma)] = {
            "count": sigma, "rule_ids": rule_ids,
            "sha256": digest_rules(destination, rule_ids),
        }
    benchmark = next(spec for spec in early if spec["kind"] == "l4")
    predicate = {
        "kind": "similarity", "method": "jaccard",
        "lhs": {"var": 1, "attr": f"dense_{benchmark['attribute']}"},
        "op": ">=", "rhs": {"var": 3, "attr": f"dense_{benchmark['attribute']}"},
        "threshold": benchmark["threshold"],
    }
    rule_id = mapping[benchmark["source_id"]]
    materialize(EXPERIMENT / "microbenchmark" / "rules" / rule_id, rule_id,
                benchmark["labels"], benchmark["edges"], benchmark["vertices"],
                benchmark["pivot"], benchmark["head"], predicate)
    manifest["microbenchmark"] = {
        "rule_id": rule_id, "source_id": benchmark["source_id"],
        "goal": "fw_c_01(entity:8333353,entity:8333354)",
        "match_structure": benchmark["match_structure"],
    }
    (EXPERIMENT / "frozen_rules.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("[prepare] sparse L2/L4 rules sigma=" + ",".join(map(str, SIGMAS)), flush=True)


def prepare_goals():
    destination = EXPERIMENT / "goals"
    destination.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        source = SOURCE_GOALS / f"{split}.tsv"
        target = destination / f"{split}.tsv"
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise RuntimeError(f"conflicting goals: {target}")
        else:
            shutil.copyfile(source, target)
        with source.open() as stream:
            count = sum(1 for _ in csv.DictReader(stream, delimiter="\t"))
        print(f"[prepare] {split} goals={count}", flush=True)


def main():
    for csr in (CSR02, CSR10):
        if not (csr / "meta.yaml").exists():
            raise RuntimeError(f"missing CSR: {csr}")
    if (EXPERIMENT / "frozen_rules.json").exists():
        raise RuntimeError("already prepared; use a new directory for a different panel")
    prepare_goals()
    prepare_rules()


if __name__ == "__main__":
    main()
