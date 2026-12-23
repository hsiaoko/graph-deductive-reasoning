#!/usr/bin/env python3
"""Freeze rules and goals, then build nested edge-scalability graphs."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
DATASET = Path("/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc")
SCALES = (0.2, 0.4, 0.6, 0.8, 1.0)
CHUNK_EDGES = 2_000_000
VERTEX_COUNT = 100_000_000
RULES = EXPERIMENT / "rules60"


def scale_name(scale):
    return f"scale{round(scale * 10):02d}"


def scale_root(scale):
    return DATASET if scale == 1.0 else DATASET / "scalability" / scale_name(scale)


def csr_path(scale):
    return scale_root(scale) / "immutable_csr"


def read_goals(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_goals(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def prepare_metadata():
    source = DATASET / "rules/all"
    core = [f"fw_{kind}_{family}" for family in range(8)
            for kind in ("base", "recursive")]
    core += [f"sim_jaccard_{family}" for family in range(4)]
    core += [f"mixed_{family}" for family in range(4)]
    variants = [f"sim_{kind}_{family}" for family in range(4)
                for kind in ("lower", "upper", "inverse", "pp", "alt")]
    selected = core + variants
    RULES.mkdir(parents=True, exist_ok=True)
    rule_files = ("rule.yaml", "csr_indices.bin", "csr_edge_labels.bin",
                  "csr_offsets.bin")
    for rule_id in selected:
        destination = RULES / rule_id
        destination.mkdir(exist_ok=True)
        for name in rule_files:
            shutil.copyfile(source / rule_id / name, destination / name)

    thresholds = (0.35, 0.50, 0.65, 0.80)
    for family in range(8):
        for kind in ("base", "recursive"):
            source_id = f"fw_{kind}_{family}"
            rule_id = f"fw_{kind}_sim_{family}"
            document = yaml.safe_load((source / source_id / "rule.yaml").read_text())
            rule = document["rule"]
            rule["id"] = rule_id
            rule["name"] = rule_id
            rule["predicates"] = [{
                "kind": "similarity", "method": "jaccard",
                "lhs": {"var": 0, "attr": f"dense_{family % 4}"},
                "op": ">=", "rhs": {"var": 2, "attr": f"dense_{family % 4}"},
                "threshold": thresholds[family % 4],
            }]
            destination = RULES / rule_id
            destination.mkdir(exist_ok=True)
            (destination / "rule.yaml").write_text(
                yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
            for name in rule_files[1:]:
                shutil.copyfile(source / source_id / name, destination / name)
            selected.append(rule_id)

    actual = sorted(path.name for path in RULES.iterdir() if path.is_dir())
    if actual != sorted(selected) or len(actual) != 60:
        raise RuntimeError(f"rules60 is inconsistent: {len(actual)} rules")
    digest = hashlib.sha256()
    similarity_count = 0
    for rule_id in actual:
        digest.update(rule_id.encode())
        for path in sorted((RULES / rule_id).iterdir()):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        data = (RULES / rule_id / "rule.yaml").read_bytes()
        predicates = yaml.safe_load(data)["rule"].get("predicates", [])
        similarity_count += any(p.get("kind") == "similarity" for p in predicates)
    if similarity_count != 44:
        raise RuntimeError(f"expected 44 similarity rules, got {similarity_count}")
    manifest = {
        "rules": len(actual), "similarity_rules": similarity_count,
        "sha256": digest.hexdigest(), "rule_ids": actual,
    }
    (EXPERIMENT / "rules60.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    rows = {}
    for split in ("train", "validation", "test"):
        for row in read_goals(DATASET / "goals" / f"{split}.tsv"):
            rows[row["goal_id"]] = row

    def take(ids):
        result = [rows[goal_id] for goal_id in ids]
        if len(result) != len(ids):
            raise RuntimeError("goal selection failed")
        return result

    train = take([f"fw_{family}_1_0" for family in range(8)]
                 + [f"sim_{family}_4" for family in range(4)]
                 + [f"mixed_{family}_0" for family in range(4)])
    validation = take([
        f"fw_{family}_1_2" if family % 2 == 0 else f"fw_{family}_2_6"
        for family in range(8)
    ] + [f"sim_{family}_{index}" for family in range(4)
         for index in (2, 6, 10)] + [f"mixed_{family}_2" for family in range(4)])
    test = take([
        f"fw_{family}_1_3" if family % 2 == 0 else f"fw_{family}_2_7"
        for family in range(8)
    ] + [f"sim_{family}_{index}" for family in range(4)
         for index in (3, 7, 11)] + [f"mixed_{family}_3" for family in range(4)])
    for name, panel in (("train", train), ("validation", validation), ("test", test)):
        write_goals(EXPERIMENT / "goals" / f"{name}.tsv", panel)
    write_goals(EXPERIMENT / "goals/teacher.tsv", train + validation)
    write_goals(EXPERIMENT / "goals/smoke.tsv",
                take(["fw_0_1_0", "sim_0_4", "mixed_0_0"]))
    write_goals(EXPERIMENT / "goals/dep_only.tsv",
                take(["fw_0_1_3", "fw_1_2_7", "sim_0_11", "mixed_0_3"]))
    print("[prepare] 60 rules (44 similarity), 16 train, 24 validation, 24 test",
          flush=True)


def proof_keys():
    base = np.uint64(VERTEX_COUNT)
    keys = []
    with (DATASET / "proofs/proof_steps.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            for item in row["premises"].split(";"):
                relation, src, dst = (int(value) for value in item.split(":"))
                keys.append((relation * VERTEX_COUNT + src) * VERTEX_COUNT + dst)
    result = np.unique(np.asarray(keys, dtype=np.uint64))
    if result.size == 0:
        raise RuntimeError("no proof premises found")
    return result


def edge_hash(block, seed=42):
    src = block[:, 0].astype(np.uint64)
    relation = block[:, 1].astype(np.uint64)
    dst = block[:, 2].astype(np.uint64)
    value = src ^ (dst << np.uint64(32))
    value ^= relation * np.uint64(0xD6E8FEB86659FD93)
    value ^= np.uint64(seed)
    value += np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


def hardlink(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not os.path.samefile(source, destination):
            raise RuntimeError(f"different file already exists: {destination}")
        return
    os.link(source, destination)


def hardlink_tree(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for root, _, files in os.walk(source):
        root_path = Path(root)
        relative = root_path.relative_to(source)
        for name in files:
            hardlink(root_path / name, destination / relative / name)


def sample_scale(scale, edges, keys):
    root = scale_root(scale)
    graph = root / "graph"
    output = graph / "edges.bin"
    manifest_path = root / "sample.json"
    if manifest_path.exists() and output.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest["scale"] == scale and
                output.stat().st_size == manifest["input_edges"] * 12):
            print(f"[sample] {scale_name(scale)} reused: {manifest['input_edges']} edges",
                  flush=True)
            return
    graph.mkdir(parents=True, exist_ok=True)
    temporary = graph / "edges.bin.tmp"
    threshold = np.uint64(int(scale * float(1 << 64)))
    count = 0
    started = time.monotonic()
    with temporary.open("wb") as handle:
        for begin in range(0, len(edges), CHUNK_EDGES):
            block = np.asarray(edges[begin:begin + CHUNK_EDGES])
            src = block[:, 0].astype(np.uint64)
            relation = block[:, 1].astype(np.uint64)
            dst = block[:, 2].astype(np.uint64)
            base = np.uint64(VERTEX_COUNT)
            edge_keys = (relation * base + src) * base + dst
            positions = np.searchsorted(keys, edge_keys)
            positions = np.minimum(positions, len(keys) - 1)
            required = keys[positions] == edge_keys
            selected = block[required | (edge_hash(block) < threshold)]
            selected.tofile(handle)
            count += len(selected)
            if begin and begin % (CHUNK_EDGES * 25) == 0:
                print(f"[sample] {scale_name(scale)} read={begin} kept={count}",
                      flush=True)
    os.replace(temporary, output)
    hardlink(DATASET / "graph/entities.tsv", graph / "entities.tsv")
    hardlink(DATASET / "graph/relations.tsv", graph / "relations.tsv")
    (graph / "meta.yaml").write_text(
        f"num_entities: {VERTEX_COUNT}\nnum_relations: 100\nnum_edges: {count}\n")
    manifest = {
        "scale": scale, "input_edges": count, "vertices": VERTEX_COUNT,
        "proof_premises": len(keys), "source": str(DATASET / "graph/edges.bin"),
        "sampling": "proof premises OR splitmix64(edge, seed=42) < scale",
        "seconds": time.monotonic() - started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"[sample] {scale_name(scale)} wrote {count} edges in "
          f"{manifest['seconds']:.1f}s", flush=True)


def sample(scales):
    keys = proof_keys()
    edges = np.memmap(DATASET / "graph/edges.bin", dtype=np.uint32, mode="r")
    edges = edges.reshape(-1, 3)
    if len(edges) != 1_000_000_000:
        raise RuntimeError(f"expected 1B source edges, found {len(edges)}")
    for scale in scales:
        if scale != 1.0:
            sample_scale(scale, edges, keys)


def csr_edge_count(path):
    for line in path.read_text().splitlines():
        if line.strip().startswith("num_edges:"):
            return int(line.split(":", 1)[1])
    raise RuntimeError(f"num_edges missing in {path}")


def convert_scale(scale):
    if scale == 1.0:
        if not (csr_path(scale) / "vertex_attr/meta.yaml").exists():
            raise RuntimeError("full CSR attributes are missing")
        print("[convert] scale10 reused original CSR", flush=True)
        return
    root = scale_root(scale)
    sample_path = root / "sample.json"
    if not sample_path.exists():
        raise RuntimeError(f"sample first: {scale_name(scale)}")
    expected = 2 * json.loads(sample_path.read_text())["input_edges"]
    csr = csr_path(scale)
    marker = root / "prepare.json"
    if marker.exists() and csr_edge_count(csr / "meta.yaml") == expected:
        print(f"[convert] {scale_name(scale)} reused", flush=True)
        return
    if not (csr / "meta.yaml").exists() or csr_edge_count(csr / "meta.yaml") != expected:
        csr.mkdir(parents=True, exist_ok=True)
        log = root / "convert.log"
        with log.open("w") as handle:
            result = subprocess.run([
                str(ROOT / "build/bin/kg_loader"), "convert",
                "--graph", str(root / "graph"), "--out", str(csr),
            ], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"conversion failed; see {log}")
    if csr_edge_count(csr / "meta.yaml") != expected:
        raise RuntimeError(f"CSR edge count mismatch at {scale_name(scale)}")
    for name in ("dict", "label", "vertex_attr"):
        destination = csr / name
        if destination.exists():
            shutil.rmtree(destination)
        hardlink_tree(csr_path(1.0) / name, destination)
    marker.write_text(json.dumps({
        "scale": scale, "csr_input_edges": expected // 2,
        "shared": ["dict", "label", "vertex_attr"],
    }, indent=2) + "\n")
    print(f"[convert] {scale_name(scale)} ready", flush=True)


def parse_scales(value):
    if not value:
        return SCALES
    result = tuple(float(item) for item in value.split(","))
    if any(scale not in SCALES for scale in result):
        raise ValueError(f"scales must be selected from {SCALES}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("rules", "sample", "convert", "all"),
                        default="all")
    parser.add_argument("--scales")
    args = parser.parse_args()
    scales = parse_scales(args.scales)
    prepare_metadata()
    if args.phase in ("sample", "all"):
        sample(scales)
    if args.phase in ("convert", "all"):
        for scale in scales:
            convert_scale(scale)


if __name__ == "__main__":
    main()
