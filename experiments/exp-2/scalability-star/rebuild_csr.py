#!/usr/bin/env python3
"""Rebuild a versioned CSR and verify every retained proof premise."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

import prepare

ROOT = prepare.ROOT


def edge_count(csr):
    for line in (csr / "meta.yaml").read_text().splitlines():
        if line.strip().startswith("num_outgoing_edges:"):
            return int(line.split()[1])
    raise RuntimeError(f"num_outgoing_edges missing in {csr}")


def verify(csr, scale):
    premises = set()
    with (prepare.GRAPH.DATASET / "proofs/proof_steps.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            for item in row["premises"].split(";"):
                relation, src, dst = (int(value) for value in item.split(":"))
                premises.add((src, relation, dst))
    by_relation = {}
    for src, relation, dst in premises:
        by_relation.setdefault(relation, set()).add((src, dst))
    input_premises = set()
    for relation, pairs in by_relation.items():
        path = prepare.GRAPH.DATASET / f"graph/shards/rel_{relation:03d}.bin"
        edges = np.memmap(path, dtype=np.uint32, mode="r").reshape(-1, 3)
        for src, dst in pairs:
            if np.any((edges[:, 0] == src) & (edges[:, 2] == dst)):
                input_premises.add((src, relation, dst))
    goals = prepare.read_goals(prepare.EXPERIMENT / "goals/test.tsv")
    n = 100_000_000
    m = edge_count(csr)
    storage = np.memmap(csr / "graphs/0.bin", dtype=np.uint32, mode="r")
    global_ids = storage[:n]
    offsets = storage[4 * n + 1:5 * n + 2]
    destinations = storage[5 * n + m + 2:5 * n + 2 * m + 2]
    relations = np.memmap(csr / "edge_attr/relationship.bin", dtype=np.int64, mode="r")

    def contains(src, relation, dst):
        local = int(np.searchsorted(global_ids, src))
        if local >= n or global_ids[local] != src:
            return False
        begin, end = int(offsets[local]), int(offsets[local + 1])
        return bool(np.any((destinations[begin:end] == dst) &
                           (relations[begin:end] == relation)))

    missing = [edge for edge in sorted(input_premises) if not contains(*edge)]
    names = {}
    with (csr / "dict/relations.tsv").open() as stream:
        for line in stream:
            identifier, name = line.rstrip("\n").split("\t")
            names[name] = int(identifier)
    present_goals = []
    for row in goals:
        src = int(row["src"])
        dst = int(row["dst"])
        if contains(src, names[row["relation"]], dst):
            present_goals.append(row["goal_id"])
    report = {"scale": scale, "csr": str(csr), "proof_premises": len(premises),
              "input_premises": len(input_premises), "missing_premises": len(missing),
              "missing_examples": missing[:10], "test_goals": len(goals),
              "goal_heads_present": present_goals}
    (csr / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    if missing or present_goals:
        raise RuntimeError(f"CSR verification failed: {report}")
    print(f"[csr] verified {len(input_premises)} input premises and "
          f"{len(goals)} absent goals", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=0.2)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--csr-dir", type=Path)
    args = parser.parse_args()
    if args.scale not in prepare.GRAPH.SCALES:
        parser.error("invalid scale")
    root = prepare.GRAPH.scale_root(args.scale)
    csr = (args.csr_dir.resolve() if args.csr_dir is not None else
           prepare.csr_path(args.scale))
    if args.verify_only:
        verify(csr, args.scale)
        return
    if args.scale == 1.0:
        print(f"[csr] {csr} reused", flush=True)
        verify(csr, args.scale)
        return
    marker = root / "prepare_v2.json"
    if marker.exists() and csr.exists():
        print(f"[csr] {csr} reused", flush=True)
    else:
        temporary = csr.with_name("immutable_csr_v2.tmp")
        temporary.parent.mkdir(parents=True, exist_ok=True)
        if csr.exists():
            raise RuntimeError(f"unregistered CSR path exists: {csr}")
        if not temporary.exists():
            with (root / "rebuild_v2.log").open("w") as log:
                result = subprocess.run([ROOT / "build/bin/kg_loader", "convert",
                                         "--graph", root / "graph", "--out", temporary],
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"CSR conversion failed; see {root / 'rebuild_v2.log'}")
        expected_edges = (1_000_000_000 if args.scale == 1.0 else
                          json.loads((root / "sample.json").read_text())["input_edges"])
        n = 100_000_000
        m = edge_count(temporary)
        complete = (m == expected_edges and
                    (temporary / "graphs/0.bin").stat().st_size ==
                    (7 * n + 2 * m + 2) * 4 and
                    (temporary / "edge_attr/relationship.bin").stat().st_size == m * 8)
        if not complete:
            raise RuntimeError(f"incomplete CSR conversion: {temporary}")
        prepare.GRAPH.hardlink_tree(prepare.GRAPH.csr_path(1.0) / "vertex_attr",
                                    temporary / "vertex_attr")
        temporary.replace(csr)
        marker.write_text(json.dumps({"scale": args.scale,
                                      "source": str(root / "graph"),
                                      "outgoing_edges": edge_count(csr)}, indent=2) + "\n")
    verify(csr, args.scale)


if __name__ == "__main__":
    main()
