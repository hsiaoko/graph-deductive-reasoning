#!/usr/bin/env python3
"""Add family-local dense c decoys to the frozen policy pilot graph."""

import argparse
import json
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vertices-per-family", type=int, default=32)
    parser.add_argument("--loader", type=Path, default=ROOT / "build/bin/kg_loader")
    args = parser.parse_args()
    if args.vertices_per_family < 8:
        parser.error("--vertices-per-family must be at least 8")
    source = args.source.resolve()
    output = args.out.resolve()
    manifest_path = output / "dense_decoy_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["source"] != str(source) or \
                manifest["vertices_per_family"] != args.vertices_per_family:
            raise RuntimeError("dense decoy output belongs to another configuration")
        if (output / "immutable_csr/meta.yaml").exists():
            print(f"reusing {output}")
            return
    graph = output / "graph"
    graph.mkdir(parents=True, exist_ok=True)
    for name in ("entities.tsv", "relations.tsv"):
        destination = graph / name
        if not destination.exists():
            destination.symlink_to(source / "graph" / name)
    for name in ("rules", "goals", "attrs"):
        destination = output / name
        if not destination.exists():
            destination.symlink_to(source / name, target_is_directory=True)

    decoys = []
    size = args.vertices_per_family
    for family in range(8):
        base = family * 4096 + 512
        relation = 66 + family * 3
        for i in range(size):
            for j in range(size):
                if i != j and (i + 2 * j) % 4 != 0:
                    decoys.append((base + i, relation, base + j))
    decoy_set = set(decoys)
    retained = 0
    with (source / "graph/edges.bin").open("rb") as stream, \
            (graph / "edges.bin").open("wb") as out:
        while block := stream.read(12):
            edge = struct.unpack("<III", block)
            out.write(block)
            decoy_set.discard(edge)
            retained += 1
        for edge in decoys:
            if edge in decoy_set:
                out.write(struct.pack("<III", *edge))
    edge_count = retained + len(decoy_set)
    (graph / "meta.yaml").write_text(
        f"num_entities: 49152\nnum_relations: 100\nnum_edges: {edge_count}\n")
    manifest_path.write_text(json.dumps({
        "source": str(source), "vertices_per_family": size,
        "decoys_written": len(decoy_set), "edges": edge_count,
        "region_stride": 4096, "region_offset": 512,
        "selection": "(i + 2*j) mod 4 != 0; goal endpoints disjoint",
    }, indent=2, sort_keys=True) + "\n")
    subprocess.run([args.loader, "convert", "--graph", graph,
                    "--out", output / "immutable_csr"], cwd=ROOT, check=True)
    subprocess.run([args.loader, "add-vertex-attrs", "--csr",
                    output / "immutable_csr", "--attrs", source / "attrs"],
                   cwd=ROOT, check=True)
    print(f"dense decoys={len(decoy_set)} edges={edge_count}")


if __name__ == "__main__":
    main()
