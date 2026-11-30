#!/usr/bin/env python3
"""Convert a TripleGraph (entities.tsv/relations.tsv/edges.bin) into the
ImmutableCSR layout that gar_reason's graph_loader reads:

    meta.yaml                  GraphMetadata num_vertices / num_outgoing_edges
    graphs/0.bin               uint32: 3*n gid/degrees + (n+1) in_off +
                               (n+1) out_off + m in_edges + m out_edges
    edge_attr/relationship.bin int64 relation id per out-edge
    dict/entities.tsv          copied
    dict/relations.tsv         copied

The loader skips gid/degrees and the in-arrays, so only out_off/out_edges and
relationship.bin carry data. Inverses are materialized by the loader.

    python3 tools/prepare_immutable_csr.py --in <triple_graph> --out <csr_dir>
"""
import argparse
import os
import shutil
import struct


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.src, "entities.tsv")) as f:
        n = sum(1 for _ in f)
    edges = []
    with open(os.path.join(args.src, "edges.bin"), "rb") as f:
        data = f.read()
    assert len(data) % 12 == 0
    for o in range(0, len(data), 12):
        s, r, d = struct.unpack_from("<3I", data, o)
        edges.append((s, r, d))
    edges.sort(key=lambda e: (e[0], e[2]))
    m = len(edges)

    out_off = [0] * (n + 1)
    for s, r, d in edges:
        out_off[s + 1] += 1
    for v in range(n):
        out_off[v + 1] += out_off[v]
    out_edges = [d for s, r, d in edges]
    rels = [r for s, r, d in edges]

    os.makedirs(os.path.join(args.out, "graphs"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "edge_attr"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "dict"), exist_ok=True)
    with open(os.path.join(args.out, "graphs/0.bin"), "wb") as f:
        f.write(struct.pack("<%dI" % (3 * n), *([0] * (3 * n))))
        f.write(struct.pack("<%dI" % (n + 1), *([0] * (n + 1))))  # in_off (skipped)
        f.write(struct.pack("<%dI" % (n + 1), *out_off))
        f.write(struct.pack("<%dI" % m, *([0] * m)))  # in_edges (skipped)
        f.write(struct.pack("<%dI" % m, *out_edges))
    with open(os.path.join(args.out, "edge_attr/relationship.bin"), "wb") as f:
        f.write(struct.pack("<%dq" % m, *rels))
    shutil.copy(os.path.join(args.src, "entities.tsv"),
                os.path.join(args.out, "dict/entities.tsv"))
    shutil.copy(os.path.join(args.src, "relations.tsv"),
                os.path.join(args.out, "dict/relations.tsv"))
    with open(os.path.join(args.out, "meta.yaml"), "w") as f:
        f.write("GraphMetadata:\n")
        f.write(f"  num_vertices: {n}\n")
        f.write(f"  num_outgoing_edges: {m}\n")
        f.write(f"  num_edges: {m}\n")
    print(f"done: |V|={n} |E|={m} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())