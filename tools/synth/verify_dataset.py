#!/usr/bin/env python3
"""Independently verify a small generated dataset and its proof certificates."""

import argparse
import csv
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def edge(text):
    relation, src, dst = (int(value) for value in text.split(":"))
    return src, relation, dst


def jaccard(lhs, rhs):
    lhs_set = set(lhs.encode("ascii"))
    rhs_set = set(rhs.encode("ascii"))
    union = lhs_set | rhs_set
    return len(lhs_set & rhs_set) / len(union) if union else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vertices", type=int, required=True)
    parser.add_argument("--edges", type=int, required=True)
    parser.add_argument("--max-edges", type=int, default=20_000_000)
    args = parser.parse_args()
    if args.edges > args.max_edges:
        raise SystemExit("independent proof audit is limited to small datasets")

    relations = {}
    with (args.root / "graph/relations.tsv").open(encoding="utf-8") as handle:
        for line in handle:
            relation_id, name = line.rstrip("\n").split("\t")
            relations[int(relation_id)] = name

    edges = set()
    relation_counts = Counter()
    with (args.root / "graph/edges.bin").open("rb") as handle:
        while record := handle.read(12):
            if len(record) != 12:
                raise AssertionError("partial edge record")
            item = struct.unpack("=III", record)
            src, relation, dst = item
            assert src < args.vertices and dst < args.vertices
            assert relation in relations
            assert item not in edges, f"duplicate edge: {item}"
            edges.add(item)
            relation_counts[relation] += 1
    assert len(edges) == args.edges
    assert len(relation_counts) == 100
    covered = {src for src, _, _ in edges} | {dst for _, _, dst in edges}
    assert len(covered) == args.vertices, "CSR conversion requires zero isolated vertices"

    goals = []
    for split in ("train", "validation", "test"):
        rows = read_tsv(args.root / f"goals/{split}.tsv")
        assert all(row["split"] == split for row in rows)
        goals.extend(rows)
    negatives = read_tsv(args.root / "goals/negative.tsv")
    assert [len(goals), len(negatives)] == [256, 64]
    goal_ids = [row["goal_id"] for row in goals + negatives]
    assert len(goal_ids) == len(set(goal_ids)), "goal IDs are not unique"
    positive_ids = {row["goal_id"] for row in goals}

    proofs = defaultdict(list)
    for row in read_tsv(args.root / "proofs/proof_steps.tsv"):
        assert row["goal_id"] in positive_ids
        proofs[row["goal_id"]].append(row)
    assert set(proofs) == positive_ids

    required_attributes = set()
    for rows in proofs.values():
        for row in rows:
            if row["rule_id"].startswith("sim_jaccard"):
                family = int(row["rule_id"].rsplit("_", 1)[1])
                required_attributes.add(f"dense_{family}")
    attributes = {}
    for name in required_attributes:
        values = {}
        with (args.root / f"attrs/{name}.tsv").open(encoding="utf-8") as handle:
            for line in handle:
                vid, value = line.rstrip("\n").split("\t")
                assert len(value.encode("ascii")) <= 64
                values[int(vid)] = value
        attributes[name] = values

    thresholds = {}
    for family in range(4):
        rule_path = args.root / f"rules/all/sim_jaccard_{family}/rule.yaml"
        match = re.search(r"threshold: ([0-9.]+)", rule_path.read_text())
        assert match
        thresholds[f"sim_jaccard_{family}"] = float(match.group(1))

    goal_by_id = {row["goal_id"]: row for row in goals}
    derived = set(edges)
    for goal_id, rows in proofs.items():
        rows.sort(key=lambda row: int(row["step"]))
        local_derived = set()
        for row in rows:
            premises = [edge(value) for value in row["premises"].split(";")]
            for premise in premises:
                assert premise in derived or premise in local_derived, (
                    goal_id,
                    row["step"],
                    "missing premise",
                    premise,
                )
            if row["rule_id"].startswith(("sim_jaccard", "mixed_")):
                family = int(row["rule_id"].rsplit("_", 1)[1])
                name = f"dense_{family}"
                if row["rule_id"].startswith("sim_jaccard"):
                    lhs, rhs = premises[0][2], premises[1][0]
                    threshold_key = row["rule_id"]
                else:
                    lhs, rhs = premises[0][0], premises[1][2]
                    threshold_key = f"sim_jaccard_{family}"
                score = jaccard(attributes[name][lhs], attributes[name][rhs])
                assert score >= thresholds[threshold_key], (
                    goal_id,
                    score,
                    thresholds[threshold_key],
                )
            local_derived.add(edge(row["head"]))
        row = goal_by_id[goal_id]
        relation_id = next(key for key, value in relations.items() if value == row["relation"])
        expected = (int(row["src"]), relation_id, int(row["dst"]))
        expected_spec = f"{row['relation']}(entity:{row['src']},entity:{row['dst']})"
        assert row["spec"] == expected_spec, f"invalid goal spec: {goal_id}"
        assert expected not in edges, f"goal already in input: {goal_id}"
        assert expected in local_derived, f"proof does not derive goal: {goal_id}"

    report = {
        "status": "PASS",
        "vertices": args.vertices,
        "edges": len(edges),
        "relations": len(relation_counts),
        "positive_goals": len(goals),
        "negative_goals": len(negatives),
        "proof_steps": sum(len(rows) for rows in proofs.values()),
        "unique_goal_ids": len(set(goal_ids)),
        "string_attributes_checked": sorted(required_attributes),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
