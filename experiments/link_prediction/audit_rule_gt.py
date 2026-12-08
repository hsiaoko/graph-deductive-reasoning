#!/usr/bin/env python3
"""Audit a prepared rule-GT package without running a neural model."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baselines.path_reasoning.graph import KnowledgeGraph
from experiments.link_prediction.prepare_rule_gt import sha256


def triples_set(tensor):
    return {tuple(row) for row in tensor.tolist()}


def query_groups(triples):
    return {(h, r) for h, r, _ in triples} | {(t, r) for _, r, t in triples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--skip-hash", action="store_true")
    args = parser.parse_args()
    root = args.package.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    graph = KnowledgeGraph.from_directory(str(root / "data"))
    observed = triples_set(graph.observed)
    teacher = triples_set(graph.filter_triples)
    train = triples_set(graph.train)
    valid = triples_set(graph.valid)
    test = triples_set(graph.test)
    train_signed = graph.signed_train.tolist()
    train_negative = {(h, r, t) for h, r, t, label in train_signed if label == 0}
    assert len(train) == manifest["train_positive"]
    assert len(train_negative) == manifest["train_negative"]
    assert len(valid) == manifest["valid_positive"]
    assert len(test) == 50
    assert graph.num_nodes == manifest["nodes"]
    assert graph.num_base_relations == manifest["relations"]
    assert len(observed) == manifest["observed_triples"]
    assert len(teacher) == manifest["derived_triples"]
    assert not observed & teacher
    assert not observed & test
    assert train <= teacher and valid <= teacher
    assert not query_groups(train) & query_groups(test)
    assert not query_groups(valid) & query_groups(test)
    assert not query_groups(train) & query_groups(valid)
    known = observed | teacher | test
    assert not train_negative & known
    valid_negative = set()
    with (root / "data/valid_negatives.txt").open() as stream:
        for line in stream:
            h, r, t, label = line.rstrip("\n").split("\t")
            assert label == "0"
            valid_negative.add((graph.entity_id(h), graph.relation_id(r), graph.entity_id(t)))
    assert len(valid_negative) == manifest["valid_negative"]
    assert not valid_negative & known

    groups = {}
    with (root / "data/test_candidates.txt").open() as stream:
        for line in stream:
            group, center, h, r, t, label = line.rstrip("\n").split("\t")
            triple = (graph.entity_id(h), graph.relation_id(r), graph.entity_id(t))
            groups.setdefault(int(group), []).append((triple, int(label)))
    assert len(groups) == 100
    for group, rows in groups.items():
        assert len(rows) == 10 and sum(label for _, label in rows) == 1
        positive = next(triple for triple, label in rows if label == 1)
        assert positive in test
        negatives = {triple for triple, label in rows if label == 0}
        assert len(negatives) == 9 and not negatives & known
        candidate_triples = [triple for triple, _ in rows]
        heads = {h for h, _, _ in candidate_triples}
        tails = {t for _, _, t in candidate_triples}
        assert len(heads) == 1 or len(tails) == 1
    for name in ("observed.txt", "train.txt", "valid.txt", "filter.txt"):
        assert (root / "grouped" / name).is_symlink()
    assert (root / "grouped/test.txt").resolve() == (root / "data/test_candidates.txt").resolve()
    if not args.skip_hash:
        for name, expected in manifest["files_sha256"].items():
            assert sha256(root / "data" / name) == expected, name
    result = {
        "status": "PASS", "package": str(root),
        "observed_triples": len(observed), "teacher_filter_triples": len(teacher),
        "train_positive": len(train), "train_negative": len(train_negative),
        "valid_positive": len(valid), "valid_negative": len(valid_negative),
        "test_goals": len(test), "full_ranking_queries": 100,
        "grouped_queries": len(groups), "hash_verified": not args.skip_hash,
        "observed_test_overlap": 0, "train_valid_test_query_overlap": 0,
        "negative_known_positive_overlap": 0,
    }
    (root / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
