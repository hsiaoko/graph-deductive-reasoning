#!/usr/bin/env python3
"""Prepare observed-graph rule-teacher data with fixed-goal ranking tests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import struct

import yaml

ROOT = Path(__file__).resolve().parents[2]
FIN_QUOTA = {1: 8, 2: 8, 3: 8, 4: 8, 5: 8, 6: 6, 7: 4}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unit_hash(seed, text):
    digest = hashlib.sha256(f"{seed}|{text}".encode()).digest()
    return int.from_bytes(digest[:8], "little") / (1 << 64)


def names(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            rows.append((int(row[0]), row[1]))
    return [name for _, name in sorted(rows)]


def edges(path):
    with path.open("rb") as stream:
        while block := stream.read(12):
            if len(block) != 12:
                raise RuntimeError(f"truncated edge file: {path}")
            yield struct.unpack("<3I", block)


def write_lines(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        for row in rows:
            stream.write("\t".join(map(str, row)) + "\n")


def triple_names(triple, entity_names, relation_names):
    h, r, t = triple
    return entity_names[h], relation_names[r], entity_names[t]


def load_goals(path, entity_id, relation_id):
    goals = []
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            triple = (entity_id[row["src"]], relation_id[row["relation"]],
                      entity_id[row["dst"]])
            goals.append({"goal_id": row["goal_id"], "round": int(row["round"]),
                          "triple": triple,
                          "similarity_teacher": row.get("similarity_teacher")})
    return goals


def fin_goals(by_round, entity_names, relation_names):
    rng = random.Random(20261124)
    goals = []
    for round_no, quota in FIN_QUOTA.items():
        pool = list(by_round.get(round_no, []))
        rng.shuffle(pool)
        if len(pool) < quota:
            raise RuntimeError(f"round {round_no} has {len(pool)} facts, need {quota}")
        for triple in pool[:quota]:
            goals.append({"goal_id": f"g{len(goals):03d}", "round": round_no,
                          "triple": triple, "similarity_teacher": None})
    return goals


def choose_groups(groups, blocked, count):
    ordered = sorted(groups.items(), key=lambda item: unit_hash(
        42, f"query|{item[0][0]}|{item[0][1]}"))
    selected = []
    used = set(blocked)
    for group, triples in ordered:
        h, r = group
        reverse_groups = {(t, r) for _, _, t in triples}
        if group in used or reverse_groups & used or len(selected) + len(triples) > count:
            continue
        selected.extend(triples)
        used.add(group)
        used.update(reverse_groups)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(f"could select only {len(selected)} of {count} grouped labels")
    return selected, used


def sample_negative(positive, num_nodes, forbidden, rng):
    h, r, t = positive
    for _ in range(10000):
        if rng.random() < 0.5:
            candidate = (h, r, rng.randrange(num_nodes))
        else:
            candidate = (rng.randrange(num_nodes), r, t)
        if candidate not in forbidden:
            return candidate
    raise RuntimeError(f"could not sample a negative for {positive}")


def negatives_for(positives, num_nodes, observed, derived, test, seed):
    rng = random.Random(seed)
    result = []
    used = set()
    for positive in positives:
        negative = sample_negative(positive, num_nodes, used, rng)
        for _ in range(10000):
            if negative not in observed and negative not in derived and negative not in test:
                break
            negative = sample_negative(positive, num_nodes, used, rng)
        else:
            raise RuntimeError(f"could not sample a known-fact-free negative for {positive}")
        used.add(negative)
        result.append(negative)
    return result


def candidate_rows(goals, num_nodes, observed, derived, test,
                   entity_names, relation_names):
    rng = random.Random(42)
    rows = []
    group_id = 0
    for goal in goals:
        h, r, t = goal["triple"]
        for direction in ("tail", "head"):
            positive = (h, r, t)
            candidates = [positive]
            used = {positive}
            while len(candidates) < 10:
                if direction == "tail":
                    candidate = (h, r, rng.randrange(num_nodes))
                else:
                    candidate = (rng.randrange(num_nodes), r, t)
                if candidate in used or candidate in observed or candidate in derived \
                        or candidate in test:
                    continue
                used.add(candidate)
                candidates.append(candidate)
            center = h if direction == "tail" else t
            for index, candidate in enumerate(candidates):
                ch, cr, ct = triple_names(candidate, entity_names, relation_names)
                rows.append((group_id, center, ch, cr, ct, int(index == 0)))
            group_id += 1
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("finreflectkg", "dbpedia"), required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--goals", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-positive", type=int, default=50000)
    parser.add_argument("--train-negative", type=int, default=50000)
    parser.add_argument("--valid-positive", type=int, default=5000)
    parser.add_argument("--valid-negative", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.dataset == "dbpedia" and not args.goals:
        parser.error("DBpedia requires --goals")
    if min(args.train_positive, args.train_negative, args.valid_positive,
           args.valid_negative) <= 0:
        parser.error("sample counts must be positive")
    if args.out.exists():
        if (args.out / "manifest.json").exists():
            print(f"skip completed {args.out}")
            return
        raise RuntimeError(f"incomplete output exists: {args.out}")
    temporary = args.out.with_name(args.out.name + ".tmp")
    if temporary.exists():
        raise RuntimeError(f"temporary output exists: {temporary}")
    data = temporary / "data"
    grouped = temporary / "grouped"
    data.mkdir(parents=True)
    grouped.mkdir(parents=True)

    entity_names = names(args.graph / "entities.tsv")
    relation_names = names(args.graph / "relations.tsv")
    entity_id = {name: index for index, name in enumerate(entity_names)}
    relation_id = {name: index for index, name in enumerate(relation_names)}
    observed = set()
    with (data / "observed.txt").open("w", encoding="utf-8") as stream:
        for triple in edges(args.graph / "edges.bin"):
            observed.add(triple)
            h, r, t = triple
            write = (entity_names[h], relation_names[r], entity_names[t])
            stream.write("\t".join(write) + "\n")

    derived = set()
    by_round = {}
    with args.closure.open(encoding="utf-8") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row or row[0] == "# src":
                continue
            triple = (entity_id[row[0]], relation_id[row[1]], entity_id[row[2]])
            derived.add(triple)
            by_round.setdefault(int(row[3]), []).append(triple)
    if args.dataset == "finreflectkg":
        goals = fin_goals(by_round, entity_names, relation_names)
    else:
        goals = load_goals(args.goals, entity_id, relation_id)
    if len(goals) != 50:
        raise RuntimeError(f"expected 50 goals, got {len(goals)}")
    test = {goal["triple"] for goal in goals}
    if test & observed:
        raise RuntimeError("test goals leak into observed graph")
    if args.dataset == "finreflectkg" and not test <= derived:
        raise RuntimeError("test goals are absent from the supplied teacher closure")

    blocked = {(h, r) for h, r, _ in test} | {(t, r) for _, r, t in test}
    groups = {}
    for triple in derived - test - observed:
        h, r, t = triple
        if (h, r) in blocked or (t, r) in blocked:
            continue
        groups.setdefault((h, r), []).append(triple)
    valid, used = choose_groups(groups, blocked, args.valid_positive)
    train, _ = choose_groups(groups, used, args.train_positive)
    valid_neg = negatives_for(valid, len(entity_names), observed, derived, test,
                              args.seed + 1)
    train_neg = negatives_for(train, len(entity_names), observed, derived, test,
                              args.seed + 2)

    write_lines(data / "filter.txt",
                (triple_names(t, entity_names, relation_names) for t in sorted(derived)))
    write_lines(data / "valid.txt",
                (triple_names(t, entity_names, relation_names) for t in valid))
    write_lines(data / "valid_negatives.txt",
                ((*triple_names(t, entity_names, relation_names), 0) for t in valid_neg))
    signed = [(*triple_names(t, entity_names, relation_names), 1) for t in train]
    signed += [(*triple_names(t, entity_names, relation_names), 0) for t in train_neg]
    random.Random(args.seed + 3).shuffle(signed)
    write_lines(data / "train.txt", signed)
    write_lines(data / "test.txt",
                (triple_names(goal["triple"], entity_names, relation_names) for goal in goals))
    write_lines(data / "test_candidates.txt", candidate_rows(
        goals, len(entity_names), observed, derived, test, entity_names, relation_names))
    with (data / "test_goals.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["goal_id", "round", "head", "relation", "tail",
                         "similarity_teacher"])
        for goal in goals:
            h, r, t = triple_names(goal["triple"], entity_names, relation_names)
            writer.writerow([goal["goal_id"], goal["round"], h, r, t,
                             goal["similarity_teacher"]])
    for name in ("observed.txt", "train.txt", "valid.txt", "filter.txt"):
        (grouped / name).symlink_to(Path("../data") / name)
    (grouped / "test.txt").symlink_to(Path("../data/test_candidates.txt"))

    closure_summary = yaml.safe_load((args.closure.parent / "summary.yaml").read_text())
    manifest = {
        "protocol": "observed_graph_rule_teacher_fixed_goal_v1",
        "dataset": args.dataset,
        "label_semantics": "teacher agreement, not independent real-world accuracy",
        "seed": args.seed,
        "graph": str(args.graph.resolve()),
        "graph_edges_sha256": sha256(args.graph / "edges.bin"),
        "closure": str(args.closure.resolve()),
        "closure_sha256": sha256(args.closure),
        "closure_complete": closure_summary.get("fixpoint") is True,
        "closure_status": ("complete_closure" if closure_summary.get("fixpoint") is True
                           else "capped_partial_teacher_train"),
        "nodes": len(entity_names), "relations": len(relation_names),
        "observed_triples": len(observed), "derived_triples": len(derived),
        "test_goals": len(goals), "test_queries": 100,
        "test_observed_overlap": len(test & observed),
        "train_positive": len(train), "train_negative": len(train_neg),
        "valid_positive": len(valid), "valid_negative": len(valid_neg),
        "valid_file": "valid.txt contains positive triples; valid_negatives.txt is a sidecar",
        "filter_file": "all supplied teacher positives; used only for filtered ranking",
        "candidate_protocol": "one positive and nine sampled candidates per head/tail query",
        "candidate_negative_semantics": "not observed or known-derived; not logical falsehood",
        "remove_one_hop_required": False,
        "files_sha256": {name: sha256(data / name) for name in (
            "observed.txt", "filter.txt", "train.txt", "valid.txt", "valid_negatives.txt",
            "test.txt", "test_candidates.txt", "test_goals.tsv")},
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.rename(args.out)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
