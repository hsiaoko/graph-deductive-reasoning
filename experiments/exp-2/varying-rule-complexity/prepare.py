#!/usr/bin/env python3
"""Freeze one-rule recursive panels with increasing predicate cost."""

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
CSRS = {
    0.2: DATASET / "scalability/scale02/immutable_csr_v2",
    1.0: DATASET / "immutable_csr",
}
SOURCE_RULE = DATASET / "rules/all/sim_jaccard_0"
LEVELS = tuple(range(11))
EXTRA_PREDICATES = (
    {"lhs_var": 1, "rhs_var": 2, "attr": "dense_1"},
    {"lhs_var": 1, "rhs_var": 2, "attr": "dense_2"},
    {"lhs_var": 1, "rhs_var": 2, "attr": "dense_3"},
    {"lhs_var": 1, "rhs_var": 2, "attr": "random_0"},
    {"lhs_var": 1, "rhs_var": 2, "attr": "random_1"},
    {"lhs_var": 0, "rhs_var": 1, "attr": "dense_0"},
    {"lhs_var": 0, "rhs_var": 1, "attr": "dense_1"},
    {"lhs_var": 0, "rhs_var": 1, "attr": "dense_2"},
    {"lhs_var": 0, "rhs_var": 1, "attr": "dense_3"},
    {"lhs_var": 0, "rhs_var": 1, "attr": "random_0"},
)
EXTRA_THRESHOLD = 0.05
RULE_FILES = ("csr_indices.bin", "csr_edge_labels.bin", "csr_offsets.bin")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_goals(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_goals(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"empty goal panel: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare_goals():
    goals = {row["goal_id"]: row for row in read_goals(DATASET / "goals/test.tsv")}
    rows = [goals["sim_0_7"], goals["sim_0_11"]]
    if [int(row["round"]) for row in rows] != [2, 4]:
        raise RuntimeError("pilot goals must have recursive proof depths 2 and 4")
    write_goals(EXPERIMENT / "goals/pilot.tsv", rows)


def prepare_rule(level):
    if level not in LEVELS:
        raise RuntimeError(f"unsupported complexity level: {level}")
    destination = EXPERIMENT / "rules" / f"C{level}" / f"C{level}_sim_recursive_0"
    destination.mkdir(parents=True, exist_ok=True)
    for name in RULE_FILES:
        target = destination / name
        if target.exists():
            if target.read_bytes() != (SOURCE_RULE / name).read_bytes():
                raise RuntimeError(f"conflicting rule asset: {target}")
        else:
            shutil.copyfile(SOURCE_RULE / name, target)
    document = yaml.safe_load((SOURCE_RULE / "rule.yaml").read_text())
    rule_id = f"C{level}_sim_recursive_0"
    document["rule"]["id"] = rule_id
    document["rule"]["name"] = rule_id
    predicates = list(document["rule"].get("predicates", []))
    for spec in EXTRA_PREDICATES[:level]:
        predicates.append({
            "kind": "similarity", "method": "jaccard",
            "lhs": {"var": spec["lhs_var"], "attr": spec["attr"]},
            "op": ">=",
            "rhs": {"var": spec["rhs_var"], "attr": spec["attr"]},
            "threshold": EXTRA_THRESHOLD,
        })
    document["rule"]["predicates"] = predicates
    content = yaml.safe_dump(document, sort_keys=False)
    path = destination / "rule.yaml"
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(f"conflicting rule definition: {path}")
    else:
        path.write_text(content)
    return {
        "level": level, "rule_id": rule_id, "pattern_edges": 2,
        "similarity_predicates": len(predicates),
        "extra_predicates": list(EXTRA_PREDICATES[:level]),
        "extra_threshold": EXTRA_THRESHOLD,
        "sha256": sha256(path),
    }


def proof_bindings():
    selected = {"sim_0_7", "sim_0_11"}
    rows = []
    for row in read_goals(DATASET / "proofs/proof_steps.tsv"):
        if row["goal_id"] not in selected:
            continue
        p, q = row["premises"].split(";")
        _, x, previous = (int(value) for value in p.split(":"))
        _, z, w = (int(value) for value in q.split(":"))
        rows.append({"goal_id": row["goal_id"], "step": int(row["step"]),
                     "bindings": (x, previous, z, w)})
    if len(rows) != 6:
        raise RuntimeError(f"expected six proof steps, found {len(rows)}")
    return rows


def read_string_attribute(attribute, vertex, cache):
    key = (attribute, vertex)
    if key in cache:
        return cache[key]
    base = CSRS[1.0] / "vertex_attr" / attribute
    with Path(str(base) + ".valid.bin").open("rb") as stream:
        stream.seek(vertex)
        valid = stream.read(1) != b"\0"
    if not valid:
        cache[key] = None
        return None
    with Path(str(base) + ".offsets.bin").open("rb") as stream:
        stream.seek(vertex * 4)
        row = struct.unpack("<I", stream.read(4))[0]
    with Path(str(base) + ".elem_offsets.bin").open("rb") as stream:
        stream.seek(row * 8)
        begin, end = struct.unpack("<QQ", stream.read(16))
    with Path(str(base) + ".bin").open("rb") as stream:
        stream.seek(begin)
        value = stream.read(end - begin)
    cache[key] = value
    return value


def jaccard(left, right):
    if left is None or right is None:
        return None
    left_set = set(left.lower())
    right_set = set(right.lower())
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def audit_proof_predicates():
    proofs = proof_bindings()
    cache = {}
    audits = []
    for spec in EXTRA_PREDICATES:
        scores = []
        for proof in proofs:
            bindings = proof["bindings"]
            left = read_string_attribute(spec["attr"], bindings[spec["lhs_var"]], cache)
            right = read_string_attribute(spec["attr"], bindings[spec["rhs_var"]], cache)
            score = jaccard(left, right)
            if score is None:
                raise RuntimeError(f"proof attribute is invalid for {spec}")
            scores.append(score)
        minimum = min(scores)
        if minimum < EXTRA_THRESHOLD:
            raise RuntimeError(f"additional predicate rejects a proof: {spec}, min={minimum}")
        audits.append({**spec, "threshold": EXTRA_THRESHOLD,
                       "minimum_proof_jaccard": minimum})
    return audits


def main():
    for scale, csr in CSRS.items():
        if not (csr / "meta.yaml").exists():
            raise RuntimeError(f"missing Scale {scale} CSR: {csr}")
    prepare_goals()
    proof_audit = audit_proof_predicates()
    manifest = {
        "dataset": str(DATASET),
        "csrs": {str(scale): str(csr) for scale, csr in CSRS.items()},
        "source_rule": str(SOURCE_RULE),
        "source_rule_sha256": sha256(SOURCE_RULE / "rule.yaml"),
        "semantics": "one recursive rule per cell; predicate cost varies",
        "levels": [prepare_rule(level) for level in LEVELS],
        "pilot_levels": list(LEVELS), "pilot_goals": ["sim_0_7", "sim_0_11"],
        "proof_predicate_audit": proof_audit,
    }
    (EXPERIMENT / "frozen.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("[prepare] eleven one-rule cells C0-C10; two recursive goals; proofs audited")


if __name__ == "__main__":
    main()
