#!/usr/bin/env python3
"""Extract train-only rule proof efficiency and build proof-star assets."""

import csv
import json
import re
import shutil
import struct
from collections import Counter
from pathlib import Path

import yaml

FACT = re.compile(r"^([^()]+)\((.*)\)$")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_names(path):
    result = {}
    with path.open() as stream:
        for line in stream:
            identifier, separator, name = line.rstrip("\n").partition("\t")
            if separator:
                result[name] = int(identifier)
    return result


def goal_hit(summary_path):
    if not summary_path.exists():
        return False
    for line in summary_path.read_text().splitlines():
        if line.startswith("goal_derived:"):
            return line.split(":", 1)[1].strip() == "true"
    return False


def fact_key(text, entities, relations):
    match = FACT.fullmatch(text)
    if match is None:
        raise ValueError(f"cannot parse derived fact: {text}")
    relation, arguments = match.groups()
    for position, character in enumerate(arguments):
        if character != ",":
            continue
        src, dst = arguments[:position], arguments[position + 1:]
        if src in entities and dst in entities:
            return relations[relation], entities[src], entities[dst]
    raise ValueError(f"cannot resolve derived fact arguments: {text}")


def learn(rule_root, csr, trace_root, train_goal_ids, output_root,
          allow_mixed_graph_fingerprints=False):
    rule_root = Path(rule_root)
    csr = Path(csr)
    trace_root = Path(trace_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    enriched = output_root / "rules_learned_quality"
    enriched.mkdir(exist_ok=True)
    rule_ids = sorted(path.name for path in rule_root.iterdir()
                      if path.is_dir() and (path / "rule.yaml").exists())
    entities = read_names(csr / "dict/entities.tsv")
    relations = {}
    for rule_id in rule_ids:
        data = yaml.safe_load((rule_root / rule_id / "rule.yaml").read_text())["rule"]
        for relation, slot in data.get("labels", {}).items():
            slot = int(slot)
            if relation in relations and relations[relation] != slot:
                raise ValueError(f"inconsistent slot for relation {relation}")
            relations[relation] = slot

    stats = {rule_id: Counter() for rule_id in rule_ids}
    fingerprints = set()
    successful = []
    for goal_id in train_goal_ids:
        run = trace_root / goal_id / "deterministic"
        if not goal_hit(run / "summary.yaml") or \
                not (run / "policy_trace.json").exists() or \
                not (run / "chain.tsv").exists():
            continue
        trace = json.loads((run / "policy_trace.json").read_text())
        fingerprints.add(trace["graph_fingerprint"])
        successful.append(goal_id)
        proof = {(item["consequent"]["pred"], *item["consequent"]["args"])
                 for item in trace["derivations"]}
        proof_rules = set()
        with (run / "chain.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                rule_id = row["rule_id"]
                stats[rule_id]["derived_facts"] += 1
                if fact_key(row["derived_fact"], entities, relations) in proof:
                    stats[rule_id]["proof_facts"] += 1
                    proof_rules.add(rule_id)
        for rule_id in proof_rules:
            stats[rule_id]["proof_goals"] += 1
    if len(fingerprints) > 1 and not allow_mixed_graph_fingerprints:
        raise ValueError("teacher traces come from different graph fingerprints")
    if not successful:
        raise RuntimeError("no successful Deterministic train traces for star learning")

    rows = []
    for rule_id in rule_ids:
        values = stats[rule_id]
        confidence = (values["proof_facts"] / values["derived_facts"]
                      if values["derived_facts"] else 0.0)
        row = {"rule_id": rule_id, "proof_goals": values["proof_goals"],
               "proof_facts": values["proof_facts"],
               "derived_facts": values["derived_facts"], "confidence": confidence}
        rows.append(row)
        source = rule_root / rule_id
        target = enriched / rule_id
        target.mkdir(exist_ok=True)
        for name in ("csr_offsets.bin", "csr_indices.bin", "csr_edge_labels.bin"):
            if (source / name).exists():
                shutil.copy2(source / name, target / name)
        data = yaml.safe_load((source / "rule.yaml").read_text())
        data["rule"]["quality"] = {
            "support": values["derived_facts"],
            "confidence": confidence,
            "dataset": "learned-star-overall-train",
            "miner": "proof-dag-rule-efficiency-v1",
        }
        (target / "rule.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    with (output_root / "rule_quality.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    names = ["price", "pattern_edges", "log_support", "relfam", "conf", "dp0"]
    model = output_root / "proof_star.meta"
    model.write_text(
        "format numeric_ridge_v1\n"
        "feature_schema proof_star_train_quality_v1\n"
        f"n_features {len(names)}\n"
        "names " + " ".join(names) + "\n"
        f"mean {' '.join('0' for _ in names)}\n"
        f"std {' '.join('1' for _ in names)}\n"
        "lam 0\ntarget learned_rule_proof_efficiency\n")
    model.with_suffix(".bin").write_bytes(struct.pack("<7d", 0, 0, 0, 0, 1, 0, 0))
    manifest = {
        "train_goals": list(train_goal_ids),
        "successful_train_goals": successful,
        "graph_fingerprint": (next(iter(fingerprints))
                              if len(fingerprints) == 1 else None),
        "graph_fingerprints": sorted(fingerprints),
        "rules": len(rule_ids),
        "proof_positive_rules": sum(row["proof_goals"] > 0 for row in rows),
        "proof_star_model": str(model),
        "learned_rules": str(enriched),
    }
    atomic_json(output_root / "star_training_manifest.json", manifest)
    return manifest
