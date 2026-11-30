#!/usr/bin/env python3

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

TRANSFORMATION = (
    "p(x0,x1) AND q(x1,x2) -> r(x0,x2) becomes "
    "p(x0,x1) AND q(x2,x3) -> r(x0,x3)"
)


@dataclass(frozen=True)
class ChainRule:
    source_id: str
    first_label: str
    second_label: str
    rule: dict


def parse_chain(rule):
    if not isinstance(rule, dict):
        return None
    if rule.get("quality", {}).get("miner") != "chain-miner-v1":
        return None

    pattern = rule.get("pattern", {})
    consequent = rule.get("consequent", {})
    if [node.get("id") for node in pattern.get("nodes", [])] != [0, 1, 2]:
        return None
    if pattern.get("pivot") != [0, 2]:
        return None
    if (
        consequent.get("kind") != "edge"
        or consequent.get("src") != 0
        or consequent.get("dst") != 2
    ):
        return None

    try:
        body, head = rule["name"].split(" → ")
    except (KeyError, ValueError):
        return None
    atoms = body.split(" ∧ ")
    if len(atoms) != 2:
        return None

    suffixes = ("(x0,x1)", "(x1,x2)")
    labels = []
    for atom, suffix in zip(atoms, suffixes):
        if not atom.endswith(suffix):
            return None
        label = atom[: -len(suffix)]
        if not label:
            return None
        labels.append(label)

    head_label = consequent.get("label")
    if not isinstance(head_label, str) or head != f"{head_label}(x0,x2)":
        return None

    source_id = rule.get("id")
    if not isinstance(source_id, str) or not source_id:
        return None
    return ChainRule(source_id, labels[0], labels[1], rule)


def load_eligible(source_dir):
    eligible = []
    for path in sorted(source_dir.glob("*/rule.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        rule = document.get("rule") if isinstance(document, dict) else None
        chain = parse_chain(rule)
        if chain is not None:
            eligible.append(chain)
    return eligible


def select_rules(eligible, count, salt):
    if len(eligible) < count:
        raise ValueError(
            f"requested {count} rules but only {len(eligible)} are eligible"
        )

    def selection_key(chain):
        digest = hashlib.sha256(
            f"{salt}\0{chain.source_id}".encode("utf-8")
        ).hexdigest()
        return digest, chain.source_id

    return sorted(eligible, key=selection_key)[:count]


def candidate_document(chain, candidate_id):
    source = chain.rule
    head_label = source["consequent"]["label"]
    name = (
        f"{chain.first_label}(x0,x1) ∧ {chain.second_label}(x2,x3) "
        f"→ {head_label}(x0,x3)"
    )
    return {
        "rule": {
            "id": candidate_id,
            "name": name,
            "labels": source["labels"],
            "pattern": {
                "nodes": [{"id": node} for node in range(4)],
                "pivot": [0, 3],
            },
            "consequent": {
                "kind": "edge",
                "src": 0,
                "dst": 3,
                "label": head_label,
            },
            "quality": {
                "support": 0,
                "confidence": 0.0,
                "dataset": source["quality"]["dataset"],
                "miner": "candidate-chain-v1",
            },
        }
    }


def generate(source_dir, output_dir, count, salt, overwrite=False):
    if count <= 0:
        raise ValueError("count must be positive")
    if not source_dir.is_dir():
        raise ValueError(f"source directory does not exist: {source_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"output path is not a directory: {output_dir}")
    if output_dir.is_dir() and any(output_dir.iterdir()) and not overwrite:
        raise ValueError(
            f"output directory is nonempty: {output_dir}; use --overwrite to proceed"
        )

    selected = select_rules(load_eligible(source_dir), count, salt)
    documents = []
    source_rule_ids = []
    for index, chain in enumerate(selected):
        candidate_id = f"candidate_{index:06d}"
        documents.append((candidate_id, candidate_document(chain, candidate_id)))
        source_rule_ids.append(chain.source_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    for candidate_id, document in documents:
        candidate_dir = output_dir / candidate_id
        candidate_dir.mkdir(exist_ok=True)
        text = yaml.safe_dump(
            document,
            allow_unicode=True,
            sort_keys=False,
            width=1_000_000,
        )
        (candidate_dir / "rule.yaml").write_text(text, encoding="utf-8")

    manifest = {
        "role": "candidate_generation",
        "transformation": TRANSFORMATION,
        "source_rule_ids": source_rule_ids,
        "salt": salt,
        "count": count,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate disconnected two-edge candidate rules from chain rules."
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--salt", required=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Write into a nonempty output directory without deleting existing files.",
    )
    args = parser.parse_args()
    try:
        generate(
            args.source_dir,
            args.output_dir,
            args.count,
            args.salt,
            args.overwrite,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"generated {args.count} candidate rules in {args.output_dir}")


if __name__ == "__main__":
    main()
