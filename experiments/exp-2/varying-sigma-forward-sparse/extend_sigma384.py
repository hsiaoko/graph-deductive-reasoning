#!/usr/bin/env python3
"""Extend the frozen sigma192 panel to sigma384 without changing old cells."""

import json
import os
import shutil

import prepare


SIGMA = 384
PARENT_SIGMA = 192
EXTRA_THRESHOLDS = (0.50, 0.60, 0.65, 0.70, 0.80, 0.85, 0.98)
KIND_QUOTAS = {"l2": 96, "l4": 96}


def main():
    manifest_path = prepare.EXPERIMENT / "frozen_rules.json"
    manifest = json.loads(manifest_path.read_text())
    if str(SIGMA) in manifest["sigma"]:
        raise RuntimeError("sigma384 is already frozen")
    for sigma in prepare.PANEL_SIGMAS:
        if sigma == SIGMA:
            continue
        entry = manifest["sigma"][str(sigma)]
        root = prepare.EXPERIMENT / "rules" / f"sigma{sigma}"
        if prepare.digest_rules(root, entry["rule_ids"]) != entry["sha256"]:
            raise RuntimeError(f"sigma{sigma} differs from its frozen digest")

    parent_ids = manifest["sigma"][str(PARENT_SIGMA)]["rule_ids"]
    parent_sources = {manifest["rule_to_source"][rule_id] for rule_id in parent_ids}
    specs = prepare.filler_specs(prepare.THRESHOLDS + EXTRA_THRESHOLDS)
    candidates = [spec for spec in specs if spec["source_id"] not in parent_sources]
    selected = []
    for kind, quota in KIND_QUOTAS.items():
        available = [spec for spec in candidates if spec["kind"] == kind]
        available.sort(key=lambda spec: prepare.stable("sigma384-extension", spec["source_id"]))
        if len(available) < quota:
            raise RuntimeError(f"not enough {kind} fillers for sigma384")
        selected.extend(available[:quota])
    if len(selected) != SIGMA - PARENT_SIGMA:
        raise RuntimeError("sigma384 extension must contain exactly 192 new fillers")

    occupied = {int(rule_id[1:4]) for rule_id in manifest["mapping"].values()}
    free_positions = [position for position in range(SIGMA) if position not in occupied]
    if len(free_positions) != len(selected):
        raise RuntimeError("rule-ID space does not match the extension size")
    selected.sort(key=lambda spec: prepare.stable("order", spec["source_id"]))
    new_mapping = {
        spec["source_id"]: f"r{position:03d}_{spec['source_id']}"
        for spec, position in zip(selected, free_positions)
    }

    rules_root = prepare.EXPERIMENT / "rules"
    destination = rules_root / f"sigma{SIGMA}"
    staging = rules_root / ".sigma384.tmp"
    if destination.exists() or staging.exists():
        raise RuntimeError("sigma384 destination or staging directory already exists")
    staging.mkdir()
    parent = rules_root / f"sigma{PARENT_SIGMA}"
    for rule_id in parent_ids:
        shutil.copytree(parent / rule_id, staging / rule_id, copy_function=os.link)

    for spec in selected:
        rhs_var = 2 if spec["kind"] == "l2" else 3
        predicate = {
            "kind": "similarity", "method": "jaccard",
            "lhs": {"var": 1, "attr": f"dense_{spec['attribute']}"},
            "op": ">=",
            "rhs": {"var": rhs_var, "attr": f"dense_{spec['attribute']}"},
            "threshold": spec["threshold"],
        }
        rule_id = new_mapping[spec["source_id"]]
        prepare.materialize(staging / rule_id, rule_id, spec["labels"], spec["edges"],
                            spec["vertices"], spec["pivot"], spec["head"], predicate)

    rule_ids = sorted(parent_ids + list(new_mapping.values()))
    if len(rule_ids) != SIGMA or len(set(rule_ids)) != SIGMA:
        raise RuntimeError("invalid sigma384 rule IDs")
    entry = {
        "count": SIGMA,
        "rule_ids": rule_ids,
        "sha256": prepare.digest_rules(staging, rule_ids),
    }
    manifest["sigmas"].append(SIGMA)
    manifest["kind_quotas"][str(SIGMA)] = {"l2": 188, "l4": 188, "l5": 0}
    manifest["mapping"].update(new_mapping)
    manifest["rule_to_source"].update({rule_id: source_id
                                       for source_id, rule_id in new_mapping.items()})
    manifest["match_structures"].update({
        spec["source_id"]: spec["match_structure"] for spec in selected
    })
    manifest["sigma"][str(SIGMA)] = entry
    manifest["sigma384_extension"] = {
        "parent_sigma": PARENT_SIGMA,
        "new_rules": len(selected),
        "kind_quotas": KIND_QUOTAS,
        "extra_thresholds": [value for value in EXTRA_THRESHOLDS if value != 0.65],
        "selection": "stable SHA-256 order; all pre-existing IDs and bytes preserved",
    }
    staging.rename(destination)
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(manifest_path)
    print("[extend] sigma384: 192 inherited + 96 L2 + 96 L4 = 384 rules", flush=True)


if __name__ == "__main__":
    main()
