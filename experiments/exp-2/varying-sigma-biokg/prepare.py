#!/usr/bin/env python3
"""Freeze nested BioKG rule subsets and goals reachable at sigma 24."""

import argparse
import csv
import hashlib
import heapq
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent
WORK = ROOT / ".work_hdcv/exp2_varying_sigma_biokg"
CSR = Path("/ssd_data/zhuxk/graphs/KG/ogbl-biokg/immutable_csr")
SOURCE_RULES = ROOT / ".work_hdcv/biokg_hdc_pool/rules"
FULL_CLOSURE = ROOT / ".work_hdcv/biokg_hdc_pool/chase/closure_edges.tsv"
BACKBONE_CLOSURE = WORK / "backbone_chase/closure_edges.tsv"
SIGMAS = (24, 48, 72, 96, 120, 144)
RULE_ORDER_SEED = 20261216
GOAL_ORDER_SEED = 20261216
SPLIT_COUNTS = {"train": 16, "validation": 8, "test": 8}


def stable(value, salt):
    return hashlib.sha256(f"{salt}|{value}".encode()).hexdigest()


def digest_rules(rule_root, rule_ids):
    digest = hashlib.sha256()
    for rule_id in rule_ids:
        digest.update(rule_id.encode())
        for path in sorted((rule_root / rule_id).iterdir()):
            if path.is_file():
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def hardlink(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not os.path.samefile(source, destination):
            raise RuntimeError(f"conflicting rule file: {destination}")
        return
    os.link(source, destination)


def prepare_rules():
    source_ids = sorted(path.name for path in SOURCE_RULES.iterdir()
                        if path.is_dir() and (path / "rule.yaml").exists())
    if len(source_ids) < max(SIGMAS):
        raise RuntimeError("BioKG source rule pool is too small")
    ordered = sorted(source_ids,
                     key=lambda rule_id: stable(rule_id, RULE_ORDER_SEED))[:max(SIGMAS)]
    manifest = {"rule_order_seed": RULE_ORDER_SEED, "source_rules": str(SOURCE_RULES),
                "sigma": {}}
    previous_path = EXPERIMENT / "frozen_rules.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {"sigma": {}}
    for sigma in SIGMAS:
        rule_ids = ordered[:sigma]
        destination = EXPERIMENT / "rules" / f"sigma{sigma}"
        destination.mkdir(parents=True, exist_ok=True)
        actual = {path.name for path in destination.iterdir() if path.is_dir()}
        if actual - set(rule_ids):
            raise RuntimeError(f"unregistered rules in {destination}")
        for rule_id in rule_ids:
            for source in (SOURCE_RULES / rule_id).iterdir():
                if source.is_file():
                    hardlink(source, destination / rule_id / source.name)
        entry = {"count": sigma, "rule_ids": rule_ids,
                 "sha256": digest_rules(destination, rule_ids)}
        if str(sigma) in previous["sigma"] and previous["sigma"][str(sigma)] != entry:
            raise RuntimeError(f"sigma {sigma} would change its frozen subset")
        manifest["sigma"][str(sigma)] = entry
    temporary = EXPERIMENT / "frozen_rules.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(EXPERIMENT / "frozen_rules.json")
    print("[prepare] BioKG nested rules sigma=" + ",".join(map(str, SIGMAS)), flush=True)


def prepare_goals():
    if not BACKBONE_CLOSURE.exists():
        raise RuntimeError(f"missing sigma24 complete Chase closure: {BACKBONE_CLOSURE}")
    per_stratum = sum(SPLIT_COUNTS.values())
    heaps = {name: [] for name in ("round1", "round2", "deep")}
    with BACKBONE_CLOSURE.open() as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5:
                continue
            src, relation, dst, round_text = fields[:4]
            round_no = int(round_text)
            stratum = "round1" if round_no == 1 else ("round2" if round_no == 2 else "deep")
            spec = f"{relation}({src},{dst})"
            key = stable(spec, GOAL_ORDER_SEED)
            item = (-int(key, 16), spec, round_no, stratum, relation, src, dst)
            heap = heaps[stratum]
            if len(heap) < per_stratum:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    rows_by_stratum = {}
    for stratum, heap in heaps.items():
        if len(heap) < per_stratum:
            raise RuntimeError(
                f"sigma24 closure has only {len(heap)} {stratum} goals; {per_stratum} required")
        rows = [dict(goal_id="", round=round_no, stratum=stratum, relation=relation,
                     src=src, dst=dst, spec=spec)
                for _, spec, round_no, stratum, relation, src, dst in heap]
        rows.sort(key=lambda row: stable(row["spec"], GOAL_ORDER_SEED))
        rows_by_stratum[stratum] = rows
    splits = {name: [] for name in SPLIT_COUNTS}
    for stratum, rows in rows_by_stratum.items():
        offset = 0
        for split, count in SPLIT_COUNTS.items():
            for row in rows[offset:offset + count]:
                row = dict(row)
                row["goal_id"] = f"{split}_{stratum}_{len(splits[split]):02d}"
                splits[split].append(row)
            offset += count
    output = EXPERIMENT / "goals"
    output.mkdir(exist_ok=True)
    for split, rows in splits.items():
        path = output / f"{split}.tsv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t",
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    specs = [row["spec"] for rows in splits.values() for row in rows]
    if len(specs) != len(set(specs)):
        raise RuntimeError("BioKG goal splits overlap")
    print("[prepare] BioKG goals train=48 validation=24 test=24; all reachable at sigma24",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("rules", "goals", "all"), default="all")
    args = parser.parse_args()
    if args.phase in ("rules", "all"):
        prepare_rules()
    if args.phase in ("goals", "all"):
        prepare_goals()


if __name__ == "__main__":
    main()
