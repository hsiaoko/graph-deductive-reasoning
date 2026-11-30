#!/usr/bin/env python3
import argparse
import csv
import json
import shutil
import struct
import subprocess
from pathlib import Path

import yaml

import run_open_scoring_ablation as open_scoring

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".work_hdcv/closure_hdc_dimensions"
SOURCE = Path("/ssd_data/zhuxk/graphs/KG/fb15k-237/triple_graph")
RULES_ROOT = ROOT / "data/rules/fb15k237_rule_gen100"
BOUNDED = ROOT / "experiments/fixpoint_policy/run_bounded.py"
CONVERT = ROOT / "tools/prepare_immutable_csr.py"
CASES = {
    "form_government": {
        "relation": "/location/country/form_of_government",
        "rule_ids": ("gar_000000",),
        "expected_closure": 778,
    },
    "gdp_real": {
        "relation": "/location/statistical_region/gdp_real./measurement_unit/adjusted_money_value/adjustment_currency",
        "rule_ids": ("gar_000000", "gar_000094", "gar_000098"),
        "expected_closure": 1943,
    },
}
CASE_NAME = "form_government"
RULE_IDS = CASES[CASE_NAME]["rule_ids"]
GOAL = f"{CASES[CASE_NAME]['relation']}(_,_)"
DIMS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
RANDOM_ARMS = ("random", "random-s42", "random-s123", "random-s2024", "random-s2025")
ARMS = ("null", *RANDOM_ARMS, "exact", "dep-only",
        *(f"hdc-{dim}" for dim in DIMS))
SMOKE_ARMS = ("null", "random", "exact", "dep-only", "hdc-1", "hdc-8", "hdc-16")
WALL_LIMIT = 300


def yaml_summary(path):
    return open_scoring.open_experiment.yaml_summary(path)


def command_binary():
    return WORK / "gar_reason"


def prepare(source_binary):
    WORK.mkdir(parents=True, exist_ok=True)
    manifest_path = WORK / "manifest.json"
    if not manifest_path.exists():
        triple = WORK / "triple_graph"
        triple.mkdir(exist_ok=True)
        required_relations = set()
        for rule_id in RULE_IDS:
            document = yaml.safe_load(
                (RULES_ROOT / rule_id / "rule.yaml").read_text())["rule"]
            required_relations.update(document["labels"])
        relations = (SOURCE / "relations.tsv").read_text().splitlines()
        relation_ids = {
            int(line.split("\t", 1)[0])
            for line in relations
            if line.split("\t", 1)[1] in required_relations
        }
        assert len(relation_ids) == len(required_relations)
        data = (SOURCE / "edges.bin").read_bytes()
        assert len(data) % 12 == 0
        selected = []
        for offset in range(0, len(data), 12):
            edge = struct.unpack_from("<3I", data, offset)
            if edge[1] in relation_ids:
                selected.append(edge)
        (triple / "edges.bin").write_bytes(
            b"".join(struct.pack("<3I", *edge) for edge in selected))
        for name in ("entities.tsv", "relations.tsv"):
            shutil.copyfile(SOURCE / name, triple / name)
        (triple / "meta.yaml").write_text(
            f"num_entities: 14513\nnum_relations: 237\nnum_edges: {len(selected)}\n")
        subprocess.run(["python3", str(CONVERT), "--in", str(triple),
                        "--out", str(WORK / "csr")], cwd=ROOT, check=True)
        for rule_id in RULE_IDS:
            rules = WORK / "rules" / rule_id
            rules.mkdir(parents=True, exist_ok=True)
            for name in ("rule.yaml", "csr_edge_labels.bin", "csr_indices.bin",
                         "csr_offsets.bin"):
                shutil.copyfile(RULES_ROOT / rule_id / name, rules / name)
        shutil.copyfile(source_binary, command_binary())
        command_binary().chmod(0o755)
        manifest = {
            "source": str(SOURCE),
            "case": CASE_NAME,
            "relation": GOAL[:-5],
            "rule_ids": RULE_IDS,
            "input_edges": len(selected),
            "expected_closure": CASES[CASE_NAME]["expected_closure"],
            "binary_sha256": open_scoring.shared.sha256(command_binary()),
            "engine": "cpu",
            "policy": "deterministic",
            "star_order": "goal",
            "direction": "forward",
            "enumerate_open": True,
            "budget": 1000000000,
            "wall_limit": WALL_LIMIT,
            "match_cap": 1000000000,
            "hdc_seed": 42,
            "policy_seed": 7,
            "batch_size": 1,
            "fair_interval": 0,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return json.loads(manifest_path.read_text())


def run_bounded(command, output):
    resource_path = output / "resource.json"
    if resource_path.exists():
        saved = json.loads(resource_path.read_text())
        print(f"skip {output.name}: {saved['status']}", flush=True)
        return
    bounded = [
        "python3", str(BOUNDED), "--log", str(output / "run.log"),
        "--result", str(resource_path), "--timeout-sec", str(WALL_LIMIT + 10),
        "--memory-gb", "256", "--system-memory-gb", "256", "--", *map(str, command),
    ]
    print(f"run {output.name}", flush=True)
    subprocess.run(bounded, cwd=ROOT, check=False)


def run_chase():
    output = WORK / "chase"
    command = [
        command_binary(), "--mode", "chase", "--engine", "cpu",
        "--csr", WORK / "csr", "--rules", WORK / "rules", "--out", output,
        "--threads", "1", "--print", "0", "--max-rounds", "100",
        "--max-derivations", "1000000000", "--max-matches", "1000000000",
        "--no-matches",
    ]
    run_bounded(command, output)


def run_agent(arm):
    output = WORK / "runs" / arm
    scorer = "hdc" if arm.startswith("hdc-") else "null" if arm.startswith("random") else arm
    policy = "random" if arm.startswith("random") else "deterministic"
    policy_seed = int(arm.split("-s")[1]) if arm.startswith("random-s") else 7
    dim = int(arm.split("-")[1]) if scorer == "hdc" else 128
    command = [
        command_binary(), "--mode", "agent", "--engine", "cpu",
        "--csr", WORK / "csr", "--rules", WORK / "rules", "--goal", GOAL,
        "--out", output, "--print", "0", "--enumerate-open",
        "--search-direction", "forward", "--policy", policy,
        "--scorer", scorer, "--star-order", "goal", "--budget", "1000000000",
        "--wall-limit", str(WALL_LIMIT), "--max-candidates-per-rule", "1000000000",
        "--fair-interval", "0", "--batch-size", "1", "--policy-seed", str(policy_seed),
        "--hdc-dim", str(dim), "--hdc-seed", "42",
    ]
    run_bounded(command, output)


def run_dep_only():
    output = WORK / "runs" / "dep-only"
    command = [
        command_binary(), "--mode", "dep-only", "--engine", "cpu",
        "--csr", WORK / "csr", "--rules", WORK / "rules", "--goal", GOAL,
        "--out", output, "--print", "0", "--enumerate-open", "--threads", "1",
        "--max-rounds", "100", "--max-derivations", "1000000000",
        "--max-matches", "1000000000", "--no-matches",
    ]
    run_bounded(command, output)


def run_arm(arm):
    if arm == "dep-only":
        run_dep_only()
    else:
        run_agent(arm)


def read_closure(path):
    facts = set()
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            facts.add((row["# src"], row["relation"], row["dst"]))
    return facts


def number(summary, key):
    return float(summary.get(key, 0))


def aggregate():
    rows = []
    missing = []
    invalid = []
    chase_summary_path = WORK / "chase" / "summary.yaml"
    if not chase_summary_path.exists():
        raise RuntimeError("Chase summary is missing")
    chase_summary = yaml_summary(chase_summary_path)
    assert chase_summary["fixpoint"] == "true"
    reference = read_closure(WORK / "chase" / "closure_edges.tsv")
    manifest = json.loads((WORK / "manifest.json").read_text())
    assert len(reference) == manifest["expected_closure"]
    for arm in ARMS:
        output = WORK / "runs" / arm
        resource_path = output / "resource.json"
        summary_path = output / "summary.yaml"
        if not resource_path.exists() or not summary_path.exists():
            missing.append(arm)
            continue
        resource = json.loads(resource_path.read_text())
        summary = yaml_summary(summary_path)
        dep_only = arm == "dep-only"
        derived = int(number(summary, "derived_total" if dep_only else "derived"))
        termination = ("fixpoint" if summary.get("fixpoint") == "true" else
                       summary.get("termination", "missing"))
        closure = read_closure(output / "closure_edges.tsv")
        valid = (resource["status"] == "completed" and
                 resource["returncode"] == 0 and
                 termination == "fixpoint" and closure == reference)
        if not valid:
            invalid.append(arm)
        selections = number(summary, "select_events")
        matches = number(summary, "embeddings_total" if dep_only else "match_embeddings")
        scored = number(summary, "scored_candidates")
        rows.append({
            "arm": arm,
            "policy": ("dep-only" if dep_only else
                       "random" if arm.startswith("random") else "deterministic"),
            "scorer": ("hdc" if arm.startswith("hdc-") else
                       "null" if arm.startswith("random") else arm),
            "dim": int(arm.split("-")[1]) if arm.startswith("hdc-") else 0,
            "valid_fixpoint": int(valid),
            "termination": termination,
            "closure_match": int(closure == reference),
            "closure_facts": len(closure),
            "wall_sec": resource["wall_sec"],
            "execution_ms": number(summary, "execution_cost_ms"),
            "derived": derived,
            "selections": int(selections),
            "matches": int(matches),
            "scored_candidates": int(scored),
            "score_calls": int(number(summary, "score_calls")),
            "score_wall_ms": number(summary, "score_wall_ms"),
            "selection_wall_ms": number(summary, "selection_wall_ms"),
            "suspend_events": int(number(summary, "suspend_events")),
            "revive_events": int(number(summary, "revive_events")),
            "known_head_matches": int(number(summary, "match_head_known")),
            "duplicate_matches": int(number(summary, "match_duplicate")),
            "candidate_caps": int(number(summary, "candidate_caps")),
            "ready_peak": int(number(summary, "ready_peak")),
            "suspended_peak": int(number(summary, "suspended_peak")),
            "peak_rss_gib": resource["peak_tree_rss_bytes"] / (1 << 30),
            "selections_per_derivation": selections / max(1, derived),
            "matches_per_derivation": matches / max(1, derived),
            "scored_per_derivation": scored / max(1, derived),
            "wall_ms_per_derivation": 1000 * resource["wall_sec"] / max(1, derived),
        })
    report = {
        "status": ("complete" if not missing and not invalid else
                   "incomplete" if missing else "complete_with_failures"),
        "reference_closure": len(reference),
        "planned_runs": len(ARMS),
        "observed_runs": len(rows),
        "missing_runs": missing,
        "invalid_runs": invalid,
        "rows": rows,
    }
    (WORK / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    open_scoring.shared.write_tsv(WORK / "rows.tsv", rows)
    print(json.dumps(report, indent=2), flush=True)


def main():
    global WORK, CASE_NAME, RULE_IDS, GOAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "chase", "smoke", "run",
                                            "aggregate", "all"), default="all")
    parser.add_argument("--case", choices=CASES, default=CASE_NAME)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/bin/gar_reason")
    args = parser.parse_args()
    WORK = args.work.resolve()
    CASE_NAME = args.case
    RULE_IDS = CASES[CASE_NAME]["rule_ids"]
    GOAL = f"{CASES[CASE_NAME]['relation']}(_,_)"
    if args.phase != "aggregate":
        prepare(args.binary.resolve())
    if args.phase in ("chase", "smoke", "run", "all"):
        run_chase()
    if args.phase == "smoke":
        for arm in SMOKE_ARMS:
            run_arm(arm)
    elif args.phase in ("run", "all"):
        for arm in ARMS:
            run_arm(arm)
    if args.phase not in ("prepare", "chase"):
        aggregate()


if __name__ == "__main__":
    main()
