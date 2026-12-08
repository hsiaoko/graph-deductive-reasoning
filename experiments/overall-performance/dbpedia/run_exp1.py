#!/usr/bin/env python3
"""Resumable DBpedia Exp-1 pipeline with a relation-disjoint 50-goal test set."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".work_hdcv/dbpedia_exp1"
SOURCE_CSR = Path("/ssd_data/zhuxk/graphs/KG/dbpedia/immutable_csr")
SOURCE_RULES = Path("/ssd_data/zhuxk/graphs/KG/dbpedia/rules")
PROVENANCE = Path("/ssd_data/zhuxk/graphs/KG/dbpedia/train/provenance.tsv")
OVERLAY = WORK / "csr"
RULES_ALL = WORK / "rules_all"
MODEL = WORK / "model.meta"
RESULTS = WORK / "results.jsonl"
TRAIN_RESULTS = WORK / "train_results.jsonl"
GOAL_FIELDS = ["goal_id", "round", "relation", "src", "dst", "spec",
               "teacher_rule"]
METHODS = ("Baseline", "DepOnly", "Deterministic", "Random", "Learned",
           "AdaDeduce", "DG-only", "HDC-DG8", "HDC-DG16")
RANDOM_SEEDS = (7, 13, 42)
SPLIT_SEED = 20261130
MIN_AVAILABLE_KIB = 100 * 1024 * 1024
METRICS = ("wall_seconds", "derived", "evaluate_events", "match_embeddings",
           "score_wall_ms", "selection_wall_ms", "evaluation_wall_ms")


class LowMemoryError(RuntimeError):
    pass


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path):
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise RuntimeError(f"invalid {path}:{line_number}: {error}") from error
    return records


def history_by_run(path):
    history = {}
    for record in read_jsonl(path):
        history[record["run_id"]] = record
    return history


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def command_hash(command):
    return hashlib.sha256(json.dumps(command).encode()).hexdigest()


def check_memory():
    available = None
    with Path("/proc/meminfo").open() as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1])
                break
    if available is None:
        raise RuntimeError("MemAvailable is missing from /proc/meminfo")
    if available < MIN_AVAILABLE_KIB:
        raise LowMemoryError(
            f"MemAvailable={available / (1 << 20):.1f}GiB is below the 100GiB "
            "safety threshold; no process was started or killed")


def invoke(command, stdout_path, stderr_path, timeout=None):
    check_memory()
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timed_out = False
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        try:
            process = subprocess.run(command, cwd=ROOT, stdout=stdout,
                                     stderr=stderr, timeout=timeout, check=False)
            returncode = process.returncode
        except subprocess.TimeoutExpired:
            returncode = None
            timed_out = True
    return {"returncode": returncode, "external_timeout": timed_out,
            "wall_seconds": time.monotonic() - started}


def ensure_symlink(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() == source.resolve():
            return
        raise RuntimeError(f"symlink target mismatch: {target} -> {target.resolve()}")
    if target.exists():
        raise RuntimeError(f"expected a symlink, found existing path: {target}")
    target.symlink_to(source, target_is_directory=source.is_dir())


def read_yaml(path):
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def write_goals(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=GOAL_FIELDS, delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_goals(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != GOAL_FIELDS:
            raise RuntimeError(f"unexpected goal fields in {path}: {reader.fieldnames}")
        return list(reader)


def validate_goal_files():
    expected = (("test_goals.tsv", 50), ("train_goals.tsv", 40),
                ("validation_goals.tsv", 20))
    groups = {}
    for filename, count in expected:
        path = WORK / filename
        rows = load_goals(path)
        if len(rows) != count:
            raise RuntimeError(f"{path} has {len(rows)} goals, expected {count}")
        if len({row["goal_id"] for row in rows}) != count:
            raise RuntimeError(f"duplicate goal_id in {path}")
        for row in rows:
            if row["spec"] != f"{row['relation']}({row['src']},{row['dst']})":
                raise RuntimeError(f"invalid goal spec in {path}: {row['goal_id']}")
            if not row["src"] or not row["dst"] or "," in row["src"] + row["dst"]:
                raise RuntimeError(f"unparseable goal in {path}: {row['goal_id']}")
        groups[filename] = rows
    relation_sets = [{row["relation"] for row in rows} for rows in groups.values()]
    quotas = {"test_goals.tsv": 1, "train_goals.tsv": 2,
              "validation_goals.tsv": 2}
    for filename, rows in groups.items():
        per_relation = {relation: sum(row["relation"] == relation for row in rows)
                        for relation in {row["relation"] for row in rows}}
        if set(per_relation.values()) != {quotas[filename]}:
            raise RuntimeError(f"incorrect per-relation goal quota in {filename}")
    if relation_sets[0] & relation_sets[1] or relation_sets[0] & relation_sets[2] \
            or relation_sets[1] & relation_sets[2]:
        raise RuntimeError("train, validation, and test relations are not disjoint")
    if list(map(len, relation_sets)) != [50, 20, 10]:
        raise RuntimeError("unexpected relation counts in goal split")
    return groups


def overlay_columns():
    path = OVERLAY / "vertex_attr/meta.yaml"
    if not path.exists():
        return {}
    metadata = read_yaml(path)
    return {column["name"]: column
            for column in metadata["AttributesMetadata"]["columns"]}


def validate_overlay():
    for name in ("dict", "graphs", "edge_attr", "label"):
        path = OVERLAY / name
        if not path.is_symlink() or path.resolve() != (SOURCE_CSR / name).resolve():
            raise RuntimeError(f"invalid overlay symlink: {path}")
    if not (OVERLAY / "meta.yaml").exists():
        raise RuntimeError("overlay meta.yaml is missing")
    columns = overlay_columns()
    vertices = int(read_yaml(SOURCE_CSR / "meta.yaml")["GraphMetadata"]["num_vertices"])
    for name in ("name", "zero"):
        column = columns.get(name)
        if not column or int(column["type"]) != 5 or int(column["n_rows"]) != vertices:
            raise RuntimeError(f"overlay attribute {name} is not a full String column")
        for suffix in (".bin", ".offsets.bin", ".elem_offsets.bin", ".valid.bin"):
            if not (OVERLAY / "vertex_attr" / (name + suffix)).exists():
                raise RuntimeError(f"overlay attribute file is missing: {name}{suffix}")
    zero = OVERLAY / "vertex_attr/zero.bin"
    if zero.stat().st_size != vertices:
        raise RuntimeError("overlay zero attribute does not contain one byte per vertex")
    with zero.open("rb") as stream:
        if stream.read() != b"@" * vertices:
            raise RuntimeError("overlay zero attribute contains a value other than @")
    return columns


def prepare_overlay():
    if (WORK / "overlay_manifest.json").exists():
        validate_overlay()
        print("overlay already valid; skipping", flush=True)
        return
    OVERLAY.mkdir(parents=True, exist_ok=True)
    for name in ("dict", "graphs", "edge_attr", "label"):
        ensure_symlink(SOURCE_CSR / name, OVERLAY / name)
    source_meta = SOURCE_CSR / "meta.yaml"
    overlay_meta = OVERLAY / "meta.yaml"
    if overlay_meta.exists():
        if sha256(overlay_meta) != sha256(source_meta):
            raise RuntimeError("overlay meta.yaml differs from the source")
    else:
        shutil.copy2(source_meta, overlay_meta)

    attr_input = WORK / "vertex_attr_input"
    attr_input.mkdir(parents=True, exist_ok=True)
    entities = SOURCE_CSR / "dict/entities.tsv"
    vertices = int(read_yaml(source_meta)["GraphMetadata"]["num_vertices"])
    ensure_symlink(entities, attr_input / "name.tsv")
    zero_tsv = attr_input / "zero.tsv"
    if not zero_tsv.exists():
        temporary = zero_tsv.with_name("zero.tsv.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for vid in range(vertices):
                stream.write(f"{vid}\t@\n")
        temporary.replace(zero_tsv)
    atomic_text(attr_input / "meta.tsv",
                f"name\tString\t{vertices}\nzero\tString\t{vertices}\n")

    destination = OVERLAY / "vertex_attr"
    if destination.exists():
        try:
            columns = overlay_columns()
            if "name" in columns or "zero" in columns:
                raise RuntimeError("partial String attributes require a clean rebuild")
            if not columns:
                raise RuntimeError("empty partial vertex_attr")
        except Exception:
            preserved = OVERLAY / f"vertex_attr.incomplete.{int(time.time())}"
            destination.rename(preserved)
            print(f"preserved incomplete attributes at {preserved}", flush=True)
    if not destination.exists():
        print("copying existing numeric vertex attributes into the overlay", flush=True)
        shutil.copytree(SOURCE_CSR / "vertex_attr", destination)
    result = invoke([str(ROOT / "build/bin/kg_loader"), "add-vertex-attrs",
                     "--csr", str(OVERLAY), "--attrs", str(attr_input)],
                    WORK / "overlay.stdout.log", WORK / "overlay.stderr.log")
    atomic_text(WORK / "overlay.wall.txt", f"{result['wall_seconds']:.6f}\n")
    if result["returncode"] != 0:
        raise RuntimeError(f"kg_loader add-vertex-attrs failed; see {WORK}/overlay.stderr.log")
    columns = validate_overlay()
    atomic_json(WORK / "overlay_manifest.json", {
        "source_csr": str(SOURCE_CSR), "overlay": str(OVERLAY),
        "source_meta_sha256": sha256(source_meta), "vertices": vertices,
        "attribute_count": len(columns), "added_attributes": {
            "name": {"type": "String", "source": str(entities)},
            "zero": {"type": "String", "value": "@", "rows": vertices}},
        "loader_wall_seconds": result["wall_seconds"],
    })
    print(f"overlay ready with {len(columns)} attributes", flush=True)


def selected_rule_records():
    directories = sorted(path for path in SOURCE_RULES.iterdir()
                         if path.is_dir() and (path / "rule.yaml").exists())
    if len(directories) != 607:
        raise RuntimeError(f"found {len(directories)} source rules, expected 607")
    records = []
    for path in directories:
        data = read_yaml(path / "rule.yaml")
        rule = data["rule"]
        pivot = rule.get("pattern", {}).get("pivot", [])
        if len(pivot) != 2:
            raise RuntimeError(f"rule {path.name} does not have two pivot endpoints")
        records.append({"id": path.name, "path": path, "data": data,
                        "support": int(rule["quality"]["support"]),
                        "pivot": pivot})
    records.sort(key=lambda row: (-row["support"], row["id"]))
    return records


def validate_rules_all():
    directories = sorted(path for path in RULES_ALL.iterdir()
                         if path.is_dir() and (path / "rule.yaml").exists())
    if len(directories) != 657:
        raise RuntimeError(f"rules_all has {len(directories)} rule dirs, expected 657")
    variants = [path for path in directories if path.name.startswith("sim_")]
    if len(variants) != 50:
        raise RuntimeError(f"rules_all has {len(variants)} similarity variants")
    for path in variants:
        rule = read_yaml(path / "rule.yaml")["rule"]
        predicates = [p for p in rule.get("predicates", [])
                      if p.get("kind") == "similarity"]
        if len(predicates) != 1:
            raise RuntimeError(f"{path} does not have exactly one similarity predicate")
        predicate = predicates[0]
        expected = {"method": "jaccard", "op": ">=", "threshold": 0.2}
        if any(predicate[key] != value for key, value in expected.items()):
            raise RuntimeError(f"incorrect similarity parameters in {path}")
        if predicate["lhs"]["attr"] != "name" or predicate["rhs"]["attr"] != "name":
            raise RuntimeError(f"similarity predicate does not use name in {path}")
    return directories


def prepare_rules():
    manifest_path = WORK / "rules_manifest.json"
    if manifest_path.exists():
        validate_rules_all()
        print("rules_all already valid; skipping", flush=True)
        return
    selected = selected_rule_records()[:50]
    RULES_ALL.mkdir(parents=True, exist_ok=True)
    for source in SOURCE_RULES.iterdir():
        if source.is_dir() and (source / "rule.yaml").exists():
            ensure_symlink(source, RULES_ALL / source.name)
    variants = []
    for index, source in enumerate(selected):
        variant_id = f"sim_{index:06d}"
        destination = RULES_ALL / variant_id
        destination.mkdir(parents=True, exist_ok=True)
        data = source["data"]
        rule = data["rule"]
        rule["id"] = variant_id
        predicate = {
            "kind": "similarity", "method": "jaccard",
            "lhs": {"var": source["pivot"][0], "attr": "name"},
            "rhs": {"var": source["pivot"][1], "attr": "name"},
            "op": ">=", "threshold": 0.2,
        }
        predicates = rule.setdefault("predicates", [])
        if not any(p.get("kind") == "similarity" for p in predicates):
            predicates.append(predicate)
        atomic_text(destination / "rule.yaml",
                    yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        for filename in ("csr_offsets.bin", "csr_indices.bin", "csr_edge_labels.bin"):
            source_file = source["path"] / filename
            if source_file.exists():
                ensure_symlink(source_file, destination / filename)
        variants.append({
            "id": variant_id, "source_rule": source["id"],
            "source_path": str(source["path"]), "support": source["support"],
            "source_rule_sha256": sha256(source["path"] / "rule.yaml"),
            "pivot": source["pivot"], "similarity": predicate,
        })
    validate_rules_all()
    atomic_json(manifest_path, {
        "source_rules": str(SOURCE_RULES), "base_rule_count": 607,
        "similarity_variant_count": 50, "total_rule_count": 657,
        "selection": "support descending, source rule id ascending for ties",
        "all_methods_rules": str(RULES_ALL), "variants": variants,
    })
    print("rules_all ready with 607 base rules and 50 Jaccard variants", flush=True)


def goals_are_frozen():
    manifest = WORK / "split_manifest.json"
    if not manifest.exists():
        return False
    validate_goal_files()
    return True


def prepare_goals():
    if goals_are_frozen():
        print("goal split already valid; skipping", flush=True)
        return
    grouped = {}
    entities = set()
    with (SOURCE_CSR / "dict/entities.tsv").open(encoding="utf-8") as stream:
        for line in stream:
            entities.add(line.rstrip("\n").split("\t", 1)[1])
    with PROVENANCE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if not row["head"] or not row["tail"] \
                    or "," in row["head"] + row["tail"] \
                    or row["head"] not in entities or row["tail"] not in entities:
                continue
            grouped.setdefault(row["relation"], []).append(row)
    relations = sorted(grouped)
    if len(relations) != 80:
        raise RuntimeError(f"provenance has {len(relations)} parseable relations, expected 80")
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(relations)
    assignments = (("test", relations[:50], 1), ("train", relations[50:70], 2),
                   ("validation", relations[70:], 2))
    output_rows = {}
    relation_manifest = {}
    for split, split_relations, quota in assignments:
        rows = []
        for relation in split_relations:
            candidates = sorted(grouped[relation], key=lambda row: (
                row["head"], row["tail"], row["round"], row["teacher_rule"]))
            rng.shuffle(candidates)
            if len(candidates) < quota:
                raise RuntimeError(f"relation {relation} has fewer than {quota} goals")
            for raw in candidates[:quota]:
                rows.append({
                    "goal_id": "", "round": raw["round"], "relation": relation,
                    "src": raw["head"], "dst": raw["tail"],
                    "spec": f"{relation}({raw['head']},{raw['tail']})",
                    "teacher_rule": raw["teacher_rule"],
                })
            relation_manifest.setdefault(split, {})[relation] = len(candidates)
        prefix = {"test": "test", "train": "train", "validation": "val"}[split]
        for index, row in enumerate(rows):
            row["goal_id"] = f"{prefix}_{index:03d}"
        output_rows[split] = rows
    write_goals(WORK / "test_goals.tsv", output_rows["test"])
    write_goals(WORK / "train_goals.tsv", output_rows["train"])
    write_goals(WORK / "validation_goals.tsv", output_rows["validation"])
    groups = validate_goal_files()
    atomic_json(WORK / "split_manifest.json", {
        "source": str(PROVENANCE), "source_sha256": sha256(PROVENANCE),
        "seed": SPLIT_SEED, "relation_order": relations,
        "relation_candidate_counts": relation_manifest,
        "selection": "sorted relations shuffled once; sorted candidates shuffled per relation",
        "counts": {name: len(rows) for name, rows in output_rows.items()},
        "relation_counts": {name: len({row["relation"] for row in rows})
                            for name, rows in output_rows.items()},
        "files_sha256": {filename: sha256(WORK / filename)
                         for filename in groups},
        "test_selection": "provenance only; never filtered using method results",
    })
    print("frozen relation-disjoint goals: test=50 train=40 validation=20", flush=True)


def validate_prepare():
    columns = validate_overlay()
    rules = validate_rules_all()
    groups = validate_goal_files()
    first_variant = RULES_ALL / "sim_000000"
    result = invoke([str(ROOT / "build/bin/load_rule"), str(first_variant)],
                    WORK / "validation_load_rule.stdout.log",
                    WORK / "validation_load_rule.stderr.log", timeout=60)
    if result["returncode"] != 0:
        raise RuntimeError("load_rule could not load sim_000000")
    validation = {
        "status": "ready", "goal_counts": {name: len(rows)
                                           for name, rows in groups.items()},
        "relation_disjoint": True, "rule_directories": len(rules),
        "overlay_string_attributes": ["name", "zero"],
        "overlay_attribute_count": len(columns),
        "similarity_rule_load": {"rule": "sim_000000", "returncode": 0},
        "formal_train_started": False, "formal_run_started": False,
    }
    atomic_json(WORK / "prepare_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    check_memory()
    for path in (SOURCE_CSR, SOURCE_RULES, PROVENANCE, ROOT / "build/bin/gar_reason",
                 ROOT / "build/bin/kg_loader", ROOT / "build/bin/gar_train_policy"):
        if not path.exists():
            raise RuntimeError(f"required asset is missing: {path}")
    prepare_overlay()
    prepare_rules()
    prepare_goals()
    validate_prepare()


def require_prepare():
    validation = WORK / "prepare_validation.json"
    if not validation.exists() or read_yaml(validation).get("status") != "ready":
        raise RuntimeError("prepare has not completed; run --stage prepare first")
    validate_overlay()
    validate_rules_all()
    validate_goal_files()


def summary_metrics(summary):
    def integer(key):
        value = summary.get(key)
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def floating(key):
        value = summary.get(key)
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def boolean(key):
        value = summary.get(key)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() == "true"
        return None

    goal_derived = boolean("goal_derived")
    goal_hit = boolean("goal_hit")
    derived = integer("derived")
    if derived is None:
        derived = integer("derived_total")
    candidate_caps = integer("candidate_caps") or 0
    match_caps = sum(bool(rule.get("match_capped"))
                     for rule in summary.get("rules", []) if isinstance(rule, dict))
    budget_exhausted = boolean("budget_exhausted") is True
    cap_states = []
    if candidate_caps:
        cap_states.append("candidate_cap")
    if match_caps:
        cap_states.append("match_cap")
    if budget_exhausted:
        cap_states.append("budget_exhausted")
    fixpoint = boolean("fixpoint")
    stopped_early = boolean("stopped_early")
    if fixpoint is False and not stopped_early:
        cap_states.append("not_fixpoint")
    return {
        "goal_derived": goal_derived, "goal_hit": goal_hit,
        "termination": summary.get("termination"),
        "derived": derived, "evaluate_events": integer("evaluate_events"),
        "match_embeddings": integer("match_embeddings"),
        "embeddings_total": integer("embeddings_total"),
        "score_wall_ms": floating("score_wall_ms"),
        "selection_wall_ms": floating("selection_wall_ms"),
        "evaluation_wall_ms": floating("evaluation_wall_ms"),
        "execution_cost_ms": floating("execution_cost_ms"),
        "candidate_caps": candidate_caps, "match_cap_count": match_caps,
        "budget_exhausted": budget_exhausted, "capped": bool(cap_states),
        "cap_state": ",".join(cap_states) if cap_states else "none",
        "fixpoint": fixpoint, "stopped_early": stopped_early,
        "rounds": integer("rounds"),
    }


def blank_metrics():
    return {key: None for key in (
        "goal_derived", "goal_hit", "termination", "derived", "evaluate_events",
        "match_embeddings", "embeddings_total", "score_wall_ms", "selection_wall_ms",
        "evaluation_wall_ms", "execution_cost_ms", "fixpoint", "stopped_early", "rounds")}


def execute_run(command, run_dir, run_id, base, results_path, history,
                timeout, required_file=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.yaml"
    previous = history.get(run_id)
    current_hash = command_hash(command)
    same_command = previous and previous.get("command_sha256") == current_hash
    if same_command and previous.get("summary_present") \
            and previous.get("status") in ("ok", "timeout") and summary_path.exists():
        if not required_file or required_file.exists():
            print(f"skip {run_id}", flush=True)
            return previous

    stored_command = run_dir / "command.json"
    stored_hash = None
    if stored_command.exists():
        try:
            stored_hash = json.loads(stored_command.read_text()).get("command_sha256")
        except (json.JSONDecodeError, OSError):
            pass
    if summary_path.exists() and stored_hash == current_hash:
        try:
            summary = read_yaml(summary_path)
            if not isinstance(summary, dict):
                raise ValueError("summary is not a mapping")
            expected_goal = base.get("spec")
            if expected_goal and summary.get("mode") == "agent" \
                    and summary.get("goal") != expected_goal:
                raise ValueError("summary goal does not match the requested goal")
            wall_path = run_dir / "wall.txt"
            if wall_path.exists() and (not required_file or required_file.exists()):
                record = dict(base)
                record.update(blank_metrics())
                record.update(summary_metrics(summary))
                record.update({
                    "run_id": run_id, "run_dir": str(run_dir),
                    "summary_path": str(summary_path), "summary_present": True,
                    "returncode": None, "wall_seconds": float(wall_path.read_text()),
                    "status": "timeout" if record["termination"] == "timeout" else "ok",
                    "error": "recovered from summary; original returncode unavailable",
                    "recovered": True, "external_timeout": False,
                    "command": command, "command_sha256": current_hash,
                })
                append_jsonl(results_path, record)
                history[run_id] = record
                print(f"recovered {run_id}", flush=True)
                return record
        except Exception:
            pass

    command_record = {"command": command, "command_sha256": current_hash}
    atomic_json(stored_command, command_record)
    outcome = invoke(command, run_dir / "stdout.log", run_dir / "stderr.log",
                     timeout=timeout)
    atomic_text(run_dir / "wall.txt", f"{outcome['wall_seconds']:.6f}\n")
    record = dict(base)
    record.update(blank_metrics())
    record.update({
        "run_id": run_id, "run_dir": str(run_dir), "returncode": outcome["returncode"],
        "wall_seconds": outcome["wall_seconds"], "external_timeout": outcome["external_timeout"],
        "summary_path": str(summary_path), "summary_present": False,
        "status": "ok", "error": None, "recovered": False,
        "command": command, "command_sha256": command_hash(command),
        "candidate_caps": 0, "match_cap_count": 0, "budget_exhausted": False,
        "capped": False, "cap_state": "none",
    })
    summary = None
    if summary_path.exists():
        try:
            summary = read_yaml(summary_path)
            if not isinstance(summary, dict):
                raise ValueError("summary is not a mapping")
            expected_goal = base.get("spec")
            if expected_goal and summary.get("mode") == "agent" \
                    and summary.get("goal") != expected_goal:
                raise ValueError("summary goal does not match the requested goal")
            record.update(summary_metrics(summary))
            record["summary_present"] = True
        except Exception as error:
            record["error"] = f"invalid summary: {error}"
    if outcome["external_timeout"]:
        record["status"] = "timeout"
        record["error"] = "external timeout"
        record["capped"] = True
        record["cap_state"] = "external_timeout"
    elif outcome["returncode"] != 0:
        record["status"] = "error"
        record["error"] = f"returncode={outcome['returncode']}"
    elif not record["summary_present"]:
        record["status"] = "no_summary"
        record["error"] = record["error"] or "summary.yaml is missing"
    elif required_file and not required_file.exists():
        record["status"] = "no_trace"
        record["error"] = f"required trace is missing: {required_file}"
    elif record.get("termination") == "timeout":
        record["status"] = "timeout"
        record["error"] = "engine wall limit reached"
    append_jsonl(results_path, record)
    history[run_id] = record
    print(f"{run_id}: {record['status']} wall={record['wall_seconds']:.3f}s", flush=True)
    return record


def execute_safely(command, run_dir, run_id, base, results_path, history,
                   timeout, required_file=None):
    try:
        return execute_run(command, run_dir, run_id, base, results_path, history,
                           timeout, required_file)
    except LowMemoryError:
        raise
    except Exception as error:
        run_dir.mkdir(parents=True, exist_ok=True)
        record = dict(base)
        record.update(blank_metrics())
        record.update({
            "run_id": run_id, "run_dir": str(run_dir), "returncode": None,
            "wall_seconds": None, "external_timeout": False,
            "summary_path": str(run_dir / "summary.yaml"), "summary_present": False,
            "status": "error", "error": f"{type(error).__name__}: {error}",
            "recovered": False, "command": command,
            "command_sha256": command_hash(command), "candidate_caps": 0,
            "match_cap_count": 0, "budget_exhausted": False, "capped": False,
            "cap_state": "none",
        })
        atomic_json(run_dir / "status.json", record)
        append_jsonl(results_path, record)
        history[run_id] = record
        print(f"{run_id}: error recorded ({error}); continuing", flush=True)
        return record


def agent_command(goal, output, method, seed, wall_limit):
    direction = "hybrid" if method == "AdaDeduce" else "forward"
    policy = {"Random": "random", "Learned": "learned"}.get(method, "deterministic")
    scorer = "hdc" if method.startswith("HDC-DG") else "exact"
    hdc_dim = int(method.removeprefix("HDC-DG")) if scorer == "hdc" else 16
    command = [
        str(ROOT / "build/bin/gar_reason"), "--mode", "agent", "--engine", "cpu",
        "--search-direction", direction, "--policy", policy, "--scorer", scorer,
        "--csr", str(OVERLAY), "--rules", str(RULES_ALL),
        "--goal", goal["spec"], "--out", str(output), "--print", "0",
        "--budget", "1000000000", "--wall-limit", str(wall_limit),
        "--max-candidates-per-rule", "10000000", "--fair-interval", "0",
        "--batch-size", "1", "--star-order", "goal", "--policy-seed", str(seed),
        "--hdc-seed", "42", "--hdc-dim", str(hdc_dim),
    ]
    if method == "Learned":
        command += ["--relevance-model", str(MODEL)]
    if scorer == "hdc":
        command += ["--alpha", "1", "--beta", "1", "--lambda", "0"]
    elif method == "DG-only":
        command += ["--alpha", "1", "--beta", "0", "--lambda", "0"]
    return command


def trace_command(goal, output):
    return agent_command(goal, output, "Deterministic", 7, 120) + [
        "--policy-trace", str(output / "policy_trace.json"),
        "--policy-trace-negatives", "64",
    ]


def learned_available():
    status_path = WORK / "train_status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("state") == "learned_unavailable":
            return False
        if status.get("state") == "trained":
            return MODEL.is_file() and MODEL.stat().st_size > 0
    return MODEL.is_file() and MODEL.stat().st_size > 0


def mark_learned_unavailable(reason, details=None):
    atomic_json(WORK / "train_status.json", {
        "state": "learned_unavailable", "reason": reason,
        "model": str(MODEL), "details": details or {},
    })


def train(only_goals):
    require_prepare()
    goals = load_goals(WORK / "train_goals.tsv") + load_goals(
        WORK / "validation_goals.tsv")
    if only_goals:
        goals = [goal for goal in goals if goal["goal_id"] in only_goals]
    history = history_by_run(TRAIN_RESULTS)
    successful = []
    for goal in goals:
        output = WORK / "traces" / goal["goal_id"]
        run_id = f"train/{goal['goal_id']}"
        base = {"stage": "train", "goal_id": goal["goal_id"],
                "relation": goal["relation"], "teacher_rule": goal["teacher_rule"],
                "spec": goal["spec"], "method": "TrainTrace", "seed": 7}
        record = execute_safely(trace_command(goal, output), output, run_id, base,
                                TRAIN_RESULTS, history, timeout=180,
                                required_file=output / "policy_trace.json")
        if record["status"] == "ok" and (output / "policy_trace.json").exists():
            successful.append(goal["goal_id"])
    if learned_available():
        print(f"model already available: {MODEL}", flush=True)
        return
    if not successful:
        mark_learned_unavailable("no successful policy traces", {"requested_goals": len(goals)})
        print("learned_unavailable: no successful policy traces", flush=True)
        return
    command = [
        str(ROOT / "build/bin/gar_train_policy"), "--csr", str(OVERLAY),
        "--rules", str(RULES_ALL), "--traces", str(WORK / "traces"),
        "--test-goals", str(WORK / "test_goals.tsv"),
        "--validation-goals", str(WORK / "validation_goals.tsv"),
        "--out", str(MODEL), "--hdc-dim", "16", "--hdc-seed", "42",
        "--hidden", "32",
    ]
    atomic_json(WORK / "model_command.json",
                {"command": command, "successful_trace_goals": successful})
    outcome = invoke(command, WORK / "model_train.stdout.log",
                     WORK / "model_train.stderr.log")
    if outcome["returncode"] == 0 and MODEL.is_file() and MODEL.stat().st_size > 0:
        atomic_json(WORK / "train_status.json", {
            "state": "trained", "model": str(MODEL),
            "successful_trace_goals": successful,
            "returncode": outcome["returncode"],
            "wall_seconds": outcome["wall_seconds"],
        })
        print(f"trained model: {MODEL}", flush=True)
    else:
        mark_learned_unavailable("gar_train_policy failed", {
            "returncode": outcome["returncode"],
            "successful_trace_goals": successful,
            "stderr_log": str(WORK / "model_train.stderr.log"),
        })
        print("learned_unavailable: gar_train_policy failed; continuing without a model",
              flush=True)


def run_baseline(history):
    output = WORK / "baseline/chase"
    command = [
        str(ROOT / "build/bin/gar_reason"), "--mode", "chase", "--engine", "cpu",
        "--csr", str(OVERLAY), "--rules", str(RULES_ALL), "--out", str(output),
        "--threads", "16", "--max-rounds", "100",
        "--max-derivations", "1000000000", "--max-matches", "10000000",
        "--no-matches", "--print", "0",
    ]
    base = {"stage": "run", "goal_id": None, "relation": None, "teacher_rule": None,
            "spec": None, "method": "Baseline", "seed": None}
    return execute_safely(command, output, "baseline/chase", base, RESULTS, history,
                          timeout=1800)


def record_learned_na(goal, history):
    seed = 7
    run_id = f"test/{goal['goal_id']}/Learned/seed{seed}"
    output = WORK / "runs" / goal["goal_id"] / "Learned" / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    previous = history.get(run_id)
    if previous and previous.get("status") == "N/A":
        print(f"skip {run_id}: N/A (learned_unavailable)", flush=True)
        return
    record = {
        "stage": "run", "run_id": run_id, "run_dir": str(output),
        "goal_id": goal["goal_id"], "relation": goal["relation"],
        "teacher_rule": goal["teacher_rule"], "spec": goal["spec"],
        "method": "Learned", "seed": seed, "status": "N/A",
        "returncode": None, "wall_seconds": None, "external_timeout": False,
        "summary_path": str(output / "summary.yaml"), "summary_present": False,
        "error": "learned_unavailable", "recovered": False,
        "command": None, "command_sha256": None,
        "candidate_caps": 0, "match_cap_count": 0, "budget_exhausted": False,
        "capped": False, "cap_state": "none",
    }
    record.update(blank_metrics())
    atomic_json(output / "status.json", record)
    append_jsonl(RESULTS, record)
    history[run_id] = record
    print(f"{run_id}: N/A (learned_unavailable)", flush=True)


def run(methods, wall_limit, skip_baseline, only_goals):
    require_prepare()
    goals = load_goals(WORK / "test_goals.tsv")
    if only_goals:
        goals = [goal for goal in goals if goal["goal_id"] in only_goals]
        missing = only_goals - {goal["goal_id"] for goal in goals}
        if missing:
            raise RuntimeError(f"unknown test goal ids: {sorted(missing)}")
    history = history_by_run(RESULTS)
    similarity_sources = {row["source_rule"] for row in
                          json.loads((WORK / "rules_manifest.json").read_text())["variants"]}
    if "Baseline" in methods and not skip_baseline:
        run_baseline(history)
    for goal in goals:
        for method in methods:
            if method == "Baseline":
                continue
            if method == "Learned" and not learned_available():
                record_learned_na(goal, history)
                continue
            seeds = RANDOM_SEEDS if method == "Random" else (7,)
            for seed in seeds:
                output = WORK / "runs" / goal["goal_id"] / method / f"seed{seed}"
                run_id = f"test/{goal['goal_id']}/{method}/seed{seed}"
                base = {"stage": "run", "goal_id": goal["goal_id"],
                        "relation": goal["relation"],
                        "teacher_rule": goal["teacher_rule"], "spec": goal["spec"],
                        "similarity_teacher": goal["teacher_rule"] in similarity_sources,
                        "method": method, "seed": seed}
                if method == "DepOnly":
                    command = [
                        str(ROOT / "build/bin/gar_reason"), "--mode", "dep-only",
                        "--engine", "cpu", "--csr", str(OVERLAY),
                        "--rules", str(RULES_ALL), "--goal", goal["spec"],
                        "--out", str(output), "--print", "0",
                    ]
                else:
                    command = agent_command(goal, output, method, seed, wall_limit)
                execute_safely(command, output, run_id, base, RESULTS, history,
                               timeout=wall_limit + 60)


def closure_goal_hit(record):
    path = Path(record["run_dir"]) / "closure_edges.tsv"
    spec = record.get("spec")
    if not spec or not path.exists():
        return False
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3 and f"{fields[1]}({fields[0]},{fields[2]})" == spec:
                return True
    return False


def observation(record):
    hit = record.get("goal_derived")
    if hit is None:
        hit = record.get("goal_hit")
    if record.get("method") == "DepOnly":
        hit = closure_goal_hit(record) if record.get("fixpoint") else False
    row = {key: record.get(key) for key in METRICS}
    row.update({
        "goal_id": record["goal_id"], "relation": record.get("relation"),
        "teacher_rule": record.get("teacher_rule"),
        "family": "similarity_teacher" if record.get("similarity_teacher") else "other_teacher",
        "hit": bool(hit), "timeout": record.get("status") == "timeout",
        "capped": bool(record.get("capped")), "seed": record.get("seed"),
    })
    return row


def usable(record):
    return bool(record and (
        (record.get("summary_present") and record.get("status") in ("ok", "timeout")) or
        (record.get("status") == "timeout" and record.get("external_timeout"))))


def median_observation(records):
    rows = [observation(record) for record in records]
    result = {key: rows[0].get(key) for key in ("goal_id", "relation", "teacher_rule", "family")}
    result["hit"] = all(row["hit"] for row in rows)
    result["timeout"] = any(row["timeout"] for row in rows)
    result["capped"] = any(row["capped"] for row in rows)
    result["seed"] = "median(7,13,42)"
    for key in METRICS:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = statistics.median(values) if len(values) == len(rows) else None
    return result


def aggregate_rows(rows, expected_goals):
    covered = len(rows)
    result = {"goal_coverage": covered, "expected_goals": expected_goals,
              "hit_count": sum(row["hit"] for row in rows),
              "hit_rate": sum(row["hit"] for row in rows) / covered if covered else None,
              "timeout_count": sum(row["timeout"] for row in rows),
              "cap_count": sum(row["capped"] for row in rows)}
    for key in METRICS:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = {
            "median": statistics.median(values) if values else None,
            "sum": sum(values) if values else None,
            "observations": len(values),
        }
    return result


def baseline_report(record, goals):
    if not record:
        return {"status": "N/A", "complete_ground_truth": False,
                "wall_seconds": None, "returncode": None, "derived": None,
                "embeddings_total": None, "timeout": False, "capped": False,
                "cap_state": "none", "fixpoint": None, "goal_hits": 0,
                "goal_hit_ids": [], "hit_rate": None,
                "note": "shared full-graph closure has not run"}
    summary_path = Path(record["summary_path"])
    closure = summary_path.parent / "closure_edges.tsv"
    wanted = {goal["spec"]: goal["goal_id"] for goal in goals}
    found = {}
    if closure.exists():
        with closure.open(encoding="utf-8") as stream:
            for line in stream:
                if not line or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) >= 3:
                    spec = f"{fields[1]}({fields[0]},{fields[2]})"
                    if spec in wanted:
                        found[wanted[spec]] = spec
    complete = (record.get("returncode") == 0 and record.get("fixpoint") is True
                and not record.get("capped") and record.get("status") == "ok")
    return {
        "status": record["status"], "wall_seconds": record.get("wall_seconds"),
        "returncode": record.get("returncode"), "derived": record.get("derived"),
        "embeddings_total": record.get("embeddings_total"),
        "timeout": record.get("status") == "timeout", "capped": record.get("capped"),
        "cap_state": record.get("cap_state"), "fixpoint": record.get("fixpoint"),
        "complete_ground_truth": complete,
        "goal_hits": len(found), "goal_hit_ids": sorted(found),
        "hit_rate": len(found) / 50 if complete else None,
        "note": "shared full-graph closure; never summed with per-goal method wall",
    }


def fmt(value, digits=3):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report(methods, skip_baseline, only_goals):
    require_prepare()
    goals = load_goals(WORK / "test_goals.tsv")
    selected_goals = [goal for goal in goals if not only_goals or goal["goal_id"] in only_goals]
    similarity_sources = set()
    rules_manifest_path = WORK / "rules_manifest.json"
    if rules_manifest_path.exists():
        similarity_sources = {row["source_rule"]
                              for row in json.loads(rules_manifest_path.read_text())["variants"]}
    history = history_by_run(RESULTS)
    for record in history.values():
        record["similarity_teacher"] = record.get("teacher_rule") in similarity_sources
    observations = {method: [] for method in methods if method != "Baseline"}
    random_seed_observations = {seed: [] for seed in RANDOM_SEEDS}
    missing = {method: [] for method in observations}
    for goal in selected_goals:
        for method in observations:
            seeds = RANDOM_SEEDS if method == "Random" else (7,)
            records = [history.get(f"test/{goal['goal_id']}/{method}/seed{seed}")
                       for seed in seeds]
            if all(usable(record) for record in records):
                if method == "Random":
                    observations[method].append(median_observation(records))
                else:
                    observations[method].append(observation(records[0]))
            else:
                missing[method].append(goal["goal_id"])
            if method == "Random":
                for seed, record in zip(seeds, records):
                    if usable(record):
                        random_seed_observations[seed].append(observation(record))
    arms = {}
    for method, rows in observations.items():
        arm = aggregate_rows(rows, 50)
        arm["missing_goal_ids"] = missing[method]
        arm["status"] = "COMPLETE" if len(rows) == 50 else "INCOMPLETE"
        if method == "Learned" and not learned_available():
            arm["status"] = "N/A"
            arm["error"] = "learned_unavailable"
        if method == "Random":
            arm["aggregation"] = "per-goal median over seeds 7,13,42; hit requires all seeds"
        arm["similarity_teacher_strata"] = {
            family: aggregate_rows([row for row in rows if row["family"] == family], 50)
            for family in ("similarity_teacher", "other_teacher")
        }
        arms[method] = arm
    random_seeds = {str(seed): aggregate_rows(rows, 50)
                    for seed, rows in random_seed_observations.items()} if "Random" in methods else {}
    hdc_pairwise = {}
    if "DG-only" in observations:
        controls = {row["goal_id"]: row for row in observations["DG-only"]}
        for method in ("HDC-DG8", "HDC-DG16"):
            if method not in observations:
                continue
            paired = []
            for hdc in observations[method]:
                control = controls.get(hdc["goal_id"])
                if control is None:
                    continue
                wall_delta = hdc["wall_seconds"] - control["wall_seconds"]
                derived_delta = (hdc["derived"] - control["derived"]
                                 if hdc["derived"] is not None and control["derived"] is not None
                                 else None)
                paired.append({
                    "goal_id": hdc["goal_id"], "family": hdc["family"],
                    "hdc_hit": hdc["hit"], "control_hit": control["hit"],
                    "hdc_wall": hdc["wall_seconds"], "control_wall": control["wall_seconds"],
                    "wall_delta": wall_delta, "hdc_derived": hdc["derived"],
                    "control_derived": control["derived"], "derived_delta": derived_delta,
                })
            wall_deltas = [row["wall_delta"] for row in paired]
            derived_deltas = [row["derived_delta"] for row in paired
                              if row["derived_delta"] is not None]
            hdc_pairwise[method] = {
                "paired_goals": len(paired),
                "hdc_hits": sum(row["hdc_hit"] for row in paired),
                "control_hits": sum(row["control_hit"] for row in paired),
                "wall_win_count": sum(delta < 0 for delta in wall_deltas),
                "wall_loss_count": sum(delta > 0 for delta in wall_deltas),
                "wall_delta_median": statistics.median(wall_deltas) if wall_deltas else None,
                "wall_delta_sum": sum(wall_deltas),
                "derived_reduction_count": sum(delta < 0 for delta in derived_deltas),
                "derived_delta_median": (statistics.median(derived_deltas)
                                         if derived_deltas else None),
                "per_goal": sorted(paired, key=lambda row: row["wall_delta"], reverse=True),
            }
    repeat_path = WORK / "hdc_repeats/summary.json"
    repeat_summary = json.loads(repeat_path.read_text()) if repeat_path.exists() else None
    baseline = baseline_report(history.get("baseline/chase"), goals) \
        if "Baseline" in methods and not skip_baseline else {"status": "SKIPPED"}
    incomplete = any(arm["status"] != "COMPLETE" for arm in arms.values())
    if "Baseline" in methods and not skip_baseline and baseline["status"] not in ("ok", "timeout"):
        incomplete = True
    if only_goals:
        incomplete = True
    status = "INCOMPLETE" if incomplete else "COMPLETE"
    goal_rounds = sorted({int(goal["round"]) for goal in selected_goals})
    payload = {
        "status": status, "test_goal_count": 50,
        "reported_goal_ids": [goal["goal_id"] for goal in selected_goals],
        "goal_rounds": goal_rounds,
        "similarity_teacher_sources": sorted(similarity_sources),
        "methods": arms, "random_per_seed": random_seeds, "baseline": baseline,
        "hdc_pairwise_vs_dg_only": hdc_pairwise, "hdc_repeats": repeat_summary,
        "learned": {"status": "available" if learned_available() else "N/A",
                    "model": str(MODEL)},
        "notes": ["wall is external process wall including graph and rule loading",
                  "Random method aggregates per-goal medians; per-seed arms are separate",
                  "DepOnly hits are checked against materialized closure_edges.tsv",
                  "DepOnly external timeouts count as misses with measured wall",
                  "Baseline is one shared closure and is excluded from per-goal wall sums",
                  "a capped or timed-out Baseline is not complete ground truth",
                  "HDC repeat candidates are exploratory main-run wins, not a holdout"],
    }
    atomic_json(WORK / "summary.json", payload)

    lines = [f"# DBpedia Exp-1: {status}", ""]
    if status != "COMPLETE":
        lines += ["**INCOMPLETE: one or more methods do not have 50 usable test goals.**", ""]
    if "Learned" in arms and arms["Learned"]["status"] == "N/A":
        lines += ["**Learned: N/A (learned_unavailable). No substitute policy was run.**", ""]
    lines += [
        "All main methods use `rules_all` (607 source rules + 50 Jaccard variants).",
        "External wall includes graph/rule loading. Random median uses all three seeds per goal.",
        f"Goal provenance rounds: {goal_rounds}.",
    ]
    if goal_rounds == [1]:
        lines.append("All goals are round 1; this experiment has no round 2-4 deep-goal stratification.")
    lines += [
        "DepOnly hits come from `closure_edges.tsv`; its external timeouts count as misses.",
        "", "| Method | Status | Goals | Hit rate | Wall median s | Wall sum s | Derived sum | Evaluations sum | Score wall sum ms | Eval wall sum ms | Timeouts | Caps |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        if method == "Baseline":
            continue
        arm = arms[method]
        lines.append(
            f"| {method} | {arm['status']} | {arm['goal_coverage']}/50 | "
            f"{fmt(arm['hit_rate'])} | {fmt(arm['wall_seconds']['median'])} | "
            f"{fmt(arm['wall_seconds']['sum'])} | {fmt(arm['derived']['sum'])} | "
            f"{fmt(arm['evaluate_events']['sum'])} | {fmt(arm['score_wall_ms']['sum'])} | "
            f"{fmt(arm['evaluation_wall_ms']['sum'])} | "
            f"{arm['timeout_count']} | {arm['cap_count']} |")
    if "Random" in methods:
        lines += ["", "## Random per seed", "",
                  "| Seed | Goals | Hit rate | Wall median s | Wall sum s | Timeouts | Caps |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for seed, arm in random_seeds.items():
            lines.append(f"| {seed} | {arm['goal_coverage']}/50 | {fmt(arm['hit_rate'])} | "
                         f"{fmt(arm['wall_seconds']['median'])} | {fmt(arm['wall_seconds']['sum'])} | "
                         f"{arm['timeout_count']} | {arm['cap_count']} |")
    if hdc_pairwise:
        lines += ["", "## HDC paired with DG-only", "",
                  "Delta is HDC minus DG-only on the same goal. Negative wall delta favors HDC.",
                  "", "| Method | Goals | HDC hits | DG hits | Wall wins | Median delta s | Sum delta s | Derived reductions |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method, comparison in hdc_pairwise.items():
            lines.append(
                f"| {method} | {comparison['paired_goals']} | {comparison['hdc_hits']} | "
                f"{comparison['control_hits']} | {comparison['wall_win_count']} | "
                f"{fmt(comparison['wall_delta_median'])} | {fmt(comparison['wall_delta_sum'])} | "
                f"{comparison['derived_reduction_count']} |")
        lines += ["", "Worst main-run wall regressions per HDC method:", "",
                  "| Method | Goal | Family | DG wall s | HDC wall s | Delta s | Delta derived |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for method, comparison in hdc_pairwise.items():
            for row in comparison["per_goal"][:5]:
                lines.append(
                    f"| {method} | {row['goal_id']} | {row['family']} | "
                    f"{fmt(row['control_wall'])} | {fmt(row['hdc_wall'])} | "
                    f"{fmt(row['wall_delta'])} | {fmt(row['derived_delta'])} |")
    if repeat_summary:
        lines += ["", "## HDC multi-seed repeats", "",
                  f"Status: {repeat_summary['status']}; candidates: {repeat_summary['candidate_count']}; "
                  f"confirmed: {repeat_summary['confirmed_count']}/{repeat_summary['candidate_count']}.",
                  "Candidates are exploratory main-run wins, not an untouched holdout.",
                  "Confirmed denotes a negative median paired wall delta with all runs hitting; "
                  "it does not imply fewer derivations or a net benefit across all 50 goals.",
                  "Full paired results are in `hdc_repeats/summary.md` and `hdc_repeats/summary.json`."]
    lines += ["", "## Similarity teacher family", "",
              "A goal is in `similarity_teacher` when its provenance teacher rule sourced one of the 50 Jaccard variants.",
              "", "| Method | Family | Goals | Hits | Hit rate | Wall median s |",
              "|---|---|---:|---:|---:|---:|"]
    for method, arm in arms.items():
        for family, stratified in arm["similarity_teacher_strata"].items():
            lines.append(f"| {method} | {family} | {stratified['goal_coverage']} | "
                         f"{stratified['hit_count']} | {fmt(stratified['hit_rate'])} | "
                         f"{fmt(stratified['wall_seconds']['median'])} |")
    lines += ["", "## Baseline shared closure", "",
              "The Baseline row is one full-graph run. Its wall is never a per-goal sum.", "",
              "| Status | Complete GT | Wall s | Derived | Embeddings | Goal hits | Cap state |",
              "|---|---|---:|---:|---:|---:|---|"]
    if baseline.get("status") == "SKIPPED":
        lines.append("| SKIPPED | N/A | N/A | N/A | N/A | N/A | N/A |")
    else:
        lines.append(f"| {baseline['status']} | {baseline['complete_ground_truth']} | "
                     f"{fmt(baseline['wall_seconds'])} | {fmt(baseline['derived'])} | "
                     f"{fmt(baseline['embeddings_total'])} | {baseline['goal_hits']}/50 | "
                     f"{baseline['cap_state']} |")
        if not baseline["complete_ground_truth"]:
            lines += ["", "**Baseline is not complete ground truth because it timed out, failed, or hit a cap.**"]
    lines += ["", "Raw attempts are in `results.jsonl`; training attempts are in `train_results.jsonl`.", ""]
    atomic_text(WORK / "summary.md", "\n".join(lines))
    print(f"wrote {WORK / 'summary.json'} and {WORK / 'summary.md'}: {status}", flush=True)


def parse_methods(value):
    methods = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown methods: {sorted(unknown)}")
    if not methods:
        raise argparse.ArgumentTypeError("at least one method is required")
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "train", "run", "report"),
                        default="all")
    parser.add_argument("--wall-limit", type=float, default=600)
    parser.add_argument("--methods", type=parse_methods, default=METHODS,
                        help="comma-separated method names")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--only-goals", default=None,
                        help="comma-separated goal ids for a small resumable check")
    args = parser.parse_args()
    if args.wall_limit <= 0:
        parser.error("--wall-limit must be positive")
    only_goals = ({item.strip() for item in args.only_goals.split(",") if item.strip()}
                  if args.only_goals else None)
    if args.stage in ("all", "prepare"):
        prepare()
    if args.stage in ("all", "train"):
        train(only_goals)
    if args.stage in ("all", "run"):
        run(args.methods, args.wall_limit, args.skip_baseline, only_goals)
    if args.stage in ("all", "report"):
        report(args.methods, args.skip_baseline, only_goals)


if __name__ == "__main__":
    try:
        main()
    except LowMemoryError as error:
        print(f"STOP: {error}", file=sys.stderr, flush=True)
        sys.exit(3)
