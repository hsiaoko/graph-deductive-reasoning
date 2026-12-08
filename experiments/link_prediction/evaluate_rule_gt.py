#!/usr/bin/env python3
"""Evaluate fixed rule-GT goals with per-query full-entity ranks and latency."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baselines.path_reasoning.engine import resolve_device
from baselines.path_reasoning.graph import KnowledgeGraph
from baselines.path_reasoning.models import build_model


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def metrics(ranks):
    return {
        "mr": sum(ranks) / len(ranks),
        "mrr": sum(1.0 / rank for rank in ranks) / len(ranks),
        "hits@1": sum(rank <= 1 for rank in ranks) / len(ranks),
        "hits@3": sum(rank <= 3 for rank in ranks) / len(ranks),
        "hits@10": sum(rank <= 10 for rank in ranks) / len(ranks),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    saved = torch.load(args.checkpoint, map_location=device, weights_only=False)
    graph = KnowledgeGraph.from_directory(str(args.data))
    if graph.entity_to_id != saved["entity_to_id"] or \
            graph.relation_to_id != saved["relation_to_id"]:
        raise RuntimeError("checkpoint vocabulary does not match input data")
    model = build_model(saved["model_name"], saved["model_config"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    tensors = graph.graph(device)
    known = graph.known_targets()
    with (args.data / "test_goals.tsv").open() as stream:
        goals = list(csv.DictReader(stream, delimiter="\t"))
    if len(goals) != 50 or len(graph.test) != 50:
        raise RuntimeError("formal evaluation requires exactly 50 goals")
    ranks = []
    query_walls = []
    rows = []
    synchronize(device)
    started = time.monotonic()
    for index, triple in enumerate(graph.test.tolist()):
        h, r, t = triple
        goal = goals[index]
        expected = (graph.entity_id(goal["head"]), graph.relation_id(goal["relation"]),
                    graph.entity_id(goal["tail"]))
        if tuple(triple) != expected:
            raise RuntimeError(f"test goal order mismatch at {index}")
        for direction in ("tail", "head"):
            source, relation, target = ((h, r, t) if direction == "tail" else
                                        (t, r + graph.num_base_relations, h))
            synchronize(device)
            query_started = time.monotonic()
            scores = model(tensors, torch.tensor([source], device=device),
                           torch.tensor([relation], device=device))[0]
            target_score = scores[target].clone()
            filtered = known.get((source, relation), set())
            if filtered:
                scores[list(filtered)] = -torch.inf
            scores[target] = -torch.inf
            rank = int((scores >= target_score).sum()) + 1
            synchronize(device)
            query_wall = time.monotonic() - query_started
            ranks.append(rank)
            query_walls.append(query_wall)
            rows.append({
                "goal_id": goal["goal_id"], "round": goal["round"],
                "similarity_teacher": goal["similarity_teacher"],
                "direction": direction, "head": h, "relation": relation,
                "target": target, "target_score": float(target_score),
                "rank": rank, "query_wall_sec": query_wall,
            })
    synchronize(device)
    kernel_wall = time.monotonic() - started
    with (args.out / "predictions.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "label_semantics": "teacher agreement, not independent real-world accuracy",
        "model": saved["model_name"], "checkpoint": str(args.checkpoint.resolve()),
        "data": str(args.data.resolve()), "device": str(device),
        "goals": len(goals), "queries": len(ranks),
        "kernel_eval_wall_sec": kernel_wall,
        "query_wall_sec_sum": sum(query_walls),
        "query_wall_sec_median": sorted(query_walls)[len(query_walls) // 2],
        "query_wall_sec_max": max(query_walls),
        "peak_gpu_memory_bytes": (int(torch.cuda.max_memory_allocated(device))
                                  if device.type == "cuda" else None),
        **metrics(ranks),
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
