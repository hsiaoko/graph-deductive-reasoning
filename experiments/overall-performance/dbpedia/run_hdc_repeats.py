#!/usr/bin/env python3
"""Repeat exploratory HDC wins against paired DG-only controls."""

import json
import statistics

import run_exp1 as exp

WORK = exp.WORK / "hdc_repeats"
RESULTS = WORK / "results.jsonl"
SEEDS = (42, 43, 44, 45, 46)
HDC_METHODS = ("HDC-DG8", "HDC-DG16")


def hit(record):
    return bool(record and record.get("goal_derived"))


def with_hdc_seed(command, seed):
    updated = list(command)
    index = updated.index("--hdc-seed")
    updated[index + 1] = str(seed)
    return updated


def select_candidates(history, goals):
    candidates = []
    for method in HDC_METHODS:
        rows = []
        for goal in goals:
            goal_id = goal["goal_id"]
            hdc = history.get(f"test/{goal_id}/{method}/seed7")
            control = history.get(f"test/{goal_id}/DG-only/seed7")
            if not hit(hdc) or not hit(control):
                continue
            rows.append({
                "goal_id": goal_id,
                "relation": goal["relation"],
                "spec": goal["spec"],
                "method": method,
                "main_hdc_wall": hdc["wall_seconds"],
                "main_control_wall": control["wall_seconds"],
                "main_hdc_derived": hdc.get("derived"),
                "main_control_derived": control.get("derived"),
                "main_wall_delta": hdc["wall_seconds"] - control["wall_seconds"],
            })
        rows = [row for row in rows if row["main_wall_delta"] < 0]
        rows.sort(key=lambda row: row["main_wall_delta"])
        candidates.extend(rows[:3])
    return candidates


def run_candidates(candidates):
    WORK.mkdir(parents=True, exist_ok=True)
    history = exp.history_by_run(RESULTS)
    for candidate in candidates:
        goal_id = candidate["goal_id"]
        for seed in SEEDS:
            methods = (("DG-only", candidate["method"]) if seed % 2 == 0 else
                       (candidate["method"], "DG-only"))
            for method in methods:
                output = WORK / goal_id / method / f"seed{seed}"
                run_id = f"repeat/{goal_id}/{method}/seed{seed}"
                command = with_hdc_seed(
                    exp.agent_command(candidate, output, method, 7, 600), seed)
                base = {
                    "stage": "hdc_repeat", "goal_id": goal_id,
                    "relation": candidate["relation"], "teacher_rule": None,
                    "spec": candidate["spec"], "method": method, "seed": seed,
                    "selected_for": candidate["method"],
                    "main_wall_delta": candidate["main_wall_delta"],
                }
                exp.execute_safely(command, output, run_id, base, RESULTS, history,
                                   timeout=660)


def summarize(candidates):
    history = exp.history_by_run(RESULTS)
    comparisons = []
    for candidate in candidates:
        goal_id = candidate["goal_id"]
        method = candidate["method"]
        hdc = [history.get(f"repeat/{goal_id}/{method}/seed{seed}") for seed in SEEDS]
        control = [history.get(f"repeat/{goal_id}/DG-only/seed{seed}") for seed in SEEDS]
        complete = all(exp.usable(record) for record in hdc + control)
        row = dict(candidate)
        row.update({"complete": complete, "repeat_count": sum(exp.usable(r) for r in hdc)})
        if complete:
            hdc_walls = [record["wall_seconds"] for record in hdc]
            control_walls = [record["wall_seconds"] for record in control]
            hdc_derived = [record["derived"] for record in hdc
                           if record.get("derived") is not None]
            control_derived = [record["derived"] for record in control
                               if record.get("derived") is not None]
            row.update({
                "hdc_hits": sum(hit(record) for record in hdc),
                "control_hits": sum(hit(record) for record in control),
                "hdc_wall_median": statistics.median(hdc_walls),
                "control_wall_median": statistics.median(control_walls),
                "paired_wall_win_count": sum(h < c for h, c in zip(hdc_walls, control_walls)),
                "repeat_wall_delta_median": statistics.median(
                    h - c for h, c in zip(hdc_walls, control_walls)),
                "hdc_derived_median": statistics.median(hdc_derived) if hdc_derived else None,
                "control_derived_median": (statistics.median(control_derived)
                                           if control_derived else None),
            })
            row["confirmed"] = (row["hdc_hits"] == len(SEEDS) and
                                row["control_hits"] == len(SEEDS) and
                                row["repeat_wall_delta_median"] < 0)
        else:
            row["confirmed"] = False
        comparisons.append(row)
    payload = {
        "status": "COMPLETE" if all(row["complete"] for row in comparisons) else "INCOMPLETE",
        "selection": "top three main-run HDC hits faster than DG-only per dimension",
        "seeds": list(SEEDS),
        "paired_by_seed": True,
        "exploratory_not_holdout": True,
        "candidate_count": len(candidates),
        "confirmed_count": sum(row["confirmed"] for row in comparisons),
        "comparisons": comparisons,
    }
    if not candidates:
        payload["status"] = "NO_MAIN_POSITIVE"
    exp.atomic_json(WORK / "summary.json", payload)
    lines = [
        f"# DBpedia HDC repeats: {payload['status']}", "",
        "Candidates are exploratory main-run wins, not an untouched holdout.",
        "Each HDC run is paired with DG-only using the same repetition seed.",
        "`Confirmed` means all paired runs hit and the median paired wall delta is negative.",
        "It does not imply fewer derivations or a net benefit across the full test set.", "",
        "| Goal | Method | Main delta s | Repeat paired delta s | HDC hits | Control hits | HDC median s | Control median s | HDC derived median | Control derived median | Paired wins | Confirmed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in comparisons:
        lines.append(
            f"| {row['goal_id']} | {row['method']} | {exp.fmt(row['main_wall_delta'])} | "
            f"{exp.fmt(row.get('repeat_wall_delta_median'))} | "
            f"{row.get('hdc_hits', 'N/A')}/{len(SEEDS)} | "
            f"{row.get('control_hits', 'N/A')}/{len(SEEDS)} | "
            f"{exp.fmt(row.get('hdc_wall_median'))} | "
            f"{exp.fmt(row.get('control_wall_median'))} | "
            f"{exp.fmt(row.get('hdc_derived_median'))} | "
            f"{exp.fmt(row.get('control_derived_median'))} | "
            f"{row.get('paired_wall_win_count', 'N/A')}/{len(SEEDS)} | "
            f"{row['confirmed']} |")
    if not comparisons:
        lines += ["", "No main-run HDC hit was faster than its DG-only control."]
    exp.atomic_text(WORK / "summary.md", "\n".join(lines) + "\n")
    return payload


def main():
    exp.require_prepare()
    goals = exp.load_goals(exp.WORK / "test_goals.tsv")
    history = exp.history_by_run(exp.RESULTS)
    missing = [goal["goal_id"] for goal in goals
               if not exp.usable(history.get(f"test/{goal['goal_id']}/DG-only/seed7"))]
    if missing:
        raise RuntimeError(f"DG-only main runs are incomplete: {missing}")
    candidates = select_candidates(history, goals)
    exp.atomic_json(WORK / "selection.json", {"candidates": candidates, "seeds": SEEDS})
    run_candidates(candidates)
    payload = summarize(candidates)
    print(json.dumps({key: value for key, value in payload.items() if key != "comparisons"},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
