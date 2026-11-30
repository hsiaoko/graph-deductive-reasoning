#!/usr/bin/env python3
"""DBLP (SNAP com-dblp collaboration graph) method evaluation.

50 derived goals stratified by closure round; Chase reference is the full
closure run separately. Methods: Deterministic / Random / AdaDeduce(hybrid) /
DepOnly. Learned omitted (no trained DBLP model). Seed-invariant methods use
seed 7; Random uses 3-seed median. Dedup-per-goal wall summed across goals.
"""
import argparse, csv, json, random, statistics, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CSR = "/ssd_data/zhuxk/graphs/KG/dblp/immutable_csr"
RULES = "/ssd_data/zhuxk/graphs/KG/dblp/rules"
CLOSURE = Path("/ssd_data/zhuxk/graphs/KG/dblp/chase/closure_edges.tsv")
WORK = Path(__file__).resolve().parent / "work"
QUOTA = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 1, 7: 1}


def ys(p):
    d = {}
    for l in p.read_text().splitlines():
        if l and not l[0].isspace() and ":" in l:
            k, v = l.split(":", 1); d[k.strip()] = v.strip()
    return d


def flags(method):
    if method == "DepOnly":
        return ["--mode", "dep-only"]
    if method == "Deterministic":
        return ["--mode", "agent", "--search-direction", "forward", "--policy",
                "deterministic", "--star-order", "goal", "--scorer", "exact"]
    if method == "Random":
        return ["--mode", "agent", "--search-direction", "forward", "--policy",
                "random", "--star-order", "goal", "--scorer", "exact"]
    if method == "AdaDeduce":
        return ["--mode", "agent", "--search-direction", "hybrid", "--policy",
                "deterministic", "--star-order", "goal", "--scorer", "exact"]
    raise ValueError(method)


def sample_goals():
    gt = WORK / "test_goals.tsv"
    if gt.exists():
        return list(csv.DictReader(gt.open(), delimiter="\t"))
    by_round = {}
    for l in CLOSURE.open():
        if l.startswith("#"):
            continue
        f = l.rstrip("\n").split("\t")
        if len(f) >= 5:
            by_round.setdefault(int(f[3]), []).append((f[0], f[1], f[2]))
    rng = random.Random(20261126)
    goals = []
    for rnd, quota in QUOTA.items():
        pool = by_round.get(rnd, [])
        rng.shuffle(pool)
        for s, r, d in pool[:quota]:
            goals.append({"round": str(rnd), "relation": r, "src": s, "dst": d,
                          "spec": f"{r}({s},{d})"})
    WORK.mkdir(parents=True, exist_ok=True)
    with gt.open("w") as f:
        w = csv.DictWriter(f, delimiter="\t",
                           fieldnames=["goal_id", "round", "relation", "src",
                                       "dst", "spec"])
        w.writeheader()
        for i, g in enumerate(goals):
            w.writerow({"goal_id": f"g{i:03d}", **g})
    return list(csv.DictReader(gt.open(), delimiter="\t"))


def run_goal(spec, out, method, seed, wall):
    out.mkdir(parents=True, exist_ok=True)
    sp, wp = out / "summary.yaml", out / "wall.txt"
    if not sp.exists():
        cmd = ["./build/bin/gar_reason"] + flags(method) + [
            "--engine", "cpu", "--csr", CSR, "--rules", RULES, "--goal", spec,
            "--out", str(out), "--print", "0", "--budget", "1000000000",
            "--wall-limit", str(wall), "--max-candidates-per-rule", "10000000",
            "--hdc-dim", "128", "--policy-seed", str(seed), "--fair-interval", "0"]
        t0 = time.time()
        subprocess.run(cmd, cwd=ROOT, capture_output=True)
        wp.write_text(f"{(time.time() - t0) * 1000:.1f}")
    if not sp.exists():
        return None
    d = ys(sp)
    derived = d.get("derived_total", d.get("derived", "0"))
    hit = d.get("goal_derived", d.get("goal_hit", "false"))
    w = float(d["execution_cost_ms"]) if "execution_cost_ms" in d else (
        float(wp.read_text()) if wp.exists() else 0.0)
    return {"derived": derived, "goal_derived": hit, "execution_cost_ms": w}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7")
    ap.add_argument("--methods", default="DepOnly,Deterministic,Random,AdaDeduce")
    ap.add_argument("--wall-limit", type=int, default=600)
    args = ap.parse_args()
    goals = sample_goals()
    methods = args.methods.split(",")
    acc = {m: {} for m in methods}
    for g in goals:
        for m in methods:
            seeds = [7, 13, 42] if m == "Random" else [int(args.seeds.split(",")[0])]
            dv, wv, hv = [], [], []
            first = None
            for s in seeds:
                if m == "DepOnly" and first is not None:
                    r = first
                else:
                    r = run_goal(g["spec"], WORK / "runs" / g["goal_id"] / m / f"s{s}",
                                 m, s, args.wall_limit)
                    if m == "DepOnly":
                        first = r
                if r:
                    dv.append(int(r["derived"]))
                    wv.append(float(r["execution_cost_ms"]) / 1000)
                    hv.append(r["goal_derived"] == "true")
            if len(dv) != len(seeds):
                continue
            a = acc[m].setdefault(g["round"], {"d": 0, "w": 0, "hit": 0, "n": 0})
            a["d"] += statistics.median(dv); a["w"] += statistics.median(wv)
            a["hit"] += all(hv); a["n"] += 1
        print(f"  {g['goal_id']} round{g['round']} done", flush=True)
    chase = ys(Path("/ssd_data/zhuxk/graphs/KG/dblp/chase/summary.yaml"))
    summary = {"chase": {"derived": int(chase.get("derived_total", 0)),
                         "note": "single full closure (capped), 9 rounds"},
               "methods": {}}
    print(f"\n{'method':14s} {'round':>6s} {'n':>3s} {'derived':>12s} {'wall_s':>9s} {'hit':>6s}")
    for m in methods:
        tot = {"d": 0, "w": 0, "hit": 0, "n": 0}
        for rnd in sorted(acc[m]):
            a = acc[m][rnd]
            for k in tot:
                tot[k] += a[k]
            print(f"{m:14s} {rnd:>6s} {a['n']:3d} {a['d']:12d} {a['w']:9.2f} {a['hit']}/{a['n']}")
        summary["methods"][m] = {"total": tot, "per_round": acc[m]}
        print(f"{m:14s} {'TOTAL':>6s} {tot['n']:3d} {tot['d']:12d} {tot['w']:9.2f} {tot['hit']}/{tot['n']}\n")
    (WORK / "summary_eval.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()