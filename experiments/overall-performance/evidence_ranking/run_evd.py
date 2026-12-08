#!/usr/bin/env python3
"""Evidence-ranking experiment (paper Exp-2c): exact vs HDC vs no-evidence.

All arms use deterministic forward search, goal-cone filtering, goal star order,
and zero residual-cost weight. Exact and HDC rank by DG relevance plus evidence;
the paper's No-evidence/GoalChase arm uses NullScorer and fixed candidate order.
End-to-end runs are uninstrumented. A separate Exact probe captures paired
scores without contaminating the reported runtime.
"""
import argparse, csv, json, math, random, statistics, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BIN = ROOT / "build/bin/gar_reason"
DATASETS = {
    "finreflectkg": {
        "csr": "/ssd_data/zhuxk/graphs/KG/finreflectkg/immutable_csr",
        "rules": "/ssd_data/zhuxk/graphs/KG/finreflectkg/rules",
        "closure": "/tmp/fin_chase/closure_edges.tsv",
    },
    "dbpedia": {
        "csr": str(ROOT / ".work_hdcv/dbpedia_exp1/csr"),
        "rules": str(ROOT / ".work_hdcv/dbpedia_exp1/rules_all"),
        "goals": str(ROOT / ".work_hdcv/dbpedia_exp1/test_goals.tsv"),
    },
    "biokg": {
        "csr": "/ssd_data/zhuxk/graphs/KG/ogbl-biokg/immutable_csr",
        "rules": str(ROOT / ".work_hdcv/biokg_hdc_pool/rules"),
        "closure": str(ROOT / ".work_hdcv/biokg_hdc_pool/chase/closure_edges.tsv"),
    },
    "dblp": {
        "csr": "/ssd_data/zhuxk/graphs/KG/dblp/immutable_csr",
        "rules": "/ssd_data/zhuxk/graphs/KG/dblp/rules",
        "closure": "/ssd_data/zhuxk/graphs/KG/dblp/chase/closure_edges.tsv",
    },
    "synth_depth32": {
        "csr": "/ssd_data/zhuxk/graphs/KG/synth_depth32_small/immutable_csr",
        "rules": "/ssd_data/zhuxk/graphs/KG/synth_depth32_small/rules/core24",
        "goals": "/ssd_data/zhuxk/graphs/KG/synth_depth32_small/goals/test.tsv",
        "family": "forward",
    },
    "dbpedia_deep": {
        "csr": str(ROOT / ".work_hdcv/dbpedia_exp1/csr"),
        "rules": str(ROOT / ".work_hdcv/dbpedia_exp1/rules_all"),
        "goals": str(ROOT / "experiments/overall-performance/evidence_ranking/dbpedia_deep_goals.tsv"),
        "family": "colour",
    },
    "dbpedia_colour_sim": {
        "csr": str(ROOT / ".work_hdcv/dbpedia_exp1/csr"),
        "rules": str(ROOT / "experiments/overall-performance/evidence_ranking/colour_sim_rules"),
        "goals": str(ROOT / "experiments/overall-performance/evidence_ranking/dbpedia_deep_goals.tsv"),
        "family": "colour",
    },
    "dbpedia_colour_sim4": {
        "csr": str(ROOT / ".work_hdcv/dbpedia_exp1/csr"),
        "rules": str(ROOT / "experiments/overall-performance/evidence_ranking/colour_sim4_rules"),
        "goals": str(ROOT / "experiments/overall-performance/evidence_ranking/dbpedia_deep_goals.tsv"),
        "family": "colour",
    },
    "dbpedia_colour_sim16": {
        "csr": str(ROOT / ".work_hdcv/dbpedia_exp1/csr"),
        "rules": str(ROOT / "experiments/overall-performance/evidence_ranking/colour_sim16_rules"),
        "goals": str(ROOT / "experiments/overall-performance/evidence_ranking/dbpedia_deep_goals.tsv"),
        "family": "colour",
    },
    "dbpedia_colour_selective02": {
        "csr": str(ROOT / ".work_hdcv/dbpedia_exp1/csr"),
        "rules": str(ROOT / "experiments/overall-performance/evidence_ranking/colour_selective02_rules"),
        "closure": str(ROOT / "experiments/overall-performance/evidence_ranking/colour_selective02_chase/closure_edges.tsv"),
    },
    "dbpedia_colour_selective04": {
        "csr": str(ROOT / ".work_hdcv/dbpedia_exp1/csr"),
        "rules": str(ROOT / "experiments/overall-performance/evidence_ranking/colour_selective04_rules"),
        "closure": str(ROOT / "experiments/overall-performance/evidence_ranking/colour_selective04_chase/closure_edges.tsv"),
    },
}


def ys(p):
    d = {}
    for l in p.read_text().splitlines():
        if l and not l[0].isspace() and ":" in l:
            k, v = l.split(":", 1); d[k.strip()] = v.strip()
    return d


def sample_goals(ds, n_per_round, seed, rounds=None):
    by_round = {}
    if "goals" in ds:
        for row in csv.DictReader(Path(ds["goals"]).open(), delimiter="\t"):
            if "family" in ds and row["family"] != ds["family"]:
                continue
            spec = row.get("spec") or f"{row['relation']}({row['src']},{row['dst']})"
            by_round.setdefault(int(row["round"]), []).append(spec)
    else:
        for l in Path(ds["closure"]).open():
            if l.startswith("#"):
                continue
            f = l.rstrip("\n").split("\t")
            if len(f) >= 5:
                by_round.setdefault(int(f[3]), []).append(f"{f[1]}({f[0]},{f[2]})")
    rng = random.Random(seed)
    goals = []
    for rnd in sorted(by_round):
        if rounds is not None and rnd not in rounds:
            continue
        pool = by_round[rnd]
        rng.shuffle(pool)
        for spec in pool[:n_per_round]:
            goals.append({"round": rnd, "spec": spec})
    return goals


def run_arm(ds, spec, out, scorer, beta, cost_weight, diversity_weight=0.0,
            branch_weight=0.0, hdc_dim=128, probe=False, probe_node=False):
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.yaml"
    stderr_path = out / "stderr.log"
    required = {"derived", "execution_cost_ms", "goal_derived", "score_wall_ms"}
    if summary_path.exists() and (not probe or stderr_path.exists()):
        cached = ys(summary_path)
        if (required <= cached.keys() and cached.get("scorer") == scorer and
                float(cached.get("diversity_weight", 0.0)) == diversity_weight and
                float(cached.get("branch_weight", 0.0)) == branch_weight and
                int(cached.get("hdc_dim", 128)) == hdc_dim):
            return cached, stderr_path.read_text() if probe else ""
    cmd = [str(BIN), "--mode", "agent", "--search-direction", "forward",
           "--policy", "deterministic", "--star-order", "goal",
           "--scorer", scorer, "--beta", str(beta),
           "--lambda", str(cost_weight),
           "--diversity-weight", str(diversity_weight),
           "--branch-weight", str(branch_weight),
           "--engine", "cpu", "--csr", ds["csr"], "--rules", ds["rules"],
           "--goal", spec, "--out", str(out), "--print", "0",
           "--budget", "1000000000", "--wall-limit", "300",
           "--max-candidates-per-rule", "10000000", "--hdc-dim", str(hdc_dim),
           "--policy-seed", "7", "--fair-interval", "0"]
    import os
    env = dict(os.environ)
    if probe:
        env["GAR_EVD_PROBE"] = "node" if probe_node else "1"
    err = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    stderr_path.write_text(err.stderr)
    if err.returncode != 0:
        raise RuntimeError(f"gar_reason failed for {out}: {err.stderr}")
    s = ys(summary_path) if summary_path.exists() else {}
    if not required <= s.keys():
        raise RuntimeError(f"gar_reason wrote an incomplete summary for {out}")
    return s, err.stderr


def spearman(xs, ys_):
    n = len(xs)
    if n < 3:
        return None
    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys_)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="finreflectkg")
    ap.add_argument("--per-round", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--rounds", help="Comma-separated chase rounds; default: all")
    ap.add_argument("--work-name", help="Output directory name below the experiment")
    ap.add_argument("--hdc-scorer", default="hdc",
                    choices=["hdc", "hdc-node", "hdc-bit"])
    ap.add_argument("--diversity-weight", type=float, default=0.0)
    ap.add_argument("--branch-weight", type=float, default=0.0)
    ap.add_argument("--hdc-dim", type=int, default=128)
    args = ap.parse_args()
    ds = DATASETS[args.dataset]
    rounds = ({int(value) for value in args.rounds.split(",")}
              if args.rounds else None)
    work_name = args.work_name or f"work_{args.dataset}_evidence_only"
    work = Path(__file__).resolve().parent / work_name
    work.mkdir(parents=True, exist_ok=True)
    goals = sample_goals(ds, args.per_round, args.seed, rounds)
    if not goals:
        raise ValueError("The selected rounds contain no goals")
    print(f"{args.dataset}: {len(goals)} goals", flush=True)
    arms = {"exact": ("exact", 1, 0), "hdc": (args.hdc_scorer, 1, 0),
            "no_evd": ("null", 0, 0)}
    results = []
    all_exact_ns, all_hdc_ns, spearmans = [], [], []
    for gi, g in enumerate(goals):
        rec = {"round": g["round"], "spec": g["spec"]}
        for name, (scorer, beta, cost_weight) in arms.items():
            diversity = 0.0 if name == "no_evd" else args.diversity_weight
            branch = 0.0 if name == "no_evd" else args.branch_weight
            s, _ = run_arm(ds, g["spec"], work / f"g{gi:02d}_{name}",
                           scorer, beta, cost_weight, diversity, branch,
                           hdc_dim=args.hdc_dim)
            rec[name] = {"derived": int(s["derived"]),
                         "time_ms": float(s["execution_cost_ms"]),
                         "hit": s["goal_derived"] == "true",
                         "score_wall_ms": float(s["score_wall_ms"])}
        _, err = run_arm(ds, g["spec"], work / f"g{gi:02d}_probe",
                         "exact", 1, 0, args.diversity_weight,
                         args.branch_weight, hdc_dim=args.hdc_dim, probe=True,
                         probe_node=args.hdc_scorer == "hdc-node")
        ex, hd, ens, hns = [], [], [], []
        for line in err.splitlines():
            if line.startswith("[evd-probe]"):
                fields = line.split("\t")
                ex.append(float(fields[2])); hd.append(float(fields[3]))
                ens.append(int(fields[4])); hns.append(int(fields[5]))
        sp = spearman(ex, hd)
        if sp is not None:
            spearmans.append(sp)
        all_exact_ns.extend(ens); all_hdc_ns.extend(hns)
        rec["spearman"] = sp
        rec["n_candidates"] = len(ex)
        results.append(rec)
        print(f"  g{gi:02d} round{g['round']} exact={rec['exact']['derived']} "
              f"hdc={rec['hdc']['derived']} no_evd={rec['no_evd']['derived']} "
              f"sp={rec.get('spearman')}", flush=True)
    summary = {
        "dataset": args.dataset, "n_goals": len(goals),
        "panel": {"per_round": args.per_round, "seed": args.seed,
                  "rounds": sorted(rounds) if rounds is not None else None},
        "score_config": {"alpha": 1, "cost_weight": 0,
                         "diversity_weight": args.diversity_weight,
                         "branch_weight": args.branch_weight,
                         "hdc_dim": args.hdc_dim,
                         "scorers": {"exact": "exact", "hdc": args.hdc_scorer,
                                     "no_evd": "null"},
                         "evidence_beta": {"exact": 1, "hdc": 1, "no_evd": 0}},
        "spearman_mean": statistics.mean(spearmans) if spearmans else None,
        "spearman_median": statistics.median(spearmans) if spearmans else None,
        "overhead_exact_ns_mean": statistics.mean(all_exact_ns) if all_exact_ns else None,
        "overhead_hdc_ns_mean": statistics.mean(all_hdc_ns) if all_hdc_ns else None,
        "total_derived": {a: sum(r[a]["derived"] for r in results) for a in arms},
        "total_time_ms": {a: sum(r[a]["time_ms"] for r in results) for a in arms},
        "hit": {a: sum(r[a]["hit"] for r in results) for a in arms},
        "per_goal": results,
    }
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== {args.dataset} SUMMARY ===")
    print(f"Spearman mean={summary['spearman_mean']} median={summary['spearman_median']}")
    print(f"overhead exact={summary['overhead_exact_ns_mean']}ns hdc={summary['overhead_hdc_ns_mean']}ns")
    print(f"derived {summary['total_derived']}")
    print(f"time_ms {summary['total_time_ms']}")
    print(f"hit {summary['hit']}")


if __name__ == "__main__":
    main()