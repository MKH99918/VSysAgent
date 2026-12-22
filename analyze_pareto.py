# -*- coding: utf-8 -*-
"""
Pareto analysis and thesis table/curve exporter for VSysAgent runs.

Usage:
    python analyze_pareto.py runs/local/classeval_no_sysml.csv runs/local/classeval_cascaded.csv
    python analyze_pareto.py --out reports/pareto_classeval.csv runs/local/classeval_no_sysml.csv runs/local/classeval_cascaded.csv
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

csv.field_size_limit(20_000_000)


def load_run(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    parsed = []
    for r in rows:
        tu = []
        if r.get("token_usage"):
            try:
                tu = json.loads(r["token_usage"])
            except Exception:
                tu = []
        pt = int(r["prompt_tokens"]) if r.get("prompt_tokens") not in (None, "") else sum(int(e.get("prompt_tokens", 0)) for e in tu)
        ct = int(r["completion_tokens"]) if r.get("completion_tokens") not in (None, "") else sum(int(e.get("completion_tokens", 0)) for e in tu)
        tt = int(r["total_tokens"]) if r.get("total_tokens") not in (None, "") else sum(int(e.get("total_tokens", 0)) for e in tu)
        mt = int(r["model_tokens"]) if r.get("model_tokens") not in (None, "") else sum(
            int(e.get("total_tokens", 0)) for e in tu if e.get("phase") in ("generate_sysml_activity", "generate_state_machine")
        )
        passed = r.get("passed") in ("True", "1", True)
        pub_passed = r.get("dev_passed") in ("True", "1", True) if "dev_passed" in r else None
        rounds = int(r["rounds"]) if r.get("rounds") not in (None, "") else max(1, sum(1 for e in tu if e.get("phase") == "generate_function_code"))
        pass_round = int(r["pass_round"]) if r.get("pass_round") not in (None, "") else (rounds if passed else 0)
        latency = float(r["latency_s"]) if r.get("latency_s") not in (None, "") else 0.0
        escalated = int(r["escalated"]) if r.get("escalated") not in (None, "") else 0
        diagrams = int(r["diagrams_generated"]) if r.get("diagrams_generated") not in (None, "") else 0
        parsed.append({
            "task_id": r["task_id"],
            "passed": passed,
            "public_passed": pub_passed,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": tt,
            "model_tokens": mt,
            "rounds": rounds,
            "pass_round": pass_round,
            "route": r.get("route") or "",
            "escalated": escalated,
            "diagrams": diagrams,
            "latency_s": latency,
        })
    return {"name": path.stem, "path": str(path), "rows": parsed}


def exact_mcnemar(a_rows, b_rows):
    am = {r["task_id"]: int(r["passed"]) for r in a_rows}
    bm = {r["task_id"]: int(r["passed"]) for r in b_rows}
    common = sorted(set(am) & set(bm))
    both = sum(am[t] * bm[t] for t in common)
    a_only = sum(am[t] and not bm[t] for t in common)
    b_only = sum(bm[t] and not am[t] for t in common)
    n = a_only + b_only
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / (2 ** n))
    return both, a_only, b_only, len(common) - both - a_only - b_only, p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    runs = [load_run(p) for p in args.csv_files]
    base = runs[0]
    base_tok = sum(r["total_tokens"] for r in base["rows"])
    base_pass = sum(r["passed"] for r in base["rows"])

    summary_rows = []
    print(f"{'Run':<28} {'N':>4} {'Pass':>5} {'Pass%':>7} {'dPass':>7} {'Tokens':>9} {'AvgTok':>7} {'TokSave%':>9} {'InTok':>8} {'OutTok':>8} {'ModTok':>7} {'AvgRnd':>6}")
    print("-" * 116)
    for run in runs:
        rows = run["rows"]
        n = len(rows)
        n_pass = sum(r["passed"] for r in rows)
        tot = sum(r["total_tokens"] for r in rows)
        pt = sum(r["prompt_tokens"] for r in rows)
        ct = sum(r["completion_tokens"] for r in rows)
        mt = sum(r["model_tokens"] for r in rows)
        avg_r = sum(r["rounds"] for r in rows) / max(1, n)
        d_pass = 100.0 * (n_pass - base_pass) / max(1, n)
        save_pct = 100.0 * (1.0 - tot / base_tok) if base_tok else 0.0
        print(
            f"{run['name']:<28} {n:>4} {n_pass:>5} {100.0*n_pass/max(1,n):>6.2f}% "
            f"{d_pass:>+6.2f} {tot:>9,} {tot/max(1,n):>7.1f} {save_pct:>+8.2f}% "
            f"{pt:>8,} {ct:>8,} {mt:>7,} {avg_r:>6.2f}"
        )
        summary_rows.append({
            "run": run["name"],
            "n": n,
            "passed": n_pass,
            "pass_pct": round(100.0 * n_pass / max(1, n), 2),
            "delta_pass_pp": round(d_pass, 2),
            "total_tokens": tot,
            "avg_tokens": round(tot / max(1, n), 1),
            "token_saved_pct": round(save_pct, 2),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "model_tokens": mt,
            "avg_rounds": round(avg_r, 2),
        })

    # Detailed breakdowns for every non-baseline run
    for run in runs[1:]:
        rows = run["rows"]
        n = len(rows)
        both, w, l, neither, pval = exact_mcnemar(run["rows"], base["rows"])
        print(f"\n=== Paired vs {base['name']}: {run['name']} ===")
        print(f"  both={both}, {run['name']}_only={w}, {base['name']}_only={l}, neither={neither}, McNemar p={pval:.6g}")

        # Cumulative Pass@1 by round
        max_r = max((r["rounds"] for r in rows), default=1)
        cum_parts = []
        for k in range(1, max_r + 1):
            c = sum(1 for r in rows if r["passed"] and 1 <= r["pass_round"] <= k)
            cum_parts.append(f"R{k}: {c}/{n} ({100.0*c/max(1,n):.1f}%)")
        print("  Cumulative Pass@1:", " | ".join(cum_parts))

        # Route breakdown
        routes = Counter(r["route"] for r in rows)
        print("  Routes:", dict(routes))
        esc_cnt = sum(r["escalated"] for r in rows)
        esc_pass = sum(1 for r in rows if r["escalated"] and r["passed"])
        print(f"  Dynamic SysML Escalations: {esc_cnt}/{n} tasks ({esc_pass} passed), total diagrams={sum(r['diagrams'] for r in rows)}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nSaved summary table to {args.out}")


if __name__ == "__main__":
    main()
