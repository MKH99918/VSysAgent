# -*- coding: utf-8 -*-
"""
Stage 2: Independent Held-Out Private Test Scorer & Statistical Analyzer for ClassEval-TDD.

Reads frozen final candidates from runs/controlled_tdd/{tag}_group*.json, evaluates each
candidate ONCE on private_test_code + private_class_test_code without returning feedback,
verifies draft_sha256 parity across groups, and outputs:
  - Per-group private pass rate, repair success rate on A-private-failed tasks,
    private regression rate on A-private-passed tasks, total/per-pass tokens, rounds.
  - Paired comparisons (D vs B, D vs C, C vs B, D vs A, F vs E if present):
    win/loss counts, exact two-sided McNemar p-value, 10,000-resample paired bootstrap 95% CI.

Usage:
    python -X utf8 score_controlled_tdd.py --tag qwen38
    python -X utf8 score_controlled_tdd.py --tag local
"""
import argparse
import csv
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

from run_classeval_tdd import DATA_PATH, run_unittest

IN_DIR = Path("runs/controlled_tdd")
REPORT_DIR = Path("reports")


def load_private_suites() -> Dict[str, str]:
    raw = json.load(open(DATA_PATH, encoding="utf-8"))
    suites = {}
    for t in raw:
        suites[t["task_id"]] = (
            t.get("private_test_code", "") + "\n\n" + t.get("private_class_test_code", "")
        )
    return suites


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_ci_diff(a_vals: List[float], b_vals: List[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float]:
    """Paired bootstrap 95% CI for mean(a - b)."""
    rng = random.Random(seed)
    n = len(a_vals)
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    obs = sum(diffs) / n
    samples = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot)]
    return obs, lo, hi


def score_group_file(path: Path, suites: Dict[str, str], cache_path: Path) -> Dict[str, dict]:
    data = json.load(open(path, encoding="utf-8"))
    scored = {}
    if cache_path.exists():
        scored = json.load(open(cache_path, encoding="utf-8"))

    updated = False
    for tid, rec in sorted(data.items()):
        c_sha = rec.get("final_sha256", "")
        if tid in scored and scored[tid].get("final_sha256") == c_sha:
            continue
        code = rec.get("final_code", "")
        if not code:
            st, log, n_run = "empty", "empty completion", 0
        else:
            st, log = run_unittest(code, suites[tid])
            m_run = re.search(r"Ran\s+(\d+)\s+test", log)
            n_run = int(m_run.group(1)) if m_run else 0
        priv_pass = (st == "passed" and n_run > 0)
        scored[tid] = {
            **{k: v for k, v in rec.items() if k not in ("final_code", "draft_code", "public_raw_log", "token_usage", "diagrams")},
            "private_passed": priv_pass,
            "private_status": st,
            "private_n_run": n_run,
        }
        updated = True

    if updated:
        tmp = cache_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(scored, f, ensure_ascii=False, indent=2)
        os.replace(tmp, cache_path)
    return scored


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    suites = load_private_suites()
    group_files = {
        "A": IN_DIR / f"{args.tag}_groupA_drafts.json",
        "B": IN_DIR / f"{args.tag}_groupB.json",
        "C": IN_DIR / f"{args.tag}_groupC.json",
        "D": IN_DIR / f"{args.tag}_groupD.json",
        "E": IN_DIR / f"{args.tag}_groupE.json",
        "F": IN_DIR / f"{args.tag}_groupF.json",
    }

    scored_groups: Dict[str, Dict[str, dict]] = {}
    for g, fp in group_files.items():
        if fp.exists():
            print(f"[Score:{args.tag}] Scoring Group {g} on held-out private tests...", flush=True)
            cache = IN_DIR / f"{args.tag}_group{g}_private_scored.json"
            scored_groups[g] = score_group_file(fp, suites, cache)

    assert "A" in scored_groups, "Group A must exist"
    tids = sorted(scored_groups["A"].keys())
    n = len(tids)

    # Verify draft SHA-256 parity across all groups
    for g, sg in scored_groups.items():
        assert set(sg.keys()) == set(tids), f"Task ID mismatch in Group {g}"
        for tid in tids:
            assert sg[tid]["draft_sha256"] == scored_groups["A"][tid]["draft_sha256"], (
                f"Draft hash mismatch for {tid} in Group {g}"
            )

    a_priv_pass_tids = {t for t in tids if scored_groups["A"][t]["private_passed"]}
    a_priv_fail_tids = {t for t in tids if not scored_groups["A"][t]["private_passed"]}

    print(f"\n=== Held-Out Private Test Summary ({args.tag}, N={n}) ===")
    summary_rows = []
    for g, sg in scored_groups.items():
        pub_p = sum(1 for t in tids if sg[t]["public_passed"])
        priv_p = sum(1 for t in tids if sg[t]["private_passed"])
        pub_pass_priv_fail = sum(1 for t in tids if sg[t]["public_passed"] and not sg[t]["private_passed"])
        repaired_from_fail = sum(1 for t in a_priv_fail_tids if sg[t]["private_passed"])
        regressed_from_pass = sum(1 for t in a_priv_pass_tids if not sg[t]["private_passed"])
        tot_tok = sum(int(sg[t]["total_tokens"]) for t in tids)
        tok_per_pass = (tot_tok / priv_p) if priv_p else 0.0
        avg_rep_rnd = sum(int(sg[t].get("repair_rounds", 0)) for t in tids) / n
        fallbacks = sum(int(sg[t].get("fallbacks", 0)) for t in tids)
        truncs = sum(int(sg[t].get("truncations", 0)) for t in tids)
        row = {
            "tag": args.tag,
            "group": g,
            "N": n,
            "public_passed": pub_p,
            "private_passed": priv_p,
            "private_pct": round(100.0 * priv_p / n, 2),
            "repair_success_on_A_fail": f"{repaired_from_fail}/{len(a_priv_fail_tids)}",
            "regression_on_A_pass": f"{regressed_from_pass}/{len(a_priv_pass_tids)}",
            "pub_pass_priv_fail": pub_pass_priv_fail,
            "total_tokens": tot_tok,
            "tokens_per_private_pass": round(tok_per_pass, 1),
            "avg_repair_rounds": round(avg_rep_rnd, 2),
            "fallbacks": fallbacks,
            "truncations": truncs,
        }
        summary_rows.append(row)
        print(
            f"  Group {g}: priv={priv_p:2d}/{n} ({row['private_pct']:5.1f}%) | pub={pub_p:2d} | "
            f"fix={row['repair_success_on_A_fail']:6s} | reg={row['regression_on_A_pass']:5s} | "
            f"tok={tot_tok:7,d} (tok/pass={tok_per_pass:7.1f}) | avg_rep_r={avg_rep_rnd:.2f} | fb={fallbacks}"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    sum_csv = REPORT_DIR / f"controlled_tdd_{args.tag}_summary.csv"
    with open(sum_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\n=== Paired Comparisons ({args.tag}) ===")
    pairs_to_check = [("D", "A"), ("D", "B"), ("D", "C"), ("C", "B"), ("B", "A"), ("F", "E"), ("F", "B"), ("F", "D")]
    paired_rows = []
    for g1, g2 in pairs_to_check:
        if g1 not in scored_groups or g2 not in scored_groups:
            continue
        s1, s2 = scored_groups[g1], scored_groups[g2]
        v1 = [1.0 if s1[t]["private_passed"] else 0.0 for t in tids]
        v2 = [1.0 if s2[t]["private_passed"] else 0.0 for t in tids]
        t1 = [float(s1[t]["total_tokens"]) for t in tids]
        t2 = [float(s2[t]["total_tokens"]) for t in tids]
        wins = sum(1 for a, b in zip(v1, v2) if a > b)
        losses = sum(1 for a, b in zip(v1, v2) if a < b)
        both = sum(1 for a, b in zip(v1, v2) if a == 1 and b == 1)
        neither = sum(1 for a, b in zip(v1, v2) if a == 0 and b == 0)
        p_val = exact_mcnemar_p(wins, losses)
        dp, dp_lo, dp_hi = bootstrap_ci_diff([x * 100 for x in v1], [x * 100 for x in v2])
        dt, dt_lo, dt_hi = bootstrap_ci_diff(t1, t2)
        prow = {
            "tag": args.tag,
            "comparison": f"{g1}_vs_{g2}",
            "both_pass": both,
            "g1_only": wins,
            "g2_only": losses,
            "both_fail": neither,
            "delta_pass_pp": round(dp, 2),
            "ci95_pass_lo": round(dp_lo, 2),
            "ci95_pass_hi": round(dp_hi, 2),
            "mcnemar_p": round(p_val, 6),
            "delta_mean_tokens": round(dt, 1),
            "ci95_tok_lo": round(dt_lo, 1),
            "ci95_tok_hi": round(dt_hi, 1),
        }
        paired_rows.append(prow)
        print(
            f"  {g1} vs {g2}: win/loss={wins}/{losses} (both={both}, fail={neither}) | "
            f"delta={dp:+.2f} pp [{dp_lo:+.2f}, {dp_hi:+.2f}] p={p_val:.4f} | "
            f"tok_diff={dt:+.1f}/cls [{dt_lo:+.1f}, {dt_hi:+.1f}]"
        )

    pair_csv = REPORT_DIR / f"controlled_tdd_{args.tag}_paired.csv"
    if paired_rows:
        with open(pair_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
            w.writeheader()
            w.writerows(paired_rows)
    print(f"\nSaved: {sum_csv} and {pair_csv}")


if __name__ == "__main__":
    main()
