# -*- coding: utf-8 -*-
"""
Chapter 4 Component Ablation Runner for Cascaded Pareto-Optimal VSysAgent on ClassEval.

Variants:
  wo_compaction : remove Round-1 lossless spec normalization & concise output constraint
  wo_gate2      : remove Gate-2 low-ROI / localization early-stop filter
  wo_local_ast  : remove AST-guided method-level local repair (rewrite full class on repair)

Usage:
    python -X utf8 run_cascaded_ablation.py --model qwen3.8-flash --variant wo_compaction --tag qwen38
    python -X utf8 run_cascaded_ablation.py --model qwen3.8-flash --variant all --tag qwen38
"""
import argparse
import csv
import json
import os
from pathlib import Path

from utils import get_client
from generate_feedback import get_configuration_parameters
from run_classeval import load_problems, run_unittest, save_csv
from cascaded_engine import solve_task_cascaded

CSV_DIR = "runs/classeval_ablation"

VARIANT_FLAGS = {
    "wo_compaction":  dict(use_compaction=False, use_gate2=True,  use_local_ast=True,  use_sysml=True),
    "wo_gate2":       dict(use_compaction=True,  use_gate2=False, use_local_ast=True,  use_sysml=True),
    "wo_local_ast":   dict(use_compaction=True,  use_gate2=True,  use_local_ast=False, use_sysml=True),
    "tier2_full":     dict(use_compaction=True,  use_gate2=True,  use_local_ast=True,  use_sysml=True),
    "tier2_wo_sysml": dict(use_compaction=True,  use_gate2=True,  use_local_ast=True,  use_sysml=False),
}


def run_one_variant(client, model_name, config, variant, tag, samples=0):
    flags = VARIANT_FLAGS[variant]
    os.makedirs(CSV_DIR, exist_ok=True)
    suffix = ("_" + tag) if tag else ""
    csv_path = os.path.join(CSV_DIR, f"classeval_{variant}{suffix}.csv")

    problems = load_problems()
    if os.path.exists(csv_path):
        print(f"[{variant}] Resuming from {csv_path}", flush=True)
        csv.field_size_limit(20_000_000)
        with open(csv_path, encoding="utf-8") as f:
            saved = {r["task_id"]: r for r in csv.DictReader(f)}
        for tid, r in saved.items():
            if tid in problems and r.get("total_tokens") not in (None, "", "0"):
                problems[tid]["passed"] = r.get("passed", "False")
                problems[tid]["completion"] = r.get("completion")
                problems[tid]["sysml_activity"] = r.get("sysml_activity")
                problems[tid]["state_machine"] = r.get("state_machine")
                for k in ("route", "prompt_tokens", "completion_tokens", "total_tokens",
                          "model_tokens", "code_tokens", "rounds", "pass_round",
                          "escalated", "diagrams_generated", "latency_s"):
                    if r.get(k) not in (None, ""):
                        problems[tid][k] = r[k]
                if r.get("token_usage"):
                    problems[tid]["token_usage"] = r["token_usage"]

    if samples:
        keys = list(problems.keys())[:samples]
        problems = {k: problems[k] for k in keys}

    print(f"\n=== Chapter-4 Ablation: {variant} ({flags}) ===", flush=True)
    for idx, (tid, p) in enumerate(problems.items(), 1):
        if p.get("total_tokens") not in (None, "", "0", 0):
            continue
        solve_task_cascaded(client, p, model_name, config, run_unittest, **flags)
        print(
            f"[{variant}] ({idx}/{len(problems)}) {tid}: "
            f"{'PASSED' if p['passed'] == 'True' else 'FAILED'} | "
            f"route={p.get('route')} rounds={p.get('rounds')} "
            f"tokens={p.get('total_tokens')} (model={p.get('model_tokens')}) "
            f"time={p.get('latency_s')}s",
            flush=True,
        )
        save_csv(problems, csv_path)

    n = len(problems)
    n_pass = sum(1 for p in problems.values() if p["passed"] == "True")
    tot_tok = sum(int(p.get("total_tokens") or 0) for p in problems.values())
    print(f"\nClassEval ({variant}): {n_pass}/{n} = {100.0*n_pass/n:.2f}% | total_tokens={tot_tok:,}", flush=True)
    save_csv(problems, csv_path)
    return csv_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3.8-flash")
    ap.add_argument("--variant", default="all", choices=list(VARIANT_FLAGS.keys()) + ["all"])
    ap.add_argument("--tag", default="qwen38")
    ap.add_argument("--samples", type=int, default=0)
    args = ap.parse_args()

    config, model_name = get_configuration_parameters(args.model)
    client = get_client(config)

    targets = list(VARIANT_FLAGS.keys()) if args.variant == "all" else [args.variant]
    for v in targets:
        run_one_variant(client, model_name, config, v, args.tag, args.samples)


if __name__ == "__main__":
    main()
