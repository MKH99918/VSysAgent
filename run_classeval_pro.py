# -*- coding: utf-8 -*-
"""
ClassEval-Pro runner for the VSysAgent framework.
Same pipeline as run_classeval.py; data is the 300-task ClassEval-Pro (stdlib only).
Usage:
    python run_classeval_pro.py --model qwen2.5-coder:7b --ablation no_sysml
    python run_classeval_pro.py --model qwen2.5-coder:7b --ablation adaptive
"""
import argparse
import csv
import json
import os
import re
import subprocess
from execution_env import test_process_env
import sys
import tempfile

from utils import get_client, generate_completion
from generate_feedback import (
    get_configuration_parameters,
    generate_sysml_activity_diagram,
    generate_state_machine_diagram,
    apply_adaptive_routing,
)
from cascaded_engine import solve_task_cascaded

DATA_PATH = "classevalpro_src/ClassEval-Pro-main/data.json"
CSV_DIR = "runs/classevalpro"


def load_problems():
    raw = json.load(open(DATA_PATH, encoding="utf-8"))
    problems = {}
    for t in raw:
        problems[t["task_id"]] = {
            "task_id": t["task_id"],
            "prompt": t["skeleton"],
            "test": t["test"],
            "entry_point": t["class_name"],
            "class_name": t["class_name"],
            "sysml_activity": None,
            "state_machine": None,
            "passed": "False",
            "completion": None,
            "token_usage": [],
            "error_additional_text": None,
        }
    return problems


def extract_class_code(response):
    if response is None:
        return None, False
    matches = re.findall(r"```(?:python|Python)?\s*(.*?)```", str(response), re.DOTALL)
    if matches:
        return matches[0].strip(), True
    return None, False


def run_unittest(class_code, test_code, timeout=60):
    workdir = tempfile.mkdtemp(prefix="cep_")
    src = class_code + "\n\n" + test_code + "\n\nunittest.main(verbosity=2)\n"
    path = os.path.join(workdir, "case.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    try:
        p = subprocess.run([sys.executable, "-u", path],
                           capture_output=True, text=True, timeout=timeout, cwd=workdir, env=test_process_env(workdir), encoding="utf-8", errors="replace")
        out = (p.stdout or "") + (p.stderr or "")
        return ("passed" if p.returncode == 0 else "failed"), out
    except subprocess.TimeoutExpired:
        return "timeout", "test execution timed out"


def save_csv(problems, path):
    fields = ["task_id", "prompt", "test", "class_name", "entry_point",
              "sysml_activity", "state_machine", "passed", "route",
              "prompt_tokens", "completion_tokens", "total_tokens",
              "model_tokens", "code_tokens", "rounds", "pass_round",
              "escalated", "diagrams_generated", "latency_s",
              "completion", "token_usage", "error_additional_text"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in problems.values():
            rr = dict(r)
            tu = rr.get("token_usage", [])
            if isinstance(tu, str):
                try:
                    tu = json.loads(tu)
                except Exception:
                    tu = []
            if "total_tokens" not in rr or rr.get("total_tokens") in (None, ""):
                rr["prompt_tokens"] = sum(int(e.get("prompt_tokens", 0)) for e in tu)
                rr["completion_tokens"] = sum(int(e.get("completion_tokens", 0)) for e in tu)
                rr["total_tokens"] = sum(int(e.get("total_tokens", 0)) for e in tu)
                rr["model_tokens"] = sum(
                    int(e.get("total_tokens", 0)) for e in tu
                    if e.get("phase") in ("generate_sysml_activity", "generate_state_machine")
                )
                rr["code_tokens"] = rr["total_tokens"] - rr["model_tokens"]
            rr["token_usage"] = json.dumps(tu)
            w.writerow(rr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--ablation", default="no_sysml",
                        choices=["full", "no_sysml", "adaptive", "cascaded"])
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None,
                        help="fixed random seed for reproducible subset sampling")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    mode = args.ablation
    want_activity = mode == "full"
    want_state = mode == "full"
    max_rounds = 1 if mode == "no_sysml" else 6

    config, model_name = get_configuration_parameters(args.model)
    if not config.has_section("ablation"):
        config.add_section("ablation")
    config.set("ablation", "mode", mode)
    client = get_client(config)

    suffix = ("_" + args.tag) if args.tag else ""
    os.makedirs(CSV_DIR, exist_ok=True)
    csv_path = os.path.join(CSV_DIR, f"classevalpro_{mode}{suffix}.csv")
    if os.path.exists(csv_path):
        print(f"Resuming from {csv_path}")
        with open(csv_path, encoding="utf-8") as f:
            saved = {r["task_id"]: r for r in csv.DictReader(f)}
        problems = load_problems()
        for tid, r in saved.items():
            if tid in problems:
                problems[tid]["passed"] = r.get("passed", "False")
                if r.get("completion"):
                    problems[tid]["completion"] = r["completion"]
                if r.get("sysml_activity") and r["sysml_activity"] not in ("", "None"):
                    problems[tid]["sysml_activity"] = r["sysml_activity"]
                if r.get("state_machine") and r["state_machine"] not in ("", "None"):
                    problems[tid]["state_machine"] = r["state_machine"]
                for k in ("route", "prompt_tokens", "completion_tokens", "total_tokens",
                          "model_tokens", "code_tokens", "rounds", "pass_round",
                          "escalated", "diagrams_generated", "latency_s"):
                    if r.get(k) not in (None, ""):
                        problems[tid][k] = r[k]
                if r.get("token_usage"):
                    problems[tid]["token_usage"] = r["token_usage"]
    else:
        problems = load_problems()

    if args.samples:
        all_keys = list(problems.keys())
        if args.seed is not None:
            import random
            keys = random.Random(args.seed).sample(all_keys, min(args.samples, len(all_keys)))
        else:
            keys = all_keys[:args.samples]
        problems = {k: problems[k] for k in keys}
        subset_file = os.path.join(CSV_DIR, f"pro_subset{('_' + args.tag) if args.tag else ''}.txt")
        with open(subset_file, "w", encoding="utf-8") as fh:
            fh.write("\n".join(keys))
        print(f"[subset] using {len(keys)} tasks (seed={args.seed}); list saved to {subset_file}")

    if mode == "cascaded":
        print("\n=== Cascaded Pareto-Optimal VSysAgent (ClassEval-Pro) ===")
        for idx, (tid, p) in enumerate(problems.items(), 1):
            if p["passed"] == "True" or p.get("total_tokens"):
                continue
            solve_task_cascaded(client, p, model_name, config, run_unittest)
            print(
                f"[cascaded] ({idx}/{len(problems)}) {tid}: "
                f"{'PASSED' if p['passed'] == 'True' else 'FAILED'} | "
                f"route={p.get('route')} rounds={p.get('rounds')} "
                f"tokens={p.get('total_tokens')} (model={p.get('model_tokens')}) "
                f"time={p.get('latency_s')}s",
                flush=True,
            )
            save_csv(problems, csv_path)
        n_pass = sum(1 for p in problems.values() if p["passed"] == "True")
        tot_tok = sum(int(p.get("total_tokens") or 0) for p in problems.values())
        print(f"\nClassEval-Pro (cascaded): {n_pass}/{len(problems)} = {100.0*n_pass/len(problems):.2f}% | total_tokens={tot_tok}")
        save_csv(problems, csv_path)
        return

    if mode == "adaptive":
        apply_adaptive_routing(problems, config)
        n_full = sum(1 for p in problems.values() if p.get("route") == "full_sysml")
        print(f"[adaptive] {n_full} routed to full SysML, "
              f"{len(problems) - n_full} direct")

    def needs_model(p):
        return p.get("route") == "full_sysml" if mode == "adaptive" else True

    if want_activity or mode == "adaptive":
        print("\n=== Phase 1: activity diagrams ===")
        for tid, p in problems.items():
            if not needs_model(p) or (p.get("sysml_activity") and p["sysml_activity"] not in ("", "None")):
                continue
            generate_sysml_activity_diagram(client, p, model_name, config)
            save_csv(problems, csv_path)

    if want_state or mode == "adaptive":
        print("\n=== Phase 2: state machines ===")
        for tid, p in problems.items():
            if not needs_model(p) or (p.get("state_machine") and p["state_machine"] not in ("", "None")):
                continue
            generate_state_machine_diagram(client, p, model_name, config)
            save_csv(problems, csv_path)

    for rnd in range(1, max_rounds + 1):
        print(f"\n=== Code Round {rnd} ===")
        todo = [p for p in problems.values() if p["passed"] != "True"]
        if not todo:
            print("All tasks passed.")
            break
        for p in todo:
            err = p.get("error_additional_text") or ""
            result = generate_completion(
                client, p, model_name,
                generate_type="generate_function_code",
                config=config, additional_text=err,
                prompt_language="python", max_tokens_override=None)
            if getattr(result, "finish_reason", None) == "length":
                result = generate_completion(
                    client, p, model_name,
                    generate_type="generate_function_code",
                    config=config,
                    additional_text=err + "\nOutput the complete class immediately, no analysis.",
                    prompt_language="python",
                    max_tokens_override=min(
                        int(config.getint("eval", "max_tokens_code") * 1.5),
                        config.getint("eval", "max_tokens")))
            class_code, ok = extract_class_code(result)
            if not ok:
                p["error_additional_text"] = (err + "\nCode extraction failed; output a single python code block.").strip()
                save_csv(problems, csv_path)
                continue
            status, detail = run_unittest(class_code, p["test"])
            p["completion"] = class_code
            if status == "passed":
                p["passed"] = "True"
                print("  PASSED", p["task_id"])
            else:
                p["passed"] = "False"
                p["error_additional_text"] = (err + f"\nGenerated code failed unit tests. Unittest output:\n{detail[-1500:]}").strip()
                print("  FAILED", p["task_id"])
            save_csv(problems, csv_path)

        if rnd < max_rounds and mode != "no_sysml":
            print("\n=== Repairing design diagrams ===")
            for p in problems.values():
                if p["passed"] != "True" and needs_model(p):
                    generate_sysml_activity_diagram(client, p, model_name, config, additional_text=True)
                    generate_state_machine_diagram(client, p, model_name, config, additional_text=True)
                    save_csv(problems, csv_path)

    n_pass = sum(1 for p in problems.values() if p["passed"] == "True")
    print(f"\nClassEval-Pro ({mode}): {n_pass}/{len(problems)} = {100.0*n_pass/len(problems):.2f}%")
    save_csv(problems, csv_path)


if __name__ == "__main__":
    main()
