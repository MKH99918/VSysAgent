# -*- coding: utf-8 -*-
"""
ClassEval runner for the VSysAgent framework.
Reuses the SysML modeling + code-generation agents; executes unittest suites.
Usage:
    python run_classeval.py --model deepseek-chat --ablation full
    python run_classeval.py --model deepseek-chat --ablation no_sysml
"""
import argparse
import configparser
import csv
import json
import os
import re
import subprocess
import sys
import tempfile

from openai import OpenAI

from utils import (
    get_client,
    generate_completion,
    build_code_prompt,
)
from generate_feedback import (
    get_configuration_parameters,
    generate_sysml_activity_diagram,
    generate_state_machine_diagram,
    apply_adaptive_routing,
)

DATA_PATH = "data_classeval_repo/data/ClassEval_data.json"
CSV_DIR = "runs/classeval"


def load_problems():
    raw = json.load(open(DATA_PATH, encoding="utf-8"))
    problems = {}
    for t in raw:
        # The skeleton is the class-level task specification.
        prompt = t["skeleton"]
        problems[t["task_id"]] = {
            "task_id": t["task_id"],
            "prompt": prompt,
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
    """Extract the first python code block from the model response."""
    if response is None:
        return None, False
    text = str(response)
    matches = re.findall(r"```(?:python|Python)?\s*(.*?)```", text, re.DOTALL)
    if matches:
        return matches[0].strip(), True
    return None, False


def run_unittest(class_code, test_code, timeout=60):
    """Write class + test in one file, execute with unittest."""
    workdir = tempfile.mkdtemp(prefix="ce_")
    src = class_code + "\n\n" + test_code + "\n\nunittest.main(verbosity=2)\n"
    path = os.path.join(workdir, "case.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    try:
        p = subprocess.run(
            [sys.executable, "-u", path],
            capture_output=True, text=True, timeout=timeout,
        )
        out = (p.stdout or "") + (p.stderr or "")
        if p.returncode == 0:
            return "passed", out
        return "failed", out
    except subprocess.TimeoutExpired:
        return "timeout", "test execution timed out"


def save_csv(problems, path):
    rows = list(problems.values())
    fields = ["task_id", "prompt", "test", "class_name", "entry_point",
              "sysml_activity", "state_machine", "passed", "route",
              "completion", "token_usage", "error_additional_text"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            rr = dict(r)
            rr["token_usage"] = json.dumps(rr.get("token_usage", []))
            w.writerow(rr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--ablation", default="full",
                        choices=["full", "no_sysml", "single_uml",
                                 "activity_only", "state_only",
                                 "no_feedback", "code_repair", "adaptive"])
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    mode = args.ablation
    want_activity = mode in ("full", "single_uml", "activity_only",
                             "no_feedback", "code_repair")
    want_state = mode in ("full", "state_only", "no_feedback", "code_repair")
    max_rounds = 1 if mode in ("no_feedback", "no_sysml") else 6

    config, model_name = get_configuration_parameters(args.model)
    if not config.has_section("ablation"):
        config.add_section("ablation")
    config.set("ablation", "mode", mode)
    client = get_client(config)

    suffix = ("_" + args.tag) if args.tag else ""
    os.makedirs(CSV_DIR, exist_ok=True)
    csv_path = os.path.join(CSV_DIR, f"classeval_{mode}{suffix}.csv")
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
    else:
        problems = load_problems()

    if args.samples:
        keys = list(problems.keys())[:args.samples]
        problems = {k: problems[k] for k in keys}

    # Adaptive: route by complexity before any generation.
    if mode == "adaptive":
        apply_adaptive_routing(problems, config)
        n_full = sum(1 for p in problems.values() if p.get("route") == "full_sysml")
        print(f"[adaptive] {n_full} tasks routed to full SysML, "
              f"{len(problems) - n_full} to direct generation")

    def needs_model(p):
        if mode == "adaptive":
            return p.get("route") == "full_sysml"
        return True

    # Phase 1: activity / simple UML flowchart
    if want_activity or mode == "adaptive":
        print("\n=== Phase 1: activity diagrams ===")
        for tid, p in problems.items():
            if not needs_model(p):
                continue
            if p.get("sysml_activity") and p["sysml_activity"] not in ("", "None"):
                continue
            print(f"[activity] {tid}")
            generate_sysml_activity_diagram(client, p, model_name, config)
            save_csv(problems, csv_path)

    # Phase 2: state machine
    if want_state or mode == "adaptive":
        print("\n=== Phase 2: state machines ===")
        for tid, p in problems.items():
            if not needs_model(p):
                continue
            if p.get("state_machine") and p["state_machine"] not in ("", "None"):
                continue
            print(f"[state] {tid}")
            generate_state_machine_diagram(client, p, model_name, config)
            save_csv(problems, csv_path)

    # Phase 3: code + test, feedback loop
    for rnd in range(1, max_rounds + 1):
        print(f"\n=== Code Round {rnd} ===")
        todo = [p for p in problems.values() if p["passed"] != "True"]
        if not todo:
            print("All tasks passed.")
            break
        for p in todo:
            print(f"[code] {p['task_id']}")
            err = p.get("error_additional_text") or ""
            code_cap = None
            result = generate_completion(
                client, p, model_name,
                generate_type="generate_function_code",
                config=config,
                additional_text=err,
                prompt_language="python",
                max_tokens_override=code_cap,
            )
            if getattr(result, "finish_reason", None) == "length":
                result = generate_completion(
                    client, p, model_name,
                    generate_type="generate_function_code",
                    config=config,
                    additional_text=err + "\nOutput the complete class immediately, no analysis.",
                    prompt_language="python",
                    max_tokens_override=min(
                        int(config.getint("eval", "max_tokens_code") * 1.5),
                        config.getint("eval", "max_tokens")),
                )
            class_code, ok = extract_class_code(result)
            if not ok:
                print("  extraction failed")
                p["error_additional_text"] = (err + "\nCode extraction failed; output a single python code block.").strip()
                save_csv(problems, csv_path)
                continue
            status, detail = run_unittest(class_code, p["test"])
            p["completion"] = class_code
            if status == "passed":
                p["passed"] = "True"
                print("  PASSED")
            else:
                p["passed"] = "False"
                # Keep the last ~1500 chars of unittest output as feedback.
                tail = detail[-1500:]
                fb = f"Generated code failed the unit tests. Unittest output:\n{tail}"
                p["error_additional_text"] = (err + "\n" + fb) if err else fb
                print("  FAILED")
            save_csv(problems, csv_path)

        # Repair design diagrams (except code_repair mode; adaptive: routed tasks only)
        if rnd < max_rounds and mode != "code_repair":
            if want_activity or mode == "adaptive":
                print("\n=== Repairing activity diagrams ===")
                for p in problems.values():
                    if p["passed"] != "True" and needs_model(p):
                        generate_sysml_activity_diagram(
                            client, p, model_name, config, additional_text=True)
                        save_csv(problems, csv_path)
            if want_state or mode == "adaptive":
                print("\n=== Repairing state machines ===")
                for p in problems.values():
                    if p["passed"] != "True" and needs_model(p):
                        generate_state_machine_diagram(
                            client, p, model_name, config, additional_text=True)
                        save_csv(problems, csv_path)

    n_pass = sum(1 for p in problems.values() if p["passed"] == "True")
    n = len(problems)
    print(f"\nClassEval ({mode}): {n_pass}/{n} = {100.0*n_pass/n:.2f}%")
    save_csv(problems, csv_path)


if __name__ == "__main__":
    main()
