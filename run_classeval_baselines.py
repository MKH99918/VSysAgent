# -*- coding: utf-8 -*-
"""
Baseline reasoning methods on ClassEval, base model qwen3.8-flash (non-thinking).
Methods:
  cot        : one-shot, model first reasons step by step then emits code (single LLM call).
  selfplan   : two-stage, model first writes a high-level plan, then code grounded in the plan.
  reflexion  : iterative (MAX_ROUNDS), natural-language self-reflection from failed tests.
All reuse the same unittest harness; temperature 0; no SysML / multi-agent.
"""
import argparse
import csv
import json
import os

from utils import get_client, construct_prompt, generate_one_completion
from generate_feedback import get_configuration_parameters
from run_classeval import load_problems, extract_class_code, run_unittest, save_csv

CSV_DIR = "runs/classeval"
MAX_ROUNDS = 6


def call(client, config, model_name, user_prompt):
    messages = construct_prompt(user_prompt, "python")
    return generate_one_completion(client, messages, config, model_name,
                                   "generate_function_code")


# ---------------- CoT ----------------
def run_cot(client, p, model_name, config):
    up = (
        "You are solving a Python class-level coding task. First, reason step by step: "
        "briefly analyze the responsibilities of each method and the control flow / edge cases. "
        "Then, after your reasoning, output ONE fenced python code block containing the complete "
        "class implementation.\n\n"
        "### Class skeleton / specification:\n```python\n" + p["prompt"] + "\n```"
    )
    res = call(client, config, model_name, up)
    code, ok = extract_class_code(res)
    if not ok:
        return None, False
    status, _ = run_unittest(code, p["test"])
    return code, status == "passed"


# ---------------- Self-Planning ----------------
def run_selfplan(client, p, model_name, config):
    plan_prompt = (
        "You are given a Python class-level coding task. Do NOT write code yet. "
        "Produce a concise high-level implementation plan: an ordered list of the methods to "
        "implement, the key data structures, and the main logic / edge cases each method must handle. "
        "Keep it as a short numbered plan.\n\n"
        "### Class skeleton / specification:\n```python\n" + p["prompt"] + "\n```"
    )
    plan = call(client, config, model_name, plan_prompt)
    code_prompt = (
        "Follow the plan below strictly and implement the complete Python class. "
        "Output ONE fenced python code block with the full implementation, nothing else.\n\n"
        "### Your plan:\n" + str(plan) + "\n\n"
        "### Class skeleton / specification:\n```python\n" + p["prompt"] + "\n```"
    )
    res = call(client, config, model_name, code_prompt)
    code, ok = extract_class_code(res)
    if not ok:
        return None, False
    status, _ = run_unittest(code, p["test"])
    return code, status == "passed"


# ---------------- Reflexion ----------------
def run_reflexion(client, p, model_name, config):
    memory = ""
    last_code = None
    for rnd in range(1, MAX_ROUNDS + 1):
        if rnd == 1:
            up = (
                "Implement the complete Python class described below. Output ONE fenced python "
                "code block.\n\n### Class skeleton:\n```python\n" + p["prompt"] + "\n```"
            )
        else:
            up = (
                "You previously failed this task. Reflect on the failure using the notes below, "
                "then output ONE fenced python code block with a corrected complete implementation.\n\n"
                "### Reflection notes:\n" + memory + "\n\n"
                "### Class skeleton:\n```python\n" + p["prompt"] + "\n```"
            )
        res = call(client, config, model_name, up)
        code, ok = extract_class_code(res)
        if not ok:
            memory = (memory + "\n- The response did not contain a valid python code block; "
                              "ensure a single fenced code block is output.").strip()
            continue
        last_code = code
        status, detail = run_unittest(code, p["test"])
        if status == "passed":
            return code, True
        # build a natural-language reflection from the unittest tail
        tail = detail[-1200:]
        reflect_prompt = (
            "A candidate implementation failed the unit tests with the output below. In 3-6 short "
            "bullet points, diagnose the likely root cause and state specifically what to change. "
            "Do not write code.\n\nUnittest output:\n" + tail
        )
        reflection = call(client, config, model_name, reflect_prompt)
        memory = (memory + "\n" + str(reflection)).strip()[-3000:]
    return last_code, False


METHODS = {"cot": run_cot, "selfplan": run_selfplan, "reflexion": run_reflexion}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.8-flash")
    ap.add_argument("--method", required=True, choices=list(METHODS.keys()))
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--tag", default="q38base")
    args = ap.parse_args()

    config, model_name = get_configuration_parameters(args.model)
    if not config.has_section("ablation"):
        config.add_section("ablation")
    config.set("ablation", "mode", args.method)
    client = get_client(config)

    suffix = ("_" + args.tag) if args.tag else ""
    os.makedirs(CSV_DIR, exist_ok=True)
    csv_path = os.path.join(CSV_DIR, f"classeval_{args.method}{suffix}.csv")
    problems = load_problems()
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8") as f:
            saved = {r["task_id"]: r for r in csv.DictReader(f)}
        for tid, r in saved.items():
            if tid in problems and r.get("passed") == "True":
                problems[tid]["passed"] = "True"
    if args.samples:
        keys = list(problems.keys())[:args.samples]
        problems = {k: problems[k] for k in keys}

    runner = METHODS[args.method]
    todo = [p for p in problems.values() if p["passed"] != "True"]
    for i, p in enumerate(todo, 1):
        code, ok = runner(client, p, model_name, config)
        if code is not None:
            p["completion"] = code
        p["passed"] = "True" if ok else "False"
        print(f"[{args.method}] {p['task_id']} ({i}/{len(todo)}) "
              f"{'PASSED' if ok else 'FAILED'}")
        save_csv(problems, csv_path)

    n_pass = sum(1 for p in problems.values() if p["passed"] == "True")
    n = len(problems)
    print(f"\nClassEval ({args.method}): {n_pass}/{n} = {100.0*n_pass/n:.2f}%")
    save_csv(problems, csv_path)


if __name__ == "__main__":
    main()
