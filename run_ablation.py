# -*- coding: utf-8 -*-
"""
Component ablation on ClassEval, base qwen3.8-flash (non-thinking, temp 0).
Variants:
  no_diagram  : remove SysML diagrams; single agent writes code, keeps V-model feedback (6 rounds).
  single_agent: remove multi-agent; ONE continuous session (shared context, no role switch) that
                produces activity diagram -> state machine -> code, then repairs via V feedback.
The no_feedback variant (remove V) is provided by run_classeval.py.
"""
import argparse
import csv
import json
import os

from utils import (get_client, construct_prompt, generate_one_completion,
                   extract_sysml_activity, extract_state_machine)
from generate_feedback import get_configuration_parameters
from run_classeval import (load_problems, extract_class_code, run_unittest,
                           save_csv)

CSV_DIR = "runs/classeval"
MAX_ROUNDS = 6


def record_usage(problem, usage):
    if usage is None:
        return
    tu = problem.get("token_usage")
    if isinstance(tu, str):
        try: tu = json.loads(tu)
        except Exception: tu = []
    if not isinstance(tu, list):
        tu = []
    rt = 0
    if usage.completion_tokens_details and getattr(usage.completion_tokens_details, "reasoning_tokens", None):
        rt = usage.completion_tokens_details.reasoning_tokens
    tu.append({"phase": "ablation", "prompt_tokens": usage.prompt_tokens,
               "completion_tokens": usage.completion_tokens,
               "reasoning_tokens": rt, "total_tokens": usage.total_tokens})
    problem["token_usage"] = tu


def one(client, config, model_name, messages):
    return generate_one_completion(client, messages, config, model_name,
                                   "generate_function_code")


# ---------- A: no diagram, keep V feedback ----------
def run_no_diagram(client, p, model_name, config):
    messages = construct_prompt(
        "Implement the complete Python class described below. Output ONE fenced python code block.\n\n"
        "### Class skeleton:\n```python\n" + p["prompt"] + "\n```", "python")
    last = None
    for rnd in range(1, MAX_ROUNDS + 1):
        res = one(client, config, model_name, messages)
        record_usage(p, getattr(res, "usage", None))
        code, ok = extract_class_code(res)
        if not ok:
            messages.append({"role": "assistant", "content": str(res)})
            messages.append({"role": "user", "content":
                "No valid code block was found. Output a single fenced python block with the complete class."})
            continue
        last = code
        status, detail = run_unittest(code, p["test"])
        if status == "passed":
            return code, True
        messages.append({"role": "assistant", "content": str(res)})
        messages.append({"role": "user", "content":
            "The code failed the unit tests. Fix it and output the corrected complete class.\n"
            "Unittest output:\n" + detail[-1200:]})
    return last, False


# ---------- B: single continuous session, keep diagrams + V ----------
def run_single_agent(client, p, model_name, config):
    messages = [{"role": "system", "content": "You are a professional Python programmer."}]
    # 1) activity
    messages.append({"role": "user", "content":
        "Given the class specification below, first produce a SysML activity diagram in PlantUML "
        "that captures the control flow. Output only the PlantUML block.\n\n"
        "### Class skeleton:\n```python\n" + p["prompt"] + "\n```"})
    r = one(client, config, model_name, messages)
    record_usage(p, getattr(r, "usage", None))
    act, ok1 = extract_sysml_activity(r)
    messages.append({"role": "assistant", "content": str(r)})
    # 2) state machine
    messages.append({"role": "user", "content":
        "Now, based on the same task and your activity diagram, produce a state machine diagram in "
        "PlantUML. Output only the PlantUML block."})
    r = one(client, config, model_name, messages)
    record_usage(p, getattr(r, "usage", None))
    sm, ok2 = extract_state_machine(r)
    messages.append({"role": "assistant", "content": str(r)})
    # 3) code + V feedback
    messages.append({"role": "user", "content":
        "Now implement the complete Python class following your two diagrams. Output ONE fenced "
        "python code block with the full implementation."})
    last = None
    for rnd in range(1, MAX_ROUNDS + 1):
        r = one(client, config, model_name, messages)
        record_usage(p, getattr(r, "usage", None))
        code, ok = extract_class_code(r)
        if not ok:
            messages.append({"role": "assistant", "content": str(r)})
            messages.append({"role": "user", "content":
                "No valid code block found. Output a single fenced python block with the complete class."})
            continue
        last = code
        status, detail = run_unittest(code, p["test"])
        if status == "passed":
            return code, True
        messages.append({"role": "assistant", "content": str(r)})
        messages.append({"role": "user", "content":
            "Your implementation failed the tests. Fix it following your diagrams and output the "
            "corrected complete class.\nUnittest output:\n" + detail[-1200:]})
    return last, False


VARIANTS = {"no_diagram": run_no_diagram, "single_agent": run_single_agent}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.8-flash")
    ap.add_argument("--variant", required=True, choices=list(VARIANTS.keys()))
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--tag", default="abl")
    args = ap.parse_args()

    config, model_name = get_configuration_parameters(args.model)
    if not config.has_section("ablation"):
        config.add_section("ablation")
    config.set("ablation", "mode", args.variant)
    client = get_client(config)

    suffix = ("_" + args.tag) if args.tag else ""
    os.makedirs(CSV_DIR, exist_ok=True)
    csv_path = os.path.join(CSV_DIR, f"classeval_{args.variant}{suffix}.csv")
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

    runner = VARIANTS[args.variant]
    todo = [p for p in problems.values() if p["passed"] != "True"]
    for i, p in enumerate(todo, 1):
        code, ok = runner(client, p, model_name, config)
        if code is not None:
            p["completion"] = code
        p["passed"] = "True" if ok else "False"
        print(f"[{args.variant}] {p['task_id']} ({i}/{len(todo)}) "
              f"{'PASSED' if ok else 'FAILED'}")
        save_csv(problems, csv_path)

    n_pass = sum(1 for p in problems.values() if p["passed"] == "True")
    n = len(problems)
    print(f"\nClassEval ({args.variant}): {n_pass}/{n} = {100.0*n_pass/n:.2f}%")
    save_csv(problems, csv_path)


if __name__ == "__main__":
    main()
