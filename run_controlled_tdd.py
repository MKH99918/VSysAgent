# -*- coding: utf-8 -*-
"""
Unified Two-Stage Controlled Experiment Runner for ClassEval-TDD (100 classes).

Strict Experimental Hygiene:
  - Stage 1 (this script) NEVER loads private_test_code or private_class_test_code.
    Only public_test_code is used for diagnostics, repair, and candidate acceptance.
  - Group A (Compact R1): generates ONE shared initial draft per task per model,
    freezing code + SHA-256 hash + public diagnostics + R1 token cost.
  - Offline Divergence Diagnostic (--stage diagnose): computes C vs. D first-target
    divergence rate on failing Group A drafts with ZERO extra LLM calls.
  - Groups B, C, D start from the EXACT SAME frozen Group A drafts:
      * B: Whole-Class Repair (same public diagnostics, budget, max 2 repair rounds, no SysML)
      * C: Local-First AST Repair w/o Call Ordering (use_call_order=False, fixed whole-class fallback)
      * D: Local-First AST Repair with Call Ordering (use_call_order=True, identical to C otherwise)
  - Optional Groups E, F (controlled representation study on frozen multi-method/state failures):
      * E: Equal-Length Natural Language Repair Plan + coordinated repair
      * F: State-Write-Aware Dual SysML (Activity + State Machine) + guard-aligned coordinated repair
  - Stage 2 (score_controlled_tdd.py) scores frozen final candidates ONCE on held-out private tests.

Usage:
    python -X utf8 run_controlled_tdd.py --model qwen3.8-flash --tag qwen38 --stage draft
    python -X utf8 run_controlled_tdd.py --model qwen3.8-flash --tag qwen38 --stage diagnose
    python -X utf8 run_controlled_tdd.py --model qwen3.8-flash --tag qwen38 --stage repair --groups B,C,D
    python -X utf8 run_controlled_tdd.py --model qwen2.5-coder:7b --tag local --local --stage draft
"""
import argparse
import ast
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from openai import OpenAI, DefaultHttpxClient

from utils import get_client
from generate_feedback import get_configuration_parameters
from run_classeval_tdd import DATA_PATH, run_unittest
from cascaded_engine import (
    normalize_spec,
    auto_fix_missing_imports,
    parse_unittest_output,
    parse_class_methods,
    build_method_graph,
    select_target_method,
    build_minimal_class_context,
    extract_method_spec,
    extract_code_block,
    splice_method_into_class,
    is_progress,
    _call_llm,
    _build_local_repair_prompt,
    _build_full_repair_prompt,
)

OUT_DIR = Path("runs/controlled_tdd")
MAX_REPAIR_ROUNDS = 2
R1_MAX_TOKENS = 2048
REPAIR_BUDGET_CAP = 3600       # Generous shared cap so whole-class B is never starved
LOCAL_MAX_TOKENS = 520
FULL_REPAIR_MAX_TOKENS = 2048
MAX_FAIL_METHODS_FOR_LOCAL = 2


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def load_public_tdd_problems() -> Dict[str, dict]:
    """Load ONLY skeleton and public_test_code. Private tests are never loaded here."""
    raw = json.load(open(DATA_PATH, encoding="utf-8"))
    problems = {}
    for t in raw:
        pub = t.get("public_test_code", "")
        assert pub, f"Missing public_test_code for {t['task_id']}"
        problems[t["task_id"]] = {
            "task_id": t["task_id"],
            "class_name": t["class_name"],
            "prompt": t["skeleton"],
            "public_test": pub,
        }
    return problems


def build_client(config, is_local: bool) -> OpenAI:
    if is_local:
        for k in ("VSYS_API_KEY", "VSYS_BASE_URL", "OPENAI_API_KEY"):
            os.environ.pop(k, None)
        return OpenAI(
            http_client=DefaultHttpxClient(trust_env=False),
            base_url="http://127.0.0.1:11434/v1",
            api_key="ollama",
            timeout=300.0,
            max_retries=2,
        )
    return get_client(config)


def summarize_usage(tu: List[dict]) -> Tuple[int, int, int, int]:
    pt = sum(int(e.get("prompt_tokens", 0)) for e in tu)
    ct = sum(int(e.get("completion_tokens", 0)) for e in tu)
    tt = sum(int(e.get("total_tokens", 0)) for e in tu)
    mt = sum(
        int(e.get("total_tokens", 0)) for e in tu
        if e.get("phase") in ("generate_sysml_activity", "generate_state_machine", "generate_text_plan")
    )
    return pt, ct, tt, mt


def save_json_atomic(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# =============================================================================
# Stage A: Generate Shared Compact R1 Initial Drafts
# =============================================================================

def run_stage_draft(client, model_name: str, config, tag: str, samples: int = 0):
    problems = load_public_tdd_problems()
    if samples:
        keys = list(problems.keys())[:samples]
        problems = {k: problems[k] for k in keys}

    out_path = OUT_DIR / f"{tag}_groupA_drafts.json"
    drafts: Dict[str, dict] = {}
    if out_path.exists():
        drafts = json.load(open(out_path, encoding="utf-8"))
        print(f"[Group A] Resuming from {out_path} ({len(drafts)}/{len(problems)} done)", flush=True)

    for idx, (tid, prob) in enumerate(problems.items(), 1):
        if tid in drafts and drafts[tid].get("r1_total_tokens", 0) > 0:
            continue

        t0 = time.time()
        compact_spec = normalize_spec(prob["prompt"])
        r1_prompt = (
            "Complete the Python class below. Follow every signature, rule, edge case, "
            "and example exactly. Omit docstrings and comments. "
            "Output only one ```python``` block.\n\n"
            + compact_spec
        )
        p_rec = {"task_id": tid, "class_name": prob["class_name"], "token_usage": []}
        resp1, _, finish1 = _call_llm(
            client, p_rec, model_name, config,
            phase="generate_function_code",
            user_prompt=r1_prompt,
            max_tokens=R1_MAX_TOKENS,
        )
        truncated = (finish1 == "length")
        if truncated:
            resp1, _, finish1 = _call_llm(
                client, p_rec, model_name, config,
                phase="generate_function_code",
                user_prompt=r1_prompt + "\nKeep implementation compact and output complete code.",
                max_tokens=min(int(R1_MAX_TOKENS * 1.5), 4096),
            )

        code = extract_code_block(resp1) or ""
        auto_imported = False
        if code:
            st, raw_log = run_unittest(code, prob["public_test"])
            _, _, methods = parse_class_methods(code, prob["class_name"])
            diag = parse_unittest_output(raw_log, set(methods), class_name=prob["class_name"])
            diag["passed"] = (st == "passed")

            if not diag["passed"] and diag["error_kind"] == "syntax_import":
                ac = auto_fix_missing_imports(code, raw_log)
                if ac:
                    st2, log2 = run_unittest(ac, prob["public_test"])
                    _, _, m2 = parse_class_methods(ac, prob["class_name"])
                    d2 = parse_unittest_output(log2, set(m2), class_name=prob["class_name"])
                    d2["passed"] = (st2 == "passed")
                    if is_progress(diag, d2):
                        code, st, raw_log, diag = ac, st2, log2, d2
                        auto_imported = True
        else:
            st, raw_log = "extract_fail", "failed to extract python code block"
            diag = {
                "passed": False, "n_run": 0, "n_pass": 0, "n_bad": 999, "n_errors": 1,
                "error_kind": "syntax_import", "method_failures": {}, "missing_methods": [],
                "passed_tests": set(), "summary": raw_log,
            }

        pt, ct, tt, _ = summarize_usage(p_rec["token_usage"])
        fail_methods = sorted(m for m in diag.get("method_failures", {}) if m != "__class__")
        rec = {
            "task_id": tid,
            "class_name": prob["class_name"],
            "model": model_name,
            "group": "A",
            "draft_code": code,
            "draft_sha256": sha256_text(code),
            "final_code": code,
            "final_sha256": sha256_text(code),
            "r1_prompt_tokens": pt,
            "r1_completion_tokens": ct,
            "r1_total_tokens": tt,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": tt,
            "model_tokens": 0,
            "r1_truncated": truncated,
            "auto_imported": auto_imported,
            "public_passed": bool(diag["passed"]),
            "public_status": st,
            "public_n_run": int(diag.get("n_run", 0)),
            "public_n_pass": int(diag.get("n_pass", 0)),
            "public_n_bad": int(diag.get("n_bad", 0)),
            "public_error_kind": diag.get("error_kind", "logic"),
            "public_fail_methods": fail_methods,
            "public_summary": diag.get("summary", ""),
            "public_raw_log": raw_log,
            "repair_rounds": 0,
            "latency_s": round(time.time() - t0, 3),
            "token_usage": p_rec["token_usage"],
        }
        drafts[tid] = rec
        save_json_atomic(drafts, out_path)
        print(
            f"[Group A:{tag}] ({idx}/{len(problems)}) {tid}: "
            f"{'PUB_PASS' if rec['public_passed'] else 'PUB_FAIL'} | "
            f"bad={rec['public_n_bad']} fm={fail_methods} kind={rec['public_error_kind']} "
            f"tok={tt} time={rec['latency_s']}s",
            flush=True,
        )

    n = len(drafts)
    pub_pass = sum(1 for r in drafts.values() if r["public_passed"])
    tot_tok = sum(r["r1_total_tokens"] for r in drafts.values())
    print(f"\n[Group A:{tag} DONE] public_pass={pub_pass}/{n} ({100*pub_pass/n:.1f}%) | total_tokens={tot_tok:,}", flush=True)


# =============================================================================
# Offline Stage: C vs. D First-Target Divergence Diagnostic (0 LLM calls!)
# =============================================================================

def run_stage_diagnose(tag: str):
    in_path = OUT_DIR / f"{tag}_groupA_drafts.json"
    assert in_path.exists(), f"Run --stage draft first: {in_path} not found"
    drafts = json.load(open(in_path, encoding="utf-8"))

    eligible = 0
    divergent = 0
    has_call_edge = 0
    multi_method_fail = 0
    has_state_writer_upstream = 0
    details = []

    for tid, r in sorted(drafts.items()):
        if r["public_passed"] or r["public_status"] == "timeout" or not r["draft_code"]:
            continue
        _, cls_ast, methods = parse_class_methods(r["draft_code"], r["class_name"])
        if cls_ast is None or not methods:
            continue
        diag = parse_unittest_output(r["public_raw_log"], set(methods), class_name=r["class_name"])
        graph = build_method_graph(methods)

        fail_m = [m for m in diag["method_failures"] if m in methods]
        if len(fail_m) >= 2:
            multi_method_fail += 1

        # Check state-write upstream coupling (methods writing self.* read by failing methods)
        upstream_writers = set()
        for fm in fail_m:
            reads = set(graph.get(fm, {}).get("read", []))
            for other, g in graph.items():
                if other != fm and (set(g.get("write", [])) & reads):
                    upstream_writers.add(other)
        if upstream_writers - set(fail_m):
            has_state_writer_upstream += 1

        # Check if eligible for local method selection
        if diag["error_kind"] == "missing_method" or len(fail_m) == 0 or len(fail_m) > MAX_FAIL_METHODS_FOR_LOCAL:
            continue

        t_c = select_target_method(diag, methods, graph=graph, use_call_order=False)
        t_d = select_target_method(diag, methods, graph=graph, use_call_order=True)
        if t_c is None or t_d is None:
            continue

        eligible += 1
        # Check if any call edge exists among failing methods
        edge_pairs = []
        for u in fail_m:
            for v in graph.get(u, {}).get("call", []):
                if v in fail_m and v != u:
                    edge_pairs.append(f"{u}->{v}")
        if edge_pairs:
            has_call_edge += 1
        is_div = (t_c != t_d)
        if is_div:
            divergent += 1

        details.append({
            "task_id": tid,
            "fail_methods": fail_m,
            "n_bad": diag["n_bad"],
            "error_kind": diag["error_kind"],
            "call_edges_in_F": edge_pairs,
            "upstream_state_writers": sorted(upstream_writers - set(fail_m)),
            "target_C_no_call": t_c,
            "target_D_callee_first": t_d,
            "divergent": is_div,
        })

    div_rate = (100.0 * divergent / eligible) if eligible > 0 else None
    report = {
        "tag": tag,
        "total_tasks": len(drafts),
        "public_passed_R1": sum(1 for r in drafts.values() if r["public_passed"]),
        "public_failed_R1": sum(1 for r in drafts.values() if not r["public_passed"]),
        "multi_method_failures": multi_method_fail,
        "eligible_for_local_R2": eligible,
        "eligible_with_call_edge_in_F": has_call_edge,
        "divergent_C_vs_D": divergent,
        "divergence_rate_pct": round(div_rate, 2) if div_rate is not None else "N/A",
        "failed_with_upstream_state_writers": has_state_writer_upstream,
        "details": details,
    }
    out_path = OUT_DIR / f"{tag}_divergence_report.json"
    save_json_atomic(report, out_path)

    print(f"\n=== C vs. D Offline Divergence Diagnostic ({tag}) ===")
    print(f"Total tasks:                    {report['total_tasks']}")
    print(f"Public passed (R1):             {report['public_passed_R1']}")
    print(f"Public failed (R1):             {report['public_failed_R1']}")
    print(f"Multi-method failures (>=2):    {multi_method_fail}")
    print(f"Eligible for local R2 (<=2 fm): {eligible}")
    print(f"Eligible w/ call edge in F:     {has_call_edge}")
    print(f"C vs. D divergent targets:      {divergent} / {eligible} ({report['divergence_rate_pct']}%)")
    print(f"Upstream self.* state writers:  {has_state_writer_upstream}")
    if divergent:
        print("Divergent tasks:")
        for d in details:
            if d["divergent"]:
                print(f"  {d['task_id']:14s} fm={d['fail_methods']} edges={d['call_edges_in_F']} C={d['target_C_no_call']} vs D={d['target_D_callee_first']}")
    print(f"Saved: {out_path}", flush=True)


# =============================================================================
# Stage Repair: Groups B, C, D (and optional E, F representation study)
# =============================================================================

def _find_state_coupled_methods(fail_methods: List[str], graph: dict) -> List[str]:
    """Identify upstream methods writing self.* attributes read by failing methods (E_s)."""
    related = set(fail_methods)
    for fm in fail_methods:
        reads = set(graph.get(fm, {}).get("read", []))
        writes = set(graph.get(fm, {}).get("write", []))
        for other, g in graph.items():
            if other == fm:
                continue
            if (set(g.get("write", [])) & reads) or (set(g.get("read", [])) & writes):
                related.add(other)
    return sorted(related)


def _generate_representation(
    client, p_rec: dict, model_name: str, config,
    rep_mode: str, raw_spec: str, best_code: str, diag: dict,
    methods: dict, graph: dict,
) -> Tuple[Dict[str, str], List[str]]:
    """
    Controlled Representation Study:
      - rep_mode == 'text_plan' (Group E): concise natural-language repair plan (~220 tokens)
      - rep_mode == 'dual_sysml' (Group F): state-write-aware Activity + State Machine PlantUML
        covering failing methods + upstream self.* state writers, with explicit guard extraction.
    """
    fail_m = [m for m in diag.get("method_failures", {}) if m in methods]
    coupled = _find_state_coupled_methods(fail_m, graph)
    coupled_src = "\n\n".join(ast.unparse(methods[m]) for m in coupled if m in methods)[:1400]

    if rep_mode == "text_plan":
        prompt = (
            "Write a concise structured natural-language repair plan (10-16 bullet lines, no code) "
            "specifying the corrected control flow, edge-case guards, shared self.* state invariants, "
            "and return values needed to fix all failing tests.\n\n"
            f"Class spec:\n{normalize_spec(raw_spec)[:1600]}\n\n"
            f"Relevant methods ({', '.join(coupled)}):\n```python\n{coupled_src}\n```\n\n"
            f"Failing public tests:\n{diag['summary'][:550]}"
        )
        resp, _, _ = _call_llm(
            client, p_rec, model_name, config,
            phase="generate_text_plan",
            user_prompt=prompt,
            max_tokens=260,
            system_prompt="You are a concise software design analyst.",
        )
        return {"text_plan": resp.strip()[:1100]}, []

    # Group F: State-Write-Aware Dual SysML (Activity + State Machine)
    diagrams: Dict[str, str] = {}
    guards: List[str] = []

    sm_prompt = (
        f"Design a corrective SysML State Machine PlantUML diagram (10-16 lines, no prose) "
        f"for the shared self.* state transitions, preconditions, and invariants across methods "
        f"{', '.join(coupled) if coupled else 'of the class'}. Explicitly write guard conditions in [brackets].\n\n"
        f"Class spec:\n{normalize_spec(raw_spec)[:1400]}\n\n"
        f"Relevant methods:\n```python\n{coupled_src[:1100]}\n```\n\n"
        f"Failing public tests:\n{diag['summary'][:500]}\n\n"
        "Return only ```state_machine_uml```."
    )
    resp_sm, _, _ = _call_llm(
        client, p_rec, model_name, config,
        phase="generate_state_machine",
        user_prompt=sm_prompt,
        max_tokens=220,
        system_prompt="You are a precise SysML behavioral modeler.",
    )
    m_sm = re.search(r"```(?:\w+)?\s*(.*?)```", resp_sm, re.DOTALL)
    sm_txt = (m_sm.group(1).strip() if m_sm else resp_sm.strip())[:900]
    diagrams["state"] = sm_txt

    act_prompt = (
        f"Design a corrective SysML Activity PlantUML diagram (10-16 lines, no prose) "
        f"for the control-flow branches, boundary guards, and exact return values of failing method(s) "
        f"{', '.join(fail_m) if fail_m else 'in the class'}.\n\n"
        f"Class spec:\n{normalize_spec(raw_spec)[:1400]}\n\n"
        f"Relevant methods:\n```python\n{coupled_src[:1100]}\n```\n\n"
        f"Failing public tests:\n{diag['summary'][:500]}\n\n"
        "Return only ```plantuml```."
    )
    resp_act, _, _ = _call_llm(
        client, p_rec, model_name, config,
        phase="generate_sysml_activity",
        user_prompt=act_prompt,
        max_tokens=220,
        system_prompt="You are a precise SysML behavioral modeler.",
    )
    m_act = re.search(r"```(?:\w+)?\s*(.*?)```", resp_act, re.DOTALL)
    act_txt = (m_act.group(1).strip() if m_act else resp_act.strip())[:900]
    diagrams["activity"] = act_txt

    # Lightweight guard extraction to enforce diagram-to-code alignment
    for txt in (sm_txt, act_txt):
        for g in re.findall(r"\[([^\[\]\n]{3,60})\]", txt):
            if g not in guards:
                guards.append(g)
    return diagrams, guards[:8]


def solve_from_draft(
    client, model_name: str, config, prob: dict, draft: dict, group: str
) -> dict:
    """Run controlled repair (B, C, D, E, or F) from the exact frozen Group A draft."""
    t0 = time.time()
    raw_spec = prob["prompt"]
    class_name = prob["class_name"]
    pub_test = prob["public_test"]

    best_code = draft["draft_code"]
    tu = list(draft["token_usage"])
    p_rec = {"task_id": prob["task_id"], "class_name": class_name, "token_usage": tu}

    # If already passed public tests or timed out or unextracted in R1 -> keep draft unchanged
    if draft["public_passed"] or draft["public_status"] == "timeout" or not best_code:
        pt, ct, tt, mt = summarize_usage(tu)
        return {
            "task_id": prob["task_id"],
            "class_name": class_name,
            "model": model_name,
            "group": group,
            "draft_sha256": draft["draft_sha256"],
            "final_code": best_code,
            "final_sha256": sha256_text(best_code),
            "public_passed": draft["public_passed"],
            "repair_rounds": 0,
            "splices": 0,
            "fallbacks": 0,
            "truncations": int(draft.get("r1_truncated", False)),
            "budget_stops": 0,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": tt,
            "model_tokens": mt,
            "repair_tokens": 0,
            "latency_s": draft["latency_s"],
            "actions": ["kept_draft"],
            "token_usage": tu,
        }

    _, _, methods = parse_class_methods(best_code, class_name)
    best_diag = parse_unittest_output(draft["public_raw_log"], set(methods), class_name=class_name)
    best_diag["passed"] = False

    repair_spent = 0
    repair_rounds = 0
    splices = 0
    fallbacks = 0
    truncations = int(draft.get("r1_truncated", False))
    budget_stops = 0
    actions = []
    stalled_methods: Set[str] = set()
    prev_note = ""
    diagrams: Dict[str, str] = {}
    extracted_guards: List[str] = []

    # Optional representation generation for Groups E & F before Round-1 repair
    if group in ("E", "F"):
        _, _, m_now = parse_class_methods(best_code, class_name)
        g_now = build_method_graph(m_now) if m_now else {}
        rep_mode = "text_plan" if group == "E" else "dual_sysml"
        before_t = sum(int(e.get("total_tokens", 0)) for e in p_rec["token_usage"])
        diagrams, extracted_guards = _generate_representation(
            client, p_rec, model_name, config, rep_mode, raw_spec, best_code, best_diag, m_now, g_now
        )
        after_t = sum(int(e.get("total_tokens", 0)) for e in p_rec["token_usage"])
        repair_spent += (after_t - before_t)
        actions.append(f"rep_{rep_mode}")

    for rnd in range(1, MAX_REPAIR_ROUNDS + 1):
        if repair_spent >= REPAIR_BUDGET_CAP:
            budget_stops += 1
            actions.append("budget_stop")
            break

        _, cls_ast, methods = parse_class_methods(best_code, class_name)
        graph = build_method_graph(methods) if methods else {}
        fail_m = [m for m in best_diag["method_failures"] if m != "__class__"]

        # Decide repair scope by controlled group
        if group in ("B", "E", "F"):
            use_local = False
            target = None
        else:
            # Groups C (use_call_order=False) and D (use_call_order=True)
            use_call_order = (group == "D")
            is_missing = (
                cls_ast is not None
                and best_diag["error_kind"] == "missing_method"
                and len(best_diag.get("missing_methods", [])) == 1
            )
            if is_missing:
                target = best_diag["missing_methods"][0]
                use_local = True
            else:
                target = select_target_method(
                    best_diag, methods, graph=graph,
                    deprioritize=stalled_methods, use_call_order=use_call_order,
                ) if methods else None
                use_local = (
                    cls_ast is not None
                    and target is not None
                    and target in methods
                    and best_diag["error_kind"] != "missing_method"
                    and len(fail_m) <= MAX_FAIL_METHODS_FOR_LOCAL
                )
            if not use_local:
                fallbacks += 1

        repair_rounds = rnd
        if not use_local:
            full_prompt = _build_full_repair_prompt(
                raw_spec, best_code, best_diag, diagrams, prev_note, include_full_spec=True
            )
            if extracted_guards:
                full_prompt += (
                    "\n\nExplicitly verify these diagram guard conditions in the code: "
                    + "; ".join(extracted_guards)
                )
            resp, spent, fin = _call_llm(
                client, p_rec, model_name, config,
                phase="generate_function_code",
                user_prompt=full_prompt,
                max_tokens=FULL_REPAIR_MAX_TOKENS,
            )
            repair_spent += spent
            if fin == "length":
                truncations += 1
            actions.append(f"r{rnd}_whole")
            cand = extract_code_block(resp)
            if cand and cand != best_code:
                st, lg = run_unittest(cand, pub_test)
                if st != "passed" and "NameError:" in lg:
                    ac = auto_fix_missing_imports(cand, lg)
                    if ac:
                        st_a, lg_a = run_unittest(ac, pub_test)
                        if st_a == "passed" or lg_a.count("... ok") > lg.count("... ok"):
                            cand, st, lg = ac, st_a, lg_a
                _, _, cm = parse_class_methods(cand, class_name)
                nd = parse_unittest_output(lg, set(cm), class_name=class_name)
                nd["passed"] = (st == "passed")
                if is_progress(best_diag, nd):
                    best_code, best_diag = cand, nd
                    prev_note = f"Previous repair improved public tests to {nd['n_pass']}/{nd['n_run']}."
                    if best_diag["passed"]:
                        break
                    continue
                else:
                    prev_note = f"Previous whole-class attempt did not improve ({nd['n_pass']}/{nd['n_run']}): {nd['summary'][:220]}"
            else:
                prev_note = "Previous output was unchanged or invalid."
        else:
            target_spec = extract_method_spec(raw_spec, target, max_chars=950)
            class_ctx = build_minimal_class_context(methods, graph, target, max_chars=320)
            target_errs = best_diag["method_failures"].get(target) or []
            fb_for_target = "\n".join(target_errs[:3]) if target_errs else best_diag["summary"]
            old_src = ast.unparse(methods[target]) if target in methods else f"# Method `{target}` is missing."
            local_prompt = _build_local_repair_prompt(
                class_name=class_name, target=target, method_spec=target_spec,
                class_ctx=class_ctx, old_method_src=old_src, feedback=fb_for_target,
                error_kind=best_diag["error_kind"], diagrams=diagrams, prev_note=prev_note,
            )
            resp, spent, fin = _call_llm(
                client, p_rec, model_name, config,
                phase="generate_function_code",
                user_prompt=local_prompt,
                max_tokens=LOCAL_MAX_TOKENS,
            )
            repair_spent += spent
            if fin == "length":
                truncations += 1
            actions.append(f"r{rnd}_local_{target}")
            patch = extract_code_block(resp)
            spliced = splice_method_into_class(best_code, class_name, target, patch) if patch else None
            if spliced and spliced != best_code:
                splices += 1
                st, lg = run_unittest(spliced, pub_test)
                if st != "passed" and "NameError:" in lg:
                    ac = auto_fix_missing_imports(spliced, lg)
                    if ac:
                        st_a, lg_a = run_unittest(ac, pub_test)
                        if st_a == "passed" or lg_a.count("... ok") > lg.count("... ok"):
                            spliced, st, lg = ac, st_a, lg_a
                _, _, sm = parse_class_methods(spliced, class_name)
                nd = parse_unittest_output(lg, set(sm), class_name=class_name)
                nd["passed"] = (st == "passed")
                if is_progress(best_diag, nd):
                    best_code, best_diag = spliced, nd
                    stalled_methods.clear()
                    prev_note = f"Improved `{target}` ({nd['n_pass']}/{nd['n_run']})."
                    if best_diag["passed"]:
                        break
                    continue
                else:
                    stalled_methods.add(target)
                    err_s = (nd["method_failures"].get(target) or [nd["summary"][:180]])[0]
                    prev_note = f"Rejected patch on `{target}` ({nd['n_pass']}/{nd['n_run']}): {err_s[:200]}"
            else:
                stalled_methods.add(target)
                prev_note = f"Invalid/unchanged patch for `{target}`."

    pt, ct, tt, mt = summarize_usage(p_rec["token_usage"])
    return {
        "task_id": prob["task_id"],
        "class_name": class_name,
        "model": model_name,
        "group": group,
        "draft_sha256": draft["draft_sha256"],
        "final_code": best_code,
        "final_sha256": sha256_text(best_code),
        "public_passed": bool(best_diag["passed"]),
        "repair_rounds": repair_rounds,
        "splices": splices,
        "fallbacks": fallbacks,
        "truncations": truncations,
        "budget_stops": budget_stops,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": tt,
        "model_tokens": mt,
        "repair_tokens": repair_spent,
        "latency_s": round(draft["latency_s"] + (time.time() - t0), 3),
        "actions": actions,
        "diagrams": diagrams if group in ("E", "F") else {},
        "extracted_guards": extracted_guards if group == "F" else [],
        "token_usage": p_rec["token_usage"],
    }


def run_stage_repair(client, model_name: str, config, tag: str, groups: List[str]):
    problems = load_public_tdd_problems()
    draft_path = OUT_DIR / f"{tag}_groupA_drafts.json"
    assert draft_path.exists(), f"Run --stage draft first: {draft_path}"
    drafts = json.load(open(draft_path, encoding="utf-8"))

    for g in groups:
        out_path = OUT_DIR / f"{tag}_group{g}.json"
        results: Dict[str, dict] = {}
        if out_path.exists():
            results = json.load(open(out_path, encoding="utf-8"))
            print(f"[Group {g}:{tag}] Resuming ({len(results)}/{len(drafts)} done)", flush=True)

        for idx, tid in enumerate(sorted(drafts.keys()), 1):
            if tid in results and results[tid].get("draft_sha256") == drafts[tid]["draft_sha256"]:
                continue
            res = solve_from_draft(client, model_name, config, problems[tid], drafts[tid], g)
            results[tid] = res
            save_json_atomic(results, out_path)
            if res["repair_rounds"] > 0:
                print(
                    f"[Group {g}:{tag}] ({idx}/{len(drafts)}) {tid}: "
                    f"{'PUB_PASS' if res['public_passed'] else 'PUB_FAIL'} | "
                    f"r={res['repair_rounds']} actions={res['actions']} tot={res['total_tokens']}",
                    flush=True,
                )

        pub_p = sum(1 for r in results.values() if r["public_passed"])
        tot_t = sum(r["total_tokens"] for r in results.values())
        print(f"\n[Group {g}:{tag} DONE] public_pass={pub_p}/{len(results)} | total_tokens={tot_t:,}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3.8-flash")
    ap.add_argument("--tag", default="qwen38")
    ap.add_argument("--local", action="store_true", help="Use local Ollama loopback endpoint")
    ap.add_argument("--stage", required=True, choices=["draft", "diagnose", "repair"])
    ap.add_argument("--groups", default="B,C,D", help="Comma-separated repair groups (B,C,D,E,F)")
    ap.add_argument("--samples", type=int, default=0)
    args = ap.parse_args()

    if args.stage == "diagnose":
        run_stage_diagnose(args.tag)
        return

    config, model_name = get_configuration_parameters(args.model)
    client = build_client(config, args.local)

    if args.stage == "draft":
        run_stage_draft(client, model_name, config, args.tag, samples=args.samples)
    elif args.stage == "repair":
        groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]
        run_stage_repair(client, model_name, config, args.tag, groups)


if __name__ == "__main__":
    main()
