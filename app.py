"""VSysAgent — 交互式分步白盒代码生成与验证平台 (Streamlit UI)."""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from cascaded_engine import (
    auto_fix_missing_imports,
    build_method_graph,
    build_minimal_class_context,
    extract_code_block,
    normalize_spec,
    parse_class_methods,
    parse_unittest_output,
    select_target_method,
    splice_method_into_class,
)
from generate_feedback import (
    complexity_features,
    complexity_score,
    generate_state_machine_diagram,
    generate_sysml_activity_diagram,
)
from run_classeval import run_unittest
from utils import generate_completion, generate_one_completion, get_client, get_config

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------------------
# PlantUML SVG Encoder
# ---------------------------------------------------------------------------
_PLANTUML_ALPHABET = (
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
)


def encode_plantuml(text: str) -> str:
    raw = zlib.compress(text.encode("utf-8"))[2:-4]
    res = []
    i = 0
    n = len(raw)
    while i < n:
        b1 = raw[i]
        b2 = raw[i + 1] if i + 1 < n else 0
        b3 = raw[i + 2] if i + 2 < n else 0
        c1 = b1 >> 2
        c2 = ((b1 & 0x3) << 4) | (b2 >> 4)
        c3 = ((b2 & 0xF) << 2) | (b3 >> 6)
        c4 = b3 & 0x3F
        res.append(
            _PLANTUML_ALPHABET[c1 & 0x3F]
            + _PLANTUML_ALPHABET[c2 & 0x3F]
            + _PLANTUML_ALPHABET[c3 & 0x3F]
            + _PLANTUML_ALPHABET[c4 & 0x3F]
        )
        i += 3
    return "".join(res)


def plantuml_svg_url(puml_text: str) -> str:
    return f"https://www.plantuml.com/plantuml/svg/{encode_plantuml(puml_text)}"


# ---------------------------------------------------------------------------
# Multi-Dataset Loaders (ClassEval / ClassEval-TDD / ClassEval-Pro)
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset(dataset_name: str) -> List[Dict[str, Any]]:
    mapping = {
        "ClassEval (100题)": REPO_DIR / "data_classeval_repo" / "data" / "ClassEval_data.json",
        "ClassEval-TDD (100题)": REPO_DIR / "classetdd_src" / "ClassEval-TDD.json",
        "ClassEval-Pro (300题)": REPO_DIR / "classevalpro_src" / "ClassEval-Pro-main" / "data.json",
    }
    path = mapping.get(dataset_name)
    if not path or not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    items = []
    for t in raw:
        if dataset_name.startswith("ClassEval-TDD"):
            pub_test = t.get("public_test_code", "") or ""
            priv_test = (
                (t.get("private_test_code", "") or "")
                + "\n\n"
                + (t.get("private_class_test_code", "") or "")
            ).strip()
            items.append(
                {
                    "task_id": t["task_id"],
                    "class_name": t["class_name"],
                    "skeleton": t["skeleton"],
                    "test": pub_test if pub_test.strip() else priv_test,
                    "private_test": priv_test,
                    "has_private": bool(priv_test),
                }
            )
        else:
            items.append(
                {
                    "task_id": t["task_id"],
                    "class_name": t["class_name"],
                    "skeleton": t["skeleton"],
                    "test": t.get("test", ""),
                    "private_test": "",
                    "has_private": False,
                }
            )
    return items


@st.cache_data
def load_csv_if_exists(rel_path: str) -> Optional[pd.DataFrame]:
    p = REPO_DIR / rel_path
    if not p.exists():
        return None
    return pd.read_csv(p)


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------
def init_state():
    defaults = {
        "loaded_key": "",
        "pending_state": {},
        "wb_dataset": "ClassEval (100题)",
        "wb_task_id": "",
        "wb_class_name": "",
        "wb_prompt": "",
        "wb_test": "",
        "wb_private_test": "",
        "wb_orig_act": "",
        "wb_orig_sm": "",
        "wb_act": "",
        "wb_sm": "",
        "wb_code": "",
        "wb_test_status": "not_run",  # not_run | passed | failed | timeout
        "wb_test_log": "",
        "wb_diag": None,
        "wb_private_status": "not_run",
        "wb_private_log": "",
        "wb_history": [],  # list of step dicts
        "wb_token_log": [],  # list of token usage dicts
        "wb_error_ctx": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    # Apply any deferred widget updates BEFORE widgets are instantiated
    pending = st.session_state.get("pending_state")
    if pending:
        for k, v in pending.items():
            st.session_state[k] = v
        st.session_state["pending_state"] = {}


def defer_state(**kwargs):
    """Queue state updates to be applied cleanly before widgets instantiate on next rerun."""
    st.session_state["pending_state"].update(kwargs)


def get_latest(key: str, default: str = "") -> str:
    """Read the most recent value (pending deferred update if any, else session_state)."""
    if key in st.session_state.get("pending_state", {}):
        return st.session_state["pending_state"][key]
    return st.session_state.get(key, default)


def load_task_into_state(dataset_name: str, task: Dict[str, Any]):
    st.session_state["loaded_key"] = f"{dataset_name}::{task['task_id']}"
    st.session_state["wb_dataset"] = dataset_name
    st.session_state["wb_task_id"] = task["task_id"]
    st.session_state["wb_class_name"] = task["class_name"]
    st.session_state["wb_prompt"] = task["skeleton"]
    st.session_state["wb_test"] = task["test"]
    st.session_state["wb_private_test"] = task.get("private_test", "")
    st.session_state["wb_orig_act"] = ""
    st.session_state["wb_orig_sm"] = ""
    st.session_state["wb_act"] = ""
    st.session_state["wb_sm"] = ""
    st.session_state["wb_code"] = ""
    st.session_state["wb_test_status"] = "not_run"
    st.session_state["wb_test_log"] = ""
    st.session_state["wb_diag"] = None
    st.session_state["wb_private_status"] = "not_run"
    st.session_state["wb_private_log"] = ""
    st.session_state["wb_history"] = []
    st.session_state["wb_token_log"] = []
    st.session_state["wb_error_ctx"] = ""


def record_history(step_name: str, detail: str, tokens: int, latency: float, pass_info: str = "-"):
    st.session_state["wb_history"].append(
        {
            "步骤序号": len(st.session_state["wb_history"]) + 1,
            "白盒操作": step_name,
            "说明": detail,
            "本次 Token": tokens,
            "单测结果": pass_info,
            "耗时 (s)": round(latency, 2),
        }
    )


def get_llm_client(base_url: str, api_key: str):
    if not base_url.strip() or not api_key.strip():
        raise ValueError("请先在左侧边栏填写有效的 API Base URL 和 API Key（本地 Ollama 可直接使用默认配置）。")
    os.environ["VSYS_BASE_URL"] = base_url.strip()
    os.environ["VSYS_API_KEY"] = api_key.strip()
    cfg = copy.deepcopy(get_config(str(REPO_DIR / "settings.ini")))
    return get_client(cfg), cfg


# ---------------------------------------------------------------------------
# White-Box Atomic Operations (Each Callable Step-by-Step by User)
# ---------------------------------------------------------------------------
def step_generate_sysml(
    base_url: str,
    api_key: str,
    model_name: str,
    gen_activity: bool = True,
    gen_state: bool = True,
    with_error_feedback: bool = False,
):
    client, cfg = get_llm_client(base_url, api_key)
    prev_cwd = os.getcwd()
    os.chdir(REPO_DIR)
    t0 = time.time()
    try:
        problem = {
            "task_id": st.session_state["wb_task_id"] or "Custom",
            "class_name": get_latest("wb_class_name"),
            "prompt": get_latest("wb_prompt"),
            "sysml_activity": get_latest("wb_act") or None,
            "state_machine": get_latest("wb_sm") or None,
            "error_additional_text": st.session_state["wb_error_ctx"] if with_error_feedback else "",
            "token_usage": [],
        }
        names = []
        updates = {}
        failures = []
        if gen_activity:
            generate_sysml_activity_diagram(
                client, problem, model_name, cfg, additional_text=with_error_feedback
            )
            act = (problem.get("sysml_activity") or "").strip()
            if not act or act.startswith("extract "):
                failures.append("活动图生成/提取失败")
            else:
                updates["wb_act"] = act
                if not st.session_state["wb_orig_act"]:
                    updates["wb_orig_act"] = act
                names.append("活动图")
        if gen_state:
            generate_state_machine_diagram(
                client, problem, model_name, cfg, additional_text=with_error_feedback
            )
            sm = (problem.get("state_machine") or "").strip()
            if not sm or sm.startswith("extract "):
                failures.append("状态机图生成/提取失败")
            else:
                updates["wb_sm"] = sm
                if not st.session_state["wb_orig_sm"]:
                    updates["wb_orig_sm"] = sm
                names.append("状态机图")

        usage = problem.get("token_usage", [])
        st.session_state["wb_token_log"].extend(usage)
        tok = sum(int(u.get("total_tokens", 0) or 0) for u in usage)

        if failures and not updates:
            hint = (
                "（当前 Token 为 0，说明模型接口未连通：若使用本地 Ollama，请确认 Ollama 服务已启动且已拉取模型；"
                "若使用云端模型，请检查左侧 Base URL、API Key 与模型名称。）"
                if tok == 0
                else "（模型已返回内容但未包含合法的 @startuml...@enduml 代码块。）"
            )
            raise RuntimeError(f"{'、'.join(failures)}。{hint}")

        defer_state(**updates)
        tag = "带测试反馈修订 SysML" if with_error_feedback else "生成 SysML 行为视图"
        detail = " + ".join(names) + (f"（部分失败：{', '.join(failures)}）" if failures else "")
        record_history(tag, detail, tok, time.time() - t0)
    finally:
        os.chdir(prev_cwd)


def step_run_tests(code: str, test_code: str, is_private: bool = False) -> Tuple[str, dict, str]:
    t0 = time.time()
    status, raw_log = run_unittest(code, test_code)
    _, _, methods = parse_class_methods(code, st.session_state["wb_class_name"])
    diag = parse_unittest_output(
        raw_log,
        class_methods=set(methods.keys()) if methods else None,
        class_name=st.session_state["wb_class_name"],
    )
    if is_private:
        st.session_state["wb_private_status"] = status
        st.session_state["wb_private_log"] = raw_log
        record_history(
            "私有测试集终验",
            f"错误类型: {diag['error_kind']}",
            0,
            time.time() - t0,
            f"{diag['n_pass']}/{diag['n_run']} ({status})",
        )
    else:
        st.session_state["wb_test_status"] = status
        st.session_state["wb_test_log"] = raw_log
        st.session_state["wb_diag"] = diag
        if status != "passed":
            st.session_state["wb_error_ctx"] = (
                f"Unit test failed ({diag['error_kind']}, {diag['n_pass']}/{diag['n_run']} passed):\n"
                f"{diag['summary'] or raw_log[-1000:]}"
            )
        else:
            st.session_state["wb_error_ctx"] = ""
        record_history(
            "沙箱单元测试验证",
            f"错误类型: {diag['error_kind']}",
            0,
            time.time() - t0,
            f"{diag['n_pass']}/{diag['n_run']} ({status})",
        )
    return status, diag, raw_log


def step_generate_code(
    base_url: str,
    api_key: str,
    model_name: str,
    use_sysml: bool = True,
    with_error_feedback: bool = False,
    use_compaction: bool = True,
):
    client, cfg = get_llm_client(base_url, api_key)
    prev_cwd = os.getcwd()
    os.chdir(REPO_DIR)
    t0 = time.time()
    try:
        raw_prompt = get_latest("wb_prompt")
        prompt_text = normalize_spec(raw_prompt) if use_compaction else raw_prompt
        cur_act = get_latest("wb_act").strip()
        cur_sm = get_latest("wb_sm").strip()
        cur_code = get_latest("wb_code").strip()
        problem = {
            "task_id": st.session_state["wb_task_id"] or "Custom",
            "class_name": get_latest("wb_class_name"),
            "prompt": prompt_text,
            "sysml_activity": (cur_act if use_sysml else None) or None,
            "state_machine": (cur_sm if use_sysml else None) or None,
            "token_usage": [],
        }
        add_txt = st.session_state["wb_error_ctx"] if with_error_feedback else ""
        if with_error_feedback and cur_code:
            add_txt = (
                f"Previous implementation:\n```python\n{cur_code}\n```\n\n"
                f"{add_txt}\nPlease fix the issues and output the complete corrected Python class."
            )

        raw = generate_completion(
            client,
            problem,
            model_name,
            "generate_function_code",
            cfg,
            additional_text=add_txt,
        )
        if str(raw).strip() == "Error generating completion":
            raise RuntimeError(
                "模型请求失败（Error generating completion）。请先点击左侧「🔌 测试模型连接」检查本地 Ollama 是否启动，或确认云端 Base URL / API Key 有效。"
            )
        code = extract_code_block(str(raw)) or str(raw).strip()
        defer_state(wb_code=code)

        usage = problem.get("token_usage", [])
        st.session_state["wb_token_log"].extend(usage)
        tok = sum(int(u.get("total_tokens", 0) or 0) for u in usage)

        if with_error_feedback:
            label = "全类代码协同修复（含 SysML）" if use_sysml else "全类代码迭代修复（无图）"
        else:
            label = "基于 SysML 双图生成代码" if use_sysml else "直接生成初始代码（无图）"

        pass_info = "-"
        if st.session_state["wb_test"].strip():
            status, diag, _ = step_run_tests(code, st.session_state["wb_test"])
            pass_info = f"{diag['n_pass']}/{diag['n_run']} ({status})"
        record_history(label, f"生成 {len(code.splitlines())} 行代码", tok, time.time() - t0, pass_info)
    finally:
        os.chdir(prev_cwd)


def step_ast_local_repair(
    base_url: str,
    api_key: str,
    model_name: str,
    target_method: str,
    include_sysml: bool = True,
):
    client, cfg = get_llm_client(base_url, api_key)
    t0 = time.time()
    code = get_latest("wb_code")
    cls_name = get_latest("wb_class_name")
    _, _, methods = parse_class_methods(code, cls_name)
    if target_method not in methods:
        raise ValueError(f"当前代码中未找到方法 `{target_method}`，无法执行 AST 局部替换。")

    graph = build_method_graph(methods)
    ctx = build_minimal_class_context(methods, graph, target_method)
    method_src = ast.unparse(methods[target_method])
    err_txt = st.session_state["wb_error_ctx"] or "Fix failing unit tests for this method."

    sysml_hint = ""
    if include_sysml:
        if get_latest("wb_act").strip():
            sysml_hint += f"\nSysML Activity Diagram:\n{get_latest('wb_act').strip()}\n"
        if get_latest("wb_sm").strip():
            sysml_hint += f"\nSysML State Machine Diagram:\n{get_latest('wb_sm').strip()}\n"

    prompt = (
        f"You are performing AST-guided method-level repair on Python class `{cls_name}`.\n"
        f"Minimal class context:\n```python\n{ctx}\n```\n"
        f"{sysml_hint}"
        f"Target failing method `{target_method}`:\n```python\n{method_src}\n```\n"
        f"Structured unit test failure:\n{err_txt}\n\n"
        f"Output ONLY the corrected Python method `def {target_method}(...):` inside a ```python``` block."
    )
    messages = [
        {"role": "system", "content": "You are an expert Python software engineer performing surgical method-level repair."},
        {"role": "user", "content": prompt},
    ]
    res = generate_one_completion(
        client,
        messages,
        cfg,
        model_name,
        generate_type="generate_function_code",
        max_tokens_override=800,
    )
    if str(res).strip() == "Error generating completion":
        raise RuntimeError("模型请求失败，请检查左侧模型连接配置。")
    usage_entry = {
        "phase": f"ast_local_repair:{target_method}",
        "prompt_tokens": int(getattr(res.usage, "prompt_tokens", 0) or 0) if res.usage else 0,
        "completion_tokens": int(getattr(res.usage, "completion_tokens", 0) or 0) if res.usage else 0,
        "total_tokens": int(getattr(res.usage, "total_tokens", 0) or 0) if res.usage else 0,
        "finish_reason": res.finish_reason,
    }
    st.session_state["wb_token_log"].append(usage_entry)

    patch = extract_code_block(str(res))
    spliced = splice_method_into_class(code, cls_name, target_method, patch or "")
    if not spliced:
        record_history(
            "AST 方法级局部修复",
            f"方法 {target_method} 补丁解析失败，保持原代码",
            usage_entry["total_tokens"],
            time.time() - t0,
            "patch_failed",
        )
        raise RuntimeError("模型返回的局部方法补丁无法通过 AST 语法解析，已自动保持原代码不变。")

    defer_state(wb_code=spliced)
    pass_info = "-"
    if st.session_state["wb_test"].strip():
        status, diag, _ = step_run_tests(spliced, st.session_state["wb_test"])
        pass_info = f"{diag['n_pass']}/{diag['n_run']} ({status})"
    record_history(
        "AST 方法级局部修复",
        f"精准替换方法 `{target_method}`",
        usage_entry["total_tokens"],
        time.time() - t0,
        pass_info,
    )


def step_auto_iterate(
    base_url: str,
    api_key: str,
    model_name: str,
    max_auto_rounds: int = 4,
    use_compaction: bool = True,
):
    """One-click white-box iterative repair with monotonic best-code tracking."""
    best_code = get_latest("wb_code")
    best_diag = st.session_state.get("wb_diag") or {}
    best_pass = int(best_diag.get("n_pass", 0) or 0)
    best_status = st.session_state.get("wb_test_status", "failed")
    best_log = st.session_state.get("wb_test_log", "")

    for rd in range(1, max_auto_rounds + 1):
        if st.session_state["wb_test_status"] == "passed":
            best_code = get_latest("wb_code")
            best_diag = st.session_state.get("wb_diag") or {}
            best_status = "passed"
            best_log = st.session_state.get("wb_test_log", "")
            break

        code = get_latest("wb_code")
        raw_log = st.session_state["wb_test_log"]
        diag = st.session_state.get("wb_diag") or {}

        # 1. Zero-token import fix if applicable
        if diag.get("error_kind") == "syntax_import":
            fixed = auto_fix_missing_imports(code, raw_log)
            if fixed:
                defer_state(wb_code=fixed)
                status, new_diag, new_log = step_run_tests(fixed, get_latest("wb_test"))
                if status == "passed" or new_diag.get("n_pass", 0) >= best_pass:
                    best_code, best_diag, best_pass, best_status, best_log = (
                        fixed, new_diag, new_diag.get("n_pass", 0), status, new_log
                    )
                if status == "passed":
                    break
                diag = new_diag
                code = fixed

        # 2. Decide between AST method-level repair vs SysML-guided full repair
        _, _, cur_methods = parse_class_methods(code, get_latest("wb_class_name"))
        cur_graph = build_method_graph(cur_methods) if cur_methods else {}
        target_m = select_target_method(diag, cur_methods, cur_graph) if cur_methods else None
        fail_ms = [m for m in diag.get("method_failures", {}) if m != "__class__"]

        did_local = False
        if (
            target_m
            and len(fail_ms) <= 2
            and diag.get("error_kind") not in ("state_cross_method", "syntax_import")
            and rd < max_auto_rounds
        ):
            try:
                step_ast_local_repair(base_url, api_key, model_name, target_m, include_sysml=True)
                did_local = True
            except Exception:
                did_local = False

        if not did_local:
            # 3. Escalate to SysML revision (if not yet generated or mid-round) + full coordinated repair
            if (not get_latest("wb_act").strip() and not get_latest("wb_sm").strip()) or rd == 2:
                try:
                    step_generate_sysml(
                        base_url, api_key, model_name, gen_activity=True, gen_state=True, with_error_feedback=True
                    )
                except Exception:
                    pass

            step_generate_code(
                base_url,
                api_key,
                model_name,
                use_sysml=bool(get_latest("wb_act").strip() or get_latest("wb_sm").strip()),
                with_error_feedback=True,
                use_compaction=use_compaction,
            )

        # Monotonic best-code guard
        cand_code = get_latest("wb_code")
        cand_diag = st.session_state.get("wb_diag") or {}
        cand_pass = int(cand_diag.get("n_pass", 0) or 0)
        cand_status = st.session_state.get("wb_test_status", "failed")
        cand_log = st.session_state.get("wb_test_log", "")
        if cand_status == "passed" or cand_pass >= best_pass:
            best_code, best_diag, best_pass, best_status, best_log = (
                cand_code, cand_diag, cand_pass, cand_status, cand_log
            )
            if cand_status == "passed":
                break

    # Restore the best code observed across all rounds
    defer_state(wb_code=best_code)
    st.session_state["wb_diag"] = best_diag
    st.session_state["wb_test_status"] = best_status
    st.session_state["wb_test_log"] = best_log


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_method_coupling(graph: Dict[str, Dict[str, Any]], class_name: str):
    names = list(graph.keys())
    if not names:
        return None
    branches = [graph[m]["branches"] for m in names]
    rw_counts = [len(set(graph[m]["read"]) | set(graph[m]["write"])) for m in names]
    rel_counts = [len(graph[m]["related"]) for m in names]

    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.42 * len(names) + 1.0)))
    y = range(len(names))
    h = 0.26
    ax.barh([i - h for i in y], branches, height=h, label="控制流分支数", color="#2563EB")
    ax.barh(list(y), rw_counts, height=h, label="共享属性读写数 (self.*)", color="#10B981")
    ax.barh([i + h for i in y], rel_counts, height=h, label="耦合关联方法数", color="#F59E0B")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("结构指标计数")
    ax.set_title(f"类 {class_name} AST 方法级复杂度与耦合图", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_pareto_4models(df: pd.DataFrame):
    macro = df[df["dataset"].str.contains("Macro", case=False, na=False)].copy()
    if macro.empty:
        return None
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444"]
    for idx, (_, row) in enumerate(macro.iterrows()):
        c = colors[idx % len(colors)]
        m_name = str(row["model"])
        d_tok = float(row["direct_tokens"]) / 1e6
        c_tok = float(row["cascaded_tokens"]) / 1e6
        d_pass = float(row["direct_pct"])
        c_pass = float(row["cascaded_pct"])
        ax.scatter(d_tok, d_pass, s=90, marker="o", facecolors="none", edgecolors=c, linewidths=2)
        ax.scatter(c_tok, c_pass, s=110, marker="^", color=c, label=f"{m_name} (Cascaded)")
        ax.annotate(
            "",
            xy=(c_tok, c_pass),
            xytext=(d_tok, d_pass),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.8, alpha=0.85),
        )
        ax.text(c_tok, c_pass + 1.1, f"{m_name}\n+{row['gain_pp']:.1f}pp", fontsize=8, ha="center", color=c)
    ax.set_xlabel("总 Token 消耗（百万 Tokens，越左越省）")
    ax.set_ylabel("三基准宏平均 Pass@1（%，越高越准）")
    ax.set_title("多模型成本-精度帕累托改进对比（空心圆：Direct → 实心三角：Cascaded）", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_ablation_frontier(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    tok_k = df["total_tokens"].astype(float) / 1000.0
    pass_pct = df["pass_pct"].astype(float)
    for _, row in df.iterrows():
        v = str(row["variant"])
        x = float(row["total_tokens"]) / 1000.0
        y = float(row["pass_pct"])
        is_key = ("Cascaded (Full)" in v) or ("Tier-2 Full" in v) or ("Direct" in v)
        color = (
            "#DC2626"
            if "Tier-2 Full" in v
            else ("#2563EB" if "Cascaded (Full)" in v else ("#6B7280" if "Direct" in v else "#10B981"))
        )
        ax.scatter(x, y, s=(180 if is_key else 80), color=color, marker=("*" if is_key else "o"), zorder=4)
        ax.text(x + 1.5, y + 0.35, f"{v} ({y:.0f}%)", fontsize=8)
    ax.set_xlabel("ClassEval 100 题总 Token 消耗（千 Tokens）")
    ax.set_ylabel("ClassEval Pass@1（%）")
    ax.set_title("核心组件消融与帕累托工作点对比（Qwen3.8-Flash）", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlim(min(tok_k) - 10, max(tok_k) + 38)
    ax.set_ylim(min(pass_pct) - 2, max(pass_pct) + 3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="VSysAgent 白盒代码生成工作台",
        page_icon="🧩",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
        .stMetric { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 8px 12px; }
        .step-pill { display: inline-block; padding: 6px 12px; border-radius: 18px; font-size: 13px; font-weight: 600; margin-right: 6px; }
        .step-done { background-color: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
        .step-todo { background-color: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🧩 VSysAgent：基于 SysML 的自适应白盒代码生成与验证平台")

    # ==================== Sidebar: Model & 3-Dataset Selector ====================
    with st.sidebar:
        st.header("🤖 模型后端配置")
        preset = st.selectbox(
            "选择本地或云端模型",
            [
                "本地 Ollama (qwen2.5-coder:7b)",
                "Qwen3.8-Flash (云端)",
                "DeepSeek-V4.1-Flash (云端)",
                "Kimi K2.5 (云端)",
                "自定义 OpenAI 兼容接口",
            ],
            index=0,
        )
        default_url = os.environ.get("VSYS_BASE_URL", "")
        default_key = os.environ.get("VSYS_API_KEY", "")
        default_model = "qwen2.5-coder:7b"

        if preset == "本地 Ollama (qwen2.5-coder:7b)":
            default_url = "http://127.0.0.1:11434/v1"
            default_key = "ollama"
            default_model = "qwen2.5-coder:7b"
        elif preset == "Qwen3.8-Flash (云端)":
            default_url = default_url or "https://dashscope.aliyuncs.com/compatible-mode/v1"
            default_model = "qwen3.8-flash"
        elif preset == "DeepSeek-V4.1-Flash (云端)":
            default_url = default_url or "https://api.deepseek.com/v1"
            default_model = "deepseek-v4.1-flash"
        elif preset == "Kimi K2.5 (云端)":
            default_url = default_url or "https://api.moonshot.cn/v1"
            default_model = "kimi-k2.5"

        base_url = st.text_input("API Base URL", value=default_url)
        api_key = st.text_input("API Key", value=default_key, type="password")
        model_name = st.text_input("模型名称 (Model ID)", value=default_model)
        if st.button("🔌 测试模型连接", width="stretch"):
            try:
                client, _ = get_llm_client(base_url, api_key)
                with st.spinner("正在检测模型连通性..."):
                    resp = client.chat.completions.create(
                        model=model_name.strip(),
                        messages=[{"role": "user", "content": "Reply OK"}],
                        max_tokens=8,
                        timeout=45.0,
                    )
                reply = (resp.choices[0].message.content or "").strip() if resp.choices else ""
                st.success(f"连接成功！模型回复：`{reply or 'OK'}`")
            except Exception as exc:
                st.error(f"连接失败：{type(exc).__name__}: {exc}")

        st.divider()
        st.header("📚 三数据集任务选择")
        dataset_choice = st.selectbox(
            "选择基准数据集",
            [
                "ClassEval (100题)",
                "ClassEval-TDD (100题)",
                "ClassEval-Pro (300题)",
                "自定义类骨架",
            ],
            index=0,
        )

        if dataset_choice != "自定义类骨架":
            ds_items = load_dataset(dataset_choice)
            if ds_items:
                labels = [f"{t['task_id']} — {t['class_name']}" for t in ds_items]
                sel_label = st.selectbox(f"选择题目（共 {len(ds_items)} 题）", labels, index=0)
                sel_task = ds_items[labels.index(sel_label)]
                target_key = f"{dataset_choice}::{sel_task['task_id']}"
                if st.session_state["loaded_key"] != target_key:
                    load_task_into_state(dataset_choice, sel_task)
            else:
                st.warning(f"未找到数据集：{dataset_choice}")
        else:
            if st.session_state["loaded_key"] != "custom":
                load_task_into_state(
                    "自定义类骨架",
                    {
                        "task_id": "Custom_0",
                        "class_name": "BankAccount",
                        "skeleton": (
                            "class BankAccount:\n"
                            "    def __init__(self, balance: float = 0.0):\n"
                            "        self.balance = balance\n\n"
                            "    def deposit(self, amount: float) -> float:\n"
                            '        """Deposit positive amount and return updated balance."""\n'
                            "        pass\n\n"
                            "    def withdraw(self, amount: float) -> float:\n"
                            '        """Withdraw amount if balance is sufficient, else raise ValueError."""\n'
                            "        pass\n"
                        ),
                        "test": (
                            "import unittest\n\n"
                            "class TestBankAccount(unittest.TestCase):\n"
                            "    def test_ops(self):\n"
                            "        acc = BankAccount(100)\n"
                            "        self.assertEqual(acc.deposit(50), 150)\n"
                            "        self.assertEqual(acc.withdraw(40), 110)\n"
                            "        with self.assertRaises(ValueError):\n"
                            "            acc.withdraw(200)\n"
                        ),
                        "private_test": "",
                    },
                )
                st.session_state["loaded_key"] = "custom"

        st.divider()
        st.header("📈 当前会话实时统计")
        tot_tok = sum(int(u.get("total_tokens", 0) or 0) for u in st.session_state["wb_token_log"])
        st.metric("累计操作步数", len(st.session_state["wb_history"]))
        st.metric("累计 Token 消耗", f"{tot_tok:,}")
        if st.button("🔄 重置当前题目流程", width="stretch"):
            st.session_state["loaded_key"] = ""
            st.rerun()

    # ==================== White-Box Pipeline Progress Bar ====================
    s1_done = bool(st.session_state["wb_prompt"].strip())
    s2_done = bool(st.session_state["wb_act"].strip() or st.session_state["wb_sm"].strip())
    s3_done = bool(st.session_state["wb_code"].strip())
    s4_done = st.session_state["wb_test_status"] != "not_run"
    s5_done = st.session_state["wb_test_status"] == "passed"

    def pill(text: str, done: bool) -> str:
        cls = "step-done" if done else "step-todo"
        icon = "✓" if done else "○"
        return f'<span class="step-pill {cls}">{icon} {text}</span>'

    st.markdown(
        pill("Step 1 任务与路径选择", s1_done)
        + " → "
        + pill("Step 2 SysML 双图与人工修订", s2_done)
        + " → "
        + pill("Step 3 代码生成与编辑", s3_done)
        + " → "
        + pill("Step 4 单测验证与可控迭代", s4_done)
        + " → "
        + pill("Step 5 有效代码交付", s5_done),
        unsafe_allow_html=True,
    )
    st.write("")

    # ==================== Main Tabs ====================
    tab_pipe, tab_dash = st.tabs(["🔬 分步可控白盒生成流水线", "📊 论文多模型帕累托与消融看板"])

    with tab_pipe:
        # -------------------------------------------------------------------
        # STEP 1: Input, Complexity Analysis & Path Decision
        # -------------------------------------------------------------------
        with st.expander(
            f"Step 1：任务输入、复杂度分析与路径选择（当前：{st.session_state['wb_dataset']} / {st.session_state['wb_task_id']} — {st.session_state['wb_class_name']}）",
            expanded=True,
        ):
            c1, c2 = st.columns([3, 2])
            with c1:
                st.text_input("目标类名 (class_name)", key="wb_class_name")
                st.text_area("类骨架与需求规格 (Prompt)", key="wb_prompt", height=230)
            with c2:
                st.text_area("单元测试套件 (unittest，用于迭代验证)", key="wb_test", height=298)

            feats = complexity_features(st.session_state["wb_prompt"])
            c_score = complexity_score(st.session_state["wb_prompt"])
            compacted = normalize_spec(st.session_state["wb_prompt"])
            saved_pct = (
                100.0 * max(0, len(st.session_state["wb_prompt"]) - len(compacted)) / len(st.session_state["wb_prompt"])
                if st.session_state["wb_prompt"]
                else 0.0
            )
            route_advice = (
                "建议走【路径 B：SysML 双图白盒建模】"
                if (feats["def"] >= 4 or feats["kw"] >= 6 or c_score >= 35)
                else "建议走【路径 A：直接生成代码（低开销）】"
            )

            mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
            mc1.metric("字符数", feats["chars"], f"精简 -{saved_pct:.1f}%")
            mc2.metric("行数", feats["lines"])
            mc3.metric("控制关键字", feats["kw"])
            mc4.metric("方法数", feats["def"])
            mc5.metric("复杂度评分", f"{c_score:.1f}")
            mc6.metric("自适应路由建议", "SysML 双图" if "路径 B" in route_advice else "直接生成")

            use_compaction = st.checkbox("生成代码时启用无损规格精简（省输入 Token）", value=True)
            p_b1, p_b2 = st.columns(2)
            if p_b1.button("⚡ 路径 A：直接生成初始代码（跳过 SysML）", width="stretch"):
                try:
                    with st.spinner(f"正在调用 {model_name} 直接生成初始代码并执行单测..."):
                        step_generate_code(
                            base_url, api_key, model_name, use_sysml=False, with_error_feedback=False, use_compaction=use_compaction
                        )
                    st.success("路径 A 执行完成！请向下查看 Step 3 代码与 Step 4 单测结果。")
                    st.rerun()
                except Exception as e:
                    st.error(f"执行失败：{e}")

            if p_b2.button("📐 路径 B：生成 SysML 双视图（进入白盒建模）", type="primary", width="stretch"):
                try:
                    with st.spinner(f"正在调用 {model_name} 生成 SysML 活动图与状态机图..."):
                        step_generate_sysml(base_url, api_key, model_name, gen_activity=True, gen_state=True)
                    st.success("SysML 双图已生成！请在下方 Step 2 检查或人工修改双图，再驱动代码生成。")
                    st.rerun()
                except Exception as e:
                    st.error(f"生成 SysML 双图失败：{e}")

        # -------------------------------------------------------------------
        # STEP 2: SysML Dual Diagrams & Human-in-the-Loop Editing
        # -------------------------------------------------------------------
        with st.expander("Step 2：SysML 双视图生成与人工白盒改进（可逐图生成、手工编辑与实时渲染）", expanded=True):
            ctl1, ctl2, ctl3, ctl4, ctl5 = st.columns([1.4, 1.4, 1.4, 1.2, 1.6])
            if ctl1.button("📐 单独生成活动图", width="stretch"):
                try:
                    with st.spinner("正在生成 SysML 活动图..."):
                        step_generate_sysml(base_url, api_key, model_name, gen_activity=True, gen_state=False)
                    st.rerun()
                except Exception as e:
                    st.error(f"生成失败：{e}")
            if ctl2.button("🔄 单独生成状态机图", width="stretch"):
                try:
                    with st.spinner("正在生成 SysML 状态机图..."):
                        step_generate_sysml(base_url, api_key, model_name, gen_activity=False, gen_state=True)
                    st.rerun()
                except Exception as e:
                    st.error(f"生成失败：{e}")
            if ctl3.button("📐 一键生成/重生成双图", width="stretch"):
                try:
                    with st.spinner("正在生成双视图 SysML..."):
                        step_generate_sysml(base_url, api_key, model_name, gen_activity=True, gen_state=True)
                    st.rerun()
                except Exception as e:
                    st.error(f"生成失败：{e}")
            if ctl4.button("↩️ 恢复原始图", width="stretch"):
                defer_state(wb_act=st.session_state["wb_orig_act"], wb_sm=st.session_state["wb_orig_sm"])
                st.rerun()
            render_svg = ctl5.toggle("实时渲染 PlantUML SVG", value=True)

            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**1. SysML 活动图（控制流 / 对象流）— 可直接修改**")
                st.text_area(
                    "活动图 PlantUML 源码",
                    key="wb_act",
                    height=220,
                    label_visibility="collapsed",
                )
                if st.session_state["wb_act"].strip():
                    if render_svg:
                        st.image(plantuml_svg_url(st.session_state["wb_act"]), caption="活动图实时预览 (SVG)")
                    st.download_button("⬇️ 导出活动图 (.puml)", st.session_state["wb_act"], "activity.puml")
            with d2:
                st.markdown("**2. SysML 状态机图（对象生命周期）— 可直接修改**")
                st.text_area(
                    "状态机图 PlantUML 源码",
                    key="wb_sm",
                    height=220,
                    label_visibility="collapsed",
                )
                if st.session_state["wb_sm"].strip():
                    if render_svg:
                        st.image(plantuml_svg_url(st.session_state["wb_sm"]), caption="状态机图实时预览 (SVG)")
                    st.download_button("⬇️ 导出状态机图 (.puml)", st.session_state["wb_sm"], "state_machine.puml")

            edited_flag = (
                st.session_state["wb_act"].strip() != st.session_state["wb_orig_act"].strip()
                or st.session_state["wb_sm"].strip() != st.session_state["wb_orig_sm"].strip()
            )
            if edited_flag and (st.session_state["wb_act"].strip() or st.session_state["wb_sm"].strip()):
                st.info("✏️ 已检测到你对 SysML 双图进行了人工修订！点击下方 Step 3 按钮即可按修订后的双图生成代码。")

        # -------------------------------------------------------------------
        # STEP 3: Code Generation & Manual Code Inspection / AST Coupling
        # -------------------------------------------------------------------
        with st.expander("Step 3：类级代码生成、人工微调与 AST 结构分析", expanded=True):
            g1, g2 = st.columns(2)
            if g1.button("💻 基于当前 SysML 双图（含人工修改）生成代码", type="primary", width="stretch"):
                if not st.session_state["wb_act"].strip() and not st.session_state["wb_sm"].strip():
                    st.warning("当前 SysML 双图为空，请先在 Step 2 生成或手写至少一张图，或点击右侧直接生成。")
                else:
                    try:
                        with st.spinner(f"正在基于当前 SysML 双图调用 {model_name} 生成类代码并验证..."):
                            step_generate_code(
                                base_url, api_key, model_name, use_sysml=True, with_error_feedback=False, use_compaction=use_compaction
                            )
                        st.rerun()
                    except Exception as e:
                        st.error(f"代码生成失败：{e}")
            if g2.button("💻 仅基于类骨架直接生成代码（不使用双图）", width="stretch"):
                try:
                    with st.spinner(f"正在调用 {model_name} 直接生成类代码并验证..."):
                        step_generate_code(
                            base_url, api_key, model_name, use_sysml=False, with_error_feedback=False, use_compaction=use_compaction
                        )
                    st.rerun()
                except Exception as e:
                    st.error(f"代码生成失败：{e}")

            code_c1, code_c2 = st.columns([3, 2])
            with code_c1:
                st.markdown("**当前生成的类级 Python 代码（支持人工微调）**")
                st.text_area(
                    "Python 类代码",
                    key="wb_code",
                    height=300,
                    label_visibility="collapsed",
                )
            with code_c2:
                st.markdown("**AST 类内方法与状态耦合分析**")
                inspect_src = st.session_state["wb_code"].strip() or st.session_state["wb_prompt"].strip()
                _, _, ast_methods = parse_class_methods(inspect_src, st.session_state["wb_class_name"])
                if ast_methods:
                    g_map = build_method_graph(ast_methods)
                    ast_rows = [
                        {
                            "方法": mn,
                            "分支": info["branches"],
                            "读/写 self.*": ", ".join(sorted(set(info["read"]) | set(info["write"]))) or "—",
                            "调用": ", ".join(info["call"]) or "—",
                        }
                        for mn, info in g_map.items()
                    ]
                    st.dataframe(pd.DataFrame(ast_rows), width="stretch", hide_index=True, height=298)
                else:
                    st.caption("尚未解析到合法的类方法 AST。")

        # -------------------------------------------------------------------
        # STEP 4: Unit-Test Sandbox & Controlled Step-by-Step Iterative Repair
        # -------------------------------------------------------------------
        with st.expander("Step 4：单元测试沙箱验证与白盒可控迭代修复", expanded=True):
            t_b1, t_b2 = st.columns([2, 2])
            if t_b1.button("🧪 执行单元测试沙箱验证", type="primary", width="stretch"):
                if not st.session_state["wb_code"].strip():
                    st.warning("当前还没有代码，请先在 Step 1 或 Step 3 生成代码。")
                elif not st.session_state["wb_test"].strip():
                    st.warning("单元测试套件为空。")
                else:
                    step_run_tests(st.session_state["wb_code"], st.session_state["wb_test"])
                    st.rerun()

            if st.session_state["wb_private_test"].strip():
                if t_b2.button("🔒 运行 ClassEval-TDD 私有测试集终验（防泄漏）", width="stretch"):
                    if not st.session_state["wb_code"].strip():
                        st.warning("当前还没有代码。")
                    else:
                        step_run_tests(
                            st.session_state["wb_code"], st.session_state["wb_private_test"], is_private=True
                        )
                        st.rerun()

            diag = st.session_state.get("wb_diag")
            status = st.session_state["wb_test_status"]
            if status != "not_run" and diag:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("当前单测状态", "✅ 全部通过" if status == "passed" else "❌ 未通过")
                k2.metric("通过用例数", f"{diag['n_pass']} / {diag['n_run']}")
                k3.metric("自动归类错误类型", diag["error_kind"])
                fail_ms = [m for m in diag.get("method_failures", {}).keys() if m != "__class__"]
                k4.metric("定位出错方法", ", ".join(fail_ms[:3]) if fail_ms else "无")

                if status != "passed":
                    st.markdown("**压缩后的结构化错误反馈摘要**")
                    st.code(diag["summary"] or st.session_state["wb_test_log"][-1000:], language="text")

                    auto_c1, auto_c2 = st.columns([1.2, 3.8])
                    max_auto_r = auto_c1.number_input("最大修复轮数", min_value=1, max_value=6, value=4, step=1)
                    if auto_c2.button(
                        f"🔧 一键白盒修复并输出最终代码（至多 {int(max_auto_r)} 轮，通过即早停）",
                        type="primary",
                        width="stretch",
                    ):
                        try:
                            with st.spinner(
                                f"正在自动执行白盒迭代修复（至多 {int(max_auto_r)} 轮：Import补全 → AST局部修复 → SysML双图协同修复）..."
                            ):
                                step_auto_iterate(
                                    base_url,
                                    api_key,
                                    model_name,
                                    max_auto_rounds=int(max_auto_r),
                                    use_compaction=use_compaction,
                                )
                            st.rerun()
                        except Exception as e:
                            st.error(f"一键修复出错：{e}")

            if st.session_state["wb_private_status"] != "not_run":
                p_ok = st.session_state["wb_private_status"] == "passed"
                if p_ok:
                    st.success("🔒 ClassEval-TDD 私有测试集终验：✅ 全部通过！")
                else:
                    st.error("🔒 ClassEval-TDD 私有测试集终验：❌ 未全部通过")
                    st.code(st.session_state["wb_private_log"][-1000:], language="text")

            if st.session_state["wb_history"]:
                st.markdown("**📜 白盒流程迭代轨迹（透明可追溯）**")
                st.dataframe(pd.DataFrame(st.session_state["wb_history"]), width="stretch", hide_index=True)

        # -------------------------------------------------------------------
        # STEP 5: Final Code Delivery & Export (Always shows best code once generated)
        # -------------------------------------------------------------------
        has_final_code = bool(st.session_state["wb_code"].strip())
        with st.expander("Step 5：最终代码输出与白盒过程报告导出", expanded=has_final_code):
            if has_final_code:
                cur_diag = st.session_state.get("wb_diag") or {}
                if s5_done:
                    st.success(
                        f"🎉 已通过全部单元测试（{cur_diag.get('n_pass', 0)}/{cur_diag.get('n_run', 0)}）！以下为最终有效代码（`{st.session_state['wb_class_name']}`）："
                    )
                else:
                    st.warning(
                        f"⚠️ 当前已保留单测通过率最高的最优代码（通过 {cur_diag.get('n_pass', 0)}/{cur_diag.get('n_run', 0)} 项）。"
                        "如需进一步提升，可回到 Step 2 人工改进 SysML 双图后重新生成，或切换更强的云端模型。"
                    )
                st.code(st.session_state["wb_code"], language="python", line_numbers=True)

                e1, e2, e3 = st.columns(3)
                e1.download_button(
                    "⬇️ 导出最终代码 (.py)",
                    data=st.session_state["wb_code"],
                    file_name=f"{st.session_state['wb_class_name']}.py",
                    mime="text/x-python",
                    width="stretch",
                )
                report_obj = {
                    "dataset": st.session_state["wb_dataset"],
                    "task_id": st.session_state["wb_task_id"],
                    "class_name": st.session_state["wb_class_name"],
                    "model": model_name,
                    "passed": s5_done,
                    "n_pass": cur_diag.get("n_pass", 0),
                    "n_run": cur_diag.get("n_run", 0),
                    "total_tokens": tot_tok,
                    "sysml_activity": st.session_state["wb_act"],
                    "state_machine": st.session_state["wb_sm"],
                    "history": st.session_state["wb_history"],
                    "token_usage": st.session_state["wb_token_log"],
                }
                e2.download_button(
                    "⬇️ 导出白盒审计报告 (.json)",
                    data=json.dumps(report_obj, ensure_ascii=False, indent=2),
                    file_name=f"{st.session_state['wb_class_name']}_whitebox_report.json",
                    mime="application/json",
                    width="stretch",
                )
                if st.session_state["wb_act"].strip() or st.session_state["wb_sm"].strip():
                    combined_puml = (
                        "' === Activity Diagram ===\n"
                        + st.session_state["wb_act"]
                        + "\n\n' === State Machine Diagram ===\n"
                        + st.session_state["wb_sm"]
                    )
                    e3.download_button(
                        "⬇️ 导出最终 SysML 双图 (.puml)",
                        data=combined_puml,
                        file_name=f"{st.session_state['wb_class_name']}_sysml.puml",
                        width="stretch",
                    )
            else:
                st.info("在上方完成代码生成或一键修复后，最终代码与一键导出按钮将在此直接展示。")

    # ==================== TAB 2: Paper Experiment Dashboard ====================
    with tab_dash:
        st.subheader("📊 多模型帕累托改进与组件消融复现看板")
        pareto_df = load_csv_if_exists("reports/pareto_master_4models.csv")
        ablation_df = load_csv_if_exists("reports/ablation_ch4_qwen38_classeval.csv")
        table3_df = load_csv_if_exists("reports/table3.csv")

        if pareto_df is not None:
            st.markdown("### 1. 四模型 × 三基准成本-精度帕累托对比（Direct vs. Cascaded）")
            fig_p = plot_pareto_4models(pareto_df)
            if fig_p is not None:
                st.pyplot(fig_p)
                plt.close(fig_p)
            st.dataframe(pareto_df, width="stretch", hide_index=True)

        if ablation_df is not None:
            st.markdown("### 2. 第 4 章核心组件消融与帕累托工作点（Qwen3.8-Flash · ClassEval）")
            fig_a = plot_ablation_frontier(ablation_df)
            if fig_a is not None:
                st.pyplot(fig_a)
                plt.close(fig_a)
            st.dataframe(ablation_df, width="stretch", hide_index=True)

        if table3_df is not None:
            st.markdown("### 3. 主流推理与修复基线对比（ClassEval · Qwen3.8-Flash）")
            st.dataframe(table3_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
