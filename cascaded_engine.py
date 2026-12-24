# -*- coding: utf-8 -*-
"""
Pareto-Optimal Cascaded Multi-Agent Engine for VSysAgent.

Implements four coordinated cost-accuracy co-optimization mechanisms:
  1. Cascaded Routing (Static Pre-screening + Dynamic Failure Escalation):
     All tasks start on a lightweight, lossless-compacted fast path (zero upfront
     modeling cost). Passing tasks early-stop in Round 1. Failed tasks first attempt
     low-cost local code repair and dynamically escalate to targeted SysML modeling
     only when failures persist and exhibit control-flow or shared-state complexity.
  2. On-Demand SysML View Selection & Update:
     Generates only the relevant compact SysML view (Activity for complex branching/
     control flow, State Machine for cross-method shared state, or Dual only when
     both fire). Subsequent rounds update diagrams only for structural/stateful
     failures — never for local syntax, import, type, or boundary bugs.
  3. Structured Error Feedback Compression (Traceback Cleaning + Sliding Window):
     Strips unittest framework frames, deduplicates identical root causes, extracts
     exact failing methods/lines/assertions, and maintains a compact sliding window
     over only the latest 1-2 rounds.
  4. AST-Guided Method-Level Local Repair with Monotonic Acceptance:
     After Round 1 generates the complete class, repair rounds localize failing
     methods via traceback + AST dependency graph, send only the target method spec,
     minimal coupled context, and compressed feedback, and splice the repaired
     method AST back into the class under a strict no-regression guard.

All metrics (prompt/completion/total/modeling/code tokens, rounds, pass_round,
route, escalation count, diagram count, latency) are recorded per task for
Pareto frontier and cumulative round analysis.
"""
import ast
import configparser
import json
import re
import textwrap
import time
from typing import Dict, List, Optional, Set, Tuple

from openai import OpenAI

from utils import build_code_prompt, generate_one_completion


# =============================================================================
# 1. Lossless Specification Normalization & Method-Spec Extraction
# =============================================================================

def normalize_spec(text: str) -> str:
    """
    Losslessly normalize a class specification to eliminate formatting bloat
    while preserving 100% of signatures, parameters, return semantics, edge-case
    constraints, and usage examples.
    Supports both Markdown specs (ClassEval-Pro) and Python skeletons (ClassEval/TDD).
    """
    text = (text or "").replace("\r\n", "\n").strip()
    if "# Class Name" in text and "# Methods" in text:
        return _normalize_markdown_spec(text)
    return _normalize_python_skeleton(text)


def _normalize_markdown_spec(text: str) -> str:
    lines: List[str] = []
    in_code = False
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            # Drop purely narrative comments inside example blocks while keeping
            # comments that specify return values, outputs, assertions, or errors.
            if s.startswith("#") and not re.search(
                r"return|output|result|->|==|!=|raise|error|expect|true|false|none|\[|\{",
                s, re.I,
            ):
                continue
            lines.append(raw.rstrip())
            continue
        if s == "# Class Name":
            lines.append("Class:")
            continue
        if s.startswith("# "):
            lines.append(s[2:].strip() + ":")
            continue
        if s.startswith("## ") or s.startswith("### "):
            sig = s.lstrip("# ").strip().strip("`")
            lines.append("def " + sig)
            continue
        s = re.sub(r"^-\s*\*\*Purpose\*\*:\s*", "", s)
        s = re.sub(r"^-\s*\*\*Parameters\*\*:\s*", "Args: ", s)
        s = re.sub(r"^-\s*\*\*Returns\*\*:\s*", "Ret: ", s)
        s = re.sub(r"^-\s*\*\*Example\*\*:\s*", "Ex:", s)
        if s in ("Args: None", "Args: None.", "Ret: None", "Ret: None."):
            continue
        s = s.replace("**", "").replace("`", "")
        lines.append(s)
    return "\n".join(lines).replace("Class:\n", "Class: ")


def _normalize_python_skeleton(text: str) -> str:
    """
    Lossless whitespace cleanup for Python skeletons.
    Preserves exact 4-space Python indentation and syntax so code-pretrained LLMs
    suffer zero Round-1 accuracy regression while still eliminating trailing spaces
    and redundant blank lines.
    """
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").splitlines()]
    out: List[str] = []
    for ln in lines:
        if not ln and (not out or not out[-1]):
            continue
        out.append(ln)
    return "\n".join(out).strip()


def _strip_doc_indent(snippet: str) -> str:
    """Compact excessive leading whitespace inside extracted method spec text (zero text loss)."""
    out = []
    for ln in snippet.splitlines():
        s = ln.strip()
        if not s:
            continue
        s = s.replace(":param ", "").replace(":return:", "->")
        out.append(s)
    return "\n".join(out)


def extract_method_spec(raw_spec: str, method_name: str, max_chars: int = 1000) -> str:
    """Extract the full compact specification snippet for a single method without truncating rules/examples."""
    norm = normalize_spec(raw_spec)
    # 1) Markdown-normalized spec: sections starting with "def method_name("
    pattern_md = rf"(?ms)^def\s+{re.escape(method_name)}\s*\(.*?(?=^def\s+\w+\s*\(|^Implementation Notes:|\Z)"
    m = re.search(pattern_md, norm)
    if m:
        return _strip_doc_indent(m.group(0))[:max_chars]

    # 2) Python-skeleton spec: indented "    def method_name("
    pattern_py = rf"(?ms)^\s*def\s+{re.escape(method_name)}\s*\(.*?(?=^\s*def\s+\w+\s*\(|\Z)"
    m = re.search(pattern_py, norm)
    if m:
        return _strip_doc_indent(m.group(0))[:max_chars]

    # 3) Special case for __init__ in Markdown specs (Fields + Class header + Implementation Notes)
    if method_name == "__init__":
        fields_m = re.search(r"(?ms)^Fields:.*?(?=^Methods:|\Z)", norm)
        notes_m = re.search(r"(?ms)^Implementation Notes:.*\Z", norm)
        parts = []
        if fields_m:
            parts.append(_strip_doc_indent(fields_m.group(0))[:550])
        if notes_m:
            parts.append(_strip_doc_indent(notes_m.group(0))[:450])
        if parts:
            return "\n".join(parts)[:max_chars]

    return _strip_doc_indent(norm)[:max_chars]


def extract_global_notes(raw_spec: str, max_chars: int = 350) -> str:
    """Extract compact Fields / Implementation Notes if present (useful for state bugs)."""
    norm = normalize_spec(raw_spec)
    parts = []
    m_fields = re.search(r"(?ms)^Fields:.*?(?=^Methods:|\Z)", norm)
    if m_fields:
        parts.append(m_fields.group(0).strip()[:220])
    m_notes = re.search(r"(?ms)^Implementation Notes:.*\Z", norm)
    if m_notes:
        parts.append(m_notes.group(0).strip()[:220])
    return "\n".join(parts)[:max_chars]


# =============================================================================
# 2. Structured Error Feedback Compression & Failure Classification
# =============================================================================

_TYPING_SYMS = {
    "List", "Dict", "Set", "Tuple", "Optional", "Any", "Union", "Callable",
    "Sequence", "Mapping", "Iterable", "Iterator", "Deque", "DefaultDict",
    "NamedTuple", "FrozenSet", "Type", "Pattern", "Match",
}
_COLLECTIONS_SYMS = {"defaultdict", "Counter", "OrderedDict", "deque", "namedtuple"}
_STDLIB_MODS = {
    "math", "re", "json", "os", "sys", "datetime", "time", "collections",
    "itertools", "functools", "heapq", "bisect", "random", "string", "copy",
    "hashlib", "base64", "csv", "io", "pathlib", "shutil", "tempfile",
    "sqlite3", "statistics", "decimal", "fractions", "operator", "urllib",
    "html", "xml", "zlib", "gzip", "struct", "uuid", "enum", "dataclasses",
    "abc", "logging", "threading", "queue", "socket", "ipaddress", "calendar",
    "unicodedata", "difflib", "textwrap", "shlex", "fnmatch", "glob",
    "tarfile", "zipfile", "pickle", "inspect", "contextlib", "cmath", "numbers",
}


def auto_fix_missing_imports(code: str, error_output: str) -> Optional[str]:
    """
    Zero-token deterministic hygiene fix: if execution failed with NameError for
    a standard library module or typing symbol actually referenced in code,
    prepend the missing import. Never modifies any algorithm or logic.
    """
    missing = set(re.findall(r"NameError: name '(\w+)' is not defined", error_output or ""))
    if not missing:
        return None
    typing_need = sorted(s for s in missing if s in _TYPING_SYMS)
    coll_need = sorted(s for s in missing if s in _COLLECTIONS_SYMS)
    mod_need = sorted(s for s in missing if s in _STDLIB_MODS)
    if not (typing_need or coll_need or mod_need):
        return None
    header_lines = []
    if typing_need:
        header_lines.append(f"from typing import {', '.join(typing_need)}")
    if coll_need:
        header_lines.append(f"from collections import {', '.join(coll_need)}")
    for mod in mod_need:
        header_lines.append(f"import {mod}")
    patched = "\n".join(header_lines) + "\n" + code
    try:
        ast.parse(patched)
        return patched
    except SyntaxError:
        return None


def parse_unittest_output(
    raw_output: str,
    class_methods: Optional[Set[str]] = None,
    class_name: str = "",
) -> dict:
    """
    Parse raw unittest (verbosity=2) output into structured diagnostic info,
    cleaning away framework boilerplate and extracting deduplicated root causes.
    """
    text = raw_output or ""
    class_methods = class_methods or set()

    # Check top-level pass/fail counts
    passed_tests = set(re.findall(r"(?m)^(test_\S+)\s+\([^)]+\)\s+\.\.\.\s+ok$", text))
    failed_tests = set(re.findall(r"(?m)^(test_\S+)\s+\([^)]+\)\s+\.\.\.\s+(?:FAIL|ERROR)$", text))

    m_ran = re.search(r"(?m)^Ran (\d+) tests? in ", text)
    n_run = int(m_ran.group(1)) if m_ran else 0
    is_ok = bool(n_run > 0 and re.search(r"(?m)^OK\b", text))

    m_fail = re.search(r"failures=(\d+)", text)
    m_err = re.search(r"errors=(\d+)", text)
    n_failures = int(m_fail.group(1)) if m_fail else 0
    n_errors = int(m_err.group(1)) if m_err else 0
    n_bad = n_failures + n_errors
    if n_run > 0 and n_bad == 0 and not is_ok:
        n_bad = len(failed_tests)
    n_pass = len(passed_tests) if passed_tests else (max(0, n_run - n_bad) if n_run > 0 else 0)

    # Handle timeout or pre-test crash (SyntaxError / NameError / ImportError at import time)
    if "test execution timed out" in text.lower():
        return {
            "passed": False,
            "n_run": 0,
            "n_pass": 0,
            "n_bad": 999,
            "n_errors": 999,
            "n_failures": 0,
            "passed_tests": set(),
            "failed_tests": set(),
            "error_kind": "timeout",
            "method_failures": {},
            "missing_methods": [],
            "summary": "TimeoutError: test execution timed out (possible infinite loop).",
        }

    # Parse individual FAIL / ERROR blocks
    blocks = re.split(r"(?m)^={10,}\n(?:FAIL|ERROR): ", text)[1:]
    method_failures: Dict[str, List[str]] = {}
    error_types: List[str] = []
    missing_methods: List[str] = []
    dedup_seen: Set[Tuple[str, str]] = set()
    summary_lines: List[str] = []

    if not blocks:
        # Crash before unittest ran (e.g., SyntaxError / IndentationError / NameError)
        err_lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        tail = "\n".join(err_lines[-6:])[:450]
        kind = "syntax_import"
        if re.search(r"TypeError|AttributeError", tail):
            kind = "type_attr"
        return {
            "passed": is_ok,
            "n_run": n_run,
            "n_pass": n_pass,
            "n_bad": 0 if is_ok else max(1, n_bad),
            "n_errors": 0 if is_ok else max(1, n_errors or 1),
            "n_failures": n_failures,
            "passed_tests": passed_tests,
            "failed_tests": failed_tests,
            "error_kind": "none" if is_ok else kind,
            "method_failures": {},
            "missing_methods": [],
            "summary": "" if is_ok else f"Import/Syntax failure:\n{tail}",
        }

    for blk in blocks:
        # Cut off trailing summary separator if present
        blk = re.split(r"(?m)^-{10,}\nRan \d+ tests?", blk)[0]
        first_line = blk.splitlines()[0].strip() if blk.splitlines() else ""
        test_name = first_line.split(" ", 1)[0]
        clean_test = test_name.removeprefix("test_")

        # Extract exception / assertion message (last non-empty lines of block)
        blk_lines = [ln.rstrip() for ln in blk.splitlines() if ln.strip()]
        err_match = None
        for ln in reversed(blk_lines):
            m_e = re.match(r"^([\w.]*(?:Error|Exception)):\s*(.*)$", ln.strip())
            if m_e:
                err_match = (m_e.group(1), m_e.group(2).strip())
                break
        if err_match:
            etype, emsg = err_match
        else:
            etype = "Failure"
            emsg = blk_lines[-1].strip() if blk_lines else "test failed"
        error_types.append(etype)

        # Detect missing method ONLY on the target class itself (never on 'int'/'str'/etc.)
        if class_name:
            m_noattr = re.search(rf"'{re.escape(class_name)}' object has no attribute '(\w+)'", emsg)
            if m_noattr and m_noattr.group(1) not in class_methods:
                missing_methods.append(m_noattr.group(1))

        # Extract user-code frames (exclude unittest/stdlib internal frames)
        frames = re.findall(
            r'File "([^"]+)", line (\d+), in (\w+)\n\s+(.+)', blk
        )
        user_frames = [
            (ln_no, fn, stmt.strip())
            for fpath, ln_no, fn, stmt in frames
            if "unittest" not in fpath and "case.py" in fpath
        ]
        # Innermost method inside class_methods
        in_cls_frames = [(ln_no, fn, stmt) for ln_no, fn, stmt in user_frames if fn in class_methods]
        # Failing assertion line in test
        assert_line = ""
        for _, fn, stmt in user_frames:
            if fn.startswith("test_") and ("assert" in stmt or "self." in stmt):
                assert_line = stmt[:130]

        # Determine responsible class method
        target_method = None
        if in_cls_frames:
            target_method = in_cls_frames[-1][1]
        if not target_method:
            prefix_hits = [
                m for m in class_methods
                if clean_test == m
                or clean_test.startswith(m + "_")
                or clean_test.rstrip("0123456789") == m
            ]
            if prefix_hits:
                target_method = max(prefix_hits, key=len)
        if not target_method:
            calls = re.findall(r"\.(\w+)\(", blk)
            for c in reversed(calls):
                if c in class_methods:
                    target_method = c
                    break
        if not target_method:
            # Descriptive test-name token/stem overlap (handles integration/behavioral test names)
            _stop = {
                "test", "success", "fail", "failure", "error", "invalid", "valid",
                "empty", "edge", "case", "cases", "integration", "basic", "default",
                "check", "with", "and", "the", "for", "from", "into", "when", "only",
                "none", "true", "false", "zero", "negative", "positive", "multiple",
            }
            t_toks = [w for w in re.findall(r"[a-z]+", clean_test.lower()) if len(w) >= 3 and w not in _stop]
            best_m, best_sc = None, 0
            for m in class_methods:
                if m.startswith("__"):
                    continue
                m_toks = [w for w in re.findall(r"[a-z]+", m.lower()) if len(w) >= 3 and w not in _stop]
                sc = 0
                for tt in t_toks:
                    for mt in m_toks:
                        if tt == mt:
                            sc += 3
                        elif len(tt) >= 5 and len(mt) >= 5 and (tt[:5] == mt[:5] or tt in mt or mt in tt):
                            sc += 2
                if sc > best_sc:
                    best_sc, best_m = sc, m
            if best_m and best_sc >= 2:
                target_method = best_m
        if not target_method:
            target_method = "__class__"

        loc_parts = []
        if assert_line:
            loc_parts.append(f"assert `{assert_line[:95]}`")
        if in_cls_frames:
            ln_no, fn, stmt = in_cls_frames[-1]
            loc_parts.append(f"at {fn}:{ln_no} `{stmt[:80]}`")
        loc_part = (" " + " | ".join(loc_parts)) if loc_parts else ""

        short_msg = emsg[:160]
        sig_key = (target_method, f"{etype}:{short_msg[:70]}")
        entry = f"- {test_name} [{target_method}]{loc_part} -> {etype}: {short_msg}"
        if sig_key not in dedup_seen:
            dedup_seen.add(sig_key)
            method_failures.setdefault(target_method, []).append(entry)
            summary_lines.append(entry)
        else:
            method_failures.setdefault(target_method, [])

    error_kind = _classify_error_kind(error_types, summary_lines, method_failures, missing_methods)

    compact_summary = f"Tests: {n_pass}/{n_run} passed ({n_bad} failed).\n" + "\n".join(summary_lines[:6])
    return {
        "passed": is_ok,
        "n_run": n_run,
        "n_pass": n_pass,
        "n_bad": 0 if is_ok else max(1, n_bad),
        "n_errors": 0 if is_ok else n_errors,
        "n_failures": 0 if is_ok else n_failures,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "error_kind": "none" if is_ok else error_kind,
        "method_failures": method_failures,
        "missing_methods": sorted(set(missing_methods)),
        "summary": compact_summary[:700],
    }


def _classify_error_kind(
    error_types: List[str],
    summary_lines: List[str],
    method_failures: Dict[str, List[str]],
    missing_methods: List[str],
) -> str:
    if missing_methods:
        return "missing_method"
    et_set = set(error_types)
    if et_set & {"SyntaxError", "IndentationError", "NameError", "ImportError", "ModuleNotFoundError"}:
        return "syntax_import"
    if et_set & {"IndexError", "KeyError", "ZeroDivisionError"}:
        return "boundary"
    joined = "\n".join(summary_lines)
    if any(tok in joined for tok in ("!= {}", "!= []", "!= ''", '!= ""', "!= None", "None !=")):
        return "boundary"
    if et_set & {"TypeError", "AttributeError"}:
        return "type_attr"
    if et_set & {"ValueError", "RuntimeError", "OSError", "FileNotFoundError"}:
        return "runtime"
    real_methods = [m for m in method_failures if m != "__class__"]
    if len(real_methods) >= 2:
        return "state_cross_method"
    return "logic"


# =============================================================================
# 3. AST Method Graph, Localization & Surgical AST Splicing
# =============================================================================

def parse_class_methods(code: str, class_name: str) -> Tuple[Optional[ast.Module], Optional[ast.ClassDef], Dict[str, ast.FunctionDef]]:
    """Parse Python code and return (module_ast, target_class_ast, {method_name: FunctionDef})."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, None, {}
    cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
        None,
    )
    if cls is None:
        # Fallback: pick the first ClassDef if renamed slightly
        cls = next((n for n in tree.body if isinstance(n, ast.ClassDef)), None)
    if cls is None:
        return tree, None, {}
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    return tree, cls, methods


def build_method_graph(methods: Dict[str, ast.FunctionDef]) -> dict:
    """Build AST read/write/call coupling & branch complexity graph across class methods."""
    reads: Dict[str, Set[str]] = {}
    writes: Dict[str, Set[str]] = {}
    calls: Dict[str, Set[str]] = {}
    branches: Dict[str, int] = {}

    mut_ops = {"append", "extend", "insert", "pop", "remove", "clear", "update", "add", "discard", "setdefault"}
    for name, fn in methods.items():
        r, w, c = set(), set(), set()
        br = 0
        for node in ast.walk(fn):
            if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.While, ast.Try)):
                br += 1
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
                if node.attr in methods:
                    c.add(node.attr)
                elif isinstance(node.ctx, ast.Store):
                    w.add(node.attr)
                else:
                    r.add(node.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in mut_ops:
                val = node.func.value
                if isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name) and val.value.id == "self":
                    w.add(val.attr)
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Subscript):
                        base = tgt.value
                        while isinstance(base, ast.Subscript):
                            base = base.value
                        if isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name) and base.value.id == "self":
                            w.add(base.attr)
        reads[name], writes[name], calls[name], branches[name] = r, w, c, br

    graph = {}
    for name in methods:
        related = sorted(
            other for other in methods
            if other != name and (
                other in calls[name]
                or name in calls[other]
                or (writes[name] & reads[other])
                or (reads[name] & writes[other])
                or (writes[name] & writes[other])
            )
        )
        graph[name] = {
            "read": sorted(reads[name]),
            "write": sorted(writes[name]),
            "call": sorted(calls[name]),
            "branches": branches[name],
            "related": related,
        }
    return graph


def select_target_method(
    diag: dict,
    methods: Dict[str, ast.FunctionDef],
    graph: Optional[dict] = None,
    deprioritize: Optional[Set[str]] = None,
    use_call_order: bool = True,
) -> Optional[str]:
    """
    Pick the highest-leverage failing method for AST-level local repair.
    When use_call_order=True, uses AST call-graph callee-first ordering: if failing
    method A calls failing method B, repair callee B first so one root-cause fix resolves both.
    """
    mf = diag.get("method_failures", {})
    failing_set = {m for m in mf if m in methods}
    if not failing_set:
        return None
    if "__init__" in failing_set:
        return "__init__"

    graph = graph or {}
    deprioritize = deprioritize or set()

    # Count how many other failing methods call each failing candidate (callee priority)
    callee_score: Dict[str, int] = {m: 0 for m in failing_set}
    if use_call_order:
        for m in failing_set:
            for called in graph.get(m, {}).get("call", []):
                if called in callee_score:
                    callee_score[called] += 1

    def sort_key(m: str):
        return (
            1 if m in deprioritize else 0,     # Try untried failing methods before retrying stalled ones
            -callee_score[m],                  # Callee (root cause) before caller (0 when disabled)
            -len(mf.get(m, [])),               # More distinct failures first
            m,
        )

    return min(failing_set, key=sort_key)


def build_minimal_class_context(
    methods: Dict[str, ast.FunctionDef],
    graph: dict,
    target: str,
    max_chars: int = 550,
) -> str:
    """Build compact context: __init__ + signatures/state mutations of coupled methods."""
    lines = []
    if "__init__" in methods and target != "__init__":
        init_src = ast.unparse(methods["__init__"])
        lines.append(init_src[:280])
    node = graph.get(target, {})
    touched = set(node.get("read", [])) | set(node.get("write", []))
    for rel in node.get("related", []):
        if rel == "__init__" or rel not in methods:
            continue
        fn = methods[rel]
        sig = f"def {rel}({ast.unparse(fn.args)}):"
        rel_w = sorted(set(graph[rel]["write"]) & touched)
        rel_r = sorted(set(graph[rel]["read"]) & touched)
        note = []
        if rel_w:
            note.append("writes " + ",".join(rel_w))
        if rel_r:
            note.append("reads " + ",".join(rel_r))
        lines.append(f"{sig} # {'; '.join(note)}" if note else sig)
    return "\n".join(lines)[:max_chars]


def extract_code_block(response: str) -> Optional[str]:
    """Extract the first fenced Python code block (or raw def/class fallback)."""
    if not response:
        return None
    text = str(response)
    matches = re.findall(r"```(?:python|Python)?\s*(.*?)```", text, re.DOTALL)
    if matches:
        return matches[0].strip()
    # Fallback if the model emitted raw code without fences
    stripped = text.strip()
    if stripped.startswith(("def ", "class ", "import ", "from ", "@staticmethod", "@classmethod")):
        return stripped
    return None


def splice_method_into_class(
    full_code: str,
    class_name: str,
    target_method: str,
    patch_code: str,
) -> Optional[str]:
    """
    Surgically splice a repaired (or missing) method AST into the original class code.
    Accepts either a standalone `def target_method(...)` or a class block containing it.
    Preserves all other methods untouched (preventing unrelated regressions).
    """
    if not patch_code:
        return None
    tree, cls, methods = parse_class_methods(full_code, class_name)
    if tree is None or cls is None:
        return None

    try:
        patch_ast = ast.parse(textwrap.dedent(patch_code))
    except SyntaxError:
        return None

    new_fn: Optional[ast.FunctionDef] = None
    extra_imports: List[ast.stmt] = []
    helper_fns: List[ast.FunctionDef] = []

    for node in patch_ast.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            extra_imports.append(node)
        elif isinstance(node, ast.FunctionDef):
            if node.name == target_method:
                new_fn = node
            else:
                helper_fns.append(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == target_method:
                    new_fn = sub
                    break

    if new_fn is None:
        return None

    if target_method in methods:
        old_fn = methods[target_method]
        if old_fn.decorator_list and not new_fn.decorator_list:
            new_fn.decorator_list = old_fn.decorator_list
        for idx, node in enumerate(cls.body):
            if isinstance(node, ast.FunctionDef) and node.name == target_method:
                cls.body[idx] = new_fn
                break
    else:
        # Missing method case: append cleanly to the class AST
        cls.body.append(new_fn)

    for hfn in helper_fns:
        if hfn.name not in methods and hfn.name != target_method:
            cls.body.append(hfn)

    existing_src = ast.unparse(tree)
    ins_idx = 0
    while ins_idx < len(tree.body) and isinstance(tree.body[ins_idx], (ast.Import, ast.ImportFrom)):
        ins_idx += 1
    for imp in extra_imports:
        imp_str = ast.unparse(imp)
        if imp_str not in existing_src:
            tree.body.insert(ins_idx, imp)
            ins_idx += 1

    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


# =============================================================================
# 4. On-Demand Compact SysML View Selection & Generation (Innovations 1 & 2)
# =============================================================================

def decide_sysml_views(
    diag: dict,
    methods: Dict[str, ast.FunctionDef],
    graph: dict,
    target: Optional[str],
    existing_diagrams: Dict[str, str],
    round_idx: int,
) -> List[str]:
    """
    On-Demand SysML View Policy:
    - Never generate/update diagrams for syntax_import, type_attr, or simple boundary bugs
      (code-only repair is faster, cheaper, and avoids over-engineering).
    - Escalate to compact SysML modeling only for persistent logic / runtime /
      cross-method state failures, selecting ONLY the needed view(s):
        * 'state'    : target/class has shared self.* state mutations or cross-method coupling
        * 'activity' : target method has non-trivial control flow (branches >= 2)
        * both       : only when both signals are strong simultaneously
    - On subsequent rounds after initial modeling, update a diagram ONLY if
      the failure persists on logic/state and the view has not yet been updated for it.
    """
    kind = diag.get("error_kind", "logic")
    # Innovation 2: pure syntactic / import / missing-method / timeout bugs do NOT need diagram modeling
    if kind in ("syntax_import", "missing_method", "timeout"):
        return []
    # Local type_attr / boundary errors only escalate if they persisted past Round-2 local repair
    if kind in ("type_attr", "boundary") and round_idx < 3:
        return []

    has_state_signal = False
    has_flow_signal = False

    if target and target in graph:
        g = graph[target]
        touched = set(g["read"]) | set(g["write"])
        coupled_writers = sum(
            1 for r in g["related"]
            if r != "__init__" and (
                (set(graph[r]["write"]) & touched) or (set(graph[r]["read"]) & set(g["write"]))
            )
        )
        has_state_signal = bool(g["write"]) and (coupled_writers >= 1 or kind == "state_cross_method")
        has_flow_signal = g["branches"] >= 2
    else:
        has_state_signal = (kind == "state_cross_method")
        has_flow_signal = True

    views = []
    if has_state_signal:
        views.append("state")
    if has_flow_signal:
        views.append("activity")
    # If neither structural threshold fired on a persistent failure, pick 1 compact view
    if not views:
        views = ["activity"]

    # On first escalation (round 3), select dual views only when multi-method/state coupling AND branching co-occur
    if round_idx == 3 and len(views) > 1:
        n_fail_methods = len([m for m in diag.get("method_failures", {}) if m != "__class__"])
        if not (
            (n_fail_methods >= 2 or kind == "state_cross_method")
            and target
            and graph.get(target, {}).get("branches", 0) >= 2
        ):
            views = ["state" if has_state_signal else "activity"]

    # On later rounds (round >= 4), only update a view if error is state/logic and not redundant
    if round_idx >= 4:
        views = [v for v in views if v not in existing_diagrams][:1]
    return views


def _record_usage(problem: dict, phase: str, usage, finish_reason: Optional[str]) -> int:
    """Append usage record to problem['token_usage'] and return total_tokens spent."""
    tu = problem.get("token_usage")
    if isinstance(tu, str):
        try:
            tu = json.loads(tu)
        except Exception:
            tu = []
    if not isinstance(tu, list):
        tu = []
    problem["token_usage"] = tu

    if usage is None:
        return 0
    rt = 0
    if getattr(usage, "completion_tokens_details", None):
        rt = getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or 0
    entry = {
        "phase": phase,
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "reasoning_tokens": int(rt),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "finish_reason": finish_reason,
    }
    tu.append(entry)
    return entry["total_tokens"]


def _call_llm(
    client: OpenAI,
    problem: dict,
    model_name: str,
    config: configparser.ConfigParser,
    phase: str,
    user_prompt: str,
    max_tokens: int,
    system_prompt: str = "You are a professional python programmer.",
) -> Tuple[str, int, Optional[str]]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    last_res = ""
    for attempt in range(3):
        res = generate_one_completion(
            client, messages, config, model_name,
            generate_type=phase, max_tokens_override=max_tokens,
        )
        usage = getattr(res, "usage", None)
        if usage is not None:
            spent = _record_usage(problem, phase, usage, getattr(res, "finish_reason", None))
            return str(res), spent, getattr(res, "finish_reason", None)
        last_res = str(res)
        time.sleep(2)
    return last_res, 0, None


def generate_compact_sysml_fragment(
    client: OpenAI,
    problem: dict,
    model_name: str,
    config: configparser.ConfigParser,
    view: str,
    target_method: Optional[str],
    method_spec: str,
    class_ctx: str,
    feedback_summary: str,
    prior_diagram: str = "",
    current_code: str = "",
    max_tokens: int = 220,
) -> Tuple[str, int]:
    """Generate a targeted, bug-fixing SysML Activity or State Machine model (10-16 lines)."""
    if view == "state":
        goal = "corrected shared self.* state transitions, preconditions, invariants, and post-action state updates"
        fence = "state_machine_uml"
        phase = "generate_state_machine"
    else:
        goal = "corrected control-flow branches, loop conditions, edge-case guards, data transformations, and exact return values"
        fence = "plantuml"
        phase = "generate_sysml_activity"

    scope = f"`{problem['class_name']}.{target_method}`" if target_method else f"`{problem['class_name']}`"
    parts = [
        f"Design a concise, corrective SysML {view} PlantUML diagram (10-16 lines, no prose) specifying the {goal} for {scope} to resolve the failing unit tests.",
        f"Specification:\n{method_spec[:850]}",
    ]
    if class_ctx:
        parts.append(f"Class context:\n{class_ctx[:320]}")
    if current_code:
        parts.append(f"Buggy implementation:\n```python\n{current_code[:650]}\n```")
    parts.append(f"Failing tests & assertions:\n{feedback_summary[:420]}")
    if prior_diagram:
        parts.append(f"Revise prior diagram:\n{prior_diagram[:250]}")
    parts.append(f"Explicitly encode the exact condition/state/return fix inside the diagram. Return only ```{fence}```.")

    resp, spent, _ = _call_llm(
        client, problem, model_name, config,
        phase=phase,
        user_prompt="\n".join(parts),
        max_tokens=max_tokens,
        system_prompt="You are a precise SysML behavioral modeler diagnosing class-level software defects.",
    )
    m = re.search(r"```(?:\w+)?\s*(.*?)```", resp, re.DOTALL)
    diagram = m.group(1).strip() if m else resp.strip()
    return diagram[:950], spent


# =============================================================================
# 5. Monotonic Progress Check & Cascaded Per-Task Solver
# =============================================================================

def is_progress(old_diag: dict, new_diag: dict) -> bool:
    """True iff new candidate strictly improves test outcomes without regressing passing tests."""
    if new_diag["passed"]:
        return True
    if new_diag["n_run"] == 0:
        return False
    if old_diag["n_run"] == 0 and new_diag["n_run"] > 0:
        return True
    no_reg = old_diag["passed_tests"] <= new_diag["passed_tests"]
    if not no_reg:
        return False
    if new_diag["n_pass"] > old_diag["n_pass"]:
        return True
    if new_diag["n_bad"] < old_diag["n_bad"]:
        return True
    # Resolving a runtime ERROR into a cleaner assertion FAIL at equal n_bad is real progress
    if new_diag["n_bad"] == old_diag["n_bad"] and new_diag.get("n_errors", 0) < old_diag.get("n_errors", 0):
        return True
    return False


def _get_cascaded_cfg(config: configparser.ConfigParser) -> dict:
    sec = config["cascaded"] if config.has_section("cascaded") else {}
    def _int(k, d): return int(sec.get(k, d)) if isinstance(sec, dict) else config.getint("cascaded", k, fallback=d)
    def _float(k, d): return float(sec.get(k, d)) if isinstance(sec, dict) else config.getfloat("cascaded", k, fallback=d)
    return {
        "max_rounds": _int("max_rounds", 4),
        "r1_max_tokens": _int("r1_max_tokens", 2048),
        "local_max_tokens": _int("local_max_tokens", 420),
        "full_repair_max_tokens": _int("full_repair_max_tokens", 1400),
        "sysml_max_tokens": _int("sysml_max_tokens", 220),
        # Per-task repair budget cap (tiered: base for R2 local repair + reserve for R3 SysML escalation)
        "repair_budget_ratio": _float("repair_budget_ratio", 0.70),
        "min_repair_budget": _int("min_repair_budget", 480),
        "max_repair_budget": _int("max_repair_budget", 1250),
        "escalation_reserve": _int("escalation_reserve", 1600),
        "max_escalated_budget": _int("max_escalated_budget", 2600),
        # Gate 2: Failure locality & tractability thresholds
        "max_fail_methods_for_local": _int("max_fail_methods_for_local", 2),
        "max_bad_for_repair": _int("max_bad_for_repair", 3),
        "min_pass_rate_for_wide_repair": _float("min_pass_rate_for_wide_repair", 0.75),
        # Gate 3: Escalation tightness
        "max_bad_for_escalation": _int("max_bad_for_escalation", 2),
    }


def _is_tractable_for_repair(diag: dict, ccfg: dict) -> bool:
    """
    Gate 2 (Tractability / Localization Pre-screen):
    Determine from zero-cost test execution signals whether iterative repair has
    positive expected utility vs. early-stopping a class-wide failure.
    """
    kind = diag.get("error_kind", "logic")
    n_run = diag.get("n_run", 0)
    n_pass = diag.get("n_pass", 0)
    n_bad = diag.get("n_bad", 999)
    fail_methods = [m for m in diag.get("method_failures", {}) if m != "__class__"]
    n_fm = len(fail_methods)
    pass_rate = (n_pass / n_run) if n_run > 0 else 0.0

    if kind == "syntax_import":
        return True
    if kind == "timeout":
        return False
    if n_fm <= ccfg["max_fail_methods_for_local"]:
        # High-ROI: single failure, OR <= max_bad_for_repair with >= 50% tests already passing,
        # OR single-method bug with strong pass rate
        if n_bad == 1:
            return True
        if n_bad <= ccfg["max_bad_for_repair"] and pass_rate >= 0.50:
            return True
        if n_fm == 1 and pass_rate >= ccfg["min_pass_rate_for_wide_repair"]:
            return True
    return False


def solve_task_cascaded(
    client: OpenAI,
    problem: dict,
    model_name: str,
    config: configparser.ConfigParser,
    run_unittest_fn,
    use_compaction: bool = True,
    use_gate2: bool = True,
    use_local_ast: bool = True,
    use_sysml: bool = True,
    tier2_coordinated: bool = True,
) -> dict:
    """
    Execute the complete Pareto-Optimal Cascaded V-Model pipeline on a single task.
    Updates `problem` in-place with completion, passed, route, diagrams, and rich telemetry.
    Optional ablation flags allow disabling individual Chapter-4 components cleanly:
      - use_compaction    : lossless spec normalization + concise output discipline in R1
      - use_gate2         : low-ROI / localization early-stop gate before repair
      - use_local_ast     : AST-guided method-level local repair (False -> full-class rewrite)
      - use_sysml         : on-demand SysML behavioral diagram generation on Tier-2 escalation
      - tier2_coordinated : escalate stalled/multi-method R3 tasks to SysML-guided coordinated class repair
    """
    t0 = time.time()
    ccfg = _get_cascaded_cfg(config)
    max_rounds = ccfg["max_rounds"]
    class_name = problem["class_name"]
    raw_spec = problem["prompt"]
    compact_spec = normalize_spec(raw_spec)

    # Telemetry state
    diagrams: Dict[str, str] = {}
    diagrams_generated = 0
    escalated = 0
    route_trace: List[str] = []
    prev_attempt_note = ""
    rounds_used = 0
    pass_round = 0

    # -------------------------------------------------------------------------
    # Tier 0 (Round 1): Lightweight Fast-Path Direct Generation (0 SysML tokens)
    # -------------------------------------------------------------------------
    rounds_used = 1
    if use_compaction:
        r1_prompt = (
            "Complete the Python class below. Follow every signature, rule, edge case, "
            "and example exactly. Omit docstrings and comments. "
            "Output only one ```python``` block.\n\n"
            + compact_spec
        )
        r1_cap = ccfg["r1_max_tokens"]
    else:
        # Ablation (w/o Compaction): use the exact original direct baseline prompt
        r1_prompt = build_code_prompt(problem, "python", "no_sysml")
        r1_cap = config.getint("eval", "max_tokens_code", fallback=4096)

    resp1, r1_tokens, finish1 = _call_llm(
        client, problem, model_name, config,
        phase="generate_function_code",
        user_prompt=r1_prompt,
        max_tokens=r1_cap,
    )
    if finish1 == "length":
        resp1, extra_t, _ = _call_llm(
            client, problem, model_name, config,
            phase="generate_function_code",
            user_prompt=r1_prompt + "\nKeep implementation compact and output complete code.",
            max_tokens=min(int(r1_cap * 1.5), 6144),
        )
        r1_tokens += extra_t

    best_code = extract_code_block(resp1)
    if not best_code:
        _finalize_telemetry(problem, False, "extract_fail", rounds_used, 0, escalated, diagrams_generated, time.time() - t0)
        return problem

    status, raw_log = run_unittest_fn(best_code, problem["test"])
    _, _, methods = parse_class_methods(best_code, class_name)
    best_diag = parse_unittest_output(raw_log, set(methods), class_name=class_name)
    best_diag["passed"] = (status == "passed")
    problem["completion"] = best_code

    # Fast-path early stop!
    if best_diag["passed"]:
        pass_round = 1
        _finalize_telemetry(problem, True, "fast_pass", rounds_used, pass_round, escalated, diagrams_generated, time.time() - t0)
        return problem

    # Zero-token deterministic auto-import hygiene pass on NameError
    if best_diag["error_kind"] == "syntax_import":
        auto_code = auto_fix_missing_imports(best_code, raw_log)
        if auto_code:
            st2, log2 = run_unittest_fn(auto_code, problem["test"])
            _, _, m2 = parse_class_methods(auto_code, class_name)
            d2 = parse_unittest_output(log2, set(m2), class_name=class_name)
            d2["passed"] = (st2 == "passed")
            if is_progress(best_diag, d2):
                best_code, best_diag, methods = auto_code, d2, m2
                problem["completion"] = best_code
                route_trace.append("autoimport")
                if best_diag["passed"]:
                    pass_round = 1
                    _finalize_telemetry(problem, True, "fast_pass_autoimport", rounds_used, pass_round, escalated, diagrams_generated, time.time() - t0)
                    return problem

    # -------------------------------------------------------------------------
    # Per-Task Repair Budget & Tractability Gate (Static + Runtime Triage)
    # -------------------------------------------------------------------------
    repair_budget = max(
        ccfg["min_repair_budget"],
        min(ccfg["max_repair_budget"], int(r1_tokens * ccfg["repair_budget_ratio"])),
    )
    repair_spent = 0

    # Gate 2: Tractability & Localization Pre-screen (avoid wasting tokens on
    # broad class-wide failures that rarely converge under tight token budgets)
    if use_gate2:
        if not _is_tractable_for_repair(best_diag, ccfg):
            _finalize_telemetry(problem, False, "early_stop_low_roi", rounds_used, 0, escalated, diagrams_generated, time.time() - t0)
            return problem
    else:
        # Ablation (w/o Gate 2): only skip infinite-loop timeouts to avoid 60s hangs
        if best_diag["error_kind"] == "timeout":
            _finalize_telemetry(problem, False, "early_stop_timeout", rounds_used, 0, escalated, diagrams_generated, time.time() - t0)
            return problem

    # -------------------------------------------------------------------------
    # Tier 1..3: Cascaded Iterative Repair (Local -> On-Demand SysML Escalation)
    # -------------------------------------------------------------------------
    stagnant_rounds = 0
    stalled_methods: Set[str] = set()
    escalation_unlocked = False
    for rnd in range(2, max_rounds + 1):
        # Tiered Escalation Reserve (Innovation 1 & 2):
        # When entering Round 3 on a near-passing task (<= max_bad_for_escalation)
        # or after a progress round, unlock a dedicated Tier-2 escalation reserve so
        # SysML behavioral modeling + paired repair is NEVER starved by Round-2 cost.
        if rnd == 3 and not escalation_unlocked:
            n_fm_now = len([m for m in best_diag["method_failures"] if m != "__class__"])
            pr_now = (best_diag["n_pass"] / best_diag["n_run"]) if best_diag["n_run"] > 0 else 0.0
            if (best_diag["n_bad"] <= ccfg["max_bad_for_escalation"] and n_fm_now <= 2 and pr_now >= 0.70) or stagnant_rounds == 0:
                repair_budget = max(
                    repair_budget,
                    min(ccfg["max_escalated_budget"], repair_spent + ccfg["escalation_reserve"]),
                )
                escalation_unlocked = True

        remaining = repair_budget - repair_spent
        if remaining < 240:
            break

        _, cls_ast, methods = parse_class_methods(best_code, class_name)
        graph = build_method_graph(methods) if methods else {}
        n_fm_curr = len([m for m in best_diag["method_failures"] if m != "__class__"])

        # Handle missing_method directly via AST method append (cheap local synthesis!)
        is_missing_method = (
            use_local_ast
            and cls_ast is not None
            and best_diag["error_kind"] == "missing_method"
            and len(best_diag.get("missing_methods", [])) == 1
        )
        if is_missing_method:
            target = best_diag["missing_methods"][0]
            use_local = True
        elif use_local_ast:
            target = select_target_method(best_diag, methods, graph=graph, deprioritize=stalled_methods) if methods else None
            use_local = (
                cls_ast is not None
                and target is not None
                and target in methods
                and best_diag["error_kind"] not in ("missing_method",)
                and n_fm_curr <= ccfg["max_fail_methods_for_local"]
            )
        else:
            # Ablation (w/o Method-Level AST): force full-class rewrite on repair rounds
            target = None
            use_local = False

        # Tier-2 Escalation (Round >= 3):
        # Generate targeted SysML behavioral diagram(s) BEFORE choosing coordinated vs local repair,
        # ensuring zero orphaned diagrams and allowing stalled / multi-method defects to escalate
        # to SysML-guided coordinated class-level V-model repair.
        escalated_this_round = False
        coordinated_escalated_repair = False
        if rnd >= 3 and escalation_unlocked and not is_missing_method:
            diag_target = target if (target and target in methods) else None
            diag_spec = extract_method_spec(raw_spec, diag_target, max_chars=950) if diag_target else normalize_spec(raw_spec)[:1100]
            diag_ctx = build_minimal_class_context(methods, graph, diag_target, max_chars=360) if diag_target else ""
            diag_errs = (best_diag["method_failures"].get(diag_target) if diag_target else None) or []
            diag_fb = "\n".join(diag_errs[:4]) if diag_errs else best_diag["summary"]
            diag_code = ast.unparse(methods[diag_target]) if diag_target else best_code[:700]

            if use_sysml:
                views_to_gen = decide_sysml_views(best_diag, methods, graph, diag_target, diagrams, rnd)
                for view in views_to_gen:
                    if (repair_budget - repair_spent) < 550:
                        break
                    diag_text, m_spent = generate_compact_sysml_fragment(
                        client, problem, model_name, config,
                        view=view,
                        target_method=diag_target,
                        method_spec=diag_spec,
                        class_ctx=diag_ctx,
                        feedback_summary=diag_fb,
                        prior_diagram=diagrams.get(view, ""),
                        current_code=diag_code,
                        max_tokens=ccfg["sysml_max_tokens"],
                    )
                    repair_spent += m_spent
                    diagrams[view] = diag_text
                    diagrams_generated += 1
                    escalated = 1
                    escalated_this_round = True
                    route_trace.append(f"sysml_{view}")
                    if view == "activity":
                        problem["sysml_activity"] = diag_text
                    else:
                        problem["state_machine"] = diag_text

            # If local AST repair already stalled on this method, or failure is cross-method/stateful,
            # escalate from isolated single-method patching to coordinated class-level V-model repair!
            if tier2_coordinated and (
                stagnant_rounds >= 1
                or (diag_target is not None and diag_target in stalled_methods)
                or n_fm_curr >= 2
                or best_diag["error_kind"] == "state_cross_method"
            ):
                use_local = False
                coordinated_escalated_repair = True

        # If full-class repair is required (SyntaxError / wide breakage / w/o local AST / Tier-2 coordinated escalation)
        if not use_local:
            full_prompt = _build_full_repair_prompt(
                raw_spec, best_code, best_diag, diagrams, prev_attempt_note,
                include_full_spec=(not use_local_ast or coordinated_escalated_repair),
            )
            est_prompt_tokens = len(full_prompt) // 3 + 40
            if not use_local_ast:
                # Fair full-class ablation: allow full-class repair rounds without method-sized budget starvation
                if stagnant_rounds >= 1:
                    break
                cap = ccfg["r1_max_tokens"]
            elif coordinated_escalated_repair:
                # Zero-orphan guarantee: always execute the paired coordinated class repair after Tier-2 escalation
                cap = min(ccfg["full_repair_max_tokens"], ccfg["r1_max_tokens"])
            else:
                effective_budget = max(repair_budget, min(1800, int(r1_tokens * 0.75))) if best_diag["n_bad"] <= 2 else repair_budget
                eff_rem = effective_budget - repair_spent
                if eff_rem < est_prompt_tokens + 220 or stagnant_rounds >= 1:
                    break
                cap = min(ccfg["full_repair_max_tokens"], max(350, eff_rem - est_prompt_tokens + 150))
            rounds_used = rnd
            resp, spent, _ = _call_llm(
                client, problem, model_name, config,
                phase="generate_function_code",
                user_prompt=full_prompt,
                max_tokens=cap,
            )
            repair_spent += spent
            route_trace.append("tier2_coord_repair" if coordinated_escalated_repair else "full_repair")
            cand = extract_code_block(resp)
            if cand:
                st, lg = run_unittest_fn(cand, problem["test"])
                if st != "passed" and "NameError:" in lg:
                    auto_c = auto_fix_missing_imports(cand, lg)
                    if auto_c:
                        st_a, lg_a = run_unittest_fn(auto_c, problem["test"])
                        if st_a == "passed" or lg_a.count("... ok") > lg.count("... ok"):
                            cand, st, lg = auto_c, st_a, lg_a
                _, _, cm = parse_class_methods(cand, class_name)
                nd = parse_unittest_output(lg, set(cm), class_name=class_name)
                nd["passed"] = (st == "passed")
                if is_progress(best_diag, nd):
                    best_code, best_diag = cand, nd
                    problem["completion"] = best_code
                    stagnant_rounds = 0
                    stalled_methods.clear()
                    prev_attempt_note = f"Previous coordinated repair improved tests to {nd['n_pass']}/{nd['n_run']}."
                    if best_diag["passed"]:
                        pass_round = rnd
                        break
                    if not coordinated_escalated_repair:
                        continue
            stagnant_rounds += 1
            prev_attempt_note = f"Previous repair did not resolve {best_diag['error_kind']}; reconsider root cause."
            break

        # ---------------------------------------------------------------------
        # Method-Level Local Repair Path (Tier 1 in R2, or Diagram-Guided Local in R3+)
        # ---------------------------------------------------------------------
        target_spec = extract_method_spec(raw_spec, target, max_chars=950)
        class_ctx = build_minimal_class_context(methods, graph, target, max_chars=320)
        target_errs = best_diag["method_failures"].get(target) or []
        fb_for_target = "\n".join(target_errs[:3]) if target_errs else best_diag["summary"]

        remaining = repair_budget - repair_spent
        if remaining < 200 and not escalated_this_round:
            break

        rounds_used = rnd
        old_method_src = ast.unparse(methods[target]) if target in methods else f"# Method `{target}` is currently missing from `{class_name}`."
        local_prompt = _build_local_repair_prompt(
            class_name=class_name,
            target=target,
            method_spec=target_spec,
            class_ctx=class_ctx,
            old_method_src=old_method_src,
            feedback=fb_for_target,
            error_kind=best_diag["error_kind"],
            diagrams=diagrams,
            prev_note=prev_attempt_note,
        )
        est_in = len(local_prompt) // 3 + 40
        if remaining < est_in + 100 and rnd >= 3 and not escalated_this_round:
            break
        method_cap = min(ccfg["local_max_tokens"] + (130 if escalated_this_round else 0), max(240, len(old_method_src) // 2 + 200))
        cap = method_cap if escalated_this_round else min(method_cap, max(180, remaining - est_in + 80))

        resp, spent, _ = _call_llm(
            client, problem, model_name, config,
            phase="generate_function_code",
            user_prompt=local_prompt,
            max_tokens=cap,
        )
        repair_spent += spent
        route_trace.append(f"local_{target}")

        patch = extract_code_block(resp)
        spliced = splice_method_into_class(best_code, class_name, target, patch) if patch else None

        if spliced and spliced != best_code:
            st, lg = run_unittest_fn(spliced, problem["test"])
            if st != "passed" and "NameError:" in lg:
                auto_spliced = auto_fix_missing_imports(spliced, lg)
                if auto_spliced:
                    st_a, lg_a = run_unittest_fn(auto_spliced, problem["test"])
                    if st_a == "passed" or lg_a.count("... ok") > lg.count("... ok"):
                        spliced, st, lg = auto_spliced, st_a, lg_a

            _, _, sm = parse_class_methods(spliced, class_name)
            nd = parse_unittest_output(lg, set(sm), class_name=class_name)
            nd["passed"] = (st == "passed")

            if is_progress(best_diag, nd):
                best_code, best_diag = spliced, nd
                problem["completion"] = best_code
                stagnant_rounds = 0
                stalled_methods.clear()
                prev_attempt_note = f"Improved `{target}` ({nd['n_pass']}/{nd['n_run']} passed)."
                if best_diag["passed"]:
                    pass_round = rnd
                    break
                continue
            else:
                stagnant_rounds += 1
                stalled_methods.add(target)
                # Sliding-window attempt memory: show the exact failed approach + its error
                # so Round 3 never repeats the identical broken patch!
                new_err_line = (nd["method_failures"].get(target) or nd["summary"].splitlines()[:2])
                new_err_str = new_err_line[0] if isinstance(new_err_line, list) and new_err_line else str(new_err_line)
                try:
                    tried_fn = ast.unparse(sm[target]) if target in sm else (patch or "")
                except Exception:
                    tried_fn = patch or ""
                prev_attempt_note = (
                    f"Rejected attempt on `{target}` got {nd['n_pass']}/{nd['n_run']} passed:\n"
                    f"{tried_fn[:240]}\nObserved error: {new_err_str[:160]}\n"
                    f"Do NOT repeat that approach; fix the root cause differently."
                )
        else:
            stagnant_rounds += 1
            stalled_methods.add(target)
            prev_attempt_note = f"Last output for `{target}` was unchanged/invalid; output a corrected `def {target}(...):`."

        # Stagnation Early Stop & Gate 3 (Dynamic SysML Escalation Check):
        if rnd >= 3 and stagnant_rounds >= 1:
            break
        if rnd == 2 and stagnant_rounds >= 1:
            n_fm = len([m for m in best_diag["method_failures"] if m != "__class__"])
            # Allow Round 3 if very close to passing (<= max_bad_for_escalation)
            if best_diag["n_bad"] > ccfg["max_bad_for_escalation"] or n_fm > 2:
                break

    final_route = _summarize_route(route_trace, escalated, diagrams)
    _finalize_telemetry(
        problem, best_diag["passed"], final_route,
        rounds_used, pass_round, escalated, diagrams_generated, time.time() - t0,
    )
    return problem


def _build_local_repair_prompt(
    class_name: str,
    target: str,
    method_spec: str,
    class_ctx: str,
    old_method_src: str,
    feedback: str,
    error_kind: str,
    diagrams: Dict[str, str],
    prev_note: str,
) -> str:
    hints = {
        "syntax_import": "Fix syntax/name error.",
        "type_attr": "Fix type/attribute handling.",
        "boundary": "Fix empty/boundary/index edge cases.",
        "runtime": "Fix runtime exception root cause.",
        "state_cross_method": "Fix shared self.* state updates.",
        "logic": "Fix logic, conditions, ordering, and return value.",
    }
    hint = hints.get(error_kind, hints["logic"])
    parts = [
        f"Fix `{class_name}.{target}`. {hint} Write 1 concise sentence identifying the exact bug, then output ONLY one ```python``` block with `def {target}(...):`, no docstrings/comments.",
        f"Spec:\n{method_spec[:900]}",
    ]
    if class_ctx:
        parts.append(f"Context:\n```python\n{class_ctx[:260]}\n```")
    parts.append(f"Current:\n```python\n{old_method_src[:680]}\n```")
    parts.append(f"Failures:\n{feedback[:360]}")
    if diagrams:
        for vname, dtxt in diagrams.items():
            parts.append(f"Corrective SysML {vname} design (follow every branch, guard, state transition, and return value strictly):\n```plantuml\n{dtxt[:900]}\n```")
    if prev_note:
        parts.append(f"Prior attempt:\n{prev_note[:420]}")
    return "\n\n".join(parts)


def _build_full_repair_prompt(
    raw_spec: str,
    best_code: str,
    diag: dict,
    diagrams: Dict[str, str],
    prev_note: str,
    include_full_spec: bool = False,
) -> str:
    """Compact code-centered fallback repair (or SysML-guided coordinated class repair)."""
    if diagrams:
        header = (
            "Fix the Python class below so all unit tests pass. Follow the corrective SysML behavioral "
            "design below carefully across all interacting methods and shared self.* state. "
            "Omit docstrings and comments. Output ONLY one ```python``` block with the complete corrected class."
        )
    else:
        header = (
            "Fix the Python class below so all unit tests pass. "
            "Omit docstrings and comments. Output ONLY one ```python``` block with the complete corrected class."
        )
    parts = [
        header,
        f"Failures:\n{diag['summary'][:650]}",
    ]
    if diag.get("missing_methods"):
        parts.append(f"Missing required methods: {', '.join(diag['missing_methods'])}")
    if include_full_spec:
        parts.append(f"Spec:\n{normalize_spec(raw_spec)[:2400]}")
    else:
        notes = extract_global_notes(raw_spec, max_chars=360)
        if notes:
            parts.append(f"Spec notes:\n{notes}")
    if diagrams:
        for vname, dtxt in diagrams.items():
            parts.append(f"Corrective SysML {vname} design:\n```plantuml\n{dtxt[:900]}\n```")
    if prev_note:
        parts.append(f"Prior attempt:\n{prev_note[:320]}")
    parts.append(f"Current code:\n```python\n{best_code[:2600]}\n```")
    return "\n\n".join(parts)


def _summarize_route(route_trace: List[str], escalated: int, diagrams: Dict[str, str]) -> str:
    if escalated:
        views = "+".join(sorted(diagrams.keys()))
        return f"escalated_{views}" if views else "escalated"
    if any(r == "full_repair" for r in route_trace):
        return "full_repair"
    if any(r.startswith("local_") for r in route_trace):
        return "local_repair"
    return "fast_path"


def _finalize_telemetry(
    problem: dict,
    passed: bool,
    final_route: str,
    rounds_used: int,
    pass_round: int,
    escalated: int,
    diagrams_generated: int,
    latency_s: float,
) -> None:
    """Populate standardized per-task telemetry fields for CSV export & Pareto plotting."""
    tu = problem.get("token_usage") or []
    prompt_t = sum(int(e.get("prompt_tokens", 0)) for e in tu)
    comp_t = sum(int(e.get("completion_tokens", 0)) for e in tu)
    total_t = sum(int(e.get("total_tokens", 0)) for e in tu)
    model_t = sum(
        int(e.get("total_tokens", 0)) for e in tu
        if e.get("phase") in ("generate_sysml_activity", "generate_state_machine")
    )
    code_t = total_t - model_t

    problem["passed"] = "True" if passed else "False"
    problem["route"] = final_route
    problem["prompt_tokens"] = prompt_t
    problem["completion_tokens"] = comp_t
    problem["total_tokens"] = total_t
    problem["model_tokens"] = model_t
    problem["code_tokens"] = code_t
    problem["rounds"] = rounds_used
    problem["pass_round"] = pass_round
    problem["escalated"] = escalated
    problem["diagrams_generated"] = diagrams_generated
    problem["latency_s"] = round(latency_s, 3)
