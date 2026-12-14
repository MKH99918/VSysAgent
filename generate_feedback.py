"""VSysAgent paper implementation. Adapted from StructGen."""
import configparser
import os
import re
import statistics
from openai import OpenAI
from utils import get_config, generate_completion, extract_state_machine, extract_sysml_activity


def get_configuration_parameters(code_model):
    return get_config(), code_model


def generate_sysml_activity_diagram(
    client: OpenAI,
    problem: dict,
    model_name: str,
    config: configparser.ConfigParser,
    additional_text: bool = False,
):
    """Generate SysML activity diagram for a problem."""
    uml_type = "sysml_activity"
    max_attempts = config.getint("feedback", "max_plantUML_attempts")
    line_budget = config.getint("UML", "max_activity_lines")
    max_compression = config.getint("UML", "max_compression_retries")
    base_cap = config.getint("eval", "max_tokens_activity")
    global_cap = config.getint("eval", "max_tokens")
    attempts = 0
    compression_retries = 0
    compress_hint = ""
    cap_override = None
    last_diagram = None

    while attempts < max_attempts:
        attempts += 1
        err_text = problem.get("error_additional_text", "") if additional_text and problem.get("error_additional_text") else ""
        if compress_hint:
            err_text = (err_text + "\n" + compress_hint) if err_text else compress_hint

        result = generate_completion(
            client, problem, model_name,
            generate_type="generate_sysml_activity",
            config=config,
            additional_text=err_text,
            max_tokens_override=cap_override,
        )

        # Truncated by the API token cap: first demand brevity, then escalate cap
        if getattr(result, "finish_reason", None) == "length":
            if attempts >= 2 and cap_override is None:
                cap_override = min(int(base_cap * 1.5), global_cap)
                print(f"  [SysML Activity] Truncated again; escalating cap to {cap_override}")
            elif cap_override is not None and cap_override < global_cap:
                cap_override = global_cap
                print(f"  [SysML Activity] Still truncated; escalating cap to {cap_override}")
            compress_hint = (
                "Your previous response was cut off. Reason briefly and directly: "
                "do not explain PlantUML syntax, do not compare alternative designs. "
                f"Regenerate a single complete PlantUML block, strictly under {line_budget} lines, "
                "keeping only essential actions, decisions and loops."
            )
            print(f"  [SysML Activity] Truncated on attempt {attempts}, requesting compact retry...")
            continue

        diagram, status = extract_sysml_activity(result)
        if status:
            last_diagram = diagram
            n_lines = len(diagram.splitlines())
            if n_lines > line_budget and compression_retries < max_compression:
                compression_retries += 1
                compress_hint = (
                    f"Your previous diagram had {n_lines} lines, exceeding the budget of {line_budget}. "
                    f"Regenerate it strictly within {line_budget} lines: merge consecutive trivial steps, "
                    f"drop generic input validation/exception handling not required by the task, "
                    f"remove comments/notes/swimlanes/stereotypes, and output only the PlantUML block."
                )
                print(f"  [SysML Activity] {n_lines} lines > budget {line_budget}, requesting compression...")
                continue
            problem[uml_type] = diagram
            if n_lines > line_budget:
                print(f"  [SysML Activity] Accepted over-budget diagram after {compression_retries} "
                      f"compression retries ({n_lines} lines)")
            else:
                print(f"  [SysML Activity] Generated successfully (attempt {attempts}, {n_lines} lines)")
            return
        else:
            problem[uml_type] = problem.get(uml_type, f"extract {uml_type} failed")
            print(f"  [SysML Activity] Extraction failed on attempt {attempts}, retrying...")
            if attempts == 1:
                print(f"  [SysML Activity] Raw response (first 800 chars): {str(result)[:800] if result else 'EMPTY'}")

    print(f"  [SysML Activity] Failed after {max_attempts} attempts")


def generate_state_machine_diagram(
    client: OpenAI,
    problem: dict,
    model_name: str,
    config: configparser.ConfigParser,
    additional_text: bool = False,
):
    """Generate state machine diagram for a problem."""
    uml_type = "state_machine"
    max_attempts = config.getint("feedback", "max_plantUML_attempts")
    line_budget = config.getint("UML", "max_state_machine_lines")
    max_compression = config.getint("UML", "max_compression_retries")
    base_cap = config.getint("eval", "max_tokens_state_machine")
    global_cap = config.getint("eval", "max_tokens")
    attempts = 0
    compression_retries = 0
    compress_hint = ""
    cap_override = None
    last_diagram = None

    while attempts < max_attempts:
        attempts += 1
        err_text = problem.get("error_additional_text", "") if additional_text and problem.get("error_additional_text") else ""
        if compress_hint:
            err_text = (err_text + "\n" + compress_hint) if err_text else compress_hint

        result = generate_completion(
            client, problem, model_name,
            generate_type="generate_state_machine",
            config=config,
            additional_text=err_text,
            max_tokens_override=cap_override,
        )

        if getattr(result, "finish_reason", None) == "length":
            if attempts >= 2 and cap_override is None:
                cap_override = min(int(base_cap * 1.5), global_cap)
                print(f"  [State Machine] Truncated again; escalating cap to {cap_override}")
            elif cap_override is not None and cap_override < global_cap:
                cap_override = global_cap
                print(f"  [State Machine] Still truncated; escalating cap to {cap_override}")
            compress_hint = (
                "Your previous response was cut off. Reason briefly and directly: "
                "do not explain PlantUML syntax, do not compare alternative designs. "
                f"Regenerate a single complete PlantUML block, strictly under {line_budget} lines, "
                "keeping only essential states and transitions."
            )
            print(f"  [State Machine] Truncated on attempt {attempts}, requesting compact retry...")
            continue

        diagram, status = extract_state_machine(result)
        if status:
            last_diagram = diagram
            n_lines = len(diagram.splitlines())
            if n_lines > line_budget and compression_retries < max_compression:
                compression_retries += 1
                compress_hint = (
                    f"Your previous diagram had {n_lines} lines, exceeding the budget of {line_budget}. "
                    f"Regenerate it strictly within {line_budget} lines: merge equivalent states, "
                    f"drop fabricated Idle/Error states and entry/exit actions not required by the task, "
                    f"remove composite/parallel regions and comments, and output only the PlantUML block."
                )
                print(f"  [State Machine] {n_lines} lines > budget {line_budget}, requesting compression...")
                continue
            problem[uml_type] = diagram
            if n_lines > line_budget:
                print(f"  [State Machine] Accepted over-budget diagram after {compression_retries} "
                      f"compression retries ({n_lines} lines)")
            else:
                print(f"  [State Machine] Generated successfully (attempt {attempts}, {n_lines} lines)")
            return
        else:
            problem[uml_type] = problem.get(uml_type, f"extract {uml_type} failed")
            print(f"  [State Machine] Extraction failed on attempt {attempts}, retrying...")

    print(f"  [State Machine] Failed after {max_attempts} attempts")


SKIP_SENTINEL = "SKIPPED_BY_ADAPTIVE_ROUTER"


COMPLEXITY_KEYS = ("chars", "lines", "kw", "def", "nclass", "nest")


COMPLEXITY_WEIGHTS = {"chars": 1.0, "lines": 1.0, "kw": 2.0,
                      "def": 3.0, "nclass": 5.0, "nest": 2.0}


def complexity_features(text: str) -> dict:
    """Extract the six raw complexity features from a task specification."""
    text = text or ""
    lines = text.split("\n")
    kw = sum(len(re.findall(r"\b" + k + r"\b", text))
             for k in ("for", "while", "if", "elif", "else", "try", "except",
                       "switch", "case", "catch"))
    n_def = len(re.findall(r"\bdef\b", text))
    n_class = len(re.findall(r"\bclass\b", text))
    nest = max([len(ln) - len(ln.lstrip(" \t")) for ln in lines] or [0]) // 4
    return {"chars": len(text), "lines": len(lines), "kw": kw,
            "def": n_def, "nclass": n_class, "nest": nest}


def complexity_score(text: str) -> float:
    """Original hand-scaled deterministic complexity score (kept for
    backward compatibility / non-standardized routing)."""
    f = complexity_features(text)
    return (f["chars"] / 200.0 + f["lines"] * 0.5 + f["kw"] * 2.0
            + f["def"] * 3.0 + f["nclass"] * 5.0 + f["nest"] * 2.0)


def _mad(values: list) -> float:
    """Median absolute deviation, scaled to be comparable to a normal std."""
    med = statistics.median(values)
    raw = statistics.median([abs(v - med) for v in values])
    return raw / 0.6745 if raw > 0 else 1.0


def _stat_threshold(values: list, method: str, cfg) -> float:
    """Estimate a single absolute threshold from calibration-set scores."""
    if method == "quantile":
        q = cfg.getfloat("quantile", fallback=0.1)
        s = sorted(values)
        k = int(round(len(s) * q))
        return s[max(len(s) - k, 0)] if k else float("inf")
    if method == "zscore":
        zk = cfg.getfloat("z_k", fallback=1.5)
        return statistics.mean(values) + zk * statistics.pstdev(values)
    if method == "robust":
        rk = cfg.getfloat("robust_k", fallback=3.5)
        return statistics.median(values) + rk * _mad(values)
    if method == "tukey":
        tk = cfg.getfloat("tukey_k", fallback=1.5)
        q1, _, q3 = statistics.quantiles(values, n=4)
        return q3 + tk * (q3 - q1)
    raise ValueError(f"unknown routing method: {method}")


def _load_calib_ids(calib_file: str) -> set:
    """Read a calibration task-id list (one id per line)."""
    ids = set()
    if not calib_file or not os.path.exists(calib_file):
        return ids
    with open(calib_file, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                ids.add(line)
    return ids


def apply_adaptive_routing(problems: dict, config) -> dict:
    """Route each task BEFORE generation using a data-driven complexity
    threshold. The threshold and the feature standardization parameters are
    estimated on an independent calibration set and then FROZEN, so the same
    rule is applied unchanged to every evaluated task."""
    if config.has_section("routing"):
        cfg = config["routing"]
    else:
        # Always use a SectionProxy so getfloat/getboolean are available
        _empty = configparser.ConfigParser()
        _empty.add_section("routing")
        cfg = _empty["routing"]
    method = cfg.get("method", fallback="quantile")
    standardize = cfg.getboolean("standardize", fallback=True)
    calib_file = cfg.get("calib_file", fallback="")

    # Raw features for every task
    feats = {t: complexity_features(p.get("prompt", "")) for t, p in problems.items()}

    # Calibration ids; fall back to the current set only when no file given
    calib_ids = _load_calib_ids(calib_file) & set(feats)
    if not calib_ids:
        calib_ids = set(feats)
        print("[adaptive] WARNING: no usable calibration file; estimating "
              "threshold on the current set. Use an independent calib_file "
              "for the final experiment to avoid leakage.")
    print(f"[adaptive] method={method} standardize={standardize} "
          f"calibration={len(calib_ids)} tasks")

    # Build the per-task score, optionally with robust feature standardization
    if standardize:
        centers, scales = {}, {}
        for key in COMPLEXITY_KEYS:
            vals = [feats[t][key] for t in calib_ids]
            centers[key] = statistics.median(vals)
            scales[key] = _mad(vals)

        def composite(t):
            z = {k: (feats[t][k] - centers[k]) / scales[k] for k in COMPLEXITY_KEYS}
            return sum(COMPLEXITY_WEIGHTS[k] * z[k] for k in COMPLEXITY_KEYS)
    else:
        def composite(t):
            return complexity_score(problems[t].get("prompt", ""))

    scores = {t: composite(t) for t in feats}
    calib_scores = [scores[t] for t in calib_ids]
    cut = _stat_threshold(calib_scores, method, cfg)
    print(f"[adaptive] frozen threshold={cut:.3f}")

    for t, s in scores.items():
        p = problems[t]
        if s >= cut:
            p["route"] = "full_sysml"
        else:
            p["route"] = "no_sysml"
            for ut in ("sysml_activity", "state_machine"):
                if not p.get(ut):
                    p[ut] = SKIP_SENTINEL
    n_full = sum(1 for p in problems.values() if p["route"] == "full_sysml")
    print(f"[adaptive] {n_full}/{len(problems)} tasks routed to full SysML pipeline")
    return problems
