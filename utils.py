"""VSysAgent paper implementation. Adapted from StructGen."""
import configparser
import json
import os
import re
from typing import List, Optional, Tuple
from openai import OpenAI
from urllib.parse import urlsplit


class CompletionResult(str):
    """A string subclass carrying API metadata (usage, finish_reason)."""
    def __new__(cls, text, usage=None, finish_reason=None):
        obj = super().__new__(cls, text if text is not None else "")
        obj.usage = usage
        obj.finish_reason = finish_reason
        return obj


def get_config(config_path: str = None) -> configparser.ConfigParser:
    """Read configuration file."""
    config = configparser.ConfigParser()
    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.ini")
    config.read(config_path)
    return config


def get_client(config: configparser.ConfigParser) -> OpenAI:
    """Read the endpoint and credential from the process environment."""
    base_url = os.environ["VSYS_BASE_URL"]
    endpoint = urlsplit(base_url)
    local = endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not endpoint.hostname or endpoint.username is not None or endpoint.query
            or endpoint.fragment or "\\" in base_url or any(c.isspace() for c in base_url)
            or not (endpoint.scheme == "https" or (local and endpoint.scheme == "http"))):
        raise ValueError("Use an HTTPS endpoint without credentials, query or fragment (HTTP only on loopback).")
    api_key = os.environ["VSYS_API_KEY"].strip()
    if not api_key:
        raise ValueError("VSYS_API_KEY must be set in the inference environment.")
    # Force gzip: the installed httpx2 brotli decoder is incompatible with
    # the Brotli package (process() takes no keyword arguments).
    return OpenAI(base_url=base_url, api_key=api_key,
                  timeout=180.0, max_retries=1,
                  default_headers={"Accept-Encoding": "gzip"})


def get_uml_types(config: configparser.ConfigParser) -> List[str]:
    """Get list of configured UML types."""
    types_str = config.get("UML", "uml_types")
    return [t.strip() for t in types_str.split(",") if t.strip()]


def read_md_file(file_path: str) -> Optional[str]:
    """Read a markdown/text file."""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None


def construct_prompt(user_prompt: str, prompt_language: str, system_role: str = None) -> List[dict]:
    """Construct a chat completion prompt."""
    if system_role is None:
        system_role = f"You are a professional {prompt_language} programmer."
    return [
        {"role": "system", "content": system_role},
        {"role": "user", "content": user_prompt},
    ]


def get_phase_max_tokens(config: configparser.ConfigParser, generate_type: str) -> int:
    """Return per-phase max_tokens, falling back to the global max_tokens."""
    key_map = {
        "generate_sysml_activity": "max_tokens_activity",
        "generate_state_machine": "max_tokens_state_machine",
        "generate_function_code": "max_tokens_code",
    }
    key = key_map.get(generate_type)
    if key and config.has_option("eval", key):
        return config.getint("eval", key)
    return config.getint("eval", "max_tokens")


def generate_one_completion(
    client: OpenAI, messages: List[dict], config: configparser.ConfigParser,
    model_name: str, generate_type: str = None, max_tokens_override: int = None,
) -> CompletionResult:
    """Generate a single completion from the LLM."""
    resolved_model = model_name
    max_tokens = max_tokens_override or get_phase_max_tokens(config, generate_type)
    # Qwen3.8, Kimi, and DeepSeek-V4 on Bailian default to thinking mode; disable it
    # for the fast, non-reasoning comparison (extra_body is ignored by other endpoints).
    extra_body = ({"enable_thinking": False}
                  if ("qwen3.8" in resolved_model or "kimi" in resolved_model or "deepseek-v4" in resolved_model)
                  else None)
    try:
        completion = client.chat.completions.create(
            model=resolved_model,
            messages=messages,
            temperature=config.getfloat("eval", "temperature"),
            top_p=config.getfloat("eval", "top_p"),
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        if not completion.choices:
            print("Model returned no choices.")
            return CompletionResult("", completion.usage, None)
        choice = completion.choices[0]
        content = choice.message.content or ""
        # Do not persist an echoed credential in results or subsequent prompts.
        key = os.environ.get("VSYS_API_KEY", "").strip()
        if key and key in content:
            content = content.replace(key, "[REDACTED]")
        return CompletionResult(content, completion.usage, choice.finish_reason)
    except Exception as exc:
        # Provider errors can quote authorization headers or request bodies.
        print("Model request failed:", type(exc).__name__)
        return CompletionResult("Error generating completion", None, None)


def generate_completion(
    client: OpenAI,
    problem: dict,
    model_name: str,
    generate_type: str,
    config: configparser.ConfigParser,
    additional_text: str = "",
    prompt_language: str = "python",
    max_tokens_override: int = None,
) -> str:
    """
    Generate a completion for a specific task type.

    Args:
        generate_type: One of "generate_sysml_activity", "generate_state_machine", "generate_function_code"
    """
    prompt_file_path = config.get("prompt", generate_type)
    if generate_type in ("generate_sysml_activity", "generate_state_machine"):
        user_prompt = read_md_file(prompt_file_path).format(
            dataset_prompt=problem["prompt"],
            prompt_language=prompt_language,
        )
        # Ablation: single_uml asks for a classic simple UML flowchart
        if config.has_section("ablation"):
            abl_mode = config.get("ablation", "mode", fallback="full")
            if abl_mode == "single_uml" and generate_type == "generate_sysml_activity":
                user_prompt += (
                    "\n\nMODE OVERRIDE: Produce a CLASSIC simple UML flowchart, not a SysML "
                    "activity diagram. Use only start, process, decision (if/loop), and end nodes "
                    "in standard PlantUML. No object flow, no partitions/swimlanes, no SysML "
                    "stereotypes, no notes. Keep it minimal."
                )
    elif generate_type == "generate_function_code":
        mode = "full"
        if config.has_section("ablation"):
            mode = config.get("ablation", "mode", fallback="full")
        user_prompt = build_code_prompt(problem, prompt_language, mode)
    else:
        raise ValueError(f"Invalid generate_type: {generate_type}")
    user_prompt += f"\n{additional_text}"
    prompt = construct_prompt(user_prompt, prompt_language)
    result = generate_one_completion(
        client, prompt, config, model_name, generate_type,
        max_tokens_override=max_tokens_override,
    )

    # Normalize token_usage (may be a JSON string when resuming from CSV)
    tu = problem.get("token_usage")
    if isinstance(tu, str):
        try:
            tu = json.loads(tu)
        except Exception:
            tu = []
    if not isinstance(tu, list):
        tu = []
    problem["token_usage"] = tu

    # Record per-call token usage
    usage = getattr(result, "usage", None)
    if usage is not None:
        try:
            reasoning_tokens = 0
            if usage.completion_tokens_details and getattr(usage.completion_tokens_details, "reasoning_tokens", None):
                reasoning_tokens = usage.completion_tokens_details.reasoning_tokens
            entry = {
                "phase": generate_type,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "total_tokens": usage.total_tokens,
                "finish_reason": getattr(result, "finish_reason", None),
            }
            problem["token_usage"].append(entry)
        except Exception as e:
            print("Could not record usage:", type(e).__name__)
    return result


def extract_sysml_activity(response: str) -> Tuple[str, bool]:
    """Extract SysML activity diagram from ```plantuml``` blocks. Returns (code, success)."""
    if not isinstance(response, str):
        return "Input must be a string", False
    try:
        matches = re.findall(r"```plantuml(.*?)```", response, re.DOTALL)
        if matches:
            return matches[0].strip(), True
        matches = re.findall(r"@startuml(.*?)@enduml", response, re.DOTALL)
        if matches:
            return "@startuml" + matches[0].strip() + "\n@enduml", True
        return "extract sysml_activity failed", False
    except Exception as e:
        return f"Error during extraction: {str(e)}", False


def extract_state_machine(response: str) -> Tuple[str, bool]:
    """Extract state machine from ```state_machine_uml``` blocks. Returns (code, success)."""
    if not isinstance(response, str):
        return "Input must be a string", False
    try:
        matches = re.findall(r"```state_machine_uml(.*?)```", response, re.DOTALL)
        if matches:
            return matches[0].strip(), True
        matches = re.findall(r"```plantuml(.*?)```", response, re.DOTALL)
        if matches:
            code = matches[0].strip()
            if "[*]" in code or "state " in code:
                return code, True
        matches = re.findall(r"@startuml(.*?)@enduml", response, re.DOTALL)
        if matches:
            return "@startuml" + matches[0].strip() + "\n@enduml", True
        return "extract state_machine failed", False
    except Exception as e:
        return f"Error during extraction: {str(e)}", False


def build_code_prompt(problem: dict, prompt_language: str, mode: str) -> str:
    """Build the code-generation prompt according to the ablation mode."""
    head = (
        "**OUTPUT DISCIPLINE (highest priority):**\n"
        "- Do NOT restate the problem or narrate reasoning; think for at most 5 short bullet points.\n"
        "- Output one single code block with the complete function, nothing else.\n\n"
        "### Task Description:\n\n"
        "Write a complete {lang} function that implements the functional description below."
    ).format(lang=prompt_language)

    activity = problem.get("sysml_activity", "")
    state = problem.get("state_machine", "")
    sections = []
    constraints = []

    if mode == "no_sysml":
        activity, state = "", ""
    elif mode == "adaptive":
        # Tasks not routed to modeling carry a skip sentinel; treat as no diagram.
        if activity == "SKIPPED_BY_ADAPTIVE_ROUTER":
            activity = ""
        if state == "SKIPPED_BY_ADAPTIVE_ROUTER":
            state = ""
    elif mode == "single_uml":
        state = ""
    elif mode == "activity_only":
        state = ""
    elif mode == "state_only":
        activity = ""

    if activity:
        sections.append(
            "2. **Process Diagram (must follow its flow, decisions, loops and returns):**\n"
            "```plantuml\n{act}\n```".format(act=activity)
        )
        constraints.append("The code must follow the process diagram exactly.")
    if state:
        sections.append(
            "{n}. **State Machine Diagram (must respect states, guards and entry/exit actions):**\n"
            "```state_machine_uml\n{st}\n```".format(n=3 if activity else 2, st=state)
        )
        constraints.append("The code must manage state as modeled in the state machine.")

    body = [head, "1. **Functional Description Code:**\n```" + prompt_language + "\n" + problem["prompt"] + "\n```"]
    body.extend(sections)
    body.append("### Output:\n```" + prompt_language + "\n[your code here]\n```")
    if constraints:
        body.append("### Requirements:\n" + "\n".join(constraints))
    return "\n\n".join(body)


NATIVE_TOOLS = {
    "gpp": r"D:\Miniconda\Library\mingw-w64\bin\g++.exe",
    "javac": r"D:\Miniconda\Library\bin\javac.exe",
    "java": r"D:\Miniconda\Library\bin\java.exe",
    "node": r"D:\Miniconda\node.exe",
}
