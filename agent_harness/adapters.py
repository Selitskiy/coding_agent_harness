"""Map requested inference settings to agent-specific, observable controls.

Important: forwarding a parameter to a CLI is not proof that the underlying model honors it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from .config import argv_parts, deep_merge


@dataclass
class Plan:
    argv: list[str]
    stdin_prompt: bool
    env: dict[str, str] = field(default_factory=dict)
    forwarded: dict[str, str] = field(default_factory=dict)
    unsupported: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    format: str = "text"
    session_id: str | None = None
    prompt_arg_index: int | None = None
    launch_prefix: list[str] = field(default_factory=list)

    def mark(self, key: str, target: str) -> None:
        self.forwarded[key] = target

    def reject(self, key: str, why: str) -> None:
        self.unsupported[key] = why


# Names are intentionally stable across adapters, including when a CLI cannot use them.
CANONICAL = {
    "reasoning_effort", "temperature", "top_p", "top_k", "seed", "min_p",
    "frequency_penalty", "presence_penalty", "repetition_penalty", "context_window",
    "max_output_tokens", "auto_compact_tokens", "compaction_reserved",
    "text_verbosity", "reasoning_summary", "provider_options",
}


def _check_keys(inference: dict) -> None:
    unknown = set(inference) - CANONICAL
    if unknown:
        raise ValueError(f"Unknown inference keys: {', '.join(sorted(unknown))}. "
                         "Put provider-specific keys in provider_options.")
    if "provider_options" in inference and not isinstance(inference["provider_options"], dict):
        raise ValueError("provider_options must be an object")


def _prompt_size_guard(prompt_file: Path, limit_bytes: int = 100_000) -> str:
    size = prompt_file.stat().st_size
    if size > limit_bytes:
        raise ValueError(f"Prompt is {size} bytes. OpenCode uses a positional prompt; "
                         "this harness caps it at 100 KB to avoid OS argument-size errors. "
                         "Use a shorter prompt that references project files, or build a "
                         "version-tested file-based custom OpenCode command.")
    return prompt_file.read_text(encoding="utf-8")


def _append_flags(plan: Plan, args: list[str] | None) -> None:
    if args:
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            raise ValueError("'args' must be a list of strings")
        plan.argv.extend(args)


def _auto_resume_id(agent: dict, command: list[str], kind: str, selectors: set[str]) -> str | None:
    if "_resume_session_id" not in agent:
        return None
    session_id = agent["_resume_session_id"]
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", session_id):
        raise ValueError(f"{kind} resume requires a valid, explicit session ID")
    args = agent.get("args") or []
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("'args' must be a list of strings")
    if any(arg.split("=", 1)[0] in selectors for arg in [*command, *args]):
        raise ValueError(f"Automatic {kind} resume conflicts with configured session selectors")
    return session_id


def claude(agent: dict, inf: dict, prompt_file: Path, run_dir: Path) -> Plan:
    command = argv_parts(agent.get("command", "claude"))
    resume_id = _auto_resume_id(agent, command, "Claude", {
        "--resume", "-r", "--continue", "-c", "--session-id", "--fork-session",
    })
    args = agent.get("args") or []
    if resume_id is not None:
        try:
            valid_uuid = str(UUID(resume_id)) == resume_id.lower()
        except ValueError:
            valid_uuid = False
        if not valid_uuid:
            raise ValueError("Claude resume requires a valid UUID session ID")
        if any(arg.split("=", 1)[0] == "--no-session-persistence" for arg in [*command, *args]):
            raise ValueError("Claude resume requires session persistence; remove --no-session-persistence")
    plan = Plan(command +
                ["-p", "--output-format", "stream-json", "--verbose"],
                stdin_prompt=True, env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}, format="jsonl")
    # Know the transcript identity even if the process never emits a final result.
    selectors = ("--resume", "--continue", "--session-id", "-r", "-c")
    if resume_id is not None:
        plan.session_id = resume_id
        plan.argv += ["--resume", resume_id]
        plan.notes.append(f"Resuming existing Claude session {resume_id}.")
    elif not any(arg.split("=", 1)[0] in selectors for arg in args):
        plan.session_id = str(uuid4())
        plan.argv += ["--session-id", plan.session_id]
    else:
        for index, arg in enumerate(args):
            if arg.startswith("--session-id="):
                plan.session_id = arg.split("=", 1)[1]
            elif arg == "--session-id" and index + 1 < len(args):
                plan.session_id = args[index + 1]
    if agent.get("default_model"):
        plan.argv += ["--model", agent["default_model"]]
    if "reasoning_effort" in inf:
        plan.argv += ["--effort", str(inf["reasoning_effort"])]
        plan.mark("reasoning_effort", "CLI --effort (model-dependent)")
        plan.env["__UNSET_CLAUDE_CODE_EFFORT_LEVEL__"] = "1"  # removed in runner
    if "context_window" in inf:
        plan.env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(inf["context_window"])
        plan.mark("context_window", "Claude client-assumed context only; recognized IDs may ignore it")
    if "auto_compact_tokens" in inf:
        plan.env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(inf["auto_compact_tokens"])
        plan.mark("auto_compact_tokens", "Claude compaction window, not a hard prompt limit")
    if "max_output_tokens" in inf:
        plan.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(inf["max_output_tokens"])
        plan.mark("max_output_tokens", "Claude Code output-token setting, subject to model limit")
    if agent.get("claude_settings"):
        plan.argv += ["--settings", json.dumps(agent["claude_settings"], separators=(",", ":"))]
    if agent.get("debug", False):
        plan.argv += ["--debug-file", str(run_dir / "claude-debug.log")]
    _append_flags(plan, agent.get("args"))
    for k in inf:
        if k not in plan.forwarded:
            plan.reject(k, "Claude Code CLI does not expose this as a standard inference setting")
    plan.notes.append("The selected Claude/gateway model must accept the requested effort. "
                      "A CLI flag alone does not verify server-side application.")
    return plan


def codex(agent: dict, inf: dict, prompt_file: Path, run_dir: Path) -> Plan:
    command = argv_parts(agent.get("command", "codex"))
    resume_id = agent.get("_resume_session_id")
    if "_resume_session_id" in agent:
        if not isinstance(resume_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", resume_id):
            raise ValueError("Codex resume requires a valid, explicit session ID")
        args = agent.get("args") or []
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError("'args' must be a list of strings")
        selectors = {"resume", "fork", "--last", "--all", "--resume", "--continue",
                     "--session-id", "--thread-id"}
        if any(arg.split("=", 1)[0] in selectors for arg in [*command, *args]):
            raise ValueError("Automatic Codex resume conflicts with configured session selectors")
        if agent.get("ephemeral", False) or any(
                arg.split("=", 1)[0] == "--ephemeral" for arg in [*command, *args]):
            raise ValueError("Codex resume requires persistent sessions; remove ephemeral mode")
    plan = Plan(command +
                ["exec", "--json", "-c", "features.memories=false"],
                stdin_prompt=True, format="jsonl")
    if agent.get("default_model"):
        plan.argv += ["--profile", agent["default_model"]]
    mappings = {
        "reasoning_effort": "model_reasoning_effort",
        "context_window": "model_context_window",
        "auto_compact_tokens": "model_auto_compact_token_limit",
        "text_verbosity": "model_verbosity",
        "reasoning_summary": "model_reasoning_summary",
    }
    for key, codex_name in mappings.items():
        if key in inf:
            v = inf[key]
            val = json.dumps(v) if isinstance(v, str) else str(v).lower()
            plan.argv += ["-c", f"{codex_name}={val}"]
            plan.mark(key, f"Codex -c {codex_name}; model/context limits still apply")
    if agent.get("ephemeral", False):
        plan.argv.append("--ephemeral")
    for key, val in (agent.get("codex_config") or {}).items():
        plan.argv += ["-c", f"{key}={json.dumps(val)}"]
    _append_flags(plan, agent.get("args"))
    if resume_id is not None:
        # exec-level options such as --sandbox/--profile must precede resume.
        plan.argv += ["resume", resume_id]
        plan.session_id = resume_id
        plan.notes.append(f"Resuming existing Codex session {resume_id}.")
    plan.argv.append("-")  # explicitly read prompt from stdin
    for k in inf:
        if k not in plan.forwarded:
            plan.reject(k, "Codex CLI has no documented general-purpose control for this parameter")
    return plan


def opencode(agent: dict, inf: dict, prompt_file: Path, run_dir: Path) -> Plan:
    command = argv_parts(agent.get("command", "opencode"))
    resume_id = _auto_resume_id(agent, command, "OpenCode", {"--session", "-s", "--continue", "-c", "--fork"})
    plan = Plan(command + ["run", "--format", "json"],
                stdin_prompt=False, format="jsonl")
    model = agent.get("default_model")
    primary = agent.get("opencode_agent", "build")
    if model:
        plan.argv += ["--model", model]
    plan.argv += ["--agent", primary]
    # Runtime inline overrides are higher precedence than project/global JSON config.
    override: dict[str, Any] = {"agent": {primary: {}}}
    agent_over = override["agent"][primary]
    if model:
        agent_over["model"] = model
    pmap = {
        "temperature": "temperature",
        "top_p": "top_p",
        "reasoning_effort": "reasoningEffort",
        "text_verbosity": "textVerbosity",
        "reasoning_summary": "reasoningSummary",
    }
    for src, target in pmap.items():
        if src in inf:
            agent_over[target] = inf[src]
            plan.mark(src, f"OpenCode agent.{primary}.{target}; provider support unverified")
    # Pass flexible provider options verbatim, but do not imply vLLM honored them.
    if "provider_options" in inf:
        agent_over.update(inf["provider_options"])
        plan.mark("provider_options", "OpenCode agent extra options (verbatim SDK keys)")
    for k in ["top_k", "min_p", "seed", "frequency_penalty", "presence_penalty", "repetition_penalty"]:
        if k in inf:
            plan.reject(k, "Supply this using provider_options with the exact SDK-specific key; "
                            "no cross-provider mapping is guaranteed")
    if "context_window" in inf or "max_output_tokens" in inf:
        if not model or "/" not in model:
            raise ValueError("OpenCode context/output metadata requires provider/model format")
        provider, model_id = model.split("/", 1)
        limit = override.setdefault("provider", {}).setdefault(provider, {}).setdefault(
            "models", {}).setdefault(model_id, {}).setdefault("limit", {})
        if "context_window" in inf:
            limit["context"] = inf["context_window"]
            plan.mark("context_window", "OpenCode model limit.context metadata, not vLLM max_model_len")
        if "max_output_tokens" in inf:
            limit["output"] = inf["max_output_tokens"]
            plan.mark("max_output_tokens", "OpenCode model limit.output metadata; not necessarily API cap")
    if "compaction_reserved" in inf:
        override.setdefault("compaction", {})["reserved"] = inf["compaction_reserved"]
        plan.mark("compaction_reserved", "OpenCode v1 compaction.reserved")
    if "auto_compact_tokens" in inf:
        plan.reject("auto_compact_tokens", "No exact OpenCode v1 threshold: set compaction_reserved instead")
    configured = agent.get("opencode_config", {})
    if not isinstance(configured, dict):
        raise ValueError("opencode_config must be an object")
    plan.env["OPENCODE_CONFIG_CONTENT"] = json.dumps(deep_merge(configured, override), separators=(",", ":"))
    if agent.get("variant"):
        plan.argv += ["--variant", str(agent["variant"])]
    _append_flags(plan, agent.get("args"))
    if resume_id is not None:
        plan.argv += ["--session", resume_id]
        plan.session_id = resume_id
        plan.notes.append(f"Resuming existing OpenCode session {resume_id}.")
    plan.prompt_arg_index = len(plan.argv)
    plan.argv.append(_prompt_size_guard(prompt_file))
    plan.notes.append("OpenCode merges multiple config sources. OPENCODE_CONFIG_CONTENT is an "
                      "inline override; inspect 'opencode debug config' for effective settings.")
    return plan


def generic(agent: dict, inf: dict, prompt_file: Path, run_dir: Path) -> Plan:
    # Generic adapters may pass arbitrary settings as flags or environment variables.
    transport = agent.get("prompt_transport", "stdin")
    if transport not in {"stdin", "argument", "file", "none"}:
        raise ValueError(f"Invalid prompt_transport: {transport}")
    command = argv_parts(agent["command"])
    replacements = {k: str(v) for k, v in inf.items() if not isinstance(v, dict)}
    replacements.update(model=str(agent.get("default_model", "")), prompt_file=str(prompt_file),
                        run_dir=str(run_dir))
    try:
        command = [arg.format_map(replacements) for arg in command]
    except KeyError as e:
        raise ValueError(f"Missing placeholder for generic command: {e}") from e
    plan = Plan(command, stdin_prompt=transport == "stdin", format=agent.get("format", "text"))
    for key, flag in (agent.get("parameter_flags") or {}).items():
        value = agent.get("default_model") if key == "model" else inf.get(key)
        if value is not None:
            plan.argv.extend([flag, str(value)])
            plan.mark(key, f"generic CLI flag {flag}")
    for key, env_name in (agent.get("parameter_env") or {}).items():
        value = agent.get("default_model") if key == "model" else inf.get(key)
        if value is not None:
            plan.env[env_name] = str(value)
            plan.mark(key, f"generic env {env_name}")
    _append_flags(plan, agent.get("args"))
    if transport == "argument":
        plan.prompt_arg_index = len(plan.argv)
        plan.argv.append(_prompt_size_guard(prompt_file))
    elif transport == "file":
        plan.argv.append(str(prompt_file))
    for k in inf:
        if k not in plan.forwarded:
            if any("{" + k + "}" in arg for arg in argv_parts(agent["command"])):
                plan.mark(k, "generic command template")
            else:
                plan.reject(k, "Not mapped in generic parameter_flags/parameter_env/command template")
    return plan


ADAPTERS = {"claude": claude, "codex": codex, "opencode": opencode, "generic": generic}


def build_plan(agent: dict, inference: dict, prompt_file: Path, run_dir: Path) -> Plan:
    _check_keys(inference)
    kind = agent.get("kind", "generic")
    if kind not in ADAPTERS:
        raise ValueError(f"Unknown adapter kind: {kind}")
    return ADAPTERS[kind](agent, inference, prompt_file, run_dir)
