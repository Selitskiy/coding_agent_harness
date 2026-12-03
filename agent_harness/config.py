"""Configuration and path handling (standard library only)."""
from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Root configuration must be a JSON object")
    if not isinstance(config.get("agents"), dict) or not config["agents"]:
        raise ValueError("Configuration requires a nonempty 'agents' map")
    if not isinstance(config.get("experiments"), list):
        raise ValueError("Configuration requires an 'experiments' list")
    for exp in config["experiments"]:
        if not isinstance(exp, dict) or not all(k in exp for k in ("name", "agent", "prompt_file")):
            raise ValueError("Each experiment requires name, agent, and prompt_file")
        if exp["agent"] not in config["agents"]:
            raise ValueError(f"Unknown agent {exp['agent']!r} in {exp['name']!r}")
    return config, config_path.parent


def resolve_path(value: str | Path, base: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return (expanded if expanded.is_absolute() else base / expanded).resolve()


def resolve_agent(config: dict, exp: dict) -> dict:
    """Merge a profile and apply the experiment model over its default_model."""
    agent = deep_merge(config["agents"][exp["agent"]], exp.get("agent_overrides") or {})
    if "model" in exp:
        model = exp["model"]
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Experiment model must be a nonempty string")
        if agent.get("kind") == "opencode" and "/" not in model:
            model = f"brain/{model}"
        agent["default_model"] = model
    return agent


def project_paths(exp: dict, base: Path) -> tuple[Path | None, Path | None]:
    """Resolve optional experiment archive/sandbox paths against its config."""
    for key in ("initial_project_tarball", "sandbox_dir"):
        if key in exp and (not isinstance(exp[key], str) or not exp[key].strip()):
            raise ValueError(f"{key} must be a nonempty path string")
    archive = resolve_path(exp["initial_project_tarball"], base) if "initial_project_tarball" in exp else None
    sandbox = resolve_path(exp["sandbox_dir"], base) if "sandbox_dir" in exp else None
    if archive is not None and sandbox is None:
        raise ValueError("initial_project_tarball requires sandbox_dir")
    return archive, sandbox


def resolve_metric_subdirectories(exp: dict, root: Path) -> dict[str, str]:
    """Resolve named change-report scopes inside the sandbox/workspace root."""
    scopes = exp.get("metrics_subdirectories", {})
    if not isinstance(scopes, dict):
        raise ValueError("metrics_subdirectories must be an object mapping names to paths")
    result = {}
    root = Path(root).resolve()
    for name, value in scopes.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(value, str) or not value.strip():
            raise ValueError("metrics_subdirectories names and paths must be nonempty strings")
        path = resolve_path(value, root)
        if not path.is_relative_to(root):
            raise ValueError(f"metrics_subdirectories path must stay inside the workspace: {value}")
        result[name] = path.relative_to(root).as_posix()
    return result


def resolve_metric_loc_exclusions(exp: dict) -> list[str]:
    """Validate sandbox-relative glob patterns excluded from text LOC totals."""
    from .workspace_metrics import validate_loc_exclude_patterns

    patterns = exp.get("metrics_loc_exclude", [])
    if not isinstance(patterns, list):
        raise ValueError("metrics_loc_exclude must be an array of relative glob patterns")
    return validate_loc_exclude_patterns(patterns)


def argv_parts(value: str | list[str]) -> list[str]:
    if isinstance(value, str):
        return shlex.split(value, posix=True)
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return list(value)
    raise ValueError("'command' must be a nonempty string or list of strings")


def resolve_args(args: list[str], base: Path) -> list[str]:
    """Resolve explicit paths without interpreting arbitrary CLI values as paths."""
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("'args' must be a list of strings")
    result = []
    for arg in args:
        prefix = ""
        value = arg
        if arg.startswith("-") and "=" in arg:
            flag, value = arg.split("=", 1)
            prefix = flag + "="
        if value.startswith(("/", "./", "../", "~", "$")):
            value = str(resolve_path(value, base))
        result.append(prefix + value)
    return result


def deep_merge(a: dict, b: dict) -> dict:
    result = {**a}
    for key, val in b.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = val
    return result
