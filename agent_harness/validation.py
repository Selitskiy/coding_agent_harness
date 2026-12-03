"""Resolve and run an independent, explicitly configured task validator."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .config import resolve_args, resolve_path
from .launch import describe_launch, redact_configuration
from .processes import ownership_environment, track_process


@dataclass
class ValidationSpec:
    command: list[str]
    cwd: Path
    env: dict[str, str]
    timeout_seconds: int


def resolve_validation(exp: dict, base: Path, default_cwd: Path) -> ValidationSpec | None:
    """Check a validator configuration without creating paths or running it."""
    if "validation" not in exp:
        return None
    value = exp["validation"]
    if not isinstance(value, dict):
        raise ValueError("validation must be an object")
    unknown = set(value) - {"command", "cwd", "env", "timeout_seconds"}
    if unknown:
        raise ValueError("Unknown validation fields: " + ", ".join(sorted(map(str, unknown))))
    command = value.get("command")
    if (not isinstance(command, list) or not command
            or not all(isinstance(arg, str) and "\0" not in arg for arg in command)
            or not command[0].strip()):
        raise ValueError("validation.command must be a nonempty argv list of strings")
    cwd = value.get("cwd")
    if "cwd" in value and (not isinstance(cwd, str) or not cwd.strip() or "\0" in cwd):
        raise ValueError("validation.cwd must be a nonempty path string")
    timeout = value.get("timeout_seconds", 900)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
        raise ValueError("validation.timeout_seconds must be a positive integer")
    configured_env = value.get("env", {})
    if not isinstance(configured_env, dict):
        raise ValueError("validation.env must be an object")
    env = {}
    for name, item in configured_env.items():
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
            raise ValueError("validation.env names must be valid environment variable names")
        if not isinstance(item, (str, int, float, bool)) or "\0" in str(item):
            raise ValueError("validation.env values must be non-null scalar values")
        env[name] = str(item)
    return ValidationSpec(command=resolve_args(command, base),
                          cwd=resolve_path(cwd, base) if cwd is not None else Path(default_cwd).resolve(),
                          env=env, timeout_seconds=timeout)


def validation_protected_paths(spec: ValidationSpec) -> list[Path]:
    """Identify explicitly named validator inputs that sandbox reset must preserve."""
    paths = set()
    script_suffixes = {".sh", ".bash", ".py", ".pl", ".rb", ".js", ".mjs", ".cjs"}
    for index, arg in enumerate(spec.command):
        value = arg.split("=", 1)[1] if arg.startswith("-") and "=" in arg else arg
        path = Path(value)
        if (path.is_absolute() and not path.is_dir()
                and (index == 0 or path.is_file() or path.suffix.lower() in script_suffixes)):
            paths.add(path.resolve())
    return sorted(paths)


def _environment(spec: ValidationSpec) -> dict[str, str]:
    env = os.environ.copy()
    env.update(spec.env)
    env.update(ownership_environment())
    return env


def _description(spec: ValidationSpec, env: dict[str, str]) -> dict:
    return {"status": "planned", "cwd": str(spec.cwd), "timeout_seconds": spec.timeout_seconds,
            **describe_launch(spec.command, spec.cwd, Path(os.devnull), stdin_prompt=False,
                              prompt_arg_index=None, environment=env,
                              overrides=dict(sorted({**spec.env, **ownership_environment()}.items())), unset=[])}


def describe_validation(spec: ValidationSpec) -> dict:
    """Describe a planned validator without touching its working directory or logs."""
    return _description(spec, _environment(spec))


def _stop_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    # A child can ignore SIGTERM even after its parent has exited.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_validation(spec: ValidationSpec, attempt_dir: Path, *, trigger: str | None = None) -> dict:
    """Run one validator with separate logs, without reading an agent's output."""
    env = _environment(spec)
    result = _description(spec, env)
    if trigger is not None:
        result["trigger"] = trigger
    directory = Path(attempt_dir) / "validation"
    stdout_file = directory / "stdout.txt"
    stderr_file = directory / "stderr.txt"
    result.update(stdout_file=str(stdout_file), stderr_file=str(stderr_file), exit_code=None)
    started = time.monotonic()
    proc = None
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with stdout_file.open("wb") as stdout, stderr_file.open("wb") as stderr:
            proc = subprocess.Popen(spec.command, cwd=spec.cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stdout, stderr=stderr, start_new_session=True)
            track_process(proc)
            try:
                code = proc.wait(timeout=spec.timeout_seconds)
                result["status"] = "passed" if code == 0 else "failed"
            except subprocess.TimeoutExpired:
                result.update(status="timeout", error=f"Validation timed out after {spec.timeout_seconds} seconds")
                _stop_process_group(proc)
    except KeyboardInterrupt:
        result.update(status="interrupted", error="Validation interrupted")
        if proc is not None:
            _stop_process_group(proc)
    except (OSError, ValueError) as exc:
        error = redact_configuration({"error": f"{type(exc).__name__}: {exc}"}, env)["error"]
        result.update(status="launch_error", error=error)
        if proc is not None:
            _stop_process_group(proc)
    result.update(exit_code=proc.returncode if proc is not None else None,
                  duration_seconds=round(time.monotonic() - started, 3))
    try:
        (directory / "metadata.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        result["metadata_error"] = redact_configuration({"error": f"{type(exc).__name__}: {exc}"}, env)["error"]
    return result
