"""Build a process environment and describe its shell invocation for reporting."""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

from .config import deep_merge
from .processes import ownership_environment


_UNSET_EFFORT = "__UNSET_CLAUDE_CODE_EFFORT_LEVEL__"
_REDACTED = "<redacted>"
_NONSECRET_TOKEN_SETTINGS = frozenset({"model_auto_compact_token_limit"})


def build_environment(userenv: dict[str, str], adapter_env: dict[str, str]) -> tuple[dict, dict, list[str]]:
    """Return the child environment, explicit effective overrides, and unsets."""
    env = os.environ.copy()
    env.update(userenv)
    unset = []
    if _UNSET_EFFORT in adapter_env:
        env.pop("CLAUDE_CODE_EFFORT_LEVEL", None)
        unset.append("CLAUDE_CODE_EFFORT_LEVEL")
    for name, value in adapter_env.items():
        if name == _UNSET_EFFORT:
            continue
        if name == "OPENCODE_CONFIG_CONTENT" and env.get(name):
            env[name] = json.dumps(deep_merge(json.loads(env[name]), json.loads(value)))
        else:
            env[name] = value
    ownership = ownership_environment()
    env.update(ownership)
    overrides = {name: env[name] for name in sorted(userenv.keys() | adapter_env.keys())
                 if name != _UNSET_EFFORT and name in env}
    overrides.update(ownership)
    return env, overrides, [name for name in unset if name not in env]


def _sensitive(name: str) -> bool:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    if name in _NONSECRET_TOKEN_SETTINGS:
        return False
    parts = set(re.split(r"[^a-z0-9]+", name))
    return bool(parts & {"token", "password", "passwd", "secret", "credential", "credentials",
                         "authorization", "cookie", "cookies", "apikey"}
                or name in {"key", "auth"}
                or re.search(r"(?:api|access|private|signing)[_.-]*key", name))


def _secrets(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for name, item in value.items():
            if _sensitive(str(name)) and isinstance(item, str) and item:
                found.add(item)
            else:
                found.update(_secrets(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_secrets(item))
    elif isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            found.update(_secrets(json.loads(value)))
        except ValueError:
            pass
    return found


def _redact(value: Any, secrets: set[str]) -> Any:
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            if _sensitive(str(name)) and item not in (None, ""):
                result[name] = _REDACTED
            elif name == "args" and isinstance(item, list) and all(isinstance(arg, str) for arg in item):
                result[name] = _redact_argv(item, secrets)
            else:
                result[name] = _redact(item, secrets)
        return result
    if isinstance(value, list):
        return [_redact(item, secrets) for item in value]
    if not isinstance(value, str):
        return value
    if value in secrets:
        return _REDACTED
    if value.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(value)
        except ValueError:
            pass
        else:
            redacted = _redact(parsed, secrets)
            if redacted != parsed:
                return json.dumps(redacted, ensure_ascii=False)
    for secret in sorted(secrets, key=len, reverse=True):
        if len(secret) >= 8:
            value = value.replace(secret, _REDACTED)
    return value


def _credential_arguments(argv: list[str]) -> set[int]:
    return {index + 1 for index, arg in enumerate(argv[:-1])
            if arg.startswith("-") and "=" not in arg and _sensitive(arg.lstrip("-"))}


def _redact_argv(argv: list[str], secrets: set[str]) -> list[str]:
    positions = _credential_arguments(argv)
    result = []
    for index, arg in enumerate(argv):
        if index in positions:
            result.append(_REDACTED)
            continue
        name, separator, value = arg.partition("=")
        if separator and _sensitive(name.lstrip("-")):
            result.append(name + "=" + _REDACTED)
        elif re.match(r"(?i)^(?:proxy-)?authorization\s*:", arg):
            result.append(arg.split(":", 1)[0] + ": " + _REDACTED)
        else:
            result.append(_redact(arg, secrets))
    return result


def redact_configuration(value: Any, environment: dict | None = None) -> Any:
    """Mask credential fields and argument values in configuration summaries."""
    secrets = _secrets(environment if environment is not None else os.environ.copy()) | _secrets(value)
    return _redact(value, secrets)


def describe_launch(argv: list[str], cwd: Path, prompt: Path, *, stdin_prompt: bool,
                    prompt_arg_index: int | None, environment: dict, overrides: dict,
                    unset: list[str]) -> dict:
    """Describe the actual launch without storing prompt contents or credentials."""
    display_argv = list(argv)
    if prompt_arg_index is not None:
        display_argv[prompt_arg_index] = f"<prompt content from {prompt.name}>"
    secrets = _secrets(environment)
    secrets.update(display_argv[index] for index in _credential_arguments(display_argv)
                   if display_argv[index])
    for arg in display_argv:
        name, separator, value = arg.partition("=")
        if separator and _sensitive(name.lstrip("-")) and value:
            secrets.add(value)
        secrets.update(_secrets(arg))
    safe_argv = _redact_argv(display_argv, secrets)
    safe_overrides = _redact(overrides, secrets)
    redacted = safe_argv != display_argv or safe_overrides != overrides
    command_argv = list(safe_argv)
    if prompt_arg_index is not None:
        command_argv[prompt_arg_index] = ""
        script = ("import os,pathlib,sys; argv=sys.argv[2:]; "
                  f"argv[{prompt_arg_index}]=pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'); "
                  "os.execvp(argv[0],argv)")
        command_argv = [sys.executable, "-c", script, str(prompt), *command_argv]
    env_argv = ["env"]
    for name in unset:
        env_argv.extend(["-u", name])
    env_argv.append("--")
    env_argv.extend(f"{name}={value}" for name, value in safe_overrides.items())
    command = (f"(cd -- {shlex.quote(str(cwd))} && {shlex.join([*env_argv, *command_argv])}"
               f" < {shlex.quote(str(prompt) if stdin_prompt else os.devnull)})")
    return {"launch_command": command, "environment_overrides": safe_overrides,
            "environment_unset": unset, "launch_redacted": redacted,
            "argv_redacted": safe_argv}
