"""Versioned interpretation of OpenCode's recorded token usage."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .config import argv_parts


OUTPUT_REASONING_KEY = "opencode_output_includes_reasoning"
_VERSION = re.compile(r"(?:opencode\s+)?v?(\d+\.\d+\.\d+(?:-[\w.-]+)?(?:\+[\w.-]+)?)")
# Verify each release before adding it. Unknown/custom builds retain the
# per-event total check unless the user explicitly declares their convention.
# https://github.com/anomalyco/opencode/blob/v2.4.1/packages/core/src/session/usage.ts
_OUTPUT_INCLUDES_REASONING = {"2.4.1": False}


def parse_version(output: str) -> str | None:
    for line in output.splitlines():
        match = _VERSION.fullmatch(line.strip())
        if match:
            return match.group(1)
    return None


def usage_settings(config: dict, exp: dict, agent: dict) -> tuple[str | None, bool | str]:
    defaults = config.get("defaults") or {}
    version = exp.get("opencode_version", agent.get("opencode_version", defaults.get("opencode_version")))
    if version is not None and (not isinstance(version, str) or parse_version(version) != version):
        raise ValueError("opencode_version must be a semantic version such as '2.4.1'")
    mode = exp.get(OUTPUT_REASONING_KEY, agent.get(OUTPUT_REASONING_KEY, defaults.get(OUTPUT_REASONING_KEY, "auto")))
    if not isinstance(mode, bool) and mode != "auto":
        raise ValueError(f"{OUTPUT_REASONING_KEY} must be true, false, or 'auto'")
    return version, mode


def detect_version(command, cwd: Path, env: dict, *, timeout: float = 5,
                   command_prefix: list[str] | None = None) -> tuple[str | None, str | None]:
    argv = argv_parts(command)
    # Arbitrary wrappers may ignore --version and start a real task. They can
    # declare opencode_version explicitly instead.
    if len(argv) != 1 or Path(argv[0]).name not in {"opencode", "opencode.exe"}:
        return None, "OpenCode version probe skipped for a custom command; set opencode_version to declare its format."
    try:
        result = subprocess.run([*(command_prefix or []), *argv, "--version"], cwd=cwd, env=env,
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None, "OpenCode version probe failed; token normalization will use totals or explicit settings."
    version = parse_version(result.stdout) if result.returncode == 0 else None
    if version is None:
        return None, "OpenCode version probe returned no recognized version; token normalization will use totals or explicit settings."
    return version, None


def output_rule(version: str | None, mode: bool | str) -> tuple[bool | None, str]:
    if isinstance(mode, bool):
        return mode, "configuration"
    if version in _OUTPUT_INCLUDES_REASONING:
        return _OUTPUT_INCLUDES_REASONING[version], f"OpenCode {version}"
    return None, "per-step totals"


def normalize_output(output: int | None, reasoning: int | None, total_input: int | None,
                     total: int | None, includes_reasoning: bool | None) -> tuple[int | None, bool]:
    """Return inclusive output and whether its accounting is ambiguous/invalid."""
    if output is None:
        return None, True
    if reasoning is None:
        if includes_reasoning is True:
            return output, total is not None and total_input is not None and total != total_input + output
        if includes_reasoning is None and total is not None and total_input is not None and total == total_input + output:
            return output, False
        return output, True
    mode = includes_reasoning
    if mode is None and reasoning:
        if total_input is not None and total is not None:
            if total == total_input + output:
                mode = True
            elif total == total_input + output + reasoning:
                mode = False
        if mode is None:
            return output, True
    normalized = output + reasoning if mode is False else output
    inconsistent = (mode is True and reasoning > output) or (
        total is not None and total_input is not None and total != total_input + normalized)
    return normalized, inconsistent
