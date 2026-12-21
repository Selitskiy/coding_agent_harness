"""Version-aware scopes for Claude Code's per-model token snapshots."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .config import argv_parts


def usage_settings(config: dict, exp: dict, agent: dict) -> tuple[str | None, str]:
    defaults = config.get("defaults") or {}
    version = exp.get("claude_version", agent.get("claude_version", defaults.get("claude_version")))
    if version is not None and (not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version)):
        raise ValueError("claude_version must be a release version such as '2.1.277'")
    scope = exp.get("claude_usage_scope", agent.get("claude_usage_scope", defaults.get("claude_usage_scope", "auto")))
    if scope not in ("auto", "invocation", "session_cumulative"):
        raise ValueError("claude_usage_scope must be auto, invocation, or session_cumulative")
    return version, scope


def usage_scope(version: str | None, requested: str = "auto") -> str | None:
    if requested != "auto":
        return requested
    if version is None or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        return None
    # https://code.claude.com/docs/en/agent-sdk/cost-tracking
    return "session_cumulative" if tuple(map(int, version.split("."))) >= (2, 1, 277) else "invocation"


def detect_version(command, cwd: Path, env: dict, *, command_prefix: list[str] | None = None,
                   timeout: float = 5) -> tuple[str | None, str | None]:
    argv = argv_parts(command)
    if len(argv) != 1 or Path(argv[0]).name not in {"claude", "claude.exe"}:
        return None, "Claude version probe skipped for a custom command; set claude_version or claude_usage_scope."
    try:
        result = subprocess.run([*(command_prefix or []), *argv, "--version"], cwd=cwd, env=env,
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None, "Claude version probe failed; resumed cumulative usage requires an explicit scope."
    match = re.fullmatch(r"(?:Claude Code\s+)?(\d+\.\d+\.\d+)(?:\s+\(Claude Code\))?\s*", result.stdout)
    if result.returncode == 0 and match:
        return match[1], None
    return None, "Claude version probe returned no recognized release; resumed usage scope is unknown."
