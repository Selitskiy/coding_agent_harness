"""Bound OpenCode's otherwise unlimited waits for background jobs."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


BACKGROUND_WAIT_TIMEOUT_KEY = "opencode_background_wait_timeout_seconds"
DEFAULT_BACKGROUND_WAIT_TIMEOUT = 300


def background_wait_timeout(config: dict, exp: dict, agent: dict) -> int:
    defaults = config.get("defaults") or {}
    value = exp.get(BACKGROUND_WAIT_TIMEOUT_KEY, agent.get(
        BACKGROUND_WAIT_TIMEOUT_KEY, defaults.get(BACKGROUND_WAIT_TIMEOUT_KEY, DEFAULT_BACKGROUND_WAIT_TIMEOUT)))
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{BACKGROUND_WAIT_TIMEOUT_KEY} must be a nonnegative integer (0 disables it)")
    return value


class OpenCodeBackgroundWaitTimeout(subprocess.TimeoutExpired):
    def __init__(self, cmd, timeout: int, session_id: str | None, jobs: list):
        super().__init__(cmd, timeout)
        self.session_id = session_id
        self.jobs = jobs


def wait_for_opencode(proc: subprocess.Popen, stdout_path: Path, *, timeout: float,
                      background_timeout: int, session_id: str | None = None, on_poll=None) -> int:
    """Watch appended JSONL while preserving the original stdout file.

    Repeated wait announcements and unrelated child-session events do not
    extend the deadline. A new root-session step or tool result clears it.
    The caller owns cancellation and records the real process exit code.
    """
    deadline = time.monotonic() + timeout
    waiting_since = None
    jobs: list = []
    pending = b""
    activity = {"step_start", "step_finish", "text", "reasoning", "tool_use", "retry"}
    with stdout_path.open("rb") as stream:
        while True:
            pending += stream.read(1024 * 1024)
            lines = pending.split(b"\n")
            pending = lines.pop()
            now = time.monotonic()
            for line in lines:
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(event, dict) or event.get("parent_tool_use_id"):
                    continue
                event_session = event.get("sessionID")
                if isinstance(event_session, str):
                    if session_id is None:
                        session_id = event_session
                    elif event_session != session_id:
                        continue
                typ = event.get("type")
                if not isinstance(typ, str):
                    continue
                if typ == "background_wait" and isinstance(event.get("jobs"), list):
                    jobs = event["jobs"]
                    if not jobs:
                        waiting_since = None
                    elif waiting_since is None:
                        waiting_since = now
                elif typ in activity:
                    waiting_since = None
                    jobs = []

            code = proc.poll()
            if code is not None:
                return code
            if on_poll:
                on_poll()
                now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            if waiting_since is not None:
                background_remaining = waiting_since + background_timeout - now
                if background_remaining <= 0:
                    raise OpenCodeBackgroundWaitTimeout(proc.args, background_timeout, session_id, jobs)
                remaining = min(remaining, background_remaining)
            try:
                return proc.wait(timeout=min(0.25, remaining))
            except subprocess.TimeoutExpired:
                pass
