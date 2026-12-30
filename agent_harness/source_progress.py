"""Shared live polling for source progress warnings and the optional watchdog."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

from .metrics import CODEX_TOOLS
from .source_capture import SUFFIXES, write_json


def warning_policy(exp):
    value = exp.get("source_progress_warning")
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"directory", "after_seconds", "tool_calls"}:
        raise ValueError("source_progress_warning requires directory, after_seconds and tool_calls")
    path = value["directory"]
    if (not isinstance(path, str) or not path.strip() or "\0" in path
            or Path(path).is_absolute() or ".." in Path(path).parts):
        raise ValueError("source_progress_warning.directory must stay inside the workspace")
    for key in ("after_seconds", "tool_calls"):
        if type(value[key]) is not int or value[key] < 1:
            raise ValueError(f"source_progress_warning.{key} must be a positive integer")
    return value


def _source_files(root):
    """Sample metadata only. Never open agent-created files or follow links."""
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Source directory unavailable")

    def fail(exc):
        raise exc

    files = {}
    for directory, dirs, names, fd in os.fwalk(root, onerror=fail, follow_symlinks=False):
        dirs[:] = [d for d in dirs if d not in {".git", ".agent-harness", "CMakeFiles", "build", "_build"}
                   and not d.startswith(("build_", "build-"))]
        for name in names:
            if name != "CMakeLists.txt" and not name.lower().endswith((*SUFFIXES, ".cmake", ".inl", ".inc")):
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISREG(info.st_mode):
                files[(directory, name)] = (info.st_ino, info.st_size, info.st_mtime_ns)
    return files


def _tool_ids(event):
    # A single tool can produce multiple stream records, including start and finish.
    kind = event.get("type")
    message, item, part = event.get("message"), event.get("item"), event.get("part")
    if kind == "assistant" and isinstance(message, dict) and isinstance(message.get("content"), list):
        for block in message["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                yield block.get("id")
    elif isinstance(item, dict) and isinstance(item.get("type"), str) and item["type"] in CODEX_TOOLS:
        yield item.get("id")
    elif kind == "tool_use" and isinstance(part, dict):
        yield part.get("callID") or part.get("id")


def warning_text(warning):
    return (f"Source progress warning: no source changes observed in {warning['directory']} "
            f"for {warning['unchanged_seconds']:,.0f}s across {warning['tool_calls']:,} tool calls.")


class SourceProgress:
    """Read appended JSONL and sample source metadata once per polling interval."""

    def __init__(self, metadata, stdout, *, watchdog=None):
        self.metadata = metadata
        self.stdout = stdout
        self.watchdog = watchdog
        self.policy = metadata.get("source_progress_warning_policy")
        self.root = (Path(metadata["workspace_root"]) / self.policy["directory"]
                     if self.policy else watchdog.project)
        self.interval = watchdog.policy["poll_interval_seconds"] if watchdog else 30
        if self.policy:
            self.interval = min(self.interval, 30, self.policy["after_seconds"])
        self.seen = set()
        self.offset = self.previous_calls = 0
        self.skipping = False
        self.files = None
        self.next_check = 0
        self.poll()

    def _read_calls(self):
        # Read only appended bytes. Leave a partial final record for the next poll.
        with self.stdout.open("rb") as stream:
            stream.seek(self.offset)
            stop = self.offset + 8 * 1024 * 1024
            while self.offset < stop:
                raw = stream.readline(1024 * 1024)
                if not raw.endswith(b"\n"):
                    if len(raw) < 1024 * 1024:
                        break
                    self.skipping = True
                    self.offset = stream.tell()
                    continue
                self.offset = stream.tell()
                if self.skipping:
                    self.skipping = False
                    continue
                try:
                    event = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if isinstance(event, dict):
                    if self.policy:
                        self.seen.update(k for k in _tool_ids(event) if isinstance(k, str) and k)
                    if self.watchdog:
                        self.watchdog.observe(event)

    def poll(self, *, final=False):
        now = time.monotonic()
        warning_pending = self.policy and "source_progress_warning" not in self.metadata
        if (not self.watchdog and not warning_pending) or (not final and now < self.next_check):
            return
        self.next_check = now + self.interval
        try:
            self._read_calls()
            files = _source_files(self.root)
        except (OSError, ValueError, RuntimeError):
            # A missing directory or a concurrent rename is not evidence of inactivity.
            files = None
        changed = files is None or self.files != files
        if self.watchdog and not final:
            self.watchdog.poll(now, changed=changed)
        if changed:
            self.files, self.since, self.previous_calls = files, now, len(self.seen)
            return
        if not warning_pending:
            return
        calls = len(self.seen) - self.previous_calls
        if now - self.since < self.policy["after_seconds"] or calls < self.policy["tool_calls"]:
            return
        warning = {"directory": self.policy["directory"], "unchanged_seconds": round(now-self.since, 3),
                   "tool_calls": calls}
        self.metadata["source_progress_warning"] = warning
        try:
            print(warning_text(warning), file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass
        try:
            write_json(self.stdout.with_name("source-progress-warning.json"), warning)
        except OSError:
            pass  # The invocation metadata also carries the warning.

    def wait(self, proc, timeout):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= self.interval or (not self.watchdog and "source_progress_warning" in self.metadata):
                return proc.wait(timeout=max(0, remaining))
            try:
                return proc.wait(timeout=self.interval)
            except subprocess.TimeoutExpired:
                self.poll()
