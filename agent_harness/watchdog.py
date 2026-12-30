"""Live FastCalo checks. Only a persistent source violation can request a stop."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

from .config import deep_merge
from .fastcalo_sources import project_root, source_violations
from .processes import has_live_child
from .run_diagnostics import _error_lines
from .source_capture import write_json


DEFAULTS = {
    "enabled": True,
    "poll_interval_seconds": 30,
    "source_integrity": {"persistence_seconds": 600},
    "debug_loop": {"unchanged_source_seconds": 1800, "repeated_command_threshold": 5,
                   "repeated_error_threshold": 5},
    "inactivity": {"timeout_seconds": 1800},
    "intervention_cooldown_seconds": 900,
}


def watchdog_policy(exp):
    if "watchdog" not in exp:
        return None

    def validate(settings, defaults, path):
        if not isinstance(settings, dict) or settings.keys() - defaults.keys():
            raise ValueError(f"{path} must be an object with fields from {', '.join(defaults)}")
        for key, value in settings.items():
            field = f"{path}.{key}"
            if isinstance(defaults[key], dict):
                validate(value, defaults[key], field)
            elif key == "enabled":
                if type(value) is not bool:
                    raise ValueError(f"{field} must be a boolean")
            else:
                minimum = 0 if key == "intervention_cooldown_seconds" else 2 if key.endswith("_threshold") else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{field} must be an integer >= {minimum}")

    validate(exp["watchdog"], DEFAULTS, "watchdog")
    policy = deep_merge(DEFAULTS, exp["watchdog"])
    return policy if policy["enabled"] else None


class WatchdogIntervention(Exception):
    """The runner owns shutdown, the post-cleanup check and session continuation."""


def event_text(event):
    if event["kind"] == "source_integrity":
        prefix = "Watchdog intervention" if event["action"] == "intervene" else "Watchdog warning"
        return (f"{prefix}: source integrity violation for {event['persistent_seconds']:,.0f}s"
                f" — {', '.join(event['errors'])}")
    if event["kind"] == "debug_loop":
        return (f"Watchdog warning: unchanged source for {event['unchanged_seconds']:,.0f}s, "
                f"same command {event['command_count']} times, same diagnostic {event['error_count']} times")
    return f"Watchdog warning: no observed activity for {event['inactive_seconds']:,.0f}s"


class Watchdog:
    def __init__(self, metadata, stdout, *, can_resume, cooldown_until=0):
        self.metadata = metadata
        self.policy = metadata["watchdog_policy"]
        self.stdout = stdout
        self.project = project_root(Path(metadata["workspace_root"]))
        self.can_resume = can_resume
        self.cooldown_until = cooldown_until
        self.proc = None
        self.session = metadata.get("resumed_from_session_id") or metadata.get("session_id_hint")
        self.first_seen = {}
        self.warned = set()
        self.sizes = self.idle_since = self.unchanged_since = None
        self.pending = {}
        self.completed = set()
        self.commands = Counter()
        self.errors = Counter()
        self.diagnostics = set()

    def _record(self, kind, *, action="warn", **evidence):
        if action == "warn":
            if kind in self.warned:
                return
            self.warned.add(kind)
        event = dict(kind=kind, action=action, **evidence)
        events = self.metadata.setdefault("watchdog_events", [])
        events.append(event)
        try:
            write_json(self.stdout.with_name("watchdog.json"), events)
        except OSError:
            pass  # Also retained in the invocation metadata.
        try:
            print(event_text(event), file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass

    def _integrity(self, now):
        try:
            violations = source_violations(self.project)
        except (OSError, RecursionError):
            self.first_seen.clear()
            return
        self.first_seen = {key: self.first_seen.get(key, now) for key in violations}
        limit = self.policy["source_integrity"]["persistence_seconds"]
        persistent = [key for key, since in self.first_seen.items() if now - since >= limit]
        if not persistent or now < self.cooldown_until:
            return
        duration = now - min(self.first_seen[key] for key in persistent)
        evidence = dict(persistent_seconds=round(duration, 3), errors=[violations[key] for key in persistent])
        if not self.can_resume(self.session):
            self._record("source_integrity", **evidence)
        elif self.proc is not None and self.proc.poll() is None:
            self._record("source_integrity", action="intervene", **evidence)
            raise WatchdogIntervention()

    def _command(self, identity, command, output=None, *, finished=False):
        if not isinstance(identity, str) or not identity or identity in self.completed:
            return
        if isinstance(command, str) and command.strip():
            self.pending[identity] = sha256(command.strip().encode(errors="replace")).digest()
        if not finished:
            return
        key = self.pending.pop(identity, None)
        if key is None:
            return
        self.completed.add(identity)
        signatures = set(_error_lines(output))
        # A new diagnostic is evidence of progress. Never combine unrelated
        # errors or count one diagnostic several times in a long tool result.
        if signatures - self.diagnostics:
            self.commands.clear()
            self.errors.clear()
            self.diagnostics.update(signatures)
        if not signatures:
            self.commands.pop(key, None)
            for pair in [pair for pair in self.errors if pair[0] == key]:
                del self.errors[pair]
            return
        self.commands[key] += 1
        self.errors.update((key, signature) for signature in signatures)

    def observe(self, event):
        """Read only structured tool events. Never persist command text or output."""
        if event.get("parent_tool_use_id"):
            return
        kind = event.get("type")
        item, part, message = event.get("item"), event.get("part"), event.get("message")
        if kind == "thread.started":
            self.session = self.session or event.get("thread_id")
        if self.metadata["adapter_kind"] == "opencode" and not self.session:
            for source in (event, part, event.get("info")):
                if isinstance(source, dict):
                    self.session = self.session or source.get("sessionID") or source.get("session_id")
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            for block in message["content"]:
                if not isinstance(block, dict):
                    continue
                args = block.get("input")
                if block.get("type") == "tool_use" and isinstance(args, dict):
                    self._command(block.get("id"), args.get("command"))
                elif block.get("type") == "tool_result":
                    self._command(block.get("tool_use_id"), None, block.get("content"), finished=True)
        elif isinstance(item, dict) and item.get("type") == "command_execution":
            self._command(item.get("id"), item.get("command"), item.get("aggregated_output"),
                          finished=kind == "item.completed")
        elif kind == "tool_use" and isinstance(part, dict) and isinstance(part.get("state"), dict):
            state = part["state"]
            args = state.get("input")
            self._command(part.get("callID") or part.get("id"), args.get("command") if isinstance(args, dict) else None,
                          state.get("output") or state.get("error"), finished=state.get("status") in ("completed", "error"))

    def poll(self, now, *, changed):
        self._integrity(now)
        try:
            sizes = tuple(path.stat().st_size for path in (self.stdout, self.stdout.with_name("stderr.txt")))
        except OSError:
            sizes = None
        if changed:
            self.unchanged_since = now
            self.commands.clear()
            self.errors.clear()
            self.diagnostics.clear()
        if changed or not sizes or sizes != self.sizes or self.pending:
            self.sizes, self.idle_since = sizes, now
        if self.pending or self.proc is None:
            return
        debug = self.policy["debug_loop"]
        idle = now - self.idle_since
        unchanged = now - self.unchanged_since
        inactive = "inactivity" not in self.warned and idle >= self.policy["inactivity"]["timeout_seconds"]
        loop = None
        if "debug_loop" not in self.warned and unchanged >= debug["unchanged_source_seconds"]:
            loop = next(((self.commands[key], count) for (key, _), count in self.errors.items()
                         if self.commands[key] >= debug["repeated_command_threshold"]
                         and count >= debug["repeated_error_threshold"]), None)
        if not inactive and not loop:
            return
        if has_live_child(self.proc.pid):
            self.idle_since = now
            return
        if inactive:
            self._record("inactivity", inactive_seconds=round(idle, 3))
        if loop:
            self._record("debug_loop", unchanged_seconds=round(unchanged, 3),
                         command_count=loop[0], error_count=loop[1])
