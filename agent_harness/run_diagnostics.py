"""Invocation telemetry and run totals. Tool output and shell commands stay in the raw logs."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from hashlib import sha256
import re

from .claude_usage import usage_scope


# Match errors observed in tool results, never the agent's discussion of them.
ERRORS = {
    "illegal_gpu_memory_access": "illegal memory access",
    "offload_failure": "omptarget fatal error",
    "segmentation_fault": "segmentation fault",
    "link_failure": "undefined reference to",
    "out_of_memory": "out of memory",
}
COMPILER_ERROR = re.compile(r"(?:^|:\s+)(?:fatal )?error(?:\s+\w+)?\s*:", re.I)


def _error_lines(content):
    """Count a diagnostic once per tool result, including multi-block Claude output."""
    if isinstance(content, list):
        content = "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    for line in str(content).splitlines():
        lower = line.lower()
        kind = next((name for name, pattern in ERRORS.items() if pattern in lower), None)
        if kind or COMPILER_ERROR.search(line):
            yield kind or "compiler_error", sha256(line.strip().encode(errors="replace")).digest()


def _timestamp(value):
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (ValueError, OSError, OverflowError):
            pass
    return None


def _elapsed(intervals):
    """Union parallel tool waits rather than adding overlapping wall times."""
    if not intervals:
        return None
    seconds = 0
    end = float("-inf")
    for start, finish in sorted(intervals):
        seconds += max(0, finish - max(start, end))
        end = max(end, finish)
    return round(seconds, 3)


class ToolActivity:
    """Collect Claude stream timing and repeated failures in one pass with result extraction."""

    def __init__(self):
        self.pending = {}
        self.intervals = []
        self.commands = Counter()
        self.errors = Counter()
        self.failures = Counter()
        self.diagnostics = Counter()
        self.calls = 0

    def observe(self, event):
        message = event.get("message")
        if event.get("parent_tool_use_id") or not isinstance(message, dict):
            return
        blocks = message.get("content")
        if not isinstance(blocks, list):
            return
        for block in blocks:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "tool_use" and isinstance(block.get("id"), str):
                self.calls += 1
                args = block.get("input")
                command = args.get("command") if isinstance(args, dict) else None
                key = None
                if isinstance(command, str) and command.strip():
                    key = sha256(command.strip().encode("utf-8", errors="replace")).digest()
                    self.commands[key] += 1
                self.pending[block["id"]] = (_timestamp(event.get("timestamp")), key)
            elif kind == "tool_result" and isinstance(block.get("tool_use_id"), str):
                start, key = self.pending.pop(block["tool_use_id"], (None, None))
                finish = _timestamp(event.get("timestamp"))
                if start is not None and finish is not None and finish >= start:
                    self.intervals.append((start, finish))
                if key is None:
                    continue
                output = block.get("content", "")
                self.diagnostics.update(set(_error_lines(output)))
                content = str(output).lower()
                for name, pattern in ERRORS.items():
                    if pattern in content:
                        self.errors[name] += 1
                        self.failures[key, name] += 1

    def summary(self):
        return {"tool_seconds": _elapsed(self.intervals), "timed_calls": len(self.intervals),
                "observed_calls": self.calls, "repeated_commands": sum(n - 1 for n in self.commands.values()),
                "runtime_errors": dict(self.errors),
                "same_command_errors": {name: max(n for (_, error), n in self.failures.items() if error == name)
                                        for name in self.errors}}


def _source_change(attempt, previous):
    capture = attempt.get("state_capture") or {}
    start = (capture.get("start") or {}).get("tree_sha256")
    end = (capture.get("end") or {}).get("tree_sha256")
    if start and end:
        return start != end

    def candidate(row):
        return ((row.get("validation") or {}).get("candidate") or {}).get("source_tree_sha256")

    if previous and candidate(previous) and candidate(attempt):
        return candidate(previous) != candidate(attempt)
    return None


class ProgressTracker:
    """Public observations at validation boundaries. No raw commands or error text are persisted."""

    def __init__(self):
        self.commands = Counter()
        self.diagnostics = Counter()
        self.previous_commands = set()
        self.previous_errors = set()
        self.best = {}
        self.previous_errors_by_call = {}
        self.first_pass = self.last_improvement = None
        self.observed = False

    def record(self, activity):
        self.observed = True
        self.commands.update(activity.commands)
        self.diagnostics.update(activity.diagnostics)

    def finish(self, attempt, previous, elapsed):
        validation = attempt.get("validation") or {}
        changed = _source_change(attempt, previous)
        repeats = sum(n - int(key not in self.previous_commands) for key, n in self.commands.items())
        repeated_errors = Counter()
        for key, n in self.diagnostics.items():
            extra = n - int(key not in self.previous_errors)
            if extra:
                repeated_errors[key[0]] += extra
        self.previous_commands, self.previous_errors = set(self.commands), set(self.diagnostics)
        self.commands.clear()
        self.diagnostics.clear()
        observations, errors, improvements = {}, {}, []
        for name, test in (validation.get("fidelity_tests") or {}).items():
            if not test.get("enabled") or not name.startswith("public_call_"):
                continue
            for backend, row in test.get("backends", {}).items():
                key = name + "/" + backend
                matched, expected = row.get("matched_cells"), row.get("expected_cells")
                error = row.get("maximum_absolute_error")
                full = (expected and expected == matched == row.get("actual_cells")
                        and row.get("capture_status") == "complete" and error is not None)
                before = self.previous_errors_by_call.get(key)
                delta = error - before if full and before is not None else None
                observations[key] = {"matched_cells": matched, "expected_cells": expected,
                                     "maximum_absolute_error": error, "error_change": delta,
                                     "status": row.get("status")}
                if full:
                    errors[key] = error
                if matched is None or row.get("capture_status") != "complete":
                    continue
                score = (row.get("status") == "passed", matched, bool(full), -error if full else 0)
                if score > self.best.get(key, (False, 0, False, 0)):
                    improvements.append(key)
                    self.best[key] = score
        self.previous_errors_by_call = errors
        if validation.get("status") == "passed" and self.first_pass is None:
            self.first_pass = elapsed
            improvements.append("public_validation")
        if improvements:
            self.last_improvement = elapsed
        result = {"elapsed_seconds": round(elapsed, 3), "source_changed": changed,
                  "repeated_commands": repeats if self.observed else None,
                  "repeated_commands_unchanged_source": repeats if self.observed and changed is False else None,
                  "repeated_errors": dict(repeated_errors) if self.observed else None,
                  "measurements": observations, "improvements": improvements,
                  "first_public_pass_seconds": round(self.first_pass, 3) if self.first_pass is not None else None,
                  "seconds_since_improvement": (round(elapsed - self.last_improvement, 3)
                                                if self.last_improvement is not None else None)}
        self.observed = False
        return result


def diagnose_attempt(attempt, previous=None):
    """Flag patterns for review without treating a repeated test as proof of a stall."""
    activity = (attempt.get("parsed_output") or {}).get("tool_activity") or {}
    changed = _source_change(attempt, previous)
    recurring = {name: n for name, n in activity.get("runtime_errors", {}).items() if n >= 3}
    repeated = {name: n for name, n in activity.get("same_command_errors", {}).items() if n >= 3}
    validation = attempt.get("validation") or {}
    if validation.get("status") == "passed":
        return
    if repeated or (recurring and (changed is False or activity.get("repeated_commands", 0) >= 3)):
        attempt["debug_cycle"] = {"source_changed": changed, "recurring_errors": recurring,
                                  "same_command_errors": repeated,
                                  "repeated_commands": activity["repeated_commands"]}


def invocation_timings(row, previous=None):
    """Use reported API time only where its scope can be established."""
    parsed = row.get("parsed_output") or {}
    activity = parsed.get("tool_activity") or {}
    duration = row.get("duration_seconds", 0)
    api = parsed.get("duration_api_ms")
    if row.get("resumed_from_session_id"):
        scope = usage_scope(row.get("claude_version"), row.get("claude_usage_scope", "auto"))
        if scope == "session_cumulative":
            before = (previous or {}).get("parsed_output") or {}
            base = before.get("duration_api_ms")
            api = (api - base if api is not None and base is not None
                   and before.get("session_id") == row["resumed_from_session_id"] else None)
        elif scope != "invocation":
            api = None
    inference = api / 1000 if api is not None and 0 <= api <= (duration + 1) * 1000 else None
    return {"agent_seconds": duration, "inference_seconds": inference,
            "agent_tool_seconds": activity.get("tool_seconds"),
            "cleanup_seconds": (row.get("process_cleanup") or {}).get("duration_seconds", 0)}


def comparison_checks(result):
    """Report final FastCalo checks separately from agent completion and timeouts."""
    tests = result.get("fidelity_tests") or {}
    checks = {}
    for stage, field in (("public", "validation"), ("private", "holdout_validation")):
        selected = (result.get("fidelity_calls") or {}).get(stage, [])
        if not selected:
            continue
        report = result.get(field) or {}
        calls = [tests.get(f"{stage}_call_{number}", {}) for number in selected]
        status = report.get("status", "not_run")
        if status == "passed" and any(call.get("status") != "passed" for call in calls):
            status = "failed"
        measurements = ([call.get("backends", {}).get(backend, {}) for call in calls for backend in ("cuda", "omp")]
                        if stage == "public" else calls)
        errors = [row.get("maximum_absolute_error") for row in measurements]
        checks[stage] = {"status": status, "failure_category": report.get("failure_category"),
                         "calls": selected, "maximum_absolute_error": max(errors) if None not in errors else None}
    return checks


def comparison_rates(rows):
    """Count every run with that check enabled, including timeouts and missing measurements."""
    rates = {}
    for row in rows:
        variant = rates.setdefault(row["variant"], {})
        for name, check in row.get("checks", {}).items():
            counts = variant.setdefault(name, {"passed": 0, "enabled": 0})
            counts["enabled"] += 1
            counts["passed"] += int(check["status"] == "passed")
            counts["pass_rate"] = counts["passed"] / counts["enabled"]
    return rates


def run_timings(result):
    """Sum invocations once, including provider retries. Phase timings are nested in stage totals."""
    attempts = result["attempts"]
    invocations = [row for a in attempts for row in (a.get("provider_attempts") or [a])]
    timings = [row["timings"] for row in invocations if row.get("timings")]
    public = [a["validation"] for a in attempts if a.get("validation")]
    baseline = result.get("cuda_baseline") or {}
    private = result.get("holdout_validation") or {}
    stages = [baseline, *public, private]
    phases = [(key, phase) for stage in stages for key, phase in stage.get("phases", {}).items()]

    def total(values):
        values = [v for v in values if v is not None]
        return round(sum(values), 3) if values else None

    return {
        "agent_seconds": total(t["agent_seconds"] for t in timings),
        "inference_seconds": total(t["inference_seconds"] for t in timings),
        "agent_tool_seconds": total(t["agent_tool_seconds"] for t in timings),
        "invocations": len(invocations),
        "inference_invocations": sum(t["inference_seconds"] is not None for t in timings),
        "timed_tool_calls": sum(((row.get("parsed_output") or {}).get("tool_activity") or {}).get("timed_calls", 0)
                                for row in invocations),
        "baseline_seconds": baseline.get("duration_seconds"),
        "public_validation_seconds": total(stage.get("duration_seconds") for stage in public),
        "private_validation_seconds": private.get("duration_seconds"),
        "build_seconds": total(p["duration_seconds"] for k, p in phases if k.endswith("_build")),
        "simulation_seconds": total(p["duration_seconds"] for k, p in phases if k.endswith("_simulation")),
        "cleanup_seconds": total([*(t["cleanup_seconds"] for t in timings),
                                  *(p["cleanup_seconds"] for _, p in phases),
                                  *(stage.get("process_cleanup", {}).get("duration_seconds") for stage in public)]),
        "startup_cleanup_seconds": (result.get("startup_process_cleanup") or {}).get("duration_seconds"),
    }
