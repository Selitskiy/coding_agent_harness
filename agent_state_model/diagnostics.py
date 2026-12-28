"""Configuration and time alignment for retrospective trajectory diagnostics."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass, fields
import math


@dataclass(frozen=True)
class DiagnosticOptions:
    velocity_window: int = 10
    stagnation_min_seconds: float = 300
    stagnation_min_steps: int = 10
    recurrence_threshold: float = .1
    recurrence_window: int = 256
    recurrence_max_points: int = 1000
    validation_markers: bool = True

    def __post_init__(self):
        for name in ("velocity_window", "stagnation_min_steps", "recurrence_window", "recurrence_max_points"):
            value = getattr(self, name)
            minimum = 2 if name.startswith("recurrence") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"--{name.replace('_', '-')} must be an integer >= {minimum}")
        for name in ("stagnation_min_seconds", "recurrence_threshold"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"--{name.replace('_', '-')} must be finite and nonnegative")

    @classmethod
    def from_args(cls, args):
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})


def add_diagnostic_flags(command):
    group = command.add_argument_group("trajectory diagnostics")
    group.add_argument("--diagnostics", choices=("auto", "all", "none"), default="auto",
                       help="Auto enables the dashboard for one final-state path or each report trajectory")
    group.add_argument("--velocity-window", type=int, default=DiagnosticOptions.velocity_window,
                       help="Trailing observations for median speed (default 10)")
    group.add_argument("--stagnation-min-seconds", type=float, default=DiagnosticOptions.stagnation_min_seconds,
                       help="Minimum stretch to shade (seconds, default 300)")
    group.add_argument("--stagnation-min-steps", type=int, default=DiagnosticOptions.stagnation_min_steps,
                       help="Minimum steps to shade when timing is incomplete (default 10)")
    group.add_argument("--recurrence-threshold", type=float, default=DiagnosticOptions.recurrence_threshold,
                       help="Return radius as a fraction of the median nonzero step (default 0.1)")
    group.add_argument("--recurrence-window", type=int, default=DiagnosticOptions.recurrence_window,
                       help="Maximum lookback in observations (default 256)")
    group.add_argument("--recurrence-max-points", type=int, default=DiagnosticOptions.recurrence_max_points,
                       help="Self-distance display limit per axis (default 1000)")
    group.add_argument("--validation-markers", action=argparse.BooleanOptionalAction, default=True,
                       help="Include validation, timeout and continuation markers")


def seconds(value):
    if type(value) in (float, int) and math.isfinite(value) and value >= 0:
        return value
    return None


def align_events(row, times):
    """Associate events with the latest available observation, never a future edit."""
    meta = row.get("metadata", {})
    timed = None not in times and all(a <= b for a, b in zip(times, times[1:]))
    result = []
    for event in meta.get("timeline", []):
        stamp = event.get("timestamp")
        if meta.get("truncated") and (not timed or stamp is None or stamp > times[-1] or event["kind"] == "finished"):
            continue
        # The prompt clock can still time a check even if gaps prevent placing
        # that check on an observation. Never fill in missing message times.
        elapsed = stamp - times[0] if stamp is not None and times[0] is not None and stamp >= times[0] else None
        if elapsed is not None and timed:
            index = bisect_right(times, stamp) - 1
            result.append({**event, "observation": index, "elapsed_seconds": elapsed,
                           "after_last": stamp > times[-1]})
        else:
            result.append({**event, "observation": None, "elapsed_seconds": elapsed})
    return result


def stall_intervals(records, provenance, timed, options):
    """Maximal stretches without a strict new minimum, measured from the best state."""
    key = "stagnation_seconds" if timed else "stagnation_steps"
    minimum = options.stagnation_min_seconds if timed else options.stagnation_min_steps
    intervals = []
    for i, r in enumerate(records):
        if not r["stagnation_steps"] or (i+1 < len(records) and records[i+1]["stagnation_steps"]):
            continue
        start = i-r["stagnation_steps"]
        amount = r[key]
        if amount < minimum:
            continue
        # With a zero threshold show all stretches, retaining the default severity bands.
        base = minimum or DiagnosticOptions.stagnation_min_seconds
        severity = 3 if amount >= 6*base else 2 if amount >= 3*base else 1
        paths = {str(path) for ref in provenance[start+1:i+1] for change in ref.get("code_changes", [])
                 for path in change.get("paths", [])}
        intervals.append(dict(start=start, end=i, steps=i-start, seconds=r["stagnation_seconds"],
                              severity=severity, paths=sorted(paths)))
    return sorted(intervals, key=lambda r: r["seconds" if timed else "steps"], reverse=True)
