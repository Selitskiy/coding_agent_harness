"""Conservative evidence of FastCalo comparisons in agent tool results.

These observations describe visible output only. They cannot establish correctness
and are never used to decide validation, retries or task success.
"""
from __future__ import annotations

import json
import re

from .fastcalo_validation import PUBLIC_COUNTS


def _outputs(event):
    if event.get("parent_tool_use_id"):
        return
    kind = event.get("type")
    if kind == "user":  # Claude Code
        message = event.get("message")
        blocks = message.get("content") if isinstance(message, dict) else None
        for block in blocks if isinstance(blocks, list) else ():
            if not isinstance(block, dict) or block.get("type") != "tool_result" or block.get("is_error"):
                continue
            value = block.get("content")
            if isinstance(value, list):
                value = "\n".join(b["text"] for b in value if isinstance(b, dict) and isinstance(b.get("text"), str))
            yield value
    elif kind == "item.completed":  # Codex
        item = event.get("item")
        if (isinstance(item, dict) and item.get("type") == "command_execution"
                and item.get("exit_code") == 0 and item.get("status", "completed") == "completed"):
            yield item.get("aggregated_output")
    elif kind == "tool_use":  # OpenCode
        part = event.get("part")
        state = part.get("state") if isinstance(part, dict) else None
        if isinstance(state, dict) and state.get("status") == "completed":
            yield state.get("output")


_CALL = re.compile(r"(?im)^[ \t=#*-]*(?:public\s+)?call\s*\[?([12])\b")
_MATCHED = re.compile(r"(?i)\b(?:matched(?: cell)? ids|matching ids|common)\s*[:=]?\s*(\d+)\b")
_ERROR = re.compile(r"(?i)\bmax(?:imum)?\s*(?:abs(?:olute)?[ _]+(?:energy[ _]+)?(?:error|diff(?:erence)?)"
                    r"|\|de\|)\s*[:=]?\s*(\d+(?:\.\d*)?(?:e[+-]?\d+)?)\b")


class LocalVerification:
    """Record call coverage without copying commands or agent output into scores."""

    def __init__(self, calls):
        self.required = {(backend, n) for backend in ("cuda", "omp") for n in calls}
        self.observed = set()
        self.has_output = False

    def observe(self, event):
        for text in _outputs(event):
            if not isinstance(text, str) or not text.strip():
                continue
            self.has_output = True
            if "fastcalo_cell_energy" in text:
                try:
                    report = json.loads(text)
                except (ValueError, RecursionError):
                    continue
                if isinstance(report, dict) and report.get("kind") == "fastcalo_cell_energy":
                    self._report(report)
            elif "call" in text.lower():
                self._comparison(text)

    def _report(self, report):
        backends = report.get("backends")
        if backends is None and report.get("backend") in ("cuda", "omp"):
            backends = {report["backend"]: report}
        if not isinstance(backends, dict):
            return
        for backend, n in self.required:
            record = backends.get(backend)
            rows = record.get("calls") if isinstance(record, dict) else None
            if not isinstance(rows, list):
                continue
            for row in rows:
                if (not isinstance(row, dict) or type(row.get("call_index")) is not int
                        or row["call_index"] != n - 1):
                    continue
                matched = row.get("matched_cell_ids", row.get("matched_cells"))
                error = row.get("maximum_absolute_error")
                if (row.get("numerical_status") == "passed"
                        and matched == row.get("actual_cells") == PUBLIC_COUNTS[n - 1]
                        and type(error) in (int, float) and 0 <= error <= 0.01):
                    self.observed.add((backend, n))

    def _comparison(self, text):
        # A count, a launch or a successful process exit alone says nothing about IDs or energies.
        for match in _CALL.finditer(text):
            n = int(match[1])
            end = min(len(text), match.end() + 512)
            following = _CALL.search(text, match.end(), end)
            block = text[match.end():following.start() if following else end]
            ids, error = _MATCHED.search(block), _ERROR.search(block)
            if not ids or ids[1] != str(PUBLIC_COUNTS[n - 1]) or not error or float(error[1]) > 0.01:
                continue
            header = block.split("\n", 1)[0]
            if re.search(r"\b(?:omp|openmp)\b", header, re.I):
                self.observed.add(("omp", n))
            # An unnamed reference may be a fixture rather than a local CUDA run.
            if re.search(r"\bcuda\b", header, re.I):
                self.observed.add(("cuda", n))

    def summary(self, parse_failures):
        status = "observed" if self.required <= self.observed else "not_observed"
        if status == "not_observed" and (not self.has_output or parse_failures):
            status = "unavailable"
        return {"status": status, "observed_calls": {
            key: sorted(n for backend, n in self.observed & self.required if backend == key)
            for key in ("cuda", "omp")}}
