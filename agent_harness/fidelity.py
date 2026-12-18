"""Selection, compact reporting and the success gate for FastCalo GPU calls."""
from __future__ import annotations

from .fastcalo_validation import PUBLIC_COUNTS


def call_numbers(value, field):
    if (not isinstance(value, list) or any(type(n) is not int or n not in (1, 2) for n in value)
            or len(value) != len(set(value))):
        raise ValueError(f"{field}.fidelity_calls must be a list of unique call numbers 1 and/or 2")
    return sorted(value)


def _measurement(rows, number, expected=None):
    matches = [row for row in rows if isinstance(row, dict) and type(row.get("call_index")) is int
               and row["call_index"] == number - 1] if isinstance(rows, list) else []
    row = matches[0] if len(matches) == 1 else {}
    count = row.get("expected_cells")
    matched = row.get("matched_cells", row.get("matched_cell_ids"))
    error = row.get("maximum_absolute_error")
    if type(error) not in (float, int) or not 0 <= error < float("inf"):
        error = None
    passed = (row.get("status") == "passed" and type(count) is int and count > 0
              and type(matched) is int and type(row.get("actual_cells")) is int
              and count == matched == row["actual_cells"] and error is not None and error <= 0.01)
    if expected is not None:
        passed = passed and count == expected and row.get("absolute_tolerance") == 0.01
    else:
        submits = row.get("target_submits")
        passed = passed and row.get("inputs_match") is True and type(submits) is int and submits > 0
    return {"status": "passed" if passed else "failed", "expected_cells": count if count is not None else expected,
            "matched_cells": matched,
            "maximum_absolute_error": error}


def fidelity_results(stage, numbers, report):
    """Always describe both slots. Never infer a call pass from a parent exit code."""
    tests = {}
    for number in (1, 2):
        name = f"{stage}_call_{number}"
        enabled = number in numbers
        row = {"enabled": enabled, "call_index": number - 1, "absolute_tolerance": 0.01,
               "matched_cells": None, "expected_cells": None, "maximum_absolute_error": None}
        tests[name] = row
        if not enabled:
            row["status"] = "disabled"
        elif report.get("status") in ("not_run", "planned"):
            row["status"] = report["status"]
        elif stage == "public" and report.get("status") == "launch_error":
            row.update(status="not_run", reason="validator launch failed")
        elif stage == "private" and report.get("execution_started") is False:
            row.update(status="not_run", reason=report.get("failure_stage", "preparation"))
        elif stage == "private":
            row.update(_measurement(report.get("calls"), number))
        else:
            backends = (report.get("numerical_validation") or {}).get("backends")
            backends = backends if isinstance(backends, dict) else {}
            values = {}
            for backend in ("cuda", "omp"):
                data = backends.get(backend)
                if not isinstance(data, dict) or data.get("backend") != backend:
                    data = {}
                expected = PUBLIC_COUNTS[number - 1]
                if data.get("execution_started") is False and data.get("status") == "not_run":
                    values[backend] = dict(status="not_run", expected_cells=expected, matched_cells=None,
                                           maximum_absolute_error=None, failure_stage=data.get("failure_stage"),
                                           reason=data.get("reason"))
                else:
                    values[backend] = _measurement(data.get("calls"), number, expected)
            row["backends"] = values
            for field in ("expected_cells", "matched_cells", "maximum_absolute_error"):
                row[field] = values["omp"][field]
            statuses = {value["status"] for value in values.values()}
            # Preserve a real numerical failure even if the other backend never ran.
            row["status"] = next(status for status in ("failed", "not_run", "passed") if status in statuses)
    return tests


def attach_fidelity(result, public, private):
    if not public and not private:
        return
    result["fidelity_calls"] = {"public": public, "private": private}
    result["fidelity_tests"] = {
        **fidelity_results("public", public, result.get("validation") or {"status": "not_run"}),
        **fidelity_results("private", private, result.get("holdout_validation") or {"status": "not_run"}),
    }


def fidelity_passed(result):
    policy = result.get("fidelity_calls")
    if policy is None:  # Historical runs and unrelated validators
        return True
    tests = result.get("fidelity_tests") or {}
    if not isinstance(policy, dict) or not isinstance(tests, dict):
        return False
    checked = False
    for stage, key in (("public", "validation"), ("private", "holdout_validation")):
        try:
            numbers = call_numbers(policy.get(stage), stage)
        except ValueError:
            return False
        if not numbers:
            continue
        report = result.get(key)
        if not isinstance(report, dict) or report.get("status") != "passed" or report.get("exit_code") != 0:
            return False
        for number in numbers:
            row = tests.get(f"{stage}_call_{number}")
            if not isinstance(row, dict) or row.get("enabled") is not True or row.get("status") != "passed":
                return False
            checked = True
    return checked
