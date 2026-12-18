"""Compact OpenMP diagnostics derived from saved independent validation reports."""
from __future__ import annotations

import math
from pathlib import Path


KEY = "openmp_numerical_summary"
KIND = "fastcalo_cell_energy"


def _number(value):
    try:
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0)
    except OverflowError:
        return False


def _count(value):
    return type(value) is int and value >= 0


def _ids(value):
    return (isinstance(value, list) and all(_count(v) for v in value)
            and len(set(value)) == len(value))


def _applicable(validation):
    report = validation.get("numerical_validation")
    argv = validation.get("argv_redacted") or []
    environment = validation.get("environment_overrides") or {}
    return (isinstance(report, dict) and report.get("kind") == KIND
            or KEY in validation or "numerical_validation_error" in validation
            or bool(validation.get("numerical_validation_file"))
            or isinstance(argv, list) and any(isinstance(arg, str) and Path(arg).name == "fastcalo.sh" for arg in argv)
            or isinstance(environment, dict) and bool(environment.get("AGENT_HARNESS_RESULT_REFERENCE_FILE")))


def openmp_summary(validation, *, expected=False):
    """Return a finite, coverage-qualified summary, or None for other validators.

    The detailed report remains authoritative. A saved compact summary is a
    fallback only when detailed numerical_validation was never stored.
    """
    validation = validation if isinstance(validation, dict) else {}
    if not expected and not _applicable(validation):
        return None
    summary = {"schema_version": 1, "status": "unavailable", "maximum_absolute_error": None,
               "absolute_tolerance": None, "coverage": "unavailable", "expected_cells": 46,
               "matched_cell_ids": None, "missing_cell_count": None, "unexpected_cell_count": None}
    report = validation.get("numerical_validation")
    if "numerical_validation" not in validation and isinstance(validation.get(KEY), dict):
        stored = validation[KEY]
        if (stored.get("schema_version") == 1 and isinstance(stored.get("status"), str)
                and stored["status"] in {"passed", "failed", "unavailable"}
                and isinstance(stored.get("coverage"), str) and stored["coverage"] in {"complete", "partial", "unavailable"}):
            summary.update({key: stored[key] for key in summary if key in stored})
            for key in ("expected_cells", "matched_cell_ids", "missing_cell_count", "unexpected_cell_count"):
                if not _count(summary[key]):
                    summary[key] = None
            if not _number(summary["absolute_tolerance"]):
                summary["absolute_tolerance"] = None
            error = summary["maximum_absolute_error"]
            if (summary["coverage"] == "unavailable" or not _number(error)
                    or not summary["matched_cell_ids"] or summary["expected_cells"] != 46
                    or summary["missing_cell_count"] is None or summary["unexpected_cell_count"] is None
                    or summary["matched_cell_ids"] + summary["missing_cell_count"] != 46
                    or summary["absolute_tolerance"] is None):
                summary.update(maximum_absolute_error=None, coverage="unavailable",
                               reason=str(stored.get("reason") or "No valid saved OpenMP error measurement"))
            else:
                summary["coverage"] = "complete" if summary["matched_cell_ids"] == 46 else "partial"
            return summary
    if not isinstance(report, dict) or report.get("kind") != KIND or report.get("schema_version") != 1:
        summary["reason"] = f"No OpenMP numerical report (validation: {validation.get('status', 'unavailable')})"
        return summary
    backends = report.get("backends")
    row = backends.get("omp") if isinstance(backends, dict) else None
    if isinstance(row, dict) and isinstance(row.get("calls"), list):
        # This legacy summary is explicitly scoped to the 46-cell measurement.
        row = next((r for r in row["calls"] if isinstance(r, dict) and r.get("call_index") == 0), None)
        if row is None and report.get("fidelity_calls") == [2]:
            return None
    if not isinstance(row, dict) or row.get("kind") != KIND or row.get("backend") != "omp" or row.get("schema_version") != 1:
        summary["reason"] = "No valid OpenMP comparison report"
        return summary
    summary["status"] = row.get("status") if isinstance(row.get("status"), str) and row["status"] in {"passed", "failed"} else "unavailable"
    if _number(row.get("absolute_tolerance")):
        summary["absolute_tolerance"] = row["absolute_tolerance"]
    if _count(row.get("expected_cells")):
        summary["expected_cells"] = row["expected_cells"]
    if _count(row.get("matched_cell_ids")):
        summary["matched_cell_ids"] = row["matched_cell_ids"]
    for key in ("missing", "unexpected"):
        ids = row.get(key + "_cell_ids")
        if _ids(ids):
            summary[key + "_cell_count"] = len(ids)
    expected_cells, matched = summary["expected_cells"], summary["matched_cell_ids"]
    missing, unexpected = summary["missing_cell_count"], summary["unexpected_cell_count"]
    if (expected_cells != 46 or matched is None or missing is None or unexpected is None
            or matched + missing != expected_cells or not _count(row.get("actual_cells"))
            or matched + unexpected != row["actual_cells"]):
        summary["reason"] = "OpenMP cell comparison is missing or has inconsistent cell counts"
    elif matched == 0:
        summary["reason"] = "No matched reference cells; maximum absolute error is undefined"
    elif not _number(row.get("maximum_absolute_error")) or summary["absolute_tolerance"] is None:
        summary["reason"] = "OpenMP maximum absolute error or tolerance is missing or invalid"
    else:
        summary.update(maximum_absolute_error=row["maximum_absolute_error"],
                       coverage="complete" if matched == expected_cells else "partial")
    return summary


def attach_validation_summary(validation):
    if isinstance(validation, dict):
        summary = openmp_summary(validation)
        if summary is not None:
            validation[KEY] = summary


def final_openmp_summary(result):
    """Use only the final attempt, including an explicitly unavailable endpoint."""
    attempts = result.get("attempts")
    if isinstance(attempts, list) and attempts:
        last = attempts[-1] if isinstance(attempts[-1], dict) else {}
        validation = last.get("validation")
        expected = isinstance(result.get("validation"), dict) and _applicable(result["validation"])
        if not isinstance(validation, dict):
            return openmp_summary({"status": "not_run"}, expected=expected)
        return openmp_summary(validation, expected=expected)
    return openmp_summary(result.get("validation"))


def attach_result_summaries(result):
    for attempt in result.get("attempts") or []:
        if isinstance(attempt, dict):
            attach_validation_summary(attempt.get("validation"))
    summary = final_openmp_summary(result)
    if summary is not None:
        validation = result.get("validation")
        if not isinstance(validation, dict):
            attempts = result.get("attempts") or []
            last = attempts[-1] if attempts and isinstance(attempts[-1], dict) else {}
            validation = last.get("validation")
        # Root and attempt dictionaries may share an object in runner results.
        # Replacing only the root view preserves each attempt's own summary.
        result["validation"] = {**(validation if isinstance(validation, dict) else {}), KEY: summary}
