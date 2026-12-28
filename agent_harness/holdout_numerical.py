"""Strict all-call FastCalo comparison, independent of submitted programs."""
from __future__ import annotations

from decimal import Decimal
import re

from .fastcalo_validation import _cells, _json, _number, classify_failure

TOLERANCE = Decimal("0.01")
MAX_CAPTURE = 64 * 1024 * 1024
INPUT_KEYS = {"energy_per_hit", "nhits", "calo_sample", "pdg_id", "charge", "phi_symmetric",
              "ncells", "extrap_weight", "extrapolation", "rng_sha256"}


def _integer(value, minimum=0, maximum=10000000):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Invalid capture integer")
    return value


def _input(value):
    if not isinstance(value, dict) or set(value) != INPUT_KEYS:
        raise ValueError("Incomplete scalar/RNG input observation")
    result = dict(value)
    for key in ("energy_per_hit", "charge", "extrap_weight"):
        result[key] = float(_number(value[key]))
    for key in ("nhits", "calo_sample", "pdg_id", "ncells"):
        result[key] = _integer(value[key])
    if value["nhits"] > 200000 or type(value["phi_symmetric"]) is not bool:
        raise ValueError("Invalid hit count or symmetry flag")
    positions = value["extrapolation"]
    if not isinstance(positions, list) or len(positions) != 8:
        raise ValueError("Incomplete extrapolation input")
    result["extrapolation"] = [float(_number(v)) for v in positions]
    if not isinstance(value["rng_sha256"], str) or not re.fullmatch("[0-9a-f]{64}", value["rng_sha256"]):
        raise ValueError("Missing random-stream SHA256")
    return result


def _records(raw, backend, token, *, diagnostics=False):
    if len(raw) > MAX_CAPTURE:
        raise ValueError("Oversized all-call capture")
    rows = [_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if len(rows) < 2 or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Missing or incomplete all-call output")
    start, end = rows[0], rows[-1]
    nonce = start.get("token")
    if (start.get("type") != "capture_start" or type(start.get("schema_version")) is not int
            or start["schema_version"] != 2 or start.get("selection") != "all_calls"
            or start.get("backend") != backend or not isinstance(nonce, str)
            or not re.fullmatch("[0-9a-f]{32}", nonce) or (token is not None and nonce != token)):
        raise ValueError("Wrong capture schema, backend, selection, or invocation nonce")
    if diagnostics and end.get("type") == "cells":
        end = None
        count = _integer(len(rows) - 1, minimum=1, maximum=10000)
    else:
        count = _integer(end.get("calls"), minimum=1, maximum=10000)
    if end is not None and (end.get("type") != "capture_end" or end.get("token") != nonce
            or type(end.get("returned_calls")) is not int or end["returned_calls"] != count
            or len(rows) != count + 2):
        raise ValueError("Missing calls, normal returns, or capture finalization")
    calls = {}
    for row in rows[1:count + 1]:
        if row.get("type") != "cells":
            raise ValueError("Invalid GPU call output")
        index = _integer(row.get("call_index"), maximum=count-1)
        if index in calls:
            raise ValueError("Duplicate GPU call index")
        calls[index] = row
    return [calls[i] for i in range(count)], end


def _read_map(row, backend):
    # Original schema-2 captures predate namespace reporting.
    namespace = row.get("backend_namespace")
    if "backend_namespace" in row and not (namespace == "CaloGpuGeneral_cu" or
                                            (backend == "omp" and namespace == "CaloGpuGeneral_omp")):
        raise ValueError("Unexpected simulate_hits backend namespace")
    inputs = _input(row.get("input"))
    cells = _cells(row.get("cells"))
    if _integer(row.get("count"), maximum=2000) != len(cells):
        raise ValueError("Cell count differs from unique output entries")
    return {"input": inputs, "cells": cells, "backend_namespace": namespace}


def _offload(row, backend, end):
    if row.get("device_copy") is not True:
        raise ValueError("Cell count did not come from a device-to-host copy")
    submits = _integer(row.get("target_submits"))
    devices = row.get("target_devices")
    if not isinstance(devices, list) or any(type(v) is not int or not 0 <= v < 63 for v in devices):
        raise ValueError("Invalid target-device observation")
    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate target-device observation")
    if backend == "omp" and (submits < 1 or not devices):
        raise ValueError("No OpenMP device kernel submission observed for a simulation call")
    evidence = row.get("offload_evidence", "ompt")
    if backend == "omp":
        if evidence == "ompt":
            if end.get("ompt_initialized") is not True:
                raise ValueError("Trusted OpenMP runtime callbacks were unavailable")
        elif evidence == "llvm-target-kernel-v18":
            _integer(end.get("runtime_target_submits"), minimum=1)
            _integer(end.get("runtime_device_mask"), minimum=1, maximum=2**63-1)
        else:
            raise ValueError("Unsupported OpenMP kernel evidence")
    return {"target_submits": submits, "target_devices": devices, "offload_evidence": evidence}


def read_all(raw: bytes, backend: str, token: str | None = None):
    rows, end = _records(raw, backend, token)
    calls = [{**_read_map(row, backend), **_offload(row, backend, end)} for row in rows]
    if not any(row["cells"] for row in calls):
        raise ValueError("No complete, nonempty simulation trajectory was observed")
    return calls


def compare_all(expected_raw: bytes, actual_raw: bytes, *, token: str, backend="omp", process_exit=0,
                fidelity_calls=None, execution_stage="execution"):
    """Compare selected 1-based calls. Oracle preparation always checks the full event."""
    report = {"schema_version": 1, "kind": "fastcalo_holdout_comparison", "status": "failed",
              "absolute_tolerance": float(TOLERANCE), "maximum_absolute_error": None,
              "coverage": "unavailable", "expected_cells": None, "actual_cells": None,
              "expected_calls": None, "actual_calls": None, "matched_cells": 0,
              "execution_status": "passed" if process_exit == 0 else "failed",
              "capture_status": "invalid", "numerical_status": "unavailable", "offload_status": "unverified",
              "missing_cells": 0, "unexpected_cells": 0, "calls": [], "errors": []}
    if process_exit != 0:
        report["failure_stage"] = execution_stage
        report["errors"].append(f"Submitted simulation exited with status {process_exit}")
    try:
        expected = read_all(expected_raw, "cuda")
        selected = list(range(1, len(expected) + 1)) if fidelity_calls is None else fidelity_calls
        if not selected or any(type(n) is not int or not 1 <= n <= len(expected) for n in selected) or len(set(selected)) != len(selected):
            raise ValueError("Invalid or unavailable private fidelity call")
        report.update(expected_calls=len(expected), fidelity_calls=selected,
                      expected_cells=sum(len(expected[n - 1]["cells"]) for n in selected))
        actual, end = _records(actual_raw, backend, token, diagnostics=True)
        report.update(actual_calls=len(actual), actual_cells=0, capture_status="complete" if end else "incomplete")
        if not end:
            report["errors"].append("Missing capture finalization")
        if len(actual) > len(expected):
            report["capture_status"] = "invalid"
            report["errors"].append("GPU call count differs from the frozen reference")
        differences_seen = []
        for number in selected:
            index = number - 1
            reference = expected[index]
            before = reference["cells"]
            row = {"call_index": index, "status": "failed", "expected_cells": len(before),
                   "execution_status": report["execution_status"], "capture_status": "complete" if end else "incomplete",
                   "offload_status": "unverified", "numerical_status": "unavailable",
                   "actual_cells": None, "matched_cells": 0, "maximum_absolute_error": None}
            if process_exit != 0:
                row["failure_stage"] = execution_stage
            report["calls"].append(row)
            try:
                if index >= len(actual):
                    raise ValueError("Missing GPU call")
                produced = _read_map(actual[index], backend)
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                report["capture_status"] = row["capture_status"] = "invalid"
                row.setdefault("failure_stage", "capture")
                classify_failure(row)
                row["error"] = str(exc)
                report["errors"].append(f"GPU call {number}: {exc}")
                report["missing_cells"] += len(before)
                continue
            try:
                row.update(_offload(actual[index], backend, end or {}), offload_status="verified")
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                row["error"] = str(exc)
                report["errors"].append(f"GPU call {number}: {exc}")
            after = produced["cells"]
            report["actual_cells"] += len(after)
            common = before.keys() & after.keys()
            missing, extra = sorted(before.keys() - after.keys()), sorted(after.keys() - before.keys())
            differences = [abs(before[key] - after[key]) for key in common]
            differences_seen.extend(differences)
            mismatches = [{"cell_id": key, "expected": float(before[key]), "actual": float(after[key]),
                           "absolute_error": float(abs(before[key] - after[key]))}
                          for key in sorted(common) if abs(before[key] - after[key]) > TOLERANCE]
            inputs_match = reference["input"] == produced["input"]
            passed = bool(common) and inputs_match and not missing and not extra and not mismatches
            row.update({"status": "passed" if passed and process_exit == 0 and end and "error" not in row else "failed",
                "numerical_status": "passed" if passed else "failed",
                "backend_namespace": produced["backend_namespace"],
                "inputs_match": inputs_match, "expected_cells": len(before), "actual_cells": len(after),
                "matched_cells": len(common), "missing_cell_ids": missing, "unexpected_cell_ids": extra,
                "maximum_absolute_error": float(max(differences)) if differences else None,
                "energy_mismatches": mismatches})
            report["matched_cells"] += len(common)
            report["missing_cells"] += len(missing)
            report["unexpected_cells"] += len(extra)
            if not passed:
                report["errors"].append(f"GPU call {number}: scalar/RNG inputs, cell IDs, or energies differ")
            if row["status"] != "passed":
                row.setdefault("failure_stage", "capture" if not end else "input" if not inputs_match else
                               "offload" if row["offload_status"] != "verified" else "comparison")
                classify_failure(row)
        if all(r["offload_status"] == "verified" for r in report["calls"]):
            report["offload_status"] = "verified"
        states = {r["numerical_status"] for r in report["calls"]}
        report["numerical_status"] = "passed" if states == {"passed"} else "failed" if "failed" in states else "unavailable"
        if differences_seen:
            report["maximum_absolute_error"] = float(max(differences_seen))
            report["coverage"] = ("complete" if len(actual) <= len(expected) and not report["missing_cells"]
                                  and not report["unexpected_cells"] else "partial")
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, OverflowError, RecursionError) as exc:
        report["errors"].append(f"Invalid held-out output: {exc}")
    if not report["errors"]:
        report["status"] = "passed"
    elif "failure_stage" not in report:
        report["failure_stage"] = ("reference" if report["expected_calls"] is None else
                                   "capture" if report["capture_status"] != "complete" else
                                   "input" if any(r.get("inputs_match") is False for r in report["calls"]) else
                                   "offload" if report["offload_status"] != "verified" else "comparison")
    return classify_failure(report, report["calls"])
