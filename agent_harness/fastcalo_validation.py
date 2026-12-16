"""Strict numerical acceptance of harness-captured FastCalo cell energies.

This module deliberately uses only the standard library and can also run with
``python3 -I /absolute/path/to/fastcalo_validation.py`` outside the project cwd.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _json(text):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return json.loads(text, parse_float=Decimal, parse_constant=invalid, object_pairs_hook=_unique)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise ValueError("Energy must be a finite JSON number")
    result = Decimal(value)
    if not result.is_finite() or not math.isfinite(float(result)):
        raise ValueError("Energy must be finite")
    return result


def _cells(rows):
    if not isinstance(rows, list):
        raise ValueError("cells must be an array")
    cells = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"cell_id", "energy"}:
            raise ValueError("Each cell needs exactly cell_id and energy")
        key = row["cell_id"]
        if isinstance(key, bool) or not isinstance(key, int) or key < 0:
            raise ValueError("Cell IDs must be nonnegative integers")
        if key in cells:
            raise ValueError(f"Duplicate cell ID: {key}")
        cells[key] = _number(row["energy"])
    return cells


def read_reference(raw):
    """Read the versioned, fixed-scope 46-cell reference from its original bytes."""
    reference = _json(raw.decode("utf-8"))
    required = {"cells", "absolute_tolerance", "schema_version", "expected_cell_count", "seed", "reference_id"}
    if not isinstance(reference, dict) or not required <= reference.keys():
        raise ValueError("Reference is missing required 46-cell schema fields")
    expected = _cells(reference["cells"])
    tolerance = _number(reference["absolute_tolerance"])
    if (type(reference["schema_version"]) is not int or reference["schema_version"] != 1
            or type(reference["expected_cell_count"]) is not int or reference["expected_cell_count"] != 46
            or len(expected) != 46 or tolerance != Decimal("0.01") or type(reference["seed"]) is not int or reference["seed"] != 42
            or not isinstance(reference.get("reference_id"), str) or not reference["reference_id"]):
        raise ValueError("Reference must specify 46 unique cells, seed 42 and absolute tolerance 0.01")
    return reference, expected, tolerance


def read_capture(raw, backend, expected_token=None):
    """Parse a complete first-call map, independently of numerical acceptance.

    Offline consumers bind these bytes to a saved validation report by SHA256.
    A live validator additionally checks the invocation nonce it issued.
    """
    records = [_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if (len(records) == 2 and all(isinstance(r, dict) for r in records)
            and records[-1].get("type") == "capture_end" and records[-1].get("calls") == 0):
        raise ValueError("No CaloGpuGeneral::simulate_hits calls were observed")
    if len(records) != 3 or not all(isinstance(r, dict) for r in records):
        raise ValueError("Missing, incomplete or ambiguous capture: require start, cells and normal termination")
    start, result, end = records
    token = start.get("token")
    if (start.get("type") != "capture_start" or type(start.get("schema_version")) is not int or start["schema_version"] != 1
            or start.get("backend") != backend or not isinstance(token, str) or not token
            or (expected_token is not None and token != expected_token)):
        raise ValueError("Capture belongs to a different backend or invocation")
    if (end.get("type") != "capture_end" or end.get("token") != token
            or type(end.get("calls")) is not int or end["calls"] < 1
            or type(end.get("returned_calls")) is not int or end["returned_calls"] != end["calls"]):
        raise ValueError("GPU call did not return normally or process termination was not captured")
    if result.get("type") == "capture_error":
        raise ValueError("Observer could not capture cells: " + str(result.get("reason", "unknown error")))
    if result.get("type") != "cells" or type(result.get("call_index")) is not int or result["call_index"] != 0:
        raise ValueError("Missing first GPU call result")
    actual = _cells(result["cells"])
    if type(result.get("count")) is not int or result["count"] != len(actual):
        raise ValueError("Declared cell count differs from output entries")
    return actual, result, end


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def check_capture(reference_path, capture_path, backend, token, process_exit=0, log_exit=0):
    report = {"schema_version": 1, "kind": "fastcalo_cell_energy", "backend": backend,
              "status": "failed", "capture_file": str(capture_path), "process_exit_code": process_exit,
              "log_exit_code": log_exit, "errors": []}
    errors = report["errors"]
    if process_exit != 0:
        errors.append(f"{backend} simulation exited with status {process_exit}")
    if log_exit != 0:
        errors.append(f"could not capture {backend} simulation output")
    try:
        raw_reference = Path(reference_path).read_bytes()
        reference, expected, tolerance = read_reference(raw_reference)
        report.update(reference_id=reference["reference_id"], reference_sha256=hashlib.sha256(raw_reference).hexdigest(),
                      expected_cells=46, absolute_tolerance=float(tolerance), selection="first_simulate_hits_call")
        capture = Path(capture_path)
        if capture.is_symlink():
            raise ValueError("Capture must not be a symlink")
        if capture.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Capture exceeds the size limit")
        raw_capture = capture.read_bytes()
        report["capture_sha256"] = hashlib.sha256(raw_capture).hexdigest()
        actual, result, end = read_capture(raw_capture, backend, token)
        missing, unexpected = sorted(expected.keys() - actual.keys()), sorted(actual.keys() - expected.keys())
        common = sorted(expected.keys() & actual.keys())
        mismatches = [{"cell_id": key, "expected": float(expected[key]), "actual": float(actual[key]),
                       "absolute_error": float(abs(expected[key] - actual[key]))}
                      for key in common if abs(expected[key] - actual[key]) > tolerance]
        report.update(actual_cells=len(actual), missing_cell_ids=missing, unexpected_cell_ids=unexpected,
                      energy_mismatches=mismatches, matched_cell_ids=len(common),
                      maximum_absolute_error=float(max((abs(expected[k] - actual[k]) for k in common), default=Decimal(0))),
                      capture_context={k: result.get(k) for k in ("call_index", "calo_sample", "pdg_id", "nhits")},
                      observed_gpu_calls=end["calls"], returned_gpu_calls=end["returned_calls"])
        if len(actual) != 46:
            errors.append(f"Expected 46 cells, got {len(actual)}")
        if missing or unexpected:
            errors.append(f"Cell ID set differs: {len(missing)} missing, {len(unexpected)} unexpected")
        if mismatches:
            errors.append(f"{len(mismatches)} cell energies exceed absolute tolerance 0.01")
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation, OverflowError) as exc:
        errors.append(f"Invalid numerical output: {exc}")
    if not errors:
        report["status"] = "passed"
    return report


def summarize(directory, cuda_exit, omp_exit):
    directory = Path(directory)
    reports = {}
    for mode, status in (("cuda", cuda_exit), ("omp", omp_exit)):
        path = directory / (mode + "-comparison.json")
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("backend") != mode or row.get("kind") != "fastcalo_cell_energy":
                raise ValueError("wrong backend/report kind")
        except (OSError, ValueError, AttributeError) as exc:
            row = {"status": "failed", "backend": mode, "errors": [f"No valid numerical report: {exc}"]}
        if status != 0:
            row["status"] = "failed"
            row.setdefault("errors", []).append(f"Backend validation exited with status {status}")
        reports[mode] = row
    return {"schema_version": 1, "kind": "fastcalo_cell_energy",
            "status": "passed" if all(r.get("status") == "passed" for r in reports.values()) else "failed",
            "artifacts_directory": str(directory), "backends": reports}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    for name in ("reference", "capture", "report"):
        check.add_argument("--" + name, type=Path, required=True)
    check.add_argument("--backend", choices=("cuda", "omp"), required=True)
    check.add_argument("--token", required=True)
    check.add_argument("--process-exit", type=int, default=0)
    check.add_argument("--log-exit", type=int, default=0)
    summary = commands.add_parser("summarize")
    summary.add_argument("--directory", type=Path, required=True)
    summary.add_argument("--report", type=Path, required=True)
    summary.add_argument("--cuda-exit", type=int, required=True)
    summary.add_argument("--omp-exit", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        result = check_capture(args.reference, args.capture, args.backend, args.token, args.process_exit, args.log_exit)
    else:
        result = summarize(args.directory, args.cuda_exit, args.omp_exit)
    write_json(args.report, result)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
