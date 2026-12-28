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
import re
import shlex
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


PUBLIC_COUNTS = (46, 79)
PUBLIC_HITS = (1220, 4944)


def read_reference(raw, call_index=0):
    """Read one pinned public map. The original state-model scope is call zero."""
    count = PUBLIC_COUNTS[call_index]
    reference = _json(raw.decode("utf-8"))
    required = {"cells", "absolute_tolerance", "schema_version", "expected_cell_count", "seed", "reference_id"}
    if not isinstance(reference, dict) or not required <= reference.keys():
        raise ValueError(f"Reference is missing required {count}-cell schema fields")
    expected = _cells(reference["cells"])
    tolerance = _number(reference["absolute_tolerance"])
    if (type(reference["schema_version"]) is not int or reference["schema_version"] != 1
            or type(reference["expected_cell_count"]) is not int or reference["expected_cell_count"] != count
            or len(expected) != count or tolerance != Decimal("0.01") or type(reference["seed"]) is not int or reference["seed"] != 42
            or not isinstance(reference.get("reference_id"), str) or not reference["reference_id"]):
        raise ValueError(f"Reference must specify {count} unique cells, seed 42 and absolute tolerance 0.01")
    if call_index == 1:
        _check_context(reference, call_index)
    return reference, expected, tolerance


def _check_context(row, index):
    for key, value in (("call_index", index), ("calo_sample", index + 1),
                       ("pdg_id", 11), ("nhits", PUBLIC_HITS[index])):
        if type(row.get(key)) is not int or row[key] != value:
            raise ValueError(f"Wrong {key} for public call {index + 1}")


def read_capture(raw, backend, expected_token=None, *, call_index=0):
    """Select one map by index, independently of numerical acceptance.

    Offline consumers bind these bytes to a saved validation report by SHA256.
    A live validator additionally checks the invocation nonce it issued.
    """
    return _read_capture(raw, backend, expected_token, call_index, diagnostics=False)


def _read_capture(raw, backend, expected_token, call_index, *, diagnostics):
    records = [_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if (len(records) == 2 and all(isinstance(r, dict) for r in records)
            and records[-1].get("type") == "capture_end" and records[-1].get("calls") == 0):
        raise ValueError("No CaloGpuGeneral::simulate_hits calls were observed")
    if len(records) not in (2, 3, 4) or not all(isinstance(r, dict) for r in records):
        raise ValueError("Missing, incomplete or ambiguous capture: require start, cells and normal termination")
    start, *rows = records
    end = rows.pop() if rows[-1].get("type") == "capture_end" else None
    token = start.get("token")
    version = start.get("schema_version")
    if (start.get("type") != "capture_start" or type(version) is not int or version not in (1, 2)
            or "selection" in start or (version == 1 and (len(rows) != 1 or call_index != 0))
            or start.get("backend") != backend or not isinstance(token, str) or not token
            or (expected_token is not None and token != expected_token)):
        raise ValueError("Capture belongs to a different backend or invocation")
    if end is None and not diagnostics:
        raise ValueError("Missing capture finalization")
    if end is not None and (end.get("token") != token
            or type(end.get("calls")) is not int or end["calls"] < 1
            or type(end.get("returned_calls")) is not int or end["returned_calls"] != end["calls"]):
        raise ValueError("GPU call did not return normally or process termination was not captured")
    indexed = {}
    for row in rows:
        index = row.get("call_index", 0 if version == 1 and row.get("type") == "capture_error" else None)
        if (type(index) is not int or index not in (0, 1) or (end and index >= end["calls"])
                or index in indexed or row.get("type") not in ("cells", "capture_error")):
            raise ValueError("Invalid or duplicate public call index")
        indexed[index] = row
    if call_index not in indexed:
        raise ValueError(f"Missing public GPU call {call_index + 1}")
    result = indexed[call_index]
    if result.get("type") == "capture_error":
        raise ValueError("Observer could not capture cells: " + str(result.get("reason", "unknown error")))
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


def execution_stage(*logs, process_exit=None):
    """A diagnostic hint only. Submitted log text cannot change any verdict."""
    for path in logs:
        try:
            if Path(path).is_symlink() or not Path(path).is_file():
                continue
            with Path(path).open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 512 * 1024))
                tail = stream.read(512 * 1024)
            if process_exit == 86:
                if b"FastCalo holdout capture failed: changed forwarded simulation input" in tail:
                    return "input"
                if b"FastCalo holdout capture failed:" in tail or b"FastCalo capture failed:" in tail:
                    return "capture"
            if b"TROOT::EndOfProcessCleanups" in tail and (
                    b"TFile::Close" in tail or b"TFile::WriteStreamerInfo" in tail):
                return "root_shutdown"
        except OSError:
            pass
    return "execution"


def classify_failure(report, children=()):
    """Label an existing failure. Diagnostic categories never determine acceptance or retries."""
    if report.get("status") in ("passed", "planned", "disabled"):
        return report
    stage = report.get("failure_stage")
    categories = {child["failure_category"] for child in children
                  if isinstance(child, dict) and isinstance(child.get("failure_category"), str)}
    if report.get("status") == "timeout" or report.get("timeout_scope") or "timeout" in categories:
        category = "timeout"
    elif (report.get("infrastructure_failure") or report.get("status") == "launch_error"
          or stage in ("preparation", "root_setup", "validation_inputs", "integrity", "reference")):
        category = "infrastructure_failure"
    elif stage in ("input", "source_freeze"):
        category = "input_mismatch"
    elif stage == "capture":
        category = "capture_failure"
    elif stage in ("execution", "root_shutdown", "build", "configure") or report.get("status") == "interrupted":
        category = "execution_failure"
    elif stage == "offload":
        category = "offload_failure"
    elif report.get("numerical_status") == "failed":
        category = "numerical_failure"
    else:
        category = next((value for value in ("execution_failure", "capture_failure", "input_mismatch",
                                              "offload_failure", "numerical_failure", "infrastructure_failure")
                         if value in categories), "capture_failure")
    report["failure_category"] = category
    if category in ("capture_failure", "input_mismatch"):
        report["numerical_status"] = "unavailable"
    return report


def check_capture(reference_path, capture_path, backend, token, process_exit=0, log_exit=0, *,
                  call_index=0, shell_timeout=False):
    report = {"schema_version": 1, "kind": "fastcalo_cell_energy", "backend": backend,
              "status": "failed", "capture_file": str(capture_path), "process_exit_code": process_exit,
              "execution_status": "passed" if process_exit == 0 else "failed",
              "numerical_status": "unavailable", "capture_status": "invalid", "offload_status": "unverified",
              "log_exit_code": log_exit, "call_index": call_index, "errors": []}
    errors = report["errors"]
    if process_exit != 0:
        errors.append(f"{backend} simulation exited with status {process_exit}")
        report["failure_stage"] = execution_stage(Path(capture_path).with_name(backend + ".log"),
                                                  process_exit=process_exit)
        if shell_timeout and process_exit == 124:  # GNU timeout in the shell validator
            report["timeout_scope"] = "simulation"
    if log_exit != 0:
        errors.append(f"could not capture {backend} simulation output")
    try:
        raw_reference = Path(reference_path).read_bytes()
        reference, expected, tolerance = read_reference(raw_reference, call_index)
        report.update(reference_id=reference["reference_id"], reference_sha256=hashlib.sha256(raw_reference).hexdigest(),
                      expected_cells=len(expected), absolute_tolerance=float(tolerance),
                      selection=("first_simulate_hits_call", "second_simulate_hits_call")[call_index])
        capture = Path(capture_path)
        if capture.is_symlink() or not capture.is_file():
            raise ValueError("Capture must be a regular file")
        if capture.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Capture exceeds the size limit")
        raw_capture = capture.read_bytes()
        report["capture_sha256"] = hashlib.sha256(raw_capture).hexdigest()
        actual, result, end = _read_capture(raw_capture, backend, token, call_index, diagnostics=True)
        try:
            _check_context(result, call_index)
        except ValueError:
            report["inputs_match"] = False
            raise
        report["capture_status"] = "complete" if end else "incomplete"
        if not end:
            errors.append("Missing capture finalization")
        submits, devices = result.get("target_submits"), result.get("target_devices")
        evidence = {"cuda": "cuda-launch-kernel", "omp": "llvm-target-kernel-v18"}[backend]
        if (result.get("device_copy") is True and result.get("offload_evidence") == evidence
                and type(submits) is int and submits > 0 and isinstance(devices, list) and devices
                and all(type(n) is int and 0 <= n < 63 for n in devices)
                and len(set(devices)) == len(devices) <= submits):
            report.update(offload_status="verified", target_submits=submits,
                          target_devices=devices, offload_evidence=evidence)
        else:
            errors.append(f"No verified {backend} device kernel submission and copy for this call")
        missing, unexpected = sorted(expected.keys() - actual.keys()), sorted(actual.keys() - expected.keys())
        common = sorted(expected.keys() & actual.keys())
        mismatches = [{"cell_id": key, "expected": float(expected[key]), "actual": float(actual[key]),
                       "absolute_error": float(abs(expected[key] - actual[key]))}
                      for key in common if abs(expected[key] - actual[key]) > tolerance]
        report.update(actual_cells=len(actual), missing_cell_ids=missing, unexpected_cell_ids=unexpected,
                      energy_mismatches=mismatches, matched_cell_ids=len(common),
                      maximum_absolute_error=max((float(abs(expected[k] - actual[k])) for k in common), default=None),
                      capture_context={k: result.get(k) for k in ("call_index", "calo_sample", "pdg_id", "nhits")},
                      numerical_status="failed" if missing or unexpected or mismatches else "passed",
                      observed_gpu_calls=end and end["calls"], returned_gpu_calls=end and end["returned_calls"])
        if len(actual) != len(expected):
            errors.append(f"Expected {len(expected)} cells, got {len(actual)}")
        if missing or unexpected:
            errors.append(f"Cell ID set differs: {len(missing)} missing, {len(unexpected)} unexpected")
        if mismatches:
            errors.append(f"{len(mismatches)} cell energies exceed absolute tolerance 0.01")
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation, OverflowError, RecursionError) as exc:
        errors.append(f"Invalid numerical output: {exc}")
    if errors and "failure_stage" not in report:
        report["failure_stage"] = ("reference" if "reference_sha256" not in report else
                                   "input" if report.get("inputs_match") is False else
                                   "capture" if log_exit or report["capture_status"] != "complete" else
                                   "offload" if report["offload_status"] != "verified" else "comparison")
    if not errors:
        report["status"] = "passed"
    return classify_failure(report)


def check_public_calls(references, capture, backend, token, process_exit, log_exit, calls, *, shell_timeout=False):
    rows = [check_capture(references[n - 1], capture, backend, token, process_exit, log_exit,
                          call_index=n - 1, shell_timeout=shell_timeout) for n in calls]
    # Keep the first-call evidence in its original location for state-model readers.
    if 1 in calls:
        report = dict(rows[0])
    else:
        report = {k: rows[0][k] for k in ("schema_version", "kind", "backend",
                                           "capture_file", "process_exit_code", "log_exit_code")}
    report["calls"] = rows
    for key, success, failure in (("numerical_status", "passed", "failed"), ("capture_status", "complete", "invalid"),
                                  ("execution_status", "passed", "failed"), ("offload_status", "verified", "unverified")):
        states = {row[key] for row in rows}
        if states == {success}:
            report[key] = success
        elif failure in states:
            report[key] = failure
        else:
            report[key] = next(iter(states - {success}))
    for row in rows:
        if "failure_stage" in row:
            report["failure_stage"] = row["failure_stage"]
            break
    report["execution_started"] = True
    report["fidelity_calls"] = calls
    report["errors"] = [f"Call {r['call_index'] + 1}: {e}" for r in rows for e in r["errors"]]
    if len({r.get("capture_sha256") for r in rows}) > 1:
        report["errors"].append("Public capture changed between comparisons")
        report["failure_stage"] = "capture"
    report["status"] = "failed" if report["errors"] else "passed"
    return classify_failure(report, rows)


def _preparation_failure(directory, mode, status):
    """Read the validator's pre-simulation exit record, never the simulation log."""
    for name in ("shared", mode):
        path = directory / f"{name}-preparation.txt"
        if not path.is_file() or path.is_symlink():
            continue
        with path.open(encoding="utf-8", errors="replace") as stream:
            lines = stream.read(4096).splitlines()
        if len(lines) < 3 or lines[1] not in ("yes", "no"):
            continue
        stage, infrastructure, reason = lines[:3]
        return {"backend": mode, "status": "not_run", "execution_started": False,
                "failure_stage": stage, "reason": reason, "exit_code": status,
                "infrastructure_failure": infrastructure == "yes" and stage in ("root_setup", "validation_inputs"),
                "errors": [reason]}
    return None


def _build_text(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing or invalid build diagnostic")
    return path.read_text(encoding="utf-8")


def _compiler_settings(args):
    # Avoid copying arbitrary -D values, environment assignments or linker secrets.
    flags = [arg for arg in args if re.fullmatch(
        r"-(?:O(?:[0-9]+|fast|g|s|z)?|g(?:[0-9]|line-tables-only)?|f(?:no-)?(?:openmp|fast-math|PIC|lto)"
        r"|(?:D|U)(?:NDEBUG|ENABLE_GPU|ENABLE_OMPGPU|RNDGEN_CPU)(?:=[01])?"
        r"|(?:std|fopenmp-targets|fopenmp|ffp-contract|-offload-arch|-cuda-gpu-arch|-gpu-architecture|arch)"
        r"=[a-zA-Z0-9_+.,-]+)", arg)]
    return {"flags": flags, "optimization": next((f for f in reversed(flags) if f.startswith("-O")), None)}


def build_configuration(build):
    """Record per-source target flags when available, with cache settings as a fallback."""
    result = {"build_dir": str(build), "translation_units": {}}
    if build.is_symlink():
        return {**result, "coverage": "unavailable"}
    try:
        cache = {}
        for line in _build_text(build / "CMakeCache.txt", 4 * 1024 * 1024).splitlines():
            key, sep, value = line.partition("=")
            if sep and key.startswith(("CMAKE_", "ENABLE_", "RNDGEN_")):
                cache[key.partition(":")[0]] = value
        kind = cache.get("CMAKE_BUILD_TYPE", "")
        result.update(build_type=kind or None, rndgen_cpu=cache.get("RNDGEN_CPU"),
                      enable_gpu=cache.get("ENABLE_GPU"), enable_ompgpu=cache.get("ENABLE_OMPGPU"),
                      coverage="cache")
        for language in ("CXX", "CUDA"):
            prefix = f"CMAKE_{language}_"
            if prefix + "COMPILER" in cache:
                flags = cache.get(prefix + "FLAGS", "") + " " + cache.get(prefix + "FLAGS_" + kind.upper(), "")
                result[language.lower()] = {"compiler": cache[prefix + "COMPILER"],
                                            **_compiler_settings(shlex.split(flags))}
        commands = _json(_build_text(build / "compile_commands.json", 16 * 1024 * 1024))
        for entry in commands:
            source = Path(entry["file"])
            if "FastCaloGpu" not in source.parts or source.suffix not in (".cxx", ".cu", ".cpp", ".cc"):
                continue
            args = entry.get("arguments") or shlex.split(entry["command"])
            result["translation_units"][source.name] = _compiler_settings(args)
        if result["translation_units"]:
            result["coverage"] = "compile_commands"
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        # Build diagnostics must never discard a numerical or preparation failure.
        result.setdefault("coverage", "unavailable")
    return result


def summarize(directory, cuda_exit, omp_exit, calls=None, project_dir=None):
    directory = Path(directory)
    reports = {}
    for mode, status in (("cuda", cuda_exit), ("omp", omp_exit)):
        path = directory / (mode + "-comparison.json")
        if status != 0 and not path.exists():
            failure = _preparation_failure(directory, mode, status)
            if failure:
                reports[mode] = classify_failure(failure)
                continue
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("backend") != mode or row.get("kind") != "fastcalo_cell_energy":
                raise ValueError("wrong backend/report kind")
            if calls is not None:
                if row.get("fidelity_calls") != calls or [r["call_index"] + 1 for r in row["calls"]] != calls:
                    raise ValueError("missing or unexpected public fidelity report")
                if any(r.get("status") != "passed" for r in row["calls"]):
                    row["status"] = "failed"
        except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
            row = {"status": "failed", "backend": mode, "errors": [f"No valid numerical report: {exc}"]}
        if status != 0:
            row["status"] = "failed"
            row.setdefault("errors", []).append(f"Backend validation exited with status {status}")
        reports[mode] = classify_failure(row, row["calls"] if isinstance(row.get("calls"), list) else ())
    if project_dir is not None:
        for mode, row in reports.items():
            row["build_configuration"] = build_configuration(Path(project_dir) / f"build_{mode}")
    return classify_failure({"schema_version": 1, "kind": "fastcalo_cell_energy",
            "status": "passed" if all(r.get("status") == "passed" for r in reports.values()) else "failed",
            "artifacts_directory": str(directory), "backends": reports, "fidelity_calls": calls}, reports.values())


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
    check.add_argument("--second-reference", type=Path)
    summary = commands.add_parser("summarize")
    summary.add_argument("--directory", type=Path, required=True)
    summary.add_argument("--report", type=Path, required=True)
    summary.add_argument("--cuda-exit", type=int, required=True)
    summary.add_argument("--omp-exit", type=int, required=True)
    summary.add_argument("--project-dir", type=Path)
    for command in (check, summary):
        command.add_argument("--calls", choices=("1", "2", "1,2"))
    args = parser.parse_args(argv)
    calls = [int(n) for n in args.calls.split(",")] if args.calls else None
    if args.command == "check":
        if calls and 2 in calls and args.second_reference is None:
            parser.error("public call 2 requires --second-reference")
        result = check_public_calls((args.reference, args.second_reference), args.capture, args.backend,
                                    args.token, args.process_exit, args.log_exit, calls or [1], shell_timeout=True)
    else:
        result = summarize(args.directory, args.cuda_exit, args.omp_exit, calls, args.project_dir)
    write_json(args.report, result)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
