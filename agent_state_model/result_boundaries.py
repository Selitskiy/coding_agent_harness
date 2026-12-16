"""Fixed-reference conditioning and measured FastCalo terminal result vectors."""
from __future__ import annotations

from decimal import InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import re

from agent_harness.fastcalo_validation import read_capture, read_reference
from agent_harness.source_capture import read_evidence


DEFAULT_REFERENCE = Path(__file__).resolve().parents[1] / "configs/validation/fastcalo_reference_seed42.json"
_LIMIT = 64 * 1024 * 1024


def _artifact(recorded, root, attempt):
    """Rebase an explicit saved pointer, without searching other attempts/stores."""
    if not isinstance(recorded, str) or not recorded:
        raise ValueError("Missing saved artifact path")
    parts = Path(recorded).parts
    if ".." in parts:
        raise ValueError("Artifact path contains parent traversal")
    root, attempt = root.resolve(), attempt.absolute()
    if root.name in parts:
        index = len(parts) - 1 - parts[::-1].index(root.name)
        path = root.joinpath(*parts[index + 1:])
    else:
        # Renamed roots retain the harness attempt layout. Never substitute a
        # different attempt's capture just because its basename is the same.
        if "validation" not in parts:
            raise ValueError("Artifact is not in the saved validation directory")
        index = len(parts) - 1 - parts[::-1].index("validation")
        prefix = []
        for part in reversed(parts[:index]):
            if not re.fullmatch(r"(?:continue|retry)-\d+", part):
                break
            prefix.insert(0, part)
        relative_attempt = attempt.relative_to(root).parts
        if tuple(prefix) != relative_attempt and not (not Path(recorded).is_absolute() and index == 0):
            raise ValueError("Artifact belongs to a different validation attempt")
        path = attempt.joinpath(*parts[index:])
    if not path.is_relative_to(attempt / "validation"):
        raise ValueError("Artifact belongs to a different validation attempt")
    for component in (path, *path.parents):
        if component == root:
            break
        if component.is_symlink():
            raise ValueError("Validation artifacts must not contain symlinks")
    if not path.resolve().is_relative_to((attempt / "validation").resolve()):
        raise ValueError("Artifact is outside the saved validation directory")
    return path


def _read(path):
    if not path.is_file():
        raise ValueError("Saved validation artifact is not a regular file")
    with path.open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError("Validation artifact exceeds the size limit")
    return raw


class FastCaloResultBoundary:
    """R0 is a desired result; Rf is the complete observed OpenMP first-call map.

    Numerical failure is valid supervision. Structural capture failure is unknown.
    IDs name fixed axes; their integer magnitudes are never prediction targets.
    """

    def __init__(self, reference_path=DEFAULT_REFERENCE):
        self.reference_path = Path(reference_path).resolve()
        raw = self.reference_path.read_bytes()
        reference, self.expected, _ = read_reference(raw)
        self.ids = sorted(self.expected)
        self.features = ([f"cell.{cell}.energy" for cell in self.ids]
                         + [f"cell.{cell}.present" for cell in self.ids]
                         + ["unexpected_cell_count", "unexpected_absolute_energy_sum"])
        self.config = {
            "version": 1, "source": "fastcalo-cells", "encoding": "energy-presence-extras-v1",
            "reference_id": reference["reference_id"], "reference_sha256": hashlib.sha256(raw).hexdigest(),
            "cell_ids": self.ids, "dimension": len(self.features), "seed": reference["seed"],
            "absolute_tolerance": float(reference["absolute_tolerance"]),
            "backend": "omp", "selection": "first_simulate_hits_call",
            "r0_semantics": "desired_reference_result", "rf_semantics": "observed_generated_result",
            "missing_expected_cell": "zero_energy_absent_in_complete_map",
            "invalid_capture": "all_terminal_components_unknown",
        }
        self.initial = self._vector(self.expected)

    def _vector(self, cells):
        unexpected = cells.keys() - self.expected.keys()
        vector = ([float(cells.get(cell, 0)) for cell in self.ids]
                  + [float(cell in cells) for cell in self.ids]
                  + [float(len(unexpected)), math.fsum(abs(float(cells[k])) for k in unexpected)])
        if any(not math.isfinite(x) or abs(x) > 3.4028234663852886e38 for x in vector):
            raise ValueError("Cell features cannot be represented as finite float32 values")
        return vector

    def load(self, terminal, root, attempt):
        """Return r0, rf, and auditable source metadata for this endpoint only."""
        provenance = {"configuration": self.config, "reference_file": str(self.reference_path),
                      "attempt": str(attempt.relative_to(root)) or ".", "rf_available": False}
        unknown = [None] * len(self.features)
        try:
            validation = terminal.get("validation") or {}
            report = validation.get("numerical_validation")
            if report is None and validation.get("numerical_validation_file"):
                report_path = _artifact(validation["numerical_validation_file"], root, attempt)
                report = json.loads(_read(report_path))
                provenance["report_file"] = str(report_path.relative_to(root.resolve()))
            if not isinstance(report, dict) or report.get("schema_version") != 1 or report.get("kind") != "fastcalo_cell_energy":
                raise ValueError("No saved FastCalo numerical validation report")
            report = report.get("backends", {}).get("omp")
            if (not isinstance(report, dict) or report.get("schema_version") != 1
                    or report.get("kind") != "fastcalo_cell_energy" or report.get("backend") != "omp"):
                raise ValueError("No saved OpenMP numerical report")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            provenance["rf_unavailable_reason"] = str(exc)
            return list(self.initial), unknown, provenance

        # A different declared goal must not silently become this dataset's R0.
        for key in ("reference_id", "reference_sha256"):
            if report.get(key) is not None and report[key] != self.config[key]:
                raise ValueError(f"FastCalo {key} mismatch in {root.name}; select the matching --result-reference")
        try:
            if any(report.get(key) != self.config[key] for key in ("reference_id", "reference_sha256", "selection")):
                raise ValueError("OpenMP report lacks matching reference identity, hash or first-call scope")
            provenance["validation_status"] = report.get("status")
            provenance["process_exit_code"] = report.get("process_exit_code")
            provenance["reported_capture_sha256"] = report.get("capture_sha256")
            path = _artifact(report.get("capture_file"), root, attempt)
            provenance["capture_file"] = str(path.relative_to(root.resolve()))
            raw = _read(path)
            digest = hashlib.sha256(raw).hexdigest()
            provenance["capture_sha256"] = digest
            if digest != report.get("capture_sha256"):
                raise ValueError("OpenMP capture SHA256 differs from saved validation report")
            if report.get("log_exit_code") != 0:
                raise ValueError("OpenMP capture logging did not finish successfully")
            state_capture = terminal.get("state_capture")
            if state_capture is not None:
                frozen = (state_capture.get("references") or {}).get("result")
                if not frozen or frozen.get("status") != "complete":
                    raise ValueError("No complete frozen result reference for this invocation")
                frozen_raw = read_evidence(root, frozen)
                if hashlib.sha256(frozen_raw).hexdigest() != self.config["reference_sha256"]:
                    raise ValueError("Frozen result reference differs from selected --result-reference")
                pointer = validation.get("boundary_link") or {}
                link = json.loads(read_evidence(root, pointer))
                if (link.get("schema_version") != 1 or link.get("kind") != "code_result_boundary_link"
                        or link.get("status") != "verified" or link.get("invocation_id") != state_capture.get("invocation_id")
                        or link.get("source_end") != state_capture.get("end")
                        or link.get("source_after_validation_sha256") != state_capture.get("end", {}).get("tree_sha256")
                        or link.get("capture_sha256") != digest or link.get("result_reference") != frozen):
                    raise ValueError("Code/result boundary association is unverified or belongs to another invocation")
                if link.get("numerical_report_sha256"):
                    report_path = _artifact(validation.get("numerical_validation_file"), root, attempt)
                    if hashlib.sha256(_read(report_path)).hexdigest() != link["numerical_report_sha256"]:
                        raise ValueError("Numerical report differs from boundary association")
                provenance["boundary_link"] = pointer
            cells, context, end = read_capture(raw, "omp")
            if any(type(context.get(key)) is not int for key in ("calo_sample", "pdg_id", "nhits")):
                raise ValueError("Missing or invalid first-call capture context")
            final = self._vector(cells)
            provenance.update(rf_available=True, capture_file=str(path.relative_to(root.resolve())),
                              capture_sha256=digest, actual_cells=len(cells),
                              missing_cell_ids=sorted(self.expected.keys() - cells.keys()),
                              unexpected_cell_ids=sorted(cells.keys() - self.expected.keys()),
                              capture_context={key: context.get(key) for key in ("call_index", "calo_sample", "pdg_id", "nhits")},
                              observed_gpu_calls=end["calls"], returned_gpu_calls=end["returned_calls"])
            return list(self.initial), final, provenance
        except (OSError, ValueError, KeyError, TypeError, InvalidOperation, OverflowError) as exc:
            provenance["rf_unavailable_reason"] = str(exc)
            return list(self.initial), unknown, provenance


def result_boundary_config(data):
    """Treat legacy datasets/checkpoints as the original status-proxy mode."""
    return data.get("result_boundary") or {"version": 1, "source": "status"}
