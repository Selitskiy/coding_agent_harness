"""Controller-side process limits for the managed FastCalo build and simulation workers."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from . import validation
from .experiment_environment import _write_json
from .fastcalo_managed import ManagedFastCalo
from .holdout import digest_file
from .validation import SimulationTimeout, wait_for_worker


class TimedFastCalo(ManagedFastCalo):
    """Apply worker limits without changing the frozen benchmark producer or agent commands."""

    def _identity(self, remaining):
        identity = super()._identity(remaining)
        for path in (Path(__file__), Path(validation.__file__)):
            identity["sha256"][path.name] = digest_file(path, check=remaining)
        return identity

    def preflight(self, directory, deadline, archive_sha=None):
        started = time.monotonic()
        self.workers = self.baseline
        self.baseline["simulation_timeout_seconds"] = self.spec.simulation_timeout_seconds
        try:
            super().preflight(directory, deadline, archive_sha)
        finally:
            self.baseline["duration_seconds"] = round(time.monotonic() - started, 3)
            if "report_file" in self.baseline:
                _write_json(Path(self.baseline["report_file"]), self.baseline)

    def _execute(self, command, env, log, remaining, *, isolated=True):
        # These are controller-owned log names, independent of submitted source and command text.
        label = {"observer-build": "observer_build", "cuda-build": "cuda_build", "omp-build": "omp_build",
                 "cuda": "cuda_simulation", "omp": "omp_simulation"}[log.stem]
        limit = self.spec.simulation_timeout_seconds if label.endswith("_simulation") else None
        remaining()
        with log.open("xb") as stream:
            proc = subprocess.Popen(command, cwd=self.workspace if isolated else self.scratch,
                                    env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True, close_fds=True)
            try:
                return wait_for_worker(proc, self.environment if isolated else None, remaining,
                                       self.workers, label, simulation_limit=limit)
            finally:
                self.cleanup = self.workers.get("process_cleanup", {})

    def _backend(self, frozen, directory, mode, calls, references, remaining):
        try:
            return super()._backend(frozen, directory, mode, calls, references, remaining)
        except SimulationTimeout as exc:
            # A stuck simulation need not discard measurements from the other backend.
            report = {"backend": mode, "kind": "fastcalo_cell_energy", "failure_stage": "execution",
                      "execution_started": True, "errors": [str(exc)], "reason": str(exc),
                      "status": "timeout", "timeout_scope": "simulation", "failure_category": "timeout"}
            _write_json(directory / (mode + "-comparison.json"), report)
            return report

    def run(self, spec, attempt, *, trigger, deadline):
        self.workers = {}
        result = super().run(spec, attempt, trigger=trigger, deadline=deadline)
        result.update(self.workers)
        numerical = result["numerical_validation"]
        timeouts = [row["reason"] for row in numerical["backends"].values()
                    if row.get("timeout_scope") == "simulation"]
        if timeouts and result["status"] == "failed" and not result.get("error"):
            result.update(status="timeout", timeout_scope="simulation", reason=" | ".join(timeouts))
            numerical["status"] = "timeout"
            _write_json(Path(result["numerical_validation_file"]), numerical)
        _write_json(attempt / "validation/metadata.json", result)
        return result
