"""Controller-owned FastCalo builds and public measurements in strict environments."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time

from . import fastcalo_validation as checks
from . import holdout, holdout_prepare
from .experiment_environment import _copy_files, _private_directory, _write_json
from .fastcalo_sources import project_root
from .processes import track_process
from .project_setup import _extract_staged
from .run_deadline import RUN_TIMEOUT_REASON, RunTimeout
from .validation import _stop_process_group, describe_validation, finish_validation


OBSERVER = holdout.WORKER.with_name("fastcalo_capture.cxx")
REFERENCES = (holdout_prepare.CANONICAL, OBSERVER.with_name("fastcalo_reference_seed42_call2.json"))


def _budget(deadline, limit):
    expires = min(deadline.expires_at, time.monotonic() + limit)

    def remaining():
        deadline.check()
        seconds = expires - time.monotonic()
        if seconds <= 0:
            raise TimeoutError(f"FastCalo validation timed out after {limit} seconds")
        return seconds

    return remaining


def _tail(path):
    with path.open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 5000))
        return stream.read(5000).decode(errors="replace")


def freeze_candidate(workspace, attempt, check):
    """Archive a complete build input, independently of the state-model source scope."""
    project = project_root(workspace)
    directory = attempt / "candidate"
    frozen = directory / "source"
    target = frozen / project.relative_to(workspace)
    target.mkdir(mode=0o700, parents=True)
    rows = holdout.source_files(project, target, check=check)
    if rows != holdout.source_files(project, check=check):
        raise ValueError("Submission changed while archiving the candidate")
    sha = holdout.tree_digest(rows)
    manifest = directory / "source-manifest.json"
    _write_json(manifest, {"schema_version": 1, "tree_sha256": sha, "files": rows})
    return {"source_tree_sha256": sha, "source": str(frozen), "manifest": str(manifest)}


class ManagedFastCalo:
    def __init__(self, spec, environment, archive):
        if environment is None or not archive:
            raise ValueError("Managed FastCalo requires strict mode and initial_project_tarball")
        self.environment = environment
        self.workspace = environment.workspace
        self.archive = archive
        self.spec = spec
        profile = json.loads(spec.fastcalo_toolchain.read_text())
        if not isinstance(profile, dict) or not isinstance(profile.get("data_directory"), str) or not isinstance(
                profile.get("toolchain"), dict):
            raise ValueError("FastCalo profile requires data_directory and a toolchain object")
        self.data = Path(profile["data_directory"]).expanduser().resolve()
        self.jobs = profile.get("jobs", 4)
        self.tools = profile["toolchain"]
        if type(self.jobs) is not int or self.jobs < 1:
            raise ValueError("FastCalo jobs must be a positive integer")
        paths = ("cmake", "make", "cc", "cxx", "root", "nvcc", "cuda_runtime", "omp_runtime", "openblas")
        if not all(isinstance(self.tools.get(key), str) and Path(self.tools[key]).is_absolute() for key in paths):
            raise ValueError("FastCalo requires absolute toolchain paths")
        for path in (archive, spec.fastcalo_toolchain, self.data, *(Path(self.tools[key]) for key in paths)):
            if path.resolve().is_relative_to(self.workspace):
                raise ValueError("Trusted FastCalo inputs must be outside the agent workspace")
        self.baseline = {"status": "planned", "cached": False}
        self.scratch = environment.storage / "public"
        self.observer = self.scratch / "observer.so"
        self.cleanup = {}

    def _execute(self, command, env, log, remaining, *, isolated=True):
        remaining()
        with log.open("xb") as stream:
            proc = subprocess.Popen(command, cwd=self.workspace if isolated else self.scratch,
                                    env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True, close_fds=True)
            try:
                track_process(proc)
                if isolated:
                    self.environment.track(proc)
                return proc.wait(timeout=remaining())
            except subprocess.TimeoutExpired:
                remaining()
                raise TimeoutError("FastCalo worker timed out") from None
            finally:
                try:
                    _stop_process_group(proc)
                except OSError as exc:
                    self.cleanup = {"status": "failed", "error": str(exc)}
                    raise
                self.cleanup = {"status": "completed"}

    def _identity(self, remaining):
        root = Path(self.tools["root"])
        files = {key: Path(self.tools[key]) for key in ("cmake", "cc", "cxx", "nvcc", "make",
                                                       "cuda_runtime", "omp_runtime", "openblas")}
        for path in (root / "bin/thisroot.sh", root / "lib/libCore.so", root / "lib/libRIO.so",
                     Path(__file__), Path(checks.__file__), Path(holdout_prepare.__file__), holdout.WORKER,
                     OBSERVER, self.observer, *REFERENCES):
            files[path.name] = path
        return {"toolchain": self.tools, "data": str(self.data), "gpu": holdout_prepare.check_cuda(),
                "gpu_devices": self.environment.settings["gpu_devices"],
                "sha256": {key: holdout.digest_file(p.resolve(), check=remaining) for key, p in files.items()},
                "data_sha256": holdout.tree_digest(holdout.data_files(self.data, check=remaining))}

    def _cached(self, cache, key):
        try:
            entry = json.loads(holdout.capture_bytes(cache))
            if (entry["key"] != key or entry["status"] != "passed" or entry["exit_code"] != 0
                    or not re.fullmatch("[a-f0-9]{32}", entry["nonce"])):
                return False
            # Replay the approved observation with today's parser and pinned references.
            capture = self.scratch / "cached.jsonl"
            capture.write_bytes(entry["capture"].encode())
            report = checks.check_public_calls(REFERENCES, capture, "cuda", entry["nonce"], 0, 0, [1, 2])
            return report["status"] == "passed" and report["capture_sha256"] == entry["capture_sha256"]
        except (OSError, ValueError, KeyError, AttributeError, TypeError, RecursionError):
            return False

    def preflight(self, directory, deadline, archive_sha=None):
        directory = directory / "cuda-baseline"
        directory.mkdir(mode=0o700)
        self.scratch.mkdir(mode=0o700)
        self.baseline.update(status="failed", report_file=str(directory / "metadata.json"))
        remaining = _budget(deadline, self.spec.timeout_seconds)
        try:
            if not self.environment.settings["gpu_devices"]:
                raise ValueError("Managed FastCalo requires explicit GPU devices")
            # Always read a separate pristine tree, even with --skip-sandbox-cleanup.
            frozen = self.scratch / "oracle"
            frozen.mkdir(mode=0o700)
            archive = self.scratch / "original.tar"
            _copy_files(self.archive, archive)
            digest = holdout.digest_file(archive, check=remaining)
            if archive_sha and archive_sha != digest:
                raise ValueError("Original archive changed after project setup")
            _extract_staged(archive, frozen, deadline)
            project = project_root(frozen)
            original = holdout.tree_digest(holdout.source_files(project, check=remaining))
            gpu = project / "FastCaloSimAnalyzer/FastCaloGpu"
            patch = holdout_prepare.patch_oracle(gpu / "src/CaloGpuGeneral_cu.cu", json.loads(REFERENCES[0].read_text()))
            (directory / "oracle.patch").write_text(patch)
            command = [self.tools["cxx"], "-std=c++17", "-shared", "-fPIC", "-pthread",
                       "-I", str(gpu / "FastCaloGpu"), str(OBSERVER), "-o", str(self.observer), "-ldl"]
            if self._execute(command, {"PATH": "/usr/bin:/bin", "HOME": str(self.scratch)},
                             directory / "observer-build.log", remaining, isolated=False):
                raise ValueError("Cannot build the trusted public observer")
            self.identity = self._identity(remaining)
            _write_json(directory / "dependencies.json", self.identity)
            key = holdout.tree_digest([digest, original, self.identity])
            self.baseline.update(cache_key=key, archive_sha256=digest, source_tree_sha256=original,
                                 gpu=self.identity["gpu"])
            cache = self.environment.store / "cuda-baselines"
            _private_directory(cache)
            entry = cache / (key + ".json")
            if self._cached(entry, key):
                self.baseline.update(status="passed", cached=True)
                return
            report = self._backend(frozen, directory, "cuda", [1, 2], REFERENCES, remaining)
            if report["status"] != "passed":
                raise ValueError("Trusted CUDA baseline failed: " + " | ".join(report["errors"])[:1000])
            if self.identity != self._identity(remaining):
                raise ValueError("FastCalo inputs changed during CUDA preflight")
            capture = (directory / "cuda-cells.jsonl").read_text()
            remaining()
            _write_json(entry, {"status": "passed", "key": key, "capture": capture, "exit_code": report["process_exit_code"],
                                "nonce": json.loads(capture.splitlines()[0])["token"],
                                "capture_sha256": report["capture_sha256"]})
            self.baseline.update(status="passed")
        except Exception as exc:
            self.baseline.update(infrastructure_failure=True, reason=str(exc),
                                 failure_category="timeout" if isinstance(exc, TimeoutError) else "infrastructure_failure")
            raise
        finally:
            _write_json(directory / "metadata.json", self.baseline)

    def _backend(self, frozen, directory, mode, calls, references, remaining):
        project = project_root(frozen)
        visible = self.workspace / project.relative_to(frozen)
        name = "build_" + mode
        build = directory / name
        (project / name).mkdir(mode=0o700)
        build.mkdir(mode=0o700)
        config = {"toolchain": self.tools, "project": str(visible), "build": str(visible / name),
                  "data": str(self.data), "backend": mode, "jobs": self.jobs, "action": "build"}
        document = directory / (mode + "-input.json")
        capture = directory / (mode + "-cells.jsonl")

        def launch(run):
            remaining()
            output = directory / (mode + ("-output" if run else "-build-output"))
            output.mkdir(mode=0o700)
            _write_json(document, config)
            command, env = self.environment.holdout_launch(frozen, visible / name, build, output,
                self.observer, document, self.scratch, holdout.WORKER, readonly_build=run, role="public")
            env.update(CMAKE_EXPORT_COMPILE_COMMANDS="ON", FASTCALO_CAPTURE_CALLS=",".join(map(str, calls)),
                       FASTCALO_CUDA_RUNTIME=self.tools["cuda_runtime"])
            log = directory / (mode + (".log" if run else "-build.log"))
            return self._execute(command, env, log, remaining)

        stage = "build"
        try:
            if code := launch(False):
                raise ValueError(f"{mode} clean build exited with status {code}")
            artifacts = holdout.build_artifacts(build)
            nonce = secrets.token_hex(16)
            config.update(action="run", configure=False, controls={"first_event": 0, "seed": 42},
                          observer="/run/holdout-observer.so", capture="/run/holdout-output/capture.jsonl", token=nonce)
            stage = "execution"
            code = launch(True)
            stage = "capture"
            try:
                data = holdout.capture_bytes(directory / (mode + "-output/capture.jsonl"))
            except (OSError, ValueError) as exc:
                # Still record the process exit and per-call missing observations.
                (directory / (mode + "-capture-error.txt")).write_text(str(exc))
            else:
                capture.write_bytes(data)
            report = checks.check_public_calls(references, capture, mode, nonce, code, 0, calls)
            if artifacts != holdout.build_artifacts(build):
                raise ValueError("Build artifacts changed during public validation")
            report["build_artifacts_sha256"] = holdout.tree_digest(artifacts)
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            if self.cleanup.get("status") == "failed":
                raise
            report = {"backend": mode, "kind": "fastcalo_cell_energy", "failure_stage": stage,
                      "execution_started": stage == "capture", "errors": [str(exc)], "reason": str(exc),
                      "status": "failed" if stage == "capture" else "not_run"}
        report["build_configuration"] = checks.build_configuration(build)
        checks.classify_failure(report, report.get("calls", ()))
        _write_json(directory / (mode + "-comparison.json"), report)
        return report

    def run(self, spec, attempt, *, trigger, deadline):
        started = time.monotonic()
        directory = attempt / "validation"
        artifacts = directory / "fastcalo.managed"
        artifacts.mkdir(mode=0o700, parents=True)
        stdout, stderr = directory / "stdout.txt", directory / "stderr.txt"
        result = dict(describe_validation(spec), status="failed", exit_code=None,
                      stdout_file=str(stdout), stderr_file=str(stderr))
        if trigger:
            result["trigger"] = trigger
        remaining = _budget(deadline, spec.timeout_seconds)
        self.cleanup = {}
        reports = {}
        try:
            result["effective_timeout_seconds"] = remaining()
            if self.baseline["status"] != "passed":
                raise ValueError("Missing CUDA baseline")
            candidate = result["candidate"] = freeze_candidate(self.workspace, attempt, remaining)
            frozen = Path(candidate["source"])
            references = (artifacts / "reference.json", artifacts / "reference-call2.json")
            for source, dest in zip(REFERENCES, references):
                _copy_files(source, dest)
            frozen_reference = spec.env.get("AGENT_HARNESS_RESULT_REFERENCE_FILE")
            if frozen_reference and holdout.digest_file(frozen_reference) != holdout.digest_file(references[0]):
                raise ValueError("Frozen state-capture reference differs from the trusted public input")
            if self.identity != self._identity(remaining):
                result["infrastructure_failure"] = True
                raise ValueError("FastCalo inputs changed since CUDA preflight")
            for mode in ("cuda", "omp"):
                reports[mode] = self._backend(frozen, artifacts, mode, spec.fidelity_calls, references, remaining)
            for root in (self.workspace, frozen):
                rows = holdout.source_files(project_root(root), check=remaining)
                if holdout.tree_digest(rows) != candidate["source_tree_sha256"]:
                    raise ValueError("Submission changed during public validation")
            if self.identity != self._identity(remaining):
                result["infrastructure_failure"] = True
                raise ValueError("FastCalo inputs changed during public validation")
            remaining()
            passed = all(row["status"] == "passed" for row in reports.values())
            result.update(status="passed" if passed else "failed", exit_code=0 if passed else 1)
        except RunTimeout:
            result.update(status="timeout", timeout_scope="run", reason=RUN_TIMEOUT_REASON)
        except TimeoutError as exc:
            result.update(status="timeout", error=str(exc))
        except KeyboardInterrupt:
            result.update(status="interrupted", error="Public validation interrupted")
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            result.update(status="failed", error=str(exc))
        if self.cleanup:
            result["process_cleanup"] = self.cleanup
        failed_stage = "validation" if reports else "preparation"
        for mode in ("cuda", "omp"):
            reason = result.get("error") or result.get("reason") or "Validation did not complete"
            reports.setdefault(mode, {"backend": mode, "status": "not_run", "execution_started": False,
                "failure_stage": failed_stage, "reason": reason,
                "infrastructure_failure": result.get("infrastructure_failure", False), "errors": [reason]})
            if reports[mode]["status"] == "not_run" and result["status"] == "timeout":
                reports[mode]["failure_category"] = "timeout"
            elif "failure_category" not in reports[mode]:
                checks.classify_failure(reports[mode])
        numerical = {"schema_version": 1, "kind": "fastcalo_cell_energy", "backends": reports,
                     "status": result["status"], "artifacts_directory": str(artifacts),
                     "fidelity_calls": spec.fidelity_calls, "candidate": result.get("candidate")}
        path = directory / "fastcalo-result.json"
        checks.classify_failure(numerical, reports.values())
        _write_json(path, numerical)
        result.update(numerical_validation=numerical, numerical_validation_file=str(path))
        stdout.write_text("\n".join(f"{mode} {row['status']}" for mode, row in reports.items()) + "\n")
        with stderr.open("w") as log:
            for mode, row in reports.items():
                if row["status"] != "passed":
                    print(*row["errors"], sep="\n", file=log)
                    for suffix in (".log", "-build.log"):
                        path = artifacts / (mode + suffix)
                        if path.exists():
                            print(_tail(path), file=log)
                            break
        result.update(duration_seconds=round(time.monotonic() - started, 3))
        return finish_validation(spec, directory, result, {})
