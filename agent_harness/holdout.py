"""One private FastCalo event, evaluated only after the agent loop finishes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import time
from uuid import uuid4

from .config import deep_merge, resolve_agent
from .fidelity import call_numbers, fidelity_results
from .fastcalo_sources import project_root, source_entries
from .fastcalo_validation import execution_stage
from .experiment_environment import ExperimentEnvironment, _copy_files, _managed_path, _private_directory, _write_json
from .holdout_numerical import MAX_CAPTURE, compare_all, read_all
from .processes import _linux_process, _matches, track_process
from .run_deadline import RUN_TIMEOUT_REASON, RunDeadline, RunTimeout
from .validation import _stop_process_group


ROOT = Path(__file__).resolve().parent.parent
PRIVATE_ROOT = ROOT / ".agent-harness/private_benchmarks"
WORKER = ROOT / "configs/validation/fastcalo_holdout_worker.py"
OBSERVER = ROOT / "configs/validation/fastcalo_holdout_capture.cxx"


def digest_file(path, *, check=None):
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    digest = hashlib.sha256()
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Benchmark input is not a regular file")
        while chunk := stream.read(1024 * 1024):
            if check:
                check()
            digest.update(chunk)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("Benchmark input changed while hashing")
    return digest.hexdigest()


def capture_bytes(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_CAPTURE:
            raise ValueError("Missing, nonregular, or oversized benchmark capture")
        raw = stream.read(MAX_CAPTURE + 1)
        if len(raw) > MAX_CAPTURE:
            raise ValueError("Oversized benchmark capture")
        return raw


def source_files(root, destination=None, *, check=None):
    """Freeze all project inputs, excluding generated build trees and VCS state."""
    root = Path(root)
    rows = []
    for relative, size, problem in source_entries(root):
        if check:
            check()
        if problem:
            if problem == "directory symlink":
                raise ValueError(f"Benchmark source directories must not contain symlinks: {relative!r}")
            raise ValueError(f"Benchmark sources require independent regular files: {relative!r} ({problem})")
        path = root / relative
        digest = digest_file(path, check=check)
        if destination is not None:
            target = Path(destination) / relative
            _copy_files(path, target)
            if digest_file(target, check=check) != digest:
                raise ValueError(f"Benchmark source changed during freezing: {relative!r}")
        rows.append({"path": relative, "size": size, "sha256": digest})
    return rows


def data_files(root, *, check=None):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Benchmark data directory is unavailable")
    rows = []
    def error(exc):
        raise exc
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=error):
        if check:
            check()
        dirs[:] = sorted(n for n in dirs if n not in {".git", "__pycache__"})
        for name in list(dirs):
            path = Path(directory) / name
            if path.is_symlink():
                target = path.resolve(strict=True)
                if not target.is_relative_to(root):
                    raise ValueError("Benchmark data alias escapes the input dataset")
                rows.append({"path": path.relative_to(root).as_posix(), "symlink": target.relative_to(root).as_posix()})
                dirs.remove(name)
        for name in sorted(files):
            path = Path(directory) / name
            if path.is_symlink():
                target = path.resolve(strict=True)
                if not target.is_relative_to(root):
                    raise ValueError("Benchmark data alias escapes the input dataset")
                rows.append({"path": path.relative_to(root).as_posix(), "symlink": target.relative_to(root).as_posix(),
                             "sha256": digest_file(target, check=check)})
            else:
                rows.append({"path": path.relative_to(root).as_posix(), "sha256": digest_file(path, check=check)})
    if not rows:
        raise ValueError("Benchmark input dataset is empty")
    return sorted(rows, key=lambda row: row['path'])


def tree_digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_artifacts(build):
    binaries = list(build.glob("*/bin/runTFCSSimulation"))
    if len(binaries) != 1:
        raise ValueError("Missing or ambiguous submitted executable")
    paths = binaries + sorted(build.glob("*/lib/*.so*"))
    rows = []
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(build):
            raise ValueError("Built artifact escapes the dedicated build tree")
        _managed_path(build, resolved)
        rows.append({"path": path.relative_to(build).as_posix(),
                     "target": resolved.relative_to(build).as_posix(), "sha256": digest_file(resolved)})
    return rows


def resolve_holdout(config, exp):
    settings = {"enabled": False, "suite_id": "fastcalo-private-v1", "agent_feedback": "none",
                "timeout_seconds": 1800, "fidelity_calls": [1, 2]}
    for owner in (config.get("defaults") or {}, resolve_agent(config, exp), exp):
        value = owner.get("holdout_validation", {})
        if not isinstance(value, dict) or set(value) - set(settings):
            raise ValueError("holdout_validation supports only enabled, suite_id, agent_feedback, timeout_seconds, fidelity_calls")
        settings = deep_merge(settings, value)
    if type(settings["enabled"]) is not bool:
        raise ValueError("holdout_validation.enabled must be a boolean")
    settings["fidelity_calls"] = call_numbers(settings["fidelity_calls"], "holdout_validation")
    if not settings["fidelity_calls"]:
        settings["enabled"] = False
    if not isinstance(settings["suite_id"], str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", settings["suite_id"]):
        raise ValueError("Invalid holdout_validation.suite_id")
    if settings["agent_feedback"] != "none":
        raise ValueError("Private benchmark feedback must be none")
    if type(settings["timeout_seconds"]) is not int or settings["timeout_seconds"] < 1:
        raise ValueError("holdout_validation.timeout_seconds must be a positive integer")
    return settings


def _private_file(root, relative, sha=None, limit=MAX_CAPTURE):
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Invalid private benchmark artifact path")
    path = root / relative
    _managed_path(root, path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > limit:
        raise ValueError("Private benchmark artifact must be an owned private regular file")
    if sha is not None and digest_file(path) != sha:
        raise ValueError("Private benchmark artifact SHA256 mismatch")
    return path


OBSERVER_FIELDS = {"observer_file", "observer_sha256", "observer_source_sha256",
                   "device_probe_file", "device_probe_sha256"}


def load_suite(suite, *, current_observer=True, check=None):
    """Verify the frozen case and optionally select its revalidated observer."""
    for path in (PRIVATE_ROOT.parent, PRIVATE_ROOT, suite):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Private benchmark directories must be owned, private, and not symlinks")
    path = _private_file(suite, "manifest.json", limit=1024 * 1024)
    raw = path.read_bytes()
    manifest_sha = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    if (manifest.get("schema_version") != 1 or manifest.get("kind") != "fastcalo_private_suite"
            or manifest.get("status") != "ready" or manifest.get("suite_id") != suite.name
            or not isinstance(manifest.get("cases"), list) or len(manifest["cases"]) != 1
            or manifest.get("absolute_tolerance") != 0.01):
        raise ValueError("Private benchmark is not a prepared single-event suite")
    case = manifest["cases"][0]
    controls = case.get("controls")
    if (not isinstance(controls, dict) or set(controls) != {"first_event", "seed", "n_events"}
            or type(controls["first_event"]) is not int or controls["first_event"] < 1
            or type(controls["seed"]) is not int or not 0 < controls["seed"] < 2**31
            or controls["seed"] == 42 or type(controls["n_events"]) is not int or controls["n_events"] != 1):
        raise ValueError("Private suite requires one nonzero event and a private non-42 seed")
    expected_path = _private_file(suite, case["capture_file"], case["capture_sha256"])
    expected = capture_bytes(expected_path)
    read_all(expected, "cuda")
    _private_file(suite, manifest["observer_file"], manifest["observer_sha256"])
    revision_sha = None
    source_sha = digest_file(OBSERVER)
    if current_observer and manifest["observer_source_sha256"] != source_sha:
        # An observer update can replace only the instrument and its device proof.
        # The original manifest still owns the private case and every reference.
        try:
            revision = _private_file(suite, f"observer-{source_sha}.json", limit=8192)
        except FileNotFoundError as exc:
            raise ValueError("Observer changed. Run holdout prepare --refresh-observer for this suite") from exc
        raw = revision.read_bytes()
        revision_sha = hashlib.sha256(raw).hexdigest()
        update = json.loads(raw)
        if (not isinstance(update, dict) or set(update) != OBSERVER_FIELDS | {"suite_manifest_sha256"}
                or not all(isinstance(v, str) and v for v in update.values())
                or update["suite_manifest_sha256"] != manifest_sha or update["observer_source_sha256"] != source_sha):
            raise ValueError("Observer revision does not match the frozen suite and current source")
        manifest.update({key: update[key] for key in OBSERVER_FIELDS})
        _private_file(suite, manifest["observer_file"], manifest["observer_sha256"])
    probe = _private_file(suite, manifest["device_probe_file"], manifest["device_probe_sha256"])
    proof = json.loads(probe.read_text().splitlines()[-1])
    ompt = (proof.get("ompt_initialized") is True and proof.get("ompt_target_submits", 0) > 0 and proof.get("ompt_device_mask", 0) > 0)
    runtime = proof.get("runtime_target_submits", 0) > 0 and proof.get("runtime_device_mask", 0) > 0
    if manifest.get("stability_runs") != 3 or not (ompt or runtime):
        raise ValueError("Private suite lacks validated reference repeatability or OpenMP device evidence")
    from .holdout_prepare import check_cuda
    if check:
        check()
    if check_cuda() != manifest["gpu_identity"]:
        raise ValueError("CUDA device/driver differs from the reference preparation environment")
    if manifest.get("worker_sha256") != digest_file(WORKER):
        raise ValueError("Benchmark producer changed; prepare a new private suite")
    if data_files(manifest["data_directory"], check=check) != manifest["data_files"]:
        raise ValueError("Benchmark input dataset differs from the frozen reference")
    for name, digest in manifest["toolchain_sha256"].items():
        if digest_file(Path(manifest["toolchain"][name]).resolve(), check=check) != digest:
            raise ValueError("Benchmark toolchain differs from the reference build")
    return manifest, expected, manifest_sha, revision_sha


class HoldoutValidation:
    def __init__(self, settings, workspace, environment):
        self.settings = settings
        self.fidelity_calls = settings.get("fidelity_calls", [1, 2])
        self.workspace = Path(workspace)
        self.environment = environment
        self.suite = PRIVATE_ROOT / settings["suite_id"]
        self.manifest = None
        self.manifest_sha = None
        self.revision_sha = None
        self.expected = None
        self.environment.protected_paths.append(PRIVATE_ROOT)

    def planned(self):
        return {"schema_version": 1, "suite_id": self.settings["suite_id"], "status": "planned",
                "fidelity_calls": self.fidelity_calls,
                "case_count": 1, "events_per_case": 1, "agent_feedback": "none",
                "stage": "after_final_attempt", "maximum_absolute_error": None, "coverage": "unavailable"}

    def preflight(self, *, deadline: RunDeadline | None = None):
        if not self.environment.settings["gpu_devices"]:
            raise ValueError("Private benchmark requires explicit GPU devices in the strict environment")
        self.manifest, self.expected, self.manifest_sha, self.revision_sha = load_suite(
            self.suite, check=deadline.check if deadline else None)
        if max(self.fidelity_calls) > len(read_all(self.expected, "cuda")):
            raise ValueError("The frozen suite lacks a selected private fidelity call")

    def run(self, run_dir, *, deadline: RunDeadline | None = None, candidate_sha256=None):
        result = {**self.planned(), "status": "failed", "errors": [], "exit_code": None,
                  "execution_started": False}
        phase = "preparation"
        started = time.monotonic()
        limit = self.settings["timeout_seconds"]
        run_limited = deadline is not None and deadline.expires_at <= started + limit
        expires = deadline.expires_at if run_limited else started + limit
        result.update(timeout_seconds=limit, effective_timeout_seconds=max(0.0, expires - started))

        def remaining():
            seconds = expires - time.monotonic()
            if seconds <= 0:
                if run_limited:
                    raise RunTimeout()
                raise TimeoutError(f"Private benchmark timed out after {limit} seconds")
            return seconds

        directory = Path(run_dir) / "validation/holdout"
        try:
            remaining()
            if self.manifest is None or digest_file(self.suite / "manifest.json") != self.manifest_sha:
                raise ValueError("Private suite was not prepared or changed after preflight")
            case = self.manifest["cases"][0]
            _private_file(self.suite, case["capture_file"], case["capture_sha256"])
            if digest_file(WORKER) != self.manifest["worker_sha256"] or digest_file(OBSERVER) != self.manifest["observer_source_sha256"]:
                raise ValueError("Benchmark producer changed after preflight")
            source_sha = self.manifest["observer_source_sha256"]
            if self.revision_sha:
                _private_file(self.suite, f"observer-{source_sha}.json", self.revision_sha, limit=8192)
            result.update(suite_manifest_sha256=self.manifest_sha, observer_revision_sha256=self.revision_sha,
                          observer_source_sha256=source_sha, observer_sha256=self.manifest["observer_sha256"])
            for identity in self.environment.processes:
                if _matches(_linux_process(identity["pid"]), identity, os.getuid()):
                    raise ValueError("Experiment processes must stop before private evaluation")
            directory.mkdir(mode=0o700, parents=True)
            phase = "source_freeze"
            remaining()
            project = project_root(self.workspace)
            frozen = directory / "source"
            frozen_project = frozen / project.relative_to(self.workspace)
            frozen_project.mkdir(mode=0o700, parents=True)
            rows = source_files(project, frozen_project, check=remaining)
            if rows != source_files(project, check=remaining):
                raise ValueError("Submission changed during freezing")
            if candidate_sha256 is not None and tree_digest(rows) != candidate_sha256:
                raise ValueError("Submission changed since public validation")
            _write_json(directory / "source-manifest.json", {"schema_version": 1, "files": rows,
                        "tree_sha256": tree_digest(rows)})
            phase = "build"
            remaining()
            # A mountpoint must exist before its readonly parent is mounted.
            (frozen_project / "build_holdout").mkdir(mode=0o700)
            build, output = directory / "build", directory / "observed"
            build.mkdir(mode=0o700); output.mkdir(mode=0o700)
            scratch = self.environment.storage / ("holdout-" + uuid4().hex)
            scratch.mkdir(mode=0o700)
            observer = scratch / "observer.so"
            _copy_files(_private_file(self.suite, self.manifest["observer_file"]), observer)
            if digest_file(observer) != self.manifest["observer_sha256"]:
                raise ValueError("Frozen observer changed")
            visible_build = project / "build_holdout"
            config = {"toolchain": self.manifest["toolchain"], "project": str(project),
                      "build": str(visible_build), "data": self.manifest["data_directory"],
                      "backend": "omp", "jobs": 4, "action": "build"}
            document = scratch / "input.json"
            _write_json(document, config)
            build_output = directory / "build-output"
            build_output.mkdir(mode=0o700)
            def execute(command, env, label):
                with (directory / f"{label}-stdout.txt").open("wb") as out, (directory / f"{label}-stderr.txt").open("wb") as err:
                    remaining()
                    proc = subprocess.Popen(command, cwd=self.workspace, env=env, stdin=subprocess.DEVNULL,
                                            stdout=out, stderr=err, start_new_session=True, close_fds=True)
                    try:
                        if label == "run":
                            result["execution_started"] = True
                        track_process(proc); self.environment.track(proc)
                        return proc.wait(timeout=remaining())
                    except subprocess.TimeoutExpired:
                        if run_limited:
                            raise RunTimeout() from None
                        raise TimeoutError(f"Private benchmark timed out after {limit} seconds") from None
                    finally:
                        try:
                            _stop_process_group(proc)
                        except OSError:
                            result["process_cleanup"] = {"status": "failed"}
                            raise
                        else:
                            result["process_cleanup"] = {"status": "completed"}
            # The build document contains no event index, seed, nonce or targets.
            command, env = self.environment.holdout_launch(frozen, visible_build, build, build_output, observer,
                                                           document, scratch, WORKER)
            if execute(command, env, "build") != 0:
                raise ValueError("Submitted build failed; see the final private build logs")
            remaining()
            artifacts = build_artifacts(build)
            _write_json(directory / "build-artifacts.json", {"files": artifacts, "tree_sha256": tree_digest(artifacts)})
            phase = "execution"
            remaining()
            nonce = secrets.token_hex(16)
            config.update(action="run", configure=False, controls=self.manifest["cases"][0]["controls"],
                          observer="/run/holdout-observer.so", capture="/run/holdout-output/capture.jsonl", token=nonce)
            _write_json(document, config)
            command, env = self.environment.holdout_launch(frozen, visible_build, build, output, observer,
                                                           document, scratch, WORKER, readonly_build=True)
            result["exit_code"] = execute(command, env, "run")
            remaining()
            if result["exit_code"] == 0:
                phase = "capture"
            else:
                phase = execution_stage(directory / "run-stderr.txt", directory / "run-stdout.txt")
            result["execution_status"] = "passed" if result["exit_code"] == 0 else "failed"
            _managed_path(output, output / "capture.jsonl")
            capture = output / "capture.jsonl"
            if capture.stat().st_size > MAX_CAPTURE:
                raise ValueError("Oversized private observation")
            observed = capture_bytes(capture)
            execution_failure = phase
            phase = "comparison"
            remaining()
            comparison = compare_all(self.expected, observed, token=nonce,
                                     process_exit=result["exit_code"], fidelity_calls=self.fidelity_calls,
                                     execution_stage=execution_failure)
            phase = "integrity"
            remaining()
            if rows != source_files(project, check=remaining) or rows != source_files(frozen_project, check=remaining):
                raise ValueError("Submission changed during private evaluation")
            if artifacts != build_artifacts(build):
                raise ValueError("Submitted binary or libraries changed during private evaluation")
            if data_files(self.manifest["data_directory"], check=remaining) != self.manifest["data_files"]:
                raise ValueError("Benchmark inputs changed during private evaluation")
            remaining()
            _write_json(directory / "comparison.json", comparison)
            # Detailed differences stay in the controller's comparison file.
            result["calls"] = [{k: v for k, v in row.items()
                               if k not in ("missing_cell_ids", "unexpected_cell_ids", "energy_mismatches")}
                               for row in comparison["calls"]]
            result.update({key: comparison[key] for key in ("status", "maximum_absolute_error", "absolute_tolerance",
                          "coverage", "expected_cells", "actual_cells", "expected_calls", "actual_calls",
                          "matched_cells", "missing_cells", "unexpected_cells", "errors",
                          "capture_status", "numerical_status", "execution_status", "offload_status")})
            result.update(reference_sha256=self.manifest["cases"][0]["capture_sha256"],
                          capture_sha256=digest_file(capture), source_tree_sha256=tree_digest(rows))
            result["binary_sha256"] = artifacts[0]["sha256"]
            result["build_artifacts_sha256"] = tree_digest(artifacts)
            result.update(stdout_file=str(directory / "run-stdout.txt"), stderr_file=str(directory / "run-stderr.txt"),
                          comparison_file=str(directory / "comparison.json"))
            if result["exit_code"] != 0:
                phase = execution_failure
            elif comparison["capture_status"] != "complete":
                phase = "capture"
            elif comparison["offload_status"] != "verified":
                phase = "offload"
            elif not result["calls"] or any("error" in row for row in result["calls"]):
                phase = "capture"
            else:
                phase = "comparison"
        except KeyboardInterrupt:
            result.update(status="interrupted", errors=["Private evaluation interrupted"])
        except RunTimeout:
            result.update(status="timeout", timeout_scope="run", reason=RUN_TIMEOUT_REASON,
                          errors=[RUN_TIMEOUT_REASON])
        except TimeoutError as exc:
            result.update(status="timeout", reason=str(exc), errors=[str(exc)])
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            # Neither the exception nor this result is sent to another agent turn.
            result["status"] = "failed"
            result["errors"].append(f"{type(exc).__name__}: {exc}")
            if run_limited and deadline.expired:
                result.update(status="timeout", timeout_scope="run", reason=RUN_TIMEOUT_REASON)
        if result["status"] != "passed":
            result["failure_stage"] = phase
            # Source errors identify submitted paths. Keep private runtime
            # diagnostics and comparison details in the controller's report.
            if phase == "source_freeze":
                result["reason"] = result["errors"][0]
        result["fidelity_tests"] = fidelity_results("private", self.fidelity_calls, result)
        if result["status"] == "passed" and any(
                t["enabled"] and t["status"] != "passed" for t in result["fidelity_tests"].values()):
            result["status"] = "failed"
            result["failure_stage"] = "comparison"
            result["errors"].append("Missing or failed required private fidelity checks")
        result["duration_seconds"] = round(time.monotonic() - started, 3)
        result["report_file"] = str(directory / "metadata.json")
        if directory.is_dir():
            _write_json(directory / "metadata.json", result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare one private CUDA-backed FastCalo event")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Build a separate trusted oracle and freeze one private case")
    prepare.add_argument("--suite-id", default="fastcalo-private-v1")
    prepare.add_argument("--refresh-observer", action="store_true",
                         help="Revalidate a new observer against the same published CUDA case")
    prepare.add_argument("--source", type=Path, default=Path.home() / "FCS-GPU-Cuda")
    prepare.add_argument("--build-config", type=Path, default=Path.home() / "FCS-GPU-Cuda/build")
    prepare.add_argument("--data", type=Path, default=Path.home() / "FastCaloSimInputs")
    prepare.add_argument("--jobs", type=int, default=4)
    prepare.add_argument("--timeout-seconds", type=int, default=1800)
    prepare.add_argument("--ompt-header", type=Path, help="Trusted omp-tools.h if it is outside the LLVM installation")
    evaluate = commands.add_parser("evaluate", help="Evaluate an existing submission once, without agents or workspace reset")
    evaluate.add_argument("--suite-id", default="fastcalo-private-v1")
    evaluate.add_argument("--workspace", type=Path, default=Path.home() / "CodeExp")
    evaluate.add_argument("--read-only-path", action="append", type=Path, default=[])
    evaluate.add_argument("--gpu-device", action="append", default=[])
    evaluate.add_argument("--timeout-seconds", type=int, default=1800)
    evaluate.add_argument("--fidelity-calls", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            settings = resolve_holdout({"agents":{"evaluation":{}}},
                {"agent":"evaluation", "holdout_validation":{"enabled":True,"suite_id":args.suite_id,
                                                               "fidelity_calls":args.fidelity_calls,
                                                               "timeout_seconds":args.timeout_seconds}})
            environment = ExperimentEnvironment({"mode":"strict", "cleanup_previous":False,
                "read_only_paths":[str(p.expanduser().resolve()) for p in args.read_only_path],
                "copy_home_paths":[], "gpu_devices":args.gpu_device, "validation_writable_paths":[]},
                args.workspace.expanduser().resolve())
            private = HoldoutValidation(settings, environment.workspace, environment)
            private.preflight()
            evaluations = private.suite / "evaluations"
            _private_directory(evaluations)
            directory = evaluations / uuid4().hex
            directory.mkdir(mode=0o700)
            environment.bind_run(directory)
            try:
                environment.start()
                result = private.run(directory)
            finally:
                environment.close()
            _write_json(directory / "evaluation.json", result)
            print(json.dumps({key:result.get(key) for key in
                              ("suite_id","status","case_count","events_per_case","maximum_absolute_error",
                               "execution_started","failure_stage","reason","fidelity_tests","report_file")}))
            return 0 if result["status"] == "passed" else 1
        from .holdout_prepare import prepare_suite
        result = prepare_suite(args)
        print(json.dumps(result))
        return 0
    except KeyboardInterrupt:
        print(f"Private benchmark {args.command} interrupted")
        return 130
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        # Detailed build/simulation logs stay in the private preparation directory.
        print(f"Private benchmark {args.command} failed: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
