"""Resolve and run an independent, explicitly configured task validator."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .config import resolve_args, resolve_path
from .fastcalo_validation import classify_failure
from .fidelity import call_numbers, fidelity_results
from .launch import describe_launch, redact_configuration
from .processes import ownership_environment, track_process
from .run_deadline import RUN_TIMEOUT_REASON, RunDeadline, RunTimeout
from .numerical_summary import attach_validation_summary


DEFAULT_SIMULATION_TIMEOUT = 300


class SimulationTimeout(TimeoutError):
    """One simulation exhausted its allowance while the stage still has time."""


@dataclass
class ValidationSpec:
    command: list[str]
    cwd: Path
    env: dict[str, str]
    timeout_seconds: int
    execution_environment: object | None = None
    fastcalo_toolchain: Path | None = None
    simulation_timeout_seconds: int = DEFAULT_SIMULATION_TIMEOUT

    @property
    def fidelity_calls(self):
        value = self.env.get("AGENT_HARNESS_PUBLIC_CALLS")
        return [int(n) for n in value.split(",")] if value else []


def resolve_validation(exp: dict, base: Path, default_cwd: Path) -> ValidationSpec | None:
    """Check a validator configuration without creating paths or running it."""
    if "validation" not in exp:
        return None
    value = exp["validation"]
    if not isinstance(value, dict):
        raise ValueError("validation must be an object")
    unknown = set(value) - {"command", "cwd", "env", "timeout_seconds", "fidelity_calls", "fastcalo_toolchain",
                            "simulation_timeout_seconds"}
    if unknown:
        raise ValueError("Unknown validation fields: " + ", ".join(sorted(map(str, unknown))))
    command = value.get("command")
    profile = None
    if "fastcalo_toolchain" in value:
        profile = value["fastcalo_toolchain"]
        if not isinstance(profile, str) or not profile.strip() or any(k in value for k in ("command", "env", "cwd")):
            raise ValueError("validation.fastcalo_toolchain requires a path and provides its own command, env and cwd")
        profile = resolve_path(profile, base)
        worker = Path(__file__).resolve().parents[1] / "configs/validation/fastcalo_holdout_worker.py"
        command = ["/usr/bin/python3", "-I", str(worker), "/run/holdout-input.json"]
    if (not isinstance(command, list) or not command
            or not all(isinstance(arg, str) and "\0" not in arg for arg in command)
            or not command[0].strip()):
        raise ValueError("validation.command must be a nonempty argv list of strings")
    cwd = value.get("cwd")
    if "cwd" in value and (not isinstance(cwd, str) or not cwd.strip() or "\0" in cwd):
        raise ValueError("validation.cwd must be a nonempty path string")
    timeout = value.get("timeout_seconds", 900)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
        raise ValueError("validation.timeout_seconds must be a positive integer")
    simulation = value.get("simulation_timeout_seconds", DEFAULT_SIMULATION_TIMEOUT)
    if type(simulation) is not int or simulation < 1:
        raise ValueError("validation.simulation_timeout_seconds must be a positive integer")
    if "simulation_timeout_seconds" in value and not profile:
        raise ValueError("validation.simulation_timeout_seconds requires fastcalo_toolchain")
    configured_env = value.get("env", {})
    if not isinstance(configured_env, dict):
        raise ValueError("validation.env must be an object")
    env = {}
    for name, item in configured_env.items():
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
            raise ValueError("validation.env names must be valid environment variable names")
        if not isinstance(item, (str, int, float, bool)) or "\0" in str(item):
            raise ValueError("validation.env values must be non-null scalar values")
        env[name] = str(item)
    command = resolve_args(command, base)
    fastcalo = profile is not None or any(Path(arg).name == "fastcalo.sh" for arg in command)
    if "AGENT_HARNESS_PUBLIC_CALLS" in env:
        raise ValueError("Set validation.fidelity_calls instead of AGENT_HARNESS_PUBLIC_CALLS")
    if "fidelity_calls" in value and not fastcalo:
        raise ValueError("validation.fidelity_calls requires fastcalo.sh or fastcalo_toolchain")
    if fastcalo:
        calls = call_numbers(value.get("fidelity_calls", [1, 2]), "validation")
        if not calls:
            return None
        env["AGENT_HARNESS_PUBLIC_CALLS"] = ",".join(map(str, calls))
    return ValidationSpec(command=command,
                          cwd=resolve_path(cwd, base) if cwd is not None else Path(default_cwd).resolve(),
                          env=env, timeout_seconds=timeout, fastcalo_toolchain=profile,
                          simulation_timeout_seconds=simulation)


def validation_protected_paths(spec: ValidationSpec) -> list[Path]:
    """Identify explicitly named validator inputs that sandbox reset must preserve."""
    paths = set()
    if spec.fastcalo_toolchain:
        paths.add(spec.fastcalo_toolchain)
    script_suffixes = {".sh", ".bash", ".py", ".pl", ".rb", ".js", ".mjs", ".cjs"}
    for index, arg in enumerate(spec.command):
        value = arg.split("=", 1)[1] if arg.startswith("-") and "=" in arg else arg
        path = Path(value)
        if (path.is_absolute() and not path.is_dir()
                and (index == 0 or path.is_file() or path.suffix.lower() in script_suffixes)):
            paths.add(path.resolve())
    return sorted(paths)


def _environment(spec: ValidationSpec) -> dict[str, str]:
    env = os.environ.copy()
    env.update(spec.env)
    env.update(ownership_environment())
    return env


def _description(spec: ValidationSpec, env: dict[str, str], extra_overrides: dict | None = None,
                 *, command: list[str] | None = None) -> dict:
    return {"status": "planned", "cwd": str(spec.cwd), "timeout_seconds": spec.timeout_seconds,
            **describe_launch(command or spec.command, spec.cwd, Path(os.devnull), stdin_prompt=False,
                              prompt_arg_index=None, environment=env,
                              overrides=dict(sorted({**spec.env, **ownership_environment(), **(extra_overrides or {})}.items())), unset=[])}


def describe_validation(spec: ValidationSpec) -> dict:
    """Describe a planned validator without touching its working directory or logs."""
    if spec.fastcalo_toolchain:
        return {"status": "planned", "mode": "managed_fastcalo", "timeout_seconds": spec.timeout_seconds,
                "simulation_timeout_seconds": spec.simulation_timeout_seconds,
                "fastcalo_toolchain": str(spec.fastcalo_toolchain), "fidelity_calls": spec.fidelity_calls,
                "argv_redacted": spec.command, "cwd": str(spec.cwd), "clean_builds": True}
    env = _environment(spec)
    isolation = spec.execution_environment
    if isolation is None:
        return _description(spec, env)
    directory = isolation.run_dir / "validation"
    command, env = isolation.validation_launch(spec, directory, env, planning=True)
    result = _description(spec, env, {**isolation.child_environment({}),
                                     "AGENT_HARNESS_VALIDATION_DIR": str(directory)}, command=command)
    result["experiment_environment"] = isolation.describe()
    return result


def _stop_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    # A child can ignore SIGTERM even after its parent has exited.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def wait_for_worker(proc, environment, remaining, report, label, *, simulation_limit=None):
    """Track and reap a managed FastCalo worker, including on timeout or interruption."""
    started = time.monotonic()
    phase = report.setdefault("phases", {})[label] = {}
    try:
        track_process(proc)
        if environment is not None:
            environment.track(proc)
        budget = remaining()
        limited = simulation_limit is not None and simulation_limit < budget
        timeout = simulation_limit if limited else budget
        phase["effective_timeout_seconds"] = timeout
        try:
            phase["exit_code"] = proc.wait(timeout=timeout)
            return phase["exit_code"]
        except subprocess.TimeoutExpired:
            phase["timed_out"] = True
            remaining()  # Preserve the outer run/stage timeout when it expired first.
            if limited:
                raise SimulationTimeout(f"{label} timed out after {timeout} seconds") from None
            raise TimeoutError(f"{label} exceeded the remaining validation budget") from None
    finally:
        cleanup = time.monotonic()
        phase["duration_seconds"] = round(cleanup - started, 3)
        try:
            _stop_process_group(proc)
        except OSError as exc:
            report["process_cleanup"] = {"status": "failed", "error": str(exc)}
            raise
        else:
            report["process_cleanup"] = {"status": "completed"}
        finally:
            phase["cleanup_seconds"] = round(time.monotonic() - cleanup, 3)


def _public_preparation_errors(result: dict) -> None:
    """Stop retries only if every outstanding public check is blocked by infrastructure."""
    report = result.get("numerical_validation") or {}
    backends = report.get("backends")
    if not isinstance(backends, dict) or result["status"] != "failed":
        return
    messages = {}
    infrastructure_only = True
    for key, name in (("cuda", "CUDA"), ("omp", "OpenMP")):
        backend = backends.get(key)
        if not isinstance(backend, dict):
            infrastructure_only = False
            continue
        statuses = {row["backends"][key]["status"] for row in result["fidelity_tests"].values()
                    if row["enabled"]}
        if statuses == {"passed"} and backend.get("status") == "passed":
            continue
        if statuses != {"not_run"}:
            infrastructure_only = False
            continue
        stage = str(backend.get("failure_stage") or "preparation").replace("_", " ")
        reason = backend.get("reason") or "simulation did not start"
        messages.setdefault(f"{stage}: {reason}", []).append(name)
        if backend.get("infrastructure_failure") is not True:
            infrastructure_only = False
    if messages:
        error = " | ".join(f"{' and '.join(names)} {message}" for message, names in messages.items())
        result.update(error=error, infrastructure_failure=infrastructure_only)


def run_validation(spec: ValidationSpec, attempt_dir: Path, *, trigger: str | None = None,
                   deadline: RunDeadline | None = None) -> dict:
    """Run one validator with separate logs, without reading an agent's output."""
    if spec.fastcalo_toolchain:
        raise ValueError("Managed FastCalo requires a successful pre-agent baseline")
    directory = (Path(attempt_dir) / "validation").resolve()
    extra = {"AGENT_HARNESS_VALIDATION_DIR": str(directory)}
    env = {**_environment(spec), **extra}
    result = _description(spec, env, extra)
    if trigger is not None:
        result["trigger"] = trigger
    stdout_file = directory / "stdout.txt"
    stderr_file = directory / "stderr.txt"
    result.update(stdout_file=str(stdout_file), stderr_file=str(stderr_file), exit_code=None)
    started = time.monotonic()
    proc = None

    def cleanup():
        if proc is None or "process_cleanup" in result:
            return
        before = time.monotonic()
        try:
            _stop_process_group(proc)
        except OSError as exc:
            result["process_cleanup"] = {"status": "failed", "error": redact_configuration(str(exc), env)}
            if result["status"] == "passed":
                result.update(status="failed", error="Validator process cleanup failed")
        else:
            result["process_cleanup"] = {"status": "completed"}
        result["process_cleanup"]["duration_seconds"] = round(time.monotonic() - before, 3)

    try:
        if deadline:
            deadline.check()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        (directory / "fastcalo-result.json").unlink(missing_ok=True)
        command = spec.command
        isolation = spec.execution_environment
        if isolation is not None:
            command, env = isolation.validation_launch(spec, directory, env, deadline=deadline)
            result.update(_description(spec, env, {**extra, **isolation.child_environment({})}, command=command))
            result["experiment_environment"] = isolation.describe()
            if trigger is not None:
                result["trigger"] = trigger
        with stdout_file.open("wb") as stdout, stderr_file.open("wb") as stderr:
            if deadline:
                deadline.check()
            proc = subprocess.Popen(command, cwd=spec.cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stdout, stderr=stderr, start_new_session=True, close_fds=True)
            track_process(proc)
            if isolation is not None:
                isolation.track(proc)
            remaining = deadline.check() if deadline else float("inf")
            timeout = min(spec.timeout_seconds, remaining)
            result["effective_timeout_seconds"] = timeout
            try:
                code = proc.wait(timeout=timeout)
                result["status"] = "passed" if code == 0 else "failed"
                if isolation is not None or env.get("AGENT_HARNESS_STATE_CAPTURE") == "1":
                    cleanup()
            except subprocess.TimeoutExpired:
                if remaining <= spec.timeout_seconds:
                    raise RunTimeout() from None
                result.update(status="timeout", error=f"Validation timed out after {spec.timeout_seconds} seconds")
                cleanup()
    except RunTimeout:
        result.update(status="timeout" if proc is not None else "not_run",
                      timeout_scope="run", reason=RUN_TIMEOUT_REASON)
        cleanup()
    except KeyboardInterrupt:
        result.update(status="interrupted", error="Validation interrupted")
        cleanup()
    except (OSError, ValueError) as exc:
        error = redact_configuration({"error": f"{type(exc).__name__}: {exc}"}, env)["error"]
        result.update(status="launch_error", error=error)
        cleanup()
    result.update(exit_code=proc.returncode if proc is not None else None,
                  duration_seconds=round(time.monotonic() - started, 3))
    numerical_file = directory / "fastcalo-result.json"
    if numerical_file.is_file():
        try:
            numerical = json.loads(numerical_file.read_text(encoding="utf-8"))
            if isinstance(numerical, dict) and numerical.get("kind") == "fastcalo_cell_energy":
                result.update(numerical_validation=numerical, numerical_validation_file=str(numerical_file))
        except (OSError, ValueError) as exc:
            result["numerical_validation_error"] = f"Unable to read numerical report: {exc}"
    return finish_validation(spec, directory, result, env)


def finish_validation(spec, directory, result, env):
    """Apply the same required-call gate to shell and managed validation."""
    if spec.fidelity_calls:
        result["fidelity_tests"] = fidelity_results("public", spec.fidelity_calls, result)
        report = result.get("numerical_validation") or {}
        if result["status"] == "passed" and (
                report.get("status") != "passed" or report.get("fidelity_calls") != spec.fidelity_calls
                or any(test["enabled"] and test["status"] != "passed" for test in result["fidelity_tests"].values())):
            result.update(status="failed", error="Missing or failed required public fidelity checks")
        _public_preparation_errors(result)
        classify_failure(result, [report])
    attach_validation_summary(result)
    try:
        (directory / "metadata.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        result["metadata_error"] = redact_configuration({"error": f"{type(exc).__name__}: {exc}"}, env)["error"]
    return result
