"""Plan and execute one configured experiment; write durable local traces."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import signal
import subprocess
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4
from time import sleep as _retry_sleep

from .adapters import Plan, build_plan
from .change_reports import FILES_CHANGED_FILENAME, split_workspace_changes, write_workspace_changes
from .claude_usage import detect_version as detect_claude_version, usage_settings as claude_usage_settings
from .completion import agent_reported_error, completion_marker_found, completion_policy, malformed_tool_call
from .completion_scores import assess_claim, run_scores
from .config import (argv_parts, deep_merge, project_paths, resolve_agent, resolve_args,
                     resolve_metric_loc_exclusions, resolve_metric_subdirectories, resolve_path, resolve_state_capture)
from .metrics import METRIC_KEYS, TOKEN_KEYS, _claude_model_usage, aggregate_metrics, collect_metrics
from .filesystem import blocked_paths, restrict_agent
from .experiment_environment import ExperimentEnvironment, resolve_environment
from .holdout import HoldoutValidation, resolve_holdout
from .fastcalo_sources import check_source_integrity, project_root
from .fastcalo_workers import TimedFastCalo
from .fidelity import attach_fidelity, fidelity_passed, public_cell_feedback, public_regressions
from .launch import build_environment, describe_launch, redact_configuration
from .local_verification import LocalVerification
from .opencode_wait import (BACKGROUND_WAIT_TIMEOUT_KEY, OpenCodeBackgroundWaitTimeout,
                            background_wait_timeout, wait_for_opencode)
from .opencode_usage import OUTPUT_REASONING_KEY, detect_version, usage_settings
from .opencode_sessions import settings as opencode_session_settings, snapshot as snapshot_opencode
from .project_setup import inspect_project_tarball, prepare_project
from .protected_inputs import ProtectedInputs
from .processes import process_metadata, process_state_directory, track_process
from .reporting import configuration_summary
from .run_deadline import RUN_TIMEOUT_REASON, RunDeadline, RunTimeout
from .run_diagnostics import ProgressTracker, ToolActivity, diagnose_attempt, invocation_timings, run_timings
from .search_policy import (check_opencode_version, guard_codex_mcp,
                            resolve_allow_mcp_servers, resolve_allow_web_search, restrict_tools)
from .transcripts import _write_private, checkpoint_transcripts, preserve_transcript
from .validation import (ValidationSpec, describe_validation, resolve_validation, run_validation,
                         validation_protected_paths)
from .workspace_metrics import WorkspaceSnapshot, unavailable_workspace_changes
from .source_capture import StateCapture
from .source_progress import SourceProgress, warning_policy
from .watchdog import Watchdog, WatchdogIntervention, watchdog_policy
from .numerical_summary import attach_result_summaries, attach_validation_summary


class TaskInterrupted(KeyboardInterrupt):
    """An interrupted invocation with its durable final task result."""

    def __init__(self, result: dict):
        super().__init__()
        self.result = result


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_timeout(config: dict, exp: dict, agent: dict) -> int:
    defaults = config.get("defaults") or {}
    timeout = int(exp.get("timeout_seconds", agent.get("timeout_seconds", defaults.get("timeout_seconds", 900))))
    if timeout < 1:
        raise ValueError("timeout_seconds must be positive")
    return timeout


def _mark_run_timeout(result: dict) -> None:
    result.update(status="timeout", timeout_scope="run", timeout_reason=RUN_TIMEOUT_REASON)


def _mark_agent_timeout(result, exp):
    if exp["_run_deadline"].reserve_seconds:
        result.update(status="timeout", timeout_scope="development",
                      timeout_reason="Development time exhausted, remaining time reserved for final validation")
    else:
        _mark_run_timeout(result)


def derive(config: dict, exp: dict, base: Path, *, check_required_env: bool = True,
           allow_missing_cwd: bool = False) -> tuple[dict, dict, Path, Path, int, str, dict]:
    defaults = config.get("defaults") or {}
    agent = resolve_agent(config, exp)
    if "_resume_session_id" in exp:
        agent["_resume_session_id"] = exp["_resume_session_id"]
    if "args" in agent:
        agent["args"] = resolve_args(agent["args"], Path(__file__).resolve().parent.parent)
    archive, sandbox = project_paths(exp, base)
    cwd = resolve_path(exp.get("cwd", str(sandbox) if sandbox is not None else
                               agent.get("cwd", defaults.get("cwd", "."))), base)
    if archive is not None and not cwd.is_relative_to(sandbox):
        raise ValueError("cwd must be inside sandbox_dir for an initial_project_tarball experiment")
    resolve_metric_subdirectories(exp, sandbox if sandbox is not None else cwd)
    resolve_metric_loc_exclusions(exp)
    resolve_state_capture(exp, base, sandbox if sandbox is not None else cwd)
    prompt = resolve_path(exp["prompt_file"], Path(__file__).resolve().parent.parent)
    future_cwd = (allow_missing_cwd and sandbox is not None and cwd.is_relative_to(sandbox)
                  and not cwd.exists())
    if not cwd.is_dir() and not future_cwd:
        raise FileNotFoundError(f"Working directory does not exist: {cwd}")
    if not prompt.is_file():
        raise FileNotFoundError(f"Prompt file does not exist: {prompt}")
    inference = deep_merge(defaults.get("inference") or {}, agent.get("inference") or {})
    inference = deep_merge(inference, exp.get("inference") or {})
    timeout = _run_timeout(config, exp, agent)
    policy = exp.get("unsupported_policy", agent.get("unsupported_policy", defaults.get("unsupported_policy", "warn")))
    if policy not in ("warn", "error", "ignore"):
        raise ValueError("unsupported_policy must be warn, error, or ignore")
    userenv = {}
    for part in (defaults.get("env") or {}, agent.get("env") or {}, exp.get("env") or {}):
        for key, value in part.items():
            userenv[key] = str(value)
    required = [*defaults.get("requires_env", []), *agent.get("requires_env", []), *exp.get("requires_env", [])]
    allow_web_search = resolve_allow_web_search(config, exp)
    allow_mcp_servers = resolve_allow_mcp_servers(config, exp)
    if False in (allow_web_search, allow_mcp_servers):
        agent = restrict_tools(agent, {**os.environ, **userenv}, allow_web_search=allow_web_search,
                               allow_mcp_servers=allow_mcp_servers)
    if check_required_env:
        for key in required:
            if not (userenv.get(key) or os.environ.get(key)):
                raise EnvironmentError(f"Required environment variable missing: {key}")
    return agent, inference, cwd, prompt, timeout, policy, userenv


def _results_root(config: dict) -> Path:
    # Anchor output to the harness project, independently of launch/config location.
    harness_root = Path(__file__).resolve().parent.parent
    return resolve_path((config.get("defaults") or {}).get("results_dir", "./results"), harness_root)


def make_run_dir(config: dict, base: Path, name: str) -> Path:
    root = _results_root(config)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    folder = root / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{safe_name}-{uuid4().hex[:8]}"
    folder.mkdir(mode=0o700)
    return folder


def describe_argv(plan: Plan, prompt: Path) -> list[str]:
    """Metadata must not duplicate long/private prompt text placed on argv."""
    answer = []
    for index, arg in enumerate(plan.argv):
        answer.append(f"<prompt content from {prompt.name}>" if index == plan.prompt_arg_index else arg)
    return answer


def _explicit_resume_id(plan: Plan, kind: str) -> str | None:
    selectors = {"--resume", "-r"} if kind == "claude" else {"--session", "-s"}
    for index, arg in enumerate(plan.argv):
        if index == plan.prompt_arg_index:
            continue
        option, separator, value = arg.partition("=")
        if option not in selectors:
            continue
        if not separator and index + 1 < len(plan.argv) and index + 1 != plan.prompt_arg_index:
            value = plan.argv[index + 1]
        if _valid_session_id(value):
            return value
    return None


def prepare(config: dict, exp: dict, base: Path, run_dir: Path, *, dry_run: bool = False,
            allow_missing_cwd: bool = False) -> tuple[Plan, dict, dict, Path, Path, int, str, dict]:
    agent, inference, cwd, prompt, timeout, policy, extra_env = derive(
        config, exp, base, check_required_env=not dry_run, allow_missing_cwd=dry_run or allow_missing_cwd)
    isolation = exp.get("_experiment_environment")
    plan_output = isolation.output_directory(run_dir) if isolation is not None else run_dir
    plan = build_plan(agent, inference, prompt, plan_output)
    request_telemetry = exp.get("request_telemetry", agent.get("request_telemetry",
                                (config.get("defaults") or {}).get("request_telemetry", False)))
    if not isinstance(request_telemetry, bool):
        raise ValueError("request_telemetry must be a boolean")
    if request_telemetry:
        plan.env.update(AGENT_HARNESS_REQUEST_LOG=str(plan_output / "telemetry" / "provider-requests.jsonl"),
                        AGENT_HARNESS_INVOCATION_ID=uuid4().hex)
        if not dry_run and (isolation is None or isolation.active):
            target = (isolation.backing(Path(plan.env["AGENT_HARNESS_REQUEST_LOG"]))
                      if isolation is not None else Path(plan.env["AGENT_HARNESS_REQUEST_LOG"]))
            _write_private(target, b"", isolation.storage / "home" if isolation is not None else run_dir)
    allow_web_search = resolve_allow_web_search(config, exp)
    allow_mcp_servers = resolve_allow_mcp_servers(config, exp)
    restricted_tools = False in (allow_web_search, allow_mcp_servers)
    if allow_mcp_servers is False and agent.get("kind") == "codex":
        guard_codex_mcp(plan, agent)
        if isolation is not None:
            plan.argv[0] = "/usr/bin/python3"  # The guard uses only the standard library.
    if restricted_tools and agent.get("kind") == "opencode":
        plan.env["XDG_STATE_HOME"] = str(exp.get("_restricted_state_dir", run_dir / "agent-state"))
    if plan.unsupported and policy == "error":
        raise ValueError(f"Unsupported settings for {exp['name']}: {plan.unsupported}")
    task_run_dir = Path(exp.get("_task_run_dir", run_dir)).resolve()
    exposed_run_dir = task_run_dir if task_run_dir.parent == _results_root(config) else None
    paths = blocked_paths(config, exp, agent, base, exposed_run_dir=exposed_run_dir)
    if isolation is not None:
        plan.launch_prefix = isolation.wrap_agent(
            plan, paths=paths, cwd=cwd, prompt=prompt, run_dir=run_dir,
            agent_kind=agent.get("kind", "generic"), environment={**os.environ, **extra_env, **plan.env},
            planning=dry_run or not isolation.active, configuration=agent)
    else:
        plan.launch_prefix = restrict_agent(
            plan, paths, cwd=cwd, prompt=prompt, run_dir=run_dir,
            agent_kind=agent.get("kind", "generic"),
            state_dir=Path(exp.get("_restricted_state_dir", run_dir / "agent-state")),
            environment={**os.environ, **extra_env, **plan.env}, dry_run=dry_run,
            exposed_run_dir=exposed_run_dir)
    report_env = {**os.environ, **extra_env, **plan.env}
    metadata = {
        "run_name": exp["name"], "agent_key": exp["agent"],
        "adapter_kind": agent.get("kind", "generic"), "model": agent.get("default_model"),
        "cwd": str(cwd), "prompt_file": str(prompt),
        "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(),
        "requested_inference": redact_configuration(inference, report_env),
        "agent_parameters": configuration_summary(config, exp)["agent_parameters"],
        "forwarded_to_cli": plan.forwarded,
        "unsupported": plan.unsupported,
        "notes": plan.notes,
        "argv_redacted": redact_configuration({"args": describe_argv(plan, prompt)}, report_env)["args"],
        "stdin_prompt": plan.stdin_prompt,
        "output_format": plan.format,
        "session_id_hint": plan.session_id,
        "env_override_names": sorted({*extra_env, *plan.env} - {"__UNSET_CLAUDE_CODE_EFFORT_LEVEL__"}),
        "timeout_seconds": timeout, "unsupported_policy": policy,
        "run_dir": str(run_dir), "created_utc": utcnow(),
    }
    if not dry_run:
        metadata.update(process_metadata())
    if exp.get("_invocation_timeout") is not None:
        metadata["invocation_timeout_seconds"] = exp["_invocation_timeout"]
    if exp.get("_source_progress_policy") is not None:
        metadata["source_progress_warning_policy"] = exp["_source_progress_policy"]
    if exp.get("_watchdog_policy") is not None:
        metadata["watchdog_policy"] = exp["_watchdog_policy"]
    if comparison := exp.get("_prompt_comparison"):
        metadata["prompt_comparison"] = comparison
        if metadata["prompt_sha256"] != comparison["initial_prompt_sha256"]:
            raise ValueError("Initial comparison prompt changed before launch")
    if request_telemetry:
        metadata.update(request_log_file=str(run_dir / "telemetry/provider-requests.jsonl"),
                        request_invocation_id=plan.env["AGENT_HARNESS_INVOCATION_ID"])
    if isolation is not None:
        metadata["experiment_environment"] = isolation.describe()
        metadata["filesystem_restriction"] = "bubblewrap-strict"
    if paths:
        metadata["blocked_paths"] = [str(path) for path in paths]
        metadata.setdefault("filesystem_restriction", "bubblewrap")
        if isolation is None and exposed_run_dir is not None and exposed_run_dir.parent in paths:
            metadata["filesystem_exposed_run_dir"] = str(exposed_run_dir)
    if allow_web_search is not None:
        metadata["allow_web_search"] = allow_web_search
        if allow_web_search is False:
            metadata["web_search_policy"] = {
                "native_search": "disabled", "scope": "native_agent_tools",
                "shell_network_restricted": False,
            }
    if allow_mcp_servers is not None:
        metadata["allow_mcp_servers"] = allow_mcp_servers
        if allow_mcp_servers is False:
            metadata["mcp_policy"] = {"mcp_tools": "disabled", "scope": "agent_tools"}
    if agent.get("kind") == "opencode":
        metadata[BACKGROUND_WAIT_TIMEOUT_KEY] = background_wait_timeout(config, exp, agent)
        version, mode = usage_settings(config, exp, agent)
        if restricted_tools and version is not None:
            check_opencode_version(version)
        if restricted_tools:
            plan.notes.append("Tool restrictions require OpenCode 2.2.6+ hard deny policies.")
        metadata.update(opencode_version=version, opencode_version_source="configured" if version else "not_probed")
        metadata[OUTPUT_REASONING_KEY] = mode
        metrics_url, metrics_api = opencode_session_settings(config, exp, agent)
        if metrics_url:
            metadata.update(opencode_metrics_url=metrics_url, opencode_metrics_api=metrics_api)
    if agent.get("kind") == "claude":
        version, scope = claude_usage_settings(config, exp, agent)
        metadata.update(claude_version=version, claude_version_source="configured" if version else "not_probed",
                        claude_usage_scope=scope)
    archive, sandbox = project_paths(exp, base)
    workspace_root = sandbox if sandbox is not None else cwd
    metadata["workspace_root"] = str(workspace_root)
    metadata["metrics_subdirectories"] = resolve_metric_subdirectories(exp, workspace_root)
    metadata["metrics_loc_exclude"] = resolve_metric_loc_exclusions(exp)
    capture_plan = resolve_state_capture(exp, base, workspace_root)
    if capture_plan is not None:
        metadata["state_capture_plan"] = capture_plan
    if archive is not None:
        metadata["initial_project_tarball"] = str(archive)
    if sandbox is not None:
        metadata["sandbox_dir"] = str(sandbox)
    if "_project_setup" in exp:
        metadata["project_setup"] = exp["_project_setup"]
    if exp.get("_protected_inputs") is not None:
        metadata["protected_input_files"] = exp["_protected_inputs"].report
    if agent.get("kind") in {"claude", "codex", "opencode"} and agent.get("_resume_session_id") is not None:
        metadata["resumed_from_session_id"] = agent["_resume_session_id"]
    return plan, metadata, agent, cwd, prompt, timeout, policy, extra_env


def _end_process_group(proc: subprocess.Popen) -> None:
    # Children may remain alive after the group leader has exited, including
    # on a natural nonzero exit. Always finish cleaning up the whole group.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _cleanup_agent(proc, metadata, env):
    started = time.monotonic()
    try:
        _end_process_group(proc)
    except OSError as exc:
        cleanup = {"status": "failed", "error": redact_configuration(f"{type(exc).__name__}: {exc}", env)}
    else:
        cleanup = {"status": "completed"}
    cleanup["duration_seconds"] = round(time.monotonic() - started, 3)
    metadata["process_cleanup"] = cleanup
    return cleanup["status"] == "completed"


def _valid_session_id(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", value) is not None


def provider_error(result: dict) -> str | None:
    for event in reversed((result.get("parsed_output") or {}).get("errors", [])):
        message = (event.get("error") or {}).get("message") or event.get("message")
        if isinstance(message, str) and message:
            return redact_configuration(message)
    return None


def _execute_with_retries(config: dict, exp: dict, base: Path, *, run_dir: Path) -> dict:
    """Charge provider invocations and their backoff to the same clean run."""
    agent, _, _, _, _, _, _ = derive(config, exp, base)
    limit = exp.get("provider_retries", agent.get("provider_retries",
                    (config.get("defaults") or {}).get("provider_retries", 3)))
    deadline = exp["_run_deadline"].development
    history = []
    current = dict(exp)
    directory = run_dir
    interrupted = False
    child_interrupted = False
    try:
        for retry in range(limit + 1):
            capture_manager = current.get("_state_capture_manager")
            capture_block = (capture_manager.begin(directory, current.get("_resume_session_id"))
                             if capture_manager is not None else None)
            if capture_block is not None:
                current["_capture_invocation"] = capture_block
            try:
                result = _execute_once(config, current, base, run_dir=directory)
            except TaskInterrupted as exc:
                child_interrupted = True
                result = exc.result
                if capture_manager is not None:
                    capture_manager.end(capture_block, result)
                history.append(dict(result))
                raise
            requested = current.get("_resume_session_id")
            observed = (result.get("parsed_output") or {}).get("session_id")
            if requested and observed and requested != observed:
                result.update(status="agent_error", agent_error="Codex retry returned a different session than requested")
            if capture_manager is not None:
                capture_manager.end(capture_block, result)
            protected = exp.get("_protected_inputs")
            if protected is not None and not exp["_run_deadline"].expired:
                result["protected_input_integrity"] = protected.check(exp["_run_deadline"])
            history.append(dict(result))
            if _input_check_failed(result):
                break
            message = provider_error(result) or ""
            transient = any(text in message.lower() for text in (
                "high demand", "overloaded", "temporarily unavailable", "service unavailable",
                "too many requests", "rate limit", "reconnecting...", "reconnect exhausted"))
            if (agent.get("kind") != "codex" or result.get("status") != "nonzero_exit"
                    or not transient or retry == limit):
                break
            options = argv_parts(agent.get("command", "codex")) + (agent.get("args") or [])
            if any(arg.split("=", 1)[0] in {
                    "resume", "fork", "--last", "--all", "--resume", "--continue",
                    "--session-id", "--thread-id"} for arg in options):
                break
            # Unknown tool activity is treated conservatively: preserve the session.
            parsed = result.get("parsed_output") or {}
            sid = parsed.get("session_id") or current.get("_resume_session_id")
            tools = result.get("metrics", {}).get("tool_calls")
            if tools != 0 or parsed.get("parse_failures", 0) or current.get("_resume_session_id"):
                if (not _valid_session_id(sid) or agent.get("ephemeral", False)
                        or "--ephemeral" in options):
                    break
                current["_resume_session_id"] = sid
            delay = min(60, min(60, 15 * 2 ** min(retry, 3)) * random.uniform(0.8, 1.2))
            if deadline.remaining() < delay + 1:
                break
            history[-1]["retry_delay_seconds"] = delay
            (directory / "metadata.json").write_text(json.dumps(history[-1], indent=2), encoding="utf-8")
            _retry_sleep(delay)
            if deadline.expired:
                break
            directory = run_dir / f"retry-{retry + 1}"
            directory.mkdir(mode=0o700)
    except KeyboardInterrupt:
        interrupted = True
        result = dict(history[-1]) if history else {}
        if not child_interrupted or result.get("status") == "completed":
            result["status"] = "interrupted"
    except (OSError, ValueError) as exc:
        result = _continuation_failure(exp, directory, time.monotonic(), exc)
        history.append(dict(result))
    if len(history) > 1 or (history and "retry_delay_seconds" in history[0]):
        result = dict(result, provider_attempts=history, provider_retry_count=len(history) - 1)
        result["metrics"] = aggregate_metrics([entry["metrics"] for entry in history])
    if interrupted:
        raise TaskInterrupted(result)
    return result


def _extract_result(fmt: str, stdout_path: Path, *, kind: str | None = None, progress=None,
                    verification_calls=()) -> dict:
    """Best-effort extraction; raw output is always preserved."""
    data = {"format": fmt}
    if fmt == "json":
        try:
            obj = json.loads(stdout_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                for key in ("session_id", "result", "is_error", "subtype", "num_turns", "usage", "total_cost_usd"):
                    if key in obj:
                        data[key] = obj[key]
            else:
                data["warning"] = "Structured output was not a JSON object"
        except (ValueError, OSError) as e:
            data["warning"] = f"Unable to parse JSON result: {e}"
    elif fmt == "jsonl":
        activity = ToolActivity() if kind == "claude" else None
        checks = LocalVerification(verification_calls) if verification_calls else None
        types: dict[str, int] = {}
        sid = None
        final_text: list[str] = []
        errors = []
        parse_failures = 0
        with stdout_path.open(encoding="utf-8", errors="replace") as fp:
            for line in fp:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    parse_failures += 1
                    continue
                if not isinstance(event, dict):
                    parse_failures += 1
                    continue
                typ = event.get("type", "<missing>")
                if not isinstance(typ, str):
                    parse_failures += 1
                    continue
                types[typ] = types.get(typ, 0) + 1
                if activity:
                    activity.observe(event)
                if checks:
                    checks.observe(event)
                if typ == "thread.started" and kind not in {"claude", "opencode"}:
                    thread_id = event.get("thread_id")
                    if kind != "codex" or (sid is None and _valid_session_id(thread_id)):
                        sid = thread_id if thread_id is not None else sid
                if typ in ("turn.failed", "error"):
                    errors.append(event)
                if kind == "opencode" and sid is None and not event.get("parent_tool_use_id"):
                    for source in (event, event.get("part"), event.get("info")):
                        if isinstance(source, dict):
                            candidate = source.get("sessionID", source.get("session_id"))
                            if _valid_session_id(candidate):
                                sid = candidate
                                break
                elif kind == "claude" and sid is None and not event.get("parent_tool_use_id"):
                    candidate = event.get("session_id")
                    if _valid_session_id(candidate):
                        sid = candidate
                elif kind not in {"claude", "codex", "opencode"}:
                    sid = event.get("session_id", event.get("sessionID", sid))
                item = event.get("item")
                if typ == "item.completed" and isinstance(item, dict) and item.get("type") == "agent_message":
                    final_text.append(item.get("text", ""))
                if typ == "result":
                    if activity and type(event.get("duration_api_ms")) is int and event["duration_api_ms"] >= 0:
                        data["duration_api_ms"] = event["duration_api_ms"]
                    for key in ("result", "is_error", "subtype", "num_turns", "usage", "total_cost_usd"):
                        if key in event:
                            data[key] = event[key]
                    if isinstance(event.get("result"), str):
                        final_text.append(event["result"])
                if typ == "text" and isinstance(event.get("part"), dict):
                    final_text.append(event["part"].get("text", ""))
        data.update(event_counts=types, session_id=sid, parse_failures=parse_failures,
                    final_text="\n".join(final_text)[-30000:], errors=errors[-3:])
        if checks:
            data["local_verification"] = checks.summary(parse_failures)
        if activity:
            data["tool_activity"] = activity.summary()
            if progress is not None:
                progress.record(activity)
    return data


def _prepare_project(config: dict, exp: dict, base: Path, *, dry_run: bool = False,
                     validation: ValidationSpec | None = None,
                     skip_cleanup: bool = False) -> dict | None:
    archive, sandbox = project_paths(exp, base)
    if sandbox is None:
        return None
    if skip_cleanup:
        if not sandbox.is_dir():
            raise ValueError(f"--skip-sandbox-cleanup requires an existing sandbox directory: {sandbox}")
        return {"sandbox_dir": str(sandbox), "project_roots": [], "prepared": False,
                "skipped": True, "skip_reason": "--skip-sandbox-cleanup",
                "cleanup_scope": "none", "cleanup_paths": [], "removed_paths": [],
                "notes": ["Reusing existing sandbox; archive copy and extraction skipped."]}
    if archive is None:
        if not dry_run:
            sandbox.mkdir(parents=True, exist_ok=True)
        return {"sandbox_dir": str(sandbox), "project_roots": [], "prepared": not dry_run}
    harness_root = Path(__file__).resolve().parent.parent
    protected = [harness_root / "agent_harness", harness_root / "configs", harness_root / "tests",
                 process_state_directory(),
                 harness_root / "README.md", harness_root / "pyproject.toml",
                 resolve_path((config.get("defaults") or {}).get("results_dir", "./results"), harness_root),
                 resolve_path(exp["prompt_file"], harness_root)]
    if exp.get("continue_prompt_file"):
        protected.append(resolve_path(exp["continue_prompt_file"], harness_root))
    if validation is not None:
        protected.extend(validation_protected_paths(validation))
    operation = inspect_project_tarball if dry_run else prepare_project
    setup = operation(archive, sandbox, protected_paths=protected, deadline=exp.get("_run_deadline"))
    if (validation and validation.fidelity_calls) or exp.get("_holdout_manager") is not None:
        # The FastCalo seed ships obsolete single-call instructions. Only touch
        # the fresh working copy, before workspace metrics and source capture.
        legacy = sandbox / "FCS-GPU-Cuda" / "prompt"
        if dry_run:
            setup["notes"].append("Remove FCS-GPU-Cuda/prompt after extraction if present.")
        elif not legacy.parent.is_symlink() and (legacy.is_symlink() or legacy.is_file()):
            legacy.unlink()
            setup["notes"].append("Removed obsolete FCS-GPU-Cuda/prompt from the extracted project.")
    return setup


def _project_setup_failure(metadata: dict, exp: dict, run_dir: Path, started: float,
                           exc: BaseException) -> dict:
    interrupted = isinstance(exc, KeyboardInterrupt)
    error = "Project setup interrupted" if interrupted else f"{type(exc).__name__}: {exc}"
    metadata.update(run_name=exp["name"], run_dir=str(run_dir),
                    status="interrupted" if interrupted else "launch_error", exit_code=None,
                    finished_utc=utcnow(), duration_seconds=round(time.monotonic() - started, 3),
                    metrics=_unavailable_telemetry(error))
    metadata["project_setup"] = {**(metadata.get("project_setup") or {"prepared": False}), "error": error}
    if isinstance(exc, RunTimeout):
        _mark_run_timeout(metadata)
    elif not interrupted:
        metadata["launch_error"] = error
    for filename in ("stdout.txt", "stderr.txt"):
        (run_dir / filename).touch(exist_ok=True)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def _workspace_options(config: dict, exp: dict, base: Path) -> tuple[Path, dict[str, str], list[str]]:
    """Choose the whole sandbox as the reporting root, independently of agent cwd."""
    _, sandbox = project_paths(exp, base)
    if sandbox is None:
        defaults = config.get("defaults") or {}
        agent = resolve_agent(config, exp)
        root = resolve_path(exp.get("cwd", agent.get("cwd", defaults.get("cwd", "."))), base)
    else:
        root = sandbox
    return root, resolve_metric_subdirectories(exp, root), resolve_metric_loc_exclusions(exp)


RECOVERY_STATUSES = frozenset({"timeout", "nonzero_exit", "protocol_error", "watchdog_intervention"})


def _resumable_failure(result):
    return ((result["status"] in {"protocol_error", "watchdog_intervention"}
             or (result["status"] == "timeout" and result.get("timeout_scope") == "invocation"))
            and (result.get("process_cleanup") or {}).get("status") == "completed")


def _input_check_failed(result: dict) -> bool:
    return result.get("protected_input_integrity", {}).get("status") == "failed"


def recovery_validation_passed(result: dict) -> bool:
    """Require a fresh recovery check after successful process cleanup."""
    validation = result.get("validation") or {}
    return (not _input_check_failed(result) and result.get("status") in RECOVERY_STATUSES
            and result.get("timeout_scope") != "run"
            and (result.get("process_cleanup") or {}).get("status") == "completed"
            and validation.get("trigger") == f"after_agent_{result['status']}"
            and validation.get("status") == "passed" and validation.get("exit_code") == 0)


def conditional_success_reason(result: dict) -> str:
    failure = {"timeout": "agent timeout", "protocol_error": "agent protocol error",
               "watchdog_intervention": "watchdog intervention"}.get(
        result["status"], "nonzero agent exit")
    return f"Independent validation passed after {failure}"


def _task_status(result: dict, validation: ValidationSpec | None, *, interrupted: bool = False) -> str:
    if _input_check_failed(result) or result.get("source_integrity", {}).get("status") == "failed":
        return "failed"
    if not fidelity_passed(result):
        return "failed"
    if result.get("holdout_validation") is not None and result["holdout_validation"].get("status") != "passed":
        return "failed"
    if interrupted:
        return "failed"
    if validation is not None and recovery_validation_passed(result):
        return "conditional_success"
    if result.get("status") != "completed":
        return "failed"
    if validation is not None:
        return "passed" if result.get("validation", {}).get("status") == "passed" else "failed"
    return "passed" if result.get("holdout_validation", {}).get("status") == "passed" else "unverified"


def _record_task_status(result: dict, validation: ValidationSpec | None, *, interrupted: bool = False) -> None:
    result["task_status"] = _task_status(result, validation, interrupted=interrupted)
    if result["task_status"] == "conditional_success":
        result["task_status_reason"] = conditional_success_reason(result)
    else:
        result.pop("task_status_reason", None)


def _continuation_feedback(prompt: Path, validation: dict, destination: Path,
                           spec: ValidationSpec | None, source_errors: list[str], previous=None) -> Path:
    sections = [prompt.read_text(encoding="utf-8")]
    previous = previous or {}
    if previous.get("agent_protocol_error"):
        sections.append("Your previous response ended with a tool call in plain text. "
                        "Check the workspace before retrying through the actual tool interface.")
    if previous.get("timeout_scope") == "invocation":
        sections.append("The previous invocation reached its time limit. Check for interrupted edits or builds.")
    if previous.get("status") == "watchdog_intervention":
        event = previous["watchdog_events"][-1]
        sections.append(f"The harness stopped the previous invocation after a source integrity violation "
                        f"persisted for {event['persistent_seconds']:.0f} seconds. Preserve existing work "
                        "and check for interrupted edits or builds.")
        if not source_errors:
            sections.append("The source tree passed reinspection after shutdown.")
    if cycle := previous.get("debug_cycle"):
        sections.append("Repeated errors in previous command output: " + ", ".join(cycle["recurring_errors"])
                        + ". Review the failing operation before repeating the same tests.")
    if source_errors or (validation and validation.get("status") != "passed"):
        sections.extend(["\n\nHarness validation of the previous attempt failed. Fix the failing checks and retry.",
                         "The completion marker does not override these results."])
    if source_errors:
        sections.append("Source integrity failed. Keep generated files inside build_cuda or build_omp. "
                        "Remove source symlinks without modifying their targets.")
        sections.extend(source_errors)
    if source_errors and validation.get("status") == "not_run":
        sections.append("The public build and simulation were skipped. Fix the listed paths first, "
                        "then verify the source tree is clean before testing again.")
    elif validation:
        sections.append(f"Validation status: {validation['status']}; exit code: {validation.get('exit_code')}")
        sections.extend(public_cell_feedback(validation))
    if validation.get("error"):
        sections.append(str(validation["error"]))
    for key in ("stdout_file", "stderr_file"):
        if not validation.get(key):
            continue
        path = Path(validation[key])
        sections.append(f"{key}: {path}")
        try:
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 12000))
                tail = stream.read().decode("utf-8", errors="replace")
        except OSError as exc:
            tail = f"Unable to read validation log: {type(exc).__name__}"
        sections.append(tail)
    text = redact_configuration("\n".join(sections), {**os.environ, **(spec.env if spec else {})})
    destination.write_text(text, encoding="utf-8")
    destination.chmod(0o600)
    return destination


def _continuation_failure(exp: dict, attempt_dir: Path, started: float, exc: BaseException) -> dict:
    interrupted = isinstance(exc, KeyboardInterrupt)
    error = ("Continuation preparation interrupted" if interrupted else
             redact_configuration(f"{type(exc).__name__}: {exc}"))
    result = {"run_name": exp["name"], "run_dir": str(attempt_dir),
              "status": "interrupted" if interrupted else "launch_error", "exit_code": None,
              "duration_seconds": round(time.monotonic() - started, 3), "finished_utc": utcnow(),
              "metrics": _unavailable_telemetry(error)}
    if not interrupted:
        result["launch_error"] = error
    for filename in ("stdout.txt", "stderr.txt"):
        (attempt_dir / filename).touch(exist_ok=True)
    return result


def execute(config: dict, exp: dict, base: Path, *, dry_run: bool = False,
            skip_sandbox_cleanup: bool = False,
            on_continuation: Callable[[int, int, RunDeadline], None] | None = None) -> dict:
    settings = resolve_environment(config, exp, base)
    private_settings = resolve_holdout(config, exp)
    if private_settings["enabled"] and settings["mode"] != "strict":
        raise ValueError("Private held-out validation requires experiment_environment.mode=strict")
    if "protected_input_files" in exp and settings["mode"] != "strict":
        raise ValueError("protected_input_files requires experiment_environment.mode=strict")
    if settings["mode"] == "legacy":
        result = _execute(config, exp, base, dry_run=dry_run, skip_sandbox_cleanup=skip_sandbox_cleanup,
                          on_continuation=on_continuation)
        result["experiment_environment"] = {"mode": "legacy", "network": "host"}
        if not dry_run:
            (Path(result["run_dir"]) / "metadata.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result
    workspace, _, _ = _workspace_options(config, exp, base)
    isolation = ExperimentEnvironment(settings, workspace)
    exp = dict(exp, _experiment_environment=isolation)
    if "protected_input_files" in exp:
        exp["_protected_inputs"] = ProtectedInputs(exp["protected_input_files"], base, isolation)
    if private_settings["enabled"]:
        exp["_holdout_manager"] = HoldoutValidation(private_settings, workspace, isolation)
    result = None
    try:
        result = _execute(config, exp, base, dry_run=dry_run, skip_sandbox_cleanup=skip_sandbox_cleanup,
                          on_continuation=on_continuation)
        return result
    except TaskInterrupted as exc:
        result = exc.result
        raise
    finally:
        try:
            if not dry_run:
                if result is None or result.get("status") == "interrupted":
                    isolation.output_errors.append("Unfinished or interrupted experiment; storage retained for inspection")
                isolation.close()
        finally:
            if result is not None:
                result["experiment_environment"] = isolation.describe()
                if not dry_run:
                    (Path(result["run_dir"]) / "metadata.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def _execute(config: dict, exp: dict, base: Path, *, dry_run: bool = False,
             skip_sandbox_cleanup: bool = False,
             on_continuation: Callable[[int, int, RunDeadline], None] | None = None) -> dict:
    # Resume IDs belong only to retries of this call, never a subsequent run.
    exp = dict(exp)
    exp.pop("_resume_session_id", None)
    loops = exp.get("max_continue_loops", 0)
    marker = exp.get("successful_marker")
    if isinstance(loops, bool) or not isinstance(loops, int) or loops < 0:
        raise ValueError("max_continue_loops must be a nonnegative integer")
    if marker is not None and (not isinstance(marker, str) or not marker):
        raise ValueError("successful_marker must be a nonempty string")
    policy = completion_policy(exp)
    stop_on_claim = policy["mode"] == "stop_on_claim"
    if policy["mode"] == "single_attempt":
        loops = 0
    continuation_agent = resolve_agent(config, exp)
    timeout = _run_timeout(config, exp, continuation_agent)
    limit = exp.get("invocation_timeout_seconds", continuation_agent.get("invocation_timeout_seconds",
                    (config.get("defaults") or {}).get("invocation_timeout_seconds")))
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("invocation_timeout_seconds must be a positive integer")
    exp["_invocation_timeout"] = limit
    exp["_source_progress_policy"] = warning_policy(exp)
    exp["_watchdog_policy"] = watchdog_policy(exp)
    reserve = exp.get("final_validation_reserve_seconds", continuation_agent.get("final_validation_reserve_seconds",
                      (config.get("defaults") or {}).get("final_validation_reserve_seconds", 0)))
    if type(reserve) is not int or not 0 <= reserve < timeout:
        raise ValueError("final_validation_reserve_seconds must be a nonnegative integer below timeout_seconds")
    retries = exp.get("provider_retries", continuation_agent.get("provider_retries",
                      (config.get("defaults") or {}).get("provider_retries", 3)))
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("provider_retries must be a nonnegative integer")
    continuation_kind = continuation_agent.get("kind", "generic")
    session_continuation = continuation_kind in {"claude", "codex", "opencode"} and loops > 0
    if session_continuation:
        args = continuation_agent.get("args") or []
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError("'args' must be a list of strings")
        options = argv_parts(continuation_agent.get("command", continuation_kind)) + args
        selectors = {
            "codex": {"resume", "fork", "--last", "--all", "--resume", "--continue", "--session-id", "--thread-id"},
            "claude": {"--resume", "-r", "--continue", "-c", "--session-id", "--fork-session"},
            "opencode": {"--session", "-s", "--continue", "-c", "--fork"},
        }[continuation_kind]
        if continuation_kind == "codex" and (continuation_agent.get("ephemeral", False) or any(
                arg.split("=", 1)[0] == "--ephemeral" for arg in options)):
            raise ValueError("Codex continuation requires session persistence; set ephemeral=false and remove --ephemeral")
        if continuation_kind == "claude" and any(
                arg.split("=", 1)[0] == "--no-session-persistence" for arg in options):
            raise ValueError("Claude continuation requires session persistence; remove --no-session-persistence")
        if any(arg.split("=", 1)[0] in selectors for arg in options):
            raise ValueError(f"{continuation_kind.capitalize()} automatic continuation cannot be combined with explicit resume/fork/session selectors")
    validation = None
    if "validation" in exp:
        _, _, default_cwd, _, _, _, _ = derive(config, exp, base, check_required_env=False,
                                               allow_missing_cwd=True)
        validation = resolve_validation(exp, base, default_cwd)
    private = exp.get("_holdout_manager")
    protected = exp.get("_protected_inputs")
    public_calls = validation.fidelity_calls if validation else []
    if policy["score_claims"]:
        exp["_verification_calls"] = public_calls
    private_calls = private.fidelity_calls if private else []
    if "validation" in exp and validation is None and not private_calls:
        raise ValueError("Enable at least one FastCalo fidelity call")
    validation_plan = describe_validation(validation) if validation is not None else None
    isolation = exp.get("_experiment_environment")
    managed = None
    if validation is not None and validation.fastcalo_toolchain:
        managed = TimedFastCalo(validation, isolation, project_paths(exp, base)[0])
    continuation = exp.get("continue_prompt_file")
    if loops and ((marker is None and validation is None and not private_calls)
                  or not isinstance(continuation, str) or not continuation):
        raise ValueError("Continuation requires successful_marker or validation, and continue_prompt_file")
    if continuation is not None:
        if not isinstance(continuation, str) or not continuation:
            raise ValueError("continue_prompt_file must be a nonempty path string")
        continuation = resolve_path(continuation, Path(__file__).resolve().parent.parent)
        if not continuation.is_file():
            raise FileNotFoundError(f"Continuation prompt file does not exist: {continuation}")
    if dry_run:
        result = _execute_once(config, exp, base, dry_run=True)
        if protected is not None:
            protected.preflight()
        if validation is not None and isolation is not None:
            validation_plan = describe_validation(replace(validation, execution_environment=isolation))
        if managed:
            result["cuda_baseline"] = managed.baseline
        result.update(final_validation_reserve_seconds=reserve, development_timeout_seconds=timeout - reserve)
        setup = _prepare_project(config, exp, base, dry_run=True, validation=validation,
                                 skip_cleanup=skip_sandbox_cleanup)
        if setup is not None:
            result["project_setup"] = setup
        result.update(completion_policy=policy, continue_prompt_file=str(continuation) if continuation else None,
                      successful_marker=marker, max_continue_loops=loops, task_status="unverified")
        if validation_plan is not None:
            result["validation"] = validation_plan
        if exp.get("_holdout_manager") is not None:
            result["holdout_validation"] = exp["_holdout_manager"].planned()
        attach_fidelity(result, public_calls, private_calls)
        return result

    run_dir = make_run_dir(config, base, exp["name"])
    started = time.monotonic()
    deadline = RunDeadline(started, timeout, reserve)
    development = deadline.development
    exp["_run_deadline"] = deadline
    if public_calls:
        exp["_progress_tracker"] = ProgressTracker()
    if isolation is not None:
        isolation.bind_run(run_dir)
    exp["_task_run_dir"] = str(run_dir)
    exp["_restricted_state_dir"] = str(run_dir / "agent-state")
    attempts = []
    continuation_session_id = None
    snapshot = None
    snapshot_error = None
    workspace_root = None
    metric_subdirectories = {}
    metric_loc_exclude = []
    try:
        workspace_root, metric_subdirectories, metric_loc_exclude = _workspace_options(config, exp, base)
    except (OSError, ValueError, KeyError, TypeError):
        # Normal preparation below records configuration errors durably.
        pass
    interrupted = False
    setup_failed = False
    if isolation is not None or any(key in exp for key in ("initial_project_tarball", "sandbox_dir")):
        setup_metadata: dict = {}
        try:
            # Check prompts, cwd constraints, CLI mappings and credentials before
            # replacing a previous project. The sandbox may not exist yet.
            _, setup_metadata, _, _, _, _, _, _ = prepare(config, exp, base, run_dir, allow_missing_cwd=True)
            setup_metadata.update(status="preparing_project", exit_code=None)
            (run_dir / "metadata.json").write_text(json.dumps(setup_metadata, indent=2, ensure_ascii=False), encoding="utf-8")
            deadline.check()
            if protected is not None:
                protected.preflight(deadline)
            if private is not None:
                private.preflight(deadline=deadline)
                deadline.check()
            if isolation is not None:
                isolation.start(deadline=deadline)
                deadline.check()
            setup = _prepare_project(config, exp, base, validation=validation,
                                     skip_cleanup=skip_sandbox_cleanup)
            if setup is not None:
                setup_metadata["project_setup"] = setup
            deadline.check()
            if protected is not None:
                protected.prepare(deadline)
            if isolation is not None:
                isolation.prepare_workspace(deadline=deadline)
                deadline.check()
            if managed:
                managed.preflight(run_dir, deadline, setup.get("archive_sha256"))
            exp = dict(exp, _project_setup=setup)
            derive(config, exp, base)  # An explicitly selected project cwd must now exist.
        except (Exception, KeyboardInterrupt) as exc:
            setup_failed = True
            interrupted = isinstance(exc, KeyboardInterrupt)
            if not interrupted and deadline.expired:
                exc = RunTimeout()
            if protected is not None and protected.report["status"] != "prepared":
                protected.report["status"] = "not_prepared"
            result = _project_setup_failure(setup_metadata, exp, run_dir, started, exc)
            if managed:
                if managed.baseline["status"] == "planned":
                    managed.baseline.update(status="not_run", reason="Project or environment setup failed")
                result["validation"] = dict(validation_plan, status="not_run", exit_code=None,
                                            reason=managed.baseline.get("reason"))
            snapshot_error = "Workspace baseline unavailable because project setup did not finish"
            found = None
            attempts.append(dict(result, successful_marker_found=found))
    if not setup_failed:
        try:
            derive(config, exp, base)
            workspace_root, metric_subdirectories, metric_loc_exclude = _workspace_options(config, exp, base)
            results_exclusion = run_dir.parent if workspace_root in run_dir.parent.parents else run_dir
            snapshot = WorkspaceSnapshot(workspace_root, exclude_paths=(results_exclusion, process_state_directory()),
                                         subdirectories=metric_subdirectories, loc_exclude_patterns=metric_loc_exclude,
                                         deadline=deadline)
        except Exception as exc:
            snapshot_error = f"Workspace baseline unavailable: {type(exc).__name__}: {exc}"
        except KeyboardInterrupt:
            interrupted = True
            snapshot_error = "Workspace baseline interrupted before launching the agent"
            result = {"run_name": exp["name"], "run_dir": str(run_dir), "status": "interrupted",
                      "exit_code": None, "metrics": _unavailable_telemetry(snapshot_error)}
            if "_project_setup" in exp:
                result["project_setup"] = exp["_project_setup"]
            found = None
            attempts.append(dict(result, successful_marker_found=found))
    if not setup_failed and not interrupted and workspace_root is not None and not deadline.expired:
        capture_settings = resolve_state_capture(exp, base, workspace_root)
        if capture_settings is not None:
            exp["_state_capture_manager"] = StateCapture(run_dir, capture_settings)
    try:
        for index in range(0 if interrupted or setup_failed else loops + 1):
            if development.expired:
                if not attempts:
                    result = _project_setup_failure({"project_setup": exp.get("_project_setup") or {}},
                                                    exp, run_dir, started, RunTimeout())
                    found = None
                    if not deadline.expired:
                        _mark_agent_timeout(result, exp)
                    attempts.append(dict(result, successful_marker_found=found))
                break
            attempt_exp = dict(exp)
            attempt_exp["_watchdog_can_continue"] = index < loops
            attempt_dir = run_dir / f"continue-{index}" if index else run_dir
            attempt_started = time.monotonic()
            try:
                if index:
                    if on_continuation is not None:
                        on_continuation(index, loops, deadline)
                    attempt_exp["prompt_file"] = str(continuation)
                    attempt_exp.pop("_prompt_comparison", None)
                    attempt_dir.mkdir(mode=0o700)
                    if session_continuation:
                        if not _valid_session_id(continuation_session_id):
                            source = "thread.started thread_id" if continuation_kind == "codex" else "session ID"
                            raise ValueError(f"Cannot resume {continuation_kind.capitalize()} continuation: the previous invocation did not provide a valid {source}")
                        attempt_exp["_resume_session_id"] = continuation_session_id
                        if continuation_kind == "claude":
                            attempt_exp["_claude_usage_before"] = attempts[-1].get("metrics", {}).get("claude_usage_snapshot")
                            attempt_exp["_previous_attempt"] = attempts[-1]
                    previous_validation = attempts[-1].get("validation") or {}
                    source_errors = attempts[-1].get("source_integrity", {}).get("errors", [])
                    if (source_errors or (previous_validation and previous_validation["status"] != "passed")
                            or _resumable_failure(attempts[-1]) or attempts[-1].get("debug_cycle")):
                        attempt_exp["prompt_file"] = str(_continuation_feedback(
                            continuation, previous_validation, attempt_dir / "continuation_prompt.txt",
                            validation, source_errors, attempts[-1]))
                result = _execute_with_retries(config, attempt_exp, base, run_dir=attempt_dir)
                if result["status"] == "watchdog_intervention":
                    exp["_watchdog_cooldown_until"] = (time.monotonic()
                                                       + exp["_watchdog_policy"]["intervention_cooldown_seconds"])
            except TaskInterrupted as exc:
                # _execute_once has already stopped the child and saved its metrics.
                interrupted = True
                result = exc.result
            except (OSError, ValueError, KeyboardInterrupt) as exc:
                interrupted = isinstance(exc, KeyboardInterrupt)
                result = _continuation_failure(exp, attempt_dir, attempt_started, exc)
            if result["status"] == "completed" and agent_reported_error(result):
                result["status"] = "agent_error"
            if session_continuation and (result["status"] == "completed" or _resumable_failure(result)):
                observed_session_id = (result.get("parsed_output") or {}).get("session_id")
                requested_session_id = (continuation_session_id if index else
                                        result.get("session_id_hint") if continuation_kind == "claude" else None)
                if (requested_session_id is not None and observed_session_id is not None
                        and observed_session_id != requested_session_id):
                    result.update(status="agent_error", agent_error=(
                        f"{continuation_kind.capitalize()} returned a different session than requested; conversation history was not preserved"))
                elif _valid_session_id(observed_session_id):
                    continuation_session_id = observed_session_id
                elif _valid_session_id(requested_session_id):
                    continuation_session_id = requested_session_id
            try:
                found = completion_marker_found(result, Path(result.get("run_dir", attempt_dir)) / "stdout.txt",
                                                marker, exact=stop_on_claim or policy["score_claims"])
            except OSError as exc:
                found = None
                result.update(status="launch_error", launch_error=redact_configuration(
                    f"Unable to read completion output: {type(exc).__name__}: {exc}"))
            except KeyboardInterrupt:
                found = None
                interrupted = True
            result["successful_marker_found"] = found
            recovery = (result["status"] in RECOVERY_STATUSES
                        and (result.get("process_cleanup") or {}).get("status") == "completed")
            ready = not interrupted and (result["status"] == "completed" or recovery)
            # Never act on a live observation alone. Reinspect the stopped workspace
            # before freezing a candidate or sending the agent any repair instructions.
            if ((managed or result["status"] == "watchdog_intervention") and ready
                    and not deadline.expired and not _input_check_failed(result)):
                try:
                    result["source_integrity"] = check_source_integrity(project_root(workspace_root))
                except KeyboardInterrupt:
                    interrupted = True
            if validation is not None:
                result["validation"] = {**validation_plan, "status": "not_run", "exit_code": None}
                if deadline.expired or result.get("timeout_scope") == "run":
                    result["validation"]["reason"] = RUN_TIMEOUT_REASON
                elif _input_check_failed(result):
                    result["validation"]["reason"] = "Protected input verification failed"
                elif result.get("source_integrity", {}).get("status") == "failed":
                    result["validation"].update(reason="Source integrity check failed before public validation",
                                                failure_category="input_mismatch")
                elif ready and not interrupted:
                    validation_started = time.monotonic()
                    trigger = f"after_agent_{result['status']}" if recovery else None
                    try:
                        capture_manager = exp.get("_state_capture_manager")
                        validation_spec = validation
                        if capture_manager is not None:
                            frozen_reference = capture_manager.frozen_result()
                            capture_env = {**validation.env, "AGENT_HARNESS_STATE_CAPTURE": "1"}
                            if frozen_reference:
                                capture_env["AGENT_HARNESS_RESULT_REFERENCE_FILE"] = frozen_reference
                            validation_spec = replace(validation, env=capture_env)
                        if isolation is not None:
                            validation_spec = replace(validation_spec, execution_environment=isolation)
                        validate = managed.run if managed else run_validation
                        result["validation"] = validate(validation_spec, attempt_dir, trigger=trigger, deadline=deadline)
                        if public_calls and attempts:
                            regressions = public_regressions(attempts[-1].get("validation") or {}, result["validation"])
                            if regressions:
                                result["validation"]["regressions"] = regressions
                                (attempt_dir / "validation/metadata.json").write_text(json.dumps(result["validation"], indent=2))
                        if capture_manager is not None and result.get("state_capture"):
                            capture_manager.bind_validation(result["state_capture"], result["validation"], attempt_dir)
                    except (OSError, ValueError, KeyboardInterrupt) as exc:
                        was_interrupted = isinstance(exc, KeyboardInterrupt)
                        result["validation"] = {**validation_plan,
                            "status": "interrupted" if was_interrupted else "launch_error", "exit_code": None,
                            "duration_seconds": round(time.monotonic() - validation_started, 3),
                            "error": redact_configuration(f"{type(exc).__name__}: {exc}")}
                        if trigger is not None:
                            result["validation"]["trigger"] = trigger
                    if result["validation"]["status"] == "interrupted":
                        interrupted = True
            # Shell validators work in the live workspace. Check their final tree,
            # and keep the same public diagnostics for private-only experiments.
            if not managed and (public_calls or private_calls) and not interrupted and not deadline.expired and (
                    result["status"] == "completed" or result.get("validation", {}).get("trigger")):
                try:
                    if private_calls:
                        project = project_root(private.workspace)
                    else:
                        override = validation.env.get("FASTCALO_PROJECT_DIR", os.environ.get("FASTCALO_PROJECT_DIR"))
                        project = validation.cwd / override if override else project_root(validation.cwd)
                    result["source_integrity"] = check_source_integrity(project)
                except KeyboardInterrupt:
                    interrupted = True
            attach_validation_summary(result.get("validation"))
            diagnose_attempt(result, attempts[-1] if attempts else None)
            if public_calls:
                result["public_progress"] = exp["_progress_tracker"].finish(
                    result, attempts[-1] if attempts else None, time.monotonic() - started)
            _record_task_status(result, validation, interrupted=interrupted)
            result["completion_policy"] = policy
            if policy["score_claims"]:
                result["completion_claim"] = assess_claim(result)
            (attempt_dir / "metadata.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            attempts.append(dict(result, successful_marker_found=found))
            # Always evaluate the claimed submission, including the final private
            # benchmark below. Never send its diagnostics to another invocation.
            if stop_on_claim and found:
                break
            if (interrupted or development.expired or _input_check_failed(result)
                    or (result["status"] != "completed" and not _resumable_failure(result))):
                break
            if (result.get("validation", {}).get("infrastructure_failure") is True
                    or result.get("validation", {}).get("process_cleanup", {}).get("status") == "failed"):
                break
            if result.get("source_integrity", {}).get("status") == "failed":
                continue
            if stop_on_claim:
                continue
            if validation is not None:
                if result["validation"]["status"] == "passed":
                    break
            elif not _resumable_failure(result) and (marker is None or found):
                break
    finally:
        # Finalizing logs and collecting workspace metrics may finish after
        # the deadline. A pending private benchmark still needs time to run.
        expired = deadline.expired
        workspace = _workspace_result(snapshot, snapshot_error, root=workspace_root,
                                      subdirectories=metric_subdirectories, loc_exclude_patterns=metric_loc_exclude)
        if workspace.pop("_interrupted", False):
            interrupted = True
            if result["status"] == "completed":
                result["status"] = "interrupted"
    result = dict(result)
    expired = (expired or result.get("timeout_scope") == "run"
               or (result.get("validation") or {}).get("timeout_scope") == "run")
    # Early setup failures can precede the first successful prepare() call.
    result.update(process_metadata())
    if exp.get("_prompt_comparison"):
        result["prompt_comparison"] = exp["_prompt_comparison"]
    result.update(run_dir=str(run_dir), attempts=attempts, timeout_seconds=timeout, completion_policy=policy,
                  final_validation_reserve_seconds=reserve, development_timeout_seconds=timeout - reserve,
                  continue_prompt_file=str(continuation) if continuation else None,
                  successful_marker=marker, successful_marker_found=found,
                  max_continue_loops=loops, continue_loops=len(attempts) - 1)
    if managed:
        result["cuda_baseline"] = managed.baseline
        result["candidates"] = [dict(report["candidate"], attempt=i, validation_status=report["status"],
                                    regressions=report.get("regressions", []))
                                for i, attempt in enumerate(attempts)
                                if (report := attempt.get("validation")) and report.get("candidate")]
    if protected is not None:
        result["protected_input_files"] = protected.report
    if exp.get("_state_capture_manager") is not None:
        manager = exp["_state_capture_manager"]
        manager.publish()
        result["state_capture_run"] = {"schema_version": 1, "index_file": "state_capture/index.json",
                                       "references": manager.references, "errors": list(manager.errors)}
    file_report = workspace.pop("workspace_changes")
    result["metrics"] = _merge_metrics(aggregate_metrics([a["metrics"] for a in attempts]), workspace)
    result["metrics"]["subdirectories"] = {
        name: {key: value for key, value in summary.items() if key not in ("files", "directories")}
        for name, summary in file_report["subdirectories"].items()
    }
    try:
        result["workspace_changes"] = write_workspace_changes(file_report, run_dir)
    except (OSError, KeyboardInterrupt) as exc:
        result["workspace_changes"], _ = split_workspace_changes(file_report)
        result["workspace_changes"]["files_changed_file"] = None
        # A signal may arrive immediately after the atomic rename succeeded.
        # Keep an already-complete artifact rather than reporting it missing.
        destination = run_dir / FILES_CHANGED_FILENAME
        try:
            if (not destination.is_symlink() and destination.is_file()
                    and json.loads(destination.read_text(encoding="utf-8")) == file_report):
                result["workspace_changes"]["files_changed_file"] = FILES_CHANGED_FILENAME
        except (OSError, ValueError):
            pass
        if isinstance(exc, KeyboardInterrupt):
            interrupted = True
            if result["status"] == "completed":
                result["status"] = "interrupted"
            note = "Writing the per-file change report was interrupted"
        else:
            note = f"Unable to write per-file change report: {type(exc).__name__}: {exc}"
        if result["workspace_changes"]["files_changed_file"] is None:
            note += "; per-file details are unavailable."
        else:
            note += "; the completed per-file artifact was retained."
        result["workspace_changes"].setdefault("notes", []).append(note)
        result["metrics"]["notes"].append(note)
    if validation is not None:
        result.setdefault("validation", {**validation_plan, "status": "not_run", "exit_code": None})
        for attempt in attempts:
            attempt.setdefault("validation", {**validation_plan, "status": "not_run", "exit_code": None})
    if result["status"] == "completed":
        if interrupted:
            result["status"] = "interrupted"
        elif validation is not None and result["validation"]["status"] != "passed":
            result["status"] = "validation_failed"
        elif validation is None and private is None and marker is not None and not found:
            result["status"] = "marker_not_found"
    if private is not None:
        result["holdout_validation"] = {**private.planned(), "status": "not_run",
            "reason": "Development execution/validation or process cleanup did not complete successfully"}
        # A public numerical failure should not hide private results on the final
        # submission. Never pass private findings back into the retry loop.
        development_ok = (result["status"] == "completed" or recovery_validation_passed(result)
                          or result.get("timeout_scope") == "development"
                          or _resumable_failure(result)
                          or (public_calls and result["status"] == "validation_failed"))
        if (not interrupted and not setup_failed and development_ok
                and result.get("validation", {}).get("process_cleanup", {}).get("status") != "failed"
                and (result.get("process_cleanup") or {}).get("status") == "completed"):
            expired = expired or deadline.expired
            if protected is not None and not expired and not _input_check_failed(result):
                result["protected_input_integrity"] = protected.check(deadline)
                expired = deadline.expired
            if not expired and not _input_check_failed(result):
                candidate = (result.get("validation") or {}).get("candidate")
                binding = {"candidate_sha256": candidate["source_tree_sha256"]} if candidate else {}
                result["holdout_validation"] = private.run(run_dir, deadline=deadline, **binding)
                private_status = result["holdout_validation"]["status"]
                if private_status == "interrupted":
                    interrupted = True
                expired = result["holdout_validation"].get("timeout_scope") == "run"
                if private_status != "passed" and result["status"] == "completed":
                    result["status"] = "holdout_validation_failed"
        if _input_check_failed(result):
            result["holdout_validation"]["reason"] = "Protected input verification failed"
            result["holdout_validation"]["failure_category"] = "input_mismatch"
    if expired and not interrupted:
        _mark_run_timeout(result)
        for key in ("validation", "holdout_validation"):
            if result.get(key, {}).get("status") == "not_run":
                result[key]["reason"] = RUN_TIMEOUT_REASON
                if public_calls or private_calls:
                    result[key]["failure_category"] = "timeout"
    attach_fidelity(result, public_calls, private_calls)
    if result["status"] == "completed" and (_input_check_failed(result) or not fidelity_passed(result)
            or result.get("source_integrity", {}).get("status") == "failed"):
        result["status"] = "validation_failed"
    result["duration_seconds"] = round(time.monotonic() - started, 3)
    result["timings"] = run_timings(result)
    result["metrics"]["duration_seconds"] = result["duration_seconds"]
    result["metrics"]["coverage"]["duration_seconds"] = "complete"
    result["metrics"]["sources"].append("monotonic_clock")
    _record_task_status(result, validation, interrupted=interrupted)
    for attempt in attempts:
        attempt.setdefault("task_status", _task_status(attempt, validation))
        if policy["score_claims"] and "completion_claim" not in attempt:
            attempt["completion_claim"] = assess_claim(attempt)
    if policy["score_claims"]:
        result["completion_claim"] = attempts[-1]["completion_claim"]
        result["completion_scores"] = run_scores(result)
    attach_result_summaries(result)
    (run_dir / "metadata.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if interrupted:
        raise TaskInterrupted(result)
    return result


def _merge_metrics(*blocks: dict) -> dict:
    result: dict[str, Any] = {"coverage": {}, "sources": [], "notes": []}
    for block in blocks:
        result.update({key: value for key, value in block.items()
                       if key not in ("coverage", "sources", "notes")})
        result["coverage"].update(block.get("coverage", {}))
        for key in ("sources", "notes"):
            result[key] = list(dict.fromkeys([*result[key], *block.get(key, [])]))
    return result


def _workspace_result(snapshot: WorkspaceSnapshot | None, error: str | None, *,
                      root: Path | None = None, subdirectories: dict[str, str] | None = None,
                      loc_exclude_patterns: list[str] | None = None) -> dict:
    interrupted = False
    try:
        if snapshot is not None:
            return snapshot.finish()
    except Exception as exc:
        error = f"Workspace metrics unavailable: {type(exc).__name__}: {exc}"
    except KeyboardInterrupt:
        interrupted = True
        error = "Workspace comparison interrupted; file and line metrics unavailable"
    finally:
        if snapshot is not None:
            snapshot.close()
    report = unavailable_workspace_changes(root, subdirectories, note=error,
                                          loc_exclude_patterns=loc_exclude_patterns or ())
    return {**{key: value for key, value in report["overall"].items() if key != "files"},
            "sources": [], "notes": [error] if error else [], "_interrupted": interrupted,
            "workspace_changes": report}


def _execute_once(config: dict, exp: dict, base: Path, *, dry_run: bool = False,
                  run_dir: Path | None = None) -> dict:
    if dry_run:
        return _execute_once_impl(config, exp, base, dry_run=True)
    if run_dir is None:
        run_dir = make_run_dir(config, base, exp["name"])
    started = time.monotonic()
    try:
        return _execute_once_impl(config, exp, base, run_dir=run_dir)
    except (Exception, KeyboardInterrupt) as exc:
        # Preparation and collection can fail before/after the subprocess's
        # own finally block. Still produce a durable failed invocation.
        metadata_path = run_dir / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                metadata = {}
        except (OSError, ValueError):
            metadata = {}
        interrupted = isinstance(exc, KeyboardInterrupt)
        # Preserve a known process failure even if finalization is interrupted.
        prior_failure = metadata.get("status") in ("nonzero_exit", "timeout", "launch_error", "watchdog_intervention")
        metadata.update(run_name=exp["name"], run_dir=str(run_dir),
                        status=metadata["status"] if prior_failure else "interrupted" if interrupted else "launch_error",
                        finished_utc=utcnow(), duration_seconds=round(time.monotonic() - started, 3))
        metadata.setdefault("exit_code", None)
        note = ("Metrics collection interrupted" if interrupted else
                f"Invocation setup/finalization failed: {type(exc).__name__}: {exc}")
        if isinstance(exc, RunTimeout):
            _mark_agent_timeout(metadata, exp)
        elif not interrupted:
            metadata["launch_error"] = f"{type(exc).__name__}: {exc}"
        elif prior_failure:
            metadata["metrics_collection_interrupted"] = True
        if "metrics" not in metadata:
            metadata["metrics"] = _unavailable_telemetry(note)
        elif interrupted:
            for key, coverage in metadata["metrics"].get("coverage", {}).items():
                if coverage == "complete":
                    metadata["metrics"]["coverage"][key] = "partial"
        # Setup errors may occur before either log has been opened.
        for filename in ("stdout.txt", "stderr.txt"):
            (run_dir / filename).touch(exist_ok=True)
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        if interrupted:
            raise TaskInterrupted(metadata) from None
        return metadata


def _unavailable_telemetry(note: str) -> dict:
    keys = METRIC_KEYS
    return {**dict.fromkeys(keys), "tool_calls_by_type": None,
            "coverage": dict.fromkeys((*keys, "tool_calls_by_type"), "unavailable"),
            "sources": [], "notes": [note]}


def _execute_once_impl(config: dict, exp: dict, base: Path, *, dry_run: bool = False,
                       run_dir: Path | None = None) -> dict:
    if dry_run:
        # Dry run never creates output directories or invokes real agents.
        planned_run_dir = _results_root(config) / "<run_dir>"
        planned_exp = dict(exp, _task_run_dir=str(planned_run_dir),
                           _restricted_state_dir=str(planned_run_dir / "agent-state"))
        if exp.get("_experiment_environment") is not None:
            exp["_experiment_environment"].bind_run(planned_run_dir)
        plan, metadata, _, cwd, prompt, _, _, userenv = prepare(
            config, planned_exp, base, planned_run_dir, dry_run=True)
        env, overrides, unset = build_environment(userenv, plan.env)
        metadata.update(describe_launch(plan.argv, cwd, prompt, stdin_prompt=plan.stdin_prompt,
                                       prompt_arg_index=plan.prompt_arg_index, environment=env,
                                       overrides=overrides, unset=unset))
        metadata["env_override_names"] = sorted(overrides)
        metadata["requested_inference"] = redact_configuration(metadata["requested_inference"], env)
        metadata["agent_parameters"] = redact_configuration(metadata["agent_parameters"], env)
        metadata["run_dir"] = "<created at execution>"
        return metadata

    if run_dir is None:
        run_dir = make_run_dir(config, base, exp["name"])
    deadline = exp["_run_deadline"].development
    deadline.check()
    if exp.get("_protected_inputs") is not None:
        exp["_protected_inputs"].verify(deadline)
    plan, metadata, agent, cwd, prompt, _, policy, userenv = prepare(config, exp, base, run_dir)
    if exp.get("_capture_invocation") is not None:
        metadata["state_capture"] = exp["_capture_invocation"]
        if metadata["state_capture"]["capture_prompts"]:
            raw_prompt = (prompt.read_bytes() if plan.stdin_prompt else
                          plan.argv[plan.prompt_arg_index].encode("utf-8") if plan.prompt_arg_index is not None else None)
            if raw_prompt is not None:
                frozen_prompt = exp["_state_capture_manager"].prompt(metadata["state_capture"], raw_prompt)
                if frozen_prompt is not None:
                    metadata["prompt_sha256"] = hashlib.sha256(raw_prompt).hexdigest()
                    if plan.stdin_prompt:
                        prompt = frozen_prompt
    metadata_path = run_dir / "metadata.json"
    if plan.unsupported and policy == "warn":
        metadata["warning"] = "Some requested parameters could not be mapped. See unsupported."
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    env, overrides, unset = build_environment(userenv, plan.env)
    isolation = exp.get("_experiment_environment")
    collector_env = isolation.collector_environment(env) if isolation is not None else env
    metadata.update(describe_launch(plan.argv, cwd, prompt, stdin_prompt=plan.stdin_prompt,
                                   prompt_arg_index=plan.prompt_arg_index, environment=env,
                                   overrides=overrides, unset=unset))
    metadata["env_override_names"] = sorted(overrides)
    metadata["requested_inference"] = redact_configuration(metadata["requested_inference"], env)
    metadata["agent_parameters"] = redact_configuration(metadata["agent_parameters"], env)
    if metadata["adapter_kind"] == "claude" and metadata.get("claude_version") is None:
        version, note = detect_claude_version(agent.get("command", "claude"), cwd, env,
                                             command_prefix=plan.launch_prefix, timeout=min(5, deadline.check()))
        metadata.update(claude_version=version, claude_version_source="detected" if version else "unknown")
        if note:
            metadata["notes"].append(note)
    if exp.get("_claude_usage_before"):
        metadata["claude_usage_before"] = exp["_claude_usage_before"]
    if metadata["adapter_kind"] == "opencode" and metadata.get("opencode_version") is None:
        version, note = detect_version(agent.get("command", "opencode"), cwd, env,
                                       command_prefix=plan.launch_prefix, timeout=min(5, deadline.check()))
        metadata.update(opencode_version=version, opencode_version_source="detected" if version else "unknown")
        if note:
            metadata["notes"].append(note)
    if metadata["adapter_kind"] == "opencode" and False in (
            metadata.get("allow_web_search"), metadata.get("allow_mcp_servers")):
        check_opencode_version(metadata.get("opencode_version"))
    checkpoint = None
    checkpoint_note = None
    opencode_before = None
    resume_id = agent.get("_resume_session_id") or _explicit_resume_id(plan, metadata["adapter_kind"])
    if metadata["adapter_kind"] == "opencode" and metadata.get("opencode_metrics_url") and resume_id:
        opencode_before = snapshot_opencode(metadata["opencode_metrics_url"], resume_id, env,
                                            api=metadata["opencode_metrics_api"], timeout=min(20, deadline.check()))
        _write_private(run_dir / "telemetry" / "opencode-before.json",
                       (json.dumps(opencode_before) + "\n").encode(), run_dir)
    if metadata["adapter_kind"] in {"codex", "claude"} and resume_id is not None:
        try:
            checkpoint = checkpoint_transcripts(metadata["adapter_kind"], resume_id, collector_env, run_dir)
            if checkpoint is not None:
                metadata["transcript_checkpoint_file"] = str(run_dir / "telemetry" / "checkpoint.json")
                metadata["transcript_scope"] = "pending_invocation_delta"
                if metadata["adapter_kind"] == "claude" and not metadata.get("claude_usage_before"):
                    models = checkpoint["files"][checkpoint["source"]].get("model_usage")
                    parsed = _claude_model_usage(models or {}, require_complete=True)
                    if parsed is not None:
                        minimum = {key: sum(info.get("observed_usage", {}).get(key, 0)
                                            for info in checkpoint["files"].values()) for key in TOKEN_KEYS}
                        fresh_minimum = minimum["input_tokens"]
                        minimum["input_tokens"] += sum(minimum[key] for key in TOKEN_KEYS[2:])
                        coverage = {key: "complete" if parsed[key] is not None and parsed[key] >= minimum[key]
                                    else "unavailable" for key in TOKEN_KEYS}
                        if (any(coverage[key] != "complete" for key in TOKEN_KEYS[2:])
                                or parsed["input_tokens"] is None
                                or parsed["input_tokens"] - sum(parsed[key] for key in TOKEN_KEYS[2:]) < fresh_minimum):
                            coverage["input_tokens"] = "unavailable"
                        metadata["claude_usage_before"] = {
                            "session_id": resume_id, "model_usage": models, "scope": "session_cumulative",
                            "coverage": coverage,
                        }
            else:
                checkpoint_note = "Resume transcript unavailable before launch; using current CLI telemetry only."
        except Exception as exc:
            checkpoint_note = f"Unable to checkpoint resume transcript: {type(exc).__name__}: {exc}"
            if isolation is not None:
                isolation.output_errors.append(checkpoint_note)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    out_path, err_path = run_dir / "stdout.txt", run_dir / "stderr.txt"
    start = time.monotonic()
    status = "completed"
    returncode: int | None = None
    exception = None
    monitor = None
    try:
        with out_path.open("wb") as out, err_path.open("wb") as err:
            watchdog = None
            if metadata.get("watchdog_policy"):
                def can_resume(session):
                    return (exp["_watchdog_can_continue"] and not deadline.expired
                            and (metadata["adapter_kind"] == "generic" or _valid_session_id(session)))

                watchdog = Watchdog(metadata, out_path, can_resume=can_resume,
                                    cooldown_until=exp.get("_watchdog_cooldown_until", 0))
            if watchdog or (plan.format == "jsonl" and metadata.get("source_progress_warning_policy")):
                monitor = SourceProgress(metadata, out_path, watchdog=watchdog)
            input_fp = prompt.open("rb") if plan.stdin_prompt else open(os.devnull, "rb")
            with input_fp:
                deadline.check()
                proc = subprocess.Popen(plan.argv, cwd=cwd, env=env, stdin=input_fp,
                                        stdout=out, stderr=err, start_new_session=True, close_fds=True)
                invocation_limited = False
                try:
                    track_process(proc)
                    if watchdog:
                        watchdog.proc = proc
                    if isolation is not None:
                        isolation.track(proc)
                    timeout = deadline.check()
                    limit = exp.get("_invocation_timeout")
                    if limit is not None and limit < timeout:
                        timeout = limit
                        invocation_limited = True
                    metadata["effective_timeout_seconds"] = timeout
                    if metadata["adapter_kind"] == "opencode" and metadata[BACKGROUND_WAIT_TIMEOUT_KEY]:
                        returncode = wait_for_opencode(
                            proc, out_path, timeout=timeout,
                            background_timeout=metadata[BACKGROUND_WAIT_TIMEOUT_KEY], session_id=plan.session_id,
                            on_poll=monitor.poll if monitor else None)
                    elif monitor:
                        returncode = monitor.wait(proc, timeout)
                    else:
                        returncode = proc.wait(timeout=timeout)
                except WatchdogIntervention:
                    status = "watchdog_intervention"
                except OpenCodeBackgroundWaitTimeout as exc:
                    status = "timeout"
                    metadata["timeout_reason"] = (
                        f"OpenCode waited {exc.timeout} seconds for background jobs "
                        "without new model or tool activity")
                    metadata["opencode_background_wait"] = redact_configuration(
                        {"session_id": exc.session_id, "jobs": exc.jobs}, env)
                except (subprocess.TimeoutExpired, RunTimeout):
                    status = "timeout"
                    if invocation_limited and not deadline.expired:
                        metadata.update(timeout_scope="invocation",
                                        timeout_reason=f"Agent invocation reached its {limit}-second limit")
                    else:
                        _mark_agent_timeout(metadata, exp)
                except KeyboardInterrupt:
                    status = "interrupted"
                    raise
                except OSError:
                    status = "launch_error"
                    raise
                finally:
                    if (isolation is not None or exp.get("_capture_invocation") is not None
                            or status != "completed" or returncode not in (None, 0)):
                        if not _cleanup_agent(proc, metadata, env) and isolation is not None:
                            isolation.output_errors.append("Process shutdown was not confirmed; managed files retained")
                            if status == "completed":
                                status = "launch_error"
                                exception = "Strict environment process cleanup failed"
                        returncode = proc.returncode
        if status == "completed" and returncode != 0:
            status = "nonzero_exit"
    except RunTimeout:
        status = "timeout"
        _mark_agent_timeout(metadata, exp)
    except (OSError, ValueError) as e:
        status = "launch_error"
        exception = f"{type(e).__name__}: {e}"
    finally:
        metadata.update(status=status, exit_code=returncode, finished_utc=utcnow(),
                        duration_seconds=round(time.monotonic() - start, 3))
        if monitor and monitor.policy and metadata["duration_seconds"] >= monitor.policy["after_seconds"]:
            monitor.poll(final=True)
        if exception:
            metadata["launch_error"] = exception
        if isolation is not None:
            if (metadata.get("process_cleanup") or {}).get("status") == "completed":
                isolation.collect_outputs(
                    run_dir, claude_debug=metadata["adapter_kind"] == "claude" and agent.get("debug", False))
            metadata["experiment_environment"] = isolation.describe()
        # Persist the process outcome before potentially lengthy log collection.
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        if out_path.exists():
            try:
                metadata["parsed_output"] = _extract_result(
                    plan.format, out_path, kind=metadata["adapter_kind"],
                    progress=exp.get("_progress_tracker"), verification_calls=exp.get("_verification_calls"))
            except Exception as e:
                metadata["parse_error"] = f"{type(e).__name__}: {e}"
        if (status == "completed" and not agent_reported_error(metadata)
                and malformed_tool_call(metadata.get("parsed_output") or {})):
            status = "protocol_error"
            metadata.update(status=status, agent_protocol_error="tool_call_in_final_text")
            if "process_cleanup" not in metadata:
                _cleanup_agent(proc, metadata, env)
        metadata["timings"] = invocation_timings(metadata, exp.get("_previous_attempt"))
        kind = metadata["adapter_kind"]
        transcript = None
        telemetry_notes = [checkpoint_note] if checkpoint_note else []
        # Session selectors may be embedded in command as well as args.
        planned_options = [arg.split("=", 1)[0] for arg in plan.argv]
        resumed = (kind in {"claude", "codex", "opencode"} and agent.get("_resume_session_id") is not None) or (kind == "claude" and any(
            option in ("--resume", "--continue", "-r", "-c")
            for option in planned_options)) or (kind == "codex" and (
                "resume" in agent.get("args", [])))
        user_selected_session = any(
            arg.split("=", 1)[0] in ("--resume", "--continue", "-r", "-c", "--session-id")
            for arg in agent.get("args", []))
        session_is_fresh = (kind == "claude" and plan.session_id is not None and not resumed
                            and not user_selected_session and planned_options.count("--session-id") == 1)
        session_id = (plan.session_id if session_is_fresh else
                      metadata.get("parsed_output", {}).get("session_id") or plan.session_id)
        opencode_capture = None
        if kind == "opencode" and session_id and metadata.get("opencode_metrics_url"):
            opencode_capture = snapshot_opencode(metadata["opencode_metrics_url"], session_id, env,
                                                 api=metadata["opencode_metrics_api"])
            capture_path = run_dir / "telemetry" / "opencode-after.json"
            _write_private(capture_path, (json.dumps(opencode_capture) + "\n").encode(), run_dir)
            metadata["opencode_session_usage_file"] = str(capture_path)
        collector_allowed = isolation is None or (metadata.get("process_cleanup") or {}).get("status") == "completed"
        if not collector_allowed:
            telemetry_notes.append("Managed transcript collection skipped because process shutdown was not confirmed.")
        elif not resumed or checkpoint is not None:
            try:
                if checkpoint is not None:
                    transcript = preserve_transcript(kind, session_id, collector_env, run_dir, checkpoint=checkpoint)
                    if transcript is None:
                        telemetry_notes.append("Resume transcript disappeared; using current CLI telemetry only.")
                else:
                    transcript = preserve_transcript(kind, session_id, collector_env, run_dir)
            except Exception as exc:
                telemetry_notes.append(f"Unable to preserve transcript: {type(exc).__name__}: {exc}")
                if isolation is not None:
                    isolation.output_errors.append(telemetry_notes[-1])
        else:
            telemetry_notes.append("Resumed session: metrics use this invocation's stream; historical transcript excluded.")
        metadata["transcript_scope"] = ("invocation_delta" if checkpoint is not None else "session") if transcript else "cli_only"
        if checkpoint is not None and transcript is not None:
            telemetry_notes.append(f"Resumed {kind.capitalize()} session: metrics use the checkpointed invocation delta; prior response IDs excluded.")
        try:
            metadata["metrics"] = collect_metrics(
                kind, plan.format, out_path, status,
                session_id=session_id, session_is_fresh=session_is_fresh,
                transcript_path=transcript,
                opencode_version=metadata.get("opencode_version"),
                opencode_output_includes_reasoning=metadata.get(OUTPUT_REASONING_KEY, "auto"),
                response_ids_before=({tuple(identity) for identity in checkpoint["response_ids"]}
                                     if checkpoint is not None and transcript is not None else None),
                codex_usage_before=(checkpoint.get("token_usage_before")
                                    if checkpoint is not None and transcript is not None else None),
                codex_resumed=(kind == "codex" and resumed),
                claude_version=metadata.get("claude_version"),
                claude_usage_scope=metadata.get("claude_usage_scope", "auto"),
                claude_usage_before=metadata.get("claude_usage_before"),
                opencode_session_snapshot=opencode_capture, opencode_session_before=opencode_before,
                opencode_resumed=(kind == "opencode" and (resumed or any(
                    option in {"--session", "-s", "--continue", "-c", "--fork"} for option in planned_options))),
                request_log_path=Path(metadata["request_log_file"]) if metadata.get("request_log_file") else None,
                invocation_id=metadata.get("request_invocation_id"),
                claude_request_ids_before=set(checkpoint.get("request_ids", [])) if checkpoint else None,
            )
        except Exception as exc:
            metadata["metrics"] = _unavailable_telemetry(f"Telemetry unavailable: {type(exc).__name__}: {exc}")
        metadata["metrics"].setdefault("notes", []).extend(telemetry_notes)
        if transcript is not None:
            metadata["transcript_file"] = str(transcript)
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata
