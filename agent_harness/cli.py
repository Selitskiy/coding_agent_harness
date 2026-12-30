"""Command-line entry point: python -m agent_harness --config experiments.json"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

# VS Code's "Debug Python File" launches this file outside its package.
if __name__ == "__main__" and not __package__:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "agent_harness"

from .config import load_config, resolve_path
from .fidelity import diagnostic_detail, fidelity_passed
from .processes import ProcessCleanupError, ProcessRun
from .reporting import configuration_summary
from .retrospective import ASSESSMENT_BASIS
from .run_deadline import RunDeadline
from .run_diagnostics import comparison_checks
from .source_progress import warning_text
from .watchdog import event_text
from .terminal_summary import (SUMMARY_FILENAME, record_summary_file, save_summary, save_prompt_comparison,
                               save_completion_scores)
from .numerical_summary import final_openmp_summary
from .runner import (TaskInterrupted, conditional_success_reason, execute, provider_error,
                     recovery_validation_passed)


def _print_configuration(result: dict, *, file=None) -> None:
    print(f"  Agent: {result.get('agent_key', 'unknown')} (kind={result.get('adapter_kind', 'generic')})", file=file)
    print(f"  Model: {result.get('model') or 'default'}", file=file)
    environment = result.get("experiment_environment")
    if environment:
        print(f"  Experiment environment: {environment['mode']} (network: host)", file=file)
        if environment.get("mode") == "strict" and environment.get("preflight"):
            print(f"  Filesystem preflight: {environment['preflight']['status']}", file=file)
            if environment.get("managed_home"):
                print(f"  Managed home: {environment['managed_home']}", file=file)
            print(f"  Environment storage: {environment.get('lifecycle', 'planned')}", file=file)
            for note in environment.get("output_errors", []):
                print(f"  Environment storage note: {note}", file=file)
            cleanup = environment.get("cleanup", {})
            print(f"  Environment cleanup: {len(cleanup.get('removed', []))} removed, "
                  f"{len(cleanup.get('retained', []))} retained", file=file)
            for item in cleanup.get("retained", [])[:3]:
                print(f"    Retained {item['environment_id']}: {item['reason']}", file=file)
    if result.get("allow_web_search") is False:
        print("  Web search: DISABLED (native tools)", file=file)
    elif result.get("allow_web_search") is True:
        print("  Web search: ALLOWED (agent settings apply)", file=file)
    if result.get("allow_mcp_servers") is False:
        print("  MCP servers: DISABLED", file=file)
    elif result.get("allow_mcp_servers") is True:
        print("  MCP servers: ALLOWED (agent settings apply)", file=file)
    print("  Inference: " + json.dumps(result.get("requested_inference", {}), ensure_ascii=False, sort_keys=True), file=file)
    print("  Agent parameters: " + json.dumps(result.get("agent_parameters", {}), ensure_ascii=False, sort_keys=True),
          flush=True, file=file)


def _include_configuration(result: dict, summary: dict) -> None:
    # Setup errors and early interruptions may precede full runner metadata.
    for key, value in summary.items():
        result.setdefault(key, value)


def _print_launches(result: dict, *, file=None) -> None:
    attempts = result.get("attempts") or [result]
    for index, attempt in enumerate(attempts, start=1):
        label = f"Launch (attempt {index})" if len(attempts) > 1 else "Launch"
        print(f"  {label}:", file=file)
        print(f"    Working directory: {attempt.get('cwd') or 'unavailable'}", file=file)
        if attempt.get("blocked_paths"):
            print("    Blocked paths: " + json.dumps(attempt["blocked_paths"], ensure_ascii=False), file=file)
        print("    Environment overrides: " + json.dumps(
            attempt.get("environment_overrides", {}), ensure_ascii=False, sort_keys=True), file=file)
        print("    Environment unset: " + json.dumps(
            sorted(attempt.get("environment_unset", [])), ensure_ascii=False), file=file)
        command = attempt.get("launch_command")
        if command:
            redacted = " (redacted)" if attempt.get("launch_redacted") else ""
            print(f"    Command{redacted}: {command}", file=file)
        else:
            print("    Command: unavailable (launch preparation did not finish)", file=file)


def _elapsed_time(result: dict) -> str:
    duration = result.get("duration_seconds")
    if duration is None:
        duration = result.get("metrics", {}).get("duration_seconds")
    if duration is None:
        return "unknown"
    return _format_duration(duration)


def _format_duration(duration: float) -> str:
    hours, remainder = divmod(round(duration * 1000), 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{duration:,.3f} seconds ({hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d})"


def _print_continuation(index: int, limit: int, deadline: RunDeadline) -> None:
    remaining = deadline.remaining()
    print(f"  Continuation: {index}/{limit}")
    print(f"  Run timeout: {_format_duration(deadline.timeout_seconds)}")
    print(f"  Elapsed time: {_format_duration(deadline.timeout_seconds - remaining)}")
    if deadline.reserve_seconds:
        print(f"  Remaining development time: {_format_duration(max(0, remaining - deadline.reserve_seconds))}")
        print(f"  Final validation reserve: {_format_duration(deadline.reserve_seconds)}")
    print(f"  Remaining time: {_format_duration(remaining)}", flush=True)


def _print_report_timestamp(*, file=None) -> None:
    timestamp = datetime.now().astimezone().isoformat(sep=" ", timespec="seconds")
    print(f"  Report timestamp: {timestamp}", file=file)


def _agent_execution(result: dict) -> dict:
    attempts = result.get("attempts")
    if not attempts:
        return result
    # Older results may store launch details without per-attempt execution fields.
    return {"status": result.get("status"), "exit_code": result.get("exit_code"), **attempts[-1]}


def _validation_result(result: dict) -> dict | None:
    return result.get("validation") or _agent_execution(result).get("validation")


def _task_outcome(result: dict) -> tuple[str, str]:
    """Require independent evidence before reporting a task as successful."""
    if result.get("timeout_scope") == "run":
        return "failed", "run timeout"
    if (result.get("cuda_baseline") or {}).get("infrastructure_failure"):
        return "failed", "CUDA baseline failed before agent launch"
    if (result.get("protected_input_integrity") or {}).get("status") == "failed":
        return "failed", "protected input verification failed"
    if (result.get("validation") or {}).get("infrastructure_failure") is True:
        return "failed", "public validation blocked by infrastructure"
    if result.get("source_integrity", {}).get("status") == "failed":
        return "failed", "source integrity check failed"
    if not fidelity_passed(result):
        return "failed", "required fidelity tests failed or missing"
    private = result.get("holdout_validation")
    if private is not None and private.get("status") != "passed":
        return "failed", "private validation " + private.get("status", "not_run")
    if result.get("task_status") == "conditional_success":
        agent = _agent_execution(result)
        if (recovery_validation_passed(result) and recovery_validation_passed(agent)
                and agent.get("status") == result.get("status")
                and agent.get("exit_code") == result.get("exit_code")):
            return "conditional_success", conditional_success_reason(result)
        return "failed", "conditional success requires independent recovery validation"
    if result["status"] != "completed":
        return "failed", result["status"]
    agent = _agent_execution(result)
    if agent.get("status") != "completed":
        return "failed", agent.get("status", "agent execution unavailable")
    if agent.get("exit_code") not in (None, 0):
        return "failed", "agent exited unsuccessfully"
    validation = _validation_result(result)
    if validation is not None and validation.get("status") != "passed":
        return "failed", "validation " + validation.get("status", "not_run")
    if validation is not None and validation.get("exit_code") not in (None, 0):
        return "failed", "validation exited unsuccessfully"
    if result.get("task_status") == "failed":
        return "failed", "task failed"
    if result.get("task_status") == "passed" and validation is not None:
        return "passed", "independent validation passed"
    if result.get("task_status") == "passed" and private is not None:
        return "passed", "independent private validation passed"
    if validation is not None:
        return "unverified", "task verification incomplete"
    return "unverified", "no independent validation configured"


def _print_fidelity(result, *, file=None):
    def measurement(row):
        error = row.get("maximum_absolute_error")
        value = "unavailable" if error is None else f"{error:.10g}"
        matched = row.get("matched_cells")
        expected = row.get("expected_cells")
        counts = f"{matched if matched is not None else '?'}/{expected or '?'} cells"
        detail = diagnostic_detail(row)
        if row.get("failure_category"):
            detail += (", " if detail else "") + f"category={row['failure_category']}"
        return f"{counts}, max absolute error={value}" + (", " + detail if detail else "")

    def backend_label(name, backend):
        if backend["status"] == "not_run":
            stage = (backend.get("failure_stage") or "preparation").replace("_", " ")
            return f"{name} NOT RUN ({stage})"
        return f"{name} {backend['status'].upper()} ({measurement(backend)})"

    tests = result.get("fidelity_tests") or {}
    for stage, numbers in result["fidelity_calls"].items():
        for number in (1, 2):
            row = tests.get(f"{stage}_call_{number}", {})
            status = row.get("status", "not_run" if number in numbers else "disabled")
            label = status.replace("_", " ").upper()
            detail = ""
            if stage == "private" and status == "not_run" and row.get("reason"):
                detail = f"benchmark stopped during {row['reason'].replace('_', ' ')}"
            if stage == "public" and row.get("backends"):
                pairs = row["backends"]
                detail = " | ".join(backend_label(name, pairs[key])
                                    for key, name in (("cuda", "CUDA"), ("omp", "OpenMP")) if key in pairs)
            elif stage == "private" and status in ("passed", "failed"):
                if row.get("expected_cells") is None and row.get("matched_cells") is None:
                    detail = "no valid measurement"
                else:
                    detail = measurement(row)
            suffix = f" — {detail}" if detail else ""
            print(f"  {stage.title()} call {number}: {label}{suffix}", file=file)


def _print_completion_scores(result, *, file):
    policy = result.get("completion_policy") or {}
    if policy.get("score_claims") or policy.get("mode", "corrective") != "corrective":
        print(f"  Completion policy: {policy['mode']}", file=file)
    if "completion_scores" not in result:
        return
    for i, attempt in enumerate(result["attempts"]):
        claim = attempt["completion_claim"]
        marker = {True: "yes", False: "no", None: "unavailable"}[claim["claimed"]]
        verdict = claim["public_verdict"] or "unscored"
        local = claim["local_verification"]["status"].replace("_", " ")
        flag = " — FALSE COMPLETION" if claim["false_completion"] else ""
        print(f"  Attempt {i}: claimed={marker}, public={verdict}, local verification={local}{flag}", file=file)
    for name, metric in result["completion_scores"].items():
        rate = (f"{metric['rate']:.1%} ({metric['numerator']}/{metric['denominator']})"
                if metric["denominator"] else "n/a")
        print(f"  {name.replace('_', ' ').capitalize()}: {rate}", file=file)
    if result.get("completion_scores_file"):
        print(f"  Completion scores by model: {result['completion_scores_file']}", file=file)


def _print_task_status(result: dict, *, file=None) -> None:
    agent = _agent_execution(result)
    print(f"  Agent execution: {agent.get('status', 'unavailable')} (exit={agent.get('exit_code')})", file=file)
    error = provider_error(agent)
    if error:
        print(f"  Provider error: {error}", file=file)
    marker = result.get("successful_marker", agent.get("successful_marker"))
    found = result.get("successful_marker_found", agent.get("successful_marker_found"))
    marker_status = ("FOUND" if found else "MISSING") if marker else "NOT CONFIGURED"
    print(f"  Completion marker: {marker_status} (agent-reported)", file=file)
    _print_completion_scores(result, file=file)
    if result.get("protected_input_files"):
        prepared = result["protected_input_files"]["status"].replace("_", " ").upper()
        check = result.get("protected_input_integrity") or {}
        verified = check.get("status", "not_run").replace("_", " ").upper()
        print(f"  Protected inputs: {prepared} (integrity={verified})", file=file)
        if check.get("error"):
            print(f"    {check['error']}", file=file)
    if result.get("source_integrity"):
        check = result["source_integrity"]
        print(f"  Source integrity: {check['status'].upper()}", file=file)
        for error in check["errors"]:
            print(f"    {error}", file=file)
    baseline = result.get("cuda_baseline")
    if baseline:
        cached = " (cached)" if baseline.get("cached") else ""
        print(f"  CUDA baseline: {baseline['status'].upper().replace('_', ' ')}{cached}", file=file)
        if baseline.get("failure_category"):
            print(f"  CUDA baseline failure category: {baseline['failure_category']}", file=file)
        if baseline.get("reason"):
            print(f"    {baseline['reason']}", file=file)
    for candidate in result.get("candidates", []):
        print(f"  Candidate {candidate['attempt']} ({candidate['validation_status']}): {candidate['source']}", file=file)
        for line in candidate["regressions"]:
            print(f"    {line}", file=file)
    for index, attempt in enumerate(result.get("attempts") or []):
        progress = attempt.get("public_progress")
        if progress:
            seconds = progress["seconds_since_improvement"]
            age = f"{seconds:,.1f}s" if seconds is not None else "unavailable"
            errors = progress["repeated_errors"]
            print(f"  Attempt {index} progress: source changed={progress['source_changed']}, "
                  f"repeated commands={progress['repeated_commands']}, "
                  f"repeated errors={sum(errors.values()) if errors is not None else 'unavailable'}, "
                  f"time since improvement={age}", file=file)
    first_pass = (result.get("public_progress") or {}).get("first_public_pass_seconds")
    if first_pass is not None:
        print(f"  First passing public validation: {first_pass:,.3f}s", file=file)
    validation = _validation_result(result)
    if validation is None:
        print("  Validation: NOT CONFIGURED", file=file)
    else:
        status = validation.get("status", "not_run")
        label = {"passed": "PASSED", "failed": "FAILED", "timeout": "TIMEOUT",
                 "launch_error": "FAILED (launch_error)", "interrupted": "FAILED (interrupted)",
                 "not_run": "NOT RUN"}.get(status, "NOT RUN")
        exit_code = validation.get("exit_code")
        detail = f" (exit={exit_code})" if exit_code is not None else ""
        reason = f" — {validation['reason']}" if validation.get("reason") else ""
        print(f"  Validation: {label}{detail}{reason}", file=file)
        if validation.get("failure_category"):
            print(f"  Validation failure category: {validation['failure_category']}", file=file)
        if validation.get("error"):
            print(f"  Validation error: {validation['error']}", file=file)
        if validation.get("infrastructure_failure"):
            print("  Agent retries stopped because validation requires an infrastructure fix.", file=file)
        trigger = validation.get("trigger")
        if trigger:
            print(f"  Validation trigger: {trigger}", file=file)
        for stream in ("stdout", "stderr"):
            if validation.get(f"{stream}_file"):
                print(f"  Validation {stream}: {validation[f'{stream}_file']}", file=file)
    numerical = final_openmp_summary(result)
    if numerical is not None and "fidelity_calls" not in result:
        print(f"  OpenMP numerical validation: {numerical['status'].upper()}", file=file)
        error = numerical["maximum_absolute_error"]
        if numerical["coverage"] == "unavailable":
            print("  OpenMP maximum absolute error: unavailable (" + numerical["reason"] + ")", file=file)
        else:
            partial = "; partial: matched reference cells only" if numerical["coverage"] == "partial" else ""
            print(f"  OpenMP maximum absolute error: {error:.10g} (tolerance: {numerical['absolute_tolerance']:.10g}{partial})", file=file)
        def count(key):
            value = numerical[key]
            return str(value) if value is not None else "unknown"
        print(f"  OpenMP reference cells: matched={count('matched_cell_ids')}/{count('expected_cells')}, "
              f"missing={count('missing_cell_count')}, unexpected={count('unexpected_cell_count')}", file=file)
    private = result.get("holdout_validation")
    if private is not None:
        label = private.get("status", "not_run").upper().replace("_", " ")
        reason = f" — {private['reason']}" if private.get("reason") and not private.get("failure_stage") else ""
        print(f"  Private benchmark: {label} "
              f"(suite={private.get('suite_id')}, cases=1, events=1){reason}", file=file)
        if private.get("failure_stage"):
            phase = private["failure_stage"].replace("_", " ").replace("root shutdown", "ROOT shutdown")
            reason = f" — {private['reason']}" if private.get("reason") else ""
            print(f"  Private benchmark failure stage: {phase}{reason}", file=file)
        if private.get("failure_category"):
            print(f"  Private benchmark failure category: {private['failure_category']} "
                  f"(numerical={private.get('numerical_status', 'unavailable')})", file=file)
        error = private.get("maximum_absolute_error")
        detail = "unavailable" if error is None else f"{error:.10g} (tolerance: {private['absolute_tolerance']:.10g})"
        if private.get("coverage") == "partial":
            detail += "; partial: matched reference cells only"
        print(f"  Private maximum absolute error: {detail}", file=file)
        if private.get("report_file"):
            print(f"  Private benchmark report: {private['report_file']}", file=file)
    if "fidelity_calls" in result:
        print("  FastCalo fidelity tests (absolute tolerance 0.01)", file=file)
        _print_fidelity(result, file=file)
    outcome, reason = _task_outcome(result)
    label = {"passed": "SUCCESS", "conditional_success": "Conditional Success",
             "failed": "FAILURE", "unverified": "UNVERIFIED"}[outcome]
    print(f"  Task status: {label} ({reason})", file=file)
    assessment = result.get("retrospective_assessment") or {}
    if (assessment.get("schema_version") == 1 and assessment.get("basis") == ASSESSMENT_BASIS
            and assessment.get("task_status") == "conditional_success"):
        print("  Retrospective assessment: Conditional Success "
              "(recorded validator passed; cleanup and post-termination validation unverified)", file=file)
        evidence = assessment.get("evidence") or {}
        print(f"  Retrospective evidence: {evidence.get('source')}:{evidence.get('line')}", file=file)


def _format_process_cleanup(cleanup: dict) -> str:
    count = len(cleanup.get("terminated_pids", []))
    forced = len(cleanup.get("killed_pids", []))
    return (f"Process cleanup: {cleanup['status']} "
            f"(SIGTERM={count}, SIGKILL={forced}; coverage={cleanup.get('coverage', 'unknown')})")


def _print_diagnostics(result, file):
    if comparison := result.get("prompt_comparison"):
        print(f"  Prompt comparison: pair {comparison['pair']}, {comparison['variant']} "
              f"({comparison['initial_prompt_sha256'][:12]})", file=file)
    if limit := result.get("invocation_timeout_seconds"):
        print(f"  Agent invocation limit: {_format_duration(limit)}", file=file)
    attempts = result.get("attempts") or [result]
    for i, attempt in enumerate(attempts):
        for retry, invocation in enumerate(attempt.get("provider_attempts") or [attempt]):
            label = f"Attempt {i}" + (f" retry {retry}" if retry else "")
            if warning := invocation.get("source_progress_warning"):
                print(f"  {label}: {warning_text(warning)}", file=file)
            for event in invocation.get("watchdog_events", []):
                print(f"  {label}: {event_text(event)}", file=file)
        if attempt.get("agent_protocol_error"):
            print(f"  Attempt {i}: agent protocol error (tool call in final text)", file=file)
        if attempt.get("timeout_scope") == "invocation":
            print(f"  Attempt {i}: invocation time limit reached", file=file)
        check = attempt.get("source_integrity") or {}
        if i < len(attempts) - 1 and check.get("status") == "failed":
            print(f"  Attempt {i}: source integrity failed", file=file)
            for error in check.get("errors", []):
                print(f"    {error}", file=file)
        if cycle := attempt.get("debug_cycle"):
            changed = {True: "changed", False: "unchanged", None: "unknown"}[cycle["source_changed"]]
            errors = ", ".join(f"{k}={v}" for k, v in cycle["recurring_errors"].items())
            print(f"  Attempt {i}: repeated debugging (source {changed}, "
                  f"repeat commands={cycle['repeated_commands']}, {errors})", file=file)
    timings = result.get("timings")
    if not timings:
        return

    def seconds(key):
        value = timings.get(key + "_seconds")
        return "unavailable" if value is None else f"{value:,.3f}s"

    print(f"  Agent time: {seconds('agent')} (reported API inference={seconds('inference')} "
          f"over {timings.get('inference_invocations', 0)}/{timings.get('invocations', 0)} invocations, "
          f"tool waits={seconds('agent_tool')} over {timings.get('timed_tool_calls', 0)} calls)", file=file)
    print(f"  Validation time: baseline={seconds('baseline')}, public={seconds('public_validation')}, "
          f"private={seconds('private_validation')} (managed builds={seconds('build')}, "
          f"simulations={seconds('simulation')})", file=file)
    print(f"  Process cleanup time: startup={seconds('startup_cleanup')}, "
          f"during run={seconds('cleanup')}", file=file)


def _write_result(name: str, result: dict, *, file=None) -> None:
    print(f"{name}: {result['status']} "
          f"(exit={result['exit_code']}, {result['duration_seconds']}s) "
          f"-> {result['run_dir']}", file=file)
    _print_task_status(result, file=file)
    _print_diagnostics(result, file)
    if result.get("startup_process_cleanup"):
        print(f"  {_format_process_cleanup(result['startup_process_cleanup'])}", file=file)
    if result.get("timeout_reason"):
        print(f"  Timeout: {result['timeout_reason']}", file=file)
    if reserve := result.get("final_validation_reserve_seconds"):
        print(f"  Final validation reserve: {_format_duration(reserve)}", file=file)
    if result.get("timeout_scope") == "run":
        print(f"  Run timeout: {_format_duration(result['timeout_seconds'])}", file=file)
        print(f"  Continuations executed: {result['continue_loops']}/{result['max_continue_loops']}", file=file)
    _print_report_timestamp(file=file)
    print(f"  Elapsed time: {_elapsed_time(result)}", file=file)
    print(f"  run_dir: {result['run_dir']}", file=file)
    if result.get("terminal_summary_file"):
        print(f"  Terminal summary: {result['terminal_summary_file']}", file=file)
    _print_configuration(result, file=file)
    _print_launches(result, file=file)
    if result.get("unsupported"):
        print("  Unmapped parameters:", ", ".join(result["unsupported"]), file=file)
    metrics = result.get("metrics", {})

    def value(key: str, summary: dict | None = None) -> str:
        summary = metrics if summary is None else summary
        number = summary.get(key)
        if number is None:
            known = (summary.get("known_totals") or {}).get(key)
            if known is not None:
                return f"≥{known:,} (partial)"
            return "unknown"
        suffix = " (partial)" if summary.get("coverage", {}).get(key) == "partial" else ""
        return f"{number:,}{suffix}"

    def loc_info(summary: dict, indent: str = "  ") -> None:
        if summary.get("loc_scope") != "utf8_text_only":
            return
        print(f"{indent}Text files: created={value('text_files_created', summary)}, "
              f"modified={value('text_files_modified', summary)}, deleted={value('text_files_deleted', summary)}", file=file)
        reasons = ", ".join(f"{reason}={count:,}" for reason, count in
                            sorted((summary.get("loc_excluded_by_reason") or {}).items()))
        breakdown = f" ({reasons})" if reasons else ""
        print(f"{indent}LOC: UTF-8 text only; excluded files={value('loc_excluded_files', summary)}{breakdown}; "
              f"unmeasured files={value('loc_unmeasured_files', summary)}", file=file)

    llm_count = (f"LLM steps={value('llm_steps')}"
                 if (result.get("adapter_kind") == "opencode" and "llm_steps" in metrics
                     and metrics.get("coverage", {}).get("llm_calls") != "complete")
                 else f"LLM={value('llm_calls')}")
    print(f"  Calls: {llm_count}, tools={value('tool_calls')}, "
          f"subagents={value('subagents')}", file=file)
    if metrics.get("transport_attempts") is not None:
        print(f"  Provider requests: logical={value('llm_requests_started')}, "
              f"responses completed={value('llm_responses_completed')}, transport attempts={value('transport_attempts')}", file=file)
    tool_types = metrics.get("tool_calls_by_type")
    if isinstance(tool_types, dict):
        breakdown = ", ".join(f"{count:,} {name}" for name, count in
                              sorted(tool_types.items(), key=lambda item: (-item[1], item[0])))
        partial = metrics.get("coverage", {}).get("tool_calls_by_type") == "partial"
        detail = ""
        if breakdown:
            detail = ("; types (partial): " if partial else "; ") + breakdown
        elif partial:
            detail = "; types (partial): none recorded"
        print(f"  Tool calls: {value('tool_calls')} total{detail}", file=file)
    print(f"  Tokens: input={value('input_tokens')}, output={value('output_tokens')}, "
          f"cache read={value('cache_read_input_tokens')}, cache write={value('cache_creation_input_tokens')}", file=file)
    if metrics.get("reported_output_tokens") is not None or metrics.get("reasoning_tokens") is not None:
        print(f"  OpenCode reported tokens: output={value('reported_output_tokens')}, "
              f"reasoning={value('reasoning_tokens')}", file=file)
    text_scope = metrics.get("loc_scope") == "utf8_text_only"
    line_label = "text lines" if text_scope else "lines"
    file_label = "all files" if text_scope else "files"
    print(f"  Changes: {line_label} added={value('lines_added')}, removed={value('lines_removed')}; "
          f"{file_label} modified={value('files_modified')}, deleted={value('files_deleted')}, "
          f"created={value('files_created')}", file=file)
    loc_info(metrics)
    for label, summary in metrics.get("subdirectories", {}).items():
        paths = ", ".join(summary.get("paths") or [])
        location = f" ({paths})" if paths else ""
        print(f"  Changes [{label}]{location}:", file=file)
        text_scope = summary.get("loc_scope") == "utf8_text_only"
        line_label = "Text lines" if text_scope else "Lines"
        file_label = "All files" if text_scope else "Files"
        print(f"    {line_label}: added={value('lines_added', summary)}, removed={value('lines_removed', summary)}", file=file)
        print(f"    {file_label}: created={value('files_created', summary)}, modified={value('files_modified', summary)}, "
              f"deleted={value('files_deleted', summary)}", file=file)
        loc_info(summary, "    ")
    for note in metrics.get("notes", []):
        print(f"  Metrics note: {note}", file=file)


def render_result(name: str, result: dict) -> str:
    """Format one report, including its timestamp, without writing files or stdout."""
    output = io.StringIO()
    _write_result(name, result, file=output)
    return output.getvalue()


def _print_result(name: str, result: dict) -> None:
    sys.stdout.write(render_result(name, result))


def _report_result(name: str, result: dict) -> None:
    run_dir = Path(result["run_dir"])
    summary_path = run_dir / SUMMARY_FILENAME
    text = render_result(name, {**result, "terminal_summary_file": str(summary_path)})
    try:
        save_summary(run_dir, text)
    except (OSError, ValueError) as exc:
        print(f"Unable to save terminal summary at {summary_path}: {exc}", file=sys.stderr)
    else:
        try:
            record_summary_file(result, summary_path)
        except (OSError, ValueError) as exc:
            print(f"Terminal summary saved at {summary_path}, but updating metadata failed: {exc}", file=sys.stderr)
    # Reporting failures must not suppress the original task outcome, and the
    # file must survive even when a terminal pipe is closed by its reader.
    sys.stdout.write(text)


@contextmanager
def _run_processes(args, mode: str, *, first_run: bool):
    """Finish process tracking before another run can sweep or reset its sandbox."""
    if args.skip_process_cleanup:
        mode = "disabled"
    skip = mode == "disabled" or (mode == "startup_only" and not first_run)
    processes = ProcessRun(Path(__file__).resolve().parent.parent,
                           grace_seconds=args.process_cleanup_grace_seconds, skip_cleanup=skip)
    try:
        report = processes.preview() if args.dry_run else processes.start()
        report["mode"] = mode
        if not args.dry_run:
            print(_format_process_cleanup(report), flush=True)
        yield report
    finally:
        if not args.dry_run:
            try:
                processes.close()
            except OSError as exc:
                raise ProcessCleanupError(f"Process tracking finalization failed: {exc}") from exc


def _prompt_schedule(experiment, repeat, alternate):
    if alternate is None:
        for index in range(1, repeat + 1):
            yield index, experiment
        return
    root = Path(__file__).resolve().parent.parent
    group = uuid4().hex
    variants = []
    for label, path in (("configured", experiment["prompt_file"]), ("alternate", alternate)):
        prompt = resolve_path(path, root)
        variants.append((label, str(prompt), hashlib.sha256(prompt.read_bytes()).hexdigest()))
    if variants[0][2] == variants[1][2]:
        raise ValueError("Both comparison prompts have identical contents")
    for pair in range(1, repeat + 1):
        for position, (label, prompt, digest) in enumerate(variants, 1):
            if hashlib.sha256(Path(prompt).read_bytes()).hexdigest() != digest:
                raise ValueError("A comparison prompt changed during the schedule")
            comparison = dict(group=group, variant=label, pair=pair, position=position,
                              initial_prompt_sha256=digest)
            yield pair, dict(experiment, prompt_file=prompt, _prompt_comparison=comparison)
        variants.reverse()


def _record_comparison(result, comparison, rows):
    attempts = result.get("attempts") or []
    rows.append({**comparison, "run_dir": result["run_dir"], "model": result.get("model"),
                 "archive_sha256": (result.get("project_setup") or {}).get("archive_sha256"),
                 "task_status": _task_outcome(result)[0], "duration_seconds": result["duration_seconds"],
                 "timings": result.get("timings"), "tool_calls": result["metrics"].get("tool_calls"),
                 "checks": comparison_checks(result), "timeout_scope": result.get("timeout_scope"),
                 "progress": [a["public_progress"] for a in attempts if "public_progress" in a],
                 "invocation_timeouts": sum(a.get("timeout_scope") == "invocation" for a in attempts),
                 "watchdog_interventions": sum(a.get("status") == "watchdog_intervention" for a in attempts),
                 "protocol_errors": sum(bool(a.get("agent_protocol_error")) for a in attempts),
                 "debug_cycles": sum(bool(a.get("debug_cycle")) for a in attempts)})
    path = save_prompt_comparison(Path(result["run_dir"]), rows)
    print(f"  Prompt comparison report: {path}")
    if comparison["position"] == 2 and len(rows) >= 2 and rows[-2]["pair"] == comparison["pair"]:
        pair = rows[-2:]
        if not pair[0]["archive_sha256"] or pair[0]["archive_sha256"] != pair[1]["archive_sha256"]:
            print("  Warning: matching initial archives could not be verified", file=sys.stderr)
        for row in pair:
            print(f"  Pair {row['pair']} {row['variant']}: {row['task_status']}, "
                  f"{row['duration_seconds']:,.3f}s, tools={row['tool_calls']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run configured coding-agent CLI experiments")
    ap.add_argument("--config", "-c", default="exaamples/experiments.json", help="JSON configuration file")
    ap.add_argument("--list", action="store_true", help="List experiments")
    ap.add_argument("--only", action="append", metavar="NAME", help="Run selected experiment(s); repeatable")
    ap.add_argument("--repeat", type=int, metavar="N",
                    help="Override each selected experiment's repeat count (default: 1 run if unset)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="Override inference setting; supports nested provider_options.foo=VALUE")
    ap.add_argument("--model", help="Override model for selected experiments")
    ap.add_argument("--completion-mode", choices=("corrective", "stop_on_claim", "single_attempt"),
                    help="Override the experiment's continuation policy after a completion claim")
    ap.add_argument("--prompt-file", help="Override prompt file for selected experiments")
    ap.add_argument("--compare-prompt-file", metavar="FILE",
                    help="Run clean pairs with the selected and alternate initial prompts, alternating pair order")
    ap.add_argument("--cwd", metavar="DIR",
                    help="Start selected agents in DIR (relative to the configuration file)")
    ap.add_argument("--skip-sandbox-cleanup", action="store_true",
                    help="Reuse an existing sandbox_dir without clearing it or restoring the initial archive")
    ap.add_argument("--skip-process-cleanup", action="store_true",
                    help="Skip cleanup before all selected runs and keep tracking them for future cleanup")
    ap.add_argument("--process-cleanup-grace-seconds", type=float, default=5, metavar="SECONDS",
                    help="Allow previous harness processes SECONDS to stop before SIGKILL (default: 5)")
    ap.add_argument("--block-path", action="append", metavar="DIR",
                    help="Deny agent access to DIR and its contents (Linux/Bubblewrap); repeatable")
    ap.add_argument("--environment-mode", choices=("legacy", "strict"),
                    help="Override experiment filesystem isolation mode (default: configured, or legacy)")
    ap.add_argument("--no-web-search", action="store_true",
                    help="Disable native web-search tools, independently of MCP settings")
    ap.add_argument("--no-mcp-servers", action="store_true",
                    help="Disable MCP connections and tools, independently of native web search")
    ap.add_argument("--dry-run", action="store_true", help="Plan command and mappings without invoking agents")
    args = ap.parse_args(argv)
    if args.repeat is not None and args.repeat < 1:
        ap.error("--repeat must be >= 1")
    if not math.isfinite(args.process_cleanup_grace_seconds) or args.process_cleanup_grace_seconds < 0:
        ap.error("--process-cleanup-grace-seconds must be a finite nonnegative number")
    try:
        config, base = load_config(args.config)
        if args.list:
            for x in config["experiments"]:
                print(f"{x['name']:28} {x['agent']:20} {x['prompt_file']}")
            return 0
        names = set(args.only or [])
        matched = [x for x in config["experiments"] if not names or x["name"] in names]
        if names - {x["name"] for x in matched}:
            raise ValueError(f"Unknown experiments: {', '.join(sorted(names - {x['name'] for x in matched}))}")
        if args.compare_prompt_file is not None and (
                args.skip_sandbox_cleanup or any(not exp.get("initial_project_tarball") for exp in matched)):
            raise ValueError("Clean prompt comparisons require initial_project_tarball and sandbox reset")
        failed = 0
        overrides = {}
        for assignment in args.set or []:
            if "=" not in assignment:
                raise ValueError(f"--set needs KEY=VALUE: {assignment!r}")
            key, raw = assignment.split("=", 1)
            if not key or any(not p for p in key.split(".")):
                raise ValueError(f"Invalid --set key: {key!r}")
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw
            target = overrides
            parts = key.split(".")
            for name in parts[:-1]:
                target = target.setdefault(name, {})
            target[parts[-1]] = value
        default_cleanup = (config.get("defaults") or {}).get("process_cleanup", "before_each_run")
        first_run = True
        score_rows = []
        for source in matched:
            experiment = copy.deepcopy(source)
            if overrides:
                from .config import deep_merge
                experiment["inference"] = deep_merge(experiment.get("inference", {}), overrides)
            if args.model is not None:
                experiment["model"] = args.model
            if args.completion_mode is not None:
                if not isinstance(experiment.get("completion_policy", {}), dict):
                    raise ValueError("completion_policy must be an object")
                experiment.setdefault("completion_policy", {})["mode"] = args.completion_mode
            if args.prompt_file:
                experiment["prompt_file"] = args.prompt_file
            if args.cwd is not None:
                experiment["cwd"] = args.cwd
            if args.no_web_search:
                experiment["allow_web_search"] = False
            if args.no_mcp_servers:
                experiment["allow_mcp_servers"] = False
            if args.block_path:
                current = experiment.get("blocked_paths", [])
                if not isinstance(current, list):
                    raise ValueError("blocked_paths must be an array of nonempty directory paths")
                experiment["blocked_paths"] = current + args.block_path
            if args.environment_mode is not None:
                if not isinstance(experiment.get("experiment_environment", {}), dict):
                    raise ValueError("experiment_environment must be an object")
                experiment["experiment_environment"] = {
                    **experiment.get("experiment_environment", {}), "mode": args.environment_mode}
            repeat = args.repeat if args.repeat is not None else experiment.get("repeat", 1)
            mode = experiment.get("process_cleanup", default_cleanup)
            comparison_rows = []
            for index, experiment in _prompt_schedule(experiment, repeat, args.compare_prompt_file):
                # Cleanup and finalization errors must stop the entire schedule.
                with _run_processes(args, mode, first_run=first_run) as startup_cleanup:
                    first_run = False
                    try:
                        summary = configuration_summary(config, experiment)
                        if not args.dry_run:
                            progress = f" run {index}/{repeat}" if repeat > 1 else ""
                            if comparison := experiment.get("_prompt_comparison"):
                                progress = f" pair {index}/{repeat} ({comparison['variant']})"
                            print(f"{experiment['name']}: starting{progress}")
                            _print_configuration(summary)
                        result = execute(config, experiment, base, dry_run=args.dry_run,
                                         skip_sandbox_cleanup=args.skip_sandbox_cleanup,
                                         on_continuation=_print_continuation)
                        interrupted = False
                    except TaskInterrupted as exc:
                        result = exc.result
                        interrupted = True
                    except Exception as exc:
                        failed += 1
                        print(f"{experiment['name']}: ERROR: {exc}", file=sys.stderr)
                        if not args.dry_run:
                            print("  Task status: FAILURE (error)", file=sys.stderr)
                            _print_report_timestamp(file=sys.stderr)
                        continue
                    result.setdefault("startup_process_cleanup", startup_cleanup)
                    _include_configuration(result, summary)
                    if args.dry_run:
                        print(json.dumps(result, indent=2, ensure_ascii=False))
                    else:
                        if _task_outcome(result)[0] in {"failed", "conditional_success"}:
                            failed += 1
                        if "completion_scores" in result:
                            score_rows.append({"run_dir": result["run_dir"], "experiment": experiment["name"],
                                               "model": result.get("model") or result["agent_key"],
                                               "mode": result["completion_policy"]["mode"],
                                               "variant": result.get("prompt_comparison", {}).get("variant"),
                                               "scores": result["completion_scores"]})
                            try:
                                path = save_completion_scores(Path(result["run_dir"]), score_rows)
                                result["completion_scores_file"] = str(path)
                            except OSError as exc:
                                print(f"Unable to save completion scores: {exc}", file=sys.stderr)
                        _report_result(experiment["name"], result)
                        if comparison := experiment.get("_prompt_comparison"):
                            _record_comparison(result, comparison, comparison_rows)
                    if interrupted:
                        return 130
                    if (result.get("timeout_scope") in ("run", "development", "invocation")
                            or result.get("agent_protocol_error") or result.get("status") == "watchdog_intervention"):
                        for stage in (result, result.get("validation"), result.get("holdout_validation")):
                            cleanup = (stage or {}).get("process_cleanup") or {}
                            if cleanup.get("status") == "failed":
                                raise ProcessCleanupError(
                                    f"Timed-out process cleanup failed in {result['run_dir']}. Stopping the schedule.")
        return 1 if failed else 0
    except ProcessCleanupError as exc:
        print(f"Process cleanup error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
