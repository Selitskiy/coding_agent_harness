"""Command-line entry point: python -m agent_harness --config experiments.json"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from datetime import datetime
from pathlib import Path

# VS Code's "Debug Python File" launches this file outside its package.
if __name__ == "__main__" and not __package__:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "agent_harness"

from .config import load_config
from .processes import ProcessCleanupError, ProcessRun
from .reporting import configuration_summary
from .retrospective import ASSESSMENT_BASIS
from .runner import (TaskInterrupted, conditional_success_reason, execute, provider_error,
                     recovery_validation_passed)


def _print_configuration(result: dict) -> None:
    print(f"  Agent: {result.get('agent_key', 'unknown')} (kind={result.get('adapter_kind', 'generic')})")
    print(f"  Model: {result.get('model') or 'default'}")
    if result.get("allow_web_search") is False:
        print("  Web search: DISABLED (native tools)")
    elif result.get("allow_web_search") is True:
        print("  Web search: ALLOWED (agent settings apply)")
    if result.get("allow_mcp_servers") is False:
        print("  MCP servers: DISABLED")
    elif result.get("allow_mcp_servers") is True:
        print("  MCP servers: ALLOWED (agent settings apply)")
    print("  Inference: " + json.dumps(result.get("requested_inference", {}), ensure_ascii=False, sort_keys=True))
    print("  Agent parameters: " + json.dumps(result.get("agent_parameters", {}), ensure_ascii=False, sort_keys=True),
          flush=True)


def _include_configuration(result: dict, summary: dict) -> None:
    # Setup errors and early interruptions may precede full runner metadata.
    for key, value in summary.items():
        result.setdefault(key, value)


def _print_launches(result: dict) -> None:
    attempts = result.get("attempts") or [result]
    for index, attempt in enumerate(attempts, start=1):
        label = f"Launch (attempt {index})" if len(attempts) > 1 else "Launch"
        print(f"  {label}:")
        print(f"    Working directory: {attempt.get('cwd') or 'unavailable'}")
        if attempt.get("blocked_paths"):
            print("    Blocked paths: " + json.dumps(attempt["blocked_paths"], ensure_ascii=False))
        print("    Environment overrides: " + json.dumps(
            attempt.get("environment_overrides", {}), ensure_ascii=False, sort_keys=True))
        print("    Environment unset: " + json.dumps(
            sorted(attempt.get("environment_unset", [])), ensure_ascii=False))
        command = attempt.get("launch_command")
        if command:
            redacted = " (redacted)" if attempt.get("launch_redacted") else ""
            print(f"    Command{redacted}: {command}")
        else:
            print("    Command: unavailable (launch preparation did not finish)")


def _elapsed_time(result: dict) -> str:
    duration = result.get("duration_seconds")
    if duration is None:
        duration = result.get("metrics", {}).get("duration_seconds")
    if duration is None:
        return "unknown"
    hours, remainder = divmod(round(duration * 1000), 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{duration:,.3f} seconds ({hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d})"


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
    if validation is not None:
        return "unverified", "task verification incomplete"
    return "unverified", "no independent validation configured"


def _print_task_status(result: dict) -> None:
    agent = _agent_execution(result)
    print(f"  Agent execution: {agent.get('status', 'unavailable')} (exit={agent.get('exit_code')})")
    error = provider_error(agent)
    if error:
        print(f"  Provider error: {error}")
    marker = result.get("successful_marker", agent.get("successful_marker"))
    found = result.get("successful_marker_found", agent.get("successful_marker_found"))
    marker_status = ("FOUND" if found else "MISSING") if marker else "NOT CONFIGURED"
    print(f"  Completion marker: {marker_status} (agent-reported)")
    validation = _validation_result(result)
    if validation is None:
        print("  Validation: NOT CONFIGURED")
    else:
        status = validation.get("status", "not_run")
        label = {"passed": "PASSED", "failed": "FAILED", "timeout": "TIMEOUT",
                 "launch_error": "FAILED (launch_error)", "interrupted": "FAILED (interrupted)",
                 "not_run": "NOT RUN"}.get(status, "NOT RUN")
        exit_code = validation.get("exit_code")
        detail = f" (exit={exit_code})" if exit_code is not None else ""
        print(f"  Validation: {label}{detail}")
        trigger = validation.get("trigger")
        if trigger:
            print(f"  Validation trigger: {trigger}")
        for stream in ("stdout", "stderr"):
            if validation.get(f"{stream}_file"):
                print(f"  Validation {stream}: {validation[f'{stream}_file']}")
    outcome, reason = _task_outcome(result)
    label = {"passed": "SUCCESS", "conditional_success": "Conditional Success",
             "failed": "FAILURE", "unverified": "UNVERIFIED"}[outcome]
    print(f"  Task status: {label} ({reason})")
    assessment = result.get("retrospective_assessment") or {}
    if (assessment.get("schema_version") == 1 and assessment.get("basis") == ASSESSMENT_BASIS
            and assessment.get("task_status") == "conditional_success"):
        print("  Retrospective assessment: Conditional Success "
              "(recorded validator passed; cleanup and post-termination validation unverified)")
        evidence = assessment.get("evidence") or {}
        print(f"  Retrospective evidence: {evidence.get('source')}:{evidence.get('line')}")


def _print_result(name: str, result: dict) -> None:
    print(f"{name}: {result['status']} "
          f"(exit={result['exit_code']}, {result['duration_seconds']}s) "
          f"-> {result['run_dir']}")
    _print_task_status(result)
    if result.get("timeout_reason"):
        print(f"  Timeout: {result['timeout_reason']}")
    _print_report_timestamp()
    print(f"  Elapsed time: {_elapsed_time(result)}")
    print(f"  run_dir: {result['run_dir']}")
    _print_configuration(result)
    _print_launches(result)
    if result.get("unsupported"):
        print("  Unmapped parameters:", ", ".join(result["unsupported"]))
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
              f"modified={value('text_files_modified', summary)}, deleted={value('text_files_deleted', summary)}")
        reasons = ", ".join(f"{reason}={count:,}" for reason, count in
                            sorted((summary.get("loc_excluded_by_reason") or {}).items()))
        breakdown = f" ({reasons})" if reasons else ""
        print(f"{indent}LOC: UTF-8 text only; excluded files={value('loc_excluded_files', summary)}{breakdown}; "
              f"unmeasured files={value('loc_unmeasured_files', summary)}")

    llm_count = (f"LLM steps={value('llm_steps')}"
                 if (result.get("adapter_kind") == "opencode" and "llm_steps" in metrics
                     and metrics.get("coverage", {}).get("llm_calls") != "complete")
                 else f"LLM={value('llm_calls')}")
    print(f"  Calls: {llm_count}, tools={value('tool_calls')}, "
          f"subagents={value('subagents')}")
    if metrics.get("transport_attempts") is not None:
        print(f"  Provider requests: logical={value('llm_requests_started')}, "
              f"responses completed={value('llm_responses_completed')}, transport attempts={value('transport_attempts')}")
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
        print(f"  Tool calls: {value('tool_calls')} total{detail}")
    print(f"  Tokens: input={value('input_tokens')}, output={value('output_tokens')}, "
          f"cache read={value('cache_read_input_tokens')}, cache write={value('cache_creation_input_tokens')}")
    if metrics.get("reported_output_tokens") is not None or metrics.get("reasoning_tokens") is not None:
        print(f"  OpenCode reported tokens: output={value('reported_output_tokens')}, "
              f"reasoning={value('reasoning_tokens')}")
    text_scope = metrics.get("loc_scope") == "utf8_text_only"
    line_label = "text lines" if text_scope else "lines"
    file_label = "all files" if text_scope else "files"
    print(f"  Changes: {line_label} added={value('lines_added')}, removed={value('lines_removed')}; "
          f"{file_label} modified={value('files_modified')}, deleted={value('files_deleted')}, "
          f"created={value('files_created')}")
    loc_info(metrics)
    for label, summary in metrics.get("subdirectories", {}).items():
        paths = ", ".join(summary.get("paths") or [])
        location = f" ({paths})" if paths else ""
        print(f"  Changes [{label}]{location}:")
        text_scope = summary.get("loc_scope") == "utf8_text_only"
        line_label = "Text lines" if text_scope else "Lines"
        file_label = "All files" if text_scope else "Files"
        print(f"    {line_label}: added={value('lines_added', summary)}, removed={value('lines_removed', summary)}")
        print(f"    {file_label}: created={value('files_created', summary)}, modified={value('files_modified', summary)}, "
              f"deleted={value('files_deleted', summary)}")
        loc_info(summary, "    ")
    for note in metrics.get("notes", []):
        print(f"  Metrics note: {note}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run configured coding-agent CLI experiments")
    ap.add_argument("--config", "-c", default="exaamples/experiments.json", help="JSON configuration file")
    ap.add_argument("--list", action="store_true", help="List experiments")
    ap.add_argument("--only", action="append", metavar="NAME", help="Run selected experiment(s); repeatable")
    ap.add_argument("--repeat", type=int, default=1, help="Repeat each selected experiment")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="Override inference setting; supports nested provider_options.foo=VALUE")
    ap.add_argument("--model", help="Override model for selected experiments")
    ap.add_argument("--prompt-file", help="Override prompt file for selected experiments")
    ap.add_argument("--cwd", metavar="DIR",
                    help="Start selected agents in DIR (relative to the configuration file)")
    ap.add_argument("--skip-sandbox-cleanup", action="store_true",
                    help="Reuse an existing sandbox_dir without clearing it or restoring the initial archive")
    ap.add_argument("--skip-process-cleanup", action="store_true",
                    help="Keep previous harness runs alive; this launch is still tracked for future cleanup")
    ap.add_argument("--process-cleanup-grace-seconds", type=float, default=5, metavar="SECONDS",
                    help="Allow previous harness processes SECONDS to stop before SIGKILL (default: 5)")
    ap.add_argument("--block-path", action="append", metavar="DIR",
                    help="Deny agent access to DIR and its contents (Linux/Bubblewrap); repeatable")
    ap.add_argument("--no-web-search", action="store_true",
                    help="Disable native web-search tools, independently of MCP settings")
    ap.add_argument("--no-mcp-servers", action="store_true",
                    help="Disable MCP connections and tools, independently of native web search")
    ap.add_argument("--dry-run", action="store_true", help="Plan command and mappings without invoking agents")
    args = ap.parse_args(argv)
    if args.repeat < 1:
        ap.error("--repeat must be >= 1")
    if not math.isfinite(args.process_cleanup_grace_seconds) or args.process_cleanup_grace_seconds < 0:
        ap.error("--process-cleanup-grace-seconds must be a finite nonnegative number")
    processes = None
    startup_cleanup = None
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
        if matched:
            processes = ProcessRun(Path(__file__).resolve().parent.parent,
                                   grace_seconds=args.process_cleanup_grace_seconds,
                                   skip_cleanup=args.skip_process_cleanup)
            if args.dry_run:
                startup_cleanup = processes.preview()
            else:
                startup_cleanup = processes.start()
                count = len(startup_cleanup.get("terminated_pids", []))
                forced = len(startup_cleanup.get("killed_pids", []))
                print(f"Process cleanup: {startup_cleanup['status']} "
                      f"(SIGTERM={count}, SIGKILL={forced}; coverage={startup_cleanup['coverage']})", flush=True)
        for source in matched:
            experiment = copy.deepcopy(source)
            if overrides:
                from .config import deep_merge
                experiment["inference"] = deep_merge(experiment.get("inference", {}), overrides)
            if args.model is not None:
                experiment["model"] = args.model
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
            for _ in range(args.repeat):
                try:
                    summary = configuration_summary(config, experiment)
                    if not args.dry_run:
                        print(f"{experiment['name']}: starting")
                        _print_configuration(summary)
                    result = execute(config, experiment, base, dry_run=args.dry_run,
                                     skip_sandbox_cleanup=args.skip_sandbox_cleanup)
                    if startup_cleanup is not None:
                        result.setdefault("startup_process_cleanup", startup_cleanup)
                    _include_configuration(result, summary)
                    if args.dry_run:
                        print(json.dumps(result, indent=2, ensure_ascii=False))
                    else:
                        if _task_outcome(result)[0] in {"failed", "conditional_success"}:
                            failed += 1
                        _print_result(experiment["name"], result)
                except TaskInterrupted as exc:
                    _include_configuration(exc.result, summary)
                    _print_result(experiment["name"], exc.result)
                    return 130
                except Exception as exc:
                    failed += 1
                    print(f"{experiment['name']}: ERROR: {exc}", file=sys.stderr)
                    if not args.dry_run:
                        print("  Task status: FAILURE (error)", file=sys.stderr)
                        _print_report_timestamp(file=sys.stderr)
        return 1 if failed else 0
    except ProcessCleanupError as exc:
        print(f"Process cleanup error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    finally:
        if processes is not None:
            try:
                processes.close()
            except OSError as exc:
                print(f"Process tracking finalization error: {exc}", file=sys.stderr)
                return 2


if __name__ == "__main__":
    raise SystemExit(main())
