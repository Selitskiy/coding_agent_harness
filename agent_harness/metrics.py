"""Best-effort, deduplicated execution metrics from agent event streams.

Counts describe recorded activity, not billing estimates. Missing information is
None, and coverage distinguishes an exact recorded total from a partial count.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterator

from .opencode_usage import normalize_output, output_rule
from .claude_usage import usage_scope as claude_usage_scope


TOKEN_KEYS = (
    "input_tokens", "output_tokens",
    "cache_read_input_tokens", "cache_creation_input_tokens",
)
OPENCODE_USAGE_KEYS = ("reported_output_tokens", "reasoning_tokens")
METRIC_KEYS = ("llm_calls", "tool_calls", "subagents", *TOKEN_KEYS, "llm_steps", *OPENCODE_USAGE_KEYS,
               "llm_requests_started", "llm_responses_completed", "transport_attempts")


def _empty() -> dict:
    return dict.fromkeys(METRIC_KEYS) | {
        "tool_calls_by_type": None,
        "coverage": dict.fromkeys((*METRIC_KEYS, "tool_calls_by_type"), "unavailable"),
        "sources": [], "notes": [], "metric_sources": {}, "coverage_reasons": {},
    }


def _number(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _events(path: Path, fmt: str, problems: list[str]) -> Iterator[dict]:
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            lines = [stream.read()] if fmt == "json" else stream
            for line in lines:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, RecursionError):
                    problems.append(f"Malformed or truncated telemetry in {path.name}.")
                    continue
                if isinstance(event, dict):
                    if "type" in event and not isinstance(event["type"], str):
                        problems.append(f"Invalid event type in {path.name}.")
                        continue
                    yield event
                else:
                    problems.append(f"Non-object telemetry in {path.name}.")
    except OSError as exc:
        problems.append(f"Unable to read {path.name}: {exc.__class__.__name__}.")


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def _kind(value) -> str:
    return value if isinstance(value, str) else ""


def _finished(status: str, terminal: bool) -> bool:
    # A prior turn may have completed before a later continuation was killed.
    return (status not in {"timeout", "interrupted", "launch_error", "watchdog_intervention"}
            and (terminal or status == "completed"))


def _claude_usage(raw: dict) -> dict:
    fresh = _number(raw.get("input_tokens"))
    read = _number(raw.get("cache_read_input_tokens", 0))
    write = _number(raw.get("cache_creation_input_tokens", 0))
    return {
        "input_tokens": fresh + read + write if None not in (fresh, read, write) else None,
        "output_tokens": _number(raw.get("output_tokens")),
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": write,
    }


def _codex_usage(raw: dict) -> dict:
    return {
        "input_tokens": _number(raw.get("input_tokens")),
        "output_tokens": _number(raw.get("output_tokens")),
        # Codex input_tokens already includes cached input.
        "cache_read_input_tokens": _number(raw.get("cached_input_tokens", 0)),
        "cache_creation_input_tokens": _number(raw.get("cache_write_input_tokens", 0)),
    }


def _sum_usage(usages: list[dict], keys: tuple = TOKEN_KEYS) -> dict:
    return {
        key: sum(u[key] for u in usages) if usages and all(u.get(key) is not None for u in usages) else None
        for key in keys
    }


def _claude_model_usage(raw: dict, *, require_complete: bool = False) -> dict | None:
    if not raw or any(not isinstance(usage, dict) for usage in raw.values()):
        return None
    return _sum_usage([_claude_usage({
        "input_tokens": usage.get("inputTokens"),
        "output_tokens": usage.get("outputTokens"),
        "cache_read_input_tokens": usage.get("cacheReadInputTokens", None if require_complete else 0),
        "cache_creation_input_tokens": usage.get("cacheCreationInputTokens", None if require_complete else 0),
    }) for usage in raw.values()])


def _claude_delta(current: dict, before: dict) -> dict | None:
    """Subtract matching per-model components; resets cannot hide in a sum."""
    if not current or not before:
        return None
    delta = {}
    for model in current.keys() | before.keys():
        now, old = _mapping(current.get(model)), _mapping(before.get(model))
        values = {}
        for key in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"):
            end = _number(now.get(key))
            start = _number(old.get(key)) if model in before else 0
            values[key] = end - start if end is not None and start is not None and end >= start else None
        delta[model] = values
    return _claude_model_usage(delta, require_complete=True)


def _record_usage(records: dict, identity: str | tuple[str | None, str], raw: dict) -> None:
    """Streaming usage can be repeated progressively; retain each field's maximum."""
    if not raw:
        return
    previous = records.setdefault(identity, {})
    for key, value in raw.items():
        numeric = _number(value)
        if numeric is not None:
            previous[key] = max(previous.get(key, 0), numeric)


def _set(result: dict, key: str, value: int | None, coverage: str, *, source: str | None = None,
         reason: str | None = None) -> None:
    result[key] = value
    result["coverage"][key] = coverage if value is not None else "unavailable"
    if value is not None and key in result.get("known_totals", {}):
        result["known_totals"].pop(key)
        if not result["known_totals"]:
            result.pop("known_totals")
    if value is not None and coverage == "complete":
        result["coverage_reasons"].pop(key, None)
    if source:
        result["metric_sources"][key] = source
    if reason:
        result["coverage_reasons"].setdefault(key, []).append(reason)


def _record_tool(records: dict[str, str], identity: str, name, *, fallback: str | None = None) -> None:
    """Retain one name per invocation, enriching unnamed streaming records."""
    name = _kind(name).strip() or fallback or "unknown"
    if identity not in records or records[identity] in ("unknown", fallback):
        records[identity] = name


def _set_tool_calls(result: dict, tools: dict[str, str], coverage: str) -> None:
    _set(result, "tool_calls", len(tools), coverage)
    counts = dict(sorted(Counter(tools.values()).items()))
    result["tool_calls_by_type"] = counts
    result["coverage"]["tool_calls_by_type"] = "partial" if "unknown" in counts else coverage
    if "unknown" in counts:
        result["notes"].append("Some recorded tool calls have no tool name; their type is reported as unknown.")


def _transcripts(path: Path | None) -> list[Path]:
    if path is None:
        return []
    children = path.with_suffix("") / "subagents"
    return [path, *sorted(children.rglob("*.jsonl"))] if children.is_dir() else [path]


def _claude(streams: list[tuple[Path, str]], status: str, result: dict, problems: list[str], *,
            session_id: str | None = None, session_is_fresh: bool = False,
            version: str | None = None, requested_scope: str = "auto", usage_before: dict | None = None,
            response_ids_before: set[tuple[str, str]] | None = None, request_ids_before: set[str] | None = None) -> None:
    requests, children, launches = set(), set(), set()
    tools: dict[str, str] = {}
    resolved_launches = set()
    response_ids = set()
    messages: dict[str, dict] = {}
    message_requests: dict[str, str] = {}
    summary = None
    cumulative_summary = None
    session_summary = None
    latest_models = None
    scope = claude_usage_scope(version, requested_scope)
    snapshot_scope = None
    untrusted_session_summary = False
    terminal = False
    detailed = False
    had_child_files = False
    root_problems = []
    root_activity_after_result = False
    had_root_result = False
    excluded_messages = {identity for _, identity in response_ids_before or set()}
    for index, (path, fmt) in enumerate(streams):
        child_identity = None
        child_launches = set()
        is_child = "subagents" in path.parts
        stream_problems = []
        for event in _events(path, fmt, stream_problems):
            typ = event.get("type")
            if typ in {"assistant", "user", "api-request"} or (typ == "system" and event.get("subtype") == "init"):
                detailed = True
            if is_child and isinstance(event.get("agentId"), str):
                child_identity = event["agentId"]
            parent_call = event.get("parent_tool_use_id") or event.get("parentToolUseID")
            if is_child and isinstance(parent_call, str):
                child_launches.add(parent_call)
            if event.get("hook_event_name") == "SubagentStart" and isinstance(event.get("agent_id"), str):
                children.add(event["agent_id"])
            data = _mapping(event.get("data"))
            if data.get("type") == "agent_progress" and isinstance(data.get("agentId"), str):
                children.add(data["agentId"])
            tool_result = _mapping(event.get("toolUseResult") or event.get("tool_use_result"))
            if isinstance(tool_result.get("agentId"), str):
                children.add(tool_result["agentId"])
                content = _mapping(event.get("message")).get("content")
                for block in content if isinstance(content, list) else []:
                    if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("tool_use_id"), str):
                        resolved_launches.add(block["tool_use_id"])
            if typ == "api-request" and isinstance(event.get("id"), str):
                if event["id"] not in (request_ids_before or set()):
                    if not is_child and had_root_result and event["id"] not in requests:
                        root_activity_after_result = True
                    requests.add(event["id"])
            if typ == "result" or (fmt == "json" and "usage" in event):
                terminal = True
                if not is_child:
                    # Clear every candidate at a later result, including a
                    # malformed result or a reset into a different session.
                    session_summary = None
                    latest_models = None
                    snapshot_scope = None
                    untrusted_session_summary = ("modelUsage" in event or untrusted_session_summary) and (session_is_fresh or scope is not None)
                    summary = cumulative_summary = None
                    had_root_result, root_activity_after_result = True, False
                    if session_id and event.get("session_id") == session_id:
                        latest_models = _mapping(event.get("modelUsage")) or None
                        if session_is_fresh or scope == "invocation":
                            session_summary = _claude_model_usage(latest_models or {}, require_complete=True)
                            snapshot_scope = "invocation"
                            untrusted_session_summary = "modelUsage" in event or untrusted_session_summary
                        elif (scope == "session_cumulative" and usage_before
                              and usage_before.get("session_id") == session_id
                              and usage_before.get("scope") == "session_cumulative"):
                            session_summary = _claude_delta(latest_models or {}, _mapping(usage_before.get("model_usage")))
                            if session_summary:
                                for key in TOKEN_KEYS:
                                    if usage_before.get("coverage", {}).get(key) != "complete":
                                        session_summary[key] = None
                            snapshot_scope = "session_cumulative_delta"
                            untrusted_session_summary = "modelUsage" in event or untrusted_session_summary
                if not is_child and isinstance(event.get("usage"), dict):
                    summary = _claude_usage(event["usage"])
                    cumulative_summary = _claude_model_usage(_mapping(event.get("modelUsage")))
            if typ != "assistant":
                continue
            message = _mapping(event.get("message"))
            mid = message.get("id")
            if isinstance(mid, str) and mid in excluded_messages:
                continue
            if isinstance(mid, str):
                if not is_child and had_root_result and mid not in response_ids:
                    root_activity_after_result = True
                response_ids.add(mid)
                # Retain responses with no usage so their unknown contribution
                # cannot disappear from an otherwise numeric sum.
                messages.setdefault(mid, {})
                _record_usage(messages, mid, _mapping(message.get("usage")))
                if isinstance(event.get("requestRef"), str):
                    message_requests[mid] = event["requestRef"]
            content = message.get("content")
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                if isinstance(block.get("id"), str):
                    _record_tool(tools, block["id"], block.get("name"))
                    if _kind(block.get("name")) in {"Agent", "Task"}:
                        launches.add(block["id"])
        problems.extend(stream_problems)
        if not is_child:
            root_problems.extend(stream_problems)
        if is_child:
            had_child_files = True
            children.add(child_identity or path.stem.removeprefix("agent-"))
            resolved_launches.update(child_launches)
    full = _finished(status, terminal) and not problems
    coverage = "complete" if full else "partial"
    if requests:
        missing_requests = any(ref not in requests for ref in message_requests.values()) or len(response_ids) > len(requests)
        _set(result, "llm_calls", len(requests), "partial" if missing_requests else coverage)
        result["notes"].append("LLM calls count distinct client request records; transport retries are not counted separately.")
    elif response_ids:
        _set(result, "llm_calls", len(response_ids), "partial")
        result["notes"].append("LLM calls count observed responses; requests without a recorded response and transport retries may be missing.")
    if detailed:
        _set_tool_calls(result, tools, coverage)
        if children or not launches:
            _set(result, "subagents", len(children), "partial" if launches - resolved_launches else coverage)
            result["subagent_ids"] = sorted(children)
            if launches - resolved_launches:
                result["notes"].append("Some subagent launch calls could not be matched to child identities; only observed identities are counted.")
        else:
            result["notes"].append("Subagent launch calls were observed without child identities.")
    per_response = _sum_usage([_claude_usage(u) for u in messages.values()]) if messages else None
    # Missing usage in one response must not hide known usage in other
    # responses when checking whether the session total covers the record.
    observed_minimum = _claude_usage({
        key: sum(raw.get(key, 0) for raw in messages.values()) for key in TOKEN_KEYS})
    authoritative = set()
    authoritative_full = _finished(status, terminal) and not root_problems and not root_activity_after_result
    if root_activity_after_result:
        session_summary = None
        untrusted_session_summary = True
    for key in TOKEN_KEYS:
        candidate = (session_summary or {}).get(key)
        valid = candidate is not None and candidate >= observed_minimum[key]
        if key == "input_tokens" and valid:
            valid = all(session_summary.get(component) is not None and session_summary[component] >= observed_minimum[component]
                        for component in TOKEN_KEYS[2:])
            if valid:
                fresh_minimum = sum(_number(raw.get("input_tokens")) or 0 for raw in messages.values())
                valid = candidate - sum(session_summary[component] for component in TOKEN_KEYS[2:]) >= fresh_minimum
        if valid:
            authoritative.add(key)
            _set(result, key, candidate, "complete" if authoritative_full else "partial", source="claude.modelUsage",
                 reason=None if authoritative_full else "Invocation did not finish with intact root telemetry.")
            continue
        usage = per_response or summary
        if not usage:
            continue
        token_coverage = coverage
        reason = None
        if untrusted_session_summary or session_summary is not None:
            token_coverage = "partial"
            reason = "Full session token usage could not be validated for this metric; using recorded response usage."
        elif per_response and summary and per_response.get(key) not in (summary.get(key), (cumulative_summary or {}).get(key)):
            token_coverage = "partial"
            reason = "Per-response usage differs from the session summary for this metric."
        _set(result, key, usage.get(key), token_coverage,
             source="claude.responses" if per_response else "claude.result.usage", reason=reason)
        if usage.get(key) is None and observed_minimum[key] > 0:
            result.setdefault("known_totals", {})[key] = observed_minimum[key]
            result["coverage"][key] = "partial"
        if reason and reason not in result["notes"]:
            result["notes"].append(reason)
    if authoritative:
        result["claude_token_usage_scope"] = snapshot_scope
        result["notes"].append("Tokens use validated full Claude session usage, including internal compaction and auxiliary model calls that may be absent from the LLM request-record count.")
    if latest_models and authoritative_full and scope != "invocation" and (session_is_fresh or scope == "session_cumulative"):
        # Save absolute counters for the next invocation, even if this one had
        # no prelaunch baseline. Consumers validate each component separately.
        absolute = _claude_model_usage(latest_models, require_complete=True) or {}
        valid = {key: "complete" if absolute.get(key) is not None and absolute[key] >= observed_minimum[key]
                 else "unavailable" for key in TOKEN_KEYS}
        if any(valid[key] != "complete" for key in TOKEN_KEYS[2:]):
            valid["input_tokens"] = "unavailable"
        elif absolute.get("input_tokens") is not None:
            fresh_minimum = sum(_number(raw.get("input_tokens")) or 0 for raw in messages.values())
            if absolute["input_tokens"] - sum(absolute[key] for key in TOKEN_KEYS[2:]) < fresh_minimum:
                valid["input_tokens"] = "unavailable"
        result["claude_usage_snapshot"] = {"session_id": session_id, "model_usage": latest_models,
                                           "scope": "session_cumulative", "version": version, "coverage": valid}
    if launches and not had_child_files:
        for key in ("llm_calls", "tool_calls", *TOKEN_KEYS):
            if result[key] is not None and key not in authoritative:
                result["coverage"][key] = "partial"
        result["notes"].append("Subagent activity may be absent unless child transcripts are available.")


CODEX_TOOLS = {"command_execution", "mcp_tool_call", "web_search", "file_change", "collab_tool_call", "image_generation"}


def _codex(streams: list[tuple[Path, str]], status: str, result: dict, problems: list[str], *,
           response_ids_before: set[tuple[str, str]] | None = None,
           codex_usage_before: dict | None = None, codex_resumed: bool = False) -> None:
    excluded_responses = response_ids_before or set()
    item_tools: dict[str, str] = {}
    rollout_tools: dict[str, str] = {}
    child_ids, launches = set(), set()
    resolved_launches = set()
    responses: dict[tuple[str | None, str], dict] = {}
    turn_usage: dict[str, dict] = {}
    detailed = terminal = False
    turn_index = 0
    root_thread = None
    latest_cli_usage = None
    latest_session_usage = None
    for stream_index, (path, fmt) in enumerate(streams):
        own_thread = None
        for event in _events(path, fmt, problems):
            typ = event.get("type")
            payload = _mapping(event.get("payload"))
            if typ == "session_meta" and own_thread is None:
                own_thread = payload.get("id")
                if "subagents" in path.parts and isinstance(own_thread, str):
                    child_ids.add(own_thread)
                elif root_thread is None:
                    root_thread = own_thread
            if typ == "thread.started" and own_thread is None:
                own_thread = event.get("thread_id")
                if root_thread is None:
                    root_thread = own_thread
            if typ in {"thread.started", "turn.started", "item.started", "item.completed", "item.updated", "response_item"}:
                detailed = True
            if typ == "turn.started":
                turn_index += 1
            if typ == "turn.completed":
                terminal = True
                usage = _mapping(event.get("usage"))
                if usage:
                    identity = str(event.get("turn_id") or turn_index)
                    turn_usage[identity] = _codex_usage(usage)
                    if stream_index == len(streams) - 1:
                        latest_cli_usage = _codex_usage(usage)
            if (typ == "event_msg" and payload.get("type") == "token_count"
                    and own_thread == root_thread and "subagents" not in path.parts):
                total = _mapping(payload.get("info")).get("total_token_usage")
                if isinstance(total, dict):
                    latest_session_usage = _codex_usage(total)
            if typ == "token_usage_record" and (own_thread is None or payload.get("thread_id") in (None, own_thread)):
                response_id = payload.get("response_id")
                owner = own_thread or payload.get("thread_id") or root_thread
                owner = owner if isinstance(owner, str) else None
                identity = (owner, response_id)
                if isinstance(response_id, str) and identity not in excluded_responses:
                    responses.setdefault(identity, {})
                    _record_usage(responses, identity, _mapping(payload.get("usage")))
            if typ == "event_msg" and payload.get("type") == "sub_agent_activity":
                identity = payload.get("agent_thread_id")
                if isinstance(identity, str) and identity != root_thread:
                    child_ids.add(identity)
            item = _mapping(event.get("item"))
            if isinstance(item.get("id"), str) and _kind(item.get("type")) in CODEX_TOOLS:
                name = _kind(item.get("tool")) or _kind(item.get("name"))
                _record_tool(item_tools, item["id"], name, fallback=item["type"])
                if item.get("type") == "collab_tool_call" and item.get("tool") == "spawn_agent":
                    launches.add(item["id"])
                    receivers = item.get("receiver_thread_ids")
                    for identity in receivers if isinstance(receivers, list) else []:
                        if isinstance(identity, str):
                            child_ids.add(identity)
                            resolved_launches.add(item["id"])
            if typ != "response_item":
                continue
            call_id = payload.get("call_id")
            if _kind(payload.get("type")) in {"function_call", "custom_tool_call"} and isinstance(call_id, str):
                _record_tool(rollout_tools, call_id, payload.get("name"))
                if payload.get("name") == "spawn_agent":
                    launches.add(call_id)
            if _kind(payload.get("type")) in {"web_search_call", "image_generation_call", "computer_call"} and isinstance(payload.get("id"), str):
                _record_tool(rollout_tools, payload["id"], payload["type"].removesuffix("_call"))
            if payload.get("type") == "function_call_output" and isinstance(call_id, str) and call_id in launches:
                output = payload.get("output")
                try:
                    output = json.loads(output) if isinstance(output, str) else output
                except ValueError:
                    output = None
                output = _mapping(output)
                identity = output.get("agent_id") or output.get("thread_id")
                if isinstance(identity, str):
                    child_ids.add(identity)
                    resolved_launches.add(call_id)
    coverage = "complete" if _finished(status, terminal) and not problems else "partial"
    if responses:
        _set(result, "llm_calls", len(responses), "partial")
        result["notes"].append("LLM calls count recorded model responses; failed requests and transport retries may be missing.")
    else:
        result["notes"].append("Codex turn events do not identify each model request; LLM call count is unavailable without response telemetry.")
    if detailed:
        _set_tool_calls(result, rollout_tools or item_tools, coverage)
        if rollout_tools and len(item_tools) > len(rollout_tools):
            result["coverage"]["tool_calls"] = "partial"
            result["notes"].append("The rollout contains fewer tool calls than the CLI stream; its recorded call count may be incomplete.")
    if child_ids:
        _set(result, "subagents", len(child_ids), coverage)
        result["subagent_ids"] = sorted(child_ids)
        if launches - resolved_launches and len(child_ids) < len(launches):
            result["coverage"]["subagents"] = "partial"
    elif rollout_tools and not launches:
        _set(result, "subagents", 0, coverage)
        result["subagent_ids"] = []
    usages = [_codex_usage(u) for u in responses.values()] if responses else list(turn_usage.values())
    totals = _sum_usage(usages)
    before = _codex_usage(codex_usage_before) if codex_usage_before is not None else {}
    cli_delta = {key: latest_cli_usage[key] - before[key]
                 if latest_cli_usage and latest_cli_usage.get(key) is not None and before.get(key) is not None
                 and latest_cli_usage[key] >= before[key] else None for key in TOKEN_KEYS}
    root_usages = [_codex_usage(value) for identity, value in responses.items()
                   if not child_ids or identity[0] == root_thread]
    recorded, reported = _sum_usage(root_usages), _sum_usage(list(turn_usage.values()))
    scopes = {}
    for key in TOKEN_KEYS:
        value, token_coverage, reason = totals[key], coverage, None
        source = "codex.responses" if responses else "codex.turn_usage"
        if responses and turn_usage:
            if recorded[key] is None and not child_ids and not codex_resumed and reported[key] is not None:
                value = reported[key]
                source = "codex.turn_usage"
                scopes[key] = "invocation"
            elif (recorded[key] is None and not child_ids and cli_delta[key] is not None
                  and (latest_session_usage or {}).get(key) == latest_cli_usage.get(key)):
                value = cli_delta[key]
                source = "codex.session_counter_delta"
                scopes[key] = "session_cumulative_delta"
            elif recorded[key] is not None and recorded[key] == reported[key]:
                scopes[key] = "invocation"
            elif recorded[key] is not None and recorded[key] == cli_delta[key]:
                scopes[key] = "session_cumulative_delta"
            else:
                token_coverage = "partial"
                reason = "Recorded response usage differs from the CLI turn total for this metric."
        elif not responses and codex_usage_before is not None and latest_cli_usage is not None:
            if cli_delta[key] is not None and (latest_session_usage or {}).get(key) == latest_cli_usage.get(key):
                value = cli_delta[key]
                source = "codex.session_counter_delta"
                scopes[key] = "session_cumulative_delta"
            else:
                value, token_coverage = None, "partial"
                reason = "CLI token scope could not be reconciled with the resume checkpoint; cumulative history was excluded."
        elif not responses and codex_resumed:
            value, token_coverage = None, "partial"
            reason = "Cumulative Codex token usage has no verified resume baseline; per-invocation totals are unavailable."
        _set(result, key, value, token_coverage, source=source, reason=reason)
        if reason and reason not in result["notes"]:
            result["notes"].append(reason)
    if scopes:
        # Zero/unchanged components may match both forms. Resolve those using
        # components which actually establish cumulative scope.
        if "session_cumulative_delta" in scopes.values():
            for key in scopes:
                if recorded[key] is not None and recorded[key] == cli_delta[key]:
                    scopes[key] = "session_cumulative_delta"
        unique = set(scopes.values())
        result["codex_cli_token_usage_scope"] = next(iter(unique)) if len(unique) == 1 else "per_metric"
        result["metric_scopes"] = scopes
        if "session_cumulative_delta" in unique:
            result["notes"].append("CLI token totals are session-cumulative; checkpoint-relative usage matches recorded responses.")
    if launches and not any("subagents" in p.parts for p, _ in streams):
        for key in ("llm_calls", "tool_calls", *TOKEN_KEYS):
            if result[key] is not None:
                result["coverage"][key] = "partial"
        result["notes"].append("Subagent usage may be missing because child transcripts are unavailable.")


def _opencode(streams: list[tuple[Path, str]], status: str, result: dict, problems: list[str], *,
              session_id: str | None, version: str | None, output_includes_reasoning: bool | str) -> None:
    steps, children, launches = {}, set(), set()
    starts = set()
    started_messages, finished_messages = set(), set()
    tools: dict[str, str] = {}
    detailed = False
    ambiguous_output = False
    uncertain_identity = False
    sequence = 0
    failed = False
    mode, rule_source = output_rule(version, output_includes_reasoning)
    for path, fmt in streams:
        for event in _events(path, fmt, problems):
            typ = event.get("type")
            part = _mapping(event.get("part"))
            event_session = event.get("sessionID") or part.get("sessionID")
            if isinstance(event_session, str):
                if session_id is None:
                    session_id = event_session
                elif event_session != session_id:
                    continue
            if event.get("parent_tool_use_id"):
                continue
            if typ == "error":
                failed = True
            if typ in {"step_start", "step_finish", "tool_use", "text", "reasoning"}:
                detailed = True
            if typ == "step_start":
                part_id = part.get("id") or part.get("partID")
                identity = part_id or part.get("messageID")
                if not isinstance(part_id, str) or not part_id:
                    uncertain_identity = True
                if isinstance(identity, str) and identity:
                    starts.add(identity)
                else:
                    uncertain_identity = True
                if isinstance(part.get("messageID"), str):
                    started_messages.add(part["messageID"])
            if typ == "tool_use":
                tool_name = _kind(part.get("tool"))
                identity = part.get("callID") or part.get("id")
                if isinstance(identity, str):
                    _record_tool(tools, identity, tool_name)
                    if tool_name in {"task", "subagent"}:
                        launches.add(identity)
                state = _mapping(part.get("state"))
                metadata = _mapping(state.get("metadata"))
                child = metadata.get("sessionId") or metadata.get("sessionID")
                if tool_name in {"task", "subagent"} and isinstance(child, str):
                    children.add(child)
            if typ != "step_finish":
                continue
            sequence += 1
            if isinstance(part.get("messageID"), str):
                finished_messages.add(part["messageID"])
            raw = _mapping(part.get("tokens"))
            cache = _mapping(raw.get("cache"))
            read, write = _number(cache.get("read", 0)), _number(cache.get("write", 0))
            fresh, output, reasoning = _number(raw.get("input")), _number(raw.get("output")), _number(raw.get("reasoning"))
            total_input = fresh + read + write if None not in (fresh, read, write) else None
            total = _number(raw.get("total"))
            normalized, ambiguous = normalize_output(output, reasoning, total_input, total, mode)
            ambiguous_output |= (ambiguous or ("total" in raw and total is None)
                                 or ("reasoning" in raw and reasoning is None))
            part_id = part.get("id") or part.get("partID")
            identity = part_id or part.get("messageID")
            if not isinstance(part_id, str) or not part_id:
                uncertain_identity = True
            if not isinstance(identity, str) or not identity:
                identity = f"unidentified-step-{sequence}"
                uncertain_identity = True
            usage = {"input_tokens": total_input, "output_tokens": normalized,
                     "reported_output_tokens": output, "reasoning_tokens": reasoning,
                     "cache_read_input_tokens": read, "cache_creation_input_tokens": write}
            if identity in steps and steps[identity] != usage:
                problems.append("Conflicting usage for a duplicate OpenCode step; the latest record is retained.")
            steps[identity] = usage
    unfinished = len(starts) > len(steps) or bool(started_messages - finished_messages)
    coverage = ("complete" if status == "completed" and not problems and not failed
                and not unfinished and not uncertain_identity else "partial")
    if steps:
        _set(result, "llm_calls", len(steps), "partial")
        _set(result, "llm_steps", len(steps), "partial" if uncertain_identity else coverage)
        result["llm_steps_scope"] = "root_session_cli_stream"
        result["notes"].append("OpenCode llm_steps counts recorded root-session steps. Legacy llm_calls remains partial because auxiliary or failed provider requests may be absent.")
        for key, value in _sum_usage(list(steps.values()), (*TOKEN_KEYS, *OPENCODE_USAGE_KEYS)).items():
            _set(result, key, value, "partial" if key == "output_tokens" and ambiguous_output else coverage)
        if mode is not None:
            convention = "includes" if mode else "excludes"
            result["notes"].append(f"OpenCode output convention from {rule_source}: reported output {convention} reasoning.")
    if unfinished:
        result["notes"].append("OpenCode has unfinished model steps; recorded step usage is incomplete.")
    if uncertain_identity:
        result["notes"].append("Some OpenCode steps lack stable identities and cannot be reliably deduplicated.")
    if detailed:
        _set_tool_calls(result, tools, coverage)
        if children or not launches:
            _set(result, "subagents", len(children), coverage)
            result["subagent_ids"] = sorted(children)
    if ambiguous_output:
        result["notes"].append("OpenCode output accounting is unknown or inconsistent; output_tokens is partial. Raw output and reasoning counts are preserved separately.")
    if launches:
        for key in ("llm_calls", "tool_calls", *TOKEN_KEYS, *OPENCODE_USAGE_KEYS):
            if result[key] is not None:
                result["coverage"][key] = "partial"
        result["notes"].append("OpenCode root CLI events may omit calls and tokens inside child sessions.")


def _opencode_sessions(result: dict, captured: dict, before: dict | None, *, resumed: bool,
                       status: str, version: str | None, output_includes_reasoning: bool | str) -> None:
    """Use one session-tree capture instead of adding it to overlapping CLI totals."""
    result["notes"].extend(captured.get("notes", []))
    if not captured.get("records") and not captured.get("complete"):
        return
    if resumed and (not before or before.get("root_session_id") != captured.get("root_session_id")
                    or before.get("api") != captured.get("api") or not before.get("complete")):
        result["notes"].append("OpenCode session usage has no verified prelaunch baseline; historical usage was excluded.")
        return
    old = {(item["session_id"], item["message_id"]): item for item in (before or {}).get("records", [])}
    records, conflicts = {}, set()
    mode, _ = output_rule(version, output_includes_reasoning)

    def usage(item):
        raw = _mapping(item.get("tokens"))
        cache = _mapping(raw.get("cache"))
        fresh, read, write = (_number(raw.get("input")), _number(cache.get("read")), _number(cache.get("write")))
        input_tokens = fresh + read + write if None not in (fresh, read, write) else None
        output, ambiguous = normalize_output(_number(raw.get("output")), _number(raw.get("reasoning")),
                                             input_tokens, _number(raw.get("total")), mode)
        return {"input_tokens": input_tokens, "output_tokens": output,
                "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
                "reported_output_tokens": _number(raw.get("output")), "reasoning_tokens": _number(raw.get("reasoning"))}, ambiguous

    ambiguous_output = False
    seen = set()
    for item in captured.get("records", []):
        identity = (item["session_id"], item["message_id"])
        seen.add(identity)
        current, ambiguous = usage(item)
        if identity in old:
            if item == old[identity]:
                continue
            previous, _ = usage(old[identity])
            # Completed usage records are immutable. A rewritten history must
            # not silently become an authoritative invocation delta.
            conflicts.update(TOKEN_KEYS)
            current = {key: value - previous[key] if value is not None and previous[key] is not None
                       and value >= previous[key] else None for key, value in current.items()}
        ambiguous_output |= ambiguous
        if identity in records:
            conflicts.update(key for key, value in current.items() if records[identity].get(key) != value)
        records[identity] = current
    if old.keys() - seen:
        conflicts.update(TOKEN_KEYS)
    complete = captured.get("complete") and status == "completed"
    keys = (*TOKEN_KEYS, *OPENCODE_USAGE_KEYS)
    totals = _sum_usage(list(records.values()), keys) if records else dict.fromkeys(keys, 0)
    for key in keys:
        candidate = totals[key]
        if candidate is None:
            if result.get(key) is not None:
                result["coverage"][key] = "partial"
            result["coverage_reasons"].setdefault(key, []).append("Some OpenCode session records lack this usage component.")
            continue
        observed = result.get(key)
        if observed is None:
            observed = result.get("known_totals", {}).get(key)
        if observed is not None and candidate < observed:
            result["coverage"][key] = "partial"
            result["coverage_reasons"].setdefault(key, []).append("OpenCode session usage is below the observed CLI usage.")
            continue
        coverage = "complete" if complete and key not in conflicts and not (key == "output_tokens" and ambiguous_output) else "partial"
        _set(result, key, candidate, coverage, source="opencode.session_tree",
             reason=None if coverage == "complete" else "OpenCode session usage is incomplete, rewritten, or ambiguous for this metric.")
    result["opencode_token_usage_scope"] = "invocation_session_tree"
    result["notes"].append("Token totals use the captured OpenCode session tree; overlapping CLI usage is not added again.")


def collect_metrics(kind: str, fmt: str, stdout_path: Path, status: str, *,
                    session_id: str | None = None, transcript_path: Path | None = None,
                    session_is_fresh: bool = False, opencode_version: str | None = None,
                    opencode_output_includes_reasoning: bool | str = "auto",
                    response_ids_before: set[tuple[str, str]] | None = None,
                    codex_usage_before: dict | None = None, codex_resumed: bool = False,
                    claude_version: str | None = None, claude_usage_scope: str = "auto",
                    claude_usage_before: dict | None = None,
                    opencode_session_snapshot: dict | None = None, opencode_session_before: dict | None = None,
                    opencode_resumed: bool = False, request_log_path: Path | None = None,
                    invocation_id: str | None = None, claude_request_ids_before: set[str] | None = None) -> dict:
    """Read recorded activity without changing logs or inferring missing counts.

    Set session_is_fresh only for a new harness-owned session_id. That permits
    Claude's final cumulative modelUsage to include internal auxiliary usage
    without also counting history from earlier invocations.
    """
    result = _empty()
    problems: list[str] = []
    if fmt not in {"json", "jsonl", "stream-json"} and transcript_path is None and request_log_path is None:
        result["notes"].append("This adapter did not emit structured telemetry.")
        return result
    streams = [(p, "jsonl") for p in _transcripts(transcript_path)]
    if fmt in {"json", "jsonl", "stream-json"}:
        streams.append((stdout_path, "json" if fmt == "json" else "jsonl"))
    result["sources"] = [str(p) for p, _ in streams if p.is_file()]
    if kind == "claude":
        _claude(streams, status, result, problems, session_id=session_id, session_is_fresh=session_is_fresh,
                version=claude_version, requested_scope=claude_usage_scope, usage_before=claude_usage_before,
                response_ids_before=response_ids_before, request_ids_before=claude_request_ids_before)
    elif kind == "codex":
        _codex(streams, status, result, problems, response_ids_before=response_ids_before,
               codex_usage_before=codex_usage_before, codex_resumed=codex_resumed)
    elif kind == "opencode":
        _opencode(streams, status, result, problems, session_id=session_id, version=opencode_version,
                  output_includes_reasoning=opencode_output_includes_reasoning)
    else:
        # A generic CLI can reuse a structured final usage shape, but its call
        # and child-agent semantics cannot be guessed safely.
        summary = None
        for path, stream_fmt in streams:
            for event in _events(path, stream_fmt, problems):
                if isinstance(event.get("usage"), dict):
                    summary = _claude_usage(event["usage"])
        if summary:
            for key, value in summary.items():
                _set(result, key, value, "complete" if status == "completed" and not problems else "partial")
        result["notes"].append("Generic adapters have no standard call or subagent telemetry.")
    if problems:
        result["notes"].extend(dict.fromkeys(problems))
        for key in METRIC_KEYS:
            if (result[key] is not None and not (result["metric_sources"].get(key) == "claude.modelUsage"
                                                 and result["coverage"][key] == "complete")):
                result["coverage"][key] = "partial"
    if kind == "opencode" and opencode_session_snapshot is not None:
        _opencode_sessions(result, opencode_session_snapshot, opencode_session_before, resumed=opencode_resumed,
                           status=status, version=opencode_version, output_includes_reasoning=opencode_output_includes_reasoning)
    if request_log_path is not None and invocation_id is not None:
        from .request_telemetry import apply_request_metrics
        apply_request_metrics(result, request_log_path, invocation_id)
    if result["tool_calls_by_type"] is not None and result["coverage"]["tool_calls"] != "complete":
        result["coverage"]["tool_calls_by_type"] = "partial"
    for key, coverage in result["coverage"].items():
        if result.get(key) is not None:
            result["metric_sources"].setdefault(key, f"{kind}.events")
        if coverage != "complete":
            result["coverage_reasons"].setdefault(key, [
                *dict.fromkeys(problems),
                f"Invocation status: {status}." if status != "completed" else "Complete telemetry for this metric is unavailable.",
            ])
    return result


def aggregate_metrics(attempts: list[dict]) -> dict:
    """Sum invocation metrics exactly once, preserving unknown contributions."""
    result = _empty()
    if any(item.get("llm_steps_scope") for item in attempts):
        result["llm_steps_scope"] = "root_session_cli_stream"
    known_totals = {}
    for key in METRIC_KEYS:
        values = [item.get(key) for item in attempts]
        known = [v for v in values if _number(v) is not None]
        if known and len(known) == len(values):
            coverage = "complete" if all(item.get("coverage", {}).get(key) == "complete" for item in attempts) else "partial"
            _set(result, key, sum(known), coverage)
        elif known:
            known_totals[key] = sum(known)
            result["coverage"][key] = "partial"
        # Retry metrics may already be aggregates with an unknown total. Carry
        # their recorded subtotals through the outer continuation aggregate.
        nested = [(item.get("known_totals") or {}).get(key) for item in attempts if item.get(key) is None]
        nested = [value for value in nested if _number(value) is not None]
        if nested:
            known_totals[key] = sum(known) + sum(nested)
            result["coverage"][key] = "partial"
        sources = list(dict.fromkeys(item.get("metric_sources", {}).get(key) for item in attempts
                                     if item.get("metric_sources", {}).get(key)))
        if sources:
            result["metric_sources"][key] = sources[0] if len(sources) == 1 else "multiple_attempt_sources"
        reasons = list(dict.fromkeys(reason for item in attempts
                                    for reason in item.get("coverage_reasons", {}).get(key, [])))
        if result["coverage"][key] != "complete":
            result["coverage_reasons"][key] = reasons or ["Some attempts have missing or partial coverage."]
    tool_types: Counter[str] = Counter()
    type_coverages = []
    for item in attempts:
        counts = item.get("tool_calls_by_type")
        if counts is None and item.get("tool_calls") == 0:
            counts = {}
        if not isinstance(counts, dict) or any(
            not isinstance(name, str) or _number(count) is None for name, count in counts.items()
        ):
            continue
        tool_types.update(counts)
        type_coverages.append(item.get("coverage", {}).get("tool_calls_by_type",
                                                         item.get("coverage", {}).get("tool_calls")))
    if type_coverages:
        result["tool_calls_by_type"] = dict(sorted(tool_types.items()))
        result["coverage"]["tool_calls_by_type"] = (
            "complete" if len(type_coverages) == len(attempts)
            and all(coverage == "complete" for coverage in type_coverages) else "partial"
        )
        if len(type_coverages) < len(attempts):
            result["notes"].append("Tool-call types are unavailable for some attempts; the breakdown contains only recorded counts.")
    def child_subtotal(item: dict) -> int | None:
        count = _number(item.get("subagents"))
        return count if count is not None else _number((item.get("known_totals") or {}).get("subagents"))

    child_attempts = [item for item in attempts if child_subtotal(item) is not None]
    if child_attempts and all(
        isinstance(item.get("subagent_ids"), list)
        and all(isinstance(identity, str) for identity in item["subagent_ids"])
        and len(set(item["subagent_ids"])) == child_subtotal(item)
        for item in child_attempts
    ):
        identities = sorted({identity for item in child_attempts for identity in item["subagent_ids"]})
        result["subagent_ids"] = identities
        if len(child_attempts) == len(attempts) and all(item.get("subagents") is not None for item in child_attempts):
            coverage = "complete" if all(item.get("coverage", {}).get("subagents") == "complete" for item in attempts) else "partial"
            _set(result, "subagents", len(identities), coverage)
        else:
            known_totals["subagents"] = len(identities)
    elif len(attempts) > 1 and any(child_subtotal(item) > 0 for item in child_attempts):
        result["coverage"]["subagents"] = "partial"
        if result["subagents"] is None:
            # Without identities, overlapping resumed children cannot safely
            # be added into a lower bound. Retain the largest known subtotal.
            known_totals["subagents"] = max(child_subtotal(item) for item in child_attempts)
        result["notes"].append("Subagent identities are unavailable for some attempts; their summed counts may include resumed children more than once.")
    if known_totals:
        result["known_totals"] = known_totals
        result["notes"].append("Some attempts have unknown metrics; known_totals contains only their recorded subtotals.")
    for field in ("sources", "notes"):
        result[field] = list(dict.fromkeys([*result[field], *(value for item in attempts for value in item.get(field, []))]))
    return result
