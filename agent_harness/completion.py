"""Find completion markers in final responses, excluding structured tool output."""
from __future__ import annotations

import json
from pathlib import Path


def agent_reported_error(result: dict) -> bool:
    parsed = result.get("parsed_output") or {}
    return parsed.get("is_error") is True or bool(parsed.get("errors") and parsed.get("is_error") is not False)


def malformed_tool_call(parsed: dict) -> bool:
    """Only inspect terminal assistant text. Tool results and quoted examples are not commands."""
    text = parsed.get("result", parsed.get("final_text"))
    if not isinstance(text, str):
        return False
    text = text.rstrip()
    if not text.endswith("</tool_call>"):
        return False
    # The affected provider also emitted orphan closing tags after otherwise ordinary prose.
    prefix = text.removesuffix("</tool_call>").rstrip(" \t")
    return not prefix or prefix.endswith(("\n", "}")) or "<tool_call>" in prefix


def completion_marker_found(result: dict, stdout_path: Path, marker: str | None) -> bool | None:
    if marker is None:
        return None
    if (result.get("agent_protocol_error") or result.get("timeout_scope") == "invocation"
            or result.get("status") == "watchdog_intervention" or agent_reported_error(result)):
        return False
    fmt = result.get("output_format", "text")
    if fmt == "text":
        return marker in stdout_path.read_text(encoding="utf-8", errors="replace")
    if fmt == "json":
        response = (result.get("parsed_output") or {}).get("result")
        return isinstance(response, str) and marker in response
    response = ""
    terminal_response = None
    message_id = None
    with stdout_path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "result" and isinstance(event.get("result"), str):
                terminal_response = event["result"]
            item = event.get("item")
            if (event.get("type") == "item.completed" and isinstance(item, dict)
                    and item.get("type") == "agent_message" and isinstance(item.get("text"), str)):
                response = item["text"]
            part = event.get("part")
            if (event.get("type") == "text" and isinstance(part, dict)
                    and isinstance(part.get("text"), str)):
                current_id = part.get("messageID")
                if current_id is not None and current_id == message_id:
                    response += part["text"]
                else:
                    response = part["text"]
                message_id = current_id
    return marker in (terminal_response if terminal_response is not None else response)
