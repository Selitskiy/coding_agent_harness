"""Provider-dispatch instrumentation for custom agent/SDK wrappers.

The runner supplies a fresh log and invocation ID when request_telemetry=true.
Wrap every logical request (including auxiliary/child requests); group retries
under the same request_id and assign each transport attempt its own attempt_id.
No prompts, credentials, or response text are recorded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4


class RequestRecorder:
    def __init__(self, path: str | Path | None = None, invocation_id: str | None = None):
        self.path = Path(path or os.environ["AGENT_HARNESS_REQUEST_LOG"])
        self.invocation_id = invocation_id or os.environ["AGENT_HARNESS_INVOCATION_ID"]

    def emit(self, event: str, **fields) -> None:
        record = {**fields, "type": event, "invocation_id": self.invocation_id}
        payload = (json.dumps(record, separators=(",", ":")) + "\n").encode()
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self.path, flags, 0o600)
        try:
            # One append per event allows multiple task-owned workers to share
            # the ledger without interleaving Python-buffered writes.
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            os.fchmod(descriptor, 0o600)
            offset = 0
            while offset < len(payload):
                offset += os.write(descriptor, payload[offset:])
        finally:
            os.close(descriptor)

    def start(self, request_id: str | None = None, attempt_id: str | None = None) -> tuple[str, str]:
        request_id, attempt_id = request_id or uuid4().hex, attempt_id or uuid4().hex
        self.emit("request_started", request_id=request_id, attempt_id=attempt_id)
        return request_id, attempt_id

    def usage(self, request_id: str, attempt_id: str, **tokens) -> None:
        """Report cumulative usage for one attempt; input_tokens includes cache."""
        self.emit("request_usage", request_id=request_id, attempt_id=attempt_id, usage=tokens)

    def finish(self, request_id: str, attempt_id: str, *, responded: bool = True) -> None:
        self.emit("request_finished", request_id=request_id, attempt_id=attempt_id, responded=responded)

    def complete(self) -> None:
        """Root wrapper calls this only after all instrumented workers stop."""
        self.emit("request_capture_complete", scope="all_model_requests")


def apply_request_metrics(result: dict, path: Path, invocation_id: str) -> None:
    # Imported here so wrappers can use the recorder without loading parsers.
    from .metrics import TOKEN_KEYS, _events, _mapping, _number, _set

    problems = []
    usage_problems = set()
    attempts, finished, responses = {}, set(), set()
    capture_complete = False
    seen_any = False
    for event in _events(path, "jsonl", problems):
        if event.get("invocation_id") != invocation_id:
            problems.append("Request telemetry contains an unexpected invocation identity.")
            continue
        typ = event.get("type")
        if typ == "request_capture_complete":
            capture_complete = event.get("scope") == "all_model_requests"
            continue
        if capture_complete:
            problems.append("Request activity was recorded after capture completion.")
            capture_complete = False
        if typ not in {"request_started", "request_usage", "request_finished"}:
            problems.append("Unknown request telemetry event.")
            continue
        rid, aid = event.get("request_id"), event.get("attempt_id")
        if not isinstance(rid, str) or not rid or not isinstance(aid, str) or not aid:
            problems.append("Request telemetry lacks stable request/attempt identities.")
            continue
        seen_any = True
        identity = (rid, aid)
        if typ == "request_started":
            attempts.setdefault(identity, {})
        elif identity not in attempts:
            problems.append("Request usage/completion has no matching dispatch event.")
        elif typ == "request_finished":
            finished.add(identity)
            if event.get("responded") is True:
                responses.add(identity)
        else:
            for key, value in _mapping(event.get("usage")).items():
                if key not in TOKEN_KEYS:
                    continue
                numeric = _number(value)
                if numeric is None or numeric < attempts[identity].get(key, 0):
                    usage_problems.add(key)
                else:
                    attempts[identity][key] = numeric
    if result.get("llm_calls") is not None and len({rid for rid, _ in attempts}) < result["llm_calls"]:
        problems.append("Request ledger count is below recorded agent activity.")
    if not attempts and any((result.get(key) or result.get("known_totals", {}).get(key) or 0) > 0 for key in TOKEN_KEYS):
        problems.append("Empty request ledger contradicts recorded token usage.")
    complete = capture_complete and not problems and attempts.keys() == finished
    coverage = "complete" if complete else "partial"
    if seen_any or capture_complete:
        for key, value in (("llm_calls", len({rid for rid, _ in attempts})),
                           ("llm_requests_started", len({rid for rid, _ in attempts})),
                           ("llm_responses_completed", len(responses)), ("transport_attempts", len(attempts))):
            observed = result.get(key)
            if observed is None or value >= observed:
                _set(result, key, value, coverage, source="provider.request_ledger")
            else:
                result["coverage"][key] = "partial"
                problems.append(f"Request ledger count for {key} is below recorded agent activity.")
        # Counts can be exact even when a failed request supplies no usage.
        # Input may be complete while the final output count is absent.
        for key in TOKEN_KEYS:
            known = [usage[key] for usage in attempts.values() if key in usage]
            if not known and attempts:
                continue
            value = sum(known)
            token_complete = complete and len(known) == len(attempts) and key not in usage_problems
            observed = result.get(key)
            if observed is None:
                observed = result.get("known_totals", {}).get(key)
            if observed is None or (token_complete and value >= observed):
                _set(result, key, value, "complete" if token_complete else "partial", source="provider.request_ledger")
            elif token_complete and value < observed:
                problems.append(f"Request ledger {key} is below recorded agent usage; existing usage was retained.")
                result["coverage"][key] = "partial"
        result["request_count_scope"] = "all_model_requests" if complete else "recorded_provider_requests"
    result["sources"].append(str(path))
    result["notes"].extend(dict.fromkeys(problems))
    for key in sorted(usage_problems):
        result["notes"].append(f"Invalid or decreasing request usage for {key}.")
    if not complete:
        result["notes"].append("Provider request capture is incomplete; exact all-request counts could not be established.")
