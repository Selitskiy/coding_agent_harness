"""Bounded, read-only collection of one OpenCode session tree.

Supports the projected v2 export API and the older v1 message/children API.
Only explicitly configured servers are contacted; no server is started.
"""
from __future__ import annotations

import base64
import json
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def settings(config: dict, exp: dict, agent: dict) -> tuple[str | None, str]:
    defaults = config.get("defaults") or {}
    url = exp.get("opencode_metrics_url", agent.get("opencode_metrics_url", defaults.get("opencode_metrics_url")))
    api = exp.get("opencode_metrics_api", agent.get("opencode_metrics_api", defaults.get("opencode_metrics_api", "auto")))
    if url is not None:
        parsed = urlsplit(url) if isinstance(url, str) else None
        if (not parsed or parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("opencode_metrics_url must be an HTTP(S) server URL without credentials, query, or fragment")
    if not isinstance(api, str) or api not in {"auto", "v1", "v2"}:
        raise ValueError("opencode_metrics_api must be auto, v1, or v2")
    return url, api


def snapshot(url: str, session_id: str, env: dict, *, api: str = "auto", timeout: float = 20) -> dict:
    deadline = time.monotonic() + timeout
    headers = {"Accept": "application/json"}
    if env.get("OPENCODE_SERVER_PASSWORD"):
        credentials = f"{env.get('OPENCODE_SERVER_USERNAME', 'opencode')}:{env['OPENCODE_SERVER_PASSWORD']}"
        headers["Authorization"] = "Basic " + base64.b64encode(credentials.encode()).decode()
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    requests = 0

    def get(path: str):
        nonlocal requests
        requests += 1
        remaining = deadline - time.monotonic()
        if remaining <= 0 or requests > 512:
            raise TimeoutError("OpenCode session collection budget exhausted")
        with opener.open(Request(url.rstrip("/") + path, headers=headers), timeout=min(5, remaining)) as response:
            body = bytearray()
            read = getattr(response, "read1", response.read)
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("OpenCode session collection budget exhausted")
                chunk = read(64 * 1024)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > 16 * 1024 * 1024:
                    raise ValueError("OpenCode session response exceeds 16 MiB")
        return json.loads(body)

    def pages(path: str, query: dict) -> list:
        items, seen = [], set()
        while True:
            page = get(path + "?" + urlencode(query))
            if not isinstance(page, dict) or not isinstance(page.get("data"), list) or not isinstance(page.get("cursor"), dict):
                raise ValueError("Unsupported OpenCode paginated response")
            items.extend(page["data"])
            cursor = page["cursor"].get("next")
            if cursor is None:
                return items
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise ValueError("Invalid or repeated OpenCode pagination cursor")
            seen.add(cursor)
            query = {**query, "cursor": cursor}

    result = {"root_session_id": session_id, "api": api, "complete": False, "records": [], "sessions": [], "notes": []}
    try:
        encoded = quote(session_id, safe="")
        if api == "auto":
            try:
                initial = get(f"/api/experimental/session/{encoded}/export")
                api = "v2"
            except HTTPError as exc:
                if exc.code != 404:
                    raise
                api, initial = "v1", None
        else:
            initial = None
        result["api"] = api
        pending, seen = [(session_id, None)], set()
        complete = True
        while pending:
            sid, parent = pending.pop()
            if sid in seen or len(seen) >= 128:
                raise ValueError("Repeated session identity or oversized OpenCode session tree")
            seen.add(sid)
            encoded = quote(sid, safe="")
            if api == "v2":
                exported = initial if sid == session_id and initial is not None else get(f"/api/experimental/session/{encoded}/export")
                if isinstance(exported, dict) and isinstance(exported.get("data"), dict):
                    exported = exported["data"]
                if not isinstance(exported, dict) or not isinstance(exported.get("messages"), list):
                    raise ValueError("Unsupported OpenCode session export")
                info, messages = exported.get("info"), exported["messages"]
                children = pages("/api/session", {"parentID": sid, "limit": "100", "order": "asc"})
                complete &= bool(messages and isinstance(messages[-1], dict) and messages[-1].get("type") == "idle")
            else:
                info = get(f"/session/{encoded}")
                messages = get(f"/session/{encoded}/message")
                children = get(f"/session/{encoded}/children")
                if not isinstance(messages, list) or not isinstance(children, list):
                    raise ValueError("Unsupported OpenCode v1 session response")
                complete &= bool(messages and isinstance(messages[-1], dict)
                                 and isinstance(messages[-1].get("info"), dict)
                                 and messages[-1]["info"].get("role") == "assistant")
            if not isinstance(info, dict) or info.get("id") != sid or (parent is not None and info.get("parentID") != parent):
                raise ValueError("OpenCode session identity or ancestry mismatch")
            if info.get("fork"):
                raise ValueError("Forked OpenCode history cannot establish nonoverlapping usage")
            result["sessions"].append(sid)
            for child in children:
                if not isinstance(child, dict) or not isinstance(child.get("id"), str) or child.get("parentID") != sid:
                    raise ValueError("Invalid OpenCode child session identity")
                pending.append((child["id"], sid))
            for item in messages:
                if not isinstance(item, dict):
                    raise ValueError("Invalid OpenCode message")
                message = item.get("info", {}) if api == "v1" else item
                if not isinstance(message, dict):
                    raise ValueError("Invalid OpenCode message info")
                kind = message.get("role") if api == "v1" else message.get("type")
                if kind not in {"assistant", "compaction"}:
                    continue
                mid = message.get("id")
                if not isinstance(mid, str) or not mid:
                    raise ValueError("OpenCode usage message lacks an identity")
                if api == "v1" and message.get("sessionID") != sid:
                    raise ValueError("OpenCode message ownership mismatch")
                finished = (bool(message.get("time", {}).get("completed")) if api == "v1" else
                            bool(message.get("finish")) if kind == "assistant" else message.get("status") in {"completed", "failed"})
                complete &= finished
                result["records"].append({"session_id": sid, "message_id": mid, "kind": kind,
                                          "tokens": message.get("tokens"), "finished": finished})
        result["complete"] = complete
        if not complete:
            result["notes"].append("OpenCode session tree contains unfinished activity.")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        result["notes"].append(f"OpenCode session collection incomplete: {type(exc).__name__}.")
    return result
