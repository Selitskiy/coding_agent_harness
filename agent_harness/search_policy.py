"""Independent restrictions on native web search and MCP integrations."""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

from .config import argv_parts, deep_merge


CODEX_SEARCH_LOCKS = {
    "web_search": "disabled",
    "features.web_search_cached": False,
    "features.web_search_request": False,
    "features.standalone_web_search": False,
}
CODEX_MCP_LOCKS = {
    "features.apps": False,
    "features.remote_plugin": False,
    "features.plugins": False,
    "features.skill_mcp_dependency_install": False,
}
OPENCODE_SEARCH_DENIES = [
    {"action": "websearch.use", "resource": "*", "effect": "deny"},
    {"action": "tool.use", "resource": "websearch:*", "effect": "deny"},
]
OPENCODE_MCP_DENIES = [
    {"action": "mcp.use", "resource": "*", "effect": "deny"},
    {"action": "plugin.use", "resource": "*", "effect": "deny"},
]


def _resolve_policy(config: dict, exp: dict, key: str) -> bool | None:
    """Resolve one capability; an explicit deny wins within its own scopes."""
    values = []
    for settings in (config.get("defaults") or {}, config["agents"][exp["agent"]],
                     exp.get("agent_overrides") or {}, exp):
        if key in settings:
            value = settings[key]
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")
            values.append(value)
    return False if False in values else True if values else None


def resolve_allow_web_search(config: dict, exp: dict) -> bool | None:
    return _resolve_policy(config, exp, "allow_web_search")


def resolve_allow_mcp_servers(config: dict, exp: dict) -> bool | None:
    return _resolve_policy(config, exp, "allow_mcp_servers")


def _conflict(setting: str, policy: str) -> None:
    raise ValueError(f"{setting} conflicts with {policy}=false")


def _options(arguments: list[str]):
    """Read long/short options, including attached values, without a shell."""
    for index, arg in enumerate(arguments):
        if not arg.startswith("-"):
            continue
        flag, equal, value = arg.partition("=")
        if arg.startswith("-c") and not arg.startswith("--") and len(arg) > 2:
            yield "-c", arg[2:]
        elif equal:
            yield flag, value
        else:
            end = index + 1
            while end < len(arguments) and not arguments[end].startswith("-"):
                end += 1
            values = arguments[index + 1:end]
            if flag in ("--allowedTools", "--allowed-tools", "--tools"):
                yield flag, " ".join(values)
            else:
                yield flag, values[0] if values else ""


def _value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        # Feature CLI overrides may use TOML's flat boolean inline tables.
        # Accept them on Python 3.10 too, without requiring a TOML dependency.
        raw = raw.strip()
        if raw.startswith("{") and raw.endswith("}"):
            entries = raw[1:-1].split(",")
            pairs = [re.fullmatch(r"\s*([A-Za-z0-9_-]+)\s*=\s*(true|false)\s*", item)
                     for item in entries]
            if all(pairs):
                return {pair[1]: pair[2] == "true" for pair in pairs}
        return raw.strip("'")


def _codex_setting(key: str, value: Any, restrictions: dict[str, dict]) -> None:
    for policy, locks in restrictions.items():
        if key in locks:
            expected = locks[key]
            if type(value) is not type(expected) or value != expected:
                _conflict("Codex " + key, policy)
            return
    if key == "features":
        if not isinstance(value, dict):
            _conflict("Codex " + key, next(iter(restrictions)))
        for name, item in value.items():
            _codex_setting(key + "." + name, item, restrictions)
    elif "allow_mcp_servers" in restrictions and key in ("mcp_servers", "plugins"):
        if not isinstance(value, dict):
            _conflict("Codex " + key, "allow_mcp_servers")
        for name, item in value.items():
            _codex_setting(key + "." + name, item, restrictions)
    elif "allow_mcp_servers" in restrictions and key.startswith(("mcp_servers.", "plugins.")):
        if not key.endswith(".enabled") or value is not False:
            _conflict("Codex " + key, "allow_mcp_servers")


def _claude_tool(tool: str, *, deny_search: bool, deny_mcp: bool) -> str | None:
    if deny_search and tool.split("(", 1)[0] == "WebSearch":
        return "allow_web_search"
    if deny_mcp and tool.startswith("mcp__"):
        return "allow_mcp_servers"
    return None


def _claude_rules(settings: dict, *, deny_search: bool, deny_mcp: bool) -> None:
    if not isinstance(settings, dict):
        raise ValueError("claude_settings must be an object")
    permissions = settings.get("permissions") or {}
    if not isinstance(permissions, dict):
        raise ValueError("Claude permissions must be an object")
    for rule in permissions.get("allow", []):
        if isinstance(rule, str):
            policy = _claude_tool(rule, deny_search=deny_search, deny_mcp=deny_mcp)
            if policy:
                _conflict("Claude permissions.allow", policy)


def restrict_tools(agent: dict, environment: dict, *, allow_web_search: bool | None = None,
                   allow_mcp_servers: bool | None = None) -> dict:
    """Return a restricted copy; unsupported adapters fail before any launch."""
    agent = copy.deepcopy(agent)
    deny_search, deny_mcp = allow_web_search is False, allow_mcp_servers is False
    if not (deny_search or deny_mcp):
        return agent
    policy = "allow_web_search" if deny_search else "allow_mcp_servers"
    kind = agent.get("kind", "generic")
    if kind not in ("claude", "codex", "opencode"):
        raise ValueError(f"{policy}=false is not supported for adapter {kind!r}")
    args = agent.get("args") or []
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("'args' must be a list of strings")
    command = argv_parts(agent.get("command", kind))
    options = list(_options([*command, *args]))

    if kind == "claude":
        settings = agent.get("claude_settings") or {}
        _claude_rules(settings, deny_search=deny_search, deny_mcp=deny_mcp)
        for flag, value in options:
            if flag in ("--allowedTools", "--allowed-tools", "--tools"):
                for tool in value.replace(",", " ").split():
                    conflict = _claude_tool(tool, deny_search=deny_search, deny_mcp=deny_mcp)
                    if conflict:
                        _conflict("Claude " + flag, conflict)
            if deny_mcp and flag in ("--mcp-config", "--plugin-dir"):
                _conflict("Claude " + flag, "allow_mcp_servers")
            if flag == "--dangerously-skip-permissions":
                _conflict("Claude " + flag, policy)
            if flag == "--permission-mode" and value == "bypassPermissions":
                _conflict("Claude --permission-mode", policy)
            if flag == "--settings" and value.lstrip().startswith("{"):
                _claude_rules(json.loads(value), deny_search=deny_search, deny_mcp=deny_mcp)
        # Deny rules are inherited by Claude's subagents. Strict MCP config
        # ignores user/project/plugin connection discovery for this invocation.
        denied_tools = (["WebSearch"] if deny_search else []) + (["mcp__*"] if deny_mcp else [])
        agent["args"] = [*args, "--disallowedTools", *denied_tools]
        if deny_mcp:
            agent["args"] += ["--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}']
    elif kind == "codex":
        configured = agent.get("codex_config") or {}
        if not isinstance(configured, dict):
            raise ValueError("codex_config must be an object")
        restrictions = {}
        if deny_search:
            restrictions["allow_web_search"] = CODEX_SEARCH_LOCKS
        if deny_mcp:
            restrictions["allow_mcp_servers"] = CODEX_MCP_LOCKS
        for key, value in configured.items():
            _codex_setting(key, value, restrictions)
        for flag, value in options:
            if deny_search and flag == "--search":
                _conflict("Codex " + flag, "allow_web_search")
            if flag in ("--remote", "--remote-auth-token-env"):
                _conflict("Codex " + flag, policy)
            if flag == "--enable":
                for name in value.split(","):
                    _codex_setting("features." + name, True, restrictions)
            if flag in ("-c", "--config"):
                key, equal, raw = value.partition("=")
                if equal:
                    _codex_setting(key.strip(), _value(raw), restrictions)
        # Only the MCP policy disables integration catalogs. Native search
        # restrictions leave all app/plugin/server configuration untouched.
        agent["codex_config"] = dict(configured)
        for locks in restrictions.values():
            agent["codex_config"].update(locks)
    else:
        for flag, value in options:
            if flag in ("--server", "--attach", "--no-standalone"):
                _conflict("OpenCode " + flag, policy)
            if flag == "--standalone" and value in ("false", "0"):
                _conflict("OpenCode --standalone", policy)
        if any(environment.get(name) for name in ("OPENCODE_SERVER", "OPENCODE_SERVER_URL", "OPENCODE_ATTACH")):
            _conflict("OpenCode external server environment", policy)
        inherited = json.loads(environment.get("OPENCODE_CONFIG_CONTENT") or "{}")
        configured = agent.get("opencode_config", {})
        if not isinstance(inherited, dict) or not isinstance(configured, dict):
            raise ValueError("OpenCode inline configuration must be an object")
        settings = deep_merge(inherited, configured)
        if deny_search and "websearch" in settings and settings["websearch"] is not False:
            _conflict("OpenCode websearch", "allow_web_search")
        permissions = settings.get("permissions", [])
        policies = settings.get("policies", [])
        if not isinstance(permissions, list) or not isinstance(policies, list):
            raise ValueError("OpenCode permissions and policies must be arrays")
        for rule in permissions:
            if (deny_search and isinstance(rule, dict) and rule.get("action") == "websearch"
                    and rule.get("effect") != "deny"):
                _conflict("OpenCode websearch permission", "allow_web_search")
        for statement in policies:
            if isinstance(statement, dict) and statement.get("effect") == "allow":
                action = statement.get("action")
                if deny_search and action == "websearch.use":
                    _conflict("OpenCode websearch.use policy", "allow_web_search")
                if deny_mcp and action in ("mcp.use", "plugin.use"):
                    _conflict("OpenCode " + action + " policy", "allow_mcp_servers")
        denies = []
        if deny_search:
            settings["websearch"] = False
            settings["permissions"] = [*permissions, {"action": "websearch", "resource": "*", "effect": "deny"}]
            denies += OPENCODE_SEARCH_DENIES
        if deny_mcp:
            denies += OPENCODE_MCP_DENIES
        settings["policies"] = [*policies, *copy.deepcopy(denies)]
        agent["opencode_config"] = settings
        if not any(flag == "--standalone" for flag, _ in options):
            agent["args"] = [*args, "--standalone"]
    return agent


def guard_codex_mcp(plan, agent: dict) -> None:
    """Discover effective server names at launch, inside the same restrictions.

    Empty TOML tables merge with inherited configuration rather than clearing it.
    Dry runs describe this guard without executing configuration discovery.
    """
    command_length = len(argv_parts(agent.get("command", "codex")))
    insert_at = len(plan.argv) - (3 if agent.get("_resume_session_id") is not None else 1)
    helper = Path(__file__).with_name("codex_no_mcp.py")
    plan.argv = [sys.executable, str(helper), str(command_length), str(insert_at), *plan.argv]
    plan.notes.append("MCP servers disabled: launch guard disables every effective Codex MCP server; "
                      "configuration discovery failure aborts the launch.")


def check_opencode_version(version: str | None) -> None:
    if version is None:
        raise ValueError("Disabling native search or MCP requires OpenCode 2.2.6+; "
                         "version detection failed (set opencode_version for a custom command)")
    release = version.split("+", 1)[0]
    numbers = tuple(int(part) for part in release.split("-", 1)[0].split("."))
    if numbers < (2, 2, 6) or (numbers == (2, 2, 6) and "-" in release):
        raise ValueError("Disabling native search or MCP requires OpenCode 2.2.6+ hard deny policies")
