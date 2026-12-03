"""Describe configured agent parameters without exposing process environment values."""
from __future__ import annotations

import copy

from .config import deep_merge, resolve_agent
from .launch import redact_configuration
from .search_policy import resolve_allow_mcp_servers, resolve_allow_web_search


AGENT_PARAMETER_KEYS = (
    "args", "claude_settings", "debug", "codex_config", "ephemeral",
    "opencode_agent", "opencode_config", "opencode_background_wait_timeout_seconds", "variant", "prompt_transport", "format",
    "opencode_version", "opencode_output_includes_reasoning",
    "opencode_metrics_url", "opencode_metrics_api", "claude_version", "claude_usage_scope", "request_telemetry",
    "parameter_flags", "parameter_env",
)


def configuration_summary(config: dict, exp: dict) -> dict:
    """Return requested values after profile, experiment, and inference merging.

    CLI overrides are already represented in ``exp`` by the caller. These
    values describe the configuration, rather than promising that an agent or
    backend honors every requested option. Agent-specific controls are selected
    explicitly so unrelated profile fields and environment values stay out.
    """
    defaults = config.get("defaults") or {}
    agent = resolve_agent(config, exp)
    inference = deep_merge(defaults.get("inference") or {}, agent.get("inference") or {})
    inference = deep_merge(inference, exp.get("inference") or {})
    summary = {
        "agent_key": exp["agent"],
        "adapter_kind": agent.get("kind", "generic"),
        "model": agent.get("default_model"),
        "requested_inference": inference,
        "agent_parameters": {key: agent[key] for key in AGENT_PARAMETER_KEYS if key in agent},
    }
    allow_web_search = resolve_allow_web_search(config, exp)
    if allow_web_search is not None:
        summary["allow_web_search"] = allow_web_search
    allow_mcp_servers = resolve_allow_mcp_servers(config, exp)
    if allow_mcp_servers is not None:
        summary["allow_mcp_servers"] = allow_mcp_servers
    return redact_configuration(copy.deepcopy(summary))
