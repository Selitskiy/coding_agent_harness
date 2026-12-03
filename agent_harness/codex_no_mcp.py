"""Launch Codex with every configured MCP disabled (standalone, stdlib only)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys


def configuration_options(arguments: list[str]) -> list[str]:
    """Keep options shared by `exec` and top-level `mcp list` config loading."""
    options = []
    names = {"-c", "--config", "-p", "--profile", "-C", "--cd", "--enable", "--disable"}
    index = 0
    while index < len(arguments):
        arg = arguments[index]
        flag, equal, value = arg.partition("=")
        if flag in names:
            if equal:
                options.extend([flag, value])
            elif index + 1 < len(arguments):
                options.extend([flag, arguments[index + 1]])
                index += 1
            else:
                raise ValueError("missing configuration option value")
        elif arg[:2] in ("-c", "-p", "-C") and not arg.startswith("--") and len(arg) > 2:
            options.extend([arg[:2], arg[2:]])
        index += 1
    return options


def disabled_servers(command: list[str], options: list[str]) -> list[str]:
    result = subprocess.run([*command, *options, "mcp", "list", "--json"],
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise ValueError(f"MCP configuration discovery exited {result.returncode}")
    servers = json.loads(result.stdout)
    if not isinstance(servers, list):
        raise ValueError("MCP configuration discovery did not return a list")
    overrides = []
    for server in servers:
        name = server.get("name") if isinstance(server, dict) else None
        # Codex server names use these characters; reject ambiguous dotted paths
        # instead of risking a CLI override targeting a different TOML key.
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("MCP configuration discovery returned an unsupported server name")
        overrides.extend(["-c", f"mcp_servers.{name}.enabled=false"])
    return overrides


def main(arguments: list[str]) -> int:
    try:
        command_length, insert_at = map(int, arguments[:2])
        argv = arguments[2:]
        command = argv[:command_length]
        options = configuration_options(argv[command_length:insert_at])
        overrides = disabled_servers(command, options)
        argv[insert_at:insert_at] = overrides
        os.execvpe(argv[0], argv, os.environ)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        # Do not echo raw CLI stderr/config values, which can contain credentials.
        print(f"Cannot enforce allow_mcp_servers=false: {type(exc).__name__}; "
              "Codex MCP configuration could not be restricted. Agent was not started.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
