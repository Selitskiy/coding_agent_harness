import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.codex_no_mcp import configuration_options, disabled_servers
from agent_harness.runner import execute, prepare
from agent_harness.search_policy import (
    CODEX_MCP_LOCKS, CODEX_SEARCH_LOCKS, OPENCODE_MCP_DENIES, OPENCODE_SEARCH_DENIES,
    check_opencode_version, resolve_allow_mcp_servers, resolve_allow_web_search, restrict_tools,
)


class SearchPolicyTests(unittest.TestCase):
    def test_any_deny_wins_and_setting_must_be_boolean(self):
        for key, resolver in (("allow_web_search", resolve_allow_web_search),
                              ("allow_mcp_servers", resolve_allow_mcp_servers)):
            other = "allow_mcp_servers" if key == "allow_web_search" else "allow_web_search"
            for scope in ("defaults", "agent", "agent_overrides", "experiment"):
                with self.subTest(key=key, scope=scope):
                    config = {"defaults": {key: True, other: False}, "agents": {"test": {key: True}}}
                    exp = {"agent": "test", key: True, "agent_overrides": {key: True}}
                    target = {"defaults": config["defaults"], "agent": config["agents"]["test"],
                              "agent_overrides": exp["agent_overrides"], "experiment": exp}[scope]
                    self.assertIs(resolver(config, exp), True)
                    target[key] = False
                    self.assertIs(resolver(config, exp), False)
                    for invalid in (None, 0, "false", []):
                        target[key] = invalid
                        with self.assertRaisesRegex(ValueError, key + " must be a boolean"):
                            resolver(config, exp)
            self.assertIsNone(resolver({"agents": {"test": {}}}, {"agent": "test"}))

    def test_conflicting_arguments_are_rejected(self):
        cases = [
            ("claude", "allow_web_search", [
                ["--allowedTools", "Bash", "WebSearch"], ["--tools=Bash,WebSearch"],
                ["--allowedTools", "WebSearch(*)"],
                ["--settings", '{"permissions":{"allow":["WebSearch"]}}'],
            ]),
            ("claude", "allow_mcp_servers", [
                ["--allowed-tools", "mcp__search__query"],
                ["--mcp-config", "extra.json"], ["--plugin-dir", "plugins"],
                ["--dangerously-skip-permissions"], ["--permission-mode=bypassPermissions"],
            ]),
            ("codex", "allow_web_search", [
                ["--search"], ["--enable", "web_search_request"],
                ["-c", 'web_search="live"'], ["-cweb_search=cached"],
                ["--config", "features={web_search_request=true}"],
            ]),
            ("codex", "allow_mcp_servers", [
                ["--enable", "apps"], ["--enable=plugins"],
                ["--config=features.apps=true"], ["--config", "features={apps=true}"],
                ["-c", "mcp_servers.search.enabled=true"], ["--remote", "ws://host"],
            ]),
            ("opencode", "allow_web_search", [["--server", "http://host"], ["--standalone=false"]]),
            ("opencode", "allow_mcp_servers", [["--attach=http://host"], ["--no-standalone"]]),
        ]
        for kind, policy, argument_lists in cases:
            for args in argument_lists:
                with self.subTest(kind=kind, policy=policy, args=args):
                    with self.assertRaisesRegex(ValueError, "conflicts with " + policy + "=false"):
                        restrict_tools({"kind": kind, "args": args}, {}, **{policy: False})

    def test_conflicting_native_configuration_is_rejected(self):
        cases = [
            ("claude", "claude_settings", {"permissions": {"allow": ["WebSearch(*)"]}}, "allow_web_search"),
            ("claude", "claude_settings", {"permissions": {"allow": ["mcp__search__query"]}}, "allow_mcp_servers"),
            ("codex", "codex_config", {"web_search": "cached"}, "allow_web_search"),
            ("codex", "codex_config", {"features": {"apps": True}}, "allow_mcp_servers"),
            ("codex", "codex_config", {"plugins": {"search@local": {"enabled": True}}}, "allow_mcp_servers"),
            ("opencode", "opencode_config", {"websearch": {"provider": "random"}}, "allow_web_search"),
            ("opencode", "opencode_config", {"permissions": [{"action": "websearch", "effect": "allow"}]}, "allow_web_search"),
            ("opencode", "opencode_config", {"policies": [{"action": "mcp.use", "effect": "allow"}]}, "allow_mcp_servers"),
        ]
        for kind, key, value, policy in cases:
            with self.subTest(kind=kind, value=value, policy=policy):
                with self.assertRaisesRegex(ValueError, "conflicts with " + policy + "=false"):
                    restrict_tools({"kind": kind, key: value}, {}, **{policy: False})
        with self.assertRaisesRegex(ValueError, "conflicts"):
            restrict_tools({"kind": "opencode"}, {"OPENCODE_SERVER": "http://host"}, allow_mcp_servers=False)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            restrict_tools({"kind": "opencode"}, {"OPENCODE_CONFIG_CONTENT": '{"websearch":true}'}, allow_web_search=False)
        for key in ("allow_web_search", "allow_mcp_servers"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key + "=false is not supported"):
                restrict_tools({"kind": "generic"}, {}, **{key: False})

    def test_search_denial_preserves_mcp_search_tools_and_integration_configuration(self):
        agents = [
            {"kind": "claude", "args": ["--mcp-config", "search.json", "--plugin-dir", "plugins",
                                         "--allowedTools", "mcp__websearch__query"],
             "claude_settings": {"permissions": {"allow": ["mcp__websearch__query"]}}},
            {"kind": "codex", "args": ["--enable", "apps", "--config", "features={plugins=true}"],
             "codex_config": {"features.remote_plugin": True, "mcp_servers.websearch.command": "server"}},
            {"kind": "opencode", "opencode_config": {
                "mcp": {"servers": {"websearch": {"command": ["server"]}}},
                "policies": [{"action": "mcp.use", "resource": "*", "effect": "allow"},
                             {"action": "plugin.use", "resource": "*", "effect": "allow"}],
            }},
        ]
        for agent in agents:
            original = copy.deepcopy(agent)
            with self.subTest(kind=agent["kind"]):
                restricted = restrict_tools(agent, {}, allow_web_search=False, allow_mcp_servers=True)
                if agent["kind"] == "claude":
                    self.assertEqual(restricted["args"], [*agent["args"], "--disallowedTools", "WebSearch"])
                    self.assertEqual(restricted["claude_settings"], agent["claude_settings"])
                elif agent["kind"] == "codex":
                    self.assertEqual(restricted["args"], agent["args"])
                    self.assertEqual(restricted["codex_config"], {**agent["codex_config"], **CODEX_SEARCH_LOCKS})
                else:
                    settings = restricted["opencode_config"]
                    self.assertEqual(settings["mcp"], agent["opencode_config"]["mcp"])
                    self.assertEqual(settings["policies"], agent["opencode_config"]["policies"] + OPENCODE_SEARCH_DENIES)
                self.assertEqual(agent, original)

    def test_mcp_denial_preserves_native_search_configuration(self):
        agents = [
            {"kind": "claude", "args": ["--allowedTools", "WebSearch"],
             "claude_settings": {"permissions": {"allow": ["WebSearch(*)"]}}},
            {"kind": "codex", "args": ["--search"], "codex_config": {"web_search": "live"}},
            {"kind": "opencode", "opencode_config": {"websearch": {"provider": "random"},
                "permissions": [{"action": "websearch", "resource": "*", "effect": "allow"}]}},
        ]
        for agent in agents:
            with self.subTest(kind=agent["kind"]):
                restricted = restrict_tools(agent, {}, allow_web_search=True, allow_mcp_servers=False)
                if agent["kind"] == "claude":
                    self.assertEqual(restricted["claude_settings"], agent["claude_settings"])
                    self.assertEqual(restricted["args"][3:5], ["mcp__*", "--strict-mcp-config"])
                elif agent["kind"] == "codex":
                    self.assertEqual(restricted["args"], agent["args"])
                    self.assertEqual(restricted["codex_config"], {**agent["codex_config"], **CODEX_MCP_LOCKS})
                else:
                    self.assertEqual(restricted["opencode_config"], {**agent["opencode_config"], "policies": OPENCODE_MCP_DENIES})

    def test_opencode_preserves_other_inline_settings_without_mutating_sources(self):
        agent = {"kind": "opencode", "opencode_config": {
            "permissions": [{"action": "bash", "resource": "*", "effect": "allow"}],
            "policies": [{"action": "file.write", "resource": "private/*", "effect": "deny"}],
        }}
        original = copy.deepcopy(agent)
        restricted = restrict_tools(agent, {"OPENCODE_CONFIG_CONTENT": '{"compaction":{"reserved":1024}}'},
                                    allow_web_search=False, allow_mcp_servers=False)
        settings = restricted["opencode_config"]
        self.assertIs(settings["websearch"], False)
        denies = OPENCODE_SEARCH_DENIES + OPENCODE_MCP_DENIES
        self.assertEqual(settings["policies"][-len(denies):], denies)
        self.assertEqual(settings["compaction"]["reserved"], 1024)
        self.assertEqual(settings["permissions"][0]["action"], "bash")
        self.assertIn("--standalone", restricted["args"])
        self.assertEqual(agent, original)

    def test_codex_discovery_uses_effective_config_and_disables_every_server(self):
        options = configuration_options([
            "exec", "--json", "--sandbox", "workspace-write", "--profile", "brain",
            "-cweb_search=disabled", "--config=features.apps=false", "--cd", "/workspace",
        ])
        self.assertEqual(options, ["--profile", "brain", "-c", "web_search=disabled",
                                   "--config", "features.apps=false", "--cd", "/workspace"])
        self.assertEqual(configuration_options(["exec", "-pbrain", "-C/workspace"]),
                         ["-p", "brain", "-C", "/workspace"])
        with patch("agent_harness.codex_no_mcp.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, '[{"name":"search-service"},{"name":"other"}]')
            self.assertEqual(disabled_servers(["codex"], options), [
                "-c", "mcp_servers.search-service.enabled=false", "-c", "mcp_servers.other.enabled=false"])
            self.assertEqual(run.call_args.args[0], ["codex", *options, "mcp", "list", "--json"])
            for result in (subprocess.CompletedProcess([], 1, ""),
                           subprocess.CompletedProcess([], 0, "{}"),
                           subprocess.CompletedProcess([], 0, '[{"name":"ambiguous.name"}]')):
                run.return_value = result
                with self.assertRaises(ValueError):
                    disabled_servers(["codex"], [])

    def test_opencode_requires_a_version_with_hard_search_policies(self):
        for version in (None, "1.4.0", "2.2.5", "2.2.6-preview"):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "requires OpenCode 2.2.6"):
                check_opencode_version(version)
        for version in ("2.2.6", "2.4.1", "3.0.0"):
            check_opencode_version(version)


class SearchPolicyLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="search-policy-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prompt = self.root / "initial.txt"
        self.prompt.write_text("Complete the task.")
        self.continuation = self.root / "continue.txt"
        self.continuation.write_text("Continue the task.")
        self.backend = self.root / "backend.py"
        self.backend.write_text('''import json, os, pathlib, sys
kind, *args = sys.argv[1:]
if '--version' in args:
    print('2.4.1')
    sys.exit(0)
if 'mcp' in args and 'list' in args:
    if os.environ.get('FAIL_DISCOVERY'):
        sys.exit(9)
    print(json.dumps([dict(name='search-service')]))
    sys.exit(0)
path = pathlib.Path(os.environ['CALLS_FILE'])
with path.open('a') as stream:
    stream.write(json.dumps(dict(argv=args, inline=os.environ.get('OPENCODE_CONFIG_CONTENT'),
                                state=os.environ.get('XDG_STATE_HOME'))) + '\\n')
number = len(path.read_text().splitlines())
message = 'DONE' if number >= 2 else 'unfinished'
if kind == 'codex':
    print(json.dumps(dict(type='thread.started', thread_id='policy-session')))
    if number == 1 and os.environ.get('TRANSIENT_FIRST'):
        print(json.dumps(dict(type='turn.failed', error=dict(message='high demand'))))
        sys.exit(1)
    print(json.dumps(dict(type='item.completed', item=dict(id='msg', type='agent_message', text=message))))
    print(json.dumps(dict(type='turn.completed', usage=dict(input_tokens=1, output_tokens=1))))
elif kind == 'claude':
    selector = '--resume' if '--resume' in args else '--session-id'
    session = args[args.index(selector) + 1]
    print(json.dumps(dict(type='system', subtype='init', session_id=session)))
    print(json.dumps(dict(type='result', result=message, session_id=session)))
else:
    print(json.dumps(dict(type='text', sessionID='ses_policy', part=dict(text=message))))
    print(json.dumps(dict(type='step_finish', part=dict(reason='stop'))))
''')

    def config(self, kind, *, allow_web_search=False, allow_mcp_servers=False, suffix=""):
        workspace = self.root / (kind + suffix)
        workspace.mkdir(exist_ok=True)
        agent = {"kind": kind, "command": [sys.executable, str(self.backend), kind],
                 "env": {"HOME": str(workspace), "CODEX_HOME": str(workspace / "codex-home"),
                         "CALLS_FILE": str(workspace / "calls.jsonl")}}
        if kind == "opencode":
            agent["opencode_version"] = "2.4.1"
        return {"defaults": {"allow_web_search": allow_web_search, "allow_mcp_servers": allow_mcp_servers,
                             "cwd": str(workspace),
                             "results_dir": str(self.root / "results"), "timeout_seconds": 5},
                "agents": {"test": agent}, "experiments": [{"name": "policy", "agent": "test",
                    "prompt_file": str(self.prompt), "continue_prompt_file": str(self.continuation),
                    "successful_marker": "DONE", "max_continue_loops": 1}]}

    def assert_restricted_call(self, kind, call, *, allow_web_search=False, allow_mcp_servers=False):
        args = call["argv"]
        if kind == "claude":
            self.assertEqual("--strict-mcp-config" in args, not allow_mcp_servers)
            if not allow_mcp_servers:
                self.assertEqual(args[args.index("--mcp-config") + 1], '{"mcpServers":{}}')
            denied_tools = ([] if allow_web_search else ["WebSearch"]) + ([] if allow_mcp_servers else ["mcp__*"])
            if denied_tools:
                start = args.index("--disallowedTools") + 1
                self.assertEqual(args[start:start + len(denied_tools)], denied_tools)
            else:
                self.assertNotIn("--disallowedTools", args)
            self.assertEqual("WebSearch" in args, not allow_web_search)
            self.assertEqual("mcp__*" in args, not allow_mcp_servers)
        elif kind == "codex":
            for allowed, locks in ((allow_web_search, CODEX_SEARCH_LOCKS), (allow_mcp_servers, CODEX_MCP_LOCKS)):
                for key, value in locks.items():
                    self.assertEqual(f"{key}={json.dumps(value)}" in args, not allowed)
            self.assertEqual("mcp_servers.search-service.enabled=false" in args, not allow_mcp_servers)
            self.assertNotIn("mcp_servers={}", args)
        else:
            inline = json.loads(call["inline"])
            if allow_web_search:
                self.assertNotIn("websearch", inline)
                self.assertNotIn("permissions", inline)
            else:
                self.assertIs(inline["websearch"], False)
                self.assertEqual(inline["permissions"], [{"action": "websearch", "resource": "*", "effect": "deny"}])
            denies = ([] if allow_web_search else OPENCODE_SEARCH_DENIES) + ([] if allow_mcp_servers else OPENCODE_MCP_DENIES)
            self.assertEqual(inline.get("policies", []), denies)
            self.assertEqual("--standalone" in args, bool(denies))
            if denies:
                self.assertTrue(call["state"].endswith("/agent-state"))

    def test_all_combinations_for_all_agents_in_resumed_sessions_and_metadata(self):
        for kind in ("claude", "codex", "opencode"):
            for search in (False, True):
                for mcp in (False, True):
                    with self.subTest(kind=kind, search=search, mcp=mcp):
                        policies = dict(allow_web_search=search, allow_mcp_servers=mcp)
                        config = self.config(kind, **policies, suffix=f"-{search}-{mcp}")
                        if mcp:
                            # An unnecessary discovery invocation would fail this run.
                            config["agents"]["test"]["env"]["FAIL_DISCOVERY"] = "1"
                        original = copy.deepcopy(config)
                        result = execute(config, config["experiments"][0], self.root)
                        self.assertEqual(result["status"], "completed", result.get("launch_error"))
                        path = Path(config["agents"]["test"]["env"]["CALLS_FILE"])
                        calls = [json.loads(line) for line in path.read_text().splitlines()]
                        self.assertEqual(len(calls), 2)
                        for call in calls:
                            self.assert_restricted_call(kind, call, **policies)
                        if kind == "opencode":
                            self.assertEqual(calls[0]["state"], calls[1]["state"])
                        for attempt in [result, *result["attempts"]]:
                            self.assertIs(attempt["allow_web_search"], search)
                            self.assertIs(attempt["allow_mcp_servers"], mcp)
                            self.assertEqual("web_search_policy" in attempt, not search)
                            self.assertEqual("mcp_policy" in attempt, not mcp)
                            if not search:
                                self.assertNotIn("mcp_tools", attempt["web_search_policy"])
                                self.assertEqual(attempt["web_search_policy"]["scope"], "native_agent_tools")
                            if not mcp:
                                self.assertEqual(attempt["mcp_policy"]["mcp_tools"], "disabled")
                        saved = json.loads((Path(result["run_dir"]) / "metadata.json").read_text())
                        self.assertEqual(saved.get("web_search_policy"), result.get("web_search_policy"))
                        self.assertEqual(saved.get("mcp_policy"), result.get("mcp_policy"))
                        self.assertEqual(config, original)

    def test_codex_provider_retry_keeps_restrictions(self):
        for search, mcp in ((False, True), (True, False), (False, False), (True, True)):
            with self.subTest(search=search, mcp=mcp):
                policies = dict(allow_web_search=search, allow_mcp_servers=mcp)
                config = self.config("codex", **policies, suffix=f"-{search}-{mcp}")
                config["defaults"]["timeout_seconds"] = 300
                config["agents"]["test"]["env"]["TRANSIENT_FIRST"] = "1"
                with patch("agent_harness.runner._retry_sleep"), patch("agent_harness.runner.random.uniform", return_value=1):
                    result = execute(config, config["experiments"][0], self.root)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["provider_retry_count"], 1)
                path = Path(config["agents"]["test"]["env"]["CALLS_FILE"])
                calls = [json.loads(line) for line in path.read_text().splitlines()]
                for call in calls:
                    self.assert_restricted_call("codex", call, **policies)

    def test_codex_discovery_failure_stops_before_agent_exec(self):
        config = self.config("codex")
        config["agents"]["test"]["env"]["FAIL_DISCOVERY"] = "1"
        result = execute(config, config["experiments"][0], self.root)
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertFalse((self.root / "codex/calls.jsonl").exists())
        error = (Path(result["run_dir"]) / "stderr.txt").read_text()
        self.assertIn("Agent was not started", error)
        self.assertIn("allow_mcp_servers=false", error)
        self.assertNotIn("allow_web_search", error)

    def test_unknown_opencode_version_stops_before_agent_exec(self):
        for search, mcp in ((False, True), (True, False)):
            with self.subTest(search=search, mcp=mcp):
                config = self.config("opencode", allow_web_search=search, allow_mcp_servers=mcp)
                del config["agents"]["test"]["opencode_version"]
                result = execute(config, config["experiments"][0], self.root)
                self.assertEqual(result["status"], "launch_error")
                self.assertIn("requires OpenCode 2.2.6", result["launch_error"])
                self.assertFalse((self.root / "opencode/calls.jsonl").exists())

    def test_conflict_is_detected_before_sandbox_cleanup(self):
        config = self.config("codex")
        config["agents"]["test"]["args"] = ["--search"]
        exp = config["experiments"][0]
        exp.update(initial_project_tarball=str(self.root / "missing.tar"), sandbox_dir=str(self.root / "codex"))
        sentinel = self.root / "codex/keep.txt"
        sentinel.write_text("keep")
        result = execute(config, exp, self.root)
        self.assertEqual(result["status"], "launch_error")
        self.assertIn("conflicts with allow_web_search=false", result["launch_error"])
        self.assertEqual(sentinel.read_text(), "keep")

    def test_unset_or_true_preserves_existing_agent_behavior(self):
        config = self.config("codex")
        for value in (None, True):
            with self.subTest(value=value):
                config["defaults"].pop("allow_web_search", None)
                config["defaults"].pop("allow_mcp_servers", None)
                if value is not None:
                    config["defaults"]["allow_web_search"] = value
                    config["defaults"]["allow_mcp_servers"] = value
                plan, metadata, *_ = prepare(config, config["experiments"][0], self.root, self.root / "run", dry_run=True)
                self.assertEqual(plan.argv[:4], [sys.executable, str(self.backend), "codex", "exec"])
                self.assertNotIn("web_search_policy", metadata)
                self.assertNotIn("mcp_policy", metadata)

    def test_native_search_deny_with_mcp_unspecified_leaves_mcp_available(self):
        for kind in ("claude", "codex", "opencode"):
            with self.subTest(kind=kind):
                config = self.config(kind)
                del config["defaults"]["allow_mcp_servers"]
                result = execute(config, config["experiments"][0], self.root, dry_run=True)
                self.assertIs(result["allow_web_search"], False)
                self.assertNotIn("allow_mcp_servers", result)
                self.assertNotIn("mcp_policy", result)
                self.assertNotIn("mcp_tools", result["web_search_policy"])
                self.assertNotIn("codex_no_mcp.py", result["launch_command"])
                self.assertNotIn("mcp__*", result["argv_redacted"])
                if kind == "opencode":
                    inline = json.loads(result["environment_overrides"]["OPENCODE_CONFIG_CONTENT"])
                    self.assertEqual(inline["policies"], OPENCODE_SEARCH_DENIES)

    def test_cli_flag_applies_to_each_repeat_and_reports_final_policy(self):
        for flags in ([], ["--no-web-search"], ["--no-mcp-servers"], ["--no-web-search", "--no-mcp-servers"]):
            with self.subTest(flags=flags):
                config = self.config("claude", allow_web_search=True, allow_mcp_servers=True, suffix=str(len(flags)) + str(flags))
                config["experiments"][0].update(allow_web_search=True, allow_mcp_servers=True)
                path = self.root / "config.json"
                path.write_text(json.dumps(config))
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    status = main(["--config", str(path), *flags, "--repeat", "2"])
                self.assertEqual(status, 0)
                search, mcp = "--no-web-search" not in flags, "--no-mcp-servers" not in flags
                self.assertEqual(output.getvalue().count("Web search: " + ("ALLOWED" if search else "DISABLED")), 4)
                self.assertEqual(output.getvalue().count("MCP servers: " + ("ALLOWED" if mcp else "DISABLED")), 4)
                calls_path = Path(config["agents"]["test"]["env"]["CALLS_FILE"])
                calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
                for call in calls:
                    self.assert_restricted_call("claude", call, allow_web_search=search, allow_mcp_servers=mcp)

    def test_cli_reports_both_policies_in_failed_run_summary(self):
        config = self.config("codex", allow_web_search=True, allow_mcp_servers=False)
        config["agents"]["test"]["env"]["FAIL_DISCOVERY"] = "1"
        path = self.root / "config.json"
        path.write_text(json.dumps(config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(["--config", str(path)])
        self.assertEqual(status, 1)
        self.assertEqual(output.getvalue().count("Web search: ALLOWED"), 2)
        self.assertEqual(output.getvalue().count("MCP servers: DISABLED"), 2)

    def test_dry_run_describes_codex_guard_without_running_client(self):
        for search, mcp in ((False, True), (True, False), (False, False), (True, True)):
            with self.subTest(search=search, mcp=mcp):
                config = self.config("codex", allow_web_search=search, allow_mcp_servers=mcp)
                result = execute(config, config["experiments"][0], self.root, dry_run=True)
                self.assertIs(result["allow_web_search"], search)
                self.assertIs(result["allow_mcp_servers"], mcp)
                self.assertEqual("codex_no_mcp.py" in result["launch_command"], not mcp)
                self.assertEqual('web_search="disabled"' in result["launch_command"], not search)
                self.assertFalse((self.root / "codex/calls.jsonl").exists())
