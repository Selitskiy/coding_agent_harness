import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import _print_result, main
from agent_harness.metrics import aggregate_metrics, collect_metrics
from agent_harness.opencode_usage import OUTPUT_REASONING_KEY, detect_version
from agent_harness.runner import execute


def step(identity="one", session="root", **tokens):
    return {"type": "step_finish", "sessionID": session, "part": {
        "id": f"finish-{identity}", "messageID": f"message-{identity}", "reason": "stop",
        "tokens": {"input": 5, "output": 2, "reasoning": 3, "cache": {"read": 0, "write": 0}, **tokens}}}


def start(identity="one", session="root"):
    return {"type": "step_start", "sessionID": session,
            "part": {"id": f"start-{identity}", "messageID": f"message-{identity}"}}


class OpenCodeMetricsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stdout = self.root / "stdout.txt"

    def collect(self, events, status="completed", **options):
        self.stdout.write_text("".join(json.dumps(event) + "\n" for event in events))
        return collect_metrics("opencode", "jsonl", self.stdout, status, **options)

    def test_completed_steps_are_exact_while_request_count_stays_partial(self):
        result = self.collect([start(), step(), start("two"), step("two")], opencode_version="2.4.1")
        self.assertEqual(result["llm_steps"], 2)
        self.assertEqual(result["coverage"]["llm_steps"], "complete")
        self.assertEqual(result["llm_steps_scope"], "root_session_cli_stream")
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["coverage"]["llm_calls"], "partial")

    def test_duplicate_events_count_once_in_all_usage_fields(self):
        result = self.collect([start(), start(), step(), step()], opencode_version="2.4.1")
        for key, expected in {"llm_steps": 1, "input_tokens": 5, "output_tokens": 5,
                              "reported_output_tokens": 2, "reasoning_tokens": 3}.items():
            self.assertEqual(result[key], expected, key)
            self.assertEqual(result["coverage"][key], "complete", key)

    def test_child_steps_do_not_change_root_step_count_and_hidden_usage_stays_partial(self):
        child = {"type": "tool_use", "sessionID": "root", "part": {
            "callID": "launch", "tool": "subagent", "state": {"metadata": {"sessionID": "child"}}}}
        result = self.collect([start(), child, step(session="child"), step()],
                              session_id="root", opencode_version="2.4.1")
        self.assertEqual(result["llm_steps"], 1)
        self.assertEqual(result["coverage"]["llm_steps"], "complete")
        self.assertEqual(result["subagents"], 1)
        self.assertEqual(result["coverage"]["output_tokens"], "partial")

    def test_unfinished_or_mismatched_steps_are_partial(self):
        for events in ([start(), step(), start("two")], [start("missing"), step("other")]):
            with self.subTest(events=events):
                result = self.collect(events, opencode_version="2.4.1")
                self.assertEqual(result["llm_steps"], 1)
                self.assertEqual(result["coverage"]["llm_steps"], "partial")
                self.assertEqual(result["coverage"]["output_tokens"], "partial")

    def test_interrupted_failed_and_error_streams_are_partial(self):
        for status, extra in (("timeout", []), ("interrupted", []), ("nonzero_exit", []),
                              ("completed", [{"type": "error", "sessionID": "root"}])):
            with self.subTest(status=status, extra=extra):
                result = self.collect([start(), step(), *extra], status, opencode_version="2.4.1")
                self.assertEqual(result["coverage"]["llm_steps"], "partial")
                self.assertEqual(result["coverage"]["output_tokens"], "partial")

    def test_malformed_truncated_and_conflicting_records_are_partial(self):
        for tail in ('{"unfinished":', '[]\n', json.dumps(step(output=4)) + '\n'):
            with self.subTest(tail=tail):
                self.collect([start(), step()])
                with self.stdout.open("a") as stream:
                    stream.write(tail)
                result = collect_metrics("opencode", "jsonl", self.stdout, "completed", opencode_version="2.4.1")
                self.assertEqual(result["coverage"]["llm_steps"], "partial")
                self.assertEqual(result["coverage"]["output_tokens"], "partial")

    def test_verified_version_adds_reasoning_without_total(self):
        result = self.collect([start(), step(output=88776, reasoning=194540)], opencode_version="2.4.1")
        self.assertEqual(result["output_tokens"], 283316)
        self.assertEqual(result["reported_output_tokens"], 88776)
        self.assertEqual(result["reasoning_tokens"], 194540)
        self.assertEqual(result["coverage"]["output_tokens"], "complete")
        self.assertTrue(any("OpenCode 2.4.1" in note for note in result["notes"]))

    def test_unknown_versions_keep_both_raw_counts_and_partial_output(self):
        for version in (None, "1.0.0", "2.4.2", "2.4.1-custom", "99.0.0"):
            with self.subTest(version=version):
                result = self.collect([start(), step()], opencode_version=version)
                self.assertEqual(result["output_tokens"], 2)
                self.assertEqual(result["coverage"]["output_tokens"], "partial")
                self.assertEqual(result["reported_output_tokens"], 2)
                self.assertEqual(result["reasoning_tokens"], 3)
                self.assertEqual(result["coverage"]["reported_output_tokens"], "complete")
                self.assertEqual(result["coverage"]["reasoning_tokens"], "complete")

    def test_totals_support_both_conventions_on_unknown_versions(self):
        for output, total in ((2, 10), (5, 10)):
            with self.subTest(output=output):
                result = self.collect([start(), step(output=output, total=total)])
                self.assertEqual(result["output_tokens"], 5)
                self.assertEqual(result["coverage"]["output_tokens"], "complete")
                self.assertEqual(result["reported_output_tokens"], output)

    def test_explicit_conventions_override_the_version_rule(self):
        for includes, output in ((True, 5), (False, 2)):
            with self.subTest(includes=includes):
                result = self.collect([start(), step(output=output)], opencode_version="2.4.1",
                                      opencode_output_includes_reasoning=includes)
                self.assertEqual(result["output_tokens"], 5)
                self.assertEqual(result["coverage"]["output_tokens"], "complete")
                self.assertTrue(any("configuration" in note for note in result["notes"]))

    def test_inconsistent_usage_remains_partial(self):
        for tokens, options in (({"total": 999}, {"opencode_version": "2.4.1"}),
                                ({"total": -1}, {"opencode_version": "2.4.1"}),
                                ({"reasoning": 20}, {"opencode_output_includes_reasoning": True}),
                                ({"reasoning": -1}, {"opencode_version": "2.4.1"})):
            with self.subTest(tokens=tokens, options=options):
                result = self.collect([start(), step(**tokens)], **options)
                self.assertEqual(result["coverage"]["output_tokens"], "partial")

    def test_missing_reasoning_is_unknown_instead_of_a_fabricated_zero(self):
        record = step()
        del record["part"]["tokens"]["reasoning"]
        for options, coverage in (({"opencode_version": "2.4.1"}, "partial"),
                                  ({"opencode_output_includes_reasoning": True}, "complete")):
            with self.subTest(options=options):
                result = self.collect([start(), record], **options)
                self.assertIsNone(result["reasoning_tokens"])
                self.assertEqual(result["coverage"]["reasoning_tokens"], "unavailable")
                self.assertEqual(result["coverage"]["output_tokens"], coverage)

    def test_unidentified_steps_and_invalid_tool_names_are_handled_conservatively(self):
        for keep_message in (True, False):
            with self.subTest(keep_message=keep_message):
                record = step()
                del record["part"]["id"]
                if not keep_message:
                    del record["part"]["messageID"]
                tool = {"type": "tool_use", "part": {"callID": "tool", "tool": {"invalid": "name"}}}
                result = self.collect([record, tool], opencode_version="2.4.1")
                self.assertEqual(result["llm_steps"], 1)
                self.assertEqual(result["coverage"]["llm_steps"], "partial")
                self.assertEqual(result["tool_calls_by_type"], {"unknown": 1})

    def test_aggregation_preserves_steps_raw_counts_and_unknown_attempts(self):
        first = self.collect([start(), step()], opencode_version="2.4.1")
        second = self.collect([start(), step("one", output=7, reasoning=1)], opencode_version="2.4.1")
        result = aggregate_metrics([first, second])
        for key, expected in {"llm_steps": 2, "output_tokens": 13, "reported_output_tokens": 9,
                              "reasoning_tokens": 4}.items():
            self.assertEqual(result[key], expected)
            self.assertEqual(result["coverage"][key], "complete")
        missing = self.collect([], status="timeout")
        result = aggregate_metrics([first, missing])
        self.assertIsNone(result["llm_steps"])
        self.assertEqual(result["known_totals"]["llm_steps"], 1)
        self.assertEqual(result["coverage"]["llm_steps"], "partial")
        self.assertIsNone(result["reasoning_tokens"])
        self.assertEqual(result["known_totals"]["reasoning_tokens"], 3)


class OpenCodeUsageRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Complete the task")
        self.agent = self.root / "opencode"
        self.agent.write_text(f"#!{sys.executable}\n" + """import json, sys
from pathlib import Path
if sys.argv[1:] == ['--version']:
    Path('version_probed').touch()
    print('opencode v2.4.1')
    raise SystemExit(0)
""" + "\n".join(f"print({json.dumps(event)!r}, flush=True)" for event in (start(), step())))
        self.agent.chmod(0o755)
        self.config = {
            "defaults": {"cwd": str(self.workspace), "results_dir": str(self.root / "results"), "timeout_seconds": 5},
            "agents": {"test": {"kind": "opencode", "command": str(self.agent)}},
            "experiments": [{"name": "usage", "agent": "test", "prompt_file": str(self.prompt)}],
        }
        self.exp = self.config["experiments"][0]

    def test_detected_version_and_normalized_usage_are_saved_and_printed(self):
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(self.config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--config", str(config_path)])
        self.assertEqual(code, 0)
        saved = json.loads(next((self.root / "results").glob("*/metadata.json")).read_text())
        self.assertEqual(saved["opencode_version"], "2.4.1")
        self.assertEqual(saved["opencode_version_source"], "detected")
        self.assertEqual(saved[OUTPUT_REASONING_KEY], "auto")
        self.assertEqual(saved["attempts"][0]["opencode_version"], "2.4.1")
        self.assertEqual(saved["metrics"]["output_tokens"], 5)
        self.assertEqual(saved["metrics"]["coverage"]["output_tokens"], "complete")
        self.assertIn("Calls: LLM steps=1, tools=0, subagents=0", output.getvalue())
        self.assertIn("Tokens: input=5, output=5,", output.getvalue())
        self.assertIn("OpenCode reported tokens: output=2, reasoning=3", output.getvalue())
        self.assertTrue((self.workspace / "version_probed").exists())

    def test_explicit_version_skips_the_probe(self):
        self.config["agents"]["test"]["opencode_version"] = "2.4.1"
        with patch("agent_harness.runner.detect_version") as probe:
            result = execute(self.config, self.exp, self.root)
        probe.assert_not_called()
        self.assertEqual(result["opencode_version_source"], "configured")
        self.assertEqual(result["metrics"]["output_tokens"], 5)
        self.assertFalse((self.workspace / "version_probed").exists())

    def test_probe_failure_does_not_fail_the_task_or_guess_usage(self):
        with patch("agent_harness.runner.detect_version", return_value=(None, "Version unavailable")):
            result = execute(self.config, self.exp, self.root)
        self.assertEqual(result["status"], "completed")
        self.assertIsNone(result["opencode_version"])
        self.assertEqual(result["metrics"]["output_tokens"], 2)
        self.assertEqual(result["metrics"]["coverage"]["output_tokens"], "partial")

    def test_dry_run_and_settings_precedence_do_not_execute_the_agent(self):
        self.config["defaults"].update(opencode_version="2.4.1", opencode_output_includes_reasoning=True)
        self.config["agents"]["test"].update(opencode_version="1.0.0", opencode_output_includes_reasoning=False)
        self.exp.update(opencode_version="9.0.0", opencode_output_includes_reasoning="auto")
        original = copy.deepcopy(self.config)
        with patch("agent_harness.runner.detect_version") as probe:
            result = execute(self.config, self.exp, self.root, dry_run=True)
        probe.assert_not_called()
        self.assertEqual(result["opencode_version"], "9.0.0")
        self.assertEqual(result[OUTPUT_REASONING_KEY], "auto")
        self.assertEqual(self.config, original)
        self.assertFalse((self.workspace / "version_probed").exists())
        self.assertFalse((self.root / "results").exists())

    def test_invalid_settings_are_rejected_during_preparation(self):
        for key, values in ((OUTPUT_REASONING_KEY, (None, 0, 1, "false", [], {})),
                            ("opencode_version", (False, 2.4, "", "v2.4.1"))):
            for value in values:
                with self.subTest(key=key, value=value):
                    self.exp.clear()
                    self.exp.update(name="usage", agent="test", prompt_file=str(self.prompt), **{key: value})
                    with self.assertRaisesRegex(ValueError, key):
                        execute(self.config, self.exp, self.root, dry_run=True)
        self.assertFalse((self.workspace / "version_probed").exists())

    def test_custom_commands_are_never_probed(self):
        with patch("agent_harness.opencode_usage.subprocess.run") as run:
            version, note = detect_version([sys.executable, str(self.agent)], self.workspace, os.environ.copy())
        run.assert_not_called()
        self.assertIsNone(version)
        self.assertIn("custom command", note)

    def test_version_probe_timeout_is_nonfatal(self):
        with patch("agent_harness.opencode_usage.subprocess.run", side_effect=subprocess.TimeoutExpired("opencode", 5)):
            version, note = detect_version(str(self.agent), self.workspace, os.environ.copy())
        self.assertIsNone(version)
        self.assertIn("probe failed", note)

    def test_historical_cli_output_stays_compatible(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _print_result("historical", {"adapter_kind": "opencode", "status": "completed", "exit_code": 0,
                          "duration_seconds": 1, "run_dir": "/tmp/task", "metrics": {
                              "llm_calls": 303, "coverage": {"llm_calls": "partial"}}})
        self.assertIn("Calls: LLM=303 (partial)", output.getvalue())


if __name__ == "__main__":
    unittest.main()
