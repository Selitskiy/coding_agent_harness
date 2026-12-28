import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent_harness.completion import malformed_tool_call
from agent_harness.holdout import resolve_holdout
from agent_harness.run_deadline import RunTimeout
from agent_harness.run_diagnostics import ProgressTracker, ToolActivity, diagnose_attempt, invocation_timings, run_timings
from agent_harness.runner import _extract_result
from agent_harness.validation import resolve_validation, wait_for_worker


class RunDiagnosticsTests(unittest.TestCase):
    def parse(self, events):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "stdout.txt"
            path.write_text("".join(json.dumps(event) + "\n" for event in events))
            return _extract_result("jsonl", path, kind="claude")

    @staticmethod
    def tool(number, start, finish, command):
        return [
            {"type": "assistant", "timestamp": f"2026-01-01T00:00:{start:02d}Z",
             "message": {"content": [{"type": "tool_use", "name": "Bash", "id": str(number),
                                      "input": {"command": command}}]}},
            {"type": "user", "timestamp": f"2026-01-01T00:00:{finish:02d}Z",
             "message": {"content": [{"type": "tool_result", "tool_use_id": str(number),
                                      "content": "an illegal memory access was encountered\n</tool_call>"}]}}
        ]

    def test_progress_uses_public_complete_maps_and_never_persists_command_text(self):
        tracker = ProgressTracker()
        def observe(error, elapsed, status="failed", count=46):
            activity = ToolActivity()
            events = self.tool(1, 0, 1, "sensitive")
            events[1]["message"]["content"][0]["content"] += "\nfile.cpp:23:4: error: private text"
            for event in events:
                activity.observe(event)
            tracker.record(activity)
            row = dict(matched_cells=count, actual_cells=count, expected_cells=46, status=status,
                       maximum_absolute_error=error, capture_status="complete")
            test = dict(enabled=True, backends={"omp": row})
            attempt = {"state_capture": {"start": {"tree_sha256":"a"}, "end": {"tree_sha256":"a"}},
                       "validation": {"status": status, "fidelity_tests": {"public_call_1":test}}}
            return tracker.finish(attempt, None, elapsed)
        first = observe(.3, 11)
        self.assertEqual(first["repeated_commands"], 0)
        self.assertIsNone(first["first_public_pass_seconds"])
        second = observe(.1, 22)
        self.assertAlmostEqual(second["measurements"]["public_call_1/omp"]["error_change"], -.2)
        self.assertEqual(second["repeated_commands_unchanged_source"], 1)
        self.assertEqual(second["repeated_errors"], {"compiler_error": 1, "illegal_gpu_memory_access": 1})
        self.assertNotIn("sensitive", json.dumps(second))
        self.assertNotIn("private text", json.dumps(second))
        partial = observe(.0, 30, count=2)
        self.assertIsNone(partial["measurements"]["public_call_1/omp"]["error_change"])
        self.assertEqual(partial["seconds_since_improvement"], 8)
        self.assertEqual(observe(.0, 45, "passed")["first_public_pass_seconds"], 45)

    def test_tool_intervals_merged_and_command_errors_recorded_without_content(self):
        events = self.tool(1, 0, 4, "sensitive") + self.tool(2, 2, 5, "sensitive") + self.tool(3, 8, 9, "sensitive")
        parsed = self.parse(events + [{"type": "result", "duration_api_ms": 1000, "result": "no result"}])
        self.assertFalse(malformed_tool_call(parsed))
        self.assertEqual(parsed["tool_activity"]["tool_seconds"], 6)
        self.assertEqual(parsed["tool_activity"]["timed_calls"], 3)
        self.assertNotIn("sensitive", json.dumps(parsed))
        row = {"parsed_output": parsed, "state_capture": {"start": {"tree_sha256": "a"},
                                                        "end": {"tree_sha256": "b"}}}
        diagnose_attempt(row)
        self.assertTrue(row["debug_cycle"]["source_changed"])
        self.assertEqual(row["debug_cycle"]["same_command_errors"]["illegal_gpu_memory_access"], 3)
        passed = {"parsed_output": parsed, "validation": {"status": "passed"}}
        diagnose_attempt(passed)
        self.assertNotIn("debug_cycle", passed)

    def test_source_comparison_distinguishes_repeated_diagnostics_from_changed_submissions(self):
        parsed = self.parse([e for i in range(3) for e in self.tool(i, 1, 2, f"test {i}")])
        def attempt(sha):
            return {"parsed_output": parsed, "validation": {"status": "failed",
                    "candidate": {"source_tree_sha256": sha}}}
        same, changed = attempt("a"), attempt("b")
        diagnose_attempt(same, attempt("a"))
        diagnose_attempt(changed, attempt("a"))
        self.assertFalse(same["debug_cycle"]["source_changed"])
        self.assertNotIn("debug_cycle", changed)

    def test_claude_session_delta_and_missing_snapshots(self):
        previous = {"parsed_output": {"duration_api_ms": 4000, "session_id": "abc"}}
        current = {"adapter_kind": "claude", "claude_version": "2.1.317", "duration_seconds": 6,
                   "resumed_from_session_id": "abc", "parsed_output": {"duration_api_ms": 9300}}
        self.assertEqual(invocation_timings(current, previous)["inference_seconds"], 5.3)
        self.assertIsNone(invocation_timings(current)["inference_seconds"])
        current["resumed_from_session_id"] = "different"
        self.assertIsNone(invocation_timings(current, previous)["inference_seconds"])
        self.assertIsNone(invocation_timings(current)["agent_tool_seconds"])

    def test_no_double_counting_of_provider_retries_or_validation(self):
        def attempt(seconds):
            return {"timings": invocation_timings({"duration_seconds": seconds})}
        first = dict(attempt(3), provider_attempts=[attempt(2), attempt(3)],
                     validation={"duration_seconds": 20, "phases": {
                         "cuda_build": {"duration_seconds": 12, "cleanup_seconds": 0.3},
                         "cuda_simulation": {"duration_seconds": 4, "cleanup_seconds": 0.4}}})
        result = {"attempts": [first, attempt(4)], "holdout_validation": {"duration_seconds": 5}}
        timing = run_timings(result)
        self.assertEqual(timing["agent_seconds"], 9)
        self.assertEqual(timing["invocations"], 3)
        self.assertEqual(timing["public_validation_seconds"], 20)
        self.assertEqual(timing["private_validation_seconds"], 5)
        self.assertEqual(timing["build_seconds"], 12)
        self.assertEqual(timing["simulation_seconds"], 4)
        self.assertEqual(timing["cleanup_seconds"], 0.7)
        self.assertIsNone(timing["inference_seconds"])

    def test_only_terminal_raw_tool_calls_are_flagged(self):
        for text in ("<tool_call>{}</tool_call>", "result\n</tool_call>\n", '{"arguments":{}}\n</tool_call>'):
            self.assertTrue(malformed_tool_call({"result": text}))
        for text in ("tool output: </tool_call>", "example\n</tool_call>\nfinished", None):
            self.assertFalse(malformed_tool_call({"result": text}))

    def test_outer_deadline_has_priority_and_worker_is_reaped(self):
        proc = Mock()
        proc.wait.side_effect = subprocess.TimeoutExpired("sim", 0.1)
        remaining = Mock(side_effect=[0.1, RunTimeout()])
        report = {}
        with patch("agent_harness.validation.track_process"), patch("agent_harness.validation._stop_process_group") as stop:
            with self.assertRaises(RunTimeout):
                wait_for_worker(proc, None, remaining, report, "omp_simulation", simulation_limit=300)
            stop.assert_called_once_with(proc)
        proc.wait.assert_called_once_with(timeout=0.1)
        self.assertEqual(report["process_cleanup"]["status"], "completed")

    def test_simulation_limit_configuration(self):
        config = {"agents": {"agent": {}}}
        exp = {"agent": "agent", "validation": {"fastcalo_toolchain": "profile.json"}}
        self.assertEqual(resolve_holdout(config, exp)["simulation_timeout_seconds"], 300)
        self.assertEqual(resolve_validation(exp, Path.cwd(), Path.cwd()).simulation_timeout_seconds, 300)
        for bad in (0, -1, 1.5, True, "1"):
            exp["validation"]["simulation_timeout_seconds"] = bad
            exp["holdout_validation"] = {"simulation_timeout_seconds": bad}
            with self.assertRaisesRegex(ValueError, "simulation_timeout_seconds"):
                resolve_holdout(config, exp)
            with self.assertRaisesRegex(ValueError, "simulation_timeout_seconds"):
                resolve_validation(exp, Path.cwd(), Path.cwd())
