import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.cli import _print_task_status, _task_outcome
from agent_harness.retrospective import BACKUP_SUFFIX, PASS_MESSAGE, assess_run, main
from agent_harness.runner import recovery_validation_passed


class RetrospectiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "old-run"
        self.directory.mkdir()
        self.metadata = self.directory / "metadata.json"
        self.stdout = self.directory / "stdout.txt"
        self.validator = "/historical/harness/configs/validation/fastcalo.sh"
        attempt = {
            "adapter_kind": "opencode", "status": "timeout", "exit_code": 143, "task_status": "failed",
            "run_dir": str(self.directory), "parsed_output": {"session_id": "root-session"},
            "validation": {"status": "not_run", "exit_code": None,
                           "argv_redacted": ["/usr/bin/bash", self.validator]},
        }
        self.result = {**copy.deepcopy(attempt), "attempts": [attempt]}
        self.write_metadata()
        self.write_events(self.event())

    def write_metadata(self):
        self.metadata.write_text(json.dumps(self.result, indent=2) + "\n")

    def write_events(self, *events):
        self.stdout.write_text("\n".join(json.dumps(event) for event in events) + "\n")

    def event(self):
        return {
            "type": "tool_use", "timestamp": 123456, "sessionID": "root-session",
            "part": {"id": "validator-call", "tool": "bash", "state": {
                "status": "completed", "input": {
                    "command": f'FASTCALO_PROJECT_DIR=/historical/project bash {self.validator} '
                               '> run.log 2>&1; echo "GRADER RC=$?"; tail -25 run.log'},
                "metadata": {"metadata": {"status": "completed", "exit": 0},
                             "content": [{"type": "text", "text": "GRADER RC=0\n" + PASS_MESSAGE + "\n"}]},
            }},
        }

    def test_preview_does_not_modify_metadata_or_create_backup(self):
        before = self.metadata.read_bytes()
        report = assess_run(self.metadata)
        self.assertEqual(report["status"], "eligible")
        self.assertEqual(report["evidence_line"], 1)
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertFalse(self.metadata.with_name("metadata.json" + BACKUP_SUFFIX).exists())

    def test_apply_preserves_all_original_fields_and_backs_up_original_bytes(self):
        before = self.metadata.read_bytes()
        report = assess_run(self.metadata, apply=True)
        self.assertEqual(report["status"], "updated")
        saved = json.loads(self.metadata.read_bytes())
        assessment = saved.pop("retrospective_assessment")
        attempt_assessment = saved["attempts"][0].pop("retrospective_assessment")
        self.assertEqual(saved, json.loads(before))
        self.assertEqual(assessment, attempt_assessment)
        self.assertEqual(assessment["task_status"], "conditional_success")
        self.assertFalse(assessment["fresh_validation_performed"])
        self.assertFalse(assessment["cleanup_verified"])
        self.assertFalse(assessment["post_termination_validation_verified"])
        self.assertEqual(assessment["evidence"]["stdout_sha256"], hashlib.sha256(self.stdout.read_bytes()).hexdigest())
        self.assertEqual(assessment["evidence"]["event_sha256"], hashlib.sha256(self.stdout.read_bytes()).hexdigest())
        backup = self.metadata.with_name(assessment["original_metadata_backup"])
        self.assertEqual(backup.read_bytes(), before)
        self.assertFalse(list(self.directory.glob(".retrospective-*")))

    def test_second_apply_is_idempotent(self):
        assess_run(self.metadata, apply=True)
        before = self.metadata.read_bytes()
        self.assertEqual(assess_run(self.metadata, apply=True)["status"], "already_assessed")
        self.assertEqual(self.metadata.read_bytes(), before)

    def test_refuses_to_overwrite_an_existing_different_backup(self):
        before = self.metadata.read_bytes()
        backup = self.metadata.with_name("metadata.json" + BACKUP_SUFFIX)
        backup.write_bytes(b"different original")
        with self.assertRaisesRegex(ValueError, "backup differs"):
            assess_run(self.metadata, apply=True)
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(backup.read_bytes(), b"different original")

    def test_requires_tool_evidence_root_session_validator_pass_and_separate_exit_code(self):
        cases = []
        event = self.event()
        event["type"] = "text"
        cases.append(event)
        event = self.event()
        event["sessionID"] = "child-session"
        cases.append(event)
        event = self.event()
        event["part"]["state"]["input"]["command"] = f'echo bash {self.validator}'
        cases.append(event)
        event = self.event()
        event["part"]["state"]["input"]["command"] = 'cat /old/validator.log'
        cases.append(event)
        event = self.event()
        event["part"]["state"]["input"]["command"] = 'bash /other/fastcalo.sh'
        cases.append(event)
        for output in (PASS_MESSAGE, "GRADER RC=0\nAll Tests Complete", "GRADER RC=7\n" + PASS_MESSAGE):
            event = self.event()
            event["part"]["state"]["metadata"]["content"][0]["text"] = output
            cases.append(event)
        event = self.event()
        event["part"]["state"]["metadata"]["metadata"]["exit"] = 1
        cases.append(event)
        event = self.event()
        event["part"]["state"]["status"] = "running"
        cases.append(event)
        for event in cases:
            with self.subTest(event=event):
                self.write_events(event)
                self.assertEqual(assess_run(self.metadata)["status"], "skipped")

    def test_later_failed_validation_invalidates_an_earlier_pass(self):
        failed = self.event()
        failed["part"]["state"]["metadata"]["content"][0]["text"] = "GRADER RC=1\nfailed"
        self.write_events(self.event(), failed)
        self.assertEqual(assess_run(self.metadata)["status"], "skipped")

    def test_latest_pass_is_recorded_and_grep_line_numbers_are_supported(self):
        later = self.event()
        later["part"]["state"]["metadata"]["content"][0]["text"] = "VALIDATOR_EXIT=0\n983:" + PASS_MESSAGE
        self.write_events(self.event(), later)
        self.assertEqual(assess_run(self.metadata)["evidence_line"], 2)

    def test_other_agents_and_noneligible_statuses_are_untouched(self):
        for extra in ({"adapter_kind": "claude"}, {"status": "completed"}, {"status": "launch_error"},
                      {"status": "interrupted"}, {"task_status": "conditional_success"},
                      {"validation": {"status": "failed"}}):
            with self.subTest(extra=extra):
                updated = {**self.result, **extra}
                self.metadata.write_text(json.dumps(updated))
                self.assertEqual(assess_run(self.metadata, apply=True)["status"], "skipped")
                self.assertEqual(json.loads(self.metadata.read_text()), updated)

    def test_continuation_updates_both_root_and_attempt_metadata(self):
        directory = self.directory / "continue-1"
        directory.mkdir()
        self.stdout.replace(directory / "stdout.txt")
        attempt = copy.deepcopy(self.result["attempts"][0])
        attempt["run_dir"] = str(directory)
        self.result["attempts"].append(attempt)
        attempt_metadata = directory / "metadata.json"
        attempt_metadata.write_text(json.dumps(attempt))
        before = attempt_metadata.read_bytes()
        self.write_metadata()
        assess_run(self.metadata, apply=True)
        root = json.loads(self.metadata.read_text())
        saved = json.loads(attempt_metadata.read_text())
        self.assertNotIn("retrospective_assessment", root["attempts"][0])
        self.assertEqual(saved["retrospective_assessment"], root["retrospective_assessment"])
        self.assertEqual(saved["retrospective_assessment"], root["attempts"][-1]["retrospective_assessment"])
        self.assertEqual(root["retrospective_assessment"]["evidence"]["source"], "continue-1/stdout.txt")
        self.assertEqual(attempt_metadata.with_name("metadata.json" + BACKUP_SUFFIX).read_bytes(), before)

    def test_terminal_displays_retrospective_label_without_relaxing_strict_rules(self):
        assess_run(self.metadata, apply=True)
        result = json.loads(self.metadata.read_text())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _print_task_status(result)
        self.assertIn("Task status: FAILURE (timeout)", output.getvalue())
        self.assertIn("Validation: NOT RUN", output.getvalue())
        self.assertIn("Retrospective assessment: Conditional Success", output.getvalue())
        self.assertIn("cleanup and post-termination validation unverified", output.getvalue())
        self.assertIn("Retrospective evidence: stdout.txt:1", output.getvalue())
        self.assertEqual(_task_outcome(result)[0], "failed")
        self.assertFalse(recovery_validation_passed(result))

    def test_command_defaults_to_preview_and_apply_is_explicit(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["--results-dir", str(self.root)]), 0)
        self.assertIn("eligible: Conditional Success (retrospective)", output.getvalue())
        self.assertNotIn("retrospective_assessment", json.loads(self.metadata.read_text()))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--results-dir", str(self.root), "--apply"]), 0)
        self.assertIn("retrospective_assessment", json.loads(self.metadata.read_text()))


if __name__ == "__main__":
    unittest.main()
