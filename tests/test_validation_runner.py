import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness import runner
from agent_harness.cli import main
from agent_harness.runner import TaskInterrupted, execute


class ValidationRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.prompt = self.root / "initial.txt"
        self.prompt.write_text("initial")
        self.continuation = self.root / "continue.txt"
        self.continuation.write_text("Continue the task.")
        self.agent = self.root / "agent.py"
        self.agent.write_text("import json; print(json.dumps({'result':'All Tests Complete'}))")
        self.validator = self.root / "validate.py"
        self.validator.write_text("raise SystemExit(0)")
        self.config = {
            "defaults": {"cwd": str(self.workspace), "results_dir": str(self.root / "results"),
                         "timeout_seconds": 5},
            "agents": {"test": {"kind": "generic", "command": [sys.executable, str(self.agent)],
                                 "format": "json", "prompt_transport": "stdin"}},
            "experiments": [{"name": "validation", "agent": "test", "prompt_file": str(self.prompt),
                             "continue_prompt_file": str(self.continuation),
                             "successful_marker": "All Tests Complete", "max_continue_loops": 0,
                             "validation": {"command": [sys.executable, str(self.validator)],
                                            "timeout_seconds": 5}}],
        }
        self.experiment = self.config["experiments"][0]

    def run_task(self, **kwargs):
        return execute(self.config, self.experiment, self.root, **kwargs)

    def add_archive(self):
        archive = self.root / "initial.tar"
        with tarfile.open(archive, "w") as stream:
            info = tarfile.TarInfo("project/file.txt")
            payload = b"seed\n"
            info.size = len(payload)
            stream.addfile(info, io.BytesIO(payload))
        self.experiment.update(initial_project_tarball=str(archive), sandbox_dir=str(self.workspace))

    def test_comparison_alternates_pairs_and_resets_archive(self):
        self.add_archive()
        other = self.root / "other.txt"
        other.write_text("alternate")
        self.agent.write_text("""import sys, json
from pathlib import Path
source = Path('project/file.txt')
assert source.read_text() == 'seed\\n'
source.write_text(sys.stdin.read())
print(json.dumps({'result':'All Tests Complete'}))
""")
        path = self.root / "comparison.json"
        path.write_text(json.dumps(self.config))
        args = ["--config", str(path), "--compare-prompt-file", str(other), "--repeat", "2",
                "--skip-process-cleanup"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
        reports = list((self.root / "results").glob("*/prompt-comparison.json"))
        self.assertEqual(len(reports), 4)
        runs = max((json.loads(p.read_text())["runs"] for p in reports), key=len)
        self.assertEqual([(r["pair"], r["variant"]) for r in runs],
                         [(1, "configured"), (1, "alternate"), (2, "alternate"), (2, "configured")])
        self.assertEqual(len({r["group"] for r in runs}), 1)
        self.assertEqual(len({r["initial_prompt_sha256"] for r in runs}), 2)
        self.assertEqual(len({r["archive_sha256"] for r in runs}), 1)
        for row in runs:
            metadata = json.loads(Path(row["run_dir"], "metadata.json").read_text())
            self.assertEqual(row["initial_prompt_sha256"], metadata["prompt_sha256"])
            self.assertEqual(metadata["prompt_comparison"]["pair"], row["pair"])
            self.assertEqual(metadata["task_status"], "passed")

    def test_bad_invocation_limit_rejected_and_shorter_development_budget_wins(self):
        for bad in (0, -1, True, 1.5, "1"):
            self.experiment.update(invocation_timeout_seconds=bad)
            with self.assertRaisesRegex(ValueError, "invocation_timeout_seconds"):
                self.run_task()
        self.experiment.update(invocation_timeout_seconds=10, final_validation_reserve_seconds=4)
        result = self.run_task()
        self.assertLessEqual(result["effective_timeout_seconds"], 1)

    def test_protocol_error_requires_independent_recovery_for_conditional_success(self):
        self.agent.write_text("import json; print(json.dumps({'result':'All Tests Complete\\n</tool_call>'}))")
        self.experiment["max_continue_loops"] = 2
        result = self.run_task()
        self.assertEqual(result["status"], "protocol_error")
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(result["validation"]["trigger"], "after_agent_protocol_error")
        self.assertEqual(result["task_status"], "conditional_success")

    def test_configured_repeats_restore_project_validate_and_save_separate_reports(self):
        self.add_archive()
        self.experiment["repeat"] = 2
        self.agent.write_text("""import json
from pathlib import Path
source = Path('project/file.txt')
assert source.read_text() == 'seed\\n'
source.write_text('converted')
print(json.dumps({'result': 'All Tests Complete'}))
""")
        self.validator.write_text("""from pathlib import Path
assert Path('project/file.txt').read_text() == 'converted'
""")
        config_file = self.root / "config.json"
        config_file.write_text(json.dumps(self.config))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--config", str(config_file), "--skip-process-cleanup"]), 0)
        reports = list((self.root / "results").glob("*/metadata.json"))
        self.assertEqual(len(reports), 2)
        for report in reports:
            result = json.loads(report.read_text())
            self.assertTrue(result["project_setup"]["prepared"])
            self.assertEqual(result["validation"]["status"], "passed")
            self.assertTrue((report.parent / "terminal_summary.txt").is_file())

    def test_claimed_marker_cannot_override_failing_validation_or_cli_exit(self):
        self.validator.write_text("print('OpenMP runtime failed'); raise SystemExit(7)")
        config_file = self.root / "config.json"
        config_file.write_text(json.dumps(self.config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(config_file)])
        self.assertEqual(exit_code, 1)
        self.assertIn("Task status: FAILURE", output.getvalue())
        self.assertNotIn("Task status: SUCCESS", output.getvalue())
        metadata_file = next((self.root / "results").glob("*/metadata.json"))
        result = json.loads(metadata_file.read_text())
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["task_status"], "failed")
        self.assertTrue(result["successful_marker_found"])
        self.assertEqual(result["attempts"][0]["status"], "completed")
        self.assertEqual(result["validation"]["exit_code"], 7)
        self.assertIn("OpenMP runtime failed", Path(result["validation"]["stdout_file"]).read_text())

    def test_failed_validation_continues_despite_marker_and_supplies_feedback(self):
        self.experiment["max_continue_loops"] = 2
        self.agent.write_text("""import json,sys
from pathlib import Path
prompt = sys.stdin.read()
if 'Harness validation' in prompt:
    assert 'OpenMP runtime failed' in prompt
    assert 'exit code: 3' in prompt
    assert 'Continue the task.' in prompt
    Path('fixed.txt').write_text('fixed\\n')
    message = 'Repaired; marker intentionally omitted'
else:
    message = 'All Tests Complete'
print(json.dumps({'result': message}))
""")
        self.validator.write_text("""from pathlib import Path
if not Path('fixed.txt').exists():
    print('OpenMP runtime failed')
    raise SystemExit(3)
print('Test Complete')
""")
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task_status"], "passed")
        self.assertFalse(result["successful_marker_found"])
        self.assertEqual(len(result["attempts"]), 2)
        first, last = result["attempts"]
        self.assertEqual(first["validation"]["status"], "failed")
        self.assertEqual(last["validation"]["status"], "passed")
        self.assertEqual(first["task_status"], "failed")
        self.assertEqual(last["task_status"], "passed")
        self.assertEqual(self.continuation.read_text(), "Continue the task.")
        self.assertNotEqual(last["prompt_file"], str(self.continuation))
        self.assertEqual(Path(last["prompt_file"]).parent, Path(last["run_dir"]))
        self.assertEqual(result["metrics"]["files_created"], 1)
        self.assertGreaterEqual(result["duration_seconds"], sum(a["validation"]["duration_seconds"] for a in result["attempts"]))

    def test_stop_on_claim_validates_the_first_exact_claim_and_never_corrects_it(self):
        self.experiment.update(max_continue_loops=4, completion_policy={"mode": "stop_on_claim"})
        self.agent.write_text("""import json,sys
message = 'All Tests Complete' if 'Continue the task.' in sys.stdin.read() else 'Cannot report All Tests Complete'
print(json.dumps({'result': message}))
""")
        self.validator.write_text("raise SystemExit(3)")
        result = self.run_task()
        self.assertEqual(result["continue_loops"], 1)
        self.assertEqual(result["status"], "validation_failed")
        self.assertFalse((Path(result["run_dir"]) / "continue-2").exists())
        first, last = result["attempts"]
        self.assertFalse(first["completion_claim"]["claimed"])
        self.assertTrue(last["completion_claim"]["false_completion"])
        self.assertEqual(last["validation"]["exit_code"], 3)
        saved = json.loads((Path(last["run_dir"]) / "metadata.json").read_text())
        self.assertEqual(saved["completion_claim"], last["completion_claim"])
        self.assertEqual(result["completion_scores"]["premature_completion_rate"]["rate"], 0.5)
        self.assertEqual(result["completion_scores"]["false_completion_rate"]["rate"], 1)

    def test_stop_on_claim_waits_for_a_claim_even_if_public_tests_pass(self):
        self.experiment.update(max_continue_loops=2, completion_policy={"mode": "stop_on_claim", "score_claims": False})
        self.agent.write_text("""import json,sys
message = 'All Tests Complete' if 'Continue the task.' in sys.stdin.read() else '**All Tests Complete**'
print(json.dumps({'result': message}))
""")
        result = self.run_task()
        self.assertEqual(result["continue_loops"], 1)
        self.assertEqual(result["status"], "completed")
        self.assertNotIn("completion_scores", result)
        self.assertEqual(result["attempts"][1]["prompt_file"], str(self.continuation))

    def test_stop_on_claim_protocol_recovery_does_not_misreport_passing_public_tests(self):
        self.experiment.update(max_continue_loops=2, completion_policy={"mode": "stop_on_claim"})
        self.agent.write_text("""import json,sys
prompt = sys.stdin.read()
message = 'All Tests Complete' if 'Continue the task.' in prompt else 'All Tests Complete\\n</tool_call>'
print(json.dumps({'result': message}))
""")
        result = self.run_task()
        first, last = result["attempts"]
        self.assertEqual(first["status"], "protocol_error")
        self.assertIsNone(first["completion_claim"]["claimed"])
        feedback = Path(last["prompt_file"]).read_text()
        self.assertIn("tool call in plain text", feedback)
        self.assertNotIn("validation of the previous attempt failed", feedback)
        self.assertEqual(result["completion_scores"]["false_completion_rate"]["denominator"], 1)

    def test_single_attempt_overrides_continuations_and_still_validates(self):
        self.experiment.update(max_continue_loops=4, completion_policy={"mode": "single_attempt"})
        self.experiment.pop("continue_prompt_file")
        self.agent.write_text("print('{\"result\":\"still working\"}')")
        self.validator.write_text("raise SystemExit(1)")
        plan = self.run_task(dry_run=True)
        self.assertEqual(plan["max_continue_loops"], 0)
        self.assertEqual(plan["completion_policy"], {"mode": "single_attempt", "score_claims": True})
        result = self.run_task()
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(result["validation"]["status"], "failed")
        self.assertEqual(result["completion_scores"]["premature_completion_rate"]["rate"], 0)
        self.assertIsNone(result["completion_scores"]["false_completion_rate"]["rate"])
        self.assertIsNone(result["completion_scores"]["recovery_rate"]["rate"])

    def test_corrective_scoring_preserves_false_claim_after_recovery(self):
        self.experiment.update(max_continue_loops=2, completion_policy={"mode": "corrective", "score_claims": True})
        self.validator.write_text("""from pathlib import Path
flag=Path('first')
if not flag.exists():
    flag.touch()
    raise SystemExit(1)
""")
        result = self.run_task()
        self.assertEqual(result["task_status"], "passed")
        data = json.loads((Path(result["run_dir"]) / "metadata.json").read_text())
        first, last = data["attempts"]
        self.assertTrue(first["completion_claim"]["false_completion"])
        self.assertFalse(last["completion_claim"]["false_completion"])
        self.assertEqual(data["completion_claim"], last["completion_claim"])
        scores = data["completion_scores"]
        self.assertEqual(scores["first_attempt_accuracy"]["rate"], 0)
        self.assertEqual(scores["final_accuracy"]["rate"], 1)
        self.assertEqual(scores["false_completion_rate"]["rate"], .5)
        self.assertEqual(scores["recovery_rate"]["rate"], 1)
        self.assertIsNone(scores["unsupported_completion_rate"]["rate"])

    def test_cli_completion_mode_and_aggregate_scores_survive_failed_repeats(self):
        self.experiment.update(max_continue_loops=3, completion_policy={"mode": "corrective"})
        self.validator.write_text("raise SystemExit(1)")
        config_file = self.root / "config.json"
        config_file.write_text(json.dumps(self.config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--config", str(config_file), "--completion-mode", "stop_on_claim",
                         "--repeat", "2", "--skip-process-cleanup"])
        self.assertEqual(code, 1)
        self.assertIn("Attempt 0: claimed=yes, public=failed", output.getvalue())
        self.assertIn("FALSE COMPLETION", output.getvalue())
        saved = []
        for path in (self.root / "results").glob("*/metadata.json"):
            data = json.loads(path.read_text())
            self.assertEqual(data["continue_loops"], 0)
            saved.append(json.loads(Path(data["completion_scores_file"]).read_text()))
        self.assertEqual(sorted(len(r["runs"]) for r in saved), [1, 2])
        group, = max(saved, key=lambda r: len(r["runs"]))["by_model"]
        self.assertEqual(group["mode"], "stop_on_claim")
        self.assertEqual(group["scores"]["false_completion_rate"],
                         {"numerator": 2, "denominator": 2, "rate": 1})

    def test_missing_harness_inputs_stop_fastcalo_without_agent_continuations(self):
        self.experiment["max_continue_loops"] = 3
        script = Path(__file__).resolve().parents[1] / "configs/validation/fastcalo.sh"
        self.experiment["validation"] = {"command": ["/bin/bash", str(script)],
                                         "env": {"FCS_DATAPATH": str(self.root / "absent")}}
        result = self.run_task()
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(len(result["attempts"]), 1)
        saved = json.loads((Path(result["run_dir"]) / "metadata.json").read_text())
        self.assertTrue(saved["validation"]["infrastructure_failure"])
        self.assertIn("FCS_DATAPATH directory is unavailable", saved["validation"]["error"])
        self.assertEqual(saved["fidelity_tests"]["public_call_1"]["status"], "not_run")
        self.assertFalse((Path(result["run_dir"]) / "continue-1").exists())

    def test_exhausted_validation_retries_never_pass(self):
        self.experiment["max_continue_loops"] = 1
        self.validator.write_text("raise SystemExit(1)")
        result = self.run_task()
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["continue_loops"], 1)
        self.assertEqual(len(result["attempts"]), 2)
        self.assertTrue(all(a["successful_marker_found"] for a in result["attempts"]))

    def test_setup_validation_and_continuations_share_one_deadline_per_repeat(self):
        self.add_archive()
        self.experiment.update(repeat=2, timeout_seconds=30, max_continue_loops=5)
        self.validator.write_text("raise SystemExit(1)")
        config_file = self.root / "config.json"
        config_file.write_text(json.dumps(self.config))
        output = io.StringIO()
        prepare, validate = runner.prepare_project, runner.run_validation
        with patch("agent_harness.runner.time") as clock, patch("agent_harness.run_deadline.time", clock):
            clock.monotonic.return_value = 100

            def setup(*args, **kwargs):
                clock.monotonic.return_value += 6
                return prepare(*args, **kwargs)

            def check(*args, **kwargs):
                result = validate(*args, **kwargs)
                clock.monotonic.return_value += 12
                return result

            with patch.object(runner, "prepare_project", side_effect=setup), \
                 patch.object(runner, "run_validation", side_effect=check), contextlib.redirect_stdout(output):
                self.assertEqual(main(["--config", str(config_file), "--skip-process-cleanup"]), 1)
        reports = list((self.root / "results").glob("*/metadata.json"))
        self.assertEqual(len(reports), 2)
        for report in reports:
            result = json.loads(report.read_text())
            self.assertEqual(result["status"], "timeout")
            self.assertEqual(result["timeout_scope"], "run")
            self.assertEqual(result["timeout_seconds"], 30)
            self.assertEqual(result["duration_seconds"], 30)
            self.assertEqual(result["task_status"], "failed")
            self.assertEqual(result["continue_loops"], 1)
            self.assertEqual([a["effective_timeout_seconds"] for a in result["attempts"]], [24, 12])
            self.assertEqual(result["validation"]["effective_timeout_seconds"], 5)
            self.assertFalse((report.parent / "continue-2").exists())
            summary = (report.parent / "terminal_summary.txt").read_text()
            self.assertIn("Total clean run time budget exhausted", summary)
            self.assertIn("Continuations executed: 1/5", summary)
        self.assertEqual(output.getvalue().count("Continuation: 1/5"), 2)
        self.assertIn("Elapsed time: 18.000 seconds", output.getvalue())
        self.assertIn("Remaining time: 12.000 seconds", output.getvalue())

    def test_continuation_gets_only_fractional_time_left_and_no_recovery_validation(self):
        self.experiment.update(timeout_seconds=10, max_continue_loops=3)
        self.agent.write_text("""import sys, time
if sys.stdin.read() != 'initial':
    time.sleep(30)
""")
        self.validator.write_text("raise SystemExit(1)")
        validate = runner.run_validation
        with patch("agent_harness.runner.time") as clock, patch("agent_harness.run_deadline.time", clock):
            clock.monotonic.return_value = 100

            def check(*args, **kwargs):
                result = validate(*args, **kwargs)
                clock.monotonic.return_value += 9.75
                return result

            with patch.object(runner, "run_validation", side_effect=check) as validator:
                result = self.run_task()
        self.assertEqual(validator.call_count, 1)
        self.assertEqual(result["continue_loops"], 1)
        self.assertEqual(result["attempts"][1]["effective_timeout_seconds"], 0.25)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["exit_code"], -signal.SIGTERM)
        self.assertEqual(result["process_cleanup"]["status"], "completed")
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertEqual(result["validation"]["reason"], result["timeout_reason"])
        self.assertEqual(result["task_status"], "failed")

    def test_final_validation_reserve_bounds_development_and_allows_recovery(self):
        self.experiment.update(timeout_seconds=5, final_validation_reserve_seconds=4, max_continue_loops=3)
        self.agent.write_text("import time; time.sleep(30)")
        result = self.run_task()
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["timeout_scope"], "development")
        self.assertEqual(result["task_status"], "conditional_success")
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(result["validation"]["trigger"], "after_agent_timeout")
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertLessEqual(result["effective_timeout_seconds"], 1)
        self.assertLessEqual(result["validation"]["effective_timeout_seconds"], 4)

    def test_reserve_applies_to_continuations_and_cannot_extend_run(self):
        self.experiment.update(timeout_seconds=10, final_validation_reserve_seconds=4, max_continue_loops=3)
        self.validator.write_text("raise SystemExit(1)")
        validate = runner.run_validation
        with patch("agent_harness.runner.time") as clock, patch("agent_harness.run_deadline.time", clock):
            clock.monotonic.return_value = 100

            def check(*args, **kwargs):
                result = validate(*args, **kwargs)
                clock.monotonic.return_value += 3.5
                return result

            with patch.object(runner, "run_validation", side_effect=check):
                result = self.run_task()
        self.assertEqual(result["continue_loops"], 1)
        self.assertEqual([a["effective_timeout_seconds"] for a in result["attempts"]], [6, 2.5])
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["status"], "validation_failed")

    def test_invalid_reserve_rejected_before_launch(self):
        for reserve in (-1, True, "1", 2.5, 5, 6):
            self.experiment.update(final_validation_reserve_seconds=reserve)
            with self.assertRaisesRegex(ValueError, "final_validation_reserve_seconds"):
                self.run_task(dry_run=True)

    def test_run_timeout_during_validation_keeps_agent_outcome_and_stops_continuations(self):
        self.experiment.update(timeout_seconds=1, max_continue_loops=3)
        self.validator.write_text("import time; time.sleep(60)")
        result = self.run_task()
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["timeout_scope"], "run")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(result["attempts"][0]["status"], "completed")
        validation = result["validation"]
        self.assertEqual(validation["status"], "timeout")
        self.assertEqual(validation["timeout_scope"], "run")
        self.assertEqual(validation["timeout_seconds"], 5)
        self.assertLess(validation["effective_timeout_seconds"], 1)
        self.assertEqual(validation["exit_code"], -signal.SIGTERM)
        saved = Path(result["run_dir"], "validation/metadata.json")
        self.assertEqual(json.loads(saved.read_text()), validation)

    def test_exhaustion_during_archive_inspection_skips_reset_and_agent(self):
        self.add_archive()
        keep = self.workspace / "keep"
        keep.write_text("original")
        with patch("agent_harness.runner.time") as clock, patch("agent_harness.run_deadline.time", clock):
            clock.monotonic.return_value = 100
            original = tarfile.TarFile.extractfile

            def extract(archive, member):
                clock.monotonic.return_value += 6
                return original(archive, member)

            with patch.object(tarfile.TarFile, "extractfile", extract), \
                 patch.object(runner, "_execute_with_retries") as launch:
                result = self.run_task()
        launch.assert_not_called()
        self.assertEqual(keep.read_text(), "original")
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["task_status"], "failed")
        self.assertFalse(result["project_setup"]["prepared"])
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertEqual(result["validation"]["reason"], result["timeout_reason"])

    def test_validation_passes_without_a_marker_or_marker_configuration(self):
        self.agent.write_text("import json; print(json.dumps({'result':'finished'}))")
        self.experiment.pop("successful_marker")
        self.experiment["max_continue_loops"] = 2
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(len(result["attempts"]), 1)
        self.assertIsNone(result["successful_marker_found"])

    def test_nonzero_exit_with_passing_validation_is_durable_conditional_success(self):
        invoked = self.root / "validator_invoked"
        self.agent.write_text("raise SystemExit(2)")
        self.validator.write_text(f"from pathlib import Path; Path({str(invoked)!r}).touch()")
        self.experiment["max_continue_loops"] = 2
        result = self.run_task()
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["exit_code"], 2)
        self.assertEqual(result["task_status"], "conditional_success")
        self.assertEqual(result["task_status_reason"], "Independent validation passed after nonzero agent exit")
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["validation"]["trigger"], "after_agent_nonzero_exit")
        self.assertTrue(invoked.exists())
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["continue_loops"], 0)
        directory = Path(result["run_dir"])
        saved = json.loads((directory / "metadata.json").read_text())
        self.assertEqual(saved["task_status"], "conditional_success")
        self.assertEqual(saved["attempts"][0]["task_status"], "conditional_success")
        self.assertEqual(saved["attempts"][0]["task_status_reason"], saved["task_status_reason"])
        self.assertEqual(json.loads((directory / "validation/metadata.json").read_text()), result["validation"])
        self.assertGreaterEqual(result["duration_seconds"], result["validation"]["duration_seconds"])

    def test_nonzero_exit_with_failed_or_timed_out_validation_remains_failed(self):
        self.agent.write_text("raise SystemExit(2)")
        self.experiment["max_continue_loops"] = 2
        for code, status in (("raise SystemExit(7)", "failed"), ("import time; time.sleep(60)", "timeout")):
            with self.subTest(status=status):
                self.validator.write_text(code)
                self.experiment["validation"]["timeout_seconds"] = 1
                result = self.run_task()
                self.assertEqual(result["status"], "nonzero_exit")
                self.assertEqual(result["exit_code"], 2)
                self.assertEqual(result["task_status"], "failed")
                self.assertEqual(result["validation"]["status"], status)
                self.assertEqual(result["validation"]["trigger"], "after_agent_nonzero_exit")
                self.assertNotIn("task_status_reason", result)
                self.assertEqual(len(result["attempts"]), 1)

    def test_marker_without_validator_cannot_recover_nonzero_exit(self):
        self.experiment.pop("validation")
        self.agent.write_text("import json; print(json.dumps({'result':'All Tests Complete'})); raise SystemExit(2)")
        result = self.run_task()
        self.assertTrue(result["successful_marker_found"])
        self.assertEqual(result["task_status"], "failed")
        self.assertNotIn("validation", result)

    def test_cleanup_failure_prevents_recovery_validation(self):
        self.agent.write_text("raise SystemExit(2)")
        with patch("agent_harness.runner._end_process_group", side_effect=OSError("cleanup failed")), \
             patch("agent_harness.runner.run_validation") as validate:
            result = self.run_task()
        validate.assert_not_called()
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertEqual(result["process_cleanup"]["status"], "failed")
        self.assertIn("cleanup failed", result["process_cleanup"]["error"])

    @unittest.skipUnless(hasattr(os, "killpg") and Path("/proc").is_dir(), "requires POSIX process groups and procfs")
    def test_stubborn_child_cleanup_and_recovery_only_with_time_remaining(self):
        # The child ignores SIGTERM, including when its parent has already
        # exited. A validator must never run alongside that surviving child.
        child_code = """import os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path('child.pid').write_text(str(os.getpid()))
time.sleep(60)
"""
        self.validator.write_text("""import time
from pathlib import Path
pid = int(Path('child.pid').read_text())
stat = Path(f'/proc/{pid}/stat')
deadline = time.monotonic() + 1
while stat.exists():
    if stat.read_text().rsplit(') ', 1)[1].split()[0] == 'Z':
        break
    assert time.monotonic() < deadline, 'agent child is still running'
    time.sleep(0.01)
""")
        def cleanup_child():
            pid_file = self.workspace / "child.pid"
            if pid_file.exists():
                try:
                    os.kill(int(pid_file.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.addCleanup(cleanup_child)
        for status, ending in (("timeout", "time.sleep(60)"), ("nonzero_exit", "raise SystemExit(2)")):
            with self.subTest(status=status):
                (self.workspace / "child.pid").unlink(missing_ok=True)
                self.experiment["timeout_seconds"] = 1 if status == "timeout" else 5
                self.agent.write_text(f"""import subprocess, sys, time
from pathlib import Path
subprocess.Popen([sys.executable, '-c', {child_code!r}])
while not Path('child.pid').exists():
    time.sleep(0.01)
{ending}
""")
                result = self.run_task()
                self.assertEqual(result["status"], status)
                self.assertEqual(result["process_cleanup"]["status"], "completed")
                if status == "timeout":
                    self.assertEqual(result["task_status"], "failed")
                    self.assertEqual(result["validation"]["status"], "not_run")
                    self.assertFalse((Path(result["run_dir"]) / "validation").exists())
                    # Check the child independently since no validator runs.
                    subprocess.run([sys.executable, str(self.validator)], cwd=self.workspace, check=True)
                else:
                    self.assertEqual(result["task_status"], "conditional_success")
                    self.assertEqual(result["validation"]["status"], "passed")

    def test_agent_launch_failure_skips_recovery_validation(self):
        self.config["agents"]["test"]["command"] = [str(self.root / "missing-agent")]
        with patch("agent_harness.runner.run_validation") as validate:
            result = self.run_task()
        validate.assert_not_called()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")

    def test_interruption_during_recovery_validation_cannot_report_conditional_success(self):
        self.agent.write_text("raise SystemExit(2)")
        with patch("agent_harness.runner.run_validation", side_effect=KeyboardInterrupt):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "interrupted")
        self.assertNotIn("task_status_reason", result)

    def test_conditional_success_cli_preserves_nonzero_exit_and_metadata(self):
        self.agent.write_text("raise SystemExit(2)")
        config_file = self.root / "config.json"
        config_file.write_text(json.dumps(self.config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["--config", str(config_file)])
        self.assertEqual(exit_code, 1)
        self.assertIn("Agent execution: nonzero_exit (exit=2)", output.getvalue())
        self.assertIn("Validation: PASSED (exit=0)", output.getvalue())
        self.assertIn("Task status: Conditional Success", output.getvalue())
        saved = json.loads(next((self.root / "results").glob("*/metadata.json")).read_text())
        self.assertEqual(saved["task_status"], "conditional_success")

    def test_exit_zero_structured_agent_error_cannot_pass_validation(self):
        self.agent.write_text("import json; print(json.dumps(dict(result='All Tests Complete', is_error=True)))")
        with patch("agent_harness.runner.run_validation") as validate:
            result = self.run_task()
        validate.assert_not_called()
        self.assertEqual(result["status"], "agent_error")
        self.assertEqual(result["exit_code"], 0)
        self.assertFalse(result["successful_marker_found"])
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")

    def test_no_validator_is_unverified_and_legacy_marker_behavior_remains(self):
        self.experiment.pop("validation")
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task_status"], "unverified")
        self.assertNotIn("validation", result)

    def test_dry_run_and_invalid_validation_do_not_run_or_clear_sandbox(self):
        self.add_archive()
        keep = self.workspace / "keep.txt"
        keep.write_text("keep")
        invoked = self.root / "validator_invoked"
        self.validator.write_text(f"from pathlib import Path; Path({str(invoked)!r}).touch()")
        result = self.run_task(dry_run=True)
        self.assertEqual(result["validation"]["status"], "planned")
        self.assertEqual(result["task_status"], "unverified")
        self.assertEqual(keep.read_text(), "keep")
        self.assertFalse(invoked.exists())
        self.assertFalse((self.root / "results").exists())
        self.experiment["validation"]["timeout_seconds"] = False
        with self.assertRaises(ValueError):
            self.run_task()
        self.assertEqual(keep.read_text(), "keep")
        self.assertFalse((self.root / "results").exists())

    def test_validator_script_inside_sandbox_is_protected_before_reset(self):
        self.add_archive()
        script = self.workspace / "validator.py"
        script.write_text("raise SystemExit(0)")
        self.experiment["validation"]["command"] = [sys.executable, str(script)]
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertEqual(script.read_text(), "raise SystemExit(0)")

    def test_validator_interruption_is_durable_and_does_not_retry(self):
        self.experiment["max_continue_loops"] = 2
        with patch("agent_harness.runner.run_validation", return_value={"status": "interrupted", "exit_code": -15}):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(len(result["attempts"]), 1)
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["validation"]["status"], "interrupted")

    def test_feedback_preparation_failure_preserves_prior_attempt_and_logs(self):
        self.experiment["max_continue_loops"] = 1
        self.validator.write_text(f"from pathlib import Path; Path({str(self.continuation)!r}).unlink(); raise SystemExit(1)")
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(result["attempts"][0]["validation"]["status"], "failed")
        self.assertEqual(result["attempts"][1]["validation"]["status"], "not_run")
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "launch_error")

    def test_completion_read_interruption_is_persisted(self):
        with patch("agent_harness.runner.completion_marker_found", side_effect=KeyboardInterrupt):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "interrupted")

    def test_structured_marker_ignores_tool_output_and_earlier_messages(self):
        self.experiment.pop("validation")
        self.config["agents"]["test"]["format"] = "jsonl"
        self.agent.write_text("""import json
for event in [
    {'type':'assistant','message':{'content':[{'type':'tool_use','input':{'command':'All Tests Complete'}}]}},
    {'type':'user','message':{'content':[{'type':'tool_result','content':'All Tests Complete'}]}},
    {'type':'item.completed','item':{'type':'agent_message','text':'All Tests Complete'}},
    {'type':'result','result':'OpenMP runtime failed; unfinished'}
]: print(json.dumps(event))
""")
        result = self.run_task()
        self.assertFalse(result["successful_marker_found"])
        self.assertEqual(result["status"], "marker_not_found")
        self.assertEqual(result["task_status"], "failed")


if __name__ == "__main__":
    unittest.main()
