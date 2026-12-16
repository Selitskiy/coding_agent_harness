from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agent_harness.config import resolve_state_capture
from agent_harness.source_capture import StateCapture, capture_source, read_evidence, read_snapshot


class SourceCaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "original"
        self.source.mkdir()
        (self.source / "kernel.cu").write_text("__global__ void f() {}\n")
        self.run = self.root / "results/run"
        self.run.mkdir(parents=True)

    def test_snapshot_is_portable_and_detects_changed_bytes(self):
        (self.source / "CMakeLists.txt").write_text("not source")
        (self.source / "build_x").mkdir()
        (self.source / "build_x/no.cxx").write_text("ignore")
        (self.source / "link.cu").symlink_to(self.source / "kernel.cu")
        reference = capture_source(self.source, self.run / "snapshot", self.run)
        self.assertEqual(reference["status"], "complete")
        manifest, files = read_snapshot(self.run, reference)
        self.assertEqual(list(files), ["kernel.cu"])
        moved = self.root / "moved"
        shutil.move(self.run, moved)
        self.assertEqual(read_snapshot(moved, reference)[1], files)
        (moved / "snapshot/files/kernel.cu").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            read_snapshot(moved, reference)

    def test_results_inside_source_scope_are_excluded_from_capture(self):
        nested_run = self.source / "results/current"
        nested_run.mkdir(parents=True)
        (nested_run / "old-copy.cu").write_text("not project code")
        reference = capture_source(self.source, nested_run / "state_capture/start", nested_run)
        manifest, files = read_snapshot(nested_run, reference)
        self.assertEqual(list(files), ["kernel.cu"])
        self.assertEqual(manifest["excluded_artifact_directory"], "results")

    def test_missing_directory_and_partial_write_are_unavailable(self):
        missing = capture_source(self.root / "absent", self.run / "missing", self.run)
        self.assertEqual(missing["status"], "unavailable")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            read_snapshot(self.run, missing)
        from agent_harness import source_capture
        original = source_capture.atomic_bytes
        def fail_source(path, raw):
            if Path(path).suffix == ".cu":
                raise OSError("disk full")
            original(path, raw)
        with patch.object(source_capture, "atomic_bytes", side_effect=fail_source):
            partial = capture_source(self.source, self.run / "partial", self.run)
        self.assertEqual(partial["status"], "unavailable")
        self.assertIn("disk full", partial["reason"])

    def test_snapshot_rejects_stale_destination_and_symlink_evidence(self):
        reference = capture_source(self.source, self.run / "snapshot", self.run)
        with self.assertRaisesRegex(ValueError, "already exists"):
            capture_source(self.source, self.run / "snapshot", self.run)
        original = self.run / reference["file"]
        moved = original.with_suffix(".saved")
        original.rename(moved)
        original.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            read_snapshot(self.run, reference)

    def test_configuration_checks_names_types_and_reference_location(self):
        exp = {"metrics_subdirectories": {"src": "src"}, "state_capture": {
            "enabled": True, "source_scope": "src", "code_reference_dir": str(self.source)}}
        workspace = self.root / "workspace"
        settings = resolve_state_capture(exp, self.root, workspace)
        self.assertEqual(settings["workspace_source"], str(workspace / "src"))
        self.assertTrue(settings["capture_prompts"])
        for change in ({"source_scope": "unknown"}, {"capture_prompts": "true"}, {"typo": True},
                       {"code_reference_dir": str(workspace / "src")}):
            bad = deepcopy(exp)
            bad["state_capture"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_state_capture(bad, self.root, workspace)


class CaptureRunnerTests(unittest.TestCase):
    def setUp(self):
        from tests.test_validation_runner import ValidationRunnerTests
        fixture = ValidationRunnerTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.f = fixture
        self.source = fixture.workspace / "src"
        self.source.mkdir()
        (self.source / "kernel.cxx").write_text("int old() { return 0; }\n")
        self.original = fixture.root / "original"
        shutil.copytree(self.source, self.original)
        fixture.experiment.update(metrics_subdirectories={"src": "src"}, state_capture={
            "enabled": True, "source_scope": "src", "code_reference_dir": str(self.original), "capture_prompts": True})

    def test_agent_source_and_exact_prompt_are_saved_before_validation(self):
        self.f.agent.write_text("from pathlib import Path; import sys,json\n"
            "assert sys.stdin.read() == 'initial'\n"
            "Path('src/kernel.cxx').write_text('int port() { return 1; }\\n')\n"
            "print(json.dumps({'result':'All Tests Complete'}))\n")
        result = self.f.run_task()
        root = Path(result["run_dir"])
        block = result["state_capture"]
        self.assertEqual(read_evidence(root, block["prompt"]), b"initial")
        self.assertIn(b"old", read_snapshot(root, block["start"])[1]["kernel.cxx"])
        self.assertIn(b"port", read_snapshot(root, block["end"])[1]["kernel.cxx"])
        self.assertTrue(block["initial_matches_reference"])
        link = json.loads(read_evidence(root, result["validation"]["boundary_link"]))
        self.assertEqual(link["status"], "verified")
        self.assertEqual(link["invocation_id"], block["invocation_id"])
        self.assertEqual(json.loads((root / "state_capture/index.json").read_text())["invocations"][0], block)

    def test_validator_source_changes_invalidate_pair_without_changing_verdict(self):
        self.f.validator.write_text("from pathlib import Path; Path('src/kernel.cxx').write_text('int changed;')")
        result = self.f.run_task()
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(result["validation"]["boundary_link"]["status"], "unverified")

    def test_failed_and_timed_out_agents_still_preserve_complete_code(self):
        for code in ("raise SystemExit(2)", "import time; time.sleep(10)"):
            with self.subTest(code=code):
                self.f.agent.write_text("from pathlib import Path; Path('src/kernel.cxx').write_text('int partial;')\n" + code)
                self.f.experiment["timeout_seconds"] = 1
                result = self.f.run_task()
                self.assertIn(result["status"], {"nonzero_exit", "timeout"})
                self.assertEqual(result["state_capture"]["end"]["status"], "complete")

    def test_continuations_save_feedback_prompts_and_invocation_lineage(self):
        self.f.experiment["max_continue_loops"] = 1
        self.f.validator.write_text("raise SystemExit(1)")
        result = self.f.run_task()
        first, last = [a["state_capture"] for a in result["attempts"]]
        root = Path(result["run_dir"])
        self.assertNotEqual(first["invocation_id"], last["invocation_id"])
        self.assertEqual(last["previous_invocation_id"], first["invocation_id"])
        self.assertEqual(last["continuation_index"], 1)
        self.assertIn(b"Harness validation", read_evidence(root, last["prompt"]))
        self.assertEqual(result["status"], "validation_failed")

    def test_provider_retry_is_bound_to_enclosing_validation(self):
        self.f.config["agents"]["test"]["kind"] = "codex"
        self.f.agent.write_text("""from pathlib import Path
import json, sys
p=Path('attempt-count')
n=int(p.read_text()) if p.exists() else 0
p.write_text(str(n+1))
print(json.dumps({'type':'thread.started','thread_id':'session'}))
if n == 0:
    print(json.dumps({'type':'error','message':'service unavailable'}))
    sys.exit(1)
Path('src/kernel.cxx').write_text('int retried;')
print(json.dumps({'type':'item.completed','item':{'id':'a','type':'agent_message','text':'All Tests Complete'}}))
""")
        with patch("agent_harness.runner._retry_sleep"):
            # Retry scheduling requires a budget exceeding its bounded delay.
            self.f.experiment["timeout_seconds"] = 120
            result = self.f.run_task()
        self.assertEqual(result["provider_retry_count"], 1)
        first, last = [a["state_capture"] for a in result["provider_attempts"]]
        self.assertEqual(last["provider_retry_index"], 1)
        self.assertEqual(last["previous_invocation_id"], first["invocation_id"])
        self.assertEqual(result["validation"]["boundary_link"]["invocation_id"], last["invocation_id"])

    def test_dry_run_plans_capture_without_creating_artifacts(self):
        result = self.f.run_task(dry_run=True)
        self.assertTrue(result["state_capture_plan"]["enabled"])
        self.assertFalse((self.f.root / "results").exists())

    def test_missing_reference_is_reported_and_does_not_stop_execution(self):
        shutil.rmtree(self.original)
        result = self.f.run_task()
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(result["state_capture"]["references"]["code"]["status"], "unavailable")
        self.assertEqual(result["state_capture"]["end"]["status"], "complete")

    def test_validation_uses_frozen_result_after_live_reference_changes(self):
        from agent_state_model.result_boundaries import DEFAULT_REFERENCE
        reference = self.f.root / "reference.json"
        reference.write_bytes(DEFAULT_REFERENCE.read_bytes())
        self.f.experiment["state_capture"]["result_reference_file"] = str(reference)
        self.f.agent.write_text("from pathlib import Path; import json\n"
            f"Path({str(reference)!r}).write_text('{{}}')\n"
            "print(json.dumps({'result':'All Tests Complete'}))\n")
        self.f.validator.write_text("import os,json\nfrom pathlib import Path\n"
            "reference=Path(os.environ['AGENT_HARNESS_RESULT_REFERENCE_FILE'])\n"
            "assert reference.name == 'result.json'\n"
            "assert len(json.loads(reference.read_bytes())['cells']) == 46\n")
        result = self.f.run_task()
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(reference.read_text(), "{}")


if __name__ == "__main__":
    unittest.main()
