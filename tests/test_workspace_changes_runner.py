import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness import change_reports
from agent_harness.runner import TaskInterrupted, execute


class WorkspaceChangesRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sandbox = self.root / "sandbox"
        self.archive = self.root / "initial.tar"
        self.source_relative = "FCS/FastCaloSimAnalyzer"
        with tarfile.open(self.archive, "w") as archive:
            for name, text in {
                f"{self.source_relative}/changed.py": "old\nkeep\n",
                f"{self.source_relative}/deleted.py": "gone\n",
                f"{self.source_relative}/untouched.py": "same\n",
                "FCS/other.py": "outside\n",
            }.items():
                data = text.encode("utf-8")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("initial", encoding="utf-8")
        self.config = {
            "defaults": {"results_dir": str(self.root / "results"), "timeout_seconds": 5},
            "agents": {"test": {"kind": "generic", "format": "json", "prompt_transport": "stdin"}},
            "experiments": [{
                "name": "changes", "agent": "test", "prompt_file": str(self.prompt),
                "initial_project_tarball": str(self.archive), "sandbox_dir": str(self.sandbox),
                "metrics_subdirectories": {"FastCaloSimAnalyzer": self.source_relative},
            }],
        }
        self.experiment = self.config["experiments"][0]

    def script(self, source):
        path = self.root / "agent.py"
        path.write_text(source, encoding="utf-8")
        self.config["agents"]["test"]["command"] = [sys.executable, str(path)]

    def run_task(self, **kwargs):
        return execute(self.config, self.experiment, self.root, **kwargs)

    def file_details(self, result):
        filename = result["workspace_changes"]["files_changed_file"]
        self.assertEqual(filename, "files_changed.json")
        return json.loads(Path(result["run_dir"], filename).read_text())

    def assert_summary(self, summary, *, created, modified, deleted, added, removed):
        self.assertEqual({key: summary[key] for key in (
            "files_created", "files_modified", "files_deleted", "lines_added", "lines_removed")},
            {"files_created": created, "files_modified": modified, "files_deleted": deleted,
             "lines_added": added, "lines_removed": removed})

    def test_sandbox_and_source_reports_include_each_changed_location(self):
        self.experiment["cwd"] = str(self.sandbox / self.source_relative)
        self.script('''import json
from pathlib import Path
Path('changed.py').write_text('new\\nkeep\\n')
Path('deleted.py').unlink()
Path('created.py').write_text('first\\nsecond\\n')
build = Path('../build-cuda')
build.mkdir()
(build / 'cache.txt').write_text('generated\\nsecond\\nthird\\n')
lookalike = Path('../FastCaloSimAnalyzer-copy')
lookalike.mkdir()
(lookalike / 'ignored.py').write_text('lookalike\\n')
Path('../../extra.txt').write_text('sandbox sibling\\n')
print(json.dumps({'result':'done'}))
''')
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        report = result["workspace_changes"]
        self.assertEqual(report["root"], str(self.sandbox))
        overall = report["overall"]
        scope = report["subdirectories"]["FastCaloSimAnalyzer"]
        self.assert_summary(overall, created=4, modified=1, deleted=1, added=8, removed=2)
        self.assert_summary(scope, created=1, modified=1, deleted=1, added=3, removed=2)
        scope_metrics = result["metrics"]["subdirectories"]["FastCaloSimAnalyzer"]
        self.assert_summary(scope_metrics, created=1, modified=1, deleted=1, added=3, removed=2)
        self.assertEqual(scope_metrics["paths"], [self.source_relative])
        self.assertEqual(scope_metrics["coverage"], scope["coverage"])
        self.assertNotIn("files", scope_metrics)
        self.assertNotIn("directories", scope_metrics)
        self.assertEqual(scope["paths"], [self.source_relative])
        details = self.file_details(result)
        expected = {
            f"{self.source_relative}/changed.py": ("modified", 1, 1),
            f"{self.source_relative}/created.py": ("created", 2, 0),
            f"{self.source_relative}/deleted.py": ("deleted", 0, 1),
            "FCS/build-cuda/cache.txt": ("created", 3, 0),
            "FCS/FastCaloSimAnalyzer-copy/ignored.py": ("created", 1, 0),
            "extra.txt": ("created", 1, 0),
        }
        actual = {entry["path"]: (entry["change"], entry["lines_added"], entry["lines_removed"])
                  for entry in details["overall"]["files"]}
        self.assertEqual(actual, expected)
        self.assertEqual([entry["path"] for entry in details["overall"]["files"]], sorted(expected))
        self.assertEqual({entry["path"] for entry in details["subdirectories"]["FastCaloSimAnalyzer"]["files"]},
                         {name for name in expected if name.startswith(self.source_relative + "/")})
        for summary in (overall, scope):
            self.assertNotIn("files", summary)
        directories = {entry["path"]: entry for entry in overall["directories"]}
        self.assertEqual(list(directories), sorted((".", self.source_relative,
                                                   "FCS/FastCaloSimAnalyzer-copy", "FCS/build-cuda")))
        self.assert_summary(directories["."], created=1, modified=0, deleted=0, added=1, removed=0)
        self.assert_summary(directories[self.source_relative], created=1, modified=1, deleted=1, added=3, removed=2)
        self.assert_summary(directories["FCS/build-cuda"], created=1, modified=0, deleted=0, added=3, removed=0)
        self.assert_summary(directories["FCS/FastCaloSimAnalyzer-copy"], created=1, modified=0,
                            deleted=0, added=1, removed=0)
        self.assertEqual(scope["directories"], [directories[self.source_relative]])
        self.assertEqual(set(overall["coverage"].values()), {"complete"})
        self.assertEqual(set(scope["coverage"].values()), {"complete"})
        for key in ("files_created", "files_modified", "files_deleted", "lines_added", "lines_removed"):
            self.assertEqual(result["metrics"][key], overall[key])
        self.assertNotIn("workspace_changes", result["metrics"])
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["workspace_changes"], report)
        self.assertEqual(saved["metrics"]["subdirectories"]["FastCaloSimAnalyzer"], scope_metrics)
        self.assertNotIn("created.py", json.dumps(saved["workspace_changes"]))

    def test_binary_artifacts_are_reported_separately_with_complete_text_loc(self):
        self.script('''import json
from pathlib import Path
Path('FCS/FastCaloSimAnalyzer/changed.py').write_text('new\\nkeep\\n')
Path('FCS/output.bin').write_bytes(b'\\0binary output')
print(json.dumps({'result':'done'}))
''')
        result = self.run_task()
        overall = result["workspace_changes"]["overall"]
        scope = result["workspace_changes"]["subdirectories"]["FastCaloSimAnalyzer"]
        self.assertEqual(overall["loc_scope"], "utf8_text_only")
        self.assertEqual(overall["coverage"]["lines_added"], "complete")
        self.assertEqual(overall["coverage"]["lines_removed"], "complete")
        self.assertEqual(overall["loc_excluded_files"], 1)
        self.assertEqual(overall["loc_excluded_by_reason"], {"binary": 1})
        self.assertEqual(overall["loc_unmeasured_files"], 0)
        self.assertEqual(overall["coverage"]["files_created"], "complete")
        self.assertEqual(scope["coverage"]["lines_added"], "complete")
        self.assertEqual(scope["coverage"]["lines_removed"], "complete")
        self.assertEqual(result["metrics"]["subdirectories"]["FastCaloSimAnalyzer"]["coverage"]["lines_added"],
                         "complete")
        binary = next(entry for entry in self.file_details(result)["overall"]["files"]
                      if entry["path"] == "FCS/output.bin")
        self.assertEqual(binary["change"], "created")
        self.assertIsNone(binary["lines_added"])
        self.assertEqual(binary["line_coverage"], "excluded")
        self.assertEqual(binary["loc_exclusion_reason"], "binary")
        self.assert_summary(scope, created=0, modified=1, deleted=0, added=1, removed=1)
        self.assertEqual(scope["loc_excluded_files"], 0)
        self.assertEqual(scope["loc_excluded_by_reason"], {})
        self.assertEqual(result["metrics"]["loc_excluded_files"], 1)
        self.assertEqual(result["metrics"]["subdirectories"]["FastCaloSimAnalyzer"]["loc_excluded_files"], 0)
        directory = next(entry for entry in overall["directories"] if entry["path"] == "FCS")
        self.assertEqual(directory["files_created"], 1)
        self.assertEqual(directory["loc_excluded_files"], 1)
        self.assertEqual(directory["loc_excluded_by_reason"], {"binary": 1})
        self.assertEqual(directory["coverage"]["lines_added"], "complete")
        self.assertEqual(scope["directories"][0]["coverage"]["lines_added"], "complete")

    def test_loc_patterns_exclude_lines_while_preserving_file_changes_and_audit_records(self):
        patterns = [".work/**", "**/build*/**", "**/*.log"]
        self.experiment["metrics_loc_exclude"] = patterns
        self.script('''import json
from pathlib import Path
source = Path('FCS/FastCaloSimAnalyzer')
(source / 'changed.py').write_text('new\\nkeep\\nextra\\n')
(source / 'generated.py').write_text('actual source\\nsecond\\n')
for name in ('.work/probe.c', 'FCS/build-omp/generated.py', str(source / 'build.log')):
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('generated\\n' * 50)
print(json.dumps({'result':'done'}))
''')
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["metrics_loc_exclude"], patterns)
        report = result["workspace_changes"]
        self.assertEqual(report["loc_exclude_patterns"], patterns)
        overall = report["overall"]
        self.assert_summary(overall, created=4, modified=1, deleted=0, added=4, removed=1)
        self.assertEqual(overall["loc_excluded_files"], 3)
        self.assertEqual(overall["loc_excluded_by_reason"], {"pattern": 3})
        self.assertEqual(overall["loc_unmeasured_files"], 0)
        self.assertEqual(set(overall["coverage"].values()), {"complete"})
        scope = report["subdirectories"]["FastCaloSimAnalyzer"]
        self.assert_summary(scope, created=2, modified=1, deleted=0, added=4, removed=1)
        self.assertEqual(scope["loc_excluded_files"], 1)
        self.assertEqual(scope["loc_excluded_by_reason"], {"pattern": 1})
        self.assertEqual(result["metrics"]["loc_excluded_files"], 3)
        self.assertEqual(result["metrics"]["subdirectories"]["FastCaloSimAnalyzer"]["loc_excluded_files"], 1)
        details = self.file_details(result)
        self.assertEqual(details["loc_exclude_patterns"], patterns)
        records = {row["path"]: row for row in details["overall"]["files"]}
        self.assertEqual(len(records), 5)
        for name in (".work/probe.c", "FCS/build-omp/generated.py", self.source_relative + "/build.log"):
            self.assertEqual(records[name]["change"], "created")
            self.assertEqual(records[name]["line_coverage"], "excluded")
            self.assertEqual(records[name]["loc_exclusion_reason"], "pattern")
        self.assertEqual(records[self.source_relative + "/generated.py"]["line_coverage"], "complete")
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["metrics_loc_exclude"], patterns)
        self.assertEqual(saved["metrics"]["loc_excluded_by_reason"], {"pattern": 3})

    def test_invalid_loc_exclusion_is_rejected_before_existing_project_is_reset(self):
        existing = self.sandbox / self.source_relative
        existing.mkdir(parents=True)
        marker = existing / "preserve.py"
        marker.write_text("previous conversion\n", encoding="utf-8")
        self.script("raise AssertionError('invalid exclusion launched agent')")
        for patterns in ("*.log", {"build/**": True}, ["../outside/**"], ["/outside/**"], [""], [None]):
            with self.subTest(patterns=patterns):
                self.experiment["metrics_loc_exclude"] = patterns
                result = self.run_task()
                self.assertEqual(result["status"], "launch_error")
                self.assertEqual(marker.read_text(), "previous conversion\n")
                self.assertFalse((self.sandbox / self.archive.name).exists())

    def test_oversized_text_still_has_partial_loc_coverage(self):
        self.script("import json\nfrom pathlib import Path\n"
                    "Path('FCS/FastCaloSimAnalyzer/large.py').write_text('large text\\n' * 20)\n"
                    "print(json.dumps({'result':'done'}))\n")
        with patch("agent_harness.workspace_metrics.TEXT_LIMIT_BYTES", 20):
            result = self.run_task()
        self.assertEqual(result["status"], "completed")
        overall = result["workspace_changes"]["overall"]
        self.assertEqual(overall["files_created"], 1)
        self.assertEqual(overall["coverage"]["files_created"], "complete")
        self.assertEqual(overall["coverage"]["lines_added"], "partial")
        self.assertEqual(overall["loc_unmeasured_files"], 1)
        self.assertEqual(overall["loc_excluded_files"], 0)
        scope = result["metrics"]["subdirectories"]["FastCaloSimAnalyzer"]
        self.assertEqual(scope["coverage"]["lines_added"], "partial")
        self.assertEqual(scope["loc_unmeasured_files"], 1)
        row = self.file_details(result)["overall"]["files"][0]
        self.assertEqual(row["kind"], "oversized")
        self.assertEqual(row["line_coverage"], "unavailable")

    def test_timeout_telemetry_remains_partial_when_text_loc_is_complete(self):
        self.config["defaults"]["timeout_seconds"] = 1
        self.config["agents"]["test"]["kind"] = "claude"
        self.script('''import json, time
from pathlib import Path
Path('FCS/output.bin').write_bytes(b'\\0binary output')
print(json.dumps({'type':'assistant','message':{'id':'response','content':[],
 'usage':{'input_tokens':7,'output_tokens':2}}}), flush=True)
time.sleep(30)
''')
        result = self.run_task()
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "partial")
        self.assertEqual(result["metrics"]["coverage"]["llm_calls"], "partial")
        self.assertEqual(result["metrics"]["coverage"]["lines_added"], "complete")
        self.assertEqual(result["metrics"]["loc_excluded_files"], 1)
        self.assertEqual(result["metrics"]["loc_excluded_by_reason"], {"binary": 1})
        self.assertEqual(result["metrics"]["loc_unmeasured_files"], 0)

    def test_continuations_report_only_final_net_file_changes(self):
        continuation = self.root / "continue.txt"
        continuation.write_text("continue", encoding="utf-8")
        self.experiment.update(continue_prompt_file=str(continuation), successful_marker="DONE",
                               max_continue_loops=1)
        self.script('''import json, sys
from pathlib import Path
source = Path('FCS/FastCaloSimAnalyzer')
if sys.stdin.read() == 'initial':
    (source / 'changed.py').write_text('temporary\\n')
    (source / 'transient.py').write_text('temporary\\n')
    result = 'unfinished'
else:
    (source / 'changed.py').write_text('old\\nkeep\\n')
    (source / 'transient.py').unlink()
    (source / 'final.py').write_text('final\\n')
    result = 'DONE'
print(json.dumps({'result':result}))
''')
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["attempts"]), 2)
        overall = result["workspace_changes"]["overall"]
        scope = result["workspace_changes"]["subdirectories"]["FastCaloSimAnalyzer"]
        for summary in (overall, scope):
            self.assert_summary(summary, created=1, modified=0, deleted=0, added=1, removed=0)
            self.assertEqual([entry["path"] for entry in summary["directories"]], [self.source_relative])
            self.assertNotIn("files", summary)
        details = self.file_details(result)
        for summary in (details["overall"], details["subdirectories"]["FastCaloSimAnalyzer"]):
            self.assertEqual([entry["path"] for entry in summary["files"]],
                             [f"{self.source_relative}/final.py"])
        self.assertEqual(len(list(Path(result["run_dir"]).rglob("files_changed.json"))), 1)

    def test_invalid_scope_is_rejected_before_existing_project_is_reset(self):
        existing = self.sandbox / self.source_relative
        existing.mkdir(parents=True)
        marker = existing / "preserve.py"
        marker.write_text("previous conversion\n", encoding="utf-8")
        self.experiment["metrics_subdirectories"] = {"outside": "../outside"}
        self.script("raise AssertionError('invalid scope launched agent')")
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(marker.read_text(), "previous conversion\n")
        self.assertFalse((self.sandbox / self.archive.name).exists())

    def test_unavailable_snapshot_has_unknown_totals_and_file_lists(self):
        self.script("import json; print(json.dumps({'result':'done'}))")
        with patch("agent_harness.runner.WorkspaceSnapshot", side_effect=OSError("snapshot unavailable")):
            result = self.run_task()
        self.assertEqual(result["status"], "completed")
        report = result["workspace_changes"]
        self.assertEqual(report["root"], str(self.sandbox))
        scope_metrics = result["metrics"]["subdirectories"]["FastCaloSimAnalyzer"]
        self.assertIsNone(scope_metrics["files_created"])
        self.assertIsNone(scope_metrics["lines_added"])
        self.assertEqual(set(scope_metrics["coverage"].values()), {"unavailable"})
        for summary in (report["overall"], report["subdirectories"]["FastCaloSimAnalyzer"]):
            self.assertIsNone(summary["directories"])
            self.assertNotIn("files", summary)
            self.assertIsNone(summary["files_created"])
            self.assertIsNone(summary["lines_added"])
            self.assertIsNone(summary["loc_excluded_files"])
            self.assertIsNone(summary["loc_excluded_by_reason"])
            self.assertIsNone(summary["loc_unmeasured_files"])
            self.assertEqual(set(summary["coverage"].values()), {"unavailable"})
        details = self.file_details(result)
        self.assertIsNone(details["overall"]["files"])
        self.assertIsNone(details["subdirectories"]["FastCaloSimAnalyzer"]["files"])

    def test_dry_run_exposes_scope_configuration_without_snapshotting(self):
        self.experiment["cwd"] = str(self.sandbox / self.source_relative)
        self.experiment["metrics_loc_exclude"] = [".work/**", "**/build*/**", "**/*.log"]
        self.script("raise AssertionError('dry run launched agent')")
        before = set(self.root.rglob("*"))
        result = self.run_task(dry_run=True)
        self.assertEqual(result["metrics_subdirectories"], {"FastCaloSimAnalyzer": self.source_relative})
        self.assertEqual(result["metrics_loc_exclude"], self.experiment["metrics_loc_exclude"])
        self.assertNotIn("workspace_changes", result)
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_failed_comparison_keeps_report_when_scope_became_external_symlink(self):
        outside = self.root / "outside"
        outside.mkdir()
        self.script("import json, shutil\nfrom pathlib import Path\n"
                    "source = Path('FCS/FastCaloSimAnalyzer')\n"
                    "shutil.rmtree(source)\n"
                    f"source.symlink_to({str(outside)!r}, target_is_directory=True)\n"
                    "print(json.dumps({'result':'done'}))\n")
        with patch("agent_harness.runner.WorkspaceSnapshot.finish", side_effect=OSError("read failure")):
            result = self.run_task()
        self.assertEqual(result["status"], "completed")
        report = result["workspace_changes"]
        self.assertEqual(report["root"], str(self.sandbox))
        self.assertIsNone(report["overall"]["directories"])
        scope = report["subdirectories"]["FastCaloSimAnalyzer"]
        self.assertEqual(scope["paths"], [self.source_relative])
        self.assertIsNone(scope["directories"])
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["workspace_changes"], report)
        self.assertIsNone(self.file_details(result)["overall"]["files"])

    def test_empty_change_lists_remain_measured_empty_directories_and_files(self):
        self.script("import json; print(json.dumps({'result':'done'}))")
        result = self.run_task()
        report = result["workspace_changes"]
        for summary in (report["overall"], report["subdirectories"]["FastCaloSimAnalyzer"]):
            self.assert_summary(summary, created=0, modified=0, deleted=0, added=0, removed=0)
            self.assertEqual(summary["directories"], [])
            self.assertNotIn("files", summary)
        details = self.file_details(result)
        self.assertEqual(details["overall"]["files"], [])
        self.assertEqual(details["subdirectories"]["FastCaloSimAnalyzer"]["files"], [])

    def test_detail_write_failure_preserves_original_task_failure_and_directory_totals(self):
        self.script("from pathlib import Path\nimport sys\n"
                    "Path('FCS/FastCaloSimAnalyzer/new.py').write_text('new\\n')\n"
                    "sys.exit(7)\n")
        with patch("agent_harness.runner.write_workspace_changes", side_effect=OSError("artifact write failure")):
            result = self.run_task()
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["exit_code"], 7)
        report = result["workspace_changes"]
        self.assertIsNone(report["files_changed_file"])
        self.assert_summary(report["overall"], created=1, modified=0, deleted=0, added=1, removed=0)
        self.assertEqual([entry["path"] for entry in report["overall"]["directories"]], [self.source_relative])
        self.assertNotIn("files", report["overall"])
        self.assertTrue(any("artifact write failure" in note for note in report.get("notes", [])))
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "nonzero_exit")
        self.assertEqual(saved["workspace_changes"], report)

    def test_failed_task_still_saves_individual_file_details_separately(self):
        self.script("from pathlib import Path\nimport sys\n"
                    "Path('FCS/FastCaloSimAnalyzer/new.py').write_text('new\\n')\n"
                    "sys.exit(7)\n")
        result = self.run_task()
        self.assertEqual(result["status"], "nonzero_exit")
        details = self.file_details(result)
        self.assertEqual([(entry["path"], entry["change"]) for entry in details["overall"]["files"]],
                         [(f"{self.source_relative}/new.py", "created")])
        self.assertEqual(result["workspace_changes"]["overall"]["directories"][0]["path"], self.source_relative)
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertNotIn("files", saved["workspace_changes"]["overall"])

    def test_interrupted_detail_write_retains_directory_report_and_final_metadata(self):
        self.script("from pathlib import Path\n"
                    "Path('FCS/FastCaloSimAnalyzer/new.py').write_text('new\\n')\n")
        with patch("agent_harness.runner.write_workspace_changes", side_effect=KeyboardInterrupt()):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], 0)
        report = result["workspace_changes"]
        self.assertIsNone(report["files_changed_file"])
        self.assert_summary(report["overall"], created=1, modified=0, deleted=0, added=1, removed=0)
        self.assertEqual([row["path"] for row in report["overall"]["directories"]], [self.source_relative])
        self.assertFalse(Path(result["run_dir"], "files_changed.json").exists())
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "interrupted")
        self.assertEqual(saved["workspace_changes"], report)

    def test_interrupted_after_detail_install_keeps_reference_to_written_artifact(self):
        self.script("from pathlib import Path\n"
                    "Path('FCS/FastCaloSimAnalyzer/new.py').write_text('new\\n')\n")
        real_replace = change_reports.os.replace
        installed = 0

        def replace_then_interrupt(source, destination):
            nonlocal installed
            real_replace(source, destination)
            if Path(destination).name == "files_changed.json":
                installed += 1
                raise KeyboardInterrupt()

        with patch("agent_harness.change_reports.os.replace", side_effect=replace_then_interrupt):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(installed, 1)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], 0)
        details = self.file_details(result)
        self.assertEqual([(row["path"], row["change"]) for row in details["overall"]["files"]],
                         [(f"{self.source_relative}/new.py", "created")])
        self.assert_summary(result["workspace_changes"]["overall"], created=1, modified=0,
                            deleted=0, added=1, removed=0)
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "interrupted")
        self.assertEqual(saved["workspace_changes"]["files_changed_file"], "files_changed.json")
        self.assertEqual(list(Path(result["run_dir"]).glob(".files-changed-*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
