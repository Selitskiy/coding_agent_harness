import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.workspace_metrics import (
    WorkspaceSnapshot, unavailable_workspace_changes, validate_loc_exclude_patterns,
)


class WorkspaceMetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / "project"
        self.project.mkdir()

    def snapshot(self, **kwargs):
        snapshot = WorkspaceSnapshot(self.project, **kwargs)
        self.addCleanup(snapshot.close)
        return snapshot

    def test_dirty_baseline_created_deleted_and_modified_files(self):
        (self.project / "dirty.py").write_text("original dirty state\nkeep\n")
        (self.project / "deleted.py").write_text("one\ntwo\n")
        snapshot = self.snapshot()
        (self.project / "dirty.py").write_text("new state\nkeep\nextra\n")
        (self.project / "deleted.py").unlink()
        (self.project / "new directory").mkdir()
        (self.project / "new directory" / "new\nfile.py").write_text("new\n")
        metrics = snapshot.finish()
        self.assertEqual({key: metrics[key] for key in (
            "lines_added", "lines_removed", "files_modified", "files_deleted", "files_created")},
            dict(lines_added=3, lines_removed=3, files_modified=1, files_deleted=1, files_created=1))
        for change in ("created", "modified", "deleted"):
            self.assertEqual(metrics["text_files_" + change], 1)
        self.assertEqual(set(metrics["coverage"].values()), {"complete"})
        self.assertEqual(snapshot.finish(), metrics)

    def test_net_changes_ignore_reverted_and_transient_edits(self):
        path = self.project / "source.py"
        path.write_text("baseline\n")
        snapshot = self.snapshot()
        path.write_text("temporary\n")
        transient = self.project / "temp.py"
        transient.write_text("temporary\n")
        transient.unlink()
        path.write_text("baseline\n")
        metrics = snapshot.finish()
        self.assertTrue(all(metrics[key] == 0 for key in metrics["coverage"]))

    def test_excludes_git_and_results_directories(self):
        (self.project / ".git").mkdir()
        (self.project / ".git" / "config").write_text("old\n")
        results = self.project / "results"
        results.mkdir()
        snapshot = self.snapshot(exclude_paths=[results])
        (self.project / ".git" / "config").write_text("new\n")
        (results / "stdout.txt").write_text("new\n")
        (self.project / "source.py").write_text("new\n")
        metrics = snapshot.finish()
        self.assertEqual(metrics["files_created"], 1)
        self.assertEqual(metrics["files_modified"], 0)
        self.assertEqual(metrics["lines_added"], 1)

    def test_binary_and_large_files_keep_file_counts_and_partial_lines(self):
        (self.project / "binary.bin").write_bytes(b"\0old")
        with patch("agent_harness.workspace_metrics.TEXT_LIMIT_BYTES", 10):
            snapshot = self.snapshot()
            (self.project / "binary.bin").write_bytes(b"\0new")
            (self.project / "large.py").write_text("too large for configured bound\n")
            (self.project / "small.py").write_text("small\n")
            metrics = snapshot.finish()
        self.assertEqual(metrics["files_modified"], 1)
        self.assertEqual(metrics["files_created"], 2)
        self.assertEqual(metrics["text_files_created"], 2)
        self.assertEqual(metrics["text_files_modified"], 0)
        self.assertEqual(metrics["coverage"]["text_files_created"], "complete")
        self.assertEqual(metrics["coverage"]["files_created"], "complete")
        self.assertEqual(metrics["coverage"]["lines_added"], "partial")
        self.assertEqual(metrics["lines_added"], 1)
        self.assertEqual(metrics["loc_excluded_files"], 1)
        self.assertEqual(metrics["loc_excluded_by_reason"], {"binary": 1})
        self.assertEqual(metrics["loc_unmeasured_files"], 1)
        files = {row["path"]: row for row in metrics["workspace_changes"]["overall"]["files"]}
        self.assertEqual(files["large.py"]["kind"], "oversized")
        self.assertIsNone(files["large.py"]["lines_added"])

    def test_symlinks_are_compared_without_reading_external_contents(self):
        outside = self.root / "external"
        outside.mkdir()
        (outside / "data").write_text("external\n")
        link = self.project / "link"
        link.symlink_to(outside, target_is_directory=True)
        snapshot = self.snapshot()
        (outside / "data").write_text("external changed\n")
        self.assertEqual(snapshot.finish()["files_modified"], 0)
        snapshot = self.snapshot()
        link.unlink()
        link.symlink_to(self.root / "missing")
        metrics = snapshot.finish()
        self.assertEqual(metrics["files_modified"], 1)
        self.assertEqual(metrics["coverage"]["lines_added"], "complete")
        self.assertEqual(metrics["loc_excluded_files"], 1)
        self.assertEqual(metrics["loc_excluded_by_reason"], {"symlink": 1})

    def test_mode_only_change_does_not_add_lines(self):
        path = self.project / "script.py"
        path.write_text("script\n")
        path.chmod(0o600)
        snapshot = self.snapshot()
        path.chmod(0o700)
        metrics = snapshot.finish()
        self.assertEqual(metrics["files_modified"], 1)
        self.assertEqual(metrics["lines_added"], 0)
        self.assertEqual(metrics["lines_removed"], 0)
        self.assertEqual(metrics["text_files_modified"], 1)

    def test_missing_workspace_and_unreadable_baseline_are_unavailable(self):
        snapshot = WorkspaceSnapshot(self.root / "missing")
        self.assertIsNone(snapshot.finish()["files_created"])
        real_scandir = os.scandir
        def scandir(path):
            if path == self.project:
                raise PermissionError("denied")
            return real_scandir(path)
        with patch("agent_harness.workspace_metrics.os.scandir", side_effect=scandir):
            snapshot = self.snapshot()
        metrics = snapshot.finish()
        self.assertIsNone(metrics["files_modified"])
        self.assertEqual(set(metrics["coverage"].values()), {"unavailable"})

    @unittest.skipUnless(shutil.which("git"), "Git is unavailable")
    def test_git_scope_includes_tracked_ignored_and_untracked_files(self):
        def git(*args):
            subprocess.run(["git", "-C", str(self.project), *args], check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        git("init")
        (self.project / "tracked.tmp").write_text("baseline\n")
        git("add", "tracked.tmp")
        (self.project / ".gitignore").write_text("*.tmp\n")
        (self.project / "ignored.tmp").write_text("ignored baseline\n")
        (self.project / "untracked.py").write_text("dirty baseline\n")
        snapshot = self.snapshot()
        (self.project / "tracked.tmp").write_text("changed\n")
        (self.project / "ignored.tmp").write_text("ignored changed\n")
        (self.project / "new.tmp").write_text("ignored new\n")
        (self.project / "untracked.py").write_text("dirty changed\n")
        metrics = snapshot.finish()
        self.assertEqual(metrics["files_modified"], 2)
        self.assertEqual(metrics["files_created"], 0)
        self.assertEqual(metrics["lines_added"], 2)
        self.assertEqual(metrics["lines_removed"], 2)

    @unittest.skipUnless(shutil.which("git"), "Git is unavailable")
    def test_git_cached_paths_below_replaced_directory_do_not_follow_link(self):
        subprocess.run(["git", "init", str(self.project)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        directory = self.project / "nested"
        directory.mkdir()
        (directory / "source.py").write_text("original\n")
        subprocess.run(["git", "-C", str(self.project), "add", "."], check=True)
        outside = self.root / "external"
        outside.mkdir()
        (outside / "source.py").write_text("external\n")
        snapshot = self.snapshot()
        shutil.rmtree(directory)
        directory.symlink_to(outside, target_is_directory=True)
        metrics = snapshot.finish()
        self.assertEqual(metrics["files_deleted"], 1)
        self.assertEqual(metrics["files_created"], 1)
        self.assertEqual(metrics["files_modified"], 0)
        self.assertEqual(metrics["lines_removed"], 1)

    @unittest.skipUnless(shutil.which("git"), "Git is unavailable")
    def test_git_subdirectory_scope_and_dirty_baseline(self):
        subprocess.run(["git", "init", str(self.project)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        subdirectory = self.project / "src"
        subdirectory.mkdir()
        source = subdirectory / "source.py"
        source.write_text("staged\n")
        (self.project / "outside.py").write_text("outside\n")
        subprocess.run(["git", "-C", str(self.project), "add", "."], check=True)
        source.write_text("dirty baseline\n")
        snapshot = WorkspaceSnapshot(subdirectory)
        self.addCleanup(snapshot.close)
        source.write_text("changed\n")
        (subdirectory / "new.py").write_text("new\n")
        (self.project / "outside.py").write_text("outside changed\n")
        metrics = snapshot.finish()
        self.assertEqual(metrics["files_modified"], 1)
        self.assertEqual(metrics["files_created"], 1)
        self.assertEqual(metrics["lines_added"], 2)
        self.assertEqual(metrics["lines_removed"], 1)
        self.assertEqual(set(metrics["coverage"].values()), {"complete"})

    @unittest.skipUnless(shutil.which("git"), "Git is unavailable")
    def test_changed_ignore_rules_preserve_baseline_scope(self):
        subprocess.run(["git", "init", str(self.project)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        (self.project / ".gitignore").write_text("*.tmp\n")
        (self.project / "included.py").write_text("baseline\n")
        (self.project / "ignored.tmp").write_text("ignored baseline\n")
        snapshot = self.snapshot()
        # Do not report an existing file as created merely because it is newly
        # unignored, or as deleted because it is newly ignored.
        (self.project / ".gitignore").write_text("included.py\n")
        (self.project / "included.py").write_text("changed\n")
        (self.project / "ignored.tmp").write_text("ignored changed\n")
        metrics = snapshot.finish()
        self.assertEqual(metrics["files_modified"], 2)
        self.assertEqual(metrics["files_created"], 0)
        self.assertEqual(metrics["files_deleted"], 0)
        self.assertEqual(metrics["lines_added"], 2)
        self.assertEqual(metrics["lines_removed"], 2)

    def test_per_file_details_and_exact_subdirectory_totals(self):
        source = self.project / "package/FastCaloSimAnalyzer"
        source.mkdir(parents=True)
        (source / "main.py").write_text("old\nstay\n")
        (source / "gone.py").write_text("gone\n")
        snapshot = self.snapshot(subdirectories={"FastCaloSimAnalyzer": "package/FastCaloSimAnalyzer"})
        (source / "main.py").write_text("new\nstay\nextra\n")
        (source / "gone.py").unlink()
        (source / "created.py").write_text("fresh\n")
        lookalike = self.project / "package/FastCaloSimAnalyzer-copy"
        lookalike.mkdir()
        (lookalike / "outside.py").write_text("outside\n")
        result = snapshot.finish()
        report = result["workspace_changes"]
        self.assertEqual(report["root"], str(self.project))
        overall = report["overall"]
        for key in ("files_created", "files_modified", "files_deleted", "text_files_created",
                    "text_files_modified", "text_files_deleted", "lines_added", "lines_removed", "coverage"):
            self.assertEqual(overall[key], result[key], key)
        self.assertEqual(overall["files_created"], 2)
        self.assertEqual(overall["files_modified"], 1)
        self.assertEqual(overall["files_deleted"], 1)
        paths = [change["path"] for change in overall["files"]]
        self.assertEqual(paths, sorted(paths))
        scoped = report["subdirectories"]["FastCaloSimAnalyzer"]
        self.assertEqual(scoped["paths"], ["package/FastCaloSimAnalyzer"])
        self.assertEqual(scoped["files_created"], 1)
        self.assertEqual(scoped["files_modified"], 1)
        self.assertEqual(scoped["files_deleted"], 1)
        for change in ("created", "modified", "deleted"):
            self.assertEqual(scoped["text_files_" + change], 1)
        self.assertEqual(scoped["lines_added"], 3)
        self.assertEqual(scoped["lines_removed"], 2)
        records = {change["change"]: change for change in scoped["files"]}
        self.assertEqual(records["modified"]["path"], "package/FastCaloSimAnalyzer/main.py")
        self.assertEqual(records["modified"]["lines_added"], 2)
        self.assertEqual(records["deleted"]["lines_removed"], 1)
        self.assertTrue(all(row["kind"] == "text" and row["line_coverage"] == "complete"
                            for row in scoped["files"]))

    def test_binary_file_details_do_not_make_unrelated_source_scope_partial(self):
        source = self.project / "src"
        source.mkdir()
        (self.project / "binary.bin").write_bytes(b"\0old")
        (self.project / "mode.bin").write_bytes(b"\0same")
        (self.project / "mode.bin").chmod(0o600)
        snapshot = self.snapshot(subdirectories={"source": "src"})
        (self.project / "binary.bin").write_bytes(b"\0new")
        (self.project / "mode.bin").chmod(0o700)
        (self.project / "invalid.txt").write_bytes(b"\xff\xfe")
        (self.project / "link").symlink_to(self.root / "external")
        (source / "main.py").write_text("source\n")
        result = snapshot.finish()
        details = {row["path"]: row for row in result["workspace_changes"]["overall"]["files"]}
        for path, kind in (("binary.bin", "binary"), ("invalid.txt", "non_utf8"), ("link", "symlink")):
            self.assertEqual(details[path]["kind"], kind)
            self.assertIsNone(details[path]["lines_added"])
            self.assertIsNone(details[path]["lines_removed"])
            self.assertEqual(details[path]["line_coverage"], "excluded")
            self.assertEqual(details[path]["loc_exclusion_reason"], kind)
        self.assertEqual(details["mode.bin"]["kind"], "mode_only")
        self.assertEqual(details["mode.bin"]["lines_added"], 0)
        self.assertEqual(details["mode.bin"]["line_coverage"], "complete")
        self.assertEqual(result["coverage"]["lines_added"], "complete")
        self.assertEqual(result["loc_scope"], "utf8_text_only")
        self.assertEqual(result["loc_excluded_files"], 3)
        self.assertEqual(result["loc_excluded_by_reason"], {"binary": 1, "non_utf8": 1, "symlink": 1})
        self.assertEqual(result["loc_unmeasured_files"], 0)
        self.assertEqual(result["text_files_modified"], 0)
        self.assertEqual(result["text_files_created"], 1)
        scoped = result["workspace_changes"]["subdirectories"]["source"]
        self.assertEqual(set(scoped["coverage"].values()), {"complete"})
        self.assertEqual(scoped["lines_added"], 1)
        self.assertEqual(scoped["text_files_created"], 1)
        self.assertEqual(scoped["text_files_modified"], 0)

    def test_deleted_subdirectory_and_absent_scope_are_reported(self):
        source = self.project / "src"
        source.mkdir()
        (source / "main.py").write_text("one\ntwo\n")
        snapshot = self.snapshot(subdirectories={"source": source, "absent": "absent"})
        shutil.rmtree(source)
        result = snapshot.finish()["workspace_changes"]["subdirectories"]
        self.assertEqual(result["source"]["files_deleted"], 1)
        self.assertEqual(result["source"]["lines_removed"], 2)
        self.assertEqual(result["source"]["files"][0]["path"], "src/main.py")
        self.assertEqual(result["absent"]["files"], [])
        self.assertEqual(result["absent"]["files_created"], 0)
        self.assertEqual(set(result["absent"]["coverage"].values()), {"complete"})

    def test_subdirectories_cannot_escape_workspace_through_paths_or_symlinks(self):
        outside = self.root / "outside"
        outside.mkdir()
        (self.project / "alias").symlink_to(outside, target_is_directory=True)
        for path in ("../outside", outside, "alias", "alias/subdirectory"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "inside"):
                self.snapshot(subdirectories={"bad": path})

    def test_unreadable_directory_is_partial_without_inventing_deletions(self):
        source = self.project / "src"
        build = self.project / "build"
        source.mkdir()
        build.mkdir()
        (build / "existing.txt").write_text("unchanged\n")
        snapshot = self.snapshot(subdirectories={"source": "src", "build": "build"})
        (source / "new.py").write_text("new\n")
        real_scandir = os.scandir

        def scandir(path):
            if path == build:
                raise PermissionError("denied")
            return real_scandir(path)

        with patch("agent_harness.workspace_metrics.os.scandir", side_effect=scandir):
            result = snapshot.finish()
        self.assertEqual(result["files_created"], 1)
        self.assertEqual(result["files_deleted"], 0)
        self.assertEqual(result["coverage"]["files_deleted"], "partial")
        self.assertEqual(result["text_files_created"], 1)
        self.assertEqual(result["coverage"]["text_files_created"], "partial")
        scopes = result["workspace_changes"]["subdirectories"]
        self.assertEqual(set(scopes["source"]["coverage"].values()), {"complete"})
        self.assertEqual(set(scopes["build"]["coverage"].values()), {"partial"})
        self.assertEqual(scopes["build"]["files"], [])

    def test_unavailable_details_distinguish_unknown_files_from_no_changes(self):
        report = unavailable_workspace_changes(None, {"source": "src"})
        self.assertIsNone(report["root"])
        self.assertIsNone(report["overall"]["files"])
        self.assertIsNone(report["overall"]["files_created"])
        self.assertIsNone(report["subdirectories"]["source"]["files"])
        snapshot = WorkspaceSnapshot(self.root / "missing", subdirectories={"source": "src"})
        report = snapshot.finish()["workspace_changes"]
        self.assertEqual(report["root"], str(self.root / "missing"))
        self.assertEqual(report["subdirectories"]["source"]["paths"], ["src"])
        self.assertIsNone(report["subdirectories"]["source"]["lines_added"])

    def test_unavailable_report_does_not_resolve_scope_replaced_by_external_symlink(self):
        source = self.project / "src"
        source.mkdir()
        self.snapshot(subdirectories={"source": "src"})
        outside = self.root / "outside"
        outside.mkdir()
        source.rmdir()
        source.symlink_to(outside, target_is_directory=True)
        report = unavailable_workspace_changes(self.project, {"source": "src"}, note="interrupted")
        self.assertEqual(report["root"], str(self.project))
        self.assertEqual(report["subdirectories"]["source"]["paths"], ["src"])
        self.assertIsNone(report["subdirectories"]["source"]["files"])
        self.assertEqual(report["notes"], ["interrupted"])

    def test_loc_patterns_keep_file_counts_and_separate_scoped_exclusions(self):
        for directory in ("src", "build-cuda", "package/build-omp", ".work"):
            (self.project / directory).mkdir(parents=True)
        (self.project / "src/main.py").write_text("old\n")
        patterns = ["**/build*/**", ".work/**", "*.log"]
        snapshot = self.snapshot(subdirectories={"source": "src", "build": "build-cuda"},
                                 loc_exclude_patterns=patterns)
        (self.project / "src/main.py").write_text("new\nextra\n")
        (self.project / "src/build_helper.py").write_text("keep source\n")
        for path in ("build-cuda/generated.cxx", "package/build-omp/generated.cxx", ".work/probe.c",
                     "src/compiler.log", "root.log"):
            (self.project / path).write_text("excluded\n" * 10)
        result = snapshot.finish()
        self.assertEqual(result["files_created"], 6)
        self.assertEqual(result["files_modified"], 1)
        self.assertEqual(result["lines_added"], 3)
        self.assertEqual(result["lines_removed"], 1)
        self.assertEqual(result["loc_excluded_files"], 5)
        self.assertEqual(result["loc_excluded_by_reason"], {"pattern": 5})
        self.assertEqual(result["coverage"]["lines_added"], "complete")
        self.assertEqual(result["workspace_changes"]["loc_exclude_patterns"], patterns)
        source = result["workspace_changes"]["subdirectories"]["source"]
        self.assertEqual(source["files_created"], 2)
        self.assertEqual(source["lines_added"], 3)
        self.assertEqual(source["loc_excluded_by_reason"], {"pattern": 1})
        build = result["workspace_changes"]["subdirectories"]["build"]
        self.assertEqual(build["files_created"], 1)
        self.assertEqual(build["lines_added"], 0)
        self.assertEqual(build["coverage"]["lines_added"], "complete")

    def test_patterns_override_oversized_text_without_hiding_file_changes(self):
        (self.project / "generated").mkdir()
        with patch("agent_harness.workspace_metrics.TEXT_LIMIT_BYTES", 8):
            snapshot = self.snapshot(loc_exclude_patterns=["generated/**"])
            (self.project / "generated/large.py").write_text("much larger than the text bound\n")
            result = snapshot.finish()
        self.assertEqual(result["files_created"], 1)
        self.assertEqual(result["loc_excluded_files"], 1)
        self.assertEqual(result["loc_unmeasured_files"], 0)
        self.assertEqual(result["coverage"]["lines_added"], "complete")
        record = result["workspace_changes"]["overall"]["files"][0]
        self.assertEqual(record["line_coverage"], "excluded")
        self.assertEqual(record["loc_exclusion_reason"], "pattern")
        self.assertTrue(record["is_text"])
        self.assertEqual(result["text_files_created"], 1)

    def test_large_known_binary_is_excluded_while_large_text_is_unmeasured(self):
        with patch("agent_harness.workspace_metrics.TEXT_LIMIT_BYTES", 8):
            snapshot = self.snapshot()
            (self.project / "large.bin").write_bytes(b"large binary\0" * 10)
            (self.project / "large.py").write_text("large source text\n" * 10)
            result = snapshot.finish()
        self.assertEqual(result["files_created"], 2)
        self.assertEqual(result["loc_excluded_by_reason"], {"binary": 1})
        self.assertEqual(result["loc_unmeasured_files"], 1)
        self.assertEqual(result["coverage"]["lines_added"], "partial")
        records = {row["path"]: row for row in result["workspace_changes"]["overall"]["files"]}
        self.assertEqual(records["large.bin"]["kind"], "binary")
        self.assertEqual(records["large.bin"]["line_coverage"], "excluded")
        self.assertEqual(records["large.py"]["kind"], "oversized")
        self.assertEqual(records["large.py"]["line_coverage"], "unavailable")
        self.assertEqual(result["text_files_created"], 1)
        self.assertEqual(result["coverage"]["text_files_created"], "complete")

    def test_text_binary_transitions_retain_known_text_line_changes(self):
        (self.project / "to_binary").write_text("old\nsource\n")
        (self.project / "to_text").write_bytes(b"\0old")
        snapshot = self.snapshot()
        (self.project / "to_binary").write_bytes(b"\0new")
        (self.project / "to_text").write_text("new\nsource\nextra\n")
        result = snapshot.finish()
        self.assertEqual(result["files_modified"], 2)
        self.assertEqual(result["lines_added"], 3)
        self.assertEqual(result["lines_removed"], 2)
        self.assertEqual(result["loc_excluded_files"], 2)
        self.assertEqual(result["coverage"]["lines_added"], "complete")
        records = {row["path"]: row for row in result["workspace_changes"]["overall"]["files"]}
        self.assertEqual(records["to_binary"]["lines_removed"], 2)
        self.assertIsNone(records["to_binary"]["lines_added"])
        self.assertEqual(records["to_text"]["lines_added"], 3)
        self.assertIsNone(records["to_text"]["lines_removed"])
        self.assertEqual(result["text_files_modified"], 2)
        self.assertTrue(all(row["is_text"] for row in records.values()))

    def test_slash_globs_anchor_at_root_and_double_star_matches_zero_directories(self):
        (self.project / "src/deep").mkdir(parents=True)
        (self.project / "package/src").mkdir(parents=True)
        snapshot = self.snapshot(loc_exclude_patterns=["src/*.py", "**/*.log"])
        for path in ("src/direct.py", "src/deep/nested.py", "package/src/direct.py", "root.log", "src/deep/output.log"):
            (self.project / path).write_text("one\n")
        result = snapshot.finish()
        self.assertEqual(result["files_created"], 5)
        self.assertEqual(result["loc_excluded_files"], 3)
        self.assertEqual(result["lines_added"], 2)
        self.assertEqual(result["coverage"]["lines_added"], "complete")

    def test_loc_pattern_validation_and_unknown_summary(self):
        self.assertEqual(validate_loc_exclude_patterns(["./src/*.log", "src/*.log", "build/"]),
                         ["src/*.log", "build"])
        for invalid in (None, "*.log", {"bad": "*.log"}, [None], [""], ["  "], ["../outside"],
                        ["/absolute"], ["path/../outside"], ["windows\\path"], ["."]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.snapshot(loc_exclude_patterns=invalid)
        report = unavailable_workspace_changes(self.project, {"source": "src"}, loc_exclude_patterns=["*.log"])
        self.assertEqual(report["loc_exclude_patterns"], ["*.log"])
        for summary in (report["overall"], report["subdirectories"]["source"]):
            self.assertEqual(summary["loc_scope"], "utf8_text_only")
            self.assertIsNone(summary["loc_excluded_files"])
            self.assertIsNone(summary["loc_excluded_by_reason"])
            self.assertIsNone(summary["loc_unmeasured_files"])
            self.assertEqual(summary["coverage"]["loc_excluded_files"], "unavailable")
            for key in ("text_files_created", "text_files_modified", "text_files_deleted"):
                self.assertIsNone(summary[key])
                self.assertEqual(summary["coverage"][key], "unavailable")


if __name__ == "__main__":
    unittest.main()
