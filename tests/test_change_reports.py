import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.change_reports import (
    FILES_CHANGED_FILENAME,
    split_workspace_changes,
    write_workspace_changes,
)


KEYS = ("files_created", "files_modified", "files_deleted", "lines_added", "lines_removed")
TEXT_FILE_KEYS = ("text_files_created", "text_files_modified", "text_files_deleted")


def record(path, change, added, removed, *, coverage="complete", kind="text"):
    return {"path": path, "change": change, "lines_added": added, "lines_removed": removed,
            "line_coverage": coverage, "kind": kind}


def summary(files, *, partial_files=False, **extra):
    values = dict.fromkeys(KEYS, 0)
    for item in files:
        values["files_" + item["change"]] += 1
        for key in ("lines_added", "lines_removed"):
            values[key] += item[key] or 0
    coverage = dict.fromkeys(KEYS, "partial" if partial_files else "complete")
    if any(item["line_coverage"] != "complete" for item in files):
        coverage.update(lines_added="partial", lines_removed="partial")
    return {**values, "coverage": coverage, "files": files, **extra}


def text_summary(files, **extra):
    result = summary(files, **extra)
    reasons = {}
    for item in files:
        if item["line_coverage"] == "excluded":
            reason = item["loc_exclusion_reason"]
            reasons[reason] = reasons.get(reason, 0) + 1
    unmeasured = sum(item["line_coverage"] not in ("complete", "excluded") for item in files)
    result.update(loc_scope="utf8_text_only", loc_excluded_files=sum(reasons.values()),
                  loc_excluded_by_reason=reasons, loc_unmeasured_files=unmeasured)
    result["coverage"].update(lines_added="partial" if unmeasured else "complete",
                              lines_removed="partial" if unmeasured else "complete",
                              loc_excluded_files="complete", loc_unmeasured_files="complete")
    return result


def excluded_record(path, change, reason, added=None, removed=None):
    return {**record(path, change, added, removed, coverage="excluded", kind=reason),
            "loc_exclusion_reason": reason}


class ChangeReportsTests(unittest.TestCase):
    def report(self):
        files = [
            record("src/nested/new.py", "created", 3, 0),
            record("README.md", "modified", 1, 1),
            record("src/main.py", "modified", 2, 1),
            record("src/gone.py", "deleted", 0, 2),
            record("src/new.py", "created", 1, 0),
        ]
        return {"root": "/sandbox", "overall": summary(files), "subdirectories": {
            "source": summary([item for item in files if item["path"].startswith("src/")], paths=["src"]),
            "nested": summary(files[:1], paths=["src/nested"]),
        }}

    def test_split_groups_immediate_directories_and_keeps_details_independent(self):
        original = self.report()
        before = copy.deepcopy(original)
        directory_report, file_report = split_workspace_changes(original)
        self.assertEqual(original, before)
        self.assertEqual(file_report, original)
        self.assertNotIn("files", directory_report["overall"])
        directories = directory_report["overall"]["directories"]
        self.assertEqual([row["path"] for row in directories], [".", "src", "src/nested"])
        expected = {
            ".": (0, 1, 0, 1, 1),
            "src": (1, 1, 1, 3, 3),
            "src/nested": (1, 0, 0, 3, 0),
        }
        for row in directories:
            self.assertEqual(tuple(row[key] for key in KEYS), expected[row["path"]])
            self.assertEqual(set(row["coverage"].values()), {"complete"})
        for scope in (directory_report["overall"], *directory_report["subdirectories"].values()):
            for key in KEYS:
                self.assertEqual(sum(row[key] for row in scope["directories"]), scope[key])
            self.assertNotIn("files", scope)
        # Overlapping scopes do not get added to the overall directory totals.
        self.assertEqual(directory_report["overall"]["files_created"], 2)
        directory_report["overall"]["coverage"]["files_created"] = "partial"
        file_report["overall"]["files"][0]["path"] = "changed"
        self.assertEqual(original, before)
        self.assertEqual(file_report["overall"]["coverage"]["files_created"], "complete")

    def test_unknown_empty_binary_and_mode_only_directories(self):
        files = [record("build/out.bin", "created", None, None, coverage="unavailable", kind="binary"),
                 record("src/main.py", "created", 4, 0),
                 record("modes/script", "modified", 0, 0, kind="mode_only")]
        report = {"root": "/sandbox", "overall": summary(files), "subdirectories": {
            "empty": summary([], paths=["empty"]),
            "unknown": {**dict.fromkeys(KEYS), "coverage": dict.fromkeys(KEYS, "unavailable"),
                        "paths": ["unknown"], "files": None},
        }}
        result, details = split_workspace_changes(report)
        rows = {row["path"]: row for row in result["overall"]["directories"]}
        self.assertEqual(rows["build"]["lines_added"], 0)
        self.assertEqual(rows["build"]["coverage"]["lines_added"], "partial")
        self.assertEqual(rows["build"]["coverage"]["files_created"], "complete")
        self.assertEqual(rows["src"]["coverage"]["lines_added"], "complete")
        self.assertEqual(rows["modes"]["coverage"]["lines_added"], "complete")
        self.assertEqual(result["subdirectories"]["empty"]["directories"], [])
        self.assertIsNone(result["subdirectories"]["unknown"]["directories"])
        self.assertIsNone(details["subdirectories"]["unknown"]["files"])

    def test_incomplete_file_enumeration_keeps_directory_lower_bounds_partial(self):
        report = {"root": "/sandbox", "overall": summary([
            record("src/main.py", "created", 4, 0)], partial_files=True), "subdirectories": {}}
        result, _ = split_workspace_changes(report)
        row = result["overall"]["directories"][0]
        self.assertEqual(row["files_created"], 1)
        self.assertEqual(row["lines_added"], 4)
        self.assertEqual(set(row["coverage"].values()), {"partial"})

    def test_text_only_directories_report_exclusions_without_losing_text_changes(self):
        files = [excluded_record("build/out.bin", "created", "binary"),
                 record("src/main.py", "modified", 3, 1),
                 excluded_record("src/link", "created", "symlink"),
                 excluded_record("src/legacy.txt", "deleted", "non_utf8", added=0),
                 excluded_record("src/run.log", "modified", "pattern"),
                 excluded_record("transitions/to-binary", "modified", "binary", removed=2),
                 excluded_record("transitions/to-text", "modified", "binary", added=5)]
        original = {"root": "/sandbox", "loc_exclude_patterns": ["*.log"],
                    "overall": text_summary(files), "subdirectories": {
                        "source": text_summary(files[1:5], paths=["src"])}}
        before = copy.deepcopy(original)
        result, details = split_workspace_changes(original)
        rows = {row["path"]: row for row in result["overall"]["directories"]}
        self.assertEqual(set(rows), {"build", "src", "transitions"})
        self.assertEqual(rows["build"]["files_created"], 1)
        self.assertEqual(rows["build"]["lines_added"], 0)
        self.assertEqual(rows["build"]["loc_excluded_files"], 1)
        self.assertEqual(rows["build"]["loc_excluded_by_reason"], {"binary": 1})
        self.assertEqual(set(rows["build"]["coverage"].values()), {"complete"})
        self.assertEqual(rows["src"]["lines_added"], 3)
        self.assertEqual(rows["src"]["lines_removed"], 1)
        self.assertEqual(rows["src"]["loc_excluded_files"], 3)
        self.assertEqual(rows["src"]["loc_excluded_by_reason"],
                         {"symlink": 1, "non_utf8": 1, "pattern": 1})
        self.assertEqual(rows["transitions"]["lines_added"], 5)
        self.assertEqual(rows["transitions"]["lines_removed"], 2)
        self.assertEqual(rows["transitions"]["loc_excluded_by_reason"], {"binary": 2})
        for scope in (result["overall"], *result["subdirectories"].values()):
            for key in (*KEYS, "loc_excluded_files", "loc_unmeasured_files"):
                self.assertEqual(sum(row[key] for row in scope["directories"]), scope[key], key)
            reasons = {}
            for row in scope["directories"]:
                self.assertEqual(row["loc_scope"], "utf8_text_only")
                self.assertEqual(row["loc_unmeasured_files"], 0)
                self.assertEqual(set(row["coverage"].values()), {"complete"})
                for reason, count in row["loc_excluded_by_reason"].items():
                    reasons[reason] = reasons.get(reason, 0) + count
            self.assertEqual(reasons, scope["loc_excluded_by_reason"])
        self.assertEqual(details, before)
        self.assertEqual(original, before)

    def test_text_only_genuine_unmeasured_content_stays_partial(self):
        files = [excluded_record("build/out.bin", "created", "binary"),
                 record("large/data.txt", "created", None, None, coverage="unavailable", kind="oversized"),
                 record("errors/code.py", "modified", None, None, coverage="unavailable", kind="unreadable")]
        report = {"root": "/sandbox", "overall": text_summary(files), "subdirectories": {}}
        result, details = split_workspace_changes(report)
        rows = {row["path"]: row for row in result["overall"]["directories"]}
        self.assertEqual(rows["build"]["coverage"]["lines_added"], "complete")
        for name in ("large", "errors"):
            self.assertEqual(rows[name]["loc_excluded_files"], 0)
            self.assertEqual(rows[name]["loc_excluded_by_reason"], {})
            self.assertEqual(rows[name]["loc_unmeasured_files"], 1)
            self.assertEqual(rows[name]["coverage"]["lines_added"], "partial")
            self.assertEqual(rows[name]["coverage"]["lines_removed"], "partial")
            self.assertEqual(rows[name]["coverage"]["files_created"], "complete")
        self.assertEqual(result["overall"]["loc_unmeasured_files"], 2)
        self.assertEqual(details, report)

    def test_text_file_directory_counts_include_excluded_and_unmeasured_text(self):
        files = [record("src/main.py", "modified", 2, 1),
                 record("src/new.py", "created", 3, 0),
                 record("src/gone.py", "deleted", 0, 2),
                 excluded_record("src/blob.bin", "created", "binary"),
                 record("src/nested/large.txt", "created", None, None,
                        coverage="unavailable", kind="oversized"),
                 excluded_record("src/nested/run.log", "created", "pattern"),
                 excluded_record("src/nested/to_binary", "modified", "binary", removed=3),
                 record("modes/tool", "modified", 0, 0, kind="mode_only"),
                 record("modes/binary", "modified", 0, 0, kind="mode_only")]
        for item, is_text in zip(files, (True, True, True, False, True, True, True, True, False)):
            item["is_text"] = is_text
        overall = text_summary(files, text_files_created=3, text_files_modified=3, text_files_deleted=1)
        source = text_summary(files[:7], paths=["src"],
                              text_files_created=3, text_files_modified=2, text_files_deleted=1)
        for scope in (overall, source):
            scope["coverage"].update(dict.fromkeys(TEXT_FILE_KEYS, "complete"))
        original = {"root": "/sandbox", "overall": overall, "subdirectories": {"source": source}}
        before = copy.deepcopy(original)
        result, details = split_workspace_changes(original)
        rows = {row["path"]: row for row in result["overall"]["directories"]}
        self.assertEqual(tuple(rows["src"][key] for key in TEXT_FILE_KEYS), (1, 1, 1))
        self.assertEqual(tuple(rows["src/nested"][key] for key in TEXT_FILE_KEYS), (2, 1, 0))
        self.assertEqual(tuple(rows["modes"][key] for key in TEXT_FILE_KEYS), (0, 1, 0))
        self.assertEqual(rows["src/nested"]["coverage"]["lines_added"], "partial")
        for scope in (result["overall"], result["subdirectories"]["source"]):
            for key in TEXT_FILE_KEYS:
                self.assertEqual(sum(row[key] for row in scope["directories"]), scope[key])
                self.assertTrue(all(row["coverage"][key] == "complete" for row in scope["directories"]))
        self.assertEqual(details, before)
        self.assertEqual(original, before)

    def test_text_file_directory_coverage_tracks_enumeration_and_unknown_classification(self):
        files = [{**record("known/new.py", "created", 1, 0), "is_text": True},
                 record("unknown/item", "modified", 0, 0, kind="mode_only")]
        overall = text_summary(files, text_files_created=1, text_files_modified=0, text_files_deleted=0)
        overall["coverage"].update(text_files_created="complete", text_files_modified="partial",
                                   text_files_deleted="complete")
        report = {"root": "/sandbox", "overall": overall, "subdirectories": {}}
        result, _ = split_workspace_changes(report)
        rows = {row["path"]: row for row in result["overall"]["directories"]}
        self.assertEqual(rows["known"]["text_files_created"], 1)
        self.assertTrue(all(rows["known"]["coverage"][key] == "complete" for key in TEXT_FILE_KEYS))
        self.assertEqual(rows["unknown"]["text_files_modified"], 0)
        self.assertEqual(rows["unknown"]["coverage"]["text_files_modified"], "partial")
        self.assertEqual(rows["unknown"]["coverage"]["text_files_created"], "complete")
        overall["coverage"]["files_created"] = "partial"
        result, _ = split_workspace_changes(report)
        for row in result["overall"]["directories"]:
            self.assertTrue(all(row["coverage"][key] == "partial" for key in TEXT_FILE_KEYS))

    def test_legacy_directory_reports_do_not_fabricate_text_file_counts(self):
        report = {"root": "/sandbox", "overall": text_summary([
            {**record("src/new.py", "created", 1, 0), "is_text": True}]), "subdirectories": {}}
        result, _ = split_workspace_changes(report)
        row = result["overall"]["directories"][0]
        for key in TEXT_FILE_KEYS:
            self.assertNotIn(key, row)
            self.assertNotIn(key, row["coverage"])

    def test_text_only_empty_unknown_and_legacy_reports_keep_distinct_semantics(self):
        empty = text_summary([], paths=["empty"])
        unknown = {**dict.fromkeys(KEYS), "coverage": dict.fromkeys(KEYS, "unavailable"),
                   "paths": ["unknown"], "files": None, "loc_scope": "utf8_text_only",
                   "loc_excluded_files": None, "loc_excluded_by_reason": None,
                   "loc_unmeasured_files": None}
        result, _ = split_workspace_changes({"root": "/sandbox", "overall": text_summary([]),
                                             "subdirectories": {"empty": empty, "unknown": unknown}})
        self.assertEqual(result["overall"]["directories"], [])
        self.assertEqual(result["subdirectories"]["empty"]["loc_excluded_files"], 0)
        self.assertIsNone(result["subdirectories"]["unknown"]["directories"])
        self.assertIsNone(result["subdirectories"]["unknown"]["loc_excluded_files"])
        self.assertIsNone(result["subdirectories"]["unknown"]["loc_unmeasured_files"])
        # An exclusion marker alone must not redefine historical LOC totals.
        legacy = {"root": "/sandbox", "overall": summary([
            excluded_record("build/out.bin", "created", "binary")]), "subdirectories": {}}
        old_result, old_details = split_workspace_changes(legacy)
        row = old_result["overall"]["directories"][0]
        self.assertEqual(row["coverage"]["lines_added"], "partial")
        self.assertNotIn("loc_scope", row)
        self.assertNotIn("loc_excluded_files", row)
        self.assertEqual(old_details, legacy)

    def test_excluded_loc_record_requires_a_reason_before_writing(self):
        item = excluded_record("build/out.bin", "created", "binary")
        report = {"root": "/sandbox", "overall": text_summary([item]), "subdirectories": {}}
        del item["loc_exclusion_reason"]
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            destination = run / FILES_CHANGED_FILENAME
            destination.write_text("previous")
            with self.assertRaisesRegex(ValueError, "requires a reason"):
                write_workspace_changes(report, run)
            self.assertEqual(destination.read_text(), "previous")

    def test_provenance_lists_move_to_details_while_qualifications_remain(self):
        report = self.report()
        report["overall"]["historical_detail_coverage"] = "partial"
        report["provenance"] = {
            "method": "reconstructed", "historical_detail_coverage": "partial",
            "outside_project_files": [{"path": "old.py", "mtime": "old"}],
            "files_with_mtime_after_run_finished": [],
            "original_aggregate_metrics": {"files_created": 2},
            "limitations": ["Original snapshot was not retained"],
        }
        result, details = split_workspace_changes(report)
        self.assertEqual(details["provenance"], report["provenance"])
        self.assertNotIn("outside_project_files", result["provenance"])
        self.assertNotIn("files_with_mtime_after_run_finished", result["provenance"])
        self.assertEqual(result["provenance"]["outside_project_files_count"], 1)
        self.assertEqual(result["provenance"]["files_with_mtime_after_run_finished_count"], 0)
        self.assertEqual(result["provenance"]["method"], "reconstructed")
        self.assertEqual(result["provenance"]["limitations"], report["provenance"]["limitations"])
        self.assertEqual(result["overall"]["historical_detail_coverage"], "partial")

    def test_writer_creates_private_artifact_with_original_details(self):
        report = self.report()
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            result = write_workspace_changes(report, run)
            path = run / FILES_CHANGED_FILENAME
            self.assertEqual(result["files_changed_file"], FILES_CHANGED_FILENAME)
            self.assertEqual(json.loads(path.read_text()), report)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual([p.name for p in run.iterdir()], [FILES_CHANGED_FILENAME])

    def test_failed_atomic_write_keeps_prior_details_and_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            path = run / FILES_CHANGED_FILENAME
            path.write_text("previous")
            with patch("agent_harness.change_reports.os.replace", side_effect=OSError("disk error")):
                with self.assertRaisesRegex(OSError, "disk error"):
                    write_workspace_changes(self.report(), run)
            self.assertEqual(path.read_text(), "previous")
            self.assertEqual([p.name for p in run.iterdir()], [FILES_CHANGED_FILENAME])

    def test_existing_destination_link_does_not_modify_external_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "run"
            run.mkdir()
            external = root / "external"
            external.write_text("keep")
            destination = run / FILES_CHANGED_FILENAME
            destination.symlink_to(external)
            write_workspace_changes(self.report(), run)
            self.assertFalse(destination.is_symlink())
            self.assertEqual(external.read_text(), "keep")

    def test_invalid_or_already_split_reports_do_not_overwrite_artifact(self):
        reports = [self.report() for _ in range(4)]
        del reports[0]["overall"]["files"]
        reports[1]["overall"]["files"][0]["path"] = "../escape"
        reports[2]["overall"]["files"][0]["path"] = "/absolute/file"
        reports[3]["overall"]["files"][0]["change"] = "other"
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            destination = run / FILES_CHANGED_FILENAME
            destination.write_text("keep")
            for report in reports:
                with self.subTest(report=report), self.assertRaises(ValueError):
                    write_workspace_changes(report, run)
            self.assertEqual(destination.read_text(), "keep")
            self.assertEqual(len(list(run.iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
