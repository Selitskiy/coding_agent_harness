import contextlib
import io
import unittest

from agent_harness.cli import _print_result


class CliSubdirectoriesTests(unittest.TestCase):
    @staticmethod
    def result(scopes=None):
        metrics = {
            "files_created": 20,
            "files_modified": 10,
            "files_deleted": 2,
            "lines_added": 2000,
            "lines_removed": 100,
            "coverage": {},
        }
        if scopes is not None:
            metrics["subdirectories"] = scopes
        return {
            "status": "completed", "exit_code": 0, "duration_seconds": 1.25,
            "run_dir": "/results/task", "agent_key": "claude", "adapter_kind": "claude",
            "model": "test-model", "metrics": metrics,
        }

    @staticmethod
    def output(result):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            _print_result("task", result)
        return stream.getvalue()

    def test_all_configured_directory_totals_and_paths_are_printed(self):
        result = self.result({
            "FastCaloSimAnalyzer": {
                "paths": ["FCS-GPU-Cuda/FastCaloSimAnalyzer"],
                "files_created": 8, "files_modified": 8, "files_deleted": 0,
                "lines_added": 1035, "lines_removed": 26, "coverage": {},
            },
            "tests": {
                "paths": ["tests/unit", "tests/integration"],
                "files_created": 2, "files_modified": 1, "files_deleted": 1,
                "lines_added": 15, "lines_removed": 3, "coverage": {},
            },
        })
        text = self.output(result)
        self.assertIn(
            "  Changes: lines added=2,000, removed=100; files modified=10, deleted=2, created=20", text)
        self.assertIn(
            "  Changes [FastCaloSimAnalyzer] (FCS-GPU-Cuda/FastCaloSimAnalyzer):\n"
            "    Lines: added=1,035, removed=26\n"
            "    Files: created=8, modified=8, deleted=0", text)
        self.assertIn(
            "  Changes [tests] (tests/unit, tests/integration):\n"
            "    Lines: added=15, removed=3\n"
            "    Files: created=2, modified=1, deleted=1", text)

    def test_directory_coverage_is_independent_and_missing_counts_are_unknown(self):
        result = self.result({
            "source": {
                "files_created": 1, "files_modified": 0, "files_deleted": 0,
                "lines_added": 4, "lines_removed": 0,
                "coverage": {"lines_added": "complete", "lines_removed": "complete"},
            },
            "incomplete": {
                "paths": ["generated"], "files_created": 3, "files_modified": None,
                "files_deleted": 0, "lines_added": 12, "lines_removed": None,
                "coverage": {"files_created": "partial", "files_modified": "unavailable",
                             "lines_added": "partial", "lines_removed": "unavailable"},
            },
        })
        result["metrics"]["coverage"] = {"lines_added": "partial", "lines_removed": "partial"}
        text = self.output(result)
        self.assertIn("  Changes: lines added=2,000 (partial), removed=100 (partial);", text)
        self.assertIn(
            "  Changes [source]:\n"
            "    Lines: added=4, removed=0\n"
            "    Files: created=1, modified=0, deleted=0", text)
        self.assertIn(
            "  Changes [incomplete] (generated):\n"
            "    Lines: added=12 (partial), removed=unknown\n"
            "    Files: created=3 (partial), modified=unknown, deleted=0", text)

    def test_missing_or_empty_subdirectories_leave_existing_summary_unchanged(self):
        for scopes in (None, {}):
            with self.subTest(scopes=scopes):
                text = self.output(self.result(scopes))
                self.assertIn("  Changes: lines added=2,000, removed=100;", text)
                self.assertNotIn("  Changes [", text)
                self.assertIn("  Elapsed time: 1.250 seconds (00:00:01.250)", text)

    def test_text_loc_exclusions_and_unmeasured_files_are_reported(self):
        result = self.result({"source": {
            "loc_scope": "utf8_text_only", "loc_excluded_files": 0,
            "loc_excluded_by_reason": {}, "loc_unmeasured_files": 1,
            "lines_added": 4, "lines_removed": 0,
            "coverage": {"lines_added": "partial", "lines_removed": "partial"},
        }})
        result["metrics"].update(loc_scope="utf8_text_only", loc_excluded_files=3,
                                 loc_excluded_by_reason={"pattern": 2, "binary": 1}, loc_unmeasured_files=0)
        text = self.output(result)
        self.assertIn("  LOC: UTF-8 text only; excluded files=3 (binary=1, pattern=2); unmeasured files=0", text)
        self.assertIn("    LOC: UTF-8 text only; excluded files=0; unmeasured files=1", text)
        self.assertIn("    Text lines: added=4 (partial), removed=0 (partial)", text)
        self.assertIn("  Text files: created=unknown, modified=unknown, deleted=unknown", text)
        self.assertIn("    Text files: created=unknown, modified=unknown, deleted=unknown", text)

    def test_text_file_counts_and_lines_are_distinct_from_all_files(self):
        result = self.result({"FastCaloSimAnalyzer": {
            "paths": ["FCS-GPU-Cuda/FastCaloSimAnalyzer"],
            "loc_scope": "utf8_text_only", "loc_excluded_files": 4,
            "loc_excluded_by_reason": {"binary": 4}, "loc_unmeasured_files": 0,
            "files_created": 8, "files_modified": 8, "files_deleted": 0,
            "text_files_created": 6, "text_files_modified": 6, "text_files_deleted": 0,
            "lines_added": 1035, "lines_removed": 26, "coverage": {},
        }})
        result["metrics"].update(loc_scope="utf8_text_only", loc_excluded_files=7,
                                 loc_excluded_by_reason={"binary": 7}, loc_unmeasured_files=0,
                                 text_files_created=15, text_files_modified=9, text_files_deleted=1)
        text = self.output(result)
        self.assertIn("  Changes: text lines added=2,000, removed=100; "
                      "all files modified=10, deleted=2, created=20", text)
        self.assertIn("  Text files: created=15, modified=9, deleted=1", text)
        self.assertIn("  Changes [FastCaloSimAnalyzer] (FCS-GPU-Cuda/FastCaloSimAnalyzer):\n"
                      "    Text lines: added=1,035, removed=26\n"
                      "    All files: created=8, modified=8, deleted=0\n"
                      "    Text files: created=6, modified=6, deleted=0", text)

    def test_text_file_coverage_and_unknown_counts_are_independent(self):
        result = self.result({"source": {
            "loc_scope": "utf8_text_only", "text_files_created": 2,
            "text_files_modified": None, "text_files_deleted": 0,
            "coverage": {"text_files_created": "complete", "text_files_modified": "unavailable",
                         "text_files_deleted": "partial"},
        }})
        result["metrics"].update(loc_scope="utf8_text_only", text_files_created=5,
                                 text_files_modified=3)
        result["metrics"]["coverage"] = {"text_files_created": "partial", "text_files_modified": "complete"}
        text = self.output(result)
        self.assertIn("  Text files: created=5 (partial), modified=3, deleted=unknown", text)
        self.assertIn("    Text files: created=2, modified=unknown, deleted=0 (partial)", text)


if __name__ == "__main__":
    unittest.main()
