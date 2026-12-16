from copy import deepcopy
import json
import unittest

from agent_harness.numerical_summary import KEY, attach_result_summaries, final_openmp_summary, openmp_summary


def validation_report(*, matched=46, unexpected=0, error=.00473, status="passed"):
    row = {"schema_version": 1, "kind": "fastcalo_cell_energy", "backend": "omp", "status": status,
           "expected_cells": 46, "matched_cell_ids": matched, "actual_cells": matched + unexpected,
           "missing_cell_ids": list(range(46 - matched)), "unexpected_cell_ids": list(range(100, 100 + unexpected)),
           "absolute_tolerance": .01, "maximum_absolute_error": error}
    return {"status": status, "exit_code": 0 if status == "passed" else 1,
            "numerical_validation": {"schema_version": 1, "kind": "fastcalo_cell_energy", "backends": {"omp": row}}}


class OpenMPSummaryTests(unittest.TestCase):
    def test_complete_measurement_preserves_precision_and_original_report(self):
        report = validation_report(error=.004730000000123)
        before = deepcopy(report)
        summary = openmp_summary(report)
        self.assertEqual(summary["coverage"], "complete")
        self.assertEqual(summary["maximum_absolute_error"], .004730000000123)
        self.assertEqual(summary["missing_cell_count"], 0)
        self.assertEqual(summary["unexpected_cell_count"], 0)
        self.assertEqual(report, before)

    def test_complete_failure_still_has_a_measured_error(self):
        summary = openmp_summary(validation_report(error=4249.51, status="failed"))
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["maximum_absolute_error"], 4249.51)
        self.assertEqual(summary["coverage"], "complete")

    def test_partial_reference_set_is_labeled_partial(self):
        summary = openmp_summary(validation_report(matched=7, error=4249.51, status="failed"))
        self.assertEqual(summary["coverage"], "partial")
        self.assertEqual(summary["matched_cell_ids"], 7)
        self.assertEqual(summary["missing_cell_count"], 39)
        self.assertEqual(summary["maximum_absolute_error"], 4249.51)

    def test_no_common_cells_does_not_report_spurious_zero(self):
        summary = openmp_summary(validation_report(matched=0, error=0, status="failed"))
        self.assertIsNone(summary["maximum_absolute_error"])
        self.assertEqual(summary["coverage"], "unavailable")
        self.assertIn("No matched", summary["reason"])
        self.assertEqual(openmp_summary(validation_report(error=0))["maximum_absolute_error"], 0)

    def test_extra_ids_preserve_full_reference_energy_coverage_and_failed_verdict(self):
        summary = openmp_summary(validation_report(unexpected=1, status="failed"))
        self.assertEqual(summary["coverage"], "complete")
        self.assertEqual(summary["unexpected_cell_count"], 1)
        self.assertEqual(summary["status"], "failed")

    def test_invalid_error_and_counts_never_become_a_zero_measurement(self):
        for value in (None, True, "0.00473", -1, float("nan"), float("inf"), 10 ** 1000):
            with self.subTest(value=str(value)[:30]):
                summary = openmp_summary(validation_report(error=value))
                self.assertEqual(summary["coverage"], "unavailable")
                self.assertIsNone(summary["maximum_absolute_error"])
                json.dumps(summary, allow_nan=False)
        for key, value in (("matched_cell_ids", True), ("actual_cells", 47), ("missing_cell_ids", [0]),
                           ("unexpected_cell_ids", [1, 1]), ("expected_cells", 45)):
            report = validation_report()
            report["numerical_validation"]["backends"]["omp"][key] = value
            with self.subTest(key=key):
                self.assertEqual(openmp_summary(report)["coverage"], "unavailable")

    def test_missing_fastcalo_output_is_unavailable_and_other_validators_are_unchanged(self):
        self.assertIsNone(openmp_summary({"status": "passed"}))
        summary = openmp_summary({"status": "not_run", "argv_redacted": ["bash", "/config/fastcalo.sh"]})
        self.assertEqual(summary["coverage"], "unavailable")
        self.assertIn("not_run", summary["reason"])
        self.assertIsNone(summary["maximum_absolute_error"])
        report = validation_report()
        report["numerical_validation"]["backends"].pop("omp")
        self.assertEqual(openmp_summary(report)["coverage"], "unavailable")

    def test_final_attempt_is_authoritative_and_previous_success_is_not_reused(self):
        first, last = validation_report(), validation_report(error=1., status="failed")
        result = {"validation": first, "attempts": [{"validation": first}, {"validation": last}]}
        self.assertEqual(final_openmp_summary(result)["maximum_absolute_error"], 1.)
        result["attempts"][-1] = {"validation": {"status": "not_run"}}
        self.assertIsNone(final_openmp_summary(result)["maximum_absolute_error"])
        result["attempts"][-1] = {}
        attach_result_summaries(result)
        self.assertIsNone(result["validation"][KEY]["maximum_absolute_error"])
        self.assertEqual(result["attempts"][0]["validation"][KEY]["maximum_absolute_error"], .00473)
        self.assertEqual(result["attempts"][0]["validation"]["numerical_validation"]["backends"]["omp"]["maximum_absolute_error"], .00473)

    def test_absent_root_validation_keeps_final_validation_status_and_details(self):
        last = validation_report()
        result = {"attempts": [{"validation": last}]}
        attach_result_summaries(result)
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["validation"]["numerical_validation"], last["numerical_validation"])
        self.assertEqual(result["validation"][KEY]["maximum_absolute_error"], .00473)

    def test_legacy_compact_fallback_and_malformed_detailed_report(self):
        saved = openmp_summary(validation_report())
        self.assertEqual(openmp_summary({KEY: saved}), saved)
        self.assertIsNone(openmp_summary({KEY: saved, "numerical_validation": {}})["maximum_absolute_error"])
        saved["maximum_absolute_error"] = float("nan")
        self.assertIsNone(openmp_summary({KEY: saved})["maximum_absolute_error"])


class OpenMPSummaryPersistenceTests(unittest.TestCase):
    def test_terminal_file_matches_output_and_root_metadata_preserves_details(self):
        from tests.test_terminal_summary import TerminalSummaryTests
        fixture = TerminalSummaryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        result = fixture.result()
        result.update(validation=validation_report(), task_status="passed")
        fixture.metadata.write_text(json.dumps({**result, "retained_field": "kept"}))
        code, output, errors = fixture.run_result(result)
        self.assertEqual(code, 0)
        self.assertEqual(errors, "")
        saved = (fixture.run / "terminal_summary.txt").read_text()
        self.assertTrue(output.endswith(saved))
        self.assertIn("OpenMP numerical validation: PASSED", saved)
        self.assertIn("OpenMP maximum absolute error: 0.00473 (tolerance: 0.01)", saved)
        self.assertIn("matched=46/46, missing=0, unexpected=0", saved)
        metadata = json.loads(fixture.metadata.read_text())
        self.assertEqual(metadata["validation"][KEY]["maximum_absolute_error"], .00473)
        self.assertEqual(metadata["retained_field"], "kept")
        self.assertEqual(metadata["validation"]["numerical_validation"], result["validation"]["numerical_validation"])

    def test_rendering_partial_and_unavailable_results_does_not_change_task_verdict(self):
        from agent_harness.cli import render_result
        for report, expected in ((validation_report(matched=7, status="failed"), "partial: matched reference cells only"),
                                 (validation_report(matched=0, error=0, status="failed"), "maximum absolute error: unavailable")):
            result = {"status": "validation_failed", "exit_code": 0, "duration_seconds": 1,
                      "run_dir": "/tmp/saved-run", "task_status": "failed", "validation": report}
            text = render_result("test", result)
            self.assertIn(expected, text)
            self.assertIn("Task status: FAILURE", text)

    def test_real_validation_persists_summary_without_cli(self):
        from tests.test_validation import ValidationTests
        from agent_harness.validation import run_validation
        fixture = ValidationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        numerical = validation_report(status="failed")["numerical_validation"]
        code = "import json,os\nfrom pathlib import Path\n" + f"data=json.loads({json.dumps(numerical)!r})\n" + \
               "(Path(os.environ['AGENT_HARNESS_VALIDATION_DIR'])/'fastcalo-result.json').write_text(json.dumps(data))\nraise SystemExit(1)\n"
        result = run_validation(fixture.script(code), fixture.attempt)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result[KEY]["maximum_absolute_error"], .00473)
        self.assertEqual(json.loads((fixture.attempt / "validation/metadata.json").read_text())[KEY], result[KEY])


if __name__ == "__main__":
    unittest.main()
