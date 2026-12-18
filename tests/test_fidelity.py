"""Exercise the four independent FastCalo decisions without a GPU."""
import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from agent_harness.cli import _task_outcome, render_result
from agent_harness.fidelity import attach_fidelity
from agent_harness.holdout import resolve_holdout
from agent_harness.runner import _task_status, execute
from agent_harness.validation import resolve_validation, run_validation


ROOT = Path(__file__).resolve().parents[1]


def measurement(index, count, error=0):
    return dict(call_index=index, status="passed", expected_cells=count, actual_cells=count,
                matched_cells=count, maximum_absolute_error=error, absolute_tolerance=0.01,
                inputs_match=True, target_submits=3)


def result_for(public, private):
    result = dict(status="completed", exit_code=0, task_status="passed", duration_seconds=1, run_dir="unused")
    if public:
        backends = {name: dict(backend=name, status="passed",
                    calls=[measurement(i - 1, (46, 79)[i-1], .001) for i in public])
                    for name in ("omp", "cuda")}
        result["validation"] = dict(status="passed", exit_code=0, numerical_validation=dict(
            schema_version=1, kind="fastcalo_cell_energy", status="passed", backends=backends))
    if private:
        result["holdout_validation"] = dict(status="passed", exit_code=0, suite_id="fixture",
            calls=[measurement(i - 1, (56, 79)[i-1]) for i in private])
    attach_fidelity(result, public, private)
    return result


class FidelityTests(unittest.TestCase):
    def test_all_nonempty_selections_and_failure_of_each_required_slot(self):
        for public, private in itertools.product(([], [1], [2], [1, 2]), repeat=2):
            if not (public or private):
                continue
            with self.subTest(public=public, private=private):
                result = result_for(public, private)
                validator = object() if public else None
                self.assertEqual(_task_status(result, validator), "passed")
                self.assertEqual(_task_outcome(result)[0], "passed")
                self.assertEqual(len(result["fidelity_tests"]), 4)
                for key, test in result["fidelity_tests"].items():
                    if not test["enabled"]:
                        self.assertEqual(test["status"], "disabled")
                        continue
                    for state in ("failed", "not_run", "planned", "disabled", "missing"):
                        changed = copy.deepcopy(result)
                        if state == "missing":
                            del changed["fidelity_tests"][key]
                        else:
                            changed["fidelity_tests"][key]["status"] = state
                        self.assertEqual(_task_status(changed, validator), "failed")
                        self.assertEqual(_task_outcome(changed)[0], "failed")

    def test_public_backends_and_private_calls_report_separately(self):
        both = [1, 2]
        for name in ("omp", "cuda"):
            result = result_for(both, both)
            result["validation"]["numerical_validation"]["backends"][name]["calls"][1]["status"] = "failed"
            result["holdout_validation"]["calls"][0]["inputs_match"] = False
            attach_fidelity(result, both, both)
            text = render_result("fixture", result)
            for line in ("Public call 1: PASSED", "Public call 2: FAILED", "Private call 1: FAILED",
                         "Private call 2: PASSED", "Task status: FAILURE"):
                self.assertIn(line, text)
            self.assertIn("79/79 cells", text)
            self.assertIn("max absolute error=0.001", text)

    def test_saved_rows_cannot_replace_a_missing_or_unsuccessful_stage(self):
        for key in ("validation", "holdout_validation"):
            result = result_for([1, 2], [1, 2])
            result[key]["exit_code"] = 1
            self.assertEqual(_task_outcome(result)[0], "failed")
            del result[key]
            self.assertEqual(_task_outcome(result)[0], "failed")

    def test_invalid_selection_rejected_before_launch(self):
        config = {"agents": {"fixture": {}}}
        for value in ([True], [1, 1], [0], [3], ["2"], "1,2", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    resolve_validation({"validation":{"command":["fastcalo.sh"], "fidelity_calls":value}}, ROOT, ROOT)
                with self.assertRaises(ValueError):
                    resolve_holdout(config, {"agent":"fixture","holdout_validation":{"fidelity_calls":value}})
        config = json.loads((ROOT / "configs/experiments.json").read_text())
        exp = config["experiments"][0]
        exp["validation"]["fidelity_calls"] = []
        exp["holdout_validation"]["fidelity_calls"] = []
        with self.assertRaisesRegex(ValueError, "at least one"):
            execute(config, exp, ROOT / "configs", dry_run=True)

    def test_success_exit_alone_cannot_satisfy_required_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            script = base / "fastcalo.sh"
            script.write_text("exit 0\n")
            spec = resolve_validation({"validation":{"command":["/bin/bash", str(script)],
                                                       "fidelity_calls":[2, 1]}}, base, base)
            self.assertEqual(spec.fidelity_calls, [1, 2])
            report = run_validation(spec, base)
            self.assertEqual(report["exit_code"], 0)
            self.assertEqual(report["status"], "failed")
            self.assertTrue(all(t["status"] == "failed" for t in report["fidelity_tests"].values()))


if __name__ == "__main__":
    unittest.main()
