import contextlib
import io
import unittest

from agent_harness.cli import _print_result


class CliToolCallsTests(unittest.TestCase):
    @staticmethod
    def output(metrics):
        result = {"status": "completed", "exit_code": 0, "duration_seconds": 1.25,
                  "run_dir": "/results/task", "metrics": metrics}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _print_result("task", result)
        return output.getvalue()

    def test_tool_types_show_counts_in_descending_order(self):
        text = self.output({
            "llm_calls": 1187, "tool_calls": 1242, "subagents": 0,
            "tool_calls_by_type": {"SayString": 1, "Write": 47, "Bash": 1082,
                                   "Monitor": 3, "Read": 63, "Edit": 46},
            "coverage": {"tool_calls_by_type": "complete"},
        })
        self.assertIn("  Calls: LLM=1,187, tools=1,242, subagents=0\n"
                      "  Tool calls: 1,242 total; 1,082 Bash, 63 Read, 47 Write, "
                      "46 Edit, 3 Monitor, 1 SayString\n", text)

    def test_equal_counts_sort_alphabetically(self):
        text = self.output({"tool_calls": 6,
                            "tool_calls_by_type": {"Write": 2, "Bash": 2, "Read": 2}})
        self.assertIn("  Tool calls: 6 total; 2 Bash, 2 Read, 2 Write\n", text)

    def test_partial_breakdown_does_not_mark_complete_total_partial(self):
        text = self.output({"tool_calls": 5, "tool_calls_by_type": {"Bash": 3},
                            "coverage": {"tool_calls": "complete", "tool_calls_by_type": "partial"}})
        self.assertIn("  Tool calls: 5 total; types (partial): 3 Bash\n", text)

    def test_partial_total_and_unknown_total_keep_their_coverage(self):
        for total, expected in [(5, "5 (partial)"), (None, "unknown")]:
            with self.subTest(total=total):
                text = self.output({"tool_calls": total, "tool_calls_by_type": {"Read": 2},
                                    "coverage": {"tool_calls": "partial", "tool_calls_by_type": "partial"}})
                self.assertIn(f"  Tool calls: {expected} total; types (partial): 2 Read\n", text)

    def test_missing_historical_breakdown_is_not_fabricated(self):
        for metrics in ({"tool_calls": 5}, {"tool_calls": 5, "tool_calls_by_type": None}):
            with self.subTest(metrics=metrics):
                text = self.output(metrics)
                self.assertNotIn("  Tool calls:", text)
                self.assertIn("tools=5", text)

    def test_known_zero_tool_calls_have_an_empty_breakdown(self):
        text = self.output({"tool_calls": 0, "tool_calls_by_type": {},
                            "coverage": {"tool_calls_by_type": "complete"}})
        self.assertIn("  Tool calls: 0 total\n", text)

    def test_empty_partial_breakdown_explains_no_types_were_recorded(self):
        text = self.output({"tool_calls": 5, "tool_calls_by_type": {},
                            "coverage": {"tool_calls_by_type": "partial"}})
        self.assertIn("  Tool calls: 5 total; types (partial): none recorded\n", text)


if __name__ == "__main__":
    unittest.main()
