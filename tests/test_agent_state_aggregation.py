import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agent_state_model.aggregation import aggregate
from agent_state_model.code_changes import aggregation_config
from agent_state_model.data import Event, read_run


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / "run"
        self.run.mkdir()

    def load(self, records, kind="claude", mode="code-change", **kwargs):
        metadata = {"status": "completed", "adapter_kind": kind}
        (self.run / "metadata.json").write_text(json.dumps(metadata))
        user = ({"type": "user", "sessionId": "s", "uuid": "prompt", "message": {"content": "Task"}}
                if kind == "claude" else None)
        if user:
            records = [user, *records]
        else:
            prompt = self.run / "prompt.txt"
            prompt.write_text("Task")
            metadata.update(prompt_file=str(prompt), prompt_sha256=hashlib.sha256(prompt.read_bytes()).hexdigest())
            (self.run / "metadata.json").write_text(json.dumps(metadata))
        (self.run / "stdout.txt").write_text("".join(json.dumps(r) + "\n" for r in records))
        return read_run(self.run, aggregation=mode, **kwargs)[0]

    def message(self, text, identity="a", role="assistant"):
        return {"type": role, "sessionId": "s", "message": {"id": identity, "content": text}}

    def request(self, call="c", tool="Edit", inputs=None):
        return {"type": "assistant", "sessionId": "s", "message": {"id": "msg-" + call, "content": [
            {"type": "tool_use", "id": call, "name": tool,
             "input": inputs if inputs is not None else {"file_path": "src/main.cpp", "old_string": "old", "new_string": "new"}}]}}

    def result(self, call="c", output="Updated file", error=False):
        return {"type": "user", "sessionId": "s", "uuid": "result-" + call, "message": {"content": [
            {"type": "tool_result", "tool_use_id": call, "is_error": error, "content": output}]}}

    def test_none_keeps_records_identity_merges_all_roles_and_code_change_keeps_tail(self):
        records = [self.message("Plan"), self.message("Inspect"),
                   self.message("User part one", "u", "user"), self.message("User part two", "u", "user"),
                   self.request(), self.result(), self.message("Verify", "last")]
        none = self.load(records, mode="none")
        identity = self.load(records, mode="identity")
        change = self.load(records)
        self.assertEqual([len(t.texts) for t in (none, identity, change)], [8, 6, 3])
        self.assertIn("[user]\nUser part one\n[user]\nUser part two", identity.texts[2])
        self.assertEqual(change.provenance[1]["end_reason"], "code_change")
        self.assertEqual(change.provenance[1]["role"], "mixed")
        self.assertEqual(change.provenance[1]["code_changes"][0]["confidence"], "reported")
        self.assertEqual(change.provenance[-1]["end_reason"], "trajectory_end")
        # Aggregation never removes text or role markers from the normalized stream.
        self.assertEqual("\n".join(none.texts), "\n".join(identity.texts))
        self.assertEqual("\n".join(none.texts), "\n".join(change.texts))

    def test_identity_requires_adjacency_role_session_and_nonempty_id(self):
        events = [Event("tool", "one", "id", "s", 1, "a.jsonl"),
                  Event("tool", "two", "id", "s", 2, "a.jsonl"),
                  Event("user", "three", "id", "s", 3, "a.jsonl"),
                  Event("tool", "four", "id", "s", 4, "a.jsonl"),
                  Event("tool", "five", "id", "t", 5, "a.jsonl"),
                  Event("tool", "six", "", "t", 6, "a.jsonl"),
                  Event("tool", "seven", "", "t", 7, "a.jsonl")]
        texts, refs = aggregate(events, aggregation_config())
        self.assertEqual(len(texts), 6)
        self.assertEqual([m["line"] for m in refs[0]["members"]], [1, 2])

    def test_identity_cross_file_provenance_does_not_mislabel_line_numbers(self):
        texts, refs = aggregate([Event("user", "one", "u", "s", 12, "stdout.txt"),
                                 Event("user", "two", "u", "s", 4, "continue-1/stdout.txt")], aggregation_config())
        self.assertEqual(len(texts), 1)
        self.assertNotIn("additional_lines", refs[0])
        self.assertEqual(refs[0]["members"][1]["source"], "continue-1/stdout.txt")

    def test_failed_edits_and_noops_stay_in_fragment_until_reported_edit(self):
        row = self.load([self.request("bad"), self.result("bad", "No match", True),
                         self.request("noop"), self.result("noop", "No changes were made"),
                         self.request("good"), self.result("good"), self.message("Test", "tail")])
        self.assertEqual(len(row.texts), 3)
        change, = row.provenance[1]["code_changes"]
        self.assertEqual(change["call_id"], "good")
        self.assertIn("No match", row.texts[1])
        self.assertEqual(change["request"]["line"], 6)
        self.assertEqual(change["result"]["line"], 7)

    def test_no_edit_and_unmatched_edit_are_retained_without_invented_boundary(self):
        for records in ([self.message("Discuss source edits"), self.message("No edit", "b")],
                        [self.message("Plan"), self.request()]):
            with self.subTest(records=records):
                row = self.load(records)
                self.assertEqual(len(row.texts), 2)
                self.assertEqual(row.provenance[1]["end_reason"], "trajectory_end")
                self.assertNotIn("code_changes", row.provenance[1])
        self.assertEqual(row.provenance[1]["unresolved_edit_calls"], 1)

    def test_parallel_edits_end_after_all_known_edit_results(self):
        row = self.load([self.message("Plan"), self.request("first"), self.request("second"),
                         self.result("second"), self.message("Waiting", "wait"), self.result("first"),
                         self.message("Test", "tail")])
        self.assertEqual(len(row.texts), 3)
        self.assertEqual([c["call_id"] for c in row.provenance[1]["code_changes"]], ["second", "first"])
        self.assertEqual(row.provenance[1]["members"][-1]["line"], 7)

    def test_completed_edit_waiting_for_missing_parallel_result_stays_ambiguous(self):
        row = self.load([self.request("first"), self.request("missing"), self.result("first")])
        self.assertEqual(row.provenance[1]["end_reason"], "trajectory_end")
        self.assertEqual(row.provenance[1]["unresolved_edit_calls"], 1)
        self.assertEqual(len(row.provenance[1]["code_changes"]), 1)

    def test_shell_python_heredoc_infers_target_and_pairs_result(self):
        command = '''cat > /tmp/edit.py << 'PYEOF'
import pathlib
p = pathlib.Path("../FastCaloSimAnalyzer/CMakeLists.txt")
t = p.read_text()
p.write_text(t + "\\n# update")
PYEOF
python3 /tmp/edit.py'''
        row = self.load([self.message("Inspect"), self.request(tool="Bash", inputs={"command": command}),
                         self.result(output="Updated main CMakeLists.txt"), self.message("Build", "tail")])
        change, = row.provenance[1]["code_changes"]
        self.assertEqual(change["confidence"], "heuristic")
        self.assertEqual(change["paths"], ["../FastCaloSimAnalyzer/CMakeLists.txt"])
        self.assertEqual(len(row.texts), 3)

    def test_shell_read_build_and_printed_write_are_not_boundaries(self):
        records = []
        for i, command in enumerate(["cat src/main.cpp", "cmake --build build", 'echo "cat > src/main.cpp"',
                                      "cat > /tmp/probe.cpp <<'EOF'\nint x;\nEOF", "echo x > build/generated.cpp"]):
            records += [self.request(str(i), "Bash", {"command": command}), self.result(str(i), "ok")]
        row = self.load(records)
        self.assertEqual(len(row.texts), 2)
        self.assertNotIn("code_changes", row.provenance[1])

    def test_shell_redirection_sed_and_python_c_and_failed_command(self):
        commands = ["echo 'new' > src/main.cpp", "sed -i 's/old/new/' src/main.cpp",
                    '''python3 -c 'from pathlib import Path; p=Path("src/a.py"); p.write_text("x"); p=Path("src/b.py"); p.write_text("y")' ''']
        for command in commands:
            with self.subTest(command=command):
                row = self.load([self.request(tool="Bash", inputs={"command": command}), self.result()])
                self.assertEqual(row.provenance[1]["end_reason"], "code_change")
        self.assertEqual(row.provenance[1]["code_changes"][0]["paths"], ["src/a.py", "src/b.py"])
        row = self.load([self.request(tool="Bash", inputs={"command": commands[0]}),
                         self.result(output="Process exited with code 1")])
        self.assertEqual(row.provenance[1]["end_reason"], "trajectory_end")

    def test_custom_path_filters_and_known_workspace_scope(self):
        row = self.load([self.request(inputs={"file_path": "src/kernel.custom"}), self.result()],
                        code_change_include=["*.custom"], code_change_exclude=[""])
        self.assertEqual(row.provenance[1]["end_reason"], "code_change")
        config = aggregation_config("code-change")
        from agent_state_model.code_changes import ChangeDetector
        detector = ChangeDetector(config, "/project")
        self.assertEqual(detector._paths(["/elsewhere/main.cpp", "/project/../elsewhere/main.cpp",
                                          "/project/src/main.cpp", "/project/build/generated.cpp"]), ["/project/src/main.cpp"])

    def test_codex_apply_patch_waits_for_matching_successful_result(self):
        records = [
            {"type": "response_item", "payload": {"type": "custom_tool_call", "call_id": "c", "name": "apply_patch",
                "input": "*** Begin Patch\n*** Update File: src/main.py\n@@\n-old\n+new\n*** End Patch"}},
            {"type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "c",
                "output": '{"output":"Success. Updated the following files:\\nM src/main.py","metadata":{"exit_code":0}}'}},
            {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": "Done"}}]
        row = self.load(records, "codex")
        self.assertEqual(len(row.texts), 3)
        self.assertEqual(row.provenance[1]["code_changes"][0]["paths"], ["src/main.py"])
        self.assertEqual(len(row.provenance[1]["members"]), 2)

    def test_codex_cli_file_change_and_failed_change(self):
        records = [{"type": "item.completed", "item": {"id": "edit", "type": "file_change", "status": "completed",
                    "changes": [{"path": "src/main.cpp", "kind": "update"}]}}]
        row = self.load(records, "codex")
        self.assertEqual(row.provenance[1]["end_reason"], "code_change")
        records[0]["item"]["status"] = "failed"
        row = self.load(records, "codex")
        self.assertEqual(row.provenance[1]["end_reason"], "trajectory_end")

    def test_codex_async_shell_closes_on_poll_completion(self):
        def response(typ, call_id, **values):
            return {"type": "response_item", "payload": {"type": typ, "call_id": call_id, **values}}
        row = self.load([
            response("function_call", "c", name="exec_command", arguments=json.dumps({"cmd": "echo x > src/main.py"})),
            response("function_call_output", "c", output="Process running with session ID 123"),
            response("function_call", "poll", name="write_stdin", arguments=json.dumps({"session_id": 123})),
            response("function_call_output", "poll", output="Process exited with code 0"),
            {"type": "item.completed", "item": {"id": "tail", "type": "agent_message", "text": "Test"}}
        ], "codex")
        self.assertEqual(len(row.texts), 3)
        self.assertEqual(row.provenance[1]["members"][-1]["line"], 4)
        self.assertEqual(row.provenance[1]["code_changes"][0]["call_id"], "c")

    def test_opencode_completed_write_ends_fragment_even_with_same_step_identity(self):
        records = [{"type": "step_start", "sessionID": "s", "part": {"id": "step"}},
                   {"type": "text", "sessionID": "s", "part": {"text": "Plan"}},
                   {"type": "tool_use", "sessionID": "s", "part": {"id": "c", "tool": "write", "state": {
                       "status": "completed", "input": {"path": "src/main.py", "content": "x"}, "output": "Created file successfully"}}},
                   {"type": "text", "sessionID": "s", "part": {"text": "Test"}}]
        row = self.load(records, "opencode")
        self.assertEqual(len(row.texts), 3)
        self.assertEqual(row.provenance[1]["code_changes"][0]["confidence"], "reported")
        self.assertEqual(len(self.load(records, "opencode", "identity").texts), 2)

    def test_missing_ids_do_not_pair_unrelated_tool_results(self):
        request = self.request()
        del request["message"]["content"][0]["id"]
        row = self.load([request, self.result("other")])
        self.assertNotIn("code_changes", row.provenance[1])

    def test_code_change_filters_cannot_silently_apply_to_other_modes(self):
        with self.assertRaisesRegex(ValueError, "require --aggregation"):
            aggregation_config("identity", include=["*.py"])


if __name__ == "__main__":
    unittest.main()
