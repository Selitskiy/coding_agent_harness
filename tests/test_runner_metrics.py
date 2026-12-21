import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.runner import TaskInterrupted, execute


class RunnerMetricsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("initial")
        self.config = {
            "defaults": {"results_dir": str(self.root / "results"), "timeout_seconds": 5},
            "agents": {"test": {"kind": "claude", "env": {"HOME": str(self.root)}}},
            "experiments": [{"name": "metrics", "agent": "test", "cwd": str(self.project),
                             "prompt_file": str(self.prompt)}],
        }

    def script(self, source):
        path = self.root / "agent.py"
        path.write_text(source)
        self.config["agents"]["test"]["command"] = [sys.executable, str(path)]

    def run_task(self):
        return execute(self.config, self.config["experiments"][0], self.root)

    def test_completed_and_nonzero_stream_metrics_and_workspace(self):
        self.script('''import json, sys
from pathlib import Path
sid = sys.argv[sys.argv.index('--session-id') + 1]
def emit(value): print(json.dumps(value), flush=True)
emit({'type':'system','subtype':'init','session_id':sid})
usage = {'input_tokens':10,'cache_read_input_tokens':20,'cache_creation_input_tokens':3,'output_tokens':4}
emit({'type':'assistant','message':{'id':'response','usage':usage,'content':[{'type':'text','text':'working'}]}})
emit({'type':'assistant','message':{'id':'response','usage':usage,'content':[{'type':'tool_use','id':'tool-1','name':'Bash'}]}})
Path('old.py').write_text('after\\n')
Path('gone.py').unlink()
Path('new.py').write_text('new\\n')
emit({'type':'result','session_id':sid,'result':'done','usage':usage,'num_turns':200})
sys.exit(0 if sys.stdin.read() == 'initial' else 7)
''')
        for failure in (False, True):
            with self.subTest(failure=failure):
                (self.project / "old.py").write_text("dirty baseline\n")
                (self.project / "gone.py").write_text("deleted\n")
                (self.project / "new.py").unlink(missing_ok=True)
                self.prompt.write_text("fail" if failure else "initial")
                result = self.run_task()
                self.assertEqual(result["status"], "nonzero_exit" if failure else "completed")
                metrics = result["metrics"]
                self.assertEqual(metrics["duration_seconds"], result["duration_seconds"])
                self.assertGreaterEqual(metrics["duration_seconds"], 0)
                self.assertEqual(metrics["coverage"]["duration_seconds"], "complete")
                self.assertEqual(metrics["llm_calls"], 1)
                self.assertEqual(metrics["tool_calls"], 1)
                self.assertEqual(metrics["input_tokens"], 33)
                self.assertEqual(metrics["output_tokens"], 4)
                self.assertEqual(metrics["lines_added"], 2)
                self.assertEqual(metrics["lines_removed"], 2)
                self.assertEqual(metrics["files_modified"], 1)
                self.assertEqual(metrics["files_deleted"], 1)
                self.assertEqual(metrics["files_created"], 1)
                saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
                self.assertEqual(saved["metrics"], metrics)
                self.assertEqual(result["parsed_output"]["result"], "done")

    def test_timeout_recovers_transcript_without_stdout(self):
        self.config["defaults"]["timeout_seconds"] = 1
        self.script('''import json, os, sys, time
from pathlib import Path
sid = sys.argv[sys.argv.index('--session-id') + 1]
path = Path(os.environ['HOME']) / '.claude/projects/project' / (sid + '.jsonl')
path.parent.mkdir(parents=True)
events = [
 {'type':'api-request','id':'request-1'},
 {'type':'assistant','message':{'id':'response-1','content':[{'type':'tool_use','id':'tool-1','name':'Write'}],
  'usage':{'input_tokens':7,'output_tokens':2}}},
 {'type':'api-request','id':'request-2'}]
path.write_text(''.join(json.dumps(e) + '\\n' for e in events))
Path('partial.py').write_text('partial\\n')
time.sleep(30)
''')
        result = self.run_task()
        self.assertEqual(result["status"], "timeout")
        self.assertGreaterEqual(result["metrics"]["duration_seconds"], 1)
        self.assertEqual(result["metrics"]["coverage"]["duration_seconds"], "complete")
        self.assertEqual(result["metrics"]["llm_calls"], 2)
        self.assertEqual(result["metrics"]["tool_calls"], 1)
        self.assertEqual(result["metrics"]["input_tokens"], 7)
        self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "partial")
        self.assertEqual(result["metrics"]["files_created"], 1)
        self.assertTrue(Path(result["transcript_file"]).is_file())
        self.assertEqual(Path(result["run_dir"], "stdout.txt").stat().st_size, 0)

    def test_continuations_sum_usage_once_and_compare_final_net_changes(self):
        (self.project / "old.py").write_text("baseline\n")
        continuation = self.root / "continue.txt"
        continuation.write_text("continue")
        self.config["experiments"][0].update(
            continue_prompt_file=str(continuation), successful_marker="DONE", max_continue_loops=2)
        self.script('''import json, sys
from pathlib import Path
continued = sys.stdin.read() == 'continue'
Path('old.py').write_text('baseline\\n' if continued else 'temporary\\n')
if continued: Path('new.py').unlink()
else: Path('new.py').write_text('temporary\\n')
usage = {'input_tokens':5,'output_tokens':2}
print(json.dumps({'type':'assistant','message':{'id':'response','usage':usage,'content':[]}}))
print(json.dumps({'type':'result','result':'DONE' if continued else 'unfinished','usage':usage}))
''')
        result = self.run_task()
        self.assertEqual(len(result["attempts"]), 2)
        self.assertGreaterEqual(result["metrics"]["duration_seconds"] + 0.003,
                                sum(attempt["duration_seconds"] for attempt in result["attempts"]))
        self.assertEqual(result["metrics"]["input_tokens"], 10)
        self.assertEqual(result["metrics"]["output_tokens"], 4)
        self.assertEqual(result["metrics"]["llm_calls"], 2)
        for key in ("lines_added", "lines_removed", "files_created", "files_deleted", "files_modified"):
            self.assertEqual(result["metrics"][key], 0, key)

    def test_continuations_keep_initial_auxiliary_usage_without_recounting_resumed_history(self):
        self.config["defaults"]["claude_version"] = "2.1.277"
        continuation = self.root / "continue.txt"
        continuation.write_text("continue")
        self.config["experiments"][0].update(
            continue_prompt_file=str(continuation), successful_marker="DONE", max_continue_loops=1)
        self.script('''import json, sys
continued = sys.stdin.read() == 'continue'
selector = '--resume' if continued else '--session-id'
assert selector in sys.argv
assert ('--session-id' in sys.argv) != continued
sid = sys.argv[sys.argv.index(selector) + 1]
def emit(value): print(json.dumps(value))
def result(fresh, output, index, text):
    emit({'type':'result','session_id':sid,'result_index':index,'result':text,
          'usage':{'input_tokens':5,'output_tokens':1},
          'modelUsage':{'model':{'inputTokens':fresh,'outputTokens':output,
              'cacheReadInputTokens':4,'cacheCreationInputTokens':3}}})
emit({'type':'assistant','message':{'id':'response-1','content':[],
      'usage':{'input_tokens':10,'output_tokens':2}}})
result(80, 15, 0, 'unfinished')
emit({'type':'assistant','message':{'id':'response-2','content':[],
      'usage':{'input_tokens':5,'output_tokens':1}}})
result(200 if continued else 100, 30 if continued else 20, 1, 'DONE' if continued else 'unfinished')
''')
        with patch("agent_harness.runner.preserve_transcript", return_value=None) as preserve:
            result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["successful_marker_found"])
        self.assertEqual(len(result["attempts"]), 2)
        initial, resumed = result["attempts"]
        self.assertEqual(initial["session_id_hint"], resumed["session_id_hint"])
        self.assertEqual(resumed["resumed_from_session_id"], initial["session_id_hint"])
        preserve.assert_called_once()
        self.assertEqual(preserve.call_args.args[1], initial["session_id_hint"])
        self.assertNotIn("transcript_file", resumed)
        expected = {"input_tokens": 207, "output_tokens": 30,
                    "cache_read_input_tokens": 4, "cache_creation_input_tokens": 3}
        for key, value in expected.items():
            self.assertEqual(result["metrics"][key], value, key)
            self.assertEqual(result["metrics"]["coverage"][key], "complete", key)
        self.assertEqual(initial["metrics"]["input_tokens"], 107)
        self.assertEqual(initial["metrics"]["coverage"]["input_tokens"], "complete")
        self.assertEqual(resumed["metrics"]["input_tokens"], 100)
        self.assertEqual(resumed["metrics"]["coverage"]["input_tokens"], "complete")

    def test_explicit_session_id_does_not_claim_cumulative_history(self):
        self.script('''import json
print(json.dumps({'type':'assistant','message':{'id':'current','content':[],
 'usage':{'input_tokens':5,'output_tokens':2}}}))
print(json.dumps({'type':'result','session_id':'existing-session',
 'usage':{'input_tokens':100,'output_tokens':40},
 'modelUsage':{'model':{'inputTokens':100,'outputTokens':40,
    'cacheReadInputTokens':0,'cacheCreationInputTokens':0}}}))
''')
        for args in (["--session-id", "existing-session"], ["--session-id=existing-session"]):
            with self.subTest(args=args):
                self.config["agents"]["test"]["args"] = args
                result = self.run_task()
                self.assertEqual(result["metrics"]["input_tokens"], 5)
                self.assertEqual(result["metrics"]["output_tokens"], 2)
                self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "partial")

    def test_fresh_session_rejects_cumulative_usage_for_different_result_session(self):
        self.script('''import json
print(json.dumps({'type':'assistant','message':{'id':'current','content':[],
 'usage':{'input_tokens':5,'output_tokens':2}}}))
print(json.dumps({'type':'result','session_id':'different-session',
 'usage':{'input_tokens':100,'output_tokens':40},
 'modelUsage':{'model':{'inputTokens':100,'outputTokens':40,
    'cacheReadInputTokens':0,'cacheCreationInputTokens':0}}}))
''')
        with patch("agent_harness.runner.preserve_transcript", return_value=None) as preserve:
            result = self.run_task()
        self.assertEqual(preserve.call_args.args[1], result["session_id_hint"])
        self.assertNotEqual(result["session_id_hint"], "different-session")
        self.assertEqual(result["metrics"]["input_tokens"], 5)
        self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "partial")

    def test_request_recorder_is_connected_to_the_invocation(self):
        self.config["defaults"]["request_telemetry"] = True
        package_root = str(Path(__file__).resolve().parent.parent)
        self.script(f'''import json, sys
sys.path.insert(0, {package_root!r})
from agent_harness.request_telemetry import RequestRecorder
recorder = RequestRecorder()
for tokens in (35, 40):
    request, attempt = recorder.start()
    recorder.usage(request, attempt, input_tokens=tokens, output_tokens=7)
    recorder.finish(request, attempt)
recorder.complete()
print(json.dumps({{'type': 'result', 'result': 'done', 'usage': {{'input_tokens': 10, 'output_tokens': 7}}}}))
''')
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["metrics"]["input_tokens"], 75)
        self.assertEqual(result["metrics"]["llm_calls"], 2)
        self.assertEqual(result["metrics"]["coverage"]["llm_calls"], "complete")
        self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "complete")
        log = Path(result["request_log_file"])
        self.assertTrue(log.is_relative_to(Path(result["run_dir"])))
        self.assertEqual(log.stat().st_mode & 0o777, 0o600)

    def test_manual_claude_resume_uses_checked_transcript_baseline_and_excludes_replay(self):
        session_id = "12345678-1234-4234-8234-123456789abc"
        self.config["agents"]["test"].update(args=["--resume", session_id], claude_version="2.1.277")
        transcript = self.root / ".claude" / "projects" / "project" / f"{session_id}.jsonl"
        transcript.parent.mkdir(parents=True)
        old = {"type": "assistant", "message": {"id": "old", "usage": {"input_tokens": 100, "output_tokens": 1}}}
        baseline = {"type": "result", "session_id": session_id, "modelUsage": {"model": {
            "inputTokens": 120, "outputTokens": 4, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}}}
        transcript.write_text("".join(json.dumps(event) + "\n" for event in [old, baseline]))
        self.script(f'''import json
from pathlib import Path
events = [{{'type': 'assistant', 'message': {{'id': 'new', 'usage': {{'input_tokens': 10, 'output_tokens': 1}}}}}},
          {{'type': 'result', 'session_id': {session_id!r}, 'modelUsage': {{'model': {{'inputTokens': 150,
              'outputTokens': 10, 'cacheReadInputTokens': 0, 'cacheCreationInputTokens': 0}}}}}}]
with Path({str(transcript)!r}).open('a') as stream:
    for event in events:
        stream.write(json.dumps(event) + '\\n')
print(json.dumps({old!r}))
for event in events:
    print(json.dumps(event))
''')
        result = self.run_task()
        self.assertEqual(result["metrics"]["input_tokens"], 30)
        self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["metrics"]["llm_calls"], 1)
        self.assertEqual(result["transcript_scope"], "invocation_delta")

    def test_opencode_session_capture_replaces_overlapping_cli_usage(self):
        self.config["agents"]["test"].update(kind="opencode", opencode_version="2.4.1",
                                                opencode_metrics_url="http://localhost:4096")
        self.script('''import json
print(json.dumps({'type': 'step_start', 'sessionID': 'root', 'part': {'id': 'start', 'messageID': 'message'}}))
print(json.dumps({'type': 'step_finish', 'sessionID': 'root', 'part': {'id': 'finish', 'messageID': 'message',
      'tokens': {'input': 5, 'output': 2, 'reasoning': 3, 'cache': {'read': 20, 'write': 5}}}}))
''')
        captured = {"root_session_id": "root", "api": "v2", "complete": True, "notes": [],
                    "sessions": ["root", "child"], "records": [
                        {"session_id": "root", "message_id": "message", "finished": True,
                         "tokens": {"input": 5, "output": 2, "reasoning": 3, "cache": {"read": 20, "write": 5}}},
                        {"session_id": "child", "message_id": "child-message", "finished": True,
                         "tokens": {"input": 7, "output": 2, "reasoning": 3, "cache": {"read": 0, "write": 0}}},
                    ]}
        with patch("agent_harness.runner.snapshot_opencode", return_value=captured) as capture:
            result = self.run_task()
        capture.assert_called_once()
        self.assertEqual(result["metrics"]["input_tokens"], 37)
        self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "complete")
        self.assertTrue(Path(result["opencode_session_usage_file"]).is_file())

    def test_resume_selectors_in_command_do_not_claim_or_preserve_session_history(self):
        self.script('''import json, sys
sid = sys.argv[sys.argv.index('--session-id') + 1]
print(json.dumps({'type':'assistant','message':{'id':'current','content':[],
 'usage':{'input_tokens':5,'output_tokens':2}}}))
print(json.dumps({'type':'result','session_id':sid,
 'usage':{'input_tokens':100,'output_tokens':40},
 'modelUsage':{'model':{'inputTokens':100,'outputTokens':40,
    'cacheReadInputTokens':0,'cacheCreationInputTokens':0}}}))
''')
        command = self.config["agents"]["test"]["command"]
        for selector in (["--resume", "existing-session"], ["--resume=existing-session"],
                         ["--continue"], ["-r", "existing-session"], ["-c"]):
            with self.subTest(selector=selector):
                self.config["agents"]["test"]["command"] = [*command, *selector]
                with patch("agent_harness.runner.preserve_transcript") as preserve:
                    result = self.run_task()
                preserve.assert_not_called()
                self.assertEqual(result["metrics"]["input_tokens"], 5)
                self.assertEqual(result["metrics"]["output_tokens"], 2)
                self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "partial")

    def test_explicit_session_id_in_command_does_not_claim_cumulative_history(self):
        self.script('''import json, sys
sid = sys.argv[-1]
print(json.dumps({'type':'assistant','message':{'id':'current','content':[],
 'usage':{'input_tokens':5,'output_tokens':2}}}))
print(json.dumps({'type':'result','session_id':sid,
 'usage':{'input_tokens':100,'output_tokens':40},
 'modelUsage':{'model':{'inputTokens':100,'outputTokens':40,
    'cacheReadInputTokens':0,'cacheCreationInputTokens':0}}}))
''')
        command = self.config["agents"]["test"]["command"]
        for selector in (["--session-id", "existing-session"], ["--session-id=existing-session"]):
            with self.subTest(selector=selector):
                self.config["agents"]["test"]["command"] = [*command, *selector]
                with patch("agent_harness.runner.preserve_transcript", return_value=None):
                    result = self.run_task()
                self.assertEqual(result["metrics"]["input_tokens"], 5)
                self.assertEqual(result["metrics"]["output_tokens"], 2)
                self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "partial")

    def test_cli_prints_all_metrics(self):
        self.script("import json; print(json.dumps({'type':'result','result':'done','usage':{'input_tokens':8,'output_tokens':2}}))")
        path = self.root / "config.json"
        path.write_text(json.dumps(self.config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(["--config", str(path)])
        self.assertEqual(status, 0)
        text = output.getvalue()
        for expected in ("Elapsed time:", " seconds (00:", "LLM=unknown", "tools=unknown", "subagents=unknown", "input=8", "output=2",
                         "lines added=0", "removed=0", "files modified=0", "deleted=0", "created=0"):
            self.assertIn(expected, text)

    def test_metrics_errors_do_not_replace_launch_failure(self):
        self.config["agents"]["test"]["command"] = [str(self.root / "missing-cli")]
        with patch("agent_harness.runner.collect_metrics", side_effect=ValueError("bad telemetry")), \
             patch("agent_harness.runner.WorkspaceSnapshot", side_effect=OSError("no snapshot")):
            result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertIsNone(result["metrics"]["llm_calls"])
        self.assertIsNone(result["metrics"]["files_created"])
        self.assertTrue(Path(result["run_dir"], "metadata.json").is_file())

    def test_results_directory_equal_to_cwd_does_not_hide_source_changes(self):
        self.config["defaults"]["results_dir"] = str(self.project)
        self.script("from pathlib import Path; Path('new.py').write_text('new\\n')")
        result = self.run_task()
        self.assertEqual(result["metrics"]["files_created"], 1)
        self.assertEqual(result["metrics"]["lines_added"], 1)

    def test_interrupt_saves_final_workspace_metrics(self):
        self.script("import time; time.sleep(30)")
        real_wait = subprocess.Popen.wait
        interrupted = False

        def wait(process, *args, **kwargs):
            nonlocal interrupted
            if not interrupted and str(self.root / "agent.py") in process.args:
                interrupted = True
                (self.project / "partial.py").write_text("partial\n")
                raise KeyboardInterrupt()
            return real_wait(process, *args, **kwargs)

        with patch("agent_harness.runner.subprocess.Popen.wait", new=wait):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["metrics"]["files_created"], 1)
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["metrics"], result["metrics"])

    def test_continuation_setup_error_keeps_prior_attempt_and_workspace_changes(self):
        continuation = self.root / "continue.txt"
        continuation.write_text("continue")
        self.config["experiments"][0].update(
            continue_prompt_file=str(continuation), successful_marker="DONE", max_continue_loops=1)
        self.script("from pathlib import Path\n"
                    f"Path({str(continuation)!r}).unlink()\n"
                    "Path('source.py').write_text('new\\n')\n"
                    "print('unfinished')\n")
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(result["metrics"]["files_created"], 1)
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "launch_error")
        self.assertEqual(saved["metrics"], result["metrics"])

    def test_interrupt_during_telemetry_still_finalizes_and_cli_exits_130(self):
        self.script("from pathlib import Path; Path('source.py').write_text('new\\n')")
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(self.config))
        output = io.StringIO()
        with patch("agent_harness.runner.preserve_transcript", side_effect=KeyboardInterrupt()), \
             contextlib.redirect_stdout(output):
            status = main(["--config", str(config_path)])
        self.assertEqual(status, 130)
        self.assertIn("interrupted", output.getvalue())
        self.assertIn("files modified=0, deleted=0, created=1", output.getvalue())
        saved = json.loads(next((self.root / "results").glob("*/metadata.json")).read_text())
        self.assertEqual(saved["status"], "interrupted")
        self.assertIsNone(saved["metrics"]["llm_calls"])

    def test_initial_setup_error_has_durable_unknown_metrics(self):
        self.config["agents"]["test"]["command"] = ["missing-cli"]
        self.prompt.unlink()
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertIsNone(result["metrics"]["files_created"])
        self.assertIsNone(result["metrics"]["llm_calls"])
        self.assertEqual(len(result["attempts"]), 1)
        self.assertTrue(Path(result["run_dir"], "metadata.json").is_file())

    def test_collection_interrupt_preserves_known_process_failure(self):
        self.script("import sys; sys.exit(7)")
        with patch("agent_harness.runner.preserve_transcript", side_effect=KeyboardInterrupt()):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["exit_code"], 7)
        self.assertTrue(result["metrics_collection_interrupted"])

    def test_workspace_comparison_interrupt_keeps_final_task_output(self):
        self.script("print('done')")
        with patch("agent_harness.runner.WorkspaceSnapshot.finish", side_effect=KeyboardInterrupt()):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["exit_code"], 0)
        self.assertIsNone(result["metrics"]["files_created"])
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["metrics"], result["metrics"])

    def test_baseline_interrupt_does_not_launch_agent(self):
        self.script("from pathlib import Path; Path('should-not-exist').touch()")
        with patch("agent_harness.runner.WorkspaceSnapshot", side_effect=KeyboardInterrupt()):
            with self.assertRaises(TaskInterrupted) as caught:
                self.run_task()
        result = caught.exception.result
        self.assertEqual(result["status"], "interrupted")
        self.assertIsNone(result["exit_code"])
        self.assertFalse((self.project / "should-not-exist").exists())
        self.assertTrue(Path(result["run_dir"], "metadata.json").is_file())

    def test_resumed_session_uses_current_stream_and_keeps_session_selector(self):
        self.config["agents"]["test"]["args"] = ["--resume", "existing-session"]
        self.script('''import json, sys
assert '--session-id' not in sys.argv
assert sys.argv[sys.argv.index('--output-format') + 1] == 'stream-json'
assert '--verbose' in sys.argv
print(json.dumps({'type':'assistant','message':{'id':'current','content':[],
 'usage':{'input_tokens':5,'output_tokens':2}}}))
print(json.dumps({'type':'result','session_id':'existing-session',
 'usage':{'input_tokens':100,'output_tokens':40},
 'modelUsage':{'model':{'inputTokens':100,'outputTokens':40,
    'cacheReadInputTokens':0,'cacheCreationInputTokens':0}}}))
''')
        with patch("agent_harness.runner.preserve_transcript") as preserve:
            result = self.run_task()
        preserve.assert_not_called()
        self.assertEqual(result["metrics"]["input_tokens"], 5)
        self.assertEqual(result["metrics"]["output_tokens"], 2)
        self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "partial")


if __name__ == "__main__":
    unittest.main()
