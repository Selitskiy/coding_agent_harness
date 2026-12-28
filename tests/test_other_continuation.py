import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from agent_harness.runner import execute


class OtherContinuationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="other-continuation-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prompt = self.root / "initial.txt"
        self.prompt.write_text("Remember the original requirement from this conversation.\n")
        self.continuation = self.root / "continue 'quoted'.txt"
        self.continuation.write_text("Continue the previous conversation.\nPreserve 'quotes' $(printf unused)\n\n")
        self.backend = self.root / "backend.py"
        self.backend.write_text("""import json, os, pathlib, sys, uuid
kind = sys.argv[1]
args = sys.argv[2:]
assert args[args.index('--model') + 1] == 'provider/model'
assert os.environ['CONFIGURED_FLAG'] == 'enabled'
if kind == 'claude':
    resumed = '--resume' in args
    if resumed:
        assert '--session-id' not in args
        session_id = args[args.index('--resume') + 1]
    else:
        assert args.count('--session-id') == 1
        session_id = args[args.index('--session-id') + 1]
    assert args[args.index('--permission-mode') + 1] == 'acceptEdits'
    assert args[args.index('--effort') + 1] == 'high'
    prompt = sys.stdin.read()
else:
    assert args[0] == 'run'
    resumed = '--session' in args
    session_id = args[args.index('--session') + 1] if resumed else 'ses_' + uuid.uuid4().hex
    assert args[args.index('--variant') + 1] == 'thoughtful'
    assert '--custom-flag' in args
    inline = json.loads(os.environ['OPENCODE_CONFIG_CONTENT'])
    assert inline['configured'] is True
    assert inline['agent']['build']['model'] == 'provider/model'
    assert inline['agent']['build']['temperature'] == 0.7
    prompt = args[-1]
    assert sys.stdin.read() == ''
history_store = pathlib.Path(os.environ['FAKE_HISTORY_STORE'])
history_store.mkdir(parents=True, exist_ok=True)
history_file = history_store / (session_id + '.json')
if resumed:
    state = json.loads(history_file.read_text())
    assert state['messages'][0]['text'].startswith('Remember the original requirement')
    assert state['messages'][-1]['role'] == 'assistant'
    assert len(state['messages']) == state['turn'] * 2
else:
    assert not history_file.exists()
    state = dict(turn=0, messages=[])
turn = state['turn'] + 1
with open(os.environ['FAKE_CALLS_PATH'], 'a') as stream:
    stream.write(json.dumps(dict(session_id=session_id, resumed=resumed, turn=turn, prompt=prompt,
                                prior_messages=list(state['messages']), argv=args)) + '\\n')
if resumed and os.environ.get('FAKE_RESUME_FAIL') == '1':
    print(json.dumps(dict(type='error', message='Requested session cannot be resumed')))
    sys.exit(7)
message = 'DONE' if turn >= int(os.environ.get('FAKE_STOP_AFTER', '3')) else 'unfinished turn ' + str(turn)
if turn == 1 and os.environ.get('FAKE_PROTOCOL_ERROR'):
    message = 'DONE\\n{"name":"Bash","arguments":{"command":"do not execute"}}\\n</tool_call>'
state['turn'] = turn
state['messages'].extend([dict(role='user', text=prompt), dict(role='assistant', text=message)])
history_file.write_text(json.dumps(state))
emitted = 'different_' + uuid.uuid4().hex if resumed and os.environ.get('FAKE_CHANGED_ID') == '1' else session_id
omit = os.environ.get('FAKE_OMIT_IDS') == 'all' or (resumed and os.environ.get('FAKE_OMIT_RESUMED_ID') == '1')
events = []
if kind == 'claude':
    identity = {} if omit else dict(session_id=emitted)
    events.append(dict(type='system', subtype='init', **identity))
    events.append(dict(type='assistant', message=dict(id='response-' + str(turn),
                       content=[dict(type='text', text=message)],
                       usage=dict(input_tokens=10 * turn, output_tokens=turn,
                                  cache_read_input_tokens=0, cache_creation_input_tokens=0)), **identity))
    cumulative = turn * (turn + 1) // 2
    events.append(dict(type='result', result=message, usage=dict(input_tokens=10 * turn, output_tokens=turn),
                       modelUsage={'provider/model': dict(inputTokens=10 * cumulative, outputTokens=cumulative,
                                                        cacheReadInputTokens=0, cacheCreationInputTokens=0)},
                       **identity))
else:
    text = dict(type='text', part=dict(text=message))
    if not omit:
        shape = os.environ.get('FAKE_ID_SHAPE', 'top')
        if shape == 'part':
            text['part']['sessionID'] = emitted
        elif shape == 'info':
            text['info'] = dict(sessionID=emitted)
        else:
            text['sessionID'] = emitted
    events.append(text)
    if not omit and os.environ.get('FAKE_DISTRACTOR_IDS') == '1':
        events.append(dict(type='session.status', sessionID='unrelated_child_session'))
    events.append(dict(type='step_finish', part=dict(id='step-' + str(turn), reason='stop',
                       tokens=dict(input=10 * turn, output=turn, cache=dict(read=0, write=0)))))
for event in events:
    print(json.dumps(event), flush=True)
    if turn == 1 and os.environ.get('FAKE_TIMEOUT'):
        import time
        time.sleep(60)
""", encoding="utf-8")

    def config(self, kind, suffix=""):
        case = self.root / (kind + suffix)
        workspace = case / "workspace"
        workspace.mkdir(parents=True)
        calls = case / "calls.jsonl"
        agent = {"kind": kind, "command": [sys.executable, str(self.backend), kind],
                 "default_model": "provider/model", "env": {"HOME": str(case), "CONFIGURED_FLAG": "enabled",
                    "FAKE_HISTORY_STORE": str(case / "history"), "FAKE_CALLS_PATH": str(calls)}}
        if kind == "claude":
            agent.update(args=["--permission-mode", "acceptEdits"], inference={"reasoning_effort": "high"})
        else:
            agent.update(args=["--custom-flag"], variant="thoughtful", inference={"temperature": 0.7})
            agent["env"]["OPENCODE_CONFIG_CONTENT"] = '{"configured":true}'
        config = {
            "defaults": {"cwd": str(workspace), "results_dir": str(case / "results"), "timeout_seconds": 5},
            "agents": {"test": agent},
            "experiments": [{"name": "history", "agent": "test", "prompt_file": str(self.prompt),
                             "continue_prompt_file": str(self.continuation), "successful_marker": "DONE",
                             "max_continue_loops": 2}],
        }
        return config, calls

    def run_task(self, config):
        return execute(config, config["experiments"][0], self.root)

    def calls(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def assert_history(self, calls):
        self.assertFalse(calls[0]["resumed"])
        self.assertEqual(calls[0]["prior_messages"], [])
        session_id = calls[0]["session_id"]
        for index, call in enumerate(calls[1:], 1):
            self.assertTrue(call["resumed"])
            self.assertEqual(call["session_id"], session_id)
            self.assertEqual(len(call["prior_messages"]), index * 2)
            self.assertEqual(call["prior_messages"][0]["text"], self.prompt.read_text())
        return session_id

    def test_invocation_limit_resumes_same_session_after_cleanup_and_failed_validation(self):
        config, path = self.config("claude")
        config["agents"]["test"]["env"].update(FAKE_TIMEOUT="1", FAKE_STOP_AFTER="2")
        exp = config["experiments"][0]
        check = f"from pathlib import Path; assert len(Path({str(path)!r}).read_text().splitlines()) == 2"
        exp.update(invocation_timeout_seconds=1, validation={"command": [sys.executable, "-c", check]})
        result = self.run_task(config)
        first, last = result["attempts"]
        self.assertEqual(first["timeout_scope"], "invocation")
        self.assertEqual(first["effective_timeout_seconds"], 1)
        self.assertEqual(first["process_cleanup"]["status"], "completed")
        self.assertEqual(first["validation"]["trigger"], "after_agent_timeout")
        self.assertEqual(first["validation"]["status"], "failed")
        self.assertEqual(last["effective_timeout_seconds"], 1)
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(result["timings"]["invocations"], 2)
        self.assertIn("time limit", self.calls(path)[1]["prompt"])
        self.assert_history(self.calls(path))

    def test_malformed_tool_call_overrides_marker_and_resumes_same_session(self):
        config, path = self.config("claude")
        config["agents"]["test"]["env"].update(FAKE_PROTOCOL_ERROR="1", FAKE_STOP_AFTER="2")
        result = self.run_task(config)
        first, last = result["attempts"]
        self.assertEqual(first["status"], "protocol_error")
        self.assertEqual(first["agent_protocol_error"], "tool_call_in_final_text")
        self.assertFalse(first["successful_marker_found"])
        self.assertTrue(last["successful_marker_found"])
        calls = self.calls(path)
        self.assert_history(calls)
        self.assertIn("tool call in plain text", calls[1]["prompt"])
        self.assertNotIn("do not execute", calls[1]["prompt"])

    def test_marker_retries_resume_exact_history_and_preserve_launch_options(self):
        for kind in ("claude", "opencode"):
            with self.subTest(kind=kind):
                config, calls_path = self.config(kind)
                result = self.run_task(config)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(len(result["attempts"]), 3)
                calls = self.calls(calls_path)
                self.assertEqual(len(calls), 3)
                session_id = self.assert_history(calls)
                selector = "--resume" if kind == "claude" else "--session"
                for attempt, call in zip(result["attempts"][1:], calls[1:]):
                    self.assertEqual(attempt["resumed_from_session_id"], session_id)
                    self.assertEqual(attempt["session_id_hint"], session_id)
                    self.assertEqual(call["argv"][call["argv"].index(selector) + 1], session_id)
                    self.assertIn(f"{selector} {session_id}", attempt["launch_command"])
                    self.assertNotIn("transcript_file", attempt)
                if kind == "opencode":
                    self.assertNotIn("Continue the previous conversation", result["launch_command"])
                    replay = subprocess.run(result["launch_command"], shell=True, executable="/bin/bash",
                                            capture_output=True, text=True, timeout=5)
                    self.assertEqual(replay.returncode, 0, replay.stderr)
                    last_call = self.calls(calls_path)[-1]
                    self.assertEqual(last_call["session_id"], session_id)
                    self.assertTrue(last_call["resumed"])
                    self.assertEqual(last_call["turn"], 4)
                    self.assertEqual(last_call["prompt"], self.continuation.read_text())

    def test_failed_validator_feedback_retries_the_same_conversation(self):
        for kind in ("claude", "opencode"):
            with self.subTest(kind=kind):
                config, calls_path = self.config(kind)
                config["agents"]["test"]["env"]["FAKE_STOP_AFTER"] = "1"
                validator = calls_path.parent / "validator.py"
                validator.write_text(
                    "import pathlib, sys\n"
                    f"calls = pathlib.Path({str(calls_path)!r}).read_text().splitlines()\n"
                    "if len(calls) < 2:\n"
                    "    print('Mandatory OpenMP validation failed')\n"
                    "    sys.exit(3)\n"
                    "print('Test Complete')\n"
                )
                config["experiments"][0]["validation"] = {"command": [sys.executable, str(validator)], "timeout_seconds": 5}
                result = self.run_task(config)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["task_status"], "passed")
                calls = self.calls(calls_path)
                self.assertEqual(len(calls), 2)
                self.assert_history(calls)
                self.assertIn("Harness validation", calls[1]["prompt"])
                self.assertIn("Mandatory OpenMP validation failed", calls[1]["prompt"])
                self.assertIn(self.continuation.read_text(), calls[1]["prompt"])

    def test_separate_execute_calls_start_new_sessions_for_both_adapters(self):
        for kind in ("claude", "opencode"):
            with self.subTest(kind=kind):
                config, calls_path = self.config(kind)
                config["agents"]["test"]["env"]["FAKE_STOP_AFTER"] = "2"
                for _ in range(2):
                    self.assertEqual(self.run_task(config)["status"], "completed")
                calls = self.calls(calls_path)
                self.assertEqual(len(calls), 4)
                first_id = self.assert_history(calls[:2])
                second_id = self.assert_history(calls[2:])
                self.assertNotEqual(first_id, second_id)

    def test_failed_or_mismatched_resume_stops_without_a_fresh_fallback(self):
        for kind in ("claude", "opencode"):
            for setting, expected in (("FAKE_RESUME_FAIL", "nonzero_exit"), ("FAKE_CHANGED_ID", "agent_error")):
                with self.subTest(kind=kind, setting=setting):
                    config, calls_path = self.config(kind, setting)
                    config["agents"]["test"]["env"][setting] = "1"
                    result = self.run_task(config)
                    self.assertEqual(result["status"], expected)
                    self.assertEqual(len(result["attempts"]), 2)
                    calls = self.calls(calls_path)
                    self.assertEqual(len(calls), 2)
                    self.assert_history(calls)

    def test_opencode_nested_initial_id_is_retained_when_resumed_ids_are_omitted(self):
        for shape in ("part", "info"):
            with self.subTest(shape=shape):
                config, calls_path = self.config("opencode", shape)
                config["agents"]["test"]["env"].update(FAKE_ID_SHAPE=shape, FAKE_OMIT_RESUMED_ID="1",
                                                        FAKE_DISTRACTOR_IDS="1")
                result = self.run_task(config)
                self.assertEqual(result["status"], "completed")
                calls = self.calls(calls_path)
                self.assertEqual(len(calls), 3)
                session_id = self.assert_history(calls)
                self.assertEqual(result["attempts"][0]["parsed_output"]["session_id"], session_id)
                for attempt in result["attempts"][1:]:
                    self.assertEqual(attempt["session_id_hint"], session_id)

    def test_claude_generated_session_hint_preserves_history_without_stdout_ids(self):
        config, calls_path = self.config("claude")
        config["agents"]["test"]["env"]["FAKE_OMIT_IDS"] = "all"
        result = self.run_task(config)
        self.assertEqual(result["status"], "completed")
        calls = self.calls(calls_path)
        self.assertEqual(len(calls), 3)
        session_id = self.assert_history(calls)
        for attempt in result["attempts"]:
            self.assertEqual(attempt["session_id_hint"], session_id)

    def test_missing_initial_opencode_id_fails_durably_without_fresh_retry(self):
        config, calls_path = self.config("opencode")
        config["agents"]["test"]["env"]["FAKE_OMIT_IDS"] = "all"
        result = self.run_task(config)
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(len(self.calls(calls_path)), 1)
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "launch_error")
        self.assertRegex(saved["launch_error"].lower(), "session")

    def test_persistence_and_manual_session_conflicts_fail_before_sandbox_reset(self):
        for kind, selector in (("claude", "--no-session-persistence"),
                               ("opencode", "--continue"), ("opencode", "--fork")):
            with self.subTest(kind=kind, selector=selector):
                config, calls_path = self.config(kind, selector)
                agent = config["agents"]["test"]
                agent["args"].append(selector)
                workspace = Path(config["defaults"]["cwd"])
                keep = workspace / "keep.txt"
                keep.write_text("preserve before preflight")
                archive = calls_path.parent / "initial.tar"
                with tarfile.open(archive, "w") as stream:
                    member = tarfile.TarInfo("project/source.txt")
                    payload = b"seed\n"
                    member.size = len(payload)
                    stream.addfile(member, io.BytesIO(payload))
                config["experiments"][0].update(initial_project_tarball=str(archive), sandbox_dir=str(workspace))
                with self.assertRaises(ValueError):
                    self.run_task(config)
                self.assertEqual(keep.read_text(), "preserve before preflight")
                self.assertFalse(Path(config["defaults"]["results_dir"]).exists())
                self.assertFalse(calls_path.exists())


if __name__ == "__main__":
    unittest.main()
