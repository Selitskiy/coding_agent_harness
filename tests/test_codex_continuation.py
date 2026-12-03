import copy
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.runner import execute
from agent_harness.processes import ProcessRun
from agent_harness.transcripts import preserve_transcript


class CodexContinuationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="codex-continuation-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.prompt = self.root / "initial.txt"
        self.prompt.write_text("Remember the original requirement and continue the conversion.")
        self.continuation = self.root / "continue.txt"
        self.continuation.write_text("Continue the task with the previous conversation.")
        self.codex_home = self.root / "codex-home"
        self.calls = self.root / "calls.jsonl"
        self.backend = self.root / "codex.py"
        self.backend.write_text("""import json, os, pathlib, sys, uuid
args = sys.argv[1:]
assert args[0] == 'exec', args
assert args[-1] == '-', args
assert '--last' not in args
assert args[args.index('--profile') + 1] == 'provider/model'
assert '--model' not in args
assert args[args.index('--sandbox') + 1] == 'read-only'
assert 'model_reasoning_effort="high"' in args
assert 'model_provider="custom"' in args
home = pathlib.Path(os.environ['CODEX_HOME'])
history_store = home / 'conversation-history'
history_store.mkdir(parents=True, exist_ok=True)
resumed = 'resume' in args
if resumed:
    position = args.index('resume')
    thread_id = args[position + 1]
    assert args[position:] == ['resume', thread_id, '-']
    state = json.loads((history_store / (thread_id + '.json')).read_text())
    assert state['messages'][0]['role'] == 'user'
    assert state['messages'][0]['text'].startswith('Remember the original requirement')
    assert state['messages'][-1]['role'] == 'assistant'
    assert len(state['messages']) == state['turn'] * 2
else:
    thread_id = str(uuid.uuid4())
    state = dict(thread_id=thread_id, turn=0, messages=[])
prompt = sys.stdin.read()
turn = state['turn'] + 1
call = dict(thread_id=thread_id, resumed=resumed, turn=turn, prompt=prompt,
            prior_messages=list(state['messages']), argv=args)
with open(os.environ['FAKE_CALLS_PATH'], 'a') as stream:
    stream.write(json.dumps(call) + '\\n')
if resumed and os.environ.get('FAKE_RESUME_FAIL') == '1':
    print(json.dumps(dict(type='error', message='Requested session cannot be resumed')))
    sys.exit(7)
message = 'DONE' if turn >= int(os.environ.get('FAKE_STOP_AFTER', '3')) else 'unfinished turn ' + str(turn)
state['turn'] = turn
state['messages'].extend([dict(role='user', text=prompt), dict(role='assistant', text=message)])
(history_store / (thread_id + '.json')).write_text(json.dumps(state))
events = []
if not ((not resumed and os.environ.get('FAKE_MISSING_FIRST_ID') == '1') or
        (resumed and os.environ.get('FAKE_OMIT_RESUMED_ID') == '1')):
    emitted = str(uuid.uuid4()) if resumed and os.environ.get('FAKE_CHANGED_ID') == '1' else thread_id
    events.append(dict(type='thread.started', thread_id=emitted))
if os.environ.get('FAKE_UNRELATED_IDS') == '1':
    events.extend([dict(type='system', session_id='unrelated-session'),
                   dict(type='thread.started', thread_id='unrelated-child-thread')])
cumulative_turns = turn * (turn + 1) // 2
events.extend([
    dict(type='turn.started'),
    dict(type='item.completed', item=dict(id='tool-' + str(turn), type='command_execution', command='true')),
    dict(type='item.completed', item=dict(id='message-' + str(turn), type='agent_message', text=message)),
    dict(type='turn.completed', turn_id='turn-' + str(turn),
         usage=dict(input_tokens=10 * cumulative_turns, output_tokens=cumulative_turns,
                    cached_input_tokens=2 * cumulative_turns)),
])
# Keep a genuine cumulative rollout: reading it again during resume would
# count previous turns twice, which the aggregate metrics assertion detects.
rollout_dir = home / 'sessions/2026/11/23'
rollout_dir.mkdir(parents=True, exist_ok=True)
rollout = rollout_dir / ('rollout-' + thread_id + '.jsonl')
with rollout.open('a') as stream:
    if not resumed:
        stream.write(json.dumps(dict(type='session_meta', payload=dict(id=thread_id))) + '\\n')
    usage = dict(type='token_usage_record', payload=dict(thread_id=thread_id,
        response_id='response-' + str(turn), usage=dict(input_tokens=10 * turn,
        output_tokens=turn, cached_input_tokens=2 * turn)))
    # Repeated usage records describe one response, not two model calls.
    stream.write(json.dumps(usage) + '\\n')
    stream.write(json.dumps(usage) + '\\n')
    stream.write(json.dumps(dict(type='event_msg', payload=dict(type='token_count',
        info=dict(total_token_usage=events[-1]['usage'])))) + '\\n')
    for event in events:
        stream.write(json.dumps(event) + '\\n')
for event in events:
    print(json.dumps(event))
""", encoding="utf-8")
        self.config = {
            "defaults": {"cwd": str(self.workspace), "results_dir": str(self.root / "results"),
                         "timeout_seconds": 5},
            "agents": {"test": {"kind": "codex", "command": [sys.executable, str(self.backend)],
                                 "default_model": "provider/model", "args": ["--sandbox", "read-only"],
                                 "inference": {"reasoning_effort": "high"},
                                 "codex_config": {"model_provider": "custom"},
                                 "env": {"CODEX_HOME": str(self.codex_home),
                                         "FAKE_CALLS_PATH": str(self.calls)}}},
            "experiments": [{"name": "codex-history", "agent": "test", "prompt_file": str(self.prompt),
                             "continue_prompt_file": str(self.continuation), "successful_marker": "DONE",
                             "max_continue_loops": 2}],
        }
        self.agent = self.config["agents"]["test"]
        self.experiment = self.config["experiments"][0]

    def run_task(self, **kwargs):
        return execute(self.config, self.experiment, self.root, **kwargs)

    def invocations(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def assert_same_history(self, calls):
        self.assertFalse(calls[0]["resumed"])
        self.assertEqual(calls[0]["prior_messages"], [])
        thread_id = calls[0]["thread_id"]
        for index, call in enumerate(calls[1:], 1):
            self.assertTrue(call["resumed"])
            self.assertEqual(call["thread_id"], thread_id)
            self.assertEqual(call["prior_messages"][0]["text"], self.prompt.read_text())
            self.assertEqual(len(call["prior_messages"]), index * 2)
            self.assertEqual(call["argv"][-3:], ["resume", thread_id, "-"])
        return thread_id

    def test_continuations_share_process_ownership_without_startup_cleanup(self):
        manager = ProcessRun(self.root, use_cgroup=False)
        with patch.object(manager, '_cleanup', wraps=manager._cleanup) as cleanup, manager:
            result = self.run_task()
        cleanup.assert_called_once()
        self.assertEqual(result['continue_loops'], 2)
        for attempt in result['attempts']:
            self.assertEqual(attempt['harness_run_id'], manager.run_id)
            self.assertEqual(attempt['environment_overrides']['AGENT_HARNESS_RUN_ID'], manager.run_id)

    def test_marker_retries_resume_exact_history_and_count_each_turn_once(self):
        original = copy.deepcopy(self.config)
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["attempts"]), 3)
        calls = self.invocations()
        self.assertEqual(len(calls), 3)
        thread_id = self.assert_same_history(calls)
        for attempt in result["attempts"][1:]:
            self.assertEqual(attempt["resumed_from_session_id"], thread_id)
            self.assertEqual(attempt["session_id_hint"], thread_id)
            self.assertIn(f"resume {thread_id} -", attempt["launch_command"])
            self.assertIn("transcript_file", attempt)
            self.assertEqual(attempt["transcript_scope"], "invocation_delta")
            self.assertTrue(Path(attempt["transcript_checkpoint_file"]).is_file())
        self.assertEqual([attempt["metrics"]["llm_calls"] for attempt in result["attempts"]], [1, 1, 1])
        self.assertEqual(result["metrics"]["llm_calls"], 3)
        self.assertEqual([attempt["metrics"]["input_tokens"] for attempt in result["attempts"]], [10, 20, 30])
        self.assertEqual(result["metrics"]["input_tokens"], 60)
        self.assertEqual(result["metrics"]["output_tokens"], 6)
        self.assertEqual(result["metrics"]["cache_read_input_tokens"], 12)
        self.assertEqual(result["metrics"]["tool_calls"], 3)
        self.assertEqual(result["metrics"]["coverage"]["input_tokens"], "complete")
        self.assertEqual(result["metrics"]["coverage"]["output_tokens"], "complete")
        for attempt in result["attempts"][1:]:
            self.assertEqual(attempt["metrics"]["codex_cli_token_usage_scope"], "session_cumulative_delta")
        self.assertEqual(self.config, original)

    def test_failed_validation_feedback_continues_the_same_conversation(self):
        self.agent["env"]["FAKE_STOP_AFTER"] = "1"
        validator = self.root / "validator.py"
        validator.write_text(
            "import json, pathlib, sys\n"
            f"calls = pathlib.Path({str(self.calls)!r}).read_text().splitlines()\n"
            "if len(calls) < 2:\n"
            "    print('OpenMP target test failed')\n"
            "    sys.exit(3)\n"
            "print('Test Complete')\n"
        )
        self.experiment["validation"] = {"command": [sys.executable, str(validator)], "timeout_seconds": 5}
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["task_status"], "passed")
        self.assertEqual(len(result["attempts"]), 2)
        calls = self.invocations()
        self.assert_same_history(calls)
        self.assertIn("OpenMP target test failed", calls[1]["prompt"])
        self.assertIn("Harness validation", calls[1]["prompt"])
        self.assertIn(self.continuation.read_text(), calls[1]["prompt"])
        self.assertEqual([attempt["validation"]["status"] for attempt in result["attempts"]], ["failed", "passed"])

    def test_missing_checkpoint_falls_back_to_current_cli_without_recounting_history(self):
        with patch("agent_harness.runner.checkpoint_transcripts", return_value=None):
            result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["attempts"][0]["metrics"]["llm_calls"], 1)
        self.assertTrue(all(attempt["metrics"]["llm_calls"] is None for attempt in result["attempts"][1:]))
        self.assertIsNone(result["metrics"]["llm_calls"])
        self.assertEqual(result["metrics"]["known_totals"]["llm_calls"], 1)
        self.assertIsNone(result["metrics"]["input_tokens"])
        self.assertEqual(result["metrics"]["known_totals"]["input_tokens"], 10)
        self.assertEqual(result["attempts"][1]["transcript_scope"], "cli_only")
        self.assertNotIn("transcript_file", result["attempts"][1])

    def test_invalidated_checkpoint_keeps_unscoped_cumulative_tokens_unknown(self):
        def preserve(kind, session, env, directory, **options):
            if options.get("checkpoint") is not None:
                raise OSError("Transcript history was rewritten")
            return preserve_transcript(kind, session, env, directory)
        with patch("agent_harness.runner.preserve_transcript", side_effect=preserve):
            result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertIsNone(result["metrics"]["llm_calls"])
        self.assertEqual(result["metrics"]["known_totals"]["llm_calls"], 1)
        self.assertIsNone(result["metrics"]["input_tokens"])
        self.assertEqual(result["metrics"]["known_totals"]["input_tokens"], 10)
        self.assertEqual(result["attempts"][1]["transcript_scope"], "cli_only")
        self.assertTrue(any("rewritten" in note for note in result["metrics"]["notes"]))

    def test_missing_first_thread_id_fails_durably_without_starting_a_new_thread(self):
        self.agent["env"]["FAKE_MISSING_FIRST_ID"] = "1"
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(len(self.invocations()), 1)
        self.assertFalse(self.invocations()[0]["resumed"])
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "launch_error")
        self.assertRegex(saved["launch_error"].lower(), "session|thread")
        self.assertNotIn("--last", json.dumps(saved))

    def test_failed_resume_stops_without_retrying_a_fresh_session(self):
        self.agent["env"]["FAKE_RESUME_FAIL"] = "1"
        result = self.run_task()
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["exit_code"], 7)
        self.assertEqual(len(result["attempts"]), 2)
        calls = self.invocations()
        self.assertEqual(len(calls), 2)
        self.assert_same_history(calls)

    def test_changed_thread_id_in_resume_output_is_an_agent_error(self):
        self.agent["env"]["FAKE_CHANGED_ID"] = "1"
        result = self.run_task()
        self.assertEqual(result["status"], "agent_error")
        self.assertEqual(len(result["attempts"]), 2)
        self.assert_same_history(self.invocations())

    def test_resume_without_an_emitted_thread_id_keeps_the_requested_thread(self):
        self.agent["env"]["FAKE_OMIT_RESUMED_ID"] = "1"
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["attempts"]), 3)
        thread_id = self.assert_same_history(self.invocations())
        for attempt in result["attempts"][1:]:
            self.assertEqual(attempt["resumed_from_session_id"], thread_id)
            self.assertEqual(attempt["session_id_hint"], thread_id)

    def test_unrelated_session_fields_and_later_thread_events_do_not_replace_root_thread(self):
        self.agent["env"]["FAKE_UNRELATED_IDS"] = "1"
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        thread_id = self.assert_same_history(self.invocations())
        for attempt in result["attempts"]:
            self.assertEqual(attempt["parsed_output"]["session_id"], thread_id)

    def test_manual_session_selectors_are_rejected_before_any_attempt(self):
        for selector in (["resume", "other-thread"], ["--last"], ["--all"],
                         ["--resume", "other-thread"], ["--thread-id=other-thread"]):
            with self.subTest(selector=selector):
                self.agent["args"] = selector
                with self.assertRaisesRegex(ValueError, "explicit.*selectors"):
                    self.run_task()
                self.assertFalse((self.root / "results").exists())
                self.assertFalse(self.calls.exists())

    def test_separate_task_runs_start_new_threads_and_resume_only_their_own_history(self):
        first = self.run_task()
        second = self.run_task()
        self.assertEqual(first["status"], "completed")
        self.assertEqual(second["status"], "completed")
        calls = self.invocations()
        self.assertEqual(len(calls), 6)
        first_id = self.assert_same_history(calls[:3])
        second_id = self.assert_same_history(calls[3:])
        self.assertNotEqual(first_id, second_id)

    def test_ephemeral_continuation_is_rejected_before_sandbox_reset(self):
        keep = self.workspace / "keep.txt"
        keep.write_text("preserve before preflight")
        archive = self.root / "initial.tar"
        with tarfile.open(archive, "w") as stream:
            member = tarfile.TarInfo("project/source.txt")
            payload = b"seed\n"
            member.size = len(payload)
            stream.addfile(member, io.BytesIO(payload))
        self.experiment.update(initial_project_tarball=str(archive), sandbox_dir=str(self.workspace))
        for manual_flag in (False, True):
            with self.subTest(manual_flag=manual_flag):
                self.agent["ephemeral"] = not manual_flag
                self.agent["args"] = ["--sandbox", "read-only", *(["--ephemeral"] if manual_flag else [])]
                with self.assertRaisesRegex(ValueError, "ephemeral"):
                    self.run_task()
                self.assertEqual(keep.read_text(), "preserve before preflight")
                self.assertFalse((self.root / "results").exists())
                self.assertFalse(self.calls.exists())


if __name__ == "__main__":
    unittest.main()
