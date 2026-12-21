import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import test_codex_continuation
from agent_harness.cli import _print_task_status
from agent_harness.processes import ProcessRun
from agent_harness.runner import TaskInterrupted, execute


class ProviderRetryTests(unittest.TestCase):
    def setUp(self):
        fixture = test_codex_continuation.CodexContinuationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.config = fixture.config
        self.exp = dict(fixture.experiment, max_continue_loops=0, timeout_seconds=300)
        self.backend = fixture.backend
        self.write_backend()
        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        self.sleep = patches.enter_context(patch('agent_harness.runner._retry_sleep'))
        patches.enter_context(patch('agent_harness.runner.random.uniform', return_value=1))

    def write_backend(self, *, tools=False, always=False, message='high demand'):
        self.backend.write_text(f'''import json, os, pathlib, sys
p = pathlib.Path(os.environ['FAKE_CALLS_PATH'])
with p.open('a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')
n = len(p.read_text().splitlines())
print(json.dumps(dict(type='thread.started', thread_id='retry-session')))
if {always!r} or n == 1:
    if {tools!r}:
        print(json.dumps(dict(type='item.completed', item=dict(id='tool-1', type='command_execution', command='true', exit_code=0, status='completed', aggregated_output=''))))
    print(json.dumps(dict(type='turn.failed', error=dict(message={message!r}))))
    sys.exit(1)
print(json.dumps(dict(type='item.completed', item=dict(id='msg', type='agent_message', text='DONE'))))
print(json.dumps(dict(type='turn.completed', usage=dict(input_tokens=1, output_tokens=1, cached_input_tokens=0))))
''')

    def run_task(self):
        return execute(self.config, self.exp, self.fixture.root)

    def test_retry_succeeds_and_preserves_logs(self):
        result = self.run_task()
        self.assertEqual(result['status'], 'completed')
        self.assertTrue(result['successful_marker_found'])
        self.assertEqual(result['continue_loops'], 0)
        self.assertEqual(result['provider_retry_count'], 1)
        self.sleep.assert_called_once_with(15)
        for attempt in result['provider_attempts']:
            self.assertTrue((Path(attempt['run_dir']) / 'stdout.txt').is_file())
        calls = [json.loads(line) for line in self.fixture.calls.read_text().splitlines()]
        self.assertNotIn('resume', calls[1])

    def test_provider_retries_share_process_ownership_without_startup_cleanup(self):
        manager = ProcessRun(self.fixture.root, use_cgroup=False)
        with patch.object(manager, '_cleanup', wraps=manager._cleanup) as cleanup, manager:
            result = self.run_task()
        cleanup.assert_called_once()
        self.assertEqual(result['provider_retry_count'], 1)
        for attempt in result['provider_attempts']:
            self.assertEqual(attempt['harness_run_id'], manager.run_id)
            self.assertEqual(attempt['environment_overrides']['AGENT_HARNESS_RUN_ID'], manager.run_id)

    def test_tool_activity_resumes_session(self):
        self.write_backend(tools=True)
        result = self.run_task()
        self.assertEqual(result['status'], 'completed')
        calls = [json.loads(line) for line in self.fixture.calls.read_text().splitlines()]
        self.assertIn('resume', calls[1])
        self.assertIn('retry-session', calls[1])
        for call in calls:
            self.assertEqual(call[call.index('--profile') + 1], 'provider/model')
            self.assertNotIn('--model', call)
        self.assertLess(calls[1].index('--profile'), calls[1].index('resume'))

    def test_resumed_retry_counts_only_new_rollout_responses(self):
        self.write_backend(tools=True)
        marker = "print(json.dumps(dict(type='thread.started', thread_id='retry-session')))"
        telemetry = """
store = pathlib.Path(os.environ['CODEX_HOME']) / 'sessions'
store.mkdir(parents=True, exist_ok=True)
rollout = store / 'rollout-retry-session.jsonl'
with rollout.open('a') as stream:
    if n == 1:
        stream.write(json.dumps(dict(type='session_meta', payload=dict(id='retry-session'))) + '\\n')
    for response in range(1, n + 1):
        event = dict(type='token_usage_record', payload=dict(thread_id='retry-session',
                     response_id='response-' + str(response), usage=dict(input_tokens=1, output_tokens=1)))
        stream.write(json.dumps(event) + '\\n')
"""
        self.backend.write_text(self.backend.read_text().replace(marker, marker + telemetry))
        result = self.run_task()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['provider_retry_count'], 1)
        self.assertEqual([attempt['metrics']['llm_calls'] for attempt in result['provider_attempts']], [1, 1])
        self.assertEqual(result['metrics']['llm_calls'], 2)
        self.assertEqual(result['metrics']['input_tokens'], 2)
        resumed = result['provider_attempts'][1]
        self.assertEqual(resumed['transcript_scope'], 'invocation_delta')
        self.assertTrue(Path(resumed['transcript_file']).exists())

    def test_exhaustion_reports_error(self):
        self.write_backend(always=True)
        result = self.run_task()
        self.assertEqual(result['status'], 'nonzero_exit')
        self.assertEqual(result['provider_retry_count'], 3)
        self.assertEqual(self.sleep.call_count, 3)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            _print_task_status(result)
        self.assertIn('Provider error: high demand', output.getvalue())

    def test_nontransient_error_not_retried(self):
        self.write_backend(message='invalid API key')
        self.assertEqual(self.run_task()['status'], 'nonzero_exit')
        self.sleep.assert_not_called()

    def test_insufficient_budget_not_retried(self):
        self.exp['timeout_seconds'] = 5
        self.assertEqual(self.run_task()['status'], 'nonzero_exit')
        self.sleep.assert_not_called()

    def test_backoff_consumes_the_run_budget(self):
        with patch("agent_harness.runner.time") as clock, patch("agent_harness.run_deadline.time", clock):
            clock.monotonic.return_value = 0
            self.sleep.side_effect = lambda delay: setattr(clock.monotonic, "return_value", delay)
            result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual([a["effective_timeout_seconds"] for a in result["provider_attempts"]], [300, 285])

    def test_expired_backoff_does_not_launch_another_retry(self):
        with patch("agent_harness.runner.time") as clock, patch("agent_harness.run_deadline.time", clock):
            clock.monotonic.return_value = 0
            self.sleep.side_effect = lambda delay: setattr(clock.monotonic, "return_value", 301)
            result = self.run_task()
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["provider_retry_count"], 0)
        self.assertFalse((Path(result["run_dir"]) / "retry-1").exists())
        self.assertEqual(len(self.fixture.calls.read_text().splitlines()), 1)

    def test_can_disable_retries(self):
        self.exp['provider_retries'] = 0
        self.assertEqual(self.run_task()['status'], 'nonzero_exit')
        self.sleep.assert_not_called()

    def test_tool_activity_without_persistence_not_retried(self):
        self.write_backend(tools=True)
        self.config['agents']['test']['ephemeral'] = True
        self.assertEqual(self.run_task()['status'], 'nonzero_exit')
        self.sleep.assert_not_called()

    def test_invalid_retry_limit_rejected_before_launch(self):
        self.exp['provider_retries'] = True
        with self.assertRaisesRegex(ValueError, 'provider_retries'):
            self.run_task()
        self.assertFalse(self.fixture.calls.exists())

    def test_interrupt_during_backoff(self):
        self.sleep.side_effect = KeyboardInterrupt
        with self.assertRaises(TaskInterrupted) as caught:
            self.run_task()
        self.assertEqual(caught.exception.result['status'], 'interrupted')
        self.assertEqual(len(self.fixture.calls.read_text().splitlines()), 1)
