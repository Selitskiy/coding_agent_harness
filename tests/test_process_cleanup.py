import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.launch import build_environment
from agent_harness.processes import (ROOT_ENV, RUN_ID_ENV, Process, ProcessCleanupError, ProcessRun,
                                     _alive, _atomic_json, _process, _snapshot)
from agent_harness.project_setup import prepare_project


WORKER = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path
from agent_harness.processes import ProcessRun, track_process
root, ready, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
manager = ProcessRun(root, grace_seconds=.2, skip_cleanup=mode == 'skip', use_cgroup=False)
try:
    report = manager.start()
    agent = leaf = None
    if mode in {'tree', 'orphan'}:
        leaf_file = ready.with_suffix('.leaf')
        leaf_code = ('import os, signal, time; from pathlib import Path; '
                     'signal.signal(signal.SIGTERM, signal.SIG_IGN); '
                     f'Path({str(leaf_file)!r}).write_text(str(os.getpid())); time.sleep(120)')
        agent_code = ('import subprocess, sys, time; '
                      f'subprocess.Popen([sys.executable, "-c", {leaf_code!r}], start_new_session=True); '
                      + ('time.sleep(120)' if mode == 'tree' else ''))
        agent = subprocess.Popen([sys.executable, '-c', agent_code], start_new_session=True)
        track_process(agent)
        while not leaf_file.exists(): time.sleep(.01)
        leaf = int(leaf_file.read_text())
        if mode == 'orphan': agent.wait(timeout=5)
    ready.write_text(json.dumps(dict(pid=os.getpid(), agent=agent.pid if agent else None,
                                    leaf=leaf, run_id=manager.run_id, report=report)))
    while True: time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    manager.close()
'''

CLEANUP = r'''
import json, sys
from pathlib import Path
from agent_harness.processes import ProcessRun
with ProcessRun(Path(sys.argv[1]), grace_seconds=.2, use_cgroup=False) as manager:
    print(json.dumps(manager.report), flush=True)
'''


@unittest.skipUnless(sys.platform == 'linux', 'integration tests use procfs')
class ProcessCleanupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.children = []
        self.descendants = []
        self.addCleanup(self.stop_children)

    def stop_children(self):
        for child in self.children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        for pid in self.descendants:
            process = _process(pid)
            if _alive(process):
                os.kill(pid, signal.SIGKILL)

    def worker(self, mode='idle', *, name='worker'):
        ready = self.root / (name + '.json')
        child = subprocess.Popen([sys.executable, '-c', WORKER, str(self.root), str(ready), mode],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.children.append(child)
        deadline = time.monotonic() + 10
        while not ready.exists():
            if child.poll() is not None:
                self.fail(f'Worker exited before readiness: {child.returncode}')
            if time.monotonic() > deadline:
                self.fail('Worker did not become ready')
            time.sleep(.01)
        value = json.loads(ready.read_text())
        self.descendants.extend(pid for pid in (value['agent'], value['leaf']) if pid)
        return child, value

    def cleanup(self):
        result = subprocess.run([sys.executable, '-c', CLEANUP, str(self.root)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def assert_stopped(self, pid):
        self.assertFalse(_alive(_process(pid)), f'Process {pid} survived cleanup')

    def record_for(self, process, **extra):
        scope = ProcessRun(self.root, use_cgroup=False)
        scope._ensure_directory()
        record = dict(schema_version=1, root=str(scope.root), uid=scope.uid, boot=scope.boot,
                      run_id=scope.run_id, owner=process.identity(), processes=[], groups=[], cgroup=None)
        record.update(extra)
        _atomic_json(scope.path, record)
        return scope, record

    def test_replaces_live_harness_agent_and_detached_sigterm_ignoring_leaf(self):
        worker, state = self.worker('tree')
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
        self.children.append(unrelated)
        report = self.cleanup()
        worker.wait(timeout=5)
        for pid in (state['pid'], state['agent'], state['leaf']):
            self.assert_stopped(pid)
            self.assertIn(pid, report['candidate_pids'])
        self.assertIn(state['leaf'], report['killed_pids'])
        self.assertIsNone(unrelated.poll())
        self.assertEqual(report['status'], 'completed')
        saved = json.loads((self.root / '.agent-harness/processes/last-cleanup.json').read_text())
        self.assertEqual(saved['killed_pids'], report['killed_pids'])

    def test_finds_orphan_after_harness_crash_and_agent_exit(self):
        worker, state = self.worker('orphan')
        worker.kill()
        worker.wait(timeout=5)
        self.assert_stopped(state['agent'])
        report = self.cleanup()
        self.assertIn(state['leaf'], report['candidate_pids'])
        self.assert_stopped(state['leaf'])

    def test_graceful_harness_shutdown_does_not_need_sigkill(self):
        worker, state = self.worker()
        report = self.cleanup()
        self.assertEqual(worker.wait(timeout=5), 0)
        self.assertIn(state['pid'], report['terminated_pids'])
        self.assertEqual(report['killed_pids'], [])

    def test_skip_keeps_previous_run_but_both_are_tracked_for_next_start(self):
        first, first_state = self.worker()
        second, second_state = self.worker('skip', name='second')
        self.assertIsNone(first.poll())
        self.assertEqual(second_state['report']['status'], 'skipped')
        report = self.cleanup()
        self.assertTrue({first_state['pid'], second_state['pid']} <= set(report['terminated_pids']))
        first.wait(timeout=5)
        second.wait(timeout=5)

    def test_preview_finds_candidates_without_writes_or_signals(self):
        worker, state = self.worker()
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch('agent_harness.processes.os.kill') as kill:
            preview = ProcessRun(self.root, use_cgroup=False).preview()
        self.assertIn(state['pid'], preview['candidate_pids'])
        self.assertEqual(preview['status'], 'planned')
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        self.assertIsNone(worker.poll())
        kill.assert_not_called()

    def test_empty_preview_does_not_create_state_directory(self):
        preview = ProcessRun(self.root, use_cgroup=False).preview()
        self.assertEqual(preview['candidate_pids'], [])
        self.assertFalse((self.root / '.agent-harness').exists())

    def test_reused_pid_and_previous_boot_are_not_signalled(self):
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
        self.children.append(unrelated)
        process = _process(unrelated.pid)
        self.record_for(process, owner=dict(pid=process.pid, started=process.started + '-reused'))
        self.record_for(process, boot='previous-boot')
        report = self.cleanup()
        self.assertEqual(report['terminated_pids'], [])
        self.assertIsNone(unrelated.poll())

    def test_same_run_marker_in_another_checkout_is_not_owned(self):
        # No matching owner; only a marker could establish ownership here.
        _, record = self.record_for(_process(os.getpid()), owner=None)
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],
                                     env={**os.environ, RUN_ID_ENV: record['run_id'],
                                          ROOT_ENV: str(self.root / 'other-checkout')})
        self.children.append(unrelated)
        report = self.cleanup()
        self.assertEqual(report['candidate_pids'], [])
        self.assertIsNone(unrelated.poll())

    def test_protects_ancestors_before_signalling_any_candidates(self):
        self.record_for(_process(os.getpid()))
        result = subprocess.run([sys.executable, '-c', CLEANUP, str(self.root)],
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('ancestors', result.stderr)

    def test_live_legacy_harness_is_discovered_by_exact_script_path(self):
        package = self.root / 'agent_harness'
        package.mkdir()
        ready = self.root / 'legacy.pid'
        script = package / 'cli.py'
        script.write_text(f'''import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True)
Path({str(ready)!r}).write_text(str(child.pid))
time.sleep(120)
''')
        legacy = subprocess.Popen([sys.executable, str(script)], cwd='/tmp')
        self.children.append(legacy)
        deadline = time.monotonic() + 5
        while not ready.exists():
            if time.monotonic() > deadline:
                self.fail('Legacy harness did not become ready')
            time.sleep(.01)
        child_pid = int(ready.read_text())
        self.descendants.append(child_pid)
        # Merely mentioning the harness path as an argument is not ownership.
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', str(script)])
        self.children.append(unrelated)
        report = self.cleanup()
        self.assertIn(legacy.pid, report['candidate_pids'])
        self.assert_stopped(child_pid)
        legacy.wait(timeout=5)
        self.assertIsNone(unrelated.poll())

    def test_permission_failure_is_recorded_and_prevents_new_registration(self):
        worker, state = self.worker()
        manager = ProcessRun(self.root, use_cgroup=False)
        with patch.object(manager, '_signal', side_effect=PermissionError('denied')):
            with self.assertRaisesRegex(ProcessCleanupError, 'denied'):
                manager.start()
        self.assertFalse(manager.path.exists())
        report = json.loads((manager.directory / 'last-cleanup.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertIsNone(worker.poll())

    def test_simultaneous_startups_leave_one_owner_and_can_be_cleaned(self):
        # Hold the lock until both processes have been launched, making them
        # contend for the same startup transaction.
        manager = ProcessRun(self.root, use_cgroup=False)
        manager._ensure_directory()
        processes = []
        with manager._lock():
            for name in ('first', 'second'):
                ready = self.root / (name + '.json')
                child = subprocess.Popen([sys.executable, '-c', WORKER, str(self.root), str(ready), 'idle'],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.children.append(child)
                processes.append(child)
        deadline = time.monotonic() + 10
        while sum(child.poll() is None for child in processes) != 1:
            if time.monotonic() > deadline:
                self.fail('Concurrent startups did not resolve to one owner')
            time.sleep(.02)
        report = self.cleanup()
        self.assertEqual(len(report['terminated_pids']), 1)
        for child in processes:
            child.wait(timeout=5)

    def test_ownership_cannot_be_overridden_by_agent_environment(self):
        manager = ProcessRun(self.root, skip_cleanup=True, use_cgroup=False)
        with manager:
            environment, overrides, _ = build_environment(
                {RUN_ID_ENV: 'wrong', ROOT_ENV: '/wrong'}, {})
            self.assertEqual(environment[RUN_ID_ENV], manager.run_id)
            self.assertEqual(overrides[ROOT_ENV], str(self.root))
        self.assertNotEqual(os.environ.get(RUN_ID_ENV), manager.run_id)
        self.assertIsNone(json.loads(manager.path.read_text())['owner'])

    def test_corrupted_manifest_prevents_cleanup_and_records_failure(self):
        manager, _ = self.record_for(_process(os.getpid()), owner=None)
        manager.path.write_text('{invalid json')
        with patch.object(manager, '_signal') as send:
            with self.assertRaisesRegex(ProcessCleanupError, 'manifest'):
                manager.start()
        send.assert_not_called()
        report = json.loads((manager.directory / 'last-cleanup.json').read_text())
        self.assertEqual(report['status'], 'failed')


class CliProcessCleanupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prompt = self.root / 'prompt.txt'
        self.prompt.write_text('Run task')
        self.config = self.root / 'experiments.json'
        self.config.write_text(json.dumps({
            'defaults': {'cwd': str(self.root), 'results_dir': str(self.root / 'results')},
            'agents': {'generic': {'kind': 'generic', 'command': [sys.executable, '-c', "print('DONE')"]}},
            'experiments': [{'name': 'task', 'agent': 'generic', 'prompt_file': str(self.prompt)}],
        }))
        self.managers = []

        def make_manager(root, **kwargs):
            manager = ProcessRun(self.root, use_cgroup=False, **kwargs)
            self.managers.append(manager)
            return manager

        manager_patch = patch('agent_harness.cli.ProcessRun', side_effect=make_manager)
        manager_patch.start()
        self.addCleanup(manager_patch.stop)

    def test_cleanup_before_each_repeat_and_experiment_is_saved_in_metadata(self):
        config = json.loads(self.config.read_text())
        config['experiments'].append(dict(config['experiments'][0], name='other'))
        self.config.write_text(json.dumps(config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(['-c', str(self.config), '--repeat', '2'])
        self.assertEqual(status, 0)
        self.assertIn('task: starting run 2/2', output.getvalue())
        results = [json.loads(path.read_text()) for path in (self.root / 'results').glob('*/metadata.json')]
        by_id = {result['harness_run_id']: result for result in results}
        self.assertEqual(len(by_id), 4)
        self.assertEqual(len(self.managers), 4)
        previous = []
        for manager in self.managers:
            metadata = by_id[manager.run_id]
            report = metadata['startup_process_cleanup']
            self.assertEqual(report['status'], 'completed')
            self.assertEqual(report['mode'], 'before_each_run')
            self.assertEqual(report['previous_runs'], previous)
            self.assertFalse(manager.started)
            previous = [manager.run_id]
            self.assertEqual(metadata['metrics']['files_modified'], 0)
            self.assertEqual(metadata['metrics']['files_created'], 0)

    def test_modes_and_overrides_apply_to_the_full_schedule(self):
        config = json.loads(self.config.read_text())
        config['defaults']['process_cleanup'] = 'startup_only'
        task = config['experiments'][0]
        config['experiments'] = [dict(task, repeat=2), dict(task, name='off', process_cleanup='disabled'),
                                 dict(task, name='on', process_cleanup='before_each_run'), task]
        self.config.write_text(json.dumps(config))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['-c', str(self.config)]), 0)
        self.assertEqual([m.report['status'] for m in self.managers],
                         ['completed', 'skipped', 'skipped', 'completed', 'skipped'])
        self.assertEqual(set(self.managers[3].report['previous_runs']),
                         {m.run_id for m in self.managers[:3]})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['-c', str(self.config), '--skip-process-cleanup']), 0)
        self.assertEqual([m.report['status'] for m in self.managers[5:]], ['skipped'] * 5)

    @unittest.skipUnless(sys.platform == 'linux', 'detached process tracking uses procfs')
    def test_leftover_is_killed_before_second_sandbox_reset(self):
        archive = self.root / 'initial.tar'
        with tarfile.open(archive, 'w') as stream:
            stream.add(self.prompt, arcname='project/seed.txt')
        config = json.loads(self.config.read_text())
        config['experiments'][0].update(repeat=2, initial_project_tarball=str(archive),
                                        sandbox_dir=str(self.root / 'sandbox'))
        self.config.write_text(json.dumps(config))

        def background_job():
            script = ('import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
                      'print("ready", flush=True); time.sleep(60)')
            job = subprocess.Popen([sys.executable, '-c', script], start_new_session=True,
                                   stdout=subprocess.PIPE, text=True)
            self.addCleanup(job.wait, timeout=5)
            self.addCleanup(job.kill)
            with job.stdout:
                self.assertEqual(job.stdout.readline().strip(), 'ready')
            return job

        unrelated = background_job()
        leftover = None
        before_reset = []

        def restore(*args, **kwargs):
            nonlocal leftover
            if leftover is not None:
                before_reset.append(leftover.poll())
            result = prepare_project(*args, **kwargs)
            if leftover is None:
                # Detached, unregistered helper with only the first run's environment markers.
                leftover = background_job()
            return result

        with patch('agent_harness.runner.prepare_project', side_effect=restore), \
                contextlib.redirect_stdout(io.StringIO()):
            status = main(['-c', str(self.config), '--process-cleanup-grace-seconds', '0.1'])
        self.assertEqual(status, 0)
        self.assertEqual(before_reset, [-signal.SIGKILL])
        self.assertIsNone(unrelated.poll())
        reports = [json.loads(path.read_text()) for path in (self.root / 'results').glob('*/metadata.json')]
        second = next(r for r in reports if r['harness_run_id'] == self.managers[1].run_id)
        self.assertEqual(second['startup_process_cleanup']['terminated_pids'], [leftover.pid])
        self.assertEqual(second['startup_process_cleanup']['killed_pids'], [leftover.pid])
        self.assertIn('SIGTERM=1, SIGKILL=1', Path(second['terminal_summary_file']).read_text())

    def test_failed_second_cleanup_stops_remaining_runs(self):
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(ProcessRun, '_cleanup', side_effect=[
                {'status': 'completed'}, ProcessCleanupError('survivors')]), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = main(['-c', str(self.config), '--repeat', '3'])
        self.assertEqual(status, 2)
        self.assertIn('survivors', errors.getvalue())
        self.assertEqual(len(self.managers), 2)
        self.assertEqual(len(list((self.root / 'results').glob('*/metadata.json'))), 1)

    def test_invalid_cleanup_mode_stops_before_any_runs(self):
        for scope in ('defaults', 'experiment'):
            for value in (None, False, 'once', {}):
                with self.subTest(scope=scope, value=value):
                    config = json.loads(self.config.read_text())
                    config['experiments'].append(dict(config['experiments'][0], name='second'))
                    target = config['defaults'] if scope == 'defaults' else config['experiments'][-1]
                    target['process_cleanup'] = value
                    invalid = self.root / 'invalid.json'
                    invalid.write_text(json.dumps(config))
                    errors = io.StringIO()
                    with contextlib.redirect_stderr(errors):
                        self.assertEqual(main(['-c', str(invalid)]), 2)
                    self.assertIn('process_cleanup', errors.getvalue())
                    self.assertEqual(self.managers, [])

    def test_validator_inherits_and_reports_the_protected_ownership_markers(self):
        config = json.loads(self.config.read_text())
        config['experiments'][0]['validation'] = {
            'command': [sys.executable, '-c',
                        f'import os,json; print(json.dumps(os.environ[{RUN_ID_ENV!r}]))'],
            'env': {RUN_ID_ENV: 'wrong', ROOT_ENV: '/wrong'},
        }
        self.config.write_text(json.dumps(config))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['-c', str(self.config)]), 0)
        metadata = json.loads(next((self.root / 'results').glob('*/metadata.json')).read_text())
        validation = metadata['validation']
        self.assertEqual(validation['environment_overrides'][RUN_ID_ENV], self.managers[0].run_id)
        self.assertEqual(json.loads(Path(validation['stdout_file']).read_text()), self.managers[0].run_id)

    def test_list_skips_process_inspection_and_dry_run_only_previews(self):
        with patch.object(ProcessRun, 'start') as start, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['-c', str(self.config), '--list']), 0)
        start.assert_not_called()
        output = io.StringIO()
        before = set(self.root.rglob('*'))
        with patch.object(ProcessRun, 'start') as start, contextlib.redirect_stdout(output):
            self.assertEqual(main(['-c', str(self.config), '--dry-run']), 0)
        start.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())['startup_process_cleanup']['status'], 'planned')
        self.assertEqual(set(self.root.rglob('*')), before)

    def test_cleanup_failure_does_not_launch_experiment(self):
        with patch.object(ProcessRun, 'start', side_effect=ProcessCleanupError('survivors')), \
                patch('agent_harness.cli.execute') as execute, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['-c', str(self.config)]), 2)
        execute.assert_not_called()

    def test_invalid_grace_is_rejected_before_process_inspection(self):
        for value in ('-1', 'nan', 'inf'):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), \
                    patch.object(ProcessRun, 'start') as start:
                with self.assertRaises(SystemExit):
                    main(['-c', str(self.config), '--process-cleanup-grace-seconds', value])
                start.assert_not_called()


class ProcessBackendTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_macos_snapshot_parses_start_identity_and_zombies(self):
        output = (' 21 1 21 501 Mon Nov 30 12:34:56 2026 Ss\n'
                  ' 22 21 21 501 Mon Nov 30 12:34:57 2026 Z\n')
        with patch('agent_harness.processes.sys.platform', 'darwin'), \
                patch('agent_harness.processes.subprocess.run',
                      return_value=subprocess.CompletedProcess([], 0, stdout=output)):
            snapshot = _snapshot()
        self.assertEqual(snapshot[21].started, 'Mon Nov 30 12:34:56 2026')
        self.assertTrue(_alive(snapshot[21]))
        self.assertFalse(_alive(snapshot[22]))

    def test_inaccessible_recorded_process_prevents_cleanup_success(self):
        manager = ProcessRun(self.root)
        manager._ensure_directory()
        record = dict(run_id=manager.run_id, processes=[dict(pid=12345, started='1')],
                      groups=[], owner=None)
        with patch.object(manager, '_records', return_value=[record]), \
                patch.object(manager, '_legacy_records', return_value=[]), \
                patch('agent_harness.processes._snapshot', return_value={}), \
                patch('agent_harness.processes._process', side_effect=PermissionError('hidden owned process')):
            with self.assertRaisesRegex(ProcessCleanupError, 'hidden owned process'):
                manager._cleanup()
        self.assertEqual(manager.report['status'], 'failed')

    def test_cgroup_is_persisted_before_harness_enters_it(self):
        manager = ProcessRun(self.root)
        manager.record = {'cgroup': None}
        membership = self.root / 'membership'
        membership.write_text('0::/delegated\n')
        cgroup_root = self.root / 'cgroup'
        parent = cgroup_root / 'delegated'
        parent.mkdir(parents=True)
        child = parent / manager._cgroup_name(manager.run_id)

        def mapped_path(value):
            if value == '/proc/self/cgroup':
                return membership
            if value == '/sys/fs/cgroup':
                return cgroup_root
            return Path(value)

        def saved():
            self.assertEqual(manager.record['cgroup'], str(child))
            self.assertFalse((child / 'cgroup.procs').exists())

        with patch('agent_harness.processes.Path', side_effect=mapped_path), \
                patch.object(manager, '_save', side_effect=saved) as save:
            manager._try_cgroup()
        save.assert_called_once()
        self.assertEqual((child / 'cgroup.procs').read_text(), str(os.getpid()))
        self.assertEqual(manager.report['coverage'], 'cgroup')

    def test_unavailable_cgroup_delegation_uses_reported_fallback(self):
        manager = ProcessRun(self.root)
        with patch('agent_harness.processes.os.access', return_value=False):
            manager._try_cgroup()
        self.assertEqual(manager.report['coverage'], 'process_groups_and_inherited_environment')
        self.assertIn('escape tracking', manager.report['coverage_note'])

    def test_cgroup_membership_includes_nested_detached_processes(self):
        manager = ProcessRun(self.root)
        cgroup = self.root / 'cgroup'
        nested = cgroup / 'nested'
        nested.mkdir(parents=True)
        (cgroup / 'cgroup.procs').write_text('12345\n')
        (nested / 'cgroup.procs').write_text('12346\n')
        processes = {pid: Process(pid, 1, pid, os.getuid(), str(pid), 'S')
                     for pid in (12345, 12346)}
        record = dict(run_id=manager.run_id, processes=[], groups=[], owner=None)
        with patch.object(manager, '_cgroup', return_value=cgroup), \
                patch('agent_harness.processes.sys.platform', 'darwin'):
            self.assertEqual(manager._collect([record], processes, {}), processes)

    def test_forced_cleanup_uses_atomic_cgroup_kill(self):
        manager = ProcessRun(self.root, grace_seconds=0)
        manager._ensure_directory()
        cgroup = self.root / 'cgroup'
        cgroup.mkdir()
        record = dict(run_id=manager.run_id, processes=[], groups=[], owner=None)
        process = Process(12345, 1, 12345, os.getuid(), '12345', 'S')
        with patch.object(manager, '_records', return_value=[record]), \
                patch.object(manager, '_legacy_records', return_value=[]), \
                patch.object(manager, '_cgroup', return_value=cgroup), \
                patch.object(manager, '_remove_cgroup'), \
                patch.object(manager, '_signal') as send, \
                patch.object(manager, '_collect', side_effect=[{12345: process}, {12345: process}, {}]):
            report = manager._cleanup()
        self.assertEqual([call.args[1] for call in send.call_args_list], [signal.SIGTERM, signal.SIGKILL])
        self.assertEqual((cgroup / 'cgroup.kill').read_text(), '1')
        self.assertEqual(report['killed_pids'], [12345])


if __name__ == '__main__':
    unittest.main()
