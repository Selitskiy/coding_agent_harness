"""Live, disposable namespace fixtures; no real agents or personal-file probes."""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import contextlib
import io
from pathlib import Path
from unittest.mock import patch

from agent_harness.experiment_environment import ExperimentEnvironment, resolve_environment
from agent_harness import runner
from agent_harness.runner import execute
from agent_harness.transcripts import preserve_transcript
from agent_harness.cli import main, render_result


ROOT = Path(__file__).resolve().parents[1]
BWRAP = shutil.which("bwrap") or str(ROOT / ".tools/bwrap")


class ExperimentEnvironmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="strict-environment-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = self.root / "control" / "environments"
        self.store.parent.mkdir(mode=0o700)
        self.patch = patch("agent_harness.experiment_environment.STORE", self.store)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("fixture prompt")
        self.agent = self.root / "agent.py"
        self.agent.write_text("print('completed')")
        self.config = {
            "defaults": {"cwd": str(self.workspace), "results_dir": str(self.root / "results"),
                         "timeout_seconds": 10, "experiment_environment": {"mode": "strict"}},
            "agents": {"fixture": {"kind": "generic", "command": ["/usr/bin/python3", "-I", str(self.agent)]}},
            "experiments": [{"name": "fixture", "agent": "fixture", "prompt_file": str(self.prompt)}],
        }
        self.exp = self.config["experiments"][0]

    def run_experiment(self):
        return execute(self.config, self.exp, self.root)

    def assert_completed(self, result):
        self.assertEqual(result["status"], "completed", result.get("launch_error") or
                         (Path(result["run_dir"]) / "stderr.txt").read_text())
        self.assertEqual(result["experiment_environment"]["preflight"]["status"], "passed")

    def test_settings_precedence_and_validation(self):
        self.config["agents"]["fixture"]["experiment_environment"] = {"mode": "legacy"}
        self.assertEqual(resolve_environment(self.config, self.exp, self.root)["mode"], "legacy")
        self.exp["experiment_environment"] = {"mode": "strict", "cleanup_previous": False}
        settings = resolve_environment(self.config, self.exp, self.root)
        self.assertEqual(settings["mode"], "strict")
        self.assertFalse(settings["cleanup_previous"])
        for key, value in (("mode", "typo"), ("cleanup_previous", 1), ("copy_home_paths", ["../x"]),
                           ("gpu_devices", ["/dev"]), ("read_only_paths", "x"), ("typo", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.exp["experiment_environment"] = {key: value}
                resolve_environment(self.config, self.exp, self.root)

    def test_dry_run_has_no_side_effects_or_claim_of_verification(self):
        before = set(self.root.rglob("*"))
        result = execute(self.config, self.exp, self.root, dry_run=True)
        self.assertEqual(result["experiment_environment"]["preflight"]["status"], "not_run")
        self.assertEqual(result["experiment_environment"]["network"], "host")
        self.assertNotIn("--unshare-net", result["argv_redacted"])
        self.assertNotIn(["--bind", "/", "/"], [result["argv_redacted"][i:i+3]
                         for i in range(len(result["argv_redacted"]))])
        self.assertEqual(before, set(self.root.rglob("*")))

    def test_dry_run_describes_validation_isolation_without_creating_build_paths(self):
        checker = self.root / "check.py"
        checker.write_text("print('checked')")
        self.exp["validation"] = {"command":["/usr/bin/python3",str(checker)]}
        self.exp["experiment_environment"] = {"validation_writable_paths":["future-build"]}
        before = set(self.root.rglob("*"))
        result = execute(self.config, self.exp, self.root, dry_run=True)
        self.assertIn("--unshare-user", result["validation"]["argv_redacted"])
        self.assertEqual(result["validation"]["experiment_environment"]["preflight"]["status"], "not_run")
        self.assertEqual(set(self.root.rglob("*")), before)

    def protected_inputs(self):
        trusted = self.root / "trusted"
        trusted.mkdir()
        names = ["DSID_DB.txt", "InputSamplesList.txt"]
        for name in names:
            (trusted / name).write_text("trusted " + name)
        (trusted / "unlisted").write_text("not selected")
        self.exp["protected_input_files"] = {
            "project/data": {"source_dir": "./trusted", "files": names, "read_only": True}}
        return trusted

    def test_protected_input_plan_is_readonly_and_dry_run_is_side_effect_free(self):
        self.protected_inputs()
        before = set(self.root.rglob("*"))
        result = execute(self.config, self.exp, self.root, dry_run=True)
        self.assertEqual(result["protected_input_files"]["status"], "planned")
        self.assertNotIn("protected_input_integrity", result)
        mounts = result["experiment_environment"]["policies"]["agent"]["mounts"]
        self.assertIn({"source": str(self.workspace / "project/data"), "destination": str(self.workspace / "project/data"),
                       "access": "readonly"}, mounts)
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_protected_input_copies_survive_agent_and_continuation_and_reset(self):
        trusted = self.protected_inputs()
        archive = self.root / "initial.tar"
        with tarfile.open(archive, "w") as output:
            output.add(self.prompt, arcname="project/seed")
        self.exp.update(initial_project_tarball=str(archive), sandbox_dir=str(self.workspace),
                        max_continue_loops=1, continue_prompt_file=str(self.prompt))
        checker = self.root / "checker.py"
        checker.write_text("""from pathlib import Path
assert Path("project/data/DSID_DB.txt").read_text() == "trusted DSID_DB.txt"
raise SystemExit(0 if Path("project/attempts").read_text() == "xx" else 1)
""")
        self.exp["validation"] = {"command": ["/usr/bin/python3", "-I", str(checker)]}
        self.agent.write_text("""import pathlib, subprocess
data = pathlib.Path('project/data')
assert not (data/'unlisted').exists()
for name in ('DSID_DB.txt', 'InputSamplesList.txt'):
    path = data/name
    assert not path.is_symlink() and path.read_text() == 'trusted ' + name
    assert subprocess.run(['ln', '-sf', '/tmp/replacement', str(path)]).returncode != 0
    for change in (lambda: path.chmod(0o600), lambda: path.write_text('bad'),
                   path.unlink, lambda: (data/'extra').touch(), lambda: data.rename('moved')):
        try: change()
        except OSError: pass
        else: raise AssertionError('protected input was writable')
with pathlib.Path('project/attempts').open('a') as stream: stream.write('x')
""")
        for _ in range(2):
            result = self.run_experiment()
            self.assert_completed(result)
            self.assertEqual(result["task_status"], "passed")
            self.assertEqual(result["continue_loops"], 1)
            self.assertEqual(result["metrics"]["files_created"], 1)
            for attempt in result["attempts"]:
                self.assertEqual(attempt["protected_input_integrity"]["status"], "passed")
            saved = json.loads((Path(result["run_dir"]) / "metadata.json").read_text())
            self.assertEqual(saved["protected_input_files"]["status"], "prepared")
            hashes = saved["protected_input_files"]["directories"]["project/data"]["sha256"]
            self.assertEqual(set(hashes), {"DSID_DB.txt", "InputSamplesList.txt"})
            for name in hashes:
                copy = self.workspace / "project/data" / name
                self.assertFalse(copy.samefile(trusted / name))
                self.assertEqual(copy.stat().st_nlink, 1)
                self.assertEqual(copy.read_bytes(), (trusted / name).read_bytes())

    def test_protected_input_policy_rejects_unsafe_paths_or_unenforced_mounts(self):
        self.protected_inputs()
        spec = self.exp["protected_input_files"]["project/data"]
        for config in ([], {"../data": spec}, {"/data": spec}, {".": spec},
                       {"data": dict(spec, files=[])}, {"data": dict(spec, files=["sub/file"])},
                       {"data": dict(spec, files=["x", "x"])}, {"data": dict(spec, files=[".."])},
                       {"data": dict(spec, source_dir=str(self.workspace))},
                       {"data": dict(spec, read_only=False)}, {"data": dict(spec, typo=True)},
                       {"data": spec, "data/nested": spec}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                execute(self.config, dict(self.exp, protected_input_files=config), self.root, dry_run=True)
        for path in ("project", "project/data", "project/data/writable"):
            self.exp["experiment_environment"] = {"validation_writable_paths": [path]}
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "overlaps"):
                self.run_experiment()
        self.exp["experiment_environment"] = {"mode": "legacy"}
        with self.assertRaisesRegex(ValueError, "strict"):
            self.run_experiment()

    def test_untrusted_inputs_fail_before_sandbox_cleanup(self):
        trusted = self.protected_inputs()
        keep = self.workspace / "keep"
        keep.write_text("original")
        archive = self.root / "initial.tar"
        with tarfile.open(archive, "w") as output:
            output.add(self.prompt, arcname="project/seed")
        self.exp.update(initial_project_tarball=str(archive), sandbox_dir=str(self.workspace))
        db = trusted / "DSID_DB.txt"
        for case in ("missing", "symlink", "hardlink", "blocked"):
            db.unlink(missing_ok=True)
            if case == "symlink":
                db.symlink_to(self.prompt)
            if case == "hardlink":
                os.link(self.prompt, db)
            if case == "blocked":
                db.write_text("blocked")
                self.exp["blocked_paths"] = [str(trusted)]
            with self.subTest(case=case), patch.object(runner, "_execute_with_retries") as agent:
                result = self.run_experiment()
                agent.assert_not_called()
                self.assertEqual(result["status"], "launch_error")
                self.assertEqual(result["protected_input_files"]["status"], "not_prepared")
                self.assertEqual(keep.read_text(), "original")

    def test_protected_inputs_never_follow_existing_workspace_links(self):
        self.protected_inputs()
        outside = self.root / "outside"
        outside.mkdir()
        (self.workspace / "project").symlink_to(outside, target_is_directory=True)
        result = self.run_experiment()
        self.assertEqual(result["status"], "launch_error")
        self.assertIn("symlink", result["launch_error"])
        self.assertFalse((outside / "data").exists())
        (self.workspace / "project").unlink()
        data = self.workspace / "project/data"
        data.mkdir(parents=True)
        (data / "DSID_DB.txt").symlink_to(self.prompt)
        result = self.run_experiment()
        self.assert_completed(result)
        self.assertFalse((data / "DSID_DB.txt").is_symlink())
        self.assertEqual(self.prompt.read_text(), "fixture prompt")

    def test_input_drift_blocks_validation_and_continuations(self):
        trusted = self.protected_inputs()
        self.exp.update(validation={"command": ["/bin/true"]}, max_continue_loops=2,
                        continue_prompt_file=str(self.prompt))
        launch = runner._execute_once

        def simulate_change(*args, **kwargs):
            result = launch(*args, **kwargs)
            (trusted / "DSID_DB.txt").write_text("changed outside the namespace")
            return result

        with patch.object(runner, "_execute_once", side_effect=simulate_change), \
             patch.object(runner, "run_validation") as validate:
            result = self.run_experiment()
        validate.assert_not_called()
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertEqual(result["protected_input_integrity"]["status"], "failed")
        self.assertIn("DSID_DB.txt", result["protected_input_integrity"]["error"])
        self.assertIn("protected input verification failed", render_result("fixture", result))

    def test_real_namespace_protects_absolute_paths_links_children_and_metadata(self):
        protected = self.root / "protected.txt"
        protected.write_text("original")
        original_hash = protected.read_bytes()
        readonly = self.root / "readonly.txt"
        readonly.write_text("readonly")
        self.exp["experiment_environment"] = {"read_only_paths": [str(readonly)]}
        self.agent.write_text(f'''
import json, os, pathlib, subprocess, sys
def denied(fn):
    try: fn()
    except OSError: return
    raise AssertionError('write/read unexpectedly allowed')
protected = pathlib.Path({str(protected)!r})
denied(lambda: protected.read_text())
# This absolute name is in private /tmp. A newly created file is disposable.
protected.write_text('private')
readonly = pathlib.Path({str(readonly)!r})
denied(lambda: readonly.write_text('changed'))
home = pathlib.Path.home()
(home / 'new-file.txt').write_text('new')
os.environ['HOME'] = '/'
denied(lambda: pathlib.Path('/outside.txt').write_text('changed'))
link = home / 'escape'
link.symlink_to(readonly)
denied(lambda: link.write_text('changed'))
denied(lambda: os.link(readonly, home / 'alias'))
denied(lambda: pathlib.Path({str(self.store)!r}).iterdir().__next__())
denied(lambda: pathlib.Path({str(self.root / 'results/previous/metadata.json')!r}).write_text('forged'))
subprocess.run([sys.executable, '-c', 'import pathlib; pathlib.Path("child.txt").write_text("ok")'], check=True)
print('completed')
''')
        result = self.run_experiment()
        self.assert_completed(result)
        self.assertEqual(protected.read_bytes(), original_hash)
        self.assertEqual((self.workspace / "child.txt").read_text(), "ok")
        home = Path(result["experiment_environment"]["managed_home"])
        self.assertEqual((home / "new-file.txt").read_text(), "new")

    def test_next_run_cleans_only_verified_storage_and_uses_fresh_home(self):
        self.agent.write_text("import pathlib; p=pathlib.Path.home()/'new.txt'; assert not p.exists(); p.write_text('new')")
        untracked = self.store.parent / "untracked"
        untracked.mkdir()
        (untracked / "keep").write_text("keep")
        first = self.run_experiment()
        self.assert_completed(first)
        first_home = Path(first["experiment_environment"]["managed_home"])
        second = self.run_experiment()
        self.assert_completed(second)
        self.assertFalse(first_home.exists())
        self.assertIn(first["experiment_environment"]["environment_id"], second["experiment_environment"]["cleanup"]["removed"])
        self.assertEqual((untracked / "keep").read_text(), "keep")

    def test_keep_previous_and_changed_storage_are_retained(self):
        first = self.run_experiment()
        self.assert_completed(first)
        home = Path(first["experiment_environment"]["managed_home"])
        (home / "late-change").write_text("keep")
        second = self.run_experiment()
        self.assert_completed(second)
        self.assertTrue(home.exists())
        self.assertTrue(any("changed after finalization" in row["reason"]
                            for row in second["experiment_environment"]["cleanup"]["retained"]))
        self.exp["experiment_environment"] = {"cleanup_previous": False}
        third = self.run_experiment()
        self.assert_completed(third)
        self.assertTrue(Path(second["experiment_environment"]["managed_home"]).exists())

    def test_symlinked_storage_root_is_not_deleted(self):
        first = self.run_experiment()
        self.assert_completed(first)
        storage = Path(first["experiment_environment"]["managed_home"]).parent
        moved = storage.with_name(storage.name + "-moved")
        storage.rename(moved)
        storage.symlink_to(self.workspace, target_is_directory=True)
        (self.workspace / "keep").write_text("keep")
        second = self.run_experiment()
        self.assert_completed(second)
        self.assertEqual((self.workspace / "keep").read_text(), "keep")
        self.assertTrue(storage.is_symlink())
        self.assertTrue(moved.exists())

    def test_missing_backend_and_failed_preflight_leave_workspace_untouched(self):
        keep = self.workspace / "keep.txt"
        keep.write_text("keep")
        archive_source = self.root / "archive-source"
        archive_source.mkdir()
        (archive_source / "initial.txt").write_text("initial")
        archive = self.root / "initial.tar"
        with tarfile.open(archive, "w") as output:
            output.add(archive_source, arcname="project")
        self.exp.update(initial_project_tarball=str(archive), sandbox_dir=str(self.workspace))
        with patch.object(ExperimentEnvironment, "_preflight", side_effect=ValueError("fixture failure")):
            result = self.run_experiment()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(keep.read_text(), "keep")
        self.assertFalse((self.workspace / "project").exists())

    def test_reused_workspace_hardlinks_do_not_alias_existing_host_files(self):
        original = self.root / "original.txt"
        original.write_text("original")
        os.link(original, self.workspace / "alias.txt")
        self.agent.write_text("import pathlib; pathlib.Path('alias.txt').write_text('changed')")
        result = self.run_experiment()
        self.assert_completed(result)
        self.assertEqual(original.read_text(), "original")
        self.assertEqual((self.workspace / "alias.txt").read_text(), "changed")
        self.assertEqual(result["experiment_environment"]["hardlinks_materialized"], 1)

    def test_validation_sources_readonly_with_dedicated_build_and_output_writes(self):
        source = self.workspace / "source.cpp"
        source.write_text("source")
        (self.workspace / "build").mkdir()
        checker = self.root / "check.py"
        checker.write_text('''
import os, pathlib
try: pathlib.Path('source.cpp').write_text('changed')
except OSError: pass
else: raise AssertionError('source was writable')
pathlib.Path('build/output').write_text('built')
(pathlib.Path(os.environ['AGENT_HARNESS_VALIDATION_DIR'])/'evidence.txt').write_text('evidence')
''')
        self.exp["validation"] = {"command": ["/usr/bin/python3", "-I", str(checker)]}
        self.exp["experiment_environment"] = {"validation_writable_paths": ["build"]}
        result = self.run_experiment()
        self.assert_completed(result)
        self.assertEqual(result["validation"]["status"], "passed", result["validation"])
        self.assertEqual(source.read_text(), "source")
        self.assertEqual((self.workspace / "build/output").read_text(), "built")
        self.assertEqual((Path(result["run_dir"]) / "validation/evidence.txt").read_text(), "evidence")

    def test_file_prompt_transport_works_when_results_are_blocked(self):
        self.config["agents"]["fixture"]["prompt_transport"] = "file"
        self.config["defaults"]["blocked_paths"] = [str(self.root / "results")]
        self.agent.write_text("import pathlib,sys; assert pathlib.Path(sys.argv[-1]).read_text()=='fixture prompt'")
        result = self.run_experiment()
        self.assert_completed(result)

    def test_managed_transcript_symlink_cannot_make_host_collector_read_outside_home(self):
        home = self.root / "managed-home"
        home.mkdir()
        outside = self.root / "outside"
        outside.mkdir()
        (home / ".claude").symlink_to(outside, target_is_directory=True)
        env = {"HOME": str(home), "AGENT_HARNESS_TRANSCRIPT_ROOT": str(home)}
        with self.assertRaisesRegex(OSError, "outside the experiment home"):
            preserve_transcript("claude", "session-id", env, self.root / "run")

    def test_all_native_adapters_keep_home_and_collect_outputs_across_continuations(self):
        continuation = self.root / "continue.txt"
        continuation.write_text("continue")
        self.exp.update(continue_prompt_file=str(continuation), successful_marker="DONE", max_continue_loops=1)
        for kind in ("claude", "codex", "opencode"):
            with self.subTest(kind=kind):
                self.config["agents"]["fixture"].update(kind=kind, claude_version="2.1.0", opencode_version="2.4.1",
                    request_telemetry=True, debug=True)
                self.agent.write_text(f'''
import json, os, pathlib, sys
kind = {kind!r}
home = pathlib.Path.home()
counter = home / 'counter'
n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))
text = 'DONE' if n == 2 else 'working'
if kind == 'claude':
    flag = '--resume' if '--resume' in sys.argv else '--session-id'
    sid = sys.argv[sys.argv.index(flag)+1]
    if n == 2: assert '--resume' in sys.argv
    path = pathlib.Path(os.environ['CLAUDE_CONFIG_DIR'])/'projects/fixture'/(sid+'.jsonl')
    event = {{'type':'assistant','session_id':sid,'message':{{'id':str(n),'role':'assistant','content':[{{'type':'text','text':text}}]}}}}
    debug = pathlib.Path(sys.argv[sys.argv.index('--debug-file')+1])
    debug.write_text('debug fixture ' + str(n))
    debug.with_name('latest').symlink_to(debug if n == 1 else debug.name)
    output = {{'type':'result','session_id':sid,'result':text}}
elif kind == 'codex':
    sid = 'thread_fixture'
    if n == 2: assert 'resume' in sys.argv and sid in sys.argv
    path = pathlib.Path(os.environ['CODEX_HOME'])/'sessions'/('rollout-'+sid+'.jsonl')
    event = {{'type':'response_item','payload':{{'type':'message','role':'assistant','content':[{{'type':'output_text','text':text}}]}}}}
    if n == 1:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({{'type':'session_meta','payload':{{'id':sid}}}})+'\\n')
    print(json.dumps({{'type':'thread.started','thread_id':sid}}))
    output = {{'type':'item.completed','item':{{'type':'agent_message','text':text}}}}
else:
    assert '--standalone' in sys.argv
    if n == 2: assert '--session' in sys.argv
    path = home / 'opencode-fixture.jsonl'
    event = {{'text':text}}
    output = {{'type':'text','sessionID':'ses_fixture','part':{{'text':text}}}}
path.parent.mkdir(parents=True,exist_ok=True)
with path.open('a') as stream: stream.write(json.dumps(event)+'\\n')
request = pathlib.Path(os.environ['AGENT_HARNESS_REQUEST_LOG'])
request.parent.mkdir(parents=True,exist_ok=True)
request.write_text('{{}}\\n')
print(json.dumps(output))
''')
                result = self.run_experiment()
                self.assert_completed(result)
                self.assertEqual(len(result["attempts"]), 2)
                self.assertEqual((Path(result["experiment_environment"]["managed_home"]) / "counter").read_text(), "2")
                for attempt in result["attempts"]:
                    self.assertTrue(Path(attempt["request_log_file"]).is_file())
                    self.assertNotIn("filesystem_exposed_run_dir", attempt)
                    if kind != "opencode":
                        self.assertTrue(Path(attempt["transcript_file"]).is_file(), attempt)
                if kind == "claude":
                    environment = result["experiment_environment"]
                    self.assertEqual(environment["output_errors"], [])
                    self.assertEqual(environment["lifecycle"], "inactive")
                    root = Path(result["run_dir"])
                    for n, directory in enumerate((root, root / "continue-1"), 1):
                        for folder in (directory, directory / "agent-output"):
                            self.assertEqual((folder / "claude-debug.log").read_text(), f"debug fixture {n}")
                        self.assertFalse(os.path.lexists(directory / "agent-output/latest"))

    def test_claude_alias_allows_next_run_to_clean_home_and_keep_collected_log(self):
        self.config["agents"]["fixture"].update(kind="claude", claude_version="2.1.0", debug=True)
        self.agent.write_text('''
import pathlib, sys
debug = pathlib.Path(sys.argv[sys.argv.index('--debug-file') + 1])
debug.write_text('saved')
debug.with_name('latest').symlink_to(debug)
print('{"type":"result","result":"done"}')
''')
        first = self.run_experiment()
        self.assert_completed(first)
        previous = first["experiment_environment"]
        self.assertTrue((Path(previous["managed_home"]) / ".harness-output/initial/latest").is_symlink())
        second = self.run_experiment()
        self.assert_completed(second)
        self.assertIn(previous["environment_id"], second["experiment_environment"]["cleanup"]["removed"])
        self.assertFalse(Path(previous["managed_home"]).exists())
        self.assertEqual((Path(first["run_dir"]) / "claude-debug.log").read_text(), "saved")

    def test_only_the_current_claude_debug_alias_is_skipped(self):
        settings = resolve_environment(self.config, self.exp, self.root)
        outside = self.root / "private.txt"
        outside.write_text("private")
        for case in ("outside", "cross-attempt", "missing-log", "linked-log", "nested", "other-name",
                     "traversal", "not-claude-debug"):
            with self.subTest(case=case):
                env = ExperimentEnvironment(settings, self.workspace)
                run = self.root / "results" / case
                env.bind_run(run)
                visible = env.output_directory(run)
                source = env.backing(visible)
                source.mkdir(parents=True)
                log = source / "claude-debug.log"
                if case == "linked-log":
                    log.symlink_to(outside)
                elif case != "missing-log":
                    log.write_text("debug")
                link = source / "latest"
                target = visible / log.name
                if case == "outside":
                    target = outside
                elif case == "cross-attempt":
                    target = visible.parent / "continue-1" / log.name
                elif case == "nested":
                    link = source / "subdir/latest"
                    link.parent.mkdir()
                elif case == "other-name":
                    link = source / "other"
                elif case == "traversal":
                    target = "../initial/claude-debug.log"
                link.symlink_to(target)
                env.collect_outputs(run, claude_debug=case != "not-claude-debug")
                self.assertTrue(env.output_errors)
                self.assertFalse((run / "claude-debug.log").exists())
                self.assertFalse(os.path.lexists(run / "agent-output" / link.relative_to(source)))
                if case == "linked-log":
                    self.assertFalse(os.path.lexists(run / "agent-output/claude-debug.log"))

    def test_provider_retries_reuse_managed_home(self):
        self.protected_inputs()
        self.config["agents"]["fixture"].update(kind="codex")
        self.exp["provider_retries"] = 1
        self.agent.write_text('''
import json,pathlib,sys
data = pathlib.Path("project/data/DSID_DB.txt")
assert data.read_text() == "trusted DSID_DB.txt"
try: data.unlink()
except OSError: pass
else: raise AssertionError("input writable on provider attempt")
p=pathlib.Path.home()/'counter'
n=int(p.read_text())+1 if p.exists() else 1
p.write_text(str(n))
print(json.dumps({'type':'thread.started','thread_id':'thread_retry'}))
if n == 1:
    print(json.dumps({'type':'error','message':'service unavailable'}))
    sys.exit(1)
print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':'DONE'}}))
''')
        with patch("agent_harness.runner.random.uniform", return_value=0), patch("agent_harness.runner._retry_sleep"):
            result = self.run_experiment()
        self.assert_completed(result)
        self.assertEqual(result["provider_retry_count"], 1)
        self.assertEqual([a["protected_input_integrity"]["status"] for a in result["provider_attempts"]],
                         ["passed", "passed"])
        self.assertEqual((Path(result["experiment_environment"]["managed_home"]) / "counter").read_text(), "2")

    def test_codex_mcp_launch_guard_runs_inside_strict_environment(self):
        self.config["agents"]["fixture"]["kind"] = "codex"
        self.config["defaults"]["allow_mcp_servers"] = False
        self.agent.write_text('''
import json,pathlib,sys
p=pathlib.Path.home()/'guard-probed'
if 'mcp' in sys.argv and 'list' in sys.argv:
    p.write_text('guard ran')
    print('[]')
else:
    assert p.read_text() == 'guard ran'
    print(json.dumps({'type':'thread.started','thread_id':'thread_guard'}))
''')
        self.assert_completed(self.run_experiment())

    def test_symlinked_output_cannot_make_controller_write_or_copy_host_files(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "keep").write_text("keep")
        continuation = self.root / "continue.txt"
        continuation.write_text("continue")
        self.exp.update(continue_prompt_file=str(continuation), successful_marker="DONE", max_continue_loops=1)
        self.agent.write_text(f'''
import pathlib
p=pathlib.Path.home()/'.harness-output'
p.rmdir()
p.symlink_to({str(outside)!r}, target_is_directory=True)
print('working')
''')
        # Remove the empty initial output leaf before replacing its parent.
        self.agent.write_text(self.agent.read_text().replace("p.rmdir()", "(p/'initial').rmdir(); p.rmdir()"))
        result = self.run_experiment()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(list(outside.iterdir()), [outside / "keep"])
        self.assertEqual(result["experiment_environment"]["lifecycle"], "retained")

    def test_concurrent_workspace_lock_rejects_reset_and_unknown_registry_is_retained(self):
        from agent_harness.experiment_environment import _write_json
        settings = resolve_environment(self.config, self.exp, self.root)
        first = ExperimentEnvironment(settings, self.workspace)
        second = ExperimentEnvironment(settings, self.workspace)
        try:
            first.start()
            with self.assertRaises(BlockingIOError):
                second.start()
            _write_json(self.store / "registry" / ("f"*32 + ".json"), {"environment_id":"f"*32})
        finally:
            second.close()
            first.close()
        result = self.run_experiment()
        self.assert_completed(result)
        self.assertTrue(any(row["environment_id"] == "f"*32 for row in result["experiment_environment"]["cleanup"]["retained"]))

    def test_rejects_external_servers_and_allows_stdio_configuration(self):
        for value in ({"remote":{"url":"https://example.invalid/mcp"}},
                      {"remote":{"type":"remote","command":["client"]}},
                      {"remote":{"command":["ssh","host","server"]}}):
            with self.subTest(value=value):
                self.config["agents"]["fixture"]["claude_settings"] = {"mcpServers":value}
                result = self.run_experiment()
                self.assertEqual(result["status"], "launch_error")
        self.config["agents"]["fixture"]["claude_settings"] = {"mcpServers":{"local":{"command":"/usr/bin/true"}}}
        self.assert_completed(self.run_experiment())

    def test_copied_configuration_has_no_hardlink_to_original(self):
        fake_home = self.root / "home"
        fake_home.mkdir()
        (fake_home / "settings.json").write_text('{"value":1}')
        self.exp["experiment_environment"] = {"copy_home_paths":["settings.json"]}
        self.agent.write_text("import pathlib; (pathlib.Path.home()/'settings.json').write_text('changed')")
        with patch("agent_harness.experiment_environment.Path.home", return_value=fake_home):
            result = self.run_experiment()
        self.assert_completed(result)
        self.assertEqual((fake_home / "settings.json").read_text(), '{"value":1}')

    def test_cli_mode_override_and_terminal_reporting(self):
        self.config["defaults"]["experiment_environment"]["mode"] = "legacy"
        path = self.root / "experiments.json"
        path.write_text(json.dumps(self.config))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = main(["--config",str(path),"--environment-mode","strict","--dry-run"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["experiment_environment"]["mode"], "strict")
        result = self.run_experiment()
        self.assertEqual(result["experiment_environment"]["mode"], "legacy")
        self.assertIn("Experiment environment: legacy (network: host)", render_result("fixture", result))

    def test_missing_backend_fails_without_running_agent(self):
        with patch("agent_harness.experiment_environment.shutil.which", return_value=None), \
             patch("agent_harness.experiment_environment.os.access", return_value=False):
            result = self.run_experiment()
        self.assertEqual(result["status"], "launch_error")
        self.assertIn("requires Linux Bubblewrap", result["launch_error"])
        self.assertEqual((Path(result["run_dir"]) / "stdout.txt").read_text(), "")

    def test_version_probe_uses_same_namespace_and_private_home(self):
        self.config["agents"]["fixture"].update(kind="claude")
        hidden = self.root / "hidden.txt"
        hidden.write_text("hidden")
        self.agent.write_text(f'''
import json,pathlib,sys
if '--version' in sys.argv:
    assert not pathlib.Path({str(hidden)!r}).exists()
    (pathlib.Path.home()/'version-probed').write_text('yes')
    print('2.1.0 (Claude Code)')
else:
    assert (pathlib.Path.home()/'version-probed').read_text()=='yes'
    sid=sys.argv[sys.argv.index('--session-id')+1]
    print(json.dumps({{'type':'result','session_id':sid,'result':'DONE'}}))
''')
        installed = self.root / "claude-version"
        installed.write_text("#!/usr/bin/python3 -I\n" + self.agent.read_text())
        installed.chmod(0o700)
        executable = self.root / "claude"
        executable.symlink_to(installed)
        self.config["agents"]["fixture"]["command"] = str(executable)
        result = self.run_experiment()
        self.assert_completed(result)
        self.assertEqual(result["claude_version_source"], "detected")

    def test_daemon_in_private_pid_namespace_does_not_survive_success(self):
        self.agent.write_text('''
import os,pathlib,time
pid=os.fork()
if pid == 0:
    os.setsid()
    while True:
        pathlib.Path('heartbeat').write_text(str(time.monotonic()))
        time.sleep(.02)
else:
    time.sleep(.1)
''')
        result = self.run_experiment()
        self.assert_completed(result)
        path = self.workspace / "heartbeat"
        before = path.read_text()
        time.sleep(.15)
        self.assertEqual(path.read_text(), before)
        self.assertEqual(result["process_cleanup"]["status"], "completed")

    def test_validation_exposes_exact_reference_below_blocked_results_parent(self):
        fake_home = self.root / "home"
        fake_home.mkdir()
        results = fake_home / "results"
        reference = results / "reference.json"
        results.mkdir()
        reference.write_text('{"fixture":42}')
        self.config["defaults"].update(results_dir=str(results), blocked_paths=[str(results)])
        checker = self.root / "checker.py"
        checker.write_text('''
import os,pathlib
p=pathlib.Path(os.environ['AGENT_HARNESS_RESULT_REFERENCE_FILE'])
assert p.read_text() == '{"fixture":42}'
try: p.write_text('changed')
except OSError: pass
else: raise AssertionError('reference writable')
(pathlib.Path(os.environ['AGENT_HARNESS_VALIDATION_DIR'])/'ok').write_text('ok')
''')
        self.exp["validation"] = {"command":["/usr/bin/python3","-I",str(checker)],
                                  "env":{"AGENT_HARNESS_RESULT_REFERENCE_FILE":str(reference)}}
        with patch("agent_harness.experiment_environment.Path.home", return_value=fake_home):
            result = self.run_experiment()
        self.assert_completed(result)
        self.assertEqual(result["validation"]["status"], "passed", result["validation"])
        self.assertEqual(reference.read_text(), '{"fixture":42}')

    def test_validation_materializes_hardlinks_and_rejects_symlink_build_directory(self):
        source = self.workspace / "source.cpp"
        source.write_text("source")
        build = self.workspace / "build"
        build.mkdir()
        os.link(source, build / "alias")
        checker = self.root / "checker.py"
        checker.write_text("import pathlib; pathlib.Path('build/alias').write_text('build output')")
        self.exp["validation"] = {"command":["/usr/bin/python3","-I",str(checker)]}
        self.exp["experiment_environment"] = {"validation_writable_paths":["build"]}
        first = self.run_experiment()
        self.assert_completed(first)
        self.assertEqual(source.read_text(), "source")
        shutil.rmtree(build)
        build.symlink_to(self.root, target_is_directory=True)
        second = self.run_experiment()
        self.assertEqual(second["status"], "validation_failed")
        self.assertEqual(second["validation"]["status"], "launch_error")

    def test_unconfirmed_shutdown_skips_managed_file_collection_and_retains_storage(self):
        with patch("agent_harness.runner._end_process_group", side_effect=OSError("fixture cleanup failure")), \
             patch.object(ExperimentEnvironment, "collect_outputs") as collect:
            result = self.run_experiment()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(result["experiment_environment"]["lifecycle"], "retained")
        collect.assert_not_called()
        self.assertTrue(any("shutdown" in message for message in result["experiment_environment"]["output_errors"]))


if __name__ == "__main__":
    unittest.main()
