import contextlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from agent_harness.cli import main
from agent_harness.runner import _prepare_project, execute
from agent_harness.validation import resolve_validation


class ProjectSetupRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config_dir = self.root / "configs"
        self.config_dir.mkdir()
        self.sandbox = self.root / "sandbox"
        self.archive = self.root / "initial.tar"
        self.make_archive(self.archive, {"FCS/main.py": "baseline\n"})
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("initial", encoding="utf-8")
        default_cwd = self.root / "unused-default"
        default_cwd.mkdir()
        self.config = {
            "defaults": {"cwd": str(default_cwd), "results_dir": str(self.root / "results"),
                         "timeout_seconds": 5},
            "agents": {"test": {"kind": "generic", "format": "json", "prompt_transport": "stdin"}},
            "experiments": [{"name": "setup", "agent": "test", "prompt_file": str(self.prompt),
                             "initial_project_tarball": "../initial.tar", "sandbox_dir": "../sandbox"}],
        }
        self.experiment = self.config["experiments"][0]

    @staticmethod
    def make_archive(path, files):
        with tarfile.open(path, "w") as archive:
            for name, content in files.items():
                data = content.encode("utf-8")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))

    def script(self, source):
        path = self.root / "agent.py"
        path.write_text(source, encoding="utf-8")
        self.config["agents"]["test"]["command"] = [sys.executable, str(path)]

    def run_task(self, **kwargs):
        return execute(self.config, self.experiment, self.config_dir, **kwargs)

    def test_fastcalo_restore_omits_only_the_obsolete_working_copy_prompt(self):
        legacy = "FCS-GPU-Cuda/prompt"
        self.make_archive(self.archive, {"./" + legacy: "confirm Test Complete",
                                         "FCS-GPU-Cuda/src/prompt": "nested", "prompt": "unrelated"})
        original = self.archive.read_bytes()
        validation = resolve_validation({"validation": {"fastcalo_toolchain": "toolchain.json"}},
                                        self.config_dir, self.sandbox)
        args = self.config, self.experiment, self.config_dir
        # An unrelated experiment restores all files, even from the same tarball.
        _prepare_project(*args)
        archived = self.sandbox / legacy
        plan = _prepare_project(*args, validation=validation, dry_run=True)
        self.assertIn(legacy, " ".join(plan["notes"]))
        self.assertEqual(archived.read_text(), "confirm Test Complete")
        for _ in range(2):
            setup = _prepare_project(*args, validation=validation)
            self.assertIn(legacy, " ".join(setup["notes"]))
            self.assertFalse(archived.exists())
            self.assertEqual((self.sandbox / "FCS-GPU-Cuda/src/prompt").read_text(), "nested")
            self.assertEqual((self.sandbox / "prompt").read_text(), "unrelated")
            self.assertEqual(self.archive.read_bytes(), original)
            self.assertEqual(Path(setup["copied_tarball"]).read_bytes(), original)
            archived.write_text("user edits")
            _prepare_project(*args, validation=validation, skip_cleanup=True)
            self.assertEqual(archived.read_text(), "user edits")

    def test_fastcalo_restore_does_not_follow_prompt_or_project_symlinks(self):
        validation = resolve_validation({"validation": {"command": ["fastcalo.sh"]}},
                                        self.config_dir, self.sandbox)
        for name, target in (("FCS-GPU-Cuda/prompt", "../other/prompt"), ("FCS-GPU-Cuda", "other")):
            with self.subTest(name=name):
                self.make_archive(self.archive, {"other/prompt": "preserve"})
                with tarfile.open(self.archive, "a") as archive:
                    link = tarfile.TarInfo(name)
                    link.type = tarfile.SYMTYPE
                    link.linkname = target
                    archive.addfile(link)
                _prepare_project(self.config, self.experiment, self.config_dir, validation=validation)
                self.assertEqual((self.sandbox / "other/prompt").read_text(), "preserve")
                self.assertEqual((self.sandbox / name).is_symlink(), name == "FCS-GPU-Cuda")

    def test_resets_project_before_agent_and_excludes_setup_from_change_metrics(self):
        project = self.sandbox / "FCS"
        project.mkdir(parents=True)
        (project / "main.py").write_text("previous conversion\n")
        (project / "stale.py").write_text("left over\n")
        unrelated = self.sandbox / "keep.txt"
        unrelated.write_text("keep\n")
        self.make_archive(self.sandbox / self.archive.name, {"FCS/stale.py": "old archive\n"})
        self.script('''import json
from pathlib import Path
assert Path('FCS/main.py').read_text() == 'baseline\\n'
assert not Path('FCS/stale.py').exists()
assert not Path('keep.txt').exists()
Path('FCS/main.py').write_text('converted\\n')
print(json.dumps({'result': str(Path.cwd())}))
''')
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["cwd"], str(self.sandbox))
        self.assertEqual(result["parsed_output"]["result"], str(self.sandbox))
        self.assertEqual(result["initial_project_tarball"], str(self.archive))
        self.assertEqual(result["sandbox_dir"], str(self.sandbox))
        self.assertTrue(result["project_setup"]["prepared"])
        self.assertEqual((self.sandbox / self.archive.name).read_bytes(), self.archive.read_bytes())
        self.assertFalse(unrelated.exists())
        self.assertIn(str(unrelated), result["project_setup"]["removed_paths"])
        self.assertEqual(result["metrics"]["files_modified"], 1)
        self.assertEqual(result["metrics"]["files_created"], 0)
        self.assertEqual(result["metrics"]["files_deleted"], 0)
        self.assertEqual(result["metrics"]["lines_added"], 1)
        self.assertEqual(result["metrics"]["lines_removed"], 1)
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["project_setup"], result["project_setup"])

    def test_continuation_retains_initial_attempt_edits(self):
        continuation = self.root / "continue.txt"
        continuation.write_text("continue")
        self.experiment.update(continue_prompt_file=str(continuation), successful_marker="DONE",
                               max_continue_loops=2)
        self.script('''import json, sys
from pathlib import Path
source = Path('FCS/main.py')
if sys.stdin.read() == 'initial':
    assert source.read_text() == 'baseline\\n'
    source.write_text('half converted\\n')
    Path('progress.txt').write_text('continue from here\\n')
    text = 'unfinished'
else:
    assert source.read_text() == 'half converted\\n'
    assert Path('progress.txt').read_text() == 'continue from here\\n'
    source.write_text('fully converted\\n')
    text = 'DONE'
print(json.dumps({'result': text}))
''')
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual((self.sandbox / "FCS/main.py").read_text(), "fully converted\n")
        self.assertEqual(result["metrics"]["files_modified"], 1)

    def test_repeat_restores_clean_archive_for_each_task(self):
        invocations = self.root / "invocations.txt"
        self.script("import json\nfrom pathlib import Path\n"
                    "assert Path('FCS/main.py').read_text() == 'baseline\\n'\n"
                    "assert not Path('FCS/generated.py').exists()\n"
                    "assert not Path('generated.txt').exists()\n"
                    "assert not Path('.cache').exists()\n"
                    "Path('FCS/main.py').write_text('converted\\n')\n"
                    "Path('FCS/generated.py').write_text('output\\n')\n"
                    "Path('generated.txt').write_text('output\\n')\n"
                    "Path('.cache').mkdir()\n"
                    "Path('.cache/state').write_text('cached\\n')\n"
                    f"with Path({str(invocations)!r}).open('a') as fp: fp.write('invoked\\n')\n"
                    "print(json.dumps({'result':'done'}))\n")
        config_path = self.config_dir / "experiments.json"
        config_path.write_text(json.dumps(self.config))
        with contextlib.redirect_stdout(io.StringIO()):
            status = main(["--config", str(config_path), "--repeat", "2"])
        self.assertEqual(status, 0)
        self.assertEqual(invocations.read_text().splitlines(), ["invoked", "invoked"])
        metadata_paths = list((self.root / "results").glob("*/metadata.json"))
        self.assertEqual(len(metadata_paths), 2)
        for path in metadata_paths:
            self.assertEqual(json.loads(path.read_text())["status"], "completed")

    def test_cli_skip_cleanup_preserves_existing_project_across_repeats(self):
        project = self.sandbox / "FCS"
        project.mkdir(parents=True)
        source = project / "main.py"
        source.write_text("previous conversion\n")
        preserved = {
            self.sandbox / ".cache": b"cached state",
            self.sandbox / ".nfs-existing": b"open file",
            self.sandbox / self.archive.name: b"previous archive",
            self.sandbox / ".agent-harness-project.json": b"previous manifest",
        }
        for path, content in preserved.items():
            path.write_bytes(content)
        dangling = self.sandbox / "dangling"
        dangling.symlink_to("missing")
        self.archive.unlink()  # Reusing a sandbox must not require the seed archive.
        self.script("import json\nfrom pathlib import Path\n"
                    "with Path('main.py').open('a') as fp: fp.write('next\\n')\n"
                    "print(json.dumps({'result': 'done'}))\n")
        config_path = self.config_dir / "experiments.json"
        config_path.write_text(json.dumps(self.config))

        with contextlib.redirect_stdout(io.StringIO()):
            status = main(["--config", str(config_path), "--skip-sandbox-cleanup",
                           "--cwd", str(project), "--repeat", "2"])

        self.assertEqual(status, 0)
        self.assertEqual(source.read_text(), "previous conversion\nnext\nnext\n")
        for path, content in preserved.items():
            self.assertEqual(path.read_bytes(), content)
        self.assertEqual(dangling.readlink(), Path("missing"))
        metadata_paths = list((self.root / "results").glob("*/metadata.json"))
        self.assertEqual(len(metadata_paths), 2)
        for path in metadata_paths:
            result = json.loads(path.read_text())
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["cwd"], str(project))
            self.assertTrue(result["project_setup"]["skipped"])
            self.assertEqual(result["project_setup"]["cleanup_scope"], "none")
            self.assertEqual(result["project_setup"]["removed_paths"], [])
            self.assertEqual(result["metrics"]["files_modified"], 1)
            self.assertEqual(result["metrics"]["lines_added"], 1)
            self.assertEqual(result["metrics"]["lines_removed"], 0)

    def test_cli_skip_cleanup_dry_run_reports_reuse_without_writes(self):
        self.sandbox.mkdir()
        existing = self.sandbox / "keep.txt"
        existing.write_text("keep\n")
        self.archive.write_bytes(b"unused invalid archive")
        self.script("raise AssertionError('dry run launched agent')")
        config_path = self.config_dir / "experiments.json"
        config_path.write_text(json.dumps(self.config))
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            status = main(["--config", str(config_path), "--skip-sandbox-cleanup", "--dry-run"])

        self.assertEqual(status, 0)
        result = json.loads(output.getvalue())
        self.assertTrue(result["project_setup"]["skipped"])
        self.assertFalse(result["project_setup"]["prepared"])
        self.assertEqual(result["project_setup"]["cleanup_scope"], "none")
        self.assertEqual(result["project_setup"]["cleanup_paths"], [])
        self.assertFalse((self.root / "results").exists())
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}, before)

    def test_skip_cleanup_requires_existing_sandbox_directory(self):
        self.script("raise AssertionError('invalid sandbox launched agent')")
        for is_file in (False, True):
            with self.subTest(is_file=is_file):
                if is_file:
                    self.sandbox.write_text("not a directory")
                with self.assertRaises((ValueError, OSError)):
                    self.run_task(skip_sandbox_cleanup=True, dry_run=True)
                result = self.run_task(skip_sandbox_cleanup=True)
                self.assertEqual(result["status"], "launch_error")
                self.assertIn(str(self.sandbox), result["launch_error"])
                if not is_file:
                    self.assertIn("requires an existing sandbox directory", result["launch_error"])
        self.assertEqual(self.sandbox.read_text(), "not a directory")

    def test_skip_cleanup_without_sandbox_keeps_normal_execution(self):
        del self.experiment["sandbox_dir"]
        del self.experiment["initial_project_tarball"]
        self.script("import json; print(json.dumps({'result': 'done'}))")

        result = self.run_task(skip_sandbox_cleanup=True)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["cwd"], self.config["defaults"]["cwd"])
        self.assertNotIn("project_setup", result)

    def test_dry_run_plans_missing_sandbox_and_project_cwd_without_writes(self):
        self.experiment["cwd"] = "../sandbox/FCS"
        self.script("raise AssertionError('dry run launched agent')")
        before = set(self.root.rglob("*"))
        result = self.run_task(dry_run=True)
        self.assertEqual(result["cwd"], str(self.sandbox / "FCS"))
        self.assertEqual(result["sandbox_dir"], str(self.sandbox))
        self.assertEqual(result["initial_project_tarball"], str(self.archive))
        self.assertFalse(result["project_setup"]["prepared"])
        self.assertEqual(set(self.root.rglob("*")), before)
        self.assertFalse(self.sandbox.exists())

    def test_dry_run_describes_full_cleanup_without_changing_existing_contents(self):
        self.sandbox.mkdir()
        unrelated = self.sandbox / "unrelated.txt"
        unrelated.write_text("preserve during dry run\n")
        hidden = self.sandbox / ".cache"
        hidden.mkdir()
        (hidden / "state").write_text("cached\n")
        dangling = self.sandbox / "dangling"
        dangling.symlink_to("missing")
        self.script("raise AssertionError('dry run launched agent')")
        before = set(self.root.rglob("*"))

        result = self.run_task(dry_run=True)

        self.assertFalse(result["project_setup"]["prepared"])
        self.assertEqual(result["project_setup"]["cleanup_scope"], "sandbox_contents")
        self.assertEqual(result["project_setup"]["cleanup_paths"],
                         sorted(str(path) for path in (unrelated, hidden, dangling)))
        self.assertEqual(set(self.root.rglob("*")), before)
        self.assertEqual(unrelated.read_text(), "preserve during dry run\n")
        self.assertEqual((hidden / "state").read_text(), "cached\n")
        self.assertEqual(dangling.readlink(), Path("missing"))

    def test_setup_failure_preserves_existing_project_and_durable_error(self):
        self.sandbox.mkdir()
        project = self.sandbox / "FCS"
        project.mkdir()
        (project / "main.py").write_text("previous\n")
        self.make_archive(self.sandbox / self.archive.name, {"FCS/main.py": "previous\n"})
        previous_archive = (self.sandbox / self.archive.name).read_bytes()
        self.make_archive(self.archive, {"../escaped.py": "bad\n"})
        invoked = self.root / "invoked"
        self.script(f"from pathlib import Path; Path({str(invoked)!r}).touch()")
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertFalse(invoked.exists())
        self.assertFalse((self.root / "escaped.py").exists())
        self.assertEqual((project / "main.py").read_text(), "previous\n")
        self.assertEqual((self.sandbox / self.archive.name).read_bytes(), previous_archive)
        self.assertIn("duration_seconds", result["metrics"])
        saved = json.loads(Path(result["run_dir"], "metadata.json").read_text())
        self.assertEqual(saved["status"], "launch_error")
        self.assertEqual(saved["metrics"], result["metrics"])

    def test_explicit_cwd_inside_extracted_project(self):
        self.experiment["cwd"] = "../sandbox/FCS"
        self.script("import json\nfrom pathlib import Path\n"
                    "assert Path('main.py').read_text() == 'baseline\\n'\n"
                    "print(json.dumps({'result':str(Path.cwd())}))\n")
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["cwd"], str(self.sandbox / "FCS"))

    def test_cwd_outside_sandbox_is_rejected_before_mutation(self):
        outside = self.root / "outside"
        outside.mkdir()
        self.experiment["cwd"] = str(outside)
        self.script("raise AssertionError('invalid cwd launched agent')")
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertFalse(self.sandbox.exists())

    def test_sandbox_alone_creates_directory_and_selects_agent_cwd(self):
        del self.experiment["initial_project_tarball"]
        self.script("import json\nfrom pathlib import Path\nprint(json.dumps({'result':str(Path.cwd())}))")
        result = self.run_task()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["cwd"], str(self.sandbox))
        self.assertTrue(self.sandbox.is_dir())
        self.assertEqual(result["parsed_output"]["result"], str(self.sandbox))

    def test_sandbox_alone_preserves_existing_contents(self):
        del self.experiment["initial_project_tarball"]
        self.sandbox.mkdir()
        existing = self.sandbox / "existing.txt"
        existing.write_text("keep\n")
        self.script("import json\nfrom pathlib import Path\n"
                    "assert Path('existing.txt').read_text() == 'keep\\n'\n"
                    "print(json.dumps({'result': 'done'}))")

        result = self.run_task()

        self.assertEqual(result["status"], "completed")
        self.assertEqual(existing.read_text(), "keep\n")

    def test_archive_without_sandbox_has_durable_error(self):
        del self.experiment["sandbox_dir"]
        self.script("raise AssertionError('missing sandbox launched agent')")
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertTrue(Path(result["run_dir"], "metadata.json").is_file())

    def test_prompt_anywhere_in_sandbox_is_protected_before_cleanup(self):
        project = self.sandbox / "FCS"
        project.mkdir(parents=True)
        prompt = self.sandbox / "prompt.txt"
        prompt.write_text("preserve this task prompt\n")
        self.experiment["prompt_file"] = str(prompt)
        self.script("raise AssertionError('unsafe setup launched agent')")
        result = self.run_task()
        self.assertEqual(result["status"], "launch_error")
        self.assertEqual(prompt.read_text(), "preserve this task prompt\n")
        self.assertFalse((self.sandbox / self.archive.name).exists())


if __name__ == "__main__":
    unittest.main()
