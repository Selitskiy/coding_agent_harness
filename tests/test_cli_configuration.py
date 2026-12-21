import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.runner import TaskInterrupted


class _FlushedOutput(io.StringIO):
    def __init__(self):
        super().__init__()
        self.flush_count = 0

    def flush(self):
        self.flush_count += 1
        super().flush()


class CliConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Test task", encoding="utf-8")
        self.path = self.root / "experiments.json"

    def config(self, profile, agent):
        return {
            "defaults": {"cwd": str(self.project), "results_dir": str(self.root / "results")},
            "agents": {profile: agent},
            "experiments": [{"name": "task", "agent": profile, "prompt_file": str(self.prompt)}],
        }

    def save(self, config):
        self.path.write_text(json.dumps(config), encoding="utf-8")

    def result(self, status="completed"):
        # Startup failures can return before runner preparation has populated
        # agent/model/config fields. The CLI must still report what was chosen.
        result = {"status": status, "exit_code": 0 if status == "completed" else None,
                "duration_seconds": 1.25, "run_dir": str(self.root / "results" / "run"),
                "metrics": {"duration_seconds": 1.25}}
        run_dir = Path(result["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metadata.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    @staticmethod
    def json_lines(text, label):
        prefix = "  " + label + ": "
        return [json.loads(line[len(prefix):]) for line in text.splitlines() if line.startswith(prefix)]

    def test_experiment_repeat_counts_and_cli_override(self):
        config = self.config("generic", {"kind": "generic", "command": "unused-agent"})
        task = config["experiments"][0]
        config["experiments"] = [dict(task, name="first", repeat=2), task,
                                 dict(task, name="last", repeat=3)]
        self.save(config)
        for flags, expected in [
            ([], ["first", "first", "task", "last", "last", "last"]),
            (["--only", "last"], ["last", "last", "last"]),
            (["--repeat", "1"], ["first", "task", "last"]),
        ]:
            with self.subTest(flags=flags), patch("agent_harness.cli.execute", return_value={}) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                status = main(["--config", str(self.path), "--dry-run", *flags])
                self.assertEqual(status, 0)
                self.assertEqual([call.args[1]["name"] for call in run.call_args_list], expected)

    def test_invalid_experiment_repeat_rejected_before_startup_cleanup(self):
        config = self.config("generic", {"kind": "generic", "command": "unused-agent"})
        for value in (0, -1, True, False, 1.5, "2", None):
            config["experiments"][0]["repeat"] = value
            self.save(config)
            error = io.StringIO()
            with self.subTest(value=value), patch("agent_harness.cli.ProcessRun") as processes, \
                    contextlib.redirect_stderr(error):
                self.assertEqual(main(["--config", str(self.path)]), 2)
                processes.assert_not_called()
                self.assertIn("Experiment 'task': repeat must be a positive integer", error.getvalue())

    def test_agent_profiles_are_visible_before_execution_and_in_final_output(self):
        profiles = [
            ("claude", {"kind": "claude", "default_model": "GLM-5.3-Flash",
                        "claude_settings": {"ultracode": True},
                        "inference": {"reasoning_effort": "max", "context_window": 516000,
                                      "auto_compact_tokens": 400000, "max_output_tokens": 65539}},
             {"claude_settings": {"ultracode": True}}),
            ("codex", {"kind": "codex", "default_model": "gpt-6", "ephemeral": False,
                       "codex_config": {"model_provider": "local"},
                       "inference": {"reasoning_effort": "high", "context_window": 128000,
                                     "auto_compact_tokens": 96000, "text_verbosity": "low"}},
             {"ephemeral": False, "codex_config": {"model_provider": "local"}}),
            ("opencode-default", {"kind": "opencode", "default_model": "brain/gemma-4-26b",
                                "opencode_agent": "opencode-default",
                                "inference": {"reasoning_effort": "high", "temperature": 0.7,
                                              "top_p": 0.9, "context_window": 32768,
                                              "max_output_tokens": 8192, "compaction_reserved": 12288}},
             {"opencode_agent": "opencode-default"}),
        ]
        for profile, agent, settings in profiles:
            with self.subTest(profile=profile):
                agent = dict(agent, command="unused-agent",
                             env={"API_TOKEN": "private-environment-value"})
                self.save(self.config(profile, agent))
                output = _FlushedOutput()

                def execute(config, experiment, base, *, dry_run, skip_sandbox_cleanup=False, on_continuation=None):
                    self.assertFalse(skip_sandbox_cleanup)
                    text = output.getvalue()
                    self.assertIn("task: starting", text)
                    self.assertIn(f"  Agent: {profile} (kind={agent['kind']})", text)
                    self.assertIn(f"  Model: {agent['default_model']}", text)
                    self.assertEqual(self.json_lines(text, "Inference"), [agent["inference"]])
                    self.assertGreater(output.flush_count, 0)
                    result = self.result()
                    result["metrics"] = {}
                    return result

                with patch("agent_harness.cli.execute", side_effect=execute) as run, \
                     contextlib.redirect_stdout(output):
                    status = main(["--config", str(self.path)])
                self.assertEqual(status, 0)
                run.assert_called_once()
                text = output.getvalue()
                self.assertIn("task: completed", text)
                self.assertIn("  Elapsed time: 1.250 seconds (00:00:01.250)", text)
                self.assertEqual(text.count(f"  Agent: {profile} (kind={agent['kind']})"), 2)
                self.assertEqual(text.count(f"  Model: {agent['default_model']}"), 2)
                self.assertEqual(self.json_lines(text, "Inference"), [agent["inference"], agent["inference"]])
                parameter_lines = self.json_lines(text, "Agent parameters")
                self.assertEqual(len(parameter_lines), 2)
                for parameters in parameter_lines:
                    for key, value in settings.items():
                        self.assertEqual(parameters[key], value)
                self.assertNotIn("private-environment-value", text)

    def test_terminal_configuration_includes_experiment_and_cli_overrides(self):
        config = self.config("codex", {
            "kind": "codex", "command": "unused-agent", "default_model": "original-model",
            "codex_config": {"model_provider": "local", "feature": {"a": True, "b": False}},
            "inference": {"context_window": 128000, "reasoning_effort": "low",
                          "provider_options": {"topK": 20, "from_agent": True}},
        })
        config["defaults"]["inference"] = {"temperature": 0.2,
                                           "provider_options": {"topK": 10, "from_defaults": True}}
        config["experiments"][0].update(
            agent_overrides={"default_model": "experiment-model", "codex_config": {"feature": {"b": True}},
                             "inference": {"context_window": 250000, "reasoning_effort": "medium"}},
            inference={"reasoning_effort": "high", "provider_options": {"topK": 30, "from_experiment": True}},
        )
        self.save(config)
        original = self.path.read_bytes()
        output = io.StringIO()
        with patch("agent_harness.cli.execute", return_value=self.result()) as run, \
             contextlib.redirect_stdout(output):
            status = main(["--config", str(self.path), "--model", "cli-model",
                           "--set", "reasoning_effort=max", "--set", "provider_options.topK=40"])
        self.assertEqual(status, 0)
        expected = {"temperature": 0.2, "context_window": 250000, "reasoning_effort": "max",
                    "provider_options": {"topK": 40, "from_defaults": True,
                                         "from_agent": True, "from_experiment": True}}
        self.assertEqual(self.json_lines(output.getvalue(), "Inference"), [expected, expected])
        self.assertEqual(output.getvalue().count("  Model: cli-model"), 2)
        for parameters in self.json_lines(output.getvalue(), "Agent parameters"):
            self.assertEqual(parameters["codex_config"],
                             {"model_provider": "local", "feature": {"a": True, "b": True}})
        self.assertEqual(run.call_args.args[1]["model"], "cli-model")
        self.assertEqual(self.path.read_bytes(), original)

    def test_real_dry_run_remains_parseable_json_and_includes_agent_parameters(self):
        config = self.config("generic", {
            "kind": "generic", "default_model": "local-model",
            "command": [sys.executable, "-c", "raise AssertionError('dry run launched an agent')"],
            "args": ["--batch"], "format": "json", "prompt_transport": "stdin",
            "inference": {"reasoning_effort": "high"},
            "env": {"API_KEY": "private-environment-value"},
        })
        self.save(config)
        output = io.StringIO()
        before = set(self.root.rglob("*"))
        with contextlib.redirect_stdout(output):
            status = main(["--config", str(self.path), "--dry-run"])
        self.assertEqual(status, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["agent_key"], "generic")
        self.assertEqual(result["model"], "local-model")
        self.assertEqual(result["requested_inference"], {"reasoning_effort": "high"})
        self.assertEqual(result["agent_parameters"]["args"], ["--batch"])
        self.assertEqual(result["agent_parameters"]["format"], "json")
        self.assertEqual(result["agent_parameters"]["prompt_transport"], "stdin")
        self.assertNotIn("task: starting", output.getvalue())
        self.assertNotIn("private-environment-value", output.getvalue())
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_launch_failure_still_prints_selected_configuration(self):
        self.save(self.config("claude", {
            "kind": "claude", "command": "missing-agent", "default_model": "GLM-5.3-Flash",
            "claude_settings": {"ultracode": True}, "inference": {"reasoning_effort": "max"},
        }))
        output = io.StringIO()
        with patch("agent_harness.cli.execute", return_value=self.result("launch_error")), \
             contextlib.redirect_stdout(output):
            status = main(["--config", str(self.path)])
        self.assertEqual(status, 1)
        self.assertIn("task: launch_error", output.getvalue())
        self.assertEqual(output.getvalue().count("  Model: GLM-5.3-Flash"), 2)
        self.assertEqual(self.json_lines(output.getvalue(), "Inference"),
                         [{"reasoning_effort": "max"}, {"reasoning_effort": "max"}])

    def test_interruption_still_prints_selected_configuration(self):
        self.save(self.config("generic", {"kind": "generic", "command": "unused-agent"}))
        output = io.StringIO()
        with patch("agent_harness.cli.execute", side_effect=TaskInterrupted(self.result("interrupted"))), \
             contextlib.redirect_stdout(output):
            status = main(["--config", str(self.path)])
        self.assertEqual(status, 130)
        self.assertIn("task: interrupted", output.getvalue())
        self.assertEqual(output.getvalue().count("  Agent: generic (kind=generic)"), 2)
        self.assertEqual(output.getvalue().count("  Model: default"), 2)


if __name__ == "__main__":
    unittest.main()
