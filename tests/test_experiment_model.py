import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.cli import main
from agent_harness.reporting import configuration_summary
from agent_harness.runner import execute, prepare


class ExperimentModelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Inspect the project", encoding="utf-8")

    def config(self, kind="generic"):
        agent = {"kind": kind, "command": "unused-agent", "default_model": "profile/model"}
        if kind == "generic":
            agent["parameter_flags"] = {"model": "--model"}
        return {
            "defaults": {"cwd": str(self.project), "results_dir": str(self.root / "results")},
            "agents": {"test": agent},
            "experiments": [{"name": "model-choice", "agent": "test", "prompt_file": str(self.prompt)}],
        }

    def assert_model_flag(self, argv, expected, kind=None):
        flag = "--profile" if kind == "codex" else "--model"
        self.assertEqual(argv[argv.index(flag) + 1], expected)
        self.assertEqual(argv.count(flag), 1)
        if kind == "codex":
            self.assertNotIn("--model", argv)

    def test_experiment_model_is_used_by_all_adapters_and_configuration_summary(self):
        for kind in ("claude", "codex", "opencode", "generic"):
            with self.subTest(kind=kind):
                config = self.config(kind)
                experiment = config["experiments"][0]
                experiment.update(model="experiment/selected",
                                  agent_overrides={"default_model": "overrides/fallback"})
                original = copy.deepcopy(config)
                result = execute(config, experiment, self.root, dry_run=True)
                self.assertEqual(result["model"], "experiment/selected")
                self.assert_model_flag(result["argv_redacted"], "experiment/selected", kind)
                self.assertEqual(configuration_summary(config, experiment)["model"], "experiment/selected")
                self.assertEqual(config, original)
                self.assertFalse((self.root / "results").exists())

    def test_omitted_experiment_model_keeps_profile_and_agent_override_fallbacks_for_all_adapters(self):
        for kind in ("claude", "codex", "opencode", "generic"):
            for overrides, expected in (({}, "profile/model"),
                                        ({"default_model": "overrides/fallback"}, "overrides/fallback")):
                with self.subTest(kind=kind, overrides=overrides):
                    config = self.config(kind)
                    experiment = config["experiments"][0]
                    experiment["agent_overrides"] = overrides
                    original = copy.deepcopy(config)
                    result = execute(config, experiment, self.root, dry_run=True)
                    self.assertEqual(result["model"], expected)
                    self.assert_model_flag(result["argv_redacted"], expected, kind)
                    self.assertEqual(configuration_summary(config, experiment)["model"], expected)
                    self.assertEqual(config, original)

    def test_unqualified_experiment_model_gets_brain_prefix_only_for_opencode(self):
        for kind in ("claude", "codex", "opencode", "generic"):
            with self.subTest(kind=kind):
                config = self.config(kind)
                agent = config["agents"]["test"]
                agent["default_model"] = "brain/previous"
                if kind == "opencode":
                    agent["inference"] = {"context_window": 4096, "max_output_tokens": 512}
                experiment = config["experiments"][0]
                experiment.update(model="ripple-65b-preview",
                                  agent_overrides={"default_model": "overrides/fallback"})
                original = copy.deepcopy(config)
                expected = "brain/ripple-65b-preview" if kind == "opencode" else "ripple-65b-preview"
                plan, metadata, *_ = prepare(config, experiment, self.root, self.root / "run", dry_run=True)
                self.assert_model_flag(plan.argv, expected, kind)
                self.assertEqual(metadata["model"], expected)
                self.assertEqual(configuration_summary(config, experiment)["model"], expected)
                if kind == "opencode":
                    inline = json.loads(plan.env["OPENCODE_CONFIG_CONTENT"])
                    self.assertEqual(inline["agent"]["build"]["model"], expected)
                    self.assertEqual(inline["provider"]["brain"]["models"]["ripple-65b-preview"]["limit"],
                                     {"context": 4096, "output": 512})
                self.assertEqual(config, original)

    def test_generic_model_template_flag_and_env_use_effective_default_model(self):
        for settings, expected in (
            ({}, "profile/model"),
            ({"agent_overrides": {"default_model": "overrides/fallback"}}, "overrides/fallback"),
            ({"model": "experiment/selected",
              "agent_overrides": {"default_model": "overrides/fallback"}}, "experiment/selected"),
        ):
            with self.subTest(settings=settings):
                config = self.config()
                agent = config["agents"]["test"]
                agent["command"] = ["unused-agent", "--template-model={model}"]
                agent["parameter_env"] = {"model": "SELECTED_MODEL"}
                experiment = config["experiments"][0]
                experiment.update(settings)
                original = copy.deepcopy(config)
                plan, metadata, *_ = prepare(config, experiment, self.root, self.root / "run", dry_run=True)
                self.assertIn(f"--template-model={expected}", plan.argv)
                self.assert_model_flag(plan.argv, expected)
                self.assertEqual(plan.env["SELECTED_MODEL"], expected)
                self.assertEqual(metadata["model"], expected)
                self.assertEqual(config, original)

    def test_opencode_runtime_model_and_limits_use_the_experiment_provider(self):
        config = self.config("opencode")
        config["agents"]["test"]["opencode_agent"] = "coder"
        config["agents"]["test"]["inference"] = {"context_window": 4096, "max_output_tokens": 512}
        experiment = config["experiments"][0]
        experiment.update(model="new-provider/selected", agent_overrides={"default_model": "overrides/fallback"})
        plan, metadata, *_ = prepare(config, experiment, self.root, self.root / "run", dry_run=True)
        inline = json.loads(plan.env["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(inline["agent"]["coder"]["model"], "new-provider/selected")
        self.assertEqual(inline["provider"]["new-provider"]["models"]["selected"]["limit"],
                         {"context": 4096, "output": 512})
        self.assertNotIn("profile", inline["provider"])
        self.assertNotIn("overrides", inline["provider"])
        self.assertEqual(metadata["model"], "new-provider/selected")
        self.assert_model_flag(plan.argv, "new-provider/selected")

    def test_cli_model_wins_over_experiment_and_agent_override_without_editing_config(self):
        config = self.config("claude")
        config["experiments"][0].update(model="experiment/selected",
                                        agent_overrides={"default_model": "overrides/fallback"})
        path = self.root / "experiments.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        original = path.read_bytes()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main(["--config", str(path), "--dry-run", "--model", "cli/chosen"])
        self.assertEqual(status, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["model"], "cli/chosen")
        self.assert_model_flag(result["argv_redacted"], "cli/chosen")
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse((self.root / "results").exists())

    def test_cli_opencode_model_resolves_provider_without_editing_config(self):
        config = self.config("opencode")
        config["agents"]["test"]["inference"] = {"context_window": 4096, "max_output_tokens": 512}
        config["experiments"][0].update(model="experiment/selected",
                                        agent_overrides={"default_model": "overrides/fallback"})
        path = self.root / "experiments.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        original = path.read_bytes()
        for model, expected in (("ripple-65b-preview", "brain/ripple-65b-preview"),
                                ("brain/ripple-65b-preview", "brain/ripple-65b-preview"),
                                ("other/selected", "other/selected")):
            with self.subTest(model=model):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    status = main(["--config", str(path), "--dry-run", "--model", model])
                self.assertEqual(status, 0)
                result = json.loads(output.getvalue())
                self.assertEqual(result["model"], expected)
                self.assert_model_flag(result["argv_redacted"], expected)
                self.assertEqual(path.read_bytes(), original)
                self.assertFalse((self.root / "results").exists())

    def test_invalid_experiment_model_is_rejected_before_launch(self):
        for value in (None, "", "   ", 42, False):
            with self.subTest(model=value):
                config = self.config()
                experiment = config["experiments"][0]
                experiment["model"] = value
                with patch("agent_harness.runner.subprocess.Popen") as launch:
                    with self.assertRaisesRegex(ValueError, "model"):
                        prepare(config, experiment, self.root, self.root / "run", dry_run=True)
                    with self.assertRaisesRegex(ValueError, "model"):
                        configuration_summary(config, experiment)
                launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
