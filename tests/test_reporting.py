import copy
import unittest

from agent_harness.reporting import configuration_summary


class ReportingTests(unittest.TestCase):
    def test_configuration_precedence_and_nested_options(self):
        config = {
            "defaults": {"inference": {"temperature": 0.2, "context_window": 4096,
                                       "provider_options": {"topK": 10, "seed": 5}}},
            "agents": {"test": {
                "kind": "claude", "default_model": "profile-model",
                "claude_settings": {"ultracode": True, "nested": {"keep": 1, "override": 1}},
                "inference": {"reasoning_effort": "high", "context_window": 8192,
                              "provider_options": {"topK": 20, "mode": "fast"}},
            }},
        }
        exp = {
            "agent": "test",
            "agent_overrides": {
                "default_model": "override-model",
                "claude_settings": {"nested": {"override": 2}},
                "inference": {"context_window": 16384, "provider_options": {"seed": 7}},
            },
            "inference": {"reasoning_effort": "max", "provider_options": {"mode": "accurate"}},
        }
        result = configuration_summary(config, exp)
        self.assertEqual(result["model"], "override-model")
        self.assertEqual(result["requested_inference"], {
            "temperature": 0.2, "context_window": 16384, "reasoning_effort": "max",
            "provider_options": {"topK": 20, "seed": 7, "mode": "accurate"},
        })
        self.assertEqual(result["agent_parameters"]["claude_settings"],
                         {"ultracode": True, "nested": {"keep": 1, "override": 2}})

    def test_examples_for_each_coding_agent(self):
        profiles = {
            "claude": {"kind": "claude", "default_model": "GLM-5.3-Flash",
                       "claude_settings": {"ultracode": True},
                       "inference": {"reasoning_effort": "max", "context_window": 516000,
                                     "auto_compact_tokens": 400000, "max_output_tokens": 65539}},
            "codex": {"kind": "codex", "default_model": "gpt-6", "ephemeral": False,
                      "codex_config": {"some_model_option": 0},
                      "inference": {"reasoning_effort": "high", "context_window": 128000,
                                    "auto_compact_tokens": 96000, "text_verbosity": "low"}},
            "opencode-default": {"kind": "opencode", "default_model": "brain/gemma-4-26b",
                               "opencode_agent": "opencode-default", "variant": "high",
                               "inference": {"reasoning_effort": "high", "temperature": 0.7,
                                             "top_p": 0.9, "context_window": 32768,
                                             "max_output_tokens": 8192, "compaction_reserved": 12288}},
        }
        for name, profile in profiles.items():
            with self.subTest(name=name):
                result = configuration_summary({"agents": profiles}, {"agent": name})
                self.assertEqual(result["agent_key"], name)
                self.assertEqual(result["adapter_kind"], profile["kind"])
                self.assertEqual(result["model"], profile["default_model"])
                self.assertEqual(result["requested_inference"], profile["inference"])
        self.assertEqual(configuration_summary({"agents": profiles}, {"agent": "claude"})["agent_parameters"],
                         {"claude_settings": {"ultracode": True}})
        self.assertEqual(configuration_summary({"agents": profiles}, {"agent": "codex"})["agent_parameters"],
                         {"codex_config": {"some_model_option": 0}, "ephemeral": False})
        self.assertEqual(configuration_summary({"agents": profiles}, {"agent": "opencode-default"})["agent_parameters"],
                         {"opencode_agent": "opencode-default", "variant": "high"})

    def test_environment_and_unrelated_profile_data_are_excluded(self):
        config = {"defaults": {"env": {"API_KEY": "default-secret"}}, "agents": {"test": {
            "kind": "generic", "default_model": "custom-model", "command": ["agent", "private-command"],
            "cwd": "/private/project", "prompt_file": "/private/prompt", "timeout_seconds": 99,
            "env": {"API_KEY": "profile-secret"}, "requires_env": ["API_KEY"],
            "custom_secret": "unrecognized-secret", "parameter_env": {"top_p": "SAMPLING_TOP_P"},
            "parameter_flags": {"temperature": "--temp"}, "prompt_transport": "stdin", "format": "json",
        }}}
        result = configuration_summary(config, {"agent": "test", "env": {"API_KEY": "experiment-secret"}})
        self.assertEqual(result["agent_parameters"], {
            "parameter_env": {"top_p": "SAMPLING_TOP_P"}, "parameter_flags": {"temperature": "--temp"},
            "prompt_transport": "stdin", "format": "json",
        })
        self.assertNotIn("secret", repr(result))
        self.assertNotIn("private", repr(result))
        self.assertNotIn("requires_env", repr(result))

    def test_falsy_explicit_values_and_returned_data_are_independent(self):
        config = {"agents": {"test": {
            "kind": "claude", "args": [], "debug": False, "claude_settings": {},
            "codex_config": {"option": 0}, "ephemeral": False,
            "inference": {"temperature": 0, "provider_options": {"sampling": {"seed": 0}}},
        }}}
        exp = {"agent": "test", "agent_overrides": {"args": ["--permission-mode", "acceptEdits"]}}
        original_config, original_exp = copy.deepcopy(config), copy.deepcopy(exp)
        result = configuration_summary(config, exp)
        self.assertIs(result["agent_parameters"]["debug"], False)
        self.assertIs(result["agent_parameters"]["ephemeral"], False)
        self.assertEqual(result["agent_parameters"]["claude_settings"], {})
        self.assertEqual(result["requested_inference"]["temperature"], 0)
        result["agent_parameters"]["args"].append("modified")
        result["agent_parameters"]["claude_settings"]["new"] = True
        result["requested_inference"]["provider_options"]["sampling"]["seed"] = 123
        self.assertEqual(config, original_config)
        self.assertEqual(exp, original_exp)

    def test_minimal_generic_has_no_invented_configuration(self):
        self.assertEqual(configuration_summary({"agents": {"custom": {"command": "custom-agent"}}},
                                               {"agent": "custom"}), {
            "agent_key": "custom", "adapter_kind": "generic", "model": None,
            "requested_inference": {}, "agent_parameters": {},
        })


if __name__ == "__main__":
    unittest.main()
