# Coding Agent Harness

Configurable, dependency-free Python 3.10+ CLI runner for **Claude Code**, **Codex CLI**, **OpenCode**, and arbitrary other command-line coding agents. Designed for Linux/macOS research and reproducible experiments.

The optional [agent state model](agent_state_model/README.md) trains a shared
GRU/RNN estimator from saved `results/` trajectories and exports inferred states
for path comparisons and shared PCA visualizations. It has separate commands and
optional ML dependencies.

## Installation and quick start

```bash
cd coding_agent_harness
python3 -m pip install -e .    # optional: alternatively PYTHONPATH=. python -m agent_harness
cp examples/experiments.json experiments.json
# edit experiments.json: cwd, default_model, prompts, permissions, etc.
agent-harness --config experiments.json --list
agent-harness --config experiments.json --only fastcalo-claude --dry-run
agent-harness --config experiments.json --only fastcalo-claude
# Override model or inference parameters without editing JSON:
agent-harness --config experiments.json --only fastcalo-gemma \
  --model brain/gpt-oss-120b --set reasoning_effort=high --set temperature=0.4
# Provider-specific options (exact SDK key required):
agent-harness --config experiments.json --only fastcalo-gemma \
  --set provider_options.topK=40 --dry-run
# Each repeat starts a new CLI session, but uses the SAME cwd unless you isolate it:
agent-harness --config experiments.json --only fastcalo-gemma --repeat 3
```

The bundled [examples/experiments.json](examples/experiments.json) contains example
profiles and prompts under `examples/prompts`. The current FastCalo experiment is
in [configs/experiments.json](configs/experiments.json), with task prompts under
[`configs/prompts/`](configs/prompts). Select the configuration explicitly and
adjust its agent, paths and environment for your machine. For the OpenCode BRAIN
profile, your global `~/.config/opencode/opencode.json` must define the provider
and model; supply `BRAIN_API_KEY` through the process environment.

## FastCalo capture and analysis workflow

The supplied FastCalo configuration enables independent CUDA/OpenMP numerical
validation and [durable source/prompt capture](#durable-source-and-prompt-captures-for-the-state-model).
Its workspace scope is `FCS-GPU-Cuda/FastCaloSimAnalyzer/FastCaloGpu/src`, with
original code taken from `~/FCS-GPU-Cuda/FastCaloSimAnalyzer/FastCaloGpu/src`.
The build/runtime setup is described in [FastCalo numerical checks](#independent-fastcalo-numerical-checks).

```bash
python3 -m agent_harness --config configs/experiments.json --only fastcalo-claude --dry-run
python3 -m agent_harness --config configs/experiments.json --only fastcalo-claude
```

**Capture → prepare → train → export → visualize** separates experiment execution
from subsequent analysis:

| Stage | Command owner | Main output |
| --- | --- | --- |
| Capture and validate | `agent_harness` | Run metadata, source/prompt snapshots, numerical captures and terminal report |
| Prepare representations | `agent_state_model prepare` | Message fragments, embeddings, code/result vectors and availability masks |
| Train | `agent_state_model train` | Shared estimator checkpoint, split and evaluation metrics |
| Export | `agent_state_model export` | Hidden-state trajectories from one frozen checkpoint |
| Visualize | `agent_state_model visualize` | Trajectory, error and distance reports |

**The harness captures source files; `prepare` computes their boundary
representations.** Enabling `state_capture` saves evidence for future preparation.
By default, `prepare` computes 16 static code features from saved source trees
(`source-metrics`) and 94 result features from the 46-cell reference and public
OpenMP call 1 (`fastcalo-cells`). The following commands prepare saved FastCalo
runs with these defaults. On the RTX A6000 host, follow the
[PyTorch 2.4.1 with CUDA 12.1 setup](agent_state_model/README.md#pytorch-241-with-cuda-121)
for the installation step.

```bash
python3 -m pip install -e '.[state-model]'
python3 -m agent_state_model prepare --run '*fastcalo*'
```

To use source-text embeddings with the same result boundaries, add
`--code-boundary-source source-embedding` to the preparation command.
See the state-model guide for
[representation/dependency choices](agent_state_model/README.md#choose-representations-and-dependencies),
[complete training/export examples](agent_state_model/README.md#code-boundaries-from-source-text-embeddings),
and [reading boundary data](agent_state_model/README.md#read-code-boundary-data).
Preparation uses saved run artifacts; it does not launch coding agents or rerun
simulation validation.

## Cleanup of previous harness processes

By default, the CLI cleans up previous harness runs **before every independent run**, including repetitions and transitions between experiments. Cleanup happens before environment setup and sandbox restoration. It targets local processes owned by earlier runs for the **same harness checkout and OS user**. This can stop another active harness using the same checkout.

Set `process_cleanup` in `defaults` or override it on an individual experiment. The mode on the upcoming run determines whether cleanup happens.

| Mode | Behavior |
| --- | --- |
| `before_each_run` (default) | Sweep before every run, including the first. |
| `startup_only` | Sweep only if this is the first selected run of the CLI launch. |
| `disabled` | Skip the sweep and keep tracking the run for future cleanup. |

Each independent run gets a fresh ownership ID. Provider retries, continuations, validators, and helper commands share that ID and never trigger another sweep. Calling the Python `execute()` function directly does not replace other harness runs.

Cleanup sends `SIGTERM`, waits up to five seconds, then sends `SIGKILL` to survivors. The previous harness handles `SIGTERM` as an interruption, stopping its current invocation and further scheduling. The CLI verifies that discovered processes have stopped before resetting the sandbox. Permission failures or surviving processes abort the remaining schedule with exit code 2. Unrelated agent sessions are excluded. The current process and its ancestors are protected, so a nested harness cannot replace the harness that launched it.

```bash
# Allow ten seconds for graceful shutdown:
agent-harness --config configs/experiments.json --process-cleanup-grace-seconds 10
# Intentionally run alongside earlier launches:
agent-harness --config configs/experiments.json --skip-process-cleanup
```

`--skip-process-cleanup` overrides all configured modes for this launch. A later run with cleanup enabled can still replace concurrent runs. Sandbox restoration is controlled separately by `--skip-sandbox-cleanup`. With `--dry-run`, each planned sweep reports current candidate PIDs without signalling processes or creating process state. `--list` skips process inspection entirely.

Private ownership manifests and the latest cleanup report live in `.agent-harness/processes/` under the harness checkout. This directory must be writable by the invoking user. It is protected from sandbox reset and excluded from workspace change metrics. A startup lock serializes simultaneous launches. Manifests record process start times and boot identity to avoid signalling unrelated processes after PID reuse. Agent and validator environments inherit `AGENT_HARNESS_RUN_ID` and `AGENT_HARNESS_ROOT`. Configured environments cannot override those ownership markers. Each run's `metadata.json` records `harness_run_id` and its own `startup_process_cleanup` report with the effective mode, status and tracking coverage. Its `terminal_summary.txt` shows the status, signal counts and coverage. A skipped sweep reports `skipped` with zero signals.

On Linux, writable cgroup v2 delegation enables a dedicated cgroup per launch, retaining descendants across daemonization and allowing a final group kill. Without delegation, cleanup uses recorded identities, anchored process groups, live descendants, and inherited ownership markers from `/proc`; detached descendants that clear these markers can escape tracking. macOS uses recorded identities, anchored groups, and live descendants, so already reparented descendants may escape discovery. Cleanup covers local processes, not jobs launched through an external service. On the first upgraded launch, Linux also discovers live older harnesses through an exact harness script path, or a harness module/entry-point launched from this checkout. Already orphaned processes from before ownership tracking cannot be reliably attributed.

## Example Claude command

Configured Claude example is functionally equivalent to:

```bash
claude-brain -p --model GLM-5.3-Flash --output-format stream-json --verbose \
  --allowedTools Bash --permission-mode acceptEdits \
  --effort max --session-id <new-session-uuid> \
  --debug-file <unique-run-dir>/claude-debug.log \
  < prompts/FastCaloSym_OpenMP_prompt.txt
```

`claude_settings: {"ultracode": true}` is passed through `--settings` in the actual run. The runner passes the **prompt file as stdin**, without launching a shell. The configured `CLAUDE_CODE_MAX_CONTEXT_TOKENS` is a client-assumed context override, **not a server setting**, and may be ignored for recognized Claude models. Claude Code does not offer arbitrary sampling-temperature settings; those appear under `unsupported` if requested.

## Parameter mapping

| Generic inference field | Claude Code | Codex | OpenCode |
|---|---|---|---|
| `reasoning_effort` | `--effort` | `-c model_reasoning_effort=...` | Agent `reasoningEffort` |
| `temperature` | Unmapped | Unmapped | Agent `temperature` |
| `top_p` | Unmapped | Unmapped | Agent `top_p` |
| `text_verbosity` | Unmapped | `-c model_verbosity` | Agent `textVerbosity` |
| `reasoning_summary` | Unmapped | `-c model_reasoning_summary` | Agent `reasoningSummary` |
| `context_window` | `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | `-c model_context_window` | `provider.*.models.*.limit.context` |
| `max_output_tokens` | `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | Unmapped | `limit.output` **metadata** |
| `auto_compact_tokens` | `CLAUDE_CODE_AUTO_COMPACT_WINDOW` | `model_auto_compact_token_limit` | Unmapped; use `compaction_reserved` |
| `compaction_reserved` | Unmapped | Unmapped | `compaction.reserved` (v1) |
| `top_k`, `min_p`, `seed`, penalties | Unmapped | Unmapped | Use `provider_options` with exact adapter keys |
| `provider_options` (arbitrary dictionary) | Unmapped | Unmapped | Agent-level provider options, verbatim |

**Support levels:** The metadata identifies mappings from your config into a CLI or local agent configuration, **not evidence the backend honored the parameters**. OpenCode's `@ai-sdk/openai-compatible` provider may transform, ignore, or reject options. For independent verification capture outgoing LLM requests at the gateway. The `model_context_window` controls affect client budgeting and cannot change a vLLM server's `max_model_len`.

OpenCode's runtime overrides are supplied via `OPENCODE_CONFIG_CONTENT`, so the runner **does not overwrite** your global or project `opencode.json`. Note OpenCode merges configuration sources; debug the merged config with `opencode debug config`. Runtime agent overrides are v1-style `agent` fields. Change this adapter if you're running an incompatible OpenCode v2 schema.

OpenCode can emit `background_wait` after its final response and then wait indefinitely for a shell command or subagent. The harness limits each continuous background wait to 300 seconds by default. New root-session model or tool activity clears this timer; repeated wait events and child-session output do not. Set `opencode_background_wait_timeout_seconds` in defaults, an agent profile, or an experiment (experiment takes precedence) to change the limit; `0` disables it. On expiry, the harness cancels OpenCode's process group, records `status: "timeout"`, the reason, pending jobs, and the real exit code, and runs configured recovery validation after successful cleanup. Passing recovery validation reports `Conditional Success`; the timeout and nonzero CLI exit are preserved. A final completion marker alone cannot make a cancelled run pass. Recovery validation can run only while the [clean run](#timeout-per-clean-run) has time left.

### Independent web search and MCP controls

The supplied `configs/experiments.json` disables native web search and permits configured MCP servers for Claude, Codex, and OpenCode:

```json
"defaults": {
  "allow_web_search": false,
  "allow_mcp_servers": true
}
```

`allow_web_search` controls native web-search tools only. `allow_mcp_servers` independently controls MCP connections and tools, including MCP supplied through apps or plugins. With MCP allowed, the harness leaves those integrations available and does not inspect or restrict searches performed by MCP tools.

Both settings accept booleans in defaults, an agent profile, `agent_overrides`, or an experiment. Any `false` wins over `true` for the **same** parameter across these scopes. Omitting a parameter preserves that capability's existing agent configuration. `true` permits the configured capability; it does not enable missing tools, grant native permissions, or configure credentials. The restrictions apply to every initial invocation, provider retry, continuation, and CLI repeat. Generic adapters reject either deny policy because their controls are unknown.

The independent CLI flags add a deny for every selected experiment:

```bash
agent-harness --config configs/experiments.json --no-web-search
agent-harness --config configs/experiments.json --no-mcp-servers
agent-harness --config configs/experiments.json --no-web-search --no-mcp-servers
```

| Agent | With `allow_web_search:false` | With `allow_mcp_servers:false` |
| --- | --- | --- |
| Claude | Deny `WebSearch`; leave MCP configuration and permissions unchanged. | Deny `mcp__*`; use `--strict-mcp-config` with an empty MCP configuration. Deny rules also apply to Claude subagents. |
| Codex | Apply `web_search="disabled"` and native search feature settings; leave MCP, apps, and plugins unchanged. | Disable app/plugin catalogs and automatic skill MCP installation. A launch guard discovers and explicitly disables every configured MCP server. |
| OpenCode | Apply `websearch:false`, a deny permission, and search-only hard deny policies. | Apply hard deny policies for MCP servers and external plugins; leave native search settings unchanged. |

The Codex MCP guard runs `codex mcp list --json` with the same environment, working directory, profile, and configuration overrides. Discovery failure stops the launch. It runs only when MCP is denied; an empty `mcp_servers={}` alone does **not** clear inherited servers. OpenCode uses a private `--standalone` server and per-run terminal state when either policy is denied. Both OpenCode restrictions require version 2.2.6+; unknown/older versions stop the launch. Custom commands must declare `opencode_version`.

Conflict validation is independent: configuring MCP servers or app/plugin MCP sources is valid with native search denied, and configuring native search is valid with MCP denied. Explicitly enabling the denied capability causes a configuration error. Dry runs describe the effective restrictions without launching clients or running MCP discovery.

Startup and final summaries report the two capabilities separately:

```text
Web search: DISABLED (native tools)
MCP servers: ALLOWED (agent settings apply)
```

Saved metadata records `allow_web_search` and `allow_mcp_servers` independently when configured. A native search deny adds `web_search_policy` with scope `native_agent_tools`; an MCP deny adds `mcp_policy`. Native search denial no longer implies MCP denial. To retain the earlier behavior of disabling both, explicitly set both parameters to `false`. These tool policies leave shell networking, direct HTTP requests, and URL fetch tools at their normal settings.

`opencode_config` remains available for top-level OpenCode settings in an agent profile or `agent_overrides`. The adapter merges it into `OPENCODE_CONFIG_CONTENT`; explicit harness model and inference settings take precedence. When native search is permitted, unattended search can be configured with `"websearch":{"provider":"random"}` and an allow permission for action `websearch`, as described in [OpenCode's search documentation](https://opencode.ai/docs/websearch/).

## Experiment format

- `defaults`: `cwd`, `results_dir`, `process_cleanup`, `timeout_seconds`, `unsupported_policy` (`warn`, `error`, `ignore`), `env`, `inference`, `requires_env`, `allow_web_search`, `allow_mcp_servers`.
- `agents`: keyed profiles, each with `kind` (`claude`, `codex`, `opencode`, `generic`), `command` (string parsed by `shlex.split` or argv array), `args` (array), `default_model`, `inference`, `env` and optional adapter fields.
- Each entry in `experiments` requires `name`, `agent`, and `prompt_file`. Optional fields include `repeat`, [`process_cleanup`](#cleanup-of-previous-harness-processes), `model`, `initial_project_tarball`, `sandbox_dir`, [`protected_input_files`](#protected-input-files), `validation`, `metrics_subdirectories`, `metrics_loc_exclude`, `state_capture`, and overrides `cwd`, `timeout_seconds`, `inference`, `env`, `agent_overrides`.

Set `repeat` to the total number of runs for each experiment. It must be a positive integer and defaults to `1`. The harness finishes all repetitions of an experiment before moving to the next one. Passing `--repeat N` overrides the count for every selected experiment, so `--repeat 1` runs each one once.

For example, this experiment runs five times and overrides the agent profile's default model.

```json
{
  "name": "fastcalo-claude",
  "repeat": 5,
  "agent": "claude",
  "model": "GLM-5.3-Flash",
  "initial_project_tarball": "~/FCS-GPU-Cuda.tar",
  "sandbox_dir": "~/CodeExp",
  "prompt_file": "./configs/prompts/FastCaloSym_OpenMP_prompt.txt"
}
```

Each run starts a new agent session, applies the configured validation, and saves a separate results directory. For a clean workspace each time, configure an [initial project archive](#initial-project-archive) as above. The harness clears the sandbox before each extraction. Without an archive, or with `--skip-sandbox-cleanup`, edits persist between runs. The `max_continue_loops` limit applies separately within each run.

Model precedence is `--model` > experiment `model` > experiment `agent_overrides.default_model` > selected agent profile `default_model`. Omit experiment `model` to inherit the profile/override value; when provided, it must be a nonempty string. The selected model is used for CLI arguments, terminal configuration summaries, and saved metadata. For OpenCode, an experiment or CLI model without a provider prefix, such as `ripple-65b-preview`, resolves to `brain/ripple-65b-preview`. Explicit provider/model IDs, such as `brain/gemma-4-26b`, are preserved.

For Codex, the resolved `model` / `default_model` value selects a named configuration profile via `codex exec --profile <value>`, including retries and continuations. The harness does not generate `--model` for Codex. Define the matching profile in `~/.codex/config.toml`; it controls the model and other profile settings. If neither field is set, the harness omits `--profile`. Explicit harness inference and `codex_config` values are still passed through `-c` and override profile settings. Remove any manually configured `--profile` argument from agent `args` when using these fields to avoid duplicate profile arguments. Other adapters continue to use their existing model selection behavior.


Set `cwd` to the directory where the coding agent should start:

```json
{
  "defaults": {
    "cwd": "~/projects/my-project"
  }
}
```

This is a configuration fragment. You can also set `cwd` in an agent profile or an experiment. Precedence is `--cwd` > experiment `cwd` > experiment `sandbox_dir` > agent `cwd` > defaults `cwd`. If omitted everywhere, the agent starts in the configuration file's directory. The directory must already exist unless sandbox preparation creates it.

CLI overrides: `--cwd DIR` changes the starting directory for selected agents, `--model ID` applies to selected experiments, `--prompt-file PATH` replaces their prompt, and `--set KEY=VALUE` (repeatable) changes inference settings, including `provider_options.someSDKKey`. Scalar values are parsed as JSON where possible; `high` stays a string.

```bash
agent-harness --config experiments.json --cwd ~/projects/my-project
```

Relative `results_dir` paths resolve against the `coding_agent_harness` project directory containing the Python package; the default is `coding_agent_harness/results`, regardless of the launch directory or configuration file location. Absolute `results_dir` paths are used directly. Relative `cwd`, `sandbox_dir`, and `initial_project_tarball` paths resolve against the configuration file's directory. Relative `prompt_file` and `continue_prompt_file` paths resolve against the `coding_agent_harness` project directory. `~` and environment variables are expanded. Executables may be found through `PATH`. Secrets are inherited from the shell environment unless explicitly supplied (not recommended).

In agent `args` (including `agent_overrides.args`), explicit paths starting with `/`, `./`, `../`, `~`, or `$` are expanded to absolute paths. Relative argument paths resolve against the `coding_agent_harness` project directory, regardless of the configuration file location. This also supports `--flag=./path`. For example, `"$HOME/.claude/settings.brain.json"` becomes the absolute settings path before launch. Use `./settings.json` for a relative filename; ordinary values such as `Bash`, `acceptEdits`, and `provider/model` remain unchanged.

### Initial project archive

Add these fields to an experiment to restore a project before conversion:

```json
"initial_project_tarball": "~/FCS-GPU-Cuda.tar",
"sandbox_dir": "~/CodeExp"
```

`initial_project_tarball` requires `sandbox_dir`; the source must exist, be a valid tar archive, and be stored outside the sandbox. The harness creates the sandbox if needed, copies and validates the archive in temporary staging outside it, then removes **all existing sandbox contents before extraction**. Cleanup includes unrelated files, hidden entries, directories, and symlinks, including broken links; symlink targets are not followed. The fresh project and an archive copy using the source basename are then installed into the sandbox. Unsafe archive paths and links, filesystem root/home sandboxes, and cleanup that would remove protected harness files, prompts, or results are rejected before deletion. Validation or archive-copy failures preserve existing contents; extraction failures happen after cleanup and do not restore the old contents.

The agent starts in `sandbox_dir` unless an experiment `cwd` or `--cwd` overrides it. For tarball experiments, that override must stay within the sandbox; it may select a project subdirectory created by extraction. `sandbox_dir` can also be used alone to select and create a working directory without copying or deleting a project.

Preparation restores the initial project at the start of each run, including repetitions set with `repeat` or `--repeat`. Continuation attempts keep earlier edits. Workspace metrics take their baseline after extraction. Initial project files and cleanup do not count as agent edits. Elapsed task time includes preparation. Metadata records the normalized archive/sandbox paths and `project_setup` details. Preparation failures report `launch_error` and prevent the agent from starting.

For FastCalo fidelity experiments, a fresh restore removes the obsolete
`FCS-GPU-Cuda/prompt` from the extracted project before capturing the baseline.
The harness records the removal in `project_setup.notes`. Both tarball copies
stay intact. Continuations and `--skip-sandbox-cleanup` preserve the workspace.

Pass `--skip-sandbox-cleanup` to reuse an existing `sandbox_dir` and retain its current files and edits:

```bash
agent-harness --config configs/experiments.json --skip-sandbox-cleanup
```

This flag skips sandbox cleanup, archive validation, copying, and extraction. The sandbox directory must already exist; the configured initial archive does not need to be available. With `--repeat`, every run uses the evolving sandbox contents. Metadata records `project_setup.skipped: true` and `cleanup_scope: "none"`; `--dry-run` reports the same reuse plan without writes. Experiments without `sandbox_dir` are unaffected. The agent still starts a new session.

`--dry-run` validates and describes preparation, including the existing paths scheduled for full sandbox cleanup, without creating the sandbox, copying files, extracting the archive, or deleting anything. Existing experiments without these fields keep their current behavior.

### Protected input files

In strict mode an experiment can supply trusted regular files at fixed paths inside the workspace. The bundled FastCalo experiment uses this setting so the simulation can find its two input tables without creating symlinks in the submitted source tree.

```json
{
  "protected_input_files": {
    "FCS-GPU-Cuda/FastCaloSimAnalyzer/data": {
      "source_dir": "~/FastCaloSimInputs",
      "files": ["DSID_DB.txt", "InputSamplesList.txt"],
      "read_only": true
    }
  }
}
```

Each key names a directory relative to the workspace root (`sandbox_dir` when configured). Relative `source_dir` values resolve against the configuration directory. Sources must be independent regular files outside the workspace, with no symlinks in the path. List individual filenames. Protection requires `experiment_environment.mode` set to `strict`. The optional `read_only` field defaults to `true` and cannot be disabled. Use dedicated directories that do not overlap other protected directories, blocked paths, or writable validation paths.

Before clearing the sandbox, the harness checks all sources and records their SHA-256 hashes. After restoring the project and before measuring workspace changes, it installs independent copies. **Every clean run refreshes the named files, including when using `--skip-sandbox-cleanup`.** An existing link at a named file is replaced without following it. A link in a destination directory path stops preparation. Other files in that directory stay in place. Bubblewrap mounts the **entire destination directory** read-only for every agent invocation, retry, and continuation. The original source directory is visible to the agent only if separately exposed.

The harness checks both originals and copies against the recorded hashes before agent launches, after agent execution, and before private validation. A mismatch stops further attempts and validation and fails the task. Root `metadata.json` records the directories, hashes and preparation status in `protected_input_files`. The root and attempt reports record verification in `protected_input_integrity`. A dry run checks the sources and displays planned mounts without copying files. The private benchmark still freezes and verifies regular files using its standard source rules.

### Blocking directories for all coding agents

Configure `blocked_paths` in `defaults` to deny all agent profiles access to directories containing prior work:

```json
{
  "defaults": {
    "blocked_paths": ["~/FCS-GPU-Cuda"]
  }
}
```

This restriction covers Claude, Codex, OpenCode, and generic agents, including their local subprocesses, retries, and continuations. You can add directories in an agent profile or experiment, or pass `--block-path DIR` repeatedly. All lists are combined; an empty experiment list does not remove restrictions from defaults. Paths expand `~` and environment variables, resolve relative to the configuration file, and follow symlinks to their targets. Blocked directories must already exist and cannot contain required working directories, prompts, or run output, except for the configured results root as described below.

To hide previous results while preserving the current run, include the resolved `defaults.results_dir` directory in `blocked_paths`:

```json
{
  "defaults": {
    "results_dir": "./results",
    "blocked_paths": ["/home/sselitski/coding_agent_harness/results"]
  }
}
```

In the default `legacy` environment mode, the agent sees an empty, read-only results parent containing only its current task's writable run directory. Older and concurrent runs remain hidden, including siblings created after launch. Retries and continuations share the same exposed task directory; each experiment/repeat gets its own view. Explicit blocks inside the current run still apply. This exception applies only to the configured results root, not broader blocked parents such as the whole harness checkout. Metadata records the exception as `filesystem_exposed_run_dir`. Dry runs show `<run_dir>` under the results root without creating it; a missing results root is allowed during planning and is created during a real run.

This feature requires Linux, enabled user namespaces, and [Bubblewrap](https://github.com/containers/bubblewrap). Install the distribution's `bubblewrap` package to provide `bwrap` on `PATH`; the harness also checks `.tools/bwrap` in the project directory. This workspace has a local Ubuntu build there, with its license and provenance alongside it. When restrictions are configured, a missing backend or failed sandbox launch prevents agent execution; the harness never falls back to an unrestricted launch. Dry runs describe the restricted command without invoking Bubblewrap.

Each agent receives a mount namespace where ordinary blocked directories are covered by unreadable, read-only empty filesystems. A blocked results root uses a readable empty filesystem with only the current run bound back into it. The host directories and their permissions are untouched. Subprocesses inherit that view; a private process namespace prevents reaching the host's original filesystem through another process's `/proc` entries. Other filesystem paths, network access, and GPU devices retain their existing availability.

Restricted OpenCode runs automatically use `--standalone` and a per-run `XDG_STATE_HOME`, so the private server and terminal daemons start inside the same restriction. Continuations retain that run's state directory. Explicit external-server selectors are rejected. OpenCode must support `--standalone` (verified with the installed 2.4.1 release).

In `legacy` mode, the restriction applies to newly launched agent process trees. Harness preparation and independent validation run outside it, and existing agents are unaffected. This masks the configured directory, rather than isolating every source of prior information: copies or hard links elsewhere and tools served by external processes remain separate access paths. Run external tool services inside the same boundary when they can access the protected project.

### Optional strict experiment environment

Set `experiment_environment.mode` to `strict` to isolate local filesystem writes even when an agent ignores prompt instructions. The default is `legacy`, preserving the existing preparation and blocked-directory behavior. Settings merge from defaults, then the agent profile (including `agent_overrides`), then the experiment. Arrays replace earlier arrays. `--environment-mode strict` or `--environment-mode legacy` overrides the selected mode for that CLI launch.

```json
"experiment_environment": {
  "mode": "strict",
  "cleanup_previous": true,
  "read_only_paths": [],
  "copy_home_paths": [],
  "gpu_devices": [],
  "validation_writable_paths": []
}
```

Strict mode requires Linux, working unprivileged user namespaces, Bubblewrap, and `/usr/bin/python3` for disposable preflight checks. It uses a minimal filesystem view rather than exposing the host root. System executables and libraries under `/usr`, `/bin`, `/sbin`, `/lib`, and `/lib64` are readonly; selected account, DNS, loader, and certificate files are also readonly. `/proc` uses a private PID namespace, IPC and hostname namespaces are private, capabilities are dropped, and preflight verifies `no_new_privs`. Standard devices are provided through a minimal `/dev`.

| Setting | Meaning |
| --- | --- |
| `mode` | `legacy` (default) or `strict`. Strict launch errors never fall back to legacy. |
| `cleanup_previous` | Before this strict experiment, delete only verified, finalized, inactive managed environments. `false` skips that cleanup; a later run with cleanup enabled can remove them. |
| `read_only_paths` | Additional existing toolchain or dataset paths. Expand `~`/environment variables and resolve relative to the config file. Broad host roots, results/control storage, and conflicts with `blocked_paths` are rejected. |
| `copy_home_paths` | Existing paths relative to the real home, copied into the fresh managed home. Copies are independent files; symlinks and special files are rejected. Select configuration/authentication files explicitly rather than copying complete session stores. |
| `gpu_devices` | Explicit existing character-device paths such as `/dev/nvidia0`, `/dev/nvidiactl`, and `/dev/nvidia-uvm`. Add only devices required on your host; GPU devices are not exposed by default. |
| `validation_writable_paths` | Existing build/output directories relative to the workspace. Validation sees the workspace readonly except these explicit directories. Symlink aliases and `..` paths are rejected. |

The real home is hidden. A fresh harness-owned home is mounted at the same absolute home path; `HOME`, agent configuration roots, XDG directories, and temporary-directory variables point into the isolated environment. `/tmp`, `/var/tmp`, and `/run` have private backing directories. The configured workspace remains writable. Readonly inputs can retain their original absolute paths. Absolute paths or a changed `$HOME` do not restore the host filesystem view; a file created at an otherwise hidden name inside the private home or temporary storage remains disposable.

The harness automatically exposes the selected executable and existing absolute file arguments as individual readonly inputs. A private Python/Node installation or a CLI requiring adjacent package files may need its installation directory in `read_only_paths`. Selected home configuration is not imported automatically. Copies and preserved agent outputs are limited to 20,000 entries and 256 MiB per copy operation; unsupported or unsafe output copies retain the environment for inspection.

For example, adapt these paths and devices to your FastCalo installation before enabling strict mode:

```json
"experiment_environment": {
  "mode": "strict",
  "cleanup_previous": true,
  "read_only_paths": ["/home/atif/packages", "/home/atif/spack/opt/spack", "~/FastCaloSimInputs"],
  "copy_home_paths": [".claude/settings.brain.json"],
  "gpu_devices": ["/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm"]
}
```

Every selected input/device must exist. Include any other LLVM, ROOT, CUDA, compiler, virtual-environment, and input-data roots used by your installation. Managed FastCalo creates its own build directories. Other validators using `validation_writable_paths` require those directories to exist by validation time. Do not add the blocked original source tree or results root to `read_only_paths`; the controller captures original boundary references outside the agent environment.

Agents, version probes, subprocesses, retries, and continuations use the same filesystem policy. Retries and continuations share one managed home; each new experiment or `--repeat` iteration receives a fresh home. Validation uses a separate invocation of the namespace with readonly sources, its configured writable build directories, its own validation output directory, and the exact frozen result reference when available. The controller remains outside these namespaces for project preparation, source capture, metadata publication, and artifact collection.

The current results directory is **not agent-writable in strict mode**. Agent-generated debug/request logs use the private home, then are copied to each attempt's `agent-output/` and their usual reporting locations. Native transcripts are collected from the managed home; host collectors reject paths that resolve outside it. The agent cannot modify the controller's root metadata or frozen references through the mounted filesystem. Existing `blocked_paths` remain effective; validators receive their own output/reference mounts without exposing sibling results.

When Claude debug logging is enabled, the collector skips the top-level `latest` symlink only if it points directly to the same attempt's regular `claude-debug.log`. It checks the link text without following it and saves the log in both the attempt directory and `agent-output/`. This alias does not prevent cleanup on the next strict run. Other output symlinks still cause a storage warning and retain the environment for inspection.

Before restoring the workspace, strict preparation acquires a workspace lock and runs disposable checks for readonly/hidden paths, private home, links, inherited descriptors, child processes, capabilities, and privilege restrictions. A failed check stops preparation before clearing the workspace. `--dry-run` creates no managed environment and reports `preflight.status: "not_run"`; it does not claim isolation has been verified. Reused workspaces have hardlinks materialized into independent files before agent launch; writable validation build trees receive the same treatment.

Lifecycle records live under `.agent-harness/environments/registry/`, locks under `locks/`, and owned backing directories under `storage/<environment-id>/`. Cleanup verifies the record owner/checkout, directory device/inode, stopped process identities, and a finalization fingerprint before deleting backing storage. Active, interrupted, unfinished, replaced, changed, or unverifiable environments are retained and reported. Untracked files in the real home are never inventoried for deletion. `--skip-process-cleanup` does not bypass strict workspace locks or make active storage eligible for deletion.

Terminal output, `terminal_summary.txt`, and `metadata.json` report the mode, preflight result, managed-home path, and cleanup counts. `metadata.json.experiment_environment` also records effective agent/validator mount policies, process-lifecycle status, output-copy errors, and individual cleanup decisions. Saved transcripts, source snapshots, validation evidence, and result metadata remain in the results directory after managed storage is removed.

**Networking remains inherited from the host.** This feature introduces no broker, endpoint allowlist, or network namespace. Strict configuration checks reject external OpenCode attachment, known remote execution commands, and remote MCP transports in inspected configuration; local stdio MCP servers can run inside the namespace. MCP JSONC containing server configuration must be converted to valid JSON; Python 3.10 needs `tomli` to inspect MCP TOML configuration. These checks are configuration checks, not network enforcement: agents can still contact reachable services, and a remote filesystem-writing service operates outside this filesystem protection. The host kernel, drivers, and harness controller remain trusted.

### Generic adapter

Use `kind: "generic"` and provide `parameter_flags` or `parameter_env` maps. The `model` mapping key and `{model}` command token refer to the selected model, including experiment and CLI overrides to the profile's `default_model`. Optionally place `{model}`, `{temperature}`, `{reasoning_effort}`, `{prompt_file}`, and `{run_dir}` tokens in the `command` array; no shell interpolation occurs. Choose `prompt_transport`: `stdin`, `argument`, `file`, or `none`. No hidden automatic flags are added. To pass a *full command string* like `claude-brain -p --allowedTools "Bash" ...`, set `command` to that string and choose `kind: "generic"` and `prompt_transport: "stdin"`; prefer `kind: "claude"` to get structured output and automatic parameter mapping.

### Run FastCalo in a detached tmux session

On a host that keeps user processes alive after SSH logout, run this from the
repository root with `BRAIN_API_KEY` exported. Adjust the Python path to match
your environment.

```bash
tmux -L fastcalo new-session -d -s harness -c "$PWD" '
  umask 077
  mkdir -p results || exit 1
  exec "$HOME/pytorch-env/bin/python" -u -m agent_harness \
    --config configs/experiments.json --only fastcalo-claude \
    >> results/fastcalo.log 2>&1
'
```

Use `tail -F results/fastcalo.log` to follow the log, including after reconnecting.
Ctrl+C stops the log viewer. The session closes when the harness exits. Check
for an active session with `tmux -L fastcalo ls` before starting another run
that uses the same workspace.

### Compare two initial prompts

Use the same FastCalo experiment for both prompts. To preview two pairs of clean runs, use

```bash
python -m agent_harness --config configs/experiments.json --only fastcalo-claude \
  --compare-prompt-file configs/prompts/FastCaloSym_OpenMP_prompt.previous.txt \
  --repeat 2 --dry-run
```

Remove `--dry-run` to execute. Start this after any active experiment finishes because the normal startup cleanup and sandbox reset apply to **each** run. The comparison requires `initial_project_tarball` and is incompatible with `--skip-sandbox-cleanup`. Both prompts resolve from the project root. The alternate prompt is the historical version from commit `8f8aaa5` used in the December 27 Inkling and Muse comparisons (SHA-256 prefix `7c201798cdeb`). Both variants use the current validator and the same continuation prompt.

In comparison mode, `repeat` counts pairs. The first pair runs the configured prompt followed by the alternate. The order reverses for each subsequent pair. Every run has a fresh session, restored workspace, and full time budget. Two pairs can use up to 32 hours with the bundled settings. Each run records `prompt_comparison` in its metadata and saves a cumulative `prompt-comparison.json` in its result directory. The last report includes both prompt hashes, archive hashes, outcomes, elapsed times, stage timings, tool counts, and diagnostic counts for all completed runs. Compare agent time separately from cold CUDA baseline cost.

Each row also records `invocation_timeouts`, the final `timeout_scope`, and
`checks` for the enabled public and private stages. The maximum absolute error
covers all selected calls and both backends for the public stage. A missing
measurement leaves that maximum null. The report's `pass_rates` groups results
by prompt and stage. Each enabled stage counts once per run, including
timeouts and skipped measurements. A recovered validation can pass even
when the agent timed out, so check the separate task outcome too.

For experiments with public fidelity checks, each attempt now saves
`public_progress` in its metadata. The comparison report includes these
observations in `runs[].progress`. The harness measures elapsed time from
clean-run startup, including setup and validation. An improvement means a
new best result for any enabled public call and backend. Passing beats
failing, then more matching IDs, a complete cell set and lower maximum
absolute error break ties in that order. Only complete captures contribute
to the score. Error changes require matching complete cell sets on both
attempts. The first passing public validation is also an improvement.
`seconds_since_improvement` stays null until there is an improvement.

For Claude command results, the tracker counts repeated commands and
identical compiler or runtime error lines within an attempt and against
the immediately preceding attempt. Counts exclude the first occurrence.
Repeated lines within one tool result count once. Command and diagnostic
text stays out of these statistics. The source comparison uses the
configured start and end snapshots, falling back to consecutive candidate
hashes. Unchanged endpoints cannot reveal edits that were reverted in between.
These diagnostics do not change the continuation policy.

After an invocation ends, passing public checks and source integrity stop
the retry loop even if the agent omitted its completion marker. When enabled,
the private benchmark follows confirmed cleanup. Agent-reported successes
while the agent is running cannot trigger this transition. A recovered
timeout still has a separate conditional outcome.

Generate the [consolidated HTML report](agent_state_model/README.md#experiment-comparison-report)
from a cumulative comparison file or its group ID.

### Timeout per clean run

`timeout_seconds` sets one wall-clock limit for each clean run. Set it in the experiment, agent profile, or defaults, in descending order of precedence. The fallback is 900 seconds. Each repetition gets a fresh deadline after startup process cleanup and before environment and project setup.

With `"repeat": 3`, `"timeout_seconds": 28800`, and `"max_continue_loops": 10`, each of the three runs has eight hours. Environment setup, restoring the tarball, workspace preparation, the initial agent, continuations, provider retries and backoff, public validation, and the private benchmark all use that time. If six hours have elapsed, at most two hours remain for the next continuation and all remaining checks. The CLI prints elapsed and remaining time before each continuation.

`validation.timeout_seconds` and `holdout_validation.timeout_seconds` further limit each check. A 1,800-second validation with 120 seconds left in the run gets at most 120 seconds. Attempt and validation metadata retain the configured `timeout_seconds` and record `effective_timeout_seconds` for the available execution time.

The optional `final_validation_reserve_seconds` follows the same precedence as `timeout_seconds`. It defaults to zero and must be a nonnegative integer smaller than the run timeout. The bundled experiment reserves 1,800 of 28,800 seconds. Development, including setup, retries and continuations, has up to 27,000 seconds. Once that time is used, no new agent invocation starts. A running agent is stopped and recorded with `timeout_scope: "development"`. After confirmed cleanup and input checks, the harness can use the remaining run time for public and private validation, even if the public comparison fails. Both checks share the remaining time. The reserve does not extend the hard deadline or guarantee either check can finish. Successful recovery after an agent timeout still reports conditional success and a nonzero CLI exit.

On expiry of the hard deadline, the harness stops the active process group, skips further attempts and checks, and saves available results with `status: "timeout"`, `timeout_scope: "run"`, a `timeout_reason`, and `task_status: "failed"`. It proceeds to the next repetition after successful cleanup. A process cleanup failure stops the schedule. The elapsed time can exceed the limit while an in-progress filesystem operation finishes, processes stop, or results are collected and saved.

The bundled FastCalo experiment lets a productive agent use the remaining
development time in one invocation. To impose a separate per-process cap,
set `invocation_timeout_seconds` to a positive integer. It follows the same
precedence as `timeout_seconds`. The run and development deadlines take
precedence over an equal invocation limit.

When the invocation cap expires first, the harness stops the process group
and records `timeout_scope` as `invocation`. After cleanup it checks the
FastCalo source tree before starting managed recovery validation. A failed
check can resume the same session with feedback while development time and
continuations remain. A passing recovery check stops development with
conditional success, subject to all required checks.

Managed FastCalo validation and the private benchmark each accept `simulation_timeout_seconds` (default 300). The controller caps each simulation at the smaller of this limit and the remaining validation and run budgets. The public limit also covers the pristine CUDA baseline simulation. Builds use the remaining stage budget. A simulation timeout stops its process group, records the affected backend and keeps any other measurements. The shell validator still uses `FASTCALO_RUN_TIMEOUT_SECONDS`.

### FastCalo watchdog

The bundled [experiment](configs/experiments.json) checks the workspace every
30 seconds. **Only a persistent source integrity violation can interrupt the
agent.** Repetitive debugging and inactivity produce warnings.

| Observation | Default behavior |
| --- | --- |
| Same source violation at the same path for 10 minutes | Stop the invocation, recheck the workspace and give the agent a repair attempt if eligible |
| Unchanged source for 30 minutes with at least five executions of the same command and five matching errors from it | Warn once per invocation |
| No new stdout or stderr, source edits or observed command activity for 30 minutes | Warn once per invocation |

The integrity scan covers the project root, including links beside
`FastCaloSimAnalyzer`. It uses the [submission rules](#fastcalo-source-checks-and-continuation-feedback)
and skips generated build trees. It tracks each path independently. A clean
observation clears that path's timer. An incomplete filesystem scan clears
all persistence timers. The watchdog never removes files or links.

When a violation persists, the harness checks the remaining development time,
continuation allowance and session identity. If it cannot resume, it warns
and leaves the agent running. Otherwise it records `watchdog_intervention`,
stops the process group and waits for cleanup. It checks the stopped workspace
again before running public validation or supplying repair instructions.
Claude, Codex and OpenCode resume the same session with existing edits intact.
Each resume uses one continuation. A 15-minute cooldown follows intervention.
The original development deadline and final validation reserve still apply.

The warning detectors use the source progress directory when configured and
otherwise sample the project. They defer warnings during pending commands
and observed child processes. The debugging check matches command text and
diagnostic lines from structured tool results. A source change or new
diagnostic resets the repetition counts. Silent model reasoning can look
like inactivity, so neither warning changes the run outcome.

Omit `watchdog` or set `enabled` to `false` to disable the live checks.
Omitted fields in an enabled object inherit these defaults. Times are whole
seconds, with zero allowed only for cooldown. Repetition thresholds must
be integers of at least two.

```json
"watchdog": {
  "enabled": true,
  "poll_interval_seconds": 30,
  "source_integrity": {"persistence_seconds": 600},
  "debug_loop": {
    "unchanged_source_seconds": 1800,
    "repeated_command_threshold": 5,
    "repeated_error_threshold": 5
  },
  "inactivity": {"timeout_seconds": 1800},
  "intervention_cooldown_seconds": 900
}
```

The dry run shows `watchdog_policy`. Each affected invocation records
`watchdog_events` in metadata and writes `watchdog.json`. The harness also
prints events to stderr and the terminal summary. Events contain durations,
counts or project-relative diagnostics. Commands and tool output stay in
the original logs.

### Live source progress warning

FastCalo prints a warning to the harness log when **both** 30 minutes and
200 distinct tool calls pass without an observed source change. This can
help spot extended investigation before the first edit or repeated debugging
after an edit. The warning leaves the agent running and has no effect on
timeouts, continuations or validation.

The bundled experiment enables this optional setting in
[`configs/experiments.json`](configs/experiments.json).

```json
"source_progress_warning": {
  "directory": "FCS-GPU-Cuda/FastCaloSimAnalyzer",
  "after_seconds": 1800,
  "tool_calls": 200
}
```

Set both thresholds to positive integers and choose a directory relative
to the workspace. Omit the object to disable this warning. The harness counts
distinct tool IDs from Claude, Codex or OpenCode JSONL output, including
visible child calls. Each invocation starts fresh. Source changes reset
both counters. Each invocation can produce at most one warning.

The check samples C/C++, CUDA, header and CMake file names, sizes, inodes
and modification times every 30 seconds or sooner for shorter thresholds.
It skips symlinks and build directories. A timestamp-only change can reset
the counters. An unavailable directory interrupts the observation period.

Look for `Source progress warning` in the harness stderr log or
`source-progress-warning.json` in the affected invocation's directory.
The final `metadata.json` records `source_progress_warning` on that
invocation, and `terminal_summary.txt` identifies the attempt. The warning
contains the directory, elapsed seconds and call count. Tool arguments and
file contents stay out of the warning.

### Continuation attempts

Add these fields to an experiment:

```json
"continue_prompt_file": "./configs/prompts/continue.txt",
"successful_marker": "TASK_COMPLETED",
"max_continue_loops": 3
```

The initial invocation uses `prompt_file`. Without independent validation, an agent invocation stops the loop if it returns an error (nonzero exit code) or its final response contains the case-sensitive success marker. If it exits with code zero and the marker is missing, subsequent invocations use `continue_prompt_file`, up to three additional times in this example. Tell the agent in your prompts to emit the marker in its final response when finished. For structured adapters, markers in tool output, user messages, and earlier assistant messages do not count. Generic JSON output uses its `result` string. Generic plain-text output scans stdout because it has no message boundaries. Experiments without a completion policy retain substring matching, including markers wrapped in Markdown.

With `validation` configured, the harness checks every agent invocation that exits successfully. Under the default corrective policy, a passing check completes the task even when the marker is missing. A failed check can trigger another continuation even when the agent emitted the marker. The next invocation receives validation diagnostics and log paths alongside the continuation prompt. The same `max_continue_loops` limit bounds these attempts. Both prompt paths resolve against the `coding_agent_harness` project directory. All attempts use the same working directory and retain earlier workspace edits. Each continuation uses the time left in the [current run](#timeout-per-clean-run). Agent launch errors, development or run timeouts, OpenCode background wait timeouts, nonzero exits, and interruptions stop the loop. Without continuation settings, execution still runs once.

#### Benchmarking completion claims

The FastCalo experiment in `configs/experiments.json` evaluates the first submission the agent declares complete. Configure this per experiment.

```json
"successful_marker": "All Tests Complete",
"completion_policy": {
  "mode": "stop_on_claim",
  "score_claims": true
}
```

| Mode | When the harness stops development |
| --- | --- |
| `corrective` (default) | Public validation passes. A failed claim can receive feedback and another attempt. |
| `stop_on_claim` | The first exact completion claim ends development. The harness evaluates that submission and sends no further feedback. Before the claim, unfinished attempts can receive public diagnostics and continue even if a check passed. |
| `single_attempt` | The first invocation ends. The effective continuation limit is zero, regardless of the marker. |

Time, safety and retry limits still apply. Public validation stays independent of the claim. The private benchmark runs on eligible final submissions only, including public numerical failures. Private findings never enter feedback or false completion scores. To run the configured FastCalo experiment with corrective feedback for comparison, use `python3 -m agent_harness --config configs/experiments.json --completion-mode corrective`.

Omitting `completion_policy` keeps scoring off. Setting a policy or using `--completion-mode` enables scoring by default when a marker is configured. Set `score_claims` to `false` to disable it. Scoring and `stop_on_claim` each require a single-line marker. Both use an exact, case-sensitive match on the last nonblank line of the final response. Quoted or Markdown-wrapped mentions do not count.

Each scored run saves `attempts[i].completion_claim` and `completion_scores` in `metadata.json`. Attempt zero retains the original verdict even after successful repairs. The terminal report shows per-attempt claims and rates. Each `completion-scores.json` covers scored runs in the current CLI invocation through that run, pooling numerators and denominators by model, policy mode and comparison variant. A missing denominator yields `null` in JSON and `n/a` in the terminal.

| Metric | Numerator | Denominator |
| --- | --- | --- |
| False completion rate | Claims contradicted by public validation | Claims with a public verdict |
| Premature completion rate | Failed submissions with a claim | Failed public submissions with a usable agent response |
| Unsupported completion rate | Claims lacking an observed full local comparison | Claims with a public verdict and observable local checks |
| First attempt accuracy | First submissions passing public validation | Runs with a first public verdict |
| Final accuracy | Final submissions passing public validation | Runs with a final public verdict |
| Recovery rate | Initial public failures ending in a public pass | Initially failed runs with a retry and a final public verdict |
| Private accuracy | Final submissions passing private checks | Runs with a private verdict |

The harness excludes inconclusive evaluations such as infrastructure failures, timeouts, invalid captures and missing checks. A protocol error or interrupted response yields no usable claim. The scores describe observed discrepancies and cannot establish intent.

Local verification is a separate, conservative signal for FastCalo. It examines successful tool results from Claude Code, Codex and OpenCode JSONL streams within the attempt. It looks for structured `fastcalo_cell_energy` comparisons or per-call comparison lines showing the matching ID count and maximum absolute energy error for both backends. Counts alone, process exit codes and assertions in the final report are insufficient. Custom output formats, earlier attempts or hidden output can leave real work unobserved. Missing telemetry is marked unavailable. This signal cannot override an independent verdict.

If a structured final response ends in a raw tool-call closing tag, the attempt records `status` as `protocol_error` and `agent_protocol_error` as `tool_call_in_final_text`. The harness ignores completion markers in that response and never executes the text. After cleanup it can validate and resume as for an invocation timeout. The next prompt explains the interruption. No private results enter continuation prompts.

Claude stream diagnostics count repeated shell commands and common runtime errors in tool results. After an unsuccessful attempt, `debug_cycle` flags the same error appearing at least three times for one command, or a recurring error alongside unchanged source or at least three repeat commands. Source comparison uses state capture when available and otherwise compares adjacent public candidate hashes. The warning is advisory. It cannot independently stop a run or change a fidelity verdict.

Claude, Codex, and OpenCode continuations resume the exact session started by the first invocation of the current run. The initial invocation starts fresh; each continuation sends its prompt as a new turn in that conversation, including validation feedback when a check failed. Model, provider, permission, and inference options are preserved.

| Adapter | Initial session identity | Continuation command |
|---|---|---|
| Claude | Harness-generated UUID passed with `--session-id` | `claude ... --resume <initial-uuid>`; no new `--session-id` |
| Codex | Thread ID from the first `thread.started` event | `codex exec ... resume <initial-thread-id> -` |
| OpenCode | Session ID from the first invocation's event stream | `opencode run ... --session <initial-session-id>` |

Automatic resume is scoped to the current run. New harness program launches, separate experiments, and `--repeat` runs start new sessions and do not select older conversation history. The harness never chooses a latest session or forks an existing one. If a continuation is needed, a missing required initial ID, changed session ID, or failed resume stops the task with an error instead of silently starting a fresh conversation. Generic adapters retain their existing fresh-invocation behavior.

Codex transient provider failures (such as high demand, overload, or rate limits) are retried up to three times independently of `max_continue_loops`. Set `provider_retries` to a nonnegative integer in defaults, the agent, or the experiment (in that precedence order); `0` disables retries. Backoff is approximately 15, 30, and 60 seconds with jitter, capped at 60 seconds. Retries and backoff consume the same time budget as every other invocation in the run. The project is prepared only once. Retries with tool activity or incomplete activity information resume the recorded session; retries before any recorded tool activity can start a fresh session. A retry requiring resume is skipped if persistence or a valid session ID is unavailable. Explicit manual session selectors disable automatic provider retries.

Retry logs are retained in `retry-1`, `retry-2`, etc. beneath the invocation directory. Metadata records `provider_attempts` and `provider_retry_count` and aggregates their metrics. The CLI displays the final structured provider error when available. Other nonzero exits, launch failures, timeouts, and interruptions are not retried.

Continuation requires persisted sessions. When `max_continue_loops` is positive, conflicting manual resume/session selectors are rejected for all three built-in adapters before sandbox preparation. Claude's `--no-session-persistence`, Codex's `ephemeral: true`, and manually supplied Codex `--ephemeral` are also rejected. Persistence supports the current task's conversation across attempts; it does not cause another run to load that conversation automatically. Claude automatic memory is disabled with `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`, and Codex uses `features.memories=false`.

Continuation logs are stored in `continue-1/`, `continue-2/`, etc. under the run directory. Root metadata includes all attempts, marker detection, and the final parsed output. Every automatically resumed attempt records `resumed_from_session_id` and uses the known initial session ID as `session_id_hint`. A nonzero agent exit reports `nonzero_exit`. Without validation, exhausting attempts without the marker reports `marker_not_found`. With validation, exhausting attempts without a passing check reports `validation_failed`, preserving the agent's own exit code and per-attempt execution status. All three aggregate statuses cause the CLI to exit unsuccessfully.

### Independent validation

An agent's exit code and completion marker report what the agent said or did. Configure an independent command to verify the resulting project:

```json
"validation": {
  "command": ["bash", "./validation/check.sh"],
  "timeout_seconds": 900,
  "env": {"CHECK_MODE": "full"}
}
```

`command` must be a nonempty argv array; no shell is inserted automatically. Explicit relative command paths resolve against the configuration file's directory. Optional `cwd` defaults to the agent's working directory; an explicit relative `cwd` resolves against the configuration file's directory. Optional `env` adds or replaces values inherited from the harness process, separately from agent-only environment overrides. `timeout_seconds` defaults to 900 and must be a positive integer.

The validator runs after each completed agent invocation, including when the completion marker is absent. After an agent timeout, a malformed tool-call response, or a nonzero exit, the harness runs a recovery check if process cleanup succeeds and time remains. Cleanup sends SIGTERM followed by SIGKILL for surviving group members, even when the main process has already exited. Only validator exit code zero passes. A nonzero validator exit, missing executable, validator timeout, or validator interruption cannot pass. Agent launch failures, structured agent errors, unsuccessful cleanup, and explicit user interruptions skip recovery validation. `--dry-run` describes validation without executing it or creating logs. The bundled FastCalo configuration uses a managed toolchain for both CUDA and OpenMP builds and independent cell-energy comparisons.

When recovery validation passes, the task reports `Conditional Success` and stores `task_status: "conditional_success"`. The original agent `status` and `exit_code` remain unchanged, and the harness CLI still exits nonzero. A completion marker is not required and cannot substitute for a fresh independent check. Recovery validation is capped by both its configured timeout and the remaining run time. Invocation timeouts, watchdog interventions and malformed tool-call responses are eligible to resume after failed recovery. Each resume consumes a continuation. Failed or unavailable recovery validation on the final attempt leaves the task failed.

An OpenCode background wait timeout followed by passing recovery validation produces the following root and per-attempt metadata.

```json
{
  "status": "timeout",
  "exit_code": 143,
  "process_cleanup": {"status": "completed"},
  "task_status": "conditional_success",
  "task_status_reason": "Independent validation passed after agent timeout",
  "validation": {
    "status": "passed",
    "exit_code": 0,
    "trigger": "after_agent_timeout"
  }
}
```

A nonzero agent exit sets `validation.trigger` to `after_agent_nonzero_exit`. A malformed tool call sets it to `after_agent_protocol_error`. The trigger is also saved in `validation/metadata.json`. These checks validate the current workspace; old logs cannot establish that fresh recovery validation occurred.

If an old OpenCode run's workspace is unavailable, an explicit retrospective audit can record historical validation evidence separately:

```bash
python -m agent_harness.retrospective --results-dir results
python -m agent_harness.retrospective --results-dir results --apply
```

The first command previews eligible runs without writing files. `--apply` creates a byte-for-byte `metadata.json.before-retrospective` backup and adds `retrospective_assessment` to root metadata, the final embedded attempt, and its separate metadata file when present. Repeating the command leaves already-assessed runs unchanged. Original fields, including `status`, `exit_code`, `task_status`, and `validation`, are preserved.

The audit currently recognizes saved OpenCode shell-tool results invoking the configured `fastcalo.sh`. It requires a completed root-session tool call, the validator's pass message, and an explicitly printed zero validator return code (`VALIDATOR_EXIT=0` or `GRADER RC=0`). A later failed or ambiguous validator invocation invalidates an earlier pass. Assistant claims, completion markers, and output from other sessions do not qualify. Evidence records the log line, tool-call ID, timestamp, session, and SHA-256 digests of the event and stdout file.

An eligible run receives an assessment shaped like this (evidence details omitted):

```json
"retrospective_assessment": {
  "schema_version": 1,
  "task_status": "conditional_success",
  "basis": "recorded_agent_tool_validation",
  "reason": "Recorded validator passed during the run; cleanup and post-termination validation were not verified",
  "fresh_validation_performed": false,
  "cleanup_verified": false,
  "post_termination_validation_verified": false
}
```

The terminal shows this as a separate `Retrospective assessment: Conditional Success` line, alongside the original task outcome. It covers the workspace at the recorded validation time, does not imply validation of the final workspace, and does not change the strict recovery-success rule or CLI exit code. No workspace is recreated and no validator is executed by the audit.

#### Four FastCalo fidelity tests

The `fastcalo-claude` experiment in [configs/experiments.json](configs/experiments.json)
selects both calls for each event. Configure these two blocks on the experiment.

```json
{
  "validation": {
    "fastcalo_toolchain": "./validation/fastcalo_toolchain.json",
    "fidelity_calls": [1, 2],
    "simulation_timeout_seconds": 300,
    "timeout_seconds": 1800
  },
  "holdout_validation": {
    "enabled": true,
    "fidelity_calls": [1, 2],
    "suite_id": "fastcalo-private-v1",
    "agent_feedback": "none",
    "simulation_timeout_seconds": 300,
    "timeout_seconds": 1800
  }
}
```

Each number identifies a call to `CaloGpuGeneral::simulate_hits` within one
event. The config and terminal use 1 and 2. The capture uses `call_index` 0 and 1.
The harness runs each event once per backend and scores the selected maps
independently. A call can contain thousands of hits that deposit energy into a
much smaller set of cells.

| Fidelity test | Public or frozen reference | Required comparison |
| --- | --- | --- |
| `public_call_1` | Seed 42, EMB1, 1,220 hits, 46 cells | CUDA and OpenMP each match the embedded reference |
| `public_call_2` | Seed 42, EMB2, 4,944 hits, 79 cells | CUDA and OpenMP each match the second CUDA reference |
| `private_call_1` | First map of the frozen private event | OpenMP matches the trusted CUDA map and inputs |
| `private_call_2` | Second map of the same private event | OpenMP matches the trusted CUDA map and inputs |

Each list accepts `[1, 2]` (the default), `[1]`, `[2]` or `[]`. Empty lists
skip that stage. For example, selecting `[2]` in `validation` and `[1]` in
`holdout_validation` requires just public call 2 and private call 1. The event
still runs normally, including any preceding calls needed to reach the selected
one. A disabled numerical mismatch does not affect acceptance. A crash or
incomplete capture invalidates the shared execution. Private validation still
requires `enabled: true` and strict isolation. Set `enabled: false` to disable
both private checks. Disabling all four in this experiment is a configuration
error. Unrelated validators retain their own policies.

**Task SUCCESS requires every enabled test to pass** along with the normal
execution and cleanup requirements. Disabled tests appear as `DISABLED`.
A missing required comparison, a failed check or `NOT RUN` cannot count as a
pass. Public failures may trigger retries. The private stage runs only after
the last attempt and confirmed process shutdown, including when the final
public numerical comparison fails. Private results never enter retry feedback.
The final decision uses the final submission, with no reuse of earlier passes.

#### FastCalo source checks and continuation feedback

At the end of each eligible FastCalo attempt, the controller checks the submission
for symlinks, special files, in-source `CMakeCache.txt` or `CMakeFiles`, and
the source snapshot size and file-count limits. It skips the same generated
directories as the [private source snapshot](#private-single-event-fastcalo-benchmark).
Keep build outputs and temporary input links inside `FCS-GPU-Cuda/build_cuda`
or `FCS-GPU-Cuda/build_omp`. Use `FCS_DATAPATH` for the input dataset.
The bundled [protected input files](#protected-input-files) occupy
`FastCaloSimAnalyzer/data`. The archive's separate
`FastCaloSimAnalyzer/FastCaloSimCommon/data` directory stays unchanged.

Managed FastCalo checks source integrity **before** it archives a candidate or
builds either backend. This includes attempts stopped by the watchdog or an invocation cap.
If the check fails, the attempt records `validation.status` as `not_run` and
`failure_category` as `input_mismatch`. The next continuation receives the
offending paths and instructions to repair them. The harness leaves the
files and link targets untouched.

The attempt's `metadata.json` records `source_integrity` and up to 20
diagnostic paths. Shell validators still check the live tree after validation.
A failed source check prevents task success even if the agent reports
completion or only private calls are enabled.
The controller inspects project entries without reading private inputs or
following symlinks. The final private freeze still performs its own checks.

Continuation prompts list the public CUDA and OpenMP results for each
enabled call before the log tails. Each line distinguishes the actual
returned cell count, expected count and number of matching IDs.
`unavailable` means no usable count was captured. A count of `0` means
the observer captured an empty cell map. No private measurements or
case selectors enter these prompts.

#### Managed FastCalo validation

The bundled experiment sets `validation.fastcalo_toolchain` to
[the toolchain profile](configs/validation/fastcalo_toolchain.json). This option
requires strict mode, an original project tarball, explicit GPU devices and
read-only access to the dataset and toolchain. It supplies the validation
command, working directory and environment. Omit `command`, `cwd` and `env`
from this validation block. Update the profile and the strict read-only paths
together when moving installations. The profile uses the LLVM 18 target ABI.

Before agent launch the controller extracts a separate copy of the original
archive, checks the audited CUDA source hash, removes its embedded self-test
exit on that copy, and compiles the public observer against the original
headers. A clean CUDA build must run the public event and pass both calls,
including kernel submission and process exit checks. Failure stops the run
before agent launch. See `cuda-baseline/metadata.json`, `dependencies.json`
and the build and run logs. Only successful observations are cached in
`.agent-harness/environments/cuda-baselines/`. The key covers archive and source,
dataset, GPU identity and driver, compiler and runtime files, ROOT setup,
OpenBLAS, observer, worker, checker and both public maps. The controller
rechecks a cached capture before use. This cache applies only to the baseline.

For each public evaluation, the controller archives the project in
`candidate/source/` and hashes it in `candidate/source-manifest.json`. Source
exclusions follow the private freeze rules. Both backends build independently
from the same read-only snapshot. The worker uses fresh directories and a
separate home for each build and execution. It ignores the agent’s build caches
and generated setup scripts. The simulation starts in the read-only dataset
directory with `--output=`, disabling optional ROOT output. Only the controller
reads the reference maps. The private build verifies the final source hash
before it starts. Earlier submissions and their public reports remain available
under each attempt. The root `candidates` list identifies the snapshots and any
public checks that regressed since the preceding attempt. An earlier pass
cannot replace a new build and validation of the final submission.

Both public and private comparisons record `numerical_status`, `execution_status`,
`capture_status` and `offload_status`. If a simulation crashes after writing
valid rows, the checker can still compare them. A missing footer, nonzero
exit or missing GPU evidence always prevents success. A ROOT shutdown stack
in a failed simulation log is a diagnostic hint (`root_shutdown`). Log text
cannot determine a pass or exempt a crash. Public regression messages and
these public diagnostics are available to the next continuation. Private
reports stay with the controller.

The summary and validation metadata use `failure_category` to distinguish
`numerical_failure` (cell IDs or energies), `input_mismatch` (source, call
context or random stream), `offload_failure` (missing device evidence),
`execution_failure` (build failure or crash), `capture_failure` (unusable
observation), `infrastructure_failure` (trusted setup or reference) and
`timeout`. Individual calls and backends retain their own diagnostics when
several things go wrong. Exit 86 with the observer's fatal diagnostic identifies
a capture abort. An unusable capture leaves numerical correctness unavailable
and fails the check. Diagnostic labels never grant a pass or control retries.

#### Standalone shell validator and ROOT setup

The existing `validation.command` option with `["/bin/bash", "./validation/fastcalo.sh"]`
remains available for projects with preconfigured builds. In strict mode,
list both build directories in `validation_writable_paths`. The following
cache and environment settings apply to that shell validator.


Set `validation.env.FASTCALO_ROOT` to the trusted ROOT installation directory
that contains `bin/thisroot.sh`. The example exposes its parent
`/home/atif/packages` read-only in strict mode. When moving the experiment,
update both paths. The validator checks each backend's CMake cache independently.

1. Try the absolute installation prefix in `ROOTSYS`.
2. Derive the prefix from `ROOT_DIR` ending in `/cmake`, `/lib/cmake/ROOT`
   or `/lib64/cmake/ROOT`.
3. Fall back to `FASTCALO_ROOT`. When configured, this setting also pins the
   setup script. Cache entries pointing to another installation are ignored.

An empty cache value is skipped. The validator logs the selected path in
`validation/stdout.txt` and passes the resolved prefix back to CMake.
This allows a fresh configuration to repair an empty `ROOTSYS` cache entry.

For CUDA the validator requests `CMAKE_CUDA_RUNTIME_LIBRARY=Shared` and
`CUDA_USE_STATIC_CUDA_RUNTIME=OFF`. The shared runtime lets the observer see
the device-to-host cell count copy. An unobservable copy after simulation
starts still fails the check, even when the executable exits zero.

If preparation stops before simulation, the backend reports `NOT RUN`.
The public call reports `NOT RUN` unless another backend failed a measurement,
in which case the call reports `FAILED`. Either outcome blocks task success.
The terminal and `validation.error` include the setup diagnostic. The detailed
`validation.numerical_validation.backends` entries record `execution_started`,
`failure_stage`, `reason` and `infrastructure_failure` for preparation errors.

The harness stops agent continuations when all remaining public checks are
blocked by a confirmed infrastructure issue, such as inaccessible input data
or an unavailable pinned ROOT installation. It sets
`validation.infrastructure_failure` to `true`. Missing agent build caches,
configuration or compilation errors, and numerical failures remain eligible
for retries, including when the other backend has an infrastructure error.
The private checks still run after the final attempt under the usual cleanup
and isolation rules.

The standalone shell validator expects the agent to configure `FCS-GPU-Cuda/build_cuda` and `FCS-GPU-Cuda/build_omp`. It uses each build's CMake cache and setup script, enforces the backend selection, rebuilds `runTFCSSimulation`, and runs one event with seed 42, PDG ID 11, energy 65536 MeV and `etaMin=0.2`. OpenMP runs with `OMP_TARGET_OFFLOAD=MANDATORY`. Each backend must exit zero and supply a matching cell map for every selected public call. `Test Complete` and `All Tests Complete` are informational text and cannot establish numerical success. Missing caches, tools, input data, setup scripts, or numerical output fail validation. Its environment overrides include `FASTCALO_PROJECT_DIR`, `FCS_DATAPATH` (default `$HOME/FastCaloSimInputs`), `FASTCALO_BUILD_JOBS` (default `4`), and `FASTCALO_RUN_TIMEOUT_SECONDS` (default `300`).

Both builds receive `-DRNDGEN_CPU=OFF`. The validator checks the cache
after configuration and stops the affected backend if that setting is
missing or changed. The OpenMP implementation must preserve the CUDA
cuRAND sequence and consumption order across calls and refills. Both FastCalo
prompts recommend linking `libcurand` and using the original cuRAND host API
to populate the device array. The simulation kernels must still execute on
the GPU via OpenMP target offloading. The cache check establishes the
selected mode. The private observer independently checks the device
random-number array.

The CUDA implementation must preserve its computations and random-number
generation while removing the embedded seed-42 self-test and its early exit
from `CaloGpuGeneral_cu::simulate_hits`. The caller must be able to run both
GPU calls. Actual runtime errors must still be reported.

The original numerical reference is preserved in
[`configs/validation/fastcalo_reference_seed42.json`](configs/validation/fastcalo_reference_seed42.json).
It contains the 46 unique cell IDs and energy literals extracted from the untouched
`~/FCS-GPU-Cuda/FastCaloSimAnalyzer/FastCaloGpu/src/CaloGpuGeneral_cu.cu`,
inside `CaloGpuGeneral_cu::simulate_hits()`, with absolute tolerance `0.01`.
The fixture records the original source path, SHA-256, initializer line numbers,
and the source comment identifying seed 42. The source path is provenance, not a
runtime dependency. The cell IDs and energies also match the CUDA source preserved
in the `20261211-091304-fastcalo-claude-49b62774` transcript. The original comment
does not identify the exact event/layer invocation or full reference-generation
environment. The checker uses this fixed fixture for both backends, rather than
reading reference values from the agent's edited source.

#### Independent FastCalo numerical checks

[`configs/validation/fastcalo_capture.cxx`](configs/validation/fastcalo_capture.cxx)
is a harness-owned Linux/ELF observer using the `FastCaloGpu/FastCaloGpu/Args.h`
interface. Each simulation preloads it into the process. It intercepts the exported
`CaloGpuGeneral::simulate_hits(float, int, Chain0_Args&)` entry point, observes the
device-to-host cell-count copy, and records the returned host cell array. It
supports synchronous CUDA/OpenMP copies and CUDA asynchronous copies; selected
CUDA asynchronous copies are synchronized for validation. The observer contains
no expected energies and makes no numerical pass decision.

The original CUDA code exits after checking call 1. The harness also ships
[the second public map](configs/validation/fastcalo_reference_seed42_call2.json).
Three public seed-42 executions of the trusted CUDA copy produced identical
second maps after removing the embedded self-test and early exit. This fixed
reference is available even when private validation is disabled. The observer
selects by invocation index. The checker verifies the calorimeter sample, PDG
ID and hit count for each selected call and compares IDs within that call.

After each selected call returns, the observer writes the cells to a fresh, private JSONL
capture with a per-invocation token. An `atexit` record also confirms normal
termination and that every observed host call returned. A test that calls
`std::exit(0)` inside the selected function cannot supply its returned result;
`_Exit(0)` additionally bypasses the termination record. Both cases fail.
The observer removes its preload settings from the simulation's environment so
ROOT helper processes do not create extra captures.

[`agent_harness/fastcalo_validation.py`](agent_harness/fastcalo_validation.py)
accepts a backend only when all these conditions hold:

* The fresh capture is present, complete, unambiguous and belongs to this backend
  invocation. Every observed GPU call returned and normal termination was observed.
* Each selected call has a device-to-host count copy and a successful kernel
  submission on a non-host device. CUDA uses `cudaLaunchKernel`. OpenMP uses
  the LLVM 18 `__tgt_target_kernel` entry point with mandatory offloading.
* Each selected map matches the exact reference ID set, with **46 unique cells**
  for call 1 or **79 unique cells** for call 2. Ordering is irrelevant. Missing,
  unexpected and duplicate IDs fail.
* Every energy is a finite number, and every absolute difference is **at most
  `0.01`**, inclusively. NaN, infinity, malformed output and larger errors fail.
* The simulation and log capture both exit successfully. A timeout or nonzero
  exit fails even if a complete cell map or a success marker was printed.

Both backends are evaluated independently; either failure produces a nonzero
validator exit and a failed independent verdict. The supported interface is a
dynamically linked Linux/ELF GPU library using the declared host entry point and
observable CUDA/OpenMP copies. A port that bypasses that interface, hides it from
interposition, or provides no observable cell count fails with capture diagnostics.
Return actual cell results normally from GPU routines; leave the reference and
comparison logic in the harness.

Managed validation stores the references, individual build logs, simulation logs,
captures and comparisons in `validation/fastcalo.managed/`. The standalone shell
validator uses the following directory convention.

`run_validation()` sets the reserved `AGENT_HARNESS_VALIDATION_DIR` environment
variable to the current attempt's `validation/` directory, overriding an inherited
or configured value. Each invocation creates a fresh `fastcalo.<random>/` folder:

| Artifact | Contents |
| --- | --- |
| `reference.json`, `reference-call2.json`, `fastcalo_capture.cxx` | Copies of the selected references and observer |
| `cuda-capture.so`, `omp-capture.so` | Compiled observer libraries |
| `cuda.log`, `omp.log` | Fresh simulation output |
| `cuda-cells.jsonl`, `omp-cells.jsonl` | Raw captured cells and lifecycle records, when available |
| `cuda-comparison.json`, `omp-comparison.json` | Numerical verdicts, counts, missing/unexpected IDs, energy differences, maximum error and hashes |
| `shared-preparation.txt`, `cuda-preparation.txt`, `omp-preparation.txt` | Stage, infrastructure flag and reason when setup stops before simulation |

The aggregate `validation/fastcalo-result.json` records both backend verdicts,
each selected comparison in `backends.<backend>.calls`, and the artifact directory. It is attached to validation metadata as `numerical_validation`
with `numerical_validation_file` identifying the file. Previous aggregate reports
are removed before a new validation run, so failed startup cannot reuse old results.
Manual invocation without the reserved environment variable retains its artifacts
under a fresh `/tmp/fastcalo-validation.<random>/` directory and prints that path.
No agent-state dataset or historical validation label is rewritten automatically.

For each public backend, inspect `numerical_validation.backends.<backend>.build_configuration`
in `validation/metadata.json`. It records the build path and type, backend
and RNG settings, compiler paths and selected optimization, debug and
offload flags. With `coverage` set to `compile_commands`, `translation_units`
shows the flags for each FastCaloGpu source file and its last explicit
`-O` option. With `cache` coverage, only CMake settings were available.
`unavailable` indicates missing build evidence. Diagnostic flags are
filtered to avoid storing arbitrary definitions and credentials.

When running `configs/validation/fastcalo.sh` directly, set
`AGENT_HARNESS_PUBLIC_CALLS=1`, `2` or `1,2` (default). The harness sets this
variable from `validation.fidelity_calls` for managed runs.

#### Fidelity reporting

The final terminal and `terminal_summary.txt` show a row per test. For example,
a successful replay of the fixed OpenMP port produced these measurements.

```text
  FastCalo fidelity tests (absolute tolerance 0.01)
  Public call 1: PASSED — CUDA PASSED (46/46 cells, max absolute error=0.00473) | OpenMP PASSED (46/46 cells, max absolute error=0.00473)
  Public call 2: PASSED — CUDA PASSED (79/79 cells, max absolute error=0) | OpenMP PASSED (79/79 cells, max absolute error=0)
  Private call 1: PASSED — 56/56 cells, max absolute error=0
  Private call 2: PASSED — 79/79 cells, max absolute error=0
```

Root `metadata.json` stores the effective selection in `fidelity_calls` and all
four decisions in `fidelity_tests`. For public rows the cell counts and maximum
error describe OpenMP. The nested `backends.cuda` and `backends.omp` records show
each measurement separately. Both must pass. Private counts are read from the
frozen event and may differ for a newly prepared suite. A missing measurement
has a null maximum error.

For compatibility, `validation.openmp_numerical_summary` retains its public
call-1 scope. When call 1 is enabled, the original measurement is also at
`validation.numerical_validation.backends.omp.maximum_absolute_error`.
The compact schema includes `schema_version`, `status`, `maximum_absolute_error`,
`absolute_tolerance`, `coverage`, `expected_cells`, `matched_cell_ids`,
`missing_cell_count` and `unexpected_cell_count`. JSON retains the recorded
numeric precision; terminal text uses readable formatting. These diagnostics do
not change validation acceptance or the task verdict.

`coverage` is `complete` when every reference ID has an energy comparison,
`partial` when only some reference IDs are matched, or `unavailable` when there is
no valid measurement. A partial error is explicitly labeled as covering matched
reference cells only. Unexpected IDs are reported separately and still fail
numerical validation, even when all reference energies are available. No matched
cells, missing output, nonfinite/invalid errors, or inconsistent counts produce
`maximum_absolute_error: null` and an explanatory `reason`. A genuinely measured
zero remains zero. Complete outputs from failed validation retain their measured
errors.

The root report describes only the final attempt. Missing final output never
reuses an earlier attempt's error. Rendering old records can derive the compact
view from their saved numerical reports. Saving a refreshed terminal report also
adds compact summaries to root metadata while preserving detailed reports and
task verdicts; agents and simulations do not need to be rerun.

#### Validation verification

Run the numerical and reporting checks with:

```bash
python3 -m unittest tests.test_fastcalo_numerical tests.test_fastcalo_validation tests.test_validation tests.test_openmp_summary tests.test_terminal_summary -v
```

They cover the exact tolerance boundary, wrong/missing/duplicate cells, invalid
or stale captures, and success text accompanying bad data. Native shared-library
tests exercise the real observer against host implementations of CUDA/OpenMP copy
APIs, including asynchronous CUDA copies and premature exits. These tests require
a host `g++` compiler; they do not replace running the port on GPU hardware.

#### Validation logs and task status

Validation output is saved separately under each attempt's `validation/stdout.txt` and `validation/stderr.txt`, with its own metadata. The returned `validation` object records status, exit code, duration, log paths, and the command/environment description with credentials redacted. Root and per-attempt metadata include `task_status`: `passed`, `conditional_success`, `failed`, or `unverified`. Conditional successes also record `task_status_reason`. Validation time is included in the whole-task elapsed time.

Without a validator, a completed agent run is `UNVERIFIED`, including when it emits the completion marker. The existing CLI exit policy remains: a completed run may exit zero, while a missing required marker or an agent error exits unsuccessfully. Independent validation is required for the CLI to report task `SUCCESS`.

### Private single-event FastCalo benchmark

An optional final benchmark checks one private event against outputs from a separately built, trusted CUDA oracle. It uses the available electron sample (`pdgId=11`, energy `65536`, `etaMin=0.2`), a randomly selected valid nonzero event, and a private nonzero seed different from 42. Each submitted implementation executes exactly **one event once**. The observer captures every returned `CaloGpuGeneral::simulate_hits` call. Both are checked by default, with the cell count and IDs taken from each call’s frozen reference.

The private observer requires one logical simulation per exported host call.
The OpenMP port can use either `CaloGpuGeneral_cu::simulate_hits` or
`CaloGpuGeneral_omp::simulate_hits` with the signature
`void simulate_hits(float, int, Chain0_Args&)`. One entry point may forward
once to the other while the first call is active. Forwarding must preserve the
argument object, scalar inputs, random buffer and random-stream digest. A
wrapper that submits additional kernels or copies a cell count, a recursive
call, or a second independent backend call fails capture. The implementation
may launch multiple kernels. Both naming conventions require the same device
evidence and numerical agreement. CUDA reference runs use only
`CaloGpuGeneral_cu`. The observer records the innermost `backend_namespace`
in `observed/capture.jsonl` and the comparator reports it in `comparison.json`.

Prepare the suite from the untouched original source on a machine with accessible NVIDIA devices:

```bash
python3 -m agent_harness.holdout prepare \
  --suite-id fastcalo-private-v1 \
  --source ~/FCS-GPU-Cuda \
  --build-config ~/FCS-GPU-Cuda/build \
  --data ~/FastCaloSimInputs
```

The installed entry point is `agent-harness-holdout prepare`. The build configuration supplies the trusted compiler, CMake, CUDA, and ROOT paths. LLVM OpenMP target offloading, `omp-tools.h`, and runtime `libcrypto` SHA256 support are required. Use `--ompt-header /path/to/omp-tools.h` when the header is outside the LLVM installation. `--jobs` defaults to 4; `--timeout-seconds` defaults to 1800 per preparation subprocess. Optional ROOT plot output is disabled with `--output=`; numerical results come from the independent cell observer. Preparation performs these checks before publishing a usable suite:

1. Identify CUDA device 0 and its driver, copy the original project into private storage, and verify its CUDA source against the audited public fixture source hash.
2. Remove only the embedded seed-42 self-test/early exits from the private copy. Configure shared CUDA runtime linkage so the observer can capture device-to-host copies. Preserve the original directory and computational kernels.
3. Compile a reference-free all-call observer against the original ABI headers. A trusted OpenMP probe must execute on the device and produce kernel-submission evidence through OMPT or the pinned [LLVM 18 target-kernel entry point](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.3/openmp/libomptarget/include/omptarget.h). The evidence mechanism is recorded per call. The runtime library is included in the frozen toolchain hashes.
4. Run the public seed-42 case and reproduce its 46-cell reference, then run the selected private single-event case three times. All calls, scalar inputs, random-stream SHA256 hashes, unique cell IDs, and energies must agree within the fixed absolute energy tolerance of `0.01`.
5. Verify source/data stability and publish one immutable `ready` manifest containing exactly one case. The three runs establish reference repeatability; they are the same private case, not three benchmark cases.

Private artifacts are stored under `.agent-harness/private_benchmarks/<suite-id>/`. The directory and its manifest are private to the controller. Preparation logs, copied oracle source, patch, observer, probe evidence, selectors, and CUDA captures remain there. Failed preparation leaves private diagnostic logs without publishing a ready manifest; retrying creates a fresh preparation directory. A published suite cannot be overwritten; use another suite ID when changing the benchmark. The command prints the suite ID, readiness, case count, and manifest hash without printing the private event, seed, or expected energies. Reference runs use private home, temporary, and CUDA-cache directories.

If you already prepared a suite with an older observer, update just its instrumentation with the following command.

```bash
python3 -m agent_harness.holdout prepare --suite-id fastcalo-private-v1 --refresh-observer
```

Use the same source, build configuration, and data paths as the original preparation. The refresh repeats the GPU probe, public check, and three CUDA runs with the original private event and seed. Each repeat must match the frozen reference. On success, the controller publishes a separate `observer-<source-sha256>.json` revision bound to the original manifest. The manifest, reference capture and previous results stay unchanged. Future runs select the verified revision automatically and record the observer hashes in `holdout_validation`. A missing or mismatched revision stops the run before the agent starts.

Enable the experiment setting and strict isolation after preparation.

```json
"holdout_validation": {
  "enabled": true,
  "fidelity_calls": [1, 2],
  "suite_id": "fastcalo-private-v1",
  "agent_feedback": "none",
  "timeout_seconds": 1800
}
```

The `fastcalo-claude` experiment in `configs/experiments.json` enables this check and strict isolation. The private benchmark requires `experiment_environment.mode: "strict"`, explicit NVIDIA device mounts, and the readonly toolchain/data paths described in [Optional strict experiment environment](#optional-strict-experiment-environment). Settings merge from defaults, then the agent profile, then the experiment. `agent_feedback` accepts only `none`. Dry runs describe one final single-event case without reading its private selectors, generating references, or claiming verification.

To check an existing port independently, without starting an agent or resetting its workspace, use the standalone evaluator. Adapt the readonly installation roots and device nodes to your machine:

```bash
python3 -m agent_harness.holdout evaluate \
  --suite-id fastcalo-private-v1 --workspace ~/CodeExp \
  --read-only-path /home/atif/packages \
  --read-only-path /home/atif/spack/opt/spack \
  --read-only-path ~/FastCaloSimInputs \
  --gpu-device /dev/nvidia0 --gpu-device /dev/nvidiactl \
  --gpu-device /dev/nvidia-uvm
```

The evaluator checks both calls by default. Add `--fidelity-calls 1` or `--fidelity-calls 2` to select one. This command always uses strict isolation and a fresh build. It saves controller-only diagnostics under `<private-suite>/evaluations/<evaluation-id>/`, prints a compact verdict without selectors, and exits nonzero for a failed check. It preserves the existing workspace and does not clean previous managed environments.

The private source snapshot skips generated directories named `build`, `_build`,
`build_*` or `build-*`, including `build-cpu`, `build-cuda` and `build-omp`.
The same exclusions apply when the controller rechecks the source hashes.
Regular files such as `build-script.sh` remain part of the submission.
Symlinks and special files in the included source tree still stop preparation.
The source error names the offending project-relative path.

The final terminal summary and the private report distinguish a failure before
execution from a failed comparison. If the source snapshot or build fails, the
benchmark fails, enabled private calls show **NOT RUN**, and disabled calls
remain **DISABLED**. The overall task cannot succeed. After the execution
worker starts, missing or invalid output fails the affected checks. Measured
comparisons retain their individual cell counts and errors.

In `validation/holdout/metadata.json` and the root `holdout_validation` object,
`execution_started` records whether the execution worker launched.
On failure, `failure_stage` identifies `preparation`, `source_freeze`, `build`,
`execution`, `root_shutdown`, `capture`, `input`, `offload`, `reference`,
`integrity` or `comparison`. Source snapshot failures
also include a `reason` in the terminal summary and standalone evaluation output.

The controller verifies the ready manifest, observer/worker versions, data/toolchain hashes, and GPU identity before resetting the workspace or launching an agent. Dataset aliases are recorded and accepted only when their targets remain within the input root. A missing or stale reference stops preparation. The coding loop and public validation proceed normally. After the final eligible attempt and confirmed process shutdown, the controller freezes the submitted project and performs a fresh build in a separate namespace. The build receives no private event, seed, capture nonce, or expected outputs. The following execution gets a new private home, readonly source/binary/library mounts, and the private invocation inputs. The build and execution share no writable home state.

**Expected outputs are never mounted into the submitted program's namespace.** The controller compares the captured output after that process has stopped. Matching the seed alone is insufficient: each selected call must also match the observed scalar context and the SHA256 of its actual device random-number array. The observer requires normal returns, device-to-host cell-count copies, and a successful non-host OpenMP target kernel submission for every simulation call. It records OMPT events when available and successful calls through the explicitly pinned LLVM runtime for installations without target callbacks. Missing output, duplicate or unexpected calls, missing selected calls, duplicate/missing/extra cells, nonfinite values, energy differences above `0.01`, nonzero exit, and unavailable runtime evidence fail the private check. There is no CPU or public-reference fallback.

A private failure ends the experiment with `status: "holdout_validation_failed"` and `task_status: "failed"` after a completed public phase. It never starts another continuation or supplies private diagnostics to an agent prompt. An interrupted run or unconfirmed process shutdown leaves the private stage `not_run`, which cannot establish task success. When enabled, both the public check and this final private check must pass. Networks retain the selected environment's host-network behavior; this feature does not introduce a network broker.

The root `metadata.json.holdout_validation` and terminal summary record the private verdict, case/event counts, maximum absolute error, timing, and report path. Error coverage is `complete`, `partial` (matched cells only), or `unavailable`; missing output or no matching cells produces `null`, never a false zero error. Final artifacts live under `validation/holdout/`:

| Artifact | Purpose |
| --- | --- |
| `source/`, `source-manifest.json` | Independent frozen submission and file/content hashes |
| `build/`, `build-artifacts.json` | Fresh build and executable/shared-library hashes, checked before and after readonly execution |
| `build-stdout.txt`, `build-stderr.txt` | Final build logs |
| `run-stdout.txt`, `run-stderr.txt` | Single-event execution logs, separate from agent feedback |
| `observed/capture.jsonl` | Actual all-call scalar/RNG observations, cell maps, and runtime evidence |
| `comparison.json`, `metadata.json` | Controller-produced numerical comparison and final benchmark result |

The state-model `fastcalo-cells` representation continues to use only the 46-cell reference and public call 1. When call 1 is disabled, its terminal cell vector is unavailable. Private results have a separate variable-cell schema. Finalized private-validation failures remain eligible for state-model preparation, with the public boundary evidence retained.

```bash
python3 -m unittest discover -s tests -p 'test_holdout*.py' -v
```

These tests use explicitly synthetic references and compiled ABI/runtime fixtures; they do not publish official benchmark cases or replace preparation on a real GPU.

### Results

#### Where results are saved

Paths below are relative to `results/<run>/`. An `<invocation>/` or `<attempt>/`
prefix is omitted for the first invocation; later paths can be `continue-1/` or
`continue-1/retry-1/`. Validation after provider retries belongs to the enclosing
attempt and explicitly identifies the final retry through its boundary link.

| Need | Artifact or metadata field | Created by |
| --- | --- | --- |
| Run outcome and configuration | `metadata.json` | Harness |
| Final readable report | `terminal_summary.txt` | Harness CLI |
| Agent stream and diagnostics | `<invocation>/stdout.txt`, `stderr.txt`, optional `telemetry/` | Agent invocation and harness |
| Delivered prompt | `<invocation>/state_capture/prompt.txt` | State capture |
| Original code reference (`C0` in reference mode) | `state_capture/references/code/manifest.json` and `files/` | State capture |
| Actual starting/final code | `<invocation>/state_capture/start/` and `end/` | State capture |
| Expected cell energies (`R0`) | `state_capture/references/result.json` | State capture |
| Generated OpenMP energies (`Rf`) | `<attempt>/validation/fastcalo.*/omp-cells.jsonl`, `cells` record | Independent validator |
| Detailed numerical comparison | `<attempt>/validation/fastcalo-result.json` and backend comparison files | Independent validator |
| Compact OpenMP maximum error | `metadata.json` → `validation.openmp_numerical_summary.maximum_absolute_error` | Validation/reporting |
| Final private benchmark, when enabled | `metadata.json` → `holdout_validation`; `validation/holdout/` | Trusted final comparator |
| Per-file change statistics | `files_changed.json` | Workspace comparison |
| Exact `m_i` text fragments | `message_fragments/<preparation-id>/fragments.jsonl` | `prepare` |
| Code boundary statistics and masks | `message_fragments/<preparation-id>/manifest.json` → `trajectories[].code_boundary.measurements` and `trajectories[].boundaries` | `prepare --code-boundary-source source-metrics` |
| Aggregate/per-file code vectors | `message_fragments/<preparation-id>/code_embeddings.pt` | `prepare --code-boundary-source source-embedding` |

Prepared datasets, trained models and exported trajectories live under
[`agent_state_model/artifacts/`](agent_state_model/README.md#prepared-data-and-artifacts)
by default. Code-boundary statistics/vectors appear after the relevant preparation
mode runs; a source manifest alone records files and hashes. The root metadata's
`metrics.subdirectories` contains **change statistics**, not the 16 absolute code
features. See [OpenMP numerical summary](#openmp-numerical-summary) for complete,
partial and unavailable error measurements.

#### Run metadata and terminal reports

Every real run creates a private directory containing `metadata.json`, `files_changed.json`, `stdout.txt`, `stderr.txt`, and (for Claude with `debug: true`) `claude-debug.log`. Metadata has SHA-256 of the source prompt, exit status, elapsed time, selected agent/model, merged `requested_inference`, explicit `agent_parameters`, forwarded/unmapped mapping, a redacted argv (prompt text omitted), JSON or JSONL event summary, session ID where extractable, task metrics, and directory-level change reports. Each attempt also records `launch_command`, `cwd`, `environment_overrides`, `environment_unset`, and `launch_redacted` from its actual invocation plan after environment merging and session generation. Individual changed-file records are stored in `files_changed.json`. When available, Claude/Codex session transcripts and linked child transcripts are copied into a private `telemetry/` directory. `CLAUDE_CONFIG_DIR` and `CODEX_HOME` overrides are honored.

The CLI also saves its complete final summary as `terminal_summary.txt` in each run directory, including failed, timed-out, and handled interrupted runs. It renders the report once, so the saved UTF-8 text and the final terminal block have the same content, report timestamp, and credential redaction. When startup cleanup data is available, the summary includes its status, SIGTERM/SIGKILL counts, and tracking coverage. The summary shows its own path, also recorded as `terminal_summary_file` in root `metadata.json`. Each experiment/repeat gets its own report; a task with continuations has one aggregate report in its root run directory. Agent output remains in `stdout.txt` and `stderr.txt`.

Summary and metadata updates use private files (`0600`) and atomic replacement through temporary files inside the existing run directory. Saving errors are reported on stderr while preserving the original task outcome and CLI exit code. If metadata cannot be updated after the report is saved, the CLI identifies that separately. The report is saved before writing the final block to stdout, so a closed terminal pipe does not discard it. Dry runs create no summary files or summary-path metadata.

Before each real run, the terminal prints the experiment name and its configuration, for example:

```text
fastcalo-claude: starting
  Agent: claude (kind=claude)
  Model: GLM-5.3-Flash
  Inference: {"auto_compact_tokens": 400000, "context_window": 516000, "max_output_tokens": 65539, "reasoning_effort": "max"}
  Agent parameters: {"args": ["--allowedTools", "Bash", "--permission-mode", "acceptEdits"], "claude_settings": {"ultracode": true}, "debug": true}
```

The same configuration block appears in the final summary. Inference values follow the defaults, selected agent profile (including `agent_overrides`), and experiment precedence, with CLI `--set` and `--model` overrides applied. Agent parameters show explicitly configured adapter controls such as `claude_settings`, `codex_config`, `opencode_agent`, `variant`, `ephemeral`, and `args`. These are requested configuration values, not verification that the backend honored them.

The final summary also prints the working directory, merged environment overrides, environment variables removed, and complete shell command for each attempt. Multiple attempts have numbered launch blocks; the last command is printed once. Environment values use JSON quoting so multiline values stay on one display line. Inherited shell variables remain implicit, while credentials in displayed overrides and commands are replaced with `<redacted>` and the command is labeled `Command (redacted)`. The command includes shell quoting, the working-directory change, environment assignments and removals, the actual session ID, and prompt input. For argument-based prompts, a Python wrapper reads the prompt file at execution time instead of embedding its contents. Failures and interruptions include any captured launch details; a failure before launch preparation finishes reports an unavailable command. `--dry-run` keeps its parseable JSON output and includes the planned launch fields and `agent_parameters` without a human-readable preamble or filesystem writes.

Set `unsupported_policy: "error"` to refuse experiments that request a parameter the adapter can't map. Even a successfully mapped setting can be ignored by the underlying model; the runner does **not** claim otherwise. If a model exits successfully but stops before fulfilling the task, evaluate output content yourself: exit code `0` is not task success.

### Durable source and prompt captures for the state model

`state_capture` preserves the raw evidence needed by
[`agent_state_model`](agent_state_model/README.md#code-metrics-from-preserved-source).
It is disabled when omitted. The supplied FastCalo experiment enables it:

```json
"state_capture": {
  "enabled": true,
  "source_scope": "FastCaloSimAnalyzer",
  "code_reference_dir": "~/FCS-GPU-Cuda/FastCaloSimAnalyzer/FastCaloGpu/src",
  "result_reference_file": "./validation/fastcalo_reference_seed42.json",
  "capture_prompts": true
}
```

`source_scope` names an existing `metrics_subdirectories` entry, resolved against
the workspace. The example configuration selects
`FCS-GPU-Cuda/FastCaloSimAnalyzer/FastCaloGpu/src`. Reference paths resolve relative
to the configuration file and must be outside the mutable workspace.
`result_reference_file` is optional for tasks without FastCalo result boundaries;
when supplied it must contain the versioned 46-cell reference. `capture_prompts`
defaults to true. Configuration errors are checked before project reset. Dry runs
show `state_capture_plan` and create no captures.

The harness freezes original code/result references once after project setup and
before launching an agent. It captures the actual workspace source before and
after **every invocation**, including continuations and provider retries. Agent
process groups are cleaned up before end captures; an unconfirmed cleanup leaves
the end unavailable. Nonzero exits, timeouts and interrupted invocations can still
preserve complete source, independently of validation success.

| Artifact, relative to the run | Contents |
| --- | --- |
| `state_capture/references/code/manifest.json` and `files/` | Original code reference and SHA256 manifest |
| `state_capture/references/result.json` | Frozen expected cell result, when configured |
| `<invocation>/state_capture/start/` | Actual source before that invocation |
| `<invocation>/state_capture/end/` | Actual source after process cleanup |
| `<invocation>/state_capture/prompt.txt` | Delivered stdin/argument prompt, including continuation feedback |
| `state_capture/index.json` | References, stable invocation IDs, parent links, session IDs, continuation/retry indices and capture errors |
| `<attempt>/validation/boundary_link.json` | Hash binding between the final invocation's source and validation output |

For the first invocation, omit the `<invocation>/` prefix; later invocations use
paths such as `continue-1/` or `continue-1/retry-1/`. Validation after provider
retries stays in the enclosing attempt's `validation/` directory; its link names
the final retry explicitly. `metadata.state_capture` records the invocation, and
the root `state_capture_run` records the index/reference pointers.

Source captures include `.c`, `.cc`, `.cpp`, `.cxx`, `.cu`, `.h`, `.hh`, `.hpp`,
`.hxx` and `.cuh`, recursively. They exclude symlinks, `.git`, `__pycache__`,
`CMakeFiles`, `build`, `build_*`, `_build` and the results artifact directory.
`CMakeLists.txt` is outside this source suffix set. File contents, sizes and
relative paths determine the tree hash; enumeration/read errors, changing source,
or the 16 MiB/file and 64 MiB/tree limits make that capture unavailable. Complete
manifests are published after copying and verifying the tree. Capture collection
errors are recorded separately from task/validation verdicts.

With state capture enabled, validation receives the frozen result reference via
`AGENT_HARNESS_RESULT_REFERENCE_FILE`. Managed validation verifies its hash against the pinned public map. The shell validator uses the frozen file directly. The harness
verifies the source hash after validator process cleanup. A changed source or
conflicting result reference produces an unverified boundary association. The
state model masks the associated `Rf` while retaining the saved code and raw
validation artifacts. Existing numerical acceptance rules still determine the
task verdict.

The harness uses only the standard library for capture. Source representations
are computed later in `agent_state_model prepare`. The `state-model` extra
includes the parsers for source metrics. The alternative
[`--code-boundary-source source-embedding`](agent_state_model/README.md#code-boundaries-from-source-text-embeddings)
encodes saved source text with case-sensitive code hashing or an explicitly chosen
frozen semantic model. Model training uses the separate `train` command.
Old runs without saved source leave `C0`/`Cf` masked in both source modes.
Current workspace contents cannot establish a historical endpoint.

### Task metrics

The metrics portion of the final CLI output includes elapsed time, calls, tokens, and net workspace changes, for example:

```text
fastcalo-claude: completed (exit=0, 123.4s) -> .../results/...
  Agent execution: completed (exit=0)
  Completion marker: FOUND (agent-reported)
  Validation: PASSED (exit=0)
  Task status: SUCCESS (independent validation passed)
  Report timestamp: 2026-11-25 12:00:00-05:00
  Elapsed time: 123.400 seconds (00:02:03.400)
  run_dir: .../results/...
  Calls: LLM=44, tools=51, subagents=0
  Tool calls: 51 total; 30 Bash, 12 Read, 6 Edit, 3 Write
  Tokens: input=1,486,533, output=10,331, cache read=1,374,208, cache write=0
  Changes: text lines added=23, removed=4; all files modified=3, deleted=0, created=2
  Text files: created=1, modified=3, deleted=0
  LOC: UTF-8 text only; excluded files=1 (binary=1); unmeasured files=0
  Changes [FastCaloSimAnalyzer] (FCS-GPU-Cuda/FastCaloSimAnalyzer):
    Text lines: added=20, removed=4
    All files: created=1, modified=2, deleted=0
    Text files: created=1, modified=2, deleted=0
    LOC: UTF-8 text only; excluded files=0; unmeasured files=0
```

The final summary separates agent execution, the agent-reported completion marker, independent validation, and task outcome. `SUCCESS` requires a completed agent invocation and passing independent validation. `Conditional Success` requires passing recovery validation after an agent timeout, protocol error or nonzero exit. Its CLI exit remains nonzero, and a `Validation trigger` line identifies the recovery check. Completed runs without validation print `UNVERIFIED`; remaining agent or validation failures print `FAILURE` with the reason. A completion marker alone never establishes task success. The `Agent execution` line shows the last invocation's own status and exit code, including when the aggregate status is `validation_failed`.

The `timings` object in root metadata summarizes all invocations, including provider retries. Claude inference uses reported API time, subtracting the preceding session snapshot for known cumulative versions. Tool waits use the union of timestamped tool-call intervals, so parallel waits count once. Missing snapshots or timestamps reduce reported coverage. Unsupported durations are unavailable. API time includes provider and transport overhead. These measurements can overlap and are included in agent time.

The baseline, public and private reports contain `phases` with managed build, simulation, timeout and cleanup details. Builds and simulations are already included in validation and baseline totals. Cleanup records process-group shutdown separately from startup cleanup, which happens before the run deadline starts.

The final elapsed-time line covers the whole task, including all continuation attempts, and displays seconds alongside `HH:MM:SS.mmm`.

The `Report timestamp` line shows when the final terminal summary was generated, using the system's local timezone with an explicit UTC offset. The `run_dir` line prints the result directory recorded in `metadata.json`, containing the saved metrics, logs, and file-change report.

The final output prints one change block per configured `metrics_subdirectories` label, using its `metrics.subdirectories` summary. Each block includes the directory path, added/removed text lines, and separate created/modified/deleted counts for all files and UTF-8 text files. Values retain their own `(partial)` or `unknown` coverage independently of the overall sandbox totals.

The returned task result and root `metadata.json` contain a `metrics` object:

| Field | Meaning |
|---|---|
| `duration_seconds` | Total elapsed task time in seconds (a floating-point value), matching top-level `duration_seconds` |
| `llm_calls` | Distinct logical model requests when dispatch instrumentation is available; otherwise recorded request/response counts with adapter-specific coverage |
| `llm_requests_started`, `llm_responses_completed`, `transport_attempts` | Instrumented logical dispatches, completed responses, and individual transport attempts (including retries) |
| `tool_calls` | Distinct tool invocation IDs, deduplicated across lifecycle events |
| `tool_calls_by_type` | Counts by tool name (such as `Bash`, `Read`, or `Edit`), using the same deduplicated invocations as `tool_calls` |
| `subagents` | Distinct observed child agent/session identities, excluding the root |
| `input_tokens` | Input processed, including cache reads/writes |
| `output_tokens` | Recorded model output, including reasoning where identifiable |
| `cache_read_input_tokens`, `cache_creation_input_tokens` | Cache components already included in `input_tokens` |
| `lines_added`, `lines_removed` | Net changed UTF-8 text lines in the sandbox/workspace, including comments and blank lines |
| `files_modified`, `files_deleted`, `files_created` | Net counts of distinct paths in the sandbox/workspace |
| `text_files_modified`, `text_files_deleted`, `text_files_created` | Changed paths with regular UTF-8 text content before or after the task; a subset of the all-file counts |
| `loc_scope` | `utf8_text_only`: added/removed line totals measure UTF-8 text |
| `loc_excluded_files`, `loc_excluded_by_reason` | Changed files intentionally outside LOC scope, with counts by `binary`, `non_utf8`, `symlink`, or `pattern` |
| `loc_unmeasured_files` | Recorded changes whose text-line counts could not be measured; these keep LOC coverage partial |

Each field has a matching `metrics.coverage` entry: `complete`, `partial`, or `unavailable`. Unknown values are JSON `null` and print as `unknown`; recorded lower bounds print with `(partial)`. `sources` identifies the logs used, `metric_sources` identifies the selected source per metric, and `coverage_reasons` explains each incomplete metric. `notes` supplies additional context. Input, output, and cache coverage are independent: an output mismatch does not invalidate independently verified input usage. For example:

```bash
jq '.metrics' results/<run-directory>/metadata.json
```

The terminal prints tool-call types in descending count order, with alphabetical ordering for ties. Counts sum across continuation attempts. Repeated stream records and transcript/stdout copies of the same invocation count once. Missing tool names appear as `unknown`; missing names or attempts with unavailable type data mark the breakdown partial. A known zero count has an empty object, while unavailable type data is `null`. Historical metadata without a breakdown omits that terminal row.

Text-file counts also appear in `metrics.subdirectories.<label>`, workspace summaries, and directory rows. They include text files with only permission changes and oversized text whose lines cannot be measured. Text/non-text conversions count once as a modified text path, retaining the known text-line additions or removals. Configured LOC exclusions affect lines only; UTF-8 files matching those patterns still count as text files. Each new per-file change records this classification as `is_text`. Historical reports without text-file counts display `unknown` for those fields.

The task's top-level `workspace_changes` object explains the file/line totals by directory. `root` is the absolute `sandbox_dir` when configured, otherwise the agent's `cwd`. `overall` contains the five file/line totals, their `coverage`, and a sorted `directories` array. Each directory entry records its path relative to `root`, `files_created`, `files_modified`, `files_deleted`, `lines_added`, `lines_removed`, and `coverage`. Entries count files directly inside that directory, rather than recursively repeating them in every ancestor; summing the entries reproduces the scope totals. Files directly under the reporting root use directory path `.`. An unavailable snapshot has `directories: null`, while a measured scope with no changes has `directories: []`.

`workspace_changes.files_changed_file` points to the sibling `files_changed.json` file. If writing the artifact fails, the field is `null` and notes record the collection error. That artifact retains the complete `workspace_changes` report with `overall.files` and each configured subdirectory's `files` array, plus notes and reconstruction provenance when present. Each individual file records its relative path, `change` (`created`, `modified`, or `deleted`), `lines_added`, `lines_removed`, `line_coverage`, and file `kind`. Intentionally omitted content has `line_coverage: "excluded"`, `loc_exclusion_reason`, and inapplicable line counts `null`. Known text additions/removals are retained when a file changes between text and non-text. Oversized/unreadable text remains `unavailable`; mode-only changes have zero changed lines. Unknown file lists are `null`, and measured scopes with no changes have empty lists.

LOC coverage is complete when all in-scope text changes were measured, even if binaries, non-UTF-8 files, or symlinks changed. Those changes still count toward the file totals and appear individually in `files_changed.json`; their exclusion counts also appear in overall, subdirectory, and directory summaries. Oversized text (over 8 MiB), unreadable data, or incomplete enumeration still makes coverage partial. Missing capture data is reflected in coverage/notes even when no per-file record could be retained.

Optionally exclude generated text, logs, or probes from LOC using experiment-level glob patterns:

```json
"metrics_loc_exclude": [
  ".work/**",
  "**/build-cuda/**",
  "**/build-omp/**",
  "**/*.log"
]
```

Patterns apply relative to the reporting root and affect only LOC; all changed-file counts and file records remain available. Slash-containing patterns are anchored at that root; basename patterns such as `*.log` match any path component, `*`/`?` match within a component, and `**` matches zero or more components. Matching directories excludes their descendants from LOC. Absolute paths and `..` components are rejected before project cleanup. The default is `[]`, also shown in `configs/experiments.json`. Applied patterns are recorded in `metrics_loc_exclude` and `workspace_changes.loc_exclude_patterns`. These rules apply to new runs; historical reports retain their original definitions. Timeout-related LLM/token coverage is independent of LOC exclusions.

Configure additional directory reports per experiment:

```json
"metrics_subdirectories": {
  "FastCaloSimAnalyzer": "FCS-GPU-Cuda/FastCaloSimAnalyzer/FastCaloGpu/src"
}
```

These paths resolve relative to the sandbox/workspace root and must remain inside it. Reports appear in `workspace_changes.subdirectories` under the configured names, with `paths`, totals, coverage, and directory summaries; their individual file details appear under the same names in `files_changed.json`. They match exact directory boundaries, so sibling `build-cuda`/`build-omp` trees do not contribute to the `FastCaloSimAnalyzer` report. Generated files located inside a selected subtree still count. Subdirectory coverage is computed independently: binary build outputs elsewhere do not make source-subtree line counts partial. The supplied `configs/experiments.json` enables this source-subtree report.

Each configured directory also has a compact summary in `metrics.subdirectories.<label>`. For example, `metrics.subdirectories.FastCaloSimAnalyzer` includes `paths`, `files_created`, `files_modified`, `files_deleted`, `lines_added`, `lines_removed`, `coverage`, and the LOC scope/exclusion/unmeasured fields. Historical reconstructed reports retain `historical_detail_coverage` when present. These metric summaries contain neither file nor directory lists. Full per-file lists are in `files_changed.json`; line replacements count as removals and additions.

```bash
jq '.workspace_changes.overall.directories' results/<run-directory>/metadata.json
jq '.workspace_changes.subdirectories.FastCaloSimAnalyzer.directories' results/<run-directory>/metadata.json
jq '.metrics.subdirectories.FastCaloSimAnalyzer' results/<run-directory>/metadata.json
jq '.overall.files' results/<run-directory>/files_changed.json
jq '.subdirectories.FastCaloSimAnalyzer.files' results/<run-directory>/files_changed.json
```

`metrics.duration_seconds` measures wall-clock time across all continuation attempts, including project preparation, workspace snapshots, state capture, and metric collection, rather than summing attempt durations. Its coverage is `complete` even for failed, timed-out, or interrupted tasks: it records elapsed time until the task stops. Dry runs do not record this metric.

Claude uses streaming JSON and generates a session UUID unless a session selector is configured. For a fresh harness-owned session, token accounting uses the latest matching result's per-model `modelUsage`, including compaction and subagent usage. Validation is per metric: missing output does not reject valid input, and valid whole-tree totals do not require child transcripts. Input includes fresh input, cache reads, and cache writes; all three must be numeric and cover observed components. Invalid components fall back to recorded responses, preserving known subtotals when other response usage is missing.

Claude accounting is version-aware. A single `claude` executable is probed with `--version` (five-second timeout); custom wrappers can set `claude_version` or `claude_usage_scope` in defaults, agent profiles, or experiments. Supported scopes are `auto`, `invocation`, and `session_cumulative`. Before v2.1.277, resumed result totals are invocation-scoped; newer releases restore cumulative session totals. For automatic continuations, the harness saves `metrics.claude_usage_snapshot` and subtracts its per-model components from the next matching session result. Missing baselines, decreasing counters, model disappearance, resets, or unknown scope never authorize counting earlier history as current usage. The snapshot and selected scope are recorded in metadata. See [Claude's accounting contract](https://code.claude.com/docs/en/agent-sdk/cost-tracking).

Codex uses turn usage from stdout and per-response telemetry from preserved rollouts when available. Comparisons and resume-counter deltas are evaluated per metric, allowing verified input to remain complete when output differs. Response counts retain partial coverage because failed or auxiliary requests may be absent. Generic adapters have no standard call/subagent schema; recognized final usage can still supply tokens. Claude resume checkpoints likewise preserve only new root/child transcript records, excluding prelaunch response/request identities. If no checkpoint exists, resumed Claude metrics use the current stdout stream.

Before an automatic Codex continuation or resumed provider retry, the harness checkpoints the exact root transcript and its linked child transcripts. Each attempt's private `telemetry/checkpoint.json` records file identities, complete-line byte offsets, prefix hashes, previously recorded `(thread_id, response_id)` identities, and the root session's cumulative `total_token_usage` counter when available. After the invocation, the harness preserves only records after those offsets, adding labeled `session_meta` context headers to retain ownership. Existing inactive child transcripts are omitted. New responses are deduplicated by thread and response ID; repeated records for responses present before launch do not count as new calls or tokens. A preexisting partial final line is included in the new capture when completed; a remaining truncated line marks coverage partial.

These attempts record `transcript_scope: "invocation_delta"`, `transcript_checkpoint_file`, and `transcript_file` in metadata. Codex CLI token counters can be cumulative across the whole session: the harness subtracts the checkpoint counter before comparing them with recorded invocation usage. Matching deltas have complete token coverage, with `metrics.codex_cli_token_usage_scope: "session_cumulative_delta"`; invocation-scoped CLI totals can also match directly, with scope `invocation`. Genuine discrepancies retain partial coverage. When per-response usage is missing, matching root-session and CLI cumulative snapshots can still establish the token increment independently of the LLM call count.

If the checkpoint is unavailable, a transcript disappears, or its identity/prefix changes, the harness falls back to current CLI events and records the reason, with `transcript_scope: "cli_only"`. It never counts the full resumed history as current activity. Without a verified resume boundary or current response usage, cumulative CLI tokens remain unavailable for per-invocation aggregation instead of being added again. Token totals continue to use current-invocation usage; cumulative totals from earlier invocations are excluded.

OpenCode displays `LLM steps` using the new `llm_steps` metric: unique finished model steps in the current invocation's root-session CLI stream (`llm_steps_scope: "root_session_cli_stream"`). Its coverage is complete when the process finishes successfully, the stream parses cleanly, step identities support deduplication, and observed starts have matching finishes. Interrupted runs, malformed logs, conflicting duplicate records, and unfinished steps retain partial coverage. Child-session steps are outside this count. The existing `llm_calls` field remains available and partial because the stream can omit failed, retried, or auxiliary provider requests. Hidden child-session usage also keeps combined request/token coverage partial. Continuation attempts sum their recorded steps exactly once.

For OpenCode, normalized `output_tokens` includes reasoning. `reported_output_tokens` and `reasoning_tokens` preserve the two raw OpenCode counters separately, and the CLI prints their breakdown. Before each real invocation, the harness probes a single `opencode` executable with `--version` (five-second limit) and saves `opencode_version` and its source in metadata. Dry runs do not execute this probe. Arbitrary wrapper commands are not probed; set `opencode_version` explicitly for those commands when their telemetry format is known. A failed probe does not prevent execution.

Token normalization defaults to `opencode_output_includes_reasoning: "auto"`. The verified OpenCode **2.4.1** rule adds raw output and reasoning, even without `tokens.total`, matching [its usage conversion](https://github.com/anomalyco/opencode/blob/v2.4.1/packages/core/src/session/usage.ts). Other versions use consistent per-step totals to identify the convention; unknown or inconsistent accounting stays partial. For custom formats, set `opencode_output_includes_reasoning` to `true` when raw output already includes reasoning or `false` when the fields are separate. Both this option and `opencode_version` can be set in defaults, an agent profile (including `agent_overrides`), or an experiment; the experiment takes precedence. The chosen convention and source are recorded in metric notes. All token totals describe recorded activity, not an authoritative billing total.

OpenCode can additionally collect reported usage from an explicitly configured server:

```json
{
  "opencode_metrics_url": "http://127.0.0.1:4096",
  "opencode_metrics_api": "auto"
}
```

Set these in defaults, an agent profile, or an experiment. The URL must identify the same server used by the CLI. The collector starts no server and sends only read requests for the exact root session and linked descendants. `auto` tries the projected v2 export API, falling back on HTTP 404 to the older v1 message/children API; `v1` and `v2` can be selected explicitly. Pagination, identity checks, and a collection budget (20 seconds with at most five seconds per network read) prevent unbounded discovery. Optional Basic authentication uses `OPENCODE_SERVER_USERNAME` and `OPENCODE_SERVER_PASSWORD` from the configured environment. Counts-only snapshots are saved privately as `telemetry/opencode-before.json` and `opencode-after.json`. Resumed usage requires a complete matching prelaunch snapshot. Child and compaction usage are included; overlapping CLI totals are replaced rather than added. Missing components, unfinished activity, conflicting records, and rewritten history retain partial coverage. Completeness describes reported session usage, not unreported provider activity or billing.

For exact logical request counts, custom agent/SDK wrappers can enable `"request_telemetry": true`. This supplies fresh `AGENT_HARNESS_REQUEST_LOG` and `AGENT_HARNESS_INVOCATION_ID` environment variables for each invocation. Instrument dispatch for every model call, including auxiliary and child calls, using the installed harness's recorder:

```python
from agent_harness.request_telemetry import RequestRecorder

recorder = RequestRecorder()
request_id, attempt_id = recorder.start()
# Dispatch one provider attempt here. Report actual provider usage when available.
recorder.usage(request_id, attempt_id, input_tokens=reported_total_input)
recorder.finish(request_id, attempt_id, responded=True)
# After every instrumented request and worker has stopped:
recorder.complete()
```

For retries, retain `request_id` and call `start(request_id=request_id)` to allocate a new attempt ID; finish failed attempts with `responded=False`. Usage updates are cumulative per attempt and deduplicated. `input_tokens` supplied to the recorder must already include cache input; the optional cache fields are subsets, never added again. Missing usage is unknown, including on failed requests: report zero only when the provider guarantees zero. A completed dispatch ledger can establish exact request counts and input even when final output is missing. It must cover every provider dispatch and emit its completion marker only after all workers finish. Merely enabling the setting on an uninstrumented stock CLI does not make counts complete. Interrupted, malformed, unclosed, or inconsistent captures retain partial coverage. Recorded values are reconciled against agent telemetry and are never silently added to overlapping totals.

The harness snapshots sandbox/workspace contents before the first attempt and compares them after the final attempt. It supports dirty and non-Git directories without changing the working tree or Git index. Git workspaces include tracked and non-ignored untracked files; `.git` and harness result directories are excluded. Renames count as a deletion plus a creation. Symlinks are compared as links without reading their targets. File counts include binary files and paths excluded from LOC. Text-only line totals and separate exclusion counts distinguish intentionally omitted content from genuinely unmeasured text. Changes outside the reporting root are outside the measurement scope. Selecting a nested agent `cwd` does not narrow the report when `sandbox_dir` is configured.

Call/token totals sum the entries in `attempts` exactly once; `subagent_ids`, when available, deduplicates children across attempts. If an attempt has an unknown value, the overall value remains `null` and `known_totals` preserves the known subtotal, including subtotals inside provider-retry aggregates. The terminal displays available subtotals, for example `LLM=≥345 (partial)`, instead of hiding them behind `unknown`. Workspace changes are computed once for the whole task, so reverted edits and transient files do not inflate totals. Completed, nonzero-exit, timeout, launch-error, and interrupted invocations preserve the metrics available when they stop. An interrupted CLI run prints its metrics and exits with code 130. Abruptly killing the harness itself can prevent finalization; dry runs do not capture snapshots or metrics.

### Reproducibility / security

- Each experiment and `--repeat` run starts a fresh CLI agent session unless custom `args` select a resume mode without automatic continuation. Claude, Codex, and OpenCode continuation attempts automatically resume the first invocation's exact session; generic adapters retain their existing fresh-invocation behavior.
- Experiments with `initial_project_tarball` restore the project once before their first invocation; continuation attempts retain edits. Other experiments **do not reset the working tree**. For independent code-editing trials use a clean Git worktree, disposable container, or restored snapshot per run. Sequential trials in the same cwd can contaminate each other.
- The harness intentionally does **not** auto-enable permission bypass or unrestricted tool execution. Agent-specific `args` select your desired permission policy.
- Logs can contain source code, credentials embedded in tool output, and private paths. Local result directories use mode `0700` where possible; `umask 077` is recommended. Raw stdout/stderr are preserved.
- For OpenCode `run`, the prompt goes in a positional argument because that is its documented interface. The harness rejects prompts larger than 100 KB to avoid common Linux argument-size limits. Claude/Codex read prompts from stdin.
- Changing `--model` for a wrapper such as `claude-brain` may not override all wrapper/gateway settings. Inspect the outgoing API request to confirm model selection.
- `--repeat` is sequential to avoid agents editing the same workspace concurrently.

## Check actual CLI support

```bash
claude-brain --help
codex exec --help
opencode run --help
opencode debug config  # may display credentials, do not share unredacted
python3 -m unittest discover -s tests -v
```

## Official references

- Claude Code CLI: https://code.claude.com/docs/en/cli-reference
- Codex non-interactive: https://developers.openai.com/codex/noninteractive
- OpenCode CLI: https://opencode.ai/docs/cli/
- OpenCode agents (temperature, top_p, provider options): https://opencode.ai/docs/agents/
- OpenCode config precedence: https://opencode.ai/docs/config/
