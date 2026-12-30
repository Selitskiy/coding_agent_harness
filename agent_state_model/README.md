# Agent state model

Train one shared GRU/RNN estimator on saved coding-agent trajectories, then
export its hidden states for comparison and visualization. The workflow is
**capture → prepare → train → export → visualize**: the harness records evidence,
and this package computes representations and trains the estimator.

The default input is **`coding_agent_harness/results/`**, written by the harness.
Preparation reads saved messages, prompts, source snapshots and validation
captures. It does not launch agents, execute logged commands, rerun validation,
or substitute the current experimental workspace for historical source.

For a worked example, see the [FastCaloSim presentation draft](PRESENTATION.md).
It follows three runs from saved transcripts to trajectory plots and validation results.

Start with [representation choices](#choose-representations-and-dependencies),
[artifact locations](#prepared-data-and-artifacts),
[reading code boundaries](#read-code-boundary-data),
[visualization metrics and formulas](#visualization-metrics-and-formulas), or
[troubleshooting](#troubleshooting). Configure source/result collection in the
[harness capture guide](../README.md#durable-source-and-prompt-captures-for-the-state-model).

## Quick start

Run these commands from `coding_agent_harness`. On the RTX A6000 host, use the
[CUDA 12.1 setup](#pytorch-241-with-cuda-121) for the installation step.

```bash
# Install the state-model extra in your selected Python environment.
python3 -m pip install -e '.[state-model]'

# Defaults include identity aggregation, 128-D message hashing,
# source-metrics code boundaries and fastcalo-cells result boundaries.
python3 -m agent_state_model prepare

# Train with full backpropagation through each trajectory.
python3 -m agent_state_model train --epochs 20

# Use the selected frozen checkpoint to infer all trajectories.
python3 -m agent_state_model export
```

The `state-model` extra installs PyTorch, NumPy, Tree-sitter and its CUDA grammar.
Repeat the install command to update an older environment. The harness and
`python3 -m agent_state_model --help` work without these dependencies.

The default result reference applies to every selected run. If your results
directory contains several tasks, use `--run '*fastcalo*'` to select FastCalo runs.
For other tasks or historical runs with only logged change and status data,
use the previous settings explicitly.

```bash
python3 -m agent_state_model prepare --code-boundary-source changes --result-boundary-source status
```

### PyTorch 2.4.1 with CUDA 12.1

The RTX A6000 host uses `~/pytorch-env` and `torch==2.4.1+cu121`. The general
`torch>=2.4` requirement also allows builds that need newer NVIDIA drivers.
Use [constraints-cu121.txt](../constraints-cu121.txt) when installing or updating
the state-model extras on this host. The constraint applies only to pip commands
that specify it.

```bash
source ~/pytorch-env/bin/activate
python -m pip install -e '.[state-model]' \
  --constraint constraints-cu121.txt \
  --extra-index-url https://download.pytorch.org/whl/cu121
python -m pip check
```

For neural source or message embeddings, install the semantic extra with
the same constraints. This command also repairs an environment where
Transformers disabled PyTorch 2.4.1 during import.

```bash
source ~/pytorch-env/bin/activate
python -m pip install -e '.[state-model,state-model-semantic]' \
  --constraint constraints-cu121.txt \
  --extra-index-url https://download.pytorch.org/whl/cu121
python -m pip check
python -c 'import torch, transformers, sentence_transformers; print(torch.__version__, transformers.__version__, sentence_transformers.__version__)'
```

The expected versions are `2.4.1+cu121`, `4.57.6` and `5.1.2`, respectively.
The import check catches runtime incompatibilities that `pip check` can miss.
The constraints also pin `tokenizers` and `huggingface-hub` for this host.

Add `state-model-visualization` to the extras for trajectory reports.
After changing PyTorch, restart any running Python sessions. Verify the
interpreter, the imported build and a calculation on the first visible GPU.

```bash
python - <<'PY'
import sys
import torch

print(sys.executable, torch.__version__, torch.version.cuda)
assert torch.__version__ == "2.4.1+cu121"
assert torch.version.cuda == "12.1" and torch.cuda.is_available()
assert torch.tensor([1., 2., 3.], device="cuda:0").sum().item() == 6.
print(torch.cuda.get_device_name(0))
PY
```

The CLI defaults to CPU. Use `python -m agent_state_model train --device cuda:0`
for GPU training. The [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v241)
lists the wheel indexes for other hosts.

## Choose representations and dependencies

Code and result representations are selected independently during **prepare**:

| Boundary | Selection | Dimensions | Preprocessing | Terminal loss |
| --- | --- | --- | --- | --- |
| `C0`/`Cf` | [`--code-boundary-source source-metrics`](#code-metrics-from-preserved-source) (default) | 16 | Signed log + training-split scaling | Masked MSE |
| `C0`/`Cf` | `--code-boundary-source changes` | 5 | Signed log + training-split scaling | Masked MSE |
| `C0`/`Cf` | [`source-embedding`](#code-boundaries-from-source-text-embeddings) | Encoder dimension; hash default 256 | Identity | Squared L2 per observed run |
| `R0`/`Rf` | [`--result-boundary-source fastcalo-cells`](#fastcalo-reference-and-generated-output-result-boundaries) (default) | 94 | Signed log + training-split scaling | Masked MSE |
| `R0`/`Rf` | `--result-boundary-source status` | 6 | Signed log + training-split scaling | Masked MSE |

The two source modes use hash-verified harness captures. Their default
`--code-initial-source reference` uses the frozen original code as `C0`;
`segment-start` uses the actual code at the segment's first invocation.
`state_capture` is disabled when omitted from harness configuration and enabled
in the supplied FastCalo experiment. Enabling capture does not change the
preparation defaults shown above. Missing targets remain masked.
The `changes` and `status` alternatives leave `C0` and `R0` unknown, respectively.

**Message and code encoders are independent:**

| Input | Encoder flags | Offline default |
| --- | --- | --- |
| Prompt/message observations `m_i` | `--embedding-model`, `--embedding-revision`, `--embedding-dim` | Lowercased token hashing, 128 dimensions |
| Source text for `C0`/`Cf` | `--code-embedding-model`, `--code-embedding-revision`, `--code-embedding-dim` | Case-sensitive code hashing, 256 dimensions |

Code encoder flags apply to `source-embedding`. Semantic encoders use their native
dimension; the `*-dim` flags select hash dimensions. Frozen model files are local
by default; `--allow-download` explicitly permits retrieval.

Install extras in the interpreter used to run the corresponding command.
On the CUDA 12.1 host, use the [constrained installation commands](#pytorch-241-with-cuda-121).

| Work | Installation |
| --- | --- |
| Harness execution and raw capture | `python3 -m pip install -e .` — standard library only |
| Default preparation, static source metrics, offline embeddings and training | `python3 -m pip install -e '.[state-model]'` |
| Semantic message or code embeddings | `python3 -m pip install -e '.[state-model-semantic]'` |
| Interactive/static trajectory visualization | `python3 -m pip install -e '.[state-model-visualization]'` |

Extras can be combined, for example
`python3 -m pip install -e '.[state-model,state-model-semantic,state-model-visualization]'`.
The existing `state-model-code` extra also installs the default dependencies.

Initialization and supervision are chosen later during **train**. The defaults
are `--cell-type gru --init-mode boundary --init-boundaries both --w-code 0.1 --w-result 0.1`.
Positive weights contribute only when targets are available. See the
[16 boundary combinations](#independent-initial-conditioning-and-terminal-supervision).
Keep each chosen dataset paired with the checkpoint trained from its schema,
encoder configuration, scope and reference.

## Run and debug in VS Code

Open **Run and Debug** and choose an `Agent state model:` configuration from
the launch selector. Press **F5** to debug or **Ctrl+F5** to run without debugging.
The workspace's `.vscode/launch.json` provides these independent entries:

* **train** uses `cuda:0` to train a GRU with 128 hidden features, 20 epochs
  and batch size 4. Edit `--init-boundaries`, `--w-code` and `--w-result`
  in the launch arguments to select the initial inputs and terminal losses.
* **prepare dataset**: read saved `results/` and generate the 128-dimensional
  offline hash-embedding dataset. Its explicit `--aggregation identity` argument
  can be changed to `none` or `code-change`.
* **export states**: infer trajectories using the checkpoint from the VS Code
  training entry.
* **visualize trajectories**: create an interactive PCA/error report from the
  VS Code states export. Install the `state-model-visualization` extra first.
* **smoke test**: run the supplied draft's synthetic architecture checks.

The CLI and VS Code training entries both write to
`agent_state_model/artifacts/training/` by default. The VS Code export
writes `agent_state_model/artifacts/vscode-states.pt`. Preparation writes
the shared `agent_state_model/artifacts/dataset.pt`.
Use preparation before training when the dataset needs to be created or refreshed;
use export after a VS Code training run has produced its checkpoint. Visualization
then writes `agent_state_model/artifacts/vscode-trajectories.html` with adjacent CSV/JSON files.
Change its output extension to `.png`, `.svg`, or `.pdf` for a static figure.

All five state-model launch entries set `python` to
`${userHome}/pytorch-env/bin/python`. The harness entry keeps the workspace
interpreter. On another machine, change each state-model `python` path or
remove that field to use the selected VS Code interpreter. For CPU training,
change the training entry's `--device` value to `cpu`. Useful breakpoints are
`train()` in `training.py` and `AgentStateModel.forward()` in `model.py`.

The **prepare dataset** entry inherits `source-metrics` and `fastcalo-cells`.
To switch only the code representation to source-text embeddings, append the
following pair to its `args` array.

```json
["--code-boundary-source", "source-embedding"]
```

If preparation writes a different `--output`, update
`--dataset` in both train and export. Keep export's `--checkpoint` aligned with
training's output directory and visualization's `--states` aligned with export's
output. Retrain after changing representations before exporting again.

See the [VS Code Python debugging guide](https://code.visualstudio.com/docs/python/debugging)
for launch selection and interpreter settings.

## Prepared data and artifacts

Artifacts are written under the Git-ignored `agent_state_model/artifacts/` by
default; each CLI command can select another output path:

| File | Contents |
| --- | --- |
| `dataset.pt` | Frozen embeddings, boundary vectors and masks, source-line references, run metadata |
| `dataset.json` | Preparation summary, observed-feature counts, skipped runs and reasons |
| `training/model.pt` | Best model and optimizer state, architecture, scaling, split IDs and dataset hash |
| `training/history.json` | Training and validation losses by epoch |
| `training/split.json` | Reproducible experiment/session group assignment |
| `training/metrics.json` | Selected model's losses, test evaluation, message baselines, and mode-dependent code/result prediction and copy-initial baselines |
| `states.pt` | Per-observation hidden states, final states, prediction errors and provenance |

The dataset stores embeddings rather than raw message bodies. Embeddings and
source references can still contain information about the underlying experiments.
Each preparation also saves the exact normalized text fragments under the
corresponding `results/<run>/` directory, as described below.

For a short pipeline check on a bounded subset:

```bash
python3 -m agent_state_model prepare \
  --results-dir results --run '*fastcalo*' --limit-runs 12 \
  --max-exchanges 128 --embedding-dim 64 \
  --output agent_state_model/artifacts/smoke-dataset.pt
python3 -m agent_state_model train \
  --dataset agent_state_model/artifacts/smoke-dataset.pt \
  --output agent_state_model/artifacts/smoke-training \
  --epochs 2 --hidden-dim 32
```

`--run` and `--adapter` can be repeated. A prefix limit is explicit and recorded;
**terminal losses are disabled for truncated trajectories**, because their final
code and result belong to a later, unobserved part of the run. Do not use a
short smoke run to infer research performance.

### Read code boundary data

The harness's source manifests list files and hashes. `prepare` creates the code
statistics or vectors. These locations are relative to `results/<run>/`:

| Data | Location |
| --- | --- |
| Original code reference | `state_capture/references/code/manifest.json` and `files/` |
| Actual invocation start/end source | `<invocation>/state_capture/start/` and `end/` |
| Static `C0`/`Cf` features | `message_fragments/<preparation-id>/manifest.json` → `trajectories[].code_boundary.measurements.c0.features` and `.cf.features` |
| Effective target masks | The same manifest → `trajectories[].boundaries.c0.dataset_mask` and `.cf.dataset_mask` |
| Aggregate/per-file source embeddings | `message_fragments/<preparation-id>/code_embeddings.pt` |

Omit `<invocation>/` for the first invocation; continuation/retry directories keep
their harness paths. The preparation summary's `fragment_exports` identifies the
exact manifest/vector files, so no hardcoded preparation ID is needed.

Read statistics from the dataset summary produced by the source-metrics example:

```python
import json
from pathlib import Path

summary = json.loads(Path("agent_state_model/artifacts/source-cells-dataset.json").read_text())
for exported in summary["fragment_exports"]:
    manifest = json.loads(Path(exported["manifest_file"]).read_text())
    for trajectory in manifest["trajectories"]:
        code = trajectory.get("code_boundary") or {}
        for key in ("c0", "cf"):
            measurement = code.get("measurements", {}).get(key, {})
            mask = trajectory["boundaries"][key]["dataset_mask"]
            print(trajectory["run_id"], key, measurement.get("features"), "used components:", sum(mask))
```

Read code embeddings from the source-embedding example. The standalone artifact
stores vector lists; the dataset's sample `c0`/`cf` fields are tensors:

```python
import json
from pathlib import Path
import torch

summary = json.loads(Path("agent_state_model/artifacts/code-embedding-dataset.json").read_text())
for exported in summary["fragment_exports"]:
    data = torch.load(exported["code_embeddings_file"], map_location="cpu", weights_only=True)
    for trajectory in data["trajectories"]:
        for key in ("c0", "cf"):
            boundary = trajectory["boundaries"][key]
            print(trajectory["run_id"], key, "used components:", sum(boundary["dataset_mask"]))
            if all(value is not None for value in boundary["embedding"]):
                aggregate = torch.tensor(boundary["embedding"])
                print("aggregate:", tuple(aggregate.shape), "norm:", aggregate.norm().item())
            report = trajectory["code_boundary"]["measurements"].get(key, {})
            for source in report.get("files", []):
                vector = torch.tensor(source["embedding"])
                print(source["path"], tuple(vector.shape), "norm:", vector.norm().item())
```

Unavailable statistics have missing/null measurements and false masks. Full
captured endpoint values can remain inspectable even when prefix truncation
disables their use as dataset targets. Successful preparation retains only the
newest fragment generation for each processed run; raw source captures remain
available to recompute another representation. See [fragment retention](#saved-message-fragments).

## Observations and continuation handling

The input sequence is `[m0, m1, ..., mN]`. `m0` is the initial prompt. Subsequent
observations are new message/step content, including available tool calls,
results, and compaction summaries. They are not claimed to correspond exactly
to API request counts across different providers.

* Claude: prefer the preserved parent transcript and remove ID-backed replays. Ignore sidechains,
  retransmitted API request blobs, token accounting and stream deltas.
* Codex: read canonical rollout `response_item` events and compaction summaries,
  excluding duplicate `event_msg` echoes and replacement histories. When only CLI
  JSONL is present, read completed items.
* OpenCode: read text/reasoning and completed/error tool events from CLI JSONL;
  retain the step ID as the grouping identity for assistant output.

### Three message aggregation modes

Choose the unit of `m_i` with `prepare --aggregation MODE`:

| Mode | One observation after `m0` |
| --- | --- |
| `none` | One retained, normalized log record; no joining with neighboring records |
| `identity` (default) | Consecutive records with the same session, **role**, and nonempty logical message identity, for every role |
| `code-change` | All retained records, across roles and message identities, through a qualifying editing tool result |

All modes use the same source selection, replay removal and prompt handling.
`none` does not restore duplicate echoes, sidechains or ignored stream deltas;
a single source record may already contain multiple content blocks or a tool
request/result pair. Every mode keeps `m0` separate and retains role markers
before each member's text. Identity aggregation never joins across an intervening
different record. Missing identities remain separate; tool-call IDs link actions
to results rather than equating messages of different roles. When a session ID is
unavailable, identity matching is scoped to the source file.

For Claude, identity is `message.id`, falling back to record `uuid`; for Codex,
it is the saved item/message ID, falling back to call ID or ordinal. OpenCode
uses its step ID, falling back to message ID. This is a log grouping key, not
the assistant's persona or model name. The default extends the earlier
assistant-only grouping to user/tool/context records when their IDs support it.

Use separate datasets and training directories when comparing modes:

```bash
python3 -m agent_state_model prepare --aggregation none \
  --output agent_state_model/artifacts/dataset-none.pt
python3 -m agent_state_model prepare --aggregation identity \
  --output agent_state_model/artifacts/dataset-identity.pt
python3 -m agent_state_model prepare --aggregation code-change \
  --output agent_state_model/artifacts/dataset-code-change.pt
```

`--max-exchanges N` now counts the selected aggregated observations after `m0`.
The dataset, summary, sample metadata, fragment records/manifests, checkpoint and
state export record the aggregation configuration. Export rejects a checkpoint
whose aggregation mode or filters differ from the dataset. Prepare and retrain
when changing modes; older checkpoints/datasets without aggregation metadata
remain usable together, but cannot be mixed with newly prepared datasets.

### Code-change boundaries: implementation and evidence

The implemented pipeline separates normalization (`data.events`), structured tool
extraction (`code_changes.tool_records`), request/result correlation
(`code_changes.ChangeDetector`) and observation assembly (`aggregation.aggregate`).
It inspects saved records only; it does not execute commands or read live project
files. Boundaries supplement message identities rather than replacing their use
for replay removal.

A fragment begins after the preceding change boundary (the first begins after
`m0`) and includes reasoning, reads, tool results, unsuccessful attempts, the edit
request and its result. An edit request alone does not end it. Independent editing
requests already pending in parallel are collected through their results before
closing the fragment. This is an ordered interval, not proof that every included
message caused the change. A source record with multiple edit results remains
one record. Fresh sessions are never joined into a code-change fragment.

The detector recognizes:

* Native editing tools such as `Edit`, `Write`, `MultiEdit` and `apply_patch`, plus
  completed Codex CLI `file_change` items. A completed qualifying operation has
  `confidence: "reported"`; it is not a verified filesystem difference.
* Common shell writers: redirections, `tee`, in-place `sed`/`perl`, copy/move/delete,
  shell `apply_patch`, and literal Python writes in heredocs or `python -c`.
  These have `confidence: "heuristic"`. Literal paths are inspected using shell
  tokenization and Python AST parsing, without evaluation. Codex shell processes
  that return a session ID can be followed through `write_stdin` completion.

Requests/results are correlated by tool-call ID within the session. Explicit
errors, known nonzero exit codes, unknown outcomes and reported no-ops do not
create a boundary. These rules can miss partial writes from failed commands.
Shell success also cannot establish whether a conditional branch actually wrote
different content. Indirect script execution without a visible writer, dynamic
paths, arbitrary filesystem tools, and child-agent edits may be missed. No
historical intermediate source snapshot is invented from these signals.

By default, source/configuration extensions and build descriptions count; temporary
and common build/generated paths are excluded. Absolute paths outside the saved
`workspace_root` (or `cwd`) are excluded when that metadata exists. Relative paths
remain heuristic because a tool may have changed its working directory.
`--code-change-include` and `--code-change-exclude` are repeatable globs that each
**replace** their corresponding defaults. Includes match the filename or path;
excludes match the path. An empty exclusion string disables default exclusions:

```bash
python3 -m agent_state_model prepare --aggregation code-change \
  --code-change-include '*.cpp' --code-change-include '*.h' \
  --code-change-include CMakeLists.txt \
  --code-change-exclude '*/build/*' --code-change-exclude '/tmp/*' \
  --output agent_state_model/artifacts/source-edits.pt
```

Text after the last detected edit is retained with `end_reason: "trajectory_end"`.
A run without detected edits still has one fragment after the prompt. Pending
edit calls at the end are counted as `unresolved_edit_calls`; an incomplete parallel
batch is retained with its available evidence, without claiming a completed batch.
Compaction summaries remain content within the interval rather than edit boundaries.

For example, in run `20261211-091304-fastcalo-claude-49b62774`,
`continue-2/telemetry/e7b64e8c-097c-4254-84c4-f6450efac9a2.jsonl:340`
requests a Bash/Python write to `../FastCaloSimAnalyzer/CMakeLists.txt`.
The matching result at line 342 reports `Updated main CMakeLists.txt`.
Code-change mode closes a fragment at that result, with heuristic evidence and
references to both records. On this saved run, the modes produce 966, 795 and
20 observations respectively, including the prompt; the last mode detects 18
edit boundaries and retains the final tail.

The next step for **verified** boundaries would be instrumenting editing tools
to save before/after content hashes or diffs and their call IDs. The current
run-level `files_changed.json` contains only net changes and cannot supply that
per-operation verification. This collector is a future extension, not part of
the offline detector.

Code-change observations include the edit itself and represent information
available after it. To evaluate prediction of an edit's contents, use inputs
ending before the edit request reveals its patch.

Exactly one transcript or CLI source is used per invocation. Continuations are
read in metadata order and stitched when they share a session. A known change
to a fresh session resets the recurrent trajectory. Provider retries are
included using the same rule. Related segments stay in the same split.
Subagent logs are not interleaved into the parent's timeline.

Discovery reads only `results/*/metadata.json`, so nested validators,
continuations and `latest` symlinks do not become extra experiments. A missing
invocation log or historical prompt causes an explicit skip. A current prompt
file is accepted only if it matches the saved SHA-256; otherwise logged initial
user context is used and the provenance gap is recorded. Plain text and
unrecognized log formats are not silently turned into synthetic trajectories.

## Saved message fragments

Every successful `prepare` invocation creates a new timestamp-plus-UUID
preparation ID. For each processed experiment, it writes:

```text
results/<run-folder>/message_fragments/<preparation-id>/fragments.jsonl
results/<run-folder>/message_fragments/<preparation-id>/manifest.json
```

`<run-folder>` is the original experiment folder, such as
`20261211-091304-fastcalo-claude-49b62774`. The preparation ID is generated
automatically and shared by all experiments processed in that invocation.
Even identical repeated commands create new directories and files. After both
new files have been completed, preparation removes all older subfolders from
that experiment's `message_fragments/`, including incomplete previous exports.
Only the newest successful export is retained, regardless of aggregation mode;
no older export is reused as an input cache. A failed write preserves the previous
completed export. Preparations writing to the same run are serialized with a
local `.prepare.lock` file. Original transcripts and other runs are untouched.

`fragments.jsonl` contains one JSON object per normalized `m_i`, including `m0`.
For included observations, the `text` string is the exact input to the embedding
encoder, including role markers and original newlines. Each record includes:

| Field | Meaning |
| --- | --- |
| `preparation_id` | The preparation that created this file |
| `run_id` | Exact trajectory ID, including a session-segment suffix when present |
| `group_id` | Original experiment folder ID |
| `observation_index` | Zero-based `i` within that trajectory |
| `text` | Complete normalized text fragment |
| `text_sha256` | SHA-256 of the UTF-8 text string |
| `included_in_dataset` | Whether this fragment was selected for embedding |
| `embedding_index` | Corresponding row in the sample's `x` tensor, or `null` when excluded |
| `aggregation` | Mode, version and applicable code-change filters/policy |
| `provenance` | First source/line, role, complete ordered `members`, fragment end reason and any edit evidence |

Each provenance member retains its own source, line, role, session and identity,
plus structured tool envelopes when present. `additional_lines` is retained for
compatibility but contains only extra lines in the **first source file**; use
`members` for fragments spanning continuation files. `code_changes` identifies
the tool, call ID, target paths, confidence and request/result references.
These fields are retained in the dataset and state export. The visualization
source panel and coordinate CSV show aggregation, fragment end and edit evidence;
the first-source link remains a starting point, while the fragment archive holds
all member references.

**All extracted fragments are saved**, including those beyond `--max-exchanges`.
Excluded tail fragments have `included_in_dataset: false` and
`embedding_index: null`; they are not supplied to the encoder. When a run has
multiple session trajectories, their records share the file but each `run_id`
starts its own observation index at zero.

The manifest records counts, each trajectory's one-based `first_line` in the
JSONL file, the file's SHA-256, embedding configuration, and SHA-256 fingerprints
of `data.py`, `aggregation.py`, `code_changes.py`, `cli.py`, `embeddings.py` and
`fragments.py`. It is written after
the fragment file is complete. Fragment-file line numbers are separate from
the original log line numbers recorded in `provenance`.

`dataset.pt` and its adjacent summary JSON record the preparation information
under `preparation` and all current export paths/hashes under `fragment_exports`.
Each sample also records its file, hash and trajectory offset under
`metadata.message_fragments`, which is retained by state export. Use these
references to find the exact fragment version associated with a dataset. Preparing
the same run again deletes its previous fragment export, so older datasets' raw
fragment paths may no longer exist. Their cached embeddings remain in the dataset.
Copy fragments elsewhere first if you need to retain text from multiple modes.

List the files associated with the default dataset without loading PyTorch:

```bash
python3 - <<'PY'
import json
from pathlib import Path

summary = json.loads(Path("agent_state_model/artifacts/dataset.json").read_text())
print("Preparation:", summary["preparation"]["id"])
for exported in summary["fragment_exports"]:
    print(exported["file"])
PY
```

These files contain the actual normalized prompt, message and tool text.
Preparation needs write access to the selected experiment directories. Skipped
runs receive no new fragment archive and remain listed under `skipped` in the
dataset summary. An unsuccessful write fails preparation instead of silently
reusing an earlier file. Temporary files from an interrupted write are not
complete exports; use the manifest and dataset references to identify completed
files. The next successful export removes these older incomplete directories too.
Skipped runs are not cleaned up. Cleanup errors fail preparation instead of being
silently ignored.

## Message embeddings

The default **message** encoder uses deterministic, signed unigram/bigram feature hashing
and L2 normalization. It needs no downloads or fitted vocabulary, consumes the
whole observation, and provides a **lexical pipeline baseline**, not a pretrained
semantic representation.

For the frozen Sentence Transformer option discussed in the document:

```bash
python3 -m pip install -e '.[state-model-semantic]'
python3 -m agent_state_model prepare \
  --embedding-model /path/to/local/sentence-transformer \
  --output agent_state_model/artifacts/semantic-dataset.pt
```

Local model files are required by default. To request a model download explicitly:

```bash
python3 -m agent_state_model prepare \
  --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
  --allow-download
```

Use `--embedding-revision` to pin a repository revision for reproducible work.
Long observations are token-chunked to the encoder's context limit and combined
using length-weighted mean pooling, rather than silently discarding the tail.
Encoder configuration is saved with the dataset and checked during export.
This optional backend requires its additional dependencies and model files; the
offline hashing path is sufficient for pipeline tests.

Source-text embeddings have a separate encoder and flag family, described in
[code boundaries from source-text embeddings](#code-boundaries-from-source-text-embeddings).

## Initial and terminal boundaries

Here, `C0` and `R0` describe the initial code and result features; `Cf` and `Rf`
describe the terminal code and result features. These numerical boundaries are
independent of the `--aggregation code-change` boundaries used to divide message
fragments. The configuration choices below apply to all three aggregation modes.

### Independent initial conditioning and terminal supervision

**Initial conditioning and terminal supervision can be enabled independently.**

| Configuration | Initial seed | Terminal losses | Training flags |
| --- | --- | --- | --- |
| No boundaries | Zero | Disabled | `--init-mode zero --w-code 0 --w-result 0` |
| Initial boundary only | Encoded from `C0`, `R0`, and availability masks | Disabled | `--init-mode boundary --w-code 0 --w-result 0` |
| Final boundary only | Zero | Enabled | `--init-mode zero --w-code 0.1 --w-result 0.1` |
| Both boundaries | Encoded from `C0`, `R0`, and availability masks | Enabled | `--init-mode boundary --w-code 0.1 --w-result 0.1` |

Use `python3 -m agent_state_model train` to choose which of the four boundaries
to use from one prepared dataset. The default uses all available boundaries.
Only observed targets with positive weights contribute to the terminal losses.

With `--init-mode boundary` (the default), `--init-boundaries` selects the inputs
to the seed before the prompt. The two terminal weights independently select
the targets for the final state.

| Initial selection | Seed input | Terminal selection | Terminal flags |
| --- | --- | --- | --- |
| `--init-boundaries both` (default) | `C0` and `R0` | Both (default) | `--w-code 0.1 --w-result 0.1` |
| `--init-boundaries code` | `C0` only | `Cf` only | `--w-code 0.1 --w-result 0` |
| `--init-boundaries result` | `R0` only | `Rf` only | `--w-code 0 --w-result 0.1` |
| `--init-boundaries none` | Fixed zero seed | Neither | `--w-code 0 --w-result 0` |

Pair any initial selection with any terminal selection. This gives **4 × 4 = 16
boundary combinations** for GRU and vanilla RNN. For example, train two models
from the same `dataset.pt` and keep their checkpoints separate.

```bash
# Results only, R0 and Rf
python3 -m agent_state_model train \
  --init-boundaries result --w-code 0 --w-result 0.1 \
  --output agent_state_model/artifacts/training-results-only

# Code only, C0 and Cf
python3 -m agent_state_model train \
  --init-boundaries code --w-code 0.1 --w-result 0 \
  --output agent_state_model/artifacts/training-code-only

# Export uses the selection saved in the chosen checkpoint.
python3 -m agent_state_model export \
  --checkpoint agent_state_model/artifacts/training-results-only/model.pt \
  --output agent_state_model/artifacts/states-results-only.pt
```

For a mixed experiment, `--init-boundaries code --w-code 0 --w-result 0.1`
conditions on `C0` and supervises only `Rf`. Changing the selection requires a
new training run. You can reuse the prepared dataset whenever it contains the
required measurements. Check `boundary_observed_components` in `dataset.json`.

The three `--init-mode` choices determine how the seed is constructed.

* **`zero`** uses a fixed all-zero seed.
* **`learned`** uses one trainable hidden-state vector shared across experiments.
  It starts at zero and is optimized with the model.
* **`boundary`** uses a trainable encoder for the selected initial values and
  their availability masks. Selecting `none` bypasses the encoder and starts
  from zero.

`zero` and `learned` ignore `--init-boundaries`. Excluded inputs supply neither
values nor availability information to the encoder. Feature dimensions and
parameter shapes stay fixed. When fitting training statistics, each excluded
initial vector is also omitted from the scale shared with its terminal target.
For example, in results-only initialization the code scale uses only observed
`Cf` values. Diagnostic copy baselines can still use saved initial measurements.

`model.pt`, `metrics.json` and the exported states record `architecture.init_mode`,
`architecture.init_boundaries` and the loss `weights`. Export accepts older
checkpoints without the selector and uses their original `both` default and
saved scaling statistics.

The default terminal-loss weight is `0.1` for each target.
Setting a terminal weight to zero removes its contribution to optimization.
Unweighted decoder errors may still be reported as metrics.

For example, train with a learned shared seed and result-only supervision:

```bash
python3 -m agent_state_model train \
  --init-mode learned --w-code 0 --w-result 0.1 \
  --output agent_state_model/artifacts/training-learned-results
```

### Prompt consumption and terminal loss flow

The initial prompt `m0` is consumed in every configuration. **Zero initialization
means the seed before processing the prompt is zero**, not that the hidden state
after the prompt is zero. With `x0 = encoder(m0)`, the first stored state is
schematically `h0 = Cell(x0, seed)`. Even with a zero or shared learned seed,
different prompts can therefore produce different initial trajectory states.
When feedback inputs are enabled, their channels are zero for this first step
because no earlier prediction or reconstruction exists.

**Terminal boundaries are soft training constraints.** After the last valid
observation, two decoders predict `Cf` and `Rf` from the final hidden state `hf`.
Their masked prediction errors contribute to the objective as
`w_code * code_loss + w_result * result_loss`, alongside the independently
configured message-prediction, reconstruction and consistency losses. Backward
propagation carries these terminal errors through the recurrent trajectory and,
when trainable, its initial seed or boundary encoder.

Actual terminal targets enter only the loss. They are not inputs to the recurrent
updates, do not replace the final hidden state, and do not force decoder outputs
to equal the targets exactly. The frozen model can infer a trajectory without
knowing its actual terminal targets. With terminal weights zero, the default
message-prediction and reconstruction objectives still train the state estimator.

Availability masks apply separately to each code/result component. A positive
weight does not activate missing targets, and an explicitly truncated preparation
prefix disables both terminal targets for that sample because its endpoint
precedes the experiment's final state.

### Available measurements and custom boundary data

`Cf` and `Rf` enter the loss only, never the forward recurrence. Initial boundary
features have explicit availability masks. Unknown values contribute neither
fake zero targets nor loss. Numerical statistics use signed `log1p`
and per-feature scaling **fitted on the training split only**. Source-text code
embeddings use an identity transform, preserving their geometry. Features never
observed during training are masked in validation/test as well.

By default, `prepare` measures the saved reference and generated source trees
for `C0` and `Cf`. It uses the FastCalo reference for `R0` and the captured
OpenMP output for `Rf`. Missing snapshots or output leave the corresponding
vectors masked. There is no automatic fallback to logged statistics.

For historical runs with limited captures, you can select either alternative
independently.

* `--code-boundary-source changes` masks `C0` and uses logged lines added/removed
  and files created/modified/deleted for `Cf` where coverage is complete.
* `--result-boundary-source status` masks `R0` and uses the validator pass
  indicator, exit code, duration and recorded task-status indicators for `Rf`.

FastCalo validation records the selected public comparisons under
`validation.numerical_validation`. The four per-call verdicts are in root
`fidelity_tests`. Only public call 1 supplies the 46-cell result boundary.
Historical marker-based passes retain their original meaning.

With missing initial boundaries, `--init-mode boundary` produces a shared seed
from missingness indicators; it cannot recover an unrecorded code state.
`--init-mode zero` and `--init-mode learned` provide explicit alternatives.

### Code metrics from preserved source

The default `--code-boundary-source source-metrics` computes **16 code-size and
structure features** identically for `C0` and `Cf`. Result vectors are selected
independently with `--result-boundary-source`.

Enable the harness's [`state_capture`](../README.md#durable-source-and-prompt-captures-for-the-state-model)
before collecting new runs. The supplied FastCalo experiment now does this. Its
reference is the untouched `~/FCS-GPU-Cuda/FastCaloSimAnalyzer/FastCaloGpu/src`,
and its workspace scope is the analogous directory under the OpenMP port.
Preparation reads **hash-verified saved sources**, without reading the current
experimental workspace or executing code. Reference, actual invocation starts,
and actual invocation ends are preserved separately. Archived delivered prompts
also provide a durable `m0` after the configured prompt file changes.

| Feature names, in vector order | Definition |
| --- | --- |
| `files.count` | Number of included source files |
| `lines.total` | Physical lines, including blank and comment lines |
| `lines.code` | Nonblank physical lines remaining after comment removal |
| `statements.total` | Logical statements in all function bodies |
| `comments.lines` | Lines containing a comment; mixed code/comment lines count in both categories |
| `comments.code_ratio` | Comment lines divided by code lines; unknown when there are no code lines |
| `functions.count` | Function definitions, including methods, constructors/destructors, kernels and lambdas; exclude prototypes |
| `function.code_lines.mean`, `.max` | Mean/maximum code lines over each complete function definition's span |
| `function.statements.mean`, `.max` | Mean/maximum logical statements per function |
| `function.parameters.mean`, `.max` | Mean/maximum explicit parameter declarations; `void` means zero, implicit `this` and template parameters are excluded |
| `function.cyclomatic.total`, `.mean`, `.max` | Sum/mean/maximum source-level cyclomatic complexity |

Logical statements include local declarations, expressions, control statements
and jumps. Braces, case labels, function declarations outside bodies and `for`
header clauses do not add statements. Nested lambdas own their body statements
and decisions, so totals count them once. Complexity starts at one per function
and adds decisions for `if`, loops, non-default `case`, `catch`, conditional
expressions, `&&` and `||`. It describes written-source structure, without
enumerating feasible runtime paths.

The pinned Tree-sitter CUDA grammar parses both C++ and CUDA files. Sources are
analyzed once per physical file; includes and macros are not expanded, and
conditional-compilation branches are counted as written. The versioned annotation
whitelist (`__DEVICE__`, `__HOSTDEV__`, `KOKKOS_INLINE_FUNCTION`, `KOKKOS_FUNCTION`)
is blanked outside preprocessor directives while preserving positions. Strings,
raw strings and comments are distinguished by the lexical scanner. These are
source-inventory metrics, covering the selected `src` subtree; headers elsewhere
and build configuration require additional scopes.

Missing, incomplete or hash-invalid snapshots make their vector unknown. Syntax
errors mask structural totals across the scope; independently measured physical
lines, code lines and comments remain available. Non-UTF-8 files retain physical
line counts but make lexical and structural totals unknown. An empty measured
scope has zero counts; means/maxima over no functions are undefined and masked.
Per-file/function measurements, parser diagnostics, tree hashes and extractor
configuration are saved in each sample's `code_boundary` metadata and the fresh
fragment manifest. Partial function inventories never become falsely complete
totals.

By default, `--code-initial-source reference` sets `C0` to the frozen original code
and records `c0_semantics=reference_original_codebase`. This also applies to fresh
sessions after earlier edits. Use **`--code-initial-source segment-start`** for the
actual source at that segment's first invocation, labeled `actual_segment_start`.
A resumed segment retains its first invocation's start and last invocation's end.
Each fresh session receives its own endpoint. The reference tree hash, scope,
feature schema, parser versions and extractor source hash must match across runs
and between dataset/checkpoint; incompatible export requires preparing/training
again. A checkpoint using the five change features cannot consume this schema.

```bash
python3 -m pip install -e '.[state-model]'

python3 -m agent_state_model prepare --run '*fastcalo*' \
  --code-boundary-source source-metrics \
  --result-boundary-source fastcalo-cells \
  --output agent_state_model/artifacts/source-cells-dataset.pt

python3 -m agent_state_model train \
  --dataset agent_state_model/artifacts/source-cells-dataset.pt \
  --output agent_state_model/artifacts/source-cells-training \
  --init-mode boundary --w-code 0.1 --w-result 0.1

python3 -m agent_state_model export \
  --dataset agent_state_model/artifacts/source-cells-dataset.pt \
  --checkpoint agent_state_model/artifacts/source-cells-training/model.pt \
  --output agent_state_model/artifacts/source-cells-states.pt
```

Use enough independent runs for the default train/validation/test split. Both
boundary-source flags above can be omitted in the CLI and VS Code. A prefix
selected with `--max-exchanges` keeps `C0` but disables both terminal targets.

`training/metrics.json` adds `code_baselines.<split>.copy_c0`: predict the terminal
code vector by copying the initial vector. It reports masked, scaled MSE with
equal weight per observed run and `null` when there are no comparable targets.
The learned model's corresponding loss is `<split>.code`. These measures depend
on the selected scope and do not establish port correctness; numerical result
supervision remains separate.

### Code boundaries from source-text embeddings

Select **`--code-boundary-source source-embedding`** to represent each saved source
snapshot by a frozen text embedding. `C0` and `Cf` use the same source scope,
encoder and pooling rules; `--code-initial-source reference|segment-start` selects
the original reference or actual segment start as before. No source parsing or
successful compilation is needed. Missing or invalid captures are fully masked.

With no code model specified, the encoder is a **case-sensitive C++ token-hashing
baseline**, with 256 dimensions by default. It retains punctuation and multi-token
operators, preserves identifier case, and includes comments. This is a lexical
representation; it does not establish semantic equivalence or program correctness.
It is separate from the existing message hash encoder, which lowercases text.

```bash
# Offline source-code embedding baseline; needs only the state-model extra.
python3 -m agent_state_model prepare --run '*fastcalo*' \
  --code-boundary-source source-embedding \
  --code-embedding-dim 256 --code-chunk-tokens 512 \
  --result-boundary-source fastcalo-cells \
  --output agent_state_model/artifacts/code-embedding-dataset.pt

python3 -m agent_state_model train \
  --dataset agent_state_model/artifacts/code-embedding-dataset.pt \
  --output agent_state_model/artifacts/code-embedding-training \
  --init-mode boundary --w-code 0.1 --w-result 0.1

python3 -m agent_state_model export \
  --dataset agent_state_model/artifacts/code-embedding-dataset.pt \
  --checkpoint agent_state_model/artifacts/code-embedding-training/model.pt \
  --output agent_state_model/artifacts/code-embedding-states.pt
```

For a frozen semantic code encoder, install `.[state-model-semantic]` using
the [CUDA 12.1 instructions](#pytorch-241-with-cuda-121) on the GPU host. For
example, prepare a separate dataset with a general-purpose Sentence Transformer.

```bash
python -m agent_state_model prepare --run '*fastcalo*' \
  --code-boundary-source source-embedding \
  --code-embedding-model sentence-transformers/all-MiniLM-L6-v2 \
  --allow-download \
  --output agent_state_model/artifacts/semantic-code.pt
```

Check `semantic-code.json` for `code_boundary.extractor.encoder.kind` equal
to `sentence-transformer` and inspect `code_boundary_availability` for the
number of observed `c0` and `cf` vectors. Pass `semantic-code.pt` as the dataset
for training and export. To use a different model, specify
`--code-embedding-model /path/to/local/encoder` or a Sentence Transformer model ID.
Use `--code-embedding-revision` to select a particular model revision. Models are
loaded locally by default; `--allow-download` explicitly permits retrieval.
Remote model code is disabled. The model must expose a Transformer tokenizer and
Sentence Transformer `sentence_embedding` output. Select a model appropriate for
C++/CUDA; its own tokenizer may normalize case even though our source preprocessing
preserves it. Semantic models use their native embedding dimension, independently
of `--code-embedding-dim`. Message embedding options remain independent.

Every included file is processed in sorted relative-path order. The encoder sees
a `// file: <relative path>` prefix and token chunks of the original UTF-8 text,
with CRLF/CR normalized to LF. Chunks are disjoint and cover **every source token**.
The token budget includes filename prefix and special-token overhead and is
capped by the model's context limit. A prefix too long to leave room for source
tokens makes that boundary unavailable. Source tokens are never silently
truncated. Semantic chunks are passed as token IDs directly to the model, avoiding
decode/re-tokenization changes. `--code-embedding-batch-size` controls batching.

Each chunk embedding is normalized, then averaged using its source-token count.
File means are combined with the same weights, and the final codebase vector is
normalized. Empty files receive one unit of weight and their filename embedding;
a valid empty scope has a known zero vector. Encoder failures, invalid UTF-8 or
bad snapshot hashes mask the entire boundary, rather than averaging only a
successfully processed subset. File additions/deletions affect the aggregation;
large unchanged files can dominate a small edit, so inspect per-file vectors too.

`code_features` names the coordinates `code.embedding.0`, `code.embedding.1`, etc.
Each sample's `code_boundary.measurements.c0/cf` contains its aggregate vector,
norm, source-token/chunk counts, per-file vectors and exact chunk token intervals.
The fresh preparation also writes:

```text
results/<run>/message_fragments/<preparation-id>/code_embeddings.pt
```

Load this with `torch.load(path, weights_only=True)`. Its `trajectories[]` records
contain `code_boundary` measurements and `boundaries.c0/cf` vectors with effective
dataset masks. The adjacent `manifest.json`, the dataset's `fragment_exports`,
and the preparation summary identify the file and SHA256. Explicitly truncated
trajectories retain the full captured vectors for inspection while their dataset
`Cf`/`Rf` masks disable terminal supervision. As with other fragment exports, a
successful new preparation removes the preceding generation's export directory.

The frozen semantic encoder is identified by actual weight, tokenizer and model
configuration fingerprints, package versions, revision/path and chunk/pooling
rules. The source extractor itself is hashed. Within one preparation, identical
source contents/relative paths and encoder configurations reuse an in-memory
embedding cache; changing either invalidates the key. A new preparation recomputes
the vectors and publishes fresh files. Checkpoint export rejects a different
encoder, reference, source scope, preprocessing or representation. Retrain after
switching between metrics and embeddings, even when dimensions happen to match.

Embedding code boundaries use **identity preprocessing** and a **per-run squared
L2 code loss**, summed across coordinates and averaged across observed runs. This
avoids applying statistical-count transforms to embeddings or diluting the loss
when embedding dimension increases. `C0` conditions the initial state with
`--init-mode boundary` and `--init-boundaries both` or `code`. The `--w-code`
weight controls terminal supervision for `Cf`. All initialization choices and
GRU/RNN cells remain available.

`training/metrics.json` adds `code_prediction.<split>.model` and `.copy_c0`, with
`squared_l2`, `cosine_similarity`, mean prediction/target norms, `runs` and
`cosine_runs`. Cosine similarity is `null` for zero-norm vectors; their squared L2
loss remains defined. `code_baselines.<split>.copy_c0` repeats the baseline for
comparison. Empty/unobserved splits have null predictor metrics. Compare with the
copy-initial-code baseline: high similarity can result from mostly unchanged
source. Numerical `Rf` validation remains a separate correctness signal.

### FastCalo reference and generated-output result boundaries

In `fastcalo-cells` mode, **`R0` encodes the desired reference result** and **`Rf`
encodes the generated OpenMP cell map**. `R0` is known at the beginning of the
task; it is not a measured output from the unmodified initial program. Its saved
semantic label is `desired_reference_result`. `Rf` is labeled
`observed_generated_result`. The reference is not substituted for generated
output when a capture is missing or validation fails.

The default reference is
[`configs/validation/fastcalo_reference_seed42.json`](../configs/validation/fastcalo_reference_seed42.json),
which contains the **46 unique cell IDs and expected energies** extracted from
the untouched CUDA source's seed-42 initializer. The reference records its source
file, source hash and initializer location. `--result-reference PATH` selects a
different fixture with the same versioned 46-cell, seed-42, tolerance-0.01 schema;
its identity and full file SHA256 must match the saved OpenMP validation report.
The loader reads the fixture and saved run artifacts, without inspecting the live
CUDA/OpenMP workspace or rerunning a simulation.

Both result vectors have **94 components**, in this order:

| Components (zero-based) | Feature names | `R0` | `Rf` |
| --- | --- | --- | --- |
| 0–45 | `cell.<ID>.energy` | Reference energy | Generated energy for that ID, or zero if absent from a complete map |
| 46–91 | `cell.<ID>.present` | One | One if the ID was generated, otherwise zero |
| 92 | `unexpected_cell_count` | Zero | Number of generated IDs outside the reference |
| 93 | `unexpected_absolute_energy_sum` | Zero | Sum of absolute energies for those unexpected IDs |

IDs are sorted numerically once to define the axes. Rows are joined by **cell ID**,
so output order does not matter. The integer ID values themselves are not
regression targets. Presence indicators are result features, distinct from the
availability masks: an absent cell in a **complete** output has a known zero
energy and known zero presence. The two unexpected-cell features summarize extra
IDs; the exact extra IDs remain in provenance. For example, a complete seven-cell
map containing seven reference IDs has seven presence ones, 39 presence zeros,
and zero unexpected cells. It remains a fully observed 94-component target even
though numerical validation fails. A complete empty map is also observed, with
all result components zero.

`Rf` comes specifically from the **first returned `CaloGpuGeneral::simulate_hits`
call** in the **OpenMP** backend, matching the independent validator's selection
scope. For each trajectory endpoint, preparation reads the saved
`validation.numerical_validation.backends.omp` report, or its explicit
`numerical_validation_file` pointer. That report identifies the capture, usually
`validation/fastcalo.<id>/omp-cells.jsonl`. Preparation checks:

* The report's reference ID, reference SHA256, backend and first-call selection.
* The capture's SHA256 against the report, and successful capture logging.
* A coherent start/cells/end lifecycle with matching invocation tokens, a returned
  first call, and normal process termination recorded by the observer.
* Unique nonnegative IDs, a matching declared count, finite representable energies
  and valid first-call context.

**A complete but numerically incorrect map is retained as `Rf`.** The validator's
pass/fail verdict does not filter targets. A complete map can also be retained
after a nonzero simulation exit when the observer recorded a normal return and
termination; this does not change the independent validation verdict. Missing,
truncated, ambiguous, duplicate-ID, nonfinite, hash-invalid or otherwise invalid
captures make **all 94 `Rf` components unknown and masked out**. Preparation
records the reason. A conflicting declared reference rejects that run and records
it under `skipped`, rather than assigning a different initial goal.

Only the endpoint attempt's explicit run-local capture is eligible. A resumed
session uses its last attempt; a fresh session creates a separate trajectory with
its own endpoint. Validation after provider retries belongs to the final retry,
using the enclosing attempt's validation directory. The loader never falls back
to a previous successful attempt. Recorded paths can be rebased when a saved run
is moved or renamed, while preserving the attempt layout; paths escaping that
attempt's validation directory and paths containing symlinks are rejected. Old
stdout text and success markers cannot supply a verified cell map. Consequently,
historical runs without the new captures have known reference `R0` and unknown
`Rf`, even if their saved status says passed.

For new runs with harness `state_capture`, preparation additionally verifies the
frozen result reference and `validation.boundary_link`. Its invocation ID, source
endpoint, post-validation source hash, numerical-report hash and OpenMP capture
hash must agree. An unverified association masks `Rf`, even when numerical output
is complete. If the selected reference has changed since collection, use
`--result-reference results/<run>/state_capture/references/result.json` to select
the preserved fixture. Finalized `validation_failed`, `marker_not_found`, and
`holdout_validation_failed` runs
are accepted as observations; the verdict does not filter supervised failures.

The optional [private single-event benchmark](../README.md#private-single-event-fastcalo-benchmark)
is a separate final check, recorded in root `holdout_validation` metadata and
`validation/holdout/`. Its per-call cell maps have variable sizes. The existing
94-component `fastcalo-cells` boundary continues to use the public 46-cell
reference and public OpenMP call 1. If that call is disabled, `Rf` is masked.
The second public map and both private maps stay outside this vector.

Select only runs for this FastCalo task when using the default result mode.
It assigns the selected reference as the initial goal even for historical
runs without a numerical report.

```bash
python3 -m agent_state_model prepare \
  --run '*fastcalo*' \
  --result-boundary-source fastcalo-cells \
  --result-reference configs/validation/fastcalo_reference_seed42.json \
  --output agent_state_model/artifacts/fastcalo-cells-dataset.pt

python3 -m agent_state_model train \
  --dataset agent_state_model/artifacts/fastcalo-cells-dataset.pt \
  --output agent_state_model/artifacts/fastcalo-cells-training \
  --init-mode boundary --w-code 0.1 --w-result 0.1

python3 -m agent_state_model export \
  --dataset agent_state_model/artifacts/fastcalo-cells-dataset.pt \
  --checkpoint agent_state_model/artifacts/fastcalo-cells-training/model.pt \
  --output agent_state_model/artifacts/fastcalo-cells-states.pt
```

Use sufficient independent runs for the default train/validation/test split. A
prefix selected with `--max-exchanges` retains `R0` but disables `Cf` and `Rf`
supervision, including when a complete terminal capture exists. Code and result
representations are selected independently: `--result-boundary-source` selects
`R0`/`Rf`, and `--code-boundary-source` selects `C0`/`Cf`. The example above uses
the default 16 source metrics. You can also select change statistics or source
embeddings. `--result-reference` is accepted only with `fastcalo-cells`.

The preparation summary records the mode, ordered IDs, reference hash, feature
schema and terminal availability counts/reasons. Each sample records its endpoint,
capture path/hash, validation status, call context, and missing/unexpected IDs.
The fresh fragment manifest also saves this provenance and the numerical boundary
values with their effective dataset masks. Checkpoints and exported states retain
the result configuration; export rejects a different mode, schema or reference
hash. Changing even the fixture's formatting changes its hash. **Prepare a new
dataset and retrain** after changing the result mode or reference; a checkpoint
trained on the six status features cannot consume the 94-component vectors.

Because every run for this fixture has the same goal, always predicting the
reference may already perform well. In this mode, `training/metrics.json` adds
`result_prediction` for train, validation and test, comparing `model` against
`reference_baseline` (copy `R0` as the predicted `Rf`). Both report masked, scaled
MSE across all 94 components, and energy MAE/RMSE across the 46 reference-ID axes
in the original energy units, with equal weight per observed run. An empty split
or no observed `Rf` gives `null` metrics. The baseline is evaluated independently
of initialization mode; it does not change model inputs or training losses.
All-good outputs make the reference baseline trivially accurate. Include failed
complete outputs and compare on held-out runs before attributing predictive
value to the learned state. Initial conditioning and terminal supervision remain
independent and work with both GRU and vanilla RNN.

### Custom boundary vectors

To use measured code features and numerical results instead, supply a JSON
file with a consistent feature schema and records keyed by run folder:

```json
{
  "code_features": ["source_lines", "functions", "openmp_directives"],
  "result_features": ["max_relative_error", "runtime_seconds"],
  "runs": {
    "20261211-example-run": {
      "c0": [2000, 40, 0],
      "r0": [0.0, 1.2],
      "cf": [2100, 42, 12],
      "rf": [0.000001, 0.8]
    }
  }
}
```

```bash
python3 -m agent_state_model prepare --boundaries measured-boundaries.json
```

The supplied schema replaces both defaults. Explicit `source-metrics`,
`source-embedding` or `fastcalo-cells` selections conflict with `--boundaries`.
Omitted run records, vectors, or `null` components remain unknown. No present-day workspace files
are substituted for historical code states.

## Training and ablations

The draft's causal model is retained: consume the prompt once, predict before
reading the next observation, update the state, then reconstruct that observation.
Shared recurrent weights are trained by `loss.backward()` and `AdamW.step()`.
Hidden states are computed tensors, not separately optimized parameters. Full
backpropagation through time is used, with padding masks and gradient clipping.
Very long trajectories may require smaller batches or an explicit prefix limit.

```bash
# Variant 1: predictive state learning only.
python3 -m agent_state_model train --w-rec 0 --w-code 0 --w-result 0

# Variant 2: observation reconstruction only.
python3 -m agent_state_model train --w-pred 0 --w-rec 1 --w-code 0 --w-result 0

# Vanilla RNN with residual feedback and a learned prior transition.
python3 -m agent_state_model train --cell-type rnn \
  --rnn-nonlinearity tanh --feedback-mode dual_residual \
  --explicit-prior --w-consistency 0.1
```

Feedback options: `none`, `prediction`, `innovation`, `reconstruction`,
`combined`, and `dual_residual`. `--detach-feedback` detaches decoded feedback,
preserving gradient flow through the recurrent hidden state. The prediction,
reconstruction, code, result and consistency loss weights are all configurable.
Message loss supports MSE and cosine distance. Sequence losses give each run
equal weight rather than rewarding long runs with proportionally more influence.

Default splits are 60/20/20 by experiment groups, including all continuations,
fresh retry segments, and runs sharing a saved session ID. Validation selects
the checkpoint; the test split is evaluated after selection. `--split-by task`
instead keeps identical prompt/initial-archive task keys together. A corpus
containing only one task cannot support a held-out-task split and will fail
with an explanation. For a deliberately single-run smoke check, explicitly set
both `--validation-fraction 0 --test-fraction 0`; that is training-only evaluation.

## State export and comparison

```bash
python3 -m agent_state_model export
python3 -m agent_state_model compare RUN_ID_A RUN_ID_B
```

`RUN_ID_A` and `RUN_ID_B` are placeholders for the exact `run_id` values of
the two exported trajectories you want to compare. They usually match experiment
folder names under `results/`, such as `20261130-091202-fastcalo-codex-2c560fe7`.
When a run is split into separate session trajectories, an ID may include a
`#segment-N` suffix. Both IDs must exist in the selected states file.

List the IDs available in the default export:

```bash
python3 - <<'PY'
import torch

data = torch.load(
    "agent_state_model/artifacts/states.pt",
    map_location="cpu",
    weights_only=True,
)
for trajectory in data["trajectories"]:
    print(trajectory["run_id"])
PY
```

For a states file containing these two runs, a concrete comparison is:

```bash
python3 -m agent_state_model compare \
  20261130-091202-fastcalo-codex-2c560fe7 \
  20261211-091304-fastcalo-claude-49b62774
```

If you used the VS Code export entry, list IDs from
`agent_state_model/artifacts/vscode-states.pt` instead and pass that same file
to comparison with `--states agent_state_model/artifacts/vscode-states.pt`.

The comparison reports initial/final Euclidean distances and the mean local
distance along a minimum-total-cost DTW path, all from **one frozen checkpoint**. DTW resamples paths
longer than `--max-points` (default 512), reports both lengths, and retains both
endpoints. The command prints JSON metrics. Use the separate `visualize` command
below to plot the exported states.

The inferred states are predictive abstractions of available logs. Neither
small distances, good next-message prediction, nor agreement of final validation
results proves equivalence of the agents' true internal states. Endpoint code,
functional and goal equivalence require separate measurements. Graph/tensor
state spaces, counterfactual interventions and actual code-snapshot encoders
remain future work; they are not implemented by this vector-state baseline.

## Trajectory visualization

Install the visualization extra in the Python environment used by the CLI or
VS Code. It includes PyTorch, NumPy, Plotly and Matplotlib:

```bash
python3 -m pip install -e '.[state-model-visualization]'

# Visualize all trajectories in the default states export.
python3 -m agent_state_model visualize
```

The default output is `agent_state_model/artifacts/trajectories.html`. Open it
in a browser to explore three base views and the distance views for your selection.

* **2D PCA paths**, with an open circle for the first exported state and a filled
  diamond for the last exported state.
* **3D PCA paths**, using the same first three principal components.
* **Prediction-error timelines**, showing next-observation MSE in the message
  embedding space. Observation `i` is paired with the error of predicting it
  before consuming it. The prompt `m0` has no prediction error.
* **Distance to final state**, automatically added for one selected trajectory.
  The curve measures how far each observation is from that trajectory's last
  exported hidden state.
* **Distance between trajectories**, automatically added when exactly two runs
  are selected. This uses Euclidean distance in the original hidden space, with
  relative-progress alignment by default.
* **DTW correspondence heatmap**, added when `--distance-alignment dtw` is chosen.
  It shows pairwise hidden-state distances and the selected alignment path.

Click a plotted observation to highlight it across the views and display its
run ID, original observation index, role, prediction MSE, source-log filename
and line reference. When the log exists under `--results-dir` (default
`results/`), a relative link opens the source file; the panel supplies the line
number. Legend clicks toggle a run across all views; double-click isolates it.
The HTML embeds its plotting runtime and sampled data and needs no network or
server. Source logs and downloadable sidecars remain separate local files.

### Distance to the final state of one run

Use an exact exported ID. This works directly with existing `states.pt` exports,
including those prepared with source embeddings and `--aggregation code-change`.

```bash
python3 -m agent_state_model visualize \
  --run 20261221-132103-fastcalo-claude-0fa284ce \
  --output agent_state_model/artifacts/single-run.html
```

The default for one trajectory is `--distance-alignment final`. For each
observation `i`, the curve shows `||h[i] - h[-1]||₂` across every hidden
dimension before PCA. Use `--time-axis progress` to scale the timelines
to 0–1. The final distance curve keeps every observation, including the
prompt, regardless of `--max-points`. An open circle marks the start, a
triangle the first maximum, and a diamond the endpoint. Click a point to
inspect its observation, source and code changes in the linked views.

The JSON report stores the full curve in `distance.records` and its metrics
in `distance.summary`. The `.distance.csv` contains one row per observation
with the same metrics, original index, progress and source reference.

### Visualization metrics and formulas

The six [dashboard](#trajectory-diagnostics-dashboard) cards summarize one
exported trajectory. **Distance to final state** measures separation from
that trajectory's own endpoint. Even a failed run ends at distance zero.
Use the validation results to judge correctness.

| Dashboard card | Question it answers | Summary field |
| --- | --- | --- |
| Path efficiency | How direct was the path between the endpoints? | `path_efficiency` |
| Mean state velocity | How much did the state move per timed second? | `mean_velocity_per_second` |
| Distance regression | How many steps moved farther from the endpoint? | `regression_steps` |
| Longest stagnation | How long did the run go without setting a new best distance? | `longest_stagnation_seconds` or `longest_stagnation_steps` |
| State recurrence | How often did the trajectory return near an earlier state? | `recurrence_count` |
| Time to first passing validation | When did public validation first pass? | `first_public_pass_seconds` or `first_public_pass_elapsed_seconds` |

See the [worked example](#worked-example) for all six measures. For two runs,
see [distance curves and DTW correspondence](#distance-curves-and-dtw-correspondence).

#### Observations, distance and progress

Let $h_0,\ldots,h_N$ be the exported hidden states and $t_i$ their timestamps
in seconds, when available. There are $N+1$ observations and $N$ steps.
$h_0$ is the state **after** the initial prompt. $h_N$ is the final exported
state, even for a truncated prefix. One step advances by one
[aggregated observation](#three-message-aggregation-modes). For example,
`--aggregation code-change` can group many tool calls into one step.

All distances use the Euclidean norm over **every hidden dimension before
PCA**. For vectors $a,b$ of dimension $H$, this is
$\lVert a-b\rVert_2=\sqrt{\sum_{k=1}^H(a_k-b_k)^2}$.
The distance to the endpoint $d_i$, step length $s_i$ and cumulative
path length $L_i$ are

$$
d_i = \lVert h_i-h_N\rVert_2,\qquad
s_i = \lVert h_i-h_{i-1}\rVert_2,\qquad
L_i = \sum_{k=1}^{i}s_k.
$$

* `distance` is $d_i$. `initial_distance` is $d_0$ and `final_distance` is
  $d_N=0$. `mean_distance` is $\sum_{i=0}^N d_i/(N+1)$, with equal weight
  per observation. `maximum_distance` is the largest $d_i$.
  `maximum_observation` and `maximum_position` locate its first occurrence.
* `best_distance` is the running minimum $b_i=\min_{0\le k\le i}d_k$.
  The blue dashed line shows the closest approach so far.
* `step_length` is $s_i$ for $i\ge1$. `total_path_length` is $L_N$.
  `mean_step_length` is $L_N/N$ and `maximum_step_length` is the largest
  $s_i$. With only the prompt, there are no steps to average or maximize.
* The horizontal position is $i$ for `observation`, $i/\max(1,N)$ for
  `progress`, or $t_i-t_0$ for `elapsed`. Halfway through the observations
  can fall well before or after half the elapsed time.

#### Path efficiency

$$
E = \frac{d_0}{L_N},\qquad
E_i = \frac{\lVert h_i-h_0\rVert_2}{L_i}.
$$

The card shows $E$ as a percentage. The `cumulative_efficiency` curve shows
$E_i$ from the start to the **current** observation. Both ratios range from
0 to 1. A straight path with no reversal scores 1. A path that moves and
returns to its start scores 0. A zero-length path or prefix has no defined
ratio (`null` in JSON, blank in CSV). Low efficiency can reflect useful
exploration. It does not quantify wasted time.

#### State velocity

The dashboard reports speed, the magnitude of state movement. **Distance
per observation** is $s_i$ in hidden-state units per step. **Raw speed**
(`velocity_per_second`) uses seconds. The prompt uses the invocation creation
time. A fragment uses its last event's timestamp. Let $I$ contain the steps
with two valid timestamps and a strictly positive time difference.

$$
\Delta t_i=t_i-t_{i-1},\qquad
v_i=\frac{s_i}{\Delta t_i}\quad(i\in I),\qquad
\bar v=\frac{\sum_{i\in I}s_i}{\sum_{i\in I}\Delta t_i}.
$$

* `timed_steps` is the size of $I$. The card reports $\bar v$, weighting
  each valid speed by its duration. Missing, equal or decreasing timestamps
  leave that step's speed blank. A stationary step with positive duration
  has speed zero. With no timed steps the chart shows step lengths.
* `median_velocity_per_second` takes the median of available speeds in
  observations $\max(0,i-W_v+1)$ through $i$. The default window is
  $W_v=10$ (`--velocity-window`). The median stays blank if the current
  speed is missing.
* `velocity_p95` is the 95th percentile of strictly positive raw speeds.
  Diamonds mark `high_velocity` steps at or above it. There are no diamonds
  if no speed is positive. A fast step can move toward or away from the endpoint.

#### Distance regression

$$
\Delta d_i=d_i-d_{i-1},\qquad r_i=\max(0,\Delta d_i).
$$

The signed bars show `distance_change` ($\Delta d_i$). Negative means closer,
positive means farther. `regression` is $r_i$. The card shows the **count**
(`regression_steps`), while `total_regression` measures the **amount**.

$$
\text{count}=\sum_{i=1}^{N}\mathbf{1}[\Delta d_i>0],\qquad
\text{amount}=\sum_{i=1}^{N}r_i.
$$

Each increase adds one to the count, regardless of size. A step can move
far in hidden space and still contribute zero regression if it ends just
as close to the endpoint as it started.

#### Stagnation duration

Let $j_i$ be the **first** observation that reached the current best distance.

$$
j_i=\min\{k \mid 0\le k\le i,\ d_k=b_i\},\qquad
S_i=i-j_i,\qquad A_i=t_i-t_{j_i}.
$$

`stagnation_steps` is $S_i$ and `stagnation_seconds` is $A_i$ when timing
is available. Only a **strictly smaller** distance resets the counters.
Tying the previous best or moving closer while still above it continues
the interval. The longest values are the maxima of these counters.
The interval ends at the last observation **before** the next improvement,
or at the end of the trajectory if no improvement follows.

With missing or out-of-order timestamps the dashboard uses steps for
intervals and leaves the longest duration in seconds unavailable.
[Shading thresholds](#trajectory-diagnostics-dashboard) filter the highlighted
intervals without changing the counters or the longest interval on the card.

#### State recurrence

The recurrence heatmap shows $D_{ij}=\lVert h_i-h_j\rVert_2$. To count a
return, the visualizer first computes a radius $R$ from the trajectory's
nonzero steps and a set of eligible earlier observations $J_i$.

$$
R=\alpha\,\operatorname{median}\{s_k \mid s_k>0\},\qquad
J_i=\{j \mid \max(0,i-W)\le j\le i-2\}.
$$

The defaults are $\alpha=0.1$ (`--recurrence-threshold`) and $W=256$
(`--recurrence-window`). If every step is zero, $R=0$.
For a nonempty $J_i$, a return requires **both** $s_i>R$ and
$\min_{j\in J_i}D_{ij}\le R$. `recurrence_observation` stores the nearest
eligible index, with the earliest winning a tie. `recurrence_count` counts
one return per qualifying observation. Consecutive stationary points add
no returns. Sampling the heatmap leaves the full-trajectory count unchanged.

#### Time to first passing validation

Let $T_p$ be the finish time of the first **public** validation that passed
across all attempts. The dashboard distinguishes two time origins.

| Display | Formula | Interpretation |
| --- | --- | --- |
| Clean run | $T_p-T_{\mathrm{start}}$ | Controller elapsed time, including setup, retries, continuations and validation. Preferred when recorded. |
| From prompt | $T_p-t_0$ | Elapsed time since the first exported observation. A leading ≈ marks an estimated finish time. |

The first public pass can occur after the last message. It does not imply a
private pass. Without a timed public pass the card shows **Unavailable**.
Only controller measurements contribute to clean-run pass-time statistics.

#### Worked example

Consider five one-dimensional states at irregular times. A dash means the
quantity is undefined at the first observation.

| Observation $i$ | Time (s) | State $h_i$ | Distance $d_i$ | Step $s_i$ | Speed $v_i$ | Change $\Delta d_i$ | Steps since best | Seconds since best |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 4 | — | — | — | 0 | — |
| 1 | 2 | 2 | 2 | 2 | 1 | −2 | 0 | 0 |
| 2 | 7 | 0 | 4 | 2 | 0.4 | +2 | 1 | 5 |
| 3 | 11 | 0 | 4 | 0 | 0 | 0 | 2 | 9 |
| 4 | 12 | 4 | 0 | 4 | 4 | −4 | 0 | 0 |

The path travels 8 units for a displacement of 4, giving **50% efficiency**
and a mean speed of $8/12\approx0.67$ units/s. Observation 2 contributes
**one regression** of 2 units and **one return** to observation 0
($R=0.1\times2=0.2$). Observation 3 stays there. The longest stagnation
lasts **2 steps or 9 seconds**, from observation 1 through 3. If setup took
16 seconds and public validation first passed 15 seconds after the prompt,
the two clocks would show **31 seconds** and **15 seconds**, respectively.

#### PCA coordinates and prediction error

**PCA** projects each state onto a shared set of axes. Let $\mu$ be the
mean of all selected states and let $u_k$ and $\lambda_k$ be the eigenvector
and eigenvalue of their covariance matrix for principal component $k$, in
descending order of variance. The coordinate and the fraction of variance
explained by that axis are

$$
z_{ik}=u_k^\top(h_i-\mu),\qquad
q_k=\frac{\lambda_k}{\sum_j\lambda_j}.
$$

The 2D view retains $q_1+q_2$ of the variance. The 3D view adds $q_3$.
Constant input gives zero for every displayed fraction. Two states close
together in the projection can still be far apart in the remaining dimensions.

**Prediction error** compares the observed message embedding $x_i$ of
dimension $D$ with its prediction $\hat{x}_i$ made before consuming it.
The timeline and `prediction_mse` column use

$$
\operatorname{MSE}_i=\frac{1}{D}\sum_{k=1}^D(x_{ik}-\hat{x}_{ik})^2,\qquad i\ge1.
$$

The initial prompt has no prediction. A peak means the estimator predicted
that observation poorly. It can occur on a successful test, a compiler
error or any other unexpected message.

### Trajectory diagnostics dashboard

Selecting one trajectory enables the dashboard automatically. To view a
specific run with elapsed seconds on all timelines, use

```bash
python -m agent_state_model visualize \
  --states agent_state_model/artifacts/states.pt \
  --run 20261222-142605-fastcalo-claude-7353ce4a \
  --time-axis elapsed --diagnostics all \
  --output agent_state_model/artifacts/diagnostics.html
```

Use an ID present in your states file. The dashboard works with code-change
aggregation and source embeddings. It requires no training changes. Use
`--diagnostics none` for the compact distance view or
`--distance-alignment none` for PCA and prediction errors alone.
PNG, SVG and PDF show the same diagnostic plots as static figures.

Zoom any timeline to inspect that range across the charts. Select a point or
bar to inspect its source records, tool names and changed files. Links open
local log files. The inspector gives line numbers even if the browser cannot
jump to a particular line. The standalone HTML omits tool arguments and raw
message bodies. The JSON includes the curve, event timing, intervals,
settings and displayed recurrence indices under `distance`.

| View | Interpretation and controls |
| --- | --- |
| PCA and efficiency | The dashed line connects the endpoints. At each observation, `cumulative_efficiency` divides displacement from the start by distance traveled up to that point. Zero-length prefixes have no ratio. |
| Distance and signed change | Green means closer to the final state, red means farther and gray means effectively unchanged. The blue dashed line tracks `best_distance`. Bars show signed changes. |
| Velocity | Switch between raw speed, trailing median and displacement per observation. `--velocity-window 10` uses up to ten observations ending at the selected point. Missing speeds stay blank. Diamonds mark raw speeds at or above the 95th percentile of positive speeds. |
| Stagnation | The table ranks intervals from the best observation through the last step before improvement, with links to both endpoints. `--stagnation-min-seconds 300` shades intervals from 5 minutes in yellow, 15 in orange and 30 in red. Incomplete timing uses `--stagnation-min-steps 10` and the same 1×, 3× and 6× thresholds. |
| Recurrence | Dark cells indicate small full-dimensional distances. Click a cell to highlight both states. `--recurrence-threshold 0.1` sets the radius as a fraction of the median nonzero step. `--recurrence-window 256` sets the maximum lookback in original observation indices. |
| Validation | Green indicates a public pass, blue a private pass, red a failure, orange a timeout, purple a continuation and black the finish. When events coincide, the dashed line splits into colored sections. Attempt 0 is the initial invocation. Use `--no-validation-markers` to hide markers while retaining the timing metrics. |

The recurrence display samples at most `--recurrence-max-points 1000`
observations uniformly, retaining both endpoints. Its memory use grows
quadratically with that limit. The interactive radius and lookback controls
explore displayed pairs. The return count on the card and in CSV and JSON
uses all observations at the command-line settings.

The default horizontal axis is `observation`. The `elapsed` axis measures
seconds since the first exported observation and falls back to observation
indices if timestamps are missing or out of order. Validation can occur
after the last message. Observation and progress axes place each event on
the most recent preceding state. Elapsed time preserves the gap. When the
harness recorded only validation durations, the dashboard uses the agent
finish time plus those durations and marks estimates with ≈. A pass measured
from the prompt is labeled separately from the controller's clean-run
`first_public_pass_seconds`. Truncated prefixes omit later events.

Single-run dashboard headers in HTML, PNG, SVG and PDF show all
[six metrics](#visualization-metrics-and-formulas). CSV and JSON retain
the prompt-relative time in `first_public_pass_elapsed_seconds` and label
estimates with `first_public_pass_elapsed_estimated`.

New preparations save event timing in trajectory metadata. For older
exports, `visualize` and `report --states` automatically look for saved
metadata and transcripts under `--results-dir` (default `results/`). An
export with timestamps can use events from a matching invocation. When
timestamps are missing, the visualizer replays the original aggregation in
memory and verifies the observation references, including the member
records of each fragment, before borrowing any timestamps. The JSON field
`distance.timing_source` records `matched_transcript` after recovery.
No retraining or re-export is needed. Missing or mismatched logs leave
the original timing coverage unchanged. Neither command edits the source
logs, message fragments or state export.

### Experiment comparison report

Use the final run's cumulative `prompt-comparison.json` to summarize all
completed pairs. For example, set `COMPARISON` to that file and run

```bash
python -m agent_state_model report --comparison "$COMPARISON" \
  --checkpoint agent_state_model/artifacts/semantic-training/model.pt \
  --output agent_state_model/artifacts/experiment-report.html
```

Alternatively, select a prompt comparison with `--group GROUP_ID` or use
repeatable run-folder globs such as `--run '*fastcalo*'`. Use
`--results-dir` for a moved results tree. For a live schedule, combine
`--group` with `--watch-until PATH` where the launching shell writes
the exit status to that file after the harness finishes. The updater
checks once per minute for newly completed runs and makes a final update
when the file appears. The group ID is in `metadata.json` under
`prompt_comparison.group`.

Live reporting is optional and runs separately from the experiment. Each
refresh that needs trajectory analysis starts a fresh Python process so
edits during a long experiment cannot mix old and new imports across
updates. If analysis fails, the watcher still publishes the validation
results and retries at the next completed run and on finalization. A final
analysis failure sets `state_error` and returns exit code 1 for the report.
Regenerate it from the same group and checkpoint without `--watch-until`
to retry offline. This does not rerun agents or validators.

Use an existing `--states FILE` instead of `--checkpoint` to reuse exported
trajectories. A checkpoint infers its preparation options, uses local model
files on CPU, and checks compatibility before exporting states in temporary
storage. This leaves previous message fragments and run metadata unchanged.
Use `--states` for custom boundaries. Omit both for a statistics-only report.

The standalone HTML includes original public and private pass rates, timing
coverage, failures, tool usage and per-attempt diagnostics. For each prompt
variant and check, `pass_rate` is the number of passing runs divided by
the number of runs with that check enabled. Timeouts and missing results
remain in the denominator. Toggle runs to inspect their PCA paths and
full-dimensional distance curves. Session segments remain separate.
Groups show medians and inclusive quartiles of available measurements.
Partial inference times are visible with coverage counts and excluded from
inference medians. Trajectory statistics require one untruncated segment
per run. A sibling JSON file contains the records and statistics. When
using a replay summary with a matching original metadata hash, the replay
outcome appears separately and preserves the original pass rates.

With state data, the comparison also overlays cumulative efficiency, median
speed, signed distance changes and steps since the last improvement against
relative progress. When Plotly is installed, **Open diagnostics** links to a
dashboard per trajectory using the same joint PCA as the comparison. Keep the
sibling `<basename>.diagnostics/` folder with the report. The report accepts
the same diagnostic thresholds and marker flags as `visualize`. Use
`--diagnostics none` to skip these extra charts and pages, or
`--diagnostics all` to require Plotly and produce them explicitly.

### Distance curves and DTW correspondence

Use two exact exported IDs to compare trajectories.

```bash
python3 -m agent_state_model visualize \
  --run 20261130-091202-fastcalo-codex-2c560fe7 \
  --run 20261211-091304-fastcalo-claude-49b62774 \
  --time-axis progress \
  --output agent_state_model/artifacts/trajectory-comparison.html
```

Distance calculations use all hidden dimensions **before PCA**, from the same
frozen checkpoint and matching aggregation configurations. The two selected runs
are called A and B in selection order; the HTML identifies their full IDs.
Pair alignment is independent of the prediction-error timeline's `--time-axis`.

| `--distance-alignment` | Pairing and horizontal axis |
| --- | --- |
| `final` | Distance to the last exported state, using `--time-axis`. Default for one trajectory. |
| `progress` | Linearly interpolate both hidden-state paths on a common 0–1 relative-progress grid. This is the default for exactly two runs. |
| `dtw` | Global dynamic time warping; one curve point per matched pair, with alignment position on the horizontal axis. Also adds a correspondence heatmap. |
| `index` | Pair observation `i` with observation `i`, stopping at the shorter run's final observation. |
| `none` | Disable distance views for any selection. Default for more than two trajectories. |

The `progress`, `dtw` and `index` modes require exactly two selected trajectories.
The following example adds DTW views to the two-run report.

```bash
python3 -m agent_state_model visualize \
  --run 20261130-091202-fastcalo-codex-2c560fe7 \
  --run 20261211-091304-fastcalo-claude-49b62774 \
  --distance-alignment dtw --dtw-max-points 512 \
  --output agent_state_model/artifacts/trajectory-comparison.html
```

For runs A and B, define the pairwise distance
$C_{ij}=\lVert h^A_i-h^B_j\rVert_2$. The `index` curve uses $C_{ii}$ over
the common range. `initial_state_euclidean` is $C_{00}$ and
`final_state_euclidean` is $C_{N_A,N_B}$, where $N_A$ and $N_B$ are the
respective last indices.

**Progress alignment** uses `--distance-points` equally spaced values of
$p$ from 0 to 1 (default 201, minimum 2). For each trajectory with last
index $N$, set $u=pN$, $j=\lfloor u\rfloor$ and $w=u-j$. Interpolate the
hidden states first, then measure their distance.

$$
h(p)=(1-w)h_j+w h_{\lceil u\rceil},\qquad
d(p)=\lVert h^A(p)-h^B(p)\rVert_2.
$$

The PCA marker uses the report's shared basis. Clicking an interpolated
point shows both neighboring observation indices, their source references
and the interpolation weight $w$. Equal relative progress
does not establish that the two runs reached the same task milestone. Progress
refers to the exported path, including only the prefix if it was truncated.

**Dynamic time warping (DTW)** chooses a path $P^*$ through the heatmap
of $C_{ij}$. It minimizes total distance and reports the mean distance
along that path.

$$
P^*=\arg\min_P\sum_{(i,j)\in P} C_{ij},\qquad
\bar d_{\mathrm{DTW}}=\frac{1}{\lvert P^*\rvert}\sum_{(i,j)\in P^*} C_{ij}.
$$

The path includes both endpoints and every sampled state at least once.
Each step advances A, B or both by one sampled index. Equal-cost ties
prefer fewer pairs, then diagonal, advance A, advance B. For example,
`(A1, B1), (A1, B2), (A1, B3), (A2, B4), (A3, B4)` contributes five
curve values to the mean, including three for `A1`. The same mean appears
as `dtw_mean_euclidean` in `compare` and `mean_distance` in `visualize`
with matching DTW settings.

`--dtw-max-points N` (default 512, minimum 2) independently limits the number of
DTW input states per run. Longer paths are uniformly sampled with endpoints
retained; the graph and exports retain the **original observation indices**.
Omitted observations have no inferred DTW correspondence and are shown as
"not sampled" when selected. The metadata records sampled indices, original and
aligned lengths, and unsampled counts. This setting matches `compare --max-points`
when both use the same limit. Changing the PCA display limit `--max-points` does
not change DTW calculations or the distance CSV.

In the HTML report:

* Click a distance point to highlight its two locations in the PCA views and
  inspect both sources. DTW and index positions identify actual observations.
* In DTW mode, click an observation on either trajectory to highlight **all** of
  its matches, their distance-curve positions, and corresponding heatmap cells.
  Aligned states remain inspectable even when PCA display sampling omitted them.
* The DTW heatmap has B's original indices horizontally, A's vertically, and
  pairwise Euclidean distance as color. The white overlaid path shows the chosen
  alignment; horizontal/vertical stretches expose multiple correspondences.
* Click the white path to inspect a matched pair. Clicking another heatmap cell
  inspects that candidate pair and explicitly labels it outside the chosen path;
  it does not create a DTW match.

The report summarizes actual initial/final state distances and the curve mean,
maximum and maximum position. For index alignment, the curve's final pair can
precede one run's actual endpoint; JSON records `curve_end_distance` separately
from `final_state_euclidean`. Means from different alignment methods use different
pairings and weightings. These are descriptive distances in a learned state space.

Each pair distance report writes `<basename>.distance.csv`, one row per grid position
or matched pair, with both run IDs, distance, original lower/upper observation
indices, upper interpolation weights, and source filenames/line numbers for
both brackets. Exact pairs use identical lower/upper indices and weight zero.
DTW therefore exports one-to-many and many-to-one matches without collapsing them.
The existing JSON sidecar records the method, metric, hidden dimension, settings,
summary, and DTW matched pairs. The interactive HTML also embeds the pairwise
distance matrix. If distance views are disabled for an existing output basename,
its previous `.distance.csv` is removed to avoid leaving a stale distance export.

PNG/SVG/PDF reports contain the same distance curve and DTW heatmap when enabled,
with source details available in the CSV sidecars.

### VS Code and static output

For the VS Code export, pass
`--states agent_state_model/artifacts/vscode-states.pt`, or use the new
**Agent state model: visualize trajectories** launch entry.

For figures viewable directly in VS Code or suitable for export, select a static
output extension. PNG, SVG and PDF use Matplotlib's headless renderer.
Both PCA plots draw the start circles and end diamonds above the paths with
a thin black outline and a white outer edge. A colored ring identifies a
single run's start. Runs starting at the same projected point share one white
circle. Each end diamond uses the run color. When two runs end at the same
point, the diamond shows both colors.

```bash
python3 -m agent_state_model visualize \
  --run 20261130-091202-fastcalo-codex-2c560fe7 \
  --run 20261211-091304-fastcalo-claude-49b62774 \
  --output agent_state_model/artifacts/trajectory-comparison.png \
  --dpi 180
```

Every invocation also writes sidecars using the output basename:

| File | Contents |
| --- | --- |
| `<basename>.csv` | Coordinates of **every** selected observation, prediction MSE, original indices and source references |
| `<basename>.json` | PCA mean and component vectors, explained variance, fit/display counts, run IDs, checkpoint and input-file hashes |
| `<basename>.distance.csv` | Every distance to the final state or aligned pair distance, with source references, when enabled |

PCA is fitted **jointly to every state of every selected trajectory**, using one
shared, centered, unwhitened coordinate system. Each state has equal weight, so
longer trajectories have more influence on the projection. The JSON component
matrix has three rows, each containing one principal direction in the original
hidden space. Low-dimensional or constant inputs have zero-variance axes.
Selecting a different collection of runs fits a new shared basis for that report.

`--max-points` (default 512 per run) limits the PCA and prediction-error views. Sampling retains
both endpoints, uniform anchors and prediction-error bucket maxima. Lines may
skip intermediate observations, and fewer than the limit may be displayed when
anchors overlap error peaks. **PCA fitting and the CSV retain all observations.**
The comparison command's DTW sampling remains independent of this display choice.
`--time-axis progress` normalizes timeline positions to 0–1; original observation
indices remain in the hover/source data and CSV.

The last marker is the end of the **exported trajectory**. For a truncated
training prefix it is not the full experiment's final state. Axis labels report
explained variance; projected separations can hide differences in discarded
dimensions. Use the distance panels or `compare` for measurements in the original hidden space. These
views do not establish semantic equivalence or recovery of true LLM activations.

## Troubleshooting

| Symptom | Explanation and next step |
| --- | --- |
| No code statistics in run `metadata.json` | The harness saves source files/hashes. Run `prepare --code-boundary-source source-metrics`, then read its manifest measurements. `metrics.subdirectories` contains change statistics. |
| Source code embedding is lexical | Hashing is the default source encoder. Install `state-model-semantic` and specify `--code-embedding-model` for a frozen semantic encoder. Message `--embedding-model` is separate. |
| Transformers disables PyTorch 2.4.1, or importing Sentence Transformers fails with `name 'nn' is not defined` | Reinstall the [constrained semantic extra](#pytorch-241-with-cuda-121). Both semantic encoders check for `sentence-transformers>=3,<6` and `transformers>=4.41,<5` before importing the libraries. |
| `C0` describes original code instead of the current session start | Source modes default to `--code-initial-source reference`. Select `segment-start` for the actual start of each segment. |
| All source boundary components are masked | Inspect sample `metadata.code_boundary.c0_unavailable_reason` / `cf_unavailable_reason` and saved capture status. Missing, incomplete, hash-invalid or failed encodings remain unknown. Today's workspace cannot fill historical gaps. |
| Some source-metric components are masked | Inspect per-file parser diagnostics in `code_boundary.measurements`. Syntax failures retain independent line measurements but mask incomplete structural totals. |
| `Cf` and `Rf` are masked despite complete saved output | An explicit `--max-exchanges` prefix disables both terminal targets. Prepare the full trajectory to supervise its endpoint. |
| `Rf` is masked even though validation passed | Inspect `metadata.result_boundary.rf_unavailable_reason`, the OpenMP capture and `validation.boundary_link`. New captured runs require a coherent source/result association and matching reference/capture hashes. |
| OpenMP maximum error is partial/unavailable | See the [harness summary rules](../README.md#openmp-numerical-summary). A maximum over matched IDs does not cover missing reference cells; no matched cells gives an undefined error. |
| Preparation skips a run for a reference mismatch | Select matching code/result references and prepare compatible runs together. For a preserved historical result reference, pass its saved `state_capture/references/result.json` to `--result-reference`. |
| Export reports incompatible boundaries, embeddings or aggregation | Use a dataset and checkpoint with the same modes, encoder fingerprints, scope, references and aggregation rules. Prepare and retrain after changing them. |
| Previous fragment/vector export folders disappeared | Successful `prepare` keeps only its newest generation per selected run, including code-vector exports. Raw captured sources remain available; old datasets can contain links to deleted fragment generations. |
| A semantic model cannot be loaded offline | Supply its local directory/cache and required extra, or explicitly allow retrieval with `--allow-download`. Model/remote-code compatibility requirements still apply. |
| Too few independent groups for training | Collect more independent runs. For a pipeline smoke test only, set `--validation-fraction 0 --test-fraction 0`; this provides no held-out performance estimate. |

## Verification

```bash
python3 -m unittest discover -s tests -p 'test_agent_state*.py' -v
python3 -m unittest tests.test_source_capture tests.test_openmp_summary -v
python3 -m agent_state_model smoke-test
```

The smoke command covers initialization, recurrent-cell, prior and feedback
variants. The test suites additionally cover:

* Saved log schemas, all aggregation modes, continuation replay, fresh sessions,
  captured prompts, and stable experiment/session train/test separation.
* Source capture timing, retries, failures, atomic publication, hash verification,
  moved runs, and fresh fragment generations with removal of previous exports.
* Static source metrics, syntax/encoding failures, empty scopes, numerical masks,
  and per-file/function measurements.
* Source embeddings: case/punctuation, complete token chunking, weighted pooling,
  cache invalidation, per-file artifacts, identity transforms, squared L2 loss,
  zero-vector cosine handling and encoder compatibility. The semantic test builds
  a tiny local Transformer and verifies frozen inference without downloading a
  pretrained model.
* FastCalo cell-ID alignment, sparse failed outputs, invalid-capture masks,
  reference/source/result associations, and complete/partial/unavailable OpenMP
  error summaries in metadata and identical terminal/file output.
* GRU/RNN training and export, causal padding, prefix target masks, training-only
  statistical scaling, and preservation of embedding geometry.
* Joint PCA, progress interpolation, repeated DTW correspondences, source
  references, CSV/JSON provenance, offline HTML and static rendering.

Optional parser, semantic and rendering tests run when their dependencies are
installed. JavaScript selection checks require Node.js and use a DOM/Plotly stub.
This package adapts the original `agent_state_model_v2.py` draft and the
architecture discussed in `Let me say we have the following state.docx`.

Implementation references:
[PyTorch model checkpointing](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html),
[SentenceTransformer encoding and local model options](https://sbert.net/docs/package_reference/sentence_transformer/model.html),
[Plotly standalone HTML](https://plotly.com/python/interactive-html-export/).
