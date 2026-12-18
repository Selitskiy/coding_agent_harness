# Agent state model

Train one shared GRU/RNN estimator on saved coding-agent trajectories, then
export its hidden states for comparison and visualization. The workflow is
**capture → prepare → train → export → visualize**: the harness records evidence,
and this package computes representations and trains the estimator.

The default input is **`coding_agent_harness/results/`**, written by the harness.
Preparation reads saved messages, prompts, source snapshots and validation
captures. It does not launch agents, execute logged commands, rerun validation,
or substitute the current experimental workspace for historical source.

Start with [representation choices](#choose-representations-and-dependencies),
[artifact locations](#prepared-data-and-artifacts),
[reading code boundaries](#read-code-boundary-data), or
[troubleshooting](#troubleshooting). Configure source/result collection in the
[harness capture guide](../README.md#durable-source-and-prompt-captures-for-the-state-model).

## Quick start

Run these commands from `coding_agent_harness`:

```bash
# Install the state-model extra in your selected Python environment.
python3 -m pip install -e '.[state-model]'

# Defaults: identity aggregation, 128-D message hashing, code-change statistics,
# and validation-status result features. Source metrics/embeddings are opt-in.
python3 -m agent_state_model prepare

# Train with full backpropagation through each trajectory.
python3 -m agent_state_model train --epochs 20

# Use the selected frozen checkpoint to infer all trajectories.
python3 -m agent_state_model export
```

The extra installs PyTorch and NumPy and adds an equivalent `agent-state-model`
command. Run the installation command again after dependency declarations change
to update an existing environment. Omit it only when the project and both
dependencies are already available in that environment. These dependencies are
optional for the existing harness; the state-model module's `--help` also works
without them.

## Choose representations and dependencies

Code and result representations are selected independently during **prepare**:

| Boundary | Selection | Dimensions | Preprocessing | Terminal loss |
| --- | --- | --- | --- | --- |
| `C0`/`Cf` | `--code-boundary-source changes` (default) | 5 | Signed log + training-split scaling | Masked MSE |
| `C0`/`Cf` | [`source-metrics`](#code-metrics-from-preserved-source) | 16 | Signed log + training-split scaling | Masked MSE |
| `C0`/`Cf` | [`source-embedding`](#code-boundaries-from-source-text-embeddings) | Encoder dimension; hash default 256 | Identity | Squared L2 per observed run |
| `R0`/`Rf` | `--result-boundary-source status` (default) | 6 | Signed log + training-split scaling | Masked MSE |
| `R0`/`Rf` | [`fastcalo-cells`](#fastcalo-reference-and-generated-output-result-boundaries) | 94 | Signed log + training-split scaling | Masked MSE |

The two source modes use hash-verified harness captures. Their default
`--code-initial-source reference` uses the frozen original code as `C0`;
`segment-start` uses the actual code at the segment's first invocation.
`state_capture` is disabled when omitted from harness configuration and enabled
in the supplied FastCalo experiment. Enabling capture does not change the
preparation defaults shown above. Missing targets remain masked.
The default `changes`/`status` schemas leave `C0`/`R0` unknown; select source/cell
modes to populate initial references from the available captured evidence.

**Message and code encoders are independent:**

| Input | Encoder flags | Offline default |
| --- | --- | --- |
| Prompt/message observations `m_i` | `--embedding-model`, `--embedding-revision`, `--embedding-dim` | Lowercased token hashing, 128 dimensions |
| Source text for `C0`/`Cf` | `--code-embedding-model`, `--code-embedding-revision`, `--code-embedding-dim` | Case-sensitive code hashing, 256 dimensions |

Code encoder flags apply to `source-embedding`. Semantic encoders use their native
dimension; the `*-dim` flags select hash dimensions. Frozen model files are local
by default; `--allow-download` explicitly permits retrieval.

Install extras in the interpreter used to run the corresponding command:

| Work | Installation |
| --- | --- |
| Harness execution and raw capture | `python3 -m pip install -e .` — standard library only |
| State training, message hashing, offline code embeddings | `python3 -m pip install -e '.[state-model]'` |
| Static source metrics with the pinned C++/CUDA parser | `python3 -m pip install -e '.[state-model-code]'` |
| Semantic message or code embeddings | `python3 -m pip install -e '.[state-model-semantic]'` |
| Interactive/static trajectory visualization | `python3 -m pip install -e '.[state-model-visualization]'` |

Extras can be combined, for example
`python3 -m pip install -e '.[state-model-code,state-model-semantic,state-model-visualization]'`.
The parser extra is needed for static metrics; offline code embeddings work with
the base state-model extra.

Initialization and supervision are chosen later during **train**. Defaults are
`--cell-type gru --init-mode boundary --w-code 0.1 --w-result 0.1`; positive
weights contribute only when targets are available. See the
[12 initialization/supervision configurations](#independent-initial-conditioning-and-terminal-supervision).
Keep each chosen dataset paired with the checkpoint trained from its schema,
encoder configuration, scope and reference.

## Run and debug in VS Code

Open **Run and Debug** and choose an `Agent state model:` configuration from
the launch selector. Press **F5** to debug or **Ctrl+F5** to run without debugging.
The workspace's `.vscode/launch.json` provides these independent entries:

* **train**: use the prepared dataset to train a GRU with 32 hidden features,
  20 epochs, and batch size 2. Initial-boundary mode and terminal code/result
  losses are enabled; their effect depends on available measurements.
* **prepare dataset**: read saved `results/` and generate the 128-dimensional
  offline hash-embedding dataset. Its explicit `--aggregation identity` argument
  can be changed to `none` or `code-change`.
* **export states**: infer trajectories using the checkpoint from the VS Code
  training entry.
* **visualize trajectories**: create an interactive PCA/error report from the
  VS Code states export. Install the `state-model-visualization` extra first.
* **smoke test**: run the supplied draft's synthetic architecture checks.

The training entry writes to `agent_state_model/artifacts/vscode-training/`, and
export writes `agent_state_model/artifacts/vscode-states.pt`. Preparation writes
the shared `agent_state_model/artifacts/dataset.pt`.
Use preparation before training when the dataset needs to be created or refreshed;
use export after a VS Code training run has produced its checkpoint. Visualization
then writes `agent_state_model/artifacts/vscode-trajectories.html` with adjacent CSV/JSON files.
Change its output extension to `.png`, `.svg`, or `.pdf` for a static figure.

Edit the training entry's `args` to select `rnn`, initialization, loss weights,
epochs, or other CLI options. All entries use the selected VS Code Python
interpreter. Use **Python: Select Interpreter** to choose an environment where
the `state-model` extra is installed. Useful breakpoint locations are `train()`
in `training.py` and `AgentStateModel.forward()` in `model.py`.

To use captured source and cell boundaries, add these arguments to the existing
**prepare dataset** entry:

```json
["--code-boundary-source", "source-embedding",
 "--result-boundary-source", "fastcalo-cells"]
```

Use `source-metrics` instead for the static features and install its parser extra.
The shipped launch configuration keeps the default representations until its
arguments are changed. If preparation writes a different `--output`, update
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
  --results-dir results --run '202612*' --limit-runs 12 \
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

These flags belong to `python3 -m agent_state_model train`. The default is
**both boundaries**: `--init-mode boundary --w-code 0.1 --w-result 0.1`.
Here, "enabled" means a positive loss weight; a target must also be available
for it to contribute to training.

You can replace `--init-mode zero` with **`--init-mode learned`** to use a
trainable seed shared across experiments. The three initialization modes are:

* **`zero`:** a fixed all-zero seed, independent of `C0` and `R0`.
* **`learned`:** one trainable hidden-state vector, expanded across the batch.
  It starts at zero but is optimized with the model; it does not use an
  experiment's `C0` or `R0`.
* **`boundary`:** a trainable encoder maps the preprocessed, masked `C0` and `R0`
  values and their availability masks to an experiment-specific seed. Missing
  values are replaced by zero after masking, while the masks distinguish an
  unknown feature from an observed zero.

This initial boundary encoder conditions the recurrent model; it is not a
separate loss that reconstructs `C0` or `R0`.

Terminal supervision also supports these independent choices:

* **Code only:** `--w-code 0.1 --w-result 0`
* **Results only:** `--w-code 0 --w-result 0.1`
* **Both:** positive weights for both, for example `--w-code 0.1 --w-result 0.1`.
* **Neither:** `--w-code 0 --w-result 0`.

This gives **3 initialization modes × 4 terminal-supervision options = 12
configurations**, subject to target availability. All work with GRU
(`--cell-type gru`) and vanilla RNN (`--cell-type rnn`); the latter also supports
`--rnn-nonlinearity tanh` or `relu`. The value `0.1` is the default terminal-loss
weight, not a required value: changing it changes the strength of that objective.
Setting a terminal weight to zero removes its contribution to optimization;
unweighted decoder errors may still be reported as metrics.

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

Most historical runs do not preserve actual initial/final source snapshots or
initial numerical outputs. The default boundary schema therefore exposes only
what can be supported by existing saved metadata:

* Initial `C0` and `R0`: unknown, masked out.
* Terminal code proxy: logged lines added/removed and files
  created/modified/deleted, only with complete coverage. These are **change
  statistics**, not an encoding of the final source code or its semantics.
* Terminal result proxy: validator pass indicator, exit code and duration,
  plus recorded task-status indicators. These are validation outcomes, not
  the simulation's scientific numerical output. A successful agent process
  alone does not imply a passing task.

FastCalo validation records the selected public comparisons under
`validation.numerical_validation`. The four per-call verdicts are in root
`fidelity_tests`. Only public call 1 supplies the 46-cell result boundary. Historical marker-based
passes retain their original meaning. The default `Rf` vector still uses the six
status/duration features listed above. Select `--result-boundary-source fastcalo-cells`
to use the reference cell energies and captured OpenMP output instead, as described
below. `--result-boundary-source status` explicitly selects the existing default.

With missing initial boundaries, `--init-mode boundary` produces a shared seed
from missingness indicators; it cannot recover an unrecorded code state.
`--init-mode zero` and `--init-mode learned` provide explicit alternatives.

### Code metrics from preserved source

`--code-boundary-source source-metrics` replaces the five change statistics with
**16 code-size and structure features**, calculated identically for `C0` and `Cf`.
The default remains `--code-boundary-source changes`. Result vectors are selected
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
python3 -m pip install -e '.[state-model-code]'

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

Use enough independent runs for the default train/validation/test split. Existing
VS Code preparation can use these same two boundary-source arguments after the
extra is installed in the selected interpreter. `--boundaries` cannot be combined
with source-metrics mode. A prefix selected with `--max-exchanges` keeps `C0` but
disables both terminal targets.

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
The existing `changes` mode remains the default, and `source-metrics` remains
available as the 16-feature alternative.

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

For a frozen semantic code encoder, install `.[state-model-semantic]` and add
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
when embedding dimension increases. `C0` conditions the initial state only with
`--init-mode boundary`; `Cf` enters only terminal supervision controlled by
`--w-code`. All initialization choices and GRU/RNN cells remain available.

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

Select only runs for this FastCalo task when enabling this mode. The explicit mode
asserts that the selected reference is the desired initial goal, including for
historical runs without a numerical report. For example:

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
the default five code-change statistics; it can also be prepared with source
metrics or source embeddings.
`fastcalo-cells` cannot be combined with `--boundaries`, which replaces the entire boundary
schema. `--result-reference` is accepted only with `fastcalo-cells`.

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

The supplied schema replaces the default proxies. Omitted run records,
vectors, or `null` components remain unknown. No present-day workspace files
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
in a browser for three base views, with additional distance views for a pair:

* **2D PCA paths**, with an open circle for the first exported state and a filled
  diamond for the last exported state.
* **3D PCA paths**, using the same first three principal components.
* **Prediction-error timelines**, showing next-observation MSE in the message
  embedding space. Observation `i` is paired with the error of predicting it
  before consuming it. The prompt `m0` has no prediction error.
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

Use exact exported IDs, as described in the comparison section, to focus on
selected runs:

```bash
python3 -m agent_state_model visualize \
  --run 20261130-091202-fastcalo-codex-2c560fe7 \
  --run 20261211-091304-fastcalo-claude-49b62774 \
  --time-axis progress \
  --output agent_state_model/artifacts/trajectory-comparison.html
```

### Distance curves and DTW correspondence

Distance calculations use all hidden dimensions **before PCA**, from the same
frozen checkpoint and matching aggregation configurations. The two selected runs
are called A and B in selection order; the HTML identifies their full IDs.
Distance options apply independently of `--time-axis`, which controls the
prediction-error timeline.

| `--distance-alignment` | Pairing and horizontal axis |
| --- | --- |
| `progress` | Linearly interpolate both hidden-state paths on a common 0–1 relative-progress grid. This is the default for exactly two runs. |
| `dtw` | Global dynamic time warping; one curve point per matched pair, with alignment position on the horizontal axis. Also adds a correspondence heatmap. |
| `index` | Pair observation `i` with observation `i`, stopping at the shorter run's final observation. |
| `none` | Disable distance views. This is the default when the report contains one or more than two runs. |

An explicit distance mode requires exactly two selected trajectories. For
example, add DTW views to the two-run report:

```bash
python3 -m agent_state_model visualize \
  --run 20261130-091202-fastcalo-codex-2c560fe7 \
  --run 20261211-091304-fastcalo-claude-49b62774 \
  --distance-alignment dtw --dtw-max-points 512 \
  --output agent_state_model/artifacts/trajectory-comparison.html
```

Use `--distance-points N` to set the progress grid size (default 201, minimum 2).
Interpolation happens in the original hidden space; its PCA marker is projected
using the report's shared basis. Interpolated locations are synthetic positions
between observations, so clicking the curve shows both neighboring observation
indices, source references and the interpolation weight. Equal relative progress
does not establish that the two runs reached the same task milestone. Progress
refers to the exported path, including only the prefix if it was truncated.

**DTW preserves multiple correspondences explicitly.** For example, a path can
contain `(A1, B1), (A1, B2), (A1, B3), (A2, B4), (A3, B4)`. Each pair produces
its own curve value `||hA[i] - hB[j]||₂`; repeated indices are retained. Global
DTW includes both endpoints and every input state at least once. It minimizes
the sum of pair distances, with equal-cost ties preferring fewer pairs and then
diagonal/advance-A/advance-B steps. The reported DTW mean averages the local
distances on that selected path; it is not a separate minimum-mean objective.
Repeated states contribute once per matched pair to that mean.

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

Each distance report writes `<basename>.distance.csv`, one row per grid position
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
output extension. PNG, SVG and PDF use Matplotlib's headless renderer:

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
| `<basename>.distance.csv` | When distance views are enabled: every aligned distance, interpolation brackets or exact pairs, and source references |

PCA is fitted **jointly to every state of every selected trajectory**, using one
shared, centered, unwhitened coordinate system. Each state has equal weight, so
longer trajectories have more influence on the projection. The JSON component
matrix has three rows, each containing one principal direction in the original
hidden space. Low-dimensional or constant inputs have zero-variance axes.
Selecting a different collection of runs fits a new shared basis for that report.

`--max-points` (default 512 per run) limits display data only. Sampling retains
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
