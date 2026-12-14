# Agent state model

Train one shared recurrent estimator on saved coding-agent trajectories, then
export its hidden states for comparison. This package adapts the supplied
`agent_state_model_v2.py` and the architecture discussed in
`Let me say we have the following state.docx`.

The default input is **`coding_agent_harness/results/`**, the directory this
harness actually writes. There is no `agent_harness/results/` directory in this
checkout. Reading these artifacts does not launch agents, execute logged
commands, rerun validation, or inspect the current experimental code workspace.

## Quick start

Run these commands from `coding_agent_harness`:

```bash
# Install the state-model extra in your selected Python environment.
python3 -m pip install -e '.[state-model]'

# Prepare all available supported runs, using offline lexical embeddings.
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

## Run and debug in VS Code

Open **Run and Debug** and choose an `Agent state model:` configuration from
the launch selector. Press **F5** to debug or **Ctrl+F5** to run without debugging.
The workspace's `.vscode/launch.json` provides these independent entries:

* **train**: use the prepared dataset to train a GRU with 32 hidden features,
  20 epochs, and batch size 2. Initial-boundary mode and terminal code/result
  losses are enabled; their effect depends on available measurements.
* **prepare dataset**: read saved `results/` and generate the 128-dimensional
  offline hash-embedding dataset.
* **export states**: infer trajectories using the checkpoint from the VS Code
  training entry.
* **visualize trajectories**: create an interactive PCA/error report from the
  VS Code states export. Install the `state-model-visualization` extra first.
* **smoke test**: run the supplied draft's synthetic architecture checks.

The training entry writes to `artifacts/vscode-training/`, and export writes
`artifacts/vscode-states.pt`. Preparation writes the shared `artifacts/dataset.pt`.
Use preparation before training when the dataset needs to be created or refreshed;
use export after a VS Code training run has produced its checkpoint. Visualization
then writes `artifacts/vscode-trajectories.html` with adjacent CSV/JSON files.
Change its output extension to `.png`, `.svg`, or `.pdf` for a static figure.

Edit the training entry's `args` to select `rnn`, initialization, loss weights,
epochs, or other CLI options. All entries use the selected VS Code Python
interpreter. Use **Python: Select Interpreter** to choose an environment where
the `state-model` extra is installed. Useful breakpoint locations are `train()`
in `training.py` and `AgentStateModel.forward()` in `model.py`.

See the [VS Code Python debugging guide](https://code.visualstudio.com/docs/python/debugging)
for launch selection and interpreter settings.

Artifacts are written under the Git-ignored `agent_state_model/artifacts/`:

| File | Contents |
| --- | --- |
| `dataset.pt` | Frozen embeddings, boundary vectors and masks, source-line references, run metadata |
| `dataset.json` | Preparation summary, observed-feature counts, skipped runs and reasons |
| `training/model.pt` | Best model and optimizer state, architecture, scaling, split IDs and dataset hash |
| `training/history.json` | Training and validation losses by epoch |
| `training/split.json` | Reproducible experiment/session group assignment |
| `training/metrics.json` | Selected model's losses, untouched test evaluation, message-prediction baselines |
| `states.pt` | Per-observation hidden states, final states, prediction errors and provenance |

The dataset stores embeddings rather than raw message bodies. Embeddings and
source references can still contain information about the underlying experiments.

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

## Observations and continuation handling

The input sequence is `[m0, m1, ..., mN]`. `m0` is the initial prompt. Subsequent
observations are new message/step content, including available tool calls,
results, and compaction summaries. They are not claimed to correspond exactly
to API request counts across different providers.

* Claude: prefer the preserved parent transcript; merge adjacent fragments of
  the same assistant message and remove ID-backed replays. Ignore sidechains,
  retransmitted API request blobs, token accounting and stream deltas.
* Codex: read canonical rollout `response_item` events and compaction summaries,
  excluding duplicate `event_msg` echoes and replacement histories. When only CLI
  JSONL is present, read completed items.
* OpenCode: read text/reasoning and completed/error tool events from CLI JSONL;
  use step boundaries to group related assistant output.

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

## Embeddings

The default encoder uses deterministic, signed unigram/bigram feature hashing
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

## Initial and terminal boundaries

`Cf` and `Rf` enter the loss only, never the forward recurrence. Initial boundary
features have explicit availability masks. Unknown values contribute neither
fake zero targets nor loss. All numerical boundary features use signed `log1p`
and per-feature scaling **fitted on the training split only**. Features never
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

With missing initial boundaries, `--init-mode boundary` produces a shared seed
from missingness indicators; it cannot recover an unrecorded code state.
`--init-mode zero` and `--init-mode learned` provide explicit alternatives.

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

The comparison reports initial/final Euclidean distances and mean-cost DTW
alignment distance, all from **one frozen checkpoint**. DTW resamples paths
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
in a browser for three linked views:

* **2D PCA paths**, with an open circle for the first exported state and a filled
  diamond for the last exported state.
* **3D PCA paths**, using the same first three principal components.
* **Prediction-error timelines**, showing next-observation MSE in the message
  embedding space. Observation `i` is paired with the error of predicting it
  before consuming it. The prompt `m0` has no prediction error.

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
dimensions. Use `compare` for measurements in the original hidden space. These
views do not establish semantic equivalence or recovery of true LLM activations.

## Verification

```bash
python3 -m unittest discover -s tests -p 'test_agent_state*.py' -v
python3 -m agent_state_model smoke-test
```

The synthetic smoke command retains the supplied draft's 78 initialization,
recurrent-cell, prior, and feedback checks. Additional tests cover real log
schemas, continuation replay, missing boundaries, causal padding, split
isolation, train-only scaling, and a train/checkpoint/export round trip.
Visualization tests cover joint PCA geometry, degenerate inputs, sampling/error
alignment, source references, safe offline HTML, and headless PNG/SVG/PDF output.
Renderer tests run when the visualization extra is installed.

Implementation references:
[PyTorch model checkpointing](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html),
[SentenceTransformer encoding and local model options](https://sbert.net/docs/package_reference/sentence_transformer/model.html),
[Plotly standalone HTML](https://plotly.com/python/interactive-html-export/).
