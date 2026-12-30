# Tracing a coding agent through a GPU port

**Presentation draft · 16 slides and two technical appendices**

The slides follow one FastCaloSim port from transcript to trajectory. Two more runs show how to compare paths and check the conclusions against simulation results. The indented text gives speaker notes and figure directions. The [evidence index](#evidence-index) links to the original local artifacts.

## 01 · Two ports passed in under an hour. Why do their paths look so different?

**FastCaloSim · CUDA → OpenMP target offloading on NVIDIA GPUs**

| Claude agent with | Recorded states | First public pass from prompt | Public and private tests |
| --- | ---: | ---: | --- |
| A · Inkling-2-small | 156 | ≈ 55 min 19 s | Passed |
| B · Muse-spark-open | 15 | ≈ 52 min 10 s | Passed |

What happened between the prompt and the passing test?

> **Show** the top two panels of the [paired PNG][ab-png]. Start at the shared open circle. Trace the blue line for A and the purple line for B to their separate diamonds.
>
> **Speaker note** Both runs used the same initial prompt and starting archive. Their estimated public pass times differ by about three minutes. The blue path has over ten times as many points. The first question is what a point represents. The second is how much we can infer from the shape of a path.

## 02 · What can we learn about the agent from the outside?

**Hypothesis.** A useful summary of the agent’s history should help predict what the agent and LLM do next.

```text
                   prompt, responses, tool calls and results
                            ↓           ↓           ↓
Reference code + goal  →   h₀    →     h₁    → … → hN
                            ↓           ↓           ↓
                         predict     predict      predict
                       fragment 1  fragment 2   final code + output
```

- We learn a state $h_i$ that summarizes the history through observation $i$.
- Following $h_0,h_1,\ldots,h_N$ lets us locate changes in behavior and compare runs in one learned space.

> **Show** the top row of the diagram as the running agent’s interaction with the LLM and tools. Reveal the lower rows as the offline analysis performed by `agent_state_model`.
>
> **Speaker note** The agent chooses context and tools, the LLM produces responses, and the build and simulator supply feedback. All three shape what gets logged. We have partial transcripts, with varying detail across providers. The learned state belongs to the estimator. The LLM’s activations, the agent’s full internal state and any unique interpretation of a coordinate remain unobserved.

## 03 · The clock advances when the log reports a code change

`prompt → [inspect · read · attempt · edit · result] → [more work · edit · result] → [tail]`

- Observation 0 contains the prompt alone.
- Each subsequent fragment collects the retained records through a qualifying edit result. The last fragment keeps any remaining activity.
- Run A produced **1 prompt + 154 edit boundaries + 1 tail = 156 states**.

> **Show** the first two rows of [A’s observation CSV][a-csv]. The first fragment spans 129 retained records and ends with a reported write to `probe_curand.cu`. One point can include a substantial investigation.
>
> **Speaker note** In `--aggregation code-change`, a prediction concerns the next whole fragment. A fragment can span many agent–LLM exchanges. Explicit failures stay in the fragment. Parallel edits can close together. Source, build files and probes can count. Shell writes are inferred heuristically, and some edits escape detection. A boundary is evidence from the transcript, with no intermediate source snapshot required. Resuming a session continues the same trajectory. A fresh session starts a new one.

## 04 · Three kinds of evidence enter the model

| Evidence | Representation in this checkpoint | Role |
| --- | --- | --- |
| Prompt and subsequent fragments | $x_i$ · 384 numbers per observation | Update the state and predict the next fragment |
| Source code | $C_0,C_f$ · 384 numbers each | Original reference source and captured final source |
| Simulation | $R_0,R_f$ · 94 numbers each | Desired reference and observed OpenMP output |

The numerical goal specifies the expected energies of **46 detector cells**. The observed result comes from the first public OpenMP simulation call. Each vector records energies, cell presence and two summaries of unexpected cells.

**Only the initial boundaries seed the trajectory.** The final boundaries provide training targets.

> **Show** two time columns, “Known at the start” and “Measured at the end”, with the sequence of fragments running between them.
>
> **Speaker note** Both text encoders use the frozen Sentence Transformer `sentence-transformers/all-MiniLM-L6-v2`. Long fragments are split into chunks and pooled by token count. Code chunks include the file path and are pooled across captured C, C++ and CUDA sources under `FastCaloSimAnalyzer`. Individual steps receive the interaction text. A small but critical source change can have little effect on the pooled code vector. See [dataset settings][dataset] and [appendix A](#a-how-the-boundary-vectors-are-built).

## 05 · A GRU learns what to remember between edits

The gated recurrent unit (GRU) starts from the code and result boundaries, then reads the prompt once.

$$
u=\tanh F([C_0,R_0,M_C,M_R]), \qquad h_0=\operatorname{GRU}(x_0,u).
$$

For each new fragment, **predict first, then update**.

$$
\underbrace{\hat x_i=P(h_{i-1})}_{\text{before seeing the fragment}}
\qquad
\underbrace{h_i=\operatorname{GRU}(x_i,h_{i-1})}_{\text{after seeing it}}.
$$

The 128 numbers in $h_i$ summarize the observed history. The prediction is a 384-dimensional embedding.

> **Show** a horizontal chain of GRU cells. Branch the prediction arrow from the previous state, before the next input arrow arrives. Mark the states after the prompt and after each fragment as the points to export.
>
> **Speaker note** $F$ is a learned initialization network and $P$ is a learned prediction head. The masks $M_C,M_R$ identify available input values. A GRU mixes memory with a candidate update, $h_i=z_i\odot h_{i-1}+(1-z_i)\odot\tilde h_i$. Each gate value near one preserves more of the old coordinate. Predicting a vector gives no verbatim reply or patch. The same trained weights process every run. See [the forward pass](model.py).

## 06 · How does the state acquire meaning without state labels?

The transcript supplies a prediction target at every step. The final code and simulation give two more targets when available.

$$
\mathcal L=\mathcal L_{\rm pred}+0.3\,\mathcal L_{\rm rec}
            +0.1\,\mathcal L_{\rm code}+0.1\,\mathcal L_{\rm result}.
$$

| What the model learns to predict | State used | Loss |
| --- | --- | --- |
| Next fragment $x_i$ | $h_{i-1}$ | Mean squared error (MSE) |
| Current fragment $x_i$ | $h_i$ | Reconstruction MSE |
| Final source vector $C_f$ | $h_N$ | Squared Euclidean distance |
| Final output vector $R_f$ | $h_N$ | MSE on scaled values |

> **Show** the two per-step outputs and two final outputs on the chain from slide 5. Put the final targets on the training side of the diagram.
>
> **Speaker note** Training propagates errors back through the sequence to update shared weights. Time-step losses are averaged within each trajectory before averaging across trajectories. Missing terminal measurements are masked. With fixed weights the state at step $i$ can be computed from the prefix alone. The distance to the eventual endpoint requires the rest of the run. These are the [saved loss weights][metrics], so the example includes reconstruction as well as next-fragment prediction.

## 07 · A surprising fragment and a distant state can occur at different times

**Run A.** The first three principal components capture **96.3%** of the variation in its 156 states.

- The largest prediction error occurs at observation **9**, near a shell write to `probe9.cu`.
- The state farthest from the endpoint occurs at **47**, during work on `GeoRegion_omp.cxx`.

$$
e_i=\frac{1}{384}\lVert x_i-\hat x_i\rVert_2^2.
$$

> **Show** [A’s PCA and prediction-error panels][a-png], then the distance curve. Point to the spike at 9, with MSE 0.002505, and the triangle at 47. The prompt has no prediction error.
>
> **Speaker note** Principal component analysis (PCA) projects the state vectors onto directions of large variation. The axes have no assigned meaning such as “correctness”. Error measures how unexpected the fragment was to this estimator. Distance measures where the updated state ended up. To investigate either peak, look up its observation number in [A’s CSV][a-csv] and follow the file and line references. Neither peak establishes a bug.

## 08 · How direct was the path?

For run A, the straight line from start to finish is **2.941** units. The path through all observations is **110.102** units long.

$$
d_i=\lVert h_i-h_N\rVert_2,\qquad
s_i=\lVert h_i-h_{i-1}\rVert_2,\qquad L=\sum_{i=1}^N s_i.
$$

$$
\text{Path efficiency}=\frac{d_0}{L}=\frac{2.941}{110.102}\approx 2.67\%.
$$

**This ratio measures directness.** It cannot tell us how much engineering work was wasted.

> **Show** the dashed line between the endpoints on [A’s PCA plot][a-png] and the “Cumulative path efficiency” panel. Compare B’s **24.21%** with A’s **2.67%**. Both passed.
>
> **Speaker note** All distances use the original 128 coordinates. The cumulative curve compares displacement from the start with length traveled so far, $E_i=\lVert h_i-h_0\rVert_2/\sum_{k=1}^{i}s_k$. The ratio is undefined for zero path length. More detected edits give the path more opportunities to change direction. An observation fraction $i/N$ describes sequence position only.

## 09 · Why is most of a passing run shaded pink?

**Regression** counts moves away from this run’s endpoint. A had **71 increases** totaling **29.744** distance units.

$$
\Delta d_i=d_i-d_{i-1},\quad
n_+=\sum_{i=1}^{N}\mathbf1[\Delta d_i>0],\quad
G=\sum_{i=1}^{N}\max(0,\Delta d_i).
$$

**Stagnation** measures time since the first occurrence of the best distance seen so far.

$$
b_i=\min_{k\le i}d_k,\quad j_i=\min\{k\le i:d_k=b_i\},\quad
S_i=i-j_i,\quad A_i=t_i-t_{j_i}.
$$

> **Show** the distance, signed bars and stagnation panels in [A’s PNG][a-png]. At 36, the blue dashed best reaches **0.471**. Distance rises to **6.115** at 47. The record holds through 154, covering **118 steps or 37 min 08 s**. Only the last point beats it.
>
> **Speaker note** A red bar means farther and a green bar means closer. A green bar inside a pink band is possible. The state can approach the endpoint while remaining above its previous best. The band covers the whole interval, colored by its total duration. Yellow starts at 5 minutes, orange at 15 and pink at 30. The agent continued editing throughout this example. The band alone gives no reason to stop a run.

## 10 · How fast did the state move, and when did the port pass?

- **Step length** $s_i$ measures motion per observation. **Speed** divides that motion by elapsed seconds.
- **Time to first public pass** comes from a harness event, independent of state motion.

$$
v_i=\frac{s_i}{t_i-t_{i-1}},\qquad
\bar v=\frac{\sum_{i\in I}s_i}{\sum_{i\in I}(t_i-t_{i-1})},\qquad
T_{\rm pass}=t_{\rm first\ public\ pass}-t_{\rm origin}.
$$

Run A averaged **0.03381 units/s**. At observation 120 it moved about **1 unit in 0.216 s**, or **4.63 units/s**.

> **Show** the speed and Events panels in [A’s PNG][a-png]. The spike at 120 coincides with a short recorded interval. The first launch error and continuation appear at 52. Public and private passes appear at the right edge.
>
> **Speaker note** $I$ includes only steps with valid, increasing timestamps. The blue curve shows raw speed, the green curve a trailing median over up to ten observations, and red markers the top 5% of positive speeds. Short gaps amplify peaks. If no intervals are timed, the graph shows step length. The preferred validation clock starts at clean-run setup. These older runs have estimated times from the prompt. A’s last observation was at 3,256 seconds and the pass at about 3,319 seconds. The two events share a plot position. Check [the event times][a-json] before interpreting a vertical line.

## 11 · Do the loops in the projection mean the agent returned?

The recurrence heatmap compares each state with every other state.

$$
D_{ij}=\lVert h_i-h_j\rVert_2,\qquad
R=0.1\,\operatorname{median}\{s_k:s_k>0\}.
$$

Count a return if the incoming step exceeds $R$ and a state **2 to 256 observations earlier** is within $R$.

**Run A has zero counted returns** at $R=0.06773$, despite the overlapping paths in the 2D view.

> **Show** [A’s 2D PCA and recurrence heatmap][a-png] together. The dark diagonal is each point compared with itself. Off-diagonal dark regions indicate similar states. The bright stripe at 47 shows that this state was distant from many others.
>
> **Speaker note** The test uses the original state vectors. The step condition excludes tiny consecutive movements. Each observation counts at most once. The radius and lookback are choices. Zero returns under this rule still allows repeated work on the same file or repeated tool requests.

## 12 · Comparing 156 states with 15

**Dynamic time warping (DTW)** matches the two sequences in order. It allows one state in B to match several in A.

$$
c_{ij}=\lVert h_i^A-h_j^B\rVert_2,\qquad
P^*=\arg\min_P\sum_{(i,j)\in P}c_{ij},\qquad
\bar c=\frac{\sum_{(i,j)\in P^*}c_{ij}}{\lvert P^*\rvert}.
$$

| Shared start | Mean over 156 matched pairs | Largest separation | Endpoints |
| ---: | ---: | ---: | ---: |
| 0 | 1.345 | 3.198 at A47 ↔ B8 | 0.967 |

> **Show** the bottom two panels of the [paired PNG][ab-png]. Follow the white line down column 8. It matches B8 with A26 through A110. The maximum on the purple distance curve is one of those matches.
>
> **Speaker note** A47 involves `GeoRegion_omp.cxx` and B8 involves `runTFCSSimulation.cxx`. DTW minimizes the sum of distances along a path between the two ends. Each move advances one or both sequences by one. The long vertical stretch exposes a many-to-one alignment. It does not show that both agents performed the same operation or spent the same time there. The prediction-error plot above still uses original observation indices.

## 13 · A failed port also reaches zero distance

**Run C · Muse-spark-open · 117 states · 10 continuations**

- The endpoint distance falls to **zero** at observation 116.
- The Events panel shows repeated failures and no public pass.
- OpenMP returned 48 cells on public call 1. Only **25 of 46** expected IDs were present. **21 were missing and 23 were unexpected.**

$$
d_N=\lVert h_N-h_N\rVert_2=0
\qquad
\text{for every completed trajectory.}
$$

> **Show** the distance and Events panels from [C’s PNG][c-png] together. Then show the [numerical report][c-run]. The maximum absolute energy error on the matched cells was **186.03964**, against a tolerance of **0.01**. The private comparison also failed.
>
> **Speaker note** The final public CUDA and OpenMP checks both show the same poor coverage and maximum error. Checking the fixed reference detects a problem that comparing the backends alone could miss. A complete capture can provide a useful numerical training target even when the port fails. The trajectory helps select a region to inspect. The cell report establishes what failed.

## 14 · Read the three runs side by side

| Metric | A · Inkling | B · Muse | C · Muse |
| --- | ---: | ---: | ---: |
| Recorded states | 156 | 15 | 117 |
| Path length | 110.10 | 12.36 | 81.56 |
| Path efficiency | 2.67% | 24.21% | 8.06% |
| Mean speed in units/s | 0.03381 | 0.00403 | 0.01215 |
| Moves away from endpoint | 71 / 155 | 4 / 14 | 51 / 116 |
| Longest time since a new best | 37 min 08 s | 4 min 47 s | 69 min 07 s |
| Returns at the configured radius | 0 | 0 | 0 |
| First public pass from prompt | ≈ 55 min 19 s | ≈ 52 min 10 s | No pass |
| Public and private outcome | Passed | Passed | Failed |

> **Show** the headline cards from [A][a-png], [B][b-png] and [C][c-png]. Highlight the efficiency row first, then reveal the verdicts. C took a more direct path than A and still failed.
>
> **Speaker note** B’s first post-prompt observation alone contains 263 records spanning about 41 minutes. Its [Events panel][b-png] places several early attempts at observation 0. The time and edit axes tell different stories. B’s 15 points reflect what the detector retained. The examples illustrate variation, including two outcomes with the same LLM. They cannot establish a model ranking.

## 15 · Does the learned state improve prediction?

**Held-out trajectories from the saved checkpoint. Lower error is better within each row.**

| Prediction target | Test trajectories | GRU model | Simple baseline |
| --- | ---: | ---: | ---: |
| Next fragment, MSE | 24 | **0.000868** | 0.000934 · training mean |
| Final code, squared distance | 6 | 0.02661 | **0.02059** · copy original code vector |
| Final energy, mean absolute error | 5 | 105.46 | **0.000258** · copy reference energies |

The model reduced next-fragment error by **7.1%** relative to the training mean. Both terminal predictions were weaker than copying the corresponding initial boundary.

> **Show** the [training metrics][metrics]. Predicting the previous fragment again gives MSE 0.001227. Use the stronger training-mean comparison when reporting the improvement.
>
> **Speaker note** The dataset contains 119 runs split into 126 trajectories. Related sessions stay together. Training, validation and test contain 75, 27 and 24 trajectories. The selected checkpoint is epoch 18. Only 32 trajectories have source boundaries and 28 have observed result targets. A and C are training examples. B belongs to the test split. The energy row evaluates the model’s output head on the energy coordinates in original units. It is separate from the validator’s maximum error on a real port. The small endpoint samples limit generalization.

## 16 · Which parts of a long run deserve a closer look?

1. **Find a segment.** Look for prediction peaks, prolonged intervals without a new best or large differences between aligned paths.
2. **Recover the work.** Follow observation IDs to the transcript, edit targets, builds and continuation events.
3. **Check the outcome.** Inspect the cell IDs and energies, then compare public and private verdicts across repeated runs.

**Next experiment.** Can the state available at a fixed time improve prediction of a future public pass beyond elapsed time, edit counts and validation history alone?

> **Speaker note** Hold out entire runs. Use only observations available by the cutoff, including any finished fragments. Exclude distance to the eventual endpoint, future validation, and the final number of observations. Compare against simple baselines on matched tasks and report uncertainty across repetitions. This is a proposed evaluation. The current plots support retrospective analysis.

## A. How the boundary vectors are built

**Text and source.** Let $z_q$ be a chunk embedding, $n_q$ its token weight, and $\operatorname{unit}(v)=v/\lVert v\rVert_2$ for nonzero vectors. For nonempty inputs the pooling rules are

$$
x_i=\operatorname{unit}\left(\sum_{q\in i}n_q z_q\right),\qquad
C=\operatorname{unit}\left(\sum_{q\in\text{source}}n_q\operatorname{unit}(z_q)\right).
$$

The source sum weights chunks by source tokens and includes filename context in each embedding. $C_0$ is the original reference tree. $C_f$ is the generated tree captured at the end.

**Numerical output.** Let $K$ be the 46 reference cell IDs, $O$ the observed IDs and $E_k$ the energy at cell $k$, filled with zero for an absent reference ID in a complete map.

$$
R_f=\left((E_k)_{k\in K},\ (\mathbf1[k\in O])_{k\in K},\
\lvert O\setminus K\rvert,\ \sum_{k\in O\setminus K}\lvert E_k\rvert\right).
$$

- $46+46+2=94$ components. Matching uses cell ID, independent of output order.
- $R_0$ uses [seed-42 reference energies][fixture], all presence flags set to one and no extra cells. It describes the desired answer.
- $R_f$ uses the first returned public OpenMP `simulate_hits` call. Public call 2 and the private tests give additional evidence about correctness.

> **Speaker note** Run C has 25 presence flags set, 21 absent reference cells and 23 extras. Each missing ID in that complete map is observed information. An unavailable capture has its target masked out. The model uses signed $\log(1+\lvert r\rvert)$ followed by standardization with training statistics for numerical components. See [result boundary details](README.md#fastcalo-reference-and-generated-output-result-boundaries).

## B. Where the plotted numbers live

| Question | PNG panel | JSON or CSV field |
| --- | --- | --- |
| How much variation does the projection retain? | Shared PCA | `explained_variance_ratio` |
| Which fragment surprised the model? | Next-observation prediction error | Observation CSV · `prediction_mse`, `source`, `line`, `code_changes` |
| How far and how directly did the state move? | Distance and cumulative efficiency | `distance.summary` · `initial_distance`, `total_path_length`, `path_efficiency` |
| What happened at one step? | Distance, velocity and signed bars | `distance.records[i]` · `distance`, `step_length`, `step_seconds`, `velocity_per_second`, `distance_change` |
| How much movement was away from the endpoint? | Distance regression | `distance.summary` · `regression_steps`, `total_regression` |
| How long did the best distance stand? | Stagnation | `distance.stalls`, `distance.summary.longest_stagnation_seconds` |
| Were there near returns? | Self-distance heatmap | `distance.summary` · `recurrence_radius`, `recurrence_count` |
| When did a public test pass? | Events and first-pass card | `distance.events` and `distance.summary` · `first_public_pass_seconds` or `first_public_pass_elapsed_seconds` |
| Which two states were matched? | DTW correspondence | Pair JSON · `distance.matched_pairs`, `distance.dtw_total_cost`, `distance.dtw_mean_euclidean` |

> **Speaker note** In the paired plot, PCA fits one basis to all 171 states. The first three axes retain 96.2% of the pooled variance. For a centered state the coordinate along axis $v_k$ is $v_k^\top(h_i-\bar h)$ and its variance fraction is $\lambda_k/\sum_j\lambda_j$. Each observation has equal weight, so A contributes more to the fit. Separate single-run plots fit separate axes. Use the joint plot for visual comparison and the original hidden states from one checkpoint for distances.

## Evidence index

The figures and reports are local, generated files under [artifacts](artifacts/) and [results](../results/). The labels A, B and C are used consistently throughout this draft.

| Example | Dashboard and values | Observation evidence | Independent validation |
| --- | --- | --- | --- |
| A · `35887389` · Inkling-2-small | [PNG][a-png] · [JSON][a-json] | [Observations][a-csv] · [Distances][a-dist] | [Run metadata][a-run] |
| B · `afd55a92` · Muse-spark-open | [PNG][b-png] · [JSON][b-json] | [Observations][b-csv] · [Distances][b-dist] | [Run metadata][b-run] |
| C · `9ee1d86e` · Muse-spark-open | [PNG][c-png] · [JSON][c-json] | [Observations][c-csv] · [Distances][c-dist] | [Run metadata][c-run] |
| A ↔ B | [PNG][ab-png] · [JSON][ab-json] | [Matched distances][ab-dist] | Both passed |

**Configuration for this talk.** The saved [dataset][dataset] uses `--aggregation code-change`, `--embedding-model sentence-transformers/all-MiniLM-L6-v2`, `--code-boundary-source source-embedding`, `--code-embedding-model sentence-transformers/all-MiniLM-L6-v2` and `--result-boundary-source fastcalo-cells`. The plain `prepare` command defaults to identity aggregation, hashed messages and source metrics. The [training report][metrics] records the GRU settings and baseline comparisons. The [run split][split] identifies the training and evaluation examples.

**Provenance.** All four figures use the same untruncated state export (SHA-256 prefix `3519f6d70641`) and checkpoint (`31b7938e24ba`). The three original runs share the recorded initial prompt (`7c201798cdeb`) and project archive (`aadda96313c5`). The repository’s `FastCaloSym_OpenMP_prompt` filenames refer to the FastCaloSim port shown here. The [metric reference](README.md#visualization-metrics-and-formulas) gives the full conventions for missing values, timing and thresholds.

[dataset]: artifacts/dataset.json
[metrics]: artifacts/training/metrics.json
[split]: artifacts/training/split.json
[fixture]: ../configs/validation/fastcalo_reference_seed42.json
[a-png]: artifacts/single-run-20261218-195735-fastcalo-claude-35887389-ink2.png
[a-json]: artifacts/single-run-20261218-195735-fastcalo-claude-35887389-ink2.json
[a-csv]: artifacts/single-run-20261218-195735-fastcalo-claude-35887389-ink2.csv
[a-dist]: artifacts/single-run-20261218-195735-fastcalo-claude-35887389-ink2.distance.csv
[a-run]: ../results/20261218-195735-fastcalo-claude-35887389/metadata.json
[b-png]: artifacts/single-run-20261219-214733-fastcalo-claude-afd55a92.png
[b-json]: artifacts/single-run-20261219-214733-fastcalo-claude-afd55a92.json
[b-csv]: artifacts/single-run-20261219-214733-fastcalo-claude-afd55a92.csv
[b-dist]: artifacts/single-run-20261219-214733-fastcalo-claude-afd55a92.distance.csv
[b-run]: ../results/20261219-214733-fastcalo-claude-afd55a92/metadata.json
[c-png]: artifacts/single-run-20261219-155128-fastcalo-claude-9ee1d86e.png
[c-json]: artifacts/single-run-20261219-155128-fastcalo-claude-9ee1d86e.json
[c-csv]: artifacts/single-run-20261219-155128-fastcalo-claude-9ee1d86e.csv
[c-dist]: artifacts/single-run-20261219-155128-fastcalo-claude-9ee1d86e.distance.csv
[c-run]: ../results/20261219-155128-fastcalo-claude-9ee1d86e/metadata.json
[ab-png]: artifacts/two-runs-20261218-195735-fastcalo-claude-35887389-20261219-214733-fastcalo-claude-afd55a92.png
[ab-json]: artifacts/two-runs-20261218-195735-fastcalo-claude-35887389-20261219-214733-fastcalo-claude-afd55a92.json
[ab-dist]: artifacts/two-runs-20261218-195735-fastcalo-claude-35887389-20261219-214733-fastcalo-claude-afd55a92.distance.csv
