"""Separate CLI for preparing, training, and exporting the research model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from .data import CODE_FEATURES, RESULT_FEATURES, discover, load_boundary_file, read_run
from .code_changes import aggregation_config
from .diagnostics import DiagnosticOptions, add_diagnostic_flags
from .fragments import new_preparation, write_message_fragments


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "agent_state_model" / "artifacts"


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def prepare(args, *, report_roots=None) -> dict:
    """For reports, build the selected samples in memory without replacing saved fragments."""
    import torch
    from .embeddings import HashEncoder, SentenceEncoder
    from .result_boundaries import DEFAULT_REFERENCE, FastCaloResultBoundary

    torch.set_num_threads(args.threads)
    if args.result_boundary_source == "fastcalo-cells" and args.boundaries:
        raise ValueError("--result-boundary-source fastcalo-cells cannot be combined with --boundaries")
    if args.result_reference and args.result_boundary_source != "fastcalo-cells":
        raise ValueError("--result-reference requires --result-boundary-source fastcalo-cells")
    if args.code_boundary_source != "changes" and args.boundaries:
        raise ValueError("Source code boundary providers cannot be combined with --boundaries")
    if args.code_initial_source != "reference" and args.code_boundary_source == "changes":
        raise ValueError("--code-initial-source requires a source code boundary provider")
    if args.code_embedding_model and args.code_boundary_source != "source-embedding":
        raise ValueError("--code-embedding-model requires --code-boundary-source source-embedding")
    if args.code_embedding_revision and not args.code_embedding_model:
        raise ValueError("--code-embedding-revision requires --code-embedding-model")
    code_boundary = None
    if args.code_boundary_source != "changes":
        from .code_boundaries import CodeBoundary
        if args.code_boundary_source == "source-embedding":
            from .source_embeddings import SourceEmbedding
            extractor = SourceEmbedding(model=args.code_embedding_model, revision=args.code_embedding_revision,
                dimension=args.code_embedding_dim, chunk_tokens=args.code_chunk_tokens,
                batch_size=args.code_embedding_batch_size, device=args.device, allow_download=args.allow_download)
            code_boundary = CodeBoundary(args.code_initial_source, extractor=extractor, source="source-embedding")
        else:
            code_boundary = CodeBoundary(args.code_initial_source)
    result_boundary = (FastCaloResultBoundary(args.result_reference or DEFAULT_REFERENCE)
                       if args.result_boundary_source == "fastcalo-cells" else None)
    override = load_boundary_file(args.boundaries)
    result_config = (result_boundary.config if result_boundary else
                     {"version": 1, "source": "custom" if override else "status"})
    aggregation = aggregation_config(args.aggregation, args.code_change_include, args.code_change_exclude)
    encoder = (SentenceEncoder(args.embedding_model, revision=args.embedding_revision,
                               local_files_only=not args.allow_download,
                               batch_size=args.embedding_batch_size, device=args.device)
               if args.embedding_model else HashEncoder(args.embedding_dim))
    samples, skipped, adapters = [], [], Counter()
    preparation = new_preparation()
    fragment_exports = []
    selected_runs = 0
    roots = discover(args.results_dir.resolve(), args.run) if report_roots is None else report_roots
    for root in roots:
        if args.limit_runs and selected_runs >= args.limit_runs:
            break
        previous_code_config = dict(code_boundary.config) if code_boundary else None
        try:
            if args.adapter and json.loads((root / "metadata.json").read_text()).get("adapter_kind") not in args.adapter:
                continue
            trajectories = read_run(root, override, aggregation=args.aggregation,
                                    code_change_include=args.code_change_include,
                                    code_change_exclude=args.code_change_exclude,
                                    result_boundary=result_boundary, code_boundary=code_boundary)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            if code_boundary is not None:
                code_boundary.config.clear()
                code_boundary.config.update(previous_code_config)
            skipped.append({"run_id": root.name, "reason": str(exc)})
            continue
        if args.adapter and trajectories[0].metadata["adapter_kind"] not in args.adapter:
            continue
        run_samples = []
        for trajectory in trajectories:
            truncated = bool(args.max_exchanges and len(trajectory.texts) > args.max_exchanges + 1)
            texts = trajectory.texts[:args.max_exchanges + 1] if truncated else trajectory.texts
            x = encoder.encode(texts).float().cpu()
            sample = {"run_id": trajectory.run_id, "group_id": trajectory.group_id,
                      "x": x, "metadata": {**trajectory.metadata, "truncated": truncated,
                                             "original_observations": len(trajectory.texts)},
                      "provenance": trajectory.provenance[:len(texts)], "notes": trajectory.notes}
            for key, vector in trajectory.boundaries.items():
                mask = [value is not None and not (truncated and key in {"cf", "rf"}) for value in vector]
                sample[key] = torch.tensor([float(value) if known else 0. for value, known in zip(vector, mask)], dtype=torch.float32)
                sample[key + "_mask"] = torch.tensor(mask, dtype=torch.bool)
            if truncated:
                sample["notes"].append("Prefix truncated explicitly; terminal supervision disabled for this sample")
            run_samples.append(sample)
            adapters[trajectory.metadata["adapter_kind"]] += 1
        samples.extend(run_samples)
        selected_runs += 1
        if report_roots is not None:
            continue
        exported = write_message_fragments(root, trajectories, [len(s["x"]) for s in run_samples],
                                           preparation, encoder.config)
        fragment_exports.append(exported)
        for sample, entry in zip(run_samples, exported["trajectories"]):
            sample["metadata"]["message_fragments"] = {
                "preparation_id": preparation["id"],
                "file": exported["file"],
                "manifest_file": exported["manifest_file"],
                "sha256": exported["sha256"],
                "first_line": entry["first_line"],
                "observations": entry["observations"],
                "embedded_observations": entry["embedded_observations"],
            }
        print(f"prepared {root.name}: {sum(len(t.texts) for t in trajectories)} observations; "
              f"fragments: {exported['file']}", flush=True)
    if not samples:
        reasons = "; ".join(row["reason"] for row in skipped[:3])
        raise ValueError("No usable runs found" + (f": {reasons}" if reasons else ""))
    data = {"schema_version": 1, "embedding": encoder.config, "aggregation": aggregation, "samples": samples,
            "code_features": code_boundary.features if code_boundary else (override["code_features"] if override else CODE_FEATURES),
            "code_boundary": code_boundary.config if code_boundary else {"version": 1, "source": "custom" if override else "changes"},
            "result_features": result_boundary.features if result_boundary else (override["result_features"] if override else RESULT_FEATURES),
            "result_boundary": result_config,
            "results_dir": str(args.results_dir.resolve()),
            "boundary_source": (str(args.boundaries.resolve()) if override else
                                f"{args.code_boundary_source}+{args.result_boundary_source}" if code_boundary else
                                "logged_code_changes_and_fastcalo_cells" if result_boundary else "logged_change_and_validation_proxies"),
            "preparation": preparation, "fragment_exports": fragment_exports,
            "skipped": skipped}
    if report_roots is not None:
        return data
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output)
    summary = {"schema_version": 1, "dataset": str(args.output), "runs": selected_runs,
               "trajectories": len(samples), "adapters": dict(adapters), "embedding": encoder.config,
               "aggregation": aggregation,
               "result_boundary": result_config,
               "code_boundary": data["code_boundary"],
               "code_boundary_availability": {key: sum(bool(s[key + "_mask"].any()) for s in samples) for key in ("c0", "cf")},
               "result_boundary_availability": dict(Counter(
                   "available" if s["rf_mask"].any() else
                   "prefix_truncated" if s["metadata"]["truncated"] else
                   s["metadata"].get("result_boundary", {}).get("rf_unavailable_reason", "no_observed_result")
                   for s in samples)),
               "code_change_boundaries": sum(s["metadata"]["code_change_boundaries"] for s in samples),
               "observations": sum(len(s["x"]) for s in samples),
               "truncated_trajectories": sum(s["metadata"]["truncated"] for s in samples),
               "boundary_observed_components": {key: sum(int(s[key + "_mask"].sum()) for s in samples)
                                                   for key in ("c0", "r0", "cf", "rf")},
               "code_features": data["code_features"], "result_features": data["result_features"],
               "preparation": preparation, "fragment_exports": fragment_exports,
               "skipped": skipped, "note": "Hash embeddings are a lexical baseline; log-derived states are predictive abstractions."}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


class _StateModelParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if parsed.command == "prepare":
            # A custom file supplies both vectors. Keep explicitly requested
            # providers intact so prepare() can reject conflicting combinations.
            if parsed.code_boundary_source is None:
                parsed.code_boundary_source = "changes" if parsed.boundaries else "source-metrics"
            if parsed.result_boundary_source is None:
                parsed.result_boundary_source = "status" if parsed.boundaries else "fastcalo-cells"
        return parsed


def parser() -> argparse.ArgumentParser:
    p = _StateModelParser(description="Train a shared agent-state estimator from saved harness results")
    commands = p.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Read saved results, export fresh text fragments, and cache frozen message embeddings")
    prep.add_argument("--results-dir", type=Path, default=ROOT / "results")
    prep.add_argument("--output", type=Path, default=ARTIFACTS / "dataset.pt")
    prep.add_argument("--run", action="append", help="Run-folder glob; repeat to select multiple patterns")
    prep.add_argument("--adapter", action="append", choices=("claude", "codex", "opencode"))
    prep.add_argument("--aggregation", choices=("none", "identity", "code-change"), default="identity",
                      help="m_i unit: one normalized event, adjacent same-role/identity records (default), or events through an edit result")
    prep.add_argument("--code-change-include", action="append", metavar="GLOB",
                      help="Code-change mode: replace default source/config filename globs; repeat for multiple patterns")
    prep.add_argument("--code-change-exclude", action="append", metavar="GLOB",
                      help="Code-change mode: replace default temporary/build path exclusions; repeat (use an empty string for none)")
    prep.add_argument("--limit-runs", type=_positive)
    prep.add_argument("--max-exchanges", type=_positive, help="Explicit prefix limit; disables terminal targets for truncated runs")
    prep.add_argument("--boundaries", type=Path, help="Optional JSON with named numerical C0/R0/Cf/Rf vectors")
    prep.add_argument("--code-boundary-source", choices=("changes", "source-metrics", "source-embedding"),
                      help="Code vectors: source-metrics (default), change statistics, or frozen source-text embeddings")
    prep.add_argument("--code-initial-source", choices=("reference", "segment-start"), default="reference",
                      help="Source C0: original reference (default), or actual code at this segment's start")
    prep.add_argument("--code-embedding-model", help="source-embedding: frozen local Sentence Transformer path/ID; omit for case-sensitive code hashing")
    prep.add_argument("--code-embedding-revision", help="Pin the semantic code encoder revision")
    prep.add_argument("--code-embedding-dim", type=_positive, default=256, help="Code-hash dimension; semantic models use their native dimension")
    prep.add_argument("--code-chunk-tokens", type=_positive, default=512, help="Maximum code-encoder input tokens including filename prefix and special tokens")
    prep.add_argument("--code-embedding-batch-size", type=_positive, default=32)
    prep.add_argument("--result-boundary-source", choices=("status", "fastcalo-cells"),
                      help="Result vectors: fastcalo-cells (default, reference R0 and captured public OpenMP call 1 Rf) or saved status proxies")
    prep.add_argument("--result-reference", type=Path,
                      help="fastcalo-cells reference JSON; default: configs/validation/fastcalo_reference_seed42.json")
    prep.add_argument("--embedding-dim", type=_positive, default=128, help="Offline hash-baseline dimension")
    prep.add_argument("--embedding-model", help="Use a frozen Sentence Transformer model instead of feature hashing")
    prep.add_argument("--embedding-revision", help="Pin the semantic encoder to a model revision")
    prep.add_argument("--embedding-batch-size", type=_positive, default=32)
    prep.add_argument("--allow-download", action="store_true", help="Allow explicit model download; otherwise use local files only")
    prep.add_argument("--device", default="cpu")
    prep.add_argument("--threads", type=_positive, default=1)
    fit = commands.add_parser("train", help="Split by experiment/session groups and train through time")
    fit.add_argument("--dataset", type=Path, default=ARTIFACTS / "dataset.pt")
    fit.add_argument("--output", type=Path, default=ARTIFACTS / "training")
    fit.add_argument("--epochs", type=_positive, default=20)
    fit.add_argument("--batch-size", type=_positive, default=4)
    fit.add_argument("--hidden-dim", type=_positive, default=128)
    fit.add_argument("--learning-rate", type=float, default=1e-3)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--threads", type=_positive, default=1)
    fit.add_argument("--validation-fraction", type=float, default=.2)
    fit.add_argument("--test-fraction", type=float, default=.2)
    fit.add_argument("--split-by", choices=("run", "task"), default="run")
    fit.add_argument("--init-mode", choices=("zero", "learned", "boundary"), default="boundary")
    fit.add_argument("--init-boundaries", choices=("both", "code", "result", "none"), default="both",
                     help="Initial inputs for --init-mode boundary: both (default), C0 only, R0 only, or a zero seed. "
                          "Terminal losses are controlled separately by --w-code and --w-result.")
    fit.add_argument("--cell-type", choices=("gru", "rnn"), default="gru")
    fit.add_argument("--rnn-nonlinearity", choices=("tanh", "relu"), default="tanh")
    fit.add_argument("--feedback-mode", choices=("none", "prediction", "innovation", "reconstruction", "combined", "dual_residual"), default="none")
    fit.add_argument("--detach-feedback", action="store_true")
    fit.add_argument("--explicit-prior", action="store_true")
    fit.add_argument("--message-loss", choices=("mse", "cosine"), default="mse")
    for name, weight in (("pred", 1.), ("rec", .3), ("code", .1), ("result", .1), ("consistency", 0.)):
        fit.add_argument("--w-" + name, type=float, default=weight)
    export = commands.add_parser("export", help="Extract all hidden-state trajectories with one frozen checkpoint")
    export.add_argument("--dataset", type=Path, default=ARTIFACTS / "dataset.pt")
    export.add_argument("--checkpoint", type=Path, default=ARTIFACTS / "training" / "model.pt")
    export.add_argument("--output", type=Path, default=ARTIFACTS / "states.pt")
    export.add_argument("--device", default="cpu")
    export.add_argument("--threads", type=_positive, default=1)
    compare = commands.add_parser("compare", help="Compare two exported trajectories in the same learned coordinates")
    compare.add_argument("first", help="First run ID")
    compare.add_argument("second", help="Second run ID")
    compare.add_argument("--states", type=Path, default=ARTIFACTS / "states.pt")
    compare.add_argument("--max-points", type=_positive, default=512, help="Bound DTW cost by explicitly resampling long paths")
    visual = commands.add_parser("visualize", help="Plot PCA trajectories, prediction errors and final-state or pair distances")
    visual.add_argument("--states", type=Path, default=ARTIFACTS / "states.pt")
    visual.add_argument("--output", type=Path, default=ARTIFACTS / "trajectories.html",
                        help="Standalone .html or static .png, .svg, .pdf; also writes full coordinates and projection metadata")
    visual.add_argument("--run", action="append", dest="run_ids",
                        help="Exact exported run ID; repeat to select runs. Default: all exported runs")
    visual.add_argument("--max-points", type=_positive, default=512,
                        help="Display limit for PCA paths and prediction errors. Final-state distance uses every state.")
    visual.add_argument("--time-axis", choices=("observation", "progress", "elapsed"), default="observation",
                        help="Horizontal axis for prediction error and distance to the final state")
    visual.add_argument("--distance-alignment", choices=("final", "progress", "dtw", "index", "none"),
                        help="Defaults to final for one trajectory, progress for two, none for more. "
                             "Final uses --time-axis. DTW also adds a correspondence heatmap.")
    visual.add_argument("--distance-points", type=_positive, default=201,
                        help="Common interpolation-grid size for progress distance (default 201)")
    visual.add_argument("--dtw-max-points", type=_positive, default=512,
                        help="Independent DTW input limit per run; sampled endpoints retained (default 512)")
    visual.add_argument("--results-dir", type=Path, default=ROOT / "results",
                        help="Results tree for local source-log links in HTML")
    visual.add_argument("--title", default="Agent-state trajectories")
    visual.add_argument("--dpi", type=_positive, default=160, help="Resolution of static raster output")
    visual.add_argument("--threads", type=_positive, default=1)
    add_diagnostic_flags(visual)
    report = commands.add_parser("report", help="Compare completed runs, validation, timing and state trajectories")
    selection = report.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run", action="append", help="Run-folder glob, repeat to combine selections")
    selection.add_argument("--comparison", type=Path, help="Cumulative prompt-comparison.json or replay summary")
    selection.add_argument("--group", help="Prompt comparison group ID")
    source = report.add_mutually_exclusive_group()
    source.add_argument("--states", type=Path, help="Existing trajectories exported with one checkpoint")
    source.add_argument("--checkpoint", type=Path, help="Compute states from saved runs offline with this checkpoint")
    report.add_argument("--results-dir", type=Path, default=ROOT / "results")
    report.add_argument("--output", type=Path, default=ARTIFACTS / "experiment-report.html")
    report.add_argument("--threads", type=_positive, default=1)
    add_diagnostic_flags(report)
    report.add_argument("--watch-until", type=Path, help="With --group, refresh after each run until this exit file exists")
    commands.add_parser("smoke-test", help="Run the supplied draft's 78 synthetic architecture checks")
    return p


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args)
        elif args.command == "report":
            from .experiment_report import generate_report
            result = generate_report(args)
        elif args.command == "train":
            from .training import load_dataset, train
            values = vars(args).copy()
            values.pop("command")
            path = values.pop("dataset")
            values["weights"] = {key: values.pop(key) for key in list(values) if key.startswith("w_")}
            result = train(load_dataset(path), **values, dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        elif args.command == "export":
            from .training import export_states, load_dataset
            result = export_states(load_dataset(args.dataset), args.checkpoint, args.output,
                                   device=args.device, threads=args.threads)
        elif args.command == "compare":
            from .comparison import compare_states
            result = compare_states(args.states, args.first, args.second, args.max_points)
        elif args.command == "visualize":
            from .visualization import visualize_states
            result = visualize_states(args.states, args.output, run_ids=args.run_ids,
                                      max_points=args.max_points, time_axis=args.time_axis,
                                      results_dir=args.results_dir, title=args.title,
                                      dpi=args.dpi, threads=args.threads,
                                      diagnostics=args.diagnostics, options=DiagnosticOptions.from_args(args),
                                      distance_alignment=args.distance_alignment,
                                      distance_points=args.distance_points, dtw_max_points=args.dtw_max_points)
        else:
            from .model import smoke_test
            smoke_test()
            return 0
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.command == "report" and result.get("state_error"):
            return 1
        return 0
    except ImportError as exc:
        p.exit(2, f"Missing optional dependency: {exc}. Install .[state-model] for model commands.\n")
    except (OSError, ValueError, RuntimeError) as exc:
        p.exit(2, f"agent-state-model: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
