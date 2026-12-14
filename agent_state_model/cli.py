"""Separate CLI for preparing, training, and exporting the research model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from .data import CODE_FEATURES, RESULT_FEATURES, discover, load_boundary_file, read_run


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "agent_state_model" / "artifacts"


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def prepare(args) -> dict:
    import torch
    from .embeddings import HashEncoder, SentenceEncoder

    torch.set_num_threads(args.threads)
    override = load_boundary_file(args.boundaries)
    encoder = (SentenceEncoder(args.embedding_model, revision=args.embedding_revision,
                               local_files_only=not args.allow_download,
                               batch_size=args.embedding_batch_size, device=args.device)
               if args.embedding_model else HashEncoder(args.embedding_dim))
    samples, skipped, adapters = [], [], Counter()
    selected_runs = 0
    for root in discover(args.results_dir.resolve(), args.run):
        if args.limit_runs and selected_runs >= args.limit_runs:
            break
        try:
            trajectories = read_run(root, override)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            skipped.append({"run_id": root.name, "reason": str(exc)})
            continue
        if args.adapter and trajectories[0].metadata["adapter_kind"] not in args.adapter:
            continue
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
            samples.append(sample)
            adapters[trajectory.metadata["adapter_kind"]] += 1
        selected_runs += 1
        print(f"prepared {root.name}: {sum(len(t.texts) for t in trajectories)} observations", flush=True)
    if not samples:
        reasons = "; ".join(row["reason"] for row in skipped[:3])
        raise ValueError("No usable runs found" + (f": {reasons}" if reasons else ""))
    data = {"schema_version": 1, "embedding": encoder.config, "samples": samples,
            "code_features": override["code_features"] if override else CODE_FEATURES,
            "result_features": override["result_features"] if override else RESULT_FEATURES,
            "results_dir": str(args.results_dir.resolve()),
            "boundary_source": str(args.boundaries.resolve()) if override else "logged_change_and_validation_proxies",
            "skipped": skipped}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output)
    summary = {"schema_version": 1, "dataset": str(args.output), "runs": selected_runs,
               "trajectories": len(samples), "adapters": dict(adapters), "embedding": encoder.config,
               "observations": sum(len(s["x"]) for s in samples),
               "truncated_trajectories": sum(s["metadata"]["truncated"] for s in samples),
               "boundary_observed_components": {key: sum(int(s[key + "_mask"].sum()) for s in samples)
                                                   for key in ("c0", "r0", "cf", "rf")},
               "code_features": data["code_features"], "result_features": data["result_features"],
               "skipped": skipped, "note": "Hash embeddings are a lexical baseline; log-derived states are predictive abstractions."}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a shared agent-state estimator from saved harness results")
    commands = p.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Read saved results and cache frozen message embeddings")
    prep.add_argument("--results-dir", type=Path, default=ROOT / "results")
    prep.add_argument("--output", type=Path, default=ARTIFACTS / "dataset.pt")
    prep.add_argument("--run", action="append", help="Run-folder glob; repeat to select multiple patterns")
    prep.add_argument("--adapter", action="append", choices=("claude", "codex", "opencode"))
    prep.add_argument("--limit-runs", type=_positive)
    prep.add_argument("--max-exchanges", type=_positive, help="Explicit prefix limit; disables terminal targets for truncated runs")
    prep.add_argument("--boundaries", type=Path, help="Optional JSON with named numerical C0/R0/Cf/Rf vectors")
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
    visual = commands.add_parser("visualize", help="Plot shared PCA trajectories and prediction-error timelines")
    visual.add_argument("--states", type=Path, default=ARTIFACTS / "states.pt")
    visual.add_argument("--output", type=Path, default=ARTIFACTS / "trajectories.html",
                        help="Standalone .html or static .png, .svg, .pdf; also writes full coordinates and projection metadata")
    visual.add_argument("--run", action="append", dest="run_ids",
                        help="Exact exported run ID; repeat to select runs. Default: all exported runs")
    visual.add_argument("--max-points", type=_positive, default=512,
                        help="Display limit per run; PCA and CSV retain all states")
    visual.add_argument("--time-axis", choices=("observation", "progress"), default="observation")
    visual.add_argument("--results-dir", type=Path, default=ROOT / "results",
                        help="Results tree for local source-log links in HTML")
    visual.add_argument("--title", default="Agent-state trajectories")
    visual.add_argument("--dpi", type=_positive, default=160, help="Resolution of static raster output")
    visual.add_argument("--threads", type=_positive, default=1)
    commands.add_parser("smoke-test", help="Run the supplied draft's 78 synthetic architecture checks")
    return p


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(args)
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
                                      dpi=args.dpi, threads=args.threads)
        else:
            from .model import smoke_test
            smoke_test()
            return 0
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except ImportError as exc:
        p.exit(2, f"Missing optional dependency: {exc}. Install .[state-model] for model commands.\n")
    except (OSError, ValueError, RuntimeError) as exc:
        p.exit(2, f"agent-state-model: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
