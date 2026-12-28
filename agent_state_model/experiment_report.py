"""Read-only comparison of saved harness runs and optional frozen state trajectories."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median, quantiles
import tempfile
import time

from agent_harness.run_diagnostics import comparison_checks, comparison_rates
from agent_harness.terminal_summary import _atomic_write
from .data import discover, first_public_pass, read_json, recover_timeline
from .diagnostics import DiagnosticOptions


def _selection(args):
    """A schedule publishes a cumulative report only after a run has finished."""
    results = args.results_dir.resolve()
    if not results.is_dir():
        raise ValueError(f"Missing results directory {results}")
    if args.run:
        return [(root, {}) for root in discover(results, args.run)]
    if args.group:
        entries = []
        for path in results.glob("*/prompt-comparison.json"):
            if path.is_symlink() or path.parent.is_symlink():
                continue
            runs = read_json(path).get("runs") or []
            if runs and runs[-1].get("group") == args.group:
                entries.append(runs[-1])
        entries.sort(key=lambda r: (r["pair"], r["position"]))
    else:
        entries = read_json(args.comparison).get("runs")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Comparison must contain completed runs")
    selected = {}
    for row in entries:
        name = Path(row["run_dir"]).name
        root = results / name
        if not name or name == ".." or name in selected or root.is_symlink() or not root.is_dir():
            raise ValueError(f"Invalid, missing or duplicate run {name!r}")
        selected[name] = (root, row)
    return list(selected.values())


def _run(root, entry):
    path = root / "metadata.json"
    data = read_json(path)
    if not data.get("task_status") or data.get("status") in ("planned", "preparing_project", "running"):
        raise ValueError(f"Run {root.name} has not finished")
    if data.get("prompt_comparison") and "attempts" not in data:
        raise ValueError(f"Comparison run {root.name} is still in progress")
    comparison = data.get("prompt_comparison") or {}
    if entry and any(comparison.get(k) != entry.get(k) for k in ("group", "pair", "position", "variant", "initial_prompt_sha256")):
        raise ValueError(f"Comparison does not match {root.name}")
    attempts = data.get("attempts") or [data]
    timings = data.get("timings") or {}
    progress = [a["public_progress"] for a in attempts if a.get("public_progress")]
    checks = comparison_checks(data)
    for key, field in (("public", "validation"), ("private", "holdout_validation")):
        stage = data.get(field)
        if stage and key not in checks:
            checks[key] = {"status": stage.get("status", "not_run"), "failure_category": stage.get("failure_category")}
    row = {"run_id": root.name, "variant": comparison.get("variant") or data.get("run_name") or root.name,
           "pair": comparison.get("pair"), "model": data.get("model"),
           "prompt_sha256": comparison.get("initial_prompt_sha256") or data.get("prompt_sha256"),
           "archive_sha256": (data.get("project_setup") or {}).get("archive_sha256"),
           "status": data["task_status"], "timeout_scope": data.get("timeout_scope"),
           "duration_seconds": data.get("duration_seconds"), "agent_seconds": timings.get("agent_seconds"),
           "inference_seconds": timings.get("inference_seconds"),
           "inference_invocations": timings.get("inference_invocations"), "invocations": timings.get("invocations"),
           "tool_calls": (data.get("metrics") or {}).get("tool_calls"),
           "debug_cycles": sum(bool(a.get("debug_cycle")) for a in attempts),
           "protocol_errors": sum(bool(a.get("agent_protocol_error")) for a in attempts),
           "invocation_timeouts": sum(a.get("timeout_scope") == "invocation" for a in attempts),
           "first_public_pass_seconds": first_public_pass(data),
           "progress": progress, "checks": checks, "trajectories": []}
    # Preserve historical decisions. A verified replay is displayed separately.
    if "task_outcome_with_replay" in entry:
        if entry.get("original_run_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Replay does not match {root.name}")
        row["replay"] = {"outcome": entry["task_outcome_with_replay"], "checks": entry["checks"],
                         "original_failure_category": entry.get("original_failure_reclassified")}
        if row["replay"]["original_failure_category"] and "private" in checks:
            checks["private"]["failure_category"] = row["replay"]["original_failure_category"]
    return row


def _infer(checkpoint, roots, threads):
    """Reuse the prepare/export compatibility checks without publishing message fragments."""
    import torch
    from .cli import parser, prepare
    from .training import export_states
    from .visualization import load_trajectories
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    options = parser().parse_args(["prepare"])
    options.threads = threads
    options.results_dir = roots[0].parent
    agg = saved.get("aggregation") or {}
    options.aggregation = agg.get("mode", "identity")
    options.code_change_include, options.code_change_exclude = agg.get("include"), agg.get("exclude")
    message = saved["embedding"]
    options.embedding_model = message.get("model")
    options.embedding_revision = message.get("revision")
    options.embedding_dim = message["dimension"]
    code = saved.get("code_boundary") or {}
    options.code_boundary_source = code.get("source", "changes")
    options.code_initial_source = code.get("initial_source", "reference")
    options.result_boundary_source = (saved.get("result_boundary") or {}).get("source", "status")
    if "custom" in (options.code_boundary_source, options.result_boundary_source):
        raise ValueError("Use --states for checkpoints with custom boundaries")
    if options.code_boundary_source == "source-embedding":
        encoder = code["extractor"]["encoder"]
        options.code_embedding_model = encoder.get("model")
        options.code_embedding_revision = encoder.get("revision")
        options.code_embedding_dim = encoder["dimension"]
        options.code_chunk_tokens = encoder.get("requested_chunk_tokens", encoder["max_input_tokens"])
    dataset = prepare(options, report_roots=roots)
    with tempfile.TemporaryDirectory(prefix="agent-report-") as tmp:
        states = Path(tmp) / "states.pt"
        export_states(dataset, checkpoint, states, threads=threads)
        return load_trajectories(states)


def _trajectories(args, roots, runs):
    import torch
    from .comparison import trajectory_metrics
    from .visualization import fit_shared_pca, load_trajectories, render_trajectories
    torch.set_num_threads(args.threads)
    saved, rows = (_infer(args.checkpoint, roots, args.threads) if args.checkpoint
                   else load_trajectories(args.states))
    selected = {r["run_id"]: r for r in runs}
    rows = [r for r in rows if r.get("group_id", r["run_id"]) in selected]
    if not rows:
        raise ValueError("No selected run is present in the state export")
    if any(r["metadata"].get("aggregation") != rows[0]["metadata"].get("aggregation") for r in rows):
        raise ValueError("Trajectories require identical aggregation settings")
    pca = fit_shared_pca(rows)
    options = DiagnosticOptions.from_args(args)
    dashboards = args.diagnostics == "all" or (args.diagnostics == "auto" and importlib.util.find_spec("plotly") is not None)
    directory = args.output.with_suffix(".diagnostics")
    digest = hashlib.sha256(args.states.read_bytes()).hexdigest() if dashboards and args.states else None
    segments = Counter(r.get("group_id", r["run_id"]) for r in rows)
    for row in rows:
        run = selected[row.get("group_id", row["run_id"])]
        if args.states:
            recover_timeline(row, args.results_dir, saved.get("aggregation"), segmented=segments[run["run_id"]] > 1)
        distance = trajectory_metrics(row, "elapsed" if dashboards else "progress", options)
        xy = (row["h"].double() - pca["mean"]) @ pca["components"][:, :2]
        records = [{**v, "position": v["progress"]} for v in distance["records"]]
        summary = distance["summary"]
        path = {"id": row["run_id"], "truncated": bool(row["metadata"].get("truncated")),
                "observations": len(xy), "coordinates": xy.tolist(), "time_axis": "progress",
                "summary": {**summary, "maximum_position": records[summary["maximum_observation"]]["position"]},
                "records": records, "events": distance["events"], "stalls": distance["stalls"],
                "timing_source": distance["timing_source"]}
        if dashboards:
            key = hashlib.sha256(row["run_id"].encode()).hexdigest()[:16]
            output = directory / f"{key}.html"
            distance.update(run_ids=[row["run_id"]], truncated=[path["truncated"]])
            render_trajectories(saved, [row], pca, distance, output, states=args.states, states_digest=digest,
                                max_points=512, time_axis=distance["time_axis"], results_dir=args.results_dir,
                                title="Trajectory diagnostics", detailed=True)
            path["dashboard"] = output.relative_to(args.output.parent).as_posix()
        run["trajectories"].append(path)
    return {"checkpoint_sha256": saved["checkpoint_sha256"],
            "diagnostics": args.diagnostics != "none", "dashboards": dashboards,
            "aggregation": (saved.get("aggregation") or {}).get("mode"),
            "explained_variance_ratio": pca["explained_variance_ratio"][:2].tolist()}


def _distribution(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    q1, _, q3 = quantiles(values, n=4, method="inclusive") if len(values) > 1 else [None] * 3
    return {"n": len(values), "median": median(values), "q1": q1, "q3": q3}


def _summaries(runs):
    rates = comparison_rates(runs)
    for variant, group in rates.items():
        members = [row for row in runs if row["variant"] == variant]
        group["runs"] = len(members)
        group["outcomes"] = dict(Counter(row["status"] for row in members))
        group["failures"] = dict(Counter(check["failure_category"] for row in members
                                         for check in row["checks"].values() if check.get("failure_category")))
        group["statistics"] = {key: _distribution(row[key] for row in members)
                               for key in ("duration_seconds", "agent_seconds", "first_public_pass_seconds",
                                           "tool_calls", "debug_cycles", "protocol_errors", "invocation_timeouts")}
        group["statistics"]["inference_seconds"] = _distribution(
            r["inference_seconds"] for r in members
            if r["invocations"] and r["inference_invocations"] == r["invocations"])
        # Avoid counting a restarted session as a separate experiment.
        paths = [r["trajectories"][0] for r in members
                 if len(r["trajectories"]) == 1 and not r["trajectories"][0]["truncated"]]
        for key in ("path_efficiency", "total_path_length", "longest_stagnation_steps", "regression_steps",
                    "recurrence_count", "mean_velocity_per_second"):
            group["statistics"][key] = _distribution(p["summary"][key] for p in paths)
    return rates


def _publish_report(args, selection, done):
    from .report_html import render
    runs = [_run(root, entry) for root, entry in selection]
    state = state_error = None
    if runs and (args.states or args.checkpoint):
        try:
            state = _trajectories(args, [root for root, _ in selection], runs)
        except (OSError, ImportError, ValueError, RuntimeError, KeyError) as exc:
            if not args.watch_until:
                raise
            # A missing transcript must not prevent later runs from appearing.
            print(f"State analysis unavailable: {exc}", flush=True)
            state_error = "State analysis unavailable. See the report log for details."
            for run in runs:
                run["trajectories"] = []
    report = {"schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(),
              "group": args.group, "watching": not done, "states": state,
              "state_error": state_error,
              "runs": runs, "variants": _summaries(runs)}
    markup = render(report)
    _atomic_write(args.output.with_suffix(".json"), json.dumps(report, allow_nan=False, indent=2) + "\n")
    _atomic_write(args.output, markup)
    return state_error


def generate_report(args):
    if args.diagnostics == "all" and not (args.states or args.checkpoint):
        raise ValueError("Trajectory diagnostics require --states or --checkpoint")
    if args.output.suffix.lower() != ".html":
        raise ValueError("Report output must be an .html file")
    if args.watch_until and not args.group:
        raise ValueError("--watch-until requires --group")
    target = args.output.with_suffix(".json").resolve()
    if ((args.comparison and target == args.comparison.resolve()) or
            (target.name in ("metadata.json", "prompt-comparison.json") and target.is_relative_to(args.results_dir.resolve()))):
        raise ValueError("Choose an output name that preserves saved run metadata and comparison inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    while True:
        done = not args.watch_until or args.watch_until.is_file()
        selection = _selection(args)
        if not selection and not args.watch_until:
            raise ValueError("No matching completed runs")
        signature = (done, tuple(root.name for root, _ in selection))
        if signature != previous:
            if args.watch_until and selection and (args.states or args.checkpoint):
                # Do not mix modules cached at watcher startup with new modules
                # imported hours later. Each update gets one fresh interpreter.
                from concurrent.futures import ProcessPoolExecutor
                from multiprocessing import get_context
                with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
                    error = worker.submit(_publish_report, args, selection, done).result()
            else:
                error = _publish_report(args, selection, done)
            previous = signature
            if args.watch_until:
                print(f"Published {len(selection)} completed runs to {args.output}", flush=True)
        if done:
            return {"runs": len(selection), "output": str(args.output), **({"state_error": error} if error else {})}
        time.sleep(60)
