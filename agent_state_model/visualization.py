"""Shared PCA views of exported states, with observation/error provenance.

Distances remain defined in the original latent space. Rendering never fits an
independent coordinate system for each run and never needs to retrain the model.
"""
from __future__ import annotations

import colorsys
import csv
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

import torch


def load_trajectories(path: Path, run_ids: list[str] | None = None) -> tuple[dict, list[dict]]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Expected a schema_version=1 exported states file")
    if not isinstance(data.get("checkpoint_sha256"), str) or not data["checkpoint_sha256"]:
        raise ValueError("The states export must identify its frozen checkpoint")
    rows = data.get("trajectories")
    if not isinstance(rows, list) or not rows:
        raise ValueError("The states file contains no trajectories; run export first")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("run_id"), str):
            raise ValueError("Every trajectory must have a string run_id")
        if row["run_id"] in by_id:
            raise ValueError(f"Duplicate trajectory ID: {row['run_id']}")
        by_id[row["run_id"]] = row
    selected = list(dict.fromkeys(run_ids)) if run_ids else list(by_id)
    missing = [run_id for run_id in selected if run_id not in by_id]
    if missing:
        raise ValueError("Run IDs absent from the states file: " + ", ".join(missing))
    checked, dimension = [], None
    for run_id in selected:
        row = by_id[run_id]
        h = row.get("h")
        if (not isinstance(h, torch.Tensor) or h.ndim != 2 or min(h.shape) < 1
                or not h.is_floating_point() or not torch.isfinite(h).all()):
            raise ValueError(f"{run_id}: hidden states must be a nonempty finite floating-point matrix")
        if dimension is not None and h.shape[1] != dimension:
            raise ValueError("All selected trajectories must have the same hidden dimension")
        dimension = h.shape[1]
        error = row.get("prediction_error")
        if error is not None and (not isinstance(error, torch.Tensor) or error.ndim != 1
                                  or len(error) != len(h) - 1 or not torch.isfinite(error).all()
                                  or torch.any(error < 0)):
            raise ValueError(f"{run_id}: prediction_error must have one nonnegative finite value per observation after m0")
        provenance = row.get("provenance", [{} for _ in range(len(h))])
        if not isinstance(provenance, list) or len(provenance) != len(h) or not all(isinstance(p, dict) for p in provenance):
            raise ValueError(f"{run_id}: provenance must align with the hidden-state sequence")
        checked.append({**row, "h": h.detach().cpu(),
                        "prediction_error": error.detach().cpu() if error is not None else None,
                        "provenance": provenance,
                        "metadata": row.get("metadata") if isinstance(row.get("metadata"), dict) else {}})
    return data, checked


def fit_shared_pca(rows: list[dict]) -> dict:
    """Fit unwhitened PCA to ALL selected states using a double-precision covariance.

    The two-pass calculation avoids concatenating potentially long trajectories.
    Each state has equal weight, so longer trajectories contribute more samples.
    Missing components for low-rank/low-dimensional inputs are zero-filled.
    """
    if not rows:
        raise ValueError("PCA requires at least one trajectory")
    dimension = rows[0]["h"].shape[1]
    count = sum(len(row["h"]) for row in rows)
    mean = sum((row["h"].double().sum(0) for row in rows), torch.zeros(dimension, dtype=torch.float64)) / count
    covariance = torch.zeros(dimension, dimension, dtype=torch.float64)
    for row in rows:
        centered = row["h"].double() - mean
        covariance += centered.T @ centered
    covariance /= max(1, count - 1)
    values, vectors = torch.linalg.eigh(covariance)
    order = torch.argsort(values, descending=True)
    values = values[order].clamp_min(0.)
    vectors = vectors[:, order]
    # Eigenvector signs are arbitrary; fix them to make reruns reproducible.
    for column in range(vectors.shape[1]):
        pivot = vectors[:, column].abs().argmax()
        if vectors[pivot, column] < 0:
            vectors[:, column] *= -1
    components = torch.zeros(dimension, 3, dtype=torch.float64)
    ratios = torch.zeros(3, dtype=torch.float64)
    k = min(3, dimension)
    components[:, :k] = vectors[:, :k]
    total = values.sum()
    if total > 0:
        ratios[:k] = values[:k] / total
    tolerance = float(values[0]) * max(1, dimension) * torch.finfo(torch.float64).eps
    return {"mean": mean, "components": components, "explained_variance_ratio": ratios,
            "fit_observations": count, "hidden_dim": dimension,
            "effective_components": min(3, int((values > tolerance).sum()))}


def display_indices(length: int, maximum: int, error: torch.Tensor | None = None) -> list[int]:
    """Retain endpoints, uniform anchors, and bucket maxima of prediction MSE."""
    if maximum < 2:
        raise ValueError("--max-points must be at least 2 to retain both endpoints")
    if length <= maximum:
        return list(range(length))
    anchors = maximum if error is None else max(2, maximum // 2)
    indices = set(torch.linspace(0, length - 1, anchors).round().long().tolist())
    slots = maximum - len(indices)
    if error is not None:
        for bucket in range(slots):
            start, stop = bucket * len(error) // slots, (bucket + 1) * len(error) // slots
            if stop > start:
                # Error j predicts observation j+1; the prompt has no prediction.
                indices.add(start + int(error[start:stop].argmax()) + 1)
    return sorted(indices)


def _point(row: dict, coordinates: torch.Tensor, index: int, time_axis: str) -> dict:
    reference = row["provenance"][index]
    error = row["prediction_error"]
    progress = index / max(1, len(coordinates) - 1)
    return {"observation": index, "progress": progress,
            "timeline_x": progress if time_axis == "progress" else index,
            "coordinates": coordinates[index].tolist(),
            "prediction_mse": float(error[index - 1]) if error is not None and index else None,
            "role": str(reference.get("role", "unknown")),
            "source": str(reference.get("source", "")),
            "line": reference.get("line") if isinstance(reference.get("line"), int) else None,
            "additional_lines": [v for v in reference.get("additional_lines", []) if isinstance(v, int)]}


def _source_href(results: Path, group: str, source: str, output: Path) -> str | None:
    """Link only existing files within the chosen results tree, using relative URLs."""
    relative = Path(group) / source
    if Path(group).is_absolute() or Path(source).is_absolute() or ".." in relative.parts:
        return None
    target = (results / relative).resolve()
    if not target.is_relative_to(results.resolve()) or not target.is_file():
        return None
    return quote(os.path.relpath(target, output.parent.resolve()), safe="/")


def _color(run_id: str) -> str:
    hue = int(hashlib.sha256(run_id.encode()).hexdigest()[:8], 16) / (2**32)
    rgb = colorsys.hsv_to_rgb(hue, .72, .76)
    return "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)


def _label(index: int, row: dict) -> str:
    return f"{index + 1}: {row['metadata'].get('adapter_kind', 'run')} | {row['run_id'][:17]}"


def _project(rows, pca, maximum, time_axis, results, output):
    projected = []
    for index, row in enumerate(rows):
        coordinates = (row["h"].double() - pca["mean"]) @ pca["components"]
        indices = display_indices(len(coordinates), maximum, row["prediction_error"])
        points = [_point(row, coordinates, i, time_axis) for i in indices]
        for point in points:
            point["source_href"] = _source_href(results, row.get("group_id", row["run_id"]), point["source"], output)
        projected.append({"run_id": row["run_id"], "label": _label(index, row),
                          "color": _color(row["run_id"]), "metadata": row["metadata"],
                          "observations": len(coordinates), "points": points,
                          "coordinates": coordinates})
    return projected


def _safe_json(value) -> str:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False)
            .replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


_CLICK_SCRIPT = """
const graph = document.getElementById('trajectory-plot');
const data = JSON.parse(document.getElementById('trajectory-data').textContent);
graph.on('plotly_click', function(event) {
  const key = event.points[0].customdata;
  if (!key || key.length !== 2) return;
  const run = data.runs[key[0]], point = run.points[key[1]];
  const details = document.getElementById('point-details');
  details.replaceChildren();
  function field(name, value) {
    const item = document.createElement('div');
    const label = document.createElement('strong');
    label.textContent = name + ': ';
    item.append(label, document.createTextNode(String(value)));
    details.append(item);
  }
  field('Run', run.run_id);
  field('Observation', point.observation);
  field('Role', point.role);
  field('Prediction MSE', point.prediction_mse === null ? 'unavailable (m0 or no error export)' : point.prediction_mse.toPrecision(6));
  field('Source', point.source || 'not recorded');
  field('Line', point.line === null ? 'not recorded' : point.line);
  if (point.additional_lines.length) field('Additional lines', point.additional_lines.join(', '));
  if (run.metadata.truncated) field('Coverage', 'Exported prefix; last state is not the experiment endpoint');
  if (point.source_href) {
    const link = document.createElement('a');
    link.href = point.source_href;
    link.target = '_blank'; link.rel = 'noopener noreferrer';
    link.textContent = 'Open source log (line number shown above)';
    details.append(link);
  }
  const xyz = point.coordinates;
  const base = {customdata: [[key]], x: [[xyz[0]]], y: [[xyz[1]]]};
  Plotly.restyle(graph, base, [data.highlights[0]]);
  Plotly.restyle(graph, {...base, z: [[xyz[2]]]}, [data.highlights[1]]);
  Plotly.restyle(graph, {
    x: [point.prediction_mse === null ? [] : [point.timeline_x]],
    y: [point.prediction_mse === null ? [] : [point.prediction_mse]],
    customdata: [[key]]
  }, [data.highlights[2]]);
});
"""


def _render_html(projected, pca, manifest, output, title, time_axis):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ValueError("HTML visualization needs Plotly. Install .[state-model-visualization].") from exc
    labels = [f"PC{i + 1} ({float(v):.1%})" for i, v in enumerate(pca["explained_variance_ratio"])]
    fig = make_subplots(rows=2, cols=2, specs=[[{"type": "xy"}, {"type": "scene"}],
                                             [{"type": "xy", "colspan": 2}, None]],
                        row_heights=[.64, .36], vertical_spacing=.15,
                        subplot_titles=("Shared PCA · 2D", "Shared PCA · 3D", "Next-observation prediction error"))
    public_runs = []
    for ri, row in enumerate(projected):
        points = row["points"]
        coordinates = [p["coordinates"] for p in points]
        x, y, z = zip(*coordinates)
        custom = [[ri, pi] for pi in range(len(points))]
        hover = [html.escape(f"{row['run_id']} | observation {p['observation']} | {p['role']}")
                 for p in points]
        options = dict(name=html.escape(row["label"]), legendgroup=str(ri), mode="lines+markers",
                       line={"color": row["color"], "width": 1.5},
                       marker={"color": row["color"], "size": 3}, customdata=custom,
                       text=hover, hovertemplate="%{text}<extra></extra>")
        fig.add_trace(go.Scatter(x=x, y=y, showlegend=True, **options), row=1, col=1)
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, showlegend=False, **options), row=1, col=2)
        for pi, symbol in ((0, "circle-open"), (len(points) - 1, "diamond")):
            marker = dict(color=row["color"], size=9, symbol=symbol, line={"width": 2})
            kwargs = dict(mode="markers", marker=marker, name=html.escape(row["label"]),
                          legendgroup=str(ri), showlegend=False, customdata=[custom[pi]],
                          text=[hover[pi]], hovertemplate="%{text}<extra></extra>")
            fig.add_trace(go.Scatter(x=[x[pi]], y=[y[pi]], **kwargs), row=1, col=1)
            fig.add_trace(go.Scatter3d(x=[x[pi]], y=[y[pi]], z=[z[pi]], **kwargs), row=1, col=2)
        available = [i for i, p in enumerate(points) if p["prediction_mse"] is not None]
        if available:
            fig.add_trace(go.Scatter(x=[points[i]["timeline_x"] for i in available],
                                    y=[points[i]["prediction_mse"] for i in available],
                                    customdata=[custom[i] for i in available],
                                    text=[hover[i] for i in available],
                                    name=html.escape(row["label"]), legendgroup=str(ri), showlegend=False,
                                    mode="lines+markers", line={"color": row["color"], "width": 1.2},
                                    marker={"color": row["color"], "size": 3},
                                    hovertemplate="%{text}<br>MSE=%{y:.6g}<extra></extra>"), row=2, col=1)
        public_runs.append({k: v for k, v in row.items() if k != "coordinates"})
    highlights = []
    marker = dict(color="#111827", size=13, symbol="circle-open", line={"width": 3})
    highlights.append(len(fig.data))
    fig.add_trace(go.Scatter(x=[], y=[], mode="markers", marker=marker, showlegend=False,
                            hoverinfo="skip"), row=1, col=1)
    highlights.append(len(fig.data))
    fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="markers", marker=marker, showlegend=False,
                              hoverinfo="skip"), row=1, col=2)
    highlights.append(len(fig.data))
    fig.add_trace(go.Scatter(x=[], y=[], mode="markers", marker=marker, showlegend=False,
                            hoverinfo="skip"), row=2, col=1)
    fig.update_layout(template="plotly_white", height=1000, margin=dict(l=70, r=40, t=65, b=70),
                      hovermode="closest", uirevision="shared-pca",
                      legend=dict(groupclick="togglegroup", font={"size": 10}),
                      scene=dict(xaxis_title=labels[0], yaxis_title=labels[1], zaxis_title=labels[2], aspectmode="data"))
    fig.update_xaxes(title_text=labels[0], row=1, col=1)
    fig.update_yaxes(title_text=labels[1], scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(title_text="Relative trajectory progress" if time_axis == "progress" else "Original observation index", row=2, col=1)
    fig.update_yaxes(title_text="Prediction MSE (embedding space)", rangemode="tozero", row=2, col=1)
    payload = {"runs": public_runs, "highlights": highlights}
    fragment = fig.to_html(full_html=False, include_plotlyjs=True, div_id="trajectory-plot",
                           post_script=_CLICK_SCRIPT,
                           config={"responsive": True, "displaylogo": False,
                                   "toImageButtonOptions": {"format": "png", "filename": output.stem}})
    summary = (f"{len(projected)} trajectories · {manifest['fit_observations']:,} states used for PCA · "
               f"{sum(len(r['points']) for r in projected):,} displayed points · "
               f"PC1–3 explain {sum(manifest['explained_variance_ratio']):.1%} of state variance")
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{font:15px/1.5 system-ui,sans-serif;margin:24px;color:#172033;background:#fff}}
h1{{font-size:26px;margin-bottom:6px}}p{{max-width:1100px}}.muted{{color:#526078}}
#point-details{{padding:16px;background:#f1f5f9;border-radius:8px;overflow-wrap:anywhere;min-height:48px}}
a{{color:#1557b0}}.links a{{margin-right:20px}}
</style></head><body><h1>{html.escape(title)}</h1><p class="muted">{html.escape(summary)}</p>
<p>Open circle: first exported state. Filled diamond: last exported state. Click a legend entry to toggle a run across all views;
double-click to isolate it. Click a plotted observation to inspect its source and highlight it across the views.</p>
<p class="muted">Display sampling keeps uniform anchors and prediction-error peaks. Lines may skip observations.
PCA uses every selected state; longer trajectories contribute more states. The prompt has no next-observation prediction error.
Distances and semantic claims must be evaluated in the original hidden space.</p>
<div class="links"><a href="{quote(output.with_suffix('.csv').name)}">All projected observations (CSV)</a>
<a href="{quote(output.with_suffix('.json').name)}">Projection and checkpoint metadata (JSON)</a></div>
<script id="trajectory-data" type="application/json">{_safe_json(payload)}</script>
{fragment}
<h2>Selected observation</h2><div id="point-details">Click an observation in any view.</div>
<p class="muted">Checkpoint: {html.escape(str(manifest['checkpoint_sha256']))}. Source links open local logs;
the line number identifies the corresponding record. Truncated trajectories end at the exported prefix.</p>
</body></html>"""
    output.write_text(body, encoding="utf-8")


def _render_static(projected, pca, manifest, output, title, time_axis, dpi):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError("Static visualization needs Matplotlib. Install .[state-model-visualization].") from exc
    labels = [f"PC{i + 1} ({float(v):.1%})" for i, v in enumerate(pca["explained_variance_ratio"])]
    with plt.rc_context({"text.usetex": False, "text.parse_math": False}):
        fig = plt.figure(figsize=(16, 10))
        grid = fig.add_gridspec(2, 2, height_ratios=[1.4, 1])
        xy, xyz, timeline = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1], projection="3d"), fig.add_subplot(grid[1, :])
        handles = []
        for row in projected:
            points = row["points"]
            coords = torch.tensor([p["coordinates"] for p in points]).numpy()
            line, = xy.plot(coords[:, 0], coords[:, 1], color=row["color"], linewidth=.9, alpha=.8,
                            label=row["label"])
            handles.append(line)
            xyz.plot(coords[:, 0], coords[:, 1], coords[:, 2], color=row["color"], linewidth=.9, alpha=.8)
            for index, marker, fill in ((0, "o", "white"), (-1, "D", row["color"])):
                xy.scatter(coords[index, 0], coords[index, 1], marker=marker, s=42,
                           facecolor=fill, edgecolor=row["color"], zorder=4)
                xyz.scatter(*coords[index], marker=marker, s=30, facecolor=fill, edgecolor=row["color"])
            present = [p for p in points if p["prediction_mse"] is not None]
            if present:
                timeline.plot([p["timeline_x"] for p in present], [p["prediction_mse"] for p in present],
                              color=row["color"], linewidth=.9, alpha=.85)
        xy.set(title="Shared PCA · 2D", xlabel=labels[0], ylabel=labels[1], aspect="equal")
        xyz.set(title="Shared PCA · 3D", xlabel=labels[0], ylabel=labels[1], zlabel=labels[2])
        timeline.set(title="Next-observation prediction error", ylabel="Prediction MSE (embedding space)",
                     xlabel="Relative trajectory progress" if time_axis == "progress" else "Original observation index")
        timeline.set_ylim(bottom=0)
        xy.grid(alpha=.2)
        timeline.grid(alpha=.2)
        fig.suptitle(title, fontsize=17, x=.42)
        fig.text(.06, .92, f"{len(projected)} trajectories | {manifest['fit_observations']:,} PCA fit states | "
                 f"PC1–3 variance: {sum(manifest['explained_variance_ratio']):.1%}", fontsize=10)
        fig.text(.06, .02, "Open circle: first exported state. Filled diamond: last exported state. "
                 "Display uses anchors + error peaks; CSV retains every observation.\n"
                 "PCA is a projection of one learned latent space; 2D/3D distances do not establish semantic equivalence.", fontsize=8)
        fig.subplots_adjust(left=.07, right=.77, bottom=.1, top=.87, hspace=.35, wspace=.35)
        limit = min(len(handles), 60)
        fig.legend(handles[:limit], [r["label"] for r in projected[:limit]], bbox_to_anchor=(.79, .9),
                   loc="upper left", fontsize=7, frameon=False)
        if limit < len(handles):
            fig.text(.79, .025, f"Legend: first {limit}/{len(handles)} runs. Use --run to focus.", fontsize=8)
        try:
            fig.savefig(output, dpi=dpi, bbox_inches="tight")
        finally:
            plt.close(fig)


def _write_coordinates(path, rows, projected, time_axis):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run_id", "adapter", "model", "observation", "progress", "pc1", "pc2", "pc3",
                         "prediction_mse", "role", "source", "line", "additional_lines", "truncated"])
        for row, projection in zip(rows, projected):
            for index in range(len(row["h"])):
                point = _point(row, projection["coordinates"], index, time_axis)
                writer.writerow([row["run_id"], row["metadata"].get("adapter_kind", ""),
                                 row["metadata"].get("model", ""), index, point["progress"],
                                 *point["coordinates"], point["prediction_mse"], point["role"],
                                 point["source"], point["line"], json.dumps(point["additional_lines"]),
                                 bool(row["metadata"].get("truncated", False))])


def visualize_states(states: Path, output: Path, *, run_ids: list[str] | None = None,
                     max_points=512, time_axis="observation", results_dir: Path | None = None,
                     title="Agent-state trajectories", dpi=160, threads=1) -> dict:
    if max_points < 2 or dpi < 1 or threads < 1:
        raise ValueError("max-points must be at least 2; dpi and threads must be positive")
    if time_axis not in {"observation", "progress"}:
        raise ValueError("time-axis must be observation or progress")
    if output.suffix.lower() not in {".html", ".png", ".svg", ".pdf"}:
        raise ValueError("Visualization output must end in .html, .png, .svg or .pdf")
    torch.set_num_threads(threads)
    data, rows = load_trajectories(states, run_ids)
    pca = fit_shared_pca(rows)
    output = output.resolve()
    results = results_dir or Path(__file__).resolve().parent.parent / "results"
    projected = _project(rows, pca, max_points, time_axis, results, output)
    manifest = {"schema_version": 1, "method": "joint_unwhitened_pca",
                "checkpoint_sha256": data.get("checkpoint_sha256", "unknown"),
                "states_file": str(states.resolve()), "states_sha256": hashlib.sha256(states.read_bytes()).hexdigest(),
                "fit_observations": pca["fit_observations"], "hidden_dim": pca["hidden_dim"],
                "effective_components": pca["effective_components"],
                "mean": pca["mean"].tolist(), "components": pca["components"].T.tolist(),
                "explained_variance_ratio": pca["explained_variance_ratio"].tolist(),
                "fit_weighting": "equal per observation across all selected runs",
                "display_sampling": "uniform anchors plus bucket maxima of prediction MSE; endpoints retained",
                "max_display_points_per_run": max_points, "time_axis": time_axis,
                "runs": [{"run_id": r["run_id"], "observations": r["observations"],
                          "displayed_observations": len(r["points"]), "color": r["color"],
                          "truncated": bool(r["metadata"].get("truncated", False))} for r in projected],
                "note": "Projected distances do not establish original latent-space distances, true agent-state divergence, or goal equivalence."}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".html":
        _render_html(projected, pca, manifest, output, title, time_axis)
    else:
        _render_static(projected, pca, manifest, output, title, time_axis, dpi)
    _write_coordinates(output.with_suffix(".csv"), rows, projected, time_axis)
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"output": str(output), "coordinates": str(output.with_suffix('.csv')),
            "projection": str(output.with_suffix('.json')), "trajectories": len(rows),
            "observations": pca["fit_observations"],
            "displayed_observations": sum(len(r["points"]) for r in projected),
            "explained_variance_ratio": manifest["explained_variance_ratio"]}
