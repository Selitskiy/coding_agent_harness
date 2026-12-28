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

from .comparison import distance_series, trajectory_metrics
from .diagnostics import DiagnosticOptions
from .data import recover_timeline
from . import dashboard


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
    position = progress if time_axis == "progress" else index
    if time_axis == "elapsed":
        position = reference["timestamp"] - row["provenance"][0]["timestamp"]
    return {"observation": index, "progress": progress, "timeline_x": position,
            "coordinates": coordinates[index].tolist(),
            "prediction_mse": float(error[index - 1]) if error is not None and index else None,
            "role": str(reference.get("role", "unknown")),
            "source": str(reference.get("source", "")),
            "line": reference.get("line") if isinstance(reference.get("line"), int) else None,
            "additional_lines": [v for v in reference.get("additional_lines", []) if isinstance(v, int)],
            "aggregation": reference.get("aggregation", ""), "end_reason": reference.get("end_reason", ""),
            "member_count": len(reference.get("members", [])),
            "code_changes": reference.get("code_changes", [])}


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


def _distance_points(rows, projected, distance, time_axis, results, output):
    """Keep source data for aligned states even when PCA display omits them."""
    for side, row, projection in zip(("a", "b"), rows, projected):
        if distance["alignment"] == "final":
            needed = set(range(len(row["h"])))
        else:
            projection["label"] = side.upper() + ": " + projection["label"].partition(": ")[2]
            needed = {r[side + suffix] for r in distance["records"] for suffix in ("_lower", "_upper")}
        present = {p["observation"] for p in projection["points"]}
        hrefs = {p["source"]: p["source_href"] for p in projection["points"]}
        extra = {}
        for index in sorted(needed - present):
            point = _point(row, projection["coordinates"], index, time_axis)
            source = point["source"]
            if source not in hrefs:
                hrefs[source] = _source_href(results, row.get("group_id", row["run_id"]), source, output)
            point["source_href"] = hrefs[source]
            extra[str(index)] = point
        projection["extra_points"] = extra


def _member_links(row, projection, results, output):
    # Include source locations and tool names, never raw arguments or message text.
    hrefs = {}
    for point in [*projection["points"], *projection["extra_points"].values()]:
        point["members"] = []
        for member in row["provenance"][point["observation"]].get("members", []):
            source = str(member.get("source", ""))
            if source not in hrefs:
                hrefs[source] = _source_href(results, row.get("group_id", row["run_id"]), source, output)
            point["members"].append(dict(source=source, href=hrefs[source], line=member.get("line"),
                                         role=member.get("role"), tools=[str(t["tool"]) for t in
                                         member.get("tools", []) if t.get("tool")]))


def _distance_payload(distance):
    if distance is None:
        return None
    value = {k: v for k, v in distance.items() if k != "heatmap"}
    if "heatmap" in distance:
        heatmap = distance["heatmap"]
        value["heatmap"] = {"a_indices": heatmap["a_indices"], "b_indices": heatmap["b_indices"],
                            "costs": heatmap["costs"].tolist()}
    return value


_CLICK_SCRIPT = """
const graph = document.getElementById('trajectory-plot');
const data = JSON.parse(document.getElementById('trajectory-data').textContent);
const details = document.getElementById('point-details');
const distance = data.distance;
const pairLookup = new Map(), byA = new Map(), byB = new Map();
if (distance && distance.alignment === 'dtw') distance.records.forEach((r, k) => {
  pairLookup.set(r.a_lower + ',' + r.b_lower, k);
  for (const [lookup, index] of [[byA, r.a_lower], [byB, r.b_lower]]) {
    if (!lookup.has(index)) lookup.set(index, []);
    lookup.get(index).push(k);
  }
});
function field(name, value) {
  const item = document.createElement('div'), label = document.createElement('strong');
  label.textContent = name + ': ';
  item.append(label, document.createTextNode(String(value)));
  details.append(item);
}
function state(ri, index) {
  return data.runs[ri].points.find(p => p.observation === index) || (data.runs[ri].extra_points || {})[index];
}
function describe(ri, point) {
  const run = data.runs[ri];
  field('Run', run.run_id);
  field('Observation', point.observation);
  field('Role', point.role);
  if (point.aggregation) {
    field('Aggregation', point.aggregation);
    field('Fragment end', point.end_reason);
    field('Source records', point.member_count);
  }
  for (const change of point.code_changes) {
    field('Code change (' + change.confidence + ')', change.paths.join(', '));
    field('Edit result', change.result.source + ':' + change.result.line);
  }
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
  if (point.members && point.members.length) {
    const list = document.createElement('details'), title = document.createElement('summary');
    title.textContent = 'Messages and tool calls (' + point.members.length + ')';
    list.append(title);
    for (const m of point.members) {
      const item = document.createElement(m.href ? 'a' : 'div');
      if (m.href) {
        item.href = m.href + '#L' + encodeURIComponent(m.line);
        item.target = '_blank'; item.rel = 'noopener noreferrer';
      }
      item.textContent = m.role + ' ' + m.tools.join(', ') + ' · ' + m.source + ':' + m.line;
      list.append(item);
    }
    details.append(list);
  }
}
function location(record, side, ri) {
  const lower = state(ri, record[side + '_lower']), upper = state(ri, record[side + '_upper']);
  const weight = record[side + '_weight'];
  if (lower.observation === upper.observation) return {ri, point: lower, interpolated: false};
  return {ri, interpolated: true, lower, upper, weight,
    point: {coordinates: lower.coordinates.map((v, i) => v * (1 - weight) + upper.coordinates[i] * weight)}};
}
function describeLocation(loc) {
  if (!loc.interpolated) return describe(loc.ri, loc.point);
  field('Interpolated location', data.runs[loc.ri].run_id + ': between observations ' +
    loc.lower.observation + ' and ' + loc.upper.observation + '; upper weight=' + loc.weight.toPrecision(5));
  describe(loc.ri, loc.lower);
  describe(loc.ri, loc.upper);
}
function highlight(locations, positions=[], cells=[]) {
  const coords = locations.map(p => p.point.coordinates);
  const base = {x: [coords.map(p => p[0])], y: [coords.map(p => p[1])]};
  Plotly.restyle(graph, base, [data.highlights[0]]);
  Plotly.restyle(graph, {...base, z: [coords.map(p => p[2])]}, [data.highlights[1]]);
  const observed = locations.filter(p => !p.interpolated && p.point.prediction_mse !== null);
  Plotly.restyle(graph, {x: [observed.map(p => p.point.timeline_x)],
    y: [observed.map(p => p.point.prediction_mse)]}, [data.highlights[2]]);
  if (distance) Plotly.restyle(graph, {x: [positions.map(k => distance.records[k].position)],
    y: [positions.map(k => distance.records[k].distance)]}, [data.highlights[3]]);
  if (distance && distance.heatmap) Plotly.restyle(graph,
    {x: [cells.map(p => p[1])], y: [cells.map(p => p[0])]}, [data.highlights[4]]);
  if (graph.showDiagnostics) graph.showDiagnostics(positions);
}
function selectRecord(k) {
  const r = distance.records[k];
  details.replaceChildren();
  if (distance.alignment === 'final') {
    const point = state(0, r.observation);
    field('Distance to final exported state', r.distance.toPrecision(7));
    if (r.elapsed_seconds != null) field('Elapsed seconds', r.elapsed_seconds.toFixed(3));
    if (r.cumulative_efficiency != null) field('Cumulative efficiency', (r.cumulative_efficiency*100).toFixed(2)+'%');
    if (r.step_length != null) field('Step length', r.step_length.toPrecision(5));
    if (r.velocity_per_second != null) field('Speed per second', r.velocity_per_second.toPrecision(5));
    if (r.regression > 0) field('Distance increase', r.regression.toPrecision(5));
    field('Steps since best distance', r.stagnation_steps);
    if (r.stagnation_seconds != null) field('Seconds since best distance', r.stagnation_seconds.toFixed(3));
    if (r.recurrence_observation != null) field('Returned near observation', r.recurrence_observation);
    field('Reference observation', distance.reference_observation);
    describe(0, point);
    return highlight([{ri: 0, point}], [k]);
  }
  field('Alignment', distance.alignment);
  field('Alignment position', r.position);
  field('Euclidean distance (original hidden space)', r.distance.toPrecision(7));
  const locations = [location(r, 'a', 0), location(r, 'b', 1)];
  locations.forEach(describeLocation);
  highlight(locations, [k], distance.heatmap ? [[r.a_lower, r.b_lower]] : []);
}
graph.on('plotly_click', function(event) {
  const clicked = event.points[0], key = clicked.customdata;
  if (clicked.data && clicked.data.meta === 'distance_heatmap') {
    const i = Number(clicked.y), j = Number(clicked.x), k = pairLookup.get(i + ',' + j);
    if (k !== undefined) return selectRecord(k);
    details.replaceChildren();
    field('Alignment', 'Pair outside the chosen DTW path');
    field('Euclidean distance (original hidden space)', clicked.z);
    const locations = [{ri: 0, point: state(0, i)}, {ri: 1, point: state(1, j)}];
    locations.forEach(describeLocation);
    return highlight(locations, [], [[i, j]]);
  }
  if (!key || key.length !== 2) return;
  if (key[0] === 'event') return graph.showEvent(key[1]);
  if (key[0] === 'distance') return selectRecord(key[1]);
  const ri = key[0], point = data.runs[ri].points[key[1]];
  if (distance && distance.alignment === 'final') return selectRecord(point.observation);
  details.replaceChildren();
  describe(ri, point);
  const locations = [{ri, point}], cells = [];
  let positions = [];
  if (distance && distance.alignment === 'dtw') {
    positions = (ri === 0 ? byA : byB).get(point.observation) || [];
    field('DTW matches', positions.length ? positions.length : 'not sampled for DTW');
    const other = new Set();
    for (const k of positions) {
      const r = distance.records[k];
      cells.push([r.a_lower, r.b_lower]);
      other.add(ri === 0 ? r.b_lower : r.a_lower);
    }
    for (const index of other) {
      const match = {ri: 1 - ri, point: state(1 - ri, index)};
      locations.push(match);
      describeLocation(match);
    }
  } else if (distance && distance.alignment === 'index' && point.observation < distance.records.length) {
    return selectRecord(point.observation);
  }
  highlight(locations, positions, cells);
});
"""


def _distance_hover(record):
    if "observation" in record:
        return f"Observation {record['observation']}"
    def label(side):
        lower, upper, weight = (record[side + s] for s in ("_lower", "_upper", "_weight"))
        return str(lower) if lower == upper else f"interpolated {lower}–{upper}, upper weight {weight:.4g}"
    return f"A: {label('a')} | B: {label('b')}"


def _distance_title(distance):
    if distance["alignment"] == "final":
        return ("Distance to final exported state · truncated prefix" if distance["truncated"][0]
                else "Distance to final state · original hidden space")
    return "Distance between trajectories · original hidden space"


def _distance_summary(distance):
    if distance is None:
        return ""
    s = distance["summary"]
    if distance["alignment"] == "final":
        efficiency = "undefined (zero path length)" if s["path_efficiency"] is None else f"{s['path_efficiency']:.2%}"
        return (f"Euclidean distance in {distance['hidden_dim']} hidden dimensions · "
                f"initial {s['initial_distance']:.5g} · mean {s['mean_distance']:.5g} · "
                f"maximum {s['maximum_distance']:.5g} at observation {s['maximum_observation']} · "
                f"path length {s['total_path_length']:.5g} · path efficiency {efficiency}")
    text = (f"{distance['alignment']} alignment · Euclidean distance in {distance['hidden_dim']} hidden dimensions · "
            f"initial {s['initial_state_euclidean']:.5g} · final {s['final_state_euclidean']:.5g} · "
            f"curve mean {s['mean_distance']:.5g} · maximum {s['maximum_distance']:.5g} "
            f"at {s['maximum_position']:.5g}")
    if "heatmap" in distance:
        text += (f" · DTW inputs {distance['aligned_lengths'][0]}/{distance['original_lengths'][0]} A, "
                 f"{distance['aligned_lengths'][1]}/{distance['original_lengths'][1]} B states")
    return text


def _final_markers(distance):
    """Large open markers keep coincident extrema and endpoints distinguishable."""
    return [(distance["summary"]["maximum_observation"], "Maximum", "triangle-up-open", "^", "#b45309", 16),
            (0, "Start", "circle-open", "o", "#5931a3", 11),
            (distance["reference_observation"], "End", "diamond", "D", "#5931a3", 7)]


def _plotly_distance(fig, distance, go, detailed=False):
    records = distance["records"]
    custom = [["distance", k] for k in range(len(records))]
    final = distance["alignment"] == "final"
    fig.add_trace(go.Scatter(x=[r["position"] for r in records], y=[r["distance"] for r in records],
                            text=[_distance_hover(r) for r in records], customdata=custom,
                            mode="markers" if detailed else "lines+markers", name="Hidden-state distance", showlegend=False,
                            legendgroup="0" if final else None,
                            line={"color": "#7c3aed", "width": 1.5},
                            marker={"size": 4, "color": [dashboard.movement(r) for r in records] if detailed else "#7c3aed"},
                            hovertemplate="%{text}<br>Position=%{x:.6g}<br>Distance=%{y:.6g}<extra></extra>"), row=3, col=1)
    if final:
        for index, name, symbol, _, color, size in _final_markers(distance):
            record = records[index]
            fig.add_trace(go.Scatter(x=[record["position"]], y=[record["distance"]], mode="markers",
                                     marker=dict(symbol=symbol, size=size, color=color, line=dict(width=2)),
                                     customdata=[custom[index]], name=name, showlegend=False, legendgroup="0",
                                     text=[f"{name} · {_distance_hover(record)}"],
                                     hovertemplate="%{text}<br>Distance=%{y:.6g}<extra></extra>"), row=3, col=1)
        fig.update_xaxes(matches="x2", row=3, col=1)
    fig.update_xaxes(title_text=distance["axis_label"], row=3, col=1)
    fig.update_yaxes(title_text="Euclidean distance (hidden space)", rangemode="tozero", row=3, col=1)
    if "heatmap" in distance:
        matrix = distance["heatmap"]
        fig.add_trace(go.Heatmap(x=matrix["b_indices"], y=matrix["a_indices"], z=matrix["costs"].tolist(),
                                colorscale="Viridis", meta="distance_heatmap", name="Pairwise distance",
                                colorbar={"title": "Distance", "len": .18, "y": .1},
                                hovertemplate="A observation=%{y}<br>B observation=%{x}<br>Distance=%{z:.6g}<extra></extra>"), row=4, col=1)
        fig.add_trace(go.Scatter(x=[r["b_lower"] for r in records], y=[r["a_lower"] for r in records],
                                mode="lines+markers", line={"color": "white", "width": 2}, marker={"size": 4, "color": "white", "line": {"color": "#111827", "width": 1}},
                                customdata=custom, text=[_distance_hover(r) for r in records],
                                name="DTW path", showlegend=False, hovertemplate="%{text}<extra>DTW match</extra>"), row=4, col=1)
        fig.update_xaxes(title_text="B original observation index", row=4, col=1)
        fig.update_yaxes(title_text="A original observation index", autorange="reversed", row=4, col=1)


def _render_html(projected, pca, manifest, output, title, time_axis, distance=None, matrix=None):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ValueError("HTML visualization needs Plotly. Install .[state-model-visualization].") from exc
    labels = [f"PC{i + 1} ({float(v):.1%})" for i, v in enumerate(pca["explained_variance_ratio"])]
    specs = [[{"type": "xy"}, {"type": "scene"}], [{"type": "xy", "colspan": 2}, None]]
    titles = ["Shared PCA · 2D", "Shared PCA · 3D", "Next-observation prediction error"]
    heights = [1.6, 1.]
    if distance is not None:
        specs.append([{"type": "xy", "colspan": 2}, None])
        titles.append(_distance_title(distance))
        heights.append(1.)
        if "heatmap" in distance:
            specs.append([{"type": "xy", "colspan": 2}, None])
            titles.append("DTW correspondence · pairwise distance and alignment")
            heights.append(1.2)
    detailed = matrix is not None
    if detailed:
        specs.extend([[{"type": "xy", "colspan": 2}, None] for _ in dashboard.PANELS])
        titles.extend(dashboard.PANELS)
        heights.extend([.55, .83, 1., .9, .9])
    fig = make_subplots(rows=len(specs), cols=2, specs=specs, row_heights=heights,
                        vertical_spacing=.04 if detailed else .08 if distance else .15, subplot_titles=titles)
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
        fig.add_trace(go.Scatter(x=x, y=y, showlegend=not detailed, **options), row=1, col=1)
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, showlegend=False, **options), row=1, col=2)
        if detailed:
            chord = dict(x=[x[0], x[-1]], y=[y[0], y[-1]], mode="lines", showlegend=False,
                         line=dict(color="#172033", dash="dash", width=2), hoverinfo="skip")
            fig.add_trace(go.Scatter(**chord), row=1, col=1)
            fig.add_trace(go.Scatter3d(**chord, z=[z[0], z[-1]]), row=1, col=2)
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
        public = {k: v for k, v in row.items() if k != "coordinates"}
        # Only include aligned, enabled events. A prefix must never expose later events.
        public["metadata"] = {k: v for k, v in row["metadata"].items() if k != "timeline"}
        if row["metadata"].get("truncated"):
            public["metadata"].pop("first_public_pass_seconds", None)
        public_runs.append(public)
    if distance is not None:
        _plotly_distance(fig, distance, go, detailed)
    if detailed:
        diagnostics = dashboard.plotly_panels(fig, go, distance, matrix)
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
    if distance is not None:
        highlights.append(len(fig.data))
        fig.add_trace(go.Scatter(x=[], y=[], mode="markers", marker=marker, showlegend=False,
                                hoverinfo="skip"), row=3, col=1)
        if "heatmap" in distance:
            highlights.append(len(fig.data))
            fig.add_trace(go.Scatter(x=[], y=[], mode="markers", marker={**marker, "color": "#ef4444"},
                                    showlegend=False, hoverinfo="skip"), row=4, col=1)
    fig.update_layout(template="plotly_white", height=1000 + 350 * (len(specs) - 2), margin=dict(l=70, r=110 if distance else 40, t=65, b=70),
                      hovermode="closest", uirevision="shared-pca",
                      legend=dict(groupclick="togglegroup", font={"size": 10}),
                      scene=dict(xaxis_title=labels[0], yaxis_title=labels[1], zaxis_title=labels[2], aspectmode="data"))
    fig.update_xaxes(title_text=labels[0], row=1, col=1)
    fig.update_yaxes(title_text=labels[1], scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(title_text=distance["axis_label"] if distance and distance["alignment"] == "final" else
                     "Relative trajectory progress" if time_axis == "progress" else "Original observation index", row=2, col=1)
    fig.update_yaxes(title_text="Prediction MSE (embedding space)", rangemode="tozero", row=2, col=1)
    payload = {"runs": public_runs, "highlights": highlights, "distance": _distance_payload(distance)}
    if detailed:
        payload["diagnostics"] = diagnostics
        fig.update_layout(height=2530, margin=dict(l=110, r=30, t=54, b=65), bargap=.08)
        fig.update_yaxes(automargin=True)
    # Plotly can resolve its promise before later controls and the inspector are parsed.
    script = ("function bindTrajectory() {\n" + _CLICK_SCRIPT + (dashboard.DASHBOARD_SCRIPT if detailed else "") +
              "\n}\nif (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', "
              "bindTrajectory, {once:true}); else bindTrajectory();")
    fragment = fig.to_html(full_html=False, include_plotlyjs=True, div_id="trajectory-plot",
                           post_script=script,
                           config={"responsive": True, "displaylogo": False,
                                   "toImageButtonOptions": {"format": "png", "filename": output.stem}})
    count_label = "1 trajectory" if len(projected) == 1 else f"{len(projected)} trajectories"
    summary = (f"{count_label} · {manifest['fit_observations']:,} states used for PCA · "
               f"{sum(len(r['points']) for r in projected):,} displayed points · "
               f"PC1–3 explain {sum(manifest['explained_variance_ratio']):.1%} of state variance")
    distance_info = ""
    if detailed:
        output.write_text(dashboard.dashboard_html(projected[0], distance, summary, title, fragment,
                          _safe_json(payload), output, manifest["checkpoint_sha256"]), encoding="utf-8")
        return
    if distance is not None and distance["alignment"] == "final":
        metrics = distance["summary"]
        def value(key, unit=""):
            number = metrics[key]
            return "unavailable" if number is None else f"{number:.4g}{unit}"
        distance_info = (f"<p><strong>{html.escape(projected[0]['run_id'])}</strong><br>"
                         f"{html.escape(_distance_summary(distance))}</p>"
                         f"<p>Mean step {value('mean_step_length')} · speed {value('mean_velocity_per_second', '/s')} · "
                         f"{metrics['regression_steps']} distance increases · {metrics['recurrence_count']} returns · "
                         f"longest stretch without a new minimum {metrics['longest_stagnation_steps']} steps "
                         f"({value('longest_stagnation_seconds', ' s')}) · "
                         f"first public pass {dashboard.pass_time(metrics)}</p>"
                         "<p>The triangle marks the maximum distance. The curve includes every observation "
                         "and ends at zero by definition. A small distance alone does not indicate task success.</p>"
                         f'<div class="links"><a href="{quote(output.with_suffix(".distance.csv").name)}">'
                         'Distances to final state and source references (CSV)</a></div>')
    elif distance is not None:
        distance_info = (f"<p><strong>Distance pair:</strong> A: {html.escape(projected[0]['run_id'])}<br>"
                         f"B: {html.escape(projected[1]['run_id'])}</p><p>{html.escape(_distance_summary(distance))}</p>"
                         "<p>Click a distance point to inspect both locations. Interpolated locations show their source brackets. "
                         "In DTW mode, click a trajectory state to highlight all its matches; omitted DTW inputs are marked not sampled. "
                         "Heatmap cells outside the chosen DTW path can be inspected separately. "
                         "Relative progress refers to the exported trajectory, including a prefix when truncated.</p>"
                         f'<div class="links"><a href="{quote(output.with_suffix(".distance.csv").name)}">Aligned distances and source references (CSV)</a></div>')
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
{distance_info}
<p class="muted">PCA and prediction-error sampling keeps uniform anchors and prediction-error peaks. Those lines may skip observations.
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


def _cell_edges(indices):
    if len(indices) == 1:
        return [indices[0] - .5, indices[0] + .5]
    middle = [(a + b) / 2 for a, b in zip(indices, indices[1:])]
    return [2 * indices[0] - middle[0], *middle, 2 * indices[-1] - middle[-1]]


def _draw_pca_endpoints(axis, projected, dimensions):
    """Keep endpoints above the paths, including in the static 3D projection."""
    from matplotlib import patheffects

    starts, ends = {}, {}
    for row in projected:
        for index, groups in ((0, starts), (-1, ends)):
            position = tuple(row["points"][index]["coordinates"][:dimensions])
            groups.setdefault(position, []).append(row["color"])

    # Line markers support the same point sizes, draw order and white halo on
    # both axes. 3D scatter collections can be depth-shaded and reordered.
    outline = dict(linestyle="none", markeredgecolor="black", markeredgewidth=1.05,
                   path_effects=[patheffects.withStroke(linewidth=3.6, foreground="white")])
    for position, colors in starts.items():
        coords = [[value] for value in position]
        size = 15 if position in ends else 11
        axis.plot(*coords, marker="o", markersize=size, zorder=4, **outline,
                  markerfacecolor=colors[0] if len(colors) == 1 else "white")
        if len(colors) == 1:
            axis.plot(*coords, marker="o", markersize=size - 4, zorder=5, linestyle="none",
                      markeredgewidth=0, markerfacecolor="white")
    for position, colors in ends.items():
        # A singleton or closed path needs room for both symbols at one point.
        size = 5 if position in starts else 9
        split = dict(fillstyle="left", markerfacecoloralt=colors[1]) if len(colors) == 2 else {}
        axis.plot(*[[value] for value in position], marker="D", markersize=size, zorder=6,
                  markerfacecolor=colors[0], **outline, **split)
    return len(starts) == 1 and len(projected) > 1


def _render_static(projected, pca, manifest, output, title, time_axis, dpi, distance=None, matrix=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise ValueError("Static visualization needs Matplotlib. Install .[state-model-visualization].") from exc
    labels = [f"PC{i + 1} ({float(v):.1%})" for i, v in enumerate(pca["explained_variance_ratio"])]
    with plt.rc_context({"text.usetex": False, "text.parse_math": False}):
        extra = (1 + int("heatmap" in distance)) if distance is not None else 0
        detailed = matrix is not None
        ratios = [1.4, 1] + [1] * extra + ([.65, .8, .9, .8, .8, 2.4] if detailed else [])
        fig = plt.figure(figsize=(16, 31 if detailed else 10 + extra * 3.5))
        grid = fig.add_gridspec(len(ratios), 2, height_ratios=ratios)
        xy, xyz, timeline = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1], projection="3d"), fig.add_subplot(grid[1, :])
        handles = []
        for row in projected:
            points = row["points"]
            coords = torch.tensor([p["coordinates"] for p in points]).numpy()
            line, = xy.plot(coords[:, 0], coords[:, 1], color=row["color"], linewidth=.9, alpha=.8,
                            label=row["label"])
            handles.append(line)
            xyz.plot(coords[:, 0], coords[:, 1], coords[:, 2], color=row["color"], linewidth=.9, alpha=.8)
            if detailed:
                xy.plot(*coords[[0, -1], :2].T, "--", color="#172033", lw=1)
                xyz.plot(*coords[[0, -1]].T, "--", color="#172033", lw=1)
            present = [p for p in points if p["prediction_mse"] is not None]
            if present:
                timeline.plot([p["timeline_x"] for p in present], [p["prediction_mse"] for p in present],
                              color=row["color"], linewidth=.9, alpha=.85)
        _draw_pca_endpoints(xy, projected, 2)
        shared_start = _draw_pca_endpoints(xyz, projected, 3)
        xy.set(title="Shared PCA · 2D", xlabel=labels[0], ylabel=labels[1], aspect="equal")
        xyz.set(title="Shared PCA · 3D", xlabel=labels[0], ylabel=labels[1], zlabel=labels[2])
        timeline.set(title="Next-observation prediction error", ylabel="Prediction MSE (embedding space)",
                     xlabel="Relative trajectory progress" if time_axis == "progress" else "Original observation index")
        timeline.set_ylim(bottom=0)
        xy.grid(alpha=.2)
        timeline.grid(alpha=.2)
        if distance is not None:
            records = distance["records"]
            final = distance["alignment"] == "final"
            distances = fig.add_subplot(grid[2, :], sharex=timeline if final else None)
            if detailed:
                dashboard.static_panels(fig, grid, timeline, distances, distance, matrix, _cell_edges)
            else:
                distances.plot([r["position"] for r in records], [r["distance"] for r in records],
                               color="#7c3aed", linewidth=1)
            if final:
                timeline.set_xlabel(distance["axis_label"])
                for index, name, _, symbol, color, size in _final_markers(distance):
                    record = records[index]
                    distances.plot(record["position"], record["distance"], marker=symbol, markersize=size * .8,
                                   markeredgecolor=color, markerfacecolor=color if symbol == "D" else "none",
                                   markeredgewidth=1.5, linestyle="none", label=name, clip_on=False, zorder=4)
                distances.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
            distances.set(title=_distance_title(distance), xlabel=distance["axis_label"],
                          ylabel="Euclidean distance (hidden space)", ylim=(0, None))
            distances.grid(alpha=.2)
            if "heatmap" in distance:
                matrix = distance["heatmap"]
                alignment = fig.add_subplot(grid[3, :])
                image = alignment.pcolormesh(_cell_edges(matrix["b_indices"]), _cell_edges(matrix["a_indices"]),
                                            matrix["costs"].numpy(), shading="flat", cmap="viridis", rasterized=True)
                alignment.plot([r["b_lower"] for r in records], [r["a_lower"] for r in records],
                               color="white", linewidth=1.5, marker=".", markersize=3)
                alignment.set(title="DTW correspondence · pairwise distance and alignment",
                              xlabel="B original observation index", ylabel="A original observation index")
                alignment.invert_yaxis()
                fig.colorbar(image, ax=alignment, label="Euclidean distance", fraction=.03, pad=.02)
            fig.text(.06, .945 if detailed else .90, _distance_summary(distance), fontsize=8)
        fig.suptitle(title, fontsize=17, x=.42)
        count_label = projected[0]["run_id"] if len(projected) == 1 else f"{len(projected)} trajectories"
        fig.text(.06, .957 if detailed else .93, f"{count_label} | {manifest['fit_observations']:,} PCA fit states | "
                 f"PC1–3 variance: {sum(manifest['explained_variance_ratio']):.1%}", fontsize=10)
        fig.text(.06, .02, "Open circle: first exported state. Filled diamond: last exported state. "
                 "Display uses anchors + error peaks; CSV retains every observation.\n"
                 "PCA is a projection of one learned latent space; 2D/3D distances do not establish semantic equivalence.", fontsize=8)
        fig.subplots_adjust(left=.07, right=.77, bottom=.1, top=.87, hspace=.35, wspace=.35)
        if detailed:
            for x, (label, value) in zip((.06, .19, .33, .47, .61, .745), dashboard.metric_cards(distance)):
                fig.text(x, .929, label, color="#455c70", fontsize=9)
                fig.text(x, .918, value, color="#17364d", fontsize=12, fontweight="bold")
            note = "First pass refers to public validation. The clean-run clock includes setup. ≈ marks estimated times."
            if distance.get("timing_source") == "matched_transcript":
                note += " Observation times recovered from matching saved transcripts."
            if not distance["summary"]["timed_steps"]:
                note += " No timed steps available. Showing distance per observation."
            fig.text(.06, .905, note, color="#455c70", fontsize=8)
            fig.subplots_adjust(bottom=.055, top=.885, hspace=.64)
        limit = min(len(handles), 60)
        key = [Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
                      markeredgecolor="black", markersize=8, label="Shared start" if shared_start else "Start"),
               Line2D([], [], linestyle="none", marker="D", markerfacecolor="0.4",
                      markeredgecolor="black", markersize=6, label="End (run color)")]
        fig.legend(handles=[*handles[:limit], *key], bbox_to_anchor=(.79, .9),
                   loc="upper left", fontsize=7, frameon=False, labelspacing=.7)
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
                         "prediction_mse", "role", "source", "line", "additional_lines", "truncated",
                         "aggregation", "end_reason", "member_count", "code_changes"])
        for row, projection in zip(rows, projected):
            for index in range(len(row["h"])):
                point = _point(row, projection["coordinates"], index, time_axis)
                writer.writerow([row["run_id"], row["metadata"].get("adapter_kind", ""),
                                 row["metadata"].get("model", ""), index, point["progress"],
                                 *point["coordinates"], point["prediction_mse"], point["role"],
                                 point["source"], point["line"], json.dumps(point["additional_lines"]),
                                 bool(row["metadata"].get("truncated", False)), point["aggregation"],
                                 point["end_reason"], point["member_count"], json.dumps(point["code_changes"])])


def _write_distances(path, rows, distance):
    if distance["alignment"] == "final":
        row = rows[0]
        shared = {"alignment": "final", "run_id": row["run_id"], "reference_observation": distance["reference_observation"],
                  "truncated": distance["truncated"][0], **distance["summary"]}
        with path.open("w", encoding="utf-8", newline="") as stream:
            fields = ["alignment", "run_id", *distance["records"][0],
                      "reference_observation", "truncated", "role", "source", "line", *distance["summary"]]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for record in distance["records"]:
                reference = row["provenance"][record["observation"]]
                writer.writerow({**shared, **record, "role": reference.get("role", "unknown"),
                                 "source": reference.get("source", ""), "line": reference.get("line")})
        return
    record_fields = ["position", "distance", "a_lower", "a_upper", "a_weight", "b_lower", "b_upper", "b_weight"]
    source_fields = [side + bracket + suffix for side in ("a", "b") for bracket in ("_lower", "_upper")
                     for suffix in ("_source", "_line")]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["alignment", "first_run", "second_run", *record_fields, *source_fields])
        writer.writeheader()
        for record in distance["records"]:
            value = {"alignment": distance["alignment"], "first_run": rows[0]["run_id"],
                     "second_run": rows[1]["run_id"], **record}
            for side, row in zip(("a", "b"), rows):
                for bracket in ("_lower", "_upper"):
                    reference = row["provenance"][record[side + bracket]]
                    value[side + bracket + "_source"] = reference.get("source", "")
                    value[side + bracket + "_line"] = reference.get("line", "")
            writer.writerow(value)


def _distance_metadata(distance, csv_path):
    if distance is None:
        return None
    result = {k: v for k, v in distance.items() if k not in {"records", "heatmap"}}
    result.update(csv=csv_path.name, positions=len(distance["records"]),
                  mean_weighting="one equal weight per distance-curve position")
    if "heatmap" in distance:
        matrix = distance["heatmap"]
        result.update(a_indices=matrix["a_indices"], b_indices=matrix["b_indices"],
                      matched_pairs=matrix["pairs"], dtw_total_cost=matrix["total_cost"],
                      dtw_mean_euclidean=matrix["mean_distance"],
                      unsampled_counts=[n - m for n, m in zip(distance["original_lengths"], distance["aligned_lengths"])],
                      dtw_objective="minimum sum of Euclidean distances; ties prefer fewer steps, then diagonal/advance A/advance B",
                      dtw_sampling="uniform original indices, endpoints retained, independent of PCA display sampling")
    return result


def visualize_states(states: Path, output: Path, *, run_ids: list[str] | None = None,
                     max_points=512, time_axis="observation", results_dir: Path | None = None,
                     title="Agent-state trajectories", dpi=160, threads=1,
                     distance_alignment=None, distance_points=201, dtw_max_points=512,
                     diagnostics="auto", options=DiagnosticOptions()) -> dict:
    if max_points < 2 or dpi < 1 or threads < 1:
        raise ValueError("max-points must be at least 2; dpi and threads must be positive")
    if time_axis not in {"observation", "progress", "elapsed"}:
        raise ValueError("time-axis must be observation, progress or elapsed")
    if diagnostics not in {"auto", "all", "none"}:
        raise ValueError("diagnostics must be auto, all or none")
    if distance_alignment not in {None, "none", "final", "progress", "dtw", "index"}:
        raise ValueError("distance-alignment must be final, progress, dtw, index or none")
    if distance_points < 2 or dtw_max_points < 2:
        raise ValueError("distance-points and dtw-max-points must be at least 2")
    if output.suffix.lower() not in {".html", ".png", ".svg", ".pdf"}:
        raise ValueError("Visualization output must end in .html, .png, .svg or .pdf")
    torch.set_num_threads(threads)
    data, rows = load_trajectories(states, run_ids)
    method = distance_alignment or {1: "final", 2: "progress"}.get(len(rows), "none")
    if method != "final" and (diagnostics == "all" or time_axis == "elapsed"):
        raise ValueError("Elapsed time and full diagnostics require one final-state trajectory. Select it with --run")
    distance = None
    if method == "final":
        if len(rows) != 1:
            raise ValueError("Final-state distance requires exactly one trajectory. Select it with --run")
        group = rows[0].get("group_id", rows[0]["run_id"])
        segmented = any(r["run_id"].startswith(group+"#segment-") for r in data["trajectories"])
        recover_timeline(rows[0], results_dir or Path(__file__).resolve().parent.parent / "results",
                         data.get("aggregation"), segmented=segmented)
        distance = trajectory_metrics(rows[0], time_axis, options)
        time_axis = distance["time_axis"]
    elif method != "none":
        if len(rows) != 2:
            raise ValueError("Pair distance requires exactly two trajectories. Select them with --run")
        if rows[0]["metadata"].get("aggregation") != rows[1]["metadata"].get("aggregation"):
            raise ValueError("Distance visualization requires matching aggregation configurations")
        distance = distance_series(rows[0]["h"], rows[1]["h"], method, distance_points, dtw_max_points)
    if distance is not None:
        distance["run_ids"] = [row["run_id"] for row in rows]
        distance["truncated"] = [bool(row["metadata"].get("truncated", False)) for row in rows]
    return render_trajectories(data, rows, fit_shared_pca(rows), distance, output, states=states,
                               max_points=max_points, time_axis=time_axis, results_dir=results_dir,
                               title=title, dpi=dpi, detailed=method == "final" and diagnostics != "none")


def render_trajectories(data, rows, pca, distance, output, *, states, max_points, time_axis, results_dir,
                        title, dpi=160, detailed=False, states_digest=None):
    """Render a selection with an already fitted projection, also used by comparison reports."""
    method = distance["alignment"] if distance else "none"
    output = output.resolve()
    results = results_dir or Path(__file__).resolve().parent.parent / "results"
    projected = _project(rows, pca, max_points, time_axis, results, output)
    if distance is not None and (method != "final" or output.suffix.lower() == ".html"):
        _distance_points(rows, projected, distance, time_axis, results, output)
    matrix = None
    if detailed:
        distance["recurrence_indices"], matrix = dashboard.self_distances(
            rows[0]["h"], distance["options"]["recurrence_max_points"])
        if output.suffix.lower() == ".html":
            _member_links(rows[0], projected[0], results, output)
    distance_path = output.with_suffix(".distance.csv")
    manifest = {"schema_version": 1, "method": "joint_unwhitened_pca",
                "aggregation": data.get("aggregation"),
                "checkpoint_sha256": data.get("checkpoint_sha256", "unknown"),
                "states_file": str(states.resolve()) if states else None,
                "states_sha256": states_digest or (hashlib.sha256(states.read_bytes()).hexdigest() if states else None),
                "diagnostics": "all" if detailed else "none",
                "fit_observations": pca["fit_observations"], "hidden_dim": pca["hidden_dim"],
                "effective_components": pca["effective_components"],
                "mean": pca["mean"].tolist(), "components": pca["components"].T.tolist(),
                "explained_variance_ratio": pca["explained_variance_ratio"].tolist(),
                "fit_weighting": "equal per observation across all selected runs",
                "display_sampling": "uniform anchors plus bucket maxima of prediction MSE; endpoints retained",
                "max_display_points_per_run": max_points, "time_axis": time_axis,
                "distance": _distance_metadata(distance, distance_path),
                "runs": [{"run_id": r["run_id"], "observations": r["observations"],
                          "displayed_observations": len(r["points"]), "color": r["color"],
                          "truncated": bool(r["metadata"].get("truncated", False))} for r in projected],
                "note": "Projected distances do not establish original latent-space distances, true agent-state divergence, or goal equivalence."}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".html":
        _render_html(projected, pca, manifest, output, title, time_axis, distance, matrix)
    else:
        _render_static(projected, pca, manifest, output, title, time_axis, dpi, distance, matrix)
    _write_coordinates(output.with_suffix(".csv"), rows, projected, time_axis)
    if distance is not None:
        _write_distances(distance_path, rows, distance)
    else:
        distance_path.unlink(missing_ok=True)
    # Persist the full curve while keeping the CLI summary compact for long runs.
    distance_summary = manifest["distance"]
    if method == "final":
        manifest["distance"] = {**distance_summary, "records": distance["records"]}
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"output": str(output), "coordinates": str(output.with_suffix('.csv')),
            "projection": str(output.with_suffix('.json')), "trajectories": len(rows),
            "observations": pca["fit_observations"],
            "displayed_observations": sum(len(r["points"]) for r in projected),
            "distance": ({k:v for k,v in distance_summary.items() if k not in {"recurrence_indices", "events", "stalls"}}
                         if distance_summary else None),
            "explained_variance_ratio": manifest["explained_variance_ratio"]}
