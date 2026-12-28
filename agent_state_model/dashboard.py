"""Offline charts for one trajectory. Rendering uses full-space measurements."""
from __future__ import annotations

import base64
from collections import Counter
from html import escape
from urllib.parse import quote

import torch

GOOD, BAD, FLAT, BLUE = "#08795e", "#c43f45", "#8793a1", "#2563bc"
STALL = ["#fde047", "#fb923c", "#ef4444"]
PANELS = ("Run events", "Distance regression · positive values move away from the endpoint",
          "State velocity", "Cumulative path efficiency", "Stagnation duration · since best distance")


def self_distances(h, limit):
    indices = torch.linspace(0, len(h)-1, min(len(h), limit), dtype=torch.double).round().long()
    sample = h[indices].double()
    costs = torch.cdist(sample, sample, compute_mode="donot_use_mm_for_euclid_dist")
    if not torch.isfinite(costs).all():
        raise ValueError("Nonfinite self-distances")
    return indices.tolist(), costs.numpy()


def movement(record):
    change = record["distance_change"] or 0.
    if abs(change) <= 1e-10 * max(1., record["distance"]):
        return FLAT
    return BAD if change > 0 else GOOD


def segments(records):
    groups = {GOOD: [], BAD: [], FLAT: []}
    for i in range(1, len(records)):
        groups[movement(records[i])].extend([records[i-1], records[i], None])
    for color, group in groups.items():
        if group:
            yield color, [r and r["position"] for r in group], [r and r["distance"] for r in group]


def event_info(event):
    kind, status = event["kind"], event.get("status")
    if kind == "continuation":
        return f'Continuation {event["attempt"]}', "#8049ad", "Continuation"
    if kind == "finished":
        return "Run finished", "#172033", "Finish"
    if kind == "timeout":
        return "Agent timeout", "#d97706", "Timeout"
    color = "#d97706" if status == "timeout" else BAD
    if status == "passed":
        color = BLUE if kind == "private" else GOOD
    return f"{kind.title()} {str(status).replace('_', ' ')}", color, kind.title()


def event_label(event):
    label = event_info(event)[0]
    if event["kind"] in ("public", "timeout") and "attempt" in event:
        return f'{label} · attempt {event["attempt"]}'
    return label


def event_position(distance, event):
    if event["observation"] is None:
        return None
    if distance["time_axis"] == "elapsed":
        return event["elapsed_seconds"]
    return distance["records"][event["observation"]]["position"]


def event_marks(distance):
    """Share the vertical line when multiple events map to one observation."""
    marks = []
    for i, event in enumerate(distance["events"]):
        position = event_position(distance, event)
        if position is not None:
            marks.append((i, position, *event_info(event)))
    totals = Counter(p for _, p, *_ in marks)
    lanes = Counter((p, lane) for _, p, _, _, lane in marks)
    repeated = {lane for (_, lane), count in lanes.items() if count > 1}
    used = Counter()
    for i, p, label, color, lane in marks:
        if lane in repeated:
            lane += " " + str(distance["events"][i].get("attempt", used[p]))
        bottom = used[p] / totals[p]
        used[p] += 1
        yield i, p, label, color, lane, bottom, used[p] / totals[p]


def _duration(value):
    if value is None:
        return "Unavailable"
    h, rem = divmod(round(value), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _metric(value, fmt=".4g"):
    return format(value, fmt) if value is not None else "Unavailable"


def pass_time(metrics):
    measured = metrics.get("first_public_pass_seconds")
    if measured is not None:
        return _duration(measured) + " · clean run"
    elapsed = metrics.get("first_public_pass_elapsed_seconds")
    if elapsed is None:
        return "Unavailable"
    prefix = "≈ " if metrics.get("first_public_pass_elapsed_estimated") else ""
    return prefix + _duration(elapsed) + " · from prompt"


def metric_cards(distance):
    metrics = distance["summary"]
    speed = metrics["mean_velocity_per_second"]
    return [("Path efficiency", _metric(metrics["path_efficiency"], ".2%")),
            ("Mean state velocity", _metric(speed) + (" / s" if speed is not None else "")),
            ("Distance regression", f'{metrics["regression_steps"]} increases'),
            ("Longest stagnation", _duration(metrics["longest_stagnation_seconds"])
             if distance["stagnation_unit"] == "seconds" else f'{metrics["longest_stagnation_steps"]} steps'),
            ("State recurrence", f'{metrics["recurrence_count"]} returns'),
            ("Time to first passing validation", pass_time(metrics))]


def plotly_panels(fig, go, distance, matrix):
    records = distance["records"]
    x = [r["position"] for r in records]
    custom = [["distance", r["observation"]] for r in records]
    hover = "Observation %{customdata[1]}<br>%{y:.5g}<extra>%{fullData.name}</extra>"
    common = dict(x=x, customdata=custom, hovertemplate=hover, showlegend=False)
    unit = distance["stagnation_unit"]
    speed = "velocity_per_second" if distance["summary"]["timed_steps"] else "step_length"
    fields = ["distance_change", speed, "cumulative_efficiency", "stagnation_"+unit]
    meta = {"traces": {}, "highlights": {}, "speed": speed, "unit": unit,
            "costs": base64.b64encode(matrix.astype("<f8", copy=False).tobytes()).decode("ascii")}
    for color, xx, yy in segments(records):
        fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=color, width=2)), row=3, col=1)
    fig.add_trace(go.Scatter(**common, y=[r["best_distance"] for r in records], name="Best so far",
                             mode="lines", line=dict(color=BLUE, dash="dash", width=1.4)), row=3, col=1)
    shapes = []
    for stall in distance["stalls"]:
        for axis in (3, 8):
            shapes.append(dict(type="rect", xref=f"x{axis}", yref=f"y{axis} domain",
                               x0=x[stall["start"]], x1=x[stall["end"]], y0=0, y1=1, layer="below",
                               fillcolor=STALL[stall["severity"]-1], opacity=.2, line_width=0))
    events = []
    for i, position, label, color, lane, bottom, top in event_marks(distance):
        event = distance["events"][i]
        text = event_label(event) + (" · estimated" if event.get("estimated") else "")
        text += " · " + _duration(event["elapsed_seconds"])
        events.append((position, lane, escape(text), color, ["event", i]))
        for axis in (2, 3, 5, 6, 7, 8):
            shapes.append(dict(type="line", xref=f"x{axis}", yref=f"y{axis} domain",
                               x0=position, x1=position, y0=bottom, y1=top, opacity=.8,
                               line=dict(color=color, dash="dash", width=1.5)))
    if events:
        xx, yy, text, colors, keys = zip(*events)
        fig.add_trace(go.Scatter(x=xx, y=yy, text=text, customdata=keys, mode="markers", showlegend=False,
                                 marker=dict(size=10, color=colors), hovertemplate="%{text}<extra></extra>"),
                      row=4, col=1)
    else:
        fig.add_annotation(text="No event markers available" if distance["options"]["validation_markers"]
                           else "Event markers disabled", x=.5, y=.5, xref="x4 domain", yref="y4 domain",
                           showarrow=False)
    fig.update_yaxes(showticklabels=bool(events), type="category", row=4, col=1)
    fig.update_layout(shapes=shapes)
    axes = ["Signed Δ", "Distance / s" if speed != "step_length" else "Distance / step",
            "Efficiency", unit.title()]
    colors = [movement(r) for r in records]
    for axis, (key, label) in enumerate(zip(fields, axes), 5):
        meta["traces"][key] = len(fig.data)
        args = dict(**common, name=label, y=[r[key] for r in records])
        trace = (go.Bar(**args, marker_color=colors, marker_line_color=colors,
                        marker_line_width=1 if distance["time_axis"] == "elapsed" else 0) if axis == 5 else
                 go.Scatter(**args, mode="lines+markers", marker_size=4,
                            line=dict(color={6: BLUE, 7: GOOD, 8: "#ac5e0d"}[axis], width=1.5)))
        fig.add_trace(trace, row=axis, col=1)
        meta["highlights"][key] = len(fig.data)
        fig.add_trace(go.Scatter(x=[], y=[], mode="markers", marker=dict(size=12, color="#172033",
                                 symbol="circle-open", line_width=2), hoverinfo="skip", showlegend=False),
                      row=axis, col=1)
        fig.update_yaxes(title_text=label, rangemode="tozero", row=axis, col=1)
    meta["peaks"] = len(fig.data)
    peaks = [r for r in records if r["high_velocity"]]
    fig.add_trace(go.Scatter(x=[r["position"] for r in peaks], y=[r[speed] for r in peaks],
                             customdata=[custom[r["observation"]] for r in peaks],
                             marker=dict(color=BAD, size=8, symbol="diamond"), mode="markers",
                             name="Raw speed ≥ p95", hovertemplate=hover, showlegend=False), row=6, col=1)
    fig.update_yaxes(range=[-.02, 1.02], tickformat=".0%", row=7, col=1)
    for axis in range(3, 9):
        fig.update_xaxes(matches="x2", title_text=distance["axis_label"], row=axis, col=1)
    return meta


def static_panels(fig, grid, timeline, distances, distance, matrix, edges):
    records = distance["records"]
    x = [r["position"] for r in records]
    events, bars, speed, efficiency, stall = [fig.add_subplot(grid[i, :], sharex=timeline) for i in range(3, 8)]
    axes = [timeline, distances, bars, speed, efficiency, stall]
    for color, xx, yy in segments(records):
        distances.plot(xx, yy, color=color, lw=1.3)
    distances.plot(x, [r["best_distance"] for r in records], "--", lw=1.1, color=BLUE, label="Best so far")
    for interval in distance["stalls"]:
        for ax in (distances, stall):
            ax.axvspan(x[interval["start"]], x[interval["end"]], color=STALL[interval["severity"]-1], alpha=.22)
    labels = set()
    for i, position, label, color, lane, bottom, top in event_marks(distance):
        name = "Continuation" if distance["events"][i]["kind"] == "continuation" else label
        events.scatter(position, lane, color=color, label=name if name not in labels else None)
        labels.add(name)
        for ax in axes:
            ax.axvline(position, ymin=bottom, ymax=top, ls="--", lw=1.35, color=color, alpha=.85)
    if labels:
        events.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    else:
        message = "No timed events available" if distance["options"]["validation_markers"] else "Event markers disabled"
        events.text(.5, .5, message, transform=events.transAxes, ha="center")
        events.set_yticks([])
    events.set_title("Events · attempt 0 is the initial invocation · validation and finish times may be estimated")
    # Vertical stems remain readable with uneven elapsed-time gaps.
    bars.vlines(x[1:], 0, [r["distance_change"] for r in records[1:]],
                colors=[movement(r) for r in records[1:]], lw=2)
    bars.axhline(0, color=FLAT, lw=.6)
    bars.set_ylabel("Signed distance change")
    if distance["summary"]["timed_steps"]:
        speed.plot(x, [r["velocity_per_second"] for r in records], color=BLUE, lw=.9, label="Raw")
        speed.plot(x, [r["median_velocity_per_second"] for r in records], color=GOOD, label="Trailing median")
        peaks = [r for r in records if r["high_velocity"]]
        speed.scatter([r["position"] for r in peaks], [r["velocity_per_second"] for r in peaks],
                      color=BAD, s=12, label="Raw speed ≥ p95")
        speed.set_ylabel("State distance / second")
        speed.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    else:
        speed.plot(x, [r["step_length"] for r in records], color=BLUE)
        speed.set_ylabel("Distance per observation")
    efficiency.plot(x, [r["cumulative_efficiency"] for r in records], color=GOOD)
    efficiency.set(ylabel="Cumulative efficiency", ylim=(-.02, 1.02))
    unit = distance["stagnation_unit"]
    stall.plot(x, [r["stagnation_"+unit] for r in records], color="#ac5e0d")
    stall.set_ylabel(f"{unit.title()} since best distance")
    for ax, title in zip(axes[2:], PANELS[1:]):
        ax.set_title(title)
        ax.set_xlabel(distance["axis_label"])
        ax.grid(alpha=.2)
    heat = fig.add_subplot(grid[8, :])
    indices = distance["recurrence_indices"]
    image = heat.pcolormesh(edges(indices), edges(indices), matrix, shading="flat", cmap="viridis", rasterized=True)
    heat.set(title=f"State recurrence · self-distance for {len(indices)} of {len(records)} states · full hidden space",
             xlabel="Observation", ylabel="Observation")
    heat.invert_yaxis()
    fig.colorbar(image, ax=heat, label="Euclidean distance", fraction=.03, pad=.02)


def dashboard_html(row, distance, summary, title, fragment, payload, output, checkpoint):
    options, metrics = distance["options"], distance["summary"]
    meta = row["metadata"]
    run = escape(row["run_id"])
    prefix = " · exported prefix" if distance["truncated"][0] else ""
    info = " · ".join(escape(str(v)) for v in (meta.get("model"), meta.get("task_status")) if v)
    cards = metric_cards(distance)
    events = []
    for i, event in enumerate(distance["events"]):
        _, color, _ = event_info(event)
        obs = event["observation"]
        button = f'<button data-event="{i}">{obs}</button>' if obs is not None else "—"
        if event.get("after_last"):
            button += " (after last)"
        marker = "≈ " if event.get("estimated") and event["elapsed_seconds"] is not None else ""
        events.append(f'<tr><td style="color:{color}">● {escape(event_label(event))}</td><td>{button}</td>'
                      f'<td>{marker}{_duration(event["elapsed_seconds"])}</td>'
                      f'<td>{_duration(event.get("run_seconds"))}</td></tr>')
    stalls = []
    for r in distance["stalls"]:
        stalls.append(f'<tr><td style="border-left:5px solid {STALL[r["severity"]-1]}">'
                      f'<button data-index="{r["start"]}">{r["start"]}</button> → '
                      f'<button data-index="{r["end"]}">{r["end"]}</button></td><td>{r["steps"]}</td>'
                      f'<td>{_duration(r["seconds"])}</td><td>{escape(", ".join(r["paths"])) or "—"}</td></tr>')
    note = ('<p>Observation times recovered from matching saved transcripts.</p>'
            if distance.get("timing_source") == "matched_transcript" else "")
    if distance["requested_time_axis"] != distance["time_axis"]:
        note += '<p class="warning">Elapsed time unavailable. Showing observation indices because timestamps are missing or out of order.</p>'
    timed = metrics["timed_steps"]
    total = len(distance["records"])-1
    if timed < total:
        note += f'<p class="warning">Speed available for {timed} of {total} transitions. Only positive, recorded time differences count.</p>'
    disabled = "" if timed else " disabled"
    selected = "" if timed else " selected"
    unit = distance["stagnation_unit"]
    minimum = options["stagnation_min_"+unit]
    band = minimum or 300
    fraction = options["recurrence_threshold"]
    window = options["recurrence_window"]
    count = len(distance["recurrence_indices"])
    link = quote(output.stem)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · {run}</title><style>{STYLE}</style></head>
<body><main><header><div class="eyebrow">TRAJECTORY DIAGNOSTICS{prefix.upper()}</div>
<h1>{escape(title)}</h1><strong>{run}</strong> · {info} · Clean run {_duration(meta.get("duration_seconds"))}
<div class="cards">{''.join(f'<div>{label}<b>{value}</b></div>' for label,value in cards)}</div>
<p>{escape(summary)} · {distance["hidden_dim"]} hidden dimensions · Path length {metrics["total_path_length"]:.4g}</p>
<p>All paths end at zero distance by definition. A small distance alone does not indicate task success.
First pass refers to public validation. Elapsed charts start at the first exported observation. The clean-run clock includes setup.
The ≈ symbol marks estimated event times.</p>{note}
<nav><a href="#trajectory-plot">Trajectory</a><a href="#returns">Recurrence</a><a href="#intervals">Stagnation</a>
<a href="#events">Run events</a><a href="{link}.distance.csv">Diagnostics CSV</a>
<a href="{link}.csv">Coordinates CSV</a><a href="{link}.json">Metadata JSON</a></nav></header>
<script id="trajectory-data" type="application/json">{payload}</script>
<div class="layout"><div class="charts">
<section><p>Open circle marks the start, diamond the end and dashed line the direct path. The triangle marks peak distance.
Zoom a timeline to zoom all timelines. Select points to inspect their source.</p>
<p><b class="good">Closer</b> · <b class="bad">Farther</b> · Gray indicates no change · <b class="blue">Dashed blue shows best distance</b></p>
<p>Stagnation shading begins at {minimum:g} {unit}. Yellow turns orange at {3*band:g} and red at {6*band:g} {unit}.
Red diamonds mark raw speeds at or above the 95th percentile of positive speeds.</p>
{fragment}</section>
<section id="returns"><h2>State recurrence</h2>
<p>Dark cells are close in the original {distance["hidden_dim"]}-dimensional space. Select a cell to inspect both observations.
Rings mark the closest eligible return after a move beyond the radius.</p>
<label>Radius / median nonzero step <input id="radius" type="range" min="0" max="{max(1.,fraction)}" step="any" value="{fraction}"></label>
<label>Lookback <input id="window" type="number" min="2" step="1" value="{window}"> observations</label>
<button id="reset-recurrence">Reset</button>
<p id="matches" aria-live="polite"></p><p>Showing {count} of {total+1} observations, including both endpoints.
Controls explore displayed pairs only. Cards and downloads always use the full path at the original settings.</p>
<div id="recurrence"></div></section>
<section id="intervals"><h2>Longest stretches without a new minimum</h2>
<p>From the best observation through the last step before improvement. Select an endpoint to inspect it.</p>
<div class="scroll"><table><thead><tr><th>Observations</th><th>Steps</th><th>Duration</th><th>Recorded code changes</th></tr></thead>
<tbody>{''.join(stalls) or '<tr><td colspan="4">No intervals reached the threshold.</td></tr>'}</tbody></table></div></section>
<section id="events"><h2>Run events</h2>
<p>Attempt 0 is the initial invocation. Dashed lines share a column when several events coincide.
≈ denotes an estimate from the end of agent execution and recorded validation durations.
Observation and progress markers use the last observation at or before an event. Clean-run times include setup.</p>
<div class="scroll"><table><thead><tr><th>Event</th><th>Observation</th><th>Elapsed</th><th>Clean run</th></tr></thead>
<tbody>{''.join(events) or '<tr><td colspan="4">No events to display.</td></tr>'}</tbody></table></div></section>
</div><aside><section><label>Velocity <select id="speed">
<option value="velocity_per_second"{disabled}>Raw / second</option>
<option value="median_velocity_per_second"{disabled}>Median over {options["velocity_window"]} observations</option>
<option value="step_length"{selected}>Displacement per observation</option></select></label>
<label>Stagnation <select id="age"><option value="steps">Steps</option>
<option value="seconds"{' selected' if unit == 'seconds' else ' disabled'}>Seconds</option></select></label>
<h2>Selected observation</h2><div id="point-details" aria-live="polite">Select a point, event or heatmap cell.</div></section></aside></div>
<footer>Checkpoint {escape(str(checkpoint))} · PCA fits all selected observations. The display may sample PCA and error points.
Source links open local logs. The prompt has no prediction error.</footer></main></body></html>"""


STYLE = """
*{box-sizing:border-box}body{background:#f2f5f8;color:#182f42;font:14px/1.5 system-ui,sans-serif;margin:0}
main{max-width:1560px;margin:auto;padding:22px 3vw}h1,h2{letter-spacing:-.035em;margin:.15em 0;font-size:28px}
h2{font-size:19px}header{border-top:5px solid #0a7663;padding:16px 0;overflow-wrap:anywhere}.eyebrow{letter-spacing:.13em;font-size:12px;font-weight:700;color:#08795e}
p,footer{color:#4c6275;margin:7px 0}footer{overflow-wrap:anywhere}nav,.cards{display:flex;flex-wrap:wrap;gap:8px 16px;margin-top:14px}
nav a,a,button{color:#145fa1;text-underline-offset:3px}.cards{gap:8px}.cards div{flex:1;min-width:148px;color:#526579;font-size:13px;padding:13px}
.cards div:last-child{flex:1.85;min-width:min(100%,290px)}
.cards div:last-child b{font-size:17px;line-height:31px}
.cards b{display:block;font-size:21px;color:#17364d}section,.cards div{border:1px solid #dde6eb;border-radius:12px;background:#fff}
section{padding:16px;margin-bottom:16px}.layout{display:grid;grid-template-columns:minmax(0,1fr) 288px;gap:14px;align-items:start}
aside{position:sticky;top:10px;max-height:96vh;overflow:auto;overflow-wrap:anywhere}#point-details{font-size:13px}
#point-details div{padding:.18em 0}#point-details a{display:block}.good{color:#08795e}.bad{color:#b32a3c}.blue{color:#2563bc}
button,input,select{color:#165a84;accent-color:#0a7663;font:inherit;border:1px solid #c9d5df;padding:5px 9px;border-radius:6px;background:#f6fafc;cursor:pointer}
input[type=number]{width:90px}select{display:block;width:100%;margin:4px 0 10px}summary{cursor:pointer}.scroll{overflow:auto;max-height:420px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:left}
td,th{padding:8px 12px;border-bottom:1px solid #e5ebef;overflow-wrap:anywhere}th{position:sticky;top:0;background:#f2f6f9}
.warning{background:#fff1d6;padding:9px}#recurrence{height:clamp(390px,65vw,820px);max-width:900px;margin:auto}
@media(max-width:880px){main{padding:12px}.layout{display:flex;flex-direction:column-reverse;gap:0}.charts,aside{width:100%}
aside{top:0;max-height:25vh;z-index:5}aside section{margin-bottom:0}aside label{display:inline-block}aside select{width:auto;display:inline-block}section{padding:9px}}
"""

# Appended to the existing Plotly post-script to reuse the same selection and provenance logic.
DASHBOARD_SCRIPT = r"""
const diag = data.diagnostics, records = distance.records;
const el = id => document.getElementById(id);
const speed = el('speed'), age = el('age'), heat = el('recurrence');
let selected = [];
function refreshSelection(indices) {
  selected = indices;
  const keys = Object.keys(diag.highlights);
  const values = keys.map(k => k === diag.speed ? speed.value :
    k.startsWith('stagnation_') ? 'stagnation_'+age.value : k);
  Plotly.restyle(graph, {x: keys.map(() => indices.map(i => records[i].position)),
    y: values.map(k => indices.map(i => records[i][k]))}, Object.values(diag.highlights));
  if (heat.data) {
    const i=indices[0], j=indices[1] ?? i;
    Plotly.restyle(heat, {x:[i == null ? [] : [j]], y:[i == null ? [] : [i]]}, [2]);
  }
}
graph.showDiagnostics = refreshSelection;
function changeSeries(original, key, axis, label) {
  Plotly.restyle(graph, {y:[records.map(r => r[key])], name:label}, [diag.traces[original]]);
  Plotly.relayout(graph, {['yaxis'+axis+'.title.text']:label, ['yaxis'+axis+'.autorange']:true});
  refreshSelection(selected);
}
speed.onchange = () => {
  Plotly.restyle(graph, {visible:speed.value === 'velocity_per_second'}, [diag.peaks]);
  changeSeries(diag.speed, speed.value, 6, speed.selectedOptions[0].textContent);
};
age.onchange = () => changeSeries('stagnation_'+diag.unit, 'stagnation_'+age.value, 8, age.value);
graph.showEvent = i => {
  const e = distance.events[i];
  selectRecord(e.observation);
  field('Event', e.kind + ' ' + (e.status || '') + (e.after_last ? ' (after last observation)' : ''));
  field('Elapsed seconds', (e.estimated ? '≈ ' : '') + e.elapsed_seconds.toFixed(2));
};
document.querySelectorAll('button[data-index]').forEach(b => b.onclick = () => selectRecord(+b.dataset.index));
document.querySelectorAll('button[data-event]').forEach(b => b.onclick = () => graph.showEvent(+b.dataset.event));
const ids = distance.recurrence_indices, n = ids.length;
const bytes = Uint8Array.from(atob(diag.costs), c => c.charCodeAt(0));
const buf = new DataView(bytes.buffer);
const z = ids.map((_,i) => ids.map((_,j) => buf.getFloat64(8*(i*n+j),true)));
function returns() {
  const ratio = +el('radius').value, window = +el('window').value;
  const radius = ratio*distance.summary.median_nonzero_step;
  const x=[], y=[];
  for (let i=1; i<n; i++) {
    if (records[ids[i]].step_length <= radius) continue;
    let nearest=-1;
    for (let j=i-1; j>=0; j--) {
      const gap = ids[i]-ids[j];
      if (gap>window) break;
      if (gap>=2 && (nearest<0 || z[i][j]<=z[i][nearest])) nearest=j;
    }
    if (nearest>=0 && z[i][nearest]<=radius) {x.push(ids[nearest]); y.push(ids[i]);}
  }
  el('matches').textContent = x.length+' displayed returns · radius '+radius.toPrecision(4)+
    ' ('+(ratio*100).toFixed(1)+'%) · lookback 2–'+window+' observations';
  return {x,y};
}
Plotly.newPlot(heat, [
  {type:'heatmap', x:ids, y:ids, z, colorscale:'Viridis', colorbar:{title:{text:'Distance'}, thickness:12},
   hovertemplate:'Observations %{y} and %{x}<br>Distance %{z:.6g}<extra></extra>'},
  {...returns(), mode:'markers', marker:{color:'white',symbol:'circle-open',size:9,line:{width:2}},
   hovertemplate:'Observation %{y} returned near %{x}<extra></extra>'},
  {x:[],y:[],mode:'markers',marker:{color:'#fb573b',symbol:'circle-open',size:16,line:{width:3}},hoverinfo:'skip'}
], {showlegend:false,margin:{l:65,r:35,t:15,b:60},uirevision:'recurrence',
    xaxis:{title:{text:'Observation'}},yaxis:{title:{text:'Observation'},autorange:'reversed'}},
   {responsive:true,displaylogo:false});
function updateReturns() {
  if (!el('window').checkValidity() || !el('window').value) return;
  const {x,y} = returns();
  Plotly.restyle(heat,{x:[x],y:[y]},[1]);
}
el('window').oninput = el('radius').oninput = updateReturns;
el('reset-recurrence').onclick = () => {
  el('window').value = distance.options.recurrence_window;
  el('radius').value = distance.options.recurrence_threshold;
  updateReturns();
};
heat.on('plotly_click', e => {
  const c = e.points[0], i = Number(c.y), j = Number(c.x);
  if (!ids.includes(i) || !ids.includes(j)) return;
  if (i === j) return selectRecord(i);
  details.replaceChildren();
  field('Self-distance', z[ids.indexOf(i)][ids.indexOf(j)].toPrecision(6));
  const locs = [i,j].map(k => ({ri:0, point:state(0,k)}));
  locs.forEach(describeLocation);
  highlight(locs,[i,j]);
});
"""
