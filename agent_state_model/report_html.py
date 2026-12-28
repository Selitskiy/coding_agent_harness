"""Offline HTML presentation for consolidated experiment reports."""
from html import escape
from urllib.parse import quote


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#14293b;font:15px/1.5 system-ui,sans-serif}
main{max-width:1400px;margin:auto;padding:30px 4vw 48px}header{border-top:5px solid #13786a;padding:20px 0}
h1,h2,h3,p{margin:0 0 10px}h1{font-size:clamp(25px,4vw,38px);letter-spacing:-.04em}
h2{font-size:20px;letter-spacing:-.02em}h3{font-size:16px}.eyebrow{color:#096d61;letter-spacing:.12em;font-size:12px;font-weight:bold}
section,article{background:white;border:1px solid #dde4e9;border-radius:14px;padding:22px;margin-bottom:18px;min-width:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px}
.small,small{color:#586a7a;font-size:13px;overflow-wrap:anywhere}small{display:block;font-weight:400}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;white-space:nowrap;padding:11px 13px;border-bottom:1px solid #ebeff2}
th{background:#f4f7fa;font-size:13px;color:#42596b}th:first-child,td:first-child{text-align:left}
td:first-child{font-weight:600}tr:hover td{background:#f7fafb}.good{color:#08745c}.bad{color:#b03432}.warn{color:#915408}
b{font-weight:650}.kpis{display:flex;flex-wrap:wrap;gap:20px 36px;margin:16px 0}
.kpis strong{display:block;font-size:25px;letter-spacing:-.04em}summary,label{cursor:pointer}details{padding:10px 0}
svg{width:100%;display:block}svg text{font-size:12px;fill:#506577}.legend{display:flex;gap:14px;flex-wrap:wrap}
.legend label{border-bottom:3px solid var(--line);padding:4px;font-size:13px}input{accent-color:var(--line)}
code{font-size:12px;overflow-wrap:anywhere}.note{background:#fff5de;border-radius:8px;padding:12px;margin:10px 0}
[hidden]{display:none}button{background:#164764;color:white;border:0;border-radius:6px;padding:7px 12px;cursor:pointer}
@media(max-width:650px){main{padding:15px}article,section{padding:13px}}
@media print{body{background:white}main{padding:0}section,article{break-inside:avoid}.scroll{overflow:visible}table{font-size:10px}td,th{padding:3px}}
"""
COLORS = ("#07786b", "#b45220", "#3a62ba", "#9b4182", "#76611e", "#643fba", "#526879")


def _text(value):
    return escape(str(value)) if value is not None else "—"


def _number(value):
    return f"{value:,.4g}" if value is not None else "—"


def _duration(seconds):
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.2f}s"
    hours, rest = divmod(round(seconds), 3600)
    return f"{hours:d}h {rest//60:02d}m {rest%60:02d}s" if hours else f"{rest//60}m {rest%60:02d}s"


def _status(value):
    tone = {"passed": "good", "failed": "bad", "timeout": "bad", "conditional_success": "warn"}.get(value, "")
    return f'<b class="{tone}">{_text(value).replace("_", " ")}</b>'


def _table(headings, rows):
    header = "".join(f'<th scope="col">{_text(v)}</th>' for v in headings)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _variant(name, v):
    items = [("Runs", str(v["runs"]))]
    for stage in ("public", "private"):
        check = v.get(stage)
        if check:
            items.append((stage.title() + " pass rate", f'{check["passed"]}/{check["enabled"]} · {check["pass_rate"]:.0%}'))
    kpis = "".join(f'<div><small>{label}</small><strong>{value}</strong></div>' for label, value in items)
    outcomes = " · ".join(f'{n} {_text(k).replace("_", " ")}' for k, n in v["outcomes"].items())
    failures = " · ".join(f'{n} {_text(k)}' for k, n in v["failures"].items())
    return f'<article><h2>{_text(name)}</h2><div class="kpis">{kpis}</div><b>{outcomes}</b><small>{failures}</small></article>'


def _stats(groups):
    labels = {"duration_seconds":"Elapsed", "agent_seconds":"Agent", "inference_seconds":"Inference",
              "first_public_pass_seconds":"First public pass", "tool_calls":"Tool calls", "debug_cycles":"Debug cycles",
              "protocol_errors":"Protocol errors", "invocation_timeouts":"Invocation timeouts", "total_path_length":"Path length",
              "path_efficiency":"Path efficiency", "longest_stagnation_steps":"Longest stagnation (steps)",
              "regression_steps":"Distance increases", "recurrence_count":"Returns", "mean_velocity_per_second":"Mean speed / s"}
    rows = []
    for key, label in labels.items():
        values = [g["statistics"][key] for g in groups.values()]
        if not any(values):
            continue
        fmt = _duration if key.endswith("_seconds") else _number
        if key == "path_efficiency":
            fmt = lambda v: f"{v:.2%}"
        cells = []
        for stat in values:
            if not stat:
                cells.append("—")
                continue
            spread = f'{fmt(stat["q1"])} – {fmt(stat["q3"])} · ' if stat["n"] > 1 else ""
            cells.append(f'{fmt(stat["median"])}<small>{spread}n={stat["n"]}</small>')
        rows.append([label, *cells])
    return _table(["Metric", *groups], rows)


def _chart(lines, pca, title=None):
    metric = title is not None
    points = [series for _, series in lines]
    observed = [point for path in points for point in path if point[1] is not None]
    if not observed:
        return ""
    xs, ys = zip(*observed)
    xmin, xmax = (min(xs), max(xs)) if pca else (0., 1.)
    ymin, ymax = (min(ys), max(ys)) if pca else (min(0., min(ys)), max(0., max(ys)))
    if xmin == xmax:
        xmin, xmax = xmin - .5, xmax + .5
    if ymin == ymax:
        ymin, ymax = (ymin - .5, ymax + .5) if pca else (0., 1.)
    # Preserve aspect ratio in PCA so angles and relative lengths remain meaningful.
    if pca:
        scale = max((xmax-xmin)/440, (ymax-ymin)/240)
        midx, midy = (xmin+xmax)/2, (ymin+ymax)/2
        xmin, xmax, ymin, ymax = midx-220*scale, midx+220*scale, midy-120*scale, midy+120*scale
    title = title or ("Shared PCA trajectories" if pca else "Distance to own final state")
    svg = [f'<svg viewBox="0 0 530 310" role="img" aria-label="{title}">']
    for i in range(5):
        x, y = 60+i*110, 258-i*60
        xt = f"{xmin+(xmax-xmin)*i/4:.3g}" if pca else f"{25*i}%"
        svg.append(f'<path d="M{x} 18V258 M60 {y}H500" stroke="#e0e8ed"/>'
                   f'<text x="{x}" y="278" text-anchor="middle">{xt}</text>'
                   f'<text x="53" y="{y+4}" text-anchor="end">{ymin+(ymax-ymin)*i/4:.3g}</text>')
    for i, (name, path) in enumerate(lines):
        color = COLORS[i % len(COLORS)]
        if metric:
            commands = []
            move = True
            for x,y in path:
                if y is not None:
                    commands.append(f'{"M" if move else "L"}{60+440*x:.2f},{258-240*(y-ymin)/(ymax-ymin):.2f}')
                    if move:
                        commands.append("h.01")
                move = y is None
            svg.append(f'<path data-line="{i}" stroke="{color}" fill="none" stroke-width="1.6" '
                       f'stroke-linecap="round" d="{" ".join(commands)}"><title>{_text(name)}</title></path>')
            continue
        coords = [(60+440*(x-xmin)/(xmax-xmin), 258-240*(y-ymin)/(ymax-ymin)) for x,y in path]
        vertices = " ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
        x0,y0 = coords[0]
        x1,y1 = coords[-1]
        svg.append(f'<g data-line="{i}" stroke="{color}" fill="none"><title>{_text(name)}</title>'
                   f'<polyline points="{vertices}" stroke-width="1.6" stroke-linejoin="round" opacity=".85"/>'
                   f'<circle cx="{x0}" cy="{y0}" r="4" fill="white" stroke-width="2"/>'
                   f'<circle cx="{x1}" cy="{y1}" r="4" fill="{color}"/></g>')
    axis = "PC1 horizontal · PC2 vertical" if pca else "Observation progress"
    svg.append(f'<text x="280" y="303" text-anchor="middle">{axis}</text></svg>')
    return "<div><h3>" + title + "</h3>" + "".join(svg) + "</div>"


def _paths(report):
    if report.get("state_error"):
        return '<section><h2>Trajectories</h2>' + _text(report["state_error"]) + '</section>'
    paths = [(f'R{i} · {_text(r["variant"])}' + (f' / {n}' if len(r["trajectories"]) > 1 else ""), path)
             for i, r in enumerate(report["runs"], 1) for n, path in enumerate(r["trajectories"], 1)]
    if not paths:
        return '<section><h2>Trajectories</h2>Supply --states or --checkpoint to include state measurements.</section>'
    state = report["states"]
    legend = "".join(f'<label style="--line:{COLORS[i % len(COLORS)]}"><input type="checkbox" checked '
                     f'data-toggle="{i}">{label}</label>' for i, (label, _) in enumerate(paths))
    plots = _chart([(p["id"], p["coordinates"]) for _, p in paths], True)
    plots += _chart([(p["id"], [(v["progress"], v["distance"]) for v in p["records"]]) for _, p in paths], False)
    if state.get("diagnostics"):
        for key, title in (("cumulative_efficiency", "Cumulative path efficiency"),
                           ("median_velocity_per_second", "Median velocity per second"),
                           ("distance_change", "Signed distance change"),
                           ("stagnation_steps", "Steps since best distance")):
            plots += _chart([(p["id"], [(v["progress"], v[key]) for v in p["records"]])
                             for _, p in paths], False, title)
    metrics = []
    for label, path in paths:
        s = path["summary"]
        if path.get("dashboard"):
            label = f'<a href="{quote(path["dashboard"])}">{label} · Open diagnostics</a>'
        metrics.append([label + (" · prefix" if path["truncated"] else ""), path["observations"],
                        _number(s["total_path_length"]), f'{s["path_efficiency"]:.2%}' if s["path_efficiency"] is not None else "—",
                        _number(s["mean_step_length"]), _number(s["mean_velocity_per_second"]),
                        s["regression_steps"], s["recurrence_count"], s["longest_stagnation_steps"],
                        _duration(s["longest_stagnation_seconds"])])
    detail = _table(["Run", "States", "Length", "Efficiency", "Step", "Speed / s", "Increases", "Returns",
                     "Stall steps", "Stall time"], metrics)
    missing = ", ".join(f"R{i}" for i, r in enumerate(report["runs"], 1) if not r["trajectories"])
    warning = f'<div class="note">Missing state data for {missing}</div>' if missing else ""
    return f"""<section><h2>State trajectories</h2>
    <p class="small">PC1 and PC2 explain {sum(state["explained_variance_ratio"]):.1%} of variance.
    Distances use the full hidden state. Open circles mark starts and solid circles mark ends.</p>
    {warning}<div class="legend">{legend}</div><div class="grid">{plots}</div>{detail}
    <p class="small">A stall counts steps without a new minimum distance. Returns mark revisits to earlier states.
    Each curve ends at zero by definition, regardless of validation outcome. Missing timestamps limit speed and duration estimates.</p>
    <small>Aggregation {_text(state["aggregation"])} · checkpoint <code>{_text(state["checkpoint_sha256"])}</code></small></section>"""


def _runs(runs):
    outcomes, times, attempts, identities = [], [], [], []
    for i, r in enumerate(runs, 1):
        name = f'R{i} · {_text(r["variant"])}'
        def check(stage):
            item = r["checks"].get(stage, {})
            error = item.get("maximum_absolute_error")
            return _status(item.get("status")) + "<small>" + _text(item.get("failure_category") or _number(error)) + "</small>"
        replay = r.get("replay") or {}
        outcomes.append([name, _text(r["pair"]), _status(r["status"]), check("public"), check("private"),
                         _status(replay.get("outcome")) + "<small>" + _text(replay.get("original_failure_category") or "") + "</small>"])
        coverage = f'{_text(r["inference_invocations"])}/{_text(r["invocations"])}' if r["invocations"] else ""
        first_pass = _duration(r["first_public_pass_seconds"])
        if r["first_public_pass_seconds"] is None and len(r["trajectories"]) == 1:
            path = r["trajectories"][0]
            summary = path["summary"]
            elapsed = summary.get("first_public_pass_elapsed_seconds")
            if elapsed is not None and not path["truncated"]:
                prefix = "≈ " if summary["first_public_pass_elapsed_estimated"] else ""
                first_pass = prefix + _duration(elapsed) + "<small>from prompt</small>"
        times.append([name, _duration(r["duration_seconds"]), _duration(r["agent_seconds"]),
                      _duration(r["inference_seconds"]) + f'<small>{coverage}</small>', first_pass,
                      _text(r["tool_calls"]), r["invocation_timeouts"], r["protocol_errors"], r["debug_cycles"]])
        identities.append([f"R{i}", _text(r["run_id"]), _text(r["model"]), _text((r["prompt_sha256"] or "")[:12]),
                           _text((r["archive_sha256"] or "")[:12])])
        for j, p in enumerate(r["progress"]):
            errors = p["repeated_errors"]
            repeated = " · ".join(f"{_text(k)} × {_text(v)}" for k,v in errors.items()) if errors else ""
            deltas = " · ".join(f'{_text(k)} {m["error_change"]:+.3g}' for k,m in p["measurements"].items()
                                if m.get("error_change") is not None)
            attempts.append([f"R{i} / {j}", _duration(p["elapsed_seconds"]), _text(p["source_changed"]),
                             _text(p["repeated_commands"]), repeated or ("0" if errors is not None else "—"),
                             deltas or "—", _duration(p["seconds_since_improvement"])])
    body = '<section><h2>Validation</h2><p class="small">Original verdicts and maximum absolute error. Replays are separate from the original pass rates.</p>'
    body += _table(["Run", "Pair", "Outcome", "Public", "Private", "With replay"], outcomes) + "</section>"
    body += '<section><h2>Time and tool use</h2><p class="small">Inference coverage counts timed invocations. Agent time includes tool waits.</p>'
    body += _table(["Run","Elapsed","Agent","Inference","First public pass","Tools","Timeouts","Protocol errors","Debug cycles"], times) + "</section>"
    if attempts:
        body += '<section><h2>Continuation diagnostics</h2><p class="small">Attempt 0 is the initial invocation. Error changes use complete public maps.</p>'
        body += _table(["Run / attempt","Elapsed","Source changed","Repeated commands","Repeated errors","Error change","Since improvement"], attempts) + "</section>"
    return body + '<section><details><summary>Run identities</summary>' + _table(["Run","Directory","Model","Prompt SHA","Archive SHA"],identities) + "</details></section>"


def render(report):
    runs, groups = report["runs"], report["variants"]
    watching = report["watching"]
    updated = _text(report["generated_utc"][:19].replace("T", " "))
    title = "Experiment comparison"
    info = f"{len(runs)} completed runs · {updated} UTC" + (" · Refreshing every minute" if watching else "")
    refresh = '<meta http-equiv="refresh" content="60">' if watching else ""
    if runs:
        cards = "".join(_variant(name, v) for name, v in groups.items())
        content = f'<div class="grid">{cards}</div>' + _runs(runs) + _paths(report)
        content += '<section><h2>Median and interquartile range</h2><p class="small">Ranges show the 25th and 75th percentiles with at least two measurements. Inference medians require full timing coverage. Path statistics require one complete trajectory per run.</p>'
        content += _stats(groups) + "</section>"
    else:
        content = ("<section><h2>Waiting for the first result</h2>Completed runs will appear after final validation.</section>"
                   if watching else "<section><h2>No completed runs</h2>Check the harness log for startup errors.</section>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">{refresh}
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{STYLE}</style></head>
    <body><main><header><p class="eyebrow">AGENT STATE MODEL</p><h1>{title}</h1><p>{info}</p></header>
    {content}<footer class="small">A dash indicates unavailable or inapplicable evidence. Times are per clean run.</footer></main>
    <script>for(const box of document.querySelectorAll('[data-toggle]')) box.addEventListener('change', () => {{
      for(const line of document.querySelectorAll('[data-line]')) if(line.dataset.line === box.dataset.toggle)
        line.style.display = box.checked ? '' : 'none';
    }});</script></body></html>"""
