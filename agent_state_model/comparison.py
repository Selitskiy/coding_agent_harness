"""Distances and explicit correspondences in the original hidden-state space."""
import math
from collections import deque
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch

from .diagnostics import DiagnosticOptions, align_events, seconds as valid_seconds, stall_intervals


def _state_matrix(values):
    if (not isinstance(values, torch.Tensor) or values.ndim != 2 or min(values.shape) < 1
            or not values.is_floating_point() or not torch.isfinite(values).all()):
        raise ValueError("Distances require nonempty finite floating-point state matrices")
    return values.detach().cpu().double()


def _states(a, b):
    a, b = _state_matrix(a), _state_matrix(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Compared trajectories must have the same hidden dimension")
    return a, b


def _recurrences(h, radius, window=256):
    """Closest prior state after an excursion. Keep memory bounded for long transcripts."""
    matches = [None] * len(h)
    block = min(window, 256)
    for start in range(2, len(h), block):
        stop, left = min(start + block, len(h)), max(0, start - window)
        costs = torch.cdist(h[start:stop], h[left:stop], compute_mode="donot_use_mm_for_euclid_dist")
        gaps = torch.arange(start, stop)[:, None] - torch.arange(left, stop)
        costs.masked_fill_((gaps < 2) | (gaps > window), float("inf"))
        nearest, indices = costs.min(1)
        for j in (nearest <= radius).nonzero().flatten().tolist():
            i = start + j
            # A run of near-identical points is a plateau, not a return.
            if torch.linalg.vector_norm(h[i] - h[i - 1]) > radius:
                matches[i] = int(indices[j]) + left
    return matches


def final_distance_series(h, time_axis="observation", *, provenance=None, first_public_pass_seconds=None,
                          options=DiagnosticOptions()):
    """Measure each exported observation against the last state of the same path."""
    if time_axis not in {"observation", "progress", "elapsed"}:
        raise ValueError("time-axis must be observation, progress or elapsed")
    h = _state_matrix(h)
    last = len(h) - 1
    values = torch.linalg.vector_norm(h - h[-1], dim=1)
    steps = torch.linalg.vector_norm(h.diff(dim=0), dim=1)
    length = steps.sum()
    if not torch.isfinite(values).all() or not torch.isfinite(length):
        raise ValueError("Nonfinite final-state distances or path length")
    peak = int(values.argmax())
    positive = steps[steps > 0]
    typical = float(torch.quantile(positive, .5)) if len(positive) else 0.
    radius = typical * options.recurrence_threshold
    if not math.isfinite(radius):
        raise ValueError("Nonfinite recurrence radius")
    recurrence = _recurrences(h, radius, options.recurrence_window)
    if provenance is not None and len(provenance) != len(h):
        raise ValueError("Observation times must align with the hidden states")
    provenance = provenance if provenance is not None else [{}] * len(h)
    times = [valid_seconds(p.get("timestamp")) for p in provenance]
    ordered = None not in times and all(a <= b for a, b in zip(times, times[1:]))
    requested = time_axis
    if time_axis == "elapsed" and not ordered:
        time_axis = "observation"
    displacements = torch.linalg.vector_norm(h - h[0], dim=1).tolist()
    travelled = 0.
    speeds = deque(maxlen=options.velocity_window)
    best, stagnant, age = float(values[0]), 0, 0.
    timed_steps = 0
    elapsed = timed_length = longest_age = 0.
    records = []
    for i, distance in enumerate(values.tolist()):
        progress = i / max(1, last)
        step = float(steps[i-1]) if i else None
        change = distance - records[-1]["distance"] if i else None
        seconds = speed = None
        if i:
            travelled += step
            delta = times[i]-times[i-1] if None not in (times[i], times[i-1]) else None
            if delta is not None and delta > 0:
                seconds = delta
                speed = step / seconds
                if not math.isfinite(speed):
                    raise ValueError("Nonfinite velocity")
                timed_steps += 1
                elapsed += seconds
                timed_length += step
            if distance < best:
                best, stagnant, age = distance, 0, 0.
            else:
                stagnant += 1
                age = age + delta if age is not None and delta is not None and delta >= 0 else None
                if age is not None:
                    longest_age = max(longest_age, age)
        speeds.append(speed)
        since_start = times[i]-times[0] if ordered else None
        position = {"observation": i, "progress": progress, "elapsed": since_start}[time_axis]
        records.append({"observation": i, "progress": progress, "distance": distance,
                        "elapsed_seconds": since_start, "best_distance": best,
                        "cumulative_efficiency": min(1., displacements[i]/travelled) if travelled else None,
                        "median_velocity_per_second": median(v for v in speeds if v is not None) if speed is not None else None,
                        "step_length": step, "step_seconds": seconds, "velocity_per_second": speed,
                        "distance_change": change, "regression": max(0., change) if i else None,
                        "stagnation_steps": stagnant, "stagnation_seconds": age if i else None,
                        "recurrence_observation": recurrence[i],
                        "position": position})
    valid_speeds = [r["velocity_per_second"] for r in records if r["velocity_per_second"]]
    high = float(torch.quantile(torch.tensor(valid_speeds, dtype=torch.double), .95)) if valid_speeds else None
    for r in records:
        r["high_velocity"] = high is not None and (r["velocity_per_second"] or 0) >= high
    summary = {"initial_distance": float(values[0]), "final_distance": float(values[-1]),
               "mean_distance": float(values.mean()), "maximum_distance": float(values[peak]),
               "maximum_observation": peak, "maximum_position": records[peak]["position"],
               "total_path_length": float(length),
               "mean_step_length": float(steps.mean()) if last else None,
               "maximum_step_length": float(steps.max()) if last else None,
               "mean_velocity_per_second": timed_length / elapsed if elapsed else None,
               "timed_steps": timed_steps,
               "velocity_p95": high,
               "regression_steps": sum((r["regression"] or 0) > 0 for r in records),
               "total_regression": sum(r["regression"] or 0. for r in records),
               "longest_stagnation_steps": max(r["stagnation_steps"] for r in records),
               "longest_stagnation_seconds": longest_age if last and ordered else None,
               "median_nonzero_step": typical, "recurrence_radius": radius, "recurrence_window": options.recurrence_window,
               "recurrence_count": sum(index is not None for index in recurrence),
               "first_public_pass_seconds": first_public_pass_seconds,
               "path_efficiency": min(1., float(values[0] / length)) if length > 0 else None}
    return {"alignment": "final", "metric": "euclidean", "space": "original_hidden",
            "hidden_dim": h.shape[1], "original_lengths": [len(h)], "reference_observation": last,
            "time_axis": time_axis, "interpolation": "none",
            "requested_time_axis": requested, "options": asdict(options),
            "axis_label": {"observation": "Original observation index", "progress": "Relative trajectory progress",
                           "elapsed": "Seconds since first exported observation"}[time_axis],
            "stagnation_unit": "seconds" if ordered else "steps",
            "stalls": stall_intervals(records, provenance, ordered, options),
            "records": records, "summary": summary}


def trajectory_metrics(row, time_axis="observation", options=DiagnosticOptions()):
    meta = row.get("metadata", {})
    provenance = row.get("provenance")
    result = final_distance_series(row["h"], time_axis, provenance=provenance, options=options,
                                  first_public_pass_seconds=valid_seconds(meta.get("first_public_pass_seconds"))
                                  if not meta.get("truncated") else None)
    times = [valid_seconds(p.get("timestamp")) for p in provenance or [{}] * len(row["h"])]
    events = align_events(row, times)
    result["events"] = events if options.validation_markers else []
    result["timing_source"] = meta.get("timing_source", "export" if any(t is not None for t in times) else "unavailable")
    # The clean-run clock and time from the first exported prompt have different
    # origins. Never feed a reconstructed offset into clean-run statistics.
    first = next((e for e in events if e["kind"] == "public" and e.get("status") == "passed"), None)
    elapsed = first["elapsed_seconds"] if first else None
    result["summary"].update(first_public_pass_elapsed_seconds=elapsed,
                             first_public_pass_elapsed_estimated=bool(first.get("estimated")) if elapsed is not None else None)
    return result


def dtw_alignment(a, b, max_points=512):
    """Global minimum-sum DTW with an explicit, monotone path of original indices.

    Allowed steps are diagonal, advance A, advance B. Equal-cost predecessors
    prefer fewer steps, then that order, preserving the previous score's rule.
    Every sampled input state participates; omitted states have no inferred match.
    """
    if max_points < 2:
        raise ValueError("DTW max-points must be at least 2 to retain both endpoints")
    a, b = _states(a, b)
    indices = lambda length: torch.linspace(0, length - 1, min(length, max_points)).round().long()
    ia, ib = indices(len(a)), indices(len(b))
    costs = torch.cdist(a[ia], b[ib], compute_mode="donot_use_mm_for_euclid_dist")
    if not torch.isfinite(costs).all():
        raise ValueError("Nonfinite pairwise distances")
    directions = [bytearray(len(ib)) for _ in ia]
    previous = [(float("inf"), 0)] * (len(ib) + 1)
    previous[0] = (0., 0)
    for i, row in enumerate(costs.tolist()):
        current = [(float("inf"), 0)]
        for j, cost in enumerate(row, 1):
            choices = (previous[j - 1], previous[j], current[j - 1])
            direction = min(range(3), key=lambda k: (*choices[k], k))
            best, steps = choices[direction]
            current.append((best + cost, steps + 1))
            directions[i][j - 1] = direction
        previous = current
    total, steps = previous[-1]
    path, i, j = [], len(ia) - 1, len(ib) - 1
    while True:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        direction = directions[i][j]
        i -= direction != 2
        j -= direction != 1
    path.reverse()
    return {"pairs": [(int(ia[i]), int(ib[j])) for i, j in path],
            "distances": [float(costs[i, j]) for i, j in path], "costs": costs,
            "a_indices": ia.tolist(), "b_indices": ib.tolist(),
            "total_cost": total, "mean_distance": total / steps}


def _dtw(a, b):
    return dtw_alignment(a, b, max_points=max(2, len(a), len(b)))["mean_distance"]


def distance_series(a, b, alignment="progress", points=201, dtw_max_points=512):
    """Curve records retain interpolation brackets, or exact DTW/index pairs."""
    if alignment not in {"progress", "dtw", "index"}:
        raise ValueError("Distance alignment must be progress, dtw or index")
    if points < 2 or dtw_max_points < 2:
        raise ValueError("Distance points and DTW max-points must be at least 2")
    a, b = _states(a, b)
    heatmap = None
    if alignment == "progress":
        positions = torch.linspace(0, 1, points, dtype=torch.float64)

        def interpolate(values):
            coordinate = positions * (len(values) - 1)
            lower, upper = coordinate.floor().long(), coordinate.ceil().long()
            weight = coordinate - lower
            vectors = values[lower] * (1 - weight[:, None]) + values[upper] * weight[:, None]
            return vectors, lower.tolist(), upper.tolist(), weight.tolist()

        va, al, au, aw = interpolate(a)
        vb, bl, bu, bw = interpolate(b)
        distances = torch.linalg.vector_norm(va - vb, dim=1).tolist()
        axis = "Relative exported trajectory progress"
    else:
        if alignment == "dtw":
            heatmap = dtw_alignment(a, b, dtw_max_points)
            pairs, distances = heatmap["pairs"], heatmap["distances"]
            axis = "DTW alignment position"
        else:
            pairs = [(i, i) for i in range(min(len(a), len(b)))]
            distances = torch.linalg.vector_norm(a[:len(pairs)] - b[:len(pairs)], dim=1).tolist()
            axis = "Original observation index (common range)"
        positions = range(len(pairs))
        al = au = [i for i, _ in pairs]
        bl = bu = [j for _, j in pairs]
        aw = bw = [0.] * len(pairs)
    records = [{"position": float(p), "distance": d, "a_lower": i, "a_upper": ii, "a_weight": w,
                "b_lower": j, "b_upper": jj, "b_weight": v}
               for p, d, i, ii, w, j, jj, v in zip(positions, distances, al, au, aw, bl, bu, bw)]
    values = torch.tensor(distances, dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite aligned distances")
    peak = int(values.argmax())
    summary = {"initial_state_euclidean": float(torch.linalg.vector_norm(a[0] - b[0])),
               "final_state_euclidean": float(torch.linalg.vector_norm(a[-1] - b[-1])),
               "curve_start_distance": distances[0], "curve_end_distance": distances[-1],
               "mean_distance": float(values.mean()), "maximum_distance": distances[peak],
               "maximum_position": records[peak]["position"]}
    result = {"alignment": alignment, "metric": "euclidean", "space": "original_hidden",
              "hidden_dim": a.shape[1], "original_lengths": [len(a), len(b)],
              "axis_label": axis, "records": records, "summary": summary,
              "interpolation": "linear_in_hidden_space" if alignment == "progress" else "none"}
    if heatmap:
        result["heatmap"] = heatmap
        result["dtw_max_points"] = dtw_max_points
        result["aligned_lengths"] = [len(heatmap["a_indices"]), len(heatmap["b_indices"])]
    return result


def compare_states(path: Path, first: str, second: str, max_points=512):
    if max_points < 2:
        raise ValueError("--max-points must be at least 2 to retain both endpoints")
    data = torch.load(path, map_location="cpu", weights_only=True)
    rows = {row["run_id"]: row for row in data["trajectories"]}
    if first not in rows or second not in rows:
        raise ValueError("Run IDs must match entries in the exported states file")
    a, b = _states(rows[first]["h"], rows[second]["h"])
    aligned = dtw_alignment(a, b, max_points)
    return {"first": first, "second": second, "checkpoint_sha256": data["checkpoint_sha256"],
            "final_state_euclidean": float(torch.linalg.vector_norm(a[-1] - b[-1])),
            "initial_state_euclidean": float(torch.linalg.vector_norm(a[0] - b[0])),
            "dtw_mean_euclidean": aligned["mean_distance"],
            "original_lengths": [len(a), len(b)], "dtw_lengths": [min(len(a), max_points), min(len(b), max_points)],
            "note": "Distances describe this frozen predictive model; they do not establish true internal-state divergence or goal equivalence."}
