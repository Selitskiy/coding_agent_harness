"""Distances and explicit correspondences in the original hidden-state space."""
from pathlib import Path

import torch


def _states(a, b):
    for values in (a, b):
        if (not isinstance(values, torch.Tensor) or values.ndim != 2 or min(values.shape) < 1
                or not values.is_floating_point() or not torch.isfinite(values).all()):
            raise ValueError("Distances require nonempty finite floating-point state matrices")
    if a.shape[1] != b.shape[1]:
        raise ValueError("Compared trajectories must have the same hidden dimension")
    return a.detach().cpu().double(), b.detach().cpu().double()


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
