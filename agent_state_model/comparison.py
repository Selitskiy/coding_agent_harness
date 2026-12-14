"""Descriptive distances, not claims of semantic or neural-state equivalence."""
from pathlib import Path

import torch


def _dtw(a, b):
    costs = torch.cdist(a, b).tolist()
    previous = [(float("inf"), 0)] * (len(b) + 1)
    previous[0] = (0., 0)
    for row in costs:
        current = [(float("inf"), 0)]
        for j, cost in enumerate(row, 1):
            best, steps = min(previous[j - 1], previous[j], current[j - 1])
            current.append((best + cost, steps + 1))
        previous = current
    total, steps = previous[-1]
    return total / steps


def compare_states(path: Path, first: str, second: str, max_points=512):
    if max_points < 2:
        raise ValueError("--max-points must be at least 2 to retain both endpoints")
    data = torch.load(path, map_location="cpu", weights_only=True)
    rows = {row["run_id"]: row for row in data["trajectories"]}
    if first not in rows or second not in rows:
        raise ValueError("Run IDs must match entries in the exported states file")
    a, b = rows[first]["h"], rows[second]["h"]
    sample = lambda x: x[torch.linspace(0, len(x) - 1, min(len(x), max_points)).round().long()]
    return {"first": first, "second": second, "checkpoint_sha256": data["checkpoint_sha256"],
            "final_state_euclidean": float(torch.linalg.vector_norm(a[-1] - b[-1])),
            "initial_state_euclidean": float(torch.linalg.vector_norm(a[0] - b[0])),
            "dtw_mean_euclidean": _dtw(sample(a), sample(b)),
            "original_lengths": [len(a), len(b)], "dtw_lengths": [min(len(a), max_points), min(len(b), max_points)],
            "note": "Distances describe this frozen predictive model; they do not establish true internal-state divergence or goal equivalence."}
