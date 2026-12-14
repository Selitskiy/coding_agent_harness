"""Experiment-group splits, masked scaling, full BPTT, checkpoints and export."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random

import torch
from torch import nn

from .model import AgentStateModel, objective, per_run_mean


def load_dataset(path: Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("schema_version") != 1 or not data.get("samples"):
        raise ValueError("Expected a nonempty schema_version=1 agent-state dataset")
    dimension = data.get("embedding", {}).get("dimension")
    for sample in data["samples"]:
        x = sample.get("x")
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != dimension or not torch.isfinite(x).all():
            raise ValueError(f"Invalid embeddings for {sample.get('run_id')}")
        for key in ("c0", "cf", "r0", "rf"):
            n = len(data["code_features" if key in {"c0", "cf"} else "result_features"])
            if sample[key].shape != (n,) or sample[key + "_mask"].shape != (n,):
                raise ValueError(f"Invalid {key} shape for {sample['run_id']}")
    return data


def split_samples(samples: list[dict], *, seed=7, validation_fraction=.2,
                  test_fraction=.2, split_by="run") -> dict[str, list[int]]:
    if not (0 <= validation_fraction < 1 and 0 <= test_fraction < 1 and validation_fraction + test_fraction < 1):
        raise ValueError("Validation/test fractions must be nonnegative and sum to less than 1")
    # Union related runs and any reused parent sessions before random splitting.
    parent = list(range(len(samples)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for index, sample in enumerate(samples):
        metadata = sample["metadata"]
        keys = [("run", sample["group_id"])]
        keys += [("session", sid) for sid in metadata.get("session_ids", []) if sid]
        if split_by == "task":
            keys.append(("task", metadata["task_key"]))
        for key in keys:
            if key in owners:
                parent[find(index)] = find(owners[key])
            else:
                owners[key] = index
    groups = {}
    for i in range(len(samples)):
        groups.setdefault(find(i), []).append(i)
    ordered = sorted(groups.values(), key=lambda group: samples[group[0]]["run_id"])
    random.Random(seed).shuffle(ordered)
    minimum = 1 + int(validation_fraction > 0) + int(test_fraction > 0)
    if len(ordered) < minimum:
        raise ValueError(f"Need {minimum} independent {split_by} groups; found {len(ordered)}. "
                         "Reduce validation/test fractions explicitly for a smoke run.")
    ntest = max(1, int(len(ordered) * test_fraction)) if test_fraction else 0
    nval = max(1, int(len(ordered) * validation_fraction)) if validation_fraction else 0
    if ntest + nval >= len(ordered):
        raise ValueError("Split fractions leave no training groups")
    flatten = lambda rows: [i for group in rows for i in group]
    return {"test": flatten(ordered[:ntest]), "validation": flatten(ordered[ntest:ntest + nval]),
            "train": flatten(ordered[ntest + nval:])}


def _log_transform(value):
    return value.sign() * torch.log1p(value.abs())


def fit_scaler(samples: list[dict]) -> dict:
    result = {}
    for modality, keys in (("code", ("c0", "cf")), ("result", ("r0", "rf"))):
        values = torch.stack([s[key] for s in samples for key in keys])
        mask = torch.stack([s[key + "_mask"] for s in samples for key in keys]) & torch.isfinite(values)
        values = _log_transform(torch.where(mask, values, 0.))
        count = mask.sum(0)
        mean = torch.where(mask, values, 0.).sum(0) / count.clamp_min(1)
        variance = torch.where(mask, (values - mean).square(), 0.).sum(0) / count.clamp_min(1)
        scale = variance.sqrt()
        scale = torch.where(scale > 1e-6, scale, 1.)
        result[modality] = {"mean": mean, "scale": scale, "observed_count": count}
    return result


def collate(samples: list[dict], scaler: dict, device="cpu") -> dict:
    length = max(s["x"].shape[0] for s in samples)
    x = torch.zeros(len(samples), length, samples[0]["x"].shape[1])
    for i, sample in enumerate(samples):
        x[i, :len(sample["x"])] = sample["x"]
    result = {"x": x.to(device), "lengths": torch.tensor([len(s["x"]) for s in samples], device=device)}
    for key in ("c0", "r0", "cf", "rf"):
        values = torch.stack([s[key] for s in samples])
        stats = scaler["code" if key in {"c0", "cf"} else "result"]
        # Features absent throughout training must not reappear as validation targets.
        mask = (torch.stack([s[key + "_mask"] for s in samples]) & torch.isfinite(values)
                & (stats["observed_count"] > 0))
        values = _log_transform(torch.where(mask, values, 0.))
        result[key] = torch.where(mask, (values - stats["mean"]) / stats["scale"], 0.).to(device)
        result[key + "_mask"] = mask.to(device)
    return result


def forward(model, batch):
    return model(batch["x"], batch["lengths"], batch["c0"], batch["r0"],
                 c0_mask=batch["c0_mask"], r0_mask=batch["r0_mask"])


def loss_for(out, batch, weights, message_loss):
    return objective(out, batch["x"], batch["cf"], batch["rf"], **weights,
                     message_loss=message_loss, cf_mask=batch["cf_mask"], rf_mask=batch["rf_mask"])


def _batches(indices, batch_size):
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


@torch.no_grad()
def evaluate(model, samples, indices, scaler, batch_size, device, weights, message_loss):
    if not indices:
        return None
    model.eval()
    # Boundary losses average only over runs containing an observed component.
    sums = {key: 0. for key in ("pred", "rec", "code", "result", "consistency")}
    counts = dict.fromkeys(sums, 0)
    for group in _batches(indices, batch_size):
        b = collate([samples[i] for i in group], scaler, device)
        _, losses = loss_for(forward(model, b), b, weights, message_loss)
        for key in sums:
            count = int(b["cf_mask" if key == "code" else "rf_mask"].any(1).sum()) if key in {"code", "result"} else len(group)
            sums[key] += float(losses[key]) * count
            counts[key] += count
    result = {key: sums[key] / max(1, counts[key]) for key in sums}
    result["total"] = sum(weights["w_" + key] * result[key] for key in sums)
    result["runs"] = len(indices)
    result["boundary_runs"] = {key: counts[key] for key in ("code", "result")}
    return result


@torch.no_grad()
def message_baselines(samples, training_indices, evaluation_indices, message_loss):
    # Equal-run mean, matching the sequence objective's weighting.
    center = torch.stack([samples[i]["x"][1:].mean(0) for i in training_indices]).mean(0)
    totals = {"persistence": 0., "training_mean": 0.}
    for i in evaluation_indices:
        x = samples[i]["x"]
        for key, pred in (("persistence", x[:-1]), ("training_mean", center.expand_as(x[1:]))):
            value = (1 - nn.functional.cosine_similarity(pred, x[1:], dim=-1)).mean() if message_loss == "cosine" else (pred - x[1:]).square().mean()
            totals[key] += float(value)
    return {key: value / len(evaluation_indices) for key, value in totals.items()} if evaluation_indices else None


def train(data: dict, output: Path, *, epochs=20, batch_size=4, hidden_dim=128,
          learning_rate=1e-3, seed=7, device="cpu", validation_fraction=.2,
          test_fraction=.2, split_by="run", init_mode="boundary", cell_type="gru",
          rnn_nonlinearity="tanh", feedback_mode="none", detach_feedback=False,
          explicit_prior=False, message_loss="mse", weights=None, threads=1,
          dataset_sha256="") -> dict:
    if epochs < 1 or batch_size < 1 or hidden_dim < 1 or threads < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs, batch size, hidden size, threads and learning rate must be positive")
    weights = weights or dict(w_pred=1., w_rec=.3, w_code=.1, w_result=.1, w_consistency=0.)
    if any(not math.isfinite(v) or v < 0 for v in weights.values()) or not any(weights.values()):
        raise ValueError("Loss weights must be finite and nonnegative, with at least one positive")
    if weights["w_consistency"] and not explicit_prior:
        raise ValueError("Consistency supervision requires --explicit-prior")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    samples = data["samples"]
    split = split_samples(samples, seed=seed, validation_fraction=validation_fraction,
                          test_fraction=test_fraction, split_by=split_by)
    scaler = fit_scaler([samples[i] for i in split["train"]])
    available = {"code": any(samples[i]["cf_mask"].any() for i in split["train"]),
                 "result": any(samples[i]["rf_mask"].any() for i in split["train"])}
    if not (weights["w_pred"] or weights["w_rec"] or weights["w_consistency"]
            or any(available[key] and weights["w_" + key] for key in available)):
        raise ValueError("No observed training targets for the selected objective")
    architecture = dict(message_dim=data["embedding"]["dimension"], code_dim=len(data["code_features"]),
                        result_dim=len(data["result_features"]), hidden_dim=hidden_dim, init_mode=init_mode,
                        cell_type=cell_type, rnn_nonlinearity=rnn_nonlinearity, feedback_mode=feedback_mode,
                        detach_feedback=detach_feedback, explicit_prior=explicit_prior, boundary_masks=True)
    model = AgentStateModel(**architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    split_ids = {key: [samples[i]["run_id"] for i in indices] for key, indices in split.items()}
    (output / "split.json").write_text(json.dumps({"seed": seed, "split_by": split_by, **split_ids}, indent=2) + "\n")
    best, best_epoch = float("inf"), 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(split["train"])
        random.Random(seed + epoch).shuffle(order)
        for group in _batches(order, batch_size):
            b = collate([samples[i] for i in group], scaler, device)
            optimizer.zero_grad(set_to_none=True)
            total, _ = loss_for(forward(model, b), b, weights, message_loss)
            if not torch.isfinite(total):
                raise ValueError("Nonfinite training loss")
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        training = evaluate(model, samples, split["train"], scaler, batch_size, device, weights, message_loss)
        validation = evaluate(model, samples, split["validation"], scaler, batch_size, device, weights, message_loss)
        history.append({"epoch": epoch, "train": training, "validation": validation})
        score = (validation or training)["total"]
        if score < best:
            best, best_epoch = score, epoch
            torch.save({"schema_version": 1, "model_state": model.state_dict(), "architecture": architecture,
                        "optimizer_state": optimizer.state_dict(), "epoch": epoch, "scaler": scaler,
                        "embedding": data["embedding"], "code_features": data["code_features"],
                        "result_features": data["result_features"], "split": split_ids,
                        "dataset_sha256": dataset_sha256, "seed": seed, "weights": weights,
                        "message_loss": message_loss, "torch_version": str(torch.__version__)}, output / "model.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
        print(f"epoch={epoch} train={training['total']:.6f}" + (f" validation={validation['total']:.6f}" if validation else ""), flush=True)
    saved = torch.load(output / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state"])
    metrics = {key: evaluate(model, samples, indices, scaler, batch_size, device, weights, message_loss)
               for key, indices in split.items()}
    metrics["message_baselines"] = {key: message_baselines(samples, split["train"], split[key], message_loss)
                                     for key in ("validation", "test")}
    metrics["best_epoch"] = best_epoch
    metrics["selection_split"] = "validation" if split["validation"] else "train"
    metrics["note"] = "Short-run predictive metrics do not establish recovery of the original agent's internal state."
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


@torch.no_grad()
def export_states(data: dict, checkpoint: Path, output: Path, *, device="cpu", threads=1) -> dict:
    torch.set_num_threads(threads)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("embedding", "code_features", "result_features"):
        if saved[key] != data[key]:
            raise ValueError(f"Checkpoint and dataset have incompatible {key}")
    model = AgentStateModel(**saved["architecture"]).to(device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    trajectories = []
    for sample in data["samples"]:
        b = collate([sample], saved["scaler"], device)
        out = forward(model, b)
        trajectories.append({"run_id": sample["run_id"], "group_id": sample["group_id"],
                             "h": out["h"][0].cpu(), "hf": out["hf"][0].cpu(),
                             "prediction_error": (out["pred"][0] - b["x"][0, 1:]).square().mean(-1).cpu(),
                             "provenance": sample["provenance"], "metadata": sample["metadata"]})
    result = {"schema_version": 1, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "trajectories": trajectories}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    return {"trajectories": len(trajectories), "output": str(output)}
