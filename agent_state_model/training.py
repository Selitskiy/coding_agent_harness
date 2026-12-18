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
from .result_boundaries import result_boundary_config
from .code_boundaries import code_boundary_config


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


def fit_scaler(samples: list[dict], *, code_transform="signed_log_standardize", init_boundaries="both") -> dict:
    if code_transform not in {"signed_log_standardize", "identity"}:
        raise ValueError("Invalid code boundary transform")
    result = {}
    for modality, keys in (("code", ("c0", "cf")), ("result", ("r0", "rf"))):
        # Initial and final values share a scale. An excluded initial input
        # must not change the normalization of its corresponding target.
        if init_boundaries not in ("both", modality):
            keys = keys[1:]
        values = torch.stack([s[key] for s in samples for key in keys])
        mask = torch.stack([s[key + "_mask"] for s in samples for key in keys]) & torch.isfinite(values)
        count = mask.sum(0)
        if modality == "code" and code_transform == "identity":
            result[modality] = {"mean": torch.zeros(values.shape[1]), "scale": torch.ones(values.shape[1]),
                                "observed_count": count, "transform": "identity", "loss": "squared_l2"}
            continue
        values = _log_transform(torch.where(mask, values, 0.))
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
        values = torch.where(mask, values, 0.)
        if stats.get("transform") != "identity":
            values = _log_transform(values)
        result[key] = torch.where(mask, (values - stats["mean"]) / stats["scale"], 0.).to(device)
        result[key + "_mask"] = mask.to(device)
    result["code_loss"] = scaler["code"].get("loss", "mse")
    return result


def forward(model, batch):
    return model(batch["x"], batch["lengths"], batch["c0"], batch["r0"],
                 c0_mask=batch["c0_mask"], r0_mask=batch["r0_mask"])


def loss_for(out, batch, weights, message_loss):
    return objective(out, batch["x"], batch["cf"], batch["rf"], **weights,
                     message_loss=message_loss, cf_mask=batch["cf_mask"], rf_mask=batch["rf_mask"],
                     code_loss=batch.get("code_loss", "mse"))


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


@torch.no_grad()
def code_baseline(samples, indices, scaler, batch_size):
    total, count = 0., 0
    for group in _batches(indices, batch_size):
        batch = collate([samples[i] for i in group], scaler)
        mask = batch["c0_mask"] & batch["cf_mask"]
        observed = int(mask.any(1).sum())
        total += float(per_run_mean((batch["c0"] - batch["cf"]).square(), mask)) * observed
        count += observed
    return {"copy_c0": {"scaled_mse": total / count, "runs": count}} if count else None


@torch.no_grad()
def code_embedding_metrics(model, samples, indices, scaler, batch_size, device):
    totals = {key: dict(squared_l2=0., cosine_similarity=0., prediction_norm=0., target_norm=0., runs=0, cosine_runs=0)
              for key in ("model", "copy_c0")}
    model.eval()
    for group in _batches(indices, batch_size):
        batch = collate([samples[i] for i in group], scaler, device)
        for name, predicted in (("model", forward(model, batch)["cf"]), ("copy_c0", batch["c0"])):
            mask = batch["cf_mask"] & (batch["c0_mask"] if name == "copy_c0" else True)
            observed = mask.any(1)
            count = int(observed.sum())
            if not count:
                continue
            target = torch.where(mask, batch["cf"], 0.)
            predicted = torch.where(mask, predicted, 0.)
            prediction_norm, target_norm = predicted.norm(dim=1), target.norm(dim=1)
            cosine_valid = mask.all(1) & (prediction_norm > 1e-12) & (target_norm > 1e-12)
            metrics = totals[name]
            metrics["runs"] += count
            metrics["cosine_runs"] += int(cosine_valid.sum())
            metrics["squared_l2"] += float((predicted - target).square().sum(1)[observed].sum())
            metrics["prediction_norm"] += float(prediction_norm[observed].sum())
            metrics["target_norm"] += float(target_norm[observed].sum())
            metrics["cosine_similarity"] += float(nn.functional.cosine_similarity(predicted, target, dim=1)[cosine_valid].sum())
    result = {}
    for name, values in totals.items():
        count, cosine_count = values["runs"], values["cosine_runs"]
        result[name] = ({**{key: values[key] / count for key in ("squared_l2", "prediction_norm", "target_norm")},
                         "cosine_similarity": values["cosine_similarity"] / cosine_count if cosine_count else None,
                         "runs": count, "cosine_runs": cosine_count} if count else None)
    return result


@torch.no_grad()
def result_prediction_metrics(model, samples, indices, scaler, batch_size, device, energy_count):
    """Compare learned predictions with copying R0, with equal weight per run.

    Both use the same masked, scaled MSE as the terminal objective. Energy-only
    errors are additionally reported in the capture's original numerical units.
    """
    totals = {name: dict(scaled_mse=0., energy_mae=0., energy_mse=0., runs=0)
              for name in ("model", "reference_baseline")}
    model.eval()
    stats = scaler["result"]
    for group in _batches(indices, batch_size):
        batch = collate([samples[i] for i in group], scaler, device)
        predictions = {"model": forward(model, batch)["rf"], "reference_baseline": batch["r0"]}
        for name, predicted in predictions.items():
            mask = batch["rf_mask"] & (batch["r0_mask"] if name == "reference_baseline" else True)
            count = int(mask.any(1).sum())
            if not count:
                continue
            totals[name]["runs"] += count
            totals[name]["scaled_mse"] += float(per_run_mean((predicted - batch["rf"]).square(), mask)) * count
            predicted_log = (predicted[:, :energy_count].cpu().double() * stats["scale"][:energy_count]
                             + stats["mean"][:energy_count])
            raw_predicted = predicted_log.sign() * predicted_log.abs().expm1()
            if name == "reference_baseline":
                raw_predicted = torch.stack([samples[i]["r0"][:energy_count] for i in group]).double()
            raw_target = torch.stack([samples[i]["rf"][:energy_count] for i in group]).double()
            energy_mask = mask[:, :energy_count].cpu()
            error = raw_predicted - raw_target
            if not torch.isfinite(raw_predicted[energy_mask]).all():
                raise ValueError("Nonfinite energy prediction after inverse boundary scaling")
            totals[name]["energy_mae"] += float(per_run_mean(error.abs(), energy_mask)) * count
            totals[name]["energy_mse"] += float(per_run_mean(error.square(), energy_mask)) * count
    result = {}
    for name, values in totals.items():
        count = values["runs"]
        result[name] = ({"runs": count, "scaled_mse": values["scaled_mse"] / count,
                         "energy_mae": values["energy_mae"] / count,
                         "energy_rmse": math.sqrt(values["energy_mse"] / count)} if count else None)
    return result


def train(data: dict, output: Path, *, epochs=20, batch_size=4, hidden_dim=128,
          learning_rate=1e-3, seed=7, device="cpu", validation_fraction=.2,
          test_fraction=.2, split_by="run", init_mode="boundary", init_boundaries="both", cell_type="gru",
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
    available = {"code": any(samples[i]["cf_mask"].any() for i in split["train"]),
                 "result": any(samples[i]["rf_mask"].any() for i in split["train"])}
    if not (weights["w_pred"] or weights["w_rec"] or weights["w_consistency"]
            or any(available[key] and weights["w_" + key] for key in available)):
        raise ValueError("No observed training targets for the selected objective")
    architecture = dict(message_dim=data["embedding"]["dimension"], code_dim=len(data["code_features"]),
                        result_dim=len(data["result_features"]), hidden_dim=hidden_dim, init_mode=init_mode,
                        init_boundaries=init_boundaries, cell_type=cell_type,
                        rnn_nonlinearity=rnn_nonlinearity, feedback_mode=feedback_mode,
                        detach_feedback=detach_feedback, explicit_prior=explicit_prior, boundary_masks=True)
    model = AgentStateModel(**architecture).to(device)
    scaler = fit_scaler([samples[i] for i in split["train"]], init_boundaries=model.init_boundaries,
                        code_transform="identity" if code_boundary_config(data)["source"] == "source-embedding"
                        else "signed_log_standardize")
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
                        "aggregation": data.get("aggregation"),
                        "result_boundary": result_boundary_config(data),
                        "code_boundary": code_boundary_config(data),
                        "result_features": data["result_features"], "split": split_ids,
                        "dataset_sha256": dataset_sha256, "seed": seed, "weights": weights,
                        "message_loss": message_loss, "torch_version": str(torch.__version__)}, output / "model.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
        print(f"epoch={epoch} train={training['total']:.6f}" + (f" validation={validation['total']:.6f}" if validation else ""), flush=True)
    saved = torch.load(output / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state"])
    metrics = {key: evaluate(model, samples, indices, scaler, batch_size, device, weights, message_loss)
               for key, indices in split.items()}
    metrics["architecture"] = architecture
    metrics["weights"] = weights
    metrics["message_baselines"] = {key: message_baselines(samples, split["train"], split[key], message_loss)
                                     for key in ("validation", "test")}
    metrics["result_boundary"] = result_boundary_config(data)
    metrics["code_boundary"] = code_boundary_config(data)
    if metrics["code_boundary"]["source"] == "source-metrics":
        metrics["code_baselines"] = {key: code_baseline(samples, indices, scaler, batch_size) for key, indices in split.items()}
    elif metrics["code_boundary"]["source"] == "source-embedding":
        metrics["code_prediction"] = {
            key: code_embedding_metrics(model, samples, indices, scaler, batch_size, device) for key, indices in split.items()}
        metrics["code_baselines"] = {key: {"copy_c0": value["copy_c0"]} for key, value in metrics["code_prediction"].items()}
    if metrics["result_boundary"]["source"] == "fastcalo-cells":
        metrics["result_prediction"] = {
            key: result_prediction_metrics(model, samples, indices, scaler, batch_size, device,
                                           len(metrics["result_boundary"]["cell_ids"]))
            for key, indices in split.items()}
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
    if saved.get("aggregation") != data.get("aggregation"):
        raise ValueError("Checkpoint and dataset have incompatible aggregation; prepare and train with the same mode and filters")
    saved_result, data_result = result_boundary_config(saved), result_boundary_config(data)
    saved_code, data_code = code_boundary_config(saved), code_boundary_config(data)
    if ({"source-metrics", "source-embedding"} & {saved_code["source"], data_code["source"]}) and saved_code != data_code:
        raise ValueError("Checkpoint and dataset have incompatible code_boundary schema, reference or extractor; prepare and retrain")
    # Old custom-vector checkpoints had no source tag. Preserve their existing
    # named-feature compatibility while requiring an exact FastCalo goal match.
    if ("fastcalo-cells" in {saved_result["source"], data_result["source"]}
            and saved_result != data_result):
        raise ValueError("Checkpoint and dataset have incompatible result_boundary configuration or reference hash; prepare and retrain")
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
              "architecture": {"init_boundaries": "both", **saved["architecture"]},
              "weights": saved.get("weights"),
              "aggregation": data.get("aggregation"),
              "result_boundary": result_boundary_config(data),
              "code_boundary": code_boundary_config(data),
              "trajectories": trajectories}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    return {"trajectories": len(trajectories), "output": str(output)}
