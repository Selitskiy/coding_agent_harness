"""Fresh, inspectable text archives for each preparation and saved experiment."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

from .data import Trajectory


def new_preparation() -> dict:
    """Identify this invocation, even when inputs and extractor code are unchanged."""
    now = datetime.now(timezone.utc)
    directory = Path(__file__).resolve().parent
    return {
        "id": now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex,
        "created_utc": now.isoformat(),
        "producer_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("data.py", "aggregation.py", "code_changes.py", "cli.py", "embeddings.py", "fragments.py",
                         "result_boundaries.py", "source_metrics.py", "source_embeddings.py", "code_boundaries.py",
                         "../agent_harness/source_capture.py", "../agent_harness/fastcalo_validation.py")
        },
    }


def write_message_fragments(run_dir: Path, trajectories: list[Trajectory],
                            embedded_lengths: list[int], preparation: dict,
                            embedding: dict) -> dict:
    """Publish fresh fragments, then remove older subfolders for this run only."""
    run_dir = run_dir.resolve()
    archive = run_dir / "message_fragments"
    if archive.is_symlink() or not archive.resolve().is_relative_to(run_dir):
        raise OSError(f"Unsafe fragment archive directory: {archive}")
    archive.mkdir(mode=0o700, exist_ok=True)
    # Concurrent preparations must not remove each other's unfinished exports.
    # Closing the descriptor releases the lock on success or on any exception.
    descriptor = os.open(archive / ".prepare.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "r+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        result = _write_message_fragments(run_dir, trajectories, embedded_lengths, preparation, embedding)
        generation = Path(result["file"]).parent
        for previous in archive.iterdir():
            if previous == generation:
                continue
            if previous.is_symlink():
                previous.unlink()  # Never follow an old entry outside this run.
            elif previous.is_dir():
                shutil.rmtree(previous)
        return result


def _write_message_fragments(run_dir: Path, trajectories: list[Trajectory],
                             embedded_lengths: list[int], preparation: dict,
                             embedding: dict) -> dict:
    """Archive all texts from the same parsed objects that supplied the embeddings.

    Each trajectory starts with m0. Full texts beyond an explicit embedding prefix
    limit remain inspectable, with included_in_dataset=False and no embedding row.
    The previous generation survives until both new files have been completed.
    Files become visible under their final names only after a complete write.
    """
    if not trajectories or len(trajectories) != len(embedded_lengths):
        raise ValueError("Fragment export requires one embedded length per trajectory")
    if len({t.run_id for t in trajectories}) != len(trajectories):
        raise ValueError("Fragment export requires unique trajectory IDs within a run")
    for trajectory, length in zip(trajectories, embedded_lengths):
        if (len(trajectory.texts) != len(trajectory.provenance)
                or not 1 <= length <= len(trajectory.texts)):
            raise ValueError(f"Invalid fragment/provenance/embedding lengths for {trajectory.run_id}")
    generation_id = preparation["id"]
    if not isinstance(generation_id, str) or not generation_id or Path(generation_id).name != generation_id or generation_id in {".", ".."}:
        raise ValueError("Invalid preparation ID")
    run_dir = run_dir.resolve()
    archive = run_dir / "message_fragments"
    if archive.is_symlink() or not archive.resolve().is_relative_to(run_dir):
        raise OSError(f"Unsafe fragment archive directory: {archive}")
    archive.mkdir(mode=0o700, exist_ok=True)
    generation = archive / generation_id
    generation.mkdir(mode=0o700, exist_ok=False)
    destination = generation / "fragments.jsonl"
    temporary = generation / ".fragments.jsonl.tmp"
    digest = hashlib.sha256()
    trajectory_entries = []
    count = 0
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        for trajectory, embedded_length in zip(trajectories, embedded_lengths):
            first_line = count + 1
            for i, (text, provenance) in enumerate(zip(trajectory.texts, trajectory.provenance)):
                record = {
                    "schema_version": 1,
                    "preparation_id": generation_id,
                    "run_id": trajectory.run_id,
                    "group_id": trajectory.group_id,
                    "observation_index": i,
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "included_in_dataset": i < embedded_length,
                    "embedding_index": i if i < embedded_length else None,
                    "aggregation": trajectory.metadata.get("aggregation", {"mode": "identity"}),
                    "provenance": provenance,
                }
                encoded = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                stream.write(encoded)
                digest.update(encoded)
                count += 1
            trajectory_entries.append({
                "run_id": trajectory.run_id,
                "first_line": first_line,
                "observations": len(trajectory.texts),
                "embedded_observations": embedded_length,
                "aggregation": trajectory.metadata.get("aggregation", {"mode": "identity"}),
                "result_boundary": trajectory.metadata.get("result_boundary"),
                "code_boundary": trajectory.metadata.get("code_boundary"),
                "boundaries": {
                    key: {"values": vector,
                          "dataset_mask": [value is not None and not (embedded_length < len(trajectory.texts) and key in {"cf", "rf"})
                                           for value in vector]}
                    for key, vector in trajectory.boundaries.items()
                },
            })
    os.replace(temporary, destination)
    code_exports = {}
    encoded_trajectories = []
    for trajectory, embedded_length in zip(trajectories, embedded_lengths):
        code = trajectory.metadata.get("code_boundary") or {}
        if code.get("configuration", {}).get("source") == "source-embedding":
            encoded_trajectories.append({"run_id": trajectory.run_id, "code_boundary": code,
                "boundaries": {key: {"embedding": trajectory.boundaries[key],
                    "dataset_mask": [value is not None and not (key == "cf" and embedded_length < len(trajectory.texts))
                                     for value in trajectory.boundaries[key]]} for key in ("c0", "cf")}})
    if encoded_trajectories:
        import torch
        export_file = generation / "code_embeddings.pt"
        export_tmp = generation / ".code_embeddings.pt.tmp"
        descriptor = os.open(export_tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            torch.save({"schema_version": 1, "preparation_id": generation_id,
                        "trajectories": encoded_trajectories}, stream)
        os.replace(export_tmp, export_file)
        code_exports = {"code_embeddings_file": str(export_file),
                        "code_embeddings_sha256": hashlib.sha256(export_file.read_bytes()).hexdigest()}
    manifest_file = generation / "manifest.json"
    result = {
        "preparation_id": generation_id,
        "group_id": run_dir.name,
        "file": str(destination),
        "manifest_file": str(manifest_file),
        "sha256": digest.hexdigest(),
        "observations": count,
        "embedded_observations": sum(embedded_lengths),
        "trajectories": trajectory_entries,
        **code_exports,
    }
    manifest = {
        "schema_version": 1,
        "preparation": preparation,
        "embedding": embedding,
        **result,
        "indexing": "observation_index and embedding_index are zero-based within run_id; first_line is one-based in fragments.jsonl",
    }
    temporary_manifest = generation / ".manifest.json.tmp"
    descriptor = os.open(temporary_manifest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary_manifest, manifest_file)
    if encoded_trajectories:
        # Keep CLI/dataset export descriptors compact; full vectors and boundary
        # provenance are already in manifest.json and code_embeddings.pt.
        result["trajectories"] = [{key: entry[key] for key in (
            "run_id", "first_line", "observations", "embedded_observations", "aggregation")}
            for entry in trajectory_entries]
    return result
