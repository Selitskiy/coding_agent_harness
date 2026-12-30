"""Persist the final CLI report without changing execution or validation outcomes."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from .completion_scores import aggregate_scores
from .numerical_summary import attach_result_summaries
from .run_diagnostics import comparison_rates


SUMMARY_FILENAME = "terminal_summary.txt"


def _atomic_write(path: Path, text: str) -> None:
    """Create a private replacement in the destination directory, then rename it."""
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def save_summary(run_dir: Path, text: str) -> Path:
    """Save inside an existing run directory; never create a separate output tree."""
    path = run_dir / SUMMARY_FILENAME
    _atomic_write(path, text)
    return path


def save_prompt_comparison(run_dir: Path, rows: list[dict]) -> Path:
    """Save the schedule through this run, so an interrupted comparison remains useful."""
    path = run_dir / "prompt-comparison.json"
    report = {"schema_version": 1, "runs": rows, "pass_rates": comparison_rates(rows)}
    _atomic_write(path, json.dumps(report, indent=2) + "\n")
    return path


def save_completion_scores(run_dir: Path, rows: list[dict]) -> Path:
    """Save the CLI schedule so far without updating previous run directories."""
    path = run_dir / "completion-scores.json"
    report = {"schema_version": 1, "runs": rows, "by_model": aggregate_scores(rows)}
    _atomic_write(path, json.dumps(report, indent=2) + "\n")
    return path


def record_summary_file(result: dict, path: Path) -> None:
    """Add the report path while preserving every other stored metadata field."""
    result["terminal_summary_file"] = str(path)
    attach_result_summaries(result)
    metadata_path = path.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Run metadata must be a JSON object")
    metadata["terminal_summary_file"] = str(path)
    if result.get("completion_scores_file"):
        metadata["completion_scores_file"] = result["completion_scores_file"]
    attach_result_summaries(metadata)
    _atomic_write(metadata_path, json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
