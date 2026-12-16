"""Persist the final CLI report without changing execution or validation outcomes."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from .numerical_summary import attach_result_summaries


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


def record_summary_file(result: dict, path: Path) -> None:
    """Add the report path while preserving every other stored metadata field."""
    result["terminal_summary_file"] = str(path)
    attach_result_summaries(result)
    metadata_path = path.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Run metadata must be a JSON object")
    metadata["terminal_summary_file"] = str(path)
    attach_result_summaries(metadata)
    _atomic_write(metadata_path, json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
