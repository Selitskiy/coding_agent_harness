"""Separate detailed file changes from compact directory-level task metadata."""
from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path, PurePosixPath


FILES_CHANGED_FILENAME = "files_changed.json"
FILE_KEYS = ("files_created", "files_modified", "files_deleted")
TEXT_FILE_KEYS = ("text_files_created", "text_files_modified", "text_files_deleted")
LINE_KEYS = ("lines_added", "lines_removed")


def _directory_rows(summary: dict) -> list[dict] | None:
    if "files" not in summary:
        raise ValueError("Workspace summary has no per-file changes to split")
    records = summary["files"]
    if records is None:
        return None
    if not isinstance(records, list):
        raise ValueError("Workspace file changes must be an array or null")
    coverage = summary.get("coverage", {})
    if not isinstance(coverage, dict):
        raise ValueError("Workspace summary coverage must be an object")
    text_only = summary.get("loc_scope") == "utf8_text_only"
    text_file_keys = tuple(key for key in TEXT_FILE_KEYS if key in summary)
    uncertain_files = any(coverage.get(key) != "complete" for key in FILE_KEYS)
    directories: dict[str, dict] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Workspace file changes must contain objects")
        name = record.get("path")
        if not isinstance(name, str) or not name:
            raise ValueError("Workspace file changes require a relative file path")
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not path.name or path == PurePosixPath("."):
            raise ValueError(f"Unsafe workspace change path: {name!r}")
        change = record.get("change")
        if change not in ("created", "modified", "deleted"):
            raise ValueError(f"Unknown workspace file change: {change!r}")
        parent = path.parent.as_posix()
        row = directories.setdefault(parent, {
            "path": parent,
            **dict.fromkeys((*FILE_KEYS, *text_file_keys, *LINE_KEYS), 0),
            "coverage": {key: "partial" if uncertain_files else "complete"
                         for key in (*FILE_KEYS, *text_file_keys, *LINE_KEYS)},
            **({"loc_scope": "utf8_text_only", "loc_excluded_files": 0,
                "loc_excluded_by_reason": {}, "loc_unmeasured_files": 0} if text_only else {}),
        })
        excluded = text_only and record.get("line_coverage") == "excluded"
        if text_only:
            for key in ("loc_excluded_files", "loc_unmeasured_files"):
                row["coverage"][key] = "partial" if uncertain_files else "complete"
            if excluded:
                reason = record.get("loc_exclusion_reason")
                if not isinstance(reason, str) or not reason:
                    raise ValueError(f"Excluded LOC change requires a reason: {name!r}")
                row["loc_excluded_files"] += 1
                reasons = row["loc_excluded_by_reason"]
                reasons[reason] = reasons.get(reason, 0) + 1
            elif (record.get("line_coverage") != "complete"
                  or any(record.get(key) is None for key in LINE_KEYS)):
                row["loc_unmeasured_files"] += 1
        row["files_" + change] += 1
        text_file_key = "text_files_" + change
        if text_file_key in text_file_keys:
            is_text = record.get("is_text")
            if is_text is True:
                row[text_file_key] += 1
            elif is_text is not False:
                row["coverage"][text_file_key] = "partial"
        for key in LINE_KEYS:
            value = record.get(key)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                raise ValueError(f"Invalid {key} in workspace file change: {name!r}")
            if not excluded and (value is None or record.get("line_coverage") != "complete"):
                row["coverage"][key] = "partial"
            if value is not None:
                row[key] += value
    return [directories[path] for path in sorted(directories)]


def _directory_summary(summary: dict) -> dict:
    if not isinstance(summary, dict):
        raise ValueError("Workspace summaries must be objects")
    result = copy.deepcopy(summary)
    directories = _directory_rows(summary)
    del result["files"]
    result["directories"] = directories
    return result


def _compact_provenance(value):
    """Keep historical qualifications while moving individual-file lists out."""
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    result = {}
    for key, item in value.items():
        if isinstance(item, list) and "files" in key:
            result[key + "_count"] = len(item)
        elif isinstance(item, dict):
            result[key] = _compact_provenance(item)
        else:
            result[key] = copy.deepcopy(item)
    return result


def split_workspace_changes(report: dict) -> tuple[dict, dict]:
    """Return independent directory metadata and the original detailed report.

    Directory rows count only files directly inside that directory. This makes
    their totals additive without counting descendants at every ancestor level.
    A null file list remains unknown (``directories: null``), while an empty
    measured change list becomes ``directories: []``.
    """
    if not isinstance(report, dict):
        raise ValueError("Workspace changes must be an object")
    subdirectories = report.get("subdirectories", {})
    if not isinstance(subdirectories, dict):
        raise ValueError("Workspace subdirectories must be an object")
    file_report = copy.deepcopy(report)
    directory_report = copy.deepcopy(report)
    directory_report["overall"] = _directory_summary(report.get("overall"))
    directory_report["subdirectories"] = {
        name: _directory_summary(summary) for name, summary in subdirectories.items()
    }
    if "provenance" in report:
        directory_report["provenance"] = _compact_provenance(report["provenance"])
    return directory_report, file_report


def write_workspace_changes(report: dict, run_dir: Path) -> dict:
    """Write private file details atomically and return directory metadata.

    Errors propagate without replacing an existing detail artifact. Callers
    should retain their primary task outcome when handling collection failures.
    """
    directory_report, file_report = split_workspace_changes(report)
    run_dir = Path(run_dir)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir,
                                         prefix=".files-changed-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            os.fchmod(stream.fileno(), 0o600)
            json.dump(file_report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, run_dir / FILES_CHANGED_FILENAME)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    directory_report["files_changed_file"] = FILES_CHANGED_FILENAME
    return directory_report
