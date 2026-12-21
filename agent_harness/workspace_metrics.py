"""Measure net workspace changes without changing the working tree or Git index.

Git workspaces include tracked and non-ignored untracked files. Other workspaces
include all regular files and symlinks. ``.git`` and explicit exclusions are
always omitted. Symlinks are compared as links and are never followed. Line
counts include comments and blank lines in UTF-8 text. Binary, non-UTF-8,
symlink, and explicitly excluded paths remain in file counts but are outside
LOC scope. Unreadable or oversized text still makes line coverage partial.
"""
from __future__ import annotations

import codecs
import fnmatch
import hashlib
import os
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path, PurePosixPath
from typing import Iterable

from .run_deadline import RunDeadline, RunTimeout


LINE_KEYS = ("lines_added", "lines_removed")
FILE_KEYS = ("files_modified", "files_deleted", "files_created")
TEXT_FILE_KEYS = ("text_files_modified", "text_files_deleted", "text_files_created")
TEXT_LIMIT_BYTES = 8 * 1024 * 1024
LOC_COUNT_KEYS = ("loc_excluded_files", "loc_unmeasured_files")
LOC_SCOPE = "utf8_text_only"


def validate_loc_exclude_patterns(value: Iterable[str]) -> list[str]:
    """Validate sandbox-relative POSIX globs without touching the filesystem."""
    if isinstance(value, (str, bytes, dict)):
        raise ValueError("metrics_loc_exclude must be an array of relative glob patterns")
    try:
        patterns = list(value)
    except TypeError as exc:
        raise ValueError("metrics_loc_exclude must be an array of relative glob patterns") from exc
    result = []
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError("metrics_loc_exclude patterns must be nonempty strings")
        if (pattern.startswith("/") or ".." in PurePosixPath(pattern).parts
                or "\\" in pattern or "\0" in pattern):
            raise ValueError(f"metrics_loc_exclude pattern must stay inside the workspace: {pattern}")
        normalized = PurePosixPath(pattern).as_posix()
        if normalized == ".":
            raise ValueError("Use a glob such as ** to exclude all LOC paths")
        if normalized not in result:
            result.append(normalized)
    return result


def _glob_matches(parts: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    if not pattern:
        return not parts
    if pattern[0] == "**":
        return _glob_matches(parts, pattern[1:]) or bool(parts) and _glob_matches(parts[1:], pattern)
    return bool(parts) and fnmatch.fnmatchcase(parts[0], pattern[0]) and _glob_matches(parts[1:], pattern[1:])


def _loc_excluded(name: str, patterns: list[str]) -> bool:
    parts = PurePosixPath(name).parts
    for pattern in patterns:
        tokens = PurePosixPath(pattern).parts
        if len(tokens) == 1:
            if any(fnmatch.fnmatchcase(part, tokens[0]) for part in parts):
                return True
        # A trailing /** describes a directory and its descendants, not a file
        # whose basename merely happens to match the preceding directory glob.
        elif any(_glob_matches(parts[:length], tokens)
                 for length in range(1, len(parts) + (tokens[-1] != "**"))):
            return True
    return False


def _scopes(root: Path | None, subdirectories: dict[str, str | Path] | None, *,
            resolve_symlinks: bool = True) -> dict[str, str]:
    if subdirectories is None:
        return {}
    if not isinstance(subdirectories, dict):
        raise ValueError("Workspace subdirectories must map labels to directory paths")
    result = {}
    for label, value in subdirectories.items():
        if not isinstance(label, str) or not label.strip() or not isinstance(value, (str, Path)) or not str(value):
            raise ValueError("Workspace subdirectories must map nonempty labels to directory paths")
        path = Path(value)
        if root is None:
            result[label] = path.as_posix()
            continue
        candidate = path if path.is_absolute() else root / path
        resolved = candidate.resolve() if resolve_symlinks else Path(os.path.abspath(candidate))
        if not resolved.is_relative_to(root):
            raise ValueError(f"Workspace subdirectory must stay inside {root}: {value}")
        result[label] = resolved.relative_to(root).as_posix()
    return result


def _unknown_summary() -> dict:
    keys = (*LINE_KEYS, *FILE_KEYS, *TEXT_FILE_KEYS, *LOC_COUNT_KEYS)
    return {**dict.fromkeys(keys), "loc_scope": LOC_SCOPE, "loc_excluded_by_reason": None,
            "coverage": dict.fromkeys(keys, "unavailable"), "files": None}


def unavailable_workspace_changes(root: Path | None, subdirectories: dict[str, str | Path] | None = None,
                                  *, note: str | None = None,
                                  loc_exclude_patterns: Iterable[str] = ()) -> dict:
    """Describe unavailable file details without presenting an empty change list."""
    # The task may have replaced a formerly valid scope with an escaping link.
    # Unknown reports describe the original lexical paths without following it.
    root = Path(os.path.abspath(root)) if root is not None else None
    return _unavailable_report(root, _scopes(root, subdirectories, resolve_symlinks=False), note=note,
                               loc_exclude_patterns=validate_loc_exclude_patterns(loc_exclude_patterns))


def _unavailable_report(root: Path | None, scopes: dict[str, str], *, note: str | None = None,
                        loc_exclude_patterns: Iterable[str] = ()) -> dict:
    report = {"root": str(root) if root is not None else None, "overall": _unknown_summary(),
              "loc_exclude_patterns": list(loc_exclude_patterns),
              "subdirectories": {label: {"paths": [path], **_unknown_summary()}
                                 for label, path in scopes.items()}}
    if note:
        report["notes"] = [note]
    return report


def _in_scope(name: str, scope: str) -> bool:
    return scope == "." or name == scope or name.startswith(scope + "/")


def _summarize(files: list[dict], *, partial_files: bool) -> dict:
    values = {key: 0 for key in (*LINE_KEYS, *FILE_KEYS, *TEXT_FILE_KEYS)}
    reasons: dict[str, int] = {}
    unmeasured = 0
    for change in files:
        values["files_" + change["change"]] += 1
        if change["is_text"]:
            values["text_files_" + change["change"]] += 1
        for key in LINE_KEYS:
            if change[key] is not None:
                values[key] += change[key]
        if change["line_coverage"] == "excluded":
            reason = change["loc_exclusion_reason"]
            reasons[reason] = reasons.get(reason, 0) + 1
        elif change["line_coverage"] != "complete":
            unmeasured += 1
    partial_lines = partial_files or unmeasured > 0
    coverage = {key: "partial" if partial_files else "complete"
                for key in (*FILE_KEYS, *TEXT_FILE_KEYS, *LOC_COUNT_KEYS)}
    coverage.update({key: "partial" if partial_lines else "complete" for key in LINE_KEYS})
    return {**values, "loc_scope": LOC_SCOPE, "loc_excluded_files": sum(reasons.values()),
            "loc_excluded_by_reason": dict(sorted(reasons.items())), "loc_unmeasured_files": unmeasured,
            "coverage": coverage, "files": files}


@dataclass(frozen=True)
class _Entry:
    kind: str
    digest: str
    mode: int
    content: Path | None = None
    encoding_kind: str | None = None


class WorkspaceSnapshot:
    """Capture a private on-disk baseline, then compare it with ``finish()``.

    Call ``close()`` if the task exits before ``finish()``. Collection errors are
    returned as partial/unavailable coverage rather than raised to the caller.
    """

    def __init__(self, cwd: Path, exclude_paths: Iterable[Path] = (), *,
                 subdirectories: dict[str, str | Path] | None = None,
                 loc_exclude_patterns: Iterable[str] = (), deadline: RunDeadline | None = None):
        self.cwd = Path(cwd).resolve()
        self._subdirectories = _scopes(self.cwd, subdirectories)
        self._loc_exclude_patterns = validate_loc_exclude_patterns(loc_exclude_patterns)
        self._exclude = [Path(os.path.abspath(p if Path(p).is_absolute() else self.cwd / p))
                         for p in exclude_paths]
        self._notes: list[str] = []
        self._failed: set[str] = set()
        self._scan_failed = False
        self._scan_failed_paths: set[str] = set()
        self._enumeration_failed = False
        self._serial = 0
        self._result: dict | None = None
        self._tmp: tempfile.TemporaryDirectory | None = None
        self._baseline: dict[str, _Entry] = {}
        self._ignored_initial: set[str] = set()
        self._git = False
        self._baseline_deadline = deadline
        try:
            self._tmp = tempfile.TemporaryDirectory(prefix="agent-harness-workspace-")
            self._exclude.append(Path(self._tmp.name))
            if not self.cwd.is_dir():
                raise OSError("Workspace directory is unavailable")
            names = self._git_names()
            if names is not None:
                self._git = True
                ignored = self._git_names(ignored=True)
                self._ignored_initial = ignored or set()
            self._baseline = self._capture(names)
            if "." in self._scan_failed_paths and not self._baseline:
                self._result = self._unavailable()
                self.close()
        except OSError as exc:
            self._notes.append(f"Workspace baseline unavailable: {exc}")
            self._scan_failed = True
            self._result = self._unavailable()
            self.close()
        finally:
            # The final comparison must still preserve changes after timeout.
            self._baseline_deadline = None

    def _unavailable(self) -> dict:
        return {**{key: value for key, value in _unknown_summary().items() if key != "files"},
                "sources": ["workspace_snapshot"], "notes": list(self._notes),
                "workspace_changes": _unavailable_report(self.cwd, self._subdirectories,
                    loc_exclude_patterns=self._loc_exclude_patterns)}

    def _excluded(self, path: Path) -> bool:
        return ".git" in path.relative_to(self.cwd).parts or any(
            path == excluded or excluded in path.parents for excluded in self._exclude)

    def _git_names(self, *, ignored: bool = False) -> set[str] | None:
        args = ["git", "-C", str(self.cwd), "ls-files", "-z", "--exclude-standard"]
        args += ["--others", "--ignored"] if ignored else ["--cached", "--others"]
        timeout = min(10, self._baseline_deadline.check()) if self._baseline_deadline else 10
        try:
            proc = subprocess.run(args + ["--", "."], capture_output=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode:
            return None
        return {os.fsdecode(name) for name in proc.stdout.split(b"\0") if name}

    def _walk(self) -> Iterable[Path]:
        pending = [self.cwd]
        while pending:
            if self._baseline_deadline:
                self._baseline_deadline.check()
            directory = pending.pop()
            try:
                with os.scandir(directory) as entries:
                    for item in entries:
                        path = Path(item.path)
                        if self._excluded(path):
                            continue
                        if item.is_dir(follow_symlinks=False):
                            pending.append(path)
                        else:
                            yield path
            except OSError as exc:
                self._scan_failed = True
                self._scan_failed_paths.add(directory.relative_to(self.cwd).as_posix())
                self._notes.append(f"Unable to scan {directory}: {exc}")

    def _read_entry(self, path: Path) -> _Entry | None:
        name = path.relative_to(self.cwd).as_posix()
        try:
            info = path.lstat()
            mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISLNK(info.st_mode):
                target = os.fsencode(os.readlink(path))
                return _Entry("symlink", hashlib.sha256(target).hexdigest(), mode)
            if not stat.S_ISREG(info.st_mode):
                self._failed.add(name)
                self._notes.append(f"Unsupported workspace file type: {name}")
                return None
            self._serial += 1
            saved = Path(self._tmp.name) / str(self._serial)
            digest = hashlib.sha256()
            size = 0
            binary = False
            valid_utf8 = True
            decoder = codecs.getincrementaldecoder("utf-8")()
            with path.open("rb") as source, saved.open("wb") as dest:
                before = os.fstat(source.fileno())
                while block := source.read(1024 * 1024):
                    if self._baseline_deadline:
                        self._baseline_deadline.check()
                    digest.update(block)
                    size += len(block)
                    binary = binary or b"\0" in block
                    if valid_utf8 and not binary:
                        try:
                            decoder.decode(block, final=False)
                        except UnicodeDecodeError:
                            valid_utf8 = False
                    if size <= TEXT_LIMIT_BYTES:
                        dest.write(block)
                after = os.fstat(source.fileno())
            if valid_utf8 and not binary:
                try:
                    decoder.decode(b"", final=True)
                except UnicodeDecodeError:
                    valid_utf8 = False
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise OSError("File changed while capturing workspace")
            if size > TEXT_LIMIT_BYTES:
                saved.unlink()
                saved = None
            encoding_kind = "binary" if binary else "text" if valid_utf8 else "non_utf8"
            return _Entry("regular", digest.hexdigest(), mode, saved, encoding_kind)
        except RunTimeout:
            raise
        except FileNotFoundError:
            # Git lists tracked files deleted from the working tree as well.
            return None
        except OSError as exc:
            self._failed.add(name)
            self._notes.append(f"Unable to capture {name}: {exc}")
            return None

    def _capture(self, names: set[str] | None = None) -> dict[str, _Entry]:
        paths = self._walk() if names is None else (self.cwd / name for name in names)
        entries = {}
        for path in paths:
            if self._baseline_deadline:
                self._baseline_deadline.check()
            if self._excluded(path):
                continue
            # Cached Git paths may remain below a directory replaced by a link.
            # Do not follow that link to read files outside the workspace.
            if any(parent.is_symlink() for parent in path.parents if parent != self.cwd
                   and self.cwd in parent.parents):
                continue
            entry = self._read_entry(path)
            if entry is not None:
                entries[path.relative_to(self.cwd).as_posix()] = entry
        return entries

    @staticmethod
    def _text(entry: _Entry | None) -> tuple[list[str] | None, str]:
        if entry is None:
            return [], "text"
        if entry.kind != "regular":
            return None, entry.kind
        if entry.encoding_kind in ("binary", "non_utf8"):
            return None, entry.encoding_kind
        if entry.content is None:
            return None, "oversized"
        data = entry.content.read_bytes()
        if b"\0" in data:
            return None, "binary"
        try:
            return data.decode("utf-8").splitlines(keepends=True), "text"
        except UnicodeDecodeError:
            return None, "non_utf8"

    def _partial_scope(self, scope: str = ".") -> bool:
        if self._enumeration_failed:
            return True
        if any(_in_scope(name, scope) or _in_scope(scope, name) for name in self._failed):
            return True
        return any(_in_scope(path, scope) or _in_scope(scope, path) for path in self._scan_failed_paths)

    def _change(self, name: str, old: _Entry | None, new: _Entry | None) -> dict:
        change = "created" if old is None else "deleted" if new is None else "modified"
        record = {"path": name, "change": change, "lines_added": 0, "lines_removed": 0,
                  "line_coverage": "complete", "kind": "mode_only",
                  "is_text": any(entry is not None and entry.kind == "regular" and entry.encoding_kind == "text"
                                 for entry in (old, new))}
        if _loc_excluded(name, self._loc_exclude_patterns):
            record.update(lines_added=None, lines_removed=None, line_coverage="excluded",
                          loc_exclusion_reason="pattern", kind="pattern")
            return record
        if old and new and (old.kind, old.digest) == (new.kind, new.digest):
            return record
        try:
            before, old_kind = self._text(old)
            after, new_kind = self._text(new)
        except OSError as exc:
            before = after = None
            old_kind = new_kind = "unreadable"
            self._notes.append(f"Unable to compare text in {name}: {exc}")
        if old_kind in ("oversized", "unreadable") or new_kind in ("oversized", "unreadable"):
            record.update(lines_added=None, lines_removed=None, line_coverage="unavailable",
                          kind=old_kind if old_kind in ("oversized", "unreadable") else new_kind)
            return record
        if before is None or after is None:
            reason = old_kind if before is None else new_kind
            record.update(lines_added=len(after) if new is not None and after is not None else None,
                          lines_removed=len(before) if old is not None and before is not None else None,
                          line_coverage="excluded", loc_exclusion_reason=reason, kind=reason)
            return record
        record["kind"] = "text"
        for tag, a0, a1, b0, b1 in SequenceMatcher(None, before, after).get_opcodes():
            if tag in ("replace", "delete"):
                record["lines_removed"] += a1 - a0
            if tag in ("replace", "insert"):
                record["lines_added"] += b1 - b0
        return record

    def finish(self) -> dict:
        """Return net task changes and release the temporary baseline."""
        if self._result is not None:
            return self._result
        if self._tmp is None:
            self._notes.append("Workspace snapshot was closed before comparison")
            return self._unavailable()
        try:
            names = None
            if self._git:
                names = self._git_names()
                if names is None:
                    # Fall back to scanning instead of losing every file count.
                    self._scan_failed = True
                    self._enumeration_failed = True
                    self._notes.append("Git file enumeration failed at task end")
                else:
                    # Preserve baseline scope if ignore rules changed during work.
                    names = (names - self._ignored_initial) | self._baseline.keys()
            current = self._capture(names)
            files = []
            for name in sorted(self._baseline.keys() | current.keys()):
                if name in self._failed or any(_in_scope(name, path) for path in self._scan_failed_paths):
                    continue
                old, new = self._baseline.get(name), current.get(name)
                if old and new and (old.kind, old.digest, old.mode) == (new.kind, new.digest, new.mode):
                    continue
                files.append(self._change(name, old, new))
            overall = _summarize(files, partial_files=self._partial_scope())
            scopes = {label: {"paths": [path], **_summarize(
                [change for change in files if _in_scope(change["path"], path)],
                partial_files=self._partial_scope(path))} for label, path in self._subdirectories.items()}
            if overall["loc_excluded_files"]:
                self._notes.append("LOC measures UTF-8 text only; binary, non-UTF-8, symlink, and configured-pattern changes are reported separately")
            if overall["loc_unmeasured_files"]:
                self._notes.append("Some text changes could not be measured: files are unreadable or exceed the 8 MiB text-diff limit")
            self._result = {**{key: value for key, value in overall.items() if key != "files"},
                            "sources": ["workspace_snapshot"], "notes": list(self._notes),
                            "workspace_changes": {"root": str(self.cwd), "overall": overall,
                                                  "loc_exclude_patterns": list(self._loc_exclude_patterns),
                                                  "subdirectories": scopes}}
        except OSError as exc:
            self._notes.append(f"Workspace comparison unavailable: {exc}")
            self._result = self._unavailable()
        finally:
            self.close()
        return self._result

    def close(self) -> None:
        if self._tmp is not None:
            temporary = self._tmp
            self._tmp = None
            try:
                temporary.cleanup()
            except OSError as exc:
                self._notes.append(f"Unable to remove temporary workspace snapshot: {exc}")
