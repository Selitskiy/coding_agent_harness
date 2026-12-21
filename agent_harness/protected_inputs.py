"""Prepare trusted, read-only input directories inside a strict workspace."""
from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from pathlib import Path

from .experiment_environment import ExperimentEnvironment, _managed_path
from .run_deadline import RunDeadline, RunTimeout


def _relative_path(value: str, *, filename: bool = False) -> Path:
    if not isinstance(value, str) or not value.strip() or "\0" in value or "\\" in value:
        raise ValueError("protected_input_files requires nonempty relative paths")
    path = Path(value)
    if (not path.parts or path.is_absolute() or ".." in path.parts or str(path) != value
            or (filename and len(path.parts) != 1)):
        raise ValueError(f"Invalid protected_input_files {'filename' if filename else 'directory'}: {value!r}")
    return path


def _digest(path: Path, deadline: RunDeadline | None, *, output=None) -> str:
    """Never follow a link or open a special file supplied in place of a trusted input."""
    _managed_path(Path(path.anchor), path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Protected input must be an independent regular file: {path}")
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not os.path.samestat(info, os.fstat(fd)):
            raise ValueError(f"Protected input changed while opening: {path}")
        while chunk := stream.read(1024 * 1024):
            if deadline:
                deadline.check()
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        after = os.fstat(fd)
        if (info.st_size, info.st_ctime_ns) != (after.st_size, after.st_ctime_ns):
            raise ValueError(f"Protected input changed while reading: {path}")
    return digest.hexdigest()


class ProtectedInputs:
    def __init__(self, configured: dict, base: Path, environment: ExperimentEnvironment):
        if not isinstance(configured, dict):
            raise ValueError("protected_input_files must map workspace directories to input specifications")
        self.environment = environment
        self.workspace = environment.workspace
        self.directories = {}
        self.identities = {}
        self.report = {"status": "planned", "directories": self.directories}
        writable = [Path(p) for p in environment.settings["validation_writable_paths"]]
        for name, spec in configured.items():
            relative = _relative_path(name)
            if not isinstance(spec, dict) or set(spec) - {"source_dir", "files", "read_only"}:
                raise ValueError("protected_input_files supports only source_dir, files, and read_only")
            if spec.get("read_only", True) is not True:
                raise ValueError("protected_input_files requires read_only=true")
            raw = spec.get("source_dir")
            if not isinstance(raw, str) or not raw.strip() or "\0" in raw:
                raise ValueError("protected_input_files.source_dir must be a nonempty path")
            source = Path(os.path.abspath(base / os.path.expandvars(os.path.expanduser(raw))))
            if source.is_relative_to(self.workspace):
                raise ValueError("Protected input sources must be outside the workspace")
            files = spec.get("files")
            if not isinstance(files, list) or not files:
                raise ValueError("protected_input_files.files must be a nonempty list of filenames")
            for file in files:
                _relative_path(file, filename=True)
            if len(set(files)) != len(files):
                raise ValueError("Duplicate protected input filename")
            for other in [*writable, *map(Path, self.directories)]:
                if relative.is_relative_to(other) or other.is_relative_to(relative):
                    raise ValueError(f"Protected directory {name} overlaps another protected or validation writable path")
            self.directories[name] = {"source_dir": str(source), "files": files, "read_only": True, "sha256": {}}
        environment.protected_input_dirs = [self.workspace / name for name in self.directories]

    def _files(self):
        for name, spec in self.directories.items():
            for filename in spec["files"]:
                yield spec, Path(spec["source_dir"]) / filename, self.workspace / name / filename

    def preflight(self, deadline: RunDeadline | None = None) -> None:
        """Pin all trusted content before any project reset."""
        for spec, source, target in self._files():
            self.environment._check_readonly(source)
            if any(target.parent.is_relative_to(p) or p.is_relative_to(target.parent)
                   for p in self.environment.blocks):
                raise ValueError(f"Protected input directory conflicts with blocked_paths: {target.parent}")
            spec["sha256"][source.name] = _digest(source, deadline)

    def prepare(self, deadline: RunDeadline) -> None:
        for directory in self.environment.protected_input_dirs:
            deadline.check()
            _managed_path(self.workspace, directory, mkdir=True)
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"Protected input directory is not a directory: {directory}")
            self.identities[directory] = info
        for spec, source, target in self._files():
            deadline.check()
            # Replace only the named entry. A stale symlink is never opened for writing.
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                try:
                    if _digest(source, deadline, output=output) != spec["sha256"][source.name]:
                        raise ValueError(f"Protected input changed after preflight: {source}")
                    output.flush()
                    os.fchmod(output.fileno(), 0o400)
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
        self.verify(deadline)
        self.report["status"] = "prepared"

    def verify(self, deadline: RunDeadline) -> None:
        for directory, identity in self.identities.items():
            _managed_path(self.workspace, directory)
            if not os.path.samestat(identity, directory.lstat()):
                raise ValueError(f"Protected input directory was replaced: {directory}")
        for spec, source, target in self._files():
            expected = spec["sha256"][source.name]
            for path in (source, target):
                if _digest(path, deadline) != expected:
                    raise ValueError(f"Protected input differs from the original: {path}")

    def check(self, deadline: RunDeadline) -> dict:
        try:
            self.verify(deadline)
        except RunTimeout:
            return {"status": "not_run", "reason": "Run expired during protected input verification"}
        except (OSError, ValueError) as exc:
            return {"status": "failed", "error": str(exc)}
        return {"status": "passed"}
