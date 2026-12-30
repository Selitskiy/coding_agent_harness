"""Shared FastCalo submission rules. Inspect names and file types without reading data."""
from __future__ import annotations

import os
from pathlib import Path
import stat


def project_root(workspace: Path) -> Path:
    project = workspace / "FCS-GPU-Cuda"
    return project if project.is_symlink() or project.is_dir() else workspace


def source_entries(root: Path, *, check_cmake: bool = False):
    """Yield project-relative names, sizes and violations in snapshot order."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Benchmark project root must be a real directory")

    def error(exc):
        raise exc

    count = total = 0
    # The agent may rename entries during a live check. Inspect each name
    # relative to its open parent, without following replacements.
    for directory, dirs, files, fd in os.fwalk(root, follow_symlinks=False, onerror=error):
        included = []
        for name in sorted(dirs):
            path = Path(directory) / name
            if stat.S_ISLNK(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                yield path.relative_to(root).as_posix(), 0, "directory symlink"
            elif name not in {".git", "__pycache__", "build", "_build", ".agent-harness"} and not name.startswith(("build_", "build-")):
                if check_cmake and name == "CMakeFiles":
                    yield path.relative_to(root).as_posix(), 0, "in-source CMake build"
                included.append(name)
        dirs[:] = included
        for name in sorted(files):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                kind = "symlink" if stat.S_ISLNK(info.st_mode) else "non-regular file"
                yield relative, 0, kind
                continue
            count += 1
            total += info.st_size
            if total > 256 * 1024 * 1024 or count > 20000:
                raise ValueError(f"Benchmark source snapshot exceeds its size limit at {relative!r}")
            problem = "in-source CMake build" if check_cmake and name == "CMakeCache.txt" else None
            yield relative, info.st_size, problem


def source_violations(project: Path) -> dict:
    """Keep full identities in memory so truncated diagnostic paths cannot share a timer."""
    problems = {}
    try:
        for relative, _, problem in source_entries(project, check_cmake=True):
            if problem:
                problems[problem, relative] = f"{problem} at {ascii(relative)[:512]}"
                if len(problems) == 20:
                    break
    except ValueError as exc:
        problems["snapshot", str(exc)] = str(exc)[:512]
    return problems


def check_source_integrity(project: Path) -> dict:
    """Return bounded, public diagnostics without opening source files or resolving link targets."""
    try:
        errors = list(source_violations(project).values())
        if len(errors) == 20:
            errors.append("Showing the first 20 violations. Recheck after fixing these paths.")
    except (OSError, RecursionError):
        # An incomplete scan fails final validation, but cannot establish persistence.
        errors = ["Cannot inspect project source entries"]
    return {"status": "failed" if errors else "passed", "errors": errors}
