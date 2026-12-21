"""Clear a sandbox and prepare a fresh project from a validated tarball."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Iterable

from .run_deadline import RunDeadline


MANIFEST_NAME = ".agent-harness-project.json"
STAGE_PREFIX = ".agent-harness-project-"


def _name(value: str, *, root_entry: bool = False) -> str:
    if not isinstance(value, str) or not value or value.startswith("/") or "\\" in value or "\0" in value:
        raise ValueError(f"Unsafe tar archive path: {value!r}")
    parts = PurePosixPath(value).parts
    if ".." in parts:
        raise ValueError(f"Unsafe tar archive path: {value!r}")
    normalized = "/".join(part for part in parts if part != ".")
    if not normalized and not root_entry:
        raise ValueError(f"Unsafe tar archive path: {value!r}")
    return normalized


def _root_name(value: str) -> str:
    normalized = _name(value)
    if "/" in normalized or normalized == MANIFEST_NAME or normalized.startswith(STAGE_PREFIX):
        raise ValueError(f"Unsafe project cleanup root: {value!r}")
    return normalized


def _resolve_link(name: str, links: dict[str, str]) -> None:
    """Resolve a virtual symlink graph before writing any archive contents."""
    pending = deque(PurePosixPath(name).parts)
    resolved: list[str] = []
    followed = 0
    while pending:
        part = pending.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if not resolved:
                raise ValueError(f"Tar symlink escapes the sandbox: {name!r}")
            resolved.pop()
            continue
        resolved.append(part)
        target = links.get("/".join(resolved))
        if target is not None:
            followed += 1
            if followed > 100:
                raise ValueError(f"Cyclic or excessively nested tar symlink: {name!r}")
            resolved.pop()
            pending.extendleft(reversed(PurePosixPath(target).parts))


def _scan_archive(path: Path, deadline: RunDeadline | None = None) -> tuple[list[tarfile.TarInfo], list[str]]:
    """Validate member names, types, links, and complete regular-file payloads."""
    members: list[tarfile.TarInfo] = []
    entries: dict[str, tarfile.TarInfo] = {}
    links: dict[str, str] = {}
    roots: set[str] = set()
    try:
        with tarfile.open(path, "r:*") as archive:
            for member in archive:
                if deadline:
                    deadline.check()
                name = _name(member.name, root_entry=member.isdir())
                if not name:
                    continue
                root = _root_name(name.split("/", 1)[0])
                if name in entries:
                    if member.isdir() and entries[name].isdir():
                        continue
                    raise ValueError(f"Duplicate tar archive member: {name!r}")
                if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                    raise ValueError(f"Unsupported tar archive member type: {name!r}")
                member.name = name
                if member.issym():
                    target = member.linkname
                    if not target or target.startswith("/") or "\\" in target or "\0" in target:
                        raise ValueError(f"Unsafe tar symlink target: {name!r}")
                    links[name] = target
                if member.islnk():
                    member.linkname = _name(member.linkname)
                if member.isfile():
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ValueError(f"Missing tar archive file payload: {name!r}")
                    with stream:
                        while stream.read(1024 * 1024):
                            if deadline:
                                deadline.check()
                entries[name] = member
                members.append(member)
                roots.add(root)
    except (tarfile.TarError, EOFError) as exc:
        raise ValueError(f"Invalid project tarball {path}: {exc}") from exc
    if not members:
        raise ValueError(f"Project tarball is empty: {path}")
    for name, member in entries.items():
        if deadline:
            deadline.check()
        for parent in PurePosixPath(name).parents:
            entry = entries.get(str(parent))
            if entry is not None and not entry.isdir():
                raise ValueError(f"Tar member is nested below a non-directory: {name!r}")
        if member.issym():
            _resolve_link(name, links)
        elif member.islnk():
            seen = {name}
            target = member.linkname
            while True:
                if target in seen:
                    raise ValueError(f"Cyclic tar hardlink: {name!r}")
                seen.add(target)
                linked = entries.get(target)
                if linked is None or not (linked.isfile() or linked.islnk()):
                    raise ValueError(f"Tar hardlink has no regular-file target: {name!r}")
                if linked.isfile():
                    break
                target = linked.linkname
    return members, sorted(roots)


def inspect_project_tarball(source: Path, sandbox: Path, *, protected_paths: Iterable[Path] = (),
                            deadline: RunDeadline | None = None) -> dict:
    """Return the preparation plan without creating or removing any paths."""
    source = Path(source).expanduser().resolve()
    sandbox = Path(sandbox).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Initial project tarball does not exist: {source}")
    if sandbox == Path(sandbox.anchor) or sandbox == Path.home().resolve():
        raise ValueError(f"Refusing to use a filesystem root or home as the sandbox: {sandbox}")
    if sandbox.exists() and not sandbox.is_dir():
        raise ValueError(f"Sandbox path is not a directory: {sandbox}")
    if source.is_relative_to(sandbox):
        raise ValueError("Initial tarball must be stored outside sandbox_dir")
    for path in (Path(path).expanduser().resolve() for path in protected_paths):
        if path.is_relative_to(sandbox) or (path.is_dir() and sandbox.is_relative_to(path)):
            raise ValueError(f"Project cleanup would remove protected path {path}")
    copied = sandbox / source.name
    _root_name(source.name)
    _, roots = _scan_archive(source, deadline)
    if source.name in roots:
        raise ValueError("Tarball contains a top-level path matching its copied archive name")
    cleanup_paths = [str(path) for path in sorted(sandbox.iterdir())] if sandbox.exists() else []
    return {"source_tarball": str(source), "sandbox_dir": str(sandbox),
            "copied_tarball": str(copied), "project_roots": roots,
            "cleanup_scope": "sandbox_contents", "cleanup_paths": cleanup_paths,
            "notes": [], "prepared": False}


def _extract_staged(archive_path: Path, destination: Path, deadline: RunDeadline | None = None) -> None:
    # Manual extraction works on Python 3.10 and avoids version-dependent tar
    # extraction filters. Links are created only after all regular file writes.
    members, _ = _scan_archive(archive_path, deadline)
    directories: list[tuple[Path, tarfile.TarInfo]] = []
    hardlinks: list[tarfile.TarInfo] = []
    symlinks: list[tarfile.TarInfo] = []
    with tarfile.open(archive_path, "r:*") as archive:
        for member in members:
            if deadline:
                deadline.check()
            target = destination / member.name
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if member.isdir():
                target.mkdir(mode=0o700, exist_ok=True)
                directories.append((target, member))
            elif member.isfile():
                # TarInfo.offset_data remains valid when this archive is reopened.
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"Missing staged file payload: {member.name}")
                with stream, target.open("xb") as output:
                    while block := stream.read(1024 * 1024):
                        if deadline:
                            deadline.check()
                        output.write(block)
                target.chmod((member.mode & 0o777) | 0o600)
                os.utime(target, (member.mtime, member.mtime))
            elif member.islnk():
                hardlinks.append(member)
            else:
                symlinks.append(member)
    while hardlinks:
        pending = []
        for member in hardlinks:
            if deadline:
                deadline.check()
            target = destination / member.linkname
            if target.is_file() and not target.is_symlink():
                os.link(target, destination / member.name)
            else:
                pending.append(member)
        if len(pending) == len(hardlinks):
            raise ValueError("Unable to resolve staged tar hardlinks")
        hardlinks = pending
    for member in symlinks:
        if deadline:
            deadline.check()
        os.symlink(member.linkname, destination / member.name)
    for target, member in sorted(directories, key=lambda item: len(item[0].parts), reverse=True):
        target.chmod((member.mode & 0o777) | 0o700)
        os.utime(target, (member.mtime, member.mtime))


def _remove(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path)


def prepare_project(source: Path, sandbox: Path, *, protected_paths: Iterable[Path] = (),
                    deadline: RunDeadline | None = None) -> dict:
    """Stage a validated archive, clear the sandbox, then extract and install it."""
    plan = inspect_project_tarball(source, sandbox, protected_paths=protected_paths, deadline=deadline)
    source = Path(plan["source_tarball"])
    sandbox = Path(plan["sandbox_dir"])
    sandbox.mkdir(mode=0o700, parents=True, exist_ok=True)
    removed = []
    staging_parent = Path(tempfile.gettempdir()).resolve()
    if staging_parent.is_relative_to(sandbox):
        staging_parent = sandbox.parent
    with tempfile.TemporaryDirectory(prefix=STAGE_PREFIX, dir=staging_parent) as temporary:
        stage = Path(temporary)
        archive_directory = stage / "archive"
        archive_directory.mkdir(mode=0o700)
        staged_archive = archive_directory / source.name
        digest = hashlib.sha256()
        with source.open("rb") as stream, staged_archive.open("xb") as output:
            while block := stream.read(1024 * 1024):
                if deadline:
                    deadline.check()
                output.write(block)
                digest.update(block)
        staged_archive.chmod(0o600)
        _, staged_roots = _scan_archive(staged_archive, deadline)
        if staged_roots != plan["project_roots"]:
            raise ValueError("Initial project tarball changed during preparation")
        staged_manifest = stage / MANIFEST_NAME
        staged_manifest.write_text(json.dumps({"version": 1, "copied_tarball": source.name,
                                              "project_roots": plan["project_roots"]}, indent=2), encoding="utf-8")
        staged_manifest.chmod(0o600)
        for target in sorted(sandbox.iterdir()):
            if deadline:
                deadline.check()
            _remove(target)
            removed.append(str(target))
        _extract_staged(staged_archive, sandbox, deadline)
        if deadline:
            deadline.check()
        # External staging may be on a different filesystem from the sandbox.
        shutil.move(staged_archive, Path(plan["copied_tarball"]))
        shutil.move(staged_manifest, sandbox / MANIFEST_NAME)
    return {**plan, "prepared": True, "archive_sha256": digest.hexdigest(), "removed_paths": removed}
