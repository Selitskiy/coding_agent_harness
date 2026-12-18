"""Preserve transcripts for a known session without consulting account credentials."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any


def _safe_file(path: Path, root: Path) -> bool:
    """Permit real files inside the configured store, including safe directory aliases."""
    return (not path.is_symlink() and path.is_file()
            and path.resolve().is_relative_to(root.resolve()))


def _first_session_meta(path: Path) -> dict[str, Any] | None:
    # Forked Codex rollouts include parent history and later session_meta records.
    # Only the first session_meta identifies the rollout's own thread.
    with path.open(encoding="utf-8", errors="replace") as fp:
        for line in fp:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "session_meta":
                payload = event.get("payload")
                return payload if isinstance(payload, dict) else None
    return None


def _parent_id(meta: dict[str, Any]) -> str | None:
    source = meta.get("source")
    if not isinstance(source, dict):
        return None
    subagent = source.get("subagent")
    if not isinstance(subagent, dict):
        return None
    spawn = subagent.get("thread_spawn")
    if not isinstance(spawn, dict):
        return None
    parent = spawn.get("parent_thread_id")
    return parent if isinstance(parent, str) else None


def _private_dir(path: Path, run_dir: Path) -> None:
    if path.is_symlink() or not path.resolve().is_relative_to(run_dir.resolve()):
        raise OSError(f"Unsafe transcript destination: {path}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    # mkdir's mode only applies to the leaf, so ensure all telemetry directories
    # have private permissions, including intermediate directories.
    current = path
    while current != run_dir:
        if current.is_symlink():
            raise OSError(f"Unsafe transcript destination: {current}")
        current.chmod(0o700)
        current = current.parent


def _copy(source: Path, destination: Path, run_dir: Path) -> None:
    _private_dir(destination.parent, run_dir)
    if destination.is_symlink():
        raise OSError(f"Unsafe transcript destination: {destination}")
    # Open with private mode before copying: umask must not briefly expose logs.
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(destination, flags, 0o600)
    with os.fdopen(fd, "wb") as out, source.open("rb") as src:
        os.fchmod(out.fileno(), 0o600)
        shutil.copyfileobj(src, out)


def _session_transcripts(kind: str, session_id: str | None,
                         env: dict[str, str]) -> dict[Path, Path]:
    """Map exact-session source files to paths relative to telemetry/."""
    if (kind not in {"claude", "codex"} or not isinstance(session_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", session_id)):
        return {}
    home = Path(env.get("HOME", str(Path.home()))).expanduser()
    if kind == "claude":
        config = Path(env.get("CLAUDE_CONFIG_DIR", str(home / ".claude"))).expanduser()
        root = config / "projects"
    else:
        config = Path(env.get("CODEX_HOME", str(home / ".codex"))).expanduser()
        root = config / "sessions"
    boundary = env.get("AGENT_HARNESS_TRANSCRIPT_ROOT")
    if boundary is not None and not root.resolve().is_relative_to(Path(boundary).resolve()):
        raise OSError("Managed transcript store resolves outside the experiment home")
    if kind == "claude":
        matches = [p for p in root.glob(f"*/{session_id}.jsonl") if _safe_file(p, root)]
    else:
        matches = [p for p in root.rglob(f"*{session_id}.jsonl")
                   if _safe_file(p, root)
                   and (_first_session_meta(p) or {}).get("id") == session_id]
    if not matches:
        return {}
    if len(matches) != 1:
        raise OSError(f"Multiple transcripts match session {session_id}")

    source = matches[0]
    target = Path(source.name)
    sources = {source: target}
    children_dir = target.with_suffix("") / "subagents"
    if kind == "claude":
        source_children = source.with_suffix("") / "subagents"
        for child in source_children.rglob("*.jsonl"):
            if _safe_file(child, root):
                sources[child] = children_dir / child.relative_to(source_children)
    else:
        candidates: dict[str, tuple[Path, str]] = {}
        for child in root.rglob("*.jsonl"):
            if child == source or not _safe_file(child, root):
                continue
            meta = _first_session_meta(child)
            parent = _parent_id(meta) if meta else None
            child_id = meta.get("id") if meta else None
            if parent and isinstance(child_id, str) and child_id != session_id:
                if child_id in candidates:
                    raise OSError(f"Multiple transcripts match child session {child_id}")
                candidates[child_id] = (child, parent)
        included = {session_id}
        while True:
            descendants = [(child_id, child) for child_id, (child, parent) in candidates.items()
                           if parent in included and child_id not in included]
            if not descendants:
                break
            for child_id, child in descendants:
                sources[child] = children_dir / child.name
                included.add(child_id)
    return sources


def _checkpoint_file(path: Path, *, kind: str = "codex", owner: str | None = None) -> tuple[dict, set[tuple[str, str]]]:
    """Snapshot complete lines only; a partial final line belongs to the next capture."""
    digest = hashlib.sha256()
    offset = 0
    responses = set()
    own_thread = None
    total_usage = None
    model_usage = None
    request_ids = set()
    claude_messages = {}
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        remaining = info.st_size
        while remaining:
            line = stream.readline(remaining)
            remaining -= len(line)
            if not line or not line.endswith(b"\n"):
                break
            digest.update(line)
            offset += len(line)
            try:
                event = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(event, dict):
                continue
            if kind == "claude":
                message = event.get("message")
                if event.get("type") == "assistant" and isinstance(message, dict) and isinstance(message.get("id"), str):
                    responses.add((owner, message["id"]))
                    model_usage = None
                    if isinstance(message.get("usage"), dict):
                        previous = claude_messages.setdefault(message["id"], {})
                        for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                            value = message["usage"].get(key)
                            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                                previous[key] = max(previous.get(key, 0), value)
                if event.get("type") == "api-request" and isinstance(event.get("id"), str):
                    request_ids.add(event["id"])
                    model_usage = None
                if event.get("type") == "result":
                    model_usage = event.get("modelUsage") if event.get("session_id") == owner else None
                continue
            if not isinstance(event.get("payload"), dict):
                continue
            payload = event["payload"]
            if event.get("type") == "session_meta" and own_thread is None:
                own_thread = payload.get("id")
            if event.get("type") == "event_msg" and payload.get("type") == "token_count":
                info_usage = payload.get("info")
                usage = info_usage.get("total_token_usage") if isinstance(info_usage, dict) else None
                if isinstance(usage, dict):
                    total_usage = usage
            identity = payload.get("response_id")
            owner = payload.get("thread_id") or own_thread
            if (event.get("type") == "token_usage_record" and isinstance(identity, str)
                    and isinstance(owner, str) and (own_thread is None or owner == own_thread)):
                responses.add((owner, identity))
    boundary = {"device": info.st_dev, "inode": info.st_ino, "offset": offset,
                "prefix_sha256": digest.hexdigest()}
    if total_usage is not None:
        boundary["total_token_usage"] = total_usage
    if isinstance(model_usage, dict) and model_usage:
        boundary["model_usage"] = model_usage
    if request_ids:
        boundary["request_ids"] = sorted(request_ids)
    if claude_messages:
        boundary["observed_usage"] = {key: sum(usage.get(key, 0) for usage in claude_messages.values())
                                      for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
    return boundary, responses


def _write_private(path: Path, data: bytes, run_dir: Path) -> None:
    _private_dir(path.parent, run_dir)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(data)


def checkpoint_transcripts(kind: str, session_id: str, env: dict[str, str],
                           run_dir: Path) -> dict | None:
    """Record an exact resume boundary before launch, including child response IDs."""
    if kind not in {"codex", "claude"}:
        return None
    sources = _session_transcripts(kind, session_id, env)
    if not sources:
        return None
    files = {}
    responses = set()
    for source in sources:
        owner = session_id if source == next(iter(sources)) else source.stem.removeprefix("agent-")
        files[str(source)], identities = _checkpoint_file(source, kind=kind, owner=owner)
        responses.update(identities)
    checkpoint = {"kind": kind, "session_id": session_id, "source": str(next(iter(sources))),
                  "files": files, "response_ids": sorted(responses)}
    if kind == "claude":
        checkpoint["request_ids"] = sorted({identity for info in files.values() for identity in info.get("request_ids", [])})
    before = files[checkpoint["source"]].get("total_token_usage")
    if before is not None:
        checkpoint["token_usage_before"] = before
    run_dir = Path(run_dir).absolute()
    _write_private(run_dir / "telemetry" / "checkpoint.json",
                   (json.dumps(checkpoint, indent=2) + "\n").encode(), run_dir)
    return checkpoint


def _delta(source: Path, boundary: dict | None) -> bytes:
    """Validate append-only history, then copy records after the complete-line boundary."""
    with source.open("rb") as stream:
        info = os.fstat(stream.fileno())
        offset = boundary["offset"] if boundary is not None else 0
        if boundary is not None:
            if (info.st_dev != boundary["device"] or info.st_ino != boundary["inode"]
                    or info.st_size < offset):
                raise OSError(f"Transcript was replaced or truncated: {source.name}")
            digest = hashlib.sha256()
            remaining = offset
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise OSError(f"Transcript was truncated: {source.name}")
                digest.update(chunk)
                remaining -= len(chunk)
            if digest.hexdigest() != boundary["prefix_sha256"]:
                raise OSError(f"Transcript history was rewritten: {source.name}")
        content = stream.read(max(0, info.st_size - offset))
    # Keep a trailing partial line: the metrics parser will mark its coverage
    # partial. The next checkpoint's complete-line offset will retain it too.
    return content


def preserve_transcript(kind: str, session_id: str | None, env: dict[str, str],
                        run_dir: Path, *, checkpoint: dict | None = None) -> Path | None:
    """Preserve an exact-session transcript, or invocation deltas after a checkpoint.

    Codex delta files carry a labeled session_meta context record so ownership
    remains explicit. Original historical activity is excluded. Source identity,
    length and prefix hash must match the pre-launch checkpoint.
    """
    sources = _session_transcripts(kind, session_id, env)
    if not sources:
        return None
    run_dir = Path(run_dir).absolute()
    if checkpoint is not None:
        if (checkpoint["kind"] != kind or checkpoint["session_id"] != session_id
                or checkpoint["source"] != str(next(iter(sources)))
                or not set(checkpoint["files"]).issubset(map(str, sources))):
            raise OSError("Checkpoint transcript identity changed or a transcript disappeared")
        # Validate every source before creating any delta, so a rewritten child
        # cannot leave a seemingly trustworthy root-only capture behind.
        deltas = {source: _delta(source, checkpoint["files"].get(str(source))) for source in sources}
        for source, relative in sources.items():
            content = deltas[source]
            if relative != next(iter(sources.values())) and not content:
                continue
            meta = _first_session_meta(source) if kind == "codex" else None
            context = ({"type": "session_meta", "payload": meta, "harness_context": True} if kind == "codex"
                       else {"type": "harness_context", "session_id": session_id})
            header = json.dumps(context) + "\n"
            _write_private(run_dir / "telemetry" / relative, header.encode() + content, run_dir)
    else:
        for source, relative in sources.items():
            _copy(source, run_dir / "telemetry" / relative, run_dir)
    return run_dir / "telemetry" / next(iter(sources.values()))
