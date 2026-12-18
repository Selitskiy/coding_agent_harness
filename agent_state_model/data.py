"""Read saved results only; never run agents, validators, or live workspace code."""
from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import hashlib
import json
import math
from pathlib import Path
from typing import Iterator

from .aggregation import aggregate
from .code_changes import aggregation_config, tool_records


CODE_FEATURES = ["change.lines_added", "change.lines_removed", "change.files_created",
                 "change.files_modified", "change.files_deleted"]
RESULT_FEATURES = ["validation.passed", "validation.exit_code",
                   "validation.duration_seconds", "task.passed", "task.failed",
                   "task.conditional_success"]


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _content(value) -> str:
    """Select observation content, excluding usage, IDs, and retransmitted context."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(filter(None, (_content(block) for block in value)))
    if not isinstance(value, dict):
        return ""
    kind = value.get("type", "")
    if kind in {"tool_use", "server_tool_use"}:
        return f"[tool {value.get('name', '')}] {_canonical(value.get('input', {}))}"
    if kind == "tool_result":
        return "[tool_result] " + _content(value.get("content", ""))
    for key in ("text", "thinking", "content", "output"):
        if key in value:
            return _content(value[key])
    # Image bytes and encrypted reasoning are deliberately not text observations.
    return ""


@dataclass
class Event:
    role: str
    text: str
    identity: str = ""
    session: str = ""
    line: int = 0
    source: str = ""
    tools: list[dict] = field(default_factory=list)


def events(path: Path, kind: str, notes: list[str]) -> Iterator[Event]:
    """Normalize parent-session transcript or CLI events, using one source only."""
    session, step = "", ""
    malformed = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except ValueError:
                malformed += 1
                continue
            if not isinstance(e, dict):
                continue
            typ = e.get("type")
            role, text, identity = "", "", ""
            if kind == "claude":
                # Sidechains have their own timeline, not the parent's chronology.
                if e.get("isSidechain") or e.get("parent_tool_use_id"):
                    continue
                session = e.get("sessionId") or e.get("session_id") or session
                if typ in {"user", "assistant"}:
                    msg = e.get("message") or {}
                    if not isinstance(msg, dict):
                        continue
                    role, text = typ, _content(msg.get("content"))
                    content = msg.get("content")
                    if typ == "user" and isinstance(content, list) and content and all(
                            isinstance(block, dict) and block.get("type") == "tool_result" for block in content):
                        role = "tool"
                    identity = msg.get("id") or e.get("uuid") or ""
                elif typ == "system" and e.get("subtype") == "compact_boundary":
                    role, text = "context", "[context compaction]"
                    identity = e.get("uuid", "")
            elif kind == "codex":
                p = e.get("payload") or {}
                if not isinstance(p, dict):
                    continue
                if typ == "session_meta":
                    session = p.get("id") or p.get("session_id") or session
                elif typ == "response_item":
                    ptype = p.get("type", "")
                    identity = p.get("id") or p.get("call_id") or ""
                    if ptype == "message" and p.get("role") in {"user", "assistant"}:
                        role, text = p["role"], _content(p.get("content"))
                    elif ptype in {"function_call", "custom_tool_call"}:
                        role = "assistant"
                        text = f"[tool {p.get('name', '')}] " + _content(p.get("arguments", p.get("input", "")))
                    elif ptype in {"function_call_output", "custom_tool_call_output"}:
                        role, text = "tool", _content(p.get("output"))
                    elif ptype == "reasoning":
                        role = "assistant"
                        text = _content(p.get("summary")) or _content(p.get("content"))
                elif typ == "compacted":
                    # replacement_history is old context, not new behavior.
                    role, text = "context", "[context compaction] " + _content(p.get("message", ""))
                elif typ == "thread.started":
                    session = e.get("thread_id", session)
                elif typ == "item.completed":
                    item = e.get("item") or {}
                    if not isinstance(item, dict):
                        continue
                    identity = item.get("id", "")
                    itype = item.get("type")
                    if itype in {"agent_message", "reasoning"}:
                        role, text = "assistant", _content(item.get("text", ""))
                    elif itype in {"command_execution", "mcp_tool_call", "file_change"}:
                        role = "assistant"
                        text = f"[{itype}] " + _canonical({k: v for k, v in item.items() if k not in {"id", "type"}})
                # event_msg repeats response_item messages; do not count both.
            elif kind == "opencode":
                p = e.get("part") or {}
                if not isinstance(p, dict):
                    continue
                session = e.get("sessionID") or p.get("sessionID") or session
                if typ == "step_start":
                    step = p.get("id") or f"step-{line_number}"
                elif typ in {"text", "reasoning"}:
                    role, text = "assistant", _content(p.get("text", ""))
                    identity = step or p.get("messageID", "")
                elif typ == "tool_use":
                    state = p.get("state") or {}
                    if not isinstance(state, dict) or state.get("status") not in {"completed", "error"}:
                        continue
                    role = "assistant"
                    identity = step or p.get("messageID", "")
                    text = f"[tool {p.get('tool', '')}] {_canonical(state.get('input', {}))}"
                    text += "\n[tool_result] " + _content(state.get("output", state.get("error", "")))
            tools = tool_records(e, kind) if role else []
            if role and not text.strip() and tools:
                text = "[tool_result]"
            if role and text.strip():
                if not identity and e.get("ordinal") is not None:
                    identity = f"ordinal:{e['ordinal']}"
                yield Event(role, text.strip(), str(identity), str(session), line_number, str(path), tools)
    if malformed:
        notes.append(f"{path.name}: skipped {malformed} non-JSON or incomplete lines")


def _source(attempt: dict, directory: Path, kind: str) -> Path | None:
    """Resolve portable run-local files; never fall back to an external live store."""
    candidates = []
    recorded = attempt.get("transcript_file")
    if isinstance(recorded, str):
        candidates.append(directory / "telemetry" / Path(recorded).name)
    telemetry = directory / "telemetry"
    if not candidates and telemetry.is_dir():
        available = sorted(p for p in telemetry.glob("*.jsonl") if not p.is_symlink())
        if len(available) == 1:
            candidates.extend(available)
    candidates.append(directory / "stdout.txt")
    for path in candidates:
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory.resolve()):
            return path
    return None


def _attempts(metadata: dict, root: Path) -> list[tuple[dict, Path, Path]]:
    def local(recorded, fallback):
        parts = Path(recorded or "").parts
        if root.name in parts:
            position = len(parts) - 1 - parts[::-1].index(root.name)
            return root.joinpath(*parts[position + 1:])
        return fallback  # A moved/renamed run still uses the harness layout.

    result = []
    for index, attempt in enumerate(metadata.get("attempts") or [metadata]):
        if not isinstance(attempt, dict):
            continue
        retries = attempt.get("provider_attempts") or [attempt]
        origin = retries[0] if isinstance(retries[0], dict) else attempt
        directory = root if index == 0 else local(origin.get("run_dir"), root / f"continue-{index}")
        for retry_index, retry in enumerate(retries):
            if not isinstance(retry, dict):
                continue
            location = directory if retry_index == 0 else local(retry.get("run_dir"), directory / f"retry-{retry_index}")
            validation_directory = location
            if attempt.get("provider_attempts") and retry_index == len(retries) - 1:
                # The harness validates once after provider retries, storing
                # that report in the enclosing continuation's validation dir.
                # Earlier retries must not receive this later measurement.
                retry = {**retry, "validation": attempt.get("validation", {})}
                validation_directory = directory
            result.append((retry, location, validation_directory))
    return result


def _prompt(metadata: dict, initial_events: list[Event], notes: list[str], root=None) -> tuple[str, str]:
    saved = (metadata.get("state_capture") or {}).get("prompt")
    if root is not None and isinstance(saved, dict) and saved.get("status") == "complete":
        from agent_harness.source_capture import read_evidence
        try:
            raw = read_evidence(root, saved)
            if saved["sha256"] != metadata.get("prompt_sha256"):
                raise ValueError("Captured prompt does not match invocation metadata")
            return raw.decode("utf-8"), "verified_captured_prompt"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes.append("Captured prompt unavailable: " + str(exc))
    recorded, digest = metadata.get("prompt_file"), metadata.get("prompt_sha256")
    # Only a hash-verified prompt file is historical evidence. Config files change.
    if recorded and digest:
        path = Path(recorded).expanduser()
        try:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() == digest:
                return raw.decode("utf-8"), "verified_prompt_file"
        except (OSError, UnicodeError):
            pass
    users = []
    for event in initial_events:
        if event.role == "assistant":
            break
        if event.role == "user":
            users.append(event.text)
    if users:
        notes.append("Prompt recovered from logged user context; prompt file unavailable or hash differs")
        return "\n".join(users), "logged_user_context"
    return "", "missing"


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def default_boundaries(metadata: dict) -> dict:
    changes = (metadata.get("workspace_changes") or {}).get("overall") or {}
    metrics = metadata.get("metrics") or {}
    code = []
    for name in CODE_FEATURES:
        key = name.split(".")[-1]
        source = changes if key in changes else metrics
        coverage = (source.get("coverage") or {}).get(key)
        code.append(_number(source.get(key)) if coverage == "complete" else None)
    validation = metadata.get("validation") or {}
    status, task = validation.get("status"), metadata.get("task_status")
    result = [float(status == "passed") if status in {"passed", "failed", "timeout", "launch_error"} else None,
              _number(validation.get("exit_code")), _number(validation.get("duration_seconds"))]
    result.extend(float(task == key) if task in {"passed", "failed", "conditional_success"} else None
                  for key in ("passed", "failed", "conditional_success"))
    return {"c0": [None] * len(CODE_FEATURES), "r0": [None] * len(RESULT_FEATURES),
            "cf": code, "rf": result}


def load_boundary_file(path: Path | None) -> dict | None:
    if path is None:
        return None
    data = read_json(path)
    for name in ("code_features", "result_features"):
        values = data.get(name)
        if (not isinstance(values, list) or not values or
                not all(isinstance(v, str) and v for v in values) or len(set(values)) != len(values)):
            raise ValueError(f"{name} must be a nonempty list of unique feature names")
    if not isinstance(data.get("runs"), dict):
        raise ValueError("Boundary file must contain a runs object keyed by run folder name")
    return data


def boundaries(metadata: dict, run_id: str, override: dict | None) -> dict:
    if override is None:
        return default_boundaries(metadata)
    row = override["runs"].get(run_id, {})
    if not isinstance(row, dict):
        raise ValueError(f"Invalid boundary record for {run_id}")
    result = {}
    for key, dimension in (("c0", len(override["code_features"])), ("cf", len(override["code_features"])),
                           ("r0", len(override["result_features"])), ("rf", len(override["result_features"]))):
        vector = row.get(key, [None] * dimension)
        if not isinstance(vector, list) or len(vector) != dimension:
            raise ValueError(f"{run_id}.{key}: expected {dimension} values")
        if any(v is not None and _number(v) is None for v in vector):
            raise ValueError(f"{run_id}.{key}: values must be finite numbers or null")
        result[key] = vector
    return result


@dataclass
class Trajectory:
    run_id: str
    group_id: str
    texts: list[str]
    provenance: list[dict]
    boundaries: dict
    metadata: dict
    notes: list[str] = field(default_factory=list)


def read_run(root: Path, override: dict | None = None, *, aggregation="identity",
             code_change_include=None, code_change_exclude=None, result_boundary=None, code_boundary=None) -> list[Trajectory]:
    if override is not None and (result_boundary is not None or code_boundary is not None):
        raise ValueError("Custom --boundaries cannot be combined with a boundary provider")
    config = aggregation_config(aggregation, code_change_include, code_change_exclude)
    metadata = read_json(root / "metadata.json")
    if metadata.get("status") not in {"completed", "nonzero_exit", "timeout", "interrupted", "launch_error", "agent_error",
                                      "validation_failed", "marker_not_found", "holdout_validation_failed"}:
        raise ValueError("run is still active or not finalized; prepare after finalization")
    kind = metadata.get("adapter_kind")
    if kind not in {"claude", "codex", "opencode"}:
        raise ValueError(f"unsupported adapter: {kind!r}")
    attempts = _attempts(metadata, root)
    if not attempts:
        raise ValueError("no attempt metadata")
    segments, notes, seen = [], [], set()
    texts, refs, session_ids, observations = [], [], set(), []
    current_session, prompt, prompt_source = "", "", ""
    previous_attempt = metadata
    previous_directory = root
    segment_start_attempt = metadata

    def finish(terminal: dict, directory: Path, final: bool):
        nonlocal texts, refs, session_ids, observations
        if observations:
            fragments, references = aggregate(observations, config, metadata.get("workspace_root", metadata.get("cwd", "")))
            texts.extend(fragments)
            refs.extend(references)
            run_id = root.name if not segments else f"{root.name}#segment-{len(segments) + 1}"
            boundary = boundaries(terminal, root.name, override) if final else default_boundaries(terminal)
            if not final and override is not None:
                boundary = {key: [None] * len(override['code_features' if key in {'c0', 'cf'} else 'result_features'])
                            for key in ("c0", "r0", "cf", "rf")}
            result_metadata = {}
            code_metadata = {}
            if code_boundary is not None:
                boundary["c0"], boundary["cf"], code_metadata = code_boundary.load(
                    root, segment_start_attempt, previous_attempt if final else terminal)
            if result_boundary is not None:
                # The root summary can include cumulative code statistics. A
                # measured result belongs specifically to the endpoint attempt.
                boundary["r0"], boundary["rf"], result_metadata = result_boundary.load(
                    previous_attempt if final else terminal, root, directory)
            segments.append(Trajectory(run_id, root.name, texts, refs, boundary,
                {"adapter_kind": kind, "model": metadata.get("model"),
                 "run_name": metadata.get("run_name"), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                 "prompt_source": prompt_source, "session_ids": sorted(session_ids),
                 "aggregation": config, "normalized_events": len(observations),
                 **({"result_boundary": result_metadata} if result_metadata else {}),
                 **({"code_boundary": code_metadata} if code_metadata else {}),
                 "code_change_boundaries": sum(r["end_reason"] == "code_change" for r in references),
                 "task_key": (metadata.get("project_setup") or {}).get("archive_sha256", "") + ":" + hashlib.sha256(prompt.encode()).hexdigest()},
                list(notes)))
        texts, refs, session_ids, observations = [], [], set(), []

    for attempt, directory, validation_directory in attempts:
        if directory.is_symlink() or not directory.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"attempt directory is outside the saved run: {directory.name}")
        source = _source(attempt, directory, kind)
        if source is None:
            raise ValueError(f"missing transcript/CLI log for {directory.name}; refusing a trajectory with gaps")
        raw = list(events(source, kind, notes))
        session = next((e.session for e in raw if e.session), "") or attempt.get("session_id_hint", "")
        fresh = bool(texts and session and current_session and session != current_session)
        if fresh:
            finish(previous_attempt, previous_directory, False)
            seen.clear()
        segment_start = not texts
        if segment_start:
            segment_start_attempt = attempt
            prompt, prompt_source = _prompt(attempt, raw, notes, root)
            if not prompt:
                raise ValueError(f"missing historical prompt for {directory.name}")
            texts = ["[prompt]\n" + prompt]
            refs = [{"role": "prompt", "source": prompt_source, "line": 0}]
        if session:
            session_ids.add(session)
            current_session = session
        started = False
        for event in raw:
            signature = (event.session, event.role, event.identity,
                         hashlib.sha256((event.text + _canonical(event.tools)).encode()).hexdigest())
            # Only deduplicate records with stable IDs. Repeated identical tool
            # output without identity can be a real, meaningful repeated action.
            if event.identity and signature in seen:
                continue
            seen.add(signature)
            # Leading logged user context is represented by m0 exactly once.
            # Retain its identity so a later cumulative capture cannot replay it.
            if event.role == "assistant":
                started = True
            if segment_start and not started and event.role == "user":
                continue
            event.source = str(source.relative_to(root))
            observations.append(event)
        previous_attempt = attempt
        previous_directory = validation_directory
    finish(metadata, previous_directory, True)
    if not segments:
        raise ValueError("no usable observations after the prompt")
    return segments


def discover(results: Path, patterns: list[str] | None = None) -> list[Path]:
    if not results.is_dir():
        raise ValueError(f"Results directory does not exist: {results}")
    # Exactly one level: continuation/validation/latest metadata are not runs.
    return [p.parent for p in sorted(results.glob("*/metadata.json"))
            if not p.parent.is_symlink() and (not patterns or any(fnmatch.fnmatch(p.parent.name, pat) for pat in patterns))]
