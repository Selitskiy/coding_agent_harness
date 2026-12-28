"""Read saved results only; never run agents, validators, or live workspace code."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import fnmatch
import hashlib
import json
import math
from pathlib import Path
from typing import Iterator

from .aggregation import aggregate
from .code_changes import aggregation_config, tool_records
from .diagnostics import seconds as valid_seconds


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
    timestamp: float | None = None


def _timestamp(value):
    """Use only time-zone-qualified transcript timestamps or unambiguous Unix times."""
    if type(value) in (int, float):
        if 10**12 <= value < 10**13:
            return value / 1000
        if 10**9 <= value < 10**10:
            return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                return parsed.timestamp()
        except (ValueError, OverflowError, OSError):
            pass
    return None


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
                yield Event(role, text.strip(), str(identity), str(session), line_number, str(path), tools,
                            _timestamp(e.get("timestamp")))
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


def first_public_pass(metadata):
    """The controller's clean-run clock includes setup and prior invocations."""
    attempts = metadata.get("attempts") or []
    for record in [metadata, *attempts]:
        if isinstance(record, dict):
            value = valid_seconds((record.get("public_progress") or {}).get("first_public_pass_seconds"))
            if value is not None:
                return value
    # Some controllers only saved the running elapsed time after each validation.
    for attempt in attempts or [metadata]:
        if isinstance(attempt, dict) and (attempt.get("validation") or {}).get("status") == "passed":
            return valid_seconds((attempt.get("public_progress") or {}).get("elapsed_seconds"))
    return None


def run_timeline(metadata):
    """Retain only outcome and timing fields. Never export private case details.

    created_utc on the root record often belongs to the last invocation.
    Agent and validator clocks are distinct. Keep estimated wall timestamps
    separate from measured clean-run offsets.
    """
    attempts = [a for a in metadata.get("attempts") or [metadata] if isinstance(a, dict)]
    events = []
    end = None
    for i, attempt in enumerate(attempts):
        if i:
            events.append(dict(kind="continuation", attempt=i, timestamp=_timestamp(attempt.get("created_utc"))))
        end = _timestamp(attempt.get("finished_utc"))
        if attempt.get("status") == "timeout":
            events.append(dict(kind="timeout", attempt=i, timestamp=end))
        for key, stage in (("validation", "public"), ("holdout_validation", "private")):
            check = attempt.get(key)
            if i == len(attempts)-1 and not check:
                check = metadata.get(key)
            status = (check or {}).get("status")
            if status in (None, "not_run", "skipped", "disabled", "planned"):
                continue
            duration = valid_seconds(check.get("duration_seconds"))
            measured = _timestamp(check.get("finished_utc"))
            end = measured if measured is not None else (
                end + duration if end is not None and duration is not None else None)
            if i+1 < len(attempts) and end is not None:
                next_start = _timestamp(attempts[i+1].get("created_utc"))
                if next_start is not None and end > next_start:
                    end = None
            progress = attempt.get("public_progress") or {}
            events.append(dict(kind=stage, status=status, attempt=i, timestamp=end,
                               estimated=measured is None, run_seconds=valid_seconds(progress.get("elapsed_seconds"))
                               if stage == "public" else None))
    events.append(dict(kind="finished", timestamp=end, estimated=True,
                       run_seconds=valid_seconds(metadata.get("duration_seconds"))))
    return events


def _same_observation(saved, replay):
    """Compare every constituent record, including continuation-spanning fragments."""
    for key in ("role", "source", "line", "additional_lines", "aggregation", "end_reason"):
        if saved.get(key) != replay.get(key):
            return False
    old, new = saved.get("members", []), replay.get("members", [])
    if not old or len(old) != len(new):
        return False
    for a, b in zip(old, new):
        if any(a.get(k) != b.get(k) for k in ("role", "source", "line", "identity", "session")):
            return False
        if a.get("timestamp") is not None and a["timestamp"] != b.get("timestamp"):
            return False
    return True


def _recover_observations(row, root, data, aggregation):
    """Replay logged observations in memory. Never replace embeddings or saved fragments."""
    meta, refs = row["metadata"], row["provenance"]
    if len(refs) < 2 or refs[0].get("role") != "prompt" or not refs[1].get("members"):
        return
    config = meta.get("aggregation") or aggregation or {}
    config = aggregation_config(config.get("mode", refs[1].get("aggregation", "identity")),
                                config.get("include"), config.get("exclude"))
    paths = _read_trajectories(root, data, config, timing_only=True)
    matched = next((t for t in paths if t.run_id == row["run_id"]), None)
    if matched is None:
        return
    for key in ("adapter_kind", "prompt_sha256", "session_ids", "normalized_events"):
        if meta.get(key) and matched.metadata.get(key) and meta[key] != matched.metadata[key]:
            return
    fresh = matched.provenance
    expected = meta.get("original_observations", len(refs)) if meta.get("truncated") else len(refs)
    if len(fresh) != expected or len(refs) > len(fresh):
        return
    if not all(_same_observation(old, new) for old, new in zip(refs[1:], fresh[1:])):
        return
    if any(old.get("timestamp") is not None and old["timestamp"] != new.get("timestamp")
           for old, new in zip(refs, fresh)):
        return
    # Commit only after checking the whole path. A missing timestamp remains missing.
    row["provenance"] = [{**old, "timestamp": new["timestamp"]} if "timestamp" in new else old
                         for old, new in zip(refs, fresh)]
    for key in ("timeline", "task_status", "duration_seconds", "first_public_pass_seconds"):
        if meta.get(key) is None:
            meta[key] = matched.metadata[key]
    if any(old.get("timestamp") is None and new.get("timestamp") is not None for old, new in zip(refs, fresh)):
        meta["timing_source"] = "matched_transcript"


def recover_timeline(row, results, aggregation=None, *, segmented=False):
    """Backfill legacy timing from the matching run only, without changing the export."""
    meta = row["metadata"]
    name = row.get("group_id", row["run_id"])
    start = row["provenance"][0].get("timestamp")
    missing = any(p.get("timestamp") is None for p in row["provenance"])
    if (("timeline" in meta and not missing) or not isinstance(name, str)
            or Path(name).name != name or name in ("", ".", "..")):
        return
    path = results / name / "metadata.json"
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        return
    try:
        data = read_json(path)
        if missing or segmented or name != row["run_id"]:
            _recover_observations(row, path.parent, data, aggregation)
            return
        first = (data.get("attempts") or [data])[0]
        if (not data.get("task_status") or not isinstance(first, dict)
                or start != _timestamp(first.get("created_utc"))):
            return
        meta.update(timeline=run_timeline(data), task_status=data["task_status"],
                    duration_seconds=data.get("duration_seconds"))
        if meta.get("first_public_pass_seconds") is None:
            meta["first_public_pass_seconds"] = first_public_pass(data)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        # Historical logs are optional. Malformed or moved records cannot supply timing.
        return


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
    return _read_trajectories(root, metadata, config, override, result_boundary, code_boundary)


def _read_trajectories(root, metadata, config, override=None, result_boundary=None, code_boundary=None,
                       *, timing_only=False):
    if metadata.get("status") not in {"completed", "nonzero_exit", "timeout", "interrupted", "launch_error", "agent_error",
                                      "validation_failed", "marker_not_found", "holdout_validation_failed"}:
        raise ValueError("run is still active or not finalized; prepare after finalization")
    kind = metadata.get("adapter_kind")
    if kind not in {"claude", "codex", "opencode"}:
        raise ValueError(f"unsupported adapter: {kind!r}")
    attempts = _attempts(metadata, root)
    if not attempts:
        raise ValueError("no attempt metadata")
    timeline = run_timeline(metadata)
    segments, notes, seen = [], [], set()
    texts, refs, session_ids, observations = [], [], set(), []
    current_session, prompt, prompt_source = "", "", ""
    previous_attempt = metadata
    previous_directory = root
    segment_start_attempt = metadata

    def finish(terminal: dict, directory: Path, final: bool, next_start=None):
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
            segment_events = timeline
            first_pass = first_public_pass(metadata)
            if segments or not final:
                # A resumed run can switch sessions. Never attach later validation
                # to an earlier segment or guess across an unknown session boundary.
                start = refs[0].get("timestamp")
                segment_events = [e for e in timeline if start is not None and e["timestamp"] is not None
                                  and e["timestamp"] >= start and (final or
                                  (next_start is not None and e["timestamp"] < next_start and e["kind"] != "finished"))]
                passed = next((e for e in timeline if e["kind"] == "public" and e.get("status") == "passed"), None)
                if passed not in segment_events:
                    first_pass = None
            segments.append(Trajectory(run_id, root.name, texts, refs, boundary,
                {"adapter_kind": kind, "model": metadata.get("model"),
                 "run_name": metadata.get("run_name"),
                 "prompt_sha256": (segment_start_attempt.get("prompt_sha256") if timing_only
                                   else hashlib.sha256(prompt.encode()).hexdigest()),
                 "prompt_source": prompt_source, "session_ids": sorted(session_ids),
                 "aggregation": config, "normalized_events": len(observations),
                 "task_status": metadata.get("task_status"), "duration_seconds": metadata.get("duration_seconds"),
                 "timeline": segment_events, "first_public_pass_seconds": first_pass,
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
            finish(previous_attempt, previous_directory, False, _timestamp(attempt.get("created_utc")))
            seen.clear()
        segment_start = not texts
        if segment_start:
            segment_start_attempt = attempt
            # Automatic visualization recovery needs only the saved prompt identity.
            # Do not open external prompt files or require the original config.
            if not timing_only:
                prompt, prompt_source = _prompt(attempt, raw, notes, root)
                if not prompt:
                    raise ValueError(f"missing historical prompt for {directory.name}")
            texts = ["[prompt]\n" + prompt]
            refs = [{"role": "prompt", "source": prompt_source, "line": 0}]
            if (stamp := _timestamp(attempt.get("created_utc"))) is not None:
                refs[0]["timestamp"] = stamp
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
