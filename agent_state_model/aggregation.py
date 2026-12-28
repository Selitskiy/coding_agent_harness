"""Three observation units over the same filtered, deduplicated event sequence."""
from __future__ import annotations

from .code_changes import ChangeDetector


def aggregate(events, config: dict, workspace_root="") -> tuple[list[str], list[dict]]:
    mode = config["mode"]
    detector = ChangeDetector(config, workspace_root) if mode == "code-change" else None
    texts, provenance, members, parts, changes = [], [], [], [], []
    previous_identity, previous_session = None, ""

    def flush(reason):
        if not members:
            return
        roles = {m["role"] for m in members}
        reference = {"role": next(iter(roles)) if len(roles) == 1 else "mixed",
                     "source": members[0]["source"], "line": members[0]["line"],
                     "aggregation": mode, "end_reason": reason, "members": list(members)}
        if "timestamp" in members[-1]:
            reference["timestamp"] = members[-1]["timestamp"]
        # Legacy consumers can still follow the first source; members is the
        # authoritative list when a fragment spans multiple continuation files.
        additional = [m["line"] for m in members[1:] if m["source"] == reference["source"]]
        if additional:
            reference["additional_lines"] = additional
        if changes:
            reference["code_changes"] = list(changes)
        if detector and detector.waiting:
            reference["unresolved_edit_calls"] = len(detector.pending) + len(detector.processes)
        texts.append("\n".join(parts))
        provenance.append(reference)
        members.clear()
        parts.clear()
        changes.clear()

    for event in events:
        scope = event.session or event.source
        identity = (scope, event.role, event.identity) if event.identity else None
        if mode == "identity" and (identity is None or identity != previous_identity):
            flush("identity_change")
        if detector and previous_session and scope != previous_session:
            flush("session_change")
            detector = ChangeDetector(config, workspace_root)
        reference = {"role": event.role, "source": event.source, "line": event.line,
                     "identity": event.identity, "session": event.session}
        if event.timestamp is not None:
            reference["timestamp"] = event.timestamp
        member = {**reference, **({"tools": event.tools} if event.tools else {})}
        members.append(member)
        parts.append(f"[{event.role}]\n{event.text}")
        if mode == "none":
            flush("event")
        elif detector:
            changes.extend(detector.consume(event, reference))
            if changes and not detector.waiting:
                flush("code_change")
        previous_identity, previous_session = identity, scope
    flush("trajectory_end")
    return texts, provenance
