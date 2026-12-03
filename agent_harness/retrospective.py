"""Audit saved OpenCode FastCalo tool results without rerunning old workspaces."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .runner import RECOVERY_STATUSES


ASSESSMENT_BASIS = "recorded_agent_tool_validation"
PASS_MESSAGE = "FastCalo validation passed: CUDA and mandatory OpenMP simulations completed."
REASON = ("Recorded validator passed during the run; cleanup and post-termination validation "
          "were not verified")
BACKUP_SUFFIX = ".before-retrospective"


def _invokes_validator(command: str, validator: str) -> bool:
    """Recognize an actual shell invocation, excluding quoted/echoed commands."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
        lexer.whitespace_split = True
        lexer.commenters = ""
        tokens = list(lexer)
    except ValueError:
        return False
    segment = []
    for token in [*tokens, ";"]:
        if token and all(char in ";&|()" for char in token):
            while segment and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", segment[0]):
                segment.pop(0)
            if (len(segment) >= 2 and Path(segment[0]).name in {"bash", "sh"}
                    and segment[1] == validator):
                return True
            segment = []
        else:
            segment.append(token)
    return False


def find_evidence(result: dict, stdout_path: Path) -> dict | None:
    """Require the configured validator, root-session tool output and explicit RC=0."""
    validation = result.get("validation") or {}
    argv = validation.get("argv_redacted") or []
    validators = [arg for arg in argv if isinstance(arg, str) and Path(arg).is_absolute()
                  and Path(arg).name == "fastcalo.sh"]
    session_id = (result.get("parsed_output") or {}).get("session_id")
    if len(validators) != 1 or not session_id:
        return None
    validator = validators[0]
    evidence = None
    digest = hashlib.sha256()
    with stdout_path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                event = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                continue
            if (not isinstance(event, dict) or event.get("type") != "tool_use"
                    or event.get("sessionID") != session_id or event.get("parent_tool_use_id")):
                continue
            part = event.get("part") or {}
            state = part.get("state") or {}
            command = (state.get("input") or {}).get("command", "")
            if (part.get("tool") not in {"bash", "shell"}
                    or not isinstance(command, str) or not _invokes_validator(command, validator)):
                continue
            # A later failing, incomplete or ambiguous validation supersedes
            # any earlier pass in the same run.
            evidence = None
            if state.get("status") != "completed":
                continue
            metadata = state.get("metadata") or {}
            execution = metadata.get("metadata") or {}
            # A trailing echo/grep/tail can make the shell exit zero even when
            # validation failed. Require the validator's separately printed RC.
            if execution.get("status") != "completed" or execution.get("exit") != 0:
                continue
            output = "\n".join(item.get("text", "") for item in metadata.get("content", [])
                               if isinstance(item, dict) and item.get("type") == "text")
            codes = re.findall(r"(?m)^(?:VALIDATOR_EXIT=|GRADER RC=)(-?\d+)\s*$", output)
            passed = re.search(r"(?m)^(?:\d+:)?" + re.escape(PASS_MESSAGE) + r"\s*$", output)
            if not codes or any(int(code) != 0 for code in codes) or not passed:
                continue
            evidence = {"source": "stdout.txt", "line": number, "event_type": "tool_use",
                        "event_sha256": hashlib.sha256(raw).hexdigest(),
                        "tool_call_id": part.get("id"), "session_id": session_id,
                        "timestamp": event.get("timestamp"), "validator": validator,
                        "validator_exit_code": 0, "pass_message": PASS_MESSAGE}
    if evidence is not None:
        evidence["stdout_sha256"] = digest.hexdigest()
    return evidence


def _write_metadata(path: Path, original: bytes, result: dict) -> None:
    """Keep an exclusive, byte-for-byte backup and replace metadata atomically."""
    if path.read_bytes() != original:
        raise ValueError(f"Metadata changed during assessment: {path}")
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    mode = stat.S_IMODE(path.stat().st_mode)
    try:
        descriptor = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    except FileExistsError:
        if backup.read_bytes() != original:
            raise ValueError(f"Existing backup differs from original metadata: {backup}") from None
    else:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".retrospective-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write((json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def assess_run(metadata_path: Path, *, apply: bool = False) -> dict:
    original = metadata_path.read_bytes()
    result = json.loads(original)
    report = {"run": metadata_path.parent.name, "status": "skipped"}
    if result.get("retrospective_assessment") is not None:
        return {**report, "status": "already_assessed"}
    if (result.get("adapter_kind") != "opencode" or result.get("status") not in RECOVERY_STATUSES
            or result.get("task_status") != "failed"):
        return report
    attempt = (result.get("attempts") or [result])[-1]
    if (attempt.get("status") != result["status"]
            or (result.get("validation") or {}).get("status") != "not_run"):
        return report
    relative = Path(attempt.get("run_dir", result["run_dir"])).relative_to(Path(result["run_dir"]))
    attempt_dir = metadata_path.parent / relative
    if not attempt_dir.resolve().is_relative_to(metadata_path.parent.resolve()):
        raise ValueError("Attempt directory is outside its run")
    evidence = find_evidence(attempt, attempt_dir / "stdout.txt")
    if evidence is None:
        return {**report, "reason": "no qualifying recorded validator result"}
    evidence["source"] = (relative / "stdout.txt").as_posix()
    assessment = {
        "schema_version": 1, "task_status": "conditional_success", "basis": ASSESSMENT_BASIS,
        "reason": REASON, "assessed_utc": datetime.now(timezone.utc).isoformat(),
        "fresh_validation_performed": False, "cleanup_verified": False,
        "post_termination_validation_verified": False,
        "scope": "Workspace at the time of the recorded validator invocation",
        "original_metadata_backup": metadata_path.name + BACKUP_SUFFIX, "evidence": evidence,
    }
    updated = copy.deepcopy(result)
    updated["retrospective_assessment"] = assessment
    if updated.get("attempts"):
        updated["attempts"][-1]["retrospective_assessment"] = copy.deepcopy(assessment)
    writes = [(metadata_path, original, updated)]
    attempt_metadata = attempt_dir / "metadata.json"
    if attempt_metadata != metadata_path:
        attempt_original = attempt_metadata.read_bytes()
        attempt_result = json.loads(attempt_original)
        if attempt_result.get("status") != attempt["status"]:
            raise ValueError("Attempt metadata disagrees with root metadata")
        attempt_result["retrospective_assessment"] = copy.deepcopy(assessment)
        writes.insert(0, (attempt_metadata, attempt_original, attempt_result))
    if apply:
        for path, before, after in writes:
            _write_metadata(path, before, after)
    return {**report, "status": "updated" if apply else "eligible",
            "evidence_source": evidence["source"], "evidence_line": evidence["line"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--apply", action="store_true", help="Write assessments with original metadata backups")
    args = parser.parse_args(argv)
    if not args.results_dir.is_dir():
        parser.error("--results-dir must be an existing directory")
    counts: dict[str, int] = {}
    errors = 0
    for path in sorted(args.results_dir.glob("*/metadata.json")):
        try:
            report = assess_run(path, apply=args.apply)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"{path.parent.name}: ERROR: {exc}")
            errors += 1
            continue
        status = report["status"]
        counts[status] = counts.get(status, 0) + 1
        if status in {"eligible", "updated"}:
            print(f"{report['run']}: {status}: Conditional Success (retrospective); "
                  f"evidence {report['evidence_source']}:{report['evidence_line']}")
    print(json.dumps({"apply": args.apply, "counts": counts, "errors": errors}, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
