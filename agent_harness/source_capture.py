"""Durable run-local boundary evidence. No model/parser dependencies."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from uuid import uuid4


SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hh", ".hpp", ".hxx", ".cuh")
POLICY = {"version": 1, "suffixes": list(SUFFIXES), "symlinks": "excluded",
          "excluded_directories": [".git", "__pycache__", "CMakeFiles", "build", "build_*", "_build"],
          "include_expansion": False, "macro_expansion": False, "run_artifacts": "excluded"}
MAX_FILE = 16 * 1024 * 1024
MAX_TREE = 64 * 1024 * 1024


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic_bytes(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, data):
    atomic_bytes(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def local_artifact(root, recorded):
    """Resolve a portable explicit run-relative pointer, refusing symlinks."""
    root = Path(root).resolve()
    if not isinstance(recorded, str) or not recorded:
        raise ValueError("Missing run-local artifact pointer")
    relative = Path(recorded)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Artifact pointer must stay inside the saved run")
    path = root / relative
    for item in (path, *path.parents):
        if item == root:
            break
        if item.is_symlink():
            raise ValueError("Saved artifacts must not contain symlinks")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Artifact pointer escapes the saved run")
    return path


def read_evidence(root, reference):
    path = local_artifact(root, reference["file"])
    if not path.is_file() or path.stat().st_size > MAX_TREE:
        raise ValueError("Missing or oversized saved artifact")
    raw = path.read_bytes()
    if sha(raw) != reference.get("sha256"):
        raise ValueError("Saved artifact SHA256 mismatch")
    return raw


def tree_sha(rows):
    return sha(json.dumps([(r["path"], r["size"], r["sha256"]) for r in rows],
                          separators=(",", ":")).encode())


def _scan(source, destination=None, artifact_root=None):
    source = Path(source)
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"Source directory unavailable or a symlink: {source}")
    rows, total = [], 0
    def error(exc):
        raise exc
    for directory, names, files in os.walk(source, followlinks=False, onerror=error):
        names[:] = sorted(n for n in names if (artifact_root is None or Path(directory) / n != artifact_root)
                          and n not in {".git", "__pycache__", "CMakeFiles", "build", "_build"}
                          and not n.startswith("build_") and not (Path(directory) / n).is_symlink())
        for name in sorted(files):
            path = Path(directory) / name
            if path.suffix.lower() not in SUFFIXES or path.is_symlink():
                continue
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_FILE:
                    raise ValueError(f"Unsupported or oversized source file: {path.name}")
                raw = stream.read(MAX_FILE + 1)
                after = os.fstat(stream.fileno())
            if len(raw) > MAX_FILE or (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError("Source changed during capture")
            total += len(raw)
            if total > MAX_TREE:
                raise ValueError("Source tree exceeds the capture size limit")
            relative = path.relative_to(source).as_posix()
            rows.append({"path": relative, "size": len(raw), "sha256": sha(raw)})
            if destination is not None:
                atomic_bytes(destination / relative, raw)
    return sorted(rows, key=lambda r: r["path"])


def capture_source(source, destination, root):
    source, root = Path(source).absolute(), Path(root).absolute()
    artifact_root = root.parent if root.parent.is_relative_to(source) else None
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Source capture destination already exists")
    destination.mkdir(parents=True, mode=0o700)
    started = now()
    try:
        if artifact_root == source:
            raise ValueError("Source scope is the results directory")
        rows = _scan(source, destination / "files", artifact_root)
        if rows != _scan(source, artifact_root=artifact_root):
            raise ValueError("Source changed during capture")
        manifest = {"schema_version": 1, "kind": "source_snapshot", "status": "complete",
                    "source_directory": str(source), "started_utc": started, "finished_utc": now(),
                    "policy": POLICY, "files": rows, "tree_sha256": tree_sha(rows),
                    "excluded_artifact_directory": artifact_root.relative_to(source).as_posix() if artifact_root else None}
    except (OSError, ValueError) as exc:
        manifest = {"schema_version": 1, "kind": "source_snapshot", "status": "unavailable",
                    "source_directory": str(source), "started_utc": started, "finished_utc": now(),
                    "policy": POLICY, "reason": str(exc)}
    path = destination / "manifest.json"
    write_json(path, manifest)
    return {"file": path.relative_to(root).as_posix(), "sha256": sha(path.read_bytes()),
            **{k: manifest[k] for k in ("status", "tree_sha256", "reason") if k in manifest}}


def read_snapshot(root, reference):
    manifest = json.loads(read_evidence(root, reference))
    if (manifest.get("schema_version") != 1 or manifest.get("kind") != "source_snapshot"
            or manifest.get("status") != "complete"):
        raise ValueError(manifest.get("reason", "Source snapshot is unavailable"))
    if manifest.get("policy") != POLICY:
        raise ValueError("Incompatible source capture policy")
    rows = manifest["files"]
    if not isinstance(rows, list) or len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Invalid or duplicate source entries")
    if rows != sorted(rows, key=lambda r: r["path"]) or tree_sha(rows) != manifest.get("tree_sha256"):
        raise ValueError("Source tree SHA256 mismatch")
    if reference.get("tree_sha256") != manifest["tree_sha256"]:
        raise ValueError("Source pointer tree SHA256 mismatch")
    directory = Path(reference["file"]).parent / "files"
    files, total = {}, 0
    for row in rows:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.suffix.lower() not in SUFFIXES:
            raise ValueError("Invalid captured source path")
        raw = read_evidence(root, {"file": (directory / relative).as_posix(), "sha256": row["sha256"]})
        total += len(raw)
        if len(raw) != row["size"] or len(raw) > MAX_FILE or total > MAX_TREE:
            raise ValueError("Source capture byte size mismatch or limit exceeded")
        files[row["path"]] = raw
    return manifest, files


class StateCapture:
    def __init__(self, root, settings):
        self.root, self.settings = Path(root).resolve(), settings
        self.errors, self.invocations = [], []
        self.references = {}
        self.references["code"] = self.safe(lambda: capture_source(
            settings["code_reference_dir"], self.root / "state_capture/references/code", self.root))
        if settings.get("result_reference_file"):
            def result_reference():
                from .fastcalo_validation import read_reference
                raw = Path(settings["result_reference_file"]).read_bytes()
                read_reference(raw)
                path = self.root / "state_capture/references/result.json"
                atomic_bytes(path, raw)
                return {"file": path.relative_to(self.root).as_posix(), "sha256": sha(raw), "status": "complete"}
            self.references["result"] = self.safe(result_reference)
        self.publish()

    def safe(self, action):
        try:
            return action()
        except Exception as exc:
            self.errors.append(str(exc))
            return {"status": "unavailable", "reason": str(exc)}

    def publish(self):
        self.safe(lambda: write_json(self.root / "state_capture/index.json", {
            "schema_version": 1, "kind": "state_capture_index", "settings": self.settings,
            "references": self.references, "invocations": self.invocations, "errors": list(self.errors)}))

    def begin(self, directory, requested_session=None):
        relative = Path(directory).resolve().relative_to(self.root)
        block = {"schema_version": 1, "invocation_id": uuid4().hex,
                 "directory": relative.as_posix(), "source_scope": self.settings["source_scope"],
                 "references": self.references, "capture_prompts": self.settings["capture_prompts"],
                 "previous_invocation_id": self.invocations[-1]["invocation_id"] if self.invocations else None,
                 "requested_session_id": requested_session, "started_utc": now(),
                 "continuation_index": next((int(p[9:]) for p in relative.parts if p.startswith("continue-")), 0),
                 "provider_retry_index": next((int(p[6:]) for p in relative.parts if p.startswith("retry-")), 0)}
        block["start"] = self.safe(lambda: capture_source(self.settings["workspace_source"],
                                   self.root / relative / "state_capture/start", self.root))
        block["initial_matches_reference"] = (block["start"].get("status") == "complete"
            and self.references["code"].get("status") == "complete"
            and block["start"]["tree_sha256"] == self.references["code"]["tree_sha256"])
        self.invocations.append(block)
        self.publish()
        return block

    def prompt(self, block, raw):
        def save():
            path = self.root / block["directory"] / "state_capture/prompt.txt"
            atomic_bytes(path, raw)
            return {"file": path.relative_to(self.root).as_posix(), "sha256": sha(raw), "status": "complete"}
        block["prompt"] = self.safe(save)
        self.publish()
        return self.root / block["prompt"]["file"] if block["prompt"]["status"] == "complete" else None

    def end(self, block, result):
        block.update(finished_utc=now(), observed_session_id=(result.get("parsed_output") or {}).get("session_id"),
                     agent_status=result.get("status"))
        if (result.get("process_cleanup") or {}).get("status") != "completed":
            block["end"] = {"status": "unavailable", "reason": "Agent process cleanup was not confirmed"}
        else:
            block["end"] = self.safe(lambda: capture_source(self.settings["workspace_source"],
                self.root / block["directory"] / "state_capture/end", self.root))
        result["state_capture"] = block
        self.safe(lambda: write_json(self.root / block["directory"] / "metadata.json", result))
        self.publish()

    def frozen_result(self):
        reference = self.references.get("result", {})
        if reference.get("status") != "complete":
            return None
        try:
            read_evidence(self.root, reference)
            return str(local_artifact(self.root, reference["file"]))
        except (OSError, ValueError, KeyError) as exc:
            self.errors.append(str(exc))
            return None

    def bind_validation(self, block, validation, directory):
        def bind():
            before = block.get("end", {})
            source = Path(self.settings["workspace_source"])
            after = tree_sha(_scan(source, artifact_root=self.root.parent if self.root.parent.is_relative_to(source) else None))
            coherent = before.get("status") == "complete" and after == before.get("tree_sha256")
            report = (validation.get("numerical_validation") or {}).get("backends", {}).get("omp", {})
            frozen = self.references.get("result")
            if frozen and report and frozen.get("sha256") != report.get("reference_sha256"):
                coherent = False
            link = {"schema_version": 1, "kind": "code_result_boundary_link",
                    "invocation_id": block["invocation_id"], "source_end": before,
                    "source_after_validation_sha256": after, "status": "verified" if coherent else "unverified",
                    "result_reference": frozen, "capture_sha256": report.get("capture_sha256"),
                    "validation_status": validation.get("status"), "finished_utc": now()}
            report_file = Path(directory) / "validation/fastcalo-result.json"
            if report_file.is_file():
                link["numerical_report_sha256"] = sha(report_file.read_bytes())
            path = Path(directory) / "validation/boundary_link.json"
            write_json(path, link)
            return {"file": path.relative_to(self.root).as_posix(), "sha256": sha(path.read_bytes()),
                    "status": link["status"], "invocation_id": block["invocation_id"]}
        validation["boundary_link"] = self.safe(bind)
        self.safe(lambda: write_json(Path(directory) / "validation/metadata.json", validation))
        self.publish()
