"""Track and clean up independent runs without matching agent names."""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


RUN_ID_ENV = "AGENT_HARNESS_RUN_ID"
ROOT_ENV = "AGENT_HARNESS_ROOT"
STATE_DIRECTORY = ".agent-harness"
_active: ProcessRun | None = None


class ProcessCleanupError(OSError):
    """Startup must stop because an owned process could not be cleaned up."""


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    pgid: int
    uid: int
    started: str
    state: str

    def identity(self) -> dict:
        return {"pid": self.pid, "started": self.started}


def _linux_process(pid: int) -> Process | None:
    directory = Path("/proc") / str(pid)
    try:
        # comm can contain spaces and parentheses; the final ')' ends it.
        fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
        return Process(pid, int(fields[1]), int(fields[2]), directory.stat().st_uid,
                       fields[19], fields[0])
    except (FileNotFoundError, ProcessLookupError):
        return None


def _snapshot() -> dict[int, Process]:
    if sys.platform == "linux":
        processes = {}
        for entry in Path("/proc").iterdir():
            if entry.name.isdecimal():
                try:
                    process = _linux_process(int(entry.name))
                except PermissionError:
                    continue
                if process is not None:
                    processes[process.pid] = process
        return processes
    if sys.platform != "darwin":
        raise ProcessCleanupError("Process cleanup supports Linux and macOS")
    try:
        result = subprocess.run(["/bin/ps", "-axo", "pid=,ppid=,pgid=,uid=,lstart=,stat="],
                                capture_output=True, text=True, check=True,
                                env={**os.environ, "LC_ALL": "C", "TZ": "UTC"}, timeout=10)
    except subprocess.SubprocessError as exc:
        raise ProcessCleanupError("Cannot inspect process identities with ps") from exc
    processes = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) != 10:
            raise ProcessCleanupError("Cannot parse process identities from ps")
        try:
            pid, ppid, pgid, uid = map(int, fields[:4])
        except ValueError as exc:
            raise ProcessCleanupError("Cannot parse process identities from ps") from exc
        processes[pid] = Process(pid, ppid, pgid, uid, " ".join(fields[4:9]), fields[9])
    return processes


def _process(pid: int) -> Process | None:
    return _linux_process(pid) if sys.platform == "linux" else _snapshot().get(pid)


def _alive(process: Process | None) -> bool:
    return process is not None and process.state[:1] not in {"Z", "X"}


def has_live_child(pid: int) -> bool:
    """Look through strict-mode bwrap supervisors for active agent subprocesses."""
    try:
        snapshot = _snapshot()
        while _alive(snapshot.get(pid)):
            children = [p.pid for p in snapshot.values() if p.ppid == pid and _alive(p)]
            if not children:
                return False
            if (len(children) != 1 or sys.platform != "linux"
                    or Path(f"/proc/{pid}/comm").read_text().strip() != "bwrap"):
                return True
            pid = children[0]
    except (OSError, ValueError, IndexError):
        pass
    return True  # Unknown activity is insufficient evidence for a stall warning.


def _matches(process: Process | None, identity: dict | None, uid: int) -> bool:
    return bool(_alive(process) and identity and process.uid == uid
                and process.pid == identity.get("pid") and process.started == identity.get("started"))


def _boot_identity() -> str:
    if sys.platform == "linux":
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    try:
        return subprocess.run(["/usr/sbin/sysctl", "-n", "kern.boottime"], check=True,
                              capture_output=True, text=True, timeout=10,
                              env={**os.environ, "LC_ALL": "C", "TZ": "UTC"}).stdout.strip()
    except subprocess.SubprocessError as exc:
        raise ProcessCleanupError("Cannot establish the system boot identity") from exc


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as output:
            os.chmod(temporary, 0o600)
            json.dump(value, output, indent=2)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def ownership_environment() -> dict[str, str]:
    """Apply last, after user/adapter overrides, including for helper probes."""
    if _active is not None:
        return {RUN_ID_ENV: _active.run_id, ROOT_ENV: str(_active.root)}
    return {name: os.environ[name] for name in (RUN_ID_ENV, ROOT_ENV) if name in os.environ}


def track_process(proc: subprocess.Popen) -> None:
    if _active is not None:
        _active.track(proc.pid)


def process_metadata() -> dict:
    if _active is None:
        return {}
    return {"harness_run_id": _active.run_id, "startup_process_cleanup": _active.report}


def process_state_directory() -> Path:
    return _active.directory.parent if _active is not None else Path(__file__).resolve().parent.parent / STATE_DIRECTORY


class ProcessRun:
    """One independent run, shared by its retries, continuations and validators.

    State is checkout-local, outside project sandboxes. Only startup holds the
    flock; the old harness can finalize its own manifest during replacement.
    """

    def __init__(self, root: Path, *, grace_seconds: float = 5,
                 skip_cleanup: bool = False, use_cgroup: bool = True):
        if not math.isfinite(grace_seconds) or grace_seconds < 0:
            raise ValueError("process cleanup grace must be a finite nonnegative number")
        self.root = Path(root).resolve()
        self.directory = self.root / STATE_DIRECTORY / "processes"
        self.uid = os.getuid()
        self.boot = _boot_identity()
        self.run_id = uuid4().hex
        self.path = self.directory / f"{self.run_id}.json"
        self.grace = grace_seconds
        self.skip_cleanup = skip_cleanup
        self.use_cgroup = use_cgroup
        self.record: dict = {}
        self.report: dict = {}
        self.started = False
        self.stopping = False
        self._previous_env: dict = {}
        self._previous_sigterm = None
        self._original_cgroup: Path | None = None

    def _ensure_directory(self) -> None:
        for directory in (self.directory.parent, self.directory):
            directory.mkdir(mode=0o700, exist_ok=True)
            info = directory.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != self.uid
                    or stat.S_IMODE(info.st_mode) & 0o077):
                raise ProcessCleanupError(f"Process state must be a private directory owned by this user: {directory}")

    @contextmanager
    def _lock(self):
        fd = os.open(self.directory / "startup.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            deadline = time.monotonic() + 30
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise ProcessCleanupError("Timed out waiting for another harness startup") from None
                    time.sleep(0.05)
            yield
        finally:
            os.close(fd)

    def _records(self) -> list[dict]:
        records = []
        for path in sorted(self.directory.glob("*.json")):
            if not re.fullmatch(r"[0-9a-f]{32}\.json", path.name):
                continue
            try:
                if path.is_symlink() or path.stat().st_uid != self.uid:
                    raise ValueError("untrusted process manifest")
                record = json.loads(path.read_text(encoding="utf-8"))
                if (record["schema_version"] != 1 or record["run_id"] != path.stem
                        or record["root"] != str(self.root) or record["uid"] != self.uid
                        or not isinstance(record["processes"], list)
                        or not isinstance(record["groups"], list)
                        or not all(type(pid) is int and pid > 1 for pid in record["groups"])
                        or not isinstance(record["boot"], str)
                        or not isinstance(record.get("cgroup", ""), (str, type(None)))):
                    raise ValueError("invalid process manifest")
                for identity in [record.get("owner"), *record["processes"]]:
                    if identity is not None and (not isinstance(identity, dict)
                            or type(identity.get("pid")) is not int or identity["pid"] <= 1
                            or not isinstance(identity.get("started"), str) or not identity["started"]):
                        raise ValueError("invalid recorded process identity")
                if record["boot"] == self.boot:
                    records.append(record)
            except (KeyError, TypeError, ValueError) as exc:
                raise ProcessCleanupError(f"Cannot trust process manifest {path}: {exc}") from exc
        return records

    def _legacy_records(self, snapshot: dict[int, Process], records: list[dict]) -> list[dict]:
        # Before this feature existed, only a live, verifiable harness root can
        # establish ownership. Never guess the ownership of orphaned agents.
        if sys.platform != "linux":
            return []
        registered = {r["owner"]["pid"] for r in records if r.get("owner")}
        found = []
        scripts = {str(self.root / "agent_harness" / name) for name in ("cli.py", "__main__.py")}
        for process in snapshot.values():
            if process.uid != self.uid or process.pid == os.getpid() or process.pid in registered or not _alive(process):
                continue
            try:
                directory = Path("/proc") / str(process.pid)
                argv = (directory / "cmdline").read_bytes().decode(errors="replace").split("\0")
                if not argv:
                    continue
                cwd = (directory / "cwd").resolve(strict=True)
                # Check the interpreter's script/module position, never strings
                # embedded in a shell command, prompt, or Python -c program.
                arguments = argv[1:] if Path(argv[0]).name.startswith("python") else argv
                while arguments and arguments[0] in {"-u", "-B", "-E", "-s", "-S", "-I", "-O", "-OO"}:
                    arguments = arguments[1:]
                module = (len(arguments) >= 2 and arguments[0] == "-m" and
                          arguments[1] in {"agent_harness", "agent_harness.cli", "agent_harness.__main__"}
                          and cwd == self.root)
                script = bool(arguments and not arguments[0].startswith("-") and
                              str((cwd / arguments[0]).resolve()) in scripts)
                console = bool(arguments and Path(arguments[0]).name == "agent-harness" and cwd == self.root
                               and "from agent_harness.cli import main" in
                               (cwd / arguments[0]).read_text(encoding="utf-8"))
                if module or script or console:
                    found.append({"schema_version": 1, "run_id": uuid4().hex,
                                  "source": "legacy", "root": str(self.root), "uid": self.uid,
                                  "boot": self.boot, "owner": process.identity(),
                                  "processes": [], "groups": [], "cgroup": None})
            except (OSError, UnicodeError):
                continue
        return found

    def _cgroup_name(self, run_id: str) -> str:
        scope = hashlib.sha256(str(self.root).encode()).hexdigest()[:16]
        return f"agent-harness-{self.uid}-{scope}-{run_id}"

    def _cgroup(self, record: dict) -> Path | None:
        value = record.get("cgroup")
        if not value:
            return None
        path = Path(value)
        if (not path.is_absolute() or path.name != self._cgroup_name(record["run_id"])
                or not path.resolve().is_relative_to(Path("/sys/fs/cgroup"))):
            raise ProcessCleanupError("Invalid owned cgroup path in process manifest")
        return path

    def _collect(self, records: list[dict], snapshot: dict[int, Process],
                 known: dict[int, Process]) -> dict[int, Process]:
        selected = {pid: process for pid, process in snapshot.items()
                    if pid in known and _matches(process, known[pid].identity(), self.uid)}
        run_ids = {record["run_id"] for record in records}
        groups = set()
        if sys.platform == "linux":
            # A snapshot can skip inaccessible, unrelated processes. An owned
            # PID must be confirmed gone rather than silently skipped.
            for pid, previous in known.items():
                if pid not in snapshot:
                    process = _process(pid)
                    if _matches(process, previous.identity(), self.uid):
                        selected[pid] = process
        for record in records:
            groups.update(record["groups"])
            for identity in [record.get("owner"), *record["processes"]]:
                process = snapshot.get(identity.get("pid")) if isinstance(identity, dict) else None
                if process is None and isinstance(identity, dict) and sys.platform == "linux":
                    process = _process(identity["pid"])
                if _matches(process, identity, self.uid):
                    selected[process.pid] = process
            cgroup = self._cgroup(record)
            if cgroup is not None and cgroup.exists():
                for membership in cgroup.rglob("cgroup.procs"):
                    for pid in map(int, membership.read_text().split()):
                        process = snapshot.get(pid)
                        if _alive(process) and process.uid == self.uid:
                            selected[pid] = process
        if sys.platform == "linux" and run_ids:
            for process in snapshot.values():
                if process.uid != self.uid or not _alive(process):
                    continue
                try:
                    environment = (Path("/proc") / str(process.pid) / "environ").read_bytes().split(b"\0")
                    root_marker = os.fsencode(f"{ROOT_ENV}={self.root}")
                    if root_marker in environment and any(
                            os.fsencode(f"{RUN_ID_ENV}={run_id}") in environment for run_id in run_ids):
                        selected[process.pid] = process
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    # Names/argv are never a substitute for missing ownership.
                    continue
        while True:
            # A numeric PGID alone is insufficient evidence after PID reuse.
            anchored_groups = {p.pgid for p in selected.values()} & groups
            extra = {p.pid: p for p in snapshot.values() if _alive(p) and p.uid == self.uid
                     and p.pid not in selected and (p.ppid in selected or p.pgid in anchored_groups)}
            if not extra:
                return selected
            selected.update(extra)

    def _protected(self, snapshot: dict[int, Process]) -> set[int]:
        protected = {os.getpid()}
        process = snapshot.get(os.getpid())
        while process is not None and process.ppid not in protected:
            protected.add(process.ppid)
            process = snapshot.get(process.ppid)
        return protected

    def _signal(self, process: Process, sig: int) -> None:
        # pidfds close the identity-check/signal race on supporting kernels.
        fd = None
        try:
            if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                try:
                    fd = os.pidfd_open(process.pid)
                except OSError as exc:
                    if exc.errno not in {errno.ENOSYS, errno.EINVAL}:
                        raise
            if _matches(_process(process.pid), process.identity(), self.uid):
                if fd is not None:
                    signal.pidfd_send_signal(fd, sig)
                else:
                    os.kill(process.pid, sig)
        except ProcessLookupError:
            pass
        finally:
            if fd is not None:
                os.close(fd)

    def preview(self) -> dict:
        snapshot = _snapshot()
        records = self._records()
        records += self._legacy_records(snapshot, records)
        selected = self._collect(records, snapshot, {}) if not self.skip_cleanup else {}
        return {"status": "skipped" if self.skip_cleanup else "planned", "scope": str(self.root),
                "candidate_pids": sorted(selected), "previous_runs": [r["run_id"] for r in records],
                "protected_pids": sorted(set(selected) & self._protected(snapshot)),
                "grace_seconds": self.grace}

    def _cleanup(self) -> dict:
        known: dict[int, Process] = {}
        terminated = set()
        killed = set()
        report = {"status": "running", "scope": str(self.root), "grace_seconds": self.grace,
                  "previous_runs": []}
        legacy_saved = False
        try:
            snapshot = _snapshot()
            records = self._records()
            records += self._legacy_records(snapshot, records)
            report["previous_runs"] = [r["run_id"] for r in records]
            deadline = time.monotonic() + self.grace
            force_deadline = deadline + 3
            while True:
                selected = self._collect(records, snapshot, known)
                protected = set(selected) & self._protected(snapshot)
                if protected:
                    raise ProcessCleanupError(f"Refusing to terminate this harness or its ancestors: {sorted(protected)}")
                if not legacy_saved:
                    for record in records:
                        if record.get("source") == "legacy":
                            # Capture discovered descendants before stopping a
                            # legacy parent, so interrupted migration is durable.
                            record["processes"] = [p.identity() for p in selected.values()]
                            _atomic_json(self.directory / f"{record['run_id']}.json", record)
                    legacy_saved = True
                known.update(selected)
                if not selected:
                    break
                force = bool(terminated) and time.monotonic() >= deadline
                if force and time.monotonic() >= force_deadline:
                    raise ProcessCleanupError(f"Owned processes survived cleanup: {sorted(selected)}")
                # Stop owners first so they cannot schedule another invocation.
                owners = {r["owner"]["pid"] for r in records if r.get("owner")}
                for pid in sorted(selected, key=lambda pid: (pid not in owners, pid)):
                    signalled = killed if force else terminated
                    identity = (pid, selected[pid].started)
                    if identity not in signalled:
                        self._signal(selected[pid], signal.SIGKILL if force else signal.SIGTERM)
                        signalled.add(identity)
                if force:
                    for record in records:
                        cgroup = self._cgroup(record)
                        if cgroup is not None and cgroup.exists():
                            # The protected-PID check above applies before any
                            # group kill, including groups of nested harnesses.
                            try:
                                (cgroup / "cgroup.kill").write_text("1")
                            except FileNotFoundError:
                                pass
                time.sleep(0.05)
                snapshot = _snapshot()
            for record in records:
                cgroup = self._cgroup(record)
                if cgroup is not None:
                    self._remove_cgroup(cgroup)
                (self.directory / f"{record['run_id']}.json").unlink(missing_ok=True)
            report["status"] = "completed"
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            report.update(status="failed", error=str(exc))
            raise ProcessCleanupError(str(exc)) from exc
        finally:
            report.update(terminated_pids=sorted({pid for pid, _ in terminated}),
                          killed_pids=sorted({pid for pid, _ in killed}), candidate_pids=sorted(known))
            self.report = report
            _atomic_json(self.directory / "last-cleanup.json", report)
        return report

    @staticmethod
    def _remove_cgroup(path: Path) -> None:
        if not path.exists():
            return
        for child in sorted((p for p in path.rglob("*") if p.is_dir()),
                            key=lambda p: len(p.parts), reverse=True):
            child.rmdir()
        path.rmdir()

    def _try_cgroup(self) -> None:
        self.report["coverage"] = ("process_groups_and_inherited_environment" if sys.platform == "linux"
                                   else "process_groups_and_descendants")
        self.report["coverage_note"] = (
            "Detached descendants that clear ownership environment may escape tracking."
            if sys.platform == "linux" else
            "Reparented descendants without a surviving tracked process group may escape tracking.")
        if not self.use_cgroup or sys.platform != "linux":
            return
        membership = Path("/proc/self/cgroup").read_text().splitlines()
        unified = next((line[3:] for line in membership if line.startswith("0::")), None)
        if unified is None or ".." in Path(unified).parts:
            return
        parent = Path("/sys/fs/cgroup") / unified.lstrip("/")
        if not os.access(parent, os.W_OK):
            return
        child = parent / self._cgroup_name(self.run_id)
        try:
            child.mkdir()
            self.record["cgroup"] = str(child)
            self._save()  # Durable before moving this process and its children.
            (child / "cgroup.procs").write_text(str(os.getpid()))
        except OSError:
            self.record["cgroup"] = None
            if child.exists():
                child.rmdir()
            self._save()
        else:
            self._original_cgroup = parent
            self.report["coverage"] = "cgroup"
            self.report.pop("coverage_note", None)

    def _save(self) -> None:
        _atomic_json(self.path, self.record)

    def track(self, pid: int) -> None:
        process = _process(pid)
        if _alive(process):
            self.record["processes"].append(process.identity())
            if process.pgid == pid:
                self.record["groups"].append(pid)
            self._save()

    def _on_sigterm(self, signum, frame) -> None:
        if not self.stopping:
            self.stopping = True
            raise KeyboardInterrupt("Superseded by a fresh harness launch")

    def start(self) -> dict:
        global _active
        if _active is not None:
            raise ProcessCleanupError("A harness process scope is already active in this process")
        self._ensure_directory()
        with self._lock():
            started = time.monotonic()
            self.report = ({"status": "skipped", "scope": str(self.root), "grace_seconds": self.grace}
                           if self.skip_cleanup else self._cleanup())
            self.report["duration_seconds"] = round(time.monotonic() - started, 3)
            owner = _process(os.getpid())
            if owner is None:
                raise ProcessCleanupError("Cannot establish the current harness process identity")
            self.record = {"schema_version": 1, "run_id": self.run_id, "root": str(self.root),
                           "uid": self.uid, "boot": self.boot, "owner": owner.identity(),
                           "processes": [], "groups": [], "cgroup": None}
            self._save()
            self._previous_env = {name: os.environ.get(name) for name in (RUN_ID_ENV, ROOT_ENV)}
            self._previous_sigterm = signal.getsignal(signal.SIGTERM)
            self.started = True
            _active = self
            os.environ.update(ownership_environment())
            signal.signal(signal.SIGTERM, self._on_sigterm)
            self._try_cgroup()
            _atomic_json(self.directory / "last-cleanup.json", self.report)
        return self.report

    def close(self) -> None:
        global _active
        if not self.started:
            return
        selected = None
        try:
            snapshot = _snapshot()
            # The controller continues into the next run. Exclude it both as
            # an owner and as a cgroup member so unrelated children of an
            # embedded main() caller cannot become targets of the next sweep.
            snapshot.pop(os.getpid(), None)
            self.record["owner"] = None
            selected = self._collect([self.record], snapshot, {})
            self.record["processes"] = [p.identity() for p in selected.values()]
            self._save()
        finally:
            try:
                if self._original_cgroup is not None:
                    (self._original_cgroup / "cgroup.procs").write_text(str(os.getpid()))
                    if selected is not None and not selected:
                        self._remove_cgroup(self._cgroup(self.record))
            finally:
                _active = None
                for name, value in self._previous_env.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
                signal.signal(signal.SIGTERM, self._previous_sigterm)
                self.started = False

    def __enter__(self):
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()
