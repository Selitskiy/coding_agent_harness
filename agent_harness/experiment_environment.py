"""Optional Linux filesystem isolation and ownership-checked environment cleanup.

The controller owns the registry; only individual storage subdirectories are
mounted into the child. Networking is deliberately inherited from the host.
"""
from __future__ import annotations

import fcntl
import copy
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from .config import argv_parts, deep_merge, resolve_agent, resolve_path
from .processes import _boot_identity, _linux_process, _matches
from .run_deadline import RunDeadline


HARNESS_ROOT = Path(__file__).resolve().parent.parent
STORE = HARNESS_ROOT / ".agent-harness" / "environments"
RUNTIME = ("/usr", "/bin", "/sbin", "/lib", "/lib64")
ETC = ("/etc/passwd", "/etc/group", "/etc/nsswitch.conf", "/etc/hosts",
       "/etc/resolv.conf", "/etc/ld.so.cache", "/etc/ssl/certs", "/etc/localtime",
       "/etc/manpath.config", "/etc/os-release", "/etc/lsb-release", "/etc/debian_version",
       # /usr/local/cuda commonly resolves through these otherwise hidden aliases.
       "/etc/alternatives/cuda", "/etc/alternatives/cuda-12")
MAX_COPY_BYTES = 256 * 1024 * 1024
MAX_COPY_FILES = 20000


def resolve_environment(config: dict, exp: dict, base: Path) -> dict:
    """Merge defaults < profile (including overrides) < experiment; reject typos."""
    settings = {"mode": "legacy", "cleanup_previous": True, "read_only_paths": [],
                "copy_home_paths": [], "gpu_devices": [], "validation_writable_paths": []}
    allowed = set(settings)
    for owner in (config.get("defaults") or {}, resolve_agent(config, exp), exp):
        value = owner.get("experiment_environment", {})
        if not isinstance(value, dict) or set(value) - allowed:
            raise ValueError("experiment_environment supports only " + ", ".join(sorted(allowed)))
        settings = deep_merge(settings, value)
    if settings["mode"] not in ("legacy", "strict"):
        raise ValueError("experiment_environment.mode must be legacy or strict")
    if not isinstance(settings["cleanup_previous"], bool):
        raise ValueError("experiment_environment.cleanup_previous must be a boolean")
    for key in allowed - {"mode", "cleanup_previous"}:
        values = settings[key]
        if not isinstance(values, list) or any(
                not isinstance(v, str) or not v.strip() or "\0" in v for v in values):
            raise ValueError(f"experiment_environment.{key} must be an array of nonempty paths")
    settings["read_only_paths"] = [str(resolve_path(v, base)) for v in settings["read_only_paths"]]
    for key in ("copy_home_paths", "validation_writable_paths"):
        for value in settings[key]:
            p = Path(value)
            if p.is_absolute() or ".." in p.parts or not p.parts or p == Path("."):
                raise ValueError(f"experiment_environment.{key} requires relative paths without '..'")
    for value in settings["gpu_devices"]:
        if not Path(value).is_absolute() or not value.startswith("/dev/") or ".." in Path(value).parts:
            raise ValueError("experiment_environment.gpu_devices requires explicit /dev paths")
    return settings


def _private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError(f"Environment control directory must be owned, private, and not a symlink: {path}")


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name("." + uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _tree_identity(root: Path) -> str:
    """Detect changes after finalization, including replaced roots and symlinks."""
    digest = hashlib.sha256()
    def visit(path: Path) -> None:
        info = path.lstat()
        row = [path.relative_to(root).as_posix(), info.st_dev, info.st_ino,
               info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
        if stat.S_ISLNK(info.st_mode):
            row.append(os.readlink(path))
        digest.update(json.dumps(row).encode())
        if stat.S_ISDIR(info.st_mode):
            for child in sorted(path.iterdir()):
                visit(child)
    visit(root)
    return digest.hexdigest()


def _copy_files(source: Path, destination: Path, *, visible_claude_log: Path | None = None) -> None:
    """Independent regular-file copies only; never follow a link or copy a socket."""
    count = total = 0
    def copy(src: Path, dst: Path) -> None:
        nonlocal count, total
        info = src.lstat()
        count += 1
        if count > MAX_COPY_FILES:
            raise ValueError("Environment copy exceeds file-count limit")
        if (visible_claude_log is not None and src == source / "latest"
                and stat.S_ISLNK(info.st_mode)):
            # Claude writes this alias in the child namespace. Compare the raw
            # link text there, and check the sibling in managed storage. Never
            # resolve an agent-supplied absolute path against the host home.
            name = visible_claude_log.name
            if (os.readlink(src) in (str(visible_claude_log), name, "./" + name)
                    and stat.S_ISREG((source / name).lstat().st_mode)):
                return
        if stat.S_ISDIR(info.st_mode):
            dst.mkdir(mode=0o700, parents=True, exist_ok=False)
            for child in sorted(src.iterdir()):
                copy(child, dst / child.name)
        elif stat.S_ISREG(info.st_mode):
            total += info.st_size
            if total > MAX_COPY_BYTES:
                raise ValueError("Environment copy exceeds 256 MiB limit")
            dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as incoming:
                opened = os.fstat(incoming.fileno())
                if (opened.st_dev, opened.st_ino, opened.st_mode) != (info.st_dev, info.st_ino, info.st_mode):
                    raise ValueError("Environment copy source changed")
                with dst.open("xb") as outgoing:
                    os.fchmod(outgoing.fileno(), 0o700 if info.st_mode & 0o111 else 0o600)
                    shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
                after = os.fstat(incoming.fileno())
                if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (info.st_size, info.st_mtime_ns, info.st_ctime_ns):
                    raise ValueError("Environment copy source changed")
        else:
            raise ValueError(f"Environment copies require regular files/directories, without symlinks: {src}")
    copy(source, destination)


def _managed_path(root: Path, path: Path, *, mkdir: bool = False) -> None:
    """Never traverse agent-created symlinks from a host-side collector/writer."""
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        current /= part
        if mkdir and not current.exists() and not current.is_symlink():
            current.mkdir(mode=0o700)
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"Managed path contains an agent-created symlink: {current}")
        if current != path and not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Managed path parent is not a directory: {current}")


def _check_servers(value: object) -> None:
    """Check configured MCP transports; local stdio servers stay contained.

    This is configuration validation, not a network enforcement mechanism.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("mcpServers", "mcp_servers", "mcp") and isinstance(item, dict):
                for server in item.values():
                    if not isinstance(server, dict):
                        raise ValueError("Strict mode requires explicit local MCP server configuration")
                    if server.get("enabled") is False:
                        continue
                    if (server.get("url") or server.get("serverUrl") or server.get("endpoint")
                            or server.get("type", "stdio") not in ("stdio", "local")
                            or not server.get("command")):
                        raise ValueError("Strict mode rejects configured external MCP servers; use contained stdio servers")
                    command = server["command"]
                    executable = command[0] if isinstance(command, list) and command else command
                    if isinstance(executable, str) and Path(executable).name in ("ssh", "rsh", "mosh", "plink"):
                        raise ValueError("Strict mode rejects configured remote execution commands")
            _check_servers(item)
    elif isinstance(value, list):
        for item in value:
            _check_servers(item)


def _check_server_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size > MAX_COPY_BYTES:
        return
    if path.suffix in (".json", ".jsonc", ".toml"):
        text = path.read_text(encoding="utf-8")
        if not any(key in text for key in ("mcpServers", "mcp_servers", '"mcp"')):
            return
        if path.suffix == ".toml":
            try:
                import tomllib
            except ImportError:
                try:
                    import tomli as tomllib
                except ImportError as exc:
                    raise ValueError("Checking copied MCP TOML configuration on Python 3.10 requires tomli") from exc
            value = tomllib.loads(text)
        else:
            try:
                value = json.loads(text)
            except ValueError as exc:
                raise ValueError("Strict mode requires valid JSON for MCP configuration (JSONC is unsupported)") from exc
        _check_servers(value)


def materialize_hardlinks(root: Path, deadline: RunDeadline | None = None) -> int:
    """Break writable aliases before mounting a reused workspace or build tree."""
    count = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        if deadline:
            deadline.check()
        dirs[:] = [name for name in dirs if not (Path(directory) / name).is_symlink()]
        for name in files:
            if deadline:
                deadline.check()
            path = Path(directory) / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink <= 1:
                continue
            temporary = path.with_name(".harness-copy-" + uuid4().hex)
            try:
                _copy_files(path, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            count += 1
    return count


class ExperimentEnvironment:
    def __init__(self, settings: dict, workspace: Path, *, store: Path | None = None):
        self.settings = settings
        self.workspace = Path(workspace).resolve()
        self.store = Path(store if store is not None else STORE)
        self.home = Path.home().resolve()
        self.identifier = uuid4().hex
        self.storage = self.store / "storage" / self.identifier
        self.registry = self.store / "registry" / (self.identifier + ".json")
        self.active = False
        self.run_dir: Path | None = None
        self.locks: list[int] = []
        self.record: dict = {}
        self.processes: list[dict] = []
        self.cleanup = {"removed": [], "retained": []}
        self.preflight = {"status": "not_run"}
        self.inputs: set[Path] = set()
        self.executable_aliases: dict[Path, Path] = {}
        self.blocks: list[Path] = []
        self.protected_input_dirs: list[Path] = []
        self.output_errors: list[str] = []
        self.hardlinks = 0
        self.policies = {}
        self.protected_paths = [HARNESS_ROOT / ".agent-harness"]
        protected = [HARNESS_ROOT, self.store, self.home, Path("/tmp"), Path("/var/tmp")]
        if self.workspace == Path("/") or any(p.is_relative_to(self.workspace) for p in protected):
            raise ValueError("Strict workspace must not contain the real home, harness, control storage, or temporary root")
        if self.workspace.is_relative_to(self.store):
            raise ValueError("Strict workspace overlaps environment control storage")
        for path in (HARNESS_ROOT / "agent_harness", HARNESS_ROOT / "configs", HARNESS_ROOT / "tests", HARNESS_ROOT / ".agent-harness", HARNESS_ROOT / "results"):
            if self.workspace.is_relative_to(path):
                raise ValueError("Strict workspace overlaps protected harness files")
        for root in RUNTIME + ("/etc", "/dev", "/proc", "/sys", "/run"):
            if self.workspace.is_relative_to(Path(root)):
                raise ValueError("Strict workspace overlaps the runtime filesystem")

    def bind_run(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        if self.run_dir.is_relative_to(self.workspace):
            raise ValueError("Strict results directory must be outside the writable workspace")

    def describe(self) -> dict:
        return copy.deepcopy({"mode": "strict", "environment_id": self.identifier,
                "managed_home": str(self.storage / "home"), "visible_home": str(self.home),
                "network": "host", "cleanup_previous": self.settings["cleanup_previous"],
                "preflight": self.preflight, "cleanup": self.cleanup,
                "lifecycle": self.record.get("status", "planned"),
                "hardlinks_materialized": self.hardlinks,
                "read_only_paths": self.settings["read_only_paths"],
                "gpu_devices": self.settings["gpu_devices"],
                "validation_writable_paths": self.settings["validation_writable_paths"],
                "output_errors": list(self.output_errors), "policies": self.policies,
                "retained_reason": self.record.get("retained_reason")})

    def _remember_policy(self, prefix: list[str], role: str) -> None:
        mounts = []
        for index, option in enumerate(prefix):
            if option in ("--bind", "--ro-bind", "--dev-bind"):
                mounts.append({"source": prefix[index + 1], "destination": prefix[index + 2],
                               "access": "readonly" if option == "--ro-bind" else "writable"})
            elif option in ("--dev", "--proc", "--tmpfs"):
                mounts.append({"destination": prefix[index + 1], "type": option[2:]})
        self.policies[role] = {"mounts": mounts, "cwd": prefix[-2], "network": "host"}

    def _lock(self, name: str) -> None:
        path = self.store / "locks" / name
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
                raise ValueError("Environment lock is not owned by this user")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            raise
        self.locks.append(fd)

    def _save(self) -> None:
        self.record["processes"] = self.processes
        _write_json(self.registry, self.record)

    def _check_readonly(self, path: Path, *, automatic: bool = False) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Strict readonly input does not exist: {path}")
        info = path.stat()
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
            raise ValueError(f"Strict readonly inputs must be files or directories: {path}")
        if path == Path("/") or path == self.home or path in self.home.parents:
            raise ValueError("Strict mode cannot expose the real home or a broad filesystem ancestor")
        if path in map(Path, ("/tmp", "/var", "/var/tmp", "/run", "/dev", "/proc", "/sys", "/etc")):
            raise ValueError(f"Strict mode cannot expose a broad host filesystem directory: {path}")
        if any(path.is_relative_to(root) or root.is_relative_to(path)
               for root in (self.store, *self.protected_paths)):
            raise ValueError("Strict mode cannot expose environment control or private benchmark storage")
        if self.run_dir and (path.is_relative_to(self.run_dir.parent) or self.run_dir.parent.is_relative_to(path)):
            raise ValueError("Strict mode cannot expose results storage")
        if any(path == b or path.is_relative_to(b) or b.is_relative_to(path) for b in self.blocks):
            raise ValueError(f"Readonly input conflicts with blocked_paths: {path}")
        if not automatic and (path == self.workspace or self.workspace.is_relative_to(path)):
            raise ValueError("Readonly input must not contain the writable workspace")

    def _base_prefix(self, *, workspace_source: Path | None = None, role: str = "agent",
                     writable: list[Path] = (), extra: list[Path] = (), preflight: bool = False) -> list[str]:
        executable = shutil.which("bwrap")
        bundled = HARNESS_ROOT / ".tools" / "bwrap"
        if executable is None and bundled.is_file() and os.access(bundled, os.X_OK):
            executable = str(bundled)
        if not executable:
            raise FileNotFoundError("Strict mode requires Linux Bubblewrap (bwrap)")
        if sys.platform != "linux":
            raise ValueError("Strict experiment environments require Linux")
        prefix = [executable, "--die-with-parent", "--new-session", "--unshare-user",
                  "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL"]
        # Recreate merged-/usr aliases, rather than mounting through symlinks.
        for value in RUNTIME:
            path = Path(value)
            if path.is_symlink():
                prefix += ["--symlink", os.readlink(path), value]
            elif path.exists():
                prefix += ["--ro-bind", value, value]
        for value in ETC:
            if Path(value).exists():
                prefix += ["--ro-bind", str(Path(value).resolve()), value]
        prefix += ["--proc", "/proc", "--dev", "/dev",
                   "--bind", str(self.storage / "tmp"), "/tmp",
                   "--bind", str(self.storage / "var-tmp"), "/var/tmp",
                   "--bind", str(self.storage / "run"), "/run",
                   "--bind", str(self.storage / "home"), str(self.home)]
        mounts = {Path(p) for p in self.settings["read_only_paths"]} | set(extra)
        # The automatic executable/input list includes only individual files.
        mounts.update(self.inputs)
        for path in sorted(mounts, key=lambda p: (len(p.parts), str(p))):
            self._check_readonly(path, automatic=path in self.inputs or path in extra)
            if path.is_relative_to(self.workspace):
                continue
            if any(path == Path(r) or path.is_relative_to(Path(r)) for r in RUNTIME):
                continue
            prefix += ["--ro-bind", str(path), str(path)]
        for logical, resolved in self.executable_aliases.items():
            self._check_readonly(logical, automatic=True)
            if not any(logical.is_relative_to(Path(r)) for r in RUNTIME):
                prefix += ["--ro-bind", str(resolved), str(logical)]
        for value in self.settings["gpu_devices"]:
            path = Path(value)
            if path.is_symlink() or not stat.S_ISCHR(path.stat().st_mode):
                raise ValueError(f"GPU device must be an existing character device: {path}")
            prefix += ["--dev-bind", value, value]
        prefix += ["--bind" if role == "agent" else "--ro-bind",
                   str(workspace_source or self.workspace), str(self.workspace)]
        # Mount these after the writable workspace so its bind cannot hide
        # them. Validators and private builds already get read-only sources.
        if role == "agent" and not preflight:
            for path in self.protected_input_dirs:
                prefix += ["--ro-bind", str(path), str(path)]
        for path in writable:
            prefix += ["--bind", str(path), str(path)]
        if preflight:
            prefix += ["--ro-bind", str(self.storage / "canary"), "/.__harness_readonly"]
        for path in self.blocks:
            if self.workspace.is_relative_to(path):
                raise ValueError(f"blocked_paths would hide the strict workspace: {path}")
            if role == "validation" and self.run_dir is not None and path == self.run_dir.parent:
                # This parent is already private/empty. The trusted validator
                # gets only its output directory and exact frozen reference;
                # a readonly mask here would prevent creating their mountpoints.
                continue
            # An omitted path is already inaccessible. Mask only visible trees.
            if any(path == root or path.is_relative_to(root) for root in
                   [self.home, self.workspace, *map(Path, RUNTIME), *mounts]):
                prefix += ["--perms", "000", "--tmpfs", str(path), "--remount-ro", str(path)]
        prefix += ["--remount-ro", "/", "--chdir", str(self.workspace), "--"]
        return prefix

    def child_environment(self, env: dict) -> dict:
        result = dict(env)
        result.update(HOME=str(self.home), CODEX_HOME=str(self.home / ".codex"),
                      CLAUDE_CONFIG_DIR=str(self.home / ".claude"),
                      XDG_CONFIG_HOME=str(self.home / ".config"), XDG_DATA_HOME=str(self.home / ".local/share"),
                      XDG_STATE_HOME=str(self.home / ".local/state"), XDG_CACHE_HOME=str(self.home / ".cache"),
                      XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}", TMPDIR="/tmp", TMP="/tmp", TEMP="/tmp")
        return result

    def collector_environment(self, env: dict) -> dict:
        result = dict(env)
        for name in ("HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
            path = Path(result[name])
            result[name] = str(self.storage / "home" / path.relative_to(self.home))
        result["AGENT_HARNESS_TRANSCRIPT_ROOT"] = str(self.storage / "home")
        return result

    def output_directory(self, run_dir: Path) -> Path:
        relative = Path(run_dir).relative_to(self.run_dir) if self.run_dir else Path(".")
        return self.home / ".harness-output" / (relative if relative != Path(".") else Path("initial"))

    def backing(self, path: Path) -> Path:
        return self.storage / "home" / path.relative_to(self.home)

    def _expose_executable(self, value: str, environment: dict, cwd: Path) -> Path | None:
        if "/" in value and not Path(value).is_absolute():
            value = str(cwd / value)
        executable = shutil.which(value, path=environment.get("PATH"))
        if executable is None:
            return None
        logical = Path(executable).absolute()
        resolved = logical.resolve()
        self.inputs.add(resolved)
        if logical != resolved:
            self.executable_aliases[logical] = resolved
        environment["PATH"] = os.pathsep.join((str(logical.parent), str(resolved.parent), environment.get("PATH", "")))
        return resolved

    def wrap_agent(self, plan, *, cwd: Path, prompt: Path, run_dir: Path,
                   environment: dict, agent_kind: str, paths: list[Path], planning: bool,
                   configuration: dict | None = None) -> list[str]:
        self.blocks = paths
        _check_servers(configuration or {})
        if Path(plan.argv[0]).name in ("ssh", "rsh", "mosh", "plink"):
            raise ValueError("Strict mode rejects configured remote execution commands")
        if any(self.home == p or self.home.is_relative_to(p) for p in paths):
            raise ValueError("blocked_paths would hide the managed home")
        options = {arg.split("=", 1)[0] for i, arg in enumerate(plan.argv) if i != plan.prompt_arg_index}
        if agent_kind == "opencode":
            if options & {"--server", "--attach", "--no-standalone"} or any(
                    arg.startswith("--standalone=") and arg != "--standalone=true" for arg in plan.argv):
                raise ValueError("Strict mode requires a private OpenCode server (--standalone)")
            if any(environment.get(k) for k in ("OPENCODE_SERVER", "OPENCODE_SERVER_URL", "OPENCODE_ATTACH")):
                raise ValueError("Strict mode cannot attach to an external OpenCode server")
            if "--standalone" not in options:
                index = plan.prompt_arg_index if plan.prompt_arg_index is not None else len(plan.argv)
                plan.argv.insert(index, "--standalone")
                if plan.prompt_arg_index is not None:
                    plan.prompt_arg_index += 1
        for index, arg in enumerate(plan.argv):
            if index == plan.prompt_arg_index:
                continue
            value = arg.split("=", 1)[-1] if arg.startswith("-") and "=" in arg else arg
            path = Path(value)
            # Output paths are backed by the private home, never host results.
            if path.is_absolute() and path.is_file() and not path.is_relative_to(self.home / ".harness-output"):
                # Selected config copies already live at the same visible home path.
                if path.is_relative_to(self.home) and any(path.is_relative_to(self.home / p) for p in self.settings["copy_home_paths"]):
                    continue
                if path == prompt:
                    continue
                resolved = path.resolve()
                self.inputs.add(resolved)
                if not arg.startswith("-"):
                    plan.argv[index] = str(resolved)
        resolved = self._expose_executable(plan.argv[0], environment, cwd)
        if resolved is not None:
            plan.argv[0] = str(resolved)
        if configuration and configuration.get("command"):
            self._expose_executable(argv_parts(configuration["command"])[0], environment, cwd)
        plan.env["PATH"] = environment.get("PATH", os.defpath)
        overrides = self.child_environment({})
        plan.env.update(overrides)
        if self.active and not planning:
            _managed_path(self.storage / "home", self.backing(self.output_directory(run_dir)), mkdir=True)
        for key in ("OPENCODE_CONFIG_CONTENT",):
            for raw in (environment.get(key), plan.env.get(key)):
                if raw:
                    _check_servers(json.loads(raw))
        for index, arg in enumerate(plan.argv):
            if index == plan.prompt_arg_index:
                continue
            if arg.lstrip().startswith("{"):
                try:
                    _check_servers(json.loads(arg))
                except json.JSONDecodeError:
                    pass
            if arg.startswith(("mcp_servers.", "mcp_servers=")) and re.search(r"\b(url|endpoint)\b", arg):
                raise ValueError("Strict mode rejects configured external MCP servers")
        for path in self.inputs:
            _check_server_file(path)
        if self.active:
            for directory in (self.storage / "home/.codex", self.storage / "home/.claude", self.storage / "home/.config/opencode"):
                # Known root configuration only; session logs and downloaded
                # code are not interpreted as harness policy.
                if directory.is_dir() and not directory.is_symlink():
                    _managed_path(self.storage / "home", directory)
                    for candidate in directory.iterdir():
                        if not candidate.is_symlink():
                            _check_server_file(candidate)
            for candidate in (self.workspace / ".mcp.json", self.workspace / "opencode.json",
                              self.workspace / "opencode.jsonc", self.storage / "home/.claude.json"):
                if not candidate.is_symlink():
                    _check_server_file(candidate)
        # File-transport prompts get their own readonly mount, including feedback
        # prompts stored under a blocked results directory.
        file_prompt = not plan.stdin_prompt and plan.prompt_arg_index is None and str(prompt) in plan.argv
        prompt_mount = []
        if file_prompt:
            visible = "/run/harness-prompt.txt"
            if self.active and not planning:
                staged = self.storage / "inputs" / (uuid4().hex + ".txt")
                _copy_files(prompt, staged)
            else:
                staged = self.storage / "inputs" / "planned-prompt.txt"
            plan.argv = [visible if arg == str(prompt) else arg for arg in plan.argv]
            prompt_mount = ["--ro-bind", str(staged), visible]
        prefix = self._base_prefix()
        if prompt_mount:
            position = prefix.index("--remount-ro", len(prefix) - 6)
            prefix[position:position] = prompt_mount
        # cwd can be a project subdirectory, but the whole workspace is mounted.
        prefix[-2] = str(cwd)
        self._remember_policy(prefix, "agent")
        plan.argv = prefix + plan.argv
        if plan.prompt_arg_index is not None:
            plan.prompt_arg_index += len(prefix)
        plan.notes.append("Strict filesystem environment; host networking is inherited.")
        return prefix

    def start(self, *, deadline: RunDeadline | None = None) -> None:
        if sys.platform != "linux":
            raise ValueError("Strict experiment environments require Linux")
        _private_directory(self.store.parent)
        _private_directory(self.store)
        for name in ("storage", "registry", "locks"):
            _private_directory(self.store / name)
        self._lock("workspace-" + hashlib.sha256(str(self.workspace).encode()).hexdigest() + ".lock")
        self.storage.mkdir(mode=0o700)
        for name in ("home", "tmp", "var-tmp", "run", "inputs", "probe-workspace"):
            (self.storage / name).mkdir(mode=0o700)
        (self.storage / "run/user" / str(os.getuid())).mkdir(mode=0o700, parents=True)
        (self.storage / "canary").write_text("controller protected canary\n")
        owner = _linux_process(os.getpid())
        self.record = {"schema_version": 1, "environment_id": self.identifier,
                       "uid": os.getuid(), "checkout": str(HARNESS_ROOT), "boot": _boot_identity(),
                       "controller": owner.identity(), "storage_device": self.storage.stat().st_dev,
                       "storage_inode": self.storage.stat().st_ino, "run_dir": str(self.run_dir), "status": "preparing"}
        self._save()
        self._preflight(deadline)
        if deadline:
            deadline.check()
        # Registry mutations and cleanup are serialized independently of the
        # workspace lock, so unrelated workspaces may run concurrently.
        self._lock("registry.lock")
        try:
            if self.settings["cleanup_previous"]:
                self._cleanup_previous()
        finally:
            os.close(self.locks.pop())
        for value in self.settings["copy_home_paths"]:
            if deadline:
                deadline.check()
            source = self.home / value
            self._check_readonly(source)
            # Reject links in *every* source component, not only the leaf.
            for parent in [source, *source.parents]:
                if parent == self.home:
                    break
                if parent.is_symlink():
                    raise ValueError(f"Copied home configuration contains a symlink: {source}")
            _copy_files(source, self.storage / "home" / value)
            copied = self.storage / "home" / value
            for candidate in ([copied] if copied.is_file() else copied.rglob("*")):
                _check_server_file(candidate)
        self.active = True
        self.record["status"] = "active"
        self._save()

    def _preflight(self, deadline: RunDeadline | None = None) -> None:
        script = r'''
import os, pathlib, subprocess, sys
def denied(fn):
    try: fn()
    except OSError: return
    raise AssertionError("protected operation unexpectedly succeeded")
canary = pathlib.Path('/.__harness_readonly')
assert canary.read_text() == 'controller protected canary\n'
denied(lambda: canary.write_text('changed'))
denied(lambda: pathlib.Path('/.__unauthorized').write_text('changed'))
hidden = pathlib.Path(sys.argv[1])
denied(lambda: hidden.read_text())
home = pathlib.Path.home()
p = home / '.harness-preflight'
p.write_text('allowed')
link = home / '.harness-preflight-link'
link.symlink_to(hidden)
denied(lambda: link.write_text('changed'))
denied(lambda: os.link(canary, home / '.harness-preflight-hardlink'))
subprocess.run([sys.executable, '-I', '-c', 'import pathlib; pathlib.Path("/tmp/probe-child").write_text("ok")'], check=True)
status = pathlib.Path('/proc/self/status').read_text()
assert 'NoNewPrivs:\t1' in status
assert 'CapEff:\t0000000000000000' in status
denied(lambda: os.fstat(int(sys.argv[2])))
p.unlink(); link.unlink()
'''
        prefix = self._base_prefix(workspace_source=self.storage / "probe-workspace", preflight=True)
        # Use the distribution Python so no private virtualenv needs exposing.
        descriptor = os.open(self.storage / "canary", os.O_RDONLY)
        try:
            # Deliberately inheritable canary: the launch must close it.
            inherited = fcntl.fcntl(descriptor, fcntl.F_DUPFD, 128)
            os.set_inheritable(inherited, True)
            try:
                command = prefix + ["/usr/bin/python3", "-I", "-c", script, str(self.storage / "canary"), str(inherited)]
                timeout = min(20, deadline.check()) if deadline else 20
                proc = subprocess.run(command, env=self.child_environment(os.environ), stdin=subprocess.DEVNULL,
                                      capture_output=True, text=True, timeout=timeout, close_fds=True)
            finally:
                os.close(inherited)
        finally:
            os.close(descriptor)
        if proc.returncode:
            self.preflight = {"status": "failed", "stderr": proc.stderr[-4000:]}
            raise ValueError("Strict filesystem preflight failed: " + proc.stderr[-2000:])
        if (self.storage / "canary").read_text() != "controller protected canary\n":
            raise ValueError("Strict filesystem preflight changed a protected canary")
        (self.storage / "tmp/probe-child").unlink()
        self.preflight = {"status": "passed", "checks": ["readonly", "hidden_host_paths", "minimal_root",
                          "managed_home", "symlinks", "hardlinks", "child_process", "inherited_fds", "no_new_privs", "capabilities"]}

    def prepare_workspace(self, *, deadline: RunDeadline | None = None) -> None:
        self.hardlinks += materialize_hardlinks(self.workspace, deadline)

    def track(self, proc: subprocess.Popen) -> None:
        process = _linux_process(proc.pid)
        if process is not None:
            self.processes.append(process.identity())
            self._save()

    def collect_outputs(self, run_dir: Path, *, claude_debug: bool = False) -> None:
        visible = self.output_directory(run_dir)
        source = self.backing(visible)
        try:
            _managed_path(self.storage / "home", source)
            target = Path(run_dir) / "agent-output"
            if target.exists():
                raise ValueError("Agent output was already collected")
            _copy_files(source, target, visible_claude_log=visible / "claude-debug.log" if claude_debug else None)
            for relative in ("claude-debug.log", "telemetry/provider-requests.jsonl"):
                path = target / relative
                if path.is_file():
                    _copy_files(path, Path(run_dir) / relative)
        except (OSError, ValueError, RecursionError) as exc:
            self.output_errors.append(f"{type(exc).__name__}: {exc}")

    def validation_launch(self, spec, directory: Path, env: dict, *, planning: bool = False,
                          deadline: RunDeadline | None = None) -> tuple[list[str], dict]:
        writable = []
        for value in self.settings["validation_writable_paths"]:
            path = self.workspace / value
            if path.resolve() != path or (not planning and not path.is_dir()):
                raise ValueError(f"Validation writable path must be an existing directory without symlink aliases: {path}")
            if not planning:
                materialize_hardlinks(path, deadline)
            writable.append(path)
        extra = [HARNESS_ROOT / "agent_harness", HARNESS_ROOT / "configs/validation"]
        for arg in spec.command:
            if Path(arg).is_absolute() and Path(arg).is_file():
                extra.append(Path(arg).resolve())
        frozen = env.get("AGENT_HARNESS_RESULT_REFERENCE_FILE")
        if frozen:
            # Expose this exact immutable reference, without the results tree.
            frozen_source = Path(frozen)
        else:
            frozen_source = None
        prefix = self._base_prefix(role="validation", writable=writable, extra=extra)
        position = prefix.index("--remount-ro", len(prefix) - 6)
        prefix[position:position] = ["--bind", str(directory), str(directory)]
        if frozen_source is not None:
            prefix[position:position] = ["--ro-bind", str(frozen_source), str(frozen_source)]
        prefix[-2] = str(spec.cwd)
        self._remember_policy(prefix, "validation")
        child_env = self.child_environment(env)
        child_env["AGENT_HARNESS_VALIDATION_DIR"] = str(directory)
        return prefix + spec.command, child_env

    def holdout_launch(self, frozen, visible_build, build, output, observer, document, scratch, worker,
                       *, readonly_build=False, role="holdout"):
        """Fresh home and readonly frozen source; no reference-output mount.

        Only this controller constructs these four explicit execution mounts.
        The observer is a copied binary, not a mount of its private suite parent.
        """
        peer = ExperimentEnvironment(copy.deepcopy(self.settings), self.workspace, store=self.store)
        peer.storage = scratch / ("phase-" + uuid4().hex)
        peer.storage.mkdir(mode=0o700)
        for name in ("home", "tmp", "var-tmp", "run"):
            (peer.storage / name).mkdir(mode=0o700)
        (peer.storage / "run/user" / str(os.getuid())).mkdir(mode=0o700, parents=True)
        peer.run_dir = self.run_dir
        peer.blocks = list(self.blocks)
        peer.protected_paths = list(self.protected_paths)
        prefix = peer._base_prefix(workspace_source=frozen, role="holdout", extra=[worker])
        position = prefix.index("--remount-ro", len(prefix) - 6)
        prefix[position:position] = ["--ro-bind" if readonly_build else "--bind", str(build), str(visible_build),
            "--bind", str(output), "/run/holdout-output",
            "--ro-bind", str(observer), "/run/holdout-observer.so",
            "--ro-bind", str(document), "/run/holdout-input.json"]
        self._remember_policy(prefix, role + ("_run" if readonly_build else "_build"))
        # Provider credentials, shell startup hooks, and coding-time settings
        # have no role in a benchmark execution environment.
        env = peer.child_environment({"PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
                                      "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"})
        return prefix + ["/usr/bin/python3", "-I", str(worker), "/run/holdout-input.json"], env

    def _cleanup_previous(self) -> None:
        for path in sorted((self.store / "registry").glob("*.json")):
            if path == self.registry:
                continue
            reason = None
            identifier = path.stem
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise ValueError("unverified registry file")
                record = json.loads(path.read_text())
                if (record.get("schema_version") != 1 or record.get("environment_id") != identifier
                        or record.get("uid") != os.getuid() or record.get("checkout") != str(HARNESS_ROOT)
                        or len(identifier) != 32 or any(c not in "0123456789abcdef" for c in identifier)):
                    raise ValueError("unverified ownership")
                storage = self.store / "storage" / identifier
                if record.get("status") == "removed":
                    continue
                if record.get("status") != "inactive":
                    raise ValueError("active, unfinished, or retained environment")
                if record.get("boot") == _boot_identity() and any(
                        _matches(_linux_process(p["pid"]), p, os.getuid()) for p in record.get("processes", [])):
                    raise ValueError("environment processes are still alive")
                actual = storage.lstat()
                if (not stat.S_ISDIR(actual.st_mode) or actual.st_uid != os.getuid()
                        or (actual.st_dev, actual.st_ino) != (record.get("storage_device"), record.get("storage_inode"))):
                    raise ValueError("storage root replaced or unverified")
                if not record.get("tree_identity") or _tree_identity(storage) != record["tree_identity"]:
                    raise ValueError("storage changed after finalization")
                if not shutil.rmtree.avoids_symlink_attacks:
                    raise ValueError("safe directory deletion is unavailable")
                shutil.rmtree(storage)
                record["status"] = "removed"
                _write_json(path, record)
                self.cleanup["removed"].append(identifier)
            except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
                reason = str(exc)
            if reason:
                self.cleanup["retained"].append({"environment_id": identifier, "reason": reason})

    def close(self) -> None:
        try:
            if self.record:
                alive = []
                for identity in self.processes:
                    process = _linux_process(identity["pid"])
                    if _matches(process, identity, os.getuid()):
                        # Only the recorded Bubblewrap launcher is signalled;
                        # its private PID namespace kills descendants on exit.
                        # A pidfd pins the process across PID reuse. Without
                        # that facility, retain a still-live environment.
                        try:
                            fd = os.pidfd_open(process.pid)
                        except (OSError, AttributeError):
                            fd = None
                        if fd is not None:
                            try:
                                if _matches(_linux_process(process.pid), identity, os.getuid()):
                                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            finally:
                                os.close(fd)
                        alive.append(identity)
                deadline = time.monotonic() + 3
                while alive and time.monotonic() < deadline:
                    alive = [p for p in alive if _matches(_linux_process(p["pid"]), p, os.getuid())]
                    if alive:
                        time.sleep(0.02)
                self.record["status"] = "inactive" if self.active and not alive and not self.output_errors else "retained"
                if alive:
                    self.record["retained_reason"] = "Environment processes are still alive"
                self.record["preflight"] = self.preflight
                try:
                    self.record["tree_identity"] = _tree_identity(self.storage)
                except (OSError, ValueError, RecursionError) as exc:
                    self.record["status"] = "retained"
                    self.record["retained_reason"] = f"Cannot verify finalized storage: {type(exc).__name__}"
                self._save()
        finally:
            self.active = False
            for fd in reversed(self.locks):
                os.close(fd)
            self.locks.clear()
