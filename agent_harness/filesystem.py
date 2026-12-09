"""Apply a common Linux filesystem restriction to agent process trees."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from .adapters import Plan
from .config import resolve_path


def blocked_paths(config: dict, exp: dict, agent: dict, base: Path, *,
                  exposed_run_dir: Path | None = None) -> list[Path]:
    """Combine restrictions; profiles and experiments cannot remove defaults."""
    paths = set()
    for settings in (config.get("defaults") or {}, agent, exp):
        values = settings.get("blocked_paths", [])
        if not isinstance(values, list) or any(
                not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("blocked_paths must be an array of nonempty directory paths")
        paths.update(resolve_path(value, base) for value in values)
    # A blocked results root is reopened only for the current run. Keep explicit
    # restrictions inside that run instead of discarding them as redundant.
    return [path for path in sorted(paths) if not any(
        parent in paths and not (exposed_run_dir is not None
                                 and parent == exposed_run_dir.parent
                                 and path.is_relative_to(exposed_run_dir))
        for parent in path.parents)]


def restrict_agent(plan: Plan, paths: list[Path], *, cwd: Path, prompt: Path,
                   run_dir: Path, agent_kind: str, state_dir: Path,
                   environment: dict, dry_run: bool = False,
                   exposed_run_dir: Path | None = None) -> list[str]:
    """Mask directories before exec; return the prefix used for version probes."""
    if not paths:
        return []
    if sys.platform != "linux":
        raise ValueError("blocked_paths requires Linux and Bubblewrap (bwrap)")
    for path in paths:
        exposes_run = exposed_run_dir is not None and path == exposed_run_dir.parent
        if not path.is_dir() and not (dry_run and exposes_run and not path.exists()):
            raise ValueError(f"blocked_paths requires an existing directory: {path}")
        for needed in (cwd, prompt, run_dir, state_dir):
            if (needed.is_relative_to(path)
                    and not (exposes_run and needed.is_relative_to(exposed_run_dir))):
                raise ValueError(f"blocked_paths would hide required path {needed}: {path}")
    bundled = Path(__file__).resolve().parent.parent / ".tools" / "bwrap"
    executable = shutil.which("bwrap")
    if executable is None and bundled.is_file() and os.access(bundled, os.X_OK):
        executable = str(bundled)
    if executable is None and not dry_run:
        raise FileNotFoundError("blocked_paths requires Bubblewrap; install the bubblewrap package (bwrap)")

    if agent_kind == "opencode":
        arguments = [arg for index, arg in enumerate(plan.argv) if index != plan.prompt_arg_index]
        options = {arg.split("=", 1)[0] for arg in arguments}
        if options & {"--server", "--attach"}:
            raise ValueError("blocked_paths requires a private OpenCode server; remove --server/--attach")
        if "--no-standalone" in options or any(
                arg.startswith("--standalone=") and arg != "--standalone=true" for arg in arguments):
            raise ValueError("blocked_paths requires OpenCode --standalone")
        if any(environment.get(name) for name in ("OPENCODE_SERVER", "OPENCODE_SERVER_URL", "OPENCODE_ATTACH")):
            raise ValueError("blocked_paths cannot use an external OpenCode server from the environment")
        # Tool execution in an existing server would escape this process tree.
        if "--standalone" not in options:
            index = plan.prompt_arg_index if plan.prompt_arg_index is not None else len(plan.argv)
            plan.argv.insert(index, "--standalone")
            if plan.prompt_arg_index is not None:
                plan.prompt_arg_index += 1
        # Persistent terminal daemons must also be started inside the restriction.
        plan.env["XDG_STATE_HOME"] = str(state_dir)
        plan.notes.append("OpenCode uses a private server and per-run terminal state for blocked_paths.")

    prefix = [executable or "bwrap", "--die-with-parent", "--new-session",
              "--unshare-user", "--unshare-pid", "--cap-drop", "ALL",
              "--bind", "/", "/", "--proc", "/proc", "--dev-bind", "/dev", "/dev"]
    for path in paths:
        if exposed_run_dir is not None and path == exposed_run_dir.parent:
            # Bind sources are resolved on the host. The empty parent hides all
            # sibling runs, including any created after this namespace starts.
            prefix += ["--perms", "755", "--tmpfs", str(path),
                       "--dir", str(exposed_run_dir),
                       "--bind", str(exposed_run_dir), str(exposed_run_dir),
                       "--remount-ro", str(path)]
            plan.notes.append(f"Blocked results directory exposes only the current task run: {exposed_run_dir}")
        else:
            prefix += ["--perms", "000", "--tmpfs", str(path), "--remount-ro", str(path)]
    prefix += ["--chdir", str(cwd), "--"]
    plan.argv = prefix + plan.argv
    if plan.prompt_arg_index is not None:
        plan.prompt_arg_index += len(prefix)
    return prefix
