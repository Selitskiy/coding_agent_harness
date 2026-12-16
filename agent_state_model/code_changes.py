"""Conservative edit evidence from saved tool records; never execute their inputs.

Native editing tools give reported changes. Shell parsing gives heuristics only:
it cannot prove that a branch ran, resolve a working directory, or detect every
indirect write. Neither category is a verified before/after filesystem diff.
"""
from __future__ import annotations

import ast
import fnmatch
import json
from pathlib import PurePosixPath
import posixpath
import re
import shlex


DEFAULT_INCLUDE = (
    "*.py", "*.pyi", "*.c", "*.h", "*.cc", "*.hh", "*.cpp", "*.hpp", "*.cxx", "*.hxx",
    "*.cu", "*.cuh", "*.f", "*.f90", "*.rs", "*.go", "*.java", "*.kt", "*.swift",
    "*.js", "*.jsx", "*.ts", "*.tsx", "*.vue", "*.svelte", "*.html", "*.css", "*.scss",
    "*.sh", "*.bash", "*.cmake", "CMakeLists.txt", "Makefile", "Dockerfile", "*.mk",
    "*.json", "*.yaml", "*.yml", "*.toml", "*.ini", "*.cfg", "*.xml", "*.sql",
)
DEFAULT_EXCLUDE = (
    "/tmp/*", "/var/tmp/*", "/dev/*", "build/*", "*/build/*", "build_*/*", "*/build_*/*",
    "cmake-build-*/*", "*/cmake-build-*/*", "*/.git/*", "*/node_modules/*",
    "*/__pycache__/*", "*/results/*", "*/artifacts/*",
)


def aggregation_config(mode="identity", include=None, exclude=None) -> dict:
    if mode not in {"none", "identity", "code-change"}:
        raise ValueError(f"Unknown aggregation mode: {mode}")
    result = {"version": 1, "mode": mode}
    if mode == "code-change":
        result.update(include=list(DEFAULT_INCLUDE if include is None else include),
                      exclude=list(DEFAULT_EXCLUDE if exclude is None else exclude),
                      detector="reported_native_and_heuristic_shell", boundary="after_result",
                      parallel_edits="wait_for_pending_edits")
    elif include is not None or exclude is not None:
        raise ValueError("Code-change path filters require --aggregation code-change")
    return result


def _object(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_text(v) for v in value)
    if isinstance(value, dict):
        return _text(value.get("text", value.get("content", value.get("output", ""))))
    return ""


def _patch_paths(patch: str) -> list[str]:
    paths = re.findall(r"^\*\*\* (?:Add File|Update File|Delete File|Move to):\s*(.+)$", patch, re.M)
    if not paths:
        paths = re.findall(r"^(?:\+\+\+|---) (?:[ab]/)?([^\t\n]+)", patch, re.M)
    return [p.strip() for p in paths if p.strip() != "/dev/null"]


def _python_paths(script: str) -> list[str]:
    """Resolve literal paths in common Python writers, without evaluation/imports."""
    try:
        tree = ast.parse(script)
    except (SyntaxError, ValueError):
        return []
    variables, paths = {}, []

    def literal(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return variables.get(node.id)
        if isinstance(node, ast.Call) and node.args:
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if name == "Path":
                return literal(node.args[0])
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
            left, right = literal(node.left), literal(node.right)
            if left is not None and right is not None:
                return str(PurePosixPath(left) / right) if isinstance(node.op, ast.Div) else left + right
        return None

    class Writers(ast.NodeVisitor):
        # Visit statements in order, without executing branches or expressions.
        def visit_Assign(self, node):
            value = literal(node.value)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    variables[target.id] = value
            self.generic_visit(node)

        def visit_AnnAssign(self, node):
            if isinstance(node.target, ast.Name):
                variables[node.target.id] = literal(node.value)
            self.generic_visit(node)

        def visit_Call(self, node):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name == "open":
                mode = literal(node.args[1]) if len(node.args) > 1 else "r"
                for keyword in node.keywords:
                    if keyword.arg == "mode":
                        mode = literal(keyword.value)
                target = literal(node.args[0]) if node.args else None
                if target and mode and any(c in mode for c in "wax+"):
                    paths.append(target)
            elif isinstance(func, ast.Attribute) and name in {"write_text", "write_bytes", "unlink", "rename", "replace"}:
                target = literal(func.value)
                if target:
                    paths.append(target)
                    if name in {"rename", "replace"} and node.args:
                        destination = literal(node.args[0])
                        if destination:
                            paths.append(destination)
            self.generic_visit(node)

    Writers().visit(tree)
    return paths


def _shell_paths(command: str) -> list[str]:
    paths = _patch_paths(command) if re.search(r"\bapply_patch\b", command) else []
    heredoc = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)^\1\s*$", re.M | re.S)
    for match in heredoc.finditer(command):
        paths.extend(_python_paths(match[2]))
    shell = heredoc.sub("", command)
    try:
        lexer = shlex.shlex(shell, posix=True, punctuation_chars=";&|<>\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return list(dict.fromkeys(paths))
    segments, current = [], []
    for token in tokens + ["\n"]:
        if token and all(c in ";&|\n" for c in token):
            if current:
                segments.append(current)
            current = []
        else:
            current.append(token)
    for tokens in segments:
        for i, token in enumerate(tokens[:-1]):
            if token in {">", ">>", ">|"}:
                paths.append(tokens[i + 1])
        executable = PurePosixPath(tokens[0]).name
        if executable in {"tee", "rm", "unlink"}:
            paths.extend(t for t in tokens[1:] if not t.startswith("-"))
        elif executable in {"cp", "mv", "install"} and len(tokens) >= 3:
            paths.append(tokens[-1])
            if executable == "mv":
                paths.extend(t for t in tokens[1:-1] if not t.startswith("-"))
        elif executable in {"sed", "perl"} and any(t.startswith("-i") or t.startswith("-pi") for t in tokens[1:]):
            # Script arguments fail the source-path glob in ordinary commands.
            paths.extend(t for t in tokens[2:] if not t.startswith("-"))
        elif re.fullmatch(r"python[\d.]*", executable) and "-c" in tokens:
            index = tokens.index("-c") + 1
            if index < len(tokens):
                paths.extend(_python_paths(tokens[index]))
    return list(dict.fromkeys(paths))


def _candidate(name, inputs):
    inputs = _object(inputs)
    leaf = re.split(r"__|[./]", str(name))[-1].lower()
    if leaf in {"bash", "shell", "exec_command", "run_shell_command", "command_execution"}:
        command = inputs.get("command", inputs.get("cmd", "")) if isinstance(inputs, dict) else inputs
        if isinstance(command, list):
            command = " ".join(str(c) for c in command)
        paths = _shell_paths(command) if isinstance(command, str) else []
        return {"confidence": "heuristic", "operation": "shell_write", "paths": paths} if paths else None
    if leaf in {"apply_patch", "file_change"}:
        patch = inputs.get("patch", inputs.get("input", "")) if isinstance(inputs, dict) else inputs
        paths = _patch_paths(patch) if isinstance(patch, str) else []
    elif leaf in {"edit", "write", "multiedit", "write_file", "edit_file", "create_file", "delete_file",
                  "replace_string_in_file", "replace_file_content"} and isinstance(inputs, dict):
        if "old_string" in inputs and inputs.get("old_string") == inputs.get("new_string"):
            return None
        paths = [inputs[k] for k in ("file_path", "filePath", "path", "filename") if isinstance(inputs.get(k), str)]
    else:
        return None
    return {"confidence": "reported", "operation": leaf, "paths": list(dict.fromkeys(paths))} if paths else None


def _outcome(output, *, status=None, is_error=None, exit_code=None) -> dict:
    obj = _object(output)
    if isinstance(obj, dict):
        metadata = obj.get("metadata") or {}
        exit_code = obj.get("exit_code", metadata.get("exit_code", exit_code) if isinstance(metadata, dict) else exit_code)
        is_error = obj.get("isError", obj.get("is_error", is_error))
    text = _text(obj)
    match = re.search(r"(?:Process exited with code|Exit code:)\s*(-?\d+)", text, re.I)
    if match:
        exit_code = int(match[1])
    running = re.search(r"Process running with session ID\s+(\d+)", text, re.I)
    process = obj.get("session_id") if isinstance(obj, dict) and exit_code is None else None
    if running or process:
        return {"status": "running", "process_id": str(running[1] if running else process)}
    if is_error or status in {"failed", "error", "declined", "cancelled"} or (exit_code is not None and exit_code != 0):
        result = "error"
    elif (status in {"completed", "success"} or is_error is False or exit_code == 0
          or re.match(r"\s*(?:Success[.!]|Successfully\b|Created file successfully:)", text)):
        result = "completed"
    else:
        result = "unknown"
    no_change = bool(re.search(r"\b(?:no changes (?:were |are )?(?:made|needed|to apply)|nothing to (?:change|apply)|already (?:updated|up.to.date))\b", text, re.I))
    return {"status": result, "no_change": no_change}


def tool_records(record: dict, kind: str) -> list[dict]:
    """Small structured tool envelopes retained alongside normalized text."""
    result = []

    def request(name, inputs, call_id, phase="request", **outcome):
        value = {"phase": phase, "tool": str(name), "call_id": str(call_id or ""), **outcome}
        candidate = _candidate(name, inputs)
        if candidate:
            value["candidate"] = candidate
        obj = _object(inputs)
        if str(name).split(".")[-1] == "write_stdin" and isinstance(obj, dict):
            value["process_id"] = str(obj.get("session_id", ""))
        result.append(value)

    if kind == "claude":
        message = record.get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") in {"tool_use", "server_tool_use"}:
                request(block.get("name", ""), block.get("input"), block.get("id"))
            elif block.get("type") == "tool_result":
                result.append({"phase": "result", "call_id": str(block.get("tool_use_id") or ""),
                               **_outcome(block.get("content"), is_error=block.get("is_error", False))})
    elif kind == "codex":
        payload = record.get("payload") or {}
        typ = payload.get("type") if isinstance(payload, dict) else None
        if record.get("type") == "response_item":
            if typ in {"function_call", "custom_tool_call"}:
                request(payload.get("name", ""), payload.get("arguments", payload.get("input")), payload.get("call_id"))
            elif typ in {"function_call_output", "custom_tool_call_output"}:
                result.append({"phase": "result", "call_id": str(payload.get("call_id") or ""),
                               **_outcome(payload.get("output"))})
        elif record.get("type") == "item.completed":
            item = record.get("item") or {}
            typ = item.get("type")
            if typ == "file_change":
                paths = [c["path"] for c in item.get("changes", []) if isinstance(c, dict) and isinstance(c.get("path"), str)]
                value = {"phase": "complete", "tool": typ, "call_id": str(item.get("id", "")),
                         **_outcome("", status=item.get("status"))}
                if paths:
                    value["candidate"] = {"confidence": "reported", "operation": typ, "paths": paths}
                result.append(value)
            elif typ in {"command_execution", "mcp_tool_call"}:
                request(item.get("tool", typ), {"command": item.get("command", "")} if typ == "command_execution" else item.get("arguments"),
                        item.get("id"), "complete", **_outcome(item.get("aggregated_output", item.get("result", "")),
                        status=item.get("status"), exit_code=item.get("exit_code")))
    elif kind == "opencode" and record.get("type") == "tool_use":
        part = record.get("part") or {}
        state = part.get("state") or {}
        request(part.get("tool", ""), state.get("input"), part.get("callID", part.get("id", part.get("partID"))),
                "complete", **_outcome(state.get("output", state.get("error", "")), status=state.get("status")))
    return result


class ChangeDetector:
    """Correlate tool outcomes within a session, including polled shell processes."""

    def __init__(self, config: dict, workspace_root=""):
        self.config = config
        self.workspace = PurePosixPath(workspace_root) if workspace_root else None
        self.pending, self.processes = {}, {}

    def _paths(self, paths):
        result = []
        for path in paths:
            if not isinstance(path, str) or not path or "$" in path or "\n" in path:
                continue
            path = posixpath.normpath(path)
            value = PurePosixPath(path)
            if value.is_absolute() and self.workspace and not value.is_relative_to(self.workspace):
                continue
            relative = str(value.relative_to(self.workspace)) if value.is_absolute() and self.workspace else path
            if not any(fnmatch.fnmatch(relative, p) or fnmatch.fnmatch(value.name, p) for p in self.config["include"]):
                continue
            if any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(relative, p) for p in self.config["exclude"]):
                continue
            result.append(path)
        return list(dict.fromkeys(result))

    def consume(self, event, reference: dict) -> list[dict]:
        scope = event.session or event.source
        changes = []
        for tool in event.tools:
            key = (scope, tool["call_id"])
            phase = tool["phase"]
            if phase in {"request", "complete"}:
                candidate = tool.get("candidate")
                paths = self._paths(candidate["paths"]) if candidate else []
                entry = ({**candidate, "paths": paths, "tool": tool["tool"],
                          "call_id": tool["call_id"], "request": reference} if paths else None)
                process_key = (scope, tool.get("process_id", ""))
                if not entry and tool.get("process_id"):
                    entry = self.processes.pop(process_key, None)
                if phase == "request":
                    if entry and tool["call_id"]:
                        self.pending[key] = entry
                    continue
            else:
                entry = self.pending.pop(key, None)
            if not entry:
                continue
            if tool.get("status") == "running":
                self.processes[(scope, tool["process_id"])] = entry
            elif tool.get("status") == "completed" and not tool.get("no_change"):
                changes.append({**entry, "result": reference, "status": "completed"})
        return changes

    @property
    def waiting(self):
        return bool(self.pending or self.processes)
