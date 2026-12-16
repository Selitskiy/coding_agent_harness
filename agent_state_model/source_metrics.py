"""Versioned source-text metrics from a pinned C++/CUDA syntax grammar."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path
import re


FEATURES = ["files.count", "lines.total", "lines.code", "statements.total", "comments.lines", "comments.code_ratio",
            "functions.count", "function.code_lines.mean", "function.code_lines.max",
            "function.statements.mean", "function.statements.max", "function.parameters.mean", "function.parameters.max",
            "function.cyclomatic.total", "function.cyclomatic.mean", "function.cyclomatic.max"]
ANNOTATIONS = ("__DEVICE__", "__HOSTDEV__", "KOKKOS_INLINE_FUNCTION", "KOKKOS_FUNCTION")
RULES = {"version": 1, "scope": "written_source_all_preprocessor_branches",
         "statements": "function_bodies_expression_declaration_control_jump_no_for_header_or_compound",
         "functions": "definitions_including_methods_kernels_and_lambdas_no_prototypes",
         "complexity": "one_plus_if_loop_nondefault_case_catch_ternary_and_or",
         "parameters": "explicit_declarations_no_void_implicit_this_or_template_parameters",
         "annotations_removed": list(ANNOTATIONS)}
_TOKENS = re.compile(
    rb'(?P<raw>(?:u8|u|U|L)?R"(?P<delimiter>[^ ()\\\t\r\n]{0,16})\(.*?\)(?P=delimiter)")'
    rb'|(?P<string>(?:u8|u|U|L)?"(?:\\[\s\S]|[^"\\])*"|\'(?:\\[\s\S]|[^\'\\])*\')'
    rb'|(?P<line>//(?:\\\r?\n|[^\r\n])*)|(?P<block>/\*[\s\S]*?(?:\*/|\Z))', re.DOTALL)
_STATEMENTS = {"expression_statement", "declaration", "if_statement", "for_statement", "for_range_loop",
               "while_statement", "do_statement", "switch_statement", "return_statement", "co_return_statement",
               "break_statement", "continue_statement", "goto_statement", "throw_statement", "try_statement"}
_DECISIONS = {"if_statement", "for_statement", "for_range_loop", "while_statement", "do_statement",
              "catch_clause", "conditional_expression"}


def walk(node):
    yield node
    for child in node.named_children:
        yield from walk(child)


def lexical(raw):
    code, unquoted, comment_rows = bytearray(raw), bytearray(raw), set()
    for match in _TOKENS.finditer(raw):
        start, end = match.span()
        if match.lastgroup in {"line", "block"}:
            comment_rows.update(range(raw.count(b"\n", 0, start), raw.count(b"\n", 0, end - 1) + 1))
            for i in range(start, end):
                if raw[i] not in (10, 13):
                    code[i] = 32
        for i in range(start, end):
            if raw[i] not in (10, 13):
                unquoted[i] = 32
    return code, unquoted, comment_rows


def _body_nodes(node):
    for child in node.named_children:
        if child.type in {"function_definition", "lambda_expression"}:
            continue  # Nested callables own their statements and decisions.
        yield child
        yield from _body_nodes(child)


class SourceMetrics:
    def __init__(self):
        try:
            from tree_sitter import Language, Parser
            import tree_sitter_cuda
        except ImportError as exc:
            raise ImportError("Source metrics require: python3 -m pip install -e '.[state-model-code]'") from exc
        self.parser = Parser(Language(tree_sitter_cuda.language()))
        self.config = {**RULES, "backend": "tree-sitter-cuda", "tree_sitter": version("tree-sitter"),
                       "grammar": version("tree-sitter-cuda"),
                       "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def file(self, path, original):
        raw = original.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        result = {"path": path, "sha256": hashlib.sha256(original).hexdigest(), "lines.total": len(raw.splitlines())}
        try:
            raw.decode("utf-8")
        except UnicodeError:
            return {**result, "structural_available": False, "reason": "Source is not UTF-8"}
        code, unquoted, comment_rows = lexical(raw)
        code_lines = [bool(line.strip()) for line in bytes(code).splitlines()]
        result.update({"lines.code": sum(code_lines), "comments.lines": len(comment_rows)})
        normalized = bytearray(raw)
        for match in re.finditer(rb'\b(?:' + b'|'.join(s.encode() for s in ANNOTATIONS) + rb')\b', bytes(unquoted)):
            line_start = raw.rfind(b"\n", 0, match.start()) + 1
            if not raw[line_start:match.start()].lstrip().startswith(b"#"):
                normalized[match.start():match.end()] = b" " * (match.end() - match.start())
        root = self.parser.parse(bytes(normalized)).root_node
        errors = [{"line": n.start_point.row + 1, "type": n.type} for n in walk(root) if n.type == "ERROR" or n.is_missing]
        if errors:
            return {**result, "structural_available": False, "reason": "Syntax parse errors", "parse_errors": errors[:30]}
        functions = []
        for node in walk(root):
            if node.type not in {"function_definition", "lambda_expression"}:
                continue
            body = node.child_by_field_name("body")
            if body is None:
                continue
            declarator = node.child_by_field_name("declarator")
            function_declarator = next((n for n in walk(declarator) if n.type == "function_declarator"), None) if declarator else None
            parameters = (function_declarator.child_by_field_name("parameters") if function_declarator else
                          declarator.child_by_field_name("parameters") if declarator else None)
            parameter_count = sum(n.type in {"parameter_declaration", "optional_parameter_declaration", "variadic_parameter_declaration"}
                                  and raw[n.start_byte:n.end_byte].strip() != b"void"
                                  for n in parameters.named_children) if parameters else 0
            nodes = list(_body_nodes(body))
            statements = sum(n.type in _STATEMENTS and not (
                n.parent.type in {"for_statement", "for_range_loop", "init_statement", "condition_clause"}
                and n != n.parent.child_by_field_name("body")) for n in nodes)
            complexity = 1 + sum(n.type in _DECISIONS or
                (n.type == "case_statement" and raw[n.start_byte:n.start_byte + 4] == b"case") or
                (n.type == "binary_expression" and n.child_by_field_name("operator") is not None
                 and n.child_by_field_name("operator").text in {b"&&", b"||"}) for n in nodes)
            name = function_declarator.child_by_field_name("declarator") if function_declarator else None
            functions.append({"name": name.text.decode("utf-8") if name else "<lambda>",
                              "line": node.start_point.row + 1, "end_line": node.end_point.row + 1,
                              "code_lines": sum(code_lines[node.start_point.row:node.end_point.row + 1]),
                              "statements": statements, "parameters": parameter_count, "cyclomatic": complexity})
        return {**result, "structural_available": True, "functions": functions}

    def extract(self, files):
        details = [self.file(name, raw) for name, raw in sorted(files.items())]
        values = dict.fromkeys(FEATURES)
        values.update({"files.count": len(files), "lines.total": sum(r["lines.total"] for r in details)})
        lexical_complete = all("lines.code" in r for r in details)
        if lexical_complete:
            code = sum(r["lines.code"] for r in details)
            comments = sum(r["comments.lines"] for r in details)
            values.update({"lines.code": code, "comments.lines": comments,
                           "comments.code_ratio": comments / code if code else None})
        if all(r["structural_available"] for r in details):
            functions = [f for r in details for f in r["functions"]]
            values["functions.count"] = len(functions)
            values["statements.total"] = sum(f["statements"] for f in functions)
            values["function.cyclomatic.total"] = sum(f["cyclomatic"] for f in functions)
            for key in ("code_lines", "statements", "parameters", "cyclomatic"):
                column = [f[key] for f in functions]
                values[f"function.{key}.mean"] = sum(column) / len(column) if column else None
                values[f"function.{key}.max"] = max(column) if column else None
        return [values[key] for key in FEATURES], {"configuration": self.config, "features": values, "files": details}
