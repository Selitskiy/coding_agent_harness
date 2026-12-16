"""Code-boundary vectors from hash-verified saved source captures."""
from __future__ import annotations

from agent_harness.source_capture import POLICY, read_snapshot
from .source_metrics import FEATURES, SourceMetrics


class CodeBoundary:
    def __init__(self, initial_source="reference", *, extractor=None, source="source-metrics"):
        self.extractor = extractor if extractor is not None else SourceMetrics()
        self.features = getattr(self.extractor, "features", FEATURES)
        self.config = {"version": 1, "source": source, "initial_source": initial_source,
                       "c0_semantics": "reference_original_codebase" if initial_source == "reference" else "actual_segment_start",
                       "cf_semantics": "observed_generated_codebase", "extractor": self.extractor.config,
                       "capture_policy": POLICY, "reference_tree_sha256": None, "source_scope": None}
        if source == "source-embedding":
            self.config.update(transform="identity", loss="squared_l2", dimension=len(self.features))

    def load(self, root, start, terminal):
        beginning, endpoint = start.get("state_capture") or {}, terminal.get("state_capture") or {}
        reference = (beginning.get("references") or {}).get("code", {})
        metadata = {"configuration": self.config, "start_invocation_id": beginning.get("invocation_id"),
                    "end_invocation_id": endpoint.get("invocation_id"), "measurements": {}}
        if reference.get("status") == "complete":
            tree = reference.get("tree_sha256")
            scope = beginning.get("source_scope")
            if not tree or not scope:
                raise ValueError("Source reference lacks tree hash or scope")
            if self.config["reference_tree_sha256"] not in (None, tree) or self.config["source_scope"] not in (None, scope):
                raise ValueError("Incompatible original code reference or source scope; prepare separate datasets")
            # Bind only after verifying the reference's saved bytes.
            try:
                read_snapshot(root, reference)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                metadata["reference_unavailable_reason"] = str(exc)
            else:
                self.config.update(reference_tree_sha256=tree, source_scope=scope)
        vectors = {}
        sources = {"c0": reference if self.config["initial_source"] == "reference" else beginning.get("start", {}),
                   "cf": endpoint.get("end", {})}
        for key, pointer in sources.items():
            metadata[key + "_source"] = pointer
            try:
                if pointer.get("status") != "complete":
                    raise ValueError(pointer.get("reason", "No saved source capture"))
                manifest, files = read_snapshot(root, pointer)
                vector, report = self.extractor.extract(files)
                vectors[key] = vector
                metadata["measurements"][key] = {**report, "tree_sha256": manifest["tree_sha256"]}
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                vectors[key] = [None] * len(self.features)
                metadata[key + "_unavailable_reason"] = str(exc)
        return vectors["c0"], vectors["cf"], metadata


def code_boundary_config(data):
    return data.get("code_boundary") or {"version": 1, "source": "changes"}
