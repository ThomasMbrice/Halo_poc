"""
Parser: YAML workflow definition → GraphSpec (typed DAG).

Key transformation: dependency decoupling — embedded tool calls inside LLM
prompts are extracted into standalone schedulable Tool nodes so the optimizer
can see and schedule CPU work explicitly.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Any

import yaml

from halo.models import GraphSpec, Node

logger = logging.getLogger(__name__)


class Parser:
    """
    Converts a YAML workflow definition into a GraphSpec.

    Workflow YAML format:
        workflow:
          name: "my_workflow"
          nodes:
            - id: planner
              type: LLM
              model: Qwen/Qwen2.5-14B-Instruct
              system_prompt: "You are a planning agent..."
              user_prompt_template: "Analyze: {input}"
              parents: []

            - id: fetch_data
              type: Tool
              tool: sql
              query_template: "SELECT * FROM revenue WHERE date = '{date}'"
              parents: [planner]

            - id: analyzer
              type: LLM
              model: Qwen/Qwen2.5-14B-Instruct
              system_prompt: "Analyze the following data..."
              user_prompt_template: "Data: {fetch_data.output}\nQuery: {input}"
              parents: [fetch_data]
    """

    def parse_file(self, path: str | Path) -> GraphSpec:
        with open(path) as f:
            raw = yaml.safe_load(f)
        return self._parse_raw(raw)

    def parse_string(self, yaml_str: str) -> GraphSpec:
        raw = yaml.safe_load(yaml_str)
        return self._parse_raw(raw)

    def parse_dict(self, raw: dict) -> GraphSpec:
        return self._parse_raw(raw)

    def _parse_raw(self, raw: dict) -> GraphSpec:
        wf = raw.get("workflow", raw)
        name = wf.get("name", "unnamed")
        raw_nodes: list[dict] = wf.get("nodes", [])

        if not raw_nodes:
            raise ValueError("Workflow must define at least one node")

        nodes: dict[str, Node] = {}
        edges: list[tuple[str, str]] = []

        for raw_node in raw_nodes:
            node = self._build_node(raw_node)
            if node.id in nodes:
                raise ValueError(f"Duplicate node id: {node.id!r}")
            nodes[node.id] = node

            for parent_id in node.parents:
                if parent_id not in {n["id"] for n in raw_nodes}:
                    raise ValueError(
                        f"Node {node.id!r} references unknown parent {parent_id!r}"
                    )
                edges.append((parent_id, node.id))

        spec = GraphSpec(name=name, nodes=nodes, edges=edges)

        # Validate: must be a DAG (no cycles)
        try:
            spec.topological_order()
        except ValueError as e:
            raise ValueError(f"Workflow {name!r}: {e}") from e

        logger.info(
            "Parsed workflow %r: %d nodes (%d LLM, %d Tool), %d edges",
            name,
            len(nodes),
            len(spec.llm_nodes()),
            len(spec.tool_nodes()),
            len(edges),
        )
        return spec

    def _build_node(self, raw: dict[str, Any]) -> Node:
        node_id = raw.get("id")
        if not node_id:
            raise ValueError(f"Node missing 'id' field: {raw}")

        node_type_str = raw.get("type", "").upper()
        if node_type_str not in ("LLM", "TOOL"):
            raise ValueError(
                f"Node {node_id!r}: 'type' must be 'LLM' or 'Tool', got {raw.get('type')!r}"
            )

        parents: list[str] = raw.get("parents", [])

        if node_type_str == "LLM":
            return Node(
                id=node_id,
                node_type="LLM",
                parents=parents,
                model=raw.get("model"),
                system_prompt=raw.get("system_prompt", ""),
                user_prompt_template=raw.get("user_prompt_template", "{input}"),
                max_tokens=int(raw.get("max_tokens", 1024)),
                temperature=float(raw.get("temperature", 0.0)),
            )
        else:
            tool_kind = raw.get("tool", "function")
            if tool_kind not in ("sql", "http", "function"):
                raise ValueError(
                    f"Node {node_id!r}: unknown tool kind {tool_kind!r}. "
                    "Must be 'sql', 'http', or 'function'."
                )
            return Node(
                id=node_id,
                node_type="Tool",
                parents=parents,
                tool_kind=tool_kind,
                query_template=raw.get("query_template"),
                endpoint=raw.get("endpoint"),
                function_name=raw.get("function_name"),
                args=raw.get("args", {}),
            )
