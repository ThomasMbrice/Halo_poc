"""Core data structures for Halo."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal


NodeType = Literal["LLM", "Tool"]
ToolKind = Literal["sql", "http", "function"]


@dataclass
class Node:
    """A schedulable unit of computation in a workflow DAG."""
    id: str
    node_type: NodeType
    parents: list[str] = field(default_factory=list)

    # LLM node fields
    model: str | None = None
    system_prompt: str | None = None
    user_prompt_template: str | None = None  # may reference parent outputs via {var}
    max_tokens: int = 1024
    temperature: float = 0.0

    # Tool node fields
    tool_kind: ToolKind | None = None
    query_template: str | None = None   # SQL with {param} placeholders
    endpoint: str | None = None         # HTTP URL
    function_name: str | None = None    # local function to call
    args: dict[str, Any] = field(default_factory=dict)

    def is_llm(self) -> bool:
        return self.node_type == "LLM"

    def is_tool(self) -> bool:
        return self.node_type == "Tool"


@dataclass
class GraphSpec:
    """Typed intermediate representation of a workflow, produced by the Parser."""
    name: str
    nodes: dict[str, Node]           # node_id -> Node
    edges: list[tuple[str, str]]     # (parent_id, child_id) precedence constraints

    def children(self, node_id: str) -> list[str]:
        return [dst for src, dst in self.edges if src == node_id]

    def parents(self, node_id: str) -> list[str]:
        return [src for src, dst in self.edges if dst == node_id]

    def llm_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.is_llm()]

    def tool_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.is_tool()]

    def topological_order(self) -> list[str]:
        """Kahn's algorithm for topological sort."""
        in_degree = {nid: 0 for nid in self.nodes}
        for _, dst in self.edges:
            in_degree[dst] += 1
        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        order = []
        while queue:
            nid = queue.pop(0)
            order.append(nid)
            for child in self.children(nid):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
        if len(order) != len(self.nodes):
            raise ValueError("Workflow DAG contains a cycle")
        return order


@dataclass
class WorkerContext:
    """Persistent state of a GPU worker between epochs."""
    worker_id: int
    resident_model: str | None = None        # currently loaded model weights
    warm_kv_prefix: str | None = None        # hash of cached KV state prefix


@dataclass
class SystemState:
    """Full optimizer state at the start of an epoch."""
    completed: frozenset[str]                          # completed LLM node IDs
    worker_contexts: tuple[WorkerContext, ...]         # per-GPU worker state


@dataclass
class EpochAction:
    """The optimizer's decision for a single epoch."""
    batch: frozenset[str]                # LLM node IDs to launch this epoch
    placement: dict[str, int]            # node_id -> worker_id


@dataclass
class ExecutionPlan:
    """Ordered list of epoch actions produced by the Optimizer."""
    actions: list[EpochAction]
    estimated_total_cost: float
    graph_spec: GraphSpec


@dataclass
class NodeResult:
    """Output from executing a single node."""
    node_id: str
    output: Any
    latency_seconds: float
    coalesced: bool = False              # True if result was shared from another call


@dataclass
class BatchResult:
    """Final output from executing a full workflow batch."""
    query_results: list[dict[str, Any]]  # one dict per input query
    total_latency_seconds: float
    metrics: "ExecutionMetrics"


@dataclass
class ExecutionMetrics:
    """Runtime statistics collected by the Processor."""
    total_epochs: int = 0
    total_llm_calls: int = 0
    total_tool_calls: int = 0
    coalesced_tool_calls: int = 0
    model_switches: int = 0
    gpu_idle_seconds: float = 0.0
    kv_cache_hits: int = 0
    kv_cache_misses: int = 0

    @property
    def coalescing_hit_rate(self) -> float:
        if self.total_tool_calls == 0:
            return 0.0
        return self.coalesced_tool_calls / self.total_tool_calls

    @property
    def kv_hit_rate(self) -> float:
        total = self.kv_cache_hits + self.kv_cache_misses
        return self.kv_cache_hits / total if total > 0 else 0.0
