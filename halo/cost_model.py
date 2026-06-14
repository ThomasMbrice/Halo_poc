"""
Cost Model: state-aware latency estimator for the DP solver.

For LLM node v assigned to GPU worker w at state S_e:
    T(w, v, S_e) = T_prep(v) + T_model(v, m_w) + T_infer(v, u_w)

Where:
    T_prep  — upstream CPU tool latency (profiled moving average)
    T_model — model switch penalty (0 if model already resident)
    T_infer — inference latency (reduced by prefix-cache hit discount)
"""

from __future__ import annotations
import logging
from collections import deque

from halo.models import GraphSpec, Node, WorkerContext

logger = logging.getLogger(__name__)

# Rough inference latency estimates (seconds) per (prompt_tokens, gen_tokens).
# In production these come from calibrated throughput curves on target hardware.
# PoC: simple linear model — 0.5ms/token prefill + 20ms/token decode
PREFILL_MS_PER_TOKEN = 0.5
DECODE_MS_PER_TOKEN = 20.0
KV_CACHE_DISCOUNT = 0.15   # prefix-cached prefill costs only 15% of full prefill


class OperatorProfiler:
    """
    Maintains lightweight profiling statistics for tool operators.
    Uses a moving average over recent observed latencies.
    """

    def __init__(self, window: int = 50):
        self._window = window
        # keyed by (tool_kind, canonical_signature)
        self._history: dict[str, deque[float]] = {}

    def record(self, signature: str, latency_s: float) -> None:
        if signature not in self._history:
            self._history[signature] = deque(maxlen=self._window)
        self._history[signature].append(latency_s)

    def estimate(self, signature: str, default_s: float = 0.5) -> float:
        if signature not in self._history or not self._history[signature]:
            return default_s
        samples = self._history[signature]
        return sum(samples) / len(samples)


class CostModel:
    """
    Estimates per-node latency for the DP optimizer, accounting for:
      - CPU tool preparation time (T_prep)
      - GPU model switch cost (T_model)
      - Inference time with optional KV-cache prefix discount (T_infer)
    """

    def __init__(
        self,
        graph: GraphSpec,
        model_load_penalty_s: float = 30.0,
        mu: float = 0.7,
        lambda_: float = 0.1,
        profiler: OperatorProfiler | None = None,
    ):
        self.graph = graph
        self.model_load_penalty_s = model_load_penalty_s
        self.mu = mu
        self.lambda_ = lambda_
        self.profiler = profiler or OperatorProfiler()

        # Pre-compute T_prep for each LLM node (max of upstream tool latencies)
        self._prep_cache: dict[str, float] = {}

    def t_prep(self, node_id: str) -> float:
        """
        T_prep(v): time for upstream CPU tool operators to produce inputs for v.
        Approximated as the maximum latency among direct tool-type parents.
        """
        if node_id in self._prep_cache:
            return self._prep_cache[node_id]

        node = self.graph.nodes[node_id]
        max_tool_latency = 0.0
        for parent_id in node.parents:
            parent = self.graph.nodes[parent_id]
            if parent.is_tool():
                sig = self._tool_signature(parent)
                max_tool_latency = max(max_tool_latency, self.profiler.estimate(sig))

        self._prep_cache[node_id] = max_tool_latency
        return max_tool_latency

    def t_model(self, node: Node, worker_ctx: WorkerContext) -> float:
        """
        T_model(v, m_w): 0 if model already loaded on worker, else reload penalty.
        """
        if node.model is None or node.model == worker_ctx.resident_model:
            return 0.0
        return self.model_load_penalty_s

    def t_infer(self, node: Node, worker_ctx: WorkerContext) -> float:
        """
        T_infer(v, u_w): inference latency with optional KV prefix-cache discount.
        Uses a simple linear model for PoC; replace with calibrated curves in prod.
        """
        # Rough prompt length estimate from template length
        prompt_tokens = len((node.user_prompt_template or "").split()) * 1.3
        prompt_tokens = max(prompt_tokens, 64)
        gen_tokens = node.max_tokens

        prefill_cost = (prompt_tokens * PREFILL_MS_PER_TOKEN) / 1000.0
        decode_cost = (gen_tokens * DECODE_MS_PER_TOKEN) / 1000.0

        # Apply KV-cache discount if worker has warm prefix from a parent node
        if worker_ctx.warm_kv_prefix and self._has_shared_prefix(node, worker_ctx):
            prefill_cost *= KV_CACHE_DISCOUNT
            logger.debug("KV cache hit for node %s on worker %d", node.id, worker_ctx.worker_id)

        return prefill_cost + decode_cost

    def node_latency(self, node_id: str, worker_ctx: WorkerContext) -> float:
        """T(w, v, S_e) = T_prep(v) + T_model(v, m_w) + T_infer(v, u_w)"""
        node = self.graph.nodes[node_id]
        return self.t_prep(node_id) + self.t_model(node, worker_ctx) + self.t_infer(node, worker_ctx)

    def epoch_cost(
        self,
        batch: frozenset[str],
        placement: dict[str, int],
        worker_contexts: tuple[WorkerContext, ...],
    ) -> float:
        """
        C_epoch(S_e, A_e) = μ·max_w(T_w) + (1-μ)·Σ_w(T_w) + λ·g(A_e)

        T_w = sum of node latencies assigned to worker w.
        g(A_e) = number of workers used (epoch overhead proxy).
        """
        worker_loads: dict[int, float] = {}
        ctx_map = {ctx.worker_id: ctx for ctx in worker_contexts}

        for node_id in batch:
            w_id = placement[node_id]
            ctx = ctx_map.get(w_id, WorkerContext(worker_id=w_id))
            cost = self.node_latency(node_id, ctx)
            worker_loads[w_id] = worker_loads.get(w_id, 0.0) + cost

        if not worker_loads:
            return 0.0

        makespan = max(worker_loads.values())
        total_load = sum(worker_loads.values())
        overhead = len(worker_loads)  # g(A_e)

        return self.mu * makespan + (1 - self.mu) * total_load + self.lambda_ * overhead

    def _tool_signature(self, node: Node) -> str:
        """Canonical signature for a tool node (used as profiler key)."""
        return f"{node.tool_kind}::{node.query_template or node.endpoint or node.function_name}"

    def _has_shared_prefix(self, node: Node, worker_ctx: WorkerContext) -> bool:
        """
        Check if the worker's warm KV cache covers a prefix of this node's prompt.
        PoC: checks if any parent node ID is in the worker's cached prefix signature.
        """
        if not worker_ctx.warm_kv_prefix:
            return False
        return any(pid in worker_ctx.warm_kv_prefix for pid in node.parents)
