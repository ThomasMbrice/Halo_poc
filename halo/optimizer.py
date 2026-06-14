"""
Optimizer: GraphSpec → ExecutionPlan via epoch-based dynamic programming.

Implements Algorithm 1 from the Halo paper:
  - Enumerates frontier batches and worker assignments at each epoch
  - Evaluates candidates with the cost model
  - Memoizes subproblem solutions (Bellman recurrence)
  - Returns the globally optimal sequence of EpochActions

Complexity note: worst-case exponential in number of LLM nodes, but the
DAG topology constrains reachable states to near-linear in practice.
When the frontier exceeds max_frontier_size, falls back to a greedy HEFT-
style heuristic to stay tractable for large workflows.
"""

from __future__ import annotations
import itertools
import logging
import time
from typing import Iterator

from halo.cost_model import CostModel
from halo.models import (
    EpochAction,
    ExecutionPlan,
    GraphSpec,
    SystemState,
    WorkerContext,
)

logger = logging.getLogger(__name__)


def _freeze_contexts(ctxs: tuple[WorkerContext, ...]) -> tuple:
    """Hashable representation of worker contexts for memoization."""
    return tuple((c.worker_id, c.resident_model, c.warm_kv_prefix) for c in ctxs)


def _get_frontier(graph: GraphSpec, completed: frozenset[str]) -> list[str]:
    """
    Return LLM nodes whose all LLM predecessors are in `completed`
    (i.e., topologically ready to execute).
    """
    ready = []
    for node in graph.llm_nodes():
        if node.id in completed:
            continue
        llm_parents = [
            pid for pid in node.parents
            if graph.nodes[pid].is_llm()
        ]
        if all(pid in completed for pid in llm_parents):
            ready.append(node.id)
    return ready


def _powerset(iterable: list[str]) -> Iterator[frozenset[str]]:
    """All non-empty subsets of a list."""
    s = list(iterable)
    for r in range(1, len(s) + 1):
        for combo in itertools.combinations(s, r):
            yield frozenset(combo)


def _update_worker_state(
    contexts: tuple[WorkerContext, ...],
    batch: frozenset[str],
    placement: dict[str, int],
    graph: GraphSpec,
) -> tuple[WorkerContext, ...]:
    """
    Simulate worker-state transition after executing an epoch batch.
    Updates resident model and warm KV prefix for each affected worker.
    """
    ctx_map: dict[int, WorkerContext] = {c.worker_id: c for c in contexts}

    for node_id in batch:
        w_id = placement[node_id]
        node = graph.nodes[node_id]
        old = ctx_map[w_id]
        ctx_map[w_id] = WorkerContext(
            worker_id=w_id,
            resident_model=node.model or old.resident_model,
            # Warm KV prefix = set of node IDs whose outputs are cached
            warm_kv_prefix=(
                (old.warm_kv_prefix or "") + f",{node_id}"
            ).strip(","),
        )

    return tuple(ctx_map[c.worker_id] for c in contexts)


class Optimizer:
    """
    Produces an ExecutionPlan for a GraphSpec via memoized epoch-based DP.
    """

    def __init__(
        self,
        num_workers: int = 1,
        cost_model: CostModel | None = None,
        max_frontier_size: int = 8,
    ):
        self.num_workers = num_workers
        self._cost_model: CostModel | None = cost_model
        self.max_frontier_size = max_frontier_size

    def optimize(self, graph: GraphSpec) -> ExecutionPlan:
        if self._cost_model is None:
            self._cost_model = CostModel(graph)

        initial_contexts = tuple(
            WorkerContext(worker_id=i) for i in range(self.num_workers)
        )
        initial_state = SystemState(
            completed=frozenset(),
            worker_contexts=initial_contexts,
        )
        all_llm_ids = frozenset(n.id for n in graph.llm_nodes())

        t0 = time.perf_counter()
        memo: dict[tuple, tuple[float, list[EpochAction]]] = {}
        best_cost, actions = self._solve(
            graph, all_llm_ids, initial_state, memo
        )
        elapsed = time.perf_counter() - t0

        logger.info(
            "Optimizer: %d epochs planned in %.3fs | estimated cost=%.2fs",
            len(actions),
            elapsed,
            best_cost,
        )

        return ExecutionPlan(
            actions=actions,
            estimated_total_cost=best_cost,
            graph_spec=graph,
        )

    def _solve(
        self,
        graph: GraphSpec,
        all_llm_ids: frozenset[str],
        state: SystemState,
        memo: dict,
    ) -> tuple[float, list[EpochAction]]:
        # Base case: all LLM nodes done
        if state.completed == all_llm_ids:
            return 0.0, []

        key = (state.completed, _freeze_contexts(state.worker_contexts))
        if key in memo:
            return memo[key]

        frontier = _get_frontier(graph, state.completed)

        if not frontier:
            # Should not happen in a valid DAG; guard against infinite loops
            logger.error("Empty frontier but DAG not complete — possible cycle?")
            return float("inf"), []

        best_cost = float("inf")
        best_actions: list[EpochAction] = []

        # If frontier is large, fall back to greedy to stay tractable
        if len(frontier) > self.max_frontier_size:
            logger.debug(
                "Frontier size %d > max %d — using greedy fallback",
                len(frontier), self.max_frontier_size,
            )
            cost, actions = self._greedy_epoch(graph, state, frontier, all_llm_ids, memo)
            memo[key] = (cost, actions)
            return cost, actions

        # DP: enumerate all non-empty subsets of frontier × worker assignments
        worker_ids = list(range(self.num_workers))

        for batch in _powerset(frontier):
            # Respect resource constraint: |batch| <= num_workers
            if len(batch) > self.num_workers:
                continue

            for worker_seq in itertools.permutations(worker_ids, len(batch)):
                placement = dict(zip(batch, worker_seq))

                cost_now = self._cost_model.epoch_cost(
                    batch, placement, state.worker_contexts
                )

                next_contexts = _update_worker_state(
                    state.worker_contexts, batch, placement, graph
                )
                next_state = SystemState(
                    completed=state.completed | batch,
                    worker_contexts=next_contexts,
                )

                cost_future, rest = self._solve(graph, all_llm_ids, next_state, memo)

                total = cost_now + cost_future
                if total < best_cost:
                    best_cost = total
                    best_actions = [EpochAction(batch=batch, placement=placement)] + rest

        memo[key] = (best_cost, best_actions)
        return best_cost, best_actions

    def _greedy_epoch(
        self,
        graph: GraphSpec,
        state: SystemState,
        frontier: list[str],
        all_llm_ids: frozenset[str],
        memo: dict,
    ) -> tuple[float, list[EpochAction]]:
        """
        HEFT-style greedy fallback for large frontiers:
        Score each frontier node by T(w*, v, S_e) where w* is its best worker,
        pick top-K (K = num_workers), assign to minimize per-worker load.
        """
        ctx_map = {c.worker_id: c for c in state.worker_contexts}

        # Score each (node, worker) pair
        scores: list[tuple[float, str, int]] = []
        for node_id in frontier:
            for w_id, ctx in ctx_map.items():
                cost = self._cost_model.node_latency(node_id, ctx)
                scores.append((cost, node_id, w_id))

        scores.sort()

        # Greedily assign nodes to workers (each worker gets at most one node)
        chosen: dict[str, int] = {}
        used_workers: set[int] = set()
        for _, node_id, w_id in scores:
            if node_id in chosen or w_id in used_workers:
                continue
            chosen[node_id] = w_id
            used_workers.add(w_id)
            if len(chosen) == self.num_workers:
                break

        batch = frozenset(chosen.keys())
        placement = chosen

        cost_now = self._cost_model.epoch_cost(batch, placement, state.worker_contexts)
        next_contexts = _update_worker_state(
            state.worker_contexts, batch, placement, graph
        )
        next_state = SystemState(
            completed=state.completed | batch,
            worker_contexts=next_contexts,
        )

        cost_future, rest = self._solve(graph, all_llm_ids, next_state, memo)
        return cost_now + cost_future, [EpochAction(batch=batch, placement=placement)] + rest
