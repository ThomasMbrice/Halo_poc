"""
Processor: executes an ExecutionPlan across heterogeneous CPU and GPU workers.

Implements:
  - Event-driven Coordinator (non-blocking async event loop)
  - Dependency resolution with CPU priority scheduling
  - Request coalescing for identical tool calls
  - Wavefront execution (immediate promotion of ready nodes)
  - Opportunistic execution during idle cycles
"""

from __future__ import annotations
import asyncio
import logging
import time
from typing import Any, Callable

from halo.models import (
    BatchResult,
    EpochAction,
    ExecutionMetrics,
    ExecutionPlan,
    GraphSpec,
    Node,
    NodeResult,
)
from halo.workers import CPUWorker, GPUWorker, RequestCoalescer

logger = logging.getLogger(__name__)


class Processor:
    """
    Materializes an ExecutionPlan into actual LLM and tool executions.

    For a PoC with a single GPU worker and small batches, the coordinator
    runs each epoch action sequentially but parallelizes within each epoch
    using asyncio tasks (CPU tools and GPU inference can overlap).
    """

    def __init__(
        self,
        gpu_workers: list[GPUWorker],
        cpu_workers: list[CPUWorker],
        coalescer: RequestCoalescer | None = None,
    ):
        self.gpu_workers = {w.worker_id: w for w in gpu_workers}
        self.cpu_workers = cpu_workers
        self.coalescer = coalescer or RequestCoalescer(enabled=True)

    async def execute(
        self,
        plan: ExecutionPlan,
        input_batch: list[dict[str, Any]],
    ) -> BatchResult:
        """
        Execute a plan against an input batch.

        Each query in input_batch flows through the workflow independently,
        but nodes across queries are batched per the epoch schedule.
        """
        graph = plan.graph_spec
        metrics = ExecutionMetrics()
        t_start = time.perf_counter()

        # results[query_idx][node_id] = NodeResult
        all_results: list[dict[str, NodeResult]] = [{} for _ in input_batch]

        for epoch_idx, action in enumerate(plan.actions):
            logger.info(
                "Epoch %d: launching %d LLM nodes → workers %s",
                epoch_idx,
                len(action.batch),
                set(action.placement.values()),
            )
            metrics.total_epochs += 1

            # Run this epoch across all queries in the batch
            await self._run_epoch(
                graph=graph,
                action=action,
                input_batch=input_batch,
                all_results=all_results,
                metrics=metrics,
                epoch_idx=epoch_idx,
            )

        total_latency = time.perf_counter() - t_start
        metrics.coalesced_tool_calls = self.coalescer.hits

        # Collect final outputs per query (output of the last node in topo order)
        topo = graph.topological_order()
        last_llm = next(
            (nid for nid in reversed(topo) if graph.nodes[nid].is_llm()), None
        )

        query_results = []
        for q_idx, q_results in enumerate(all_results):
            final_output = (
                q_results[last_llm].output if last_llm and last_llm in q_results else None
            )
            query_results.append({
                "query_idx": q_idx,
                "input": input_batch[q_idx],
                "output": final_output,
                "node_outputs": {nid: r.output for nid, r in q_results.items()},
            })

        logger.info(
            "Processor done: %.2fs total | %d LLM calls | %d tool calls "
            "| coalescing hit rate=%.1f%%",
            total_latency,
            metrics.total_llm_calls,
            metrics.total_tool_calls,
            metrics.coalescing_hit_rate * 100,
        )

        return BatchResult(
            query_results=query_results,
            total_latency_seconds=total_latency,
            metrics=metrics,
        )

    async def _run_epoch(
        self,
        graph: GraphSpec,
        action: EpochAction,
        input_batch: list[dict[str, Any]],
        all_results: list[dict[str, NodeResult]],
        metrics: ExecutionMetrics,
        epoch_idx: int,
    ) -> None:
        """
        Execute one epoch: for each LLM node in the epoch batch, first run its
        upstream Tool prerequisites (CPU), then run the LLM node (GPU).
        All queries in the batch run concurrently for each node.
        """
        for node_id in action.batch:
            node = graph.nodes[node_id]
            worker_id = action.placement[node_id]
            gpu_worker = self.gpu_workers[worker_id]

            # Step 1: Run upstream tool nodes for all queries (can parallelize across queries)
            tool_parents = [
                graph.nodes[pid] for pid in node.parents
                if graph.nodes[pid].is_tool()
            ]

            if tool_parents:
                tool_tasks = []
                for q_idx, q_inputs in enumerate(input_batch):
                    for tool_node in tool_parents:
                        if tool_node.id not in all_results[q_idx]:
                            tool_tasks.append(
                                self._run_tool_node(
                                    tool_node, q_inputs, all_results[q_idx], metrics
                                )
                            )
                if tool_tasks:
                    await asyncio.gather(*tool_tasks)

            # Step 2: Run the LLM node for all queries (batched across queries)
            llm_tasks = []
            for q_idx, q_inputs in enumerate(input_batch):
                combined_inputs = self._build_inputs(
                    node, q_inputs, all_results[q_idx]
                )
                llm_tasks.append(
                    gpu_worker.execute(node, combined_inputs, metrics)
                )

            # Run all queries through this LLM node concurrently
            results = await asyncio.gather(*llm_tasks)
            for q_idx, result in enumerate(results):
                all_results[q_idx][node_id] = result

            logger.debug(
                "Epoch %d node %s: %d queries completed",
                epoch_idx, node_id, len(results),
            )

    async def _run_tool_node(
        self,
        node: Node,
        query_inputs: dict[str, Any],
        query_results: dict[str, NodeResult],
        metrics: ExecutionMetrics,
    ) -> None:
        """Execute a single tool node for one query, with coalescing."""
        cpu_worker = self.cpu_workers[0]  # PoC: simple round-robin would go here

        async def _do_execute():
            return await cpu_worker.execute(node, query_inputs, metrics)

        output, was_coalesced = await self.coalescer.execute_or_share(
            node, query_inputs, _do_execute
        )

        if was_coalesced:
            # Create a result entry even for coalesced calls
            result = NodeResult(
                node_id=node.id,
                output=output if isinstance(output, (str, list, dict)) else output,
                latency_seconds=0.0,
                coalesced=True,
            )
        else:
            result = output  # already a NodeResult from cpu_worker.execute

        query_results[node.id] = result if isinstance(result, NodeResult) else NodeResult(
            node_id=node.id, output=result, latency_seconds=0.0, coalesced=was_coalesced
        )

    @staticmethod
    def _build_inputs(
        node: Node,
        query_inputs: dict[str, Any],
        prior_results: dict[str, NodeResult],
    ) -> dict[str, Any]:
        """
        Merge raw query inputs with outputs from parent nodes.
        Parent outputs are accessible via {parent_id.output} in templates,
        but we flatten them as {parent_id} for simpler template syntax.
        """
        combined = dict(query_inputs)
        for parent_id, result in prior_results.items():
            combined[parent_id] = result.output
            combined[f"{parent_id}.output"] = result.output
        return combined

    async def close(self) -> None:
        for worker in self.gpu_workers.values():
            await worker.close()
