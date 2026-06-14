"""
HaloPipeline: top-level entry point that wires Parser → Optimizer → Processor.

Usage:
    from halo import HaloPipeline
    from halo.config import HaloConfig

    config = HaloConfig.load()
    pipeline = HaloPipeline.from_config(config)

    result = await pipeline.run(
        workflow_path="workflows/revenue_analysis.yaml",
        input_batch=[
            {"input": "Analyze Q3 revenue drop", "date": "2025-08-15"},
            {"input": "Analyze Q3 revenue drop", "date": "2025-08-16"},
        ],
    )
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Any

from halo.config import HaloConfig
from halo.models import BatchResult, GraphSpec
from halo.optimizer import Optimizer
from halo.parser import Parser
from halo.processor import Processor
from halo.workers import CPUWorker, GPUWorker, RequestCoalescer

logger = logging.getLogger(__name__)


class HaloPipeline:
    """
    Orchestrates the full Halo stack for a given workflow.
    """

    def __init__(
        self,
        parser: Parser,
        optimizer: Optimizer,
        processor: Processor,
    ):
        self.parser = parser
        self.optimizer = optimizer
        self.processor = processor

    @classmethod
    def from_config(cls, config: HaloConfig) -> "HaloPipeline":
        """Build a HaloPipeline from a HaloConfig."""
        provider = config.llm_provider
        llm_cfg = config.llm_config

        gpu_workers = [
            GPUWorker(
                worker_id=i,
                api_key=llm_cfg["api_key"],
                base_url=llm_cfg["base_url"],
                default_model=(
                    llm_cfg.get("default_models", [None])[i]
                    if i < len(llm_cfg.get("default_models", []))
                    else None
                ),
            )
            for i in range(config.gpu_workers)
        ]

        cpu_workers = [
            CPUWorker(
                worker_id=i,
                db_path=config.db_path if config.db_provider == "sqlite" else None,
            )
            for i in range(config.cpu_workers)
        ]

        optimizer = Optimizer(
            num_workers=config.gpu_workers,
            max_frontier_size=config.max_frontier_size,
        )

        coalescer = RequestCoalescer(enabled=config.request_coalescing)

        processor = Processor(
            gpu_workers=gpu_workers,
            cpu_workers=cpu_workers,
            coalescer=coalescer,
        )

        return cls(
            parser=Parser(),
            optimizer=optimizer,
            processor=processor,
        )

    async def run(
        self,
        workflow: str | Path | dict | GraphSpec,
        input_batch: list[dict[str, Any]],
    ) -> BatchResult:
        """
        Run a full batch through the Halo pipeline.

        Args:
            workflow: Path to YAML file, YAML string, raw dict, or a pre-parsed GraphSpec.
            input_batch: List of input dicts, one per query in the batch.

        Returns:
            BatchResult with per-query outputs and execution metrics.
        """
        # Parse
        if isinstance(workflow, GraphSpec):
            graph = workflow
        elif isinstance(workflow, dict):
            graph = self.parser.parse_dict(workflow)
        else:
            path = Path(workflow)
            if path.exists():
                graph = self.parser.parse_file(path)
            else:
                graph = self.parser.parse_string(str(workflow))

        logger.info(
            "Running workflow %r on batch of %d queries",
            graph.name, len(input_batch),
        )

        # Optimize
        plan = self.optimizer.optimize(graph)
        logger.info(
            "Execution plan: %d epochs, estimated cost=%.2fs",
            len(plan.actions), plan.estimated_total_cost,
        )

        # Execute
        result = await self.processor.execute(plan, input_batch)
        return result

    async def close(self) -> None:
        await self.processor.close()

    async def __aenter__(self) -> "HaloPipeline":
        return self

    async def __aexit__(self, *args) -> None:
        await self.close()
