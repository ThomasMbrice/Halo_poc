"""
Halo PoC Demo — run a batch of queries through a workflow.

Usage:
    python run_demo.py                          # default: diamond workflow, 4 queries
    python run_demo.py --workflow revenue       # revenue_analysis workflow
    python run_demo.py --batch-size 8           # larger batch
    python run_demo.py --workflow diamond --batch-size 2
"""

from __future__ import annotations
import argparse
import asyncio
import logging
import sys
from pathlib import Path

# ── Make sure halo package is importable from project root ───────────────────
sys.path.insert(0, str(Path(__file__).parent))

from halo.config import HaloConfig
from halo.pipeline import HaloPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("halo.demo")


SAMPLE_INPUTS = {
    "diamond": [
        {"input": "remote work policies"},
        {"input": "electric vehicles"},
        {"input": "AI in healthcare"},
        {"input": "renewable energy subsidies"},
    ],
    "revenue_analysis": [
        {"input": "Why did Singapore operations show a 23% revenue decrease in Q3 2025?"},
        {"input": "What caused the spike in returns for the APAC product line last month?"},
        {"input": "Explain the discrepancy between CNH and USD revenue growth rates."},
        {"input": "Which market segments showed the most volatility in August 2025?"},
    ],
}


async def main(workflow_name: str, batch_size: int) -> None:
    config = HaloConfig.load()

    workflow_path = Path("workflows") / f"{workflow_name}.yaml"
    if not workflow_path.exists():
        logger.error("Workflow file not found: %s", workflow_path)
        sys.exit(1)

    inputs = SAMPLE_INPUTS.get(workflow_name, [{"input": f"Query {i}"} for i in range(batch_size)])
    inputs = inputs[:batch_size]

    logger.info("=" * 60)
    logger.info("Workflow  : %s", workflow_name)
    logger.info("Batch size: %d queries", len(inputs))
    logger.info("LLM       : %s (%s)", config.llm_provider, config.default_models)
    logger.info("GPU workers: %d | CPU workers: %d", config.gpu_workers, config.cpu_workers)
    logger.info("=" * 60)

    async with HaloPipeline.from_config(config) as pipeline:
        result = await pipeline.run(workflow_path, inputs)

    print("\n" + "=" * 60)
    print(f"RESULTS  ({result.total_latency_seconds:.2f}s total)")
    print("=" * 60)

    for qr in result.query_results:
        print(f"\n[Query {qr['query_idx'] + 1}] {qr['input'].get('input', '')[:60]}")
        print(f"Output: {str(qr['output'])[:300]}")

    m = result.metrics
    print("\n" + "─" * 60)
    print("METRICS")
    print(f"  Epochs          : {m.total_epochs}")
    print(f"  LLM calls       : {m.total_llm_calls}")
    print(f"  Tool calls      : {m.total_tool_calls}")
    print(f"  Coalesced       : {m.coalesced_tool_calls} ({m.coalescing_hit_rate:.0%})")
    print(f"  Model switches  : {m.model_switches}")
    print(f"  KV cache hit    : {m.kv_hit_rate:.0%}")
    print(f"  Total latency   : {result.total_latency_seconds:.2f}s")
    print("─" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Halo PoC Demo")
    parser.add_argument(
        "--workflow",
        default="diamond",
        choices=["diamond", "revenue_analysis"],
        help="Which workflow to run (default: diamond)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of input queries to process (default: 4)",
    )
    args = parser.parse_args()
    asyncio.run(main(args.workflow, args.batch_size))
