"""
Workers: GPU (LLM inference) and CPU (tool execution) worker abstractions.

GPU workers wrap an OpenAI-compatible API (works with HuggingFace Inference
API, vLLM, Ollama, or OpenAI directly).

CPU workers execute SQL, HTTP, or local function tool nodes.
"""

from __future__ import annotations
import asyncio
import hashlib
import logging
import time
from typing import Any, Callable

import aiohttp

from halo.models import ExecutionMetrics, Node, NodeResult, WorkerContext

logger = logging.getLogger(__name__)


# ── GPU Worker ────────────────────────────────────────────────────────────────

class GPUWorker:
    """
    Wraps an OpenAI-compatible chat completion endpoint.
    Maintains resident model state and a simple KV-prefix tracker.
    """

    def __init__(
        self,
        worker_id: int,
        api_key: str,
        base_url: str,
        default_model: str | None = None,
    ):
        self.worker_id = worker_id
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.context = WorkerContext(
            worker_id=worker_id,
            resident_model=default_model,
        )
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
            )
        return self._session

    async def execute(
        self,
        node: Node,
        inputs: dict[str, Any],
        metrics: ExecutionMetrics,
    ) -> NodeResult:
        """Run a single LLM node and return its output."""
        model = node.model or self.context.resident_model
        if not model:
            raise ValueError(f"Node {node.id!r}: no model specified and no default set")

        # Track model switches
        if model != self.context.resident_model:
            logger.debug(
                "Worker %d: model switch %s → %s",
                self.worker_id, self.context.resident_model, model,
            )
            metrics.model_switches += 1
            self.context.resident_model = model

        # Build prompt from template
        user_prompt = self._render_template(node.user_prompt_template or "{input}", inputs)
        messages = []
        if node.system_prompt:
            messages.append({"role": "system", "content": node.system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": node.max_tokens,
            "temperature": node.temperature,
        }

        t0 = time.perf_counter()
        session = await self._get_session()

        try:
            async with session.post(
                f"{self.base_url}/chat/completions",
                json=payload,
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(
                        f"LLM API error {resp.status} for node {node.id!r}: {body}"
                    )
                data = await resp.json()
        except aiohttp.ClientError as e:
            raise RuntimeError(f"Network error for node {node.id!r}: {e}") from e

        latency = time.perf_counter() - t0
        output = data["choices"][0]["message"]["content"]

        # Update KV prefix tracking
        self.context.warm_kv_prefix = (
            (self.context.warm_kv_prefix or "") + f",{node.id}"
        ).strip(",")

        metrics.total_llm_calls += 1
        logger.debug("Worker %d: node %s done in %.2fs", self.worker_id, node.id, latency)

        return NodeResult(node_id=node.id, output=output, latency_seconds=latency)

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    @staticmethod
    def _render_template(template: str, inputs: dict[str, Any]) -> str:
        """Substitute {var} placeholders with values from inputs dict."""
        try:
            return template.format_map(inputs)
        except KeyError as e:
            logger.warning("Template variable %s not found in inputs; leaving as-is", e)
            return template


# ── CPU Worker ────────────────────────────────────────────────────────────────

class CPUWorker:
    """
    Executes CPU-bound tool nodes: SQL queries, HTTP requests, or local functions.
    Runs in a thread pool to avoid blocking the async event loop.
    """

    def __init__(
        self,
        worker_id: int,
        db_path: str | None = None,
        function_registry: dict[str, Callable] | None = None,
    ):
        self.worker_id = worker_id
        self.db_path = db_path
        self.functions = function_registry or {}
        self._loop = asyncio.get_event_loop()

    async def execute(
        self,
        node: Node,
        inputs: dict[str, Any],
        metrics: ExecutionMetrics,
    ) -> NodeResult:
        """Dispatch tool node to the appropriate handler."""
        t0 = time.perf_counter()

        if node.tool_kind == "sql":
            output = await self._execute_sql(node, inputs)
        elif node.tool_kind == "http":
            output = await self._execute_http(node, inputs)
        elif node.tool_kind == "function":
            output = await self._execute_function(node, inputs)
        else:
            raise ValueError(f"Unknown tool kind: {node.tool_kind!r}")

        latency = time.perf_counter() - t0
        metrics.total_tool_calls += 1

        return NodeResult(node_id=node.id, output=output, latency_seconds=latency)

    async def _execute_sql(self, node: Node, inputs: dict[str, Any]) -> Any:
        """Execute a SQL query against SQLite (or PostgreSQL in production)."""
        try:
            import aiosqlite
        except ImportError:
            raise ImportError("aiosqlite is required for SQL tool nodes: pip install aiosqlite")

        if not self.db_path:
            raise ValueError("db_path must be set in config for SQL tool nodes")

        query = GPUWorker._render_template(node.query_template or "", inputs)
        logger.debug("SQL: %s", query[:120])

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(query) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]

    async def _execute_http(self, node: Node, inputs: dict[str, Any]) -> Any:
        """Execute an HTTP GET/POST request."""
        url = GPUWorker._render_template(node.endpoint or "", inputs)
        logger.debug("HTTP GET: %s", url)

        async with aiohttp.ClientSession() as session:
            async with session.get(url) as resp:
                if resp.content_type == "application/json":
                    return await resp.json()
                return await resp.text()

    async def _execute_function(self, node: Node, inputs: dict[str, Any]) -> Any:
        """Call a registered local Python function."""
        fn_name = node.function_name
        if fn_name not in self.functions:
            raise ValueError(
                f"Function {fn_name!r} not registered. "
                f"Available: {list(self.functions)}"
            )
        fn = self.functions[fn_name]
        kwargs = {**node.args, **inputs}

        if asyncio.iscoroutinefunction(fn):
            return await fn(**kwargs)
        # Run sync functions in a thread pool
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: fn(**kwargs))


# ── Request Coalescer ─────────────────────────────────────────────────────────

class RequestCoalescer:
    """
    Deduplicates identical tool calls across concurrent workflows.

    If N agents all call the same SQL query, execute it once and
    fan the result out to all N callers. This is the single biggest
    optimization on high-fanout workloads (2.54x latency impact per ablation).
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._pending: dict[str, asyncio.Future] = {}
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def signature(node: Node, inputs: dict[str, Any]) -> str:
        """Stable hash of (tool_kind, rendered query/endpoint, args)."""
        rendered = GPUWorker._render_template(
            node.query_template or node.endpoint or node.function_name or "",
            inputs,
        )
        key = f"{node.tool_kind}::{rendered}::{sorted(node.args.items())}"
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    async def execute_or_share(
        self,
        node: Node,
        inputs: dict[str, Any],
        executor: Callable,
    ) -> tuple[Any, bool]:
        """
        Execute the tool call or share an in-flight result.
        Returns (result, was_coalesced).
        """
        if not self.enabled:
            return await executor(), False

        sig = self.signature(node, inputs)

        if sig in self._pending:
            self.hits += 1
            logger.debug("Coalescing hit: %s (sig=%s)", node.id, sig)
            result = await self._pending[sig]
            return result, True

        loop = asyncio.get_event_loop()
        future: asyncio.Future = loop.create_future()
        self._pending[sig] = future
        self.misses += 1

        try:
            result = await executor()
            future.set_result(result)
            return result, False
        except Exception as e:
            future.set_exception(e)
            raise
        finally:
            self._pending.pop(sig, None)
