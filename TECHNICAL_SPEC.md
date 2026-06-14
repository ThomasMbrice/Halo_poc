# Halo PoC - Technical Specification

**Source Paper:** "Batch Query Processing and Optimization for Agentic Workflows" (Shen, Wadlom, Lu — NUS, arXiv:2509.02121v2)

---

## 1. What Halo Does

Halo is a system that optimizes **batched agentic LLM workflows** by treating them as structured query plans (DAGs) rather than isolated API calls. It brings database-style query optimization to multi-agent LLM pipelines.

**The core problem:** When you run agentic workflows (multi-step LLM + tool-use pipelines) at scale, existing systems waste resources through:
- Repeated prompts across agents (no deduplication)
- Overlapping contexts recomputed from scratch (no KV-cache sharing)
- GPU idle time while waiting on CPU-bound tools (no CPU-GPU pipelining)
- Each workflow executed in isolation (no cross-workflow batching)

**The result:** Up to 3.6x batch inference speedup and 2.6x throughput improvement over state-of-the-art, with no quality degradation.

---

## 2. Architecture Overview

Halo uses a classic **Parser → Optimizer → Processor** pipeline:

```
┌─────────────────────────────────────────────────────┐
│                     Halo System                      │
│                                                      │
│  ┌──────────┐   ┌───────────┐   ┌──────────────┐   │
│  │  Parser   │──▶│ Optimizer  │──▶│  Processor   │   │
│  │           │   │           │   │              │   │
│  │ YAML →    │   │ Profiling  │   │ Coordinator  │   │
│  │ GraphSpec │   │ + DP       │   │ + Workers    │   │
│  │           │   │ Solver     │   │ (GPU + CPU)  │   │
│  └──────────┘   └───────────┘   └──────────────┘   │
│                                                      │
│       Input:              Output:                    │
│   Workflow YAML      ExecutionPlan                   │
│   + Input Batch      (epoch schedule)                │
└─────────────────────────────────────────────────────┘
```

---

## 3. Component Details

### 3.1 Parser

**Purpose:** Convert a declarative workflow definition (YAML) into a typed intermediate representation (GraphSpec).

**Key transformation — Dependency Decoupling:**
Extract embedded non-LLM operations (SQL queries, API calls, local functions) from LLM prompts into standalone schedulable nodes. This makes CPU-bound work visible to the optimizer.

**Data Structures:**

```python
@dataclass
class Node:
    id: str
    node_type: Literal["LLM", "Tool"]  # GPU vs CPU execution
    config: dict  # model name, system prompt, decoding params, or function signature
    parents: list[str]  # dependency edges (node IDs)

@dataclass
class GraphSpec:
    nodes: dict[str, Node]  # node_id -> Node
    edges: list[tuple[str, str]]  # (parent_id, child_id) precedence constraints
    input_batch: list[dict]  # the batch of user queries to process
```

**YAML workflow format (example):**

```yaml
workflow:
  name: "revenue_analysis"
  nodes:
    - id: planner
      type: LLM
      model: qwen3-14b
      system_prompt: "You are a planning agent..."
      parents: []

    - id: sql_fetch
      type: Tool
      tool: sql
      query_template: "SELECT * FROM revenue WHERE date = {date}"
      parents: [planner]

    - id: analyzer
      type: LLM
      model: qwen3-32b
      system_prompt: "Analyze the following revenue data..."
      parents: [sql_fetch]

    - id: editor
      type: LLM
      model: qwen3-14b
      system_prompt: "Synthesize findings into a report..."
      parents: [analyzer]
```

---

### 3.2 Optimizer

**Purpose:** Take a GraphSpec + device config and produce an ExecutionPlan that minimizes total latency.

#### 3.2.1 Epoch-Based Scheduling

Time is discretized into **epochs** (decision windows). At each epoch start, the optimizer selects which LLM nodes to launch on which GPU workers.

**State representation:**

```python
@dataclass
class SystemState:
    completed: set[str]           # D_e: completed LLM node IDs
    worker_contexts: dict[int, WorkerContext]  # H_e: per-worker GPU state

@dataclass
class WorkerContext:
    resident_model: str | None    # currently loaded model weights
    warm_kv_cache: str | None     # compact signature of cached KV state
```

**Epoch action (what the optimizer decides):**

```python
@dataclass
class EpochAction:
    batch: set[str]              # B_e: LLM nodes to launch this epoch
    placement: dict[str, int]    # phi_e: node_id -> worker_id mapping
```

#### 3.2.2 Cost Model

The cost of assigning LLM node `v` to GPU worker `w` at state `S_e`:

```
T(w, v, S_e) = T_prep(v) + T_gpu(w, v, h_w)
```

Where:
- **T_prep(v)** — Time for upstream CPU tool operators (SQL, HTTP, parsing) to produce inputs
- **T_gpu(w, v, h_w)** — GPU execution time, further decomposed:

```
T_gpu(w, v, h_w) = T_model(v, m_w) + T_infer(v, u_w)
```

- **T_model** — Model switch cost: 0 if model already loaded, else profiled reload penalty
- **T_infer** — Inference cost: reduced by prefix-caching discount when KV cache has shared prefix

**Epoch cost function:**

```
C_epoch(S_e, A_e) = μ · max_w(T_w) + (1-μ) · Σ_w(T_w) + λ · g(A_e)
```

- `max_w(T_w)` — Makespan (bottleneck worker time)
- `Σ_w(T_w)` — Aggregate load (prevents ignoring off-critical-path inefficiency)
- `g(A_e)` — Per-epoch overhead regularization (discourages too many tiny epochs)

**Cost model implementation:**

```python
class CostModel:
    def __init__(self, device_config):
        self.model_load_times: dict[str, float]   # model_name -> seconds to load
        self.inference_curves: dict[str, Callable] # model -> (prefill_tokens, decode_tokens) -> latency
        self.tool_latencies: dict[str, float]      # tool_type -> avg latency (moving average)
        self.mu: float = 0.7   # makespan vs total load tradeoff
        self.lam: float = 0.1  # epoch overhead penalty

    def estimate_node_cost(self, node_id, worker_id, state) -> float:
        """T(w, v, S_e) — state-aware latency for a node on a worker."""
        ...

    def estimate_epoch_cost(self, action, state) -> float:
        """C_epoch(S_e, A_e) — total cost of an epoch action."""
        ...
```

#### 3.2.3 Dynamic Programming Solver

The solver finds the optimal sequence of epoch actions via memoized recursion (Bellman recurrence):

```
V(S) = min over A in feasible_actions(S) of [ C_epoch(S, A) + V(Next(S, A)) ]
```

**Algorithm (from paper's Algorithm 1):**

```python
def solve(completed: set, worker_state: dict, memo: dict) -> tuple[float, list]:
    """
    Returns (optimal_cost, list_of_epoch_actions) from current state to completion.
    """
    if completed == all_nodes:
        return (0, [])

    state_key = (frozenset(completed), freeze(worker_state))
    if state_key in memo:
        return memo[state_key]

    frontier = get_frontier(dag, completed)  # topologically ready nodes
    best_cost = float('inf')
    best_plan = []

    for batch in subsets(frontier):              # candidate B_e
        for placement in assignments(batch, workers):  # candidate phi_e
            cost_now = cost_model.estimate_epoch_cost(
                batch, placement, worker_state
            )
            next_state = update_worker_state(worker_state, placement)
            cost_future, plan_rest = solve(
                completed | batch, next_state, memo
            )
            if cost_now + cost_future < best_cost:
                best_cost = cost_now + cost_future
                best_plan = [(batch, placement)] + plan_rest

    memo[state_key] = (best_cost, best_plan)
    return (best_cost, best_plan)
```

**Complexity:** Worst case O(2^N_V · (N_m · N_V)^M), but in practice the DAG topology constrains the reachable state space dramatically. The paper's DP solver runs in ~2 seconds vs 1.44 hours for MILP on realistic workloads.

---

### 3.3 Processor

**Purpose:** Execute the plan across heterogeneous CPU and GPU workers.

#### 3.3.1 Coordinator (Event-Driven)

```python
class Coordinator:
    """
    Non-blocking event loop that:
    1. Maintains global DAG state (readiness, completion, lineage)
    2. Dispatches work per the epoch plan
    3. Promotes newly ready nodes when predecessors complete
    """
    def __init__(self, execution_plan, gpu_workers, cpu_workers):
        self.plan = execution_plan
        self.gpu_workers = gpu_workers    # stateful, host vLLM instances
        self.cpu_workers = cpu_workers    # execute SQL/HTTP/local functions
        self.completed: set[str] = set()
        self.ready_queue: PriorityQueue = PriorityQueue()  # ordered by DAG depth

    async def run(self):
        """Main event loop."""
        for epoch_action in self.plan:
            # 1. Dispatch CPU prerequisites (priority: shallower = more critical)
            await self.dispatch_cpu_prerequisites(epoch_action.batch)
            # 2. Launch GPU work per placement
            await self.dispatch_gpu_work(epoch_action)
            # 3. Collect results, update state, promote ready nodes
            await self.collect_and_promote()
```

#### 3.3.2 Request Coalescing

The **single most impactful optimization** (removing it causes 2.54x slowdown on complex workflows):

```python
class RequestCoalescer:
    """
    Merges identical tool/SQL calls across concurrent workflows.
    
    If 50 agents all query "SELECT revenue FROM ... WHERE date='2025-08-15'",
    execute it once and fan out the result.
    """
    def __init__(self):
        self.pending: dict[str, Future] = {}  # signature -> pending result

    def canonicalize(self, operator) -> str:
        """Normalize operator type + arguments into a dedup key."""
        return hash((operator.type, frozenset(operator.args.items())))

    async def execute_or_share(self, operator) -> Any:
        sig = self.canonicalize(operator)
        if sig in self.pending:
            return await self.pending[sig]  # share result
        future = asyncio.create_task(self._execute(operator))
        self.pending[sig] = future
        result = await future
        del self.pending[sig]
        return result
```

#### 3.3.3 GPU Execution: Batching, Chaining, Overlap

- **Continuous batching:** Multiple LLM requests processed in a single forward pass (via vLLM)
- **Wavefront execution:** When an LLM node finishes, dependents are immediately promoted (no barrier sync)
- **Opportunistic execution:** During idle cycles (e.g., waiting on a straggling API call), the coordinator can execute other ready tasks that don't disrupt planned GPU state
- **KV-cache sharing:** Nodes sharing a common prefix reuse cached KV entries, reducing prefill cost

---

## 4. Key Workflow Patterns Supported

```
A. Mixture of Experts       B. Map-Reduce Summary
   Query → [LLM1, LLM2,       Query → Chunk1→LLM1 ┐
            ..., LLM_N]                 Chunk2→LLM2 ├→ Concat → LLM → Output
            → LLM → Output             ChunkN→LLMN ┘

C. ReACT Reasoning          D. Cascade Summary
   Query → LLM → LLM →        Query → [Chunk1→LLM1 → +] 
           ... → Output               [Chunk2→LLM2 → +] → Output
                                       [ChunkN→LLMN → +]
```

---

## 5. PoC Implementation Plan

### Phase 1: Core Data Structures & Parser
- [ ] Define `Node`, `GraphSpec`, `EpochAction`, `ExecutionPlan` dataclasses
- [ ] Implement YAML parser that converts workflow definitions to `GraphSpec`
- [ ] Implement dependency decoupling (extract tool ops from LLM nodes)
- [ ] Build DAG validation (cycle detection, type checking)

### Phase 2: Cost Model & Profiler
- [ ] Implement `CostModel` class with configurable latency estimators
- [ ] Build operator profiling for SQL (via EXPLAIN), HTTP (moving average), LLM (throughput curves)
- [ ] Implement KV-cache prefix matching logic
- [ ] Implement model switch cost tracking

### Phase 3: DP Solver (Optimizer)
- [ ] Implement frontier extraction (`get_frontier` from DAG + completed set)
- [ ] Implement memoized DP solver (Algorithm 1)
- [ ] Implement state transitions (`update_worker_state`)
- [ ] Add pruning heuristics for tractable search space

### Phase 4: Processor & Coordinator
- [ ] Build async event-driven coordinator
- [ ] Implement CPU worker pool (SQL executor, HTTP client, local function runner)
- [ ] Implement GPU worker abstraction (wrapping vLLM or any OpenAI-compatible API)
- [ ] Implement request coalescing
- [ ] Implement wavefront execution (immediate promotion of ready nodes)
- [ ] Implement opportunistic execution during idle cycles

### Phase 5: Integration & Benchmarking
- [ ] Wire Parser → Optimizer → Processor pipeline
- [ ] Create sample workflows (diamond, chain, fan-out patterns)
- [ ] Build metrics collection (latency, GPU utilization, coalescing hit rate)
- [ ] Compare against naive sequential execution baseline
- [ ] Compare against simple concurrent execution (no optimization)

---

## 6. PoC Scope & Simplifications

For the proof of concept, we simplify vs. the full paper:

| Full Halo | PoC Simplification |
|---|---|
| vLLM backend with PagedAttention | Any OpenAI-compatible API (local or remote) |
| Rust DP solver core (via PyO3) | Pure Python DP solver |
| 3x H200 GPUs | Simulated workers or single GPU / API endpoint |
| PostgreSQL 18 with EXPLAIN profiling | SQLite or simple mock DB |
| Calibrated throughput curves | Fixed latency estimates (configurable) |
| KV-cache migration between workers | Simplified prefix tracking |

**What we keep faithful:**
- DAG representation and topological scheduling
- Epoch-based DP solver logic
- Request coalescing
- CPU-GPU pipelining via async coordinator
- Cost model structure (T_prep + T_model + T_infer)

---

## 7. Dependencies

```
# Core
python >= 3.11
pyyaml          # workflow YAML parsing
asyncio         # event-driven coordinator
aiohttp         # async HTTP for tool calls

# LLM Backend (pick one)
openai          # OpenAI-compatible API client (works with vLLM, ollama, etc.)
# vllm          # direct vLLM integration (for production)

# Database
aiosqlite       # async SQLite for PoC tool execution
# asyncpg       # PostgreSQL for production

# Profiling & Metrics
time            # basic timing
dataclasses     # core data structures

# Optional
networkx        # DAG visualization and validation
matplotlib      # execution timeline visualization
```

---

## 8. Key Metrics to Validate

1. **Batch latency reduction** — Total wall-clock time for N queries through a workflow (target: measurable speedup vs naive sequential)
2. **Request coalescing hit rate** — % of tool calls deduplicated across concurrent workflows
3. **GPU utilization** — % time GPUs are actively running inference (vs idle waiting on CPU tools)
4. **Optimizer overhead** — Time spent in DP solver vs total execution time (should be <1%)
5. **Plan optimality** — Comparison of DP solver output vs greedy/random baselines

---

## 9. Example: How It Works End-to-End

**Scenario:** 100 revenue analysis queries, each using the same workflow DAG (Planner → SQL → Analyzer → Editor).

1. **Parser** reads the YAML, creates a GraphSpec with 4 nodes per query × 100 = 400 logical nodes. Extracts SQL as standalone Tool nodes.

2. **Optimizer** builds the consolidated DAG. Notices:
   - All 100 queries share the same Planner system prompt → shared KV prefix
   - Many SQL queries are identical (same date ranges) → coalescing opportunity
   - Analyzer and Editor use the same model → no model switch needed

3. **DP Solver** produces an ExecutionPlan:
   - Epoch 0: Run all 100 Planners on GPU (batched, shared prefix)
   - Epoch 1: Run all unique SQL queries on CPU (coalesced from 100 to ~15 unique)
   - Epoch 2: Run all 100 Analyzers (batched, KV from planners still warm)
   - Epoch 3: Run all 100 Editors (same model, no switch)

4. **Processor** executes with pipelining:
   - While Epoch 0 GPU inference runs, pre-fetches SQL connection pool
   - As each Planner completes, immediately dispatches its SQL query (no barrier)
   - While SQL runs, keeps GPU warm for Analyzer batch
   - Coalesces duplicate SQL calls, fans out results

**Result:** What would take hours sequentially completes in minutes.
