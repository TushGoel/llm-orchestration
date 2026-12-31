# llm-orchestration

![CI](https://github.com/TushGoel/llm-orchestration/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-40%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

An LLM gateway library: priority failover and round-robin routing, optional similarity cache, simple RAG injection, per-provider counters.

Built on the principle: **application code should never know which LLM served a request.** The gateway handles routing, failover, similarity caching, context injection, and estimated-cost counting behind a single interface.

---

## The Problem → Solution → Impact

| | |
|---|---|
| **Problem** | Teams hardcode LLM provider calls throughout their codebase. When a provider goes down, everything breaks. When pricing changes, refactoring is expensive. There's no visibility into cost, latency, or quality per provider. |
| **Solution** | A gateway layer that abstracts all LLM access: routes requests across providers, injects RAG context when `use_rag=True`, counts estimated cost and latency per call, and fails over in priority order. |
| **Impact** | Provider switches require no application code changes. With `FAILOVER`, a request that a provider rejects (raises, or reports unavailable) goes to the next provider by priority. Request counts, mean latency, tokens, estimated cost, and error rate are counted per provider. |

---

## System Design

```mermaid
graph TD
    A[Application Code] -->|gateway.complete| B[LLMGateway]

    subgraph Gateway_Core
        B --> S["Similarity Cache (optional)<br/>term-frequency cosine · LRU · TTL<br/>keyed on prompt text only"]
        S -->|cache miss| D["RAG Retriever<br/>prepends top-k context if use_rag=True"]
        D --> C{"Router<br/>FAILOVER / ROUND_ROBIN"}
        B --> E["Observability Tracker<br/>requests · mean latency · tokens · est. cost · errors"]
        B --> F["Audit Log<br/>in-memory list, one entry per call"]
    end

    C -->|priority order| G["Provider interface: LLMProvider<br/>(MockProvider included)"]
    D --> J[("In-memory documents<br/>term-frequency vectors")]

    subgraph Not_wired_into_gateway
        K["SpendTracker<br/>per-caller spend + USD budgets"]
        L["ContextManager<br/>priority-based token budget"]
    end
```

---

## Key Features

### 1. Multi-Provider Routing with Failover

```python
from src.gateway import LLMGateway
from src.router import RoutingStrategy

gateway = LLMGateway(strategy=RoutingStrategy.FAILOVER)
gateway.register_provider(primary_provider, priority=1)   # your LLMProvider implementations
gateway.register_provider(backup_provider, priority=2)    # tried if the primary fails

response = gateway.complete("Summarize the deployment failure", model="claude-3-5-sonnet")
# If the primary raises or reports is_available() == False, the backup serves the request
```

### 2. RAG Context Injection

```python
# Load your knowledge base once
gateway.add_knowledge("runbook-001", "For HTTP 503 spikes: check upstream service health and recent deploys.")
gateway.add_knowledge("runbook-002", "For disk-full alerts: rotate and compress old logs.")

# With use_rag=True, the top-k documents are prepended to the prompt
response = gateway.complete(
    "How do I fix HTTP 503 spikes?",
    use_rag=True,    # retrieves the top 3 documents by term-frequency cosine
)
# Prompt becomes: [Retrieved Context] block + "Question: <original prompt>"
```

### 3. Similarity Cache (`SemanticCache`) — Skip Repeated LLM Calls

```python
from src.cache import SemanticCache

cache = SemanticCache(
    similarity_threshold=0.92,  # 0.99=conservative, 0.80=aggressive
    max_size=1000,              # LRU eviction above this
    ttl_seconds=3600,           # optional: expire after 1 hour
)
gateway = LLMGateway(semantic_cache=cache)

# First call: cache miss, routes to the LLM
response = gateway.complete("What caused the deployment failure?")

# Same question, different casing: cache HIT, no API call
response = gateway.complete("what caused the deployment failure?")
# response.provider == "cache" | latency_ms == 0

# Reworded question: cache MISS with the built-in word-overlap similarity (0.67 < 0.92)
response = gateway.complete("What was the root cause of the deployment failure?")

print(cache.stats)
# SemanticCache | hits=1 misses=2 hit_rate=33.3% ~33% API calls saved
```

**Why it matters:** LLM API calls are a major cost driver for agent systems. Every cache hit is a call you don't pay for. How much you save depends on how often your traffic repeats, so the cache reports its real hit rate instead of assuming one.

**Scope:** the built-in similarity is word overlap (bag of words, no external dependencies). It catches repeats and near-identical prompts, not paraphrases.

**Cache key caveat:** the cache is keyed on the prompt text only. `model`, `system_prompt`, and `use_rag` are not part of the key, so a hit returns the answer cached for a similar prompt even if it was produced by a different model or with different context, and the response is labeled with the model of the new request. Use separate `SemanticCache` instances if those must not mix.

### 4. Per-Provider Observability

```python
from src.gateway import LLMGateway
from src.providers.mock import MockProvider

gateway = LLMGateway()
gateway.register_provider(MockProvider("primary", latency_ms=5), priority=1)
gateway.register_provider(MockProvider("backup", latency_ms=8), priority=2)
for q in ["Why are HTTP 503 errors spiking?", "How do I clear a disk-full alert?", "Summarize the deployment failure"]:
    gateway.complete(q)

print(gateway.stats_summary())
# LLM Gateway — Provider Summary
# ──────────────────────────────────────────────────
#   primary: 3 reqs | avg=5ms | err=0.0% | $0.0001
```

Output above is from running this snippet with `MockProvider`. Latency is the mean of recorded calls; cost is an estimate from the per-model rates in `tracker.py`.

### 5. Adding a New Provider

Implement the `LLMProvider` interface — 3 members. Only `MockProvider` ships in this repo; the class below is a skeleton:

```python
from src.providers.base import LLMProvider, LLMRequest, LLMResponse

class BedrockProvider(LLMProvider):
    @property
    def name(self) -> str:
        return "bedrock"

    def complete(self, request: LLMRequest) -> LLMResponse:
        # call boto3 bedrock-runtime here
        ...

    def is_available(self) -> bool:
        # health check — return False to trigger failover
        return True
```

Register it and the gateway routes to it automatically.

---

## Routing Strategies

2 implemented strategies; 2 declared, behave as `FAILOVER`.

| Strategy | Behavior |
|----------|---------|
| `FAILOVER` | Tries available providers in priority order; on an exception, moves to the next. **Default.** |
| `ROUND_ROBIN` | Rotates across available providers. No retry if the chosen provider raises. |
| `COST_OPTIMIZED` | Declared in `RoutingStrategy`, not implemented: behaves as `FAILOVER`. |
| `LATENCY_OPTIMIZED` | Declared in `RoutingStrategy`, not implemented: behaves as `FAILOVER`. |

---

## Project Structure

```
llm-orchestration/
├── src/
│   ├── gateway.py           # Main gateway — cache + routing + RAG + observability
│   ├── router.py            # Router: FAILOVER + ROUND_ROBIN (2 more strategies declared)
│   ├── billing/
│   │   └── spend_tracker.py # Per-caller spend + USD budgets (not wired into the gateway)
│   ├── cache/
│   │   └── semantic_cache.py  # LRU similarity cache, term-frequency cosine
│   ├── providers/
│   │   ├── base.py          # Abstract LLMProvider interface
│   │   └── mock.py          # Mock provider for testing (no API calls)
│   ├── rag/
│   │   └── retriever.py     # In-memory RAG retriever, term-frequency cosine
│   ├── context/
│   │   └── manager.py       # Priority-based context window budget (not wired into the gateway)
│   └── observability/
│       └── tracker.py       # Per-provider: mean latency, tokens, estimated cost, error rate
├── tests/
│   ├── test_billing.py      # 8 tests: spend recording, budgets, reports
│   ├── test_cache.py        # 8 tests: similarity hits, LRU, TTL, hit rate stats
│   ├── test_context.py      # 10 tests: segment priorities, truncation strategies
│   ├── test_gateway.py      # 9 tests: routing, failover, RAG, observability, audit
│   └── test_rag.py          # 5 tests: retrieval, scoring, formatting, edge cases
└── .github/workflows/ci.yml
```

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Design Decisions & Trade-offs

### 1. Similarity cache: term-frequency vectors over embeddings — why no model dependency

The similarity cache compares bag-of-words term-frequency vectors with cosine similarity (no IDF weighting), not a learned embedding model (OpenAI `text-embedding-3-small`, `sentence-transformers`, etc.).

**The trade-off:**

| | Term frequency (this implementation) | Learned embeddings |
|---|---|---|
| Setup | Zero dependencies | Requires model download or API key |
| Lookup | Linear scan over cached entries | Depends on the index used |
| Semantic quality | Exact and near-exact word overlap only | Better for paraphrases, cross-language |
| Cold start | Instant | Model load time |

**Decision:** zero dependencies over paraphrase matching. Word overlap catches repeated and near-identical prompts. For paraphrased inputs (different vocabulary, same intent), replace `_tfidf_vector` (despite the name, it computes term frequency only) with an embedding call — the rest of the cache is unchanged.

---

### 2. FAILOVER as default routing strategy — not round-robin

The default `RoutingStrategy` is `FAILOVER` (primary + automatic fallback), not `ROUND_ROBIN`.

**Why:** provider reliability is often uneven. With two providers, round-robin sends half the traffic to a degraded one. FAILOVER keeps traffic on the priority-1 provider until it fails, then moves to the next.

**When to use ROUND_ROBIN:** A/B evaluation of two providers. Load testing. Explicitly comparing cost and quality across providers on the same traffic.

**Latency-optimized routing** (route to the fastest provider by rolling average) is not implemented here; selecting `LATENCY_OPTIMIZED` uses FAILOVER order.

---

### 3. Per-caller budgets — not rate limiting

The gateway does not enforce rate limits or budgets. `src/billing/spend_tracker.py` provides `SpendTracker`: per-caller token and estimated-cost totals, a hard USD budget (`check_budget()` raises `BudgetExceededError`), and a warning threshold. It is not wired into `LLMGateway`; call `check_budget()` before and `record()` after `gateway.complete()`:

```python
from src.billing import SpendTracker

tracker = SpendTracker()
tracker.set_budget("team-search", budget_usd=0.01, warn_at=0.8)
tracker.record("team-search", model="claude-3-5-sonnet", input_tokens=2000, output_tokens=800)

print(tracker.check_budget("team-search"))
# WARNING: 'team-search' at 84% of $0.01 budget ($0.0084 spent)
print(tracker.report("team-search"))
# team-search | spent=$0.0084 | budget=$0.01 | utilization=84.0% | requests=1 | tokens=2,800
```

**Why per-caller, not per-provider:** Provider rate limits are enforced by the provider and handled via failover. Per-caller limits keep any single agent workflow from exhausting the shared quota when multiple agents share a gateway.

**Where the cache fits in:** every cache hit is a request that doesn't count against the caller's budget, so a higher hit rate stretches the same quota further.

---

### 4. RAG retrieval: in-memory vs vector database

The `InMemoryRetriever` uses term-frequency cosine similarity (shared word vocabulary, no IDF) — no external vector DB required. Every `retrieve()` scores every document.

**When this is right:**
- Knowledge base is small enough for a linear scan per query
- No network hop is wanted
- Operational simplicity is valued (no Pinecone/Weaviate/OpenSearch to manage)

**When to switch to a vector DB:**
- Knowledge base too large for a linear scan per query
- Semantic paraphrase matching is critical
- Multi-tenant with per-tenant knowledge isolation

The interface is designed for swappability — `InMemoryRetriever` implements the same `retrieve(query, top_k)` interface as any external retriever.

---

## Part of the Agentic Infrastructure Stack

| Repo | What it is |
|------|-----------|
| **[production-mcp-server](https://github.com/TushGoel/production-mcp-server)** | Identity, Cedar policy, single-use approvals and a hash-chained audit log around MCP tool calls (Python) |
| **[agent-eval-framework](https://github.com/TushGoel/agent-eval-framework)** | Agent evaluation: accuracy, baseline regression checks, CI gate (Python) |
| **[agent-observability](https://github.com/TushGoel/agent-observability)** | Per-run record of model calls, tool calls, eval scores and estimated cost (Python) |
| **[agent-sop-framework](https://github.com/TushGoel/agent-sop-framework)** | Define and run Standard Operating Procedures for AI agents (Python) |
| **[llm-orchestration](https://github.com/TushGoel/llm-orchestration)** | ← You are here: LLM gateway: failover and round-robin routing, similarity cache, RAG injection (Python) |
| **[rag-patterns](https://github.com/TushGoel/rag-patterns)** | Retrieval: multimodal ingestion, chunking, hybrid search, role-filtered retrieval, evaluation (Python) |
| **[iam-policy-scanner](https://github.com/TushGoel/iam-policy-scanner)** | Scanner that flags over-permissive IAM policies, with SARIF output (Go) |
| **[platform-observability](https://github.com/TushGoel/platform-observability)** | SLO and error-budget tracking, burn-rate alerts, tracing and metrics (Python) |
| **[kafka-patterns](https://github.com/TushGoel/kafka-patterns)** | Kafka producer and consumer patterns and LLM inference telemetry, with simulated clients (Python, Go) |
| **[terraform-patterns](https://github.com/TushGoel/terraform-patterns)** | Terraform modules, remote state with locking, CI/CD gates with production approval |
| **[workflow-orchestration-patterns](https://github.com/TushGoel/workflow-orchestration-patterns)** | CDK stack (Step Functions, SQS, Lambda, DynamoDB) and Python resilience primitives (TypeScript, Python) |

---

## License

MIT
