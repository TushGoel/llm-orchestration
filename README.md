# llm-orchestration

![CI](https://github.com/TushGoel/llm-orchestration/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-38%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

Production LLM Orchestration — unified multi-model routing, semantic caching, RAG context injection, and per-provider observability.

Built on the principle: **application code should never know which LLM served a request.** The gateway handles routing, failover, semantic caching, context enrichment, and cost tracking behind a single interface.

---

## The Problem → Solution → Impact

| | |
|---|---|
| **Problem** | Teams hardcode LLM provider calls throughout their codebase. When a provider goes down, everything breaks. When pricing changes, refactoring is expensive. There's no visibility into cost, latency, or quality per provider. |
| **Solution** | A gateway layer that abstracts all LLM access: routes requests across providers, injects RAG context automatically, tracks cost and latency per call, and fails over transparently. |
| **Impact** | Provider switches require zero application code changes. Outages auto-recover via failover. Cost and quality are measurable and comparable across providers. |

---

## System Design

```mermaid
graph TD
    A[Application Code] -->|gateway.complete| B[LLM Orchestration]

    subgraph Gateway_Core
        B --> S[Similarity Cache<br/>cosine similarity · LRU eviction<br/>skips repeat prompts]
        S -->|cache miss| C{Router<br/>FAILOVER / ROUND_ROBIN}
        B --> D[RAG Retriever<br/>inject context if use_rag=True]
        B --> E[Observability Tracker<br/>latency · tokens · cost · errors]
        B --> F[Audit Log<br/>every call recorded]
    end

    C -->|priority 1| G[Provider A<br/>Bedrock/Claude]
    C -->|priority 2 fallback| H[Provider B<br/>OpenAI / any]
    C -->|priority 3 fallback| I[Provider C<br/>...]

    D --> J[(Knowledge Base<br/>documents · embeddings)]
```

---

## Key Features

### 1. Multi-Provider Routing with Failover

```python
from src.gateway import LLMGateway
from src.router import RoutingStrategy

gateway = LLMGateway(strategy=RoutingStrategy.FAILOVER)
gateway.register_provider(bedrock_provider, priority=1)   # primary
gateway.register_provider(openai_provider, priority=2)    # automatic fallback

response = gateway.complete("Summarize the deployment failure", model="claude-3-5-sonnet")
# If Bedrock is down, automatically retries with OpenAI — zero code change needed
```

### 2. RAG Context Injection

```python
# Load your knowledge base once
gateway.add_knowledge("runbook-001", "For cache refresh failures: check dataset size...", {})
gateway.add_knowledge("runbook-002", "For RLS failures: validate folder membership...", {})

# Every request automatically enriched with relevant context
response = gateway.complete(
    "How do I fix a cache refresh failure?",
    use_rag=True,    # retrieves top-3 relevant documents and injects them
)
# Prompt becomes: [Retrieved Context] + original question → much better answer
```

### 3. Semantic Cache — Skip Redundant LLM Calls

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

### 4. Per-Provider Observability

```python
print(gateway.stats_summary())
# LLM Orchestration — Provider Summary
# ─────────────────────────────────────────────────
#   bedrock: 847 reqs | p50=320ms | err=0.1% | $2.34
#   openai:  12 reqs  | p50=890ms | err=0.0% | $0.08  ← only used when Bedrock failed
```

### 5. Adding a New Provider

Implement the `LLMProvider` interface — 3 methods:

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

| Strategy | Use Case |
|----------|---------|
| `FAILOVER` | Primary + backup. Automatically retries on failure. **Default.** |
| `ROUND_ROBIN` | Distribute load evenly. Good for load testing or A/B evaluation. |
| `COST_OPTIMIZED` | Route to cheapest provider (by cost-per-token config). |
| `LATENCY_OPTIMIZED` | Route to fastest provider based on rolling average. |

---

## Project Structure

```
llm-orchestration/
├── src/
│   ├── gateway.py           # Main gateway — cache + routing + RAG + observability
│   ├── router.py            # Multi-provider router with 4 strategies
│   ├── cache/
│   │   └── semantic_cache.py  # LRU semantic cache with TF-IDF cosine similarity
│   ├── providers/
│   │   ├── base.py          # Abstract LLMProvider interface
│   │   └── mock.py          # Mock provider for testing (no API calls)
│   ├── rag/
│   │   └── retriever.py     # In-memory RAG retriever with cosine similarity
│   └── observability/
│       └── tracker.py       # Per-provider: latency, tokens, cost, error rates
├── tests/
│   ├── test_cache.py        # 8 tests: similarity hits, LRU, TTL, hit rate stats
│   ├── test_gateway.py      # 8 tests: routing, failover, RAG, observability, audit
│   └── test_rag.py          # 4 tests: retrieval, formatting, edge cases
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

### 1. Semantic cache: TF-IDF over embeddings — why no model dependency

The semantic cache uses TF-IDF cosine similarity, not a learned embedding model (OpenAI `text-embedding-3-small`, `sentence-transformers`, etc.).

**The trade-off:**

| | TF-IDF (this implementation) | Learned embeddings |
|---|---|---|
| Setup | Zero dependencies | Requires model download or API key |
| Latency | < 1ms | 50-200ms (API) or 10-50ms (local) |
| Semantic quality | Good for exact and near-exact lexical overlap | Better for paraphrases, cross-language |
| Cost | Free | $0.0001-0.001 per embedding |
| Cold start | Instant | Model load time |

**Decision:** For production agentic systems, the prompts that recur most often are structurally similar — same question phrasing, same tool call patterns, same incident templates. TF-IDF captures this well. If your use case involves truly paraphrased inputs (different vocabulary, same intent), swap the `_tfidf_vector` function with an embedding API call — the rest of the cache is unchanged.

---

### 2. FAILOVER as default routing strategy — not round-robin

The default `RoutingStrategy` is `FAILOVER` (primary + automatic fallback), not `ROUND_ROBIN`.

**Why:** In production, provider reliability is uneven. Routing to a degraded provider 50% of the time degrades your overall latency and error rate. FAILOVER keeps 100% of traffic on the fastest, most reliable provider until it fails — then routes away automatically.

**When to use ROUND_ROBIN:** A/B evaluation of two providers. Load testing. Explicitly comparing cost and quality across providers on the same traffic.

**Latency-optimized routing** (route to fastest based on rolling average) is the right default for most production systems with multiple equivalent providers. FAILOVER is used here because it's simpler to reason about during incidents.

---

### 3. Rate limiting — token budgets per workflow

Rate limiting is not implemented in the gateway core, but here's the pattern for adding it. The right boundary is per-caller, not per-provider:

```python
class TokenBudgetEnforcer:
    """Enforce max tokens per caller per rolling window."""

    def __init__(self, budget_per_hour: int = 100_000):
        self._usage: dict[str, int] = defaultdict(int)
        self._budget = budget_per_hour

    def check_and_consume(self, caller_id: str, estimated_tokens: int) -> bool:
        if self._usage[caller_id] + estimated_tokens > self._budget:
            return False  # over budget — reject before calling provider
        self._usage[caller_id] += estimated_tokens
        return True
```

**Why per-caller, not per-provider:** Provider rate limits are enforced by the provider and handled via failover. Per-caller limits prevent any single agent workflow from exhausting your total quota — critical when multiple agents share a gateway.

**Where the cache fits in:** every cache hit is a request that doesn't count against the caller's budget, so a higher hit rate stretches the same quota further.

---

### 4. RAG retrieval: in-memory vs vector database

The `InMemoryRetriever` uses TF-IDF cosine similarity — no external vector DB required.

**When this is right:**
- Knowledge base < 10,000 documents
- Latency budget is tight (no network hop)
- Operational simplicity is valued (no Pinecone/Weaviate/OpenSearch to manage)

**When to switch to a vector DB:**
- Knowledge base > 10,000 documents (in-memory won't scale)
- Semantic paraphrase matching is critical
- Multi-tenant with per-tenant knowledge isolation

The interface is designed for swappability — `InMemoryRetriever` implements the same `retrieve(query, top_k)` interface as any external retriever.

---

## Part of the Agentic Infrastructure Stack

| Repo | What It Is |
|------|-----------|
| **[production-mcp-server](https://github.com/TushGoel/production-mcp-server)** | MCP governance layer — governed tool access |
| **[agent-eval-framework](https://github.com/TushGoel/agent-eval-framework)** | Agent quality measurement and regression detection |
| **[iam-policy-scanner](https://github.com/TushGoel/iam-policy-scanner)** | IAM compliance scanning (Go) |
| **[workflow-orchestration-patterns](https://github.com/TushGoel/workflow-orchestration-patterns)** | CDK TypeScript + Python resilience patterns |
| **[llm-orchestration](https://github.com/TushGoel/llm-orchestration)** | ← You are here: unified LLM routing, RAG, observability |

---

## License

MIT
