from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

S1 = """
#### 🪨 Caveman version
> One waiter serves many tables (that's the **event loop**). A bad waiter takes an order, then **stands at the kitchen door** until the dish is ready, so every other table waits (a **blocking call**). A good waiter hands in the order, serves other tables, and comes back when the dish is ready (**`await`**).

#### How it really works
""" + gantt([("Blocking · request 1", 0, 4, 5), ("Blocking · request 2", 4, 4, 5), ("Blocking · request 3", 8, 4, 5),
             ("Async · request 1", 0, 4, 6), ("Async · request 2", 0.1, 4, 6), ("Async · request 3", 0.2, 4, 6)], 12,
            "Three requests that each wait 4 s for the model. Blocking inside async def: 12 s for the last one. Awaited async client: ~4 s for all", unit=" s") + """
#### Compare: where work should run
| Write it as | Runs on | Use for |
|---|---|---|
| `async def` + `await` async clients | The event loop | HTTP calls, LLM APIs, async DB drivers |
| plain `def` endpoint | FastAPI's threadpool | Blocking libraries you can't replace |
| `BackgroundTasks` | Same process, after the response | Tiny follow-ups you can afford to lose |
| A queue (Celery, RQ, cloud queue) | Separate workers, with retries | Ingestion, embeddings, long agent runs |

#### Numbers: one worker, 4.3 s per request
- Blocking calls inside `async def`: one request at a time → **≈ 14 requests per minute**
- Async clients with up to 50 requests in flight → **≈ 700 per minute**, now limited by the model API's rate limit instead of your server

#### 🧠 Remember
- Never call blocking I/O (`requests`, sync SDKs) inside `async def`.
- Create clients once at startup; set timeouts on all of them.
- Pydantic models validate input and output and document the API for free.
"""

S2 = """
#### 🪨 Caveman version
> Orders are pinned on a **board** (the queue). Cooks (**workers**) take one order at a time. If a cook faints mid-dish, the order goes **back on the board** and another cook makes it, so every dish must be **safe to cook twice** (idempotent).

#### How it really works
""" + flow(["API: enqueue\ningest(doc_id)", "Broker\n(Redis / RabbitMQ)", "Worker runs task\n(acks_late)", "DB: delete old +\ninsert new chunks\nin one transaction", "Fails 3×?\n→ dead-letter queue"],
           "At-least-once delivery: design every task so a second run leaves the same result", kinds=[1, 7, 3, 6, 5]) + """
#### Compare: acknowledge early or late?
| | Early ack (default) | Late ack (`acks_late=True`) |
|---|---|---|
| Worker crashes mid-task | Task **lost** | Task **redelivered** |
| Runs twice sometimes? | Rarely | Yes, so it must be idempotent |
| Good for | Cheap, losable jobs | Ingestion, anything important |
| Redis broker extra | – | Set `visibility_timeout` longer than the longest task |

#### Numbers: the prefetch trap
""" + gantt([("Worker A · 10-min PDF", 0, 600, 5), ("Worker A · 4 prefetched tasks wait", 600, 8, 4), ("Worker B · idle", 0, 600, 7)], 620,
            "Default prefetch (4 per process): small tasks sit behind a 10-minute task while worker B is idle. Prefetch multiplier 1 + separate long/short queues fixes it", unit=" s") + """
#### 🧠 Remember
- Queues deliver at least once: make tasks idempotent (replace by key, inside a transaction).
- `acks_late` + idempotency for important jobs; dead-letter queue for poison messages.
- Separate long and short work; prefetch 1 for long tasks.
"""

S3 = """
#### 🪨 Caveman version
> Tenants are families living in a building:
> - **Database per tenant** = separate **houses**: strongest walls, most upkeep.
> - **Schema per tenant** = separate **flats** in one building.
> - **Shared tables + row-level security** = one big **dorm** where every item has a name tag and a **guard** checks tags. Cheapest, but if the guard sleeps (a misconfigured policy), everyone sees everything.

#### How it really works
""" + grid(["DB per tenant", "Schema per tenant", "Shared + RLS"], ["Isolation", "Cost at 2,000 tenants", "Migrations", "Delete a tenant"],
           [["strongest", "high", "× 2,000 DBs", "drop the DB"], ["good", "medium", "× 2,000 schemas", "drop the schema"], ["policy-based", "lowest", "once", "DELETE … WHERE"]],
           "Pick by client: regulated → separate databases (or deployments); thousands of small tenants → shared + RLS",
           kinds=[[6, 5, 5, 6], [4, 4, 5, 6], [4, 6, 6, 4]], cell_w=140, label_w=130) + """
#### Compare: the RLS gotchas
| Gotcha | Effect | Fix |
|---|---|---|
| App connects as the **table owner** | RLS ignored | Separate app role, or `FORCE ROW LEVEL SECURITY` |
| Superuser / `BYPASSRLS` role | RLS ignored | Never use them for the app |
| Tenant set with plain `SET` on a pooled connection | Next request sees the last tenant | `SET LOCAL` / `set_config(…, true)` inside the transaction |
| Vector index shared across tenants | Filtered search returns too few rows | Iterative scans, partial indexes, or per-tenant indexes |

#### Numbers
A shared table with 2,000 tenants and one RLS policy: **1 migration**. Database per tenant: the same migration **2,000 times**, so you need tooling, retries and reporting for partial failures.

#### 🧠 Remember
- Choose the tenancy model per client and say the trade-off out loud.
- RLS: non-owner role (or FORCE), set the tenant per transaction.
- Automated "tenant A never sees tenant B" tests in CI, for both SQL and vector search.
"""

S4 = """
#### 🪨 Caveman version
> A container is a **lunchbox** with everything inside, so the food tastes the same on any table (laptop, cloud, client's data center). **Kubernetes** is the **cafeteria manager**: it starts lunchboxes, checks they're OK, stops sending customers to a box that isn't ready, and replaces boxes that go bad.

#### How it really works
""" + stack([("Layer 4: your code (changes every commit, rebuilt in seconds)", 6), ("Layer 3: dependencies (cached unless requirements.txt changes)", 2),
             ("Layer 2: non-root user, system packages", 1), ("Layer 1: slim base image, pinned version", 7)],
            "Order layers from rarely-changing (bottom) to often-changing (top) so builds reuse the cache", title="A good image, built in two stages") + """
""" + gantt([("Container starts", 0, 5, 7), ("Loading model weights", 5, 180, 4), ("startupProbe window (600 s)", 0, 600, 1), ("readinessProbe: serving traffic", 185, 415, 6)], 600,
            "Without a startup probe, a liveness probe would kill the pod ~60 s in, before the 3-minute weight load finishes, forever", unit=" s") + """
#### Compare: the three probes
| Probe | When it fails, Kubernetes… | Check |
|---|---|---|
| Startup | waits (up to its limit) before the others start | `/health` once weights are loaded |
| Readiness | stops sending traffic to the pod, doesn't restart it | can it serve right now? |
| Liveness | restarts the container | is it hung? (cheap check) |

#### Numbers (illustrative)
| Image | Size | Pull time on 100 MB/s |
|---|---|---|
| Single stage, full Python image, build tools included | ~1.9 GB | ~19 s |
| Multi-stage, slim base | ~450 MB | ~4.5 s |

Faster pulls mean faster autoscaling and faster rollbacks.

#### 🧠 Remember
- Multi-stage, slim, pinned, non-root; secrets at runtime only.
- Startup probe for slow model loads; readiness ≠ liveness.
- Same image from dev to prod; configuration from the environment.
"""

S5 = """
#### 🪨 Caveman version
> Tests are **traps for bugs**. Coverage tells you where traps were **placed**; mutation testing **releases fake bugs** to see if the traps actually **catch** them. For AI, unit tests check *your* code with a fake model; evaluations check the *model's* behavior, more slowly, before release.

#### How it really works
""" + flow(["Lint, types\n(ruff, mypy)", "Unit tests\n(mocked model)", "Build + scan\nimage", "Eval suite\n(real model,\nif AI changed)", "Deploy dev →\nstaging → prod", "Smoke test,\ncanary, rollback"],
           "One pipeline: fast checks on every push, model evaluations on AI-related pull requests", kinds=[7, 6, 1, 3, 2, 4]) + """
""" + versus("Line coverage: 95%", ["every line ran during tests", "but assertions may check nothing", "a flipped `if` can still pass", "tells you where tests ran"],
             "Mutation score: 85%", ["34 of 40 injected bugs were caught", "6 survived → 6 weak spots", "e.g. nobody tests the 'medium' risk case", "tells you whether tests catch bugs"],
             "Use both: coverage finds untested code, mutations find tests that don't really check anything", lk=4, rk=6) + """
#### Compare: what to test where
| What | How | When |
|---|---|---|
| Tool logic, permissions, parsing | pytest, model mocked (including broken outputs) | Every push |
| Tool schemas / API contracts | Contract tests | Every push |
| Prompt/model/retrieval behavior | Evaluation set + gates | PRs labeled as AI changes, nightly |
| Performance | Load test (TTFT, p95, throughput) | Before release |

#### Numbers
Mutation score = killed ÷ total = 34 ÷ 40 = **85%**. The 6 survivors point to exactly which conditions need a test.

#### 🧠 Remember
- Mock the model in unit tests; feed it malformed outputs on purpose.
- Coverage ≠ test strength; mutation testing measures strength.
- Evaluation gates run only when AI behavior can change, but they must run.
"""

S6 = """
#### 🪨 Caveman version
> The GPU is a **kitchen**. The model weights are a giant **cookbook** that takes up fixed shelf space. Each customer's conversation needs **counter space** (the KV cache) that grows as the conversation gets longer. vLLM packs counter space tightly (**PagedAttention**) and lets new customers start between steps instead of waiting for a whole batch to finish (**continuous batching**).

#### How it really works
""" + bars([("70B weights, FP16 (2 bytes)", 140, 5, "140 GB"), ("70B weights, 8-bit", 70, 4, "70 GB"), ("70B weights, 4-bit (AWQ/GPTQ)", 35, 6, "~35 GB"), ("8B weights, FP16", 16, 1, "16 GB")],
           "Weights memory = parameters × bytes per parameter (before KV cache and overhead)") + """
#### Compare: serving techniques
| Technique | What it does | Gain |
|---|---|---|
| PagedAttention | KV cache in fixed-size blocks, no fragmentation | More conversations per GPU |
| Continuous batching | Requests join/leave the batch every step | High throughput, low waiting |
| Prefix caching | Reuse KV for a shared prompt prefix | Faster first token for repeated system prompts |
| 4-bit weights (AWQ/GPTQ) | ~4× smaller weights | Fits on fewer GPUs; re-check quality |
| Tensor parallelism | Split layers across GPUs | Runs models too big for one GPU |
| Speculative decoding | Small model drafts, big model verifies | Faster generation, same output |

#### Numbers: how many users fit on one 80 GB GPU? (Llama 3 70B, 4-bit)
- KV per token = 2 × 80 layers × 8 KV heads × 128 × 2 bytes = **320 KiB**
- Memory: 80 GB − ~35 GB weights − ~10 GB overhead ≈ **35 GB** for KV cache
- 35 GiB ÷ 320 KiB ≈ **115,000 tokens** → about **28 conversations at 4,000 tokens**, or 7 at 16,000
""" + bars([("4,000-token conversations", 28, 6, "≈ 28 at once"), ("8,000-token conversations", 14, 4, "≈ 14"), ("16,000-token conversations", 7, 5, "≈ 7")],
           "Longer RAG prompts cut concurrency fast. Confirm with a load test (TTFT, inter-token latency, throughput)") + """
#### 🧠 Remember
- Weights: params × bytes. KV cache: grows with tokens × concurrent users.
- vLLM = PagedAttention + continuous batching + an OpenAI-compatible API.
- Quantize to fit, then re-run your evaluation, especially in Arabic.
"""

NOTEBOOK = {
    "intro": """
Read this before the **Production engineering & model serving** exam. It's the software engineering that turns a demo into a service: async Python, queues, multi-tenant databases, containers, testing and CI/CD, and running open models on your own GPUs.
""",
    "sections": {"1": S1, "2": S2, "3": S3, "4": S4, "5": S5, "6": S6},
}
