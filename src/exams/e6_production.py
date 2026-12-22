from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "prod", "short": "Production", "name": "Production engineering & model serving", "icon": "🚀",
    "blurb": "The software engineering behind deployable AI: FastAPI and async Python, queues and background workers, PostgreSQL data modeling and multi-tenancy, Docker and Kubernetes, testing and CI/CD for LLM systems, and serving open-weight models with vLLM and quantization.",
    "note": "Written as interview practice; vLLM and quantization claims link to the papers and docs.",
    "sections": [
        ("1", "FastAPI & async Python"),
        ("2", "Queues & background workers"),
        ("3", "PostgreSQL & multi-tenancy"),
        ("4", "Containers & deployment"),
        ("5", "Testing & CI/CD"),
        ("6", "Serving open-weight models"),
    ],
}

ASYNC_CODE = '''
```python
@app.post("/ask")
async def ask(q: Question):
    docs = requests.post(SEARCH_URL, json={"q": q.text}).json()   # 300 ms
    answer = llm_client.chat(q.text, docs)                          # sync SDK, 4 s
    return {"answer": answer}
```
'''

CELERY_CODE = '''
```python
@celery.task(bind=True, max_retries=3)
def ingest(self, doc_id):
    chunks = parse_and_chunk(doc_id)
    for c in chunks:
        db.execute("INSERT INTO chunks (doc_id, text, embedding) VALUES (%s,%s,%s)",
                   (doc_id, c.text, embed(c.text)))
```
'''

RLS_CODE = '''
```sql
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON documents
  USING (tenant_id = current_setting('app.tenant_id')::uuid);
-- the API connects as the role that owns the table
```
'''

QUESTIONS = [
    # 1 ─ FastAPI & async
    single("1", "Under load this endpoint handles only a few requests at a time and latency explodes. Why?" + ASYNC_CODE,
        ["*Blocking calls (`requests`, a sync SDK) inside `async def` block the event loop, so one request stalls all the others. Use async clients (httpx.AsyncClient, the async SDK) or a plain `def` endpoint, which FastAPI runs in a threadpool.",
         "FastAPI can only handle one request at a time by design.",
         "Pydantic validation of `Question` is too slow.",
         "The endpoint must return a Pydantic model instead of a dict."],
        """
**`async def` runs on the event loop.** Any blocking I/O inside it freezes the loop for its whole duration; here up to 4.3 s per request, during which no other request on that worker progresses.

**Fixes**
- Use async libraries and `await` them: `httpx.AsyncClient`, `AsyncOpenAI` / `AsyncAzureOpenAI`, asyncpg.
- Or declare the endpoint with plain `def`: FastAPI runs it in a threadpool (fine for moderate concurrency).
- For an unavoidable blocking call inside async code: `await run_in_threadpool(fn, ...)` or `asyncio.to_thread`.
- Reuse clients (create them once at startup) instead of per request.

**Why the others are wrong:** FastAPI is concurrent; Pydantic v2 validation takes microseconds; returning a dict is fine.
"""),

    multi("1", "Which TWO statements about FastAPI and Pydantic in an AI service are correct?",
        ["*Pydantic models on requests and responses validate input and document the API automatically in OpenAPI.",
         "*`BackgroundTasks` run after the response in the same process, so they're fine for small follow-ups but not for durable jobs like ingestion.",
         "`BackgroundTasks` are retried automatically if the server restarts.",
         "Dependencies (`Depends`) can't be async."],
        """
- **Pydantic + OpenAPI:** typed request and response models give validation, clear 422 errors and generated docs and clients for free. The same models can define tool schemas and structured outputs.
- **BackgroundTasks** live in the web process: if it crashes or redeploys, the work is lost. For ingestion, embeddings or long agent runs, use a **queue** (Celery, RQ, Arq, a cloud queue) with retries.

**Why the others are wrong:** BackgroundTasks have no retry or persistence; `Depends` works with async functions (common for DB sessions and auth).
"""),

    # 2 ─ Queues & workers
    multi("2", "This Celery task sometimes runs twice for the same document after a worker crash, creating duplicate chunks. Which THREE changes fix the root cause?" + CELERY_CODE,
        ["*Make it idempotent: delete the document's existing chunks (or upsert on a key like doc_id + chunk_no) inside one transaction.",
         "*Use `acks_late=True` (acknowledge only after success) together with idempotency, so crashed tasks are redelivered safely.",
         "*Batch the embedding calls and the inserts instead of one row at a time, and commit once at the end.",
         "Set `max_retries=0` so tasks never repeat.",
         "Run only one worker so duplicates can't happen."],
        """
**Queues deliver at least once**, so tasks *will* sometimes run twice (crashes, timeouts, broker redelivery). Design for it:

- **Idempotency:** replace-by-key in a transaction, so a second run produces the same end state.
- **`acks_late=True`:** with early acknowledgment, a crash mid-task loses the work; late ack redelivers it, which is only safe with idempotency. With the Redis broker, also set a `visibility_timeout` longer than your longest task, or long tasks get redelivered while still running.
- **Batching:** fewer, larger embedding calls and inserts are faster and give one atomic commit, so there's no half-ingested document.

**Why the others are wrong:** no retries means transient failures become data loss; one worker kills throughput and still doesn't prevent redelivery.
"""),

    single("2", "Embedding jobs vary from 2 s to 10 min. Workers sit idle while one worker holds a backlog. Which Celery setting most directly helps?",
        ["*`worker_prefetch_multiplier = 1` (with `acks_late`), so each worker reserves only one task at a time and long tasks don't hold others hostage.",
         "`task_always_eager = True`.",
         "Raise `worker_prefetch_multiplier` to 50.",
         "Use a bigger Redis instance."],
        """
**Prefetching** lets a worker reserve several messages ahead (by default 4 per process). With mixed task lengths, a worker can sit on short tasks while it runs a 10-minute one. A multiplier of 1 spreads work fairly. Also consider **separate queues** for short and long tasks, each with its own workers.

**Why the others are wrong:** eager mode runs tasks inline (for tests only); higher prefetch makes it worse; Redis size isn't the bottleneck.
"""),

    # 3 ─ PostgreSQL & multi-tenancy
    match("3", "Match each multi-tenancy model to its main trade-off.",
        [("Database per tenant", "Strongest isolation and easy per-tenant backup or deletion, but most operational overhead"),
         ("Schema per tenant", "Good isolation inside one database, but migrations must run for every schema"),
         ("Shared tables with tenant_id + row-level security", "Cheapest to run at scale, but isolation depends on getting every policy and connection setting right"),
         ("Separate vector index per tenant", "Avoids filtered-ANN recall problems and cross-tenant leaks, but more indexes to manage")],
        """
**There's no single right answer; it depends on the client.** Regulated clients (banks, government) often require or prefer database-per-tenant or even a deployment per tenant. SaaS with many small tenants usually uses shared tables + RLS. A senior answer names the trade-off and how you'd **test** isolation (automated "tenant A must never see tenant B" tests).
""", extra=["Single shared table without tenant_id"]),

    single("3", "You enabled row-level security, but the API still sees every tenant's documents. Why?" + RLS_CODE,
        ["*Table owners (and superusers or BYPASSRLS roles) bypass RLS by default. Connect as a separate non-owner role, or use `ALTER TABLE documents FORCE ROW LEVEL SECURITY`.",
         "RLS policies only apply to `INSERT`, not `SELECT`.",
         "`current_setting` can't be used inside a policy.",
         "RLS needs a restart of PostgreSQL to take effect."],
        """
**In PostgreSQL, RLS doesn't apply to the table owner unless you `FORCE` it**, and never to superusers or roles with `BYPASSRLS`. The usual setup: migrations run as the owner; the app connects as a limited role; each request sets `SET LOCAL app.tenant_id = '…'` inside its transaction (important with connection pooling, so a reused connection can't leak the last tenant's ID).

**Why the others are wrong:** a `USING` policy applies to SELECT (and to UPDATE/DELETE row visibility); `current_setting` is the standard pattern; policies take effect immediately.
""", links=[("PostgreSQL: Row Security Policies", "https://www.postgresql.org/docs/current/ddl-rowsecurity.html")]),

    # 4 ─ Containers & deployment
    multi("4", "Which THREE Dockerfile practices matter most for an AI API image?",
        ["*Multi-stage build on a slim base image, so build tools and caches don't ship to production.",
         "*Copy and install requirements before copying the source code, so dependency layers are cached between builds.",
         "*Run as a non-root user and pass secrets at runtime (environment variables or a secret store), never baked into the image.",
         "Download model weights at container start from a public URL on every restart.",
         "Use the `latest` tag for base images so you always get updates."],
        """
- **Multi-stage + slim:** smaller images pull faster and have fewer vulnerabilities.
- **Layer order:** dependencies change rarely, code changes often. Put the slow, stable layers first.
- **Non-root + runtime secrets:** limits the damage if the container is compromised; secrets in images leak through registries.

**Why the others are wrong:** downloading weights on every start is slow and fragile (bake them into the image, or mount a volume or cache); `latest` makes builds non-reproducible, so pin versions or digests.
"""),

    match("4", "Match each Kubernetes probe to its purpose in an LLM serving pod that takes 3 minutes to load model weights.",
        [("Startup probe", "Gives the pod time to load weights before other probes start counting failures"),
         ("Readiness probe", "Removes the pod from the Service's endpoints while it can't serve, without restarting it"),
         ("Liveness probe", "Restarts the container when it's stuck or deadlocked")],
        """
**Common mistake:** only a liveness probe with a short timeout, so Kubernetes kills the pod every 30 s while it's still loading 30 GB of weights, and it never becomes healthy.

- **Startup probe** with a long failure threshold covers the load time.
- **Readiness** should check the model can actually serve (a tiny generation, or the server's health endpoint).
- **Liveness** should be cheap and only fail on real hangs.
""", extra=["Horizontal Pod Autoscaler"]),

    # 5 ─ Testing & CI/CD
    yesno("5", "Answer Yes or No for each statement about testing LLM applications.",
        [("Unit tests should mock the LLM client at its boundary so tool code, parsing and routing are tested fast and deterministically.", True),
         ("High line coverage proves the tests would catch regressions.", False),
         ("Mutation testing deliberately changes the code (for example flips a condition) and checks that some test fails.", True),
         ("Evaluation runs against real models belong in a separate, slower CI stage than unit tests.", True)],
        """
- **Mock at the boundary:** unit tests shouldn't call real models (slow, costly, non-deterministic). Test what *your* code does with model outputs, including malformed ones.
- **Coverage ≠ strength:** a test can execute a line without asserting anything about it.
- **Mutation testing** (for example `mutmut` for Python) measures whether tests actually detect faults: surviving mutants show weak tests.
- **Separate stages:** fast unit tests on every push; model-based evaluation on PRs that touch prompts, models or retrieval, or nightly.
""", links=[("mutmut", "https://github.com/boxed/mutmut")]),

    open_q("5", "\"Describe the CI/CD pipeline you'd set up for the AI division's services.\"",
        """
**Model answer**

**On every push / PR**
1. Lint, format and type checks (ruff, mypy).
2. Unit tests with mocked model clients; contract tests for tool schemas.
3. Build the Docker image; scan dependencies and the image for vulnerabilities; scan for secrets.

**On PRs that change prompts, models, tools or retrieval**
4. Run the **evaluation suite** against real model deployments (cached where possible); post a metrics diff on the PR; **fail if a gate drops** (quality, safety = 0 unsafe, p95 latency, cost).

**Deploy**
5. Push to a registry with an immutable tag (git SHA).
6. Promote **dev → staging → prod** (with environment approvals), using the same image everywhere and config from environment-specific settings and secret stores.
7. Smoke tests after deploy; canary or blue-green for risky changes; one-click rollback to the previous image.
8. For on-prem clients: a signed release bundle (images + Helm chart or Compose file + docs) and an offline install path.

**Versioning:** prompts and evaluation sets live in git; every trace records the image, prompt and model versions.
"""),

    # 6 ─ Serving open-weight models
    match("6", "Match each LLM-serving technique to what it does.",
        [("PagedAttention (vLLM)", "Stores the KV cache in fixed-size blocks, cutting memory waste so more requests fit"),
         ("Continuous batching", "Adds and removes requests from the running batch at each decoding step"),
         ("Weight-only 4-bit quantization (AWQ / GPTQ)", "Shrinks weights about 4× vs FP16 with a small accuracy loss"),
         ("Speculative decoding", "A small draft model proposes tokens and the big model verifies several at once"),
         ("Tensor parallelism", "Splits each layer's matrices across several GPUs so a big model fits and runs faster")],
        """
These are the levers for self-hosting:

- **vLLM's PagedAttention** treats the KV cache like virtual memory pages, so fragmentation stops wasting GPU memory. Together with **continuous batching**, that's where most of vLLM's throughput comes from.
- **Quantization:** AWQ and GPTQ (4-bit weights), FP8 on newer GPUs. Always re-run your evaluation, especially for Arabic and structured output, because quality loss isn't uniform.
- **Speculative decoding** speeds up generation without changing the output distribution, when the verification is exact.
- **Tensor parallelism** for models that don't fit on one GPU.
""", extra=["Raising the temperature"], links=[("PagedAttention / vLLM paper", "https://arxiv.org/abs/2309.06180"), ("Speculative decoding", "https://arxiv.org/abs/2211.17192")]),

    single("6", "Roughly how much GPU memory do the *weights* of a 70B-parameter model need in FP16, and in 4-bit?",
        ["*About 140 GB in FP16 (2 bytes per parameter) and about 35–40 GB in 4-bit, before the KV cache and runtime overhead.",
         "About 70 GB in FP16 and 7 GB in 4-bit.",
         "About 280 GB in FP16 and 140 GB in 4-bit.",
         "The same in both, because quantization only speeds up compute."],
        r"""
**Rule of thumb:** \(M\approx P\times b\) (parameters × bytes per parameter).
- FP16/BF16: \(70\times10^{9}\times2\ \text{B}\approx140\ \text{GB}\) → at least two 80 GB GPUs.
- 4-bit: \(70\times10^{9}\times0.5\ \text{B}\approx35\ \text{GB}\), plus scales and other overhead → fits on one 80 GB GPU (or two 48 GB GPUs) **with room for the KV cache**.

Then add the **KV cache** (grows with context length × concurrent requests) and the runtime overhead. In an interview, show the arithmetic, then say you'd confirm with a load test.
"""),

    multi("6", "A client wants to self-host an open model for an Arabic customer-support agent. Which THREE metrics should your load test report?",
        ["*Time to first token (TTFT) at p50 and p95.",
         "*Inter-token latency (time per output token) and total throughput (tokens per second) at the target concurrency.",
         "*Task quality on the client's Arabic evaluation set for the exact model and quantization being deployed.",
         "The model's score on English trivia leaderboards.",
         "GPU temperature."],
        """
**Serving performance:** TTFT drives perceived responsiveness (and for voice, turn-taking); inter-token latency drives reading or speaking speed; throughput at target concurrency drives how many GPUs you need (cost). Test with realistic prompt and output lengths, because long RAG prompts change everything.

**Quality:** benchmark the *deployed configuration* on the client's own tasks. Leaderboards in English say little about Gulf-dialect support conversations.

**Why the others are wrong:** generic leaderboards aren't your workload; GPU temperature is an ops metric, not an acceptance criterion.
"""),
]
