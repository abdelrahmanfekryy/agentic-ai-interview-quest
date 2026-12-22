EXAMPLES = {
"handles only a few requests at a time": r"""
Fixed endpoint with async clients created once:

```python
from contextlib import asynccontextmanager
import httpx
from openai import AsyncOpenAI

@asynccontextmanager
async def lifespan(app):
    app.state.http = httpx.AsyncClient(timeout=5)
    app.state.llm = AsyncOpenAI(timeout=20)
    yield
    await app.state.http.aclose()

app = FastAPI(lifespan=lifespan)

@app.post("/ask")
async def ask(q: Question, request: Request):
    docs = (await request.app.state.http.post(SEARCH_URL, json={"q": q.text})).json()
    r = await request.app.state.llm.chat.completions.create(model=M, messages=build(q.text, docs))
    return {"answer": r.choices[0].message.content}
```

In a load test with 50 concurrent users on one worker, the blocking version handles requests one at a time (about 4.3 s each); the async version overlaps the waits, so throughput is limited by the model API instead of the event loop.
""",

"FastAPI and Pydantic in an AI service": r"""
```python
@app.post("/feedback")
async def feedback(fb: Feedback, background: BackgroundTasks):
    background.add_task(metrics.increment, "feedback", fb.rating)   # tiny, OK to lose on a crash
    return {"ok": True}

@app.post("/documents/{doc_id}/ingest", status_code=202)
async def ingest(doc_id: str):
    job = ingest_task.delay(doc_id)          # Celery: survives restarts, retries, can be monitored
    return {"job_id": job.id}
```

A 20-minute ingestion run inside `BackgroundTasks` disappears halfway through the next deploy. The same job in a queue gets picked up again by another worker.
""",

"runs twice for the same document": r"""
```python
@celery.task(bind=True, acks_late=True, max_retries=3, autoretry_for=(TransientError,), retry_backoff=True)
def ingest(self, doc_id):
    chunks = parse_and_chunk(doc_id)
    vectors = embed_batch([c.text for c in chunks])                 # 1 call per batch, not per chunk
    rows = [(doc_id, i, c.text, v) for i, (c, v) in enumerate(zip(chunks, vectors))]
    with db.transaction():
        db.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
        db.executemany("INSERT INTO chunks (doc_id, chunk_no, text, embedding) VALUES (%s,%s,%s,%s)", rows)
```

Running it twice now leaves the same rows as running it once. A unique constraint on `(doc_id, chunk_no)` makes any duplication bug fail loudly instead of silently.
""",

"Embedding jobs vary from 2 s to 10 min": r"""
```python
celery.conf.update(
    worker_prefetch_multiplier=1,     # reserve one task at a time
    task_acks_late=True,
    task_routes={"tasks.embed_large_doc": {"queue": "long"},
                 "tasks.embed_chunk_batch": {"queue": "short"}},
)
```

```bash
celery -A app worker -Q short --concurrency=8
celery -A app worker -Q long  --concurrency=2
```

Now a 10-minute PDF can't hold 3 quick jobs hostage behind it, and the short queue stays fast.
""",

"Match each multi-tenancy model": r"""
Three real client types and a sensible choice for each:

| Client | Choice | Why |
|---|---|---|
| A central bank (regulator audit, on-prem) | **Separate deployment + database** | Strongest isolation, easy to prove and to delete |
| 6 retail brands on one SaaS assistant | **Database per tenant** (or schema per tenant) | Clean isolation, per-brand backup and restore, manageable count |
| 2,000 small clinics | **Shared tables + RLS**, tenant_id on every row | Cheap at scale; automated cross-tenant tests in CI |

Whatever you choose, the vector index must follow the same boundary, or retrieval becomes the leak.
""",

"enabled row-level security": r"""
```sql
-- migrations run as the owner role
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;           -- applies to the owner too
CREATE POLICY tenant_isolation ON documents
  USING (tenant_id = current_setting('app.tenant_id')::uuid);

CREATE ROLE app_user LOGIN;                               -- the API connects as this role
GRANT SELECT, INSERT, UPDATE, DELETE ON documents TO app_user;
```

Per request, inside the transaction:

```python
async with pool.acquire() as conn, conn.transaction():
    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)   # true = local to this transaction
    rows = await conn.fetch("SELECT * FROM documents")      # only this tenant's rows
```
""",

"Dockerfile practices": r"""
```dockerfile
# ---- build stage
FROM python:3.12-slim AS build
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt   # cached unless requirements change

# ---- runtime stage
FROM python:3.12-slim
RUN useradd --create-home appuser
WORKDIR /app
COPY --from=build /install /usr/local
COPY src/ ./src/
USER appuser
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Secrets arrive at runtime (`docker run -e AZURE_OPENAI_API_KEY=…` or a mounted secret), never via `ENV` in the Dockerfile. Pin the base image by version or digest for reproducible builds.
""",

"Kubernetes probe": r"""
```yaml
containers:
- name: vllm
  image: vllm/vllm-openai:v0.x          # pin a real version
  resources: {limits: {nvidia.com/gpu: 1}}
  startupProbe:                          # up to 10 min to load weights
    httpGet: {path: /health, port: 8000}
    periodSeconds: 10
    failureThreshold: 60
  readinessProbe:                        # stop sending traffic if it can't serve
    httpGet: {path: /health, port: 8000}
    periodSeconds: 5
  livenessProbe:                         # restart only if truly stuck
    httpGet: {path: /health, port: 8000}
    periodSeconds: 20
    failureThreshold: 3
```

Without the startup probe, the liveness probe would kill the pod around 60 seconds into a 3-minute weight load, every time.
""",

"testing LLM applications": r"""
**Mocking the model at the boundary:**

```python
def test_bad_json_from_model_is_handled(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: '{"category": "hardwre"')   # broken JSON + typo
    result = triage("my screen flickers")
    assert result.category == "unknown" and result.needs_human
```

**Mutation testing** shows weak tests:

```python
def needs_approval(risk: str) -> bool:
    return risk in ("medium", "high")
```

A tool like `mutmut` changes it to `risk in ("medium",)` or to `not in`. If your only test checks `needs_approval("high")`, the first mutant **survives**, revealing that nothing tests the "medium" case.
""",

"CI/CD pipeline you'd set up": r"""
A GitHub Actions sketch:

```yaml
on: pull_request
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -r requirements-dev.txt
      - run: ruff check . && mypy src
      - run: pytest -q tests/unit                       # mocked models, seconds
  eval:
    needs: test
    if: contains(github.event.pull_request.labels.*.name, 'ai-change')
    runs-on: ubuntu-latest
    environment: eval                                   # holds the model API key
    steps:
      - uses: actions/checkout@v4
      - run: python -m evals.run --suite it_support --gate evals/gates.yaml --report eval.md
      - run: gh pr comment ${{ github.event.number }} --body-file eval.md
        env: {GH_TOKEN: "${{ github.token }}"}
```

Deployment then promotes the **same image tag** (`registry/it-agent:3f2c1ab`) from dev to staging to prod.
""",

"Match each LLM-serving technique": r"""
Serving a quantized 7B model with vLLM's OpenAI-compatible server:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --quantization awq \
  --max-model-len 8192 \
  --enable-prefix-caching \
  --tensor-parallel-size 1
```

```python
client = OpenAI(base_url="http://gpu-node:8000/v1", api_key="local")
client.chat.completions.create(model="Qwen/Qwen2.5-7B-Instruct-AWQ", messages=msgs)
```

Your application code stays the same whether it talks to Azure OpenAI or the client's own GPU, which makes on-prem delivery much easier.
""",

"70B-parameter model": r"""
| Model | Precision | Bytes / param | Weights | Fits on |
|---|---|---|---|---|
| 7B | FP16 | 2 | ~14 GB | 1 × 24 GB GPU (little room for KV cache) |
| 7B | 4-bit | 0.5 | ~4 GB | 1 × 16 GB GPU |
| 70B | FP16 | 2 | **~140 GB** | 2 × 80 GB GPUs (tight) |
| 70B | 4-bit | 0.5 | **~35–40 GB** | 1 × 80 GB GPU, with ~35 GB left for KV cache |

Say it out loud in the interview: *"70 billion times 2 bytes is 140 GB, so FP16 needs at least two 80 GB cards before any KV cache. At 4-bit it's about 35 GB, so one H100 works with room for concurrent users."*
""",

"self-host an open model for an Arabic customer-support agent": r"""
A load-test summary for the client (illustrative numbers):

| Concurrency | TTFT p50 / p95 | Inter-token latency | Throughput | Arabic eval (correct) |
|---|---|---|---|---|
| 10 | 0.25 / 0.4 s | 22 ms | 430 tok/s | 86% |
| 50 | 0.6 / 1.3 s | 35 ms | 1,400 tok/s | 86% |
| 100 | 1.9 / 4.8 s ❌ | 58 ms | 1,700 tok/s | 86% |

**Conclusion:** one GPU meets the 1.5 s p95 target up to about 50 concurrent conversations; peak traffic is 120, so plan for 3 GPUs. Quality is the same at every load level, and it was measured on the **AWQ build that will actually be deployed**.
""",
}
