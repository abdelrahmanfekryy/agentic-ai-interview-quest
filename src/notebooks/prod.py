from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

C = []


def ch(level, title, practice, terms, md):
    C.append({"id": str(len(C) + 1), "level": level, "title": title, "practice": practice, "terms": terms, "md": md})


# ─────────────────────────────────────────────── 1 · Zero
ch(0, "What a web service is", [], {
    "web server": "A computer program that waits for requests from other programs and answers them.",
    "HTTP request": "A message sent over the web asking a server to do something, such as `POST /ask` with some data.",
    "API": "Application programming interface: the set of requests a server accepts and the answers it gives.",
    "endpoint": "One address in an API, such as `/ask` or `/documents/42`.",
    "JSON": "A simple text format for data: `{\"question\": \"Why is my laptop slow?\"}`.",
    "latency": "How long one request takes, from sending to receiving the answer.",
    "throughput": "How many requests the service finishes per second or per minute.",
    "retry": "Sending the same request again after it failed.",
}, r"""
#### 🪨 Caveman version
> A web service is a **shop counter**. Customers (other programs) hand over an order slip (a request), the shop does the work, and hands back a parcel (the response). **Latency** is how long one customer waits; **throughput** is how many customers the shop serves per hour.

#### How it really works
""" + flow(["Client program", "HTTP request\nPOST /ask\n{JSON}", "Server runs\nthe endpoint's code", "Calls other\nservices if needed", "Response\n200 OK {JSON}"],
           "One request, one response. An AI service is the same, with slow calls to AI services inside", kinds=[7, 1, 3, 2, 6]) + r"""
#### Compare: latency vs throughput
| | Latency | Throughput |
|---|---|---|
| Question it answers | how long does **one** request take? | how many requests **per minute**? |
| Users feel it as | waiting | the service falling over at busy times |
| Improved by | faster steps, sending partial answers early | doing many requests at once, more machines |

#### Numbers
Common answer codes: **200** OK · **400** your request is wrong · **401/403** not signed in / not allowed · **429** too many requests · **500/503** the server failed. Retry only 429 and 5xx: a 400 will fail again.

#### 🧠 Remember
- A service exposes endpoints; clients send HTTP requests with JSON and get responses.
- Latency = time per request; throughput = requests per minute. They're different problems.
- Status codes tell you whether a retry can help.
""")

# ─────────────────────────────────────────────── 2 · Basics
ch(1, "Waiting without blocking", ["1"], {
    "model": "A program that learned from examples instead of being written rule by rule.",
    "LLM": "Large Language Model: a model that writes text. Calling one over an API often takes seconds.",
    "blocking call": "A call that freezes the program until the answer comes back.",
    "event loop": "The part of an async program that switches between tasks whenever one is waiting.",
    "async/await": "Python keywords for writing code that waits without blocking: `await` hands control back to the event loop.",
    "FastAPI": "A popular Python library for building APIs with async support.",
    "Pydantic": "A Python library that describes data as classes and checks incoming data against them.",
    "Little's law": "Throughput = requests in flight ÷ time per request.",
}, r"""
#### 🪨 Caveman version
> One waiter serves many tables (that's the **event loop**). A bad waiter takes an order, then **stands at the kitchen door** until the dish is ready, so every other table waits (a **blocking call**). A good waiter hands in the order, serves other tables, and comes back when the dish is ready (**await**).

#### How it really works
""" + gantt([("Blocking · request 1", 0, 4, 5), ("Blocking · request 2", 4, 4, 5), ("Blocking · request 3", 8, 4, 5),
             ("Awaited · request 1", 0, 4, 6), ("Awaited · request 2", 0.1, 4, 6), ("Awaited · request 3", 0.2, 4, 6)], 12,
            "Three requests that each wait 4 s for an LLM. Blocking: the last one finishes at 12 s. Awaited: all done at ~4 s", unit=" s") + r"""
```python
class Question(BaseModel):          # Pydantic checks the input
    text: str

@app.post("/ask")                   # FastAPI endpoint
async def ask(q: Question):
    r = await llm.chat.completions.create(model=M, messages=[{"role": "user", "content": q.text}])
    return {"answer": r.choices[0].message.content}
```

#### Compare: where work should run
| Write it as | Runs on | Use for |
|---|---|---|
| `async def` + `await` an async client | the event loop | web calls, LLM APIs, async databases |
| plain `def` | FastAPI's thread pool | a library that can only block |
| a background job system (next chapter) | separate processes | long jobs, retries needed |

**The classic bug:** calling a blocking library (like `requests`) inside `async def`. It freezes the event loop, so every other request waits.

#### Numbers: Little's law
$$\text{throughput}=\frac{\text{requests in flight}}{\text{time per request}}\qquad\text{blocking: }\frac{1}{4.3\ \text{s}}\times60\approx14\ \tfrac{\text{req}}{\text{min}}\qquad\text{awaited, 50 in flight: }\frac{50}{4.3\ \text{s}}\times60\approx700\ \tfrac{\text{req}}{\text{min}}$$

#### 🧠 Remember
- Never make blocking calls inside `async def`; await async clients instead.
- Create clients once at startup and give every call a time limit.
- Little's law links waiting time, concurrency and throughput.
""")

# ─────────────────────────────────────────────── 3 · Basics
ch(1, "Work in the background", ["2"], {
    "queue": "A waiting line of jobs stored outside your web server, so they survive restarts.",
    "broker": "The service that holds the queue, such as Redis or RabbitMQ.",
    "worker process": "A separate process that takes jobs from the queue and runs them.",
    "Celery": "A popular Python library for queues and workers.",
    "at-least-once delivery": "The queue promises every job runs, but some jobs may run twice (for example after a crash).",
    "acknowledgment": "The worker telling the broker \"done, remove this job\". *Late* acknowledgment means only after the job succeeds.",
    "idempotent": "Safe to run twice: the second run leaves the same result.",
    "dead-letter queue": "A side queue for jobs that keep failing, so they can be inspected without blocking the rest.",
    "prefetch": "How many jobs a worker grabs in advance from the queue.",
    "transaction": "A group of database changes that either all happen or none do.",
}, r"""
#### 🪨 Caveman version
> Orders are pinned on a **board** (the queue). Cooks (**workers**) take one at a time. If a cook faints mid-dish, the order goes **back on the board** and another cook makes it, so every dish must be **safe to cook twice** (idempotent).

#### How it really works
""" + flow(["Endpoint puts\na job in the queue", "Broker\n(Redis / RabbitMQ)", "Worker runs it\n(late acknowledgment)", "Database:\nreplace old rows\nin one transaction", "Failed 3 times?\n→ dead-letter queue"],
           "At-least-once delivery: design every job so running it twice gives the same result", kinds=[1, 7, 3, 6, 5]) + r"""
```python
@celery.task(acks_late=True, autoretry_for=(TransientError,), retry_backoff=True, max_retries=3)
def ingest(doc_id):
    rows = build_rows(doc_id)
    with db.transaction():                                   # idempotent: replace, don't append
        db.execute("DELETE FROM doc_parts WHERE doc_id = %s", (doc_id,))
        db.executemany("INSERT INTO doc_parts VALUES (%s, %s, %s)", rows)
```

#### Compare: acknowledge early or late?
| | Early (default) | Late (`acks_late=True`) |
|---|---|---|
| Worker crashes mid-job | job **lost** | job **runs again** |
| Can a job run twice? | rarely | yes, so it must be idempotent |
| Use for | cheap, losable jobs | anything important |

#### Numbers: the prefetch trap
""" + gantt([("Worker A · 10-minute PDF", 0, 600, 5), ("Worker A · 4 grabbed jobs wait", 600, 8, 4), ("Worker B · idle", 0, 600, 7)], 620,
            "With the default prefetch (4 per process) small jobs sit behind a long one while worker B is idle. Prefetch 1 + separate long/short queues fixes it", unit=" s") + r"""
#### 🧠 Remember
- Queues deliver at least once: make every job idempotent.
- Late acknowledgment for important jobs; a dead-letter queue for jobs that always fail.
- Separate long and short jobs; prefetch 1 for long ones.
""")

# ─────────────────────────────────────────────── 4 · Builder
ch(2, "Databases and many customers", ["3"], {
    "PostgreSQL": "A widely used open-source relational database.",
    "tenant": "One customer organization whose data must stay separate from other customers' data.",
    "multi-tenancy": "One system serving many tenants at once.",
    "schema": "A named group of tables inside one database.",
    "row-level security": "A PostgreSQL feature that filters which rows each database user can see, using a policy.",
    "connection pool": "A set of open database connections reused across requests (so one may still carry the last request's settings).",
}, r"""
#### 🪨 Caveman version
> Tenants are families living in one building:
> - **Database per tenant** = separate **houses**: strongest walls, most upkeep.
> - **Schema per tenant** = separate **flats** in one building.
> - **Shared tables + row-level security** = one big **dorm** where every item has a name tag and a **guard** checks tags. Cheapest, but if the guard sleeps, everyone sees everything.

#### How it really works
""" + grid(["Database per tenant", "Schema per tenant", "Shared + RLS"], ["Separation", "Cost at 2,000 tenants", "Changes to structure", "Remove a tenant"],
           [["strongest", "high", "× 2,000 databases", "drop the database"], ["good", "medium", "× 2,000 schemas", "drop the schema"], ["by policy", "lowest", "once", "DELETE … WHERE"]],
           "Regulated clients often need separate databases (or deployments); thousands of small tenants suit shared tables + row-level security",
           kinds=[[6, 5, 5, 6], [4, 4, 5, 6], [4, 6, 6, 4]], cell_w=140, label_w=150) + r"""
```sql
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;              -- applies to the table owner too
CREATE POLICY tenant_isolation ON documents
  USING (tenant_id = current_setting('app.tenant_id')::uuid);
-- per request, inside the transaction:
SELECT set_config('app.tenant_id', $1, true);                -- true = only for this transaction
```

#### Compare: the row-level security traps
| Trap | Effect | Fix |
|---|---|---|
| App connects as the table's owner | policy ignored | a separate app role, or `FORCE ROW LEVEL SECURITY` |
| Superuser or `BYPASSRLS` role | policy ignored | never use them for the app |
| Tenant set without `true` on a connection pool | the next request sees the last tenant | set it per transaction |

#### Numbers
Shared tables with 2,000 tenants: **1** structure change to run. Database per tenant: the same change **2,000 times**, so you need tooling, retries and reports for partial failures.

#### 🧠 Remember
- Choose the tenancy model per client and say what you gain and lose, out loud.
- Row-level security: non-owner role (or FORCE), tenant set per transaction.
- Automated tests: "tenant A never sees tenant B", in every query path.
""")

# ─────────────────────────────────────────────── 5 · Builder
ch(2, "Containers", ["4"], {
    "container": "A running, sealed package of a program plus everything it needs, so it runs the same on any machine.",
    "container image": "The saved template a container starts from.",
    "Dockerfile": "The recipe file that builds an image, step by step.",
    "image layer": "Each step of a Dockerfile saves a layer; unchanged layers are reused (cached) in the next build.",
    "registry": "A storage service for images, from which servers download them.",
    "app secret": "A password or key the program needs. It must be given to the container when it starts, never baked into the image.",
}, r"""
#### 🪨 Caveman version
> A container is a **lunchbox** with everything inside, so the food tastes the same on any table: your laptop, the cloud, or the client's own data center.

#### How it really works
""" + stack([("Layer 4: your code (changes every commit, rebuilt in seconds)", 6), ("Layer 3: Python packages (reused unless requirements.txt changes)", 2),
             ("Layer 2: a normal (non-administrator) user", 1), ("Layer 1: a small base image, with a fixed version", 7)],
            "Order layers from rarely-changing (bottom) to often-changing (top), so builds reuse the cache", title="A good image") + r"""
```dockerfile
FROM python:3.12-slim AS build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim
RUN useradd --create-home app
COPY --from=build /install /usr/local
COPY src/ ./src/
USER app
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0"]
```

#### Compare
| Practice | Why |
|---|---|
| Two build stages | compilers and build software don't ship to production |
| Copy the package list before the code | package layer reused between builds |
| Run as a normal user | less damage if the container is broken into |
| Secrets at start time | images get copied to registries and laptops |
| Fixed base version | the same build every time |

#### Numbers (illustrative)
| Image | Size | Download at 100 MB/s |
|---|---|---|
| One stage, full Python image with compilers included | ~1.9 GB | ~19 s |
| Two stages, small base | ~450 MB | ~4.5 s |

#### 🧠 Remember
- Build once, run the same image everywhere.
- Small, layered, fixed versions, normal user.
- Secrets arrive when the container starts, never inside the image.
""")

# ─────────────────────────────────────────────── 6 · Builder
ch(2, "Running containers with Kubernetes", ["4"], {
    "Kubernetes": "A system that runs many containers across many servers, restarts failed ones and spreads traffic.",
    "pod": "Kubernetes' smallest unit: one or more containers running together.",
    "health probe": "A regular health check Kubernetes runs on a pod: *startup* (finished loading?), *readiness* (can take traffic?), *liveness* (still alive?).",
    "autoscaling": "Adding or removing pods automatically as load changes.",
    "GPU": "Graphics processing unit: the chip that runs AI models fast; pods ask for one with `nvidia.com/gpu: 1`.",
}, r"""
#### 🪨 Caveman version
> Kubernetes is the **cafeteria manager**: it sets out lunchboxes (pods), checks they're OK, stops sending customers to a box that isn't ready, and replaces boxes that go bad.

#### How it really works
""" + gantt([("Container starts", 0, 5, 7), ("Loading the model", 5, 180, 4), ("Startup probe allows up to 600 s", 0, 600, 1), ("Readiness OK: receives traffic", 185, 415, 6)], 600,
            "A model server needs 3 minutes to load. Without a startup probe, the liveness probe would kill it after ~60 s, forever", unit=" s") + r"""
#### Compare: the three probes
| Probe | When it fails, Kubernetes… | Check |
|---|---|---|
| Startup | waits, up to its limit | loaded yet? |
| Readiness | stops sending traffic, doesn't restart | can it answer right now? |
| Liveness | restarts the container | is it stuck? (a cheap check) |

```yaml
startupProbe:   {httpGet: {path: /health, port: 8000}, periodSeconds: 10, failureThreshold: 60}
readinessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 5}
livenessProbe:  {httpGet: {path: /health, port: 8000}, periodSeconds: 20, failureThreshold: 3}
```

#### Numbers
Liveness every 20 s × 3 failures = killed after **60 s**. The model needs **180 s** to load. A startup probe of 10 s × 60 = **600 s** covers it.

#### 🧠 Remember
- Startup probe for slow starts; readiness ≠ liveness.
- Autoscaling on queue length or in-flight requests suits AI services better than CPU use.
- Same image from development to production.
""")

# ─────────────────────────────────────────────── 7 · Pro
ch(3, "Testing and shipping", ["5"], {
    "unit test": "A small automatic test of one piece of code, run in seconds.",
    "mock": "A fake stand-in for something slow or external (like the LLM), so tests are fast and repeatable.",
    "code coverage": "The share of code lines that ran during the tests.",
    "mutation testing": "Deliberately breaking the code in small ways and checking that some test fails each time.",
    "CI": "Continuous integration: automatic checks on every proposed change before it's merged.",
    "CD": "Continuous delivery: automatically releasing a checked change through test environments to production.",
    "prompt": "The instructions and text sent to an LLM.",
    "evaluation": "Running the AI on a fixed set of test questions and scoring the answers, to catch quality drops.",
    "load test": "Sending realistic traffic at increasing levels to measure speed and find the breaking point.",
    "canary": "Releasing to a small share of users first and watching before releasing to everyone.",
}, r"""
#### 🪨 Caveman version
> Tests are **traps for bugs**. Code coverage tells you where traps were **placed**; mutation testing **releases fake bugs** to see if the traps actually **catch** them. For AI, unit tests check *your* code with a fake LLM (a mock); evaluations check the *LLM's* behavior, more slowly, before release.

#### How it really works
""" + flow(["Style + type checks", "Unit tests\n(LLM mocked)", "Build + scan\nthe image", "Evaluation\n(real LLM, if AI\nbehavior changed)", "Release: test →\nstaging → production", "Canary,\nwatch, roll back\nif needed"],
           "CI checks every change; CD releases it step by step", kinds=[7, 6, 1, 3, 2, 4]) + r"""
""" + versus("Code coverage 95%", ["every line ran during tests", "but tests may assert nothing", "a flipped if can still pass", "shows where tests ran"],
             "Mutation score 85%", ["34 of 40 fake bugs were caught", "6 survived → 6 weak spots", "e.g. nobody tests \"medium\" risk", "shows whether tests catch bugs"],
             "Use both: coverage finds untested code, mutation testing finds tests that check nothing", lk=4, rk=6) + r"""
$$\text{mutation score}=\frac{\text{caught mutants}}{\text{all mutants}}=\frac{34}{40}=85\%$$

#### Compare: what to test where
| What | How | When |
|---|---|---|
| Your code's logic, permissions, input handling | unit tests with the LLM mocked (including broken answers) | every change |
| AI behavior (prompts, models, search) | evaluation with pass marks | changes that touch AI behavior |
| Speed under load | load test | before release |

#### 🧠 Remember
- Mock the LLM in unit tests and feed it broken answers on purpose.
- Coverage ≠ strength; mutation testing measures strength.
- Release the same image through every environment, with a canary and a quick way back.
""")

# ─────────────────────────────────────────────── 8 · Hero
ch(4, "Running open models on your own GPUs", ["6"], {
    "open-weight model": "A model whose weights you can download and run on your own GPUs.",
    "model weights": "The learned numbers inside a model (billions of them). They must fit in GPU memory.",
    "FP16": "A 16-bit (2-byte) number format, the usual way to store weights.",
    "quantization": "Storing weights with fewer bits (8 or 4 instead of 16) to save memory, with a small drop in quality.",
    "token": "A small piece of text. Models read and write tokens one at a time.",
    "KV cache": "Memory where the model keeps working data for every token of every conversation it's serving.",
    "continuous batching": "Serving many conversations together, letting new ones join between steps instead of waiting for a batch to finish.",
    "PagedAttention": "Storing the KV cache in fixed-size blocks, like pages, so no memory is wasted.",
    "vLLM": "A popular open-source server for running models fast, using continuous batching and PagedAttention.",
    "TTFT": "Time to first token: how long until the first word of the answer appears.",
    "tensor parallelism": "Splitting each layer of a model across several GPUs so a big model fits and runs faster.",
}, r"""
#### 🪨 Caveman version
> The GPU is a **kitchen**. The model's weights are a giant **cookbook** that takes fixed shelf space. Each conversation needs **counter space** (the KV cache) that grows as it gets longer. vLLM packs counter space tightly (**PagedAttention**) and lets new customers start between steps (**continuous batching**).

#### How it really works
$$M_{\text{weights}}=P\times b\qquad\text{(number of weights × bytes per weight)}$$
""" + bars([("70B weights, FP16 (2 bytes)", 140, 5, "140 GB"), ("70B weights, 8-bit", 70, 4, "70 GB"), ("70B weights, 4-bit", 35, 6, "~35 GB"), ("8B weights, FP16", 16, 1, "16 GB")],
           "Quantization shrinks weights; then the KV cache needs room too") + r"""
#### Numbers: how many conversations fit on one 80 GB GPU? (Llama 3 70B, 4-bit)
$$\text{KV per token}=2\times\underbrace{80}_{\text{layers}}\times\underbrace{8}_{\text{KV heads}}\times\underbrace{128}_{\text{per head}}\times\underbrace{2}_{\text{bytes}}=327{,}680\ \text{B}=320\ \text{KiB}$$

$$\text{room for KV}\approx80-\underbrace{35}_{\text{weights}}-\underbrace{10}_{\text{overhead}}=35\ \text{GB}\qquad\frac{35\ \text{GiB}}{320\ \text{KiB}}\approx114{,}688\ \text{tokens}$$
""" + bars([("4,000-token conversations", 28, 6, "≈ 28 at once"), ("8,000-token conversations", 14, 4, "≈ 14"), ("16,000-token conversations", 7, 5, "≈ 7")],
           "Longer prompts cut how many people one GPU can serve. Confirm with a load test") + r"""
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq --max-model-len 8192 --enable-prefix-caching
```

#### Compare: serving techniques
| Technique | Gain |
|---|---|
| PagedAttention | more conversations per GPU |
| Continuous batching | high throughput, little waiting |
| Quantization (4-bit) | fits on fewer GPUs; re-check quality |
| Tensor parallelism | runs models too big for one GPU |
| Speculative decoding (a small model drafts, the big one checks) | faster writing, same output |

**What a load test should report:** TTFT at p50 and p95, time between tokens, throughput at your target number of users, and quality on the client's own (Arabic) test questions for the **exact** model and quantization you'll deploy.

#### 🧠 Remember
- Weights: count × bytes. KV cache: tokens × conversations.
- vLLM = continuous batching + PagedAttention + an OpenAI-style API.
- Quantize to fit, then re-test quality.
""")

NOTEBOOK = {
    "intro": """
Start here even if you've only written scripts. The chapters build up a production service step by step: answering requests, waiting efficiently, background jobs, storing data for many customers, packaging, running at scale, testing and shipping safely, and finally running AI on your own hardware. New words are explained in a box at the top of the chapter where they first appear.
""",
    "chapters": C,
}
