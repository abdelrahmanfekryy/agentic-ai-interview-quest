from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

HOW = """
**How to answer any design question (5 minutes):** 1) restate the goal and constraints, 2) draw the flow, 3) name the tools and their permissions, 4) safety controls, 5) how you measure success, 6) how you roll it out.
"""

S1 = HOW + """
#### 🪨 Caveman version
> A **robot helpdesk** that can read your laptop's health monitor, look things up in the help book, and press only the **safe buttons** by itself. For bigger buttons, it asks you or an IT person first, and it writes everything in a logbook.

#### The architecture
""" + hub("Orchestrator\n(LangGraph + policy)", ["Teams bot\n(user + identity)", "Telemetry\n(read-only)", "KB search\n(hybrid + citations)", "Remote actions\n(allow-listed)", "ITSM tickets\n(create / update)", "Audit log\n+ traces"],
          "Every tool runs with the user's identity; every action passes the policy check first", kinds=[7, 1, 2, 4, 6, 3], h=340) + """
#### Compare: key decisions and why
| Decision | Choice | Why |
|---|---|---|
| Who can the agent act on? | Only the requester's own device | Limits damage from mistakes and injection |
| Which fixes run automatically? | Low-risk, allow-listed, after user confirms | Speed where it's safe |
| Where is data processed? | In-country model deployment (or self-hosted) | Residency requirement |
| How does it start? | Shadow mode, top 3 categories | Measure before it acts |

#### Numbers: the business case
- 13,000 L1 tickets a month; the top 3 categories are 22% = **2,860 tickets**
- If 45% are auto-resolved → **1,287 tickets** × 22 min saved = **≈ 470 hours a month** (about 3 full-time people)
- AI cost at ~$0.05 per conversation × 2,860 ≈ **$143 a month**, plus hosting and engineering
- Gate: **unsafe actions = 0**, and repeat contacts not higher than before

#### 🧠 Remember
- Read-only diagnosis, allow-listed actions, policy before every call, approval for risk.
- Start in shadow mode on the highest-volume categories.
- Sell it with hours saved and MTTR, gated by safety.
"""

S2 = HOW + """
#### 🪨 Caveman version
> A librarian robot **living inside the bank's building** (nothing leaves the data center). It speaks Arabic and English, checks your **badge** before opening any book, and always points to the page it read.

#### The query path
""" + flow(["Employee asks\n(Arabic dialect)", "SSO → AD groups", "Normalize +\nrewrite query", "Hybrid search\nfiltered by ACL", "Rerank → top 5", "Self-hosted LLM\n(vLLM) answers\nwith citations"],
           "Everything in the bank's data center: embeddings, indexes, the LLM, logs", kinds=[7, 4, 1, 2, 3, 6]) + """
#### Compare: the on-prem stack
| Layer | Option | Note |
|---|---|---|
| Parsing / OCR | Layout-aware parser + Arabic OCR | Scans and tables are where quality is lost |
| Embeddings | Multilingual open model (e.g. BGE-M3, multilingual-e5) | Cross-lingual Arabic ↔ English |
| Keyword search | Elasticsearch/OpenSearch with `arabic` analyzer | Exact terms, codes |
| Vector store | pgvector or a vector DB | Filter by ACL groups |
| LLM | Open-weight model chosen by **evaluation on the bank's questions** | Check the license |
| Serving | vLLM on the bank's GPUs | OpenAI-compatible API |

#### Numbers: sizing the GPUs
- Load test: one GPU serves **40 concurrent conversations** within the target (p95 first token < 1.5 s)
- Peak: **150** concurrent conversations → 150 ÷ 40 = 3.75 → **4 GPUs**, plus **1 spare** for failover = **5**
- If the evaluation shows a smaller model is good enough (say 32B instead of 70B), it may fit **twice** the conversations per GPU → re-run the test

#### 🧠 Remember
- Permissions at retrieval, from AD groups; test that in CI.
- Choose the model with the client's Arabic evaluation set, not leaderboards.
- Size hardware from a load test, with a spare for failover.
"""

S3 = HOW + """
#### 🪨 Caveman version
> A phone agent must answer **about as fast as a person** (around a second), **stop talking when you interrupt**, and **repeat back** important numbers before acting. Every stage must start working before the previous one has finished.

#### The latency budget
""" + gantt([("Naive · wait for silence", 0, 1000, 5), ("Naive · speech-to-text", 1000, 600, 5), ("Naive · LLM full reply", 1600, 1500, 5), ("Naive · TTS full reply", 3100, 800, 5),
             ("Streaming · turn detection", 0, 400, 6), ("Streaming · STT final words", 400, 150, 6), ("Streaming · LLM first sentence", 550, 350, 6), ("Streaming · TTS first audio", 900, 150, 6)], 4000,
            "Naive: the caller hears something after ≈ 3.9 s. Streaming end to end: ≈ 1.05 s", marks=[(1050, "first audio")]) + """
#### Compare: voice-specific problems
| Problem | Fix |
|---|---|
| Caller interrupts | Stop TTS within ~100 ms, cancel generation, save only what was actually spoken |
| Misheard numbers/codes | Repeat back and confirm; deterministic parsing; vocabulary hints |
| Arabic/English switching | Per-turn language detection; matching STT and TTS voices |
| Markdown, URLs, codes in replies | Strip before TTS; send them by SMS or show them on screen |
| Tool call takes 2 s | Say a short filler ("let me check"), run lookups in parallel |
| Plan change | Explicit spoken confirmation + audit entry |

#### Numbers
A 1-second target leaves roughly: ~400 ms to detect the end of the turn, ~150 ms for the last words to be transcribed, ~350 ms for the model's first sentence, ~150 ms for the first audio. A large model taking 1.5 s to start, or waiting for a full silence of 1 s, blows the budget by itself.

#### 🧠 Remember
- Stream everything: STT → LLM → TTS, sentence by sentence.
- Handle barge-in properly, including the conversation history.
- Confirm before actions; hand over to a human with a summary.
"""

S4 = HOW + """
#### 🪨 Caveman version
> A robot clerk reads scanned papers and types the fields into the database. Where it's sure and the **numbers cross-check** (amount in figures = amount in words), it types them directly. Where it's unsure, it puts the paper in a **human tray**, with the hard part already highlighted.

#### The pipeline
""" + flow(["Scan intake", "Classify type\n(cheque, contract,\nID, form)", "OCR / vision model\n(Arabic + English)", "Extract fields\n(typed schema)", "Validate +\nconfidence", "Auto → DB\nor → review queue"],
           "Every field carries a confidence and passes rule checks before it reaches the database", kinds=[7, 1, 3, 2, 4, 6]) + """
""" + funnel([("2,000 documents a day", 7), ("Auto-approved: 1,882 (94.1%)", 6), ("Human review: 118 (5.9%)", 4), ("Wrong values found in audit: 0 of 2,000 sampled", 2)],
             "Straight-through processing with a review safety net") + """
#### Compare: validation rules per field
| Field | Rule |
|---|---|
| Cheque amount | Figures = words; positive; within the account's usual range |
| Emirates ID | Format `784-YYYY-NNNNNNN-N` |
| Dates | Valid date; not in the future for signed documents |
| Signature | Present where required |
| Names | Match the customer record (fuzzy match for Arabic spellings) |

#### Numbers: the time saved
- Manual entry: 2,000 documents × 3 min = **100 hours a day**
- With the pipeline: 118 reviews × 20 s ≈ **40 minutes a day**, plus spot audits
- What finance cares about is the **error rate in the database**, not the model's raw accuracy

#### 🧠 Remember
- Typed schema per document type; rules in code; confidence per field.
- Cross-check redundant information on the page (figures vs words).
- Human corrections become new training and evaluation data.
"""

S5 = """
**How to answer:** what's shared, what's per client, what standards make juniors safe, and how you'd measure that the platform helps.

#### 🪨 Caveman version
> Don't build every house from scratch. Make **one solid house kit**: foundation, wiring, locks, smoke alarms already installed. Each client project only builds its own rooms on top.

#### The platform
""" + stack([("Client project: its tools, prompts, evaluation sets, configuration", 6), ("Shared components: MCP connectors (ITSM, DEX, CRM, SharePoint), RAG module with Arabic", 2),
             ("Agent template: FastAPI + LangGraph + policy hooks + tool template", 1), ("Platform services: auth/RBAC, model gateway, tracing, PII masking, retries", 3),
             ("Delivery: Docker images, Helm/Compose, CI with eval gates, cloud + on-prem", 7)],
            "Each client project starts with the bottom four layers already built and tested", title="A reusable stack for the AI division") + """
#### Compare: shared vs per client
| Shared (built once) | Per client |
|---|---|
| Authentication, RBAC hooks, audit log | Role → tool mapping |
| Model gateway (Azure OpenAI, OpenAI, vLLM) | Which model, which region |
| Evaluation harness and CI gates | The golden set and thresholds |
| Connectors as MCP servers | Credentials and scopes |
| Threat-model checklist (OWASP) | Risk tiers for their actions |

#### Numbers: why it pays off
""" + bars([("Project 1 without a platform", 12, 5, "12 weeks"), ("Project 1 while building the platform", 14, 4, "14 weeks"), ("Projects 2–10 with the platform", 5, 6, "~5 weeks each")],
           "Illustrative: the first project costs a bit more; every later one starts 60–70% done", maxv=14) + """
Over 8 more projects that's roughly 8 × 7 = **56 weeks** of engineering saved, and every project inherits the same security and evaluation by default.

#### 🧠 Remember
- Build the boring, risky parts once: auth, policy, tracing, evaluation, deployment.
- Juniors add tools and tests on top of a safe template.
- Write decisions down (ADRs) so the platform stays coherent.
"""

NOTEBOOK = {
    "intro": """
Read this before the **System design case studies** exam. Each section gives a way to structure your answer, the architecture as a picture, the key decisions in a table, and the numbers you'd use to justify it (sizing, cost, time saved).
""",
    "sections": {"1": S1, "2": S2, "3": S3, "4": S4, "5": S5},
}
