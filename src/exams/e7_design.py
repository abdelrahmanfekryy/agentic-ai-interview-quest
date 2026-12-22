from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "design", "short": "Design", "name": "System design case studies", "icon": "🏗️",
    "blurb": "Whiteboard-style cases like the ones a consultancy's AI division gets: an IT-support agent on device telemetry and ITSM, a permission-aware Arabic policy assistant for a bank, a real-time voice agent, Arabic/English document extraction, and a reusable platform for many client projects. Mostly open questions with model answers.",
    "note": "Answer each open question out loud (aim for 5 minutes), then compare it with the model answer.",
    "sections": [
        ("1", "IT-support agent (telemetry + ITSM)"),
        ("2", "Bank policy assistant (Arabic, on-prem)"),
        ("3", "Real-time voice agent"),
        ("4", "Document extraction"),
        ("5", "A reusable platform for the division"),
    ],
}

IT_CASE = """
**Client:** a regional bank with 8,000 employees, Windows laptops, an ITSM tool (tickets and knowledge base) and a digital employee experience (DEX) platform that collects device telemetry and can run approved remote actions (scripts) on devices.

**Goal:** an assistant in Microsoft Teams that employees message about IT problems ("my headset mic doesn't work", "Outlook is slow"). It should diagnose using live device data, fix safe issues automatically, and otherwise open a well-documented ticket.

**Constraints:** data must stay in the UAE; the security team wants every action auditable; the service desk wants fewer L1 tickets without more incidents.
"""

BANK_CASE = """
**Client:** a bank's HR and compliance department. 30,000 policy documents in Arabic and English (PDF, Word, some scanned), updated weekly. Some are visible only to managers or specific departments.

**Goal:** an assistant that answers employee questions in Arabic (MSA and Gulf dialect) or English, with citations.

**Constraints:** no data may leave the bank's data center, so the model must be self-hosted. Access rights come from Active Directory groups.
"""

VOICE_CASE = """
**Client:** a telecom operator. They want a voice agent for their call center that handles balance checks, plan changes and troubleshooting in Arabic and English, with human handover.

**Targets:** the caller should hear a response within about 1 second of finishing speaking; callers must be able to interrupt the agent; plan changes need confirmation.
"""

DOC_CASE = """
**Client:** a real-estate and finance group. They receive about 2,000 scanned documents a day (contracts, cheques, ID cards, forms), in Arabic and English, sometimes handwritten. Today staff type the fields into the database by hand.

**Goal:** extract structured fields (names, IDs, amounts, dates, signatures present) straight into their relational database.
"""

PLATFORM_CASE = """
**Situation:** you're the first senior engineer in a consultancy's new AI division. Within a year the division must deliver agent projects for 5–10 clients (IT operations, banking, government), on cloud, hybrid and on-prem, with a team of mostly junior engineers.
"""

QUESTIONS = [
    # 1 ─ IT-support agent
    open_q("1", "Design the system. Cover the architecture, tools, safety controls and how you'd measure success.",
        """
**Model answer (draw it as boxes and arrows in about 5 minutes)**

**Flow:** Teams bot → API (FastAPI) → orchestrator (LangGraph) with typed state `{user, device_id, symptoms, evidence[], diagnosis, proposed_action, risk_tier, approval, ticket_id}` → tools → response.

**Tools (each with a Pydantic schema and per-user authorization)**
- `get_device_telemetry(device_id, metrics)`: **read-only**, built from query templates (or generated queries that are validated and run under a read-only role).
- `search_kb(query)`: hybrid search + rerank over KB articles and resolved tickets, filtered by permissions, with citations.
- `run_remote_action(device_id, action_id)`: **allow-listed** actions only, each with a risk tier and a rollback.
- `create_or_update_ticket(...)`: with the diagnosis, evidence and conversation summary.

**Safety**
- Identity from Teams/Entra → the agent may only touch **the user's own device**.
- Policy check in code before every tool call; low-risk actions run automatically after user confirmation, higher risk needs IT approval (interrupt → approve → resume).
- Append-only audit log linked to the ticket; kill switch per action.
- In-region model deployment (UAE) or self-hosted; PII masked in traces.

**Success metrics (agree them with the client)**
- Resolution without a human (deflection), MTTR, repeat-contact rate, user satisfaction, and **unsafe or wrong actions = 0**.
- Engineering: p95 latency, cost per conversation, tool error rate.

**Rollout:** start with 3–5 top ticket categories (for example audio devices, Outlook performance, disk space), shadow mode first (suggest, don't act), then automatic low-risk actions, then expand.
""", scenario=IT_CASE, title="Case 1"),

    single("1", "What should the first production pilot include?",
        ["*The top few ticket categories by volume, in shadow mode first (the agent proposes, IT staff act), with an evaluation set built from historical tickets.",
         "Every ticket category at once, with automatic actions enabled, to show the full value quickly.",
         "Only a chat interface over the knowledge base, with no telemetry, forever.",
         "A fine-tuned model trained on all historical tickets before anything else."],
        """
**Start narrow, measured and safe.** Historical tickets give you an evaluation set before go-live; shadow mode shows real accuracy on live traffic with zero risk; the highest-volume categories prove value fastest. Then turn on low-risk automatic actions category by category, as the measured accuracy allows.

**Why the others are wrong:** everything at once maximizes risk and makes failures hard to attribute; a KB-only bot misses the main value (live diagnosis and fixes); fine-tuning first is slow and not what limits success here.
""", scenario=IT_CASE, title="Case 1"),

    yesno("1", "The agent will turn employee questions into telemetry queries (natural language → query language). Answer Yes or No for each safeguard.",
        [("Run generated queries under a read-only role with row limits and timeouts.", True),
         ("Give the model the schema (tables, fields, descriptions) and few-shot examples of validated queries.", True),
         ("Execute the generated query directly, because syntax errors will just return an error.", False),
         ("Check that the query only touches the requesting user's device (or devices the requester may see).", True)],
        """
**Natural language → query** is powerful and risky. Ground it with schema and examples, **validate** the query (parse it, allow-list tables and fields, enforce scope filters) before running it, run it with **least privilege and limits**, and evaluate it on a set of question → expected-query (or expected-result) pairs.

"Just run it" is wrong: a syntactically valid query can still read other users' data or scan the whole fleet.
""", scenario=IT_CASE, title="Case 1"),

    # 2 ─ Bank policy assistant
    open_q("2", "Design the assistant end to end. Pay attention to permissions, Arabic and self-hosting.",
        """
**Model answer**

**Ingestion:** connectors to the document stores → queue + workers → layout-aware parsing, Arabic OCR for scans → structure-aware chunks with metadata (doc, section, page, language, version, **AD group ACLs**) → embeddings from a **self-hosted multilingual model** (for example BGE-M3 or multilingual-e5) → pgvector or a vector DB, plus an Arabic-analyzed keyword index. Incremental sync handles edits, deletes and ACL changes.

**Query path:** user identity (SSO) → resolve AD groups → query rewriting (follow-ups, language) → **hybrid retrieval filtered by ACL** → cross-encoder rerank → answer in the **user's language**, citing chunk IDs → citation check → response.

**Model hosting:** open-weight model chosen by **evaluating candidates on the bank's Arabic set** (including Gulf dialect and mixed Arabic-English) → vLLM on the bank's GPUs, quantized if the evaluation allows; capacity sized by a load test (TTFT, throughput at peak concurrency).

**Governance:** ACL tests in CI ("employee X never sees doc Y"), audit logs of questions and sources, PII masking in traces, retention rules, "I don't know" plus escalation to HR when the evidence is missing.

**Evaluation:** retrieval Recall@k / nDCG per language, answer correctness and groundedness, citation precision, refusal on out-of-scope questions; reviewed by HR experts before go-live.
""", scenario=BANK_CASE, title="Case 2"),

    multi("2", "How do you choose the self-hosted LLM? Choose THREE.",
        ["*Shortlist open-weight models with strong Arabic support and a license that allows the bank's use.",
         "*Evaluate each candidate (at the quantization you'll deploy) on the bank's own Arabic and English questions with retrieved context.",
         "*Load-test the finalists on the bank's hardware to check latency and concurrency fit the budget.",
         "Pick the model with the highest English leaderboard score.",
         "Pick the largest model available, since bigger is always better for Arabic."],
        """
**Selection = license + quality on *your* task + cost/latency on *your* hardware.** Arabic quality varies a lot between models (some have Arabic-focused training), and quantization can hurt one language more than another. Check licenses (commercial use, user thresholds, region restrictions) with the client's legal team.

**Why the others are wrong:** English leaderboards don't predict Arabic RAG quality; the largest model may not fit the GPUs or the latency budget, and a smaller well-chosen model often wins after evaluation.
""", scenario=BANK_CASE, title="Case 2"),

    # 3 ─ Voice agent
    match("3", "Match each part of the voice pipeline to the main way you cut its latency.",
        [("Voice activity detection / end-of-turn detection", "Tune silence thresholds or use a turn-detection model so the agent doesn't wait too long after the caller stops"),
         ("Speech-to-text", "Use streaming recognition so text arrives while the caller is still speaking"),
         ("LLM", "Stream tokens, use a fast model, and keep prompts short with cached prefixes"),
         ("Text-to-speech", "Start speaking from the first sentence chunk instead of waiting for the full reply"),
         ("Tool calls", "Say a short filler (\"let me check that\") and run lookups in parallel")],
        """
**A voice latency budget** (about 1 s to first audio) is spent across every stage, so streaming has to run end to end: partial transcripts → LLM tokens → sentence-chunked TTS. Also handle **barge-in**: when the caller starts talking, stop TTS playback immediately and cancel or trim the pending generation, and keep only what was actually spoken in the conversation history.

Frameworks like LiveKit Agents or Pipecat provide these building blocks (VAD, turn detection, streaming STT/TTS, interruptions).
""", extra=["Use a larger model for better accuracy"], scenario=VOICE_CASE, title="Case 3"),

    open_q("3", "What makes a production voice agent harder than a chat agent, and how do you handle each problem?",
        """
**Model answer**

1. **Latency:** streaming end to end, a fast model for the conversational turn, prompt caching, filler phrases during tool calls, co-located services.
2. **Turn-taking and barge-in:** turn-detection tuning; cancel generation and TTS on interruption; history reflects only what was spoken.
3. **Speech recognition errors:** numbers, names and plan codes get misheard. Confirm critical values ("you said 0501234567, correct?"), use custom vocabulary or hints, and use deterministic parsing for codes.
4. **Language switching:** Arabic/English code-switching mid-sentence; detect the language per session or turn and lock it where it helps; pick STT and TTS voices per language.
5. **Text that sounds bad when spoken:** strip markdown, product codes and URLs before TTS (send them to the screen or SMS instead); spell out numbers properly.
6. **Confirmation for actions:** plan changes need explicit spoken confirmation plus an audit entry.
7. **Handover:** pass a summary and the collected fields to the human agent, so the caller doesn't repeat themselves.
8. **Evaluation:** test with real recordings (accents, noise), and measure word error rate, task success, latency percentiles and interruption handling.
""", scenario=VOICE_CASE, title="Case 3"),

    # 4 ─ Document extraction
    open_q("4", "Design the extraction pipeline and explain how you keep the database clean.",
        """
**Model answer**

**Pipeline:** intake → classify the document type → pre-process (deskew, denoise, crop) → **OCR/layout** (an Arabic-capable OCR, fine-tuned on the client's documents where needed) or a vision-language model for complex layouts → **field extraction** into a **typed schema per document type** (structured outputs) → **validation** → database.

**Keeping data clean**
- **Validation rules in code:** ID checksum formats, dates in range, amount in words = amount in figures on cheques, required fields present.
- **Confidence per field** (OCR confidence + model agreement + rule checks). Below the threshold → **human review queue** showing the image crop next to the field, so the reviewer fixes it quickly.
- **Human corrections become training and evaluation data** for the next fine-tune or prompt update.
- **Idempotent writes** keyed by a document hash; store the source image and extraction version for audit.

**Metrics:** field-level accuracy per document type and language, straight-through-processing rate (no human touch), review time per document, error rate found in audits.
""", scenario=DOC_CASE, title="Case 4"),

    single("4", "The model extracts cheque amounts with 97% field accuracy. The finance team says any wrong amount in the database is a serious incident. What do you do?",
        ["*Cross-check the amount in figures against the amount in words, and send any mismatch or low-confidence result to human review, so wrong amounts rarely reach the database even if 3% of extractions need a human.",
         "Ship it: 97% is better than manual typing.",
         "Retrain until accuracy is 100%, then ship.",
         "Ask the model to double-check its answer and trust the second answer."],
        """
**Design for the cost of errors, not the accuracy number.** Redundant signals on the document (figures vs words), plus confidence thresholds and a human-review queue, move errors out of the database and into a fast review step. You report two numbers: the straight-through rate (automation) and the **error rate in the database** (safety).

**Why the others are wrong:** 97% means 60 wrong amounts a day at 2,000 documents; 100% is unrealistic; asking the same model again shares its blind spots.
""", scenario=DOC_CASE, title="Case 4"),

    # 5 ─ Platform
    open_q("5", "What reusable architecture and standards do you put in place in the first quarter, so juniors can deliver client projects safely?",
        """
**Model answer**

**A reference "agent service" template (one repo, cloned per project)**
- FastAPI service + LangGraph orchestration + Pydantic tool schemas + config per client.
- Built-ins: authentication (OIDC), RBAC hooks, a policy check before tools, an audit log, tracing (OpenTelemetry → Langfuse or the client's stack), PII masking, retries/timeouts/circuit breakers, a model gateway (Azure OpenAI, OpenAI, or vLLM behind one interface).
- Docker images and a Helm chart or Compose file that run on cloud **and** on-prem.

**Shared components**
- MCP servers / connectors for common enterprise systems (ITSM, telemetry/DEX, CRM, SharePoint), maintained once.
- A RAG ingestion module with ACL sync and Arabic normalization.
- An **evaluation harness** with dataset format, graders, CI gate and dashboard.

**Standards**
- Definition of done: tests (with mocked models), evaluation thresholds met, threat model checklist (OWASP LLM Top 10), runbook, cost estimate.
- Code review checklist for agent code (tool permissions, idempotency, prompt-injection exposure, error handling).
- Architecture decision records for model and framework choices.

**People and process**
- Pair juniors on the first project; they own tools and tests while the senior owns architecture and review.
- A discovery template that turns a client request into use cases, data access, risk tiers and measurable success criteria.

**Why it matters:** each new client project starts at 60–70% done and inherits security and evaluation, instead of every engineer reinventing them.
""", scenario=PLATFORM_CASE, title="Case 5"),
]
