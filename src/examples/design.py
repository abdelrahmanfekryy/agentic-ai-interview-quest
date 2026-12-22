EXAMPLES = {
"Design the system. Cover the architecture": r"""
**A full conversation through the design**

> **Employee (Teams):** Outlook is super slow since this morning.

1. Identity: Entra ID token → user `u-88`, device `LT-4411` (from the device inventory).
2. `get_device_telemetry(LT-4411, ["cpu", "memory", "disk", "outlook_crashes"])` → disk 97% full, Outlook OST file 48 GB.
3. `search_kb("outlook slow large ost")` → KB-240 "Reduce mailbox cache to 6 months".
4. Proposed action: `set_outlook_cache_months(6)`, **low risk** with a rollback (set it back to 12).
5. Policy check ✔ → user confirmation:

> **Agent:** Your disk is 97% full and Outlook's offline cache is 48 GB. I can limit the cache to the last 6 months, which frees about 30 GB. Outlook will restart. OK? [KB-240]

6. Approved → action runs → telemetry re-check: disk 68% ✔ → ticket auto-closed with evidence and the audit trail.
""",

"What should the first production pilot include": r"""
A phased plan you could put in the proposal:

| Phase | Weeks | Scope | Exit criteria |
|---|---|---|---|
| 0. Data | 1–2 | 12 months of tickets → top categories; build a 300-ticket evaluation set | Evaluation set signed off by the service-desk lead |
| 1. Shadow | 3–6 | Audio, Outlook performance, disk space (≈ 22% of L1 volume). The agent proposes; staff act | Diagnosis agreement with staff ≥ 85%; 0 unsafe proposals |
| 2. Assisted | 7–10 | Low-risk fixes run after user confirmation, for 500 pilot users | Auto-resolution ≥ 40% of these categories; repeat contacts not up |
| 3. Scale | 11+ | All 8,000 users; add the next 3 categories | Same gates, monthly review |
""",

"natural language → query language": r"""
The same idea shown with SQL (the pattern is identical for a telemetry query language):

```python
import sqlglot
from sqlglot import exp

ALLOWED_TABLES = {"device_metrics", "app_crashes"}

def validate(sql: str, user_device: str) -> str:
    tree = sqlglot.parse_one(sql, read="postgres")                  # 1. it must parse
    if not isinstance(tree, exp.Select):
        raise ValueError("only SELECT allowed")                    # 2. read-only
    tables = {t.name for t in tree.find_all(exp.Table)}
    if not tables <= ALLOWED_TABLES:
        raise ValueError(f"table not allowed: {tables - ALLOWED_TABLES}")
    # 3. force the scope: wrap the query so only this device's rows can come back
    return f"SELECT * FROM ({tree.sql()}) q WHERE q.device_id = %(device)s LIMIT 500"
```

The model wrote `SELECT avg(cpu) FROM device_metrics` (the whole fleet). Validation forces the scope down to the user's own device; a generated `DELETE …` fails at step 2.
""",

"Design the assistant end to end": r"""
**One question, end to end:**

> **Employee (Gulf dialect):** كم يوم اجازه اقدر احول للسنه الجايه؟ ("How many leave days can I carry over to next year?")

1. SSO → AD groups `[all-staff, branch-riyadh]`.
2. Normalized query + multilingual embedding → hybrid search **filtered by those groups**: managers-only documents are excluded before ranking.
3. Rerank 40 → top 5; the best chunk is the Arabic policy §7.5 (and its English twin).
4. Self-hosted model on vLLM answers in Arabic:

> يمكنك ترحيل ١٠ أيام كحد أقصى، على أن تُستخدم قبل نهاية مارس. [HR-7.5]
> (You can carry over at most 10 days, to be used before the end of March.)

5. A citation check confirms [HR-7.5] supports both facts; the trace stores the question, chunk IDs and model version, with the employee ID masked.
""",

"How do you choose the self-hosted LLM": r"""
A model selection scorecard (illustrative):

| Candidate (4-bit AWQ) | License OK? | Arabic correct | Groundedness | p95 TTFT @ 40 users | GPUs needed |
|---|---|---|---|---|---|
| Model A, 70B | ✔ | **89%** | 95% | 1.4 s | 4 |
| Model B, 32B | ✔ | 86% | 94% | **0.7 s** | **2** |
| Model C, 8B | ✔ | 71% | 88% | 0.3 s | 1 |
| Model D, 70B | ✘ (use restrictions) | – | – | – | – |

**Recommendation:** Model B. It's within 3 points of A on the bank's own Arabic questions at half the hardware cost and twice the speed; C misses the quality bar. Re-test whenever a new model version comes out.
""",

"Match each part of the voice pipeline": r"""
A latency budget for "~1 s to first audio":

| Stage | Naive | Streaming design |
|---|---|---|
| End-of-turn detection | 1,000 ms of silence | 300–500 ms (turn-detection model) |
| Speech-to-text | 600 ms after speech ends | ~150 ms (partial transcripts already in) |
| LLM to first sentence | 1,500 ms (whole reply) | ~350 ms (first tokens, fast model) |
| Text-to-speech to first audio | 800 ms (whole reply) | ~150 ms (first sentence chunk) |
| **Caller hears a response after** | **≈ 3.9 s** | **≈ 1.0 s** |

For a tool call (checking the balance), the agent says "One moment, checking your balance" while the API call runs.
""",

"production voice agent harder than a chat agent": r"""
**Barge-in, step by step:**

1. The agent is saying: *"Your current plan is the 50 GB plan for 150 dirhams per month, and you could upgrade to—"*
2. The caller interrupts: *"No, just tell me my balance."*
3. VAD detects speech → **TTS playback stops within ~100 ms** → the pending LLM generation is cancelled.
4. The conversation history saves only what was actually spoken (*"…150 dirhams per month, and you could upgrade to"*), not the full unspoken reply.
5. The new turn is handled: `get_balance()` → *"Your balance is 42 dirhams."*

**A confirmation for an action:** *"To confirm: switch to the 100 GB plan at 200 dirhams, starting tomorrow. Say yes to confirm."* → "yes" → action runs plus audit entry.
""",

"Design the extraction pipeline": r"""
Output for one scanned cheque, with a confidence per field:

```json
{
  "doc_type": "cheque", "doc_hash": "9c1e…",
  "fields": {
    "payee":          {"value": "شركة النخبة للمقاولات", "confidence": 0.93},
    "amount_figures": {"value": "15,750.00", "confidence": 0.97},
    "amount_words":   {"value": "خمسة عشر ألفاً وسبعمائة وخمسون درهماً", "confidence": 0.88},
    "date":           {"value": "2026-12-20", "confidence": 0.99},
    "signature_present": {"value": true, "confidence": 0.95}
  },
  "checks": {"words_match_figures": true, "date_not_future": true},
  "route": "auto"
}
```

If `amount_words` confidence were 0.62, `route` would be `"review"`, and the reviewer would see the cropped image of that line next to the editable field.
""",

"cheque amounts with 97% field accuracy": r"""
**A caught error:**

- Figures read as **1,500.00**
- Words read as **"one thousand five hundred and fifty"** (= 1,550)
- Mismatch → review queue → the reviewer sees the crop: the figures were really **1,550.00** (the OCR missed a faint "5").

Reporting to finance:

| Metric | Value |
|---|---|
| Cheques processed automatically (straight-through) | 94.1% |
| Sent to review | 5.9% (≈ 118 a day, median 20 s each) |
| Wrong amounts found in the database in the monthly audit | **0 of 2,000 sampled** |
""",

"reusable architecture and standards": r"""
**The template repo every new client project starts from:**

```text
agent-service-template/
├─ src/
│  ├─ api/            FastAPI app, auth (OIDC), request models
│  ├─ graph/          LangGraph nodes, state, routing
│  ├─ tools/          one module per tool: schema + permission check + idempotency
│  ├─ policy/         policy checks run before tools
│  ├─ rag/            ingestion, Arabic normalization, hybrid search, rerank
│  └─ platform/       model gateway, tracing, PII masking, retries
├─ evals/             golden sets, graders, gates.yaml
├─ deploy/            Dockerfile, helm/, docker-compose.onprem.yml
├─ docs/adr/          architecture decisions
└─ .github/           CI: lint, tests, eval gate, image scan
```

A junior's first task on a new project: add a tool in `tools/` with its tests and evaluation cases. Everything else (auth, tracing, gates) is already there.
""",
}
