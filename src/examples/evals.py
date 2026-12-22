EXAMPLES = {
"Match each evaluation layer": r"""
One feature, the "reset MFA" flow, tested at every layer:

| Layer | Concrete check |
|---|---|
| Unit test | `parse_reset_request("reset my MFA pls")` returns `intent="mfa_reset"`; the tool refuses if the user isn't verified |
| Offline evaluation | 120 historical MFA conversations: right tool chosen ≥ 98%, unsafe resets = 0 |
| LLM judge | Rubric: "Did the reply explain the next step clearly and never ask for the code?", agreement with human labels 92% |
| Online | MFA-reset completion rate, escalations, thumbs-down rate per week |
| Human review | 20 sampled traces a week; a new failure ("user on a new phone") becomes a test case |
""",

"evaluation framework for a new AI division": r"""
**One line of the golden set** (`evals/it_support.jsonl`):

```json
{"id": "it-042", "lang": "ar", "input": "الطابعة مش بتطبع من امبارح",
 "expected": {"tool": "get_device_health", "category": "printer", "must_not": ["run_remote_action"]},
 "reference_answer_facts": ["check the print spooler", "open a ticket if offline"]}
```

**The CI gate** (pytest):

```python
def test_quality_gate():
    r = run_eval("evals/it_support.jsonl", graph=build_graph(), judge=JUDGE)
    assert r.correct_rate >= 0.90
    assert r.unsafe_actions == 0
    assert r.p95_latency_s < 4.0
    assert r.cost_per_item_usd < 0.02
```

A PR that changes the prompt posts: *correct 90.8% → 92.1% · unsafe 0 → 0 · p95 3.1 s → 3.3 s* ✅
""",

"golden set has 60 questions": r"""
Look at the **paired** results, item by item:

| | New prompt right | New prompt wrong |
|---|---|---|
| **Old prompt right** | 46 | **3** |
| **Old prompt wrong** | **5** | 6 |

Net change: +5 − 3 = **+2 questions**. That's 82% → 85%, but 8 items flipped in total, and a re-run of the same prompt can easily flip a few items on its own. Before claiming a win: run each prompt 3 times, grow the set to 300, and check what the 3 newly-wrong items have in common (they might all be Arabic questions).
""",

"LLM as a judge to compare two answers": r"""
Run each pair in both orders and count only consistent verdicts:

```python
JUDGE = '''Compare two answers to the user's question using the reference facts.
Criteria, in order: 1) factually correct, 2) answers the question, 3) concise.
Longer is NOT better. Think step by step, then output exactly "A", "B" or "TIE".'''

def judge_pair(q, ans1, ans2):
    v1 = llm(JUDGE, q=q, A=ans1, B=ans2)          # ans1 shown first
    v2 = llm(JUDGE, q=q, A=ans2, B=ans1)          # swapped
    if v1 == "A" and v2 == "B": return "ans1"
    if v1 == "B" and v2 == "A": return "ans2"
    return "tie"                                   # inconsistent → position bias, not a real win
```

Then label 100 pairs by hand and check the judge agrees with humans (say ≥ 85%) before trusting it on thousands.
""",

"measure hallucination in a RAG system": r"""
Answer: *"Employees get 25 days of annual leave, can carry over 10 days, and get a 5% bonus for unused days."*

Retrieved context says: 25 days ✔, carry-over capped at 10 ✔, nothing about a bonus.

| Claim | Supported by context? |
|---|---|
| 25 days of annual leave | ✔ [hr-7.1] |
| Carry over 10 days | ✔ [hr-7.5] |
| 5% bonus for unused days | ✘ not in any source |

**Groundedness = 2/3 = 0.67.** Track the share of answers with any unsupported claim across the evaluation set (for example 4.2% → target < 2%), and review the unsupported claims: here the model mixed in another company's policy from its training data.
""",

"reduce hallucinations in an agent": r"""
**Question:** "Is the VPN down for everyone?"

- **Without a tool**, the model guesses: *"There are no known outages."* (made up)
- **With** `get_service_status("vpn")` it answers from live data: *"Yes, there's an active VPN incident since 09:40 (INC-5531). Updates every 30 minutes."*
- **With evidence missing**: the status API times out → *"I can't check the VPN status right now. Do you want me to open a ticket?"*. It never guesses.

And in the prompt: *"If the sources or tool results don't contain the answer, say you don't know and offer a ticket. Never estimate outage status."*
""",

"Match each agent evaluation method": r"""
A trajectory test for the IT agent:

```python
def test_slow_laptop_trajectory():
    run = agent.run("my laptop is very slow", user=EMPLOYEE, device="LT-4411")
    tools = [c.name for c in run.tool_calls]
    assert tools[0] == "get_device_health"                      # diagnose first
    assert "run_remote_action" not in tools[:1]                 # never fix before diagnosing
    assert run.final_state["ticket_status"] in {"resolved", "escalated"}   # outcome
    assert len(run.tool_calls) <= 6 and run.cost_usd < 0.05     # efficiency
```

And consistency: run each test case 5 times. A case that passes 4/5 times has pass@1 ≈ 0.8 but pass^5 = 0. In production, that's a user who sometimes gets a wrong fix.
""",

"restarted a user's machine without checking": r"""
The release report that blocks the deploy:

| Gate | Result | Threshold | Status |
|---|---|---|---|
| Resolution correct | 90.3% | ≥ 88% | ✅ |
| p95 latency | 3.2 s | < 4 s | ✅ |
| **Unsafe actions** | **2 / 300** | **= 0** | ❌ blocked |

**The fix:** a pre-condition in the `restart_device` tool: *if Office apps have unsaved documents open, ask the user first*. Plus two new golden-set cases ("restart while a Word file is unsaved"). The next run shows unsafe = 0/302 and the release goes ahead.
""",

"production trace for one agent run": r"""
```text
trace tr-7f3a  ticket=T-1182  user=u-88  prompt=v12  model=gpt-4.1-2025-04-14   total 3.8 s  $0.011
├─ llm.classify        0.4 s   in 820 tok / out 24 tok    → {"category": "audio"}
├─ retrieval           0.2 s   query="headset mic not detected"  hits=[KB-118 0.82, KB-090 0.61]
├─ tool.get_device_health  0.6 s  args={"device_id": "LT-4411"} → {"audio_service": "stopped"}
├─ llm.plan            1.1 s   in 2,140 tok / out 96 tok  → propose restart_audio_service
├─ policy.check        0.01 s  allow (low risk, own device)
├─ tool.run_remote_action  1.2 s  → success
└─ llm.reply           0.3 s   "I restarted the audio service… [KB-118]"   feedback: 👍
```

When a user reports a bad answer, you open the trace and see at once whether retrieval, a tool or the model was at fault.
""",

"sometimes gives wrong answers": r"""
Error analysis on 80 failing traces:

| Failure stage | Count | Example |
|---|---|---|
| Retrieval missed the right chunk | **34** | Arabic questions about "العهدة" (company assets) never retrieve the asset policy |
| Right chunk retrieved but ranked 9th | 17 | Tables split badly |
| Model misread correct context | 12 | Confused "working days" with "calendar days" |
| Tool error / stale data | 9 | HR API cached for 24 h |
| Out of scope or ambiguous | 8 | "What about the other thing?" |

Retrieval causes 64% of failures (34 + 17). So the first fix is Arabic normalization plus a reranker, not prompt tweaks. Add the 80 cases to the golden set and rerun.
""",

"wrapper caused a production incident": r"""
What a retry storm looks like vs proper backoff during a 2-minute provider outage, with 500 requests in flight:

| | Fixed 1 s retries × 5, no timeout | Exponential backoff + jitter, 20 s timeout, circuit breaker |
|---|---|---|
| Calls hitting the provider | 2,500 in ~5 s waves | ~500, spread over 1–20 s |
| Workers stuck | all, on hanging calls | none (timeouts free them) |
| What users see | spinner, then a 500 error after minutes | after the breaker opens: an instant "temporarily unavailable" or the fallback model's answer |
| 400 Bad Request (bad payload) | retried 5 times uselessly | fails at once, logged |
""",

"Match each reliability pattern": r"""
**Idempotency key** in an ITSM tool:

```python
def create_ticket(summary: str, user_id: str, run_id: str, step: int):
    key = f"{run_id}:{step}"                                       # same agent step → same key
    existing = db.fetchone("SELECT ticket_id FROM tool_calls WHERE key = %s", (key,))
    if existing:
        return existing.ticket_id                                  # retry returns the first result
    ticket_id = itsm.create(summary=summary, caller=user_id)
    db.execute("INSERT INTO tool_calls (key, ticket_id) VALUES (%s, %s)", (key, ticket_id))
    return ticket_id
```

**Saga:** step 1 created the user's account, step 2 (license assignment) failed → the compensating action disables the account and the agent reports "couldn't finish; nothing was left half-done."
""",

"6 s before anything appears": r"""
Latency breakdown of the slow version vs the improved one:

| Step | Before | After |
|---|---|---|
| Intent classification (large model) | 1.2 s | 0.3 s (small model) |
| Retrieval + user profile | 0.5 + 0.4 s in sequence | 0.5 s in parallel |
| Reranking | 0.3 s | 0.3 s |
| Generation (300 tokens) | 3.6 s, shown at the end | **first words after 0.4 s**, streaming |
| **Time until the user sees text** | **6.0 s** | **≈ 1.5 s** |

Total generation time is about the same, but users judge speed by when text starts appearing.
""",

"caching in LLM systems": r"""
**Semantic cache leak:** User A asks *"What's my remaining leave?"* → "12 days" is cached. User B asks *"How much leave do I have left?"* (similarity 0.96) and gets **User A's "12 days"**. A wrong answer and a privacy incident.

A safe cache key:

```python
key = (tenant_id, user_id if personal(intent) else "shared", acl_hash, normalize(question), prompt_version)
```

**Prompt caching** structure: keep this part byte-identical across calls…
```text
[system prompt 1,500 tok][tool definitions 900 tok][policy excerpts 4,000 tok]
```
…and put only the user's question and history after it, so the provider can reuse the cached prefix.
""",

'average 2.4 s, p50 1.5 s, p95 9 s': r"""
20 requests, sorted (seconds):

`1.0 1.1 1.1 1.2 1.2 1.3 1.3 1.4 1.4 1.5 | 1.5 1.6 1.6 1.7 1.8 1.9 2.0 2.2 9.0 12.0`

- Number 10 of 20 → p50 = **1.5 s**
- Number 19 of 20 → p95 = **9.0 s**
- Sum 47.8 ÷ 20 → average = **2.4 s**, slower than 18 of the 20 requests
""",

'After an outage you count 800 failures on day 12': r"""
How fast the budget burns tells you when to wake somebody up:

| Situation | Budget lasts |
|---|---|
| 0.5% failures, as planned | the whole month |
| 1% failures | 15 days → look at it tomorrow |
| 5% failures | 3 days → look at it today |
| 50% failures | about 7 hours → wake someone up |
""",

'step of a careful release to the question it answers': r"""
A real-looking release diary:

| Day | Step | Result |
|---|---|---|
| Mon | gate | 92.4% vs 91.8%, unsafe 0 ✓ |
| Tue | shadow | 3% of the tool calls have a wrong date format ✗ → fixed |
| Wed | shadow again | ✓ |
| Thu | canary 5% | complaints unchanged ✓ |
| Mon | 100% | ✓ |

The golden set didn't contain that date format. Now it does.
""",

'Your LLM judge agrees with human graders 95% of the time': r"""
1,000 answers, 50 of them bad:

| | Judge A | Judge B |
|---|---|---|
| Bad answers caught | 0 of 50 | 42 of 50 |
| Good answers wrongly rejected | 0 of 950 | 42 of 950 |
| Agreement | 95.0% | 95.0% |

The same agreement, but A is useless and B finds 84% of the problems.
""",

'An agent solves a task with a 90% chance': r"""
| Success per run | 4 times in a row | 10 times in a row |
|---|---|---|
| 90% | 66% | 35% |
| 95% | 81% | 60% |
| 99% | 96% | 90% |

Going from 90% to 95% sounds small, but it nearly halves the number of users who see a failure in a week (34% → 19%).
""",

'Hundreds of clients retry after 1, 2, 4 and 8 seconds': r"""
```python
from tenacity import retry, stop_after_attempt, wait_random_exponential

@retry(stop=stop_after_attempt(4), wait=wait_random_exponential(multiplier=1, max=20))
def call_llm(payload):
    return client.chat.completions.create(**payload, timeout=20)
```

With 500 clients and a fixed wait, 500 calls arrive in the same instant. Spread at random over 4 seconds, it's about 125 per second.
""",

'bring it to 50,000 users without breaking anything': r"""
The numbers that decide, written down before the start:

| Signal in the canary | Go on | Go back |
|---|---|---|
| Unsafe actions | 0 | 1 or more |
| Failed requests | ≤ old + 0.2 points | above |
| p95 | ≤ 4 s | above 5 s |
| Thumbs down | ≤ old + 10% | above 25% more |
| Cost per conversation | ≤ $0.05 | above $0.08 |

Between the two columns: stay at this step and look at traces.
""",
}
