from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "lead", "short": "Leadership", "name": "Technical leadership & code review", "icon": "🧭",
    "blurb": "The technical side of leading an AI team: reviewing a junior's agent code, turning vague client requests into measurable outcomes, making and recording architecture decisions, and delegating while staying accountable for quality.",
    "note": "Written as interview practice. For open questions, give a concrete example from your own projects before the general principle.",
    "sections": [
        ("1", "Reviewing agent code"),
        ("2", "From vague request to measurable outcome"),
        ("3", "Decisions, trade-offs & delegation"),
    ],
}

REVIEW_CODE = '''
```python
@app.post("/agent")
async def agent(req: dict):
    user_msg = req["message"]
    history = SESSIONS.get(req["session"], [])          # module-level dict
    prompt = SYSTEM + "\\n" + "\\n".join(history) + "\\nUser: " + user_msg
    out = openai.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": prompt}])
    text = out.choices[0].message.content
    if text.startswith("RUN:"):
        subprocess.run(text[4:], shell=True)              # model-chosen command
    SESSIONS[req["session"]] = history + [user_msg, text]
    logger.info(f"prompt={prompt} answer={text}")
    return {"answer": text}
```
'''

QUESTIONS = [
    # 1 ─ Reviewing agent code
    multi("1", "A junior engineer opens this pull request. Which FOUR issues must be fixed before it merges?" + REVIEW_CODE,
        ["*It runs a model-chosen shell command with `shell=True`: remote code execution for anyone who can inject text. Replace it with allow-listed, typed tools, validation and approval.",
         "*Session history lives in a module-level dict: lost on restart, not shared across replicas, and unbounded memory. Use a store (Redis or Postgres) with limits.",
         "*It logs full prompts and answers, which can contain personal data and secrets. Mask, sample and control access instead.",
         "*It uses `req: dict` and a blocking client inside `async def`: no input validation, and the event loop blocks. Use a Pydantic model and the async client with timeouts.",
         "The model name should be `gpt-4` instead of `gpt-4o`.",
         "History should be stored as one string instead of a list."],
        """
**How to run this review as a lead:** rank issues by severity and explain *why*, so the junior learns the pattern rather than the patch.

1. **Critical — command execution:** turning model output into shell commands is the worst case of prompt injection plus excessive agency. Tools must be named, typed, allow-listed and permission-checked, with approval for risky actions.
2. **High — state:** module-level session state breaks with multiple workers, loses data on deploy and grows forever. Also there's no authentication: anyone can read or write any session ID.
3. **High — logging PII:** traces need masking and access control (and an f-string log line also defeats structured logging).
4. **Medium — validation and async:** Pydantic request models; `AsyncOpenAI` with timeouts and retries; also use proper `system`/`user` message roles instead of one concatenated prompt, and read the model name from config.

**Why the others are wrong:** the model name is a config detail; a single history string makes things worse.
"""),

    open_q("1", "\"How do you review an agent PR differently from a normal backend PR?\"",
        """
**Model answer: the normal review, plus an AI-specific checklist.**

**AI-specific questions**
- **Tools:** Is each tool narrow, typed and validated? Does it run with the *user's* permissions? Is it idempotent? Does a risky action need approval?
- **Prompt injection exposure:** Which untrusted text reaches the context (tickets, emails, web pages, tool results)? Can it reach tools with side effects?
- **Prompts as code:** Is the prompt versioned, and did the **evaluation run** for this change? What moved in the metrics diff, and which examples got worse?
- **Failure handling:** timeouts, retries only for retryable errors, fallbacks, maximum steps and cost, what the user sees on failure.
- **Observability:** spans for LLM and tool calls, prompt version in traces, PII masked.
- **Cost and latency:** new LLM calls in the hot path? Could deterministic code replace one?

**How I run it:** a checklist in the PR template, small PRs, comments that explain the risk ("this lets ticket text trigger run_script"), and pairing on the first fix so the junior learns the pattern.
"""),

    # 2 ─ From vague request to measurable outcome
    open_q("2", "A client's IT director says: \"We want AI for our service desk.\" How do you turn that into an engineering plan with measurable outcomes?",
        """
**Model answer: discovery → use cases → metrics → plan.**

1. **Discovery (1–2 weeks):** pull 6–12 months of ticket data; find the top categories by volume and handling time; interview service-desk agents about what they actually do. Look for where the real work happens, which is often outside the official process.
2. **Pick use cases** by value × feasibility × risk: for example password/MFA self-service (high volume, needs strong identity checks), "my device is slow" diagnosis (telemetry available), ticket summarization and routing for agents (low risk, quick win).
3. **Define success per use case together with the client:**
   - Business: deflection %, MTTR, first-contact resolution, CSAT.
   - Quality: correct diagnosis or answer ≥ X% on an evaluation set built from their historical tickets.
   - Safety: unsafe actions = 0; escalations correct.
   - Engineering: p95 latency, cost per ticket.
4. **Plan:** pilot one or two use cases in shadow mode → limited go-live → scale; each phase has exit criteria tied to those metrics.
5. **Write it down:** scope, out of scope, data access needed, risk tiers, and who approves what.

**What interviewers listen for:** you start from data and users, define metrics *before* building, and stage the risk.
"""),

    match("2", "Match each vague request to a measurable acceptance criterion.",
        [("\"The bot should be accurate\"", "≥ 90% correct on a 300-question evaluation set reviewed by the client's experts"),
         ("\"It must be fast\"", "p95 time to first token < 1.5 s at 50 concurrent users"),
         ("\"It must be safe\"", "0 unauthorized actions and 0 cross-user data exposures in the security test suite"),
         ("\"It should save the service desk time\"", "20% fewer L1 tickets in the pilot group after 8 weeks, vs a control group"),
         ("\"It shouldn't make things up\"", "≥ 95% of answer claims supported by cited sources (groundedness check)")],
        """
**Turning adjectives into numbers** is one of the most valuable things a senior engineer does with clients: it sets expectations, defines "done", and makes the evaluation framework the contract. Always state the measurement method and the dataset next to the number.
""", extra=["Use the latest and biggest model"]),

    # 3 ─ Decisions & delegation
    single("3", "The team must choose an orchestration framework for all future client projects. Which approach shows the best technical leadership?",
        ["*Define criteria (state and human-in-the-loop support, on-prem fit, observability, team skills, lock-in), prototype the top 2 on one real use case, decide, and record it in an architecture decision record with the trade-offs and when to revisit.",
         "Pick the most popular framework on GitHub.",
         "Let each engineer choose per project so they stay motivated.",
         "Write a custom framework from scratch so there's no dependency."],
        """
**Decisions should be explicit, evidence-based and written down.** An ADR (context → options → decision → consequences) lets juniors understand *why*, and lets you revisit when things change (for example a client that needs .NET might favor Semantic Kernel; complex stateful workflows with approvals favor LangGraph; a thin custom layer can wrap either to limit lock-in).

**Why the others are wrong:** popularity isn't fit; per-engineer choices kill reuse and review quality; a framework from scratch is a big maintenance cost unless you have a strong reason.
"""),

    yesno("3", "Answer Yes or No for each statement about delegating engineering work while staying accountable for quality.",
        [("Delegate whole, well-scoped pieces (a tool, an ingestion connector) with clear acceptance criteria and tests, not vague tasks.", True),
         ("Being accountable means re-writing juniors' code yourself before every release.", False),
         ("Quality gates in CI (tests, evaluation thresholds, security checks) let you delegate more safely.", True),
         ("Reviewing the design before implementation catches expensive mistakes earlier than reviewing only the final PR.", True)],
        """
- **Scope + acceptance criteria + tests** make delegation work: the junior knows what done means, and you can verify it.
- **Rewriting their code** doesn't scale and teaches nothing. Review, explain, and pair when needed.
- **Automated gates** hold the quality bar on every change, even when you're not looking.
- **Design reviews** (a short written plan or a 15-minute whiteboard) catch the costly mistakes early, such as a wrong tool boundary or a missing permission check.
"""),

    open_q("3", "\"Tell me about a time you made a technical decision that traded model sophistication for reliability or speed.\"",
        """
**How to answer (STAR, about 2 minutes), with an example shape**

- **Situation:** a production assistant had a latency or reliability problem caused by an extra LLM step (for example a classifier call to detect product codes in the response stream).
- **Task:** cut latency without hurting quality.
- **Action:** replaced the LLM call with **deterministic extraction** (a parser with a lookahead buffer on the stream), then **verified it on live traffic** with a measurable check (for example comparing captions and outputs across thousands of chunk boundaries).
- **Result:** lower latency and cost, one fewer failure point, and a measurable error count that went to zero.
- **Lesson:** use an LLM where judgment is needed, and code where the pattern is fixed; prove the change with data.

**Use your own real example.** Interviewers probe the details ("how did you verify it?", "what would you do differently?"), so pick one you can go deep on.
"""),
]
