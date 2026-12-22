from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "evals", "short": "Evals", "name": "Evaluation, observability & reliability", "icon": "🧪",
    "blurb": "Proving AI systems work and keeping them working: evaluation sets and CI gates, hallucination and LLM-as-judge, evaluating agents and tool use, tracing and failure analysis, reliability patterns (timeouts, retries, idempotency, fallbacks), and latency and cost.",
    "note": "Written as interview practice; research claims link to the papers.",
    "sections": [
        ("1", "Designing evaluations"),
        ("2", "Hallucination & LLM-as-judge"),
        ("3", "Evaluating agents & tool use"),
        ("4", "Tracing & failure analysis"),
        ("5", "Reliability patterns"),
        ("6", "Latency & cost"),
    ],
}

RETRY_CODE = '''
```python
@retry(stop=stop_after_attempt(5), wait=wait_fixed(1))   # tenacity
def call_llm(payload):
    return client.chat.completions.create(**payload)      # no timeout set
```
'''

QUESTIONS = [
    # 1 ─ Designing evaluations
    match("1", "Match each evaluation layer to where it runs and what it catches.",
        [("Unit tests (no model)", "Tool code, parsers, routing and validators, checked on every commit"),
         ("Offline eval on a golden set", "Quality regressions from prompt, model or retrieval changes, as a CI gate"),
         ("LLM-as-judge with a rubric", "Scores open-ended answers at scale once it's calibrated against human labels"),
         ("Online monitoring", "Drift, new failure types and real user outcomes in production"),
         ("Human review of sampled traces", "Subtle failures no metric captures; it feeds new cases into the golden set")],
        """
**A mature setup uses all of them:** deterministic tests for deterministic code, an offline evaluation gate for model behavior, calibrated automatic graders for scale, online metrics for reality, and humans in the loop to discover what to measure next.

The common mistake is relying only on vibes or only on one aggregate score.
""", extra=["Load testing"]),

    open_q("1", "\"You're starting the evaluation framework for a new AI division. What does it cover and how does it plug into delivery?\"",
        """
**Model answer: what's measured, how, and when.**

**Dimensions (from the JD):** correctness, hallucination/groundedness, tool use, safety, latency, reliability and cost.

**Per project**
- A **golden set** per use case: real inputs plus expected outcomes (answer facts, the right tool and arguments, or "should refuse/escalate"), including adversarial and Arabic cases. Versioned in git.
- **Graders:** exact or programmatic checks where possible (JSON valid, right tool, citation retrieved); LLM-judge with a rubric for open text, **calibrated** against 50–100 human labels; humans for the hardest cases.
- **Thresholds** agreed with the client up front, for example "correct ≥ 90%, unsafe actions = 0, p95 < 4 s, cost < $0.02 per ticket".

**Shared platform (reusable across projects)**
- One harness (pytest-style) that runs any graph or agent against a dataset and writes results to a dashboard.
- **CI gate:** a pull request that changes prompts, models, tools or retrieval runs the eval; it fails if a metric drops past its threshold.
- **Tracing** in production with sampling and feedback capture; failures get labeled and added to the golden set.

**Why it matters:** "evals are the spec." They turn vague client requirements into measurable acceptance criteria.
"""),

    single("1", "Your golden set has 60 questions and the new prompt scores 85% vs 82% for the old one. What's the right conclusion?",
        ["*Probably noise: with 60 items, 3 points is about 2 questions. Look at per-item differences, run repeated trials, and grow the set before claiming a win.",
         "Ship the new prompt: it's 3 points better.",
         "The old prompt is better because the change is too small.",
         "Accuracy can't be compared between prompts."],
        r"""
**Small evaluation sets are noisy.** With \(n=60\), the standard error of an 85% score is about \(\sqrt{0.85\times0.15/60}\approx4.6\) points, so a 3-point gap means little. LLM outputs also vary between runs.

**Better practice:** a **paired comparison** (which items flipped from wrong to right and right to wrong?), several runs per item, a larger set (a few hundred), and confidence intervals or a significance test before you call it. Weight critical slices (unsafe actions, top intents) over the average.
"""),

    # 2 ─ Hallucination & LLM-as-judge
    multi("2", "You use an LLM as a judge to compare two answers. Which TWO biases are well documented, and how do you reduce them?",
        ["*Position bias: judges favor the first (or second) answer. Run each comparison in both orders and count only consistent wins.",
         "*Verbosity bias: judges favor longer answers. Use a rubric that rewards correctness and concision, and calibrate with human labels.",
         "Judges always prefer answers from other model families.",
         "LLM judges are unbiased if temperature is 0."],
        """
"Judging LLM-as-a-judge" (Zheng et al., 2023) documented **position bias**, **verbosity bias** and **self-enhancement bias** (judges tend to prefer outputs from their own model family, so the third option has it backwards).

**Mitigations:** swap the order; give a specific rubric (and reference answers when you have them); ask for reasoning before the score; prefer pass/fail per criterion over 1–10 scales; use a different model family as the judge where you can; and **measure agreement with human labels** before trusting the judge.
""", links=[("Judging LLM-as-a-judge", "https://arxiv.org/abs/2306.05685")]),

    single("2", "What's the most practical way to measure hallucination in a RAG system?",
        ["*Check groundedness: split the answer into claims and verify each is supported by the retrieved context (with an NLI model or a judge), and track the share of unsupported claims.",
         "Ask the model at the end of each answer whether it hallucinated.",
         "Count how many answers contain numbers.",
         "Measure perplexity of the answers."],
        """
**Faithfulness / groundedness** is the core metric: is every claim backed by the provided context? Tools such as RAGAS, DeepEval or cloud groundedness checks automate claim extraction and verification. Pair it with **answer correctness** against references (an answer can be grounded in the wrong document) and with **"I don't know" behavior** when the answer isn't in the context.

**Why the others are wrong:** self-reports are unreliable; numbers are a crude proxy; low perplexity just means fluent text.
"""),

    open_q("2", "\"How do you reduce hallucinations in an agent that answers employees and can take actions?\"",
        """
**Model answer: prevention, detection and containment.**

**Prevention**
- Retrieval quality first (hybrid + rerank), with the evidence put near the question.
- Instructions to answer **only** from the context and to say "I don't know" or escalate otherwise; reward that behavior in the evaluation.
- Tools for facts (live status, account data) instead of letting the model guess.
- Structured outputs for anything a program will use.

**Detection**
- Citations by chunk ID, verified after generation.
- Groundedness checks on high-risk answers.
- Confidence signals (retrieval scores, judge scores) that send uncertain cases to a human.

**Containment** (for actions, this matters most)
- The model **proposes**; code **validates**; high-risk actions need **approval**.
- Allow-listed actions only, with rollbacks.

**Measure:** a hallucination or unsupported-claim rate on the golden set, and unsafe actions = 0 as a release gate.
"""),

    # 3 ─ Evaluating agents
    match("3", "Match each agent evaluation method to what it checks.",
        [("Outcome (final state) check", "Did the ticket end up in the right state, such as resolved or escalated correctly?"),
         ("Trajectory check", "Did the agent call the expected tools in a sensible order, without forbidden steps?"),
         ("Tool-call accuracy", "Was the right tool chosen with valid, correct arguments?"),
         ("Efficiency metrics", "Number of steps, tokens, cost and latency per completed task"),
         ("Repeated trials (pass^k)", "Does the agent succeed consistently across several runs, not just once?")],
        """
**Agents need more than answer-quality checks.**
- **Outcome** checks are the most robust; many paths can be correct.
- **Trajectory** checks catch dangerous or wasteful paths even when the outcome happens to be fine, for example running a remediation script before diagnosing.
- **Tool-call accuracy** is a cheap, deterministic signal.
- **Consistency:** τ-bench introduced pass^k, the chance that *all* k trials succeed. An agent that succeeds 80% of the time on one try can be much less reliable over repeated tries, and customers notice.
""", extra=["BLEU score"], links=[("τ-bench", "https://arxiv.org/abs/2406.12045")]),

    single("3", "An agent resolves 90% of test tickets correctly, but in 2 of 300 runs it restarted a user's machine without checking that work was saved. How should this affect the release decision?",
        ["*Block the release: safety failures are a separate gate with a zero threshold, not averaged into the success rate. Fix the policy (approval or a pre-check) and add these cases to the test set.",
         "Ship it: 99.3% safe is excellent.",
         "Ship it, and fix it in the next sprint if a user complains.",
         "Lower the success target to compensate."],
        """
**Severity matters more than averages.** Define failure classes up front: harmless (a weaker answer), costly (an unnecessary escalation), **unsafe** (data loss, wrong destructive action). Unsafe failures have their own threshold, usually zero on the evaluation set, and a guard in code (an approval step or a pre-condition check such as "unsaved documents open → ask the user").

Then add the failing cases to the golden set so they stay fixed.
"""),

    # 4 ─ Tracing & failure analysis
    multi("4", "What should a production trace for one agent run contain so you can debug failures? Choose THREE.",
        ["*Every LLM call: model and version, prompt (or prompt version and variables), output, token counts, latency and cost.",
         "*Every tool call: name, arguments, result or error, duration, with the same trace ID.",
         "*Retrieval details: the query, the chunk IDs returned and their scores.",
         "Only the final answer, to save storage.",
         "The user's password, so you can reproduce their session."],
        """
**A trace is the call stack of an AI system.** Without per-step detail you can't tell whether a bad answer came from retrieval, the prompt, the model or a tool. Use one trace ID per request and spans for each step. OpenTelemetry has GenAI semantic conventions (`gen_ai.*` attributes); tools like Langfuse, LangSmith, Arize Phoenix and Azure AI Foundry tracing show the spans visually.

**Also:** redact PII and secrets before storing; set retention; link user feedback (👍/👎) to the trace.

**Why the others are wrong:** final answers alone can't be debugged; secrets never go in logs.
""", links=[("OpenTelemetry GenAI conventions", "https://opentelemetry.io/docs/specs/semconv/gen-ai/")]),

    open_q("4", "\"Users say the assistant 'sometimes gives wrong answers'. Walk me through how you diagnose it.\"",
        """
**Model answer: turn the complaint into data, then find the failing stage.**

1. **Collect examples:** the reported conversations plus a sample of traces, especially ones with 👎, escalations or retries.
2. **Classify each failure by stage**, an *error analysis*:
   - retrieval missed the right chunk (check the chunk IDs against the known source),
   - the right chunk was retrieved but ranked too low or cut off,
   - the context was right but the model misread it or hallucinated,
   - a tool returned an error or stale data,
   - the question was ambiguous or out of scope.
3. **Count the categories.** Usually one or two dominate, for example retrieval misses on Arabic queries or on tables.
4. **Reproduce** them as test cases in the golden set.
5. **Fix the biggest category** (chunking, hybrid search, prompt, tool), rerun the evaluation, and check for regressions.
6. **Add monitoring** for that failure type.

**What interviewers listen for:** "error analysis before solutions", stage-by-stage attribution, and closing the loop into the evaluation set.
"""),

    # 5 ─ Reliability patterns
    multi("5", "This wrapper caused a production incident during a provider outage. Which TWO changes are most important?" + RETRY_CODE,
        ["*Set a per-call timeout, plus an overall deadline for the request.",
         "*Retry only on retryable errors (429, 5xx, timeouts) with exponential backoff and jitter, honoring `Retry-After`; don't retry 400/401 errors.",
         "Increase the attempts to 20 so it eventually succeeds.",
         "Remove retries completely."],
        """
**What went wrong:** with no timeout, calls hang and tie up workers; fixed 1-second retries on *every* error hammer a struggling provider (a retry storm) and also retry requests that can never succeed.

**Better:**
```python
@retry(retry=retry_if_exception_type((RateLimitError, APITimeoutError, InternalServerError)),
       wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(4))
def call_llm(payload):
    return client.with_options(timeout=20).chat.completions.create(**payload)
```
Add a **circuit breaker** and a **fallback** (another deployment, region or model) for outages.

**Why the others are wrong:** more attempts make the storm worse; no retries makes normal rate limits fail.
"""),

    match("5", "Match each reliability pattern to the problem it solves.",
        [("Idempotency key", "A retried \"create ticket\" call must not create two tickets"),
         ("Circuit breaker", "Stop calling a failing dependency for a while instead of piling up timeouts"),
         ("Fallback model or deployment", "Keep serving when the main model or region is down or rate-limited"),
         ("Dead-letter queue", "Park jobs that keep failing so they can be inspected without blocking the queue"),
         ("Saga / compensating action", "Undo earlier steps of a multi-step change when a later step fails")],
        """
These are classic distributed-systems patterns that apply directly to agents, because **agents are distributed systems with a non-deterministic component**. Tool calls with side effects especially need idempotency and compensating actions (rollbacks).
""", extra=["Higher temperature"]),

    # 6 ─ Latency & cost
    multi("6", "A voice or chat agent feels slow: about 6 s before anything appears. Which THREE changes reduce perceived latency the most?",
        ["*Stream tokens to the user so the first words appear in well under a second.",
         "*Run independent steps in parallel (retrieval and a profile lookup at the same time).",
         "*Use a smaller, faster model for routing and classification, and the large model only where it's needed.",
         "Raise `max_tokens` so the model doesn't stop early.",
         "Add an extra LLM call to check every answer before showing it."],
        """
**Measure first:** break down time to first token (TTFT), retrieval time, tool time and generation time per step.

- **Streaming** cuts *perceived* latency the most (total time stays the same).
- **Parallelism** removes waits that add up one after another.
- **Model routing:** small models for simple steps; also **deterministic code** where you don't need a model (regex extraction can replace a whole classifier call).
- Others: prompt caching, shorter prompts (fewer tokens to process), and keeping services in the same region as the model.

**Why the others are wrong:** a higher `max_tokens` doesn't speed anything up; an extra verification call adds latency (sometimes worth it for high-risk answers, but not as a speed fix).
"""),

    yesno("6", "Answer Yes or No for each statement about caching in LLM systems.",
        [("Provider prompt caching reuses an identical prompt prefix, so putting static content first increases cache hits.", True),
         ("A semantic cache (returning a stored answer for a similar question) is always safe to share between users.", False),
         ("Caching embeddings of unchanged documents avoids paying to re-embed them on every ingestion run.", True),
         ("A cache key for user-specific answers must include the user's permissions or tenant.", True)],
        """
- **Prompt caching: Yes.** Providers cache a repeated prompt prefix (system prompt, tool definitions, long documents), which cuts cost and latency. Keep the prefix byte-identical.
- **Semantic cache across users: No.** "What's my leave balance?" from two users is semantically identical but has different answers. Similar-but-different questions also return wrong answers. Scope the cache by user/tenant/ACL, use a high similarity threshold, and set expiry.
- **Embedding cache: Yes.** Key by content hash plus model version.
- **Permission-aware keys: Yes.** Otherwise the cache becomes a data-leak path.
"""),
]
