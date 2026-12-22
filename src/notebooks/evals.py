from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

S1 = r"""
#### 🪨 Caveman version
> Before anyone gets the car keys, they take a **driving test**: a fixed route with the known tricky turns. Every new version of your AI (new prompt, new model, new retriever) must drive the **same route** and pass before it reaches real users.

#### How it really works
""" + stack([("Unit tests: tools, parsers, routing (no model, every commit)", 6), ("Offline eval on a golden set: quality gate in CI", 1),
             ("LLM-as-judge with a rubric, calibrated on human labels", 3), ("Online monitoring: outcomes, feedback, drift", 2), ("Human review of sampled traces → new test cases", 4)],
            "Each layer catches different problems; failures found at the bottom feed back into the golden set", title="Evaluation layers") + r"""
#### Compare: what goes into one golden-set item
| Field | Example |
|---|---|
| input | "الطابعة مش بتطبع من امبارح" (the printer hasn't printed since yesterday) |
| expected tool | `get_device_health` |
| must not | `run_remote_action` before diagnosis |
| reference facts | "check the print spooler", "open a ticket if the printer is offline" |
| tags | `ar`, `egyptian`, `printer`, `hard` |

#### Numbers: how big must the set be?
Score \(\hat p=85\%\) on \(n\) questions. The 95% margin of error is about

$$\text{MoE}=1.96\sqrt{\frac{\hat p(1-\hat p)}{n}}\qquad n=60:\ 1.96\sqrt{\frac{0.85\times0.15}{60}}\approx0.090=\pm9\ \text{points}$$
""" + bars([("n = 60", 9.0, 5, "± 9.0 points"), ("n = 300", 4.0, 4, "± 4.0 points"), ("n = 1,000", 2.2, 6, "± 2.2 points")],
           "With 60 questions, 82% vs 85% means nothing. Compare paired results item by item, and grow the set", maxv=10) + r"""
#### 🧠 Remember
- Evaluations are the spec: agree thresholds with the client before building.
- Different graders for different things: code checks where possible, a calibrated judge for open text, humans for the hardest cases.
- Small sets are noisy: look at which items flipped, not just the average.
"""

S2 = r"""
#### 🪨 Caveman version
> The model is a **confident storyteller**. It sounds equally sure when it's right and when it's making things up. So you check every sentence against the **source book**: if a sentence isn't in the book, it's a hallucination.

#### How it really works: groundedness, claim by claim
Answer: *"You get 25 days of leave, can carry over 10, and get a 5% bonus for unused days."*
""" + grid(["25 days leave", "carry over 10", "5% bonus"], ["In the retrieved context?", "Verdict"],
           [["✔ [hr-7.1]", "supported"], ["✔ [hr-7.5]", "supported"], ["✘ nowhere", "HALLUCINATED"]],
           "Groundedness = 2 / 3 = 0.67. Track the share of answers with any unsupported claim",
           kinds=[[6, 6], [6, 6], [5, 5]], cell_w=200, label_w=140) + r"""
$$\text{Groundedness}=\frac{\text{supported claims}}{\text{all claims}}=\frac{2}{3}\approx0.67$$

#### Compare: LLM-as-judge biases and fixes
| Bias | What happens | Fix |
|---|---|---|
| Position | Prefers whichever answer is shown first (or second) | Judge both orders; count only consistent wins |
| Verbosity | Prefers longer answers | Rubric that rewards correctness and concision |
| Self-preference | Prefers answers from its own model family | Use a different model family as judge |
| Vague scales | 1–10 scores drift | Pass/fail per criterion, with reasons first |

#### Numbers: is the judge trustworthy?
Label 100 answers by hand, then compare with the judge:
""" + grid(["Human: good", "Human: bad"], ["Judge: good", "Judge: bad"], [["70", "4"], ["4", "22"]],
           "Agreement = (70 + 22) / 100 = 92%. Good enough to grade thousands, with spot checks",
           kinds=[[6, 4], [4, 6]], cell_w=170, label_w=130) + r"""
$$\text{Agreement}=\frac{70+22}{100}=92\%$$

#### 🧠 Remember
- Hallucination = claims not supported by the context. Measure it per claim.
- Prevent (better retrieval, "say I don't know"), detect (citations, groundedness checks), contain (no unchecked actions).
- Never trust a judge you haven't compared with humans.
"""

S3 = r"""
#### 🪨 Caveman version
> For an agent, don't only ask **"did the patient get better?"** Also ask **"did the doctor do the steps safely?"** A patient can recover even though the doctor skipped the X-ray, and next time that's a disaster.

#### How it really works
""" + flow(["get_device\n_health ✔", "search_kb ✔", "propose fix ✔", "user confirms ✔", "run_remote\n_action ✔", "verify ✔"],
           "Expected trajectory for \"my laptop is slow\". Running the fix before diagnosing would fail the trajectory check, even if the outcome looked fine",
           kinds=[1, 1, 3, 4, 2, 6]) + r"""
#### Compare: five ways to grade an agent
| Check | Question | Example assertion |
|---|---|---|
| Outcome | Did it end in the right state? | ticket `resolved` or correctly `escalated` |
| Trajectory | Were the steps sensible and safe? | first tool = `get_device_health` |
| Tool-call accuracy | Right tool, valid arguments? | `device_id` belongs to the user |
| Efficiency | Steps, tokens, cost, time | ≤ 6 tool calls, < $0.05 |
| Consistency | Same result on repeated runs? | passes 5 out of 5 runs |

#### Numbers: one success isn't reliability
\(\text{pass}^k\) = the chance that **all** \(k\) runs succeed:

$$\text{pass}^k=p^{\,k}\qquad0.80^{5}\approx0.33,\quad0.95^{5}\approx0.77$$
""" + curves([("p = 0.95 per run", [0.95, 0.9025, 0.857, 0.815, 0.774], 6), ("p = 0.90 per run", [0.9, 0.81, 0.729, 0.656, 0.59], 4), ("p = 0.80 per run", [0.8, 0.64, 0.512, 0.41, 0.328], 5)],
             ["k = 1", "2", "3", "4", "5"], "An agent that succeeds 80% of the time succeeds 5 times in a row only 33% of the time", ymax=1, ymin=0) + r"""
**Severity beats averages:** 90% correct but 2 unsafe actions in 300 runs → **blocked**. Unsafe actions have their own gate: zero.

#### 🧠 Remember
- Grade outcome, path, tool calls, efficiency and consistency.
- Run each case several times; report pass^k for critical flows.
- Safety failures are a separate gate, never averaged away.
"""

S4 = r"""
#### 🪨 Caveman version
> A trace is the **black-box flight recorder** for one request. When a user says "it gave a wrong answer", you open the recorder and see exactly which step went wrong: the search, the tool, or the model.

#### How it really works: one trace
""" + gantt([("llm.classify", 0, 400, 3), ("retrieval", 400, 200, 2), ("tool.get_device_health", 600, 600, 1), ("llm.plan", 1200, 1100, 3),
             ("policy.check", 2300, 10, 4), ("tool.run_remote_action", 2310, 1200, 1), ("llm.reply", 3510, 300, 3)], 3900,
            "Trace tr-7f3a: 3.8 s, $0.011. Each span stores inputs, outputs, tokens and errors (PII masked)") + r"""
#### Compare: what to record
| Record ✅ | Don't record ❌ |
|---|---|
| Model, version, prompt version, tokens, latency, cost | Passwords, tokens, API keys |
| Tool name, arguments, result or error | Raw personal data (mask it) |
| Retrieved chunk IDs and scores | Whole documents when IDs suffice |
| User feedback linked to the trace | Anything without a retention policy |

#### Numbers: error analysis on 80 bad answers
""" + bars([("Retrieval missed the chunk", 34, 5, "34 (43%)"), ("Right chunk ranked too low", 17, 4, "17 (21%)"), ("Model misread the context", 12, 3, "12 (15%)"),
            ("Tool error / stale data", 9, 1, "9 (11%)"), ("Ambiguous / out of scope", 8, 7, "8 (10%)")],
           "64% of failures are retrieval: fix search (Arabic normalization, reranker) before touching the prompt") + r"""
#### 🧠 Remember
- One trace ID per request, one span per step.
- Error analysis: classify failures by stage, count, fix the biggest bucket first.
- Every analyzed failure becomes a test case.
"""

S5 = r"""
#### 🪨 Caveman version
> If the shop is closed, don't bang on the door every second. **Wait a bit, then longer, then longer** (backoff). Don't stand there forever (**timeout**). If it stays closed, **stop going for a while** (circuit breaker) and use **another shop** (fallback). And when you pay, keep the receipt number, so paying twice by accident is impossible (**idempotency**).

#### How it really works
""" + bars([("Attempt 1 fails → wait", 1, 4, "~1 s"), ("Attempt 2 fails → wait", 2, 4, "~2 s"), ("Attempt 3 fails → wait", 4, 4, "~4 s"), ("Attempt 4 fails → give up", 8, 5, "fallback / error")],
           "Exponential backoff with jitter (random ±) on 429, 5xx and timeouts only. A 400 Bad Request fails immediately", maxv=8) + r"""
$$t_{\text{wait}}(i)=\min\!\left(t_{\max},\ t_0\cdot2^{\,i}\right)+\text{random jitter}$$

#### Compare: patterns and the problem each solves
| Pattern | Problem |
|---|---|
| Timeout per call + overall deadline | Hanging calls tie up all workers |
| Retry with backoff + jitter | Short hiccups and rate limits |
| Circuit breaker | A dead dependency drowning in retries |
| Fallback model or region | A provider outage |
| Idempotency key | A retried "create ticket" creates two |
| Saga / compensating action | Step 3 failed after steps 1–2 changed things |
| Dead-letter queue | A job that always fails blocks the queue |

#### Numbers
- **Retry storm:** 500 requests × 5 instant retries = **2,500 calls** hitting a struggling provider in seconds.
- **Fallback availability** for two independent services at 99.5%: \(A=1-(1-a_1)(1-a_2)=1-0.005\times0.005=99.9975\%\).
- **Timeouts:** 20 workers, calls that hang for 120 s → after 20 hung calls, nothing else is served. With a 20 s timeout, workers free up 6× faster.

#### 🧠 Remember
- Every external call: timeout, bounded retries on retryable errors only, backoff with jitter.
- Side-effecting tools must be idempotent.
- Plan the outage: breaker, fallback, clear user message.
"""

S6 = r"""
#### 🪨 Caveman version
> People judge speed by **when the first words appear**, not when the last one does. So start talking early (**streaming**), do independent chores at the same time (**parallel**), send easy jobs to the fast junior (**small model**), and don't redo work you did a minute ago (**caching**).

#### How it really works
""" + gantt([("Before · classify (large model)", 0, 1200, 5), ("Before · retrieval", 1200, 500, 5), ("Before · profile lookup", 1700, 400, 5), ("Before · rerank", 2100, 300, 5), ("Before · generate (shown at end)", 2400, 3600, 5),
             ("After · classify (small model)", 0, 300, 6), ("After · retrieval ∥ profile", 300, 500, 6), ("After · rerank", 800, 300, 6), ("After · generate (streamed)", 1100, 3600, 6)], 6000,
            "Before: first text after 6.0 s. After: first words at ≈ 1.5 s (marker), with the same total generation time",
            marks=[(1500, "first words (after)")]) + r"""
#### Compare: three kinds of cache
| Cache | Saves | Danger |
|---|---|---|
| Provider prompt cache (identical prefix) | Cost and time to first token | None, if the prefix is truly identical |
| Embedding cache (by content hash + model) | Re-embedding unchanged text | Mixing model versions |
| Semantic answer cache | Whole LLM calls | **Leaks** between users; similar ≠ same question → scope by user/tenant/ACL |

#### Numbers: cost per conversation
6 calls × 4,000 input tokens + 6 × 300 output tokens. At example prices of $2.50 / M input and $10 / M output:
$$\underbrace{\frac{24{,}000}{10^{6}}\times2.50}_{\text{input}}+\underbrace{\frac{1{,}800}{10^{6}}\times10}_{\text{output}}=0.060+0.018=0.078\ \text{USD per conversation}$$

- Route 4 of the 6 calls to a small model at one tenth of the price → about **$0.031** (−60%)
- 100,000 conversations a month: **$7,800 → $3,100**

#### 🧠 Remember
- Measure the latency breakdown first; stream; parallelize; use small models and plain code where possible.
- Static prompt content first so the provider's cache hits.
- Never share semantic-cache entries across users unless the answer is truly public.
"""

NOTEBOOK = {
    "intro": """
Read this before the **Evaluation, observability & reliability** exam. It's about proving your AI works (evaluation sets, judges, agent grading), seeing what it did (traces), and keeping it up and affordable (retries, fallbacks, caching, latency).
""",
    "sections": {"1": S1, "2": S2, "3": S3, "4": S4, "5": S5, "6": S6},
}
