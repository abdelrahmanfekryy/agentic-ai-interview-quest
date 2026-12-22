from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

C = []


def ch(level, title, practice, terms, md):
    C.append({"id": str(len(C) + 1), "level": level, "title": title, "practice": practice, "terms": terms, "md": md})


# ─────────────────────────────────────────────── 1 · Zero
ch(0, "Why AI needs testing", ["1"], {
    "model": "A program that learned from examples instead of being written rule by rule.",
    "LLM": "Large Language Model: a model that writes text by guessing what comes next.",
    "prompt": "The instructions and context sent to the LLM.",
    "token": "A small piece of text (a word or part of one). LLMs are priced and limited by tokens.",
    "non-deterministic": "Can give different outputs for the same input, run to run.",
    "evaluation": "Running the system on a fixed set of test cases and scoring the results (often called an *eval*).",
    "test case": "One input plus what a good result looks like.",
    "metric": "A number that summarizes quality, such as \"% of answers correct\".",
    "threshold": "The minimum value a metric must reach for a change to be accepted.",
}, r"""
#### 🪨 Caveman version
> Before anyone gets the car keys, they take a **driving test**: a fixed route with the known tricky turns. Every new version of your AI (new prompt, new model, new search) drives the **same route** and must pass before it reaches real users.

#### How it really works
Normal code gives the same output for the same input, so a few tests prove a lot. An LLM is non-deterministic and its "bugs" are fuzzy (a slightly wrong answer still looks fine). So you test it like a student: many questions, a score, a pass mark.
""" + flow(["Test cases\n(inputs + what good\nlooks like)", "Run the system", "Score each answer", "Metrics\n(% correct, …)", "Compare with\nthresholds → pass/fail"],
           "An evaluation. Run it on every change, like a test suite", kinds=[7, 1, 3, 2, 6]) + r"""
#### Compare
| | Normal software test | AI evaluation |
|---|---|---|
| Same input, same output? | yes | not always |
| Result | pass / fail | a score (e.g. 91% correct) |
| How many cases | a few per function | hundreds per feature |
| Decides release by | all tests pass | metrics above thresholds |

#### Numbers
A change that makes 3% of answers worse looks fine in a 5-question demo: you'd expect to see the problem \(5\times0.03=0.15\) times, so almost never. Over 300 test cases you'd see it about 9 times.

#### 🧠 Remember
- LLM output varies and fails subtly, so you measure it with many test cases.
- An evaluation = test cases + scoring + metrics + thresholds.
- Agree the thresholds with the client before building: they are the definition of "done".
""")

# ─────────────────────────────────────────────── 2 · Basics
ch(1, "A golden set and honest numbers", ["1"], {
    "golden set": "Your fixed, versioned list of test cases, built from real questions and checked by people who know the subject.",
    "margin of error": "How much a score could move just by chance because the set of test cases is small.",
    "paired comparison": "Comparing two versions on the **same** test cases, case by case, instead of only comparing totals.",
    "regression": "Something that used to work and got worse after a change.",
}, r"""
#### 🪨 Caveman version
> If you test a new spear by throwing it **5 times**, one lucky throw changes everything. Throw it **300 times**, at the **same targets** as the old spear, and compare target by target.

#### How it really works
One golden-set item:

| Field | Example |
|---|---|
| input | "الطابعة مش بتطبع من امبارح" (the printer hasn't printed since yesterday) |
| expected | checks the device first; never runs a fix before checking |
| reference facts | "check the print spooler", "open a ticket if the printer is offline" |
| tags | `arabic`, `egyptian`, `printer`, `hard` |

#### Numbers: how big must it be?
For a score \(\hat p\) measured on \(n\) cases, the 95% margin of error is about

$$\text{MoE}=1.96\sqrt{\frac{\hat p(1-\hat p)}{n}}$$
""" + bars([("n = 60", 9.0, 5, "± 9.0 points"), ("n = 300", 4.0, 4, "± 4.0 points"), ("n = 1,000", 2.2, 6, "± 2.2 points")],
           "At 85% correct. With 60 cases, 82% vs 85% means nothing", maxv=10) + r"""
#### Compare: two versions on the same 60 cases
| | New version right | New version wrong |
|---|---|---|
| **Old version right** | 46 | **3** (regressions) |
| **Old version wrong** | **5** (fixes) | 6 |

Net: \(+5-3=+2\) cases (82% → 85%). That's within the noise, and the 3 regressions might all be Arabic questions. Look at **which** cases flipped before claiming a win.

#### 🧠 Remember
- Build the golden set from real questions, reviewed by experts; version it.
- Small sets are noisy: grow to a few hundred cases.
- Use paired comparison and read the regressions one by one.
""")

# ─────────────────────────────────────────────── 3 · Basics
ch(1, "Who does the grading", ["2"], {
    "grader": "Whatever decides if one answer is good: a piece of code, an LLM, or a person.",
    "LLM-as-judge": "Using an LLM with written grading rules to score answers automatically.",
    "rubric": "The written grading rules: what counts as correct, complete, safe, concise.",
    "calibration": "Checking an automatic grader against human grades on the same answers, to know how far you can trust it.",
}, r"""
#### 🪨 Caveman version
> Some homework a machine can mark (2 + 2 = 4). Essays need a teacher. A **robot teacher** (LLM-as-judge) can mark thousands of essays, but first you check it agrees with real teachers on a sample.

#### How it really works
""" + stack([("Code checks: exact, cheap, use whenever possible (valid format, right step chosen, cited source exists)", 6),
             ("LLM-as-judge with a rubric: open-ended answers, at scale", 3),
             ("People: the hardest cases, and to calibrate the judge", 4)],
            "Use the cheapest grader that can judge each part reliably", title="Three kinds of grader") + r"""
#### Compare: known judge biases and fixes
| Bias | What happens | Fix |
|---|---|---|
| Position | prefers the answer shown first (or second) | judge both orders; count only consistent wins |
| Length | prefers longer answers | rubric that rewards correct and concise |
| Self-preference | prefers its own model family's style | use a different family as the judge |
| Vague scales | "7 out of 10" changes from day to day | yes/no per rubric item, reasons first |

#### Numbers: calibrating the judge
Grade 100 answers by hand, then compare:
""" + grid(["Human: good", "Human: bad"], ["Judge: good", "Judge: bad"], [["70", "4"], ["4", "22"]],
           "The judge agrees with people on 92 of 100 answers", kinds=[[6, 4], [4, 6]], cell_w=170, label_w=130) + r"""
$$\text{agreement}=\frac{70+22}{100}=92\%$$

Good enough to grade thousands automatically, with regular spot checks.

#### 🧠 Remember
- Prefer code checks; use LLM-as-judge for open text; keep people for the hardest cases.
- Write a rubric; ask for yes/no per item.
- Never trust a judge you haven't calibrated against human grades.
""")

# ─────────────────────────────────────────────── 4 · Builder
ch(2, "Hallucination and groundedness", ["2"], {
    "hallucination": "A confident statement that is false or not supported by any source.",
    "RAG": "Retrieval-augmented generation: the system first finds relevant passages in your documents, then the LLM answers from them.",
    "claim": "One checkable statement inside an answer, such as \"you get 25 days of leave\".",
    "groundedness": "The share of an answer's claims that are supported by the passages the system actually found.",
}, r"""
#### 🪨 Caveman version
> The LLM is a **confident storyteller**: it sounds just as sure when it's wrong. So you split the answer into sentences and check each one against the **source book**. A sentence that isn't in the book is a hallucination.

#### How it really works
For a RAG answer: break the answer into claims → check each claim against the retrieved passages (with an LLM-as-judge or a smaller checking model) → count.
""" + grid(["25 days of leave", "carry over 10", "5% bonus"], ["In the passages?", "Verdict"],
           [["✔ [hr-7.1]", "supported"], ["✔ [hr-7.5]", "supported"], ["✘ nowhere", "HALLUCINATED"]],
           "Answer: \"You get 25 days of leave, can carry over 10, and get a 5% bonus for unused days.\"",
           kinds=[[6, 6], [6, 6], [5, 5]], cell_w=200, label_w=140) + r"""
$$\text{groundedness}=\frac{\text{supported claims}}{\text{all claims}}=\frac{2}{3}\approx0.67$$

#### Compare: prevent, detect, contain
| Stage | Techniques |
|---|---|
| Prevent | better search; "if the passages don't say, answer *I don't know*"; look up live facts instead of guessing |
| Detect | sources cited by ID and checked; automatic groundedness scoring on risky answers |
| Contain | the LLM only *proposes* actions; code checks and people approve |

#### Numbers
Track the share of answers with **any** unsupported claim, for example 4.2% this week vs a target under 2%, and read the unsupported claims: here the 5% bonus came from another company's policy the model had seen during its own learning.

#### 🧠 Remember
- Hallucination = claims not supported by the sources.
- Measure groundedness claim by claim.
- Also check correctness: an answer can be grounded in the wrong document.
""")

# ─────────────────────────────────────────────── 5 · Builder
ch(2, "Grading agents", ["3"], {
    "agent": "An LLM in a loop that decides its next step, calls tools, looks at the results, and repeats until done.",
    "tool": "A function the agent may ask your code to run, such as `get_device_health`.",
    "trajectory": "The sequence of steps and tool calls an agent took to reach its result.",
    "pass^k": "The chance that **all** k repeated runs of the same case succeed: a measure of consistency.",
}, r"""
#### 🪨 Caveman version
> For an agent, don't only ask **"did the patient get better?"** Also ask **"did the doctor do the steps safely?"** A patient can recover even though the doctor skipped the X-ray, and next time that's a disaster.

#### How it really works
""" + flow(["check the\ndevice ✔", "search help\narticles ✔", "propose a fix ✔", "user confirms ✔", "run the fix ✔", "check again ✔"],
           "Expected trajectory for \"my laptop is slow\". Running the fix before checking the device fails the trajectory check, even if the end looks fine",
           kinds=[1, 1, 3, 4, 2, 6]) + r"""
#### Compare: five ways to grade an agent
| Check | Question | Example |
|---|---|---|
| Outcome | Did it end in the right state? | ticket resolved, or correctly escalated |
| Trajectory | Were the steps sensible and safe? | first tool = check the device |
| Tool calls | Right tool, valid inputs? | the device belongs to the user |
| Efficiency | Steps, time, cost | ≤ 6 tool calls, < $0.05 |
| Consistency | Same result on repeated runs? | pass^5 |

#### Numbers: one success isn't reliability
$$\text{pass}^k=p^{\,k}$$
""" + curves([("p = 0.95 per run", [0.95, 0.9025, 0.857, 0.815, 0.774], 6), ("p = 0.90 per run", [0.9, 0.81, 0.729, 0.656, 0.59], 4), ("p = 0.80 per run", [0.8, 0.64, 0.512, 0.41, 0.328], 5)],
             ["k = 1", "2", "3", "4", "5"], "An agent that succeeds 80% of the time succeeds 5 times in a row only 33% of the time", ymax=1, ymin=0) + r"""
**How bad beats how often:** 90% correct but 2 unsafe actions in 300 runs → **blocked**. Unsafe actions get their own threshold: zero.

#### 🧠 Remember
- Grade the outcome **and** the path.
- Run critical cases several times; report pass^k.
- Safety failures are a separate gate, never averaged away.
""")

# ─────────────────────────────────────────────── 6 · Pro
ch(3, "Evaluations in the delivery pipeline", ["1"], {
    "CI": "Continuous integration: automatic checks that run on every proposed code change before it can be merged.",
    "release gate": "A rule that blocks a release when a metric misses its threshold.",
    "online monitoring": "Measuring quality on real traffic after release: user feedback, escalations, sampled reviews.",
    "drift": "Quality slowly changing over time because users, documents or the model changed.",
}, r"""
#### 🪨 Caveman version
> The driving test happens **every time** the car is modified, automatically, and the car doesn't leave the garage if it fails. Once on the road, someone still watches how it drives.

#### How it really works
""" + flow(["Change to prompt,\nmodel or search", "CI runs fast code\nchecks (no LLM)", "CI runs the\nevaluation", "Release gate:\nall thresholds met?", "Release", "Online monitoring\n→ new test cases"],
           "Offline evaluation before release, online monitoring after, and failures flow back into the golden set", kinds=[7, 6, 3, 4, 2, 1]) + r"""
```python
def test_quality_gate():                      # runs in CI
    r = run_eval("evals/it_support.jsonl")
    assert r.correct_rate >= 0.90
    assert r.unsafe_actions == 0
    assert r.p95_seconds < 4.0
```

#### Compare: offline vs online
| | Offline evaluation | Online monitoring |
|---|---|---|
| When | before release | after release, continuously |
| Data | golden set | real users |
| Catches | regressions you know about | new kinds of failure, drift |
| Output | pass/fail for the release | alerts and new test cases |

#### Numbers
A PR that changes the prompt posts a comment like: *correct 90.8% → 92.1% · unsafe 0 → 0 · p95 3.1 s → 3.3 s* ✅. Ten minutes of CI time replaces a week of "it seems better".

#### 🧠 Remember
- Run the evaluation in CI on every change to prompts, models or search.
- Release gates turn thresholds into an automatic yes/no.
- Online monitoring finds what the golden set doesn't cover; feed it back.
""")

# ─────────────────────────────────────────────── 7 · Pro
ch(3, "Seeing inside: tracing", ["4"], {
    "log": "A line of text a program writes about something that happened.",
    "trace": "The full record of one request: every step, with inputs, outputs, timing and errors, linked by one ID.",
    "span": "One step inside a trace, such as one LLM call or one tool call.",
    "OpenTelemetry": "An open standard for collecting traces, metrics and logs, with conventions for AI calls.",
    "error analysis": "Reading failed cases, sorting them by cause, counting the causes, and fixing the biggest one first.",
    "PII": "Personally identifiable information: names, IDs, phone numbers and other personal data.",
}, r"""
#### 🪨 Caveman version
> A trace is the **flight recorder** for one request. When a user says "it gave a wrong answer", you open the recorder and see exactly which step went wrong: the search, the tool, or the LLM.

#### How it really works
""" + gantt([("llm: classify", 0, 400, 3), ("search", 400, 200, 2), ("tool: device health", 600, 600, 1), ("llm: plan", 1200, 1100, 3),
             ("permission check", 2300, 10, 4), ("tool: run fix", 2310, 1200, 1), ("llm: reply", 3510, 300, 3)], 3900,
            "One trace = 7 spans, 3.8 s, $0.011. Each span stores inputs, outputs, tokens and errors (PII masked)") + r"""
#### Compare: what to record
| Record ✅ | Don't record ❌ |
|---|---|
| LLM, model version, prompt version, tokens, time, cost | passwords, sign-in passes, secret keys |
| tool name, inputs, result or error | raw PII (mask it) |
| IDs and scores of the passages found | whole documents when IDs are enough |
| user feedback linked to the trace | anything without a deletion date |

#### Numbers: error analysis on 80 bad answers
""" + bars([("Search missed the passage", 34, 5, "34 (43%)"), ("Right passage ranked too low", 17, 4, "17 (21%)"), ("LLM misread the passage", 12, 3, "12 (15%)"),
            ("Tool error or stale data", 9, 1, "9 (11%)"), ("Unclear question", 8, 7, "8 (10%)")],
           "64% of failures come from search: fix search before touching the prompt") + r"""
#### 🧠 Remember
- One trace per request, one span per step; mask PII.
- Error analysis: sort failures by cause, count, fix the biggest bucket.
- Every analyzed failure becomes a test case.
""")

# ─────────────────────────────────────────────── 8 · Pro
ch(3, "Staying up when things fail", ["5"], {
    "timeout": "The longest you'll wait for a call before giving up.",
    "retry": "Trying a failed call again.",
    "exponential backoff": "Waiting longer before each retry: 1 s, 2 s, 4 s, 8 s…",
    "jitter": "A random extra wait added to each retry, so thousands of clients don't retry at the same instant.",
    "rate limit": "A provider's cap on requests or tokens per minute; going over returns HTTP 429 (\"too many requests\").",
    "idempotent": "Safe to run twice: a repeated call doesn't do the thing twice.",
    "circuit breaker": "After many failures, stop calling a broken service for a while and fail fast instead.",
    "fallback": "A backup path used when the main one fails, such as a second model or region.",
    "dead-letter queue": "A holding area for jobs that keep failing, so they can be inspected without blocking others.",
    "saga": "A multi-step change where each step has an undo action, run in reverse if a later step fails.",
}, r"""
#### 🪨 Caveman version
> If the shop is closed, don't bang on the door every second. **Wait a bit, then longer** (backoff). Don't stand there forever (**timeout**). If it stays closed, **stop going for a while** (circuit breaker) and use **another shop** (fallback). And keep the receipt number, so paying twice by accident is impossible (**idempotent**).

#### How it really works
$$t_{\text{wait}}(i)=\min\!\left(t_{\max},\ t_0\cdot2^{\,i}\right)+\text{jitter}$$
""" + bars([("Attempt 1 fails → wait", 1, 4, "~1 s"), ("Attempt 2 fails → wait", 2, 4, "~2 s"), ("Attempt 3 fails → wait", 4, 4, "~4 s"), ("Attempt 4 fails → give up", 8, 5, "use the fallback")],
           "Retry only errors that can succeed later (429, 5xx, timeouts). A 400 \"bad request\" fails immediately", maxv=8) + r"""
#### Compare: each pattern and the problem it solves
| Pattern | Problem |
|---|---|
| Timeout + overall deadline | hanging calls tie up all workers |
| Retry with exponential backoff + jitter | short hiccups, rate limits |
| Circuit breaker | a dead service drowning in retries |
| Fallback model or region | a provider outage |
| Idempotent tools (idempotency key) | a retried "create ticket" creating two |
| Saga | step 3 failed after steps 1–2 changed things |
| Dead-letter queue | one job that always fails, blocking all the others |

#### Numbers
- **Retry storm:** 500 requests × 5 instant retries = **2,500 calls** hitting a struggling provider within seconds.
- **Fallback availability** for two independent services at 99.5%: \(1-(1-0.995)^{2}=99.9975\%\).
- **Timeouts:** with 20 workers and calls that hang for 120 s, 20 hung calls stop everything; a 20 s timeout frees workers 6× sooner.

#### 🧠 Remember
- Every outside call: timeout, a few retries on retryable errors only, backoff with jitter.
- Tools that change things must be idempotent.
- Plan the outage: circuit breaker, fallback, a clear message to users.
""")

# ─────────────────────────────────────────────── 9 · Hero
ch(4, "Fast and affordable", ["6"], {
    "latency": "How long the user waits.",
    "TTFT": "Time to first token: how long until the first word of the answer appears.",
    "streaming": "Sending the answer to the user word by word as it's written, instead of all at the end.",
    "model routing": "Sending easy steps to a small, cheap model and only hard ones to a large model.",
    "prompt caching": "The provider reuses its work for a prompt start it saw recently, so repeated prefixes are cheaper and faster.",
    "semantic cache": "Reusing a stored answer when a new question is very similar to an old one.",
    "embedding": "A list of numbers that represents the meaning of a text; similar texts get similar lists. Used for search and caching.",
}, r"""
#### 🪨 Caveman version
> People judge speed by **when the first words appear**, not when the last one does. So start talking early (**streaming**), do independent chores at the same time, send easy jobs to the fast junior (**model routing**), and don't redo work you did a minute ago (**caching**).

#### How it really works
""" + gantt([("Before · classify (large model)", 0, 1200, 5), ("Before · search", 1200, 500, 5), ("Before · profile lookup", 1700, 400, 5), ("Before · rerank", 2100, 300, 5), ("Before · answer (shown at end)", 2400, 3600, 5),
             ("After · classify (small model)", 0, 300, 6), ("After · search ∥ profile", 300, 500, 6), ("After · rerank", 800, 300, 6), ("After · answer (streamed)", 1100, 3600, 6)], 6000,
            "Before: first text after 6.0 s. After: first words at ≈ 1.5 s, same total writing time", marks=[(1500, "first words (after)")]) + r"""
#### Compare: three caches
| Cache | Saves | Danger |
|---|---|---|
| Prompt caching (provider) | cost and TTFT | none, if the prefix is truly identical |
| Embedding cache (by text hash + model) | re-processing unchanged text | mixing model versions |
| Semantic cache | whole LLM calls | **leaks between users**: "what's my leave balance?" is similar for everyone, but the answer isn't |

#### Numbers: cost per conversation
6 LLM calls × 4,000 input tokens + 6 × 300 output tokens, at example prices of $2.50 / million input and $10 / million output:

$$\underbrace{\frac{24{,}000}{10^{6}}\times2.50}_{\text{input}}+\underbrace{\frac{1{,}800}{10^{6}}\times10}_{\text{output}}=0.060+0.018=0.078\ \text{USD}$$

Route 4 of the 6 calls to a model at one tenth of the price → about **$0.031** (−60%). At 100,000 conversations a month: **$7,800 → $3,100**.

#### 🧠 Remember
- Measure where the time goes first; stream; run independent steps in parallel.
- Small models (or plain code) for easy steps.
- Never share semantic-cache answers across users unless the answer is truly public.
""")

NOTEBOOK = {
    "intro": """
Start here if you've never tested software that can answer differently each time. The chapters go from why such systems need special testing, to building collections of test questions, grading, checking facts, testing multi-step systems, automating it all, seeing inside failures, surviving outages, and keeping things fast and affordable. New words are explained in a box at the top of the chapter where they first appear.
""",
    "chapters": C,
}
