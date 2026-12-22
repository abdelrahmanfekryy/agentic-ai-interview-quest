import anim_evals as ae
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

An evaluation always has the same five parts: **test cases** → **run the system** → **score each answer** → **metrics** → **compare with the thresholds**.
""" + ae.small_demo() + r"""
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
""" + ae.margins() + r"""
#### Where do test cases come from?
| Source | Good | Watch out |
|---|---|---|
| Real questions from users | realistic, messy | remove names and phone numbers |
| Known failures | the ones that hurt | grows only after something broke |
| Experts | rare but important rules | too polite, too clear |
| Written by an LLM | hundreds in an hour, all kinds of variants | too easy and too similar; people must check a sample |

A good way to use the last one: list what varies (language, topic, mood, difficulty), and ask an LLM for one case per combination: *"angry, Egyptian Arabic, printer, no device name"*.

**What about public benchmarks?** Scores like "92% on an exam for doctors" help you pick two or three models to try. They say little about **your** task, and the model may have seen the questions while it was learning. Your golden set decides.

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
The third kind of grader has weaknesses of its own. The best known one:
""" + ae.judge() + r"""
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

But look closer: of the 26 answers people called bad, the judge caught only 22 (**85%**). If bad answers are rare, high agreement means little: with 95 good answers out of 100, a judge that always says "good" agrees 95% of the time and catches **nothing**. So always check separately how many **bad** answers the judge finds.

#### Two answers or one?
| | One answer, scored | Two answers, compared |
|---|---|---|
| Question | "Is this correct? yes/no" | "Which one is better?" |
| Good for | pass/fail, tracking over time | choosing between two versions |
| Weak at | small differences | says who wins, not if either is good enough |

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
""" + ae.claims() + r"""
$$\text{groundedness}=\frac{\text{supported claims}}{\text{all claims}}=\frac{2}{3}\approx0.67$$

#### Three questions for every RAG answer
| Check | Question | If it fails, repair |
|---|---|---|
| Passages | Are the found passages about the question? | the search |
| Groundedness | Is every claim backed by the passages? | the prompt, or the LLM |
| Answer | Does it answer what was asked? | the prompt |

Groundedness alone can fool you: "The office opens at 9" may be perfectly supported and still not answer "How many leave days do I have?"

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
""" + ae.paths() + r"""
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
""" + ae.repeat_runs() + r"""
#### Testing whole conversations
One question and one answer is not how people use an agent. To test longer chats, let a second LLM **play the user**:

| Give the simulated user | Example |
|---|---|
| a goal | get the laptop working before a meeting at 14:00 |
| facts it knows | laptop LT-4411, slow since Monday |
| a character | impatient, writes short messages, mixes Arabic and English |
| a rule for the end | stop when it works, or after 10 messages |

Then grade the final state and the trajectory, exactly as above. Run it against a **test copy** of your systems, never the real ones.

**How bad beats how often:** 90% correct but 2 unsafe actions in 300 runs → **blocked**. Unsafe actions get their own threshold: zero.

#### 🧠 Remember
- Grade the outcome **and** the path.
- Run critical cases several times; report pass^k.
- Safety failures are a separate gate, never averaged away.
""")

# ─────────────────────────────────────────────── 6 · Builder
ch(2, "Seeing inside: tracing", ["4"], {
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
""" + ae.trace() + r"""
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

# ─────────────────────────────────────────────── 7 · Pro
ch(3, "Numbers to watch every day", ["4", "6"], {
    "latency": "How long the user waits.",
    "percentile": "A way to describe a group: the p95 latency is the time that 95 of 100 requests stay under. p50 is the middle.",
    "dashboard": "One screen that shows the most important numbers of a running system.",
    "alert rule": "An automatic message to the team when a number crosses a limit.",
    "SLO": "Service level objective: the target you promise, for example \"95% of answers start within 2 seconds\".",
    "error budget": "How much failure the SLO allows. A 99.5% target leaves 0.5% for mistakes and outages.",
}, r"""
#### 🪨 Caveman version
> A trace is a **medical file** for one patient. A dashboard is the **thermometer for the whole hospital**: a few numbers that tell you in 10 seconds if something is wrong. And an alert is the nurse who wakes you up, but only when it matters.

#### Start with waiting time: why averages lie
""" + ae.percentiles() + r"""
#### The numbers for an AI system
| Group | Watch | Typical trouble it shows |
|---|---|---|
| **Speed** | latency p50 and p95 | a slow tool, a busy provider |
| **Errors** | failed requests, failed tool calls | an outage, a changed interface |
| **Cost** | tokens and money per conversation | an agent stuck in a loop |
| **Quality** | groundedness on a sample, thumbs down, handed to a person | a bad prompt change, outdated documents |
| **Safety** | blocked actions, unsafe actions | misuse; the second one must be 0 |

The first three are the same for every software system. **Quality is the special one:** an AI system can be fast, cheap, error-free, and wrong.

#### From number to promise to alarm
| | Example |
|---|---|
| Measure | p95 latency is 3.1 s |
| SLO | p95 under 4 s, measured over 30 days |
| Error budget | 5% of requests may be slower |
| Alert | the budget is being used up 10× faster than planned |

Alert on what **users feel**, not on every odd value. If nobody has to do anything now, it belongs on the dashboard and not on a phone at night.

#### Numbers: what an error budget means
$$0.5\%\times100{,}000\ \tfrac{\text{requests}}{\text{month}}=500\ \text{failed requests allowed}$$

A 20-minute outage at 40 requests per minute uses 800. The budget is gone, so for the rest of the month the team works on stability and not on new features.

#### 🧠 Remember
- Use p50 and p95, never only the average.
- Speed, errors, cost, quality, safety: five groups on one dashboard.
- Alert only when a person needs to act.
""")

# ─────────────────────────────────────────────── 8 · Pro
ch(3, "Evaluations in the delivery pipeline", ["1"], {
    "CI": "Continuous integration: automatic checks that run on every proposed code change before it can be merged.",
    "release gate": "A rule that blocks a release when a metric misses its threshold.",
    "online monitoring": "Measuring quality on real traffic after release: user feedback, escalations, sampled reviews.",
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
| Catches | regressions you know about | new kinds of failure, slow changes |
| Output | pass/fail for the release | alerts and new test cases |

#### Numbers
A PR that changes the prompt posts a comment like: *correct 90.8% → 92.1% · unsafe 0 → 0 · p95 3.1 s → 3.3 s* ✅. Ten minutes of CI time replaces a week of "it seems better".

#### 🧠 Remember
- Run the evaluation in CI on every change to prompts, models or search.
- Release gates turn thresholds into an automatic yes/no.
- Online monitoring finds what the golden set doesn't cover; feed it back.
""")

# ─────────────────────────────────────────────── 9 · Pro
ch(3, "Releasing without fear", ["1", "4"], {
    "shadow test": "The new version answers a copy of the real traffic; its answers are recorded, but users never see them.",
    "canary": "Giving the new version to a small share of real users first, and watching their numbers.",
    "rollback": "Switching back to the previous version.",
    "A/B test": "Two groups of users get two versions at the same time, to measure which one works better for them.",
    "drift": "Quality slowly changing over time because users, documents or the model changed.",
}, r"""
#### 🪨 Caveman version
> Miners took a **canary** into the mine: if the bird got sick, everyone left in time. You do the same with a new version: a few users first. And you keep the **way out** open, so going back takes seconds.

#### How it really works
Passing the release gate means the new version is good on questions you **know**. Real users will surprise you, so let them in slowly:
""" + ae.rollout() + r"""
#### Compare: three ways to try a new version
| | Shadow test | Canary | A/B test |
|---|---|---|---|
| Users see the new version? | no | a few do | half of them |
| Answers the question | "does it break on real traffic?" | "is it safe?" | "is it **better**?" |
| Takes | hours to days | hours to days | often weeks |
| Costs | every request runs twice | little | patience |
| Careful with | tools that change things: they must be switched off in the copy | too few users to see small problems | stopping early because it looks good |

#### Numbers: how long must an A/B test run?
To notice an improvement from 80% to 82% solved requests with confidence, you need roughly

$$n\approx\frac{16\,p(1-p)}{\Delta^{2}}=\frac{16\times0.8\times0.2}{0.02^{2}}=6{,}400\ \text{conversations per group}$$

With 500 conversations a day in total, that is about **26 days**. Looking for a 5-point jump instead takes about 4 days: 1,024 per group.

#### Everything needs a version number
You can only go back if you know what to go back **to**. One release fixes all of these together: the prompt, the LLM version, the tools, the search settings, and the document index. Pin the exact LLM version too: a provider can update a model under the same name, and your quality moves without any change on your side. That is one cause of **drift**.

#### 🧠 Remember
- Gate → shadow → canary → everyone, with a rollback ready.
- A canary shows that it's safe, an A/B test that it's better.
- Version prompt, model, tools and search together.
""")

# ─────────────────────────────────────────────── 10 · Pro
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
""" + ae.retry_waves() + r"""
*Idea of watching many clients at once from Sam Rose's interactive article [Retry Strategies](https://encore.dev/blog/retries). It's worth playing with.*

Retry only errors that can go away by themselves: "too many requests" (429), server errors (5xx) and timeouts. A "bad request" (400) will be just as bad next time.

#### When it stays broken: the circuit breaker
""" + ae.breaker() + r"""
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

# ─────────────────────────────────────────────── 11 · Hero
ch(4, "Fast and affordable", ["6"], {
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
""" + ae.faster() + r"""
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

# ─────────────────────────────────────────────── 12 · Hero
ch(4, "The improvement loop", ["1", "4"], {
    "failure mode": "One kind of failure with one cause, such as \"uses an outdated policy\".",
    "data flywheel": "Real use produces failures, failures become test cases, test cases make the system better, and that brings more use.",
}, r"""
#### 🪨 Caveman version
> Good hunters talk after every hunt: *what went wrong, how often, what do we change?* They don't buy a new spear each time. They fix the **most common mistake first**, and they never forget one they've already made.

#### How it really works
Everything in this notebook connects into one loop:
""" + flow(["Real use\n(traces)", "Read failures,\nname the cause", "Most common\ncause first", "New test cases\n+ a fix", "Evaluation in CI\n→ canary", "Watch the\nnumbers"],
           "One turn of the loop takes a week or two. Then it starts again", kinds=[7, 5, 4, 3, 6, 1]) + r"""
#### Reading failures: how the experts do it
1. Take about 100 traces: random ones, plus those with a thumbs down.
2. For each bad one, write a short note about the **first** thing that went wrong.
3. Group the notes. You will find 5 to 10 failure modes.
4. Count them, and fix the biggest group.
5. Write a check for each failure mode that keeps coming back.

This is slow, and nothing replaces it. Ready-made scores such as "helpfulness: 4.2" don't tell you what to repair. ([Hamel Husain's evals FAQ](https://hamel.dev/blog/posts/evals-faq/) describes the method in detail.)

#### A plan for the first 90 days
| When | What | Result |
|---|---|---|
| Week 1–2 | tracing on; read 100 traces; agree with the client what "good" means | list of failure modes, thresholds |
| Week 3–4 | golden set of 100 real cases; code checks | first honest score |
| Month 2 | LLM judge, calibrated; evaluation in CI | no change without a score |
| Month 3 | dashboard, alerts, canary releases | safe, regular updates |
| From then on | read 20–50 traces every week | golden set and quality keep growing |

#### Who does what
| Role | Job |
|---|---|
| Subject expert | decides what a good answer is; labels examples |
| Engineer | tracing, checks, CI, releases |
| Product owner | sets the thresholds: which mistakes are acceptable? |

#### Numbers: small steps add up
Fixing the biggest failure mode each time, 20% of answers are bad at the start. Remove 40% of the remaining failures per turn, and after four turns:

$$20\%\times0.6^{4}=2.6\%$$

**In an interview:** "I start by reading traces, not by choosing tools. The failures I find become the golden set, the golden set becomes a gate in CI, and what still slips through comes back as new test cases."

#### 🧠 Remember
- Read real failures every week; it is the most valuable hour.
- Fix the most common cause first, and keep it fixed with a test case.
- Evaluation is a habit, not a project.
""")

NOTEBOOK = {
    "intro": """
Start here if you've never tested software that can answer differently each time. The chapters go from why such systems need special testing, to building collections of test questions, grading, checking facts, testing multi-step systems, seeing inside failures, choosing the numbers to watch, automating the tests, releasing in small safe steps, surviving outages, keeping things fast and affordable, and finally the weekly habit that ties it all together. New words are explained in a box at the top of the chapter where they first appear.
""",
    "chapters": C,
}
