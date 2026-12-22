from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

S1 = r"""
#### 🪨 Caveman version
> A building inspector doesn't just say "looks nice". They carry a **checklist**: wiring, fire exits, smoke alarms. Reviewing agent code is the same: a normal code review **plus** an AI checklist (tools, injection, evaluation, failure handling, cost). And a good inspector explains *why*, so the builder does it right next time.

#### How it really works
""" + flow(["Short design\nreview first\n(15 min)", "Small PR with\nthe template\nchecklist", "Review: rank by\nseverity, explain\nthe risk", "Eval diff attached\nfor prompt/model\nchanges", "Pair on the\nfirst fix"],
           "A review process that teaches, not just gatekeeps", kinds=[1, 7, 4, 3, 6]) + r"""
#### Compare: the agent-PR checklist
| Area | Question to ask |
|---|---|
| Tools | Narrow? Typed and validated? Runs with the user's permissions? Idempotent? |
| Injection | Which untrusted text reaches the context? Can it reach a tool with side effects? |
| Approvals | Does a risky action pause for a human? |
| Prompts | Versioned? Did the evaluation run? Which cases got worse? |
| Failures | Timeouts, retries only on retryable errors, max steps and cost, fallback |
| Observability | Spans for LLM and tool calls, prompt version, PII masked |
| Cost & latency | Any new LLM call in the hot path that code could replace? |

#### Numbers: ranking the issues in a real PR
""" + bars([("Model output run as a shell command", 4, 5, "critical: block merge"), ("Session state in a module-level dict", 3, 4, "high"), ("Full prompts with PII in logs", 3, 4, "high"),
            ("req: dict + blocking client in async", 2, 1, "medium"), ("Model name hard-coded", 1, 7, "low: nit")],
           "Fix the top items before merging; mark the rest as follow-ups or nits", maxv=4) + r"""
#### 🧠 Remember
- Normal review + AI checklist; severity first.
- Explain the risk with a concrete attack or failure ("a ticket saying RUN: … would execute").
- Small PRs, design check first, pair on the first fix.
"""

S2 = r"""
#### 🪨 Caveman version
> A client says *"we want AI"* the way someone says *"I want a better house."* Your job is to turn that into a **blueprint with measurements**: which rooms, how big, by when, and how we'll know it's done.

#### How it really works
""" + flow(["Discovery:\nticket data +\nuser interviews", "Pick use cases:\nvalue × feasibility\n÷ risk", "Define metrics\nwith the client", "Build eval set\nfrom real data", "Pilot (shadow →\nlive) with exit\ncriteria"],
           "From a vague wish to a plan with acceptance criteria", kinds=[7, 1, 3, 2, 6]) + r"""
#### Compare: adjectives → numbers
| Client says | Measurable criterion |
|---|---|
| "Accurate" | ≥ 90% correct on a 300-question set reviewed by their experts |
| "Fast" | p95 first token < 1.5 s at 50 concurrent users |
| "Safe" | 0 unauthorized actions, 0 cross-user leaks in the security test suite |
| "Saves time" | 20% fewer L1 tickets in the pilot group after 8 weeks, vs a control group |
| "Doesn't make things up" | ≥ 95% of claims supported by cited sources |

#### Numbers: scoring three candidate use cases (1–5 scale)
""" + grid(["Password / MFA reset", "Slow-laptop diagnosis", "Ticket summary for agents"], ["Value", "Feasibility", "Risk", "Score = V × F ÷ R"],
           [["5", "4", "4", "5.0"], ["4", "4", "2", "8.0"], ["3", "5", "1", "15.0"]],
           "Start with the summary (quick, low-risk win) and slow-laptop diagnosis; do MFA resets later, with strong identity checks",
           kinds=[[7, 7, 5, 4], [7, 7, 4, 6], [7, 7, 6, 6]], cell_w=130, label_w=200) + r"""
$$\text{score}=\frac{\text{value}\times\text{feasibility}}{\text{risk}}\qquad\text{e.g. ticket summary: }\frac{3\times5}{1}=15$$

#### 🧠 Remember
- Start from data and users, not from the technology.
- Every adjective gets a number, a dataset and a measurement method.
- Stage the risk: shadow mode → limited live → scale, each with exit criteria.
"""

S3 = r"""
#### 🪨 Caveman version
> When you hand a task to a junior hunter, don't say *"go get food."* Say *"bring two rabbits from the east field before sunset, and show me your trap before you set it."* Clear target, clear finish line, a quick check early. And big decisions (which weapon the whole tribe uses) get **written on the cave wall** with the reasons, so nobody re-argues them every week.

#### How it really works
""" + versus("Vague delegation", ["\"build the device-health tool\"", "no interface, no tests defined", "review only at the end", "lead rewrites it before release"],
             "Scoped delegation", ["interface + Pydantic schema given", "must refuse other users' devices", "15-min design check before coding", "done = tests + 10 eval cases pass"],
             "Delegate whole, well-defined pieces; keep the quality bar with checks, not rewrites") + r"""
#### Compare: an Architecture Decision Record (ADR)
| Section | Content |
|---|---|
| Context | What we need: approvals that pause for hours, on-prem, tracing, Python team |
| Options | LangGraph · Semantic Kernel · custom |
| Decision | LangGraph behind thin interfaces of our own |
| Consequences | + durable pauses and replay · − framework upgrades need testing |
| Revisit when | A client needs .NET, or in 6 months |

#### Numbers: a weighted decision matrix
""" + grid(["LangGraph", "Semantic Kernel", "Custom"], ["Pause/resume (×3)", "On-prem fit (×2)", "Team skills (×2)", "Lock-in risk (×1)", "Total"],
           [["5 → 15", "5 → 10", "4 → 8", "3 → 3", "36"], ["3 → 9", "5 → 10", "3 → 6", "3 → 3", "28"], ["2 → 6", "5 → 10", "4 → 8", "5 → 5", "29"]],
           "Score 1–5 × weight. Back the scores with a small prototype on one real use case, and write the result into the ADR",
           kinds=[[6, 6, 6, 4, 6], [4, 6, 4, 4, 4], [5, 6, 6, 6, 4]], cell_w=112, label_w=130) + r"""
$$\text{total}=\sum_i w_i\,s_i\qquad\text{LangGraph: }3(5)+2(5)+2(4)+1(3)=36$$

#### 🧠 Remember
- Delegate scoped pieces with acceptance criteria; check the design early.
- CI gates hold the quality bar when you're not looking.
- Decide with criteria and a prototype; record it in an ADR with a "revisit when".
"""

NOTEBOOK = {
    "intro": """
Read this before the **Technical leadership & code review** exam. It covers the technical side of leading: reviewing agent code, turning vague client requests into measurable plans, and making and delegating decisions.
""",
    "sections": {"1": S1, "2": S2, "3": S3},
}
