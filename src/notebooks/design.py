from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

C = []


def ch(level, title, practice, terms, md):
    C.append({"id": str(len(C) + 1), "level": level, "title": title, "practice": practice, "terms": terms, "md": md})


# ─────────────────────────────────────────────── 1 · Zero
ch(0, "How to answer a design question", [], {
    "requirement": "Something the system must do (\"answer HR questions\") or must be (\"answer within 2 seconds\").",
    "non-functional requirement": "A requirement about *how well*: speed, cost, security, availability, where data lives.",
    "constraint": "A fixed limit you must design around, such as \"no data may leave the country\" or a budget.",
    "trade-off": "Giving up some of one good thing to get more of another (speed vs cost, safety vs convenience).",
    "back-of-the-envelope estimate": "A quick calculation with round numbers to check that a design is the right size.",
}, r"""
#### 🪨 Caveman version
> Before building a hut, ask: **who lives in it, how many, what weather, what wood do we have?** Then sketch it, check it can hold the snow, and build the smallest version first.

#### How it really works
""" + flow(["1. Restate goal\n+ constraints", "2. Draw the flow\n(boxes + arrows)", "3. Name the parts\nand their access", "4. Safety controls", "5. How to measure\nsuccess", "6. How to roll out"],
           "A 5-minute structure for any design question. Say each step out loud", kinds=[7, 1, 2, 4, 3, 6]) + r"""
#### Compare: two kinds of requirement
| Functional (what it does) | Non-functional (how well) |
|---|---|
| answer employee questions about HR policy | answer within 2 seconds for 95% of questions |
| open a ticket when it can't help | keep all data inside the country |
| show where each answer came from | cost under $0.05 per conversation |

#### Numbers: a back-of-the-envelope estimate
8,000 employees, 30% use the assistant each workday, 3 questions each:

$$8{,}000\times0.30\times3=7{,}200\ \text{questions/day}\qquad\frac{7{,}200}{8\ \text{h}\times3{,}600\ \text{s}}\approx0.25\ \text{questions/second on average}$$

Peaks are often 5–10× the average, so plan for about **2–3 questions per second**. That tells you the design doesn't need anything exotic, only sensible sizing.

#### 🧠 Remember
- Ask about users, volume, data, rules and budget before drawing.
- Name the trade-offs you're making and why.
- Use round-number estimates to size the design.
""")

# ─────────────────────────────────────────────── 2 · Basics
ch(1, "The building blocks", [], {
    "model": "A program that learned from examples instead of being written rule by rule.",
    "LLM": "Large Language Model: a model that reads text and writes answers.",
    "prompt": "The instructions and context sent to the LLM.",
    "API": "A way for one program to call another over the network.",
    "agent": "An LLM in a loop that decides steps, asks your code to run tools, and uses the results.",
    "tool": "A function your code runs when the agent asks, such as \"get device health\" or \"create ticket\".",
    "orchestrator": "The code that runs the steps of the agent in order, keeps its state, and pauses for approvals.",
    "RAG": "Retrieval-augmented generation: search your documents first, then let the LLM answer from what was found.",
    "queue": "A waiting line of background jobs that survives restarts.",
    "policy check": "Code that decides, before every action, whether it's allowed.",
    "audit log": "An append-only record of every request, decision and action.",
    "trace": "The step-by-step record of one request, used for debugging.",
    "model gateway": "One internal API in front of all the LLMs you use (cloud or self-hosted), so they can be swapped.",
}, r"""
#### 🪨 Caveman version
> Every AI system is built from the **same Lego bricks**. Learn the bricks once, and each design question becomes "which bricks, connected how?"

#### How it really works
""" + hub("Orchestrator\n(+ policy check)", ["API\n(chat, Teams, phone)", "LLM via a\nmodel gateway", "Tools\n(company systems)", "RAG\n(document search)", "Queue\n(background jobs)", "Audit log\n+ traces"],
          "The common bricks of an agent system", kinds=[7, 3, 4, 2, 1, 6], h=340) + r"""
#### Compare: which brick solves which need
| Need | Brick |
|---|---|
| Answer from company documents | RAG |
| Look at or change live systems | tools |
| Multi-step work, pauses for approval | orchestrator |
| Stop unsafe actions | policy check |
| Prove later who did what | audit log |
| Debug a bad answer | trace |
| Slow work (reading 10,000 files) | queue |
| Swap or mix LLM providers | model gateway |

#### Numbers
A typical request touches **5–8 bricks**: the API, the orchestrator, 1–3 LLM calls through the gateway, a search, 1–2 tools, the policy check, and the audit log and trace. Knowing them by name lets you draw a credible design in two minutes.

#### 🧠 Remember
- Agent = LLM + tools + orchestrator; RAG = search + LLM.
- Safety bricks (policy check, audit log) are part of every design, not extras.
- A model gateway keeps you free to change models.
""")

# ─────────────────────────────────────────────── 3 · Builder
ch(2, "Case: an IT-support agent", ["1"], {
    "ITSM": "IT service management: the ticketing system the service desk uses.",
    "telemetry": "Health data that devices send automatically: CPU, memory, disk, crashes, installed software.",
    "remote action": "A script the IT team can run on an employee's laptop from a distance.",
    "allow-list": "The fixed list of actions that are permitted; everything else is blocked.",
    "shadow mode": "The AI suggests what to do, but people still do it, so you can measure how often it's right, with zero risk.",
    "MTTR": "Mean time to resolve: the average time from a ticket being opened to the problem being fixed.",
}, r"""
**The case:** a bank with 8,000 employees wants a Teams assistant that diagnoses IT problems with live device telemetry, fixes safe issues itself, and otherwise opens a good ticket. Data must stay in the UAE; every action must be auditable.

#### 🪨 Caveman version
> A **robot helpdesk** that can read your laptop's health monitor, look things up in the help book, and press only the **safe buttons** by itself. For bigger buttons, it asks you or an IT person first, and it writes everything in a logbook.

#### How it really works
""" + hub("Orchestrator\n+ policy check", ["Teams bot\n(user identity)", "Telemetry\n(read-only)", "Help-article search\n(with sources)", "Remote actions\n(allow-list)", "ITSM tickets\n(create / update)", "Audit log\n+ traces"],
          "Every tool runs as the signed-in user; every action passes the policy check first", kinds=[7, 1, 2, 4, 6, 3], h=340) + r"""
**A conversation through the design:** "Outlook is super slow" → telemetry shows disk 97% full and a 48 GB mailbox cache → a help article suggests limiting the cache → the agent asks "May I limit Outlook's offline cache to 6 months? Outlook will restart." → the user agrees → remote action runs → telemetry re-checked: disk 68% → ticket closed with evidence.

#### Compare: key decisions
| Decision | Choice | Why |
|---|---|---|
| Whose devices can it touch? | only the requester's | limits damage from mistakes and tricks |
| What runs automatically? | low-risk allow-list actions, after the user agrees | speed where it's safe |
| Where is data processed? | an LLM hosted in the UAE (or self-hosted) | the data rule |
| How does it start? | shadow mode on the top 3 ticket types | measure before it acts |

#### Numbers: the business case
$$13{,}000\ \text{tickets/month}\times0.22\ \text{(top 3 types)}=2{,}860\qquad2{,}860\times0.45\ \text{auto-resolved}\times22\ \text{min}\approx470\ \text{h/month}$$

About 3 full-time people's work, for roughly **$150 a month** in LLM costs; success also means lower MTTR, no rise in repeat tickets, and **zero unsafe actions**.

#### 🧠 Remember
- Read-only diagnosis, allow-listed actions, a policy check before every action, approval for risk.
- Start in shadow mode on the highest-volume ticket types.
- Sell it with hours saved and MTTR, gated by safety.
""")

# ─────────────────────────────────────────────── 4 · Builder
ch(2, "Case: an Arabic policy assistant, on-premises", ["2"], {
    "on-premises": "Running on the client's own servers in their own building, not in a public cloud.",
    "open-weight model": "An LLM whose learned numbers you can download and run on your own hardware.",
    "GPU": "The chip that runs LLMs fast. On-premises projects must buy or rent enough of them.",
    "ACL": "Access control list: who may read each document.",
    "hybrid search": "Combining word-matching search with meaning-based search, then merging the results.",
    "reranker": "A slower, more careful model that re-sorts the top search results.",
    "load test": "Sending realistic traffic at increasing levels to see how many users the system can serve.",
}, r"""
**The case:** a bank's HR department has 30,000 Arabic and English policy documents, some visible only to managers. Employees ask in Arabic (including Gulf Arabic) or English. Nothing may leave the bank's data center.

#### 🪨 Caveman version
> A librarian robot **living inside the bank's building**. It speaks Arabic and English, checks your **badge** before opening any book, and always points to the page it read.

#### How it really works
""" + flow(["Employee asks\n(Gulf Arabic)", "Sign-in → the\nuser's groups", "Clean up and\nrewrite the question", "Hybrid search,\nfiltered by ACL", "Reranker → top 5", "Open-weight LLM\nanswers with sources"],
           "Everything runs on the bank's own servers: search, the LLM, the stored records", kinds=[7, 4, 1, 2, 3, 6]) + r"""
#### Compare: choosing the LLM
| Option (4-bit) | License OK? | Arabic correct | p95 first word @ 40 users | GPUs |
|---|---|---|---|---|
| Model A, 70B | ✅ | **89%** | 1.4 s | 4 |
| Model B, 32B | ✅ | 86% | **0.7 s** | **2** |
| Model C, 8B | ✅ | 71% | 0.3 s | 1 |

*(Illustrative.)* Pick B: within 3 points of A on the bank's **own** Arabic questions, at half the hardware. C isn't good enough. Leaderboards in English don't decide this; the bank's test questions do.

#### Numbers: sizing the GPUs
A load test shows one GPU serves **40** conversations at once within the speed target. Peak is **150**:

$$\left\lceil\frac{150}{40}\right\rceil+1_{\text{spare}}=4+1=5\ \text{GPUs}$$

#### 🧠 Remember
- Permissions are enforced inside the search, from the user's groups.
- Choose the open-weight model with the client's own Arabic questions.
- Size hardware from a load test, with a spare for failures.
""")

# ─────────────────────────────────────────────── 5 · Pro
ch(3, "Case: a real-time voice agent", ["3"], {
    "latency": "How long the caller waits for a response.",
    "STT": "Speech-to-text: turning the caller's voice into text.",
    "TTS": "Text-to-speech: turning the agent's text into a spoken voice.",
    "VAD": "Voice activity detection: noticing when someone is speaking.",
    "turn detection": "Deciding that the caller has **finished** speaking, so the agent can answer.",
    "barge-in": "The caller interrupting while the agent is speaking; the agent must stop and listen.",
    "streaming": "Passing results along piece by piece as they're produced, instead of waiting for the whole thing.",
}, r"""
**The case:** a telecom call center wants a voice agent for balance checks, plan changes and troubleshooting, in Arabic and English. The caller should hear a reply about **1 second** after they stop talking, and must be able to interrupt.

#### 🪨 Caveman version
> A phone agent must answer **about as fast as a person**, **stop talking when you interrupt**, and **repeat back** important numbers before acting. Every stage must start working before the previous one has finished.

#### How it really works
""" + gantt([("Naive · wait for 1 s of silence", 0, 1000, 5), ("Naive · STT on the whole sentence", 1000, 600, 5), ("Naive · LLM full reply", 1600, 1500, 5), ("Naive · TTS full reply", 3100, 800, 5),
             ("Streaming · turn detection", 0, 400, 6), ("Streaming · STT last words", 400, 150, 6), ("Streaming · LLM first sentence", 550, 350, 6), ("Streaming · TTS first audio", 900, 150, 6)], 4000,
            "Naive: the caller hears something after ≈ 3.9 s. Streaming every stage: ≈ 1.05 s", marks=[(1050, "first audio")]) + r"""
#### Compare: voice-only problems
| Problem | Fix |
|---|---|
| Barge-in | stop TTS within ~100 ms, cancel the reply, remember only what was actually said |
| Misheard numbers or codes | repeat back and confirm; parse codes with fixed rules |
| Arabic/English switching | detect language per turn; matching STT and TTS voices |
| Links and symbols in replies | remove before TTS; send by text message instead |
| A lookup takes 2 s | say "let me check that" while it runs |
| Plan change | spoken confirmation + an audit entry |

#### Numbers: the latency budget
$$400_{\text{turn}}+150_{\text{STT}}+350_{\text{LLM}}+150_{\text{TTS}}\approx1{,}050\ \text{ms}$$

Waiting for a full second of silence, or a big model that takes 1.5 s to start, uses up the budget alone.

#### 🧠 Remember
- Stream every stage, sentence by sentence.
- Handle barge-in, including what goes into the conversation history.
- Confirm before acting; hand over to a person with a summary.
""")

# ─────────────────────────────────────────────── 6 · Pro
ch(3, "Case: reading scanned documents", ["4"], {
    "OCR": "Optical character recognition: reading text out of a scanned image.",
    "schema": "The exact list of fields to extract and their types (name: text, amount: number, date: date).",
    "confidence score": "A number from 0 to 1 saying how sure the system is about one extracted value.",
    "straight-through processing": "Documents that go from scan to database with no human touching them.",
    "review queue": "The list of documents (or fields) waiting for a person to check, with the hard part highlighted.",
}, r"""
**The case:** 2,000 scanned documents a day (contracts, cheques, ID cards) in Arabic and English, typed into the database by hand today. Any wrong amount in the database is a serious incident.

#### 🪨 Caveman version
> A robot clerk reads the papers and types the fields into the database. Where it's sure and the **numbers cross-check** (amount in figures = amount in words), it types directly. Where it's unsure, the paper goes to a **human tray**, with the hard part already highlighted.

#### How it really works
""" + flow(["Scan", "Classify the\ndocument type", "OCR / vision\nmodel (Arabic\n+ English)", "Extract fields\ninto the schema", "Rule checks +\nconfidence score", "Database or\nreview queue"],
           "Every field carries a confidence score and passes rule checks before reaching the database", kinds=[7, 1, 3, 2, 4, 6]) + r"""
""" + funnel([("2,000 documents a day", 7), ("Straight-through: 1,882 (94.1%)", 6), ("Review queue: 118 (5.9%)", 4), ("Wrong amounts found in the audit: 0 of 2,000", 2)],
             "Automation with a human safety net") + r"""
#### Compare: rule checks per field
| Field | Rule |
|---|---|
| Cheque amount | figures = words; positive; within the account's usual range |
| Emirates ID | format `784-YYYY-NNNNNNN-N` |
| Dates | a real date, not in the future for signed documents |
| Signature | present where required |
| Names | match the customer record (allowing for Arabic spelling variants) |

#### Numbers: time saved
$$\text{by hand: }2{,}000\times3\ \text{min}=100\ \text{h/day}\qquad\text{now: }118\times20\ \text{s}\approx40\ \text{min/day}$$

Finance cares about the **error rate in the database**, not how often the model alone is right, so report both the straight-through share and the audited error rate.

#### 🧠 Remember
- A schema per document type; rules in code; a confidence score per field.
- Cross-check information that appears twice on the page.
- Every human correction becomes a new test question and an example for improving the model.
""")

# ─────────────────────────────────────────────── 7 · Hero
ch(4, "Case: one platform for many projects", ["5"], {
    "platform": "Shared, ready-made parts that every client project builds on.",
    "template repository": "A starter code project that each new project copies, with the common parts already in place.",
    "MCP": "Model Context Protocol: a standard way to connect AI apps to company systems, so one connector works for many apps.",
    "evaluation": "Running the AI on a fixed set of test questions and scoring it, automatically, before every release.",
    "CI": "Continuous integration: automatic checks on every code change before it's accepted.",
    "ADR": "Architecture decision record: a short note of a design decision, the options, and why.",
}, r"""
**The case:** you're the first senior engineer in a new AI team that must deliver 5–10 client projects this year (IT operations, banking, government), in the cloud and on-premises, with mostly junior engineers.

#### 🪨 Caveman version
> Don't build every house from scratch. Make **one solid house kit**: foundation, wiring, locks and smoke alarms already installed. Each client project only builds its own rooms on top.

#### How it really works
""" + stack([("Client project: its tools, prompts, test questions, settings", 6), ("Shared connectors built on MCP (ITSM, telemetry, CRM, SharePoint) + Arabic-ready search", 2),
             ("Template repository: API + orchestrator + policy check hooks + tool template", 1), ("Platform services: sign-in and roles, model gateway, traces, hiding personal details", 3),
             ("Delivery: packaged builds for cloud and on-premises, CI with evaluation gates", 7)],
            "Each project starts with the bottom four layers already built and tested", title="A reusable stack") + r"""
#### Compare: shared vs per client
| Built once (platform) | Per client |
|---|---|
| sign-in, roles, audit log | which role may use which tool |
| model gateway | which LLM, which region |
| evaluation runner and CI gates | the test questions and pass marks |
| connectors built on MCP | credentials and access scopes |
| threat checklist | risk levels for their actions |

#### Numbers: why it pays off (illustrative)
""" + bars([("Project 1 without a platform", 12, 5, "12 weeks"), ("Project 1 while building the platform", 14, 4, "14 weeks"), ("Projects 2–10 with the platform", 5, 6, "~5 weeks each")],
           "The first project costs a bit more; every later one starts mostly done", maxv=14) + r"""
Over 8 more projects: \(8\times(12-5)=56\) weeks of engineering saved, and every project inherits the same safety and evaluation by default. Record the big choices in ADRs so the platform stays consistent.

#### 🧠 Remember
- Build the boring, risky parts once: sign-in, policy, traces, evaluation, delivery.
- Juniors add tools and tests on top of a safe template.
- Write decisions down as ADRs.
""")

NOTEBOOK = {
    "intro": """
Start here even if you've never done a design interview. First a simple structure for any design question, then the standard building blocks, then five real cases that get harder step by step, each with a picture, the key decisions and the numbers to back them. New words are explained in a box at the top of the chapter where they first appear.
""",
    "everyday": ["requirement"],  # an ordinary word elsewhere
    "chapters": C,
}
