from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

S1 = r"""
#### 🪨 Caveman version
> The model is a smart boss who **can't leave the office**. When it needs something, it writes a note: *"call the warehouse, ask about order 991."* **You** (your code) read the note, decide if it's allowed, make the call, and bring the answer back. The boss never touches the phone.

#### How it really works
""" + flow(["User asks", "Model returns\ntool + JSON args", "Your code checks\n& runs it", "Tool / API\n(ITSM, DB…)", "Result back as\ntool message", "Model answers"],
           "One tool-calling round trip. The gap in the middle is where all your safety lives", kinds=[7, 3, 4, 2, 1, 6]) + r"""
#### Compare: who does what
| Step | The model | Your code |
|---|---|---|
| Decide a tool is needed | ✅ | |
| Choose arguments | ✅ (may be wrong or invalid) | |
| Validate arguments (schema + business rules) | | ✅ |
| Check the user may do this | | ✅ |
| Execute, with timeout and retries | | ✅ |
| Reply to every `tool_call_id` | | ✅ |
| Explain the result to the user | ✅ | |

#### Numbers: parallel tool calls
The model asks for two independent tools in one turn: `get_device_health` (600 ms) and `search_kb` (400 ms).
""" + gantt([("Sequential · device health", 0, 600, 5), ("Sequential · KB search", 600, 400, 5),
             ("Parallel · device health", 0, 600, 6), ("Parallel · KB search", 0, 400, 6)], 1000,
            "Sequential: 1,000 ms. Parallel: 600 ms (the longer of the two). Run independent calls with asyncio.gather") + r"""
#### 🧠 Remember
- The model only **requests** tools; your code executes them.
- Validation, permissions and idempotency go in code, never only in the prompt.
- Answer every tool call with a `role: "tool"` message carrying its `tool_call_id`, and send errors back as results so the model can recover.
"""

S2 = r"""
#### 🪨 Caveman version
> Asking the model for "an answer" is like asking someone to write you a letter: every letter looks different. A **structured output** is a **form with boxes**: name here, date here, amount here. A program can read a form; it can't reliably read letters.

#### How it really works
""" + versus("JSON mode", ["✔ always valid JSON", "✘ fields can be missing", "✘ names can be wrong: \"categry\"", "✘ types can be wrong: \"two\""],
             "Strict JSON schema", ["✔ valid JSON", "✔ exactly your fields", "✔ enums and types enforced", "✘ still can be factually wrong"],
             "Constrained decoding blocks any token that would break the schema", lk=4, rk=6) + r"""
Then add **validation** for meaning (dates in range, ID exists, amount ≤ order total) and **retry with the error message** if it fails.

#### Compare: four ways to get structured data
| Technique | Guarantees | Cost | Best for |
|---|---|---|---|
| Regex / parser | Exact, if the pattern is fixed | Free, instant | IDs, codes, dates in known formats |
| JSON mode | Parseable JSON only | 1 call | Legacy; avoid |
| Strict schema (constrained decoding) | Matches the schema | 1 call | Classification, extraction, tool args |
| Pydantic validation + retry | Business rules | +1 call on failure | Anything a program depends on |

#### Numbers: why one retry helps a lot
If a fraction \(p\) of outputs fails validation and failures were independent, then after \(r\) retries:

$$P(\text{still failing})=p^{\,r+1}\qquad p=0.05:\quad 5\%\ \xrightarrow{\ 1\text{ retry}\ }\ 0.05^{2}=0.25\%\ \xrightarrow{\ 2\text{ retries}\ }\ 0.05^{3}=0.0125\%$$

Real failures aren't fully independent (a hard input fails again), so measure it, but one retry with feedback usually removes most format failures. After that, fall back to a human or a safe default.

#### 🧠 Remember
- Use a parser where the pattern is fixed: no model needed.
- Strict schemas guarantee shape, not truth: validate meaning in code.
- Optional fields in strict mode = union with `null`, still listed in `required`.
"""

S3 = r"""
#### 🪨 Caveman version
> Think of a **board game**. The **state** is the board. Each **node** is a player who makes a move and changes some pieces. **Edges** say who plays next. The **checkpointer** takes a photo of the board after every move, so you can stop for the night (wait for a human) and continue tomorrow exactly where you were.

#### How it really works
""" + flow(["START", "classify", "diagnose\n(read-only tools)", "approval\ninterrupt() ⏸", "execute\naction", "END"],
           "A LangGraph workflow. A conditional edge after classify can skip straight to a KB answer; the approval node pauses until a human resumes it",
           kinds=[7, 1, 2, 4, 3, 7], notes=["", "router →", "", "Command(resume=…)", "", ""]) + r"""
#### Compare
| Concept | Without it | With it |
|---|---|---|
| Reducer on `messages` | Each node **overwrites** the list | `add_messages` **appends** |
| Checkpointer | A crash or pause loses the run | State saved per `thread_id` after every step |
| In-memory saver | Fine in tests | Lost on restart, not shared across replicas |
| Postgres saver | | Durable, works across replicas, can replay |
| `interrupt()` | Approval = custom polling code | Pause, show the proposal, resume with the decision |

#### Numbers: what the board looks like after each move
| After node | `messages` (with reducer) | `risk_tier` | `approved` |
|---|---|---|---|
| classify | ["PC is slow"] | – | – |
| diagnose | [… , "Disk 98% full"] | low | – |
| approval ⏸ | unchanged, paused for **3 h 12 min** | low | – |
| (resume) | | | true |
| execute | [… , "Cleared 41 GB of temp files"] | low | true |

**Gotcha:** when a paused node resumes, LangGraph runs that node **again from its first line**. Anything with side effects before `interrupt()` runs twice, so put side effects in a separate node.

#### 🧠 Remember
- State = typed dict; nodes return partial updates; reducers decide how updates merge.
- Checkpointer + `thread_id` = pause, resume, replay. Use a durable one in production.
- A resumed node restarts from the top: no side effects before `interrupt()`.
"""

S4 = r"""
#### 🪨 Caveman version
> A **workflow** is a **recipe**: step 1, step 2, step 3, same every time. An **agent** is a **chef**: you say "make dinner" and it decides the steps. Recipes are cheap and predictable; chefs handle surprises but cost more and sometimes improvise badly. Most business problems need a recipe with a few smart steps.

#### How it really works
""" + versus("Workflow (fixed path)", ["code decides the steps", "LLM used inside steps", "predictable cost and latency", "easy to test each step", "best when steps are known"],
             "Agent (model decides)", ["model decides the next step", "loops until done", "cost and steps vary", "harder to test and debug", "best for open-ended tasks"],
             "Start with a workflow. Move to an agent only when evaluation shows you need one", lk=2, rk=3) + r"""
#### Compare: the common patterns
| Pattern | What happens | Example |
|---|---|---|
| Prompt chaining | Output of step 1 → input of step 2 | Summarize ticket → draft reply |
| Routing | Classify, then send to a specialist path | Password vs hardware vs billing |
| Parallelization | Several calls at once, then combine | Check 3 policies simultaneously |
| Orchestrator–workers | One LLM splits the job, workers do parts | Research across several sources |
| Evaluator–optimizer | One drafts, another critiques, repeat | Improve a translation |
| Autonomous agent | Model loops with tools until done | Open-ended troubleshooting |

#### Numbers: why more agents isn't free
If each handoff between agents is right with probability \(p\), errors compound over \(n\) handoffs:

$$P(\text{whole chain right})=p^{\,n}\qquad 0.95^{5}\approx0.77,\quad 0.95^{10}\approx0.60$$
""" + bars([("1 step", 95, 6, "95%"), ("3 steps", 85.7, 4, "86%"), ("5 steps", 77.4, 4, "77%"), ("10 steps", 59.9, 5, "60%")],
           "Chance the whole chain is right = 0.95ⁿ. Every extra handoff must earn its place", maxv=100) + r"""
**Good reasons to split into several agents:** different permissions (the agent reading emails must not hold the payment tool), independent work that can run in parallel, or too many tools for one agent.

#### 🧠 Remember
- Known steps → workflow. Unknown steps → agent loop.
- Multi-agent adds cost, latency and compounding errors; split for privileges or parallelism.
- Always put limits on agents: max steps, max cost, deadline.
"""

S5 = r"""
#### 🪨 Caveman version
> Before USB, every device had its own plug. **MCP is USB-C for AI tools**: you build one "MCP server" for your ticketing system, and every AI app that speaks MCP can plug into it, with no custom integration each time.

#### How it really works
""" + hub("AI app (host)\n+ MCP clients", ["ITSM server\n(tools)", "Telemetry server\n(tools)", "CRM server\n(tools + resources)", "SharePoint server\n(resources)", "Local files\n(stdio)"],
          "One host, one client per server. Remote servers use Streamable HTTP with OAuth; local ones use stdio", h=320) + r"""
#### Compare: what a server can offer
| Feature | Who controls it | Example |
|---|---|---|
| **Tools** | The model decides to call them | `create_ticket`, `get_device_health` |
| **Resources** | The application chooses what to load | `kb://articles/118`, a file, a record |
| **Prompts** | The user picks them | "Summarize this ticket for handover" |
| stdio transport | Local subprocess | A server on the developer's laptop |
| Streamable HTTP | Remote service, OAuth 2.1 | A shared company ITSM server |

#### Numbers: why a standard saves work
""" + bars([("Custom integrations: 5 apps × 6 systems", 30, 5, "30 integrations"), ("With MCP: 5 clients + 6 servers", 11, 6, "11 components")],
           "Each system gets one server; each app gets MCP support once") + r"""
$$\underbrace{N\times M}_{\text{custom}}=5\times6=30\qquad\text{vs}\qquad\underbrace{N+M}_{\text{with MCP}}=5+6=11$$

**Security in one line:** a server's tool descriptions go straight into the model's context, so a malicious server can hide instructions there (tool poisoning). Only use reviewed, pinned servers, give them least privilege, and never pass the user's token straight through to other APIs.

#### 🧠 Remember
- Tools = model-controlled; resources = app-controlled; prompts = user-controlled.
- stdio for local, Streamable HTTP + OAuth for remote.
- Treat third-party MCP servers like any dependency: review, pin, sandbox.
"""

S6 = r"""
#### 🪨 Caveman version
> The model works at a **small desk**. Everything you put on the desk (instructions, tools, old chat, documents) costs money and distracts it. Put on the desk **only what this step needs**, and keep the things that never change in the **same place every time** so the provider can reuse them (caching).

#### How it really works
""" + stack([("System prompt: role, rules, output format (static)", 1), ("Tool definitions: only the ones this step needs (static per route)", 3),
             ("Retrieved documents for this question", 2), ("Summary of older turns + structured state", 4), ("The last few turns + the new user message", 6)],
            "Order the context from most stable (top) to most variable (bottom), so the cached prefix stays identical",
            title="What goes into one model call") + r"""
#### Compare: before and after context engineering
""" + bars([("Before: system prompt", 1500, 1, "1,500"), ("Before: 40 tools", 6000, 5, "6,000"), ("Before: 30 old turns", 4500, 5, "4,500"),
            ("After: system prompt", 1500, 1, "1,500"), ("After: 6 routed tools", 900, 6, "900"), ("After: summary + state", 400, 6, "400"), ("After: last 4 turns", 800, 6, "800")],
           "12,000 → 3,600 tokens per call (−70%), and better tool choice from 6 options instead of 40") + r"""
#### A system prompt skeleton
| Section | Contains |
|---|---|
| Role & goal | "You are the IT support assistant for Contoso employees." |
| Context | Who the users are, what systems exist, business hours |
| Rules (priority order) | "Never ask for passwords." "Diagnose before fixing." |
| Tool guidance | When to use each tool, what to do when one fails |
| Output | Language, length, citation format |
| Examples | 2–3 short ones, including a refusal |

Version prompts in git, log the version on every trace, and change them only with an evaluation run.

#### 🧠 Remember
- Smallest set of useful tokens per step; fewer tools; summarize history.
- Stable content first, variable last → prompt caching works.
- Prompts guide behavior; code enforces rules.
"""

NOTEBOOK = {
    "intro": """
Read this before the **Agents & orchestration** exam. It covers how a model uses tools, how to get reliable structured data, how LangGraph keeps state and pauses for humans, when to use a workflow vs an agent, what MCP is, and how to fill the model's context well.
""",
    "sections": {"1": S1, "2": S2, "3": S3, "4": S4, "5": S5, "6": S6},
}
