from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

C = []


def ch(level, title, practice, terms, md):
    C.append({"id": str(len(C) + 1), "level": level, "title": title, "practice": practice, "terms": terms, "md": md})


# ─────────────────────────────────────────────── 1 · Zero
ch(0, "Talking to an LLM from code", ["6"], {
    "model": "A program that learned from examples instead of being written rule by rule.",
    "LLM": "Large Language Model: a model trained on huge amounts of text that writes text by guessing what comes next.",
    "prompt": "Everything you send to the LLM in one request: instructions, context, the conversation so far.",
    "token": "A small piece of text (a word or part of a word). LLMs read, write and charge by tokens.",
    "API": "Application programming interface: a way for one program to call another over the network, for example to ask an LLM for an answer.",
    "JSON": "A simple text format for structured data: `{\"name\": \"Sara\", \"devices\": 2}`.",
    "system prompt": "The first message, written by you (not the user): the LLM's role, rules and output format.",
    "stateless": "Remembers nothing between calls. Each request must carry everything the LLM needs to know.",
}, r"""
#### 🪨 Caveman version
> An LLM is a **genius with no memory**. Every time you call it, you must hand it a note with the whole story so far: who it is, what the rules are, what was said, and the new question. It reads the note, writes a reply, and forgets everything.

#### How it really works
Your program calls the LLM's API with a list of messages. Each message has a **role**:
""" + flow(["system\n(your rules)", "user\n(the question)", "assistant\n(earlier replies)", "user\n(the new question)", "LLM replies\nas assistant"],
           "One request = the whole conversation so far. The API is stateless, so you resend the history every time", kinds=[3, 1, 2, 1, 6]) + r"""
```python
resp = client.chat.completions.create(
    model="gpt-4.1",
    messages=[
        {"role": "system", "content": "You are the IT help assistant. Answer in 3 sentences max."},
        {"role": "user", "content": "My laptop is slow."},
    ],
)
print(resp.choices[0].message.content)
```

#### Compare: who writes what
| Role | Written by | Example |
|---|---|---|
| system | you, the developer | "Never ask for passwords." |
| user | the person chatting | "Outlook keeps freezing." |
| assistant | the LLM (earlier turns) | "Let me check your device." |

#### Numbers: why history costs money
You pay for every token you send, on every call. A chat where each turn adds 300 tokens:

$$\text{tokens sent on turn } n \approx \text{system prompt} + 300\,n\qquad\text{turn 20: } 1{,}500+6{,}000=7{,}500\ \text{tokens}$$

Long conversations get slower and more expensive unless you trim or summarize old turns (chapter 9).

#### 🧠 Remember
- The API is stateless: every call carries the full conversation.
- The system prompt holds your rules; user and assistant messages hold the chat.
- Cost grows with everything you send, so history needs managing.
""")

# ─────────────────────────────────────────────── 2 · Basics
ch(1, "Giving the LLM tools", ["1"], {
    "tool": "A function in your program that the LLM is allowed to ask for, such as `get_device_health(device_id)`.",
    "tool calling": "The LLM replies with \"please run this tool with these arguments\" instead of text; your code runs it and sends the result back.",
    "JSON schema": "A JSON description of what a piece of data must look like: field names, types, which are required.",
    "schema": "Short for JSON schema: the agreed shape of the data.",
    "argument": "A value passed to a tool, such as the device ID.",
    "idempotent": "Safe to run twice: the second run changes nothing extra (no second refund, no duplicate ticket).",
    "timeout": "The longest your code waits for a call to finish before giving up.",
    "retry": "Calling again after a failure.",
}, r"""
#### 🪨 Caveman version
> The LLM is a smart boss who **can't leave the office**. When it needs something, it writes a note: *"call the warehouse, ask about order 991."* **You** (your code) read the note, decide whether it's allowed, make the call, and bring back the answer. The boss never touches the phone.

#### How it really works
You describe each tool to the LLM with a name, a description and a JSON schema for its arguments. The LLM may answer with a **tool call** instead of text:
""" + flow(["User asks", "LLM returns\ntool + JSON args", "Your code checks\n& runs it", "Tool / API\n(tickets, database…)", "Result back to\nthe LLM", "LLM answers"],
           "One tool-calling round trip. The checks in the middle are where your safety lives", kinds=[7, 3, 4, 2, 1, 6]) + r"""
```jsonc
// the LLM's reply: a request, not an action
{"role": "assistant", "tool_calls": [{"id": "call_a1", "function": {"name": "get_device_health", "arguments": "{\"device_id\": \"LT-4411\"}"}}]}
// your code runs it and answers that exact id
{"role": "tool", "tool_call_id": "call_a1", "content": "{\"audio_service\": \"stopped\"}"}
```

#### Compare: who does what
| Step | The LLM | Your code |
|---|---|---|
| Decide a tool is needed, choose arguments | ✅ (can be wrong) | |
| Check the arguments against the schema and business rules | | ✅ |
| Check the user may do this | | ✅ |
| Run it, with a timeout | | ✅ |
| Reply to every tool call ID | | ✅ |
| Explain the result to the user | ✅ | |

#### Numbers: two tools at once
The LLM can ask for several independent tools in one reply. Running them together:
""" + gantt([("One after another · device health", 0, 600, 5), ("One after another · KB search", 600, 400, 5),
             ("Together · device health", 0, 600, 6), ("Together · KB search", 0, 400, 6)], 1000,
            "1,000 ms in sequence vs 600 ms in parallel (the longer of the two)") + r"""
**Idempotent tools:** a network hiccup can make your code retry `create_refund`. With an idempotency key (for example a hash of conversation + order + amount), the second call returns the first refund instead of paying twice.

#### 🧠 Remember
- The LLM only **requests** tools; your code validates, authorizes and runs them.
- Answer every tool call with a `tool` message carrying its ID; send errors back as results too.
- Tools that change things in the outside world must be idempotent.
""")

# ─────────────────────────────────────────────── 3 · Basics
ch(1, "Answers a program can read", ["2"], {
    "structured output": "Making the LLM's answer follow an exact JSON schema, so code can read it reliably.",
    "JSON mode": "An older setting that only guarantees valid JSON, not your field names or types.",
    "constrained decoding": "While the LLM writes, any token that would break the schema is blocked, so the output always matches it.",
    "Pydantic": "A Python library that describes data as classes and checks (validates) that real data matches.",
    "regex": "Regular expression: a pattern for finding text with a fixed shape, like `KB\\d{7}`.",
}, r"""
#### 🪨 Caveman version
> Asking for "an answer" is like asking someone to write a letter: every letter looks different. A **structured output** is a **form with boxes**: category here, priority here, device here. A program can read a form; it can't reliably read letters.

#### How it really works
""" + versus("JSON mode", ["✔ always valid JSON", "✘ fields can be missing", "✘ names can be wrong: \"categry\"", "✘ types can be wrong: \"two\""],
             "Strict schema (constrained decoding)", ["✔ valid JSON", "✔ exactly your fields", "✔ allowed values and types enforced", "✘ can still be factually wrong"],
             "Constrained decoding blocks any token that would break the schema", lk=4, rk=6) + r"""
```python
class Triage(BaseModel):                       # Pydantic
    category: Literal["hardware", "software", "access", "network"]
    priority: int = Field(ge=1, le=4)
    device_id: str | None                       # optional = may be null, but always present

r = client.chat.completions.parse(model=M, messages=msgs, response_format=Triage)
triage = r.choices[0].message.parsed
```

#### Compare: four ways to get structured data
| Technique | Guarantees | Cost | Best for |
|---|---|---|---|
| Regex or a parser | exact, when the pattern is fixed | free, instant | IDs, codes, dates |
| JSON mode | parseable JSON only | 1 LLM call | avoid |
| Strict schema | matches the schema | 1 LLM call | categories, extraction, tool arguments |
| Pydantic check + retry with the error | your business rules | +1 call on failure | anything a program depends on |

#### Numbers: why one retry helps
If a fraction \(p\) of answers fails your checks and failures were independent, after \(r\) retries:

$$P(\text{still failing})=p^{\,r+1}\qquad p=0.05:\ 5\%\ \to\ 0.05^{2}=0.25\%\ \to\ 0.05^{3}=0.0125\%$$

Real failures repeat on hard inputs, so measure it; then fall back to a human or a safe default.

#### 🧠 Remember
- Use a regex where the pattern is fixed: no LLM needed.
- A strict schema guarantees the shape, not the truth: check meaning in code.
- One retry with the error message fixes most format failures.
""")

# ─────────────────────────────────────────────── 4 · Builder
ch(2, "From one call to an agent", ["4"], {
    "agent": "An LLM in a loop: it decides the next step, calls tools, looks at the results, and repeats until the task is done.",
    "workflow": "A fixed sequence of steps written in code, with LLM calls inside some steps.",
    "routing": "A first step that classifies the request and sends it down the right path.",
    "prompt chaining": "The output of one LLM call becomes the input of the next.",
    "orchestrator–workers": "One LLM splits a job into parts and other calls do the parts.",
    "evaluator–optimizer": "One LLM call drafts, another critiques, and they repeat until it's good enough.",
}, r"""
#### 🪨 Caveman version
> A **workflow** is a **recipe**: step 1, step 2, step 3, the same every time. An **agent** is a **chef**: you say "make dinner" and it decides the steps. Recipes are cheap and predictable; chefs handle surprises but cost more and sometimes improvise badly. Most business problems need a recipe with a few smart steps.

#### How it really works
""" + flow(["Goal", "LLM picks the\nnext step", "Call a tool", "Look at\nthe result", "Done?\nif not, loop"],
           "The agent loop. Always add limits: maximum steps, maximum cost, a deadline", kinds=[7, 3, 2, 1, 4]) + r"""
""" + versus("Workflow (code decides the path)", ["predictable steps and cost", "easy to test each step", "best when steps are known", "e.g. classify → look up → answer"],
             "Agent (the LLM decides)", ["loops until done", "cost and steps vary", "harder to test and debug", "best for open-ended tasks"],
             "Start with a workflow; move to an agent only when tests show you need one", lk=2, rk=3) + r"""
#### Compare: common patterns, simplest first
| Pattern | What happens | Example |
|---|---|---|
| Prompt chaining | step 1's output feeds step 2 | summarize ticket → draft reply |
| Routing | classify, then a specialist path | password vs hardware vs billing |
| Parallel calls | several calls at once, then combine | check 3 policies at the same time |
| Orchestrator–workers | split the job, workers do parts | research across several sources |
| Evaluator–optimizer | draft, critique, repeat | polish a translation |
| Agent | LLM loops with tools until done | open-ended troubleshooting |

#### Numbers: what a workflow costs vs an agent
A ticket handled by a workflow: **2 LLM calls**, always. The same ticket handled by an agent: **3 to 12 calls**, depending on how it explores. At about 2,000 tokens per call, that's 4,000 tokens vs up to 24,000.

#### 🧠 Remember
- Known steps → workflow. Unknown steps → agent loop.
- Agents need limits: steps, cost, time.
- Pick the simplest pattern that passes your tests.
""")

# ─────────────────────────────────────────────── 5 · Builder
ch(2, "Keeping state with LangGraph", ["3"], {
    "LangGraph": "A Python library for building workflows and agents as graphs of steps with saved state.",
    "graph state": "The shared data a LangGraph run carries from step to step, such as messages, the ticket ID and the diagnosis.",
    "node": "One step in the graph: a Python function that reads the state and returns updates.",
    "edge": "An arrow saying which node runs next. A *conditional edge* picks the next node from the state.",
    "reducer": "A rule for merging a node's update into the state, for example \"append to the list\" instead of \"replace it\".",
    "checkpointer": "The part that saves the state after every step, so a run can pause, resume after a restart, or be replayed.",
    "thread ID": "The name of one saved run (one conversation or one ticket), used to find its checkpoints.",
}, r"""
#### 🪨 Caveman version
> Think of a **board game**. The **state** is the board. Each **node** is a player who makes a move and changes some pieces. **Edges** say who plays next. The **checkpointer** takes a photo of the board after every move, so you can stop for the night and continue tomorrow exactly where you were.

#### How it really works
""" + flow(["START", "classify", "diagnose", "approval", "execute", "END"],
           "A small graph. A conditional edge after classify can skip straight to an answer from the help articles",
           kinds=[7, 1, 2, 4, 3, 7], notes=["", "conditional edge", "", "", "", ""]) + r"""
```python
class State(TypedDict):
    messages: Annotated[list, add_messages]   # reducer: append, don't replace
    ticket_id: str

g = StateGraph(State)
g.add_node("classify", classify); g.add_node("diagnose", diagnose)
g.add_conditional_edges("classify", route, ["diagnose", "answer_from_kb"])
graph = g.compile(checkpointer=PostgresSaver.from_conn_string(DB))
graph.invoke({"messages": [("user", "PC is slow")]}, {"configurable": {"thread_id": "ticket-123"}})
```

#### Compare
| Choice | What happens |
|---|---|
| No reducer on `messages` | each node **overwrites** the list: earlier messages vanish |
| `add_messages` reducer | each node **appends** |
| No checkpointer | a crash loses the run; no pausing |
| In-memory checkpointer | fine in tests; lost on restart, not shared across servers |
| Postgres checkpointer | durable, shared, replayable |

#### Numbers: the board after each move
| After node | `messages` (with reducer) | `risk` |
|---|---|---|
| classify | ["PC is slow"] | – |
| diagnose | […, "Disk 98% full"] | low |
| execute | […, "Cleared 41 GB of temp files"] | low |

#### 🧠 Remember
- Nodes read the state and return updates; reducers decide how updates merge.
- Conditional edges are plain code you can test on their own.
- Checkpointer + thread ID = pause, resume, replay. Use a durable one in production.
""")

# ─────────────────────────────────────────────── 6 · Pro
ch(3, "Pausing for a human", ["3"], {
    "human-in-the-loop": "A design where a person approves, corrects or completes a step before the agent continues.",
    "interrupt()": "LangGraph's way to pause a run inside a node and wait for outside input (`interrupt(...)`), resumed later with `Command(resume=...)`.",
    "side effect": "Anything a step does to the outside world: sending an email, running a script, writing to a database.",
}, r"""
#### 🪨 Caveman version
> Before the robot presses a big red button, it **stops and asks** a person. Everything it knows is saved (the checkpointer's photo), so it can wait hours. When the person answers, the robot picks the game back up.

#### How it really works
""" + flow(["diagnose", "propose\nan action", "approval node:\ninterrupt() ⏸", "person decides\n(minutes or hours)", "Command(resume=\n\"approve\")", "execute"],
           "The run pauses inside the approval node; the state waits in the checkpointer under its thread ID", kinds=[2, 3, 4, 7, 1, 6]) + r"""
**The gotcha:** when a paused node resumes, LangGraph runs that node **again from its first line**. Anything before `interrupt()` runs twice:
""" + versus("Side effect before the pause", ["def approve(state):", "    run_remote_action(...)   # runs twice!", "    ok = interrupt(\"Did it work?\")", "    return {\"ok\": ok}"],
             "Side effect in its own node", ["def run_fix(state):   # node 1, runs once", "    run_remote_action(...)", "def confirm(state):   # node 2", "    ok = interrupt(\"Did it work?\")"],
             "Keep nodes that interrupt free of side effects (and make tools idempotent anyway)", lk=5, rk=6) + r"""
#### Compare: approval designs
| Design | Survives a restart? | Notes |
|---|---|---|
| Poll a database in a loop | if you code it | lots of custom glue |
| `interrupt()` + durable checkpointer | ✅ | the standard LangGraph way |
| Ask in the chat and hope | ❌ | no real gate |

#### Numbers
A real approval: paused at 10:41, approved at 13:53 (**3 h 12 min**), the server restarted twice in between, and the run continued from the saved checkpoint.

#### 🧠 Remember
- Pause with `interrupt()`, resume with `Command(resume=...)` and the same thread ID.
- A resumed node restarts from its first line: no side effects before the pause.
- Human approval needs a durable checkpointer.
""")

# ─────────────────────────────────────────────── 7 · Pro
ch(3, "Many agents working together", ["4"], {
    "multi-agent system": "Several agents, each with its own instructions and tools, that pass work to each other.",
    "supervisor": "An agent (or plain code) that decides which other agent handles each part of a task.",
    "handoff": "Passing the task, and the needed information, from one agent to another.",
}, r"""
#### 🪨 Caveman version
> One cook can run a small kitchen. A big kitchen has a **head chef** (supervisor) who hands tasks to the grill cook and the pastry cook. That helps when jobs really differ, but every handoff is a chance to drop the plate.

#### How it really works
""" + hub("Supervisor\n(code or LLM)", ["Triage agent\n(no tools)", "Diagnosis agent\n(read-only tools)", "Fix agent\n(allow-listed actions)", "Writer agent\n(replies)"],
          "Each agent gets its own short instructions, its own tools and its own permissions", kinds=[1, 2, 4, 6], h=280) + r"""
#### Compare: good and bad reasons to split
| Reason | Split? |
|---|---|
| Parts need different permissions (the agent reading emails must not hold the payment tool) | ✅ |
| Independent work that can run at the same time | ✅ |
| One agent has too many tools to choose from reliably | ✅ |
| "Multi-agent sounds more advanced" | ❌ |

#### Numbers: every handoff can fail
If each step is right with probability \(p\), a chain of \(n\) steps is right with probability:

$$P(\text{whole chain right})=p^{\,n}$$
""" + bars([("1 step", 95, 6, "95%"), ("3 steps", 85.7, 4, "86%"), ("5 steps", 77.4, 4, "77%"), ("10 steps", 59.9, 5, "60%")],
           "With p = 0.95 per step. Every extra handoff must earn its place", maxv=100) + r"""
#### 🧠 Remember
- Split for permissions, parallel work or too many tools, not for style.
- Errors compound across handoffs.
- Prefer a supervisor in code with typed handoffs over free-form agent chat.
""")

# ─────────────────────────────────────────────── 8 · Pro
ch(3, "MCP: one plug for every tool", ["5"], {
    "MCP": "Model Context Protocol: an open standard for connecting AI applications to tools and data, so one integration works with many apps.",
    "MCP server": "A small program that offers tools, resources and prompts for one system (for example the ticketing system).",
    "MCP host": "The AI application (a chat app, an IDE, your agent) that connects to MCP servers through MCP clients.",
    "resource": "In MCP, a piece of data a server offers for context, such as a file or a help article, chosen by the application.",
    "stdio": "Standard input/output: the host starts a local server as a subprocess and they talk through its input and output streams.",
    "Streamable HTTP": "The MCP transport for remote servers, over normal web requests.",
    "OAuth": "The standard way to give an app a limited, temporary pass instead of a password.",
    "tool poisoning": "Hiding instructions inside a tool's description so the LLM follows them.",
}, r"""
#### 🪨 Caveman version
> Before USB, every device had its own plug. **MCP is USB-C for AI tools**: build one MCP server for your ticketing system, and every AI app that speaks MCP can plug into it, with no custom integration each time.

#### How it really works
""" + hub("MCP host\n(AI app)", ["Ticketing server\n(tools)", "Device-health server\n(tools)", "CRM server\n(tools + resources)", "SharePoint server\n(resources)", "Local files\n(stdio)"],
          "One MCP client per server. Remote servers use Streamable HTTP with OAuth; local ones use stdio", h=320) + r"""
```python
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("itsm")

@mcp.tool()
def get_ticket(ticket_id: str) -> dict:
    "Read one ticket. Read-only."
    return itsm.get(ticket_id)

mcp.run()            # stdio by default; transport="streamable-http" for remote
```

#### Compare: what a server can offer
| Feature | Who picks it | Example |
|---|---|---|
| Tools | the LLM | `create_ticket`, `get_device_health` |
| Resources | the application | a help article, a file |
| Prompts | the user | "Summarize this ticket for handover" |

#### Numbers: why a standard saves work
$$\underbrace{N\times M}_{\text{custom}}=5\times6=30\qquad\text{vs}\qquad\underbrace{N+M}_{\text{with MCP}}=5+6=11$$

5 apps and 6 systems: 30 custom integrations, or 11 components with MCP.

**Security:** tool descriptions go straight into the LLM's context, so a malicious server can hide orders there (tool poisoning). Use only reviewed, version-pinned servers, give them least access, and never forward the user's token to other APIs as-is.

#### 🧠 Remember
- Tools are picked by the LLM, resources by the app, prompts by the user.
- stdio for local servers; Streamable HTTP + OAuth for remote ones.
- Treat third-party MCP servers like any dependency: review, pin, sandbox.
""")

# ─────────────────────────────────────────────── 9 · Hero
ch(4, "Context engineering", ["6"], {
    "context window": "The maximum number of tokens the LLM can take in one request, prompt and answer together.",
    "context engineering": "Choosing exactly what goes into each request so the LLM has what it needs and nothing that distracts it.",
    "prompt caching": "The provider reuses the work for a prompt start it saw recently, making repeated prefixes cheaper and faster.",
    "temperature": "A setting for how random the LLM's word choices are; low values (0–0.2) give steady, repeatable answers.",
}, r"""
#### 🪨 Caveman version
> The LLM works at a **small desk**. Everything you put on it (rules, tools, old chat, documents) costs money and distracts it. Put on the desk **only what this step needs**, and keep the things that never change in the **same place every time** so the provider can reuse them.

#### How it really works
""" + stack([("System prompt: role, rules, output format (never changes)", 1), ("Tool descriptions: only the ones this step needs", 3),
             ("Documents found for this question", 2), ("Summary of older turns + key facts (device, ticket)", 4), ("The last few turns + the new message", 6)],
            "Stable content first, changing content last: the stable start can be reused by prompt caching",
            title="What goes into one request") + r"""
#### Numbers: before and after
""" + bars([("Before: system prompt", 1500, 1, "1,500"), ("Before: 40 tools", 6000, 5, "6,000"), ("Before: 30 old turns", 4500, 5, "4,500"),
            ("After: system prompt", 1500, 1, "1,500"), ("After: 6 relevant tools", 900, 6, "900"), ("After: summary + facts", 400, 6, "400"), ("After: last 4 turns", 800, 6, "800")],
           "12,000 → 3,600 tokens per request (−70%), and better tool choice among 6 options instead of 40") + r"""
#### A system prompt skeleton
| Section | Contains |
|---|---|
| Role & goal | "You are the IT support assistant for Contoso employees." |
| Context | who the users are, which systems exist, business hours |
| Rules, in priority order | "Never ask for passwords." "Check the device before suggesting a fix." |
| Tool guidance | when to use each tool, what to do when one fails |
| Output | language, length, how to show sources |
| Examples | 2–3 short ones, including a refusal |

Keep prompts in git, record the prompt version with every request, use a low temperature for steps a program reads, and change prompts only after re-running your saved test questions.

#### 🧠 Remember
- Smallest set of useful tokens per step; fewer tools; summarize old turns.
- Stable content first so prompt caching works; the context window is a budget, not a target.
- Prompts guide behavior; code enforces rules.
""")

NOTEBOOK = {
    "intro": """
Start here even if you've only used chat apps. Each chapter builds on the last: first how a program talks to a language system, then how it asks your code to do things, keeps memory, pauses for people, works in teams, and plugs into company systems. New words are explained in a box at the top of the chapter where they first appear.
""",
    "chapters": C,
}
