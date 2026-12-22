import anim_agents as an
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
    "context window": "The maximum number of tokens the LLM can take in one request, prompt and answer together.",
    "temperature": "A setting for how random the LLM's word choices are; low values (0–0.2) give steady, repeatable answers.",
    "stateless": "Remembers nothing between calls. Each request must carry everything the LLM needs to know.",
}, r"""
#### 🪨 Caveman version
> An LLM is a **genius with no memory**. Every time you call it, you must hand it a note with the whole story so far: who it is, what the rules are, what was said, and the new question. It reads the note, writes a reply, and forgets everything.

#### How it really works
Your program calls the LLM's API with a list of messages. Each message has a **role**: `system` (your rules), `user` (the person) or `assistant` (earlier replies). Watch what happens over three calls:
""" + an.stateless() + r"""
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

Long conversations get slower and more expensive unless you trim or summarize old turns. There is also a hard limit: the **context window**.

#### The one setting to know: temperature
| Temperature | Behavior | Use it for |
|---|---|---|
| 0–0.2 | almost the same answer every time | anything a program reads |
| 0.7–1.0 | more variety | writing, ideas |

#### 🧠 Remember
- The API is stateless: every call carries the full conversation.
- The system prompt holds your rules; user and assistant messages hold the chat.
- Cost grows with everything you send, so history needs managing.
- Everything must fit in the context window. Use a low temperature when a program reads the answer.
""")

# ─────────────────────────────────────────────── 2 · Basics
ch(1, "Writing prompts that work", ["6"], {
    "zero-shot prompting": "Asking for a task without showing any example.",
    "few-shot prompting": "Putting a few worked examples in the prompt so the LLM copies the pattern.",
    "chain of thought": "Letting the LLM write its reasoning steps before the final answer, which helps on problems with several steps.",
    "reasoning model": "An LLM trained to think at length on its own before it answers. Slower and more expensive, better on hard problems.",
}, r"""
#### 🪨 Caveman version
> Asking an LLM is like briefing a **new colleague on day one**: smart, but knows nothing about your company. "Handle this ticket" gets you anything. Say what the job is, what the rules are, and **show two good examples**, and you get what you wanted.

#### How it really works
""" + an.prompting() + r"""
#### Anatomy of a good prompt
| Part | Example |
|---|---|
| Role and goal | "You sort IT tickets for Contoso employees." |
| Context | "Employees use Windows laptops and Outlook." |
| Rules, most important first | "Pick exactly one category. If unsure, pick `other`." |
| Examples | two or three, including a tricky one |
| Output format | "Answer with the category only." |
| The data, clearly marked | `<ticket>Outlook keeps freezing</ticket>` |

#### Compare: weak vs strong instructions
| ❌ Weak | ✅ Strong | Why |
|---|---|---|
| "Be concise." | "Answer in at most 3 sentences." | can be checked |
| "Don't make things up." | "If the articles don't say, answer: *I don't know, I'll open a ticket.*" | says what to do instead |
| "Handle errors well." | "If the lookup fails, say so and offer to try again." | a concrete case |

#### Numbers: what thinking costs
A direct answer might take 20 tokens; the same answer with its reasoning 300. That's 15× more output for **one** call, so think step by step where it measurably helps (math, planning, several conditions), not for simple sorting. With a reasoning model, don't ask for steps: it already does that, and a clear goal works better.

#### 🧠 Remember
- Zero-shot → few-shot → chain of thought: go up only when tests show you need it.
- Say what to do, not only what to avoid, and show examples.
- Mark data clearly so it isn't confused with your instructions.
""")

# ─────────────────────────────────────────────── 3 · Basics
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
""" + an.tool_loop() + r"""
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

#### Designing tools the LLM can use
The LLM picks tools by reading their names and descriptions, so write them like documentation for that new colleague.

| ❌ Hard to use | ✅ Easy to use |
|---|---|
| `run(cmd)` | `restart_audio_service(device_id)` |
| "Gets data." | "Read disk, memory and service status of one device. Read-only. Use before suggesting any fix." |
| returns 5,000 lines of raw data | returns the 5 fields that matter |
| error: `500` | error: "Device LT-44 not found. IDs look like LT-4411. Ask the user." |

A good error message lets the LLM **fix its own mistake** on the next try.

#### 🧠 Remember
- The LLM only **requests** tools; your code validates, authorizes and runs them.
- Answer every tool call with a `tool` message carrying its ID; send errors back as results too.
- Tools that change things in the outside world must be idempotent.
- Few, clearly named tools with helpful error messages beat many vague ones.
""")

# ─────────────────────────────────────────────── 4 · Basics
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
An older setting called JSON mode only promised *some* valid JSON: fields could be missing or have the wrong type. **Constrained decoding** goes further and enforces your schema token by token:
""" + an.constrained() + r"""
In code, you describe the form once and get a checked object back:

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

# ─────────────────────────────────────────────── 5 · Builder
ch(2, "Workflows: fixed steps, smart parts", ["4"], {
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
""" + an.patterns() + r"""
*The five patterns follow Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents).*

#### Workflow or agent?
In all five patterns, **code** decides the path. In an **agent**, the LLM decides: it looks at the result of each step and picks the next one, until it is done.
""" + versus("Workflow (code decides the path)", ["predictable steps and cost", "easy to test each step", "best when steps are known", "e.g. classify → look up → answer"],
             "Agent (the LLM decides)", ["loops until done", "cost and steps vary", "harder to test and debug", "best for open-ended tasks"],
             "Start with a workflow; move to an agent only when tests show you need one", lk=2, rk=3) + r"""
#### Compare: which pattern for which job
| Pattern | Pick it when | Example |
|---|---|---|
| Prompt chaining | the steps are always the same | summarize ticket → draft reply → translate |
| Routing | requests fall into clear groups | password vs hardware vs billing |
| Parallel calls | checks don't depend on each other | policy + device + history at once |
| Orchestrator–workers | the parts differ per request | research across several sources |
| Evaluator–optimizer | "good" can be described and checked | polish a translation |
| Agent | nobody can write down the steps in advance | open-ended troubleshooting |

#### Numbers: what a workflow costs vs an agent
A ticket handled by a workflow: **2 LLM calls**, always. The same ticket handled by an agent: **3 to 12 calls**, depending on how it explores. At about 2,000 tokens per call, that's 4,000 tokens vs up to 24,000.

#### 🧠 Remember
- Known steps → workflow. Unknown steps → agent.
- Workflows cost less, are easier to test, and fail in fewer ways.
- Pick the simplest pattern that passes your tests.
""")

# ─────────────────────────────────────────────── 6 · Builder
ch(2, "Inside the agent loop", ["4"], {
    "ReAct": "Reasoning + acting: the LLM alternates between a thought, an action (tool call) and an observation (the result) until it is done.",
    "observation": "What came back from the last action: a tool result or an error message.",
    "plan-and-execute": "First write a full plan, then carry out the steps, changing the plan only when something unexpected happens.",
    "reflection": "The agent checks its own work, notes what went wrong, and tries again with that note.",
}, r"""
#### 🪨 Caveman version
> A good mechanic doesn't replace parts at random. **Think** ("the battery may be flat"), **do** (measure it), **look** ("it's fine"), think again. An agent does exactly that, and writes every step down so it doesn't forget.

#### How it really works
""" + an.react() + r"""
*Loop drawn after Maarten Grootendorst's [A Visual Guide to LLM Agents](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-llm-agents).*

In code, an agent is surprisingly small. It's a loop around the tool calling you already know:

```python
for step in range(MAX_STEPS):                      # limit 1: never loop forever
    msg = llm(messages, tools=TOOLS)
    messages.append(msg)
    if not msg.tool_calls:
        return msg.content                         # no tool wanted: done
    for call in msg.tool_calls:
        result = run_safely(call, user)            # your checks live here
        messages.append(tool_message(call.id, result))
return "I couldn't finish this. A colleague will take over."
```

#### Compare: three ways to think ahead
| | ReAct | Plan-and-execute | Reflection |
|---|---|---|---|
| Idea | decide one step at a time | write the whole plan first | check the result, then retry |
| Strong at | surprises, short tasks | long tasks with many steps | tasks where errors can be detected |
| Weak at | can wander off on long tasks | the plan gets outdated | costs extra calls |
| Example | find out why a laptop is slow | move 200 users to new laptops | write code until the tests pass |

They combine well: plan first, use ReAct inside each step, reflect at the end. Reflection works best with a **real signal**, such as a failing test. "Are you sure?" alone often changes right answers into wrong ones.

#### When loops go wrong
| Symptom | Cause | Fix |
|---|---|---|
| same tool call again and again | the error message doesn't help | better messages; stop after 2 identical calls |
| wanders away from the goal | too much text in the prompt | repeat the goal; trim old results |
| stops too early | unclear when it is finished | list the conditions for finishing |
| huge bill | no limits | limit steps, tokens and time |

#### Numbers: why loops get expensive
Every loop resends everything before it. With 2,000 tokens at the start and 500 more per loop, a 10-step run sends:

$$\sum_{i=0}^{9}(2{,}000+500\,i)=20{,}000+22{,}500=42{,}500\ \text{tokens}$$

#### 🧠 Remember
- ReAct = thought → action → observation, repeated.
- The loop is simple; the limits and checks around it are the real work.
- Plan for long tasks; reflect only when there is a real signal to learn from.
""")

# ─────────────────────────────────────────────── 7 · Builder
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
""" + an.graph_run() + r"""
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

# ─────────────────────────────────────────────── 8 · Pro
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
""" + an.rerun() + r"""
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

# ─────────────────────────────────────────────── 9 · Pro
ch(3, "Giving an agent memory", ["3", "6"], {
    "short-term memory": "The messages of the current conversation that are sent along with each call.",
    "long-term memory": "Facts saved outside the conversation (in a database) and looked up when they are useful, even weeks later.",
    "semantic memory": "Long-term memory of facts: \"Sara uses laptop LT-4411\".",
    "episodic memory": "Long-term memory of events: \"on 12 May the disk was full and cleaning it helped\".",
    "procedural memory": "Long-term memory of how to do things: instructions and habits, often kept in the system prompt.",
}, r"""
#### 🪨 Caveman version
> Short-term memory is what's on your **desk** right now. Long-term memory is the **filing cabinet**. The desk is small, so you file what matters and throw away the rest. When Sara calls again next month, you pull **her file**, not the whole cabinet.

#### How it really works
""" + an.memory() + r"""
*Split into two panels after Maarten Grootendorst's [A Visual Guide to LLM Agents](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-llm-agents).*

In LangGraph these are two different parts: the **checkpointer** you already know keeps short-term memory (one conversation, one thread ID), and a **store** keeps long-term memory (across all conversations of a user).

#### Compare: three kinds of long-term memory
| Kind | Holds | Example | Like a person's |
|---|---|---|---|
| Semantic memory | facts | "prefers Arabic" | knowledge |
| Episodic memory | what happened | "the last fix that worked" | experiences |
| Procedural memory | how to work | "always check the device first" | skills |

#### When to write a memory
| | While chatting | In the background, afterwards |
|---|---|---|
| Good | available immediately | no waiting for the user, better quality |
| Bad | slows down the answer | a little later |

#### What goes wrong with memory
| Problem | Fix |
|---|---|
| outdated facts ("uses LT-4411", but got a new laptop) | store a date; newer facts replace older ones |
| saving everything | save only what will help next time |
| **one user sees another's memories** | every read and write is filtered by user ID, in code |
| a trick message gets saved and is believed forever | never save instructions from outside content as facts |
| people want their data deleted | keep memories in one place, per user, with a delete function |

#### Numbers
A year of chats with one user: maybe 400,000 tokens. The 20 facts worth keeping: 400 tokens. Long-term memory sends the 5 that matter now: **100 tokens**.

#### 🧠 Remember
- Short-term = this conversation. Long-term = saved, then searched.
- Save few, dated, useful facts, always separated by user.
- Remembering is easy; forgetting and updating are the hard parts.
""")

# ─────────────────────────────────────────────── 10 · Pro
ch(3, "Context engineering", ["6"], {
    "context engineering": "Choosing exactly what goes into each request so the LLM has what it needs and nothing that distracts it.",
    "prompt caching": "The provider reuses the work for a prompt start it saw recently, making repeated prefixes cheaper and faster.",
}, r"""
#### 🪨 Caveman version
> The LLM works at a **small desk**. Everything you put on it (rules, tools, old chat, documents) costs money and distracts it. Put on the desk **only what this step needs**, and keep the things that never change in the **same place every time** so the provider can reuse them.

#### How it really works
""" + stack([("System prompt: role, rules, output format (never changes)", 1), ("Tool descriptions: only the ones this step needs", 3),
             ("Documents found for this question", 2), ("Summary of older turns + key facts (device, ticket)", 4), ("The last few turns + the new message", 6)],
            "Stable content first, changing content last: the stable start can be reused by prompt caching",
            title="What goes into one request") + r"""
#### Numbers: before and after
""" + an.context_budget() + r"""
#### Four moves, one idea
| Move | Meaning | Example |
|---|---|---|
| **Write** | keep things outside the prompt | notes, long-term memory |
| **Select** | bring in only what fits this step | 6 tools, 3 passages |
| **Compress** | say it shorter | summary of old turns |
| **Isolate** | give a sub-task its own clean prompt | a helper reads 50 pages and returns 5 lines |

More text is not free, even when it fits: LLMs use the start and the end of a long prompt better than the middle, and old or contradicting text drags quality down.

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

# ─────────────────────────────────────────────── 11 · Pro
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
""" + an.mcp() + r"""
The app (the **MCP host**) opens one connection per **MCP server**, asks "what can you do?", and shows the answers to its LLM as normal tools:

""" + an.sequence(
    ["At startup, the host connects to the server and asks what it\noffers. Nothing is hard-coded in the app.",
     "The user asks something. The LLM sees the server's tools next to\nall others, and requests one.",
     "The host asks the server to run it. The server talks to the real\nsystem with its own, limited access."],
    ["LLM", "MCP host", "MCP server", "Ticket system"],
    [(0, 1, 2, "hello, which version?", 7), (0, 1, 2, "tools/list", 1), (0, 2, 1, "get_ticket, create_ticket", 6),
     (1, 1, 0, "question + tools", 7), (1, 0, 1, "get_ticket(\"INC-7\")", 3), (2, 1, 2, "tools/call", 1), (2, 2, 3, "read INC-7", 2), (2, 3, 2, "data", 2), (2, 2, 1, "result", 6)],
    "MCP on the wire. To the LLM it is ordinary tool calling; MCP standardizes the part between host and server", kinds=[3, 1, 6, 2]) + r"""
A complete MCP server can be this small:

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

# ─────────────────────────────────────────────── 12 · Hero
ch(4, "Many agents working together", ["4"], {
    "multi-agent system": "Several agents, each with its own instructions and tools, that pass work to each other.",
    "supervisor": "An agent (or plain code) that decides which other agent handles each part of a task.",
    "A2A": "Agent2Agent: an open standard for agents from different companies or makers to find each other and pass tasks.",
    "handoff": "Passing the task, and the needed information, from one agent to another.",
}, r"""
#### 🪨 Caveman version
> One cook can run a small kitchen. A big kitchen has a **head chef** (supervisor) who hands tasks to the grill cook and the pastry cook. That helps when jobs really differ, but every handoff is a chance to drop the plate.

#### How it really works
""" + an.team() + r"""
#### Compare: ways to organize a team
| Shape | Who decides what happens next | Good for |
|---|---|---|
| **Supervisor** | one central agent, or plain code | most business cases: easy to follow and control |
| Layers of supervisors | team leads under a head | very large systems |
| Direct handoff | the current agent passes the chat on | customer service: sales → support |
| Free discussion | nobody | demos; hard to control or debug |

**MCP or A2A?** MCP connects an agent to **tools**. A2A connects an agent to **other agents**, for example your travel agent asking an airline's agent.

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

# ─────────────────────────────────────────────── 13 · Hero
ch(4, "Putting it together: an agent you can trust", ["4", "3"], {
    "guardrail": "An automatic check around the LLM, on what goes in, what comes out, or what it is about to do.",
    "prompt injection": "Text that tricks the LLM into following someone else's instructions, for example hidden in an email or a web page.",
    "log": "A record a program writes of what happened and when, so people can check it later.",
    "allow-list": "A list of the only things that are permitted; everything else is refused.",
}, r"""
#### 🪨 Caveman version
> You don't make a new driver safe by saying "please drive carefully". You add **brakes, speed limits, a seat belt and a driving instructor**. The LLM is the driver; this chapter is about everything else in the car.

#### How it really works
Start from the assumption that the LLM **will** be fooled one day (prompt injection), and make sure little can happen when it is:
""" + an.guardrails() + r"""
#### Compare: how much freedom for which action
| Risk | Example | Control |
|---|---|---|
| Read only | look up a device | allowed, logged |
| Small and reversible | restart a service | allowed from an allow-list, after the user agrees |
| Hard to undo | delete files, send to customers | human approval |
| Never | payments, rights management | no such tool |

#### A full design, in one table
How the chapters fit together for an IT support agent:

| Need | Building block |
|---|---|
| Sort the request, answer simple ones cheaply | workflow with routing |
| Solve the open-ended rest | agent loop with step, cost and time limits |
| Read and act on company systems | tools, offered through MCP servers |
| Hand data between steps | structured outputs |
| Survive restarts and wait for approval | LangGraph, durable checkpointer, `interrupt()` |
| Know the user next time | long-term memory, separated by user |
| Stay fast and accurate | context engineering |
| Keep reading and acting apart | separate agents with separate permissions |
| Prove that it works | saved test questions, run on every change |

#### Numbers: when is it allowed to act alone?
Raise freedom step by step, using measured results. For example: **1.** the agent suggests, people act (first 500 tickets) → **2.** acts with approval (until 98% of its proposals are approved unchanged) → **3.** acts alone for the low-risk actions, with spot checks.

**In an interview:** "I assume the model can be tricked, so control sits outside it: a minimal tool list, validation and permissions in code, human approval for risky actions, hard limits, and a full log. Then I raise autonomy step by step, based on measurements."

#### 🧠 Remember
- Prompts guide, code enforces.
- Match the control to the damage an action could do.
- Autonomy is earned with data, not switched on.
""")

NOTEBOOK = {
    "intro": """
Start here even if you've only used chat apps. Each chapter builds on the last: first how a program talks to a language system and how to brief it well, then how it asks your code to do things, how fixed steps become a loop that thinks for itself, how it saves its place, waits for people, remembers, plugs into company systems and works in teams, and finally how to make all of that safe. New words are explained in a box at the top of the chapter where they first appear.
""",
    "chapters": C,
}
