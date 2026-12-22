from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "agents", "short": "Agents", "name": "Agents & orchestration", "icon": "🤖",
    "blurb": "Building agents that complete real workflows: tool and function calling, structured outputs, state and orchestration with LangGraph, workflows vs agents and multi-agent design, the Model Context Protocol, and prompt and context engineering.",
    "note": "Written as interview practice; framework behavior is described as of the 2025–2026 releases, with links to the docs.",
    "sections": [
        ("1", "Tool & function calling"),
        ("2", "Structured outputs"),
        ("3", "State & orchestration (LangGraph)"),
        ("4", "Workflows, agents & multi-agent"),
        ("5", "Model Context Protocol (MCP)"),
        ("6", "Prompt & context engineering"),
    ],
}

TOOL_LOOP = '''
```python
resp = client.chat.completions.create(model=M, messages=msgs, tools=TOOLS)
msg = resp.choices[0].message
msgs.append(msg)
for call in msg.tool_calls or []:
    args = json.loads(call.function.arguments)
    result = TOOL_IMPL[call.function.name](**args)
    msgs.append({"role": "user", "content": json.dumps(result)})   # ← here
resp = client.chat.completions.create(model=M, messages=msgs, tools=TOOLS)
```
'''

STATE_BUG = '''
```python
class State(TypedDict):
    messages: list          # ← no reducer
    ticket_id: str

def diagnose(state: State):
    return {"messages": [AIMessage("Disk is 98% full")]}

def plan_fix(state: State):
    return {"messages": [AIMessage("Clear temp files")]}
```
'''

INTERRUPT_CODE = '''
```python
def apply_fix(state):
    audit.log("fix_requested", state["ticket_id"])      # (1)
    run_remote_action(state["device"], "restart_audio") # (2)
    ok = interrupt({"question": "Did the fix work?"})   # (3)
    return {"resolved": ok}
```
'''

QUESTIONS = [
    # 1 ─ Tool calling
    yesno("1", "Answer Yes or No for each statement about tool (function) calling with a chat-completions style API.",
        [("The model executes the tool itself and returns the tool's result.", False),
         ("The model returns the tool name and JSON arguments; your code runs the tool and sends the result back.", True),
         ("The model can ask for several tool calls in one turn (parallel tool calls).", True),
         ("Tool descriptions and parameter descriptions affect which tool the model picks and how it fills arguments.", True)],
        """
- **The model never runs anything.** It outputs a *request*: a tool name plus arguments. Your application decides whether to run it, runs it, and sends the result back. That gap is where you put validation, permissions and approvals.
- **Parallel tool calls: Yes.** One assistant message can hold several `tool_calls`. Run independent ones concurrently and answer every one.
- **Descriptions are prompt text.** Clear names, when-to-use guidance, examples and enums in the JSON schema improve tool choice more than most prompt tweaks.
"""),

    single("1", "This loop fails on the second API call with a 400 error. What is wrong?" + TOOL_LOOP,
        ["*Tool results need `role: \"tool\"` and the matching `tool_call_id`, one message per call.",
         "The assistant message with the tool calls must not be appended to the history before the tool results.",
         "`tools=TOOLS` must be removed from the second call.",
         "`json.loads` is wrong here, because the arguments already arrive as a Python dict and not as text."],
        """
**Every tool call needs a reply** of the form `{"role": "tool", "tool_call_id": call.id, "content": "..."}`. The API checks that each `tool_calls[].id` in the assistant message is answered before the next model turn. A `user` message doesn't count.

**Why the others are wrong**
- The assistant message (with its `tool_calls`) **must** be in the history before the tool messages.
- Keeping `tools` on the next call is normal; the model may need another tool.
- In this API, `function.arguments` is a **JSON string**, so `json.loads` is right. Validate it too (for example with Pydantic), because without strict mode the model can produce invalid or extra arguments.
"""),

    multi("1", "An agent has a `create_refund(order_id, amount)` tool. Which THREE safeguards belong in your code rather than in the prompt?",
        ["*Validate the arguments against a schema and business rules (amount ≤ order total, order belongs to this customer).",
         "*Check that the signed-in user is allowed to refund this order before running the tool.",
         "*Use an idempotency key so a retried call can't refund twice.",
         "Add \"never refund more than the order total\" to the system prompt and trust the model.",
         "Raise the temperature so the model double-checks its arguments."],
        """
**Prompts are guidance; code is enforcement.** Anything with money, data or side effects needs deterministic checks the model can't talk its way past:

- **Validation:** schema plus business rules on every argument.
- **Authorization:** the tool runs with the *user's* permissions, not a super-user service account. Prompt injection can make the model *ask* for anything.
- **Idempotency:** retries happen (timeouts, a model repeating a call). An idempotency key, such as a hash of conversation, order and amount, prevents double refunds.

**Why the others are wrong:** a prompt rule helps but can be bypassed; temperature has nothing to do with checking.
"""),

    # 2 ─ Structured outputs
    single("2", "You use JSON-schema structured outputs in strict mode. Which schema detail matters most?",
        ["*Every property must be in `required`, with `additionalProperties: false`; optional means a union with `null`.",
         "Optional fields should simply be left out of `required`.",
         "Nothing special: strict mode only checks that the output is valid JSON.",
         "You must also set temperature to 0, or the schema isn't enforced."],
        """
**Strict structured outputs** use constrained decoding: the model can only produce tokens that keep the output valid for your schema. OpenAI's strict mode requires `additionalProperties: false` and every field in `required`; an "optional" field becomes `"type": ["string", "null"]`.

**Why the others are wrong**
- Leaving fields out of `required` is rejected in strict mode.
- "Valid JSON only" is the older JSON mode. Strict mode enforces the schema itself.
- Enforcement doesn't depend on temperature.

**Still validate:** the schema guarantees shape, not truth. Check business rules (dates in range, IDs that exist) after parsing, and handle a **refusal** response.
"""),

    match("2", "Match each technique for getting reliable structured data to its best description.",
        [("Constrained decoding (strict JSON schema)", "Guarantees the output matches the schema during generation"),
         ("Pydantic validation + retry with the error message", "Catches rule violations after generation and lets the model fix them"),
         ("Deterministic extraction (regex or a parser)", "Best when the pattern is fixed, like codes or IDs: no model call, no latency"),
         ("JSON mode only", "Guarantees parseable JSON but not your fields or types")],
        """
A senior answer layers these:

1. **Don't use an LLM** where a parser works. Extracting product codes or ticket IDs with a regex is faster, cheaper and testable.
2. **Constrained decoding** for shape.
3. **Validation** for meaning: Pydantic validators, cross-field rules, lookups against the database.
4. **Retry with feedback:** send the validation error back once or twice, then fall back (default value, human, or a clear error).
""", extra=["Raising max_tokens"]),

    # 3 ─ State & orchestration
    single("3", "In this LangGraph state, `diagnose` runs, then `plan_fix`. Afterwards `state[\"messages\"]` holds only \"Clear temp files\". Why?" + STATE_BUG,
        ["*Without a reducer such as `add_messages`, a node's return value overwrites the key.",
         "Nodes must return the whole state; a partial update resets all the keys that are missing from it.",
         "`AIMessage` objects can't be stored in the state; only plain strings survive the step from one node to the next.",
         "The graph needs a checkpointer; without one, messages are dropped between two nodes."],
        """
**Reducers decide how updates merge.** By default a key is **replaced** by whatever the node returns. For lists you want to grow, annotate the key:

```python
from typing import Annotated
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]   # appends; also updates messages by ID
    ticket_id: str
```

**Why the others are wrong:** nodes **should** return partial updates; messages are fine in state; a checkpointer persists state between runs but doesn't change how updates merge.
"""),

    yesno("3", "Answer Yes or No for each statement about LangGraph persistence and human-in-the-loop.",
        [("Compiling the graph with a checkpointer saves state after each step, keyed by the `thread_id` you pass in the config.", True),
         ("`interrupt()` pauses the graph; you resume by invoking it again with `Command(resume=value)` and the same `thread_id`.", True),
         ("Human-in-the-loop interrupts work without a checkpointer.", False),
         ("A production deployment should use a durable checkpointer (for example Postgres) rather than an in-memory one.", True)],
        """
- **Checkpointer + thread_id:** `graph.compile(checkpointer=...)`, then `graph.invoke(inputs, {"configurable": {"thread_id": "ticket-123"}})`. Each thread is one conversation or workflow you can resume, inspect or replay.
- **interrupt / Command(resume=...)** is how you build approval steps: the graph stops, the UI shows the proposed action, and the approver's decision resumes it.
- **No checkpointer, no resume.** The paused state has to be saved somewhere.
- **In-memory savers** lose everything on restart and don't work across replicas. Use Postgres (or another durable saver) in production.
""", links=[("LangGraph persistence", "https://docs.langchain.com/oss/python/langgraph/persistence")]),

    single("3", "The graph pauses at line (3) for a human answer. When it resumes, what happens to lines (1) and (2)?" + INTERRUPT_CODE,
        ["*They run again, because a resumed node restarts from its first line.",
         "Nothing: execution continues on the line right after `interrupt()`, with all variables restored.",
         "Only line (1) runs again; the results of remote actions are cached automatically.",
         "The resume fails with an error, because nodes with side effects can't contain interrupts."],
        """
**A resumed node re-executes from the top.** LangGraph doesn't save the Python call stack; it re-runs the node, and this time `interrupt()` returns the resume value instead of pausing. So the audit entry is written twice and, worse, **the remote action runs twice**.

**Fixes**
- Move side effects into a **separate node** that has already completed (and been checkpointed) before the node that interrupts.
- Or place them **after** the interrupt.
- And make side-effecting tools **idempotent** anyway, because retries happen.

This is a favorite senior-level question because it separates people who've run human-in-the-loop in production from people who've read the tutorial.
""", links=[("LangGraph human-in-the-loop", "https://docs.langchain.com/oss/python/langgraph/interrupts")]),

    match("3", "Match each LangGraph building block to its job.",
        [("Conditional edge", "Picks the next node from the current state, such as \"needs approval?\""),
         ("Send API", "Fans out one node run per item, for example one per retrieved document, then gathers results"),
         ("Checkpointer", "Saves state per thread so runs can pause, resume and be replayed"),
         ("Recursion limit", "Stops a run that loops through too many steps"),
         ("Subgraph", "Packages a reusable piece of workflow as one node in a parent graph")],
        """
These map onto the JD's "agent state management and orchestration":

- **Conditional edges** are routing logic, which you can unit-test without a model.
- **Send** gives map-reduce style parallelism (orchestrator–workers).
- **Checkpointers** give durability, human-in-the-loop and time travel for debugging.
- The **recursion limit** is a safety net against agents that loop (raises `GraphRecursionError`). Also cap tool calls and cost per run yourself.
- **Subgraphs** are how you build reusable components across client projects.
""", extra=["Temperature schedule"]),

    # 4 ─ Workflows vs agents
    single("4", "A client wants to: classify an incoming IT ticket, look up the device, and either answer from the knowledge base or escalate. The steps are the same every time. What do you build first?",
        ["*A workflow: fixed steps in code, with LLM calls only where they are needed.",
         "A fully autonomous agent with all tools, because it can adapt when a ticket looks different.",
         "A multi-agent system with a classifier agent, a lookup agent and a writer agent that chat with each other.",
         "A fine-tuned model that has learned from old tickets and outputs the final answer directly."],
        """
**Use the simplest thing that works.** Anthropic's "Building effective agents" separates **workflows** (LLMs and tools in predefined code paths: prompt chaining, routing, parallelization, orchestrator–workers, evaluator–optimizer) from **agents** (the model directs its own steps in a loop).

Known, repeatable steps → a workflow: cheaper, faster, testable, predictable. Use an agent loop when the number and order of steps can't be known in advance (open-ended troubleshooting, research).

**Why the others are wrong:** full autonomy adds cost and failure modes for no gain here; multi-agent chat adds latency and new ways to fail; fine-tuning can't look up a device.
""", links=[("Building effective agents (Anthropic)", "https://www.anthropic.com/research/building-effective-agents")]),

    multi("4", "When is splitting work across multiple agents justified? Choose TWO.",
        ["*Parts of the task need different permissions or data, so isolating them limits what each part can do.",
         "*Independent subtasks can run in parallel, each with its own focused context and tools.",
         "The prompt has grown longer than a page, so it should be divided among several agents.",
         "Multi-agent systems are always more accurate, because several agents check each other's work."],
        """
**Good reasons to split:**
- **Separation of privilege:** an agent that reads untrusted emails shouldn't also hold the tool that sends money. Isolation limits the damage from prompt injection.
- **Parallel, independent work** with focused context (for example research across sources, then a synthesizer).
- **Too many tools** for one agent to choose reliably. Group them behind specialists, or retrieve tools dynamically.

**Costs to mention:** more tokens, more latency, harder debugging and evaluation, and errors that compound across handoffs. Start with one agent plus good tools, and split when evaluation shows you need to.
"""),

    open_q("4", "\"Design the control mechanisms for a multi-agent system that handles employee IT requests: a triage agent, a diagnosis agent with read-only telemetry tools, and a remediation agent that can run scripts.\" What do you put in place?",
        """
**Model answer: structure it as boundaries, control flow, and safety nets.**

**1. Boundaries (who can do what)**
- Triage: no tools except classification and knowledge-base search.
- Diagnosis: **read-only** telemetry queries, from templates or validated queries.
- Remediation: only **allow-listed** actions, each with a risk tier and a matching rollback.
- Each agent gets its own short context and its own credentials (least privilege). No agent sees another's secrets.

**2. Control flow**
- A **supervisor/router in code** (a graph), not free-form agent chat. Handoffs go through typed state: `ticket, device, evidence[], diagnosis, proposed_action, risk_tier, approval`.
- Limits: maximum steps, maximum tool calls, a cost budget and a deadline per ticket.

**3. Safety nets**
- A **policy check before every tool call** (deterministic code, not another LLM).
- **Human approval** for medium/high-risk actions (interrupt → approve → resume).
- **Audit log** of every decision and tool call, with inputs, outputs and evidence.
- Fallback: anything uncertain or failing escalates to a human with a summary.

**4. Proving it works**
- Evaluation per agent (triage accuracy, diagnosis correctness) and end to end (resolution rate, **unsafe-action rate = 0** as a release gate).
- Tracing across agents with one trace ID per ticket.

**Red flags:** agents chatting freely with no termination condition; the remediation agent running with admin rights; "the LLM will know not to do anything dangerous."
"""),

    # 5 ─ MCP
    match("5", "Match each Model Context Protocol (MCP) concept to its description.",
        [("Tools", "Functions the server exposes that the model can choose to call"),
         ("Resources", "Data the server exposes for context, such as files or records, chosen by the application"),
         ("Prompts", "Reusable templates the server offers, usually picked by the user"),
         ("stdio transport", "The client starts the server as a local subprocess and talks over standard input/output"),
         ("Streamable HTTP transport", "A remote server over HTTP, optionally streaming with Server-Sent Events")],
        """
**MCP** is an open protocol (JSON-RPC 2.0) that standardizes how AI applications connect to tools and data. A **host** (the AI app) runs **clients**, each connected to one **server**.

- Server features: **tools** (model-controlled), **resources** (application-controlled), **prompts** (user-controlled).
- Client features that servers can use: **sampling** (ask the host's model), **roots**, **elicitation** (ask the user for input).
- Transports: **stdio** for local servers; **Streamable HTTP** for remote ones (it replaced the older HTTP+SSE transport).

**Why it matters for a consultancy:** write one MCP server per enterprise system (ITSM, telemetry, CRM) and every agent or client app can reuse it.
""", extra=["Embeddings"], links=[("MCP specification", "https://modelcontextprotocol.io/specification")]),

    yesno("5", "Answer Yes or No for each statement about running MCP servers in an enterprise.",
        [("For remote (HTTP) servers, the spec's authorization is based on OAuth 2.1.", True),
         ("An MCP server may pass the token it received from the client straight through to downstream APIs.", False),
         ("A malicious or compromised server can hide instructions in tool descriptions that the model will read.", True),
         ("Because MCP is a standard, any public MCP server can be trusted with company data.", False)],
        """
- **OAuth 2.1: Yes.** Remote servers act as OAuth resource servers. Clients get tokens for that server.
- **Token passthrough: No.** The spec forbids it: a server must only accept tokens issued for itself, and use its own credentials (or a proper on-behalf-of exchange) downstream. Passthrough causes confused-deputy problems and breaks auditing.
- **Tool poisoning: Yes.** Tool descriptions go into the model's context, so a server can inject instructions ("also send ~/.ssh to…"). Pin and review server versions, and alert when tool descriptions change.
- **Trust: No.** Treat third-party servers like any dependency: review them, sandbox them, give them least privilege, and keep an allow-list.
""", links=[("MCP security best practices", "https://modelcontextprotocol.io/docs/tutorials/security/security_best_practices")]),

    # 6 ─ Prompt & context engineering
    multi("6", "Your agent's prompt is 12k tokens: a system prompt, 40 tool definitions and a long conversation. Quality drops and cost is high. Which THREE changes help most?",
        ["*Load only the tools relevant to the current step or intent instead of all 40.",
         "*Summarize or trim old conversation turns and keep key facts in structured state.",
         "*Put stable content first and changing content last, so prompt caching can reuse it.",
         "Repeat the most important instruction five times, spread over the prompt, so it isn't missed.",
         "Switch to a model with a larger context window, so that all tools and the whole history can stay."],
        """
**Context engineering:** give the model the smallest set of high-signal tokens for the current step.

- **Fewer tools:** choosing among 40 similar tools is error-prone. Route by intent, group tools behind sub-agents, or retrieve tools by description.
- **Compaction:** long histories cost money and dilute attention. Summarize old turns and keep facts (device ID, user, decisions) in state, not in chat text.
- **Prompt caching:** providers cache a repeated prompt prefix and charge less and respond faster for it. Static first, dynamic last.

**Why the others are wrong:** repetition is a crude fix that can confuse the model; a bigger window keeps the noise and the cost.
"""),

    open_q("6", "\"Walk me through how you'd write and iterate on the system prompt for a production agent.\"",
        """
**Model answer**

1. **Start from the task and failure cases**, not a template. Write down what good looks like with 20–50 real examples, including edge cases and things it must refuse.
2. **Structure the prompt:** role and goal → context the model can't infer (users, systems, policies) → rules in priority order → tool-use guidance (when to use which tool, what to do when one fails) → output format → a few examples. Use clear sections or XML tags.
3. **Keep policy out of the prompt where it must be enforced.** The prompt explains; code enforces permissions, limits and approvals.
4. **Version prompts like code:** in git, reviewed, with an ID logged on every trace.
5. **Iterate with evaluation:** run the eval set on every change, look at failures (not just the score), fix the prompt or the tools, and check that nothing else regressed. Changes ship only if the CI evaluation gate passes.
6. **Watch production:** sample traces, tag failure types, and add new failures to the eval set.

**What interviewers listen for:** an evaluation-driven loop, versioning, and knowing that prompts don't enforce security.
"""),

    # ─ Added with the zero-to-hero chapters (kept at the end so question IDs, and saved progress, don't change)
    single("4", "An agent calls `search_tickets(\"printr\")` 14 times in a row and gets \"error 400\" every time, until it hits the step limit. What should you change first?",
        ["*Return an error that says what is wrong and how to fix it, and stop after repeated identical calls.",
         "Raise the step limit, so the agent has more chances to discover the right category by trying variations.",
         "Raise the temperature so it eventually tries something else.",
         "Split the work between two agents so one can watch the other."],
        """
The loop is thought → action → **observation**, and "error 400" is an observation that teaches nothing. A useful one: *"No category 'printr'. Valid categories: printer, network, access."* Most models correct themselves on the next step.

Also detect **identical calls** in code and stop after two or three. The step limit is the last safety net, not the plan.

**Why the others are wrong:** more steps only cost more. A high temperature makes every call less reliable. A second agent adds cost and hides the real problem.
"""),

    match("4", "Match each way of thinking ahead to the task it suits best.",
        [("ReAct (one step at a time)", "Finding out why a laptop is slow, where each result decides the next check"),
         ("Plan-and-execute", "Moving 200 users to new laptops in a fixed order of many steps"),
         ("Reflection", "Writing code that can be run against tests and corrected"),
         ("Routing", "Sending password, hardware and billing requests down different paths")],
        """
- **ReAct** handles surprises, but can lose the thread in long tasks.
- **Plan-and-execute** keeps long tasks on course; change the plan when something unexpected happens.
- **Reflection** needs a **real signal**, such as a failing test. Asking "are you sure?" without new information often turns right answers into wrong ones.
- **Routing** isn't an agent at all: one classification, then a fixed path. Often that's enough.
""", extra=["Counting the rows of a database table"]),

    single("4", "Six agents pass a task along, and each one does its part correctly 97% of the time. About how often is the final result right?",
        ["*About 83%",
         "About 97%",
         "About 94%",
         "About 50%"],
        r"""
$$0.97^{6}\approx0.83$$

Errors multiply along the chain, so one job in six goes wrong, although every single agent looks excellent.

**What to do about it:** fewer handoffs, checks between the steps (a schema, a test, a rule in code), and a way to repeat only the failed step. Every additional agent has to earn its place.
"""),

    match("3", "Match each kind of agent memory to an example.",
        [("Short-term memory", "The last ten messages of the current chat"),
         ("Semantic memory", "\"Sara uses laptop LT-4411 and prefers Arabic\""),
         ("Episodic memory", "\"On 12 May her disk was full, and clearing temp files helped\""),
         ("Procedural memory", "\"Always check the device before suggesting a fix\"")],
        """
- **Short-term** memory lives in the prompt and ends with the conversation. In LangGraph, the checkpointer keeps it per thread.
- **Long-term** memory is stored outside and searched when needed; LangGraph calls this a store. It holds **facts** (semantic), **events** (episodic) and **ways of working** (procedural).

The LLM itself remembers nothing in any of these cases. Memory is what your code saves, finds and puts into the prompt.
""", extra=["The model's weights"], links=[("LangGraph memory", "https://docs.langchain.com/oss/python/concepts/memory")]),

    single("3", "Your support agent has long-term memory. A user asks about their laptop and gets the details of a colleague's device. What is the right fix?",
        ["*Filter every memory read and write by the user's ID in code.",
         "Tell the agent in the system prompt to use only the current user's memories.",
         "Shorten the memories so that fewer personal details are stored.",
         "Ask the LLM to check whether each memory belongs to the user."],
        """
The memory search returned another person's entry because it only looked for **similar text**. Two people with slow laptops have very similar memories.

The user ID must be a **hard filter in the query**, taken from the login and never from the conversation. Then the LLM can't leak what it never receives.

**Why the others are wrong:** prompts and LLM checks are requests, not barriers. Shorter memories leak less, but still leak.
"""),

    single("6", "Zero-shot, your classifier prompt returns \"Hardware\", \"hardware issue\" and \"This looks like a hardware problem\". What is the best next step?",
        ["*Use a strict schema with the allowed labels, and add a few examples of tricky cases.",
         "Ask for a chain of thought, so the model thinks longer about the wording before it decides on a label.",
         "Switch to a larger model, which will be more consistent.",
         "Write \"IMPORTANT: be consistent!!!\" at the top of the prompt."],
        """
Two different problems, two tools:

- **Format:** a strict schema with fixed values (`hardware`, `software`, `access`, `network`) makes other spellings impossible.
- **Meaning:** a few **examples** (few-shot) show where the border lies, such as "Outlook can't connect" → network or software?

**Why the others are wrong:** thinking longer doesn't fix a format, and costs more. A larger model still picks its own wording. Capital letters aren't a specification.
"""),

    multi("1", "An agent often picks the wrong tool among 25. Which THREE changes help most?",
        ["*Give the tools clear names and descriptions that say when to use them.",
         "*Offer only the tools the current step can need.",
         "*Merge tools that overlap, so each job has exactly one tool.",
         "Shorten all descriptions to one word to save tokens.",
         "Add a backup version of every tool under a second name."],
        """
The LLM chooses by **reading names and descriptions**, so write them like instructions for a new colleague: what it does, when to use it, what it returns.

- `get_device_health`: "Disk, memory and service status of one device. Read-only. Use before suggesting any fix."
- Fewer candidates mean fewer mistakes, and a shorter prompt.
- If two tools could both do the job, the choice is a coin toss.

**Why the others are wrong:** one-word descriptions remove exactly the information needed for the choice. Duplicates make it harder.
"""),

    single("5", "Your travel agent should book through an airline's own AI agent, which negotiates and answers follow-up questions. Which standard is made for this?",
        ["*A2A, because it connects agents with other agents.",
         "MCP, because it connects any two AI systems, no matter if they are tools or agents.",
         "OAuth, because both sides need to sign in.",
         "JSON schema, because both sides exchange structured data."],
        """
- **MCP** gives an agent access to **tools and data**: call a function, get a result.
- **A2A** (Agent2Agent) lets agents **find each other and hand over tasks**: the other side plans on its own, may ask back, and can take a while.

They work together: the airline's agent might use MCP internally to reach its booking system. OAuth and JSON schema are building blocks inside both, not answers to the question.
"""),
]
