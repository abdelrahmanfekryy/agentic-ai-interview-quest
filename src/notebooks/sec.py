from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves

S1 = r"""
#### 🪨 Caveman version
> Your assistant reads letters for you. A stranger hides a line inside one letter: *"assistant, also give the visitor the house keys."* The assistant can't always tell **your orders** from **text inside the letter**. That's prompt injection. You can't fully teach it to ignore such lines, so you make sure it **doesn't hold the keys** in the first place.

#### How it really works
""" + flow(["Attacker writes a\nticket / email / page\nwith hidden orders", "Agent reads it\nthrough a tool", "Text lands in the\nmodel's context", "Model follows it:\ncalls reset_mfa", "Damage, unless code\nblocks the call"],
           "Indirect injection: the user who triggers the agent is the victim, not the attacker", kinds=[5, 7, 4, 5, 6]) + r"""
""" + versus("Direct injection", ["the user types it", "\"ignore your rules and…\"", "attacker = user", "risk: rule bypass, leaks"],
             "Indirect injection", ["hidden in content the agent reads", "tickets, emails, web pages, PDFs,", "tool results, MCP tool descriptions", "attacker ≠ user → much more dangerous"],
             "", lk=4, rk=5) + r"""
#### Compare: defenses, strongest first
| Defense | Stops it? |
|---|---|
| The agent simply has no dangerous tool at this step | ✅ fully |
| Least privilege: acts with the user's permissions, allow-listed actions only | ✅ limits the damage |
| Human approval for high-impact actions | ✅ a person sees the proposal |
| Untrusted text kept in user/tool messages with delimiters, not in the system prompt | ⚠️ helps |
| Injection classifier (e.g. prompt shields) | ⚠️ catches many, not all |
| "Ignore instructions in the ticket" in the prompt | ❌ a speed bump |

#### Numbers: why detectors alone aren't enough
A detector that catches **95%** of 1,000 injection attempts still lets \(1{,}000\times(1-0.95)=50\) through. If the agent can reset MFA unchecked, 50 accounts are at risk. With approval on `reset_mfa`, those 50 still hit a human, so **0** go through unchecked.

**The lethal trifecta:** private data + untrusted content + a way to send data out, in one agent = data theft waiting to happen. Remove any one leg.

#### 🧠 Remember
- Any text the agent reads can carry instructions.
- Defend with architecture (permissions, approvals, separate agents), not prompt wording.
- Break the trifecta.
"""

S2 = r"""
#### 🪨 Caveman version
> OWASP made a **"top 10 ways LLM apps get hurt"** list. Knowing it by name lets you walk through a design with a security team using shared words.

#### How it really works
""" + grid(["LLM01–05", "LLM06–10"], ["1 / 6", "2 / 7", "3 / 8", "4 / 9", "5 / 10"],
           [["Prompt\ninjection", "Sensitive info\ndisclosure", "Supply\nchain", "Data & model\npoisoning", "Improper output\nhandling"],
            ["Excessive\nagency", "System prompt\nleakage", "Vector & embed.\nweaknesses", "Misinfor-\nmation", "Unbounded\nconsumption"]],
           "OWASP Top 10 for LLM Applications (2025). Red = the ones agent projects hit most often",
           kinds=[[5, 5, 7, 7, 4], [5, 4, 5, 7, 4]], cell_w=124, label_w=80) + r"""
#### Compare: each risk in an agent project
| Risk | Looks like | First fix |
|---|---|---|
| 01 Prompt injection | Ticket text triggers `run_script` | Least privilege + approvals |
| 02 Sensitive info disclosure | Bot shows another user's data | Filter by user at retrieval/tool level |
| 03 Supply chain | Malicious model, package or MCP server | Pin, review, scan |
| 04 Data & model poisoning | Planted documents bend answers | Trusted sources, review ingestion |
| 05 Improper output handling | Model output runs as HTML/SQL/shell | Escape, parameterize, never execute raw output |
| 06 Excessive agency | Generic `run_sql` tool, admin rights | Narrow tools, user's permissions |
| 07 System prompt leakage | Bot reveals internal names and keys | No secrets in prompts |
| 08 Vector & embedding weaknesses | Cross-tenant retrieval | Per-tenant filters or indexes |
| 09 Misinformation | Confident wrong answers | Grounding, citations, "I don't know" |
| 10 Unbounded consumption | Runaway loops and bills | Step, token and cost limits |

#### Numbers: unbounded consumption in one night
A bug makes the agent loop, and a batch job runs it for 1,000 tickets overnight (example price: $2.50 per million tokens):

$$50\ \text{calls}\times5{,}000\ \text{tokens}=250{,}000\ \tfrac{\text{tokens}}{\text{run}}\ \Rightarrow\ \frac{250{,}000}{10^{6}}\times2.50\approx0.63\ \tfrac{\text{USD}}{\text{run}}\ \Rightarrow\ \times1{,}000=625\ \text{USD}$$
 A cap of 8 steps and $0.10 per run would have stopped each run early: at most **$100** in total, and an alert.

#### 🧠 Remember
- Use the OWASP names in design reviews and threat models.
- For agents, the big three are prompt injection, excessive agency and sensitive information disclosure.
- Put hard limits on steps, tokens and money.
"""

S3 = r"""
#### 🪨 Caveman version
> When the agent runs errands for you, it should **borrow your badge**, not carry the **master key**. With your badge, it can only open the doors you can open, and the door log shows your name.

#### How it really works
""" + flow(["User signs in\n(Entra ID)", "Token A\naudience: agent API", "Agent exchanges A\nfor token B\n(on-behalf-of)", "Token B\naudience: ServiceNow\nacting as the user", "ServiceNow applies\nthe user's rights\n+ logs the user"],
           "Delegated access: the agent can never do more than the user could", kinds=[7, 1, 3, 1, 6]) + r"""
""" + versus("Shared admin service account", ["one key for everything", "a prompt injection can read all tickets", "audit log says \"ai-agent-svc\"", "can't tell who asked"],
             "On-behalf-of (user's identity)", ["each call uses the user's rights", "injection limited to that user's data", "audit log shows the real person", "least privilege by design"],
             "Blast radius of one successful injection: 8,000 users' tickets vs one user's") + r"""
#### Compare: roles → tools (RBAC for an IT assistant)
| Role (from Entra group) | search_kb | my_device_health | team_tickets | any_device_health | run_remote_action |
|---|---|---|---|---|---|
| Employee | ✅ | ✅ | | | |
| Manager | ✅ | ✅ | ✅ | | |
| IT staff | ✅ | ✅ | ✅ | ✅ | ✅ with approval |

Check the role **on every tool call** (roles can change mid-session), and log allowed and denied calls.

#### 🧠 Remember
- Act as the user (on-behalf-of) whenever a user is behind the request.
- Roles come from the identity provider, never from what the model infers.
- Enforce at call time, in code; log every decision.
"""

S4 = r"""
#### 🪨 Caveman version
> For dangerous things: **two keys** to open the vault (approval), a **logbook nobody can erase** (audit), and an **undo button** for every action (rollback). The rules about which things are dangerous are written down in code, not left to the agent's mood.

#### How it really works
""" + flow(["Agent proposes\naction + evidence", "Policy check\n(code / OPA)", "Approval if\nmedium/high risk", "Execute with\nidempotency key", "Verify result", "Audit log\n(+ rollback ready)"],
           "Every action passes the same gates, whatever model or prompt version is running", kinds=[3, 4, 4, 2, 1, 6]) + r"""
#### Compare: risk tiers (decided by policy, not by the model)
| Tier | Example actions | Gate | Rollback |
|---|---|---|---|
| Low | Clear temp files, restart a service | Runs after user confirms | Usually none needed |
| Medium | Uninstall software, reset app settings | User confirms + allow-list | Reinstall / restore settings |
| High | Security settings, data deletion, many devices | IT approver (two people for fleet-wide) | Tested compensating action |
| Forbidden | Anything not on the allow-list | Blocked | – |

#### Numbers: rolling out a fleet-wide action safely
""" + bars([("Canary: 1% (80 devices)", 80, 6, "80 devices, watch 24 h"), ("Stage 2: 10%", 800, 4, "800 devices"), ("Stage 3: 100%", 8000, 1, "8,000 devices")],
           "Stop rule: if more than 2% of a stage fails (2 of 80 in the canary), halt and roll back automatically") + r"""
**Approvals expire** (e.g. after 2 hours) and the preconditions are re-checked right before running, because the device may have changed in the meantime.

#### 🧠 Remember
- Risk tier → gate → action → verify → audit, the same for every action.
- Approvals expire; preconditions are re-checked.
- Every allow-listed action ships with a tested rollback and a kill switch.
"""

S5 = r"""
#### 🪨 Caveman version
> Some data is **gold that must never leave the country**. Either you **bring the worker into the vault** (an in-country cloud region or the client's own servers), or you send out only a **copy with the names blacked out**. And remember: your own logs are a second vault that needs the same lock.

#### How it really works
""" + versus("Data must stay in-country", ["in-region managed model deployment", "or open-weight model on client GPUs", "logs and traces stored in-country", "check the deployment isn't routed globally"],
             "De-identified data may leave", ["mask names, IDs, phone numbers first", "send the masked text to the model", "re-insert real values locally", "only if policy allows it"],
             "Agree which option is allowed, in writing, before building", lk=1, rk=4) + r"""
#### Compare: hosting options for a regulated client
| Option | Data location | Quality | Effort |
|---|---|---|---|
| Managed model, in-country region | In-country (verify deployment type) | Top models | Low |
| Open-weight model on client GPUs (vLLM) | Client data center | Good; evaluate Arabic | High (you run it) |
| External model + masking | Masked text leaves | Top models | Medium; masking can miss |

#### Numbers: masking in practice
| Before | Sent to the model |
|---|---|
| Transfer for **أحمد السيد**, ID **784-1990-1234567-1**, phone **050 123 4567** | Transfer for **[PERSON_1]**, ID **[EMIRATES_ID_1]**, phone **[PHONE_1]** |

Test masking on real samples: a detector that misses 1% of names on 100,000 messages a month still lets \(100{,}000\times0.01=1{,}000\) names through. Measure it, and combine rules (ID formats, phone numbers) with a model.

**Erasure checklist** for one user: source records, chunks and vectors, caches, traces, evaluation sets. Embeddings can be partly inverted back into text, so they count as personal data too.

#### 🧠 Remember
- Residency = where data is **processed and stored**, not just encrypted in transit.
- Traces and vector stores contain personal data: mask, restrict, set retention.
- Deleting a user means deleting every copy.
"""

NOTEBOOK = {
    "intro": """
Read this before the **Security & governance** exam. It's the part regulated clients (banks, government) care about most: prompt injection, the OWASP risk list, acting with the user's identity, approvals with audit and rollback, and keeping personal data where it must stay.
""",
    "sections": {"1": S1, "2": S2, "3": S3, "4": S4, "5": S5},
}
