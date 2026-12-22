# Agentic AI Interview Quest

A gamified, **untimed** mock interview for **Senior Agentic AI Engineer** roles. It covers the technical
side of the job, with explanations under every answer.

▶ **Play: https://abdelrahmanfekryy.github.io/agentic-ai-interview-quest/**

## Topic exams (100 questions)

| Exam | Sections |
|---|---|
| 🧠 LLM & ML foundations | Transformers & attention · Tokens, context & decoding · Embeddings · Adapting a model (RAG, fine-tuning, LoRA) · Classic ML metrics |
| 🤖 Agents & orchestration | Tool calling · Structured outputs · State & orchestration (LangGraph) · Workflows vs agents & multi-agent · MCP · Prompt & context engineering |
| 📚 RAG & retrieval | Ingestion & chunking · Vector indexes & pgvector · Hybrid search & RRF · Reranking & query rewriting · Permissions & citations · Retrieval metrics · Arabic & multilingual |
| 🧪 Evaluation, observability & reliability | Designing evals · Hallucination & LLM-as-judge · Evaluating agents · Tracing & failure analysis · Reliability patterns · Latency & cost |
| 🛡️ Security & governance | Prompt injection · OWASP Top 10 for LLM apps · Identity & least privilege · Approvals, audit & rollback · PII & data residency |
| 🚀 Production engineering & model serving | FastAPI & async · Queues & workers · PostgreSQL & multi-tenancy · Docker & Kubernetes · Testing & CI/CD · vLLM & quantization |
| 🏗️ System design case studies | IT-support agent · Arabic bank policy assistant (on-prem) · Real-time voice agent · Document extraction · Reusable platform |
| 🧭 Technical leadership & code review | Reviewing agent code · Vague request → measurable outcome · Decisions & delegation |

## 📓 Study notebooks

Every exam has a notebook to read first, with one chapter per section. Each chapter has:

- a 🪨 **caveman version**: the idea in plain words, with an everyday analogy
- **SVG diagrams**: flows, attention grids, timelines, funnels, charts
- **comparison tables** and **worked numbers** (costs, memory, latency, metrics by hand)
- a 🧠 **Remember** list, and a button to practice just that section

Open it from the exam card ("Read the study notebook first"), or press **📓 Notes** during an exam to jump to the current section's chapter.

Question types: single and multiple choice, Yes/No statements, matching (drag and drop), and **open
interview questions**: answer out loud, reveal the model answer, then grade yourself.

- Every answer has a **💡 Example** panel: worked numbers, code, a sample query or a real-world scenario
- No timer; your place is saved if you leave
- Section filters, a "mistakes only" mode, and a score out of 1000 per section
- XP, levels, combos and badges. Progress stays in your browser.

## Editing questions

Questions live in `src/exams/*.py` (helpers in `src/qlib.py`), and their examples in `src/examples/<exam id>.py`,
keyed by a unique piece of the question's text. The build fails if a question has no example.
Notebooks live in `src/notebooks/<exam id>.py` (one markdown chapter per section; diagrams come from `src/svg.py`). Rebuild the site data with:

```bash
python3 tools/build.py
```

The app engine (`app.js`, `styles.css`) is adapted from [DP-800 Exam Quest](https://github.com/abdelrahmanfekryy/dp800-exam-quest).
Model answers show one strong way to answer; check claims against the linked papers and docs.

**Math:** formulas use LaTeX, rendered with [KaTeX](https://katex.org) (vendored in `vendor/katex/`, MIT license).
Write `$$…$$` for a display formula and `\(…\)` inline. A single `$` is left alone, so prices like $0.04 are safe.
