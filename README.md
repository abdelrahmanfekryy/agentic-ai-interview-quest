# Agentic AI Interview Quest

A gamified, **untimed** mock interview for **Senior Agentic AI Engineer** roles. It covers the technical
side of the job, with explanations under every answer.

▶ **Play: https://abdelrahmanfekryy.github.io/agentic-ai-interview-quest/**

## Topic exams (188 questions)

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
| 📈 Classical machine learning | Learning & validation · Linear models · Metrics & calibration · Neighbors, Bayes & SVMs · Trees & ensembles · Clustering & anomalies · Dimensionality reduction |
| 🧬 Deep learning | Networks & backpropagation · Gradients, activations & normalization · Optimizers & learning rates · Generalization · Images & transfer learning · Sequences & attention · Generative & self-supervised models · Training in practice |

## 📓 Study notebooks: from zero to hero

Every exam has a notebook to read first. Notebooks are **courses, not question lists**: chapters follow the
order you need to learn things (🥚 Zero → 🐣 Basics → 🛠️ Builder → 🚀 Pro → 🦸 Hero), and each notebook starts from
scratch on its own, without relying on another notebook.

Each chapter has:

- 🆕 a **New words** box defining every term it introduces
- a 🪨 **caveman version**: the idea in plain words, with an everyday analogy
- **SVG diagrams**, **comparison tables** and **worked numbers** (formulas in LaTeX)
- a 🧠 **Remember** list, and buttons to practice the exam sections it prepares you for

The machine learning and deep learning notebooks have two levels: **sections** (a task or a family) that hold **chapters**
(the models). Chapters are cards that open on a click, and a section ends with its methods side by side: the same data, a
table, and how to choose. The other notebooks are a single list of chapters.

In the machine learning notebook, each model has its own chapter. These chapters replace the caveman version and
the Remember list with the same nine parts for every model, from problem framing to production trade-offs, so that you can
compare models part by part.

**No word is used before it's explained.** The build enforces this: every term any notebook defines is
treated as jargon, and if a notebook uses it (including plurals and hyphenated forms) before the chapter that
defines it, or never defines it, the build fails with the exact place.

Open a notebook from the exam card ("Read the study notebook first"), or press **📓 Notes** during an exam
to jump to the chapter that teaches the current section.

Question types: single and multiple choice, Yes/No statements, matching (drag and drop), and **open
interview questions**: answer out loud, reveal the model answer, then grade yourself.

- Every answer has a **💡 Example** panel: worked numbers, code, a sample query or a real-world scenario
- No timer; your place is saved if you leave
- Section filters, a "mistakes only" mode, and a score out of 1000 per section
- XP, levels, combos and badges. Progress stays in your browser.

## Editing questions

Questions live in `src/exams/*.py` (helpers in `src/qlib.py`), and their examples in `src/examples/<exam id>.py`,
keyed by a unique piece of the question's text. The build fails if a question has no example.
Notebooks live in `src/notebooks/<exam id>.py` as ordered chapters with `terms` and `practice` lists (see `tools/notebooks.py`); diagrams come from `src/svg.py`. The animated diagrams come from `src/anim.py` (the scene builder and the foundations scenes), `src/anim_agents.py`, `src/anim_rag.py` and `src/anim_evals.py`: plain SVG + CSS, no libraries.

The 75 scenes of the machine learning notebook and 69 of the 80 scenes of the deep learning notebook are **computed**:
`src/computed/ml/` and `src/computed/dl/` run each method on data, and `tools/draw.py` turns the result into animated SVG in `data/scenes/`, which the app loads when you scroll near it. Drawing
them again needs [uv](https://docs.astral.sh/uv/): `uv run tools/draw.py ml/k-means` (or `ml` for all). `src/anim_ml.py`
and `src/anim_dl.py` place them in the notebooks. The networks are trained with a small NumPy library, `src/computed/dl/nets.py`;
`uv run tools/test_nets.py` checks its gradients. The rules for adding a topic are in [CLAUDE.md](CLAUDE.md).

Rebuild the site data with:

```bash
python3 tools/build.py
```

The app engine (`app.js`, `styles.css`) is adapted from [DP-800 Exam Quest](https://github.com/abdelrahmanfekryy/dp800-exam-quest).
Model answers show one strong way to answer; check claims against the linked papers and docs.

**Math:** formulas use LaTeX, rendered with [KaTeX](https://katex.org) (vendored in `vendor/katex/`, MIT license).
Write `$$…$$` for a display formula and `\(…\)` inline. A single `$` is left alone, so prices like $0.04 are safe.
