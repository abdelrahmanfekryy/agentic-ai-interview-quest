from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves, vectors

S1 = r"""
#### 🪨 Caveman version
> RAG = **open-book exam** for the model. First you cut the company's books into **index cards** (chunks). Each card must make sense on its own and carry a label: *which book, which chapter, who may read it*. When a question comes, you pull the best few cards and let the model answer from them.

#### How it really works
""" + flow(["Source\n(SharePoint, PDFs,\nITSM KB)", "Parse\n(layout, tables,\nOCR for scans)", "Chunk\n+ context label\n+ ACL", "Embed\n(model v3)", "Index\nvector + keyword"],
           "Ingestion pipeline. Runs incrementally: only new, changed or deleted documents, with retries and idempotent jobs", kinds=[7, 1, 3, 2, 6]) + r"""
#### Compare: chunking strategies
| Strategy | How | Good | Bad |
|---|---|---|---|
| Fixed size (e.g. 500 tokens) | Cut every N tokens | Simple | Cuts rules in half |
| + overlap (10–15%) | Repeat a bit of the previous chunk | Sentences at the edge survive | Some duplication |
| Structure-aware | Cut on headings, sections, table rows | Each chunk = one idea | Needs a good parser |
| Contextual | Prefix "Doc › Section › Subsection" (or an LLM-written line) | Orphan paragraphs become findable | Extra tokens / LLM cost |
| Small-to-big | Search small chunks, send the parent section | Precise search + full context | More prompt tokens |

#### Numbers: sizing a real corpus
$$200{,}000\ \text{docs}\times12\ \tfrac{\text{pages}}{\text{doc}}\times3\ \tfrac{\text{chunks}}{\text{page}}=7.2\times10^{6}\ \text{chunks}$$

$$7.2\times10^{6}\times300\ \text{tokens}=2.16\times10^{9}\ \text{tokens}\quad\Rightarrow\quad\frac{2.16\times10^{9}}{10^{6}}\times0.02\ \text{USD}\approx43\ \text{USD for the first full run}$$

If 1% of documents change per day, that's **72,000 chunks/day** to re-embed (≈ $0.43/day).

Embedding is cheap; **parsing quality** and **keeping deletes and permissions in sync** are where projects fail.

#### 🧠 Remember
- One idea per chunk, with a context label and metadata (doc, section, page, language, ACL, version).
- Ingestion must handle updates, deletes and ACL changes, not just new files.
- Store the embedding model name with each vector.
"""

S2 = r"""
#### 🪨 Caveman version
> You have millions of dots on a map and want the 10 nearest to your question. Measuring the distance to **every** dot works but is slow. **HNSW** is like a road network with **highways and local streets**: you zoom along the highway to the right area, then walk the local streets to the closest houses. Much faster, and almost always finds the same houses.

#### How it really works
""" + stack([("Top layer: a few far-apart points (highways)", 3), ("Middle layer: more points (main roads)", 1), ("Bottom layer: every point (local streets)", 2)],
            "HNSW search starts at the top, greedily moves closer, then drops a layer and repeats", title="HNSW: a multi-layer graph") + r"""
#### Compare: search methods
| | Exact (no index) | HNSW | IVFFlat |
|---|---|---|---|
| Recall | 100% | ~95–99% (tunable) | ~90–98% (tunable) |
| Query speed on 1M vectors | slow (scan all) | fastest | fast |
| Build | none | slow, more memory | fast; build **after** loading data |
| Knobs (pgvector) | – | `m`, `ef_construction`, `hnsw.ef_search` | `lists`, `ivfflat.probes` |

**pgvector operators must match the index:** `<=>` cosine (`vector_cosine_ops`), `<->` L2 (`vector_l2_ops`), `<#>` negative inner product (`vector_ip_ops`). Query shape: `ORDER BY embedding <=> $1 LIMIT 10`.

#### Numbers: the recall vs speed dial (illustrative, measure your own)
""" + curves([("Recall@10 (%)", [91, 95, 97, 98.5, 99.2], 6)],
             ["ef 40 · 8 ms", "ef 64 · 11 ms", "ef 100 · 15 ms", "ef 150 · 21 ms", "ef 200 · 28 ms"],
             "Raising hnsw.ef_search buys recall with latency (p95 shown under each point). Pick the lowest value that meets your target: here 100 → 97%",
             ymax=100, ymin=85, marks=[(2, "target ≥ 95% met")]) + r"""
**Exact search cost:** \(N\times d=10^{6}\times1{,}024\approx10^{9}\) multiply-adds per query. HNSW looks at a few thousand vectors instead.

**Filter trap:** HNSW finds ~`ef_search` neighbors first, *then* applies `WHERE tenant_id = …`. If a tenant owns 0.5% of rows, \(40\times0.005=0.2\) rows survive on average. Fix with iterative scans (pgvector 0.8+, default in 1.0), partial indexes, partitions, or a separate index per tenant.

#### 🧠 Remember
- Approximate indexes trade a little recall for a lot of speed; measure recall against exact search.
- Operator ↔ operator class must match, or the index isn't used.
- Filters with approximate search can return too few rows: design for it.
"""

S3 = r"""
#### 🪨 Caveman version
> Two librarians. One only matches **exact words** (great with codes like "0x80070005"). The other understands **meaning** (knows "VPN keeps dropping" = "tunnel disconnects"). Ask both, then let them **vote**: a book both like goes to the top.

#### How it really works
""" + flow(["Query", "BM25 keyword\nsearch → top 50", "Vector\nsearch → top 50", "Reciprocal Rank\nFusion (RRF)", "One fused\nranked list"],
           "Run both searches (in parallel), then fuse by rank", kinds=[7, 4, 1, 3, 6]) + r"""
#### Compare
| | Keyword (BM25) | Vector (embeddings) |
|---|---|---|
| "error 0x80070005" | ✅ exact match | ❌ blurs rare codes |
| "VPN keeps dropping" ≈ "tunnel disconnects" | ❌ different words | ✅ same meaning |
| Arabic question, English document | ❌ no shared words | ✅ with a multilingual model |
| Names, IDs, product codes | ✅ | ⚠️ |
| Needs | An analyzer (e.g. Arabic) | An embedding model + index |

#### Numbers: RRF by hand (k = 60)
$$\operatorname{RRF}(d)=\sum_{L\,\in\,\{\text{BM25},\ \text{vector}\}}\frac{1}{k+\operatorname{rank}_L(d)},\qquad k=60$$
""" + grid(["Doc C", "Doc A", "Doc B"], ["BM25 rank", "Vector rank", "RRF score"],
           [["2", "2", "1/62 + 1/62 = 0.0323"], ["1", "5", "1/61 + 1/65 = 0.0318"], ["–", "3", "1/63 = 0.0159"]],
           "C wins: good in both lists beats top in one. Raw scores (BM25 35 vs cosine 0.9) never matter",
           kinds=[[7, 7, 6], [7, 7, 4], [7, 7, 7]], cell_w=180, label_w=90) + r"""
#### 🧠 Remember
- Hybrid = keyword for exact terms + vectors for meaning. It's the strong default for enterprise search.
- RRF fuses by rank, so different score scales don't matter.
- Tune it on your evaluation set (k, list sizes, weights).
"""

S4 = r"""
#### 🪨 Caveman version
> First, a fast helper grabs **50 maybe-useful cards** from millions. Then a slow, careful expert reads the question **together with each card** and picks the **best 6**. Only those go to the model.

#### How it really works
""" + funnel([("All chunks: 7,200,000", 7), ("Hybrid search: top 50 candidates (≈ 30 ms)", 1), ("Cross-encoder rerank: top 6 (≈ 60 ms)", 3), ("Prompt: 6 chunks ≈ 2,000 tokens", 6)],
             "Two-stage retrieval: cheap recall first, expensive precision second") + r"""
#### Compare: bi-encoder vs cross-encoder
| | Bi-encoder (first stage) | Cross-encoder (reranker) |
|---|---|---|
| Input | Query alone, doc alone | Query + doc together |
| Runs over | Millions (precomputed) | 50–100 candidates |
| Understands "contractors need a separate VPN account"? | Roughly | Precisely |

#### Query rewriting: fix the question before searching
| User typed | Rewritten | Technique |
|---|---|---|
| "and for Mac?" | "How to fix Outlook sync on macOS" | Use chat history |
| "Compare leave rules in Egypt and UAE" | 2 searches, one per country | Decomposition |
| "VPN slow" | A short drafted answer, embedded | HyDE |
| "Policies updated this year for Egypt" | text + filters `country=EG, year=2026` | Filter extraction |

#### Numbers
Reranking 50 candidates on a GPU is often tens of milliseconds; on a CPU it can be hundreds. Measure the gain: for example **nDCG@5 0.71 → 0.83** for **+60 ms p95** is usually worth it. Each rewrite adds an LLM call (≈ 200–500 ms), so only keep rewrites that the evaluation shows help.

#### 🧠 Remember
- Recall first (wide net), precision second (rerank), then only the best few in the prompt.
- Conversational follow-ups must be rewritten before retrieval.
- Every extra step must pay for its latency in measured quality.
"""

S5 = r"""
#### 🪨 Caveman version
> The librarian checks your **badge before** handing you any book. The model never even **sees** the locked books, so it can't leak them, however cleverly someone asks.

#### How it really works
""" + versus("❌ Filter late", ["retrieve everything", "model reads managers-only text", "prompt says \"don't reveal\"", "a clever question leaks it", "logs now contain it too"],
             "✅ Filter at retrieval", ["resolve user's AD groups", "WHERE acl_groups && user_groups", "model sees only allowed chunks", "nothing to leak", "CI test: user X never gets doc Y"],
             "Security trimming: permissions are enforced before anything reaches the LLM") + r"""
#### Compare: where can a permission check live?
| Place | Safe? | Why |
|---|---|---|
| System prompt ("don't reveal…") | ❌ | Prompt injection and clever questions get around it |
| After generation (redact the answer) | ❌ | Already in context and logs; redaction misses paraphrases |
| UI (hide the answer) | ❌ | Cosmetic |
| **Retrieval query (ACL filter)** | ✅ | The model never receives the text |
| Separate index per tenant | ✅✅ | Strongest isolation |

#### Citations that can't be faked
Give each chunk an ID → the model cites IDs only → code checks each cited ID was actually retrieved → a groundedness check confirms the passage supports the sentence → the UI turns IDs into links.

#### Numbers: freshness targets to agree with the client
| Change | Target time until answers reflect it |
|---|---|
| New or edited document | ≤ 15 minutes |
| Deleted document | ≤ 15 minutes (and remove it from caches) |
| User removed from a group | ≤ 5 minutes (security!) |
| Embedding model upgrade | planned migration, dual-index, then switch |

#### 🧠 Remember
- Never let the model see what the user can't see.
- Cite chunk IDs, verify them in code.
- Deletes and ACL changes need their own fast path.
"""

S6 = r"""
#### 🪨 Caveman version
> After the helper grabs cards, ask two questions: **did the right card end up in the pile?** (recall) and **how close to the top is it?** (rank). If the right card isn't in the pile, no model, however smart, can answer correctly.

#### How it really works: one query, worked by hand
Relevant chunks for this question: **{d2, d7}**. The system returns **[d5, d2, d9, d7, d1]**.
""" + grid(["rank"], ["1", "2", "3", "4", "5"], [["d5", "d2 ✔", "d9", "d7 ✔", "d1"]],
           "Relevant results at ranks 2 and 4", kinds=[[7, 6, 7, 6, 7]], cell_w=100, label_w=60) + r"""
""" + bars([("Recall@3", 0.5, 4, "0.50 (only d2 in top 3)"), ("Recall@5", 1.0, 6, "1.00 (both found)"), ("Precision@3", 0.333, 4, "0.33"), ("MRR", 0.5, 4, "0.50 (first hit at rank 2)")],
           "Facts are retrieved but ranked low → add a reranker, don't change the embedding model", maxv=1) + r"""
$$\text{Recall@}k=\frac{\lvert\text{relevant}\cap\text{top-}k\rvert}{\lvert\text{relevant}\rvert}\qquad\text{Precision@}k=\frac{\lvert\text{relevant}\cap\text{top-}k\rvert}{k}$$

$$\text{MRR}=\frac{1}{\lvert Q\rvert}\sum_{q\in Q}\frac{1}{\text{rank}_q}\qquad\text{nDCG@}k=\frac{\text{DCG@}k}{\text{IDCG@}k},\quad\text{DCG@}k=\sum_{i=1}^{k}\frac{rel_i}{\log_2(i+1)}$$

For the query above: \(\text{Recall@}3=\tfrac12,\ \text{Recall@}5=\tfrac22=1,\ \text{Precision@}3=\tfrac13,\ \text{MRR}=\tfrac12\).

#### Compare: the metrics
| Metric | Question it answers | Use it for |
|---|---|---|
| Recall@k | Is the needed chunk in the top k? | First-stage retrieval |
| Precision@k | How much of the top k is useful? | Prompt noise |
| MRR | How high is the first good hit? | Single-answer questions |
| nDCG@k | Is the ranking right, with graded relevance? | After reranking |
| Context recall / precision | Does the prompt hold the facts, without junk? | End-to-end RAG |

#### Numbers: a sensible evaluation set
- **200–300 real questions** from logs or users, across languages and document types
- Each labeled with the relevant chunk IDs by a domain expert
- CI gate example: **Recall@20 ≥ 0.90** and **nDCG@5 ≥ 0.75**, else the PR fails

#### 🧠 Remember
- No recall → no correct answer. Measure retrieval separately from generation.
- Compare versions per item, not just averages.
- The evaluation set is a regression gate, not a one-off report.
"""

S7 = r"""
#### 🪨 Caveman version
> In Arabic, the **same word can be written many ways**: with or without hamza, ة or ه, with or without little vowel marks, stretched with ـــ. A computer thinks they're different words. **Normalize** = make every spelling look the same, for both the documents and the questions.

#### How it really works
""" + flow(["Raw text\nالإدارةُ", "Remove tashkeel\nالإدارة", "Unify alef\nالادارة", "ة → ه, ى → ي\nالاداره", "Index / query\nsame form"],
           "Apply the same normalization to documents and queries, or matches still fail", kinds=[7, 1, 2, 3, 6]) + r"""
#### Compare: before and after normalization
| Written by user | Written in document | Raw match? | After normalizing |
|---|---|---|---|
| الاداره | الإدارة | ❌ | ✅ |
| مستشفى | مستشفي | ❌ | ✅ |
| مــديـر | مدير | ❌ | ✅ (tatweel removed) |
| والإدارة | الإدارة | ❌ | ✅ with light stemming (Arabic analyzer) |

#### What real users type
| Style | Example |
|---|---|
| Modern Standard Arabic | أريد إعادة تعيين كلمة المرور |
| Egyptian dialect | عايز اغير الباسورد |
| Gulf dialect | ابي اغير كلمة السر |
| Arabizi | 3ayez a8ayar el password |
| Mixed | عايز اعمل reset للـ password |

#### Numbers
- A multilingual embedding model can match an **Arabic question to an English document** (cross-lingual); BM25 can't (no shared words).
- Many tokenizers spend more tokens on Arabic than English for the same meaning → budget for it (measure with the model's tokenizer).
- Build **at least a third** of the evaluation set from native Arabic questions (with dialects), not translations.

#### 🧠 Remember
- Normalize alef forms, ta marbuta, alef maqsura, tashkeel and tatweel, on both sides.
- Use an Arabic analyzer for keyword search and a multilingual model for vectors.
- Answer in the user's language; test with dialect and mixed queries.
"""

NOTEBOOK = {
    "intro": """
Read this before the **RAG & retrieval** exam. It walks the whole retrieval path: cutting documents into chunks, finding the nearest ones fast, combining keyword and vector search, reranking, enforcing permissions, measuring quality, and handling Arabic.
""",
    "sections": {"1": S1, "2": S2, "3": S3, "4": S4, "5": S5, "6": S6, "7": S7},
}
