from svg import flow, bars, grid, versus, funnel, stack, hub, gantt, curves, vectors

C = []


def ch(level, title, practice, terms, md):
    C.append({"id": str(len(C) + 1), "level": level, "title": title, "practice": practice, "terms": terms, "md": md})


# ─────────────────────────────────────────────── 1 · Zero
ch(0, "Why an LLM needs to look things up", [], {
    "model": "A program that learned from examples instead of being written rule by rule.",
    "LLM": "Large Language Model: a model trained on huge amounts of public text that writes answers by guessing what text comes next.",
    "prompt": "The text sent to the LLM: instructions, background material and the question.",
    "knowledge cutoff": "The date after which the LLM saw no new text. It knows nothing after it, and never saw your private documents.",
    "hallucination": "A confident answer that isn't true or isn't supported by any source.",
    "RAG": "Retrieval-augmented generation: first **retrieve** the most relevant passages from your documents, then let the LLM **generate** an answer from them.",
}, r"""
#### 🪨 Caveman version
> An LLM is a very well-read person who has **never seen your company's binders**. Ask about your leave policy and it will guess, confidently. RAG turns the exam into an **open-book exam**: before answering, we find the right pages and put them in front of it.

#### How it really works
""" + flow(["Question", "Search your\ndocuments", "Best passages\nin the prompt", "LLM writes the\nanswer from them", "Answer +\nsources"],
           "The query path of RAG. A second path (chapter 3) prepares the documents in advance", kinds=[7, 2, 1, 3, 6]) + r"""
#### Compare: three ways to answer "how many leave days can I carry over?"
| Approach | What happens |
|---|---|
| LLM alone | guesses from public text: often a hallucination |
| Paste all 40 policy files into the prompt | slow, expensive, the fact gets lost in the pile |
| **RAG** | finds the 5 relevant passages, answers "10 days" and shows the source |

#### Numbers
A 40-page policy is about 30,000 words of text. Five good passages are about 1,500 words. Sending **20× less** text makes the answer faster and cheaper, and the model is less likely to miss the fact.

#### 🧠 Remember
- LLMs don't know your private or recent documents (knowledge cutoff).
- RAG = search first, then answer from what was found.
- Showing sources lets people check the answer.
""")

# ─────────────────────────────────────────────── 2 · Basics
ch(1, "Meaning as numbers", [], {
    "vector": "A list of numbers, like `[0.2, -1.3, 0.7]`; think of it as an arrow or a point in space.",
    "embedding": "A vector that represents the meaning of a piece of text. Texts with similar meaning get nearby vectors. An *embedding model* produces them.",
    "cosine similarity": "How much two vectors point the same way: 1 = same direction (same meaning), 0 = unrelated.",
    "vector database": "A database built to store embeddings and quickly find the ones closest to a given vector.",
}, r"""
#### 🪨 Caveman version
> To search by **meaning** instead of exact words, we turn every sentence into a **dot on a map**. Sentences that mean the same thing land close together. A question becomes a dot too, and we grab the nearest dots.

#### How it really works
""" + vectors([("\"reset my password\"", 0.85, 0.45, 1), ("\"I forgot my login\"", 0.7, 0.6, 2), ("\"printer is jammed\"", -0.55, 0.75, 5)],
              "Similar meaning → arrows point the same way", angle_between="cos(reset, forgot) ≈ 0.98 · cos(reset, printer) ≈ −0.15") + r"""
$$\cos(\mathbf a,\mathbf b)=\frac{\mathbf a\cdot\mathbf b}{\lVert\mathbf a\rVert\,\lVert\mathbf b\rVert}\qquad\mathbf a=[3,4],\ \mathbf b=[4,3]:\ \frac{24}{5\times5}=0.96$$

#### Compare: searching by words vs by meaning
| Question | Document | Same words? | Close embeddings? |
|---|---|---|---|
| "VPN keeps dropping" | "Tunnel disconnects intermittently" | no | **yes** |
| "reset password" | "Self-service password reset" | yes | yes |
| "printer jammed" | "Password reset guide" | no | no |

#### Numbers: storing a million embeddings
1,000,000 passages × 1,024 numbers × 4 bytes = **4.1 GB**. That's why a vector database (or a vector extension for your normal database) is needed: it stores them and finds the nearest ones quickly.

#### 🧠 Remember
- Embeddings turn meaning into position; nearby = similar.
- Cosine similarity measures "how close"; 1 is identical direction.
- Never mix embeddings from two different embedding models.
""")

# ─────────────────────────────────────────────── 3 · Basics
ch(1, "Preparing the documents", ["1"], {
    "ingestion": "The background pipeline that reads documents, cleans them, splits them and stores them ready for search.",
    "parsing": "Turning a file (PDF, Word, web page) into clean text while keeping headings, lists and tables.",
    "OCR": "Optical character recognition: reading the text out of a scanned image.",
    "chunk": "A small piece of a document (often a paragraph or a section) that is stored and searched on its own.",
    "chunk overlap": "Repeating a little text from the end of one chunk at the start of the next, so sentences on the border aren't cut.",
    "metadata": "Labels stored with each chunk: which document, section, page, language, version, and who may read it.",
    "ACL": "Access control list: the list of people or groups allowed to read a document.",
    "idempotent": "Safe to run twice: running the same job again leaves the same result (no duplicate chunks).",
}, r"""
#### 🪨 Caveman version
> Before the exam, cut the company's books into **index cards**. Each card must make sense on its own and carry a **label**: *which book, which chapter, who may read it*. Keep the cards up to date when the books change.

#### How it really works
""" + flow(["Source files\n(SharePoint, PDFs,\nhelp articles)", "Parsing\n(+ OCR for scans)", "Split into chunks\n+ add metadata\n+ ACL", "Make embeddings", "Store for search"],
           "The ingestion pipeline. It runs again for every new, changed or deleted document", kinds=[7, 1, 3, 2, 6]) + r"""
Example of one chunk, ready to store:

> **HR Policy v4 › 4. Leave › 4.2 Annual leave › Exceptions**
> Carry-over of unused annual leave does not apply to employees on probation, who must request approval from HR.
> *metadata: doc=hr-policy, section=4.2, page=12, lang=en, acl=[all-staff]*

#### Compare: ways to split
| Strategy | Good | Bad |
|---|---|---|
| Every 500 words | simple | cuts rules in half |
| + chunk overlap (10–15%) | border sentences survive | a little duplication |
| By headings, sections, table rows | one idea per chunk | needs good parsing |
| Prefix each chunk with "document › section" | orphan paragraphs become findable | a few extra words per chunk |
| Search small chunks, send the whole section | precise search, full context | longer prompts |

#### Numbers: sizing a real collection
$$200{,}000\ \text{docs}\times12\ \tfrac{\text{pages}}{\text{doc}}\times3\ \tfrac{\text{chunks}}{\text{page}}=7.2\times10^{6}\ \text{chunks}$$

At 300 words per chunk and an example price of $0.02 per million pieces of text, embedding them all costs about **$43**. Embedding is cheap; **good parsing** and keeping **deletes and ACL changes** in sync are where projects fail. Make every ingestion job idempotent: delete the document's old chunks and insert the new ones in one go, so a re-run never duplicates.

#### 🧠 Remember
- One idea per chunk, with metadata and the ACL.
- Ingestion must handle updates and deletes, not just new files.
- Store which embedding model made each vector.
""")

# ─────────────────────────────────────────────── 4 · Builder
ch(2, "Finding the nearest vectors fast", ["2"], {
    "exact search": "Comparing the question's embedding with every stored embedding. Always correct, but slow for millions.",
    "ANN search": "Approximate nearest-neighbor search: finds *almost* the closest vectors, much faster, using an index.",
    "recall": "The share of the truly relevant (or truly nearest) items that a search actually returned.",
    "HNSW": "Hierarchical navigable small world: a popular ANN index shaped like a layered map with highways and local streets.",
    "IVFFlat": "Another ANN index: groups vectors into clusters and searches only the closest clusters.",
    "PostgreSQL": "A widely used open-source database.",
    "pgvector": "A PostgreSQL extension that adds a vector type, distance operators and ANN indexes to a normal database.",
    "tenant": "One customer organization whose data must stay separate from other customers' data in the same system.",
}, r"""
#### 🪨 Caveman version
> Millions of dots on the map, and you want the 10 nearest to your question. Measuring the distance to **every** dot works but is slow. **HNSW** is like a road network with **highways and local streets**: zoom along the highway to the right area, then walk the local streets to the closest houses.

#### How it really works
""" + stack([("Top layer: a few far-apart points (highways)", 3), ("Middle layer: more points (main roads)", 1), ("Bottom layer: every point (local streets)", 2)],
            "HNSW search starts at the top, moves closer, drops a layer, and repeats", title="HNSW: a layered graph") + r"""
```sql
CREATE EXTENSION vector;
CREATE TABLE chunks (id bigint PRIMARY KEY, tenant_id uuid, content text, embedding vector(1024));
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
SELECT id, content FROM chunks ORDER BY embedding <=> $1 LIMIT 10;   -- <=> = cosine distance
```

#### Compare
| | Exact search | HNSW | IVFFlat |
|---|---|---|---|
| Recall | 100% | ~95–99% (tunable) | ~90–98% (tunable) |
| Speed on 1M vectors | slow | fastest | fast |
| Build | nothing to build | slower, more memory | fast; build after loading data |
| Main knob in pgvector | – | `hnsw.ef_search` | `ivfflat.probes` |

The distance operator must match the index: `<=>` cosine, `<->` straight-line distance, `<#>` (negative) dot product.

#### Numbers: the speed/recall dial (illustrative)
""" + curves([("Recall@10 (%)", [91, 95, 97, 98.5, 99.2], 6)],
             ["ef 40 · 8 ms", "ef 64 · 11 ms", "ef 100 · 15 ms", "ef 150 · 21 ms", "ef 200 · 28 ms"],
             "Raising hnsw.ef_search buys recall with time. Pick the lowest value that meets your target",
             ymax=100, ymin=85, marks=[(2, "target ≥ 95% met")]) + r"""
**Exact search cost:** \(10^{6}\ \text{vectors}\times1{,}024\ \text{numbers}\approx10^{9}\) multiplications per question.

**The filter trap:** HNSW first finds about `ef_search` nearest vectors, **then** applies `WHERE tenant_id = …`. If a tenant owns 0.5% of the rows, \(40\times0.005=0.2\) rows survive on average. Fixes: iterative scans (pgvector 0.8+, on by default from 1.0), a separate index or partition per big tenant, or a separate table per tenant.

#### 🧠 Remember
- ANN indexes trade a little recall for a lot of speed; measure recall against exact search.
- The distance operator must match the index, or the index isn't used.
- Filters on top of ANN search can return too few rows: design for it.
""")

# ─────────────────────────────────────────────── 5 · Builder
ch(2, "Keyword search and hybrid search", ["3"], {
    "keyword search": "Finding documents that contain the same words as the question.",
    "inverted index": "A lookup table from each word to the documents that contain it, like the index at the back of a book.",
    "BM25": "The standard keyword ranking formula: rewards documents that contain the question's rare words, without over-rewarding repetition.",
    "analyzer": "The steps that prepare words for keyword search: lowercasing, removing accents, cutting word endings.",
    "hybrid search": "Running keyword search and embedding search together and combining their results.",
    "RRF": "Reciprocal rank fusion: combines several ranked lists by adding up 1 ÷ (k + rank) for each document.",
}, r"""
#### 🪨 Caveman version
> Two librarians. One only matches **exact words** (great with codes like "0x80070005"). The other understands **meaning** (knows "VPN keeps dropping" = "tunnel disconnects"). Ask both, then let them **vote**: a book both like goes to the top.

#### How it really works
""" + flow(["Question", "Keyword search\n(BM25) → top 50", "Embedding search\n→ top 50", "Combine with RRF", "One ranked list"],
           "Hybrid search: run both (at the same time), then fuse by rank", kinds=[7, 4, 1, 3, 6]) + r"""
#### Compare
| | Keyword search (BM25) | Embedding search |
|---|---|---|
| "error 0x80070005" | ✅ exact match | ❌ blurs rare codes |
| "VPN keeps dropping" ≈ "tunnel disconnects" | ❌ different words | ✅ same meaning |
| Arabic question, English document | ❌ no shared words | ✅ with a multilingual embedding model |
| Names, IDs, product codes | ✅ | ⚠️ |

#### Numbers: RRF by hand
$$\operatorname{RRF}(d)=\sum_{L}\frac{1}{k+\operatorname{rank}_L(d)},\qquad k=60$$
""" + grid(["Doc C", "Doc A", "Doc B"], ["BM25 rank", "Embedding rank", "RRF score"],
           [["2", "2", "1/62 + 1/62 = 0.0323"], ["1", "5", "1/61 + 1/65 = 0.0318"], ["–", "3", "1/63 = 0.0159"]],
           "C wins: good in both lists beats top in one. The raw scores (BM25 35 vs cosine 0.9) never matter",
           kinds=[[7, 7, 6], [7, 7, 4], [7, 7, 7]], cell_w=180, label_w=90) + r"""
#### 🧠 Remember
- Keyword search for exact terms, embedding search for meaning: use both.
- RRF fuses by rank, so different score scales don't matter.
- Tune list sizes and k on your own test questions.
""")

# ─────────────────────────────────────────────── 6 · Pro
ch(3, "Two-stage retrieval", ["4"], {
    "candidate": "A chunk that the fast first search found and that might be relevant.",
    "bi-encoder": "An embedding model that encodes the question and each chunk separately, so chunk embeddings can be computed once.",
    "cross-encoder": "A model that reads the question and one chunk together and outputs a relevance score. More accurate, much slower.",
    "reranker": "A second, more careful step (usually a cross-encoder) that re-sorts the candidates.",
    "query rewriting": "Changing the user's question before searching, for example adding context from earlier in the chat.",
    "HyDE": "Hypothetical document embeddings: have the LLM draft a possible answer and search with the draft's embedding.",
}, r"""
#### 🪨 Caveman version
> First a fast helper grabs **50 maybe-useful cards** out of millions. Then a slow, careful expert reads the question **together with each card** and picks the **best 6**. Only those go into the prompt.

#### How it really works
""" + funnel([("All chunks: 7,200,000", 7), ("Hybrid search: 50 candidates (≈ 30 ms)", 1), ("Reranker: best 6 (≈ 60 ms)", 3), ("Prompt: 6 chunks ≈ 1,500 words", 6)],
             "Cheap and wide first, careful and narrow second") + r"""
#### Compare: bi-encoder vs cross-encoder
| | Bi-encoder | Cross-encoder (reranker) |
|---|---|---|
| Input | question alone, chunk alone | question + chunk together |
| Runs over | millions (precomputed) | 50–100 candidates |
| Understands "contractors need a separate VPN account"? | roughly | precisely |

#### Fix the question first
| User typed | Rewritten as | Technique |
|---|---|---|
| "and for Mac?" | "How to fix Outlook sync on macOS" | use the chat history |
| "Compare leave rules in Egypt and the UAE" | 2 searches, one per country | split into sub-questions |
| "VPN slow" | a short drafted answer, then search with it | HyDE |
| "Policies updated this year for Egypt" | text + filters `country=EG, year=2026` | turn words into filters |

#### Numbers
A reranker over 50 candidates adds tens of milliseconds on a graphics card. Keep it only if your measurements show a real gain, for example *ranking score 0.71 → 0.83 for +60 ms*. Each query rewrite is one more LLM call (≈ 200–500 ms).

#### 🧠 Remember
- Wide and cheap first, careful second, then only the best few in the prompt.
- Follow-up questions must be rewritten before searching.
- Every extra step must pay for its time with measured quality.
""")

# ─────────────────────────────────────────────── 7 · Pro
ch(3, "Permissions, sources and freshness", ["5"], {
    "security trimming": "Removing everything the user isn't allowed to see **inside the search itself**, before the LLM gets anything.",
    "citation": "A pointer from a sentence in the answer to the chunk it came from, such as [hr-7.5].",
    "claim": "One checkable statement inside an answer, such as \"you can carry over 10 days\".",
    "groundedness check": "An automatic check that each claim in the answer is supported by the chunks that were retrieved.",
}, r"""
#### 🪨 Caveman version
> The librarian checks your **badge before** handing you any book. The LLM never even **sees** the locked books, so it can't leak them, however cleverly someone asks.

#### How it really works
""" + versus("❌ Filter late", ["search everything", "LLM reads managers-only text", "prompt says \"don't reveal\"", "a clever question leaks it", "stored records now hold it too"],
             "✅ Security trimming", ["look up the user's groups", "WHERE acl && user_groups", "LLM sees only allowed chunks", "nothing to leak", "test: user X never gets doc Y"],
             "Enforce permissions in the search, never in the prompt") + r"""
```sql
SELECT id, content FROM chunks
WHERE acl_groups && $2::text[]          -- overlaps the user's groups
ORDER BY embedding <=> $1 LIMIT 20;
```

#### Compare: where can the check live?
| Place | Safe? | Why |
|---|---|---|
| The prompt ("don't reveal…") | ❌ | clever questions get around it |
| After the answer (blank out text) | ❌ | already in the context and stored records |
| The screen (hide the answer) | ❌ | cosmetic |
| **The search query (ACL filter)** | ✅ | the LLM never receives the text |
| A separate index per tenant | ✅✅ | strongest separation |

#### Citations that can't be faked
Give each chunk an ID → the LLM cites IDs only → code checks each cited ID was really retrieved → a groundedness check confirms the passage supports the sentence → the screen turns IDs into links.

#### Numbers: freshness targets to agree with the client
| Change | Max time until answers reflect it |
|---|---|
| New or edited document | 15 minutes |
| Deleted document | 15 minutes (clear caches too) |
| User removed from a group | 5 minutes (security!) |

#### 🧠 Remember
- Never let the LLM see what the user can't see.
- Cite chunk IDs and verify them in code.
- Deletes and permission changes need their own fast path.
""")

# ─────────────────────────────────────────────── 8 · Pro
ch(3, "Measuring retrieval", ["6"], {
    "metric": "A number that summarizes quality, so two versions can be compared.",
    "golden set": "A fixed list of real questions with the chunks (or facts) a correct search must return, used to test every change.",
    "Recall@k": "The share of the relevant chunks that appear in the first k results.",
    "precision": "How much of what you returned was actually useful. *Precision@k* = relevant chunks in the first k ÷ k.",
    "MRR": "Mean reciprocal rank: on average, 1 ÷ the position of the first relevant result.",
    "nDCG": "A ranking score that gives more credit for relevant results near the top, and can use graded relevance.",
}, r"""
#### 🪨 Caveman version
> After the helper grabs cards, ask two things: **did the right card end up in the pile?** and **how near the top is it?** If the right card isn't in the pile, no LLM, however smart, can answer correctly.

#### How it really works: one question, by hand
Relevant chunks: **{d2, d7}**. The search returns **[d5, d2, d9, d7, d1]**.
""" + grid(["rank"], ["1", "2", "3", "4", "5"], [["d5", "d2 ✔", "d9", "d7 ✔", "d1"]],
           "Relevant results at positions 2 and 4", kinds=[[7, 6, 7, 6, 7]], cell_w=100, label_w=60) + r"""
$$\text{Recall@}k=\frac{\lvert\text{relevant}\cap\text{top-}k\rvert}{\lvert\text{relevant}\rvert}\qquad\text{Precision@}k=\frac{\lvert\text{relevant}\cap\text{top-}k\rvert}{k}\qquad\text{MRR}=\frac{1}{\lvert Q\rvert}\sum_{q}\frac{1}{\text{rank}_q}$$

$$\text{Recall@}3=\tfrac12\qquad\text{Recall@}5=\tfrac22=1\qquad\text{Precision@}3=\tfrac13\qquad\text{MRR}=\tfrac12$$

The facts are found (Recall@5 = 1) but ranked low; if only the top 3 reach the prompt, d7 is lost. That points to adding a reranker, not to changing the embedding model.

#### Compare: which number answers which question
| Metric | Question | Use it for |
|---|---|---|
| Recall@k | Is the needed chunk in the first k? | the first, wide search |
| Precision@k | How much of the first k is useful? | noise in the prompt |
| MRR | How high is the first good hit? | single-answer questions |
| nDCG | Is the whole order right? | after reranking |

#### Numbers: a sensible golden set
- **200–300 real questions**, across languages and document types, labeled by people who know the content
- A gate on every change, for example **Recall@20 ≥ 0.90** and **nDCG@5 ≥ 0.75**, or the change is rejected

#### 🧠 Remember
- No recall → no correct answer. Measure search separately from answering.
- Compare versions question by question, not just averages.
- The golden set is a permanent gate, not a one-off report.
""")

# ─────────────────────────────────────────────── 9 · Hero
ch(4, "Arabic and many languages", ["7"], {
    "normalization": "Rewriting text into one standard spelling before searching, so different spellings of the same word match.",
    "tashkeel": "The small Arabic vowel marks (ـَ ـُ ـِ and others), usually optional in writing.",
    "dialect": "A regional way of speaking and writing, such as Egyptian or Gulf Arabic, different from Modern Standard Arabic.",
    "Arabizi": "Arabic written with Latin letters and digits, such as \"3ayez\" for عايز.",
    "cross-lingual retrieval": "Finding documents in one language from a question in another, using a multilingual embedding model.",
}, r"""
#### 🪨 Caveman version
> In Arabic, the **same word can be written many ways**: with or without hamza, ة or ه, with or without vowel marks, stretched with ـــ. A computer thinks they're different words. **Normalization** makes every spelling look the same, for both the documents and the questions.

#### How it really works
""" + flow(["Raw text\nالإدارةُ", "Remove tashkeel\nالإدارة", "Unify alef\nالادارة", "ة → ه, ى → ي\nالاداره", "Store / search\nthe same form"],
           "Apply the same normalization to documents and questions, or matches still fail", kinds=[7, 1, 2, 3, 6]) + r"""
For keyword search, use an Arabic analyzer (normalization + light stemming); for embedding search, a multilingual embedding model.

#### Compare: before and after normalization
| User wrote | Document has | Raw match? | After normalizing |
|---|---|---|---|
| الاداره | الإدارة | ❌ | ✅ |
| مستشفى | مستشفي | ❌ | ✅ |
| مــديـر | مدير | ❌ | ✅ (stretching removed) |
| والإدارة | الإدارة | ❌ | ✅ with light stemming |

#### What real users type
| Style | Example |
|---|---|
| Modern Standard Arabic | أريد إعادة تعيين كلمة المرور |
| Egyptian dialect | عايز اغير الباسورد |
| Gulf dialect | ابي اغير كلمة السر |
| Arabizi | 3ayez a8ayar el password |
| Mixed | عايز اعمل reset للـ password |

#### Numbers
- Cross-lingual retrieval works with embeddings, never with keyword search (no shared words).
- Build **at least a third** of the golden set from native Arabic questions, including dialect, not translations.
- Answer in the **user's** language, even when the source is in English.

#### 🧠 Remember
- Normalize alef forms, ة/ه, ى/ي, tashkeel and stretching on both sides.
- Arabic analyzer for keyword search, multilingual embeddings for meaning.
- Test with dialect, Arabizi and mixed questions.
""")

NOTEBOOK = {
    "intro": """
Start here if you know nothing about searching documents with AI. The chapters follow the order things happen: why it's needed, how text becomes searchable, how search finds things fast, how results are refined and protected, how quality is measured, and how to handle Arabic. New words are explained in a box at the top of the chapter where they first appear.
""",
    "chapters": C,
}
