import anim
import anim_rag as ar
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
""" + ar.open_book() + r"""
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
""" + anim.meaning_map() + r"""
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
The step that decides most about quality is how you cut. Here is the basic idea; the next chapter covers every strategy:
""" + ar.chunking() + r"""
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
ch(2, "Chunking strategies: where to cut", ["1"], {
    "token": "A small piece of text (a word or part of a word). LLMs and embedding models count in tokens; 100 tokens are about 75 English words.",
    "fixed-size chunking": "Cutting after a set number of words or tokens, wherever that happens to be.",
    "recursive chunking": "Cutting at the biggest natural borders first (sections, then paragraphs, then sentences) until every piece is small enough.",
    "semantic chunking": "Cutting where the meaning changes, found by comparing the embeddings of neighboring sentences.",
    "parent-child chunking": "Searching with small chunks, but giving the LLM the larger section they came from.",
    "late chunking": "Embedding the whole text first and cutting afterwards, so every chunk still knows its context.",
}, r"""
#### 🪨 Caveman version
> Cutting a book into cards is like cutting a **pizza**. Cut anywhere, and half a mushroom lands on each plate. Pieces too big, and nobody can hold them; too small, and you only taste crust. Good cuts follow the **pizza itself**.

#### First intuition: one chunk = one point
Remember the map of meanings: every chunk becomes **a single point**, however long it is. That explains almost everything about chunk size:
""" + ar.chunk_size() + r"""
#### Strategy 1: fixed size
Cut every N words. You saw in the last chapter how it tears a rule from its exception, and how chunk overlap softens that. It is fast, predictable, and a fair starting point for plain text without structure.

#### Strategy 2: recursive (the standard choice)
""" + ar.recursive() + r"""
It costs nothing extra and respects the text. That is why most libraries use it as their default:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=400, chunk_overlap=0,                    # in tokens
    separators=["\n## ", "\n\n", "\n", ". ", " "],      # biggest border first
)
chunks = splitter.split_text(text)
```

#### Strategy 3: by document structure
If the document already has headings, use them: one section, one chunk, with the path ("HR Policy › Leave › Exceptions") as a label. For well-made documents this is the best strategy of all, because **the author already did the work**. Sections that are too long are cut further with strategy 2.

#### Strategy 4: semantic
What if there are no headings, as in a transcript of a meeting?
""" + ar.semantic() + r"""
#### Strategy 5: parent-child (small to big)
So far, the piece you **search** and the piece the LLM **reads** were the same. They don't have to be:
""" + ar.parent_child() + r"""
A close relative is the **sentence window**: search single sentences, then send the hit together with the two or three sentences before and after it.

#### Strategy 6: late chunking
""" + ar.late_chunking() + r"""
*Example inspired by the [late chunking paper](https://arxiv.org/abs/2409.04701) from Jina AI.*

#### Strategy 7: let an LLM cut
Number the sentences, give them to an LLM, and ask: *"after which numbers does a new topic start?"* It understands the text best, but reads every document once, which makes it the slowest and most expensive option. Keep it for small, valuable, messy collections.

#### Compare: all strategies at a glance
| Strategy | Cuts at | Cost of preparing | Best for | Weak at |
|---|---|---|---|---|
| Fixed size | every N words | none | quick start, plain text | tears ideas apart |
| **Recursive** | natural borders | none | **almost everything** | ignores the meaning |
| Structure | headings, table rows | good parsing | manuals, policies, contracts | documents without headings |
| Semantic | jumps in meaning | an embedding per sentence | transcripts, long unstructured text | uneven sizes; gain not guaranteed |
| Parent-child | small to search, big to read | none, a bit more storage | rules with exceptions | longer prompts |
| Late chunking | anywhere, after embedding | a special embedding model | texts full of "it", "this", "the company" | very long documents |
| LLM | where the LLM says | an LLM reads everything | small, messy, important collections | price, speed |

They combine. A strong and simple setup: **structure → recursive for long sections → parent-child**.

#### Special content
| Content | Rule |
|---|---|
| Tables | never cut through a row; repeat the header line in every chunk |
| Code | cut between functions, never inside one |
| Questions and answers | one pair = one chunk |
| Chats, tickets | one conversation, or one topic in it, with date and customer as labels |
| Slides | one slide = one chunk, with the title |
| Contracts | one clause = one chunk, with its number |

#### Numbers: what do tests say?
[Chroma measured](https://www.trychroma.com/research/evaluating-chunking) how much of the needed text each setting finds, and how much of what it finds is really needed:

| Setting (tokens) | Needed text found | Useful share of the found text |
|---|---|---|
| Fixed, 800, overlap 400 | 87.9% | 1.4% |
| Recursive, 400, overlap 200 | 88.1% | 3.3% |
| Recursive, 400, no overlap | 89.5% | 3.6% |
| **Recursive, 200, no overlap** | 88.1% | **7.0%** |

Nearly the same text is found every time, but with small chunks and no overlap **five times less** ballast comes along. Overlap isn't always worth it.

And the clever methods? [One study](https://arxiv.org/abs/2410.13070) found that semantic chunking brought **no consistent gain** over simple fixed-size cuts for its extra cost; newer tests see advantages for some kinds of documents. So don't believe in a strategy, try it on **your** documents.

#### How to choose in practice
1. Look at 20 real documents. Do they have usable headings? → structure.
2. Otherwise start with recursive, 200–400 tokens, little or no overlap.
3. **Read 30 of your chunks.** Would you understand each one without the rest? This finds more errors than any score.
4. Answers miss exceptions or context? → parent-child.
5. Only then try semantic or late chunking, and keep them only if your test questions get better.

**In an interview:** "I cut by structure first and recursively where sections are too long, at around 200 to 400 tokens. I search small and answer with the parent section. Everything beyond that has to prove itself on our own test questions."

#### 🧠 Remember
- One chunk = one point: one complete idea per chunk.
- Recursive is the default, structure is better where it exists, parent-child fixes missing context.
- Clever isn't automatically better: read your chunks, then measure.
""")

# ─────────────────────────────────────────────── 5 · Builder
ch(2, "Your first complete RAG", ["5"], {
    "context window": "The maximum amount of text the LLM can take in one request, prompt and answer together.",
    "fine-tuning": "Teaching an existing LLM new habits by letting it practice on your own examples.",
    "lost in the middle": "The tendency of LLMs to use facts at the start and end of a long prompt better than facts in the middle.",
}, r"""
#### 🪨 Caveman version
> You have the index cards and a way to find the right ones. Now write the **exam sheet**: the rules at the top, the 5 best cards in the middle, the question at the bottom. And one rule that matters more than all others: *"if the cards don't say it, write 'I don't know'."*

#### How it really works
Putting chapters 1 to 4 together takes surprisingly little code:

```python
def answer(question):
    q = embed(question)                                   # chapter 2: meaning as numbers
    chunks = db.nearest(q, limit=5)                       # the 5 closest chunks
    context = "\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks, 1))
    return llm(f'''Answer only from the passages. Cite them like [1].
If they don't contain the answer, say you don't know.

Passages:
{context}

Question: {question}''')
```

What the prompt says makes a big difference when the search comes back empty-handed:
""" + ar.first_rag() + r"""
#### How many chunks?
| | Too few (1–2) | Good start (5–8) | Too many (50) |
|---|---|---|---|
| Fact missing? | often | rarely | rarely |
| Noise | little | some | a lot |
| Cost and waiting time | low | fine | high |
| Risk | incomplete answer | – | **lost in the middle**: the fact is there, but gets overlooked |

Even when 50 chunks fit in the context window, fewer and better ones usually win. Put the best chunk first or last.

#### Compare: RAG or something else?
| Your problem | Best answer | Why |
|---|---|---|
| Private or changing facts, sources needed | **RAG** | update a document, and the answers change |
| One short document | paste it into the prompt | nothing to build |
| Tone, format, special vocabulary | fine-tuning | teaches habits, not facts |
| Live data ("my order status") | call the system that knows | documents are always a bit old |
| Totals and counts ("how many tickets in May?") | a database query | search finds passages, it doesn't count |

#### Numbers
A first version like this can be built in days and answers a good part of simple questions well. The rest of this notebook is about the others: faster search (chapter 6), exact words (7), knowing how good you are (8), better order (9), better questions (10), permissions (11), and trustworthy answers (12).

#### 🧠 Remember
- RAG prompt = rules + numbered chunks + question.
- Always give the LLM a way to say "I don't know".
- RAG is for facts that change. It can't count, and it doesn't change the LLM's style.
""")

# ─────────────────────────────────────────────── 6 · Builder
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
""" + ar.hnsw() + r"""
*Walk drawn after interactive demos such as [this HNSW simulator](https://jaskamalkainth.github.io/blog_posts/experiments/hnsw-simul/index.html), where you can add points and step through a search yourself.*

In PostgreSQL, all of this is one line:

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

#### Making vectors smaller
A million vectors take about 4 GB, a hundred million 400 GB, and the index wants them in fast memory.

| Trick | Saves | Price |
|---|---|---|
| Fewer numbers per vector (only with embedding models trained for it) | 2–4× | a little quality |
| Shorter numbers: 2 bytes per number instead of 4 | 2× | almost nothing |
| 1 bit per number, then re-check the best 100 with full vectors | up to 32× | an extra step |

#### 🧠 Remember
- ANN indexes trade a little recall for a lot of speed; measure recall against exact search.
- The distance operator must match the index, or the index isn't used.
- Filters on top of ANN search can return too few rows: design for it.
""")

# ─────────────────────────────────────────────── 7 · Builder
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
""" + ar.rrf() + r"""
#### Compare
| | Keyword search (BM25) | Embedding search |
|---|---|---|
| "error 0x80070005" | ✅ exact match | ❌ blurs rare codes |
| "VPN keeps dropping" ≈ "tunnel disconnects" | ❌ different words | ✅ same meaning |
| Arabic question, English document | ❌ no shared words | ✅ with a multilingual embedding model |
| Names, IDs, product codes | ✅ | ⚠️ |

#### Numbers: RRF by hand
$$\operatorname{RRF}(d)=\sum_{L}\frac{1}{k+\operatorname{rank}_L(d)},\qquad k=60$$

Doc C in the animation is 2nd in both lists: \(1/62+1/62=0.0323\). Doc A is 1st and 4th: \(1/61+1/64=0.0320\). C wins by a hair, and the raw scores never mattered.

#### How BM25 ranks, in one minute
| Rule | Example |
|---|---|
| Rare words count more | "0x80070005" beats "the" |
| Repeating a word helps less and less | 10× "VPN" isn't 10× better |
| Short documents win over long ones with the same words | a 1-page guide over a 200-page manual |

#### 🧠 Remember
- Keyword search for exact terms, embedding search for meaning: use both.
- RRF fuses by rank, so different score scales don't matter.
- Tune list sizes and k on your own test questions.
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
""" + ar.metrics() + r"""
$$\text{Recall@}k=\frac{\lvert\text{relevant}\cap\text{top-}k\rvert}{\lvert\text{relevant}\rvert}\qquad\text{Precision@}k=\frac{\lvert\text{relevant}\cap\text{top-}k\rvert}{k}\qquad\text{MRR}=\frac{1}{\lvert Q\rvert}\sum_{q}\frac{1}{\text{rank}_q}$$

$$\text{Recall@}3=\tfrac12\qquad\text{Recall@}5=\tfrac22=1\qquad\text{Precision@}3=\tfrac13\qquad\text{MRR}=\tfrac12$$

The facts are found (Recall@5 = 1) but ranked low; if only the top 3 reach the prompt, d7 is lost. That points to a better **order** (next chapter), not to a different embedding model.

#### Compare: which number answers which question
| Metric | Question | Use it for |
|---|---|---|
| Recall@k | Is the needed chunk in the first k? | the first, wide search |
| Precision@k | How much of the first k is useful? | noise in the prompt |
| MRR | How high is the first good hit? | single-answer questions |
| nDCG | Is the whole order right? | when several chunks matter |

#### Numbers: a sensible golden set
- **200–300 real questions**, across languages and document types, labeled by people who know the content
- A gate on every change, for example **Recall@20 ≥ 0.90** and **nDCG@5 ≥ 0.75**, or the change is rejected

#### Where do the questions come from?
| Source | Good | Watch out |
|---|---|---|
| Real user questions | realistic, messy wording | remove names and phone numbers |
| Written by experts | covers rare but important rules | too polite, too clear |
| Generated by an LLM from your chunks | hundreds in an hour | too easy: they reuse the chunk's words. Have people check a sample |

Start with 50 real ones today rather than 500 perfect ones next month.

#### 🧠 Remember
- No recall → no correct answer. Measure search separately from answering.
- Compare versions question by question, not just averages.
- The golden set is a permanent gate, not a one-off report.
""")

# ─────────────────────────────────────────────── 9 · Pro
ch(3, "Two-stage retrieval: the reranker", ["4"], {
    "candidate": "A chunk that the fast first search found and that might be relevant.",
    "bi-encoder": "An embedding model that encodes the question and each chunk separately, so chunk embeddings can be computed once.",
    "cross-encoder": "A model that reads the question and one chunk together and outputs a relevance score. More accurate, much slower.",
    "reranker": "A second, more careful step (usually a cross-encoder) that re-sorts the candidates.",
}, r"""
#### 🪨 Caveman version
> First a fast helper grabs **50 maybe-useful cards** out of millions. Then a slow, careful expert reads the question **together with each card** and picks the **best 6**. Only those go into the prompt.

#### How it really works
""" + ar.rerank() + r"""
#### Compare: bi-encoder vs cross-encoder
| | Bi-encoder | Cross-encoder (reranker) |
|---|---|---|
| Input | question alone, chunk alone | question + chunk together |
| Runs over | millions (precomputed) | 50–100 candidates |
| Understands "contractors need a separate VPN account"? | roughly | precisely |

#### Keep the best few different, too
Three near-identical copies of the same rule waste two places. After reranking, drop near-duplicates so the final chunks cover **different** facts.

#### Numbers
A reranker over 50 candidates adds tens of milliseconds on a graphics card. Keep it only if your measurements show a real gain, for example *ranking score 0.71 → 0.83 for +60 ms*.

#### 🧠 Remember
- Wide and cheap first, careful second, then only the best few in the prompt.
- A reranker can only sort what the first search found: check recall first.
- Every extra step must pay for its time with measured quality.
""")

# ─────────────────────────────────────────────── 10 · Pro
ch(3, "Asking better questions", ["4"], {
    "query rewriting": "Changing the user's question before searching, for example adding context from earlier in the chat.",
    "question variants": "Searching with several versions of the same question and combining the results.",
    "HyDE": "Hypothetical document embeddings: have the LLM draft a possible answer and search with the draft's embedding.",
}, r"""
#### 🪨 Caveman version
> Someone walks up to the librarian and says *"and the other one?"* No library in the world can answer that. A good librarian first asks: **"the other what?"** Fix the question, then search.

#### How it really works
Users type short, vague and unfinished questions. Four repairs, from most to least common:
""" + ar.queries() + r"""
#### Turn words into filters
Some words shouldn't be searched at all, because they describe **which** documents to look in:

| User typed | Search text | Filter |
|---|---|---|
| "Policies updated this year for Egypt" | policy changes | `country = EG`, `year = 2026` |
| "What did the HR handbook say about bonuses?" | bonuses | `document = HR handbook` |

#### Compare: which repair for which problem
| Symptom | Repair | Extra cost |
|---|---|---|
| follow-up questions fail | query rewriting | 1 LLM call |
| "compare A and B" finds only A | split into sub-questions | 1 call + 2 searches |
| right topic, unlucky words | question variants | 1 call + 3 searches |
| very short questions | HyDE | 1 call; can mislead if the draft is wrong |
| wrong year, country or product | filters | 1 call or simple rules |

#### Numbers
Each LLM call before the search adds roughly 200–500 ms. In a chat, rewriting is nearly always worth it: often **a third or more** of the messages are follow-ups. For the others, measure: *Recall@20 0.84 → 0.91 for +300 ms* is a deal you can discuss.

#### 🧠 Remember
- In a chat, always rewrite follow-up questions first.
- Split, multiply or draft only where the golden set shows a gain.
- Dates, countries and product names belong in filters.
""")

# ─────────────────────────────────────────────── 11 · Pro
ch(3, "Permissions, sources and freshness", ["5"], {
    "security trimming": "Removing everything the user isn't allowed to see **inside the search itself**, before the LLM gets anything.",
    "citation": "A pointer from a sentence in the answer to the chunk it came from, such as [hr-7.5].",
    "claim": "One checkable statement inside an answer, such as \"you can carry over 10 days\".",
    "groundedness check": "An automatic check that each claim in the answer is supported by the chunks that were retrieved.",
}, r"""
#### 🪨 Caveman version
> The librarian checks your **badge before** handing you any book. The LLM never even **sees** the locked books, so it can't leak them, however cleverly someone asks.

#### How it really works
""" + ar.trimming() + r"""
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

# ─────────────────────────────────────────────── 12 · Pro
ch(3, "Is the answer any good?", ["6", "5"], {
    "faithfulness": "The share of claims in the answer that the retrieved chunks really support.",
    "context relevance": "How much of what was retrieved is actually about the question.",
    "answer relevance": "Whether the answer addresses what was asked, not just something true.",
}, r"""
#### 🪨 Caveman version
> The right cards were on the table. Did the student **use** them? Three questions tell you: were these the right cards? Is everything in the answer on the cards? And did it answer **the question that was asked**?

#### How it really works
Measuring retrieval (chapter 8) checks the search. These three checks cover the rest:
""" + ar.triad() + r"""
Two of them compare texts and are done by a second LLM with strict instructions, checked against human judgment on a sample. For faithfulness, split the answer into claims and test each one:

$$\text{faithfulness}=\frac{\text{claims supported by the chunks}}{\text{all claims}}=\frac{1}{2}=50\%$$

In the animation, "10 days" is supported and "5% bonus" isn't.

#### Find the broken part
When an answer is wrong, walk through the pipeline **in order** and stop at the first "no":

| Ask | If no, the problem is | Typical fix |
|---|---|---|
| 1. Is the fact in the documents at all? | missing content | add the document |
| 2. Is it in one readable chunk? | parsing or cutting | cut by headings, fix tables |
| 3. Is that chunk among the candidates? | search | hybrid search, better questions |
| 4. Did it make the final 5? | order | reranker |
| 5. Did the LLM use it correctly? | the prompt or the LLM | clearer rules, fewer chunks |
| 6. Is it allowed and current? | permissions, freshness | ACL and update jobs |

#### Numbers
You read 50 wrong answers and find: 8 missing documents, 12 bad cuts, 17 not found, 7 ranked too low, 6 misread. **44 of 50 were lost before the LLM wrote a word**, so a more expensive LLM would have fixed 6 at best.

#### 🧠 Remember
- Context relevance → faithfulness → answer relevance: three checks, three different repairs.
- Debug from the documents forward, not from the prompt backward.
- Most RAG failures are search failures.
""")

# ─────────────────────────────────────────────── 13 · Hero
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
""" + ar.arabic() + r"""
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

# ─────────────────────────────────────────────── 14 · Hero
ch(4, "Beyond basic RAG", ["1", "4"], {
    "contextual retrieval": "Before storing a chunk, an LLM adds a sentence saying what the chunk is about and where it comes from.",
    "GraphRAG": "RAG over a map of people, things and how they are connected, built from the documents by an LLM.",
    "agentic RAG": "RAG in which an LLM decides what to search, judges the results, and searches again until it has enough.",
}, r"""
#### 🪨 Caveman version
> So far, one trip to the library was enough. But some questions need a **detective**: follow a trail from one document to the next, notice what is missing, and go back. That takes longer and costs more, so send the detective only when the clerk can't help.

#### Step 1: give every chunk its context back
A chunk like *"The limit was raised to 10 days."* is useless on its own. Which limit? Since when? **Contextual retrieval** lets an LLM add one sentence before storing it:

> *From the HR Policy v4 (2026), section on carrying over annual leave.* The limit was raised to 10 days.

[Anthropic measured](https://www.anthropic.com/news/contextual-retrieval) how often the needed chunk was missing from the first 20 results:

| Setup | Failed searches |
|---|---|
| Embedding search | 5.7% |
| + context sentences | 3.7% |
| + context sentences + BM25 | 2.9% |
| + context sentences + BM25 + reranker | **1.9%** |

It costs one LLM call per chunk, once, while preparing the documents.

#### Step 2: other shapes of search
""" + ar.three_rags() + r"""
*Side-by-side idea from Daily Dose of Data Science's [RAG vs. Graph RAG vs. Agentic RAG](https://blog.dailydoseofds.com/p/rag-vs-graph-rag-vs-agentic-rag).*

#### Compare
| | Standard RAG | GraphRAG | Agentic RAG |
|---|---|---|---|
| Good at | facts in one place | connections, "what are the main themes?" | open questions with several steps |
| Preparing documents | cheap | expensive: an LLM reads everything | cheap |
| LLM calls per question | 1–2 | 1–several | 3–10 or more |
| Waiting time | 1–3 s | a few seconds | 10 s to minutes |
| Hard part | cutting and ranking | keeping the map correct and current | knowing when to stop; needs a limit |

GraphRAG gets two chapters of its own next, because it is the most different from what you know so far.

#### Pages that aren't plain text
| Content | Approach |
|---|---|
| Tables | keep them whole, with headers; or add a sentence that describes each one |
| Scans | OCR, then check the quality |
| Diagrams, slides | let an LLM that can see describe them, or search page images directly |

#### Numbers: which upgrade first?
The usual order by gain for the effort: **1.** better parsing and cutting → **2.** hybrid search → **3.** reranker → **4.** query rewriting → **5.** context sentences → **6.** agentic or graph search for the questions that still fail.

**In an interview:** "I start with hybrid search plus a reranker and a golden set. I add agentic or graph retrieval only for question types that measurably fail, because each one adds cost, waiting time and new ways to break."

#### 🧠 Remember
- Context sentences repair chunks that lost their surroundings.
- GraphRAG for connections, agentic RAG for several steps, standard RAG for everything else.
- Upgrade in order of measured gain, not in order of hype.
""")

# ─────────────────────────────────────────────── 15 · Hero
ch(4, "GraphRAG 1: turning documents into a map", ["4"], {
    "multi-hop question": "A question whose answer needs several facts from different places, each leading to the next.",
    "knowledge graph": "Facts stored as a map: things (people, systems, projects) are points, and how they are related are the arrows between them.",
    "node": "A point in the graph: one thing, such as Ahmed or the billing database. Also called an *entity*.",
    "edge": "An arrow in the graph: one relationship between two nodes, such as *maintains*.",
    "triple": "One fact in three parts: node, edge, node. For example: Ahmed – maintains – billing database.",
    "entity resolution": "Deciding which names mean the same thing (\"A. Hassan\" = \"Ahmed Hassan\") and merging them into one node.",
    "graph database": "A database built to store nodes and edges and to follow edges quickly, such as Neo4j.",
}, r"""
#### 🪨 Caveman version
> Index cards tell you **what is written**. A detective's **wall with photos and red string** tells you **who is connected to whom**. For *"who knew the victim's brother?"* you don't search the cards again and again. You follow the string.

#### The problem: facts that don't look like the question
Everything so far finds chunks that are **similar** to the question. That fails when the answer is a chain:
""" + ar.why_graph() + r"""
Here, more chunks or a better reranker barely help: nothing in the payroll handbook hints that it has to do with Ahmed.

#### Step 1: write down the connections
""" + ar.triples() + r"""
The instruction to the LLM is simple, and it works best when you **name the types** you care about:

```text
From the text, extract
- nodes of type: Person, Project, System, Company
- edges of type: MAINTAINS, USES, LEADS, RUNS_ON, HOSTS
Answer as a list: [{"from": "...", "edge": "...", "to": "...", "quote": "..."}]
Only use what the text says. If there is nothing, return [].
```

Asking for the **quote** pays off twice: you can check the triple, and the final answer can show its source.

#### Step 2: one thing, one node
""" + ar.resolve() + r"""
| Method | Catches | Misses |
|---|---|---|
| Clean the spelling (capitals, dots, Arabic normalization) | "AHMED HASSAN" | "A. Hassan" |
| Similar names + similar embeddings | "A. Hassan" | nicknames, "the DBA" |
| Ask an LLM about the doubtful pairs, with their facts | most of the rest | costs a call per pair |
| Match with a trusted list (staff directory, system inventory) | nearly all | things not on the list |

**Start with the trusted list** if your company has one. It is cheaper and more reliable than anything clever.

#### Compare: table, chunks or graph?
| | Database tables | Chunks + embeddings | Knowledge graph |
|---|---|---|---|
| Stores | rows with fixed columns | pieces of text | things and their connections |
| Best question | "how many invoices in May?" | "what does the policy say?" | "what depends on this?" |
| New kind of information | change the design | just add it | add a new edge type |
| Main effort | designing it | cutting well | extracting and merging well |

#### Numbers: what building costs
10,000 chunks of 600 tokens. Extraction sends each chunk plus about 1,400 tokens of instructions, and gets about 400 tokens back, at example prices of $2.50 and $10 per million:

$$\underbrace{\frac{10^{4}\times2{,}000}{10^{6}}\times2.50}_{\text{read: }\$50}+\underbrace{\frac{10^{4}\times400}{10^{6}}\times10}_{\text{write: }\$40}=\$90\qquad\text{vs embeddings: }\frac{10^{4}\times600}{10^{6}}\times0.02=\$0.12$$

About **750× more** than embedding the same text. The sum is still small here, but it returns with every big change, and grows with your documents.

#### 🧠 Remember
- Similarity finds text that looks alike; a graph finds things that are connected.
- Chunks → triples → merged nodes → graph. Keep the source of every edge.
- Entity resolution decides the quality: too little splits the map, too much mixes people up.
""")

# ─────────────────────────────────────────────── 16 · Hero
ch(4, "GraphRAG 2: asking the map", ["4", "5"], {
    "local search": "GraphRAG for a question about certain things: start at their nodes and follow the edges for a few steps.",
    "global search": "GraphRAG for a question about everything: combine short reports that cover the whole graph.",
    "community detection": "An algorithm that finds groups of nodes that are closely connected with each other. *Leiden* is the usual one.",
    "map-reduce": "Do the same small job on many pieces at once (map), then combine the results into one (reduce).",
    "Cypher": "The query language of Neo4j and other graph databases; its patterns look like little drawings of the graph.",
}, r"""
#### 🪨 Caveman version
> Two ways to use the detective's wall. **"What about Ahmed?"** Put your finger on his photo and follow the strings. **"What is this whole case about?"** Step back, see which photos form groups, and read the note under each group.

#### Question type 1: about something specific → local search
""" + ar.local_search() + r"""
In a graph database, this whole search is one query. Read it like a drawing:

```text
MATCH (p:Person {name: 'Ahmed'})-[:MAINTAINS]->(system)<-[:USES]-(project)<-[:LEADS]-(lead)
RETURN project.name, lead.name        // Payroll, Sara  ·  Invoices, Karim
```

How do you get from the question to the starting node? Search the node names and descriptions with **embeddings**, the same technique as in chapter 6. So GraphRAG doesn't replace embedding search. It starts with it.

#### Question type 2: about everything → global search
""" + ar.communities() + r"""
*Coloring by community follows the figures in [Microsoft's GraphRAG paper](https://arxiv.org/abs/2404.16130).*

With the reports ready, a question about the whole collection becomes a map-reduce job:
""" + ar.global_search() + r"""
#### Compare: which search for which question
| Question | Use | Why |
|---|---|---|
| "How many leave days do I get?" | standard RAG | one fact in one place |
| "Which projects depend on Ahmed?" | local search | a chain of connections |
| "Who works with suppliers of our cloud server?" | local search, 2–3 steps | several hops |
| "What are the main complaints this year?" | global search | needs an overview of everything |
| "How many projects use the billing DB?" | a Cypher query | counting needs a query, not an LLM |

A cheap first step that sorts the questions sends each one down the right path. Most go to standard RAG.

#### What does the research say?
- In Microsoft's paper, global search gave **more complete and more varied** answers than standard RAG on overview questions over collections of about 1 million tokens. Using only the top-level reports needed **over 97% fewer** tokens than summarizing the source texts for every question.
- A [systematic comparison](https://arxiv.org/abs/2502.11371) found the two **complement** each other: standard RAG was better on direct, detailed questions, GraphRAG on questions that need several steps.

#### Lighter versions
The full version is expensive to build, so cheaper relatives appeared:

| Version | Idea | Good to know |
|---|---|---|
| **GraphRAG** (Microsoft) | LLM extracts everything and writes all reports in advance | best overview, highest building cost |
| **[LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)** | no summaries in advance; the LLM works only when a question comes | Microsoft reports building costs of 0.1% of the full version |
| **LightRAG** | searches nodes and edges by keywords, no community reports | new documents can be added without rebuilding |
| **HippoRAG** | spreads "importance" from the starting nodes through the graph | several hops in one search step |

#### What breaks in production
| Problem | What to do |
|---|---|
| **Permissions:** an edge or a report can reveal a secret document | store the ACL of the source on every edge; build reports only from documents with the same audience |
| **Changes:** a document is deleted, but its edges stay | keep the source chunk of every edge; delete edges that have no source left |
| **Popular nodes** (like "the company") connect to everything | limit steps and neighbors; ignore nodes with too many edges |
| **Wrong triples** | check a sample of 100 by hand: how many are right, how many are missing? |
| **Outdated reports** | rebuild only the communities that changed |

The first one is easy to miss: security trimming (chapter 11) has to work on **edges and reports** too, not only on chunks.

#### Do you need it? A 5-minute test
1. Take 50 questions your current RAG gets **wrong**.
2. Sort them: missing document, bad cut, bad order, **needs several steps**, **needs an overview**.
3. Only the last two groups are a case for GraphRAG. Fewer than about 10 of 50? Fix the others first.
4. If yes, start small: one topic, 4 to 6 node types, local search only.

**In an interview:** "GraphRAG extracts nodes and edges from the documents, merges duplicates, and stores a graph. Local search follows edges from the things named in the question; global search combines community reports. I'd use it when measured failures are multi-hop or overview questions, next to hybrid search and not instead of it, because building it costs far more and permissions and updates get harder."

#### 🧠 Remember
- Local search: start at a node, follow edges. Global search: read all community reports, then combine.
- It starts with embedding search and works alongside standard RAG.
- Costs, updates and permissions are the hard part. Prove the need with failed questions first.
""")

NOTEBOOK = {
    "intro": """
Start here if you know nothing about searching documents with AI. The chapters follow the order things happen: why it's needed, how text becomes searchable and where to cut it, a first complete version, how search finds things fast and by exact words, how to measure it, how to improve the order and the questions, how to protect documents, how to judge the answers, Arabic, the advanced designs, and finally searching a map of connected facts, from the first fact to production. New words are explained in a box at the top of the chapter where they first appear.
""",
    "chapters": C,
}
