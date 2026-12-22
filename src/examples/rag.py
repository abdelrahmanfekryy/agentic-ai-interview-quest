EXAMPLES = {
"answers mix rules from different sections": r"""
The same paragraph, embedded two ways:

**Fixed 500-character chunk (no context):**
> "…this does not apply to employees on probation, who must request approval from HR. Section 4.3 Sick leave. Employees must provide a medical certificate after…"

It mixes the end of one rule with the start of another, and "this" refers to nothing.

**Structure-aware chunk with context added:**
> **HR Policy v4 › 4. Leave › 4.2 Annual leave › Exceptions**
> Carry-over of unused annual leave does not apply to employees on probation, who must request approval from HR.

Retrieve that small chunk for the question "can I carry over leave during probation?", then pass the whole **4.2 Annual leave** section to the model (small-to-big), so it also sees the main rule the exception modifies.
""",

"Walk me through an ingestion pipeline": r"""
**Idempotent job keyed by content hash**, so re-running it never duplicates anything:

```python
@celery.task(acks_late=True, autoretry_for=(TransientError,), retry_backoff=True, max_retries=5)
def ingest(doc_id: str):
    doc = source.fetch(doc_id)                          # bytes + metadata + ACL groups
    h = sha256(doc.content).hexdigest()
    if index.current_hash(doc_id) == h and index.current_acl(doc_id) == doc.acl:
        return "unchanged"                              # skip: no parse, no embedding cost
    chunks = chunk(parse(doc), meta={"doc_id": doc_id, "acl": doc.acl, "lang": detect(doc)})
    vectors = embed_batch([c.text for c in chunks], model="embed-v3")
    with db.transaction():
        index.delete(doc_id)                            # remove the old version's chunks
        index.insert(chunks, vectors, version=h, embed_model="embed-v3")
```

A deleted SharePoint file arrives as a delete event → `index.delete(doc_id)` → it disappears from answers within minutes.
""",

"never uses the HNSW index": r"""
Fixed query, and how to confirm the index is used:

```sql
EXPLAIN ANALYZE
SELECT id, content FROM chunks
ORDER BY embedding <=> $1          -- cosine, matches vector_cosine_ops
LIMIT 10;
```

Before the fix the plan shows `Seq Scan on chunks` + `Sort` over every row (seconds on a million rows). After the fix it shows `Index Scan using chunks_embedding_idx on chunks` (milliseconds).

In application code, keep the operator next to the index definition (one constant) so nobody changes one without the other.
""",

"tenant owns about 0.5%": r"""
Three fixes, from quickest to strongest isolation:

```sql
-- 1. Iterative scans (pgvector 0.8+): keep scanning until 10 rows pass the filter
SET hnsw.iterative_scan = relaxed_order;

-- 2. A partial index for one big tenant
CREATE INDEX chunks_acme_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)
WHERE tenant_id = 'a3f0…';

-- 3. Partition by tenant, so each partition has its own small index
CREATE TABLE chunks (tenant_id uuid, embedding vector(1024), content text)
PARTITION BY LIST (tenant_id);
```

Test it: for 20 tenants, run 50 queries each and assert every query returns 10 rows and recall@10 ≥ 0.95 against an exact search (`SET enable_indexscan = off`).
""",

"Match each HNSW/IVF setting": r"""
```sql
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
SET hnsw.ef_search = 40;    -- per session or transaction
```

A tuning run on 1M chunks might look like this (illustrative numbers, measure your own):

| `ef_search` | Recall@10 vs exact | p95 latency |
|---|---|---|
| 40 | 0.91 | 8 ms |
| 100 | 0.97 | 15 ms |
| 200 | 0.99 | 28 ms |

If your target is recall ≥ 0.95, pick 100. Raising `m` or `ef_construction` improves the curve, but the build is slower and the index bigger.
""",

"error 0x80070005": r"""
Query: **"error 0x80070005 after KB5034441"**

| Rank | BM25 (keywords) | Vector (meaning) |
|---|---|---|
| 1 | **KB-221 "Fixing 0x80070005 access denied"** ✔ | KB-090 "Windows Update fails" |
| 2 | KB-410 "KB5034441 known issues" ✔ | KB-221 ✔ |
| 3 | KB-007 "Error codes list" | KB-305 "Permissions problems" |

Query: **"VPN keeps dropping"**

| Rank | BM25 | Vector |
|---|---|---|
| 1 | KB-512 "VPN client install" | **KB-530 "Tunnel disconnects intermittently"** ✔ |

Each method wins one query. Hybrid search with fusion puts both correct articles at the top.
""",

"BM25 scores range from 0 to 35": r"""
RRF with k = 60:

| Doc | BM25 rank | Vector rank | RRF score |
|---|---|---|---|
| C | 2 | 2 | \(\dfrac{1}{62}+\dfrac{1}{62}=\mathbf{0.0323}\) |
| A | 1 | 5 | \(\dfrac{1}{61}+\dfrac{1}{65}=\mathbf{0.0318}\) |
| B | – | 3 | \(\dfrac{1}{63}=0.0159\) |

Final order: **C, A, B**. C is solid in both lists, so it beats A, which is top in only one. Raw scores (35 vs 0.9) never enter the calculation.

```python
def rrf(*rankings, k=60):
    score = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0) + 1 / (k + rank)
    return sorted(score, key=score.get, reverse=True)
```
""",

"cross-encoder reranker": r"""
```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")   # English; use a multilingual reranker for Arabic

candidates = hybrid_search(query, k=50)                              # cheap first stage
scores = reranker.predict([(query, c.text) for c in candidates])     # 50 pairs, batched
top = [c for _, c in sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)[:6]]
```

What it fixes: for "Can contractors use the VPN?", vector search ranks the general VPN guide first; the cross-encoder reads the query and passage together and promotes the paragraph that actually says "contractors need a separate account."

Report the gain on your evaluation set, for example *nDCG@5: 0.71 → 0.83, +60 ms p95*.
""",

"Match each query transformation": r"""
| User input | Transformed into |
|---|---|
| (after asking about Outlook on Windows) "and for Mac?" | "How do I fix Outlook sync problems on macOS?" |
| "Compare remote-work rules in Egypt and the UAE" | Two searches: "remote work policy Egypt", "remote work policy UAE" |
| "VPN slow" | HyDE draft: "VPN performance can degrade when split tunneling is disabled…" → embed the draft |
| "Policies updated this year for Egypt" | text "policies", filters `country = 'EG' AND updated_at >= '2026-01-01'` |
| "What's the max carry-over of annual leave?" | unchanged: already specific |
""",

"HR-policy assistant": r"""
Permission filtering inside the retrieval query, so manager-only chunks never come back for employees:

```sql
SELECT id, content, source
FROM chunks
WHERE acl_groups && $2::text[]        -- overlap with the user's AD groups
ORDER BY embedding <=> $1
LIMIT 20;
```

```python
groups = graph_api.member_of(user_token)          # ["all-staff", "finance-dept"]
rows = db.fetch(SQL, query_vec, groups)
```

And a CI test that keeps it that way:

```python
def test_employee_cannot_retrieve_manager_policy():
    hits = retrieve("bonus calculation for managers", user=EMPLOYEE)
    assert all("managers-only" not in h.acl_groups for h in hits)
```
""",

"make citations trustworthy": r"""
Prompt the model to cite chunk IDs, then check them in code:

```text
Sources:
[hr-7.5] Unused annual leave may be carried over, capped at 10 days.
[hr-7.6] Carry-over must be used by 31 March.
Answer with citations like [hr-7.5]. Use only these sources.
```

```python
answer = "You can carry over up to 10 days [hr-7.5], used by 31 March [hr-7.6] or 30 June [hr-9.1]."
cited = set(re.findall(r"\[([\w.-]+)\]", answer))
invalid = cited - {c.id for c in retrieved}         # {'hr-9.1'}: never retrieved, so drop or flag it
```

Then a groundedness check confirms [hr-7.6] really says "31 March" before the link is shown.
""",

"Match each retrieval metric": r"""
A query whose relevant chunks are **{d2, d7}**. The system returns **[d5, d2, d9, d7, d1]**.

| Metric | Calculation | Value |
|---|---|---|
| Recall@3 | \(\dfrac{\lvert\{d_2\}\rvert}{\lvert\{d_2,d_7\}\rvert}=\dfrac{1}{2}\) | **0.5** |
| Recall@5 | \(\dfrac{\lvert\{d_2,d_7\}\rvert}{\lvert\{d_2,d_7\}\rvert}=\dfrac{2}{2}\) | **1.0** |
| Precision@3 | \(\dfrac{1\ \text{relevant}}{3\ \text{returned}}\) | **0.33** |
| MRR | \(\dfrac{1}{\text{rank of first hit}}=\dfrac{1}{2}\) | **0.5** |

So the facts are retrieved (recall@5 = 1.0) but ranked low; if only the top 3 go into the prompt, d7 is lost. That points to adding a reranker rather than changing the embedding model.
""",

"You changed the chunking strategy": r"""
A comparison you could show the client:

| Metric (300 questions) | Old chunks | New chunks |
|---|---|---|
| Recall@10 | 0.78 | **0.89** |
| nDCG@5 | 0.64 | **0.75** |
| Answer correctness | 81% | **87%** |
| Groundedness | 93% | 94% |
| Prompt tokens / query | 3,100 | 3,900 |
| p95 latency | 2.4 s | 2.6 s |

**Per-item diff:** 31 questions improved (mostly tables and Arabic sections), 9 got worse (long FAQs now split in two). Fix those 9 or accept them, then roll out to 10% of users and compare thumbs-down rates for a week.
""",

"Keyword search over Arabic documents misses": r"""
A normalizer to apply to both documents and queries:

```python
import re
DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")   # tashkeel (harakat, shadda, sukun, superscript alef)

def normalize_ar(text: str) -> str:
    text = DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")                # tatweel ـ
    text = re.sub("[أإآ]", "ا", text)                 # alef variants
    text = text.replace("ة", "ه").replace("ى", "ي")    # ta marbuta, alef maqsura
    return text

normalize_ar("الإدارةُ")  == normalize_ar("الاداره")   # True → both become "الاداره"
```

In Elasticsearch, `"analyzer": "arabic"` on the field does normalization and light stemming for you, so "والإدارة" also matches "إدارة".
""",

"multilingual RAG (Arabic + English)": r"""
The user writes: **"عايز اعمل reset للـ password بتاعي"** (Egyptian Arabic mixed with English: "I want to reset my password").

- **Vector search** (multilingual model) finds the English article *"Self-service password reset"* ✔
- **BM25** matches only "reset" and "password", and only because the user typed them in English; the Arabic words match nothing in English documents.
- The answer comes back **in Egyptian-friendly Arabic**, with the English article cited: *"تقدر تعمل reset من البوابة … [KB-031]"*.

An evaluation set built only from translated English questions would never include this kind of query.
""",

'chunking strategy to the situation it was made for': r"""
The same company, four sources:

| Source | Strategy |
|---|---|
| HR policy (Word, clean headings) | structure, then recursive for sections over 400 tokens, with the section as parent |
| Help articles | one article or one section = one chunk |
| Meeting transcripts | semantic, with date and participants as labels |
| Price table | whole rows, header repeated in every chunk |
""",

'answers miss the exception two lines below': r"""
```python
for section in sections:
    pid = store_parent(section.text)                       # the big piece, for reading
    for sentence_group in split_small(section.text, 60):   # small pieces, for searching
        index.add(embed(sentence_group), parent_id=pid)

hits = index.search(embed(question), limit=10)
parents = unique(h.parent_id for h in hits)[:4]            # several hits can share one parent
context = [load_parent(p) for p in parents]
```

The answer changes from *"Yes, up to 10 days"* to *"Yes, up to 10 days, **but not during probation**"*.
""",

'covers leave, sick days, travel, laptops and parking': r"""
Similarity to the question "Where can I park?" (example values):

| Chunk | Similarity |
|---|---|
| everything in one chunk of 2,000 tokens | 0.41 |
| only the parking section, 120 tokens | **0.83** |
| only "It costs 5 dollars." | 0.29 |
""",

'statement about chunking in practice': r"""
Chroma's measurements for the needed text and the useful share of what was found:

| Setting (tokens) | Needed text found | Useful share |
|---|---|---|
| fixed, 800, overlap 400 | 87.9% | 1.4% |
| recursive, 200, no overlap | 88.1% | **7.0%** |

With the first setting, about 98 of 100 tokens you pay for don't help the answer.
""",

'Ahmed leaves in June. Which projects are at risk': r"""
```text
MATCH (p:Person {name: 'Ahmed'})-[:MAINTAINS]->(s)<-[:USES]-(project)<-[:LEADS]-(lead)
RETURN project.name, lead.name
```

| project | lead |
|---|---|
| Payroll | Sara |
| Invoices | Karim |

The LLM only has to turn this into a sentence: *"Payroll and Invoices are at risk. Tell Sara and Karim."*
""",

'question to the approach that fits it best': r"""
A small router in front, as a strict schema:

```python
class Route(BaseModel):
    path: Literal["standard", "graph_local", "graph_global", "sql", "agentic"]
    reason: str
```

A typical split in an internal assistant (example): 82% standard, 7% SQL, 6% local, 3% agentic, 2% global. So the expensive paths stay rare.
""",

'add GraphRAG to a system with confidential documents': r"""
```sql
SELECT e.source, e.relation, e.target
FROM edges e
WHERE e.source = 'Company A'
  AND e.acl_groups && $user_groups      -- every edge carries the rights of its document
```

If two documents support the same edge, store both sources: a user may see it as soon as they may read **one** of them.
""",

'the needed chunk was candidate number 14': r"""
| | Before | With reranker |
|---|---|---|
| Needed chunk among 50 candidates | 93% | 93% |
| Needed chunk among the final 5 | 71% | **88%** |
| Extra waiting time | – | 60 ms |

(Example numbers.) The first row doesn't change: a reranker can't find anything new.
""",

'check of a RAG answer to the question it asks': r"""
**Question:** "How many leave days can I carry over?" · **Chunk:** "Up to 10 unused days can be carried over."

| Answer | Faithful? | Relevant? |
|---|---|---|
| "Up to 10 days." | ✓ | ✓ |
| "10 days, plus a 5% bonus." | ✗ the bonus is invented | ✓ |
| "Unused days can be carried over." | ✓ | ✗ how many? |
""",
}
