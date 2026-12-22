from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "rag", "short": "RAG", "name": "RAG & retrieval", "icon": "📚",
    "blurb": "Production-grade retrieval: ingestion and chunking, vector indexes (HNSW and pgvector), hybrid search and rank fusion, reranking and query rewriting, permission-aware retrieval with citations, retrieval metrics, and Arabic and multilingual search.",
    "note": "Written as interview practice; pgvector details are checked against the pgvector README.",
    "sections": [
        ("1", "Ingestion & chunking"),
        ("2", "Vector indexes & pgvector"),
        ("3", "Hybrid search & fusion"),
        ("4", "Reranking & query rewriting"),
        ("5", "Permissions, citations & freshness"),
        ("6", "Measuring retrieval"),
        ("7", "Arabic & multilingual"),
    ],
}

PGV_QUERY = '''
```sql
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);

SELECT id, content
FROM chunks
ORDER BY embedding <-> $1      -- query embedding
LIMIT 10;
```
'''

PGV_FILTER = '''
```sql
SET hnsw.ef_search = 40;
SELECT id, content
FROM chunks
WHERE tenant_id = $2           -- 1 tenant out of 200
ORDER BY embedding <=> $1
LIMIT 10;
```
'''

QUESTIONS = [
    # 1 ─ Ingestion & chunking
    multi("1", "Your RAG system answers badly on long policy PDFs: answers mix rules from different sections. Which THREE chunking changes are most likely to help?",
        ["*Split on document structure (headings, sections, table rows) instead of a fixed character count.",
         "*Add context to each chunk, such as the document title and section path, before embedding it.",
         "*Retrieve small chunks for precision but give the model the surrounding parent section (small-to-big).",
         "Make chunks as large as possible, so that each one holds a whole document with all of its rules.",
         "Remove the overlap and cut every 500 characters, so that nothing is duplicated."],
        """
- **Structure-aware splitting** keeps a rule and its exceptions together. Tools like docling or unstructured parsers give you headings and tables.
- **Contextual chunks:** "Section 4.2 Refunds › Exceptions" plus the text embeds far better than an orphaned paragraph that says "this does not apply to…". Anthropic's *contextual retrieval* goes further and has an LLM write a short context line per chunk.
- **Small-to-big (parent document) retrieval:** match on precise small chunks, then pass the parent section so the model sees the full rule.

**Why the others are wrong:** whole-document chunks blur embeddings and waste context; a small overlap (around 10–15%) often *helps* by keeping sentences that span a boundary.
""", links=[("Contextual retrieval (Anthropic)", "https://www.anthropic.com/research/contextual-retrieval")]),

    open_q("1", "\"Walk me through an ingestion pipeline for a client with 200k documents (PDF, Word, scanned forms, SharePoint pages) that change daily.\"",
        """
**Model answer: talk through it as a pipeline with failure handling.**

1. **Connectors:** pull changes incrementally (change feeds, modified timestamps, webhooks), together with each document's **ACLs** (who can read it).
2. **Queue + workers** (Celery, Redis or a cloud queue): one job per document, retries with backoff, a dead-letter queue, **idempotent** jobs keyed by document ID and content hash so re-runs don't duplicate.
3. **Parsing:** a layout-aware parser for PDF and Office files; **OCR** for scans (with language detection; for Arabic, an OCR model trained for Arabic); keep tables as tables.
4. **Cleaning + chunking:** structure-aware chunks with metadata: doc_id, section path, page, language, ACL, source URL, version, updated_at.
5. **Embedding:** batch calls, rate-limit handling, store the model name and version with each vector.
6. **Indexing:** upsert into the vector store and keyword index; **delete** chunks for removed or changed documents (versioning, so the old and new copies don't both show up).
7. **Monitoring:** documents processed and failed, lag behind the source, parse-quality spot checks, a retrieval evaluation run after big changes.

**What interviewers listen for:** incremental sync, deletes and ACL changes, idempotency, and storing the embedding model version.
"""),

    # 2 ─ Vector indexes & pgvector
    single("2", "This query is slow and never uses the HNSW index. Why?" + PGV_QUERY,
        ["*The index was built for cosine distance, but the query orders by L2 distance (`<->`).",
         "HNSW indexes are only used for `WHERE` clauses, and this query has only an `ORDER BY` with a limit.",
         "`LIMIT 10` is too small for the planner to consider an index.",
         "HNSW needs `ANALYZE` to run before every query, or the planner falls back to reading the table."],
        """
**In pgvector, the operator must match the index's operator class:**

| Operator class | Operator | Distance |
|---|---|---|
| `vector_l2_ops` | `<->` | Euclidean (L2) |
| `vector_ip_ops` | `<#>` | negative inner product |
| `vector_cosine_ops` | `<=>` | cosine distance |

And the query shape must be `ORDER BY embedding <op> $1 LIMIT k`. Check with `EXPLAIN` that you see an `Index Scan using … hnsw`.

**Why the others are wrong:** the index is used for `ORDER BY … LIMIT`, not for `WHERE`; a small LIMIT is exactly the index's use case; statistics don't need refreshing per query.
""", links=[("pgvector README", "https://github.com/pgvector/pgvector")]),

    single("2", "On pgvector 0.7, each tenant owns about 0.5% of the rows. With this query, a tenant often gets only 0–3 results instead of 10. What's happening, and what's a good fix?" + PGV_FILTER,
        ["*The index returns about `ef_search` candidates first and filters by tenant afterwards. Use iterative scans or a partial index per large tenant.",
         "The `<=>` operator ignores the `WHERE` clause.",
         "HNSW returns at most 3 rows per query by default. Raise `LIMIT` to get more of them.",
         "The planner filters by tenant first, which leaves too few rows. Add a GIN index on `tenant_id`."],
        """
**Approximate indexes filter after the scan.** With `ef_search = 40`, HNSW returns about 40 nearest neighbors across *all* tenants; with 0.5% selectivity, almost none belong to this tenant.

**Fixes**
- **Iterative index scans:** keep scanning until enough rows pass the filter. In pgvector 0.8 you turn them on (`SET hnsw.iterative_scan = relaxed_order;`); from 1.0 they're on by default, bounded by `hnsw.max_scan_tuples`, so very selective filters can still come back short.
- Raise `hnsw.ef_search` (it helps, but costs latency).
- **Partial indexes** per large tenant, or **partitioning** by tenant.
- **Database- or table-per-tenant**, which also gives strong isolation for regulated clients.
- For very selective filters, a B-tree on `tenant_id` and an exact scan of that tenant's rows can be fast enough.

**Why the others are wrong:** the filter is applied (that's the problem); there's no 3-row cap; a GIN index doesn't make the vector search filter-aware.
""", links=[("pgvector: filtering", "https://github.com/pgvector/pgvector#filtering")]),

    match("2", "Match each HNSW/IVF setting to its effect.",
        [("HNSW `m`", "Links per node in the graph: higher means better recall, more memory and a slower build"),
         ("HNSW `ef_construction`", "Candidate list size while building: higher means a better graph and a slower build"),
         ("HNSW `ef_search`", "Candidate list size at query time: higher means better recall and slower queries"),
         ("IVFFlat `lists`", "How many clusters the vectors are split into when the index is built"),
         ("IVFFlat `probes`", "How many clusters are searched per query")],
        """
**Trade-offs to say out loud:** recall vs latency vs memory vs build time.

- HNSW (pgvector defaults: `m = 16`, `ef_construction = 64`, `hnsw.ef_search = 40`) gives better speed/recall than IVFFlat and can be built on an empty table, but uses more memory and builds slowly.
- IVFFlat builds fast and uses less memory, but should be created **after** loading representative data (the clusters are learned from it), and recall depends on `probes`.
- **Tune with data:** measure recall@k against exact search on a sample, then pick the lowest `ef_search` that meets your target.
""", extra=["Number of dimensions in the embedding"], links=[("pgvector README", "https://github.com/pgvector/pgvector")]),

    # 3 ─ Hybrid search & fusion
    multi("3", "Users search the knowledge base for things like \"error 0x80070005\", \"KB5034441\" and \"VPN keeps dropping\". Why does hybrid search (keyword + vector) beat vector-only search here? Choose TWO.",
        ["*Keyword search matches rare exact terms such as error codes, which embeddings blur.",
         "*Vector search matches paraphrases (\"VPN keeps dropping\" ≈ \"tunnel disconnects\").",
         "Keyword search understands synonyms better than embeddings, because it uses a dictionary.",
         "Hybrid search makes chunking unnecessary, because whole documents can be compared."],
        """
**They fail differently, so they complement each other.** BM25 is great at exact identifiers, names, codes and rare terms; dense vectors are great at semantics and paraphrase. Fusing them is a reliable win in enterprise search, especially for IT and technical content.

**Why the others are wrong:** keyword search doesn't know synonyms unless you configure them; chunking is still needed.
"""),

    single("3", "Your BM25 scores range from 0 to 35 and your cosine similarities from 0.2 to 0.9. How do you combine the two result lists without fiddly score normalization?",
        ["*Reciprocal rank fusion: add 1 / (k + rank) from both lists for each document.",
         "Add the raw scores, because a document that is good in both gets the highest sum.",
         "Keep only the documents that appear in both lists, and sort them by their BM25 score.",
         "Multiply the two scores, so that a document has to be good in both lists to rank high."],
        r"""
**RRF** uses only each document's **rank** in each list, so different score scales don't matter. A document ranked high in either list rises; one ranked high in both rises most. With \(k=60\):

$$\operatorname{rrf}(d)=\frac{1}{60+\operatorname{rank}_{\text{bm25}}(d)}+\frac{1}{60+\operatorname{rank}_{\text{vector}}(d)}$$

It's simple and robust, and many engines support it natively (Elasticsearch, OpenSearch, Azure AI Search, Qdrant). A weighted sum of normalized scores can do better once you've tuned it, but RRF is the strong default.

**Why the others are wrong:** raw sums are dominated by the larger scale; intersection throws away good single-list hits; multiplying has the same scale problem.
"""),

    # 4 ─ Reranking & query rewriting
    single("4", "Why add a cross-encoder reranker after first-stage retrieval instead of just retrieving the top 5 by vector similarity?",
        ["*It reads query and document together, so it judges relevance better, but is too slow for the whole corpus.",
         "It is faster than vector search, so running it first on the whole corpus saves time and makes the vector index unnecessary.",
         "It removes the need for an embedding model, which saves storage.",
         "It sorts the results by document date and source, which embeddings can't take into account, so newer rules win."],
        """
**Two stages: recall, then precision.** First-stage retrieval (BM25 + vectors) is cheap and casts a wide net, say the top 50. A **cross-encoder** (for example a bge-reranker model or a hosted reranking API) scores each (query, document) pair with full attention between them, then you keep the top 5–8 for the prompt.

Costs to mention: one model call per candidate, so watch latency (batch them; cap at 50–100). Measure the gain with nDCG@k or MRR on your eval set.

**Why the others are wrong:** cross-encoders are much slower per document; you still need first-stage retrieval; date sorting isn't relevance.
"""),

    match("4", "Match each query transformation to when it helps.",
        [("Query rewriting from chat history", "Follow-ups like \"and for Mac?\" need the earlier topic added"),
         ("Multi-query / decomposition", "A complex question needs several sub-questions retrieved separately"),
         ("HyDE (hypothetical document)", "Short queries match poorly, so embed a drafted answer instead"),
         ("Metadata filter extraction", "\"Policies updated this year for Egypt\" should become filters, not just text"),
         ("No transformation", "The query is already specific and the latency budget is tight")],
        """
**Every rewrite costs an LLM call (latency and money)**, so use them when evaluation shows a gain.

- **Conversational rewriting** is almost mandatory for chat: "and for Mac?" retrieves nothing alone.
- **Decomposition** for comparisons and multi-part questions.
- **HyDE**: generate a plausible answer and embed that. It helps on short or vague queries but can drift if the draft is wrong.
- **Self-querying / filter extraction** turns natural language into structured filters (dates, country, product).
""", extra=["Raise the temperature"], links=[("HyDE", "https://arxiv.org/abs/2212.10496")]),

    # 5 ─ Permissions, citations & freshness
    single("5", "A bank wants an HR-policy assistant. Some documents are visible only to managers. Where must the permission check happen?",
        ["*At retrieval time: filter chunks by the user's groups before anything reaches the LLM.",
         "In the system prompt: tell the model never to reveal manager-only content to other employees.",
         "After generation: scan the finished answer for manager-only content and redact it before it is shown.",
         "Only in the UI: hide the answer behind a message if the signed-in user doesn't belong to the managers."],
        """
**Never let the model see what the user can't see.** If restricted text reaches the context window, a clever question or prompt injection can get it out, and "please don't reveal" is not a security control.

**How:** store ACLs (user and group IDs) as chunk metadata, sync them from the source (SharePoint, ITSM), pass the **user's identity** (not a service account) to the retriever, and filter in the query. Test it with "user X must never retrieve doc Y" cases in CI. This is often called *security trimming*.

**Why the others are wrong:** prompts and output redaction are leaky; UI hiding is cosmetic, since the data already went through the model and into logs.
"""),

    multi("5", "Which TWO practices make citations trustworthy rather than decorative?",
        ["*Give each chunk a stable ID, and let the model cite only IDs from the provided context.",
         "*Check in code that every cited ID was retrieved and that the passage supports the claim.",
         "Let the model write the URLs from memory, so that it can also cite pages it knows from its training.",
         "Always show the top 5 retrieved documents as \"sources\", whatever the answer actually used."],
        """
- **Cite IDs, not free text:** the model outputs `[doc-123#p4]`, and your code turns that into a link. Invented URLs become impossible.
- **Verify:** drop or flag citations that weren't retrieved, and measure **citation precision** (does the passage support the sentence?) in your evaluation.

**Why the others are wrong:** URLs from memory are a classic hallucination; listing retrieved documents as sources misleads users when the answer didn't use them.
"""),

    # 6 ─ Measuring retrieval
    match("6", "Match each retrieval metric to what it tells you.",
        [("Recall@k", "Share of the relevant documents that appear in the top k"),
         ("Precision@k", "Share of the top k that are relevant"),
         ("MRR", "How high the first relevant result ranks, on average (1/rank)"),
         ("nDCG@k", "Ranking quality with graded relevance, discounting lower positions"),
         ("Context precision / recall (RAGAS-style)", "Whether the context passed to the LLM holds the needed facts without noise")],
        """
**Which one to lead with:**
- For RAG, **Recall@k** of the first stage matters most: if the fact isn't retrieved, the LLM can't use it.
- **MRR / nDCG** matter after reranking, because only the top few chunks reach the prompt.
- Report latency alongside: p50/p95 at the chosen k.

**Building the golden set:** real user queries (from logs or interviews), labeled with the relevant chunk IDs by domain experts; LLM-generated questions per chunk can bootstrap it, but review them. Make the set a **CI gate** so index or chunking changes can't silently regress.
""", extra=["BLEU"]),

    open_q("6", "\"You changed the chunking strategy and the demo looks better. How do you prove it's better before shipping?\"",
        """
**Model answer**

1. **Fixed evaluation set:** 100–300 real queries with labeled relevant chunks (or answer facts), covering languages, document types and hard cases (codes, tables, follow-ups).
2. **Run both versions** on the same set and compare **Recall@k, MRR/nDCG** for retrieval, then **end-to-end answer metrics**: correctness against reference answers, faithfulness/groundedness, citation precision, refusal when the answer isn't in the documents.
3. **Look at the diffs,** not just averages: which queries got better or worse, and why.
4. **Check cost and latency:** more chunks mean more storage and more embedding cost; bigger chunks mean more prompt tokens.
5. **Ship behind a flag** or to a slice of traffic, and watch online signals (thumbs, escalations, "no answer" rate).
6. **Keep the set as a regression gate** in CI.

**Red flag:** "it looked better in the demo" or using only LLM-generated questions without human review.
"""),

    # 7 ─ Arabic & multilingual
    multi("7", "Keyword search over Arabic documents misses obvious matches (\"الإدارة\" vs \"الاداره\"). Which THREE normalization steps are standard?",
        ["*Unify alef forms (أ إ آ → ا) and often ta marbuta (ة → ه) and alef maqsura (ى → ي).",
         "*Remove diacritics (tashkeel) and the tatweel character (ـ).",
         "*Use an Arabic analyzer with light stemming so prefixes and suffixes such as ال، و، ب don't block matches.",
         "Transliterate everything into Latin letters before indexing.",
         "Reverse the character order because Arabic is right to left."],
        """
**Arabic text varies a lot in writing:** hamza forms, ta marbuta vs ha, optional diacritics, decorative tatweel, and clitics attached to words. Normalize **both** the indexed text and the query the same way.

- Elasticsearch and OpenSearch include an **`arabic` analyzer** (normalization + light stemming). For Postgres full-text, add a normalization step yourself.
- Embedding models are more tolerant, which is one more reason to use hybrid search.

**Why the others are wrong:** transliteration loses information and creates new spelling variants (Arabizi exists, but it's a separate problem); storage order is logical order, so there's nothing to reverse.
"""),

    yesno("7", "Answer Yes or No for each statement about multilingual RAG (Arabic + English).",
        [("A multilingual embedding model can match an Arabic question to an English document (cross-lingual retrieval).", True),
         ("BM25 can match an Arabic query to an English document if both use the same analyzer.", False),
         ("You should build part of the evaluation set in Arabic, including dialect queries, not only translate English questions.", True),
         ("The answer language should simply follow the document language.", False)],
        """
- **Cross-lingual vectors: Yes.** Models such as multilingual-e5, BGE-M3 or the large hosted embedding models place translations close together.
- **BM25 across languages: No.** It matches tokens; different languages share almost none.
- **Native Arabic evaluation: Yes.** Real users write in MSA, Egyptian or Gulf dialect, Arabizi, and mixed Arabic-English ("عايز اعمل reset للـ password"). Translated English questions miss all of that.
- **Answer language: No.** Reply in the **user's** language (detect it per message or per session), even when the source is English, and keep cited quotes in their original language.
"""),

    # ─ Added with the zero-to-hero chapters (kept at the end so question IDs, and saved progress, don't change)
    match("1", "Match each chunking strategy to the situation it was made for.",
        [("Structure-based", "Policies and manuals with clean headings"),
         ("Recursive", "Mixed documents, as a solid default at no extra cost"),
         ("Semantic", "Meeting transcripts without headings or paragraphs"),
         ("Parent-child", "Rules whose exceptions stand a few lines further down"),
         ("Late chunking", "Texts full of \"it\" and \"this\" that point to earlier sentences")],
        """
- **Structure:** the author already marked the borders. Use them.
- **Recursive:** sections → paragraphs → sentences, until every piece is small enough.
- **Semantic:** cuts where the similarity between neighboring sentences drops.
- **Parent-child:** search small, answer with the larger section.
- **Late chunking:** embed the whole text first and cut afterwards, so every chunk still knows its context.

They combine well: structure first, recursive for long sections, parent-child on top.
""", extra=["Counting how many documents mention a word"]),

    single("1", "The search finds exactly the right sentence (\"up to 10 days can be carried over\"), but the answers miss the exception two lines below it. What do you change?",
        ["*Keep searching with small chunks, but give the LLM the whole section they belong to.",
         "Make the chunks even smaller, so that the match becomes more precise.",
         "Use an embedding model with more dimensions.",
         "Return 50 chunks instead of 5, so that the exception is probably included."],
        """
The search isn't the problem: it works **because** the chunk is small. What's missing is context for the LLM. **Parent-child chunking** separates the two: a small piece to find, a large piece to read.

**Why the others are wrong:** smaller chunks tear rule and exception even further apart. More dimensions don't add missing text. 50 chunks bring a lot of noise, and facts in the middle of long prompts get overlooked.
"""),

    single("1", "A 2,000-token chunk covers leave, sick days, travel, laptops and parking. Questions about parking rarely find it. Why?",
        ["*It has only one embedding, which averages five topics and is close to none of them.",
         "Embedding models read only the first sentence of a chunk.",
         "Long chunks always rank below short ones, because the database divides the score by the length.",
         "The word \"parking\" is too short to be embedded."],
        """
However long a chunk is, it becomes **one point** on the map of meanings. Mix five topics and the point lies somewhere between them, far away from a clear question about parking.

The fix is one complete idea per chunk. The opposite mistake exists too: a chunk like "It must be approved first." is so small that its point means nothing.
"""),

    yesno("1", "Answer Yes or No for each statement about chunking in practice.",
        [("Semantic chunking always beats simple fixed-size chunking, so it is worth its extra cost.", False),
         ("Recursive splitting tries the largest natural border first and goes to smaller ones only where a piece is still too long.", True),
         ("A large overlap is free: it can only help.", False),
         ("Reading 30 of your own chunks is a useful test before measuring anything.", True)],
        """
- **Semantic always better: No.** A study found no consistent gain over fixed-size cuts for the extra cost; other tests see advantages for some documents. Measure on yours.
- **Recursive: Yes.** That's why it's the usual default.
- **Overlap is free: No.** It stores and returns the same text twice. In Chroma's tests, 200-token chunks without overlap found as much as 800-token chunks with 400 overlap, with about 5× less useless text.
- **Reading chunks: Yes.** If *you* can't understand a chunk without the rest, neither can the search.
""", links=[("Is semantic chunking worth it?", "https://arxiv.org/abs/2410.13070"), ("Chroma: evaluating chunking", "https://www.trychroma.com/research/evaluating-chunking")]),

    single("4", "\"Ahmed leaves in June. Which projects are at risk?\" One document says Ahmed maintains the billing database; others say which projects use it, without naming him. Embedding search finds only the first. What helps most?",
        ["*A knowledge graph: start at Ahmed and follow the connections to the projects.",
         "A reranker, to sort the candidates by relevance to the question.",
         "A larger embedding model, to understand the question better.",
         "HyDE, because a drafted answer looks more like the project documents than the question does."],
        """
This is a **multi-hop question**: Ahmed → billing database → projects. The project documents don't look like the question at all, so no similarity search ranks them high.

GraphRAG's **local search** starts at the node "Ahmed" and follows the edges. An agent that searches twice ("what does Ahmed maintain?", then "what uses the billing database?") is a fair alternative without a graph.

**Why the others are wrong:** a reranker can only sort what was found. A better embedding model still measures similarity. A drafted answer can't know about the billing database.
"""),

    match("4", "Match each question to the approach that fits it best.",
        [("How many leave days can I carry over?", "Standard RAG: one fact in one place"),
         ("Which projects depend on the billing database?", "Graph local search: follow the connections"),
         ("What were the main complaints this year?", "Graph global search: combine reports about everything"),
         ("How many tickets were opened in May?", "A database query: counting isn't a search"),
         ("Is our VPN policy still up to date?", "Agentic RAG: search, judge, search again")],
        """
A first step that sorts the questions sends each one down the right path. Most go to standard RAG, which is also the cheapest.

A common mistake is the fourth line: RAG retrieves a handful of passages, so it can **never count reliably** over thousands of records.
"""),

    multi("5", "You add GraphRAG to a system with confidential documents. Which TWO measures prevent new leaks?",
        ["*Store the access rights of the source document on every edge and filter by them.",
         "*Build community reports only from documents that the same group of people may read.",
         "Leave the graph open, because it only holds names and connections, not documents.",
         "Tell the LLM in the prompt not to mention confidential connections."],
        """
A connection can be the secret: *"Company A – is negotiating with – Company B"* reveals everything without quoting a document. And a **report** written from mixed documents carries secrets into a text that looks harmless.

So security trimming has to cover chunks, **edges and reports**. Prompts don't protect anything the LLM has already read.
"""),

    single("6", "For a wrong answer you check the search: the needed chunk was candidate number 14, but only the first 5 go to the LLM. What is the most direct fix?",
        ["*Add a reranker that re-sorts the candidates before the cut.",
         "Rewrite the system prompt so the LLM reads more carefully.",
         "Switch to a more powerful LLM.",
         "Re-embed all documents with a newer embedding model, so that the chunk ranks higher from the start."],
        """
Walk through the pipeline and stop at the first problem: the fact exists ✓, it's in a readable chunk ✓, it's among the candidates ✓, **it didn't make the final 5 ✗**. So the **order** is the problem, and that's what a reranker improves.

**Why the others are wrong:** the LLM never saw the chunk, so neither a better prompt nor a better LLM can help. A new embedding model is a big step for a chunk that was already found.
"""),

    match("6", "Match each check of a RAG answer to the question it asks.",
        [("Context relevance", "Are the retrieved chunks about the question?"),
         ("Faithfulness (groundedness)", "Is every claim supported by the retrieved chunks?"),
         ("Answer relevance", "Does the answer address what was asked?"),
         ("Recall@k", "Are the needed chunks among the first k results?")],
        """
Each check points to a different repair: poor **context relevance** or **recall** → the search. Poor **faithfulness** → the prompt or the LLM. Poor **answer relevance** → the prompt.

None of them alone is enough: an answer can be perfectly faithful to its chunks and still talk about something else, or be faithful to an **outdated** document.
""", extra=["Is the answer written politely?"]),
]
