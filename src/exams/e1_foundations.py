from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "found", "short": "Foundations", "name": "LLM & ML foundations", "icon": "🧠",
    "blurb": "The fundamentals interviewers check before trusting you with production systems: transformers and attention, tokens and decoding, embeddings, adapting models (prompting, RAG, fine-tuning, LoRA), and the classic ML metrics you still get asked about.",
    "note": "Written as interview practice; key claims link to the original papers.",
    "sections": [
        ("1", "Transformers & attention"),
        ("2", "Tokens, context & decoding"),
        ("3", "Embeddings & similarity"),
        ("4", "Adapting a model"),
        ("5", "Classic ML you still get asked"),
    ],
}

QUESTIONS = [
    # 1 ─ Transformers & attention
    single("1", "In scaled dot-product attention, why are the scores divided by √dₖ before the softmax?",
        ["*Large dot products push the softmax into regions with tiny gradients; scaling keeps the variance of the scores around 1.",
         "It normalizes every key vector to unit length so attention becomes cosine similarity.",
         "It makes the attention matrix sparse so long sequences fit in memory.",
         "It turns the scores into probabilities, so the softmax becomes optional."],
        r"""
**Scaling stabilizes the softmax.** If the components of \(q\) and \(k\) have variance 1, then \(\operatorname{Var}(q\cdot k)=d_k\). With \(d_k=128\), scores spread widely, the softmax becomes almost one-hot and its gradients vanish. Dividing by \(\sqrt{d_k}\) brings the variance back to about 1:

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

**Why the others are wrong**
- It doesn't normalize the vectors. Cosine similarity would divide by the vector norms, not by a constant.
- Scaling by a constant changes no zero into a non-zero, so the matrix doesn't become sparse. Memory for long contexts is handled by things like FlashAttention, sliding windows or sparse attention.
- The softmax is what turns scores into probabilities. Scaling only changes how peaked they are.
""", links=[("Attention Is All You Need", "https://arxiv.org/abs/1706.03762")]),

    yesno("1", "Answer Yes or No for each statement about decoder-only transformers (GPT-style models).",
        [("A causal mask stops each position from attending to later positions.", True),
         ("Multi-head attention lets different heads attend to different relationships in parallel.", True),
         ("Without positional information (learned, sinusoidal or RoPE), self-attention can't tell word order.", True),
         ("The cost of full self-attention grows linearly with sequence length.", False)],
        """
- **Causal mask: Yes.** Generation is left to right, so training masks future tokens. That's what makes next-token prediction possible.
- **Multi-head: Yes.** Each head has its own Q/K/V projections, so one head can track syntax while another tracks coreference, for example.
- **Positions: Yes.** Attention by itself is permutation-invariant. Models add position through embeddings or rotary position encoding (RoPE), which most modern open models use.
- **Linear cost: No.** Every token attends to every other token, so compute and attention memory grow with **n²**. That's why long context is expensive, and why the KV cache (Section 2) matters.
"""),

    single("1", "What does grouped-query attention (GQA) change compared with standard multi-head attention, and why do serving teams care?",
        ["*Several query heads share one key/value head, which shrinks the KV cache and speeds up decoding with little quality loss.",
         "Each query head gets more key/value heads, which raises quality but doubles memory.",
         "It removes the softmax so attention can run in INT8.",
         "It groups tokens into chunks so attention cost becomes linear."],
        """
**GQA shares K/V heads across groups of query heads.** In multi-head attention (MHA) every head has its own K and V. Multi-query attention (MQA) shares one K/V head across all queries. GQA sits in between, for example 32 query heads and 8 K/V heads.

During decoding the model keeps K and V for every past token, so the KV cache size depends on the **number of K/V heads**. Fewer K/V heads means a smaller cache, larger batches and faster decoding. Most recent open models (Llama 3, Mistral, Qwen) use GQA.

**Why the others are wrong:** it reduces K/V heads rather than adding them, it keeps the softmax, and it doesn't chunk tokens.
"""),

    # 2 ─ Tokens, context & decoding
    match("2", "Match each decoding setting to what it does.",
        [("Temperature", "Divides the logits: below 1 sharpens the distribution, above 1 flattens it"),
         ("Top-p (nucleus)", "Samples only from the smallest set of tokens whose probabilities add up to p"),
         ("Top-k", "Samples only from the k most likely tokens"),
         ("Greedy decoding", "Always takes the single most likely token"),
         ("Stop sequences", "End generation as soon as a given string appears")],
        """
| Setting | Effect |
|---|---|
| **Temperature** | Logits are divided by T before the softmax. Low T means more deterministic output (good for extraction and tool calls). High T means more varied output. |
| **Top-p** | Keeps the "nucleus" of tokens that make up p of the probability mass. The set grows or shrinks depending on how confident the model is. |
| **Top-k** | A fixed cutoff of k tokens, however the probability is spread. |
| **Greedy** | The argmax at each step. Same as temperature → 0. |
| **Stop sequences** | A hard stop, for example at `\\nObservation:` in a ReAct loop. |

In interviews, add that **temperature 0 is not guaranteed to be deterministic** on hosted APIs: batching and floating-point non-determinism can still change outputs. Use structured outputs and validation, not temperature alone, for reliability.
""", extra=["Penalizes tokens that already appeared in the output"]),

    single("2", "You put a 40-page policy into the prompt. The answer is in the middle and the model keeps missing it, although it finds facts near the start and end. What is the best-known explanation and fix?",
        ["*\"Lost in the middle\": models use information at the start and end of long contexts more reliably. Retrieve only relevant chunks and put the key evidence near the question.",
         "The context window is too small, so the middle was truncated. Switch to a model with a bigger window.",
         "Temperature is too high. Set it to 0.",
         "The tokenizer drops tokens in the middle of long prompts."],
        """
**Lost in the middle** (Liu et al., 2023): accuracy follows a U-shape, highest when the relevant passage is at the start or end of the context and lowest in the middle. A bigger window doesn't fix it, because the content already fits.

**What works:** retrieve and rerank so the prompt holds fewer, better chunks; put the most relevant evidence last (just before the question) or first; ask the model to quote the evidence first.

**Why the others are wrong:** the text wasn't truncated (truncation would cut the end, not the middle), temperature doesn't change what the model can find, and tokenizers don't drop tokens.
""", links=[("Lost in the Middle (paper)", "https://arxiv.org/abs/2307.03172")]),

    multi("2", "Your product serves Arabic and English users. Which TWO statements about tokenization are true and matter for cost and latency?",
        ["*Many tokenizers split Arabic into more tokens per word than English, so the same message can cost more and use more context.",
         "*Token counts depend on the model's tokenizer, so budget and truncation logic must use that model's tokenizer.",
         "Tokens are always whole words, so you can estimate cost by counting words.",
         "Arabic text is tokenized right to left, so prompts must be reversed before sending."],
        """
- **Arabic costs more tokens:** BPE vocabularies trained mostly on English text split Arabic words (which carry clitics like و، ال، ب) into more pieces. More tokens means higher cost, more latency and less room in the context. Measure it on your own data.
- **Use the model's own tokenizer** (for example `tiktoken` for OpenAI models, or the Hugging Face tokenizer for open models) for budgets, chunk sizes and truncation.

**Why the others are wrong:** tokens are sub-word units, so word counts are only rough. Text is tokenized in logical (storage) order; right-to-left is a display concern.
"""),

    single("2", "What is the KV cache and what limits it?",
        ["*It stores the keys and values of past tokens so each new token only computes attention for itself. Its memory grows with sequence length × layers × K/V heads × batch size.",
         "It caches whole answers to repeated prompts so the model can skip generation.",
         "It stores the model weights in GPU memory in a compressed form.",
         "It stores embeddings of retrieved documents for RAG."],
        r"""
**Without a KV cache,** generating token t would recompute K and V for all t−1 earlier tokens. The cache keeps them, so decoding is one step per token. The price is memory, roughly

$$\text{KV bytes}\approx2\times L\times h_{kv}\times d_{\text{head}}\times n_{\text{seq}}\times n_{\text{batch}}\times b$$

That's why long contexts and big batches run out of GPU memory, and why GQA (fewer K/V heads), KV quantization and **PagedAttention** (vLLM) exist.

**Why the others are wrong:** caching whole answers is a response cache or semantic cache; weights aren't the KV cache; retrieved-document embeddings belong to the vector store.
"""),

    # 3 ─ Embeddings & similarity
    yesno("3", "Answer Yes or No for each statement about embeddings and similarity.",
        [("If all vectors are L2-normalized, ranking by dot product gives the same order as ranking by cosine similarity.", True),
         ("You can compare an embedding from model A with an embedding from model B as long as both have 1536 dimensions.", False),
         ("When you switch embedding models, you must re-embed the whole corpus.", True),
         ("A bi-encoder embeds the query and the document separately, so document vectors can be precomputed.", True)],
        r"""
- **Dot product = cosine for unit vectors: Yes.** \(\cos(a,b)=\frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}\). With \(\lVert a\rVert=\lVert b\rVert=1\) they're equal, which is why many systems normalize and use inner product (it's faster).
- **Mixing models: No.** Each model has its own vector space. Equal dimension count means nothing.
- **Re-embed on model change: Yes.** Plan it as a migration: a new column or index, a backfill, a dual-read comparison, then the switch.
- **Bi-encoder: Yes.** That's what makes vector search scale. A **cross-encoder** reads query and document together, which is more accurate but has to run for each pair at query time (used for reranking).
"""),

    single("3", "Some embedding models are trained with Matryoshka representation learning. What does that let you do?",
        ["*Truncate vectors to fewer dimensions (for example 3072 → 256) and still get useful similarity, trading a little accuracy for storage and speed.",
         "Embed images and text into the same space.",
         "Search without any vector index.",
         "Combine several embeddings into one by nesting them."],
        """
**Matryoshka embeddings** put the most important information in the first dimensions, so a prefix of the vector is itself a good embedding. That lets you store 256 or 512 dimensions instead of 3072. It also helps with index limits; pgvector's `vector` type can only index up to 2,000 dimensions with HNSW.

A common pattern: search with short vectors, then rescore the top candidates with full vectors.

**Why the others are wrong:** multimodal embeddings (CLIP-style) are a different idea; you still need an index for scale; "nesting" isn't combining embeddings.
"""),

    # 4 ─ Adapting a model
    match("4", "Match each need to the approach you'd reach for first.",
        [("Answers must use the company's policies, which change every week", "RAG over the policy documents"),
         ("Output must always follow a fixed JSON schema", "Structured outputs / constrained decoding"),
         ("A small model must copy a specific tone and format seen in 5,000 examples", "Fine-tuning (for example LoRA)"),
         ("The model must check live stock levels", "Tool / function calling"),
         ("A quick behavior change for a prototype", "Prompt engineering")],
        """
A rule of thumb interviewers like: **prompt → RAG/tools → fine-tune**, in rising cost and effort.

- **Fresh or private knowledge → RAG.** Fine-tuning is a poor way to add facts: they go stale, can't be cited, and are hard to remove.
- **Format → structured outputs.** Schema-constrained decoding guarantees valid JSON. Fine-tuning only makes it more likely.
- **Behavior and style at scale → fine-tuning.** LoRA on a smaller model can match a big model on a narrow task at lower cost and latency.
- **Live data or actions → tools.** The model asks; your code calls the system.
- **Prototype → prompting.** Cheapest to try and to change.
""", extra=["Train a model from scratch"]),

    single("4", "How does LoRA fine-tune a large model cheaply?",
        ["*It freezes the original weights and learns a low-rank update ΔW = B·A (rank r ≪ d) for chosen layers, so only a small fraction of parameters is trained and the adapter can be merged or swapped.",
         "It prunes the model to a lower rank permanently, making it smaller.",
         "It trains only the final output layer and freezes everything else.",
         "It quantizes the weights to 4 bits and retrains them."],
        r"""
**LoRA (Low-Rank Adaptation):** for a weight matrix \(W\in\mathbb{R}^{d\times k}\), train two small matrices \(B\in\mathbb{R}^{d\times r}\) and \(A\in\mathbb{R}^{r\times k}\) with \(r\) around 8–64. The forward pass uses \(W+BA\). You train often under 1% of the parameters, need far less GPU memory, and can keep one base model with many small adapters (one per client or task). You can merge the adapter into W for serving.

**QLoRA** adds a 4-bit (NF4) quantized frozen base model, so large models can be fine-tuned on one GPU. The LoRA weights themselves stay in higher precision.

**Why the others are wrong:** LoRA doesn't prune; it adapts more than the last layer (usually the attention projections, often the MLP too); quantize-and-retrain describes QLoRA only partly, and the base weights stay frozen.
""", links=[("LoRA", "https://arxiv.org/abs/2106.09685"), ("QLoRA", "https://arxiv.org/abs/2305.14314")]),

    open_q("4", "A product manager asks: \"Why don't we just fine-tune GPT on all our internal documents so it knows everything?\" How do you answer?",
        """
**Model answer (about 1 minute)**

"Fine-tuning teaches **behavior** better than **facts**. For internal knowledge I'd use RAG, for four reasons:

1. **Freshness:** documents change weekly. RAG picks that up at the next ingestion; a fine-tune needs retraining.
2. **Citations and trust:** RAG can show the source paragraph. A fine-tuned model can't say where a fact came from, and it can still make things up.
3. **Permissions:** with RAG I filter documents by the user's access rights at query time. Facts baked into weights are visible to everyone who can call the model.
4. **Deletion and compliance:** removing a document from an index is easy. Removing it from model weights isn't.

Where fine-tuning **does** help: a consistent output format or tone, domain jargon, or making a smaller, cheaper model good at one narrow task. Often the best system is RAG for knowledge plus a light fine-tune or few-shot prompts for behavior."

**What interviewers listen for:** the knowledge-vs-behavior distinction, permissions, and that you'd prove it with an evaluation rather than opinion.

**Red flags:** "fine-tuning removes hallucinations", or choosing fine-tuning without asking how often the data changes.
"""),

    # 5 ─ Classic ML
    single("5", "An agent auto-runs a remediation script when its classifier says \"fix X applies\". A wrong run can disrupt a user's laptop; a missed case just creates a normal ticket. Which metric should you optimize first?",
        ["*Precision for the \"run the fix\" class: when the agent acts, it must be right, even if that means escalating more cases.",
         "Recall: catch every case where the fix applies.",
         "Accuracy over all classes.",
         "F1, because it always balances the trade-off correctly."],
        r"""
**Match the metric to the cost of each error.** Here a false positive (running the fix when it doesn't apply) is expensive, while a false negative (sending it to a human) is cheap. So you want **high precision**, \(\frac{TP}{TP+FP}\), on the action class, and you tune the confidence threshold until precision meets the target (for example ≥ 99%), accepting lower recall.

**Why the others are wrong**
- **Recall first** would run the fix more often, including wrongly.
- **Accuracy** misleads on imbalanced data: if 95% of tickets aren't fix X, a model that never acts is 95% accurate.
- **F1** weights precision and recall equally. Here the costs aren't equal. Use F-β or a precision target.
"""),

    multi("5", "Training loss keeps falling but validation loss started rising after epoch 3. Which TWO actions are appropriate?",
        ["*Stop early at the best validation checkpoint.",
         "*Add regularization or more (or augmented) training data.",
         "Train for more epochs until validation loss comes back down.",
         "Raise the learning rate so the model escapes the minimum."],
        """
This is **overfitting**: the model is memorizing the training set. Standard fixes: **early stopping** at the best validation checkpoint, **regularization** (dropout, weight decay, a smaller model, or a lower LoRA rank), and **more or augmented data**.

**Why the others are wrong:** more epochs usually make overfitting worse, and a higher learning rate destabilizes training without addressing variance.

**Interview tip:** mention that the validation set must reflect production (same languages, same channels) and that a separate **test set** you never tune on keeps the final number honest.
"""),
]
