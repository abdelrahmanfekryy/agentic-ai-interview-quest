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
        ["*Large dot products push the softmax into regions with tiny gradients; scaling prevents that.",
         "It normalizes every key vector to unit length, so that attention becomes the same as cosine similarity.",
         "It makes the attention matrix sparse, so that much longer sequences fit into the memory of one GPU.",
         "It turns the scores into probabilities, so that the softmax after it becomes optional and can be skipped."],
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
        ["*Several query heads share one key/value head, which shrinks the KV cache with little quality loss.",
         "Each query head gets several key/value heads, which raises quality but multiplies the memory for the cache.",
         "It removes the softmax from every head, so that the whole attention step can run in fast INT8 arithmetic.",
         "It groups neighboring tokens into chunks, so attention cost grows linearly with length."],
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
        ["*Models use the start and end of long contexts more reliably. Retrieve only the relevant chunks and place them near the question.",
         "The context window is too small, so the middle of the policy was cut off.",
         "The temperature is too high, so the model skips passages at random. Set it to 0.",
         "The tokenizer drops tokens in the middle of long prompts."],
        """
**Lost in the middle** (Liu et al., 2023): accuracy follows a U-shape, highest when the relevant passage is at the start or end of the context and lowest in the middle. A bigger window doesn't fix it, because the content already fits.

**What works:** retrieve and rerank so the prompt holds fewer, better chunks; put the most relevant evidence last (just before the question) or first; ask the model to quote the evidence first.

**Why the others are wrong:** the text wasn't truncated (truncation would cut the end, not the middle), temperature doesn't change what the model can find, and tokenizers don't drop tokens.
""", links=[("Lost in the Middle (paper)", "https://arxiv.org/abs/2307.03172")]),

    multi("2", "Your product serves Arabic and English users. Which TWO statements about tokenization are true and matter for cost and latency?",
        ["*Many tokenizers split Arabic into more tokens per word than English, so it costs more.",
         "*Token counts depend on the model's tokenizer, so budget and truncation logic must use that model's tokenizer.",
         "Tokens are always whole words, so counting words is an exact way to estimate cost and context.",
         "Arabic is tokenized from right to left, so prompts have to be reversed before they are sent."],
        """
- **Arabic costs more tokens:** BPE vocabularies trained mostly on English text split Arabic words (which carry clitics like و، ال، ب) into more pieces. More tokens means higher cost, more latency and less room in the context. Measure it on your own data.
- **Use the model's own tokenizer** (for example `tiktoken` for OpenAI models, or the Hugging Face tokenizer for open models) for budgets, chunk sizes and truncation.

**Why the others are wrong:** tokens are sub-word units, so word counts are only rough. Text is tokenized in logical (storage) order; right-to-left is a display concern.
"""),

    single("2", "What is the KV cache and what limits it?",
        ["*It stores the keys and values of past tokens; its memory grows with sequence length and batch size.",
         "It stores whole answers to earlier prompts, so repeated questions skip generation; it is limited by disk space.",
         "It stores the model weights in GPU memory in a compressed form; it is limited by the size of the model.",
         "It stores the embeddings of retrieved documents for RAG; it is limited by the number of documents."],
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
        ["*Cut vectors to fewer dimensions (for example 3072 → 256) with only a small loss of accuracy.",
         "Embed images and text into the same space, so that a photo can be found with a written question.",
         "Search without any vector index, because the vectors are already sorted by similarity.",
         "Nest the embeddings of several documents in one vector, so that a single search covers all of them."],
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
        ["*It freezes the original weights and trains two small matrices per chosen layer, whose product is added to them.",
         "It permanently prunes the weight matrices to a lower rank, which makes the model smaller and therefore cheaper to train.",
         "It trains only the final output layer and freezes everything before it.",
         "It quantizes all weights to 4 bits first and then retrains every one of them, which needs only a quarter of the memory."],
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
        ["*Precision of the \"run the fix\" class, even if more cases are escalated.",
         "Recall of the \"run the fix\" class, so that no user has to wait for a ticket.",
         "Accuracy over all classes, because it is the number that managers understand best.",
         "F1, because it balances both kinds of mistakes correctly in every situation."],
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

    # ─ Added with the zero-to-hero chapters (kept at the end so question IDs, and saved progress, don't change)
    single("1", "A token's query is q = [1, 0, 2]. Three tokens have these keys: \"cat\" = [2, 1, 0], \"sat\" = [0, 1, 3], \"mat\" = [1, 9, 1]. Which one gets the largest share of attention?",
        ["*\"sat\", because its dot product with the query is the highest.",
         "\"mat\", because its key contains the largest number, and large numbers dominate a dot product.",
         "\"cat\", because it comes first in the sentence.",
         "All three get the same share until the values are added."],
        r"""
Multiply matching positions and add:

- cat: \(1\cdot2+0\cdot1+2\cdot0=2\)
- **sat: \(1\cdot0+0\cdot1+2\cdot3=6\)**
- mat: \(1\cdot1+0\cdot9+2\cdot1=3\)

Dividing by \(\sqrt{d_k}\) and applying softmax changes the sizes but never the order, so "sat" wins.

**Why the others are wrong:** the 9 in "mat" is multiplied by 0, because this query doesn't care about that position. Order in the sentence isn't part of the score by itself. Values are mixed after the shares are fixed.
"""),

    match("1", "Match each part of a transformer layer to its job.",
        [("Attention", "Moves information between tokens"),
         ("MLP (feed-forward)", "Processes each token on its own and holds most of the parameters"),
         ("Residual connection", "Adds a step's result to its input, so nothing is lost"),
         ("Normalization (RMSNorm)", "Keeps vectors at a standard size so training stays stable"),
         ("Causal mask", "Stops a token from seeing the tokens after it")],
        r"""
A modern (pre-norm) layer is two residual blocks:

$$x \leftarrow x+\operatorname{Attention}(\operatorname{Norm}(x))\qquad x \leftarrow x+\operatorname{MLP}(\operatorname{Norm}(x))$$

A short way to say it in an interview: **attention lets tokens talk, the MLP lets them think, the residual keeps what was there, and normalization keeps the numbers under control.**
""", extra=["Turns text into token IDs"]),

    single("1", "In a translation model with an encoder and a decoder, where do Q, K and V come from in the cross-attention step?",
        ["*Q comes from the text being written, K and V from the text being read.",
         "Q comes from the text being read, K and V from the text being written.",
         "All three come from the decoder; the encoder only supplies the positions of the input words.",
         "Q and K come from the encoder, V from the decoder."],
        """
The decoder asks "what in the input matters for my next word?", so the **query** is its own. The encoder holds the answers, so it supplies the **keys** and **values**.

The math is the same as in self-attention. The only difference is that two texts are involved. A practical side effect: the encoder runs **once**, and its keys and values are reused for every output word.
""", links=[("The Illustrated Transformer", "https://jalammar.github.io/illustrated-transformer/")]),

    single("1", "You must sort 10 million short emails a day into 12 fixed categories, cheaply and fast. You have plenty of labeled examples. Which model type fits best?",
        ["*A small encoder-only model (BERT style), fine-tuned on the examples.",
         "A large decoder-only LLM with a long prompt for every email.",
         "An encoder-decoder model that writes the category as a sentence.",
         "A decoder-only model with a mixture of experts, to save memory."],
        """
Sorting needs **understanding, not writing**. An encoder sees each word's left and right context, gives its answer in a single pass, and can be small enough to run very cheaply.

**Why the others are wrong:** a large LLM would work, but at many times the cost and waiting time; it's a good way to *create* labels or to start without examples. Writing the category as text adds generation steps for nothing. MoE saves compute, not memory.
"""),

    yesno("1", "Answer Yes or No for each statement about positions in a transformer.",
        [("RoPE rotates queries and keys, but not values.", True),
         ("With learned absolute position embeddings (GPT-2), a model can read texts longer than its trained maximum without changes.", False),
         ("With RoPE, the attention score between two tokens depends on how far apart they are.", True),
         ("If you insert a sentence at the start of a prompt, the cached keys and values of the later tokens stay valid.", False)],
        r"""
- **RoPE and values: Yes.** Position decides who to listen to, not what is said.
- **Learned positions: No.** There is one trained vector per position; after the last one there is nothing to look up.
- **Distance: Yes.** \((R(m\theta)q)\cdot(R(n\theta)k)=q\cdot R((n-m)\theta)\,k\), so only \(n-m\) is left.
- **Inserting at the start: No.** All later tokens move to new positions, and they now see different earlier text. This is also why prompt caching only works for an **identical beginning**.
"""),

    single("2", "Mixtral 8x7B stores about 47 billion parameters and uses about 13 billion per token. What does that mean when you plan the hardware?",
        ["*Memory like a 47B model, computing work like a 13B model.",
         "Memory like a 13B model, computing work like a 47B model.",
         "Both memory and computing work like a 13B model.",
         "Both memory and computing work like a 47B model, because all experts run for every token."],
        """
A router picks 2 of 8 experts per token and layer. The other experts do no work, but any of them may be needed for the **next** token, so all of them must stay loaded.

So a mixture of experts buys **quality per unit of compute**, and pays for it with memory. That's attractive when many users share one server, and less so on a small machine.
"""),

    single("2", "During training, a text of 1,000 tokens goes through the model once. About how many next-token predictions does the model learn from?",
        ["*About 1,000: every position predicts the token after it.",
         "One: only the last position makes a prediction.",
         "About 1,000, but only if the text is sent through the model 1,000 times.",
         "About 500: half of the text is needed as context."],
        """
The target is the same text shifted by one, and the **causal mask** guarantees that no position can see its own answer. So all positions are trained in **one parallel pass**.

Writing an answer is different: the next token isn't known yet, so generation needs one pass per token. This is the main reason transformers train so much faster than RNNs, but still write one token at a time.
"""),

    open_q("2", "\"What happens inside an LLM between pressing Enter and seeing the first word?\"",
        """
**Model answer: follow the text through the machine, about two minutes.**

1. **Tokenize:** the prompt is cut into tokens, each with an ID.
2. **Embed:** each ID is looked up in a table and becomes a vector.
3. **Go through the layers** (for example 32 times): normalize → attention (with positions added by RoPE and a causal mask) → add; normalize → MLP → add. All prompt tokens are processed **in parallel**, and their keys and values are stored in the **KV cache**.
4. **Final step:** the vector of the **last** token is compared with one row per known token. That gives the logits.
5. **Softmax and sampling:** logits become probabilities; temperature and top-p shape the choice.
6. **Show it:** the token becomes text and is streamed to the user. Then the loop continues, now with **one** new token per pass, thanks to the KV cache.

**Good things to add**
- The time to the first word depends mostly on **prompt length** (step 3); the speed afterwards on **memory bandwidth**.
- That's why shorter prompts and prompt caching make the first word appear sooner.

**Red flags:** "it searches a database of answers", or skipping the fact that it writes one token at a time.
"""),
]
