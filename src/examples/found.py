EXAMPLES = {
"why are the scores divided by": r"""
Take \(d_k=64\), so \(\sqrt{d_k}=8\), and three raw scores \(q\cdot k=[24,\,8,\,0]\).

| | Scores fed to softmax | Softmax output |
|---|---|---|
| Unscaled | [24, 8, 0] | **[≈1.000, 0.0000001, ≈0]** (almost one-hot) |
| Scaled by 1/8 | [3, 1, 0] | **[0.84, 0.11, 0.04]** |

With the unscaled scores, the first key gets essentially all the weight. The gradient of a near-one-hot softmax is close to zero, so the model barely learns which keys *should* matter. After scaling, the weights are still clearly ordered but soft, and gradients flow.

```python
import numpy as np
s = np.array([24., 8., 0.])
softmax = lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum()
print(softmax(s).round(7))      # [1.0000000e+00 1.1e-07 0.0e+00]
print(softmax(s / 8).round(2))  # [0.84 0.11 0.04]
```
""",

"decoder-only transformers": r"""
**Causal mask** for the sentence *"The cat sat"* (1 = may attend):

| query ↓ / key → | The | cat | sat |
|---|---|---|---|
| The | 1 | 0 | 0 |
| cat | 1 | 1 | 0 |
| sat | 1 | 1 | 1 |

"cat" can use "The" and itself, but never peek at "sat", which is what it's being trained to predict next.

**Quadratic cost in numbers:** one head in one layer scores every token against every token.
- 8,000 tokens → 64 million scores
- 32,000 tokens → 1.02 billion scores (**4× the length, 16× the work**)

That's why a 4× longer prompt can cost far more than 4× the time before the first token appears.
""",

"grouped-query attention": r"""
**Llama 3 8B** has 32 layers, 32 query heads, **8 K/V heads**, and head size 128. KV cache per token in FP16:

$$\underbrace{2}_{K,V}\times\underbrace{32}_{\text{layers}}\times\underbrace{8}_{h_{kv}}\times\underbrace{128}_{d_{\text{head}}}\times\underbrace{2}_{\text{bytes}}=131{,}072\ \text{B}=128\ \text{KiB}$$

| Attention type | K/V heads | KV cache per token | One 8k-token conversation |
|---|---|---|---|
| Multi-head (MHA) | 32 | 512 KiB | 4 GiB |
| **Grouped-query (GQA)** | **8** | **128 KiB** | **1 GiB** |

On an 80 GB GPU, that 4× saving is the difference between serving a handful of long conversations at once and serving dozens.
""",

"Match each decoding setting": r"""
Logits for the next token: **"restart" = 2.0, "reboot" = 1.0, "banana" = 0.1**

| Setting | Probabilities / behavior |
|---|---|
| Temperature 1.0 | restart 0.66, reboot 0.24, banana 0.10 |
| Temperature 0.5 (logits ÷ 0.5) | restart **0.86**, reboot 0.12, banana 0.02: sharper |
| Top-p 0.9 (at T = 1) | keep restart + reboot (0.66 + 0.24 = 0.90), drop banana |
| Top-k 1 | only "restart" = greedy |
| Stop sequence `"\nObservation:"` | the model stops before inventing a fake tool result |

**In practice:** tool calls and extraction use temperature 0–0.2; creative replies (marketing copy) use 0.7–1.0.

```python
client.chat.completions.create(model=M, messages=msgs, temperature=0.1, top_p=1, stop=["\nObservation:"])
```
""",

"40-page policy into the prompt": r"""
**Before:** the whole 40-page HR policy (≈ 30k tokens) goes into the prompt. The answer, "carry-over of unused leave is capped at 10 days", is on page 20, and the model replies "the policy doesn't mention carry-over."

**After:**
```text
[system] Answer only from the sources below. Quote the sentence you used.
[sources]
  <doc id="hr-7.3">…leave policy overview…</doc>
  <doc id="hr-7.4">…public holidays…</doc>
  <doc id="hr-7.5">Unused annual leave may be carried over, capped at 10 days…</doc>   ← most relevant, placed last
[user] How many leave days can I carry over to next year?
```
Five retrieved chunks (≈ 2k tokens) with the best one right before the question: cheaper, faster, and the model answers "10 days [hr-7.5]".
""",

"Arabic and English users": r"""
Measure it on your own text with the model's tokenizer:

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")      # the tokenizer used by recent OpenAI models
en = "I want to reset my password, please."
ar = "أريد إعادة تعيين كلمة المرور الخاصة بي من فضلك."
print(len(en.split()), len(enc.encode(en)))
print(len(ar.split()), len(enc.encode(ar)))
```

Compare **tokens per word** for each language and use that ratio in your cost estimate. If Arabic comes out at, say, 1.5× the tokens of English for the same meaning, then a 4k-token chunk budget holds less Arabic text, and 10,000 Arabic conversations cost about 1.5× as much. Re-measure when you switch models: different tokenizers give different numbers.
""",

"What is the KV cache": r"""
Sizing a server for **Llama 3 8B** (128 KiB of KV cache per token, see the GQA question):

| Load | Tokens held | KV cache |
|---|---|---|
| 1 chat × 4k tokens | 4,096 | 0.5 GiB |
| 32 chats × 4k tokens | 131,072 | **16 GiB** |
| 32 chats × 32k tokens (long RAG prompts) | 1,048,576 | **128 GiB**: doesn't fit next to the 16 GB of weights on an 80 GB GPU |

So "why does the server refuse new requests at 20 users?" is often a KV-cache answer, not a compute answer. Fixes: shorter prompts, fewer concurrent long contexts per GPU, KV quantization, or more GPUs.
""",

"embeddings and similarity": r"""
**Dot product = cosine after normalizing:**

```python
import numpy as np
a, b = np.array([3., 4.]), np.array([4., 3.])
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))        # 24 / 25 = 0.96
an, bn = a / np.linalg.norm(a), b / np.linalg.norm(b)          # [0.6, 0.8], [0.8, 0.6]
print(cos, an @ bn)                                            # 0.96 0.96
```

**Mixing models fails silently:** you index 200k chunks with model A, then embed queries with model B (also 1536 dims). Queries still return 10 results with plausible-looking scores, but the results are close to random. Nothing errors, so put the model name next to every vector and check it at query time.
""",

"Matryoshka": r"""
OpenAI's `text-embedding-3` models accept a `dimensions` parameter that returns a shortened vector:

```python
v_full  = client.embeddings.create(model="text-embedding-3-large", input=text).data[0].embedding   # 3072 dims
v_short = client.embeddings.create(model="text-embedding-3-large", input=text, dimensions=256).data[0].embedding
```

Storage for **1 million chunks** in float32:

| Dimensions | Size |
|---|---|
| 3072 | 1M × 3072 × 4 B ≈ **12.3 GB** (and too many dims for a pgvector `vector` HNSW index) |
| 256 | 1M × 256 × 4 B ≈ **1.0 GB** |

Check recall@10 on your evaluation set at 256, 512 and 1024 dims, and pick the smallest that meets your target.
""",

"Match each need to the approach": r"""
One client, five requests, five different tools:

| Client says | You build |
|---|---|
| "Answer from our HR policies" (updated weekly) | Ingest policies → hybrid search → answer with citations |
| "Return `{category, priority, device_id}` for each ticket" | `response_format` with a strict JSON schema |
| "Write replies in our support team's tone" (5,000 past replies) | LoRA fine-tune of a small model, then compare it against few-shot prompting in an evaluation |
| "Tell the user if the item is in stock" | Tool `get_stock(sku, branch)` that calls the inventory API |
| "Can we try making it more formal?" | Edit the system prompt and rerun the evaluation set |
""",

"How does LoRA fine-tune": r"""
**Parameter count** for one 4096 × 4096 attention projection, LoRA rank r = 16:

$$\underbrace{4096\times4096}_{\text{full fine-tune}}=16.8\text{M}\qquad\underbrace{4096\times16}_{B}+\underbrace{16\times4096}_{A}=131\text{k trainable}\ (0.8\%)$$

```python
from peft import LoraConfig, get_peft_model
config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
model = get_peft_model(base_model, config)
model.print_trainable_parameters()     # trainable params: a fraction of a percent of the total
```

One base model can serve three clients with three small adapter files (tens of MB each) instead of three full copies of the model.
""",

"fine-tune GPT on all our internal documents": r"""
**A concrete story to tell:** on 1 March the leave policy changes from 21 to 25 days.

| | RAG | Fine-tuned model |
|---|---|---|
| 1 March | Re-ingest one document (minutes). Answers say 25 days and cite *HR-Policy v4 §3.1* | Still says 21 until you build a new dataset, retrain, re-evaluate and redeploy |
| An employee asks about the managers-only bonus policy | Retrieval filters it out by AD group, so it never reaches the model | The facts are in the weights, visible to anyone who asks cleverly |
| Legal asks to remove a withdrawn document | Delete its chunks from the index | Retrain without it |

Then: "Where fine-tuning *would* help is if we want the assistant to always reply in our support tone, or to make a cheaper small model good at ticket classification."
""",

"auto-runs a remediation script": r"""
1,000 tickets, of which 100 really need fix X.

| Threshold | Fix runs on | Wrongly runs on | Precision | Recall | Sent to humans |
|---|---|---|---|---|---|
| 0.5 | 120 tickets | **30** | 75% | 90% | 10 missed cases |
| 0.9 | 61 tickets | **1** | **98%** | 60% | 40 cases |

At 0.5, 30 employees get a script run on their laptop for no reason. At 0.9, one does, and 40 extra tickets go to the service desk as normal, which they handled before anyway.

```python
from sklearn.metrics import precision_recall_curve
p, r, t = precision_recall_curve(y_true, scores)
threshold = t[(p[:-1] >= 0.98).argmax()]   # lowest threshold that reaches 98% precision
```
""",

"validation loss started rising": r"""
| Epoch | Train loss | Validation loss |
|---|---|---|
| 1 | 1.20 | 1.25 |
| 2 | 0.80 | 0.95 |
| **3** | 0.55 | **0.88** ← best |
| 4 | 0.35 | 0.93 |
| 5 | 0.20 | 1.05 |

Keep the epoch-3 checkpoint. With Hugging Face `Trainer`:

```python
args = TrainingArguments(eval_strategy="epoch", save_strategy="epoch",
                         load_best_model_at_end=True, metric_for_best_model="eval_loss",
                         weight_decay=0.01)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
```
""",

"A token's query is q = [1, 0, 2]": r"""
The same scores as shares, with \(\sqrt{d_k}=\sqrt3\approx1.73\):

| Token | Score | ÷ 1.73 | Share |
|---|---|---|---|
| cat | 2 | 1.15 | 8% |
| **sat** | 6 | 3.46 | **78%** |
| mat | 3 | 1.73 | 14% |

Change the query to [0, 1, 0] and "mat" wins with a score of 9: the query decides which numbers matter.
""",

'Match each part of a transformer layer to its job': r"""
One word on its way through a layer, with small numbers:

| Step | Vector |
|---|---|
| in | [1, 7, −5, −5] |
| attention adds [0, 0, 4, −2] | [1, 7, −1, −7] |
| MLP adds [3, −2, 0, 1] | [4, 5, −1, −6] |

The original [1, 7, −5, −5] is still in there: every step only **added** something.
""",

'where do Q, K and V come from in the cross-attention step': r"""
Translating "The cat sleeps". The decoder has written "Le chat" and asks for the next word:

| English word (K, V) | Share |
|---|---|
| The | 5% |
| cat | 10% |
| **sleeps** | **85%** |

→ writes "dort". For the previous word, the same K and V were used, but the query was different, and "cat" won.
""",

'sort 10 million short emails a day': r"""
A rough comparison with example prices, for 10 million emails of 200 tokens a day:

| Option | Cost per day |
|---|---|
| Large LLM at $2.50 per million input tokens | \(2{,}000\times2.50=\$5{,}000\) |
| Small LLM at $0.15 per million | $300 |
| Fine-tuned encoder on one or two rented graphics cards | tens of dollars |

A good path: let a large LLM label 20,000 emails, have people check a sample, then train the small encoder on them.
""",

'statement about positions in a transformer': r"""
Prompt caching shows the last statement in practice:

- Request 1: `[rules][tools][question A]`
- Request 2: `[rules][tools][question B]` → the first two parts are reused ✓
- Request 3: `[today's date][rules][tools][question B]` → **nothing** is reused ✗, because the very first tokens changed

Fix: put the date at the **end** of the prompt.
""",

'Mixtral 8x7B stores about 47 billion parameters': r"""
$$47\times10^{9}\ \text{parameters}\times2\ \text{bytes}=94\ \text{GB}\qquad\text{at 4 bits: about }24\ \text{GB}$$

So in 16-bit it doesn't fit on one 80 GB card, although it answers about as fast as a 13B model, which would need only 26 GB.
""",

'a text of 1,000 tokens goes through the model once': r"""
Training text "The cat sat down":

| Input | Target |
|---|---|
| `<BOS>` | The |
| The | cat |
| cat | sat |
| sat | down |

Four lessons from one pass. The loss is the average of the four.
""",

'between pressing Enter and seeing the first word': r"""
A 2,000-token prompt with a 300-token answer:

| Phase | Work | Time (example) |
|---|---|---|
| Read the prompt | 2,000 tokens in one parallel pass | 0.4 s to the first word |
| Write the answer | 300 passes with 1 new token each | 300 × 20 ms = 6 s |

With a 20,000-token prompt, the first word would take several seconds, while the writing speed would change much less.
""",
}
