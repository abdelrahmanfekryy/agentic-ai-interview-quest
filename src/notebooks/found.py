from svg import flow, bars, grid, versus, funnel, stack, vectors, curves

S1 = r"""
#### 🪨 Caveman version
> Every word in a sentence looks at every other word and asks: *"who helps me understand what I mean here?"* It gives points to the helpful words and mixes their meaning into its own. Do that many times in a row, and the model understands the sentence well enough to guess the next word.

#### How it really works
A transformer turns text into **tokens**, each token into a vector, and adds **position** information. Then it runs the same block many times (32 layers in an 8B model): **attention** (tokens share information) followed by a small **MLP** (each token thinks on its own). The last layer gives a probability for every possible next token.
""" + flow(["Text\n\"The cat sat\"", "Tokens\n+ positions", "Attention\n(tokens talk)", "MLP\n(tokens think)", "× 32 layers", "Next-token\nprobabilities"],
           "A decoder-only transformer, the design behind GPT, Llama, Qwen and Claude", kinds=[7, 1, 2, 3, 4, 6]) + r"""
**Attention in one line:** each token makes a **query** \(q\) (what am I looking for?), a **key** \(k\) (what do I contain?) and a **value** \(v\) (what do I pass on?). Then:

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

In a GPT-style model a token may only look **backwards** (the causal mask), because during training it must predict the next word without seeing it:
""" + grid(["The", "cat", "sat", "down"], ["The", "cat", "sat", "down"],
           [["1.00", "–", "–", "–"], ["0.30", "0.70", "–", "–"], ["0.10", "0.65", "0.25", "–"], ["0.05", "0.20", "0.60", "0.15"]],
           "Attention weights (each row adds up to 1). Grey cells are masked: no peeking at future words. \"sat\" looks mostly at \"cat\" (who sat?)",
           kinds=[[2, 7, 7, 7], [1, 2, 7, 7], [0, 2, 1, 7], [0, 1, 2, 0]]) + r"""
#### Compare: attention variants
| | Multi-head (MHA) | Grouped-query (GQA) | Multi-query (MQA) |
|---|---|---|---|
| Query heads | 32 | 32 | 32 |
| Key/value heads | 32 | 8 (shared by groups of 4) | 1 |
| KV cache size | 100% | **25%** | ~3% |
| Quality | best | almost the same as MHA | a bit lower |
| Used by | older models | Llama 3, Mistral, Qwen | some early fast models |

#### Numbers: why "longer prompt" hurts
Every token scores against every token, so the work grows with the **square** of the length \(n\):

$$\text{scores per head per layer}=n^{2}\qquad 2{,}000^{2}=4\times10^{6},\quad 32{,}000^{2}\approx1.0\times10^{9}$$
""" + bars([("2,000 tokens", 4, 6, "4 million scores"), ("8,000 tokens", 64, 4, "64 million"), ("32,000 tokens", 1024, 5, "1 billion (16× of 8k)")],
           "Attention scores per head per layer. 4× longer prompt → 16× more attention work") + r"""
**And the \(\sqrt{d_k}\) scaling:** if the parts of \(q\) and \(k\) have variance 1, then \(\operatorname{Var}(q\cdot k)=d_k\). With \(d_k=64\):

$$\operatorname{softmax}([24,\,8,\,0])\approx[1.00,\,0.00,\,0.00]\qquad\operatorname{softmax}\!\left(\frac{[24,\,8,\,0]}{\sqrt{64}}\right)=\operatorname{softmax}([3,\,1,\,0])=[0.84,\,0.11,\,0.04]$$

The first is one-hot, so learning stalls; the second is still ordered but soft enough to learn from.

#### 🧠 Remember
- Attention = tokens sharing information; the MLP = each token processing on its own.
- Causal mask: GPT-style models only look backwards.
- Cost grows with length², which is why long context is slow and expensive.
- GQA shares K/V heads, so the KV cache is 4× smaller with almost no quality loss.
"""

S2 = r"""
#### 🪨 Caveman version
> The model doesn't read words. It reads **Lego pieces** called tokens. It writes one piece at a time: it looks at everything so far, gives every possible next piece a score, then rolls a **weighted dice** to pick one. Temperature decides how wild the dice is.

#### How it really works
""" + flow(["Prompt\ntokens", "Model scores\nevery token", "Turn scores into\nprobabilities", "Pick one\n(sample)", "Append and\nrepeat"],
           "Generation is a loop: one token per step until a stop token or max_tokens", kinds=[7, 1, 3, 4, 2]) + r"""
- **Tokens:** common English words are often 1 token; rare words and many Arabic words split into several. Rule of thumb for English: 1 token ≈ ¾ of a word. **Measure Arabic yourself** with the model's tokenizer.
- **Context window:** prompt + answer must fit (for example 128k tokens). Everything inside costs money and attention.
- **KV cache:** the model saves keys and values of past tokens so each new token only does a small amount of work. It costs GPU memory per token.

#### Numbers: what the decoding settings do
Temperature \(T\) divides the logits \(z\) before the softmax:

$$p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

Logits for the next token: \(z_{\text{restart}}=2.0,\ z_{\text{reboot}}=1.0,\ z_{\text{banana}}=0.1\)
""" + bars([("T = 1.0 · restart", 0.66, 1, "0.66"), ("T = 1.0 · reboot", 0.24, 1, "0.24"), ("T = 1.0 · banana", 0.10, 1, "0.10"),
            ("T = 0.5 · restart", 0.86, 2, "0.86"), ("T = 0.5 · reboot", 0.12, 2, "0.12"), ("T = 0.5 · banana", 0.02, 2, "0.02")],
           "Lower temperature makes the favorite even more likely. Top-p = 0.9 at T = 1 keeps only restart + reboot (0.66 + 0.24 = 0.90)", maxv=1) + r"""
#### Compare
| Setting | What it does | Use it for |
|---|---|---|
| Temperature 0–0.2 | Almost always the top token | Tool calls, extraction, classification |
| Temperature 0.7–1.0 | More variety | Drafting, brainstorming |
| Top-p 0.9 | Drop the long tail of unlikely tokens | Variety without nonsense |
| Top-k 40 | Keep only the 40 best tokens | Same idea, fixed cutoff |
| Stop sequence | End when a string appears | ReAct loops, templates |

#### Numbers: a context budget for one agent call
""" + bars([("System prompt", 2000, 1, "2,000"), ("Tool definitions", 3000, 3, "3,000"), ("Chat history", 6000, 4, "6,000"),
            ("Retrieved chunks", 5000, 2, "5,000"), ("Answer (max_tokens)", 1000, 6, "1,000")],
           "17,000 tokens per call. At an example price of $2.50 per million input tokens, 16,000 input tokens ≈ $0.04 per call, ≈ $400 per 10,000 calls") + r"""
**KV cache for Llama 3 8B** (\(L=32\) layers, \(h_{kv}=8\) K/V heads, \(d_{\text{head}}=128\), FP16 so \(b=2\) bytes):

$$\text{KV per token}=2\times L\times h_{kv}\times d_{\text{head}}\times b=2\times32\times8\times128\times2=131{,}072\ \text{B}=128\ \text{KiB}$$

$$32\ \text{users}\times4{,}096\ \text{tokens}\times128\ \text{KiB}=16\ \text{GiB of GPU memory, just for the cache}$$

**"Lost in the middle":** with a 40-page document in the prompt, facts in the middle are found less reliably than facts at the start or end. Fewer, better chunks beat a giant prompt.

#### 🧠 Remember
- Tokens ≠ words; Arabic often needs more tokens than English for the same meaning.
- Low temperature for anything a program reads; higher for creative text.
- Bigger context = more cost, slower first token, and facts can get lost in the middle.
"""

S3 = r"""
#### 🪨 Caveman version
> An embedding turns a sentence into a **dot on a map**. Sentences that mean the same thing land close together, even with different words. To find an answer, you drop the question on the map and grab the nearest dots.

#### How it really works
An embedding model turns text into a list of numbers (for example 1,024 of them). We measure closeness with **cosine similarity**: how much two arrows point the same way.
""" + vectors([("\"reset my password\"", 0.85, 0.45, 1), ("\"I forgot my login\"", 0.7, 0.6, 2), ("\"printer is jammed\"", -0.55, 0.75, 5)],
              "Same meaning → arrows point the same way (small angle). Different topic → big angle", angle_between="cos(reset, forgot) ≈ 0.98 · cos(reset, printer) ≈ −0.15") + r"""
#### Numbers: cosine by hand
$$\cos(\mathbf a,\mathbf b)=\frac{\mathbf a\cdot\mathbf b}{\lVert\mathbf a\rVert\,\lVert\mathbf b\rVert}$$

With \(\mathbf a=[3,4]\) and \(\mathbf b=[4,3]\):

$$\mathbf a\cdot\mathbf b=3\cdot4+4\cdot3=24,\qquad\lVert\mathbf a\rVert=\lVert\mathbf b\rVert=\sqrt{9+16}=5,\qquad\cos=\frac{24}{5\times5}=0.96\ \text{(very similar)}$$

If you first normalize both to length 1 ([0.6, 0.8] and [0.8, 0.6]), the plain dot product is also 0.96. That's why systems normalize vectors and use the faster dot product.

#### Compare
| | Bi-encoder (embedding model) | Cross-encoder (reranker) |
|---|---|---|
| Reads | Query and document **separately** | Query and document **together** |
| Precompute documents? | Yes, once | No, runs per pair at query time |
| Speed over 1M docs | Milliseconds (with an index) | Impossible; use on top 50 only |
| Accuracy | Good | Better |
| Job | First-stage search | Re-sort the top candidates |

#### Numbers: storage
""" + bars([("3,072 dims", 12.3, 5, "12.3 GB"), ("1,024 dims", 4.1, 4, "4.1 GB"), ("256 dims", 1.0, 6, "1.0 GB")],
           "1 million chunks × dims × 4 bytes (float32). Matryoshka-style models let you cut dims and keep most of the quality") + r"""
#### 🧠 Remember
- Similar meaning → nearby vectors; compare with cosine (or dot product on normalized vectors).
- Never mix vectors from two different embedding models; switching models means re-embedding everything.
- Bi-encoders find candidates fast; cross-encoders judge the top few accurately.
"""

S4 = r"""
#### 🪨 Caveman version
> You hired a smart worker who knows a lot but not **your** company.
> - **Prompt** = tell them what to do today.
> - **RAG** = hand them the right binder to read before answering.
> - **Tools** = give them a phone to call other departments.
> - **Fine-tuning** = send them to a training course so their habits change.

#### How it really works
""" + bars([("Prompt engineering", 1, 6, "hours"), ("RAG / tools", 3, 2, "days–weeks"), ("Fine-tuning (LoRA)", 6, 4, "weeks + data"), ("Training from scratch", 10, 5, "months + a big budget")],
           "Relative cost and effort. Climb only as high as your evaluation says you need", maxv=10) + r"""
#### Compare: which one for which problem
| Problem | Prompt | RAG | Tools | Fine-tune |
|---|---|---|---|---|
| Knows nothing about our policies | ❌ | ✅ | – | ❌ (facts go stale, no citations) |
| Needs live data (stock, ticket status) | ❌ | ❌ | ✅ | ❌ |
| Wrong output format | ✅ first try | – | – | ✅ if prompting fails |
| Must copy our tone at scale | ✅ few-shot | – | – | ✅ |
| Small cheap model must do one task well | – | – | – | ✅ |
| Must respect who can see what | – | ✅ filter at retrieval | ✅ user's permissions | ❌ weights are visible to everyone |

#### How LoRA makes fine-tuning cheap
Keep the big weight matrix \(W\) **frozen**. Learn two thin matrices, \(B\) (tall) and \(A\) (wide), and add their product:

$$W'=W+BA,\qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r\ll d$$

$$\underbrace{4096\times4096}_{\text{full: }16.8\text{M}}\quad\text{vs}\quad\underbrace{4096\times16+16\times4096}_{\text{LoRA, }r=16:\ 131\text{k}\ (0.8\%)}$$
""" + bars([("Full fine-tune of one 4096×4096 layer", 16.8, 5, "16.8 M params"), ("LoRA, rank 16 (B 4096×16 + A 16×4096)", 0.131, 6, "131 k params (0.8%)")],
           "Same layer, ~128× fewer trainable numbers. QLoRA also stores the frozen W in 4 bits") + r"""
#### Numbers: the "just fine-tune it on our documents" trap
The leave policy changes from 21 to 25 days on 1 March.
- **RAG:** re-ingest 1 document → correct answers in minutes, citing §3.1.
- **Fine-tune:** collect data → train (hours to days) → evaluate → redeploy. Until then, it confidently says 21.

#### 🧠 Remember
- Knowledge → RAG. Live data and actions → tools. Behavior, format and tone → prompting, then fine-tuning.
- LoRA trains under 1% of the parameters; one base model can serve many small adapters.
- Always prove the choice with an evaluation, not opinion.
"""

S5 = r"""
#### 🪨 Caveman version
> You guard the cave and shout **"WOLF!"** when you think one is coming.
> - **Precision:** when you shout, how often is it really a wolf?
> - **Recall:** of all the wolves that came, how many did you shout about?
>
> Shout at every noise → great recall, terrible precision. Shout only when you *see teeth* → great precision, you miss some wolves.

#### How it really works
""" + grid(["Really wolf", "Not a wolf"], ["Shouted \"wolf\"", "Stayed quiet"],
           [["TP = 90", "FN = 10"], ["FP = 30", "TN = 870"]],
           "Confusion matrix for 1,000 nights. Precision = 90 / (90 + 30) = 75%. Recall = 90 / (90 + 10) = 90%",
           kinds=[[6, 4], [5, 7]], cell_w=170, label_w=130) + r"""
$$\text{Precision}=\frac{TP}{TP+FP}=\frac{90}{90+30}=75\%\qquad\text{Recall}=\frac{TP}{TP+FN}=\frac{90}{90+10}=90\%$$

$$F_1=\frac{2PR}{P+R}=\frac{2\times0.75\times0.90}{0.75+0.90}\approx0.82$$

#### Compare: which mistake is more expensive?
| Situation | Expensive mistake | Optimize |
|---|---|---|
| Agent auto-runs a fix on a laptop | Running it wrongly (FP) | **Precision** |
| Detecting fraud for human review | Missing fraud (FN) | **Recall** |
| Retrieval's first stage | Missing the right chunk | **Recall@k** |
| Spam folder for the CEO's email | Hiding a real email (FP) | **Precision** |

#### Numbers: moving the threshold
""" + bars([("Threshold 0.5 · precision", 75, 4, "75%"), ("Threshold 0.5 · recall", 90, 4, "90%"),
            ("Threshold 0.9 · precision", 98, 6, "98%"), ("Threshold 0.9 · recall", 60, 6, "60%")],
           "Raising the threshold trades recall for precision: 30 wrong fixes become 1, but 40 tickets go to humans instead of 10", maxv=100) + r"""
#### Overfitting: when the model memorizes instead of learning
""" + curves([("Train loss", [1.20, 0.80, 0.55, 0.35, 0.20], 1), ("Validation loss", [1.25, 0.95, 0.88, 0.93, 1.05], 5)],
             ["ep 1", "ep 2", "ep 3", "ep 4", "ep 5"], "Training keeps improving, validation turns up after epoch 3: keep the epoch-3 checkpoint (early stopping)", ymax=1.3, marks=[(2, "best")]) + r"""
#### 🧠 Remember
- Precision = "when I act, am I right?"; recall = "did I catch them all?"
- Pick the metric by the cost of each mistake; tune the threshold to hit it.
- Accuracy lies on imbalanced data (a model that never acts can be 95% "accurate").
- Validation going up while training goes down = overfitting → stop early, regularize, add data.
"""

NOTEBOOK = {
    "intro": """
Read this before the **LLM & ML foundations** exam. Each section starts with a 🪨 *caveman version* (the idea in plain words), then a picture, a comparison table and real numbers. Interviewers use these basics to check you understand what's under the hood before trusting you with production systems.
""",
    "sections": {"1": S1, "2": S2, "3": S3, "4": S4, "5": S5},
}
