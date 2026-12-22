from svg import flow, bars, grid, versus, funnel, stack, vectors, curves, gantt

C = []


def ch(level, title, practice, terms, md):
    C.append({"id": str(len(C) + 1), "level": level, "title": title, "practice": practice, "terms": terms, "md": md})


# ─────────────────────────────────────────────── 1 · Zero
ch(0, "What is a model?", [], {
    "model": "A program that was not written rule by rule, but **learned** from many examples. Give it an input, it returns an output.",
    "parameter": "One of the numbers inside a model (also called a *weight*). Big models have billions of them; together they hold what the model learned.",
    "training": "Showing the model many examples and nudging its parameters a little each time so its outputs get closer to the right answers.",
    "loss": "A single number that says how wrong the model was on an example. Training tries to make it smaller.",
    "inference": "Using a trained model to get answers. No learning happens; the parameters stay fixed.",
    "LLM": "Large Language Model: a model trained on huge amounts of text to continue text. ChatGPT, Claude, Llama and Qwen are LLMs.",
    "prompt": "The text you send to an LLM: instructions, context and the question.",
}, r"""
#### 🪨 Caveman version
> A child learns what a cat is by seeing many cats, not by reading a rule book. A **model** is the same: show it thousands of examples, correct it when it's wrong, and slowly it gets good. Once it's good, you stop teaching and just **use** it.

#### How it really works
A model is a big math function with adjustable numbers (**parameters**). During **training** we give it an example, measure how wrong it was (the **loss**), and adjust every parameter slightly in the direction that reduces the loss. Repeat millions of times.
""" + flow(["Example\n(input + right answer)", "Model guesses", "Measure the loss\n(how wrong?)", "Adjust parameters\na tiny bit", "Repeat\nmillions of times"],
           "Training loop. After training, inference is just the first two boxes", kinds=[7, 1, 5, 3, 2]) + r"""
An **LLM** is a model trained on a huge amount of text with one simple job: **guess the next piece of text**. Chat, summaries, code and translation all come from that one skill, applied over and over.

#### Compare
| | Training | Inference |
|---|---|---|
| Parameters | change | fixed |
| Cost | weeks on thousands of chips (for big LLMs) | fractions of a second per answer |
| Who does it | model labs (or you, for small fine-tunes) | your application, every request |

#### Numbers
A model with **8 billion parameters**, each stored in 2 bytes:

$$8\times10^{9}\times2\ \text{bytes}=16\ \text{GB}$$

That's why big models need special hardware just to hold their parameters in memory.

#### 🧠 Remember
- A model learns from examples by reducing its loss; parameters hold what it learned.
- Training changes parameters; inference only uses them.
- An LLM's single skill is guessing the next piece of text.
""")

# ─────────────────────────────────────────────── 2 · Basics
ch(1, "Turning text into numbers", [], {
    "token": "A small piece of text the model reads and writes: a whole word, part of a word, a space or a punctuation mark.",
    "tokenizer": "The program that cuts text into tokens and gives each token an ID number. Every model family has its own.",
    "vector": "A list of numbers, like `[0.2, -1.3, 0.7]`. You can think of it as an arrow or a point in space.",
    "embedding": "A vector that represents a piece of text (or a token) so that similar meanings get similar vectors.",
}, r"""
#### 🪨 Caveman version
> Computers only do math on numbers. So first we chop text into **Lego pieces** (tokens), give each piece a number, and then turn each number into a list of numbers that describes what that piece means.

#### How it really works
""" + flow(["Text\n\"Reset my password\"", "Tokenizer\ncuts into tokens", "Token IDs\n[ 9208, 856, 3636 ]", "Each ID → a vector\n(its embedding)", "Model does math\non the vectors"],
           "From text to something a model can compute with", kinds=[7, 1, 4, 3, 2]) + r"""
- A **tokenizer** has a fixed list of pieces (often 100,000+). Common English words are usually one token; rare words split into several.
- Each token ID is looked up in a table that gives its **embedding**: a **vector** with hundreds or thousands of numbers.
- These numbers start random and are learned during training, so tokens used in similar ways end up with similar vectors.

#### Compare: how text splits
| Text | Typical result |
|---|---|
| "password" | 1 token |
| "unbelievable" | 2–3 tokens |
| "0x80070005" (an error code) | several tokens |
| Arabic words with attached prefixes (والإدارة) | often several tokens per word |

#### Numbers
Rule of thumb for English: **1 token ≈ ¾ of a word**, so 1,000 words ≈ 1,300 tokens. For Arabic, measure with the model's own tokenizer:

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
print(len(enc.encode("أريد إعادة تعيين كلمة المرور")))
```

You pay per token and limits are counted in tokens, so this number drives cost and capacity.

#### 🧠 Remember
- Tokens are sub-word pieces; a tokenizer turns text into token IDs.
- Each token becomes a vector (its embedding) that the model computes with.
- Count tokens with the model's own tokenizer, especially for Arabic.
""")

# ─────────────────────────────────────────────── 3 · Basics
ch(1, "Guessing the next token", ["2"], {
    "logit": "The raw score the model gives each possible next token. Higher = more likely. Can be any number, positive or negative.",
    "softmax": "The formula that turns a list of scores (logits) into probabilities that are all positive and add up to 1.",
    "sampling": "Picking the next token at random, weighted by its probability, like rolling a weighted dice.",
    "temperature": "A setting that makes sampling more careful (low) or more adventurous (high) by dividing the logits before the softmax.",
    "greedy decoding": "Always picking the single most likely token. Same as temperature close to 0.",
    "top-p": "Only sample from the smallest group of top tokens whose probabilities add up to p (for example 0.9).",
    "top-k": "Only sample from the k most likely tokens.",
    "context window": "The maximum number of tokens the model can see at once: your prompt plus the answer it writes.",
    "stop sequence": "A piece of text that makes generation stop as soon as it appears.",
}, r"""
#### 🪨 Caveman version
> The model writes **one Lego piece at a time**. Each time, it gives every possible next piece a score, turns the scores into chances, and rolls a **weighted dice**. Temperature decides how wild the dice is.

#### How it really works
""" + flow(["Prompt tokens", "Model gives every\ntoken a logit", "Softmax turns logits\ninto probabilities", "Pick one token\n(sampling)", "Add it and\nrepeat"],
           "Generation is a loop: one token per step, until a stop sequence or the length limit", kinds=[7, 1, 3, 4, 2]) + r"""
The **softmax** with **temperature** \(T\):

$$p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

where \(z_i\) is the logit of token \(i\). Dividing by a small \(T\) stretches the gaps, so the favorite wins more often.

#### Numbers
Logits for the next token: \(z_{\text{restart}}=2.0,\ z_{\text{reboot}}=1.0,\ z_{\text{banana}}=0.1\)
""" + bars([("T = 1.0 · restart", 0.66, 1, "0.66"), ("T = 1.0 · reboot", 0.24, 1, "0.24"), ("T = 1.0 · banana", 0.10, 1, "0.10"),
            ("T = 0.5 · restart", 0.86, 2, "0.86"), ("T = 0.5 · reboot", 0.12, 2, "0.12"), ("T = 0.5 · banana", 0.02, 2, "0.02")],
           "Lower temperature: the favorite gets more likely. Top-p = 0.9 at T = 1 keeps restart + reboot (0.66 + 0.24 = 0.90) and drops banana", maxv=1) + r"""
#### Compare: the settings
| Setting | Effect | Use it for |
|---|---|---|
| Temperature 0–0.2 | Almost always the top token | Extraction, classification, structured answers |
| Temperature 0.7–1.0 | More variety | Drafting, brainstorming |
| Greedy decoding | Always the top token | Same as temperature ≈ 0 |
| Top-p 0.9 | Drops the unlikely tail | Variety without nonsense |
| Top-k 40 | Keeps the 40 best tokens | Same idea, fixed cutoff |
| Stop sequence | Ends at a given text | Templates, multi-step formats |

**Context window:** the prompt and the answer must fit together, for example 128,000 tokens. A 120,000-token prompt leaves only 8,000 tokens for the answer.

#### 🧠 Remember
- Logits → softmax → probabilities → sampling, one token at a time.
- Low temperature for anything a program will read; higher for creative text.
- Everything (prompt + answer) must fit in the context window.
""")

# ─────────────────────────────────────────────── 4 · Builder
ch(2, "Inside the transformer", ["1"], {
    "transformer": "The model design used by almost all LLMs: a stack of identical blocks, each with an attention step and an MLP step.",
    "transformer layer": "One of those blocks. An 8-billion-parameter model has about 32 of them.",
    "attention": "The step where every token looks at the other tokens and mixes in information from the ones that help it.",
    "attention head": "One independent copy of attention inside a layer. Many heads run side by side, each free to look for different relationships.",
    "causal mask": "A rule that stops a token from looking at tokens that come after it, so the model can't peek at the answer during training.",
    "MLP": "Multi-layer perceptron: the small network in each layer that processes each token on its own after attention.",
}, r"""
#### 🪨 Caveman version
> Every word in a sentence looks at every earlier word and asks: *"who helps me understand what I mean here?"* It gives points to the helpful words and mixes their meaning into its own. Do that about 32 times in a row, and the model understands the sentence well enough to guess what comes next.

#### How it really works
""" + flow(["Token vectors\n+ position info", "Attention\n(tokens talk)", "MLP\n(tokens think)", "× 32 layers", "Logits for the\nnext token"],
           "A decoder-only transformer, the design behind GPT, Llama, Qwen and Claude", kinds=[1, 2, 3, 4, 6]) + r"""
In **attention**, each token makes three vectors: a **query** \(q\) (what am I looking for?), a **key** \(k\) (what do I contain?) and a **value** \(v\) (what do I pass on?). A token's query is compared with every key using a dot product (multiply matching numbers and add them up); high scores mean "useful to me". The scores go through a softmax and are used to mix the values:

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

\(d_k\) is the length of the key vectors. The **causal mask** hides later tokens:
""" + grid(["The", "cat", "sat", "down"], ["The", "cat", "sat", "down"],
           [["1.00", "–", "–", "–"], ["0.30", "0.70", "–", "–"], ["0.10", "0.65", "0.25", "–"], ["0.05", "0.20", "0.60", "0.15"]],
           "Attention weights for one head (each row adds up to 1). Grey cells are masked. \"sat\" looks mostly at \"cat\": who sat?",
           kinds=[[2, 7, 7, 7], [1, 2, 7, 7], [0, 2, 1, 7], [0, 1, 2, 0]]) + r"""
#### Numbers: why divide by \(\sqrt{d_k}\)?
If the parts of \(q\) and \(k\) have variance 1, then \(\operatorname{Var}(q\cdot k)=d_k\): scores get huge as vectors get longer. With \(d_k=64\):

$$\operatorname{softmax}([24,\,8,\,0])\approx[1.00,\,0.00,\,0.00]\qquad\operatorname{softmax}\!\left(\frac{[24,\,8,\,0]}{\sqrt{64}}\right)=[0.84,\,0.11,\,0.04]$$

The first is one-hot, and training barely learns from it; the second keeps the order but stays soft.

#### Numbers: why long prompts are expensive
Every token is scored against every token, so the work per attention head per layer is \(n^{2}\) for \(n\) tokens:
""" + bars([("2,000 tokens", 4, 6, "4 million scores"), ("8,000 tokens", 64, 4, "64 million"), ("32,000 tokens", 1024, 5, "1 billion")],
           "4× longer prompt → 16× more attention work") + r"""
#### 🧠 Remember
- A transformer = many layers of attention (tokens share information) + MLP (tokens process alone).
- Attention compares queries with keys, then mixes values; the causal mask blocks the future.
- Cost grows with the square of the prompt length.
""")

# ─────────────────────────────────────────────── 5 · Builder
ch(2, "Memory, speed and long prompts", ["2"], {
    "GPU": "Graphics processing unit: the chip that runs models fast. Its memory (for example 80 GB) limits what fits.",
    "KV cache": "Saved keys and values of the tokens already processed, so each new token doesn't recompute them. Costs GPU memory per token.",
    "GQA": "Grouped-query attention: several attention heads share one set of keys and values, which shrinks the KV cache.",
    "lost in the middle": "The tendency of LLMs to use facts at the start and end of a long prompt better than facts in the middle.",
}, r"""
#### 🪨 Caveman version
> Writing each new word, the model would have to re-read the whole conversation from scratch. Instead it keeps **notes** on every word it already read (the KV cache). The notes save time but take up **desk space** (GPU memory), and a very long pile of notes makes the middle pages easy to overlook.

#### How it really works
Generating token number 1,001 needs the keys and values of tokens 1–1,000. The **KV cache** keeps them, so each step only computes the new token. Its size:

$$\text{KV per token}=2\times L\times h_{kv}\times d_{\text{head}}\times b$$

(\(L\) layers, \(h_{kv}\) key/value heads, \(d_{\text{head}}\) numbers per head, \(b\) bytes per number; the 2 is for keys and values.)

#### Numbers: Llama 3 8B
\(L=32,\ h_{kv}=8,\ d_{\text{head}}=128,\ b=2\):

$$2\times32\times8\times128\times2=131{,}072\ \text{B}=128\ \text{KiB per token}\qquad32\ \text{users}\times4{,}096\ \text{tokens}\times128\ \text{KiB}=16\ \text{GiB}$$

#### Compare: attention variants and the cache
| | Multi-head | **GQA** | Multi-query |
|---|---|---|---|
| Query heads | 32 | 32 | 32 |
| Key/value heads | 32 | 8 | 1 |
| KV cache size | 100% | **25%** | ~3% |
| Quality | best | almost the same | a bit lower |

#### Lost in the middle
""" + versus("Whole 40-page policy in the prompt", ["≈ 30,000 tokens per question", "slow first word, high cost", "fact on page 20 often missed", "\"the policy doesn't say\""],
             "5 relevant passages, best one last", ["≈ 2,000 tokens", "fast and cheap", "the fact sits right before the question", "\"10 days [hr-7.5]\""],
             "Fewer, better passages beat a giant prompt") + r"""
#### 🧠 Remember
- The KV cache trades GPU memory for speed; memory grows with tokens × users.
- GQA shares keys and values between heads: about 4× smaller cache.
- Long prompts cost more and hide facts in the middle; send less, but better, text.
""")

# ─────────────────────────────────────────────── 6 · Builder
ch(2, "Meaning as geometry", ["3"], {
    "cosine similarity": "How much two vectors point the same way: 1 = same direction (same meaning), 0 = unrelated.",
    "bi-encoder": "A model that turns the question and each document into embeddings **separately**, so document vectors can be computed once and stored.",
    "cross-encoder": "A model that reads the question and one document **together** and outputs a relevance score. More accurate, much slower.",
    "Matryoshka embedding": "An embedding trained so that its first few hundred numbers already work on their own, letting you store shorter vectors.",
}, r"""
#### 🪨 Caveman version
> An embedding turns each sentence into a **dot on a map**. Sentences that mean the same thing land close together, even with different words. To find similar text, you drop the question on the map and grab the nearest dots.

#### How it really works
""" + vectors([("\"reset my password\"", 0.85, 0.45, 1), ("\"I forgot my login\"", 0.7, 0.6, 2), ("\"printer is jammed\"", -0.55, 0.75, 5)],
              "Same meaning → arrows point the same way. Different topic → wide angle", angle_between="cos(reset, forgot) ≈ 0.98 · cos(reset, printer) ≈ −0.15") + r"""
$$\cos(\mathbf a,\mathbf b)=\frac{\mathbf a\cdot\mathbf b}{\lVert\mathbf a\rVert\,\lVert\mathbf b\rVert}$$

\(\lVert\mathbf a\rVert\) is the length of the arrow. If you first scale every vector to length 1 (*normalize* it), cosine similarity is just the dot product, which is faster.

#### Numbers: by hand
\(\mathbf a=[3,4],\ \mathbf b=[4,3]\):

$$\mathbf a\cdot\mathbf b=3\cdot4+4\cdot3=24,\qquad\lVert\mathbf a\rVert=\lVert\mathbf b\rVert=\sqrt{9+16}=5,\qquad\cos=\frac{24}{25}=0.96$$

#### Compare
| | Bi-encoder | Cross-encoder |
|---|---|---|
| Reads | question and document separately | both together |
| Precompute documents? | yes, once | no, runs for each pair |
| Speed over a million documents | milliseconds (with an index) | far too slow |
| How well it judges relevance | good | better |
| Typical job | find 50 possible matches | re-sort those 50 |

#### Numbers: storage for a million embeddings (4 bytes per number)
""" + bars([("3,072 numbers each", 12.3, 5, "12.3 GB"), ("1,024 numbers each", 4.1, 4, "4.1 GB"), ("256 numbers each", 1.0, 6, "1.0 GB")],
           "Matryoshka embeddings let you keep only the first 256 numbers and lose little quality") + r"""
#### 🧠 Remember
- Similar meaning → nearby vectors; compare with cosine similarity.
- Never compare embeddings from two different embedding models; switching means re-embedding everything.
- Bi-encoders find possible matches fast; cross-encoders judge a few precisely.
""")

# ─────────────────────────────────────────────── 7 · Pro
ch(3, "Teaching a model new things", ["4"], {
    "few-shot prompting": "Putting a few worked examples in the prompt so the model copies the pattern.",
    "RAG": "Retrieval-augmented generation: search your documents first, put the best passages in the prompt, and let the LLM answer from them.",
    "tool": "A function in your program that the LLM is allowed to ask for, such as `check_stock(item)`.",
    "tool calling": "Letting the LLM ask your program to run a tool (check stock, open a ticket) and then use the result.",
    "fine-tuning": "Training an existing model a bit more on your own examples so its habits change.",
    "LoRA": "Low-rank adaptation: fine-tuning by learning two small matrices added to the frozen original weights, instead of changing all of them.",
    "quantization": "Storing each parameter with fewer bits (for example 4 instead of 16) to save memory, with a small quality loss.",
    "QLoRA": "LoRA on top of a 4-bit quantized frozen model, so big models can be fine-tuned on one GPU.",
}, r"""
#### 🪨 Caveman version
> You hired a smart worker who knows a lot, but not **your** company.
> - **Prompt** = tell them what to do today (and show a few examples: few-shot).
> - **RAG** = hand them the right binder before they answer.
> - **Tool calling** = give them a phone to call other departments.
> - **Fine-tuning** = send them on a course so their habits change.

#### How it really works
""" + bars([("Prompting / few-shot", 1, 6, "hours"), ("RAG / tool calling", 3, 2, "days to weeks"), ("Fine-tuning with LoRA", 6, 4, "weeks + labeled data"), ("Training from scratch", 10, 5, "months, huge budget")],
           "Relative effort. Climb only as high as your measurements say you need", maxv=10) + r"""
#### Compare: which one for which problem
| Problem | Prompt | RAG | Tools | Fine-tune |
|---|---|---|---|---|
| Doesn't know our policies | ❌ | ✅ | – | ❌ facts go stale, no sources |
| Needs live data (stock, ticket status) | ❌ | ❌ | ✅ | ❌ |
| Wrong output format | ✅ first | – | – | ✅ if prompting fails |
| Must copy our tone at scale | ✅ few-shot | – | – | ✅ |
| A small, cheap model must do one task well | – | – | – | ✅ |

#### How LoRA makes fine-tuning cheap
Keep the big weight matrix \(W\) frozen and learn two thin matrices:

$$W'=W+BA,\qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r\ll d$$

$$\underbrace{4096\times4096}_{\text{full: }16.8\text{M}}\quad\text{vs}\quad\underbrace{4096\times16+16\times4096}_{\text{LoRA, }r=16:\ 131\text{k}\ (0.8\%)}$$

**QLoRA** also applies quantization to the frozen \(W\) (4 bits), so a large model's weights take about a quarter of the memory during fine-tuning.

#### Numbers: the "just fine-tune it on our documents" trap
The leave policy changes from 21 to 25 days on 1 March.
- **RAG:** re-index one document → correct answers within minutes, citing the policy.
- **Fine-tuning:** collect data → train → test → redeploy. Until then the model confidently says 21.

#### 🧠 Remember
- Knowledge → RAG. Live data and actions → tool calling. Habits, format, tone → prompting, then fine-tuning.
- LoRA trains under 1% of the parameters; quantization shrinks memory.
- Prove the choice with measurements, not opinions.
""")

# ─────────────────────────────────────────────── 8 · Pro
ch(3, "Grading a yes/no model", ["5"], {
    "classifier": "A model that puts each input into a category, for example \"run the fix\" or \"don't\".",
    "confusion matrix": "A 2×2 table counting the four outcomes: true positives, false positives, false negatives, true negatives.",
    "false positive": "The model said yes, but the truth was no (a false alarm). Its twin, a *false negative*, is a missed yes.",
    "precision": "Of all the times the model said yes, the share that was right: TP ÷ (TP + FP).",
    "recall": "Of all the real yes cases, the share the model found: TP ÷ (TP + FN).",
    "F1": "One score that balances precision and recall (their harmonic mean).",
    "accuracy": "The share of all predictions that were right. Misleading when one class is rare.",
    "threshold": "The confidence above which the model's answer counts as yes. Moving it trades precision against recall.",
}, r"""
#### 🪨 Caveman version
> You guard the cave and shout **"WOLF!"** when you think one is coming.
> - **Precision:** when you shout, how often is it really a wolf?
> - **Recall:** of all the wolves that came, how many did you shout about?
>
> Shout at every noise → great recall, terrible precision. Shout only when you *see teeth* → great precision, but some wolves get through.

#### How it really works
""" + grid(["Really yes", "Really no"], ["Model said yes", "Model said no"],
           [["TP = 90", "FN = 10"], ["FP = 30", "TN = 870"]],
           "Confusion matrix for 1,000 tickets: 100 really need the fix",
           kinds=[[6, 4], [5, 7]], cell_w=170, label_w=130) + r"""
$$\text{Precision}=\frac{TP}{TP+FP}=\frac{90}{120}=75\%\qquad\text{Recall}=\frac{TP}{TP+FN}=\frac{90}{100}=90\%$$

$$F_1=\frac{2PR}{P+R}=\frac{2\times0.75\times0.90}{1.65}\approx0.82\qquad\text{Accuracy}=\frac{90+870}{1{,}000}=96\%$$

Accuracy looks great, yet 30 laptops got a fix they didn't need. A model that **never** says yes would still score 90% accuracy here. That's why accuracy misleads when one class is rare.

#### Compare: which mistake costs more?
| Situation | Expensive mistake | Optimize |
|---|---|---|
| A program runs a fix on a laptop automatically | a false positive (wrong fix) | **precision** |
| Flagging fraud for a human to review | a false negative (missed fraud) | **recall** |
| Finding documents before answering | missing the right document | **recall** |

#### Numbers: moving the threshold
""" + bars([("Threshold 0.5 · precision", 75, 4, "75%"), ("Threshold 0.5 · recall", 90, 4, "90%"),
            ("Threshold 0.9 · precision", 98, 6, "98%"), ("Threshold 0.9 · recall", 60, 6, "60%")],
           "Raising the threshold: wrong fixes drop from 30 to 1, but 40 tickets go to humans instead of 10", maxv=100) + r"""
#### 🧠 Remember
- Precision = "when I act, am I right?"; recall = "did I catch them all?"
- Choose by the cost of each mistake, then move the threshold to hit the target.
- Accuracy lies when one class is rare.
""")

# ─────────────────────────────────────────────── 9 · Hero
ch(4, "Training that generalizes", ["5"], {
    "training set": "The examples the model learns from.",
    "validation set": "Examples kept aside to check progress during training and choose settings. The model never learns from them.",
    "test set": "Examples kept aside until the very end to report the final, honest score.",
    "epoch": "One full pass over the training set.",
    "overfitting": "When a model memorizes its training examples instead of learning the general pattern, so it does worse on new data.",
    "early stopping": "Stopping training (and keeping the best saved version) when the validation loss stops improving.",
    "regularization": "Techniques that discourage memorizing, such as weight decay or dropout, or using a smaller model.",
}, r"""
#### 🪨 Caveman version
> A student who memorizes last year's exam answers scores 100% on that exam and fails the real one. **Overfitting** is a model doing exactly that. You catch it by testing on questions it has **never seen**.

#### How it really works
Split your examples three ways:
""" + bars([("Training set", 80, 1, "80%: the model learns from these"), ("Validation set", 10, 4, "10%: check progress, pick settings"), ("Test set", 10, 6, "10%: final honest score, used once")],
           "Never tune anything on the test set, or its score stops being honest", maxv=100) + r"""
Watch both losses after every epoch. When the validation loss turns up while the training loss keeps falling, the model has started memorizing:
""" + curves([("Training loss", [1.20, 0.80, 0.55, 0.35, 0.20], 1), ("Validation loss", [1.25, 0.95, 0.88, 0.93, 1.05], 5)],
             ["epoch 1", "epoch 2", "epoch 3", "epoch 4", "epoch 5"], "Best model: epoch 3. Early stopping keeps that version", ymax=1.3, marks=[(2, "best")]) + r"""
#### Compare: fixes for overfitting
| Fix | Why it helps |
|---|---|
| Early stopping | Keep the version from before memorizing started |
| Regularization (weight decay, dropout) | Makes memorizing harder |
| More or more varied data | Less to memorize, more to generalize from |
| Smaller model or lower LoRA rank | Less capacity to memorize |

#### Numbers
| Epoch | Training loss | Validation loss |
|---|---|---|
| 3 | 0.55 | **0.88** ← keep |
| 5 | 0.20 | 1.05 |

Training improved by 64% from epoch 3 to 5, while the model got **19% worse** on unseen data.

#### 🧠 Remember
- Training / validation / test: learn, tune, report, and never mix them.
- Validation loss rising while training loss falls = overfitting.
- Your validation data must look like production data (same languages, same channels).
""")

NOTEBOOK = {
    "intro": """
Start here if you've never studied how these systems work inside. Each chapter adds one idea on top of the previous ones, from the very first idea to the details interviewers like to probe. New words are explained in a box at the top of the chapter where they first appear, and never used before that.
""",
    "chapters": C,
}
