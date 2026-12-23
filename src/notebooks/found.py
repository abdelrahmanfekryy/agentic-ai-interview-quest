import anim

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
""" + anim.training() + r"""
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
""" + anim.tokenization() + r"""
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
""" + anim.generation() + r"""
The **softmax** with **temperature** \(T\):

$$p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

where \(z_i\) is the logit of token \(i\). Dividing by a small \(T\) stretches the gaps, so the favorite wins more often.

#### Numbers
Logits for the next token: \(z_{\text{restart}}=2.0,\ z_{\text{reboot}}=1.0,\ z_{\text{banana}}=0.1\)
""" + anim.temperature() + r"""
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
    "MHA": "Multi-head attention: every attention head has its own queries, keys and values. The original design.",
    "causal mask": "A rule that stops a token from looking at tokens that come after it, so the model can't peek at the answer during training.",
    "positional encoding": "Any way of telling the model where each token sits in the text, because attention alone ignores word order.",
    "RoPE": "Rotary position encoding: turns each query and key by an angle that depends on the token's position. Used by most modern open models.",
    "ALiBi": "Attention with linear biases: subtracts a fixed penalty from the attention score for every token of distance.",
    "YaRN": "A way to run RoPE on texts longer than it was trained on: slow down the slow-turning parts and leave the fast ones alone.",
    "MLP": "Multi-layer perceptron: the small network in each layer that processes each token on its own after attention.",
}, r"""
#### 🪨 Caveman version
> Every word in a sentence looks at every earlier word and asks: *"who helps me understand what I mean here?"* It gives points to the helpful words and mixes their meaning into its own. Do that about 32 times in a row, and the model understands the sentence well enough to guess what comes next.

#### How it really works
""" + anim.transformer() + r"""
#### Attention, step by step
Think of searching for a video. You type a **search** (query), it is matched against every video's **title** (key), and then you watch the **content** (value) of the best matches. In attention, every token does all three:

| | It answers | In a video search |
|---|---|---|
| **Query** \(q\) | What am I looking for? | The words you type |
| **Key** \(k\) | What am I about? | The title of each video |
| **Value** \(v\) | What do I pass on? | The video itself |

**Where do Q, K and V come from?** From the word's own vector \(x\), multiplied by three matrices that the model learned in training:

$$q=x\,W^{Q}\qquad k=x\,W^{K}\qquad v=x\,W^{V}$$
""" + anim.projections() + r"""
**So who decides that "sat" asks "who?"** Nobody writes that question. \(W^{Q}\) starts out random, and training keeps nudging it in whatever direction makes the next-token guesses better. If it helps verbs to find their subject, \(W^{Q}\) ends up making queries that match the keys of nouns. "Who?" is only our label for that.

**Now use them.** Follow one word, "sat", from top to bottom. Each column is a word, and each row is one operation:
""" + anim.attention() + r"""
*Layout inspired by Jay Alammar's [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/).*

Every word does this at the same time, each with its own query. Written for all words at once, the steps above are exactly this formula:

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

- \(QK^{\top}\) = step 2, compare every query with every key (a dot product: multiply matching numbers and add them up)
- \(\sqrt{d_k}\) = step 3, where \(d_k\) is how many numbers a key has
- softmax = step 4, scores become shares
- \(\cdots V\) = steps 5 and 6, mix the values by those shares

**Does "sat" lose its own meaning?** No. In a real model the mix is added on top of the old "sat" vector (more on this in the next chapter), so the word keeps its meaning and gains the new information.

**What about "down", the next word?** "sat" isn't allowed to look at it. The **causal mask** hides later tokens. Here are the shares for every word, and the "sat" row is the one you just computed:
""" + anim.causal_mask() + r"""
#### Many heads at once: multi-head attention (MHA)
Everything so far was **one head**: one question, one set of shares. But a word needs several things at once. "sat" wants to know who sat, what happened, and which cat. One set of shares can't say all of that, so the model runs several heads in parallel:
""" + anim.multi_head() + r"""
*Flow inspired by Jay Alammar's [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/).*

$$\operatorname{MHA}(X)=\operatorname{concat}(\text{head}_1,\dots,\text{head}_h)\,W^{O}\qquad \text{head}_i=\operatorname{Attention}(XW^{Q}_i,\;XW^{K}_i,\;XW^{V}_i)$$

- \(W^{Q}_i, W^{K}_i, W^{V}_i\): each head's own learned matrices. They are what makes its question different.
- concat = step 4 (join), and \(W^{O}\) = step 5 (mix).

**Isn't 32 heads 32× more work?** No, because each head is small. Llama 3 8B splits its 4,096 numbers over 32 heads: \(4096\div32=128\) numbers each. The total is about the same as one big head, but with 32 different questions.

#### Word order: positional encoding
"dog bites man" and "man bites dog" use the same words, but mean opposite things. The attention formula compares queries with keys and never asks **where** a word sits. (The causal mask only hides later words; it doesn't say how far away the earlier ones are.) So the model needs a **positional encoding**. There are several types, and each one fixes a problem of an earlier one.

#### Type 1: add a position signal (sinusoidal, learned)
""" + anim.positions_added() + r"""
#### Type 2: change the score by distance (relative bias, ALiBi)
What matters is usually "2 words back", not "position 4,817". So these work inside attention, on the **distance** between two tokens:
""" + anim.positions_relative() + r"""
#### Type 3: turn queries and keys (RoPE)
RoPE also depends on distance, but it doesn't force far words to fade, and it adds no parameters:
""" + anim.positions() + r"""
In math, \(R(\alpha)\) means "turn by angle \(\alpha\)". With the query at position \(m\), the key at position \(n\), and a turn of \(\theta\) per position:

$$\big(R(m\theta)\,q\big)\cdot\big(R(n\theta)\,k\big)=q\cdot R\big((n-m)\theta\big)\,k$$

Only the distance \(n-m\) is left. Values aren't turned: position decides **who to listen to**, not what is said.

#### Making RoPE work on longer texts (interpolation, YaRN)
""" + anim.positions_longer() + r"""
#### Compare: every type, its problem and the fix
| Type | Idea | Its problem | What fixed it | Used by |
|---|---|---|---|---|
| Position number | Add 1, 2, 3… | Big numbers drown the meaning | Waves between −1 and 1 | nobody |
| Sinusoidal | Add a pattern of fixed waves | Mixed into the meaning; distance is indirect | Work on distance, inside attention | The original transformer (2017) |
| Learned | Add a trained vector per position | Hard limit: no vector past the last row | Rules that work for any position | GPT-2, BERT |
| Relative bias | Learn a score change per distance | All far distances look the same | A rule that keeps counting (ALiBi), or RoPE | T5 |
| ALiBi | Fixed penalty per token of distance | Far words always fade | RoPE has no built-in fading | BLOOM, MPT |
| **RoPE** | Turn queries and keys by position | Fails beyond its training length | Interpolation, YaRN | Llama, Qwen, Mistral |
| RoPE + interpolation | Squeeze all positions into the trained range | Neighbors blur together | YaRN: slow only the slow parts | Early long-context Llama variants |
| RoPE + YaRN | Slow only the slow-turning parts | Still needs some extra training for best quality | (current practice) | DeepSeek-V3, Qwen long-context modes |

**In an interview:** "Absolute encodings hit a length limit, relative ones look at distance, and RoPE gets distance for free by rotating queries and keys. Its weak spot is running past the trained length, which YaRN-style scaling fixes."

#### Numbers: why divide by \(\sqrt{d_k}\)?
If the parts of \(q\) and \(k\) have variance 1, then \(\operatorname{Var}(q\cdot k)=d_k\): scores get huge as vectors get longer. With \(d_k=64\):

$$\operatorname{softmax}([24,\,8,\,0])\approx[1.00,\,0.00,\,0.00]\qquad\operatorname{softmax}\!\left(\frac{[24,\,8,\,0]}{\sqrt{64}}\right)=[0.84,\,0.11,\,0.04]$$

The first gives everything to one word, and training barely learns from it; the second keeps the order but stays soft.

#### Numbers: why long prompts are expensive
Every token is scored against every token, so the work per attention head per layer is \(n^{2}\) for \(n\) tokens:
""" + anim.attention_cost() + r"""
#### 🧠 Remember
- A transformer = many layers of attention (tokens share information) + MLP (tokens process alone).
- Attention compares queries with keys, then mixes values; the causal mask blocks the future.
- Multi-head attention runs many small heads in parallel, joins their results, then mixes them.
- Attention ignores word order by itself; RoPE adds it by turning queries and keys, so scores depend on distance.
- Absolute encodings (sinusoidal, learned) are added to the token; relative ones (ALiBi, RoPE) act inside attention. YaRN stretches RoPE to longer texts.
- Cost grows with the square of the prompt length.
""")

# ─────────────────────────────────────────────── One full layer · Builder
ch(2, "One full transformer layer", ["1"], {
    "residual connection": "A shortcut: the input of a step is added to its output, so the step only has to learn what to change, and nothing gets lost.",
    "LayerNorm": "Rescaling a vector to a standard size before a step, so numbers don't grow or shrink out of control.",
    "RMSNorm": "A simpler, faster LayerNorm: just divide the vector by its typical size. Used by Llama, Qwen and Mistral.",
    "activation function": "A simple rule applied to each number, such as \"negatives become 0\". Without it, stacking layers would add nothing.",
    "ReLU": "The simplest activation function: negative numbers become 0, positive ones stay.",
    "GELU": "A smooth version of ReLU.",
}, r"""
#### 🪨 Caveman version
> A word walks down a **long road**. At each stop, helpers look at it and hand it a **note**: "you are about a cat", "you are in the past". The word never gets replaced; it just **collects notes**. After 32 stops it knows enough for the model to guess the next word.

#### How it really works
Attention is only half of a layer. This is all of it, for one word:
""" + anim.layer() + r"""
*See it live: [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) runs a real GPT-2 in your browser and shows the residual lines, attention and MLP of every layer.*

As formulas, one layer is just two lines:

$$x \leftarrow x+\operatorname{Attention}(\operatorname{Norm}(x))\qquad\quad x \leftarrow x+\operatorname{MLP}(\operatorname{Norm}(x))$$

| Part | What it does | Without it |
|---|---|---|
| **Normalize** | Scales the vector to a standard size | Numbers explode or vanish after many layers |
| **Attention** | Words share information | Every word would be alone |
| **Residual connection** (the +) | Keeps the original and adds the change | Deep models can barely be trained: the learning signal fades on its way back through the layers |
| **MLP** | Processes each word on its own | The model could only mix words, not work with what it found |

#### Numbers: normalizing by hand
RMSNorm divides a vector by its typical size (the root of the average square). For the vector in the animation:

$$x=[1,\,7,\,-5,\,-5]\qquad \sqrt{\tfrac{1+49+25+25}{4}}=5\qquad \tfrac{x}{5}=[0.2,\,1.4,\,-1,\,-1]$$

(Real models then multiply by a few learned numbers.) LayerNorm also subtracts the average first.

#### Inside the MLP
""" + anim.mlp() + r"""
*Idea from 3Blue1Brown's [How might LLMs store facts](https://3blue1brown.substack.com/p/how-might-llms-store-facts-chapter), the best video on this step.*

The same MLP is used for every word, but words don't see each other here. Much of what a model "knows" (Paris → France) seems to be stored in these matrices, and they hold **most of the parameters**.

| Activation function | Rule | Used by |
|---|---|---|
| ReLU | Negatives become 0 | The original transformer |
| GELU | Like ReLU, with a smooth curve | GPT-2, BERT |
| **SwiGLU** | Smooth, plus a learned gate that decides how much passes | Llama, Qwen, Mistral |

#### Compare: normalize before or after?
| | Post-norm (2017) | **Pre-norm** (today) |
|---|---|---|
| Order | attention → add → **normalize** | **normalize** → attention → add |
| Main road | Interrupted by a normalize step in every layer | Clear from start to end |
| Training deep models | Unstable without tricks | Stable |
| Used by | The original transformer, BERT | GPT-2 and later, Llama, Qwen |

**In an interview:** "A layer is two residual blocks. First normalize, attention, add. Then normalize, MLP, add. Attention moves information between tokens, and the MLP processes each token on its own."

#### 🧠 Remember
- One layer = norm → attention → add → norm → MLP → add.
- The residual connection keeps the original vector, so every step only adds a change.
- The MLP expands, applies an activation function, and shrinks. It holds most of the parameters.
- Modern LLMs use pre-norm with RMSNorm and SwiGLU.
""")

# ─────────────────────────────────────────────── The transformer family · Builder
ch(2, "The transformer family", ["1"], {
    "encoder": "A transformer that reads a whole text at once, with every word seeing all the others, and returns one vector per word.",
    "decoder": "A transformer that writes: every word sees only earlier words, and the output is the next word.",
    "LSTM": "An RNN with gates that decide what to keep in its memory and what to erase.",
    "cross-attention": "Attention between two texts: the queries come from the text being written, the keys and values from the text being read.",
    "RNN": "Recurrent neural network: the older design that reads one word at a time and carries a single memory along. The LSTM is an improved version.",
}, r"""
#### 🪨 Caveman version
> Three kinds of workers. The **reader** (encoder) studies the whole page and explains what it means. The **writer** (decoder) writes one word at a time and only sees what is already on the page. The **translator** has both: one part reads the foreign page, the other writes, and keeps **glancing back** at it (cross-attention).

#### How it really works
The three types use the same layers. The main difference is **who is allowed to look at whom**:
""" + anim.family() + r"""
#### Cross-attention: looking at another text
In normal (self-) attention, Q, K and V all come from the same text. In cross-attention they come from two:
""" + anim.cross_attention() + r"""
*Word-by-word loop inspired by [Google's original animation](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/) and Jay Alammar's [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/). Both are worth watching.*

#### Why can GPT translate without an encoder?
Because the input can simply go **in the prompt**. The model reads `Translate to French: The cat sleeps →` and continues the text. Every word it writes can look back at the whole prompt with normal attention, so it doesn't need a second model to read it.

Images work the same way: a small extra model cuts the picture into patches and turns each one into a vector, and those join the prompt like tokens.

| You need | Pick | Why |
|---|---|---|
| Chat, code, writing, any open task | **Decoder-only** | One model for every task |
| Search vectors, sorting many texts fast and cheaply | **Encoder-only** | Sees both sides of every word, small, one pass and done |
| One fixed input → output job, such as speech to text | **Encoder-decoder** | Reads the input fully, then writes |

#### What came before: RNNs
""" + anim.rnn_vs() + r"""
*Traveling memory inspired by Jay Alammar's [Visualizing a Neural Machine Translation Model](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/).*

| | RNN / LSTM | Transformer |
|---|---|---|
| Reads | One word after the other | All words at once |
| Training speed | Slow: each word waits for the last | Fast: the work runs in parallel |
| Far-away words | Pass through one small memory and fade | Direct look-back, any distance |
| Cost of a long text | Grows in step with its length | Attention grows with its **square** |

The last row is the price transformers pay, and why long prompts are expensive. One more catch: transformers read in parallel, but when **writing**, they still produce one token at a time.

**In an interview:** "Encoders see both directions, so they're for understanding. Decoders are causal, so they generate. Encoder-decoders connect the two with cross-attention. LLMs are decoder-only because any task can be written as a prompt."

#### 🧠 Remember
- Encoder = reads both ways. Decoder = writes, looking only backward.
- Cross-attention: Q from the writer, K and V from the reader.
- Transformers replaced RNNs because they train in parallel and link far-away words directly.
""")

# ─────────────────────────────────────────────── From vector to word · Builder
ch(2, "From vector to word, and how it learns", ["1", "2"], {
    "unembedding matrix": "The last matrix of an LLM: one row per known token. Comparing the final vector with each row gives the logits.",
    "start token": "A special token (often written `<BOS>`, beginning of sequence) placed before a text, so the first real word also has something to follow.",
    "backpropagation": "The method that finds, in one pass from the end back to the start, how each parameter should change to lower the loss.",
    "mixture of experts": "MoE for short: a layer with many MLPs (experts), where a router picks only a few of them for each token.",
}, r"""
#### 🪨 Caveman version
> After the long road, the word holds up its collected notes, and **every word in the dictionary** checks: "does that sound like me?" The best match gets said. To learn, the model plays this game on billions of texts with the next word **covered up**, and gets corrected every time.

#### From the final vector to the next token
""" + anim.to_next_token() + r"""
*Try it live: type your own sentence in the [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) and move the temperature to watch the chances change.*

(Real models normalize the final vector one last time before this step.) Some models reuse the embedding table from the very first step as this last matrix (*weight tying*), which saves parameters. Larger models usually keep two separate ones.

#### How it learns: every position is a lesson
""" + anim.every_position() + r"""
*Training loop inspired by Jay Alammar's [How GPT3 Works](https://jalammar.github.io/how-gpt3-works-visualizations-animations/).*

How does the model know **which way** to nudge each parameter? The error is traced backward through all the layers (*backpropagation*), which gives every parameter a direction that would have made the loss smaller. The size and direction of that push is called the *gradient*.

| | Training | Writing an answer |
|---|---|---|
| Are the next words known? | Yes, so all positions run at once | No, one token at a time |
| A 1,000-token text takes | 1 pass | 1,000 passes to write |
| Parameters | Change after every batch of texts | Stay fixed |

#### Extra: mixture of experts (MoE)
""" + anim.moe() + r"""
*Router scores inspired by Maarten Grootendorst's [A Visual Guide to Mixture of Experts](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts).*

| Model | Parameters stored | Used per token |
|---|---|---|
| Llama 3 70B (no experts) | 70 billion | 70 billion |
| Mixtral 8x7B | 47 billion | 13 billion |
| DeepSeek-V3 | 671 billion | 37 billion |

**The price:** an MoE model computes like a small model but needs the memory of a big one. The experts also don't become neat specialists like "math" or "French"; what each one picks up is usually hard to name.

**In an interview:** "MoE replaces the MLP with many experts and a router. You get the capacity of a big model at the compute cost of a small one, but you still have to keep all of it in memory."

#### 🧠 Remember
- Final vector × unembedding matrix = logits, then softmax, then pick.
- Training shifts the text by one and learns from every position in one pass.
- MoE: many experts stored, few used per token. Saves compute, not memory.
""")

# ─────────────────────────────────────────────── 5 · Builder
ch(2, "Memory, speed and long prompts", ["2"], {
    "GPU": "Graphics processing unit: the chip that runs models fast. Its memory (for example 80 GB) limits what fits.",
    "KV cache": "Saved keys and values of the tokens already processed, so each new token doesn't recompute them. Costs GPU memory per token.",
    "MQA": "Multi-query attention: every head has its own queries, but all heads share one single set of keys and values.",
    "GQA": "Grouped-query attention: several attention heads share one set of keys and values, which shrinks the KV cache.",
    "lost in the middle": "The tendency of LLMs to use facts at the start and end of a long prompt better than facts in the middle.",
}, r"""
#### 🪨 Caveman version
> Writing each new word, the model would have to re-read the whole conversation from scratch. Instead it keeps **notes** on every word it already read (the KV cache). The notes save time but take up **desk space** (GPU memory), and a very long pile of notes makes the middle pages easy to overlook.

#### How it really works
The model writes one token at a time. For each one, attention does the same math: the **query** of the last token is compared with the **keys** of all tokens, and the scores mix their **values**. The keys and values of old tokens never change, so there are two ways to run this:
- **Without a cache:** compute every token again, every time.
- **With the KV cache:** save each key and value the first time, and only compute the new token.

Watch the red boxes on top turn into purple boxes below:
""" + anim.kv_cache() + r"""
*Layout inspired by João Lages' [KV Caching Explained](https://medium.com/@joaolages/kv-caching-explained-276520203249).*

**Why is it safe to reuse them?** The causal mask: "cat" can only look back at "The". It never sees "sat" or "down", so nothing that comes later can change its key or value.

**Why aren't queries saved?** A query is only used once, to find its own token's result. Later tokens ask with their own query.

**What about positions?** With RoPE, each key is turned by its token's position before it's saved. New tokens join at the end, so old positions never move and the saved keys stay right. Insert text at the **start**, though, and everything after it has to be computed again.

#### How much work does it save?
With a 1,000-token prompt and a 500-token answer, that's **624,750** tokens computed without the cache and **1,499** with it: about 400× less.

#### The price: memory
Each new token compares its query with every saved key, so the whole cache has to stay in GPU memory while the answer is written. Its size:

$$\text{KV per token}=2\times L\times h_{kv}\times d_{\text{head}}\times b$$

(\(L\) layers, \(h_{kv}\) key/value heads, \(d_{\text{head}}\) numbers per head, \(b\) bytes per number; the 2 is for keys and values.)

#### Numbers: Llama 3 8B
\(L=32,\ h_{kv}=8,\ d_{\text{head}}=128,\ b=2\):

$$2\times32\times8\times128\times2=131{,}072\ \text{B}=128\ \text{KiB per token}\qquad32\ \text{users}\times4{,}096\ \text{tokens}\times128\ \text{KiB}=16\ \text{GiB}$$

#### Sharing the notes: MHA, GQA and MQA
Think of 4 detectives (the heads) reading the same book. Each one has a different question. While reading, they keep notes about every word: a key and a value.
- **MHA:** every detective keeps a private notebook. 4 notebooks to store.
- **GQA:** detectives work in pairs and share a notebook. 2 notebooks.
- **MQA:** all of them share one notebook. 1 notebook.

The questions never change. **Only the number of notebooks does**, and the notebooks are what fills the KV cache:
""" + anim.head_sharing() + r"""
*Layout inspired by Figure 2 of the [GQA paper](https://arxiv.org/abs/2305.13245) and Sebastian Raschka's [GQA page](https://www.sebastianraschka.com/llm-architecture-gallery/gqa/).*

**If two heads read the same notes, don't they give the same answer?** No, because they ask different questions. Two heads, one shared set of keys (example scores):

| Shared keys → | The | cat | sat |
|---|---|---|---|
| Head 1 asks "who?" | 10% | **65%** | 25% |
| Head 2 asks "did what?" | 5% | 15% | **80%** |

What they lose is variety: one shared notebook has to serve every question, so quality drops a little. GQA keeps enough notebooks that you barely notice.

**With real numbers.** The number of notebooks is \(h_{kv}\) in the formula above, so the cache shrinks by exactly that factor. For a model the size of Llama 3 8B (which uses GQA, in teams of 4 heads):

| | MHA | **GQA** | MQA |
|---|---|---|---|
| Who shares keys and values | nobody | small teams of heads | all heads |
| Query heads | 32 | 32 | 32 |
| Key/value heads | 32 | 8 | 1 |
| Cache per token | 512 KiB | **128 KiB** | 16 KiB |
| Cache for 32 users × 4,096 tokens | 64 GiB | **16 GiB** | 2 GiB |
| Quality | best | almost the same | a bit lower |
| Used by | GPT-2, Llama 1 | Llama 3, Mistral 7B | PaLM, Falcon 7B |

**In an interview:** "MHA and MQA are the two ends, and GQA is the dial between them. With 1 group it is MQA; with as many groups as heads it is MHA."

#### Lost in the middle
""" + anim.lost_in_middle() + r"""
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
""" + anim.meaning_map() + r"""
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
""" + anim.matryoshka() + r"""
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
""" + anim.effort_ladder() + r"""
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
""" + anim.confusion() + r"""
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
""" + anim.threshold() + r"""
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
    "weight decay": "Shrinking every parameter by a tiny percentage at each training step.",
    "dropout": "Setting random numbers inside the model to 0 at each training step, so it can't rely on any single one.",
    "regularization": "Techniques that discourage memorizing, such as weight decay or dropout, or using a smaller model.",
}, r"""
#### 🪨 Caveman version
> A student who memorizes last year's exam answers scores 100% on that exam and fails the real one. **Overfitting** is a model doing exactly that. You catch it by testing on questions it has **never seen**.

#### How it really works
Split your examples three ways:
""" + anim.data_split() + r"""
Watch both losses after every epoch. When the validation loss turns up while the training loss keeps falling, the model has started memorizing:
""" + anim.overfitting() + r"""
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
