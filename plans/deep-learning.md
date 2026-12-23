# Plan: deep learning topic

Status: **built** on 2026-12-23. Differences from the plan, because a real run showed something else:

- `transfer-learning`: pretrained on 0–6 and tested on 7–9, with shifted digits. Pretraining on 0–4 alone made 5–9 *worse*
  than starting from scratch; the notebook says so (negative transfer).
- `parameter-sharing`: on centered digits the dense network is as good as the convolutions, so the picture shows shifted ones.
- `mode-collapse`: provoked with a forger that learns 5 times faster. With balanced rates this GAN finds all 8 groups.
- `vae-latent`: shows random draws instead of a walk, because on a walk both decoders look equally good.
- `pooling-shift`: small blocks help only partly; the maximum over the whole picture was added.
- `dropout` and `schedules`: use some wrong labels. On the clean digits there was hardly a difference.

| | Classical ML (the yardstick) | Deep learning (planned) |
|---|---|---|
| Id | `ml` | `dl` |
| Chapters | 22 | 26 |
| Animated scenes | 66 | 76 (65 computed, 11 hand-built) |
| of them "number by number" | 17 | 15 |
| Exam sections | 7 | 8 |
| Questions | 28 | 28 |

Every concept gets the same parts as in the ML notebook: a short intuition, one picture, its formulas, a table that
explains every symbol, and what matters in practice. Every chapter opens with 🪨 and closes with 🧠.

## Exam sections

| | Section | Chapters that prepare for it |
|---|---|---|
| 1 | Networks & backpropagation | 1–6 |
| 2 | Gradients, activations & normalization | 7–11 |
| 3 | Optimizers & learning rates | 2, 12, 13 |
| 4 | Generalization | 6, 14 |
| 5 | Images & transfer learning | 15–17 |
| 6 | Sequences & attention | 18–20 |
| 7 | Generative & self-supervised models | 21–24 |
| 8 | Training in practice | 25, 26 |

## Chapters in learning order

**C** = computed scene (matplotlib → SMIL, a real run with a fixed seed). **#** = computed, "number by number": a few
values and a table with every step. **H** = hand-built scene (`src/anim.py`), for machines and flows.

### 🥚 Zero

**1 · One neuron** · new words: model, feature, label, parameter, weight, bias, neuron, training, loss, vector

| Concept | Scene | What the picture shows |
|---|---|---|
| A neuron is a weighted sum plus a bias | `neuron` H | Three inputs flow in, are multiplied, added and shifted; one number comes out |
| Its weights draw a straight border | `neuron-border` C | Turn the weights and the border turns; change the bias and it slides |

**2 · Walking downhill** · gradient, gradient descent, learning rate, batch, epoch

| Concept | Scene | What the picture shows |
|---|---|---|
| Slope × learning rate | `loss-landscape` C | A path on the loss surface of a two-weight neuron, for a small, a good and a too large step |
| Training one neuron | `neuron-by-hand` # | Prediction, error, slopes, new weights, on four points |
| Batches | `batch-noise` C | Paths for batch sizes 1, 16 and all rows, compared by the number of rows read |

### 🐣 Basics

**3 · Why one layer is not enough** · linear, activation function, ReLU, hidden layer, multilayer perceptron, depth

| Concept | Scene | What the picture shows |
|---|---|---|
| XOR defeats a line | `xor-fold` C | The hidden layer bends the plane until one straight line separates the classes |
| ReLUs add up to any curve | `relu-pieces` C | Each new neuron adds one bend; the fit to a wave gets closer |
| What depth adds | `depth-folds` C | Stacked folds multiply the straight pieces; a wide layer only adds them |

**4 · Outputs and losses** · regression, classifier, sigmoid, logit, softmax, cross-entropy

| Concept | Scene | What the picture shows |
|---|---|---|
| Which output goes with which loss | `cross-entropy` C | Loss and its slope against the share of the true class, next to squared error |
| Softmax with cross-entropy | `cross-entropy-by-hand` # | Scores → shares → loss → slopes, for three classes |

**5 · Backpropagation** · chain rule, computational graph, forward pass, backward pass, backpropagation

| Concept | Scene | What the picture shows |
|---|---|---|
| Slopes multiply along a path, add up where paths meet | `chain-rule` H | Three connected gears: nudge the first, read the effect on the last |
| Forward, then backward | `forward-backward` H | Values run right through a 2-2-1 network and are kept, slopes run back and use them |
| The whole calculation | `backprop-by-hand` # | All nine weights and biases of that network for one example, then after the update |
| Is my gradient right? | `gradient-check` C | Error of the numerical slope against the size of the nudge, on log axes |

**6 · The training loop** · training set, validation set, test set, overfitting, accuracy, tensor

| Concept | Scene | What the picture shows |
|---|---|---|
| Learning a curved border | `border-training` C | Two spirals: the border on the left, both losses on the right |
| Reading digits | `digits-training` C | A network on 1,797 real 8×8 digits: accuracy, and the share given to each class for one hard digit |

Also here: the shapes of a layer as a table, and the five lines of a PyTorch loop, each one explained.

### 🛠️ Builder

**7 · Activation functions** · tanh, GELU, dead neuron, saturation

| Concept | Scene | What the picture shows |
|---|---|---|
| Shape and slope | `activation-slopes` C | Sigmoid, tanh, ReLU and GELU with their slopes; flat ends stop learning |
| Neurons that die | `dead-relu` C | Share of silent neurons during training at two learning rates |

**8 · Gradients that vanish or explode** · vanishing gradient, exploding gradient, gradient clipping

| Concept | Scene | What the picture shows |
|---|---|---|
| A product of many factors | `vanishing-gradients` C | Gradient size per layer in a 20-layer network, for sigmoid and ReLU |
| The same as plain numbers | `product-by-hand` # | 0.25 and 1.5 multiplied layer by layer |
| Clipping | `gradient-clipping` C | A cliff in the loss: one path is thrown away, the clipped one stays |

**9 · A good start** · initialization, standard deviation, Xavier initialization, He initialization

| Concept | Scene | What the picture shows |
|---|---|---|
| Equal weights stay equal | `symmetry` C | All hidden neurons learn the same feature from a constant start |
| Keep the spread constant | `init-spread` C | Histogram of the activations in 10 layers: too small, too large, He |
| Where 2/n comes from | `init-by-hand` # | The variance of a sum, one factor after the other |

**10 · Normalization** · batch normalization, layer normalization, running average

| Concept | Scene | What the picture shows |
|---|---|---|
| Batch norm | `batch-norm` C | Loss curves with and without it, at three learning rates |
| The calculation | `batch-norm-by-hand` # | Mean, spread, scale and shift for one small batch |
| Training is not inference | `batch-norm-modes` C | Error of the batch statistics for batch sizes 2 to 256, against the running average |
| Batch, layer or RMS norm | `norm-axes` H | The same block of numbers; what is averaged lights up |

**11 · Shortcuts** · residual connection, skip connection

| Concept | Scene | What the picture shows |
|---|---|---|
| Learn only the change | `residual-block` H | The input travels around the block and is added again |
| Why very deep networks train | `residual-depth` C | Training loss for 4 to 40 layers, plain and with shortcuts |

**12 · Better steps** · momentum, RMSProp, Adam, weight decay, AdamW

| Concept | Scene | What the picture shows |
|---|---|---|
| Momentum | `momentum` C | A narrow valley: zigzag without, smooth path with it |
| One step size per weight | `optimizer-race` C | SGD, momentum, RMSProp and Adam on the same surface |
| Adam in numbers | `adam-by-hand` # | Both averages, their correction and the step, for five steps |
| Adam or AdamW | `adamw` C | Shrinking of weights with small and large gradients under both |

**13 · The learning rate over time** · learning rate schedule, warmup, cosine decay

| Concept | Scene | What the picture shows |
|---|---|---|
| Finding a value | `learning-rate-finder` C | Loss while the rate grows: flat, falling, exploding |
| Schedules | `schedules` C | Constant, step and warmup + cosine, with the losses they lead to |
| Batch size and learning rate | `batch-size-scaling` C | Larger batches with the same and with a scaled rate |

**14 · Learning, not memorizing** · regularization, dropout, data augmentation, early stopping, label smoothing, double descent

| Concept | Scene | What the picture shows |
|---|---|---|
| Weight decay and early stopping | `weight-decay` C | The border calms down as the penalty grows |
| Dropout | `dropout` C | Random neurons switched off; the gap between the two losses shrinks |
| Why the rest is scaled up | `dropout-by-hand` # | The average over all masks equals the full layer |
| Augmentation | `augmentation` C | Shifted digits as extra examples, and the accuracy on shifted test digits |
| Bigger can be better again | `double-descent` C | Test error against width: down, up at the point of perfect memory, down |

### 🚀 Pro

**15 · Looking through a small window** · pixel, kernel, convolution, feature map, channel, stride, padding, pooling

| Concept | Scene | What the picture shows |
|---|---|---|
| Convolution | `convolution-by-hand` # | A 3×3 window slides over a 5×5 image; the nine products and their sum |
| What kernels find | `edge-kernels` C | One digit with a vertical, a horizontal and a blur kernel |
| Stride and padding | `stride-padding` H | The same image with three settings, and the size formula |
| Pooling and shifts | `pooling-shift` C | Move the digit by a pixel: how much the output changes before and after pooling |

**16 · Convolutional networks** · convolutional neural network, receptive field, parameter sharing

| Concept | Scene | What the picture shows |
|---|---|---|
| Fewer parameters | `parameter-sharing` C | Dense against convolution: parameters, and accuracy with few training images |
| Receptive field | `receptive-field` H | One output pixel traced back through three layers |
| What a trained network sees | `feature-maps` C | The learned kernels and their maps while a small network trains on the digits |

Also here: a table from LeNet to ResNet, ConvNeXt and vision transformers, with the one idea of each.

**17 · Standing on the shoulders of others** · pretraining, transfer learning, fine-tuning, frozen layer

| Concept | Scene | What the picture shows |
|---|---|---|
| Transfer learning | `transfer-learning` C | Pretrain on digits 0–4, learn 5–9 from few examples: from scratch, frozen, fine-tuned |
| Forgetting | `forgetting` C | Accuracy on the old digits falls while the new ones are learned; a smaller rate slows it |

**18 · Words as vectors** · token, one-hot vector, embedding, cosine similarity

| Concept | Scene | What the picture shows |
|---|---|---|
| An embedding is a table lookup | `embedding-lookup` H | One-hot × matrix = one row |
| Learning from neighbors | `embedding-training` C | Words of a small made-up text move until similar ones stand together |

**19 · Networks with a memory** · sequence, recurrent neural network, hidden state, unrolling, LSTM, gate, cell state

| Concept | Scene | What the picture shows |
|---|---|---|
| Reading step by step | `rnn-by-hand` # | One hidden number through four inputs |
| Why it forgets | `rnn-memory` C | Influence of the first input after 1 to 40 steps, plain RNN against LSTM |
| Gates | `lstm-gates` H | The cell state as a conveyor belt with three valves |
| The proof | `recall-task` C | Accuracy at remembering the first symbol, for growing distance |

**20 · Attention** · encoder, decoder, attention, query, key, value, self-attention, transformer

| Concept | Scene | What the picture shows |
|---|---|---|
| The bottleneck | `bottleneck` H | A whole sentence squeezed into one vector, then a direct look at every word |
| The calculation | `attention-by-hand` # | Scores, shares and the weighted mean for three words |
| Learned alignment | `attention-map` C | A model that learns to reverse a sequence: the diagonal appears |

A short last part says what a transformer block adds. Heads, masks, RoPE and KV cache stay in the foundations notebook.

### 🦸 Hero

**21 · Squeeze and rebuild** · autoencoder, latent space, variational autoencoder, KL divergence

| Concept | Scene | What the picture shows |
|---|---|---|
| Autoencoder | `autoencoder` C | Digits through two numbers and back, while the map of the digits forms |
| Variational autoencoder | `vae-latent` C | Gaps in the map close; new digits come from walking through it |
| Its loss | `vae-by-hand` # | Rebuild error + KL for one example, with the reparameterization trick |

**22 · Forger and detective** · generative adversarial network, generator, discriminator, mode collapse

| Concept | Scene | What the picture shows |
|---|---|---|
| The game | `gan-training` C | Generated points move onto the real ones; the detective's background color fades to 50% |
| Mode collapse | `mode-collapse` C | Eight groups of real points, and a forger that only copies a few |

**23 · From noise to picture** · diffusion model, noise schedule, denoising, guidance

| Concept | Scene | What the picture shows |
|---|---|---|
| Adding noise | `diffusion-forward` C | A two-dimensional shape dissolves; signal and noise shares over time |
| Jump to any step | `diffusion-by-hand` # | One point, three time steps, the noise and the target |
| Walking back | `diffusion-reverse` C | A small trained network turns noise into the shape |

**24 · Learning without labels** · self-supervised learning, contrastive learning, positive pair, zero-shot classification

| Concept | Scene | What the picture shows |
|---|---|---|
| Pull together, push apart | `contrastive` C | Two views of each digit meet, all others make room |
| The loss as a table | `contrastive-by-hand` # | A 3×3 table of similarities; the diagonal should win (the idea behind CLIP) |

**25 · Fast enough, small enough** · GPU, mixed precision, loss scaling, gradient accumulation, gradient checkpointing, data parallelism, distillation

| Concept | Scene | What the picture shows |
|---|---|---|
| Number formats | `mixed-precision` C | Small gradients become 0 in FP16; loss scaling saves them; bfloat16 does not need it |
| Where the memory goes | `memory-by-hand` # | Weights, gradients, Adam and activations for one model, then with each trick |
| Many GPUs | `data-parallel` H | Each GPU reads its part, then all share the average gradient |
| Distillation | `distillation` C | A small network taught by labels only, or by the shares of a large one |

**26 · When it doesn't learn** · learning curve, baseline

| Concept | Scene | What the picture shows |
|---|---|---|
| Reading the curves | `curve-gallery` C | Six real runs with one mistake each: symptom first, cause second |
| Overfit one batch first | `one-batch` C | A correct model reaches zero loss, one with a hidden bug gets stuck |

Closing part: a debugging checklist, a table "which network for which data" (with gradient boosting as the honest answer
for most tables), a table of where the formulas come from, and how to answer in an interview.

## Derivations written out

As in the ML notebook, step by step, with every symbol explained:

1. Slope of softmax + cross-entropy = share − truth (ch. 4)
2. The four backpropagation equations, first for one weight, then as matrices (ch. 5)
3. Xavier and He variance (ch. 9)
4. The slope through a batch norm layer: why the mean direction disappears (ch. 10)
5. Why momentum gives steps up to 1 / (1 − β) times as long, and Adam's correction 1 / (1 − βᵗ) (ch. 12)
6. The factor 1 / (1 − p) of dropout (ch. 14)
7. Output size and receptive field of stacked convolutions (ch. 15, 16)
8. The product of factors in an RNN, and the sum in the LSTM cell state (ch. 19)
9. KL of two bell curves, and the VAE bound (ch. 21)
10. The best possible discriminator (ch. 22)
11. The jump to any noise level in one step (ch. 23)

## Questions (28)

| Section | Questions |
|---|---|
| 1 | single: a deep network without activation functions · match: output layer and loss for each task · single: read a small computational graph, find the slope · multi: what the backward pass needs from the forward pass |
| 2 | single: first layers don't learn in a 30-layer sigmoid network · match: symptom → fix · single: batch norm model gets worse when served one request at a time · yes/no: residual connections and initialization |
| 3 | single: loss turns to NaN after 200 steps · multi: batch size grows from 32 to 512, what to change · single: Adam with L2 penalty against AdamW · match: optimizer → what it adds |
| 4 | yes/no: dropout, label smoothing, early stopping · single: which augmentation breaks the labels (flipped digits and signs) · single: validation loss is lower than training loss, why that can be fine |
| 5 | single: output size and number of parameters of a layer · multi: 800 labeled images, how to start · single: why a kernel finds a cat anywhere |
| 6 | match: RNN, LSTM, attention, transformer → property · single: why attention beat the single summary vector · single: which part of training a transformer can run in parallel |
| 7 | match: VAE, GAN, diffusion, contrastive → strength and weakness · single: a GAN produces the same three faces · yes/no: diffusion models |
| 8 | single: out of memory, keep the effective batch size · multi: loss stuck at ln(10) on ten classes · open: "Your training loss doesn't go down. What do you do?" · open: "Deep learning or gradient boosting for this problem?" |

Two of them are open questions; the other formats are mixed as in `ml`. Each question gets a worked example whose numbers are calculated
or whose code is run. The right option will not usually be the longest.

## Left out on purpose

| Left out | Why |
|---|---|
| Heads, masks, positions, KV cache, LoRA, decoding | The foundations notebook teaches them in depth |
| Serving, vLLM, quantization for inference | Production notebook |
| Reinforcement learning, RLHF | Needs its own topic |
| Graph networks, object detection, segmentation, speech | Rare in agent interviews; named in the closing table |
| Normalizing flows, score matching theory, ELBO variants | Too far from the job |
| Full comparison on ImageNet-size data | Can't be computed honestly here; cited, not simulated |

## How it will be built

| File | What |
|---|---|
| `src/exams/e10_dl.py`, `src/examples/dl.py` | Questions and worked examples |
| `src/notebooks/dl.py` | The notebook |
| `src/anim_dl.py` | Places the computed scenes, and holds the 11 hand-built ones |
| `src/computed/dl/nets.py` | Small NumPy library: layers, losses, optimizers. Its gradients are tested against numerical ones |
| `src/computed/dl/*.py`, `stories.py` | 65 computed scenes, grouped by part, and their captions |

- **NumPy only, no PyTorch**, for the computed scenes. The data are toy sets and the 8×8 digits that ship with scikit-learn. A 64-64-10
  network needs 0.15 s for 3,000 steps here, so drawing stays quick and needs no new package. Text code samples use PyTorch.
- **Honest captions.** Small networks don't show every effect of large ones. If an effect does not appear in a real run
  (most at risk: `double-descent`, `batch-size-scaling`, `mode-collapse`, `forgetting`), the scene changes, not the result.
- **Shared code.** `plot()` in `src/anim_ml.py` and `sheet()` in `src/computed/ml/byhand.py` are tied to `ml`. Both move to a
  shared place, without changing any ML scene.
- **Words.** New terms become jargon in *all* notebooks. Checked against the other nine notebooks: 22 of the 127 new words
  already appear there without a definition. The ordinary ones (weight, batch, linear, depth, pixel, channel, sequence, gate,
  query, key, value, guidance) go into `"everyday"`. The technical ones (ReLU, GELU, dropout, weight decay, tensor, LSTM,
  backpropagation, cross-entropy, KL divergence, recurrent neural network) are looked at one by one where they are used. New `ALIASES`: CNN, RNN, LSTM, GAN, VAE, MLP and similar.
- **Size.** Each scene below 500 KB, as the rules ask. The ML scenes take 6.4 MB; expect a little more than that again.

Order of work: `nets.py` with its tests → chapters 1–6 → 7–14 → 15–20 → 21–26 → questions and examples → README → check every scene
in the browser. The build must pass after each part.

## Visuals to learn from

Ideas only; everything is drawn new. All links opened on 2026-12-23.

| Source | Idea to borrow |
|---|---|
| [TensorFlow Playground](https://playground.tensorflow.org/) | Border and neurons side by side (ch. 3, 6) |
| [Neural Networks, Manifolds, and Topology](https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/) | Layers that bend space (`xor-fold`) |
| [Neural Networks and Deep Learning, ch. 4](http://neuralnetworksanddeeplearning.com/chap4.html) | Building a curve from neurons (`relu-pieces`) |
| [Calculus on Computational Graphs](https://colah.github.io/posts/2015-08-Backprop/), [Backprop Explainer](https://bytes.usc.edu/~saty/tools/backprop-explainer) | Values forward, slopes back (ch. 5) |
| [Initializing neural networks](https://www.deeplearning.ai/ai-notes/initialization/index.html) | Spread of the activations per layer (`init-spread`) |
| [Why Momentum Really Works](https://distill.pub/2017/momentum/) | Paths in a narrow valley (ch. 12) |
| [Double Descent](https://mlu-explain.github.io/double-descent/) | The second fall of the error (`double-descent`) |
| [Convolution arithmetic](https://github.com/vdumoulin/conv_arithmetic), [Image Kernels](https://setosa.io/ev/image-kernels/), [CNN Explainer](https://poloclub.github.io/cnn-explainer/) | Sliding window, kernels, maps (ch. 15, 16) |
| [Computing Receptive Fields](https://distill.pub/2019/computing-receptive-fields/) | Tracing one output back (`receptive-field`) |
| [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) | The cell state as a belt (`lstm-gates`) |
| [Visualizing seq2seq with attention](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/) | Bottleneck and alignment (ch. 20) |
| [VAE Explainer](https://xnought.github.io/vae-explainer/), [GAN Lab](https://poloclub.github.io/ganlab/), [Diffusion Explorer](https://alechelbling.com/Diffusion-Explorer/) | Two-dimensional toys (ch. 21–23) |
| [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) | Order of the debugging checklist (ch. 26) |
