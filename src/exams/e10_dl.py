from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "dl", "short": "DL", "name": "Deep learning", "icon": "🧬",
    "blurb": "What happens inside neural networks, and why training fails: backpropagation, activations and normalization, optimizers and learning rates, regularization, CNNs and transfer learning, RNNs and attention, VAEs, GANs and diffusion, and the memory and debugging questions of everyday work.",
    "note": "The notebook trains small networks for real and explains every formula symbol by symbol.",
    "sections": [
        ("1", "Networks & backpropagation"),
        ("2", "Gradients, activations & normalization"),
        ("3", "Optimizers & learning rates"),
        ("4", "Generalization"),
        ("5", "Images & transfer learning"),
        ("6", "Sequences & attention"),
        ("7", "Generative & self-supervised models"),
        ("8", "Training in practice"),
    ],
}

QUESTIONS = [
    # 1 ─ Networks & backpropagation
    single("1", "Somebody builds a network with 20 linear layers and forgets the activation functions. What can this network learn?",
        ["*Exactly what a single linear layer can learn.",
         "Curved borders, but only with far more training data.",
         "The same as with ReLU, only more slowly.",
         "Nothing at all, because its gradients are always 0."],
        r"""
Two linear layers in a row are again one linear layer:

$$W_2(W_1x+b_1)+b_2=(W_2W_1)\,x+(W_2b_1+b_2)$$

where \(W_1,W_2\) are the weights, \(b_1,b_2\) the biases and \(x\) the input. This works for 20 layers as well. The border stays **straight**, whatever the depth.

**Why the others are wrong:** more data can't bend a straight line. The gradients aren't 0 either: the network does learn, but only the best linear solution, with many useless parameters.
"""),

    match("1", "Match each task to the usual output layer and loss.",
        [("Predict the price of a house", "1 neuron, no activation, squared error"),
         ("Is this payment fraud: yes or no?", "1 neuron, sigmoid, binary cross-entropy"),
         ("Which one of 10 digits is it?", "10 neurons, softmax, cross-entropy"),
         ("Which of 10 topics does an article touch (any number)?", "10 neurons, a sigmoid for each, binary cross-entropy")],
        r"""
The key difference is between **one of** and **any of**:

- **Softmax** makes the classes compete: the shares add up to 1. Right for "which one?".
- **A sigmoid per class** answers independent yes/no questions. An article may be about politics *and* sports.

For numbers, an activation at the end would only limit the range. In PyTorch, `CrossEntropyLoss` and `BCEWithLogitsLoss` expect the raw scores (logits) and apply softmax or sigmoid themselves.
""", extra=["10 neurons, softmax, squared error"]),

    single("1", "A small computational graph: \\(a=x\\cdot y\\), \\(b=a+x\\), \\(L=b^2\\). With \\(x=2\\) and \\(y=3\\), what is \\(\\partial L/\\partial x\\)?",
        ["*64", "48", "16", "32"],
        r"""
**Forward:** \(a=6\), \(b=6+2=8\), \(L=64\).

**Backward:** \(\partial L/\partial b=2b=16\). Now \(x\) reaches \(b\) on **two** paths:

- through \(a\): \(16\cdot1\cdot y=16\cdot3=48\)
- directly: \(16\cdot1=16\)

Slopes multiply along a path and **add up** where paths meet: \(48+16=64\).

**The usual mistake** is 48: it forgets the direct path. 16 is the slope for \(b\) (or for the direct path alone). 32 is \(\partial L/\partial y=16\cdot x\). That \(L\) is also 64 is a coincidence.
"""),

    multi("1", "Training needs far more memory than using the finished network. Which TWO things must be kept from the forward pass for backpropagation?",
        ["*The inputs of each layer, because the slope of a weight is blame × input.",
         "*The weighted sums (or where ReLU was active), for the slope of the activation function.",
         "The gradients of the step before, because the chain rule builds on them from step to step.",
         "A second copy of all weights, because the backward pass uses its own set."],
        r"""
Backpropagation uses \(\delta^{(l)}=(W^{(l+1)})^\top\delta^{(l+1)}\odot\sigma'(z^{(l)})\) and \(\partial L/\partial W^{(l)}=\delta^{(l)}(h^{(l-1)})^\top\). Here \(l\) is the layer, \(\delta\) the slope that comes back, \(W\) the weights, \(z\) the weighted sums, \(\sigma'\) the slope of the activation function and \(h\) the layer outputs.

So it needs \(h^{(l-1)}\) and \(z^{(l)}\) of **every** layer and every example in the batch. That's why the memory grows with the batch size.

**Not needed:** gradients of the last step (momentum keeps an average, but that's the optimizer, not backpropagation), or a second set of weights: the way back uses the same \(W\), only transposed.

**Good to add in an interview:** gradient checkpointing stores only some of these results and computes the rest again.
"""),

    # 2 ─ Gradients, activations & normalization
    single("2", "In a 30-layer network with sigmoid activations, the last layers learn, but the weights of the first layers hardly move. What helps most?",
        ["*ReLU or GELU, better starting weights, residual connections.",
         "Gradient clipping with a limit of 1, so that all layers get equal steps.",
         "A learning rate 100 times larger, so that the first layers move as well.",
         "Ten more layers, so that the network has more room to learn."],
        r"""
This is the **vanishing gradient**. The slope of a sigmoid is at most 0.25. After 29 layers at most \(0.25^{29}\approx3\cdot10^{-18}\) is left (with weights around 1).

- **ReLU / GELU:** slope about 1 where the neuron is active.
- **He initialization:** keeps the size of the signal the same from layer to layer.
- **Residual connections:** the slope gets a road with factor 1.

**Why the others are wrong:** clipping only *shortens* gradients, so it helps against exploding ones. With a rate 100 times larger the last layers explode long before the first ones move. More layers make the product even smaller.
"""),

    match("2", "Match each symptom to the fix that addresses its cause.",
        [("The gradient length suddenly jumps from 1 to 500, then the loss is NaN", "Gradient clipping"),
         ("The gradients get smaller with every layer toward the input", "Residual connections"),
         ("Two thirds of the ReLU neurons give 0 for every example", "Smaller learning rate, or warmup"),
         ("All neurons of a hidden layer have the same weights", "Random initialization"),
         ("Batch norm is unstable with 2 images per GPU", "Group norm or layer norm")],
        r"""
- **Sudden jump:** an exploding gradient. Clipping keeps the direction and limits the length.
- **Shrinking toward the input:** vanishing gradients. The shortcut adds a path with slope 1.
- **Silent neurons:** large steps pushed them to where no example reaches them. Leaky ReLU also helps.
- **Equal weights:** equal neurons get equal slopes and stay equal. Only a random start breaks the symmetry.
- **Tiny batches:** mean and variance of 2 examples are mostly noise. Layer norm and group norm don't use the batch at all.
""", extra=["A larger batch norm momentum"]),

    single("2", "An image classifier with batch norm reaches 96% in testing with batches of 256. In production it gets one image at a time, and the results are poor. What's the most likely cause?",
        ["*It still runs in training mode and normalizes each image with itself.",
         "Batch norm can't be used in production and has to be removed before the launch.",
         "It was trained with batches that are too large for single images.",
         "The learning rate was too high for the running averages to settle."],
        r"""
In **training mode**, batch norm uses mean and variance of the current batch. With batches of 256 this works, even in a test. With a single request, the statistics come from this one image alone. For a dense layer it's extreme: a number minus itself is always 0.

**The fix** is one line: `model.eval()`. Then the **running averages** collected during training are used, and the result no longer depends on the other examples in the batch.

**Why the others are wrong:** batch norm is fine in production. The batch size of the training doesn't matter once the running averages are used. Bad running averages would have hurt the test with `eval()` as well.
"""),

    yesno("2", "Answer Yes or No for each statement about residual connections and initialization.",
        [("In y = x + F(x), the gradient for x contains a term that doesn't pass through the layers of F.", True),
         ("A plain 56-layer network that is worse than a 20-layer one on the training data is overfitting.", False),
         ("All biases may start at 0, as long as the weights are random.", True),
         ("He initialization uses the variance 2/n, because ReLU erases about half of the squared signal.", True)],
        r"""
- **Extra term: Yes.** \(\partial y/\partial x=1+F'(x)\), where \(F'\) is the slope of the layers. The 1 is the direct road.
- **Overfitting: No.** Overfitting means *good* on training data and bad on new data. Worse on the training data means it is harder to **optimize**. This observation led to ResNet.
- **Biases at 0: Yes.** Random weights already make the neurons different.
- **2/n: Yes.** \(n\) is the number of inputs. ReLU sets the negative half to 0, so the factor 2 makes up for it. For tanh, 1/n is right.
"""),

    # 3 ─ Optimizers & learning rates
    single("3", "Your loss falls nicely for 200 steps, then jumps up and becomes NaN. The data is clean. What do you try first?",
        ["*Lower the learning rate, and log the gradient length to confirm it.",
         "Train longer, because the loss usually recovers from such jumps on its own.",
         "Add dropout, because the network has started to overfit.",
         "Use a larger network, because this one has reached its limit."],
        r"""
Falling first and exploding later is typical for a learning rate that is **slightly too large**: the network walks into a steep region, one step is thrown far away, and the numbers overflow.

**A good order:** look at the gradient length (it spikes *before* the loss does) → divide the rate by 3 to 10 → add warmup and clipping. With FP16, also check for overflow and use bfloat16 or loss scaling. Finally look for \(\log 0\) or a division by 0 in your own loss.

**Why the others are wrong:** once a weight is NaN, every later result is NaN, so waiting never helps. Overfitting shows in the *validation* loss and doesn't create NaN. A network that is too small stops improving, it doesn't explode.
"""),

    multi("3", "You move from one GPU with batch size 32 to a larger machine with batch size 512, and train with SGD for the same number of epochs. Which TWO changes make sense?",
        ["*Raise the learning rate, up to 16 times as a first guess, and test it.",
         "*Add warmup, so that the first steps are small.",
         "Lower the learning rate by 16 times, because each gradient is more exact.",
         "Leave everything unchanged, because the number of epochs is the same."],
        r"""
The same epochs with 16 times larger batches mean **16 times fewer steps**. If each step stays as long as before, the network gets much less far.

The **linear scaling rule** makes up for it: \(\eta_{\text{new}}=\eta\cdot512/32=16\eta\), where \(\eta\) is the learning rate. It's a first guess with a limit: beyond some batch size it breaks. **Warmup** protects the first steps, when the weights are random and gradients are large. For Adam, the square root (factor 4) is a common choice.

**Why the others are wrong:** a more exact gradient allows *longer* steps, not shorter ones. And "same epochs" isn't "same training": what counts is the number of steps and their length.
"""),

    single("3", "Why is AdamW preferred over Adam with an L2 penalty in the loss?",
        ["*Adam would divide the penalty by the gradient size, so some weights hardly shrink.",
         "AdamW needs less memory, because it stores only one average per weight instead of two.",
         "AdamW finds the learning rate by itself, so no schedule is needed.",
         "An L2 penalty can't be combined with momentum and is ignored by Adam."],
        r"""
With the penalty in the loss, its slope \(\lambda\theta\) becomes part of the gradient (\(\lambda\) is the strength, \(\theta\) the weight). Adam then divides everything by \(\sqrt{\hat v}\), the typical size of the gradient of this weight. Weights with **large** gradients get almost **no** decay.

AdamW shrinks each weight directly: \(\theta\leftarrow\theta-\eta\lambda\theta\), with the learning rate \(\eta\). All weights lose the same percentage.

For plain SGD both versions are the same. That's why the difference was overlooked for years.

**Why the others are wrong:** both store two averages per weight, both need a learning rate and gain from a schedule, and Adam doesn't ignore the penalty, it distorts it.
""", links=[("Decoupled Weight Decay Regularization", "https://arxiv.org/abs/1711.05101")]),

    match("3", "Match each optimizer to what it does with the gradients.",
        [("SGD", "Follows the gradient of the current batch only"),
         ("SGD with momentum", "Adds a fading sum of earlier gradients"),
         ("RMSProp", "Divides by the typical gradient size of each weight"),
         ("Adam", "Averages direction and size, and corrects both for their start at 0"),
         ("AdamW", "Like Adam, but shrinks the weights separately")],
        r"""
Read it as a family tree. **Momentum** smooths the *direction*: zigzag cancels out. **RMSProp** adjusts the *size* of the step for each weight. **Adam** = both, plus the correction \(1/(1-\beta^t)\), where \(\beta\) is the forgetting factor and \(t\) the step. **AdamW** = Adam with proper weight decay.

**In practice:** AdamW is the default for transformers. SGD with momentum is still strong for CNNs, if you tune the learning rate.
""", extra=["Computes the exact curvature of the loss"]),

    # 4 ─ Generalization
    yesno("4", "Answer Yes or No for each statement about regularization.",
        [("With p = 0.2, dropout multiplies the remaining outputs by 1.25 during training.", True),
         ("Dropout stays active when the finished model answers requests.", False),
         ("With label smoothing, even a perfect network can't reach a loss of 0.", True),
         ("Early stopping should look at the loss on the test set.", False)],
        r"""
- **Factor 1.25: Yes.** \(1/(1-p)=1/0.8=1.25\). It keeps the average size the same, so nothing has to change later.
- **Active later: No.** `model.eval()` switches it off. Otherwise the same request would get different answers.
- **Loss of 0: Yes.** The target is something like 91% instead of 100%, so the smallest possible loss is above 0. Don't compare it with a loss without smoothing.
- **Test set: No.** Stopping is a decision, so it needs the **validation** set. If you use the test set for it, your final score is too good.
"""),

    single("4", "You train a network on photos of road signs. Which augmentation is most likely to do harm?",
        ["*Mirroring the image from left to right.",
         "Making the image a little darker or brighter.",
         "Cutting off a narrow strip at the border.",
         "Turning the image by up to 5 degrees."],
        r"""
The rule: an augmentation must **keep the label right**. A mirrored "turn left" sign *is* a "turn right" sign, but its label still says "left". You'd be teaching wrong answers. Speed limits become unreadable.

Light, small crops and small turns happen in real life, and a person would still give the same label.

**The same trap elsewhere:** turning digits by 180° (6 ↔ 9), mirroring X-rays (the heart is on the left), mirroring any image with text. For cats and dogs, mirroring is fine.
"""),

    single("4", "During the first epochs, the validation loss is lower than the training loss. The code is correct. What explains it?",
        ["*Dropout and augmentation make the training examples harder.",
         "The network is overfitting to the validation set.",
         "The learning rate is too small for the training set.",
         "The validation set must contain copies of some of the training images."],
        r"""
Dropout and augmentation are active **only during training**. The network has to solve hard examples with half of its neurons there, and easy ones with all neurons in validation.

A second reason is **timing**: the training loss is averaged over the epoch, while the network was still worse. The validation loss is measured at the end.

**How to check:** compute the loss on the *training* set in `eval()` mode, after the epoch. It should be the lower one.

**Why the others are wrong:** you can't overfit to data you don't train on. A small learning rate slows both down. Copies of training images would give *equal* losses at best, not lower ones, so they don't explain the pattern (still, check for them).
"""),

    # 5 ─ Images & transfer learning
    single("5", "A color image of 64 × 64 pixels goes into a convolution with 32 kernels of 5 × 5, stride 2 and padding 2. What are the output size and the number of parameters?",
        ["*32 × 32 × 32, with 2,432 parameters",
         "32 × 32 × 32, with 832 parameters",
         "31 × 31 × 32, with 2,432 parameters",
         "32 × 32 × 32, with 2,400 parameters"],
        r"""
**Size:** \(\lfloor(64+2\cdot2-5)/2\rfloor+1=\lfloor31.5\rfloor+1=32\). There is one map for each of the 32 kernels.

**Parameters:** each kernel looks at all 3 color channels: \(5\cdot5\cdot3=75\) weights, plus 1 bias, so 76. Times 32 kernels: **2,432**.

**The mistakes behind the others:** 832 forgets the 3 color channels (\(26\cdot32\)). 2,400 forgets the biases. 31 forgets the "+ 1" for the start position.

Note what is *not* in the formula: the size of the image. The same layer works on 1,000 × 1,000 pixels with the same 2,432 parameters.
"""),

    multi("5", "You have 800 labeled photos of machine parts in 6 classes. Which TWO steps are a good start?",
        ["*Take a network pretrained on many photos and train a new last layer.",
         "*Scale and normalize the photos exactly as the pretraining did.",
         "Train a large vision transformer from scratch, for the highest accuracy.",
         "Fine-tune all layers at once with a high learning rate, to save time."],
        r"""
With 800 images there isn't enough data to learn edges, textures and shapes from zero. A pretrained network already knows them. A **new last layer on frozen features** has few weights, so there is little to memorize. After that, unfreeze the upper layers with a rate about 10 times smaller, and keep it if the validation score improves.

**The same preprocessing** (size, value range, mean and standard deviation of each channel) is the step people forget. Without it the features see something they were never trained on.

**Why the others are wrong:** a vision transformer from scratch needs far more data than a CNN, because it has to learn everything about neighborhoods. A high rate destroys the pretrained weights in the first steps.
"""),

    single("5", "Why can a CNN recognize a cat in the lower right corner, even if all cats in training were in the upper left?",
        ["*The same kernels are used at every position of the image.",
         "Every position has its own kernel, and all of them see cats.",
         "The network stores the training images and moves them around.",
         "Dropout forces the network to look at every corner."],
        r"""
This is **parameter sharing**: one small set of weights slides over the whole image. If the kernels find an ear in the upper left, the *same* kernels find it in the lower right. The feature map simply moves along. Pooling over the whole map at the end then removes the position.

A dense layer has separate weights for each pixel. The weights for the lower right would never have seen a cat.

**For a careful answer:** it isn't perfect. Strides, the border of the image and dense layers at the end can still make the position matter. Shifted training examples help.
"""),

    # 6 ─ Sequences & attention
    match("6", "Match each design to its typical property.",
        [("Plain RNN", "Rewrites its whole memory at every step"),
         ("LSTM", "Protects its memory with gates"),
         ("Attention on top of an RNN", "Can look back at every encoder state"),
         ("Transformer", "Processes all training positions at once, without recurrence")],
        r"""
The history in one line each:

- **RNN:** one hidden state, rewritten with the same weights at every step. Slopes vanish or explode.
- **LSTM:** the cell state changes only by "times forget gate, plus something new", so information survives longer.
- **Attention + RNN** (2014): the decoder no longer depends on one summary vector.
- **Transformer** (2017): drops the recurrence completely. Any two positions are one step apart, and training runs in parallel.
""", extra=["Needs no information about the order of the words"]),

    single("6", "Early translation networks passed one summary vector from the encoder to the decoder. Why did attention improve long sentences so much?",
        ["*The decoder can read every encoder state, not only one summary.",
         "The summary vector automatically grows whenever the sentence becomes longer.",
         "The encoder no longer has to read the whole sentence before writing.",
         "The decoder translates word by word in the original order."],
        r"""
One vector of fixed size had to hold a whole sentence: a **bottleneck**. Quality dropped with every additional word.

With attention, the decoder compares its current state (the *query*) with **all** encoder states (the *keys*) at every output word, and takes a weighted mix of them (the *values*). Nothing has to fit through one vector. There's a second gain: the slope gets a short path to every input word.

**Why the others are wrong:** no vector changes its size, the encoder still reads everything first, and attention is useful exactly because the word order may *differ* between languages.
""", links=[("Bahdanau et al., 2014", "https://arxiv.org/abs/1409.0473")]),

    single("6", "Which part of working with a transformer decoder can NOT be done for all positions in parallel?",
        ["*Writing new text, because each token depends on the one before.",
         "Computing the loss on a training text, because it has an order.",
         "Self-attention over a given text, because words depend on each other.",
         "The small MLP after attention, because it uses attention's result."],
        r"""
In **training** the full text is known. The network predicts the next token at every position *at the same time*. A mask makes sure that no position sees later ones. One forward pass gives the loss for thousands of tokens.

When **writing**, token 5 doesn't exist before token 4 has been chosen. So there is one pass per token.

**Why the others are wrong:** the order in a training text is only a matter of the mask. Attention computes all pairs as one matrix product. The MLP waits for attention, but then handles all positions at once.

An RNN can't even train in parallel: hidden state 5 needs hidden state 4.
"""),

    # 7 ─ Generative & self-supervised models
    match("7", "Match each method to its typical strength and weakness.",
        [("VAE", "Smooth map of the data, but slightly blurry results"),
         ("GAN", "Sharp results in one pass, but hard to balance in training"),
         ("Diffusion model", "High quality and variety, but many passes per result"),
         ("Contrastive learning (such as CLIP)", "Good embeddings without class labels, but creates nothing by itself")],
        r"""
- **VAE:** the squared error prefers averages, and averages are blurry. In exchange, you get a useful compact map.
- **GAN:** the detective punishes blur. But two networks play against each other, and the forger may collapse to a few results.
- **Diffusion:** training is a simple regression (guess the noise). You pay when creating: 20 to 1,000 passes, fewer with shortened versions.
- **Contrastive learning:** learns which things belong together. It's used for search and zero-shot classification, and to steer image generators.

**They work together:** latent diffusion = VAE (smaller picture) + diffusion (in the latent space) + a text encoder, often trained like CLIP.
""", extra=["Exact probabilities, but only for tables"]),

    single("7", "Your GAN produces very convincing faces, but always the same three. The discriminator's loss looks normal. What's going on?",
        ["*Mode collapse: the generator found a few fakes that always work.",
         "Overfitting: the generator has memorized three training photos.",
         "Vanishing gradients: the generator stopped learning at the start.",
         "Underfitting: the generator is too small for more than three faces."],
        r"""
The generator is only asked to **fool** the discriminator. It isn't asked to show *everything*. If three faces work, there's no reason to learn a fourth: **mode collapse**.

**What helps:** balance the learning rates, let the discriminator compare whole groups of images (then "all the same" is a clear sign of a fake), a Wasserstein loss, or a diffusion model instead.

**How to notice it:** the losses don't tell you. Measure the variety, for example with *recall* for generative models or FID, or simply look at 100 random results.

**Why the others are wrong:** the generator never sees training photos directly, only the discriminator's reaction. If it had stopped at the start, the faces wouldn't be convincing. And size isn't the reason: large GANs collapse, too.
"""),

    yesno("7", "Answer Yes or No for each statement about diffusion models.",
        [("Adding the noise has no learned parameters.", True),
         ("For training, all earlier noise steps must be computed to get step 500.", False),
         ("The network is typically trained with a squared error on the noise.", True),
         ("A higher guidance strength follows the text more closely, at the price of variety.", True)],
        r"""
- **Adding noise: Yes.** It's a fixed formula with a fixed schedule. Only the way back is learned.
- **All earlier steps: No.** \(x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon\) jumps directly to any step. Here \(x_0\) is the clean example, \(\bar\alpha_t\) the share of the signal that is left, and \(\varepsilon\) random noise.
- **Squared error: Yes.** \(\lVert\varepsilon-\varepsilon_\theta(x_t,t)\rVert^2\), where \(\varepsilon_\theta\) is the network's guess. A plain regression, so training is calm.
- **Guidance: Yes.** It exaggerates the difference between "with text" and "without text". Too much gives garish, similar pictures.
"""),

    # 8 ─ Training in practice
    single("8", "Training runs out of GPU memory at batch size 64. The model fits easily with 16. How do you keep the behavior of a batch of 64?",
        ["*Run 4 batches of 16, add up their gradients, then take one step.",
         "Run batches of 16 and divide the learning rate by 4 at each step.",
         "Run batches of 64, but clip the gradients to save memory.",
         "Run batches of 16 with a model that has 4 times fewer layers."],
        r"""
This is **gradient accumulation**. Call `backward()` for each small batch (with the loss divided by 4), and `step()` only after the fourth. The gradient is the same as for one batch of 64. Only the activations of 16 examples are in memory at a time.

**The exception:** batch norm computes its statistics per small batch. Layer norm has no such problem.

**Also try:** bfloat16 (half of the activation memory) and gradient checkpointing (less memory, about 30% more time).

**Why the others are wrong:** batch 16 with a smaller rate is a *different* training: four noisy steps instead of one. Clipping happens after the memory was used. A smaller model isn't the same model.
"""),

    multi("8", "A classifier for 10 classes is stuck at a loss of 2.30 from the first step on. Which TWO causes fit?",
        ["*The labels don't belong to the images: only one of them was shuffled.",
         "*The parameters aren't updated: wrong ones in the optimizer, or everything frozen.",
         "The network is overfitting the training data and needs a stronger weight decay and dropout.",
         "The test set is too small, so the loss is only an estimate with a large error."],
        r"""
\(\ln10\approx2.30\) is the loss of **pure guessing**: every class gets 10%. So the network either *can't* learn (nothing is updated, dead neurons, learning rate 0) or there is *nothing to learn* (inputs and labels don't match, inputs are all zeros).

**Find out which:** train on one single batch.
- The loss goes to 0 → the update works. Look at the data.
- It stays at 2.30 → the update doesn't work. Print the gradient length and check if any weight changes.

**Why the others are wrong:** a network that overfits has a *low* training loss. The size of the test set has no influence on training.
"""),

    open_q("8", "\"Your training loss doesn't go down. What do you do?\"",
        r"""
**Model answer.** "I go from cheap checks to expensive ones, and I change one thing at a time."

1. **Data.** I print a few examples exactly as the network gets them, with labels. Right shape, right range, right label?
2. **First loss.** For \(K\) classes it should be about \(\ln K\) (2.30 for ten). Much larger means bad scaling or initialization.
3. **Overfit one batch** of 16 examples, without dropout and augmentation. The loss must go to almost 0. If it doesn't, there's a **bug**: softmax applied twice, missing `zero_grad()`, frozen or forgotten parameters, wrong loss.
4. **Learning rate.** I try a factor of 10 in both directions, or a learning rate test.
5. **Gradients.** Length per layer: 0 in the first layers (vanishing), spikes (exploding), many silent ReLU neurons?
6. **Only then the model:** larger, normalization, residual connections, a known architecture.

**Strong additions**
- "I first compare with a baseline, such as always guessing the most common class. Then I know what 'learning' would mean."
- "I fix the random seed, so I can tell a real improvement from luck."
- A real story: what the symptom was, which test found it, how long it took.

**Red flags:** starting with a larger model or more layers, changing five things at once, or never mentioning the data.
""", links=[("Karpathy: A Recipe for Training Neural Networks", "https://karpathy.github.io/2019/04/25/recipe/")]),

    open_q("8", "\"We want to predict which customers will cancel. Our CEO wants deep learning. Would you use it, or gradient boosting?\"",
        r"""
**Model answer.** "For a customer table I'd start with **gradient boosting**, and I'd make the choice easy to check."

**Why boosting first**
- Tables mix numbers, categories and gaps. Trees handle that without scaling or much preparation.
- With some ten thousand rows it's usually as good or better than a network, trains in minutes on a normal computer, and is easier to explain.
- A network's advantage is learning *features* from raw data. Here the columns already are features.

**When I'd choose deep learning**
- There is **text, images or sound**: support emails, call recordings. Then a pretrained model turns them into embeddings, and these go into the boosting model as extra columns.
- Very long event sequences per customer, and millions of customers.
- Several tasks that share one representation.

**How I'd settle it:** the same split **by time**, the same metric (such as precision among the 500 customers we can call), a simple baseline, then boosting, then a small network. I'd report the gain *and* the cost of running it.

**For the CEO:** "The goal is fewer cancellations. If the network wins by enough to pay for itself, we use it. My guess is that better data and a good offer bring more than a different model."

**Red flags:** "deep learning is always better", no baseline, or a random split that lets the model see the future.
""", links=[("Why do tree-based models still outperform deep learning on tabular data?", "https://arxiv.org/abs/2207.08815")]),
]
