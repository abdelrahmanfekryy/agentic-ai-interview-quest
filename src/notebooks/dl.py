import anim_dl as a
from anim_dl import plot
from sections import Book

book = Book()
ch, section = book.ch, book.section


def compare(level, title, practice, md):
    """The last chapter of a section: its methods side by side, and how to choose."""
    ch(level, title, practice, {}, md)


section("Networks & backpropagation", """
From one tiny calculating unit to a whole network that learns. These chapters build on each other: first what a network computes, then how it finds out which of its numbers to change.
""")

ch(0, 'A single neuron', ['1'], {
    'model': 'A program that learned from examples instead of being written rule by rule.',
    'feature': 'One known fact about an example, written as a number, such as the size of a house.',
    'label': 'The right answer that belongs to an example, such as "cat" for a photo.',
    'vector': 'A list of numbers, for example all features of one example.',
    'parameter': 'A number inside the model that learning adjusts. Weights and biases are parameters.',
    'weight': 'A parameter that says how much one input counts, and in which direction.',
    'bias': 'A parameter that is added at the end. It moves the result up or down, whatever comes in.',
    'neuron': 'The smallest part of a network: it multiplies its inputs by weights, adds them up and adds a bias.',
    'training': 'The phase in which the model adjusts its parameters to fit the examples.',
    'loss': 'A single number that says how wrong the model is. Training tries to make it smaller.',
}, r"""
#### 🪨 Caveman version
> Should we hunt today? Good weather counts **for** it, a sore foot counts **against** it. Some reasons count more than others. Add everything up: above zero, we go. That is a neuron.

#### A weighted sum plus a bias
A neuron has one weight for each input. It multiplies, adds up, adds its bias, and passes on one number.
""" + a.neuron() + r"""
$$
z = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b = w^\top x + b
$$

| Symbol | Meaning |
|---|---|
| \(z\) | the output of the neuron: its weighted sum |
| \(d\) | number of inputs |
| \(x_1, \dots, x_d\) | the inputs; together they are the vector \(x\) |
| \(w_1, \dots, w_d\) | one weight for each input; together the vector \(w\) |
| \(w^\top x\) | short for "multiply pair by pair, then add up" (the *dot product*) |
| \(b\) | the bias |

#### Its weights draw a straight border
With two features, all points where the sum is exactly 0 form a straight line. On one side the neuron says "yes" (above 0), on the other "no". The weights turn this line, and the bias slides it.
""" + plot("neuron-border") + r"""
$$
w_1 x_1 + w_2 x_2 + b = 0
\qquad
\text{distance} = \frac{w^\top x + b}{\lVert w \rVert}
$$

| Symbol | Meaning |
|---|---|
| \(x_1, x_2\) | the two features of a point |
| \(w_1, w_2, b\) | weights and bias of the neuron |
| \(w^\top x + b\) | the sum for the point \(x\) |
| \(\lVert w \rVert\) | length of the weight vector, \(\sqrt{w_1^2 + w_2^2}\) |
| distance | how far the point is from the border; the sign tells the side |

**In practice:** multiplying \(w\) and \(b\) by the same positive number doesn't move the border. It only makes the sums larger, so the neuron sounds more confident. Keep this in mind when a network is "99% sure".

With 3 features the border is a flat plane, with 1,000 features it still is "flat". One neuron can never bend it. Chapter 3 shows how several neurons together can.

#### 🧠 Remember
- A neuron is a weighted sum plus a bias. Nothing more.
- Its border is straight: weights turn it, the bias slides it.
- Learning means finding good weights and biases, measured by one number: the loss.
""")

ch(0, 'Gradient descent', ['1', '3'], {
    'gradient': 'All slopes of the loss, one for each parameter, in one vector. It points uphill.',
    'gradient descent': 'Learning by taking many small steps downhill on the loss.',
    'learning rate': 'How long each step is, compared with the slope.',
    'batch': 'The few examples that are used for one step.',
    'epoch': 'One full pass over all training examples.',
}, r"""
#### 🪨 Caveman version
> You stand on a hill in **thick fog** and want to reach the valley. You can't see it, but your feet feel which way goes down. Take a step, feel again, repeat.

#### Slope × learning rate
Picture the loss as a landscape: every point is one choice of weights, and its height is the loss. The slope under your feet tells you which way is down and how steep it is. The **learning rate** turns this slope into a step.
""" + plot("loss-landscape") + r"""
$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}
\qquad\text{for all parameters at once:}\qquad
\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)
$$

| Symbol | Meaning |
|---|---|
| \(w\) | one weight |
| \(\leftarrow\) | "becomes" |
| \(\eta\) | the learning rate, a small positive number |
| \(L\) | the loss |
| \(\frac{\partial L}{\partial w}\) | slope: how much \(L\) changes when only \(w\) grows a little |
| \(\theta_t\) | all weights and biases after step \(t\) |
| \(t\) | step number |
| \(\nabla L(\theta_t)\) | the gradient: all slopes in one vector |

The minus sign sends you downhill: where the slope is positive, the weight must shrink.

| You see | It means |
|---|---|
| The loss barely moves | learning rate too small |
| The loss jumps up and down, or becomes `NaN` | learning rate too large |
| The loss falls fast, then flattens | healthy |

#### Training one neuron, number by number
Four examples with two features. The neuron starts with zeros everywhere, so it always guesses 0. The loss is the mean of the squared errors. Use **Pause** and **Step** to check the numbers.
""" + plot("neuron-by-hand") + r"""
$$
e_i = \hat{y}_i - y_i
\qquad
L = \frac{1}{n} \sum_{i=1}^{n} e_i^2
\qquad
\frac{\partial L}{\partial w_j} = \frac{2}{n} \sum_{i=1}^{n} e_i \, x_{ij}
\qquad
\frac{\partial L}{\partial b} = \frac{2}{n} \sum_{i=1}^{n} e_i
$$

| Symbol | Meaning |
|---|---|
| \(n\) | number of examples, here 4 |
| \(i\) | index of one example |
| \(\hat{y}_i\) | guess of the neuron for example \(i\) |
| \(y_i\) | the true answer |
| \(e_i\) | error: guess minus truth |
| \(L\) | loss: mean of the squared errors |
| \(w_j\) | weight of feature \(j\) |
| \(x_{ij}\) | feature \(j\) of example \(i\) |
| \(b\) | the bias |

Where does the slope come from? The slope of a square is 2 · (inside) · (slope of the inside). When \(w_j\) grows by 1, the guess grows by \(x_{ij}\). So an input that was 0 gets no blame at all, and a large input gets a lot.

| After step | \(w_1\) | \(w_2\) | \(b\) | Loss |
|---|---|---|---|---|
| 0 | 0.00 | 0.00 | 0.00 | 7.25 |
| 1 | 1.30 | 0.60 | 0.90 | 0.89 |
| 2 | 1.28 | 0.36 | 0.74 | 0.61 |
| 5 | 1.58 | 0.03 | 0.68 | 0.29 |
| 10 | 1.84 | −0.32 | 0.64 | 0.10 |
| 100 | 2.00 | −0.99 | 0.99 | 0.00 |

The data was made with \(y = 2 x_1 - x_2 + 1\), and that is exactly what it finds. Note the detour: \(w_2\) first goes **up** to 0.60, although it must end at −1. Each step only follows the slope of the moment.

#### Batches
The exact slope needs every example. A few random ones give a rough slope that is right *on average*, and far cheaper. So we take a small **batch**, step, take the next batch, and so on. This is called *stochastic gradient descent* (SGD).
""" + plot("batch-noise") + r"""
$$
\theta_{t+1} = \theta_t - \eta \, \frac{1}{\lvert B_t \rvert} \sum_{i \in B_t} \nabla L_i(\theta_t)
$$

| Symbol | Meaning |
|---|---|
| \(\theta_t\) | all parameters after step \(t\) |
| \(\eta\) | learning rate |
| \(B_t\) | the random examples picked for step \(t\) |
| \(\lvert B_t \rvert\) | how many they are: the batch size |
| \(\nabla L_i(\theta_t)\) | gradient of the loss of example \(i\) alone |

| Batch size | Good | Bad |
|---|---|---|
| 1 | many steps per epoch | very rough, and a fast chip sits idle |
| 32 to 512 | the usual choice: fast and stable enough | |
| all examples | exact slope | one single step per epoch |

**In practice:** always shuffle the data before each epoch. If the batches come sorted, each step undoes the last one. Chapter 26 shows what that looks like.

#### 🧠 Remember
- One step = minus learning rate × slope, for every parameter.
- The slope of a weight is error × input. An input of 0 teaches its weight nothing.
- Many rough steps with small batches beat a few exact ones.
""")

ch(1, 'Hidden layers & depth', ['1'], {
    'linear': 'Built only from "multiply by a number" and "add". Drawn as a picture it has no bends.',
    'activation function': 'A simple bent function that is applied to the output of each neuron.',
    'ReLU': 'The most common activation function: negative numbers become 0, positive ones stay.',
    'layer': 'A row of neurons that all read the same inputs. Its outputs are the inputs of the next layer.',
    'hidden layer': 'A layer between the input and the output.',
    'MLP': 'Multilayer perceptron: the plain neural network. Every neuron reads all outputs of the layer before.',
    'depth': 'The number of layers.',
}, r"""
#### 🪨 Caveman version
> You want to put all **red** berries on one side of a stick and all **blue** ones on the other. They lie in a checkerboard, so no stick works. But if you may **fold the blanket** first, one stick is enough.

#### Stacking alone doesn't help
Put two linear layers in a row, and nothing is gained. The product of two tables of weights is just another table of weights:

$$
W_2 (W_1 x + b_1) + b_2 = \underbrace{(W_2 W_1)}_{\text{one table}} x + \underbrace{(W_2 b_1 + b_2)}_{\text{one bias}}
$$

So between the layers we need something with a bend: the **activation function**. The most common one is ReLU.

$$
h = \sigma(W_1 x + b_1)
\qquad
\hat{y} = W_2 h + b_2
\qquad
\text{ReLU}(z) = \max(0, z)
$$

| Symbol | Meaning |
|---|---|
| \(x\) | the input vector |
| \(W_1, W_2\) | tables of weights, one row per neuron of layer 1 and of layer 2 |
| \(b_1, b_2\) | the biases of the two layers |
| \(\sigma\) | the activation function, applied to every number alone |
| \(h\) | output of the hidden layer |
| \(\hat{y}\) | output of the network |
| \(z\) | any number that goes into an activation function |

#### XOR: the problem that defeats a line
The label is "yes" when *exactly one* of two inputs is large. The groups sit in opposite corners, and no straight line separates them. A hidden layer with two neurons moves the points until a line works.
""" + plot("xor-fold") + r"""
$$
h_1 = \sigma(w_{11} x_1 + w_{12} x_2 + b_1)
\qquad
h_2 = \sigma(w_{21} x_1 + w_{22} x_2 + b_2)
$$

| Symbol | Meaning |
|---|---|
| \(x_1, x_2\) | the two inputs: position of a point on the left |
| \(h_1, h_2\) | outputs of the two hidden neurons: its position on the right |
| \(w_{jk}\) | weight of input \(k\) in hidden neuron \(j\) |
| \(b_1, b_2\) | biases of the hidden neurons |
| \(\sigma\) | a bent activation function |

This is the best mental picture of a network: **each layer moves the points around, until the last layer has an easy job.**

#### ReLUs add up to any curve
A ReLU neuron is flat on one side and a slanted line on the other, with one bend between. Add many of them, each with its own bend, and you can follow any curve as closely as you like.
""" + plot("relu-pieces") + r"""
$$
\hat{y}(x) = c + \sum_{j=1}^{m} v_j \max(0, \, w_j x + b_j)
\qquad
\text{bend of neuron } j \text{ at } x = -\frac{b_j}{w_j}
$$

| Symbol | Meaning |
|---|---|
| \(\hat{y}(x)\) | output of the network for the input \(x\) |
| \(m\) | number of hidden neurons |
| \(w_j, b_j\) | weight and bias of hidden neuron \(j\): where it bends |
| \(v_j\) | its weight in the output: how strongly, and up or down |
| \(c\) | bias of the output |

This is the *universal approximation theorem* in plain words: one hidden layer is enough for any continuous curve, **if it may be wide enough**. The theorem says nothing about how many neurons you need, or whether training finds the weights.

#### What depth adds
A wide layer adds bends one by one. A deep network folds what is already folded, so the number of straight pieces can double with every layer.
""" + plot("depth-folds") + r"""
$$
\text{wide: at most } m + 1 \text{ pieces}
\qquad
\text{deep: up to } 2^{D} \text{ pieces with 2 neurons per layer}
$$

| Symbol | Meaning |
|---|---|
| \(m\) | neurons in a single hidden layer |
| \(D\) | depth: number of layers with 2 neurons each |

The weights in this picture are chosen by hand, to show what is *possible*. A trained network doesn't fold this perfectly. Still, depth is useful in practice: early layers find simple patterns, and later layers combine them.

**How many parameters?** A layer with \(p\) inputs and \(q\) neurons has \(p \cdot q\) weights and \(q\) biases. An MLP with 64 inputs, 64 hidden neurons and 10 outputs has \(64 \cdot 64 + 64 + 64 \cdot 10 + 10 = 4{,}810\).

#### 🧠 Remember
- Without activation functions, a network of any depth is only one linear layer.
- Hidden layers move the points until a straight border is enough.
- Width adds bends, depth multiplies them.
""")

ch(1, 'Output layers & loss functions', ['1'], {
    'regression': 'Predicting a number, such as a price.',
    'classifier': 'A model that predicts a category, such as "cat", "dog" or "owl".',
    'logit': 'The raw score a network gives to a class, before it becomes a probability.',
    'sigmoid': 'A function that squeezes any number into the range from 0 to 1.',
    'softmax': 'Turns several scores into shares between 0 and 1 that add up to 1.',
    'log': 'Short for *logarithm* (here always the natural one, ln): it turns products into sums, and small probabilities into large negative numbers.',
    'cross-entropy': 'The usual loss for classes: minus the logarithm of the share the model gave to the true class.',
}, r"""
#### 🪨 Caveman version
> The scout says: "I'm 99% sure there is no bear." There **is** a bear. This mistake must hurt much more than "I'm not sure". A good loss punishes **confident** mistakes hardest.

#### Which output goes with which loss
The last layer gives plain numbers. What you do with them depends on the question.

| Task | Last layer | Loss | PyTorch |
|---|---|---|---|
| A number (**regression**) | 1 neuron, no activation | squared error | `MSELoss` |
| Yes or no | 1 neuron + sigmoid | binary cross-entropy | `BCEWithLogitsLoss` |
| One of \(K\) classes | \(K\) neurons + softmax | cross-entropy | `CrossEntropyLoss` |
| Several labels at once ("beach", "sunset") | \(K\) neurons, a sigmoid for each | binary cross-entropy, added up | `BCEWithLogitsLoss` |

**In practice:** the PyTorch losses for classes want the raw **logits**. They apply sigmoid or softmax themselves. Applying it twice is a classic bug: the network still learns, just worse, and nobody notices ([[Debugging a network]]).

Why not squared error for classes? Look at a network that is totally wrong:
""" + plot("cross-entropy") + r"""
$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
\qquad
L = -\sum_{k=1}^{K} y_k \ln p_k = -\ln p_{\text{true}}
\qquad
\text{sigmoid}(z) = \frac{1}{1 + e^{-z}}
$$

| Symbol | Meaning |
|---|---|
| \(K\) | number of classes |
| \(z_k\) | logit (raw score) of class \(k\) |
| \(e\) | the number 2.718…; \(e^{z}\) is always positive |
| \(p_k\) | share, or probability, the model gives to class \(k\) |
| \(j\) | runs over all classes in the sum |
| \(y_k\) | the truth: 1 for the right class, 0 for all others |
| \(p_{\text{true}}\) | the share of the right class |
| \(\ln\) | natural logarithm |

With squared error behind a sigmoid, the push on the score is close to 0 when the answer is completely wrong. The network is stuck exactly when it should learn most. With cross-entropy the push is largest there.

#### Softmax and cross-entropy, number by number
Three classes, and the truth is "dog". The table computes the slope of every score in two ways: with a formula, and by simply trying.
""" + plot("cross-entropy-by-hand") + r"""
$$
\boxed{\;\frac{\partial L}{\partial z_k} = p_k - y_k\;}
\qquad \text{slope} = \text{share} - \text{truth}
$$

| Symbol | Meaning |
|---|---|
| \(L\) | cross-entropy loss of one example |
| \(z_k\) | score of class \(k\) |
| \(p_k\) | its share after the softmax |
| \(y_k\) | 1 if \(k\) is the right class, otherwise 0 |

**How we get there.** Write the loss with the scores and split the logarithm of the fraction:

$$
L = -\ln \frac{e^{z_{c}}}{\sum_j e^{z_j}} = -z_{c} + \ln \sum_{j} e^{z_j}
$$

where \(c\) is the right class. Now nudge \(z_k\). The first part changes by \(-1\) if \(k = c\), and by 0 otherwise: that is \(-y_k\). For the second part, the slope of \(\ln(\text{sum})\) is 1 / sum, times the slope of the sum, which is \(e^{z_k}\):

$$
\frac{\partial L}{\partial z_k} = -y_k + \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k - y_k
$$

| Scores (cat, dog, owl) | Share of "dog" | Loss |
|---|---|---|
| 2, 1, 0: unsure | 0.24 | 1.41 |
| 0, 3, −1: right and sure | 0.94 | 0.07 |
| 4, −1, 0: wrong and sure | 0.01 | 5.02 |

**A number worth knowing:** a network that only guesses among \(K\) classes has a loss of \(\ln K\). For 10 classes that is 2.30. If your first loss is far from it, or if it stays there, something is wrong.

#### 🧠 Remember
- Numbers: squared error. Classes: softmax with cross-entropy. Several labels: one sigmoid for each.
- The slope of a score is share − truth: large mistakes push hard, small ones gently.
- Guessing among \(K\) classes costs \(\ln K\). Check your first loss against it.
""")

ch(1, 'Backpropagation', ['1'], {
    'chain rule': 'The slope of a chain of calculations is the product of the slopes of its links.',
    'computational graph': 'A drawing of a calculation: every step is a point, and arrows show which result goes where.',
    'forward pass': 'Computing the output and the loss, from the input to the end.',
    'backward pass': 'Computing the slopes, from the loss back to the input.',
    'backpropagation': 'The method that finds the slopes of all parameters in one single backward pass.',
}, r"""
#### 🪨 Caveman version
> The soup is too salty. Who is to blame? Ask **backwards**: the soup got its salt from the pot, the pot from the cook, the cook from the big bag. Everyone passes the blame on, in proportion to **what they added**.

We know how to walk downhill, once we have the slope of every parameter. A network may have a billion of them. Trying each one alone would need a billion runs. Backpropagation gets all of them with one trip back.

#### Two rules are enough
Slopes **multiply** along a path, and **add up** where paths meet.
""" + a.chain_rule() + r"""
$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial b} \cdot \frac{\partial b}{\partial a} \cdot \frac{\partial a}{\partial x}
\qquad
\text{several paths:}\quad
\frac{\partial L}{\partial x} = \sum_{\text{paths}} \; \prod_{\text{steps}} \text{slope}
$$

| Symbol | Meaning |
|---|---|
| \(x\) | the value we nudge |
| \(a, b\) | results in between |
| \(L\) | the value at the end |
| \(\frac{\partial b}{\partial a}\) | slope of one step: change of \(b\) when \(a\) grows by 1 |
| \(\prod\) | "multiply all of these" |

#### Forward, then backward
The **forward pass** computes the answer and *keeps* every result on the way. The **backward pass** starts at the loss with the slope 1 and walks back. At each neuron it needs only two things: the slope that arrives from the right, and the values that were kept.
""" + a.forward_backward() + r"""
#### The whole calculation, number by number
The same network once more, with all nine parameters and the update at the end.
""" + plot("backprop-by-hand") + r"""
**Step 1: start at the end.** With the loss \(L = \frac{1}{2}(\hat{y} - y)^2\), the slope for the answer is

$$
\delta = \frac{\partial L}{\partial \hat{y}} = \hat{y} - y
$$

**Step 2: weights of the last layer.** The answer is \(\hat{y} = v_1 h_1 + v_2 h_2 + c\). If \(v_j\) grows by 1, the answer grows by \(h_j\):

$$
\frac{\partial L}{\partial v_j} = \delta \, h_j
\qquad
\frac{\partial L}{\partial c} = \delta
$$

**Step 3: pass the blame back.** If the hidden value \(h_j\) grows by 1, the answer grows by \(v_j\). In front of it stands the ReLU with its own slope: 1 if it was active, 0 if not.

$$
\delta_j = \frac{\partial L}{\partial z_j} = \delta \, v_j \, \sigma'(z_j)
$$

**Step 4: the same rule as in step 2, one layer earlier.**

$$
\frac{\partial L}{\partial w_{jk}} = \delta_j \, x_k
\qquad
\frac{\partial L}{\partial b_j} = \delta_j
$$

| Symbol | Meaning |
|---|---|
| \(\hat{y}, y\) | answer of the network, and the truth |
| \(L\) | loss; the factor ½ only makes the slope prettier |
| \(\delta\) | "delta": slope of the loss for the answer |
| \(h_j\) | output of hidden neuron \(j\) |
| \(v_j, c\) | weights and bias of the last neuron |
| \(z_j\) | weighted sum in hidden neuron \(j\), before the activation function |
| \(\delta_j\) | slope of the loss for \(z_j\): the blame of neuron \(j\) |
| \(\sigma'(z_j)\) | slope of the activation function at \(z_j\) |
| \(w_{jk}\) | weight from input \(k\) to hidden neuron \(j\) |
| \(b_j\) | its bias |
| \(x_k\) | input \(k\) |

**The same with matrices**, for any number of layers. These four lines are all of backpropagation:

$$
\begin{aligned}
\delta^{(D)} &= \frac{\partial L}{\partial z^{(D)}} &\text{start: for softmax + cross-entropy this is } p - y \\
\delta^{(l)} &= \big(W^{(l+1)}\big)^{\top} \delta^{(l+1)} \odot \sigma'\big(z^{(l)}\big) &\text{one layer back} \\
\frac{\partial L}{\partial W^{(l)}} &= \delta^{(l)} \big(h^{(l-1)}\big)^{\top} &\text{blame} \times \text{what came in} \\
\frac{\partial L}{\partial b^{(l)}} &= \delta^{(l)} &
\end{aligned}
$$

| Symbol | Meaning |
|---|---|
| \(l\) | number of a layer |
| \(D\) | the last layer |
| \(z^{(l)}\) | all weighted sums of layer \(l\) |
| \(h^{(l-1)}\) | outputs of the layer before; \(h^{(0)}\) is the input |
| \(W^{(l)}, b^{(l)}\) | weights and biases of layer \(l\) |
| \(\delta^{(l)}\) | slopes of the loss for \(z^{(l)}\) |
| \(\odot\) | multiply place by place |
| \(p, y\) | shares after the softmax, and the truth |
| \(\sigma'\) | slope of the activation function |

**What the formulas tell you**
- **Memory:** the backward pass needs \(h^{(l-1)}\) and \(z^{(l)}\) of every layer. That is why training needs far more memory than using a finished model.
- **Time:** the way back costs about twice as much as the way forward, however many parameters there are.
- **Trouble ahead:** each layer multiplies by \(W^\top\) and by \(\sigma'\). A long product can shrink to nothing or explode. Chapters 7 to 11 are about this.
- **Add up:** when a result is used twice, its slopes add up. PyTorch adds to `.grad` for this reason, so you must clear it before each step.

#### Is my gradient right?
You rarely write a backward pass yourself. If you do, test it: nudge one weight in both directions and compare.
""" + plot("gradient-check") + r"""
$$
\frac{\partial L}{\partial w} \approx \frac{L(w + \varepsilon) - L(w - \varepsilon)}{2 \varepsilon}
$$

| Symbol | Meaning |
|---|---|
| \(L(w)\) | loss as a function of one weight; all others stay |
| \(\varepsilon\) | size of the nudge |

**In practice:** use \(\varepsilon \approx 10^{-5}\) and 64-bit numbers. Smaller is *worse*: the two losses become so similar that rounding errors are all that is left. All pictures in this notebook come from a small library whose slopes were tested this way.

#### 🧠 Remember
- Multiply slopes along a path, add them where paths meet.
- Slope of a weight = what came in × the blame that came back.
- Backpropagation only *finds* the slopes. Gradient descent *uses* them.
""")

ch(1, 'The training loop', ['1', '4'], {
    'training set': 'The examples the network learns from.',
    'validation set': 'Examples kept away from training, used to compare settings and to notice memorizing.',
    'test set': 'Examples used once, at the very end, for the final honest score.',
    'overfitting': 'When a model memorizes its training examples, mistakes included, so it does worse on new ones.',
    'accuracy': 'The share of all predictions that were right.',
    'optimizer': 'The rule that turns slopes into steps. Plain gradient descent is the simplest one.',
    'pixel': 'One dot of an image: a number for its brightness, or three numbers for red, green and blue.',
    'tensor': 'A block of numbers with any number of directions: a list, a table, a stack of tables, and so on.',
}, r"""
#### 🪨 Caveman version
> Learn a hundred tracks **by heart**, and you know a hundred tracks. Learn what makes a bear track a bear track, and you know them all. To see which one happened, look at a track you have **never seen**.

#### Learning a curved border
Two spirals, a network with two hidden layers, and 60 noisy points of each color. Watch both pictures: the border on the left and the two losses on the right.
""" + plot("border-training") + r"""
$$
\text{gap} = L_{\text{val}} - L_{\text{train}}
$$

| Symbol | Meaning |
|---|---|
| \(L_{\text{train}}\) | mean loss on the training set |
| \(L_{\text{val}}\) | mean loss on the validation set |

The training loss goes to 0. The validation loss reaches its best value after about 170 steps and then climbs: the network starts to wrap its border around single noisy points. That is **overfitting**. Chapter 14 shows what to do about it.

| Set | Used for | How often |
|---|---|---|
| Training | finding the parameters | every step |
| Validation | choosing settings, deciding when to stop | after every epoch |
| Test | the number you report | once |

#### Reading digits
Now real data: 1,797 handwritten digits of 8 × 8 pixels. Each pixel is one input, so the network is 64 → 64 → 10. It has 4,810 parameters and gets about 97% of new digits right.
""" + plot("digits-training") + r"""
$$
\text{accuracy} = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}\big[\arg\max_k p_{ik} = y_i\big]
$$

| Symbol | Meaning |
|---|---|
| \(n\) | number of examples |
| \(p_{ik}\) | share the network gives to class \(k\) for example \(i\) |
| \(\arg\max_k\) | "the class with the largest share" |
| \(y_i\) | the true class |
| \(\mathbf{1}[\dots]\) | 1 if the statement is true, otherwise 0 |

Accuracy is what people care about. But you can't train on it: nudge a weight a little, and usually not a single answer changes, so its slope is 0. That is why we train on the loss and *report* the accuracy.

#### The shapes
Most bugs are bugs of shape. Write them down for your network. For a batch of 32 digits:

| | Shape | Meaning |
|---|---|---|
| input \(X\) | 32 × 64 | one row per digit, one column per pixel |
| weights \(W_1\) | 64 × 64 | inputs × hidden neurons |
| hidden \(H = \text{ReLU}(X W_1 + b_1)\) | 32 × 64 | one row per digit |
| weights \(W_2\) | 64 × 10 | hidden neurons × classes |
| logits \(Z = H W_2 + b_2\) | 32 × 10 | one score per digit and class |
| loss | one number | mean over the 32 digits |

Here the examples are rows, as in all libraries, so the weights stand on the right.

#### The loop in PyTorch
Every training loop has the same five lines at its heart:

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.CrossEntropyLoss()                 # wants logits, not probabilities

for epoch in range(20):
    model.train()
    for x, y in train_loader:                   # shuffled batches
        optimizer.zero_grad()                   # 1  forget the old slopes
        logits = model(x)                       # 2  forward pass
        loss = loss_fn(logits, y)               # 3  how wrong?
        loss.backward()                         # 4  backward pass: fills p.grad
        optimizer.step()                        # 5  one step downhill

    model.eval()                                # switch from learning to testing
    with torch.no_grad():                       # no slopes needed: saves memory
        right = sum((model(x).argmax(1) == y).sum().item() for x, y in val_loader)
```

| If you forget | What happens |
|---|---|
| `zero_grad()` | the slopes of all batches pile up, and the steps get wilder |
| `model.eval()` | parts of the network keep acting as in training ([[Normalization]] and [[Regularization]]) |
| `no_grad()` | memory fills with results that nobody needs |
| shuffling | the loss moves in waves ([[Debugging a network]]) |

#### 🧠 Remember
- Zero the slopes, forward, loss, backward, step. Repeat.
- Low training loss proves nothing. Watch the validation loss, and stop when it turns.
- Write down the shape of every tensor.
""")

compare(1, 'Side by side: the parts of a network', ['1'], r"""
Each chapter of this section added one part. This is what each of them does, and what you see when it is missing.

| Part | Its job | Formula | Without it |
|---|---|---|---|
| Neuron | weigh the inputs | \(z = w^\top x + b\) | – |
| Activation function | bend the line | \(\max(0, z)\) | many layers are worth only one |
| Hidden layers | build features from features | one after the other | only straight borders |
| Output layer | give the answer the right form | softmax, sigmoid or nothing | numbers that are no probabilities |
| Loss | say how wrong the answer is | \(-\ln p\) for classes | nothing to improve |
| Backpropagation | find each weight's share of the blame | chain rule | one extra run of the network *per weight* |
| Gradient descent | change the weights | \(w \leftarrow w - \eta \, \partial L / \partial w\) | the network stays random |

| Symbol | Meaning |
|---|---|
| \(z\) | weighted sum of a neuron |
| \(w, b, x\) | its weights, its bias and its inputs |
| \(p\) | probability that the network gave to the right class |
| \(\eta\) | learning rate |
| \(\partial L / \partial w\) | slope of the loss \(L\) when the weight \(w\) changes |

**Which output fits which task?**

| Task | Output layer | Loss |
|---|---|---|
| A number | nothing extra | mean squared error |
| Yes or no | one sigmoid | binary cross-entropy |
| One of many classes | softmax | cross-entropy |
| Several labels at once | one sigmoid per label | binary cross-entropy, added up |
""")

section("Gradients, activations & normalization", """
A deep stack of layers has one big problem: the signal that teaches it can die or explode on the way through. Each chapter here shows one cause or one remedy.
""")

ch(2, 'Activation functions', ['2'], {
    'tanh': 'An activation function that squeezes any number into the range from −1 to 1.',
    'GELU': 'A smooth version of ReLU, common in language models.',
    'saturation': 'When a neuron sits on the flat end of its activation function, so its slope is almost 0.',
    'dead neuron': 'A ReLU neuron that gives 0 for every example. Its slope is 0 too, so it stops learning.',
}, r"""
#### 🪨 Caveman version
> A door that is **half open** moves when you push it. A door that is already **against the wall** doesn't, however hard you push. Learning is pushing. Keep your doors half open.

#### Shape and slope
On the way back, the slope is multiplied by the slope of the activation function. So don't only look at the shape of the function. Look at its slope.
""" + plot("activation-slopes") + r"""
$$
\text{sigmoid}(z) = \frac{1}{1 + e^{-z}}
\qquad
\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}
\qquad
\text{ReLU}(z) = \max(0, z)
\qquad
\text{GELU}(z) = z \, \Phi(z)
$$

| Symbol | Meaning |
|---|---|
| \(z\) | weighted sum of the neuron |
| \(e\) | the number 2.718… |
| \(\Phi(z)\) | probability that a random number from a standard bell curve is below \(z\): it goes from 0 to 1 |

| Function | Largest slope | Flat where? | Use it for |
|---|---|---|---|
| sigmoid | 0.25 | both ends | yes/no outputs |
| tanh | 1 | both ends | small networks, values between −1 and 1 |
| ReLU | 1 | left side, exactly 0 | the default for most networks |
| GELU | about 1.13 | far left | large language models |

The slope of the sigmoid is \(s(1 - s)\), where \(s\) is its output. This is largest at \(s = 0.5\): \(0.5 \cdot 0.5 = 0.25\). So **even in the best case** a sigmoid layer cuts the slope to a quarter.

#### Neurons that die
A ReLU neuron with a negative sum gives 0 and has slope 0. That is fine for some examples. If it happens for **all** examples, nothing can wake the neuron up by its own slope.
""" + plot("dead-relu") + r"""
$$
z = w^\top x + b < 0 \;\text{ for every example}
\;\;\Rightarrow\;\;
\text{ReLU}'(z) = 0
\;\;\Rightarrow\;\;
\frac{\partial L}{\partial w} = 0
$$

| Symbol | Meaning |
|---|---|
| \(z\) | weighted sum of the neuron |
| \(w, b\) | its weights and bias |
| \(x\) | what comes in |
| \(\text{ReLU}'(z)\) | slope of the ReLU: 1 for positive \(z\), 0 for negative \(z\) |
| \(L\) | the loss |

In the picture, the large learning rate silences about two thirds of the neurons, and accuracy suffers: 70% instead of 98%. Some neurons do come back, because the layer *before* them keeps changing. You can't rely on it.

| Remedy | Why it helps |
|---|---|
| Smaller learning rate, or warmup ([[Learning rate schedules]]) | no giant step that throws a neuron out |
| Good starting weights ([[Weight initialization]]) | about half of the neurons are active at the start |
| Leaky ReLU: \(\max(0.01 z, z)\), or GELU | the left side isn't completely flat |

#### 🧠 Remember
- What matters is the slope: it is multiplied into everything that flows back.
- Sigmoid and tanh go flat on both ends. Use them for outputs, not in deep stacks.
- Many silent ReLU neurons usually mean the learning rate is too large.
""")

ch(2, 'Vanishing & exploding gradients', ['2'], {
    'vanishing gradient': 'When slopes get smaller with every layer on the way back, so the first layers hardly learn.',
    'exploding gradient': 'When slopes get larger with every layer on the way back, so the steps become wild.',
    'gradient clipping': 'Shortening the gradient when it is longer than a limit. The direction stays.',
}, r"""
#### 🪨 Caveman version
> Whisper a message along a line of **twenty people**. If everybody speaks a bit more quietly than the one before, the last one hears nothing. If everybody speaks a bit louder, the last one is **screaming**.

#### A product of many factors
Going back one layer multiplies the slope by the weights and by the slope of the activation function. Twenty layers mean twenty such factors.
""" + plot("vanishing-gradients") + r"""
$$
\delta^{(1)} = \Big[ \prod_{l=1}^{D-1} \text{diag}\big(\sigma'(z^{(l)})\big) \, \big(W^{(l+1)}\big)^{\top} \Big] \, \delta^{(D)}
$$

| Symbol | Meaning |
|---|---|
| \(\delta^{(l)}\) | slopes of the loss for the weighted sums of layer \(l\) |
| \(D\) | the last layer |
| \(W^{(l+1)}\) | weights of layer \(l + 1\) |
| \(\sigma'(z^{(l)})\) | slopes of the activation function in layer \(l\) |
| \(\text{diag}\) | writes these slopes into a table, so that each neuron is multiplied by its own |
| \(\prod\) | multiply all of these, layer by layer |

In the picture, the first layer of the sigmoid network gets slopes around \(10^{-14}\). Its weights don't move, and the loss stays at 2.30: pure guessing among ten digits.

#### The same as plain numbers
""" + plot("product-by-hand") + r"""
$$
\text{what is left} = f^{\,D}
$$

| Symbol | Meaning |
|---|---|
| \(f\) | the typical factor of one layer |
| \(D\) | number of layers |

| Factor per layer | After 10 layers | After 50 layers | Name |
|---|---|---|---|
| 0.25 | 0.00000095 | \(7.9 \cdot 10^{-31}\) | vanishing gradient |
| 1 | 1 | 1 | what we want |
| 1.5 | 58 | \(6.4 \cdot 10^{8}\) | exploding gradient |

All the tricks of the next chapters have the same goal: **keep this factor close to 1**.

| Trick | Chapter | What it does to the factor |
|---|---|---|
| ReLU instead of sigmoid | 7 | slope 1 instead of at most 0.25 |
| Good starting weights | 9 | right size of the weights at the start |
| Standard size for the sums | 10 | keeps the numbers in a good range during training |
| Shortcuts | 11 | add a way back with factor exactly 1 |

#### Clipping
Against exploding gradients there is a simple safety belt: if the gradient is too long, shorten it. Direction yes, length no.
""" + plot("gradient-clipping") + r"""
$$
g \leftarrow g \cdot \min\left(1, \frac{c}{\lVert g \rVert}\right)
$$

| Symbol | Meaning |
|---|---|
| \(g\) | the gradient: slopes of *all* parameters in one vector |
| \(\lVert g \rVert\) | its length |
| \(c\) | the limit, often 1.0 |

```python
loss.backward()
size = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # returns the old length
optimizer.step()
```

**In practice:** log the returned length. It is one of the best early warnings: spikes come *before* the loss breaks. Clipping doesn't help against vanishing gradients: stretching a tiny, noisy slope only makes its noise larger.

#### 🧠 Remember
- Slopes are multiplied layer by layer. Anything but a factor near 1 ends badly in a deep network.
- Vanishing: the first layers don't learn. Exploding: loss jumps, then `NaN`.
- Clipping helps against exploding gradients only.
""")

ch(2, 'Weight initialization', ['2'], {
    'initialization': 'Choosing the weights before training starts.',
    'variance': 'How much values spread: the mean of the squared distances from their average.',
    'standard deviation': 'The square root of the variance: the typical distance from the average. Also called *spread* here.',
    'Xavier initialization': 'Random weights with variance 1 / inputs (or 2 / (inputs + outputs)). Made for tanh and sigmoid.',
    'He initialization': 'Random weights with variance 2 / inputs. Made for ReLU.',
}, r"""
#### 🪨 Caveman version
> Send six hunters out with **the same map and the same orders**, and they walk behind each other all day. Give everyone a slightly different start, and they cover the whole forest. But don't drop them so far away that they never come back.

#### Equal weights stay equal
Why not start with zeros? Because two neurons with equal weights compute the same thing, get the same blame, and take the same step. They stay twins forever.
""" + plot("symmetry") + r"""
$$
w_1 = w_2 \text{ and } v_1 = v_2
\;\;\Rightarrow\;\;
h_1 = h_2,\;\; \delta_1 = \delta_2
\;\;\Rightarrow\;\;
\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial w_2}
$$

| Symbol | Meaning |
|---|---|
| \(w_1, w_2\) | weight vectors of two hidden neurons |
| \(v_1, v_2\) | their weights in the next layer |
| \(h_1, h_2\) | their outputs |
| \(\delta_1, \delta_2\) | the blame that comes back to them |
| \(L\) | the loss |

So weights start **random**. Biases may start at 0, because the random weights already make the neurons different.

#### Keep the spread constant
Random, but how large? Follow the numbers through ten layers.
""" + plot("init-spread") + r"""
Being off by a factor of only 1.4 per layer is enough: after ten layers the signal is about 30 times too large or too small, and so are the slopes on the way back.

#### Where 2/n comes from
""" + plot("init-by-hand") + r"""
**Step 1: one product.** Weights are random with mean 0 and don't depend on the inputs. Then

$$
\text{Var}(w_k h_k) = \mathbb{E}[w_k^2] \, \mathbb{E}[h_k^2] = \text{Var}(w) \, \mathbb{E}[h^2]
$$

**Step 2: a sum of \(n\) of them.** For independent numbers, variances add up:

$$
\text{Var}(z) = \text{Var}\Big(\sum_{k=1}^{n} w_k h_k\Big) = n \, \text{Var}(w) \, \mathbb{E}[h^2]
$$

**Step 3: ReLU in front.** The inputs come from the layer before: \(h = \text{ReLU}(z_{\text{old}})\). Sums are positive or negative equally often, and ReLU erases the negative half. So half of the squares are gone:

$$
\mathbb{E}[h^2] = \tfrac{1}{2} \text{Var}(z_{\text{old}})
\;\;\Rightarrow\;\;
\text{Var}(z) = \tfrac{n}{2} \, \text{Var}(w) \cdot \text{Var}(z_{\text{old}})
$$

**Step 4: ask for a factor of 1.**

$$
\frac{n}{2} \text{Var}(w) = 1
\;\;\Rightarrow\;\;
\boxed{\text{Var}(w) = \frac{2}{n}} \;\text{(He, for ReLU)}
\qquad
\boxed{\text{Var}(w) = \frac{1}{n}} \;\text{(Xavier: no ReLU, so no halving)}
$$

| Symbol | Meaning |
|---|---|
| \(n\) | number of inputs of the neuron |
| \(k\) | index of one input |
| \(w_k\) | its weight; all weights have variance \(\text{Var}(w)\) |
| \(h_k\) | input \(k\): output of a neuron of the layer before |
| \(z\) | weighted sum of this neuron |
| \(z_{\text{old}}\) | weighted sum of a neuron in the layer before |
| \(\text{Var}\) | variance |
| \(\mathbb{E}\) | average over the random weights |

**In practice:** Xavier's original formula is \(2 / (n_{\text{in}} + n_{\text{out}})\), a compromise between the way forward (number of inputs) and the way back (number of outputs). Libraries choose something reasonable for you. Think about it when you build your own layers, or when a deep network doesn't start to learn.

#### 🧠 Remember
- Weights start random, because equal neurons stay equal. Biases may start at 0.
- The right size keeps the spread the same from layer to layer: 2/n for ReLU, 1/n for tanh.
- A small error per layer becomes a huge one after many layers.
""")

ch(2, 'Normalization', ['2'], {
    'normalization': 'Bringing numbers to a standard size: mean 0 and spread 1.',
    'batch normalization': 'Normalizing each neuron over the examples of the batch. Short: batch norm.',
    'layer normalization': 'Normalizing each example over all its features. Short: layer norm.',
    'running average': 'An average that is updated a little with every batch and forgets old values slowly.',
}, r"""
#### 🪨 Caveman version
> Ten hunters report distances, some in steps, some in days, some in spear throws. The chief goes crazy. So everybody first translates into the **same unit**. Now he can compare, and plan.

A good start isn't enough: during training the weights move, and the size of the numbers gets out of hand again. Normalization corrects it in every layer, at every step.

#### What batch norm does to training
""" + plot("batch-norm") + r"""
With batch norm the network learns faster and survives learning rates that break the plain one. It makes the loss landscape smoother, so larger steps are safe.

#### The calculation, number by number
""" + plot("batch-norm-by-hand") + r"""
$$
\mu = \frac{1}{m} \sum_{i=1}^{m} x_i
\qquad
s^2 = \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu)^2
\qquad
\hat{x}_i = \frac{x_i - \mu}{\sqrt{s^2 + \epsilon}}
\qquad
y_i = \gamma \hat{x}_i + \beta
$$

| Symbol | Meaning |
|---|---|
| \(m\) | number of examples in the batch |
| \(x_i\) | weighted sum of *one* neuron for example \(i\) |
| \(\mu, s^2\) | mean and variance of these \(m\) numbers |
| \(\epsilon\) | a tiny number, such as 0.00001, against division by zero |
| \(\hat{x}_i\) | normalized value: mean 0, spread 1 |
| \(\gamma, \beta\) | scale and shift: two learned parameters per neuron |
| \(y_i\) | what the layer passes on |

Why \(\gamma\) and \(\beta\)? Without them the network could *only* use numbers around 0. With them it can choose any scale, but now with one single knob instead of through all weights.

**The slope through batch norm.** Take the four examples together. The blame \(g_i = \partial L / \partial \hat{x}_i\) comes back. Because \(\mu\) and \(s\) also depend on every \(x_i\), the chain rule gives (for \(\epsilon = 0\))

$$
\frac{\partial L}{\partial x_i} = \frac{1}{s} \Big( g_i - \underbrace{\frac{1}{m} \sum_{j} g_j}_{\text{mean of the blame}} - \; \hat{x}_i \cdot \underbrace{\frac{1}{m} \sum_{j} g_j \hat{x}_j}_{\text{part along } \hat{x}} \Big)
$$

How we get there: write \(\hat{x}_j = (x_j - \mu)/s\) and nudge \(x_i\). The mean moves by \(1/m\), and the spread by \(\hat{x}_i / m\). So \(\frac{\partial \hat{x}_j}{\partial x_i} = \frac{1}{s}\big(\mathbf{1}[i = j] - \frac{1}{m} - \frac{1}{m}\hat{x}_i \hat{x}_j\big)\). Multiply by \(g_j\) and add up over \(j\).

| Symbol | Meaning |
|---|---|
| \(g_i\) | slope of the loss for the normalized value \(\hat{x}_i\) |
| \(i, j\) | two examples of the batch |
| \(s\) | spread of the batch |
| \(\mathbf{1}[i = j]\) | 1 if both are the same example, otherwise 0 |

Read it like this: "move all examples up together" and "stretch all of them" are **removed** from the slope. They would be pointless, because the normalization undoes them anyway.

#### Training is not testing
At training time, an example is compared with its batch. Later, a single request may arrive alone. Its mean is itself, so it would always become 0! Therefore batch norm keeps a **running average** of mean and variance, and uses it after training.
""" + plot("batch-norm-modes") + r"""
$$
\mu_{\text{run}} \leftarrow 0.9 \, \mu_{\text{run}} + 0.1 \, \mu_{\text{batch}}
$$

| Symbol | Meaning |
|---|---|
| \(\mu_{\text{run}}\) | running average of the mean, stored with the model (the same is done for the variance) |
| \(\mu_{\text{batch}}\) | mean of the current batch |

| Situation | Uses | PyTorch |
|---|---|---|
| Training | mean and variance of the batch | `model.train()` |
| Testing and live use | running averages | `model.eval()` |

**In practice:** "great in the notebook, bad when answering single requests" almost always means a forgotten `model.eval()`. In the picture the same network gets 98% with the running average, and 13% if it normalizes single examples with themselves.

#### Batch, layer or RMS norm
The formulas are the same. What differs is *which numbers share a mean*.
""" + a.norm_axes() + r"""
$$
\text{layer norm: } \hat{x}_{iq} = \frac{x_{iq} - \mu_i}{s_i}
\qquad
\text{RMS norm: } \hat{x}_{iq} = \frac{x_{iq}}{\sqrt{\frac{1}{d} \sum_{r=1}^{d} x_{ir}^2}}
$$

| Symbol | Meaning |
|---|---|
| \(x_{iq}\) | feature \(q\) of example \(i\) |
| \(\mu_i, s_i\) | mean and spread over all features of example \(i\) |
| \(d\) | number of features |
| \(r\) | runs over the features in the sum |

| | Depends on other examples? | Different after training? | Typical home |
|---|---|---|---|
| Batch norm | yes | yes, running averages | networks for images |
| Layer norm | no | no | text |
| RMS norm | no | no | large language models |

#### 🧠 Remember
- Normalization keeps numbers at a healthy size in every layer, so larger learning rates work.
- Batch norm behaves differently in training and testing. Never forget `model.eval()`.
- Small batches or text: use layer norm or RMS norm.
""")

ch(2, 'Residual connections', ['2'], {
    'residual connection': 'Adding the input of a block to its output, so that the block only has to learn a change.',
    'skip connection': 'Any connection that jumps over layers. The residual connection is the most common kind.',
}, r"""
#### 🪨 Caveman version
> Don't retell the whole story at every campfire: details get lost each time. Pass on **the original**, and let everyone add a small note. Twenty fires later the story is still there.

In 2015 people noticed something odd. A 56-layer network was worse than a 20-layer one, **even on the training data**. That can't be overfitting. The deeper one could have copied the smaller one and let the other layers do nothing. But "do nothing" is hard to learn for a stack of layers.

#### Learn only the change
""" + a.residual_block() + r"""
$$
y = x + F(x)
\qquad
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \big( 1 + F'(x) \big)
$$

| Symbol | Meaning |
|---|---|
| \(x\) | input of the block |
| \(F(x)\) | what the layers of the block compute: the change |
| \(y\) | output of the block |
| \(L\) | the loss |
| \(F'(x)\) | slope of the layers |

"Do nothing" is now easy: set the weights of \(F\) near 0. And look at the slope. After many blocks it is a product of terms \((1 + F')\), and when you multiply it out, there is always a **1** in it: a direct road from the loss to the first layer.

$$
\prod_{l=1}^{D} (1 + F'_l) = 1 + \sum_{l} F'_l + \dots
$$

| Symbol | Meaning |
|---|---|
| \(D\) | number of blocks |
| \(F'_l\) | slope of the layers in block \(l\) |

#### Why very deep networks train
""" + plot("residual-depth") + r"""
Plain networks get slower with every layer: after 400 steps the 40-layer one still has a large loss. With shortcuts, depth costs nothing.

**In practice**
- \(x\) and \(F(x)\) must have the same shape. If not, send \(x\) through a small linear layer first.
- Every added block makes the sum a little larger. So start with small weights inside the blocks. In the picture they are divided by \(\sqrt{D}\).
- In modern networks the normalization stands *inside* the block, before the layers. Then the direct road stays completely free.
- Shortcuts don't replace good initialization or normalization. They work best together.

#### 🧠 Remember
- A block with a shortcut learns a change, not the whole answer.
- The slope always has a road with factor 1, so it can't vanish completely.
- Every very deep network today uses shortcuts.
""")

compare(2, 'Side by side: activations and remedies', ['2'], r"""
Four activation functions in the same network, which gets deeper and deeper. All start with the matching initialization, and nothing else helps them: no normalization, no residual connections.
""" + plot("compare-activations") + r"""
| | Sigmoid | Tanh | ReLU | GELU |
|---|---|---|---|---|
| Loss with 2 hidden layers | 0.94 | 0.12 | 0.11 | **0.09** |
| Loss with 6 hidden layers | 1.69 | 0.06 | 0.06 | **0.03** |
| Loss with 12 hidden layers | 2.30: still guessing | 0.10 | **0.06** | 0.14 |
| Largest slope | 0.25 | 1 | 1 | about 1.1 |
| Weakness | slopes vanish | slopes vanish for large inputs | neurons can die | more to compute |
| Use it for | yes/no outputs | small networks | a safe default, images | large networks for text |

**What the numbers show**
- **Sigmoid is out of the race early.** Each layer lets at most a quarter of the slope through.
- **The other three are close.** Up to 12 layers, a good initialization is enough for them.

**Which remedy for which problem?**

| You see | Reach for |
|---|---|
| Slopes shrink from layer to layer | ReLU or GELU, the right initialization, residual connections |
| Loss jumps to `NaN` | clipping, a smaller learning rate, normalization |
| Many silent neurons | a smaller learning rate, GELU or leaky ReLU |
| Small batches, or text | layer norm or RMS norm instead of batch norm |
| More than about 20 layers | residual connections. Nothing replaces them |
""")

section("Optimizers & learning rates", """
You know which way is downhill. Now: how far do you walk, and do you use what you learned from the last steps? This decides whether training takes an hour or a week, or fails.
""")

ch(2, 'Momentum, RMSProp & Adam', ['3'], {
    'momentum': 'Keeping part of the last step, like a heavy ball that rolls on.',
    'RMSProp': 'An optimizer that divides each slope by its typical size, so every weight gets its own step size.',
    'Adam': 'Momentum and RMSProp together. The most common starting point.',
    'weight decay': 'Shrinking every weight by a tiny percentage at each step.',
    'AdamW': 'Adam with weight decay done right: directly on the weights, not through the slopes.',
}, r"""
#### 🪨 Caveman version
> A light feather turns with every gust of wind. A **heavy stone** rolling down a valley doesn't care about small bumps: it keeps its direction and gets faster.

#### Momentum
In a narrow valley the slope mostly points at the opposite wall. Plain gradient descent zigzags. Average the last slopes, and left and right cancel out, while the steps along the valley add up.
""" + plot("momentum") + r"""
$$
m_t = \beta \, m_{t-1} + g_t
\qquad
\theta_t = \theta_{t-1} - \eta \, m_t
$$

| Symbol | Meaning |
|---|---|
| \(g_t\) | gradient at step \(t\) |
| \(m_t\) | the moving direction: a sum of old gradients that fades; \(m_0 = 0\) |
| \(\beta\) | how much is kept, usually 0.9 |
| \(\theta_t\) | the parameters after step \(t\) |
| \(\eta\) | learning rate |

**How much faster?** If the slope stays the same, \(g_t = g\), put the formula into itself:

$$
m_t = g \, (1 + \beta + \beta^2 + \dots + \beta^{t-1}) = g \, \frac{1 - \beta^t}{1 - \beta} \;\longrightarrow\; \frac{g}{1 - \beta}
$$

With \(\beta = 0.9\) the steps get up to **10 times** as long. So when you switch momentum on, lower the learning rate.

#### One step size for each weight
Some weights get large slopes, others tiny ones. RMSProp divides each slope by its own typical size. Adam does the same *and* uses momentum.
""" + plot("optimizer-race") + r"""
| Optimizer | Adds | Good for | Watch out |
|---|---|---|---|
| SGD | nothing | simple, good to compare with | sensitive to the learning rate |
| SGD + momentum | memory of the direction | networks for images | tune the learning rate |
| RMSProp | own step size per weight | text and sound | no momentum |
| Adam | both | almost anything, quick start | use AdamW if you want weight decay |

#### Adam in numbers
""" + plot("adam-by-hand") + r"""
$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) \, g_t & \hat{m}_t &= \frac{m_t}{1 - \beta_1^t} \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) \, g_t^2 & \hat{v}_t &= \frac{v_t}{1 - \beta_2^t}
\end{aligned}
\qquad
\theta_t = \theta_{t-1} - \eta \, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

| Symbol | Meaning | Usual value |
|---|---|---|
| \(g_t\) | slope of one weight at step \(t\) | |
| \(m_t\) | moving average of the slopes: the direction | starts at 0 |
| \(v_t\) | moving average of the squared slopes: the typical size | starts at 0 |
| \(\beta_1, \beta_2\) | how slowly the averages forget | 0.9 and 0.999 |
| \(\hat{m}_t, \hat{v}_t\) | the averages, corrected for their start | |
| \(\beta_1^t\) | \(\beta_1\) to the power of \(t\) | |
| \(\eta\) | learning rate | 0.001 or less |
| \(\epsilon\) | tiny number against division by zero | \(10^{-8}\) |
| \(\theta_t\) | the weight after step \(t\) | |

**Why the correction?** Both averages start at 0, so at first they are too small. If the slope is always \(g\), then

$$
m_t = (1 - \beta_1) \, g \, (1 + \beta_1 + \dots + \beta_1^{t-1}) = g \, (1 - \beta_1^t)
$$

Dividing by \(1 - \beta_1^t\) gives back exactly \(g\). After the first step \(m_1 = 0.2\), although the slope is 2. The correction makes it 2.

**What to notice:** \(\hat{m} / \sqrt{\hat{v}}\) is about 1 when the slopes agree. So the step is about \(\eta\), **whatever the size of the slope**. When the slopes keep changing sign, \(\hat{m}\) is small and so are the steps.

#### Adam or AdamW
Large weights often mean overfitting, so we want them to shrink a little all the time. There are two ways to say this. For plain SGD they are the same. For Adam they aren't.
""" + plot("adamw") + r"""
$$
\text{Adam + penalty: } g_t = \nabla L + \lambda \theta_{t-1}
\qquad
\text{AdamW: } \theta_t = \theta_{t-1} - \eta \, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda \, \theta_{t-1}
$$

| Symbol | Meaning |
|---|---|
| \(\nabla L\) | gradient of the loss alone |
| \(\lambda\) | strength of the shrinking, often 0.01 to 0.1 for AdamW |
| \(\theta_{t-1}\) | the weight before the step |
| \(\eta, \hat{m}_t, \hat{v}_t, \epsilon\) | as above |

In the first version the penalty is part of the slope, so Adam divides it by \(\sqrt{\hat{v}}\) as well. Weights with large slopes then hardly shrink. AdamW keeps the two apart.

**In practice:** AdamW with a learning rate of about 0.001 for small networks, and 0.0001 or less for large ones, is a good first try. Leave biases and normalization parameters out of the weight decay.

#### 🧠 Remember
- Momentum cancels the zigzag and adds up what stays the same.
- Adam gives each weight its own step size. Steps are about as long as the learning rate.
- Want weight decay? Take AdamW, not Adam with a penalty.
""")

ch(2, 'Learning rate schedules', ['3'], {
    'learning rate schedule': 'A plan for how the learning rate changes during training.',
    'warmup': 'Starting with a tiny learning rate and raising it during the first steps.',
    'cosine decay': 'Lowering the learning rate along a smooth curve, down to almost 0.',
}, r"""
#### 🪨 Caveman version
> Looking for your lost knife, you first walk through the forest in **big steps**. Near the place you go **slowly**. On hands and knees you'd never get there, and running you'd never see it.

If you may tune only one setting, tune the learning rate.

#### Finding a value
Start with a tiny rate and let it grow with every step. For a while nothing happens, then the loss falls, then it explodes. Choose a value clearly below the explosion.
""" + plot("learning-rate-finder") + r"""
$$
\eta_t = \eta_{\min} \left( \frac{\eta_{\max}}{\eta_{\min}} \right)^{t / T}
$$

| Symbol | Meaning |
|---|---|
| \(\eta_t\) | learning rate at step \(t\) |
| \(\eta_{\min}, \eta_{\max}\) | first and last value, for example 0.001 and 10 |
| \(T\) | number of steps of this test, about 100 |

**In practice:** this test takes a minute. Without it, try three values that are a factor of 3 apart, such as 0.0003, 0.001 and 0.003.

#### Schedules
Large steps make fast progress, but they shake. Small steps settle, but they are slow. So use both, one after the other.
""" + plot("schedules") + r"""
$$
\eta_t =
\begin{cases}
\eta_{\max} \, \dfrac{t}{T_w} & t < T_w \quad \text{(warmup)} \\[2ex]
\dfrac{\eta_{\max}}{2} \left( 1 + \cos\left( \pi \, \dfrac{t - T_w}{T - T_w} \right) \right) & t \ge T_w \quad \text{(cosine decay)}
\end{cases}
$$

| Symbol | Meaning |
|---|---|
| \(\eta_t\) | learning rate at step \(t\) |
| \(\eta_{\max}\) | the highest value |
| \(T_w\) | number of warmup steps, often 1% to 10% of all steps |
| \(T\) | number of all steps |
| \(\cos, \pi\) | the cosine function goes from 1 to −1 while its input goes from 0 to \(\pi = 3.14\) |

Why **warmup**? At the start the weights are random, the slopes are large and point anywhere, and Adam's averages know only a few slopes. A large first step can ruin the network for good.

| Schedule | Use it when |
|---|---|
| Constant | quick experiments |
| Divide by 10 at fixed steps | networks for images, the classic recipe |
| Warmup + cosine | the default for large networks |
| Lower when the validation loss stops falling | you don't know how long training will take |

#### Batch size and learning rate
With batches four times as large you take a quarter of the steps per epoch. To get equally far, each step should be longer.
""" + plot("batch-size-scaling") + r"""
$$
\eta_{\text{new}} = \eta \cdot \frac{B_{\text{new}}}{B}
\qquad \text{(for SGD; with Adam often } \eta \cdot \sqrt{B_{\text{new}} / B} \text{)}
$$

| Symbol | Meaning |
|---|---|
| \(\eta, B\) | learning rate and batch size that work now |
| \(\eta_{\text{new}}, B_{\text{new}}\) | the new ones |

Why it works: four small steps of length \(\eta\) with almost the same slope are about one step of length \(4\eta\). Why it ends: "almost the same slope" is only true for short steps. In the picture 4 times is fine, 16 times isn't.

**In practice:** treat the rule as a first guess, add warmup, and check again.

#### 🧠 Remember
- The learning rate is the most important setting. Test values a factor of 3 apart.
- Warm up, go fast, then land softly.
- Larger batch, larger learning rate, up to a limit.
""")

compare(2, 'Side by side: optimizers', ['3'], r"""
Four optimizers train the same small network. First each one gets its best learning rate, then all the others. The second picture matters more in real life, because nobody tells you the best value.
""" + plot("compare-optimizers") + r"""
| | SGD | SGD + momentum | RMSProp | Adam |
|---|---|---|---|---|
| Best learning rate here | 0.3 | 0.1 | 0.01 | 0.01 |
| Loss after 200 steps | 0.09 | **0.02** | 0.04 | 0.03 |
| Rates that work, of 10 (loss below 0.1) | 1 | 2 | 2 | **3** |
| Remembers | nothing | the direction | the size of the slopes | both |
| Extra memory per weight | **0** | 1 number | 1 number | 2 numbers |
| Typical use | – | images, with a schedule | older code | nearly everything, as AdamW |

**What the numbers show**
- **Well tuned, momentum is as good as Adam.** Here it is even a little better.
- **Adam forgives more.** It works with three of the ten rates, plain SGD with one.
- **Never copy a learning rate from one optimizer to another.** With 0.3, the best value of SGD, Adam hardly learns anything.

**How to choose**
- **Don't know yet:** AdamW with 0.001, or 0.0003 for very large networks, plus warmup and cosine decay.
- **Images, and time to tune:** SGD with momentum 0.9 and a schedule. It often generalizes a little better.
- **Memory is short:** the two extra numbers of Adam are the first thing to look at.
""")

section("Generalization", """
A network with a million parameters can learn its examples by heart. Here is what makes it learn the pattern instead.
""")

ch(2, 'Regularization', ['4'], {
    'regularization': 'Everything that keeps a model from memorizing its training examples.',
    'early stopping': 'Ending the training when the validation loss stops getting better.',
    'dropout': 'Switching off random neurons at every training step.',
    'data augmentation': 'Making new training examples by changing old ones in ways that keep the label right.',
    'label smoothing': 'Asking for 90% instead of 100% for the right class, so the network isn\'t pushed to be too sure.',
    'double descent': 'When a larger model first gets worse and then better again.',
}, r"""
#### 🪨 Caveman version
> If one clever hunter always finds the way, the others stop looking. One day he is ill, and everybody is lost. So send out **a different half** of the group every day. Then all of them learn the way.

First, the honest order: **more data beats every trick below**. If you can't get more, continue here.

#### Weight decay and early stopping
Sharp bends around single points need large weights. Make large weights expensive, and the border calms down.
""" + plot("weight-decay") + r"""
$$
L_{\text{total}} = L + \frac{\lambda}{2} \lVert w \rVert^2
\;\;\Rightarrow\;\;
w \leftarrow w - \eta \Big( \frac{\partial L}{\partial w} + \lambda w \Big) = (1 - \eta \lambda) \, w - \eta \frac{\partial L}{\partial w}
$$

| Symbol | Meaning |
|---|---|
| \(L\) | loss on the training data |
| \(\lambda\) | strength of the penalty |
| \(\lVert w \rVert^2\) | sum of all squared weights |
| \(\eta\) | learning rate |
| \((1 - \eta \lambda)\) | the shrinking: a bit less than 1. This is the "decay" |

**Early stopping** is even simpler: keep the weights from the step with the best validation loss. Look again at the spirals of [[The training loop]]. The best network was there long before the end.

#### Dropout
At every training step, each hidden neuron is switched off with probability \(p\). No neuron can rely on one particular neighbor, so they can't team up to memorize an example.
""" + plot("dropout") + r"""
$$
\tilde{h}_j = \frac{r_j}{1 - p} \, h_j
\qquad
r_j = \begin{cases} 1 & \text{with probability } 1 - p \\ 0 & \text{with probability } p \end{cases}
$$

| Symbol | Meaning |
|---|---|
| \(h_j\) | output of hidden neuron \(j\) |
| \(p\) | probability of switching a neuron off, usually 0.1 to 0.5 |
| \(r_j\) | the draw: on or off, new for every example and step |
| \(\tilde{h}_j\) | what is passed on during training |

**Why divide by \(1 - p\)?** Look at all possible draws:
""" + plot("dropout-by-hand") + r"""
$$
\mathbb{E}[\tilde{h}_j] = (1 - p) \cdot \frac{h_j}{1 - p} + p \cdot 0 = h_j
$$

Here \(\mathbb{E}\) is the average over all draws. The next layer sees the same size on average, in training and later. After training, dropout is switched off with `model.eval()`, and nothing else has to change.

**In practice:** dropout helps large dense layers with little data. Together with batch norm it often hurts, because it changes the variance that batch norm measured. Very large language models trained on huge data mostly use little or none.

#### Data augmentation
A digit moved by one pixel is still the same digit. So show it, too.
""" + plot("augmentation") + r"""
$$
L = \frac{1}{n} \sum_{i=1}^{n} \ell\big(f(\tau(x_i)), \, y_i\big)
$$

| Symbol | Meaning |
|---|---|
| \(n\) | number of training examples |
| \(\tau\) | a random change, such as a small shift, new for every step |
| \(x_i, y_i\) | example and its label; the label **stays the same** |
| \(f\) | the network |
| \(\ell\) | loss of one example |

| Data | Safe changes | Dangerous |
|---|---|---|
| Photos | crop, mirror, brighter or darker | mirroring text or road signs |
| Digits | small shifts and turns | a turn by 180° makes a 6 a 9 |
| Sound | background noise, faster or slower | speed, if the label is "fast or slow" |
| Text | other words with the same meaning | anything near "not" |

**The test:** would a person give the changed example the same label? If not, don't do it.

#### Label smoothing
With a target of exactly 100% the logits must grow forever. Label smoothing asks for a little less:

$$
\tilde{y}_k = (1 - \alpha) \, y_k + \frac{\alpha}{K}
$$

| Symbol | Meaning |
|---|---|
| \(y_k\) | 1 for the right class, 0 for the others |
| \(\alpha\) | how much is given away, usually 0.1 |
| \(K\) | number of classes |
| \(\tilde{y}_k\) | the new target. With 10 classes: 0.91 for the right class, 0.01 for each other |

The lowest possible loss is then above 0. So don't compare it with a loss without smoothing.

#### Bigger can be better again
The old rule says: too many parameters, too much memorizing. For networks that is only half of the story.
""" + plot("double-descent") + r"""
$$
\text{peak near: number of parameters} \approx \text{number of training labels to fit}
$$

At the peak there is exactly one way to fit all labels, even the wrong ones, and it needs huge weights. With many more neurons there are countless ways, and training tends to find a calm one with small weights. This model is simple on purpose: the hidden weights are random, and only the last layer is fitted. The same curve has been seen in large networks.

**In practice:** don't be afraid of large networks. Be afraid of large networks without regularization and without a validation set.

#### Why can the validation loss be *lower* than the training loss?
It looks impossible, but it's normal:

| Reason | Explanation |
|---|---|
| Dropout and augmentation | they make training harder, and are off for validation |
| Timing | the training loss is averaged *during* the epoch, the validation loss is measured after it |
| Easier validation data | a different mix, or too few examples |

#### 🧠 Remember
- More data first. Then augmentation, weight decay, early stopping, dropout.
- Dropout divides by \(1 - p\) in training and does nothing afterwards.
- An augmentation must keep the label right.
""")

compare(2, 'Side by side: ways to generalize', ['4'], r"""
All of these make the training a little harder, so that learning by heart doesn't pay. They can be combined, but add them one at a time.

| | What it does | Strength you set | Works best for | Careful |
|---|---|---|---|---|
| More data | the pattern repeats, the noise doesn't | – | everything | costs money and time |
| Data augmentation | changed copies with the same label | how strong the changes are | images, sound | a 6 turned upside down is a 9 |
| Weight decay | pulls all weights toward 0 | 0.01 to 0.1 with AdamW | nearly everything | not for biases and norm layers |
| Dropout | switches off random neurons | 0.1 to 0.5 | large dense layers | switch it off for testing: `eval()` |
| Early stopping | keeps the best moment | patience | small data | looks at the validation set very often |
| Label smoothing | "95% cat" instead of "100% cat" | 0.1 | many classes | the probabilities become too modest |
| Smaller network | less room for noise | layers, neurons | very small data | may be too small for the pattern |

**A good order:** first more data or augmentation, then weight decay, then early stopping, then dropout. Make the network smaller only at the end.
""")

section("Images & transfer learning", """
In a picture, neighbors belong together, and a cat stays a cat wherever it sits. Networks that know this need far fewer parameters. And most of the time, someone has already trained the first part for you.
""")

ch(3, 'Convolution', ['5'], {
    'edge': 'A place in an image where dark turns into bright, or the other way around.',
    'kernel': 'A small table of weights that slides over the image. Also called a *filter*.',
    'convolution': 'Sliding a kernel over an image and computing a weighted sum at every position.',
    'feature map': 'The output of one kernel: a new image that shows where the kernel found its pattern.',
    'channel': 'One layer of an image, such as "red", or one feature map among many.',
    'stride': 'How many pixels the window moves at a time.',
    'padding': 'A border of zeros around the image, so that the window also fits at the rim.',
    'pooling': 'Making a feature map smaller by keeping only the largest value (or the mean) of each block.',
}, r"""
#### 🪨 Caveman version
> You look for a bear in a large valley. You don't learn "bear at the left tree" and "bear at the right tree" separately. You learn **what a bear looks like**, and then move your eyes over the whole valley.

A dense layer has one weight for each pixel. It has to learn a cat in the upper left corner and a cat in the lower right corner as two different things. A convolution learns it **once** and looks everywhere.

#### Convolution, number by number
""" + plot("convolution-by-hand") + r"""
$$
y_{rc} = \sum_{a=0}^{k-1} \sum_{b=0}^{k-1} w_{ab} \; x_{r+a, \, c+b} + \text{bias}
$$

| Symbol | Meaning |
|---|---|
| \(x_{r+a, c+b}\) | pixel in row \(r + a\) and column \(c + b\) of the image |
| \(w_{ab}\) | weight in row \(a\) and column \(b\) of the kernel |
| \(k\) | size of the window, here 3 |
| \(y_{rc}\) | output for the window whose upper left corner is at row \(r\), column \(c\) |
| bias | one number per kernel (0 in the picture) |

It is still the neuron from [[A single neuron]]: a weighted sum plus a bias. Two things are new: it sees **only a small window**, and the **same weights** are used at every position.

#### What kernels find
""" + plot("edge-kernels") + r"""
| Kernel | Weights | Lights up at |
|---|---|---|
| Upright edge | −1 0 1 / −2 0 2 / −1 0 1 | dark on the left, bright on the right |
| Level edge | the same, turned by 90° | dark above, bright below |
| Blur | nine times 1/9 | bright areas, without details |

Before 2012, people designed such kernels by hand. A network learns them, because backpropagation also gives the slope of every kernel weight.

**Color and many kernels.** A color photo has 3 channels, so its kernels have 3 × 3 × 3 weights: they look at all channels at once. A layer with 64 kernels gives 64 feature maps, which are the 64 channels for the next layer.

$$
\text{parameters} = (k \cdot k \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}
$$

| Symbol | Meaning |
|---|---|
| \(k\) | window size |
| \(C_{\text{in}}\) | channels that come in |
| \(C_{\text{out}}\) | number of kernels = channels that go out |
| \(+1\) | the bias of each kernel |

Example: 3 → 64 channels with a 3 × 3 window has \((9 \cdot 3 + 1) \cdot 64 = 1{,}792\) parameters. The size of the image doesn't matter at all.

#### Stride and padding
""" + a.stride_padding() + r"""
$$
o = \left\lfloor \frac{i + 2p - k}{s} \right\rfloor + 1
$$

| Symbol | Meaning |
|---|---|
| \(o\) | width of the output |
| \(i\) | width of the input |
| \(p\) | padding on each side |
| \(k\) | window size |
| \(s\) | stride |
| \(\lfloor \cdot \rfloor\) | round down |

**How we get there:** with padding there are \(i + 2p\) pixels in a row. The window covers \(k\) of them, so it can still move by \(i + 2p - k\) pixels. With steps of \(s\) these are \((i + 2p - k)/s\) moves, rounded down. Add 1 for the start position.

Two cases to know by heart: window 3, padding 1, stride 1 **keeps** the size. Window 3, padding 1, stride 2 **halves** it (32 → 16).

#### Pooling and shifts
Convolution has a nice property: move the image, and the feature map moves along. For the question "*is* there a cat?" we want more: the answer shouldn't move at all.
""" + plot("pooling-shift") + r"""
$$
y_{rc} = \max_{0 \le a, b < s} \; x_{sr + a, \; sc + b}
\qquad
\text{global average: } y = \frac{1}{H W} \sum_{r, c} x_{rc}
$$

| Symbol | Meaning |
|---|---|
| \(x\) | a feature map with \(H\) rows and \(W\) columns |
| \(s\) | size of the block |
| \(y_{rc}\) | largest value of the block in row \(r\), column \(c\) |
| \(a, b\) | position inside the block |

Be careful with the common sentence "pooling makes the network independent of shifts". The picture shows that small blocks help only a little. Full independence comes from the **last** step: one number per map, taken over the whole image. That is why networks for images end with *global average pooling*.

**In practice:** many newer networks use a convolution with stride 2 instead of pooling to make the maps smaller.

#### 🧠 Remember
- A convolution is a neuron with a small window and the same weights everywhere.
- Parameters depend on window and channels, never on the size of the image.
- Output size: (input + 2 · padding − window) / stride, rounded down, plus 1.
""")

ch(3, 'Convolutional networks (CNNs)', ['5'], {
    'CNN': 'Convolutional neural network: a network whose first layers are convolutions.',
    'parameter sharing': 'Using the same weights at many places.',
    'receptive field': 'The part of the input that can influence one output value.',
}, r"""
#### 🪨 Caveman version
> From very close you see fur. One step back: an ear. Another step: a head. Far enough away: **a bear**. Each layer of the network takes one step back.

#### Fewer parameters, better habits
""" + plot("parameter-sharing") + r"""
| | Dense network | CNN |
|---|---|---|
| Parameters | 9,610 | 1,898 |
| Centered digits (1,300 training images) | 97% | 96% |
| Digits moved by up to one pixel | 39% | 49% |

On small, centered digits both are equally good. The difference shows when things **move**, and when images get large: one dense layer with 128 neurons on a 224 × 224 image needs 6.4 million weights, 16 kernels need 144.

This is called an *inductive bias*: the network starts with the belief that neighbors belong together and that a pattern can appear anywhere. For images this belief is right, so it needs less data. For a table of customer data it is wrong.

#### Receptive field
One pixel of the third layer has seen only a small part of the image. Follow it back:
""" + a.receptive_field() + r"""
$$
R_l = R_{l-1} + (k_l - 1) \prod_{j=1}^{l-1} s_j
\qquad R_0 = 1
$$

| Symbol | Meaning |
|---|---|
| \(R_l\) | receptive field after layer \(l\), in pixels of the image |
| \(k_l\) | window size of layer \(l\) |
| \(s_j\) | stride of the earlier layer \(j\) |
| \(\prod\) | product: how many image pixels one step in layer \(l\) means |

**How we get there:** a window of \(k\) covers its first cell and \(k - 1\) further ones. Each of these is one step in the layer below, and one such step means \(\prod s_j\) pixels in the image.

| Layers (window 3) | Strides | Receptive field |
|---|---|---|
| 1 | 1 | 3 |
| 2 | 1, 1 | 5 |
| 3 | 1, 1, 1 | 7 |
| 3 | 2, 2, 2 | 1 + 2 + 4 + 8 = **15** |

Three layers with window 3 see as much as one with window 7. But they need \(3 \cdot 9 = 27\) weights instead of 49, and they have two more bends in between. That is why small windows won.

#### What a trained network sees
""" + plot("feature-maps") + r"""
In large networks the pattern is always similar: the first layers find edges and colors, the middle ones textures and corners, the last ones parts such as wheels and eyes.

#### From LeNet to today
| Network | Year | The one idea |
|---|---|---|
| LeNet | 1998 | convolution, pooling, repeat: reads digits on checks |
| AlexNet | 2012 | much larger, ReLU, dropout, trained on graphics cards |
| VGG | 2014 | only 3 × 3 windows, but many layers |
| ResNet | 2015 | shortcuts: 50 to 152 layers |
| EfficientNet | 2019 | grow depth, width and image size together |
| ViT | 2020 | cut the image into patches and treat them like words ([[Attention & transformers]]). Needs more data |
| ConvNeXt | 2022 | a CNN with the training recipe of ViT: just as good |

**In practice:** for a normal image task, start with a pretrained ResNet or ConvNeXt. Chapter 17 shows how.

#### 🧠 Remember
- Same weights everywhere: fewer parameters, less data, and patterns are found at any place.
- Deeper layers see more of the image. Check that the receptive field covers your object.
- Several small windows beat one large window.
""")

ch(3, 'Transfer learning', ['5'], {
    'pretraining': 'Training a network first on a large, general data set.',
    'transfer learning': 'Using what a network learned on one task for another task.',
    'fine-tuning': 'Continuing the training of a pretrained network on your own data, usually with a small learning rate.',
    'frozen layer': 'A layer whose weights are not changed during training.',
}, r"""
#### 🪨 Caveman version
> Whoever can track deer learns to track goats **in a day**. Eyes, patience, reading the ground: all of that is already there. Only the shape of the hoof is new.

#### Learning from few examples
A network learned the digits 0 to 6. Now it must learn 7, 8 and 9 from a handful of examples. There are three ways to do it.
""" + plot("transfer-learning") + r"""
| Labeled images per class | From scratch | Frozen + new last layer | Fine-tuned |
|---|---|---|---|
| 1 | 38% | **45%** | 42% |
| 20 | 77% | **81%** | 80% |
| 50 | **89%** | 85% | **89%** |

These are small networks and a small task, so the gain is small, too. With photos and a network pretrained on a million images it is far larger. But the pattern is the same:

| Your data | Do this | Why |
|---|---|---|
| Very few examples | freeze everything, train a new last layer | few new weights, little to memorize |
| Some thousand | fine-tune the last layers, then all of them | the features may adapt |
| Very many, or a very different kind of image | fine-tune everything, or train from scratch | old features help less |

$$
\theta_{\text{start}} = \theta_{\text{pretrained}}
\qquad
\eta_{\text{old layers}} \approx \tfrac{1}{10} \, \eta_{\text{new layer}}
$$

| Symbol | Meaning |
|---|---|
| \(\theta_{\text{start}}\) | the weights with which your training begins |
| \(\theta_{\text{pretrained}}\) | the weights from the large data set |
| \(\eta\) | learning rate, smaller for layers that already know something |

```python
from torchvision.models import resnet50, ResNet50_Weights

model = resnet50(weights=ResNet50_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False                         # freeze everything
model.fc = nn.Linear(model.fc.in_features, 5)       # new last layer for 5 classes, not frozen
```

Two traps: scale your images **exactly** like the pretraining did (`ResNet50_Weights.DEFAULT.transforms()`), and keep the batch norm of frozen layers in `eval()` mode.

**Does it always help?** No. When we pretrained on centered digits 0 to 4 only and tested on 5 to 9, starting from scratch was *better*. If the first task is too narrow, its features miss what the second one needs. This is called *negative transfer*.

#### Forgetting
Nothing in gradient descent protects old knowledge. Train on new data only, and the old skill is overwritten.
""" + plot("forgetting") + r"""
| Remedy | How |
|---|---|
| Mix in old data | the most reliable one: some old examples in every batch |
| Smaller learning rate, fewer steps | slows forgetting down, doesn't stop it |
| Freeze layers, or add small new parts | old weights can't change |
| Keep testing the old task | so that you notice |

**In practice:** the same happens when you fine-tune a language model on your documents: it may get worse at everything else.

#### 🧠 Remember
- Start from a pretrained network whenever a fitting one exists.
- Few examples: freeze. More examples: fine-tune with a small learning rate.
- New training overwrites old knowledge. Mix old data in, and keep testing it.
""")

compare(3, 'Side by side: networks for images', ['5'], r"""
Four ways to classify pictures. What changes from left to right is how much the network knows *before* it sees your first example.

| | MLP | CNN from scratch | Pretrained CNN | Pretrained ViT |
|---|---|---|---|---|
| Knows before training | nothing | neighbors belong together, shifts don't matter | edges, textures, shapes | the same, plus relations across the whole picture |
| Parameters | most, one per pixel and neuron | few, shared by all places | millions, but frozen at first | tens of millions and more |
| Examples you need | very many | thousands per class | **10 to 100 per class** | 10 to 100 per class |
| A shifted cat | is something new | mostly the same | the same | mostly the same |
| Use it for | tables, not pictures | unusual pictures: 1 channel, radar, tiny ones | the default | large data, strong hardware |

**How to choose**
- **Ordinary photos:** always start with a pretrained network, and train only the new last layer first.
- **More than some hundred examples per class:** also fine-tune the upper layers, with a small learning rate.
- **Pictures that look like nothing on the internet:** compare pretrained and from scratch. Pretrained often still wins.
""")

section("Sequences & attention", """
Text, sound and time series have an order, and their length changes. First words must become numbers. Then there are two ways to read them: one after the other with a memory, or all at once.
""")

ch(3, 'Embeddings', ['6'], {
    'token': 'A piece of text with its own number: a word, or a part of a word.',
    'one-hot vector': 'A vector of zeros with a single 1 that marks which token is meant.',
    'embedding': 'A learned vector that stands for a token. Similar tokens get similar vectors.',
    'cosine similarity': 'How closely two vectors point in the same direction: 1 = same, 0 = unrelated, −1 = opposite.',
}, r"""
#### 🪨 Caveman version
> You don't know the word *wug*. But people say "**feed the wug**", "**the wug sleeps**", "**our wug is ill**". Now you know enough: it's some kind of animal. A word is known by its neighbors.

A network needs numbers. Numbering the words 1, 2, 3 isn't enough: is "dog" (3) more than "cat" (2)? Every word gets its own **vector** instead.

#### An embedding is a table lookup
""" + a.embedding_lookup() + r"""
$$
e_t = o_t^\top E = \text{row } t \text{ of } E
$$

| Symbol | Meaning |
|---|---|
| \(t\) | number of the token |
| \(o_t\) | its one-hot vector: 1 at place \(t\), otherwise 0 |
| \(E\) | the embedding table: one row per token. Its numbers are ordinary weights and are learned |
| \(e_t\) | the embedding of token \(t\) |

A vocabulary of 50,000 tokens with 768 numbers each makes 38 million weights. In small language models this table is a large part of the whole network.

Embeddings aren't only for words. Users, products, cities: everything with a long list of categories can get a learned vector.

#### Learning from neighbors
Take a text and give the network a simple job: *here is a word, guess its neighbors*. To do this well, words with the same neighbors must get similar vectors.
""" + plot("embedding-training") + r"""
$$
p(c \mid t) = \frac{e^{e_t^\top u_c}}{\sum_{k=1}^{V} e^{e_t^\top u_k}}
\qquad
\cos(a, b) = \frac{a^\top b}{\lVert a \rVert \, \lVert b \rVert}
$$

| Symbol | Meaning |
|---|---|
| \(p(c \mid t)\) | probability that word \(c\) is a neighbor of word \(t\) |
| \(e_t\) | embedding of word \(t\) (above the fraction line, the first \(e\) is the number 2.718…) |
| \(u_c, u_k\) | second vector of the words \(c\) and \(k\), used only for the guess |
| \(V\) | number of words in the vocabulary |
| \(a, b\) | any two vectors |
| \(a^\top b\) | dot product: multiply place by place, then add |
| \(\lVert a \rVert\) | length of \(a\) |

It is simply softmax with cross-entropy from [[Output layers & loss functions]]: a classifier with one class per word. This is the idea of **word2vec** (2013).

| Kind of embedding | "bank" in "river bank" and "bank account" |
|---|---|
| Static (word2vec) | the same vector both times |
| From a language model | two different vectors, because the sentence is read as well |

#### 🧠 Remember
- An embedding is a row of a learned table.
- Words with the same neighbors end up close together.
- Compare embeddings by direction (cosine similarity), not by length.
""")

ch(3, 'RNNs & LSTMs', ['6'], {
    'sequence': 'Data with an order, such as words in a sentence or measurements over time.',
    'RNN': 'Recurrent neural network: it reads a sequence step by step and keeps a summary of what it has read.',
    'hidden state': 'The summary an RNN carries from one step to the next.',
    'unrolling': 'Drawing an RNN as a long chain, with one copy per step. All copies share the same weights.',
    'LSTM': 'Stands for *long short-term* memory: an RNN with gates that protect what it remembers.',
    'gate': 'A number between 0 and 1 that decides how much passes through.',
    'cell state': 'The protected memory inside an LSTM.',
}, r"""
#### 🪨 Caveman version
> Listen to a long story and keep only **one small note** in your hand. After each sentence you rewrite the note. Soon the beginning is gone. Unless you decide, sentence by sentence, **what may be erased**.

#### Reading step by step
An RNN reads one token at a time. It mixes the new token with its old hidden state and gets a new hidden state. The weights are the same at every step, so it can read a sequence of any length.
""" + plot("rnn-by-hand") + r"""
$$
h_t = \tanh(U x_t + W h_{t-1} + b)
$$

| Symbol | Meaning |
|---|---|
| \(t\) | step in the sequence |
| \(x_t\) | input at step \(t\), such as a word vector |
| \(h_t\) | hidden state after step \(t\); \(h_0 = 0\) |
| \(U\) | weights for the input (0.5 in the picture) |
| \(W\) | weights for the old hidden state (0.8 in the picture) |
| \(b\) | bias |

#### Why it forgets
Training an RNN means unrolling it and using backpropagation through all steps. So we are back in [[Vanishing & exploding gradients]]: a product with one factor per step.

$$
\frac{\partial h_T}{\partial h_1} = \prod_{t=2}^{T} \text{diag}\big(1 - h_t^2\big) \, W
$$

| Symbol | Meaning |
|---|---|
| \(h_T\) | the last hidden state |
| \(h_1\) | the first one |
| \(1 - h_t^2\) | slope of tanh at step \(t\), never more than 1 |
| \(\text{diag}\) | writes these slopes into a table, one for each number of the state |
| \(W\) | the same weights at **every** step |

A deep network has a different \(W\) in each layer, so large and small factors can balance. An RNN multiplies by the same \(W\) again and again: it is either too small or too large.
""" + plot("rnn-memory") + r"""
#### Gates
The LSTM has a second memory, the cell state. Nothing is multiplied by \(W\) there. Three gates decide what to erase, what to write and what to show.
""" + a.lstm_gates() + r"""
$$
\begin{aligned}
f_t &= \text{sigmoid}(W_f [x_t, h_{t-1}] + b_f) &\text{forget gate} \\
i_t &= \text{sigmoid}(W_i [x_t, h_{t-1}] + b_i) &\text{input gate} \\
o_t &= \text{sigmoid}(W_o [x_t, h_{t-1}] + b_o) &\text{output gate} \\
\tilde{c}_t &= \tanh(W_c [x_t, h_{t-1}] + b_c) &\text{the new idea} \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t &\text{the belt} \\
h_t &= o_t \odot \tanh(c_t) &\text{what is shown}
\end{aligned}
$$

| Symbol | Meaning |
|---|---|
| \([x_t, h_{t-1}]\) | input and old hidden state, written one after the other |
| \(W_f, W_i, W_o, W_c\) | weights of the four parts, with their biases \(b_f, b_i, b_o, b_c\) |
| \(f_t, i_t, o_t\) | the gates: numbers from 0 (closed) to 1 (open) |
| \(\tilde{c}_t\) | suggestion for new content |
| \(c_t\) | cell state |
| \(h_t\) | hidden state, which the rest of the network sees |
| \(\odot\) | multiply place by place |

**Why this helps.** Along the belt, one step back only means multiplying by the forget gate:

$$
\frac{\partial c_T}{\partial c_1} \approx \prod_{t=2}^{T} f_t
$$

(\(\approx\), because the gates also depend a little on the old state.) The network can *learn* to keep \(f_t\) near 1 for things that matter. Compare it with the shortcut of [[Residual connections]]: a sum instead of a rewrite. A common trick is to start the bias \(b_f\) at 1 or 2, so that the gates are open at first.

#### The proof
""" + plot("recall-task") + r"""
| | RNN | LSTM |
|---|---|---|
| Memory | rewritten at every step | kept, unless a gate opens |
| Parameters | 1 × | 4 × |
| Useful memory | about 10 to 20 steps | some hundred steps |
| In parallel? | no: step 5 needs step 4 | no |

The **GRU** is a smaller cousin with two gates and no separate cell state. It is often just as good.

**In practice:** for text, the design of the next chapter has replaced both. LSTMs are still used for small models on devices and for signals that arrive one by one.

#### 🧠 Remember
- An RNN carries one summary along and rewrites it at every step.
- The same weights at every step make its slopes vanish or explode.
- Gates let an LSTM protect its memory. The belt only sees "times gate, plus new".
""")

ch(3, 'Attention & transformers', ['6'], {
    'encoder': 'The part of a network that reads the input and turns it into vectors.',
    'decoder': 'The part that produces the output, step by step.',
    'attention': 'Looking at all positions at once and collecting information from those that fit.',
    'query, key and value': 'Three vectors for each position: what it is looking for, what it has to offer, and the content it hands over.',
    'self-attention': 'Attention within one sequence: every token looks at the other tokens of the same text.',
    'transformer': 'A network built from self-attention and small MLPs, without any recurrence.',
}, r"""
#### 🪨 Caveman version
> You shall retell a long story. **From memory**, you lose half of it. But if the storyteller sits next to you, you can ask at any moment: "What was the name of the river?" Attention is asking, instead of remembering.

#### The bottleneck
""" + a.bottleneck() + r"""
Before attention, translation worked like this: one RNN reads the sentence, its last hidden state is handed over, and a second RNN writes the translation. One vector of fixed size had to hold everything. Long sentences got worse and worse.

#### The calculation, number by number
Think of a library. The **query** is your question. The **keys** are the labels on the shelves. The **values** are the books. You compare your question with every label, and you take a bit of each book, depending on how well its label fits.
""" + plot("attention-by-hand") + r"""
$$
\text{Attention}(Q, K, V) = \text{softmax}\left( \frac{Q K^\top}{\sqrt{d}} \right) V
$$

$$
\text{for one query:}\quad
a_j = \frac{e^{q^\top k_j / \sqrt{d}}}{\sum_{l=1}^{n} e^{q^\top k_l / \sqrt{d}}}
\qquad
\text{answer} = \sum_{j=1}^{n} a_j v_j
$$

| Symbol | Meaning |
|---|---|
| \(q\) | the query of one position |
| \(k_j, v_j\) | key and value of position \(j\) |
| \(n\) | number of positions; \(l\) runs over them in the sum |
| \(q^\top k_j\) | dot product: how well question and label fit |
| \(d\) | how many numbers a query or key has |
| \(a_j\) | share of attention for position \(j\); all shares add up to 1 |
| \(Q, K, V\) | all queries, keys and values as tables, one row per position |

**Why divide by \(\sqrt{d}\)?** The dot product is a sum of \(d\) products. If all numbers have spread 1, the sum has variance \(d\) ([[Weight initialization]]). Without the division, large scores push the softmax into its flat region: one share is 1, all others are 0, and the slope is almost 0.

Where do \(q\), \(k\) and \(v\) come from? From the vectors of the tokens, each multiplied by its own learned table of weights: \(Q = X W_Q\), \(K = X W_K\), \(V = X W_V\), where \(X\) has one row per token.

#### Nobody tells it where to look
A small model learns to write a sequence backwards. It isn't told that output 1 needs input 8. It finds out.
""" + plot("attention-map") + r"""
#### What a transformer adds
| Part | What it does | You know it from |
|---|---|---|
| Self-attention | tokens exchange information | this chapter |
| Small MLP | each token is processed on its own | [[Hidden layers & depth]] |
| Shortcuts around both | a direct road for the slopes | [[Residual connections]] |
| Layer norm or RMS norm | keeps numbers at a good size | [[Normalization]] |
| Information about the position | attention alone doesn't know the order | |

| | RNN / LSTM | Transformer |
|---|---|---|
| Way from word 1 to word 100 | 99 steps | 1 step |
| Training | one step after the other | all positions at once |
| Cost for \(n\) tokens | grows with \(n\) | attention grows with \(n^2\) |
| Writing text | token by token | also token by token |

The second line changed the field. Parallel training made it possible to use thousands of chips, and with them far more data. The foundations notebook continues here: several attentions side by side, positions, and how text is written.

#### 🧠 Remember
- Attention = compare the query with all keys, turn scores into shares, add up the values.
- It removes the bottleneck: every word is one step away.
- Transformers train in parallel, but attention costs grow with the square of the length.
""")

compare(3, 'Side by side: RNN, LSTM and attention', ['6'], r"""
The network reads 12 random symbols. Only then does it hear the question: "which one was at place 5?" So it can't know in advance what to remember.
""" + plot("compare-sequences") + r"""
| | RNN | LSTM | Attention |
|---|---|---|---|
| Right after 3,000 steps | 65% | 62% | **100%** |
| The last symbol | 94% | 97% | **100%** |
| 6 symbols back | 66% | 54% | **100%** |
| The first symbol | 49% | 90% | **100%** |
| Memory | one vector for everything | the same, protected by gates | keeps all symbols |
| Path to an old symbol | through every step | through every step, but open gates | **one step** |
| Computing in parallel | no | no | **yes** |
| Cost for \(n\) symbols | grows with \(n\) | grows with \(n\) | grows with \(n^2\) |
| Knows the order | by reading | by reading | only from added positions |

**What the numbers show**
- **It is not only about forgetting.** All 12 symbols must fit into 32 numbers, and both memories are too crowded.
- **The LSTM is not simply better than the RNN.** It learned to protect the first symbol and pays with the middle ones.
- **Attention doesn't have to remember.** It looks back when the question comes.

**How to choose**
- **Text:** a pretrained transformer.
- **A stream of data on a small device, one value at a time:** an LSTM or a GRU. Its memory never grows.
- **Very long sequences:** attention gets expensive. Look for versions that compare only some of the pairs.
""")

section("Generative & self-supervised models", """
No labels here. Three kinds of networks learn to **make** new data, and one learns useful descriptions by comparing.
""")

ch(4, 'Autoencoders & VAEs', ['7'], {
    'autoencoder': 'A network that squeezes its input into a few numbers and rebuilds it from them.',
    'latent space': 'The map of these few numbers. Every point on it stands for a possible input.',
    'VAE': 'Variational autoencoder: an autoencoder whose map has no holes, so you can create new examples from it.',
    'KL divergence': 'A number for how different two probability distributions are. 0 means equal.',
}, r"""
#### 🪨 Caveman version
> Describe a face in **two words**, and let a friend draw it. If the drawing looks right, the two words were well chosen. Nobody had to tell you which words are good. The drawing tells you.

#### Autoencoder
The label is the input itself. In the middle there is a narrow place, so the network can't simply copy. It must find out what matters.
""" + plot("autoencoder") + r"""
$$
z = f(x) \qquad \hat{x} = g(z) \qquad L = \lVert x - \hat{x} \rVert^2
$$

| Symbol | Meaning |
|---|---|
| \(x\) | the input, here 64 pixels |
| \(f\) | encoder |
| \(z\) | the few numbers in the middle, here 2 |
| \(g\) | decoder |
| \(\hat{x}\) | the rebuilt input |
| \(\lVert \cdot \rVert^2\) | sum of the squared differences |

| Used for | How |
|---|---|
| Finding odd cases | train on normal examples only. What is rebuilt badly is unusual |
| Removing noise | noisy picture in, clean picture as the target |
| Smaller pictures for other networks | programs that create images work in such a latent space |

#### Variational autoencoder
Can we *create* digits by choosing a random point on the map? With a plain autoencoder we don't know where to choose. The map may have any size and any holes. The VAE makes two changes:

1. The encoder doesn't give a point but a small **bell**: a center \(\mu\) and a spread \(\sigma\). The decoder gets a random point from it. So the surroundings must make sense, too.
2. A penalty (the **KL divergence**) pulls all bells toward one standard bell around 0. So the map stays compact.
""" + plot("vae-latent") + r"""
#### Its loss, number by number
""" + plot("vae-by-hand") + r"""
$$
L = \underbrace{\lVert x - \hat{x} \rVert^2}_{\text{rebuild well}} + \beta \cdot \underbrace{\frac{1}{2} \sum_{j=1}^{d} \left( \mu_j^2 + \sigma_j^2 - 1 - \ln \sigma_j^2 \right)}_{\text{KL: stay close to the standard bell}}
\qquad
z_j = \mu_j + \sigma_j \, \varepsilon_j
$$

| Symbol | Meaning |
|---|---|
| \(x, \hat{x}\) | input and rebuilt input |
| \(d\) | how many numbers the latent space has |
| \(\mu_j, \sigma_j\) | center and spread for number \(j\), given by the encoder |
| \(\varepsilon_j\) | random number from the standard bell (center 0, spread 1) |
| \(z_j\) | the drawn point |
| \(\beta\) | weight of the penalty |

**The reparameterization trick.** "Draw a random number" has no slope, so backpropagation would end there. The trick: draw \(\varepsilon\) *outside* and compute \(z = \mu + \sigma \varepsilon\). Now \(z\) is an ordinary calculation: its slope is 1 for \(\mu\), and \(\varepsilon\) for \(\sigma\).

**Where the KL formula comes from.** The KL divergence is the average of \(\ln q(z) - \ln p(z)\), over points drawn from \(q\). Here \(q\) is the bell of the example, and \(p\) the standard bell:

$$
\ln q(z) = -\ln \sigma - \frac{(z - \mu)^2}{2\sigma^2} - \ln\sqrt{2\pi}
\qquad
\ln p(z) = -\frac{z^2}{2} - \ln\sqrt{2\pi}
$$

Now take the average over \(z\) from \(q\). By definition the mean of \((z - \mu)^2\) is \(\sigma^2\), and the mean of \(z^2\) is \(\mu^2 + \sigma^2\):

$$
\text{KL} = -\ln \sigma - \frac{1}{2} + \frac{\mu^2 + \sigma^2}{2} = \frac{1}{2} \left( \mu^2 + \sigma^2 - 1 - \ln \sigma^2 \right)
$$

**Why this sum of two parts?** We want to make the data as probable as possible under our model, that is \(\ln p(x)\) as large as possible. That can't be computed directly, but there is a lower bound for any \(q\):

$$
\ln p(x) \;\ge\; \mathbb{E}_{z \sim q}\big[\ln p(x \mid z)\big] - \text{KL}\big(q(z) \,\Vert\, p(z)\big)
$$

| Symbol | Meaning |
|---|---|
| \(p(x)\) | probability our model gives to the example \(x\) |
| \(p(x \mid z)\) | probability of \(x\) when it is decoded from \(z\). For bell-shaped noise its logarithm is minus the squared error, up to constants |
| \(\mathbb{E}_{z \sim q}\) | average over points \(z\) drawn from \(q\) |
| \(q(z), p(z)\) | bell of the example, and the standard bell |

How we get there: write \(p(x)\) as the average of \(p(x \mid z) \, p(z) / q(z)\) over \(z \sim q\), and use that the logarithm of an average is at least the average of the logarithms (Jensen's inequality). Pushing the bound up is the same as pushing our loss down.

**In practice:** VAE pictures are a bit blurry, because the squared error likes averages. Sometimes the decoder ignores \(z\) and KL goes to 0. Then make \(\beta\) smaller, or raise it slowly from 0.

#### 🧠 Remember
- An autoencoder learns without labels: the input is the target.
- A VAE turns points into small bells and pulls them together, so you can draw new examples.
- Loss = rebuild error + KL. The draw is moved outside, so slopes can pass.
""")

ch(4, 'GANs', ['7'], {
    'GAN': 'Generative adversarial network: two networks that train against each other.',
    'generator': 'The forger: it turns random numbers into fake examples.',
    'discriminator': 'The detective: it says how likely an example is real.',
    'mode collapse': 'When the generator only makes a few kinds of examples and ignores the rest.',
}, r"""
#### 🪨 Caveman version
> A **forger** paints cave art, a **detective** checks it. Whenever the detective finds a mistake, the forger learns from it. Whenever a fake slips through, the detective learns. In the end, both are masters, and nobody can tell what is real.

#### The game
Nobody has to define what a "good picture" is. The detective learns it.
""" + plot("gan-training") + r"""
$$
\min_G \max_D \;\; \mathbb{E}_{x}\big[\ln D(x)\big] + \mathbb{E}_{z}\big[\ln\big(1 - D(G(z))\big)\big]
$$

| Symbol | Meaning |
|---|---|
| \(x\) | a real example |
| \(z\) | random numbers, the input of the forger |
| \(G(z)\) | the fake it makes from them |
| \(D(\cdot)\) | how sure the detective is that something is real, from 0 to 1 |
| \(\mathbb{E}_x, \mathbb{E}_z\) | average over real examples, and over random inputs |
| \(\min_G \max_D\) | the detective makes this number large, the forger makes it small |

One round of training has two steps:
1. **Detective:** show it real and fake examples, with the labels 1 and 0. Ordinary cross-entropy.
2. **Forger:** make fakes, send them through the detective, and change *only the forger* so that the detective says "real". The slope passes through the detective like through any other layer.

**In practice** the forger maximizes \(\ln D(G(z))\) instead of minimizing \(\ln(1 - D(G(z)))\). Both want the same, but the second one is flat when the fakes are still bad, exactly when the forger needs a push.

**What is the best possible detective?** Fix the forger and look at one point. Let \(a\) be how often real examples appear there, and \(b\) how often fakes do. The detective chooses \(D\) to maximize \(a \ln D + b \ln(1 - D)\). Slope zero:

$$
\frac{a}{D} - \frac{b}{1 - D} = 0
\;\;\Rightarrow\;\;
\boxed{D^* = \frac{a}{a + b}}
$$

| Symbol | Meaning |
|---|---|
| \(a, b\) | density of real and of fake examples at this point |
| \(D\) | the detective's answer there |
| \(D^*\) | the best answer |

If the fakes are perfect, \(a = b\) everywhere, and the best detective can only say **50%**. That is where both curves in the picture end.

So "the loss of the forger goes down" says little: it only means it is winning against *this* detective. Look at the fakes.

#### Mode collapse
The forger isn't asked to paint *everything*. If one kind of fake works well, why learn another one?
""" + plot("mode-collapse") + r"""
Here collapse was provoked with a forger that learns too fast. In large GANs it happens on its own often enough.

| Remedy | Idea |
|---|---|
| Balance the two | equal or slower learning rate for the forger |
| Show the detective whole groups of examples | "all your pictures look the same" becomes visible |
| Wasserstein loss | the detective gives a score instead of a probability, so the slope never goes flat |
| Another method | the one of the next chapter doesn't have this problem |

GANs need only **one** pass to make a picture. Where speed counts, such as in live video or upscaling, they are still used.

#### 🧠 Remember
- Two networks, one game. The detective is the loss function, and it is learned.
- The best detective against perfect fakes says 50%.
- Watch out for mode collapse: check the *variety* of the examples, not only their quality.
""")

ch(4, 'Diffusion models', ['7'], {
    'diffusion model': 'A network that learns to remove noise. Starting from pure noise, it creates new examples step by step.',
    'noise schedule': 'The plan for how much noise is added at each step.',
    'denoising': 'Removing noise.',
    'guidance': 'Pushing the result more strongly toward the wanted description.',
}, r"""
#### 🪨 Caveman version
> Drop ink into water, and it spreads until everything is gray. Nobody can put it back **in one move**. But if you learned to undo **one tiny moment** of spreading, you can do it a thousand times in a row.

#### Adding noise
The first half needs no learning. Take an example and add a little noise, again and again.
""" + plot("diffusion-forward") + r"""
$$
x_t = \sqrt{1 - \beta_t} \; x_{t-1} + \sqrt{\beta_t} \; \varepsilon_t
$$

| Symbol | Meaning |
|---|---|
| \(x_0\) | the clean example |
| \(x_t\) | the example after \(t\) steps of noise |
| \(\beta_t\) | how much noise step \(t\) adds: a small number from the noise schedule |
| \(\varepsilon_t\) | fresh random noise with spread 1 |

#### Jump to any step
To train, we don't want to walk through all steps every time. We don't have to:
""" + plot("diffusion-by-hand") + r"""
$$
\boxed{\; x_t = \sqrt{\bar{\alpha}_t} \; x_0 + \sqrt{1 - \bar{\alpha}_t} \; \varepsilon \;}
\qquad
\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)
$$

| Symbol | Meaning |
|---|---|
| \(\bar{\alpha}_t\) | "alpha bar": what is left of the signal (squared) after \(t\) steps. 1 at the start, almost 0 at the end |
| \(s\) | runs over all steps up to \(t\) |
| \(\varepsilon\) | one single random noise with spread 1 |

**How we get there.** Two steps in a row give

$$
x_2 = \sqrt{(1 - \beta_1)(1 - \beta_2)} \; x_0 + \sqrt{(1 - \beta_2)\beta_1} \; \varepsilon_1 + \sqrt{\beta_2} \; \varepsilon_2
$$

Two independent bells add up to one bell, and their variances add: \((1 - \beta_2)\beta_1 + \beta_2 = 1 - (1 - \beta_1)(1 - \beta_2) = 1 - \bar{\alpha}_2\). So both noises together are like *one* noise with this variance. Repeat this for every further step.

**Training** is then surprisingly simple: take an example, choose a random step \(t\), mix in noise, and ask the network *which noise was it?*

$$
L = \mathbb{E}_{x_0, t, \varepsilon} \; \big\lVert \varepsilon - \varepsilon_\theta(x_t, t) \big\rVert^2
$$

| Symbol | Meaning |
|---|---|
| \(\mathbb{E}_{x_0, t, \varepsilon}\) | average over examples, steps and noise |
| \(\varepsilon_\theta(x_t, t)\) | the network with the weights \(\theta\): it sees the noisy example and the step, and guesses the noise |

A plain regression with squared error. No opponent, no balance: that is why diffusion models train so much more calmly than GANs.

#### Walking back
""" + plot("diffusion-reverse") + r"""
$$
x_{t-1} = \frac{1}{\sqrt{1 - \beta_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \, \varepsilon_\theta(x_t, t) \right) + \sqrt{\beta_t} \; \xi
$$

| Symbol | Meaning |
|---|---|
| \(x_t, x_{t-1}\) | the example before and after one step back |
| \(\varepsilon_\theta(x_t, t)\) | the guessed noise |
| \(\xi\) | a little fresh noise (none in the last step) |
| \(\beta_t, \bar{\alpha}_t\) | from the noise schedule, as above |

Why not remove all noise in one go? In the middle of the noise, many pictures are possible, and the network's guess points to their **average**. A small step in that direction, then a new look, and the picture slowly decides what it wants to be.

#### Text to image
The network gets the text as an additional input. To make it follow the text more closely, compute the noise twice, with and without the text, and exaggerate the difference (*classifier-free guidance*):

$$
\tilde{\varepsilon} = \varepsilon_{\text{without}} + w \, (\varepsilon_{\text{with}} - \varepsilon_{\text{without}})
$$

| Symbol | Meaning |
|---|---|
| \(\varepsilon_{\text{with}}, \varepsilon_{\text{without}}\) | guessed noise with and without the text |
| \(w\) | guidance strength. 1 = normal, 5 to 8 is common. More: closer to the text, less variety |
| \(\tilde{\varepsilon}\) | the noise that is removed |

| | VAE | GAN | Diffusion |
|---|---|---|---|
| Training | calm | hard to balance | calm |
| Quality | a bit blurry | sharp | sharp |
| Variety | high | may collapse | high |
| Passes for one example | 1 | 1 | 20 to 1,000 (shortened versions: 1 to 8) |

Large image generators combine them: a VAE makes the picture smaller, the diffusion runs in its latent space, and the decoder makes it large again (*latent diffusion*).

#### 🧠 Remember
- Adding noise is a formula. Removing it is learned.
- The network guesses the noise: a simple regression.
- Good and varied, but slow: many passes for one picture.
""")

ch(4, 'Self-supervised & contrastive learning', ['7'], {
    'self-supervised learning': 'Learning from unlabeled data, with a task that the data itself can check.',
    'contrastive learning': 'Learning by pulling matching pairs together and pushing all others apart.',
    'positive pair': 'Two things that belong together, such as two views of the same image, or a photo and its caption.',
    'temperature': 'A number that divides the scores before the softmax. Small values make the shares sharper.',
    'zero-shot classification': 'Sorting examples into classes that were never trained, by comparing them with a description.',
}, r"""
#### 🪨 Caveman version
> Nobody names the animals for you. But when you see the **same bear from two sides**, you know it's one bear. After a thousand walks you can tell all animals apart. You only don't know what they are called.

Labels are expensive, data is cheap. So invent a task for which the data brings its own answers:

| Task | The answer is in the data | Example |
|---|---|---|
| Guess the next token | the text goes on | GPT |
| Fill the gap | the hidden word is known | BERT |
| Rebuild hidden parts of an image | the full image is there | masked autoencoder |
| Which two belong together? | you made the pair yourself | SimCLR, CLIP |

#### Pull together, push apart
Change an image twice at random: two views, one **positive pair**. The network gives every view a vector. Partners should be similar, all others different.
""" + plot("contrastive") + r"""
Why isn't "pull partners together" enough? Because the easiest solution would be the *same* vector for everything. In the first steps you can see it: all similarities are near 1. Pushing the others away prevents this collapse.

#### The loss as a table
The same idea works with photos and texts. That is **CLIP**: one encoder for images, one for texts, trained with 400 million pairs from the web.
""" + plot("contrastive-by-hand") + r"""
$$
L = -\frac{1}{n} \sum_{i=1}^{n} \ln \frac{e^{s_{ii} / \tau}}{\sum_{j=1}^{n} e^{s_{ij} / \tau}}
\qquad
s_{ij} = \cos(u_i, v_j)
$$

| Symbol | Meaning |
|---|---|
| \(n\) | number of pairs in the batch |
| \(u_i\) | vector of image \(i\) |
| \(v_j\) | vector of text \(j\) |
| \(s_{ij}\) | their cosine similarity |
| \(s_{ii}\) | similarity of a true pair: the diagonal of the table |
| \(\tau\) | temperature, often about 0.01 to 0.1 |

Look closely: it is softmax with cross-entropy again. The question is "which of these \(n\) texts belongs to this photo?", and the right class is the diagonal. CLIP computes it once per row and once per column and takes the mean.

| Setting | Too small | Too large |
|---|---|---|
| Batch size \(n\) | few wrong partners, the task is too easy | needs a lot of memory |
| Temperature \(\tau\) | only the hardest mistakes count; wrong labels hurt | all shares alike, nothing is learned |
| Strength of the image changes | both views are nearly equal: too easy | the views no longer show the same thing |

**What it is good for**
- **Zero-shot classification:** write "a photo of a cat" and "a photo of a dog", turn both into vectors, and choose the one closest to the photo. No training on cats or dogs needed.
- **Search:** find images by text, or similar documents. The embedding models behind search in documents are trained this way.
- **A good start** for fine-tuning when you have few labels.

#### 🧠 Remember
- Self-supervised: the data brings its own answers.
- Contrastive loss = cross-entropy over the question "who is my partner?".
- Without pushing others away, everything collapses into one point.
""")

compare(4, 'Side by side: generative models', ['7'], r"""
Eight separate groups of points, and three networks of about the same size that shall make more of them. One question is quality: do the new points lie near a group? The other is variety: is every group there?
""" + plot("compare-generators") + r"""
| | VAE | GAN | Diffusion |
|---|---|---|---|
| New points near a group | 76% | **93%** | 88% |
| Runs that found all 8 groups | **4 of 4** | 2 of 4 | **4 of 4** |
| Good after | 4,000 steps, then nearly flat | **2,000 steps** | still getting better at 16,000 |
| Calls of the network for one result | **1** | **1** | 40 here, often 20 to 50 |
| Training | calm, one loss | a game, can tip over | calm, one loss |
| Typical weakness | blurry: points between the groups | forgets part of the data | slow to create |
| Gives you a map of the data | **yes** | no | no |
| Use it for | compression, first stage of image generators | speed, sharpening pictures | images, sound, video |

**What the numbers show**
- **The VAE leaves a mist.** Its decoder is smooth, so on the way from one group to the next it must cross the gap.
- **The GAN is sharp and quick, but you can't rely on it.** Two of four runs ended without one of the groups, and the loss doesn't tell you.
- **Diffusion takes its time** and gets nearly everything right.

This is a toy in two dimensions, with tiny networks. The three characters are the same for pictures, the numbers are not.

**And contrastive learning?** It doesn't create anything. It learns descriptions: which pictures, or which picture and text, belong together. Image generators use it to understand your text.
""")

section("Training in practice", """
The theory is done. Now it has to fit into memory, finish in time, and be repaired when it doesn't learn.
""")

ch(4, 'Efficient training', ['8'], {
    'GPU': 'A chip that does thousands of simple calculations at the same time. Its own memory is limited.',
    'FP16': 'A number format with 16 bits: small and fast, but it can\'t store very small or very large numbers.',
    'bfloat16': 'Another 16-bit format: the range of 32-bit numbers, but fewer digits. Short: bf16.',
    'mixed precision': 'Using 16-bit numbers for most calculations and 32-bit numbers where it matters.',
    'loss scaling': 'Multiplying the loss by a large number, so that small slopes don\'t become 0 in FP16.',
    'gradient accumulation': 'Adding up the slopes of several small batches before taking one step.',
    'gradient checkpointing': 'Storing only a few results of the forward pass and computing the others again when needed.',
    'data parallelism': 'Several GPUs with a copy of the model each. Every one works on a part of the batch.',
    'distillation': 'Training a small model (the student) to imitate a large one (the teacher).',
}, r"""
#### 🪨 Caveman version
> The mammoth is too heavy for one hunter. You can **cut it into pieces**, walk several times, call friends, or carry **only the meat**. The mammoth gets home in every case. What you pay with differs.

#### Number formats
Fewer bits mean less memory and more speed. But how many bits does a slope need?
""" + plot("mixed-precision") + r"""
| Format | Bits | Smallest positive number | Largest | Digits | Notes |
|---|---|---|---|---|---|
| FP32 | 32 | about \(10^{-45}\) | \(3 \cdot 10^{38}\) | about 7 | the safe choice |
| FP16 | 16 | \(6 \cdot 10^{-8}\) | 65,504 | about 3 | needs loss scaling |
| bfloat16 | 16 | about \(10^{-40}\) | \(3 \cdot 10^{38}\) | about 2 | no loss scaling; the default on newer GPUs |

$$
\frac{\partial (S \cdot L)}{\partial w} = S \cdot \frac{\partial L}{\partial w}
$$

| Symbol | Meaning |
|---|---|
| \(S\) | the loss scale, for example 65,536 |
| \(L\) | the loss |
| \(w\) | any weight |

So multiply the loss by \(S\), run the backward pass, and divide the slopes by \(S\) before the step. If a slope becomes infinite, skip the step and halve \(S\). PyTorch does this for you:

```python
with torch.autocast("cuda", dtype=torch.bfloat16):    # no scaler needed with bf16
    loss = loss_fn(model(x), y)
loss.backward()
optimizer.step()
```

The weights themselves stay in FP32. Otherwise a tiny step would be lost: in FP16, \(1 + 0.0004\) is still 1.

#### Where the memory goes
""" + plot("memory-by-hand") + r"""
$$
\text{memory} \approx \underbrace{4P}_{\text{weights}} + \underbrace{4P}_{\text{slopes}} + \underbrace{8P}_{\text{Adam}} + \underbrace{B \cdot A}_{\text{activations}}
$$

| Symbol | Meaning |
|---|---|
| \(P\) | number of parameters; each number has 4 bytes in FP32 |
| \(B\) | batch size |
| \(A\) | bytes of stored results (*activations*) per example: all layer outputs that the backward pass needs |

So training needs at least **16 bytes per parameter**. Using a finished model in 16 bits needs 2.

| Out of memory? | Saves | Costs |
|---|---|---|
| bf16 | half of the activations | nothing, usually it is faster |
| Smaller batch + **gradient accumulation** | activations | nothing per example; more passes per step |
| **Gradient checkpointing** | most of the activations | about 30% more time |
| Freeze layers | slopes and Adam | the model adapts less |
| More GPUs | depends on the method | money, exchange of data |

Gradient accumulation gives *the same* slope as one large batch, if you divide the loss by the number of parts:

```python
for i, (x, y) in enumerate(loader):
    loss = loss_fn(model(x), y) / 4          # 4 small batches = 1 step
    loss.backward()                          # slopes add up
    if (i + 1) % 4 == 0:
        optimizer.step()
        optimizer.zero_grad()
```

One exception: batch norm still sees only the small batches.

#### Many GPUs
""" + a.data_parallel() + r"""
$$
g = \frac{1}{G} \sum_{r=1}^{G} g_r
$$

| Symbol | Meaning |
|---|---|
| \(G\) | number of GPUs |
| \(g_r\) | gradient of GPU number \(r\), from its part of the batch |
| \(g\) | the average that everybody uses |

| If … | then |
|---|---|
| the model fits on one GPU | data parallelism (`DistributedDataParallel`) |
| the model fits, but slopes and Adam don't | share them out over the GPUs (ZeRO, FSDP) |
| a single layer doesn't fit | cut the layers themselves into pieces |

With more GPUs the total batch grows. So think of the learning rate ([[Learning rate schedules]]).

#### Distillation
A large network is good, but slow. Let it teach a small one. Its answers contain more than the label: "a 1, but it looks a little like an 8".
""" + plot("distillation") + r"""
$$
L = \tau^2 \cdot \text{KL}\Big( \text{softmax}\big(z^{T} / \tau\big) \,\Big\Vert\, \text{softmax}\big(z^{S} / \tau\big) \Big)
$$

| Symbol | Meaning |
|---|---|
| \(z^{T}, z^{S}\) | logits of the teacher and of the student |
| \(\tau\) | temperature, often 2 to 5: makes the shares softer, so small similarities become visible |
| \(\tau^2\) | makes up for the smaller slopes at a high temperature |
| \(\text{KL}\) | KL divergence: how far the student's shares are from the teacher's |

Usually the normal loss with the true labels is added. In the picture, the student learns from 100 images and reaches 94% instead of 89%.

#### 🧠 Remember
- Training needs about 16 bytes per parameter, plus activations that grow with the batch.
- Out of memory: bf16 first, then a smaller batch with accumulation, then checkpointing.
- Soft answers of a teacher teach more than bare labels.
""")

ch(4, 'Debugging a network', ['8'], {
    'learning curve': 'A plot of the loss over the training steps.',
    'baseline': 'The simplest reasonable solution. Every model has to beat it.',
    'gradient boosting': 'A method for tables: many small decision rules in a row, each one correcting the mistakes of those before.',
}, r"""
#### 🪨 Caveman version
> The fire doesn't burn. Don't throw everything on it at once. **First** check if the wood is dry. Then the air. Then the spark. **One thing at a time**, or you'll never know what it was.

Networks fail silently. A wrong label, a forgotten line, a mixed-up column: there is no error message, only a result that is a little worse. So you need a method.

#### Reading the curves
""" + plot("curve-gallery") + r"""
$$
L_{\text{first}} \approx \ln K
$$

| Symbol | Meaning |
|---|---|
| \(L_{\text{first}}\) | loss before the first step |
| \(K\) | number of classes: 2.30 for 10 classes, 0.69 for 2 |

| Symptom | Look here first |
|---|---|
| First loss is much larger than \(\ln K\) | initialization of the last layer, unscaled inputs |
| Loss stays at \(\ln K\) | labels don't fit the inputs, learning rate 0 or far too large, everything frozen |
| Loss becomes `NaN` | learning rate, logarithm of 0, overflow in FP16 |
| Training good, validation bad | overfitting, or the two sets are prepared differently |
| Both good, live use bad | live data looks different, forgotten `eval()`, validation examples also in the training set |
| Loss moves in waves | no shuffling |

#### Overfit one batch first
The best test in deep learning takes one minute: **train on the same 16 examples again and again.** A healthy network learns them by heart, and the loss goes to 0. If it doesn't, there is a bug, and more data or a larger model won't help.
""" + plot("one-batch") + r"""
Here the bug is a softmax that is applied twice. The loss can't fall below \(-\ln \frac{e}{e + 9} = 1.46\) for 10 classes, because the second softmax gets numbers between 0 and 1 only. Look at the right side: the accuracy looks normal. Without this test you'd never find out.

#### The checklist
In this order, one change at a time:

1. **Look at the data.** Print 20 examples *as the network gets them*, together with their labels.
2. **Fix the randomness:** a fixed seed, so two runs can be compared.
3. **Build a baseline:** always guess the most common class. Then a simple model.
4. **Check the first loss** against \(\ln K\).
5. **Overfit one batch.** The loss must go to 0.
6. **Start small and standard:** a known architecture, Adam or AdamW with 0.001 (0.0003 for transformers), no regularization.
7. **Find the learning rate.**
8. **Make it overfit** on all training data. This proves that the model is large enough.
9. **Now regularize:** more data, augmentation, weight decay, dropout, early stopping.
10. **Tune the rest**, and use the test set once, at the end.

Watch these numbers during training: both losses, the length of the gradient, the learning rate, and the share of silent neurons.

#### Which network for which data
| Data | Start with | Why |
|---|---|---|
| **Tables** (customers, sales, sensors) | **gradient boosting**, not a network | usually better with less work, up to about 100,000 rows and often beyond |
| Images | pretrained CNN or vision transformer, fine-tuned | edges and shapes are already learned |
| Text | a pretrained transformer | nobody starts from zero here |
| Sound | a spectrogram (a picture of the sound) + CNN, or a pretrained transformer | |
| Time series | simple statistics, gradient boosting; then small networks | short series don't feed a large network |
| Networks of friends, molecules | graph neural network | neighbors matter, there is no fixed order |
| Creating images | diffusion | quality and variety |
| Finding objects in images | a detection network such as YOLO, pretrained | gives boxes, not only a class |

#### Where the formulas come from
| Formula | Idea | Chapter |
|---|---|---|
| slope = share − truth | logarithm and softmax cancel | [[Output layers & loss functions]] |
| backpropagation | chain rule, from the end to the start | [[Backpropagation]] |
| variance 2/n | variances add up, ReLU removes half | [[Weight initialization]] |
| slope of batch norm | mean and spread depend on all examples | [[Normalization]] |
| 1 / (1 − β) | sum of \(1 + \beta + \beta^2 + \dots\) | [[Momentum, RMSProp & Adam]] |
| 1 / (1 − p) in dropout | the average must stay the same | [[Regularization]] |
| output size, receptive field | count the positions of the window | [[Convolution]], [[Convolutional networks (CNNs)]] |
| memory of RNN and LSTM | product of \(W\), or product of gates | [[RNNs & LSTMs]] |
| KL of two bells, bound of the VAE | average of a difference of logarithms | [[Autoencoders & VAEs]] |
| best detective | slope zero at each point | [[GANs]] |
| jump to any noise level | variances add up | [[Diffusion models]] |

#### A good answer in an interview
"Your training loss doesn't go down. What do you do?"
1. **Say your order first:** data, first loss, one batch, learning rate, then the model.
2. **Give the test for each step**, not only the guess: "I would overfit one batch. If that fails, it is a bug and not a matter of tuning."
3. **Name numbers:** \(\ln K\), learning rate 0.001, gradient length.
4. **Say when you wouldn't use a network at all.** This shows more experience than any architecture.

#### 🧠 Remember
- Check the first loss, then overfit one batch, then tune.
- Change one thing at a time, and compare with a baseline.
- For most tables, gradient boosting is the honest answer.
""")

compare(4, 'Side by side: what to do when it is slow, large or stuck', ['8'], r"""
Look for your problem on the left, and try the remedies from left to right.

| Problem | First | Then | At last |
|---|---|---|---|
| Out of memory in training | mixed precision | gradient accumulation, smaller batches | gradient checkpointing: slower, but saves most |
| Training takes too long | mixed precision, faster data loading | larger batches with a larger learning rate | several GPUs |
| Too slow or too large in use | smaller number formats | distillation into a small network | another architecture |
| Loss doesn't fall | check the first loss, overfit one batch | learning rate | initialization, normalization |
| Loss becomes `NaN` | smaller learning rate, clipping | loss scaling, or bf16 instead of FP16 | look for a division by 0 or a log of 0 |
| Training good, validation bad | more data, augmentation | weight decay, early stopping | a smaller network |
| Validation good, live use bad | is `eval()` set? Same preparation of the data? | compare live inputs with training inputs | collect new examples |

| Remedy | Saves memory | Saves time | Costs |
|---|---|---|---|
| Mixed precision | about half | up to 3 times faster | nearly nothing with bf16 |
| Gradient accumulation | yes | no | more steps for one update |
| Gradient checkpointing | a lot | no, about 30% slower | computing twice |
| Several GPUs | no, each holds a copy | nearly by their number | a larger total batch |
| Distillation | **in use** | **in use** | a second training |
""")

NOTEBOOK = {
    "intro": """
Start here if you've never built a neural network, or if you use them without knowing what happens inside. The course begins with the smallest building block and ends with programs that create images, and with the question why a network sometimes just doesn't learn. Each chapter adds one idea on top of the previous ones. Click a chapter to open it. Every section ends with a comparison. New words are explained in a box at the top of the chapter where they first appear, and never used before that.

Nearly all pictures are computed: small networks are really trained, most of them on 1,797 handwritten digits, and the numbers you see are their real results. Every formula is followed by a table that explains each symbol in it.
""",
    "everyday": ["weight", "batch", "linear", "depth", "layer", "pixel", "channel", "sequence", "gate", "guidance", "stride", "momentum"],  # ordinary words elsewhere
    "sections": book.sections,
    "chapters": book.chapters,
}
