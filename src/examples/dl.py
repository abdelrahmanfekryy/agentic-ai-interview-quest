EXAMPLES = {
"20 linear layers and forgets": r"""
**Try it:** 20 layers become one.

```python
net = nn.Sequential(*[nn.Linear(2, 2) for _ in range(20)])
b = net(torch.zeros(1, 2))                 # what comes out for the input 0
W = (net(torch.eye(2)) - b).T              # what each input adds

x = torch.randn(5, 2)
torch.allclose(net(x), x @ W.T + b, atol=1e-6)   # True
```

120 parameters, but the same abilities as one layer with 6. Put `nn.ReLU()` between the layers, and the last line becomes `False`.
""",

"Match each task to the usual output layer": r"""
The same three scores, 2, 1 and −1, read in two ways:

| Score | Softmax: "which **one**?" | Sigmoid: "which **ones**?" |
|---|---|---|
| 2 | 71% | 88% |
| 1 | 26% | 73% |
| −1 | 4% | 27% |
| **sum** | 100% (rounded) | 188% |

With softmax, the second class loses *because* the first one is strong. With sigmoids, an article can be 88% politics **and** 73% sports.
""",

"A small computational graph": r"""
PyTorch agrees:

```python
x = torch.tensor(2., requires_grad=True)
y = torch.tensor(3., requires_grad=True)
a = x * y          # 6
b = a + x          # 8
L = b ** 2         # 64
L.backward()
x.grad, y.grad     # tensor(64.), tensor(32.)
```

**Check it by nudging:** with \(x=2.01\) you get \(a=6.03\), \(b=8.04\) and \(L=64.64\). The change is 0.64 for a nudge of 0.01, so the slope is about **64**.
""",

"kept from the forward pass": r"""
**A dense layer** with 1,000 inputs and 1,000 neurons, batch size 256, 4 bytes per number:

| | Numbers | Memory |
|---|---|---|
| Weights and biases | about 1 million | 4 MB |
| Kept inputs | 256 × 1,000 | 1 MB |
| Kept sums | 256 × 1,000 | 1 MB |

For a dense layer, the weights are the larger part. **A convolution** is the opposite: 64 kernels of 3 × 3 on 64 channels have 37,000 parameters (0.15 MB). But their output on 224 × 224 pixels for 256 images has 822 million numbers: **3.3 GB**, for one layer.
""",

"30-layer network with sigmoid": r"""
30 layers with 64 neurons, one backward pass, real numbers:

| Design | Gradient length, first layer | Last layer |
|---|---|---|
| sigmoid, Xavier | 0.000000000000000000005 | 0.12 |
| ReLU, He | 0.79 | 2.3 |
| ReLU, He, residual connections | 3.9 | 24 |

With sigmoid, the first layer gets \(4.5\cdot10^{-21}\). At a learning rate of 0.001, its weights wouldn't change visibly in the age of the universe.
""",

"Match each symptom to the fix": r"""
**Clipping by hand:** a gradient of (300, 400) has the length \(\sqrt{300^2+400^2}=500\). With a limit of 1 it becomes (0.6, 0.8): the same direction, length 1.

```python
loss.backward()
length = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # returns 500.0
optimizer.step()
```

Log `length` at every step. A healthy run shows a calm line. Spikes tell you about trouble *before* the loss does.
""",

"image classifier with batch norm": r"""
**One neuron**, trained on values around 5 with a spread of about 2. Two requests arrive, with the values 7 and 9:

| Mode | 7 becomes | 9 becomes |
|---|---|---|
| `eval()`: running averages (mean 4.94, variance 3.61) | 1.08 | 2.14 |
| Each one normalized with itself | 0 | 0 |

PyTorch refuses to normalize a single number in training mode: `ValueError: Expected more than 1 value per channel when training`. **Images are more dangerous:** one image has thousands of pixels per channel, so there is no error, only bad answers.

```python
model.eval()
with torch.no_grad():
    answer = model(image[None])
```
""",

"residual connections and initialization": r"""
**The same 1 in numbers:** five blocks, and the layers of each have a slope of only 0.1.

- without shortcuts: \(0.1^5=0.00001\)
- with shortcuts: \(1.1^5=1.61\)

**The original observation** (He et al., 2015, on small photos): the training error of a plain 56-layer network was *higher* than that of a 20-layer one. With shortcuts it was the other way around, and even 110 layers could be trained.
""",

"falls nicely for 200 steps": r"""
What a log of such a run looks like (example numbers):

| Step | Loss | Gradient length |
|---|---|---|
| 180 | 0.61 | 1.2 |
| 195 | 0.58 | 1.9 |
| 200 | 0.60 | **14** |
| 203 | 3.90 | **870** |
| 205 | NaN | NaN |

The gradient warns you at step 200, the loss only at 203. To find the first operation that creates a NaN:

```python
with torch.autograd.detect_anomaly():     # slow: only for debugging
    loss = loss_fn(model(x), y)
    loss.backward()
```
""",

"batch size 32 to a larger machine": r"""
100,000 examples, 10 epochs:

| Batch | Steps per epoch | Steps in total | Learning rate |
|---|---|---|---|
| 32 | 3,125 | 31,250 | 0.1 |
| 512 | 195 | 1,950 | 0.1 × 16 = 1.6 |

With 1,950 steps at 0.1, the network covers about 1/16 of the way. With warmup over the first 5% of the steps, the rate climbs from 0 to 1.6 in about 100 steps.

**From the notebook:** on small digits, 4 times the batch with 4 times the rate gave the same curve. 16 times the rate was unstable.
""",

"AdamW preferred over Adam": r"""
**An experiment:** weights that start at 1 and get only random noise as gradients, for 200 steps (mean of 300 runs). Ideally all shrink by the same share.

| | Weights with small gradients (0.01) | Weights with large gradients (1) |
|---|---|---|
| `Adam(weight_decay=0.01)` | 0.86 | **1.00** |
| `AdamW(weight_decay=1.0)` | 0.82 | 0.82 |

With Adam, the weight with the large gradients doesn't shrink at all. With AdamW, both lose 18%. (The two settings mean different things, so their values can't be compared. Look at the difference *within* each row.)
""",

"Match each optimizer to what it does": r"""
Two weights, constant slopes of 10 and 0.1, learning rate 0.01. The first steps:

| Optimizer | Step of weight 1 | Step of weight 2 |
|---|---|---|
| SGD | 0.1 | 0.001 |
| SGD + momentum 0.9, after many steps | 1.0 | 0.01 |
| Adam | 0.01 | 0.01 |

SGD: 100 times the slope, 100 times the step. Adam: **both weights move equally fast**, because each slope is divided by its own typical size. That helps when layers have very different gradient sizes.
""",

"each statement about regularization": r"""
```python
drop = nn.Dropout(p=0.2)
drop(torch.ones(10))   # 0.00 1.25 1.25 0.00 1.25 1.25 1.25 1.25 1.25 1.25
drop.eval()
drop(torch.ones(10))   # 1 1 1 1 1 1 1 1 1 1
```

**Label smoothing** with 10 classes and 0.1: the target is 0.91 for the right class and 0.01 for each other.

| Model | Normal loss | Smoothed loss |
|---|---|---|
| Extremely sure (score 20, others 0) | 0.00 | **1.80** |
| Says exactly 0.91 and 9 × 0.01 | 0.09 | **0.50**, the minimum |

Being too sure is punished. That's the purpose.
""",

"photos of road signs": r"""
```python
from torchvision.transforms import v2

signs = v2.Compose([
    v2.RandomRotation(5),
    v2.RandomResizedCrop(64, scale=(0.9, 1.0)),
    v2.ColorJitter(brightness=0.3, contrast=0.3),
    # no RandomHorizontalFlip: "turn left" would become "turn right"
])
```

**Do this before every training:** save 50 augmented images with their labels and look at them. If *you* can't name the right label, the network can't either.
""",

"validation loss is lower than the training loss": r"""
Three numbers for the same epoch (example):

| Measured how | Loss |
|---|---|
| Training loss from the log (dropout on, mean over the epoch) | 0.62 |
| Validation loss | 0.48 |
| Training set again, in `eval()` mode, after the epoch | **0.41** |

A fair comparison is the last row with the second one: 0.41 < 0.48. Everything is normal.
""",

"A color image of 64 × 64 pixels": r"""
```python
conv = nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2)
conv(torch.zeros(1, 3, 64, 64)).shape             # torch.Size([1, 32, 32, 32])
sum(p.numel() for p in conv.parameters())         # 2432
```

**For comparison:** a dense layer from the same input to the same number of outputs would need \(12{,}288\cdot32{,}768\approx403\) **million** weights.
""",

"800 labeled photos of machine parts": r"""
```python
weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
for p in model.parameters():
    p.requires_grad = False
model.fc = nn.Linear(2048, 6)              # the only part that learns: 12,294 parameters

prepare = weights.transforms()             # the same size and scaling as in the pretraining
optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3)
```

Of about 23.5 million parameters, only 12,294 learn at first. **Second phase:** unfreeze `model.layer4` with a rate of 1e-4 and compare the validation score. With 800 photos, use 5-fold cross-validation: 160 validation photos alone are a rough estimate.
""",

"cat in the lower right corner": r"""
**Move the pattern, and the answer moves along:**

```python
conv = nn.Conv2d(1, 1, 3, padding=1)
pattern = torch.rand(4, 4)
a = torch.zeros(1, 1, 12, 12); a[0, 0, 1:5, 1:5] = pattern      # upper left
b = torch.zeros(1, 1, 12, 12); b[0, 0, 7:11, 6:10] = pattern    # lower right

A, B = conv(a), conv(b)
torch.allclose(A[0, 0, 1:5, 1:5], B[0, 0, 7:11, 6:10], atol=1e-6)   # True
A.max() == B.max()                       # both 0.2679: with global pooling the position is gone
```
""",

"Match each design to its typical property": r"""
How far is word 1 from word 100?

| Design | Steps in between | If each step keeps 95% |
|---|---|---|
| RNN | 99 | \(0.95^{99}\approx0.6\%\) |
| LSTM with the forget gate at 0.99 | 99 | \(0.99^{99}\approx37\%\) |
| Attention | 1 | 95% |

The gate value isn't fixed: the LSTM *learns* to keep it near 1 for what matters.
""",

"one summary vector from the encoder": r"""
**One look back, by hand.** Three encoder states: (1, 0), (0, 2), (1, 1). The query of the decoder is (0, 2).

| State | Score \(q^\top k/\sqrt2\) | Share |
|---|---|---|
| (1, 0) | 0.00 | 5% |
| (0, 2) | 2.83 | **77%** |
| (1, 1) | 1.41 | 19% |

The mix is \(0.05\cdot(1,0)+0.77\cdot(0,2)+0.19\cdot(1,1)\approx(0.23,\ 1.72)\): mostly the second state. For the next output word there's a new query, and with it a new mix.
""",

"NOT be done for all positions": r"""
**A text of 1,000 tokens:**

| | Passes through the network |
|---|---|
| Training on it | 1 (all 1,000 predictions at once) |
| Writing it | 1,000 |

The mask that makes training in parallel honest, for 4 tokens (1 = may look):

```
token 1:  1 0 0 0
token 2:  1 1 0 0
token 3:  1 1 1 0
token 4:  1 1 1 1
```

When writing, a cache keeps the keys and values of earlier tokens, so each pass only computes the new one.
""",

"typical strength and weakness": r"""
**Which one would you take?**

| Task | Choice | Why |
|---|---|---|
| Product photos from a text | latent diffusion | quality and variety count, a few seconds are fine |
| Making video calls sharper, 30 images per second | GAN | one pass, there's no time for 20 |
| Finding unusual sensor data | autoencoder or VAE | what is rebuilt badly is unusual |
| "Show me photos of a red bridge" | CLIP | photo and text land on the same map |
""",

"always the same three": r"""
**Measure the variety.** Sort 1,000 fakes with a classifier (example with 10 digits):

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Real data | 10% | 11% | 10% | 10% | 10% | 9% | 10% | 10% | 10% | 10% |
| Fakes | 0% | **61%** | 0% | 0% | 0% | 0% | 0% | **38%** | 0% | 1% |

Each fake may look perfect. The table shows that eight digits are missing. (1 and 7 are typical: simple strokes, easy to fake.)
""",

"statement about diffusion models": r"""
The classic schedule with 1,000 steps (\(\beta\) from 0.0001 to 0.02):

| Step \(t\) | Signal left, \(\bar\alpha_t\) | Picture × | Noise × |
|---|---|---|---|
| 1 | 0.9999 | 1.00 | 0.01 |
| 100 | 0.897 | 0.95 | 0.32 |
| 500 | 0.079 | 0.28 | 0.96 |
| 1,000 | 0.00004 | 0.01 | 1.00 |

**One training step in full:**

```python
t = torch.randint(0, 1000, (len(x0),))
noise = torch.randn_like(x0)
a = alpha_bar[t].view(-1, 1, 1, 1)
xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
loss = F.mse_loss(model(xt, t), noise)
```
""",

"out of GPU memory at batch size 64": r"""
**Proof that it's the same gradient:**

```python
F.cross_entropy(net(X), Y).backward()                       # 64 examples at once
big = [p.grad.clone() for p in net.parameters()]
net.zero_grad()

for x, y in zip(X.split(16), Y.split(16)):                  # 4 × 16
    (F.cross_entropy(net(x), y) / 4).backward()

all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(big, net.parameters()))   # True
```

If you forget the `/ 4`, the gradient is 4 times too large: the same as a learning rate 4 times too large with plain SGD.
""",

"stuck at a loss of 2.30": r"""
**The one-batch test** on 16 random examples, 300 steps, three versions of the same network:

| Version | First loss | Loss after 300 steps | Meaning |
|---|---|---|---|
| Correct | 2.38 | **0.0002** | the training works |
| Wrong parameters in the optimizer | 2.38 | **2.38** | nothing is updated |
| Softmax applied twice | 2.31 | **1.46** | learns, but hits a wall |

```python
before = [p.clone() for p in model.parameters()]
train_one_step()
print([not torch.equal(a, b) for a, b in zip(before, model.parameters())])   # all True?
```
""",

"Your training loss doesn't go down": r"""
**A real-looking story in three minutes:**

1. First loss for 10 classes: 2.31. That fits \(\ln10\), so scaling and output are fine.
2. One batch of 16: the loss stops at **1.46** instead of 0. So it's a bug.
3. 1.46 is no accident: \(-\ln\frac{e}{e+9}=1.46\) is the lowest loss when softmax is applied twice, with 10 classes.
4. In the code: `nn.Softmax()` as the last layer *and* `CrossEntropyLoss`. Remove the first one.
5. One batch: 0.0002. Full training: the loss falls.

The accuracy with the bug was 95%, almost normal. Only the one-batch test showed it.
""",

"which customers will cancel": r"""
**A comparison for the CEO** (example numbers, same split by time):

| Model | Found among the 500 called | Training | Work |
|---|---|---|---|
| Call at random | 40 | – | – |
| Rule: "no login for 30 days" | 130 | – | 1 hour |
| Gradient boosting | 215 | 2 minutes | 3 days |
| Neural network | 211 | 40 minutes, GPU | 3 weeks |
| Boosting + embeddings of the support emails | **238** | 5 minutes | 1 more week |

Deep learning is in the best solution, but at the place where it's strong: reading text.
""",
}
