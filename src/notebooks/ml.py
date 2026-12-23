from anim_ml import plot

C = []


def ch(level, title, practice, terms, md):
    C.append({"id": str(len(C) + 1), "level": level, "title": title, "practice": practice, "terms": terms, "md": md})

# ─────────────────────────────────────────────── 1 · Zero
ch(0, 'Learning from examples', ['1'], {
    'model': 'A program that learned from examples instead of being written rule by rule.',
    'feature': 'One known fact about an example, such as the size of a house. Usually one column of a table.',
    'label': 'The right answer that belongs to an example, such as the price the house was sold for.',
    'parameter': 'A number inside the model that learning adjusts, like the slope of a line.',
    'training': 'The phase in which the model adjusts its parameters to fit the examples.',
    'loss': 'A single number that says how wrong the model is. Training tries to make it smaller.',
    'regression': 'Predicting a number, such as a price.',
    'classifier': 'A model that predicts a category, such as spam or not spam.',
    'vector': 'A list of numbers, for example all features of one example.',
    'log': 'Short for *logarithm*: it turns products into sums, and small probabilities into large negative numbers.',
}, r"""
#### 🪨 Caveman version
> You throw spears at a target. Each throw lands somewhere, and you measure **how far off** it was. Then you change your arm a little and throw again. Learning = throw, measure, adjust.

#### Two kinds of learning
| | You have | Example |
|---|---|---|
| **Supervised** | features **and** labels | predict a price, detect spam |
| **Unsupervised** | only features | find groups of similar customers |

#### Learning as loss minimization
A model is a machine with knobs. A **loss** says how wrong it is for one setting of the knobs. Learning is nothing more than turning the knobs until the loss is as low as it gets.
""" + plot("loss-minimization") + r"""
$$
\hat{\theta} = \arg\min_{\theta} \frac{1}{n} \sum_{i=1}^{n} \ell\left(y_i, f_\theta(x_i)\right)
$$

| Symbol | Meaning |
|---|---|
| \(\hat{\theta}\) | the learned parameters |
| \(\theta\) | any setting of the parameters (the knobs) |
| \(\arg\min\) | "the value that makes what follows smallest" |
| \(n\) | number of training examples |
| \(i\) | index of one example |
| \(x_i, y_i\) | its features and its true answer |
| \(f_\theta(x_i)\) | the model's prediction for it |
| \(\ell\) | loss of a single prediction, such as the squared error |


#### 🧠 Remember
- A model has parameters; training turns them until the loss is as low as possible.
- Predicting a number is regression; predicting a category needs a classifier.
- The loss is what you optimize. What you report to people may be another number.
""")

# ─────────────────────────────────────────────── 2 · Zero
ch(0, 'Walking downhill', ['1'], {
    'gradient': 'The slope of the loss in every direction. It points uphill, so you walk the other way.',
    'gradient descent': 'Learning by taking many small steps downhill on the loss.',
    'learning rate': 'How long each step is.',
    'epoch': 'One full pass over all training examples.',
    'standard deviation': 'The typical distance of the values from their average.',
    'feature scaling': 'Bringing all features to a similar size, so that none dominates just because of its unit.',
}, r"""
#### 🪨 Caveman version
> You stand on a hill in **thick fog** and want to reach the valley. You can't see it, but you can feel with your feet which way goes down. Take a step, feel again, repeat.

#### Gradient descent
You stand on a hill in fog and feel only the slope under your feet. Step downhill, feel again, repeat. The **learning rate** is the length of the step.
""" + plot("gradient-descent") + r"""
$$
\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)
$$

| Symbol | Meaning |
|---|---|
| \(\theta_t\) | parameters after step \(t\) |
| \(t\) | step number |
| \(\eta\) | learning rate, a positive number |
| \(L(\theta_t)\) | loss over the training data at these parameters |
| \(\nabla L(\theta_t)\) | gradient: the vector of slopes, pointing uphill |

**In practice:** loss that explodes or becomes `NaN` means \(\eta\) is too large; loss that barely moves means it is too small. Try values a factor of 3 apart.

#### Batch, mini-batch and stochastic
The exact slope needs every row. A handful of random rows gives a rough slope that is right *on average* and far cheaper, so many rough steps beat a few perfect ones.
""" + plot("sgd") + r"""
$$
\theta_{t+1} = \theta_t - \eta \frac{1}{\lvert B_t \rvert} \sum_{i \in B_t} \nabla \ell_i(\theta_t)
$$

| Symbol | Meaning |
|---|---|
| \(\theta_t\) | parameters after step \(t\) |
| \(\eta\) | learning rate |
| \(B_t\) | the random rows picked for step \(t\) (the batch) |
| \(\lvert B_t \rvert\) | how many rows that is |
| \(\nabla \ell_i(\theta_t)\) | gradient of the loss of row \(i\) alone |

**In practice:** with a constant \(\eta\) the noisy versions circle the minimum and never settle; lower \(\eta\) over time. One pass over all rows is an **epoch**.

#### Feature scaling
If one feature is in thousands and another in fractions, the loss becomes a narrow canyon. Steps bounce between its walls. Scaling makes the canyon a round bowl, where downhill points at the goal.
""" + plot("feature-scaling") + r"""
$$
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}
$$

| Symbol | Meaning |
|---|---|
| \(z_{ij}\) | scaled value of feature \(j\) in row \(i\) |
| \(x_{ij}\) | its raw value |
| \(\mu_j\) | mean of feature \(j\) in the *training* data |
| \(\sigma_j\) | standard deviation of feature \(j\) in the *training* data |

| Needs scaling | Does not |
|---|---|
| Everything that uses slopes or distances (most methods until chapter 13) | Methods that only ask "is it larger than …?" (the trees from chapter 14 on) |

#### 🧠 Remember
- A step is slope × learning rate. Too small is slow, too large flies out of the valley.
- A few random rows give a good enough direction, and many cheap steps beat a few perfect ones.
- Scale the features first for every method that uses slopes or distances. Trees don't need it.
""")

# ─────────────────────────────────────────────── 3 · Basics
ch(1, 'Memorizing is not learning', ['1'], {
    'validation set': 'Examples kept away from training, used to compare settings and to notice memorizing.',
    'overfitting': 'When a model memorizes its training examples, noise included, so it does worse on new data.',
    'underfitting': 'When a model is too simple to catch the pattern, so it is bad even on the training examples.',
    'bias': 'How far the *average* prediction is from the truth when you train on many different samples.',
    'variance': 'How much something spreads. For a model: how much its predictions change from one training sample to the next.',
}, r"""
#### 🪨 Caveman version
> One student memorizes **last year's answers**. Another understands the subject. On last year's exam the first one wins. On a **new** exam you see who really learned.

#### Overfitting
A model that is too simple misses the pattern. One that is too flexible also learns the noise, like a student who memorizes the answers. Only data it has never seen can tell the difference.
""" + plot("overfitting") + r"""
$$
f_d(x) = \sum_{k=0}^{d} \theta_k x^k
\qquad
\text{gap} = L_{\text{val}} - L_{\text{train}}
$$

| Symbol | Meaning |
|---|---|
| \(f_d(x)\) | polynomial model of degree \(d\) at input \(x\) |
| \(d\) | degree: how flexible the model is |
| \(k\) | index of one power of \(x\) |
| \(\theta_k\) | learned weight of \(x^k\) |
| \(L_{\text{val}}\) | loss on validation data, not used for fitting |
| \(L_{\text{train}}\) | loss on the training data |

| Seen | Diagnosis | Remedy |
|---|---|---|
| Both errors high | Underfitting | More features, a more flexible model |
| Low training, high validation error | Overfitting | More data, a simpler model, or stopping the training earlier |

#### Bias and variance
Repeat the training on fresh samples. **Bias** is how far the *average* model is from the truth; **variance** is how much the single models disagree with each other.
""" + plot("bias-variance") + r"""
$$
\mathbb{E}\left[(y - \hat{f}(x))^2\right] = \left(\mathbb{E}[\hat{f}(x)] - f(x)\right)^2 + \mathbb{E}\left[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2\right] + \sigma^2
$$

In words: expected error = bias² + variance + noise.

| Symbol | Meaning |
|---|---|
| \(\mathbb{E}\) | average over many training samples and over the noise |
| \(x, y\) | an input and its noisy observed answer |
| \(f(x)\) | the true function |
| \(\hat{f}(x)\) | the prediction of a model trained on one random sample |
| \(\sigma^2\) | variance of the noise in \(y\); no model can remove it |

**In practice:** a simpler model trades a little more bias for much less variance. Later chapters show ways to lower one of the two on purpose.

#### 🧠 Remember
- Judge a model only on examples it has never seen.
- High error everywhere = underfitting. Low on training and high on validation = overfitting.
- Bias is a wrong average, variance is disagreement. More data lowers only the variance.
""")

# ─────────────────────────────────────────────── 4 · Basics
ch(1, 'Scores you can trust', ['1'], {
    'metric': 'A number that summarizes quality, such as "% of answers correct".',
    'accuracy': 'The share of all predictions that were right.',
    'training set': 'The examples the model learns from.',
    'test set': 'Examples used once, at the very end, for the final honest score.',
    'cross-validation': 'Splitting the data into parts and letting each part be the validation set once.',
    'data leakage': "When information that won't exist at prediction time slips into training, so the score looks better than it is.",
    'hyperparameter': "A setting you choose before training, such as how flexible the model may be. Training doesn't change it.",
}, r"""
#### 🪨 Caveman version
> Never let the hunter **judge his own hunt**. And don't judge him by one lucky day: watch him on five different days and take the average.

#### Cross-validation
One validation set may be lucky. Cut the data into \(K\) folds and let each be the validation set once: every row is used for both, and the spread of the scores shows how much to trust the mean.
""" + plot("cross-validation") + r"""
$$
\text{CV} = \frac{1}{K} \sum_{k=1}^{K} M\left(f^{(-k)}, D_k\right)
$$

| Symbol | Meaning |
|---|---|
| \(\text{CV}\) | cross-validated score |
| \(K\) | number of folds, usually 5 or 10 |
| \(k\) | index of one fold |
| \(D_k\) | the rows of fold \(k\) |
| \(f^{(-k)}\) | the model trained on all folds except \(k\) |
| \(M\) | the metric, such as accuracy |

| Data | Use |
|---|---|
| Rare classes | `StratifiedKFold` |
| Several rows per customer or patient | `GroupKFold` |
| Time series | `TimeSeriesSplit`: never train on the future |

Keep a separate test set, and touch it once, at the end.

#### Data leakage
Leakage is when information that will not exist at prediction time slips into training. The scores look wonderful until the model goes live.
""" + plot("data-leakage") + r"""
$$
S = \text{select}(D)
\quad \text{(leaks)}
\qquad
S_k = \text{select}(D \setminus D_k)
\quad \text{(correct)}
$$

| Symbol | Meaning |
|---|---|
| \(D\) | all rows |
| \(D_k\) | the validation rows of fold \(k\) |
| \(D \setminus D_k\) | all rows except those |
| \(\text{select}\) | any step that learns from data: feature choice, scaling, imputing, target encoding |
| \(S, S_k\) | what that step learned, once for all or separately for fold \(k\) |

**In practice:** put every step that learns into a `Pipeline`, so that cross-validation repeats it in each fold.

#### In code
```python
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), SelectKBest(k=10), LogisticRegression())
scores = cross_val_score(model, X, y, cv=5)      # scaler and selection are fitted per fold
print(f"{scores.mean():.2f} ± {scores.std():.2f}")
```

#### 🧠 Remember
- Report the mean and the spread of several folds, not one lucky split.
- Every step that learns from data (scaling, choosing features, filling gaps) belongs **inside** each fold.
- A score that looks too good usually means leakage.
""")

# ─────────────────────────────────────────────── 5 · Basics
ch(1, 'Fitting a line', ['2'], {
    'linear regression': 'Predicting a number as a weighted sum of the features.',
    'residual': 'What is left over: the true value minus the prediction.',
    'likelihood': 'How probable the data you saw would be if the model were true.',
    'outlier': 'A value far away from all the others.',
}, r"""
#### 🪨 Caveman version
> Pull a **straight stick** through a cloud of berries. Each berry pulls on the stick, and the ones **far away pull much harder**. The stick comes to rest where all pulls balance.

#### Linear regression
Draw the line for which the *squares* built on the errors have the smallest total area. A point twice as far away costs four times as much, so the line works hardest on its worst misses.
""" + plot("linear-regression") + r"""
$$
\hat{y} = w^\top x + b
\qquad
L(w, b) = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - w^\top x_i - b\right)^2
$$

There is also a direct solution, with no steps. The next picture shows the way with steps, and the section after it derives this formula from scratch:

$$
\hat{\beta} = (X^\top X)^{-1} X^\top y
$$

| Symbol | Meaning |
|---|---|
| \(\hat{y}\) | prediction |
| \(x\) | features of one example |
| \(w\) | weights: change of \(\hat{y}\) when a feature grows by 1 and the others stay |
| \(w^\top x\) | dot product: each feature times its weight, added up |
| \(b\) | intercept: the prediction when all features are 0 |
| \(L(w, b)\) | mean squared error |
| \(n\) | number of examples |
| \(x_i, y_i\) | features and true value of example \(i\) |
| \(X\) | matrix with one row per example and a column of ones for \(b\) |
| \(y\) | vector of all true values |
| \(\hat{\beta}\) | best weights and intercept in one vector |
| \((\cdot)^{-1}\) | matrix inverse |

With a **single feature** it becomes a formula you can work out on paper:

$$
w = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n} (x_i - \bar{x})^2}
\qquad
b = \bar{y} - w \bar{x}
$$

Here \(\bar{x}\) and \(\bar{y}\) are the means of the feature and of the true values. The second part says that the best line always goes through the middle of the data.

**In practice:** correlated features make \(X^\top X\) nearly impossible to invert and the weights unstable. Chapter 6 shows how to notice it, chapter 7 how to fix it. Look at a plot of the residuals: a visible pattern means the relation is not linear.

#### The fit, number by number
Here is the whole fit with four points that you can check by hand. Each step does the same four things: **predict, measure, find downhill, move**. Use **Pause** and **Step** to stop and check the numbers.
""" + plot("linear-regression-by-hand") + r"""
$$
r_i = y_i - (w x_i + b)
\qquad
\frac{\partial L}{\partial w} = -\frac{2}{n} \sum_{i=1}^{n} r_i x_i
\qquad
\frac{\partial L}{\partial b} = -\frac{2}{n} \sum_{i=1}^{n} r_i
$$

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}
\qquad
b \leftarrow b - \eta \frac{\partial L}{\partial b}
$$

| Symbol | Meaning |
|---|---|
| \(x_i, y_i\) | feature and true value of point \(i\) |
| \(n\) | number of points, here 4 |
| \(w, b\) | slope and intercept of the line; both start at 0 |
| \(r_i\) | residual of point \(i\): positive when the line is too low |
| \(L\) | loss: the mean of the squared residuals |
| \(\frac{\partial L}{\partial w}, \frac{\partial L}{\partial b}\) | slope of the loss when only \(w\), or only \(b\), changes |
| \(\eta\) | learning rate, here 0.02 |
| \(\leftarrow\) | "becomes" |

| After step | \(w\) | \(b\) | Loss |
|---|---|---|---|
| 0 | 0.00 | 0.00 | 34.50 |
| 1 | 0.64 | 0.22 | 15.42 |
| 2 | 1.07 | 0.37 | 6.96 |
| 3 | 1.35 | 0.47 | 3.21 |
| 5 | 1.66 | 0.58 | 0.81 |
| 10 | 1.88 | 0.66 | 0.23 |
| 100 | 1.86 | 0.81 | 0.21 |
| 1,000 | 1.80 | 1.00 | 0.20 |

**Check it with the direct solution.** The means are \(\bar{x} = 2.5\) and \(\bar{y} = 5.5\).

| \(x_i\) | \(y_i\) | \(x_i - \bar{x}\) | \(y_i - \bar{y}\) | product | \((x_i - \bar{x})^2\) |
|---|---|---|---|---|---|
| 1 | 3 | −1.5 | −2.5 | 3.75 | 2.25 |
| 2 | 4 | −0.5 | −1.5 | 0.75 | 0.25 |
| 3 | 7 | 0.5 | 1.5 | 0.75 | 0.25 |
| 4 | 8 | 1.5 | 2.5 | 3.75 | 2.25 |
| | | | **sum** | **9** | **5** |

So \(w = 9 / 5 = 1.8\) and \(b = 5.5 - 1.8 \cdot 2.5 = 1\): exactly where the 1,000 steps ended.

**What the numbers show:**
- **The minus sign does the steering.** The line starts too low, so the residuals are positive, the slopes are negative, and \(w\) and \(b\) go up.
- **Big misses make big steps.** As the residuals shrink, so do the slopes, and the steps get shorter on their own.
- **\(x\) sets the pull on \(w\).** A point far to the right turns the line more than a point near 0 with the same residual.
- **The last bit is slow.** Ten steps remove nearly all of the loss. Then \(w\) is slightly too large and \(b\) too small, and they need hundreds of tiny steps to trade places. Scaling the features fixes this.
- **It stops when the pulls cancel, not when the loss is 0.** At the end the residuals are 0.2, −0.6, 0.6 and −0.2. Their sum is 0, and so is their sum after multiplying by \(x\). A loss of 0.20 is the best any straight line can do here.

#### Where the direct solution comes from
At the bottom of a valley the ground is flat. So we write down the loss, ask where **both of its slopes are zero**, and solve for \(w\) and \(b\). That is the whole idea; the rest is school algebra.
""" + plot("least-squares-derivation") + r"""
**Step 1: write down the line and its misses.**

$$
\hat{y}_i = w x_i + b
\qquad
r_i = y_i - \hat{y}_i = y_i - w x_i - b
$$

**Step 2: turn the misses into one number.** Squares stop plus and minus from canceling, and they give a smooth curve.

$$
L(w, b) = \frac{1}{n} \sum_{i=1}^{n} (y_i - w x_i - b)^2
$$

**Step 3: take the slope in each direction.** The rule for a square is: 2 · (inside) · (slope of the inside). The inside changes by \(-1\) when \(b\) grows by 1, and by \(-x_i\) when \(w\) does.

$$
\frac{\partial L}{\partial b} = -\frac{2}{n} \sum_{i=1}^{n} (y_i - w x_i - b)
\qquad
\frac{\partial L}{\partial w} = -\frac{2}{n} \sum_{i=1}^{n} x_i (y_i - w x_i - b)
$$

**Step 4: set the slope for \(b\) to zero.** The factor \(-2\) doesn't matter for "equals zero". The mean of a sum is the sum of the means:

$$
\frac{1}{n} \sum_{i=1}^{n} (y_i - w x_i - b) = 0
\;\;\Rightarrow\;\;
\bar{y} - w \bar{x} - b = 0
\;\;\Rightarrow\;\;
b = \bar{y} - w \bar{x}
$$

**Step 5: put this \(b\) into the slope for \(w\), and set it to zero.** Only \(w\) is left:

$$
\sum_{i=1}^{n} x_i \big( (y_i - \bar{y}) - w (x_i - \bar{x}) \big) = 0
\;\;\Rightarrow\;\;
w = \frac{\sum_{i=1}^{n} x_i (y_i - \bar{y})}{\sum_{i=1}^{n} x_i (x_i - \bar{x})}
$$

**Step 6: make it symmetric.** Distances from a mean always add up to 0. So we may replace the first \(x_i\) by \(x_i - \bar{x}\) above and below: this subtracts \(\bar{x}\) times 0.

$$
\boxed{\;
w = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n} (x_i - \bar{x})^2}
\qquad
b = \bar{y} - w \bar{x}
\;}
$$

**Step 7: check that it is the bottom, not a top.** With the best \(b\) for every \(w\), the loss is a parabola in \(w\). Its bend is \(\frac{2}{n} \sum_i (x_i - \bar{x})^2\), which is positive as soon as two \(x\) values differ. So it opens upward and has exactly one lowest point.

**The same with many features.** Now each row has many \(x\) values, so write all rows at once. The steps are the same:

$$
L(\beta) = \frac{1}{n} (y - X\beta)^\top (y - X\beta) = \frac{1}{n} \left( y^\top y - 2 \beta^\top X^\top y + \beta^\top X^\top X \beta \right)
$$

$$
\nabla L(\beta) = -\frac{2}{n} X^\top (y - X\beta) = 0
\;\;\Rightarrow\;\;
X^\top X \, \beta = X^\top y
\;\;\Rightarrow\;\;
\boxed{\hat{\beta} = (X^\top X)^{-1} X^\top y}
$$

| Symbol | Meaning |
|---|---|
| \(x_i, y_i\) | feature and true value of row \(i\) |
| \(n\) | number of rows |
| \(\hat{y}_i, r_i\) | prediction and residual of row \(i\) |
| \(w, b\) | slope and intercept; the boxed ones are the best |
| \(L\) | loss: the mean of the squared residuals |
| \(\frac{\partial L}{\partial w}, \frac{\partial L}{\partial b}\) | slope of the loss when only \(w\), or only \(b\), changes |
| \(\bar{x}, \bar{y}\) | means of the feature and of the true values |
| \(X\) | table with one row per example, one column per feature, and a column of ones for \(b\) |
| \(y\) | (without \(i\)) vector of all true values |
| \(\beta, \hat{\beta}\) | all weights and \(b\) in one vector; with the hat: the best ones |
| \(X^\top\) | \(X\) turned on its side: rows become columns |
| \(\nabla L\) | gradient: all slopes in one vector |
| \((\cdot)^{-1}\) | matrix inverse: the matrix version of "divide by" |

**With our four points**, the column of \(x\) first and the ones second:

$$
X^\top X = \begin{pmatrix} 30 & 10 \\ 10 & 4 \end{pmatrix}
\qquad
X^\top y = \begin{pmatrix} 64 \\ 22 \end{pmatrix}
\qquad
\hat{\beta} = \frac{1}{20} \begin{pmatrix} 4 & -10 \\ -10 & 30 \end{pmatrix} \begin{pmatrix} 64 \\ 22 \end{pmatrix} = \begin{pmatrix} 1.8 \\ 1 \end{pmatrix}
$$

**What the derivation tells you:**
- **The residuals of the best line always add up to 0** (step 4), and so do the residuals times \(x\) (step 5). Nothing is left that the line could still use.
- **When it fails:** if all \(x\) are equal, step 5 divides by 0. With many features the same happens when one column can be built from the others: \(X^\top X\) has no inverse.
- **Why squares:** their slopes are straight lines in \(w\) and \(b\), so "slope = 0" can be solved on paper. With absolute errors it can't.

**In practice:** libraries don't compute the inverse. They solve the same problem with safer methods, such as the QR decomposition, which lose fewer digits.

#### Maximum likelihood
Turn the question around: which settings would make the data we saw *least surprising*? Slide the bell curve until the points sit under its tall part.
""" + plot("maximum-likelihood") + r"""
$$
\hat{\theta} = \arg\max_{\theta} \sum_{i=1}^{n} \log p(x_i \mid \theta)
\qquad
p(x \mid \mu, \sigma) = \frac{1}{\sigma \sqrt{2 \pi}} \exp\left(-\frac{(x - \mu)^2}{2 \sigma^2}\right)
$$

| Symbol | Meaning |
|---|---|
| \(\hat{\theta}\) | the most likely parameters |
| \(\arg\max\) | "the value that makes what follows largest" |
| \(n\) | number of examples |
| \(x_i\) | example \(i\) |
| \(p(x \mid \theta)\) | probability density of \(x\) if the parameters were \(\theta\) |
| \(\log\) | natural logarithm; turns a product into a sum and keeps the same maximum |
| \(\mu, \sigma\) | center and width of the bell curve; here \(\theta\) is \(\mu\) |
| \(\exp, \pi\) | exponential function, and 3.14159… |

**Why it matters:** it explains where losses come from. Bell-shaped noise gives the **squared error**; a coin flip gives the **log loss**; heavy-tailed (Laplace) noise gives the **absolute error**.

#### 🧠 Remember
- Linear regression makes the total area of the squared errors as small as possible.
- Maximum likelihood picks the parameters under which the data is least surprising.
- Squared error is the right loss for bell-shaped noise. That is where it comes from.
""")

# ─────────────────────────────────────────────── 6 · Basics
ch(1, 'Can you trust the line?', ['2'], {
    'correlation': 'A number from −1 to +1 that says how closely two values follow a straight line together.',
    'standard error': 'How far an estimate, such as a slope, typically lands from the truth when you collect new data of the same size.',
    'confidence interval': 'A range for an unknown number, such as the true slope. Built the 95% way, it contains the truth in 95 of 100 repeated studies.',
    'p-value': 'How often pure chance would give a result at least this extreme if there were no relation at all.',
    'prediction interval': 'A range for one single new value, such as the time of the next delivery.',
    'multicollinearity': 'When features can be predicted from each other, so their weights cannot be told apart.',
}, r"""
#### 🪨 Caveman version
> You saw twelve hunts and say: "a longer walk brings more meat." Would twelve **other** hunts say the same? If the answer changes with every twelve hunts, don't bet your dinner on it.

A computer draws a line through *any* points, even through random ones. This chapter asks whether the line means something. One example comes back in several places: 12 deliveries with their distance and time, and the best line through them, time = 8.44 + 3.32 · distance.

#### Correlation
Put a cross through the middle of the points. Points in the upper right and lower left say "both go up together". Points in the other two corners say the opposite. Correlation is the balance of these votes, and far-out points count more.
""" + plot("correlation") + r"""
$$
r = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \, \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}}
\qquad
R^2 = r^2
$$

| Symbol | Meaning |
|---|---|
| \(r\) | correlation, from −1 to +1 |
| \(n\) | number of points |
| \(x_i, y_i\) | the two values of point \(i\) |
| \(\bar{x}, \bar{y}\) | their means: the middle of the cross |
| \(R^2\) | share of the variance of \(y\) that the best line explains. It equals \(r^2\) for a line with **one** feature, on the data it was fitted to |

For the deliveries \(r = 0.87\), so \(R^2 = 0.87^2 = 0.76\): distance explains 76% of the variance of the time.

| \(r\) | It says | It does **not** say |
|---|---|---|
| near +1 or −1 | the points lie close to a line | that the line is steep |
| −0.8 compared with +0.8 | equally strong, other direction | that −0.8 is "worse" |
| 0 | no *straight-line* relation | that there is no relation |

**Correlation is not causation.** Ice cream sales and swimming accidents go up together, but banning ice cream saves nobody.

| Why two things move together | Example |
|---|---|
| A causes B | more distance, more time |
| B causes A | more firefighters are sent to larger fires; they don't cause the damage |
| Something else causes both | summer heat: ice cream and swimming |
| Chance | compare 1,000 pairs, and some will match |

**In practice:** to learn what *happens if you change* something, run an experiment in which chance decides who gets the change.

#### What the line takes for granted
The line itself needs little. The *statements about how exact it is* in the next sections need more. The residuals show whether you may make them: turn the line flat and look at what is left.
""" + plot("residual-plots") + r"""
$$
y_i = w x_i + b + \varepsilon_i
\qquad
\varepsilon_i \sim \mathcal{N}(0, \sigma^2) \text{, independent}
$$

| Symbol | Meaning |
|---|---|
| \(x_i, y_i\) | feature and true value of row \(i\) |
| \(w, b\) | true slope and intercept, which nobody knows |
| \(\varepsilon_i\) | random error of row \(i\). The residuals are our best guess of these errors |
| \(\sim \mathcal{N}(0, \sigma^2)\) | "follows a bell curve with center 0 and variance \(\sigma^2\)" |
| \(\sigma\) | typical size of the errors, the same for every row |

| Assumption | Broken when the residuals show | What suffers | What helps |
|---|---|---|---|
| **Straight line** | a bow or a wave | the predictions | add \(x^2\), use \(\log x\), or another model |
| **Same spread** everywhere | a funnel | intervals and p-values | predict \(\log y\), or use robust standard errors |
| **Independent rows** | long runs above or below zero | intervals are far too narrow | use differences, or a time series model |
| **Bell-shaped errors** | long tails, extreme points | intervals, mostly with few rows | more rows; check the outliers |
| **Features differ** from each other | not visible here | the single weights | see the end of this chapter |

**In practice:** a common mistake is to demand bell-shaped *features* or a bell-shaped \(y\). Only the **errors** matter.

#### Is the slope real?
Our slope is 3.32 minutes per km. Twelve other deliveries would have given another number. How different? Here we can cheat: we know how the data was made, so we collect again, 500 times.
""" + plot("slope-uncertainty") + r"""
In real life you have only one sample. Luckily, its residuals are enough to *estimate* the width of that bell:

$$
s = \sqrt{\frac{1}{n - 2} \sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2}
\qquad
\text{SE} = \frac{s}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2}}
$$

$$
t = \frac{\hat{w}}{\text{SE}}
\qquad
\text{95\% interval} = \hat{w} \pm t^{*} \cdot \text{SE}
$$

| Symbol | Meaning | Deliveries |
|---|---|---|
| \(n\) | number of rows | 12 |
| \(x_i, y_i, \hat{y}_i\) | feature, true value and prediction of row \(i\) | |
| \(\bar{x}\) | mean of the feature | 5.21 km |
| \(s\) | typical size of an error | 5.65 min |
| \(n - 2\) | "degrees of freedom": two rows' worth of information went into slope and intercept | 10 |
| \(\hat{w}\) | fitted slope | 3.32 |
| \(\text{SE}\) | standard error of the slope | 5.65 / √91.2 = 0.59 |
| \(t\) | how many standard errors the slope is away from 0 | 3.32 / 0.59 = 5.6 |
| \(t^{*}\) | how many are needed for 95%: about 2, a bit more with few rows | 2.23 |

- **Confidence interval:** 3.32 ± 2.23 · 0.59, so from **2.00 to 4.64** minutes per km. The truth (3) is inside.
- **p-value:** assume that distance does not matter, so the true slope is 0. How often would chance alone put the slope 5.6 or more standard errors away from it? About 2 times in 10,000. So "no relation" is hard to believe.

| What makes the standard error smaller | Why |
|---|---|
| More rows | 4 times the rows cut it in half |
| Less noise | smaller \(s\) |
| \(x\) values far apart | a long stick is easier to aim than a short one |

**In practice:** a small p-value means "hard to explain by chance alone". It does not mean "large" or "important", and it is not the probability that there is no relation. With a million rows even a useless slope gets a tiny p-value. Report the interval: it shows the size *and* the doubt.

#### Two different questions, two bands
"How long do 5 km take **on average**?" and "How long will **this** delivery take?" have the same best answer, 25 minutes. But the second one is much less certain, because every delivery has its own bad luck.
""" + plot("two-intervals") + r"""
$$
\text{line: } \hat{y}_0 \pm t^{*} s \sqrt{\frac{1}{n} + \frac{(x_0 - \bar{x})^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2}}
$$

$$
\text{one new value: } \hat{y}_0 \pm t^{*} s \sqrt{1 + \frac{1}{n} + \frac{(x_0 - \bar{x})^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2}}
$$

| Symbol | Meaning |
|---|---|
| \(x_0\) | the new distance |
| \(\hat{y}_0\) | the prediction for it |
| \(t^{*}\) | about 2 (2.23 with 12 rows) |
| \(s\) | typical size of an error |
| \(n\) | number of rows: \(1/n\) shrinks when you collect more |
| \(x_i, \bar{x}\) | the known distances and their mean. Farther from the middle means less certain |
| \(1\) | the extra 1 is the bad luck of the single delivery. It never shrinks |

| For 5 km, from 12 deliveries | Range | Use it to |
|---|---|---|
| Confidence interval | 25.1 ± 3.6 min | plan the average, compare two cities |
| Prediction interval | 25.1 ± 13.1 min | make a promise to one customer |

**In practice:** both bands trust that the line goes on straight. Beyond the data nobody has checked that. A formula fitted on 1 to 10 km has nothing reliable to say about 50 km.

#### Features that tell the same story
Predict the price of a house from its size in m² *and* its number of rooms. Large houses have more rooms, so who gets the credit? The data can't tell, and the weights become a coin flip.
""" + plot("multicollinearity") + r"""
$$
\text{VIF}_j = \frac{1}{1 - R_j^2}
\qquad
\text{SE}_j = \sqrt{\text{VIF}_j} \cdot \text{SE}_j^{\text{alone}}
$$

| Symbol | Meaning |
|---|---|
| \(j\) | number of the feature |
| \(R_j^2\) | \(R^2\) when feature \(j\) is predicted from all *other features* |
| \(\text{VIF}_j\) | variance inflation factor. 1: nothing in common. Above 5 to 10: a warning sign |
| \(\text{SE}_j\) | standard error of weight \(j\) |
| \(\text{SE}_j^{\text{alone}}\) | what it would be if feature \(j\) had nothing in common with the others |

At a correlation of 0.98, VIF = 1 / (1 − 0.98²) = 25, so the standard error is √25 = 5 times as large.

| You want | Is multicollinearity a problem? | What to do |
|---|---|---|
| Good predictions on similar data | hardly | nothing, or the methods of the next chapter |
| To explain single weights | yes | drop one of the twins, combine them, or collect rows in which they differ |

**In practice:** typical signs are a weight with the "wrong" sign, weights that jump after each retraining, and a good \(R^2\) although no single weight is clearly different from 0. Looking at pairs isn't enough: a feature can be the sum of three others. VIF finds that too.

#### 🧠 Remember
- Correlation measures how well a *straight line* fits. It says nothing about causes, and 0 doesn't mean "no relation".
- Plot the residuals first. A shape in them means that the line or its intervals are wrong.
- Slope ± 2 standard errors tells you what other samples might have said. If 0 is inside, the relation may be chance.
- More data makes the *line* certain, never the single case.
- Features that tell the same story spoil the weights, not the predictions.
""")

# ─────────────────────────────────────────────── 7 · Basics
ch(1, 'Keeping the weights small', ['2'], {
    'regularization': 'Anything that keeps a model from becoming too complex, such as a penalty for large weights.',
    'ridge': 'Linear regression with a penalty on the squared weights (L2). Shrinks all of them.',
    'lasso': 'Linear regression with a penalty on the size of the weights (L1). Sets many of them to exactly zero.',
}, r"""
#### 🪨 Caveman version
> You may carry only a **small bag**. With ridge you take a little of everything. With lasso you leave most things at home and take only **what you really need**.

#### Ridge and lasso
Give the weights a budget. Ridge limits the sum of their squares (a circle), lasso the sum of their sizes (a diamond). The solution is where the loss contour first touches the shape, and a diamond is usually touched at a *corner*, where a weight is exactly zero.
""" + plot("ridge-lasso") + r"""
$$
L_{\text{ridge}} = \sum_{i=1}^{n} (y_i - w^\top x_i - b)^2 + \lambda \sum_{j=1}^{p} w_j^2
$$

$$
L_{\text{lasso}} = \sum_{i=1}^{n} (y_i - w^\top x_i - b)^2 + \lambda \sum_{j=1}^{p} \lvert w_j \rvert
$$

| Symbol | Meaning |
|---|---|
| \(L_{\text{ridge}}, L_{\text{lasso}}\) | the losses that are minimized |
| \(n, p\) | number of examples, number of features |
| \(x_i, y_i\) | features and true value of example \(i\) |
| \(w, b\) | weights and intercept; the intercept is not penalized |
| \(w_j\) | weight of feature \(j\) |
| \(\lvert w_j \rvert\) | its size without the sign |
| \(\lambda\) | strength of the penalty; a larger \(\lambda\) is a smaller budget |

| | Ridge (L2) | Lasso (L1) | Elastic net |
|---|---|---|---|
| Weights | All small, none zero | Many exactly zero | Some zero |
| Correlated features | Shares the weight | Picks one, rather arbitrarily | Keeps groups |
| Use when | Most features matter a little | Few features matter | Unsure |

Scale the features first, or the penalty hits them unequally. Choose \(\lambda\) by cross-validation.

#### 🧠 Remember
- The penalty is a budget for the weights: a little more bias, much less variance.
- Lasso chooses features, ridge shares the weight between similar ones.
- Scale first, then choose the strength by cross-validation.
""")

# ─────────────────────────────────────────────── 8 · Basics
ch(1, 'From lines to categories', ['2'], {
    'decision boundary': 'The line (or surface) where a classifier switches from one answer to the other.',
    'perceptron': 'The oldest learning classifier: it moves its boundary after every mistake.',
    'sigmoid': 'The S-shaped curve that squeezes any number into a probability between 0 and 1.',
    'logit': 'The raw score before it is turned into a probability.',
    'logistic regression': 'A linear score put through a sigmoid. Despite its name, it is a classifier.',
    'softmax': 'Turns several scores into probabilities that add up to 1.',
}, r"""
#### 🪨 Caveman version
> Draw a **line in the sand**: friends on one side, wolves on the other. A clever guard also says **how sure** he is: far from the line very sure, close to it not at all.

#### Perceptron
The oldest learning rule: go through the points, and whenever one is on the wrong side, turn the line a little towards it. Right answers change nothing.
""" + plot("perceptron") + r"""
$$
\hat{y} = \text{sign}(w^\top x + b)
\qquad
w \leftarrow w + \eta y_i x_i
\qquad
b \leftarrow b + \eta y_i
$$

The two updates run only when example \(i\) is misclassified.

| Symbol | Meaning |
|---|---|
| \(\hat{y}\) | predicted class, \(-1\) or \(+1\) |
| \(\text{sign}\) | \(+1\) for positive numbers, otherwise \(-1\) |
| \(w, b\) | weights and intercept of the boundary |
| \(x\) | features of the example to classify |
| \(x_i, y_i\) | features and true class (\(-1\) or \(+1\)) of the misclassified example |
| \(\eta\) | learning rate |
| \(\leftarrow\) | "is replaced by" |

**In practice:** it stops only if a line can separate the classes, and it takes *any* such line. Logistic regression fixes the first problem, the widest street of chapter 13 the second.

#### Logistic regression
A line gives any number; a probability must stay between 0 and 1. Squeeze the line through an S-curve. The loss punishes confident mistakes hardest: saying 1 % when the answer was yes costs far more than saying 40 %.
""" + plot("logistic-regression") + r"""
$$
p = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}
$$

$$
L = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \right]
\qquad
\log \frac{p}{1 - p} = w^\top x + b
$$

| Symbol | Meaning |
|---|---|
| \(p\) | predicted probability of class 1 |
| \(\sigma\) | the sigmoid function, the S-curve |
| \(x\) | features |
| \(w, b\) | weights and intercept |
| \(e\) | 2.71828… |
| \(L\) | log loss, also called binary cross-entropy |
| \(n\) | number of examples |
| \(y_i\) | true class of example \(i\): 0 or 1 |
| \(p_i\) | predicted probability for example \(i\) |
| \(\frac{p}{1-p}\) | the odds; their logarithm is linear in \(x\) |

**In practice:** \(e^{w_j}\) is the factor by which the odds change when feature \(j\) grows by 1. If the classes can be separated perfectly, the weights grow for ever; regularization (on by default in scikit-learn) stops that.

#### Softmax regression
For more than two classes, give each class its own linear score, then turn the scores into shares of one cake.
""" + plot("softmax-regression") + r"""
$$
p_k = \frac{e^{s_k}}{\sum_{j=1}^{K} e^{s_j}}
\qquad
s_k = w_k^\top x + b_k
\qquad
L = -\frac{1}{n} \sum_{i=1}^{n} \log p_{i, y_i}
$$

| Symbol | Meaning |
|---|---|
| \(p_k\) | probability of class \(k\); all of them sum to 1 |
| \(K\) | number of classes |
| \(j\) | index that runs over the classes |
| \(s_k\) | score (logit) of class \(k\) |
| \(w_k, b_k\) | weights and intercept of class \(k\) |
| \(x\) | features |
| \(L\) | cross-entropy loss |
| \(n\) | number of examples |
| \(p_{i, y_i}\) | probability that example \(i\) received for its true class \(y_i\) |

**In practice:** many neural networks end with exactly this formula, also the ones that write text word by word. Use separate sigmoids instead when several labels may be true at once.

#### In code
```python
from sklearn.linear_model import LogisticRegression, RidgeCV, LassoCV

ridge = RidgeCV(alphas=[0.1, 1, 10, 100]).fit(X, y)   # alpha is the λ above
lasso = LassoCV(cv=5).fit(X, y)
print((lasso.coef_ == 0).sum(), "features dropped")

clf = LogisticRegression(C=1.0).fit(X, labels)        # C is 1/λ: smaller means stronger
clf.predict_proba(X_new)                              # softmax when there are more than 2 classes
```

#### 🧠 Remember
- A perceptron only says which side. Logistic regression also says how sure it is.
- Log loss punishes confident mistakes hardest.
- Softmax is the same idea for more than two classes.
""")

# ─────────────────────────────────────────────── 9 · Builder
ch(2, 'Grading a classifier', ['3'], {
    'threshold': 'The score from which on the answer counts as "yes".',
    'confusion matrix': 'A table that counts right and wrong answers separately for "yes" and "no".',
    'false positive': 'A false alarm: the model said yes, but the truth is no.',
    'precision': 'Of all the times the model said yes, the share that was right.',
    'recall': 'Of all the real yes cases, the share the model found.',
    'F1': 'One number that is high only if precision and recall are both high.',
    'ROC curve': 'A picture of all thresholds: real cases found against false alarms.',
    'AUC': 'The area under the ROC curve: the chance that a random positive case gets a higher score than a random negative one.',
}, r"""
#### 🪨 Caveman version
> A guard who shouts **"wolf!" at every sound** misses no wolf, but nobody sleeps. A guard who shouts only when he **sees teeth** wakes nobody for nothing, but sometimes he is too late. You choose which guard you need.

#### Confusion matrix, precision and recall
A classifier gives a score; *you* choose the threshold that turns it into yes or no. Move it and you trade one kind of mistake for the other.
""" + plot("confusion-matrix") + r"""
$$
\text{Precision} = \frac{TP}{TP + FP}
\qquad
\text{Recall} = \frac{TP}{TP + FN}
\qquad
F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

| Symbol | Meaning |
|---|---|
| \(TP\) | true positives: called positive, and it was |
| \(FP\) | false positives: called positive, but it was not (false alarm) |
| \(FN\) | false negatives: called negative, but it was positive (miss) |
| \(TN\) | true negatives: called negative, and it was |
| Precision | of all alarms, how many were real |
| Recall | of all real cases, how many were found |
| \(F_1\) | harmonic mean of the two: high only if both are |

| Costly mistake | Favour | Example |
|---|---|---|
| Miss | Recall | Cancer screening, fraud |
| False alarm | Precision | Spam filter, automatic account blocking |

#### ROC curve and AUC
Instead of judging one threshold, sweep through all of them and draw what you gain (true positives) against what you pay (false alarms).
""" + plot("roc-auc") + r"""
$$
\text{TPR} = \frac{TP}{TP + FN}
\qquad
\text{FPR} = \frac{FP}{FP + TN}
\qquad
\text{AUC} = P(s^+ \gt s^-)
$$

| Symbol | Meaning |
|---|---|
| \(\text{TPR}\) | true positive rate, the same as recall |
| \(\text{FPR}\) | false positive rate: share of the negatives that raise an alarm |
| \(TP, FP, FN, TN\) | the four counts of the confusion matrix |
| \(\text{AUC}\) | area under the ROC curve: 0.5 is guessing, 1 is perfect |
| \(s^+, s^-\) | scores of a random positive and a random negative example |
| \(P\) | probability; ties count half |

**In practice:** AUC measures *ranking* only. It says nothing about the threshold or whether 0.8 means 80 %.

#### Precision–recall and imbalance
With 1 fraud in 200 payments, a false alarm rate of 2 % sounds small but means about four false alarms for every fraud. ROC hides this because it divides by the huge number of negatives. Precision does not.
""" + plot("precision-recall") + r"""
$$
\text{Precision} = \frac{\pi \cdot \text{TPR}}{\pi \cdot \text{TPR} + (1 - \pi) \cdot \text{FPR}}
\qquad
\text{AP} = \sum_{k} (R_k - R_{k-1}) P_k
$$

| Symbol | Meaning |
|---|---|
| \(\pi\) | share of positives in the data (here not 3.14) |
| \(\text{TPR}, \text{FPR}\) | true and false positive rate |
| \(\text{AP}\) | average precision: area under the precision–recall curve |
| \(k\) | index of one threshold, from strict to loose |
| \(P_k, R_k\) | precision and recall at threshold \(k\) |

**In practice:** the line to beat is \(\pi\), not 0.5. For rare classes, move the threshold or use class weights. If you resample, resample the training folds only.

#### In code
```python
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score

p = model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, p >= 0.3))        # the threshold is your decision
print(roc_auc_score(y_test, p), average_precision_score(y_test, p))
```

#### 🧠 Remember
- The model gives scores; the threshold is your decision and depends on what each mistake costs.
- AUC judges the ranking over all thresholds, not one decision.
- For rare cases look at precision and recall. ROC and accuracy hide the problem.
""")

# ─────────────────────────────────────────────── 10 · Builder
ch(2, 'Numbers that mean what they say', ['3'], {
    'calibration': 'How well a stated probability matches reality: of all cases called "70%", about 70% should be yes.',
    'temperature': 'A number the raw scores are divided by. Above 1, extreme probabilities move toward the middle.',
    'MSE': 'Mean squared error: the average of the squared misses.',
    'MAE': 'Mean absolute error: the average size of a miss.',
}, r"""
#### 🪨 Caveman version
> If the weather man says **"70% rain"**, then on ten such days it should rain on about seven. If it rains on all ten, he is wrong too, even though you always got wet.

#### Calibration
If a forecaster says "70 % rain" on many days, it should rain on about 70 % of them. Many models rank well but are too sure of themselves.
""" + plot("calibration") + r"""
$$
\text{ECE} = \sum_{m=1}^{M} \frac{n_m}{n} \left\lvert \text{acc}_m - \text{conf}_m \right\rvert
\qquad
p = \sigma\left(\frac{z}{T}\right)
$$

| Symbol | Meaning |
|---|---|
| \(\text{ECE}\) | expected calibration error |
| \(M\) | number of bins the predictions are sorted into |
| \(m\) | index of one bin |
| \(n_m, n\) | predictions in bin \(m\), and in total |
| \(\text{acc}_m\) | share of bin \(m\) that was really positive |
| \(\text{conf}_m\) | average probability the model gave in bin \(m\) |
| \(p\) | calibrated probability |
| \(\sigma\) | sigmoid function |
| \(z\) | raw score of the model before the sigmoid |
| \(T\) | temperature, fitted on validation data; above 1 softens |

**In practice:** needed as soon as the probability feeds a decision such as "act if \(p\) × loss > cost". Use `CalibratedClassifierCV` with `sigmoid` for little data and `isotonic` for a lot. Rankings, and so AUC, stay the same under temperature scaling.

#### Regression metrics
Squaring makes one big miss count more than many small ones. Whether that is right depends on the cost of a big miss.
""" + plot("regression-metrics") + r"""
$$
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
\qquad
\text{RMSE} = \sqrt{\text{MSE}}
\qquad
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert
$$

$$
R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}
$$

| Symbol | Meaning |
|---|---|
| \(n\) | number of examples |
| \(y_i\) | true value of example \(i\) |
| \(\hat{y}_i\) | prediction for example \(i\) |
| \(\bar{y}\) | mean of the true values |
| \(\text{MSE}\) | mean squared error, in squared units |
| \(\text{RMSE}\) | its square root, in the units of \(y\) |
| \(\text{MAE}\) | mean absolute error, in the units of \(y\) |
| \(R^2\) | share of the variance explained: 1 is perfect, 0 is no better than the mean, below 0 is worse |

| | Pulled by outliers | Best constant prediction |
|---|---|---|
| MSE, RMSE | Strongly | The mean |
| MAE | Little | The median |

#### 🧠 Remember
- Good ranking and honest probabilities are two different things. Check both.
- Temperature scaling repairs the probabilities without changing the ranking.
- MSE follows outliers, MAE mostly ignores them.
""")

# ─────────────────────────────────────────────── 11 · Builder
ch(2, 'Ask the neighbors', ['4'], {
    'k-nearest neighbors': 'Predicts by asking the k most similar known examples (k-NN).',
    'curse of dimensionality': 'With very many features all points are about equally far apart, so "nearest" means little.',
    'embedding': 'A list of numbers that describes the meaning of a text or picture. Similar things get similar lists.',
}, r"""
#### 🪨 Caveman version
> New in the valley and you don't know if a berry is safe? **Ask the five people who live closest** to where you found it, and do what most of them say.

#### k-nearest neighbors
Ask the \(k\) most similar known cases and go with the majority. There is no training: the data *is* the model.
""" + plot("k-nearest-neighbors") + r"""
$$
\hat{y}(x) = \arg\max_{c} \sum_{i \in N_k(x)} \mathbb{1}[y_i = c]
\qquad
d(x, x_i) = \sqrt{\sum_{j=1}^{p} (x_j - x_{ij})^2}
$$

| Symbol | Meaning |
|---|---|
| \(\hat{y}(x)\) | predicted class for the new point \(x\) |
| \(c\) | one of the classes |
| \(k\) | number of neighbors asked |
| \(N_k(x)\) | the \(k\) training points closest to \(x\) |
| \(\mathbb{1}[y_i = c]\) | 1 if neighbor \(i\) has class \(c\), otherwise 0 |
| \(y_i\) | class of training point \(i\) |
| \(d(x, x_i)\) | distance between \(x\) and training point \(x_i\) |
| \(p\) | number of features |
| \(x_j, x_{ij}\) | feature \(j\) of the new point and of training point \(i\) |

**In practice:** scale the features; choose \(k\) by cross-validation. Prediction is slow on large data, so large systems use a search index that finds near points without comparing all of them.

#### The curse of dimensionality
In many dimensions there is always *some* feature in which two points differ, so everybody is about equally far from everybody, and "nearest" loses its meaning.
""" + plot("curse-of-dimensionality") + r"""
$$
C_p = \frac{d_{\max} - d_{\min}}{\bar{d}}
\qquad
C_p \to 0 \text{ as } p \to \infty
$$

| Symbol | Meaning |
|---|---|
| \(C_p\) | contrast between the farthest and the nearest point in \(p\) dimensions |
| \(p\) | number of dimensions, here independent and random |
| \(d_{\max}, d_{\min}\) | distance to the farthest and to the nearest point |
| \(\bar{d}\) | average distance |

**In practice:** real data is saved by its structure. Embeddings with 1,536 numbers work because the texts occupy a much smaller region. Drop useless features, or reduce the dimensions, before using distances.

#### 🧠 Remember
- Small k = jumpy, large k = too smooth. Choose it by cross-validation.
- k-NN learns nothing in advance, so predicting is the slow part.
- Too many features make distances useless. Drop or combine some first.
""")

# ─────────────────────────────────────────────── 12 · Builder
ch(2, 'Counting evidence', ['4'], {
    'prior': 'What you believe before you see any evidence.',
    'posterior': 'What you believe after the evidence.',
    'naive Bayes': 'A classifier that lets every feature push the belief up or down, as if they were independent.',
    'linear discriminant analysis': 'Finds the direction in which the classes separate best (LDA).',
}, r"""
#### 🪨 Caveman version
> Before you look, you think **"probably no bear"**. Then you see a footprint, then fur, then a sound. Each clue pushes your belief, and at some point you **run**.

#### Naive Bayes
Start with a belief (40 % of mail is spam) and let each word push it up or down. It is "naive" because it treats the words as independent clues, which is false but works surprisingly well.
""" + plot("naive-bayes") + r"""
$$
P(c \mid x) = \frac{P(c) \prod_{j=1}^{p} P(x_j \mid c)}{P(x)}
\qquad
\hat{y} = \arg\max_{c} \left[ \log P(c) + \sum_{j=1}^{p} \log P(x_j \mid c) \right]
$$

Word probabilities are counted, with a small extra so that an unseen word does not give zero:

$$
P(x_j \mid c) = \frac{N_{jc} + \alpha}{N_c + \alpha V}
$$

| Symbol | Meaning |
|---|---|
| \(P(c \mid x)\) | posterior: probability of class \(c\) after seeing \(x\) |
| \(P(c)\) | prior: share of class \(c\) before seeing anything |
| \(P(x_j \mid c)\) | likelihood: how common word (feature) \(x_j\) is in class \(c\) |
| \(P(x)\) | how common \(x\) is overall; the same for all classes, so it can be ignored |
| \(p\) | number of words (features) in the example |
| \(\hat{y}\) | predicted class |
| \(N_{jc}\) | how often word \(j\) occurs in class \(c\) |
| \(N_c\) | number of all words in class \(c\) |
| \(\alpha\) | smoothing, usually 1 |
| \(V\) | number of different words |

**In practice:** a fast, strong first choice for text. Its probabilities are too extreme, because correlated words are counted as separate evidence.

#### Linear discriminant analysis
Shine a light so that the shadows of two groups fall apart: the class means far from each other, each class tight.
""" + plot("linear-discriminant-analysis") + r"""
$$
J(w) = \frac{\left(w^\top (m_1 - m_0)\right)^2}{w^\top S_W w}
\qquad
\hat{w} \propto S_W^{-1} (m_1 - m_0)
$$

$$
S_W = \frac{1}{n_c} \sum_{c} \sum_{i \in c} (x_i - m_c)(x_i - m_c)^\top
$$

| Symbol | Meaning |
|---|---|
| \(J(w)\) | Fisher's criterion: distance between the classes relative to their width |
| \(w\) | direction of the line |
| \(\hat{w}\) | best direction |
| \(\propto\) | "points the same way as"; the length does not matter |
| \(m_0, m_1\) | mean of class 0 and of class 1 |
| \(m_c\) | mean of class \(c\) |
| \(S_W\) | scatter within the classes |
| \(n_c\) | number of points per class, equal here; it only scales \(J\) |
| \(x_i\) | point \(i\), summed over the points of class \(c\) |

**In practice:** as a classifier it assumes bell-shaped classes of the same shape. As a reduction it gives at most
\(K - 1\) dimensions, where \(K\) is the number of classes.

#### 🧠 Remember
- Naive Bayes = prior × one likelihood per feature. Add the logs instead of multiplying.
- Smoothing keeps one unseen word from turning everything to zero.
- LDA uses the labels to choose its direction. That is what makes it different from just looking for the longest side of the cloud.
""")

# ─────────────────────────────────────────────── 13 · Builder
ch(2, 'The widest street', ['4'], {
    'support vector machine': 'A classifier that puts the widest possible empty street between two classes (SVM).',
    'margin': 'The width of that street.',
    'support vector': 'A point at the side of the street. Only these points decide where it runs.',
    'kernel': 'A function that says how similar two points are, as if they had been lifted into more dimensions.',
}, r"""
#### 🪨 Caveman version
> Two tribes, and you must draw the border. Don't draw it right in front of somebody's cave. Put it in the **middle of the widest empty strip**, so nobody steps over it by accident.

#### Maximum margin (SVM)
Many lines separate two groups. Take the one with the widest empty street around it: new points then have the most room before they land on the wrong side. Only the points at the side of the street matter.
""" + plot("svm-margin") + r"""
$$
\min_{w, b} \frac{1}{2} \lVert w \rVert^2
\quad \text{subject to} \quad
y_i (w^\top x_i + b) \ge 1 \text{ for all } i
\qquad
\text{width} = \frac{2}{\lVert w \rVert}
$$

| Symbol | Meaning |
|---|---|
| \(w\) | vector at a right angle to the street |
| \(\lVert w \rVert\) | its length; a shorter \(w\) means a wider street |
| \(b\) | shifts the street |
| \(x_i, y_i\) | features and class (\(-1\) or \(+1\)) of point \(i\) |
| \(w^\top x_i + b\) | 0 on the middle line, \(\pm 1\) on the two sides |
| \(\ge 1\) | every point is on its own side and off the street |

The points with exactly \(y_i (w^\top x_i + b) = 1\) are the **support vectors**. Remove any other point and nothing changes.

#### Soft margin
Real groups overlap. Allow points on the street or across it, but charge for them. \(C\) is the price.
""" + plot("svm-soft-margin") + r"""
$$
\min_{w, b} \frac{1}{2} \lVert w \rVert^2 + C \sum_{i=1}^{n} \max\left(0, 1 - y_i (w^\top x_i + b)\right)
$$

| Symbol | Meaning |
|---|---|
| \(w, b\) | direction and shift of the street |
| \(\lVert w \rVert\) | length of \(w\); the width of the street is \(2 / \lVert w \rVert\) |
| \(C\) | price of a violation |
| \(n\) | number of points |
| \(x_i, y_i\) | features and class (\(-1\) or \(+1\)) of point \(i\) |
| \(\max(0, \ldots)\) | hinge loss: 0 for points clear of the street, then growing with the distance |

**In practice:** small \(C\): wide street, more bias. Large \(C\): narrow street, more variance. Search it on a logarithmic scale.

#### Kernels
No line separates a disc from the ring around it. Lift each point by its distance from the center, and a flat sheet does. The **kernel trick** gets the result of such a lift without ever computing the lifted coordinates.
""" + plot("kernel-trick") + r"""
$$
K(x, z) = \phi(x)^\top \phi(z)
\qquad
f(x) = \sum_{i=1}^{n} \alpha_i y_i K(x_i, x) + b
$$

$$
K_{\text{poly}}(x, z) = (x^\top z + r)^d
\qquad
K_{\text{RBF}}(x, z) = \exp\left(-\gamma \lVert x - z \rVert^2\right)
$$

| Symbol | Meaning |
|---|---|
| \(x, z\) | two points |
| \(\phi\) | the lift; in the animation \(\phi(x) = (x_1, x_2, x_1^2 + x_2^2)\) |
| \(K(x, z)\) | kernel: how similar the two points are after the lift |
| \(f(x)\) | decision value; its sign is the class |
| \(n\) | number of training points |
| \(x_i, y_i\) | training point \(i\) and its class (\(-1\) or \(+1\)) |
| \(\alpha_i\) | learned weight of training point \(i\); 0 unless it is a support vector |
| \(b\) | intercept |
| \(r, d\) | offset and degree of the polynomial kernel |
| \(\gamma\) | how quickly similarity fades with distance in the RBF kernel |
| \(\lVert x - z \rVert\) | distance between the two points |

**In practice:** start with RBF and tune \(C\) and \(\gamma\) together. A large \(\gamma\) gives each point its own island and overfits. Training time grows between \(n^2\) and \(n^3\), so beyond some 10,000 rows prefer a linear SVM or the methods of chapter 16.

#### In code
```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

search = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                      {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1]}, cv=5)
search.fit(X, y)
```

#### 🧠 Remember
- The widest street leaves the most room for new points.
- C is the price of a violation: small C = wide and relaxed, large C = narrow and strict.
- A kernel gives curved borders without ever computing the lifted points.
""")

# ─────────────────────────────────────────────── 14 · Builder
ch(2, 'Twenty questions', ['5'], {
    'decision tree': 'A model that asks one yes/no question after another until it reaches an answer.',
    'node': 'A point in the tree where a question is asked.',
    'entropy': 'A measure of disorder: 0 when all examples agree, 1 when two classes are perfectly mixed.',
    'information gain': 'How much a question lowers the entropy.',
    'leaf': 'An end point of the tree, where the answer is.',
    'pruning': "Cutting off branches that don't earn their complexity.",
}, r"""
#### 🪨 Caveman version
> You play **"guess the animal"**. "Does it fly?" is a good first question, because it splits the animals in two big groups. "Is it a penguin?" is a bad one.

#### Entropy, Gini and splits
A good question makes the answer clearer. In "20 questions" you ask what halves the possibilities; a tree tries every split and keeps the one after which both sides are purest.
""" + plot("information-gain") + r"""
$$
H(S) = -\sum_{c} p_c \log_2 p_c
\qquad
G(S) = 1 - \sum_{c} p_c^2
$$

$$
\text{Gain} = H(S) - \frac{n_L}{n} H(S_L) - \frac{n_R}{n} H(S_R)
$$

| Symbol | Meaning |
|---|---|
| \(S\) | the examples that reach a node |
| \(c\) | one of the classes |
| \(p_c\) | share of class \(c\) in \(S\) |
| \(H(S)\) | entropy: 0 if pure, 1 bit for two equally large classes |
| \(G(S)\) | Gini impurity: the chance that two random examples of \(S\) differ in class |
| \(\text{Gain}\) | information gain: how much impurity the split removes |
| \(S_L, S_R\) | the examples that go left and right |
| \(n, n_L, n_R\) | number of examples in \(S\), \(S_L\) and \(S_R\) |

**In practice:** the two measures nearly always choose the same split. Gini is the default because it needs no logarithm.

#### Growing a tree
Split, then split each part again. Every question cuts a box in two, so the model is a set of boxes that you can read as rules.
""" + plot("decision-tree") + r"""
$$
(j, s) = \arg\max_{j, s} \text{Gain}(S; x_j \le s)
\qquad
R_\alpha(T) = R(T) + \alpha \lvert T \rvert
$$

| Symbol | Meaning |
|---|---|
| \(j, s\) | the feature and the threshold of the split |
| \(\text{Gain}(S; x_j \le s)\) | information gain of asking "is feature \(j\) at most \(s\)?" at node \(S\) |
| \(T\) | a tree |
| \(R(T)\) | its training error |
| \(\lvert T \rvert\) | its number of leaves |
| \(\alpha\) | price of a leaf; a larger \(\alpha\) prunes more |
| \(R_\alpha(T)\) | what pruning minimizes |

| Strong | Weak |
|---|---|
| Readable, no scaling, mixed feature types | Small changes of the data give another tree |
| Finds interactions by itself | Steps instead of smooth curves; cannot extrapolate |

Limit it with `max_depth`, `min_samples_leaf` or `ccp_alpha` (the \(\alpha\) above).

#### 🧠 Remember
- At every step the tree takes the question with the highest gain.
- Trees need no scaling and can be read as rules.
- A tree without a limit memorizes everything. Limit its depth or prune it.
""")

# ─────────────────────────────────────────────── 15 · Pro
ch(3, 'Many trees, one answer', ['5'], {
    'ensemble': 'Several models that decide together.',
    'bootstrap sample': 'A random draw of n rows from n rows with putting back, so some appear twice and some not at all.',
    'bagging': 'Training the same kind of model on many bootstrap samples and averaging them.',
    'random forest': 'Bagging with trees that may look at only a few random features at every split.',
    'out-of-bag score': 'A free validation score: each tree is tested on the rows it never drew.',
}, r"""
#### 🪨 Caveman version
> Ask **one** hunter how heavy the mammoth is and he may be far off. Ask **a hundred** and take the average: the too-high and too-low guesses cancel out. But only if they don't all copy from each other.

#### Bagging
One deep tree is a jumpy expert. Train many, each on its own random re-draw of the data, and average them: the quirks cancel, the common part stays.
""" + plot("bagging") + r"""
$$
\hat{f}(x) = \frac{1}{B} \sum_{b=1}^{B} \hat{f}_b(x)
\qquad
\text{Var}\left(\hat{f}(x)\right) = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2
$$

| Symbol | Meaning |
|---|---|
| \(\hat{f}(x)\) | prediction of the ensemble for input \(x\) |
| \(B\) | number of trees |
| \(\hat{f}_b\) | tree \(b\), trained on its own bootstrap sample (\(n\) rows drawn with replacement from \(n\)) |
| \(\text{Var}\) | variance over different training sets |
| \(\sigma^2\) | variance of a single tree |
| \(\rho\) | correlation between two trees |

*More trees shrink only the second term. The first, \(\rho \sigma^2\), is why the curve goes flat.*

#### Random forest
To push \(\rho\) down, make the trees think differently: at each split a tree may look at only a few random features. Weaker single trees, better forest.
""" + plot("random-forest") + r"""
$$
\hat{y}(x) = \arg\max_{c} \sum_{b=1}^{B} \mathbb{1}\left[\hat{f}_b(x) = c\right]
\qquad
m \approx \sqrt{p}
$$

| Symbol | Meaning |
|---|---|
| \(\hat{y}(x)\) | class with the most votes for input \(x\) |
| \(c\) | one of the classes |
| \(B\) | number of trees |
| \(\hat{f}_b(x)\) | class that tree \(b\) votes for |
| \(\mathbb{1}[\cdot]\) | 1 if the statement in brackets is true, otherwise 0 |
| \(m\) | random features offered at each split |
| \(p\) | number of all features |

**In practice:** more trees never overfit, they only cost time. Each tree misses about 37 % of the rows; testing on those gives the free **out-of-bag** score (`oob_score=True`).

#### 🧠 Remember
- Averaging lowers variance, but only as far as the trees differ from each other.
- Random features at each split make the trees differ more.
- More trees cost time but never overfit.
""")

# ─────────────────────────────────────────────── 16 · Pro
ch(3, 'Learning from mistakes', ['5'], {
    'boosting': 'Building models one after the other, where each one works on what the previous ones got wrong.',
    'stump': 'A tree with a single question.',
    'AdaBoost': 'Boosting that makes wrongly predicted examples heavier for the next stump.',
    'gradient boosting': 'Boosting where every new small tree predicts what is still left over.',
    'XGBoost': 'A fast and popular version of gradient boosting that also uses the bend of the loss.',
    'early stopping': 'Ending the training when the validation score stops getting better.',
}, r"""
#### 🪨 Caveman version
> The first hunter throws and **misses by three steps**. The second one doesn't start again: he only corrects **those three steps**. The third corrects what is still missing.

#### AdaBoost
Work through mistakes like a student: after each round, the examples you got wrong count more. Each new **stump** (a tree with one question) concentrates on them, and good stumps get a louder voice.
""" + plot("adaboost") + r"""
$$
\varepsilon_t = \sum_{i:\ h_t(x_i) \ne y_i} w_i
\qquad
\alpha_t = \frac{1}{2} \ln \frac{1 - \varepsilon_t}{\varepsilon_t}
$$

$$
w_i \leftarrow \frac{w_i e^{-\alpha_t y_i h_t(x_i)}}{Z_t}
\qquad
F(x) = \text{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)
$$

| Symbol | Meaning |
|---|---|
| \(t, T\) | current round, number of rounds |
| \(h_t\) | stump of round \(t\); answers \(-1\) or \(+1\) |
| \(x_i, y_i\) | features and true class (\(-1\) or \(+1\)) of example \(i\) |
| \(w_i\) | weight of example \(i\); all weights sum to 1 |
| \(\varepsilon_t\) | weighted error of the stump |
| \(\alpha_t\) | its voice; 0 for a coin flip, large if it is nearly always right |
| \(\ln, e\) | natural logarithm and its base |
| \(Z_t\) | the number that makes the weights sum to 1 again |
| \(F(x)\) | final answer: the weighted vote |

**In practice:** sensitive to wrong labels, because it keeps raising the weight of points that cannot be learned.

#### Gradient boosting
Predict the average. Look at what is left over, let a small tree predict *that*, add a part of it, and repeat. As in golf, each stroke starts where the last one stopped.
""" + plot("gradient-boosting") + r"""
$$
r_i = -\frac{\partial \ell(y_i, F_{m-1}(x_i))}{\partial F_{m-1}(x_i)}
\qquad
F_m(x) = F_{m-1}(x) + \nu h_m(x)
$$

| Symbol | Meaning |
|---|---|
| \(m\) | current round |
| \(F_{m-1}, F_m\) | the model before and after the round |
| \(x_i, y_i\) | features and true value of example \(i\) |
| \(\ell\) | loss of one prediction |
| \(\partial\) | partial derivative: how \(\ell\) changes when the prediction changes |
| \(r_i\) | pseudo-residual; for \(\ell = \frac{1}{2}(y_i - F)^2\) it is simply \(y_i - F_{m-1}(x_i)\) |
| \(h_m\) | small tree fitted to all the \(r_i\) |
| \(\nu\) | learning rate (shrinkage), 0.3 in the animation |

| | Random forest | Gradient boosting |
|---|---|---|
| Trees | Deep, independent, parallel | Small, one after the other |
| Lowers mainly | Variance | Bias |
| Too many trees | Harmless | Overfit: use early stopping |
| Tuning | Little | Learning rate, depth, number of trees |

#### XGBoost
Plain boosting knows only which way is downhill. XGBoost also measures how the slope *bends*, lays a parabola on the loss and jumps to its lowest point. The same formula scores splits and charges for complexity.
""" + plot("xgboost") + r"""
$$
\text{Obj} \approx \sum_{i=1}^{n} \left[ g_i h(x_i) + \frac{1}{2} q_i h(x_i)^2 \right] + \gamma J + \frac{\lambda}{2} \sum_{j=1}^{J} w_j^2
$$

$$
w_j^\ast = -\frac{G_j}{Q_j + \lambda}
\qquad
\text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{Q_L + \lambda} + \frac{G_R^2}{Q_R + \lambda} - \frac{(G_L + G_R)^2}{Q_L + Q_R + \lambda} \right] - \gamma
$$

| Symbol | Meaning |
|---|---|
| \(\text{Obj}\) | what the new tree minimizes |
| \(n\) | number of examples |
| \(h(x_i)\) | output of the new tree for example \(i\) |
| \(g_i\) | slope (first derivative) of the loss at the current prediction |
| \(q_i\) | bend (second derivative) of the loss there; the papers write \(h_i\) |
| \(J, j\) | number of leaves, index of one leaf |
| \(w_j, w_j^\ast\) | value of leaf \(j\), and its best value |
| \(\gamma\) | price of one more leaf |
| \(\lambda\) | L2 penalty on the leaf values |
| \(G_j, Q_j\) | sums of \(g_i\) and \(q_i\) over the examples in leaf \(j\) |
| \(G_L, G_R, Q_L, Q_R\) | the same sums for the left and right side of a split |
| \(\text{Gain}\) | how much a split helps; negative means do not split |

**In practice:** the usual first choice for tables, with LightGBM and CatBoost. Set a learning rate of 0.05–0.1, let early stopping choose the number of trees, then tune depth and `min_child_weight`. Missing values need no filling.

#### 🧠 Remember
- Forest: many deep trees side by side, less variance. Boosting: many small trees in a row, less bias.
- Boosting can overfit. Use a small learning rate and early stopping.
- For tables, gradient boosting is usually the one to beat.
""")

# ─────────────────────────────────────────────── 17 · Pro
ch(3, 'Which features matter?', ['5'], {
    'permutation importance': 'How much the score drops when the values of one feature are shuffled.',
}, r"""
#### 🪨 Caveman version
> Want to know if a hunter matters? **Swap him with a random stranger** and see how much less meat comes home. No difference? Then he was only watching.

#### Permutation importance
To learn whether a player matters, replace them with a random person and see how much the team loses. Shuffle one column and measure the drop in the score.
""" + plot("permutation-importance") + r"""
$$
I_j = s - \frac{1}{R} \sum_{r=1}^{R} s_{r, j}
$$

| Symbol | Meaning |
|---|---|
| \(I_j\) | importance of feature \(j\) |
| \(s\) | score of the model on untouched test data |
| \(R\) | number of repeated shuffles |
| \(s_{r, j}\) | score after shuffle \(r\) of column \(j\) |

**In practice:** use test data and look at the spread: a drop of 0.01 may be chance. Two correlated features hide each other, as the model can use the other one. For the reasons behind a *single* prediction, use SHAP values.

#### In code
```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=2000, early_stopping=True)
model.fit(X_train, y_train)
result = permutation_importance(model, X_test, y_test, n_repeats=10)
print(result.importances_mean, result.importances_std)
```

#### 🧠 Remember
- Shuffle one column of unseen data and measure the drop.
- Look at the spread: tiny drops may be chance.
- Two similar features hide each other's importance.
""")

# ─────────────────────────────────────────────── 18 · Pro
ch(3, 'Finding groups', ['6'], {
    'cluster': 'A group of points that are close to each other.',
    'k-means': 'Finds k groups by moving k centers to the middle of their points.',
    'inertia': 'The total squared distance of all points to their center.',
    'silhouette': 'A score that says how much closer a point is to its own group than to the next one.',
    'dendrogram': 'A tree-shaped picture that shows which groups were joined, and at what distance.',
}, r"""
#### 🪨 Caveman version
> Everybody walks to the **nearest fire**. Then each fire is moved to the middle of its people. Some are now closer to another fire, so they walk again, **until nobody moves**.

#### k-means
Put \(k\) flags on the map. Everyone walks to the nearest flag, each flag moves to the middle of its crowd, and so on until nobody changes.
""" + plot("k-means") + r"""
$$
J = \sum_{j=1}^{k} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert^2
\qquad
\mu_j = \frac{1}{\lvert C_j \rvert} \sum_{x_i \in C_j} x_i
$$

| Symbol | Meaning |
|---|---|
| \(J\) | inertia: the total squared distance to the centers; never rises |
| \(k\) | number of clusters, chosen by you |
| \(j\) | index of one cluster |
| \(C_j\) | the points assigned to cluster \(j\) |
| \(\lvert C_j \rvert\) | how many points that is |
| \(x_i\) | point \(i\) |
| \(\mu_j\) | center of cluster \(j\) |
| \(\lVert x_i - \mu_j \rVert\) | distance between the point and the center |

**In practice:** the result depends on the start, so use `k-means++` and several restarts (`n_init=10`). Scale the features. It expects round clusters of similar size.

#### Choosing k
Inertia always falls with more clusters, so look for the **elbow** where it stops falling fast. The **silhouette** asks each point: are you closer to your own group than to the next one?
""" + plot("choosing-k") + r"""
$$
s_i = \frac{b_i - a_i}{\max(a_i, b_i)}
$$

| Symbol | Meaning |
|---|---|
| \(s_i\) | silhouette of point \(i\): 1 is well placed, 0 is on a border, negative is probably the wrong cluster |
| \(a_i\) | average distance from point \(i\) to the other points of its own cluster |
| \(b_i\) | average distance from point \(i\) to the points of the nearest other cluster |
| \(\max\) | the larger of the two |

The plotted value is the mean of all \(s_i\). It needs at least two clusters. Real data rarely shows such a clear peak; then the purpose decides: how many customer groups can the team serve?

#### Hierarchical clustering
Start with every point alone and keep joining the two closest groups, like a family tree drawn from the children up. Cut the tree at any height to get the clusters.
""" + plot("hierarchical-clustering") + r"""
$$
d_{\text{avg}}(A, B) = \frac{1}{\lvert A \rvert \lvert B \rvert} \sum_{a \in A} \sum_{b \in B} \lVert a - b \rVert
$$

$$
d_{\text{single}}(A, B) = \min_{a \in A, b \in B} \lVert a - b \rVert
\qquad
d_{\text{complete}}(A, B) = \max_{a \in A, b \in B} \lVert a - b \rVert
$$

| Symbol | Meaning |
|---|---|
| \(A, B\) | two clusters |
| \(\lvert A \rvert, \lvert B \rvert\) | their numbers of points |
| \(a, b\) | a point of \(A\) and a point of \(B\) |
| \(\lVert a - b \rVert\) | distance between the two points |
| \(d_{\text{avg}}\) | average linkage, used in the animation |
| \(d_{\text{single}}\) | single linkage: closest pair; follows chains |
| \(d_{\text{complete}}\) | complete linkage: farthest pair; gives compact clusters |

**In practice:** Ward linkage, which joins the pair that raises the inertia least, is the usual default. Memory grows with the square of the number of points, so it suits thousands of rows, not millions.

#### In code
```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

Z = StandardScaler().fit_transform(X)
for k in range(2, 9):
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    print(k, round(silhouette_score(Z, labels), 3))
```

#### 🧠 Remember
- There are no labels here, so there is no single right answer. The purpose decides.
- k-means likes round groups of similar size and needs a good start.
- A dendrogram lets you choose the number of groups afterwards.
""")

# ─────────────────────────────────────────────── 19 · Pro
ch(3, 'Odd shapes, soft borders, strange points', ['6'], {
    'DBSCAN': 'Finds groups of any shape as dense places, and calls the rest noise.',
    'Gaussian mixture': 'Describes the data as several overlapping bell curves, so points can belong to more than one.',
    'EM': 'Expectation–maximization: guess who belongs where, refit, repeat.',
    'anomaly': "An example that doesn't look like the others.",
    'isolation forest': 'Finds anomalies by how few random cuts it takes to separate them.',
}, r"""
#### 🪨 Caveman version
> A **secret** spreads through a crowd: everyone tells the people within arm's reach. All who hear it are one group. The man **sitting alone on the hill** never hears it.

#### DBSCAN
A rumour spreads through a crowd: whoever has enough people within arm's reach passes it on. A cluster is everyone who hears it. Loners never do; they are noise.
""" + plot("dbscan") + r"""
$$
N_\varepsilon(x) = \lbrace z \in D : \lVert x - z \rVert \le \varepsilon \rbrace
\qquad
x \text{ is a core point if } \lvert N_\varepsilon(x) \rvert \ge \text{minPts}
$$

| Symbol | Meaning |
|---|---|
| \(D\) | all points |
| \(x, z\) | two points of \(D\) |
| \(\lVert x - z \rVert\) | their distance |
| \(\varepsilon\) | arm's reach |
| \(N_\varepsilon(x)\) | everyone within reach of \(x\), including \(x\) |
| \(\lvert N_\varepsilon(x) \rvert\) | how many that is |
| \(\text{minPts}\) | how many are enough |

Core points spread the cluster, **border** points only receive it, all others are **noise**.

**In practice:** no \(k\) needed and any shape works. To choose \(\varepsilon\), plot the sorted distance to the minPts-th neighbor and take the bend. If the clusters differ in density, use HDBSCAN.

#### Gaussian mixtures and EM
k-means says "you belong to blue". A mixture says "80 % blue, 20 % orange" and lets clusters be stretched and tilted. Expectation–maximization (EM) alternates: guess who belongs where, refit the bells, repeat.
""" + plot("gaussian-mixture") + r"""
$$
p(x) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)
$$

**E step**, who belongs where:

$$
r_{ik} = \frac{\pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}
$$

**M step**, refit each bell with those shares as weights:

$$
n_k = \sum_{i=1}^{n} r_{ik}
\qquad
\pi_k = \frac{n_k}{n}
\qquad
\mu_k = \frac{1}{n_k} \sum_{i=1}^{n} r_{ik} x_i
\qquad
\Sigma_k = \frac{1}{n_k} \sum_{i=1}^{n} r_{ik} (x_i - \mu_k)(x_i - \mu_k)^\top
$$

| Symbol | Meaning |
|---|---|
| \(p(x)\) | density of the whole mixture at point \(x\) |
| \(K\) | number of bells |
| \(k, j\) | index of one bell |
| \(\pi_k\) | share of bell \(k\); all shares sum to 1 |
| \(\mathcal{N}(x \mid \mu_k, \Sigma_k)\) | density of a bell curve at \(x\) |
| \(\mu_k\) | its center |
| \(\Sigma_k\) | its covariance: size, stretch and tilt |
| \(n\) | number of points |
| \(x_i\) | point \(i\) |
| \(r_{ik}\) | responsibility: share of point \(i\) that belongs to bell \(k\) |
| \(n_k\) | number of points bell \(k\) owns, counted in shares |

**In practice:** the likelihood never falls, but it may stop at a poor solution, so restart several times. Choose \(K\) with the lowest BIC. k-means is the special case of equal round bells with hard assignments.

#### Isolation forest
Cut the map at random. Someone standing apart is alone after a few cuts; someone in a crowd needs many. The number of cuts *is* the anomaly score.
""" + plot("isolation-forest") + r"""
$$
s(x) = 2^{-\frac{\bar{h}(x)}{c(n)}}
\qquad
c(n) = 2 H_{n-1} - \frac{2 (n - 1)}{n}
$$

| Symbol | Meaning |
|---|---|
| \(s(x)\) | anomaly score of \(x\): near 1 is an outlier, clearly below 0.5 is ordinary |
| \(\bar{h}(x)\) | cuts needed to isolate \(x\), averaged over all trees |
| \(c(n)\) | average number of cuts expected for \(n\) points, to make scores comparable |
| \(n\) | number of points each tree sees, 256 by default |
| \(H_{n-1}\) | harmonic number \(1 + \frac{1}{2} + \ldots + \frac{1}{n-1}\) |

**In practice:** fast, needs no scaling and no labels. `contamination` is only the threshold: the share you are willing to look at. scikit-learn returns the score with the sign reversed, so lower is stranger.

#### Which one?
| Situation | Choose |
|---|---|
| Large data, round groups | k-means |
| Odd shapes, noise, unknown number of groups | DBSCAN |
| Overlapping or stretched groups | Gaussian mixture |
| Small data, want to see the hierarchy | hierarchical clustering |
| Looking for strange points, not groups | isolation forest |

#### 🧠 Remember
- DBSCAN needs no number of groups, but a radius that fits the data.
- A Gaussian mixture gives shares instead of hard groups. k-means is its simple special case.
- An anomaly is easy to cut off: few random cuts are enough.
""")

# ─────────────────────────────────────────────── 20 · Hero
ch(4, 'Fewer numbers, same story', ['7'], {
    'principal component analysis': 'Finds the directions in which the data spreads most (PCA).',
    'principal component': 'One of these directions.',
    'singular value decomposition': 'Splits a table of numbers into patterns and their strengths (SVD).',
}, r"""
#### 🪨 Caveman version
> You may paint a mammoth on the wall from **only one side**. From the front you see a blob. From **the side** everybody knows what it is. Choose the side that shows the most.

#### Principal component analysis
You may take one photo of a cloud of points. PCA finds the angle that shows the most. The widest shadow and the shortest way from the points to the line turn out to be the *same* angle.
""" + plot("pca") + r"""
$$
\Sigma = \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})(x_i - \bar{x})^\top
\qquad
\Sigma v_k = \lambda_k v_k
\qquad
z_{ik} = v_k^\top (x_i - \bar{x})
$$

| Symbol | Meaning |
|---|---|
| \(\Sigma\) | covariance matrix of the features |
| \(n\) | number of points |
| \(x_i\) | point \(i\) |
| \(\bar{x}\) | mean of all points |
| \(v_k\) | principal component \(k\): a direction of length 1 (an eigenvector of \(\Sigma\)) |
| \(\lambda_k\) | variance of the shadows along \(v_k\) (its eigenvalue); \(\lambda_1\) is the largest |
| \(z_{ik}\) | coordinate of point \(i\) on component \(k\) |

**Why eigenvectors?** The variance along a direction \(v\) is \(v^\top \Sigma v\). Making it largest while \(v\) keeps length 1 leads exactly to \(\Sigma v = \lambda v\).

**In practice:** center the data always, and scale it when the units differ. The components mix all features, which makes them hard to name. PCA ignores the labels and may discard the direction that separates them.

#### SVD and reconstruction
PCA is also compression: describe each picture as the average plus a little of pattern 1, a little of pattern 2 and so on. A few patterns give a readable picture; the rest is detail and noise.
""" + plot("svd-digits") + r"""
$$
X = U S V^\top
\qquad
\hat{X}_k = U_k S_k V_k^\top
\qquad
\text{kept}(k) = \frac{\sum_{j=1}^{k} s_j^2}{\sum_{j=1}^{p} s_j^2}
$$

| Symbol | Meaning |
|---|---|
| \(X\) | centered data: one row per example, one column per feature |
| \(V\) | its columns are the patterns, the same directions as in PCA |
| \(U\) | how much of each pattern every row contains, scaled to length 1 |
| \(S\) | diagonal matrix of the singular values |
| \(s_j\) | singular value \(j\): strength of pattern \(j\); \(s_j^2 / n = \lambda_j\) of PCA |
| \(U_k, S_k, V_k\) | only the first \(k\) patterns |
| \(\hat{X}_k\) | the best possible copy of \(X\) of rank \(k\), in squared error |
| \(k\) | number of patterns kept |
| \(p\) | number of features |
| \(\text{kept}(k)\) | share of the variance kept |

**In practice:** `PCA(n_components=0.95)` keeps as many components as 95 % of the variance needs. For sparse text counts use `TruncatedSVD`, which does not center; on TF-IDF this is latent semantic analysis.

#### 🧠 Remember
- Most spread kept and least distance lost are the same direction.
- Center always, scale when the units differ.
- A few patterns often carry most of the information.
""")

# ─────────────────────────────────────────────── 21 · Hero
ch(4, 'Maps of data', ['7'], {
    't-SNE': 'Draws points with many features on a flat map so that neighbors stay neighbors.',
    'perplexity': 'About how many neighbors each point should care about in t-SNE.',
    'UMAP': 'A faster relative of t-SNE that can also place new points.',
}, r"""
#### 🪨 Caveman version
> Tie each person to their friends with **rubber bands** and let everybody run. Friends end up together. But how far apart two **groups** stand means nothing.

#### t-SNE
Tie each point to its neighbors with rubber bands, drop everything on a table and let go. Neighbors pull together, strangers push apart, and islands appear.
""" + plot("t-sne") + r"""
$$
p_{j \mid i} = \frac{\exp\left(-\lVert x_i - x_j \rVert^2 / 2 \sigma_i^2\right)}{\sum_{k \ne i} \exp\left(-\lVert x_i - x_k \rVert^2 / 2 \sigma_i^2\right)}
\qquad
p_{ij} = \frac{p_{j \mid i} + p_{i \mid j}}{2n}
$$

$$
q_{ij} = \frac{\left(1 + \lVert y_i - y_j \rVert^2\right)^{-1}}{\sum_{k \ne l} \left(1 + \lVert y_k - y_l \rVert^2\right)^{-1}}
\qquad
\text{KL} = \sum_{i \ne j} p_{ij} \log \frac{p_{ij}}{q_{ij}}
$$

| Symbol | Meaning |
|---|---|
| \(x_i, x_j\) | points in the original space |
| \(y_i, y_j\) | their positions on the 2D map; these are what is learned |
| \(i, j, k, l\) | indexes of points |
| \(n\) | number of points |
| \(\sigma_i\) | width of the neighborhood of point \(i\), set so that it has about as many neighbors as the **perplexity** |
| \(p_{j \mid i}\) | how much \(i\) sees \(j\) as a neighbor |
| \(p_{ij}\) | the same made symmetric |
| \(q_{ij}\) | how close the two are on the map; the heavy tail leaves room between groups |
| \(\text{KL}\) | Kullback–Leibler divergence: mismatch between \(p\) and \(q\), lowered by gradient descent |

| Do not read | Because |
|---|---|
| The size of an island | Dense and loose groups are drawn alike |
| The distance between islands | Mostly neighborhoods are kept, not global distances |
| One picture only | Try perplexities from 5 to 50 and several seeds |

**In practice:** for looking, not as input for a model: it cannot place new points. UMAP is faster, can place new points, and needs the same caution.

| | PCA | t-SNE | UMAP |
|---|---|---|---|
| Kind | Linear | Nonlinear | Nonlinear |
| Keeps | Global variance | Neighborhoods | Neighborhoods, some global shape |
| New points | Yes | No | Yes |
| Same result every time | Yes | Depends on the seed | Depends on the seed |
| Use for | Compression, noise, features | Pictures | Pictures, sometimes features |

#### In code
```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

Z = PCA(n_components=0.95).fit_transform(X_scaled)              # first compress
picture = TSNE(perplexity=30, random_state=0).fit_transform(Z)  # then draw
```

#### 🧠 Remember
- Read neighborhoods only, not sizes and distances of islands.
- Try several perplexities and seeds before you believe a picture.
- Use it for looking, not as input for another model.
""")

# ─────────────────────────────────────────────── 22 · Hero
ch(4, 'Which model would you choose?', ['2', '5'], {
    'baseline': 'The simplest reasonable solution. Everything else has to beat it.',
}, r"""
#### 🪨 Caveman version
> Don't bring **the biggest club** to every hunt. Try the small one first. If it does the job, you are home for dinner.

#### Start simple, then try to beat it
| Situation | Start with | Then try |
|---|---|---|
| Table, predict a number or a category | linear or logistic regression | gradient boosting |
| Few rows, many features | ridge, lasso, linear SVM | naive Bayes for text |
| Every decision must be explained | small decision tree, logistic regression | boosting plus a method that explains single predictions |
| No labels, want groups | k-means | DBSCAN, Gaussian mixture |
| No labels, want strange points | isolation forest | distance to the nearest neighbors |
| Too many similar features | PCA | lasso |

#### How the methods compare
| | Needs scaling | Curved borders | Easy to explain | Many rows |
|---|---|---|---|---|
| Linear and logistic regression | yes | no | yes | yes |
| k-nearest neighbors | yes | yes | by showing the neighbors | slow to predict |
| Naive Bayes | no | mostly no | yes | yes |
| SVM with a kernel | yes | yes | no | slow to train |
| Decision tree | no | in steps | yes | yes |
| Random forest | no | yes | partly | yes |
| Gradient boosting | no | yes | partly | yes |

#### A good answer in an interview
1. **Ask first:** what is predicted, who uses it, what does each kind of mistake cost?
2. **Data:** how many rows, how many positives, which facts exist at prediction time?
3. **Baseline**, then gradient boosting, compared with cross-validation that fits the data (by time, by customer).
4. **Metric and threshold** from the cost of the mistakes.
5. **After launch:** watch the inputs and the real results, and train again when they change.

#### 🧠 Remember
- Start with a baseline, change one thing at a time, and compare with the same folds.
- Say what a mistake costs before you choose a metric.
- Say yourself what your choice costs: accuracy, speed, or how well you can explain the result.
""")

NOTEBOOK = {
    "intro": """
Start here if you've never studied machine learning, or learned it long ago. It covers the classic methods that still run most of the world's predictions: prices, fraud, spam, customer groups. Each chapter adds one idea on top of the previous ones. New words are explained in a box at the top of the chapter where they first appear, and never used before that.

Every picture is computed by really running the method on data, so the numbers you see are real results. Every formula is followed by a table that explains each symbol in it.
""",
    "everyday": ["feature", "label", "gradient", "bias", "variance", "residual", "perceptron", "kernel", "cluster"],  # ordinary words elsewhere
    "chapters": C,
}
