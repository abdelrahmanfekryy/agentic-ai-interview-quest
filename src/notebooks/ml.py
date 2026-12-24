import re

from anim_ml import plot
from sections import Book

book = Book()
ch, section = book.ch, book.section

# Every chapter about a model answers the same nine questions, in this order.
PARTS = [
    "Problem Framing & Hypothesis Space",
    "Core Intuition & Geometry",
    "Objective Function (Loss / Scoring)",
    "Training / Optimization Algorithm",
    "Assumptions & Inductive Biases",
    "Data Requirements & Preprocessing",
    "Regularization & Complexity Control",
    "Evaluation, Diagnostics & Failure Modes",
    "Interpretability & Production Trade-offs",
]


def model(level, name, practice, terms, md):
    """A chapter about one model: named after it, with exactly the nine parts (extra headings use #####)."""
    found = re.findall(r"^#### (.+)$", md, re.M)
    if found != PARTS:
        raise SystemExit(f"ml: chapter '{name}' must have the nine parts in order, but has {found}")
    ch(level, name, practice, terms, md)


def compare(level, title, practice, md):
    """The last chapter of a section: its models side by side, with a picture, a table and how to choose."""
    ch(level, title, practice, {}, md)


section("Foundations", """
What learning from examples means, how a computer does it step by step, and how to find out whether it worked. Everything later builds on these ideas.
""")

ch(0, 'Learning & loss', ['1'], {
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

ch(0, 'Gradient descent', ['1'], {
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
| Everything that uses slopes or distances (most methods outside the tree chapters) | Methods that only ask "is it larger than …?" (the trees, from [[Decision tree]] on) |

#### 🧠 Remember
- A step is slope × learning rate. Too small is slow, too large flies out of the valley.
- A few random rows give a good enough direction, and many cheap steps beat a few perfect ones.
- Scale the features first for every method that uses slopes or distances. Trees don't need it.
""")

ch(1, 'Overfitting, bias & variance', ['1'], {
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

ch(1, 'Cross-validation & data leakage', ['1'], {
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

section("Measuring & explaining", """
How good is a prediction, how honest is a probability, and which facts did the model use? These chapters show you how to measure it. The last one shows the nine questions that every model has to answer from then on.
""")

ch(1, 'Regression metrics', ['3'], {
    'outlier': 'A value far away from all the others.',
    'MSE': 'Mean squared error: the average of the squared misses.',
    'RMSE': 'The square root of the MSE. It has the units of the thing you predict.',
    'MAE': 'Mean absolute error: the average size of a miss.',
}, r"""
#### 🪨 Caveman version
> Ten spears land one step beside the mammoth. One flies **over the hill**. Do you say "one step off, mostly" or "one of us nearly hit the village"? Both are true. You choose **which kind of miss hurts**.

#### MSE, RMSE, MAE and R²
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

**How we get the best constant.** Suppose you must give the *same* prediction \(a\) for everybody. Which one is best?

**Squared error:** set the slope to zero.

$$
\frac{\partial}{\partial a} \frac{1}{n} \sum_{i=1}^{n} (y_i - a)^2 = -\frac{2}{n} \sum_{i=1}^{n} (y_i - a) = 0
\;\;\Rightarrow\;\;
\boxed{a = \bar{y}, \text{ the mean}}
$$

**Absolute error:** the slope of \(\lvert y_i - a \rvert\) is \(-1\) if \(y_i\) lies above \(a\), and \(+1\) if it lies below. The *distance* no longer matters, only the side:

$$
\frac{\partial}{\partial a} \frac{1}{n} \sum_{i=1}^{n} \lvert y_i - a \rvert = \frac{(\text{number below } a) - (\text{number above } a)}{n}
\;\;\Rightarrow\;\;
\boxed{a = \text{the median}}
$$

It is zero when as many values lie below as above. For the values 1, 2, 3, 4, 100 the mean is 22 and the median is 3. That is the whole story of outliers in one line.

| | Pulled by outliers | Best constant prediction |
|---|---|---|
| MSE, RMSE | Strongly | The mean |
| MAE | Little | The median |

#### Mean or median, number by number
You may give only one guess \(a\) for the five values 1, 2, 3, 4 and 10. Slide it from 1 to 5 and look at the last row of the table.
""" + plot("constant-by-hand") + r"""
| Guess \(a\) | Mean of \(y - a\) | Mean squared error | Mean absolute error | Mean of the votes |
|---|---|---|---|---|
| 2 | 2 | 14 | 2.4 | 0.4 |
| **3** (median) | 1 | 11 | **2.2** | **0** |
| **4** (mean) | **0** | **10** | 2.4 | −0.4 |
| 5 | −1 | 11 | 3.0 | −0.6 |

- **For squares the distance counts.** The value 10 pulls with force 6 at \(a = 4\), as much as the 1, 2 and 3 together (3 + 2 + 1).
- **For sizes only the side counts.** The 10 has one vote, like everybody else. Make it 1,000, and the median is still 3.

#### 🧠 Remember
- MSE follows outliers, MAE mostly ignores them. Ask what one big miss costs.
- Report RMSE or MAE in real units. R² says how much better you are than always answering with the mean.
- The best constant for squares is the mean, for sizes the median. Many models use exactly this for their answers.
""")

ch(1, 'Classification metrics', ['3'], {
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

ch(1, 'Calibration', ['3'], {
    'calibration': 'How well a stated probability matches reality: of all cases called "70%", about 70% should be yes.',
    'sigmoid': 'The S-shaped curve that squeezes any number into a probability between 0 and 1.',
    'temperature': 'A number the raw scores are divided by. Above 1, extreme probabilities move toward the middle.',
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

#### 🧠 Remember
- Good ranking and honest probabilities are two different things. Check both.
- Temperature scaling repairs the probabilities without changing the ranking.
- You need honest probabilities as soon as you multiply them with money.
""")

ch(1, 'Permutation importance', [], {
    'permutation importance': 'How much the score drops when the values of one feature are shuffled.',
    'SHAP values': 'Split one single prediction into pushes, one per feature. Together they explain the distance from the average prediction (SHAP).',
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
from sklearn.inspection import permutation_importance

model.fit(X_train, y_train)                                  # any model
result = permutation_importance(model, X_test, y_test, n_repeats=10)
print(result.importances_mean, result.importances_std)
```

#### 🧠 Remember
- Shuffle one column of unseen data and measure the drop.
- Look at the spread: tiny drops may be chance.
- Two similar features hide each other's importance.
""")

ch(1, 'Nine questions for every model', ['1'], {
    'hypothesis space': 'All the answers a model could possibly give, before it sees any data. For a line: all lines.',
    'inductive bias': 'What a model prefers to believe where the data is silent, such as "the relation is straight".',
    'regularization': 'Anything that keeps a model from becoming too complex, such as a penalty for large weights.',
    'early stopping': 'Ending the training when the validation score stops getting better.',
    'one-hot vector': 'A category written as zeros with a single 1, with one column per category.',
    'evaluation': 'Measuring how good a model is, in a way that is close to its later use.',
    'failure mode': 'A typical way in which something goes wrong.',
    'trade-off': 'You get more of one good thing only by giving up some of another.',
    'latency': 'How long one prediction takes.',
    'drift': 'When the world changes after training, so the data the model sees no longer looks like the data it learned from.',
    'baseline': 'The simplest reasonable solution. Everything else has to beat it.',
}, r"""
#### 🪨 Caveman version
> Before you trade for a new spear, you ask the **same questions** as always. What does it hunt? How do you hold it? When does it break? Ask every spear the same, and you can **compare** them.

#### The nine parts
From here on, every chapter about a model has the same nine parts, and every section ends with a comparison. You can read a chapter from top to bottom, or compare one part across all models.

| Part | It answers |
|---|---|
| **Problem Framing & Hypothesis Space** | What goes in, what comes out, and which shapes can it draw at all? |
| **Core Intuition & Geometry** | What is the picture in one sentence? How does it cut, move or compare the points? |
| **Objective Function (Loss / Scoring)** | Which number does training make small or large? What if you take another one? |
| **Training / Optimization Algorithm** | How does it find its parameters? Which knobs are there, and what does it cost? |
| **Assumptions & Inductive Biases** | What does it silently believe about the data? When is that wrong? |
| **Data Requirements & Preprocessing** | What must you do to the data first? |
| **Regularization & Complexity Control** | Which knob makes it simpler, and what happens when you turn it? |
| **Evaluation, Diagnostics & Failure Modes** | How do you check it, and how does it usually break? |
| **Interpretability & Production Trade-offs** | Can you explain it, is it fast, and when is another model better? |

#### Regularization
Each model has a knob for complexity. The most common one is a **penalty**: training pays for every large weight. So the model bends only where the data gives a good reason.
""" + plot("regularization") + r"""
$$
\hat{\theta} = \arg\min_{\theta} \left[ L(\theta) + \lambda \, \Omega(\theta) \right]
$$

| Symbol | Meaning |
|---|---|
| \(\hat{\theta}\) | the learned parameters |
| \(\theta\) | any setting of the parameters |
| \(L(\theta)\) | loss on the training data |
| \(\Omega(\theta)\) | size of the penalty: a measure of complexity, such as the sum of the squared weights |
| \(\lambda\) | price of complexity, chosen by you. 0 means no penalty |

| Way to limit complexity | How it works |
|---|---|
| Penalty | large weights cost something |
| Limits | "at most 5 questions", "at least 20 examples" |
| Early stopping | stop before the noise is learned |
| Averaging | many jumpy models cancel each other's mistakes |

**In practice:** the curve on the right looks similar for every model: too simple on one end, memorizing on the other, and a wide valley in between. Choose the knob by cross-validation. If two settings are about equally good, take the simpler one.

#### The same data for everybody
Most chapters end their part about regularization with a small table of real results. They come from two public data sets that are part of scikit-learn. Every number is an average over repeated five-fold cross-validation.

| Data set | Rows | Features | To predict | Baseline |
|---|---|---|---|---|
| **Breast cancer** | 569 tumors | 30 measurements | harmless or not | always "harmless": 62.7% accuracy |
| **Diabetes** | 442 patients | 10 measurements | how far the disease went after a year | always the mean: RMSE 77.0 |

#### 🧠 Remember
- Ask every model the same nine questions. The answers show where models really differ.
- A penalty, a limit, early stopping and averaging are four ways to the same goal: less variance.
- A number means little without a baseline. 63% accuracy is worth nothing if "always no" gets 62.7%.
""")

section("Regression", """
The answer is a **number**: a price, a time, a temperature. Both models here add up the features, each with its own weight. They differ in one thing only: what a large weight costs.
""")

model(1, 'Linear regression', ['2'], {
    'linear regression': 'Predicting a number as a weighted sum of the features.',
    'residual': 'The error of one prediction, measured on the data: the true value minus the prediction.',
    'closed-form solution': 'A formula that gives the best parameters at once, without repeated steps.',
    'pseudoinverse': 'The best possible replacement for the inverse of a table of numbers. It exists for every table (also called Moore–Penrose inverse).',
    'singular value decomposition': 'Splits a table of numbers into turn · stretch · turn, or: into patterns and their strengths (SVD).',
    'likelihood': 'How probable the data you saw would be if the model were true.',
    'correlation': 'A number from −1 to +1 that says how closely two values follow a straight line together.',
    'standard error': 'How far an estimate, such as a slope, typically lands from the truth when you collect new data of the same size.',
    'confidence interval': 'A range for an unknown number, such as the true slope. Built the 95% way, it contains the truth in 95 of 100 repeated studies.',
    'p-value': 'How often pure chance would give a result at least this extreme if there were no relation at all.',
    'prediction interval': 'A range for one single new value, such as the time of the next delivery.',
    'multicollinearity': 'When features can be predicted from each other, so their weights cannot be told apart.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** regression. How long will this delivery take? What will this house cost?
- **Input:** numbers, one row per example. Categories must become numbers first.
- **Output:** one number, without limits. It can also be negative or absurdly large.
- **What it can draw:** a straight line for one feature, a flat plane for two, and the same flat thing in more dimensions. Nothing bends unless *you* add a bent feature such as \(x^2\).

#### Core Intuition & Geometry
**In one sentence:** pull a straight stick through a cloud of points until all pulls balance, where far points pull much harder.

Draw the line for which the *squares* built on the errors have the smallest total area. A point twice as far away costs four times as much, so the line works hardest on its worst misses.
""" + plot("linear-regression") + r"""
**What the model does to the data:** it projects. Each example is moved straight up or down onto the plane, and the length of that move is its residual. Every feature adds its own share, \(\beta_j x_{ij}\), no matter what the other features say.

#### Objective Function (Loss / Scoring)
Linear regression makes the **sum of squared errors** (SSE) small:

$$
\hat{y}_i = \beta_0 + \beta_1 x_{i1} + \dots + \beta_{\#c} x_{i\#c} = x_i^\top \beta
\qquad
e_i = y_i - \hat{y}_i
\qquad
\text{SSE}(\beta) = \sum_{i=1}^{\#r} e_i^2
$$

| Symbol | Meaning |
|---|---|
| \(i, \#r\) | one row, and the number of rows |
| \(j, \#c\) | one feature, and the number of columns with features |
| \(y_i, \hat{y}_i\) | true value and prediction of row \(i\) |
| \(x_{ij}\) | value of feature \(j\) in row \(i\) |
| \(x_{i1}, \dots, x_{i\#c}\) | all features of row \(i\) |
| \(\beta_0\) | intercept: the prediction when all features are 0 |
| \(\beta_1, \dots, \beta_{\#c}\) | weights: change of \(\hat{y}_i\) when this feature grows by 1 and the others stay |
| \(\beta\) | \(\beta_0\) and all weights in one column |
| \(x_i\) | row \(i\) as a column, with a 1 in front for \(\beta_0\) |
| \(x_i^\top \beta\) | dot product: each entry times its weight, added up |
| \(e_i\) | error of row \(i\), also called its residual |
| \(\text{SSE}(\beta)\) | sum of squared errors: one number for the whole model |

Divided by \(\#r\), the SSE is the **MSE** of the chapter on regression metrics. Both are smallest at the same \(\beta\).

##### The letters in a small table
Five invented deliveries with three features each, so \(\#r = 5\) and \(\#c = 3\). Read them as "number of rows" and "number of columns", where only the feature columns count. The letter \(i\) picks one row and \(j\) picks one feature column.

| Row \(i\) | \(j = 1\): distance in km | \(j = 2\): stops | \(j = 3\): parcels | \(y_i\): minutes | \(\hat{y}_i\) | \(e_i\) |
|---|---|---|---|---|---|---|
| 1 | 8 | 2 | 5 | 51 | 52 | −1 |
| 2 | 4 | **3** | 3 | 41 | 40 | 1 |
| 3 | 1 | 0 | 1 | 14 | 15 | −1 |
| 4 | 5 | 1 | 2 | 35 | 33 | 2 |
| 5 | 5 | 3 | 1 | 38 | 39 | −1 |

- **One cell:** the bold 3 is \(x_{22}\), row \(i = 2\) and feature \(j = 2\). In \(x_{ij}\) the row always comes first, so \(x_{13} = 5\) is the parcels of delivery 1.
- **Counting or pointing:** \(\#r\) and \(\#c\) stay 5 and 3 for the whole table. \(i\) runs from 1 to \(\#r\), and \(j\) runs from 1 to \(\#c\).
- **One weight per feature, not per row:** the smallest SSE is at \(\beta_0 = 10\), \(\beta_1 = 3\), \(\beta_2 = 4\) and \(\beta_3 = 2\). That makes \(\#c + 1 = 4\) numbers to learn, because \(\beta_0\) belongs to no column.
- **One prediction:** for row 2, \(\hat{y}_2 = 10 + 3 \cdot 4 + 4 \cdot 3 + 2 \cdot 3 = 40\). The truth is 41, so \(e_2 = 1\).
- **The whole model:** \(\text{SSE} = 1 + 1 + 1 + 4 + 1 = 8\).

**What if you swap the loss?**

| Loss | The line then aims at | Choose it when |
|---|---|---|
| Squared error | the mean | big misses are really worse, few outliers |
| Absolute error | the median | outliers are common and should not decide |
| Huber: squares for small misses, sizes for large ones | something in between | you want both: smooth and robust |
| Quantile loss with 0.9 | a value that 90% stay below | you must promise a time, not guess the middle |

##### Why squares? Maximum likelihood
Turn the question around: which settings would make the data we saw *least surprising*? Slide the bell curve until the points sit under its tall part.
""" + plot("maximum-likelihood") + r"""
$$
\hat{\theta} = \arg\max_{\theta} \sum_{i=1}^{\#r} \log p(x_i \mid \theta)
\qquad
p(x \mid \mu, \sigma) = \frac{1}{\sigma \sqrt{2 \pi}} \exp\left(-\frac{(x - \mu)^2}{2 \sigma^2}\right)
$$

| Symbol | Meaning |
|---|---|
| \(\hat{\theta}\) | the most likely parameters |
| \(\arg\max\) | "the value that makes what follows largest" |
| \(\#r\) | number of examples |
| \(x_i\) | example \(i\) |
| \(p(x \mid \theta)\) | probability density of \(x\) if the parameters were \(\theta\) |
| \(\log\) | natural logarithm; turns a product into a sum and keeps the same maximum |
| \(\mu, \sigma\) | center and width of the bell curve; here \(\theta\) is \(\mu\) |
| \(\exp, \pi\) | exponential function, and 3.14159… |

**How we get there.** The recipe is the one from the line: write the formula, take the slope, set it to zero. The logarithm of one bell value is short, because \(\log\) and \(\exp\) cancel:

$$
\ell(\mu, \sigma) = \sum_{i=1}^{\#r} \log p(x_i \mid \mu, \sigma) = -\#r \log \sigma - \#r \log \sqrt{2\pi} - \frac{1}{2\sigma^2} \sum_{i=1}^{\#r} (x_i - \mu)^2
$$

Slope for the center, set to zero:

$$
\frac{\partial \ell}{\partial \mu} = \frac{1}{\sigma^2} \sum_{i=1}^{\#r} (x_i - \mu) = 0
\;\;\Rightarrow\;\;
\boxed{\hat{\mu} = \frac{1}{\#r} \sum_{i=1}^{\#r} x_i}
$$

Slope for the width, set to zero (multiply by \(\sigma^3\) and solve):

$$
\frac{\partial \ell}{\partial \sigma} = -\frac{\#r}{\sigma} + \frac{1}{\sigma^3} \sum_{i=1}^{\#r} (x_i - \mu)^2 = 0
\;\;\Rightarrow\;\;
\boxed{\hat{\sigma}^2 = \frac{1}{\#r} \sum_{i=1}^{\#r} (x_i - \hat{\mu})^2}
$$

Here \(\ell\) is the log-likelihood, and the hats mark the best values. So the plain mean isn't just a habit: it is the most likely center. For the eight points in the picture, \(\hat{\mu} = 32.1 / 8 = 4.01\).

**From the bell to the squared error.** Let every row have its own bell for its true value \(y_i\), with the prediction in the center: \(\mu_i = x_i^\top \beta\). The only part of \(\ell\) that depends on \(\beta\) is \(-\frac{1}{2\sigma^2} \sum_i (y_i - x_i^\top \beta)^2 = -\frac{1}{2\sigma^2} \text{SSE}(\beta)\). Making it as large as possible means making the SSE as small as possible.

**Why it matters:** it explains where losses come from. Bell-shaped noise gives the **squared error**; a coin flip gives the **log loss**; heavy-tailed (Laplace) noise gives the **absolute error**.

##### The bell, number by number
Four values, 2, 3, 5 and 6, and a bell that starts in the wrong place. Watch the last number of the table: the sum of the logarithms.
""" + plot("likelihood-by-hand") + r"""
| Guess | Mean of \(x - \mu\) | Sum of the logs |
|---|---|---|
| \(\mu = 2, \sigma^2 = 1\) | 2.00 | −16.68 |
| \(\mu = 3, \sigma^2 = 1\) | 1.00 | −10.68 |
| \(\mu = 4, \sigma^2 = 1\) | **0** | −8.68 |
| \(\mu = 4, \sigma^2 = 2.5\) | 0 | **−7.51** |

- **The mean of \(x - \mu\) is the compass.** Positive means "move right". At 0 you have arrived.
- **Badly explained values dominate.** At \(\mu = 2\), the value 6 alone costs −8.92, more than the three others together.
- **Too narrow is as wrong as too wide.** The right width \(\sigma^2\) is the mean of the squares: (4 + 1 + 1 + 4) / 4 = 2.5.

#### Training / Optimization Algorithm
Linear regression has a **closed-form solution**: one formula that gives the best weights at once, without walking downhill. The next picture shows the way downhill. The one after it derives this formula in ten lines:

$$
\hat{\beta} = (X^\top X)^{-1} X^\top y
$$

| Symbol | Meaning |
|---|---|
| \(X\) | table with one row \(x_i^\top\) per example. Its first column is all ones, for \(\beta_0\) |
| \(y\) | vector of all true values |
| \(\hat{\beta}\) | the best \(\beta\): the hat marks the solution |
| \((\cdot)^{-1}\) | matrix inverse |

With a **single feature** it becomes a formula you can work out on paper:

$$
\hat{\beta}_1 = \frac{\sum_{i=1}^{\#r} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{\#r} (x_i - \bar{x})^2}
\qquad
\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}
$$

Here \(x_i\) is just the one feature of row \(i\), and \(\bar{x}\) and \(\bar{y}\) are the means of the feature and of the true values. The second part says that the best line always goes through the middle of the data.

##### The fit, number by number
Here is the whole fit with four points that you can check by hand. Each step does the same four things: **predict, measure, find downhill, move**. Use **Pause** and **Step** to stop and check the numbers.
""" + plot("linear-regression-by-hand") + r"""
$$
e_i = y_i - (\beta_0 + \beta_1 x_i)
\qquad
\frac{\partial\, \text{SSE}}{\partial \beta_1} = -2 \sum_{i=1}^{\#r} e_i x_i
\qquad
\frac{\partial\, \text{SSE}}{\partial \beta_0} = -2 \sum_{i=1}^{\#r} e_i
$$

$$
\beta_1 \leftarrow \beta_1 - \eta \frac{\partial\, \text{SSE}}{\partial \beta_1}
\qquad
\beta_0 \leftarrow \beta_0 - \eta \frac{\partial\, \text{SSE}}{\partial \beta_0}
$$

| Symbol | Meaning |
|---|---|
| \(x_i, y_i\) | feature and true value of point \(i\) |
| \(\#r\) | number of points, here 4 |
| \(\beta_1, \beta_0\) | slope and intercept of the line; both start at 0 |
| \(e_i\) | error of point \(i\): positive when the line is too low |
| \(\frac{\partial\, \text{SSE}}{\partial \beta_1}, \frac{\partial\, \text{SSE}}{\partial \beta_0}\) | slope of the SSE when only \(\beta_1\), or only \(\beta_0\), changes |
| \(\eta\) | learning rate, here 0.005 |
| \(\leftarrow\) | "becomes" |

| After step | \(\beta_1\) | \(\beta_0\) | SSE |
|---|---|---|---|
| 0 | 0.00 | 0.00 | 138.00 |
| 1 | 0.64 | 0.22 | 61.70 |
| 2 | 1.07 | 0.37 | 27.85 |
| 3 | 1.35 | 0.47 | 12.84 |
| 5 | 1.66 | 0.58 | 3.23 |
| 10 | 1.88 | 0.66 | 0.91 |
| 100 | 1.86 | 0.81 | 0.82 |
| 1,000 | 1.80 | 1.00 | 0.80 |

**Check it with the closed-form solution.** The means are \(\bar{x} = 2.5\) and \(\bar{y} = 5.5\).

| \(x_i\) | \(y_i\) | \(x_i - \bar{x}\) | \(y_i - \bar{y}\) | product | \((x_i - \bar{x})^2\) |
|---|---|---|---|---|---|
| 1 | 3 | −1.5 | −2.5 | 3.75 | 2.25 |
| 2 | 4 | −0.5 | −1.5 | 0.75 | 0.25 |
| 3 | 7 | 0.5 | 1.5 | 0.75 | 0.25 |
| 4 | 8 | 1.5 | 2.5 | 3.75 | 2.25 |
| | | | **sum** | **9** | **5** |

So \(\hat{\beta}_1 = 9 / 5 = 1.8\) and \(\hat{\beta}_0 = 5.5 - 1.8 \cdot 2.5 = 1\): exactly where the 1,000 steps ended.

**What the numbers show:**
- **The minus sign does the steering.** The line starts too low, so the errors are positive, the slopes are negative, and \(\beta_1\) and \(\beta_0\) go up.
- **Big misses make big steps.** As the errors shrink, so do the slopes, and the steps get shorter on their own.
- **\(x\) sets the pull on \(\beta_1\).** A point far to the right turns the line more than a point near 0 with the same error.
- **The last bit is slow.** Ten steps remove nearly all of the SSE. Then \(\beta_1\) is slightly too large and \(\beta_0\) too small, and they need hundreds of tiny steps to trade places. Scaling the features fixes this.
- **It stops when the pulls cancel, not when the SSE is 0.** At the end the errors are 0.2, −0.6, 0.6 and −0.2. Their sum is 0, and so is their sum after multiplying by \(x\). An SSE of 0.80 is the best any straight line can do here.

##### The closed-form solution in ten lines
The SSE is a bowl over all possible \(\beta\). At its bottom the ground is flat. So we write the SSE down, ask where **all its slopes are zero**, and solve for \(\beta\). Use **Step** to go line by line, and watch where each colored part comes from.
""" + plot("closed-form") + r"""
| Symbol | Meaning |
|---|---|
| \(\hat{y}_i, y_i, e_i\) | prediction, true value and error of row \(i\) |
| \(x_{i1}, \dots, x_{i\#c}\) | the \(\#c\) features of row \(i\) |
| \(x_i^\top\) | row \(i\) lying on its side, with a 1 in front |
| \(\beta_0, \dots, \beta_{\#c}\) | intercept and weights |
| \(\beta, \hat{\beta}\) | all of them in one column; with the hat: the best ones |
| \(\#r, \#c\) | number of rows, number of columns with features |
| \(\text{SSE}(\beta)\) | sum of squared errors, for this choice of \(\beta\) |
| \(y\) | (without \(i\)) column of all true values |
| \(X\) | table of all rows \(x_i^\top\): \(\#r\) rows and \(\#c + 1\) columns |
| \(\lVert \cdot \rVert_2^2\) | squared length of a column: the sum of its squares |
| \({}^\top\) | turned on its side: rows become columns |
| \(\nabla_\beta\) | gradient: the slopes for all entries of \(\beta\), in one column |
| \(0\) | (in line 8) a column of zeros |
| \((\cdot)^{-1}\) | matrix inverse: the matrix version of "divide by" |
| \(a, A\) | (in the notes of line 8) any column, and any table that equals its own \(A^\top\), such as \(X^\top X\) |

**Is it really the bottom, and not a top?** Take the slope of line 8 once more: the bend is \(2 X^\top X\). In any direction \(v\) it is \(2 v^\top X^\top X v = 2 \lVert X v \rVert_2^2\). That is a sum of squares, so it is never negative. The bowl opens upward everywhere.

**With one feature you can see it.** The two slopes of line 8, for \(\beta_0\) and \(\beta_1\), become flat one after the other:
""" + plot("least-squares-derivation") + r"""
##### From the formula to the pseudoinverse
Line 10 has a weak spot: it needs the inverse of \(X^\top X\), and that doesn't always exist. So we go on. Everything in front of \(y\) is one table, made from \(X\) alone. We give it a name, \(X^+\), and rewrite it until no inverse is left. What remains is the **Moore–Penrose pseudoinverse**, which exists for every \(X\).

Lines 19 to 22 then prove the four rules by which Moore and Penrose defined it.
""" + plot("closed-form-pseudoinverse") + r"""
$$
\boxed{\;
X^+ = V \Sigma^+ U^\top
\qquad
\hat{\beta} = X^+ y
\qquad
\sigma_j^+ = \begin{cases} 1 / \sigma_j & \text{if } \sigma_j > 0 \\ 0 & \text{if } \sigma_j = 0 \end{cases}
\;}
$$

| Symbol | Meaning |
|---|---|
| \(X^+\) | the pseudoinverse of \(X\): \(\#c + 1\) rows, \(\#r\) columns |
| \(U, V\) | square tables that only turn things and change no length: \(U^\top U = I\), \(V^\top V = I\) |
| \(I\) | identity matrix: ones on the diagonal, zeros elsewhere. It changes nothing |
| \(\Sigma\) | the stretches: zeros everywhere, except on the diagonal |
| \(\sigma_j\) | stretch number \(j\), a "singular value": 0 or larger |
| \(\Sigma^+, \sigma_j^+\) | the stretches undone, where that is possible |

This split \(X = U \Sigma V^\top\) is the singular value decomposition. It exists for *every* table.

| Rule of Moore and Penrose | In words | Line |
|---|---|---|
| **1.** \(X X^+ X = X\) | there and back and there again is the same as going once | 21 |
| **2.** \(X^+ X X^+ = X^+\) | the same, starting from the other side | 22 |
| **3.** \((X X^+)^\top = X X^+\) | \(X X^+\) throws a straight shadow, at a right angle | 20 |
| **4.** \((X^+ X)^\top = X^+ X\) | the same for the weights | 20 |

**Why is there only one such table?** Suppose \(P\) and \(Q\) both obey the rules. Rules 1 and 3 give \(XP = (XQX)P = (XQ)^\top (XP)^\top = (XPXQ)^\top = (XQ)^\top = XQ\). In the same way, rules 1 and 4 give \(PX = QX\). So \(P = PXP = PXQ = QXQ = Q\).

**Why is line 18 right even without an inverse?** Lines 11 to 16 used the inverse, so here is a way without it. Turning changes no length, so turn the errors by \(U^\top\):

$$
\text{SSE}(\beta) = \lVert y - U \Sigma V^\top \beta \rVert_2^2 = \lVert c - \Sigma g \rVert_2^2 = \sum_{j} (c_j - \sigma_j g_j)^2
\qquad
c = U^\top y, \;\; g = V^\top \beta
$$

Now every part stands alone. If \(\sigma_j > 0\), then \(g_j = c_j / \sigma_j\) makes its part 0. If \(\sigma_j = 0\), then \(g_j\) changes nothing, and we take the shortest choice, \(g_j = 0\). Together that is \(g = \Sigma^+ c\), and turning back gives \(\hat{\beta} = V \Sigma^+ U^\top y\). So \(X^+ y\) is always a best answer, and the shortest one.

| Symbol | Meaning |
|---|---|
| \(P, Q\) | two tables that could both be the pseudoinverse |
| \(c, c_j\) | the true values, turned; and number \(j\) of them. If \(j\) is larger than \(\#c + 1\), there is no \(\sigma_j\), and \(c_j^2\) always stays |
| \(g, g_j\) | the weights, turned; and number \(j\) of them |

**By hand, for our four points:**
""" + plot("pseudoinverse-by-hand") + r"""
The bottom row of \(X^+\), divided by 20, is −0.3, −0.1, 0.1, 0.3. These are exactly \((x_i - \bar{x}) / 5\), the parts of the formula for one feature. So the short formula from the start of this part is just line 10 with \(\#c = 1\).

**What the pseudoinverse does:**
""" + plot("pseudoinverse-projection") + r"""
A real inverse would undo \(X\) and hit \(y\) exactly. That is impossible here: there are more points than weights, and \(y\) doesn't lie on the sheet. The pseudoinverse does the best thing that is possible. It gives the \(\beta\) of the *closest* point on the sheet.

**When there is no inverse:** line 10 breaks down if one column of \(X\) can be built from the others. Line 18 still works.
""" + plot("pseudoinverse-twins") + r"""
In this picture \(\beta_1\) and \(\beta_2\) are the weights of the two equal features, and the stretches are 3.16 and 0. In general:

| Case | What \(X^+ y\) gives you |
|---|---|
| As many rows as columns, and an inverse exists | the exact solution: \(X^+ = X^{-1}\) |
| More rows than columns, and no column can be built from the others | the least squares solution, \((X^\top X)^{-1} X^\top y\) |
| A column can be built from the others, or there are more columns than rows | of all best solutions, the one with the shortest \(\hat{\beta}\) |

**What the derivation tells you:**
- **Nothing is left to use.** Line 9 can be written as \(X^\top (y - X\hat{\beta}) = 0\). So the errors of the best model add up to 0, and so do the errors times any feature.
- **Many features cost nothing extra.** The ten lines are the same for 1 and for 1,000 features.
- **Why squares:** they give slopes that are straight lines in \(\beta\), so "slope = 0" can be solved on paper. With absolute errors it can't.

**In practice:** don't type the formula with the inverse. It loses digits when columns are similar. `np.linalg.lstsq(X, y)` and scikit-learn's `LinearRegression` solve the same problem through the singular value decomposition, so they also survive twins:

```python
import numpy as np

X = np.array([[1, 1], [1, 2], [1, 3], [1, 4]])            # a column of ones, and x
y = np.array([3, 4, 7, 8])

np.linalg.inv(X.T @ X) @ X.T @ y                          # [1.0, 1.8]: line 10
np.linalg.pinv(X) @ y                                     # [1.0, 1.8]: line 18, works for every X
np.linalg.lstsq(X, y)[0]                                  # [1.0, 1.8]: the one to use
```

##### What it costs
| Way | Time | Use it when |
|---|---|---|
| Closed-form solution | grows with \(\#r \cdot \#c^2\) | up to some thousand features. The default |
| Gradient descent on mini-batches | grows with \(\#r \cdot \#c\) per epoch | the data doesn't fit into memory, or keeps coming |

Here \(\#r\) is the number of rows and \(\#c\) the number of columns with features. There is no hyperparameter in the plain version. If no column can be built from the others, the SSE is a bowl with one bottom, so both ways end at the same place.

#### Assumptions & Inductive Biases
It believes that the world is **straight** and that effects **add up**: one more kilometer costs the same number of minutes on a short and on a long way, in rain and in sunshine.

- **It helps** when you have few rows. A strong belief needs little data, and beyond the data a line goes on in a calm way.
- **It hurts** when effects bend, level off, or depend on each other.

The line itself needs little. The *statements about how exact it is* in the part about evaluation need more. The residuals show whether you may make them: turn the line flat and look at what is left.
""" + plot("residual-plots") + r"""
$$
y_i = x_i^\top \beta + \varepsilon_i
\qquad
\varepsilon_i \sim \mathcal{N}(0, \sigma^2) \text{, independent}
$$

| Symbol | Meaning |
|---|---|
| \(x_i, y_i\) | features (with a 1 in front) and true value of row \(i\) |
| \(\beta\) | the true intercept and weights, which nobody knows |
| \(\varepsilon_i\) | random error of row \(i\). The residuals \(e_i\) are our best guess of it |
| \(\sim \mathcal{N}(0, \sigma^2)\) | "follows a bell curve with center 0 and variance \(\sigma^2\)" |
| \(\sigma\) | typical size of the errors, the same for every row |

| Assumption | Broken when the residuals show | What suffers | What helps |
|---|---|---|---|
| **Straight line** | a bow or a wave | the predictions | add \(x^2\), use \(\log x\), or another model |
| **Same spread** everywhere | a funnel | intervals and p-values | predict \(\log y\), or use robust standard errors |
| **Independent rows** | long runs above or below zero | intervals are far too narrow | use differences, or a time series model |
| **Bell-shaped errors** | long tails, extreme points | intervals, mostly with few rows | more rows; check the outliers |
| **Features differ** from each other | not visible here | the single weights | see the next picture |

**In practice:** a common mistake is to demand bell-shaped *features* or a bell-shaped \(y\). Only the **errors** matter.

##### Features that tell the same story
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

#### Data Requirements & Preprocessing
| Topic | What to do |
|---|---|
| **Scaling** | Not needed for the closed-form solution. Needed for gradient descent, for penalties, and to compare the sizes of weights |
| **Categories** | One-hot vectors. Leave one category out, or the columns always add up to 1 and copy the intercept |
| **Missing values** | It can't handle them. Fill in the median, and add a column "was missing" |
| **Outliers** | Very sensitive, because of the squares. Check them, or use the Huber loss |
| **Long right tail**, such as prices | Predict \(\log y\). Then effects multiply instead of adding up |

**Features that unlock it:** squares and other curves of \(x\), products such as "distance × rush hour", logarithms of amounts, and day of the week as categories. The model is only linear in the *weights*, so it can draw any curve that you hand to it.

#### Regularization & Complexity Control
The plain version has no knob. The number of features is its complexity. With as many features as rows it hits every training point exactly and learns nothing.

| Diabetes data | Training RMSE | New data RMSE |
|---|---|---|
| Always the mean | 77.0 | 77.0 |
| 10 features | 53.3 | **54.9** |
| 65 features: also all squares and products | **48.1** | 60.2 |

More features always lower the training error. Here they made the model *worse* on new patients. Two ways out: choose fewer features, or keep them all and put a price on large weights. That is the next chapter.

#### Evaluation, Diagnostics & Failure Modes
**Metric:** RMSE or MAE in real units, and \(R^2\) next to it. On the diabetes data \(R^2\) is 0.52 in training and 0.48 on new patients. **Split:** by time if the data has a time, by customer if customers repeat. **Leakage trap:** means for filling gaps and scaling that were computed on all rows.

A computer draws a line through *any* points, even through random ones. So also ask whether the line means something. One example comes back in the next pictures: 12 deliveries with their distance and time, and the best line through them, time = 8.44 + 3.32 · distance.

##### Correlation
Put a cross through the middle of the points. Points in the upper right and lower left say "both go up together". Points in the other two corners say the opposite. Correlation is the balance of these votes, and far-out points count more.
""" + plot("correlation") + r"""
$$
r = \frac{\sum_{i=1}^{\#r} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{\#r} (x_i - \bar{x})^2} \, \sqrt{\sum_{i=1}^{\#r} (y_i - \bar{y})^2}}
\qquad
R^2 = r^2
$$

| Symbol | Meaning |
|---|---|
| \(r\) | correlation, from −1 to +1 |
| \(\#r\) | number of points |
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

##### Is the slope real?
Our slope is 3.32 minutes per km. Twelve other deliveries would have given another number. How different? Here we can cheat: we know how the data was made, so we collect again, 500 times.
""" + plot("slope-uncertainty") + r"""
In real life you have only one sample. Luckily, its residuals are enough to *estimate* the width of that bell:

$$
s = \sqrt{\frac{\text{SSE}(\hat{\beta})}{\#r - 2}}
\qquad
\text{SE} = \frac{s}{\sqrt{\sum_{i=1}^{\#r} (x_i - \bar{x})^2}}
$$

$$
t = \frac{\hat{\beta}_1}{\text{SE}}
\qquad
\text{95\% interval} = \hat{\beta}_1 \pm t^{*} \cdot \text{SE}
$$

| Symbol | Meaning | Deliveries |
|---|---|---|
| \(\#r\) | number of rows | 12 |
| \(x_i\) | feature of row \(i\) | |
| \(\text{SSE}(\hat{\beta})\) | sum of squared errors of the fitted line | 319 |
| \(\bar{x}\) | mean of the feature | 5.21 km |
| \(s\) | typical size of an error | 5.65 min |
| \(\#r - 2\) | "degrees of freedom": two rows' worth of information went into slope and intercept | 10 |
| \(\hat{\beta}_1\) | fitted slope | 3.32 |
| \(\text{SE}\) | standard error of the slope | 5.65 / √91.2 = 0.59 |
| \(t\) | how many standard errors the slope is away from 0 | 3.32 / 0.59 = 5.6 |
| \(t^{*}\) | how many are needed for 95%: about 2, a bit more with few rows | 2.23 |

**How we get the standard error.** Start from the formula for the slope. It is a weighted sum of the \(y_i\):

$$
\hat{\beta}_1 = \sum_{i=1}^{\#r} c_i y_i
\qquad
c_i = \frac{x_i - \bar{x}}{\sum_{k=1}^{\#r} (x_k - \bar{x})^2}
$$

Now put in where the data comes from, \(y_i = \beta_0 + \beta_1 x_i + \varepsilon_i\). Because \(\sum_i c_i = 0\) and \(\sum_i c_i x_i = 1\), the intercept disappears and the true slope is left, plus noise:

$$
\hat{\beta}_1 = \beta_1 + \sum_{i=1}^{\#r} c_i \varepsilon_i
$$

The noise is 0 on average, so \(\hat{\beta}_1\) is **right on average** ("unbiased"). For independent errors variances add up, and a factor \(c_i\) counts squared:

$$
\text{Var}(\hat{\beta}_1) = \sigma^2 \sum_{i=1}^{\#r} c_i^2 = \frac{\sigma^2}{\sum_{i=1}^{\#r} (x_i - \bar{x})^2}
\;\;\Rightarrow\;\;
\boxed{\text{SE} = \frac{s}{\sqrt{\sum_{i=1}^{\#r} (x_i - \bar{x})^2}}}
$$

The last step takes the square root and replaces the unknown \(\sigma\) by its estimate \(s\). Why \(\#r - 2\) in \(s\)? The line was chosen to lie close to exactly these points, so the residuals are a little too small. They must obey two equations (they add up to 0, also after multiplying by \(x_i\)), so only \(\#r - 2\) of them are free.

| New symbol | Meaning |
|---|---|
| \(c_i, y_i\) | pull of row \(i\) on the slope: large at the ends, 0 in the middle. And its true value |
| \(\beta_1, \beta_0\) | the true slope and intercept |
| \(\varepsilon_i\) | random error of row \(i\), with variance \(\sigma^2\) |
| \(\text{Var}\) | variance over many repeated samples |

**What it says about our deliveries:**

- **Confidence interval:** 3.32 ± 2.23 · 0.59, so from **2.00 to 4.64** minutes per km. The truth (3) is inside.
- **p-value:** assume that distance does not matter, so the true slope is 0. How often would chance alone put the slope 5.6 or more standard errors away from it? About 2 times in 10,000. So "no relation" is hard to believe.

| What makes the standard error smaller | Why |
|---|---|
| More rows | 4 times the rows cut it in half |
| Less noise | smaller \(s\) |
| \(x\) values far apart | a long stick is easier to aim than a short one |

**In practice:** a small p-value means "hard to explain by chance alone". It does not mean "large" or "important", and it is not the probability that there is no relation. With a million rows even a useless slope gets a tiny p-value. Report the interval: it shows the size *and* the doubt.

##### Two different questions, two bands
"How long do 5 km take **on average**?" and "How long will **this** delivery take?" have the same best answer, 25 minutes. But the second one is much less certain, because every delivery has its own bad luck.
""" + plot("two-intervals") + r"""
$$
\text{line: } \hat{y}_0 \pm t^{*} s \sqrt{\frac{1}{\#r} + \frac{(x_0 - \bar{x})^2}{\sum_{i=1}^{\#r} (x_i - \bar{x})^2}}
$$

$$
\text{one new value: } \hat{y}_0 \pm t^{*} s \sqrt{1 + \frac{1}{\#r} + \frac{(x_0 - \bar{x})^2}{\sum_{i=1}^{\#r} (x_i - \bar{x})^2}}
$$

| Symbol | Meaning |
|---|---|
| \(x_0\) | the new distance |
| \(\hat{y}_0\) | the prediction for it |
| \(t^{*}\) | about 2 (2.23 with 12 rows) |
| \(s\) | typical size of an error |
| \(\#r\) | number of rows: \(1/\#r\) shrinks when you collect more |
| \(x_i, \bar{x}\) | the known distances and their mean. Farther from the middle means less certain |
| \(1\) | the extra 1 is the bad luck of the single delivery. It never shrinks |

| For 5 km, from 12 deliveries | Range | Use it to |
|---|---|---|
| Confidence interval | 25.1 ± 3.6 min | plan the average, compare two cities |
| Prediction interval | 25.1 ± 13.1 min | make a promise to one customer |

**In practice:** both bands trust that the line goes on straight. Beyond the data nobody has checked that. A formula fitted on 1 to 10 km has nothing reliable to say about 50 km.

##### How it usually fails
| You see | Likely reason | What to do |
|---|---|---|
| A bow in the residuals | the relation bends | add a curve of the feature |
| A few points decide the slope | outliers far out in \(x\) | check them, or use the Huber loss |
| Weights jump after retraining | features that tell the same story | combine them, or use a penalty |
| Nonsense far from the data | a straight line goes on for ever | limit the inputs, or say "I don't know" |

#### Interpretability & Production Trade-offs
**Explaining it** is its great strength. A weight says how much the prediction changes when this feature grows by 1 *and the others stay the same*. For one single prediction, the push of a feature is its weight × (its value − its average), and for a linear model with independent features this is exactly the SHAP value.

**Example:** the delivery line has the weight 3.32, and the average distance is 5.21 km. A delivery of 8 km gets a push of 3.32 · (8 − 5.21) = +9.3 minutes.

| In production | |
|---|---|
| Training | seconds, even for a million rows |
| Latency | one multiplication per feature: nothing is faster |
| Drift | a new relation needs new weights, but retraining is cheap. Watch the mean of the residuals: it should stay near 0 |
| Go simpler | with a handful of rows, take the mean of similar cases |
| Go more complex | if the residuals keep a shape, whatever features you add |

```python
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

LinearRegression().fit(X, y).predict(X_new)               # for predictions
print(sm.OLS(y, sm.add_constant(X)).fit().summary())      # for intervals and p-values
```
""")

model(1, 'Ridge & lasso', ['2'], {
    'ridge': 'Linear regression with a penalty on the squared weights (L2). Shrinks all of them.',
    'lasso': 'Linear regression with a penalty on the size of the weights (L1). Sets many of them to exactly zero.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** regression with many features, or with features that tell the same story. Lasso also answers a second question: *which* features do we need?
- **Input and output:** the same as for linear regression: numbers in, one number out.
- **What it can draw:** the same flat planes as linear regression. The penalty doesn't add new shapes. It makes the steep ones expensive.

#### Core Intuition & Geometry
**In one sentence:** you may carry only a small bag, so ridge takes a little of everything, and lasso takes only what you really need.

Give the weights a budget. Ridge limits the sum of their squares (a circle), lasso the sum of their sizes (a diamond). The solution is where the loss contour first touches the shape, and a diamond is usually touched at a *corner*, where a weight is exactly zero.
""" + plot("ridge-lasso") + r"""

#### Objective Function (Loss / Scoring)
Both add a price for large weights to the SSE of linear regression:

$$
L_{\text{ridge}} = \sum_{i=1}^{n} (y_i - x_i^\top \beta)^2 + \lambda \sum_{j=1}^{p} \beta_j^2
$$

$$
L_{\text{lasso}} = \sum_{i=1}^{n} (y_i - x_i^\top \beta)^2 + \lambda \sum_{j=1}^{p} \lvert \beta_j \rvert
$$

| Symbol | Meaning |
|---|---|
| \(L_{\text{ridge}}, L_{\text{lasso}}\) | the losses that are minimized |
| \(n, p\) | number of examples, number of features |
| \(x_i, y_i\) | features and true value of example \(i\) |
| \(x_i^\top \beta\) | prediction for row \(i\), with the intercept \(\beta_0\) inside |
| \(\beta_1, \dots, \beta_p\) | the weights. The sum of the penalty starts at \(j = 1\), so \(\beta_0\) is not penalized |
| \(\beta_j\) | weight of feature \(j\) |
| \(\lvert \beta_j \rvert\) | its size without the sign |
| \(\lambda\) | strength of the penalty; a larger \(\lambda\) is a smaller budget |

**What if you swap the penalty?** This is the only difference between the two, and it changes the result completely:

| | Ridge (L2) | Lasso (L1) | Elastic net |
|---|---|---|---|
| Weights | All small, none zero | Many exactly zero | Some zero |
| Correlated features | Shares the weight | Picks one, rather arbitrarily | Keeps groups |
| Use when | Most features matter a little | Few features matter | Unsure |

#### Training / Optimization Algorithm
**How we get there.** Take one feature, with the means already subtracted, so that \(\beta_0\) disappears and \(\beta\) is a single number. Two sums are all we need: \(S = \sum_i x_i^2\) and \(P = \sum_i x_i y_i\). Without a penalty the best weight is \(P / S\).

**Ridge:** take the slope and set it to zero.

$$
\frac{\partial L_{\text{ridge}}}{\partial \beta} = -2 (P - S \beta) + 2 \lambda \beta = 0
\;\;\Rightarrow\;\;
\boxed{\beta = \frac{P}{S + \lambda}}
$$

The penalty makes the *denominator* larger. The weight shrinks, but it reaches 0 only for an endless \(\lambda\).

**Lasso:** the slope of \(\lvert \beta \rvert\) is \(+1\) for positive \(\beta\) and \(-1\) for negative \(\beta\). For \(P > 0\):

$$
-2 (P - S \beta) + \lambda = 0
\;\;\Rightarrow\;\;
\boxed{\beta = \frac{P - \lambda / 2}{S} \;\text{ if } P > \lambda / 2, \text{ otherwise } 0}
$$

The penalty *subtracts* a fixed amount. If \(P\) is smaller than that amount, moving away from 0 costs more than it gains, so the weight stays at **exactly 0**. (For negative \(P\) it is the mirror image.)

**With the four points of [[Linear regression]]**, \(S = 5\) and \(P = 9\):

| \(\lambda\) | Ridge: \(9 / (5 + \lambda)\) | Lasso: \((9 - \lambda/2) / 5\) |
|---|---|---|
| 0 | 1.80 | 1.80 |
| 5 | 0.90 | 1.30 |
| 20 | 0.36 | **0** |

**With many features**, ridge still has a closed-form solution. The steps are the same as in [[Linear regression]]. Here \(\beta\) holds only the weights: there is no intercept, because all means are subtracted:

$$
-2 X^\top (y - X\beta) + 2 \lambda \beta = 0
\;\;\Rightarrow\;\;
\boxed{\hat{\beta} = (X^\top X + \lambda I)^{-1} X^\top y}
$$

\(X\) is the table of centered features, \(y\) the vector of centered true values, and \(I\) the identity matrix: ones on the diagonal, zeros elsewhere. Adding \(\lambda\) to the diagonal makes the inverse exist, even if features are copies of each other. If \(\lambda\) gets smaller and smaller, the result ends exactly at the pseudoinverse. The lasso has no such formula for many features. Programs apply the one-feature rule to one weight after the other until nothing changes.

##### The penalty, number by number
The four points of [[Linear regression]] once more. Without a penalty the best weight is 9 / 5. Now the penalty \(\lambda\) goes up. The dots mark the lowest point of each curve.
""" + plot("penalty-by-hand") + r"""
- **Left:** gray is the squared error alone. The ridge curve stays round. The lasso curve gets a sharp corner at \(\beta = 0\), and at \(\lambda = 18\) its lowest point falls into that corner.
- **Middle:** \(S\) and \(P\) are the two sums from above. From \(\lambda = 4\) to 8, ridge loses 0.31, and from 16 to 20 only 0.07. Lasso loses 0.40 each time until it hits 0.
- **Right:** a curve that flattens out against a straight line that ends. That is the whole difference between "all small" and "some exactly zero".

##### Knob, convergence and cost
There is one hyperparameter, \(\lambda\) (called `alpha` in scikit-learn). Try values on a logarithmic scale: 0.01, 0.1, 1, 10. Both losses are bowls, so there is no wrong valley. Ridge costs as much as linear regression. Lasso needs some rounds, but computing the whole path of \(\lambda\) values is hardly more work than a single one, because each solution is a good start for the next.

#### Assumptions & Inductive Biases
| | Ridge believes | Lasso believes |
|---|---|---|
| About the weights | many small effects | few effects, the rest is exactly zero |
| **Helps when** | features overlap, more features than rows | most columns are useless |
| **Breaks when** | a few huge effects should not be shrunk | twins: it keeps one and drops the other, almost by chance |

Both still believe that the relation is straight and that effects add up. In the language of probability, the penalty is a belief you had before seeing the data: "weights are probably near 0".

#### Data Requirements & Preprocessing
- **Scaling is a must.** A distance in meters has a weight 1,000 times smaller than the same distance in kilometers, so it would pay almost no penalty. Scale inside each fold.
- **Don't penalize the intercept.** Libraries take care of that.
- **Categories:** one-hot vectors. With ridge you may keep all columns. Lasso may drop single categories, which then join the ones left out.
- **Missing values and outliers:** the same problems as in linear regression. The penalty does not help against outliers in \(y\).
- **Features that unlock it:** be generous. Add squares and products by the dozen, and let the penalty sort them out.

#### Regularization & Complexity Control
Here the model *is* the regularization. Same diabetes data, 65 features with all squares and products:

| | \(\lambda\) in scikit-learn | Weights not 0 | Training RMSE | New data RMSE |
|---|---|---|---|---|
| No penalty | 0 | 65 | 48.1 | 60.2 |
| Ridge | 1 | 65 | 48.4 | 58.4 |
| Ridge | 100 | 65 | 50.6 | **56.0** |
| Ridge | 1,000 | 65 | 59.4 | 61.6 |
| Lasso | 0.1 | 56 | 48.6 | 57.8 |
| Lasso | 3 | **16** | 52.2 | **54.6** |
| Lasso | 30 | 2 | 66.7 | 67.0 |

- **From top to bottom** the bias goes up and the variance goes down. The best place is in the middle.
- **Few effects matter here,** so lasso wins, with 16 of 65 features.
- **The two scales can't be compared.** scikit-learn divides the squared error by \(2n\) for lasso, but not for ridge.

#### Evaluation, Diagnostics & Failure Modes
**Metric and split** are the same as for linear regression. Choose \(\lambda\) by cross-validation, and measure the final model on data that this choice never saw.

- **Look at the path:** draw all weights against \(\lambda\). Weights that change their sign belong to features that tell the same story.
- **Look at the ends of the search:** if the best \(\lambda\) is the smallest or largest you tried, the search was too narrow.

| Failure | Why |
|---|---|
| "Lasso says the other features don't matter" | It dropped twins. On another sample it may keep the other one |
| Forgot to scale | The unit of a feature decides about its penalty |
| Intervals and p-values computed for the chosen features | They pretend that nobody chose. They are too good |

#### Interpretability & Production Trade-offs
**Explaining it:** read the weights as before, but remember that they are too small *on purpose*. Lasso gives a short list that people can check, which is often worth more than the last bit of accuracy.

| In production | |
|---|---|
| Training | as fast as linear regression, times the number of \(\lambda\) values and folds |
| Latency | tiny. With lasso you don't even have to collect the dropped features |
| Drift | steadier than plain linear regression, since small weights react less |
| Go simpler | with 10 good features and 10,000 rows the penalty changes nothing |
| Go more complex | if you keep adding products by hand to follow the curves |

```python
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.1, 1, 10, 100])).fit(X, y)   # alpha is the λ above
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5)).fit(X, y)
print((lasso[-1].coef_ == 0).sum(), "features dropped")
```
""")

compare(1, 'Side by side: regression', ['2'], r"""
Forty rows, five useful features, and more and more useless ones. This is where the three models of this section really differ.
""" + plot("compare-regression") + r"""
| | Linear regression | Ridge | Lasso |
|---|---|---|---|
| Price of a weight | nothing | its square | its size |
| Typical miss, 5 useful features | 2.2 | 2.2 | 2.2 |
| Typical miss, plus 15 useless ones | 2.8 | 2.7 | **2.4** |
| Typical miss, plus 32 useless ones | 7.7 | 3.5 | **2.6** |
| Main strength | weights and intervals you can explain | calm, also with features that overlap | a short list of features |
| Main weakness | explodes with many features | keeps everything | drops one of two twins by chance |
| Knob | none | \(\lambda\) | \(\lambda\) |

The noise alone gives a miss of 2, so nobody can get below that.

**How to choose**
- **You want to explain effects,** and have far more rows than features: linear regression.
- **You want good predictions** from many features that overlap: ridge.
- **You believe that most features are useless,** or you need a short list: lasso.
- **With few, good features** the choice doesn't matter. The first row of numbers shows it.
""")

section("Classification", """
The answer is a **category**: spam or not, one of five departments. All six models draw a border between the groups. They differ in *where* they put it: behind the last mistake, where the odds are even, between two descriptions of the groups, or in the middle of the widest gap.
""")

model(1, 'Perceptron', ['2'], {
    'decision boundary': 'The line (or surface) where a classifier switches from one answer to the other.',
    'perceptron': 'The oldest learning classifier: it moves its boundary after every mistake.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification with two classes.
- **Input:** numbers. **Output:** only the side, \(-1\) or \(+1\). There is no probability and no "how sure".
- **What it can draw:** one straight decision boundary: a line for two features, a flat plane for three.

Today it is rarely the final choice. It is worth knowing because it is the smallest working example of "learn from mistakes", and the building block from which neural networks grew.

#### Core Intuition & Geometry
**In one sentence:** draw a line in the sand between friends and wolves, and turn it a little each time somebody stands on the wrong side.

The oldest learning rule: go through the points, and whenever one is on the wrong side, turn the line a little towards it. Right answers change nothing.
""" + plot("perceptron") + r"""
The weights \(\beta_1, \dots, \beta_p\) form an arrow that stands at a right angle to the line and points to the \(+1\) side. The score of a point says on which side it lies. An update pulls the arrow toward a missed \(+1\) point, or pushes it away from a missed \(-1\) point.

#### Objective Function (Loss / Scoring)
For the true class \(y_i\), the product \(y_i (x_i^\top \beta)\) is positive if the answer is right. So charge only for negative values:

$$
\ell_i = \max\left(0, -y_i (x_i^\top \beta)\right)
$$

| Symbol | Meaning |
|---|---|
| \(\ell_i\) | loss of example \(i\) |
| \(x_i, y_i\) | its features and its true class, \(-1\) or \(+1\) |
| \(\beta\) | intercept and weights of the boundary, in one column |
| \(x_i^\top \beta\) | the score. As before, \(x_i\) starts with a 1 for \(\beta_0\) |

**What if you swap it?** Counting mistakes sounds more natural, but the count is flat almost everywhere, so there is no slope to follow. Two small changes give the great successors of this model. Charging also for *right but narrow* answers makes the street of [[Support vector machine (SVM)]]. Charging smoothly gives the next chapter.

#### Training / Optimization Algorithm
$$
\hat{y} = \text{sign}(x^\top \beta)
\qquad
\beta \leftarrow \beta + \eta y_i x_i
$$

The update runs only when example \(i\) is misclassified.

| Symbol | Meaning |
|---|---|
| \(\hat{y}\) | predicted class, \(-1\) or \(+1\) |
| \(\text{sign}\) | \(+1\) for positive numbers, otherwise \(-1\) |
| \(\beta\) | intercept and weights of the boundary |
| \(x\) | features of the example to classify, with a 1 in front |
| \(x_i, y_i\) | features and true class (\(-1\) or \(+1\)) of the misclassified example |
| \(\eta\) | learning rate |
| \(\leftarrow\) | "is replaced by" |

**How we get there.** The rule is gradient descent on the loss above, one example at a time:

- **Right answer:** the loss is 0 and flat, so there is no step.
- **Wrong answer:** the slope for \(\beta\) is \(-y_i x_i\). A step of length \(\eta\) downhill *adds* \(\eta y_i x_i\). For the intercept that is just \(\eta y_i\), because its entry in \(x_i\) is 1.

**Example:** \(\beta = (0, 1, -1)\), \(\eta = 1\), and the point (1, 2) of class \(+1\), so \(x_i = (1, 1, 2)\). Its score is \(0 + 1 - 2 = -1\): wrong. After the step, \(\beta = (1, 2, 1)\), so the score is \(1 + 2 + 2 = 5\): right.

##### The perceptron, number by number
Four points, and a line that starts out vertical. In each round the first wrong point, the circled one, turns the line.
""" + plot("perceptron-by-hand") + r"""
- **One column decides everything.** \(y\) · score is positive for a right answer. A point with 0 or less is a mistake.
- **Fixing one point can break another.** The sum \(\beta\) forgets nothing, so an update for one class pulls against the last update for the other.
- **It stops at the first line that works.** Nothing in the rule asks for a line with much room on both sides.

##### Convergence and cost
If a line can separate the classes, the perceptron finds one after a limited number of updates. If not, it **never** settles: the line keeps jumping. So set a maximum number of epochs. One epoch costs one multiplication per row and feature, and it needs only one row in memory. The learning rate hardly matters: with a start at 0, it only stretches \(\beta\), and the line stays the same.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| A straight line separates the classes *perfectly* | many features, clean labels | classes overlap, as they nearly always do |
| Any separating line is as good as another | you only need *some* answer | new points fall close to the line |
| Every mistake teaches something true | labels are right | a wrong label turns the line again and again |

#### Data Requirements & Preprocessing
- **Scaling matters a lot.** An update adds the raw features to \(\beta\), so a feature in thousands decides everything. On the breast cancer data, accuracy on new cases is 87.9% without scaling and 96.2% with it.
- **Shuffle the rows** in every epoch. If all \(+1\) rows come first, the line swings from one extreme to the other.
- **Categories** become one-hot vectors. **Missing values** must be filled.
- **Features that unlock it:** anything that makes the classes separable by a line, such as products and squares, or many word counts for text.

#### Regularization & Complexity Control
There is no penalty in the classic version. The knob is **time**, and the common trick is **averaging**: use the mean of all the lines on the way, not the last one.

| Breast cancer data | Training accuracy | New data accuracy |
|---|---|---|
| 1 epoch | 96.5% | 96.1% |
| 20 epochs | 98.0% | **96.7%** |
| 1,000 epochs | 99.3% | 95.9% |
| Stops by itself, average of all lines | 98.8% | **97.4%** |

Long training fits the last few odd points and gets slightly worse on new ones. The average is calmer than any single line.

#### Evaluation, Diagnostics & Failure Modes
**Metric:** precision and recall for its yes or no. You may rank by the raw score, but it says nothing about probabilities, so there is nothing to calibrate without extra work.

- **Draw the mistakes per epoch.** Zero: the classes are separable. A line that jumps up and down for ever: they are not.
- **Train twice** with another order of the rows. If the answers differ a lot, the line is one of many, and chance chose it.

| Failure | Why |
|---|---|
| Never finishes | the classes overlap |
| Good yesterday, bad today | the last update decided, and it came from an odd point |
| Can't learn "one or the other, but not both" | no single line can do this. This famous example held back neural networks for years |

#### Interpretability & Production Trade-offs
**Explaining it:** the weights show the direction, but their sizes depend on the order of the rows. Don't read them as effects.

| In production | |
|---|---|
| Training | very fast, row by row. Can go on learning from a stream of data |
| Latency | one multiplication per feature |
| Drift | adapts by itself if it keeps learning, also to nonsense |
| Go simpler | there is hardly anything simpler |
| Go more complex | nearly always take the model of the next chapter: the same line, but with honest probabilities and a stable result |

```python
from sklearn.linear_model import SGDClassifier

SGDClassifier(loss="perceptron", average=True).fit(X_scaled, y)   # average: the mean of all the lines
```
""")

model(1, 'Logistic regression', ['2'], {
    'logistic regression': 'A linear score put through a sigmoid. Despite its name, it is a classifier.',
    'cross-entropy': 'Another name for the log loss: minus the logarithm of the probability given to the true class.',
    'learning curve': 'Training and validation error, drawn against the number of training rows.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification with two classes, *with a probability*. Will this customer cancel? Is this payment fraud?
- **Input:** numbers. **Output:** a number between 0 and 1. You choose the threshold that turns it into yes or no.
- **What it can draw:** one straight decision boundary, like the perceptron, and an S-shaped slope across it. Far from the line it is sure, close to it not at all.

#### Core Intuition & Geometry
**In one sentence:** a guard draws a line, and also says how sure he is, depending on how far from the line you stand.

A line gives any number; a probability must stay between 0 and 1. Squeeze the line through an S-curve. The loss punishes confident mistakes hardest: saying 1 % when the answer was yes costs far more than saying 40 %.
""" + plot("logistic-regression") + r"""
All points at the same distance from the line get the same probability. Along the line itself it is exactly 0.5. Large weights make the S-curve steep, so the model becomes sure within a short distance.

#### Objective Function (Loss / Scoring)
$$
p = \sigma(x^\top \beta) = \frac{1}{1 + e^{-x^\top \beta}}
$$

$$
L = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \right]
\qquad
\log \frac{p}{1 - p} = x^\top \beta
$$

| Symbol | Meaning |
|---|---|
| \(p\) | predicted probability of class 1 |
| \(\sigma\) | the sigmoid function, the S-curve |
| \(x\) | features of one example, with a 1 in front |
| \(\beta\) | intercept \(\beta_0\) and weights, in one column |
| \(e\) | 2.71828… |
| \(L\) | log loss, also called binary cross-entropy |
| \(n\) | number of examples |
| \(y_i\) | true class of example \(i\): 0 or 1 |
| \(p_i\) | predicted probability for example \(i\) |
| \(\frac{p}{1-p}\) | the odds; their logarithm is linear in \(x\) |

**How we get the loss.** The model gives class 1 the probability \(p_i\) and class 0 the rest, \(1 - p_i\). Both cases fit into one expression, \(p_i^{y_i} (1 - p_i)^{1 - y_i}\). Multiply over all examples, take the logarithm, flip the sign and divide by \(n\): that is \(L\). So log loss *is* maximum likelihood.

**What if you swap it?** Take the squared error of the probability instead. A confident mistake then costs at most 1, and the S-curve is so flat out there that the slope is almost 0. So the model is most wrong exactly where it learns least, and the loss has several valleys. With log loss, the slope for a confident mistake is large.

| The model says | The truth is yes: log loss | Squared error |
|---|---|---|
| 0.4 | 0.92 | 0.36 |
| 0.1 | 2.30 | 0.81 |
| 0.01 | **4.61** | 0.98 |

#### Training / Optimization Algorithm
**How we get its slope.** Call the score \(z_i = x_i^\top \beta\). The S-curve has a very handy slope, \(\frac{\partial p_i}{\partial z_i} = p_i (1 - p_i)\). Go from the loss to the score, one link at a time:

$$
\frac{\partial L}{\partial z_i}
= -\frac{1}{n} \left[ \frac{y_i}{p_i} - \frac{1 - y_i}{1 - p_i} \right] p_i (1 - p_i)
= -\frac{1}{n} \left[ y_i (1 - p_i) - (1 - y_i) p_i \right]
= -\frac{1}{n} (y_i - p_i)
$$

Everything complicated cancels. The score changes by \(x_i\) when \(\beta\) changes, so multiply by \(x_i\) and add up:

$$
\boxed{\nabla_\beta L = -\frac{1}{n} \sum_{i=1}^{n} (y_i - p_i) \, x_i = -\frac{1}{n} X^\top (y - p)}
$$

Here \(X\) is the table with one row \(x_i^\top\) per example, and \(y\) and \(p\) (without \(i\)) are the columns of all truths and predictions. Compare with linear regression: its slope is \(-2 X^\top (y - X\beta)\). Apart from the factor in front, both say **(truth − prediction) · feature**.

**Why there is no closed-form solution.** Setting this to zero gives \(\sum_i (y_i - p_i) x_i = 0\), but \(\beta\) sits inside the S-curve of every \(p_i\) and can't be moved to one side. So we walk downhill. The loss is a bowl without side valleys, so the walk ends at the best place. One thing can be read off, though: at the end \(\sum_i p_i = \sum_i y_i\), so the average predicted probability equals the true share of class 1.

**One step by hand:** one example with \(x = 2\), \(y = 1\), starting at \(\beta_0 = \beta_1 = 0\). Then \(p = 0.5\), and the loss is 0.69. The slopes are \(-0.5 \cdot 2 = -1\) for \(\beta_1\) and \(-0.5\) for \(\beta_0\). With learning rate 0.1, we get \(\beta_1 = 0.1\) and \(\beta_0 = 0.05\). Now \(p = 0.56\), and the loss is 0.58.

##### Logistic regression, number by number
Five students: hours of study \(x\), and passed (1) or not (0). The student with 3 hours passed, the one with 4 didn't, so no curve can be perfect.
""" + plot("logistic-by-hand") + r"""
- **Read a row from left to right:** the score is \(\beta_0 + \beta_1 x\), the S-curve makes it a probability \(p\), and the log loss is \(-\log\) of the probability that was given to the true answer.
- **At the start** every \(p\) is 0.5 and every loss is 0.69. That is what "no idea" costs.
- **At the end** the means of \(y - p\) and \((y - p) \cdot x\) are 0. The single misses are not: the student with 4 hours still gets 0.61, although the truth is 0.
- **The two odd students keep the curve soft.** Without them the weights would grow for ever.

##### Knobs, convergence and cost
The main hyperparameter is `C`, which is \(1/\lambda\): *smaller* means a stronger penalty. Solvers such as `lbfgs` also use the bend of the loss and need some ten to a hundred rounds. Each round costs \(n \cdot p\) multiplications, for \(n\) rows and \(p\) features. A warning "failed to converge" usually means that you forgot to scale.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| The log-odds are a straight line in each feature | effects go one way: more missed payments, more risk | risk is high for the young *and* the old |
| Effects add up in the log-odds | few rows | one feature only matters together with another |
| Rows are independent | one row per customer | many rows per customer: it is too sure of itself |

It does **not** assume that the features follow a bell curve. That is a common mistake in interviews.

#### Data Requirements & Preprocessing
- **Scaling:** yes. The penalty and the solver both need it.
- **Categories:** one-hot vectors. For categories with thousands of values, group the rare ones first.
- **Missing values:** fill them, and add a column "was missing". The gap itself often says something.
- **Outliers** in the features can tilt the line. Logarithms help for amounts.
- **Rare classes:** keep all rows. Move the threshold first, before you try class weights. Class weights and resampling spoil the probabilities.
- **Features that unlock it:** cut a number into ranges ("age 18–25") when the effect goes up and down again, and add products for effects that need each other.

#### Regularization & Complexity Control
If the classes can be separated perfectly, the weights grow for ever: a steeper curve always lowers the loss a little more. The penalty stops that. It is the same as in ridge, and scikit-learn has it on by default.

| Breast cancer data, `C` | Length of the weights | Training accuracy | New data accuracy | New data log loss |
|---|---|---|---|---|
| 0.001 | 0.3 | 89.8% | 89.4% | 0.366 |
| 0.1 | 1.9 | 98.3% | 97.5% | 0.096 |
| **1** (default) | 3.8 | 98.9% | **97.5%** | **0.076** |
| 100 | 21 | 99.3% | 96.4% | 0.239 |
| 1,000,000 | 1,957 | 100% | 95.2% | 1.464 |

**Look at the last column.** Without a penalty, accuracy falls by only two points, but the log loss becomes 19 times as large. The model still picks mostly the right side. It just says "100% sure" also when it is wrong.

#### Evaluation, Diagnostics & Failure Modes
**Metrics:** log loss for the probabilities, AUC for the ranking, precision and recall at the threshold you will really use. **Split:** keep the share of the classes equal in each fold, and all rows of one customer in the same fold.

- **Calibration plot:** logistic regression is usually close to the diagonal. If it isn't, look for class weights or a missing curve.
- **Learning curve:** if training and validation error are both high and close together, more rows won't help. Better features will.

| Failure | Why |
|---|---|
| Huge weights, probabilities of 0 and 1 | the classes can be separated perfectly. Often a leak: one feature *is* the answer |
| 99% accuracy, no fraud found | rare class and a threshold of 0.5 |
| Good AUC, bad probabilities | the share of the classes in training was changed |

#### Interpretability & Production Trade-offs
**Explaining it:** \(e^{\beta_j}\) is the factor by which the odds change when feature \(j\) grows by 1. A weight of 0.7 doubles them, because \(e^{0.7} \approx 2\). It doesn't double the *probability*: from 50% it goes to 67%, and from 1% to 2%. For one single decision, list the products \(\beta_j x_j\) for scaled features. Banks have built score cards this way for decades.

| In production | |
|---|---|
| Training | seconds to minutes, also for millions of rows |
| Latency | microseconds, and the whole model is one short list of numbers |
| Drift | watch the average predicted probability. If it drifts away from the real share of yes, first correct \(\beta_0\), then retrain |
| Go simpler | with a few hundred rows, use fewer features rather than another model |
| Go more complex | if hand-made ranges and products keep improving it, let a model find them |

```python
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(C=1.0).fit(X_scaled, labels)    # C is 1/λ: smaller means stronger
p = clf.predict_proba(X_new_scaled)[:, 1]
decision = p >= 0.2                                       # your threshold, from the cost of the mistakes
```
""")

model(1, 'Softmax regression', ['2'], {
    'logit': 'The raw score before it is turned into a probability.',
    'softmax': 'Turns several scores into probabilities that add up to 1.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification with three or more classes, of which *exactly one* is right. Which department should get this email?
- **Input:** numbers. **Output:** one probability per class. Together they add up to 1.
- **What it can draw:** one region per class, and all borders between them are straight. It is logistic regression for more classes. With two classes it is the same model.

#### Core Intuition & Geometry
**In one sentence:** every class shouts how much it wants the point, and the shouts are turned into shares of one cake.

For more than two classes, give each class its own linear score, then turn the scores into shares of one cake.
""" + plot("softmax-regression") + r"""
The border between two classes is where their scores are equal. A region never has a dent or a hole. Only *differences* count: add 5 to all scores, and nothing changes.

#### Objective Function (Loss / Scoring)
$$
p_k = \frac{e^{s_k}}{\sum_{j=1}^{K} e^{s_j}}
\qquad
s_k = x^\top \beta_k
\qquad
L = -\frac{1}{n} \sum_{i=1}^{n} \log p_{i, y_i}
$$

| Symbol | Meaning |
|---|---|
| \(p_k\) | probability of class \(k\); all of them sum to 1 |
| \(K\) | number of classes |
| \(j\) | index that runs over the classes |
| \(s_k\) | score (logit) of class \(k\) |
| \(\beta_k\) | intercept and weights of class \(k\), in one column. Here the small letter is the *class*, not a feature |
| \(x\) | features, with a 1 in front |
| \(L\) | cross-entropy loss |
| \(n\) | number of examples |
| \(p_{i, y_i}\) | probability that example \(i\) received for its true class \(y_i\) |

This is maximum likelihood again: make the probability of the true classes as large as possible.

**What if you swap it?** You could train one logistic regression per class ("this class or any other"). It works, but the probabilities don't add up to 1. That is a mistake if one class must be right, and exactly what you want if **several labels may be true at once**, such as the topics of an article.

#### Training / Optimization Algorithm
**How we get the slope.** For one example with true class \(c\), the loss is \(-\log p_c\). The logarithm turns the fraction into a difference:

$$
-\log p_c = -s_c + \log \sum_{j=1}^{K} e^{s_j}
$$

Change the score \(s_k\) a little. The first part reacts only if \(k\) is the true class. The slope of the second part is \(e^{s_k} / \sum_j e^{s_j}\), and that is just \(p_k\):

$$
\boxed{\frac{\partial (-\log p_c)}{\partial s_k} = p_k - [k = c]}
$$

\([k = c]\) is 1 for the true class and 0 for all others. So it is again **prediction − truth**. The slope for \(\beta_k\) is this number times \(x\). As before there is no closed-form solution, only steps downhill.

**Example:** scores 2, 1, 0, and the second class is true.

| Class | \(s_k\) | \(p_k\) | \(p_k - [k = c]\) | A step downhill makes the score |
|---|---|---|---|---|
| 1 | 2 | 0.67 | +0.67 | smaller |
| 2 (true) | 1 | 0.24 | −0.76 | larger |
| 3 | 0 | 0.09 | +0.09 | a little smaller |

The slopes add up to 0: what the true class wins, the others lose.

##### Softmax, number by number
One example with three classes. Class 2 is right, but its score is only the second largest. Each step moves every score against its slope.
""" + plot("softmax-by-hand") + r"""
- **e to the score** makes every number positive and stretches the differences: a score that is 1 higher gives a share 2.7 times as large.
- **The slopes always add up to 0.** The true class gets exactly what the others lose, and the largest wrong class loses most.
- **The steps get smaller on their own.** When the share of class 2 comes close to 1, share − truth comes close to 0. The loss falls from 1.41 to 0.03.

##### Knobs and cost
The knob is `C`, as in logistic regression. A step costs \(K\) times as much, because there is one list of weights per class. The loss is a bowl. In programs, subtract the largest score before you take \(e\) to the scores. The shares stay the same, and the numbers don't become too large for the computer.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Exactly one class is right | digits, departments | several labels at once, or "none of them" |
| Straight borders between classes | many features, few rows | one class lies in a ring around another |
| The odds between two classes don't depend on the others | the classes are clearly different | two classes are nearly the same: a red bus and a blue bus steal shares from the car |

It must always choose. A photo of a cat, shown to a model for digits, still gets shares that add up to 1. So a high share is no proof that the example belongs to any class.

#### Data Requirements & Preprocessing
- **Scaling, categories and missing values:** as in logistic regression.
- **Enough examples per class.** Look at the smallest class, not at the total. Join classes with a handful of examples into "other".
- **Add a class "none of these"** if such examples will come, and fill it with real ones.
- **Features that unlock it:** good ready-made descriptions. Softmax on top of numbers that another model extracted from a text or picture is hard to beat.

#### Regularization & Complexity Control
The same penalty as in ridge, on all \(K\) lists of weights. The data here is another set from scikit-learn: 178 Italian wines, 13 measurements, three growers.

| `C` | Training accuracy | New data accuracy | New data log loss |
|---|---|---|---|
| 0.001 | 79.8% | 79.4% | 0.885 |
| 0.1 | 99.5% | **98.9%** | 0.143 |
| 1 | 100% | 98.2% | 0.062 |
| 10 | 100% | 98.2% | **0.053** |
| 10,000 | 100% | 97.9% | 0.068 |

Accuracy and log loss choose different settings. If you only need the class, take the simpler model. If you use the probabilities, look at the log loss.

#### Evaluation, Diagnostics & Failure Modes
**Metrics:** accuracy if the classes are about equally large. Otherwise compute the F1 score per class and take the plain mean ("macro F1"), so that small classes count as much as large ones.

- **Confusion matrix with one row per class.** It shows *which* classes are mixed up. Two classes that are often swapped need a better feature, or should be one class.
- **Top-3 accuracy** fits if a person chooses from three suggestions.

| Failure | Why |
|---|---|
| A small class is never predicted | the large ones dominate the loss |
| Very sure about nonsense | it has no way to say "none of them" |
| Probabilities too extreme | penalty too weak, or examples counted twice |

#### Interpretability & Production Trade-offs
**Explaining it:** compare classes. The column \(\beta_k\) alone means little, but the *difference* between the weights of two classes says what speaks for one and against the other.

| In production | |
|---|---|
| Training | \(K\) times logistic regression, still fast |
| Latency | one multiplication per feature and class. Only with 100,000 classes does it hurt |
| Drift | new classes appear in real life. The model can't know them, so watch the share of unsure predictions |
| Go simpler | join classes that nobody treats differently |
| Go more complex | if the borders bend |

**In practice:** many neural networks end with exactly this formula, also the ones that write text word by word. Use separate sigmoids instead when several labels may be true at once.

```python
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(C=1.0).fit(X_scaled, labels)    # softmax when there are more than 2 classes
clf.predict_proba(X_new_scaled)                           # one column per class
```
""")

model(2, 'Naive Bayes', ['4'], {
    'prior': 'What you believe before you see any evidence.',
    'posterior': 'What you believe after the evidence.',
    'Lagrange multiplier': 'A trick for "make this as large as possible, but obey that rule". At the best allowed point, the slope of the goal is a multiple of the slope of the rule. That multiple is the multiplier.',
    'naive Bayes': 'A classifier that lets every feature push the belief up or down, as if they were independent.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification with two or more classes. The classic use is text: spam, language, topic.
- **Input:** word counts, yes/no features, or numbers, depending on the version. **Output:** a probability per class.
- **What it can draw:** with word counts, a straight border, like logistic regression. With numbers and bell curves (Gaussian naive Bayes), a border that bends a little.

It is a *generative* model: it describes what each class looks like, and then asks which description fits better. Logistic regression is *discriminative*: it only learns the border.

| Version | One feature within one class is | Use it for |
|---|---|---|
| Multinomial | a count | words in a text |
| Bernoulli | yes or no | short texts, check boxes |
| Gaussian | a bell curve | measurements |

#### Core Intuition & Geometry
**In one sentence:** start with a belief, "probably no bear", and let every clue push it up or down: a footprint, then fur, then a sound.

Start with a belief (40 % of mail is spam) and let each word push it up or down. It is "naive" because it treats the words as independent clues, which is false but works surprisingly well.
""" + plot("naive-bayes") + r"""
Each clue adds a fixed amount to a score, the logarithm of its probability ratio. So it is one long sum, and the border is where the sums of two classes are equal.

#### Objective Function (Loss / Scoring)
It makes the **likelihood** of the training data as large as possible, class by class. At prediction time it chooses the class with the largest posterior:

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

**How we get the first formula.** Write the probability of "class \(c\) *and* features \(x\)" in two ways: \(P(c \mid x) P(x) = P(x \mid c) P(c)\). Divide by \(P(x)\). The naive part is to replace \(P(x \mid c)\) by a product over the single words.

**What if you swap it?** Logistic regression has the same kind of border, but trains it for the *right answer*, not for a good description of each class. With few rows the description is better. With many rows, training for the answer usually wins.

#### Training / Optimization Algorithm
**How we get the word probabilities.** Use maximum likelihood. Call the unknown probabilities of class \(c\) \(q_1, \ldots, q_V\). Word \(j\) was seen \(N_{jc}\) times, so the log-likelihood is \(\sum_j N_{jc} \log q_j\). Without a rule every \(q_j\) would grow, but they must add up to 1. This is a job for a **Lagrange multiplier** \(m\): at the best point, moving a bit of probability from one word to another can't help, so all slopes must be equal.

$$
\frac{\partial}{\partial q_j} \sum_{k=1}^{V} N_{kc} \log q_k = \frac{N_{jc}}{q_j} = m \text{ for every } j
\;\;\Rightarrow\;\;
q_j = \frac{N_{jc}}{m}
$$

The probabilities add up to 1, so \(m\) must be the sum of all counts, \(N_c\):

$$
\boxed{q_j = \frac{N_{jc}}{N_c}}
$$

Counting *is* the maximum likelihood answer. The same steps give the prior: \(P(c)\) is the share of class \(c\) in the data.

**Where \(\alpha\) comes from.** Pretend you had seen every word \(\alpha\) times more. Each count grows by \(\alpha\), and the total grows by \(\alpha V\). That is the formula above.

**Example:** three words with counts 3, 1, 0. Counting gives 0.75, 0.25, 0, and that zero would wipe out any email with the third word. With \(\alpha = 1\) it becomes 4/7, 2/7, 1/7.

##### Naive Bayes, number by number
Training takes one look at the data: count, add 1, divide. Then an email arrives with the words *free*, *offer* and *meeting*.
""" + plot("counting-by-hand") + r"""
- **Each word multiplies.** *free* is 0.55 / 0.18 = 3 times as common in spam, so the odds for spam become 3 times as large: from 40 : 60 to 67 : 33.
- **One word can turn the result.** After *offer* it is 80% spam. *meeting* is 7 times as common in normal mail and brings it down to 36%.
- **Why add 1?** Without it, *meeting* would have probability 0 in spam. The result would be 0% spam, whatever the other words say.

##### Cost
One pass through the data, and only counting: nothing to converge, no learning rate. New data is simply added to the counts. The one hyperparameter is the smoothing \(\alpha\). Programs add logarithms, because a product of thousands of small numbers becomes 0 in the computer.

#### Assumptions & Inductive Biases
It believes that **within a class, the features have nothing to do with each other**. That is nearly always false: "New" and "York" come together. It often works anyway, because the *order* of the classes can be right while the probabilities are wrong.

**What happens when it is wrong?** Take one feature of the breast cancer data, and give the model several copies of it. A copy contains nothing new:

| Copies of the same feature | Accuracy | How sure the model is, on average |
|---|---|---|
| 1 | 71% | 71% |
| 2 | 72% | 80% |
| 5 | 73% | 90% |
| 10 | 73% | **95%** |

It counts the same clue ten times and becomes very sure. That is the price of being naive.

- **It helps** with few rows and many features: each feature is learned alone, so a few examples are enough.
- **It breaks** when a clue only means something together with another one, such as "not" and "good".

#### Data Requirements & Preprocessing
- **Scaling:** not needed. Each feature has its own counts or its own bell.
- **Missing values:** leave out this feature for this row. The other clues still count.
- **Categories:** made for it (`CategoricalNB`), no one-hot vectors needed.
- **Outliers** make the bells of the Gaussian version too wide. Take logarithms of amounts.
- **Copies and overlapping features:** remove them, as the table above shows.
- **What unlocks it:** pairs of words such as "not good" as extra features, and leaving out words that occur everywhere.

#### Regularization & Complexity Control
The knob is the smoothing \(\alpha\). It pulls all word probabilities toward each other.

| \(\alpha\) | Word with counts 3, 1, 0 | Meaning |
|---|---|---|
| 0 | 0.75, 0.25, 0 | believes the data completely. One unseen word decides alone |
| 1 | 0.57, 0.29, 0.14 | a careful guess |
| 100 | 0.34, 0.33, 0.33 | believes nearly nothing: high bias |

Choose \(\alpha\) by cross-validation, from 0.01 to 10. Even without tuning it hardly overfits, because it can't learn how features work together.

#### Evaluation, Diagnostics & Failure Modes
**Judge the ranking, distrust the probabilities.** Results on new cases of the breast cancer data:

| | Accuracy | Log loss |
|---|---|---|
| Gaussian naive Bayes | 93.8% | 0.598 |
| Logistic regression | 97.5% | **0.076** |

The accuracy is close. The log loss is 8 times as large, because it is "100% sure" when it is wrong. Its AUC is 0.988, so the *ranking* is fine. Calibrate it if you need the probabilities. **Leakage trap:** the list of words must come from the training part only.

| Failure | Why |
|---|---|
| One word turns everything to 0 | no smoothing |
| Nearly all probabilities are 0 or 1 | features that repeat each other |
| Bad after a holiday sale | the prior changed: suddenly there is more advertising |

#### Interpretability & Production Trade-offs
**Explaining it** is easy: list the words with the largest push. "*free* makes spam 3 times as likely, *meeting* makes it 7 times less likely."

**In practice:** a fast, strong first choice for text. Its probabilities are too extreme, because correlated words are counted as separate evidence.

| In production | |
|---|---|
| Training | the fastest of all models here |
| Latency | one addition per word |
| Drift | add the new counts, let the old ones fade |
| Go simpler | it already is the simple one: a perfect baseline for text |
| Go more complex | logistic regression on the same word counts is often better with some thousand texts |

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

spam = make_pipeline(CountVectorizer(ngram_range=(1, 2)), MultinomialNB(alpha=0.1)).fit(texts, labels)
```
""")

model(2, 'Linear discriminant analysis (LDA)', ['4'], {
    'linear discriminant analysis': 'Finds the direction in which the classes separate best (LDA).',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification with two or more classes. It also reduces many features to a few, *with the help of the labels*.
- **Input:** numbers. **Output:** a class with probabilities, or the position on one or a few new axes.
- **What it can draw:** straight borders. Its brother, quadratic discriminant analysis (QDA), draws curved ones, because each class may have its own shape.

#### Core Intuition & Geometry
**In one sentence:** shine a light on two groups, and turn the lamp until their shadows on the wall fall apart.

Shine a light so that the shadows of two groups fall apart: the class means far from each other, each class tight.
""" + plot("linear-discriminant-analysis") + r"""
The best wall is not simply the line from mean to mean. LDA leans away from directions in which the classes are wide, because there the shadows overlap.

#### Objective Function (Loss / Scoring)
Make the distance between the class means large, *compared with* the width of the classes:

$$
J(\beta) = \frac{\left(\beta^\top (m_1 - m_0)\right)^2}{\beta^\top S_W \beta}
$$

$$
S_W = \frac{1}{n_c} \sum_{c} \sum_{i \in c} (x_i - m_c)(x_i - m_c)^\top
$$

| Symbol | Meaning |
|---|---|
| \(J(\beta)\) | Fisher's criterion: distance between the classes relative to their width |
| \(\beta\) | direction of the line: one weight per feature, no intercept |
| \(m_0, m_1\) | mean of class 0 and of class 1 |
| \(m_c\) | mean of class \(c\) |
| \(S_W\) | scatter within the classes |
| \(n_c\) | number of points per class, equal here; it only scales \(J\) |
| \(x_i\) | point \(i\), summed over the points of class \(c\) |

**What if you swap it?** Without the lower part, the best direction is simply from mean to mean, and noisy features spoil it. Without the *labels*, you look for the direction with the largest spread. That is another method, in [[Principal component analysis (PCA)]], and it may choose a direction in which the classes lie on top of each other.

There is a second way to the same model: describe each class by a bell curve, all with the *same* shape, and choose the class that fits better. That is naive Bayes without the naive part, since LDA knows how the features move together.

#### Training / Optimization Algorithm
There is a closed-form solution, up to the length of the arrow:

$$
\hat{\beta} \propto S_W^{-1} (m_1 - m_0)
$$

| Symbol | Meaning |
|---|---|
| \(\hat{\beta}\) | best direction |
| \(\propto\) | "points the same way as"; the length does not matter |
| \(S_W^{-1}\) | inverse of the scatter: divides by the noise |

**How we get there.** Write \(d = m_1 - m_0\) for the distance between the means. \(J\) is a fraction, and at its largest value its slope is zero. The rule for fractions says: (slope of the top) · bottom = top · (slope of the bottom).

$$
2 (\beta^\top d) \, d \cdot (\beta^\top S_W \beta) = (\beta^\top d)^2 \cdot 2 S_W \beta
$$

Everything in round brackets is a plain number. Divide by the numbers and only directions are left:

$$
S_W \beta = \frac{\beta^\top S_W \beta}{\beta^\top d} \, d
\;\;\Rightarrow\;\;
\boxed{\hat{\beta} \propto S_W^{-1} (m_1 - m_0)}
$$

The factor doesn't matter, because \(J\) is the same for \(\beta\) and \(2\beta\).

**Example:** \(d = (2, 2)\), and the classes are wide in the first feature: variances 4 and 1, so \(S_W^{-1}\) divides by 4 and by 1.

| Direction \(\beta\) | \((\beta^\top d)^2\) | \(\beta^\top S_W \beta\) | \(J\) |
|---|---|---|---|
| straight from mean to mean, (2, 2) | 64 | 20 | 3.2 |
| the formula, (2/4, 2/1) = (0.5, 2) | 25 | 5 | **5.0** |

The best line turns away from the noisy feature.

##### The best direction, number by number
Two classes whose means are (2, 2) apart. The first feature is noisy, the second one is not. Four directions, four rows.
""" + plot("direction-by-hand") + r"""
- **gap** is \((\beta^\top (m_1 - m_0))^2\), and **width** is \(\beta^\top S_W \beta\). Their fraction is \(J\).
- **The largest gap doesn't win.** From mean to mean, the row (1, 1), looks natural. But it collects the noise of the first feature: \(J = 3.2\).
- **The most quiet direction doesn't win, either.** (0, 1) ignores the first feature completely and also throws away its gap: \(J = 4\).
- **The formula balances both:** divide each gap by the noise in that feature. (2/4, 2/1) = (0.5, 2) gives \(J = 5\), and no other direction gives more.

##### Cost
Means and scatter need one pass through the data, \(n p^2\) steps for \(n\) rows and \(p\) features, and then one system of equations is solved. Nothing has to converge, and the plain version has no hyperparameter.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Each class is a bell-shaped cloud | few rows: means and one shape are quickly learned | a class consists of two separate groups |
| All classes have the **same shape** and tilt | the shape can be learned from all classes together | one class is tight, the other wide: use QDA |
| The classes differ in their *means* | measurements in nature and technology | same middle, other spread: a disc in a ring |

If the bells are right, LDA needs fewer rows than logistic regression. If they are wrong, logistic regression is safer, because it assumes nothing about the shape of the features.

#### Data Requirements & Preprocessing
- **Scaling:** not needed for the result, since the scatter takes care of the units. With shrinkage (next part) you do need it.
- **Outliers** hurt twice: they move the mean and they blow up the scatter.
- **Skewed features:** take logarithms to make them more bell-shaped.
- **Copies** of a feature make the scatter impossible to invert, as in linear regression.
- **Categories** don't fit a bell curve. With many of them, take another model.
- **More features than rows:** reduce them first, or use shrinkage.

#### Regularization & Complexity Control
The scatter has \(p(p+1)/2\) different numbers: 465 for 30 features. With few rows they are mostly noise. **Shrinkage** mixes the measured scatter with a plain round one. Here is the breast cancer data, but with only 40 rows for training:

| Shrinkage | Training accuracy | New data accuracy |
|---|---|---|
| none | 99.9% | 79.4% |
| 0.01 | 99.6% | 90.3% |
| 0.1 | 98.9% | 93.3% |
| `"auto"` | 98.2% | **94.2%** |
| 1 (only the round one) | 93.9% | 92.6% |

One keyword raises the accuracy by 15 points. With all rows the gain is small: 95.4% without and 95.8% with it. From the simple to the complex end, the family is: shrunk LDA, LDA, shrunk QDA, QDA.

#### Evaluation, Diagnostics & Failure Modes
**Metrics:** as for every classifier. The probabilities are good if the bells are. **Leakage trap:** if you use LDA to reduce the features, it has seen the *labels*. So it must be fitted again inside each fold. Otherwise the next model gets the answers for free.

- **Draw the shadows** of each class as a histogram. Two hills in one class: a bell is the wrong shape.
- **Compare the scatter** of the classes. If they differ a lot, try QDA.

| Failure | Why |
|---|---|
| Training is perfect, new data poor | too few rows for the scatter: use shrinkage |
| "Variables are collinear" warning | some features can be built from others |
| Clearly different classes, bad result | their means are the same |

#### Interpretability & Production Trade-offs
**Explaining it:** the weights form one axis, and you can show every example on it. As with linear regression, weights of features that tell the same story can't be read one by one.

**In practice:** as a classifier it assumes bell-shaped classes of the same shape. As a reduction it gives at most
\(K - 1\) dimensions, where \(K\) is the number of classes.

| In production | |
|---|---|
| Training | one pass, one system of equations |
| Latency | one multiplication per feature and class |
| Drift | update means and scatter with the new rows |
| Go simpler | with very few rows, Gaussian naive Bayes needs even fewer numbers |
| Go more complex | QDA if the shapes differ. Logistic regression if the bells are wrong |

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X_scaled, y)
axis = LinearDiscriminantAnalysis(n_components=1).fit_transform(X, y)        # one number per example
```
""")

model(2, 'Support vector machine (SVM)', ['4'], {
    'support vector machine': 'A classifier that puts the widest possible empty street between two classes (SVM).',
    'margin': 'The width of that street.',
    'support vector': 'A point at the side of the street. Only these points decide where it runs.',
    'kernel': 'A function that says how similar two points are, as if they had been lifted into more dimensions.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification with two classes. More classes are handled by several two-class models that vote. There is a version for regression (SVR) and one for strange points (one-class SVM).
- **Input:** scaled numbers, or anything for which you can write down a similarity. **Output:** a side, and a signed distance to the border. No probability.
- **What it can draw:** a straight border without a kernel, and nearly any smooth, curved border with one.

#### Core Intuition & Geometry
**In one sentence:** two tribes need a border, so put it in the middle of the widest empty strip between them.

Many lines separate two groups. Take the one with the widest empty street around it: new points then have the most room before they land on the wrong side. Only the points at the side of the street matter.
""" + plot("svm-margin") + r"""

##### Kernels: lift the points
No line separates a disc from the ring around it. Lift each point by its distance from the center, and a flat sheet does. The **kernel trick** gets the result of such a lift without ever computing the lifted coordinates.
""" + plot("kernel-trick") + r"""
$$
K(x, z) = \phi(x)^\top \phi(z)
\qquad
f(x) = \beta_0 + \sum_{i=1}^{n} a_i y_i K(x_i, x)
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
| \(a_i\) | learned weight of training point \(i\); 0 unless it is a support vector |
| \(\beta_0\) | intercept |
| \(r, d\) | offset and degree of the polynomial kernel |
| \(\gamma\) | how quickly similarity fades with distance in the RBF kernel |
| \(\lVert x - z \rVert\) | distance between the two points |

**In practice:** start with RBF and tune \(C\) and \(\gamma\) together. A large \(\gamma\) gives each point its own island and overfits. Training time grows between \(n^2\) and \(n^3\), so beyond some 10,000 rows prefer a linear SVM or the methods of [[Gradient boosting]].

#### Objective Function (Loss / Scoring)
First for classes that a line can separate:

$$
\min_{\beta_0, \beta} \frac{1}{2} \lVert \beta \rVert^2
\quad \text{subject to} \quad
y_i (\beta_0 + x_i^\top \beta) \ge 1 \text{ for all } i
\qquad
\text{width} = \frac{2}{\lVert \beta \rVert}
$$

| Symbol | Meaning |
|---|---|
| \(\beta\) | the weights only: an arrow at a right angle to the street. In this chapter the intercept stays apart and \(x_i\) has no 1 in front, because only the weights decide about the width |
| \(\lVert \beta \rVert\) | its length; a shorter \(\beta\) means a wider street |
| \(\beta_0\) | shifts the street |
| \(x_i, y_i\) | features and class (\(-1\) or \(+1\)) of point \(i\) |
| \(\beta_0 + x_i^\top \beta\) | 0 on the middle line, \(\pm 1\) on the two sides |
| \(\ge 1\) | every point is on its own side and off the street |

**How we get the width.** Take a point \(x_+\) on one side of the street and \(x_-\) on the other. They obey \(\beta_0 + x_+^\top \beta = 1\) and \(\beta_0 + x_-^\top \beta = -1\). Subtract the two: \((x_+ - x_-)^\top \beta = 2\). The width is the part of \(x_+ - x_-\) that points straight across, so divide by the length of \(\beta\):

$$
\text{width} = \frac{(x_+ - x_-)^\top \beta}{\lVert \beta \rVert} = \frac{2}{\lVert \beta \rVert}
$$

Widest street = shortest \(\beta\). The square and the \(\frac{1}{2}\) only make the slope simple: it is \(\beta\) itself.

##### Soft margin
Real groups overlap. Allow points on the street or across it, but charge for them. \(C\) is the price.
""" + plot("svm-soft-margin") + r"""
$$
\min_{\beta_0, \beta} \frac{1}{2} \lVert \beta \rVert^2 + C \sum_{i=1}^{n} \max\left(0, 1 - y_i (\beta_0 + x_i^\top \beta)\right)
$$

| Symbol | Meaning |
|---|---|
| \(\beta, \beta_0\) | direction and shift of the street |
| \(\lVert \beta \rVert\) | length of \(\beta\); the width of the street is \(2 / \lVert \beta \rVert\) |
| \(C\) | price of a violation |
| \(n\) | number of points |
| \(x_i, y_i\) | features and class (\(-1\) or \(+1\)) of point \(i\) |
| \(\max(0, \ldots)\) | hinge loss: 0 for points clear of the street, then growing with the distance |

**What if you swap the loss?** The hinge loss is exactly 0 for points that are clearly right, so they don't matter at all. The log loss is never quite 0, so in logistic regression every point keeps pulling a little. That is why an SVM needs only a few points, and why logistic regression gives probabilities.

#### Training / Optimization Algorithm
**How we get \(\beta\).** There is one rule per point, so there is one Lagrange multiplier \(a_i \ge 0\) per point: how hard it pushes against the street. At the best place, the slopes for \(\beta\) and \(\beta_0\) are zero:

$$
\mathcal{L} = \frac{1}{2} \lVert \beta \rVert^2 - \sum_{i=1}^{n} a_i \left[ y_i (\beta_0 + x_i^\top \beta) - 1 \right]
$$

$$
\frac{\partial \mathcal{L}}{\partial \beta} = 0
\;\Rightarrow\;
\boxed{\beta = \sum_{i=1}^{n} a_i y_i x_i}
\qquad
\frac{\partial \mathcal{L}}{\partial \beta_0} = 0
\;\Rightarrow\;
\sum_{i=1}^{n} a_i y_i = 0
$$

A point that doesn't touch the street doesn't push: \(a_i = 0\). So \(\beta\) is built from the points at the side only. Finding the \(a_i\) needs a program (a quadratic solver); there is no formula to write down.

| New symbol | Meaning |
|---|---|
| \(x_+, x_-\) | a point on each side of the street |
| \(a_i\) | push of point \(i\); 0 for all points away from the street |
| \(\mathcal{L}\) | the goal with all the rules built in |
| \(n\) | number of points |

**Example:** two points, (2, 2) of class \(+1\) and (0, 0) of class \(-1\). Both push with \(a = 0.25\), so \(\beta = 0.25 \cdot (2, 2) - 0.25 \cdot (0, 0) = (0.5, 0.5)\) and \(\beta_0 = -1\). The width is \(2 / 0.707 = 2.83\), exactly the distance between the two points.

The points with exactly \(y_i (\beta_0 + x_i^\top \beta) = 1\) are the **support vectors**. Remove any other point and nothing changes.

##### The street, number by number
Six points and four streets that all separate the classes. Every street touches the points marked with an arrow.
""" + plot("street-by-hand") + r"""
- **The column \(y (\beta_0 + x^\top \beta)\)** says how far a point is from the middle line, counted in half street widths. Exactly 1 means that it touches the street.
- **Short \(\beta\), wide street:** from the first to the last street, the length of \(\beta\) falls and the width \(2 / \lVert \beta \rVert\) grows to 2.83.
- **The push \(a\)** is 0 for four of the six points. You could delete them and get the same street. Only (2, 2) and (0, 0) hold it.

##### With a soft margin
**What changes in the derivation.** Almost nothing: \(\beta\) is still a sum over the points, each with its push. But a point may now give up and pay \(C\) instead, so no push can be larger than \(C\). That is why a small \(C\) spreads the work over many points, and why a single strange point can't turn the street on its own.

##### Knobs, convergence and cost
| Knob | Small | Large |
|---|---|---|
| \(C\) | wide street, more bias | narrow street, more variance |
| \(\gamma\) of the RBF kernel | far points count too: smooth border | only the closest points count: islands |

The problem has one bottom, so the solver always finds the same answer. But time grows between \(n^2\) and \(n^3\) for \(n\) rows, and memory with \(n^2\).

#### Assumptions & Inductive Biases
It believes that **room on both sides of the border is good**, and that points which are close in the kernel have the same class.

- **It helps** with few rows and many features, even with more features than rows. A wide street leaves few choices, so there is little room for overfitting.
- **It breaks** when the classes overlap a lot: then most points become support vectors, and the street means nothing. It also breaks when labels are wrong near the border.
- **RBF kernel:** far away from all training points every similarity is 0. So all far points get the same answer, whatever they look like.

#### Data Requirements & Preprocessing
- **Scaling is a must**, since both the street and the kernel are made of distances. Breast cancer data: 91.6% on new data without scaling, 97.3% with it.
- **Categories:** one-hot vectors. **Missing values:** fill them.
- **Outliers:** one far-out point can't turn the street, because its push is limited by \(C\).
- **Rare classes:** use `class_weight="balanced"`, which raises the price for mistakes on the rare class.
- **What unlocks it:** a kernel that fits the data. There are kernels for texts, for molecules and for trees of data. This is feature engineering without computing the features.

#### Regularization & Complexity Control
\(C\) and \(\gamma\) both make the border wilder. The picture shows \(\gamma\) alone:
""" + plot("svm-gamma") + r"""
| Breast cancer data, \(\gamma\) with \(C = 1\) | Support vectors | Training accuracy | New data accuracy |
|---|---|---|---|
| 0.001 | 200 | 95.2% | 94.9% |
| **0.033** (1 / number of features) | 119 | 98.8% | **97.3%** |
| 0.1 | 221 | 99.1% | 96.0% |
| 1 | **568 of 569** | 100% | 63.1% |

The last row is pure memorizing: nearly every point is an island of its own, and anything else gets the most common answer. **The number of support vectors is a free warning sign.** Search \(C\) and \(\gamma\) together, on a logarithmic scale.

#### Evaluation, Diagnostics & Failure Modes
**Metrics:** AUC works directly on the signed distance. For probabilities, wrap it in `CalibratedClassifierCV`. **Leakage trap:** the scaler belongs inside the folds, so search with a pipeline.

- **Heat map** of the score over \(C\) and \(\gamma\): the best place should be inside the map, not at its border.
- **Share of support vectors:** above one half means that the kernel doesn't fit, or that the classes overlap.

| Failure | Why |
|---|---|
| Everything gets the same class | \(\gamma\) far too large, or \(C\) far too small |
| Training takes hours | too many rows for a kernel |
| Worse than logistic regression | not scaled, or not tuned |

#### Interpretability & Production Trade-offs
**Explaining it:** a linear SVM has weights that you can read like those of logistic regression, only without the odds. With a kernel you can show the support vectors, but there is no short reason for a decision.

| In production | |
|---|---|
| Training | fine up to some 10,000 rows |
| Latency | one kernel value per support vector. With many of them, it is slow |
| Drift | must be trained again from the start |
| Go simpler | on the breast cancer data, the linear kernel also reaches 97.3%. Then take it |
| Go more complex | beyond some 10,000 rows, a linear SVM or the methods of [[Gradient boosting]] are the better choice |

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

search = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                      {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1]}, cv=5)
search.fit(X, y)
```
""")

compare(2, 'Side by side: classification', ['2', '4'], r"""
Two tasks. In the first one, two long groups lie side by side, and a slanted line is the right answer. In the second one, no line can be right.
""" + plot("compare-classification") + r"""
| | Tilted groups: wrong | Ring: wrong | Gives probabilities | Border | Main strength | Main weakness |
|---|---|---|---|---|---|---|
| Perceptron | 21.7% | 49.5% | no | straight | learns row by row | stops anywhere, or never |
| Logistic, softmax regression | **13.1%** | 51.3% | **honest ones** | straight | odds you can explain | needs hand-made features for curves |
| Naive Bayes | 29.0% | 10.3% | too extreme | bends a little | few rows, many features | believes that features are independent |
| LDA | **13.1%** | 51.1% | good, if bells fit | straight | few rows, also reduces features | the same shape for all groups |
| SVM, linear | 13.2% | 38.3% | no | straight | many features | no reasons, no probabilities |
| SVM, RBF kernel | 13.5% | **9.5%** | no | any | curves with few rows | slow with many rows, needs tuning |

**What the numbers show**
- **Three ways to the same line.** Logistic regression, LDA and the linear SVM have different goals, but end up nearly equal on the tilted groups.
- **Naive Bayes shows both sides of its belief.** The two features go together, and it can't see that. So it is last on the left. On the ring its bells of different width are just right.
- **38% on the ring is no success.** The linear SVM cuts off one side of the ring and is wrong about most of the rest of it.

**How to choose**
- **Start with logistic regression.** Beat it before you use anything else.
- **Text, or very few rows:** naive Bayes. **Few rows with measurements:** LDA.
- **A curved border and up to some 10,000 rows:** SVM with an RBF kernel, or a model of the next section.
""")

section("Regression & classification", """
These models do **both**. They cut the data into regions or neighborhoods, and then give everyone in the same place the same answer: the mean for numbers, the majority for categories. Nothing has to be straight. The price is that they can learn the noise as well, so most of this section is about preventing that.
""")

model(2, 'k-nearest neighbors (k-NN)', ['4'], {
    'k-nearest neighbors': 'Predicts by asking the k most similar known examples (k-NN).',
    'curse of dimensionality': 'With very many features all points are about equally far apart, so "nearest" means little.',
    'embedding': 'A list of numbers that describes the meaning of a text or picture. Similar things get similar lists.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification (the majority of the neighbors) and regression (their average). The same search also finds similar products or texts, so it is used for ranking, too.
- **Input:** anything with a sensible *distance*. **Output:** a class with the share of votes, or a number.
- **What it can draw:** any border at all, in as many pieces as needed. It has no parameters. The data itself is the model.

#### Core Intuition & Geometry
**In one sentence:** new in the valley and unsure about a berry, ask the five people who live closest, and do what most of them say.

Ask the \(k\) most similar known cases and go with the majority. There is no training: the data *is* the model.
""" + plot("k-nearest-neighbors") + r"""
With \(k = 1\), every training point owns the area that is closer to it than to any other point. The map looks like a mosaic. A larger \(k\) melts the tiles together.

#### Objective Function (Loss / Scoring)
There is none: k-NN minimizes nothing. It has a rule instead of a goal:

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

**What if you swap the distance?** Here the distance does the job that the loss does elsewhere. It decides what "similar" means.

| Distance | Fits |
|---|---|
| Straight line (Euclidean) | scaled numbers |
| Sum of the differences (Manhattan) | many features, a few large differences |
| Angle (cosine) | texts and embeddings, where length means nothing |
| Share of differing answers (Hamming) | yes/no features and categories |

You can also swap the vote: `weights="distance"` gives closer neighbors a louder voice.

#### Training / Optimization Algorithm
Training means storing the table. All the work comes later, for each prediction: measure the distance to all \(n\) rows, keep the \(k\) smallest, vote.

| | Time for one prediction |
|---|---|
| Compare with everybody | grows with \(n \cdot p\) |
| Search tree (`kd_tree`, `ball_tree`) | grows with \(\log n\), but only up to about 20 features |
| Approximate index | very fast also for millions of rows, but may miss a neighbor now and then |

The hyperparameters are \(k\), the distance and the kind of vote. Nothing has to converge.

#### Assumptions & Inductive Biases
It believes that **near things have the same answer**, and that all features are equally important for "near".

- **It helps** when the border is wild and you have many rows in few dimensions.
- **It breaks** when most features are noise, because they drown the useful ones. It also breaks at the border of the data, where all neighbors are on the same side.

##### The curse of dimensionality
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

#### Data Requirements & Preprocessing
- **Scaling is a must.** Otherwise the feature with the largest unit decides alone. On the breast cancer data with \(k = 9\): 93.0% on new data without scaling, 96.6% with it.
- **Useless features do harm.** Drop them. No weight will save you here, because there are no weights.
- **Categories:** one-hot vectors, or a distance made for categories.
- **Missing values:** fill them first. A distance to nothing doesn't exist.
- **Outliers** hurt little, as they only speak for their own corner.
- **What unlocks it:** a better space. k-NN on raw pixels is poor. k-NN on good embeddings is excellent.

#### Regularization & Complexity Control
The knob is \(k\), and it works backwards: a *small* \(k\) is the complex model.

| Breast cancer data, \(k\) | Training accuracy | New data accuracy |
|---|---|---|
| 1 | 100% | 95.1% |
| **5** | 97.7% | **96.7%** |
| 31 | 95.4% | 95.3% |
| 101 | 93.1% | 92.8% |
| 301 | 75.4% | 75.4% |

With \(k = 1\) each training point is its own neighbor, so 100% means nothing. With 301 of about 455 training rows, everybody asks nearly the same crowd: high bias, no variance. Take an odd \(k\) for two classes, so that there are no ties.

#### Evaluation, Diagnostics & Failure Modes
**Metric:** the usual ones for classes or numbers. The share of votes is a rough probability: with \(k = 5\) it can only be 0, 0.2, 0.4 and so on. **Leakage trap:** copies. If the same customer is in the training and the test set, the nearest neighbor is the answer itself. Split by customer.

- **Draw both errors against \(k\).** You should see the valley.
- **Look at the distances.** If the nearest neighbor of a new point is far away, the model is guessing.

| Failure | Why |
|---|---|
| A feature seems not to exist | it was not scaled |
| The rare class is never predicted | the large class wins every vote. Weigh the votes by distance |
| Great in the test, slow in production | the time grows with the number of rows |

#### Interpretability & Production Trade-offs
**Explaining it:** show the neighbors. "We expect 40 minutes, because these five similar deliveries took 38 to 43" convinces people without any formula. But it can't tell you which feature matters in general. Use permutation importance for that.

| In production | |
|---|---|
| Training | none |
| Latency | the weak point, and the whole training data must be in memory. That can also be a privacy problem |
| Drift | easy: add new rows, delete old ones. No retraining |
| Go simpler | if logistic regression is as good, it is smaller and faster |
| Go more complex | if you have many mixed features, take the tree methods of the coming chapters |

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")).fit(X, y)
distances, rows = knn[-1].kneighbors(knn[0].transform(X_new))      # the neighbors: your explanation
```
""")

model(2, 'Decision tree', ['5'], {
    'decision tree': 'A model that asks one yes/no question after another until it reaches an answer.',
    'node': 'A point in the tree where a question is asked.',
    'entropy': 'A measure of disorder: 0 when all examples agree, 1 when two classes are perfectly mixed.',
    'information gain': 'How much a question lowers the entropy.',
    'leaf': 'An end point of the tree, where the answer is.',
    'pruning': "Cutting off branches that don't earn their complexity.",
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification and regression.
- **Input:** a table with mixed columns: numbers, categories, yes/no. **Output:** the class shares or the mean of the leaf in which the example ends up.
- **What it can draw:** boxes. Every border is parallel to an axis, and inside a box the answer is constant. With enough boxes it can imitate any shape, but only in steps.

#### Core Intuition & Geometry
**In one sentence:** play "guess the animal", and always ask the question that splits the possibilities best.

Split, then split each part again. Every question cuts a box in two, so the model is a set of boxes that you can read as rules.
""" + plot("decision-tree") + r"""
Each question cuts one box into two. The next question may be different on each side. That is how a tree finds effects that depend on each other, such as "distance matters only in the rush hour".

#### Objective Function (Loss / Scoring)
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

**What if you swap it?** Choosing splits by accuracy sounds natural, but it is too coarse. Many useful splits don't change the majority on either side, so accuracy sees no progress, while entropy and Gini do. For regression the measure is the squared error around the mean of each side.

#### Training / Optimization Algorithm
The tree is grown **greedily**: at each node, take the best question now, and never look back.

$$
(j, s) = \arg\max_{j, s} \text{Gain}(S; x_j \le s)
$$

| Symbol | Meaning |
|---|---|
| \(j, s\) | the feature and the threshold of the split |
| \(S\) | the examples that reach the node |
| \(\text{Gain}(S; x_j \le s)\) | information gain of asking "is feature \(j\) at most \(s\)?" there |

**How a leaf gets its answer.** A leaf gives everyone in its box the same answer, so it is the best constant of [[Regression metrics]] again. For numbers and squared error that is the **mean** of the box. For classes, maximum likelihood gives the **share** of each class in the box, by counting, as in [[Naive Bayes]]. The *questions* have no such formula: the tree tries every feature and threshold and keeps the best. It looks only one step ahead, so the whole tree needn't be the best one possible.

##### The best question, number by number
Eight examples in a row, four of each class. A tree tries every split and writes down one number for each: the gain.
""" + plot("split-by-hand") + r"""
- **A pure side has entropy 0.** The split at 3.5 has three blue points and nothing else on its left.
- **Large sides count more.** *mixed* weighs each entropy with the number of points on that side: (3 · 0 + 5 · 0.72) / 8 = 0.45.
- **Even splits aren't always good.** The split at 4.5 cuts the data in half, but both sides stay mixed: it has the smallest gain, 0.19.
- **Ties happen.** 3.5 and 5.5 are equally good. Small changes of the data can tip the balance, which is why single trees are unstable.

##### Cost
Sort each feature once, then walk through the possible splits: about \(p \cdot n \log n\) steps per level of the tree, for \(n\) rows and \(p\) features. Finding the *best possible* tree would take for ever, so nobody does it.

#### Assumptions & Inductive Biases
It believes that the world consists of **rules with thresholds**, and that a few features matter at a time.

| Strong | Weak |
|---|---|
| Readable, no scaling, mixed feature types | Small changes of the data give another tree |
| Finds interactions by itself | Steps instead of smooth curves; cannot extrapolate |

- **It helps** with thresholds that really exist: tax limits, age limits, "above 38 degrees".
- **It breaks** on slanted lines: "income larger than debt" needs a long staircase. And beyond the data it repeats its last value for ever.

#### Data Requirements & Preprocessing
- **Scaling and logarithms:** useless. Only the *order* of the values counts.
- **Outliers** in the features: harmless, for the same reason. In \(y\) they still pull the mean of a leaf.
- **Missing values:** scikit-learn sends them to the side where they help most.
- **Categories:** one-hot vectors work, but many rare categories split badly. Beware of columns with a different value in each row, such as an ID. They give perfect splits and mean nothing.
- **What unlocks it:** differences and ratios, such as "debt / income". The tree can't build them itself.

#### Regularization & Complexity Control
Two ways to stop a tree. **Before:** `max_depth`, `min_samples_leaf`. **Afterwards:** grow it fully, then cut off branches that don't earn their price (pruning):

$$
R_\alpha(T) = R(T) + \alpha \lvert T \rvert
$$

| Symbol | Meaning |
|---|---|
| \(T\) | a tree |
| \(R(T)\) | its training error |
| \(\lvert T \rvert\) | its number of leaves |
| \(\alpha\) | price of a leaf; a larger \(\alpha\) prunes more |
| \(R_\alpha(T)\) | what pruning minimizes |

| Diabetes data, depth | Training RMSE | New data RMSE |
|---|---|---|
| 1 | 64.4 | 68.2 |
| **2** | 57.4 | **62.8** |
| 5 | 43.9 | 66.6 |
| no limit | **0.0** | 81.6 |

A full tree has no training error at all, and on new patients it is worse than always saying the mean (77.0). A depth of 2 asks each patient two questions, and that is the best this tree can do here.

#### Evaluation, Diagnostics & Failure Modes
**Metric:** as usual. The probabilities of a deep tree are nearly all 0 or 1, so don't trust them. **Leakage trap:** a tree finds a leak at once. If the first question alone gives 99%, look at that column.

- **Read the first three levels.** They should make sense to someone who knows the subject.
- **Train on two halves** of the data. If the trees look very different, don't draw conclusions from a single one.

| Failure | Why |
|---|---|
| Perfect in training, poor on new data | no limit |
| Another tree after each retraining | two questions were nearly equally good |
| Flat forecast for a growing business | a tree can't go beyond the values it has seen |

#### Interpretability & Production Trade-offs
**Explaining it:** follow the path. "Distance above 6 km, rush hour, so 41 minutes." A small tree can be printed and discussed. A tree with 500 leaves can't, so readability ends where accuracy starts. The importance that comes with the model prefers columns with many different values. Use permutation importance.

| In production | |
|---|---|
| Training | seconds |
| Latency | one comparison per level: a handful of `if` statements |
| Drift | thresholds get old. Retraining may change all the rules at once |
| Go simpler | if one or two rules are enough, write them down as rules |
| Go more complex | if accuracy matters more than reading it: many trees, in the next four chapters |

```python
from sklearn.tree import DecisionTreeClassifier, export_text

tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20).fit(X, y)     # or ccp_alpha, the α above
print(export_text(tree, feature_names=names))                                  # the rules as text
```
""")

model(3, 'Random forest', ['5'], {
    'ensemble': 'Several models that decide together.',
    'bootstrap sample': 'A random draw of n rows from n rows with putting back, so some appear twice and some not at all.',
    'bagging': 'Training the same kind of model on many bootstrap samples and averaging them.',
    'random forest': 'Bagging with trees that may look at only a few random features at every split.',
    'out-of-bag score': 'A free validation score: each tree is tested on the rows it never drew.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification (the trees vote) and regression (the trees are averaged).
- **Input:** a table with mixed columns, as for a single tree. **Output:** a class with the share of votes, or a number.
- **What it can draw:** the average of hundreds of box patterns. The steps become so small that borders look nearly smooth.

#### Core Intuition & Geometry
**In one sentence:** one hunter guesses the weight of the mammoth badly, but the average of a hundred is close, if they don't copy from each other.

##### Step 1: bagging
One deep tree is a jumpy expert. Train many, each on its own random re-draw of the data, and average them: the quirks cancel, the common part stays.
""" + plot("bagging") + r"""

##### Step 2: make the trees differ
To push \(\rho\) down, make the trees think differently: at each split a tree may look at only a few random features. Weaker single trees, better forest.
""" + plot("random-forest") + r"""

#### Objective Function (Loss / Scoring)
The forest has no goal of its own. Each tree makes its impurity small, as in the last chapter, and nobody trains the trees to work together. What gets better is the **variance of the average**:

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

**What if you swap it?** Averaging the class shares of the trees instead of counting their votes gives smoother probabilities. scikit-learn does that. For regression with outliers, a forest can also use the absolute error in each split, but that is much slower.

#### Training / Optimization Algorithm
For each tree: draw a bootstrap sample, grow the tree nearly without limits, and offer only \(m\) random features at each split. Then let all trees vote:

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

| Hyperparameter | What it does |
|---|---|
| `n_estimators` | number of trees. More is better or equal, never worse. 300 is plenty for most tables |
| `max_features` | the \(m\) above. Fewer makes the trees more different, but each one weaker |
| `min_samples_leaf` | larger leaves: smoother, smaller, faster |

The trees don't need each other, so they can be grown in parallel. Time and memory grow with the number of trees.

#### Assumptions & Inductive Biases
It inherits the beliefs of a tree: boxes, thresholds, no slanted lines. In addition, it believes that the **mistakes of the trees point in different directions**.

- **It helps** with noisy tables, mixed columns, and effects that depend on each other.
- **It breaks** when only a few of very many features are useful: then most splits are offered nothing but noise. And it can't go beyond the largest value it has seen, just like a single tree.

#### Data Requirements & Preprocessing
- **Scaling:** not needed. **Outliers** in the features: harmless.
- **Missing values:** scikit-learn's forests accept them. Other libraries may want them filled.
- **Categories:** one-hot vectors, or plain numbers for each category. Both usually work.
- **Rare classes:** `class_weight="balanced_subsample"`, or draw equally many rows per class for each tree.
- **What unlocks it:** the same as for a tree: ratios, differences, "days since the last order".

#### Regularization & Complexity Control
| Breast cancer data | New data accuracy |
|---|---|
| 1 tree | 91.8% |
| 10 trees | 95.6% |
| 100 trees | 96.0% |
| 300 trees | 95.9% |

- **The number of trees is not a complexity knob.** From 100 on, nothing happens any more. The differences are chance.
- **The real knobs** are the size of the leaves and `max_features`. With 1, 5 or all 30 features per split, the accuracy here is 95.9%, 96.0% and 95.7%. The default is hard to beat, and that is the charm of this model.

#### Evaluation, Diagnostics & Failure Modes
**In practice:** more trees never overfit, they only cost time. Each tree misses about 37 % of the rows; testing on those gives the free **out-of-bag** score (`oob_score=True`).

On the breast cancer data the out-of-bag accuracy is 96.5%, close to the cross-validated 95.9%, without a single extra training run. But it is only honest if the rows are independent. With several rows per customer, the "unseen" row has a sibling in the training. Use `GroupKFold` then.

- **Training accuracy is always near 100%.** That is normal here, and says nothing.
- **Error against the number of trees:** when it is flat, you have enough.

| Failure | Why |
|---|---|
| Probabilities never reach 0 or 1 | hundreds of trees rarely agree completely. Calibrate |
| Forecasts too low in a growing market | no prediction beyond the largest value seen |
| Importance points to an ID or a noise column | the built-in importance prefers columns with many values |

#### Interpretability & Production Trade-offs
**Explaining it:** nobody can read 300 trees. Use permutation importance for the whole model and SHAP values for one prediction. For trees, both are fast.

| In production | |
|---|---|
| Training | parallel, minutes |
| Latency | every tree must be asked. The model can take hundreds of megabytes |
| Drift | robust against odd inputs, but slow trends need regular retraining |
| Go simpler | if a single small tree or logistic regression is nearly as good |
| Go more complex | if the last percent matters, and you have time to tune: [[Gradient boosting]] |

```python
from sklearn.ensemble import RandomForestClassifier

forest = RandomForestClassifier(300, min_samples_leaf=2, oob_score=True, n_jobs=-1).fit(X, y)
print(forest.oob_score_)
```
""")

model(3, 'AdaBoost', ['5'], {
    'boosting': 'Building models one after the other, where each one works on what the previous ones got wrong.',
    'stump': 'A tree with a single question.',
    'AdaBoost': 'Boosting that makes wrongly predicted examples heavier for the next stump.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** classification with two classes. There are versions for more classes and for regression.
- **Input:** a table, as for trees. **Output:** a side, \(-1\) or \(+1\), from a weighted vote.
- **What it can draw:** a sum of simple cuts. With stumps, each feature adds its own staircase, and effects that depend on each other can't be learned. With trees of depth 2 they can.

#### Core Intuition & Geometry
**In one sentence:** after every exam, you study most what you got wrong.

Work through mistakes like a student: after each round, the examples you got wrong count more. Each new **stump** (a tree with one question) concentrates on them, and good stumps get a louder voice.
""" + plot("adaboost") + r"""
A single stump is hardly better than a coin flip. The trick is that each new one is good exactly where the others are bad.

#### Objective Function (Loss / Scoring)
AdaBoost makes the **exponential loss** small. Nobody knew this when it was invented. It was found out later:

$$
E = \sum_{i=1}^{n} e^{-y_i F(x_i)}
$$

| Symbol | Meaning |
|---|---|
| \(E\) | exponential loss over all examples |
| \(n\) | number of examples |
| \(x_i, y_i\) | features and true class (\(-1\) or \(+1\)) of example \(i\) |
| \(F(x_i)\) | weighted sum of the votes, before taking the sign |
| \(e\) | 2.71828… |

**What if you swap it?** Compare what one example costs, if the sum of the votes is wrong by a lot:

| \(y_i F(x_i)\) | Exponential loss | Log loss |
|---|---|---|
| +2: right and sure | 0.14 | 0.13 |
| 0: undecided | 1 | 0.69 |
| −2: wrong and sure | 7.4 | 2.1 |
| −5: wrong and very sure | **148** | 5.0 |

One example with a wrong label can cost more than a hundred good ones. With log loss (called LogitBoost) it stays bearable. This idea leads to the next chapter.

#### Training / Optimization Algorithm
In each round, fit a stump to the weighted examples, compute its voice, and change the weights:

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

**How we get the voice \(\alpha_t\).** AdaBoost makes the *exponential loss* small: \(e^{-y_i F}\) is tiny for a right and confident answer, and huge for a wrong and confident one. Here \(F\) is the weighted sum of votes before taking the sign. When we add \(\alpha_t h_t\), the loss of example \(i\) is multiplied by \(e^{-\alpha_t y_i h_t(x_i)}\). That is \(e^{-\alpha_t}\) if the stump is right and \(e^{\alpha_t}\) if it is wrong. The wrong ones have total weight \(\varepsilon_t\):

$$
E(\alpha_t) = (1 - \varepsilon_t) e^{-\alpha_t} + \varepsilon_t e^{\alpha_t}
$$

Take the slope, set it to zero, and multiply by \(e^{\alpha_t}\):

$$
-(1 - \varepsilon_t) e^{-\alpha_t} + \varepsilon_t e^{\alpha_t} = 0
\;\;\Rightarrow\;\;
e^{2 \alpha_t} = \frac{1 - \varepsilon_t}{\varepsilon_t}
\;\;\Rightarrow\;\;
\boxed{\alpha_t = \frac{1}{2} \ln \frac{1 - \varepsilon_t}{\varepsilon_t}}
$$

**How we get the new weights.** The weight of an example is its share of the loss so far. So it is multiplied by the same factor, and \(Z_t = E(\alpha_t)\) brings the sum back to 1.

**Example:** a stump with error \(\varepsilon_t = 0.2\).

| | Result |
|---|---|
| voice | \(\frac{1}{2} \ln 4 = 0.69\) |
| factor for right answers | \(e^{-0.69} = 0.5\) |
| factor for wrong answers | \(e^{0.69} = 2\) |
| total weight of the right ones | \(0.8 \cdot 0.5 = 0.4\) |
| total weight of the wrong ones | \(0.2 \cdot 2 = 0.4\) |
| loss \(E\) | falls from 1 to 0.8 |

After every round the right and the wrong ones weigh the same. The last stump would now be no better than a coin flip, so the next one must learn something new.

##### AdaBoost, number by number
Six examples and three stumps. The point at \(x = 5\) sits on the wrong side of the others, so no single stump gets everything right.
""" + plot("adaboost-by-hand") + r"""
- **Round 1:** one mistake with weight 0.17. The stump gets the voice 0.80, and the weight of the missed point jumps to 0.50, as much as all others together.
- **Round 2:** the next stump must get that point right. It pays with two other mistakes, but light ones: the error is only 0.20.
- **After every round** the wrong points hold exactly half of the weight.
- **Together** the three voices get 6 of 6 right, although each stump alone fails somewhere.

##### Knobs and cost
The hyperparameters are the number of rounds, the depth of the small trees, and a learning rate that makes each voice quieter. Each round costs one pass over sorted features, so it is fast. But the rounds can't run in parallel, as each one needs the weights of the last.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Every mistake is worth learning from | clean labels | labels are wrong: it fights for them until the end |
| Each round finds something better than a coin flip | many weak clues | nothing is left to learn |
| Simple cuts add up to the answer | effects that add up | features that only work together, if you use stumps |

#### Data Requirements & Preprocessing
- **Clean labels** matter more than anything else. So the examples with the largest weights are a good list of labels to check by hand.
- **Outliers** in the features are harmless, as for all trees.
- **Scaling:** not needed. **Categories:** one-hot vectors.
- **Missing values:** fill them first. scikit-learn's version refuses tables with gaps.
- **What unlocks it:** products and ratios of features, since stumps look at one column at a time.

#### Regularization & Complexity Control
| Breast cancer data, stumps | Training accuracy | New data accuracy |
|---|---|---|
| 1 | 92.6% | 89.0% |
| 5 | 96.5% | 93.7% |
| 20 | 99.5% | 95.8% |
| 50 | **100%** | 96.7% |
| 200 | 100% | **97.0%** |

**A famous surprise:** the training error is 0 after 50 rounds, but new data still gets a little better. The votes become clearer, like a wider street in an SVM.

**It doesn't always end well.** Now 10% of the training labels are flipped on purpose, and the test labels stay clean:

| 10% wrong labels in training | New data accuracy |
|---|---|
| AdaBoost, 50 stumps | 92.6% |
| AdaBoost, 200 stumps | 91.2% |
| Random forest | **96.1%** |

#### Evaluation, Diagnostics & Failure Modes
**Metric:** the usual ones, and AUC on the weighted sum. The probabilities are pushed away from 0 and 1 or toward them, depending on the settings. Calibrate if you need them.

- **Draw training and validation error per round.** If the validation error rises, stop earlier.
- **Look at the heaviest examples.** They are wrong labels, odd cases, or a sign that a feature is missing.

**In practice:** sensitive to wrong labels, because it keeps raising the weight of points that cannot be learned.

| Failure | Why |
|---|---|
| Gets worse with more rounds | wrong labels |
| Error of the new stumps close to 0.5 | nothing left to learn: stop |

#### Interpretability & Production Trade-offs
**Explaining it:** with stumps, every feature has its own staircase that you can draw. Add up the voices of all its stumps. That is more readable than a forest.

| In production | |
|---|---|
| Training | fast, but one round after the other |
| Latency | one comparison per stump: tiny |
| Drift | must be trained again |
| Go simpler | a single tree if you must print it |
| Go more complex | today nearly everybody takes the gradient version of the next chapter: any loss, stronger, less afraid of wrong labels |

It is still good to know. Early face detection in digital cameras ran on it, and it is the easiest way to understand boosting.

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, learning_rate=0.5).fit(X, y)
```
""")

model(3, 'Gradient boosting', ['5'], {
    'gradient boosting': 'Boosting where every new small tree predicts what is still left over.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** regression, classification and ranking. Anything with a loss that has a slope.
- **Input:** a table with mixed columns. **Output:** a number, or a score that becomes a probability.
- **What it can draw:** a sum of many small trees. It can follow curves, thresholds and effects that depend on each other. The depth of the trees says how many features can work together.

#### Core Intuition & Geometry
**In one sentence:** the first hunter misses by three steps, and the second one doesn't start again, but corrects only those three steps.

Predict the average. Look at what is left over, let a small tree predict *that*, add a part of it, and repeat. As in golf, each stroke starts where the last one stopped.
""" + plot("gradient-boosting") + r"""

#### Objective Function (Loss / Scoring)
You choose the loss. That is the strength of this method: it only needs to know which way is downhill for each example.

| Loss \(\ell\) of one example | \(r_i\), minus its slope | In words |
|---|---|---|
| \(\frac{1}{2} (y_i - F)^2\) | \(y_i - F\) | the residual |
| \(\lvert y_i - F \rvert\) | \(+1\) or \(-1\) | only the direction |
| log loss, \(F\) is the score | \(y_i - p_i\) | truth − probability \(p_i\) |

| Symbol | Meaning |
|---|---|
| \(\ell\) | loss of one prediction |
| \(y_i\) | true value or class of example \(i\) |
| \(F\) | the current prediction, or the score for classes |
| \(p_i\) | the probability that belongs to this score |
| \(r_i\) | what the next tree has to learn |

**What if you swap it?** With the absolute error, outliers lose their power, because every example pulls with the same force. With a quantile loss you predict "90% of deliveries are faster than this". With a ranking loss, only the order of the results counts.

#### Training / Optimization Algorithm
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

**How we get there.** It is gradient descent, but the thing we move is not a weight. It is the **prediction** \(F(x_i)\) for each example. Downhill means: change each prediction by minus the slope of its loss. That is \(r_i\). For the losses in the table above, that is simply the second column.

We can't store one step per example, because new examples need an answer too. So a small tree learns the steps: \(h_m\) is fitted to the \(r_i\) with squared error. The learning rate \(\nu\) does the job that \(\eta\) has in gradient descent. The start \(F_0\) is the best constant: the mean for squared error.

##### Gradient boosting, number by number
Five points, and trees with a single question. The model starts with the mean, 5, for everybody.
""" + plot("boosting-by-hand") + r"""
- **One round is one table:** residual \(y - F\), then a tree \(h\) that predicts it, then half of the tree is added to \(F\). Half, because the learning rate is 0.5 here.
- **A leaf can only say one number**, the mean of its residuals. So the point at \(x = 5\) gets +1.67 in the first round, although its residual is 0. Later trees repair that.
- **The loss** falls from 5.20 to 0.01 after 20 trees. That is the danger, too: with noisy data the last trees would learn the noise.

##### Knobs and cost
| Hyperparameter | Typical | What it does |
|---|---|---|
| Learning rate \(\nu\) | 0.03–0.1 | smaller is better, but needs more trees |
| Number of trees | hundreds | let early stopping choose |
| Depth, or number of leaves | 3–8, or 31 | how many features can work together |
| Share of rows and columns per tree | 0.5–1 | makes the trees differ, as in a forest |

The trees come one after the other. Within one tree, modern versions put the values into 255 bins and only compare bins. That makes millions of rows possible.

#### Assumptions & Inductive Biases
It believes that the answer is a **sum of small corrections**, each with a few thresholds.

- **It helps** on nearly every table with some thousand rows or more. For years it has won most competitions on such data.
- **It breaks** with little data, with much noise, and when the future goes beyond the values seen in training.

| | Random forest | Gradient boosting |
|---|---|---|
| Trees | Deep, independent, parallel | Small, one after the other |
| Lowers mainly | Variance | Bias |
| Too many trees | Harmless | Overfit: use early stopping |
| Tuning | Little | Learning rate, depth, number of trees |

#### Data Requirements & Preprocessing
- **Scaling:** not needed. **Outliers** in the features: harmless. In \(y\): choose a robust loss.
- **Missing values:** the histogram versions learn which side they belong to. Don't fill them.
- **Categories:** LightGBM, CatBoost and scikit-learn's histogram version take them directly. For thousands of categories, use the mean of \(y\) per category, computed inside each fold. Otherwise it leaks.
- **What unlocks it:** counts and averages over time ("orders in the last 30 days"), ratios, and differences to the usual value of the same customer. This is where most of the gain is.

#### Regularization & Complexity Control
Here more trees *do* overfit. The training error falls for ever, and the validation error turns around.
""" + plot("early-stopping") + r"""
| Diabetes data | Trees | Training RMSE | New data RMSE |
|---|---|---|---|
| \(\nu = 0.1\) | 10 | 53.9 | 60.4 |
| \(\nu = 0.1\) | **35** | 41.0 | **57.0** |
| \(\nu = 0.1\) | 400 | 9.9 | 62.8 |
| \(\nu = 0.5\) | **5** | 44.5 | 59.0 |
| \(\nu = 0.5\) | 400 | 0.0 | 68.8 |
| \(\nu = 0.03\) | **117** | 41.1 | **57.0** |

- **Small steps reach a better place** than large ones: 57.0 against 59.0. From 0.1 to 0.03 there is nothing more to gain here, only more trees to compute.
- **And still:** plain linear regression gets 54.9 on this data. With 442 rows and nearly straight effects, the simple model wins.

#### Evaluation, Diagnostics & Failure Modes
**Metric:** choose it from the business, then a loss that is close to it. **Leakage trap:** early stopping looks at the validation set hundreds of times. So this set is no longer "unseen". Keep a separate test set for the final number.

- **Draw both errors per tree.** The gap shows overfitting, the lowest point is where to stop.
- **Split by time** if the model will predict the future. A random split lets it look ahead.

| Failure | Why |
|---|---|
| Wonderful offline, poor live | a feature that is only known later. This model finds every leak |
| Best number of trees is the maximum | it wasn't finished: allow more trees |
| Best number of trees is below 20 | the learning rate is too large |

#### Interpretability & Production Trade-offs
**Explaining it:** permutation importance for the whole model, SHAP values for one decision. If a rule must hold, such as "more debt never lowers the risk", force it with `monotonic_cst`.

| In production | |
|---|---|
| Training | seconds to minutes on a normal computer |
| Latency | hundreds of small trees: usually below a millisecond |
| Drift | sensitive, since it learned fine details. Watch the inputs, and train again regularly |
| Go simpler | few rows, straight effects, or a law that asks for simple reasons |
| Go more complex | for pictures, sound and free text, use neural networks. On tables they rarely win |

```python
from sklearn.ensemble import HistGradientBoostingClassifier

model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=2000, early_stopping=True)
model.fit(X_train, y_train)
print(model.n_iter_, "trees were enough")
```
""")

model(3, 'XGBoost', ['5'], {
    'XGBoost': 'A fast and popular version of gradient boosting that also uses the bend of the loss.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** the same as gradient boosting: regression, classification and ranking on tables.
- **Input:** numbers and categories, also with gaps. **Output:** a number, or a score that becomes a probability.
- **What it can draw:** the same sums of small trees. What is new is how a tree is built, how complexity is paid for, and how fast it runs.

#### Core Intuition & Geometry
**In one sentence:** don't only feel which way is downhill, but also how the ground bends, and then jump straight to the bottom of the dip.

Plain boosting knows only which way is downhill. XGBoost also measures how the slope *bends*, lays a parabola on the loss and jumps to its lowest point. The same formula scores splits and charges for complexity.
""" + plot("xgboost") + r"""

#### Objective Function (Loss / Scoring)
The price for complexity is part of the goal itself:

$$
\text{Obj} \approx \sum_{i=1}^{n} \left[ g_i h(x_i) + \frac{1}{2} q_i h(x_i)^2 \right] + \gamma J + \frac{\lambda}{2} \sum_{j=1}^{J} w_j^2
$$

| Symbol | Meaning |
|---|---|
| \(\text{Obj}\) | what the new tree minimizes |
| \(n\) | number of examples |
| \(h(x_i)\) | output of the new tree for example \(i\) |
| \(g_i\) | slope (first derivative) of the loss at the current prediction |
| \(q_i\) | bend (second derivative) of the loss there; the papers write \(h_i\) |
| \(J, j\) | number of leaves, index of one leaf |
| \(w_j\) | value of leaf \(j\) |
| \(\gamma\) | price of one more leaf |
| \(\lambda\) | L2 penalty on the leaf values |

**How we get the parabola.** Any smooth curve looks like a parabola if you stand close enough. Height, slope and bend at the current prediction give the loss after a small change \(h\): \(\ell(F + h) \approx \ell(F) + g h + \frac{1}{2} q h^2\). The first part doesn't depend on the new tree, so it drops out. That is the sum in \(\text{Obj}\).

**What if you swap it?** Bring your own loss: XGBoost only asks for its slope and its bend at each example. The loss needs a real bend, though. The absolute error has none, so it needs a special treatment.

#### Training / Optimization Algorithm
The best leaf values and the score of a split both have a formula:

$$
w_j^\ast = -\frac{G_j}{Q_j + \lambda}
\qquad
\text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{Q_L + \lambda} + \frac{G_R^2}{Q_R + \lambda} - \frac{(G_L + G_R)^2}{Q_L + Q_R + \lambda} \right] - \gamma
$$

| Symbol | Meaning |
|---|---|
| \(w_j^\ast\) | the best value for leaf \(j\) |
| \(G_j, Q_j\) | sums of \(g_i\) and \(q_i\) over the examples in leaf \(j\) |
| \(G_L, G_R, Q_L, Q_R\) | the same sums for the left and right side of a split |
| \(\text{Gain}\) | how much a split helps; negative means do not split |

**How we get the leaf value.** Everyone in leaf \(j\) gets the same value \(w_j\), so collect their slopes and bends into \(G_j\) and \(Q_j\). Each leaf can then be solved alone:

$$
G_j w_j + \frac{1}{2} (Q_j + \lambda) w_j^2
\;\;\xrightarrow{\text{ slope } = 0\ }\;\;
G_j + (Q_j + \lambda) w_j = 0
\;\;\Rightarrow\;\;
\boxed{w_j^\ast = -\frac{G_j}{Q_j + \lambda}}
$$

**How we get the gain.** Put \(w_j^\ast\) back in. The leaf then contributes \(-\frac{1}{2} \frac{G_j^2}{Q_j + \lambda}\), so a larger fraction is better. The gain of a split is the fraction on the left, plus the one on the right, minus the one before the split, minus the price \(\gamma\) of one more leaf.

**Example:** squared error \(\frac{1}{2}(y - F)^2\), and three examples in a leaf that are 2, 4 and 3 too low. The slopes are −2, −4, −3, and each bend is 1. So \(G = -9\), \(Q = 3\), and with \(\lambda = 1\) the leaf says \(9 / 4 = 2.25\). Without the penalty it would be 3, the mean of the residuals. Compare ridge: \(\lambda\) sits in the denominator there, too.

##### XGBoost, number by number
Six examples with classes 0 and 1. At the start the score is 0 for everybody, so every probability is 0.5. Which split should the first tree use?
""" + plot("xgboost-by-hand") + r"""
- **Only four sums per split:** the slopes \(G\) and the bends \(Q\) on both sides. That is why XGBoost is fast: it moves one example at a time from the right side to the left and updates the sums.
- **The gain by hand,** for the split at 2.5: \(\frac{1}{2} \left( \frac{1^2}{0.5 + 1} + \frac{(-1)^2}{1 + 1} - \frac{0^2}{1.5 + 1} \right) = 0.58\).
- **\(\lambda\) tames small leaves.** The left leaf holds two examples, both of class 0. Without \(\lambda\) it would say −1 / 0.5 = −2. With \(\lambda = 1\) it says −0.67.

##### Knobs and cost
| Hyperparameter | Start with | What it does |
|---|---|---|
| `learning_rate` | 0.05–0.1 | size of each correction |
| `n_estimators` with `early_stopping_rounds` | 2,000 with 50 | stops by itself |
| `max_depth` | 4–8 | how many features work together |
| `min_child_weight` | 1–10 | smallest sum of bends \(Q\) in a leaf. For squared error, it is the number of examples |
| `reg_lambda`, `gamma` | 1, 0 | the \(\lambda\) and \(\gamma\) above |

Speed comes from bins, from adding up only four sums per split, and from working on all features in parallel.

#### Assumptions & Inductive Biases
The same as gradient boosting, plus one more: **a leaf with little evidence should stay close to 0**. That is what \(\lambda\) does.

- **It helps** when some groups are small, as they often are: rare products, new customers.
- **It breaks** in the same places: very little data, trends beyond the known range, and pictures or text.

#### Data Requirements & Preprocessing
- **Scaling:** not needed.
- **Missing values:** every split learns a default side for them. "Unknown" becomes a signal of its own.
- **Categories:** `enable_categorical=True`, or one-hot vectors if there are only a few.
- **Rare classes:** `scale_pos_weight` makes the rare class heavier. It spoils the probabilities, so do it only for a ranking.
- **What unlocks it:** the same features as in the last chapter: counts, averages and ratios over time.

#### Regularization & Complexity Control
Diabetes data, 100 trees of depth 3, learning rate 0.1. Only one knob moves at a time:

| Setting | Training RMSE | New data RMSE |
|---|---|---|
| \(\lambda = 0\) | 30.5 | 58.4 |
| \(\lambda = 1\) (default) | 32.2 | 58.2 |
| \(\lambda = 10\) | 35.8 | 57.4 |
| \(\lambda = 100\) | 43.8 | **56.4** |
| \(\lambda = 1\), \(\gamma = 10{,}000\) | 45.6 | 56.8 |
| \(\lambda = 1\), \(\gamma = 100{,}000\) | 58.1 | 61.2 |

- **On small, noisy data the defaults are too brave.** A 100 times stronger penalty is better here.
- **\(\gamma\) has the unit of the loss.** These squared errors are in the thousands, so \(\gamma\) must be, too. For log loss, values between 0 and 5 are common.

#### Evaluation, Diagnostics & Failure Modes
As for gradient boosting: draw both errors per tree, split by time, and keep a test set that early stopping never saw.

**A good order for tuning:** (1) fix the learning rate at 0.1 and let early stopping choose the number of trees. (2) Tune depth and `min_child_weight`. (3) Then the shares of rows and columns. (4) Then the penalties. (5) At the end, lower the learning rate.

| Failure | Why |
|---|---|
| Hundreds of settings tried, great validation score | the search itself overfitted the validation set |
| Another result on another machine | rows and columns are drawn at random: fix the seed and the version |
| New categories in production | never seen in training: they go to the default side. Watch how many there are |

#### Interpretability & Production Trade-offs
**Explaining it:** the SHAP values for trees are exact and fast, and built in (`pred_contribs=True`). The built-in importance has several versions ("gain", "weight", "cover") that contradict each other. Say which one you show.

**In practice:** the usual first choice for tables, with LightGBM and CatBoost. Set a learning rate of 0.05–0.1, let early stopping choose the number of trees, then tune depth and `min_child_weight`. Missing values need no filling.

| In production | |
|---|---|
| Training | the fastest way to a strong model for tables, also on a graphics card |
| Latency | well below a millisecond for one row, if the model is loaded |
| Drift | as for gradient boosting: retrain regularly, compare the old and the new model on the same recent data |
| Go simpler | if scikit-learn's histogram version is as good, you save one dependency |
| Go more complex | average it with a different kind of model. That is worth it in a competition, rarely at work |

```python
from xgboost import XGBClassifier

model = XGBClassifier(learning_rate=0.05, n_estimators=2000, max_depth=5, early_stopping_rounds=50)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
```
""")

compare(3, 'Side by side: both tasks', ['4', '5'], r"""
The same six models draw a curve through numbers and a border between classes.
""" + plot("compare-both") + r"""
The picture shows a single sample of points, and that can mislead. So here are the averages over 24 new samples, with fixed settings:

| | Regression: variance missed | Classification: wrong | How it learns | Too many trees | Main strength | Main weakness |
|---|---|---|---|---|---|---|
| k-NN | **24%** | **9.4%** | stores the rows | – | no training, easy to explain | slow answers, hurt by useless features |
| Decision tree | 28% | 12.2% | best question first | – | readable rules | jumpy, coarse steps |
| Random forest | **24%** | 10.6% | many trees side by side | harmless | works without tuning | large, slower answers |
| AdaBoost | 28% | 10.9% | heavier mistakes | mostly harmless | simple, few knobs | hurt by wrong labels |
| Gradient boosting | 25% | 11.1% | corrects what is left | overfits | any loss | needs tuning |
| XGBoost | 25% | 10.1% | the same, with the bend of the loss | overfits | fast, built-in penalties | many knobs |

**What the numbers show**
- **The single tree is last in both tasks,** although AdaBoost is hardly better in regression. Averaging or adding up trees nearly always helps.
- **k-NN wins here, and that is a home game.** There are only one or two features, and both are useful. With 50 mixed columns the picture turns around.
- **All others are close.** Which of them is first depends on the sample. Don't choose a model because of half a percent.

**How to choose**
- **A normal table with mixed columns:** a random forest first, because it needs no tuning. Then XGBoost or a histogram version of gradient boosting, if the last bit counts.
- **Someone must read the rules:** one small tree.
- **Few features, and near means similar:** k-NN.
""")

section("Clustering", """
There are **no labels**. The task is to find groups that belong together. The four methods disagree about what a group *is*: points around a center, a branch of a family tree, a crowded place, or a bell. So the first question is always: what does a group look like in my data?
""")

model(3, 'k-means', ['6'], {
    'cluster': 'A group of points that are close to each other.',
    'k-means': 'Finds k groups by moving k centers to the middle of their points.',
    'inertia': 'The total squared distance of all points to their center.',
    'silhouette': 'A score that says how much closer a point is to its own group than to the next one.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** clustering. Find groups in data without labels: kinds of customers, colors of a picture, similar texts.
- **Input:** scaled numbers, and the number of groups \(k\). **Output:** a group number for each row, and \(k\) centers.
- **What it can draw:** each point belongs to the nearest center, so the borders are straight, as in a mosaic. Groups with bends, rings or long tails are cut apart.

There are no labels, so there is no single right answer. The purpose decides.

#### Core Intuition & Geometry
**In one sentence:** everybody walks to the nearest fire, each fire moves to the middle of its people, and this goes on until nobody moves.

Put \(k\) flags on the map. Everyone walks to the nearest flag, each flag moves to the middle of its crowd, and so on until nobody changes.
""" + plot("k-means") + r"""

#### Objective Function (Loss / Scoring)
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

**What if you swap it?**

| Instead of squared distances | You get |
|---|---|
| plain distances to a real data point | k-medoids: outliers pull less, and the center is a real example |
| angles | spherical k-means: good for texts |
| sums of the differences | k-medians: the center is the median of each feature |

#### Training / Optimization Algorithm
**How we get the two steps.** \(J\) has two kinds of unknowns: who belongs where, and where the centers are. Both at once is too hard, but each one alone is easy.

- **Centers fixed:** each point adds its own distance to \(J\), so it simply picks the nearest center.
- **Groups fixed:** set the slope for each center to zero.

$$
\frac{\partial J}{\partial \mu_j} = -2 \sum_{x_i \in C_j} (x_i - \mu_j) = 0
\;\;\Rightarrow\;\;
\boxed{\mu_j = \frac{1}{\lvert C_j \rvert} \sum_{x_i \in C_j} x_i}
$$

Neither step can make \(J\) larger, and there are only so many ways to group the points. So the process must stop, though not always at the best grouping.

**Example:** a group with the points 1, 2 and 6. The mean is 3, and \(J = 4 + 1 + 9 = 14\). A center at 2 would give \(1 + 0 + 16 = 17\).

##### k-means, number by number
Six points in two clear groups. But both centers start in the *same* group. How do they find their way?
""" + plot("k-means-by-hand") + r"""
| Round | A | B | Inertia |
|---|---|---|---|
| 1 | (1, 1) | (2, 1) | 88.00 |
| 2 | (1, 2) | (4.5, 4) | 11.75 |
| 3 | (1.33, 1.67) | (5.33, 5) | 6.00 |

- **Far points pull hard.** In round 1, B wins the whole other group, because it is a little closer. Their mean drags B over there.
- **Then a point changes sides.** (2, 1) belonged to B in round 1. In round 2 it is closer to A.
- **It stops when nobody changes sides.** Here the result is good. With another start or other data it may stop too early.

##### Knobs, convergence and cost
One round costs \(n \cdot k\) distances for \(n\) points. Some ten rounds are usually enough, so it works for millions of rows. `MiniBatchKMeans` is faster still.

The start matters. We ran it 100 times on the wine data of [[Softmax regression]], each time from random centers. The best inertia is 1,278, a typical run gets 1,279, and the worst 1,617. So start several times (`n_init=10`) and keep the best. `k-means++`, the default, also places the first centers far apart from each other.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Round groups | compact clouds | long, bent or nested groups |
| Similar width | equally loose groups | one tight and one wide group: the wide one is cut |
| Similar size | balanced groups | a tiny group beside a huge one gets swallowed |
| Every point belongs somewhere | clean data | strange points drag a center away |

It always finds \(k\) groups, also in pure noise. Finding groups is no proof that there are any.

#### Data Requirements & Preprocessing
- **Scaling is a must.** The wine data contains three growers. With scaled features, k-means finds them nearly perfectly (agreement 0.90, where 1 is perfect and 0 is chance). Without scaling, one feature with large numbers decides, and the agreement falls to 0.37.
- **Outliers:** remove or cap them. One far point can get a center of its own.
- **Categories:** a mean of one-hot vectors is hard to understand. Use k-modes for them.
- **Missing values:** fill them first.
- **What unlocks it:** fewer and better features. Leave out what has nothing to do with your purpose, or it will shape the groups.

#### Regularization & Complexity Control
The knob is \(k\).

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

| Wine data, \(k\) | Inertia | Silhouette | Agreement with the growers |
|---|---|---|---|
| 2 | 1,659 | 0.27 | 0.39 |
| **3** | 1,278 | **0.28** | **0.90** |
| 4 | 1,181 | 0.25 | 0.71 |
| 5 | 1,110 | 0.20 | 0.60 |
| 7 | 996 | 0.14 | 0.42 |

Inertia falls for ever, so it can't choose. The silhouette finds the right 3, but only by a small margin.

#### Evaluation, Diagnostics & Failure Modes
Without labels, there are three ways to check:

1. **From the inside:** silhouette and inertia.
2. **By repeating:** cluster two halves of the data. Do the same groups appear?
3. **By use:** show five examples of each group to someone who knows the customers. Can they name the group? If not, it is useless, however good the silhouette is.

If you have labels for some rows, compare with the adjusted Rand index. That is the agreement used above.

| Failure | Why |
|---|---|
| Two curved groups split through the middle | not round. Try the next three chapters |
| Another result each time | bad start, or no real groups |
| One group with three members | outliers |

#### Interpretability & Production Trade-offs
**Explaining it:** show the center of each group in real units, next to the average of all: "orders 6 times a month, average 2". Give the groups names.

| In production | |
|---|---|
| Training | seconds to minutes, also for large data |
| Latency | \(k\) distances: tiny |
| Drift | customers move between groups. Keep the centers fixed for a while, so that reports stay comparable |
| Go simpler | groups made by hand, such as "new, active, asleep", are often enough |
| Go more complex | for odd shapes, soft borders or noise: the coming chapters |

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

Z = StandardScaler().fit_transform(X)
for k in range(2, 9):
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    print(k, round(silhouette_score(Z, labels), 3))
```
""")

model(3, 'Hierarchical clustering', ['6'], {
    'hierarchical clustering': 'Joins the two closest groups again and again, until everything is one group.',
    'dendrogram': 'A tree-shaped picture that shows which groups were joined, and at what distance.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** clustering, when you also want to see groups *inside* groups: families of products, types of a disease.
- **Input:** a table, or only a list of distances between all pairs. So it also works for things that are not numbers, if you can say how different two of them are.
- **Output:** a tree of merges. You cut it at a height of your choice and get any number of groups.
- **What it can draw:** depends on how you measure the distance between groups: from long chains to round clouds.

#### Core Intuition & Geometry
**In one sentence:** draw a family tree from the children up, and always join the two closest relatives.

Start with every point alone and keep joining the two closest groups, like a family tree drawn from the children up. Cut the tree at any height to get the clusters.
""" + plot("hierarchical-clustering") + r"""

#### Objective Function (Loss / Scoring)
There is no total goal, only a rule for the next merge: join the two groups with the smallest distance. The **linkage** says what "distance between two groups" means:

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

**What if you swap the linkage?** It changes everything. The wine data has 59, 71 and 48 bottles from three growers. We cut each tree into three groups:

| Linkage | Sizes of the groups | Agreement with the growers |
|---|---|---|
| single | 174, 3, 1 | 0.00 |
| average | 174, 3, 1 | 0.00 |
| complete | 69, 58, 51 | 0.58 |
| **Ward** | 64, 58, 56 | **0.79** |

Single linkage walks from neighbor to neighbor and ends up with one giant chain. Ward joins the pair that raises the inertia of k-means least.

#### Training / Optimization Algorithm
1. Every point is its own group. Compute all distances between pairs.
2. Join the closest two. Write down the height, which is their distance.
3. Compute the distances from the new group to all the others.
4. Repeat until one group is left: \(n - 1\) merges for \(n\) points.

It is **greedy**. A merge is never undone, so an early mistake stays. On the other hand there is no random start: the same data always gives the same tree.

The table of all pairs needs memory that grows with \(n^2\). For 10,000 points these are 50 million distances, and for a million points 500 billion. That is the end of the plain version.

#### Assumptions & Inductive Biases
It believes that **groups are nested**: small ones inside larger ones. That is true for species and for product catalogs, but not for everything. The tree always *looks* like an order, even if the data has none.

| Linkage | Likes | Breaks on |
|---|---|---|
| single | long, bent groups with gaps between them | a few noisy points that build a bridge |
| complete, Ward | compact, round groups | long groups, and very different sizes |

#### Data Requirements & Preprocessing
- **Scaling:** needed, as for everything made of distances.
- **The choice of the distance** matters more than anything else: angles for texts, share of differing answers for categories. Ward needs the ordinary straight-line distance.
- **Outliers** join last, high up in the tree. So you can see them, which is useful.
- **Missing values:** fill them, or use a distance that skips the gaps.
- **Too many rows?** First make 500 small groups with k-means, then build the tree from their centers.

#### Regularization & Complexity Control
The knob is the **height of the cut**: high up there are few, large groups, and further down many small ones. You turn it *after* the training, which no other method here allows. Cut where the brackets are longest: there, the next merge would join groups that are far apart. The silhouette helps to compare two cuts.

You can also forbid merges between points that aren't neighbors, on a map for example (`connectivity`). That keeps the groups in one piece and saves time.

#### Evaluation, Diagnostics & Failure Modes
- **Cophenetic correlation:** compare the original distance of each pair with the height at which the two were joined. Near 1 means that the tree tells the truth about the distances.
- **Repeat with 90% of the rows.** Do the large branches stay?
- **Try two linkages.** If the groups are real, both find them.

| Failure | Why |
|---|---|
| One giant group and some single points | single or average linkage with noisy data |
| Out of memory | \(n^2\) distances |
| Everything is drawn in the wrong order | the order from left to right means nothing. Only the height counts |

#### Interpretability & Production Trade-offs
**Explaining it:** the dendrogram is the explanation. People understand it at once, as long as it has fewer than about 50 ends.

| In production | |
|---|---|
| Training | fine for thousands of rows, not for millions |
| Latency | it can't place new points. Give them to the nearest group center, or train a classifier on the groups |
| Drift | must be built again, and the new tree may look different |
| Go simpler | k-means, if you know the number of groups |
| Go more complex | HDBSCAN builds a tree as well, but handles noise and large data |

```python
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

dendrogram(linkage(Z, method="ward"))                                   # look first
groups = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Z)
```
""")

model(3, 'DBSCAN', ['6'], {
    'DBSCAN': 'Finds groups of any shape as dense places, and calls the rest noise.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** clustering with groups of any shape, *and* finding points that belong nowhere. The classic use is places on a map.
- **Input:** points with a distance, a radius and a minimum crowd. You don't say how many groups there are.
- **Output:** a group number per point, or −1 for noise.
- **What it can draw:** any shape: snakes, rings, one group around another.

#### Core Intuition & Geometry
**In one sentence:** a secret spreads through a crowd at arm's length, and everybody who hears it is one group, while the man alone on the hill never does.

A rumour spreads through a crowd: whoever has enough people within arm's reach passes it on. A cluster is everyone who hears it. Loners never do; they are noise.
""" + plot("dbscan") + r"""
Core points spread the cluster, **border** points only receive it, all others are **noise**.

#### Objective Function (Loss / Scoring)
DBSCAN optimizes nothing. It has a *definition* of a group, and finds exactly the groups that fit it:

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

A group is everything you can reach by walking from core point to core point.

**What if you swap it?** k-means asks "which grouping has the smallest distances to the centers?" and always gets an answer. DBSCAN asks "where is it crowded?" The answer may be: nowhere.

#### Training / Optimization Algorithm
1. Take a point that nobody has visited. Count its neighbors within \(\varepsilon\).
2. Fewer than minPts? Call it noise for now.
3. Enough? Start a group. Add all neighbors. For each of them that is a core point, add its neighbors, too.
4. If the group stops growing, go back to step 1.

Each point is handled once, so there are no rounds and nothing to converge. With a search index the time grows with about \(n \log n\) for \(n\) points in few dimensions, otherwise with \(n^2\). The groups don't depend on the order of the points. Only border points between two groups may go to either.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Groups are crowded, and the space between them is empty | places, clear shapes | groups touch each other |
| **All groups are equally crowded** | one kind of data | a city and a village: no single \(\varepsilon\) fits both |
| Distance means something | 2 to about 10 features | many features, where all distances are alike |

#### Data Requirements & Preprocessing
- **Scaling:** needed, because one radius is used for all features. Best is a unit that means something, such as meters.
- **For places** use the distance on the globe (`metric="haversine"`), not degrees.
- **Outliers** are no problem. They are a result.
- **Copies** of a point count as a crowd. Remove them, or give one point a weight.
- **Many features:** reduce them first.

#### Regularization & Complexity Control
Two knobs. minPts says how much crowd is needed, and more makes it calmer. A common start is twice the number of features. The radius \(\varepsilon\) is the sensitive one. Here are 300 points in two half-moons, with minPts = 5:

| \(\varepsilon\) | Groups | Noise points | Agreement with the truth |
|---|---|---|---|
| 0.05 | 5 | 269 | 0.01 |
| 0.10 | 13 | 30 | 0.24 |
| 0.15 | 2 | 2 | 0.99 |
| **0.20** | **2** | 0 | **1.00** |
| 0.30 | 1 | 0 | 0.00 |

k-means gets 0.23 on the same points. But look at the table: from 0.10 to 0.15 the answer jumps from useless to perfect, and at 0.30 everything melts into one group.

**In practice:** no \(k\) needed and any shape works. To choose \(\varepsilon\), plot the sorted distance to the minPts-th neighbor and take the bend. If the clusters differ in density, use HDBSCAN.

#### Evaluation, Diagnostics & Failure Modes
**Don't use the silhouette here.** It prefers round groups, so it gives a perfect half-moon a bad grade. Better checks:

- **Share of noise.** Between 1% and 10% is often plausible. Half of the data is a warning.
- **Move \(\varepsilon\) by 10%.** If the groups change a lot, don't trust them.
- **Draw it,** if there are two or three features.

| Failure | Why |
|---|---|
| Everything is noise | \(\varepsilon\) too small, or not scaled |
| One giant group | \(\varepsilon\) too large, or a thin bridge between two groups |
| Good groups in the city, only noise in the country | different crowds: use HDBSCAN |

#### Interpretability & Production Trade-offs
**Explaining it** is simple: "at least 5 deliveries within 200 meters". Both knobs have a meaning that everyone understands. But a group has no center, so describe it by typical members.

| In production | |
|---|---|
| Training | fast in 2D with an index, slow and hungry for memory with many features |
| Latency | there is no `predict`. Give a new point to the group of the nearest core point within \(\varepsilon\) |
| Drift | more data makes everything more crowded, so \(\varepsilon\) must shrink. It gets old by growth alone |
| Go simpler | round groups: k-means |
| Go more complex | groups of different density: HDBSCAN, where you only choose the smallest group size |

```python
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

distances, _ = NearestNeighbors(n_neighbors=5).fit(Z).kneighbors(Z)
bend = sorted(distances[:, -1])                       # plot this, and take ε at the bend
groups = DBSCAN(eps=0.2, min_samples=5).fit_predict(Z)          # -1 is noise
```
""")

model(3, 'Gaussian mixture', ['6'], {
    'Gaussian mixture': 'Describes the data as several overlapping bell curves, so points can belong to more than one.',
    'EM': 'Expectation–maximization: guess who belongs where, refit, repeat.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** clustering with *shares* instead of hard groups, and **density estimation**: how likely is a point like this one?
- **Input:** scaled numbers and the number of bells \(K\). **Output:** for each point the share of each group, and its density. You can also draw new, made-up points from it.
- **What it can draw:** ellipses that may be stretched, tilted and overlapping. With enough bells, nearly any smooth density.

#### Core Intuition & Geometry
**In one sentence:** the data comes from several bell-shaped sources at once, and for each point you ask which source it probably came from.

k-means says "you belong to blue". A mixture says "80 % blue, 20 % orange" and lets clusters be stretched and tilted. Expectation–maximization (EM) alternates: guess who belongs where, refit the bells, repeat.
""" + plot("gaussian-mixture") + r"""

#### Objective Function (Loss / Scoring)
Make the likelihood of the data as large as possible, where the density is a weighted sum of bells:

$$
p(x) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)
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

**What if you swap it?** Make all bells round and equally wide, and let that width shrink toward zero. Then each point belongs completely to its nearest center: that is k-means. So k-means is the simple special case, and what you pay for the general one is many more parameters.

#### Training / Optimization Algorithm
Expectation–maximization takes turns between two steps.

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

| New symbol | Meaning |
|---|---|
| \(r_{ik}\) | responsibility: share of point \(i\) that belongs to bell \(k\) |
| \(n_k\) | number of points bell \(k\) owns, counted in shares |

**How we get there.** Maximum likelihood again: make \(\sum_i \log p(x_i)\) as large as possible. Take the slope for one center \(\mu_k\). The logarithm puts \(p(x_i)\) below the line, and the bell reproduces itself:

$$
\frac{\partial}{\partial \mu_k} \sum_{i=1}^{n} \log p(x_i)
= \sum_{i=1}^{n} \underbrace{\frac{\pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{p(x_i)}}_{r_{ik}} \Sigma_k^{-1} (x_i - \mu_k) = 0
$$

The responsibilities appear on their own; nobody had to invent them. Multiply by \(\Sigma_k\) and solve:

$$
\sum_{i=1}^{n} r_{ik} (x_i - \mu_k) = 0
\;\;\Rightarrow\;\;
\boxed{\mu_k = \frac{\sum_{i=1}^{n} r_{ik} x_i}{\sum_{i=1}^{n} r_{ik}}}
$$

- **\(\Sigma_k\):** the same steps as for \(\hat{\sigma}^2\) of a single bell ([[Linear regression]]), with the shares as weights.
- **\(\pi_k\):** the shares must add up to 1, so use a Lagrange multiplier as in [[Naive Bayes]]. The slopes \(n_k / \pi_k\) must all be equal, which gives \(\pi_k = n_k / n\).

**Why it needs rounds.** This looks like a closed-form solution, but \(r_{ik}\) itself depends on \(\mu_k\), \(\Sigma_k\) and \(\pi_k\). So hold the shares still, solve, compute new shares, and repeat. That is EM.

**Example:** the points 1, 2, 6 belong to a bell with shares 0.9, 0.8 and 0.1. Then \(n_k = 1.8\) and \(\mu_k = (0.9 + 1.6 + 0.6) / 1.8 = 1.72\). The far point hardly counts.

##### EM, number by number
Six values in two groups, and two bells that start too wide and in the wrong places. The same two steps as in k-means, but with shares.
""" + plot("em-by-hand") + r"""
- **E step:** at \(x = 3\), bell A is 0.09 high and bell B 0.06. So A gets 0.09 / (0.09 + 0.06), about 59% of this point (from the unrounded heights).
- **M step:** the new center of A is a mean in which each point counts with its share: 5.69 / 2.45 = 2.32.
- **A detour is normal.** A moves from 2.00 to 2.32 first, because it still owns a bit of the far points. As the shares become clear, it returns to 2.00, the mean of 1, 2 and 3.

##### Knobs, convergence and cost
The likelihood never falls, but it may stop at a poor solution. So start several times (`n_init=10`). The start usually comes from k-means. One round costs about \(n K p^2\) steps, for \(n\) points and \(p\) features.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Each group is a bell | measurements, natural variation | groups with bends or hard borders. It then uses several bells for one group |
| All points come from one of the bells | clean data | outliers: a bell is wasted on them |
| \(K\) is known | you have an idea | you hope that the data tells you |

#### Data Requirements & Preprocessing
- **Scaling:** full ellipses don't need it for the result, but the start and the numerical safety do.
- **Skewed features:** take logarithms first. Otherwise one long tail costs two bells.
- **Categories** don't fit a bell curve.
- **Missing values:** fill them.
- **Enough rows:** a full ellipse has \(p(p+1)/2\) numbers for its shape alone. With many features, reduce them first.

#### Regularization & Complexity Control
Two knobs: the number of bells \(K\), and what shape they may have (`covariance_type`). More of either always raises the likelihood. So use the BIC, which charges for every parameter. The lowest value wins:

$$
\text{BIC} = q \log n - 2 \log \hat{L}
$$

| Symbol | Meaning |
|---|---|
| \(\text{BIC}\) | Bayesian information criterion |
| \(q\) | number of parameters of the model |
| \(n\) | number of points |
| \(\hat{L}\) | likelihood of the data under the fitted model |

| Wine data, 13 features | \(K\) | Parameters | BIC | Agreement with the growers |
|---|---|---|---|---|
| Free ellipses (`full`) | **2** | 209 | **5,608** | 0.46 |
| Free ellipses | 3 | 314 | 5,806 | 0.88 |
| Ellipses along the axes (`diag`) | 3 | 80 | 5,543 | **0.92** |
| Ellipses along the axes | **4** | 107 | **5,476** | 0.68 |

- **Free ellipses are too expensive here.** 314 parameters for 178 bottles is more than one per bottle.
- **BIC isn't an oracle.** It prefers 4 bells, although there are 3 growers. It looks for a good description of the density, not for your idea of a group.

#### Evaluation, Diagnostics & Failure Modes
**Metric:** the average log-likelihood of *new* points, and the BIC. For groups, use the checks from the k-means chapter.

- **Look at the shares.** If most points have a share near 0.5, the bells lie on top of each other.
- **Draw made-up points** from the model and compare them with the real ones.

| Failure | Why |
|---|---|
| The likelihood shoots up without limit | a bell shrinks onto a single point. `reg_covar` keeps a minimum width |
| Another result each time | poor starts: raise `n_init` |
| Two bells for one group | the group isn't bell-shaped |

#### Interpretability & Production Trade-offs
**Explaining it:** each group has a center, a width and a share: "30% of the customers, about 6 orders a month, give or take 2". And you can say honestly: "60% this group, 40% that one".

| In production | |
|---|---|
| Training | slower than k-means, and more so with many features |
| Latency | one bell curve per group: small |
| Drift | the average density of new points is a good alarm. If it falls, the data has changed |
| Go simpler | k-means, if you only need hard groups |
| Go more complex | neural networks for density, if pictures or sound are involved |

```python
from sklearn.mixture import GaussianMixture

models = [GaussianMixture(k, covariance_type="diag", n_init=10, random_state=0).fit(Z) for k in range(1, 9)]
best = min(models, key=lambda m: m.bic(Z))
shares = best.predict_proba(Z)                   # one column per group
strange = best.score_samples(Z) < -25            # very low density: look at these (choose your own limit)
```
""")

compare(3, 'Side by side: clustering', ['6'], r"""
Three data sets with known groups. Each method is told only what it needs: the number of groups, or a radius. The agreement with the true groups is 1 if it is perfect and about 0 if it is chance.
""" + plot("compare-clustering") + r"""
| | k-means | Hierarchical, Ward | DBSCAN | Gaussian mixture |
|---|---|---|---|---|
| Round groups | **1.00** | **1.00** | 0.96 | **1.00** |
| Stretched groups | 0.39 | 0.38 | 0.70 | **1.00** |
| Two moons | 0.38 | 0.51 | **1.00** | 0.48 |
| A group is | points around a center | a branch of a tree | a crowded place | a bell |
| You choose | number of groups | where to cut, afterwards | radius, minimum crowd | number of bells, their shape |
| Strange points | pull a center away | join last | **are called noise** | widen a bell |
| Soft shares | no | no | no | **yes** |
| New points | yes | no | no | yes |
| Rows | millions | thousands | many, with an index | some 100,000 |

**What the numbers show**
- **No method wins everywhere.** Each is perfect where its own idea of a group is right.
- **On round groups nearly everything works.** So a success there says little.
- **DBSCAN called 44 of 210 stretched points noise.** Their groups get thin at the ends.

**How to choose**
- **Large data, no idea yet:** k-means, as a first look.
- **Odd shapes, places on a map, unknown number of groups:** DBSCAN.
- **Groups that overlap, or have different widths:** a Gaussian mixture.
- **You want to see groups inside groups:** hierarchical clustering.
""")

section("Anomaly detection", """
Again no labels, but now you look for the few points that **don't** belong: fraud, broken sensors, typing mistakes. One model was made for this task. Two others that you already know can do it as well, and the comparison shows when they are better.
""")

model(3, 'Isolation forest', ['6'], {
    'anomaly': "An example that doesn't look like the others.",
    'isolation forest': 'Finds anomalies by how few random cuts it takes to separate them.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** finding anomalies without labels: odd payments, broken sensors, typing mistakes.
- **Input:** a table of numbers. **Output:** a score for how strange each row is. *You* set the threshold.
- **What it can draw:** a landscape of strangeness made of boxes, high where the data is thin.

#### Core Intuition & Geometry
**In one sentence:** cut the map at random, and the one who stands apart is alone after a few cuts.

Cut the map at random. Someone standing apart is alone after a few cuts; someone in a crowd needs many. The number of cuts *is* the anomaly score.
""" + plot("isolation-forest") + r"""
Other methods describe what is normal and then look for the rest. This one goes straight for the strange points.

#### Objective Function (Loss / Scoring)
Nothing is optimized: the cuts are random. Only the score has a formula:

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

**What if you swap it?** The distance to the nearest neighbors also finds lonely points, but it needs scaling, and becomes slow and vague with many features. The density of a Gaussian mixture works if the normal data is bell-shaped.

#### Training / Optimization Algorithm
1. Draw 256 rows at random.
2. Choose a random feature, and a random position between its smallest and largest value. Cut there.
3. Repeat in both parts, until every point is alone or the tree is 8 levels deep.
4. Do this for 100 trees, and average the number of cuts for each point.

Small draws are not only faster, they work *better*: with fewer points, a group of anomalies can't hide behind its own members. Time grows with the number of trees, not with the size of the data. Only scoring has to touch all the rows.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Anomalies are **few** | fraud, defects | a third of the data is "strange" |
| Anomalies are **different** in single features | extreme values | each value is normal, only the combination is odd |
| Cuts along the axes are enough | tables | slanted patterns: some empty corners look too normal |

#### Data Requirements & Preprocessing
- **Scaling:** not needed.
- **Categories:** plain numbers are fine for a few. Many one-hot columns hide the interesting ones.
- **Missing values:** scikit-learn's version accepts them.
- **Useless features do harm.** Cuts are chosen at random, so every useless column wastes cuts.
- **What unlocks it:** compare each row with *its own* normal: "amount divided by the usual amount of this customer". Combinations that are odd become single values that are large.

#### Regularization & Complexity Control
There is little to tune. We mixed 18 malignant tumors among 357 harmless ones (4.8%), without telling the model, and repeated this 10 times:

| Trees | AUC | Average precision (chance: 0.05) |
|---|---|---|
| 1 | 0.82 | 0.29 |
| 10 | 0.93 | 0.56 |
| **100** (default) | **0.96** | **0.61** |
| 300 | 0.95 | 0.60 |

More trees only make the score steadier. More rows per tree (`max_samples`) help if normal data has many small groups.

**In practice:** fast, needs no scaling and no labels. `contamination` is only the threshold: the share you are willing to look at. scikit-learn returns the score with the sign reversed, so lower is stranger.

#### Evaluation, Diagnostics & Failure Modes
Without labels you can't compute precision. So let people check the 50 strangest rows. The share of real problems is your precision, and their answers are your first labels. With some labels, use average precision, not accuracy.

- **Plant some** made-up anomalies and see whether they are found.
- **Compare days:** the share of alarms should be about the same each day.

| Failure | Why |
|---|---|
| Many alarms for rare but harmless rows | strange doesn't mean bad. The largest customer is always strange |
| Always the same share of alarms | `contamination` is set, so the model must find that many |
| Misses a wave of fraud | many equal cases are a crowd, not an anomaly |

#### Interpretability & Production Trade-offs
**Explaining it:** the score alone convinces nobody. Show the SHAP values, or simply the features in which the row is farthest from the usual.

| In production | |
|---|---|
| Training | seconds |
| Latency | about 100 short paths: small |
| Drift | "normal" changes. Train again on recent data, but without the confirmed fraud |
| Go simpler | one limit per feature: "more than 5 times the usual" |
| Go more complex | as soon as you have a few hundred labels, train a classifier. It nearly always wins |

```python
from sklearn.ensemble import IsolationForest

forest = IsolationForest(n_estimators=100, random_state=0).fit(X)
strange = (-forest.score_samples(X)).argsort()[::-1][:50]          # the 50 strangest rows, to check by hand
```
""")

compare(3, 'Side by side: anomaly detection', ['6'], r"""
190 ordinary points and 10 strange ones. First the strange ones lie far outside. Then they sit in the empty middle of a ring. Two old friends join the isolation forest: the distance to the nearest neighbors, as in [[k-nearest neighbors (k-NN)]], and the density of a [[Gaussian mixture]].
""" + plot("compare-anomalies") + r"""
| | Isolation forest | Distance to 10 neighbors | Gaussian mixture |
|---|---|---|---|
| Around one crowd: average precision | **1.00** | **1.00** | **1.00** |
| In the hole of a ring: average precision | 0.14 | **1.00** | 0.64 |
| Found in the hole, of 10 | 0 | **10** | 5 |
| "Strange" means | few cuts to be alone | far from the neighbors | low density |
| Needs scaling | no | yes | better with it |
| Many rows | **fast** | slow without an index | fine |
| Many features | copes | distances lose their meaning | too many parameters |

**What the numbers show**
- **Far outside is easy.** Every method finds these.
- **The hole is a blind spot of the isolation forest.** It cuts along one feature at a time. In the middle of the ring, each single value is quite normal, and only the *pair* is strange.
- **The mixture needs the right number of bells.** With 8 it follows the ring roughly.

**How to choose**
- **A large table, first try:** isolation forest. It is fast and needs no scaling.
- **Few, scaled features and odd shapes:** distance to the neighbors.
- **Ordinary data that looks like bells:** a Gaussian mixture. It also tells you *how* unlikely a point is.
- **As soon as you have labels:** a classifier. It beats all three.
""")

section("Dimensionality reduction", """
Too many columns to look at, or to compute with? These methods describe each row with **fewer numbers**. Something always gets lost. The two methods choose differently what they protect.
""")

model(4, 'Principal component analysis (PCA)', ['7'], {
    'principal component analysis': 'Finds the directions in which the data spreads most (PCA).',
    'principal component': 'One of these directions.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** fewer features with as little loss as possible: to compress, to remove noise, to draw data in 2D.
- **Input:** a table of numbers, no labels. **Output:** a few new columns, sorted by importance, and a way back to the old ones.
- **What it can draw:** only flat shadows. Each new feature is a weighted sum of the old ones. A rolled-up sheet stays rolled up.

#### Core Intuition & Geometry
**In one sentence:** you may paint a mammoth from only one side, so choose the side that shows the most.

You may take one photo of a cloud of points. PCA finds the angle that shows the most. The widest shadow and the shortest way from the points to the line turn out to be the *same* angle.
""" + plot("pca") + r"""
In other words, PCA turns the coordinate system until the first axis runs along the longest side of the cloud. The second one stands at a right angle to it, and so on. Then you drop the last axes.

#### Objective Function (Loss / Scoring)
Two goals that turn out to be the same: **keep the most variance**, or **lose the least in the reconstruction** (squared error). For each point, the distance from the middle is fixed. What isn't in the shadow is in the error.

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

**What if you swap it?** Use the absolute error, and outliers lose their power (robust PCA). Ask for new features with many zeros, and they become easier to name (sparse PCA). Use the *labels* as well, and you get the discriminant analysis of [[Linear discriminant analysis (LDA)]].

#### Training / Optimization Algorithm
**How we get there: why eigenvectors?** The shadow of point \(i\) on a direction \(v\) is \(v^\top (x_i - \bar{x})\). The shadows have mean 0, so their variance is the mean of their squares:

$$
\frac{1}{n} \sum_{i=1}^{n} \left( v^\top (x_i - \bar{x}) \right)^2
= v^\top \left[ \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})(x_i - \bar{x})^\top \right] v
= v^\top \Sigma v
$$

We want it as large as possible. A longer \(v\) would always win, so the rule is: length 1, \(v^\top v = 1\). With a Lagrange multiplier \(\lambda\):

$$
\frac{\partial}{\partial v} \left[ v^\top \Sigma v - \lambda (v^\top v - 1) \right] = 2 \Sigma v - 2 \lambda v = 0
\;\;\Rightarrow\;\;
\boxed{\Sigma v = \lambda v}
$$

So the best \(v\) is a direction that \(\Sigma\) only stretches and doesn't turn. Which one? Multiply by \(v^\top\) from the left: \(v^\top \Sigma v = \lambda\). The multiplier **is** the variance, so take the largest \(\lambda\). The next component is the best direction at a right angle to the first.

**Example:** two features, both with variance 3, and 1 beside the diagonal of \(\Sigma\) (their covariance).

| Direction (before scaling to length 1) | \(\Sigma v\) | \(\lambda\) | Share of the variance |
|---|---|---|---|
| (1, 1) | (4, 4) | 4 | 67% |
| (1, −1) | (2, −2) | 2 | 33% |

##### PCA, number by number
Four points and a line that starts along the first feature. How does a computer find the widest direction? One way is surprisingly simple: multiply by \(\Sigma\) again and again.
""" + plot("pca-by-hand") + r"""
- **Shadow** is \(v^\top x\), and the mean of the squared shadows is the variance along \(v\). It starts at 3 and ends at 4.
- **Why multiplying helps:** \(\Sigma\) stretches the wide direction by 4 and the narrow one by 2. So with every round, the wide part grows twice as much as the narrow one, until nothing else is left. This is called **power iteration**.
- **At the end \(\Sigma v = 4 v\).** The direction no longer turns, so \(v\) is an eigenvector, and 4 is its eigenvalue: the variance.

##### SVD and reconstruction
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

**How it fits with PCA.** Put \(X = U S V^\top\) into the covariance matrix \(\Sigma\) of PCA. The columns of \(U\) have length 1 and stand at right angles, so \(U^\top U\) is the identity matrix and drops out:

$$
\Sigma = \frac{1}{n} X^\top X = \frac{1}{n} V S U^\top U S V^\top = V \, \frac{S^2}{n} \, V^\top
\;\;\Rightarrow\;\;
\boxed{\Sigma v_j = \frac{s_j^2}{n} v_j}
$$

Here \(v_j\) is column \(j\) of \(V\) and \(n\) the number of rows. So the patterns are the eigenvectors, and \(s_j^2 / n\) are the variances. Programs use the SVD, because it never has to build \(X^\top X\) and so loses fewer digits.

##### Cost
A full solution needs about \(n p^2\) steps, for \(n\) rows and \(p\) features. For a few components of a large table there is a fast random version (`svd_solver="randomized"`). There is no wrong valley, and apart from the signs of the directions the result is always the same.

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Large spread = important | features that move together | the small direction separates the classes |
| Straight directions are enough | sensors, pixels, survey answers | bent shapes |
| Mean and covariance say it all | bell-shaped data | outliers: one can turn the first axis |

#### Data Requirements & Preprocessing
- **Center always.** Libraries do it for you.
- **Scale when the units differ.** In the wine data, one feature has values around 750, the next largest around 100, and most are below 10. Without scaling, the first component alone holds 99.8% of the variance: it *is* that one feature. With scaling, it holds 36%.
- **Don't scale** when all features have the same unit, such as pixels. Empty pixels would be blown up to the same size as the others.
- **Missing values:** fill them. **Outliers:** check them first.
- **Categories:** use correspondence analysis instead.

#### Regularization & Complexity Control
The knob is the number of components \(k\). PCA is also a regularization *for the next model*, because it leaves the noise out. Here are 1,797 pictures of digits with 64 pixels, then logistic regression on \(k\) components:

| \(k\) | Variance kept | Accuracy on new pictures |
|---|---|---|
| 2 | 28.5% | 60.5% |
| 10 | 73.8% | 92.8% |
| 20 | 89.4% | 95.7% |
| **30** | 95.9% | 95.8% |
| 64 (all) | 100% | 95.7% |

From 20 on, the next model doesn't care. Less than a third of the numbers does the same job.

**In practice:** `PCA(n_components=0.95)` keeps as many components as 95 % of the variance needs. For sparse text counts use `TruncatedSVD`, which does not center; on TF-IDF this is latent semantic analysis.

#### Evaluation, Diagnostics & Failure Modes
**Judge it by the next step:** is the model after it as good, or faster? If there is no next step, look at the reconstruction error on new rows.

- **Scree plot:** the variance of each component, from large to small. A sharp bend is a natural place to stop.
- **Loadings:** which old features have the largest weights in a component?

| Failure | Why |
|---|---|
| The classifier gets much worse, although 95% of the variance was kept | the difference between the classes was in the other 5%. PCA never saw the labels |
| The first component is just one column | not scaled |
| Too good to be true | PCA was fitted on all rows, before the split |

#### Interpretability & Production Trade-offs
**Explaining it:** hard. "0.4 × income − 0.3 × age + …" is not something you can tell a customer. The sign of a component has no meaning, and may flip after retraining.

| In production | |
|---|---|
| Training | one matrix step, fast |
| Latency | one small multiplication. The next model becomes faster in return |
| Drift | the reconstruction error of new rows is a good alarm. If it rises, the old directions don't fit any more |
| Go simpler | drop features that are copies. The rest keeps its names |
| Go more complex | bent shapes: the next chapter for pictures, neural networks for features |

```python
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), PCA(n_components=0.95), LogisticRegression())      # fitted per fold
```
""")

model(4, 't-SNE', ['7'], {
    't-SNE': 'Draws points with many features on a flat map so that neighbors stay neighbors.',
    'KL divergence': 'A number for how different two probability distributions are. 0 means equal.',
    'perplexity': 'About how many neighbors each point should care about in t-SNE.',
    'UMAP': 'A faster relative of t-SNE that can also place new points.',
}, r"""
#### Problem Framing & Hypothesis Space
- **Task:** a picture. Put points with many features on a flat map so that neighbors stay neighbors.
- **Input:** numbers or distances, up to some ten thousand rows. **Output:** two coordinates per point, and nothing else: no rule for new points.
- **What it can draw:** anything, because each point is moved freely. The map has no axes with a meaning.

#### Core Intuition & Geometry
**In one sentence:** tie everybody to their friends with rubber bands, and let them run until the bands are at rest.

Tie each point to its neighbors with rubber bands, drop everything on a table and let go. Neighbors pull together, strangers push apart, and islands appear.
""" + plot("t-sne") + r"""

#### Objective Function (Loss / Scoring)
Turn distances into probabilities of being neighbors, once in the original space (\(p\)) and once on the map (\(q\)). Then make the two as similar as possible:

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

**Read the formula of KL.** If two points are close in reality (large \(p_{ij}\)) but far apart on the map (small \(q_{ij}\)), it costs a lot. The other way around costs little. So neighbors are protected, and large distances are not.

**What if you swap it?** Use a bell curve on the map as well (the older SNE), and everything is crushed into the middle. A flat map simply has less room than 64 dimensions. The heavy tail of \(q\) gives the groups space.

#### Training / Optimization Algorithm
There is no formula for the map. It is gradient descent on the positions \(y_i\) of the points:

1. Find the nearest neighbors, and choose each \(\sigma_i\) so that the perplexity fits.
2. Start with a small map: the first two components of a PCA (the default), or random positions.
3. **Exaggerate** for the first 250 steps: multiply all \(p_{ij}\) by 12, so that groups pull together early.
4. Continue with the true values, 1,000 steps in total.

The loss has many valleys, so another start gives another map. The simple version compares all pairs, \(n^2\) for \(n\) points. The usual one groups far points together and needs about \(n \log n\).

#### Assumptions & Inductive Biases
| It assumes | Helps when | Breaks when |
|---|---|---|
| Only the neighborhood matters | clear groups, bent shapes | you want to compare distances between groups |
| Every point has about equally many neighbors | — | dense and loose groups: both are drawn alike |
| Two dimensions are enough | a few groups | a smooth, connected shape gets torn apart |

Even pure noise forms small islands at a low perplexity. Its belief in groups is that strong.

#### Data Requirements & Preprocessing
- **Scaling:** yes, it is made of distances.
- **First compress with PCA** to 30 or 50 components. That removes noise and saves time.
- **Remove copies,** which build tiny tight islands.
- **More than some ten thousand rows:** take a random part, or UMAP.
- **Missing values:** fill them.

#### Regularization & Complexity Control
The knob is the **perplexity**: small looks at the nearest few, large looks at the overall shape. The check here is *trustworthiness*: are the 10 neighbors on the map really neighbors? 1 is perfect. The data: 1,000 pictures of digits.

| Perplexity | Trustworthiness |
|---|---|
| 2 | 0.980 |
| 5 | 0.990 |
| **30** (default) | **0.993** |
| 100 | 0.988 |
| 300 | 0.984 |

All of these are good, so between 5 and 50 the choice hardly matters for the neighbors. It changes the *look* of the picture a lot, though. The value must be smaller than the number of points. And don't compare the final KL of different perplexities: it nearly always falls when the perplexity rises.

#### Evaluation, Diagnostics & Failure Modes
| Do not read | Because |
|---|---|
| The size of an island | Dense and loose groups are drawn alike |
| The distance between islands | Mostly neighborhoods are kept, not global distances |
| One picture only | Try perplexities from 5 to 50 and several seeds |

- **Color the map** with something you know, such as the class or the source of the data. If the islands are the days of the measurement, you found a problem in the data, not a new kind of customer.
- **Go back to the data:** check a suspected group in the original features, with a real clustering method.

| Failure | Why |
|---|---|
| A round ball without structure | stopped too early, or perplexity too large |
| Strings and tiny clumps | perplexity too small |
| "The groups A and B are closest" | a conclusion that the map doesn't support |

#### Interpretability & Production Trade-offs
**In practice:** for looking, not as input for a model: it cannot place new points. UMAP is faster, can place new points, and needs the same caution.

| | PCA | t-SNE | UMAP |
|---|---|---|---|
| Kind | Linear | Nonlinear | Nonlinear |
| Keeps | Global variance | Neighborhoods | Neighborhoods, some global shape |
| New points | Yes | No | Yes |
| Same result every time | Yes | Depends on the seed | Depends on the seed |
| Use for | Compression, noise, features | Pictures | Pictures, sometimes features |

| In production | |
|---|---|
| Training | seconds for 1,000 points, minutes for 50,000 |
| Latency | none: there is no prediction |
| Drift | each new run is a new map. Don't put it into a weekly report |
| Go simpler | always look at a PCA first. Its axes mean something |
| Go more complex | UMAP for large data, or if new points must be placed |

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

Z = PCA(n_components=0.95).fit_transform(X_scaled)              # first compress
picture = TSNE(perplexity=30, random_state=0).fit_transform(Z)  # then draw
```
""")

compare(4, 'Side by side: fewer dimensions', ['7'], r"""
360 handwritten digits, 64 pixels each, drawn with two numbers. Two questions show the difference. *Near:* how many of the 10 true neighbors are still neighbors on the map? *Far:* are the pairs still in the right order from close to distant?
""" + plot("compare-reduction") + r"""
| | PCA | t-SNE |
|---|---|---|
| Near: true neighbors kept | 30% | **70%** |
| Far: order of the distances (1 = perfect) | **0.70** | 0.57 |
| Keeps | the widest directions | the neighborhoods |
| New rows | **yes, one multiplication** | no |
| Same result each time | **yes** | depends on start and seed |
| Way back to the original | **yes, nearly** | no |
| Axes mean something | a mix of features | nothing |
| Time | **well below a second** | seconds to minutes |
| Knob | number of components | perplexity |

**What the numbers show**
- **Each one wins its own game.** t-SNE protects friends and sacrifices the large distances. PCA does the opposite.
- **With more components PCA gets better at both.** t-SNE is made for two or three.

**How to choose**
- **As a step before another model:** PCA. Never t-SNE.
- **To look for groups in a picture:** PCA first, because it is honest about distances. Then t-SNE, to see groups that overlap in PCA.
- **They work together:** compress with PCA to about 30 components, then draw with t-SNE.
""")

section("All models together", """
The whole notebook in one chapter: which model to try first, what each one needs, and how to talk about the choice in an interview.
""")

ch(4, 'Choosing a model', ['2', '5'], {}, r"""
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

If you have no labels, this decides:

| Situation | Choose |
|---|---|
| Large data, round groups | k-means |
| Odd shapes, noise, unknown number of groups | DBSCAN |
| Overlapping or stretched groups | Gaussian mixture |
| Small data, want to see the hierarchy | hierarchical clustering |
| Looking for strange points, not groups | isolation forest |

#### The same data, every model
Accuracy on the breast cancer data and RMSE on the diabetes data, always on new rows. These are the numbers from the chapters, side by side.

| Breast cancer | Accuracy | | Diabetes | RMSE |
|---|---|---|---|---|
| **Logistic regression** | **97.5%** | | **Lasso, 65 features** | **54.6** |
| SVM, RBF kernel | 97.3% | | Linear regression, 10 features | 54.9 |
| AdaBoost, 200 stumps | 97.0% | | Ridge, 65 features | 56.0 |
| k-NN, \(k = 5\) | 96.7% | | XGBoost, strong penalty | 56.4 |
| XGBoost | 96.4% | | Gradient boosting | 57.0 |
| Perceptron | 96.2% | | Random forest | 57.8 |
| Random forest | 96.0% | | Decision tree, depth 2 | 62.8 |
| LDA | 95.4% | | Always the mean | 77.0 |
| Naive Bayes | 93.8% | | | |
| Decision tree, depth 5 | 92.9% | | | |
| Always "harmless" | 62.7% | | | |

- **The simple linear models win both.** These are small tables with nearly straight effects. With 100,000 rows and mixed columns, boosting usually wins.
- **Most gaps are small.** The accuracy moves by about 1.5 points from fold to fold, so the order of the first few is partly chance.
- **The gap to the baseline is large.** Nearly any reasonable model does most of the work. The features and an honest test matter more than the choice.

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

#### Where all the formulas come from
Nearly every method in this notebook follows one recipe: **write down what "good" means, take the slope, set it to zero, solve.** If you can't solve it, walk downhill or take turns.

| Method | What is made small or large | How it is solved | Result |
|---|---|---|---|
| Linear regression | squared error, small | slope = 0 | \((X^\top X)^{-1} X^\top y\) |
| Ridge | squared error + squared weights | slope = 0 | \((X^\top X + \lambda I)^{-1} X^\top y\) |
| Lasso | squared error + sizes of the weights | slope = 0, one weight at a time | subtract \(\lambda / 2\), stop at 0 |
| Bell curve | likelihood, large | slope = 0 | mean and variance of the data |
| Logistic, softmax | log loss, small | no formula: gradient descent | slope = (prediction − truth) · feature |
| Naive Bayes | likelihood, large; shares add up to 1 | Lagrange multiplier | counting |
| Linear discriminant analysis | distance / width, large | slope = 0 | \(S_W^{-1} (m_1 - m_0)\) |
| Support vector machine | length of \(\beta\), small; nobody on the street | one multiplier per point, solver | \(\sum_i a_i y_i x_i\) |
| Tree leaf | squared error or log loss, small | slope = 0 | mean, or class shares |
| AdaBoost | exponential loss, small | slope = 0 | \(\frac{1}{2} \ln \frac{1 - \varepsilon}{\varepsilon}\) |
| Gradient boosting | any smooth loss | gradient descent on predictions | trees fitted to the residuals |
| XGBoost leaf | parabola + penalty, small | slope = 0 | \(-G / (Q + \lambda)\) |
| k-means | squared distances, small | take turns | nearest center, then the mean |
| Gaussian mixture | likelihood, large | take turns (EM) | weighted means |
| Principal component analysis | variance, large; length 1 | Lagrange multiplier | eigenvectors of \(\Sigma\) |

The letters mean the same as in the chapter of each method. Some methods are missing on purpose. Nearest neighbors and DBSCAN optimize nothing: they only look things up. An isolation forest cuts at random. Bagging and random forests average many trees. t-SNE has no formula for its map: it walks downhill, like logistic regression.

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
Start here if you've never studied machine learning, or learned it long ago. It covers the classic methods that still run most of the world's predictions: prices, fraud, spam, customer groups.

The notebook has **sections for the tasks, and in them one chapter for each method**. Click a chapter to open it. The first two sections hold the ideas that all methods need. After that you can read from top to bottom, or jump to a task. Each of these sections ends with its methods side by side on the same data. New words are explained in a box at the top of the chapter where they first appear, and never used before that.

Every picture is computed by really running the method on data, so the numbers you see are real results. Every formula is followed by a table that explains each symbol in it.
""",
    "everyday": ["inductive bias", "feature", "label", "gradient", "bias", "variance", "residual", "perceptron", "kernel", "cluster"],  # ordinary words elsewhere
    "sections": book.sections,
    "chapters": book.chapters,
}
