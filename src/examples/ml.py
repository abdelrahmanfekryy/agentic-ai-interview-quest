EXAMPLES = {
"picks the 20 best of 5,000 features": r"""
**Wrong and right**, side by side:

```python
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

# ✗ the selection has already seen every validation row
X20 = SelectKBest(k=20).fit_transform(X, y)
cross_val_score(LogisticRegression(), X20, y, cv=5)

# ✓ the selection is repeated inside every fold
cross_val_score(make_pipeline(SelectKBest(k=20), LogisticRegression()), X, y, cv=5)
```

Quick test for your own code: shuffle the labels and run it again. If the score stays clearly above chance, something leaks.
""",

"Match each symptom to its most likely cause": r"""
Three models for house prices, error in thousands:

| Model | Training error | Validation error | Diagnosis |
|---|---|---|---|
| straight line | 82 | 85 | too simple |
| boosted trees, limited depth | 31 | 38 | good |
| tree without a limit | 0 | 61 | memorized |

The gap in the last row (61 − 0) is the sign of variance. The high *first* number of the first row is the sign of bias.
""",

"statement about training": r"""
**Folds for a time series** with 5 months of data:

| Round | Train on | Validate on |
|---|---|---|
| 1 | Jan | Feb |
| 2 | Jan–Feb | Mar |
| 3 | Jan–Mar | Apr |
| 4 | Jan–Apr | May |

```python
from sklearn.model_selection import TimeSeriesSplit
cross_val_score(model, X, y, cv=TimeSeriesSplit(n_splits=4))
```
""",

"bias–variance trade-off to a product manager": r"""
**One small experiment that shows it:** 20 noisy points from a wave, fitted 60 times on fresh samples.

| Polynomial | bias² | variance | sum |
|---|---|---|---|
| degree 1 | 0.50 | 0.01 | 0.51 |
| degree 5 | 0.00 | 0.03 | **0.03** |
| degree 14 | 0.00 | 0.31 | 0.31 |

The line is stable but wrong. Degree 14 is right on average, but any single fit is far off. (These are the numbers from the picture in the notebook.)
""",

"uses only a few of 300 features": r"""
```python
from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), LassoCV(cv=5)).fit(X, y)
kept = X.columns[model[-1].coef_ != 0]
print(len(kept), "of", X.shape[1], "features kept")
```

**By hand, with one scaled feature:** if the best weight without a penalty is 0.3, a lasso penalty that subtracts 0.5 gives exactly **0** (it can't go below). A ridge penalty that divides by 1.5 gives **0.2**: smaller, but still there.
""",

"missed payments last year": r"""
Start with a customer whose risk is 20%:

| Missed payments | Odds | Probability |
|---|---|---|
| 0 | 0.25 | 20% |
| 1 | 0.25 × 2.01 = 0.50 | 33% |
| 2 | 0.50 × 2.01 = 1.01 | 50% |
| 3 | 1.01 × 2.01 = 2.04 | 67% |

The odds grow by the same **factor** each time. The probability grows by 13, 17 and 17 points.
""",

"almost copies of each other": r"""
The same data, trained on two random halves. The feature "size in m²" exists twice, once rounded:

| | weight of size | weight of rounded size | prediction for 100 m² |
|---|---|---|---|
| half A | 9.1 | −6.0 | 310 |
| half B | −2.2 | 5.3 | 310 |
| ridge, half A | 1.6 | 1.5 | 310 |

(Example numbers.) The predictions agree, the weights don't. If somebody asks "how much is one more square meter worth?", only the **sum** of the two weights (about 3.1) is meaningful.
""",

"trained with log loss instead of squared error": r"""
The true answer is **yes** (1). What does each loss say?

| Model says | Squared error | Log loss |
|---|---|---|
| 90% | 0.01 | 0.11 |
| 50% | 0.25 | 0.69 |
| 10% | 0.81 | 2.30 |
| 0.1% | 0.998 | **6.91** |

From 10% to 0.1%, the squared error hardly changes, while the log loss triples. A very confident mistake must hurt.
""",

"team drowns in false alarms": r"""
Per 10,000 payments, 50 are fraud. The model finds 85% of them and raises an alarm for 13% of the normal ones:

- real alarms: \(50\times0.85\approx43\)
- false alarms: \(9{,}950\times0.13\approx1{,}294\)
- precision: \(43/(43+1{,}294)\approx3\%\)

With a stricter threshold that finds 50% of the fraud and wrongly flags 0.5% of normal payments: 25 real and 50 false alarms. Precision is now 33%, and the team can handle 75 cases.
""",

"90% likely to leave": r"""
**Check it with a table**, on data the model wasn't trained on:

| Model says | Customers | Really left |
|---|---|---|
| 0–20% | 4,000 | 12% |
| 40–60% | 900 | 48% |
| 80–100% | 500 | **60%** |

```python
from sklearn.calibration import CalibratedClassifierCV
calibrated = CalibratedClassifierCV(model, method="isotonic", cv=5).fit(X_train, y_train)
```

Use `method="sigmoid"` when you have fewer than about 1,000 examples.
""",

"situation to the metric that fits": r"""
Five predictions with these misses: 1, 1, 1, 1 and **16**.

- MAE \(=(1+1+1+1+16)/5=4\)
- RMSE \(=\sqrt{(1+1+1+1+256)/5}=\sqrt{52}\approx7.2\)

Is the 16 a typing error in the data? Then MAE is fairer. Is it the day of the blackout? Then RMSE is right to be alarmed.
""",

"behaves as if age didn't exist": r"""
Who is more similar to Mona (30 years, income 50,000)?

| | Age | Income | Raw distance | Scaled distance |
|---|---|---|---|---|
| Omar | 31 | 52,000 | 2,000 | **0.10** |
| Laila | 75 | 50,500 | **502** | 3.0 |

(Scaled with a standard deviation of 15 years and 25,000.) Without scaling, a 75-year-old counts as the closest match, because 45 years are nothing next to 500 units of money.
""",

"statements about a support vector machine": r"""
**What C and gamma do to an RBF kernel:**

| C | gamma | Border |
|---|---|---|
| 0.1 | 0.01 | almost straight, relaxed |
| 1 | 0.1 | gently curved |
| 100 | 10 | small islands around single points: overfitting |

```python
from sklearn.model_selection import GridSearchCV
grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1]}
GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=5).fit(X, y)
```

After training, `len(model.support_)` tells you how many points hold the border. If it's nearly all of them, the model is struggling.
""",

"meets a word it never saw": r"""
The email "free prize **voucher**", and "voucher" never occurred in spam (1,000 words, 500 different ones):

- without smoothing: \(0.30\times0.12\times\mathbf{0}=0\)
- with \(\alpha=1\): \(P(\text{voucher}\mid\text{spam})=\frac{0+1}{1000+500}\approx0.0007\)

Small, but not zero, so "free" and "prize" can still convince the filter.

```python
from sklearn.naive_bayes import MultinomialNB
MultinomialNB(alpha=1.0)
```
""",

"Match each method to what it does": r"""
**Why hiding features helps**, with 100 trees and a variance of 1 per tree:

| | Correlation | Variance of the average |
|---|---|---|
| bagging | 0.6 | \(0.6+0.4/100=0.604\) |
| random forest | 0.3 | \(0.3+0.7/100=0.307\) |

Going from 100 to 10,000 trees changes the first number only from 0.604 to 0.600. Making the trees **different** cuts it in half.
""",

"until both have 5,000": r"""
```python
from sklearn.ensemble import HistGradientBoostingClassifier

model = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=5000,
    early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
).fit(X, y)
print(model.n_iter_)     # for example 412 of the 5,000 allowed trees
```

You set a limit that is far too high and let the validation score decide when to stop.
""",

"A node has 5 yes and 5 no": r"""
```python
from math import log2

def entropy(yes, no):
    n = yes + no
    return -sum(k / n * log2(k / n) for k in (yes, no) if k)

def gain(left, right):
    n = sum(left) + sum(right)
    before = entropy(left[0] + right[0], left[1] + right[1])
    return before - sum(sum(s) / n * entropy(*s) for s in (left, right))

round(gain((5, 1), (0, 4)), 2)   # 0.61
round(gain((3, 2), (2, 3)), 2)   # 0.03
```
""",

"200,000 rows and 80 columns": r"""
**A leak that is easy to miss.** The column `days_since_last_login` was exported *today*, but the customers in the training data left months ago. Those who left haven't logged in since, of course:

| | days_since_last_login (exported today) | as it was on the day of prediction |
|---|---|---|
| left in March | 240 | 6 |
| stayed | 3 | 5 |

The model reaches an AUC of 0.99 in the test and fails after launch. Always rebuild each feature **as it was at the moment of prediction**.
""",

"two long, curved groups": r"""
```python
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

X, truth = make_moons(400, noise=0.06, random_state=0)
adjusted_rand_score(truth, KMeans(2, n_init=10, random_state=0).fit_predict(X))
adjusted_rand_score(truth, DBSCAN(eps=0.2, min_samples=5).fit_predict(X))
```

The score is 1 for a perfect match and about 0 for chance. DBSCAN gets close to 1 here, k-means stays far below. To choose `eps`, sort the distances to the 5th neighbor and look for the bend.
""",

"statement about finding groups": r"""
**Silhouette by hand** for one point: the average distance to its own group is \(a=2\), to the next group \(b=5\).

$$s=\frac{5-2}{\max(2,5)}=0.6$$

Well placed. With \(a=4\) and \(b=4.2\) you'd get 0.05: the point sits on the border. With \(a=5\) and \(b=3\) you'd get −0.4: probably the wrong group.
""",

"isolation forest recognize": r"""
120 ordinary points and one far away, 400 random trees (from the picture in the notebook):

| Point | Average number of cuts |
|---|---|
| the one far away | **2.7** |
| the one in the middle | 13.0 |

```python
from sklearn.ensemble import IsolationForest
forest = IsolationForest(random_state=0).fit(X)
strangest = forest.score_samples(X).argsort()[:20]   # the lowest scores: look at these first
```
""",

"After PCA down to 2 components": r"""
Two features: **weight** varies a lot but is the same for both classes. **Acidity** varies little, but tells good fruit from bad:

| | Variance | Separates the classes? |
|---|---|---|
| weight | 95 | no |
| acidity | 5 | **yes** |

PCA to one component keeps weight, "95% of the variance", and throws away the only useful feature. LDA would choose acidity, because it looks at the labels.
""",

"t-SNE picture of customer data": r"""
**A routine for honest pictures:**

```python
from sklearn.manifold import TSNE
for perplexity in (5, 30, 50):
    for seed in (0, 1):
        draw(TSNE(perplexity=perplexity, random_state=seed).fit_transform(Z))
```

Believe an island only if it shows up in most of the pictures. Then go back to the original features and check: what do these customers have in common? That answer is the result, not the picture.
""",

"Which statement about PCA is correct": r"""
**Pythagoras for one point** (3, 4), measured from the center. Its squared distance is \(3^2+4^2=25\), whatever the line:

| Line | Shadow² (kept) | Distance to the line² (lost) | Sum |
|---|---|---|---|
| horizontal | 9 | 16 | 25 |
| vertical | 16 | 9 | 25 |
| through the point | **25** | **0** | 25 |

Add this up over all points: the line that keeps the most is the line that loses the least.
""",

"A regression on 12 deliveries gives": r"""
**From the raw numbers to the interval**, in Python:

```python
import numpy as np
from scipy import stats

km  = np.array([1, 2, 2.5, 3, 4, 4.5, 5.5, 6, 7, 8, 9, 10])
min_ = np.array([14, 13, 15, 7, 31, 29, 25, 32, 32, 31, 42, 38])

fit = stats.linregress(km, min_)
t = stats.t.ppf(0.975, len(km) - 2)
print(f"{fit.slope:.2f} ± {t * fit.stderr:.2f}, p = {fit.pvalue:.4f}, R² = {fit.rvalue**2:.2f}")
# 3.32 ± 1.32, p = 0.0002, R² = 0.76
```

| Question | Answer for 5 km |
|---|---|
| How long on average? | 25.1 ± 3.6 minutes |
| How long will the next one take? | 25.1 ± 13.1 minutes |

Promise the customer 40 minutes, not 29.
""",

"You plot the residuals of a linear regression": r"""
**Why the logarithm closes a funnel.** Two houses, both predicted 10% too low:

| True price | Prediction | Residual | log(true) − log(predicted) |
|---|---|---|---|
| 100,000 | 90,000 | 10,000 | 0.105 |
| 1,000,000 | 900,000 | 100,000 | 0.105 |

In dollars the second error is ten times as large. In logarithms both are the same, so the funnel becomes an even band.
""",

"for each statement about correlation": r"""
**Zero, although y is known exactly:**

| \(x\) | \(y=x^2\) | \(x-\bar x\) | \(y-\bar y\) | product |
|---|---|---|---|---|
| −2 | 4 | −2 | 2 | −4 |
| −1 | 1 | −1 | −1 | 1 |
| 0 | 0 | 0 | −2 | 0 |
| 1 | 1 | 1 | −1 | −1 |
| 2 | 4 | 2 | 2 | 4 |
| | | | **sum** | **0** |

Here \(\bar x=0\) and \(\bar y=2\) are the means. The left half says "down", the right half says "up", and the votes cancel. A plot shows the relation at once.
""",

"the weight of \"rooms\" is negative": r"""
**Twins spoil the weights, not the predictions.** The truth is \(y=x_1+x_2+\text{noise}\). Two hundred fits on 100 fresh rows each:

| Correlation of \(x_1\) and \(x_2\) | VIF | Weight \(\beta_1\) (mean ± spread) | Error on new data (RMSE) |
|---|---|---|---|
| 0 | 1 | 1.0 ± 0.11 | 1.01 |
| 0.98 | 25 | 1.0 ± 0.54 | 1.01 |

The weight became five times as uncertain. The error on new data didn't move.
""",
}
