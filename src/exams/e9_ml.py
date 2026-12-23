from qlib import single, multi, yesno, match, open_q

EXAM = {
    "id": "ml", "short": "ML", "name": "Classical machine learning", "icon": "📈",
    "blurb": "The methods behind most predictions in business, and the questions interviewers still ask about them: overfitting and honest validation, linear and logistic regression, metrics and thresholds, SVMs and nearest neighbors, trees and boosting, clustering, and dimensionality reduction.",
    "note": "The notebook shows every method running on real data, with all formulas explained.",
    "sections": [
        ("1", "Learning & validation"),
        ("2", "Linear models"),
        ("3", "Metrics & calibration"),
        ("4", "Neighbors, Bayes & SVMs"),
        ("5", "Trees & ensembles"),
        ("6", "Clustering & anomalies"),
        ("7", "Dimensionality reduction"),
    ],
}

SK = "https://scikit-learn.org/stable/"

QUESTIONS = [
    # 1 ─ Learning & validation
    single("1", "A colleague picks the 20 best of 5,000 features using all rows, then reports 93% accuracy from 5-fold cross-validation. What's the problem?",
        ["*The validation rows helped choose the features, so the score is too good.",
         "Five folds are too few for 5,000 features. With ten folds the score would be right.",
         "Accuracy can't be used with cross-validation, only with one fixed split.",
         "Nothing: cross-validation protects against every kind of overfitting."],
        r"""
This is **data leakage**. With 5,000 candidates and few rows, some random features fit the labels of *all* rows by luck, including the rows used for validation. Even with labels made of coin flips, this procedure can report over 90%.

**The fix:** choose the features again inside every fold, using only the training part: \(S_k=\text{select}(D\setminus D_k)\), where \(D\) is all rows and \(D_k\) the validation rows of fold \(k\). A scikit-learn `Pipeline` does this for you.

**Why the others are wrong:** more folds repeat the same mistake, the metric isn't the issue, and cross-validation only protects the steps that are *inside* it.
""", links=[("scikit-learn: common pitfalls", SK + "common_pitfalls.html")]),

    match("1", "Match each symptom to its most likely cause.",
        [("High error on training and validation data", "The model is too simple (high bias)"),
         ("Low training error, high validation error", "The model memorizes noise (high variance)"),
         ("Great validation score, poor results after launch", "Leakage, or the live data is different"),
         ("The loss jumps up and down, then becomes NaN", "The learning rate is too large"),
         ("Scores differ a lot from fold to fold", "Too few rows for a stable estimate")],
        r"""
The first two come straight from the decomposition

$$\mathbb{E}\big[(y-\hat f)^2\big]=\text{bias}^2+\text{variance}+\sigma^2$$

where \(y\) is the true value, \(\hat f\) the prediction and \(\sigma^2\) noise that no model can remove. More data helps against **variance**, not against bias.
""", extra=["The features need no scaling"]),

    yesno("1", "Answer Yes or No for each statement about training.",
        [("Collecting more rows reduces the bias of a model that is too simple.", False),
         ("The mean and standard deviation for scaling must come from the training rows only.", True),
         ("With a constant learning rate, stochastic gradient descent usually keeps circling the minimum.", True),
         ("Random k-fold cross-validation is a good choice for predicting next month's sales.", False)],
        r"""
- **More rows and bias: No.** A straight line stays a straight line. More rows reduce variance.
- **Scaling: Yes.** Using all rows would leak information about the validation data.
- **SGD: Yes.** The direction from a few rows is noisy, so the steps never become zero. Lower the learning rate over time.
- **Random folds for time series: No.** They train on the future. Use splits in which training always comes before validation (`TimeSeriesSplit`).
"""),

    open_q("1", "\"Explain the bias–variance trade-off to a product manager, then to an engineer.\"",
        r"""
**Model answer.**

**To the product manager:** "A model can be wrong in two ways. It can be **too simple**, like a rule of thumb that ignores half of the facts. Or it can be **too nervous**: it learns every accident in last year's data and gives a different answer after each retraining. We look for the middle, and we find it by testing on data the model hasn't seen."

**To the engineer**
- Expected error = bias² + variance + noise.
- Bias is the error of the *average* model over many training samples; variance is how much single models differ from that average.
- **High bias:** both errors high → more features, a more flexible model, less regularization.
- **High variance:** a gap between training and validation → more data, regularization, bagging, a simpler model.
- **Which tool moves what:** bagging lowers variance, boosting mainly lowers bias, regularization trades a little bias for less variance.

**Good things to add:** plot training and validation error against model complexity *and* against the number of rows. The second plot tells you whether buying more data will help.

**Red flags:** "more data always helps", or mixing up bias in this sense with unfair treatment of people.
"""),

    # 2 ─ Linear models
    single("2", "You need a linear model that uses only a few of 300 features, so that people can check it. Which choice fits best, and why?",
        ["*Lasso: its penalty pushes many weights to exactly zero.",
         "Ridge: its penalty removes the features with the smallest weights.",
         "No penalty: the unneeded weights become zero on their own.",
         "Ridge with a tiny penalty: it keeps only the strongest features."],
        r"""
Lasso adds \(\lambda\sum_j|\beta_j|\) to the loss, where \(\beta_j\) is the weight of feature \(j\) and \(\lambda\) the strength. The allowed region is a **diamond**, and the best point is usually on a corner, where some weights are exactly 0.

Ridge adds \(\lambda\sum_j \beta_j^2\). That region is a **circle** without corners: all weights shrink, none becomes exactly zero.

**Watch out:** when two features are nearly the same, lasso keeps one of them rather arbitrarily. Elastic net mixes both penalties. Scale the features first in all cases.
""", links=[("explained.ai: regularization", "https://explained.ai/regularization/")]),

    single("2", "In a logistic regression for loan defaults, the feature \"missed payments last year\" has the weight 0.7. What does that mean?",
        ["*Each additional missed payment multiplies the odds of default by about 2.",
         "Each additional missed payment adds 70 points to the probability of default.",
         "70% of the customers with a missed payment will default on their loan.",
         "The feature explains about 70% of the differences between customers."],
        r"""
Logistic regression is linear in the **log-odds**: \(\log\frac{p}{1-p}=x^\top\beta\), where \(p\) is the probability of default, \(x\) the features with a 1 in front, and \(\beta\) the intercept and the weights. One more unit adds 0.7 to the log-odds, so the odds are multiplied by \(e^{0.7}\approx2.01\).

**The probability** changes by a different amount depending on where you start: from 50% it goes to 67%, from 1% only to about 2%.

**Interview tip:** add "with all other features held constant", and that weights are only comparable with each other if the features were scaled.
"""),

    multi("2", "Two features of a linear regression are almost copies of each other. Which TWO things happen?",
        ["*Their weights become unstable and may even get opposite signs.",
         "*Predictions on similar data can still be good, but single weights can't be interpreted.",
         "The training fails, because a linear regression needs independent features to make any prediction.",
         "The model automatically gives a weight of zero to one of the two copies."],
        r"""
If \(x_1\approx x_2\), then \(3x_1+0x_2\), \(0x_1+3x_2\) and even \(10x_1-7x_2\) give nearly the same predictions. The data can't tell these apart, so tiny changes in the rows move the weights a lot. In the formula, \(X^\top X\) is close to impossible to invert.

**What helps:** ridge (shares the weight between them), dropping one, or combining them.

**Why the others are wrong:** exact copies can stop the plain formula, but near copies don't, and only a lasso penalty creates exact zeros.
"""),

    single("2", "Why is logistic regression trained with log loss instead of squared error?",
        ["*Log loss follows from maximum likelihood and punishes confident mistakes strongly.",
         "Squared error can't be calculated when the labels are only 0 and 1, because they aren't real numbers.",
         "Log loss makes sure that the classes become perfectly separable.",
         "Squared error would need a much larger number of parameters."],
        r"""
For yes/no labels, the probability of the data is a product of coin flips. The negative logarithm of that is exactly the log loss:

$$L=-\frac1n\sum_{i=1}^{n}\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big]$$

with \(n\) examples, true labels \(y_i\) and predicted probabilities \(p_i\).

**Two practical reasons:** the loss has a single valley (it is convex in the weights), and a confident mistake gives a large gradient. With squared error through a sigmoid, a very wrong prediction sits on the flat part of the curve and hardly learns.
"""),

    # 3 ─ Metrics & calibration
    single("3", "A fraud model has an AUC of 0.94. Only 1 in 200 payments is fraud, and the team drowns in false alarms. Which view shows the problem best?",
        ["*The precision–recall curve, because precision depends on how rare fraud is.",
         "The ROC curve, because it shows the share of false alarms directly.",
         "The accuracy, because it counts both kinds of mistakes together.",
         "The training loss, because it falls when the false alarms disappear."],
        r"""
ROC divides false alarms by the **huge** number of normal payments, so it looks the same whether fraud is 50% or 0.5% of the data. Precision divides by the alarms:

$$\text{precision}=\frac{\pi\,\text{TPR}}{\pi\,\text{TPR}+(1-\pi)\,\text{FPR}}$$

\(\pi\) is the share of fraud, TPR the share of fraud found, FPR the share of normal payments that raise an alarm. With \(\pi=0.005\), TPR = 85% and FPR = 13%, precision is only about **3%**.

**Accuracy** is useless here: "never fraud" is 99.5% accurate.
"""),

    single("3", "A churn model ranks customers well, but of those it calls \"90% likely to leave\" only 60% leave. The budget is planned from these numbers. What do you do?",
        ["*Calibrate the probabilities on held-out data and keep the model.",
         "Raise the threshold to 0.9, so that only sure cases are counted.",
         "Train a new model, because a bad probability means a bad ranking.",
         "Report the AUC with the budget, because it corrects the numbers."],
        r"""
Ranking and calibration are different qualities. The order is fine, the **numbers** are too extreme. Platt scaling (a sigmoid), isotonic regression or temperature scaling learn a correction on data the model wasn't trained on.

With temperature scaling, \(p=\sigma(z/T)\): \(z\) is the raw score, \(\sigma\) the sigmoid, and \(T>1\) makes the model less sure. The order of the customers doesn't change, so AUC stays the same.

**When it matters:** as soon as a probability is multiplied with money. When you only need the top 100 customers, it doesn't.
""", links=[("scikit-learn: probability calibration", SK + "modules/calibration.html")]),

    match("3", "Match each situation to the metric that fits it.",
        [("House prices with a few typing errors in the data", "MAE"),
         ("Power demand, where one big miss causes a blackout", "RMSE"),
         ("Screening for a dangerous disease", "Recall"),
         ("Blocking accounts automatically", "Precision"),
         ("Comparing two rankings without fixing a threshold", "AUC")],
        r"""
Ask **what a mistake costs**.

- **MAE** \(=\frac1n\sum|y_i-\hat y_i|\) hardly reacts to a few crazy values.
- **RMSE** \(=\sqrt{\frac1n\sum(y_i-\hat y_i)^2}\) makes big misses count more than many small ones.
- **Recall** when missing a case is expensive, **precision** when a false alarm is.
- **AUC** judges the order over all thresholds.

Here \(n\) is the number of examples, \(y_i\) the true value and \(\hat y_i\) the prediction.
""", extra=["Accuracy"]),

    # 4 ─ Neighbors, Bayes & SVMs
    single("4", "A k-NN model uses the features age (18–90) and income (0–200,000). It behaves as if age didn't exist. Why?",
        ["*Income has much larger numbers, so it decides nearly the whole distance.",
         "Age has too few different values to be useful as a feature for this kind of model.",
         "k is too small, so the second feature is never reached by the search.",
         "k-NN always uses only the one feature with the best training score."],
        r"""
k-NN measures \(d=\sqrt{(\Delta\text{age})^2+(\Delta\text{income})^2}\), where Δ is the difference between two people. A difference of 40 years counts 40, a difference of 2,000 in income counts 2,000.

**Fix:** scale both, for example \(z=(x-\mu)/\sigma\) with the mean \(\mu\) and the standard deviation \(\sigma\) of the training rows. The same applies to SVMs, k-means and PCA, but not to trees.
"""),

    multi("4", "Which TWO statements about a support vector machine are correct?",
        ["*Removing a point that is not a support vector doesn't change the boundary.",
         "*A very large C allows few violations and can lead to overfitting.",
         "The kernel trick computes the coordinates of every point in the larger space first.",
         "A wider margin means a longer weight vector, because the width grows with its length."],
        r"""
The width of the street is \(2/\lVert \beta\rVert\), where \(\beta\) is the weight vector. So a **shorter** \(\beta\) means a wider street. Only points at its sides or on the wrong side (support vectors) hold it in place.

C is the price of a violation: large C = narrow street that follows single points, small C = wide and relaxed.

**The kernel trick** is the opposite of the third option: \(K(x,z)\) gives the similarity of two points after the lift *without* computing the lifted coordinates.
"""),

    single("4", "A naive Bayes spam filter meets a word it never saw in the spam examples. Without a correction, what happens?",
        ["*The spam probability becomes zero, whatever the other words say.",
         "The word is skipped, and the other words decide as usual.",
         "The filter falls back to the prior and ignores all the words of the email.",
         "The spam probability becomes one, because the word is unusual."],
        r"""
Naive Bayes **multiplies** one factor per word: \(P(\text{spam})\prod_j P(x_j\mid\text{spam})\), where \(x_j\) is the j-th word. A single factor of 0 wipes out everything else.

**Smoothing** adds a small count \(\alpha\) (usually 1) to every word:

$$P(x_j\mid c)=\frac{N_{jc}+\alpha}{N_c+\alpha V}$$

\(N_{jc}\) is how often the word occurs in class \(c\), \(N_c\) the number of all words in that class, \(V\) the number of different words.
"""),

    # 5 ─ Trees & ensembles
    match("5", "Match each method to what it does.",
        [("Bagging", "Averages models trained on random re-draws of the rows"),
         ("Random forest", "Also hides random features at every split"),
         ("AdaBoost", "Gives more weight to examples it got wrong"),
         ("Gradient boosting", "Fits each new tree to what is still left over"),
         ("Pruning", "Cuts branches that don't earn their complexity")],
        r"""
**Side by side or one after the other?** Bagging and forests train independent trees and lower the **variance**. AdaBoost and gradient boosting train in a row and mainly lower the **bias**.

For the average of \(B\) trees with variance \(\sigma^2\) each and correlation \(\rho\) between them:

$$\text{Var}=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$$

More trees shrink only the second part. Hiding features lowers \(\rho\), and with it the first part.
""", extra=["Lifts the data into more dimensions"]),

    single("5", "You add trees to a random forest and to a gradient boosting model until both have 5,000. What do you expect on new data?",
        ["*The forest levels off, while boosting may start to overfit.",
         "Both overfit, because more trees always mean more parameters.",
         "Boosting levels off, while the forest starts to memorize noise.",
         "Neither changes, because only the depth of the trees matters."],
        r"""
**Forest:** each new tree is another independent vote. The average settles; it doesn't get more complex.

**Boosting:** each new tree corrects the remaining errors. At some point only noise is left, and it learns that too. So use a validation set with **early stopping**, and a small learning rate \(\nu\) in \(F_m=F_{m-1}+\nu h_m\), where \(F_m\) is the model after round \(m\) and \(h_m\) the new tree.
""", links=[("Gradient boosting explained, interactive", "https://arogozhnikov.github.io/2016/06/24/gradient_boosting_explained.html")]),

    single("5", "A node has 5 yes and 5 no. Question A splits it into (5 yes, 1 no) and (0 yes, 4 no). Question B into (3 yes, 2 no) and (2 yes, 3 no). Which one does the tree take?",
        ["*A: the entropy falls much more than with B.",
         "B: both sides have the same number of rows.",
         "A: it puts more rows on the left than on the right.",
         "Neither: a split must make both sides pure."],
        r"""
Entropy: \(H=-\sum_c p_c\log_2 p_c\), where \(p_c\) is the share of class \(c\). The node starts at \(H=1\) bit.

- **A:** left \(H(5/6,1/6)\approx0.65\), right 0. Average \(\frac{6}{10}\cdot0.65+\frac{4}{10}\cdot0=0.39\). **Gain ≈ 0.61 bits.**
- **B:** both sides \(H(3/5,2/5)\approx0.97\). **Gain ≈ 0.03 bits.**

Balanced sizes aren't the goal; **clearer answers** are. A split doesn't have to be perfect, the tree can continue below it.
"""),

    open_q("5", "\"You get a table with 200,000 rows and 80 columns to predict which customers will cancel. Walk me through your approach.\"",
        r"""
**Model answer: about three minutes.**

1. **Clarify:** what counts as cancelling, how far ahead must we know, what will the team do with the list, and what does a useless call cost against a lost customer?
2. **Data:** check which columns exist **at prediction time**. A column like "cancellation reason" or "last invoice date" is leakage. Check gaps and the share of positives.
3. **Split by time:** train on older months, validate on later ones. One customer must not be in both.
4. **Baseline:** logistic regression with a few scaled features. It's fast and shows if there's any signal.
5. **Main model:** gradient boosting (XGBoost, LightGBM) with early stopping. It handles mixed columns and missing values, and needs no scaling.
6. **Measure:** the precision–recall curve, and precision among the top N customers, where N is how many the team can call. Calibrate if the probabilities go into a budget.
7. **Explain:** permutation importance for the whole model, SHAP values for single customers.
8. **After launch:** compare with a control group. A good prediction isn't yet a customer who stays. Watch the inputs and retrain.

**Red flags:** starting with a neural network, reporting accuracy, a random split, or never asking what happens with the prediction.
"""),

    # 6 ─ Clustering & anomalies
    single("6", "k-means splits two long, curved groups of points straight through the middle. What's the best explanation and fix?",
        ["*It assumes round groups around a center. DBSCAN can follow the shape.",
         "It stopped too early. With more iterations it will find the curved shape.",
         "It had a bad start. More restarts will find the curved shape.",
         "Its k is too small. A larger k will give the two curved groups."],
        r"""
k-means minimizes \(\sum_j\sum_{x\in C_j}\lVert x-\mu_j\rVert^2\): the squared distance of each point \(x\) to the center \(\mu_j\) of its group \(C_j\). For curved groups, the *best* value of that formula is a wrong split. More iterations or restarts only reach it more reliably.

**DBSCAN** connects points that have enough neighbors within a radius, so it follows any shape and marks leftovers as noise.

A larger k cuts the curves into pieces. You could join the pieces afterwards, but then you're rebuilding what DBSCAN does.
""", links=[("Visualizing DBSCAN", "https://www.naftaliharris.com/blog/visualizing-dbscan-clustering/")]),

    yesno("6", "Answer Yes or No for each statement about finding groups.",
        [("The inertia of k-means always gets lower or stays the same when you add clusters in the best way.", True),
         ("k-means always finds the best possible grouping if you let it run long enough.", False),
         ("In a Gaussian mixture, a point can belong 70% to one group and 30% to another.", True),
         ("DBSCAN needs the number of groups as an input.", False)],
        r"""
- **Inertia: Yes.** With one center per point it would be 0. That's why you look for the *bend*, or use the silhouette \(s=\frac{b-a}{\max(a,b)}\), where \(a\) is the average distance to the own group and \(b\) to the next one.
- **Best grouping: No.** It always stops, but maybe at a poor solution. Use k-means++ and several starts.
- **Shares: Yes.** These responsibilities are what the E step computes.
- **DBSCAN: No.** It needs a radius and a minimum number of neighbors.
"""),

    single("6", "How does an isolation forest recognize an anomaly?",
        ["*Few random cuts are enough to separate it from all other points.",
         "It is farther away from the center of the nearest k-means group than others.",
         "Most trees of the forest vote for the class called \"anomaly\".",
         "Its features have values that are missing in the training rows."],
        r"""
Each tree cuts the data at random: a random feature, a random position. A point standing alone is separated after a few cuts, a point in a crowd needs many. The score

$$s(x)=2^{-\bar h(x)/c(n)}$$

compares \(\bar h(x)\), the average number of cuts for point \(x\), with \(c(n)\), the number expected for \(n\) points. Near 1 means strange.

It needs **no labels**, no scaling and little time. In scikit-learn, the sign is turned around: lower means stranger.
""", links=[("scikit-learn: IsolationForest", SK + "auto_examples/ensemble/plot_isolation_forest.html")]),

    # 7 ─ Dimensionality reduction
    single("7", "After PCA down to 2 components your classifier became much worse, although 95% of the variance was kept. How can that be?",
        ["*The classes differed in a direction with little variance, which was dropped.",
         "PCA mixes up the rows, so the labels no longer belong to the right rows.",
         "95% is too little. A classifier needs at least 99% of the variance.",
         "PCA only works for clustering and must not be used before a classifier."],
        r"""
PCA **never sees the labels**. It keeps the directions \(v\) with the largest variance \(v^\top\Sigma v\), where \(\Sigma\) is the covariance matrix of the features. If the classes are separated along a short side of the cloud, that side is the first to go.

**What to do:** treat the number of components as a setting and choose it by cross-validation of the *whole* pipeline, or use a method that looks at the labels, such as LDA.
""", links=[("Setosa: PCA explained visually", "https://setosa.io/ev/principal-component-analysis/")]),

    multi("7", "A t-SNE picture of customer data shows five islands. Which TWO conclusions are NOT justified?",
        ["*Two islands that lie far apart are more different than two that lie close.",
         "*The largest island is the group whose customers differ most from each other.",
         "Customers inside one island tend to have similar features in the original data.",
         "It's worth repeating the picture with another perplexity and another seed."],
        r"""
t-SNE keeps **neighborhoods**. It lowers the mismatch \(\text{KL}=\sum_{i\neq j}p_{ij}\log\frac{p_{ij}}{q_{ij}}\) between the neighbor shares \(p_{ij}\) in the data and \(q_{ij}\) on the map. A wrong *neighbor* costs a lot, a wrong *distance between islands* costs almost nothing.

It also evens out density, so the size of an island says little.

The last two statements are fine: neighbors are what it preserves, and repeating with other settings is good practice.
""", links=[("Distill: How to use t-SNE effectively", "https://distill.pub/2016/misread-tsne/")]),

    single("7", "Which statement about PCA is correct?",
        ["*The direction with the most variance is also the one with the smallest squared distance to the points.",
         "The first component is always the single original feature that has the largest variance of all features.",
         "It gives the same result with and without scaling, because it only looks at directions.",
         "It can only reduce the data to two or three dimensions, because it was made for pictures."],
        r"""
By Pythagoras, for every centered point: (distance from the center)² = (length of its shadow on the line)² + (distance to the line)². The left side doesn't change when you turn the line, so **more spread means less distance lost**.

**Why the others are wrong**
- Components are **mixtures** of all features.
- Without scaling, a feature measured in grams beats one measured in kilograms.
- You can keep any number of components. "As many as needed for 95% of the variance" is common.
"""),

    # 2 ─ Linear models: can you trust the line?
    multi("2", "A regression on 12 deliveries gives: slope 3.3 minutes per km, 95% confidence interval 2.0 to 4.6, p = 0.0002, R² = 0.76. Which TWO statements are correct?",
        ["*If distance didn't matter at all, a slope this far from 0 would be very rare.",
         "*With 48 similar deliveries, the interval would be about half as wide.",
         "95% of all deliveries need between 2.0 and 4.6 minutes for each km.",
         "The probability that distance has no influence on the time is 0.0002."],
        r"""
- **Rare if distance didn't matter:** that is the definition of the p-value.
- **Half as wide:** the standard error is \(\text{SE}=s/\sqrt{\sum_i(x_i-\bar x)^2}\), where \(s\) is the typical error, \(x_i\) a distance and \(\bar x\) the mean distance. Four times the rows make the sum about four times as large, so SE halves.

**Why the others are wrong**
- The interval is about the **slope**, not about single deliveries. For those you need a prediction interval, which is much wider.
- The p-value is calculated *assuming* there is no influence. It can't also be the probability of that assumption. This is the most common mistake with p-values.
""", links=[("Seeing Theory: regression", "https://seeing-theory.brown.edu/regression-analysis/index.html")]),

    match("2", "You plot the residuals of a linear regression. Match what you see to the best next step.",
        [("A bow: positive, negative, positive again", "Add a squared term or transform the feature"),
         ("A funnel: the spread grows with the prediction", "Predict the logarithm of the target"),
         ("Long runs above zero, then long runs below, in order of time", "Model the time dependence, e.g. with differences"),
         ("One point far away from all others", "Check that row, and compare the fit with and without it"),
         ("A band without any shape", "Nothing: go on to the intervals")],
        r"""
The model says \(y=\beta_0+\beta_1x+\varepsilon\), where \(\beta_0\) and \(\beta_1\) are intercept and slope, and \(\varepsilon\) is noise with the same spread everywhere and no memory. Every **shape** in the residuals is something that this sentence missed.

- **Bow:** the relation is curved, so the *predictions* are wrong in a systematic way.
- **Funnel:** errors in percent rather than in units. The logarithm turns them into errors of equal size.
- **Runs:** neighboring rows repeat each other, so you have less information than rows, and the intervals are too narrow.
- **Single point:** it may be a typing error or the most interesting row. Look before you delete.
""", extra=["Remove the intercept"]),

    yesno("2", "Answer Yes or No for each statement about correlation.",
        [("A correlation of −0.8 allows predictions as good as one of +0.8.", True),
         ("If the correlation is 0, the two values have nothing to do with each other.", False),
         ("For a line with one feature, a correlation of 0.5 means that 25% of the variance is explained.", True),
         ("Users of a feature stay longer (r = 0.6), so pushing the feature on everybody will keep more users.", False)],
        r"""
- **−0.8 and +0.8: Yes.** Only the direction differs. Both give \(R^2=0.64\).
- **Zero: No.** \(r\) only sees straight lines. For \(y=x^2\) with \(x\) spread evenly around 0, \(r=0\), although \(y\) is known exactly.
- **0.5 → 25%: Yes.** With one feature, \(R^2=r^2\).
- **Pushing the feature: No.** Loyal users may simply try more features. Only an experiment with random groups can tell.
""", links=[("R Psychologist: interpreting correlations", "https://rpsychologist.com/correlation/")]),

    single("2", "In a house price model, the weight of \"rooms\" is negative, although more rooms clearly go with higher prices. Size in m² is also in the model, and the error on new data is good. What is the best explanation?",
        ["*The two features overlap strongly, so their single weights are unstable and hard to interpret.",
         "The model is overfitting. With fewer features, both the weights and the error on new data would improve.",
         "The features weren't scaled, and linear regression gets signs wrong when the units differ.",
         "Least squares got stuck in a local minimum. Another starting point would give a positive weight."],
        r"""
This is **multicollinearity**. A weight answers "what changes if this feature grows by 1 and *the others stay the same*?" More rooms at the same size means smaller rooms, so a negative weight may even be true. Or it is just noise: the standard error grows by \(\sqrt{\text{VIF}}\), with \(\text{VIF}=1/(1-R^2)\), where \(R^2\) says how well the other features predict this one.

**What to do:** nothing, if you only need predictions. If you need to explain weights, drop or combine features, or use ridge.

**Why the others are wrong**
- The error on new data is good, so it isn't overfitting.
- Scaling changes the size of a weight, never its sign.
- The squared error of a linear model is a bowl. It has no local minimum to get stuck in.
""", links=[("scikit-learn: pitfalls in interpreting coefficients", SK + "auto_examples/inspection/plot_linear_model_coefficient_interpretation.html")]),
]
