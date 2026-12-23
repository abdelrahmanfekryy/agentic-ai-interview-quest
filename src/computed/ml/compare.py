"""Side by side: the models of one section on the same data."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import load_digits, make_moons
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, Perceptron, RidgeCV
from sklearn.metrics import adjusted_rand_score, average_precision_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from computed.ml.reduction import neighbor_map
from computed.ml.trees import bumpy
from computed.scene import AQUA, AXIS, BLUE, CLASSES, FAINT, INK, ORANGE, SOFT, classes, curve, dots, label, mesh, regions, scene

EACH = 12  # frames for one model


def board(ax, names, scores, upto, title, xlabel, xlim, keys):
    """One row per model, one dot per data set. Rows appear as the models have had their turn."""
    for row, name in enumerate(names):
        y = len(names) - row
        ax.axhline(y - 0.18, color=AXIS, lw=0.8, zorder=1)
        ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), y + 0.1, name, color=INK if row == upto else SOFT, weight="bold" if row == upto else "normal")
        if row <= upto:
            for value, color, size in zip(scores[row], CLASSES, (125, 62, 22), strict=False):  # equal scores: one dot inside the other
                dots(ax, value, y - 0.18, color, size, zorder=5)
    for color, key in zip(CLASSES, keys, strict=False):
        ax.plot([], [], "o", color=color, label=key + " ")
    label(ax, title, xlabel, "", xlim, (0.3, len(names) + (1.7 if len(keys) < 3 else 2.6)))
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", ncols=len(keys) if len(keys) < 3 else 1)


@scene("compare-regression", frames=88)
def compare_regression():
    truth, sizes = np.array([3, -2, 1.5, -1, 2.0]), np.array([5, 10, 15, 20, 25, 30, 34, 37])
    makers = [("linear", ORANGE, LinearRegression), ("ridge", BLUE, lambda: RidgeCV(np.geomspace(0.01, 1000, 30))),
              ("lasso", AQUA, lambda: LassoCV(cv=5, alphas=40, max_iter=20000))]  # fmt: skip
    errors, shown = np.zeros((3, len(sizes), 60)), {}
    for seed in range(60):
        rng = np.random.default_rng(seed)
        X, X_new = rng.normal(size=(40, 37)), rng.normal(size=(1000, 37))
        y, clean = X[:, :5] @ truth + rng.normal(0, 2, 40), X_new[:, :5] @ truth
        for s, p in enumerate(sizes):
            for m, (_, _, make) in enumerate(makers):
                model = make().fit(X[:, :p], y)
                errors[m, s, seed] = ((model.predict(X_new[:, :p]) - clean) ** 2).mean() + 4
                if seed == 1:
                    shown[m, s] = model.coef_
    typical = np.sqrt(np.median(errors, 2))
    print("compare-regression", {int(p): typical[:, s].round(2).tolist() for s, p in enumerate(sizes)}, "zeros", [(shown[2, s] == 0).sum() for s in range(len(sizes))])

    def draw(i, weights, result):
        k = min(i // 11, len(sizes) - 1)
        p = sizes[k]
        weights.axhline(0, color=AXIS, zorder=1)
        weights.axvspan(0.4, 5.5, color="#17263c", zorder=0)
        for j, w in enumerate(truth):
            weights.plot([j + 0.6, j + 1.4], [w, w], color=INK, lw=2.5, zorder=4, label="truth" if j == 0 else None)
        for m, (name, color, _) in enumerate(makers):
            dots(weights, np.arange(1, p + 1) + (m - 1) * 0.24, shown[m, k], color, 28, label=name, zorder=5)
        label(weights, f"{p} features, only the first 5 matter", "feature", "weight", (0, 38), (-6, 8))
        weights.legend(loc="upper right", ncols=4)
        for m, (name, color, _) in enumerate(makers):
            curve(result, sizes, typical[m], k, color, f"{name}: {typical[m, k]:.1f}")
        result.axhline(2, color=SOFT, ls="--", lw=1.2)
        result.text(4, 1.25, "the noise: nobody can get below this", color=SOFT)
        label(result, "Typical miss on new data", "number of features (40 rows)", "RMSE", (3, 38.5), (0, 9))
        result.legend(loc="upper left")

    return draw


def tilted(rng, n):
    """Two long, tilted bells: the two features of a class go together."""
    spread = np.linalg.cholesky([[1.1, 0.95], [0.95, 1.1]])
    y = np.repeat([0, 1], n)
    return rng.normal(size=(2 * n, 2)) @ spread.T + np.where(y[:, None] == 0, [-0.6, 0], [0.6, 0]), y


def disc(rng, n):
    """A disc inside a ring, with some overlap."""
    r, a = np.r_[rng.uniform(0, 1.35, n), rng.uniform(1.15, 2.4, n)], rng.uniform(0, 2 * np.pi, 2 * n)
    return np.c_[r * np.cos(a), r * np.sin(a)], np.repeat([0, 1], n)


@scene("compare-classification", frames=74, panels=("2d",) * 3, widths=(1, 1, 1.15))
def compare_classification():
    rng = np.random.default_rng(3)
    sets = [(tilted(rng, 90), tilted(rng, 4000)), (disc(rng, 90), disc(rng, 4000))]
    makers = [("Perceptron", lambda: Perceptron(random_state=0)), ("Logistic, softmax", LogisticRegression), ("Naive Bayes", GaussianNB),
              ("LDA", LinearDiscriminantAnalysis), ("SVM, linear", lambda: SVC(kernel="linear")), ("SVM, RBF kernel", SVC)]  # fmt: skip
    a, b, points = mesh((-3.6, 3.6), (-3.4, 3.4), 110)
    maps, wrong = [], []
    for _, make in makers:
        fitted = [make().fit(*seen) for seen, _ in sets]
        maps.append([m.predict(points) for m in fitted])
        wrong.append([1 - m.score(*new) for m, (_, new) in zip(fitted, sets, strict=True)])
    names = [name for name, _ in makers]
    print("compare-classification", dict(zip(names, np.round(wrong, 3).tolist(), strict=True)))

    def draw(i, first, second, result):
        k = min(i // EACH, len(names) - 1)
        for d, (ax, name) in enumerate(((first, "Tilted groups"), (second, "Disc in a ring"))):
            regions(ax, a, b, maps[k][d])
            classes(ax, *sets[d][0], 20)
            label(ax, f"{name}: {wrong[k][d]:.0%} wrong", "x₁", "x₂" if d == 0 else "", (-3.6, 3.6), (-3.4, 3.4))
        board(result, names, wrong, k, "Wrong on new data", "share wrong", (0, 0.6), ("tilted", "ring"))

    return draw


@scene("compare-both", frames=74, panels=("2d",) * 3, widths=(1, 1, 1.15))
def compare_both():
    from xgboost import XGBClassifier, XGBRegressor

    rng = np.random.default_rng(6)
    x, x_new = np.sort(rng.uniform(0, 7, 90)), rng.uniform(0, 7, 3000)
    y, y_new = bumpy(x) + rng.normal(0, 0.35, 90), bumpy(x_new) + rng.normal(0, 0.35, 3000)
    X, c = make_moons(180, noise=0.3, random_state=6)
    X_new, c_new = make_moons(4000, noise=0.3, random_state=7)
    boost = {"n_estimators": [20, 60, 150], "max_depth": [1, 2, 3], "learning_rate": [0.1]}
    near = {"n_neighbors": [1, 3, 5, 9, 15, 25]}
    cut = {"max_depth": [2, 3, 4, 5, 6, 8], "min_samples_leaf": [1, 3, 6]}
    leaf = {"min_samples_leaf": [1, 3, 6]}
    stumps = {"n_estimators": [20, 60, 150], "estimator__max_depth": [1, 2, 4]}
    fixed = {"random_state": 0}
    makers = [
        ("k-NN", KNeighborsRegressor(), KNeighborsClassifier(), near),
        ("Decision tree", DecisionTreeRegressor(**fixed), DecisionTreeClassifier(**fixed), cut),
        ("Random forest", RandomForestRegressor(200, **fixed), RandomForestClassifier(200, **fixed), leaf),
        ("AdaBoost", AdaBoostRegressor(DecisionTreeRegressor(), **fixed), AdaBoostClassifier(DecisionTreeClassifier(), **fixed), stumps),
        ("Gradient boosting", GradientBoostingRegressor(**fixed), GradientBoostingClassifier(**fixed), boost),
        ("XGBoost", XGBRegressor(n_jobs=1), XGBClassifier(n_jobs=1), boost | {"reg_lambda": [1, 10]}),
    ]
    grid = np.linspace(0, 7, 300)
    a, b, points = mesh((-2, 3), (-1.6, 2), 110)
    lines, maps, wrong = [], [], []
    for name, number, sort, options in makers:
        order = rng.permutation(90)  # the rows are sorted by x, the folds must not be
        number = GridSearchCV(number, options, cv=5).fit(x[order, None], y[order])
        sort = GridSearchCV(sort, options, cv=5).fit(X, c)
        lines.append(number.predict(grid[:, None]))
        maps.append(sort.predict(points))
        wrong.append([1 - number.score(x_new[:, None], y_new), 1 - sort.score(X_new, c_new)])
        print("compare-both", name, np.round(wrong[-1], 3), number.best_params_, sort.best_params_)
    names = [m[0] for m in makers]

    def draw(i, line, plane, result):
        k = min(i // EACH, len(names) - 1)
        dots(line, x, y, FAINT, 20)
        line.plot(grid, bumpy(grid), color=INK, lw=1.2)
        line.plot(grid, lines[k], color=BLUE, lw=2.4)
        label(line, f"Regression: {wrong[k][0]:.0%} missed", "x", "y", (0, 7), (-2.2, 2.2))
        regions(plane, a, b, maps[k])
        classes(plane, X, c, 20)
        label(plane, f"Classification: {wrong[k][1]:.1%} wrong", "x₁", "", (-2, 3), (-1.6, 2))
        board(result, names, wrong, k, "Error on new data", "variance missed, share wrong", (0, 0.4), ("regression", "classes"))

    return draw


def matched(found, truth):
    """Give the found groups the colors of the true groups they overlap most. Noise stays −1."""
    ids = [g for g in np.unique(found) if g >= 0]
    overlap = np.array([[-((found == g) & (truth == t)).sum() for t in range(3)] for g in ids])
    names = {ids[r]: c for r, c in zip(*linear_sum_assignment(overlap), strict=True)}
    return np.array([names.get(g, -1) for g in found])


@scene("compare-clustering", frames=62, panels=("2d",) * 4)
def compare_clustering():
    rng = np.random.default_rng(2)
    truth = np.repeat([0, 1, 2], 70)
    round_ = rng.normal(0, 0.55, (210, 2)) + np.array([(-1.9, -1.2), (1.9, -1.2), (0, 1.7)])[truth]
    flat = rng.normal(size=(210, 2)) * [1.35, 0.22] @ np.array([[0.8, 0.6], [-0.6, 0.8]]) + np.array([(-0.9, 1.2), (0, 0), (0.9, -1.2)])[truth]
    moons, half = make_moons(210, noise=0.07, random_state=1)
    moons = (moons - moons.mean(0)) * [1.7, 2.6]
    sets = [("Round", round_, truth, 0.55), ("Stretched", flat, truth, 0.4), ("Moons", moons, half, 0.45)]
    makers = [("k-means", lambda k, _: KMeans(k, n_init=10, random_state=0)), ("Hierarchical, Ward", lambda k, _: AgglomerativeClustering(k)),
              ("DBSCAN", lambda _, eps: DBSCAN(eps=eps, min_samples=5)), ("Gaussian mixture", lambda k, _: GaussianMixture(k, n_init=10, random_state=0))]  # fmt: skip
    found, scores = [], []
    for _, make in makers:
        groups = [make(len(np.unique(t)), eps).fit_predict(X) for _, X, t, eps in sets]
        scores.append([adjusted_rand_score(t, g) for g, (_, _, t, _) in zip(groups, sets, strict=True)])
        found.append([matched(g, t) for g, (_, _, t, _) in zip(groups, sets, strict=True)])
    names = [name for name, _ in makers]
    print("compare-clustering", dict(zip(names, np.round(scores, 2).tolist(), strict=True)), [[int((g < 0).sum()) for g in f] for f in found])

    def draw(i, *axes):
        k = min(i // 15, len(names) - 1)
        for d, (name, X, *_) in enumerate(sets):
            group = found[k][d]
            for g, color in enumerate([*CLASSES, FAINT]):
                mine = group == (g if g < 3 else -1)
                if mine.any():
                    dots(axes[d], *X[mine].T, color, 20)
            label(axes[d], f"{name}: {scores[k][d]:.2f}", "x₁", "x₂" if d == 0 else "", (-3.7, 3.7), (-3.4, 3.4))
        board(axes[3], names, scores, k, "Agreement", "1 = the true groups", (-0.08, 1.1), ("round", "stretched", "moons"))
        axes[3].set_xticks([0, 0.5, 1])

    return draw


@scene("compare-anomalies", frames=66, panels=("2d",) * 3, widths=(1, 1, 1.15))
def compare_anomalies():
    rng = np.random.default_rng(4)
    bell, ring = rng.normal(0, 0.75, (190, 2)), rng.uniform(0, 2 * np.pi, 190)
    far = rng.uniform(-3.3, 3.3, (300, 2))
    a_set = np.r_[bell, far[np.linalg.norm(far, axis=1) > 2.5][:10]]
    inside = rng.normal(0, 0.45, (10, 2))
    b_set = np.r_[np.c_[2.3 * np.cos(ring), 2.3 * np.sin(ring)] + rng.normal(0, 0.16, (190, 2)), inside]
    odd = np.r_[np.zeros(190), np.ones(10)]
    makers = [
        ("Isolation forest", lambda X: (lambda Z, m=IsolationForest(n_estimators=300, random_state=0).fit(X): -m.score_samples(Z))),
        ("Distance to neighbors", lambda X: (lambda Z, m=NearestNeighbors(n_neighbors=10).fit(X): np.sort(cdist(Z, X), 1)[:, 1:11].mean(1))),
        ("Gaussian mixture", lambda X: (lambda Z, m=GaussianMixture(1 if X is a_set else 8, reg_covar=0.02, n_init=5, random_state=0).fit(X): -m.score_samples(Z))),
    ]
    a, b, points = mesh((-3.5, 3.5), (-3.5, 3.5), 110)
    flags, maps, scores = [], [], []
    for _, make in makers:
        judges = [make(X) for X in (a_set, b_set)]
        own = [judge(X) for judge, X in zip(judges, (a_set, b_set), strict=True)]
        limits = [np.sort(o)[-10] for o in own]
        flags.append([o >= limit for o, limit in zip(own, limits, strict=True)])
        maps.append([(judge(points) >= limit).astype(int) for judge, limit in zip(judges, limits, strict=True)])
        scores.append([average_precision_score(odd, o) for o in own])
    names = [name for name, _ in makers]
    print("compare-anomalies", dict(zip(names, np.round(scores, 2).tolist(), strict=True)), [[int(f[190:].sum()) for f in pair] for pair in flags])

    def draw(i, first, second, result):
        k = min(i // 22, len(names) - 1)
        for d, (ax, X, name) in enumerate(((first, a_set, "One crowd"), (second, b_set, "A ring"))):
            regions(ax, a, b, maps[k][d])
            dots(ax, *X[:190].T, BLUE, 20)
            dots(ax, *X[190:].T, ORANGE, 34)
            hit = flags[k][d]
            ax.scatter(*X[hit].T, s=110, facecolors="none", edgecolors=INK, linewidths=1.3)
            label(ax, f"{name}: {hit[190:].sum()} of 10 found", "x₁", "x₂" if d == 0 else "", (-3.5, 3.5), (-3.5, 3.5))
        board(result, names, scores, k, "Average precision", "1 = all strange ones first", (0, 1.1), ("crowd", "ring"))

    return draw


@scene("compare-reduction", frames=90, panels=("2d",) * 3, widths=(1, 1, 1))
def compare_reduction():
    X, y = load_digits(n_class=6, return_X_y=True)
    X, y = X[:360] / 16, y[:360]
    flat = PCA(2, random_state=0).fit_transform(X)
    maps, _ = neighbor_map(X, flat / flat.std() * 8, 540)  # large enough to stay visible in the first steps
    near, far = np.argsort(cdist(X, X), 1)[:, 1:11], pdist(X)

    def judge(Y):
        mine = np.argsort(cdist(Y, Y), 1)[:, 1:11]
        return np.mean([len(set(p) & set(q)) / 10 for p, q in zip(near, mine, strict=True)]), spearmanr(far, pdist(Y))[0]

    fixed, moving = judge(flat), np.array([judge(Y) for Y in maps])
    print("compare-reduction PCA", np.round(fixed, 2), "t-SNE", moving[-1].round(2))
    colors = [BLUE, ORANGE, AQUA, "#b57bff", "#ff5d6c", "#e6edf3"]
    steps = np.arange(90) * 6

    def draw(i, left, middle, result):
        for ax, Y, name in ((left, flat, "PCA"), (middle, maps[i], f"t-SNE, step {steps[i]}")):
            for k in range(6):
                ax.scatter(*Y[y == k].T, gid=str(k), s=40, c=colors[k], linewidths=0.4)
            size = np.abs(Y).max() * 1.1
            label(ax, name, "", "", (-size, size), (-size, size), ticks=False)
        for m, (color, name) in enumerate(((BLUE, "near: 10 neighbors"), (ORANGE, "far: order of distances"))):
            curve(result, steps, moving[:, m], i, color, name)
            result.axhline(fixed[m], color=color, ls="--", lw=1.4)
        label(result, "What is kept (dashed: PCA)", "t-SNE step", "", (-8, 548), (0, 1.25))
        result.legend(loc="upper left")

    return draw
