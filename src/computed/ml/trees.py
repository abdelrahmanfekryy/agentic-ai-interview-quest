"""Chapter 5: trees and ensembles."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from computed.scene import (
    AQUA,
    AXIS,
    BLUE,
    FAINT,
    INK,
    ORANGE,
    SOFT,
    between,
    classes,
    curve,
    dots,
    label,
    mesh,
    regions,
    scene,
    tint,
)  # fmt: skip

VOTES = LinearSegmentedColormap.from_list("votes", [tint(BLUE, 0.6), "#1f2a3a", tint(ORANGE, 0.6)])


@scene("information-gain", frames=80)
def information_gain():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(3.2, 1.1, 30), rng.normal(6.6, 1.2, 30)]
    y = np.repeat([0, 1], 30)
    jitter = rng.uniform(-0.35, 0.35, 60)
    cuts = np.linspace(x.min() + 0.05, x.max() - 0.05, 300)

    def entropy(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

    def gain(cut, impurity):
        left = x <= cut
        share = left.mean()
        return (
            impurity(0.5)
            - share * impurity(y[left].mean())
            - (1 - share) * impurity(y[~left].mean())
        )  # noqa: E501

    by_entropy = np.array([gain(c, entropy) for c in cuts])
    by_gini = np.array([gain(c, lambda p: 2 * p * (1 - p)) for c in cuts])
    best = by_entropy.argmax()
    t = np.linspace(0, 1, 80)
    at = np.where(t < 0.75, 299 * t / 0.75, 299 + (best - 299) * (t - 0.75) / 0.25).astype(int)

    def draw(i, data, result):
        cut = cuts[at[i]]
        left = x <= cut
        for k, color in enumerate([BLUE, ORANGE]):
            dots(data, x[y == k], jitter[y == k], color, 50)
        data.axvline(cut, color=INK, lw=2.5)
        for side, place, align in [(left, 0.02, "left"), (~left, 0.98, "right")]:
            data.text(place, 0.92, f"entropy {abs(entropy(y[side].mean())):.2f}",
                      transform=data.transAxes, ha=align, weight="bold")  # fmt: skip
        label(data, f"Is x ≤ {cut:.1f}?", "feature x", "", (0, 10), (-0.8, 0.8))
        data.set_yticks([])
        top = i * 300 // 60 if i < 60 else 300
        result.plot(cuts[:top], by_entropy[:top], color=BLUE, label="entropy")
        result.plot(cuts[:top], by_gini[:top], color=AQUA, label="Gini")
        dots(result, cut, by_entropy[at[i]], ORANGE, 110, zorder=5)
        label(result, f"Information gain: {by_entropy[at[i]]:.2f} bits", "split position",
              "drop in impurity", (0, 10), (0, 1))  # fmt: skip
        result.legend(loc="upper left")

    return draw


@scene("decision-tree", frames=78)
def decision_tree():
    X, y = make_moons(200, noise=0.28, random_state=4)
    X_new, y_new = make_moons(3000, noise=0.28, random_state=5)
    leaves = np.array([1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 22])
    a, b, points = mesh((-1.8, 2.8), (-1.3, 1.8), 200)
    models = [DecisionTreeClassifier(max_leaf_nodes=max(n, 2), random_state=0,
                                     max_depth=None).fit(X, y) for n in leaves]  # fmt: skip
    maps = [m.predict(points) for m in models]
    train = np.array([1 - m.score(X, y) for m in models])
    test = np.array([1 - m.score(X_new, y_new) for m in models])
    maps[0], train[0], test[0] = np.zeros(len(points)), 0.5, 0.5  # one leaf: a single answer
    grown = np.array([1] + [m.get_n_leaves() for m in models[1:]])

    def draw(i, data, errors):
        k = min(i // 6, len(leaves) - 1)
        regions(data, a, b, maps[k])
        classes(data, X, y, 30)
        label(data, f"{grown[k]} leaves" if k else "1 leaf: no question asked yet", "x₁", "x₂",
              (-1.8, 2.8), (-1.3, 1.8))  # fmt: skip
        curve(errors, grown, train, k, BLUE, "training")
        curve(errors, grown, test, k, ORANGE, "new data")
        label(errors, "Error", "number of leaves", "share wrong", (0, grown[-1] + 1), (-0.02, 0.55))
        errors.legend(loc="upper right")

    return draw


def bumpy(x):
    return np.sin(x) + 0.4 * np.sin(2.7 * x)


@scene("bagging", frames=60)
def bagging():
    rng = np.random.default_rng(5)
    x = np.sort(rng.uniform(0, 7, 60))
    y = bumpy(x) + rng.normal(0, 0.45, 60)
    grid = np.linspace(0, 7, 400)
    trees = []
    for _ in range(60):
        pick = rng.integers(0, 60, 60)
        trees.append(DecisionTreeRegressor().fit(x[pick, None], y[pick]).predict(grid[:, None]))
    trees = np.array(trees)
    average = np.cumsum(trees, 0) / np.arange(1, 61)[:, None]
    error = ((average - bumpy(grid)) ** 2).mean(1)
    single = ((trees - bumpy(grid)) ** 2).mean()

    def draw(i, data, result):
        data.plot(x, y, "o", color=FAINT, ms=4)
        data.plot(grid, trees[i], color=ORANGE, lw=1, label="newest tree")
        data.plot(grid, bumpy(grid), color=INK, lw=1.3, label="truth")
        data.plot(grid, average[i], color=BLUE, lw=2.8, label="average")
        label(data, f"Average of {i + 1} tree{'s' * (i > 0)}", "x", "y", (0, 7), (-2.4, 3))
        data.legend(loc="upper right", ncols=3)
        result.axhline(single, color=ORANGE)
        result.text(60, single * 1.03, "a typical single tree", ha="right", color=SOFT)
        curve(result, np.arange(1, 61), error, i, BLUE)
        label(result, f"Error of the average: {error[i]:.3f}", "number of trees",
              "mean squared error", (0, 61), (0, max(single, error.max()) * 1.2))  # fmt: skip

    return draw


@scene("random-forest", frames=72)
def random_forest():
    X, y = make_moons(200, noise=0.3, random_state=6)
    X_new, y_new = make_moons(3000, noise=0.3, random_state=7)
    forest = RandomForestClassifier(200, max_features=1, random_state=0).fit(X, y)
    a, b, points = mesh((-1.9, 2.9), (-1.4, 1.9), 90)
    counts = np.unique(np.geomspace(1, 200, 14).astype(int))
    votes = np.cumsum([t.predict(points) for t in forest.estimators_], 0)
    test = np.cumsum([t.predict(X_new) for t in forest.estimators_], 0)
    size = np.arange(1, 201)
    error = ((test / size[:, None] > 0.5) != y_new).mean(1)

    def draw(i, data, result):
        n = counts[min(i // 5, len(counts) - 1)]
        data.contourf(a, b, (votes[n - 1] / n).reshape(a.shape), levels=np.linspace(0, 1, 11),
                      cmap=VOTES, zorder=0)  # fmt: skip
        classes(data, X, y, 28)
        label(data, f"Vote of {n} tree{'s' if n > 1 else ''}", "x₁", "x₂", (-1.9, 2.9), (-1.4, 1.9))
        curve(result, size, error, n - 1, ORANGE)
        result.set_xscale("log")
        result.set_xticks([1, 3, 10, 30, 100], [1, 3, 10, 30, 100])
        label(result, f"Error on new data: {error[n - 1]:.1%}", "number of trees", "share wrong",
              (0.9, 230), (0, error.max() * 1.15))  # fmt: skip

    return draw


@scene("adaboost", frames=72, panels=("2d",) * 3)
def adaboost():
    rng = np.random.default_rng(15)
    X = rng.uniform(-1, 1, (90, 2))
    y = np.where(X[:, 0] + X[:, 1] + 0.5 * np.sin(4 * X[:, 0]) > 0, 1, -1)
    weights, rounds = np.full(90, 1 / 90), []
    a, b, points = mesh((-1.1, 1.1), (-1.1, 1.1), 200)
    total, field = np.zeros(90), np.zeros(len(points))
    for _ in range(18):
        stump = DecisionTreeClassifier(max_depth=1).fit(X, y, sample_weight=weights)
        h = stump.predict(X)
        error = weights[h != y].sum()
        say = np.log((1 - error) / error) / 2
        total, field = total + say * h, field + say * stump.predict(points)
        rounds.append((weights, stump.tree_.feature[0], stump.tree_.threshold[0], say,
                       (field > 0).astype(int), (np.sign(total) != y).mean()))  # fmt: skip
        weights = weights * np.exp(-say * y * h)
        weights = weights / weights.sum()
    errors = np.array([r[-1] for r in rounds])

    def draw(i, data, together, result):
        k = min(i // 4, 17)
        w, feature, cut, say, area, _ = rounds[k]
        for side, color in [(-1, BLUE), (1, ORANGE)]:
            dots(data, *X[y == side].T, color, 90 * 30 * w[y == side])
        (data.axvline if feature == 0 else data.axhline)(cut, color=INK, lw=2.5, zorder=2 + feature)
        label(data, f"Stump {k + 1}, weight α = {say:.2f}", "x₁", "x₂", (-1.1, 1.1), (-1.1, 1.1))
        regions(together, a, b, area)
        classes(together, X, (y > 0).astype(int), 25)
        label(together, f"All {k + 1} together", "x₁", "", (-1.1, 1.1), (-1.1, 1.1))
        curve(result, np.arange(1, 19), errors, k, SOFT)
        label(result, f"Training error {errors[k]:.0%}", "stumps", "", (0, 19), (-0.01, 0.3))

    return draw


@scene("gradient-boosting", frames=90)
def gradient_boosting():
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(0, 7, 70))
    y = bumpy(x) + rng.normal(0, 0.15, 70)
    grid = np.linspace(0, 7, 400)
    model, line, steps = np.full(70, y.mean()), np.full(400, y.mean()), []
    for _ in range(30):
        tree = DecisionTreeRegressor(max_depth=2).fit(x[:, None], y - model)
        steps.append((line, y - model, tree.predict(grid[:, None])))
        model = model + 0.3 * tree.predict(x[:, None])
        line = line + 0.3 * tree.predict(grid[:, None])

    def draw(i, data, rest):
        k = i // 3
        line, residual, tree = steps[k]
        dots(data, x, y, FAINT, 30)
        data.plot(grid, line, color=BLUE, lw=2.8)
        label(data, f"Model: the average + {k} small tree{'s' * (k != 1)}", "x", "y",
              (0, 7), (-1.8, 1.9))  # fmt: skip
        rest.axhline(0, color=AXIS)
        rest.vlines(x, 0, residual, color=FAINT, lw=1)
        dots(rest, x, residual, INK, 26)
        rest.plot(grid, tree, color=ORANGE, lw=2.5, label="next tree")
        label(rest, f"What is left over: MSE {(residual**2).mean():.3f}", "x", "residual",
              (0, 7), (-1.8, 1.9))  # fmt: skip
        rest.legend(loc="upper right")

    return draw


@scene("early-stopping", frames=90)
def early_stopping():
    rng = np.random.default_rng(7)
    x, x_new = np.sort(rng.uniform(0, 7, 60)), rng.uniform(0, 7, 200)
    y, y_new = bumpy(x) + rng.normal(0, 0.45, 60), bumpy(x_new) + rng.normal(0, 0.45, 200)
    grid = np.linspace(0, 7, 400)
    model = GradientBoostingRegressor(learning_rate=0.1, n_estimators=300, max_depth=3)
    model.set_params(random_state=0).fit(x[:, None], y)
    lines = list(model.staged_predict(grid[:, None]))
    train = np.array([((p - y) ** 2).mean() for p in model.staged_predict(x[:, None])])
    valid = np.array([((p - y_new) ** 2).mean() for p in model.staged_predict(x_new[:, None])])
    best = valid.argmin()
    counts = np.unique(np.r_[np.geomspace(1, 300, 30).astype(int) - 1, best])
    size = np.arange(1, 301)

    def draw(i, data, errors):
        k = counts[min(i // 3, len(counts) - 1)]
        dots(data, x, y, FAINT, 30)
        data.plot(grid, bumpy(grid), color=INK, lw=1.3, label="truth")
        data.plot(grid, lines[k], color=BLUE, lw=2.5, label="model")
        label(data, f"Model with {k + 1} tree{'s' if k else ''}", "x", "y", (0, 7), (-2.4, 3))
        data.legend(loc="upper right", ncols=2)
        curve(errors, size, train, k, BLUE, "training")
        curve(errors, size, valid, k, ORANGE, "validation")
        if k >= best:
            errors.axvline(best + 1, color=AXIS, zorder=1)
            errors.text((best + 1) * 1.1, valid.max() * 0.72, f"stop at {best + 1}", color=SOFT)
        errors.set_xscale("log")
        errors.set_xticks([1, 3, 10, 30, 100, 300], [1, 3, 10, 30, 100, 300])
        label(errors, "Error", "number of trees", "mean squared error", (0.9, 340),
              (0, valid.max() * 1.25))  # fmt: skip
        errors.legend(loc="upper right")

    return draw


@scene("xgboost", frames=50)
def xgboost():
    positive, negative, penalty = 17, 3, 1.0
    grid = np.linspace(-1.5, 4, 200)

    def loss(w):
        return positive * np.log1p(np.exp(-w)) + negative * np.log1p(np.exp(w)) + penalty * w**2 / 2

    def derivatives(w):
        p = 1 / (1 + np.exp(-w))
        n = positive + negative
        return n * p - positive + penalty * w, n * p * (1 - p) + penalty

    newton, plain = [-1.0], [-1.0]
    for _ in range(3):
        g, h = derivatives(newton[-1])
        newton.append(newton[-1] - g / h)
        plain.append(plain[-1] - 0.05 * derivatives(plain[-1])[0])
    newton, plain = np.array(newton), np.array(plain)
    w = newton[-1]
    for _ in range(20):
        g, h = derivatives(w)
        w -= g / h
    best = loss(w)

    def draw(i, picture, result):
        at, k = between(newton, max(i - 6, 0), 12)
        g, h = derivatives(newton[k])
        parabola = loss(newton[k]) + g * (grid - newton[k]) + h * (grid - newton[k]) ** 2 / 2
        picture.plot(grid, loss(grid), color=INK, lw=2.5, label="true loss")
        picture.plot(grid, parabola, color=BLUE, label="parabola from g and h")
        dots(picture, newton[k], loss(newton[k]), INK, 80)
        height = loss(newton[k]) + g * (at - newton[k]) + h * (at - newton[k]) ** 2 / 2
        dots(picture, at, height, ORANGE, 130, zorder=5)
        label(picture, f"Step {k}: leaf value w = {newton[k]:.2f}", "leaf value w", "loss",
              (-1.5, 4), (5, 32))  # fmt: skip
        picture.legend(loc="upper right")
        for path, color, name in [(newton, BLUE, "g and h (Newton)"), (plain, ORANGE, "only g")]:
            curve(result, np.arange(4), loss(path) - best, k, color, name)
        result.set_yscale("log")
        label(result, "Distance to the best loss", "step", "loss − best loss", (-0.2, 3.3),
              (1e-12, 100))  # fmt: skip
        result.legend(loc="lower left")

    return draw


@scene("permutation-importance", frames=80, widths=(1, 1.2))
def permutation_importance():
    rng = np.random.default_rng(9)
    names = ["income", "age", "debt", "shoe size"]
    X = rng.normal(size=(1200, 4))
    y = (1.6 * X[:, 0] + 0.5 * X[:, 1] - 1.0 * X[:, 2] + rng.normal(0, 0.6, 1200) > 0).astype(int)
    A, B, y_a, y_b = train_test_split(X, y, random_state=0)
    forest = RandomForestClassifier(100, random_state=0, n_jobs=1).fit(A, y_a)
    base = forest.score(B, y_b)
    drops, views = np.zeros((4, 15)), np.zeros((4, 15, 24))
    for j in range(4):
        for r in range(15):
            shuffled = B.copy()
            shuffled[:, j] = rng.permutation(B[:, j])
            drops[j, r] = base - forest.score(shuffled, y_b)
            views[j, r] = shuffled[:24, j]
    ramp = LinearSegmentedColormap.from_list("ramp", ["#16243a", "#a9cbff"])

    def draw(i, table, result):
        j, r = divmod(min(i, 79), 20)
        r = min(r, 14)
        rows = B[:24].copy()
        rows[:, j] = views[j, r]
        table.imshow(rows, cmap=ramp, aspect="auto", vmin=-2.2, vmax=2.2)
        table.add_patch(Rectangle(
            (j - 0.5, -0.5), 1, 24, fill=False, ec=ORANGE, lw=4, clip_on=False))  # fmt: skip
        label(table, f"Shuffling “{names[j]}”", "", "rows of the test set")
        table.set_xticks(range(4), names)
        table.set_yticks([])
        table.grid(False)
        shown = [drops[k].mean() if k < j else drops[j, : r + 1].mean() if k == j else 0
                 for k in range(4)]  # fmt: skip
        result.barh(range(4), shown, 0.5, color=[ORANGE if k == j else BLUE for k in range(4)])
        for k in range(j + 1):
            result.text(max(shown[k], 0) + 0.004, k, f"{shown[k]:+.3f}", va="center")
        label(result, f"Accuracy lost (from {base:.2f})", "drop in accuracy", "",
              (-0.01, drops.mean(1).max() * 1.25), (3.5, -0.5))  # fmt: skip
        result.set_yticks(range(4), names)
        result.grid(axis="y", visible=False)

    return draw
