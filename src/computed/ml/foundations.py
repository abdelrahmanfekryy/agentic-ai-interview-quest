"""Chapter 1: what learning is, and how to tell whether it worked."""

import numpy as np
from matplotlib.patches import Rectangle
from sklearn.linear_model import LogisticRegression

from computed.scene import (
    AQUA,
    AXIS,
    BLUE,
    DARK,
    FAINT,
    INK,
    ORANGE,
    SOFT,
    between,
    curve,
    dots,
    label,
    scene,
)


@scene("loss-minimization", frames=90)
def loss_minimization():
    rng = np.random.default_rng(1)
    x = np.linspace(-2, 2, 14)
    y = 0.9 * x + rng.normal(0, 0.45, 14)
    y -= y.mean()
    best = (x @ y) / (x @ x)
    t = np.linspace(0, 1, 90)
    w = best + 2 * np.cos(3 * np.pi * t) * (1 - t) ** 1.3
    grid = np.linspace(best - 2.2, best + 2.2, 100)

    def loss(w):
        return ((y - np.outer(np.atleast_1d(w), x)) ** 2).mean(1)

    def draw(i, data, bowl):
        data.vlines(x, y, w[i] * x, color=ORANGE, lw=2)
        data.plot([-2.3, 2.3], [-2.3 * w[i], 2.3 * w[i]], color=BLUE, lw=2.5)
        dots(data, x, y, INK)
        label(data, f"The model: slope w = {w[i]:.2f}", "x", "y", (-2.3, 2.3), (-4, 4))
        bowl.plot(grid, loss(grid), color=AXIS)
        dots(bowl, w[i], loss(w[i]), ORANGE, 130)
        label(bowl, f"Its loss: {loss(w[i])[0]:.2f}", "slope w", "mean squared error", None, (0, 9))

    return draw


@scene("gradient-descent", frames=78, panels=("2d",) * 3)
def gradient_descent():
    rates = [(0.1, "too small: slow"), (0.7, "good"), (2.1, "too large: diverges")]
    paths = [-2.5 * (1 - rate) ** np.arange(11) for rate, _ in rates]
    grid = np.linspace(-7, 7, 100)

    def draw(i, *axes):
        for ax, (rate, verdict), path in zip(axes, rates, paths, strict=True):
            w, step = between(path, min(i, 70), 7)
            ax.plot(grid, grid**2 / 2, color=AXIS)
            seen = path[: step + 1]
            ax.plot(seen, seen**2 / 2, color=BLUE, lw=1.2, marker="o", ms=4)
            slope = np.array([-1.3, 1.3])
            ax.plot(w + slope, w**2 / 2 + w * slope, color=ORANGE, lw=2)
            dots(ax, w, w**2 / 2, ORANGE, 110, zorder=5)
            label(ax, f"η = {rate}: {verdict}", "parameter w", "", (-7, 7), (-1.5, 24))
        axes[0].set_ylabel("loss")

    return draw


@scene("sgd", frames=81, panels=("2d",) * 3)
def sgd():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 200)
    y = 1.5 * x + 0.5 + rng.normal(0, 1.2, 200)
    paths = []
    for size in (200, 16, 1):
        w = np.array([-1.5, -2.0])
        path = [w]
        for _ in range(80):
            pick = rng.choice(200, size, replace=False)
            error = w[0] * x[pick] + w[1] - y[pick]
            w = w - 0.05 * 2 * np.array([(error * x[pick]).mean(), error.mean()])
            path.append(w)
        paths.append(np.array(path))
    a, b = np.meshgrid(np.linspace(-2.2, 3.2, 60), np.linspace(-2.7, 2.2, 60))
    loss = ((a[..., None] * x + b[..., None] - y) ** 2).mean(-1)
    best = np.linalg.lstsq(np.c_[x, np.ones(200)], y, rcond=None)[0]
    names = ["Batch: all 200 rows", "Mini-batch: 16 rows", "Stochastic: 1 row"]

    def draw(i, *axes):
        for ax, path, name in zip(axes, paths, names, strict=True):
            ax.contour(a, b, loss, levels=loss.min() + np.array([0.1, 0.6, 2, 4.5, 8, 13]),
                       colors=AXIS, linewidths=1)  # fmt: skip
            ax.plot(*best, "+", color=INK, ms=12, mew=2)
            ax.plot(*path[: i + 1].T, color=BLUE, lw=1.6)
            dots(ax, *path[i], ORANGE, 80, zorder=5)
            label(ax, name, "weight w")
            ax.grid(False)
            ax.text(0.03, 0.04, f"{i} updates", transform=ax.transAxes, color=SOFT)
        axes[0].set_ylabel("intercept b")

    return draw


@scene("feature-scaling", frames=100)
def feature_scaling():
    a, b = np.meshgrid(np.linspace(-5, 5, 80), np.linspace(-3, 3, 80))
    cases = []
    for curvature, rate, name in [((1, 25), 0.075, "Raw"), ((1, 1), 0.5, "Scaled")]:
        h = np.array(curvature)
        path = np.array([4.5, 2.0]) * (1 - rate * h) ** np.arange(25)[:, None]
        cases.append((name, (h[0] * a**2 + h[1] * b**2) / 2, h, path))

    def draw(i, *axes):
        for ax, (name, loss, h, path) in zip(axes, cases, strict=True):
            at, step = between(path, i, 4)
            top = (h * path[0] ** 2).sum() / 2
            ax.contour(a, b, loss, levels=top * np.array([0.02, 0.1, 0.25, 0.5, 0.85, 1.3]),
                       colors=AXIS, linewidths=1)  # fmt: skip
            ax.plot(*np.vstack([path[: step + 1], at]).T, color=BLUE, lw=1.6, marker="o", ms=3)
            dots(ax, *at, ORANGE, 90, zorder=5)
            left = (h * at**2).sum() / 2 / top
            label(ax, f"{name} features: {left:.1%} of loss left", "weight 1", "weight 2")
            ax.grid(False)
            ax.text(0.03, 0.04, f"step {step}", transform=ax.transAxes, color=SOFT)

    return draw


def wave(x):
    return np.sin(1.5 * np.pi * x)


@scene("overfitting", frames=84)
def overfitting():
    rng = np.random.default_rng(4)
    x, x_new = np.sort(rng.uniform(-1, 1, 18)), rng.uniform(-0.97, 0.97, 60)
    y, y_new = wave(x) + rng.normal(0, 0.3, 18), wave(x_new) + rng.normal(0, 0.3, 60)
    degrees = np.arange(1, 15)
    grid = np.linspace(-1, 1, 300)
    fits = [np.polynomial.Chebyshev.fit(x, y, d, domain=[-1, 1]) for d in degrees]
    train = np.array([((f(x) - y) ** 2).mean() for f in fits])
    valid = np.array([((f(x_new) - y_new) ** 2).mean() for f in fits])
    best = degrees[valid.argmin()]

    def draw(i, data, errors):
        k = min(i // 6, 13)
        data.plot(grid, wave(grid), color=FAINT, label="truth")
        data.plot(grid, fits[k](grid), color=BLUE, lw=2.5, label="model")
        dots(data, x, y, INK)
        label(data, f"Polynomial of degree {degrees[k]}", "x", "y", (-1.03, 1.03), (-2.2, 2.2))
        data.legend(loc="upper right", ncols=2)
        curve(errors, degrees, train, k, BLUE, "training")
        curve(errors, degrees, valid, k, ORANGE, "validation")
        if degrees[k] >= best:
            errors.axvline(best, color=AXIS, zorder=1)
            errors.text(best + 0.2, 0.013, "best", color=SOFT)
        errors.set_yscale("log")
        label(errors, "Error", "degree", "mean squared error", (0.5, 14.5), (0.01, 10))
        errors.legend(loc="upper left")

    return draw


@scene("regularization", frames=84)
def regularization():
    rng = np.random.default_rng(4)
    x, x_new = np.sort(rng.uniform(-1, 1, 18)), rng.uniform(-0.97, 0.97, 60)
    y, y_new = wave(x) + rng.normal(0, 0.3, 18), wave(x_new) + rng.normal(0, 0.3, 60)
    grid = np.linspace(-1, 1, 300)
    prices = np.geomspace(1e-5, 1e3, 28)

    def table(at):
        return np.polynomial.chebyshev.chebvander(at, 12)

    X, free = table(x), np.eye(13)
    free[0, 0] = 0  # the intercept is not penalized
    weights = [np.linalg.solve(X.T @ X + price * free, X.T @ y) for price in prices]
    train = np.array([((X @ w - y) ** 2).mean() for w in weights])
    valid = np.array([((table(x_new) @ w - y_new) ** 2).mean() for w in weights])
    best = prices[valid.argmin()]

    def draw(i, data, errors):
        k = min(i // 3, len(prices) - 1)
        data.plot(grid, wave(grid), color=FAINT, label="truth")
        data.plot(grid, table(grid) @ weights[k], color=BLUE, lw=2.5, label="model")
        dots(data, x, y, INK)
        size = (weights[k][1:] ** 2).sum()
        label(data, f"Degree 12, sum of squared weights: {size:.3g}", "x", "y",
              (-1.03, 1.03), (-2.2, 2.2))  # fmt: skip
        data.legend(loc="upper right", ncols=2)
        curve(errors, prices, train, k, BLUE, "training")
        curve(errors, prices, valid, k, ORANGE, "validation")
        if prices[k] >= best:
            errors.axvline(best, color=AXIS, zorder=1)
        errors.set_xscale("log")
        errors.set_xticks([1e-4, 1e-2, 1, 100], ["0.0001", "0.01", "1", "100"])
        label(errors, "Error", "λ, the price of large weights", "mean squared error",
              (5e-6, 2e3), (0, valid.max() * 1.45))  # fmt: skip
        errors.legend(loc="upper left")

    return draw


@scene("bias-variance", frames=60, panels=("2d",) * 3)
def bias_variance():
    rng = np.random.default_rng(5)
    grid = np.linspace(-1, 1, 150)
    x = np.linspace(-1, 1, 20)
    samples = [wave(x) + rng.normal(0, 0.35, 20) for _ in range(60)]
    cases = [
        (d, name, np.array([np.polynomial.Chebyshev.fit(x, y, d)(grid) for y in samples]))
        for d, name in [(1, "Too simple"), (5, "About right"), (14, "Too flexible")]
    ]

    def draw(i, *axes):
        for ax, (degree, name, fits) in zip(axes, cases, strict=True):
            seen = fits[: i + 1]
            ax.plot(grid, seen.T, color=BLUE, lw=0.8, alpha=0.25)
            ax.plot(grid, wave(grid), color=INK, lw=2, label="truth")
            ax.plot(grid, seen.mean(0), color=ORANGE, lw=2.5, label="average model")
            bias = ((fits.mean(0) - wave(grid)) ** 2).mean()
            label(ax, f"{name} (degree {degree})", "x", "", (-1, 1), (-2.4, 2.4))
            if i > 40:
                ax.text(0.04, 0.05, f"bias² {bias:.2f}, variance {fits.var(0).mean():.2f}",
                        transform=ax.transAxes, weight="bold")  # fmt: skip
        axes[0].legend(loc="upper left")

    return draw


@scene("cross-validation", frames=60)
def cross_validation():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(100, 3))
    y = (X @ [1.2, -0.8, 0.4] + rng.normal(0, 1, 100) > 0).astype(int)
    folds = np.arange(100) // 20
    scores = np.array(
        [
            LogisticRegression()
            .fit(X[folds != k], y[folds != k])
            .score(X[folds == k], y[folds == k])
            for k in range(5)
        ]
    )

    def draw(i, plan, result):
        now = min(i // 10, 5)
        for row in range(min(now + 1, 5)):
            for k in range(5):
                color = ORANGE if k == row else BLUE
                plan.add_patch(Rectangle((k + 0.03, 4 - row + 0.1), 0.94, 0.8, fc=color,
                                         alpha=1 if row == now or now == 5 else 0.45))  # fmt: skip
                plan.text(k + 0.5, 4.5 - row, "validate" if k == row else "train", color=DARK,
                          ha="center", va="center", fontsize=10)  # fmt: skip
        label(plan, "Every row is used for validation once", "fold of the data", "round",
              (0, 5), (0, 5))  # fmt: skip
        plan.set_xticks(np.arange(5) + 0.5, range(1, 6))
        plan.set_yticks(np.arange(5) + 0.5, range(5, 0, -1))
        plan.grid(False)
        done = min(now + 1, 5)
        dots(result, np.arange(1, done + 1), scores[:done], ORANGE, 90)
        mean, spread = scores[:done].mean(), scores[:done].std(ddof=1) if done > 1 else 0
        result.axhline(mean, color=INK)
        result.axhspan(mean - spread, mean + spread, color=BLUE, alpha=0.12, lw=0)
        margin = f" ± {spread:.2f}" if done > 1 else ""
        label(result, f"Mean accuracy {mean:.2f}{margin}", "round", "accuracy",
              (0.5, 5.5), (0.5, 1))  # fmt: skip

    return draw


@scene("data-leakage", frames=60, panels=("2d",))
def data_leakage():
    rng = np.random.default_rng(7)
    counts = np.unique(np.geomspace(10, 5000, 12).astype(int))
    y = np.repeat([0, 1], 25)
    folds = np.tile(np.arange(5), 10)

    def top(X, y):
        gap = X[y == 1].mean(0) - X[y == 0].mean(0)
        return np.argsort(-np.abs(gap / X.std(0)))[:10]

    def accuracy(X, leak):
        chosen, right = top(X, y), []
        for k in range(5):
            rows = folds != k
            columns = chosen if leak else top(X[rows], y[rows])
            A, B = X[rows][:, columns], X[~rows][:, columns]
            far = [((B - A[y[rows] == c].mean(0)) ** 2).sum(1) for c in (0, 1)]
            right.append(((far[1] < far[0]) == y[~rows]).mean())
        return np.mean(right)

    data = [[rng.normal(size=(50, n)) for _ in range(40)] for n in counts]
    wrong = np.array([np.mean([accuracy(X, True) for X in sets]) for sets in data])
    fair = np.array([np.mean([accuracy(X, False) for X in sets]) for sets in data])

    def draw(i, ax):
        k = min(i // 5, len(counts) - 1)
        ax.axhline(0.5, color=AXIS)
        ax.text(10.5, 0.45, "the truth: labels are coin flips, 50%", color=SOFT)
        curve(ax, counts, wrong, k, ORANGE, "features chosen on all rows, then cross-validated")
        curve(ax, counts, fair, k, AQUA, "features chosen again inside every fold")
        ax.annotate(f"{wrong[k]:.0%}", (counts[k], wrong[k]), (0, 10), weight="bold",
                    textcoords="offset points", ha="center")  # fmt: skip
        ax.set_xscale("log")
        label(ax, "Predicting random labels from random features (50 rows, 10 features kept)",
              "random features to choose from", "cross-validated accuracy",
              (9, 6500), (0.3, 1.08))  # fmt: skip
        ax.legend(loc="upper left")

    return draw
