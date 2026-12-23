"""Chapter 2: linear models."""

import numpy as np
from matplotlib.patches import Rectangle

from computed.scene import (
    AQUA,
    AXIS,
    BLUE,
    CLASSES,
    DARK,
    INK,
    ORANGE,
    SOFT,
    classes,
    curve,
    dots,
    label,
    mesh,
    regions,
    scene,
    smooth,
)  # fmt: skip


@scene("linear-regression", frames=60)
def linear_regression():
    rng = np.random.default_rng(2)
    x = np.array([0.8, 2, 3.1, 4.3, 5.4, 6.6, 7.7])
    y = 0.75 * x + 1.5 + rng.normal(0, 0.9, 7)
    A = np.c_[x, np.ones(7)]
    z = (x - x.mean()) / x.std()  # scaled, so that both parameters learn at the same speed
    slope, level, path = -0.35 * x.std(), 6.5 - 0.35 * x.mean(), []
    for _ in range(60):
        path.append((slope / x.std(), level - slope * x.mean() / x.std()))
        error = slope * z + level - y
        slope, level = slope - 0.08 * (error * z).mean(), level - 0.08 * error.mean()
    path = np.array(path)
    loss = ((path @ A.T - y) ** 2).mean(1)

    def draw(i, data, result):
        w, b = path[i]
        for xi, yi in zip(x, y, strict=True):
            error = yi - (w * xi + b)
            left = xi if error < 0 else xi - abs(error)  # keep the square off the line
            data.add_patch(Rectangle((left, min(yi, yi - error)), abs(error), abs(error),
                                     fc=ORANGE, alpha=0.25, ec=ORANGE))  # fmt: skip
        data.plot([-1, 13], [b - w, b + 13 * w], color=BLUE, lw=2.5)
        dots(data, x, y, INK, 55)
        label(data, f"ŷ = {w:.2f}x + {b:.2f}", "x", "y")
        data.set_aspect("equal", adjustable="box")
        data.set(xlim=(-1, 12), ylim=(-0.5, 9.5))
        curve(result, np.arange(60), loss, i, ORANGE)
        label(result, f"Average area of the squares: {loss[i]:.2f}", "gradient step",
              "mean squared error", (0, 60), (0, loss[0] * 1.05))  # fmt: skip

    return draw


@scene("linear-regression-by-hand", frames=120, panels=("2d",) * 3, widths=(1, 1.5, 0.72))
def linear_regression_by_hand():
    x, y, rate = np.array([1.0, 2, 3, 4]), np.array([3.0, 4, 7, 8]), 0.02
    path = [np.zeros(2)]
    for _ in range(1000):
        rest = y - path[-1][0] * x - path[-1][1]
        path.append(path[-1] + rate * 2 * np.array([(rest * x).mean(), rest.mean()]))
    shown = [0, 1, 2, 3, 4, 5, 10, 100, 1000]
    path = np.array(path)[shown]
    loss = ((y - path[:, :1] * x - path[:, 1:]) ** 2).mean(1)
    first, each = 74, 5  # the frame of the first move, and the frames per shown step after it

    def number(v):
        return f"{v + 0:.2f}".replace("-0.00", "0.00").replace("-", "−")

    def draw(i, data, table, result):
        k = 0 if i < first else min((i - first) // each + 1, len(shown) - 1)
        moved = smooth((i - first - each * (k - 1) + 1) / 3) if k else 1
        w, b = path[k] if not k else path[k - 1] + (path[k] - path[k - 1]) * moved
        data.vlines(x, y, w * x + b, color=ORANGE, lw=2.5)
        data.plot([0, 5], [b, 5 * w + b], color=BLUE, lw=2.5)
        dots(data, x, y, INK, 55)
        label(data, f"After step {shown[k]:,}", "x", "y", (0, 5), (-0.7, 10))

        w, b = path[k]  # the table always shows whole steps
        guess = w * x + b
        rest = y - guess
        slope_w, slope_b = -2 * (rest * x).mean(), -2 * rest.mean()

        def say(at, row, text, color=INK, since=0, ha="right", **more):
            if i >= since:
                table.text(at, 10.6 - row, text, color=color, ha=ha, fontsize=9.5, **more)

        columns = [
            (0.2, "x", x, SOFT, 0), (1.3, "y", y, INK, 0), (3.1, "ŷ", guess, BLUE, 5),
            (5.2, "y − ŷ", rest, ORANGE, 25), (7.5, "squared", rest**2, ORANGE, 32),
            (10, "(y − ŷ)·x", rest * x, AQUA, 49),
        ]  # fmt: skip
        for at, name, values, color, since in columns:
            say(at, 0, name, SOFT, since)
            for row, v in enumerate(values):
                whole = name in "xy"
                say(at, row + 1, f"{v:.0f}" if whole else number(v), color, since + (not whole) * row)
        table.plot([-0.6, 10.1], [6.3, 6.3], color=AXIS, lw=1, clip_on=False)
        say(-0.6, 5, "mean", SOFT, 38, "left")
        say(5.2, 5, number(rest.mean()), ORANGE, 49)
        say(7.5, 5, number(loss[k]), INK, 38, weight="bold")
        say(10, 5, number((rest * x).mean()), AQUA, 52)
        say(7.5, 5.85, "↑ loss", SOFT, 38)
        lines = [
            (f"slope for w = −2 · {number((rest * x).mean())} = {number(slope_w)}", AQUA, 55),
            (f"slope for b = −2 · {number(rest.mean())} = {number(slope_b)}", ORANGE, 59),
            (f"new w = {number(w)} − 0.02 · ({number(slope_w)}) = {number(w - rate * slope_w)}", BLUE, 67),
            (f"new b = {number(b)} − 0.02 · ({number(slope_b)}) = {number(b - rate * slope_b)}", BLUE, 70),
        ]  # fmt: skip
        for row, (text, color, since) in enumerate(lines):
            say(-0.6, 7.1 + row * 1.05, text, color, since, "left")
        label(table, f"ŷ = {number(w)}·x + {number(b)}", xlim=(0, 10), ylim=(0, 11), ticks=False)
        for side in ("left", "bottom"):
            table.spines[side].set_visible(False)

        if i >= 38:
            curve(result, np.arange(len(shown)), loss, k, ORANGE)
        label(result, f"Loss: {number(loss[k])}" if i >= 38 else "Loss", "step", "mean squared error",
              (-0.5, 8.5), (0, 37))  # fmt: skip
        result.set_xticks([0, 2, 4, 6, 8], ["0", "2", "4", "10", "1000"])

    return draw


@scene("least-squares-derivation", frames=100, panels=("2d",) * 3)
def least_squares_derivation():
    x, y = np.array([1.0, 2, 3, 4]), np.array([3.0, 4, 7, 8])

    def loss(w, b):
        return ((y - np.multiply.outer(w, x) - np.multiply.outer(b, np.ones(4))) ** 2).mean(-1)

    def best_b(w):
        return y.mean() - w * x.mean()

    bs, ws = np.linspace(-1, 7, 60), np.linspace(-0.2, 3.8, 60)

    def number(v):
        return f"{v + 0:.2f}".replace("-0.00", "0.00").replace("-", "−")

    def draw(i, data, over_b, over_w):
        w = 0.6 + 1.2 * smooth((i - 48) / 34)
        b = best_b(w) * (smooth((i - 8) / 28) if i < 48 else 1)
        rest = y - w * x - b
        data.vlines(x, y, w * x + b, color=ORANGE, lw=2.5)
        data.plot([0, 5], [b, 5 * w + b], color=BLUE, lw=2.5)
        dots(data, x, y, INK, 55)
        label(data, f"ŷ = {number(w)}·x + {number(b)}", "x", "y", (0, 5), (-0.7, 10))

        over_b.plot(bs, loss(np.full(60, w), bs), color=AXIS)
        slope = -2 * rest.mean()
        reach = np.array([-1.0, 1.0])
        over_b.plot(b + reach, loss(w, b) + slope * reach, color=ORANGE, lw=2.5)
        dots(over_b, b, loss(w, b), BLUE, 90, zorder=5)
        label(over_b, f"Slope for b: {number(slope)}", "b, with w held still", "loss", (-1, 7), (-1, 20))

        if i >= 40:  # b is always the best one for its w here
            over_w.plot(ws, loss(ws, best_b(ws)), color=AXIS)
            slope = -2 * (rest * x).mean()
            reach = np.array([-0.45, 0.45])
            over_w.plot(w + reach, loss(w, b) + slope * reach, color=ORANGE, lw=2.5)
            dots(over_w, w, loss(w, b), BLUE, 90, zorder=5)
        label(over_w, f"Slope for w: {number(slope)}" if i >= 40 else "Slope for w", "w, with the best b for it",
              "loss", (-0.2, 3.8), (-0.3, 5))  # fmt: skip

    return draw


@scene("maximum-likelihood", frames=80)
def maximum_likelihood():
    x = np.array([2.1, 3.0, 3.4, 3.9, 4.2, 4.6, 5.0, 5.9])
    best, sigma = x.mean(), x.std()
    t = np.linspace(0, 1, 80)
    mu = np.where(t < 0.7, 0.8 + (7.2 - 0.8) * t / 0.7, 0)
    back = t >= 0.7
    mu[back] = 7.2 + (best - 7.2) * (t[back] - 0.7) / 0.3
    grid = np.linspace(0, 8, 81)

    def pdf(x, mu):
        return np.exp(-((x - mu) ** 2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

    def total(mu):
        return np.log(pdf(x, np.atleast_1d(mu)[:, None])).sum(1)

    def draw(i, data, result):
        data.fill_between(grid, pdf(grid, mu[i]), color=BLUE, alpha=0.12, lw=0)
        data.plot(grid, pdf(grid, mu[i]), color=BLUE)
        data.vlines(x, 0, pdf(x, mu[i]), color=ORANGE, lw=2.5)
        dots(data, x, np.zeros(8), INK, 60, clip_on=False)
        label(data, f"Bell curve centered on μ = {mu[i]:.2f}", "x", "density", (0, 8), (0, 0.45))
        seen = mu[: i + 1]
        result.plot(np.sort(seen), total(np.sort(seen)), color=BLUE)
        dots(result, mu[i], total(mu[i]), ORANGE, 110, zorder=5)
        if i == 79:
            result.annotate("peak = the mean of the data", (best, total(best)[0]), (0, -110),
                            textcoords="offset points", ha="center")  # fmt: skip
        label(result, "How well it explains all points", "center μ", "log-likelihood",
              (0, 8), (-60, 0))  # fmt: skip

    return draw


@scene("ridge-lasso", frames=80)
def ridge_lasso():
    center, H = np.array([2.0, 1.1]), np.array([[1.0, 0.35], [0.35, 1.0]])
    a, b = np.meshgrid(np.linspace(-1.6, 3.4, 150), np.linspace(-1.6, 2.4, 150))

    def loss(w1, w2):
        d1, d2 = w1 - center[0], w2 - center[1]
        return H[0, 0] * d1**2 + 2 * H[0, 1] * d1 * d2 + H[1, 1] * d2**2

    Z = loss(a, b)
    angle = np.linspace(0, 2 * np.pi, 7201)
    circle = np.c_[np.cos(angle), np.sin(angle)]
    diamond = circle / np.abs(circle).sum(1, keepdims=True)
    budgets = np.linspace(1, 0.25, 80)
    cases = []
    for name, shape, size in [("Ridge", circle, 2.15), ("Lasso", diamond, 2.9)]:
        edges = budgets[:, None, None] * size * shape
        at = np.array([e[loss(*e.T).argmin()] for e in edges])
        cases.append((name, edges, at))

    def draw(i, *axes):
        for ax, (name, edges, at) in zip(axes, cases, strict=True):
            ax.axhline(0, color=AXIS, lw=1)
            ax.axvline(0, color=AXIS, lw=1)
            ax.contour(a, b, Z, levels=[0.05, 0.4, 1.1, 2.2, 3.7], colors=AXIS, linewidths=0.8)
            if loss(*at[i]) > 0.01:
                ax.contour(a, b, Z, levels=[loss(*at[i])], colors=ORANGE, linewidths=1.8)
            ax.fill(*edges[i].T, color=BLUE, alpha=0.18, lw=0)
            ax.plot(*edges[i].T, color=BLUE)
            ax.plot(*center, "+", color=INK, ms=11, mew=2)
            ax.plot(*at[: i + 1].T, color=INK, lw=1.2)
            dots(ax, *at[i], ORANGE, 100, zorder=5)
            w1, w2 = np.where(np.abs(at[i]) < 0.005, 0, at[i])
            zero = " exactly" if w2 == 0 else ""
            label(ax, f"{name}: w₁ = {w1:.2f}, w₂ = {w2:.2f}{zero}", "w₁", "w₂",
                  (-1.6, 3.4), (-1.6, 2.4))  # fmt: skip
            ax.set_aspect("equal")
            ax.grid(False)
        axes[0].annotate("best fit without a limit", center, (0, 10), textcoords="offset points",
                         ha="center", fontsize=10)  # fmt: skip

    return draw


@scene("perceptron", frames=90)
def perceptron():
    rng = np.random.default_rng(12)
    X = np.r_[rng.normal((-1.1, -0.7), 0.6, (25, 2)), rng.normal((1.1, 0.9), 0.6, (25, 2))]
    y = np.repeat([-1, 1], 25)
    direction = np.array([1.1, 0.8])
    keep = np.abs(X @ direction) > 0.35
    keep &= np.sign(X @ direction) == y
    X, y = X[keep], y[keep]
    w, b = np.array([-0.6, 1.4]), 0.8
    states = []
    while True:
        wrong = np.flatnonzero(y * (X @ w + b) <= 0)
        pick = rng.choice(wrong) if len(wrong) else None
        states.append((w, b, len(wrong), pick))
        if pick is None:
            break
        w, b = w + 0.06 * y[pick] * X[pick], b + 0.06 * y[pick]
    mistakes = np.array([s[2] for s in states])
    a, c, points = mesh((-3, 3), (-3, 3))

    def draw(i, data, result):
        k = min(i * len(states) // 84, len(states) - 1)
        w, b, _, pick = states[k]
        regions(data, a, c, (points @ w + b > 0).astype(int))
        classes(data, X, (y > 0).astype(int))
        if pick is not None:
            dots(data, *X[pick], "none", 260, zorder=4)
            data.scatter(*X[pick], s=230, facecolors="none", edgecolors=INK, linewidths=2, zorder=6)
        label(data, "Circled mistake turns the line" if pick is not None else "No mistakes left",
              "x₁", "x₂", (-3, 3), (-3, 3))  # fmt: skip
        curve(result, np.arange(len(states)), mistakes, k, ORANGE)
        label(result, f"Mistakes after {k} update{'s' * (k != 1)}: {mistakes[k]}", "update",
              "misclassified points", (-0.3, len(states)), (-1, mistakes.max() + 2))  # fmt: skip

    return draw


@scene("logistic-regression", frames=70)
def logistic_regression():
    rng = np.random.default_rng(8)
    x = np.sort(rng.uniform(0, 10, 28))
    y = (rng.uniform(size=28) < 1 / (1 + np.exp(-1.4 * (x - 5)))).astype(int)
    z = x - 5
    w, b, path = -0.25, 0.8, []
    for _ in range(70):
        path.append((w, b))
        for _ in range(3):
            error = 1 / (1 + np.exp(-(w * z + b))) - y
            w, b = w - 0.06 * (error * z).mean(), b - 0.3 * error.mean()
    path = np.array(path)
    grid = np.linspace(0, 10, 200)

    def probability(x, w, b):
        return 1 / (1 + np.exp(-(w * (x - 5) + b)))

    p = np.array([probability(x, *step) for step in path])
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(1)

    def draw(i, data, result):
        data.vlines(x, y, p[i], color=ORANGE, lw=1.5, alpha=0.7)
        data.plot(grid, probability(grid, *path[i]), color=BLUE, lw=2.5)
        dots(data, x, y, INK)
        label(data, "Predicted probability of passing", "hours studied", "", (0, 10), (-0.08, 1.08))
        data.set_yticks([0, 0.5, 1], ["0 (failed)", "0.5", "1 (passed)"], rotation=90, va="center")
        curve(result, np.arange(70) * 3, loss, i, ORANGE)
        label(result, f"Log loss: {loss[i]:.2f}", "gradient step", "log loss", (0, 210),
              (0, loss[0] * 1.08))  # fmt: skip

    return draw


@scene("softmax-regression", frames=60, panels=("2d",) * 3)
def softmax_regression():
    rng = np.random.default_rng(9)
    centers = [(-1.5, -0.8), (1.6, -0.6), (0.1, 1.6)]
    X = np.vstack([rng.normal(c, 0.65, (30, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 30)
    A, target = np.c_[X, np.ones(90)], np.eye(3)[y]

    def softmax(s):
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    W = np.array([[0.2, -0.8, 0.6], [1.0, 0.1, -0.9], [0.3, 0.1, 0.0]])
    states, loss = [], []
    for _ in range(60):
        P = softmax(A @ W)
        states.append(W)
        loss.append(-np.log(P[np.arange(90), y]).mean())
        W = W - 0.25 * A.T @ (P - target) / 90
    loss = np.array(loss)
    a, b, points = mesh((-3.5, 3.5), (-3, 3.5))
    probe = np.array([[0.1, 0.4, 1.0]])

    def draw(i, data, bars, result):
        regions(data, a, b, (np.c_[points, np.ones(len(points))] @ states[i]).argmax(1))
        classes(data, X, y, 30)
        data.plot(*probe[0, :2], "*", color=INK, ms=16, mec=DARK, zorder=6)
        label(data, "Most probable class", "x₁", "x₂", (-3.5, 3.5), (-3, 3.5))
        p = softmax(probe @ states[i])[0]
        bars.bar(["A", "B", "C"], p, color=CLASSES, width=0.55)
        for k in range(3):
            bars.text(k, p[k] + 0.02, f"{p[k]:.2f}", ha="center")
        label(bars, "Probabilities at the star", "class", "", None, (0, 1.08))
        bars.grid(axis="x", visible=False)
        curve(result, np.arange(60), loss, i, SOFT)
        label(result, f"Cross-entropy: {loss[i]:.2f}", "gradient step", "", (0, 60),
              (0, loss[0] * 1.08))  # fmt: skip

    return draw
