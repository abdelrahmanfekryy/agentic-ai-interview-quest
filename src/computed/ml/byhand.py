"""The "number by number" scenes: a few points, a table with every number, and the picture that belongs to it.

Each scene goes through a list of states (guesses, rounds or steps). The columns of the first state appear one
after the other; after that the table jumps from state to state, and the picture glides along.
"""

import numpy as np

from computed.scene import AQUA, AXIS, BLUE, INK, ORANGE, SOFT, curve, dots, label, scene, smooth

WIDE = (1, 1.45)  # a picture and its table
THREE = (1, 1.5, 0.72)  # a picture, its table and a curve


def number(v):
    if isinstance(v, str):
        return v
    if isinstance(v, int | np.integer):
        return str(v).replace("-", "−")
    return f"{v + 0:.2f}".replace("-0.00", "0.00").replace("-", "−")


def sheet(ax, i, title, columns, foot=(), lines=(), rows=None):
    """A table. columns: (right edge from 0 to 10, name, values, color, first frame). foot: (right edge,
    value, color, first frame), below a rule. lines: (text, color, first frame), below the table."""
    rows = rows or max(len(c[2]) for c in columns)

    def say(at, row, text, color, ha="right", bold=False):
        ax.text(at, 10.6 - row, number(text), color=color, ha=ha, fontsize=9.5,
                weight="bold" if bold else "normal")  # fmt: skip

    for at, name, values, color, since in columns:
        if i >= since:
            say(at, 0, name, SOFT)
        for row, v in enumerate(values):
            if i >= since + (row if since else 0):
                say(at, row + 1, v, color)
    if foot:
        ax.plot([-0.6, 10.1], [10.3 - rows] * 2, color=AXIS, lw=1, clip_on=False)
        for at, text, color, since in foot:
            if i >= since:
                say(at, rows + 1, text, color, "left" if at < 0 else "right", color == INK)
    for row, (text, color, since) in enumerate(lines):
        if i >= since:
            say(-0.6, rows + bool(foot) + 1.35 + 1.05 * row, text, color, "left")
    label(ax, title, xlim=(0, 10), ylim=(0, 11), ticks=False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def state(i, first, each, count):
    """Which state is shown at frame i, and how far the picture has moved to it (0 to 1)."""
    if i < first:
        return 0, 1.0
    k = min((i - first) // each + 1, count - 1)
    return k, float(smooth((i - first - each * (k - 1) + 1) / 3))


def glide(path, k, moved):
    return path[k] if not k else path[k - 1] + (path[k] - path[k - 1]) * moved


def bell(x, mu, var):
    return np.exp(-((x - mu) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


@scene("likelihood-by-hand", frames=120, widths=WIDE)
def likelihood_by_hand():
    x = np.array([2.0, 3, 5, 6])
    path = np.array([(2, 1), (3, 1), (4, 1), (4, 2.5)])  # center and variance
    grid = np.linspace(-1, 9, 90)

    def draw(i, data, table):
        k, moved = state(i, 62, 14, 4)
        mu, var = glide(path, k, moved)
        data.fill_between(grid, bell(grid, mu, var), color=BLUE, alpha=0.12, lw=0)
        data.plot(grid, bell(grid, mu, var), color=BLUE)
        data.vlines(x, 0, bell(x, mu, var), color=ORANGE, lw=2.5)
        dots(data, x, np.zeros(4), INK, 60, clip_on=False)
        mu, var = path[k]
        label(data, f"Center {number(mu)}, width {number(np.sqrt(var))}", "x", "density", (-1, 9), (0, 0.45))
        away, p = x - mu, bell(x, mu, var)
        sheet(table, i, f"μ = {number(mu)}, σ² = {number(var)}",
              [(0.6, "x", x.astype(int), INK, 0), (2.8, "x − μ", away, ORANGE, 8), (5.2, "squared", away**2, ORANGE, 18),
               (7.6, "density", p, BLUE, 28), (10, "log", np.log(p), AQUA, 38)],
              [(-0.6, "mean", SOFT, 48), (2.8, away.mean(), ORANGE, 48), (5.2, (away**2).mean(), ORANGE, 48),
               (7.6, "sum", SOFT, 48), (10, np.log(p).sum(), INK, 48)],
              [("best μ: where the mean of x − μ is 0", ORANGE, 54),
               ("best σ²: the mean of the squares", ORANGE, 104 if k == 3 else 58),
               (f"log-likelihood = {number(np.log(p).sum())}", AQUA, 58)])  # fmt: skip

    return draw


@scene("penalty-by-hand", frames=120, panels=("2d",) * 3, widths=(1, 1.3, 1))
def penalty_by_hand():
    rates = np.array([0, 4, 8, 12, 16, 20.0])
    S, P = 5, 9
    ridge, lasso = P / (S + rates), np.maximum(0, P - rates / 2) / S
    w = np.linspace(-0.6, 2.6, 90)

    def draw(i, curves, table, result):
        k, moved = state(i, 30, 15, 6)
        rate = glide(rates, k, moved)
        r, s = P / (S + rate), max(0, P - rate / 2) / S
        fit = 17 - 2 * P * w + S * w**2  # the squared error of the four points of chapter 5
        curves.plot(w, fit, color=AXIS, lw=1.2)
        for cost, best, color, name in [(fit + rate * w**2, r, BLUE, "ridge"), (fit + rate * abs(w), s, ORANGE, "lasso")]:
            curves.plot(w, cost, color=color, label=name)
            dots(curves, best, np.interp(best, w, cost), color, 90, zorder=5)
        curves.legend(loc="upper left")
        label(curves, f"Error + penalty, λ = {number(rates[k])}", "weight w", "loss", (-0.6, 2.6), (0, 48))
        upto = k + 1
        lines = [("ridge: the denominator grows", BLUE, 20), ("lasso: subtract λ/2, stop at 0", ORANGE, 25)]
        sheet(table, i, "S = 5, P = 9",
              [(1, "λ", rates[:upto].astype(int), INK, 0), (5.2, "9 / (5 + λ)", ridge[:upto], BLUE, 0 if k else 6),
               (10, "(9 − λ/2) / 5", lasso[:upto], ORANGE, 0 if k else 13)], (), lines, rows=6)  # fmt: skip
        fine = np.linspace(0, 20, 81)
        for path, color in [(P / (S + fine), BLUE), (np.maximum(0, P - fine / 2) / S, ORANGE)]:
            curve(result, fine, path, int(round(rate * 4)), color)
        label(result, "Best weight", "penalty λ", "w", (-1, 21), (-0.1, 2))

    return draw


@scene("perceptron-by-hand", frames=120, widths=WIDE)
def perceptron_by_hand():
    X = np.array([(1.0, 2), (2, 3), (2, 1), (3, 1)])
    y = np.array([1, 1, -1, -1])
    path, wrong = [np.array([1.0, 0, 0])], []  # w₁, w₂, b
    while True:
        bad = np.flatnonzero(y * (X @ path[-1][:2] + path[-1][2]) <= 0)
        if not len(bad):
            break
        wrong.append(bad[0])
        path.append(path[-1] + y[bad[0]] * np.array([*X[bad[0]], 1]))
    path = np.array(path)
    each = 56 // (len(path) - 1)

    def draw(i, data, table):
        k, moved = state(i, 56, each, len(path))
        w1, w2, b = glide(path, k, moved)
        side = np.array([-1.0, 5])
        if abs(w2) > abs(w1):
            data.plot(side, -(w1 * side + b) / w2, color=INK, lw=2.2)
        else:
            data.plot(-(w2 * side + b) / w1, side, color=INK, lw=2.2)
        dots(data, *X[y == 1].T, BLUE, 90)
        dots(data, *X[y == -1].T, ORANGE, 90)
        w1, w2, b = path[k]
        last = k == len(path) - 1
        if not last and i >= 34:
            data.scatter(*X[wrong[k]], s=330, facecolors="none", edgecolors=INK, linewidths=1.8)
        label(data, "No mistakes left" if last else f"After {k} update{'s' * (k != 1)}", "x₁", "x₂", (-0.5, 4.5), (-0.5, 4.5))
        score = X @ path[k][:2] + b
        lines = [("all four are positive: done", BLUE, 0)]
        if not last:
            j = wrong[k]
            new = path[k + 1]
            lines = [(f"first mistake: point {j + 1}, so add y · (x₁, x₂, 1)", ORANGE, 34),
                     (f"new w = ({number(int(new[0]))}, {number(int(new[1]))}), new b = {number(int(new[2]))}", BLUE, 44)]  # fmt: skip
        sheet(table, i, f"w = ({number(int(w1))}, {number(int(w2))}), b = {number(int(b))}",
              [(0, "", [1, 2, 3, 4], SOFT, 0), (1.6, "x₁", X[:, 0].astype(int), INK, 0), (3, "x₂", X[:, 1].astype(int), INK, 0),
               (4.6, "y", y, INK, 0), (7, "score", score.astype(int), BLUE, 8),
               (10, "y · score", (y * score).astype(int), ORANGE, 20)], (), lines)  # fmt: skip

    return draw


@scene("logistic-by-hand", frames=120, panels=("2d",) * 3, widths=(1, 1.75, 0.72))
def logistic_by_hand():
    x, y, rate = np.array([1.0, 2, 3, 4, 5]), np.array([0, 0, 1, 0, 1]), 0.3
    path = [np.zeros(2)]
    for _ in range(1000):
        rest = y - sigmoid(path[-1][0] * x + path[-1][1])
        path.append(path[-1] + rate * np.array([(rest * x).mean(), rest.mean()]))
    shown = [0, 1, 2, 3, 5, 10, 100, 1000]
    path = np.array(path)[shown]
    grid = np.linspace(0, 6, 60)

    def table_of(w, b):
        p = sigmoid(w * x + b)
        return p, -np.log(np.where(y == 1, p, 1 - p))

    losses = np.array([table_of(*at)[1].mean() for at in path])

    def draw(i, data, table, result):
        k, moved = state(i, 74, 6, len(shown))
        w, b = glide(path, k, moved)
        data.vlines(x, y, sigmoid(w * x + b), color=ORANGE, lw=2.5)
        data.plot(grid, sigmoid(w * grid + b), color=BLUE, lw=2.5)
        dots(data, x, y, INK, 55)
        label(data, f"After step {shown[k]:,}", "hours", "chance of passing", (0, 6), (-0.08, 1.08))
        data.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        w, b = path[k]
        p, cost = table_of(w, b)
        rest = y - p
        gw, gb = -(rest * x).mean(), -rest.mean()
        sheet(table, i, f"score = {number(w)}·x {'+' if b >= 0 else '−'} {number(abs(b))}",
              [(-0.1, "x", x.astype(int), INK, 0), (0.8, "y", y, INK, 0), (2.6, "score", w * x + b, BLUE, 5),
               (4.2, "p", p, BLUE, 14), (6, "log loss", cost, INK, 24), (7.8, "y − p", rest, ORANGE, 36),
               (10, "(y − p)·x", rest * x, AQUA, 46)],
              [(-0.6, "mean", SOFT, 32), (6, cost.mean(), INK, 32), (7.8, rest.mean(), ORANGE, 44), (10, -gw, AQUA, 54)],
              [(f"slopes: {number(gw)} for w, {number(gb)} for b", AQUA, 58),
               (f"new w = {number(w)} − 0.3 · ({number(gw)}) = {number(w - rate * gw)}", BLUE, 66),
               (f"new b = {number(b)} − 0.3 · ({number(gb)}) = {number(b - rate * gb)}", BLUE, 69)])  # fmt: skip
        if i >= 32:
            curve(result, np.arange(len(shown)), losses, k, ORANGE)
        label(result, f"Loss: {number(losses[k])}" if i >= 32 else "Loss", "step", "mean log loss",
              (-0.5, 7.6), (0, 0.8))  # fmt: skip
        result.set_xticks([0, 2, 4, 7], ["0", "2", "5", "1000"])

    return draw


@scene("softmax-by-hand", frames=120, widths=(1, 1.6))
def softmax_by_hand():
    true = np.array([0, 1, 0])
    path = [np.array([2.0, 1, 0])]
    for _ in range(20):
        share = np.exp(path[-1]) / np.exp(path[-1]).sum()
        path.append(path[-1] - (share - true))
    shown = [0, 1, 2, 3, 5, 10, 20]
    path = np.array(path)[shown]

    def draw(i, bars, table):
        k, moved = state(i, 68, 7, len(shown))
        s = glide(path, k, moved)
        share = np.exp(s) / np.exp(s).sum()
        if i >= 26:
            for c in range(3):
                bars.bar(c, share[c], 0.62, color=BLUE if c == 1 else ORANGE)
        for c in range(3):
            bars.plot([c - 0.38, c + 0.38], [true[c]] * 2, color=INK, lw=2.5)
        label(bars, f"After step {shown[k]}: white is the truth", "class", "share", (-0.6, 2.6), (0, 1.08))
        bars.set_xticks([0, 1, 2], ["1", "2 (true)", "3"])
        bars.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        s = path[k]
        power = np.exp(s)
        share = power / power.sum()
        sheet(table, i, "From scores to shares to a step",
              [(-0.1, "", [1, 2, 3], SOFT, 0), (1.5, "score", s, INK, 0), (3.4, "e^score", power, BLUE, 6),
               (5.1, "share", share, BLUE, 20), (6.4, "truth", true, INK, 34), (8.1, "slope", share - true, ORANGE, 40),
               (10, "new score", s - (share - true), AQUA, 58)],
              [(-0.6, "sum", SOFT, 14), (3.4, power.sum(), BLUE, 14), (5.1, share.sum(), BLUE, 26),
               (8.1, 0.0, ORANGE, 46)],
              [("share = e^score / sum", BLUE, 20), ("slope = share − truth", ORANGE, 40),
               (f"loss = −log({number(share[1])}) = {number(-np.log(share[1]))}", INK, 50)])  # fmt: skip

    return draw


@scene("constant-by-hand", frames=120, panels=("2d",) * 3, widths=(1, 1.5, 1))
def constant_by_hand():
    y = np.array([1.0, 2, 3, 4, 10])
    guesses = np.array([1.0, 2, 3, 4, 5])
    grid = np.linspace(0, 7, 141)
    square = ((y[:, None] - grid) ** 2).mean(0)
    size = abs(y[:, None] - grid).mean(0)

    def draw(i, left, table, right):
        k, moved = state(i, 60, 13, 5)
        a = glide(guesses, k, moved)
        for ax, cost, now, color, best, name in [
            (left, square, ((y - a) ** 2).mean(), BLUE, 4, "mean"),
            (right, size, abs(y - a).mean(), ORANGE, 3, "median"),
        ]:
            ax.plot(grid, cost, color=AXIS)
            ax.axvline(best, color=color, lw=1.2, ls="--")
            dots(ax, a, now, color, 110, zorder=5)
            ax.annotate(f"{name}: {best}", (best, 0), (6, 10), textcoords="offset points", color=color)
        label(left, "Mean squared error", "guess a", "", (0, 7), (0, 28))
        label(right, "Mean absolute error", "guess a", "", (0, 7), (0, 5))
        a = guesses[k]
        rest = y - a
        vote = np.sign(rest).astype(int)
        sheet(table, i, f"One guess for all: a = {int(a)}",
              [(0.2, "y", y.astype(int), INK, 0), (2.4, "y − a", rest.astype(int), BLUE, 6), (5, "squared", (rest**2).astype(int), BLUE, 16),
               (7.4, "size", abs(rest).astype(int), ORANGE, 27), (10, "above?", vote, ORANGE, 38)],
              [(-0.6, "mean", SOFT, 24), (2.4, rest.mean(), BLUE, 24), (5, (rest**2).mean(), INK, 24),
               (7.4, abs(rest).mean(), INK, 34), (10, vote.mean(), ORANGE, 46)],
              [("squares: stop when the mean of y − a is 0", BLUE, 50),
               ("sizes: stop when the votes cancel", ORANGE, 55)])  # fmt: skip

    return draw


@scene("counting-by-hand", frames=120, widths=(1, 1.5))
def counting_by_hand():
    words = ["free", "offer", "meeting"]
    spam, normal = np.array([5, 3, 0]), np.array([1, 1, 6])
    ps, pn = (spam + 1) / 11, (normal + 1) / 11

    def draw(i, bars, table):
        grown = smooth((i - 30) / 12)  # from plain counting to counting with one extra
        for c in range(3):
            bars.bar(c - 0.2, glide([spam / 8, ps], 1, grown)[c], 0.36, color=ORANGE)
            bars.bar(c + 0.2, glide([normal / 8, pn], 1, grown)[c], 0.36, color=BLUE)
        label(bars, "Share of each word" + (" (+1)" if i >= 30 else ""), "orange: spam, blue: normal", "", (-0.6, 2.6), (0, 0.8))
        bars.set_xticks([0, 1, 2], words)
        a, b = np.array([0.4, *np.cumprod(ps) * 0.4]), np.array([0.6, *np.cumprod(pn) * 0.6])
        read = ["(start)", "free", "offer", "meeting"]
        n = int(np.clip((i - 56) // 14, 0, 3)) if i >= 56 else -1
        lines = [("An email says: free offer meeting", INK, 50)]
        for j in range(n + 1):
            lines.append((f"{read[j]}: spam {a[j]:.4f}, normal {b[j]:.4f} → {a[j] / (a[j] + b[j]):.0%} spam",
                          AQUA if j == n else SOFT, 56))  # fmt: skip
        sheet(table, i, "Counts become probabilities",
              [(1.8, "word", words, INK, 0), (3.6, "in spam", spam, ORANGE, 0), (5.7, "(+1) / 11", ps, ORANGE, 30),
               (7.9, "in normal", normal, BLUE, 0), (10, "(+1) / 11", pn, BLUE, 36)],
              [(-0.6, "sum", SOFT, 8), (3.6, 8, ORANGE, 8), (5.7, 1.0, ORANGE, 34), (7.9, 8, BLUE, 8), (10, 1.0, BLUE, 40)],
              lines)  # fmt: skip

    return draw


@scene("direction-by-hand", frames=120, widths=WIDE)
def direction_by_hand():
    corner = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)]) * np.sqrt([2, 0.5])
    X = np.r_[corner, corner + 2]  # scatter within the classes: 4 and 1, distance of the means: (2, 2)
    d, within = np.array([2.0, 2]), np.array([4.0, 1])
    tried = np.array([(1, 0), (1, 1), (0, 1), (0.5, 2)])
    names = ["(1, 0)", "(1, 1)", "(0, 1)", "(0.5, 2)"]
    angles = np.degrees(np.arctan2(tried[:, 1], tried[:, 0]))
    gap, width = (tried @ d) ** 2, tried**2 @ within
    middle = np.array([1.0, 1])

    def draw(i, data, table):
        k, moved = state(i, 44, 20, 4)
        angle = np.radians(glide(angles, k, moved))
        v = np.array([np.cos(angle), np.sin(angle)])
        ends = np.array([middle - 4.5 * v, middle + 4.5 * v])
        data.plot(*ends.T, color=AXIS, lw=1.6)
        shadow = middle + ((X - middle) @ v)[:, None] * v
        for a, b in zip(X, shadow, strict=True):
            data.plot(*np.c_[a, b], color=AXIS, lw=0.8)
        for part, color in [(slice(0, 4), ORANGE), (slice(4, 8), BLUE)]:
            dots(data, *X[part].T, color, 60)
            dots(data, *shadow[part].T, color, 26, zorder=4)
        data.set_aspect("equal", adjustable="box")
        label(data, f"Shadows along w = {names[k]}", "x₁ (noisy)", "x₂", (-2.4, 4.4), (-2.4, 4.4))
        upto = k + 1
        lines = [("gap = (2w₁ + 2w₂)², the means are (2, 2) apart", BLUE, 10),
                 ("width = 4w₁² + 1w₂², from the scatter S", ORANGE, 20),
                 ("the formula: divide 2 by 4, and 2 by 1", AQUA, 104)]  # fmt: skip
        sheet(table, i, "Which direction separates best?",
              [(2.4, "w", names[:upto], INK, 0), (4.8, "gap", gap[:upto], BLUE, 0 if k else 8),
               (7.4, "width", width[:upto], ORANGE, 0 if k else 18), (10, "J = gap / width", (gap / width)[:upto], AQUA, 0 if k else 30)],
              (), lines, rows=4)  # fmt: skip

    return draw


@scene("street-by-hand", frames=120, widths=(1, 1.4))
def street_by_hand():
    X = np.array([(2.0, 2), (3, 3), (4, 1), (0, 0), (-1, 0), (1, -1.5)])
    y = np.array([1, 1, 1, -1, -1, -1])
    angles = np.array([8.0, 75, 60, 45])
    push = np.array([0.25, 0, 0, 0.25, 0, 0])

    def street(angle):
        v = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        low, high = (X[y == 1] @ v).min(), (X[y == -1] @ v).max()
        return v * 2 / (low - high), -(low + high) / (low - high), low - high

    def draw(i, data, table):
        k, moved = state(i, 50, 16, 4)
        w, b, width = street(glide(angles, k, moved))
        v = w / np.hypot(*w)
        along, foot = np.array([-v[1], v[0]]), -b * w / (w @ w)
        a, c = foot - v * width / 2, foot + v * width / 2
        data.fill(*np.array([a - 9 * along, a + 9 * along, c + 9 * along, c - 9 * along]).T, color=AQUA, alpha=0.14, lw=0)
        data.plot(*np.array([foot - 9 * along, foot + 9 * along]).T, color=INK, lw=2)
        dots(data, *X[y == 1].T, BLUE, 70)
        dots(data, *X[y == -1].T, ORANGE, 70)
        data.set_aspect("equal", adjustable="box")
        w, b, width = street(angles[k])
        label(data, f"Street width: {number(width)}", "x₁", "x₂", (-2, 5), (-2.5, 4.5))
        product = y * (X @ w + b)
        final = k == 3 and i >= 104
        touch = [number(p) + (" ←" if abs(p - 1) < 1e-6 else "") for p in product]
        lines = [("exactly 1: the point touches the street", ORANGE, 28),
                 (f"length of w = {number(np.hypot(*w))}, width = 2 / {number(np.hypot(*w))} = {number(width)}", AQUA, 38),
                 ("w = 0.25·(2, 2) − 0.25·(0, 0) = (0.5, 0.5)", BLUE, 106)]  # fmt: skip
        columns = [(1, "x₁", X[:, 0], INK, 0), (2.8, "x₂", X[:, 1], INK, 0), (4, "y", y, INK, 0),
                   (7.6, "y · (w·x + b)", touch, ORANGE, 10)]  # fmt: skip
        if final:
            columns.append((10, "push a", push, BLUE, 0))
        sheet(table, i, f"w = ({number(w[0])}, {number(w[1])}), b = {number(b)}", columns, (), lines)

    return draw


@scene("split-by-hand", frames=120, widths=(1, 1.55))
def split_by_hand():
    x, y = np.arange(1, 9), np.array([0, 0, 0, 1, 0, 1, 1, 1])
    cuts = [2, 3, 4, 5, 6]

    def entropy(part):
        p = part.mean()
        return 0.0 if p in (0, 1) else float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))

    rows = []
    for c in cuts:
        a, b = y[x <= c], y[x > c]
        mixed = (len(a) * entropy(a) + len(b) * entropy(b)) / 8
        rows.append((f"{(a == 0).sum()} : {a.sum()}", entropy(a), f"{(b == 0).sum()} : {b.sum()}", entropy(b), mixed, 1 - mixed))
    gains = np.array([r[-1] for r in rows])
    order = [*range(5), int(gains.argmax())]
    path = np.array([cuts[k] + 0.5 for k in order])

    def draw(i, data, table):
        k, moved = state(i, 50, 12, 6)
        at = glide(path, k, moved)
        data.axvspan(0, at, color=BLUE, alpha=0.1, lw=0)
        data.axvspan(at, 9, color=ORANGE, alpha=0.1, lw=0)
        data.axvline(at, color=INK, lw=2)
        dots(data, x[y == 0], np.full(4, 0.72), BLUE, 110)
        dots(data, x[y == 1], np.full(4, 0.72), ORANGE, 110)
        upto = min(k + 1, 5)
        data.plot(np.array(cuts[:upto]) + 0.5, gains[:upto], color=AQUA, marker="o", ms=5)
        label(data, f"Split at {path[k]}: gain {number(gains[order[k]])}", "x", "gain (green)", (0, 9), (0, 0.9))
        part = list(zip(*rows[:upto], strict=True))
        since = [0, 8, 14, 20, 26, 34, 42] if not k else [0] * 7
        lines = [("mixed = (left count · left + right count · right) / 8", INK, 34),
                 ("gain = 1 − mixed, because 4 : 4 has entropy 1", AQUA, 42),
                 (f"best question: is x at most {cuts[order[-1]] + 0.5}?", BLUE, 111)]  # fmt: skip
        sheet(table, i, "Every split, one row",
              [(0.6, "split", [f"{c + 0.5}" for c in cuts[:upto]], INK, since[0]), (2.2, "left", part[0], BLUE, since[1]),
               (4, "entropy", part[1], BLUE, since[2]), (5.6, "right", part[2], ORANGE, since[3]),
               (7.4, "entropy", part[3], ORANGE, since[4]), (8.8, "mixed", part[4], INK, since[5]),
               (10.1, "gain", part[5], AQUA, since[6])], (), lines, rows=5)  # fmt: skip

    return draw


@scene("adaboost-by-hand", frames=120, widths=(1, 1.45))
def adaboost_by_hand():
    x, y = np.arange(1, 7), np.array([1, 1, -1, -1, 1, -1])
    weights, votes, rounds = np.full(6, 1 / 6), np.zeros(6), []
    for _ in range(3):
        stumps = [(weights[np.where(x <= c, s, -s) != y].sum(), c, s) for c in range(1, 6) for s in (1, -1)]
        error, cut, side = min(stumps)
        h = np.where(x <= cut, side, -side)
        voice = 0.5 * np.log((1 - error) / error)
        factor = np.exp(-voice * y * h)
        new = weights * factor / (weights * factor).sum()
        votes = votes + voice * h
        rounds.append((weights, cut, side, h, error, voice, factor, new, votes))
        weights = new
    sizes = np.array([r[0] for r in rounds])

    def draw(i, data, table):
        k, moved = state(i, 66, 24, 3)
        weights, cut, side, h, error, voice, factor, new, votes = rounds[k]
        data.axvspan(0, cut + 0.5, color=BLUE if side > 0 else ORANGE, alpha=0.13, lw=0)
        data.axvspan(cut + 0.5, 7, color=ORANGE if side > 0 else BLUE, alpha=0.13, lw=0)
        size = glide(sizes, k, moved)
        for j in range(6):
            dots(data, x[j], 1, BLUE if y[j] > 0 else ORANGE, 900 * size[j])
        for j in np.flatnonzero(h != y):
            if i >= 16:
                data.text(x[j], 1.4, "✗", ha="center", color=INK, fontsize=13)
        label(data, f"Round {k + 1}: stump at {cut + 0.5}", "x (dot size: weight, ✗: wrong)", "", (0, 7), (0, 2))
        data.set_yticks([])
        since = (lambda f: 0 if k else f)
        lines = [(f"error ε = sum of the wrong weights = {number(error)}", ORANGE, since(26)),
                 (f"voice α = ½ ln({number(1 - error)} / {number(error)}) = {number(voice)}", AQUA, since(34)),
                 ("factor: e^−α if right, e^α if wrong", BLUE, since(42))]  # fmt: skip
        if k == 2 and i >= 113:
            lines[2] = (f"all three votes together: {int((np.sign(votes) == y).sum())} of 6 are right", INK, 0)
        sheet(table, i, f"Round {k + 1} of 3",
              [(0, "x", x, SOFT, 0), (1.4, "y", y, INK, 0), (3.4, "weight", weights, INK, 0),
               (5.4, "stump", h, ORANGE, since(10)), (7.5, "factor", factor, BLUE, since(42)), (10, "new weight", new, BLUE, since(52))],
              [(-0.6, "sum", SOFT, 0), (3.4, 1.0, INK, 0), (10, 1.0, BLUE, since(59))], lines)  # fmt: skip

    return draw


def best_stump(x, r):
    """The split with the smallest squared error, and what it answers for each point."""
    options = []
    for c in x[:-1]:
        h = np.where(x <= c, r[x <= c].mean(), r[x > c].mean())
        options.append((((r - h) ** 2).sum(), c, h))
    return min(options, key=lambda o: o[0])[1:]


@scene("boosting-by-hand", frames=120, panels=("2d",) * 3, widths=THREE)
def boosting_by_hand():
    x, y = np.array([1, 2, 3, 4, 5]), np.array([2.0, 3, 7, 8, 5])
    F, rounds = np.full(5, y.mean()), []
    for _ in range(21):
        cut, h = best_stump(x, y - F)
        rounds.append((F, cut, h))
        F = F + 0.5 * h
    shown = [0, 1, 2, 3, 5, 10, 20]
    models = np.array([rounds[s][0] for s in shown])
    losses = ((y - models) ** 2).mean(1)
    fine = np.linspace(0.5, 5.5, 101)
    near = np.clip(np.round(fine).astype(int), 1, 5) - 1

    def draw(i, data, table, result):
        k, moved = state(i, 70, 7, len(shown))
        now = glide(models, k, moved)
        data.vlines(x, y, now, color=ORANGE, lw=2.5)
        data.plot(fine, now[near], color=BLUE, lw=2.5)
        dots(data, x, y, INK, 55)
        label(data, f"After {shown[k]} trees", "x", "y", (0.4, 5.6), (0, 10))
        F, cut, h = rounds[shown[k]]
        rest = y - F
        sheet(table, i, f"Next tree: is x at most {cut + 0.5}?",
              [(-0.1, "x", x, SOFT, 0), (1, "y", y.astype(int), INK, 0), (3, "model F", F, BLUE, 5), (5, "y − F", rest, ORANGE, 16),
               (7.2, "tree h", h, AQUA, 34), (10, "F + 0.5·h", F + 0.5 * h, BLUE, 52)],
              [(-0.6, "loss: mean of (y − F)²", SOFT, 26), (5, (rest**2).mean(), INK, 26)],
              [(f"left leaf: mean of the residuals = {number(h[0])}", AQUA, 40),
               (f"right leaf: mean of the residuals = {number(h[-1])}", AQUA, 45),
               ("add half of the tree, then start again", BLUE, 58)])  # fmt: skip
        if i >= 26:
            curve(result, np.arange(len(shown)), losses, k, ORANGE)
        label(result, f"Loss: {number(losses[k])}" if i >= 26 else "Loss", "trees", "mean squared error", (-0.5, 6.6), (0, 6))
        result.set_xticks([0, 2, 4, 6], ["0", "2", "5", "20"])

    return draw


@scene("xgboost-by-hand", frames=120, widths=(1, 1.55))
def xgboost_by_hand():
    x, y = np.arange(1, 7), np.array([0, 0, 1, 0, 1, 1])
    g, q = 0.5 - y, np.full(6, 0.25)  # log loss at score 0, where every probability is 0.5

    def part(rows):
        return g[rows].sum(), q[rows].sum()

    def fraction(G, Q):
        return G**2 / (Q + 1)

    cuts, rows = [1, 2, 3, 4, 5], []
    for c in cuts:
        left, right = part(x <= c), part(x > c)
        rows.append((*left, *right, 0.5 * (fraction(*left) + fraction(*right) - fraction(g.sum(), q.sum())),
                     -left[0] / (left[1] + 1), -right[0] / (right[1] + 1)))  # fmt: skip
    gains = np.array([r[4] for r in rows])
    order = [*range(5), int(gains.argmax())]
    path = np.array([[cuts[k] + 0.5, rows[k][5], rows[k][6]] for k in order])

    def draw(i, data, table):
        k, moved = state(i, 50, 12, 6)
        at, low, high = glide(path, k, moved)
        data.axhline(0, color=AXIS, lw=1)
        data.axvline(at, color=INK, lw=1.4, ls="--")
        data.plot([0, at], [low, low], color=BLUE, lw=3)
        data.plot([at, 7], [high, high], color=BLUE, lw=3)
        dots(data, x, -g, [ORANGE if v else INK for v in y], 90)
        label(data, f"Split at {path[k][0]}: gain {number(gains[order[k]])}", "x (dots: −g, blue: leaf value)", "", (0, 7), (-0.8, 0.8))
        upto = min(k + 1, 5)
        part_ = list(zip(*rows[:upto], strict=True))
        since = [0, 8, 13, 18, 23, 30] if not k else [0] * 6
        row = rows[order[k]]
        lines = [("start: p = 0.5 for all, so g = p − y = ±0.5, q = p(1 − p) = 0.25", INK, 3),
                 (f"left leaf = −({number(row[0])}) / ({number(row[1])} + 1) = {number(row[5])}", BLUE, 36),
                 (f"right leaf = −({number(row[2])}) / ({number(row[3])} + 1) = {number(row[6])}", BLUE, 40),
                 ("two splits tie; the first one is taken", AQUA, 111)]  # fmt: skip
        sheet(table, i, "Every split, one row (λ = 1, γ = 0)",
              [(0.8, "split", [f"{c + 0.5}" for c in cuts[:upto]], INK, since[0]), (2.8, "G left", part_[0], ORANGE, since[1]),
               (4.6, "Q left", part_[1], ORANGE, since[2]), (6.6, "G right", part_[2], ORANGE, since[3]),
               (8.4, "Q right", part_[3], ORANGE, since[4]), (10, "gain", part_[4], AQUA, since[5])], (), lines, rows=5)  # fmt: skip

    return draw


@scene("k-means-by-hand", frames=120, widths=WIDE)
def k_means_by_hand():
    X = np.array([(1.0, 1), (2, 1), (1, 3), (5, 4), (6, 5), (5, 6)])
    centers, rounds = np.array([(1.0, 1), (2, 1)]), []
    while True:
        far = ((X[:, None] - centers) ** 2).sum(2)
        pick = far.argmin(1)
        new = np.array([X[pick == c].mean(0) for c in (0, 1)])
        rounds.append((centers, far, pick, new))
        if np.allclose(new, centers):
            break
        centers = new
    path = np.array([r[0] for r in rounds])
    each = 56 // (len(path) - 1)

    def draw(i, data, table):
        k, moved = state(i, 60, each, len(path))
        now = glide(path, k, moved)
        centers, far, pick, new = rounds[k]
        known = k or i >= 24
        if known:
            for j in range(6):
                data.plot(*np.c_[X[j], now[pick[j]]], color=(BLUE, ORANGE)[pick[j]], lw=1)
        dots(data, *X.T, [(BLUE, ORANGE)[p] for p in pick] if known else INK, 70)
        for c, color in enumerate((BLUE, ORANGE)):
            data.scatter(*now[c], s=210, c=color, marker="X", edgecolors=INK, linewidths=1.4, zorder=5)
        label(data, f"Round {k + 1}", "x₁", "x₂", (0, 7), (0, 7))
        last = k == len(path) - 1
        name = lambda c: f"({number(c[0])}, {number(c[1])})"  # noqa: E731
        lines = [(f"A moves to the mean of its points: {name(new[0])}", BLUE, 44),
                 (f"B moves to the mean of its points: {name(new[1])}", ORANGE, 50)]  # fmt: skip
        if last:
            lines = [("both centers stay where they are: done", AQUA, 0)]
        sheet(table, i, f"A = {name(centers[0])}, B = {name(centers[1])}",
              [(2, "point", [f"({int(a)}, {int(b)})" for a, b in X], INK, 0), (5, "dist² to A", far[:, 0], BLUE, 6),
               (8, "dist² to B", far[:, 1], ORANGE, 15), (10, "picks", ["AB"[p] for p in pick], INK, 24)],
              [(-0.6, "inertia: sum of the smaller ones", SOFT, 36), (10, far.min(1).sum(), INK, 36)], lines)  # fmt: skip

    return draw


@scene("em-by-hand", frames=120, widths=(1, 1.5))
def em_by_hand():
    x = np.array([1.0, 2, 3, 6, 7, 8])
    now, path = np.array([2.0, 5, 4, 4, 0.5]), []  # centers, variances, share of A

    def shares(p):
        a, b = p[4] * bell(x, p[0], p[2]), (1 - p[4]) * bell(x, p[1], p[3])
        return a, b, a / (a + b)

    for _ in range(21):
        path.append(now)
        r = shares(now)[2]
        ma, mb = (r @ x) / r.sum(), ((1 - r) @ x) / (1 - r).sum()
        now = np.array([ma, mb, (r @ (x - ma) ** 2) / r.sum(), ((1 - r) @ (x - mb) ** 2) / (1 - r).sum(), r.mean()])
    after = np.array(path[1:] + [now])
    shown = [0, 1, 2, 3, 5, 10, 20]
    path, after = np.array(path)[shown], after[shown]
    grid = np.linspace(-1, 10, 110)

    def draw(i, data, table):
        k, moved = state(i, 66, 7, len(shown))
        p = glide(path, k, moved)
        for m, v, s, color in [(p[0], p[2], p[4], BLUE), (p[1], p[3], 1 - p[4], ORANGE)]:
            data.fill_between(grid, s * bell(grid, m, v), color=color, alpha=0.18, lw=0)
            data.plot(grid, s * bell(grid, m, v), color=color)
        dots(data, x, np.zeros(6), INK, 55, clip_on=False)
        label(data, f"After round {shown[k]}", "x (blue: bell A, orange: bell B)", "share · density", (-1, 10), (0, 0.27))
        p, n = path[k], after[k]
        a, b, r = shares(p)
        owned = r.sum()
        sheet(table, i, f"Centers: A {number(p[0])}, B {number(p[1])}",
              [(0, "x", x.astype(int), INK, 0), (2.4, "A's height", a, BLUE, 5), (4.8, "B's height", b, ORANGE, 14),
               (7, "share of A", r, AQUA, 24), (10, "share · x", r * x, BLUE, 38)],
              [(-0.6, "sum", SOFT, 34), (7, owned, INK, 34), (10, r @ x, BLUE, 45)],
              [(f"new center A = {number(r @ x)} / {number(owned)} = {number(n[0])}", BLUE, 50),
               (f"new center B, the same with 1 − share: {number(n[1])}", ORANGE, 55),
               (f"new variances: {number(n[2])} and {number(n[3])}", INK, 60)])  # fmt: skip

    return draw


@scene("pca-by-hand", frames=120, widths=WIDE)
def pca_by_hand():
    r = np.sqrt(2)
    X = np.array([(2, 2), (-2, -2), (r, -r), (-r, r)])
    S = X.T @ X / 4  # exactly (3, 1; 1, 3)
    v, path = np.array([1.0, 0]), []
    for _ in range(13):
        path.append(v)
        v = S @ v / np.hypot(*(S @ v))
    shown = [0, 1, 2, 3, 4, 12]
    path = np.array(path)[shown]
    angles = np.arctan2(path[:, 1], path[:, 0])

    def draw(i, data, table):
        k, moved = state(i, 72, 8, len(shown))
        angle = glide(angles, k, moved)
        v = np.array([np.cos(angle), np.sin(angle)])
        data.plot(*np.array([-4 * v, 4 * v]).T, color=BLUE, lw=2)
        shadow = (X @ v)[:, None] * v
        for a, b in zip(X, shadow, strict=True):
            data.plot(*np.c_[a, b], color=ORANGE, lw=1.4)
        dots(data, *X.T, INK, 70)
        dots(data, *shadow.T, BLUE, 40, zorder=4)
        data.set_aspect("equal", adjustable="box")
        v = path[k]
        far = X @ v
        label(data, f"Variance of the shadows: {number((far**2).mean())}", "x₁", "x₂", (-3, 3), (-3, 3))
        turned = S @ v
        length = np.hypot(*turned)
        pair = lambda p: f"({number(p[0])}, {number(p[1])})"  # noqa: E731
        sheet(table, i, f"Direction v = {pair(v)}",
              [(1.4, "x₁", X[:, 0], INK, 0), (3.6, "x₂", X[:, 1], INK, 0), (6.6, "shadow v·x", far, BLUE, 8), (10, "squared", far**2, ORANGE, 20)],
              [(-0.6, "mean", SOFT, 30), (6.6, far.mean(), BLUE, 30), (10, (far**2).mean(), INK, 30)],
              [("Σ has 3 on the diagonal and 1 beside it", SOFT, 38), (f"Σ·v = {pair(turned)}, length {number(length)}", AQUA, 46),
               (f"next v = Σ·v / length = {pair(turned / length)}", BLUE, 58),
               ("Σ·v = 4·v: v no longer turns, and 4 is the variance", AQUA, 113)])  # fmt: skip

    return draw
