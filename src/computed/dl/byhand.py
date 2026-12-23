"""The "number by number" scenes: small enough to check with a pocket calculator."""

import numpy as np

from computed.dl import nets as N
from computed.scene import AQUA, AXIS, BLUE, INK, ORANGE, SOFT, curve, dots, label, scene, smooth
from computed.sheet import THREE, WIDE, glide, number, sheet, state


@scene("neuron-by-hand", frames=120, panels=("2d",) * 3, widths=(0.95, 1.85, 0.75))
def neuron_by_hand():
    X, y, rate = np.array([(1.0, 0), (0, 1), (1, 1), (2, 1)]), np.array([3.0, 0, 2, 4]), 0.2
    path = [np.zeros(3)]  # w₁, w₂, b
    for _ in range(100):
        miss = X @ path[-1][:2] + path[-1][2] - y
        path.append(path[-1] - rate * 2 * np.array([*(miss[:, None] * X).mean(0), miss.mean()]))
    shown = [0, 1, 2, 3, 5, 10, 100]
    path = np.array(path)[shown]
    losses = np.array([((X @ p[:2] + p[2] - y) ** 2).mean() for p in path])

    def draw(i, picture, table, result):
        k, moved = state(i, 74, 7, len(shown))
        w1, w2, b = glide(path, k, moved)
        guess = X @ [w1, w2] + b
        picture.vlines(range(1, 5), guess, y, color=ORANGE, lw=2.5)
        dots(picture, range(1, 5), y, INK, 60)
        dots(picture, range(1, 5), guess, BLUE, 90, zorder=4)
        label(picture, f"After step {shown[k]}", "example (white: true y)", "", (0.4, 4.6), (-0.8, 4.8))
        picture.set_xticks([1, 2, 3, 4])
        p = path[k]
        guess = X @ p[:2] + p[2]
        e = guess - y
        slopes = 2 * np.array([*(e[:, None] * X).mean(0), e.mean()])
        new = p - rate * slopes
        sheet(table, i, f"w₁ = {number(p[0])}, w₂ = {number(p[1])}, b = {number(p[2])}",
              [(-0.1, "x₁", X[:, 0].astype(int), INK, 0), (0.8, "x₂", X[:, 1].astype(int), INK, 0), (1.7, "y", y.astype(int), INK, 0),
               (3.2, "guess", guess, BLUE, 6), (4.9, "error e", e, ORANGE, 16), (6.4, "e²", e**2, INK, 26),
               (8.2, "e·x₁", e * X[:, 0], AQUA, 36), (10, "e·x₂", e * X[:, 1], AQUA, 44)],
              [(-0.6, "mean", SOFT, 32), (4.9, e.mean(), ORANGE, 32), (6.4, (e**2).mean(), INK, 32),
               (8.2, slopes[0] / 2, AQUA, 41), (10, slopes[1] / 2, AQUA, 49)],
              [("slope = 2 · mean. New = old − 0.2 · slope", SOFT, 54),
               (f"new w₁ = {number(p[0])} − 0.2 · ({number(slopes[0])}) = {number(new[0])}", BLUE, 58),
               (f"new w₂ = {number(p[1])} − 0.2 · ({number(slopes[1])}) = {number(new[1])}", BLUE, 63),
               (f"new b = {number(p[2])} − 0.2 · ({number(slopes[2])}) = {number(new[2])}", BLUE, 68)])  # fmt: skip
        if i >= 32:
            curve(result, np.arange(len(shown)), losses, k, ORANGE)
        label(result, f"Loss: {number(losses[k])}" if i >= 32 else "Loss", "step", "", (-0.5, 6.6), (0, 8))
        result.set_xticks([0, 2, 4, 6], ["0", "2", "5", "100"])

    return draw


@scene("cross-entropy-by-hand", frames=120, widths=(1, 1.9))
def cross_entropy_by_hand():
    truth = np.array([0, 1, 0])
    cases = np.array([(2.0, 1, 0), (0, 3, -1), (4, -1, 0)])
    names = ["Unsure", "Confident and right", "Confident and wrong"]

    def loss(z):
        return -np.log(N.shares(z)[1])

    def draw(i, bars, table):
        k, moved = state(i, 80, 20, 3)
        share = N.shares(glide(cases, k, moved))
        if i >= 20:
            for c in range(3):
                bars.bar(c, share[c], 0.62, color=BLUE if c == 1 else ORANGE)
        for c in range(3):
            bars.plot([c - 0.38, c + 0.38], [truth[c]] * 2, color=INK, lw=2.5)
        label(bars, names[k], "class (white: the truth)", "share", (-0.6, 2.6), (0, 1.08))
        bars.set_xticks([0, 1, 2], ["cat", "dog (true)", "owl"])
        bars.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        z = cases[k]
        share = N.shares(z)
        nudged = np.array([loss(z + 0.01 * np.eye(3)[c]) for c in range(3)])
        since = (lambda f: 0 if k else f)
        sheet(table, i, "Two ways to the same slope",
              [(0.4, "", ["cat", "dog", "owl"], SOFT, 0), (1.7, "score", z, INK, 0), (3.2, "e^score", np.exp(z), BLUE, since(6)),
               (4.6, "share", share, BLUE, since(18)), (5.8, "truth", truth, INK, since(28)), (7.6, "share − truth", share - truth, ORANGE, since(36)),
               (10, "by nudging", (nudged - loss(z)) / 0.01, AQUA, since(62))],
              [(-0.6, "sum", SOFT, since(12)), (3.2, np.exp(z).sum(), BLUE, since(12)), (4.6, 1.0, BLUE, since(24)), (7.6, 0.0, ORANGE, since(42))],
              [(f"loss = −ln({number(share[1])}) = {loss(z):.4f}", INK, since(48)),
               (f"cat score + 0.01: the loss becomes {nudged[0]:.4f}", AQUA, since(56)),
               (f"change / 0.01 = {number((nudged[0] - loss(z)) / 0.01)}: the slope of the cat score", AQUA, since(60))])  # fmt: skip

    return draw


# the 2-2-1 network of the backpropagation chapter, also used by the hand-built scene forward_backward() in src/anim_dl.py
SMALL = {"w₁₁": 0.5, "w₁₂": 0.25, "b₁": 0.0, "w₂₁": 1.0, "w₂₂": -0.25, "b₂": 0.0, "v₁": 1.0, "v₂": 2.0, "c": 0.0}


def small_network(p):
    """One example, x = (1, 2) with the answer 3, through the network and back."""
    w = np.array(list(p))
    x = np.array([1.0, 2])
    z = np.array([w[0:2] @ x + w[2], w[3:5] @ x + w[5]])
    h = np.maximum(z, 0)
    out = w[6:8] @ h + w[8]
    delta = out - 3
    back = delta * w[6:8] * (z > 0)
    slopes = np.array([back[0], 2 * back[0], back[0], back[1], 2 * back[1], back[1], delta * h[0], delta * h[1], delta])
    return h, out, delta**2 / 2, delta, back, slopes


def draw_network(ax, w, h, out, back=None, delta=None):
    places = {"x₁": (0, 2), "x₂": (0, 0), "h₁": (1.5, 2), "h₂": (1.5, 0), "ŷ": (3, 1)}
    links = [("x₁", "h₁", w[0], 0.3), ("x₂", "h₁", w[1], 0.25), ("x₁", "h₂", w[3], 0.25), ("x₂", "h₂", w[4], 0.3), ("h₁", "ŷ", w[6], 0.42), ("h₂", "ŷ", w[7], 0.42)]
    for a, b, weight, t in links:
        (x0, y0), (x1, y1) = places[a], places[b]
        ax.plot([x0, x1], [y0, y1], color=BLUE if weight > 0 else ORANGE, lw=1 + 1.4 * abs(weight))
        ax.text(x0 + t * (x1 - x0), y0 + t * (y1 - y0) + 0.1, number(weight), color=SOFT, ha="center", fontsize=9, bbox={})
    for (name, at), v in zip(places.items(), [1, 2, h[0], h[1], out], strict=True):
        dots(ax, *at, BLUE, 760, zorder=4)
        ax.text(*at, number(v) if name[0] != "x" else str(v), ha="center", va="center", fontsize=9.5, weight="bold", color="#0b1220", zorder=9)
        ax.text(at[0], at[1] + 0.42, name, ha="center", color=INK, fontsize=9.5)
    label(ax, "", xlim=(-0.35, 3.4), ylim=(-0.95, 3.1), ticks=False)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


@scene("backprop-by-hand", frames=120, widths=(1, 1.55))
def backprop_by_hand():
    old = np.array(list(SMALL.values()))
    h, out, loss, delta, back, slopes = small_network(old)
    new = old - 0.02 * slopes
    after = small_network(new)
    rule = ["δ₁·x₁", "δ₁·x₂", "δ₁", "δ₂·x₁", "δ₂·x₂", "δ₂", "δ·h₁", "δ·h₂", "δ"]

    def draw(i, picture, table):
        done = i >= 96
        moved = smooth((i - 96) / 8)
        w = old + (new - old) * moved
        now = small_network(new) if done else (h, out, loss)
        draw_network(picture, w, now[0], now[1])
        picture.set_title(f"Answer {number(now[1])}, truth 3, loss {number(now[2])}")
        if i >= 10:
            picture.text(2.95, 0.3, f"δ = {number(delta if not done else after[3])}", color=ORANGE, ha="center", fontsize=9.5)
        if i >= 20 and not done:
            picture.text(1.5, 2.8, f"δ₁ = {number(back[0])}", color=ORANGE, ha="center", fontsize=9.5)
            picture.text(1.5, -0.65, f"δ₂ = {number(back[1])}", color=ORANGE, ha="center", fontsize=9.5)
        # the rows fill from the bottom: the slopes of the last layer come first
        lines = [("new = old − 0.02 · slope. Loss: 0.50 → " + number(after[2]), INK, 90)]
        names = list(SMALL)
        columns = [(0.2, "", names, SOFT, 0), (2.2, "value", old, BLUE, 0)]
        sheet(table, i, "All nine numbers of the network", columns, (), lines)
        order = [6, 7, 8, 0, 1, 2, 3, 4, 5]
        for at, name, values, color, first, gap in [(4.6, "rule", rule, SOFT, 14, 4), (7, "slope", slopes, ORANGE, 16, 4), (10, "new value", new, AQUA, 62, 3)]:
            if i >= first:
                table.text(at, 10.6, name, color=SOFT, ha="right", fontsize=9.5)
            for n, row in enumerate(order):
                if i >= first + gap * n:
                    table.text(at, 9.6 - row, values[row] if isinstance(values[row], str) else number(float(values[row])), color=color, ha="right", fontsize=9.5)

    return draw


def power(value):
    """A number in few signs, also when it is tiny or huge."""
    if 0.01 <= abs(value) < 10_000:
        return f"{value:,.2f}"
    exponent = int(np.floor(np.log10(abs(value))))
    return f"{value / 10.0**exponent:.1f} · 10" + str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


@scene("product-by-hand", frames=100, widths=WIDE)
def product_by_hand():
    layers = np.array([1, 2, 3, 5, 10, 20, 50])
    fine = np.arange(1, 51)

    def draw(i, picture, table):
        k = min(i // 13, 6)
        for factor, color in ((0.25, ORANGE), (1.0, AQUA), (1.5, BLUE)):
            curve(picture, fine, factor**fine, layers[k] - 1, color)
        picture.set_yscale("log")
        label(picture, f"After {layers[k]} layer{'s' * (k > 0)}", "layers", "what is left of a slope of 1", (0, 52), (1e-32, 1e12))
        upto = k + 1
        sheet(table, i, "The same factor again and again",
              [(1, "layers", layers[:upto], INK, 0), (4.3, "0.25 each", [power(0.25**n) for n in layers[:upto]], ORANGE, 0),
               (6.4, "1 each", [power(1.0**n) for n in layers[:upto]], AQUA, 0), (10, "1.5 each", [power(1.5**n) for n in layers[:upto]], BLUE, 0)], (),
              [("0.25 is the largest slope a sigmoid has", ORANGE, 14), ("1.5: weights that are a bit too large", BLUE, 28)], rows=7)  # fmt: skip

    return draw


@scene("init-by-hand", frames=120, widths=WIDE)
def init_by_hand():
    n, options = 100, [(1, "1/n"), (4, "4/n"), (2, "2/n")]
    measured = []
    for top, _ in options:
        runs = []
        for seed in range(400):
            rng = np.random.default_rng(seed)
            h, row = rng.choice([-1.0, 1], n), []
            for layer in range(5):  # the first layer has no ReLU in front of it, so its inputs keep their full size
                z = h @ rng.normal(0, np.sqrt((top if layer else 1) / n), (n, n))
                row.append((z**2).mean())
                h = np.maximum(z, 0)
            runs.append(row)
        measured.append(np.mean(runs, 0))
    layers = np.arange(1, 6)
    colors = [ORANGE, AQUA, BLUE]

    def draw(i, picture, table):
        k, _ = state(i, 66, 26, 3)
        for j in range(k + 1):
            curve(picture, layers, (options[j][0] / 2.0) ** (layers - 1), 4, colors[j], f"variance {options[j][1]}")
        picture.legend(loc="upper left")
        label(picture, "Predicted spread² of the sums", "layer", "", (0.6, 5.4), (-0.6, 20))
        top, name = options[k]
        since = (lambda f: 0 if k else f)
        sheet(table, i, f"100 inputs per neuron, variance of the weights: {name}",
              [(1, "layer", layers, INK, 0), (5.2, "predicted", (top / 2.0) ** (layers - 1), colors[k], since(38)), (10, "measured, 400 runs", measured[k], INK, since(50))], (),
              [("one product w·x: variance of w × mean of x²", SOFT, 6), ("sum of n of them: n times as much", SOFT, 16),
               ("ReLU before it: half of the x² are gone, so × ½", SOFT, 26), (f"factor per layer: n · {name} · ½ = {number(top / 2)}", colors[k], since(34))])  # fmt: skip

    return draw


@scene("batch-norm-by-hand", frames=110, widths=(1, 1.35))
def batch_norm_by_hand():
    x = np.array([2.0, 4, 6, 8])
    mean, spread = x.mean(), x.std()
    path = np.array([x, x - mean, (x - mean) / spread, 2 * (x - mean) / spread + 1])
    names = ["The batch: four sums", "Minus the mean", "Divided by the spread", "Times γ = 2, plus β = 1"]
    begin = [0, 26, 50, 74]

    def draw(i, picture, table):
        k = sum(i >= b for b in begin) - 1
        at = glide(path, k, float(smooth((i - begin[k] + 1) / 10)))
        picture.axvline(0, color=AXIS, lw=1.2)
        picture.plot([at.mean()] * 2, [-1, 4], color=ORANGE, lw=1.8, ls="--")
        picture.plot([at.mean() - at.std(), at.mean() + at.std()], [-0.6, -0.6], color=AQUA, lw=4)
        dots(picture, at, range(4), BLUE, 130)
        label(picture, names[k], "value (dashed: mean, green: spread)", "example", (-5, 9), (-1, 4))
        picture.set_yticks(range(4), range(1, 5))
        sheet(table, i, "One neuron, four examples",
              [(0.6, "x", x.astype(int), INK, 0), (3, "x − mean", path[1], ORANGE, 26), (6.2, "/ spread", path[2], AQUA, 50), (10, "2 · … + 1", path[3], BLUE, 74)],
              [(-0.6, "mean", SOFT, 8), (0.6, 5, INK, 8), (3, 0.0, ORANGE, 32), (6.2, 0.0, AQUA, 56), (10, 1.0, BLUE, 80)],
              [("variance = (9 + 1 + 1 + 9) / 4 = 5, spread = √5 = 2.24", AQUA, 14), ("γ and β are learned: the network may undo it all", BLUE, 84),
               ("kept for later: running mean = 0.9 · 0 + 0.1 · 5 = 0.50", INK, 94)])  # fmt: skip

    return draw


@scene("adam-by-hand", frames=110, widths=(1, 1.9))
def adam_by_hand():
    rows, w, m, v = [], 1.0, 0.0, 0.0
    for t in range(1, 6):
        g = 2 * w
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        a, b = m / (1 - 0.9**t), v / (1 - 0.999**t)
        rows.append((t, w, g, m, v, a, b, 0.1 * a / np.sqrt(b)))
        w -= rows[-1][-1]
    cols = list(zip(*rows, strict=True))

    def text(values, digits):
        return [f"{x:.{digits}f}" for x in values]

    def draw(i, picture, table):
        k = 0 if i < 58 else min((i - 58) // 11 + 1, 4)
        t = np.arange(1, 6)
        curve(picture, t, np.array(cols[2]), k, ORANGE, "slope g")
        if i >= 14:
            curve(picture, t, np.array(cols[3]), k, AXIS, "average m")
        if i >= 34:
            curve(picture, t, np.array(cols[5]), k, BLUE, "corrected")
        picture.legend(loc="upper right", ncols=1)
        label(picture, f"Step {k + 1}", "step", "", (0.6, 5.4), (0, 3))
        u = k + 1
        since = (lambda f: 0 if k else f)
        sheet(table, i, "Loss = w², learning rate 0.1",
              [(-0.2, "t", cols[0][:u], SOFT, 0), (1.1, "w", text(cols[1][:u], 2), INK, 0), (2.4, "g", text(cols[2][:u], 2), ORANGE, since(6)),
               (3.8, "m", text(cols[3][:u], 2), SOFT, since(14)), (5.4, "v", text(cols[4][:u], 4), SOFT, since(22)), (6.9, "m̂", text(cols[5][:u], 2), BLUE, since(34)),
               (8.4, "v̂", text(cols[6][:u], 2), BLUE, since(40)), (10, "step", text(cols[7][:u], 3), AQUA, since(46))], (),
              [("m = 0.9 · m + 0.1 · g,  v = 0.999 · v + 0.001 · g²", SOFT, 14), ("m̂ = m / (1 − 0.9ᵗ),  v̂ = v / (1 − 0.999ᵗ)", BLUE, 34),
               ("step = 0.1 · m̂ / √v̂, and w becomes w − step", AQUA, 46)], rows=5)  # fmt: skip

    return draw


@scene("dropout-by-hand", frames=110, widths=(1, 1.35))
def dropout_by_hand():
    h = np.array([2, 4, 6])
    masks = np.array([[(c >> b) & 1 for b in (2, 1, 0)] for c in range(7, -1, -1)])
    kept = masks @ h

    def draw(i, picture, table):
        k = min(i // 9, 7)
        shown = np.array([1, 1, 1]) if i >= 100 else masks[k]
        for c in range(3):
            if shown[c]:
                picture.bar(c, h[c], 0.6, color=BLUE)
            else:
                picture.bar(c, h[c], 0.6, color=AXIS, alpha=0.35)
        label(picture, "Later: everybody works" if i >= 100 else f"Draw {k + 1} of 8", "hidden neuron", "value", (-0.6, 2.6), (0, 7))
        picture.set_xticks([0, 1, 2], ["h₁", "h₂", "h₃"])
        u = k + 1
        signs = [" ".join("●" if s else "○" for s in m) for m in masks[:u]]
        sheet(table, i, "Every possible draw, p = 0.5",
              [(2, "switched on", signs, INK, 0), (5.6, "sum", kept[:u], ORANGE, 0), (10, "sum / (1 − 0.5)", 2 * kept[:u], BLUE, 0)],
              [(-0.6, "mean of all", SOFT, 74), (5.6, kept.mean(), ORANGE, 78), (10, 2 * kept.mean(), BLUE, 84)],
              [("all three switched on: 2 + 4 + 6 = 12", INK, 90)], rows=8)  # fmt: skip

    return draw


def grid_of(ax, numbers, left, top, size=1.0, color=INK, edge=AXIS, fontsize=9.5):
    """A block of numbers in boxes; (left, top) is its upper left corner."""
    rows, columns = np.shape(numbers)
    for r in range(rows + 1):
        ax.plot([left, left + columns * size], [top - r * size] * 2, color=edge, lw=0.8)
    for c in range(columns + 1):
        ax.plot([left + c * size] * 2, [top, top - rows * size], color=edge, lw=0.8)
    for r in range(rows):
        for c in range(columns):
            if (text := number(numbers[r][c])) != "":
                ax.text(left + (c + 0.5) * size, top - (r + 0.5) * size, text, ha="center", va="center", fontsize=fontsize, color=color)


def bare(ax, title, xlim, ylim):
    label(ax, title, xlim=xlim, ylim=ylim, ticks=False)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


@scene("convolution-by-hand", frames=120, panels=("2d",) * 3, widths=(1, 1.15, 0.75))
def convolution_by_hand():
    image = np.array([[0, 0, 2, 2, 2], [0, 0, 2, 2, 2], [0, 1, 2, 2, 0], [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]])
    kernel = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    out = np.array([[(image[r : r + 3, c : c + 3] * kernel).sum() for c in range(3)] for r in range(3)])
    begin = [0, 40, 52, 62, 71, 80, 89, 98, 107]  # the first position takes its time

    def draw(i, left, middle, right):
        k = sum(i >= b for b in begin) - 1
        r, c = divmod(k, 3)
        r0, c0 = divmod(max(k - 1, 0), 3)
        part = float(smooth((i - begin[k] + 1) / 4)) if k else 1.0
        y, x = r0 + (r - r0) * part, c0 + (c - c0) * part
        grid_of(left, image, 0, 5)
        left.plot([x, x + 3, x + 3, x, x], [5 - y, 5 - y, 2 - y, 2 - y, 5 - y], color=ORANGE, lw=3)
        bare(left, "The image: 5 × 5 numbers", (-0.2, 5.2), (-0.4, 5.3))
        window = image[r : r + 3, c : c + 3]
        first = k == 0
        grid_of(middle, window, 0, 5, 0.9, ORANGE)
        middle.text(3.05, 3.65, "×", ha="center", va="center", color=SOFT, fontsize=13)
        grid_of(middle, kernel, 3.4, 5, 0.9, BLUE)
        if not first or i >= 14:
            products = (window * kernel).ravel()
            shown = 9 if not first else min((i - 14) // 2 + 1, 9)
            middle.text(3.05, 1.55, "=", ha="center", va="center", color=SOFT, fontsize=13)
            grid_of(middle, [[int(products[3 * a + b]) if 3 * a + b < shown else "" for b in range(3)] for a in range(3)], 0, 1.9, 0.62, INK)
            if shown == 9:
                middle.text(3.5, 1.0, f"sum: {number(int(out[r, c]))}", va="center", color=AQUA, fontsize=12, weight="bold")
        bare(middle, "Window × kernel", (-0.2, 6.4), (-0.4, 5.3))
        done = k + 1 if (not first or i >= 34) else 0
        grid_of(right, [[int(out[a, b]) if 3 * a + b < done else "" for b in range(3)] for a in range(3)], 0, 4, 1, AQUA)
        bare(right, "The output: 3 × 3", (-0.2, 3.2), (-0.4, 5.3))

    return draw


@scene("rnn-by-hand", frames=100, widths=(1, 1.75))
def rnn_by_hand():
    x, h, rows = np.array([2.0, 0, 0, -1]), 0.0, []
    trace = 1.0
    for t, value in enumerate(x):
        total = 0.5 * value + 0.8 * h
        new = np.tanh(total)
        slope = 0.8 * (1 - new**2)
        trace = trace * slope if t else 1.0
        rows.append((t + 1, int(value), h, total, new, slope if t else "", trace))
        h = new
    cols = list(zip(*rows, strict=True))

    def draw(i, picture, table):
        k = min(i // 14, 3)
        t = np.arange(1, 5)
        picture.axhline(0, color=AXIS, lw=1)
        curve(picture, t, np.array(cols[4]), k, BLUE, "hidden state h")
        if i >= 62:
            curve(picture, t, np.array(cols[6]), min((i - 62) // 7, 3), ORANGE, "echo of step 1")
        picture.legend(loc="upper right")
        label(picture, f"After input {k + 1}", "step", "", (0.7, 4.3), (-0.6, 1.4))
        u = k + 1
        columns = [(-0.1, "step", cols[0][:u], SOFT, 0), (1.3, "input x", cols[1][:u], INK, 0), (3, "old h", cols[2][:u], SOFT, 0),
                   (5.2, "0.5·x + 0.8·h", cols[3][:u], ORANGE, 0), (6.8, "new h", cols[4][:u], BLUE, 0)]  # fmt: skip
        if i >= 62:
            upto = min((i - 62) // 7 + 1, 4)
            columns += [(8.3, "factor", cols[5][:upto], ORANGE, 0), (10, "echo", cols[6][:upto], ORANGE, 0)]
        sheet(table, i, "One number of memory, four inputs", columns, (),
              [("new h = tanh(0.5 · x + 0.8 · old h)", BLUE, 4), ("factor = 0.8 · (1 − h²): how much of a change in old h survives", ORANGE, 62),
               ("echo = all factors so far, multiplied", ORANGE, 70)], rows=4)  # fmt: skip

    return draw


@scene("attention-by-hand", frames=120, widths=(1, 1.9))
def attention_by_hand():
    keys = np.array([(2.0, 2, 0, 0), (0, 0, 2, 0), (1, 0, 0, 1)])
    queries = np.array([(1.0, 1, 0, 1), (0, 0, 1, 1)])
    values = np.array([3.0, -1, 2])
    names, colors = ["cat", "sat", "mat"], [BLUE, ORANGE, AQUA]
    all_shares = N.shares(queries @ keys.T / 2)

    def text(vector):
        return "(" + ", ".join(str(int(a)) for a in vector) + ")"

    def draw(i, bars, table):
        k, moved = state(i, 90, 30, 2)
        share = glide(all_shares, k, moved)
        if i >= 34:
            for c in range(3):
                bars.bar(c, share[c], 0.62, color=colors[c])
        label(bars, "How much to take from each", "", "share", (-0.6, 2.6), (0, 1))
        bars.set_xticks([0, 1, 2], names)
        scores = queries[k] @ keys.T
        since = (lambda f: 0 if k else f)
        share = all_shares[k]
        sheet(table, i, f"The question of this word: q = {text(queries[k])}",
              [(0, "", names, SOFT, 0), (2.1, "key k", [text(a) for a in keys], INK, 0), (3.3, "q · k", scores.astype(int), BLUE, since(8)),
               (4.4, "/ √4", scores / 2, BLUE, since(18)), (5.6, "e^", np.exp(scores / 2), BLUE, since(26)), (6.9, "share", share, ORANGE, since(34)),
               (8.1, "value v", values, INK, since(44)), (10, "share · v", share * values, AQUA, since(52))],
              [(-0.6, "sum", SOFT, since(30)), (5.6, np.exp(scores / 2).sum(), BLUE, since(30)), (6.9, 1.0, ORANGE, since(40)), (10, (share * values).sum(), AQUA, since(58))],
              [("q · k: multiply place by place, then add: do they match?", BLUE, 8), ("√4: the vectors have 4 numbers", SOFT, 18),
               (f"the answer for this word: {number(float((share * values).sum()))}", AQUA, since(62))])  # fmt: skip

    return draw


@scene("vae-by-hand", frames=120, widths=(1, 1.75))
def vae_by_hand():
    cases = np.array([(1.5, 0.2), (1.5, 1.0), (0.0, 1.0), (1.0, 0.6)])  # center and spread
    eps, x = 0.5, 0.8
    z = cases[:, 0] + cases[:, 1] * eps
    out = 0.6 * z
    miss = (out - x) ** 2 * 5
    kl = (cases[:, 0] ** 2 + cases[:, 1] ** 2 - 1 - np.log(cases[:, 1] ** 2)) / 2
    grid = np.linspace(-3.5, 3.5, 120)

    def bell(m, s):
        return np.exp(-((grid - m) ** 2) / (2 * s**2)) / (s * np.sqrt(2 * np.pi))

    def draw(i, picture, table):
        k, moved = state(i, 60, 17, 4)
        m, s = glide(cases, k, moved)
        picture.plot(grid, bell(0, 1), color=SOFT, label="target bell (0, 1)")
        picture.fill_between(grid, bell(m, s), color=BLUE, alpha=0.18, lw=0)
        picture.plot(grid, bell(m, s), color=BLUE, label="bell of this example")
        dots(picture, m + s * eps, 0, ORANGE, 110, zorder=5, clip_on=False)
        picture.legend(loc="upper left")
        label(picture, f"μ = {number(cases[k, 0])}, σ = {number(cases[k, 1])}", "z (dot: the draw)", "", (-3.5, 3.5), (0, 2.9))
        u = k + 1
        since = (lambda f: 0 if k else f)
        sheet(table, i, "The same picture x = 0.8, four encoders",
              [(0.4, "μ", cases[:u, 0], BLUE, 0), (1.7, "σ", cases[:u, 1], BLUE, 0), (4, "z = μ + σ·0.5", z[:u], ORANGE, since(10)), (5.8, "x̂ = 0.6·z", out[:u], INK, since(20)),
               (7.2, "miss", miss[:u], ORANGE, since(28)), (8.4, "KL", kl[:u], AQUA, since(38)), (10, "loss", (miss + kl)[:u], INK, since(48))], (),
              [("0.5 is the random draw ε, the same for all rows", ORANGE, 10), ("miss = 5 · (x̂ − x)²", ORANGE, 28),
               ("KL = ½ · (μ² + σ² − 1 − ln σ²)", AQUA, 38)], rows=4)  # fmt: skip

    return draw


@scene("diffusion-by-hand", frames=110, widths=(1, 1.7))
def diffusion_by_hand():
    x0, noise, kept = np.array([2.0, 1.0]), np.array([0.5, -1.0]), np.array([1.0, 0.9, 0.5, 0.1])
    a, b = np.sqrt(kept), np.sqrt(1 - kept)
    path = a[:, None] * x0 + b[:, None] * noise
    fine = np.linspace(1, 0, 60)
    whole = np.sqrt(fine)[:, None] * x0 + np.sqrt(1 - fine)[:, None] * noise

    def draw(i, plane, table):
        k = 0 if i < 12 else min((i - 12) // 18 + 1, 3)
        part = float(smooth((i - 12 - 18 * (k - 1) + 1) / 10)) if k else 1.0
        now = np.interp(part, [0, 1], [kept[max(k - 1, 0)], kept[k]])
        plane.plot(*whole.T, color=AXIS, lw=1.2)
        dots(plane, *x0, BLUE, 110)
        dots(plane, *noise, ORANGE, 110)
        dots(plane, *(np.sqrt(now) * x0 + np.sqrt(1 - now) * noise), INK, 130, zorder=5)
        plane.annotate("picture", x0, (-6, 9), textcoords="offset points", ha="right", color=BLUE)
        plane.annotate("noise", noise, (9, -4), textcoords="offset points", color=ORANGE)
        label(plane, f"ᾱ = {kept[k]:g}", "first number", "second number", (-0.4, 2.6), (-1.5, 1.7))
        u = k + 1
        lines = [("mix = √ᾱ · picture + √(1 − ᾱ) · noise", INK, 12), ("first number of the picture: 2, of the noise: 0.5", SOFT, 12)]
        columns = [(0.4, "ᾱ", [f"{q:g}" for q in kept[:u]], INK, 0), (2, "√ᾱ", a[:u], BLUE, 0), (3.8, "√(1 − ᾱ)", b[:u], ORANGE, 0),
                   (5.4, "√ᾱ · 2", 2 * a[:u], BLUE, 0), (7.6, "√(1 − ᾱ) · 0.5", b[:u] * 0.5, ORANGE, 0), (9.2, "mix", path[:u, 0], INK, 0)]  # fmt: skip
        if i >= 76:
            lines += [("the network sees the mix and must name the noise: 0.5", AQUA, 76),
                      (f"then: ({number(path[3, 0])} − {number(b[3])} · 0.5) / {number(a[3])} = 2: the picture is back", AQUA, 88)]
        sheet(table, i, "Jump to any noise level", columns, (), lines, rows=4)

    return draw


@scene("contrastive-by-hand", frames=120, widths=(1, 1.7))
def contrastive_by_hand():
    likeness = np.array([(0.9, 0.3, 0.1), (0.2, 0.8, 0.4), (0.5, 0.3, 0.6)])
    heats = [1.0, 0.5, 0.1]
    pictures, texts = ["🐱", "🐶", "🚗"], ["\"a cat\"", "\"a dog\"", "\"a car\""]
    names = ["cat photo", "dog photo", "car photo"]

    def draw(i, block, table):
        k, _ = state(i, 84, 18, 3)
        heat = heats[k]
        share = N.shares(likeness / heat)
        show = i >= 30
        numbers = share if show else likeness
        colors = [[AQUA if r == c else SOFT for c in range(3)] for r in range(3)]
        for r in range(3):
            for c in range(3):
                strength = numbers[r, c]
                block.fill([c, c + 0.96, c + 0.96, c], [3 - r, 3 - r, 2.04 - r, 2.04 - r], color=AQUA if r == c else ORANGE, alpha=round(0.08 + 0.55 * float(strength), 2), lw=0)
                block.text(c + 0.48, 2.52 - r, number(float(strength)), ha="center", va="center", color=INK, fontsize=10.5, weight="bold" if r == c else "normal")
            block.text(-0.1, 2.52 - r, names[r], ha="right", va="center", color=SOFT)
            block.text(r + 0.48, 3.12, texts[r], ha="center", color=SOFT)
        bare(block, "Shares in each row" if show else "Similarity of photo and text", (-1.35, 3.1), (-0.5, 3.6))
        since = (lambda f: 0 if k else f)
        diagonal = np.diag(share)
        sheet(table, i, f"Temperature τ = {heat:g}",
              [(1.4, "photo", ["cat", "dog", "car"], SOFT, 0), (3.6, "own text", np.diag(likeness), AQUA, 6), (5.4, "/ τ", np.diag(likeness) / heat, AQUA, since(16)),
               (7.6, "share", diagonal, BLUE, since(30)), (10, "−ln(share)", -np.log(diagonal), ORANGE, since(46))],
              [(-0.6, "mean: the loss", SOFT, since(56)), (10, float(-np.log(diagonal).mean()), INK, since(56))],
              [("share = e^(own / τ) / sum over the row", BLUE, 30), ("the same again for each column: which photo fits?", SOFT, 64),
               ("small τ: even small gaps count a lot", AQUA, 84)])  # fmt: skip

    return draw


@scene("memory-by-hand", frames=110, widths=(1, 1.7))
def memory_by_hand():
    parts, colors = ["weights", "slopes", "Adam: m and v", "activations"], [BLUE, AQUA, SOFT, ORANGE]
    plans = np.array([(4.0, 4, 8, 24), (4, 4, 8, 12), (4, 4, 8, 3), (4, 4, 8, 0.6)])
    names = ["plain", "bf16", "batch / 4", "checkpoints"]

    def draw(i, bars, table):
        k = 0 if i < 44 else min((i - 44) // 18 + 1, 3)
        for j in range(k + 1):
            low = 0
            grown = float(smooth((i - (44 + 18 * (j - 1)) + 1) / 6)) if j else 1.0
            for p in range(4):
                if j or i >= 8 * p:
                    height = plans[j, p] if j == 0 else plans[j - 1, p] + (plans[j, p] - plans[j - 1, p]) * grown
                    bars.bar(j, height, 0.62, bottom=low, color=colors[p])
                    low += height
        label(bars, f"{plans[k].sum():.1f} GB".replace(".0 ", " "), "", "GB of GPU memory", (-0.6, 3.6), (0, 44))
        bars.set_xticks(range(4), ["plain", "bf16", "batch / 4", "checkp."])
        columns = [(2.4, "", parts, SOFT, 0)]
        for j in range(k + 1):
            columns.append((4.2 + 1.95 * j, names[j], [f"{q:g}" for q in plans[j]], INK if j == k else SOFT, 1 if j == 0 else 0))
        foot = [(-0.6, "sum", SOFT, 30)] + [(4.2 + 1.95 * j, f"{plans[j].sum():.1f}".removesuffix(".0"), INK, 30 if j == 0 else 0) for j in range(k + 1)]
        sheet(table, i, "A model with 1 billion parameters, in GB", columns, foot,
              [("4 bytes per number: 1 billion × 4 = 4 GB", BLUE, 4), ("Adam keeps two numbers per weight: 8 GB", SOFT, 18),
               ("activations: 24 GB is an example, it grows with the batch", ORANGE, 26)])  # fmt: skip

    return draw
