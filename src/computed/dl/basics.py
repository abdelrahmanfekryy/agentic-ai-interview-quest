"""Chapters 1 to 6: one neuron, walking downhill, hidden layers, losses, backpropagation, the training loop."""

import numpy as np

from computed.dl import nets as N
from computed.scene import (
    AQUA,
    AXIS,
    BLUE,
    INK,
    ORANGE,
    SOFT,
    classes,
    curve,
    dots,
    label,
    mesh,
    photo,
    regions,
    scene,
    smooth,
    tint,
)

LEVELS = [tint(BLUE, s) for s in (0.42, 0.33, 0.25, 0.18, 0.12, 0.07, 0.03)]  # a valley: dark blue is low


def valley(ax, a, b, loss, levels):
    ax.contourf(a, b, loss, levels=[-1, *levels], colors=LEVELS[: len(levels)], zorder=0)
    ax.grid(False)


@scene("neuron-border", frames=100)
def neuron_border():
    rng = np.random.default_rng(2)
    X = np.r_[rng.normal((-1.1, -0.6), 0.55, (14, 2)), rng.normal((1.2, 1.0), 0.55, (14, 2))]
    y = np.repeat([0, 1], 14)
    a, b, grid = mesh((-3, 3), (-3, 3), 60)

    def draw(i, plane, sums):
        angle = np.radians(130 - 88 * smooth(i / 38))
        bias = 1.6 - 1.75 * smooth((i - 42) / 28)
        size = 1 + 1.2 * smooth((i - 74) / 22)
        w = size * np.array([np.cos(angle), np.sin(angle)])
        bias *= size
        regions(plane, a, b, (grid @ w + bias > 0).astype(int))
        foot = -bias * w / (w @ w)
        along = np.array([-w[1], w[0]]) / size
        plane.plot(*np.array([foot - 9 * along, foot + 9 * along]).T, color=INK, lw=2)
        plane.plot(*np.array([foot, foot + w / size]).T, color=AQUA, lw=3)
        dots(plane, *(foot + w / size), AQUA, 60, zorder=5)
        classes(plane, X, y)
        label(plane, f"w = ({w[0]:.1f}, {w[1]:.1f}), b = {bias:.1f}".replace("-", "−"), "feature x₁", "feature x₂", (-3, 3), (-3, 3))
        z = X @ w + bias
        sums.axvline(0, color=INK, lw=2)
        classes(sums, np.c_[z, np.arange(28)], y)
        wrong = int(((z > 0) != y).sum())
        label(sums, f"The sum for each point: {wrong} on the wrong side", "w₁x₁ + w₂x₂ + b", "", (-7, 7), (-1, 28))
        sums.set_yticks([])

    return draw


@scene("loss-landscape", frames=85, panels=("2d",) * 3)
def loss_landscape():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 2)) @ np.array([[1.0, 0.5], [0, 0.8]])
    y = X @ [1.5, -0.5] + rng.normal(0, 0.3, 40)

    def loss(w):
        return ((X @ np.asarray(w).T - y[:, None]) ** 2).mean(0)

    a, b, grid = mesh((-2.6, 3.4), (-3, 3), 70)
    surface = loss(grid).reshape(a.shape)
    cases = []
    limit = 1 / np.linalg.eigvalsh(X.T @ X / 40)[-1]  # a larger learning rate than this diverges
    for rate, name in [(0.03, "too small"), (0.3, "good"), (round(limit * 1.12, 2), "too large")]:
        path = [np.array([-2.0, 2.0])]
        for _ in range(14):
            path.append(path[-1] - rate * 2 / 40 * X.T @ (X @ path[-1] - y))
        cases.append((rate, name, np.array(path)))

    def draw(i, *axes):
        step, part = divmod(i, 6)
        for ax, (rate, name, path) in zip(axes, cases, strict=True):
            at = path[-1] if step >= 14 else path[step] + (path[step + 1] - path[step]) * smooth(part / 5)
            valley(ax, a, b, surface, surface.min() + np.array([0.15, 1, 3, 7, 13, 22, 80]))
            ax.plot(1.5, -0.5, "+", color=INK, ms=11, mew=2)
            ax.plot(*np.vstack([path[: min(step, 14) + 1], at]).T, color=INK, lw=1.2, marker="o", ms=3)
            dots(ax, *at, ORANGE, 90, zorder=5)
            now = loss([path[min(step, 14)]])[0]
            label(ax, f"{name}: η = {rate}", "weight w₁", "", (-2.6, 3.4), (-3, 3))
            ax.text(0.04, 0.04, f"step {min(step, 14)}: loss {now:,.2f}", transform=ax.transAxes, color=INK, bbox={})
        axes[0].set_ylabel("weight w₂")

    return draw


@scene("batch-noise", frames=81)
def batch_noise():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 256)
    y = 1.4 * x + 0.6 + rng.normal(0, 0.9, 256)

    def full(w):
        return ((np.outer(np.atleast_2d(w)[:, 0], x) + np.atleast_2d(w)[:, 1:] - y) ** 2).mean(1)

    reads, paths = 32 * np.arange(81), []  # rows read at each frame: ten passes over 256 rows
    for size in (256, 16, 1):
        w, path, draws = np.array([-1.4, -1.6]), [], N.batches(np.random.default_rng(5), 256, size)
        path.append(w)
        for _ in range(2560 // size):
            rows = next(draws)
            miss = w[0] * x[rows] + w[1] - y[rows]
            w = w - 0.03 * 2 * np.array([(miss * x[rows]).mean(), miss.mean()])
            path.append(w)
        paths.append(np.array(path)[reads // size])
    losses = [full(p) for p in paths]
    a, b, grid = mesh((-2, 2.6), (-2.2, 2), 60)
    surface = full(grid).reshape(a.shape)
    looks = [("all 256 rows", ORANGE), ("16 rows", BLUE), ("1 row", AQUA)]

    def draw(i, ground, result):
        valley(ground, a, b, surface, surface.min() + np.array([0.05, 0.4, 1.4, 3.2, 6, 10, 40]))
        for (name, color), path, loss in zip(looks, paths, losses, strict=True):
            ground.plot(*path[: i + 1].T, color=color, lw=1.6)
            dots(ground, *path[i], color, 80, zorder=5)
            curve(result, reads / 256, loss, i, color, name)
        label(ground, "Where the weights are", "weight w", "bias b", (-2, 2.6), (-2.2, 2))
        result.set_yscale("log")
        label(result, f"{reads[i]:,} rows read", "passes over the data (epochs)", "loss on all rows", (-0.3, 10.3), (0.6, 40))
        result.legend(loc="upper right")

    return draw


@scene("xor-fold", frames=90)
def xor_fold():
    rng = np.random.default_rng(0)
    corner = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1.0)])
    X = np.repeat(corner, 12, 0) + rng.normal(0, 0.2, (48, 2))
    y = np.repeat([0, 1, 1, 0], 12)
    net, step, states = N.MLP(np.random.default_rng(11), (2, 2, 2), "tanh"), N.Adam(0.03), []
    lines = [np.c_[np.full(25, v), np.linspace(-1.6, 1.6, 25)] for v in np.linspace(-1.6, 1.6, 9)]
    lines += [line[:, ::-1] for line in lines]
    a, b, grid = mesh((-1.7, 1.7), (-1.7, 1.7), 70)
    shown = {int(s) for s in np.linspace(0, 1, 90) ** 1.4 * 160}
    order = (np.linspace(0, 1, 90) ** 1.4 * 160).astype(int)
    for t in range(161):
        if t in shown:
            hidden = net.layers[0]
            last = net.layers[1]
            states.append((t, hidden(N.T(X)).data, [hidden(N.T(line)).data for line in lines],
                           last.w.data[:, 1] - last.w.data[:, 0], last.b.data[1] - last.b.data[0],
                           net(grid).data.argmax(1), N.accuracy(net, X, y)))  # fmt: skip
        loss = N.cross_entropy(net(X), y)
        loss.backward()
        step(net.params)
    at = {s[0]: s for s in states}

    def draw(i, plane, inside):
        t, H, bent, w, c, predicted, right = at[order[i]]
        predicted = at[order[i - i % 3]][5]
        regions(plane, a, b, predicted)
        classes(plane, X, y)
        label(plane, f"What goes in: {right:.0%} right", "input x₁", "input x₂", (-1.7, 1.7), (-1.7, 1.7))
        for line in bent:
            inside.plot(*line.T, color=AXIS, lw=0.8)
        if abs(w).max() > 1e-6:
            foot, along = -c * w / (w @ w), np.array([-w[1], w[0]]) / np.hypot(*w)
            inside.plot(*np.array([foot - 9 * along, foot + 9 * along]).T, color=INK, lw=2.2)
        classes(inside, H, y)
        label(inside, f"What the hidden layer makes of it (step {t})", "hidden neuron h₁", "hidden neuron h₂", (-1.15, 1.15), (-1.15, 1.15))
        inside.grid(False)

    return draw


@scene("relu-pieces", frames=90)
def relu_pieces():
    x = np.linspace(-1, 1, 301)
    wave = np.sin(3 * np.pi * x) * (0.6 + 0.5 * x)
    options, bends, fits, parts = np.linspace(-0.98, 0.98, 99), [], [], []
    for n in range(13):
        if n:  # the new neuron bends where that lowers the error most; then all output weights are refitted

            def error(c):
                H = np.c_[np.ones_like(x), x, np.maximum(0, x[:, None] - np.array([*bends, c]))]
                return ((H @ np.linalg.lstsq(H, wave, rcond=None)[0] - wave) ** 2).mean()

            bends.append(min(options, key=error))
        H = np.c_[np.ones_like(x), x, np.maximum(0, x[:, None] - np.array(bends))] if bends else np.c_[np.ones_like(x), x]
        weights = np.linalg.lstsq(H, wave, rcond=None)[0]
        fits.append(H @ weights)
        parts.append(H[:, 2:] * weights[2:])
    errors = np.array([((f - wave) ** 2).mean() for f in fits])

    def draw(i, picture, neurons):
        k, moved = min(i // 7, 12), smooth((i % 7) / 4)
        now = fits[k] if not k else fits[k - 1] + (fits[k] - fits[k - 1]) * (1 if i >= 84 else moved)
        picture.plot(x, wave, color=SOFT, lw=1.4, label="target")
        picture.plot(x, now, color=BLUE, lw=2.5, label="network")
        if k:
            at = np.array(bends[:k])
            dots(picture, at, np.interp(at, x, now), ORANGE, 40, zorder=5)
        label(picture, f"{k} hidden neurons, error {errors[k]:.4f}", "input x", "output", (-1, 1), (-1.3, 1.5))
        picture.legend(loc="upper left", ncols=2)
        for j in range(k):
            neurons.plot(x, parts[k][:, j], color=ORANGE if j == k - 1 else AXIS, lw=2.2 if j == k - 1 else 1.2)
        label(neurons, "The same neurons, one line each", "input x", "weight × ReLU", (-1, 1), (-10, 10))

    return draw


@scene("depth-folds", frames=84)
def depth_folds():
    x = np.linspace(0, 1, 513)

    def tent(z):
        return 2 * np.maximum(0, z) - 4 * np.maximum(0, z - 0.5)  # one layer: two ReLU neurons

    folds = [x]
    for _ in range(6):
        folds.append(tent(folds[-1]))
    layers = np.arange(1, 7)
    deep, wide = 2.0**layers, 2.0 * layers + 1

    def draw(i, picture, count):
        k, moved = min(i // 14, 5), smooth((i % 14) / 9)
        if i >= 80:
            moved = 1
        now = folds[k] + (folds[k + 1] - folds[k]) * moved
        picture.plot(x, now, color=BLUE, lw=2)
        label(picture, f"{k + 1} layer{'s' * (k > 0)} of 2 neurons: {2 ** (k + 1)} pieces", "input x", "output", (0, 1), (-0.05, 1.12))
        curve(count, 2 * layers, deep, k, BLUE, "deep: 2 neurons per layer")
        curve(count, 2 * layers, wide, k, ORANGE, "wide: all in one layer")
        for value, color, up in [(deep[k], BLUE, 9), (wide[k], ORANGE, -15)]:
            count.annotate(f"{value:.0f}", (2 * layers[k], value), (0, up), textcoords="offset points", ha="center", color=color)
        label(count, "Straight pieces with the same neurons", "neurons in total", "pieces", (1, 13), (-6, 74))
        count.legend(loc="upper left")

    return draw


@scene("cross-entropy", frames=90)
def cross_entropy():
    p = np.linspace(0.002, 0.998, 250)
    score = np.linspace(4.5, -6, 90)
    at = N.logistic(score)

    def draw(i, loss, push):
        q = at[i]
        for ax, blue, orange, now in [
            (loss, -np.log(p), (1 - p) ** 2, (-np.log(q), (1 - q) ** 2)),
            (push, 1 - p, 2 * p * (1 - p) ** 2, (1 - q, 2 * q * (1 - q) ** 2)),
        ]:
            ax.plot(p, blue, color=BLUE, label="cross-entropy")
            ax.plot(p, orange, color=ORANGE, label="squared error")
            dots(ax, q, now[0], BLUE, 110, zorder=5)
            dots(ax, q, now[1], ORANGE, 110, zorder=5)
            ax.legend(loc="upper right")
        label(loss, f"Loss at {q:.1%}: {-np.log(q):.2f} and {(1 - q) ** 2:.2f}", "share given to the true class", "loss", (-0.03, 1.03), (-0.2, 6.6))
        label(push, f"Push on the score: {1 - q:.2f} and {2 * q * (1 - q) ** 2:.2f}", "share given to the true class", "size of the slope", (-0.03, 1.03), (-0.04, 1.32))

    return draw


@scene("gradient-check", frames=78)
def gradient_check():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(20, 3)), rng.integers(0, 2, 20)
    net = N.MLP(rng, (3, 6, 2), "tanh")

    def value(shift):
        first = net.layers[0].w
        old = first.data.copy()
        first.data[pick] += shift
        out = float(N.cross_entropy(net(X), y).data)
        first.data = old
        return out

    loss = N.cross_entropy(net(X), y)
    loss.backward()
    pick = np.unravel_index(abs(net.layers[0].w.grad).argmax(), net.layers[0].w.shape)  # the steepest weight
    true = net.layers[0].w.grad[pick]
    sizes = 10.0 ** -np.arange(0, 13)
    one = np.array([abs((value(e) - value(0)) / e / true - 1) for e in sizes])
    two = np.array([abs((value(e) - value(-e)) / (2 * e) / true - 1) for e in sizes])
    span = np.linspace(-1.6, 1.6, 81)
    line = np.array([value(s) for s in span])

    def draw(i, picture, errors):
        k = min(i // 6, 12)
        e = 1.3 * 10 ** (-min(i, 60) / 26)
        picture.plot(span, line, color=AXIS, lw=2)
        picture.plot(span, value(0) + true * span, color=INK, lw=1.2, ls="--")
        ends = np.array([-e, e])
        heights = np.array([value(-e), value(e)])
        tilt = (heights[1] - heights[0]) / (2 * e)
        picture.plot(span, heights.mean() + tilt * span, color=BLUE, lw=2)
        dots(picture, ends, heights, BLUE, 80, zorder=5)
        label(picture, "Nudge one weight both ways, join the dots", "change of the weight", "loss", (-1.6, 1.6), (line.min() - 0.05, line.max() + 0.02))
        curve(errors, sizes, one, k, ORANGE, "one way")
        curve(errors, sizes, two, k, BLUE, "both ways")
        errors.set_xscale("log")
        errors.set_yscale("log")
        label(errors, f"Nudge {sizes[k]:.0e}: error {two[k]:.0e}".replace("e-0", "e-").replace("e+00", "").replace("-", "−"),
              "size of the nudge", "error compared with backpropagation", (3, 3e-13), (1e-12, 1e4))  # fmt: skip
        errors.legend(loc="upper left", ncols=2)

    return draw


@scene("border-training", frames=88)
def border_training():
    rng = np.random.default_rng(6)
    X, y = N.spirals(rng, 60, 0.32)
    V, v = N.spirals(rng, 400, 0.32)
    net, step = N.MLP(np.random.default_rng(1), (2, 48, 48, 2)), N.Adam(0.004)
    a, b, grid = mesh((-2.5, 2.5), (-2.5, 2.5), 90)
    steps = np.unique(np.r_[0, np.geomspace(10, 3000, 21).astype(int)])
    seen, train, valid = {}, [], []
    for t in range(steps[-1] + 1):
        if t in steps:
            seen[t] = net(grid).data.argmax(1)
            train.append(float(N.cross_entropy(net(X), y).data))
            valid.append(float(N.cross_entropy(net(V), v).data))
        loss = N.cross_entropy(net(X), y)
        loss.backward()
        step(net.params)
    train, valid, place = np.array(train), np.array(valid), np.maximum(steps, 6)
    best = valid.argmin()

    def draw(i, plane, losses):
        k = min(i // 4, len(steps) - 1)
        regions(plane, a, b, seen[steps[k]])
        classes(plane, X, y, 34)
        label(plane, f"Step {steps[k]:,}", "x₁", "x₂", (-2.5, 2.5), (-2.5, 2.5))
        curve(losses, place, train, k, BLUE, "training")
        curve(losses, place, valid, k, ORANGE, "validation")
        if k > best:
            losses.axvline(place[best], color=AXIS)
            losses.text(place[best] * 0.9, 0.06, "best", color=SOFT, ha="right")
        losses.set_xscale("log")
        label(losses, f"Loss: {train[k]:.2f} training, {valid[k]:.2f} validation", "step (logarithmic scale)", "cross-entropy", (5, 4000), (0, max(1.2, valid.max() * 1.1)))
        losses.legend(loc="upper left")

    return draw


@scene("digits-training", frames=88, panels=("2d",) * 3, widths=(0.8, 1.1, 1.3))
def digits_training():
    X, y, V, v = N.digits(0)
    net, step = N.MLP(np.random.default_rng(0), (64, 64, 10)), N.Adam(0.002)
    draws = N.batches(np.random.default_rng(0), len(X), 32)
    steps = np.unique(np.r_[0, np.geomspace(2, 800, 28).astype(int)])
    train, valid, outputs = [], [], []
    for t in range(steps[-1] + 1):
        if t in steps:
            train.append(N.accuracy(net, X, y))
            outputs.append(N.shares(net(V).data))
            valid.append((outputs[-1].argmax(1) == v).mean())
        rows = next(draws)
        N.cross_entropy(net(X[rows]), y[rows]).backward()
        step(net.params)
    outputs, train, valid = np.array(outputs), np.array(train), np.array(valid)
    # a hard digit: right in the end, but the network believed in a wrong class for long
    truth = outputs[:, np.arange(len(v)), v]
    late = np.where(truth[-1] > 0.8, (truth < 0.5).sum(0), -1)
    pick = late.argmax()
    place = np.maximum(steps, 1)

    def draw(i, picture, bars, result):
        at = min(i / 3, len(steps) - 1)
        k = int(at)
        after = min(k + 1, len(steps) - 1)
        photo(picture, V[pick].reshape(8, 8), f"A hard {v[pick]}")
        share = outputs[k][pick] + (outputs[after][pick] - outputs[k][pick]) * (at - k)
        for c in range(10):
            bars.barh(c, share[c], 0.7, color=BLUE if c == v[pick] else ORANGE)
        label(bars, f"Its share for {v[pick]}: {share[v[pick]]:.0%}", "share", "class", (0, 1), (-0.6, 9.6))
        bars.set_yticks(range(10))
        curve(result, place, train, k, BLUE, "training")
        curve(result, place, valid, k, ORANGE, "validation")
        result.set_xscale("log")
        label(result, f"Step {steps[k]}: {valid[k]:.1%} right", "step", "accuracy", (0.8, 1100), (0, 1.02))
        result.legend(loc="lower right")

    return draw
