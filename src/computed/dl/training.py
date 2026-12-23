"""Chapters 7 to 14: activations, gradients, initialization, normalization, shortcuts, optimizers, schedules, regularization."""

import numpy as np

from computed.dl import nets as N
from computed.dl.basics import valley
from computed.scene import AQUA, AXIS, BLUE, INK, ORANGE, SOFT, classes, curve, dots, label, mesh, photo, regions, scene, smooth


def loss_of(net, X, y):
    return float(N.cross_entropy(net(X), y).data)


def train(net, step, steps, X, y, size=32, seed=0, at=(), look=None, **options):
    """Train on random batches; returns look(net) at the steps in `at` (before that step's update)."""
    draws, seen = N.batches(np.random.default_rng(seed), len(X), size), []
    at = set(int(a) for a in at)
    for t in range(steps + 1):
        if t in at:
            seen.append(look(net))
        rows = next(draws)
        N.cross_entropy(net(X[rows], **options), y[rows]).backward()
        step(net.params)
    return np.array(seen)


@scene("activation-slopes", frames=100)
def activation_slopes():
    x = np.linspace(-6, 6, 241)
    at = np.r_[np.full(10, 0.3), np.linspace(0.3, 5, 28), np.full(10, 5), 5 - 10 * smooth(np.linspace(0, 1, 40)), np.full(12, -5)]
    looks = [("sigmoid", BLUE, "sigmoid"), ("tanh", AQUA, "tanh"), ("relu", ORANGE, "ReLU"), ("gelu", INK, "GELU")]

    def draw(i, shape, slope):
        for name, color, text in looks:
            value, tilt = N.ACTIVATIONS[name]
            for ax, f in ((shape, value), (slope, tilt)):
                ax.plot(x, f(x), color=color, label=text)
                dots(ax, at[i], f(at[i]), color, 90, zorder=5, clip_on=False)
        for ax in (shape, slope):
            ax.legend(loc="upper left")
        label(shape, f"Output at z = {at[i]:.1f}".replace("-", "−"), "weighted sum z", "", (-6, 6), (-1.4, 5.6))
        label(slope, "Slope: how much learning passes through", "weighted sum z", "", (-6, 6), (-0.2, 1.75))

    return draw


@scene("dead-relu", frames=99)
def dead_relu():
    X, y, V, v = N.digits(0)
    steps = np.unique(np.linspace(0, 600, 31).astype(int))
    runs = {}
    for rate in (0.3, 1.0):

        def look(net):
            h, fires = N.T(X), []
            for layer in net.layers[:-1]:
                h = layer(h)
                fires.append((h.data > 0).mean(0))
            return np.r_[np.concatenate(fires), N.accuracy(net, V, v)]

        net = N.MLP(np.random.default_rng(1), (64, 64, 64, 10))
        runs[rate] = train(net, N.SGD(rate), 600, X, y, at=steps, look=look)
    cx, cy = np.meshgrid(np.arange(16), np.arange(8))

    def draw(i, grid, result):
        k = min(max(i - 6, 0) // 3, 30)
        fires = runs[1.0][k][:-1]
        alive = fires > 0
        dots(grid, cx.ravel()[alive], cy.ravel()[alive], BLUE, 20 + 130 * fires[alive])
        grid.scatter(cx.ravel()[~alive], cy.ravel()[~alive], s=26, facecolors="none", edgecolors=ORANGE, linewidths=1.4)
        label(grid, f"Learning rate 1: {(~alive).sum()} of 128 neurons silent", "large dot: answers to many digits. Ring: to none", "", (-0.8, 15.8), (-0.8, 7.8))
        grid.set_xticks([])
        grid.set_yticks([])
        grid.grid(False)
        for rate, color in ((0.3, BLUE), (1.0, ORANGE)):
            silent = (runs[rate][:, :-1] == 0).mean(1)
            curve(result, steps, silent, k, color, f"learning rate {rate:g}: {runs[rate][k, -1]:.0%} right")
        label(result, "Silent neurons during training", "step", "share of silent neurons", (-15, 630), (-0.03, 1))
        result.legend(loc="upper left")

    return draw


@scene("vanishing-gradients", frames=90)
def vanishing_gradients():
    X, y, _, _ = N.digits(0)
    steps, looks = np.arange(0, 501, 25), [("sigmoid", ORANGE, "sigmoid"), ("relu", BLUE, "ReLU")]
    size, losses = {}, {}
    for name, *_ in looks:
        net = N.MLP(np.random.default_rng(0), (64,) * 20 + (10,), name)
        N.cross_entropy(net(X[:256]), y[:256]).backward()
        size[name] = np.array([np.sqrt((layer.w.grad**2).mean()) for layer in net.layers])
        losses[name] = train(net, N.Adam(0.001), 500, X, y, at=steps, look=lambda n: loss_of(n, X, y))
    layers = np.arange(1, 21)

    def draw(i, back, result):
        first = 20 - min(i // 2, 19)
        for name, color, text in looks:
            back.plot(layers[first - 1 :], size[name][first - 1 :], color=color, label=text)
            dots(back, layers[first - 1 :], size[name][first - 1 :], color, 40)
        back.set_yscale("log")
        label(back, f"The slope travels back: layer {first}", "layer (1 is next to the input)", "typical size of the slopes", (0, 21), (1e-16, 100))
        back.legend(loc="lower right")
        k = int(np.clip((i - 44) // 2, 0, 20))
        if i >= 44:
            for name, color, text in looks:
                curve(result, steps, losses[name], k, color, text)
            result.legend(loc="upper right")
        label(result, "The same two networks in training", "step", "loss", (-15, 520), (0, 3))

    return draw


@scene("gradient-clipping", frames=90)
def gradient_clipping():
    def loss(w):
        return 0.25 * (w + 1) ** 2 + 5 / (1 + np.exp(-18 * (w - 1.5)))

    def slope(w):
        s = 1 / (1 + np.exp(-18 * (w - 1.5)))
        return 0.5 * (w + 1) + 90 * s * (1 - s)

    grid = np.linspace(-9.5, 3.4, 400)
    paths = []
    for limit in (np.inf, 1.0):
        path = [3.34]
        for _ in range(14):
            g = slope(path[-1])
            path.append(path[-1] - 0.5 * np.clip(g, -limit, limit))
        paths.append(np.array(path))

    def draw(i, *axes):
        step, part = min(i // 6, 14), smooth((i % 6) / 4)
        for ax, path, name in zip(axes, paths, ("Without clipping", "Clipped to length 1"), strict=True):
            now = path[step] if step == 14 else path[step] + (path[step + 1] - path[step]) * part
            ax.plot(grid, loss(grid), color=AXIS, lw=2)
            seen = path[: step + 1]
            ax.plot(seen, loss(seen), color=BLUE, lw=1.2, marker="o", ms=4)
            dots(ax, now, loss(now), ORANGE, 110, zorder=5)
            label(ax, f"{name}, step {step}: loss {loss(path[step]):.1f}", "weight w", "loss", (-9.5, 3.4), (-1, 17))
            ax.text(1.2, 6.9, "cliff", color=SOFT, ha="right")

    return draw


@scene("symmetry", frames=80)
def symmetry():
    rng = np.random.default_rng(0)
    corner = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1.0)])
    X, y = np.repeat(corner, 12, 0) + rng.normal(0, 0.2, (48, 2)), np.repeat([0, 1, 1, 0], 12)
    steps, runs = np.arange(0, 241, 3), []
    for equal in (True, False):
        net, step, seen = N.MLP(np.random.default_rng(4), (2, 6, 2), "tanh"), N.Adam(0.03), []
        if equal:
            net.layers[0].w.data[:] = [[0.5], [-0.8]]
            net.layers[1].w.data[:] = [0.3, -0.3]
        for t in range(241):
            if t in steps:
                seen.append((net.layers[0].w.data.copy(), N.accuracy(net, X, y)))
            N.cross_entropy(net(X), y).backward()
            step(net.params)
        runs.append(seen)
    names = ["Six equal neurons", "Six random neurons"]

    def draw(i, *axes):
        for ax, seen, name in zip(axes, runs, names, strict=True):
            k = min(i, len(seen) - 1)
            path = np.array([w for w, _ in seen[: k + 1]])
            for n in range(6):
                color = [BLUE, ORANGE, AQUA][n % 3]
                ax.plot(path[:, 0, n], path[:, 1, n], color=color, lw=1.2)
                dots(ax, *path[-1, :, n], color, 90, zorder=5)
            label(ax, f"{name}: {seen[k][1]:.0%} right", "weight for x₁", "weight for x₂", (-3.4, 3.4), (-3.4, 3.4))
            ax.text(0.04, 0.04, f"step {steps[k]}", transform=ax.transAxes, color=SOFT)

    return draw


@scene("init-spread", frames=80)
def init_spread():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 256))
    looks = [("0.7 × He: too small", 0.7, ORANGE), ("He", 1.0, BLUE), ("1.4 × He: too large", 1.4, AQUA)]
    edges = np.linspace(-6, 6, 61)
    middle = (edges[1:] + edges[:-1]) / 2
    shapes, spreads = {}, {}
    for name, factor, _ in looks:
        h, shapes[name], spreads[name] = X, [], []
        for layer in range(10):
            z = h @ (np.random.default_rng(layer).normal(size=(256, 256)) * factor * np.sqrt((2 if layer else 1) / 256))
            shapes[name].append(np.histogram(z, edges, density=True)[0])
            spreads[name].append(z.std())
            h = np.maximum(z, 0)
        shapes[name], spreads[name] = np.array(shapes[name]), np.array(spreads[name])

    def draw(i, shape, spread):
        k, part = min(i // 8, 9), smooth((i % 8) / 5)
        before = max(k - 1, 0)
        for name, _, color in looks:
            now = shapes[name][before] + (shapes[name][k] - shapes[name][before]) * (1 if i >= 76 else part)
            shape.plot(middle, np.minimum(now, 2), color=color, label=name, lw=2.2)
            curve(spread, np.arange(1, 11), spreads[name], k, color, name)
        label(shape, f"Values in layer {k + 1}", "weighted sum z", "how often", (-6, 6), (0, 1.5))
        shape.legend(loc="upper left")
        spread.set_yscale("log")
        label(spread, "Spread of the values", "layer", "standard deviation", (0.5, 10.5), (0.01, 100))

    return draw


class Normed:
    """An MLP with ReLU, with or without batch norm in front of each ReLU."""

    def __init__(self, rng, sizes, normed):
        self.layers = [N.Dense(rng, a, b) for a, b in zip(sizes, sizes[1:], strict=False)]
        self.norms = [N.BatchNorm(b) for b in sizes[1:-1]] if normed else []

    def __call__(self, x, training=True):
        x = N.as_t(x)
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            if self.norms:
                x = self.norms[i](x, training)
            x = N.relu(x)
        return self.layers[-1](x)

    @property
    def params(self):
        return [p for part in self.layers + self.norms for p in part.params]


@scene("batch-norm", frames=80, panels=("2d",) * 3)
def batch_norm():
    X, y, _, _ = N.digits(0)
    steps, runs = np.arange(0, 401, 10), []
    for rate in (0.1, 0.5, 1.0):
        pair = []
        for normed in (False, True):
            net = Normed(np.random.default_rng(0), (64, 64, 64, 64, 10), normed)
            pair.append(train(net, N.SGD(rate), 400, X, y, 64, at=steps, look=lambda n: loss_of(lambda x: n(x, False), X, y)))
        runs.append((rate, *pair))

    def draw(i, *axes):
        k = min(i // 2, 40)
        for ax, (rate, plain, normed) in zip(axes, runs, strict=True):
            curve(ax, steps, plain, k, ORANGE, "without")
            curve(ax, steps, normed, k, BLUE, "batch norm")
            label(ax, f"Learning rate {rate:g}", "step", "", (-10, 415), (0, 3.6))
            ax.legend(loc="upper right")
        axes[0].set_ylabel("training loss")

    return draw


@scene("batch-norm-modes", frames=81)
def batch_norm_modes():
    X, y, V, v = N.digits(0)
    net = Normed(np.random.default_rng(0), (64, 64, 64, 10), True)
    train(net, N.SGD(0.1), 500, X, y, 64)
    rng, sizes = np.random.default_rng(1), np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
    first, layer = net.layers[0](N.T(V)).data, net.norms[0]
    unit = layer.var.argmax()
    clouds, right = [], []
    for m in sizes:
        rows = [rng.choice(len(V), m, replace=False) for _ in range(60)]
        clouds.append([first[r, unit].mean() for r in rows])
        hits = [(net(V[r]).data.argmax(1) == v[r]).mean() for r in rows]
        right.append(np.mean(hits))
    fixed = (net(V, False).data.argmax(1) == v).mean()
    right, spread = np.array(right), np.linspace(-0.3, 0.3, 60)
    top = abs(np.array(clouds) - layer.mean[unit]).max() * 1.15

    def draw(i, means, result):
        k = min(i // 9, 8)
        for j in range(k + 1):
            dots(means, j + spread, clouds[j], ORANGE if j == k else AXIS, 16)
        means.axhline(layer.mean[unit], color=BLUE, lw=2)
        label(means, f"Mean of one neuron over {sizes[k]} example{'s' * (k > 0)}", "batch size", "mean (blue: running average)", (-0.6, 8.6), (layer.mean[unit] - top, layer.mean[unit] + top))
        result.axhline(fixed, color=BLUE, lw=2)
        result.text(8.4, 0.08, f"blue: running average, {fixed:.1%}", color=BLUE, ha="right")
        curve(result, np.arange(9), right, k, ORANGE)
        label(result, f"Right with batch statistics: {right[k]:.1%}", "batch size", "accuracy", (-0.6, 8.6), (0, 1.05))
        for ax in (means, result):
            ax.set_xticks(range(9), sizes)

    return draw


class Deep:
    """Many layers of 32 ReLU neurons, with or without a shortcut around each of them."""

    def __init__(self, rng, depth, skip):
        self.first, self.last, self.skip = N.Dense(rng, 64, 32), N.Dense(rng, 32, 10), skip
        self.blocks = [N.Dense(rng, 32, 32, "relu") for _ in range(depth - 2)]
        if skip:  # many small changes must not add up to a large one
            for block in self.blocks:
                block.w.data = block.w.data / np.sqrt(depth)

    def __call__(self, x):
        h = self.first(N.as_t(x))
        for block in self.blocks:
            h = h + block(h) if self.skip else block(h)
        return self.last(h)

    @property
    def params(self):
        return [p for part in (self.first, *self.blocks, self.last) for p in part.params]


@scene("residual-depth", frames=85)
def residual_depth():
    X, y, _, _ = N.digits(0)
    depths, steps = np.array([4, 10, 20, 30, 40]), np.arange(0, 401, 20)
    runs = np.array([[np.mean([train(Deep(np.random.default_rng(seed), d, skip), N.Adam(0.002), 400, X, y, 64, at=steps,
                                     look=lambda n: loss_of(n, X[:300], y[:300])) for seed in range(3)], 0) for d in depths] for skip in (False, True)])  # fmt: skip
    looks = [(ORANGE, "plain"), (BLUE, "with shortcuts")]

    def draw(i, losses, result):
        k, part = min(i // 16, 4), min((i % 16) * 2, 20) if i < 80 else 20
        for (color, name), run in zip(looks, runs, strict=True):
            curve(losses, steps, run[k], part, color, name)
            done = k if part == 20 else k - 1
            if done >= 0:
                curve(result, depths, run[:, -1], done, color, name)
                result.annotate(f"{run[done, -1]:.2f}", (depths[done], run[done, -1]), (0, 9 if name == "plain" else -16), textcoords="offset points", ha="center", color=color)
        label(losses, f"{depths[k]} layers", "step", "training loss", (-10, 415), (0, 4))
        losses.legend(loc="upper right")
        label(result, "Loss after 400 steps", "number of layers", "training loss", (0, 44), (-0.14, 1))

    return draw


def bowl(h):
    a, b = np.meshgrid(np.linspace(-5, 5, 80), np.linspace(-3, 3, 80))
    return a, b, (h[0] * a**2 + h[1] * b**2) / 2


@scene("momentum", frames=93)
def momentum():
    h = np.array([1.0, 50])
    a, b, loss = bowl(h)
    top = (h * np.array([4.5, 1.5]) ** 2).sum() / 2
    paths = []
    for beta in (0.0, 0.6):
        w, speed, path = np.array([-4.5, 1.5]), 0, []
        for _ in range(31):
            path.append(w)
            speed = beta * speed + h * w
            w = w - (0.037 if beta == 0 else 0.05) * speed
        paths.append(np.array(path))

    def draw(i, *axes):
        step, part = min(i // 3, 30), (i % 3) / 3
        for ax, path, name in zip(axes, paths, ("No momentum", "Momentum 0.6"), strict=True):
            at = path[step] if step == 30 else path[step] + (path[step + 1] - path[step]) * part
            valley(ax, a, b, loss, top * np.array([0.02, 0.1, 0.25, 0.5, 0.85, 1.4, 9]))
            ax.plot(*np.vstack([path[: step + 1], at]).T, color=INK, lw=1.4, marker="o", ms=3)
            dots(ax, *at, ORANGE, 90, zorder=5)
            left = (h * path[step] ** 2).sum() / 2 / top
            label(ax, f"{name}: {left:.1%} of loss left", "weight 1", "weight 2", (-5, 5), (-3, 3))
            ax.text(0.04, 0.04, f"step {step}", transform=ax.transAxes, color=INK, bbox={})

    return draw


@scene("optimizer-race", frames=91)
def optimizer_race():
    def loss(w):
        return 0.6 * (w[..., 1] - 0.25 * w[..., 0] ** 2) ** 2 + 0.05 * (w[..., 0] - 2.5) ** 2

    def slope(w):
        gap = w[1] - 0.25 * w[0] ** 2
        return np.array([-0.6 * gap * w[0] + 0.1 * (w[0] - 2.5), 1.2 * gap])

    makers = [("SGD", ORANGE, lambda r: N.SGD(r)), ("momentum", AQUA, lambda r: N.SGD(r, 0.9)),
              ("RMSProp", BLUE, lambda r: N.RMSProp(r, 0.9)), ("Adam", INK, lambda r: N.Adam(r))]  # fmt: skip
    runs = []
    for name, color, make in makers:
        options = []
        for rate in (0.03, 0.1, 0.3):
            step, p, path = make(rate), N.T([-3.5, 4.5]), []
            for _ in range(91):
                path.append(p.data)
                p.grad = np.clip(slope(p.data), -1e6, 1e6)
                step([p])
            path = np.array(path)
            total = np.log(np.clip(loss(path), 1e-6, 1e9)).mean()
            options.append((total, rate, path))
        _, rate, path = min(options, key=lambda o: o[0])
        runs.append((f"{name}, {rate:g}", color, path, np.maximum(loss(path), 1e-6)))
    a, b, grid = mesh((-4.2, 4.2), (-2, 5), 90)
    ground = loss(grid).reshape(a.shape)

    def draw(i, plane, result):
        valley(plane, a, b, ground, np.array([0.03, 0.2, 0.7, 1.8, 4, 9, 90]))
        plane.plot(2.5, 1.5625, "+", color=INK, ms=11, mew=2)
        for name, color, path, losses in runs:
            plane.plot(*path[: i + 1].T, color=color, lw=1.8)
            dots(plane, *path[i], color, 80, zorder=5)
            curve(result, np.arange(91), losses, i, color, name)
        label(plane, f"Step {i}", "weight 1", "weight 2", (-4.2, 4.2), (-2, 5))
        result.set_yscale("log")
        label(result, "Loss (with learning rate)", "step", "loss", (-2, 93), (1e-5, 3e3))
        result.legend(loc="upper right")

    return draw


@scene("adamw", frames=81)
def adamw():
    rng = np.random.default_rng(0)
    sizes, steps = np.array([0.01, 1.0]), 400
    noise = rng.normal(size=(steps, 300, 2)) * sizes  # slopes without a direction: only the penalty should move the weights
    runs = []
    for options in ({"l2": 0.01}, {"decay": 0.5}):
        p, step, path = N.T(np.ones((300, 2))), N.Adam(0.002, **options), []
        for g in noise:
            path.append(p.data.mean(0))
            p.grad = g
            step([p])
        path.append(p.data.mean(0))
        runs.append(np.array(path))
    names = ["Adam + penalty in the loss", "AdamW: shrink directly"]

    def draw(i, *axes):
        t = i * 5
        for ax, path, name in zip(axes, runs, names, strict=True):
            curve(ax, np.arange(steps + 1), path[:, 0], t, BLUE, "weights with small slopes")
            curve(ax, np.arange(steps + 1), path[:, 1], t, ORANGE, "weights with large slopes")
            ax.legend(loc="lower left")
            label(ax, name, "step", "average weight", (-10, 415), (0, 1.1))
            for value, color, up in zip(path[t], (BLUE, ORANGE), (-16, 9), strict=True):
                ax.annotate(f"{value:.2f}", (t, value), (0, up), textcoords="offset points", ha="center", color=color)

    return draw


@scene("learning-rate-finder", frames=90)
def learning_rate_finder():
    X, y, _, _ = N.digits(0)
    rates = np.geomspace(1e-3, 10, 91)
    net, draws, seen = N.MLP(np.random.default_rng(0), (64, 64, 64, 10)), N.batches(np.random.default_rng(0), len(X), 64), []
    for rate in rates:
        rows = next(draws)
        loss = N.cross_entropy(net(X[rows]), y[rows])
        seen.append(float(loss.data))
        loss.backward()
        N.SGD(rate)(net.params)
    # smooth the noise of the batches: a moving average, corrected for its start as in Adam
    average, smoothed = 0, []
    for t, value in enumerate(seen):
        average = 0.8 * average + 0.2 * value
        smoothed.append(average / (1 - 0.8 ** (t + 1)))
    smoothed, steps = np.minimum(np.array(smoothed), 20), np.arange(0, 201, 10)
    tried = [(0.01, AQUA), (0.3, BLUE), (3.0, ORANGE)]
    runs = [train(N.MLP(np.random.default_rng(0), (64, 64, 64, 10)), N.SGD(r), 200, X, y, 64, at=steps, look=lambda n: loss_of(n, X, y)) for r, _ in tried]

    def draw(i, finder, result):
        k = min(int(i * 1.45), 90)
        curve(finder, rates, smoothed, k, INK)
        for rate, color in tried:
            if rate <= rates[k]:
                finder.axvline(rate, color=color, lw=1.6, ls="--")
        finder.set_xscale("log")
        label(finder, f"One run, growing rate: {rates[k]:.3f}", "learning rate", "loss", (8e-4, 12), (0, 5))
        j = int(np.clip((i - 62) // 1.3, 0, 20))
        if i >= 62:
            for (rate, color), run in zip(tried, runs, strict=True):
                curve(result, steps, np.minimum(run, 6), j, color, f"rate {rate:g}")
            result.legend(loc="upper right")
        label(result, "Three normal runs to check", "step", "loss", (-5, 207), (0, 5))

    return draw


@scene("schedules", frames=81)
def schedules():
    X, y, V, v = N.digits(0)
    rng, y = np.random.default_rng(0), y.copy()
    wrong = rng.random(len(y)) < 0.2
    y[wrong] = rng.integers(0, 10, wrong.sum())
    total = 800
    t = np.arange(total + 1)
    warm = np.minimum(t / 80, 1)
    plans = [("constant", ORANGE, np.full(total + 1, 0.6)),
             ("steps", AQUA, 0.6 * 0.1 ** (t // 300)),
             ("warmup + cosine", BLUE, 0.6 * np.where(t < 80, warm, (1 + np.cos(np.pi * (t - 80) / (total - 80))) / 2))]  # fmt: skip
    steps = np.arange(0, total + 1, 10)
    losses = []
    for _, _, rates in plans:
        runs = []
        for seed in range(8):
            net, step = N.MLP(np.random.default_rng(seed), (64, 16, 10)), N.SGD(0)

            def change(params, step=step, rates=rates, clock=iter(range(total + 1))):
                step.rate = rates[next(clock)]
                step(params)

            runs.append(train(net, change, total, X, y, 16, seed, steps, lambda n: N.accuracy(n, V, v)))
        losses.append(np.mean(runs, 0))

    def draw(i, plan, result):
        for (name, color, rates), run in zip(plans, losses, strict=True):
            curve(plan, steps, rates[steps], i, color, name)
            curve(result, steps, run, i, color, f"{name}: {run[i]:.0%}")
        result.legend(loc="lower right")
        label(plan, f"The learning rate at step {steps[i]}", "step", "learning rate", (-15, 820), (-0.03, 0.88))
        plan.legend(loc="upper right")
        label(result, "New digits, mean of 8 runs", "step", "accuracy", (-15, 820), (0.6, 1))

    return draw


@scene("batch-size-scaling", frames=73)
def batch_size_scaling():
    X, y, _, _ = N.digits(0)
    looks, runs = [(16, BLUE), (64, AQUA), (256, ORANGE)], {}
    for size, _ in looks:
        every = len(X) // size
        for scaled in (False, True):
            rate = 0.1 * size / 16 if scaled else 0.1
            runs[size, scaled] = np.mean([train(N.MLP(np.random.default_rng(s), (64, 64, 10)), N.SGD(rate), 12 * every, X, y, size, s,
                                                np.arange(13) * every, lambda n: loss_of(n, X, y)) for s in range(5)], 0)  # fmt: skip

    def draw(i, *axes):
        for ax, scaled in zip(axes, (False, True), strict=True):
            k = min(i // 3 if not scaled else (i - 36) // 3, 12)
            for size, color in looks:
                rate = 0.1 * size / 16 if scaled else 0.1
                if k >= 0:
                    curve(ax, np.arange(13), runs[size, scaled], k, color, f"batch {size}, rate {rate:g}")
            if k >= 0:
                ax.legend(loc="upper right")
            label(ax, "Rate grows with the batch" if scaled else "Same learning rate", "passes over the data (epochs)", "training loss", (-0.4, 12.4), (0, 3.9))

    return draw


@scene("weight-decay", frames=88)
def weight_decay():
    rng = np.random.default_rng(5)

    def moons(n):
        t = rng.uniform(0, np.pi, (2, n))
        A = np.c_[np.cos(t[0]), np.sin(t[0])]
        B = np.c_[1 - np.cos(t[1]), 0.4 - np.sin(t[1])]
        return np.r_[A, B] + rng.normal(0, 0.33, (2 * n, 2)), np.repeat([0, 1], n)

    (X, y), (V, v) = moons(30), moons(500)
    penalties = np.array([0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1])
    a, b, grid = mesh((-1.9, 2.9), (-1.7, 2.1), 110)
    borders, inside, outside = [], [], []
    for penalty in penalties:
        net, step = N.MLP(np.random.default_rng(0), (2, 64, 64, 2)), N.SGD(0.1, 0.9, penalty)
        for _ in range(1500):
            N.cross_entropy(net(X), y).backward()
            step(net.params)
        borders.append(net(grid).data.argmax(1))
        inside.append(loss_of(net, X, y))
        outside.append(loss_of(net, V, v))
    place, best = np.arange(len(penalties)), int(np.argmin(outside))
    inside, outside = np.array(inside), np.array(outside)

    def draw(i, plane, result):
        k = min(i // 9, len(penalties) - 1)
        regions(plane, a, b, borders[k])
        classes(plane, X, y)
        label(plane, f"Penalty λ = {penalties[k]:g}", "x₁", "x₂", (-1.9, 2.9), (-1.7, 2.1))
        curve(result, place, inside, k, BLUE, "training")
        curve(result, place, outside, k, ORANGE, "validation")
        if k > best:
            result.axvline(best, color=AXIS, zorder=1)
        label(result, f"Loss: {inside[k]:.2f} training, {outside[k]:.2f} validation", "penalty λ", "cross-entropy", (-0.4, len(place) - 0.6), (0, max(1, outside.max() * 1.25)))
        result.set_xticks(place[::2], [f"{p:g}" for p in penalties[::2]])
        result.legend(loc="upper right")

    return draw


@scene("dropout", frames=84)
def dropout():
    X, y, V, v = N.digits(0)
    rng = np.random.default_rng(0)
    X, y = X[:400], y[:400].copy()
    wrong = rng.random(400) < 0.2
    y[wrong] = rng.integers(0, 10, wrong.sum())
    steps = np.arange(0, 561, 20)
    runs = {}
    for p in (0.0, 0.5):
        net = N.MLP(np.random.default_rng(0), (64, 256, 256, 10), dropout=p)
        runs[p] = train(net, N.Adam(0.001), 560, X, y, at=steps, training=True, look=lambda n: (loss_of(n, X, y), loss_of(n, V, v), N.accuracy(n, V, v)))
    masks = np.random.default_rng(3).random((29, 10)) >= 0.5
    layers = [[(0, h) for h in (1, 2, 3)], [(1, h) for h in (0, 1, 2, 3, 4)], [(2, h) for h in (0, 1, 2, 3, 4)], [(3, h) for h in (1.5, 2.5)]]

    def draw(i, picture, losses):
        k = min(i // 3, 28)
        final = i == 83
        on = [[True] * 3, list(masks[k][:5]), list(masks[k][5:]), [True] * 2]
        for left, right, l_on, r_on in zip(layers, layers[1:], on, on[1:], strict=False):
            for (x0, y0), p in zip(left, l_on, strict=True):
                for (x1, y1), q in zip(right, r_on, strict=True):
                    if (p and q) or final:
                        picture.plot([x0, x1], [y0, y1], color=AXIS, lw=0.9)
        for places, state in zip(layers, on, strict=True):
            for place, s in zip(places, state, strict=True):
                if s or final:
                    dots(picture, *place, BLUE, 300, zorder=5)
                else:
                    picture.scatter(*place, s=300, facecolors="none", edgecolors=AXIS, linewidths=1.4)
        label(picture, "After training: all switched on" if final else f"Step {steps[k]}: half are switched off", "", "", (-0.3, 3.3), (-0.6, 4.6), ticks=False)
        picture.grid(False)
        for side in ("left", "bottom"):
            picture.spines[side].set_visible(False)
        for p, color, name in ((0.0, ORANGE, "without"), (0.5, BLUE, "with dropout")):
            curve(losses, steps, runs[p][:, 2], k, color, f"{name}: {runs[p][k, 2]:.0%} right")
        label(losses, "Accuracy on new digits", "step", "accuracy", (-15, 575), (0.5, 1))
        losses.legend(loc="lower right")

    return draw


@scene("augmentation", frames=81, panels=("2d",) * 3, widths=(0.8, 1.2, 1.2))
def augmentation():
    X, y, V, v = N.digits(0)

    def shift(Z, dx, dy):
        Z = np.pad(Z.reshape(-1, 8, 8), ((0, 0), (1, 1), (1, 1)))
        return np.roll(np.roll(Z, dy, 1), dx, 2)[:, 1:-1, 1:-1].reshape(-1, 64)

    moves = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    rng = np.random.default_rng(1)
    moved = np.concatenate([shift(row[None], *moves[rng.integers(9)]) for row in V])
    more, answers = np.concatenate([shift(X, *m) for m in moves]), np.tile(y, 9)
    steps = np.unique(np.r_[0, np.geomspace(5, 2000, 26).astype(int)])
    runs = [train(N.MLP(np.random.default_rng(0), (64, 128, 10)), N.Adam(0.002), 2000, A, b, at=steps, look=lambda n: (N.accuracy(n, V, v), N.accuracy(n, moved, v)))
            for A, b in ((X, y), (more, answers))]  # fmt: skip
    place = np.maximum(steps, 3)

    def draw(i, picture, *axes):
        dx, dy = moves[min(i // 9, 8)]
        photo(picture, shift(X[3:4], dx, dy).reshape(8, 8), f"Still a {y[3]}")
        k = min(i // 3, len(steps) - 1)
        for ax, which, name in zip(axes, (0, 1), ("Centered test digits", "Shifted test digits"), strict=True):
            for run, color, text in zip(runs, (ORANGE, BLUE), ("original", "+ shifted"), strict=True):
                curve(ax, place, run[:, which], k, color, f"{text}: {run[k, which]:.0%}")
            ax.set_xscale("log")
            label(ax, name, "step", "accuracy" if not which else "", (2.5, 2600), (0, 1.32))
            ax.set_yticks([0, 0.5, 1])
            ax.legend(loc="upper left")

    return draw


@scene("double-descent", frames=80)
def double_descent():
    X, y, V, v = N.digits(0)
    rng = np.random.default_rng(0)
    X, y = X[:150], y[:150].copy()
    wrong = rng.random(150) < 0.15
    y[wrong] = rng.integers(0, 10, wrong.sum())
    widths = np.array([5, 10, 20, 40, 70, 100, 125, 150, 180, 220, 300, 500, 1000, 2000])
    rows = []
    for width in widths:
        runs = []
        for seed in range(12):  # a random hidden ReLU layer; only the output weights are fitted, by least squares
            r = np.random.default_rng(seed)
            A, b = r.normal(size=(64, width)) / 8, r.normal(size=width) * 0.3
            out = np.linalg.lstsq(np.maximum(0, X @ A + b), np.eye(10)[y], rcond=None)[0]
            runs.append([((np.maximum(0, Z @ A + b) @ out).argmax(1) != t).mean() for Z, t in ((X, y), (V, v))] + [np.log10(np.sqrt((out**2).sum()))])
        rows.append(np.mean(runs, 0))
    inside, outside, size = np.array(rows).T

    def draw(i, errors, weights):
        k = min(i // 5, len(widths) - 1)
        curve(errors, widths, inside, k, BLUE, "training")
        curve(errors, widths, outside, k, ORANGE, "test")
        curve(weights, widths, 10**size, k, AQUA)
        for ax in (errors, weights):
            ax.axvline(150, color=AXIS, ls="--", lw=1.2, zorder=1)
            ax.set_xscale("log")
        label(errors, f"{widths[k]:,} hidden neurons: {outside[k]:.0%} test errors", "hidden neurons", "share of errors", (4, 2600), (0, 1))
        errors.legend(loc="upper right")
        weights.set_yscale("log")
        label(weights, "Size of the output weights", "hidden neurons", "length of the weights", (4, 2600), (1, 1e4))
        weights.text(170, 3, "as many neurons\nas examples", color=SOFT)

    return draw
