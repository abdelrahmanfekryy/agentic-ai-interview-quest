"""Chapters 15 to 20: convolutions, transfer learning, embeddings, networks with a memory, attention."""

import numpy as np
from matplotlib.patches import Rectangle

from computed.dl import nets as N
from computed.dl.training import loss_of, train
from computed.scene import AQUA, BLUE, INK, ORANGE, SOFT, curve, dots, label, photo, scene, smooth

VERTICAL = np.array([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])


def answer(image, kernel, pad=1):
    """Slide one kernel over one image."""
    out = N.conv(N.T(image[None, None]), N.T(kernel[None, None]), pad)
    return out.data[0, 0]


def shifted(Z, rng):
    """Each digit moved by at most one pixel in a random direction."""
    Z = np.pad(Z.reshape(-1, 8, 8), ((0, 0), (1, 1), (1, 1)))
    return np.stack([np.roll(z, rng.integers(-1, 2, 2), (0, 1))[1:-1, 1:-1] for z in Z]).reshape(-1, 64)


class SmallCNN:
    """Two convolutions of 3 × 3 with pooling, then one dense layer: 1,898 parameters."""

    def __init__(self, rng, first=8, second=16):
        self.a = N.T(rng.normal(size=(first, 1, 3, 3)) * np.sqrt(2 / 9))
        self.b = N.T(rng.normal(size=(second, first, 3, 3)) * np.sqrt(2 / 9 / first))
        self.a0, self.b0 = N.T(np.zeros((1, first, 1, 1))), N.T(np.zeros((1, second, 1, 1)))
        self.out = N.Dense(rng, second * 4, 10)

    def maps(self, x):
        return N.relu(N.conv(N.T(np.asarray(x).reshape(-1, 1, 8, 8)), self.a, 1) + self.a0)

    def __call__(self, x):
        h = N.max_pool(self.maps(x))
        h = N.max_pool(N.relu(N.conv(h, self.b, 1) + self.b0))
        return self.out(h.reshape(len(x), -1))

    @property
    def params(self):
        return [self.a, self.b, self.a0, self.b0, *self.out.params]


@scene("edge-kernels", frames=80, panels=("2d",) * 4)
def edge_kernels():
    X, y, _, _ = N.digits(0)
    image = X[np.flatnonzero(y == 5)[3]].reshape(8, 8)
    kernels = [("Dark to bright →", VERTICAL), ("Dark to bright ↓", VERTICAL.T), ("Blur: the mean", np.ones((3, 3)) / 9)]
    maps = [np.maximum(0, answer(image, k)) for _, k in kernels]
    maps = [m / m.max() for m in maps]

    def draw(i, first, *axes):
        done = min(i + 1, 64)
        photo(first, image, "The digit")
        row, column = divmod(done - 1, 8)
        if i < 66:
            first.add_patch(Rectangle((column - 1.5, row - 1.5), 3, 3, fill=False, ec=ORANGE, lw=2.4))
        first.set_xlim(-1.6, 8.6)
        first.set_ylim(8.6, -1.6)
        for ax, (name, _), m in zip(axes, kernels, maps, strict=True):
            shown = np.where(np.arange(64).reshape(8, 8) < done, m, 0)
            photo(ax, shown, name)
            ax.set_xlim(-1.6, 8.6)
            ax.set_ylim(8.6, -1.6)

    return draw


@scene("pooling-shift", frames=75, panels=("2d",) * 3, widths=(1, 1, 1.4))
def pooling_shift():
    X, y, _, _ = N.digits(0)
    small = X[np.flatnonzero(y == 3)[2]].reshape(8, 8)
    at = (np.arange(16) - 0.5) / 2  # twice the resolution, by linear interpolation
    rows = np.stack([np.interp(at, np.arange(8), r) for r in small])
    big = np.stack([np.interp(at, np.arange(8), c) for c in rows.T]).T
    big = np.pad(big, ((0, 0), (0, 8)))
    pictures = [np.roll(big, s - 2, 1)[:, :16] for s in range(5)]

    def pool(p, size):
        return p.reshape(16 // size, size, 16 // size, size).max((1, 3))

    sizes = [(1, ORANGE, "pixels"), (4, BLUE, "max of each 4 × 4 block"), (16, AQUA, "max of the whole picture")]
    change = {s: np.array([np.linalg.norm(pool(p, s) - pool(pictures[0], s)) / np.linalg.norm(pool(pictures[0], s)) for p in pictures]) for s, *_ in sizes}

    def draw(i, pixels, pooled, result):
        k = min(i // 15, 4)
        photo(pixels, pictures[k], f"Moved by {k} pixel{'s' * (k != 1)}")
        photo(pooled, pool(pictures[k], 4), "Max of each 4 × 4 block")
        for s, color, name in sizes:
            curve(result, np.arange(5), change[s], k, color, name)
        label(result, "How much did the numbers change?", "shift in pixels", "relative change", (-0.2, 4.2), (0, 1.6))
        result.legend(loc="upper left")

    return draw


@scene("parameter-sharing", frames=78)
def parameter_sharing():
    X, y, V, v = N.digits(0)
    moved = shifted(V, np.random.default_rng(1))
    sizes, counts = np.array([8, 16, 32, 64, 128, 224]), np.array([50, 100, 200, 400, 800, 1300])
    dense, shared = sizes**2 * 128, np.full(6, 16 * 9)
    runs = np.array([[np.mean([(lambda net: (train(net, N.Adam(0.003), 300, X[:n], y[:n]), N.accuracy(net, moved, v))[1])(make(np.random.default_rng(s))) for s in range(3)])
                      for n in counts] for make in (lambda g: N.MLP(g, (64, 128, 10)), SmallCNN)])  # fmt: skip

    def draw(i, weights, result):
        k = min(i // 6, 5)
        curve(weights, sizes, dense, k, ORANGE, "dense: 128 neurons")
        curve(weights, sizes, shared, k, BLUE, "16 kernels of 3 × 3")
        for value, color, up in ((dense[k], ORANGE, -16), (shared[k], BLUE, 9)):
            weights.annotate(f"{value:,}", (sizes[k], value), (4, up), textcoords="offset points", ha="right", color=color)
        weights.set_yscale("log")
        label(weights, f"Weights of the first layer, {sizes[k]} × {sizes[k]} pixels", "width of the image", "number of weights", (-6, 236), (30, 2e9))
        weights.legend(loc="upper left")
        j = min((i - 38) // 6, 5)
        if j >= 0:
            curve(result, counts, runs[0], j, ORANGE, f"dense, 9,610 parameters: {runs[0, j]:.0%}")
            curve(result, counts, runs[1], j, BLUE, f"convolutions, 1,898: {runs[1, j]:.0%}")
            result.legend(loc="upper left")
        result.set_xscale("log")
        label(result, "Digits moved by up to one pixel", "training images", "accuracy", (42, 1600), (0.2, 0.7))

    return draw


def mosaic(tiles, columns, gap=0.0):
    """Several small pictures as one, with a gap of one pixel."""
    h, w = tiles[0].shape
    rows = -(-len(tiles) // columns)
    out = np.full((rows * (h + 1) - 1, columns * (w + 1) - 1), gap)
    for n, tile in enumerate(tiles):
        r, c = divmod(n, columns)
        out[r * (h + 1) : r * (h + 1) + h, c * (w + 1) : c * (w + 1) + w] = tile
    return out


@scene("feature-maps", frames=80, panels=("2d",) * 3, widths=(0.8, 1.2, 1.2))
def feature_maps():
    X, y, V, v = N.digits(0)
    net, steps = SmallCNN(np.random.default_rng(2), 4, 8), np.array([0, 5, 10, 20, 40, 60, 90, 130, 180, 250, 330, 420])
    digit = V[np.flatnonzero(v == 4)[1]]
    seen = []

    def look(n):
        seen.append((n.a.data[:, 0].copy(), n.maps(digit[None]).data[0]))
        return N.accuracy(n, V, v)

    right = train(net, N.Adam(0.004), 420, X, y, at=steps, look=look)
    top = max(m.max() for _, m in seen)

    def draw(i, kernels, maps, result):
        k = min(i // 6, 11)
        w, m = seen[k]
        photo(kernels, mosaic(np.clip(0.5 + w / 2.4, 0.05, 1), 2), "Four kernels")
        photo(maps, mosaic(m / top, 2), "What each one finds in a 4")
        curve(result, steps, right, k, BLUE)
        label(result, f"Step {steps[k]}: {right[k]:.0%} right", "step", "accuracy on new digits", (-10, 440), (0, 1.03))

    return draw


@scene("transfer-learning", frames=84)
def transfer_learning():
    X, y, V, v = N.digits(0)
    moves = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]

    def spread(Z, t):
        Z = np.pad(Z.reshape(-1, 8, 8), ((0, 0), (1, 1), (1, 1)))
        return np.concatenate([np.roll(Z, m, (1, 2))[:, 1:-1, 1:-1].reshape(-1, 64) for m in moves]), np.tile(t, 9)

    old = y < 7
    (Xa, ya), (Xb, yb) = spread(X[old], y[old]), spread(X[~old], y[~old])
    Vb, vb = shifted(V[v >= 7], np.random.default_rng(5)), v[v >= 7]
    sizes = (64, 128, 64, 10)
    base = N.MLP(np.random.default_rng(0), sizes)
    train(base, N.Adam(0.002), 1500, Xa, ya)

    class Part:
        """The network, but only its last layer learns."""

        def __init__(self, net):
            self.net, self.params = net, net.layers[-1].params

        def __call__(self, x):
            return self.net(x)

    counts, steps = np.array([1, 2, 5, 10, 20, 50]), np.arange(0, 201, 20)
    runs = np.zeros((3, 6, len(steps)))
    seeds = 12
    for c, count in enumerate(counts):
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            rows = np.concatenate([rng.choice(np.flatnonzero(yb == d), count, replace=False) for d in (7, 8, 9)])
            for m in range(3):
                net = N.MLP(np.random.default_rng(seed + 50), sizes)
                if m:
                    for mine, learned in zip(net.layers[:-1], base.layers, strict=False):
                        mine.w.data, mine.b.data = learned.w.data.copy(), learned.b.data.copy()
                runs[m, c] += train(Part(net) if m == 1 else net, N.Adam(0.001 if m == 2 else 0.003), 200, Xb[rows], yb[rows],
                                    min(16, 3 * count), seed, steps, lambda n: N.accuracy(n, Vb, vb)) / seeds  # fmt: skip
    looks = [(ORANGE, "from scratch"), (AQUA, "frozen + new last layer"), (BLUE, "fine-tuned")]

    def draw(i, during, result):
        k, part = min(i // 14, 5), min(i % 14, 10) if i < 80 else 10
        for (color, name), run in zip(looks, runs, strict=True):
            curve(during, steps, run[k], part, color, name)
            done = k if part == 10 else k - 1
            if done >= 0:
                curve(result, counts, run[:, -1], done, color, f"{run[done, -1]:.0%}")
        label(during, f"{counts[k]} labeled image{'s' * (k > 0)} per class", "step", "accuracy on new images", (-5, 207), (0, 1.35))
        during.set_yticks([0, 0.5, 1])
        during.legend(loc="upper left")
        result.set_xscale("log")
        label(result, "After 200 steps", "labeled images per class", "", (0.85, 62), (0.2, 1))
        if result.lines:
            result.legend(loc="lower right")

    return draw


@scene("forgetting", frames=81)
def forgetting():
    X, y, V, v = N.digits(0)
    old, steps, runs = y < 5, np.unique(np.r_[0, np.geomspace(2, 400, 27).astype(int)]), []
    for rate in (0.1, 0.01):
        net = N.MLP(np.random.default_rng(0), (64, 64, 32, 10))
        train(net, N.SGD(0.2), 600, X[old], y[old])
        runs.append((rate, train(net, N.SGD(rate), 400, X[~old], y[~old], at=steps, look=lambda n: (N.accuracy(n, V[v < 5], v[v < 5]), N.accuracy(n, V[v >= 5], v[v >= 5])))))

    def draw(i, *axes):
        k = min(i // 3, len(steps) - 1)
        for ax, (rate, run) in zip(axes, runs, strict=True):
            curve(ax, np.maximum(steps, 1), run[:, 0], k, ORANGE, f"old digits 0–4: {run[k, 0]:.0%}")
            curve(ax, np.maximum(steps, 1), run[:, 1], k, BLUE, f"new digits 5–9: {run[k, 1]:.0%}")
            ax.set_xscale("log")
            label(ax, f"Learning rate {rate:g}, step {steps[k]}", "step (logarithmic scale)", "accuracy", (0.8, 520), (-0.03, 1.4))
            ax.set_yticks([0, 0.5, 1])
            ax.legend(loc="upper left")

    return draw


@scene("embedding-training", frames=90)
def embedding_training():
    rng = np.random.default_rng(3)
    animals, foods, verbs, others = ["cat", "dog", "horse"], ["bread", "cheese", "apples"], ["eats", "likes", "smells"], ["the", "and"]
    words = animals + foods + verbs + others
    number = {w: n for n, w in enumerate(words)}
    text = []
    for _ in range(900):  # a made-up language: "the cat eats bread and the dog likes cheese and ..."
        text += ["the", rng.choice(animals), rng.choice(verbs), rng.choice(foods), "and"]
    ids = np.array([number[w] for w in text])
    pairs = np.array([(ids[t], ids[t + d]) for t in range(1, len(ids) - 1) for d in (-1, 1)])
    inside, outside = N.T(rng.normal(0, 0.35, (11, 2))), N.T(rng.normal(0, 0.1, (11, 2)))
    bias, step, draws = N.T(np.zeros(11)), N.Adam(0.03), N.batches(rng, len(pairs), 128)
    path, losses = [], []
    for t in range(267):
        if t % 3 == 0:
            path.append(inside.data.copy())
            losses.append(float(N.cross_entropy(inside[pairs[:1500, 0]] @ outside.swap() + bias, pairs[:1500, 1]).data))
        rows = pairs[next(draws)]
        N.cross_entropy(inside[rows[:, 0]] @ outside.swap() + bias, rows[:, 1]).backward()
        step([inside, outside, bias])
    path, unit = np.array(path), None
    unit = path / np.linalg.norm(path, axis=2, keepdims=True)
    alike = lambda a, b: (unit[:, number[a]] * unit[:, number[b]]).sum(1)
    looks = [("cat · dog", BLUE, alike("cat", "dog")), ("bread · cheese", AQUA, alike("bread", "cheese")), ("cat · bread", ORANGE, alike("cat", "bread"))]
    reach = abs(path).max() * 1.3
    colors = [BLUE] * 3 + [AQUA] * 3 + [ORANGE] * 3 + [SOFT] * 2

    def draw(i, plane, result):
        k = min(i, len(path) - 1)
        for n, (word, at, color) in enumerate(zip(words, path[k], colors, strict=True)):
            dots(plane, *at, color, 40)
            plane.annotate(word, at, (8, (12, -3, -18)[n % 3] if n < 9 else 5), textcoords="offset points", color=color)
        label(plane, f"The vectors after {3 * k} steps", "first number", "second number", (-reach, reach), (-reach, reach))
        for name, color, values in looks:
            curve(result, 3 * np.arange(len(path)), values, k, color, f"{name}: {values[k]:.2f}".replace("-", "−"))
        label(result, "Cosine similarity of two words", "step", "", (-6, 275), (-1.1, 1.9))
        result.set_yticks([-1, 0, 1])
        result.legend(loc="upper left")

    return draw


class RNN:
    def __init__(self, rng, hidden=24, spread=1.0):
        self.u, self.w = N.T(rng.normal(size=(8, hidden)) / np.sqrt(8)), N.T(rng.normal(size=(hidden, hidden)) * spread / np.sqrt(hidden))
        self.b, self.out, self.hidden = N.T(np.zeros(hidden)), N.Dense(rng, hidden, 4), hidden

    def states(self, x):
        h, seen = N.T(np.zeros((len(x[0].data), self.hidden))), []
        for step in x:
            h = N.tanh(step @ self.u + h @ self.w + self.b)
            seen.append(h)
        return seen

    def __call__(self, q):
        return self.out(self.states([N.T(np.eye(8)[q[:, t]]) for t in range(q.shape[1])])[-1])

    @property
    def params(self):
        return [self.u, self.w, self.b, *self.out.params]


class LSTM(RNN):
    def __init__(self, rng, hidden=24, forget=2.0, spread=1.0):
        bias = np.zeros(4 * hidden)
        bias[:hidden] = forget  # start with open forget gates: keep the memory by default
        self.w, self.b = N.T(rng.normal(size=(8 + hidden, 4 * hidden)) * spread / np.sqrt(8 + hidden)), N.T(bias)
        self.out, self.hidden = N.Dense(rng, hidden, 4), hidden

    def states(self, x):
        size = self.hidden
        h = c = N.T(np.zeros((len(x[0].data), size)))
        seen = []
        for step in x:
            z = N.concat([step, h]) @ self.w + self.b
            keep, write, show, idea = (z[:, k * size : (k + 1) * size] for k in range(4))
            c = N.sigmoid(keep) * c + N.sigmoid(write) * N.tanh(idea)
            h = N.sigmoid(show) * N.tanh(c)
            seen.append(h)
        return seen

    @property
    def params(self):
        return [self.w, self.b, *self.out.params]


@scene("rnn-memory", frames=81)
def rnn_memory():
    rng = np.random.default_rng(0)
    q = rng.integers(4, 8, (100, 41))
    q[:, 0] = 0
    other = q.copy()
    other[:, 0] = 1
    looks, forward, backward = [(ORANGE, "plain RNN"), (BLUE, "LSTM")], [], []
    for make in (lambda: RNN(np.random.default_rng(1), 32, 0.9), lambda: LSTM(np.random.default_rng(1), 32, 3.0, 0.4)):
        net = make()
        hot = lambda s: [N.T(np.eye(8)[s[:, t]]) for t in range(41)]
        a, b = [np.array([h.data for h in net.states(hot(s))]) for s in (q, other)]
        gap = np.linalg.norm(a - b, axis=2).mean(1)
        forward.append(gap / gap[0])
        slopes = []
        for t in range(0, 41, 2):
            x = hot(q)[: t + 1]
            net.states(x)[-1].sum().backward()
            slopes.append(np.linalg.norm(x[0].grad, axis=1).mean())
        backward.append(np.array(slopes) / slopes[0])

    def draw(i, there, back):
        k = min(i // 2, 40)
        for (color, name), gap, slope in zip(looks, forward, backward, strict=True):
            curve(there, np.arange(41), gap, k, color, name)
            curve(back, np.arange(0, 41, 2), slope, k // 2, color, name)
        label(there, f"Echo of the first word after {k} steps", "steps since then", "compared with the start", (-1, 42), (-0.04, 2))
        there.legend(loc="upper right")
        back.set_yscale("log")
        label(back, "Slope that reaches the first word", "steps back", "compared with the start", (-1, 42), (1e-7, 100))
        back.legend(loc="lower left")

    return draw


@scene("recall-task", frames=80)
def recall_task():
    lengths, steps = np.array([5, 10, 20, 30]), np.arange(0, 401, 40)

    def sequences(rng, n, length):
        q = rng.integers(4, 8, (n, length))
        q[:, 0] = rng.integers(0, 4, n)
        return q, q[:, 0].copy()

    runs = np.zeros((2, 4, len(steps)))
    for c, length in enumerate(lengths):
        for m, make in enumerate((RNN, LSTM)):
            for seed in range(3):
                rng, net, step = np.random.default_rng(seed), make(np.random.default_rng(seed)), N.Adam(0.005)
                T, truth = sequences(np.random.default_rng(99), 300, length)
                for t in range(401):
                    if t % 40 == 0:
                        runs[m, c, t // 40] += N.accuracy(net, T, truth) / 3
                    if runs[m, c, t // 40] * 3 > seed + 0.999 and t % 40 == 0:  # solved: it stays solved
                        runs[m, c, t // 40 + 1 :] += 1 / 3
                        break
                    q, z = sequences(rng, 32, length)
                    N.cross_entropy(net(q), z).backward()
                    N.clip(net.params, 1)
                    step(net.params)
    looks = [(ORANGE, "plain RNN"), (BLUE, "LSTM")]

    def draw(i, during, result):
        k, part = min(i // 20, 3), min(i % 20, 10) if i < 78 else 10
        for (color, name), run in zip(looks, runs, strict=True):
            curve(during, steps, run[k], part, color, name)
            done = k if i % 20 >= 10 else k - 1
            if done >= 0:
                curve(result, lengths, run[:, -1], done, color, f"{name}: {run[done, -1]:.0%}")
        for ax in (during, result):
            ax.axhline(0.25, color=SOFT, lw=1, ls="--")
        label(during, f"First of {lengths[k]} symbols: which was it?", "training step", "accuracy", (-10, 415), (0, 1.4))
        label(result, "After 400 steps", "length of the sequence", "", (2, 33), (0, 1.4))
        for ax in (during, result):
            ax.set_yticks([0, 0.5, 1])
        during.legend(loc="upper left")
        if len(result.lines) > 1:
            result.legend(loc="upper left")

    return draw


@scene("attention-map", frames=80)
def attention_map():
    rng, n, size = np.random.default_rng(0), 8, 16
    words, keys, places = (N.T(rng.normal(size=(rows, size)) * 0.5) for rows in (10, n, n))
    q_map, k_map, v_map = (N.T(rng.normal(size=(size, size)) / 4) for _ in range(3))
    out = N.Dense(rng, size, 10)
    params, step = [words, keys, places, q_map, k_map, v_map, *out.params], N.Adam(0.004)

    def model(q):
        e = words[q]
        scores = (places @ q_map).reshape(1, n, size) @ ((e + keys) @ k_map).swap() * (1 / 4)
        share = N.softmax(scores)
        return out(share @ (e @ v_map)), share

    test = np.random.default_rng(5).integers(0, 10, (300, n))
    steps, maps, right = np.arange(0, 78, 3), [], []
    for t in range(steps[-1] + 1):
        if t in steps:
            y, share = model(test)
            maps.append(share.data.mean(0))
            right.append((y.data.argmax(-1) == test[:, ::-1]).mean())
        q = rng.integers(0, 10, (64, n))
        N.cross_entropy(model(q)[0], q[:, ::-1]).backward()
        step(params)
    maps, right = np.array(maps), np.array(right)

    def draw(i, picture, result):
        at = min(i / 3, len(steps) - 1)
        k = int(at)
        after = min(k + 1, len(steps) - 1)
        photo(picture, maps[k] + (maps[after] - maps[k]) * (at - k), f"Who looks where? Step {steps[k]}")
        picture.set_xticks(range(n), range(1, n + 1))
        picture.set_yticks(range(n), range(1, n + 1))
        picture.set_xlabel("position in the input")
        picture.set_ylabel("position in the output")
        curve(result, steps, right, k, BLUE)
        label(result, f"{right[k]:.0%} of the symbols right", "training step", "accuracy", (-2, 80), (0, 1.05))

    return draw
