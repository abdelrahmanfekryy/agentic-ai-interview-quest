"""Side by side: activations, optimizers, sequence models and generative models on the same task."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from computed.dl import nets as N
from computed.dl.generative import BETA, KEPT, T_MAX
from computed.dl.sequences import LSTM, RNN
from computed.dl.training import loss_of, train
from computed.scene import AQUA, AXIS, BLUE, INK, ORANGE, SOFT, curve, dots, label, scene

LOOKS = [ORANGE, AQUA, BLUE, INK]


def side_by_side(run, jobs):
    """Independent training runs at the same time: run(*job) for each job, in the order of the jobs."""
    with ProcessPoolExecutor(min(len(jobs), max(1, (os.cpu_count() or 2) // 2))) as pool:
        return list(pool.map(run, *zip(*jobs, strict=True)))


@scene("compare-activations", frames=84)
def compare_activations():
    X, y, _, _ = N.digits(0)
    names, depths, steps = ["sigmoid", "tanh", "relu", "gelu"], np.array([2, 4, 6, 8, 10, 12]), np.arange(0, 301, 15)
    shown = ["sigmoid", "tanh", "ReLU", "GELU"]
    runs = np.zeros((4, len(depths), len(steps)))
    for m, name in enumerate(names):
        for d, depth in enumerate(depths):
            for seed in range(3):
                net = N.MLP(np.random.default_rng(seed), (64,) + (32,) * depth + (10,), name)
                runs[m, d] += train(net, N.Adam(0.002), 300, X, y, 64, seed, steps, lambda n: loss_of(n, X, y)) / 3
    print("compare-activations", {s: runs[m, :, -1].round(2).tolist() for m, s in enumerate(shown)})

    def draw(i, during, result):
        k, part = min(i // 13, 5), min(i % 13 * 2, 20) if i < 78 else 20
        for m, (name, color) in enumerate(zip(shown, LOOKS, strict=True)):
            curve(during, steps, runs[m, k], part, color, name + "  ")
            done = k if part == 20 else k - 1
            if done >= 0:
                curve(result, depths, runs[m, :, -1], done, color, f"{name}: {runs[m, done, -1]:.2f}")
        label(during, f"{depths[k]} hidden layers", "step", "training loss", (-8, 312), (0, 3.4))
        during.legend(loc="upper right", ncols=2)
        label(result, "Loss after 300 steps", "hidden layers", "training loss", (1, 13), (-0.08, 5))
        result.set_xticks(depths)
        result.set_yticks([0, 1, 2, 3])
        if len(result.lines) > 1:
            result.legend(loc="upper left")

    return draw


@scene("compare-optimizers", frames=88)
def compare_optimizers():
    X, y, _, _ = N.digits(0)
    rates, steps = np.geomspace(1e-4, 3, 10), np.arange(0, 201, 10)
    makers = [("SGD", lambda r: N.SGD(r)), ("momentum", lambda r: N.SGD(r, 0.9)), ("RMSProp", lambda r: N.RMSProp(r)), ("Adam", lambda r: N.Adam(r))]
    runs = np.zeros((4, len(rates), len(steps)))
    with np.errstate(all="ignore"):
        for m, (_, make) in enumerate(makers):
            for r, rate in enumerate(rates):
                for seed in range(3):
                    net = N.MLP(np.random.default_rng(seed), (64, 64, 64, 10))
                    seen = train(net, make(rate), 200, X, y, 64, seed, steps, lambda n: loss_of(n, X, y))
                    runs[m, r] += np.nan_to_num(seen, nan=99, posinf=99).clip(0, 99) / 3
    best = runs[:, :, -1].argmin(1)
    good = (runs[:, :, -1] < 0.1).sum(1)
    print("compare-optimizers", rates.round(4).tolist(), {n: (runs[m, :, -1].round(3).tolist(), float(rates[best[m]].round(4)), int(good[m])) for m, (n, _) in enumerate(makers)})

    def draw(i, during, result):
        k = min(i // 2, 20)
        for m, ((name, _), color) in enumerate(zip(makers, LOOKS, strict=True)):
            curve(during, steps, np.minimum(runs[m, best[m]], 3.5), k, color, f"{name}, {rates[best[m]]:.2g}")
            if i >= 44:
                curve(result, rates, np.minimum(runs[m, :, -1], 3.2), min((i - 44) // 4, 9), color, name + "   ")
        label(during, "Each with its best learning rate", "step", "training loss", (-5, 208), (0, 3.2))
        during.legend(loc="upper right")
        result.set_xscale("log")
        label(result, "Every other learning rate", "learning rate", "loss after 200 steps", (7e-5, 4.5), (0, 4.4))
        if i >= 44:
            result.legend(loc="upper center", ncols=2)

    return draw


class Reader:
    """One attention step: the question looks at all symbols and their places."""

    def __init__(self, rng, length, size=24):
        self.e, self.places, self.ask = (N.T(rng.normal(size=(rows, size)) * 0.5) for rows in (4, length, length))
        self.q, self.k, self.v = (N.T(rng.normal(size=(size, size)) / np.sqrt(size)) for _ in range(3))
        self.out, self.size, self.length = N.Dense(rng, size, 4), size, length

    def __call__(self, words, place):
        e, n = self.e[words], len(words)
        query = (self.ask[place] @ self.q).reshape(n, 1, self.size)
        share = N.softmax(query @ ((e + self.places) @ self.k).swap() * (1 / np.sqrt(self.size)))
        return self.out((share @ (e @ self.v)).reshape(n, self.size))

    @property
    def params(self):
        return [self.e, self.places, self.ask, self.q, self.k, self.v, *self.out.params]


def with_memory(kind, length):
    """An RNN or LSTM that reads all symbols and then, as its last input, the place that is asked for."""

    class Asked(kind):
        def __init__(self, rng):
            super().__init__(rng, 32)
            inputs = 4 + length
            if kind is RNN:
                self.u = N.T(rng.normal(size=(inputs, 32)) / np.sqrt(8))
            else:
                self.w = N.T(rng.normal(size=(inputs + 32, 128)) / np.sqrt(40))

        def __call__(self, words, place):
            hot = np.eye(4 + length)
            return self.out(self.states([N.T(hot[words[:, t]]) for t in range(length)] + [N.T(hot[4 + place])])[-1])

    return Asked


LENGTH, READ_STEPS = 12, np.unique(np.r_[0, np.geomspace(20, 3000, 20).astype(int)])
READERS = [("RNN", ORANGE), ("LSTM", AQUA), ("attention", BLUE)]


def learn_to_answer(kind, seed):
    """Share of right answers at the steps in READ_STEPS, for each age of the symbol that is asked for."""
    test = np.random.default_rng(9)
    words, back = test.integers(0, 4, (1800, LENGTH)), np.tile(np.arange(LENGTH), 150)
    truth, right = words[np.arange(1800), LENGTH - 1 - back], []
    rng, step = np.random.default_rng(seed), N.Adam(0.004)
    net = Reader(np.random.default_rng(seed), LENGTH) if kind == "attention" else with_memory({"RNN": RNN, "LSTM": LSTM}[kind], LENGTH)(np.random.default_rng(seed))
    for t in range(READ_STEPS[-1] + 1):
        if t in READ_STEPS:
            hit = net(words, LENGTH - 1 - back).data.argmax(-1) == truth
            right.append([hit[back == b].mean() for b in range(LENGTH)])
        q, place = rng.integers(0, 4, (64, LENGTH)), rng.integers(0, LENGTH, 64)
        N.cross_entropy(net(q, place), q[np.arange(64), place]).backward()
        N.clip(net.params, 1)
        step(net.params)
    return right


@scene("compare-sequences", frames=84)
def compare_sequences():
    steps, makers = READ_STEPS, READERS
    done = side_by_side(learn_to_answer, [(name, seed) for name, _ in makers for seed in range(3)])
    runs = np.array(done).reshape(3, 3, len(steps), LENGTH).mean(1)
    total = runs.mean(2)
    print("compare-sequences", {n: (total[m, -1].round(2), runs[m, -1].round(2).tolist()) for m, (n, _) in enumerate(makers)})

    def draw(i, places, result):
        k = min(i // 4, len(steps) - 1)
        for m, (name, color) in enumerate(makers):
            places.plot(np.arange(1, 13), runs[m, k], color=color, lw=2, marker="o", ms=5, label=name + "  ")
            curve(result, np.maximum(steps, 12), total[m], k, color, f"{name}: {total[m, k]:.0%}")
        for ax in (places, result):
            ax.axhline(0.25, color=SOFT, lw=1, ls="--")
        label(places, f"Step {steps[k]:,}: right, by age of the symbol", "steps back (1 = the last symbol)", "share right", (0.5, 12.5), (0, 1.45))
        places.legend(loc="upper right", ncols=3)
        result.set_xscale("log")
        result.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
        label(result, "All places together", "training step", "share right", (10, 3800), (0, 1.45))
        result.legend(loc="upper left")
        places.set_xticks([1, 4, 8, 12])
        for ax in (places, result):
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])

    return draw


GROUPS = np.array([(1.6 * np.cos(a), 1.6 * np.sin(a)) for a in np.arange(8) * np.pi / 4])
MAKE_STEPS = np.unique(np.r_[0, np.geomspace(100, 16000, 20).astype(int)])


def eight(rng, n):
    return GROUPS[rng.integers(0, 8, n)] + rng.normal(0, 0.09, (n, 2))


def make_points(kind, seed):
    """Train one generative model on the eight groups. Returns 300 made points at each of the MAKE_STEPS."""
    rng, last, seen = np.random.default_rng(seed), MAKE_STEPS[-1], []
    noise, size = np.random.default_rng(1).normal(size=(300, 2)), 128
    if kind == "Diffusion":
        net, step = N.MLP(rng, (7, 96, 96, 2)), N.Adam(0.002)

        def ask(x, t):
            s = np.broadcast_to(np.asarray(t, float), len(x))[:, None] / T_MAX
            return np.c_[x, s, np.sin(2 * np.pi * s), np.cos(2 * np.pi * s), np.sin(4 * np.pi * s), np.cos(4 * np.pi * s)]

        def make():
            x, fresh = noise, np.random.default_rng(2)
            for t in range(T_MAX - 1, -1, -1):
                x = (x - BETA[t] / np.sqrt(1 - KEPT[t]) * net(ask(x, t + 1)).data) / np.sqrt(1 - BETA[t])
                x = x + (np.sqrt(BETA[t]) * fresh.normal(size=x.shape) if t else 0)
            return x

        def learn(x):
            t, extra = rng.integers(0, T_MAX, size), rng.normal(size=(size, 2))
            mixed = np.sqrt(KEPT[t])[:, None] * x + np.sqrt(1 - KEPT[t])[:, None] * extra
            N.squared_error(net(ask(mixed, t + 1)), extra).backward()
            step(net.params)
    elif kind == "VAE":
        encoder, net, step = N.MLP(rng, (2, 96, 96, 4)), N.MLP(rng, (2, 96, 96, 2)), N.Adam(0.002)

        def learn(x):
            code = encoder(x)
            mu, logvar = code[:, :2], code[:, 2:]
            miss = net(mu + N.exp(logvar * 0.5) * rng.normal(size=mu.shape)) - x
            kl = (mu * mu + N.exp(logvar) - logvar - 1.0).sum() * 0.5
            (((miss * miss).sum() * 25 + kl) * (1 / size)).backward()
            step(encoder.params + net.params)
    else:
        net, detective = N.MLP(rng, (2, 96, 96, 2)), N.MLP(rng, (2, 96, 96, 1))
        step, other = N.Adam(0.001, 0.5), N.Adam(0.001, 0.5)

        def learn(x):
            fake = net(rng.normal(size=(size, 2))).data
            N.binary_cross_entropy(detective(np.r_[x, fake]), np.r_[np.ones((size, 1)), np.zeros((size, 1))]).backward()
            other(detective.params)
            N.binary_cross_entropy(detective(net(rng.normal(size=(size, 2)))), np.ones((size, 1))).backward()
            step(net.params)
            for p in detective.params:
                p.grad = None
    for t in range(last + 1):
        if t in MAKE_STEPS:
            seen.append(make() if kind == "Diffusion" else net(noise).data)
        learn(eight(rng, size))
        if kind != "GAN":
            step.rate = 0.002 * (1 - t / last) + 1e-5
    return seen


@scene("compare-generators", frames=84, panels=("2d",) * 4, widths=(1, 1, 1, 1.05))
def compare_generators():
    names, colors, steps = ["VAE", "GAN", "Diffusion"], (ORANGE, AQUA, BLUE), MAKE_STEPS
    clouds = np.array(side_by_side(make_points, [(name, seed) for name in names for seed in range(4)])).reshape(3, 4, len(steps), 300, 2)
    away = np.sqrt(((clouds[..., None, :] - GROUPS) ** 2).sum(-1))
    close, owner = away.min(-1) < 0.27, away.argmin(-1)
    found = np.sum([(close & (owner == g)).mean(-1) > 0.02 for g in range(8)], 0)
    share = close.mean(-1)
    print("compare-generators", {n: (share[m].mean(0)[-1].round(2), found[m, :, -1].tolist()) for m, n in enumerate(names)})
    truth = eight(np.random.default_rng(3), 240)

    def draw(i, *axes):
        k = min(i // 4, len(steps) - 1)
        for m, (ax, name, color) in enumerate(zip(axes, names, colors, strict=False)):
            dots(ax, *truth[:110].T, AXIS, 9)
            dots(ax, *clouds[m, 1, k, :120].T, color, 18)
            label(ax, f"{name}: {found[m, 1, k]} of 8 groups", f"{share[m, 1, k]:.0%} near a group", "", (-2.4, 2.4), (-2.4, 2.4))
        for m, (name, color) in enumerate(zip(names, colors, strict=True)):
            curve(axes[3], np.maximum(steps, 60), share[m].mean(0), k, color, name)
        axes[3].set_xscale("log")
        axes[3].set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"])
        label(axes[3], f"Near a group, step {steps[k]:,}", "training step", "", (55, 22000), (0, 1.45))
        axes[3].set_yticks([0, 0.5, 1])
        axes[3].legend(loc="upper left")

    return draw
