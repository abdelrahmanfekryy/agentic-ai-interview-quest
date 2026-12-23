"""Chapters 21 to 26: autoencoders, GANs, diffusion, contrastive learning, and training in practice."""

import numpy as np

from computed.dl import nets as N
from computed.dl.sequences import mosaic, shifted
from computed.dl.training import loss_of, train
from computed.scene import AQUA, AXIS, BLUE, INK, ORANGE, SOFT, curve, dots, label, photo, scene, smooth, tint

GLYPHS = [BLUE, ORANGE, AQUA, INK, "#a78bfa", "#ff6b6b", "#7dd3fc", "#fde68a", "#86efac", "#f0abfc"]  # each digit is also written out


def glyphs(ax, points, y):
    for k in range(10):
        if (y == k).any():
            ax.scatter(*points[y == k].T, gid=str(k), s=48, c=GLYPHS[k], linewidths=0.4)


def shrink_and_rebuild(seed, X, steps, penalty=0.0, at=(), size=64):
    """An autoencoder with two numbers in the middle. With a penalty on the KL divergence it is a VAE."""
    rng = np.random.default_rng(seed)
    encoder, decoder = N.MLP(rng, (64, 96, 48, 4 if penalty else 2), "tanh"), N.MLP(rng, (2, 48, 96, 64), "tanh")
    step, draws, seen = N.Adam(0.003), N.batches(rng, len(X), size), []
    for t in range(steps + 1):
        if t in at:
            code = encoder(X).data[:, :2]
            seen.append((code, N.sigmoid(decoder(code)).data))
        rows = X[next(draws)]
        code = encoder(rows)
        if penalty:
            mu, logvar = code[:, :2], code[:, 2:]
            z = mu + N.exp(logvar * 0.5) * rng.normal(size=mu.shape)
            kl = (mu * mu + N.exp(logvar) - logvar - 1.0).sum() * (0.5 / size)
        else:
            z, kl = code, 0.0
        miss = N.sigmoid(decoder(z)) - rows
        ((miss * miss).sum() * (1 / size) + kl * penalty).backward()
        step(encoder.params + decoder.params)
        step.rate = 0.003 * (1 - t / steps) + 1e-4
    return encoder, decoder, seen


@scene("autoencoder", frames=85, widths=(1.1, 1))
def autoencoder():
    X, y, _, _ = N.digits(0)
    steps = np.unique(np.r_[0, np.geomspace(10, 4000, 16).astype(int)])
    _, _, seen = shrink_and_rebuild(1, X, 4000, at=set(steps))
    few = np.arange(170)
    show = [np.flatnonzero(y == d)[1] for d in (0, 3, 7)]
    miss = [((out - X) ** 2).mean() for _, out in seen]
    codes = np.array([code[few] for code, _ in seen])
    codes = codes - codes.mean(1, keepdims=True)
    codes = codes / np.abs(codes).max((1, 2), keepdims=True)  # the scale of the map has no meaning

    def draw(i, plane, pictures):
        k, part = min(i // 5, len(steps) - 1), smooth((i % 5) / 5)
        after = min(k + 1, len(steps) - 1)
        glyphs(plane, codes[k] + (codes[after] - codes[k]) * part, y[few])
        label(plane, f"The two numbers of 170 digits, step {steps[k]:,}", "first number", "second number", (-1.08, 1.08), (-1.08, 1.08))
        photo(pictures, mosaic([X[s].reshape(8, 8) for s in show] + [seen[k][1][s].reshape(8, 8) for s in show], 3), f"Original and rebuilt: error {miss[k]:.3f}")

    return draw


@scene("vae-latent", frames=91, panels=("2d",) * 3, widths=(1.2, 1.2, 1))
def vae_latent():
    X, y, _, _ = N.digits(0)
    few, runs = np.arange(200), []
    draws = np.random.default_rng(11).normal(size=(6, 2))  # the same six random points for both decoders
    for penalty in (0.0, 0.25):
        encoder, decoder, _ = shrink_and_rebuild(1, X, 4000, penalty)
        code = encoder(X).data[:, :2]
        runs.append((code[few], np.abs(code[few]).max() * 1.1, N.sigmoid(decoder(draws)).data))

    def draw(i, *axes):
        n = min(max(i - 18, 0) // 10, 6)
        for ax, (code, reach, _), name in zip(axes, runs, ("Autoencoder", "Variational autoencoder"), strict=False):
            glyphs(ax, code, y[few])
            for p in draws[:n]:
                ax.scatter(*p, s=150, facecolors="none", edgecolors=INK, linewidths=2.4, zorder=7)
            label(ax, name, "first number", "second number", (-reach, reach), (-reach, reach))
        blank = np.zeros((8, 8))
        photo(axes[2], mosaic([(run[2][d].reshape(8, 8) if d < n else blank) for d in range(6) for run in runs], 2), "Made from random points")
        axes[2].text(3.5, -1.2, "AE", color=SOFT, ha="center")
        axes[2].text(12.5, -1.2, "VAE", color=SOFT, ha="center")
        axes[2].set_ylim(53, -3)

    return draw


def game(seed, real, steps, forger_rate, detective_rate, momentum, at):
    """A GAN on points in the plane. Returns fakes from fixed noise and the detective at the steps in `at`."""
    rng = np.random.default_rng(seed)
    forger, detective = N.MLP(rng, (2, 64, 64, 2)), N.MLP(rng, (2, 64, 64, 1))
    a, b = N.Adam(forger_rate, momentum), N.Adam(detective_rate, momentum)
    fixed, seen = rng.normal(size=(300, 2)), []
    for t in range(steps + 1):
        if t in at:
            copy = N.MLP(rng, (2, 64, 64, 1))
            for mine, theirs in zip(copy.params, detective.params, strict=True):
                mine.data = theirs.data.copy()
            seen.append((forger(fixed).data, copy))
        r, f = real(rng, 128), forger(rng.normal(size=(128, 2))).data
        N.binary_cross_entropy(detective(np.r_[r, f]), np.r_[np.ones((128, 1)), np.zeros((128, 1))]).backward()
        b(detective.params)
        N.binary_cross_entropy(detective(forger(rng.normal(size=(128, 2)))), np.ones((128, 1))).backward()
        a(forger.params)
        for p in detective.params:
            p.grad = None
    return seen


def believes(ax, detective, reach, n=36):
    """The background: how sure the detective is that a point is real."""
    a, b = np.meshgrid(np.linspace(-reach, reach, n), np.linspace(-reach, reach, n))
    p = N.logistic(detective(np.c_[a.ravel(), b.ravel()]).data).reshape(a.shape)
    colors = [tint(ORANGE, 0.42), tint(ORANGE, 0.28), tint(ORANGE, 0.14), tint(INK, 0.04), tint(BLUE, 0.14), tint(BLUE, 0.28), tint(BLUE, 0.42)]
    ax.contourf(a, b, p, levels=[-0.1, 0.1, 0.25, 0.42, 0.58, 0.75, 0.9, 1.1], colors=colors, zorder=0)
    ax.grid(False)


@scene("gan-training", frames=88)
def gan_training():
    def real(rng, n):
        t = rng.uniform(0, 2 * np.pi, n)
        return np.c_[1.6 * np.sin(t), 1.2 * np.sin(2 * t)] + rng.normal(0, 0.08, (n, 2))

    steps = np.array([0, 25, 50, 100, 150, 250, 350, 500, 700, 900, 1100, 1300, 1500, 1800, 2100, 2500, 3000, 3500])
    seen = game(0, real, 3500, 0.001, 0.001, 0.5, set(steps))
    truth = real(np.random.default_rng(7), 300)
    scores = np.array([[N.logistic(d(p).data).mean() for p in (truth, fake)] for fake, d in seen])
    few = 130

    def draw(i, plane, result):
        k, part = min(i // 5, len(steps) - 1), smooth((i % 5) / 4)
        before = max(k - 1, 0)
        believes(plane, seen[k][1], 2.4)
        dots(plane, *truth[:few].T, BLUE, 20)
        dots(plane, *(seen[before][0] + (seen[k][0] - seen[before][0]) * (1 if i >= 85 else part))[:few].T, ORANGE, 20)
        label(plane, f"Step {steps[k]:,}: blue real, orange fake", "x₁", "x₂", (-2.4, 2.4), (-2.4, 2.4))
        curve(result, steps, scores[:, 0], k, BLUE, f"real points: {scores[k, 0]:.0%}")
        curve(result, steps, scores[:, 1], k, ORANGE, f"fake points: {scores[k, 1]:.0%}")
        result.axhline(0.5, color=AXIS, ls="--", lw=1.2, zorder=1)
        label(result, "\"This is real\", says the detective", "step", "belief", (-60, 3650), (0, 1))
        result.legend(loc="upper right")

    return draw


@scene("mode-collapse", frames=84)
def mode_collapse():
    corner = np.array([(np.cos(a), np.sin(a)) for a in np.arange(8) * np.pi / 4]) * 1.5

    def real(rng, n):
        return corner[rng.integers(0, 8, n)] + rng.normal(0, 0.06, (n, 2))

    steps = np.array([0, 50, 100, 200, 350, 500, 700, 900, 1200, 1500, 1800, 2100, 2500, 3000])
    runs = [[fake for fake, _ in game(0, real, 3000, *options, set(steps))] for options in ((0.001, 0.001, 0.5), (0.005, 0.001, 0.9))]
    truth = real(np.random.default_rng(7), 110)

    def found(fake):
        away = np.sqrt(((fake[:, None] - corner) ** 2).sum(-1))
        return int((np.bincount(away.argmin(1)[away.min(1) < 0.3], minlength=8) >= 6).sum())

    def draw(i, *axes):
        k, part = min(i // 6, len(steps) - 1), smooth((i % 6) / 4)
        before = max(k - 1, 0)
        for ax, run, name in zip(axes, runs, ("Balanced", "Forger too fast"), strict=True):
            dots(ax, *truth.T, BLUE, 16)
            now = run[before] + (run[k] - run[before]) * (1 if i >= 82 else part)
            dots(ax, *now[:110].T, ORANGE, 20)
            label(ax, f"{name}: {found(run[k])} of 8 groups", "x₁", "x₂", (-2.6, 2.6), (-2.6, 2.6))
            ax.text(0.04, 0.04, f"step {steps[k]:,}", transform=ax.transAxes, color=SOFT)

    return draw


T_MAX = 40
BETA = np.linspace(1e-3, 0.25, T_MAX)
KEPT = np.cumprod(1 - BETA)  # the share of the signal (its square) that is left after each step


def heart(rng, n):
    t = rng.uniform(0, 2 * np.pi, n)
    return np.c_[16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)] / 11 + rng.normal(0, 0.03, (n, 2))


@scene("diffusion-forward", frames=82)
def diffusion_forward():
    rng = np.random.default_rng(0)
    x, noise = heart(rng, 260), rng.normal(size=(260, 2))
    kept = np.r_[1, KEPT]

    def draw(i, plane, shares):
        t = min(i / 2, T_MAX)
        a = np.interp(t, np.arange(T_MAX + 1), kept)
        dots(plane, *(np.sqrt(a) * x + np.sqrt(1 - a) * noise).T, BLUE, 24)
        label(plane, f"Time step {int(t)} of {T_MAX}", "x₁", "x₂", (-3, 3), (-3, 3))
        curve(shares, np.arange(T_MAX + 1), np.sqrt(kept), int(t), BLUE, "picture × √ᾱ")
        curve(shares, np.arange(T_MAX + 1), np.sqrt(1 - kept), int(t), ORANGE, "noise × √(1 − ᾱ)")
        label(shares, f"The mix: {np.sqrt(a):.2f} picture, {np.sqrt(1 - a):.2f} noise", "time step", "factor", (-1, 41), (-0.03, 1.4))
        shares.set_yticks([0, 0.5, 1])
        shares.legend(loc="upper left", ncols=2)

    return draw


@scene("diffusion-reverse", frames=84)
def diffusion_reverse():
    rng = np.random.default_rng(0)

    def ask(x, t):
        s = np.broadcast_to(np.asarray(t, float), len(x))[:, None] / T_MAX
        return np.c_[x, s, np.sin(2 * np.pi * s), np.cos(2 * np.pi * s), np.sin(4 * np.pi * s), np.cos(4 * np.pi * s)]

    net, step = N.MLP(rng, (7, 128, 128, 2)), N.Adam(0.002)
    for k in range(5000):
        x, t, noise = heart(rng, 256), rng.integers(0, T_MAX, 256), rng.normal(size=(256, 2))
        mixed = np.sqrt(KEPT[t])[:, None] * x + np.sqrt(1 - KEPT[t])[:, None] * noise
        N.squared_error(net(ask(mixed, t + 1)), noise).backward()
        step.rate = 0.002 * (1 - k / 5000) + 1e-5
        step(net.params)
    x, path, arrows = rng.normal(size=(260, 2)), [], []
    for t in range(T_MAX - 1, -1, -1):
        guess = net(ask(x, t + 1)).data
        path.append(x)
        arrows.append(guess)
        x = (x - BETA[t] / np.sqrt(1 - KEPT[t]) * guess) / np.sqrt(1 - BETA[t])
        if t:
            x = x + np.sqrt(BETA[t]) * rng.normal(size=x.shape)
    path = np.array([*path, x])
    truth = heart(np.random.default_rng(3), 1500)
    away = np.array([np.sqrt(((p[:, None] - truth[None]) ** 2).sum(-1)).min(1).mean() for p in path])

    def draw(i, plane, result):
        k, part = min(i // 2, T_MAX), (i % 2) / 2
        now = path[k] if k == T_MAX else path[k] + (path[k + 1] - path[k]) * part
        dots(plane, *now.T, BLUE, 24)
        if k < T_MAX:  # a few arrows: the direction in which the network sees the picture
            for p, a in zip(path[k][:14], arrows[k][:14], strict=True):
                plane.plot(*np.array([p, p - 0.45 * a]).T, color=ORANGE, lw=1.6)
        label(plane, f"Time step {T_MAX - k}: {'done' if k == T_MAX else 'remove a little noise'}", "x₁", "x₂", (-3, 3), (-3, 3))
        curve(result, np.arange(T_MAX + 1), away, k, AQUA)
        label(result, f"Mean distance to the shape: {away[k]:.2f}", "steps walked back", "distance", (-1, 41), (0, 0.8))

    return draw


@scene("contrastive", frames=88)
def contrastive():
    X, y, V, v = N.digits(0)
    rng = np.random.default_rng(0)

    def view(Z, g):
        return np.clip(shifted(Z, g) + g.normal(0, 0.08, Z.shape), 0, 1)

    encoder, step, draws = N.MLP(rng, (64, 128, 64, 2)), N.Adam(0.002), N.batches(rng, len(X), 64)

    def place(x):
        z = encoder(x)
        return z / N.sqrt((z * z).sum(-1, keepdims=True) + 1e-9)

    shown = np.array([np.flatnonzero(v == d)[2] for d in range(10)])
    g = np.random.default_rng(4)
    pair, crowd = (view(V[shown], g), view(V[shown], g)), (view(V, g), view(V, g))
    steps = np.unique(np.r_[0, np.geomspace(5, 1500, 21).astype(int)])
    places, near, partner = [], [], []
    for t in range(steps[-1] + 1):
        if t in steps:
            places.append([place(p).data for p in pair])
            a, b = (place(c).data for c in crowd)
            likeness = a @ b.T
            near.append(np.diag(likeness).mean())
            partner.append(likeness.mean())
        rows = X[next(draws)]
        z = N.concat([place(view(rows, rng)), place(view(rows, rng))], 0)
        scores = z @ z.swap() * (1 / 0.2) - np.eye(128) * 1e6
        N.cross_entropy(scores, np.r_[np.arange(64, 128), np.arange(64)]).backward()
        step(encoder.params)
    angle = np.unwrap(np.array([[np.arctan2(p[:, 1], p[:, 0]) for p in two] for two in places]), axis=0)
    near, partner = np.array(near), np.array(partner)
    ring = np.linspace(0, 2 * np.pi, 90)

    def draw(i, circle, result):
        k, part = min(i // 4, len(steps) - 1), smooth((i % 4) / 4)
        after = min(k + 1, len(steps) - 1)
        now = angle[k] + (angle[after] - angle[k]) * part
        circle.plot(np.cos(ring), np.sin(ring), color=AXIS, lw=1.2)
        for d in range(10):
            a, b = now[:, d]
            circle.plot([np.cos(a), 0.8 * np.cos(b)], [np.sin(a), 0.8 * np.sin(b)], color=AXIS, lw=0.9)
            for r, w in ((1, a), (0.8, b)):
                circle.scatter([r * np.cos(w)], [r * np.sin(w)], gid=str(d), s=48, c=GLYPHS[d], linewidths=0.4)
        circle.set_aspect("equal", adjustable="box")
        label(circle, f"Two views of ten digits, step {steps[k]:,}", "", "", (-1.2, 1.2), (-1.2, 1.2), ticks=False)
        circle.grid(False)
        for side in ("left", "bottom"):
            circle.spines[side].set_visible(False)
        curve(result, np.maximum(steps, 3), near, k, BLUE, f"two views of one digit: {near[k]:.2f}")
        curve(result, np.maximum(steps, 3), partner, k, ORANGE, f"any two digits: {partner[k]:.2f}")
        result.set_xscale("log")
        label(result, "Cosine similarity, 497 new digits", "step", "", (2.5, 1900), (-0.2, 1.45))
        result.set_yticks([0, 0.5, 1])
        result.legend(loc="upper left")

    return draw


@scene("mixed-precision", frames=80)
def mixed_precision():
    X, y, _, _ = N.digits(0)
    net = N.MLP(np.random.default_rng(0), (64, 64, 64, 10), "gelu")
    train(net, N.Adam(0.002), 1500, X, y)
    N.cross_entropy(net(X), y).backward()
    slopes = np.concatenate([p.grad.ravel() for p in net.params])
    slopes = slopes[slopes != 0]
    powers = np.arange(0, 17)
    lost = np.array([(np.float16(slopes * 2.0**k) == 0).mean() for k in powers])
    edges = np.linspace(-14, 2, 65)
    size = np.log10(np.abs(slopes))

    def draw(i, picture, result):
        k = float(np.clip((i - 14) / 3.6, 0, 16))
        counts = np.histogram(size + k * np.log10(2), edges)[0] / len(size)
        limit = np.log10(2.0**-25)  # half of the smallest FP16 number: anything below is rounded to 0
        for a, c in zip(edges, counts, strict=False):
            if c:
                picture.bar(a, c, 0.25, align="edge", color=ORANGE if a + 0.125 < limit else BLUE)
        picture.axvline(limit, color=INK, lw=1.8)
        picture.text(limit - 0.3, 0.165, "FP16: becomes 0", ha="right", color=ORANGE)
        label(picture, f"Slopes × 2{str(int(k)).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}", "size of the slope", "share of all slopes", (-14, 1), (0, 0.18))
        picture.set_xticks([-12, -9, -6, -3, 0], ["10⁻¹²", "10⁻⁹", "10⁻⁶", "10⁻³", "1"])
        curve(result, powers, lost, int(k), ORANGE, f"FP16: {lost[int(k)]:.1%} lost")
        result.plot(powers, np.zeros(17), color=AQUA, label="bfloat16: nothing lost")
        label(result, "Slopes that turned into 0", "loss scale (power of 2)", "share lost", (-0.5, 16.5), (-0.002, lost[0] * 1.6))
        result.legend(loc="upper right")

    return draw


@scene("distillation", frames=80, panels=("2d",) * 3, widths=(0.7, 1.1, 1.4))
def distillation():
    X, y, V, v = N.digits(0)
    teacher = N.MLP(np.random.default_rng(0), (64, 256, 10))
    train(teacher, N.Adam(0.002), 1000, X, y)
    heat, steps, runs = 3.0, np.arange(0, 401, 16), np.zeros((2, 26))

    def soft_loss(net, rows):
        z = net(X[rows]) * (1 / heat)
        p, q = N.shares(teacher(X[rows]).data / heat), N.shares(z.data)
        value = -(p * np.log(q + 1e-12)).sum() / len(rows) * heat**2
        return N.T(value, (z,), lambda g: z.add_grad(g * (q - p) / len(rows) * heat**2))

    for seed in range(8):
        for m in range(2):
            net, step, draws = N.MLP(np.random.default_rng(seed), (64, 16, 10)), N.Adam(0.01), N.batches(np.random.default_rng(seed), 100, 25)
            for t in range(401):
                if t % 16 == 0:
                    runs[m, t // 16] += N.accuracy(net, V, v) / 8
                rows = next(draws) + 150 * seed
                (soft_loss(net, rows) if m else N.cross_entropy(net(X[rows]), y[rows])).backward()
                step(net.params)
    likes = N.shares(teacher(X).data / heat)
    # a digit on which the teacher is right but sees a second possibility
    second = np.sort(likes, 1)[:, -2] * (likes.argmax(1) == y)
    pick = np.argsort(-second)[4]

    def draw(i, picture, bars, result):
        photo(picture, X[pick].reshape(8, 8), f"Label: {y[pick]}")
        mixed = smooth((i - 14) / 14)
        now = np.eye(10)[y[pick]] * (1 - mixed) + likes[pick] * mixed
        for c in range(10):
            bars.barh(c, now[c], 0.7, color=BLUE if c == y[pick] else ORANGE)
        label(bars, "What the teacher says" if i >= 21 else "What the label says", "share", "class", (0, 1), (-0.6, 9.6))
        bars.set_yticks(range(10))
        k = int(np.clip((i - 30) // 1.9, 0, 25))
        if i >= 30:
            curve(result, steps, runs[0], k, ORANGE, f"from labels: {runs[0, k]:.0%}")
            curve(result, steps, runs[1], k, BLUE, f"from the teacher: {runs[1, k]:.0%}")
            result.legend(loc="lower right")
        label(result, "Student with 16 neurons, 100 images", "step", "accuracy on new digits", (-10, 415), (0, 1))

    return draw


@scene("curve-gallery", frames=120, widths=(1, 1.15))
def curve_gallery():
    X, y, V, v = N.digits(0)
    steps, rng = np.arange(0, 401, 20), np.random.default_rng(0)

    def run(rate, X=X, y=y, V=V, size=32, steps_at=steps, sizes=(64, 64, 64, 10)):
        net = N.MLP(np.random.default_rng(0), sizes)
        return train(net, N.SGD(rate), 400, X, y, size, at=steps_at, look=lambda n: (loss_of(n, X, y), loss_of(n, V, v)))

    noisy = y[:120].copy()
    noisy[:30] = rng.integers(0, 10, 30)
    order = np.argsort(y)
    ordered, at = [], 0
    net, step = N.MLP(np.random.default_rng(0), (64, 64, 64, 10)), N.SGD(0.1)
    for t in range(401):  # no shuffling: all zeros first, then all ones, ...
        if t % 20 == 0:
            ordered.append((loss_of(net, X[order[at : at + 32]], y[order[at : at + 32]]), loss_of(net, V, v)))
        rows = order[at : at + 32]
        N.cross_entropy(net(X[rows]), y[rows]).backward()
        step(net.params)
        at = (at + 32) % (1300 - 32)
    runs = [
        (run(3.0), "Never falls, or jumps", "learning rate too large"),
        (run(0.004), "Falls, but very slowly", "learning rate too small"),
        (run(0.3, X[:120], noisy, size=20), "Training falls, validation climbs", "overfitting: too little data"),
        (run(0.3, V=V * 16), "Validation bad from the first step", "validation data not scaled like training"),
        (run(0.1, y=rng.permutation(y)), "Stays at 2.30 = ln(10): guessing", "labels don't belong to the images"),
        (np.array(ordered), "Waves", "data not shuffled: one class after the other"),
    ]

    def draw(i, losses, table):
        k, part = min(i // 20, 5), min(int((i % 20) * 1.6), 20)
        if i == 119:
            part = 20
        shown = np.minimum(runs[k][0], 7.5)
        curve(losses, steps, shown[:, 0], part, BLUE, "training")
        curve(losses, steps, shown[:, 1], part, ORANGE, "validation")
        label(losses, f"Run {k + 1} of 6", "step", "loss", (-10, 415), (0, 7))
        losses.legend(loc="upper right")
        for n, (_, sign, cause) in enumerate(runs[: k + 1]):
            table.text(0.02, 0.93 - 0.165 * n, f"{n + 1}  {sign}", transform=table.transAxes, color=INK if n == k else SOFT, weight="bold" if n == k else "normal")
            if n < k or part >= 13:
                table.text(0.065, 0.93 - 0.165 * n - 0.068, f"→ {cause}", transform=table.transAxes, color=AQUA)
        label(table, "Symptom and cause", ticks=False)
        table.grid(False)
        for side in ("left", "bottom"):
            table.spines[side].set_visible(False)

    return draw


@scene("one-batch", frames=84)
def one_batch():
    X, y, V, v = N.digits(0)
    steps, single, whole = np.arange(0, 401, 10), [], []
    for bug in (False, True):
        loss = (lambda out, t: N.cross_entropy(N.softmax(out), t)) if bug else N.cross_entropy  # the bug: softmax twice
        for rows, seen in ((slice(0, 16), single), (slice(None), whole)):
            net, step, values = N.MLP(np.random.default_rng(0), (64, 64, 10)), N.Adam(0.005), []
            draws = N.batches(np.random.default_rng(0), len(X[rows]), 16)
            for t in range(401):
                pick = next(draws)
                now = loss(net(X[pick]), y[pick])
                if t % 10 == 0:
                    values.append(float(now.data) if seen is single else N.accuracy(net, V, v))
                now.backward()
                step(net.params)
            seen.append(np.array(values))

    def draw(i, losses, result):
        k = min(i // 2, 40)
        for ax, runs, form in ((losses, single, "{:.2f}"), (result, whole, "{:.0%}")):
            curve(ax, steps, runs[0], k, BLUE, "correct: " + form.format(runs[0][k]))
            curve(ax, steps, runs[1], k, ORANGE, "softmax applied twice: " + form.format(runs[1][k]))
        label(losses, "The same 16 images again and again", "step", "loss", (-10, 415), (-0.06, 3.4))
        losses.legend(loc="upper right")
        label(result, "All images: the bug hides", "step", "accuracy on new digits", (-10, 415), (0, 1.03))
        result.legend(loc="lower right")

    return draw
