"""Fewer dimensions."""

import numpy as np
from sklearn.datasets import load_digits

from computed.ml.margins import turning
from computed.scene import AQUA, AXIS, BLUE, ORANGE, PANEL, PIXELS, SOFT, curve, dots, label, scene


@scene("pca", frames=90)
def pca():
    rng = np.random.default_rng(3)
    X = rng.multivariate_normal((0, 0), [[2.6, 1.5], [1.5, 1.4]], 45)
    X -= X.mean(0)
    cov = X.T @ X / 45
    top = np.linalg.eigh(cov)[1][:, -1]
    angles = turning(np.arctan2(top[1], top[0]) % np.pi, 90, np.pi / 2)
    sweep = np.linspace(np.pi / 2, 1.5 * np.pi, 200)

    def spread(angle):
        d = np.stack([np.cos(angle), np.sin(angle)], -1)
        return np.einsum("...i,ij,...j", d, cov, d)

    def draw(i, data, result):
        d = np.array([np.cos(angles[i]), np.sin(angles[i])])
        shadow = np.outer(X @ d, d)
        data.plot(*np.outer([-7, 7], d).T, color=AXIS, lw=1.5)
        for p, q in zip(X, shadow, strict=True):
            data.plot(*np.c_[p, q], color=AQUA, lw=1, zorder=1)
        dots(data, *X.T, BLUE, 36)
        dots(data, *shadow.T, ORANGE, 40, zorder=5)
        label(data, "Points and their shadows on the line", "x₁", "x₂", (-5.4, 5.4), (-3.5, 3.5))
        data.set_aspect("equal")
        at = np.degrees((angles[i] - np.pi / 2) % np.pi)
        seen = np.degrees(sweep - np.pi / 2)
        total = np.trace(cov)
        result.plot(seen, spread(sweep), color=ORANGE, label="spread of the shadows (variance)")
        result.plot(seen, total - spread(sweep), color=AQUA, label="squared distance to the line")
        dots(result, at, spread(angles[i]), ORANGE, 110)
        dots(result, at, total - spread(angles[i]), AQUA, 110)
        label(result, f"Kept {spread(angles[i]) / total:.0%} of the variance",
              "turn of the line (degrees)", "variance", (0, 180), (0, total * 1.35))  # fmt: skip
        result.legend(loc="upper left")

    return draw


@scene("svd-digits", frames=78, widths=(1.5, 1))
def svd_digits():
    X, y = load_digits(return_X_y=True)
    mean = X.mean(0)
    _, s, V = np.linalg.svd(X - mean, full_matrices=False)
    kept = np.cumsum(s**2) / (s**2).sum()
    rows = [np.flatnonzero(y == d)[2] for d in (0, 2, 3, 5, 6, 8)]
    ks = np.array([0, 1, 2, 3, 5, 8, 12, 16, 20, 28, 36, 48, 64])

    def strip(images):
        padded = np.pad(images.reshape(-1, 8, 8), ((0, 0), (0, 0), (1, 1)))
        return np.hstack(padded)

    def draw(i, images, result):
        k = ks[min(i // 6, len(ks) - 1)]
        rebuilt = mean + (X[rows] - mean) @ V[:k].T @ V[:k]
        picture = np.vstack([strip(X[rows]), np.zeros((2, 60)), strip(rebuilt)])
        images.imshow(picture, cmap=PIXELS, vmin=0, vmax=16, aspect="auto")
        images.axhspan(7.5, 9.5, color=PANEL)
        label(images, f"Digits rebuilt from {k} of 64 numbers", "", "", ticks=False)
        images.set_yticks([3.5, 13.5], ["original", "rebuilt"], rotation=90, va="center")
        images.grid(False)
        for spine in images.spines.values():
            spine.set_visible(False)
        curve(result, np.arange(65), np.r_[0, kept], k, ORANGE)
        label(result, f"Variance kept: {np.r_[0, kept][k]:.0%}", "components k", "share kept",
              (-1, 66), (0, 1.05))  # fmt: skip

    return draw


def neighbor_map(X, Y, steps):
    """t-SNE with perplexity 30 from the start map Y: the map and its KL divergence at every 6th step."""
    n = len(X)
    D = ((X[:, None] - X) ** 2).sum(2)
    P = np.zeros((n, n))
    for i in range(n):  # find the width of each bell curve that gives perplexity 30
        low, high = 0.0, 1e4
        others = np.delete(np.arange(n), i)
        for _ in range(60):
            beta = (low + high) / 2
            p = np.exp(-(D[i, others] - D[i, others].min()) * beta)
            p /= p.sum()
            entropy = -(p * np.log(p + 1e-12)).sum()
            low, high = (beta, high) if entropy > np.log(30) else (low, beta)
        P[i, others] = p
    P = np.maximum((P + P.T) / (2 * n), 1e-12)
    speed, gains, frames, cost = np.zeros_like(Y), np.ones_like(Y), [], []
    for step in range(steps):
        d = Y[:, None] - Y
        q = 1 / (1 + (d**2).sum(2))
        np.fill_diagonal(q, 0)
        Q = np.maximum(q / q.sum(), 1e-12)
        if step % 6 == 0:
            frames.append(Y.copy())
            cost.append((P * np.log(P / Q))[~np.eye(n, dtype=bool)].sum())
        gradient = 4 * (((P * (12 if step < 120 else 1) - Q) * q)[..., None] * d).sum(1)
        gains = np.where(np.sign(gradient) != np.sign(speed), gains + 0.2, gains * 0.8).clip(0.01)
        speed = (0.5 if step < 120 else 0.8) * speed - 60 * gains * gradient
        Y = Y + speed - Y.mean(0)
    return frames, np.array(cost)


@scene("t-sne", frames=90, widths=(1.3, 1))
def t_sne():
    X, y = load_digits(n_class=6, return_X_y=True)
    X, y = X[:420] / 16, y[:420]
    frames, cost = neighbor_map(X, np.random.default_rng(0).normal(0, 1e-2, (420, 2)), 540)
    steps = np.arange(90) * 6
    colors = [BLUE, ORANGE, AQUA, "#b57bff", "#ff5d6c", "#e6edf3"]

    def draw(i, picture, result):
        at = frames[i]
        for k in range(6):
            picture.scatter(*at[y == k].T, gid=str(k), s=48, c=colors[k], linewidths=0.4)
        size = max(np.abs(at).max() * 1.1, 1)
        label(picture, f"Step {steps[i]}: 64 pixels per digit, drawn in 2D", "", "",
              (-size, size), (-size, size), ticks=False)  # fmt: skip
        curve(result, steps, cost, i, SOFT)
        if i > 20:
            result.axvline(120, color=AXIS, zorder=1)
            result.text(128, max(cost) * 0.98, "attraction ×12 ends", color=SOFT)
        label(result, f"KL divergence: {cost[i]:.2f}", "step", "mismatch of neighborhoods",
              (0, 540), (0, max(cost) * 1.08))  # fmt: skip

    return draw
