"""Chapter 4: neighbors, Bayes and margins."""

import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from computed.scene import (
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


@scene("k-nearest-neighbors", frames=78)
def k_nearest_neighbors():
    X, y = make_moons(160, noise=0.32, random_state=2)
    X_new, y_new = make_moons(2000, noise=0.32, random_state=3)
    ks = np.array([1, 3, 5, 7, 9, 13, 17, 25, 35, 51, 75, 101, 141])
    a, b, points = mesh((-2, 3), (-1.6, 2), 130)
    query = np.array([0.45, 0.15])
    near = np.argsort(((X - query) ** 2).sum(1))
    models = [KNeighborsClassifier(k).fit(X, y) for k in ks]
    maps = [m.predict(points) for m in models]
    train = np.array([1 - m.score(X, y) for m in models])
    test = np.array([1 - m.score(X_new, y_new) for m in models])

    def draw(i, data, errors):
        k = min(i // 6, len(ks) - 1)
        regions(data, a, b, maps[k])
        for j in near[: ks[k]]:
            data.plot(*np.c_[query, X[j]], color=SOFT, lw=0.8, zorder=2)
        classes(data, X, y, 32)
        data.plot(*query, "*", color=INK, ms=17, mec=DARK, zorder=6)
        votes = y[near[: ks[k]]].mean()
        label(data, f"k = {ks[k]}: {max(votes, 1 - votes):.0%} of the star's neighbors agree",
              "x₁", "x₂", (-2, 3), (-1.6, 2))  # fmt: skip
        curve(errors, ks, train, k, BLUE, "training")
        curve(errors, ks, test, k, ORANGE, "new data")
        errors.set_xscale("log")
        errors.set_xticks([1, 3, 10, 30, 100], [1, 3, 10, 30, 100])
        label(errors, "Error", "k (left: flexible, right: smooth)", "share wrong", (0.85, 170),
              (-0.02, 0.45))  # fmt: skip
        errors.legend(loc="upper left")

    return draw


@scene("curse-of-dimensionality", frames=66)
def curse_of_dimensionality():
    rng = np.random.default_rng(1)
    dims = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000])
    distances = [
        np.linalg.norm(rng.uniform(size=(1000, d)) - rng.uniform(size=d), axis=1) for d in dims
    ]
    contrast = np.array([(d.max() - d.min()) / d.mean() for d in distances])
    bins = np.linspace(0, 2.5, 60)

    def draw(i, hist, result):
        k = min(i // 6, len(dims) - 1)
        d = distances[k] / distances[k].mean()
        hist.hist(d, bins, color=BLUE, weights=np.full(1000, 1 / 1000))
        hist.axvline(d.min(), color=ORANGE)
        hist.axvline(d.max(), color=INK)
        if d.min() > 0.4:
            hist.text(d.min() - 0.03, 0.5, "nearest", ha="right")
        hist.text(d.max() + 0.03, 0.5, "farthest")
        label(hist, f"Distances to 1,000 points in {dims[k]}D",
              "distance ÷ average distance", "share of points", (0, 2.5), (0, 0.62))  # fmt: skip
        curve(result, dims, contrast, k, ORANGE)
        result.set_xscale("log")
        label(result, f"(farthest − nearest) ÷ average = {contrast[k]:.2f}",
              "number of dimensions", "contrast", (0.8, 1300), (0, 2.6))  # fmt: skip

    return draw


@scene("naive-bayes", frames=72)
def naive_bayes():
    words = ["free", "meeting", "prize", "click", "now"]
    spam = np.array([0.30, 0.05, 0.12, 0.25, 0.30])
    ham = np.array([0.05, 0.20, 0.01, 0.06, 0.15])
    odds = np.log(0.4 / 0.6) + np.r_[0, np.cumsum(np.log(spam / ham))]
    belief = 1 / (1 + np.exp(-odds))
    place = np.arange(5)

    def draw(i, given, result):
        k = min(i // 12, 5)
        moving = smooth((i % 12) / 7) if 0 < k and i < 72 else 1
        for shift, values, color, name in [
            (-0.2, spam, ORANGE, "in spam"),
            (0.2, ham, BLUE, "in normal mail"),
        ]:  # noqa: E501
            for j in place:
                given.bar(j + shift, values[j], 0.36, color=color, alpha=1 if j < k else 0.18,
                          label=name if j == 0 else None)  # fmt: skip
        label(given, "How often each word appears", "word of the email", "P(word | class)",
              (-0.6, 4.6), (0, 0.42))  # fmt: skip
        given.set_xticks(place, words)
        given.grid(axis="x", visible=False)
        legend = given.legend(loc="upper right", ncols=2)
        for handle in legend.legend_handles:
            handle.set_alpha(1)
        now = belief[k - 1] + (belief[k] - belief[k - 1]) * moving if k else belief[0]
        result.axhline(0.5, color=AXIS)
        result.plot(np.r_[np.arange(k), k], np.r_[belief[:k], now], color=INK, lw=1.5)
        for j in range(k):
            dots(result, j, belief[j], ORANGE if belief[j] > 0.5 else BLUE, 70)
        dots(result, k, now, ORANGE if now > 0.5 else BLUE, 170, zorder=5)
        label(result, f"P(spam | words so far) = {now:.2f}", "after reading", "probability of spam",
              (-0.4, 5.4), (0, 1.06))  # fmt: skip
        result.set_xticks(range(6), ["(prior)", *words])

    return draw


def turning(best, frames, start):
    """Angles that swing through a half turn and come back to rest at the best one."""
    t = np.linspace(0, 1, frames)
    sweep = start + np.pi * np.minimum(t / 0.7, 1)
    rest = best + np.pi * np.round((sweep[-1] - best) / np.pi)
    return sweep + (rest - sweep[-1]) * smooth((t - 0.7) / 0.25)


@scene("linear-discriminant-analysis", frames=90)
def linear_discriminant_analysis():
    rng = np.random.default_rng(5)
    cov = [[1.6, 1.25], [1.25, 1.3]]
    X = np.r_[
        rng.multivariate_normal((-0.7, 0.6), cov, 45), rng.multivariate_normal((0.7, -0.6), cov, 45)
    ]  # noqa: E501
    y = np.repeat([0, 1], 45)
    X = X - X.mean(0)
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    within = sum(
        (X[y == k] - X[y == k].mean(0)).T @ (X[y == k] - X[y == k].mean(0)) for k in (0, 1)
    )
    w = np.linalg.solve(within, m1 - m0)
    best = np.arctan2(w[1], w[0]) % np.pi

    def score(angle):
        d = np.stack([np.cos(angle), np.sin(angle)], -1)
        return (d @ (m1 - m0)) ** 2 / np.einsum("...i,ij,...j", d, within, d) * 45

    angles = turning(best, 90, 0.1)
    sweep = np.linspace(0.1, np.pi + 0.1, 200)

    def draw(i, data, result):
        d = np.array([np.cos(angles[i]), np.sin(angles[i])])
        shadow = np.outer(X @ d, d)
        data.plot(*np.outer([-6, 6], d).T, color=AXIS, lw=1.5)
        for p, q in zip(X, shadow, strict=True):
            data.plot(*np.c_[p, q], color=AXIS, lw=0.5, zorder=1)
        classes(data, X, y, 22, alpha=0.4)
        for k in (0, 1):
            data.scatter(*shadow[y == k].T, s=42, c=CLASSES[k], zorder=5, edgecolors=DARK)
        label(data, "Points and their shadows on the line", "x₁", "x₂", (-5.2, 5.2), (-3.4, 3.4))
        data.set_aspect("equal")
        result.plot(np.degrees(sweep), score(sweep), color=AXIS)
        at = np.degrees((angles[i] - 0.1) % np.pi + 0.1)
        dots(result, at, score(angles[i]), ORANGE, 110)
        label(result, f"Separation J = {score(angles[i]):.2f}", "angle of the line (degrees)",
              "Fisher's criterion", None, (0, score(best) * 1.12))  # fmt: skip

    return draw


def separable():
    rng = np.random.default_rng(8)
    X = np.r_[rng.normal((-1.5, -0.6), 0.55, (18, 2)), rng.normal((1.4, 0.9), 0.55, (18, 2))]
    return X, np.repeat([0, 1], 18)


def street(ax, w, b, color=INK):
    """The boundary w·x + b = 0 and the two edges where it is +1 and -1."""
    n = np.linalg.norm(w)
    along = np.array([-w[1], w[0]]) / n * 12
    for side, style in [(0, "-"), (1, "--"), (-1, "--")]:
        on = w * (side - b) / n**2
        ax.plot(*np.c_[on - along, on + along], style, color=color, lw=2.2 if side == 0 else 1.2)
    corners = [w * (s - b) / n**2 + e * along for s, e in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]
    ax.fill(*np.array(corners).T, color=INK, alpha=0.06, lw=0, zorder=0)


@scene("svm-margin", frames=90)
def svm_margin():
    X, y = separable()
    svm = SVC(kernel="linear", C=1e6).fit(X, y)
    best = np.arctan2(*svm.coef_[0][::-1])

    def gap(angle):
        side = X @ [np.cos(angle), np.sin(angle)]
        return side[y == 0].max(), side[y == 1].min()

    span = np.linspace(best - 1.3, best + 1.5, 400)
    widths = np.array([gap(a)[1] - gap(a)[0] for a in span])
    ok = span[widths > 0.02]
    t = np.linspace(0, 1, 90)
    angles = np.where(t < 0.65, ok[0] + (ok[-1] - ok[0]) * smooth(t / 0.65),
                      ok[-1] + (best - ok[-1]) * smooth((t - 0.65) / 0.3))  # fmt: skip

    def draw(i, data, result):
        low, high = gap(angles[i])
        width = high - low
        w = np.array([np.cos(angles[i]), np.sin(angles[i])]) * 2 / width
        street(data, w, -(low + high) / width)
        classes(data, X, y, 45)
        touching = np.abs(np.abs(X @ w - (low + high) / width) - 1) < 1e-2
        data.scatter(*X[touching].T, s=190, facecolors="none", edgecolors=INK, linewidths=1.8)
        label(data, "Circled points hold up the street", "x₁", "x₂", (-3.6, 3.6), (-2.6, 2.8))
        data.set_aspect("equal")
        result.plot(np.degrees(span), np.maximum(widths, 0), color=AXIS)
        dots(result, np.degrees(angles[i]), width, ORANGE, 110)
        label(result, f"Width of the street: {width:.2f}", "direction (degrees)", "width",
              None, (0, widths.max() * 1.15))  # fmt: skip

    return draw


@scene("svm-soft-margin", frames=70)
def svm_soft_margin():
    rng = np.random.default_rng(10)
    X = np.r_[rng.normal((-1, -0.5), 0.8, (40, 2)), rng.normal((1, 0.6), 0.8, (40, 2))]
    y = np.repeat([0, 1], 40)
    strengths = np.geomspace(0.01, 100, 70)
    models = [SVC(kernel="linear", C=c).fit(X, y) for c in strengths]
    widths = np.array([2 / np.linalg.norm(m.coef_) for m in models])

    def draw(i, data, result):
        w, b = models[i].coef_[0], models[i].intercept_[0]
        slack = np.maximum(0, 1 - (2 * y - 1) * (X @ w + b))
        street(data, w, b)
        classes(data, X, y, 40)
        inside = slack > 1e-2
        data.scatter(*X[inside].T, s=130, facecolors="none", edgecolors=INK, linewidths=1.2)
        label(data, f"C = {strengths[i]:.3g}: {inside.sum()} points inside or across",
              "x₁", "x₂", (-3.8, 3.8), (-2.8, 3))  # fmt: skip
        data.set_aspect("equal")
        curve(result, strengths, widths, i, BLUE)
        result.set_xscale("log")
        label(result, f"Width of the street: {widths[i]:.2f}", "C (price of a violation)", "width",
              (0.008, 130), (0, widths.max() * 1.1))  # fmt: skip

    return draw


@scene("kernel-trick", frames=90, panels=("2d", "3d"))
def kernel_trick():
    rng = np.random.default_rng(6)
    angle = rng.uniform(0, 2 * np.pi, 120)
    radius = np.r_[rng.uniform(0, 0.9, 60), rng.uniform(1.35, 2, 60)]
    X, y = np.c_[radius * np.cos(angle), radius * np.sin(angle)], np.repeat([0, 1], 60)
    height = (X**2).sum(1)
    cut = (0.9**2 + 1.35**2) / 2
    around = np.linspace(0, 2 * np.pi, 100)
    a, b = np.meshgrid([-2.1, 2.1], [-2.1, 2.1])

    def draw(i, flat, space):
        lift, plane = smooth((i - 10) / 35), smooth((i - 48) / 15)
        classes(flat, X, y)
        if plane > 0:
            flat.plot(np.sqrt(cut) * np.cos(around), np.sqrt(cut) * np.sin(around), color=INK,
                      alpha=plane, lw=2.5)  # fmt: skip
        label(flat, "In 2D: no straight line works" if plane == 0 else "Back in 2D: a circle",
              "x₁", "x₂", (-2.3, 2.3), (-2.3, 2.3))  # fmt: skip
        flat.set_aspect("equal")
        for k in (0, 1):
            space.scatter(*X[y == k].T, lift * height[y == k], c=CLASSES[k], s=28, depthshade=False,
                          edgecolors=DARK, linewidths=0.6)  # fmt: skip
        if plane > 0:
            space.plot_surface(a, b, np.full_like(a, cut), color=SOFT, alpha=0.3 * plane)
        space.set(xlim=(-2.1, 2.1), ylim=(-2.1, 2.1), zlim=(0, 4.2), xlabel="x₁", ylabel="x₂")
        space.set_zlabel("x₁² + x₂²")
        space.set_title(
            "In 3D: a flat plane does" if plane > 0 else "Lift by distance from the center"
        )
        space.view_init(elev=30 - 20 * smooth((i - 10) / 60), azim=-60 + 0.5 * i)

    return draw


@scene("svm-gamma", frames=78)
def svm_gamma():
    X, y = make_moons(160, noise=0.28, random_state=2)
    X_new, y_new = make_moons(2000, noise=0.28, random_state=3)
    gammas = np.geomspace(0.01, 100, 13)
    a, b, points = mesh((-2, 3), (-1.6, 2), 130)
    models = [SVC(gamma=g).fit(X, y) for g in gammas]
    maps = [m.predict(points) for m in models]
    train = np.array([1 - m.score(X, y) for m in models])
    test = np.array([1 - m.score(X_new, y_new) for m in models])

    def draw(i, data, errors):
        k = min(i // 6, len(gammas) - 1)
        regions(data, a, b, maps[k])
        classes(data, X, y, 28)
        data.scatter(*X[models[k].support_].T, s=85, facecolors="none", edgecolors=INK,
                     linewidths=1)  # fmt: skip
        label(data, f"γ = {gammas[k]:.3g}: {len(models[k].support_)} of 160 are support vectors",
              "x₁", "x₂", (-2, 3), (-1.6, 2))  # fmt: skip
        curve(errors, gammas, train, k, BLUE, "training")
        curve(errors, gammas, test, k, ORANGE, "new data")
        errors.set_xscale("log")
        errors.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        label(errors, "Error", "γ (left: smooth, right: islands)", "share wrong", (0.008, 130),
              (-0.02, 0.45))  # fmt: skip
        errors.legend(loc="upper left")

    return draw
