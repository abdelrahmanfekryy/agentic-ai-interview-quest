"""Chapter 6: clustering and anomalies."""

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score

from computed.scene import (
    AXIS,
    BLUE,
    CLASSES,
    DARK,
    FAINT,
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


@scene("k-means", frames=54)
def k_means():
    X, _ = make_blobs([50, 50, 50], centers=[(-2, -1), (2, -1.2), (0.2, 2)], cluster_std=0.8,
                      random_state=1)  # fmt: skip
    centers = np.array([[-3.4, 0.6], [-2.6, 3.4], [-0.6, 3.6]])
    path, owners, inertia = [centers], [], []
    for _ in range(6):
        far = ((X[:, None] - centers) ** 2).sum(2)
        owner = far.argmin(1)
        owners.append(owner)
        inertia.append(far.min(1).sum())
        centers = np.array([X[owner == k].mean(0) for k in range(3)])
        path.append(centers)
    path, inertia = np.array(path), np.array(inertia)
    a, b, points = mesh((-5, 5), (-4, 4.5))

    def draw(i, data, result):
        k = min(i // 9, 5)
        phase = i % 9
        at = path[k] + (path[min(k + 1, 5)] - path[k]) * smooth((phase - 3) / 5)
        regions(data, a, b, ((points[:, None] - path[k]) ** 2).sum(2).argmin(1))
        classes(data, X, owners[k], 28)
        for c in range(3):
            data.plot(*path[: k + 1, c].T, color=INK, lw=1, zorder=4)
            data.plot(*at[c], "X", color=CLASSES[c], ms=17, mec=INK, mew=1.5, zorder=6)
        name = "assign points to the nearest center" if phase < 4 or k == 5 else "move centers"
        label(data, f"Round {k + 1}: {name}", "x₁", "x₂", (-5, 5), (-4, 4.5))
        curve(result, np.arange(1, 7), inertia, k, ORANGE)
        label(result, f"Inertia: {inertia[k]:.0f}", "round", "sum of squared distances",
              (0.7, 6.3), (0, inertia[0] * 1.06))  # fmt: skip

    return draw


@scene("choosing-k", frames=64, panels=("2d",) * 3)
def choosing_k():
    X, _ = make_blobs(240, centers=[(-3, -2), (2.6, -2.4), (-2.2, 2.6), (3, 2.4)], cluster_std=0.85,
                      random_state=3)  # fmt: skip
    ks = np.arange(1, 9)
    models = [KMeans(k, n_init=10, random_state=0).fit(X) for k in ks]
    inertia = np.array([m.inertia_ for m in models])
    shape = np.array([np.nan] + [silhouette_score(X, m.labels_) for m in models[1:]])

    def draw(i, data, elbow, silhouette):
        k = min(i // 8, 7)
        m = models[k]
        for p, c in zip(X, m.cluster_centers_[m.labels_], strict=True):
            data.plot(*np.c_[p, c], color=AXIS, lw=0.6, zorder=1)
        dots(data, *X.T, BLUE, 16)
        data.plot(
            *m.cluster_centers_.T, "X", color=ORANGE, ms=13, mec=INK, mew=1.2, zorder=5, ls=""
        )
        label(data, f"k = {k + 1}", "x₁", "x₂", (-6, 6), (-5.5, 5.5))
        curve(elbow, ks, inertia, k, BLUE)
        label(elbow, "Inertia: find the bend", "k", "", (0.5, 8.5), (0, inertia[0] * 1.06))
        if k:
            curve(silhouette, ks, shape, k, ORANGE)
        if k >= 3:
            for ax in (elbow, silhouette):
                ax.axvline(4, color=AXIS, zorder=1)
        label(silhouette, "Silhouette: find the peak", "k", "", (0.5, 8.5), (0, 0.8))

    return draw


@scene("hierarchical-clustering", frames=78)
def hierarchical_clustering():
    rng = np.random.default_rng(4)
    X = np.zeros((15, 2))
    while pdist(X).min() < 0.45:  # draw again until no two markers overlap
        X = np.vstack([rng.normal(c, 0.65, (5, 2)) for c in [(-2, -1), (2, -1), (0.4, 2)]])
    merges = linkage(X, "average")
    tree = dendrogram(merges, no_plot=True)
    order = np.argsort([d[1] for d in tree["dcoord"]], kind="stable")
    members = [[k] for k in range(15)]
    for left, right, *_ in merges:
        members.append(members[int(left)] + members[int(right)])
    names = [chr(65 + k) for k in range(15)]

    def draw(i, data, picture):
        n = min(i // 5, 14)
        for m in range(n):
            left, right = (X[members[int(j)]].mean(0) for j in merges[m, :2])
            data.plot(*np.c_[left, right], color=ORANGE if m == n - 1 else FAINT, lw=2.5, zorder=2)
        dots(data, *X.T, BLUE, 240)
        for name, point in zip(names, X, strict=True):
            data.text(*point, name, color=DARK, ha="center", va="center", fontsize=9, zorder=6)
        count = 15 - n
        label(data, f"{count} cluster{'s' * (count > 1)}", "x₁", "x₂", (-3.8, 3.8), (-2.6, 3.4))
        for m, j in enumerate(order[:n]):
            picture.plot(tree["icoord"][j], tree["dcoord"][j], lw=2,
                         color=ORANGE if m == n - 1 else BLUE)  # fmt: skip
        height = merges[n - 1, 2] if n else 0
        label(picture, f"Dendrogram: last merge at distance {height:.2f}", "point",
              "distance between merged clusters", (0, 150), (0, merges[-1, 2] * 1.08))  # fmt: skip
        picture.set_xticks(np.arange(15) * 10 + 5, [names[j] for j in tree["leaves"]])
        picture.grid(axis="x", visible=False)

    return draw


@scene("dbscan", frames=100, panels=("2d",))
def dbscan():
    rng = np.random.default_rng(2)
    X, _ = make_moons(170, noise=0.06, random_state=3)
    X = np.r_[X, rng.uniform((-1.5, -1), (2.5, 1.5), (18, 2))]
    radius, enough = 0.2, 5
    near = [np.flatnonzero(np.hypot(*(X - p).T) <= radius) for p in X]
    core = np.array([len(n) >= enough for n in near])
    owner, visits, cluster = np.full(len(X), -1), [], 0
    for start in range(len(X)):
        if owner[start] != -1 or not core[start]:
            continue
        owner[start], queue = cluster, [start]
        while queue:
            p = queue.pop(0)
            visits.append(p)
            for q in near[p] if core[p] else []:
                if owner[q] == -1:
                    owner[q] = cluster
                    queue.append(q)
        cluster += 1
    rank = np.full(len(X), len(X) + 1)
    rank[visits] = np.arange(len(visits))

    def draw(i, ax):
        done = int((i + 1) / 94 * len(visits))
        seen = rank < done
        dots(ax, *X[~seen].T, FAINT, 45)
        for k in range(cluster):
            dots(ax, *X[seen & (owner == k)].T, CLASSES[k % 3], 60)
        border = seen & ~core
        ax.scatter(*X[border].T, s=110, facecolors="none", edgecolors=INK, linewidths=1)
        if done < len(visits):
            for p in visits[max(done - 4, 0) : done]:
                ax.add_patch(Circle(X[p], radius, color=CLASSES[owner[p] % 3], alpha=0.18, lw=0))
            title = f"Spreading from neighbor to neighbor (ε = {radius}, minPts = {enough})"
        else:
            title = (
                f"{cluster} clusters; {(owner == -1).sum()} gray points are noise; circled: border"
            )
        label(ax, title, "x₁", "x₂", (-1.9, 2.9), (-1.1, 1.6))
        ax.set_aspect("equal")

    return draw


@scene("gaussian-mixture", frames=80)
def gaussian_mixture():
    rng = np.random.default_rng(5)
    X = np.r_[
        rng.multivariate_normal((-1.6, 0), [[1.6, 1.2], [1.2, 1.3]], 110),
        rng.multivariate_normal((1.8, 0.4), [[0.5, -0.5], [-0.5, 1.6]], 90),
    ]
    mean, cov, mix = (
        np.array([[-0.5, 3.0], [0.4, -3.0]]),
        np.array([np.eye(2)] * 2),
        np.array([0.5, 0.5]),
    )
    states = []
    for _ in range(40):
        d = X[:, None] - mean
        far = np.einsum("nki,kij,nkj->nk", d, np.linalg.inv(cov), d)
        p = mix * np.exp(-far / 2) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))
        r = p / p.sum(1, keepdims=True)
        states.append((mean, cov, r, np.log(p.sum(1)).mean()))
        n = r.sum(0)
        mean, mix = r.T @ X / n[:, None], n / n.sum()
        d = X[:, None] - mean
        cov = np.einsum("nk,nki,nkj->kij", r, d, d) / n[:, None, None]
    fit = np.array([s[3] for s in states])
    pair = np.array([to_rgb(BLUE), to_rgb(ORANGE)])
    angle = np.linspace(0, 2 * np.pi, 100)
    ring = np.c_[np.cos(angle), np.sin(angle)]

    def draw(i, data, result):
        k = min(i // 2, 39)
        mean, cov, r, _ = states[k]
        data.scatter(*X.T, s=34, c=np.clip(r @ pair, 0, 1), edgecolors=DARK, linewidths=0.6)
        for c in range(2):
            shape = np.linalg.cholesky(cov[c])
            for size in (1, 2):
                data.plot(*(mean[c] + size * ring @ shape.T).T, color=CLASSES[c], lw=3 - size * 0.8)
            data.plot(*mean[c], "X", color=CLASSES[c], ms=13, mec=INK)
        unsure = ((r > 0.1) & (r < 0.9)).any(1).sum()
        label(
            data, f"Iteration {k}: {unsure} points shared by both", "x₁", "x₂", (-5.5, 5), (-5, 5)
        )
        curve(result, np.arange(40), fit, k, SOFT)
        label(result, f"Log-likelihood per point: {fit[k]:.2f}", "iteration", "log-likelihood",
              (-0.5, 40), (fit[0] - 0.3, fit[-1] + 0.4))  # fmt: skip

    return draw


@scene("isolation-forest", frames=78)
def isolation_forest():
    rng = np.random.default_rng(1)
    X = np.r_[rng.normal(0, 0.8, (120, 2)), [[3.3, 2.9]]]
    targets = [(120, "outlier"), (int((X[:120] ** 2).sum(1).argmin()), "ordinary point")]

    def isolate(target, rng):
        inside, low, high, cuts = np.ones(len(X), bool), X.min(0) - 0.2, X.max(0) + 0.2, []
        while inside.sum() > 1:
            axis = rng.integers(2)
            cut = rng.uniform(X[inside, axis].min(), X[inside, axis].max())
            cuts.append((axis, cut, low.copy(), high.copy()))
            above = X[target, axis] > cut
            (low if above else high)[axis] = cut
            inside &= (X[:, axis] > cut) == above
        return cuts, (low, high)

    cases = []
    for target, name in targets:
        lengths = [len(isolate(target, rng)[0]) for _ in range(400)]
        typical = next(c for c in iter(lambda t=target: isolate(t, rng), None)
                       if len(c[0]) == round(np.mean(lengths)))  # fmt: skip
        cases.append((target, name, np.mean(lengths), *typical))
    longest = max(len(c[3]) for c in cases)

    def draw(i, *axes):
        for ax, (target, name, mean, cuts, box) in zip(axes, cases, strict=True):
            n = min(int(i / 70 * (longest + 1)), len(cuts))
            for k, (axis, cut, low, high) in enumerate(cuts[:n]):
                span = [low[1 - axis], high[1 - axis]]
                xy = ([cut, cut], span) if axis == 0 else (span, [cut, cut])
                ax.plot(*xy, color=ORANGE if k == n - 1 else BLUE, lw=1.4)
            low, high = cuts[n][2:] if n < len(cuts) else box
            ax.add_patch(Rectangle(low, *(high - low), fc=ORANGE, alpha=0.15, lw=0))
            dots(ax, *np.delete(X, target, 0).T, FAINT, 28)
            dots(ax, *X[target], INK, 110, zorder=6)
            state = f"alone after {n} cuts" if n == len(cuts) else f"{n} cut{'s' * (n != 1)}"
            label(ax, f"{name.capitalize()}: {state}", "x₁", "x₂", (-2.7, 3.7), (-2.7, 3.4))
            ax.grid(False)
            if i >= 72:
                ax.text(0.03, 0.04, f"average of 400 random trees: {mean:.1f}", weight="bold",
                        transform=ax.transAxes, bbox={"fc": "white", "ec": "none"})  # fmt: skip

    return draw
