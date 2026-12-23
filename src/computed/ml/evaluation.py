"""Chapter 3: how good is the model?"""

import numpy as np
from matplotlib.patches import Rectangle
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, QuantileRegressor

from computed.scene import (
    AXIS,
    BLUE,
    DARK,
    INK,
    ORANGE,
    SOFT,
    curve,
    dots,
    label,
    scene,
    smooth,
    tint,
)

NEGATIVE, POSITIVE = norm(0.36, 0.13), norm(0.64, 0.13)
AUC = norm.cdf((0.64 - 0.36) / np.hypot(0.13, 0.13))
GRID = np.linspace(0, 1, 300)


@scene("confusion-matrix", frames=80, widths=(1.25, 1))
def confusion_matrix():
    rng = np.random.default_rng(1)
    low = np.clip(rng.normal(0.36, 0.14, 60), 0.02, 0.98)
    high = np.clip(rng.normal(0.64, 0.14, 40), 0.02, 0.98)
    jitter = rng.uniform(-0.32, 0.32, 100)
    t = 0.5 + 0.35 * np.sin(np.linspace(0, 2 * np.pi, 80))

    def draw(i, data, matrix):
        tp, fp = (high >= t[i]).sum(), (low >= t[i]).sum()
        fn, tn = 40 - tp, 60 - fp
        data.axvspan(t[i], 1, color=ORANGE, alpha=0.1, lw=0)
        dots(data, low, jitter[:60], BLUE)
        dots(data, high, 1 + jitter[60:], ORANGE)
        data.axvline(t[i], color=INK)
        label(data, f"Right of the threshold {t[i]:.2f}: called positive",
              "score given by the model", "", (0, 1), (-0.6, 1.6))  # fmt: skip
        names = ["really\nnegative", "really\npositive"]
        data.set_yticks([0, 1], names, rotation=90, va="center")
        cells = [(0, 1, "TP", tp, 1), (1, 1, "FN", fn, 0), (0, 0, "FP", fp, 0), (1, 0, "TN", tn, 1)]
        for x, y, name, n, right in cells:
            color = tint(BLUE, 0.1 + 0.5 * n / 60) if right else tint(ORANGE, 0.1 + 0.8 * n / 60)
            matrix.add_patch(Rectangle((x + 0.02, y + 0.02), 0.96, 0.96, fc=color))
            matrix.text(x + 0.5, y + 0.52, n, ha="center", va="center", fontsize=22, weight="bold")
            matrix.text(x + 0.5, y + 0.2, name, ha="center", color=SOFT)
        label(matrix, f"Precision {tp / max(tp + fp, 1):.2f}, Recall {tp / 40:.2f}", "", "",
              (0, 2), (0, 2))  # fmt: skip
        matrix.set_xticks([0.5, 1.5], ["called positive", "called negative"])
        matrix.set_yticks([0.5, 1.5], names, rotation=90, va="center")
        matrix.grid(False)

    return draw


@scene("roc-auc", frames=80)
def roc_auc():
    t = np.linspace(1, 0, 80)
    fpr, tpr = NEGATIVE.sf(t), POSITIVE.sf(t)

    def draw(i, data, roc):
        for part, color, name in [(NEGATIVE, BLUE, "negative"), (POSITIVE, ORANGE, "positive")]:
            data.plot(GRID, part.pdf(GRID), color=color, label=name)
            caught = t[i] <= GRID
            data.fill_between(GRID[caught], part.pdf(GRID[caught]), color=color, alpha=0.3, lw=0)
        data.axvline(t[i], color=INK)
        label(
            data, f"Threshold {t[i]:.2f}", "score given by the model", "density", (0, 1), (0, 3.9)
        )
        data.legend(loc="upper left", ncols=2)
        roc.plot([0, 1], [0, 1], color=AXIS)
        roc.text(0.62, 0.53, "guessing", color=SOFT)
        roc.fill_between(fpr[: i + 1], tpr[: i + 1], color=BLUE, alpha=0.12, lw=0)
        roc.plot(fpr[: i + 1], tpr[: i + 1], color=BLUE)
        dots(roc, fpr[i], tpr[i], INK, 90, zorder=5)
        done = f", AUC = {AUC:.2f}" if i == 79 else ""
        label(roc, f"TPR {tpr[i]:.2f}, FPR {fpr[i]:.2f}{done}", "false positive rate",
              "true positive rate", (-0.02, 1.02), (0, 1.04))  # fmt: skip

    return draw


@scene("precision-recall", frames=70)
def precision_recall():
    share = np.geomspace(0.5, 0.005, 70)
    t = np.linspace(1.3, -0.3, 400)
    fpr, tpr = NEGATIVE.sf(t), POSITIVE.sf(t)

    def draw(i, roc, pr):
        roc.plot([0, 1], [0, 1], color=AXIS)
        roc.plot(fpr, tpr, color=BLUE, lw=2.5)
        label(roc, f"ROC: AUC {AUC:.2f}, whatever the share", "false positive rate",
              "true positive rate", (-0.02, 1.02), (0, 1.04))  # fmt: skip
        precision = share[i] * tpr / (share[i] * tpr + (1 - share[i]) * fpr)
        average = np.trapezoid(precision, tpr)
        pr.fill_between(tpr, precision, color=ORANGE, alpha=0.12, lw=0)
        pr.plot(tpr, precision, color=ORANGE, lw=2.5)
        pr.axhline(share[i], color=AXIS)
        pr.text(0.02, share[i] + 0.02, "guessing", color=SOFT)
        label(pr, f"{share[i]:.1%} positives: average precision {average:.2f}", "recall",
              "precision", (-0.02, 1.02), (0, 1.04))  # fmt: skip

    return draw


@scene("calibration", frames=70)
def calibration():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 1.1, 20000)
    y = rng.uniform(size=20000) < 1 / (1 + np.exp(-z))
    temperature = 1 + 2 * smooth(np.linspace(0, 1, 70))
    centers = np.arange(10) / 10 + 0.05

    def draw(i, reliability, scores):
        p = 1 / (1 + np.exp(-3 * z / temperature[i]))
        b = np.minimum((p * 10).astype(int), 9)
        n = np.bincount(b, minlength=10)
        said, was = np.bincount(b, p, 10) / n, np.bincount(b, y, 10) / n
        ece = (n / n.sum() * np.abs(said - was)).sum()
        reliability.plot([0, 1], [0, 1], color=AXIS)
        reliability.vlines(said, said, was, color=ORANGE, lw=2)
        reliability.plot(said, was, color=BLUE, marker="o", ms=7, mec=DARK)
        label(reliability, f"Calibration error {ece:.3f}", "probability the model says",
              "share that was positive", (0, 1), (0, 1))  # fmt: skip
        scores.bar(centers, n / n.sum(), width=0.092, color=BLUE)
        label(scores, f"Scores divided by T = {temperature[i]:.2f}", "probability the model says",
              "share of predictions", (0, 1), (0, 0.4))  # fmt: skip

    return draw


@scene("regression-metrics", frames=60)
def regression_metrics():
    rng = np.random.default_rng(4)
    x = np.linspace(0.5, 9.5, 16)
    y = 0.6 * x + 2 + rng.normal(0, 0.5, 16)
    push = np.linspace(0, 14, 60)
    X, states = x[:, None], []
    for up in push:
        moved = y.copy()
        moved[13] += up
        square = LinearRegression().fit(X, moved)
        absolute = QuantileRegressor(quantile=0.5, alpha=0).fit(X, moved)
        error = moved - (0.6 * x + 2)
        states.append((moved, square.predict(X), absolute.predict(X),
                       (error**2).mean(), np.abs(error).mean()))  # fmt: skip
    mse, mae = (np.array([s[k] / states[0][k] for s in states]) for k in (3, 4))

    def draw(i, data, result):
        moved, square, absolute, *_ = states[i]
        data.plot(x, square, color=ORANGE, lw=2.5, label="line that minimizes MSE")
        data.plot(x, absolute, color=BLUE, lw=2.5, label="line that minimizes MAE")
        dots(data, np.delete(x, 13), np.delete(moved, 13), INK)
        dots(data, x[13], moved[13], ORANGE, 120)
        label(data, "One outlier walks away", "x", "y", (0, 10), (0, 24))
        data.legend(loc="upper left")
        curve(result, push, mse, i, ORANGE, f"MSE ×{mse[i]:.0f}")
        curve(result, push, mae, i, BLUE, f"MAE ×{mae[i]:.0f}")
        label(result, "Error compared with the start",
              "distance the outlier moved", "times the first value", (0, 14.5),
              (0, mse.max() * 1.1))  # fmt: skip
        result.legend(loc="upper left")

    return draw
