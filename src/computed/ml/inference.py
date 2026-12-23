"""Chapter 2, too: how far a fitted line can be trusted."""

import numpy as np
from scipy import stats

from computed.scene import AQUA, AXIS, BLUE, INK, ORANGE, SOFT, curve, dots, label, scene, smooth

# 12 deliveries: distance in km and time in minutes. Made with 10 + 3x and noise of 5 minutes.
KM = np.array([1, 2, 2.5, 3, 4, 4.5, 5.5, 6, 7, 8, 9, 10])
MINUTES = np.round(10 + 3 * KM + np.random.default_rng(2).normal(0, 5, 12))


def fit(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept, y - slope * x - intercept


def standard(v):
    return (v - v.mean()) / v.std()


@scene("correlation", frames=110)
def correlation():
    rng = np.random.default_rng(4)
    x = standard(rng.normal(size=50))
    rest = rng.normal(size=50)
    rest = standard(rest - x * (rest @ x) / (x @ x))  # no correlation with x at all
    square = x**2 - np.polyval(np.polyfit(x, x**2, 1), x)
    bend = standard(square) + 0.15 * rest  # a clear curve, and still r = 0

    def draw(i, data, result):
        r = 0.9 - 1.8 * smooth((i - 25) / 45)
        y = r * x + np.sqrt(1 - r**2) * rest
        y = standard(y + (bend - y) * smooth((i - 78) / 14))
        r = (x * y).mean()
        data.axhline(0, color=AXIS, lw=1)
        data.axvline(0, color=AXIS, lw=1)
        dots(data, x, y, [BLUE if v > 0 else ORANGE for v in x * y], 45)
        label(data, "Blue votes for +, orange for −", "x (standardized)", "y (standardized)",
              (-3, 3), (-3, 3))  # fmt: skip
        grid = np.linspace(-1, 1, 81)
        result.plot(grid, grid**2, color=AXIS)
        dots(result, r, r**2, AQUA, 130, zorder=5)
        shown = f"{r + 0:.2f}".replace("-0.00", "0.00").replace("-", "−")
        label(result, f"r = {shown}, R² = {r**2:.2f}", "correlation r", "R² of the best line",
              (-1.05, 1.05), (-0.04, 1.05))  # fmt: skip
        result.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])

    return draw


@scene("residual-plots", frames=100, panels=("2d",) * 4)
def residual_plots():
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(0, 10, 45))
    memory = np.zeros(45)
    for k in range(1, 45):
        memory[k] = 0.92 * memory[k - 1] + rng.normal(0, 0.9)
    cases = [
        ("Healthy", rng.normal(0, 1, 45)),
        ("Curve", 0.16 * (x - 5) ** 2 + rng.normal(0, 0.5, 45)),
        ("Funnel", rng.normal(0, 1, 45) * (0.15 + 0.2 * x)),
        ("Memory", memory),
    ]
    fits = [fit(x, 0.8 * (x - 5) + noise) for _, noise in cases]

    def draw(i, *axes):
        for k, (ax, (name, _), (slope, _, rest)) in enumerate(zip(axes, cases, fits, strict=True)):
            tilt = 1 - smooth((i - 25 * k - 5) / 13)  # the line is turned until it lies flat
            line = tilt * slope * (x - x.mean())
            ax.plot(x[[0, -1]], line[[0, -1]], color=BLUE, lw=2.2)
            dots(ax, x, line + rest, INK if k == 0 else ORANGE, 26)
            label(ax, name, "time" if k == 3 else "x", "", (-0.4, 10.4), (-6, 6))
        axes[0].set_ylabel("residual")

    return draw


@scene("slope-uncertainty", frames=100)
def slope_uncertainty():
    rng = np.random.default_rng(0)
    samples = [MINUTES, *(10 + 3 * KM + rng.normal(0, 5, (499, 12)))]
    fits = np.array([fit(KM, y)[:2] for y in samples])
    bins = np.arange(-0.5, 6.01, 0.25)
    spread = fits[:, 0].std()

    def draw(i, data, result):
        k = min(i // 7, 5)  # the first samples one by one, then many at once
        count = k + 1 if i < 42 else int(np.interp(i, [42, 82], [6, 500]))
        y = samples[k]
        if k:
            y = samples[k - 1] + (y - samples[k - 1]) * smooth((i - 7 * k + 1) / 3)
        for slope, start in fits[1 : min(count, 45)]:
            data.plot([0, 11], [start, start + 11 * slope], color=BLUE, lw=0.9, alpha=0.35)
        if i >= 42:
            y = samples[0]
        slope, start = fits[k] if i < 42 else fits[0]
        data.plot([0, 11], [start, start + 11 * slope], color=ORANGE, lw=2.5)
        dots(data, KM, y, INK, 45)
        label(data, f"Sample {k + 1}: slope {slope:.2f}" if i < 42 else "Sample 1 among the others",
              "distance in km", "minutes", (0, 11), (0, 55))  # fmt: skip
        heights = np.histogram(fits[:count, 0], bins)[0]
        for left, height in zip(bins, heights, strict=False):
            if height:
                inside = abs(left + 0.125 - 3) < 2 * spread
                result.bar(left, height, 0.23, align="edge", color=BLUE if inside else SOFT)
        result.axvline(0, color=ORANGE, lw=2)
        result.text(0.12, 101, "slope 0:\nno relation", color=ORANGE, fontsize=9.5, va="top")
        word = "slope" if count == 1 else "slopes"
        label(result, f"{count} {word}" + (f", typical distance {spread:.2f}" if i >= 82 else ""),
              "slope: minutes per km", "how many samples", (-0.5, 6), (0, 108))  # fmt: skip

    return draw


def half_widths(x, y, at):
    """Half the width of the 95% confidence and prediction intervals at the points `at`."""
    n, rest = len(x), fit(x, y)[2]
    s = np.sqrt(rest @ rest / (n - 2))
    line = 1 / n + (at - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()
    t = stats.t.ppf(0.975, n - 2)
    return t * s * np.sqrt(line), t * s * np.sqrt(1 + line)


@scene("two-intervals", frames=90)
def two_intervals():
    rng = np.random.default_rng(5)
    more = rng.uniform(1, 10, 288)
    x = np.r_[KM, more]
    y = np.r_[MINUTES, 10 + 3 * more + rng.normal(0, 5, 288)]
    sizes = np.geomspace(12, 300, 66).round().astype(int)
    grid = np.linspace(0, 14, 29)
    widths = np.array([half_widths(x[:n], y[:n], 5.0) for n in sizes])

    def draw(i, data, result):
        k = int(np.clip(i - 20, 0, 65))
        n = sizes[k]
        slope, start, _ = fit(x[:n], y[:n])
        line, point = half_widths(x[:n], y[:n], grid)
        middle = start + slope * grid
        data.fill_between(grid, middle - point, middle + point, color=ORANGE, alpha=0.18, lw=0)
        data.fill_between(grid, middle - line, middle + line, color=BLUE, alpha=0.5, lw=0, zorder=2)
        data.plot(grid, middle, color=BLUE, lw=2)
        dots(data, x[:n], y[:n], INK, 22)
        label(data, f"{n} deliveries", "distance in km", "minutes", (0, 14), (-10, 75))
        curve(result, sizes, widths[:, 1], k, ORANGE, "one new delivery")
        curve(result, sizes, widths[:, 0], k, BLUE, "the line itself")
        result.set_xscale("log")
        result.legend(loc="upper right")
        label(result, f"At 5 km: ±{widths[k, 1]:.1f} and ±{widths[k, 0]:.1f} min", "deliveries (log scale)",
              "± minutes", (10, 330), (0, 20))  # fmt: skip
        result.set_xticks([12, 30, 100, 300], ["12", "30", "100", "300"])
        result.minorticks_off()

    return draw


@scene("multicollinearity", frames=80)
def multicollinearity():
    rng = np.random.default_rng(3)
    a = standard(rng.normal(size=50))
    b = rng.normal(size=50)
    b = standard(b - a * (b @ a) / (a @ a))
    noise = rng.normal(size=(80, 50))  # 80 samples of the same relation y = x₁ + x₂ + noise

    def draw(i, data, result):
        r = 0.98 * np.sin(np.pi / 2 * smooth((i - 8) / 60))
        X = np.c_[a, r * a + np.sqrt(1 - r**2) * b]
        weights = 1 + np.linalg.solve(X.T @ X, X.T @ noise.T).T
        dots(data, *X.T, INK, 40)
        label(data, f"Correlation of the features: {r:.2f}", "feature x₁", "feature x₂",
              (-3.4, 3.4), (-3.4, 3.4))  # fmt: skip
        result.plot([-2, 4], [4, -2], color=AXIS, lw=1.2)
        dots(result, *weights.T, ORANGE, 32)
        result.plot(1, 1, "+", color=INK, ms=12, mew=2.5, zorder=6)
        label(result, f"Weights of 80 refits, VIF = {1 / (1 - r**2):.1f}", "weight w₁", "weight w₂",
              (-1.6, 3.6), (-1.6, 3.6))  # fmt: skip

    return draw
