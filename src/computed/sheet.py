"""A table with every number, for the "number by number" scenes, and the walk through their states."""

import numpy as np

from computed.scene import AXIS, INK, SOFT, label, smooth

WIDE = (1, 1.45)  # a picture and its table
THREE = (1, 1.5, 0.72)  # a picture, its table and a curve


def number(v):
    if isinstance(v, str):
        return v
    if isinstance(v, int | np.integer):
        return str(v).replace("-", "−")
    return f"{v + 0:.2f}".replace("-0.00", "0.00").replace("-", "−")


def sheet(ax, i, title, columns, foot=(), lines=(), rows=None):
    """A table. columns: (right edge from 0 to 10, name, values, color, first frame). foot: (right edge,
    value, color, first frame), below a rule. lines: (text, color, first frame), below the table."""
    rows = rows or max(len(c[2]) for c in columns)

    def say(at, row, text, color, ha="right", bold=False):
        ax.text(at, 10.6 - row, number(text), color=color, ha=ha, fontsize=9.5,
                weight="bold" if bold else "normal")  # fmt: skip

    for at, name, values, color, since in columns:
        if i >= since:
            say(at, 0, name, SOFT)
        for row, v in enumerate(values):
            if i >= since + (row if since else 0):
                say(at, row + 1, v, color)
    if foot:
        ax.plot([-0.6, 10.1], [10.3 - rows] * 2, color=AXIS, lw=1, clip_on=False)
        for at, text, color, since in foot:
            if i >= since:
                say(at, rows + 1, text, color, "left" if at < 0 else "right", color == INK)
    for row, (text, color, since) in enumerate(lines):
        if i >= since:
            say(-0.6, rows + bool(foot) + 1.35 + 1.05 * row, text, color, "left")
    label(ax, title, xlim=(0, 10), ylim=(0, 11), ticks=False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def state(i, first, each, count):
    """Which state is shown at frame i, and how far the picture has moved to it (0 to 1)."""
    if i < first:
        return 0, 1.0
    k = min((i - first) // each + 1, count - 1)
    return k, float(smooth((i - first - each * (k - 1) + 1) / 3))


def glide(path, k, moved):
    return path[k] if not k else path[k - 1] + (path[k] - path[k - 1]) * moved
