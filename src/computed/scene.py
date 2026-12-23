"""What all scenes share: how one is registered and drawn, and its colors."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoLocator, MaxNLocator
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from computed.tosvg import DARK, HEIGHT, PANEL, PANEL_BOTTOM, PANEL_TOP, WIDTH, Recorder, write

OUT = Path(__file__).parents[2] / "data" / "scenes"

# The colors of styles.css as hex values, because they are mixed and animated here.
INK, SOFT, AXIS, FAINT = "#e6edf3", "#8b9bb0", "#5f7088", "#64748b"
BLUE, ORANGE, AQUA = "#4f8cff", "#ffb84d", "#20c9a6"
CLASSES = [BLUE, ORANGE, AQUA]  # told apart with any kind of color vision


def tint(color: str, strength: float = 0.28) -> tuple[float, ...]:
    return tuple(p + strength * (c - p) for c, p in zip(to_rgb(color), to_rgb(PANEL), strict=True))


PIXELS = LinearSegmentedColormap.from_list("pixels", [PANEL, "#4f8cff", "#e6edf3"])
REGIONS = ListedColormap([tint(c) for c in CLASSES])

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "text.color": INK,
        "lines.linewidth": 1.6,
    }
)


@dataclass
class Scene:
    build: Callable
    frames: int
    panels: tuple[str, ...]
    widths: tuple[float, ...] | None


SCENES: dict[str, Scene] = {}


def scene(name, frames, panels=("2d", "2d"), widths=None):
    """Register a function that prepares the data and returns `draw(i, *axes)` for frame i."""

    def register(build):
        topic = build.__module__.split(".")[-2]
        SCENES[f"{topic}/{name}"] = Scene(build, frames, panels, widths)
        return build

    return register


def render(name: str) -> int:
    """Save one scene for the app and return its size in bytes."""
    s = SCENES[name]
    topic, short = name.split("/")
    _, steps, *more = import_module(f"computed.{topic}.stories").STORIES[short]
    run, height = more[:1], (more[1] if len(more) > 1 else HEIGHT)
    bottom = PANEL_BOTTOM if height == HEIGHT else height - 8
    draw = s.build()
    fig = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100)
    widths = np.array(s.widths or [1] * len(s.panels), float)
    widths *= (WIDTH - 16 - 10 * (len(widths) - 1)) / widths.sum()
    boxes, axes, left = [], [], 8.0
    for kind, width in zip(s.panels, widths, strict=True):
        boxes.append((left, PANEL_TOP, left + width, bottom))
        sides = (6, 6, 6, 26) if kind == "3d" else (46, 12, 38, 32) if height == HEIGHT else (12, 12, 8, 32)
        x0, x1 = left + sides[0], left + width - sides[1]
        y0, y1 = height - bottom + sides[2], height - PANEL_TOP - sides[3]
        place = (x0 / WIDTH, y0 / height, (x1 - x0) / WIDTH, (y1 - y0) / height)
        axes.append(fig.add_axes(place, projection="3d" if kind == "3d" else None))
        left += width + 10
    recorder = Recorder(fig, axes, boxes)
    for i in range(s.frames):
        for ax in axes:
            ax.clear()
        draw(i, *axes)
        recorder.frame(i)
    plt.close(fig)
    markup = write(recorder, name.replace("/", "-"), s.frames, steps, *run)
    out = OUT / f"{name}.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(markup, ensure_ascii=False)
    return out.write_text(f'(window.SCENES = window.SCENES || {{}})["{name}"] = {text};\n')


def label(ax, title, x="", y="", xlim=None, ylim=None, ticks=True):
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    for axis in (ax.xaxis, ax.yaxis):
        if isinstance(axis.get_major_locator(), AutoLocator):
            axis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])


def dots(ax, x, y, color=BLUE, size=45, **more):
    ax.scatter(x, y, s=size, c=color, edgecolors=DARK, linewidths=1, **{"zorder": 3, **more})


def classes(ax, X, y, size=40, **more):
    for k in np.unique(y):
        dots(ax, *X[y == k].T, CLASSES[int(k)], size, **more)


def mesh(xlim, ylim, n=160):
    """A grid over the plot: its two coordinate arrays, and its points as rows for a model."""
    a, b = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    return a, b, np.c_[a.ravel(), b.ravel()]


def regions(ax, a, b, predicted):
    ax.pcolormesh(a, b, predicted.reshape(a.shape), cmap=REGIONS, vmin=0, vmax=2, zorder=0)


def photo(ax, pixels, title, low=0, high=1):
    """A small picture without axes, each pixel one square."""
    ax.imshow(pixels, cmap=PIXELS, vmin=low, vmax=high)
    label(ax, title, ticks=False)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def curve(ax, x, y, upto, color=BLUE, name=None):
    """A line up to and including point `upto`, with a dot at its end."""
    ax.plot(x[: upto + 1], y[: upto + 1], color=color, label=name)
    dots(ax, x[upto], y[upto], color, 70, zorder=5)


def smooth(t):
    """0 to 1 with a soft start and end."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def between(path, i, per_step):
    """The position at frame i on a path of points that takes `per_step` frames a step."""
    step = min(i // per_step, len(path) - 1)
    after = path[min(step + 1, len(path) - 1)]
    return path[step] + (after - path[step]) * smooth((i % per_step) / per_step), step
