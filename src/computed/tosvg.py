"""Turn the frames of a computed scene into one animated picture for the notebooks.

matplotlib only does the maths: after each frame its shapes are read in pixels and matched with
those of the frame before. A shape that lives through many frames becomes one SVG element that
moves by itself (SMIL, no libraries). Below the plots stand the numbered steps of the story. The
base attributes are the finished picture; app.js plays, pauses and steps through it.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache
from html import escape
from textwrap import wrap

import contourpy
import numpy as np
from matplotlib.collections import LineCollection, PathCollection, QuadMesh
from matplotlib.colors import to_hex, to_rgba
from matplotlib.contour import ContourSet
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Circle
from matplotlib.textpath import TextPath, TextToPath
from mpl_toolkits.mplot3d import proj3d

WIDTH, HEIGHT = 720, 392  # as wide as the scenes of src/anim.py
RUN, HOLD = 10.0, 4.0  # seconds of movement, then seconds to look at the finished picture
PANEL_TOP, PANEL_BOTTOM = 8, 286  # the rounded boxes of the plots; the steps stand below
POINT = 0.8 * 100 / 72  # matplotlib sizes are in points; 0.8 suits the small plots
INK, SOFT, GRID, AXIS = "#e6edf3", "#8b9bb0", "#1d293a", "#5f7088"  # as in styles.css
PANEL, DARK, FRAME = "#101a29", "#0b1220", "#2b3a4f"
RAISED = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


@dataclass
class Element:
    kind: str  # "dot", "shape", "text" or "math"
    order: tuple  # painted from low to high
    clip: int | None
    fixed: dict  # attributes that never change
    states: dict = field(default_factory=dict)  # frame -> what may change


# --- numbers -----------------------------------------------------------------------------------


def num(value) -> str:
    return f"{value:.1f}".removesuffix(".0").replace("-0.0", "0")


MATH = FontProperties(math_fontfamily="cm")  # looks like the KaTeX formulas around the picture


@cache
def math_width(formula, size):
    """How wide a formula such as "$x_i$" is, in pixels."""
    return TextToPath().get_text_width_height_descent(formula, MATH.copy(), True)[0] * size / MATH.get_size_in_points()


@cache
def math_path(formula, size):
    """A formula as one path, in twentieths of a pixel and with relative steps, which keeps it short."""
    drawn = TextPath((0, 0), formula, size=size, prop=MATH)
    out, here, start, k = [], np.zeros(2, int), np.zeros(2, int), 0
    points = np.round(drawn.vertices * [20, -20]).astype(int)
    while k < len(points):
        code = drawn.codes[k]
        if code == 79:  # close the outline
            out.append("z")
            here, k = start, k + 1
            continue
        count = {1: 1, 2: 1, 3: 2, 4: 3}[code]
        steps = " ".join(f"{x},{y}" for x, y in points[k : k + count] - here)
        out.append({1: "m", 2: "l", 3: "q", 4: "c"}[code] + steps)
        here, k = points[k + count - 1], k + count
        if code == 1:
            start = here
    return "".join(out)


def corners(points, tolerance):
    """Indexes of the points needed to stay within `tolerance` of the whole line."""
    keep, stack = {0, len(points) - 1}, [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        chord, between = points[b] - points[a], points[a + 1 : b] - points[a]
        length = chord @ chord
        along = np.clip(between @ chord / length, 0, 1) if length else np.zeros(len(between))
        far = np.linalg.norm(between - along[:, None] * chord, axis=1)
        if far.max() > tolerance:
            middle = a + 1 + int(far.argmax())
            keep.add(middle)
            stack += [(a, middle), (middle, b)]
    return sorted(keep)


def keyframes(values, tolerance):
    """Frames between which `values` moves evenly, so that the browser can fill the gaps."""
    keep, stack = {0, len(values) - 1}, [(0, len(values) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        t = (np.arange(a + 1, b) - a)[:, None] / (b - a)
        off = np.abs(values[a + 1 : b] - values[a] - t * (values[b] - values[a])).max(1)
        if off.max() > tolerance:
            middle = a + 1 + int(off.argmax())
            keep.add(middle)
            stack += [(a, middle), (middle, b)]
    return sorted(keep)


class Clock:
    def __init__(self, frames, run=RUN):
        self.frames = frames
        self.total = (frames - 1) * (run + HOLD) / run  # in frames
        self.run = f'dur="{run + HOLD:g}s" repeatCount="indefinite"'

    def times(self, frames):
        return ";".join(f"{f / self.total:.4f}".rstrip("0").rstrip(".") or "0" for f in frames)

    def smooth(self, attribute, values, write, tolerance, tag="animate", more=""):
        values = np.asarray(values, float).reshape(self.frames, -1)
        if np.abs(values - values[-1]).max() <= tolerance:
            return ""
        at = keyframes(values, tolerance)
        texts = [write(values[f]) for f in at]
        return (
            f'<{tag} attributeName="{attribute}" {more}values="{";".join([*texts, texts[-1]])}" '
            f'keyTimes="{self.times(at)};1" {self.run}/>'
        )

    def steps(self, attribute, values):
        at = [0] + [f for f in range(1, self.frames) if values[f] != values[f - 1]]
        if len(at) == 1:
            return ""
        return (
            f'<animate attributeName="{attribute}" calcMode="discrete" '
            f'values="{";".join(values[f] for f in at)}" keyTimes="{self.times(at)}" {self.run}/>'
        )


# --- reading matplotlib ------------------------------------------------------------------------


class Recorder:
    def __init__(self, fig, axes, boxes):
        self.fig, self.axes, self.boxes = fig, axes, boxes
        self.height = round(fig.get_figheight() * 100)
        self.elements: dict[tuple, Element] = {}
        self.before = [defaultdict(list) for _ in axes]  # where the dots were in the last frame
        self.rects = {}

    def frame(self, f):
        if any(ax.name == "3d" for ax in self.axes):
            self.fig.canvas.draw()  # works out the projection
        for k, ax in enumerate(self.axes):
            self.k, self.ax, self.f = k, ax, f
            self.seen, self.dots = Counter(), []
            ax.get_xlim(), ax.get_ylim()  # settles automatic limits
            if ax.name == "3d":
                self.box()
            else:
                ax.apply_aspect()
                self.rects[k] = ax.get_window_extent().extents
                self.scales()
            children = [a for a in ax.get_children() if a.get_visible()]
            for artist in sorted(children, key=lambda a: a.get_zorder()):
                self.read(artist)
            self.place_dots()
            self.legend()
            self.names()

    def add(self, name, kind, z, state, clip=True, **fixed):
        """Record a shape. Its identity is its name plus how many of that name came before it."""
        self.seen[name] += 1
        key = (self.k, *name, self.seen[name])
        order = (self.k, z, self.seen.total())
        clip = self.k if clip and self.ax.name != "3d" else None
        element = self.elements.setdefault(key, Element(kind, order, clip, fixed))
        element.states[self.f], element.order = state, order

    def pixels(self, points, transform):
        points = np.asarray(transform.transform(np.asarray(points, float)))
        return np.c_[points[:, 0], self.height - points[:, 1]]

    def read(self, artist):
        z, alpha = artist.get_zorder(), artist.get_alpha()
        if isinstance(artist, Line2D):
            self.line(artist, z, 1 if alpha is None else alpha)
        elif isinstance(artist, PathCollection):
            self.scatter(artist, z)
        elif isinstance(artist, LineCollection):
            color, width = (
                self.color(artist.get_edgecolors()[0]),
                artist.get_linewidths()[0] * POINT,
            )
            for part in artist.get_segments():
                state = {"d": [self.pixels(part, artist.get_transform())], "stroke": color[0]}
                self.add(("vline", z), "shape", z, state | {"opacity": color[1]}, width=width)
        elif isinstance(artist, QuadMesh):
            self.regions(artist, z)
        elif isinstance(artist, ContourSet):
            self.contours(artist, z)
        elif isinstance(artist, AxesImage):
            self.image(artist, z)
        elif isinstance(artist, Circle):
            x, y = self.pixels([artist.center], self.ax.transData)[0]
            edge = self.pixels(
                [(artist.center[0] + artist.radius, artist.center[1])], self.ax.transData
            )
            fill, opacity = self.color(artist.get_facecolor())
            self.dots.append((("circle",), z, x, y, edge[0, 0] - x, fill, None, 0, opacity, None))
        elif hasattr(artist, "get_text"):
            if artist.get_text() and artist not in (
                self.ax.title,
                self.ax._left_title,
                self.ax._right_title,
            ):
                self.words(artist, z)
        elif artist is self.ax.patch or type(artist).__name__ in ("Spine", "Legend"):
            pass
        elif hasattr(artist, "get_paths"):  # filled between lines, or a surface in 3D
            fill, opacity = self.color(artist.get_facecolor()[0])
            transform = artist.get_transform()
            shapes = [self.pixels(p.vertices, transform) for p in artist.get_paths()]
            state = {"d": [s for s in shapes if len(s) > 2], "fill": fill, "opacity": opacity}
            if state["d"]:
                self.add(("area", z), "shape", z, state, closed=True)
        elif hasattr(artist, "get_path"):  # rectangles and polygons
            fill, opacity = self.color(artist.get_facecolor())
            line, solid = self.color(artist.get_edgecolor())
            width = artist.get_linewidth() * POINT if solid else 0
            if not artist.get_fill():
                fill, opacity = None, 1
            shape = [self.pixels(artist.get_path().vertices, artist.get_transform())]
            state = {"d": shape, "fill": fill, "opacity": opacity}
            if width:
                state["stroke"] = line
            self.add(("patch", z), "shape", z, state, clip=artist.get_clip_on(), closed=True,
                     width=width)  # fmt: skip

    @staticmethod
    def color(value):
        rgba = to_rgba(value)
        return to_hex(rgba[:3]), rgba[3]

    def line(self, line, z, alpha):
        points = self.pixels(line.get_path().vertices, line.get_transform())
        points = points[np.isfinite(points).all(1)]
        color, width = to_hex(line.get_color()), line.get_linewidth() * POINT
        style, marker = line.get_linestyle(), line.get_marker()
        clip = line.get_clip_on()
        if style not in ("None", "", " ") and len(points) > 1:
            dash = "6 5" if style == "--" else None
            state = {"d": [points], "stroke": color, "opacity": alpha}
            name = ("line", z, round(width, 1), dash)
            self.add(name, "shape", z, state, clip, width=width, dash=dash)
        size = line.get_markersize() * POINT
        if marker == "o":
            for x, y in points:
                self.dots.append(
                    (
                        ("point", z, round(width)),
                        z,
                        x,
                        y,
                        size / 2,
                        color,
                        "#ffffff",
                        1,
                        alpha,
                        None,
                    )
                )
        elif marker not in ("None", "", None):
            glyph = MarkerStyle(marker)
            outline = glyph.get_transform().transform_path(glyph.get_path())
            shape = [
                np.c_[p[:, 0], -p[:, 1]] * size for p in outline.to_polygons(closed_only=False)
            ]
            edge = to_hex(line.get_markeredgecolor())
            open_glyph = marker == "+"
            for x, y in points:
                state = {"d": shape, "at": (x, y), "stroke": edge, "opacity": alpha}
                if not open_glyph:
                    state["fill"] = to_hex(line.get_markerfacecolor())
                self.add(("glyph", z, marker), "shape", z, state, clip, closed=not open_glyph,
                         width=line.get_markeredgewidth() * POINT)  # fmt: skip

    def scatter(self, artist, z):
        if self.ax.name == "3d":
            points = np.c_[proj3d.proj_transform(*artist._offsets3d, self.ax.get_proj())[:2]]
        else:
            points = artist.get_offsets()
        points = self.pixels(points, self.ax.transData)
        n = len(points)
        sizes = np.resize(np.sqrt(artist.get_sizes()) / 2 * POINT, n)
        faces, edges = artist.get_facecolors(), artist.get_edgecolors()
        width = float(artist.get_linewidths()[0]) * POINT
        self.seen["scatter", z] += 1
        name = ("scatter", z, self.seen["scatter", z])
        for i, (x, y) in enumerate(points):
            fill, opacity = self.color(faces[i % len(faces)]) if len(faces) else (None, 1)
            edge = self.color(edges[i % len(edges)])[0] if len(edges) else None
            look = (fill, edge, width, opacity, artist.get_gid())
            self.dots.append((name, z, x, y, sizes[i], *look))

    def place_dots(self):
        """Dots that stayed where they were keep their identity, whatever order they come in."""
        now, waiting, used = defaultdict(list), [], set()
        if self.k in self.rects:  # hide dots outside the plot rather than cutting them in half
            x0, y0, x1, y1 = self.rects[self.k] + np.array([-1, -1, 1, 1])
            self.dots = [d for d in self.dots if x0 <= d[2] <= x1 and y0 <= self.height - d[3] <= y1]

        def record(key, dot):
            _, z, x, y, r, fill, edge, width, opacity, glyph = dot
            state = {"at": (x, y), "r": r, "opacity": opacity}
            if fill:
                state["fill"] = fill
            if edge:
                state["stroke"] = edge
            order = (self.k, z, self.seen.total() + len(used))
            kind, fixed = (
                ("text", {"text": glyph, "size": 11}) if glyph else ("dot", {"width": width})
            )
            element = self.elements.setdefault(key, Element(kind, order, None, fixed))
            element.states[self.f], element.order = state, order
            now[self.spot(dot)].append(key)
            used.add(key)

        for dot in self.dots:
            stayed = self.before[self.k][self.spot(dot)]
            if stayed:
                record(stayed.pop(0), dot)
            else:
                waiting.append(dot)
        count = Counter()
        for dot in waiting:
            key = (self.k, *dot[0], count[dot[0]])
            while key in used:
                count[dot[0]] += 1
                key = (self.k, *dot[0], count[dot[0]])
            record(key, dot)
        self.before[self.k] = now

    @staticmethod
    def spot(dot):
        _, z, x, y, _, fill, *_ = dot
        return z, fill is None, round(x, 1), round(y, 1)

    def regions(self, mesh, z):
        edges = mesh.get_coordinates()
        middle = (edges[:-1, :-1] + edges[1:, :-1] + edges[:-1, 1:] + edges[1:, 1:]) / 4
        kinds = np.asarray(mesh.get_array()).reshape(middle.shape[:2]).astype(int)
        grid = self.pixels(middle.reshape(-1, 2), self.ax.transData)
        x, y = grid.reshape(*kinds.shape, 2).transpose(2, 0, 1)
        for k in range(int(mesh.norm.vmin), int(mesh.norm.vmax) + 1):
            inside = (kinds >= k).astype(float)  # each color covers the ones below it
            if inside.any():
                shape = self.filled(x, y, inside, 0.5, 2)
                self.add(("region", k), "shape", z + k / 10,
                         {"d": shape, "fill": to_hex(mesh.cmap(mesh.norm(k))), "opacity": 1},
                         closed=True, flip=True)  # fmt: skip

    @staticmethod
    def filled(x, y, values, low, high):
        made = contourpy.contour_generator(x, y, values, fill_type="OuterOffset").filled(low, high)
        return [
            part[a:b]
            for part, cut in zip(*made, strict=True)
            for a, b in zip(cut[:-1], cut[1:], strict=True)
        ]

    def contours(self, artist, z):
        for i, path in enumerate(artist.get_paths()):
            path = artist.get_transform().transform_path(path)
            shape = [np.c_[p[:, 0], self.height - p[:, 1]] for p in path.to_polygons(closed_only=False)]
            shape = [p for p in shape if len(p) > 1]
            if not shape:
                continue
            state = {"d": shape, "opacity": 1}
            if artist.filled:
                state["fill"] = to_hex(artist.get_facecolors()[i])
                self.add(("level", i), "shape", z, state, closed=True, flip=True)
            else:
                edges, widths = artist.get_edgecolors(), artist.get_linewidths()
                state["stroke"] = to_hex(edges[i % len(edges)])
                width = widths[i % len(widths)] * POINT
                self.add(("contour", state["stroke"]), "shape", z, state, width=width, flip=True)

    def image(self, artist, z):
        colors = artist.to_rgba(artist.get_array())
        rows, columns = colors.shape[:2]
        left, right, bottom, top = artist.get_extent()
        x = np.linspace(left, right, columns + 1)
        y = np.linspace(top, bottom, rows + 1)
        for r in range(rows):
            for c in range(columns):
                box = [(x[c], y[r]), (x[c + 1], y[r]), (x[c + 1], y[r + 1]), (x[c], y[r + 1])]
                state = {"d": [self.pixels(box, self.ax.transData)], "fill": to_hex(colors[r, c])}
                self.add(("cell",), "shape", z, state | {"opacity": 1}, closed=True)

    def box(self):
        """The floor and one upright of a 3D plot."""
        (a, b), (c, d), (e, g) = self.ax.get_xlim(), self.ax.get_ylim(), self.ax.get_zlim()
        lines = [[(a, c, e), (b, c, e), (b, d, e), (a, d, e), (a, c, e)], [(b, d, e), (b, d, g)]]
        for line in lines:
            x, y, _ = proj3d.proj_transform(*np.array(line).T, self.ax.get_proj())
            points = self.pixels(np.c_[x, y], self.ax.transData)
            state = {"d": [points], "stroke": AXIS, "opacity": 1}
            self.add(("box",), "shape", 0, state, width=1.2)
        names = [(self.ax.get_xlabel(), ((a + b) / 2, c, e), 16),
                 (self.ax.get_ylabel(), (b, (c + d) / 2, e), 18),
                 (self.ax.get_zlabel(), (b, d, g), -8)]  # fmt: skip
        for name, at, down in names:
            x, y, _ = proj3d.proj_transform(*at, self.ax.get_proj())
            x, y = self.pixels([(x, y)], self.ax.transData)[0]
            self.text(("axis", name), name, x, y + down, color=SOFT, size=11.5)

    # --- text ---

    def text(self, name, content, x, y, color=INK, size=11, anchor="middle", z=9, alpha=None, **fixed):
        state = {"at": (x, y), "fill": color, "opacity": 1 if alpha is None else alpha}
        self.add(("text", *name), "text", z, state, clip=False, text=content, size=size,
                 anchor=anchor, **fixed)  # fmt: skip

    def words(self, artist, z):
        if hasattr(artist, "xy"):  # an annotation: a point plus an offset in points
            x, y = self.pixels([artist.xy], self.ax.transData)[0]
            dx, dy = artist.get_position()
            x, y = x + dx * POINT, y - dy * POINT
        else:
            x, y = self.pixels([artist.get_position()], artist.get_transform())[0]
        size = artist.get_fontsize() * 1.15
        y += {"center": 0.35 * size, "center_baseline": 0.35 * size, "top": 0.8 * size}.get(
            artist.get_va(), 0
        )  # noqa: E501
        anchor = {"left": "start", "center": "middle", "right": "end"}[artist.get_ha()]
        text, color = artist.get_text(), to_hex(artist.get_color())
        alpha = artist.get_alpha()
        if text.startswith("$") and text.endswith("$"):  # a formula: drawn as a path
            x -= math_width(text, size) * {"start": 0, "middle": 0.5, "end": 1}[anchor]
            state = {"at": (x, y), "fill": color, "opacity": 1 if alpha is None else alpha}
            return self.add(("math", text), "math", max(z, 8), state, clip=False, path=math_path(text, size))
        bold = artist.get_fontweight() == "bold"
        halo = artist.get_bbox_patch() is not None
        self.text((text, color), text, x, y, color, size, anchor, max(z, 8), alpha, bold=bold, halo=halo)

    def scales(self):
        """Grid lines, tick labels and the two axis lines."""
        x0, y0, x1, y1 = self.rects[self.k]
        top, bottom = self.height - y1, self.height - y0
        ax = self.ax
        for axis, spine in [(ax.xaxis, "bottom"), (ax.yaxis, "left")]:
            upright = axis is ax.xaxis
            low, high = sorted(ax.get_xlim() if upright else ax.get_ylim())
            places = [p for p in axis.get_ticklocs() if low - 1e-9 <= p <= high + 1e-9]
            names = axis.get_major_formatter().format_ticks(places)
            lines = axis.get_gridlines()
            turned = bool(axis.get_ticklabels()) and axis.get_ticklabels()[0].get_rotation() == 90
            for place, name in zip(places, names, strict=True):
                x, y = self.pixels([(place, place)], ax.transData)[0]
                if not (x0 - 1 <= x <= x1 + 1 if upright else top - 1 <= y <= bottom + 1):
                    continue
                if lines and lines[0].get_visible():
                    ends = [(x, top), (x, bottom)] if upright else [(x0, y), (x1, y)]
                    state = {"d": [np.array(ends)], "stroke": GRID, "opacity": 1}
                    self.add(("grid", spine, name), "shape", -1, state, width=1)
                name = re.sub(r"\$\\mathdefault\{(.*)\}\$", r"\1", str(name))
                name = re.sub(r"\^\{(.*?)\}", lambda m: m[1].translate(RAISED), name)
                if upright:
                    self.text(("tick", spine, name), name, x, bottom + 14, SOFT, 10)
                elif turned:
                    at = x0 - 8 - 13 * name.count("\n")
                    self.text(("tick", spine, name), name, at, y, SOFT, 10, turn=True)
                else:
                    self.text(("tick", spine, name), name, x0 - 6, y + 3.5, SOFT, 10, "end")
            if ax.spines[spine].get_visible():
                ends = [(x0, bottom), (x1, bottom)] if upright else [(x0, top), (x0, bottom)]
                state = {"d": [np.array(ends)], "stroke": AXIS, "opacity": 1}
                self.add(("spine", spine), "shape", 0.5, state, clip=False, width=1.2)

    def names(self):
        """The title of the panel and what its axes show."""
        ax, (left, _, right, _) = self.ax, self.boxes[self.k]
        title = ax.get_title(loc="left") or ax.get_title()
        self.text(("title", title), title, (left + right) / 2, PANEL_TOP + 20, size=12.5, bold=True)
        if ax.name == "3d":
            return
        x0, y0, x1, y1 = self.rects[self.k]
        if name := ax.get_xlabel():
            self.text(("xlabel", name), name, (x0 + x1) / 2, self.height - y0 + 30, SOFT)
        if name := ax.get_ylabel():
            at = self.height - (y0 + y1) / 2
            self.text(("ylabel", name), name, min(left + 11, x0 - 20), at, SOFT, turn=True)

    def legend(self):
        legend = self.ax.get_legend()
        if not legend:
            return
        x0, _, x1, y1 = self.rects[self.k]
        entries = [
            (t.get_text(), h)
            for t, h in zip(legend.get_texts(), legend.legend_handles, strict=True)
        ]
        across = legend._ncols > 1
        widths = [26 + 5.7 * len(name) for name, _ in entries]
        right, low = legend._loc in (1, 4), legend._loc in (3, 4)
        whole = sum(widths) if across else max(widths)
        x = x1 - whole - 4 if right else x0 + 10
        y = self.height - y1 + 14
        if low:
            y = self.height - self.rects[self.k][1] - 12 - 17 * (len(entries) - 1)
        for i, (name, handle) in enumerate(entries):
            color = handle.get_color() if isinstance(handle, Line2D) else handle.get_facecolor()
            state = {"d": [np.array([(x, y - 4), (x + 16, y - 4)])], "stroke": to_hex(color)}
            self.add(("key", i), "shape", 9, state | {"opacity": 1}, clip=False, width=3.5)
            self.text(("legend", i, name), name, x + 21, y, SOFT, 11, "start", halo=True)
            x, y = (x + widths[i], y) if across else (x, y + 17)


# --- writing SVG -------------------------------------------------------------------------------


def path(shape, closed):
    return "".join("M" + " ".join(f"{num(x)},{num(y)}" for x, y in p) + "Z" * closed for p in shape)


def thin(shape, closed):
    parts = [p[corners(p, 0.3)] for p in shape]
    return [p for p in parts if len(p) > (2 if closed else 1)] or shape[:1]


def shape_of(states, frames, clock, fixed):
    """The geometry of a shape: as (first path, its animation), or as one path per picture."""
    closed = fixed.get("closed", False)
    written = {f: path(states[f]["d"], closed) for f in states}
    if len(set(written.values())) == 1:
        return [(None, path(thin(states[frames[-1]]["d"], closed), closed), "", "")]

    changes = [f for a, f in zip(frames, frames[1:], strict=False) if written[a] != written[f]]
    pictures = []  # one still path for each run of equal frames
    for f in frames:
        if pictures and written[f] == written[pictures[-1][0][-1]]:
            pictures[-1][0].append(f)
        else:
            pictures.append(([f], states[f]["d"]))
    flip = [(set(run), path(thin(d, closed), closed), "", "") for run, d in pictures]

    if any(len(states[f]["d"]) != 1 for f in frames) or fixed.get("flip"):
        return flip
    lines = [states[f]["d"][0] for f in frames]
    longest = max(lines, key=len)
    if not closed and not fixed.get("dash") and len(longest) > 2:
        if all(np.abs(p - longest[: len(p)]).max() < 0.05 for p in lines):  # a line that grows
            steps = np.r_[0, np.cumsum(np.linalg.norm(np.diff(longest, axis=0), axis=1))]
            hidden = dict(zip(frames, [steps[-1] - steps[len(p) - 1] for p in lines], strict=True))
            full = path(thin([longest], False), False)
            total = steps[-1] + 1
            grow = clock.smooth(
                "stroke-dashoffset", fill_gaps(hidden, clock.frames), lambda v: num(v[0]), 0.4
            )  # noqa: E501
            return [(None, full, grow, f' stroke-dasharray="{num(total)}"')]
    if closed and len({len(p) for p in lines}) > 1:
        return flip
    padded = np.array([np.vstack([p, np.repeat(p[-1:], len(longest) - len(p), 0)]) for p in lines])
    needed = sorted({i for p in padded[:: max(1, len(padded) // 30)] for i in corners(p, 0.3)})
    padded = padded[:, needed]
    whole = fill_gaps(dict(zip(frames, padded, strict=True)), clock.frames)
    move = clock.smooth("d", whole, lambda v: path([v.reshape(-1, 2)], closed), 0.35)
    if len(changes) < len(frames) / 2 and sum(len(p[1]) + 200 for p in flip) < len(move):
        return flip
    return [(None, path([padded[-1]], closed), move, "")]


def fill_gaps(values, frames):
    """Values for every frame; where the shape is absent it waits at its last (or first) place."""
    known = sorted(values)
    held = [values[max((k for k in known if k <= f), default=known[0])] for f in range(frames)]
    return np.array(held, float).reshape(frames, -1)


def rgb(color):
    return [int(color[i : i + 2], 16) for i in (1, 3, 5)]


def write_color(value):
    return "#" + "".join(f"{round(v):02x}" for v in value)


def write_element(e: Element, clock: Clock) -> str:
    frames = sorted(e.states)
    last = e.states[frames[-1]]
    attributes, moves = [], []
    for name in ("fill", "stroke"):
        values = {f: rgb(e.states[f][name]) for f in frames if e.states[f].get(name)}
        if values:
            attributes.append(f'{name}="{last.get(name) or write_color(values[max(values)])}"')
            moves.append(clock.smooth(name, fill_gaps(values, clock.frames), write_color, 1.5))
        elif name == "fill":
            attributes.append('fill="none"')
    if e.fixed.get("width") and "stroke" in last:
        attributes.append(f'stroke-width="{num(e.fixed["width"])}"')
    if e.fixed.get("dash"):
        attributes.append(f'stroke-dasharray="{e.fixed["dash"]}"')
    opacity = fill_gaps({f: [e.states[f]["opacity"]] for f in frames}, clock.frames)
    if opacity[-1, 0] < 1:
        attributes.append(f'opacity="{opacity[-1, 0]:.2g}"')
    moves.append(clock.smooth("opacity", opacity, lambda v: f"{v[0]:.2g}", 0.02))
    if "at" in last:
        at = fill_gaps({f: e.states[f]["at"] for f in frames}, clock.frames)
        turn = " rotate(-90)" if e.fixed.get("turn") else ""
        attributes.append(f'transform="translate({num(at[-1, 0])} {num(at[-1, 1])}){turn}"')
        if not turn:
            moves.append(clock.smooth("transform", at, lambda v: f"{num(v[0])} {num(v[1])}", 0.35,
                                      "animateTransform", 'type="translate" '))  # fmt: skip

    def shown(when):
        if len(when) == clock.frames:
            return "", ""
        values = ["visible" if f in when else "hidden" for f in range(clock.frames)]
        still = "" if values[-1] == "visible" else ' visibility="hidden"'
        return still, clock.steps("visibility", values)

    head, tail = " ".join(attributes), "".join(moves)
    if e.kind == "dot":
        size = fill_gaps({f: [e.states[f]["r"]] for f in frames}, clock.frames)
        still, blink = shown(set(frames))
        tail += clock.smooth("r", size, lambda v: num(v[0]), 0.15) + blink
        return f'<circle r="{num(size[-1, 0])}" {head}{still}' + (
            f">{tail}</circle>" if tail else "/>"
        )
    if e.kind == "math":
        still, blink = shown(set(frames))
        return f'<g {head}{still}>{tail}{blink}<path transform="scale(.05)" d="{e.fixed["path"]}"/></g>'
    if e.kind == "text":
        still, blink = shown(set(frames))
        head += f' font-size="{num(e.fixed["size"])}"{still}'
        head += f' text-anchor="{e.fixed.get("anchor", "middle")}"'
        if e.fixed.get("bold"):
            head += ' font-weight="700"'
        if e.fixed.get("halo"):
            head += f' stroke="{PANEL}" stroke-width="4" paint-order="stroke"'
        rows = e.fixed["text"].split("\n")
        body = escape(rows[0], quote=False)
        if len(rows) > 1:
            body = "".join(
                f'<tspan x="0" dy="{13 * (i > 0)}">{escape(r)}</tspan>' for i, r in enumerate(rows)
            )  # noqa: E501
        return f"<text {head}>{body}{tail}{blink}</text>"
    out = []
    for when, d, move, more in shape_of(e.states, frames, clock, e.fixed):
        still, blink = shown(when or set(frames))
        inner = tail + move + blink
        rule = ' fill-rule="evenodd"' if e.fixed.get("flip") else ""
        out.append(
            f'<path d="{d}" {head}{more}{rule}{still}' + (f">{inner}</path>" if inner else "/>")
        )
    return "\n".join(out)


def story(steps, clock) -> str:
    """The numbered steps below the plots. The frame of the active one lights up."""
    out, top, gap = [], PANEL_BOTTOM + 10, 8
    width = (WIDTH - 16 - gap * (len(steps) - 1)) / len(steps)
    begin = 0.0
    for i, (title, why, *end) in enumerate(steps):
        stop = end[0] if end else (i + 1) / len(steps)
        x, kind = 8 + i * (width + gap), (1, 4, 6, 2)[i]
        lines = wrap(why, int((width - 24) / 6.2))
        if len(lines) > 3 or len(title) * 7.2 > width - 44:
            raise ValueError(f"step {i + 1} is too long: {title}")
        at = [t * (clock.frames - 1) / clock.total for t in (begin, stop)]
        times = [0, *at] if i else [0, at[1]]
        values = ["0", "1", "0"] if i else ["1", "0"]
        if i == len(steps) - 1:  # the last step stays lit until the picture starts again
            times, values = times[:-1], values[:-1]
        light = (
            f'<animate attributeName="opacity" calcMode="discrete" values="{";".join(values)}" '
            f'keyTimes="{";".join(f"{t:.4f}" for t in times)}" {clock.run}/>'
        )
        box = f'x="{num(x)}" y="{top}" width="{num(width)}" height="86" rx="10"'
        out += [
            f'<rect class="k{kind} dash" {box}/>',
            f'<rect class="k{kind} now" {box} opacity="0">{light}</rect>',
            f'<circle class="k{kind}" cx="{num(x + 19)}" cy="{top + 18}" r="10"/>',
            f'<text class="t" x="{num(x + 19)}" y="{top + 22}" font-size="11.5" font-weight="800" '
            f'text-anchor="middle">{i + 1}</text>',
            f'<text class="t" x="{num(x + 35)}" y="{top + 22.5}" font-size="13" '
            f'font-weight="700">{escape(title)}</text>',
        ]
        out += [
            f'<text class="tm" x="{num(x + 12)}" y="{top + 43 + 15 * k}" font-size="12">'
            f"{escape(line, quote=False)}</text>"
            for k, line in enumerate(lines)
        ]
        begin = stop
    return "\n".join(out)


def write(recorder: Recorder, name: str, frames: int, steps: list, run: float = RUN) -> str:
    """What belongs inside the <svg> of the figure."""
    clock = Clock(frames, run)
    out = ['<g stroke-linejoin="round" stroke-linecap="round">', "<defs>"]
    for k, (x0, y0, x1, y1) in recorder.rects.items():
        size = f'width="{num(x1 - x0)}" height="{num(y1 - y0)}"'
        out.append(
            f'<clipPath id="{name}-{k}"><rect x="{num(x0)}" y="{num(recorder.height - y1)}" {size}/></clipPath>'
        )
    out.append("</defs>")
    for left, top, right, bottom in recorder.boxes:
        size = f'width="{num(right - left)}" height="{bottom - top}" rx="12"'
        out.append(f'<rect x="{num(left)}" y="{top}" {size} fill="{PANEL}" stroke="{FRAME}"/>')
    open_clip = None
    for e in sorted(recorder.elements.values(), key=lambda e: e.order):
        if e.clip != open_clip:
            out.append("</g>" if open_clip is not None else "")
            out.append(f'<g clip-path="url(#{name}-{e.clip})">' if e.clip is not None else "")
            open_clip = e.clip
        out.append(write_element(e, clock))
    told = story(steps, clock) if recorder.height == HEIGHT else ""  # a tall picture tells its steps itself
    out += ["</g>" if open_clip is not None else "", told, "</g>"]
    return "\n".join(line for line in out if line)
