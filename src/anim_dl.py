"""Scenes of the deep learning notebook: places the computed ones (src/computed/dl/) and holds the hand-built ones."""
from math import cos, pi, sin

from anim import MID, XS, Scene, _chip, _story, _t
from plots import placer
from svg import _box

plot = placer("dl")
BG = "#0b1220"


def _cells(x, y, rows, size, kind, font=12, gap=3):
    """A block of numbers. kind: one kind for all, or a function of (row, column)."""
    pick = kind if callable(kind) else lambda r, c: kind
    return "".join(_box(x + c * size, y + r * size, size - gap, size - gap, pick(r, c), v, font, rx=4)
                   for r, row in enumerate(rows) for c, v in enumerate(row))


def _halo(x, y, w, h=22):
    return f'<rect x="{x - w / 2:.0f}" y="{y - h / 2:.0f}" width="{w}" height="{h}" rx="8" fill="{BG}"/>'


def neuron():
    """Chapter 1: three inputs become one number."""
    s = Scene(4)
    ys, H = s.rows([74, 118, 74, 74], 36)
    xs, ws, ps = ["x₁ = 2", "x₂ = 1", "x₃ = 3"], ["0.5", "−1", "2"], ["1", "−1", "6"]
    y = ys[0][0]
    s.panel(0, *ys[0], 7, "Numbers come in", "The facts about one example,\nwritten as numbers.")
    for i, (x, t) in enumerate(zip(XS, xs)):
        s.add(_chip(x, y + 19, t, i + 1))
        s.wire(x, y + 76, ys[1][0] - 2, i + 1)

    y = ys[1][0]
    s.panel(1, *ys[1], 4, "Multiply by the weights", "Each input has its own weight.\nIt says how much this input\ncounts, and in which direction.\nA minus sign counts against.")
    for i, (x, t, w, p) in enumerate(zip(XS, xs, ws, ps)):
        s.add(_chip(x, y + 14, f"× {w}", 4, 92, 32), s.appear(_chip(x, y + 68, f"{t[-1]} × {w} = {p}", i + 1, 138, 34, 14), 1, .4 + i * .5))
        s.wire(x, y + 120, ys[2][0] - 2, i + 1)

    y = ys[2][0]
    s.panel(2, *ys[2], 3, "Add everything up", "The bias b is a fixed extra:\nit moves the result up or\ndown, whatever comes in.")
    s.add(s.appear(_t(MID, y + 38, "1  +  (−1)  +  6  +  b     with b = −2", 16, "middle"), 2, .3, 0))
    s.wire(MID, y + 76, ys[3][0] - 2)

    y = ys[3][0]
    s.panel(3, *ys[3], 6, "One number comes out", "That is all a neuron does.\nLearning means finding good\nweights and a good bias.")
    s.add(s.appear(_chip(MID, y + 19, "4", 6, 110, size=18), 3, .4))
    return s.fig(H, "One neuron at work on one example. The weights 0.5, −1 and 2 and the bias −2 were learned earlier")


def _gear(s, cx, cy, r, k, turn, step, delay, label):
    """A toothed wheel with a pointer that turns by `turn` degrees."""
    teeth = max(10, round(r * .42))
    pts = []
    for i in range(teeth):
        for a, q in ((-.30, r), (-.18, r + 6), (.18, r + 6), (.30, r)):
            t = 2 * pi * (i + a) / teeth - pi / 2
            pts.append(f"{cx + q * cos(t):.1f},{cy + q * sin(t):.1f}")
    body = f'<path class="k{k}" d="M{" L".join(pts)} Z"/><path class="v{k}" style="stroke-width:4" d="M{cx},{cy} V{cy - r + 5}"/>'
    a, b = (f"transform-origin:{cx}px {cy}px;transform:rotate({v}deg)" for v in (0, turn))
    t0 = step * s.step + delay
    s.add(s.animate(body, [(0, a), (t0, a), (t0 + 1.6, b), (s.total - .4, b), (s.total, a)]).replace(
        "<g ", f'<g transform="rotate({turn} {cx} {cy})" ', 1),
        f'<circle class="k{k}" cx="{cx}" cy="{cy}" r="4"/>', _t(cx, cy + r + 22, label, 15, "middle"))


def chain_rule():
    """Chapter 5: gears. Slopes multiply along a path and add up where paths meet."""
    s = Scene(4, 6.0)
    _story(s, ["Three machines in a row. Each has its own slope: how far its\noutput moves when its input moves by 1.",
               "Nudge x by 0.1. The nudge travels to the right, and each machine\nmultiplies it by its own slope.",
               "So the slope of the whole row is the product of the single\nslopes. This is the chain rule.",
               "x also reaches L on a second way. The nudge takes both ways,\nand where they meet the two effects add up."])
    xs, y = [76, 272, 468, 648], 150
    for i, (x, r, n, turn) in enumerate(zip(xs, (30, 38, 46, 34), "xabL", (12, 36, 72, 36))):
        _gear(s, x, y, r, (7, 1, 2, 5)[i], turn, 1, .4 + i * .9, n)
    for i, (rule, slope) in enumerate((("a = 3 · x", 3), ("b = 2 · a", 2), ("L = 0.5 · b", .5))):
        mx = (xs[i] + xs[i + 1]) / 2 + (0, 0, 6)[i]
        s.add(f'<path class="ln" d="M{xs[i] + (40, 48, 56)[i]},{y} H{xs[i + 1] - (48, 56, 44)[i]}" marker-end="url(#{s.uid})"/>',
              _t(mx, y - 34, rule, 13, "middle"), _t(mx, y - 16, f"slope {slope:g}", 12.5, "middle", "tw"))
    for i, t in enumerate(("+0.1", "+0.3", "+0.6", "+0.3")):
        s.add(s.appear(_t(xs[i], y + (52, 60, 68, 56)[i] + 24, t, 15, "middle", "tw"), 1, .8 + i * .9, 0))
    s.add(s.appear(_box(150, 262, 420, 40, 4, "slope of L for x  =  3 · 2 · 0.5  =  3", 15.5), 2, .4),
          s.draw(f"M76,{y - 44} C120,56 560,56 640,{y - 48}", 3, 3, .4, 1.4, 3, True),
          s.appear(_halo(360, 72, 236) + _t(360, 72, "second way: slope 4", 13, "middle", "tw"), 3, 1.4, 0),
          s.appear(_box(150, 314, 420, 40, 6, "both ways together: 3 + 4 = 7", 15.5), 3, 2.6))
    return s.fig(366, "The two rules behind backpropagation: multiply along a path, add where paths meet. "
                      "The gears turn as far as the values move")


NET = {"x₁": (90, 130), "x₂": (90, 262), "h₁": (300, 130), "h₂": (300, 262), "ŷ": (500, 196), "L": (640, 196)}


def forward_backward():
    """Chapter 5: values run right and are kept, slopes run back and use them."""
    s = Scene(5, 6.0)
    _story(s, ["Forward: each hidden neuron computes weights × inputs + bias,\nthen ReLU. The results 1 and 0.5 are kept for later.",
               "Forward: the last neuron gives the answer 2. The truth is 3, so\nthe loss is ½ · (2 − 3)² = 0.5.",
               "Backward: how does L change when the answer moves by 1?\nδ = answer − truth = −1. Negative: a higher answer would help.",
               "Backward: δ goes back through the same weights. h₁ gets −1 · 1,\nand h₂ gets −1 · 2.",
               "The slope of any weight = what came in (kept from the way\nforward) × the δ that came back at its end."])
    links = [("x₁", "h₁", "0.5", .5, 1), ("x₂", "h₁", "0.25", .27, 1), ("x₁", "h₂", "1", .27, 1), ("x₂", "h₂", "−0.25", .5, 1), ("h₁", "ŷ", "1", .5, 2), ("h₂", "ŷ", "2", .5, 2)]
    at = lambda a, b, t: (NET[a][0] + t * (NET[b][0] - NET[a][0]), NET[a][1] + t * (NET[b][1] - NET[a][1]))
    for a, b, w, t, k in links:
        (x0, y0), (x1, y1) = at(a, b, .11), at(a, b, .88)
        s.add(f'<path class="ln" d="M{x0:.0f},{y0:.0f} L{x1:.0f},{y1:.0f}"/>')
        s.add(s.draw(f"M{x0:.0f},{y0:.0f} L{x1:.0f},{y1:.0f}", 0 if k == 1 else 1, k, .3, .9))
    for i, (a, b) in enumerate((("h₁", "ŷ"), ("h₂", "ŷ"))):
        (x0, y0), (x1, y1) = at(a, b, .11), at(a, b, .88)
        s.add(s.during(f'<path class="v5" style="stroke-width:4" d="M{x1:.0f},{y1:.0f} L{x0:.0f},{y0:.0f}" marker-end="url(#{s.uid})"/>', 3, 3, .3 + i * .5))
    s.add('<path class="ln" d="M526,196 H610"/>', s.draw("M526,196 H610", 1, 2, 1.6, .5),
          s.during(f'<path class="v5" style="stroke-width:4" d="M612,196 H530" marker-end="url(#{s.uid})"/>', 2, 2, .3))
    for a, b, w, t, k in links:
        x, y = at(a, b, t)
        s.add(_halo(x, y - (0 if t != .5 or k == 2 else 0), 46, 20) + _t(x, y + 1, w, 13, "middle"))
    for n, (x, y) in NET.items():
        k = {"x": 7, "h": 1, "ŷ": 2, "L": 5}[n[0]]
        s.add(f'<circle class="k{k}" cx="{x}" cy="{y}" r="25"/>', _t(x, y - 38, n if n != "L" else "loss L", 14, "middle", "tm"))
    s.add(_t(90, 131, "1", 16, "middle"), _t(90, 263, "2", 16, "middle"))
    for n, v, st, d in (("h₁", "1", 0, 1.4), ("h₂", "0.5", 0, 1.8), ("ŷ", "2", 1, 1.2), ("L", "0.5", 1, 2.4)):
        s.add(s.appear(_t(*NET[n], v, 16, "middle"), st, d, 0))
    for n, v, st, d, dy in (("ŷ", "δ = −1", 2, 1, 42), ("h₁", "δ₁ = −1", 3, 1.4, 42), ("h₂", "δ₂ = −2", 3, 2, 42)):
        x, y = NET[n]
        s.add(s.appear(_t(x, y + dy, v, 14, "middle", "tw"), st, d, 0))
    s.add(s.appear(_box(60, 330, 292, 38, 4, "slope of w₂₂ = x₂ · δ₂ = 2 · (−2) = −4", 13.5), 4, .4),
          s.appear(_box(368, 330, 292, 38, 4, "slope of v₂ = h₂ · δ = 0.5 · (−1) = −0.5", 13.5), 4, 1.6))
    return s.fig(382, "One example, x = (1, 2) with the answer 3, goes forward and back. Numbers on the lines are weights; all biases are 0. "
                      "w₂₂ = −0.25 leads from x₂ to h₂, and v₂ = 2 from h₂ to the answer")


def norm_axes():
    """Chapter 10: which numbers are averaged together."""
    s = Scene(4, 6.0)
    _story(s, ["Four examples with six features each: the output of one layer.\nWhich numbers share a mean?",
               "Batch norm: one mean per COLUMN, over all examples. The result\nof an example depends on who else is in the batch.",
               "Layer norm: one mean per ROW, over all features of one example.\nThe other examples don't matter.",
               "RMS norm: also per row, but it only divides by the typical size\nand doesn't subtract a mean. Cheaper, and just as good in practice."])
    vals = [[2, 5, 1, 0, 3, 1], [4, 1, 3, 2, 6, 2], [6, 3, 1, 4, 0, 4], [8, 7, 3, 2, 3, 1]]
    x0, y0, c = 128, 92, 44
    s.add(_cells(x0, y0, vals, c, 7, 15), _t(x0 + 130, y0 - 14, "features →", 12.5, "middle", "tm"))
    for r in range(4):
        s.add(_t(x0 - 10, y0 + r * c + 21, f"example {r + 1}", 12.5, "end", "tm"))
    lit = lambda f, k: "".join(_box(x0 + q * c, y0 + r * c, c - 3, c - 3, k, vals[r][q], 15, rx=4) for r in range(4) for q in range(6) if f(r, q))
    s.add(s.during(lit(lambda r, q: q == 0, 1), 1, 1, .3), s.during(lit(lambda r, q: r == 0, 3), 2, 2, .3), s.during(lit(lambda r, q: r == 0, 6), 3, 3, .3))
    note = lambda st, k, title, lines, d: s.add(s.during(_box(430, 92, 276, 172, k, "", rx=12) + _t(446, 114, title, 14.5)
                                                       + "".join(_t(446, 142 + i * 22, ln, 13, weight="500") for i, ln in enumerate(lines)), st, st, d))
    note(1, 1, "Batch norm, column 1", ["2, 4, 6, 8  →  mean 5, spread 2.24", "(2 − 5) / 2.24 = −1.34", "", "needs a large enough batch", "used in: networks for images"], .8)
    note(2, 3, "Layer norm, row 1", ["2, 5, 1, 0, 3, 1  →  mean 2, spread 1.63", "(2 − 2) / 1.63 = 0", "", "works with one single example", "used in: BERT, GPT-2"], .8)
    note(3, 6, "RMS norm, row 1", ["√(mean of the squares) = 2.58", "2 / 2.58 = 0.77", "", "no mean, no extra shift", "used in: Llama, Qwen, Mistral"], .8)
    return s.fig(286, "The same block of numbers, normalized in three ways. The colored numbers are averaged together")


def residual_block():
    """Chapter 11: around the block and added again."""
    s = Scene(4, 6.0)
    _story(s, ["The input x arrives and takes two ways at once: one through the\nlayers, one around them.",
               "The layers don't have to rebuild x. They only compute a change F(x).",
               "At the plus sign both ways meet: output = x + F(x). If the layers\nhave nothing to say, F(x) = 0 and x simply passes.",
               "On the way back the slope also takes both ways. The one around\nthe block arrives unchanged, however small the other one is."])
    y = 180
    s.add(_box(20, y - 22, 96, 44, 7, "x = 2.0", 15), _box(196, y - 26, 110, 52, 1, "layer, ReLU", 13.5), _box(346, y - 26, 110, 52, 1, "layer", 13.5),
          f'<circle class="k4" cx="546" cy="{y}" r="22"/>', _t(546, y + 1, "+", 22, "middle"))
    for d in (f"M116,{y} H192", f"M306,{y} H342", f"M456,{y} H520", f"M568,{y} H606"):
        s.add(f'<path class="ln" d="{d}" marker-end="url(#{s.uid})"/>')
    s.add(f'<path class="ln" fill="none" d="M150,{y} V96 H546 V{y - 26}" marker-end="url(#{s.uid})"/>')
    s.add(s.draw(f"M150,{y} V96 H546 V{y - 26}", 0, 6, .6, 2.2, 4),
          s.draw(f"M116,{y} H192", 0, 1, .3, .6, 4),
          _halo(350, 96, 190) + _t(350, 97, "shortcut: x = 2.0, unchanged", 13, "middle"),
          s.appear(_box(420, y + 40, 132, 32, 1, "F(x) = 0.1", 14), 1, .8),
          s.appear(_box(610, y - 22, 96, 44, 6, "2.1", 17), 2, .6),
          s.draw(f"M456,{y} H520", 1, 1, 1.6, .6, 4), s.draw(f"M568,{y} H606", 2, 6, .3, .6, 4))
    s.add(s.appear(_box(20, 272, 330, 40, 5, "through the layers: slope F′(x), maybe 0.01", 13.5), 3, .4),
          s.appear(_box(366, 272, 340, 40, 6, "around: slope 1.  Together: 1 + 0.01", 13.5), 3, 1.6))
    return s.fig(324, "A residual block. The network learns changes, and slopes have a road without obstacles")


def stride_padding():
    """Chapter 15: three settings of the sliding window."""
    s = Scene(4, 6.0)
    _story(s, ["The input has 5 × 5 pixels, the window 3 × 3. It fits in three\npositions per row, so the output is only 3 × 3.",
               "Padding 1: a border of zeros around the input. Now the window\nfits five times, and the output keeps the size 5 × 5.",
               "Stride 2: the window jumps two pixels at a time. The output is\nabout half as wide: 3 × 3.",
               "One formula for all of them. Rounding down matters when the\nwindow doesn't fit an exact number of times."])
    c, y0 = 22, 104
    cases = [(20, 0, 1, 3, "stride 1, padding 0"), (262, 1, 1, 5, "stride 1, padding 1"), (504, 1, 2, 3, "stride 2, padding 1")]
    for st, (x, pad, stride, out, name) in enumerate(cases):
        n = 5 + 2 * pad
        off = (7 - n) / 2 * c
        px, py = x + off + 12, y0 + off
        s.add(_t(x + 90, 82, name, 13.5, "middle"),
              _cells(px, py, [[""] * n for _ in range(n)], c, lambda r, q: 0 if pad and (r in (0, n - 1) or q in (0, n - 1)) else 1, 10, 2))
        ox, oy = x + 90 - out * c / 2, 286
        s.add(_cells(ox, oy, [[""] * out for _ in range(out)], c, 0, 10, 2))
        t0, stops = st * s.step + .5, [(a * stride, b * stride) for a in range(out) for b in range(out)]
        each = (s.step - 1.2) / len(stops)
        win = f'<rect class="v4" fill="none" x="{px - 1:.0f}" y="{py - 1:.0f}" width="{3 * c}" height="{3 * c}" rx="4"/>'
        frames, last = [(0, "transform:none")], (0, 0)
        for i, (a, b) in enumerate(stops):
            t = t0 + i * each
            frames += [(t, f"transform:translate({last[1] * c}px,{last[0] * c}px)"), (t + each * .4, f"transform:translate({b * c}px,{a * c}px)")]
            last = (a, b)
            s.add(s.appear(_box(ox + (i % out) * c, oy + (i // out) * c, c - 2, c - 2, 4, "", rx=4), st, .5 + i * each, 0))
        end = f"transform:translate({last[1] * c}px,{last[0] * c}px)"
        s.add(s.animate(win, frames + [(s.total - .4, end), (s.total, "transform:none")]))
        s.add(_t(x + 90, 410, f"output {out} × {out}", 13, "middle", "tw"))
    s.add(s.appear(_box(110, 430, 500, 40, 6, "output = (input + 2 · padding − window) / stride, rounded down, + 1", 13.5), 3, .4),
          s.appear(_t(360, 488, "here:  (5 + 0 − 3) / 1 + 1 = 3,   (5 + 2 − 3) / 1 + 1 = 5,   (5 + 2 − 3) / 2 + 1 = 3", 13, "middle"), 3, 1.4, 0))
    return s.fig(504, "The same window with three settings. Empty cells around the input are the zeros of the padding")


def receptive_field():
    """Chapter 16: one output pixel traced back."""
    s = Scene(4, 6.0)
    _story(s, ["One pixel in the third layer. Which part of the image can it\nknow anything about?",
               "Each layer has a window of 3. So the pixel saw three pixels of\nthe layer below.",
               "Those three saw five in the layer before. Every layer of\nwindow 3 adds two pixels.",
               "In the image it covers 7 pixels in a row, 7 × 7 in two\ndimensions. Everything else is invisible to it."])
    c, n = 44, 13
    x0 = 118
    rows = [("layer 3", 88, 1, 0), ("layer 2", 158, 3, 1), ("layer 1", 228, 5, 2), ("image", 298, 7, 3)]
    for name, y, seen, st in rows:
        s.add(_t(x0 - 12, y + 18, name, 13.5, "end", "tm"), _cells(x0, y, [[""] * n], c, 0, 10, 4))
        a = (n - seen) // 2
        s.add(s.appear("".join(_box(x0 + (a + i) * c, y, c - 4, c - 4, 4 if st < 3 else 6, "", rx=4) for i in range(seen)), st, .4 if st else .2, 0))
        if st:
            up = rows[st - 1]
            b = (n - up[2]) // 2
            l, r = x0 + b * c, x0 + (b + up[2]) * c - 4
            s.add(s.draw(f"M{l},{up[1] + 42} L{x0 + a * c},{y - 3}", st, 4, .1, .5, 2), s.draw(f"M{r},{up[1] + 42} L{x0 + (a + seen) * c - 4},{y - 3}", st, 4, .1, .5, 2))
        s.add(s.appear(_t(x0 + n * c - 8, y - 12, f"sees {seen}" if st else "1 pixel", 12.5, "end", "tw"), st, .8, 0))
    return s.fig(352, "The receptive field after three layers with a window of 3, drawn in one dimension")


def embedding_lookup():
    """Chapter 18: one-hot times matrix is one row of the matrix."""
    s = Scene(4, 6.0)
    _story(s, ["Every word of the vocabulary has a number. \"cat\" is word 2\nof 5.",
               "As a one-hot vector: five numbers, all 0 except a single 1 at\nplace 2.",
               "Multiply it by the table of weights. The zeros delete every row,\nand the 1 keeps row 2.",
               "So the product is just row 2. Real libraries skip the\nmultiplication and read the row directly."])
    words = ["the", "cat", "dog", "sat", "ran"]
    table = [["0.1", "0.0", "−0.2"], ["0.9", "−0.4", "0.7"], ["0.8", "−0.5", "0.6"], ["−0.3", "0.7", "0.1"], ["−0.2", "0.8", "0.0"]]
    c, y0 = 38, 104
    for i, w in enumerate(words):
        s.add(_t(66, y0 + i * c + 18, f"{i + 1}  {w}", 14, "start", "t" if i == 1 else "tm"))
    s.add(s.appear(_box(56, y0 + c - 2, 76, c, 4, "", rx=8), 0, .4, 0))
    s.add(s.appear("".join(_box(184, y0 + i * c, c - 4, c - 4, 4 if i == 1 else 7, "1" if i == 1 else "0", 15, rx=5) for i in range(5)) + _t(201, y0 - 16, "one-hot", 12.5, "middle", "tm"), 1, .3),
          s.appear(_t(254, y0 + 2.5 * c - 2, "×", 22, "middle"), 2, .2, 0),
          _t(290 + 1.5 * 58, y0 - 16, "embedding table (learned)", 12.5, "middle", "tm"))
    for r, row in enumerate(table):
        cell = "".join(_box(290 + q * 58, y0 + r * c, 54, c - 4, 7, v, 13.5, rx=5) for q, v in enumerate(row))
        s.add(cell)
    s.add(s.appear("".join(_box(290 + q * 58, y0 + c, 54, c - 4, 6, v, 13.5, rx=5) for q, v in enumerate(table[1])), 2, .8, 0),
          s.appear(_t(490, y0 + 2.5 * c - 2, "=", 22, "middle"), 3, .1, 0),
          s.appear("".join(_box(520 + q * 58, y0 + 2 * c, 54, c - 4, 6, v, 13.5, rx=5) for q, v in enumerate(table[1])) + _t(520 + 1.5 * 58, y0 + 2 * c - 16, "vector of \"cat\"", 12.5, "middle", "tm"), 3, .3))
    return s.fig(310, "An embedding is a row of a table. The numbers are examples; note that \"cat\" and \"dog\" are similar")


def lstm_gates():
    """Chapter 19: the cell state as a conveyor belt with three valves."""
    s = Scene(5, 6.0)
    _story(s, ["The memory rides on a belt: the cell state. By default it just\nkeeps moving, unchanged.",
               "Forget gate: a number from 0 to 1 decides how much of the old\nmemory stays. Here 90%.",
               "Input gate: how much of the new idea is written to the belt.\nHere 50% of the idea 0.8.",
               "The belt only ever sees one multiplication and one addition.\nThat is why slopes survive on it for many steps.",
               "Output gate: how much of the memory is shown right now. The\nrest stays on the belt, hidden."])
    y = 140
    s.add(f'<path class="ln" style="stroke-width:14;opacity:.25" d="M96,{y} H630"/>', f'<path class="flow v2" style="stroke-width:3" d="M100,{y} H620" marker-end="url(#{s.uid})"/>',
          _box(14, y - 22, 86, 44, 2, "2.00", 16), _t(57, y - 36, "old memory", 12.5, "middle", "tm"),
          s.appear(_box(622, y - 22, 86, 44, 2, "2.20", 16), 3, 1.2, 0), _t(665, y - 36, "new memory", 12.5, "middle", "tm"))
    valve = lambda x, sign, k: f'<circle cx="{x}" cy="{y}" r="22" fill="{BG}"/><circle class="k{k}" cx="{x}" cy="{y}" r="22"/>' + _t(x, y + 1, sign, 20, "middle")
    s.add(valve(210, "×", 5), valve(390, "+", 6))
    gate = lambda x, name, val, k, st: s.add(s.appear(_box(x - 66, 226, 132, 48, k, f"{name}\n{val}", 13.5), st, .3), s.draw(f"M{x},224 V{y + 28}", st, k, .9, .5, 3, True))
    gate(210, "forget gate", "0.9", 5, 1)
    s.add(s.appear(_halo(296, y - 36, 100) + _t(296, y - 36, "2 · 0.9 = 1.8", 13, "middle", "tw"), 1, 1.8, 0))
    s.add(s.appear(_box(324, 226, 132, 48, 6, "input gate 0.5\n× idea 0.8", 13.5), 2, .3), s.draw(f"M390,224 V{y + 28}", 2, 6, .9, .5, 3, True),
          s.appear(_t(402, 196, "0.4", 13, "start", "tw"), 2, 1.5, 0),
          s.appear(_halo(492, y - 36, 120) + _t(492, y - 36, "1.8 + 0.4 = 2.2", 13, "middle", "tw"), 3, .4, 0))
    s.add(s.appear(_box(490, 226, 120, 48, 4, "output gate\n0.6", 13.5), 4, .3), s.draw(f"M560,{y + 6} V222", 4, 4, .9, .4, 3, True),
          s.draw("M612,250 H640", 4, 4, 1.4, .3, 3, True),
          s.appear(_box(644, 226, 66, 48, 4, "0.59", 15), 4, 1.8), s.appear(_t(677, 292, "shown", 12.5, "middle", "tm"), 4, 1.8, 0))
    s.add(_t(360, 312, "All three gates look at the new input and at what was shown last.", 13, "middle", "tm", None))
    return s.fig(330, "One LSTM cell with one number in its memory. What it shows is 0.6 · tanh(2.2) = 0.59 (example values)")


def bottleneck():
    """Chapter 20: one summary vector, or a look at every word."""
    s = Scene(4, 6.0)
    _story(s, ["The encoder reads the sentence word by word and updates its\nhidden state.",
               "The old way: only the last state goes to the decoder. A whole\nsentence, or a whole page, is squeezed into one vector.",
               "With attention, all states are kept. For each word it writes, the\ndecoder decides which of them to look at.",
               "To write \"Katze\" it looks mostly at \"cat\". Nothing had to\nfit through a bottleneck."])
    words, xs = ["the", "cat", "is", "asleep"], [74, 184, 294, 404]
    for i, (w, x) in enumerate(zip(words, xs)):
        s.add(_box(x - 46, 254, 92, 34, 7, w, 14), s.appear(_box(x - 40, 184, 80, 40, 1, f"state {i + 1}", 13), 0, .3 + i * .8), f'<path class="ln" d="M{x},252 V228" marker-end="url(#{s.uid})"/>')
        if i:
            s.add(f'<path class="ln" d="M{xs[i - 1] + 42},204 H{x - 44}" marker-end="url(#{s.uid})"/>')
    s.add(_t(239, 308, "encoder", 13, "middle", "tm"), _t(630, 308, "decoder", 13, "middle", "tm"), _box(574, 184, 112, 40, 3, "writes", 14), _box(574, 254, 112, 34, 7, "Die …", 14))
    s.add(f'<path class="ln" d="M630,252 V228" marker-end="url(#{s.uid})"/>')
    s.add(s.during(f'<path class="v5" style="stroke-width:3" d="M446,204 H480" marker-end="url(#{s.uid})"/>' + _box(484, 190, 46, 28, 5, "1", 14, rx=6) + f'<path class="v5" style="stroke-width:3" d="M532,204 H570" marker-end="url(#{s.uid})"/>' + _t(507, 236, "bottleneck", 12.5, "middle", "tw"), 1, 1, .5))
    share = [.05, .85, .04, .06]
    for i, (x, p) in enumerate(zip(xs, share)):
        s.add(s.draw(f"M{x},180 C{x + 20},{96 + i * 10} 560,{76 + i * 8} 622,180", 2, 6, .3 + i * .4, .9, 1.5 + 6 * p))
        s.add(s.appear(_halo(x, 170, 44, 20) + _t(x, 170, f"{p:.0%}", 13.5, "middle", "tw"), 3, .4, 0))
    s.add(s.appear(_box(574, 96, 112, 36, 6, "Katze", 16), 3, 1.4))
    return s.fig(324, "Translating \"the cat is asleep\" into German: \"Die Katze schläft\". The percentages are example values")


def data_parallel():
    """Chapter 25: every GPU reads its part, then all share the average gradient."""
    s = Scene(5, 6.0)
    _story(s, ["One large batch of 128 examples, four GPUs. Each one holds a\nfull copy of the same model.",
               "Cut the batch into four parts. Each GPU runs its 32 examples\nforward and backward, all at the same time.",
               "Now every GPU has a different gradient, because it saw other\nexamples.",
               "They exchange and average them (all-reduce). Everybody ends up\nwith the same average: the gradient of all 128 examples.",
               "Everyone takes the same step, so the copies stay identical.\nThen the next batch."])
    xs, grads = [98, 273, 448, 623], ["0.8", "0.2", "0.5", "0.1"]
    s.add(s.during(_box(24, 78, 672, 34, 7, "batch: 128 examples", 14), 0, 0))
    for i, (x, g) in enumerate(zip(xs, grads)):
        s.add(f'<path class="ln" d="M{x},116 V140" marker-end="url(#{s.uid})"/>', _box(x - 74, 144, 148, 122, 1, "", rx=12), _t(x, 162, f"GPU {i + 1}", 13.5, "middle"), _t(x, 182, "model copy", 12, "middle", "tm"))
        s.add(s.appear(_box(x - 74, 78, 148, 34, 2, "32 examples", 13.5), 1, .3 + i * .25), s.appear(_box(x - 56, 196, 112, 28, 4, f"gradient {g}", 13), 2, .3 + i * .3),
              s.draw(f"M{x},268 V298", 3, 3, .3, .6, 2.5), s.appear(_box(x - 56, 230, 112, 28, 6, "average 0.4", 13), 3, 2.2, 0))
    s.add(s.appear(_box(24, 300, 672, 36, 3, "all-reduce:  (0.8 + 0.2 + 0.5 + 0.1) / 4  =  0.4", 14.5), 3, .9),
          s.appear(_t(360, 356, "new weight = old weight − learning rate · 0.4,  on all four", 14, "middle"), 4, .4, 0))
    return s.fig(376, "Data parallelism with one weight shown. Four times the examples in about the same time, plus the time to exchange the gradients")
