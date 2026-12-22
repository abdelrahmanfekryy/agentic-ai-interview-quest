"""Animated, self-explanatory SVG scenes for the study notebooks (CSS animations, no libraries).

A Scene is a numbered story, top to bottom: the left column says what happens in each step, the right column
shows it on one concrete example. The base styles are the finished picture, so the scene still
makes sense with animations turned off; keyframes only describe how each part gets there.
app.js starts a scene when it scrolls into view and handles its pause and replay buttons.
"""
from html import escape
from math import cos, exp, log, radians, sin

from svg import W, _arrow_defs, _box, _text, _uid

STEP = 3.0   # seconds per step
HOLD = 4.0   # seconds the finished picture stays before looping
LEFT = 236   # width of the explanation column


class Scene:
    def __init__(self, steps, step=STEP):
        self.n, self.step = steps, step
        self.uid = _uid()
        self.total = steps * self.step + HOLD
        self.css, self.body, self._k = [], [], 0

    def _pct(self, t):
        return f"{min(100, max(0, 100 * t / self.total)):.2f}%"

    def add(self, *parts):
        self.body.extend(parts)

    def animate(self, content, frames):
        """Wrap content in a group. frames: [(seconds, css)], spread over the looping timeline."""
        self._k += 1
        name = f"{self.uid}-{self._k}"
        self.css.append(f"@keyframes {name}{{" + "".join(f"{self._pct(t)}{{{css}}}" for t, css in frames) + "}"
                        f".{name}{{animation:{name} {self.total:g}s ease-in-out infinite}}")
        return f'<g class="{name}">{content}</g>'

    def appear(self, content, step, delay=0.0, dy=-14):
        """Fades in during a step (0-based), then stays until the loop ends."""
        t = step * self.step + delay
        hid, on = f"opacity:0;transform:translate(0,{dy}px)", "opacity:1;transform:none"
        return self.animate(content, [(0, hid), (t, hid), (t + .5, on), (self.total - .4, on), (self.total, hid)])

    def slide(self, content, step, dx, delay=0.0):
        """Starts dx to the side and slides into place during a step."""
        t = step * self.step + delay
        a, b = f"transform:translate({dx}px,0)", "transform:none"
        return self.animate(content, [(0, a), (t, a), (t + .9, b), (self.total - .4, b), (self.total, a)])

    def grow(self, content, step, x, delay=0.0):
        """Grows to the right from x during a step (bars)."""
        t = step * self.step + delay
        a, b = [f"transform-origin:{x:.1f}px 0;transform:scaleX({v})" for v in (0, 1)]
        return self.animate(content, [(0, a), (t, a), (t + .9, b), (self.total - .4, b), (self.total, a)])

    def only(self, content, t0, t1):
        """Visible only between two moments; not part of the finished picture."""
        off, on = "opacity:0", "opacity:1"
        return self.animate(content, [(0, off), (t0, off), (t0 + .1, on), (t1, on), (t1 + .1, off), (self.total, off)]
                            ).replace("<g ", '<g opacity="0" ', 1)

    def during(self, content, first, last, delay=0.0):
        """Visible from step first to step last (0-based). For scenes where one picture changes in place."""
        off, on = "opacity:0", "opacity:1"
        t = first * self.step + delay
        stays = last == self.n - 1
        end = self.total - .4 if stays else (last + 1) * self.step
        g = self.animate(content, [(0, off), (t, off), (t + .3, on), (end, on), (min(end + .2, self.total), off), (self.total, off)])
        return g if stays else g.replace("<g ", '<g opacity="0" ', 1)

    def draw(self, d, step, kind, delay=0.0, dur=.9, width=3, arrow=False):
        """A line that draws itself along path d."""
        t = step * self.step + delay
        a, b = "stroke-dashoffset:1;opacity:0", "stroke-dashoffset:0;opacity:1"
        end = f' marker-end="url(#{self.uid})"' if arrow else ""
        path = f'<path class="v{kind}" style="stroke-width:{width}" fill="none" pathLength="1" d="{d}"{end}/>'
        g = self.animate(path, [(0, a), (t, a), (t + .01, "stroke-dashoffset:1;opacity:1"), (t + dur, b), (self.total - .4, b), (self.total, a)])
        return g.replace("<g ", '<g stroke-dasharray="1" ', 1)

    @staticmethod
    def rows(heights, gap, top=8):
        """Stack panels: [(y, h)] and the total height of the picture."""
        ys, y = [], top
        for h in heights:
            ys.append((y, h))
            y += h + gap
        return ys, y - gap + 10

    def note(self, step, y, kind, title, why):
        """The left column of a step: number, title, explanation."""
        lines = why.split("\n")
        self.add(f'<circle class="k{kind}" cx="24" cy="{y + 20}" r="13"/>', _text(24, y + 21, step + 1, 13, weight="800"),
                 _text(46, y + 21, title, 14.5, anchor="start", weight="700"),
                 _text(46, y + 43 + (len(lines) - 1) * 8, why, 12, anchor="start", cls="tm", lh=16))

    def glow(self, step, x, y, w, h, kind):
        """A highlight that is on only while a step is active."""
        a, b = step * self.step, (step + 1) * self.step
        off, on = "opacity:0", "opacity:1"
        frames = ([(0, on)] if step == 0 else [(0, off), (a, off), (a + .3, on)]) + [(b, on), (b + .3, off), (self.total, off)]
        self.add(f'<g class="glow">{self.animate(_box(x, y, w, h, kind, "", rx=12), frames)}</g>')

    def frame(self, y, h, kind):
        self.add(f'<rect class="k{kind} dash" x="{LEFT}" y="{y}" width="{W - LEFT - 8}" height="{h}" rx="12"/>')

    def panel(self, step, y, h, kind, title, why):
        """One step: explanation on the left, an empty panel on the right that glows when active."""
        self.glow(step, LEFT, y, W - LEFT - 8, h, kind)
        self.frame(y, h, kind)
        self.note(step, y, kind, title, why)

    def bar(self, step, y, label, value, kind, text, maxv=1, label_w=82, delay=0.0, area=280, h=22):
        """One labeled horizontal bar inside a panel."""
        x = LEFT + 16 + label_w
        w = max(3, area * value / maxv)
        self.add(_text(x - 10, y + h / 2, label, 13, anchor="end"),
                 self.grow(f'<rect class="k{kind}" x="{x}" y="{y}" width="{w:.1f}" height="{h}" rx="5"/>', step, x, delay),
                 self.appear(_text(x + w + 9, y + h / 2, text, 13, anchor="start", weight="700"), step, delay + .6, 0))

    def wire(self, x, y1, y2, kind=7):
        """A dashed line whose dashes flow downwards."""
        self.add(f'<path class="flow v{kind}" d="M{x},{y1} V{y2 - 3}" marker-end="url(#{self.uid})"/>')

    def fig(self, h, caption):
        style = "".join(self.css)
        return (f'\n\n<figure class="nb-fig nb-anim" data-steps="{self.n}" data-step="{self.step:g}"><svg viewBox="0 0 {W} {h}" role="img" aria-label="{escape(caption)}">'
                f'<style>{style}</style>{_arrow_defs(self.uid).replace('markerWidth="7" markerHeight="7"', 'markerWidth="4" markerHeight="4"')}{"".join(self.body)}</svg>'
                f'<div class="nb-ctl"><button type="button" class="btn ghost small" data-act="fig-prev">◀ Step</button>'
                f'<button type="button" class="btn ghost small" data-act="fig-pause">⏸ Pause</button>'
                f'<button type="button" class="btn ghost small" data-act="fig-next">Step ▶</button>'
                f'<button type="button" class="btn ghost small" data-act="fig-replay">↻ Replay</button></div>'
                f'<figcaption>{escape(caption)}</figcaption></figure>\n\n')


def tokenization():
    """Chapter 2: one sentence becomes tokens, IDs, vectors, and enters the model."""
    s = Scene(5)
    xs, cw, kinds = [318, 474, 630], 132, [1, 2, 3]
    mid = xs[1]
    # Real o200k_base output for "Reset my password"; the vector values are made up.
    toks = ["Reset", "␣my", "␣password"]
    ids = ["17518", "922", "6088"]
    vecs = [["0.21", "−1.30", "0.74"], ["−0.48", "0.05", "1.12"], ["0.93", "0.37", "−0.66"]]
    ys = [(8, 70), (118, 86), (244, 70), (354, 154), (548, 82)]

    s.panel(0, *ys[0], 7, "You type text", "A computer can't do math\non letters, so we convert them.")
    s.add(_box(mid - 115, 24, 230, 38, 7, "Reset my password", 16))

    s.wire(mid, 80, 116)
    s.panel(1, *ys[1], 4, "Cut it into tokens", "The tokenizer splits the text into\npieces it knows. ␣ marks a space:\nit belongs to the next token.")
    for x, t, k, dx in zip(xs, toks, kinds, (24, 0, -24)):
        s.add(s.slide(_box(x - cw / 2, 142, cw, 38, k, t, 15), 1, dx, .5))

    for x, k in zip(xs, kinds):
        s.wire(x, 206, 242, k)
    s.panel(2, *ys[2], 4, "Swap each token for an ID", "An ID is just the token's number\nin the tokenizer's fixed list.")
    for i, (x, v, k) in enumerate(zip(xs, ids, kinds)):
        s.add(s.appear(_box(x - cw / 2, 260, cw, 38, k, v, 16), 2, .3 + i * .5))

    for x, k in zip(xs, kinds):
        s.wire(x, 316, 352, k)
    s.panel(3, *ys[3], 4, "Look up each ID's vector", "The ID picks one row in a big\ntable. That row is the token's\nembedding: a list of numbers\nthat describes its meaning.\n(3 shown; real ones have\nhundreds or thousands.)")
    for i, (x, vec, k) in enumerate(zip(xs, vecs, kinds)):
        for j, v in enumerate(vec):
            s.add(s.appear(_box(x - cw / 2, 365 + j * 36, cw, 31, k, v, 14, rx=6), 3, .2 + i * .5 + j * .15))
        s.add(_text(x, 485, "⋮", 18, cls="tm"))

    for x, k in zip(xs, kinds):
        s.wire(x, 510, 546, k)
    s.panel(4, *ys[4], 6, "The model does its math", "It never sees your letters,\nonly these lists of numbers.")
    s.add(_text(LEFT + 24, 574, "👀 You see", 13, anchor="start", cls="tm"),
          _text(LEFT + 130, 574, "Reset my password", 15, anchor="start", weight="700"),
          _text(LEFT + 24, 606, "🤖 Model sees", 13, anchor="start", cls="tm"),
          s.appear(_text(LEFT + 130, 606, "[0.21, −1.30, …]  [−0.48, 0.05, …]  [0.93, 0.37, …]", 12.5, anchor="start", weight="700"), 4, .4, 0))
    return s.fig(640, "Follow one sentence from letters to numbers. Each color is one token, all the way down. "
                      "Token IDs are from the o200k_base tokenizer; vector values are examples.")


XS, CW, MID = [318, 474, 630], 132, 474   # three columns, one per token or candidate


def _chip(x, y, label, kind, w=CW, h=36, size=15):
    return _box(x - w / 2, y, w, h, kind, label, size)


def _t(x, y, text, size=13, anchor="start", cls="t", weight="700"):
    return _text(x, y, text, size, anchor=anchor, cls=cls, weight=weight)


def training():
    """Chapter 1: one example goes around the training loop."""
    s = Scene(5)
    ys, H = s.rows([70, 86, 70, 86, 112], 36)
    y = ys[0][0]
    s.panel(0, *ys[0], 7, "Show an example", "An input together with\nits right answer.")
    s.add(_chip(390, y + 17, "🐱  a photo", 7, 150), _chip(560, y + 17, "right answer: cat", 6, 170))
    s.wire(MID, y + 72, ys[1][0] - 2)

    y = ys[1][0]
    s.panel(1, *ys[1], 1, "The model guesses", "Its parameters are still bad,\nso the first guess is poor.")
    s.bar(1, y + 16, "cat", .30, 6, "30%")
    s.bar(1, y + 48, "dog", .70, 5, "70%  ✗", delay=.3)
    s.wire(MID, y + 88, ys[2][0] - 2)

    y = ys[2][0]
    s.panel(2, *ys[2], 5, "Measure the loss", "One number for \"how wrong?\"\nBig loss = very wrong.")
    s.bar(2, y + 24, "loss", 1.20, 5, "1.20", maxv=1.2)
    s.wire(MID, y + 72, ys[3][0] - 2)

    y = ys[3][0]
    s.panel(3, *ys[3], 3, "Adjust the parameters", "Nudge every number a tiny bit\nin the direction that makes\nthe loss smaller.")
    for i, (x, dx) in enumerate(zip(XS, (-26, 20, -14))):
        s.add(f'<line class="ax" x1="{x - 56}" y1="{y + 34}" x2="{x + 56}" y2="{y + 34}" style="stroke-width:4"/>',
              s.slide(f'<circle class="v3 knob" cx="{x - dx / 2}" cy="{y + 34}" r="9"/>', 3, dx, .4 + i * .3),
              _t(x, y + 62, f"parameter {i + 1}", 12, "middle", "tm", None))
    s.wire(MID, y + 88, ys[4][0] - 2)

    y = ys[4][0]
    s.panel(4, *ys[4], 6, "Repeat steps 1 to 4", "Each round is a tiny step.\nAfter millions of them the\nguesses are good, and\ntraining stops.")
    for i, (name, loss, k, txt) in enumerate([("round 1", 1.20, 5, "loss 1.20 · cat 30%"), ("later", .51, 4, "loss 0.51 · cat 60%"), ("at the end", .05, 6, "loss 0.05 · cat 95% ✓")]):
        s.bar(4, y + 14 + i * 30, name, loss, k, txt, maxv=1.2, delay=.2 + i * .7, area=190)
    return s.fig(H, "The training loop (example numbers). After training, inference is just steps 1 and 2: "
                    "a new input and a guess, with the parameters left alone")


def generation():
    """Chapter 3: one turn of the generation loop, then the next tokens."""
    s = Scene(5)
    ys, H = s.rows([70, 70, 102, 70, 112], 36)
    cands = ["restart", "reboot", "banana"]
    y = ys[0][0]
    s.panel(0, *ys[0], 7, "Read all tokens so far", "The model sees the whole\nprompt and asks: what's next?")
    for x, t in zip((300, 400, 500), ("First", "␣try", "␣to")):
        s.add(_chip(x, y + 17, t, 7, 92))
    s.add(_chip(620, y + 17, "?", 4, 110, size=18))
    s.wire(MID, y + 72, ys[1][0] - 2)

    y = ys[1][0]
    s.panel(1, *ys[1], 1, "Score every next token", "Each possible token gets a logit\n(3 of 100,000+ shown).")
    for i, (x, c, z) in enumerate(zip(XS, cands, ("2.0", "1.0", "0.1"))):
        s.add(s.appear(_chip(x, y + 17, f"{c}  {z}", i + 1), 1, .2 + i * .4))
        s.wire(x, y + 72, ys[2][0] - 2, i + 1)

    y = ys[2][0]
    s.panel(2, *ys[2], 3, "Scores become chances", "Softmax turns the logits into\nprobabilities that add up to 1.")
    for i, (c, p) in enumerate(zip(cands, (.66, .24, .10))):
        s.bar(2, y + 12 + i * 28, c, p, i + 1, f"{p:.2f}", delay=.2 + i * .3)
    s.wire(MID, y + 104, ys[3][0] - 2)

    y = ys[3][0]
    s.panel(3, *ys[3], 4, "Pick one: sampling", "Roll a weighted dice: \"restart\"\nwins 66 times out of 100.")
    for i, (x, c) in enumerate(zip(XS, cands)):
        s.add(_chip(x, y + 17, c, 7))
    ring = [_box(x - CW / 2 - 3, y + 14, CW + 6, 42, 4, "", rx=12) for x in XS]
    t0 = 3 * STEP
    for i, j in enumerate((0, 1, 2, 0, 1)):
        s.add(s.only(ring[j], t0 + .2 + i * .25, t0 + .4 + i * .25))
    s.add(s.appear(ring[0] + _t(XS[0] - 50, y + 35, "🎲", 14, "middle"), 3, 1.5, 0))
    s.wire(MID, y + 72, ys[4][0] - 2)

    y = ys[4][0]
    s.panel(4, *ys[4], 2, "Add it, then repeat", "The new token joins the text and\nsteps 1 to 4 run again, until a\nstop sequence or the length\nlimit.")
    for i, (x, w, t, k) in enumerate([(284, 70, "First", 7), (352, 58, "␣try", 7), (414, 58, "␣to", 7), (492, 90, "␣restart", 1), (568, 54, "␣the", 2), (646, 94, "␣laptop", 2)]):
        c = _chip(x, y + 18, t, k, w, size=14)
        s.add(c if i < 3 else s.appear(c, 4, .2 + (i - 3) * .8))
    s.add(_t(MID, y + 82, "↻  one full trip through steps 1 to 4 for every new token", 12.5, "middle", "tw"))
    return s.fig(H, "Generation is a loop that adds one token at a time (example scores)")


def temperature():
    """Chapter 3: the same logits under two temperatures, then top-p."""
    s = Scene(3)
    ys, H = s.rows([102, 102, 102], 14)
    cands = ["restart", "reboot", "banana"]
    for i, (title, why, ps, k) in enumerate([
            ("Temperature 1.0", "Logits 2.0, 1.0, 0.1 are used\nas they are. The favorite leads,\nbut others get real chances.", (.66, .24, .10), 1),
            ("Temperature 0.5", "Dividing by 0.5 doubles every\nlogit: 4.0, 2.0, 0.2. The gaps\ngrow, so the favorite wins\nmore often.", (.86, .12, .02), 2)]):
        y = ys[i][0]
        s.panel(i, *ys[i], k, title, why)
        for j, (c, p) in enumerate(zip(cands, ps)):
            s.bar(i, y + 12 + j * 28, c, p, k, f"{p:.2f}", delay=.2 + j * .3)
    y = ys[2][0]
    s.panel(2, *ys[2], 4, "Top-p 0.9 (at T = 1.0)", "Keep the best tokens until they\nadd up to 0.9: 0.66 + 0.24 = 0.90.\nEverything after that is out.")
    for j, (c, p, k, txt) in enumerate([("restart", .66, 6, "0.66  ✓ keep"), ("reboot", .24, 6, "0.24  ✓ keep"), ("banana", .10, 5, "0.10  ✗ dropped")]):
        s.bar(2, y + 12 + j * 28, c, p, k, txt, delay=.2 + j * .5)
    return s.fig(H, "Same three options, three settings. Lower temperature makes the favorite more likely; top-p removes the unlikely tail")


def transformer():
    """Chapter 4: a sentence passes through the layers."""
    s = Scene(5)
    ys, H = s.rows([70, 112, 86, 86, 70], 36)
    words = ["The", "cat", "sat"]
    y = ys[0][0]
    s.panel(0, *ys[0], 7, "Token vectors come in", "One vector per token, plus its\nposition, so order matters.")
    for i, (x, w) in enumerate(zip(XS, words)):
        s.add(_chip(x, y + 17, f"{w}  · #{i + 1}", i + 1))
        s.wire(x, y + 72, ys[1][0] - 2, i + 1)

    y = ys[1][0]
    s.panel(1, *ys[1], 2, "Attention: tokens talk", "Each token looks back at earlier\nones and mixes in what helps.\n\"sat\" asks: who sat? Mostly\n\"cat\" (thicker = more).")
    top = y + 62
    s.add(s.draw(f"M{XS[2] - 12},{top} C{XS[2] - 30},{y + 24} {XS[1] + 40},{y + 24} {XS[1] + 14},{top - 4}", 1, 2, .3, width=6),
          s.draw(f"M{XS[2] + 12},{top} C{XS[2] - 10},{y - 6} {XS[0] + 30},{y - 6} {XS[0]},{top - 4}", 1, 7, 1.0, width=2),
          s.draw(f"M{XS[1] - 14},{top} C{XS[1] - 34},{y + 34} {XS[0] + 50},{y + 34} {XS[0] + 24},{top - 4}", 1, 7, 1.6, width=3))
    for i, (x, w) in enumerate(zip(XS, words)):
        s.add(_chip(x, top, w, i + 1))
        s.wire(x, y + 114, ys[2][0] - 2, i + 1)

    y = ys[2][0]
    s.panel(2, *ys[2], 3, "MLP: tokens think", "Now each token is processed on\nits own. No talking in this step.")
    for i, (x, w) in enumerate(zip(XS, words)):
        s.add(_chip(x, y + 14, w, i + 1), s.appear(_t(x, y + 67, "⚙ updated", 12, "middle", "tw"), 2, .4 + i * .4, 0))
    s.wire(MID, y + 88, ys[3][0] - 2)

    y = ys[3][0]
    s.panel(3, *ys[3], 4, "Repeat, layer after layer", "Steps 2 and 3 make one layer.\nThe output of each layer feeds\nthe next one.")
    t0, x0, n = 3 * STEP, 262, 32
    for i in range(n):
        s.add(f'<rect class="k0" x="{x0 + i * 13.3:.1f}" y="{y + 16}" width="10" height="28" rx="3"/>')
    s.add(s.grow("".join(f'<rect class="k4" x="{x0 + i * 13.3:.1f}" y="{y + 16}" width="10" height="28" rx="3"/>' for i in range(n)), 3, x0, .3))
    s.add(_t(MID, y + 65, "32 layers in an 8-billion-parameter model", 12.5, "middle", "tw"))
    s.wire(MID, y + 88, ys[4][0] - 2)

    y = ys[4][0]
    s.panel(4, *ys[4], 6, "Out come the logits", "The last token's vector becomes\na score for every next token.")
    for i, (x, t, k) in enumerate(zip(XS, ("down  2.9", "quietly  1.7", "banana  −4.0"), (6, 7, 7))):
        s.add(s.appear(_chip(x, y + 17, t, k), 4, .2 + i * .4))
    return s.fig(H, "A decoder-only transformer, the design behind GPT, Llama, Qwen and Claude (example scores)")


def projections():
    """Chapter 4: one word vector times three learned matrices gives its query, key and value.
    The matrices produce exactly the vectors that attention() uses, for all three words."""
    s = Scene(4, 6.0)
    xs = {"The": [0, 1, 0], "cat": [1, 0, 0], "sat": [1, 0, 2]}
    mats = [("query Q", 1, [[0, 1, 0, 1], [3, 0, 1, 2], [1, 0, 0, 0]]),
            ("key K", 4, [[2, 0, 1, .7], [0, 1, 1, 0], [-.5, .4, -.5, -.35]]),
            ("value V", 2, [[1, 0, 0], [0, 0, 1], [-.5, .5, 0]])]
    num = lambda v: f"{round(v, 2):g}".replace("-", "−")
    times = lambda x, m: [sum(x[r] * m[r][c] for r in range(3)) + 0.0 for c in range(len(m[0]))]
    cells = lambda x, y, nums, k, w=44: "".join(_box(x + i * w, y, w - 2, 22, k, num(v), 12, rx=4) for i, v in enumerate(nums))
    for i, text in enumerate([
            "Every word arrives as a vector, x. In the first layer it comes from\nthe embedding table, later from the layer below.",
            "Multiply x by a matrix learned in training: each number of x scales\none row, then add the rows. Out comes the query.",
            "Take the same x again, with two other learned matrices.\nOut come the key and the value.",
            "Every word goes through the same three matrices. These are the\nkeys and values you will meet in the next animation."]):
        s.add(s.during(_box(14, 10, 92, 40, 4, f"Step {i + 1} of 4", 13.5) + _text(122, 30, text, 13.5, anchor="start", weight="600", lh=19), i, i))
    X, M, R = 120, 206, 440                           # left edges: x, matrix, result
    s.add(_t(X + 21, 72, "x of \"sat\"", 12, "middle", "tm", None), _t(M + 87, 72, "learned matrix", 12, "middle", "tm", None), _t(R + 87, 72, "result", 12, "middle", "tm", None))
    column = lambda y: "".join(_box(X, y + r * 24, 42, 22, 7, num(v), 13, rx=4) for r, v in enumerate(xs["sat"]))
    for l, (name, k, m) in enumerate(mats):
        y, st, d = 86 + l * 88, 1 if l == 0 else 2, 0 if l < 2 else 1.8
        s.glow(st, 6, y - 6, 708, 82, k)
        s.add(_t(18, y + 35, f"make {name[-1]}", 14))
        if l == 0:
            s.add(s.appear(column(y), 0, .5))
        else:                                         # the same x slides down to the next matrix
            up, t0 = f"transform:translate(0,{86 - y}px)", 2 * s.step + .2 + d
            s.add(s.animate(column(y), [(0, "opacity:0;" + up), (t0, "opacity:0;" + up), (t0 + .1, "opacity:1;" + up), (t0 + 1, "opacity:1;transform:none"),
                                        (s.total - .4, "opacity:1;transform:none"), (s.total, "opacity:0;transform:none")]))
        s.add(s.appear(_t(X + 62, y + 35, "×", 16, "middle"), st, .8 + d, 0))
        for r in range(3):
            unused = xs["sat"][r] == 0                # a row multiplied by 0 adds nothing
            s.add(s.appear(f'<g opacity="{.35 if unused else 1}">{cells(M, y + r * 24, m[r], k)}</g>', st, .9 + d + r * .15, 0))
        s.add(s.appear(_t(R - 24, y + 35, "=", 16, "middle"), st, 1.7 + d, 0),
              s.appear(cells(R, y + 24, times(xs["sat"], m), k), st, 1.9 + d), s.appear(_t(R + 190, y + 35, name, 14), st, 2.1 + d, 0))
    s.glow(3, 6, 350, 708, 84, 7)
    for j, w in enumerate(("The", "cat")):
        y = 366 + j * 30
        s.add(s.appear(_t(18, y + 11, w, 14) + "".join(_box(62 + i * 34, y, 32, 22, 7, num(v), 12, rx=4) for i, v in enumerate(xs[w]))
                       + _t(180, y + 11, "→", 15, "middle"), 3, .3 + j * 1.2, 0),
              s.appear(_t(214, y + 11, "K", 14, "middle") + cells(228, y, times(xs[w], mats[1][2]), 4), 3, .8 + j * 1.2),
              s.appear(_t(442, y + 11, "V", 14, "middle") + cells(456, y, times(xs[w], mats[2][2]), 2), 3, 1.1 + j * 1.2))
    return s.fig(442, "Q, K and V are three views of the same vector. Training finds the matrices; after that they stay fixed. "
                      "(Made-up numbers, real math; faint rows are multiplied by 0)")


def attention():
    """Chapter 4: attention for one word, one column per word and one row per operation, with numbers that compute.
    The layout follows Jay Alammar's "The Illustrated Transformer"."""
    s = Scene(6, 6.0)
    Q, K, V, OUT = 1, 4, 2, 3                         # same role colors as head_sharing()
    words, cx, cw = ["The", "cat", "sat"], [232, 408, 584], 38
    q = [2, 1, 0, 1]
    keys = [[0, 1, 1, 0], [2, 0, 1, .7], [1, .8, 0, 0]]
    vals = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    feats = ["animal", "action", "article"]
    score = [sum(a * b for a, b in zip(q, k)) for k in keys]
    scaled = [v / 2 for v in score]                   # sqrt(d_k) = sqrt(4) = 2
    total = sum(exp(v) for v in scaled)
    w = [exp(v) / total for v in scaled]              # 10%, 65%, 25%: the "sat" row of causal_mask()
    yq, yk, ys, yd, yp, yv, yw, yr = 108, 142, 178, 230, 262, 318, 354, 418

    for i, text in enumerate([
            "\"sat\" wants to know: who sat? It turns that into a query (Q).\nEvery word also has a key (K) that says what it is about.",
            "Compare the query with every key: multiply the numbers that\nline up, then add. A high score means \"you can help me\".",
            "Divide by √4 = 2 (4 numbers per key). This keeps the scores\nsmall, so the next step doesn't go all-in on one word.",
            "Softmax turns the scores into shares that add up to 100%.\n\"sat\" will listen mostly to \"cat\".",
            "Now take each word's value (V): what it passes on.\nMultiply it by its share. \"cat\" comes through the loudest.",
            "Add the three together. The new \"sat\" is mostly \"animal\":\nit now knows that a cat did the sitting."]):
        s.add(s.during(_box(14, 10, 92, 40, 4, f"Step {i + 1} of 6", 13.5) + _text(122, 30, text, 13.5, anchor="start", weight="600", lh=19), i, i))

    def cells(x, y, nums, k, width=cw, size=13):
        x0 = x - width * len(nums) / 2
        return "".join(_box(x0 + i * width, y, width - 2, 26, k, f"{v:g}" if isinstance(v, (int, float)) else v, size, rx=5) for i, v in enumerate(nums))

    for step, y, h, k in ((0, yq - 5, 70, Q), (1, ys - 4, 46, 7), (2, yd - 3, 28, 7), (3, yp - 3, 30, 7), (4, yv - 20, 88, V), (5, yr - 8, 62, OUT)):
        s.glow(step, 6, y, 708, h, k)
    for y, lab, sub in ((yq + 13, "query", " Q"), (yk + 13, "key", " K"), (ys + 11, "score", " Q · K"), (yd + 11, "÷ √4", ""), (yp + 12, "softmax", ""),
                        (yv + 13, "value", " V"), (yw + 13, "share × V", ""), (yr + 13, "add up", "")):
        s.add(_t(18, y, lab + sub, 13))
    for c, wd in enumerate(words):
        s.add(_box(cx[c] - 76, 66, 150, 28, OUT if c == 2 else 7, wd, 15, rx=8))

    s.add(s.appear(cells(cx[2], yq, q, Q), 0, .4))
    for c in range(3):
        s.add(s.appear(cells(cx[c], yk, keys[c], K), 0, 1.6 + c * .4))
        if c < 2:                                     # the same query slides over to the other words
            dx, t0 = cx[2] - cx[c], s.step + .2 + c * .5
            s.add(s.animate(cells(cx[c], yq, q, Q), [(0, f"opacity:0;transform:translate({dx}px,0)"), (t0, f"opacity:0;transform:translate({dx}px,0)"),
                  (t0 + .1, f"opacity:1;transform:translate({dx}px,0)"), (t0 + 1.1, "opacity:1;transform:none"),
                  (s.total - .4, "opacity:1;transform:none"), (s.total, "opacity:0;transform:none")]))
        calc = " + ".join(f"{a:g}×{b:g}" for a, b in zip(q, keys[c]))
        s.add(s.appear(_t(cx[c], ys + 11, f"{score[c]:g}", 17, "middle") + _t(cx[c], ys + 31, calc, 11.5, "middle", "tm", None), 1, 2.0 + c * .8, 0),
              s.appear(_t(cx[c], yd + 11, f"{scaled[c]:.2f}".rstrip("0"), 15, "middle"), 2, .8 + c * .5, 0),
              f'<rect class="k0" x="{cx[c] - 75}" y="{yp + 1}" width="100" height="22" rx="5"/>',
              s.grow(f'<rect class="k3" x="{cx[c] - 75}" y="{yp + 1}" width="{100 * w[c]:.0f}" height="22" rx="5"/>', 3, cx[c] - 75, .6 + c * .5),
              s.appear(_t(cx[c] + 34, yp + 12, f"{w[c]:.0%}", 15), 3, 1.2 + c * .5, 0))
        s.add(s.appear("".join(_t(cx[c] - 50 + i * 50, yv - 9, f, 11, "middle", "tm", None) for i, f in enumerate(feats)) + cells(cx[c], yv, vals[c], V, 50), 4, .4 + c * .3, 0))
        part = cells(cx[c], yw, [f"{v * w[c]:.2f}" if v else "0" for v in vals[c]], V, 50)
        s.add(s.appear(f'<g fill-opacity="1" opacity="{.3 + .7 * w[c] / max(w):.2f}">{part}</g>', 4, 2.2 + c * .5, 0))
        dx, dy, t0 = cx[1] - cx[c], yr - yw, 5 * s.step + .3   # copies slide down into the sum
        s.add(s.animate(part, [(0, "opacity:0"), (t0, "opacity:0;transform:none"), (t0 + .1, "opacity:1;transform:none"), (t0 + 1.3, f"opacity:1;transform:translate({dx}px,{dy}px)"),
                               (t0 + 1.5, f"opacity:0;transform:translate({dx}px,{dy}px)"), (s.total, "opacity:0")]).replace("<g ", '<g opacity="0" ', 1))
    out = [sum(w[c] * vals[c][i] for c in range(3)) for i in range(3)]
    s.add(s.appear(cells(cx[1], yr, [f"{v:.2f}" for v in out], OUT, 50) + "".join(_t(cx[1] - 50 + i * 50, yr + 38, f, 11, "middle", "tm", None) for i, f in enumerate(feats)), 5, 1.6, 0),
          s.appear(_t(cx[1] + 88, yr + 13, "= the new \"sat\"", 14) + _t(cx[1] + 88, yr + 34, "65% animal: a cat sat", 12, cls="tw"), 5, 2.4, 0))
    return s.fig(486, "Attention for one word, \"sat\", in one head. The numbers are made up but the math is real. "
                      "Real vectors have dozens of numbers, and their slots don't have neat names like \"animal\"")


def multi_head():
    """Chapter 4: several heads run attention side by side, then their results are joined and mixed.
    The flow follows the multi-head recap in Jay Alammar's "The Illustrated Transformer"."""
    s = Scene(5, 6.0)
    OUT, colw, mid = 3, 171, 360
    heads = [("who?", (10, 65, 25)), ("did what?", (5, 15, 80)), ("which?", (70, 20, 10)), ("before?", (5, 85, 10))]
    for i, text in enumerate([
            "One head can only ask one question. Head 1 asks \"who?\"\nand listens to \"cat\". But \"sat\" needs to know more than that.",
            "So run 4 heads side by side. Each one makes its own small\nQ, K and V from the same words, to ask a different question.",
            "Every head does the 6 attention steps on its own, at the same\ntime. Different questions, so different shares.",
            "Each head hands back a short result (here 2 numbers).\nJoin them side by side: 4 heads × 2 = 8 numbers.",
            "Mix the 8 numbers with one more learned matrix, so the heads'\nfindings blend. Same size as at the start: ready for the next step."]):
        s.add(s.during(_box(14, 10, 92, 40, 4, f"Step {i + 1} of 5", 13.5) + _text(122, 30, text, 13.5, anchor="start", weight="600", lh=19), i, i))

    def row(y, n, w, k, labels=None):
        return "".join(_box(mid - n * w / 2 + i * w, y, w - 3, 26, k, labels[i] if labels else "", 12, rx=5) for i in range(n))

    s.add(row(64, 8, 38, 7), _t(mid - 162, 77, "\"sat\" (8 numbers)", 13, "end"))
    s.glow(3, 150, 366, 420, 38, OUT)
    s.glow(4, 150, 408, 500, 80, OUT)
    for h, (ask, shares) in enumerate(heads):
        x0 = 6 + h * 179
        c, st = x0 + colw / 2, 0 if h == 0 else 1
        d = 0 if h == 0 else (h - 1) * .6
        shown = 0 if h == 0 else 2                    # when this head's shares appear
        s.add(s.draw(f"M{mid + (h - 1.5) * 76:.0f},92 L{c:.0f},113", st, 7, .3 + d, .5, width=2, arrow=True),
              f'<rect class="k7 dash" x="{x0}" y="116" width="{colw}" height="236" rx="12"/>',
              s.appear(_t(c, 134, f"Head {h + 1}", 14.5, "middle", weight="800") + _t(c, 153, ask, 13, "middle", "tw"), st, .5 + d, 0),
              s.appear("".join(_box(c - 66 + i * 45, 168, 42, 26, k, lab, 13, rx=6) for i, (lab, k) in enumerate((("Q", 1), ("K", 4), ("V", 2)))), st, .9 + d, -8))
        for r, (wd, v) in enumerate(zip(("The", "cat", "sat"), shares)):
            y = 208 + r * 26
            dl = (1.8 if h == 0 else .3 + (h - 1) * .5) + r * .2
            s.add(_t(x0 + 38, y + 9, wd, 12, "end", "tm", None), f'<rect class="k0" x="{x0 + 45}" y="{y}" width="80" height="18" rx="4"/>',
                  s.grow(f'<rect class="k3" x="{x0 + 45}" y="{y}" width="{.8 * v:.0f}" height="18" rx="4"/>', shown, x0 + 45, dl),
                  s.appear(_t(x0 + 131, y + 9, f"{v}%", 12), shown, dl + .5, 0))
        def pair(px, py, w):
            return "".join(_box(px + i * w, py, w - 3, 26, OUT, f"h{h + 1}", 12, rx=5) for i in range(2))
        s.add(s.appear(_t(c, 296, "result", 11.5, "middle", "tm", None) + pair(c - 49, 312, 50), 3, .2 + h * .15, 0))
        jx = mid - 200 + h * 100                      # copies slide down into the joined row
        t0, away = 3 * s.step + 1.4 + h * .3, f"transform:translate({c - 49 - jx:.1f}px,{312 - 372}px)"
        s.add(s.animate(pair(jx, 372, 50), [(0, "opacity:0;" + away), (t0, "opacity:0;" + away), (t0 + .1, "opacity:1;" + away), (t0 + 1.2, "opacity:1;transform:none"),
                                            (s.total - .4, "opacity:1;transform:none"), (s.total, "opacity:0;transform:none")]))
    s.add(_t(140, 385, "join", 13, "end"), _t(140, 424, "mix", 13, "end"), _t(140, 470, "new \"sat\"", 13, "end"),
          s.appear(_box(mid - 200, 412, 397, 24, 7, "× one learned matrix", 12.5, rx=6), 4, .3, 0),
          s.appear(f'<path class="flow v7" d="M{mid},438 V454" marker-end="url(#{s.uid})"/>', 4, .9, 0),
          s.appear(row(457, 8, 38, OUT), 4, 1.5), s.appear(_t(mid + 162, 470, "8 numbers again", 12.5, cls="tw"), 4, 2.2, 0))
    return s.fig(496, "Multi-head attention for the word \"sat\" (example shares). Real heads learn their own questions, "
                      "and most are harder to name than these")


def causal_mask():
    """Chapter 4: attention weights, one token at a time."""
    words = ["The", "cat", "sat", "down"]
    rows = [[1.0], [.30, .70], [.10, .65, .25], [.05, .20, .60, .15]]
    whys = ["It is first, so it can only\nlook at itself.", "It can look back at \"The\",\nbut not ahead.",
            "Who sat? Its biggest score\ngoes to \"cat\".", "What went down? Mostly \"sat\".\nIt can see everything before it."]
    s = Scene(4)
    ys, H = s.rows([70] * 4, 14)
    for r, (w, row, why) in enumerate(zip(words, rows, whys)):
        y = ys[r][0]
        s.panel(r, *ys[r], r + 1, f"\"{w}\" looks around", why)
        for c in range(4):
            x = 250 + c * 114
            if c < len(row):
                v = row[c]
                s.add(f'<rect class="k0" x="{x}" y="{y + 9}" width="106" height="52" rx="7"/>', _t(x + 53, y + 23, words[c], 12, "middle", "tm", None),
                      s.appear(_t(x + 53, y + 40, f"{v:.2f}", 14, "middle"), r, .2 + c * .3, 0),
                      s.grow(f'<rect class="k{r + 1}" x="{x + 8}" y="{y + 50}" width="{90 * v:.1f}" height="6" rx="3"/>', r, x + 8, .2 + c * .3))
            else:
                s.add(f'<rect class="k7 dash" x="{x}" y="{y + 9}" width="106" height="52" rx="7"/>', _t(x + 53, y + 23, words[c], 12, "middle", "tm", None),
                      _t(x + 53, y + 43, "🔒 hidden", 12, "middle", "tm", None))
    return s.fig(H, "Attention weights for one head. Each row adds up to 1. The causal mask hides every later token")


DIAL = 38   # radius of a clock in the position scenes


def _tip(cx, cy, deg, r=DIAL):
    """A point on a clock face: 0 is up, clockwise."""
    return cx + r * sin(radians(deg)), cy - r * cos(radians(deg))


def _dial(s, cx, cy, ghost=None):
    """An empty clock; ghost draws a grey hand at that angle (the "before" direction)."""
    s.add(f'<circle class="k0" cx="{cx}" cy="{cy}" r="{DIAL + 4}"/>')
    if ghost is not None:
        x, y = _tip(cx, cy, ghost)
        s.add(f'<path class="v7" style="stroke-width:2" stroke-dasharray="3 3" fill="none" d="M{cx},{cy} L{x:.1f},{y:.1f}"/>')


def _hand(s, cx, cy, deg, k, step, delay, dur=1.0, start=0):
    """A clock hand that turns from start to deg; the finished picture shows it at deg."""
    x, y = _tip(cx, cy, deg)
    a, b = [f"transform-origin:{cx}px {cy}px;transform:rotate({v}deg)" for v in (start - deg, 0)]
    t0 = step * STEP + delay
    s.add(s.animate(f'<path class="v{k}" fill="none" d="M{cx},{cy} L{x:.1f},{y:.1f}" marker-end="url(#{s.uid})"/>',
                    [(0, a), (t0, a), (t0 + dur, b), (s.total - .4, b), (s.total, a)]))


def _verdict(s, step, y, h, text):
    """The last line of a panel: what is still wrong, or what got fixed."""
    s.add(s.appear(_t(MID, y + h - 15, text, 12.5, "middle", "tw"), step, 2.0, 0))


def positions_added():
    """Chapter 4: the order problem, then the encodings that are added to the token vector."""
    s = Scene(4)
    ys, H = s.rows([124, 126, 136, 100], 14)
    y, h = ys[0]
    s.panel(0, y, h, 5, "The problem: no order", "\"bites\" gives \"dog\" and \"man\" the\nsame scores in both sentences.\nIt sees which words are there,\nbut not their order.")
    kinds = {"dog": 1, "bites": 2, "man": 3}
    for r, words in enumerate((("dog", "bites", "man"), ("man", "bites", "dog"))):
        for x, w in zip(XS, words):
            s.add(_chip(x, y + 10 + r * 40, w, kinds[w], h=32),
                  s.appear(_t(x + 58, y + 26 + r * 40, "10%" if w == "bites" else "45%", 11.5, "end", "tm"), 0, .4 + r * .8, 0))
    _verdict(s, 0, y, h, "✗ Same scores. So who bit whom?")

    y, h = ys[1]
    s.panel(1, y, h, 7, "First idea: add 1, 2, 3…", "Add the position number to the\ntoken's vector. But the numbers\nthat hold meaning are small, and\npositions get huge.")
    for r, (name, v, k, txt) in enumerate((("meaning", 1, 6, "about 1"), ("position 500", 500, 4, "500"), ("position 5,000", 5000, 5, "5,000"))):
        s.bar(1, y + 10 + r * 28, name, v, k, txt, maxv=5000, label_w=104, delay=.2 + r * .4, area=270)
    _verdict(s, 1, y, h, "✗ Big positions drown out the meaning")

    y, h = ys[2]
    s.panel(2, y, h, 2, "Sinusoidal: use waves", "Waves always stay between −1\nand 1. Read a few waves at one\nposition, and their heights are\nthat position's fingerprint. Add it\nto the token's vector.")
    x0, x1, px = 256, 696, 256 + 440 * .62
    for r, (turns, k) in enumerate(((9, 1), (3, 2), (1, 3))):
        mid = y + 22 + r * 30
        pts = " L".join(f"{x0 + (x1 - x0) * i / 180:.1f},{mid - 11 * sin(2 * 3.14159265 * turns * i / 180):.1f}" for i in range(181))
        s.add(s.draw(f"M{pts}", 2, k, .2 + r * .3, .9, width=2),
              s.appear(f'<circle class="k4" cx="{px:.1f}" cy="{mid - 11 * sin(2 * 3.14159265 * turns * .62):.1f}" r="5"/>', 2, 1.5, 0))
    s.add(s.appear(f'<line class="mk" x1="{px:.1f}" y1="{y + 8}" x2="{px:.1f}" y2="{y + 98}"/>' + _t(px + 8, y + 102, "one position", 11.5, cls="tm", weight=None), 2, 1.3, 0))
    _verdict(s, 2, y, h, "✗ Mixed into the meaning, and distance is only indirect")

    y, h = ys[3]
    s.panel(3, y, h, 3, "Learned: a trained table", "Let training pick one vector per\nposition. GPT-2 has 1,024 rows.\nSimple, and works well up to\nthe last row.")
    for i, (lab, w) in enumerate((("1", 50), ("2", 50), ("3", 50), ("…", 50), ("1,024", 80))):
        s.add(s.appear(_box(252 + i * 58, y + 16, w, 34, 3, lab, 14, rx=6), 3, .2 + i * .2, 0))
    s.add(s.appear(f'<rect class="k5 dash" x="590" y="{y + 16}" width="110" height="34" rx="6"/>' + _t(645, y + 33, "1,025  ?", 14, "middle"), 3, 1.5, 0))
    _verdict(s, 3, y, h, "✗ No row for token 1,025: a hard limit on length")
    return s.fig(H, "Absolute encodings: give each position its own signal and add it to the token's vector, once, "
                    "before the first layer (example numbers)")


def positions_relative():
    """Chapter 4: encodings that change the attention score by distance."""
    s = Scene(2)
    ys, H = s.rows([150, 150], 14)
    dist = ["0", "1", "2", "3", "10", "200"]
    for r, (title, why, k, vals, verdict) in enumerate([
            ("Relative bias (T5)", "Forget positions; use distance.\nTraining learns a bonus or penalty\nfor each distance, and adds it to\nthe attention score. Far distances\nshare one number.", 1,
             (0, -.1, -.4, -.6, -1.2, -1.5), "✗ Everything beyond 128 tokens looks equally far"),
            ("ALiBi: a fixed penalty", "Nothing to learn: subtract 0.5\n(in this head) per token of\ndistance. The rule never runs out,\nso it works on texts longer than\nthose seen in training.", 2,
             (0, -.5, -1, -1.5, -5, -100), "✗ Far words always fade, even when they matter")]):
        y, h = ys[r]
        s.panel(r, y, h, k, title, why)
        s.add(_t(314, y + 101, "distance", 12, "end", "tm", None), _t(314, y + 77, "change", 12, "end", "tm", None), _t(314, y + 42, "strength", 12, "end", "tm", None))
        for i, (d, v) in enumerate(zip(dist, vals)):
            x, bh = 324 + i * 63, max(1.5, 44 * exp(v))
            top = y + 60 - bh
            s.add(s.appear(f'<rect class="k{k}" x="{x + 8}" y="{top:.1f}" width="40" height="{bh:.1f}" rx="3"/>', r, .2 + i * .22, 10),
                  s.appear(_t(x + 28, y + 77, f"{v:g}".replace("-", "−"), 12.5, "middle"), r, .3 + i * .22, 0),
                  _t(x + 28, y + 101, d, 12, "middle", "tm", None))
        _verdict(s, r, y, h, verdict)
    return s.fig(H, "Relative encodings: change the score by how far apart two words are, inside attention. "
                    "Bars show how strongly a word still counts (example numbers for one head)")


def positions():
    """Chapter 4: RoPE adds positions by rotating queries and keys."""
    s = Scene(3)
    ys, H = s.rows([136, 136, 136], 14)
    y = ys[0][0]
    cy = y + 52
    s.panel(0, *ys[0], 1, "RoPE: turn the arrow", "Turn each query and key arrow by\nits position, like a clock hand.\nSame word, new place: new\ndirection. (Grey: before turning.)")
    for i, x in enumerate(XS):
        _dial(s, x, cy, 0)
        _hand(s, x, cy, 30 * (i + 1), 1, 0, .3 + i * .6)
        s.add(_t(x, y + 106, f"\"dog\" at position {i + 1}", 12.5, "middle"), _t(x, y + 123, f"turned {30 * (i + 1)}°", 12, "middle", "tm", None))

    y = ys[1][0]
    cy = y + 52
    s.panel(1, *ys[1], 6, "Only the distance counts", "Move the same two words along\ntogether: both arrows turn, but\nthe angle between them stays.\nSame angle, same score.")
    for x, a, d in ((XS[0] + 30, 1, .3), (XS[2] - 30, 6, 1.0)):
        q, k = 30 * a, 30 * (a + 2) + 20
        _dial(s, x, cy)
        _hand(s, x, cy, q, 1, 1, d)
        _hand(s, x, cy, k, 3, 1, d, start=20)
        (x1, y1), (x2, y2) = _tip(x, cy, q, 20), _tip(x, cy, k, 20)
        s.add(s.draw(f"M{x1:.1f},{y1:.1f} A20,20 0 0 1 {x2:.1f},{y2:.1f}", 1, 4, d + 1.0, .6),
              _t(x, y + 106, f"positions {a} and {a + 2}", 12.5, "middle"),
              s.appear(_t(x, y + 123, "80° between them", 12, "middle", "tw"), 1, d + 1.4, 0))
    s.add(s.appear(_t(MID, cy, "=", 26, "middle"), 1, 2.4, 0))

    y = ys[2][0]
    cy = y + 52
    s.panel(2, *ys[2], 3, "Many clocks at once", "A real vector is split into many\nsmall arrows, each with its own\nspeed. Fast ones tell neighbors\napart; slow ones measure long\ndistances. Shown: position 3.")
    for x, deg, name, sub in zip(XS, (270, 90, 15), ("fast", "medium", "slow"), ("90° per position", "30° per position", "5° per position")):
        _dial(s, x, cy)
        _hand(s, x, cy, deg, 3, 2, .3, 1.8)
        s.add(_t(x, y + 106, name, 12.5, "middle"), _t(x, y + 123, sub, 12, "middle", "tm", None))
    return s.fig(H, "Rotary position encoding (RoPE). Angles are examples; blue is a query and purple a key in step 2")


def positions_longer():
    """Chapter 4: running RoPE beyond its training length, and the two fixes."""
    s = Scene(3)
    ys, H = s.rows([116, 116, 156], 14)
    x0, full = 262, 432
    quarter = full / 4
    y, h = ys[0]
    s.panel(0, y, h, 5, "RoPE's own problem", "The model trained on texts of\n8,000 tokens. Now you send\n32,000. The slow clocks turn to\nangles they never reached before.")
    s.add(_box(x0, y + 18, quarter, 34, 6, "trained", 13, rx=6), _t(x0, y + 66, "0", 11.5, cls="tm", weight=None),
          _t(x0 + quarter, y + 66, "8,000", 11.5, "middle", "tm", None), _t(x0 + full, y + 66, "32,000", 11.5, "end", "tm", None),
          s.grow(f'<rect class="k5" x="{x0 + quarter}" y="{y + 18}" width="{full - quarter}" height="34" rx="6"/>', 0, x0 + quarter, .4),
          s.appear(_t(x0 + quarter + (full - quarter) / 2, y + 35, "never seen in training", 13, "middle"), 0, 1.2, 0))
    _verdict(s, 0, y, h, "✗ Quality collapses beyond the trained length")

    y, h = ys[1]
    s.panel(1, y, h, 4, "Fix 1: squeeze positions", "Position interpolation: divide\nevery position by 4, so 32,000\nbecomes 8,000. All angles are\nfamiliar again.")
    a, b = [f"transform-origin:{x0}px 0;transform:scaleX({v})" for v in (4, 1)]
    t0 = STEP + .5
    s.add(f'<rect class="k0 dash" x="{x0}" y="{y + 18}" width="{full}" height="34" rx="6"/>',
          s.animate(f'<rect class="k4" x="{x0}" y="{y + 18}" width="{quarter}" height="34" rx="6"/>',
                    [(0, a), (t0, a), (t0 + 1.2, b), (s.total - .4, b), (s.total, a)]),
          s.appear(_t(x0 + quarter + 14, y + 35, "◀ all 32,000 tokens fit in the trained range", 12.5), 1, 1.6, 0),
          _t(x0, y + 66, "0", 11.5, cls="tm", weight=None), _t(x0 + quarter, y + 66, "8,000", 11.5, "middle", "tm", None))
    _verdict(s, 1, y, h, "✗ Neighbors are now ¼ step apart: fine detail blurs")

    y, h = ys[2]
    cy = y + 52
    s.panel(2, y, h, 6, "Fix 2: YaRN", "The fast clocks were never the\nproblem: they went all the way\naround in training. So leave them\nalone, and slow down only the\nslow ones. (Grey: before.)")
    for x, before, after, name in zip(XS, (270, 90, 80), (270, 60, 20), ("fast: unchanged", "medium: a bit slower", "slow: 4× slower")):
        _dial(s, x, cy, before)
        _hand(s, x, cy, after, 6, 2, .4, 1.2, start=before)
        s.add(_t(x, y + 108, name, 12.5, "middle"))
    _verdict(s, 2, y, h, "✓ Neighbors stay sharp and long texts work")
    return s.fig(H, "Stretching RoPE to longer texts. Llama 3.1 went from 8,000 to 128,000 tokens with a method of the second kind")


def attention_cost():
    """Chapter 4: n x n drawn to scale."""
    s = Scene(3)
    ys, H = s.rows([70, 70, 132], 14)
    for i, (n, side, big, small, k, why) in enumerate([
            ("2,000 tokens", 7, "4 million scores", "2,000 × 2,000", 6, "Every token is scored against\nevery token: a square."),
            ("8,000 tokens", 28, "64 million scores", "8,000 × 8,000 = 16× the work", 4, "4× longer prompt: the square\ngrows 4× in both directions."),
            ("32,000 tokens", 112, "1 billion scores", "32,000 × 32,000 = 256× the work", 5, "Another 4× longer, another\n16× more work. This is why long\nprompts are slow and expensive.")]):
        y, h = ys[i]
        s.panel(i, y, h, k, n, why)
        x, top = 312 - side / 2, y + h / 2 - side / 2
        s.add(s.grow(f'<rect class="k{k}" x="{x}" y="{top}" width="{side}" height="{side}" rx="2"/>', i, x, .2),
              s.appear(_t(394, y + h / 2 - 10, big, 16) + _t(394, y + h / 2 + 13, small, 12.5, cls="tm", weight=None), i, .8, 0))
    return s.fig(H, "4× longer prompt → 16× more attention work. The squares are drawn to scale (per head, per layer)")


def _story(s, texts):
    """The header of an in-place scene: a step badge and what happens in that step."""
    for i, text in enumerate(texts):
        s.add(s.during(_box(14, 10, 92, 40, 4, f"Step {i + 1} of {len(texts)}", 13.5)
                       + _text(122, 30, text, 13.5, anchor="start", weight="600", lh=19), i, i))


def _num(v):
    return f"{round(v, 2):g}".replace("-", "−")


def _nums(x, y, nums, k, w=28, h=24, size=12):
    """A vector as a row of cells."""
    return "".join(_box(x + i * w, y, w - 2, h, k, _num(v), size, rx=4) for i, v in enumerate(nums))


def _node(cx, cy, k, label, r=19):
    return f'<circle class="k{k}" cx="{cx}" cy="{cy}" r="{r}"/>' + _t(cx, cy + 1, label, 13, "middle")


def layer():
    """One full pre-norm transformer layer: the residual road with attention and MLP as side roads."""
    s = Scene(5, 6.0)
    _story(s, ["The word's vector comes in and travels along the main road (top).\nAttention and the MLP are two side roads.",
               "Side road 1: normalize a copy of the vector (scale it to a\nstandard size), then let attention look at the other words.",
               "Add: attention's result is added to the original vector, which\nwent straight through. This is the residual connection.",
               "Side road 2 works the same way: normalize, run the MLP, add.\nThe MLP works on this word alone.",
               "Same size out as in, so layers can be stacked. The next layer\ndoes it all again, with its own learned numbers."])
    x = [1, 7, -5, -5]
    d1, d2 = [0, 0, 4, -2], [3, -2, 0, 1]
    mid = [a + b for a, b in zip(x, d1)]
    out = [a + b for a, b in zip(mid, d2)]
    norm = lambda v: [a / (sum(b * b for b in v) / len(v)) ** .5 for a in v]
    s.add(_t(70, 82, "vector of \"sat\"", 12, "middle", "tm", None), s.appear(_nums(14, 98, x, 3), 0, .4),
          s.appear(_t(340, 82, "after attention", 12, "middle", "tm", None), 2, 2.0, 0), s.appear(_t(610, 82, "after the MLP", 12, "middle", "tm", None), 3, 4.2, 0))
    for vec, gx, px, ox, k, name, sub, delta, st, add, ad, res in ((x, 14, 214, 284, 1, "attention", "looks at other words", d1, 1, 2, .2, mid),
                                                                (mid, 284, 484, 554, 2, "MLP", "works on this word alone", d2, 3, 3, 3.0, out)):
        s.add(s.draw(f"M{gx + 56},124 V158", st, 7, .2, .4, width=2, arrow=True),
              s.appear(_box(gx, 162, 110, 26, 7, "normalize", 12.5, rx=6), st, .5, 0),
              s.appear(_nums(gx, 194, norm(vec), 7, size=11.5), st, .9),
              s.draw(f"M{gx + 113},206 H{px - 55}", st, 7, 1.3, .3, width=2, arrow=True),
              s.appear(_box(px - 52, 186, 104, 40, k, name, 15), st, 1.6, 0), s.appear(_t(px, 240, sub, 11.5, "middle", "tm", None), st, 1.8, 0),
              s.appear(_nums(px - 55, 150, delta, k), st, 2.2, 14),
              s.draw(f"M{gx + 114},110 H{px - 17}", add, 6, ad, .9, width=5),
              s.draw(f"M{px},148 V129", add, 7, ad, .4, width=2, arrow=True),
              s.appear(f'<circle class="k6" cx="{px}" cy="110" r="14"/>' + _t(px, 111, "+", 18, "middle"), add, ad + .5, 0),
              s.draw(f"M{px + 16},110 H{ox - 4}", add, 6, ad + .9, .3, width=5), s.appear(_nums(ox, 98, res, 3), add, ad + 1.2, 0))
    s.add(s.appear('<path class="flow" style="stroke:#0b1220;stroke-width:2" d="M128,110 H198 M230,110 H280 M398,110 H468 M500,110 H550 M668,110 H706"/>', 4, .6, 0))
    s.add(s.draw("M668,110 H706", 4, 6, .2, .4, width=5), _t(14, 276, "the whole model", 12.5))
    for i in range(32):
        s.add(f'<rect class="k0" x="{14 + i * 21.7:.1f}" y="290" width="18" height="26" rx="4"/>')
    s.add(s.grow("".join(f'<rect class="k3" x="{14 + i * 21.7:.1f}" y="290" width="18" height="26" rx="4"/>' for i in range(32)), 4, 14, .6),
          s.appear(_t(MID - 114, 334, "32 layers, one after the other: each adds its own small changes", 12.5, "middle", "tw"), 4, 1.6, 0))
    return s.fig(350, "One transformer layer, as in Llama 3 (made-up numbers, real math). Green is the main road: "
                      "the vector itself is never replaced, only added to")


def mlp():
    """Inside the MLP on a real fact: each row asks a question, the activation keeps the yeses, the answers are added.
    The "one fact in the MLP" idea follows 3Blue1Brown's "How might LLMs store facts"."""
    s = Scene(3, 6.0)
    _story(s, ["The word is \"Paris\". Expand: each new number asks one question\nabout it. Above 0 means yes, below 0 means no.",
               "Activation: every \"no\" becomes 0, so it is switched off.\nOnly the questions answered with yes continue.",
               "Shrink: each yes adds what the model learned about it.\nNow \"Paris\" also carries \"capital of France\"."])
    v = [1, 1]                                        # city, French
    asks = [("French city?", (1, 1), -1), ("French food?", (-1, 1), -.5), ("Italian city?", (1, -1), -.5), ("any city?", (1, 0), 0)]
    w2 = [[2, 0], [0, 0], [0, 0], [0, 1]]
    hid = [sum(a * b for a, b in zip(v, w)) + bias for _, w, bias in asks]
    act = [max(0, h) for h in hid]
    out = [sum(act[r] * w2[r][c] for r in range(4)) for c in range(2)]
    X, yi, y4 = [84, 290, 440, 612], [140, 226], [104, 158, 212, 266]
    for i, a in enumerate(yi):
        for j, b in enumerate(y4):
            s.add(s.draw(f"M{X[0] + 20},{a} L{X[1] - 46},{b}", 0, 7, .5 + j * .3, .4, width=1.5))
    for j, b in enumerate(y4):
        on = act[j] > 0
        s.add(s.appear(_t(X[1], b - 26, asks[j][0], 12, "middle", "tw" if on else "tm"), 0, .9 + j * .4, 0),
              s.appear(_node(X[1], b, 1, _num(hid[j]), 16), 0, 1.1 + j * .4, 0),
              s.draw(f"M{X[1] + 18},{b} H{X[2] - 19}", 1, 6 if on else 7, .3 + j * .3, .4, width=3 if on else 1.5, arrow=True),
              s.appear(_node(X[2], b, 6 if on else 7, _num(act[j]), 16), 1, .7 + j * .3, 0),
              s.appear(_t(X[2] + 24, b, "yes" if on else "off", 12, cls="t" if on else "tm"), 1, .9 + j * .3, 0))
        for i, a in enumerate(yi):
            if act[j] * w2[j][i]:
                s.add(s.draw(f"M{X[2] + 50},{b} L{X[3] - 20},{a}", 2, 6, .4 + i * .6, .6, width=3, arrow=True))
    for i, a in enumerate(yi):
        s.add(_node(X[0], a, 3, _num(v[i]), 18), _t(X[0], a + 30, ("city", "French")[i], 12.5, "middle"),
              s.appear(_node(X[3], a, 3, "+" + _num(out[i]), 18) + _t(X[3], a + 32, ("capital of France", "has streets")[i], 12.5, "middle", "tw"), 2, 1.2 + i * .6, 0))
    s.add(_t(X[0], 88, "\"Paris\"", 15, "middle"))
    for x, a in zip(X, ("in", "expand", "activation", "shrink and add")):
        s.add(_t(x, 306, a, 13, "middle"))
    return s.fig(322, "A tidy example with ReLU (made-up numbers, real math). In real models one number rarely stands for one clear question: "
                      "facts are spread over many of them. Llama 3 8B expands 4,096 numbers to 14,336")


def family():
    """Encoder-only, decoder-only and encoder-decoder side by side, by who can see whom."""
    s = Scene(4, 6.0)
    _story(s, ["Encoder-only: every word sees every other word, left and right.\nGreat for understanding a text. It doesn't write.",
               "Decoder-only: every word sees only itself and earlier words\n(causal mask). That is what you need to write word by word.",
               "Encoder-decoder: an encoder reads the input in both directions,\nthen a decoder writes, looking at the encoder's notes.",
               "Today almost every chat LLM is decoder-only: put the task in\nthe prompt, and one simple design can do all of it."])
    cols, colw, ws = [6, 246, 486], 228, ["The", "cat", "sat", "down"]
    info = [("Encoder-only", 2, "left and right", "one vector per word", "search, sorting texts", "BERT"),
            ("Decoder-only", 1, "only earlier words", "the next word", "chat, code, writing", "GPT, Llama, Claude"),
            ("Encoder-decoder", 3, "input fully, output earlier", "a new text from a text", "translation, speech to text", "T5, BART, Whisper")]
    for c, (name, k, sees, gives, use, ex) in enumerate(info):
        x0 = cols[c]
        s.glow(c, x0, 62, colw, 300, k)
        s.add(f'<rect class="k{k} dash" x="{x0}" y="62" width="{colw}" height="300" rx="12"/>', _t(x0 + colw / 2, 82, name, 16, "middle", weight="800"))
        for r, (lab, val) in enumerate((("sees", sees), ("gives", gives), ("used for", use), ("models", ex))):
            s.add(_t(x0 + 58, 268 + r * 24, lab, 11.5, "end", "tm", None), s.appear(_t(x0 + 66, 268 + r * 24, val, 12), c, 2.4 + r * .3, 0))
        if c < 2:
            gx = x0 + 54
            for i, w in enumerate(ws):
                s.add(_t(gx + i * 40 + 18, 110, w, 11.5, "middle", "tm", None), _t(gx - 6, 134 + i * 28, w, 11.5, "end", "tm", None))
                for j in range(4):
                    s.add(_box(gx + j * 40, 122 + i * 28, 37, 25, 0, "", rx=4))
                    if c == 0 or j <= i:
                        s.add(s.appear(_box(gx + j * 40, 122 + i * 28, 37, 25, k, "👁", 11, rx=4), c, .4 + i * .35 + j * .08, 0))
        else:
            for g, (gx, lab, kk) in enumerate(((x0 + 14, "encoder", 2), (x0 + 142, "decoder", 1))):
                s.add(_t(gx + 36, 110, lab, 12, "middle", "tm", None))
                for i in range(3):
                    for j in range(3):
                        s.add(_box(gx + j * 24, 122 + i * 24, 22, 22, 0, "", rx=4))
                        if g == 0 or j <= i:
                            s.add(s.appear(_box(gx + j * 24, 122 + i * 24, 22, 22, kk, "", rx=4), 2, .4 + g * 1.2 + i * .2 + j * .06, 0))
            s.add(s.draw(f"M{x0 + 90},157 H{x0 + 138}", 2, 4, 1.3, .5, width=4, arrow=True), s.appear(_t(x0 + 114, 142, "K, V", 11.5, "middle", "tw"), 2, 1.5, 0),
                  s.appear(_t(x0 + colw / 2, 214, "cross-attention: the decoder", 12, "middle", "tw") + _t(x0 + colw / 2, 231, "looks at the encoder's words", 12, "middle", "tw"), 2, 2.0, 0))
    s.glow(3, cols[1], 62, colw, 300, 4)
    return s.fig(376, "Who can see whom. A colored box means the word on the left can look at the word on top")


def cross_attention():
    """Cross-attention over a whole translation: the encoder runs once, the decoder loops.
    The word-by-word loop follows the animations by Google (2017) and Jay Alammar."""
    s = Scene(4, 6.0)
    _story(s, ["The encoder reads the whole English sentence, once. Every word\ngets a key (K) and a value (V), which stay available.",
               "The decoder starts writing. Its query (Q) is compared with the\nEnglish keys. \"The\" wins, so it writes \"Le\".",
               "Loop: \"Le\" goes back in and asks the next question. This time\n\"cat\" wins, so it writes \"chat\" (French for cat).",
               "Loop again: now \"sleeps\" wins, and it writes \"dort\".\nThe same K and V were used every time; only Q changed."])
    ex, dx = [250, 420, 590], [190, 330, 470, 610]
    s.add(f'<rect class="k2 dash" x="6" y="62" width="708" height="104" rx="12"/>', _t(20, 96, "Encoder", 15), _t(20, 116, "reads English", 12, cls="tm", weight=None),
          f'<rect class="k1 dash" x="6" y="262" width="708" height="116" rx="12"/>', _t(20, 330, "Decoder", 15), _t(20, 350, "writes French", 12, cls="tm", weight=None))
    for i, w in enumerate(("The", "cat", "sleeps")):
        s.add(s.appear(_box(ex[i] - 65, 74, 130, 32, 7, w, 15), 0, .3, 0),
              s.appear(_box(ex[i] - 65, 116, 63, 28, 4, "K", 14, rx=6) + _box(ex[i] + 2, 116, 63, 28, 2, "V", 14, rx=6), 0, 1.4 + i * .3, -8))
    out = ["(start)", "Le", "chat", "dort"]
    for i, w in enumerate(out):
        s.add(f'<rect class="k0 dash" x="{dx[i] - 60}" y="328" width="120" height="34" rx="10"/>')
        s.add(s.appear(_box(dx[i] - 60, 328, 120, 34, 7 if i == 0 else 6, w, 15), max(1, i), .2 if i == 0 else 3.4, 0))
    for st, shares in ((1, (85, 10, 5)), (2, (5, 90, 5)), (3, (5, 10, 85))):
        qx = dx[st - 1]
        s.add(s.during(_box(qx - 56, 272, 112, 28, 1, "Q", 14, rx=8) + f'<path class="v1" style="stroke-width:2" fill="none" d="M{qx},327 V303" marker-end="url(#{s.uid})"/>', st, st, .7))
        for i, sh in enumerate(shares):
            s.add(s.during(f'<path class="v1" style="stroke-width:{1 + sh / 12:.1f}" fill="none" d="M{qx},270 L{ex[i]},204"/>'
                           + _t(ex[i], 186, f"{sh}%", 15, "middle", "tw" if sh > 50 else "tm"), st, st, 1.4 + i * .3))
        s.add(s.during(f'<path class="v6" fill="none" d="M{qx + 58},286 H{dx[st]} V324" marker-end="url(#{s.uid})"/>', st, st, 2.8))
    return s.fig(392, "Cross-attention during a translation (example shares). It is the same attention math as before; "
                      "the only difference is that Q comes from one text, and K and V from another")


def rnn_vs():
    """Reading one word at a time versus all at once."""
    s = Scene(3, 6.0)
    _story(s, ["RNN: reads one word at a time and carries one memory along.\nWord 7 has to wait for words 1 to 6, and old words fade.",
               "Transformer: all words are processed at the same time.\nNobody waits, so training is much faster.",
               "\"are\" needs \"keys\" (keys are, not is). In the RNN that news passes\nthrough 5 memory updates. Attention looks straight back."])
    words, keep = ["The", "keys", "on", "the", "old", "table", "are"], [0, 100, 75, 55, 40, 28, 20]
    cx = [56 + i * 101 for i in range(7)]
    s.add(f'<rect class="k5 dash" x="6" y="62" width="708" height="148" rx="12"/>', _t(18, 80, "RNN: one after the other", 14),
          f'<rect class="k6 dash" x="6" y="224" width="708" height="126" rx="12"/>', _t(18, 242, "Transformer: all at once", 14))
    for i, w in enumerate(words):
        s.add(s.appear(_box(cx[i] - 40, 94, 80, 30, 4 if i in (1, 6) else 7, w, 14), 0, .2 + i * .6, 0),
              f'<rect class="k0" x="{cx[i] - 40}" y="138" width="80" height="16" rx="4"/>',
              s.appear(_box(cx[i] - 40, 306, 80, 30, 4 if i in (1, 6) else 7, w, 14), 1, .4, 0))
        if keep[i]:
            s.add(s.grow(f'<rect class="k5" x="{cx[i] - 40}" y="138" width="{.8 * keep[i]:.0f}" height="16" rx="4"/>', 0, cx[i] - 40, .3 + i * .6),
                  s.appear(_t(cx[i], 166, f"{keep[i]}%", 11.5, "middle", "tm"), 0, .6 + i * .6, 0))
        if i:
            s.add(s.draw(f"M{cx[i - 1] + 41},109 H{cx[i] - 43}", 0, 7, i * .6, .3, width=2, arrow=True))
        if i > 1:
            s.add(s.draw(f"M{cx[i - 1] + 41},146 H{cx[i] - 43}", 2, 4, .2 + (i - 2) * .5, .4, width=3, arrow=True))
    hop = lambda i: f"transform:translate({i * 101}px,0)"
    path = [(0, "opacity:0;" + hop(0)), (.2, "opacity:1;" + hop(0))]
    for i in range(1, 7):
        path += [(i * .6 - .05, "opacity:1;" + hop(i - 1)), (i * .6 + .25, "opacity:1;" + hop(i))]
    path += [(s.step, "opacity:1;" + hop(6)), (s.step + .2, "opacity:0;" + hop(6)), (s.total, "opacity:0;" + hop(0))]
    s.add(s.animate(f'<rect fill="none" class="v4" x="{cx[0] - 43}" y="135" width="86" height="22" rx="6"/>', path).replace("<g ", '<g opacity="0" ', 1))
    s.add(_t(360, 191, "how much of \"keys\" is left in the memory", 12, "middle", "tm", None),
          s.appear(_t(702, 80, "7 steps, one by one", 13, "end", "tw"), 0, 4.6, 0), s.appear(_t(702, 242, "1 step", 13, "end", "tw"), 1, 1.0, 0),
          s.draw(f"M{cx[6]},304 C{cx[6] - 60},252 {cx[1] + 60},252 {cx[1]},302", 2, 6, 3.0, .8, width=4, arrow=True))
    return s.fig(364, "The percentages illustrate the fading, they are not measurements. LSTMs are RNNs with a better memory: "
                      "they fade more slowly, but still read one word at a time")


def to_next_token():
    """The last step: the final vector is compared with one row per token in the vocabulary."""
    s = Scene(4, 6.0)
    _story(s, ["After the last layer, take the vector of the last word, \"sat\".\nIt now holds everything needed to guess what comes next.",
               "Compare it with one learned row per token the model knows:\nmultiply matching numbers, add up. Those are the logits.",
               "Softmax turns the logits into chances that add up to 100%.",
               "Pick a token (sampling), add it to the text, and run\nthe whole model again for the next one."])
    h = [2, 1, -1]
    rows = [("down", [1, .9, 0], 6), ("quietly", [.5, .7, 0], 1), ("banana", [-1.5, 0, 1], 5)]
    z = [sum(a * b for a, b in zip(h, r)) for _, r, _ in rows]
    tot = sum(exp(v) for v in z)
    s.add(_t(74, 122, "final vector", 13, "middle"), _t(74, 140, "of \"sat\"", 12, "middle", "tm", None), s.appear(_nums(14, 154, h, 3, 40, 30, 14), 0, .5),
          s.appear(_t(160, 169, "×", 18, "middle"), 1, .2, 0), _t(324, 84, "one row per known token", 12, "middle", "tm", None),
          _t(446, 84, "logit", 12, "middle", "tm", None), _t(564, 84, "chance", 12, "middle", "tm", None))
    s.glow(3, 184, 98, 530, 40, 6)
    for i, (w, r, k) in enumerate(rows):
        y = 104 + i * 48
        p = exp(z[i]) / tot
        s.add(s.appear(_t(254, y + 14, w, 14, "end") + _nums(266, y, r, k, 40, 28, 13), 1, .4 + i * .5, 0),
              s.appear(_t(446, y + 14, f"{z[i]:.1f}".replace("-", "−"), 16, "middle"), 1, 1.2 + i * .6, 0),
              s.grow(f'<rect class="k{k}" x="500" y="{y + 2}" width="{max(3, 150 * p):.0f}" height="24" rx="5"/>', 2, 500, .3 + i * .4),
              s.appear(_t(508 + max(3, 150 * p), y + 14, f"{p:.0%}" if p > .01 else "0.1%", 14), 2, .9 + i * .4, 0))
    s.add(s.appear(_t(324, 252, "… and about 128,000 more rows", 12, "middle", "tm", None), 1, 2.6, 0))
    for i, (w, bw) in enumerate((("The", 60), ("cat", 60), ("sat", 60))):
        s.add(_box(214 + i * 66, 282, bw, 32, 7, w, 14))
    s.add(s.appear(_box(412, 282, 76, 32, 6, "down", 14), 3, .8, -60), s.appear(_t(500, 298, "← new, now run again", 12.5, cls="tw"), 3, 1.6, 0))
    return s.fig(330, "From vector to word (made-up numbers, real math). The table of rows is called the unembedding matrix")


def every_position():
    """Training: shifted input, a guess at every position, and the error flowing back into the parameters.
    The wrong-guess-then-correct loop follows Jay Alammar's "How GPT3 Works"."""
    s = Scene(5, 6.0)
    _story(s, ["Training text: \"The cat sat down\". The input is the same text\nmoved one place to the right, with a start token in front.",
               "All 4 positions guess their next word at the same time. The\ncausal mask makes it fair: nobody can see the answer.",
               "Compare with the real next word. The lower the chance the\nmodel gave it, the bigger the loss.",
               "Send the error back through the model and nudge every\nparameter a tiny bit, so the right words get likelier.",
               "Try again: every chance went up and the loss went down.\nRepeat with billions of texts, and it learns the language."])
    cx = [206 + i * 142 for i in range(4)]
    inp, tgt, top = ["<BOS>", "The", "cat", "sat"], ["The", "cat", "sat", "down"], ["A", "dog", "ran", "down"]
    pr, after = [.05, .10, .30, .50], [.09, .18, .42, .62]
    loss = [-log(v) for v in pr]
    for y, a, b in ((99, "input", "what it sees"), (199, "top guess", "its favorite word"), (247, "answer", "real next word"), (297, "loss", "how wrong"), (347, "next try", "chance for the answer")):
        s.add(_t(16, y - 8, a, 13.5), _t(16, y + 9, b, 11, cls="tm", weight=None))
    s.add(_box(140, 134, 556, 32, 3, "", rx=8), s.during(_t(418, 150, "transformer: all positions at once", 13.5, "middle"), 1, 2, .3),
          s.during(_box(140, 134, 556, 32, 5, "↻ nudging every parameter", 13.5, rx=8), 3, 3, 1.4), s.during(_t(418, 150, "transformer, slightly better", 13.5, "middle"), 4, 4, .3))
    for i in range(4):
        x, ok = cx[i], top[i] == tgt[i]
        s.add(s.appear(_box(x - 62, 82, 124, 32, 4 if i == 0 else 7, inp[i], 14), 0, 1.4 + i * .2, 0), s.appear(_box(x - 62, 230, 124, 32, 6, tgt[i], 14), 0, .3, 0),
              s.draw(f"M{x},115 V131", 1, 7, .5, .3, width=2, arrow=True), s.draw(f"M{x},167 V182", 1, 7, 1.1, .3, width=2, arrow=True),
              s.appear(_t(x, 199, f"{top[i]}  {'✓' if ok else '✗'}", 15, "middle"), 1, 1.5 + i * .2, 0),
              f'<rect class="k0" x="{x - 62}" y="284" width="84" height="24" rx="5"/>',
              s.grow(f'<rect class="k5" x="{x - 62}" y="284" width="{28 * loss[i]:.0f}" height="24" rx="5"/>', 2, x - 62, .4 + i * .4),
              s.appear(_t(x + 28, 296, f"{loss[i]:.1f}", 14), 2, 1.0 + i * .4, 0),
              s.appear(_t(x, 347, f"{pr[i]:.0%} → {after[i]:.0%}", 14, "middle"), 4, .8 + i * .3, 0))
    s.add(s.draw("M680,296 H708 V150 H700", 3, 5, .3, 1.0, width=4, arrow=True),
          s.appear(_t(418, 378, f"average loss {sum(loss) / 4:.1f} → {-sum(log(v) for v in after) / 4:.1f}", 14, "middle", "tw"), 4, 2.4, 0))
    return s.fig(394, "How an LLM learns from one text (example chances; a real nudge is much smaller). Loss = −ln(chance given to the right word)")


def moe():
    """Mixture of experts: the router scores every expert, and only the best two run.
    The scores-then-pick picture follows Maarten Grootendorst's visual guide."""
    s = Scene(4, 6.0)
    _story(s, ["MoE swaps the layer's one MLP for many (here 8), called experts.\nA small router gives every expert a score for this token.",
               "Only the best 2 run. The other 6 do nothing at all. The two\nresults are mixed, 70% to 30%, in line with their scores.",
               "Another token gets other scores, and so other experts.\nThis choice is made again in every layer.",
               "So the model can store a lot of knowledge, while each token only\npays for a small part of it. All experts still need memory."])
    ex = [46 + i * 90 for i in range(8)]
    s.add(_box(290, 122, 140, 32, 3, "router", 15), _t(16, 180, "score", 12, cls="tm", weight=None))
    for i in range(8):
        s.add(_box(ex[i] - 40, 240, 80, 38, 7, "", rx=8), f'<line class="ax" x1="{ex[i] - 28}" y1="232" x2="{ex[i] + 28}" y2="232"/>',
              s.during(_t(ex[i], 259, f"expert {i + 1}", 12.5, "middle", "tm"), 0, 3))
    for first, last, tok, sc, picks, run in ((0, 1, "cat", (6, 42, 5, 9, 18, 7, 5, 8), (1, 4), 1), (2, 3, "def", (6, 5, 36, 7, 8, 6, 8, 24), (2, 7), 2)):
        s.add(s.during(_box(310, 68, 100, 30, 4, tok, 15) + f'<path class="v7" style="stroke-width:2" fill="none" d="M360,99 V118" marker-end="url(#{s.uid})"/>', first, last, .3))
        for i, v in enumerate(sc):
            s.add(s.during(f'<rect class="k3" x="{ex[i] - 20}" y="{232 - v:.0f}" width="40" height="{v}" rx="3"/>' + _t(ex[i], 223 - v, f"{v}%", 12, "middle"), first, last, 1.0 + i * .12))
        tot = sum(sc[e] for e in picks)
        for n, e in enumerate(picks):
            s.add(s.during(f'<rect class="k6" x="{ex[e] - 40}" y="240" width="80" height="38" rx="8" style="stroke-width:3"/>' + _t(ex[e], 259, f"expert {e + 1}", 12.5, "middle") + _t(ex[e], 293, f"× {sc[e] / tot:.0%}", 14, "middle", "tw"),
                           run, last, (.6 if run == 1 else 2.6) + n * .5))
    for y, name, v, k, txt in ((314, "stored", 47, 7, "47 billion parameters"), (344, "used per token", 13, 6, "13 billion")):
        s.add(_t(130, y + 11, name, 13, "end"), s.grow(f'<rect class="k{k}" x="142" y="{y}" width="{v * 8}" height="22" rx="5"/>', 3, 142, .4 + (y > 320) * .8),
              s.appear(_t(152 + v * 8, y + 11, txt, 13), 3, 1.2 + (y > 320) * .8, 0))
    return s.fig(380, "Mixture of experts (example scores). The bars at the bottom are Mixtral 8x7B: 8 experts per layer, 2 used per token")


def kv_cache():
    """Chapter 5: the attention math without and with the cache, one picture that changes in place.
    The side-by-side matrix layout follows João Lages' "KV Caching Explained"."""
    words, after = ["The", "cat", "sat", "down"], ["cat", "sat", "down", "."]
    scores = [[100], [30, 70], [10, 65, 25], [5, 20, 60, 15]]   # same head as causal_mask()
    n = len(words)
    s = Scene(n, 7.0)
    NEW, AGAIN, SAVED = 6, 5, 3
    ch, cw = 26, 38                                  # cell height and width
    xq, xk, xs, xv, xo, xn = 14, 100, 276, 452, 548, 650
    wq, wv, wo = 66, 74, 70

    def cell(x, y, w, k, label, h=ch - 3):
        return _box(x, y, w, h, k, label, 12, rx=5)

    def key(r, top, k, label):
        return _box(xk + r * cw, top, cw - 3, n * ch - 3, k, label, 12, rx=5)

    for i, text in enumerate([
            "Nothing is saved yet, so both sides do the same work.",
            "Top: \"The\" is computed again, with the same result as before.\nBottom: its key and value come from the cache. Only \"cat\" is new.",
            "Top: the red, repeated work grows.\nBottom: still only one new token to compute, \"sat\".",
            "Both sides find the same next token. Tokens computed so far:\n1 + 2 + 3 + 4 = 10 without the cache, 1 + 1 + 1 + 1 = 4 with it."]):
        s.add(s.during(_box(14, 10, 92, 40, 4, f"Step {i + 1} of {n}", 13.5) + _text(122, 30, text, 13.5, anchor="start", weight="600", lh=19), i, i))

    tops = (108, 278)
    for sec, (top, name) in enumerate(zip(tops, ("Without cache", "With KV cache"))):
        s.add(f'<rect class="k{(AGAIN, SAVED)[sec]} dash" x="6" y="{top - 44}" width="708" height="{n * ch + 54}" rx="12"/>',
              _t(16, top - 29, name, 14))
        for x, w, lab in ((xq, wq, "query"), (xk, n * cw, "keys"), (xs, n * cw, "scores"), (xv, wv, "values"), (xo, wo, "result"), (xn, 56, "next")):
            s.add(_t(x + w / 2, top - 10, lab, 11.5, "middle", "tm", None))
        for x, sym in ((xk - 10, "×"), (xs - 14, "="), (xv - 14, "×"), (xo - 11, "=")):
            s.add(_t(x, top + n * ch / 2 - 1, sym, 16, "middle"))
        for r in range(n):                           # faint empty slots, so nothing jumps around
            s.add(cell(xq, top + r * ch, wq, 0, ""), key(r, top, 0, ""), cell(xv, top + r * ch, wv, 0, ""), cell(xo, top + r * ch, wo, 0, ""))
            s.add("".join(cell(xs + c * cw, top + r * ch, cw - 3, 0, "") for c in range(r + 1)))

    def row_scores(r, top, k):
        return "".join(cell(xs + c * cw, top + r * ch, cw - 3, k, f"{v}%") for c, v in enumerate(scores[r]))

    def answer(i, top):
        y = top + i * ch
        return (f'<path class="v7" style="stroke-width:2" fill="none" d="M{xo + wo + 2},{y + 11} H{xn - 3}" marker-end="url(#{s.uid})"/>'
                + _box(xn, y - 3, 56, 28, 4, after[i], 13, rx=7))

    top = tops[0]
    for i in range(n):                               # without: every row is computed in every step
        for r in range(i + 1):
            y, k = top + r * ch, NEW if r == i else AGAIN
            s.add(s.during(cell(xq, y, wq, k, words[r]) + key(r, top, k, words[r]) + cell(xv, y, wv, k, words[r]), i, i, .8 + r * .5),
                  s.during(row_scores(r, top, k), i, i, 1.4 + i * .5 + r * .4),
                  s.during(cell(xo, y, wo, k, words[r]), i, i, 1.8 + i * .9 + r * .1))
        s.add(s.during(answer(i, top), i, i, 2.3 + i * 1.0),
              s.during(_t(704, top - 29, f"computes {i + 1} token{'s' * (i > 0)}" + (f", {i} of them again" if i > 1 else ", 1 of them again" if i else ""), 13, "end"), i, i, .3))

    top = tops[1]
    for r in range(n):                               # with: a row is computed once, then its key and value stay
        y = top + r * ch
        s.add(s.during(cell(xq, y, wq, NEW, words[r]) + key(r, top, NEW, words[r]) + cell(xv, y, wv, NEW, words[r]), r, r, .8),
              s.during(row_scores(r, top, NEW), r, r, 1.4),
              s.during(cell(xo, y, wo, NEW, words[r]), r, r, 1.9),
              s.during(answer(r, top), r, r, 2.3),
              s.during(_t(704, top - 29, "computes 1 token" + (f", reads {r} from the cache" if r else ""), 13, "end"), r, r, .3))
        if r < n - 1:
            skip = "".join(_t(x + w / 2, y + 11, "skip", 11.5, "middle", "tm", None) for x, w in ((xq, wq), (xo, wo)))
            s.add(s.during(key(r, top, SAVED, f"💾\n{words[r]}") + cell(xv, y, wv, SAVED, f"💾 {words[r]}") + skip, r + 1, n - 1))

    for x, k, lab in ((110, NEW, "computed for the first time"), (318, AGAIN, "computed again: wasted"), (500, SAVED, "read from the cache")):
        s.add(f'<rect class="k{k}" x="{x}" y="406" width="16" height="16" rx="4"/>', _t(x + 23, 414, lab, 12.5, weight=None))
    return s.fig(434, "Four turns of the loop for one attention head, writing one token per turn (example scores). "
                      "Use the Step buttons to move at your own speed")


def head_sharing():
    """Chapter 5: MHA, GQA and MQA side by side; keys and values slide together to be shared, then the cache fills.
    The three-column layout follows Figure 2 of the GQA paper (Ainslie et al., 2023)."""
    s = Scene(5, 6.0)
    Q, K, V = 1, 4, 2                                 # one color per role, everywhere
    colw, bw, gap = 228, 48, 53
    cols = [6, 246, 486]
    yv, yk, yq = 126, 162, 238
    for i, text in enumerate([
            "4 heads read the same text. Each head asks its own question (Q).\nAll three designs start exactly like this.",
            "MHA: every head also gets its own key (K) and value (V).\nNothing is shared.",
            "GQA: take MHA and merge the K and V boxes in pairs.\nHeads 1 and 2 share one pair, heads 3 and 4 share the other.",
            "MQA: merge all of them. The 4 heads still ask 4 different\nquestions, but they all read the same single K and V.",
            "Every token's K and V must be saved in the KV cache.\nFewer K and V boxes per token = a smaller cache."]):
        s.add(s.during(_box(14, 10, 92, 40, 4, f"Step {i + 1} of 5", 13.5) + _text(122, 30, text, 13.5, anchor="start", weight="600", lh=19), i, i))

    def boxes(x):
        return _box(x, yv, bw, 30, V, "V", 14, rx=6) + _box(x, yk, bw, 30, K, "K", 14, rx=6)

    for c, (name, sub, groups) in enumerate((("MHA", "nobody shares", 4), ("GQA", "pairs share", 2), ("MQA", "everyone shares", 1))):
        x0, step, size = cols[c], c + 1, 4 // groups
        hx = [x0 + 10 + h * gap for h in range(4)]
        s.glow(step, x0, 64, colw, 246, 7)
        s.add(f'<rect class="k7 dash" x="{x0}" y="64" width="{colw}" height="412" rx="12"/>',
              _t(x0 + colw / 2, 84, name, 17, "middle", weight="800"), _t(x0 + colw / 2, 105, sub, 12.5, "middle", "tm", None))
        t0 = step * s.step
        for h in range(4):
            g = h // size
            target = sum(hx[g * size:(g + 1) * size]) / size
            leader = h % size == 0
            away = f"transform:translate({hx[h] - target:.1f}px,0)"
            merge = t0 + (.3 if size == 1 else 2.0)
            end = "opacity:1" if leader else "opacity:0"
            frames = [(0, "opacity:0;" + away), (t0 + .3, "opacity:0;" + away), (t0 + .7, "opacity:1;" + away)]
            if size > 1:
                frames += [(merge, "opacity:1;" + away), (merge + 1.1, "opacity:1;transform:none"), (merge + 1.2, end + ";transform:none")]
            frames += [(s.total - .4, end + ";transform:none"), (s.total, "opacity:0;transform:none")]
            moving = s.animate(boxes(target), frames)
            s.add(moving if leader else moving.replace("<g ", '<g opacity="0" ', 1))
            s.add(s.draw(f"M{hx[h] + bw / 2},{yq - 2} L{target + bw / 2:.1f},{yk + 33}", step, 1, .9 if size == 1 else 3.3, .6, width=2),
                  s.appear(_box(hx[h], yq, bw, 30, Q, f"Q{h + 1}", 14, rx=6)
                           + _t(hx[h] + bw / 2, yq + 42, ("who?", "did what?", "which?", "before?")[h], 11.5, "middle", "tm", None), 0, .3 + h * .5))
        s.add(s.appear(_t(x0 + colw / 2, 298, f"4 questions, {groups} K, {groups} V", 13, "middle", "tw"), step, 1.6 if size == 1 else 4.0, 0))

        s.add(f'<line class="ax" x1="{x0 + 10}" y1="314" x2="{x0 + colw - 10}" y2="314"/>', _t(x0 + colw / 2, 331, "💾 saved in the KV cache", 12.5, "middle"))
        for r, w in enumerate(("The", "cat", "sat")):
            y = 346 + r * 29
            s.add(_t(x0 + 38, y + 12, w, 12.5, "end", weight=None))
            for b in range(8):                        # K boxes, then V boxes; unused slots stay empty
                bx = x0 + 46 + b * 22
                s.add(_box(bx, y, 19, 24, 0, "", rx=4))
                if b < 2 * groups:
                    s.add(s.appear(_box(bx, y, 19, 24, K if b < groups else V, "K" if b < groups else "V", 11, rx=4), 4, .4 + r * 1.1 + b * .06, 0))
        s.add(s.appear(_t(x0 + colw / 2, 444, f"{2 * groups} boxes per token", 13, "middle"), 4, 3.6, 0),
              s.appear(_t(x0 + colw / 2, 463, ("full size", "2× smaller", "4× smaller")[c], 13, "middle", "tw"), 4, 4.0, 0))
    for x, k, lab in ((76, Q, "Q = what a head asks"), (270, K, "K = what a word is about"), (490, V, "V = what a word passes on")):
        s.add(f'<rect class="k{k}" x="{x}" y="490" width="16" height="16" rx="4"/>', _t(x + 23, 498, lab, 12.5, weight=None))
    return s.fig(516, "Same questions, fewer notes. The question words are only labels: real heads learn for themselves what to look for")


def lost_in_middle():
    """Chapter 5: 40 pages against 5 passages."""
    s = Scene(4)
    ys, H = s.rows([86, 118, 86, 70], 36)
    x0, step = 254, 11
    y = ys[0][0]
    s.panel(0, *ys[0], 7, "Send the whole policy", "40 pages, about 30,000 tokens\nfor every question. The answer\nis on page 20.")
    for i in range(40):
        s.add(f'<rect class="k{4 if i == 19 else 7}" x="{x0 + i * step}" y="{y + 16}" width="8" height="30" rx="2"/>')
    s.add(_t(x0 + 19 * step + 4, y + 64, "▲ page 20: \"10 days\"", 12.5, "middle", "tw"))
    s.wire(MID, y + 88, ys[1][0] - 2)

    y = ys[1][0]
    s.panel(1, *ys[1], 5, "The middle gets lost", "The model uses the start and the\nend best (tall bars). Page 20 is in\nthe weak zone, so it answers\nwrong, slowly and at high cost.")
    bars = ""
    for i in range(40):
        h = 12 + 44 * abs((i - 19.5) / 19.5) ** 2
        bars += f'<rect class="k{5 if i == 19 else 1}" x="{x0 + i * step}" y="{y + 70 - h:.1f}" width="8" height="{h:.1f}" rx="2"/>'
    s.add(s.grow(bars, 1, x0, .2), s.appear(_t(MID, y + 95, "🤖 \"The policy doesn't say.\"  ✗", 14, "middle"), 1, 1.4, 0))

    y = ys[2][0]
    s.panel(2, *ys[2], 2, "Send 5 passages instead", "Only the relevant text, about\n2,000 tokens, with the best\npassage last.")
    for i in range(5):
        s.add(s.appear(_box(254 + i * 89, y + 16, 82, 32, 4 if i == 4 else 2, "best" if i == 4 else f"passage {i + 1}", 12.5), 2, .2 + i * .25))
    s.add(_t(651, y + 65, "▲ right before the question", 12.5, "middle", "tw").replace('text-anchor="middle"', 'text-anchor="end"').replace('x="651"', 'x="698"'))
    s.wire(MID, y + 88, ys[3][0] - 2)

    y = ys[3][0]
    s.panel(3, *ys[3], 6, "Now it finds the fact", "Faster, cheaper, and it can\nname its source.")
    s.add(s.appear(_t(MID, y + 36, "🤖 \"10 days [hr-7.5]\"  ✓", 16, "middle"), 3, .4, 0))
    return s.fig(H, "Fewer, better passages beat a giant prompt (the bar heights illustrate the effect, they are not measurements)")


def meaning_map():
    """Chapter 6: sentences become arrows; angles compare them. Angles are true to the vectors used."""
    s = Scene(3)
    ys, H = s.rows([134, 190, 150], 36)
    sents = [("\"reset my password\"", 27.9, .962, 1), ("\"I forgot my login\"", 40.6, .922, 2), ("\"printer is jammed\"", 126.3, .930, 5)]

    def arrow(ox, oy, deg, r, k, step, delay):
        ex, ey = ox + r * cos(radians(deg)), oy - r * sin(radians(deg))
        return s.draw(f"M{ox},{oy} L{ex:.1f},{ey:.1f}", step, k, delay, .7, arrow=True), ex, ey

    y = ys[0][0]
    s.panel(0, *ys[0], 7, "Three sentences", "The first two mean nearly the\nsame but share only the word\n\"my\". The third is about\nsomething else.")
    for i, (t, _, _, k) in enumerate(sents):
        s.add(s.appear(_chip(MID, y + 12 + i * 38, t, k, 230, 33, 14), 0, .1 + i * .5))
    s.wire(MID, y + 136, ys[1][0] - 2)

    y = ys[1][0]
    s.panel(1, *ys[1], 3, "Each becomes an arrow", "An embedding model turns each\nsentence into a vector. Here it\nhas 2 numbers so we can draw\nit; real ones have hundreds.")
    ox, oy, R = 460, y + 168, 150
    s.add(f'<line class="ax" x1="{ox - 180}" y1="{oy}" x2="{ox + 220}" y2="{oy}"/><line class="ax" x1="{ox}" y1="{oy}" x2="{ox}" y2="{y + 14}"/>')
    for i, (t, deg, r, k) in enumerate(sents):
        g, ex, ey = arrow(ox, oy, deg, r * R, k, 1, .2 + i * .7)
        dx, dy, anc = [(-14, 24, "start"), (-34, -14, "start"), (-34, -14, "middle")][i]
        s.add(g, s.appear(_t(ex + dx, ey + dy, t, 12.5, anc), 1, .7 + i * .7, 0))
    s.wire(MID, y + 192, ys[2][0] - 2)

    y = ys[2][0]
    s.panel(2, *ys[2], 6, "Compare the angles", "Cosine similarity: how much do\ntwo arrows point the same way?\nSmall angle = same meaning.")
    for i, (cx, other, txt, verdict, k) in enumerate([(330, 1, "0.98", "same meaning ✓", 6), (590, 2, "−0.15", "different topic ✗", 5)]):
        base, d = y + 96, .2 + i * 1.2
        a1, a2 = sents[0][1], sents[other][1]
        s.add(arrow(cx, base, a1, 78, 1, 2, d)[0], arrow(cx, base, a2, 78, sents[other][3], 2, d)[0])
        p, q = [(cx + 38 * cos(radians(a)), base - 38 * sin(radians(a))) for a in (a1, a2)]
        s.add(s.draw(f"M{p[0]:.1f},{p[1]:.1f} A38,38 0 0 0 {q[0]:.1f},{q[1]:.1f}", 2, 4, d + .7, .5),
              s.appear(_t(cx, y + 114, txt, 17, "middle") + _t(cx, y + 134, verdict, 12.5, "middle", "tm", None), 2, d + .9, 0))
    return s.fig(H, "Same meaning → arrows point the same way, even with different words. Different topic → wide angle")


def matryoshka():
    """Chapter 6: cutting vectors shorter, drawn to scale."""
    s = Scene(3)
    ys, H = s.rows([86, 86, 86], 14)
    full, x0 = 440, 254
    for i, (n, num, gb, k, why) in enumerate([
            ("Store all the numbers", 3072, "12.3 GB", 5, "1,000,000 vectors × 3,072\nnumbers × 4 bytes each."),
            ("Keep the first 1,024", 1024, "4.1 GB", 4, "Cut the tail off every vector:\na third of the storage."),
            ("Keep the first 256", 256, "1.0 GB", 6, "12× smaller. It works because\nMatryoshka training packs the\nmain meaning into the front.")]):
        y = ys[i][0]
        s.panel(i, *ys[i], k, n, why)
        w = full * num / 3072
        s.add(f'<rect class="k0 dash" x="{x0}" y="{y + 14}" width="{full}" height="26" rx="5"/>',
              s.grow(f'<rect class="k{k}" x="{x0}" y="{y + 14}" width="{w:.1f}" height="26" rx="5"/>', i, x0, .2),
              s.appear(_t(x0, y + 62, f"{num:,} numbers  →  {gb}", 14.5), i, .8, 0))
    return s.fig(H, "Storage for a million embeddings. Matryoshka embeddings let you keep only the first 256 numbers and lose little quality")


def effort_ladder():
    """Chapter 7: cheapest fix first."""
    s = Scene(4)
    ys, H = s.rows([78] * 4, 14)
    for i, (title, why, v, k, time, fixes) in enumerate([
            ("Prompting / few-shot", "Tell it what to do and show a\nfew examples. Always try first.", 1, 6, "hours", "Fixes: unclear task, wrong format"),
            ("RAG / tool calling", "Hand it the right document, or\nlet it ask your systems.", 3, 2, "days to weeks", "Fixes: missing facts, live data"),
            ("Fine-tuning with LoRA", "Send it on a course, so its\nhabits change.", 6, 4, "weeks + labeled data", "Fixes: tone or habits that prompting can't"),
            ("Training from scratch", "Raise a new worker from zero.\nAlmost never the answer.", 10, 5, "months, huge budget", "Only when no existing model can work")]):
        y = ys[i][0]
        s.panel(i, *ys[i], k, title, why)
        w = 27 * v
        s.add(s.grow(f'<rect class="k{k}" x="254" y="{y + 14}" width="{w}" height="22" rx="5"/>', i, 254, .2),
              s.appear(_t(254 + w + 9, y + 25, time, 13), i, .8, 0),
              _t(254, y + 57, fixes, 12.5, cls="tm", weight=None))
    return s.fig(H, "Relative effort. Climb only as high as your measurements say you need")


def confusion():
    """Chapter 8: 1,000 tickets sorted into four boxes, then two ratios."""
    s = Scene(4)
    ys, H = s.rows([70, 150, 86, 86], 36)
    y = ys[0][0]
    s.panel(0, *ys[0], 7, "1,000 real tickets", "We know the truth: 100 need the\nfix and 900 don't.")
    s.add(_chip(370, y + 17, "100 really need it", 6, 190), _chip(585, y + 17, "900 really don't", 7, 190))
    s.wire(MID, y + 72, ys[1][0] - 2)

    y = ys[1][0]
    s.panel(1, *ys[1], 1, "The model says yes or no", "Compare its answer with the\ntruth. Every ticket lands in one\nof four boxes.\n🟢 right yes    🔴 false alarm\n🟡 missed yes  ⚪ right no")
    cols = (430, 610)
    s.add(_t(cols[0], y + 17, "Model said yes", 12.5, "middle"), _t(cols[1], y + 17, "Model said no", 12.5, "middle"),
          _t(290, y + 56, "Really\nyes", 12.5, "middle"), _t(290, y + 112, "Really\nno", 12.5, "middle"))
    for i, (cx, r, t, k) in enumerate([(cols[0], 0, "TP = 90", 6), (cols[1], 0, "FN = 10", 4), (cols[0], 1, "FP = 30", 5), (cols[1], 1, "TN = 870", 7)]):
        s.add(s.appear(_chip(cx, y + 32 + r * 56, t, k, 166, 48, 16), 1, .2 + i * .5))
    s.wire(MID, y + 152, ys[2][0] - 2)

    u, x0 = 3.5, 262
    for st, title, why, bad, k, label, res in [
            (2, "Precision: the yes column", "When it says yes, is it right?\n90 right out of 120 yeses.", 30, 5, "30 false", "90 ÷ (90 + 30) = 75%"),
            (3, "Recall: the really-yes row", "Did it find all the real ones?\n90 found out of 100.", 10, 4, "10", "90 ÷ (90 + 10) = 90%")]:
        y = ys[st][0]
        s.panel(st, *ys[st], 6, title, why)
        s.add(s.grow(_box(x0, y + 12, 90 * u, 30, 6, "90 right", 13, rx=5), st, x0, .2),
              s.grow(_box(x0 + 90 * u + 2, y + 12, bad * u, 30, k, label, 13, rx=5), st, x0 + 90 * u + 2, 1.0),
              s.appear(_t(MID, y + 64, res, 15, "middle"), st, 1.7, 0))
    return s.fig(H, "Confusion matrix for 1,000 tickets: 100 really need the fix. Precision and recall read the same table in two directions")


def threshold():
    """Chapter 8: slide the threshold, watch precision and recall trade places."""
    s = Scene(2)
    ys, H = s.rows([146, 146], 14)
    x0, w = 300, 350
    for i, (t, k, p, r, title, why, note) in enumerate([
            (.5, 4, 75, 90, "Threshold 0.5: easy yes", "Yes when at least 50% sure.\nIt finds most real cases, but\nraises many false alarms.", "30 wrong fixes · 10 tickets go to humans"),
            (.9, 6, 98, 60, "Threshold 0.9: strict yes", "Yes only when 90% sure. Almost\nevery yes is right, but more real\ncases are missed. Good when a\nwrong fix is expensive.", "1 wrong fix · 40 tickets go to humans")]):
        y = ys[i][0]
        s.panel(i, *ys[i], k, title, why)
        kx = x0 + w * t
        knob = f'<line class="mk" x1="{kx}" y1="{y + 12}" x2="{kx}" y2="{y + 38}"/><circle class="v4 knob" cx="{kx}" cy="{y + 25}" r="8"/>'
        s.add(f'<line class="ax" x1="{x0}" y1="{y + 25}" x2="{x0 + w}" y2="{y + 25}" style="stroke-width:4"/>',
              _t(x0 - 10, y + 25, "0", 12, "end", "tm"), _t(x0 + w + 10, y + 25, "1", 12, "start", "tm"),
              s.slide(knob, i, -.4 * w, .1) if i else knob)
        s.bar(i, y + 50, "precision", p, k, f"{p}%", maxv=100, delay=.8)
        s.bar(i, y + 80, "recall", r, k, f"{r}%", maxv=100, delay=1.2)
        s.add(s.appear(_t(MID, y + 125, note, 13, "middle", "tw"), i, 1.8, 0))
    return s.fig(H, "Raising the threshold: wrong fixes drop from 30 to 1, but 40 tickets go to humans instead of 10")


def data_split():
    """Chapter 9: one pile of examples, three jobs."""
    s = Scene(3)
    ys, H = s.rows([78] * 3, 14)
    for i, (title, why, a, b, k, txt) in enumerate([
            ("Training set: learn", "Like the exercises a student\npractices with.", 0, 16, 1, "80%: the model learns from these"),
            ("Validation set: tune", "Like a practice test: check\nprogress and pick settings.", 16, 18, 4, "10%: never learned from"),
            ("Test set: report", "Like the real exam: taken once,\nat the very end.", 18, 20, 6, "10%: the final honest score, used once")]):
        y = ys[i][0]
        s.panel(i, *ys[i], k, title, why)
        for j in range(20):
            sq = lambda kk: f'<rect class="k{kk}" x="{256 + j * 22}" y="{y + 15}" width="18" height="18" rx="4"/>'
            s.add(sq(0))
            if a <= j < b:
                s.add(s.appear(sq(k), i, .2 + (j - a) * .07))
        s.add(_t(256, y + 56, txt, 13))
    return s.fig(H, "The same pile of examples, split three ways (1 square = 5%). Never tune anything on the test set, or its score stops being honest")


def overfitting():
    """Chapter 9: two loss curves drawn epoch by epoch."""
    s = Scene(3)
    H, top, bottom = 330, 34, 270
    train, val = [1.20, .80, .55, .35, .20], [1.25, .95, .88, .93, 1.05]
    X = lambda i: 300 + i * 92
    Y = lambda v: bottom - (bottom - top) * v / 1.3
    s.note(0, 8, 6, "Both losses fall", "Epochs 1 to 3: the model learns\npatterns that also work on\nexamples it has never seen.")
    s.note(1, 114, 5, "Then they split", "Epochs 4 and 5: training loss\nstill falls, but validation loss\nrises. It is now memorizing:\noverfitting.")
    s.note(2, 226, 4, "Keep the best version", "Early stopping goes back to\nepoch 3, where validation loss\nwas lowest (0.88).")
    s.frame(8, H - 16, 7)
    s.glow(0, X(0) - 14, top - 14, X(2) - X(0) + 28, bottom - top + 14, 6)
    s.glow(1, X(2) + 16, top - 14, X(4) - X(2) + 0, bottom - top + 14, 5)
    s.add(f'<line class="ax" x1="{X(0) - 20}" y1="{bottom}" x2="{X(4) + 24}" y2="{bottom}"/><line class="ax" x1="{X(0) - 20}" y1="{top - 14}" x2="{X(0) - 20}" y2="{bottom}"/>')
    s.add(_t(262, (top + bottom) / 2, "loss", 12, "middle", "tm", None))
    s.add(*(_t(X(i), bottom + 18, f"epoch {i + 1}", 12, "middle", "tm", None) for i in range(5)))
    for vals, k, up in ((train, 1, 17), (val, 5, -14)):
        for i, v in enumerate(vals):
            st, d = (0, .2 + (i - 1) * 1.1) if i < 3 else (1, .2 + (i - 3) * 1.1)
            dot = f'<circle class="k{k}" cx="{X(i)}" cy="{Y(v):.1f}" r="4.5"/>' + _t(X(i) + (0 if i != 2 else -18 if k == 1 else 20), Y(v) + (17 if i == 2 else up), f"{v:.2f}", 11.5, "middle")
            if i:
                s.add(s.draw(f"M{X(i - 1)},{Y(vals[i - 1]):.1f} L{X(i)},{Y(v):.1f}", st, k, d, .8), s.appear(dot, st, d + .6, 0))
            else:
                s.add(dot)
    for x, k, t in ((330, 1, "training loss"), (500, 5, "validation loss")):
        s.add(f'<line class="v{k}" x1="{x}" y1="{bottom + 39}" x2="{x + 24}" y2="{bottom + 39}"/>', _t(x + 32, bottom + 39, t, 12.5, weight=None))
    s.add(s.appear(f'<line class="mk" x1="{X(2)}" y1="{top - 10}" x2="{X(2)}" y2="{bottom}"/>' + _t(X(2) + 6, top, "★ best: keep epoch 3", 13, cls="tw"), 2, .3, 0))
    return s.fig(H, "Watch the gap between the two lines. The best model is the one from epoch 3, not the last one")
