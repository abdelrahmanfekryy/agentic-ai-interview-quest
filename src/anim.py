"""Animated, self-explanatory SVG scenes for the study notebooks (CSS animations, no libraries).

A Scene is a numbered story, top to bottom: the left column says what happens in each step, the right column
shows it on one concrete example. The base styles are the finished picture, so the scene still
makes sense with animations turned off; keyframes only describe how each part gets there.
app.js starts a scene when it scrolls into view and handles its pause and replay buttons.
"""
from html import escape
from math import cos, radians, sin

from svg import W, _arrow_defs, _box, _text, _uid

STEP = 3.0   # seconds per step
HOLD = 4.0   # seconds the finished picture stays before looping
LEFT = 236   # width of the explanation column


class Scene:
    def __init__(self, steps):
        self.n = steps
        self.uid = _uid()
        self.total = steps * STEP + HOLD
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
        t = step * STEP + delay
        hid, on = f"opacity:0;transform:translate(0,{dy}px)", "opacity:1;transform:none"
        return self.animate(content, [(0, hid), (t, hid), (t + .5, on), (self.total - .4, on), (self.total, hid)])

    def slide(self, content, step, dx, delay=0.0):
        """Starts dx to the side and slides into place during a step."""
        t = step * STEP + delay
        a, b = f"transform:translate({dx}px,0)", "transform:none"
        return self.animate(content, [(0, a), (t, a), (t + .9, b), (self.total - .4, b), (self.total, a)])

    def grow(self, content, step, x, delay=0.0):
        """Grows to the right from x during a step (bars)."""
        t = step * STEP + delay
        a, b = [f"transform-origin:{x:.1f}px 0;transform:scaleX({v})" for v in (0, 1)]
        return self.animate(content, [(0, a), (t, a), (t + .9, b), (self.total - .4, b), (self.total, a)])

    def only(self, content, t0, t1):
        """Visible only between two moments; not part of the finished picture."""
        off, on = "opacity:0", "opacity:1"
        return self.animate(content, [(0, off), (t0, off), (t0 + .1, on), (t1, on), (t1 + .1, off), (self.total, off)]
                            ).replace("<g ", '<g opacity="0" ', 1)

    def draw(self, d, step, kind, delay=0.0, dur=.9, width=3, arrow=False):
        """A line that draws itself along path d."""
        t = step * STEP + delay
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
        a, b = step * STEP, (step + 1) * STEP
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
        return (f'\n\n<figure class="nb-fig nb-anim"><svg viewBox="0 0 {W} {h}" role="img" aria-label="{escape(caption)}">'
                f'<style>{style}</style>{_arrow_defs(self.uid).replace('markerWidth="7" markerHeight="7"', 'markerWidth="4" markerHeight="4"')}{"".join(self.body)}</svg>'
                f'<div class="nb-ctl"><button type="button" class="btn ghost small" data-act="fig-pause">⏸ Pause</button>'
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


def _kv(x, y, kind, word, w=106):
    """One token's key and value cards, stacked."""
    return _box(x, y, w, 26, kind, f"🏷 key: {word}", 12.5, rx=6) + _box(x, y + 30, w, 26, kind, f"📦 value: {word}", 12, rx=6)


def kv_cache():
    """Chapter 5: which vectors are saved, who uses them, and why they stay valid."""
    s = Scene(5)
    words = ["The", "cat", "sat", "down"]
    xs = [250 + c * 114 for c in range(4)]
    cx = [x + 53 for x in xs]
    ys, H = s.rows([116, 100, 206, 124, 112], 36)

    y = ys[0][0]
    s.panel(0, *ys[0], 7, "Read the prompt once", "Every token makes a key (\"what\ndo I contain?\") and a value\n(\"what do I pass on?\").")
    for i in range(3):
        s.add(_box(xs[i], y + 10, 106, 30, i + 1, words[i], 15),
              s.appear(_kv(xs[i], y + 48, i + 1, words[i]), 0, .3 + i * .6))
        s.wire(cx[i], y + 118, ys[1][0] - 2, i + 1)

    y = ys[1][0]
    s.panel(1, *ys[1], 6, "Save them", "This shelf in GPU memory is\nthe KV cache. One column per\ntoken, with room for more.")
    s.add(_t(MID, y + 16, "💾 KV cache: 3 tokens saved", 12.5, "middle"))
    for i in range(3):
        s.add(s.appear(_kv(xs[i], y + 32, i + 1, words[i]), 1, .3 + i * .3, -50))
    s.add(f'<rect class="k0 dash" x="{xs[3]}" y="{y + 32}" width="106" height="56" rx="6"/>', _t(cx[3], y + 60, "empty", 12, "middle", "tm", None))
    s.wire(MID, y + 102, ys[2][0] - 2)

    y = ys[2][0]
    s.panel(2, *ys[2], 3, "Guess the next token", "Only the last token, \"sat\", asks\na question: its query. It is\ncompared with every saved key,\nand the scores decide how much\nof each value to mix in.\n\nThe query is not saved: no later\ntoken will ever need it.")
    s.add(s.appear(_box(MID - 125, y + 10, 250, 32, 3, "❓ query of \"sat\": who helps me?", 13), 2, .1))
    for i, v in enumerate((.10, .65, .25)):
        s.add(s.draw(f"M{MID},{y + 43} L{cx[i]},{y + 78}", 2, 3, .5 + i * .3, .5, width=1.5 + 7 * v),
              _box(xs[i], y + 80, 106, 26, i + 1, f"🏷 {words[i]}", 12.5, rx=6),
              s.appear(_t(cx[i], y + 121, f"{v:.0%} of value", 13, "middle"), 2, 1.1 + i * .2, 0))
    s.add(f'<path class="flow v7" d="M{MID},{y + 134} V{y + 155}" marker-end="url(#{s.uid})"/>',
          _t(MID + 14, y + 143, "mix, then the rest of the model", 12, cls="tm", weight=None),
          s.appear(_t(MID - 62, y + 176, "next token:", 13, "end", "tm", None) + _box(MID - 53, y + 161, 106, 32, 4, "down", 15), 2, 2.0))
    s.wire(MID, y + 208, ys[3][0] - 2, 4)

    y = ys[3][0]
    s.panel(3, *ys[3], 4, "Add only the new token", "\"down\" makes one key and one\nvalue, which go in the empty\nslot. The other three are read\nfrom the shelf, not computed.\nThen step 3 runs again, with\n\"down\" asking.")
    s.add(_t(MID, y + 16, "💾 KV cache: 4 tokens saved", 12.5, "middle"))
    for i in range(3):
        s.add(_kv(xs[i], y + 32, i + 1, words[i]),
              s.appear(_t(cx[i], y + 106, "✓ reused", 12.5, "middle", "tm"), 3, .2, 0))
    s.add(s.appear(_kv(xs[3], y + 32, 4, words[3]), 3, .9, -50),
          s.appear(_t(cx[3], y + 106, "⚙ computed", 12.5, "middle", "tw"), 3, 1.3, 0))
    s.wire(MID, y + 126, ys[4][0] - 2)

    y = ys[4][0]
    s.panel(4, *ys[4], 2, "Why old notes stay right", "The causal mask: tokens only look\nback. \"cat\" never sees \"down\", so\nits key and value can't change\nwhen \"down\" arrives.")
    top = y + 52
    for i, w in enumerate(words):
        s.add(_box(xs[i], top, 106, 30, i + 1, w, 15))
    s.add(s.draw(f"M{cx[1] - 14},{top} C{cx[1] - 30},{y + 26} {cx[0] + 30},{y + 26} {cx[0]},{top - 3}", 4, 6, .3, arrow=True),
          s.appear(_t((cx[0] + cx[1]) / 2, y + 20, "✓ can look back", 12.5, "middle"), 4, .6, 0),
          s.draw(f"M{cx[1] + 14},{top} C{cx[1] + 50},{y + 26} {cx[3] - 50},{y + 26} {cx[3]},{top - 3}", 4, 5, 1.2),
          s.appear(_t((cx[1] + cx[3]) / 2, y + 20, "✗ can't look ahead", 12.5, "middle"), 4, 1.6, 0),
          s.appear(_t(cx[1], y + 97, "🔒 unchanged", 12.5, "middle", "tw"), 4, 2.1, 0))
    return s.fig(H, "The KV cache over one turn of the loop, for one attention head (example scores). "
                    "Every head in every layer keeps its own shelf")


def kv_race():
    """Chapter 5: the same four tokens written without and with the cache."""
    s = Scene(5)
    text = ["The", "cat", "sat", "down", "on", "the", "mat"]
    ys, H = s.rows([92] * 4 + [92], 14)
    whys = ["The prompt has 3 tokens. Nothing\nis saved yet, so both sides\ncompute all 3.",
            "Without a cache, the first 3 are\ncomputed again. With it, only\n\"down\" is new.",
            "The red row keeps growing.\nGreen stays at 1 token.",
            "6 tokens computed against 1,\nfor the same answer."]
    x0, cw = LEFT + 84, 49
    for r in range(4):
        y, n = ys[r][0], 3 + r
        s.panel(r, *ys[r], 7, f"To write \"{text[n]}\"", whys[r])
        for row, (label, ry) in enumerate((("no cache", y + 13), ("KV cache", y + 51))):
            s.add(_t(x0 - 8, ry + 14, label, 12.5, "end"))
            for i in range(n):
                fresh = row == 0 or r == 0 or i == n - 1
                b = _box(x0 + i * cw, ry, cw - 4, 28, (5 if row == 0 else 6) if fresh else 7, text[i], 12.5, rx=6)
                delay = .2 + i * .38 if row == 0 or r == 0 else (.6 if fresh else .2)
                s.add(s.appear(b, r, delay, 0))
            work = n if row == 0 or r == 0 else 1
            end = .3 + n * .38 if row == 0 or r == 0 else 1.0
            s.add(s.appear(_t(x0 + 6 * cw + 6, ry + 14, f"{work} computed", 13), r, end, 0))
    y = ys[4][0]
    s.panel(4, *ys[4], 6, "Total computed", "Same four tokens written, 3× less\nwork. The longer the text, the\nbigger the gap.")
    s.bar(4, y + 17, "no cache", 18, 5, "18  (3+4+5+6)", maxv=18, area=240)
    s.bar(4, y + 53, "KV cache", 6, 6, "6  (3+1+1+1)", maxv=18, delay=.5, area=240)
    return s.fig(H, "Red and green: tokens computed, meaning passed through the whole model. "
                    "Grey: read from the cache, not computed")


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
