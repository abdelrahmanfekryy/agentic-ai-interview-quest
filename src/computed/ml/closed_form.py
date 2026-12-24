"""The closed-form solution of linear regression in ten lines, twelve more up to the Moore–Penrose pseudoinverse, and what that does.

A `Proof` is a blackboard: formulas, notes, matrices and lines that appear at a given frame and stay. A part of a
formula can start at the place of an earlier one and travel to its own, so that the reader sees where it comes from.
Colors: blue for the weights β, green for X and what is made from it, orange for the errors e and their SSE.
"""

import numpy as np

from computed.scene import AQUA, AXIS, BLUE, FAINT, INK, ORANGE, SOFT, dots, label, scene, smooth
from computed.tosvg import math_width

X, Y = np.array([1.0, 2, 3, 4]), np.array([3.0, 4, 7, 8])  # the four points of linear-regression-by-hand
SIZE = 17  # height of a formula in pixels
W, T, E = BLUE, AQUA, ORANGE


class Proof:
    """Everything is placed in pixels, measured from the upper left corner of the plot."""

    def __init__(self, width, height=208):
        self.width, self.height, self.things = width, height, []

    def put(self, kind, born, x, y, start=None, **more):
        thing = {"kind": kind, "born": born, "x": x, "y": y, "start": start, **more}
        self.things.append(thing)
        return thing

    def math(self, born, x, y, *parts, size=SIZE):
        """One formula made of colored parts: "tex", (tex, color) or (tex, color, the thing it comes from)."""
        made = []
        for part in parts:
            tex, color, start = (*((part,) if isinstance(part, str) else part), None, None)[:3]
            tex = tex.replace(r"^\top", r"^{\!\!\top\!\!}").replace("^+", r"^{\!\!+\!\!}").replace(r"\frac", r"\dfrac")
            if tex == r"\qquad":  # only space, nothing to draw
                made.append({"x": x, "y": y})
                x += 2 * size
                continue
            made.append(self.put("math", born, x, y, start, text=f"${tex}$", color=color or INK, size=size))
            x += math_width(f"${tex}$", size) + 3.5
        self.end = x + 4  # where a matrix can follow
        return made

    def note(self, born, x, y, text, color=SOFT, bold=False, ha="left"):
        for k, row in enumerate(text.split("\n")):
            self.put("note", born, x, y + 15 * k, text=row, color=color, bold=bold, ha=ha)

    def line(self, born, *points, color=AXIS, width=1.6):
        self.put("line", born, 0, 0, points=np.array(points, float), color=color, width=width)

    def frame(self, born, x, y, w, h, color):
        self.line(born, (x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y), color=color, width=1.8)

    def step(self, k, born, until, y, high):
        """The number of a line, and a light behind it while it is the active one."""
        self.put("light", born, 0, y - high / 2, until=until, high=high)
        self.put("dot", born, 14, y)
        self.put("note", born, 14, y + 4, text=str(k), color="#0b1220", bold=True, ha="center")

    def matrix(self, born, x, y, rows, color=INK, cell=30, high=21, each=0.0):
        """Numbers in square brackets, `y` is the middle. Returns the x where the next thing can start."""
        n, m = len(rows), len(rows[0])
        top, right = y - n * high / 2, x + m * cell + 8
        for edge, turn in ((x, 5), (right, -5)):
            self.line(born, (edge + turn, top), (edge, top), (edge, top + n * high), (edge + turn, top + n * high), color=SOFT)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                shade = color[c] if isinstance(color, list) else color
                at = (born + each * (r * m + c), x + 4 + cell * (c + 0.5), top + high * (r + 0.5))
                if not value.replace("-", "").replace(".", "").isdigit():
                    self.put("math", at[0], at[1] - math_width(f"${value}$", 13) / 2, at[2] + 4, text=f"${value}$", color=shade, size=13)
                else:
                    self.put("note", at[0], at[1], at[2] + 4, text=value.replace("-", "−"), color=shade, bold=False, ha="center")
        return right + 9

    def draw(self, i, ax, title=""):
        for t in self.things:
            alpha = float(np.clip((i - t["born"]) / 4 + 0.25, 0, 1)) if i >= t["born"] else 0.0
            x, y = t["x"], t["y"]
            if t["start"]:  # it travels here from an earlier part
                way = smooth((i - t["born"]) / 8)
                x, y = (a + (b - a) * way for a, b in ((t["start"]["x"], x), (t["start"]["y"], y)))
                alpha = 1.0 if i >= t["born"] else 0.0
            if t["kind"] == "light":
                on = float(np.clip(min(i - t["born"] + 1, t["until"] - i) / 3, 0, 1)) * 0.16
                ax.fill([0, self.width, self.width, 0], [y, y, y + t["high"], y + t["high"]], color=BLUE, alpha=on, zorder=0)
            elif t["kind"] == "dot":
                ax.plot(x, y, "o", color=BLUE, ms=17, alpha=alpha, zorder=3)
            elif t["kind"] == "line":
                ax.plot(*t["points"].T, color=t["color"], lw=t["width"], alpha=alpha, clip_on=False, zorder=2)
            else:
                size = t["size"] if t["kind"] == "math" else 11.5
                ax.text(x, y, t["text"], color=t["color"], alpha=alpha, fontsize=size / 1.15, ha=t.get("ha", "left"),
                        weight="bold" if t.get("bold") else "normal")  # fmt: skip
        label(ax, title, xlim=(0, self.width), ylim=(self.height, 0), ticks=False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.grid(False)


FULL = 646  # width of the blackboard when it stands alone


def numbered(first, last):
    """A tall blackboard with one numbered line per step: the board, the place of a line, and what writes a line."""
    high, begin, each = 67, 4, 24  # height of a line, frame of the first one, frames per line
    p = Proof(680, (last - first + 1) * high + 8)
    at = lambda k: (begin + each * (k - first), 30 + high * (k - first))

    def line(k, *parts, why, sizes=(), size=16):
        """sizes: small notes below the formula, each (number of a part, or (x,)), text and perhaps a color."""
        born, y = at(k)
        p.step(k, born, born + each if k < last else 999, y, high - 3)
        made = p.math(born, 34, y + (2 if sizes else 6), *parts, size=size)
        p.note(born + 5, 428, y + 4 - 7.5 * why.count("\n"), why)
        for x, text, *color in sizes:
            x = made[x]["x"] if isinstance(x, int) else x[0]
            p.put("note", born + 9, x, y + 25, text=text, color=color[0] if color else FAINT, bold=False, ha="left")
        return made

    return p, at, line


@scene("closed-form", frames=241, panels=("2d",))
def closed_form():
    p, at, line = numbered(1, 10)
    a = line(1, r"\hat{y}_i =", (r"\beta_0", W), r"+", (r"\beta_1", W), (r"x_{i1}", T), r"+\;\ldots\;+", (r"\beta_{\text{#}c}", W), (r"x_{i\text{#}c}", T), r"\;=\;", (r"x_i^\top", T), (r"\beta", W),
             why="The prediction for row i: each feature times\nits weight, added up. xᵢ starts with a 1,\nwhich belongs to β₀.",
             sizes=[((34,), "(1 × #c+1) · (#c+1 × 1) = 1 × 1: one number")])
    b = line(2, (r"e_i", E), r"= y_i -", (r"\hat{y}_i", INK, a[0]), r"\;=\; y_i -", (r"x_i^\top", T, a[9]), (r"\beta", W, a[10]),
             why="The error of row i: truth minus prediction.\nLine 1 goes in for ŷᵢ.")
    c = line(3, (r"\mathrm{SSE}", E), r"(", (r"\beta", W), r")\;=\;", r"\sum_{i=1}^{\text{#}r}", (r"e_i^2", E, b[0]), r"\;=\;", r"\sum_{i=1}^{\text{#}r}", (r"(y_i -", INK, b[3]), (r"x_i^\top", T, b[4]), (r"\beta", W, b[5]), r")^2",
             why="The Sum of Squared Errors, one number for\nthe whole model. Squares can't cancel each\nother, and large errors count more.")
    start = lambda: ((r"\mathrm{SSE}", E), r"(", (r"\beta", W), r")\;=\;")
    d = line(4, *start(), r"\|", (r"y", INK, c[8]), r"-", (r"X", T, c[9]), (r"\beta", W, c[10]), r"\|_2^2",
             why="All #r rows at once. y is the column of truths,\nand row i of X is xᵢᵀ. The squared length of\na column is the sum of its squares.",
             sizes=[((34,), "y: #r × 1  |  X: #r × #c+1  |  β: #c+1 × 1  |  y − Xβ: #r × 1")])
    e = line(5, *start(), r"(", (r"y", INK, d[5]), r"-", (r"X", T, d[7]), (r"\beta", W, d[8]), r")^\top", r"(", (r"y", INK, d[5]), r"-", (r"X", T, d[7]), (r"\beta", W, d[8]), r")",
             why="The same as a product: the column of errors\non its side, times itself. That is\ne₁·e₁ + e₂·e₂ + …, for all rows.",
             sizes=[((34,), "(1 × #r) · (#r × 1) = 1 × 1: still one number")])
    f = line(6, *start(), (r"y^\top", INK, e[5]), (r"y", INK, e[11]), r"-", (r"y^\top", INK, e[5]), (r"X", T, e[13]), (r"\beta", W, e[14]), r"-", (r"\beta^\top", W, e[8]), (r"X^\top", T, e[7]), (r"y", INK, e[11]),
             r"+", (r"\beta^\top", W, e[8]), (r"X^\top", T, e[7]), (r"X", T, e[13]), (r"\beta", W, e[14]),
             why="Multiply out, as in (a − b)(a − b). When a\nproduct is put on its side, the order flips:\n(Xβ)ᵀ = βᵀXᵀ.",
             sizes=[(4, "1 × 1"), (7, "1 × 1"), (11, "1 × 1"), (15, "1 × 1")])
    g = line(7, *start(), (r"y^\top", INK, f[4]), (r"y", INK, f[5]), r"-", (r"2", E, f[7]), (r"\beta^\top", W, f[11]), (r"X^\top", T, f[12]), (r"y", INK, f[13]), r"+", (r"\beta^\top", W, f[15]), (r"X^\top", T, f[16]), (r"X", T, f[17]), (r"\beta", W, f[18]),
             why="The two in the middle are the same number:\nβᵀXᵀy is yᵀXβ on its side, and a 1 × 1 table\non its side doesn't change.",
             sizes=[(4, "1 × 1"), (7, "1 × 1, twice"), (12, "1 × 1")])
    h = line(8, r"\nabla_{\!\beta}", *start(), r"-2", (r"X^\top", T, g[9]), (r"y", INK, g[10]), r"+\;2", (r"X^\top", T, g[13]), (r"X", T, g[14]), (r"\beta", W, g[15]), (r"\;=\;0", E),
             why="One slope per weight. yᵀy has no β, so 0.\nβᵀa has the slope a, and βᵀAβ has 2Aβ.\nAt the bottom of the bowl, all slopes are 0.",
             sizes=[((34,), "every part: #c+1 × 1, one slope for each weight")])
    j = line(9, (r"X^\top", T, h[9]), (r"X", T, h[10]), (r"\hat{\beta}", W, h[11]), r"\;=\;", (r"X^\top", T, h[6]), (r"y", INK, h[7]),
             why="Divide by 2 and move one part to the other\nside: the normal equations. The hat marks the\nβ that solves them.",
             sizes=[((34,), "(#c+1 × #c+1) · (#c+1 × 1) = #c+1 × 1")])
    line(10, (r"\hat{\beta}", W, j[2]), r"\;=\;", (r"(", T), (r"X^\top", T, j[0]), (r"X", T, j[1]), (r")^{-1}", T), (r"X^\top", T, j[4]), (r"y", INK, j[5]),
         why="Multiply by the inverse from the left. It exists\nif no column of X can be built from the others.",
         sizes=[((34,), "(#c+1 × #c+1) · (#c+1 × #r) · (#r × 1) = #c+1 × 1")])
    p.frame(at(10)[0] + 10, 27, at(10)[1] - 19, p.end - 24, 30, BLUE)
    return lambda i, board: p.draw(i, board, "From the model to β̂ in ten lines")


@scene("closed-form-pseudoinverse", frames=289, panels=("2d",))
def closed_form_pseudoinverse():
    check_pseudoinverse()
    p, at, line = numbered(11, 22)
    U, V, UT, VT = r"U", r"V", r"U^\top", r"V^\top"
    S, ST, SP = (r"\Sigma", E), (r"\Sigma^\top", E), (r"\Sigma^+", E)
    XP, eq = (r"X^+", T), r"\;=\;"

    a = line(11, (r"\hat{\beta}", W), eq, (r"(X^\top X)^{-1}X^\top", T), r"y", eq, XP, r"y",
             why="Line 10 again. The table in front of y gets\na name: X⁺, the pseudoinverse. This form still\nneeds the inverse. Can we get rid of it?",
             sizes=[((34,), "X⁺ = (XᵀX)⁻¹Xᵀ: #c+1 × #r, one row per weight")])
    b = line(12, (r"X", T), eq, U, S, VT,
             why="Split X: turn · stretch · turn (the SVD, for\nevery X). Turned there and back is where we\nstarted: UᵀU = I and VᵀV = I.",
             sizes=[((34,), "U: #r × #r  |  Σ: #r × #c+1, only the diagonal σ₁, σ₂, …  |  V: #c+1 × #c+1")])
    c = line(13, (r"X^\top X", T, b[0]), eq, (V, INK, b[4]), ST, (UT, INK, b[2]), (U, INK, b[2]), (S[0], E, b[3]), (VT, INK, b[4]), eq, V, ST, S, VT,
             why="Put line 12 in, twice. On its side, the order\nflips: Xᵀ = VΣᵀUᵀ. In the middle, UᵀU is I\nand drops out.",
             sizes=[(4, "= I", E)])
    d = line(14, (r"(X^\top X)^{-1}", T, c[0]), eq, (V, INK, c[9]), (r"(\Sigma^\top\Sigma)^{-1}", E, c[10]), (VT, INK, c[12]),
             why="Undo one after the other. ΣᵀΣ has the squares\nσ₁², σ₂², … on its diagonal, so its inverse has\n1/σ₁², 1/σ₂², …",
             sizes=[((34,), "works only if every σ is larger than 0")])
    e = line(15, (XP[0], T, a[5]), eq, (V, INK, d[2]), (r"(\Sigma^\top\Sigma)^{-1}", E, d[3]), (VT, INK, d[4]), V, ST, UT, eq, V, (r"(\Sigma^\top\Sigma)^{-1}\Sigma^\top", E), UT,
             why="Into line 11: line 14 times Xᵀ = VΣᵀUᵀ.\nNow VᵀV is I and drops out.",
             sizes=[(4, "= I", E)])
    f = line(16, (r"(\Sigma^\top\Sigma)^{-1}\Sigma^\top", E, e[10]), eq, SP, r"\qquad", (r"\sigma_j^+", E), eq, r"\frac{\sigma_j}{\sigma_j^2}", eq, r"\frac{1}{\sigma_j}",
             why="On the diagonal, σ/σ² is just 1/σ. So Σ⁺ is Σ\non its side, with 1/σ instead of σ. For σ = 0\nwe now say: σ⁺ = 0. This is the key step.")
    g = line(17, (XP[0], T, e[0]), eq, (V, INK, e[9]), (SP[0], E, f[2]), (UT, INK, e[11]),
             why="The Moore–Penrose pseudoinverse. No inverse\nof a table is left, only 1/σ of numbers that\naren't 0. So it exists for every X.",
             sizes=[((40,), "undo the turn U, undo the stretch, undo the turn Vᵀ")])
    p.frame(at(17)[0] + 10, 27, at(17)[1] - 19, p.end - 24, 30, T)
    h = line(18, (r"\hat{\beta}", W, a[0]), eq, XP, r"y", eq, (V, INK, g[2]), (SP[0], E, g[3]), (UT, INK, g[4]), r"y",
             why="The best weights, for every X. If there are\nmany best answers, this is the shortest one.",
             sizes=[((40,), "(#c+1 × #c+1) · (#c+1 × #r) · (#r × #r) · (#r × 1) = #c+1 × 1")])
    p.frame(at(18)[0] + 10, 27, at(18)[1] - 19, p.end - 24, 30, W)
    j = line(19, (r"XX^+", T), eq, U, S, VT, V, SP, UT, eq, U, (r"\Sigma\Sigma^+", E), UT,
             why="Now check the four rules. Both products first.\nΣΣ⁺ and Σ⁺Σ are diagonal, with σ · 1/σ = 1\nwhere σ > 0, and 0 elsewhere.",
             sizes=[(4, "= I", E), ((190,), "and in the same way: X⁺X = VΣ⁺ΣVᵀ", INK)])
    line(20, (r"(XX^+)^\top", T, j[0]), eq, U, (r"\Sigma\Sigma^+", E, j[10]), UT, eq, (r"XX^+", T, j[0]), r"\qquad", (r"(X^+X)^\top", T, j[0]), eq, (r"X^+X", T, j[0]),
         why="A diagonal table looks the same on its side,\nand U and Uᵀ just swap places. The same goes\nfor X⁺X. Two rules are done.",
         sizes=[((34,), "✓ both products are symmetric", T)], size=14.5)
    line(21, (r"XX^+", T, j[0]), (r"X", T), eq, U, (r"\Sigma\Sigma^+", E, j[10]), UT, U, S, VT, eq, U, S, VT, eq, (r"X", T),
         why="Line 19 times line 12. UᵀU drops out again,\nand σ · 1/σ · σ = σ. For σ = 0 it is 0 · 0 · 0 = 0.",
         sizes=[(5, "= I", E), ((34,), "✓ XX⁺X = X", T)])
    line(22, (r"X^+X", T, j[0]), XP, eq, V, (r"\Sigma^+\Sigma", E, j[10]), VT, V, SP, UT, eq, V, SP, UT, eq, XP,
         why="The same from the other side: 1/σ · σ · 1/σ\n= 1/σ. All four rules hold, so VΣ⁺Uᵀ is the\nMoore–Penrose pseudoinverse.",
         sizes=[(5, "= I", E), ((34,), "✓ X⁺XX⁺ = X⁺", T)])
    return lambda i, board: p.draw(i, board, "From (XᵀX)⁻¹Xᵀ to the Moore–Penrose pseudoinverse")


def check_pseudoinverse():
    """Lines 11 to 22 with numbers: for a table with an inverse, and for one with twin columns."""
    rng = np.random.default_rng(0)
    good, same = rng.normal(size=(6, 3)), np.allclose
    twins = np.c_[good[:, :2], good[:, 0]]
    for A in (good, twins):
        n, m = A.shape
        U, sizes, Vt = np.linalg.svd(A)
        S, P = np.zeros((n, m)), np.zeros((m, n))
        for k, v in enumerate(sizes):
            S[k, k], P[k, k] = v, 1 / v if v > 1e-9 else 0
        plus = Vt.T @ P @ U.T
        assert same(A, U @ S @ Vt) and same(U.T @ U, np.eye(n)) and same(Vt @ Vt.T, np.eye(m))  # 12
        assert same(A.T @ A, Vt.T @ S.T @ S @ Vt)  # 13
        if A is good:
            inner = np.linalg.inv(S.T @ S)
            assert same(np.linalg.inv(A.T @ A), Vt.T @ inner @ Vt) and same(inner @ S.T, P)  # 14, 16
            assert same(np.linalg.inv(A.T @ A) @ A.T, plus)  # 15, 17
        assert same(plus, np.linalg.pinv(A))
        assert same(A @ plus, U @ S @ P @ U.T) and same(plus @ A, Vt.T @ P @ S @ Vt)  # 19
        assert same((A @ plus).T, A @ plus) and same((plus @ A).T, plus @ A)  # 20
        assert same(A @ plus @ A, A) and same(plus @ A @ plus, plus)  # 21, 22


@scene("pseudoinverse-by-hand", frames=126, panels=("2d",))
def pseudoinverse_by_hand():
    A = np.c_[np.ones(4), X]  # β₀ first
    square = A.T @ A
    a, b, d = square[0, 0], square[0, 1], square[1, 1]
    det = a * d - b * b
    turned = np.array([[d, -b], [-b, a]])
    top = turned @ A.T
    beta = top @ Y / det
    assert np.allclose(top / det, np.linalg.pinv(A)) and np.allclose(beta, [1, 1.8])
    whole = lambda table: [[f"{v:.0f}" for v in row] for row in table]
    p = Proof(FULL)
    p.math(2, 0, 37, r"X^\top X =")
    at = p.matrix(4, p.end, 33, whole(A.T), cell=24, each=0.6)
    at = p.matrix(12, at, 33, whole(A), cell=24, high=16, each=0.6)
    p.math(20, at, 37, r"=")
    p.matrix(20, p.end, 33, whole(square), BLUE, each=1.2)
    p.note(22, 372, 18, "Row times column. 4 is the number of points,\n10 the sum of the x, and 30 the sum of the x²:\n1·1 + 2·2 + 3·3 + 4·4.")
    p.math(32, 0, 96, r"(X^\top X)^{-1} =\;\frac{1}{20}")
    p.matrix(36, p.end, 92, whole(turned), BLUE, cell=34, each=1.2)
    p.note(38, 372, 80, "Inverse of a 2 × 2 table: swap the diagonal,\nflip the signs of the others, and divide by\n4·30 − 10·10 = 20.")
    p.math(63, 0, 150, (r"X^+", T), r"=\;\frac{1}{20}")
    p.matrix(66, p.end, 146, whole(top), AQUA, cell=34, each=1.0)
    p.note(68, 372, 138, "Multiply it by Xᵀ. Now each point has a column:\nits pull on β₀ (top) and on β₁ (bottom).")
    p.math(94, 0, 204, (r"\hat{\beta}", W), r"=", (r"X^+", T), r"y =\;\frac{1}{20}")
    at = p.matrix(97, p.end, 200, whole((top @ Y)[:, None]), high=19, cell=34)
    p.math(99, at, 204, r"=")
    at = p.matrix(101, p.end, 200, [[f"{beta[0]:.0f}"], [f"{beta[1]:.1f}"]], BLUE, high=19, cell=34)
    p.note(103, at, 195, "= β₀", BLUE, True)
    p.note(103, at, 214, "= β₁", BLUE, True)
    p.note(103, 372, 188, "Bottom row: −6·3 − 2·4 + 2·7 + 6·8 = 36, and\n36 / 20 = 1.8. The same line as before,\nwithout a single step downhill.")
    return lambda i, board: p.draw(i, board, "X⁺ for the four points, by hand")


@scene("pseudoinverse-projection", frames=126, panels=("3d", "2d"), widths=(1.12, 1))
def pseudoinverse_projection():
    ones, x, y = np.ones(3), np.array([1.0, 2, 3]), np.array([1.0, 3, 2])
    A = np.c_[x, ones]
    hat = np.linalg.pinv(A) @ y
    best = A @ hat
    assert np.allclose(best, [1.5, 2, 2.5]) and np.allclose(A.T @ (y - best), 0)
    trip = np.array([[-0.1, 1.0], [0.9, -0.3], [-0.35, 2.9], hat])  # three tries (β₁, β₀), then the best one
    low, high = -0.35, 3.3
    corner = [np.array([w * x + c * ones for w, c in pair]) for pair in [((-0.75, 1.85), (0.75, -0.2), (1.1, 0.75), (-0.4, 2.8))]][0]
    p = Proof(269)
    p.math(2, 0, 12, (r"X", T), (r"\beta", W), r"=", (r"\beta_0", W), r"\cdot 1\;+", (r"\beta_1", W), (r"x", T))
    p.note(6, 0, 30, "Three points, three axes: y is one arrow.\nAll lines together are a flat sheet.")
    p.math(32, 0, 69, r"\min\;\|\,y -", (r"X", T), (r"\beta", W), r"\|_2^2")
    p.note(36, 0, 87, "Least squares: find the point on the\nsheet that is closest to y.")
    p.math(63, 0, 126, (r"X^\top", T), (r"(y - X\hat{\beta})", E), r"= 0")
    p.note(67, 0, 144, "Closest means: a right angle to the sheet.\nThese are the normal equations again.")
    p.math(94, 0, 183, r"\hat{y} =", (r"X", T), (r"\hat{\beta}", W), r"=", (r"X", T), (r"X^+", T), r"y")
    p.note(98, 0, 201, "So X X⁺ throws the shadow of y\non the sheet. The shadow is ŷ.")

    def draw(i, space, board):
        k = min(max(i - 32, 0) / 9, 3)
        n = min(int(k), 2)
        w, c = trip[n] + (trip[n + 1] - trip[n]) * smooth(min((k - n) * 1.4, 1))
        now = w * x + c * ones
        loop = np.vstack([corner, corner[:1]])
        space.plot_surface(corner[[[0, 1], [3, 2]], 0], corner[[[0, 1], [3, 2]], 1], corner[[[0, 1], [3, 2]], 2], color=BLUE, alpha=0.22)
        space.plot(*loop.T, color=BLUE, lw=1.2)
        space.plot(*np.array([[0, 0, 0], y]).T, color=INK, lw=2.6)
        space.plot(*np.array([[0, 0, 0], now]).T, color=BLUE, lw=2.2, alpha=1.0 if i >= 32 else 0.0)
        space.plot(*np.array([now, y]).T, color=ORANGE, lw=2.6, alpha=1.0 if i >= 32 else 0.0)
        away, along = (y - best) / np.linalg.norm(y - best), -best / np.linalg.norm(best)
        space.plot(*np.array([best + 0.25 * away, best + 0.25 * (away + along), best + 0.25 * along]).T, color=INK, lw=1.6, alpha=1.0 if i >= 66 else 0.0)
        space.scatter(*y[:, None], c=INK, s=70, depthshade=False)
        if i >= 32:
            space.scatter(*now[:, None], c=BLUE, s=70, depthshade=False)
        space.set(xlim=(low, high), ylim=(low, high), zlim=(low, high), xlabel="point 1", ylabel="point 2")
        space.set_box_aspect(None, zoom=1.1)
        far = np.linalg.norm(y - now)
        space.set_title(f"Distance from y: {far:.2f}" if i >= 32 else "White: y. Blue: all lines")
        space.view_init(elev=24, azim=8 + 0.1 * i)
        p.draw(i, board, "The closest point is a shadow")

    return draw


@scene("pseudoinverse-twins", frames=126, widths=(1, 1.45))
def pseudoinverse_twins():
    x, y = X - X.mean(), Y - Y.mean()
    A = np.c_[x, x]  # the same feature twice
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s[s < 1e-9] = 0
    flipped = np.array([1 / v if v else 0 for v in s])
    short = Vt.T @ np.diag(flipped) @ U.T @ y
    assert np.allclose(short, [0.9, 0.9]) and np.allclose(short, np.linalg.pinv(A) @ y)
    grid = np.linspace(-1, 3, 60)
    a, b = np.meshgrid(grid, grid)
    loss = ((y - np.multiply.outer(a + b, x)) ** 2).mean(-1)
    p = Proof(352)
    p.note(0, 0, 4, "The same feature twice, so the columns are twins:")
    p.math(4, 0, 34, r"X^\top X =")
    at = p.matrix(6, p.end, 30, [["5", "5"], ["5", "5"]], cell=26, high=19)
    p.note(10, at + 6, 26, "5·5 − 5·5 = 0, and nobody can\ndivide by 0: no inverse.")
    p.math(32, 0, 76, (r"\beta_1 + \beta_2 = 1.8", W))
    p.note(36, 145, 70, "All these pairs are equally good:\n(1.8, 0), (0, 1.8), (3, −1.2), …")
    c = p.math(63, 0, 122, r"X = U", (r"\Sigma", E), r"V^\top", r"\;\;\;\Rightarrow\;\;\;", (r"X^+", T), r"= V", (r"\Sigma^+", E), r"U^\top")
    p.note(68, 0, 141, "Split X into turn · stretch · turn. Then go back: undo each\nturn, and divide by each stretch: 3.16 becomes 1/3.16.\nA stretch of 0 stays 0, instead of 1/0.")
    p.math(94, 0, 200, (r"\hat{\beta}", W), r"=", (r"X^+", T), r"y =")
    at = p.matrix(96, p.end, 196, [["0.9"], ["0.9"]], BLUE, cell=34, high=17)
    p.note(98, at, 192, "Of all best answers, this one has\nthe shortest arrow. Twins share.")

    def draw(i, plane, board):
        plane.contour(a, b, loss, levels=[0.4, 1, 2.2, 4, 7, 11], colors=[FAINT], linewidths=1)
        ends = np.array([[-1, 2.8], [2.8, -1]])
        part = smooth((i - 32) / 16)
        plane.plot(*np.array([ends[0], ends[0] + (ends[1] - ends[0]) * part]).T, color=ORANGE, lw=3, alpha=1.0 if i >= 32 else 0.0)
        for at, born in (((1.8, 0), 44), ((0, 1.8), 46), ((2.6, -0.8), 48)):
            plane.plot(*at, "o", color=ORANGE, ms=8, alpha=1.0 if i >= born else 0.0)
        go = smooth((i - 94) / 14)
        plane.plot([0, 0.9 * go], [0, 0.9 * go], color=BLUE, lw=3, alpha=1.0 if i >= 94 else 0.0)
        plane.plot(0.9 * go, 0.9 * go, "o", color=BLUE, ms=11, alpha=1.0 if i >= 94 else 0.0)
        label(plane, "SSE: a valley with a flat bottom" if i < 94 else "The shortest best answer: (0.9, 0.9)", "weight β₁", "weight β₂", (-1, 3), (-1, 3))
        p.draw(i, board, "When there is no inverse")

    return draw
