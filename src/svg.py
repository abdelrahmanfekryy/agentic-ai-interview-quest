"""Tiny SVG diagram helpers for the study notebooks.

Every helper returns one <figure> block with no blank lines, so it can sit inside markdown.
Colors come from CSS classes (k1…k7, styled in styles.css), so diagrams follow the site theme.
Kinds: 1 blue, 2 teal, 3 purple, 4 amber, 5 red, 6 green, 7 grey.
"""
from html import escape

W = 720
_ids = [0]


def _uid():
    _ids[0] += 1
    return f"m{_ids[0]}"


def _lines(text):
    return str(text).split("\n")


def _text(x, y, text, size=13, anchor="middle", cls="t", weight=None, lh=None):
    lines = _lines(text)
    lh = lh or size + 3
    y0 = y - (len(lines) - 1) * lh / 2
    w = f' font-weight="{weight}"' if weight else ""
    spans = "".join(f'<tspan x="{x}" y="{y0 + i * lh:.1f}">{escape(l)}</tspan>' for i, l in enumerate(lines))
    return f'<text class="{cls}" font-size="{size}" text-anchor="{anchor}" dominant-baseline="middle"{w}>{spans}</text>'


def _box(x, y, w, h, kind=1, label="", size=13, rx=10, weight="600"):
    return (f'<rect class="k{kind}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/>'
            + (_text(x + w / 2, y + h / 2, label, size, weight=weight) if label != "" else ""))


def _arrow_defs(mid):
    return (f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" class="ah"/></marker></defs>')


def _line(x1, y1, x2, y2, mid, dashed=False):
    d = ' stroke-dasharray="5 4"' if dashed else ""
    return f'<line class="ln" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#{mid})"{d}/>'


def _fig(body, h, caption, width=None):
    cap = f"<figcaption>{escape(caption)}</figcaption>" if caption else ""
    return f'\n\n<figure class="nb-fig"><svg viewBox="0 0 {width or W} {h:.0f}" role="img" aria-label="{escape(caption or "diagram")}">{body}</svg>{cap}</figure>\n\n'


def _tw(text, size):
    """Rough rendered width of the longest line."""
    return max(len(l) for l in str(text).split("\n")) * size * 0.58


def flow(steps, caption="", kinds=None, h=None, notes=None):
    """Boxes joined by arrows, left to right. Wraps onto a second row when one row would make the text too small.
    steps: labels (use \\n for line breaks). notes: small text under each box."""
    n = len(steps)
    gap, size = 30, 13
    need = max(_tw(s, size) for s in steps) + 20
    per_row = n if 20 + n * need + gap * (n - 1) <= W * 1.08 else -(-n // 2)
    rows = -(-n // per_row)
    width = max(W, int(20 + per_row * need + gap * (per_row - 1)))
    bw = (width - 20 - gap * (per_row - 1)) / per_row
    lines = max(len(str(s).split("\n")) for s in steps)
    bh = max(64, 24 + lines * 17)
    row_gap = 56 if rows > 1 else 0
    note_h = 30 if notes else 0
    mid = _uid()
    out = [_arrow_defs(mid)]
    pos = []
    for i, st in enumerate(steps):
        r, c = divmod(i, per_row)
        x = 10 + c * (bw + gap)
        y = 20 + r * (bh + note_h + row_gap)
        pos.append((x, y))
        k = kinds[i] if kinds else [1, 2, 3][i % 3]
        out.append(_box(x, y, bw, bh, k, st, size=size))
        if notes and i < len(notes) and notes[i]:
            out.append(_text(x + bw / 2, y + bh + 18, notes[i], 11.5, cls="tm"))
    for i in range(n - 1):
        (x1, y1), (x2, y2) = pos[i], pos[i + 1]
        if y1 == y2:
            out.append(_line(x1 + bw + 2, y1 + bh / 2, x2 - 3, y2 + bh / 2, mid))
        else:  # elbow from the end of row 1 down to the start of row 2
            ym = y1 + bh + note_h + row_gap / 2
            out.append(f'<path class="ln" fill="none" d="M{x1 + bw / 2:.1f},{y1 + bh + 2:.1f} V{ym:.1f} H{x2 + bw / 2:.1f} V{y2 - 3:.1f}" marker-end="url(#{mid})"/>')
    hh = h or (20 + rows * (bh + note_h) + (rows - 1) * row_gap + 20)
    return _fig("".join(out), hh, caption, width)


def _label_w(labels, size=12.5, lo=120, hi=400):
    longest = max(len(l) for lab in labels for l in str(lab).split("\n"))
    return int(min(hi, max(lo, longest * size * 0.56 + 24)))


def bars(rows, caption="", unit="", maxv=None, label_w=None):
    """Horizontal bars. rows: (label, value, kind[, value_text])."""
    maxv = maxv or max(r[1] for r in rows)
    label_w = label_w or _label_w([r[0] for r in rows])
    bh, gap, top = 26, 12, 14
    vtexts = [r[3] if len(r) > 3 else f"{r[1]:g}{unit}" for r in rows]
    area = W - label_w - max(_tw(v, 12.5) for v in vtexts) - 24
    out = []
    for i, r in enumerate(rows):
        label, v, k = r[0], r[1], r[2]
        vt = r[3] if len(r) > 3 else f"{v:g}{unit}"
        y = top + i * (bh + gap)
        out.append(_text(label_w - 10, y + bh / 2, label, 12.5, anchor="end"))
        w = max(3, area * v / maxv)
        out.append(f'<rect class="k{k}" x="{label_w}" y="{y}" width="{w:.1f}" height="{bh}" rx="6"/>')
        out.append(_text(label_w + w + 8, y + bh / 2, vt, 12.5, anchor="start", weight="700"))
    return _fig("".join(out), top * 2 + len(rows) * (bh + gap) - gap, caption)


def grid(row_labels, col_labels, cells, caption="", kinds=None, cell_w=None, label_w=110):
    """A labeled matrix. cells: 2D list of strings; kinds: 2D list of color kinds (0 = no fill)."""
    nr, nc = len(row_labels), len(col_labels)
    cw = cell_w or min(110, (W - label_w - 20) / nc)
    ch = 36
    x0 = label_w + (W - label_w - cw * nc) / 2 - label_w / 2
    x0 = max(label_w, x0)
    y0 = 34
    out = []
    for j, c in enumerate(col_labels):
        out.append(_text(x0 + j * cw + cw / 2, y0 - 16, c, 12, weight="700"))
    for i, r in enumerate(row_labels):
        out.append(_text(x0 - 10, y0 + i * ch + ch / 2, r, 12, anchor="end", weight="700"))
        for j in range(nc):
            k = kinds[i][j] if kinds else 7
            cls = f"k{k}" if k else "k0"
            out.append(f'<rect class="{cls}" x="{x0 + j * cw + 2:.1f}" y="{y0 + i * ch + 2}" width="{cw - 4:.1f}" height="{ch - 4}" rx="6"/>')
            out.append(_text(x0 + j * cw + cw / 2, y0 + i * ch + ch / 2, cells[i][j], 12.5))
    return _fig("".join(out), y0 + nr * ch + 12, caption)


def versus(left_title, left_lines, right_title, right_lines, caption="", lk=5, rk=6, mid_text="vs"):
    """Two panels side by side, e.g. bad vs good."""
    n = max(len(left_lines), len(right_lines))
    h = 60 + n * 24 + 20
    pw = (W - 80) / 2
    out = [_box(10, 10, pw, h - 20, lk, "", rx=14), _box(W - 10 - pw, 10, pw, h - 20, rk, "", rx=14)]
    out.append(_text(10 + pw / 2, 34, left_title, 14, weight="700"))
    out.append(_text(W - 10 - pw / 2, 34, right_title, 14, weight="700"))
    for i, l in enumerate(left_lines):
        out.append(_text(28, 66 + i * 24, l, 12.5, anchor="start"))
    for i, l in enumerate(right_lines):
        out.append(_text(W - pw + 8, 66 + i * 24, l, 12.5, anchor="start"))
    out.append(_text(W / 2, h / 2, mid_text, 15, weight="800", cls="tm"))
    return _fig("".join(out), h, caption)


def funnel(stages, caption=""):
    """Narrowing stages, e.g. 1M docs → 50 candidates → 5 in the prompt. stages: (label, kind)."""
    n = len(stages)
    bh, gap = 40, 8
    out = []
    for i, (label, k) in enumerate(stages):
        w = W - 20 - i * (W - 260) / max(1, n - 1)
        w = min(W - 20, max(w, _tw(label, 13) + 30))
        x = (W - w) / 2
        out.append(_box(x, 10 + i * (bh + gap), w, bh, k, label, 13))
    return _fig("".join(out), 20 + n * (bh + gap) - gap, caption)


def stack(layers, caption="", title=None):
    """Stacked horizontal layers (top to bottom), e.g. defense in depth. layers: (label, kind)."""
    bh, gap = 38, 6
    top = 34 if title else 10
    out = [_text(W / 2, 18, title, 13, weight="700", cls="tm")] if title else []
    for i, (label, k) in enumerate(layers):
        inset = i * 18
        out.append(_box(10 + inset, top + i * (bh + gap), W - 20 - 2 * inset, bh, k, label, 13))
    return _fig("".join(out), top + len(layers) * (bh + gap) + 4, caption)


def hub(center, spokes, caption="", ck=3, kinds=None, h=300):
    """A center box connected to boxes around it (agent + tools, MCP host + servers)."""
    import math
    mid = _uid()
    cx, cy = W / 2, h / 2
    out = [_arrow_defs(mid), _box(cx - 90, cy - 30, 180, 60, ck, center, 13.5)]
    n = len(spokes)
    rx, ry = W / 2 - 110, h / 2 - 40
    for i, s in enumerate(spokes):
        a = -math.pi / 2 + 2 * math.pi * i / n
        x, y = cx + rx * math.cos(a), cy + ry * math.sin(a)
        k = kinds[i] if kinds else [1, 2, 4, 6, 1, 2, 4, 6][i % 8]
        out.append(_box(x - 85, y - 22, 170, 44, k, s, 12))
        # line from center edge toward the spoke box edge
        dx, dy = x - cx, y - cy
        L = math.hypot(dx, dy)
        sx, sy = cx + dx / L * 70, cy + dy / L * 34
        ex, ey = x - dx / L * 60, y - dy / L * 26
        out.append(_line(sx, sy, ex, ey, mid))
    return _fig("".join(out), h, caption)


def gantt(rows, total, caption="", unit="ms", label_w=None, marks=None):
    """Timeline bars. rows: (label, start, duration, kind). marks: [(time, text)] vertical markers."""
    label_w = label_w or _label_w([r[0] for r in rows], 12)
    bh, gap, top = 24, 10, 16
    area = W - label_w - 30
    sc = area / total
    out = []
    n = len(rows)
    for i, (label, st, du, k) in enumerate(rows):
        y = top + i * (bh + gap)
        out.append(_text(label_w - 10, y + bh / 2, label, 12, anchor="end"))
        out.append(f'<rect class="k{k}" x="{label_w + st * sc:.1f}" y="{y}" width="{max(2, du * sc):.1f}" height="{bh}" rx="5"/>')
    axis_y = top + n * (bh + gap) + 4
    out.append(f'<line class="ax" x1="{label_w}" y1="{axis_y}" x2="{label_w + area}" y2="{axis_y}"/>')
    step = next(m * 10 ** e for e in range(-1, 7) for m in (1, 2, 5) if total / (m * 10 ** e) <= 8)
    ticks = [i * step for i in range(int(total // step) + 1)]
    for t in ticks:
        t = round(t, 6)
        x = label_w + t * sc
        out.append(f'<line class="ax" x1="{x:.1f}" y1="{axis_y}" x2="{x:.1f}" y2="{axis_y + 5}"/>')
        out.append(_text(x, axis_y + 16, f"{t:g}{unit}", 11, cls="tm"))
    for t, txt in (marks or []):
        x = label_w + t * sc
        out.append(f'<line class="mk" x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{axis_y}"/>')
        out.append(_text(x + 4, top - 8, txt, 11, anchor="start", cls="tw"))
    return _fig("".join(out), axis_y + 30, caption)


def vectors(points, caption="", h=300, angle_between=None):
    """2D arrows from the origin, for embeddings. points: (label, x, y, kind) with x, y in [-1, 1]."""
    mid = _uid()
    ox, oy, s = W / 2 - 40, h / 2 + 10, h / 2 - 30
    out = [_arrow_defs(mid),
           f'<line class="ax" x1="{ox - s * 1.6:.0f}" y1="{oy}" x2="{ox + s * 1.6:.0f}" y2="{oy}"/>',
           f'<line class="ax" x1="{ox}" y1="{oy - s:.0f}" x2="{ox}" y2="{oy + s * 0.4:.0f}"/>']
    for label, x, y, k in points:
        px, py = ox + x * s * 1.5, oy - y * s
        out.append(f'<line class="v{k}" x1="{ox}" y1="{oy}" x2="{px:.1f}" y2="{py:.1f}" marker-end="url(#{mid})"/>')
        out.append(_text(px + (12 if x >= 0 else -12), py - 10, label, 12.5, anchor="start" if x >= 0 else "end", weight="700"))
    if angle_between:
        out.append(_text(W - 20, 24, angle_between, 12.5, anchor="end", cls="tw"))
    return _fig("".join(out), h, caption)


def curves(series, xlabels, caption="", ymax=None, ymin=0, ylabel="", h=260, marks=None):
    """Line chart. series: (name, values, kind). marks: [(x_index, text)] vertical markers."""
    left, right, top, bottom = 60, 150, 16, 36
    pw, ph = W - left - right, h - top - bottom
    ymax = ymax if ymax is not None else max(max(v) for _, v, _ in series)
    n = len(xlabels)
    X = lambda i: left + pw * i / max(1, n - 1)
    Y = lambda v: top + ph * (1 - (v - ymin) / (ymax - ymin))
    out = [f'<line class="ax" x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}"/>',
           f'<line class="ax" x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}"/>']
    for i, xl in enumerate(xlabels):
        out.append(_text(X(i), top + ph + 16, xl, 11, cls="tm"))
    for frac in (0, 0.5, 1):
        v = ymin + (ymax - ymin) * frac
        out.append(_text(left - 8, Y(v), f"{v:g}", 11, anchor="end", cls="tm"))
    if ylabel:
        out.append(_text(left - 8, top - 4, ylabel, 11, anchor="end", cls="tm"))
    for idx, (name, vals, k) in enumerate(series):
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline class="v{k}" fill="none" points="{pts}"/>')
        out.extend(f'<circle class="k{k}" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4"/>' for i, v in enumerate(vals))
        ly = top + 10 + idx * 22
        out.append(f'<line class="v{k}" x1="{left + pw + 16}" y1="{ly}" x2="{left + pw + 36}" y2="{ly}"/>')
        out.append(_text(left + pw + 42, ly, name, 12, anchor="start"))
    for i, txt in (marks or []):
        out.append(f'<line class="mk" x1="{X(i):.1f}" y1="{top}" x2="{X(i):.1f}" y2="{top + ph}"/>')
        out.append(_text(X(i) + 4, top + 8, txt, 11, anchor="start", cls="tw"))
    return _fig("".join(out), h, caption)
