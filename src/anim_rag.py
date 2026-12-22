"""Animated scenes for the RAG notebook. Built on anim.Scene; see src/anim.py for how scenes work."""
from anim import Scene, _story, _t
from anim_agents import BG, _arrow, _bubble, sequence
from svg import _box


def _move(s, content, frames):
    """content at its final place, starting elsewhere. frames: [(seconds, dx, dy, opacity)]."""
    css = lambda dx, dy, o: f"opacity:{o};transform:translate({dx:.1f}px,{dy:.1f}px)"
    f = [(0, css(*frames[0][1:]))] + [(t, css(*r)) for t, *r in frames] + [(s.total - .4, css(*frames[-1][1:])), (s.total, css(0, 0, 0))]
    return s.animate(content, f)


def open_book():
    return sequence(
        ["Without RAG: the LLM has never seen your policy, so it writes\nsomething that sounds right. This one is wrong.",
         "With RAG: before asking the LLM, your code searches your own\ndocuments for passages about the question.",
         "The best passages go into the prompt, next to the question.\nNow it is an open-book exam.",
         "The LLM answers from the passages and says where it found the\nanswer, so anyone can check it."],
        ["User", "Your code", "Your documents", "LLM"],
        [(0, 0, 1, "Carry over leave days?", 7), (0, 1, 3, "only the question", 5), (0, 3, 1, "\"Usually 5 days.\" ✗ a guess", 5),
         (1, 1, 2, "search: carry over leave", 1), (1, 2, 1, "5 best passages", 2), (2, 1, 3, "question + 5 passages", 6),
         (3, 3, 1, "\"10 days\" [HR policy 7.5]", 6), (3, 1, 0, "answer + source", 6)],
        "The same question, first from memory and then with RAG", kinds=[7, 4, 2, 3])


def chunking():
    """Chapter 3: four ways to cut the same page."""
    s = Scene(4, 6.0)
    _story(s, ["Cut every 25 words: simple, but the exception ends up in another\nchunk than its rule. Search finds only half the truth.",
               "Add overlap: each chunk repeats the end of the one before.\nSentences on the border survive, at the price of some repetition.",
               "Cut at headings instead: one idea per chunk. Rule and\nexception stay together.",
               "Add a label to every chunk: where it is from, and who may read\nit. Now it makes sense even when it is read alone."])
    lines = [("4.2 Annual leave", 1), ("Employees get 25 days of leave per year.", 0), ("Up to 10 unused days can be carried over,", 0), ("except for employees on probation.", 0),
             ("4.3 Sick leave", 1), ("Report sick leave before 9:00 on day one.", 0), ("A doctor's note is needed after 3 days.", 0)]
    ys = [84 + i * 30 for i in range(7)]
    cuts = [[(0, 2.5, 5), (3, 5.5, 1), (6, 6.5, 2)], [(0, 2.5, 1), (2.2, 5.5, 4), (4.8, 6.5, 2)], [(0, 3.5, 6), (4, 6.5, 6)], [(0, 3.5, 6), (4, 6.5, 6)]]
    for st, cs in enumerate(cuts):
        for n, (a, b, k) in enumerate(cs):
            y0, y1 = 84 + a * 30 - 13 + (n * 3 if st == 1 else 0), 84 + b * 30 + (0 if st != 1 else n * 3)
            pad = 6 * n if st == 1 else 0
            s.add(s.during(f'<rect class="k{k}" x="{14 + pad}" y="{y0:.0f}" width="{400 - 2 * pad}" height="{y1 - y0:.0f}" rx="8" fill-opacity=".5"/>', st, st, .3 + n * .5))
    for (txt, h), y in zip(lines, ys):
        s.add(_t(30, y, txt, 14 if h else 13, weight="800" if h else "500"))
    note = lambda st, y, txt, k, d=1.6: s.add(s.during(_box(440, y, 266, 24 + 17 * txt.count("\n") + 14, k, txt, 12.5, rx=8), st, st, d))
    note(0, 84, "\"Can I carry over days?\"\nfinds chunk 1: \"yes, up to 10\"", 5)
    note(0, 160, "chunk 2, never found:\n\"except … on probation\"  ✗", 5, 2.6)
    note(1, 120, "the carry-over line is in both\nchunks 1 and 2, so the rule\nand exception meet again", 4)
    note(2, 90, "one chunk = one topic\nrule + exception together  ✓", 6)
    note(3, 84, "HR Policy v4 › 4 Leave ›\n4.2 Annual leave", 6, .8)
    note(3, 150, "page 12 · English ·\nmay read: all staff", 6, 1.6)
    note(3, 216, "HR Policy v4 › 4 Leave ›\n4.3 Sick leave", 6, 2.4)
    return s.fig(300, "The same page, cut four ways. Bad cuts can't be repaired later by a better LLM")


def chunk_size():
    """Chapter 4: one chunk is one point on the map, so a mixed chunk lands in the middle of nowhere."""
    s = Scene(3, 6.0)
    _story(s, ["Too big: one chunk, but three topics. It gets only ONE point on\nthe map: the average of all three, close to none of them.",
               "Too small: a single sentence without its surroundings. What must\nbe approved, and by whom? Its point is just as useless.",
               "Right: one idea, complete. Its point lands exactly where\nquestions about this topic land."])
    s.add(f'<rect class="k7 dash" x="424" y="66" width="282" height="236" rx="12"/>', _t(436, 84, "the map of meanings", 12, cls="tm"))
    T = {"leave": (500, 156, 1), "sick days": (650, 150, 2), "travel": (540, 262, 3)}
    for n, (x, y, k) in T.items():
        s.add(f'<circle class="k{k}" fill-opacity=".3" cx="{x}" cy="{y}" r="34"/>', _t(x, y - 44, n, 12, "middle", "tm"))
    s.add(f'<circle class="k4" cx="512" cy="166" r="8"/>', _t(524, 168, "question", 12, cls="tw"))
    big = [("Up to 10 leave days can be carried over.", 1), ("Report sick days before 9:00.", 2), ("Book trips through the portal.", 3)]
    s.add(s.during("".join(_box(26, 92 + i * 48, 360, 40, k, tx, 13, rx=4) for i, (tx, k) in enumerate(big)) + '<rect class="v5" fill="none" x="18" y="84" width="376" height="152" rx="10"/>', 0, 0, .3))
    s.add(s.during(_box(26, 140, 360, 40, 7, "It must be approved first.", 13, rx=4) + '<rect class="v5" fill="none" x="18" y="132" width="376" height="56" rx="10"/>', 1, 1, .3))
    s.add(s.during(_box(26, 120, 360, 62, 1, "Up to 10 leave days can be carried over.\nHR must approve it first.", 13, rx=4) + '<rect class="v6" fill="none" x="18" y="112" width="376" height="78" rx="10"/>', 2, 2, .3))
    for st, (x, y), k, lab, y0 in ((0, (596, 202), 5, "the big chunk", 160), (1, (650, 250), 5, "the tiny chunk", 160), (2, (488, 148), 6, "", 150)):
        s.add(s.during(f'<path class="v{k}" style="stroke-width:2.5" fill="none" d="M398,{y0} L{x - 10},{y}" marker-end="url(#{s.uid})"/><circle class="k{k}" cx="{x}" cy="{y}" r="8"/>' + (_t(x, y + 20, lab, 12, "middle", "tw") if lab else ""), st, st, 1.6))
    for st, tx, k in ((0, "far from the question  ✗", 5), (1, "means nothing on its own  ✗", 5), (2, "right next to the question  ✓", 6)):
        s.add(s.during(_box(66, 254, 280, 36, k, tx, 14, rx=10), st, st, 2.8))
    return s.fig(316, "Why size matters: every chunk becomes a single point, no matter how much is inside")


def recursive():
    """Chapter 4: cut at the largest natural border that is small enough."""
    s = Scene(4, 6.0)
    _story(s, ["The limit is 100 words per chunk. First try the biggest natural\nborders: the sections. Section A fits. Section B is too long.",
               "Go one level down, but only inside section B: cut it at its\nparagraphs. The first one fits, the second is still too long.",
               "One more level, only for that paragraph: cut between sentences.\nNow both parts fit.",
               "The result: 4 chunks, all within the limit, and each cut falls\nwhere a person would pause. Nothing is torn apart."])
    sc = 2.12
    row = lambda y, items, st, lab: (s.add(s.appear(_t(14, y - 13, lab, 12, cls="tm"), st, .1, 0)),
                                     [s.add(s.appear(_box(x, y, w * sc - 5, 40, 6 if w <= 100 else 5, f"{n}: {w} words {'✓' if w <= 100 else '✗ too long'}", 13, rx=6), st, .4 + i * .7)) for i, (n, x, w) in enumerate(items)])
    A, B = 14, 14 + 80 * sc
    row(88, [("section A", A, 80), ("section B", B, 230)], 0, "cut at sections")
    row(158, [("paragraph 1", B, 90), ("paragraph 2", B + 90 * sc, 140)], 1, "cut at paragraphs")
    P = B + 90 * sc
    row(228, [("part 1", P, 75), ("part 2", P + 75 * sc, 65)], 2, "cut at sentences")
    for x, y0, st in ((B, 130, 1), (B + 230 * sc - 5, 130, 1), (P, 200, 2), (P + 140 * sc - 5, 200, 2)):
        s.add(s.draw(f"M{x:.0f},{y0} V{y0 + 26}", st, 7, .1, .3, width=2))
    for i, (x, w) in enumerate(((A, 80), (B, 90), (P, 75), (P + 75 * sc, 65))):
        s.add(s.appear(_box(x, 298, w * sc - 5, 36, 6, f"chunk {i + 1}", 14, rx=6), 3, .3 + i * .4))
    return s.fig(348, "Recursive chunking works like breaking chocolate: along the big grooves first, the small ones only where a piece is still too large")


def semantic():
    """Chapter 4: cut where the meaning jumps."""
    s = Scene(3, 6.0)
    _story(s, ["Six sentences, no headings, no paragraphs. Where does one topic\nend and the next begin?",
               "Compare the embedding of each sentence with the next one.\nSame topic: high similarity. New topic: it suddenly drops.",
               "Cut at the drops. Each chunk is one topic, even though the text\nhad no visible structure."])
    sent = [("25 days of\nleave a year", 1), ("10 can be\ncarried over", 1), ("HR has to\napprove it", 1), ("the printer is\non floor 2", 2), ("paper is in\nthe cabinet", 2), ("lunch starts\nat 12:00", 4)]
    sim = [.82, .79, .21, .76, .18]
    X = lambda i: 14 + i * 117
    for i, (tx, k) in enumerate(sent):
        s.add(s.appear(_box(X(i), 72, 108, 50, 7, tx, 12.5, rx=8), 0, .3 + i * .3), s.appear(_box(X(i), 72, 108, 50, k, tx, 12.5, rx=8), 2, 1.2, 0))
    s.add(_t(14, 146, "similarity to the next sentence", 12, cls="tm"), f'<line class="ax" x1="14" y1="256" x2="706" y2="256"/>')
    for i, v in enumerate(sim):
        x, h = X(i) + 112, 92 * v
        low = v < .5
        s.add(_move(s, f'<rect class="k{5 if low else 6}" x="{x - 22}" y="{256 - h:.0f}" width="44" height="{h:.0f}" rx="4"/>', [(6.3 + i * .6, 0, 12, 0), (6.8 + i * .6, 0, 0, 1)]),
              s.appear(_t(x, 244 - h, f"{v:.2f}", 13, "middle", "tw" if low else "t"), 1, .6 + i * .6, 0))
        if low:
            s.add(s.appear(f'<path class="mk" style="stroke-width:2.5" d="M{x},66 V128"/>' + _t(x, 138, "✂", 16, "middle", "tw"), 2, .3, 0))
    for a, b, n, k in ((0, 2, "leave", 1), (3, 4, "printer", 2), (5, 5, "lunch", 4)):
        s.add(s.appear(_box(X(a), 288, X(b) + 108 - X(a), 32, k, f"chunk: {n}", 13.5, rx=8), 2, 1.8))
    return s.fig(334, "Semantic chunking. It needs an embedding for every sentence, so preparing the documents costs more (example values)")


def parent_child():
    """Chapter 4: search with small pieces, answer with the big one."""
    s = Scene(4, 6.0)
    _story(s, ["The dilemma: small chunks are easy to find, but say too little.\nBig ones explain well, but are hard to find. Take both!",
               "Store the small pieces (children) for searching. Each remembers\nwhich section (parent) it was cut from.",
               "The question matches one small piece very precisely.",
               "But don't send that piece. Send its parent: now the LLM also\nsees the exception two lines further down."])
    lines = ["Employees get 25 days of leave per year.", "Up to 10 unused days can be carried over.", "HR has to approve this by 15 December.", "This does not apply during probation."]
    s.add(f'<rect class="k7 dash" x="14" y="66" width="400" height="236" rx="12"/>', _t(28, 86, "parent: section 4.2 Annual leave", 13))
    for i, tx in enumerate(lines):
        y = 104 + i * 48
        s.add(_box(28, y, 372, 38, 7, tx, 13, rx=8), s.during(_box(28, y, 372, 38, 1, tx, 13, rx=8), 1, 3, .4 + i * .4))
    s.add(s.during(_t(428, 124, "4 children, each with its own", 13, cls="tm") + _t(428, 142, "point on the map", 13, cls="tm"), 1, 1, 2.2))
    s.add(s.during(_box(440, 64, 266, 34, 4, "\"Can I carry over leave days?\"", 13, rx=8), 2, 3, .3))
    for i, v in enumerate((.48, .91, .37, .22)):
        s.add(s.during(_t(436, 104 + i * 48 + 20, f"{v:.2f}" + ("  ← best match" if i == 1 else ""), 14, cls="tw" if i == 1 else "tm"), 2, 2, 1.2 + i * .3))
    s.add(s.during(f'<rect class="v4" fill="none" x="24" y="148" width="380" height="46" rx="10"/>', 2, 3, 2.4))
    s.add(s.appear(f'<rect class="v6" fill="none" style="stroke-width:4" x="12" y="64" width="404" height="240" rx="13"/>', 3, .5, 0), _arrow(s, "M420,200 H470", 3, 6, 1.4, 4), s.appear(_box(476, 178, 100, 44, 3, "LLM", 16, rx=10), 3, 1.9),
          s.appear(_box(440, 244, 266, 54, 6, "\"Yes, up to 10 days, if HR agrees.\nNot during probation.\"", 13, rx=10), 3, 2.8))
    return s.fig(316, "Parent-child chunking: search small, answer big. The key fact here, the exception, was never part of the search hit")


def late_chunking():
    """Chapter 4: cut first and lose the context, or embed first and keep it.
    The before/after comparison follows Jina AI's late chunking paper (Günther et al., 2024)."""
    s = Scene(3, 6.0)
    _story(s, ["Two sentences. The second one starts with \"It\". You know what\n\"It\" means, because you've read the first one.",
               "The usual order: cut, then embed. The embedding model sees the\nsecond chunk alone. \"It\" could be anything, so search misses it.",
               "Late chunking: embed the whole text first, so every word has\nseen all the others. Cut afterwards. Now \"It\" knows its meaning."])
    a, b = "The carry-over limit for leave is changing.", "It was raised to 10 days."
    s.add(_box(14, 66, 340, 34, 1, a, 13, rx=8), _box(360, 66, 220, 34, 2, b, 13, rx=8))
    for st, y, k, name, first, second, v, res in ((1, 128, 5, "Cut first", "✂ cut", "embed each alone", .34, "✗ missed"), (2, 224, 6, "Embed first", "embed all together", "✂ cut", .81, "✓ found")):
        s.add(f'<rect class="k{k} dash" x="14" y="{y}" width="692" height="82" rx="12"/>', _t(28, y + 20, name, 14))
        s.add(s.appear(_box(28, y + 36, 128, 34, 7, first, 13, rx=8), st, .3), _arrow(s, f"M159,{y + 53} H180", st, 7, .7, 2.5, .3), s.appear(_box(184, y + 36, 132, 34, 7, second, 13, rx=8), st, 1.0),
              _arrow(s, f"M319,{y + 53} H340", st, 7, 1.5, 2.5, .3), s.appear(_box(344, y + 36, 192, 34, 2, "\"It was raised to 10 days.\"", 12.5, rx=8), st, 1.8),
              s.appear(_t(440, y + 20, "\"It\" = ???" if st == 1 else "\"It\" = the carry-over limit", 13, "middle", "tw"), st, 2.4, 0), s.appear(_t(552, y + 46, f"similarity {v:.2f}", 13) + _t(552, y + 64, res, 13.5, cls="tw"), st, 3.2, 0))
    s.add(_t(14, 324, "question: \"What is the limit for carrying over leave?\"", 13, cls="tm"))
    return s.fig(338, "Same text, same chunks, different order (example values). It needs an embedding model that can read long texts")


def first_rag():
    """Chapter 5: the prompt of a RAG system in three situations."""
    s = Scene(3, 6.0)
    _story(s, ["A complete RAG prompt: rules, numbered passages, question.\nThe answer uses the passages and names its source.",
               "The passages don't contain the answer, and nothing tells the\nLLM what to do then. So it fills the gap with a guess.",
               "One extra rule fixes it: if it isn't in the passages, say so.\nA missing answer is annoying; a wrong one is expensive."])
    s.add(f'<rect class="k7 dash" x="14" y="62" width="420" height="262" rx="12"/>', _t(28, 80, "The prompt", 13, cls="tm"))
    rule = lambda t, k: _box(26, 92, 396, 42, k, t, 12.5, rx=8)
    s.add(s.during(rule("Answer only from the passages. Cite them like [1].", 1), 0, 0, .3), s.during(rule("Answer the question. Cite passages like [1].", 5), 1, 1),
          s.during(rule("Answer only from the passages. Cite them like [1].\nIf they don't contain the answer, say you don't know.", 6), 2, 2, .4))
    for i, tx in enumerate(("[1] Up to 10 unused leave days can be carried over.", "[2] Leave requests go through the HR portal.")):
        s.add(s.appear(_box(26, 146 + i * 44, 396, 36, 2, tx, 12.5, rx=8), 0, 1.0 + i * .4))
    s.add(s.during(_box(26, 240, 396, 36, 7, "Question: How many leave days can I carry over?", 12.5, rx=8), 0, 0, 2.0),
          s.during(_box(26, 240, 396, 36, 7, "Question: Can I sell my unused leave days?", 12.5, rx=8), 1, 2, .3))
    s.add(f'<path class="flow v7" d="M438,190 H468" marker-end="url(#{s.uid})"/>', _t(588, 100, "The answer", 13, "middle", "tm"))
    for st, tx, k, v in ((0, "You can carry over\nup to 10 days. [1]", 6, "✓ right, and easy to check"), (1, "Yes, you can sell up\nto 5 days. [2]", 5, "✗ invented, with a fake source"),
                         (2, "The documents don't say.\nPlease ask HR.", 6, "✓ honest and useful")):
        s.add(s.during(_box(474, 140, 232, 84, k, tx, 14.5, rx=12) + _t(590, 246, v, 13, "middle", "tw"), st, st, 2.8 if st == 0 else 1.8))
    return s.fig(338, "The prompt decides what happens when search finds nothing useful. Test that case on purpose")


def hnsw():
    """Chapter 6: walking down the layers of an HNSW index.
    The layer-by-layer walk follows the usual interactive HNSW demos (see the credit in the notebook)."""
    s = Scene(4, 6.0)
    _story(s, ["The top layer has only a few points, far apart. Start at the entry\npoint and jump to the one closest to the question.",
               "No neighbor is closer? Go down one layer. More points here, so\nthe steps get smaller. Again, move closer while you can.",
               "The bottom layer has every point. Look around the area you\nlanded in and collect the nearest ones.",
               "Done: roughly 1,000 distance checks instead of 1,000,000. The price:\nnow and then, a truly nearest point is missed."])
    import random
    rnd = random.Random(7)
    layers = [(66, "highways", 3), (150, "main roads", 1), (234, "every point", 2)]
    skew = lambda x, y, top: (150 + x * 470 + (1 - y) * 60, top + 10 + y * 52)
    base = [(rnd.random(), rnd.random()) for _ in range(46)]
    path = [[(.06, .5), (.42, .3), (.70, .75)], [(.70, .75), (.80, .35)], [(.80, .35), (.86, .52)]]
    q = (.90, .42)
    pts = [path[0] + [(.20, .9)], path[1] + path[0][:2] + [(.2, .9), (.55, .8), (.3, .6), (.95, .9), (.6, .2)], base + path[2] + [(.93, .36), (.92, .55), (.84, .34)]]
    for li, ((top, name, k), ps) in enumerate(zip(layers, pts)):
        a, b, c, d = skew(0, 0, top), skew(1, 0, top), skew(1, 1, top), skew(0, 1, top)
        s.glow(li, 6, top - 2, 708, 78, k)
        s.add(f'<path class="k{k}" fill-opacity=".25" d="M{a[0]:.0f},{a[1]:.0f} L{b[0]:.0f},{b[1]:.0f} L{c[0]:.0f},{c[1]:.0f} L{d[0]:.0f},{d[1]:.0f} Z"/>', _t(18, top + 28, name, 13), )
        for px, py in ps:
            x, y = skew(px, py, top)
            s.add(f'<circle class="k7" cx="{x:.0f}" cy="{y:.0f}" r="{4 if li == 2 else 5}"/>')
        qx, qy = skew(*q, top)
        s.add(f'<circle class="k5" cx="{qx:.0f}" cy="{qy:.0f}" r="7"/>', _t(qx + 12, qy, "question" if li == 0 else "", 11.5, cls="tw"))
        w = [skew(*p, top) for p in path[li]]
        for n, (p0, p1) in enumerate(zip(w, w[1:])):
            s.add(_arrow(s, f"M{p0[0]:.0f},{p0[1]:.0f} L{p1[0]:.0f},{p1[1]:.0f}", li, 4, 1.0 + n * 1.0, 3.5))
        s.add(s.appear(f'<circle class="k4" cx="{w[0][0]:.0f}" cy="{w[0][1]:.0f}" r="7"/>', li, .5, 0))
        if li < 2:
            e0, e1 = w[-1], skew(*path[li + 1][0], layers[li + 1][0])
            s.add(_arrow(s, f"M{e0[0]:.0f},{e0[1] + 6:.0f} L{e1[0]:.0f},{e1[1] - 9:.0f}", li + 1, 4, .1, 2.5))
    for px, py in ((.93, .36), (.92, .55), (.86, .52), (.84, .34)):
        x, y = skew(px, py, 234)
        s.add(s.appear(f'<circle class="k6" cx="{x:.0f}" cy="{y:.0f}" r="6"/>', 2, 2.6, 0))
    s.add(_t(18, 278, "", 12), s.appear(_t(360, 324, "green = the nearest points it found", 13, "middle", "tw"), 2, 3.2, 0))
    return s.fig(338, "HNSW search on a simplified map. Real indexes do the same in hundreds of dimensions")


def rrf():
    """Chapter 7: two ranked lists vote."""
    s = Scene(3, 6.0)
    _story(s, ["Ask both librarians. Each returns its own ranked list, and their\nscores can't be compared (35 points vs 0.9).",
               "So ignore the scores and use only the rank: each list gives a\ndocument 1 ÷ (60 + rank) points.",
               "Add the points and sort. C wins: being good in both lists beats\nbeing first in one."])
    docs = {"A": 1, "B": 2, "C": 6, "D": 3, "E": 7}
    lists = [("Keyword search (BM25)", 14, ["A", "C", "D", "E"]), ("Embedding search", 246, ["B", "C", "E", "A"])]
    pts = {}
    for li, (name, x, order) in enumerate(lists):
        s.add(f'<rect class="k7 dash" x="{x}" y="62" width="216" height="232" rx="12"/>', _t(x + 108, 82, name, 14, "middle"))
        for r, d in enumerate(order):
            v = 1 / (60 + r + 1)
            pts[d] = pts.get(d, 0) + v
            y = 100 + r * 46
            s.add(s.appear(_t(x + 20, y + 18, f"{r + 1}.", 14, "middle") + _box(x + 36, y, 74, 36, docs[d], f"doc {d}", 14, rx=8), 0, .3 + li * .2 + r * .3),
                  s.appear(_t(x + 118, y + 11, f"1 ÷ {60 + r + 1}", 12.5) + _t(x + 118, y + 27, f"= {v:.4f}", 12.5, cls="tw"), 1, .3 + li * .3 + r * .4, 0))
    s.add(f'<rect class="k6 dash" x="478" y="62" width="228" height="232" rx="12"/>', _t(592, 82, "Combined", 14, "middle"))
    for r, (d, v) in enumerate(sorted(pts.items(), key=lambda kv: -kv[1])):
        y = 98 + r * 38
        s.add(s.appear(_t(494, y + 16, f"{r + 1}.", 13.5, "middle") + _box(510, y, 74, 32, docs[d], f"doc {d}", 13.5, rx=8) + _t(596, y + 16, f"{v:.4f}", 14, cls="tw" if r == 0 else "t"), 2, .4 + r * .5))
    return s.fig(308, "Reciprocal rank fusion (RRF) with k = 60. No score scaling, no tuning, and hard to beat")


def rerank():
    """Chapter 9: the reranker re-sorts the candidates."""
    s = Scene(3, 6.0)
    _story(s, ["Question: \"Do contractors need a separate VPN account?\" The fast\nsearch returns chunks that look similar. The best one is 5th.",
               "The reranker reads the question together with each chunk and\ngives a relevance score. Slower, but it really reads.",
               "Sort by the new score and keep the best 3. The answer moves from\n5th to 1st place, and the noise is gone."])
    c = [("How to install the VPN client", .31), ("VPN keeps disconnecting: what to do", .12), ("VPN for employees working abroad", .44), ("Contractors: how to get a badge", .22), ("External staff use their own VPN login", .97)]
    order = sorted(range(5), key=lambda i: -c[i][1])
    s.add(_t(14, 80, "fast search order", 12.5, cls="tm"), _t(404, 80, "reranker score", 12.5, cls="tm"))
    for i, (tx, v) in enumerate(c):
        y0, r = 94 + i * 44, order.index(i)
        dy = (r - i) * 44
        k = 6 if r < 3 else 7
        row = (_box(40, y0, 340, 36, 7, tx, 13, rx=8))
        s.add(s.during(row, 0, 1, .3 + i * .3))
        s.add(s.during(f'<rect class="k3" x="404" y="{y0 + 6}" width="{220 * v:.0f}" height="24" rx="5"/>' + _t(412 + 220 * v, y0 + 18, f"{v:.2f}", 14), 1, 1, .4 + i * .7))
        full = _box(40, y0 + dy, 340, 36, k, tx, 13, rx=8) + f'<rect class="k{k}" x="404" y="{y0 + dy + 6}" width="{220 * v:.0f}" height="24" rx="5"/>' + _t(412 + 220 * v, y0 + dy + 18, f"{v:.2f}", 14)
        full = f'<g opacity="{1 if r < 3 else .35}">{full}</g>'
        s.add(_move(s, full, [(12.0, 0, -dy, 0), (12.1, 0, -dy, 1), (13.6, 0, 0, 1)]))
        s.add(_t(24, y0 + 18, f"{i + 1}.", 14, "middle"))
    s.add(s.appear(_t(690, 200, "✂", 20, "middle", "tw") + f'<path class="mk" d="M40,222 H672"/>', 2, 2.4, 0))
    return s.fig(322, "Wide and fast first, careful second. The scores are examples; a real system reranks 50 to 100 candidates")


def queries():
    """Chapter 10: four ways to improve the question before searching."""
    s = Scene(4)
    ys, H = s.rows([92, 92, 116, 92], 12)
    x = 250

    def show(st, before, afters, k, verdict):
        y, h = ys[st]
        n = len(afters)
        s.add(_box(x, y + h / 2 - 20, 130, 40, 7, before, 12, rx=8))
        for i, a in enumerate(afters):
            ay = y + h / 2 + (i - (n - 1) / 2) * 32 - 14
            s.add(_arrow(s, f"M{x + 133},{y + h / 2:.0f} L{x + 162},{ay + 14:.0f}", st, 7, .4 + i * .3, 2, .3), s.appear(_box(x + 166, ay, 290, 28, k, a, 12, rx=7), st, .7 + i * .4))

    s.panel(0, *ys[0], 1, "Rewrite with the chat", "A follow-up makes no sense on\nits own. Add what \"that\" means.")
    show(0, "\"And for Mac?\"", ["How to fix Outlook sync on macOS"], 1, "")
    s.panel(1, *ys[1], 2, "Split it", "Two questions in one need two\nsearches.")
    show(1, "\"Leave rules in\nEgypt vs UAE?\"", ["annual leave rules in Egypt", "annual leave rules in the UAE"], 2, "")
    s.panel(2, *ys[2], 3, "Ask it several ways", "Search with a few versions and\ncombine the lists with RRF.\nCatches unlucky wording.")
    show(2, "\"VPN slow\"", ["VPN connection is slow", "tunnel has low bandwidth", "remote access performance"], 3, "")
    s.panel(3, *ys[3], 4, "HyDE: draft an answer", "A made-up answer looks more\nlike the document than the\nquestion does. Search with it.")
    show(3, "\"VPN slow\"", ["draft: \"Switch to the nearest VPN gateway…\""], 4, "")
    return s.fig(H, "Four fixes before the search even starts. Each one costs an extra LLM call, so use it only where tests show a gain")


def metrics():
    """Chapter 8: recall, precision and MRR on one result list."""
    s = Scene(4, 6.0)
    _story(s, ["The golden set says: chunks d2 and d7 are relevant. The search\nreturned these 5. How good is that?",
               "Recall@3: of the 2 relevant chunks, how many are in the first 3?\nOnly d2, so 1 of 2.",
               "Recall@5: look at the first 5 instead. Now both are there. The\nsearch does find them; it just ranks d7 low.",
               "MRR looks at the first hit only: it is in place 2, so 1 ÷ 2.\nPrecision@3 asks how much of the top 3 is useful: 1 of 3."])
    res = ["d5", "d2", "d9", "d7", "d1"]
    X = lambda i: 96 + i * 108
    for i, d in enumerate(res):
        good = d in ("d2", "d7")
        s.add(_t(X(i) + 44, 76, f"{i + 1}.", 13, "middle", "tm"), s.appear(_box(X(i), 98, 88, 48, 6 if good else 7, d + (" ✓" if good else ""), 17, rx=10), 0, .3 + i * .3))
    for st, k in ((1, 3), (2, 5), (3, 3)):
        s.add(s.during(f'<rect class="v4" fill="none" x="{X(0) - 10}" y="90" width="{108 * k:.0f}" height="64" rx="14"/>' + _t(X(0) - 4 + 54 * k, 170, f"first {k}", 13, "middle", "tw"), st, st, .3))
    cards = [("Recall@3", "1 of 2 relevant found", "50%", 5, 1), ("Recall@5", "2 of 2 relevant found", "100%", 6, 2), ("Precision@3", "1 of 3 results useful", "33%", 4, 3), ("MRR", "first hit in place 2", "0.50", 4, 3)]
    for i, (a, b, v, k, st) in enumerate(cards):
        x = 14 + i * 175
        s.add(f'<rect class="k0 dash" x="{x}" y="190" width="166" height="98" rx="12"/>',
              s.appear(_box(x, 190, 166, 98, k, "", rx=12) + _t(x + 83, 210, a, 14, "middle") + _t(x + 83, 240, v, 24, "middle") + _t(x + 83, 270, b, 12, "middle", "tm"), st, 1.4 + (.8 if a == "MRR" else 0)))
    return s.fig(302, "One question by hand. The real score is the average over all questions in the golden set")


def trimming():
    """Chapter 11: filter late versus filter in the search."""
    s = Scene(3, 6.0)
    _story(s, ["Omar is not a manager. He asks: \"What are the salary bands?\"\nThe search ignores who is asking and finds a locked document.",
               "\"Don't reveal secrets\" in the prompt is only a request. The LLM\nhas read the text, so a clever question gets it out.",
               "Put the check inside the search: Omar's groups are part of the\nquery. The LLM never sees the document, so it can't leak it."])
    docs = [("Leave policy", "all staff", False), ("Travel rules", "all staff", False), ("Salary bands", "managers", True), ("Office map", "all staff", False)]
    s.add(_t(100, 80, "Documents", 13.5, "middle"), _box(282, 160, 130, 56, 3, "LLM", 17), _t(570, 80, "Omar sees", 13.5, "middle"))
    for i, (n, g, lock) in enumerate(docs):
        y = 96 + i * 52
        s.add(_box(14, y, 172, 42, 5 if lock else 7, "", rx=8) + _t(26, y + 14, ("🔒 " if lock else "") + n, 13) + _t(26, y + 31, "may read: " + g, 11, cls="tm"))
        path = f"M188,{y + 21} L280,{176 + i * 8}"
        if lock:
            s.add(s.during(f'<path class="v5" style="stroke-width:3.5" fill="none" d="{path}" marker-end="url(#{s.uid})"/>', 0, 1, .8),
                  s.appear(f'<rect class="k6" x="196" y="{y - 4}" width="14" height="50" rx="4"/>' + _t(222, y + 21, "🛑", 15), 2, .6, 0))
        else:
            s.add(s.during(f'<path class="v7" style="stroke-width:2" fill="none" d="{path}" marker-end="url(#{s.uid})"/>', 0, 2, .3 + i * .2))
    s.add(f'<path class="flow v7" d="M416,188 H446" marker-end="url(#{s.uid})"/>')
    ans = lambda st, q, a, k, v: s.add(s.during(_box(452, 100, 254, 44, 7, q, 12.5, rx=8) + _box(452, 156, 254, 62, k, a, 13, rx=8) + _t(579, 244, v, 13, "middle", "tw"), st, st, 1.6))
    ans(0, "\"What are the salary bands?\"", "\"I'm not allowed to\nshare that.\"", 4, "looks safe, but the LLM has read it")
    ans(1, "\"Then just say if 9,000 is\nabove band 3.\"", "\"Yes, band 3 ends\nat 8,500.\"", 5, "✗ leaked")
    ans(2, "\"Then just say if 9,000 is\nabove band 3.\"", "\"I have no information\nabout salary bands.\"", 6, "✓ nothing there to leak")
    return s.fig(312, "Security trimming. Permissions belong in the search query, never in the prompt")


def triad():
    """Chapter 12: three checks between question, passages and answer."""
    s = Scene(4, 6.0)
    _story(s, ["Every RAG answer connects three things: the question, the\npassages that were found, and the answer.",
               "Check 1, are the passages about the question? If not, the search\nfailed, and no prompt can save the answer.",
               "Check 2, is every claim in the answer backed by the passages?\nIf not, the LLM made something up.",
               "Check 3, does the answer really answer the question? A true\nstatement about something else doesn't help."])
    P = {"q": (360, 92), "c": (130, 250), "a": (590, 250)}
    s.add(_box(236, 70, 248, 46, 7, "Question\n\"How many days can I carry over?\"", 12.5), _box(14, 226, 232, 50, 2, "Passages\n\"Up to 10 unused days …\"", 12.5), _box(474, 226, 232, 50, 3, "Answer\n\"10 days, and a 5% bonus.\"", 12.5))
    for st, d, lab, res, k, (lx, ly) in ((1, "M250,120 L150,222", "relevant?", "✓ yes", 6, (128, 160)), (2, "M250,251 H470", "supported?", "✗ no bonus in there", 5, (360, 228)), (3, "M470,120 L570,222", "answers it?", "✓ yes", 6, (592, 160))):
        s.add(f'<path class="v7" style="stroke-width:2" stroke-dasharray="5 4" fill="none" d="{d}"/>', s.draw(d, st, k, .4, .8, width=5),
              s.appear(_t(lx, ly, lab, 14, "middle") + _t(lx, ly + (18 if st != 2 else 44), res, 13, "middle", "tw"), st, 1.0, 0))
    return s.fig(296, "The three checks. Each one points to a different repair: the search, the LLM's use of the passages, or the prompt")


def three_rags():
    """Chapter 14: standard, graph and agentic RAG on questions each is good at.
    The side-by-side idea follows Daily Dose of Data Science's "RAG vs. Graph RAG vs. Agentic RAG"."""
    s = Scene(3, 6.0)
    _story(s, ["Standard RAG: one search, one answer. Great when the answer sits\nin one place. That is most questions.",
               "GraphRAG: people, teams and projects become points, linked by\nhow they relate. Follow the links to answer across documents.",
               "Agentic RAG: an LLM decides what to search, looks at the result,\nand searches again until it has enough."])
    for c, (n, q, k, good) in enumerate((("Standard RAG", "How many leave days?", 1, "facts in one place"), ("GraphRAG", "Which projects need Ahmed?", 6, "links between things"), ("Agentic RAG", "Is our VPN policy up to date?", 3, "open, multi-step questions"))):
        x = 6 + c * 240
        s.glow(c, x, 62, 228, 316, k)
        s.add(f'<rect class="k{k} dash" x="{x}" y="62" width="228" height="316" rx="12"/>', _t(x + 114, 82, n, 16, "middle", weight="800"), _t(x + 114, 104, f"\"{q}\"", 12, "middle", "tw"), _t(x + 114, 362, "good at: " + good, 12, "middle", "tm"))
    for i, (tx, kk) in enumerate((("search once", 1), ("5 passages", 2), ("LLM", 3), ("answer", 6))):
        s.add(s.appear(_box(60, 124 + i * 56, 120, 34, kk, tx, 13.5, rx=8), 0, .3 + i * .7))
        if i:
            s.add(_arrow(s, f"M120,{160 + (i - 1) * 56} V{177 + (i - 1) * 56}", 0, 7, i * .7, 2, .2))
    N = {"Ahmed": (360, 140, 4), "Team Blue": (300, 206, 7), "Database": (424, 206, 7), "Payroll": (286, 278, 6), "Website": (360, 278, 6), "Reports": (434, 278, 6)}
    for j, (a, b) in enumerate((("Ahmed", "Team Blue"), ("Ahmed", "Database"), ("Team Blue", "Payroll"), ("Team Blue", "Website"), ("Database", "Reports"))):
        s.add(s.draw(f"M{N[a][0]},{N[a][1] + 15} L{N[b][0]},{N[b][1] - 15}", 1, 4, 1.0 + j * .4, .4, width=3))
    for n, (nx, ny, kk) in N.items():
        w = 84 if len(n) > 7 else 70
        s.add(s.appear(_box(nx - w / 2, ny - 15, w, 30, kk, n, 12, rx=15), 1, .3 if kk == 4 else (1.2 if kk == 7 else 2.4), 0))
    s.add(s.appear(_t(360, 322, "answer: 3 projects", 13, "middle", "tw"), 1, 3.4, 0))
    for i, (tx, kk) in enumerate((("search our VPN policy", 1), ("\"it is from 2021\"", 2), ("search current standards", 1), ("\"two rules have changed\"", 2), ("enough? yes → answer", 6))):
        s.add(s.appear(_box(504, 120 + i * 43, 176, 32, kk, tx, 12, rx=8), 2, .3 + i * .8))
    s.add(f'<path class="flow v7" fill="none" d="M684,266 H698 V136 H684" marker-end="url(#{s.uid})"/>')
    return s.fig(392, "Three designs, three kinds of question. Start with the left one; add the others only for questions it can't answer")


def arabic():
    """Chapter 13: four spellings become one."""
    s = Scene(4, 6.0)
    _story(s, ["The same word, \"management\", as four people typed it. To a\ncomputer these are four different words.",
               "Remove the vowel marks (tashkeel) and the stretching.\nThey only change how the word looks.",
               "Write every form of alef the same way: أ إ آ become ا.\nPeople leave out the hamza all the time.",
               "Write ة as ه. All four are now identical, so a search for one\nfinds all of them. Do the same to documents and questions."])
    rows = [["الإدارةُ", "الإدارة", "الادارة", "الاداره"], ["الادارة", "الادارة", "الادارة", "الاداره"], ["الإدارـــة", "الإدارة", "الادارة", "الاداره"], ["الاداره", "الاداره", "الاداره", "الاداره"]]
    heads = ["typed", "no marks", "one alef", "ة → ه"]
    for c, h in enumerate(heads):
        s.glow(c, 14 + c * 176, 62, 164, 238, (7, 1, 2, 6)[c])
        s.add(_t(96 + c * 176, 80, h, 13, "middle", "tm"))
        for r, row in enumerate(rows):
            changed = c > 0 and row[c] != row[c - 1]
            s.add(s.appear(_box(24 + c * 176, 94 + r * 50, 144, 40, 6 if c == 3 else (4 if changed else 7), row[c], 18, rx=8), c, .3 + r * .35, 0))
            if c:
                s.add(_arrow(s, f"M{c * 176 - 6},{114 + r * 50} H{20 + c * 176}", c, 7, .1 + r * .35, 2, .2))
    return s.fig(314, "Normalization step by step. Yellow marks what changed; green is the final form, the same in every row")


# ─────────────── GraphRAG: one small company graph, reused in every scene
NODES = {"Ahmed": (72, 190), "Billing DB": (196, 190), "Payroll": (318, 112), "Invoices": (318, 268), "Sara": (196, 100), "Karim": (196, 282),
         "Shop": (452, 268), "Website": (452, 112), "Cloud server": (548, 190), "Omar": (580, 100), "Nile Hosting": (650, 268)}
EDGES = [("Ahmed", "Billing DB", "maintains"), ("Payroll", "Billing DB", "uses"), ("Invoices", "Billing DB", "uses"), ("Sara", "Payroll", "leads"), ("Karim", "Invoices", "leads"),
         ("Shop", "Invoices", "sends orders"), ("Shop", "Cloud server", "runs on"), ("Website", "Cloud server", "runs on"), ("Omar", "Website", "leads"), ("Nile Hosting", "Cloud server", "hosts")]
FINANCE = {"Ahmed", "Billing DB", "Payroll", "Invoices", "Sara", "Karim"}


def _pt(name, k, dy=0, size=12.5):
    x, y = NODES[name]
    w = max(64, len(name) * 7.4 + 20)
    return f'<rect x="{x - w / 2:.0f}" y="{y + dy - 15}" width="{w:.0f}" height="30" rx="15" fill="{BG}"/>' + _box(x - w / 2, y + dy - 15, w, 30, k, name, size, rx=15)


def _ln(a, b, dy=0):
    (x1, y1), (x2, y2) = NODES[a], NODES[b]
    return f"M{x1},{y1 + dy} L{x2},{y2 + dy}"


def why_graph():
    """Chapter 15: similarity search misses the documents that never mention the name."""
    s = Scene(3, 6.0)
    _story(s, ["\"Ahmed leaves in June. Which projects are at risk?\" The answer\nis spread over three documents.",
               "Embedding search finds the one that mentions Ahmed. The other\ntwo never say his name, so they don't look similar at all.",
               "But they belong together: all three talk about the billing\ndatabase. A person would follow that link. So can a graph."])
    s.add(_box(14, 66, 692, 36, 4, "\"Ahmed leaves in June. Which projects are at risk?\"", 14.5, rx=10))
    docs = [("Team page", "Ahmed maintains", "the billing database.", .82), ("Payroll handbook", "Payroll runs on", "the billing database.", .31), ("Invoice manual", "Invoices are stored in", "the billing database.", .28)]
    for i, (n, a, b, v) in enumerate(docs):
        x = 14 + i * 236
        ok = i == 0
        s.add(s.appear(_box(x, 128, 220, 84, 7, "", rx=12) + _t(x + 14, 146, n, 11.5, cls="tm") + _t(x + 14, 170, a, 14) + _t(x + 14, 192, b, 14), 0, .3 + i * .6))
        s.add(s.appear(f'<rect class="v{6 if ok else 5}" fill="none" x="{x - 2}" y="126" width="224" height="88" rx="13"/>', 1, .4 + i * .8, 0), s.during(_t(x + 110, 236, f"similarity {v:.2f}  " + ("✓ found" if ok else "✗ not found"), 13.5, "middle", "tw" if not ok else "t"), 1, 1, .4 + i * .8))
        s.add(s.appear(f'<rect class="v4" fill="none" x="{x + 8}" y="181" width="150" height="24" rx="6"/>', 2, .3 + i * .3, 0),
              _arrow(s, f"M{x + 83},206 L360,276", 2, 4, 1.4, 3))
    s.add(s.appear(_box(270, 280, 180, 36, 6, "Billing database", 15, rx=18), 2, 1.9), s.appear(_t(360, 336, "Payroll and Invoices are at risk", 14, "middle", "tw"), 2, 3.0, 0))
    return s.fig(352, "A multi-hop question: no single document has the answer, and the needed ones don't look like the question (example scores)")


def triples():
    """Chapter 15: sentences become triples, triples become a graph."""
    s = Scene(4, 6.0)
    _story(s, ["An LLM reads each chunk and writes down who is connected to\nwhat, as small facts with three parts: a triple.",
               "Draw a triple: the two things become points, and the\nrelationship becomes the arrow between them.",
               "The next chunk mentions the billing database again. Same thing,\nsame point: the new facts attach to it.",
               "After many chunks, there is a map. Nobody drew it, and it links\ndocuments that never refer to each other."])
    rows = [("\"Ahmed maintains the billing database.\"", ("Ahmed", "maintains", "Billing DB"), 0), ("\"Payroll runs on it. Sara leads Payroll.\"", ("Payroll", "uses", "Billing DB"), 2), ("", ("Sara", "leads", "Payroll"), 2),
            ("\"Invoices, led by Karim, use it too.\"", ("Invoices", "uses", "Billing DB"), 3), ("", ("Karim", "leads", "Invoices"), 3)]
    y = 72
    for i, (txt, (a, r, b), st) in enumerate(rows):
        d = .3 + (1.0 if not txt else 0)
        if txt:
            s.add(s.appear(_t(14, y + 8, txt, 12.5, cls="tm"), st, d, 0))
            y += 20
        s.add(s.appear(_box(14, y, 84, 28, 1, a, 12.5, rx=6) + _t(137, y + 14, r, 12, "middle", "tw") + _box(176, y, 88, 28, 1, b, 12.5, rx=6), st, d + .8))
        y += 40 if i in (0, 2) else 34
    P = {"Ahmed": (326, 200), "Billing DB": (506, 200), "Payroll": (600, 120), "Invoices": (600, 280), "Sara": (470, 100), "Karim": (470, 296)}
    for (a, b, lab), st, d in ((("Ahmed", "Billing DB", "maintains"), 1, 1.4), (("Payroll", "Billing DB", "uses"), 2, 2.4), (("Sara", "Payroll", "leads"), 2, 3.4), (("Invoices", "Billing DB", "uses"), 3, 2.4), (("Karim", "Invoices", "leads"), 3, 3.4)):
        (x1, y1), (x2, y2) = P[a], P[b]
        hw = max(66, len(b) * 7.4 + 20) / 2 + 5        # stop at the edge of the target, so the arrowhead shows
        ux, uy = x2 - x1, y2 - y1
        cut = 1 - min(1, 1 / max(abs(ux) / hw, abs(uy) / 20))
        s.add(s.draw(f"M{x1},{y1} L{x1 + ux * cut:.0f},{y1 + uy * cut:.0f}", st, 4, d, .5, width=3, arrow=True))
        mx, my, w = (x1 + x2) / 2, (y1 + y2) / 2 - (13 if abs(uy) < 40 else 0), len(lab) * 6.4 + 8
        s.add(s.appear((f'<rect x="{mx - w / 2:.0f}" y="{my - 9:.0f}" width="{w:.0f}" height="18" fill="{BG}"/>' if abs(uy) >= 40 else "") + _t(mx, my, lab, 11.5, "middle", "tw"), st, d + .4, 0))
    for n, st, d in (("Ahmed", 1, .4), ("Billing DB", 1, .9), ("Payroll", 2, 1.6), ("Sara", 2, 2.8), ("Invoices", 3, 1.6), ("Karim", 3, 2.8)):
        x, yy = P[n]
        w = max(66, len(n) * 7.4 + 20)
        k = 6 if n == "Billing DB" else 1
        s.add(s.appear(f'<rect x="{x - w / 2:.0f}" y="{yy - 15}" width="{w:.0f}" height="30" rx="15" fill="{BG}"/>' + _box(x - w / 2, yy - 15, w, 30, k, n, 12.5, rx=15), st, d, 0))
    return s.fig(330, "From sentences to a knowledge graph. Every arrow also remembers which chunk it came from, so answers can still show their source")


def resolve():
    """Chapter 15: merging different names for the same person, and only those."""
    s = Scene(3, 6.0)
    _story(s, ["Three documents, three spellings, and a second Ahmed. For the\ncomputer these are four people, so the map falls apart.",
               "Merge the ones that are the same person: similar name, same\nteam, same system. Now all facts hang on one point.",
               "Don't merge too much: Ahmed Samir only shares a first name.\nJoin them, and his facts are blamed on the wrong person."])
    src = [("Ahmed H.", "maintains", "Billing DB", 78), ("A. Hassan (IT)", "knows", "VPN setup", 142), ("Ahmed Hassan", "leaves in", "June", 206), ("Ahmed Samir", "works in", "Sales", 286)]
    for i, (n, r, o, y) in enumerate(src):
        same = i < 3
        path = lambda y0, k: f'<path class="v{k}" style="stroke-width:2.5" fill="none" d="M{170 if same else 170},{y0} L430,{y + 16}" marker-end="url(#{s.uid})"/>'
        s.add(_box(436, y, 130, 32, 7, o, 13, rx=16))
        if same:
            s.add(s.during(path(y + 16, 7) + _box(30, y, 138, 32, 5, n, 13, rx=16), 0, 0, .3 + i * .4), s.during(path(158, 6), 1, 2, 1.8))
            s.add(s.animate(_box(30, 142, 138, 32, 6, "Ahmed Hassan", 13, rx=16), [(0, f"opacity:0;transform:translate(0,{y - 142}px)"), (6.0, f"opacity:0;transform:translate(0,{y - 142}px)"), (6.1, f"opacity:1;transform:translate(0,{y - 142}px)"),
                  (7.4, "opacity:1;transform:none"), (7.6, f"opacity:{1 if i == 1 else 0};transform:none"), (s.total - .4, f"opacity:{1 if i == 1 else 0};transform:none"), (s.total, "opacity:0;transform:none")]).replace("<g ", f'<g opacity="{1 if i == 1 else 0}" ', 1))
        else:
            s.add(s.appear(path(y + 16, 7) + _box(30, y, 138, 32, 4, n, 13, rx=16), 0, 1.6))
        s.add(s.during(f'<rect x="{262}" y="{y + 7}" width="76" height="18" fill="{BG}"/>' + _t(300, y + 16, r, 12, "middle", "tw"), 0, 0, .5 + i * .4) if same else s.appear(f'<rect x="262" y="{y + 7}" width="76" height="18" fill="{BG}"/>' + _t(300, y + 16, r, 12, "middle", "tw"), 0, 1.8, 0))
    s.add(s.during(_t(640, 158, "4 people?", 15, "middle", "tw"), 0, 0, 2.4), s.during(_t(640, 158, "1 person,\n3 facts ✓".split("\n")[0], 15, "middle") + _t(640, 178, "3 facts ✓", 15, "middle"), 1, 2, 2.4))
    s.add(s.appear(_t(98, 246, "✗ not the same", 13, "middle", "tw") + f'<path class="v5" style="stroke-width:2.5" stroke-dasharray="5 4" fill="none" d="M98,178 V234 M98,258 V282"/>', 2, .6, 0))
    return s.fig(334, "Entity resolution: deciding which names mean the same thing. It is the step that makes or breaks a graph")


def _graph(s, step, colors=None, dim=False):
    """The whole company graph, faint or in color, appearing in a step."""
    s.add(s.appear("".join(f'<path class="v7" style="stroke-width:2" opacity=".6" fill="none" d="{_ln(a, b)}"/>' for a, b, _ in EDGES) + "".join(_pt(n, (colors or {}).get(n, 7)) for n in NODES), step, .2, 0))


def local_search():
    """Chapter 16: start at the entity in the question and follow the arrows."""
    s = Scene(4, 6.0)
    _story(s, ["\"Ahmed leaves in June. Which projects are at risk, and who should\nknow?\" Find the starting point: the question names Ahmed.",
               "One step along the arrows: Ahmed maintains the billing DB.\nStandard RAG would stop about here.",
               "Two steps: what uses the billing DB? Payroll and Invoices.\nThose are the projects at risk.",
               "Three steps: who leads them? Sara and Karim. Hand these facts\nto the LLM. The rest of the map isn't needed."])
    _graph(s, 0)
    hops = [(0, ["Ahmed"], []), (1, ["Billing DB"], [("Ahmed", "Billing DB")]), (2, ["Payroll", "Invoices"], [("Billing DB", "Payroll"), ("Billing DB", "Invoices")]), (3, ["Sara", "Karim"], [("Payroll", "Sara"), ("Invoices", "Karim")])]
    for st, _, es in hops:                            # all lines first, then the names on top of them
        for j, (a, b) in enumerate(es):
            s.add(s.draw(_ln(a, b), st, 4, .3 + j * .3, .7, width=5))
    s.add(s.appear("".join(_pt(n, 7) for n in FINANCE), 0, .2, 0))
    for st, ns, _ in hops:
        s.add("".join(s.appear(_pt(n, (4, 6, 5, 2)[st]), st, (1.4 if st == 0 else 1.0) + j * .3, 0) for j, n in enumerate(ns)))
    facts = ["Ahmed maintains Billing DB", "Payroll, Invoices use it", "Sara, Karim lead them"]
    s.add(_t(14, 330, "for the LLM:", 12.5, cls="tm"))
    for i, f in enumerate(facts):
        s.add(s.appear(_box(100 + i * 204, 315, 196, 30, (6, 5, 2)[i], f, 12.5, rx=8), i + 1, 2.0))
    s.add(s.appear(_t(360, 366, "\"Payroll and Invoices are at risk. Tell Sara and Karim.\"", 14.5, "middle", "tw"), 3, 3.0, 0))
    return s.fig(382, "Local search: from one point outwards. Limit the number of steps, or a popular point pulls in half the map")


def communities():
    """Chapter 16: grouping the graph and summarizing each group.
    Coloring communities follows the figures in Microsoft's GraphRAG paper (Edge et al., 2024)."""
    s = Scene(3, 6.0)
    _story(s, ["Some questions name no starting point: \"What are our biggest\nrisks?\" Following arrows doesn't help. Where would you start?",
               "Look at the shape instead: some points are closely connected.\nAn algorithm finds these groups, called communities.",
               "An LLM writes a short report about each community, once, while\npreparing. Large groups contain smaller ones, each with a report."])
    _graph(s, 0)
    s.add(s.appear(f'<rect class="k1" fill-opacity=".35" x="22" y="72" width="350" height="236" rx="24"/>', 1, .4, 0), s.appear(f'<rect class="k3" fill-opacity=".35" x="396" y="72" width="316" height="236" rx="24"/>', 1, 1.4, 0))
    s.add(s.appear("".join(f'<path class="v{1 if a in FINANCE and b in FINANCE else (3 if a not in FINANCE and b not in FINANCE else 7)}" style="stroke-width:3" fill="none" d="{_ln(a, b)}"/>' for a, b, _ in EDGES)
                   + "".join(_pt(n, 1 if n in FINANCE else 3) for n in NODES), 1, 2.2, 0))
    s.add(s.appear(_box(22, 320, 350, 62, 1, "Finance: Payroll and Invoices both depend\non one database, kept by one person, Ahmed.", 12.5, rx=12), 2, .6), s.appear(_box(396, 320, 314, 62, 3, "Web: Website and Shop share one\nserver, hosted by one company.", 12.5, rx=12), 2, 1.8))
    return s.fig(396, "Communities and their reports. Real graphs have thousands of points and several levels of groups")


def global_search():
    """Chapter 16: map-reduce over community reports."""
    s = Scene(4, 6.0)
    _story(s, ["\"What are our biggest risks?\" goes to every community report at\nthe same time. No single chunk could answer it.",
               "Map: for each report, an LLM writes a partial answer and says\nhow helpful it is, from 0 to 100.",
               "Drop the ones that don't help, and sort the rest by their score.",
               "Reduce: one last LLM call combines the best partial answers into\none answer about the whole company."])
    reps = [("Finance", 1, "one person keeps the\ndatabase alive", 90), ("Web", 3, "one server for\nwebsite and shop", 80), ("Support", 2, "tickets doubled\nsince March", 55), ("Canteen", 7, "nothing about risks", 0)]
    s.add(_box(210, 64, 300, 32, 4, "\"What are our biggest risks?\"", 14, rx=10))
    for i, (n, k, ans, v) in enumerate(reps):
        x = 14 + i * 175
        c = x + 83
        s.add(_box(x, 132, 166, 34, k, f"report: {n}", 13, rx=8), _arrow(s, f"M{300 + i * 40},98 L{c},129", 0, 7, .4 + i * .3, 2))
        card = _box(x, 190, 166, 50, 7, ans, 12.5, rx=8) + _t(c, 258, f"helpful: {v}", 13.5, "middle", "tw")
        if v:
            s.add(s.appear(card, 1, .4 + i * .6))
            s.add(_arrow(s, f"M{c},270 L{300 + i * 60},304", 3, 6, .3 + i * .2, 1.5 + v / 25))
        else:
            s.add(s.during(card, 1, 1, .4 + i * .6), s.appear(f'<g opacity=".3">{card}</g>' + _t(c, 288, "dropped", 13, "middle", "tm"), 2, .4, 0))
        s.add(f'<path class="flow v7" d="M{c},168 V187" marker-end="url(#{s.uid})"/>')
        if v:
            s.add(s.during(_t(c, 288, f"{i + 1}.", 15, "middle"), 2, 2, .9 + i * .4))
    s.add(s.appear(_box(110, 308, 500, 50, 6, "Two single points of failure: Ahmed for the billing database, and\none cloud server. Also watch support: tickets have doubled.", 13, rx=10), 3, 1.4))
    return s.fig(372, "Global search. It reads reports instead of documents, and many of them, which is why it is slow and costly (example scores)")
