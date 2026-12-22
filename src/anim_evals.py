"""Animated scenes for the evaluation notebook. Built on anim.Scene; see src/anim.py for how scenes work."""
import random

from anim import Scene, _story, _t
from anim_agents import BG, _arrow
from anim_rag import _move
from svg import _box


def _dot(cx, cy, k, r=6):
    return f'<circle class="k{k}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r}"/>'


def small_demo():
    """Chapter 1: five questions hide what three hundred show."""
    s = Scene(3, 6.0)
    _story(s, ["The demo: 5 questions, 5 good answers. Everybody is happy.\nBut 3% of all answers are wrong, and you can't see it here.",
               "The same system on 300 questions. Now the 9 wrong answers\nshow up, and you can read them one by one.",
               "Set the bar before you test: at least 95% right, and nothing\ndangerous. Then the result is a yes or no, not a feeling."])
    bad = {17, 48, 83, 121, 150, 188, 214, 259, 290}
    for i in range(300):
        x, y = 34 + (i % 30) * 15.4, 82 + (i // 30) * 19
        wrong = i in bad
        s.add(_dot(x, y, 0, 5))
        if i < 5:
            s.add(s.appear(_dot(x, y, 6, 5), 0, .3 + i * .35, 0))
    rows = [("".join(_dot(34 + (i % 30) * 15.4, 82 + (i // 30) * 19, 5 if i in bad else 6, 7 if i in bad else 5) for i in range(r * 30, r * 30 + 30) if i > 4)) for r in range(10)]
    for r, row in enumerate(rows):
        s.add(s.appear(row, 1, .2 + r * .25, 0))
    s.add(f'<rect class="k7 dash" x="514" y="66" width="192" height="200" rx="12"/>', _t(610, 88, "Result", 14, "middle"))
    for st, a, b, c, k in ((0, "5 of 5", "100%", "proves very little", 4), (1, "291 of 300", "97%", "9 answers to read", 7), (2, "291 of 300", "97% ≥ 95%", "PASS ✓", 6)):
        s.add(s.during(_t(610, 124, a, 15, "middle", "tm") + _t(610, 160, b, 26, "middle") + _box(534, 196, 152, 42, k, c, 13.5, rx=8), st, st, 2.2 if st < 2 else .6))
    return s.fig(284, "With a 3% error rate, 5 questions would show a mistake only about 1 time in 7")


def margins():
    """Chapter 2: the uncertainty around two scores shrinks with more cases."""
    s = Scene(3)
    ys, H = s.rows([96, 96, 96], 12)
    X = lambda v: 262 + (v - 70) * 440 / 28
    for i, (n, mo, mn, k, title, why) in enumerate(((60, 9.7, 9.0, 5, "60 test cases", "Each score could easily be 9 points\nhigher or lower by luck. The\nranges overlap almost fully."),
                                                   (300, 4.3, 4.0, 4, "300 test cases", "The ranges get narrower, but\nstill overlap. Promising, not\nproven."),
                                                   (3000, 1.4, 1.3, 6, "3,000 test cases", "The ranges no longer touch. Now\nyou can say: the new version is\nreally better."))):
        y, h = ys[i]
        s.panel(i, y, h, k, title, why)
        for j, (v, m, lab) in enumerate(((82, mo, "old 82%"), (85, mn, "new 85%"))):
            yy = y + 26 + j * 32
            kk = 7 if j == 0 else 2
            s.add(s.grow(f'<rect class="k{kk}" x="{X(v - m):.1f}" y="{yy - 9}" width="{X(v + m) - X(v - m):.1f}" height="18" rx="9"/>', i, X(v - m), .3 + j * .6),
                  s.appear(_dot(X(v), yy, 4, 5), i, .3 + j * .6, 0), s.appear(_t(X(98), yy, lab, 12.5, "end"), i, .6 + j * .6, 0))
        s.add("".join(_t(X(t), y + h - 11, f"{t}%", 11, "middle", "tm", None) for t in (75, 80, 85, 90)))
    return s.fig(H, "The same scores, 82% and 85%, measured on more and more cases. The bar is where the true score probably lies")


def judge():
    """Chapter 3: position bias in an LLM judge."""
    s = Scene(4, 6.0)
    _story(s, ["Ask an LLM judge which answer is better. It picks A.\nIs A really better, or did it win because it came first?",
               "Ask again with the order swapped. Now it picks B, again the\nfirst one. So it isn't judging quality at all.",
               "The rule: always ask both ways, and count a win only when the\nsame answer wins twice. This one is a tie.",
               "Another pair: answer C wins in both orders. That is a result\nyou can trust."])

    def pair(st, last, y, first, second, win):
        s.add(s.during(_box(60, y, 170, 44, 1 if first in "AC" else 2, f"answer {first}", 15, rx=10) + _t(145, y - 10, "shown first", 12, "middle", "tm")
                       + _box(260, y, 170, 44, 1 if second in "AC" else 2, f"answer {second}", 15, rx=10) + _t(345, y - 10, "shown second", 12, "middle", "tm"), st, last, .3),
              s.during(f'<path class="v7" style="stroke-width:2.5" d="M436,{y + 22} H476" marker-end="url(#{s.uid})"/>' + _box(482, y, 100, 44, 3, "judge", 15, rx=10), st, last, 1.0),
              s.during(_t(600, y + 22, f"picks {win}", 16, cls="tw") + f'<rect fill="none" class="v4" x="{56 if win == first else 256}" y="{y - 4}" width="178" height="52" rx="12"/>', st, last, 2.0))
    pair(0, 2, 88, "A", "B", "A")
    pair(1, 2, 172, "B", "A", "B")
    pair(3, 3, 88, "C", "D", "C")
    s.add(s.during("", 3, 3))
    pair(3, 3, 172, "D", "C", "C")
    s.add(s.during(_box(200, 244, 320, 40, 5, "A won once, B won once → no winner", 14.5, rx=10), 2, 2, .5), s.during(_box(200, 244, 320, 40, 6, "C won twice → C is better ✓", 14.5, rx=10), 3, 3, 3.4))
    return s.fig(298, "Position bias, and the simple trick that exposes it")


def claims():
    """Chapter 4: an answer is cut into claims and each is looked up."""
    s = Scene(3, 6.0)
    _story(s, ["The answer sounds perfect. Is it? Don't judge it as a whole:\ncut it into claims, small statements you can check.",
               "Look up every claim in the passages the system found. The first\ntwo are there. The third is nowhere.",
               "Count: 2 of 3 claims are supported, so groundedness is 67%.\nThe third one is a hallucination, however good it sounds."])
    s.add(_box(14, 66, 692, 40, 3, "\"You get 25 days of leave, can carry over 10, and get a 5% bonus for unused days.\"", 14, rx=10))
    cl = [("25 days of leave", True), ("carry over 10 days", True), ("5% bonus for unused days", False)]
    for i, (c, ok) in enumerate(cl):
        y = 132 + i * 52
        s.add(_move(s, _box(14, y, 230, 38, 7, c, 14, rx=8), [(.8 + i * .7, 120 + i * 80, -(y - 80), 0), (.9 + i * .7, 120 + i * 80, -(y - 80), 1), (2.0 + i * .7, 0, 0, 1)]))
        if ok:
            s.add(_arrow(s, f"M248,{y + 19} H452", 1, 6, .4 + i * 1.2, 3), s.appear(_t(350, y + 6, "found ✓", 13, "middle"), 1, .9 + i * 1.2, 0))
        else:
            s.add(s.draw(f"M248,{y + 19} H330", 1, 5, 2.8, .4, width=3), s.appear(_t(344, y + 19, "✗ not found", 13.5, cls="tw"), 1, 3.3, 0))
        s.add(s.appear(f'<rect fill="none" class="v{6 if ok else 5}" x="12" y="{y - 2}" width="234" height="42" rx="10"/>', 2, .2 + i * .3, 0))
    for i, (src, tx) in enumerate((("[hr-7.1]", "Employees get 25 days of leave."), ("[hr-7.5]", "Up to 10 days can be carried over."))):
        s.add(_box(458, 132 + i * 52, 248, 38, 2, "", rx=8), _t(468, 143 + i * 52, src, 11, cls="tm"), _t(468, 159 + i * 52, tx, 12.5))
    s.add(s.appear(_box(458, 240, 248, 40, 4, "groundedness = 2 ÷ 3 = 67%", 14.5, rx=10), 2, 1.4))
    return s.fig(300, "Checking an answer claim by claim. An LLM judge or a smaller model can do the lookup, once it is calibrated")


def paths():
    """Chapter 5: same outcome, different path."""
    s = Scene(3, 6.0)
    _story(s, ["Run A: the agent checks the device, asks the user, and then\nfixes it. The laptop works again.",
               "Run B: it restarts the laptop right away, without checking or\nasking. It works again too, so the outcome looks the same.",
               "Grade only the outcome, and both pass. Grade the path as well,\nand B fails: next time, someone loses unsaved work."])
    for r, (n, steps, st) in enumerate((("Run A", [("check device", 6), ("find the cause", 6), ("ask the user", 6), ("restart", 6), ("check again", 6)], 0), ("Run B", [("restart!", 5), ("", 0), ("", 0), ("", 0), ("\"all good\"", 4)], 1))):
        y = 84 + r * 84
        s.add(_t(14, y + 20, n, 15))
        for i, (lab, k) in enumerate(steps):
            x = 74 + i * 112
            if lab:
                s.add(s.appear(_box(x, y, 100, 40, k, lab, 12.5, rx=8), st, .3 + i * .5))
            else:
                s.add(s.appear(f'<rect class="k0 dash" x="{x}" y="{y}" width="100" height="40" rx="8"/>' + _t(x + 50, y + 20, "skipped", 12, "middle", "tm"), st, .8 + i * .3, 0))
            if i:
                s.add(f'<path class="v7" style="stroke-width:1.5" d="M{x - 11},{y + 20} H{x - 2}"/>')
        s.add(s.appear(_box(638, y, 68, 40, 6, "works", 13.5, rx=8), st, 3.2))
    for c, (h, a, b) in enumerate((("Outcome", "✓ pass", "✓ pass"), ("Path", "✓ pass", "✗ fail"), ("Release?", "yes", "no"))):
        x = 180 + c * 160
        s.add(s.appear(_t(x + 60, 254, h, 13.5, "middle", "tm") + _box(x, 268, 120, 30, 6, "A: " + a, 13.5, rx=8) + _box(x, 304, 120, 30, 6 if c == 0 else 5, "B: " + b, 13.5, rx=8), 2, .3 + c * .9))
    return s.fig(346, "Two runs with the same happy end. The steps an agent took are called its trajectory")


def repeat_runs():
    """Chapter 5: pass^k as ten users who each need five good runs."""
    s = Scene(3, 6.0)
    _story(s, ["An agent that succeeds 80% of the time. That sounds good, and\none run each for 10 users looks fine: 8 of them are happy.",
               "But people come back. After 3 tasks each, only about half of the\nusers have never seen a failure.",
               "After 5 tasks: 3 of 10. Reliability means working every time,\nnot most of the time."])
    fails = {(2, 0), (7, 0), (0, 1), (5, 2), (9, 2), (3, 3), (8, 4), (2, 3), (5, 4)}
    s.add("".join(_t(120 + u * 48, 78, f"user {u + 1}" if u == 0 else str(u + 1), 12, "middle", "tm") for u in range(10)))
    for k in range(5):
        st = 0 if k == 0 else (1 if k < 3 else 2)
        s.add(_t(78, 104 + k * 34, f"task {k + 1}", 12.5, "end", "tm"))
        for u in range(10):
            f = (u, k) in fails
            s.add(_dot(120 + u * 48, 104 + k * 34, 0, 12), s.appear(_dot(120 + u * 48, 104 + k * 34, 5 if f else 6, 12) + _t(120 + u * 48, 105 + k * 34, "✗" if f else "✓", 12, "middle"), st, .3 + (k - (0, 1, 3)[st]) * 1.2 + u * .08, 0))
    for st, last in ((0, 0), (1, 2), (2, 4)):
        good = [u for u in range(10) if not any((u, k) in fails for k in range(last + 1))]
        s.add(s.during("".join(f'<rect class="v6" fill="none" x="{102 + u * 48}" y="86" width="36" height="{36 + last * 34}" rx="16"/>' for u in good)
                       + _t(640, 130, f"{len(good)} of 10", 24, "middle") + _t(640, 158, "never saw a failure", 12, "middle", "tm") + _t(640, 188, f"0.8{'' if last == 0 else '³' if last == 2 else '⁵'} = {.8 ** (last + 1):.0%}", 14, "middle", "tw"), st, st, 2.6 if st else 1.6))
    return s.fig(268, "pass^k: the chance that all k runs work. A green frame marks users with only good runs so far")


def trace():
    """Chapter 6: reading a trace to find the step that went wrong."""
    s = Scene(4, 6.0)
    _story(s, ["\"The assistant gave me the wrong number.\" Open the trace of that\nrequest: every step is there, with its time and its data.",
               "Start at the end. The LLM answered \"5 days\". Did it have the\nright information?",
               "Go one step back. The search returned the 2019 policy. The LLM\ncopied it correctly: the search is to blame, not the LLM.",
               "So fix the search (hide outdated versions), and save this\nquestion as a new test case. It won't come back unnoticed."])
    sp = [("LLM: understand the question", 0, 400, 3), ("search the policies", 400, 300, 2), ("LLM: write the answer", 700, 1200, 3), ("check the sources", 1900, 100, 4)]
    s.add(_t(14, 80, "trace 7f3a…   2.0 s   $0.004", 12.5, cls="tm"))
    sc = 400 / 2000
    for i, (n, a, d, k) in enumerate(sp):
        y = 94 + i * 40
        s.add(_t(224, y + 15, n, 13, "end"), f'<line class="ax" x1="236" y1="{y + 32}" x2="640" y2="{y + 32}"/>',
              s.grow(f'<rect class="k{k}" x="{236 + a * sc:.0f}" y="{y}" width="{d * sc:.0f}" height="28" rx="5"/>', 0, 236 + a * sc, .4 + i * .8),
              s.appear(_t(244 + (a + d) * sc, y + 15, f"{d} ms", 12.5), 0, .9 + i * .8, 0))
    ring = lambda i, k: f'<rect class="v{k}" fill="none" x="8" y="{92 + i * 40}" width="700" height="34" rx="8"/>'
    s.add(s.during(ring(2, 4), 1, 1, .2), s.during(ring(1, 5), 2, 3, .2))
    for st, a, b, k in ((1, "input: question + 1 passage", "output: \"You can carry over 5 days.\"", 7), (2, "query: carry over leave", "result: HR Policy 2019 (outdated!)", 5), (3, "fix: search only current versions", "new test case: \"carry over leave\" → 10 days", 6)):
        s.add(s.during(_box(14, 270, 340, 38, k, a, 13, rx=8) + _box(366, 270, 340, 38, k, b, 13, rx=8), st, st, .8))
    return s.fig(322, "Debugging with a trace: walk backward from the wrong answer to the first step that went wrong")


def percentiles():
    """Chapter 7: average versus p50 and p95."""
    s = Scene(4, 6.0)
    d = [1.0, 1.1, 1.1, 1.2, 1.2, 1.3, 1.3, 1.4, 1.4, 1.5, 1.5, 1.6, 1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 9.0, 12.0]
    avg = sum(d) / len(d)
    _story(s, ["20 requests, one bar each: how long did the user wait?\nMost are quick. Two are terrible.",
               f"The average is {avg:.1f} s. Nobody waited {avg:.1f} s: it hides both the\nnormal case and the disaster.",
               "Sort them. The middle one is the p50: half of all users waited\n1.5 s or less. That is the normal experience.",
               "The p95: 95 of 100 requests are at least this fast. 9 seconds!\nHere you see what your unluckiest users go through."])
    order = list(range(20))
    random.Random(4).shuffle(order)
    base, H, x0, bw = 262, 15, 40, 31
    pos = {v: i for i, v in enumerate(order)}
    for i, v in enumerate(d):
        h = v * H
        k = 5 if v > 5 else 6
        bar = f'<rect class="k{k}" x="{x0 + i * bw}" y="{base - h:.0f}" width="{bw - 7}" height="{h:.0f}" rx="4"/>'
        dx = (pos[i] - i) * bw
        s.add(_move(s, bar, [(.2 + pos[i] * .1, dx, 0, 0), (.4 + pos[i] * .1, dx, 0, 1), (12.1, dx, 0, 1), (13.4, 0, 0, 1)]))
    s.add(f'<line class="ax" x1="30" y1="{base}" x2="670" y2="{base}"/>')
    s.add(s.during(f'<path class="mk" d="M30,{base - avg * H:.0f} H670"/>' + f'<rect x="250" y="{base - avg * H - 24:.0f}" width="150" height="20" fill="{BG}"/>' + _t(325, base - avg * H - 13, f"average: {avg:.1f} s", 14, "middle", "tw"), 1, 1, .4))
    for st, i, lab in ((2, 9, "p50 = 1.5 s"), (3, 18, "p95 = 9 s")):
        x = x0 + i * bw + (bw - 7) / 2
        s.add(s.appear(f'<path class="v4" style="stroke-width:3" fill="none" d="M{x},{base + 30} V{base + 6}" marker-end="url(#{s.uid})"/>' + _t(x, base + 42, lab, 14.5, "middle", "tw"), st, 1.8 if st == 2 else .4, 0))
    return s.fig(318, "Percentiles describe real users; the average describes nobody. Watch p50 for the usual case and p95 for the bad one")


def rollout():
    """Chapter 9: shadow, canary, full release."""
    s = Scene(4, 6.0)
    _story(s, ["Shadow: the new version gets a copy of every request, but its\nanswers are only recorded. Users see nothing of it.",
               "Canary: 5% of the users get the new version for real. Compare\ntheir numbers with everybody else's.",
               "Something is wrong: complaints double. Switch the 5% back in\nseconds. 95% of the users never noticed.",
               "Fixed and tried again: 5%, 25%, then everyone, with a check\nbefore each step."])
    s.add(_t(110, 80, "Users", 13.5, "middle"), _box(440, 92, 180, 46, 7, "old version", 15), _box(440, 216, 180, 46, 2, "new version", 15))
    U = [(40 + (i % 5) * 34, 104 + (i // 5) * 42) for i in range(20)]
    face = lambda i, k: _dot(U[i][0], U[i][1], k, 13)
    for st in range(4):
        new = {0: [], 1: [9], 2: [], 3: list(range(20))}[st]
        s.add(s.during("".join(face(i, 2 if i in new else 7) for i in range(20)), st, st) if st < 3 else "")
    s.add(s.during("".join(face(i, 7) for i in range(20)), 3, 3), )
    for n, (grp, d) in enumerate((([9], .4), ([3, 14, 17, 6], 1.6), ([i for i in range(20) if i not in (9, 3, 14, 17, 6)], 3.0))):
        s.add(s.during("".join(face(i, 2) for i in grp), 3, 3, d))
    a_old, a_new = "M210,150 C300,150 340,115 436,115", "M210,200 C300,200 340,239 436,239"
    w = lambda d, k, sw, dash="": f'<path class="v{k}" style="stroke-width:{sw}" {dash} fill="none" d="{d}" marker-end="url(#{s.uid})"/>'
    s.add(s.during(w(a_old, 7, 6), 0, 0, .3), s.during(w(a_new, 2, 3, 'stroke-dasharray="6 5"') + _t(330, 254, "a copy", 13, "middle", "tm"), 0, 0, 1.2), s.during(_t(530, 284, "answers recorded, not shown", 13, "middle", "tw"), 0, 0, 2.0))
    s.add(s.during(w(a_old, 7, 6) + _t(320, 112, "95%", 14, "middle"), 1, 1, .3), s.during(w(a_new, 2, 2) + _t(320, 250, "5%", 14, "middle"), 1, 1, .8), s.during(_t(530, 284, "watch: errors, cost, complaints", 13, "middle", "tw"), 1, 1, 1.6))
    s.add(s.during(w(a_old, 7, 6) + _t(320, 112, "100%", 14, "middle"), 2, 2, 1.8), s.during(f'<rect x="440" y="216" width="180" height="46" rx="10" fill="{BG}"/>' + _box(440, 216, 180, 46, 5, "✗ complaints × 2", 15), 2, 2, .3), s.during(_t(530, 284, "rolled back in seconds", 13, "middle", "tw"), 2, 2, 2.0))
    s.add(s.during(w(a_new, 2, 6) + _t(320, 250, "5% → 25% → 100%", 14, "middle"), 3, 3, .8), s.during(_t(530, 284, "✓ released", 13, "middle", "tw"), 3, 3, 3.6))
    return s.fig(300, "Releasing in small steps. Tests before the release find known problems; real users find the rest")


def retry_waves():
    """Chapter 10: three retry strategies during a short outage.
    The idea of simulating many clients follows Sam Rose's interactive article on retries."""
    s = Scene(3)
    ys, H = s.rows([112, 112, 112], 12)
    X = lambda t: 262 + t * 27.5
    rnd = random.Random(3)
    n = 8
    plans = [("Retry at once", "All 8 callers hammer the broken\nservice every second. The flood\nitself keeps it down for longer.", 5, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]] * n),
             ("Wait longer each time", "1 s, 2 s, 4 s, 8 s: far fewer calls.\nBut everyone waits equally long,\nso they still arrive as one wave.", 4, [[0, 1, 3, 7, 15]] * n),
             ("Add a random bit (jitter)", "Everyone waits a little longer or\nshorter. The wave becomes a\nsteady trickle the service can\nhandle.", 6, [])]
    for _ in range(n):
        t, ts = 0, [0]
        for w in (1, 2, 4, 8):
            t += w * (.4 + rnd.random() * .75)
            ts.append(t)
        plans[2][3].append(ts)
    for i, (title, why, k, calls) in enumerate(plans):
        down = 9 if i == 0 else 5                    # the flood makes the outage longer
        y, h = ys[i]
        s.panel(i, y, h, k, title, why)
        s.add(f'<rect class="k5" fill-opacity=".25" stroke="none" x="{X(-.4):.0f}" y="{y + 8}" width="{X(down) - X(-.4):.0f}" height="{h - 28}" rx="6" style="stroke-width:0"/>', _t(X(down / 2 - .2), y + h - 10, "service is down", 11, "middle", "tm", None), _t(X(12), y + h - 10, "service is back", 11, "middle", "tm", None))
        for c, ts in enumerate(calls):
            first = next((t for t in ts if t >= down), 99)   # a caller stops once it got through
            for t in ts:
                if t <= min(first, 15.8):
                    s.add(s.appear(_dot(X(t), y + 16 + c * 9.2, 5 if t < down else 6, 4), i, .2 + t * .15, 0))
    return s.fig(H, "8 callers during a short outage. One dot is one call: red failed, green got through (then that caller stops)")


def breaker():
    """Chapter 10: the three states of a circuit breaker."""
    s = Scene(4, 6.0)
    _story(s, ["Closed: everything is normal, and calls go through. The breaker\nonly counts failures.",
               "5 failures in a row: the breaker opens. No more calls to the\nbroken service. Users get the backup right away.",
               "After 30 seconds, let one single test call through (half-open).\nIf it fails, stay open for another 30 seconds.",
               "The test call works: close the breaker again. Everything is back\nto normal, and nobody had to press a button."])
    s.add(_box(14, 120, 120, 50, 7, "your app", 15), _box(560, 84, 146, 50, 7, "main LLM", 15), _box(560, 206, 146, 50, 2, "backup LLM", 15))
    names = ["closed", "open", "half-open", "closed"]
    for st, k in enumerate((6, 5, 4, 6)):
        s.add(s.during(_box(280, 112, 150, 66, k, f"breaker\n{names[st]}", 15, rx=12), st, st))
    line = lambda d, k, sw=4: f'<path class="v{k}" style="stroke-width:{sw}" fill="none" d="{d}" marker-end="url(#{s.uid})"/>'
    s.add(f'<path class="flow v7" d="M138,145 H276" marker-end="url(#{s.uid})"/>')
    s.add(s.during(line("M434,136 L556,112", 6), 0, 0, .4), s.during(_t(633, 150, "✓ ✓ ✓", 14, "middle"), 0, 0, 1.2))
    s.add(s.during("".join(_t(596 + i * 18, 150, "✗", 15, "middle", "tw") for i in range(5)), 1, 1, .2), s.during(_t(496, 112, "✂", 20, "middle", "tw"), 1, 1, 1.2), s.during(line("M434,160 L556,224", 2), 1, 2, 2.0), s.during(_t(633, 272, "slightly simpler answers, but no waiting", 12, "end" if False else "middle", "tm") if False else _t(706, 272, "simpler answers, but no waiting", 12, "end", "tm"), 1, 2, 2.4))
    s.add(s.during(line("M434,136 L556,112", 4, 2) + _t(488, 104, "1 test call", 13, "middle", "tw"), 2, 2, 1.0), s.during(_t(355, 204, "⏱ 30 s later", 13, "middle", "tw"), 2, 2, .2))
    s.add(s.during(line("M434,136 L556,112", 6), 3, 3, .8), s.during(_t(633, 150, "✓ works again", 14, "middle"), 3, 3, .3))
    return s.fig(290, "A circuit breaker works like the fuse in your home: it cuts the line early to protect everything else")


def faster():
    """Chapter 11: from six seconds to one and a half, step by step."""
    s = Scene(4, 6.0)
    _story(s, ["Before: every step waits for the one before, and the user looks\nat an empty screen for 6 seconds.",
               "Give easy steps to a small model, and run steps that don't need\neach other at the same time.",
               "Stream: show the answer while it is being written. The first\nwords appear after 1.5 s. The total barely matters now.",
               "Asked before? Reuse the stored start of the prompt, or even the\nwhole answer if it is the same for everybody."])
    X = lambda ms: 130 + ms * .092
    rows = [("before", [("sort (large)", 0, 1200, 5), ("search", 1200, 500, 7), ("profile", 1700, 400, 7), ("order", 2100, 300, 7), ("write the whole answer", 2400, 3600, 3)], 6000),
            ("smaller + parallel", [("", 0, 300, 6), ("search", 300, 500, 6), ("order", 800, 300, 7), ("write the whole answer", 1100, 3600, 3)], 4700),
            ("+ streaming", [("", 0, 300, 6), ("search", 300, 500, 6), ("order", 800, 300, 7), ("", 1100, 400, 3), ("words appear while it writes", 1500, 3200, 6)], 1500),
            ("+ caching", [("", 0, 300, 6), ("search", 300, 500, 6), ("order", 800, 300, 7), ("", 1100, 150, 3), ("words appear while it writes", 1250, 3200, 6)], 1250)]
    for r, (n, steps, first) in enumerate(rows):
        y = 80 + r * 58
        s.glow(r, 6, y - 12, 708, 54, 7)
        s.add(_t(118, y + 14, n, 12.5, "end"))
        for i, (lab, a, d, k) in enumerate(steps):
            w = d * .092 - 2
            s.add(s.grow(f'<rect class="k{k}" x="{X(a):.0f}" y="{y}" width="{w:.0f}" height="28" rx="5"/>', r, X(a), .3 + i * .5))
            if lab and w > len(lab) * 5.6:
                s.add(s.appear(_t(X(a) + w / 2, y + 14, lab, 11.5, "middle"), r, .7 + i * .5, 0))
        s.add(s.appear(f'<path class="mk" d="M{X(first):.0f},{y - 7} V{y + 34}"/>' + (_t(X(first) + 6, y + 14, f"{first / 1000:g} s", 13, cls="tw") if first > 4000 else _t(706, y + 14, f"first words: {first / 1000:g} s", 12.5, "end", "tw")), r, .6 + len(steps) * .5, 0))
    return s.fig(318, "The dashed line marks the moment the user sees the first words. People judge speed by that moment")
