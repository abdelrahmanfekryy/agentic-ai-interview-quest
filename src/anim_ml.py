"""Places the computed scenes of the machine learning notebook.

tools/draw.py makes them with real algorithms (src/computed/ml/) and saves them in data/scenes/ml/. The
notebook only holds an empty picture with the right size: app.js loads a scene when the reader gets near it.
"""
import hashlib
import pathlib
from html import escape

from computed.ml.stories import STORIES

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUN = 10.0   # seconds of movement, the same as in src/computed/tosvg.py; a story may set its own


def plot(name):
    file = f"data/scenes/ml/{name}.js"
    if not (ROOT / file).exists():
        raise SystemExit(f"{file} is missing: run  uv run tools/draw.py ml/{name}")
    ver = hashlib.sha1((ROOT / file).read_bytes()).hexdigest()[:10]
    caption, steps, *own = STORIES[name]
    run = own[0] if own else RUN
    ends = [(s[2] if len(s) > 2 else (i + 1) / len(steps)) * run for i, s in enumerate(steps)]
    return (f'\n\n<figure class="nb-fig nb-anim nb-plot" data-scene="ml/{name}" data-src="{file}?v={ver}" data-ends="{",".join(f"{e:g}" for e in ends)}">'
            f'<svg viewBox="0 0 720 392" role="img" aria-label="{escape(caption)}"></svg>'
            f'<div class="nb-ctl"><button type="button" class="btn ghost small" data-act="fig-prev">◀ Step</button>'
            f'<button type="button" class="btn ghost small" data-act="fig-pause">⏸ Pause</button>'
            f'<button type="button" class="btn ghost small" data-act="fig-next">Step ▶</button>'
            f'<button type="button" class="btn ghost small" data-act="fig-replay">↻ Replay</button></div>'
            f'<figcaption>{escape(caption)}</figcaption></figure>\n\n')
