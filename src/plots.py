"""Places the computed scenes of a notebook.

tools/draw.py makes them with real algorithms (src/computed/<topic>/) and saves them in data/scenes/<topic>/.
The notebook only holds an empty picture with the right size: app.js loads a scene when the reader gets near it.
"""
import hashlib
import pathlib
from html import escape
from importlib import import_module

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUN = 10.0   # seconds of movement, the same as in src/computed/tosvg.py; a story may set its own


def placer(topic):
    """The function plot(name) for the scenes of one topic."""
    stories = import_module(f"computed.{topic}.stories").STORIES

    def plot(name):
        file = f"data/scenes/{topic}/{name}.js"
        if not (ROOT / file).exists():
            raise SystemExit(f"{file} is missing: run  uv run tools/draw.py {topic}/{name}")
        ver = hashlib.sha1((ROOT / file).read_bytes()).hexdigest()[:10]
        caption, steps, *own = stories[name]
        run = own[0] if own else RUN
        height = own[1] if len(own) > 1 else 392   # a tall picture tells its steps itself
        ends = [(s[2] if len(s) > 2 else (i + 1) / len(steps)) * run for i, s in enumerate(steps)]
        return (f'\n\n<figure class="nb-fig nb-anim nb-plot" data-scene="{topic}/{name}" data-src="{file}?v={ver}" data-ends="{",".join(f"{e:g}" for e in ends)}">'
                f'<svg viewBox="0 0 720 {height}" role="img" aria-label="{escape(caption)}"></svg>'
                f'<div class="nb-ctl"><button type="button" class="btn ghost small" data-act="fig-prev">◀ Step</button>'
                f'<button type="button" class="btn ghost small" data-act="fig-pause">⏸ Pause</button>'
                f'<button type="button" class="btn ghost small" data-act="fig-next">Step ▶</button>'
                f'<button type="button" class="btn ghost small" data-act="fig-replay">↻ Replay</button></div>'
                f'<figcaption>{escape(caption)}</figcaption></figure>\n\n')

    return plot
