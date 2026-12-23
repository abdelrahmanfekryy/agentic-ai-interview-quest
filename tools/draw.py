# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.11", "scikit-learn>=1.10", "scipy>=1.18", "xgboost>=3.5"]
# ///
"""Draw the computed scenes (src/computed/) into data/scenes/. Needs uv, which gets the packages.

uv run tools/draw.py              # all of them
uv run tools/draw.py ml           # one topic
uv run tools/draw.py ml/k-means   # one scene

Run tools/build.py afterwards: it puts the new version of a scene into its notebook.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # the scenes already run in parallel
os.environ["OPENBLAS_NUM_THREADS"] = "1"
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from computed.scene import SCENES, render  # noqa: E402

for file in sorted((SRC / "computed").glob("*/*.py")):
    import_module(f"computed.{file.parent.name}.{file.stem}")


def main() -> None:
    wanted = sys.argv[1:]
    names = [n for n in SCENES if not wanted or n in wanted or n.split("/")[0] in wanted]
    if not names:
        sys.exit(f"Unknown. Choose from: {', '.join(SCENES)}")
    failed = False
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 1)) as pool:
        jobs = {pool.submit(render, name): name for name in names}
        for job in as_completed(jobs):
            if error := job.exception():
                failed = True
                print(f"{jobs[job]}: FAILED {error!r}")
            else:
                print(f"{jobs[job]}: {job.result() / 1024:.0f} KB")
    sys.exit(failed)


if __name__ == "__main__":
    main()
