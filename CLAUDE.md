# CLAUDE.md

A static web app: untimed mock exams with study notebooks for Senior Agentic AI Engineer interviews. No framework and
no build step for the page itself; the content is written in Python files and built into `data/`. It is published with
GitHub Pages from `main`, so everything in `data/` is committed.

## Commands

```bash
python3 tools/build.py              # src/ → data/exams/*.js; also runs all content checks
uv run tools/draw.py ml/k-means     # draw a computed scene again (or a topic: ml); then run build.py
uv run tools/test_nets.py           # after changes to src/computed/dl/nets.py: gradients against numerical ones
python3 -m http.server 8000         # look at the app
```

`src/` is the source. Never edit `data/` by hand.

## Rules for a new topic

A topic is an exam **and** a notebook with the same id. Topic `dl` is the most recent example.

| File | What |
|---|---|
| `src/exams/e<N>_<name>.py` | `EXAM` (id, name, icon, blurb, sections) and `QUESTIONS` |
| `src/examples/<id>.py` | one worked example per question |
| `src/notebooks/<id>.py` | `NOTEBOOK`: the course to read first |
| `src/anim_<id>.py` | its animated scenes, or their placement if they are computed |

### 1. Plan

- Before writing, make a plan in Markdown: every concept in learning order, what its picture shows, and what is left
  out on purpose. Agree on it, or go on if the request already covers it.
- Search online for the visuals that explain each concept best, and look at them. Borrow the idea and draw it new.
  Never copy images or code. Check that every link opens.

### 2. Notebook: from zero to hero

- Chapters follow the order of learning, not the sections of the exam. Levels: 0 Zero, 1 Basics, 2 Builder, 3 Pro,
  4 Hero. The notebook starts from scratch and does not rely on another one.
- **No word before it is explained.** Put new words into `terms`; the build fails on a forward reference. Reword or
  define the word, don't work around the check. `"everyday"` is only for terms that are ordinary words in the
  *other* notebooks, such as "feature". Add abbreviations to `ALIASES` in `tools/notebooks.py`.
- Each chapter has, in this order: 🪨 **Caveman version** (plain words, an everyday comparison), the concepts, and
  🧠 **Remember** (about three points).
- **Sections:** a long notebook can group its chapters (`Book` in `src/sections.py`; used by `ml` and `dl`). `section(title,
  intro)` starts a group, and its intro of two or three sentences says what the chapters share. Chapters are numbered 3.1,
  3.2, …. Refer to one with `[[its title]]`, never with a number: the build turns it into a link and fails on a wrong title.
- **Side by side:** a section with real alternatives ends with `compare(…)`: the methods on the same data, a table, and "How
  to choose". It comes last, because it names every method of the section. No Caveman version and Remember here. Run
  several seeds before you write that one method wins.
- **Model chapters of the `ml` notebook** are the exception. Each is named after its model, covers only that model, and has
  exactly the nine parts of `PARTS` in `src/notebooks/ml.py`, in that order, without Caveman version and Remember. Write
  them with `model(…)`, which stops the build if a part is missing. Use `#####` for headings inside a part. Shared ideas
  (metrics, validation, regularization) stay in ordinary chapters before the models.
- Each concept has a short intuition, **one animated picture**, its formulas, a table that explains **every symbol**
  in them (also \(n\) and \(x_i\)), and what matters in practice. A letter has one meaning within a concept.
  In the `ml` notebook, linear models are written with \(\beta\): \(x_i^\top \beta\) with a 1 in front of \(x_i\) for the intercept
  \(\beta_0\), errors \(e_i\), and SSE. SVM and LDA keep \(\beta_0\) apart. The `dl` notebook uses \(w\) and \(b\).
- Use tables for comparisons and real numbers for examples. Every exam section needs a chapter in `practice`.

### 3. Animated pictures

Always SVG, never GIF, video or PNG. Every picture tells a numbered story and has the Step, Pause and Replay buttons.
The base state is the finished picture, so that it also makes sense without movement. There are two kinds:

- **Hand-built scenes** (`Scene` in `src/anim.py`, CSS animations) for how something works: steps, flows, machines.
  Explanations stand on the left, one concrete example runs down the right.
- **Computed scenes** (`src/computed/`, matplotlib → SMIL) for anything with data, curves or training. Run the real
  algorithm with a fixed seed; never fake a result. If it is simplified, say so in the caption.
  - Write a function with `@scene(name, frames=…)` in `src/computed/<id>/`. It prepares the data and returns
    `draw(i, *axes)`, which uses ordinary matplotlib calls. Extend `tosvg.py` if a kind of shape is missing.
  - Two linked panels work best: the data on one side, the number being computed on the other.
  - Caption and steps (three, short) go into `stories.py`, with the share of the run at which each step ends.
  - "Number by number" scenes use the table in `src/computed/sheet.py`.
  - Derivations use the blackboard `Proof` in `src/computed/ml/closed_form.py`: one line per step, the reason beside it, and
    parts that travel from line to line. A text between dollar signs (`"$x_i$"`) is drawn as a formula in any scene.
    A long derivation is one tall picture: give its story a run time and a height, `(caption, steps, 60, 726)`. Then the
    scene shows its steps itself, and may have more than four.
  - Place it with `plot("name")`, made by `placer("<id>")` from `src/plots.py`. The app loads the file only when the reader gets near it. Keep it below 500 KB.
- Colors have fixed meanings: `BLUE`, `ORANGE`, `AQUA` for groups, in this order (they can be told apart with color
  blindness); in hand-built scenes the kinds `k1`–`k7` of `styles.css`. With more groups, add labels or shapes.

### 4. Questions

- About 20 to 25 questions, mixed: single, multiple, yes/no, match, and two or three open interview questions.
- Test understanding and decisions, not definitions. Wrong options are mistakes people really make.
- **The length of an option must not give the answer away**: the right one should not usually be the longest.
- Options are shuffled, so explanations name them by content, never by letter. Say why the others are wrong.
- Every question has an example: worked numbers, code or a real case. Calculate the numbers and run the code.
- Add new questions to an existing exam at the **end** of the list. IDs count per section, and saved progress uses them.

### 5. Formulas

KaTeX: `$$…$$` on its own lines, `\(…\)` in text and tables. A single `$` is a dollar sign. Use raw strings (`r"""`).

### 6. Before calling it done

1. `python3 tools/build.py` passes.
2. Open the notebook in a browser: no console errors, no red formulas. Look at **every** scene at the end of each step:
   no clipped or overlapping text, and the numbers match the text next to it.
3. Try the buttons of a scene, and answer a few questions.
4. Update the table and the number of questions in `README.md`.

## Style

- Plain American English in short sentences. Explain like to a smart friend from another field.
- The app stays free of libraries, except the ones in `vendor/`. `tools/build.py` and what it imports use only the
  Python standard library; `src/computed/` may use the packages listed at the top of `tools/draw.py`.
