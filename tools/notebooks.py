"""Study notebooks: zero-to-hero chapters, independent of the exam's section order.

Each notebook file (src/notebooks/<exam id>.py) defines

    NOTEBOOK = {"intro": md, "chapters": [
        {"id": "1", "level": 0, "title": "...", "practice": ["2"], "terms": {"Token": "…"}, "md": "…"},
        ...]}

A notebook may group its chapters: "sections": [{"id": "3", "title": "Regression", "md": "short intro"}, …], and each
chapter then names its "section" and has an id such as "3.1" (see src/sections.py). The app shows such chapters as
closed cards. Their text refers to another chapter with [[its title]], which becomes a link: "chapter 3.1".

level: 0 Zero · 1 Basics · 2 Builder · 3 Pro · 4 Hero.
practice: exam section ids this chapter prepares you for (every section needs at least one chapter).
terms: the new words this chapter introduces, shown in a "New words" box at the top of the chapter.
A notebook may also list "everyday": ["feature", …]: terms of its own that are ordinary words in the other
notebooks. Those may use them freely; the notebook itself still has to explain them before using them.

The no-forward-reference check: every term that any notebook defines is jargon. If a notebook uses a
jargon word (or its plural or hyphenated form) in a chapter, that same notebook must define it in that
chapter or an earlier one. So each notebook is self-contained and never uses a word before explaining it.
"""
import html
import json
import pathlib
import re

SCENES = pathlib.Path(__file__).resolve().parent.parent / "data" / "scenes"

LEVELS = [("🥚", "Zero"), ("🐣", "Basics"), ("🛠️", "Builder"), ("🚀", "Pro"), ("🦸", "Hero")]

# Extra spellings that count as the same term (the plural/-es form and hyphen/space variants are automatic).
ALIASES = {
    "KV cache": [r"KV-cache"],
    "LLM": [r"LLMs"],
    "embedding": [r"embed", r"embedded", r"embeds", r"embedding model"],
    "tokenizer": [r"tokenizers"],
    "softmax": [r"soft-max"],
    "idempotent": [r"idempotency"],
    "on-behalf-of": [r"OBO"],
    "RBAC": [r"role-based access control"],
    "PII": [r"personal data"],
    "TTFT": [r"time to first token"],
    "API": [r"APIs"],
    "JSON": [r"JSON"],
    "ACL": [r"ACLs"],
    "k-nearest neighbors": [r"k-NN"],
    "support vector machine": [r"SVMs?"],
    "linear discriminant analysis": [r"LDA"],
    "principal component analysis": [r"PCA"],
    "singular value decomposition": [r"SVD"],
    "ROC curve": [r"ROC"],
    "Gaussian mixture": [r"Gaussian mixture model"],
    "MLP": [r"multilayer perceptrons?"],
    "CNN": [r"CNNs", r"convolutional neural networks?"],
    "RNN": [r"RNNs", r"recurrent neural networks?"],
    "LSTM": [r"LSTMs"],
    "GAN": [r"GANs"],
    "VAE": [r"VAEs", r"variational autoencoders?"],
    "KL divergence": [r"KL"],
    "batch normalization": [r"batch norm"],
    "layer normalization": [r"layer norm"],
    "one-hot vector": [r"one-hot"],
    "bfloat16": [r"bf16"],
}


REFERENCE = re.compile(r"\[\[([^\[\]\n]+)\]\]")


def _pattern(term):
    t = term.strip()
    core = r"[\s\-]+".join(re.escape(w) for w in re.split(r"[\s\-]+", t))
    acronymish = any(c.isupper() for c in t[1:]) or t.isupper()
    flags = 0 if acronymish else re.IGNORECASE
    alts = [core + r"(?:s|es)?"] + ALIASES.get(t, [])
    return re.compile(r"(?<![\w\-@])(?:" + "|".join(alts) + r")(?![\w\-]|\.\w)", flags)  # not file names like requirements.txt


def visible_text(md):
    """What the reader sees: markdown and SVG text, without tags or attributes."""
    # computed scenes are loaded later, but their words count too
    for name in re.findall(r'data-scene="([^"]+)"', md):
        text = (SCENES / f"{name}.js").read_text(encoding="utf-8")
        md += json.loads(text.partition('"] = ')[2].rstrip(";\n"))
    md = re.sub(r"<style>.*?</style>|<button.*?</button>", " ", md, flags=re.S)
    s = re.sub(r"<(svg|figure)[^>]*>", " ", md)
    s = re.sub(r"<[^>]+>", " ", s)
    return html.unescape(s)


def terms_box(terms):
    rows = "\n".join(f"| **{t}** | {d} |" for t, d in terms.items())
    return f"#### 🆕 New words in this chapter\n| Word | What it means |\n|---|---|\n{rows}\n\n"


def check_all(notebooks):
    """notebooks: {exam_id: NOTEBOOK}. Raises SystemExit listing every forward reference."""
    jargon, everyday = {}, set()
    for nb in notebooks.values():
        everyday |= set(nb.get("everyday", ()))
        for ch in nb["chapters"]:
            for t in ch.get("terms", {}):
                jargon.setdefault(t, _pattern(t))
    problems = []
    for exam_id, nb in notebooks.items():
        defined_at, name = {}, lambda i, nb=nb: nb["chapters"][i]["id"]
        for i, ch in enumerate(nb["chapters"]):
            for t in ch.get("terms", {}):
                if t in defined_at:
                    problems.append(f"{exam_id}: '{t}' defined twice (chapters {name(defined_at[t])} and {name(i)})")
                defined_at.setdefault(t, i)
        texts, opened = [visible_text(nb["intro"])], {s["id"]: s["md"] for s in nb.get("sections", ())}
        for ch in nb["chapters"]:  # the intro of a section is read before its first chapter
            before = opened.pop(ch.get("section"), "")
            text = "\n".join([before, ch["title"], terms_box(ch.get("terms", {})), REFERENCE.sub(" ", ch["md"])])
            texts.append(visible_text(text))
        for t, pat in jargon.items():
            # a word inside a longer term this notebook defines ("routing" in "model routing") doesn't count on its own
            longer = [jargon[T] for T in defined_at if T != t and t.lower() in T.lower()]
            for i, text in enumerate(texts):
                for L in longer:
                    text = L.sub(" ", text)
                m = pat.search(text)
                if not m:
                    continue
                chap = i - 1  # -1 = intro
                where = "the intro" if chap < 0 else f"chapter {name(chap)}"
                if t not in defined_at and t in everyday:
                    break
                if t not in defined_at:
                    problems.append(f"{exam_id}: {where} uses '{m.group(0)}' ({t}) but this notebook never defines it")
                elif defined_at[t] > chap:
                    problems.append(f"{exam_id}: {where} uses '{m.group(0)}' before chapter {name(defined_at[t])} defines '{t}'")
                break
    if problems:
        raise SystemExit("Notebook forward references:\n  " + "\n  ".join(problems))
    return len(jargon)


def render(nb, sec_ids):
    covered = {s for ch in nb["chapters"] for s in ch.get("practice", [])}
    missing = [s for s in sec_ids if s not in covered]
    unknown = sorted(covered - set(sec_ids))
    if missing or unknown:
        raise SystemExit(f"notebook practice mapping: sections without a chapter {missing}, unknown sections {unknown}")
    ids = {ch["title"]: ch["id"] for ch in nb["chapters"]}

    def link(m):
        if m[1] not in ids:
            raise SystemExit(f"notebook: [[{m[1]}]] is not the title of a chapter")
        return f"[chapter {ids[m[1]]}](#nb-ch-{ids[m[1]]})"

    chapters = []
    for ch in nb["chapters"]:
        icon, name = LEVELS[ch["level"]]
        chapters.append({
            "id": ch["id"], "title": ch["title"], "level": ch["level"], "levelName": f"{icon} {name}",
            "practice": ch.get("practice", []),
            "md": (terms_box(ch["terms"]) if ch.get("terms") else "") + ch["md"].strip(),
        })
        if "section" in ch:
            chapters[-1]["section"] = ch["section"]
            chapters[-1]["md"] = REFERENCE.sub(link, chapters[-1]["md"])
    book = {"intro": nb["intro"].strip(), "chapters": chapters}
    if "sections" in nb:
        book["sections"] = [{**s, "md": REFERENCE.sub(link, s["md"].strip())} for s in nb["sections"]]
    return book
