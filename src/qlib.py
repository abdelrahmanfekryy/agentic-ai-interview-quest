"""Helpers to write interview questions compactly.

Options: mark each correct option with a leading "*". The app shuffles options, so explanations
must name options by content, never by letter.
"""

LETTERS = "ABCDEFGH"


def _links(links):
    if not links:
        return ""
    return "\n\n**Read more:** " + " · ".join(f"[{label}]({url})" for label, url in links)


def _choice(kind, sec, stem, options, explanation, scenario="", title="", links=None):
    opts, answer = [], []
    for i, text in enumerate(options):
        key = LETTERS[i]
        if text.startswith("*"):
            answer.append(key)
            text = text[1:]
        opts.append({"key": key, "text": text})
    return {
        "section": sec, "type": kind, "stem": stem, "options": opts, "answer": answer,
        "explanation": explanation.strip() + _links(links), "scenario": scenario, "title": title,
    }


def single(sec, stem, options, explanation, **kw):
    return _choice("single", sec, stem, options, explanation, **kw)


def multi(sec, stem, options, explanation, **kw):
    return _choice("multi", sec, stem, options, explanation, **kw)


def yesno(sec, stem, statements, explanation, scenario="", title="", links=None):
    """statements: list of (text, True/False)."""
    return {
        "section": sec, "type": "hotspot", "stem": stem, "options": [], "answer": [],
        "explanation": explanation.strip() + _links(links), "scenario": scenario, "title": title,
        "hs": {
            "statements": [s for s, _ in statements],
            "options": [["Yes", "No"] for _ in statements],
            "answer": ["Yes" if ok else "No" for _, ok in statements],
        },
    }


def match(sec, stem, pairs, explanation, extra=(), scenario="", title="", links=None):
    """pairs: list of (target label, correct value). extra: distractor values."""
    values = sorted({v for _, v in pairs} | set(extra), key=str.lower)
    return {
        "section": sec, "type": "dragdrop", "stem": stem, "options": [], "answer": [],
        "explanation": explanation.strip() + _links(links), "scenario": scenario, "title": title,
        "dd": {"values": values, "targets": [t for t, _ in pairs], "answer": [v for _, v in pairs]},
    }


def open_q(sec, stem, answer_md, scenario="", title="", links=None):
    """A self-graded open interview question with a model answer."""
    return {
        "section": sec, "type": "self", "stem": stem, "options": [], "answer": [],
        "answerMd": answer_md.strip() + _links(links), "explanation": "", "scenario": scenario, "title": title,
    }
