"""Build data/exams/*.js and data/exams/index.js from the exam sources in src/exams/.

Run from the repo root:  python3 tools/build.py
"""
import hashlib
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "data" / "exams"
sys.path.insert(0, str(SRC))

FORMAT = {"hotspot": "YES / NO", "dragdrop": "MATCH", "self": "OPEN QUESTION"}


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(q, exam_id):
    where = f"{exam_id} §{q['section']}: {q['stem'][:60]!r}"
    t = q["type"]
    if t == "single" and len(q["answer"]) != 1:
        raise SystemExit(f"single needs exactly 1 answer: {where}")
    if t == "multi" and len(q["answer"]) < 2:
        raise SystemExit(f"multi needs 2+ answers: {where}")
    if t in ("single", "multi") and len(q["options"]) < 3:
        raise SystemExit(f"needs 3+ options: {where}")
    if t == "dragdrop":
        dd = q["dd"]
        if any(a not in dd["values"] for a in dd["answer"]) or len(dd["answer"]) != len(dd["targets"]):
            raise SystemExit(f"bad match question: {where}")
    if t == "self" and not q["answerMd"]:
        raise SystemExit(f"open question without model answer: {where}")
    if t != "self" and not q["explanation"]:
        raise SystemExit(f"missing explanation: {where}")


def attach_examples(exam_id, qs):
    """src/examples/<exam id>.py maps a unique piece of each question's stem to a worked example."""
    path = SRC / "examples" / f"{exam_id}.py"
    if not path.exists():
        raise SystemExit(f"{exam_id}: missing {path.relative_to(ROOT)}")
    examples = load(path).EXAMPLES
    used = set()
    for q in qs:
        keys = [k for k in examples if k in q["stem"]]
        if len(keys) != 1:
            raise SystemExit(f"{exam_id}: {len(keys)} examples match {q['stem'][:70]!r}")
        q["examples"] = examples[keys[0]].strip()
        used.add(keys[0])
    unused = set(examples) - used
    if unused:
        raise SystemExit(f"{exam_id}: examples that match no question: {sorted(unused)}")


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    index, total = [], 0
    for path in sorted((SRC / "exams").glob("e*.py")):
        mod = load(path)
        ex, qs = mod.EXAM, mod.QUESTIONS
        attach_examples(ex["id"], qs)
        sec_ids = [s for s, _ in ex["sections"]]
        sec_name = dict(ex["sections"])
        counters, questions = {}, []
        for q in qs:
            if q["section"] not in sec_name:
                raise SystemExit(f"{ex['id']}: unknown section {q['section']}")
            check(q, ex["id"])
            counters[q["section"]] = counters.get(q["section"], 0) + 1
            q = dict(q)
            q.update({
                "id": f"{ex['id']}-{q['section']}-{counters[q['section']]}",
                "domain": sec_ids.index(q["section"]) % 3 + 1,
                "source": ex["id"],
                "sourceLabel": f"{ex['short']} {q['section']} · {sec_name[q['section']]}",
                "format": FORMAT.get(q["type"], ""),
                "confidence": "interview" if q["type"] == "self" else "reviewed",
                "noShuffle": q["type"] in ("hotspot", "dragdrop", "self"),
            })
            questions.append(q)
        order = {s: i for i, s in enumerate(sec_ids)}
        questions.sort(key=lambda q: order[q["section"]])  # stable: keeps authoring order inside a section
        empty = [s for s in sec_ids if s not in counters]
        if empty:
            raise SystemExit(f"{ex['id']}: sections without questions: {empty}")
        nb_path = SRC / "notebooks" / f"{ex['id']}.py"
        notebook = None
        if nb_path.exists():
            notebook = load(nb_path).NOTEBOOK
            missing = [s for s in sec_ids if not notebook["sections"].get(s)]
            extra = [s for s in notebook["sections"] if s not in sec_ids]
            if missing or extra:
                raise SystemExit(f"{ex['id']} notebook: missing sections {missing}, unknown sections {extra}")
            notebook = {"intro": notebook["intro"].strip(),
                        "sections": {k: v.strip() for k, v in notebook["sections"].items()}}
        bank = {
            "name": ex["name"], "icon": ex["icon"], "blurb": ex["blurb"], "order": len(index),
            "notebook": notebook,
            "sourceNote": ex.get("note", ""),
            "sections": [{"id": s, "name": n} for s, n in ex["sections"]],
            "questions": questions,
        }
        body = f'(window.SERVICE_BANKS = window.SERVICE_BANKS || {{}})["{ex["id"]}"] = ' + \
            json.dumps(bank, ensure_ascii=False, separators=(",", ":")) + ";\n"
        (OUT / f"{ex['id']}.js").write_text(body, encoding="utf-8")
        ver = hashlib.sha1(body.encode()).hexdigest()[:10]
        index.append({"id": ex["id"], "name": ex["name"], "icon": ex["icon"], "blurb": ex["blurb"],
                      "count": len(questions), "sections": len(sec_ids), "file": f"data/exams/{ex['id']}.js?v={ver}"})
        total += len(questions)
        kinds = {}
        for q in questions:
            kinds[q["type"]] = kinds.get(q["type"], 0) + 1
        print(f"{ex['id']:10} {len(questions):3} questions, {len(sec_ids)} sections, notebook: {'yes' if notebook else 'NO'}  {kinds}")
    (OUT / "index.js").write_text("window.SERVICE_EXAMS = " + json.dumps(index, ensure_ascii=False, indent=1) + ";\n",
                                  encoding="utf-8")
    print(f"total      {total} questions in {len(index)} exams")


if __name__ == "__main__":
    build()
