"""Two levels for a notebook: sections (families) that hold chapters (models)."""


class Book:
    """Collects sections and chapters, and numbers them: section 3 has the chapters 3.1, 3.2, …"""

    def __init__(self):
        self.sections, self.chapters = [], []

    def section(self, title, intro):
        """Start a section. The intro says in two or three sentences what its chapters have in common."""
        self.sections.append({"id": str(len(self.sections) + 1), "title": title, "md": intro})

    def ch(self, level, title, practice, terms, md):
        home = self.sections[-1]["id"]
        number = 1 + sum(c["section"] == home for c in self.chapters)
        self.chapters.append({"id": f"{home}.{number}", "section": home, "level": level, "title": title,
                              "practice": practice, "terms": terms, "md": md})  # fmt: skip
