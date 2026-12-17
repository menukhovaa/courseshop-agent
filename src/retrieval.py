"""Small lexical RAG index over the two authorized Markdown documents."""
import math
import re
from collections import Counter
from pathlib import Path

from src.prompts import DATA_DIR

STOP = set("и в на по для из за ли не мне я мой мои что как какой какая какие сколько нужно можно перед курс курса курсе курсом это или до с о а же у".split())


def tokens(text: str):
    words = re.findall(r"[a-zа-яё0-9]+", text.casefold().replace("ё", "е"))
    # Light prefix normalization for Russian inflections; no external model.
    return [w[:5] if re.fullmatch(r"[а-я]+", w) and len(w) > 5 else w
            for w in words if w not in STOP and len(w) >= 2]


class DocumentIndex:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.chunks = []
        for source in ("rules.md", "courses.md"):
            text = (data_dir / source).read_text(encoding="utf-8")
            for part in re.split(r"(?m)^##\s+", text)[1:]:
                title, _, body = part.partition("\n")
                if body.strip():
                    self.chunks.append({"source": source, "heading": title.strip(), "text": body.strip()})
        self.counts = [Counter(tokens(c["heading"] + " " + c["text"])) for c in self.chunks]
        self.headings = [set(tokens(c["heading"])) for c in self.chunks]
        self.df = Counter(t for terms in self.counts for t in terms)

    def search(self, query: str, top_k: int = 2) -> list[dict]:
        q = set(tokens(query))
        n = len(self.chunks)
        ranked = []
        for i, terms in enumerate(self.counts):
            score = sum(math.log(1 + (n + 1)/(self.df[t] + 1)) *
                        (1 + math.log(terms[t]) + (2 if t in self.headings[i] else 0))
                        for t in q & terms.keys())
            if score > 0:
                ranked.append((score, i))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return [dict(self.chunks[i], score=round(score, 4))
                for score, i in ranked[:top_k]]
