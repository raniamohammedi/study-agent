"""TF-IDF search over Markdown notes, implemented from scratch."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOP_WORDS = set(
    "a an and are as at be by do does for from how in is it of on or that the this to "
    "was what when where which who why with my me about notes".split()
)


@dataclass
class Passage:
    source: str
    text: str


def tokenize(text: str) -> list[str]:
    return [word for word in re.findall(r"\w+", text.lower()) if word not in STOP_WORDS]


class NoteIndex:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        counts = [Counter(tokenize(p.text)) for p in passages]
        document_frequency = Counter(word for count in counts for word in count)
        total = len(passages)
        # Rare words get a higher weight than words found in every passage.
        self.idf = {w: math.log((1 + total) / (1 + n)) + 1 for w, n in document_frequency.items()}
        self.vectors = [self._vector(count) for count in counts]

    @classmethod
    def from_folder(cls, folder: Path) -> "NoteIndex":
        passages = []
        for path in sorted(folder.glob("*.md")):
            for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
                if block.strip() and not block.startswith("#"):
                    passages.append(Passage(path.name, " ".join(block.split())))
        return cls(passages)

    def _vector(self, count: Counter) -> dict[str, float]:
        vector = {w: n * self.idf[w] for w, n in count.items() if w in self.idf}
        length = math.sqrt(sum(v * v for v in vector.values()))
        return {w: v / length for w, v in vector.items()} if length else {}

    def search(self, query: str, limit: int = 2) -> list[tuple[float, Passage]]:
        query_vector = self._vector(Counter(tokenize(query)))
        scored = [
            (sum(weight * vector.get(word, 0) for word, weight in query_vector.items()), passage)
            for vector, passage in zip(self.vectors, self.passages, strict=True)
        ]
        matches = [item for item in scored if item[0] > 0]
        return sorted(matches, key=lambda item: item[0], reverse=True)[:limit]
