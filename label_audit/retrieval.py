"""Character TF-IDF retrieval, fitted on input text, never on hidden gold labels."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from heapq import nsmallest

from .models import Record


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return re.sub(r"[\W_]+", " ", folded).strip()


def features(text: str) -> Counter:
    text = normalize(text)
    if len(text) < 3:
        return Counter([text] if text else [])
    return Counter(text[i:i + 3] for i in range(len(text) - 2))


class NeighborIndex:
    def __init__(self, records: list[Record]):
        self.records = list(records)
        counts = [features(r.text) for r in records]
        df = Counter(k for c in counts for k in c)
        self.idf = {k: math.log((len(records) + 1) / (v + 1)) + 1 for k, v in df.items()}
        self.postings = defaultdict(list)
        for i, count in enumerate(counts):
            for term, weight in self.vector(count).items():
                self.postings[term].append((i, weight))

    def vector(self, counter: Counter) -> dict[str, float]:
        v = {k: (1 + math.log(n)) * self.idf.get(k, 1.0) for k, n in counter.items()}
        norm = math.sqrt(sum(n * n for n in v.values())) or 1
        return {k: n / norm for k, n in v.items()}

    def search(self, record: Record, k: int = 4) -> list[dict]:
        if k <= 0:
            return []
        scores = defaultdict(float)
        for term, weight in self.vector(features(record.text)).items():
            for i, other in self.postings.get(term, ()):
                scores[i] += weight * other
        ranked = ((-round(score, 6), self.records[i].id, i)
                  for i, score in scores.items() if self.records[i].id != record.id)
        return [{"id": rid, "text": self.records[i].text, "label": self.records[i].label,
                 "similarity": -negative} for negative, rid, i in nsmallest(k, ranked)]

