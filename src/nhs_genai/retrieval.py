"""Section-level chunking and BM25 retrieval over policy documents.

BM25 keeps the demo dependency-free and fully explainable. The Retriever
interface is small, so it can be swapped for Amazon Bedrock Knowledge Bases,
Azure AI Search or a vector store without touching the RAG or agent code.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set(
    "a an the and or of to in on for is are be by at as it its this that with from "
    "what when who how which do does must should can any each there their into than "
    "within our we you i me my per".split()
)


@dataclass
class Chunk:
    id: str  # e.g. POL-001#escalation-levels
    doc_id: str  # e.g. POL-001
    title: str
    text: str


# Words common to every policy; they should not count as evidence of relevance.
GENERIC = {"trust", "policy", "policies", "nhs", "staff", "patient", "patients", "s"}


@dataclass
class Hit:
    chunk: Chunk
    score: float
    matched: int = 0  # distinct non-generic query terms found in the chunk


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_chunks(policy_dir: Path) -> list[Chunk]:
    """Split each markdown policy into one chunk per '## ' section."""
    chunks: list[Chunk] = []
    for path in sorted(policy_dir.glob("*.md")):
        doc_id = path.stem.split("_")[0]
        raw = path.read_text(encoding="utf-8")
        title = raw.splitlines()[0].lstrip("# ").strip()
        for section in re.split(r"\n(?=## )", raw)[1:]:
            heading, _, body = section.partition("\n")
            heading = heading.lstrip("# ").strip()
            chunks.append(
                Chunk(
                    id=f"{doc_id}#{_slug(heading)}",
                    doc_id=doc_id,
                    title=f"{title} - {heading}",
                    text=" ".join(body.split()),
                )
            )
    return chunks


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.title + " " + c.text) for c in chunks]
        self.avgdl = sum(map(len, self.docs)) / max(1, len(self.docs))
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = tokenize(query)
        scored = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    )
            if s > 0:
                matched = len({t for t in q if t in tf and t not in GENERIC})
                scored.append(Hit(self.chunks[i], s, matched))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]
