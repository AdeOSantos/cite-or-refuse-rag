from __future__ import annotations

import re
import zlib

import numpy as np
import pytest

from cite_or_refuse.ingest import Chunk
from cite_or_refuse.retrieve import Retriever

WORD = re.compile(r"[a-z0-9]+")


def make_chunk(section_id: str, title: str, text: str) -> Chunk:
    return Chunk(f"{section_id}#0", section_id, title, "test.html", 0, 0, len(text.split()), text)


class FakeEmbedder:
    """Bag-of-words hashed into 64 dims. Deterministic, no model download."""

    def __call__(self, text: str) -> np.ndarray:
        vec = np.zeros(64, dtype=np.float32)
        for word in WORD.findall(text.lower()):
            vec[zlib.crc32(word.encode()) % 64] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def query_embed(self, query: str) -> np.ndarray:
        return self(query)


class FakeReranker:
    """Score = share of query words found in the text."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(WORD.findall(query.lower()))
        return [len(q & set(WORD.findall(t.lower()))) / max(len(q), 1) for t in texts]


CHUNKS = [
    make_chunk("gdpr-art-33", "Article 33 - Notification of a personal data breach",
               "The controller shall notify the breach not later than 72 hours after becoming aware of it."),
    make_chunk("gdpr-art-8", "Article 8 - Conditions applicable to child's consent",
               "Processing is lawful where the child is at least 16 years old. Member States may provide for a lower age not below 13 years."),
    make_chunk("gdpr-art-17", "Article 17 - Right to erasure",
               "The data subject shall have the right to obtain erasure of personal data without undue delay."),
    make_chunk("gdpr-art-83", "Article 83 - General conditions for imposing administrative fines",
               "Fines up to 20 000 000 EUR or 4 % of total worldwide annual turnover."),
]


@pytest.fixture
def retriever() -> Retriever:
    emb = FakeEmbedder()
    from cite_or_refuse.ingest import embedding_text

    vectors = np.stack([emb(embedding_text(c)) for c in CHUNKS])
    return Retriever(CHUNKS, vectors, embedder=emb, reranker=FakeReranker())
