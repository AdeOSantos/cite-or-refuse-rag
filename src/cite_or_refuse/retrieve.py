"""Hybrid retrieval: BM25 + dense vectors, merged with Reciprocal Rank Fusion.

BM25 is hand-rolled, a few hundred chunks don't need a library for this.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from cite_or_refuse.config import SETTINGS, Settings
from cite_or_refuse.ingest import Chunk, embedding_text

Mode = Literal["bm25", "hybrid", "hybrid_rerank"]

_TOKEN = re.compile(r"[a-z0-9]+")
# kept short on purpose, "shall" / "not" matter in legal text
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were which with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lengths = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg_len = float(self.lengths.mean()) if docs else 0.0
        df = Counter(term for d in docs for term in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tfs), dtype=np.float32)
        for term in set(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(term)
                if f:
                    norm = 1 - self.b + self.b * self.lengths[i] / self.avg_len
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion. Each ranking is a list of doc indices, best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: (-scores[i], i))


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # reranker probability in hybrid_rerank mode, fusion/bm25 score otherwise


class Embedder(Protocol):
    def query_embed(self, query: str) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)

    def query_embed(self, query: str) -> np.ndarray:
        vec = np.array(next(iter(self._model.query_embed(query))), dtype=np.float32)
        return vec / np.linalg.norm(vec)


class CrossEncoderReranker:
    """ms-marco cross-encoder. Raw logits go through a sigmoid so the refusal
    threshold reads as a probability-ish number between 0 and 1."""

    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        logits = list(self._model.rerank(query, texts))
        return [1.0 / (1.0 + math.exp(-x)) for x in logits]


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray | None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        settings: Settings = SETTINGS,
    ) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings
        self.bm25 = BM25([tokenize(embedding_text(c)) for c in chunks])

    @classmethod
    def load(cls, index_dir: Path = SETTINGS.index_dir, settings: Settings = SETTINGS) -> Retriever:
        chunks_path = index_dir / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError(f"No index at {index_dir}. Run: python -m cite_or_refuse.ingest")
        with chunks_path.open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        vectors = np.load(index_dir / "embeddings.npy")
        if len(vectors) != len(chunks):
            raise ValueError("embeddings.npy and chunks.jsonl are out of sync, re-run ingest")
        return cls(
            chunks,
            vectors,
            embedder=FastEmbedder(settings.embedding_model),
            reranker=CrossEncoderReranker(settings.reranker_model),
            settings=settings,
        )

    def _bm25_ranking(self, query: str, n: int) -> tuple[list[int], np.ndarray]:
        scores = self.bm25.scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:n]
        return [int(i) for i in order if scores[i] > 0], scores

    def _vector_ranking(self, query: str, n: int) -> list[int]:
        if self.embedder is None or self.vectors is None:
            raise RuntimeError("hybrid modes need an embedder and vectors")
        sims = self.vectors @ self.embedder.query_embed(query)
        return [int(i) for i in np.argsort(-sims, kind="stable")[:n]]

    def search(self, query: str, mode: Mode = "hybrid_rerank", k: int | None = None) -> list[Hit]:
        s = self.settings
        k = k or s.top_k

        if mode == "bm25":
            ranking, scores = self._bm25_ranking(query, k)
            return [Hit(self.chunks[i], float(scores[i])) for i in ranking]

        n = s.candidates_per_retriever
        fused = rrf([self._bm25_ranking(query, n)[0], self._vector_ranking(query, n)], k=s.rrf_k)

        if mode == "hybrid":
            return [Hit(self.chunks[i], 1.0 / (s.rrf_k + r + 1)) for r, i in enumerate(fused[:k])]

        if self.reranker is None:
            raise RuntimeError("hybrid_rerank needs a reranker")
        pool = fused[: s.rerank_pool]
        # TODO: MiniLM misses "sells goods" vs "offering of goods" (q14). try a bigger cross-encoder?
        rerank_scores = self.reranker.score(query, [embedding_text(self.chunks[i]) for i in pool])
        ranked = sorted(zip(pool, rerank_scores), key=lambda p: -p[1])[:k]
        return [Hit(self.chunks[i], score) for i, score in ranked]
