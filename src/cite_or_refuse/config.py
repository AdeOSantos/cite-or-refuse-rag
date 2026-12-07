"""All the knobs in one place. Override per run with CLI flags where offered."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # paths
    corpus_dir: Path = Path("data/corpus")
    index_dir: Path = Path("data/index")
    golden_path: Path = Path("data/golden.json")

    # chunking
    encoding: str = "cl100k_base"
    chunk_size: int = 400
    chunk_overlap: int = 64
    corpus_slug: str = "gdpr"  # section ids become gdpr-art-33, gdpr-rec-85, ...

    # retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    candidates_per_retriever: int = 30  # per retriever, before RRF
    rerank_pool: int = 20  # cross-encoder is the slow part (~2s for 20 on my laptop)
    top_k: int = 5  # chunks handed to the LLM
    rrf_k: int = 60

    # refusal gate 1: best reranker score (sigmoid, 0..1) below this -> refuse before calling the LLM.
    # 0.05 and 0.10 gave the same numbers on the sweep, went with the lower one (see README)
    min_rerank_score: float = 0.05

    # LLM
    answer_model: str = "claude-opus-5-5"
    answer_effort: str = "medium"
    verify_model: str = "claude-opus-5-5"
    verify_effort: str = "low"
    max_tokens: int = 16000
    # USD per million tokens (input, output), used for cost/query in the eval
    prices: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {"claude-opus-5-5": (4.0, 20.0)}
    )

    # CI gate: eval fails below this draft faithfulness
    min_faithfulness: float = 0.85


SETTINGS = Settings()
