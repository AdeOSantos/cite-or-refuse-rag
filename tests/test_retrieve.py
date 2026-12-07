from cite_or_refuse.retrieve import BM25, rrf, tokenize


def test_tokenize_drops_stopwords_keeps_numbers() -> None:
    assert tokenize("The controller shall notify within 72 hours.") == ["controller", "shall", "notify", "within", "72", "hours"]


def test_bm25_prefers_rare_exact_terms() -> None:
    docs = [tokenize(t) for t in ["data data data", "breach notification 72 hours", "data subject rights"]]
    scores = BM25(docs).scores(tokenize("72 hours"))
    assert scores.argmax() == 1
    assert scores[0] == 0


def test_rrf_rewards_agreement() -> None:
    # 2 is second in both lists, 0 and 1 are first in one list only
    assert rrf([[0, 2, 3], [1, 2, 4]])[0] == 2


def test_search_modes(retriever) -> None:
    q = "how many hours to notify a personal data breach"
    for mode in ("bm25", "hybrid", "hybrid_rerank"):
        hits = retriever.search(q, mode=mode, k=2)
        assert hits[0].chunk.section_id == "gdpr-art-33", mode
        assert len(hits) <= 2
