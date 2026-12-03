# cite-or-refuse-rag

A small RAG pipeline over the GDPR that only answers when it can cite the text that backs the answer. If it can't, it says so instead of guessing.

**Status:** early. Right now only the corpus loader works. The pipeline and eval sections below describe what I'm building, not what exists yet.

## Why

Most RAG demos answer everything. Ask about something the documents don't cover and you still get a fluent answer, mostly pulled from the model's own memory. For legal text I'd rather get "that's not in the documents" than a plausible guess, and I want to measure how often it makes that call correctly.

Two questions from `data/golden.json` show what I mean:

- q1: "How long does a controller have to notify the supervisory authority after becoming aware of a personal data breach?" Article 33 covers this (72 hours). It should answer and cite Art. 33.
- q4: "What was the largest GDPR fine issued in Brazil last year?" The regulation can't answer this. It should refuse, even though the model has probably read plenty about GDPR fines.

## Pipeline (planned)

```
question
  -> BM25 + embeddings, merged with RRF
  -> cross-encoder rerank, keep top k
  -> best rerank score below threshold? refuse
  -> LLM answers with [n] citations
  -> split answer into claims, check each one against its cited chunk (NLI)
  -> any claim unsupported? refuse
  -> answer
```

There are two refusal points because they catch different failures. The first is "nothing relevant came back". The second is "something relevant came back, but the model added things that aren't in it".

BM25 is there for exact terms (article numbers, legal wording), embeddings for questions phrased differently from the text. Vectors will just live in a numpy file, which is fine for a few hundred chunks.

## Eval (planned)

The golden set is `data/golden.json`. Each entry has the question, whether the corpus can answer it, and which article(s) it expects:

```json
{"id": "q4", "question": "What was the largest GDPR fine issued in Brazil last year?", "answerable": false, "expected_refs": []}
```

It's 5 questions so far, 2 of them unanswerable, all written by hand. The unanswerable ones are on topic on purpose. Refusing "who won the World Cup" is easy and would make the numbers look better than they are.

Metrics I want to track:

- recall@k: did the expected article come back in the top k
- faithfulness: share of claims supported by the chunk they cite
- refusal precision: when it refused, was the question actually unanswerable
- false refusal rate: how often it refused something it should have answered
- cost per query, p50/p95 latency

False refusals are the one I'll watch most. Refusing everything gives perfect faithfulness and a useless tool, so the support threshold is going to be a tradeoff. I'll put real numbers here once I have them.

## Running it

Only ingestion for now, and it only loads the documents and strips the HTML (no chunking or index yet):

```bash
git clone https://github.com/AdeOSantos/cite-or-refuse-rag.git
cd cite-or-refuse-rag
pip install tiktoken
PYTHONPATH=src python -m cite_or_refuse.ingest data/corpus
```

No pyproject.toml yet, hence the PYTHONPATH.

## Layout

```
data/corpus/        GDPR full text, EUR-Lex HTML (CELEX 32016R0679)
data/golden.json    eval questions
data/index/         ingest output (empty for now)
src/cite_or_refuse/
  ingest.py         loads .html/.htm/.txt/.md and extracts the visible text
```

## TODO

- [x] load the corpus, strip HTML
- [ ] split the EUR-Lex HTML into articles and recitals so ids match golden.json (`gdpr-art-33` etc.)
- [ ] chunking (tiktoken, currently 400 tokens with 50 overlap)
- [ ] BM25 + vector index
- [ ] RRF + reranker
- [ ] answer generation + both refusal checks
- [ ] eval script, plus an ablation: BM25 only / hybrid / hybrid + rerank
- [ ] grow the golden set, keep roughly 30% unanswerable
- [ ] CI that runs a small eval and fails if faithfulness drops
- [ ] pyproject.toml, LICENSE file

## Limitations I already expect

- The golden set is small and I'm writing it myself, so the numbers will be a signal, not a benchmark.
- Questions that need two articles combined will probably trip the claim check, since neither chunk alone supports the answer.
- English only.

## License

MIT. The GDPR text is from EUR-Lex and reused under the EU's reuse policy, with attribution.
