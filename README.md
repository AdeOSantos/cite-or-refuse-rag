# cite-or-refuse-rag

A small RAG pipeline with one rule: if it can't point to the evidence, it doesn't answer.

Most RAG demos I've seen will happily answer anything you throw at them. Ask about something that isn't in the documents and you still get a confident, well written answer. It's just made up. I wanted to build the opposite: something that would rather say "I don't know" than guess, and then actually measure how well that works.

It's intentionally small (around 200 lines for the core). The interesting part isn't the pipeline, it's the eval.

## What it looks like

The corpus is the GDPR (articles + recitals). Two questions:

**Q: How long does a controller have to report a personal data breach?**

> Without undue delay and, where feasible, not later than 72 hours after becoming aware of it [1].
>
> [1] gdpr-art-33

**Q: What was the largest GDPR fine issued in Brazil last year?**

> I couldn't find this in the documents I have, so I'm not going to guess. The closest thing I found was Article 83 (general conditions for fines), which doesn't mention specific cases.

The second one is the whole point. The model "knows" plenty about GDPR from training, and a normal RAG setup would probably mix that in with the retrieved chunks and give you something plausible. This one refuses, because nothing it retrieved backs the answer.

## How it works

```
question
   │
   ├── BM25 ──────┐
   │              ├── RRF fusion ── cross-encoder rerank ── top-k chunks
   └── vectors ───┘                                              │
                                                                 ▼
                                             best score too low? → refuse
                                                                 │
                                                                 ▼
                                             LLM writes answer with [n] citations
                                                                 │
                                                                 ▼
                                             each claim checked against its cited chunk
                                                                 │
                                             anything unsupported? → refuse
                                                                 │
                                                                 ▼
                                                              answer
```

There are two places where it can refuse, and they catch different problems:

1. **Before generating.** If even the best reranked chunk scores low, the corpus probably doesn't cover the question. No point calling the LLM at all.
2. **After generating.** The answer gets split into claims, and each one has to be supported by the chunk it cites (checked with an NLI model). The first check catches "there's no evidence". This one catches "there was evidence, but the model went beyond it", which turned out to be the sneakier case.

Retrieval is hybrid: BM25 for exact terms (article numbers, legal wording) and embeddings for paraphrased questions, merged with Reciprocal Rank Fusion. A cross-encoder reranks the top results, and its score is also what the first refusal check uses.

## The eval (the part I actually care about)

`data/golden.jsonl` has questions I wrote by hand. About 30% of them are deliberately unanswerable from the corpus, and they're on topic, like the Brazil fine question above, not "who won the World Cup". Off-topic questions are too easy to refuse and would make the numbers look better than they are.

What gets measured:

- **recall@k**: did the right chunk show up in the top k?
- **faithfulness**: of the claims in the answers, how many are actually supported by the cited chunk?
- **refusal precision**: when it refused, was the question really unanswerable?
- **false-refusal rate**: how often did it refuse a question it *should* have answered?
- cost per query and p50/p95 latency

```bash
python eval/eval.py        # all metrics
python eval/ablation.py    # compares the 3 retrieval setups below
```

### Results

| Setup | recall@5 | faithfulness | refusal precision | false refusals | cost/query | p95 latency |
|---|---|---|---|---|---|---|
| BM25 only | _x_ | _x_ | _x_ | _x_ | _x_ | _x_ |
| BM25 + vectors (RRF) | _x_ | _x_ | _x_ | _x_ | _x_ | _x_ |
| + cross-encoder rerank | _x_ | _x_ | _x_ | _x_ | _x_ | _x_ |

_N questions, M unanswerable._

## The tradeoff nobody puts in their README

It's easy to get perfect faithfulness: just refuse everything. Useless, but technically never wrong.

So the number I watch most closely is the false-refusal rate. Raise the support threshold and the made-up answers go away, but it also starts refusing legit questions. Here's what that looked like:

| support threshold | faithfulness | false refusals |
|---|---|---|
| 0.5 | _x_ | _x_ |
| 0.7 | _x_ | _x_ |
| 0.9 | _x_ | _x_ |

I settled on _x_. For something like legal text, a wrong answer is worse than "I don't know", so I lean careful. If you use this on a different kind of corpus you'll probably want to tune it.

Most of the false refusals I've looked at fall into two buckets:
- answers that need two chunks combined (neither one alone supports the claim)
- the answer is there but worded so differently that the NLI model doesn't connect them

## Things that didn't work

_Filling this in as I go. Real attempts only, with what happened and why I dropped them._

## CI

Every push runs a smaller version of the eval in GitHub Actions. If faithfulness drops below the threshold in `config.py`, the build fails. I added this after realizing how easy it is to tweak a prompt, get nicer sounding answers, and quietly make the thing less honest.

There's also `tests/test_refusal.py`, a quick deterministic test with a mocked LLM that checks clearly out-of-corpus questions get refused.

## Running it

```bash
git clone https://github.com/<you>/cite-or-refuse-rag.git
cd cite-or-refuse-rag
pip install -e .

export LLM_API_KEY=...
python -m cite_or_refuse.ingest data/corpus
python -m cite_or_refuse.answer "Can I ask a company to delete my data?"
pytest
```

Thresholds, k and model names are all in `src/cite_or_refuse/config.py`.

## Layout

```
data/corpus/          GDPR text, one file per article
data/golden.jsonl     eval questions
src/cite_or_refuse/
  ingest.py           chunking + indexes
  retrieve.py         hybrid search + RRF
  rerank.py           cross-encoder
  answer.py           generation, citations, refusal
  config.py
eval/                 metrics + ablation
tests/
```

## Limitations

- The golden set is small and I wrote it myself, so take the numbers as a signal, not a benchmark.
- Multi-hop questions are the weak spot (see the false-refusal section).
- English only for now. No tables or images.
- Vectors live in a numpy file. That's plenty for a few hundred chunks. For a real deployment you'd swap in a proper vector store.

## License

MIT. The GDPR text comes from EUR-Lex and is reused under the EU's reuse policy, with attribution.