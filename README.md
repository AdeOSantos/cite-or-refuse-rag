# cite-or-refuse-rag

A small RAG pipeline over the GDPR that only answers when it can cite the text that backs the answer. If it can't, it says so instead of guessing.

## Why

Most RAG demos answer everything. Ask about something the documents don't cover and you still get a fluent answer, mostly pulled from the model's own memory. For legal text I'd rather get "that's not in the documents" than a plausible guess, and I want to measure how often it makes that call correctly.

```
$ python -m cite_or_refuse.answer "What was the largest GDPR fine issued in Brazil last year?"
I couldn't find this in the documents I have, so I'm not going to guess. The closest thing
I found was Article 83 - General conditions for imposing administrative fines, which doesn't answer it.
```

The model has probably read plenty about GDPR fines. That doesn't matter here: nothing retrieved backs an answer, so it doesn't give one.

## Pipeline

```
question
  -> BM25 + embeddings, merged with RRF
  -> cross-encoder rerank, keep top 5
  -> best rerank score below threshold? refuse            (gate 1, no LLM call)
  -> Claude answers as a list of claims, each citing [n]  (it can also decline)
  -> second call checks each claim against what it cites
  -> any claim unsupported? refuse                        (gate 2)
  -> answer with [n] citations
```

The two gates catch different failures. Gate 1 is "nothing relevant came back". Gate 2 is "something relevant came back, but the model added things that aren't in it". A question like "what age of digital consent did France choose?" gets past gate 1 easily, because Article 8 is all about that, but the article doesn't name France, so it has to be stopped later.

Some details:

- The EUR-Lex HTML is split on its own structure, one section per article (99) and per recital (173), then chunked at 400 tokens with 64 overlap. Chunk ids look like `gdpr-art-33#0`, so the eval can check against article numbers.
- BM25 handles exact terms (article numbers, legal wording) and embeddings handle paraphrases. BM25 is hand-written. Embeddings (`bge-small-en-v1.5`) and the reranker (`ms-marco-MiniLM-L-6-v2`) run locally through fastembed/ONNX, so there's no torch dependency. Vectors are a numpy file, which is plenty for 327 chunks.
- The answer comes back as structured output (claims + citation numbers) instead of free text, so there's no sentence-splitting step and every claim has its citations attached.
- Claim checking uses Claude with a strict prompt instead of an NLI model. I first planned NLI, but legal text gets paraphrased a lot, and that's exactly where small NLI models miss the link. The cost is a second API call per answered question.
- Both calls use `claude-opus-5-5` with adaptive thinking: medium effort for the answer, low for the check. Models and thresholds are in [`config.py`](src/cite_or_refuse/config.py).

## Eval

`data/golden.json` has 46 hand-written questions. 13 of them (28%) can't be answered from the corpus, and they're on topic on purpose ("how much did the CNIL fine Google in 2019?", "does the GDPR still apply in the UK after Brexit?"). Refusing "who won the World Cup" is easy and would make the numbers look better than they are.

Each answerable question lists the sections that answer it, recitals included where they actually contain the answer (Recital 59 gives the one-month deadline just as Article 12 does).

```bash
python -m cite_or_refuse.evaluate --retrieval-only --sweep   # free, no API calls
python -m cite_or_refuse.evaluate -v                         # full pipeline
python -m cite_or_refuse.evaluate --ablation                 # full pipeline x 3 retrieval setups
```

Metrics:

- recall@5: an expected section shows up in the top 5
- faithfulness: share of drafted claims the checker found supported. Measured before gate 2 throws anything away, so it shows how often the generator goes past its evidence.
- citation hit rate: answered questions whose citations include an expected section. Unlike faithfulness, this doesn't depend on the judge.
- refusal precision / recall: of the refusals, how many were right; of the unanswerable questions, how many got refused
- false refusal rate: answerable questions that got refused
- cost per query, p50/p95 latency

### Retrieval

| Setup | recall@5 |
|---|---|
| BM25 only | 0.879 |
| BM25 + vectors (RRF) | 0.909 |
| + cross-encoder rerank | 0.970 |

33 answerable questions. The rerank step is also what makes gate 1 possible, because its score is roughly calibrated while BM25 and RRF scores aren't.

### Gate 1 threshold

Gate 1 on its own (no LLM), all 46 questions:

| min rerank score | refusal precision | refusal recall | false refusals |
|---|---|---|---|
| 0.01 | 0.857 | 0.462 | 0.030 |
| 0.05 | 0.900 | 0.692 | 0.030 |
| 0.10 | 0.900 | 0.692 | 0.030 |
| 0.20 | 0.818 | 0.692 | 0.061 |
| 0.50 | 0.833 | 0.769 | 0.061 |
| 0.70 | 0.688 | 0.846 | 0.152 |

I picked 0.05. It does as well as 0.10 here, and with only 46 questions I'd rather sit lower and leave borderline cases to gate 2 than tune tightly to this set. Above 0.2 it starts refusing real questions, for example "From what date does the GDPR apply?", whose best match scores only 0.10.

The one false refusal is "does the GDPR apply to a company outside the EU that sells goods to people in the EU?". Article 3(2) says "offering of goods or services", and the reranker doesn't connect that to "sells goods". It's a known weakness of the small cross-encoder.

The 4 unanswerable questions that get through gate 1 (EDPS name, France's consent age, the EU-US framework date, Irish breach counts) all sit right next to real content. That's what gate 2 is for.

Raw output: [`data/eval/retrieval.json`](data/eval/retrieval.json).

### Full pipeline

Not run yet. It needs an API key, and these numbers will go here once I've run it.

| Setup | recall@5 | faithfulness | citation hit | refusal precision | false refusals | cost/query | p95 latency |
|---|---|---|---|---|---|---|---|
| BM25 only | | | | | | | |
| BM25 + vectors (RRF) | | | | | | | |
| + cross-encoder rerank | | | | | | | |

Gate 1 only applies to the rerank setup. In the other two, gate 2 does all the work.

## CI

[`ci.yml`](.github/workflows/ci.yml) runs the tests on every push. If the repo has an `ANTHROPIC_API_KEY` secret, it also runs a 12-question eval (same answerable/unanswerable mix as the full set) and fails the build when faithfulness drops under `min_faithfulness` in `config.py`. The point is to catch prompt tweaks that make answers sound nicer while making them less honest.

Tests don't hit the network or download models. The refusal logic runs against a scripted fake LLM and a bag-of-words fake embedder.

## Running it

```bash
git clone https://github.com/AdeOSantos/cite-or-refuse-rag.git
cd cite-or-refuse-rag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m cite_or_refuse.ingest          # builds data/index/ (downloads ~150 MB of ONNX models once)
pytest

export ANTHROPIC_API_KEY=...             # or: ant auth login
python -m cite_or_refuse.answer -v "Can I ask a company to delete my data?"
```

`-v` prints the retrieved chunks with their scores and the checker's verdict on each claim.

Gate 1 refusals don't call the API, so the Brazil example above works without a key.

## Layout

```
data/corpus/          GDPR full text, EUR-Lex HTML (CELEX 32016R0679)
data/golden.json      eval questions
data/eval/            saved eval reports
src/cite_or_refuse/
  config.py           thresholds, models, k
  ingest.py           article/recital split, chunking, embeddings
  retrieve.py         BM25, vectors, RRF, reranker
  answer.py           drafting, claim check, both refusal gates
  evaluate.py         metrics, threshold sweep, ablation
tests/
```

## Limitations

- The golden set is small and I wrote it myself, so treat the numbers as a signal, not a benchmark.
- Questions that need two articles combined are the likely weak spot for the claim check, since a claim is checked only against the chunks it cites.
- The claim checker is the same model family as the generator. Citation hit rate is there partly to keep it honest.
- English only. No tables or images.

## Next

- run the full eval and fill in the table above
- try a bigger reranker for the q14 miss
- a few multi-article questions in the golden set, to see how bad that case really is

## License

MIT. The GDPR text comes from EUR-Lex and is reused under the EU's reuse policy, with attribution.
