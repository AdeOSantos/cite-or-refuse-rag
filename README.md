# cite-or-refuse-rag

An AI assistant that answers questions about the GDPR (the EU's data protection law), with one rule: it only answers when it can point to the exact part of the law that backs the answer. If it can't, it says "I don't know" instead of guessing.

## The short version

AI chatbots have a well-known problem: they almost never say "I don't know". Ask one something it has no real source for and you still get a confident, well-written answer that may simply be made up. For legal questions that's worse than no answer at all.

This project is an attempt at the opposite. Before answering, it looks up the relevant passages of the GDPR. Then it:

1. **Stops early** if nothing relevant turns up.
2. **Writes the answer** as short statements, each one pointing to the passage it came from, like footnotes.
3. **Checks every statement** against the passage it points to. If even one isn't backed by the text, the whole answer is thrown away and it says it doesn't know.

The part I care about most isn't the chatbot but the **measuring**. I built a test set of 46 questions, and 13 of them can't be answered from the GDPR on purpose. That way I can count how often it answers correctly, how often it rightly refuses, and how often it refuses something it should have answered. Refusing everything would be "safe" but useless, so that last number matters as much as the others.

Here's what a refusal looks like:

```
$ python -m cite_or_refuse.answer "What was the largest GDPR fine issued in Brazil last year?"
I couldn't find this in the documents I have, so I'm not going to guess. The closest thing
I found was Article 83 - General conditions for imposing administrative fines, which doesn't answer it.
```

The AI model has probably read plenty about GDPR fines online. That doesn't matter here: the law itself doesn't say, so it doesn't answer.

**Results so far:** the search step finds the right part of the law for 97% of the answerable questions. The early "nothing relevant" check alone catches 9 of the 13 trick questions, while wrongly refusing only 1 of the 33 real ones. Numbers for the full pipeline are coming (see below).

**Built with:** Python, Claude (Anthropic's AI model), local search models via fastembed, pytest, and GitHub Actions.

---

The rest of this README is the technical detail.

## How it works

The technique is called RAG (retrieval-augmented generation): find relevant text first, then let the AI model answer from that text only.

```
question
  -> keyword search (BM25) + meaning-based search (embeddings), merged with RRF
  -> a reranker re-scores the results, keep the top 5
  -> best score too low? refuse                            (gate 1, no AI call)
  -> Claude answers as a list of claims, each citing [n]   (it can also decline)
  -> a second call checks each claim against what it cites
  -> any claim unsupported? refuse                         (gate 2)
  -> answer with [n] citations
```

The two gates catch different failures. Gate 1 is "nothing relevant came back". Gate 2 is "something relevant came back, but the model added things that aren't in it". A question like "what age of digital consent did France choose?" gets past gate 1 easily, because Article 8 is all about that age, but the article never names France, so it has to be stopped later.

Some details:

- The GDPR source is the official HTML from EUR-Lex. It's split along its own structure, one section per article (99) and per recital (173, the explanatory paragraphs at the start of the law), then cut into chunks of about 400 tokens. Chunk ids look like `gdpr-art-33#0`, so the eval can check answers against article numbers.
- Keyword search (BM25) is good at exact terms like article numbers and legal wording. Embeddings are good at the same question asked in different words, so it uses both. I wrote BM25 by hand. The embedding model (`bge-small-en-v1.5`) and the reranker (`ms-marco-MiniLM-L-6-v2`) run locally through fastembed/ONNX, so there's no heavy torch dependency. Vectors are kept in a numpy file, which is plenty for 327 chunks.
- The answer comes back as structured data (claims plus citation numbers) instead of free text, so every claim arrives with its citations already attached.
- The claim check uses Claude with a strict prompt. I first planned a small NLI model for this, but legal text gets paraphrased a lot, and that's exactly where small NLI models miss the connection. The cost is a second API call per answered question.
- Both calls use `claude-opus-5-5`, with medium effort for the answer and low for the check. Models and thresholds are in [`config.py`](src/cite_or_refuse/config.py).

## Measuring it

`data/golden.json` has 46 questions written for this project. 13 of them (28%) can't be answered from the GDPR, and they're on topic on purpose ("how much did the CNIL fine Google in 2019?", "does the GDPR still apply in the UK after Brexit?"). Refusing "who won the World Cup" is easy and would make the numbers look better than they are.

Each answerable question lists the sections that answer it, including recitals where they actually contain the answer (Recital 59 gives the one-month deadline just as Article 12 does).

```bash
python -m cite_or_refuse.evaluate --retrieval-only --sweep   # free, no API calls
python -m cite_or_refuse.evaluate -v                         # full pipeline
python -m cite_or_refuse.evaluate --ablation                 # full pipeline x 3 search setups
```

What gets measured:

- **recall@5:** the right section shows up in the top 5 search results
- **faithfulness:** share of the model's claims that the checker found backed by the text. It's measured before gate 2 throws anything away, so it shows how often the model goes beyond its sources.
- **citation hit rate:** answered questions whose citations include a correct section. Unlike faithfulness, this doesn't depend on the AI checker.
- **refusal precision / recall:** of the refusals, how many were right; of the unanswerable questions, how many got refused
- **false refusal rate:** answerable questions that got refused anyway
- cost per question, and typical (p50) and slow-case (p95) response time

### Search

| Setup | recall@5 |
|---|---|
| Keyword search only (BM25) | 0.879 |
| Keyword + embeddings (RRF) | 0.909 |
| + reranker | 0.970 |

33 answerable questions. The reranker also makes gate 1 possible: its score works roughly like a confidence level, while the other two scores don't.

### Gate 1 threshold

Gate 1 on its own (no AI call), all 46 questions:

| min reranker score | refusal precision | refusal recall | false refusals |
|---|---|---|---|
| 0.01 | 0.857 | 0.462 | 0.030 |
| 0.05 | 0.900 | 0.692 | 0.030 |
| 0.10 | 0.900 | 0.692 | 0.030 |
| 0.20 | 0.818 | 0.692 | 0.061 |
| 0.50 | 0.833 | 0.769 | 0.061 |
| 0.70 | 0.688 | 0.846 | 0.152 |

I picked 0.05. It does as well as 0.10 here, and with only 46 questions I'd rather set it low and leave borderline cases to gate 2 than tune it tightly to this set. Above 0.2 it starts refusing real questions, for example "From what date does the GDPR apply?", whose best match scores only 0.10.

The one false refusal is "does the GDPR apply to a company outside the EU that sells goods to people in the EU?". Article 3(2) says "offering of goods or services", and the small reranker doesn't connect that to "sells goods".

The 4 unanswerable questions that get through gate 1 (the EDPS's name, France's consent age, the EU-US framework date, Irish breach counts) all sit right next to real content. That's what gate 2 is for.

Raw output: [`data/eval/retrieval.json`](data/eval/retrieval.json).

### Full pipeline

Not run yet. It needs an API key, and the numbers will go here once I've run it.

| Setup | recall@5 | faithfulness | citation hit | refusal precision | false refusals | cost/question | p95 latency |
|---|---|---|---|---|---|---|---|
| Keyword only | | | | | | | |
| Keyword + embeddings | | | | | | | |
| + reranker | | | | | | | |

Gate 1 only applies to the reranker setup. In the other two, gate 2 does all the work.

## Automated checks (CI)

[`ci.yml`](.github/workflows/ci.yml) runs the tests on every push. If the repo has an `ANTHROPIC_API_KEY` secret, it also runs a 12-question eval (same mix of answerable and unanswerable questions) and fails the build when faithfulness drops under `min_faithfulness` in `config.py`. The point is to catch prompt tweaks that make answers sound nicer while making them less honest.

Tests don't use the network or download models. The refusal logic runs against a scripted fake AI model and a simple fake embedder.

## Running it

```bash
git clone https://github.com/AdeOSantos/cite-or-refuse-rag.git
cd cite-or-refuse-rag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m cite_or_refuse.ingest          # builds data/index/ (downloads ~150 MB of models once)
pytest

export ANTHROPIC_API_KEY=...             # or: ant auth login
python -m cite_or_refuse.answer -v "Can I ask a company to delete my data?"
```

`-v` shows the retrieved passages with their scores, and the checker's verdict on each claim.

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

- The question set is small, so treat the numbers as a signal, not a benchmark.
- Questions that need two articles combined are the likely weak spot for the claim check, since each claim is only checked against the passages it cites.
- The claim checker is the same kind of model as the one writing the answer. The citation hit rate is there partly to keep it honest.
- English only. No tables or images.

## Next

- run the full eval and fill in the table above
- try a bigger reranker for the "sells goods" miss
- add a few questions that need two articles, to see how bad that case really is

## License

MIT. The GDPR text comes from EUR-Lex and is reused under the EU's reuse policy, with attribution.
