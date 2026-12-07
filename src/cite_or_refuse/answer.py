"""Generation with citations, plus the two refusal checks.

    gate 1  best reranker score < min_rerank_score  -> refuse, no LLM call
    draft   the model answers as a list of claims, each citing [n] chunks
            (it may also decline on its own if the chunks don't cover it)
    gate 2  a second call checks every claim against the chunks it cites;
            any unsupported claim -> refuse

The LLM sits behind a small protocol so tests can swap in a fake.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from cite_or_refuse.config import SETTINGS, Settings
from cite_or_refuse.retrieve import Hit, Mode, Retriever

RefusalReason = Literal["low_retrieval_score", "model_declined", "unsupported_claim"]




class Claim(BaseModel):
    text: str = Field(description="One factual statement, in plain words.")
    citations: list[int] = Field(description="Numbers of the excerpts that state this claim.")


class Draft(BaseModel):
    answerable: bool = Field(description="False if the excerpts don't contain the answer.")
    claims: list[Claim] = Field(description="Empty when answerable is false.")


class Verdict(BaseModel):
    claim_index: int
    supported: bool
    reason: str = Field(description="One short sentence.")


class Verification(BaseModel):
    verdicts: list[Verdict]




@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd


class LLM(Protocol):
    def draft(self, question: str, excerpts: list[Hit]) -> tuple[Draft, Usage]: ...

    def verify(self, claims: list[Claim], excerpts: list[Hit]) -> tuple[Verification, Usage]: ...


DRAFT_SYSTEM = """\
You answer questions about a legal text using only the numbered excerpts you are given.

Rules:
- Every claim must be stated by the excerpts it cites. Don't add facts from memory, \
even if you're confident they're true.
- Split the answer into short, separate claims, each with the excerpt numbers that support it.
- Keep the wording close to the excerpts. Numbers, deadlines and conditions must match exactly.
- If the excerpts don't answer the question, set answerable to false and return no claims. \
A partial answer that leaves out the part being asked about counts as not answerable.
"""

VERIFY_SYSTEM = """\
You check whether claims are supported by the excerpts they cite.

A claim is supported only if the cited excerpts state it, or it follows directly from them \
without outside knowledge. Paraphrase is fine. Anything extra (a number, a condition, a \
name, a scope) that the cited excerpts don't contain makes the claim unsupported. \
Judge each claim only against the excerpts it cites, not the other ones.
"""


def _format_excerpts(excerpts: list[Hit], only: set[int] | None = None) -> str:
    blocks = []
    for n, hit in enumerate(excerpts, start=1):
        if only is not None and n not in only:
            continue
        blocks.append(f"<excerpt n={n} source=\"{hit.chunk.title}\">\n{hit.chunk.text}\n</excerpt>")
    return "\n\n".join(blocks)


class ClaudeLLM:
    def __init__(self, settings: Settings = SETTINGS) -> None:
        import anthropic

        self.settings = settings
        self.client = anthropic.Anthropic()

    def _cost(self, model: str, usage: object) -> Usage:
        inp = getattr(usage, "input_tokens", 0) or 0
        out = getattr(usage, "output_tokens", 0) or 0
        price_in, price_out = self.settings.prices.get(model, (0.0, 0.0))
        return Usage(inp, out, (inp * price_in + out * price_out) / 1_000_000)

    def _parse(self, model: str, effort: str, system: str, prompt: str, schema: type[BaseModel]):
        response = self.client.beta.messages.parse(
            model=model,
            max_tokens=self.settings.max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            output_format=schema,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(
                f"{model} returned no parsed output (stop_reason={response.stop_reason}, "
                f"request_id={response._request_id})"
            )
        return response.parsed_output, self._cost(model, response.usage)

    def draft(self, question: str, excerpts: list[Hit]) -> tuple[Draft, Usage]:
        prompt = f"{_format_excerpts(excerpts)}\n\nQuestion: {question}"
        s = self.settings
        return self._parse(s.answer_model, s.answer_effort, DRAFT_SYSTEM, prompt, Draft)

    def verify(self, claims: list[Claim], excerpts: list[Hit]) -> tuple[Verification, Usage]:
        cited = {n for c in claims for n in c.citations}
        lines = [f"{i}. {c.text}  (cites: {', '.join(map(str, c.citations)) or 'nothing'})" for i, c in enumerate(claims)]
        prompt = f"{_format_excerpts(excerpts, only=cited)}\n\nClaims:\n" + "\n".join(lines)
        s = self.settings
        return self._parse(s.verify_model, s.verify_effort, VERIFY_SYSTEM, prompt, Verification)




@dataclass
class Result:
    question: str
    refused: bool
    text: str
    refusal_reason: RefusalReason | None = None
    hits: list[Hit] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    verdicts: list[Verdict] = field(default_factory=list)
    cited_sections: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0


def _refusal_text(hits: list[Hit]) -> str:
    base = "I couldn't find this in the documents I have, so I'm not going to guess."
    if hits:
        return f"{base} The closest thing I found was {hits[0].chunk.title}, which doesn't answer it."
    return base


def _render(claims: list[Claim], excerpts: list[Hit]) -> tuple[str, list[str]]:
    used: list[int] = []
    sentences = []
    for claim in claims:
        nums = [n for n in claim.citations if 1 <= n <= len(excerpts)]
        used += [n for n in nums if n not in used]
        sentences.append(claim.text.rstrip() + "".join(f" [{n}]" for n in nums))
    sources = [f"[{n}] {excerpts[n - 1].chunk.section_id} ({excerpts[n - 1].chunk.title})" for n in sorted(used)]
    sections = list(dict.fromkeys(excerpts[n - 1].chunk.section_id for n in sorted(used)))
    return " ".join(sentences) + "\n\n" + "\n".join(sources), sections


def check_claims(claims: list[Claim], verification: Verification, n_excerpts: int) -> list[Verdict]:
    """One verdict per claim. Claims the verifier skipped, or that cite nothing
    valid, count as unsupported."""
    by_index = {v.claim_index: v for v in verification.verdicts}
    verdicts = []
    for i, claim in enumerate(claims):
        if not any(1 <= n <= n_excerpts for n in claim.citations):
            verdicts.append(Verdict(claim_index=i, supported=False, reason="cites no valid excerpt"))
        else:
            verdicts.append(by_index.get(i) or Verdict(claim_index=i, supported=False, reason="not checked"))
    return verdicts


def answer(
    question: str,
    retriever: Retriever,
    llm: LLM,
    settings: Settings = SETTINGS,
    min_rerank_score: float | None = None,
    mode: Mode = "hybrid_rerank",
) -> Result:
    """Gate 1 only runs in hybrid_rerank mode: BM25 and RRF scores aren't
    calibrated enough to threshold, so the other modes rely on gate 2 alone."""
    start = time.perf_counter()
    threshold = settings.min_rerank_score if min_rerank_score is None else min_rerank_score
    hits = retriever.search(question, mode=mode, k=settings.top_k)
    result = Result(question=question, refused=True, text=_refusal_text(hits), hits=hits)

    def done() -> Result:
        result.latency_s = time.perf_counter() - start
        return result

    if not hits or (mode == "hybrid_rerank" and hits[0].score < threshold):
        result.refusal_reason = "low_retrieval_score"
        return done()

    draft, usage = llm.draft(question, hits)
    result.usage.add(usage)
    if not draft.answerable or not draft.claims:
        result.refusal_reason = "model_declined"
        return done()
    result.claims = draft.claims

    verification, usage = llm.verify(draft.claims, hits)
    result.usage.add(usage)
    result.verdicts = check_claims(draft.claims, verification, len(hits))
    if not all(v.supported for v in result.verdicts):
        result.refusal_reason = "unsupported_claim"
        return done()

    result.refused = False
    result.text, result.cited_sections = _render(draft.claims, hits)
    return done()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the GDPR a question.")
    parser.add_argument("question")
    parser.add_argument("-v", "--verbose", action="store_true", help="show retrieval scores and claim checks")
    args = parser.parse_args()

    result = answer(args.question, Retriever.load(), ClaudeLLM())
    print(result.text)
    if args.verbose:
        print("\n--- retrieved")
        for hit in result.hits:
            print(f"{hit.score:.3f}  {hit.chunk.chunk_id}  {hit.chunk.title}")
        for v in result.verdicts:
            mark = "ok " if v.supported else "NO "
            print(f"{mark} {result.claims[v.claim_index].text}  -- {v.reason}")
        print(f"\nrefusal_reason={result.refusal_reason}  cost=${result.usage.cost_usd:.4f}  {result.latency_s:.1f}s")


if __name__ == "__main__":
    main()
