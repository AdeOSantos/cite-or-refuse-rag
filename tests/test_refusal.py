"""The refusal logic with a scripted LLM: no network, no models."""

from __future__ import annotations

from cite_or_refuse.answer import Claim, Draft, Usage, Verdict, Verification, answer
from cite_or_refuse.config import Settings

SETTINGS = Settings(top_k=3, min_rerank_score=0.3)


class ScriptedLLM:
    def __init__(self, draft: Draft | None = None, supported: list[bool] | None = None) -> None:
        self._draft = draft
        self._supported = supported or []
        self.calls: list[str] = []

    def draft(self, question, excerpts):
        self.calls.append("draft")
        assert self._draft is not None, "draft should not have been called"
        return self._draft, Usage(100, 20, 0.001)

    def verify(self, claims, excerpts):
        self.calls.append("verify")
        verdicts = [Verdict(claim_index=i, supported=s, reason="-") for i, s in enumerate(self._supported)]
        return Verification(verdicts=verdicts), Usage(50, 10, 0.0005)


def test_out_of_corpus_question_is_refused_without_calling_the_llm(retriever) -> None:
    llm = ScriptedLLM()
    result = answer("Who won the 2022 World Cup final?", retriever, llm, SETTINGS)

    assert result.refused and result.refusal_reason == "low_retrieval_score"
    assert llm.calls == []
    assert "not going to guess" in result.text


def test_model_can_decline(retriever) -> None:
    llm = ScriptedLLM(Draft(answerable=False, claims=[]))
    result = answer("What age of consent did France pick for a child?", retriever, llm, SETTINGS)

    assert result.refused and result.refusal_reason == "model_declined"
    assert llm.calls == ["draft"]
    assert "Article 8" in result.text  # points at the closest thing it found


def test_one_unsupported_claim_refuses_the_whole_answer(retriever) -> None:
    draft = Draft(answerable=True, claims=[
        Claim(text="The controller has 72 hours to notify the breach.", citations=[1]),
        Claim(text="Late notification costs 10 000 EUR per day.", citations=[1]),
    ])
    llm = ScriptedLLM(draft, supported=[True, False])
    result = answer("How many hours to notify a personal data breach?", retriever, llm, SETTINGS)

    assert result.refused and result.refusal_reason == "unsupported_claim"
    assert "72 hours" not in result.text  # nothing from the draft leaks out
    assert result.usage.cost_usd == 0.0015


def test_supported_answer_has_citations(retriever) -> None:
    draft = Draft(answerable=True, claims=[Claim(text="Not later than 72 hours after becoming aware of it.", citations=[1])])
    result = answer("How many hours to notify a personal data breach?", retriever, ScriptedLLM(draft, [True]), SETTINGS)

    assert not result.refused
    assert result.text.startswith("Not later than 72 hours after becoming aware of it. [1]")
    assert "[1] gdpr-art-33" in result.text
    assert result.cited_sections == ["gdpr-art-33"]


def test_bad_citation_counts_as_unsupported_even_if_judge_says_ok(retriever) -> None:
    draft = Draft(answerable=True, claims=[Claim(text="72 hours.", citations=[9])])
    result = answer("How many hours to notify a personal data breach?", retriever, ScriptedLLM(draft, [True]), SETTINGS)

    assert result.refused and result.verdicts[0].reason == "cites no valid excerpt"


def test_claim_the_judge_skipped_counts_as_unsupported(retriever) -> None:
    draft = Draft(answerable=True, claims=[Claim(text="a", citations=[1]), Claim(text="b", citations=[1])])
    result = answer("How many hours to notify a personal data breach?", retriever, ScriptedLLM(draft, [True]), SETTINGS)

    assert result.refused and result.refusal_reason == "unsupported_claim"
