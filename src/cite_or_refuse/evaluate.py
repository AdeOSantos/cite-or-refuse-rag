"""Eval against data/golden.json.

    python -m cite_or_refuse.evaluate --retrieval-only   # free: recall@k + gate 1 only
    python -m cite_or_refuse.evaluate --sweep            # free: gate 1 threshold tradeoff
    python -m cite_or_refuse.evaluate                    # full pipeline, calls Claude
    python -m cite_or_refuse.evaluate --ablation         # full pipeline x 3 retrieval setups
    python -m cite_or_refuse.evaluate --limit 12 --fail-under 0.85   # what CI runs

Metrics
    recall@k            answerable questions with an expected section in the top k
    faithfulness        claims in the drafts that the verifier found supported.
                        Measured before gate 2 throws anything away, so it shows
                        how often the generator goes past its evidence.
    citation hit rate   answered (answerable) questions whose citations include
                        an expected section. A check that doesn't depend on the judge.
    refusal precision   refusals that were on unanswerable questions
    refusal recall      unanswerable questions that got refused
    false refusal rate  answerable questions that got refused
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cite_or_refuse.config import SETTINGS
from cite_or_refuse.retrieve import Hit, Mode, Retriever

MODES: list[Mode] = ["bm25", "hybrid", "hybrid_rerank"]


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    answerable: bool
    expected_refs: list[str]


def load_golden(path: Path = SETTINGS.golden_path) -> list[GoldenItem]:
    items = [GoldenItem(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
    for item in items:
        if item.answerable and not item.expected_refs:
            raise ValueError(f"{item.id} is answerable but has no expected_refs")
    return items


def stratified_subset(items: list[GoldenItem], n: int) -> list[GoldenItem]:
    """First n items keeping the answerable/unanswerable ratio, so the CI subset
    isn't all one kind."""
    unans = [i for i in items if not i.answerable]
    ans = [i for i in items if i.answerable]
    n_unans = max(1, round(n * len(unans) / len(items)))
    return ans[: n - n_unans] + unans[:n_unans]




def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def hit_at_k(hits: list[Hit], expected: list[str], k: int) -> bool:
    return any(h.chunk.section_id in expected for h in hits[:k])


def refusal_metrics(answerable: list[bool], refused: list[bool]) -> dict[str, float | None]:
    tp = sum(r and not a for a, r in zip(answerable, refused))  # refused an unanswerable one
    n_refused = sum(refused)
    n_unans = sum(not a for a in answerable)
    n_ans = sum(answerable)
    false_ref = sum(r and a for a, r in zip(answerable, refused))
    return {
        "refusal_precision": _ratio(tp, n_refused),
        "refusal_recall": _ratio(tp, n_unans),
        "false_refusal_rate": _ratio(false_ref, n_ans),
    }


def percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None




def retrieval_report(retriever: Retriever, items: list[GoldenItem], k: int) -> dict[str, dict]:
    report: dict[str, dict] = {}
    for mode in MODES:
        answerable = [i for i in items if i.answerable]
        hits = [hit_at_k(retriever.search(i.question, mode=mode, k=k), i.expected_refs, k) for i in answerable]
        report[mode] = {f"recall@{k}": _ratio(sum(hits), len(hits))}
    return report


def threshold_sweep(retriever: Retriever, items: list[GoldenItem], thresholds: list[float]) -> list[dict]:
    """Gate 1 alone: refuse when the best reranker score is under the threshold."""
    top_scores = []
    for item in items:
        hits = retriever.search(item.question, mode="hybrid_rerank")
        top_scores.append(hits[0].score if hits else 0.0)
    answerable = [i.answerable for i in items]
    rows = []
    for t in thresholds:
        refused = [s < t for s in top_scores]
        rows.append({"threshold": t, **refusal_metrics(answerable, refused)})
    return rows




def full_report(retriever: Retriever, llm, items: list[GoldenItem], mode: Mode, verbose: bool) -> dict:
    from cite_or_refuse.answer import answer

    k = SETTINGS.top_k
    rows = []
    for item in items:
        result = answer(item.question, retriever, llm, mode=mode)
        rows.append((item, result))
        if verbose:
            status = f"refused ({result.refusal_reason})" if result.refused else "answered"
            ok = "ok " if result.refused != item.answerable else "XX "
            print(f"{ok}{item.id:>4}  {status:<32} {item.question[:70]}", file=sys.stderr)

    answerable_rows = [(i, r) for i, r in rows if i.answerable]
    claims = sum(len(r.verdicts) for _, r in rows)
    supported = sum(v.supported for _, r in rows for v in r.verdicts)
    answered_ans = [(i, r) for i, r in answerable_rows if not r.refused]
    cost = [r.usage.cost_usd for _, r in rows]
    latency = [r.latency_s for _, r in rows]

    return {
        "mode": mode,
        "questions": len(rows),
        "unanswerable": sum(not i.answerable for i, _ in rows),
        f"recall@{k}": _ratio(sum(hit_at_k(r.hits, i.expected_refs, k) for i, r in answerable_rows), len(answerable_rows)),
        "faithfulness": _ratio(supported, claims),
        "claims_checked": claims,
        "citation_hit_rate": _ratio(
            sum(bool(set(r.cited_sections) & set(i.expected_refs)) for i, r in answered_ans), len(answered_ans)
        ),
        **refusal_metrics([i.answerable for i, _ in rows], [r.refused for _, r in rows]),
        "refusal_reasons": {
            reason: sum(r.refusal_reason == reason for _, r in rows)
            for reason in ("low_retrieval_score", "model_declined", "unsupported_claim")
        },
        "cost_per_query_usd": float(np.mean(cost)) if cost else None,
        "latency_p50_s": percentile(latency, 50),
        "latency_p95_s": percentile(latency, 95),
        "failures": [
            {"id": i.id, "answerable": i.answerable, "refused": r.refused, "reason": r.refusal_reason}
            for i, r in rows
            if r.refused == i.answerable
        ],
    }


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "-" if value is None else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--sweep", action="store_true", help="gate 1 threshold sweep (no LLM)")
    parser.add_argument("--ablation", action="store_true", help="full pipeline for every retrieval mode")
    parser.add_argument("--limit", type=int, help="stratified subset of the golden set")
    parser.add_argument("--fail-under", type=float, help="exit 1 if faithfulness is below this")
    parser.add_argument("--out", type=Path, help="write the JSON report here")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    items = load_golden()
    if args.limit:
        items = stratified_subset(items, args.limit)
    retriever = Retriever.load()
    report: dict = {}

    if args.retrieval_only or args.sweep:
        if args.retrieval_only:
            report["retrieval"] = retrieval_report(retriever, items, SETTINGS.top_k)
            for mode, metrics in report["retrieval"].items():
                print(f"{mode:<15} " + "  ".join(f"{k}={_fmt(v)}" for k, v in metrics.items()))
        if args.sweep:
            thresholds = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
            report["sweep"] = threshold_sweep(retriever, items, thresholds)
            print("\nthreshold  refusal_precision  refusal_recall  false_refusal_rate")
            for row in report["sweep"]:
                print(
                    f"{row['threshold']:<10} {_fmt(row['refusal_precision']):<18} "
                    f"{_fmt(row['refusal_recall']):<15} {_fmt(row['false_refusal_rate'])}"
                )
    else:
        from cite_or_refuse.answer import ClaudeLLM

        llm = ClaudeLLM()
        modes = MODES if args.ablation else ["hybrid_rerank"]
        report["runs"] = [full_report(retriever, llm, items, m, args.verbose) for m in modes]
        for run in report["runs"]:
            print(f"\n== {run['mode']}  ({run['questions']} questions, {run['unanswerable']} unanswerable)")
            for key, value in run.items():
                if key not in {"mode", "questions", "unanswerable", "failures"}:
                    print(f"  {key:<20} {_fmt(value)}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    if args.fail_under is not None and "runs" in report:
        faith = report["runs"][-1]["faithfulness"]
        if faith is None or faith < args.fail_under:
            print(f"\nFAIL: faithfulness {_fmt(faith)} < {args.fail_under}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
