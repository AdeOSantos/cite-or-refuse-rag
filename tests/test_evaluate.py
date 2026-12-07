from pathlib import Path

from cite_or_refuse.evaluate import load_golden, refusal_metrics, stratified_subset
from cite_or_refuse.ingest import load_sections


def test_refusal_metrics() -> None:
    answerable = [True, True, False, False]
    refused = [True, False, True, False]
    m = refusal_metrics(answerable, refused)
    assert m == {"refusal_precision": 0.5, "refusal_recall": 0.5, "false_refusal_rate": 0.5}


def test_no_refusals_means_precision_is_undefined_not_zero() -> None:
    assert refusal_metrics([True, False], [False, False])["refusal_precision"] is None


def test_golden_set_is_consistent_with_the_corpus() -> None:
    items = load_golden(Path("data/golden.json"))
    section_ids = {s.section_id for s in load_sections(Path("data/corpus"))}

    assert len({i.id for i in items}) == len(items)
    for item in items:
        assert set(item.expected_refs) <= section_ids, item.id
        assert item.answerable == bool(item.expected_refs), item.id
    share_unanswerable = sum(not i.answerable for i in items) / len(items)
    assert 0.2 <= share_unanswerable <= 0.4


def test_ci_subset_keeps_both_kinds() -> None:
    subset = stratified_subset(load_golden(Path("data/golden.json")), 12)
    assert len(subset) == 12
    assert 2 <= sum(not i.answerable for i in subset) <= 5
