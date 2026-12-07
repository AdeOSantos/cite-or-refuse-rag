from pathlib import Path

import pytest
import tiktoken

from cite_or_refuse.ingest import Section, _chunk_section, chunk_sections, load_sections

EURLEX = """<html><body>
<div class="eli-subdivision" id="rct_1"><table><tr>
  <td><p class="oj-normal">(1)</p></td><td><p class="oj-normal">Protection of personal data is a fundamental right.</p></td>
</tr></table></div>
<div class="eli-subdivision" id="art_33">
  <p class="oj-ti-art">Article 33</p>
  <div class="eli-title"><p class="oj-sti-art">Notification of a personal data breach</p></div>
  <div id="033.001"><p class="oj-normal">1.   The controller shall notify within 72 hours.</p></div>
  <div id="033.002"><p class="oj-normal">2.   The processor shall notify the controller.</p></div>
</div>
<p>Done at Brussels.</p>
</body></html>"""


def test_eurlex_html_is_split_into_articles_and_recitals(tmp_path: Path) -> None:
    (tmp_path / "gdpr.html").write_text(EURLEX, encoding="utf-8")
    sections = {s.section_id: s for s in load_sections(tmp_path)}

    assert set(sections) == {"gdpr-rec-1", "gdpr-art-33"}
    art = sections["gdpr-art-33"]
    assert art.title == "Article 33 - Notification of a personal data breach"
    assert "72 hours" in art.text and "processor shall notify" in art.text
    assert "Article 33" not in art.text  # title kept out of the body
    assert "Brussels" not in art.text  # text after the div doesn't leak in
    assert sections["gdpr-rec-1"].title == "Recital 1"


def test_plain_files_become_one_section_each(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "Policy v2.md").write_text("# Policy\n\nKeep   data  short.", encoding="utf-8")
    (tmp_path / "ignored.pdf").write_text("nope")

    [section] = load_sections(tmp_path)
    assert section.section_id == "notes-policy-v2"
    assert section.text == "# Policy\nKeep data short."


def test_missing_or_empty_corpus_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_sections(tmp_path / "nope")
    with pytest.raises(ValueError, match="No supported files"):
        load_sections(tmp_path)


def test_chunks_overlap_and_dont_repeat_the_tail() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    text = " ".join(f"word{i}" for i in range(300))
    n_tokens = len(enc.encode(text))
    chunks = _chunk_section(Section("s", "S", "s.txt", text), enc, chunk_size=100, chunk_overlap=20)

    assert [c.chunk_id for c in chunks][:2] == ["s#0", "s#1"]
    assert chunks[1].token_start == 80
    assert chunks[-1].token_end == n_tokens
    assert chunks[-2].token_end < n_tokens  # last chunk isn't just a copy of the overlap


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, -1), (10, 10)])
def test_bad_chunk_params(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_sections([], chunk_size=size, chunk_overlap=overlap)
