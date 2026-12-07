"""Load the corpus, split it into sections, chunk by tokens, and write the index.

EUR-Lex HTML gets split on its own structure (one section per article and per
recital), so a chunk can be traced back to "Article 33" instead of to a byte
range in a 10k line file. Anything else (.txt, .md, other HTML) is one section
per file.

Output in --output-dir:
    chunks.jsonl     one Chunk per line
    embeddings.npy   L2-normalised vectors, same order as chunks.jsonl
    manifest.json    settings used, so a stale index is easy to spot
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import tiktoken

from cite_or_refuse.config import SETTINGS

SUPPORTED_EXTENSIONS = {".html", ".htm", ".txt", ".md"}

# EUR-Lex marks articles as <div id="art_33"> and recitals as <div id="rct_85">
_EURLEX_SECTION_ID = re.compile(r"^(art|rct)_(\d+)$")


@dataclass(frozen=True)
class Section:
    section_id: str  # e.g. gdpr-art-33
    title: str  # e.g. "Article 33 - Notification of a personal data breach ..."
    source_path: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # e.g. gdpr-art-33#0
    section_id: str
    title: str
    source_path: str
    chunk_idx: int
    token_start: int
    token_end: int
    text: str


def _normalize_text(text: str) -> str:
    """Collapse whitespace inside lines, drop empty lines."""
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


class _VisibleTextParser(HTMLParser):
    """Visible text of a whole page, one line per block element."""

    _BLOCK_TAGS = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "br"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        return _normalize_text("".join(self._parts))


class _EurLexSectionParser(HTMLParser):
    """Collects text per article / recital div.

    Articles and recitals are never nested in each other, so one "current
    section" plus a div depth counter is enough.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sections: list[tuple[str, int, list[str], list[str]]] = []  # kind, number, title parts, body parts
        self._current: tuple[str, int, list[str], list[str]] | None = None
        self._div_depth = 0
        self._in_title_p = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        if tag == "div":
            if self._current is None:
                match = _EURLEX_SECTION_ID.match(attr.get("id") or "")
                if match:
                    self._current = (match.group(1), int(match.group(2)), [], [])
                    self.sections.append(self._current)
                    self._div_depth = 1
                    return
            elif self._current is not None:
                self._div_depth += 1
        if self._current is None:
            return
        if tag == "p":
            css = attr.get("class") or ""
            # oj-ti-art = "Article 33", oj-sti-art = its subtitle
            self._in_title_p = css in {"oj-ti-art", "oj-sti-art"}
            self._current[3].append("\n")
        elif tag in {"tr", "li", "br"}:
            self._current[3].append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._current is None:
            return
        if tag == "p":
            self._in_title_p = False
        elif tag == "div":
            self._div_depth -= 1
            if self._div_depth == 0:
                self._current = None

    def handle_data(self, data: str) -> None:
        if self._current is None:
            return
        if self._in_title_p:
            self._current[2].append(data)
        else:
            self._current[3].append(data)


def _eurlex_sections(raw_html: str, source_path: str, slug: str) -> list[Section]:
    parser = _EurLexSectionParser()
    parser.feed(raw_html)
    parser.close()

    sections: list[Section] = []
    for kind, number, title_parts, body_parts in parser.sections:
        if kind == "art":
            section_id = f"{slug}-art-{number}"
            # title_parts is ["Article 33", "Notification of ..."]
            pieces = [" ".join(p.split()) for p in title_parts if p.strip()]
            title = " - ".join(pieces) if pieces else f"Article {number}"
        else:
            section_id = f"{slug}-rec-{number}"
            title = f"Recital {number}"
        text = _normalize_text("".join(body_parts))
        if text:
            sections.append(Section(section_id, title, source_path, text))
    return sections


def _slugify(rel_path: str) -> str:
    stem = rel_path.rsplit(".", 1)[0]
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")


def _collect_source_files(corpus_dir: Path) -> list[Path]:
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")
    if not corpus_dir.is_dir():
        raise NotADirectoryError(f"Corpus path is not a directory: {corpus_dir}")

    files = sorted(
        p for p in corpus_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ValueError(
            f"No supported files found under {corpus_dir}. "
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return files


def load_sections(corpus_dir: Path, slug: str = SETTINGS.corpus_slug) -> list[Section]:
    sections: list[Section] = []
    for path in _collect_source_files(corpus_dir):
        rel = path.relative_to(corpus_dir).as_posix()
        raw = path.read_text(encoding="utf-8")

        if path.suffix.lower() in {".html", ".htm"}:
            found = _eurlex_sections(raw, rel, slug)
            if found:
                sections.extend(found)
                continue
            text = _normalize_text(_html_to_text(raw))
        else:
            text = _normalize_text(raw)

        if not text:
            raise ValueError(f"Document has no visible text after normalization: {rel}")
        sections.append(Section(_slugify(rel), rel, rel, text))

    ids = [s.section_id for s in sections]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate section ids: {sorted(dupes)[:5]}")
    return sections


def _html_to_text(raw_html: str) -> str:
    parser = _VisibleTextParser()
    parser.feed(raw_html)
    parser.close()
    return parser.text()


def _validate_chunking_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be >= 0, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap must be smaller than chunk_size. "
            f"Got overlap={chunk_overlap}, chunk_size={chunk_size}"
        )


def _chunk_section(
    section: Section, encoding: tiktoken.Encoding, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    token_ids = encoding.encode(section.text)
    stride = chunk_size - chunk_overlap
    chunks: list[Chunk] = []

    for chunk_idx, token_start in enumerate(range(0, len(token_ids), stride)):
        token_end = min(token_start + chunk_size, len(token_ids))
        chunks.append(
            Chunk(
                chunk_id=f"{section.section_id}#{chunk_idx}",
                section_id=section.section_id,
                title=section.title,
                source_path=section.source_path,
                chunk_idx=chunk_idx,
                token_start=token_start,
                token_end=token_end,
                text=encoding.decode(token_ids[token_start:token_end]),
            )
        )
        if token_end == len(token_ids):
            break  # otherwise the last window would just repeat the overlap
    return chunks


def chunk_sections(
    sections: list[Section],
    encoding_name: str = SETTINGS.encoding,
    chunk_size: int = SETTINGS.chunk_size,
    chunk_overlap: int = SETTINGS.chunk_overlap,
) -> list[Chunk]:
    _validate_chunking_params(chunk_size, chunk_overlap)
    encoding = tiktoken.get_encoding(encoding_name)
    chunks: list[Chunk] = []
    for section in sections:
        chunks.extend(_chunk_section(section, encoding, chunk_size, chunk_overlap))
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """What gets embedded and BM25-indexed: the title helps a lot for short articles."""
    return f"{chunk.title}\n{chunk.text}"


def write_index(chunks: list[Chunk], output_dir: Path, embedding_model: str) -> None:
    from fastembed import TextEmbedding  # slow import, keep it out of the tests' path

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    model = TextEmbedding(embedding_model)
    vectors = np.array(list(model.embed([embedding_text(c) for c in chunks])), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(output_dir / "embeddings.npy", vectors)

    manifest = {
        "chunks": len(chunks),
        "sections": len({c.section_id for c in chunks}),
        "embedding_model": embedding_model,
        "encoding": SETTINGS.encoding,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split, chunk and index the corpus.")
    parser.add_argument("corpus_dir", nargs="?", default=str(SETTINGS.corpus_dir))
    parser.add_argument("--output-dir", default=str(SETTINGS.index_dir))
    parser.add_argument("--chunk-size", type=int, default=SETTINGS.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=SETTINGS.chunk_overlap)
    parser.add_argument("--dry-run", action="store_true", help="chunk only, don't embed or write")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    sections = load_sections(Path(args.corpus_dir))
    chunks = chunk_sections(sections, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    print(f"{len(sections)} sections -> {len(chunks)} chunks")
    if args.dry_run:
        return
    write_index(chunks, Path(args.output_dir), SETTINGS.embedding_model)
    print(f"index written to {args.output_dir}")


if __name__ == "__main__":
    main()
