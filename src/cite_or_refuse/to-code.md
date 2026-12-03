from __future__ import annotations

import argparse
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import tiktoken


SUPPORTED_EXTENSIONS = {".html", ".htm", ".txt", ".md"}
DEFAULT_ENCODING = "cl100k_base"
DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 64


@dataclass(frozen=True)
class SourceDocument:
    doc_id: str
    source_path: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source_path: str
    chunk_idx: int
    token_start: int
    token_end: int
    text: str


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self._parts.append(data)

    def text(self) -> str:
        return " ".join(" ".join(self._parts).split())


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _html_to_text(raw_html: str) -> str:
    parser = _VisibleTextParser()
    parser.feed(raw_html)
    parser.close()
    return _normalize_text(parser.text())


def _read_document(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".html", ".htm"}:
        return _html_to_text(raw)
    return _normalize_text(raw)


def _collect_source_files(corpus_dir: Path) -> list[Path]:
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")
    if not corpus_dir.is_dir():
        raise NotADirectoryError(f"Corpus path is not a directory: {corpus_dir}")

    files = sorted(
        p for p in corpus_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ValueError(
            f"No supported files found under {corpus_dir}. "
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return files


def load_documents(corpus_dir: Path) -> list[SourceDocument]:
    docs: list[SourceDocument] = []
    for path in _collect_source_files(corpus_dir):
        rel = path.relative_to(corpus_dir).as_posix()
        text = _read_document(path)
        if not text:
            raise ValueError(f"Document has no visible text after normalization: {rel}")
        docs.append(
            SourceDocument(
                doc_id=rel.replace("/", "__"),
                source_path=rel,
                text=text,
            )
        )
    return docs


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


def _chunk_document(
    document: SourceDocument,
    encoding: tiktoken.Encoding,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    token_ids = encoding.encode(document.text)
    if not token_ids:
        raise ValueError(f"Document encoded into zero tokens: {document.source_path}")

    stride = chunk_size - chunk_overlap
    chunks: list[Chunk] = []

    chunk_idx = 0
    for token_start in range(0, len(token_ids), stride):
        token_end = min(token_start + chunk_size, len(token_ids))
        chunk_token_ids = token_ids[token_start:token_end]
        chunk_text = encoding.decode(chunk_token_ids)

        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}:{chunk_idx}",
                doc_id=document.doc_id,
                source_path=document.source_path,
                chunk_idx=chunk_idx,
                token_start=token_start,
                token_end=token_end,
                text=chunk_text,
            )
        )
        chunk_idx += 1

    return chunks


def chunk_documents(
    documents: list[SourceDocument],
    encoding_name: str = DEFAULT_ENCODING,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    _validate_chunking_params(chunk_size, chunk_overlap)
    encoding = tiktoken.get_encoding(encoding_name)

    all_chunks: list[Chunk] = []
    for document in documents:
        all_chunks.extend(
            _chunk_document(
                document=document,
                encoding=encoding,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load and chunk corpus documents.")
    parser.add_argument(
        "corpus_dir",
        nargs="?",
        default="data/corpus",
        help="Directory containing source files (default: data/corpus).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/index",
        help="Output directory for ingestion artifacts (used in next step).",
    )
    parser.add_argument(
        "--encoding",
        default=DEFAULT_ENCODING,
        help=f"tiktoken encoding name (default: {DEFAULT_ENCODING}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in tokens (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Chunk overlap in tokens (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    corpus_dir = Path(args.corpus_dir)

    documents = load_documents(corpus_dir)
    chunks = chunk_documents(
        documents=documents,
        encoding_name=args.encoding,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print(
        f"Loaded {len(documents)} documents from {corpus_dir} "
        f"and created {len(chunks)} chunks "
        f"(encoding={args.encoding}, chunk_size={args.chunk_size}, overlap={args.chunk_overlap})."
    )


if __name__ == "__main__":
    main()