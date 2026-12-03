from __future__ import annotations

import argparse
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import tiktoken

SUPPORTED_EXTENSIONS = [".html", ".htm", ".txt", ".md"]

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
            self._skip_depth +=1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style") and self._skip_depth > 0:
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
    return parser.text()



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
        p for p in corpus_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load corpus documents for ingestion.")
    parser.add_argument(
        "corpus_dir",
        nargs="?",
        default="data/corpus",
        help="Directory containing source files (default: data/corpus).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/index",
        help="Output directory for ingestion artifacts (used in later steps).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    corpus_dir = Path(args.corpus_dir)
    documents = load_documents(corpus_dir)
    print(f"Loaded {len(documents)} documents from {corpus_dir}")


if __name__ == "__main__":
    main()