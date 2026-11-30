from __future__ import annotations

import argparse
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path



SUPPORTED_EXTENSIONS = [".html", ".htm", ".txt", ".md"]


@dataclass(frozen=true)
class SourceDocument:
    doc_id: str
    source_path: str
    text: str





    

