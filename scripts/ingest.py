#!/usr/bin/env python3
"""
Ingest SRD markdown files from data/srd/ into ChromaDB.

Usage:
    python scripts/ingest.py

Place any .md files from the SRD 5.2 (e.g. downloaded from
https://github.com/jd-13/SRD-Markdown) into data/srd/ first.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag import VectorStore, chunk_markdown

SRD_DIR = Path("data/srd")
CHROMA_DIR = "data/chroma"


def main():
    md_files = list(SRD_DIR.glob("*.md"))
    if not md_files:
        print(f"No .md files found in {SRD_DIR}/")
        print("Download SRD markdown from: https://github.com/jd-13/SRD-Markdown")
        sys.exit(1)

    store = VectorStore(persist_dir=CHROMA_DIR)
    total = 0
    for f in sorted(md_files):
        chunks = chunk_markdown(f, source_name=f.stem)
        store.ingest(chunks)
        total += len(chunks)
        print(f"  {f.name}: {len(chunks)} chunks")

    print(f"\nDone. {total} total chunks in store ({store.count} in DB).")


if __name__ == "__main__":
    main()
