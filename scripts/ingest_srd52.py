#!/usr/bin/env python3
"""
Ingest SRD 5.2.1 split markdown files into ChromaDB.

Reads from data/srd_52/split/ (flat files + spells/ and monsters/ subdirs).
Writes to data/chroma_52/ — a separate store from the 5.1 data.

Usage:
    python scripts/ingest_srd52.py

To switch the engine to use this data, update CHROMA_DIR in main.py and
query_engine.py to "data/chroma_52".
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag import VectorStore, chunk_markdown

SRD_DIR = Path("data/srd_52/split")
CHROMA_DIR = "data/chroma_52"


def main():
    # Collect all .md files: top-level + spells/ + monsters/
    md_files = (
        list(SRD_DIR.glob("*.md"))
        + list((SRD_DIR / "spells").glob("*.md"))
        + list((SRD_DIR / "monsters").glob("*.md"))
    )
    if not md_files:
        print(f"No .md files found under {SRD_DIR}/")
        print("Run scripts/split_srd52.py first.")
        sys.exit(1)

    store = VectorStore(persist_dir=CHROMA_DIR)
    total = 0
    for f in sorted(md_files):
        chunks = chunk_markdown(f, source_name=f.stem)
        store.ingest(chunks)
        total += len(chunks)
        print(f"  {f.relative_to(SRD_DIR)}: {len(chunks)} chunks")

    print(f"\nDone. {total} total chunks in store ({store.count} in DB).")
    print(f"\nTo use this data, set CHROMA_DIR = \"{CHROMA_DIR}\" in main.py and src/engine/query_engine.py")


if __name__ == "__main__":
    main()
