"""
ChromaDB-backed vector store for SRD chunks.
Uses sentence-transformers for local embeddings (no API cost).
"""

from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from .chunker import Chunk

_EMBED_MODEL = "all-MiniLM-L6-v2"
_COLLECTION = "dnd_srd"


class VectorStore:
    def __init__(self, persist_dir: str = "./data/chroma"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=_EMBED_MODEL
        )
        self._col = self._client.get_or_create_collection(
            name=_COLLECTION,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self._col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        print(f"Ingested {len(chunks)} chunks into '{_COLLECTION}'")

    def query(
        self,
        text: str,
        n_results: int = 5,
        category_filter: Optional[str] = None,
    ) -> list[dict]:
        where = {"category": category_filter} if category_filter else None
        results = self._col.query(
            query_texts=[text],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        return [
            {"text": d, "metadata": m, "score": 1 - dist}
            for d, m, dist in zip(docs, metas, distances)
        ]

    def filter_by_metadata(
        self,
        filters: dict,
        category: Optional[str] = None,
    ) -> list[dict]:
        """Return all chunks matching metadata filters, with in-memory substring matching.

        Fetches all chunks of the given category from ChromaDB, then applies filters in
        Python. Substring filters (immune_to, resistant_to etc.) match anywhere in the
        stored comma-separated string. cr_max/cr_min compare numerically against cr_num.
        """
        # Fetch all chunks for this category via a simple equality filter
        where: Optional[dict] = {"category": {"$eq": category}} if category else None
        results = self._col.get(where=where, include=["documents", "metadatas"])

        cr_max = filters.pop("cr_max", None)
        cr_min = filters.pop("cr_min", None)

        def matches(meta: dict) -> bool:
            for key, value in filters.items():
                stored = meta.get(key, "")
                if key in ("legendary", "has_spellcasting"):
                    if not value:
                        continue
                    if stored != "true":
                        return False
                else:
                    if str(value).lower() not in str(stored).lower():
                        return False
            if cr_max is not None and meta.get("cr_num") is not None:
                if meta["cr_num"] > float(cr_max):
                    return False
            if cr_min is not None and meta.get("cr_num") is not None:
                if meta["cr_num"] < float(cr_min):
                    return False
            return True

        return [
            {"text": d, "metadata": m}
            for d, m in zip(results["documents"], results["metadatas"])
            if matches(m)
        ]

    @property
    def count(self) -> int:
        return self._col.count()
