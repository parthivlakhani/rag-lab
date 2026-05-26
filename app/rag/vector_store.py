from __future__ import annotations

import os

# Disable Chroma telemetry (avoids posthog version mismatch warnings/errors).
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")

from dataclasses import dataclass
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from ..config import get_settings


@dataclass
class Retrieved:
    id: str
    text: str
    metadata: dict[str, Any]
    score: float  # higher is better


_client: Optional[chromadb.api.ClientAPI] = None


def get_chroma_client() -> chromadb.api.ClientAPI:
    global _client
    if _client is None:
        settings = get_settings()
        _client = chromadb.PersistentClient(
            path=str(settings.chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
    return _client


def collection_name(pipeline_id: int, suffix: str = "") -> str:
    base = f"pipeline_{pipeline_id}"
    return f"{base}_{suffix}" if suffix else base


class VectorStore:
    """Thin wrapper around a Chroma collection. Embeddings are computed externally."""

    def __init__(self, name: str):
        self.name = name
        self.client = get_chroma_client()
        self.collection = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def add(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        # Chroma rejects empty-dict metadata; fall back to a placeholder.
        clean = [m if m else {"_": "_"} for m in metadatas]
        self.collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=clean)

    def query(self, embedding: list[float], k: int = 5) -> list[Retrieved]:
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        out: list[Retrieved] = []
        if not res["ids"] or not res["ids"][0]:
            return out
        for i, doc_id in enumerate(res["ids"][0]):
            distance = res["distances"][0][i]
            score = 1.0 - distance  # cosine: smaller distance is better
            out.append(
                Retrieved(
                    id=doc_id,
                    text=res["documents"][0][i],
                    metadata=res["metadatas"][0][i] or {},
                    score=score,
                )
            )
        return out

    def get(self, ids: list[str]) -> list[Retrieved]:
        if not ids:
            return []
        res = self.collection.get(ids=ids, include=["documents", "metadatas"])
        out: list[Retrieved] = []
        for i, doc_id in enumerate(res["ids"]):
            out.append(
                Retrieved(
                    id=doc_id,
                    text=res["documents"][i],
                    metadata=res["metadatas"][i] or {},
                    score=0.0,
                )
            )
        return out

    def delete_collection(self) -> None:
        try:
            self.client.delete_collection(self.name)
        except Exception:
            pass
