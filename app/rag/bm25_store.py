from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from ..config import get_settings
from .vector_store import Retrieved


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class BM25Doc:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BM25Store:
    """A simple persistent BM25 index. Persists as a single pickle file per pipeline."""

    def __init__(self, pipeline_id: int, suffix: str = ""):
        settings = get_settings()
        base = settings.chroma_path / "bm25"
        base.mkdir(parents=True, exist_ok=True)
        name = f"pipeline_{pipeline_id}"
        if suffix:
            name = f"{name}_{suffix}"
        self.path: Path = base / f"{name}.pkl"
        self.docs: list[BM25Doc] = []
        self._tokenized: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            with self.path.open("rb") as f:
                data = pickle.load(f)
            self.docs = data["docs"]
            self._tokenized = data["tokenized"]
            if self._tokenized:
                self._bm25 = BM25Okapi(self._tokenized)

    def _save(self) -> None:
        with self.path.open("wb") as f:
            pickle.dump({"docs": self.docs, "tokenized": self._tokenized}, f)

    def add(self, ids: list[str], texts: list[str], metadatas: list[dict[str, Any]]) -> None:
        for i, t, m in zip(ids, texts, metadatas):
            self.docs.append(BM25Doc(id=i, text=t, metadata=m or {}))
            self._tokenized.append(tokenize(t))
        if self._tokenized:
            self._bm25 = BM25Okapi(self._tokenized)
        self._save()

    def query(self, query: str, k: int = 5) -> list[Retrieved]:
        if not self._bm25 or not self.docs:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        out: list[Retrieved] = []
        for i in idxs:
            if scores[i] <= 0:
                continue
            d = self.docs[i]
            out.append(Retrieved(id=d.id, text=d.text, metadata=d.metadata, score=float(scores[i])))
        return out

    def all(self) -> list[BM25Doc]:
        return list(self.docs)

    def delete(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self.docs = []
        self._tokenized = []
        self._bm25 = None
