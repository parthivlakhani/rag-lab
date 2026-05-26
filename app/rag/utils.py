from __future__ import annotations

from .base import RetrievedSource
from .vector_store import Retrieved


def to_source(r: Retrieved) -> RetrievedSource:
    return RetrievedSource(id=r.id, text=r.text, metadata=r.metadata, score=r.score)


def reciprocal_rank_fusion(
    rankings: list[list[Retrieved]], k: int = 60
) -> list[Retrieved]:
    """Reciprocal Rank Fusion across multiple ranked lists. Returns a fused, sorted list."""
    fused: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            entry = fused.setdefault(
                item.id,
                {"item": item, "score": 0.0},
            )
            entry["score"] += 1.0 / (k + rank + 1)
    fused_list = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
    out: list[Retrieved] = []
    for entry in fused_list:
        item: Retrieved = entry["item"]
        out.append(
            Retrieved(id=item.id, text=item.text, metadata=item.metadata, score=entry["score"])
        )
    return out
