from __future__ import annotations

from .base import RetrievedSource


SYSTEM_RAG = (
    "You are a precise assistant that answers questions strictly from the provided context. "
    "If the context does not contain the answer, say you don't know. "
    "Cite sources by their numeric tag like [1], [2] when you use them."
)


def format_context(sources: list[RetrievedSource]) -> str:
    blocks = []
    for i, s in enumerate(sources, start=1):
        src = s.metadata.get("source", "doc")
        blocks.append(f"[{i}] (source={src})\n{s.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, sources: list[RetrievedSource]) -> str:
    if not sources:
        return f"Question: {question}\n\nContext: (no documents retrieved)\n\nAnswer:"
    return (
        "Use the context to answer the question.\n\n"
        f"Context:\n{format_context(sources)}\n\n"
        f"Question: {question}\n\nAnswer:"
    )
