from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import tiktoken


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


_ENC = None


def _enc():
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("cl100k_base")
    return _ENC


def token_len(text: str) -> int:
    return len(_enc().encode(text))


def split_by_tokens(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """Split text by tokens with overlap."""
    enc = _enc()
    tokens = enc.encode(text)
    if not tokens:
        return []
    chunks: list[str] = []
    start = 0
    step = max(chunk_size - chunk_overlap, 1)
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(enc.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start += step
    return chunks


def chunk_text(
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    source_name: str = "document",
    parent_size: Optional[int] = None,
) -> list[Chunk]:
    """Chunk text into Chunk objects.

    If parent_size is provided, also returns parent chunks via metadata link.
    """
    pieces = split_by_tokens(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        Chunk(
            id=f"{source_name}:{i}",
            text=p,
            metadata={"source": source_name, "chunk_index": i},
        )
        for i, p in enumerate(pieces)
    ]


def chunk_with_parents(
    text: str,
    *,
    parent_size: int = 2000,
    parent_overlap: int = 100,
    child_size: int = 300,
    child_overlap: int = 30,
    source_name: str = "document",
) -> tuple[list[Chunk], list[Chunk]]:
    """Return (parents, children). Each child has metadata['parent_id'] pointing to parent."""
    parent_pieces = split_by_tokens(text, chunk_size=parent_size, chunk_overlap=parent_overlap)
    parents: list[Chunk] = []
    children: list[Chunk] = []
    for pi, ptext in enumerate(parent_pieces):
        parent_id = f"{source_name}:p{pi}"
        parents.append(
            Chunk(id=parent_id, text=ptext, metadata={"source": source_name, "parent_index": pi})
        )
        sub_pieces = split_by_tokens(ptext, chunk_size=child_size, chunk_overlap=child_overlap)
        for ci, ctext in enumerate(sub_pieces):
            children.append(
                Chunk(
                    id=f"{source_name}:p{pi}:c{ci}",
                    text=ctext,
                    metadata={
                        "source": source_name,
                        "parent_id": parent_id,
                        "parent_index": pi,
                        "child_index": ci,
                    },
                )
            )
    return parents, children
