from __future__ import annotations

from ..base import BaseRAGPipeline, RAGResponse
from ..bm25_store import BM25Store
from ..chunking import chunk_text
from ..prompts import SYSTEM_RAG, build_user_prompt
from ..providers import get_llm_provider
from ..registry import register
from ..utils import to_source


@register
class VectorlessRAGPipeline(BaseRAGPipeline):
    type_id = "vectorless"
    display_name = "Vectorless RAG (BM25)"
    description = (
        "No embeddings, no vector DB. Pure BM25 (sparse keyword) retrieval over chunks. "
        "Great baseline; surprisingly strong on keyword-heavy domains."
    )
    requires_embeddings = False

    default_config = {
        "chunk_size": {"label": "Chunk size (tokens)", "type": "int", "default": 500},
        "chunk_overlap": {"label": "Chunk overlap (tokens)", "type": "int", "default": 50},
        "top_k": {"label": "Top K", "type": "int", "default": 5},
    }

    def _store(self) -> BM25Store:
        return BM25Store(self.pipeline.id)

    def index(self, full_text: str) -> None:
        store = self._store()
        store.delete()
        store = self._store()

        chunks = chunk_text(
            full_text,
            chunk_size=int(self.config["chunk_size"]),
            chunk_overlap=int(self.config["chunk_overlap"]),
            source_name=self.pipeline.source_label,
        )
        if not chunks:
            return

        store.add(
            ids=[c.id for c in chunks],
            texts=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )

    def query(self, question: str) -> RAGResponse:
        llm = get_llm_provider(
            self.pipeline.llm_provider,
            self.pipeline.llm_model,
            self.db,
            self.pipeline.user_id,
        )
        store = self._store()
        retrieved = store.query(question, k=int(self.config["top_k"]))
        sources = [to_source(r) for r in retrieved]

        answer = llm.complete(SYSTEM_RAG, build_user_prompt(question, sources))
        trace = [
            {"step": "tokenize_query", "detail": "lowercase + alphanumeric tokens"},
            {"step": "bm25_search", "detail": f"retrieved {len(sources)} chunks"},
            {"step": "generate", "detail": f"llm={self.pipeline.llm_model}"},
        ]
        return RAGResponse(answer=answer, sources=sources, trace=trace)

    def cleanup(self) -> None:
        self._store().delete()
