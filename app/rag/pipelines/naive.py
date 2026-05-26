from __future__ import annotations

from ..base import BaseRAGPipeline, RAGResponse
from ..chunking import chunk_text
from ..prompts import SYSTEM_RAG, build_user_prompt
from ..providers import get_embedding_provider, get_llm_provider
from ..registry import register
from ..utils import to_source
from ..vector_store import VectorStore, collection_name


@register
class NaiveRAGPipeline(BaseRAGPipeline):
    type_id = "naive"
    display_name = "Naive RAG"
    description = (
        "Classic RAG: chunk the document, embed each chunk, store in a vector DB, "
        "retrieve top-k by cosine similarity, stuff into the prompt."
    )
    requires_embeddings = True

    default_config = {
        "chunk_size": {"label": "Chunk size (tokens)", "type": "int", "default": 500},
        "chunk_overlap": {"label": "Chunk overlap (tokens)", "type": "int", "default": 50},
        "top_k": {"label": "Top K", "type": "int", "default": 5},
    }

    def _store(self) -> VectorStore:
        return VectorStore(collection_name(self.pipeline.id))

    def index(self, full_text: str) -> None:
        store = self._store()
        store.delete_collection()
        store = self._store()

        chunks = chunk_text(
            full_text,
            chunk_size=int(self.config["chunk_size"]),
            chunk_overlap=int(self.config["chunk_overlap"]),
            source_name=self.pipeline.source_label,
        )
        if not chunks:
            return

        embedder = get_embedding_provider(
            self.pipeline.embedding_provider,
            self.pipeline.embedding_model,
            self.db,
            self.pipeline.user_id,
        )
        embeddings = embedder.embed([c.text for c in chunks])
        store.add(
            ids=[c.id for c in chunks],
            texts=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[c.metadata for c in chunks],
        )

    def query(self, question: str) -> RAGResponse:
        embedder = get_embedding_provider(
            self.pipeline.embedding_provider,
            self.pipeline.embedding_model,
            self.db,
            self.pipeline.user_id,
        )
        llm = get_llm_provider(
            self.pipeline.llm_provider,
            self.pipeline.llm_model,
            self.db,
            self.pipeline.user_id,
        )

        store = self._store()
        q_emb = embedder.embed([question])[0]
        retrieved = store.query(q_emb, k=int(self.config["top_k"]))
        sources = [to_source(r) for r in retrieved]

        answer = llm.complete(SYSTEM_RAG, build_user_prompt(question, sources))
        trace = [
            {"step": "embed_query", "detail": f"embedding model={self.pipeline.embedding_model}"},
            {"step": "vector_search", "detail": f"retrieved {len(sources)} chunks"},
            {"step": "generate", "detail": f"llm={self.pipeline.llm_model}"},
        ]
        return RAGResponse(answer=answer, sources=sources, trace=trace)

    def cleanup(self) -> None:
        self._store().delete_collection()
