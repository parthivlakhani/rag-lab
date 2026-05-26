from __future__ import annotations

from ..base import BaseRAGPipeline, RAGResponse
from ..bm25_store import BM25Store
from ..chunking import chunk_text
from ..prompts import SYSTEM_RAG, build_user_prompt
from ..providers import get_embedding_provider, get_llm_provider
from ..registry import register
from ..utils import reciprocal_rank_fusion, to_source
from ..vector_store import VectorStore, collection_name


@register
class HybridRAGPipeline(BaseRAGPipeline):
    type_id = "hybrid"
    display_name = "Hybrid RAG (Vector + BM25)"
    description = (
        "Combines dense vector similarity with sparse BM25 retrieval, then fuses "
        "results with Reciprocal Rank Fusion (RRF) for the best of both worlds."
    )
    requires_embeddings = True

    default_config = {
        "chunk_size": {"label": "Chunk size (tokens)", "type": "int", "default": 500},
        "chunk_overlap": {"label": "Chunk overlap (tokens)", "type": "int", "default": 50},
        "top_k": {"label": "Final Top K", "type": "int", "default": 5},
        "candidate_k": {"label": "Candidate K per retriever", "type": "int", "default": 10},
    }

    def _vstore(self) -> VectorStore:
        return VectorStore(collection_name(self.pipeline.id))

    def _bstore(self) -> BM25Store:
        return BM25Store(self.pipeline.id)

    def index(self, full_text: str) -> None:
        v = self._vstore()
        v.delete_collection()
        b = self._bstore()
        b.delete()
        v = self._vstore()
        b = self._bstore()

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
        embs = embedder.embed([c.text for c in chunks])
        v.add(
            ids=[c.id for c in chunks],
            texts=[c.text for c in chunks],
            embeddings=embs,
            metadatas=[c.metadata for c in chunks],
        )
        b.add(
            ids=[c.id for c in chunks],
            texts=[c.text for c in chunks],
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

        cand_k = int(self.config["candidate_k"])
        top_k = int(self.config["top_k"])

        q_emb = embedder.embed([question])[0]
        v_hits = self._vstore().query(q_emb, k=cand_k)
        b_hits = self._bstore().query(question, k=cand_k)

        fused = reciprocal_rank_fusion([v_hits, b_hits])[:top_k]
        sources = [to_source(r) for r in fused]

        answer = llm.complete(SYSTEM_RAG, build_user_prompt(question, sources))
        trace = [
            {"step": "vector_search", "detail": f"{len(v_hits)} candidates"},
            {"step": "bm25_search", "detail": f"{len(b_hits)} candidates"},
            {"step": "rrf_fusion", "detail": f"fused -> {len(sources)} final"},
            {"step": "generate", "detail": f"llm={self.pipeline.llm_model}"},
        ]
        return RAGResponse(answer=answer, sources=sources, trace=trace)

    def cleanup(self) -> None:
        self._vstore().delete_collection()
        self._bstore().delete()
