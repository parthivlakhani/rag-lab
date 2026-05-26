from __future__ import annotations

from ..base import BaseRAGPipeline, RAGResponse
from ..bm25_store import BM25Store
from ..chunking import chunk_text
from ..prompts import SYSTEM_RAG, build_user_prompt
from ..providers import get_embedding_provider, get_llm_provider
from ..registry import register
from ..utils import reciprocal_rank_fusion, to_source
from ..vector_store import Retrieved, VectorStore, collection_name


_CROSS_ENCODER = None


def _get_cross_encoder(model_name: str):
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        from sentence_transformers import CrossEncoder

        _CROSS_ENCODER = CrossEncoder(model_name)
    return _CROSS_ENCODER


def _llm_rerank(llm, query: str, docs: list[Retrieved]) -> list[Retrieved]:
    """Fallback reranker: ask the LLM to score each doc 0-10."""
    scored: list[Retrieved] = []
    for d in docs:
        prompt = (
            f"Question: {query}\n\nPassage:\n{d.text}\n\n"
            "On a scale of 0 to 10, how relevant is the passage to the question? "
            "Respond with only the integer."
        )
        try:
            raw = llm.complete(
                "You score passage relevance. Output only an integer 0-10.",
                prompt,
                max_tokens=10,
                temperature=0.0,
            )
            score = float("".join(ch for ch in raw if ch.isdigit() or ch == ".") or 0)
        except Exception:
            score = d.score
        scored.append(Retrieved(id=d.id, text=d.text, metadata=d.metadata, score=score))
    scored.sort(key=lambda x: x.score, reverse=True)
    return scored


@register
class RerankRAGPipeline(BaseRAGPipeline):
    type_id = "rerank"
    display_name = "Rerank RAG"
    description = (
        "Hybrid retrieval (vector + BM25) followed by a cross-encoder reranker that "
        "scores each candidate against the query. Falls back to LLM-as-reranker."
    )
    requires_embeddings = True

    default_config = {
        "chunk_size": {"label": "Chunk size (tokens)", "type": "int", "default": 500},
        "chunk_overlap": {"label": "Chunk overlap (tokens)", "type": "int", "default": 50},
        "candidate_k": {"label": "Candidates before rerank", "type": "int", "default": 20},
        "top_k": {"label": "Top K after rerank", "type": "int", "default": 5},
        "reranker": {
            "label": "Reranker (cross-encoder model or 'llm')",
            "type": "str",
            "default": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        },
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
        fused = reciprocal_rank_fusion([v_hits, b_hits])[:cand_k]

        reranker = str(self.config["reranker"]).strip()
        rerank_step = "cross_encoder"
        if reranker.lower() == "llm":
            ranked = _llm_rerank(llm, question, fused)
            rerank_step = "llm_rerank"
        else:
            try:
                ce = _get_cross_encoder(reranker)
                pairs = [(question, d.text) for d in fused]
                scores = ce.predict(pairs)
                ranked = sorted(
                    [
                        Retrieved(id=d.id, text=d.text, metadata=d.metadata, score=float(s))
                        for d, s in zip(fused, scores)
                    ],
                    key=lambda x: x.score,
                    reverse=True,
                )
            except Exception as e:
                ranked = _llm_rerank(llm, question, fused)
                rerank_step = f"llm_rerank (cross-encoder failed: {e})"

        ranked = ranked[:top_k]
        sources = [to_source(r) for r in ranked]

        answer = llm.complete(SYSTEM_RAG, build_user_prompt(question, sources))
        trace = [
            {"step": "hybrid_retrieve", "detail": f"{len(fused)} candidates after RRF"},
            {"step": rerank_step, "detail": f"reranked -> top {len(sources)}"},
            {"step": "generate", "detail": f"llm={self.pipeline.llm_model}"},
        ]
        return RAGResponse(answer=answer, sources=sources, trace=trace)

    def cleanup(self) -> None:
        self._vstore().delete_collection()
        self._bstore().delete()
