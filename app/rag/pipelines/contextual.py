from __future__ import annotations

from ..base import BaseRAGPipeline, RAGResponse
from ..bm25_store import BM25Store
from ..chunking import Chunk, chunk_text
from ..prompts import SYSTEM_RAG, build_user_prompt
from ..providers import get_embedding_provider, get_llm_provider
from ..registry import register
from ..utils import reciprocal_rank_fusion, to_source
from ..vector_store import VectorStore, collection_name


CONTEXTUALIZE_SYSTEM = (
    "You generate a short situating context (1-2 sentences) that explains where a chunk "
    "fits within a larger document, so search systems can retrieve it more accurately. "
    "Output ONLY the context, no preamble."
)


def _contextualize(llm, full_doc: str, chunk_text_str: str) -> str:
    prompt = (
        f"<document>\n{full_doc[:8000]}\n</document>\n\n"
        f"<chunk>\n{chunk_text_str}\n</chunk>\n\n"
        "Provide the situating context for the chunk."
    )
    try:
        return llm.complete(CONTEXTUALIZE_SYSTEM, prompt, max_tokens=120, temperature=0.0).strip()
    except Exception:
        return ""


@register
class ContextualRAGPipeline(BaseRAGPipeline):
    type_id = "contextual"
    display_name = "Contextual RAG"
    description = (
        "Anthropic-style: before indexing, the LLM prepends a short situating context "
        "to each chunk explaining its role in the document. Both vector and BM25 indexes "
        "use the contextualized text. Improves retrieval on ambiguous chunks."
    )
    requires_embeddings = True

    default_config = {
        "chunk_size": {"label": "Chunk size (tokens)", "type": "int", "default": 400},
        "chunk_overlap": {"label": "Chunk overlap (tokens)", "type": "int", "default": 40},
        "top_k": {"label": "Final Top K", "type": "int", "default": 5},
        "candidate_k": {"label": "Candidates per retriever", "type": "int", "default": 10},
        "max_chunks_to_contextualize": {
            "label": "Max chunks to contextualize (0 = all)",
            "type": "int",
            "default": 0,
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

        llm = get_llm_provider(
            self.pipeline.llm_provider,
            self.pipeline.llm_model,
            self.db,
            self.pipeline.user_id,
        )
        embedder = get_embedding_provider(
            self.pipeline.embedding_provider,
            self.pipeline.embedding_model,
            self.db,
            self.pipeline.user_id,
        )

        max_n = int(self.config["max_chunks_to_contextualize"])
        contextualized: list[Chunk] = []
        for i, ch in enumerate(chunks):
            if max_n and i >= max_n:
                contextualized.append(ch)
                continue
            ctx = _contextualize(llm, full_text, ch.text)
            new_text = f"{ctx}\n\n{ch.text}" if ctx else ch.text
            contextualized.append(
                Chunk(id=ch.id, text=new_text, metadata={**ch.metadata, "context": ctx})
            )

        embs = embedder.embed([c.text for c in contextualized])
        v.add(
            ids=[c.id for c in contextualized],
            texts=[c.text for c in contextualized],
            embeddings=embs,
            metadatas=[c.metadata for c in contextualized],
        )
        b.add(
            ids=[c.id for c in contextualized],
            texts=[c.text for c in contextualized],
            metadatas=[c.metadata for c in contextualized],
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
            {"step": "contextualize_at_index", "detail": "chunks were prepended with LLM-generated context"},
            {"step": "vector_search", "detail": f"{len(v_hits)} candidates"},
            {"step": "bm25_search", "detail": f"{len(b_hits)} candidates"},
            {"step": "rrf_fusion", "detail": f"-> top {len(sources)}"},
            {"step": "generate", "detail": f"llm={self.pipeline.llm_model}"},
        ]
        return RAGResponse(answer=answer, sources=sources, trace=trace)

    def cleanup(self) -> None:
        self._vstore().delete_collection()
        self._bstore().delete()
