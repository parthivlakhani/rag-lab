from __future__ import annotations

from ..base import BaseRAGPipeline, RAGResponse, RetrievedSource
from ..chunking import chunk_text
from ..prompts import SYSTEM_RAG, build_user_prompt
from ..providers import get_embedding_provider, get_llm_provider
from ..registry import register
from ..utils import to_source
from ..vector_store import VectorStore, collection_name


def _grade_doc(llm, question: str, doc_text: str) -> str:
    """Return one of: correct, incorrect, ambiguous."""
    sys = (
        "You grade the relevance of a passage to a question. "
        "Reply with exactly one word: correct, incorrect, or ambiguous."
    )
    prompt = f"Question: {question}\n\nPassage:\n{doc_text}\n\nGrade:"
    try:
        out = llm.complete(sys, prompt, max_tokens=8, temperature=0.0).strip().lower()
    except Exception:
        return "ambiguous"
    for label in ("correct", "incorrect", "ambiguous"):
        if label in out:
            return label
    return "ambiguous"


def _refine_query(llm, question: str) -> str:
    sys = "You rewrite a user question into a concise web search query (max 12 words)."
    try:
        return llm.complete(sys, question, max_tokens=40, temperature=0.0).strip()
    except Exception:
        return question


def _web_search(query: str, k: int = 5) -> list[RetrievedSource]:
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=k))
    except Exception:
        return []
    out: list[RetrievedSource] = []
    for i, r in enumerate(results):
        text = (r.get("body") or r.get("snippet") or r.get("title") or "").strip()
        if not text:
            continue
        out.append(
            RetrievedSource(
                id=f"web:{i}",
                text=text,
                metadata={"source": r.get("href", "web"), "type": "web"},
                score=1.0 / (i + 1),
            )
        )
    return out


@register
class CRAGPipeline(BaseRAGPipeline):
    type_id = "crag"
    display_name = "Corrective RAG (CRAG)"
    description = (
        "Retrieves, then has the LLM grade each chunk as correct/incorrect/ambiguous. "
        "If everything is incorrect, falls back to web search (DuckDuckGo). "
        "If ambiguous, blends retrieved + web context."
    )
    requires_embeddings = True

    default_config = {
        "chunk_size": {"label": "Chunk size (tokens)", "type": "int", "default": 500},
        "chunk_overlap": {"label": "Chunk overlap (tokens)", "type": "int", "default": 50},
        "top_k": {"label": "Top K", "type": "int", "default": 5},
        "web_k": {"label": "Web results on fallback", "type": "int", "default": 5},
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
        embs = embedder.embed([c.text for c in chunks])
        store.add(
            ids=[c.id for c in chunks],
            texts=[c.text for c in chunks],
            embeddings=embs,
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
        top_k = int(self.config["top_k"])
        web_k = int(self.config["web_k"])

        q_emb = embedder.embed([question])[0]
        retrieved = self._store().query(q_emb, k=top_k)

        grades = []
        good = []
        ambiguous = []
        for r in retrieved:
            g = _grade_doc(llm, question, r.text)
            grades.append({"id": r.id, "grade": g})
            if g == "correct":
                good.append(r)
            elif g == "ambiguous":
                ambiguous.append(r)

        trace: list[dict] = [
            {"step": "vector_search", "detail": f"retrieved {len(retrieved)} chunks"},
            {"step": "grade_relevance", "detail": grades},
        ]

        sources: list[RetrievedSource]
        if good:
            sources = [to_source(r) for r in good]
            trace.append({"step": "decision", "detail": "correct docs found, use them"})
        elif ambiguous:
            web = _web_search(_refine_query(llm, question), k=web_k)
            sources = [to_source(r) for r in ambiguous] + web
            trace.append({"step": "decision", "detail": "ambiguous, blending retrieval + web"})
            trace.append({"step": "web_search", "detail": f"{len(web)} web results"})
        else:
            refined = _refine_query(llm, question)
            web = _web_search(refined, k=web_k)
            sources = web
            trace.append({"step": "decision", "detail": "no relevant docs, fallback to web"})
            trace.append({"step": "rewrite_query", "detail": refined})
            trace.append({"step": "web_search", "detail": f"{len(web)} web results"})

        answer = llm.complete(SYSTEM_RAG, build_user_prompt(question, sources))
        trace.append({"step": "generate", "detail": f"llm={self.pipeline.llm_model}"})
        return RAGResponse(answer=answer, sources=sources, trace=trace)

    def cleanup(self) -> None:
        self._store().delete_collection()
