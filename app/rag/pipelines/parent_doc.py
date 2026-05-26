from __future__ import annotations

from ..base import BaseRAGPipeline, RAGResponse, RetrievedSource
from ..chunking import chunk_with_parents
from ..prompts import SYSTEM_RAG, build_user_prompt
from ..providers import get_embedding_provider, get_llm_provider
from ..registry import register
from ..vector_store import VectorStore, collection_name


@register
class ParentDocumentRAGPipeline(BaseRAGPipeline):
    type_id = "parent"
    display_name = "Parent-Document RAG"
    description = (
        "Indexes small child chunks for precise retrieval but returns their larger parent "
        "chunks for richer context. Reduces fragmentation issues from over-aggressive chunking."
    )
    requires_embeddings = True

    default_config = {
        "parent_size": {"label": "Parent chunk size (tokens)", "type": "int", "default": 1500},
        "child_size": {"label": "Child chunk size (tokens)", "type": "int", "default": 250},
        "child_overlap": {"label": "Child overlap (tokens)", "type": "int", "default": 30},
        "top_k": {"label": "Top K parents", "type": "int", "default": 4},
        "child_k": {"label": "Children to retrieve", "type": "int", "default": 10},
    }

    def _children_store(self) -> VectorStore:
        return VectorStore(collection_name(self.pipeline.id, "children"))

    def _parents_store(self) -> VectorStore:
        return VectorStore(collection_name(self.pipeline.id, "parents"))

    def index(self, full_text: str) -> None:
        child = self._children_store()
        child.delete_collection()
        parent = self._parents_store()
        parent.delete_collection()
        child = self._children_store()
        parent = self._parents_store()

        parents, children = chunk_with_parents(
            full_text,
            parent_size=int(self.config["parent_size"]),
            child_size=int(self.config["child_size"]),
            child_overlap=int(self.config["child_overlap"]),
            source_name=self.pipeline.source_label,
        )
        if not children:
            return

        embedder = get_embedding_provider(
            self.pipeline.embedding_provider,
            self.pipeline.embedding_model,
            self.db,
            self.pipeline.user_id,
        )
        # Embed children for retrieval
        child_embs = embedder.embed([c.text for c in children])
        child.add(
            ids=[c.id for c in children],
            texts=[c.text for c in children],
            embeddings=child_embs,
            metadatas=[c.metadata for c in children],
        )
        # Store parents too (no need to embed for queries; but Chroma needs embeddings to add).
        # We'll reuse a tiny dummy embedding by embedding parents as well so the parent store works.
        parent_embs = embedder.embed([p.text for p in parents])
        parent.add(
            ids=[p.id for p in parents],
            texts=[p.text for p in parents],
            embeddings=parent_embs,
            metadatas=[p.metadata for p in parents],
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

        q_emb = embedder.embed([question])[0]
        children_hits = self._children_store().query(q_emb, k=int(self.config["child_k"]))

        # Aggregate parent ids preserving best child score
        parent_score: dict[str, float] = {}
        for h in children_hits:
            pid = h.metadata.get("parent_id")
            if not pid:
                continue
            parent_score[pid] = max(parent_score.get(pid, -1e9), h.score)

        ordered_parent_ids = sorted(parent_score, key=lambda x: parent_score[x], reverse=True)[
            : int(self.config["top_k"])
        ]
        parents = self._parents_store().get(ordered_parent_ids)
        # preserve order
        order = {pid: i for i, pid in enumerate(ordered_parent_ids)}
        parents.sort(key=lambda r: order.get(r.id, 999))

        sources = [
            RetrievedSource(
                id=p.id,
                text=p.text,
                metadata=p.metadata,
                score=parent_score.get(p.id, 0.0),
            )
            for p in parents
        ]

        answer = llm.complete(SYSTEM_RAG, build_user_prompt(question, sources))
        trace = [
            {"step": "child_search", "detail": f"retrieved {len(children_hits)} child chunks"},
            {"step": "parent_lookup", "detail": f"resolved -> {len(sources)} parent chunks"},
            {"step": "generate", "detail": f"llm={self.pipeline.llm_model}"},
        ]
        return RAGResponse(answer=answer, sources=sources, trace=trace)

    def cleanup(self) -> None:
        self._children_store().delete_collection()
        self._parents_store().delete_collection()
