from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from ..models import Pipeline as PipelineModel


@dataclass
class RetrievedSource:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


@dataclass
class RAGResponse:
    answer: str
    sources: list[RetrievedSource] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)


class BaseRAGPipeline:
    """Each pipeline knows how to index documents and answer queries."""

    type_id: str = ""
    display_name: str = ""
    description: str = ""

    # If False, pipeline doesn't need an embedding provider (e.g. vectorless BM25).
    requires_embeddings: bool = True

    # Default config (used by UI to render form). Each value: {label, type, default}
    default_config: dict[str, Any] = {}

    def __init__(self, pipeline: PipelineModel, db: Session):
        self.pipeline = pipeline
        self.db = db
        self.config: dict[str, Any] = {**self.default_config_values(), **(pipeline.config or {})}

    @classmethod
    def default_config_values(cls) -> dict[str, Any]:
        return {k: v.get("default") for k, v in cls.default_config.items()}

    # --- Lifecycle ---
    def index(self, full_text: str) -> None:
        raise NotImplementedError

    def query(self, question: str) -> RAGResponse:
        raise NotImplementedError

    def cleanup(self) -> None:
        """Remove any persisted state for this pipeline."""
        pass
