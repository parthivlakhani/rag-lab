from __future__ import annotations

from ..models import Pipeline
from .loaders import load_text


def load_pipeline_documents(pipeline: Pipeline) -> list[tuple[str, str]]:
    """Load all files from all linked data sources.

    Returns list of (source_name, text) where source_name is ``DataSourceName/filename``.
    """
    documents: list[tuple[str, str]] = []
    for ds in pipeline.data_sources:
        for f in ds.files:
            try:
                text = load_text(f.file_path)
            except Exception:
                continue
            if not text.strip():
                continue
            source_name = f"{ds.name}/{f.filename}"
            documents.append((source_name, text))
    return documents


def combine_documents(documents: list[tuple[str, str]]) -> str:
    """Merge multiple documents into one indexable string."""
    parts: list[str] = []
    for name, text in documents:
        parts.append(f"=== {name} ===\n\n{text.strip()}")
    return "\n\n".join(parts)
