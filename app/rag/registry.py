from __future__ import annotations

from typing import Type

from .base import BaseRAGPipeline


_REGISTRY: dict[str, Type[BaseRAGPipeline]] = {}


def register(cls: Type[BaseRAGPipeline]) -> Type[BaseRAGPipeline]:
    if not cls.type_id:
        raise ValueError(f"{cls.__name__} must set type_id")
    _REGISTRY[cls.type_id] = cls
    return cls


def get_pipeline_class(type_id: str) -> Type[BaseRAGPipeline]:
    if type_id not in _REGISTRY:
        raise KeyError(f"Unknown pipeline type: {type_id}")
    return _REGISTRY[type_id]


def all_pipeline_types() -> list[dict]:
    return [
        {
            "type_id": cls.type_id,
            "display_name": cls.display_name,
            "description": cls.description,
            "requires_embeddings": cls.requires_embeddings,
            "default_config": cls.default_config,
        }
        for cls in _REGISTRY.values()
    ]


def load_all() -> None:
    """Import all pipeline modules so they self-register."""
    from .pipelines import (  # noqa: F401
        naive,
        vectorless,
        hybrid,
        rerank,
        crag,
        contextual,
        parent_doc,
    )
