from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..database import get_db
from ..models import ChatMessage, Pipeline, User
from ..rag.registry import get_pipeline_class
from ..schemas import ChatRequest

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _serialize_sources(sources) -> list:
    out = []
    for s in sources:
        d = asdict(s) if not isinstance(s, dict) else dict(s)
        # Ensure sets/non-jsonable types are coerced
        meta = d.get("metadata") or {}
        clean_meta = {}
        for k, v in meta.items():
            if isinstance(v, set):
                clean_meta[k] = sorted(v)
            else:
                clean_meta[k] = v
        d["metadata"] = clean_meta
        out.append(d)
    return out


@router.post("/{pipeline_id}")
def chat(
    pipeline_id: int,
    payload: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = db.query(Pipeline).filter(Pipeline.id == pipeline_id, Pipeline.user_id == user.id).first()
    if not p:
        raise HTTPException(404, "Pipeline not found")
    if p.status != "ready":
        raise HTTPException(400, f"Pipeline not ready (status={p.status})")

    cls = get_pipeline_class(p.pipeline_type)
    instance = cls(p, db)
    try:
        resp = instance.query(payload.question)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")

    sources = _serialize_sources(resp.sources)
    db.add(ChatMessage(pipeline_id=p.id, role="user", content=payload.question))
    db.add(
        ChatMessage(
            pipeline_id=p.id,
            role="assistant",
            content=resp.answer,
            sources=sources,
            trace=resp.trace,
        )
    )
    db.commit()
    return {
        "answer": resp.answer,
        "sources": sources,
        "trace": resp.trace,
    }


@router.get("/{pipeline_id}/history")
def chat_history(
    pipeline_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = db.query(Pipeline).filter(Pipeline.id == pipeline_id, Pipeline.user_id == user.id).first()
    if not p:
        raise HTTPException(404, "Pipeline not found")
    msgs = (
        db.query(ChatMessage)
        .filter(ChatMessage.pipeline_id == pipeline_id)
        .order_by(ChatMessage.id.asc())
        .all()
    )
    return [
        {
            "id": m.id,
            "role": m.role,
            "content": m.content,
            "sources": m.sources,
            "trace": m.trace,
            "created_at": m.created_at.isoformat(),
        }
        for m in msgs
    ]
