from __future__ import annotations

import threading

from fastapi import APIRouter, BackgroundTasks, Depends, Form, HTTPException
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session, joinedload

from ..auth import get_current_user
from ..database import SessionLocal, get_db
from ..models import DataSource, Pipeline, User
from ..rag.documents import combine_documents, load_pipeline_documents
from ..rag.registry import get_pipeline_class

router = APIRouter(prefix="/api/pipelines", tags=["pipelines"])

_INDEX_LOCK = threading.Lock()


def _index_pipeline(pipeline_id: int) -> None:
    """Run inside a background thread with its own DB session."""
    db: Session = SessionLocal()
    try:
        p = (
            db.query(Pipeline)
            .options(
                joinedload(Pipeline.data_sources).joinedload(DataSource.files),
            )
            .filter(Pipeline.id == pipeline_id)
            .first()
        )
        if not p:
            return
        p.status = "indexing"
        p.error_message = None
        db.commit()
        try:
            documents = load_pipeline_documents(p)
            if not documents:
                raise ValueError("No files found in the selected data sources")

            full_text = combine_documents(documents)
            cls = get_pipeline_class(p.pipeline_type)
            instance = cls(p, db)
            with _INDEX_LOCK:
                instance.index(full_text)
            p.status = "ready"
            p.error_message = None
        except Exception as e:
            p.status = "error"
            p.error_message = f"{type(e).__name__}: {e}"
        db.commit()
    finally:
        db.close()


@router.post("")
def create_pipeline(
    background_tasks: BackgroundTasks,
    name: str = Form(...),
    pipeline_type: str = Form(...),
    data_source_ids: list[int] = Form(...),
    llm_provider: str = Form(...),
    llm_model: str = Form(...),
    embedding_provider: str = Form(""),
    embedding_model: str = Form(""),
    chunk_size: int = Form(0),
    chunk_overlap: int = Form(0),
    top_k: int = Form(0),
    candidate_k: int = Form(0),
    parent_size: int = Form(0),
    child_size: int = Form(0),
    child_overlap: int = Form(0),
    child_k: int = Form(0),
    web_k: int = Form(0),
    max_chunks_to_contextualize: int = Form(0),
    reranker: str = Form(""),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not data_source_ids:
        raise HTTPException(400, "Select at least one data source")

    cls = get_pipeline_class(pipeline_type)
    sources = (
        db.query(DataSource)
        .options(joinedload(DataSource.files))
        .filter(DataSource.id.in_(data_source_ids), DataSource.user_id == user.id)
        .all()
    )
    if len(sources) != len(set(data_source_ids)):
        raise HTTPException(404, "One or more data sources not found")

    empty = [ds.name for ds in sources if not ds.files]
    if empty:
        raise HTTPException(
            400,
            f"Data source(s) have no files: {', '.join(empty)}. Upload files first.",
        )

    raw = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "parent_size": parent_size,
        "child_size": child_size,
        "child_overlap": child_overlap,
        "child_k": child_k,
        "web_k": web_k,
        "max_chunks_to_contextualize": max_chunks_to_contextualize,
        "reranker": reranker,
    }
    config: dict = {}
    for key, default in cls.default_config_values().items():
        provided = raw.get(key)
        if provided is None:
            config[key] = default
            continue
        if isinstance(default, int):
            config[key] = provided if provided else default
        else:
            value = (provided or "").strip() if isinstance(provided, str) else provided
            config[key] = value or default

    if not cls.requires_embeddings:
        emb_provider = embedding_provider or "none"
        emb_model = embedding_model or "none"
    else:
        if not embedding_provider or not embedding_model:
            raise HTTPException(400, f"Pipeline '{pipeline_type}' requires embeddings")
        emb_provider = embedding_provider
        emb_model = embedding_model

    ds_label = " + ".join(ds.name for ds in sources)
    p = Pipeline(
        user_id=user.id,
        name=name.strip() or f"{cls.display_name} on {ds_label}",
        pipeline_type=pipeline_type,
        llm_provider=llm_provider,
        llm_model=llm_model,
        embedding_provider=emb_provider,
        embedding_model=emb_model,
        config=config,
        status="pending",
    )
    p.data_sources = sources
    db.add(p)
    db.commit()
    db.refresh(p)

    background_tasks.add_task(_index_pipeline, p.id)
    return RedirectResponse(url=f"/pipelines/{p.id}", status_code=303)


@router.post("/{pipeline_id}/reindex")
def reindex_pipeline(
    pipeline_id: int,
    background_tasks: BackgroundTasks,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = db.query(Pipeline).filter(Pipeline.id == pipeline_id, Pipeline.user_id == user.id).first()
    if not p:
        raise HTTPException(404, "Pipeline not found")
    p.status = "pending"
    p.error_message = None
    db.commit()
    background_tasks.add_task(_index_pipeline, p.id)
    return RedirectResponse(url=f"/pipelines/{pipeline_id}", status_code=303)


@router.post("/{pipeline_id}/delete")
def delete_pipeline(
    pipeline_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    p = db.query(Pipeline).filter(Pipeline.id == pipeline_id, Pipeline.user_id == user.id).first()
    if not p:
        raise HTTPException(404, "Pipeline not found")
    try:
        cls = get_pipeline_class(p.pipeline_type)
        cls(p, db).cleanup()
    except Exception:
        pass
    db.delete(p)
    db.commit()
    return RedirectResponse(url="/pipelines", status_code=303)
