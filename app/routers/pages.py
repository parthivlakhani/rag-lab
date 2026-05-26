from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session, joinedload

from ..auth import get_current_user_optional
from ..crypto import decrypt_str, mask_key
from ..database import get_db
from ..models import ApiKey, ChatMessage, DataSource, Pipeline, User
from ..rag.providers import SUPPORTED_EMBEDDING_PROVIDERS, SUPPORTED_LLM_PROVIDERS
from ..rag.registry import all_pipeline_types

router = APIRouter()

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _require_user(user: User | None) -> User:
    if not user:
        raise HTTPException(status_code=303, detail="redirect", headers={"location": "/login"})
    return user


def _redirect_if_anon(user: User | None) -> RedirectResponse | None:
    if not user:
        return RedirectResponse(url="/login", status_code=303)
    return None


@router.get("/", response_class=HTMLResponse)
def index(request: Request, user: User | None = Depends(get_current_user_optional)):
    if user:
        return RedirectResponse(url="/dashboard", status_code=303)
    return RedirectResponse(url="/login", status_code=303)


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, error: str | None = None):
    return templates.TemplateResponse(
        "login.html", {"request": request, "error": error, "user": None}
    )


@router.get("/register", response_class=HTMLResponse)
def register_page(request: Request, error: str | None = None):
    return templates.TemplateResponse(
        "register.html", {"request": request, "error": error, "user": None}
    )


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    if r := _redirect_if_anon(user):
        return r
    ds_count = db.query(DataSource).filter(DataSource.user_id == user.id).count()
    p_count = db.query(Pipeline).filter(Pipeline.user_id == user.id).count()
    key_count = db.query(ApiKey).filter(ApiKey.user_id == user.id).count()
    pipelines = (
        db.query(Pipeline)
        .options(joinedload(Pipeline.data_sources))
        .filter(Pipeline.user_id == user.id)
        .order_by(Pipeline.id.desc())
        .limit(5)
        .all()
    )
    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "user": user,
            "ds_count": ds_count,
            "pipeline_count": p_count,
            "key_count": key_count,
            "pipelines": pipelines,
        },
    )


@router.get("/data-sources", response_class=HTMLResponse)
def data_sources_page(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    if r := _redirect_if_anon(user):
        return r
    items = (
        db.query(DataSource)
        .options(joinedload(DataSource.files))
        .filter(DataSource.user_id == user.id)
        .order_by(DataSource.id.desc())
        .all()
    )
    return templates.TemplateResponse(
        "data_sources.html", {"request": request, "user": user, "items": items}
    )


@router.get("/pipelines", response_class=HTMLResponse)
def pipelines_page(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    if r := _redirect_if_anon(user):
        return r
    items = (
        db.query(Pipeline)
        .options(joinedload(Pipeline.data_sources))
        .filter(Pipeline.user_id == user.id)
        .order_by(Pipeline.id.desc())
        .all()
    )
    return templates.TemplateResponse(
        "pipelines.html", {"request": request, "user": user, "items": items}
    )


@router.get("/pipelines/new", response_class=HTMLResponse)
def new_pipeline_page(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    if r := _redirect_if_anon(user):
        return r
    sources = (
        db.query(DataSource)
        .options(joinedload(DataSource.files))
        .filter(DataSource.user_id == user.id)
        .order_by(DataSource.id.desc())
        .all()
    )
    return templates.TemplateResponse(
        "pipeline_new.html",
        {
            "request": request,
            "user": user,
            "sources": sources,
            "pipeline_types": all_pipeline_types(),
            "llm_providers": SUPPORTED_LLM_PROVIDERS,
            "embedding_providers": SUPPORTED_EMBEDDING_PROVIDERS,
        },
    )


@router.get("/pipelines/{pipeline_id}", response_class=HTMLResponse)
def pipeline_detail_page(
    pipeline_id: int,
    request: Request,
    user: User | None = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    if r := _redirect_if_anon(user):
        return r
    p = (
        db.query(Pipeline)
        .options(joinedload(Pipeline.data_sources).joinedload(DataSource.files))
        .filter(Pipeline.id == pipeline_id, Pipeline.user_id == user.id)
        .first()
    )
    if not p:
        return RedirectResponse(url="/pipelines", status_code=303)
    msgs = (
        db.query(ChatMessage)
        .filter(ChatMessage.pipeline_id == pipeline_id)
        .order_by(ChatMessage.id.asc())
        .all()
    )
    type_meta = next((t for t in all_pipeline_types() if t["type_id"] == p.pipeline_type), None)
    return templates.TemplateResponse(
        "pipeline_detail.html",
        {
            "request": request,
            "user": user,
            "pipeline": p,
            "messages": msgs,
            "type_meta": type_meta,
        },
    )


@router.get("/settings", response_class=HTMLResponse)
def settings_page(
    request: Request,
    user: User | None = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    if r := _redirect_if_anon(user):
        return r
    keys = db.query(ApiKey).filter(ApiKey.user_id == user.id).order_by(ApiKey.id.desc()).all()
    decorated = [
        {
            "id": k.id,
            "provider": k.provider,
            "label": k.label,
            "masked_key": mask_key(decrypt_str(k.encrypted_key)),
            "created_at": k.created_at,
        }
        for k in keys
    ]
    return templates.TemplateResponse(
        "settings.html", {"request": request, "user": user, "keys": decorated}
    )
