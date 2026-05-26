from __future__ import annotations

import os

# Must be set before chromadb is imported anywhere.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .database import init_db
from .rag.registry import load_all
from .routers import api_keys, auth, chat, data_sources, pages, pipelines


def create_app() -> FastAPI:
    app = FastAPI(title="RAG Lab", description="A learning playground for RAG pipelines.")

    init_db()
    load_all()

    static_dir = Path(__file__).resolve().parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    app.include_router(pages.router)
    app.include_router(auth.router)
    app.include_router(api_keys.router)
    app.include_router(data_sources.router)
    app.include_router(pipelines.router)
    app.include_router(chat.router)
    return app


app = create_app()
