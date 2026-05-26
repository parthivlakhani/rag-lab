from __future__ import annotations

import shutil
from pathlib import Path
from typing import Union
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session, joinedload

from ..auth import get_current_user
from ..config import get_settings
from ..database import get_db
from ..models import DataSource, DataSourceFile, User
from ..rag.loaders import is_supported

router = APIRouter(prefix="/api/data-sources", tags=["data-sources"])


def _normalize_uploads(files: Union[UploadFile, list[UploadFile], None]) -> list[UploadFile]:
    """FastAPI may receive a single UploadFile when only one file is chosen."""
    if files is None:
        return []
    if isinstance(files, UploadFile):
        return [files]
    return list(files)


def _save_upload(user_id: int, upload: UploadFile) -> tuple[Path, str, str, int]:
    if not upload.filename or not is_supported(upload.filename):
        raise HTTPException(
            400, f"Unsupported file: {upload.filename or 'unknown'}. Allowed: pdf, docx, txt, md, html, csv"
        )
    settings = get_settings()
    user_dir = settings.storage_path / f"user_{user_id}" / "files"
    user_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(upload.filename).suffix.lower()
    unique_name = f"{uuid4().hex}{suffix}"
    dest = user_dir / unique_name
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest, upload.filename, suffix.lstrip("."), dest.stat().st_size


@router.post("")
def create_data_source(
    name: str = Form(...),
    files: Union[UploadFile, list[UploadFile]] = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    uploads = _normalize_uploads(files)
    if not uploads:
        raise HTTPException(400, "Select at least one file")

    ds = DataSource(
        user_id=user.id,
        name=name.strip() or "Untitled data source",
        status="ready",
    )
    db.add(ds)
    db.flush()

    for upload in uploads:
        dest, filename, file_type, size = _save_upload(user.id, upload)
        db.add(
            DataSourceFile(
                data_source_id=ds.id,
                filename=filename,
                file_path=str(dest),
                file_type=file_type,
                size_bytes=size,
            )
        )

    db.commit()
    return RedirectResponse(url="/data-sources", status_code=303)


@router.post("/{ds_id}/files")
def add_files_to_data_source(
    ds_id: int,
    files: Union[UploadFile, list[UploadFile]] = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = (
        db.query(DataSource)
        .filter(DataSource.id == ds_id, DataSource.user_id == user.id)
        .first()
    )
    if not ds:
        raise HTTPException(404, "Data source not found")
    uploads = _normalize_uploads(files)
    if not uploads:
        raise HTTPException(400, "Select at least one file")

    for upload in uploads:
        dest, filename, file_type, size = _save_upload(user.id, upload)
        db.add(
            DataSourceFile(
                data_source_id=ds.id,
                filename=filename,
                file_path=str(dest),
                file_type=file_type,
                size_bytes=size,
            )
        )
    db.commit()
    return RedirectResponse(url="/data-sources", status_code=303)


@router.post("/{ds_id}/files/{file_id}/delete")
def delete_file(
    ds_id: int,
    file_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    f = (
        db.query(DataSourceFile)
        .join(DataSource)
        .filter(
            DataSourceFile.id == file_id,
            DataSourceFile.data_source_id == ds_id,
            DataSource.user_id == user.id,
        )
        .first()
    )
    if not f:
        raise HTTPException(404, "File not found")
    try:
        Path(f.file_path).unlink(missing_ok=True)
    except Exception:
        pass
    db.delete(f)
    db.commit()
    return RedirectResponse(url="/data-sources", status_code=303)


@router.post("/{ds_id}/delete")
def delete_data_source(
    ds_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ds = (
        db.query(DataSource)
        .options(joinedload(DataSource.files))
        .filter(DataSource.id == ds_id, DataSource.user_id == user.id)
        .first()
    )
    if not ds:
        raise HTTPException(404, "Data source not found")
    for f in ds.files:
        try:
            Path(f.file_path).unlink(missing_ok=True)
        except Exception:
            pass
    db.delete(ds)
    db.commit()
    return RedirectResponse(url="/data-sources", status_code=303)
