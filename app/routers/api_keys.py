from __future__ import annotations

from fastapi import APIRouter, Depends, Form, HTTPException
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..crypto import decrypt_str, encrypt_str, mask_key
from ..database import get_db
from ..models import ApiKey, User
from ..schemas import ApiKeyOut

router = APIRouter(prefix="/api/keys", tags=["api-keys"])

ALLOWED_PROVIDERS = {"openai", "anthropic", "gemini", "ollama", "openrouter"}


@router.get("", response_model=list[ApiKeyOut])
def list_keys(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    keys = db.query(ApiKey).filter(ApiKey.user_id == user.id).order_by(ApiKey.id.desc()).all()
    return [
        ApiKeyOut(
            id=k.id,
            provider=k.provider,
            label=k.label,
            masked_key=mask_key(decrypt_str(k.encrypted_key)),
            created_at=k.created_at,
        )
        for k in keys
    ]


@router.post("")
def create_key(
    provider: str = Form(...),
    label: str = Form("default"),
    api_key: str = Form(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    provider = provider.strip().lower()
    if provider not in ALLOWED_PROVIDERS:
        raise HTTPException(400, f"Unknown provider. Allowed: {sorted(ALLOWED_PROVIDERS)}")
    api_key = api_key.strip()
    if not api_key:
        raise HTTPException(400, "API key cannot be empty")
    # Replace existing key for the same provider+label
    existing = (
        db.query(ApiKey)
        .filter(ApiKey.user_id == user.id, ApiKey.provider == provider, ApiKey.label == label)
        .first()
    )
    if existing:
        existing.encrypted_key = encrypt_str(api_key)
    else:
        db.add(
            ApiKey(
                user_id=user.id,
                provider=provider,
                label=label,
                encrypted_key=encrypt_str(api_key),
            )
        )
    db.commit()
    return RedirectResponse(url="/settings", status_code=303)


@router.post("/{key_id}/delete")
def delete_key(
    key_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    k = db.query(ApiKey).filter(ApiKey.id == key_id, ApiKey.user_id == user.id).first()
    if not k:
        raise HTTPException(404, "Key not found")
    db.delete(k)
    db.commit()
    return RedirectResponse(url="/settings", status_code=303)
