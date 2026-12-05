from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.config import Settings, get_settings

router = APIRouter()


class Health(BaseModel):
    status: str
    llm_model: str
    embedding_model: str
    llm_configured: bool


@router.get("/health", response_model=Health)
def health(settings: Settings = Depends(get_settings)) -> Health:
    return Health(
        status="ok",
        llm_model=settings.groq_model,
        embedding_model=settings.embedding_model,
        llm_configured=bool(settings.groq_api_key.get_secret_value()),
    )
