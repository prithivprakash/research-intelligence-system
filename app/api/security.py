import secrets

from fastapi import Depends, HTTPException
from fastapi.security import APIKeyHeader

from app.config import Settings, get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    key: str | None = Depends(api_key_header), settings: Settings = Depends(get_settings)
) -> None:
    """Checks X-API-Key when API_KEY is configured; open access otherwise."""
    expected = settings.api_key.get_secret_value()
    if not expected:
        return
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "ApiKey"})
