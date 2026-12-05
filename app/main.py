import logging
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from app.api import documents, health, query, sessions
from app.api.security import require_api_key
from app.config import get_settings
from app.ingestion.errors import IngestionError

logger = logging.getLogger("app")

INDEX_HTML = Path(__file__).parent / "static" / "index.html"

# Room for multipart framing around the largest allowed upload.
REQUEST_OVERHEAD_BYTES = 64 * 1024


def ingestion_error(request: Request, exc: IngestionError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)


def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse({"detail": "Internal server error"}, status_code=500)


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not settings.api_key.get_secret_value():
        logger.warning("API_KEY is not set: the API is open to anyone who can reach it")

    app = FastAPI(title="Research Intelligence System", version="1.0.0")
    protected = [Depends(require_api_key)]
    app.include_router(health.router)  # open, for load balancers and uptime checks
    app.include_router(documents.router, dependencies=protected)
    app.include_router(query.router, dependencies=protected)
    app.include_router(sessions.router, dependencies=protected)

    @app.get("/", include_in_schema=False)
    def frontend() -> FileResponse:
        # The page itself is public; its API calls send the key the user enters.
        return FileResponse(INDEX_HTML)

    app.add_exception_handler(IngestionError, ingestion_error)
    app.add_exception_handler(Exception, unexpected_error)

    @app.middleware("http")
    async def limit_and_log(request: Request, call_next):
        request_id = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex
        current = request.app.dependency_overrides.get(get_settings, get_settings)()
        limit = current.max_upload_bytes + REQUEST_OVERHEAD_BYTES
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > limit:
            response = JSONResponse({"detail": "Request body too large"}, status_code=413)
        else:
            started = time.perf_counter()
            response = await call_next(request)
            logger.info(
                "%s %s -> %s in %.0f ms [%s]",
                request.method,
                request.url.path,
                response.status_code,
                (time.perf_counter() - started) * 1000,
                request_id,
            )
        response.headers["X-Request-ID"] = request_id
        return response

    return app


app = create_app()
