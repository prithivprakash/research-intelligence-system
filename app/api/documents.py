from pathlib import PurePath

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel

from app.api.dependencies import get_service
from app.config import Settings, get_settings
from app.ingestion.errors import TooLarge
from app.ingestion.loaders import load_file
from app.ingestion.service import IngestionService
from app.ingestion.web import load_url

router = APIRouter()


class DocumentOut(BaseModel):
    id: int
    name: str
    source: str
    chunk_count: int
    created_at: str


class IngestOut(DocumentOut):
    duplicate: bool


# Plain `def` endpoints run in a thread pool, so parsing and embedding don't block the server.
@router.post("/ingest", response_model=IngestOut, status_code=201)
def ingest(
    response: Response,
    file: UploadFile | None = File(default=None),
    url: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
    service: IngestionService = Depends(get_service),
):
    if (file is None) == (not url):
        raise HTTPException(400, "Provide exactly one of 'file' or 'url'")
    if file is not None:
        name = PurePath(file.filename or "upload").name
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise TooLarge(f"File is larger than {settings.max_upload_bytes} bytes")
        source, pages = name, load_file(name, data)
    else:
        name = source = url.strip()
        # A URL that is already indexed is not downloaded again.
        if existing := service.store.find_by_source(source):
            response.status_code = 200
            return IngestOut(**vars(existing), duplicate=True)
        pages = load_url(source, settings.max_web_bytes)
    document, created = service.ingest(name, source, pages)
    if not created:
        response.status_code = 200
    return IngestOut(**vars(document), duplicate=not created)


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(service: IngestionService = Depends(get_service)):
    return [vars(d) for d in service.store.list_documents()]


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, service: IngestionService = Depends(get_service)):
    if not service.store.delete(document_id):
        raise HTTPException(404, "Document not found")
