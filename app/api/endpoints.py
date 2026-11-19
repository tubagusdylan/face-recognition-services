import asyncio
from starlette.concurrency import run_in_threadpool
import json
import time
from fastapi import APIRouter, Depends, File, Header, UploadFile, Form, HTTPException, status
from fastapi.responses import JSONResponse
from app.api.auth import verify_api_key, verify_gallery_sync_key
from app.config.settings import settings
from app.schemas.face import (
    GallerySnapshotRequest,
    GallerySnapshotResponse,
    HealthResponse,
    IdentifyFaceResponse,
    ReadinessResponse,
    RegisterFaceResponse,
    VerifyFaceResponse,
)
from app.services.gallery_store import GalleryStore
from app.services.face_service import FaceService
from app.utils.errors import GalleryNotReadyError
from app.utils.image import validate_and_decode_image
from app.utils.logger import logger

router = APIRouter()
gallery_store = GalleryStore()

# One inference at a time per worker. Queue without blocking the event loop.
inference_slot = asyncio.Semaphore(1)

async def run_inference(operation, *args):
    queued_at = time.perf_counter()
    async with inference_slot:
        started_at = time.perf_counter()
        try:
            return await run_in_threadpool(operation, *args)
        finally:
            logger.info(
                "Inference timing: operation=%s queue_ms=%.2f compute_ms=%.2f",
                operation.__name__, (started_at - queued_at) * 1000,
                (time.perf_counter() - started_at) * 1000,
            )


# Startup reference time for uptime calculations
START_TIME = time.time()

def get_uptime_str() -> str:
    uptime_seconds = int(time.time() - START_TIME)
    days, rem = divmod(uptime_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    
    parts = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")
    return " ".join(parts)

@router.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint. Public and unauthenticated."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        model="InsightFace (buffalo_l) + MiniFASNetV2 Liveness",
        uptime=get_uptime_str()
    )


@router.get("/health/ready", response_model=ReadinessResponse, dependencies=[Depends(verify_api_key)])
def readiness_check(
    site_code: str | None = Header(default=None, alias="X-SITE-CODE"),
):
    """Capability/readiness check; unlike /health it validates kiosk dependencies."""
    try:
        normalized_site = GalleryStore.normalize_site_code(site_code or settings.DEFAULT_SITE_CODE)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    model_ready = True
    try:
        FaceService()
    except Exception:
        model_ready = False

    gallery = gallery_store.get(normalized_site)
    gallery_ready = GalleryStore.is_fresh(gallery, settings.GALLERY_MAX_AGE_SECONDS)
    ready = model_ready and gallery_ready
    payload = ReadinessResponse(
        status="ready" if ready else "degraded",
        site_code=normalized_site,
        model_ready=model_ready,
        liveness_ready=model_ready,
        identify_face_ready=ready,
        gallery_ready=gallery_ready,
        gallery_version=gallery.version if gallery else None,
        gallery_age_seconds=max(0, int(time.time() - gallery.updated_at)) if gallery else None,
        gallery_max_age_seconds=settings.GALLERY_MAX_AGE_SECONDS,
        model_version=settings.MODEL_VERSION,
    )
    headers = {"Retry-After": "60"} if not ready else None
    return JSONResponse(status_code=200 if ready else 503, content=payload.model_dump(), headers=headers)

@router.post(
    "/register-face",
    response_model=RegisterFaceResponse,
    dependencies=[Depends(verify_api_key)]
)
async def register_face(
    files: list[UploadFile] = File(...)
):
    """
    Registers a face by processing exactly 5 uploaded face images.
    Returns the averaged 512-float embedding vector.
    """
    if len(files) != 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Exactly 5 images are required for face registration. Received: {len(files)}."
        )
        
    decoded_images = []
    
    for f in files:
        content = await f.read()
        img = validate_and_decode_image(f.filename, content)
        decoded_images.append(img)
        
    face_service = FaceService()
    result = await run_inference(face_service.register_face, decoded_images)
    
    return RegisterFaceResponse(**result)

@router.post(
    "/verify-face",
    response_model=VerifyFaceResponse,
    dependencies=[Depends(verify_api_key)]
)
async def verify_face(
    photo: UploadFile = File(...),
    embedding: str = Form(...)
):
    """
    Verifies a face by checking the uploaded photo against a registered embedding.
    Accepts:
      - photo: The current face image file.
      - embedding: A JSON-encoded string array containing the 512 floats.
    """
    # 1. Parse embedding string into float list
    try:
        embedding_list = json.loads(embedding)
        if not isinstance(embedding_list, list) or len(embedding_list) != 512:
            raise ValueError()
        # Ensure all elements are floats
        embedding_list = [float(x) for x in embedding_list]
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'embedding' parameter must be a valid JSON array containing exactly 512 float values."
        )
        
    # 2. Decode the uploaded image
    photo_content = await photo.read()
    img = validate_and_decode_image(photo.filename, photo_content)
    
    # 3. Perform verification
    face_service = FaceService()
    result = await run_inference(face_service.verify_face, img, embedding_list)
    
    return VerifyFaceResponse(**result)


@router.post(
    "/identify-face",
    response_model=IdentifyFaceResponse,
    dependencies=[Depends(verify_api_key)],
)
async def identify_face(
    photo: UploadFile = File(...),
    site_code: str | None = Header(default=None, alias="X-SITE-CODE"),
    request_id: str | None = Header(default=None, alias="X-REQUEST-ID"),
):
    """Identify one live face in the server-side gallery for a kiosk site."""
    if not site_code:
        raise HTTPException(status_code=422, detail="X-SITE-CODE is required for face identification.")

    try:
        normalized_site = GalleryStore.normalize_site_code(site_code)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    gallery = gallery_store.get(normalized_site)
    if not GalleryStore.is_fresh(gallery, settings.GALLERY_MAX_AGE_SECONDS):
        raise GalleryNotReadyError()

    photo_content = await photo.read()
    image = validate_and_decode_image(photo.filename or "capture.jpg", photo_content)
    result = await run_inference(FaceService().identify_face, image, gallery)
    response = IdentifyFaceResponse(
        matched=bool(result["matched"]),
        liveness=bool(result["liveness"]),
        similarity=float(result["similarity"]),
        employee_id=result.get("employee_id"),
        reason_code=result.get("reason_code"),
        model_version=settings.MODEL_VERSION,
        gallery_version=gallery.version,
    )
    logger.info(
        "Face identification completed: request_id=%s site=%s result=%s",
        request_id or "none",
        normalized_site,
        response.reason_code or ("matched" if response.matched else "not_matched"),
    )
    return response


@router.put(
    "/internal/v1/galleries/{site_code}",
    response_model=GallerySnapshotResponse,
    dependencies=[Depends(verify_gallery_sync_key)],
)
def replace_gallery(site_code: str, payload: GallerySnapshotRequest):
    """Replace one site gallery atomically from the trusted IMS sync job."""
    try:
        normalized_site = GalleryStore.normalize_site_code(site_code)
        snapshot = gallery_store.replace(
            normalized_site,
            payload.version,
            [entry.model_dump() for entry in payload.entries],
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    logger.info(
        "Face gallery replaced: site=%s version=%s entry_count=%s",
        normalized_site,
        snapshot.version,
        snapshot.entry_count,
    )
    return GallerySnapshotResponse(
        site_code=normalized_site,
        version=snapshot.version,
        entry_count=snapshot.entry_count,
    )
