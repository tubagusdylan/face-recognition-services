import json
import time
from fastapi import APIRouter, Depends, File, UploadFile, Form, HTTPException, status
from app.api.auth import verify_api_key
from app.schemas.face import HealthResponse, RegisterFaceResponse, VerifyFaceResponse
from app.services.face_service import FaceService
from app.utils.image import validate_and_decode_image
from app.utils.logger import logger

router = APIRouter()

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
    result = face_service.register_face(decoded_images)
    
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
    result = face_service.verify_face(img, embedding_list)
    
    return VerifyFaceResponse(**result)
