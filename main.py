from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from app.api.endpoints import router as api_router
from app.utils.logger import logger, LoggingMiddleware
from app.utils.errors import FaceAPIException
from app.services.face_service import FaceService

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup lifecycle
    logger.info("=== Preloading AI Models on Startup ===")
    try:
        # Instantiating the Singleton FaceService preloads both InsightFace and MiniFASNet V2 models
        FaceService()
        logger.info("=== Models loaded and warmed up ===")
    except Exception as e:
        logger.critical(f"Fatal error during model preload: {e}", exc_info=True)
    yield
    # Shutdown lifecycle
    logger.info("=== Shutting down Face Recognition API microservice ===")

app = FastAPI(
    title="Face Recognition API",
    description="Production-ready Face Recognition, Quality Assessment, and Liveness Detection Microservice",
    version="1.0.0",
    lifespan=lifespan
)

# Attach request/response logging middleware
app.add_middleware(LoggingMiddleware)

# Exception handler for custom business logic exceptions
@app.exception_handler(FaceAPIException)
async def face_api_exception_handler(request: Request, exc: FaceAPIException):
    logger.warning(
        "Face request rejected: method=%s path=%s status=%s reason_code=%s",
        request.method, request.url.path, exc.status_code, exc.reason_code,
    )
    headers = {"Retry-After": "60"} if exc.status_code == 503 else None
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "detail": exc.message,
            "reason_code": exc.reason_code,
        },
        headers=headers,
    )

# Exception handler for general internal server errors to prevent leaking raw tracebacks
@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled Exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "detail": "Internal Server Error. Please check application logs."
        }
    )

# Include the API endpoints
app.include_router(api_router)
