import logging
import sys
import time
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

# Configure logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("face_recog_api")

class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.perf_counter()
        
        # Log request start (exclude body to avoid logging image bytes)
        client_host = request.client.host if request.client else "unknown"
        logger.info(f"Request started: {request.method} {request.url.path} from {client_host}")
        
        try:
            response: Response = await call_next(request)
            process_time = (time.perf_counter() - start_time) * 1000 # ms
            logger.info(
                f"Request completed: {request.method} {request.url.path} - "
                f"Status: {response.status_code} - Duration: {process_time:.2f}ms"
            )
            return response
        except Exception as e:
            process_time = (time.perf_counter() - start_time) * 1000 # ms
            logger.error(
                f"Request failed: {request.method} {request.url.path} - "
                f"Error: {str(e)} - Duration: {process_time:.2f}ms"
            )
            raise e
