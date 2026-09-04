from secrets import compare_digest

from fastapi import Header, Security, HTTPException, status
from fastapi.security.api_key import APIKeyHeader
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from app.config.settings import settings

# Setup API Key headers and Bearer auth
api_key_header = APIKeyHeader(name="X-API-KEY", auto_error=False)
bearer_auth = HTTPBearer(auto_error=False)

def verify_api_key(
    header_key: str = Security(api_key_header),
    bearer_credentials: HTTPAuthorizationCredentials = Security(bearer_auth)
) -> str:
    """
    Extracts and validates API Key from request headers.
    Supports either:
      - X-API-KEY: <key>
      - Authorization: Bearer <key>
    """
    token = None
    
    # Check X-API-KEY header first
    if header_key:
        token = header_key
    # Otherwise check Authorization: Bearer token
    elif bearer_credentials:
        token = bearer_credentials.credentials
        
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API Key is missing. Provide 'X-API-KEY' header or 'Authorization: Bearer <key>'."
        )
        
    if not compare_digest(str(token), str(settings.API_KEY)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API Key."
        )
        
    return token


def verify_gallery_sync_key(
    header_key: str | None = Header(default=None, alias="X-GALLERY-SYNC-KEY"),
) -> str:
    """Authenticate the private IMS-to-face-service gallery sync channel."""
    expected = settings.GALLERY_SYNC_KEY
    if not expected or not header_key or not compare_digest(header_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid gallery sync credentials.",
        )

    return header_key
