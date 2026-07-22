import os
import cv2
import numpy as np
from app.utils.errors import InvalidImageError

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def validate_and_decode_image(filename: str, content: bytes) -> np.ndarray:
    """
    Validates file size and format, then decodes the image bytes into a BGR NumPy array.
    """
    # Check size
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise InvalidImageError(f"File '{filename}' exceeds maximum allowed size of 5MB.")
    
    # Check file extension
    _, ext = os.path.splitext(filename.lower())
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            f"File '{filename}' has invalid extension '{ext}'. Only jpg, jpeg, png are allowed."
        )
    
    # Decode image bytes to numpy array
    nparr = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise InvalidImageError(f"File '{filename}' is not a valid image or could not be decoded.")
        
    return img
