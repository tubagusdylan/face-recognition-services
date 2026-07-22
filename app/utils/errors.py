class FaceAPIException(Exception):
    """Base exception for the Face Recognition API"""
    def __init__(self, message: str, status_code: int = 400):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)

class FaceNotFoundError(FaceAPIException):
    """Raised when no face is detected in the image"""
    def __init__(self, message: str = "No face detected in the image"):
        super().__init__(message, status_code=400)

class MultipleFacesError(FaceAPIException):
    """Raised when more than one face is detected in the image"""
    def __init__(self, message: str = "Multiple faces detected in the image. Only one face is allowed."):
        super().__init__(message, status_code=400)

class BlurryImageError(FaceAPIException):
    """Raised when the face image is too blurry"""
    def __init__(self, message: str = "Face image is too blurry"):
        super().__init__(message, status_code=400)

class DarkImageError(FaceAPIException):
    """Raised when the face image is too dark"""
    def __init__(self, message: str = "Face image is too dark"):
        super().__init__(message, status_code=400)

class LowQualityError(FaceAPIException):
    """Raised when the face image does not meet quality standards"""
    def __init__(self, message: str = "Face quality score is too low"):
        super().__init__(message, status_code=400)

class InvalidImageError(FaceAPIException):
    """Raised when the image format is invalid or cannot be decoded"""
    def __init__(self, message: str):
        super().__init__(message, status_code=400)
