import os
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Security
    API_KEY: str = os.getenv("API_KEY", "secret-key-change-me")
    GALLERY_SYNC_KEY: str = os.getenv("GALLERY_SYNC_KEY", "")

    # Gallery and contract metadata
    GALLERY_STORE_PATH: str = os.getenv("GALLERY_STORE_PATH", "./data/face-galleries.json")
    GALLERY_MAX_AGE_SECONDS: int = int(os.getenv("GALLERY_MAX_AGE_SECONDS", "900"))
    DEFAULT_SITE_CODE: str = os.getenv("DEFAULT_SITE_CODE", "HOTEL-HADITH")
    MODEL_VERSION: str = os.getenv("MODEL_VERSION", "buffalo_l-v1")
    
    # Matching thresholds
    SIM_THRESHOLD: float = float(os.getenv("SIM_THRESHOLD", 0.80))
    
    # Face Quality Thresholds
    MIN_QUALITY_SCORE: float = float(os.getenv("MIN_QUALITY_SCORE", 60.0))
    BLUR_THRESHOLD: float = float(os.getenv("BLUR_THRESHOLD", 80.0))
    BRIGHTNESS_THRESHOLD: float = float(os.getenv("BRIGHTNESS_THRESHOLD", 50.0))
    
    # Liveness thresholds
    LIVENESS_THRESHOLD: float = float(os.getenv("LIVENESS_THRESHOLD", 0.60))
    
    INFERENCE_THREADS: int = Field(default=2, ge=1, le=4)

    # Models path
    MODELS_ROOT: str = os.getenv("MODELS_ROOT", "./models")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

settings = Settings()
