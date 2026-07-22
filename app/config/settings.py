import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Security
    API_KEY: str = os.getenv("API_KEY", "secret-key-change-me")
    
    # Matching thresholds
    SIM_THRESHOLD: float = float(os.getenv("SIM_THRESHOLD", 0.80))
    
    # Face Quality Thresholds
    MIN_QUALITY_SCORE: float = float(os.getenv("MIN_QUALITY_SCORE", 60.0))
    BLUR_THRESHOLD: float = float(os.getenv("BLUR_THRESHOLD", 80.0))
    BRIGHTNESS_THRESHOLD: float = float(os.getenv("BRIGHTNESS_THRESHOLD", 50.0))
    
    # Liveness thresholds
    LIVENESS_THRESHOLD: float = float(os.getenv("LIVENESS_THRESHOLD", 0.60))
    
    # Models path
    MODELS_ROOT: str = os.getenv("MODELS_ROOT", "./models")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()
