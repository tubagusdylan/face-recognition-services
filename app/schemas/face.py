import math

from pydantic import BaseModel, Field, field_validator

class HealthResponse(BaseModel):
    status: str = Field(..., json_schema_extra={"example": "healthy"})
    version: str = Field(..., json_schema_extra={"example": "1.0.0"})
    model: str = Field(..., json_schema_extra={"example": "InsightFace buffalo_l + MiniFASNetV2"})
    uptime: str = Field(..., json_schema_extra={"example": "2d 5h 12m"})

class RegisterFaceResponse(BaseModel):
    success: bool = Field(..., json_schema_extra={"example": True})
    embedding: list[float] = Field(..., description="512-float face embedding vector")
    quality_score: int = Field(..., json_schema_extra={"example": 98}, description="Average quality score of the 5 faces (0-100)")

class VerifyFaceResponse(BaseModel):
    matched: bool = Field(..., json_schema_extra={"example": True})
    similarity: float = Field(..., json_schema_extra={"example": 0.94}, description="Cosine similarity score (0.0 - 1.0)")
    liveness: bool = Field(..., json_schema_extra={"example": True}, description="True if face is classified as live, False if spoofed")


class GalleryEntry(BaseModel):
    employee_id: str = Field(..., min_length=1, max_length=128)
    embedding: list[float] = Field(..., min_length=512, max_length=512)

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, value: list[float]) -> list[float]:
        if not all(math.isfinite(item) for item in value):
            raise ValueError("Embedding values must be finite numbers.")
        if sum(item * item for item in value) <= 0:
            raise ValueError("Embedding vector must not be empty.")
        return value


class GallerySnapshotRequest(BaseModel):
    version: str = Field(..., min_length=1, max_length=128)
    entries: list[GalleryEntry] = Field(default_factory=list, max_length=5000)


class GallerySnapshotResponse(BaseModel):
    success: bool = True
    site_code: str
    version: str
    entry_count: int


class IdentifyFaceResponse(BaseModel):
    matched: bool
    liveness: bool
    similarity: float = Field(..., ge=0.0, le=1.0)
    employee_id: str | None = None
    reason_code: str | None = None
    model_version: str
    gallery_version: str


class ReadinessResponse(BaseModel):
    status: str
    site_code: str
    model_ready: bool
    liveness_ready: bool
    identify_face_ready: bool
    gallery_ready: bool
    gallery_version: str | None = None
    gallery_age_seconds: int | None = None
    gallery_max_age_seconds: int
    model_version: str
