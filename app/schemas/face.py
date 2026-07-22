from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str = Field(..., example="healthy")
    version: str = Field(..., example="1.0.0")
    model: str = Field(..., example="InsightFace buffalo_l + MiniFASNetV2")
    uptime: str = Field(..., example="2d 5h 12m")

class RegisterFaceResponse(BaseModel):
    success: bool = Field(..., example=True)
    embedding: list[float] = Field(..., description="512-float face embedding vector")
    quality_score: int = Field(..., example=98, description="Average quality score of the 5 faces (0-100)")

class VerifyFaceResponse(BaseModel):
    matched: bool = Field(..., example=True)
    similarity: float = Field(..., example=0.94, description="Cosine similarity score (0.0 - 1.0)")
    liveness: bool = Field(..., example=True, description="True if face is classified as live, False if spoofed")
