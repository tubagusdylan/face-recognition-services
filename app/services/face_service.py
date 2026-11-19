import os
import time
import numpy as np
import cv2
from app.services.cpu_runtime import CpuFaceAnalysis
from app.config.settings import settings
from app.utils.logger import logger
from app.utils.errors import (
    FaceNotFoundError,
    MultipleFacesError,
    BlurryImageError,
    DarkImageError,
    LowQualityError
)
from app.utils.pose import estimate_head_pose
from app.utils.quality import calculate_blur, calculate_brightness, calculate_quality_score
from app.services.liveness_service import LivenessService
from app.services.gallery_store import GallerySnapshot

class FaceService:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(FaceService, cls).__new__(cls, *args, **kwargs)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
            
        logger.info("Initializing InsightFace FaceAnalysis...")
        # Check if model directory exists
        model_path = os.path.join(settings.MODELS_ROOT, "models", "buffalo_l")
        if not os.path.exists(model_path):
            logger.warning(
                f"InsightFace models not found at {model_path}. "
                "Models will be auto-downloaded on startup if internet is available."
            )

        # Initialize the app with detection and recognition modules (skipping gender/age and 106-point landmarks)
        self.app = CpuFaceAnalysis(root=settings.MODELS_ROOT)
        
        # ctx_id=-1 forces execution on CPU as required
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        self.liveness_service = LivenessService()
        self._initialized = True
        logger.info("InsightFace FaceAnalysis initialized successfully.")

    def get_face_features(self, image: np.ndarray) -> dict:
        """
        Detects exactly one face in the image, runs quality validation checks,
        and extracts face properties including the 512-float embedding.
        """
        # 1. Detect faces
        detection_started = time.perf_counter()
        faces = self.app.get(image)
        logger.info(
            "Face extraction: width=%s height=%s face_count=%s duration_ms=%.2f",
            image.shape[1], image.shape[0], len(faces),
            (time.perf_counter() - detection_started) * 1000,
        )
        
        # 2. Validate face count
        if not faces or len(faces) == 0:
            raise FaceNotFoundError()
        if len(faces) > 1:
            raise MultipleFacesError()
            
        face = faces[0]
        
        # 3. Convert image to grayscale for quality analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 4. Compute quality features
        blur = calculate_blur(gray)
        brightness = calculate_brightness(gray, face.bbox)
        pitch, yaw, roll = estimate_head_pose(face.kps, image.shape)
        
        quality_score = calculate_quality_score(
            det_confidence=float(face.det_score),
            blur=blur,
            brightness=brightness,
            pitch=pitch,
            yaw=yaw,
            roll=roll
        )
        
        # Log detected quality metrics
        logger.info(
            f"Face Quality Metrics - Blur: {blur:.2f} (Min Threshold: {settings.BLUR_THRESHOLD}), "
            f"Brightness: {brightness:.2f} (Min Threshold: {settings.BRIGHTNESS_THRESHOLD}), "
            f"Pose: [P:{pitch:.1f}, Y:{yaw:.1f}, R:{roll:.1f}], "
            f"Quality Score: {quality_score} (Min Threshold: {settings.MIN_QUALITY_SCORE}), "
            f"Det Score: {face.det_score:.4f}"
        )
        
        # 5. Enforce Quality rules and raise custom exceptions
        if blur < settings.BLUR_THRESHOLD:
            raise BlurryImageError(
                f"Face image is too blurry (sharpness: {blur:.1f}, required: >={settings.BLUR_THRESHOLD})."
            )
            
        if brightness < settings.BRIGHTNESS_THRESHOLD:
            raise DarkImageError(
                f"Face image is too dark (brightness: {brightness:.1f}, required: >={settings.BRIGHTNESS_THRESHOLD})."
            )
            
        if quality_score < settings.MIN_QUALITY_SCORE:
            raise LowQualityError(
                f"Face quality score too low (score: {quality_score}, required: >={settings.MIN_QUALITY_SCORE})."
            )
            
        return {
            "embedding": face.normed_embedding,
            "bbox": face.bbox,
            "kps": face.kps,
            "quality_score": quality_score,
            "pose": (pitch, yaw, roll)
        }

    def register_face(self, images: list[np.ndarray]) -> dict:
        """
        Processes exactly 5 face images, validates quality on each, extracts embeddings,
        averages them, and normalizes the resulting embedding.
        """
        if len(images) != 5:
            raise ValueError("Exactly 5 face images are required for registration.")
            
        embeddings = []
        quality_scores = []
        
        for idx, img in enumerate(images):
            logger.info(f"Processing registration image {idx + 1}/5...")
            face_data = self.get_face_features(img)
            embeddings.append(face_data["embedding"])
            quality_scores.append(face_data["quality_score"])
            
        # Compute mean embedding vector
        mean_embedding = np.mean(embeddings, axis=0)
        
        # Normalize the mean embedding vector to unit L2 length (so dot product equals cosine similarity)
        norm_embedding = mean_embedding / np.linalg.norm(mean_embedding)
        
        # Compute average quality score
        avg_quality_score = int(round(np.mean(quality_scores)))
        
        return {
            "success": True,
            "embedding": norm_embedding.tolist(),
            "quality_score": avg_quality_score
        }

    def verify_face(self, image: np.ndarray, registered_embedding: list[float] | np.ndarray) -> dict:
        """
        Processes verification photo, calculates cosine similarity with the registered embedding,
        and computes face liveness.
        """
        # Validate and extract features for the verification photo
        face_data = self.get_face_features(image)
        
        # Ensure registered embedding is a numpy array
        reg_emb = np.array(registered_embedding, dtype=np.float32)
        curr_emb = face_data["embedding"]
        
        # Compute Cosine Similarity
        similarity = float(np.dot(curr_emb, reg_emb) / (np.linalg.norm(curr_emb) * np.linalg.norm(reg_emb)))
        
        # Check liveness
        liveness, liveness_score = self.liveness_service.is_live(image, face_data["bbox"])
        
        # Check similarity match
        matched = similarity >= settings.SIM_THRESHOLD
        
        logger.info(
            f"Face Verification Match: {matched} - Similarity: {similarity:.4f} (Threshold: {settings.SIM_THRESHOLD}) - "
            f"Liveness: {liveness} (Score: {liveness_score:.4f})"
        )
        
        return {
            "matched": matched,
            "similarity": round(similarity, 4),
            "liveness": liveness
        }

    def identify_face(self, image: np.ndarray, gallery: GallerySnapshot) -> dict:
        """Identify one live face against the scoped in-memory 1:N gallery."""
        face_data = self.get_face_features(image)
        liveness, liveness_score = self.liveness_service.is_live(image, face_data["bbox"])
        current_embedding = np.asarray(face_data["embedding"], dtype=np.float32)
        norm = float(np.linalg.norm(current_embedding))
        if norm <= 0:
            return {
                "matched": False,
                "similarity": 0.0,
                "liveness": bool(liveness),
                "employee_id": None,
                "reason_code": "invalid_embedding",
            }
        current_embedding /= norm

        if not liveness:
            logger.info("Face identification rejected by liveness: %.4f", liveness_score)
            return {
                "matched": False,
                "similarity": 0.0,
                "liveness": False,
                "employee_id": None,
                "reason_code": "liveness_failed",
            }

        if gallery.entry_count == 0:
            return {
                "matched": False,
                "similarity": 0.0,
                "liveness": True,
                "employee_id": None,
                "reason_code": "gallery_empty",
            }

        scores = gallery.matrix @ current_embedding
        best_index = int(np.argmax(scores))
        similarity = float(np.clip(scores[best_index], 0.0, 1.0))
        matched = similarity >= settings.SIM_THRESHOLD
        logger.info(
            "Face Identification Match: %s - Similarity: %.4f (Threshold: %.4f) - Liveness: %s",
            matched,
            similarity,
            settings.SIM_THRESHOLD,
            liveness,
        )

        return {
            "matched": matched,
            "similarity": round(similarity, 4),
            "liveness": True,
            "employee_id": gallery.employee_ids[best_index] if matched else None,
            "reason_code": None if matched else "no_match",
        }
