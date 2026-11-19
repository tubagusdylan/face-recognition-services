import os
import cv2
import numpy as np
import onnxruntime as ort
from app.config.settings import settings
from app.services.cpu_runtime import session_options
from app.utils.logger import logger

class LivenessService:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(LivenessService, cls).__new__(cls, *args, **kwargs)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        
        # Load the ONNX model
        model_path = os.path.join(settings.MODELS_ROOT, "liveness", "MiniFASNetV2.onnx")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Liveness model not found at {model_path}. "
                "Please run download_models.py to pre-download the models."
            )
            
        logger.info(f"Loading Liveness Model from {model_path}...")
        # Force CPU execution provider as per user requirement (support CPU only)
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
            sess_options=session_options(),
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self._initialized = True
        logger.info("Liveness Model loaded successfully.")

    def _crop_face(
        self,
        image: np.ndarray,
        bbox: list[float] | np.ndarray,
        scale: float = 2.7,
        out_w: int = 80,
        out_h: int = 80,
    ) -> np.ndarray:
        """
        Crop face region using MiniFASNet / Silent-Face-Anti-Spoofing convention.

        Matches yakhyo/face-anti-spoofing ONNX preprocessing:
        - Expand bbox by `scale` (2.7 for MiniFASNetV2)
        - Clamp scale so the crop stays inside the image (no black padding)
        - Resize to model input size (80x80)
        """
        src_h, src_w = image.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]

        box_w = x2 - x1
        box_h = y2 - y1
        if box_w <= 1 or box_h <= 1:
            raise ValueError("Invalid face bbox for liveness crop.")

        # Keep crop inside frame; do not invent black borders (hurts texture cues)
        scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, scale)
        new_w = box_w * scale
        new_h = box_h * scale

        center_x = x1 + box_w / 2
        center_y = y1 + box_h / 2

        left = max(0, int(center_x - new_w / 2))
        top = max(0, int(center_y - new_h / 2))
        right = min(src_w - 1, int(center_x + new_w / 2))
        bottom = min(src_h - 1, int(center_y + new_h / 2))

        cropped = image[top : bottom + 1, left : right + 1]
        return cv2.resize(cropped, (out_w, out_h))

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Computes softmax values for raw logits output."""
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    def is_live(self, image: np.ndarray, bbox: list[float] | np.ndarray) -> tuple[bool, float]:
        """
        Processes a face crop from the BGR image and computes liveness.
        Returns:
            (liveness: bool, liveness_score: float)
        """
        # Crop the face with 2.7 scale factor (MiniFASNetV2)
        face_crop = self._crop_face(image, bbox, scale=2.7, out_w=80, out_h=80)
        
        # Preprocessing matches yakhyo ONNX export: BGR float32 in [0, 255]
        input_data = face_crop.astype(np.float32)
        
        # Transpose from (H, W, C) to (C, H, W) and add batch dim -> (1, 3, 80, 80)
        input_data = np.transpose(input_data, (2, 0, 1))
        input_data = np.expand_dims(input_data, axis=0)
        
        # Inference
        outputs = self.session.run([self.output_name], {self.input_name: input_data})
        logits = outputs[0]
        
        # MiniFASNet / Silent-Face-Anti-Spoofing class order:
        #   0 = spoof (print), 1 = real/live, 2 = spoof (replay)
        probs = self._softmax(logits)[0]
        liveness_score = float(probs[1])
        
        # Determine if live based on threshold
        liveness = liveness_score >= settings.LIVENESS_THRESHOLD
        
        logger.info(
            f"Liveness Check - Live Prob: {probs[1]:.4f}, "
            f"Print Prob: {probs[0]:.4f}, Replay Prob: {probs[2]:.4f} - Result: {liveness}"
        )
        
        return liveness, liveness_score
