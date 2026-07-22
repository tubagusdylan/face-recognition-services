import cv2
import numpy as np

def calculate_blur(gray_img: np.ndarray) -> float:
    """
    Computes the Laplacian variance of the image (sharpness metric).
    Higher values mean the image is sharper. Lower values indicate blur.
    """
    return float(cv2.Laplacian(gray_img, cv2.CV_64F).var())

def calculate_brightness(gray_img: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """
    Computes the mean brightness of the detected face bounding box.
    bbox format: (x1, y1, x2, y2)
    """
    h, w = gray_img.shape
    x1, y1, x2, y2 = bbox
    
    # Clamp coordinates to image boundaries
    x1_c = max(0, int(x1))
    y1_c = max(0, int(y1))
    x2_c = min(w, int(x2))
    y2_c = min(h, int(y2))
    
    # Extract the face ROI
    face_roi = gray_img[y1_c:y2_c, x1_c:x2_c]
    
    if face_roi.size == 0:
        return float(np.mean(gray_img))
        
    return float(np.mean(face_roi))

def calculate_quality_score(
    det_confidence: float,
    blur: float,
    brightness: float,
    pitch: float,
    yaw: float,
    roll: float
) -> int:
    """
    Calculates a combined quality score between 0 and 100.
    Weights:
      - Detection Confidence: 20%
      - Sharpness (Blur): 35% (Optimal >= 250)
      - Brightness: 25% (Optimal = 127)
      - Head Pose: 20% (Optimal = front-facing, pitch/yaw/roll = 0)
    """
    # 1. Detection Confidence (0.0 to 1.0 -> 0 to 100)
    conf_score = min(max(det_confidence, 0.0), 1.0) * 100
    
    # 2. Sharpness (Optimal >= 250)
    sharp_score = min(blur / 250.0, 1.0) * 100
    
    # 3. Brightness (Optimal is 127)
    brightness_dev = abs(brightness - 127.0)
    brightness_score = max(0.0, 100.0 - (brightness_dev / 127.0) * 100.0)
    
    # 4. Pose deviation
    pose_dev = abs(pitch) + abs(yaw) + abs(roll)
    pose_score = max(0.0, 100.0 - (pose_dev / 45.0) * 100.0)
    
    # Combined score
    total_score = (
        conf_score * 0.20 +
        sharp_score * 0.35 +
        brightness_score * 0.25 +
        pose_score * 0.20
    )
    
    return int(round(total_score))
