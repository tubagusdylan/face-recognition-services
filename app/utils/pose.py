import cv2
import numpy as np

# Canonical 3D model points for 5 facial landmarks matching InsightFace's kps order:
# 0: Left Eye (image left)
# 1: Right Eye (image right)
# 2: Nose Tip
# 3: Left Mouth Corner
# 4: Right Mouth Corner
MODEL_POINTS = np.array([
    (-225.0, 170.0, -135.0),     # Left Eye
    (225.0, 170.0, -135.0),      # Right Eye
    (0.0, 0.0, 0.0),             # Nose Tip
    (-150.0, -150.0, -125.0),    # Left Mouth Corner
    (150.0, -150.0, -125.0)      # Right Mouth Corner
], dtype="double")

def estimate_head_pose(kps: np.ndarray, img_shape: tuple) -> tuple[float, float, float]:
    """
    Estimates pitch, yaw, and roll of the head based on 5-point landmarks.
    kps: numpy array of shape (5, 2)
    img_shape: tuple of (height, width)
    Returns: (pitch, yaw, roll) in degrees
    """
    h, w = img_shape[:2]
    
    # Approximate camera intrinsics
    focal_length = w
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")
    
    dist_coeffs = np.zeros((4, 1))  # Assuming no lens distortion
    
    # Solve PnP
    success, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS, 
        kps.astype("double"), 
        camera_matrix, 
        dist_coeffs, 
        flags=cv2.SOLVEPNP_EPNP
    )
    
    if not success:
        return 0.0, 0.0, 0.0
        
    # Convert rotation vector to rotation matrix
    rmat, _ = cv2.Rodrigues(rvec)
    
    # Compute Euler angles from rotation matrix
    sy = np.sqrt(rmat[0,0] * rmat[0,0] +  rmat[1,0] * rmat[1,0])
    singular = sy < 1e-6

    if not singular:
        x = np.arctan2(rmat[2,1] , rmat[2,2])
        y = np.arctan2(-rmat[2,0], sy)
        z = np.arctan2(rmat[1,0], rmat[0,0])
    else:
        x = np.arctan2(-rmat[1,2], rmat[1,1])
        y = np.arctan2(-rmat[2,0], sy)
        z = 0

    pitch = float(np.degrees(x))
    yaw = float(np.degrees(y))
    roll = float(np.degrees(z))
    
    return pitch, yaw, roll
