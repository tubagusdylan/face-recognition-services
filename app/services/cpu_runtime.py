"""Bound inference threads per worker on the shared CPU VPS."""
from pathlib import Path
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.model_zoo.model_zoo import ModelRouter
from app.config.settings import settings


def session_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = settings.INFERENCE_THREADS
    options.inter_op_num_threads = 1
    return options


class CpuFaceAnalysis(FaceAnalysis):
    def __init__(self, root):
        self.model_dir = str(Path(root) / "models" / "buffalo_l")
        self.models = {}
        # Load only the two models used by attendance, with bounded CPU pools.
        for filename in ("det_10g.onnx", "w600k_r50.onnx"):
            model = ModelRouter(str(Path(self.model_dir) / filename)).get_model(
                providers=["CPUExecutionProvider"], sess_options=session_options()
            )
            self.models[model.taskname] = model
        self.det_model = self.models["detection"]
