from types import SimpleNamespace

import numpy as np

from app.services.face_service import FaceService
from app.services.gallery_store import GalleryStore


def vector(index: int, value: float = 1.0) -> list[float]:
    values = [0.0] * 512
    values[index] = value
    return values


def make_service(embedding: np.ndarray, live: bool = True) -> FaceService:
    service = object.__new__(FaceService)
    service.get_face_features = lambda image: {"embedding": embedding, "bbox": [0, 0, 10, 10]}
    service.liveness_service = SimpleNamespace(is_live=lambda image, bbox: (live, 0.95 if live else 0.05))
    return service


def test_identify_returns_only_the_matching_employee(tmp_path):
    store = GalleryStore(tmp_path / "gallery.json")
    store.replace(
        "HOTEL-HADITH",
        "v1",
        [
            {"employee_id": "employee-1", "embedding": vector(0)},
            {"employee_id": "employee-2", "embedding": vector(1)},
        ],
    )

    result = make_service(np.asarray(vector(1), dtype=np.float32)).identify_face(
        None,
        store.get("HOTEL-HADITH"),
    )

    assert result["matched"] is True
    assert result["liveness"] is True
    assert result["employee_id"] == "employee-2"
    assert result["reason_code"] is None


def test_identify_never_returns_an_employee_for_a_spoof(tmp_path):
    store = GalleryStore(tmp_path / "gallery.json")
    store.replace("HOTEL-HADITH", "v1", [{"employee_id": "employee-1", "embedding": vector(0)}])

    result = make_service(np.asarray(vector(0), dtype=np.float32), live=False).identify_face(
        None,
        store.get("HOTEL-HADITH"),
    )

    assert result["matched"] is False
    assert result["liveness"] is False
    assert result["employee_id"] is None
    assert result["reason_code"] == "liveness_failed"
