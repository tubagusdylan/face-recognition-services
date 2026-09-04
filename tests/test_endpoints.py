import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

import main
from app.api import endpoints
from app.config.settings import settings
from app.services.gallery_store import GallerySnapshot, GalleryStore


def jpeg_bytes() -> bytes:
    image = np.full((32, 32, 3), 180, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    return encoded.tobytes()


def make_gallery(tmp_path):
    store = GalleryStore(tmp_path / "gallery.json")
    store.replace(
        "HOTEL-HADITH",
        "v1",
        [{"employee_id": "employee-1", "embedding": [1.0] + [0.0] * 511}],
    )
    return store


class FakeFaceService:
    def __init__(self):
        pass

    def identify_face(self, image, gallery):
        assert image is not None
        assert gallery.site_code == "HOTEL-HADITH"
        return {
            "matched": True,
            "liveness": True,
            "similarity": 0.91,
            "employee_id": "employee-1",
            "reason_code": None,
        }


def client(monkeypatch, store):
    monkeypatch.setattr(main, "FaceService", FakeFaceService)
    monkeypatch.setattr(endpoints, "FaceService", FakeFaceService)
    monkeypatch.setattr(endpoints, "gallery_store", store)
    return TestClient(main.app)


def test_identify_requires_api_key_and_server_site_scope(monkeypatch, tmp_path):
    store = make_gallery(tmp_path)
    with client(monkeypatch, store) as test_client:
        missing_key = test_client.post(
            "/identify-face",
            headers={"X-SITE-CODE": "HOTEL-HADITH"},
            files={"photo": ("capture.jpg", jpeg_bytes(), "image/jpeg")},
        )
        assert missing_key.status_code == 401

        missing_site = test_client.post(
            "/identify-face",
            headers={"X-API-KEY": settings.API_KEY},
            files={"photo": ("capture.jpg", jpeg_bytes(), "image/jpeg")},
        )
        assert missing_site.status_code == 422


def test_identify_returns_ims_compatible_response(monkeypatch, tmp_path):
    store = make_gallery(tmp_path)
    with client(monkeypatch, store) as test_client:
        response = test_client.post(
            "/identify-face",
            headers={
                "X-API-KEY": settings.API_KEY,
                "X-SITE-CODE": "hotel-hadith",
                "X-REQUEST-ID": "request-123",
            },
            files={"photo": ("capture.jpg", jpeg_bytes(), "image/jpeg")},
        )

    assert response.status_code == 200
    assert response.json() == {
        "matched": True,
        "liveness": True,
        "similarity": 0.91,
        "employee_id": "employee-1",
        "reason_code": None,
        "model_version": settings.MODEL_VERSION,
        "gallery_version": "v1",
    }


def test_identify_rejects_stale_gallery(monkeypatch, tmp_path):
    stale = GallerySnapshot(
        site_code="HOTEL-HADITH",
        version="v1",
        updated_at=time.time() - settings.GALLERY_MAX_AGE_SECONDS - 1,
        employee_ids=("employee-1",),
        matrix=np.asarray([[1.0] + [0.0] * 511], dtype=np.float32),
    )
    store = GalleryStore(tmp_path / "gallery.json")
    monkeypatch.setattr(store, "get", lambda site_code: stale)

    with client(monkeypatch, store) as test_client:
        response = test_client.post(
            "/identify-face",
            headers={
                "X-API-KEY": settings.API_KEY,
                "X-SITE-CODE": "HOTEL-HADITH",
            },
            files={"photo": ("capture.jpg", jpeg_bytes(), "image/jpeg")},
        )

    assert response.status_code == 503
    assert response.json()["reason_code"] == "gallery_not_ready"
    assert response.headers["retry-after"] == "60"


def test_readiness_reports_gallery_state(monkeypatch, tmp_path):
    empty_store = GalleryStore(tmp_path / "empty.json")
    with client(monkeypatch, empty_store) as test_client:
        degraded = test_client.get(
            "/health/ready",
            headers={"X-API-KEY": settings.API_KEY, "X-SITE-CODE": "HOTEL-HADITH"},
        )

    assert degraded.status_code == 503
    assert degraded.json()["status"] == "degraded"
    assert degraded.json()["gallery_ready"] is False
    assert degraded.headers["retry-after"] == "60"

    ready_store = make_gallery(tmp_path / "ready")
    with client(monkeypatch, ready_store) as test_client:
        ready = test_client.get(
            "/health/ready",
            headers={"X-API-KEY": settings.API_KEY, "X-SITE-CODE": "HOTEL-HADITH"},
        )

    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["gallery_ready"] is True
    assert ready.json()["gallery_max_age_seconds"] == settings.GALLERY_MAX_AGE_SECONDS


def test_invalid_photo_and_oversized_photo_return_structured_errors(monkeypatch, tmp_path):
    store = make_gallery(tmp_path)
    with client(monkeypatch, store) as test_client:
        invalid = test_client.post(
            "/identify-face",
            headers={"X-API-KEY": settings.API_KEY, "X-SITE-CODE": "HOTEL-HADITH"},
            files={"photo": ("capture.gif", b"not-an-image", "image/gif")},
        )
        oversized = test_client.post(
            "/identify-face",
            headers={"X-API-KEY": settings.API_KEY, "X-SITE-CODE": "HOTEL-HADITH"},
            files={"photo": ("capture.jpg", b"x" * (5 * 1024 * 1024 + 1), "image/jpeg")},
        )

    assert invalid.status_code == 400
    assert invalid.json()["reason_code"] == "invalid_image"
    assert oversized.status_code == 400
    assert oversized.json()["reason_code"] == "invalid_image"


def test_gallery_replace_requires_private_sync_key_and_accepts_valid_snapshot(monkeypatch, tmp_path):
    store = GalleryStore(tmp_path / "gallery.json")
    monkeypatch.setattr(endpoints, "gallery_store", store)
    monkeypatch.setattr(settings, "GALLERY_SYNC_KEY", "sync-test-key")
    payload = {"version": "v1", "entries": []}

    with client(monkeypatch, store) as test_client:
        unauthorized = test_client.put(
            "/internal/v1/galleries/HOTEL-HADITH",
            headers={"X-GALLERY-SYNC-KEY": "wrong"},
            json=payload,
        )
        authorized = test_client.put(
            "/internal/v1/galleries/HOTEL-HADITH",
            headers={"X-GALLERY-SYNC-KEY": "sync-test-key"},
            json=payload,
        )

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200
    assert authorized.json()["entry_count"] == 0
