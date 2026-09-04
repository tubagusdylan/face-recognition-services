import json

import numpy as np
import pytest

from app.services.gallery_store import GalleryStore


def embedding(value: float = 1.0) -> list[float]:
    values = [0.0] * 512
    values[0] = value
    return values


def test_replace_builds_normalized_matrix_and_survives_a_new_worker(tmp_path):
    path = tmp_path / "gallery.json"
    store = GalleryStore(path)
    store.replace(
        "hotel-hadith",
        "v1",
        [{"employee_id": "employee-1", "embedding": embedding()}],
    )

    snapshot = GalleryStore(path).get("HOTEL-HADITH")
    assert snapshot is not None
    assert snapshot.version == "v1"
    assert snapshot.entry_count == 1
    assert snapshot.matrix.shape == (1, 512)
    assert np.isclose(np.linalg.norm(snapshot.matrix[0]), 1.0)
    assert GalleryStore.is_fresh(snapshot, 900)


def test_replace_accepts_tuple_entries_and_stale_gallery_is_not_ready(tmp_path):
    store = GalleryStore(tmp_path / "gallery.json")
    snapshot = store.replace("HOTEL-HADITH", "v1", [("employee-1", embedding())])

    assert snapshot.entry_count == 1
    assert not GalleryStore.is_fresh(snapshot, 900, now=snapshot.updated_at + 901)


def test_replace_is_atomic_and_rejects_invalid_embedding(tmp_path):
    path = tmp_path / "gallery.json"
    store = GalleryStore(path)
    store.replace(
        "HOTEL-HADITH",
        "v1",
        [{"employee_id": "employee-1", "embedding": embedding()}],
    )

    with pytest.raises(ValueError, match="exactly 512"):
        store.replace(
            "HOTEL-HADITH",
            "v2",
            [{"employee_id": "employee-1", "embedding": [1.0]}],
        )

    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["sites"]["HOTEL-HADITH"]["version"] == "v1"

    path.write_text("{not valid json", encoding="utf-8")
    retained = store.get("HOTEL-HADITH")
    assert retained is not None
    assert retained.version == "v1"


def test_duplicate_employee_ids_are_rejected(tmp_path):
    store = GalleryStore(tmp_path / "gallery.json")
    with pytest.raises(ValueError, match="unique"):
        store.replace(
            "HOTEL-HADITH",
            "v1",
            [
                {"employee_id": "employee-1", "embedding": embedding()},
                {"employee_id": "employee-1", "embedding": embedding(-1.0)},
            ],
        )
