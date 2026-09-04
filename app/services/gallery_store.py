"""Atomic, multi-worker face gallery storage for 1:N recognition."""

from dataclasses import dataclass
from contextlib import contextmanager
import json
import os
from pathlib import Path
from threading import RLock
import tempfile
import time
from typing import Any

import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows development environments
    fcntl = None

from app.config.settings import settings
from app.utils.logger import logger


@dataclass(frozen=True)
class GallerySnapshot:
    site_code: str
    version: str
    updated_at: float
    employee_ids: tuple[str, ...]
    matrix: np.ndarray

    @property
    def entry_count(self) -> int:
        return len(self.employee_ids)


class GalleryStore:
    """Keep a shared atomic snapshot and a fast per-worker matrix cache."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or settings.GALLERY_STORE_PATH)
        self._lock = RLock()
        self._signature: tuple[int, int] | None = None
        self._galleries: dict[str, GallerySnapshot] = {}
        self.reload(force=True)

    @staticmethod
    def normalize_site_code(site_code: str) -> str:
        normalized = str(site_code or "").strip().upper()
        if not normalized or len(normalized) > 64:
            raise ValueError("Invalid site code.")
        if any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in normalized):
            raise ValueError("Invalid site code.")
        return normalized

    def reload(self, force: bool = False) -> None:
        with self._lock:
            signature = self._file_signature()
            if not force and signature == self._signature:
                return
            if signature is None:
                self._galleries = {}
                self._signature = None
                return
            try:
                self._galleries = self._build_galleries(self._read_document())
                self._signature = signature
            except Exception as exc:
                # Keep a last known-good index if a bad snapshot appears.
                logger.error("Face gallery snapshot could not be loaded: %s", exc)
                self._signature = signature
                if self._signature is None:
                    self._galleries = {}

    def get(self, site_code: str) -> GallerySnapshot | None:
        self.reload()
        normalized = self.normalize_site_code(site_code)
        with self._lock:
            return self._galleries.get(normalized)

    @staticmethod
    def is_fresh(snapshot: GallerySnapshot | None, max_age_seconds: int, now: float | None = None) -> bool:
        if snapshot is None or snapshot.entry_count == 0:
            return False
        if max_age_seconds <= 0:
            return True

        current_time = time.time() if now is None else now
        age = max(0.0, current_time - snapshot.updated_at)
        return age <= max_age_seconds

    def replace(
        self,
        site_code: str,
        version: str,
        entries: list[dict[str, Any]] | list[tuple[str, list[float]]],
    ) -> GallerySnapshot:
        normalized = self.normalize_site_code(site_code)
        snapshot = self._build_snapshot(normalized, version, entries)
        serialized_entries = []
        for entry in entries:
            if isinstance(entry, tuple):
                employee_id, embedding = entry
            else:
                employee_id, embedding = entry["employee_id"], entry["embedding"]
            serialized_entries.append({
                "employee_id": str(employee_id),
                "embedding": [float(item) for item in embedding],
            })

        with self._lock:
            with self._exclusive_file_lock():
                document = self._read_document() if self._file_signature() is not None else {"version": 1, "sites": {}}
                sites = document.get("sites", {})
                if not isinstance(sites, dict):
                    raise ValueError("Gallery snapshot sites must be an object.")
                sites[normalized] = {
                    "version": snapshot.version,
                    "updated_at": snapshot.updated_at,
                    "entries": serialized_entries,
                }
                self._atomic_write({"version": 1, "sites": sites})
            self._signature = None
            self.reload(force=True)
            return self._galleries[normalized]

    def _build_galleries(self, document: dict[str, Any]) -> dict[str, GallerySnapshot]:
        sites = document.get("sites", {})
        if not isinstance(sites, dict):
            raise ValueError("Gallery snapshot sites must be an object.")
        result: dict[str, GallerySnapshot] = {}
        for site_code, payload in sites.items():
            if not isinstance(payload, dict):
                raise ValueError("Gallery site payload must be an object.")
            normalized = self.normalize_site_code(site_code)
            result[normalized] = self._build_snapshot(
                normalized,
                str(payload.get("version", "")),
                payload.get("entries", []),
                updated_at=float(payload.get("updated_at", 0)),
            )
        return result

    def _build_snapshot(
        self,
        site_code: str,
        version: str,
        entries: list[dict[str, Any]] | list[tuple[str, list[float]]],
        updated_at: float | None = None,
    ) -> GallerySnapshot:
        if not version:
            raise ValueError("Gallery version is required.")

        employee_ids: list[str] = []
        embeddings: list[list[float]] = []
        seen: set[str] = set()
        for entry in entries:
            if isinstance(entry, tuple):
                employee_id, embedding = entry
            else:
                employee_id, embedding = entry.get("employee_id"), entry.get("embedding")
            employee_id = str(employee_id or "")
            if not employee_id or employee_id in seen:
                raise ValueError("Gallery employee IDs must be unique and non-empty.")
            if not isinstance(embedding, list) or len(embedding) != 512:
                raise ValueError("Gallery embeddings must contain exactly 512 values.")
            values = [float(item) for item in embedding]
            if not np.all(np.isfinite(values)):
                raise ValueError("Gallery embeddings must contain finite values.")
            norm = float(np.linalg.norm(np.asarray(values, dtype=np.float32)))
            if norm <= 0:
                raise ValueError("Gallery embeddings must not be zero vectors.")
            seen.add(employee_id)
            employee_ids.append(employee_id)
            embeddings.append(values)

        if embeddings:
            matrix = np.asarray(embeddings, dtype=np.float32)
            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        else:
            matrix = np.empty((0, 512), dtype=np.float32)

        return GallerySnapshot(
            site_code=site_code,
            version=version,
            updated_at=updated_at if updated_at is not None and updated_at > 0 else time.time(),
            employee_ids=tuple(employee_ids),
            matrix=matrix,
        )

    def _read_document(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": 1, "sites": {}}
        with self.path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
        if not isinstance(document, dict):
            raise ValueError("Gallery snapshot must be an object.")
        return document

    def _file_signature(self) -> tuple[int, int] | None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _atomic_write(self, document: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = handle.name
                json.dump(document, handle, ensure_ascii=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temp_path, 0o600)
            except OSError:
                pass
            os.replace(temp_path, self.path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    @contextmanager
    def _exclusive_file_lock(self):
        """Serialize snapshot writers across Gunicorn worker processes."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_handle:
            if fcntl is not None:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
