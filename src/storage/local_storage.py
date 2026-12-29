from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.exceptions import StorageError


def _json_default(value: Any):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _safe_filename(filename: str) -> str:
    name = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name) or "upload.bin"


class LocalStorage:
    """Filesystem-backed local mode. Raw uploads are byte-for-byte and never overwritten."""

    def __init__(self, base_dir: str | Path = "data/storage"):
        self.base_dir = Path(base_dir).expanduser().resolve()
        self.datasets_dir = self.base_dir / "datasets"
        self.datasets_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def _dataset_dir(self, dataset_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,80}", str(dataset_id)):
            raise StorageError("Dataset ID không hợp lệ.")
        return self.datasets_dir / str(dataset_id)

    def list_datasets(self) -> list[dict[str, Any]]:
        datasets = []
        for metadata_path in self.datasets_dir.glob("*/metadata.json"):
            try:
                datasets.append(json.loads(metadata_path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(datasets, key=lambda item: item.get("created_at", ""), reverse=True)

    def save_dataset(self, metadata: dict[str, Any], raw_bytes: bytes) -> None:
        dataset_id = str(metadata["id"])
        folder = self._dataset_dir(dataset_id)
        if folder.exists():
            raise StorageError(f"Dataset {dataset_id} đã tồn tại; không ghi đè Raw Data.")
        safe_name = _safe_filename(metadata.get("original_filename", "upload.bin"))
        raw_path = folder / "raw" / safe_name
        metadata_to_save = dict(metadata)
        metadata_to_save["raw_relative_path"] = str(raw_path.relative_to(folder))
        try:
            self._atomic_write(raw_path, raw_bytes)
            self._atomic_write(
                folder / "metadata.json",
                json.dumps(metadata_to_save, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8"),
            )
        except Exception as exc:
            raise StorageError(f"Không thể lưu dataset local: {exc}") from exc

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        metadata_path = self._dataset_dir(dataset_id) / "metadata.json"
        if not metadata_path.is_file():
            raise StorageError(f"Không tìm thấy dataset {dataset_id}.")
        try:
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StorageError(f"Không đọc được metadata dataset: {exc}") from exc

    def read_raw_bytes(self, dataset_id: str) -> bytes:
        metadata = self.get_dataset(dataset_id)
        raw_path = self._dataset_dir(dataset_id) / metadata["raw_relative_path"]
        try:
            raw_bytes = raw_path.read_bytes()
            expected_hash = metadata.get("raw_file_hash")
            actual_hash = hashlib.sha256(raw_bytes).hexdigest()
            if expected_hash and actual_hash != expected_hash:
                raise StorageError(
                    f"Raw Data integrity check failed for dataset {dataset_id}: SHA-256 mismatch."
                )
            return raw_bytes
        except StorageError:
            raise
        except OSError as exc:
            raise StorageError(f"Không đọc được Raw Data: {exc}") from exc

    def update_dataset_mapping(self, dataset_id: str, mapping: dict[str, str | None], sheet_name: str | None = None) -> None:
        metadata = self.get_dataset(dataset_id)
        metadata["column_mapping"] = mapping
        if sheet_name:
            metadata["sheet_name"] = sheet_name
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._atomic_write(
            self._dataset_dir(dataset_id) / "metadata.json",
            json.dumps(metadata, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8"),
        )

    def update_dataset_status(self, dataset_id: str, status: str, processing_id: str | None = None) -> None:
        metadata = self.get_dataset(dataset_id)
        metadata["status"] = status
        if processing_id:
            metadata["last_processing_id"] = processing_id
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._atomic_write(
            self._dataset_dir(dataset_id) / "metadata.json",
            json.dumps(metadata, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8"),
        )

    def save_etl_run(self, dataset_id: str, run: dict[str, Any], processed_frame: pd.DataFrame | None = None) -> None:
        processing_id = str(run["processing_id"])
        if str(run.get("dataset_id", dataset_id)) != str(dataset_id):
            raise StorageError("ETL run Dataset ID does not match the target dataset.")
        folder = self._dataset_dir(dataset_id) / "etl" / processing_id
        try:
            # Exclusive directory creation prevents a repeated Processing ID
            # from overwriting either an earlier success or its processed file.
            folder.mkdir(parents=True, exist_ok=False)
            if processed_frame is not None:
                records = processed_frame.to_json(orient="records", date_format="iso", date_unit="s", force_ascii=False)
                self._atomic_write(folder / "processed.json", records.encode("utf-8"))
            self._atomic_write(
                folder / "run.json",
                json.dumps(run, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8"),
            )
        except FileExistsError as exc:
            raise StorageError(f"Processing ID {processing_id} đã tồn tại; không ghi đè ETL history.") from exc
        except Exception as exc:
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
            raise StorageError(f"Không thể lưu ETL history: {exc}") from exc

    def list_etl_runs(self, dataset_id: str) -> list[dict[str, Any]]:
        root = self._dataset_dir(dataset_id) / "etl"
        runs = []
        for path in root.glob("*/run.json"):
            try:
                runs.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(runs, key=lambda item: item.get("started_at", ""), reverse=True)

    def read_processed_frame(self, dataset_id: str, processing_id: str | None = None) -> pd.DataFrame:
        runs = self.list_etl_runs(dataset_id)
        if processing_id:
            selected = next((run for run in runs if run.get("processing_id") == processing_id), None)
        else:
            selected = next((run for run in runs if run.get("status") == "SUCCEEDED"), None)
        if not selected or selected.get("status") != "SUCCEEDED":
            raise StorageError("Dataset chưa có ETL run thành công.")
        path = self._dataset_dir(dataset_id) / "etl" / selected["processing_id"] / "processed.json"
        try:
            return pd.read_json(path, orient="records")
        except Exception as exc:
            raise StorageError(f"Không đọc được Processed Data: {exc}") from exc
