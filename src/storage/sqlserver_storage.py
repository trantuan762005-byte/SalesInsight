from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.data.exceptions import StorageError


class SQLServerStorage:
    """SQL Server persistence adapter. Requires SQLAlchemy, pyodbc and an ODBC driver."""

    def __init__(self, connection_url: str):
        if not connection_url:
            raise StorageError("Chưa cấu hình SQLSERVER_URL.")
        try:
            self.engine: Engine = create_engine(connection_url, pool_pre_ping=True, future=True)
            self.ensure_schema()
        except Exception as exc:
            raise StorageError(f"Không kết nối được SQL Server: {exc}") from exc

    def ensure_schema(self) -> None:
        statements = [
            """IF OBJECT_ID('dbo.SI_Datasets','U') IS NULL CREATE TABLE dbo.SI_Datasets (
                DatasetID NVARCHAR(80) NOT NULL PRIMARY KEY, DatasetName NVARCHAR(255) NOT NULL,
                OriginalFileName NVARCHAR(255) NOT NULL, FileType NVARCHAR(10) NOT NULL,
                MetadataJson NVARCHAR(MAX) NOT NULL, CreatedAt NVARCHAR(40) NOT NULL)""",
            """IF OBJECT_ID('dbo.SI_RawFiles','U') IS NULL CREATE TABLE dbo.SI_RawFiles (
                DatasetID NVARCHAR(80) NOT NULL PRIMARY KEY, FileContent VARBINARY(MAX) NOT NULL,
                OriginalFileName NVARCHAR(255) NOT NULL)""",
            """IF OBJECT_ID('dbo.SI_ETLRuns','U') IS NULL CREATE TABLE dbo.SI_ETLRuns (
                ProcessingID NVARCHAR(80) NOT NULL PRIMARY KEY, DatasetID NVARCHAR(80) NOT NULL,
                StartedAt NVARCHAR(40) NOT NULL, CompletedAt NVARCHAR(40) NULL, Status NVARCHAR(20) NOT NULL,
                InputRows INT NOT NULL, OutputRows INT NOT NULL, DroppedRows INT NOT NULL,
                WarningRows INT NOT NULL, RunJson NVARCHAR(MAX) NOT NULL)""",
            """IF OBJECT_ID('dbo.SI_ProcessedRecords','U') IS NULL CREATE TABLE dbo.SI_ProcessedRecords (
                ProcessingID NVARCHAR(80) NOT NULL, DatasetID NVARCHAR(80) NOT NULL,
                RowNumber INT NOT NULL, RecordJson NVARCHAR(MAX) NOT NULL,
                CONSTRAINT PK_SI_ProcessedRecords PRIMARY KEY (ProcessingID, RowNumber))""",
        ]
        statements.extend([
            """IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name='UX_SI_ETLRuns_Processing_Dataset' AND object_id=OBJECT_ID('dbo.SI_ETLRuns'))
                CREATE UNIQUE INDEX UX_SI_ETLRuns_Processing_Dataset ON dbo.SI_ETLRuns(ProcessingID, DatasetID)""",
            """IF NOT EXISTS (SELECT 1 FROM sys.foreign_keys WHERE name='FK_SI_RawFiles_Datasets')
                ALTER TABLE dbo.SI_RawFiles ADD CONSTRAINT FK_SI_RawFiles_Datasets
                FOREIGN KEY (DatasetID) REFERENCES dbo.SI_Datasets(DatasetID)""",
            """IF NOT EXISTS (SELECT 1 FROM sys.foreign_keys WHERE name='FK_SI_ETLRuns_Datasets')
                ALTER TABLE dbo.SI_ETLRuns ADD CONSTRAINT FK_SI_ETLRuns_Datasets
                FOREIGN KEY (DatasetID) REFERENCES dbo.SI_Datasets(DatasetID)""",
            """IF NOT EXISTS (SELECT 1 FROM sys.foreign_keys WHERE name='FK_SI_ProcessedRecords_ETLRuns')
                ALTER TABLE dbo.SI_ProcessedRecords ADD CONSTRAINT FK_SI_ProcessedRecords_ETLRuns
                FOREIGN KEY (ProcessingID, DatasetID) REFERENCES dbo.SI_ETLRuns(ProcessingID, DatasetID)""",
        ])
        try:
            with self.engine.begin() as connection:
                for statement in statements:
                    connection.execute(text(statement))
        except Exception as exc:
            raise StorageError(f"Không thể khởi tạo schema SQL Server: {exc}") from exc

    def list_datasets(self) -> list[dict[str, Any]]:
        try:
            with self.engine.connect() as connection:
                rows = connection.execute(text("SELECT MetadataJson FROM dbo.SI_Datasets ORDER BY CreatedAt DESC")).scalars().all()
            return [json.loads(row) for row in rows]
        except Exception as exc:
            raise StorageError(f"Không thể truy vấn dataset SQL Server: {exc}") from exc

    def save_dataset(self, metadata: dict[str, Any], raw_bytes: bytes) -> None:
        try:
            with self.engine.begin() as connection:
                connection.execute(text("INSERT INTO dbo.SI_Datasets (DatasetID,DatasetName,OriginalFileName,FileType,MetadataJson,CreatedAt) VALUES (:id,:name,:filename,:filetype,:metadata,:created)"), {
                    "id": metadata["id"], "name": metadata["name"], "filename": metadata["original_filename"],
                    "filetype": metadata["file_type"], "metadata": json.dumps(metadata, ensure_ascii=False), "created": metadata["created_at"],
                })
                connection.execute(text("INSERT INTO dbo.SI_RawFiles (DatasetID,FileContent,OriginalFileName) VALUES (:id,:content,:filename)"), {
                    "id": metadata["id"], "content": raw_bytes, "filename": metadata["original_filename"],
                })
        except Exception as exc:
            raise StorageError(f"Không thể lưu dataset/Raw Data vào SQL Server: {exc}") from exc

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        try:
            with self.engine.connect() as connection:
                row = connection.execute(text("SELECT MetadataJson FROM dbo.SI_Datasets WHERE DatasetID=:id"), {"id": dataset_id}).scalar_one_or_none()
            if row is None:
                raise StorageError(f"Không tìm thấy dataset {dataset_id}.")
            return json.loads(row)
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Không thể đọc metadata dataset: {exc}") from exc

    def read_raw_bytes(self, dataset_id: str) -> bytes:
        try:
            with self.engine.connect() as connection:
                raw = connection.execute(text("SELECT FileContent FROM dbo.SI_RawFiles WHERE DatasetID=:id"), {"id": dataset_id}).scalar_one_or_none()
            if raw is None:
                raise StorageError("Không tìm thấy Raw Data.")
            raw_bytes = bytes(raw)
            metadata = self.get_dataset(dataset_id)
            expected_hash = metadata.get("raw_file_hash")
            if expected_hash and hashlib.sha256(raw_bytes).hexdigest() != expected_hash:
                raise StorageError(f"Raw Data integrity check failed for dataset {dataset_id}: SHA-256 mismatch.")
            return raw_bytes
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Không thể tải Raw Data: {exc}") from exc

    def update_dataset_mapping(self, dataset_id: str, mapping: dict[str, str | None], sheet_name: str | None = None) -> None:
        metadata = self.get_dataset(dataset_id)
        metadata["column_mapping"] = mapping
        if sheet_name:
            metadata["sheet_name"] = sheet_name
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            with self.engine.begin() as connection:
                connection.execute(text("UPDATE dbo.SI_Datasets SET MetadataJson=:metadata WHERE DatasetID=:id"), {
                    "metadata": json.dumps(metadata, ensure_ascii=False), "id": dataset_id,
                })
        except Exception as exc:
            raise StorageError(f"Không thể cập nhật mapping: {exc}") from exc

    def update_dataset_status(self, dataset_id: str, status: str, processing_id: str | None = None) -> None:
        metadata = self.get_dataset(dataset_id)
        metadata["status"] = status
        if processing_id:
            metadata["last_processing_id"] = processing_id
        metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            with self.engine.begin() as connection:
                connection.execute(text("UPDATE dbo.SI_Datasets SET MetadataJson=:metadata WHERE DatasetID=:id"), {
                    "metadata": json.dumps(metadata, ensure_ascii=False), "id": dataset_id,
                })
        except Exception as exc:
            raise StorageError(f"Không thể cập nhật trạng thái dataset: {exc}") from exc

    def save_etl_run(self, dataset_id: str, run: dict[str, Any], processed_frame: pd.DataFrame | None = None) -> None:
        if str(run.get("dataset_id", dataset_id)) != str(dataset_id):
            raise StorageError("ETL run Dataset ID does not match the target dataset.")
        try:
            # One transaction covers ETL metadata and processed records. A
            # duplicate ProcessingID or row insert failure rolls everything back.
            with self.engine.begin() as connection:
                dataset_exists = connection.execute(
                    text("SELECT 1 FROM dbo.SI_Datasets WHERE DatasetID=:id"), {"id": dataset_id}
                ).first()
                if dataset_exists is None:
                    raise StorageError(f"Không tìm thấy dataset {dataset_id} trong SQL Server.")
                connection.execute(text("INSERT INTO dbo.SI_ETLRuns (ProcessingID,DatasetID,StartedAt,CompletedAt,Status,InputRows,OutputRows,DroppedRows,WarningRows,RunJson) VALUES (:processing,:dataset,:started,:completed,:status,:input,:output,:dropped,:warning,:run)"), {
                    "processing": run["processing_id"], "dataset": dataset_id, "started": run["started_at"],
                    "completed": run.get("completed_at"), "status": run["status"],
                    "input": run.get("input_rows", 0), "output": run.get("output_rows", 0),
                    "dropped": run.get("dropped_rows", 0), "warning": run.get("warning_rows", 0),
                    "run": json.dumps(run, ensure_ascii=False, default=str),
                })
                if processed_frame is not None and not processed_frame.empty:
                    payload = json.loads(processed_frame.to_json(orient="records", date_format="iso", date_unit="s", force_ascii=False))
                    connection.execute(text("INSERT INTO dbo.SI_ProcessedRecords (ProcessingID,DatasetID,RowNumber,RecordJson) VALUES (:processing,:dataset,:row,:record)"), [
                        {"processing": run["processing_id"], "dataset": dataset_id, "row": index + 1,
                         "record": json.dumps(record, ensure_ascii=False, default=str)}
                        for index, record in enumerate(payload)
                    ])
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Không thể lưu kết quả ETL vào SQL Server (transaction rolled back): {exc}") from exc

    def list_etl_runs(self, dataset_id: str) -> list[dict[str, Any]]:
        try:
            with self.engine.connect() as connection:
                rows = connection.execute(text("SELECT RunJson FROM dbo.SI_ETLRuns WHERE DatasetID=:id ORDER BY StartedAt DESC"), {"id": dataset_id}).scalars().all()
            return [json.loads(row) for row in rows]
        except Exception as exc:
            raise StorageError(f"Không thể đọc lịch sử ETL: {exc}") from exc

    def read_processed_frame(self, dataset_id: str, processing_id: str | None = None) -> pd.DataFrame:
        try:
            if processing_id is None:
                with self.engine.connect() as connection:
                    processing_id = connection.execute(text("SELECT TOP 1 ProcessingID FROM dbo.SI_ETLRuns WHERE DatasetID=:id AND Status='SUCCEEDED' ORDER BY StartedAt DESC"), {"id": dataset_id}).scalar_one_or_none()
            if not processing_id:
                raise StorageError("Dataset chưa có ETL run thành công.")
            with self.engine.connect() as connection:
                rows = connection.execute(text("SELECT RecordJson FROM dbo.SI_ProcessedRecords WHERE DatasetID=:dataset AND ProcessingID=:processing ORDER BY RowNumber"), {"dataset": dataset_id, "processing": processing_id}).scalars().all()
            return pd.DataFrame([json.loads(row) for row in rows])
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"Không thể đọc Processed Data: {exc}") from exc
