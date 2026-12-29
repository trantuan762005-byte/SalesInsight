from __future__ import annotations

import os
from functools import lru_cache

from src.data.exceptions import StorageError
from src.storage.local_storage import LocalStorage
from src.storage.sqlserver_storage import SQLServerStorage


@lru_cache(maxsize=2)
def get_storage(mode: str | None = None, local_dir: str | None = None, sqlserver_url: str | None = None):
    chosen_mode = (mode or os.getenv("STORAGE_MODE", "local")).strip().lower()
    if chosen_mode == "local":
        return LocalStorage(local_dir or os.getenv("LOCAL_STORAGE_DIR", "data/storage"))
    if chosen_mode in {"sqlserver", "sql_server", "mssql"}:
        url = sqlserver_url or os.getenv("SQLSERVER_URL")
        if not url:
            raise StorageError("STORAGE_MODE=sqlserver nhưng chưa thiết lập SQLSERVER_URL trong file .env.")
        return SQLServerStorage(url)
    raise StorageError(f"STORAGE_MODE không hợp lệ: {chosen_mode}. Chọn local hoặc sqlserver.")
