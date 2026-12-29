from __future__ import annotations

import pytest

from src.data.exceptions import StorageError
from src.storage.factory import get_storage
from src.storage.local_storage import LocalStorage


def test_local_mode_is_default_and_creates_storage_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("STORAGE_MODE", raising=False)
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "sales-data"))
    get_storage.cache_clear()
    store = get_storage()
    assert isinstance(store, LocalStorage)
    assert (tmp_path / "sales-data" / "datasets").is_dir()
    get_storage.cache_clear()


def test_sqlserver_mode_requires_connection_url():
    with pytest.raises(StorageError, match="SQLSERVER_URL"):
        get_storage("sqlserver", "/tmp/salesinsight-test", "")
