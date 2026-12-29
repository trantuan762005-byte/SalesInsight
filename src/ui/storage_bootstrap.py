from __future__ import annotations

import streamlit as st

from src.data.exceptions import StorageError
from src.storage.factory import get_storage


def initialize_storage() -> None:
    """Initialize a cached storage adapter and load only lightweight dataset metadata."""
    if st.session_state.get("storage_initialized"):
        return
    try:
        storage = get_storage()
        datasets = storage.list_datasets()
        st.session_state.storage_backend = storage
        st.session_state.datasets = datasets
        st.session_state.datasets_loaded = True
        st.session_state.storage_error = None
    except StorageError as exc:
        st.session_state.storage_backend = None
        st.session_state.storage_error = str(exc)
    st.session_state.storage_initialized = True
