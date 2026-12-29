from __future__ import annotations
from pathlib import Path
import streamlit as st

def apply_theme() -> None:
    css_path = Path(__file__).resolve().parents[2] / "assets" / "styles.css"
    try:
        css = css_path.read_text(encoding="utf-8")
    except OSError:
        css = ""
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
