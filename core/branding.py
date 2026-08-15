"""Shared branding: logo, page header (with language switcher) and footer,
applied on every page.

Edit `footer.html` at the project root to change the footer — it is read
and injected as-is, no code changes needed.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from core.i18n import render_language_switcher, t

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo-ueh-deparment-blue.png"
FOOTER_PATH = PROJECT_ROOT / "footer.html"


def apply_logo() -> None:
    if LOGO_PATH.exists():
        st.logo(str(LOGO_PATH), size="large")


def page_header(en_title: str, vi_title: str) -> None:
    """Logo + page title + EN/VI language switcher, top-right aligned."""
    apply_logo()
    title_col, lang_col = st.columns([10, 2])
    with lang_col:
        render_language_switcher()
    with title_col:
        st.title(t(en_title, vi_title))


def render_footer() -> None:
    if FOOTER_PATH.exists():
        st.markdown(FOOTER_PATH.read_text(encoding="utf-8"), unsafe_allow_html=True)
