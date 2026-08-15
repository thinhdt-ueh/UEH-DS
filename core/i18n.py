"""Minimal English/Vietnamese switcher.

Usage: `t("English text", "Văn bản tiếng Việt")` returns whichever matches
the current language. No central key file to keep in sync — the two
strings live right next to each other at the call site.

The language itself is stored under LANG_STATE_KEY, a plain session_state
entry decoupled from the switcher widget's own key. Streamlit's
st.navigation resets widget-keyed state whenever the user switches to a
different st.Page, so the widget's own persistence can't be relied on
across pages — LANG_STATE_KEY is what actually survives navigation, and the
widget re-reads it via `default=` on every rerun.
"""

from __future__ import annotations

import streamlit as st

LANG_STATE_KEY = "ueh_ds_lang"
LANG_WIDGET_KEY = "ueh_ds_lang_widget"
EN_LABEL = "English"
VI_LABEL = "Tiếng Việt"


def get_lang() -> str:
    return st.session_state.get(LANG_STATE_KEY, "en")


def t(en: str, vi: str) -> str:
    return vi if get_lang() == "vi" else en


def _on_change() -> None:
    choice = st.session_state.get(LANG_WIDGET_KEY)
    st.session_state[LANG_STATE_KEY] = "vi" if choice == VI_LABEL else "en"


def render_language_switcher() -> None:
    current_default = VI_LABEL if get_lang() == "vi" else EN_LABEL
    st.segmented_control(
        "Language",
        options=[EN_LABEL, VI_LABEL],
        default=current_default,
        key=LANG_WIDGET_KEY,
        label_visibility="collapsed",
        on_change=_on_change,
    )
