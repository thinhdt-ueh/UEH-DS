"""Common return type for every function in models/*.py.

Deliberately has no Streamlit (or any UI) dependency so model functions stay
plain, independently testable Python (see tests/test_models_smoke.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

CUSTOM_IMPL_NOTICE = (
    "This is a custom implementation built in-house (no dedicated, "
    "widely-vetted Python package exists for this model). Validate results "
    "against Stata/R before using in a publication."
)


@dataclass
class ModelResult:
    title: str
    summary_text: str
    coef_table: pd.DataFrame | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    fitted_model: Any = None
    plots: dict[str, Any] = field(default_factory=dict)
    extra_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    is_custom_implementation: bool = False

    def __post_init__(self) -> None:
        if self.is_custom_implementation and CUSTOM_IMPL_NOTICE not in self.warnings:
            self.warnings.append(CUSTOM_IMPL_NOTICE)
