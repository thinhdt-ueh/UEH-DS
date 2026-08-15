"""Helpers to build patsy/statsmodels formula strings from UI picks."""

from __future__ import annotations


def build_formula(dep_var: str, indep_vars: list[str], intercept: bool = True) -> str:
    if not indep_vars:
        rhs = "1"
    else:
        rhs = " + ".join(f'Q("{v}")' for v in indep_vars)
        if not intercept:
            rhs += " - 1"
    return f'Q("{dep_var}") ~ {rhs}'


def build_formula_with_interaction(
    dep_var: str, main_vars: list[str], interaction_pairs: list[tuple[str, str]]
) -> str:
    terms = [f'Q("{v}")' for v in main_vars]
    terms += [f'Q("{a}"):Q("{b}")' for a, b in interaction_pairs]
    rhs = " + ".join(terms) if terms else "1"
    return f'Q("{dep_var}") ~ {rhs}'
