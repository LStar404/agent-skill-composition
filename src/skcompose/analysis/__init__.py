"""Statistical analysis of skill-composition rollouts.

See :mod:`skcompose.analysis.stats` for the coding and sign conventions that
every downstream analysis relies on.
"""

from __future__ import annotations

from .stats import (
    DesignMatrix,
    build_columns,
    filter_rollouts,
    fit_logit_irls,
    fit_ols,
    interaction_names,
    load_rollouts,
    mobius_coefficients,
    to_matrix,
)

__all__ = [
    "DesignMatrix",
    "build_columns",
    "filter_rollouts",
    "fit_logit_irls",
    "fit_ols",
    "interaction_names",
    "load_rollouts",
    "mobius_coefficients",
    "to_matrix",
]
