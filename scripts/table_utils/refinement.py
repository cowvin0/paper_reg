"""Read conditional-refinement diagnostics without importing estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd


REFINEMENT_COLUMNS = frozenset({
    "refinement_enabled", "refinement_attempted", "refinement_convergence_verified",
    "refinement_iterations", "refinement_termination_reason",
})


def validate_refinement(frame, path, parse_boolean):
    """Accept historical CSVs, but reject partial or inconsistent new metadata."""
    present = REFINEMENT_COLUMNS.intersection(frame.columns)
    if not present:
        return
    missing = REFINEMENT_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing refinement columns: {', '.join(sorted(missing))}.")
    successful = frame["status"].eq("ok")
    for column in ("refinement_enabled", "refinement_attempted", "refinement_convergence_verified"):
        frame[column] = pd.array([parse_boolean(value, path) for value in frame[column]], dtype="boolean")
        if frame.loc[successful, column].isna().any():
            raise ValueError(f"{path}: successful fits have missing {column}.")
    iterations = pd.to_numeric(frame["refinement_iterations"], errors="raise")
    values = iterations.loc[successful]
    if (~np.isfinite(values) | (values < 0) | (values % 1 != 0)).any():
        raise ValueError(f"{path}: invalid refinement_iterations for successful fits.")
    frame["refinement_iterations"] = iterations
    verified = successful & frame["refinement_convergence_verified"].fillna(False)
    supported = (
        frame["refinement_enabled"].fillna(False)
        & frame["refinement_attempted"].fillna(False)
        & frame["refinement_iterations"].gt(0)
        & frame["refinement_termination_reason"].eq("converged")
    )
    if (verified & ~supported).any():
        raise ValueError(f"{path}: conditional convergence has inconsistent refinement metadata.")


def refinement_counts(frame):
    if not REFINEMENT_COLUMNS.issubset(frame.columns):
        return None
    successful = frame["status"].eq("ok")
    attempted = successful & frame["refinement_attempted"].fillna(False)
    return {
        "refinement_attempted": int(attempted.sum()),
        "refinement_converged": int((attempted & frame["refinement_convergence_verified"].fillna(False)).sum()),
        "refinement_limited": int((attempted & frame["refinement_termination_reason"].eq("max_refinement_iter")).sum()),
    }
