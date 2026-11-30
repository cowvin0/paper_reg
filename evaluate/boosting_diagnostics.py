"""Verify tree-growth and conditional-refinement convergence separately.

A finite budget-limited ensemble can have converged conditional latency and
NB-dispersion estimates. Neither flag establishes a global likelihood maximum.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from skcure.ensemble import GradientBoostingCure


SCHEMA_VERSION = 2


def _finite_float(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _check_phase(history, *, initial, final, iterations, reported, reason, tol, rtol):
    history = np.asarray(history, dtype=float)
    finite = bool(history.ndim == 1 and history.size and np.isfinite(history).all()
                  and final is not None and np.isfinite(final))
    points = np.r_[initial, history] if initial is not None else history
    changes = np.diff(points)
    rounding = 1e-10 * max(1.0, float(np.max(np.abs(points)))) if finite else 0.0
    decreases = int(np.count_nonzero(changes < -rounding)) if finite else 0
    last_change = float(changes[-1]) if finite and len(changes) else None
    complete = bool(finite and len(changes) and len(history) == iterations)
    final_matches = bool(finite and np.isclose(final, history[-1], rtol=1e-12, atol=1e-10))
    small_gain = bool(complete and last_change >= 0.0 and (
        last_change < tol or
        (rtol > 0 and last_change < rtol * max(abs(points[-2]), abs(points[-1])))
    ))
    verified = bool(reported and reason == "converged" and small_gain
                    and decreases == 0 and final_matches)
    if not finite:
        check_reason = "nonfinite_likelihood"
    elif not complete:
        check_reason = "insufficient_history"
    elif decreases:
        check_reason = "likelihood_decreased"
    elif not final_matches:
        check_reason = "final_likelihood_mismatch"
    elif not reported or reason != "converged":
        check_reason = "estimator_not_converged"
    elif not small_gain:
        check_reason = "tolerance_not_satisfied"
    else:
        check_reason = "verified"
    return dict(verified=verified, finite=finite, complete=complete,
                last_change=last_change, decreases=decreases, reason=check_reason)


def inspect_boosting_fit(model):
    if not isinstance(model, GradientBoostingCure):
        return {}
    history = getattr(model, "loglik_history_", [])
    final = _finite_float(getattr(model, "final_loglik_", None))
    initial_refinement = _finite_float(getattr(model, "initial_refinement_loglik_", None))
    refinement_iterations = int(getattr(model, "n_refinement_iter_", 0))
    refinement_reported = bool(getattr(model, "refinement_converged_", False))
    refinement_reason = getattr(model, "refinement_termination_reason_", "disabled")
    refinement_attempted = bool(refinement_iterations or refinement_reason in {
        "running", "converged", "max_refinement_iter", "failed",
    })
    reported = bool(getattr(model, "converged_", False))
    reason = getattr(model, "termination_reason_", "unknown")
    # After refinement the returned likelihood need not equal the final growth
    # likelihood. The selected pre-refinement checkpoint is its own phase end.
    growth_final = initial_refinement if refinement_attempted else final
    growth = _check_phase(
        history, initial=None, final=growth_final,
        iterations=int(getattr(model, "n_iter_", 0)), reported=reported, reason=reason,
        tol=model.tol, rtol=model.em_rtol,
    )
    refinement = _check_phase(
        getattr(model, "refinement_loglik_history_", []), initial=initial_refinement,
        final=final, iterations=refinement_iterations,
        reported=refinement_reported, reason=refinement_reason,
        tol=model.tol, rtol=model.em_rtol,
    )
    if not refinement_attempted:
        refinement["reason"] = refinement_reason
    elif initial_refinement is None:
        refinement.update(verified=False, finite=False, reason="missing_initial_likelihood")
    optimizer = getattr(model, "optimizer_results_", [])
    failed = [result for result in optimizer if not result.get("success", False)]
    growth_failures = [result for result in failed if result.get("phase") != "refinement"]
    refinement_failures = [result for result in failed if result.get("phase") == "refinement"]
    # A failed optimizer attempt can be followed by a valid fallback update.
    return {
        "convergence_checked": True,
        "converged_reported": reported,
        "convergence_verified": growth["verified"],
        "convergence_check_reason": growth["reason"],
        "convergence_history_complete": growth["complete"],
        "termination_reason": reason,
        "fitted_trees": int(getattr(model, "n_estimators_", 0)),
        "em_iterations": int(getattr(model, "n_iter_", 0)),
        "growth_final_loglik": growth_final,
        "final_loglik": final,
        "last_loglik_change": growth["last_change"],
        "likelihood_finite": bool(growth["finite"] and final is not None
                                  and (not refinement_attempted or refinement["finite"])),
        "likelihood_decreases": growth["decreases"],
        "optimizer_failure_count": len(failed),
        "growth_optimizer_failure_count": len(growth_failures),
        "last_optimizer_failure_count": sum(
            result.get("iteration") == getattr(model, "n_iter_", None)
            for result in growth_failures
        ),
        "refinement_enabled": getattr(model, "max_refinement_iter", 0) > 0,
        "refinement_attempted": refinement_attempted,
        "refinement_converged_reported": refinement_reported,
        "refinement_convergence_verified": refinement["verified"],
        "refinement_check_reason": refinement["reason"],
        "refinement_history_complete": refinement["complete"],
        "refinement_termination_reason": refinement_reason,
        "refinement_iterations": refinement_iterations,
        "initial_refinement_loglik": initial_refinement,
        "refinement_last_loglik_change": refinement["last_change"],
        "refinement_likelihood_decreases": refinement["decreases"],
        "refinement_optimizer_failure_count": len(refinement_failures),
        "last_refinement_optimizer_failure_count": sum(
            result.get("iteration") == refinement_iterations for result in refinement_failures
        ),
    }


def record_inner_fit(records, model, params, fold, *, failed=False):
    if records is None or not isinstance(model, GradientBoostingCure):
        return
    diagnostic = getattr(model, "convergence_diagnostics_", {})
    records.append({"params": dict(params), "fold": int(fold), "fit_failed": failed, **diagnostic})


def _counts(records):
    return {
        "fits": len(records),
        "converged": sum(bool(row.get("convergence_verified")) for row in records),
        "failed": sum(bool(row.get("fit_failed")) for row in records),
        "tree_limited": sum(row.get("termination_reason") == "max_total_estimators" for row in records),
        "iteration_limited": sum(row.get("termination_reason") == "max_em_iter" for row in records),
        "likelihood_decreases": sum(row.get("likelihood_decreases", 0) for row in records),
        "optimizer_failures": sum(row.get("optimizer_failure_count", 0) for row in records),
        "refinement_attempted": sum(bool(row.get("refinement_attempted")) for row in records),
        "refinement_converged": sum(bool(row.get("refinement_convergence_verified")) for row in records),
        "refinement_limited": sum(row.get("refinement_termination_reason") == "max_refinement_iter" for row in records),
        "refinement_failed": sum(row.get("refinement_termination_reason") == "failed" for row in records),
    }


def convergence_result_columns(model, inner_records=()):
    columns = {}
    if isinstance(model, GradientBoostingCure):
        columns.update(getattr(model, "convergence_diagnostics_", {}))
        for column, attribute in (("loglik_history", "loglik_history_"),
                                  ("refinement_loglik_history", "refinement_loglik_history_")):
            columns[column] = json.dumps(
                [float(value) if np.isfinite(value) else None
                 for value in getattr(model, attribute, [])], allow_nan=False,
            )
    if inner_records:
        columns.update({f"inner_{key}": value for key, value in _counts(inner_records).items()})
        by_candidate = {}
        for record in inner_records:
            key = json.dumps(record["params"], sort_keys=True)
            by_candidate.setdefault(key, []).append(record)
        columns["tuning_convergence"] = json.dumps([
            {"params": json.loads(key), **_counts(records)}
            for key, records in by_candidate.items()
        ], sort_keys=True, allow_nan=False)
    return columns


def warn_if_not_converged(model, *, context):
    diagnostic = getattr(model, "convergence_diagnostics_", {})
    if not diagnostic:
        return
    if diagnostic["refinement_enabled"]:
        if diagnostic["refinement_convergence_verified"]:
            return
        if diagnostic["refinement_termination_reason"] == "em_converged" and diagnostic["convergence_verified"]:
            return
        message = (
            f"conditional refinement is unverified; stop={diagnostic['refinement_termination_reason']}, "
            f"check={diagnostic['refinement_check_reason']}, "
            f"iterations={diagnostic['refinement_iterations']}, "
            f"last likelihood change={diagnostic['refinement_last_loglik_change']}"
        )
    elif not diagnostic["convergence_verified"]:
        message = (
            f"boosted fit has no verified EM convergence; stop={diagnostic['termination_reason']}, "
            f"check={diagnostic['convergence_check_reason']}, trees={diagnostic['fitted_trees']}, "
            f"iterations={diagnostic['em_iterations']}, "
            f"last likelihood change={diagnostic['last_loglik_change']}"
        )
    else:
        return
    warnings.warn(
        f"{context}: {message}. Predictions are retained and phase diagnostics are recorded.",
        ConvergenceWarning, stacklevel=2,
    )


def summarize_convergence(frame):
    if "convergence_checked" not in frame:
        return {}
    checked = frame.loc[frame["convergence_checked"].eq(True)]
    summary = {
        "convergence_checked_fits": len(checked),
        "tree_limit_reached": int(checked["termination_reason"].eq("max_total_estimators").sum()),
        "em_limit_reached": int(checked["termination_reason"].eq("max_em_iter").sum()),
        "optimizer_failure_fits": int(checked["optimizer_failure_count"].gt(0).sum()),
        "likelihood_decrease_fits": int(checked["likelihood_decreases"].gt(0).sum()),
        "mean_fitted_trees": float(checked["fitted_trees"].mean()) if len(checked) else None,
    }
    if "refinement_attempted" in checked:
        summary.update(
            refinement_attempted_fits=int(checked["refinement_attempted"].eq(True).sum()),
            refinement_converged_fits=int(checked["refinement_convergence_verified"].eq(True).sum()),
            refinement_limit_reached=int(checked["refinement_termination_reason"].eq("max_refinement_iter").sum()),
            refinement_failed_fits=int(checked["refinement_termination_reason"].eq("failed").sum()),
            refinement_skipped_em_converged=int(checked["refinement_termination_reason"].eq("em_converged").sum()),
            refinement_likelihood_decrease_fits=int(checked["refinement_likelihood_decreases"].gt(0).sum()),
        )
    return summary
