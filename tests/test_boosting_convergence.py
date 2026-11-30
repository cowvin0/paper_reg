"""Numerical evidence must support a reported EM convergence flag."""

import numpy as np
import pandas as pd
import pytest
from skcure.ensemble import GradientBoostingCure

from evaluate.boosting_diagnostics import (
    inspect_boosting_fit, summarize_convergence, warn_if_not_converged,
    convergence_result_columns,
)
from evaluate.util_cross_validation import fit_cure_model


def _model(history, *, reason="converged", reported=True):
    model = GradientBoostingCure()
    model.loglik_history_ = history
    model.final_loglik_ = history[-1]
    model.n_iter_ = len(history)
    model.n_estimators_ = 50
    model.termination_reason_ = reason
    model.converged_ = reported
    model.optimizer_results_ = []
    return model


def test_small_nonnegative_improvement_verifies_convergence():
    diagnostic = inspect_boosting_fit(_model([-10.0, -9.0, -9.0 + 5e-7]))
    assert diagnostic["convergence_verified"]
    assert diagnostic["last_loglik_change"] == pytest.approx(5e-7)
    assert diagnostic["likelihood_decreases"] == 0


@pytest.mark.parametrize("reason", ["max_total_estimators", "max_em_iter", "validation_early_stopping"])
def test_capacity_iteration_and_validation_stops_are_not_convergence(reason):
    diagnostic = inspect_boosting_fit(_model([-10, -9, -8.5], reason=reason, reported=False))
    assert not diagnostic["convergence_verified"]
    assert diagnostic["termination_reason"] == reason


@pytest.mark.parametrize("history", [
    [-10, -9, -8.5],       # improvement still exceeds tolerance
    [-10, -9, -9.1],      # decreasing final likelihood
    [-10, -11, -11+5e-7], # earlier material decrease
    [-10],               # initial likelihood is not recorded by the estimator
])
def test_estimator_flag_alone_is_insufficient(history):
    diagnostic = inspect_boosting_fit(_model(history))
    assert diagnostic["converged_reported"]
    assert not diagnostic["convergence_verified"]


def test_relative_criterion_is_checked_when_configured():
    model = _model([-1000.0, -999.0, -998.99])
    model.em_rtol = 1e-4
    assert inspect_boosting_fit(model)["convergence_verified"]


def test_optimizer_attempt_failures_are_reported_separately_from_em_criterion():
    model = _model([-10.0, -9.0, -9.0+5e-7])
    model.optimizer_results_ = [{"success": False, "iteration": 1}, {"success": True, "iteration": 3}]
    diagnostic = inspect_boosting_fit(model)
    assert diagnostic["convergence_verified"]
    assert diagnostic["optimizer_failure_count"] == 1
    assert diagnostic["last_optimizer_failure_count"] == 0


def test_returned_model_must_match_recorded_final_likelihood():
    model = _model([-10.0, -9.0, -9.0+5e-7])
    model.final_loglik_ = -12.0
    assert not inspect_boosting_fit(model)["convergence_verified"]


def test_nonfinite_history_is_rejected_after_fit(monkeypatch):
    model = _model([-10, np.nan])
    monkeypatch.setattr(model, "fit", lambda X, y: model)
    with pytest.raises(FloatingPointError, match="likelihood history"):
        fit_cure_model(model, np.zeros((2, 1)), [1, 2], [1, 0])


def test_stopping_summary_keeps_capped_fits_distinct_from_converged_fits():
    diagnostics = [
        inspect_boosting_fit(_model([-10, -9], reason="max_total_estimators", reported=False)),
        inspect_boosting_fit(_model([-10, -9, -9+5e-7])),
    ]
    summary = summarize_convergence(pd.DataFrame(diagnostics))
    assert summary["convergence_checked_fits"] == 2
    assert summary["tree_limit_reached"] == 1
    assert summary["em_limit_reached"] == 0


def _refined_model():
    model = _model([-10.0, -9.0, -8.0], reason="max_total_estimators", reported=False)
    model.max_refinement_iter = 1000
    model.initial_refinement_loglik_ = -8.0
    model.refinement_loglik_history_ = [-7.5, -7.5 + 5e-7]
    model.n_refinement_iter_ = 2
    model.refinement_converged_ = True
    model.refinement_termination_reason_ = "converged"
    model.final_loglik_ = model.refinement_loglik_history_[-1]
    return model


def test_conditional_convergence_does_not_relabel_tree_growth(recwarn):
    model = _refined_model()
    diagnostic = inspect_boosting_fit(model)
    assert not diagnostic["converged_reported"]
    assert not diagnostic["convergence_verified"]
    assert diagnostic["convergence_check_reason"] == "estimator_not_converged"
    assert diagnostic["refinement_converged_reported"]
    assert diagnostic["refinement_convergence_verified"]
    assert diagnostic["refinement_last_loglik_change"] == pytest.approx(5e-7)
    assert diagnostic["growth_final_loglik"] == -8
    assert diagnostic["final_loglik"] != -8
    model.convergence_diagnostics_ = diagnostic
    warn_if_not_converged(model, context="test")
    assert not recwarn


def test_one_refinement_step_has_an_independent_initial_likelihood():
    model = _refined_model()
    model.refinement_loglik_history_ = [-8.0 + 5e-7]
    model.final_loglik_ = model.refinement_loglik_history_[-1]
    model.n_refinement_iter_ = 1
    assert inspect_boosting_fit(model)["refinement_convergence_verified"]


@pytest.mark.parametrize("damage", ["decrease", "large_gain", "missing_initial", "final_mismatch"])
def test_refinement_flag_requires_its_own_numerical_evidence(damage):
    model = _refined_model()
    if damage == "decrease":
        model.refinement_loglik_history_ = [-8.5, -8.5+5e-7]
        model.final_loglik_ = model.refinement_loglik_history_[-1]
    elif damage == "large_gain":
        model.refinement_loglik_history_ = [-7.5, -7.0]
        model.final_loglik_ = -7.0
    elif damage == "missing_initial":
        model.initial_refinement_loglik_ = None
    else:
        model.final_loglik_ = -9.0
    assert not inspect_boosting_fit(model)["refinement_convergence_verified"]


def test_refinement_budget_warning_is_distinct_from_growth_warning():
    from sklearn.exceptions import ConvergenceWarning
    model = _refined_model()
    model.refinement_converged_ = False
    model.refinement_termination_reason_ = "max_refinement_iter"
    model.convergence_diagnostics_ = inspect_boosting_fit(model)
    with pytest.warns(ConvergenceWarning, match="conditional refinement is unverified"):
        warn_if_not_converged(model, context="test")


def test_refinement_skipped_after_verified_growth_is_not_a_failure(recwarn):
    model = _model([-10, -9, -9+5e-7])
    model.max_refinement_iter = 1000
    model.refinement_termination_reason_ = "em_converged"
    diagnostic = inspect_boosting_fit(model)
    assert diagnostic["convergence_verified"]
    assert not diagnostic["refinement_attempted"]
    assert not diagnostic["refinement_convergence_verified"]
    model.convergence_diagnostics_ = diagnostic
    warn_if_not_converged(model, context="test")
    assert not recwarn


def test_refinement_is_checked_after_an_earlier_validation_checkpoint():
    model = _refined_model()
    model.termination_reason_ = "validation_early_stopping"
    model.best_iteration_ = 1
    model.initial_refinement_loglik_ = -10
    model.refinement_loglik_history_ = [-9.5, -9.5+5e-7]
    model.final_loglik_ = model.refinement_loglik_history_[-1]
    diagnostic = inspect_boosting_fit(model)
    assert not diagnostic["convergence_verified"]
    assert diagnostic["refinement_convergence_verified"]
    assert diagnostic["likelihood_finite"]


def test_optimizer_failures_are_attributed_to_their_training_phase():
    model = _refined_model()
    model.optimizer_results_ = [
        {"success": False, "iteration": 3},
        {"success": False, "iteration": 3, "phase": "refinement"},
        {"success": False, "iteration": 2, "phase": "refinement"},
    ]
    diagnostic = inspect_boosting_fit(model)
    assert diagnostic["optimizer_failure_count"] == 3
    assert diagnostic["last_optimizer_failure_count"] == 1
    assert diagnostic["refinement_optimizer_failure_count"] == 2
    assert diagnostic["last_refinement_optimizer_failure_count"] == 1


def test_refinement_failures_retain_diagnostics_when_fit_raises(monkeypatch):
    model = _refined_model()
    model.refinement_termination_reason_ = "failed"
    def fail(X, y):
        raise FloatingPointError("refinement failed")
    monkeypatch.setattr(model, "fit", fail)
    with pytest.raises(FloatingPointError, match="refinement failed"):
        fit_cure_model(model, np.zeros((2, 1)), [1, 2], [1, 0])
    assert model.convergence_diagnostics_["refinement_termination_reason"] == "failed"


def test_csv_histories_and_summaries_keep_both_stopping_states():
    import json
    model = _refined_model()
    model.convergence_diagnostics_ = inspect_boosting_fit(model)
    columns = convergence_result_columns(model)
    assert json.loads(columns["loglik_history"])[-1] == -8
    assert json.loads(columns["refinement_loglik_history"])[-1] == model.final_loglik_
    summary = summarize_convergence(pd.DataFrame([columns]))
    assert summary["tree_limit_reached"] == 1
    assert summary["refinement_attempted_fits"] == 1
    assert summary["refinement_converged_fits"] == 1
