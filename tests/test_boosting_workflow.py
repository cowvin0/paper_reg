"""Exercise boosted cure models through the real simulation and clinical paths."""

import json

import numpy as np
import pytest
from skcure.ensemble import GradientBoostingCure

from scripts import run_melanoma_experiment as melanoma
from scripts import run_pcm_experiment as pcm


def test_refined_outputs_are_separate_and_plot_table_defaults_match():
    from scripts import create_clinical_performance_tables, create_simulation_tables
    from scripts import create_paired_plot_1_2_3_methods, recover_cure_surfaces_figure
    from scripts import melanoma_plot_utils, run_simulation_pilot
    assert pcm.OUTPUT_DIR.name == "gradient_boosting_refined"
    assert pcm.OUTPUT_DIR == create_simulation_tables.RESULTS_DIR
    assert pcm.OUTPUT_DIR == create_paired_plot_1_2_3_methods.RESULTS_DIR
    assert pcm.OUTPUT_DIR == recover_cure_surfaces_figure.RESULTS_DIR
    assert melanoma.OUTPUT_DIR == melanoma_plot_utils.RESULTS_DIR
    assert melanoma.OUTPUT_DIR == create_clinical_performance_tables.MELANOMA_RESULTS_DIR
    assert melanoma.OUTPUT_DIR.name == "gradient_boosting_refined"
    assert run_simulation_pilot.OUTPUT_DIR.name == "gradient_boosting_grid27_refined"


@pytest.mark.parametrize("name,law", [
    ("boosting_poisson", "poisson"), ("boosting_bn", "negative_binomial"),
])
def test_boosted_count_models_replace_kernel_models(name, law):
    for runner in (pcm, melanoma):
        model = runner.MODELS[name]()
        assert isinstance(model, GradientBoostingCure)
        assert model.latent_distribution == law
        assert model.phi is None
        assert model.random_state == runner.MASTER_SEED
        assert model.max_total_estimators == 1000
        assert model.max_refinement_iter == 1000
        assert set(runner.MODELS) == {
            "boosting_poisson", "boosting_bn", "spline_poisson", "spline_bn",
            "mixture_cure", "promotion_time",
        }
        assert all(cell["kernel"] is None for cell in runner.build_experiments())


SMALL_GRID = [{
    "learning_rate": 0.1, "max_depth": 1, "n_estimators": 2,
    "max_total_estimators": 4, "max_em_iter": 2, "min_samples_leaf": 5,
}]


@pytest.mark.parametrize("name", ["boosting_poisson", "boosting_bn"])
def test_pcm_boosting_fits_with_nested_tuning_and_surface_diagnostics(monkeypatch, name):
    monkeypatch.setattr(pcm, "N_REPLICATIONS", 1)
    monkeypatch.setattr(pcm, "INNER_GRID_POINTS", 6)
    monkeypatch.setattr(pcm, "OUTER_GRID_POINTS", 8)
    monkeypatch.setattr(pcm, "parameter_grid", lambda *args: [*SMALL_GRID, {**SMALL_GRID[0], "max_depth": 2}])
    results, diagnostic = pcm.run_experiment(
        name, n=100, method=1, generating_distribution="negative_binomial",
        generating_phi=0.25, kernel=None,
    )
    assert results.status.tolist() == ["ok"], results.error.tolist()
    assert results.model.tolist() == [name]
    assert np.isfinite(results[["test_ibs", "test_cindex", "cure_rmse", "best_inner_ibs"]]).all().all()
    if name == "boosting_bn":
        assert results.fitted_phi.iloc[0] > 0
    assert results.inner_fits.tolist() == [4]
    assert results.inner_converged.tolist() == [0]
    assert results.termination_reason.tolist() == ["max_total_estimators"]
    assert not results.converged.any()
    assert not results.convergence_verified.any()
    assert results.refinement_convergence_verified.tolist() == [True]
    assert results.inner_refinement_attempted.tolist() == [4]
    assert results.inner_refinement_converged.tolist() == [4]
    history = json.loads(results.loglik_history.iloc[0])
    assert results.last_loglik_change.iloc[0] == pytest.approx(history[-1] - history[-2])
    assert len(json.loads(results.tuning_convergence.iloc[0])) == 2
    assert np.any(np.abs(results[["fitted_a", "fitted_d", "fitted_p"]].to_numpy() - 1) > 1e-8)
    summary = pcm.summarize_monte_carlo(results).iloc[0]
    assert summary.tree_limit_reached == 1
    assert summary.converged_replications == 0
    assert summary.refinement_converged_fits == 1
    assert diagnostic["predicted_cure_surface"].shape == (1, 41 ** 2)
    assert diagnostic["predicted_survival_test"].shape == (1, 30, 8)


@pytest.mark.parametrize("name", ["boosting_poisson", "boosting_bn"])
def test_clinical_boosting_saves_valid_predictions_and_reusable_checkpoint(monkeypatch, tmp_path, name):
    from scripts.melanoma_plot_utils import construct_outer_splits

    monkeypatch.setattr(melanoma, "BOOSTING_PARAMETER_GRID", SMALL_GRID)
    monkeypatch.setattr(melanoma, "N_INNER_SPLITS", 2)
    monkeypatch.setattr(melanoma, "INNER_GRID_POINTS", 6)
    monkeypatch.setattr(melanoma, "OUTER_GRID_POINTS", 8)
    df = melanoma.load_melanoma()
    train, test = construct_outer_splits(df, n_splits=1)[0]
    checkpoint, archive = tmp_path / "split.json", tmp_path / "split.npz"
    row = melanoma.run_outer_split_worker(df, name, None, 0, train, test, checkpoint, archive)
    assert row["status"] == "ok", row.get("error")
    assert row["tuning_method"] == "grid"
    assert np.isfinite(row["integrated_brier"])
    assert np.isfinite(row["uno_c_index"])
    assert row["convergence_checked"]
    assert not row["converged"]
    assert row["termination_reason"] == "max_total_estimators"
    assert row["inner_fits"] == 2
    assert row["inner_converged"] == 0
    assert row["refinement_convergence_verified"]
    assert row["refinement_iterations"] > 0
    assert row["inner_refinement_converged"] == 2
    assert row["final_loglik"] >= row["initial_refinement_loglik"]
    assert len(json.loads(row["tuning_convergence"])) == 1
    with np.load(archive, allow_pickle=False) as predictions:
        assert predictions["survival_test"].shape == (62, 8)
        assert predictions["cure_probability_test"].shape == (62,)
        assert str(predictions["model_name"].item()) == name
        assert len(predictions["model_refinement_loglik_history_"]) == row["refinement_iterations"]
        np.testing.assert_array_equal(predictions["test_indices"], test)
    args = dict(split_index=0, model_name=name, kernel=None,
                train_hash=melanoma.index_hash(train), test_hash=melanoma.index_hash(test))
    assert melanoma.load_valid_checkpoint(checkpoint, **args) is not None
    monkeypatch.setattr(melanoma, "BOOSTING_PARAMETER_GRID", [{**SMALL_GRID[0], "max_depth": 2}])
    assert melanoma.load_valid_checkpoint(checkpoint, **args) is None


def test_melanoma_failure_is_checkpointed_without_obsolete_kernel_names(monkeypatch, tmp_path):
    from scripts.melanoma_plot_utils import construct_outer_splits

    def fail(*args, **kwargs):
        raise ValueError("deliberate tuning failure")

    monkeypatch.setattr(melanoma, "tune_model", fail)
    frame = melanoma.load_melanoma()
    train, test = construct_outer_splits(frame, n_splits=1)[0]
    checkpoint = tmp_path / "failed.json"
    row = melanoma.run_outer_split_worker(
        frame, "boosting_poisson", None, 0, train, test, checkpoint, tmp_path / "missing.npz",
    )
    assert row["status"] == "failed"
    assert row["tuning_method"] == "grid"
    assert "deliberate tuning failure" in row["failure_reason"]
    assert json.loads(checkpoint.read_text())["status"] == "failed"


def test_melanoma_entrypoint_prints_expanded_boosting_grid(monkeypatch, tmp_path, capsys):
    import pandas as pd

    monkeypatch.setenv("PBS_ARRAY_INDEX", "0")
    monkeypatch.setattr(melanoma, "get_worker_count", lambda: 1)
    monkeypatch.setattr(melanoma, "run_experiment", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(melanoma, "save_results", lambda *args: (tmp_path / "splits", tmp_path / "summary", {}))
    monkeypatch.setattr(melanoma.reporting, "print_clinical_completion", lambda *args: None)
    melanoma.main()
    output = capsys.readouterr().out
    assert "Candidates per outer split: 27" in output
    assert "Trees per EM M-step are tuned" in output
