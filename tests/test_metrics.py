"""Metric functions checked against numbers worked out by hand."""

import numpy as np
import pytest

from darcy_uq import metrics
from darcy_uq.baselines import mean_solution_baseline, uniform_rock_baseline
from darcy_uq.solver import solve_darcy


def test_relative_l2_error():
    truth = np.ones((2, 3, 3))
    prediction = np.stack([1.1 * np.ones((3, 3)), np.zeros((3, 3))])
    assert np.allclose(metrics.relative_l2_error(prediction, truth), [0.1, 1.0])


def test_summarize():
    assert metrics.summarize([1.0, 2.0, 6.0]) == {"mean": 3.0, "median": 2.0}


def test_spearman_correlation():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.spearman_correlation(x, x**3) == pytest.approx(1.0)
    assert metrics.spearman_correlation(x, -x) == pytest.approx(-1.0)


def test_worst_case_capture():
    errors = np.arange(1.0, 11.0)                    # the two worst cases are the last two
    assert metrics.worst_case_capture(errors, errors, 0.2) == 1.0
    assert metrics.worst_case_capture(errors, -errors, 0.2) == 0.0
    one_of_two = np.array([0, 0, 0, 0, 0, 0, 0, 9, 0, 8.0])   # flags cases 7 and 9
    assert metrics.worst_case_capture(errors, one_of_two, 0.2) == 0.5


def test_auroc():
    assert metrics.auroc([1, 2], [3, 4]) == 1.0
    assert metrics.auroc([3, 4], [1, 2]) == 0.0
    assert metrics.auroc([1, 3], [2, 4]) == 0.75      # 3 of the 4 pairs are ordered correctly
    assert metrics.auroc([5, 5], [5, 5]) == 0.5       # ties count half


def test_selective_prediction():
    errors = [0.1, 0.2, 0.3, 0.4]
    uncertainty = [1.0, 2.0, 4.0, 3.0]               # most uncertain: case 2, then case 3
    rows = metrics.selective_prediction(errors, uncertainty, [0.0, 0.25, 0.5],
                                        solver_seconds=1.0, surrogate_seconds=0.01)
    nothing, quarter, half = rows

    assert nothing["hybrid_mean_error"] == pytest.approx(0.25)
    assert nothing["speedup_vs_solver"] == pytest.approx(100.0)

    # Defer case 2 (error 0.3): the others add up to 0.7 over 4 cases.
    assert quarter["deferred_cases"] == 1
    assert quarter["hybrid_mean_error"] == pytest.approx(0.175)
    assert quarter["retained_mean_error"] == pytest.approx(0.7 / 3)
    assert quarter["random_hybrid_mean_error"] == pytest.approx(0.1875)
    assert quarter["oracle_hybrid_mean_error"] == pytest.approx(0.15)   # oracle drops 0.4
    assert quarter["seconds_per_sample"] == pytest.approx(0.26)
    assert quarter["speedup_vs_solver"] == pytest.approx(1.0 / 0.26)

    assert half["hybrid_mean_error"] == pytest.approx(0.075)
    assert half["retained_mean_error"] == pytest.approx(0.15)
    assert half["oracle_hybrid_mean_error"] == pytest.approx(0.075)


def test_uniform_rock_baseline_is_exact_for_uniform_rock():
    a = np.full((2, 12, 12), 2.0, dtype=np.float32)
    exact = solve_darcy(a[0])
    assert np.allclose(uniform_rock_baseline(a), exact[None], rtol=1e-5)


def test_mean_solution_baseline():
    train_u = np.stack([np.zeros((4, 4)), 2.0 * np.ones((4, 4))]).astype(np.float32)
    prediction = mean_solution_baseline(train_u, count=5)
    assert prediction.shape == (5, 4, 4) and np.allclose(prediction, 1.0)
