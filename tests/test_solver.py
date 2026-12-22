"""Checks that the finite-volume solver really solves the Darcy equation."""

import numpy as np
import pytest

from darcy_uq.solver import (assemble_matrix, convergence_study, series_solution_constant,
                             solve_darcy)


def test_manufactured_solution_converges_at_second_order():
    """Doubling the grid must cut the error by about 4 (order of accuracy 2)."""
    study = convergence_study((16, 32, 64, 128))
    errors, orders = study["relative_l2_errors"], study["observed_orders"]
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    for order in orders:
        assert 1.9 < order < 2.1
    assert errors[-1] < 2e-4


def test_constant_permeability_matches_series_solution():
    """With a = 1 and f = 1 the exact answer is a known sine series."""
    errors = []
    for n in (32, 64):
        exact = series_solution_constant(n)
        numeric = solve_darcy(np.ones((n, n)))
        errors.append(np.linalg.norm(numeric - exact) / np.linalg.norm(exact))
    assert errors[1] < 1e-3
    assert 3.5 < errors[0] / errors[1] < 4.5        # second order here too
    # Peak pressure of this classic problem is about 0.0737.
    assert abs(series_solution_constant(65).max() - 0.07367) < 1e-4


def test_matrix_is_symmetric_with_positive_diagonal():
    rng = np.random.default_rng(0)
    matrix = assemble_matrix(np.exp(rng.standard_normal((12, 12))))
    assert abs(matrix - matrix.T).max() < 1e-9
    assert (matrix.diagonal() > 0).all()


def test_doubling_permeability_halves_pressure():
    """The equation is linear in 1/a for a uniform rescaling of a."""
    rng = np.random.default_rng(1)
    a = np.exp(rng.standard_normal((16, 16)))
    assert np.allclose(solve_darcy(2.0 * a), 0.5 * solve_darcy(a), rtol=1e-10)


def test_pressure_is_positive_inside():
    """A positive source with zero boundary pressure gives positive pressure."""
    rng = np.random.default_rng(2)
    assert (solve_darcy(np.exp(rng.standard_normal((16, 16)))) > 0).all()


def test_non_positive_permeability_is_rejected():
    a = np.ones((8, 8))
    a[3, 3] = 0.0
    with pytest.raises(ValueError):
        solve_darcy(a)
