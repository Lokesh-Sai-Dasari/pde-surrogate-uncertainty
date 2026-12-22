"""Two baselines that need no neural network, to put the surrogate in context."""

import numpy as np

from .solver import solve_darcy


def mean_solution_baseline(train_u, count):
    """Predict the average training solution for every input (ignores the input)."""
    mean_field = train_u.mean(axis=0, dtype=np.float64).astype(np.float32)
    return np.broadcast_to(mean_field, (count,) + mean_field.shape)


def uniform_rock_baseline(a):
    """Pretend each rock sample is uniform, with its geometric-mean permeability.

    For constant permeability c the solution is u1 / c, where u1 is the solution
    for permeability 1, so this costs one solve in total plus a division per
    sample. The geometric mean is the textbook effective permeability of a 2D
    log-normal medium, which makes this a fair "cheap physics" baseline.
    """
    n = a.shape[-1]
    unit_solution = solve_darcy(np.ones((n, n)))
    geometric_mean = np.exp(np.log(a.astype(np.float64)).mean(axis=(1, 2)))
    return (unit_solution[None] / geometric_mean[:, None, None]).astype(np.float32)
