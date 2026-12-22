"""Checks on the statistics of the random permeability fields."""

import numpy as np

from darcy_uq.data import sample_rng
from darcy_uq.fields import (IN_DISTRIBUTION, OUT_OF_DISTRIBUTION, FieldFamily,
                             gaussian_random_field, sample_permeability)


def _many_fields(corr_len_x, corr_len_y, n=32, count=300):
    rng = np.random.default_rng(0)
    return np.stack([gaussian_random_field(n, corr_len_x, corr_len_y, rng) for _ in range(count)])


def test_field_has_zero_mean_and_unit_variance():
    fields = _many_fields(0.125, 0.125)
    assert abs(fields.mean()) < 0.05
    assert abs(fields.var() - 1.0) < 0.1


def test_correlation_at_one_correlation_length():
    """Covariance at a distance of one correlation length should be exp(-1/2)."""
    fields = _many_fields(0.125, 0.125)          # 0.125 is exactly 4 cells on a 32 grid
    along_x = np.mean(fields[:, :-4, :] * fields[:, 4:, :])
    along_y = np.mean(fields[:, :, :-4] * fields[:, :, 4:])
    assert abs(along_x - np.exp(-0.5)) < 0.06
    assert abs(along_y - np.exp(-0.5)) < 0.06


def test_field_is_not_periodic():
    """Opposite edges should be unrelated (we crop from a larger periodic field)."""
    fields = _many_fields(0.125, 0.125)
    across_the_domain = np.mean(fields[:, 0, :] * fields[:, -1, :])
    assert abs(across_the_domain) < 0.1


def test_anisotropic_field_is_stretched_along_x():
    fields = _many_fields(0.4, 0.05)
    along_x = np.mean(fields[:, :-4, :] * fields[:, 4:, :])
    along_y = np.mean(fields[:, :, :-4] * fields[:, :, 4:])
    assert along_x > 0.9 and along_y < 0.2


def test_log_permeability_spread_matches_sigma():
    family = FieldFamily("test", 0.125, 0.125, sigma=2.0)
    rng = np.random.default_rng(3)
    log_a = np.log(np.stack([sample_permeability(family, 32, rng) for _ in range(300)]))
    assert abs(log_a.std() - 2.0) < 0.15


def test_two_phase_field_has_exactly_two_values():
    family = next(f for f in OUT_OF_DISTRIBUTION if f.two_phase)
    a = sample_permeability(family, 32, np.random.default_rng(4))
    assert np.allclose(np.unique(np.log(a)), [-family.log_contrast, family.log_contrast])


def test_same_seed_same_field_and_different_index_different_field():
    first = sample_permeability(IN_DISTRIBUTION, 16, sample_rng(1000, 7))
    again = sample_permeability(IN_DISTRIBUTION, 16, sample_rng(1000, 7))
    other_index = sample_permeability(IN_DISTRIBUTION, 16, sample_rng(1000, 8))
    other_seed = sample_permeability(IN_DISTRIBUTION, 16, sample_rng(3000, 7))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other_index)
    assert not np.array_equal(first, other_seed)


def test_out_of_distribution_families_really_differ_from_training_family():
    def recipe(family):
        return (family.corr_len_x, family.corr_len_y, family.sigma, family.two_phase)
    assert len(OUT_OF_DISTRIBUTION) >= 2
    for family in OUT_OF_DISTRIBUTION:
        assert recipe(family) != recipe(IN_DISTRIBUTION)
