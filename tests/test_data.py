"""Checks on dataset generation: reproducible, cached, and free of leakage."""

import numpy as np

from darcy_uq.data import DatasetSpec, build_datasets, count_shared_samples
from darcy_uq.fields import IN_DISTRIBUTION
from darcy_uq.pipeline import DATASET_SEEDS, dataset_specs
from darcy_uq.solver import solve_darcy

N = 16


def test_generation_is_reproducible_cached_and_leak_free(tmp_path):
    train = DatasetSpec("train", IN_DISTRIBUTION, 12, seed=1000)
    test = DatasetSpec("test", IN_DISTRIBUTION, 12, seed=3000)

    two_workers = build_datasets([train, test], N, tmp_path / "two", workers=2, log=lambda m: None)
    one_worker = build_datasets([train], N, tmp_path / "one", workers=1, log=lambda m: None)

    # Same seed gives the same data, no matter how many processes made it.
    assert np.array_equal(two_workers["train"]["a"], one_worker["train"]["a"])
    assert np.array_equal(two_workers["train"]["u"], one_worker["train"]["u"])

    # The stored pressure really is the solver's answer for the stored permeability.
    a, u = two_workers["train"]["a"][5], two_workers["train"]["u"][5]
    assert np.allclose(solve_darcy(a), u, rtol=1e-4)

    # Different seeds share no sample; the check does fire on identical data.
    assert count_shared_samples(two_workers["train"]["a"], two_workers["test"]["a"]) == 0
    assert count_shared_samples(two_workers["train"]["a"], one_worker["train"]["a"]) == 12

    # A second call loads from disk instead of solving again.
    again = build_datasets([train, test], N, tmp_path / "two", workers=2, log=lambda m: None)
    assert again["train"]["from_cache"] and not two_workers["train"]["from_cache"]
    assert np.array_equal(again["test"]["u"], two_workers["test"]["u"])


def test_every_dataset_of_the_experiment_has_its_own_seed():
    config = dict(n_train=4, n_val=4, n_test=4, n_ood=4)
    specs = dataset_specs(config)
    assert len({spec.seed for spec in specs}) == len(specs) == len(DATASET_SEEDS)
    assert len({spec.name for spec in specs}) == len(specs)
