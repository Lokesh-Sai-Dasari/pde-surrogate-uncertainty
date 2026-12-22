"""Checks on the neural surrogate: shapes, learning, normalisation, ensemble maths."""

import numpy as np
import torch

from darcy_uq.data import sample_rng
from darcy_uq.fields import IN_DISTRIBUTION, sample_permeability
from darcy_uq.fno import FNO2d
from darcy_uq.solver import solve_darcy
from darcy_uq.train import Normalizer, predict_ensemble, relative_l2, train_member

SMALL = dict(width=12, modes=6, layers=2, padding=2)


def _tiny_dataset(count=8, n=16):
    a = np.stack([sample_permeability(IN_DISTRIBUTION, n, sample_rng(1, i)) for i in range(count)])
    u = np.stack([solve_darcy(field) for field in a])
    return a.astype(np.float32), u.astype(np.float32)


def test_forward_keeps_the_grid_shape():
    model = FNO2d(**SMALL)
    assert model(torch.randn(3, 16, 16)).shape == (3, 16, 16)
    # The same weights work on another grid size.
    assert model(torch.randn(2, 24, 24)).shape == (2, 24, 24)


def test_relative_l2_on_known_numbers():
    target = torch.ones(2, 4, 4)
    prediction = torch.stack([1.1 * torch.ones(4, 4), 0.5 * torch.ones(4, 4)])
    assert torch.allclose(relative_l2(prediction, target), torch.tensor([0.1, 0.5]), atol=1e-6)


def test_normalizer_statistics_and_round_trip():
    a, u = _tiny_dataset()
    normalizer = Normalizer.fit(a, u)
    assert np.isclose(normalizer.log_a_mean, np.log(a).mean(), atol=1e-5)
    assert np.isclose(normalizer.u_std, u.std(), rtol=1e-5)
    encoded = normalizer.encode(torch.from_numpy(a))
    assert abs(encoded.mean().item()) < 1e-4 and abs(encoded.std().item() - 1.0) < 1e-2
    assert np.isclose(normalizer.decode(torch.tensor(0.0)).item(), u.mean(), rtol=1e-5)


def test_fno_can_overfit_a_tiny_dataset():
    """If the model and training loop are wired correctly, 8 samples can be memorised."""
    a, u = _tiny_dataset()
    normalizer = Normalizer.fit(a, u)
    a_t, u_t = torch.from_numpy(a), torch.from_numpy(u)
    _, history = train_member(SMALL, a_t, u_t, a_t, u_t, normalizer, epochs=150, batch_size=8,
                              learning_rate=3e-3, seed=0, log=lambda message: None)
    assert history[-1]["train_loss"] < 0.25 * history[0]["train_loss"]
    assert history[-1]["val_relative_l2"] < 0.08


def test_training_is_reproducible_and_seeds_give_different_members():
    a, u = _tiny_dataset()
    normalizer = Normalizer.fit(a, u)
    a_t, u_t = torch.from_numpy(a), torch.from_numpy(u)

    def train(seed):
        model, _ = train_member(SMALL, a_t, u_t, a_t, u_t, normalizer, epochs=2, batch_size=4,
                                learning_rate=1e-3, seed=seed, log=lambda message: None)
        return model(normalizer.encode(a_t)).detach()

    assert torch.equal(train(5), train(5))
    assert not torch.allclose(train(5), train(6))


class _Constant(torch.nn.Module):
    """Stand-in model that predicts the same value everywhere."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full_like(x, self.value)


def test_ensemble_mean_and_uncertainty_on_known_numbers():
    identity = Normalizer(0.0, 1.0, 0.0, 1.0)
    a = np.ones((3, 4, 4), dtype=np.float32)
    models = [_Constant(1.0), _Constant(3.0)]
    output = predict_ensemble(models, identity, a, torch.device("cpu"), batch_size=2, keep_members=True)
    # Members say 1 and 3: mean 2, sample standard deviation sqrt(2), ratio sqrt(2) / 2.
    assert np.allclose(output["mean"], 2.0)
    assert np.allclose(output["uncertainty"], np.sqrt(2.0) / 2.0)
    assert output["members"].shape == (2, 3, 4, 4)
    assert predict_ensemble(models[:1], identity, a, torch.device("cpu"))["uncertainty"] is None
