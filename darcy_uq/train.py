"""Training one surrogate, and predicting with an ensemble of them."""

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .fno import FNO2d


@dataclass(frozen=True)
class Normalizer:
    """Rescales inputs and outputs so the network works with numbers near 1.

    The four statistics are computed from the TRAINING set only (see `fit`).
    The network input is log-permeability, because permeability itself spans
    orders of magnitude.
    """
    log_a_mean: float
    log_a_std: float
    u_mean: float
    u_std: float

    @classmethod
    def fit(cls, train_a, train_u):
        log_a = np.log(train_a.astype(np.float64))
        return cls(float(log_a.mean()), float(log_a.std()),
                   float(train_u.mean()), float(train_u.std()))

    def encode(self, a):
        return (torch.log(a) - self.log_a_mean) / self.log_a_std

    def decode(self, network_output):
        return network_output * self.u_std + self.u_mean


def relative_l2(prediction, target):
    """Per-sample relative L2 error: ||prediction - target|| / ||target||."""
    difference = (prediction - target).flatten(1).norm(dim=1)
    return difference / target.flatten(1).norm(dim=1)


def train_member(model_config, train_a, train_u, val_a, val_u, normalizer, *,
                 epochs, batch_size, learning_rate, seed, use_amp=False,
                 log=print, tag="member"):
    """Train one FNO. The seed sets both the initial weights and the batch order.

    train_a, train_u, val_a, val_u are tensors already on the training device.
    Returns (model, history) where history has one entry per epoch.
    """
    device = train_a.device
    torch.manual_seed(seed)
    model = FNO2d(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_a) / batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    shuffle_rng = torch.Generator().manual_seed(seed)

    history = []
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = torch.randperm(len(train_a), generator=shuffle_rng).to(device)
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            a, u = train_a[batch], train_u[batch]
            with torch.autocast(device_type=device.type, enabled=use_amp):
                prediction = normalizer.decode(model(normalizer.encode(a)))
            loss = relative_l2(prediction.float(), u).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(batch)

        _, val_error = evaluate_error(model, normalizer, val_a, val_u, batch_size)
        seconds = time.perf_counter() - epoch_start
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_a),
                        "val_relative_l2": val_error, "seconds": seconds})
        log(f"  [train] {tag} epoch {epoch}/{epochs}  train loss {history[-1]['train_loss']:.4f}  "
            f"val rel-L2 {val_error:.4f}  {seconds:.1f}s")
        if epoch == 1 and epochs > 1:
            log(f"  [train] {tag}: about {seconds * (epochs - 1) / 60:.1f} more minutes at this pace")
    return model, history


@torch.no_grad()
def evaluate_error(model, normalizer, a, u, batch_size):
    """Per-sample and mean relative L2 error of one model on tensors (a, u)."""
    model.eval()
    errors = []
    for start in range(0, len(a), batch_size):
        prediction = normalizer.decode(model(normalizer.encode(a[start:start + batch_size])))
        errors.append(relative_l2(prediction, u[start:start + batch_size]))
    errors = torch.cat(errors)
    return errors, errors.mean().item()


@torch.no_grad()
def predict_ensemble(models, normalizer, a, device, batch_size=64, keep_members=False):
    """Predict pressure for the numpy array `a` (count, n, n) with every model.

    Returns a dict with
      mean        : (count, n, n) average of the members, the ensemble prediction
      uncertainty : (count,) how much the members disagree on each sample:
                    ||standard deviation across members|| / ||ensemble mean||
                    (None when there is only one model)
      members     : (members, count, n, n) every member's prediction,
                    only if keep_members is True
    """
    for model in models:
        model.eval()
    means, scores, members = [], [], []
    for start in range(0, len(a), batch_size):
        batch = torch.from_numpy(a[start:start + batch_size]).to(device)
        encoded = normalizer.encode(batch)
        predictions = torch.stack([normalizer.decode(model(encoded)) for model in models])
        mean = predictions.mean(dim=0)
        if len(models) > 1:
            spread = predictions.std(dim=0)
            scores.append((spread.flatten(1).norm(dim=1) / mean.flatten(1).norm(dim=1)).cpu())
        means.append(mean.cpu())
        if keep_members:
            members.append(predictions.cpu())
    return {
        "mean": torch.cat(means).numpy(),
        "uncertainty": torch.cat(scores).numpy() if scores else None,
        "members": torch.cat(members, dim=1).numpy() if keep_members else None,
    }


def time_surrogate(models, normalizer, a, device, batch_size=64, repeats=3):
    """Seconds per sample for `predict_ensemble` on `a`, batched on `device`.

    The clock covers everything needed to go from permeability arrays in main
    memory to predictions (and the uncertainty score) back in main memory. A
    warm-up pass is run first and not counted. Returns the median of `repeats`.
    """
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize()   # wait for queued GPU work before reading the clock

    predict_ensemble(models, normalizer, a[:batch_size], device, batch_size)
    timings = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        predict_ensemble(models, normalizer, a, device, batch_size)
        synchronize()
        timings.append((time.perf_counter() - start) / len(a))
    return float(np.median(timings))
