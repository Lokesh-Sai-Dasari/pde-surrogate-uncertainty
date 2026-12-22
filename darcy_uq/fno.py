"""A compact Fourier Neural Operator (FNO) for 2D fields.

Idea: a normal convolution mixes each point with its close neighbours. A Fourier
layer instead transforms the whole field to Fourier space, applies learned
weights to the lowest frequencies (the large-scale structure), and transforms
back. Every point then "sees" the whole domain in a single layer, which suits
pressure fields, because pressure at one point depends on the rock everywhere.

Network:  input (log-permeability + x + y coordinates)
          -> lift to `width` channels
          -> `layers` Fourier layers
          -> project back to one channel (the pressure).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """Learned linear map on the lowest `modes` Fourier frequencies."""

    def __init__(self, channels, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (channels * channels)
        # The weights are complex numbers, stored as (real, imaginary) pairs in a
        # last axis of size 2 so that every optimiser tool can handle them.
        shape = (channels, channels, modes, modes, 2)
        # rfft2 keeps non-negative frequencies along the last axis only, so the
        # low frequencies sit in two corners: small positive and small negative
        # frequencies along the first axis.
        self.weight_positive = nn.Parameter(scale * torch.randn(*shape))
        self.weight_negative = nn.Parameter(scale * torch.randn(*shape))

    def forward(self, x):
        # FFTs are done in ordinary 32-bit precision even when the rest of the
        # network runs in mixed precision.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            batch, channels, height, width = x.shape
            m = self.modes
            x_hat = torch.fft.rfft2(x)
            out_hat = torch.zeros(batch, channels, height, width // 2 + 1,
                                  dtype=torch.cfloat, device=x.device)
            out_hat[:, :, :m, :m] = torch.einsum(
                "bixy,ioxy->boxy", x_hat[:, :, :m, :m], torch.view_as_complex(self.weight_positive))
            out_hat[:, :, -m:, :m] = torch.einsum(
                "bixy,ioxy->boxy", x_hat[:, :, -m:, :m], torch.view_as_complex(self.weight_negative))
            return torch.fft.irfft2(out_hat, s=(height, width))


class FNO2d(nn.Module):
    """Maps a batch of fields (batch, n, n) to a batch of fields (batch, n, n)."""

    def __init__(self, width=32, modes=12, layers=4, padding=8):
        super().__init__()
        self.padding = padding
        self.lift = nn.Conv2d(3, width, kernel_size=1)
        self.spectral = nn.ModuleList(SpectralConv2d(width, modes) for _ in range(layers))
        self.pointwise = nn.ModuleList(nn.Conv2d(width, width, kernel_size=1) for _ in range(layers))
        self.project = nn.Sequential(
            nn.Conv2d(width, 128, kernel_size=1), nn.GELU(), nn.Conv2d(128, 1, kernel_size=1))

    def forward(self, x):
        batch, n, _ = x.shape
        # Add the cell-centre coordinates as two extra input channels.
        centres = (torch.arange(n, device=x.device, dtype=x.dtype) + 0.5) / n
        grid_x = centres.view(1, n, 1).expand(batch, n, n)
        grid_y = centres.view(1, 1, n).expand(batch, n, n)
        v = self.lift(torch.stack([x, grid_x, grid_y], dim=1))

        # The FFT treats the field as periodic, but pressure is not. Padding
        # gives the network spare room so the wrap-around does not hurt.
        v = F.pad(v, (0, self.padding, 0, self.padding))
        last = len(self.spectral) - 1
        for index, (spectral, pointwise) in enumerate(zip(self.spectral, self.pointwise)):
            v = spectral(v) + pointwise(v)
            if index < last:
                v = F.gelu(v)
        v = v[:, :, :n, :n]
        return self.project(v).squeeze(1)
