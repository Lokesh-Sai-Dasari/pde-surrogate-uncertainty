"""Random permeability fields.

A permeability field is a = exp(g), where g is a Gaussian random field: a smooth
random surface with a chosen typical bump size (the correlation length) and a
chosen strength (the standard deviation sigma). Taking exp() keeps a positive.

The field g is built spectrally: start from white noise, go to Fourier space,
damp the short wavelengths with a Gaussian filter, and come back.

A "family" is one recipe for a. The surrogate is trained on one family and then
tested on others that differ in a physically meaningful way.
"""

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class FieldFamily:
    """Recipe for a random permeability field."""
    name: str
    corr_len_x: float          # correlation length along x (domain is the unit square)
    corr_len_y: float          # correlation length along y
    sigma: float               # standard deviation of log-permeability
    two_phase: bool = False    # if True, a takes only two values with sharp jumps
    log_contrast: float = 1.5  # two-phase only: log(a) is +log_contrast or -log_contrast

    def to_dict(self):
        return asdict(self)


# The family the surrogate is trained on.
IN_DISTRIBUTION = FieldFamily("in_distribution", corr_len_x=0.1, corr_len_y=0.1, sigma=1.0)

# Families the surrogate never sees in training.
OUT_OF_DISTRIBUTION = [
    # Much finer rock texture: bumps about a third of the size.
    FieldFamily("ood_short_correlation", corr_len_x=0.03, corr_len_y=0.03, sigma=1.0),
    # Much stronger contrast between tight and open rock (variance 4 instead of 1).
    FieldFamily("ood_high_variance", corr_len_x=0.1, corr_len_y=0.1, sigma=2.0),
    # Two rock types with sharp edges, stretched along x into channels.
    FieldFamily("ood_channels", corr_len_x=0.4, corr_len_y=0.05, sigma=1.0,
                two_phase=True, log_contrast=1.5),
]


def gaussian_random_field(n, corr_len_x, corr_len_y, rng):
    """Sample a zero-mean, unit-variance Gaussian random field on an n x n grid.

    The covariance between two points separated by (dx, dy) is
        exp( -dx^2 / (2 corr_len_x^2) - dy^2 / (2 corr_len_y^2) ).

    FFT-based fields are periodic. To avoid a field whose left edge matches its
    right edge, we sample on a 2n x 2n grid covering a 2 x 2 square and keep
    one n x n corner.
    """
    big = 2 * n
    domain = 2.0
    # Angular wavenumbers of the big periodic grid.
    k = 2.0 * np.pi * np.fft.fftfreq(big, d=domain / big)
    kx, ky = np.meshgrid(k, k, indexing="ij")

    # Fourier transform of the Gaussian covariance (up to a constant), and its
    # square root, which is the filter applied to white noise.
    spectrum = np.exp(-0.5 * (corr_len_x**2 * kx**2 + corr_len_y**2 * ky**2))
    noise_filter = np.sqrt(spectrum)
    # Scale so that every grid point has variance exactly 1.
    noise_filter *= big / np.sqrt(np.sum(noise_filter**2))

    white_noise = rng.standard_normal((big, big))
    field = np.fft.ifft2(noise_filter * np.fft.fft2(white_noise)).real
    return field[:n, :n]


def sample_permeability(family, n, rng):
    """Draw one n x n permeability field from `family`."""
    g = gaussian_random_field(n, family.corr_len_x, family.corr_len_y, rng)
    if family.two_phase:
        # Cut the smooth field at zero: two rock types, sharp boundary.
        log_a = np.where(g > 0.0, family.log_contrast, -family.log_contrast)
    else:
        log_a = family.sigma * g
    return np.exp(log_a)
