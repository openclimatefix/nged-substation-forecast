"""Tests of the mixture-conditioning helper the solar golden test skips quantiles by."""

import math

import torch
from _mixture_conditioning import mixture_weight_shifts
from solar_forecaster.bundle import MixtureConfig

_MIXTURE = MixtureConfig(
    mixture_components=3, log_std_clamp=(-6.0, 1.0), bisection_range=2.0, bisection_steps=40
)
_THRESHOLD = 2e-5
"""The golden test's quantile tolerance, in fractions of the farm's scale."""


def _shifts(*, weights: list[float], means: list[float], stds: list[float]) -> torch.Tensor:
    raw = torch.tensor(
        [[*map(math.log, weights), *means, *map(math.log, stds)]], dtype=torch.float64
    )
    _, shifts = mixture_weight_shifts(
        raw=raw, centre=torch.tensor([[0.5]], dtype=torch.float64), mixture=_MIXTURE,
        quantile_cap=1.025,
    )  # fmt: skip
    return torch.from_numpy(shifts[0])


def test_a_weight_just_below_a_level_flags_that_level() -> None:
    # The narrow first component holds 0.00999 of the weight, so the 0.01 level falls 1e-5 into
    # the far left tail of the second component, where the distribution function is nearly flat.
    shifts = _shifts(
        weights=[0.00999, 0.5, 0.49001], means=[-0.4, 0.3, 0.3], stds=[0.0025, 0.1, 0.1]
    )
    assert shifts[0] >= _THRESHOLD
    assert (shifts[1:] < _THRESHOLD).all()


def test_a_smooth_mixture_flags_no_level() -> None:
    shifts = _shifts(weights=[0.3, 0.4, 0.3], means=[-0.1, 0.0, 0.1], stds=[0.1, 0.1, 0.1])
    assert (shifts < _THRESHOLD).all()
