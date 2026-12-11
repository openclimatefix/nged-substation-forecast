"""Tests of the quantile read-out from a Gaussian mixture."""

import math
from statistics import NormalDist

import numpy as np
import torch
from forecaster_common.mixture_quantiles import mixture_quantiles

_LEVELS = (0.01, 0.1, 0.5, 0.9, 0.99)


def _quantiles(raw: torch.Tensor, levels: tuple[float, ...]) -> torch.Tensor:
    return mixture_quantiles(
        raw=raw,
        levels=levels,
        mixture_components=3,
        log_std_clamp=(-3.0, 3.0),
        bisection_range=40.0,
        bisection_steps=40,
    )


def test_one_component_mixture_gives_the_normal_quantiles() -> None:
    raw = torch.tensor([[60.0, 0.0, 0.0, 0.7, 0.0, 0.0, math.log(1.3), 0.0, 0.0]])
    out = _quantiles(raw, _LEVELS)
    expected = [NormalDist(mu=0.7, sigma=1.3).inv_cdf(level) for level in _LEVELS]
    np.testing.assert_allclose(out[0].numpy(), expected, rtol=0, atol=1e-5)


def test_three_component_mixture_clamps_log_std_and_inverts_the_cdf() -> None:
    logits, means, log_stds = [0.2, -0.4, 1.1], [-1.0, 0.5, 2.0], [-4.0, 0.1, 3.5]
    raw = torch.tensor([logits + means + log_stds])
    # The widest component's standard deviation of e^3 puts the outer levels beyond the
    # bisection range of 40, so the test reads the central levels.
    levels = (0.2, 0.35, 0.5, 0.65, 0.8)
    out = _quantiles(raw, levels)[0].numpy()
    weights = np.exp(logits) / np.exp(logits).sum()
    stds = np.exp(np.clip(log_stds, -3.0, 3.0))
    for q, level in zip(out, levels, strict=True):
        cdf = sum(
            w * NormalDist(mu=m, sigma=s).cdf(q)
            for w, m, s in zip(weights, means, stds, strict=True)
        )
        assert math.isclose(cdf, level, abs_tol=1e-6)
