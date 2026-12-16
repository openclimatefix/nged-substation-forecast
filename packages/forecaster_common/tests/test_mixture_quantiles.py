"""Tests of the quantile read-out from a Gaussian mixture."""

import math
from statistics import NormalDist

import numpy as np
import pytest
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


def _scaled_quantiles(raw: torch.Tensor, std_scale: float | torch.Tensor) -> torch.Tensor:
    return mixture_quantiles(
        raw=raw,
        levels=_LEVELS,
        mixture_components=3,
        log_std_clamp=(-3.0, 1.0),
        bisection_range=40.0,
        bisection_steps=40,
        std_scale=std_scale,
    )


def _hand_built_quantiles(raw: torch.Tensor, *, std_scale: float, scale_first: bool) -> np.ndarray:
    """Invert the mixture's CDF for one row, scaling each std before or after the clamp."""
    logits, means, log_stds = (raw[0, i : i + 3].double().numpy() for i in (0, 3, 6))
    weights = np.exp(logits) / np.exp(logits).sum()
    if scale_first:
        stds = np.exp(np.clip(log_stds + math.log(std_scale), -3.0, 1.0))
    else:
        stds = np.exp(np.clip(log_stds, -3.0, 1.0)) * std_scale
    quantiles = []
    for level in _LEVELS:
        lo, hi = -40.0, 40.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cdf = sum(
                w * NormalDist(mu=m, sigma=s).cdf(mid)
                for w, m, s in zip(weights, means, stds, strict=True)
            )
            lo, hi = (mid, hi) if cdf < level else (lo, mid)
        quantiles.append(0.5 * (lo + hi))
    return np.array(quantiles)


# The second component's log standard deviation of 1.5 lies beyond the upper clamp of 1.0, so
# scaling by 1.2 after the clamp gives e^1 * 1.2, and scaling before it would give e^1.
_RAW_BEYOND_THE_CLAMP = torch.tensor([[0.2, -0.4, 1.1, -1.0, 0.5, 2.0, -0.5, 1.5, 0.1]])


def test_std_scale_multiplies_each_std_after_the_clamp() -> None:
    out = _scaled_quantiles(_RAW_BEYOND_THE_CLAMP, std_scale=1.2)[0].numpy()
    after = _hand_built_quantiles(_RAW_BEYOND_THE_CLAMP, std_scale=1.2, scale_first=False)
    np.testing.assert_allclose(out, after, rtol=0, atol=1e-6)


def test_std_scale_is_not_applied_before_the_clamp() -> None:
    out = _scaled_quantiles(_RAW_BEYOND_THE_CLAMP, std_scale=1.2)[0].numpy()
    before = _hand_built_quantiles(_RAW_BEYOND_THE_CLAMP, std_scale=1.2, scale_first=True)
    # The outer levels differ by more than 0.1 standardised units between the two orders.
    assert np.abs(out - before).max() > 0.1


def test_a_per_row_std_scale_equals_each_row_run_with_its_own_scalar() -> None:
    raw = torch.cat([_RAW_BEYOND_THE_CLAMP, _RAW_BEYOND_THE_CLAMP * 0.5])
    scales = torch.tensor([1.2, 1.05], dtype=torch.float64)
    out = _scaled_quantiles(raw, std_scale=scales)
    for row in range(2):
        alone = _scaled_quantiles(raw[row : row + 1], std_scale=float(scales[row]))
        assert torch.equal(out[row], alone[0])


def test_the_default_std_scale_leaves_the_quantiles_unchanged() -> None:
    raw = torch.cat([_RAW_BEYOND_THE_CLAMP, _RAW_BEYOND_THE_CLAMP * -0.7])
    unscaled = mixture_quantiles(
        raw=raw,
        levels=_LEVELS,
        mixture_components=3,
        log_std_clamp=(-3.0, 1.0),
        bisection_range=40.0,
        bisection_steps=40,
    )
    assert torch.equal(unscaled, _scaled_quantiles(raw, std_scale=1.0))
    assert torch.equal(unscaled, _scaled_quantiles(raw, std_scale=torch.ones(2)))


@pytest.mark.parametrize(
    "std_scale",
    [
        torch.ones(3, dtype=torch.float64),
        torch.ones((1, 1), dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([-1.2], dtype=torch.float64),
        torch.tensor([float("nan")], dtype=torch.float64),
        0.0,
        -1.2,
    ],
)
def test_a_bad_std_scale_raises(std_scale: float | torch.Tensor) -> None:
    with pytest.raises(ValueError, match="std_scale"):
        _scaled_quantiles(_RAW_BEYOND_THE_CLAMP, std_scale=std_scale)
