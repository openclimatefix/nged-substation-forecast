"""The quantiles of a Gaussian mixture, read off its cumulative distribution function (CDF)."""

import numpy as np
import torch


def mixture_quantiles(
    *,
    raw: torch.Tensor,
    levels: tuple[float, ...],
    mixture_components: int,
    log_std_clamp: tuple[float, float],
    bisection_range: float,
    bisection_steps: int,
    std_scale: float = 1.0,
) -> torch.Tensor:
    """Return the standardised quantiles of each row's mixture, by bisection on its CDF in float64.

    Args:
        raw: Float32 (rows, 3k) raw outputs of a mixture head with k components: the k mixture
            logits, then the k means, then the k log standard deviations.
        levels: Quantile levels strictly between 0 and 1.
        mixture_components: k, the number of mixture components.
        log_std_clamp: The lower and upper bound on each log standard deviation.
        bisection_range: The bisection starts from the bracket
            [-`bisection_range`, `bisection_range`].
        bisection_steps: How many times the bisection halves the bracket.
        std_scale: The positive factor that multiplies each component's standard deviation after
            the clamp.

    Returns:
        Float64 (rows, levels), in the target's standardised units. A row whose raw output holds a
        NaN or an infinite value is NaN at every level, even where the infinite value is a log
        standard deviation that `log_std_clamp` would bound, so that a broken forward pass fails
        the `PowerForecast` contract's finite check instead of passing as a plausible quantile.
    """
    # `k` mixture components; `w` the component weights (`log_w` before exponentiating), each
    # component a Gaussian with its `mean` and `std`. `lo_s` and `hi_s` bound the log std.
    k = mixture_components
    out = raw.double()
    log_w = torch.log_softmax(out[:, :k], dim=-1)
    mean = out[:, k : 2 * k]
    lo_s, hi_s = log_std_clamp
    std = torch.exp(out[:, 2 * k :].clamp(lo_s, hi_s)) * std_scale
    level_tensor = torch.tensor(levels, dtype=torch.float64)
    w = log_w.exp()
    # Bisection: `lo` and `hi` bracket each quantile, and `mid` halves the bracket each step,
    # keeping the half where the mixture's CDF crosses the level. `z` is the standardised distance
    # of `mid` from each component's mean, as `erf` expects.
    lo = torch.full((len(w), len(levels)), -float(bisection_range), dtype=torch.float64)
    hi = torch.full_like(lo, float(bisection_range))
    for _ in range(bisection_steps):
        mid = 0.5 * (lo + hi)
        z = (mid[..., None] - mean[:, None, :]) / (std[:, None, :] * float(np.sqrt(2.0)))
        cdf = (w[:, None, :] * 0.5 * (1.0 + torch.erf(z))).sum(-1)
        below = cdf < level_tensor
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    # On a NaN row every `cdf < level` is false, so the bisection would end at the bracket's lower
    # end, a finite value.
    finite = torch.isfinite(raw).all(dim=1, keepdim=True)
    return torch.where(finite, 0.5 * (lo + hi), float("nan"))
