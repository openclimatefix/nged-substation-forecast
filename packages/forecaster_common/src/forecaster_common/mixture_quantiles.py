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
    std_scale: float | torch.Tensor = 1.0,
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
            the clamp, widening the mixture. A float applies to every row; a tensor of shape
            (rows,) gives each row its own factor, so a network can widen rows whose weather is
            masked by a different amount from rows with full weather.

    Returns:
        Float64 (rows, levels), in the target's standardised units.

    Raises:
        ValueError: If a tensor `std_scale` is not of shape (rows,), or any factor is not positive.
    """
    # `k` mixture components; `w` the component weights (`log_w` before exponentiating), each
    # component a Gaussian with its `mean` and `std`. `lo_s` and `hi_s` bound the log std.
    k = mixture_components
    out = raw.double()
    log_w = torch.log_softmax(out[:, :k], dim=-1)
    mean = out[:, k : 2 * k]
    lo_s, hi_s = log_std_clamp
    std = torch.exp(out[:, 2 * k :].clamp(lo_s, hi_s)) * _row_scale(
        std_scale=std_scale, rows=len(out)
    )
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
    return 0.5 * (lo + hi)


def _row_scale(*, std_scale: float | torch.Tensor, rows: int) -> float | torch.Tensor:
    """Return `std_scale` as a factor that broadcasts over the (rows, k) standard deviations.

    Args:
        std_scale: One positive factor for every row, or a tensor of one positive factor per row.
        rows: The number of rows in the mixture head's output.

    Returns:
        The float unchanged, or the tensor as float64 of shape (rows, 1).

    Raises:
        ValueError: If a tensor is not of shape (rows,), or any factor is not positive.
    """
    # A caller passing a bad factor is our own bug, not an outside fault, so this raises.
    if isinstance(std_scale, torch.Tensor):
        if std_scale.shape != (rows,):
            msg = f"std_scale must have shape ({rows},), got {tuple(std_scale.shape)}"
            raise ValueError(msg)
        if not bool((std_scale > 0).all()):
            msg = "every std_scale factor must be positive"
            raise ValueError(msg)
        return std_scale.double()[:, None]
    if not std_scale > 0:
        msg = f"std_scale must be positive, got {std_scale}"
        raise ValueError(msg)
    return std_scale
