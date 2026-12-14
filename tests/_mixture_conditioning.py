"""How far `weather_to_power`'s quantiles move when its mixture weights move by 1e-5.

A quantile level that falls where the mixture's cumulative distribution function is nearly flat,
such as a component weight of 0.00999 beside the 0.01 level, moves a long way for a tiny change in
the weights. Float32 rounding of the network's output is such a change, so the solar golden test
skips the quantiles this helper finds sensitive, by the rule research's reference check applies.

Importable by bare name via the ``pythonpath = ["tests"]`` pytest setting.
"""

import math
from typing import Final

import numpy as np
import torch
from contracts.common import DELIVERY_QUANTILES
from forecaster_common.mixture_quantiles import mixture_quantiles
from solar_forecaster.bundle import MixtureConfig, SolarBundle
from solar_forecaster.forecast import _standardise, weather_to_power_forward
from solar_forecaster.inputs import InputMatrix

WEIGHT_PERTURBATION: Final[float] = 1e-5
"""Each component's weight is multiplied by 1 plus and by 1 minus this, one component at a time."""


def _read_out(
    *, raw: torch.Tensor, centre: torch.Tensor, mixture: MixtureConfig, quantile_cap: float
) -> torch.Tensor:
    """Return the quantiles as `weather_to_power_quantiles` reads them off one seed's output."""
    residuals = mixture_quantiles(
        raw=raw,
        levels=DELIVERY_QUANTILES,
        mixture_components=mixture.mixture_components,
        log_std_clamp=mixture.log_std_clamp,
        bisection_range=mixture.bisection_range,
        bisection_steps=mixture.bisection_steps,
    )
    return torch.sort((residuals + centre).clamp(0.0, quantile_cap), dim=1).values


def mixture_weight_shifts(
    *, raw: torch.Tensor, centre: torch.Tensor, mixture: MixtureConfig, quantile_cap: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return one seed's quantiles and the largest shift of each under a perturbed weight.

    Multiplying component j's weight by (1 + e) and renormalising gives the same weights as adding
    log(1 + e) to logit j, because the softmax renormalises: the weights are exp(logit) / sum of
    exp(logit), and exp(logit_j + log(1 + e)) = (1 + e) exp(logit_j). So each perturbed mixture
    adds `log1p(±WEIGHT_PERTURBATION)` to one of the first k columns of the raw output.

    Args:
        raw: Float64 (rows, 3k) raw outputs of `weather_to_power`'s mixture head, the k logits
            first.
        centre: Float64 (rows, 1) the physics-lite power each row's mixture is centred on.
        mixture: The read-out constants.
        quantile_cap: The upper bound on the quantiles.

    Returns:
        Float64 (rows, levels) the unperturbed quantiles, and Float64 (rows, levels) the largest
        absolute shift of each quantile over the 2k perturbed mixtures, both as fractions of the
        farm's scale.
    """
    quantiles = _read_out(raw=raw, centre=centre, mixture=mixture, quantile_cap=quantile_cap)
    shifts = torch.zeros_like(quantiles)
    for component in range(mixture.mixture_components):
        for sign in (1.0, -1.0):
            perturbed = raw.clone()
            perturbed[:, component] += math.log1p(sign * WEIGHT_PERTURBATION)
            moved = _read_out(
                raw=perturbed, centre=centre, mixture=mixture, quantile_cap=quantile_cap
            )
            shifts = torch.maximum(shifts, (moved - quantiles).abs())
    return quantiles.numpy(), shifts.numpy()


def weather_to_power_shifts(
    *, bundle: SolarBundle, matrix: InputMatrix
) -> tuple[np.ndarray, np.ndarray]:
    """Return each seed's `weather_to_power` quantiles, and their shifts under a perturbed weight.

    Args:
        bundle: The bundle's `weather_to_power` stage and read-out constants.
        matrix: The forecast's inputs.

    Returns:
        Float64 (seeds, rows, levels) the unperturbed quantiles, which equal
        `weather_to_power_quantiles`' `per_seed`, and Float64 (seeds, rows, levels) the largest
        shift of each, both as fractions of the farm's scale and NaN on the rows where the model did
        not run.
    """
    run = matrix.runs_the_model
    stage = bundle.weather_to_power
    x = _standardise(stage=stage, raw=matrix.rows.select(stage.columns).to_numpy()[run])
    # As `weather_to_power_quantiles` centres it; the golden test checks that the unperturbed
    # quantiles equal the forecast's, which catches the two drifting apart.
    centre = torch.from_numpy(
        matrix.rows["pl_mean"].to_numpy()[run].astype(np.float32).astype(np.float64)
    )[:, None]
    shifts = np.full((len(stage.weights), matrix.rows.height, len(DELIVERY_QUANTILES)), np.nan)
    unperturbed = np.full_like(shifts, np.nan)
    with torch.inference_mode():
        for position, weights in enumerate(stage.weights):
            unperturbed[position, run], shifts[position, run] = mixture_weight_shifts(
                raw=weather_to_power_forward(w=weights, x=x).double(),
                centre=centre,
                mixture=bundle.mixture,
                quantile_cap=bundle.quantile_cap,
            )
    return unperturbed, shifts
