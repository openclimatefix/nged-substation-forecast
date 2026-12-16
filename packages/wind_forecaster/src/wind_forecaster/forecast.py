"""The forward pass of Wind farm neural net v2, and the read-out of its quantiles in megawatts.

The neural network reads every row, masked or not, and emits a mixture of three Gaussians over the
farm's power as a fraction of its `capacity_scale_mw`. The forward pass runs in float32 on the CPU,
and the read-out in float64. A masked row's mixture is widened by the bundle's
`widening_constant_k_masked`, and every other row's by `widening_constant_k_full_weather`. Each
seed's quantiles are clamped to the range from 0 to the bundle's `quantile_cap` and sorted, and the
seeds are averaged level by level, then clamped and sorted again.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F  # noqa: N812
from contracts.common import DELIVERY_QUANTILES
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from forecaster_common.mixture_quantiles import mixture_quantiles

from wind_forecaster.bundle import MIXTURE_COMPONENTS, WindFarmBundle
from wind_forecaster.inputs import InputMatrix


@dataclass(frozen=True)
class SeedQuantiles:
    """The neural network's quantiles, as fractions of each farm's `capacity_scale_mw`."""

    per_seed: np.ndarray
    """Float64 (seeds, rows, levels): each seed's quantiles, clamped and sorted."""
    mean: np.ndarray
    """Float64 (rows, levels): the seeds' average level by level, clamped and sorted again."""


def forward(*, w: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Return the neural network's raw mixture outputs: 3 logits, 3 means, 3 log std devs.

    The neural network has two hidden layers, each followed by the exact Gaussian error linear
    unit (GELU), computed with the error function, then the 9-wide last layer.

    Args:
        w: One seed's float32 layers, keyed `w0`, `b0`, `w1`, `b1`, `w2`, and `b2`.
        x: Float32 (rows, columns) standardised inputs.

    Returns:
        Float32 (rows, 9).
    """
    x = F.gelu(F.linear(x, w["w0"], w["b0"]))
    x = F.gelu(F.linear(x, w["w1"], w["b1"]))
    return F.linear(x, w["w2"], w["b2"])


def standardise(*, bundle: WindFarmBundle, matrix: InputMatrix) -> torch.Tensor:
    """Return the standardised inputs in the bundle's column order, computed in float64.

    Args:
        bundle: The bundle's columns and standardisers.
        matrix: The forecast's inputs.

    Returns:
        Float32 (rows, columns).
    """
    raw = matrix.rows.select(bundle.columns).to_numpy().astype(np.float64)
    return torch.from_numpy(np.ascontiguousarray((raw - bundle.mean) / bundle.std, np.float32))


def _clamp_and_sort(*, quantiles: np.ndarray, cap: float) -> np.ndarray:
    # `np.clip` leaves a NaN as NaN, so a broken forward pass reaches the contract's validation.
    return np.sort(np.clip(quantiles, 0.0, cap), axis=1)


def network_quantiles(*, bundle: WindFarmBundle, matrix: InputMatrix) -> SeedQuantiles:
    """Return the neural network's quantiles on every row.

    For each seed, the mixture is read at the 13 delivery levels once on the unmasked rows, widened
    by `std_scale_full_weather`, and once on the masked rows, widened by `std_scale_masked`. Either
    set of rows may be empty. The read-out gives each quantile as an offset from the bundle's
    `centre`, and the offsets are added to `centre` in float64. A row
    whose forward pass gives a non-finite output has NaN quantiles.

    Args:
        bundle: The bundle's weights, standardisers, and read-out constants.
        matrix: The forecast's inputs.

    Returns:
        The quantiles of every seed and of the seed average.
    """
    x = standardise(bundle=bundle, matrix=matrix)
    masked = torch.from_numpy(matrix.masked)
    mixture = bundle.mixture
    per_seed = []
    with torch.inference_mode():
        for weights in bundle.weights:
            raw = forward(w=weights, x=x)
            offsets = torch.empty((len(raw), len(DELIVERY_QUANTILES)), dtype=torch.float64)
            # The bisection turns a NaN output into a finite quantile at the bracket's lower end,
            # so a row with a non-finite output is set to NaN after the read-out, and the
            # `PowerForecast` validation then rejects the broken forward pass.
            broken = ~torch.isfinite(raw).all(dim=1)
            for rows, std_scale in (
                (~masked, bundle.std_scale_full_weather),
                (masked, bundle.std_scale_masked),
            ):
                offsets[rows] = mixture_quantiles(
                    raw=raw[rows],
                    levels=DELIVERY_QUANTILES,
                    mixture_components=MIXTURE_COMPONENTS,
                    log_std_clamp=mixture.log_std_clamp,
                    bisection_range=mixture.bisection_range,
                    bisection_steps=mixture.bisection_steps,
                    std_scale=std_scale,
                )
            offsets[broken] = float("nan")
            per_seed.append(
                _clamp_and_sort(
                    quantiles=(offsets + bundle.centre).numpy(), cap=bundle.quantile_cap
                )
            )
    stacked = np.stack(per_seed)
    return SeedQuantiles(
        per_seed=stacked,
        mean=_clamp_and_sort(quantiles=stacked.mean(axis=0), cap=bundle.quantile_cap),
    )


def quantiles_mw(
    *, bundle: WindFarmBundle, matrix: InputMatrix, quantiles: np.ndarray
) -> pl.DataFrame:
    """Return every half-hour's quantiles in megawatts.

    Args:
        bundle: The bundle's farms.
        matrix: The forecast's inputs.
        quantiles: Float64 (rows, levels) the seed-mean quantiles, as fractions of the farm's
            `capacity_scale_mw`.

    Returns:
        `time_series_id` and `valid_time` as in `matrix.rows`, and one Float64 column per
        `POWER_FCST_QUANTILE_COLUMNS` entry, row for row with `matrix.rows`.
    """
    keyed = matrix.rows.select("time_series_id", "valid_time").join(
        bundle.farms.select("time_series_id", "capacity_scale_mw"),
        on="time_series_id",
        how="left",
        maintain_order="left",
    )
    megawatts = quantiles * keyed["capacity_scale_mw"].to_numpy()[:, None]
    return pl.DataFrame(
        {
            "time_series_id": keyed["time_series_id"],
            "valid_time": keyed["valid_time"],
            **dict(zip(POWER_FCST_QUANTILE_COLUMNS, megawatts.T, strict=True)),
        }
    )
