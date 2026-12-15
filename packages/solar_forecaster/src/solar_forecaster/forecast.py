"""The two stages of Solar farm neural net v1, and the assembly of the forecast's quantiles.

`weather_to_power` reads the weather and the sun and emits a Gaussian mixture over the farm's power,
centred on the physics-lite power. The calibrator keeps `weather_to_power`'s median and rescales
each other level's distance from the median from the ENS spread, the lead, the sun's elevation, and
the day of year. Both stages run on every daylight half-hour a weather run covers. Each forward pass
runs in float32 on the CPU, and the quantiles are handled in float64. Every seed's quantiles are
clamped to 0 to the bundle's `quantile_cap` and sorted, and each stage's seeds are averaged level by
level and sorted again.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F  # noqa: N812
from contracts.common import DELIVERY_QUANTILES
from contracts.power_schemas import POWER_FCST_QUANTILE_COLUMNS
from forecaster_common.mixture_quantiles import mixture_quantiles

from solar_forecaster.bundle import (
    CLIMATOLOGY_COLUMNS,
    MEDIAN_INDEX,
    QUANTILE_INPUT_COLUMNS,
    SolarFarmBundle,
    Stage,
)
from solar_forecaster.inputs import InputMatrix

_NON_MEDIAN = np.array([i for i in range(len(DELIVERY_QUANTILES)) if i != MEDIAN_INDEX])


@dataclass(frozen=True)
class StageQuantiles:
    """One stage's quantiles, as fractions of each farm's `power_scale_mw`.

    Every array has one row per `InputMatrix` row, NaN on the rows the stage did not run.
    """

    per_seed: np.ndarray
    """Float64 (seeds, rows, levels), each row sorted into ascending order."""
    mean: np.ndarray
    """Float64 (rows, levels): the seeds' average level by level, each row sorted again."""


def weather_to_power_forward(*, w: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Return `weather_to_power`'s raw mixture outputs: 3 logits, 3 means, 3 log std devs.

    Two `Linear(64)` layers with an exact GELU after each, then `Linear(9)`.

    Args:
        w: One seed's tensors.
        x: Float32 (rows, columns) standardised inputs.

    Returns:
        Float32 (rows, 9).
    """
    x = F.gelu(F.linear(x, w["net.0.weight"], w["net.0.bias"]))
    x = F.gelu(F.linear(x, w["net.2.weight"], w["net.2.bias"]))
    return F.linear(x, w["net.4.weight"], w["net.4.bias"])


def calibrator_forward(*, w: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Return the calibrator's raw output z, which sets each non-median level's scale factor.

    Two `Linear(32)` layers with a SiLU after each, then `Linear(12)`.

    Args:
        w: One seed's tensors.
        x: Float32 (rows, columns) standardised inputs.

    Returns:
        Float32 (rows, 12).
    """
    x = F.silu(F.linear(x, w["body.0.weight"], w["body.0.bias"]))
    x = F.silu(F.linear(x, w["body.2.weight"], w["body.2.bias"]))
    return F.linear(x, w["head.weight"], w["head.bias"])


def _seed_mean(*, per_seed: list[np.ndarray], run: np.ndarray, n_rows: int) -> StageQuantiles:
    """Place each seed's quantiles over every row, NaN where the stage did not run; average them."""
    stacked = np.full((len(per_seed), n_rows, len(DELIVERY_QUANTILES)), np.nan)
    stacked[:, run] = np.stack(per_seed)
    return StageQuantiles(per_seed=stacked, mean=np.sort(stacked.mean(axis=0), axis=1))


def _standardise(*, stage: Stage, raw: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray((raw - stage.mean) / stage.std, np.float32))


def weather_to_power_quantiles(*, bundle: SolarFarmBundle, matrix: InputMatrix) -> StageQuantiles:
    """Return `weather_to_power`'s quantiles on the daylight rows a weather run covers.

    Each seed's mixture is read at the 13 delivery levels and added to the row's raw `pl_mean`,
    passed through float32 as the research code does, because the mixture is centred on the mean
    physics-lite power. Each seed's quantiles are then clamped to 0 to `quantile_cap` and sorted.

    Args:
        bundle: The bundle's `weather_to_power` stage and read-out constants.
        matrix: The forecast's inputs.

    Returns:
        The quantiles of every seed and of the seed average.
    """
    run = matrix.runs_the_model
    stage, mixture = bundle.weather_to_power, bundle.mixture
    x = _standardise(stage=stage, raw=matrix.rows.select(stage.columns).to_numpy()[run])
    centre = torch.from_numpy(
        matrix.rows["pl_mean"].to_numpy()[run].astype(np.float32).astype(np.float64)
    )[:, None]
    per_seed = []
    with torch.inference_mode():
        for weights in stage.weights:
            residuals = mixture_quantiles(
                raw=weather_to_power_forward(w=weights, x=x),
                levels=DELIVERY_QUANTILES,
                mixture_components=mixture.mixture_components,
                log_std_clamp=mixture.log_std_clamp,
                bisection_range=mixture.bisection_range,
                bisection_steps=mixture.bisection_steps,
            )
            quantiles = (residuals + centre).clamp(0.0, bundle.quantile_cap)
            per_seed.append(torch.sort(quantiles, dim=1).values.numpy())
    return _seed_mean(per_seed=per_seed, run=run, n_rows=matrix.rows.height)


def calibrator_inputs(
    *, bundle: SolarFarmBundle, matrix: InputMatrix, weather_to_power: np.ndarray
) -> np.ndarray:
    """Return the calibrator's raw inputs, in its `columns.json` order.

    `q50_frac` is `weather_to_power`'s mean median, and each `off_qXX` is `weather_to_power`'s mean
    quantile at that level minus the median. The other columns come from `matrix`.

    Args:
        bundle: The bundle's calibrator stage.
        matrix: The forecast's inputs.
        weather_to_power: Float64 (rows, levels) `weather_to_power`'s mean quantiles.

    Returns:
        Float64 (rows, columns), NaN where `weather_to_power` did not run.
    """
    median = weather_to_power[:, MEDIAN_INDEX]
    from_quantiles = dict(
        zip(
            QUANTILE_INPUT_COLUMNS,
            [median, *(weather_to_power[:, i] - median for i in _NON_MEDIAN)],
            strict=True,
        )
    )
    columns = [
        from_quantiles[name] if name in from_quantiles else matrix.rows[name].to_numpy()
        for name in bundle.calibrator.columns
    ]
    return np.stack(columns, axis=1).astype(np.float64)


def calibrate(
    *, bundle: SolarFarmBundle, matrix: InputMatrix, weather_to_power: np.ndarray
) -> StageQuantiles:
    """Return the calibrated quantiles on the daylight rows a weather run covers.

    For each seed, each non-median level q becomes q50 + 2^(s tanh z) (q − q50), with s the
    bundle's `scale_range_log2`, and the median stays `weather_to_power`'s. The quantiles are then
    sorted and clamped to 0 to `quantile_cap`. Every scale factor is positive and
    `weather_to_power`'s quantiles are sorted, so no level crosses the median, and each seed's
    median equals `weather_to_power`'s mean median.

    Args:
        bundle: The bundle's calibrator stage and constants.
        matrix: The forecast's inputs.
        weather_to_power: Float64 (rows, levels) `weather_to_power`'s mean quantiles.

    Returns:
        The quantiles of every seed and of the seed average.
    """
    run = matrix.runs_the_model
    stage = bundle.calibrator
    raw = calibrator_inputs(bundle=bundle, matrix=matrix, weather_to_power=weather_to_power)
    x = _standardise(stage=stage, raw=raw[run])
    base = torch.from_numpy(weather_to_power[run])
    median = base[:, MEDIAN_INDEX : MEDIAN_INDEX + 1]
    non_median = torch.from_numpy(_NON_MEDIAN)
    per_seed = []
    with torch.inference_mode():
        for weights in stage.weights:
            z = calibrator_forward(w=weights, x=x).double()
            factor = 2.0 ** (bundle.calibration.scale_range_log2 * torch.tanh(z))
            quantiles = base.clone()
            quantiles[:, non_median] = median + factor * (base[:, non_median] - median)
            quantiles = torch.sort(quantiles, dim=1).values.clamp(0.0, bundle.quantile_cap)
            per_seed.append(quantiles.numpy())
    return _seed_mean(per_seed=per_seed, run=run, n_rows=matrix.rows.height)


def assemble(
    *, bundle: SolarFarmBundle, matrix: InputMatrix, quantiles: np.ndarray
) -> pl.DataFrame:
    """Return every half-hour's quantiles in megawatts.

    - A daylight half-hour a weather run covers takes the calibrated quantiles times the farm's
      `power_scale_mw`.
    - A daylight half-hour no run covers takes the farm's climatology row for the month and
      half-hour of day of its UTC end label, clipped to between 0 and `quantile_cap` times the
      farm's `power_scale_mw`, and sorted.
    - A night half-hour, with the sun at or below the horizon at the half-hour's midpoint, is zero
      at every level, whatever the weather.

    Args:
        bundle: The bundle's farms and climatology.
        matrix: The forecast's inputs.
        quantiles: Float64 (rows, levels) the calibrated quantiles, NaN where the stages did not
            run.

    Returns:
        `time_series_id` and `valid_time` as in `matrix.rows`, one Float64 column per
        `POWER_FCST_QUANTILE_COLUMNS` entry, and `from_climatology` (Boolean), row for row with
        `matrix.rows`.
    """
    keyed = matrix.rows.select(
        "time_series_id",
        "valid_time",
        "daylight",
        "covered",
        month=pl.col("valid_time").dt.month().cast(pl.Int8),
        half_hour=(
            (pl.col("valid_time").dt.hour().cast(pl.Int16) * 2
             + pl.col("valid_time").dt.minute().cast(pl.Int16) // 30 - 1) % 48
        ).cast(pl.Int8),
    ).join(
        bundle.climatology, on=["time_series_id", "month", "half_hour"], how="left",
        maintain_order="left",
    ).join(
        bundle.farms.select("time_series_id", "power_scale_mw"), on="time_series_id", how="left",
        maintain_order="left",
    )  # fmt: skip
    daylight = keyed["daylight"].to_numpy()
    model = daylight & keyed["covered"].to_numpy()
    scale = keyed["power_scale_mw"].to_numpy()[:, None]
    climatology = np.sort(
        np.clip(keyed.select(CLIMATOLOGY_COLUMNS).to_numpy(), 0.0, bundle.quantile_cap * scale),
        axis=1,
    )
    megawatts = np.where(
        model[:, None],
        quantiles * scale,
        np.where(daylight[:, None], climatology, 0.0),
    )
    return pl.DataFrame(
        {
            "time_series_id": keyed["time_series_id"],
            "valid_time": keyed["valid_time"],
            **dict(zip(POWER_FCST_QUANTILE_COLUMNS, megawatts.T, strict=True)),
            "from_climatology": daylight & ~model,
        }
    )
