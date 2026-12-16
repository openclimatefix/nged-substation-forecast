"""Load a bundle of Wind farm neural net v2: the weights, the standardisers, and the constants.

The research code in the `nged-ml-research` git repo exports one bundle per refit. The bundle is a
plain directory, described by its own `README.md`:

- `manifest.json`: the format version, the release number, the refit month and time, the seeds,
  and the SHA-256 hash of every file;
- `config.json`: every constant of the recipe;
- `farms.json`: the wind farms, with each farm's one-hot input column, H3 cell, and
  `capacity_scale_mw`;
- `components/<component>/columns.json`: the input columns in the neural network's order, the 10
  weather columns, and the `fill_values` a masked row's weather columns take;
- `components/<component>/standardisers.json`: each input column's mean and standard deviation,
  and the `constant` the mixture is centred on. One file serves every seed: research folds each
  seed's own standardisation into that seed's first layer, so the inputs are standardised once;
- `components/<component>/weights_index.json` and `components/<component>/weights/seed<N>.npz`:
  each seed's layers, `w0`, `b0`, `w1`, `b1`, `w2`, and `b2`, for `y = x @ w.T + b`.

`load_bundle` reads every file of the bundle and returns a frozen `WindFarmBundle`, so nothing
downstream reads a file.
"""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
import torch
from contracts.weather_schemas import ECMWF_ENS_ENSEMBLE_MEMBERS, ECMWF_ENS_LEAD_TIME_HOURS
from forecaster_common.bundle import (
    BundleRelease,
    check,
    check_quantile_levels,
    read_bundle_header,
    read_json,
)

KIND: Final[str] = "wind_farm_nn_v2"
"""The manifest's component `kind` of the one neural network this package implements."""

WEATHER_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "speed10_mean",
    "speed10_sd",
    "speed100_mean",
    "speed100_sd",
    "dir_sin_mean",
    "dir_sin_sd",
    "dir_cos_mean",
    "dir_cos_sd",
    "temp_mean",
    "temp_sd",
)
"""The 10 weather inputs, in the order of the bundle's `weather_columns` and `fill_values`: the
member mean and population standard deviation of the 10 m and 100 m wind speeds, the sine and
cosine of the 100 m wind bearing, and the 2 m temperature in degrees C."""

LEAD_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "lead_sin_24h",
    "lead_cos_24h",
    "lead_hours_over_100",
)
"""The three inputs built from the neural network's lead h, measured from the run's 09:00 UTC
stamp: sin(2 pi h / 24), cos(2 pi h / 24), and h / 100."""

MASKED_COLUMN: Final[str] = "masked"
"""The input that is 1.0 on a row whose weather inputs take `fill_values`, and 0.0 otherwise."""

RUN_TO_STAMP: Final[timedelta] = timedelta(hours=9)
"""The neural network's lead is measured from the run's 09:00 UTC stamp, 9 hours after the run's
00 UTC start, so the neural network's lead is the contract lead minus 9 hours."""

LAST_LEAD: Final[timedelta] = timedelta(hours=347.5)
"""The longest contract lead, from a run's 00 UTC start, at which a row takes that run's weather.

A row further from the run used is a masked row, with its lead measured from the day's run."""

MIXTURE_COMPONENTS: Final[int] = 3
"""The Gaussian mixture's components; the neural network's last layer emits a weight logit, a
mean, and a log standard deviation for each, 9 outputs in all."""

HEAD_OUTPUTS: Final[int] = 3 * MIXTURE_COMPONENTS
"""The width of the neural network's last layer."""


@dataclass(frozen=True)
class MixtureConfig:
    """The constants `mixture_quantiles` uses to read quantiles out of the mixture."""

    log_std_clamp: tuple[float, float]
    bisection_range: float
    bisection_steps: int


@dataclass(frozen=True)
class WindFarmBundle:
    """Everything the forecast reads from one exported bundle of Wind farm neural net v2."""

    release: BundleRelease
    farms: pl.DataFrame
    """One row per farm, in `farms.json` order: `time_series_id` (Int32), `h3_index` (Int64),
    `latitude` and `longitude` (Float64), `input_column` (String, the farm's one-hot input), and
    `capacity_scale_mw` (Float64)."""
    columns: tuple[str, ...]
    """The input columns, in the neural network's order."""
    fill_values: np.ndarray
    """Float64 (10,): the value each of the `WEATHER_INPUT_COLUMNS` takes on a masked row."""
    mean: np.ndarray
    """Float64 standardiser mean, one per column."""
    std: np.ndarray
    """Float64 standardiser standard deviation, one per column, floored at the bundle's
    `std_floor`."""
    centre: float
    """The standardisers' `constant`, the fraction of `capacity_scale_mw` the mixture is centred
    on."""
    seeds: tuple[int, ...]
    weights: tuple[dict[str, torch.Tensor], ...]
    """Each seed's float32 layers, keyed `w0`, `b0`, `w1`, `b1`, `w2`, and `b2`, in `seeds`
    order."""
    mixture: MixtureConfig
    std_scale_full_weather: float
    """The factor that widens each mixture component's standard deviation on an unmasked row."""
    std_scale_masked: float
    """The factor that widens each mixture component's standard deviation on a masked row."""
    quantile_cap: float
    """The upper bound on the quantiles, as a fraction of `capacity_scale_mw`."""


def _farms(*, entries: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "time_series_id": [entry["time_series_id"] for entry in entries],
            "h3_index": [entry["h3_cell"] for entry in entries],
            "latitude": [entry["latitude"] for entry in entries],
            "longitude": [entry["longitude"] for entry in entries],
            "input_column": [entry["input_column"] for entry in entries],
            "capacity_scale_mw": [
                _positive(
                    name=f"capacity_scale_mw of time series {entry['time_series_id']}",
                    value=entry["capacity_scale_mw"],
                )
                for entry in entries
            ],
        },
        schema={
            "time_series_id": pl.Int32,
            "h3_index": pl.Int64,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "input_column": pl.String,
            "capacity_scale_mw": pl.Float64,
        },
    )


def _check_shared_constants(*, shared: dict[str, Any]) -> None:
    """Raise if a shared constant differs from the value the code implements."""
    check(
        name="network_lead_hours.run_to_stamp_hours",
        found=float(shared["network_lead_hours"]["run_to_stamp_hours"]),
        expected=RUN_TO_STAMP / timedelta(hours=1),
    )
    check(
        name="end_label_lead_hours.last",
        found=float(shared["end_label_lead_hours"]["last"]),
        expected=LAST_LEAD / timedelta(hours=1),
    )
    check(
        name="ens_members",
        found=shared["ens_members"],
        expected=len(ECMWF_ENS_ENSEMBLE_MEMBERS),
    )
    check(
        name="ens_stamps_hours",
        found=tuple(shared["ens_stamps_hours"]),
        expected=ECMWF_ENS_LEAD_TIME_HOURS,
    )


def _check_columns(*, columns: tuple[str, ...], farms: pl.DataFrame) -> None:
    """Raise unless the input columns are exactly the ones `build_inputs` builds, each once."""
    buildable = {
        *WEATHER_INPUT_COLUMNS,
        *LEAD_INPUT_COLUMNS,
        *farms["input_column"].to_list(),
        MASKED_COLUMN,
    }
    check(
        name="columns.json columns",
        found=sorted(columns),
        expected=sorted(buildable),
    )


def _positive(*, name: str, value: Any) -> float:
    """Return `value` as a float, and raise `ValueError` unless it is finite and above zero."""
    number = float(value)
    if not (np.isfinite(number) and number > 0.0):
        msg = f"bundle {name} is {value!r}; it must be a finite number above zero"
        raise ValueError(msg)
    return number


def _load_weights(
    *, directory: Path, seeds: tuple[int, ...], n_inputs: int
) -> tuple[dict[str, torch.Tensor], ...]:
    """Read each seed's layers through `weights_index.json`, and check the first and last widths."""
    index = read_json(directory / "weights_index.json")["seeds"]
    check(
        name="weights_index.json seeds",
        found=sorted(int(seed) for seed in index),
        expected=sorted(seeds),
    )
    weights = []
    for seed in seeds:
        with np.load(directory / "weights" / index[str(seed)]["file"]) as arrays:
            layers = {name: torch.from_numpy(arrays[name].astype(np.float32)) for name in arrays}
        check(
            name=f"seed {seed} (inputs, outputs)",
            found=(layers["w0"].shape[1], layers["w2"].shape[0]),
            expected=(n_inputs, HEAD_OUTPUTS),
        )
        weights.append(layers)
    return tuple(weights)


def load_bundle(path: Path) -> WindFarmBundle:
    """Read an exported bundle of Wind farm neural net v2.

    Args:
        path: The bundle directory, holding `manifest.json`.

    Returns:
        The bundle's constants, farms, standardisers, and weights.

    Raises:
        ValueError: If the format version, the component kind, a quantile level, or another constant
            is one this package does not implement; if the manifest's `refit_time_utc` is not a UTC
            time with its offset; if the input columns are not exactly the ones this package
            builds, or `standardisers.json` names different columns; if the seeds of
            `weights_index.json` differ from the manifest's, or a seed's first or last layer does
            not match the columns or the 9 outputs; if `fill_values` are not 10 finite numbers; if
            `standardisers.json` does not hold one mean and one standard deviation per column; if
            a widening factor, `quantile_cap`, or a farm's `capacity_scale_mw` is not a finite
            number above zero; if a key this package reads is missing; or if a file this package
            reads is missing.
    """
    try:
        return _read_bundle(path)
    except KeyError as missing:
        msg = f"bundle at {path} has no key {missing.args[0]!r}"
        raise ValueError(msg) from missing
    except FileNotFoundError as missing:
        msg = f"bundle at {path} has no file {missing.filename or missing}"
        raise ValueError(msg) from missing


def _read_bundle(path: Path) -> WindFarmBundle:
    header = read_bundle_header(path=path, kind=KIND)
    config = header.config
    _check_shared_constants(shared=config["shared"])
    component = config["components"][header.component_name]
    # The forecast's quantile columns are `DELIVERY_QUANTILES`, so the neural network's mixture must
    # have been read at those levels in training.
    check_quantile_levels(levels=component["quantile_levels"], name="quantile_levels")
    check(
        name="config weather_columns",
        found=tuple(component["weather_columns"]),
        expected=WEATHER_INPUT_COLUMNS,
    )
    readout = component["mixture_readout"]
    check(
        name="mixture_readout.components", found=readout["components"], expected=MIXTURE_COMPONENTS
    )
    farms = _farms(entries=read_json(path / header.shared_files["farms"])["farms"])
    directory = path / "components" / header.component_name
    columns_file = read_json(directory / "columns.json")
    columns = tuple(str(column) for column in columns_file["columns"])
    _check_columns(columns=columns, farms=farms)
    # `fill_values` are in the order of `weather_columns`, so that order must be the code's.
    check(
        name="columns.json weather_columns",
        found=tuple(columns_file["weather_columns"]),
        expected=WEATHER_INPUT_COLUMNS,
    )
    fill_values = np.asarray(columns_file["fill_values"], dtype=np.float64)
    if fill_values.shape != (len(WEATHER_INPUT_COLUMNS),) or not np.isfinite(fill_values).all():
        msg = f"bundle fill_values must be {len(WEATHER_INPUT_COLUMNS)} finite numbers"
        raise ValueError(msg)
    standardisers = read_json(directory / "standardisers.json")
    # A mean or standard deviation applied to the wrong input would pass every other check.
    check(
        name="standardisers.json columns",
        found=tuple(standardisers["columns"]),
        expected=columns,
    )
    mean = np.asarray(standardisers["mean"], dtype=np.float64)
    std = np.asarray(standardisers["std"], dtype=np.float64)
    if mean.shape != (len(columns),) or std.shape != (len(columns),):
        msg = "bundle standardisers do not hold one value per column"
        raise ValueError(msg)
    manifest = read_json(path / "manifest.json")
    seeds = tuple(int(seed) for seed in manifest["seeds"])
    return WindFarmBundle(
        release=header.release,
        farms=farms,
        columns=columns,
        fill_values=fill_values,
        mean=mean,
        std=np.maximum(std, float(standardisers["std_floor"])),
        centre=float(standardisers["constant"]),
        seeds=seeds,
        weights=_load_weights(directory=directory, seeds=seeds, n_inputs=len(columns)),
        mixture=MixtureConfig(
            log_std_clamp=(float(readout["log_std_clamp"][0]), float(readout["log_std_clamp"][1])),
            bisection_range=float(readout["bisection_half_width"]),
            bisection_steps=int(readout["bisection_steps"]),
        ),
        std_scale_full_weather=_positive(
            name="widening_constant_k_full_weather",
            value=component["widening_constant_k_full_weather"],
        ),
        std_scale_masked=_positive(
            name="widening_constant_k_masked", value=component["widening_constant_k_masked"]
        ),
        quantile_cap=_positive(name="quantile_cap", value=component["quantile_cap"]),
    )
