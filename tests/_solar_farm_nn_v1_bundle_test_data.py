"""A synthetic bundle of Solar farm neural net v1, for the forecaster's and the asset's tests.

The bundle has two farms at made-up locations, random weights, and a climatology table whose every
level is a known function of the farm, the month, and the half-hour.

Importable by bare name via the ``pythonpath = ["tests"]`` pytest setting, from the package's own
test suite and from the root integration tests alike.
"""

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
from _nwp_test_data import cast_to_nwp_dtypes, nwp_records
from contracts.common import DELIVERY_QUANTILES
from contracts.weather_schemas import ECMWF_ENS_LEAD_TIME_HOURS
from solar_forecaster.bundle import CLIMATOLOGY_COLUMNS, QUANTILE_INPUT_COLUMNS
from solar_forecaster.inputs import WEATHER_COLUMNS

FARMS: Final[list[dict[str, Any]]] = [
    {
        "farm_index": 0,
        "time_series_id": 21,
        "label": "farm A",
        "unit": "MW",
        "latitude": 52.0,
        "longitude": -2.0,
        "altitude_m": 100.0,
        "pressure_pa": 100129.0,
        "h3_cell": 599422966022799359,
        "power_scale_mw": 10.0,
    },
    {
        "farm_index": 1,
        "time_series_id": 22,
        "label": "farm B",
        "unit": "MW",
        "latitude": 51.5,
        "longitude": -3.0,
        "altitude_m": 50.0,
        "pressure_pa": 100725.0,
        "h3_cell": 599423194729807871,
        "power_scale_mw": 4.0,
    },
]

WEATHER_TO_POWER_COLUMNS: Final[tuple[str, ...]] = (
    "ghi_mean",
    "temp_mean",
    "wind_mean",
    "relative_humidity",
    "precipitation",
    "pressure_surface",
    "pl_mean",
    "cell_mean",
    "elevation_deg",
    "azimuth_sin",
    "azimuth_cos",
)

CALIBRATOR_COLUMNS: Final[tuple[str, ...]] = (
    *QUANTILE_INPUT_COLUMNS,
    "ghi_sd",
    "temp_sd",
    "wind_sd",
    "pl_sd",
    "lead_scaled",
    "elevation_deg",
    "doy_sin",
    "doy_cos",
)

CONFIG: Final[dict[str, Any]] = {
    "shared": {
        "lead_hours": {"min_exclusive": 12.0, "max_inclusive": 347.5},
        "physics_lite": {
            "faiman_u0": 25.0,
            "faiman_u1": 6.84,
            "temperature_coefficient_per_c": -0.004,
            "reference_irradiance_w_m2": 1000.0,
            "reference_cell_temperature_c": 25.0,
            "clip": [0.0, 1.0],
        },
        "magnus": {"a": 17.625, "b_c": 243.04},
        "sun_position": {
            "offset_minutes": -15.0,
            "spa": {"temperature_c": 12.0, "delta_t_s": 67.0, "atmospheric_refraction_deg": 0.5667},
        },
        "daylight": {"max_apparent_zenith_deg": 90.0},
    },
    "components": {
        "solar_farm_nn_v1": {
            "weather_to_power": {
                "mixture_components": 3,
                "log_std_clamp": [-6.0, 1.0],
                "bisection_range": 2.0,
                "bisection_steps": 40,
                "quantile_levels": list(DELIVERY_QUANTILES),
                "input_std_floor": 1e-6,
                "quantile_cap": 1.025,
            },
            "calibrator": {
                "scale_range_log2": 3.0,
                "shift": False,
                "lead_divisor_hours": 348.0,
                "day_of_year_divisor": 366.0,
                "quantile_levels": list(DELIVERY_QUANTILES),
                "quantile_cap": 1.025,
            },
        }
    },
}

_COMPONENT = Path("components") / "solar_farm_nn_v1"

_WEATHER_TO_POWER_STANDARDISERS: Final[dict[str, list[float]]] = {
    "mean": [200.0, 12.0, 5.0, 75.0, 1e-4, 1e5, 0.2, 18.0, 20.0, 0.0, -0.3],
    "std": [250.0, 6.0, 3.0, 15.0, 2e-4, 1e3, 0.25, 9.0, 15.0, 0.6, 0.7],
}
"""Roughly the scale of each input, so random weights give a varied forecast."""

_CALIBRATOR_STANDARDISERS: Final[dict[str, list[float]]] = {
    "mean": [0.2] + [0.0] * 12 + [60.0, 0.8, 1.0, 0.06, 0.5, 20.0, 0.0, 0.0],
    "std": [0.2] + [0.1] * 12 + [60.0, 0.5, 0.7, 0.05, 0.3, 15.0, 0.7, 0.7],
}


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def climatology_value(*, farm_index: int, month: int, half_hour: int, level: int) -> float:
    """Return a farm's climatology at one level, in megawatts; level 0 is below zero."""
    return (farm_index + 1) * (month + half_hour / 100.0) * (level - 0.5) / 10.0


def _write_stage(
    *, directory: Path, columns: tuple[str, ...], seeds: tuple[int, ...],
    shapes: dict[str, tuple[int, ...]], standardisers: dict[str, list[float]],
    rng: np.random.Generator,
) -> None:  # fmt: skip
    _write_json(directory / "columns.json", [{"name": column} for column in columns])
    _write_json(
        directory / "standardisers.json",
        {name: values[: len(columns)] for name, values in standardisers.items()},
    )
    for seed in seeds:
        path = directory / "weights" / f"seed{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        # `Any` values, because `ty` checks a `**` mapping of arrays against `allow_pickle: bool`.
        arrays: dict[str, Any] = {
            name: (rng.standard_normal(shape) * 0.1).astype(np.float32)
            for name, shape in shapes.items()
        }
        np.savez(path, **arrays)


def write_solar_bundle(
    root: Path,
    *,
    manifest_overrides: dict[str, Any] | None = None,
    edit_config: Callable[[dict[str, Any]], None] | None = None,
    calibrator_columns: tuple[str, ...] = CALIBRATOR_COLUMNS,
    calibrator_head: int = len(DELIVERY_QUANTILES) - 1,
    drop_climatology_row: bool = False,
) -> Path:
    """Write a synthetic bundle of Solar farm neural net v1 under `root`, and return `root`.

    Args:
        root: The bundle directory.
        manifest_overrides: Top-level `manifest.json` keys to replace.
        edit_config: Edits `config.json` in place before it is written.
        calibrator_columns: The calibrator's `columns.json`.
        calibrator_head: The number of outputs of the calibrator's last layer.
        drop_climatology_row: Leave the (1, 0) row out of the first farm's climatology table.

    Returns:
        `root`.
    """
    rng = np.random.default_rng(0)
    n_columns = len(WEATHER_TO_POWER_COLUMNS)
    _write_stage(
        directory=root / _COMPONENT / "weather_to_power",
        columns=WEATHER_TO_POWER_COLUMNS,
        seeds=(310, 311),
        shapes={
            "net.0.weight": (64, n_columns),
            "net.0.bias": (64,),
            "net.2.weight": (64, 64),
            "net.2.bias": (64,),
            "net.4.weight": (9, 64),
            "net.4.bias": (9,),
        },
        standardisers=_WEATHER_TO_POWER_STANDARDISERS,
        rng=rng,
    )
    _write_stage(
        directory=root / _COMPONENT / "calibrator",
        columns=calibrator_columns,
        seeds=(8060, 8061),
        shapes={
            "body.0.weight": (32, len(calibrator_columns)),
            "body.0.bias": (32,),
            "body.2.weight": (32, 32),
            "body.2.bias": (32,),
            "head.weight": (calibrator_head, 32),
            "head.bias": (calibrator_head,),
        },
        standardisers=_CALIBRATOR_STANDARDISERS,
        rng=rng,
    )
    for farm in FARMS:
        table = pl.DataFrame(
            [
                {
                    "month": month,
                    "half_hour": half_hour,
                    "n": 30,
                    **{
                        column: climatology_value(
                            farm_index=farm["farm_index"],
                            month=month,
                            half_hour=half_hour,
                            level=level,
                        )
                        for level, column in enumerate(CLIMATOLOGY_COLUMNS)
                    },
                }
                for month in range(1, 13)
                for half_hour in range(48)
                if not (
                    drop_climatology_row and (farm["farm_index"], month, half_hour) == (0, 1, 0)
                )
            ]
        )
        path = root / _COMPONENT / "climatology" / f"{farm['time_series_id']}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(path)
    config = json.loads(json.dumps(CONFIG))
    if edit_config is not None:
        edit_config(config)
    _write_json(root / "config.json", config)
    _write_json(root / "farms.json", {"farms": FARMS})
    manifest = {
        "bundle_format_version": "2",
        "refit_month": "2026-04",
        "refit_time_utc": "2026-04-01T00:00:00+00:00",
        "model_release": 2,
        "research_git": {"commit": "0" * 40},
        "components": {
            "solar_farm_nn_v1": {
                "kind": "solar_farm_nn_v1",
                "stages": {
                    "weather_to_power": {"seeds": [310, 311]},
                    "calibrator": {"seeds": [8060, 8061]},
                },
            }
        },
        "shared_files": {"config": "config.json", "farms": "farms.json"},
    } | (manifest_overrides or {})
    _write_json(root / "manifest.json", manifest)
    return root


def run_records(
    init_time: datetime,
    *,
    members: tuple[int, ...] = (0, 1),
    cells: tuple[int, ...] = tuple(farm["h3_cell"] for farm in FARMS),
) -> list[dict]:
    """Return contract-valid `Nwp` rows of a whole 00Z run in the farms' cells, every lead."""
    whole_run = [init_time, init_time + timedelta(hours=ECMWF_ENS_LEAD_TIME_HOURS[-1])]
    return [
        record
        for cell in cells
        for record in nwp_records(cell, init_time, members, valid_times=whole_run)
    ]


def native_frame(records: list[dict]) -> pl.DataFrame:
    """Return `run_records`' rows as the asset's `nwp` read returns them."""
    frame = pl.DataFrame(records)
    return cast_to_nwp_dtypes(frame, *frame.columns).select(
        "h3_index", "init_time", "ensemble_member", "valid_time", *WEATHER_COLUMNS
    )
