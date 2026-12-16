"""A synthetic bundle of Wind farm neural net v2, for the forecaster's and the asset's tests.

The bundle has three farms at made-up locations and random weights. As in research's bundle, one
`standardisers.json` serves every seed, because research folds each seed's own standardisation
into that seed's first layer. `farms.json` is not in
`time_series_id` order, and the one-hot column names follow neither the IDs nor the list order, as
in research's bundle. The weather helpers write whole 51-member ENS runs whose wind and temperature
vary with the member, the cell, and the lead, so the member spread is not zero.

Importable by bare name via the ``pythonpath = ["tests"]`` pytest setting, from the package's own
test suite and from the root integration tests alike.
"""

import json
import math
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
from _nwp_test_data import cast_to_nwp_dtypes, nwp_records
from contracts.common import DELIVERY_QUANTILES, quantile_label
from contracts.weather_schemas import ECMWF_ENS_LEAD_TIME_HOURS
from wind_forecaster.inputs import WEATHER_COLUMNS

FARMS: Final[list[dict[str, Any]]] = [
    {
        "time_series_id": 33,
        "input_column": "farm_W1",
        "label": "farm A",
        "unit": "MW",
        "latitude": 53.0,
        "longitude": -1.0,
        "h3_cell": 599423181844905983,
        "capacity_scale_mw": 20.0,
        "effective_capacity_mw": 19.5,
    },
    {
        "time_series_id": 31,
        "input_column": "farm_W3",
        "label": "farm B",
        "unit": "MW",
        "latitude": 53.15,
        "longitude": 0.34,
        "h3_cell": 599422966022799359,
        "capacity_scale_mw": 10.0,
        "effective_capacity_mw": 9.8,
    },
    {
        "time_series_id": 32,
        "input_column": "farm_W2",
        "label": "farm C",
        "unit": "MW",
        "latitude": 53.0,
        "longitude": 0.03,
        "h3_cell": 599423194729807871,
        "capacity_scale_mw": 4.0,
        "effective_capacity_mw": 4.1,
    },
]

CELLS: Final[tuple[int, ...]] = tuple(farm["h3_cell"] for farm in FARMS)

WEATHER_INPUTS: Final[tuple[str, ...]] = (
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

COLUMNS: Final[tuple[str, ...]] = (
    *WEATHER_INPUTS,
    "lead_sin_24h",
    "lead_cos_24h",
    "lead_hours_over_100",
    *(farm["input_column"] for farm in FARMS),
    "masked",
)

FILL_VALUES: Final[tuple[float, ...]] = (7.0, 1.0, 9.0, 1.3, -0.2, 0.3, 0.1, 0.3, 10.0, 0.6)

_MEAN: Final[tuple[float, ...]] = (*FILL_VALUES, 0.0, 0.0, 1.7, 0.33, 0.33, 0.33, 0.2)
"""Roughly the scale of each input, in `COLUMNS` order, so random weights give a varied forecast."""

_STD: Final[tuple[float, ...]] = (
    *(3.0, 0.6, 4.0, 0.8, 0.6, 0.2, 0.6, 0.2, 5.0, 0.4),
    *(0.7, 0.7, 1.0),
    *(0.47, 0.47, 0.47),
    0.4,
)

SEEDS: Final[tuple[int, ...]] = (100, 101, 102)
_HIDDEN: Final[int] = 16
CENTRE: Final[float] = 0.25
K_FULL_WEATHER: Final[float] = 1.2
K_MASKED: Final[float] = 1.5
_WEIGHT_SCALE: Final[float] = 0.1
"""The standard deviation of the random weights."""

_CONFIG: Final[dict[str, Any]] = {
    "bundle_format_version": "2",
    "shared": {
        "network_lead_hours": {"run_to_stamp_hours": 9.0, "first": 3.0, "last": 338.5},
        "end_label_lead_hours": {"first": 12.0, "last": 347.5, "rows": 672},
        "ens_stamps_hours": list(ECMWF_ENS_LEAD_TIME_HOURS),
        "ens_members": 51,
    },
    "components": {
        "wind_s": {
            "quantile_levels": list(DELIVERY_QUANTILES),
            "quantile_columns": [quantile_label(level) for level in DELIVERY_QUANTILES],
            "weather_columns": list(WEATHER_INPUTS),
            "mixture_readout": {
                "components": 3,
                "centre": "constant of standardisers.json",
                "log_std_clamp": [-6.0, 1.0],
                "bisection_steps": 40,
                "bisection_half_width": 2.0,
            },
            "widening_constant_k_full_weather": K_FULL_WEATHER,
            "widening_constant_k_masked": K_MASKED,
            "quantile_cap": 1.025,
        }
    },
}

_COMPONENT = Path("components") / "wind_s"


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def write_wind_bundle(
    root: Path,
    *,
    manifest_overrides: dict[str, Any] | None = None,
    edit_config: Callable[[dict[str, Any]], None] | None = None,
    standardiser_columns: tuple[str, ...] = COLUMNS,
    first_layer_inputs: int = len(COLUMNS),
    head_outputs: int = 9,
) -> Path:
    """Write a synthetic bundle of Wind farm neural net v2 under `root`, and return `root`.

    Args:
        root: The bundle directory.
        manifest_overrides: Top-level `manifest.json` keys to replace.
        edit_config: Edits `config.json` in place before it is written.
        standardiser_columns: The `columns` list of `standardisers.json`.
        first_layer_inputs: The input width of each seed's first layer.
        head_outputs: The output width of each seed's last layer.

    Returns:
        `root`.
    """
    rng = np.random.default_rng(0)
    component = root / _COMPONENT
    shapes = {
        "w0": (_HIDDEN, first_layer_inputs),
        "b0": (_HIDDEN,),
        "w1": (_HIDDEN, _HIDDEN),
        "b1": (_HIDDEN,),
        "w2": (head_outputs, _HIDDEN),
        "b2": (head_outputs,),
    }
    for seed in SEEDS:
        path = component / "weights" / f"seed{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        # `Any` values, because `ty` checks a `**` mapping of arrays against `allow_pickle: bool`.
        arrays: dict[str, Any] = {
            name: (rng.standard_normal(shape) * _WEIGHT_SCALE).astype(np.float32)
            for name, shape in shapes.items()
        }
        # Log standard deviations near -2.5 keep each component narrow against the 0 to 1.025 range
        # of the quantiles, so random weights give quantiles that are neither all 0 nor all capped.
        arrays["b2"][2 * head_outputs // 3 :] -= 2.5
        np.savez(path, **arrays)
    _write_json(
        component / "weights_index.json",
        {"layers": "y = x @ w.T + b", "seeds": {str(s): {"file": f"seed{s}.npz"} for s in SEEDS}},
    )
    _write_json(
        component / "columns.json",
        {
            "columns": list(COLUMNS),
            "weather_columns": list(WEATHER_INPUTS),
            "fill_values": list(FILL_VALUES),
            "fill_rule": {
                "indicator": "the column `masked` is 1.0 on a masked row and 0.0 otherwise",
                "never_masked": "the lead terms and the farm one-hot",
            },
        },
    )
    _write_json(
        component / "standardisers.json",
        {
            "columns": list(standardiser_columns),
            "mean": list(_MEAN),
            "std": list(_STD),
            "std_floor": 1e-6,
            "constant": CENTRE,
        },
    )
    config = json.loads(json.dumps(_CONFIG))
    if edit_config is not None:
        edit_config(config)
    _write_json(root / "config.json", config)
    _write_json(root / "farms.json", {"farms": FARMS})
    manifest = {
        "bundle_format_version": "2",
        "forecast_type": "wind",
        "refit_month": "2026-04",
        "refit_time_utc": "2026-04-01T00:00:00+00:00",
        "model_release": 0,
        "research_git": {"commit": "0" * 40},
        "components": {"wind_s": {"kind": "wind_farm_nn_v2"}},
        "shared_files": {"config": "config.json", "farms": "farms.json"},
        "seeds": list(SEEDS),
        "library_versions": {"torch": "2.15.0"},
        "libraries_not_applicable": ["holidays", "pvlib"],
    } | (manifest_overrides or {})
    _write_json(root / "manifest.json", manifest)
    return root


def _weather(*, column: str, cell_index: int, member: int, lead_hours: float) -> float:
    """Return a smooth, member-dependent value of one weather column, in its `nwp` units."""
    phase = 0.7 * cell_index + 0.13 * member
    wave = math.sin(2.0 * math.pi * lead_hours / 31.0 + phase)
    match column:
        case "wind_u_10m":
            return 3.0 + 4.0 * wave
        case "wind_v_10m":
            return 2.0 - 3.0 * math.cos(2.0 * math.pi * lead_hours / 47.0 + phase)
        case "wind_u_100m":
            return 1.4 * (3.0 + 4.0 * wave) + 0.5
        case "wind_v_100m":
            return 1.4 * (2.0 - 3.0 * math.cos(2.0 * math.pi * lead_hours / 47.0 + phase))
        case _:
            return 9.0 + 4.0 * math.sin(2.0 * math.pi * lead_hours / 24.0) + 0.05 * member


def wind_run_records(
    init_time: datetime,
    *,
    members: tuple[int, ...] = tuple(range(51)),
) -> list[dict]:
    """Return contract-valid `Nwp` rows of a whole 00Z run in the farms' cells, every lead."""
    whole_run = [init_time, init_time + timedelta(hours=ECMWF_ENS_LEAD_TIME_HOURS[-1])]
    records = []
    for cell_index, cell in enumerate(CELLS):
        for record in nwp_records(cell, init_time, members, valid_times=whole_run):
            lead_hours = (record["valid_time"] - init_time) / timedelta(hours=1)
            for column in WEATHER_COLUMNS:
                record[column] = _weather(
                    column=column,
                    cell_index=cell_index,
                    member=record["ensemble_member"],
                    lead_hours=lead_hours,
                )
            records.append(record)
    return records


def native_frame(records: list[dict]) -> pl.DataFrame:
    """Return `wind_run_records`' rows as the asset's `nwp` read returns them."""
    frame = pl.DataFrame(records)
    return cast_to_nwp_dtypes(frame, *frame.columns).select(
        "h3_index", "init_time", "ensemble_member", "valid_time", *WEATHER_COLUMNS
    )
